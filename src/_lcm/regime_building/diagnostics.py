"""Per-period diagnostic closures and feasibility-conditional reductions.

Cold-path machinery used only when `validate_V` detects NaN in a solved
value-function array. `_build_compute_intermediates_per_period` produces
one JIT-compiled closure per period that productmaps the intermediates of the
period's action kernel (`get_intermediates`) over the full state-action space,
one block of cells at a time, and reduces each block to counts on the device
(`_wrap_with_reduction`). The output is consumed by `_enrich_with_diagnostics` in
`_lcm.solution.validate_V`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from math import prod
from typing import no_type_check

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.engine import StateActionSpace
from _lcm.regime_building.Q_and_F import Intermediates, get_intermediates
from _lcm.transition_checks import (
    _OFF_GRID_BLOCK_ROWS,
    _grid_block,
    _n_looped_axes,
)
from _lcm.typing import ActionName, QAndFFunction, RegimeName, StateName
from _lcm.utils.dispatchers import productmap
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import BoolND, FloatND, IntND, ScalarInt

# The NaN and feasibility reductions of one period's intermediates:
# `{Y}_overall` scalars and `{Y}_by_{name}` vectors, plus `regime_probs`, the mean
# transition probability of each target regime.
type DiagnosticReductions = frozendict[str, FloatND | frozendict[RegimeName, FloatND]]


def _build_compute_intermediates_per_period(
    *,
    Q_and_F_functions: frozendict[int, QAndFFunction],
    state_action_space: StateActionSpace,
    enable_jit: bool,
) -> frozendict[int, Callable[..., DiagnosticReductions]]:
    """Build diagnostic intermediate closures for each period of a non-terminal regime.

    Each closure fuses a productmap of the period's kernel intermediates over the
    full state-action space with on-device reductions and is JIT-compiled.
    Periods sharing one kernel share one closure. The caller builds the kernels
    for the full value arrays the diagnostics are handed, so no co-mapped axis has
    been sliced off them.

    Args:
        Q_and_F_functions: Immutable mapping of period to the action kernel the
            diagnostics recompute.
        state_action_space: State-action space used for productmap sizing.
        enable_jit: Whether to JIT-compile the fused closure.

    Returns:
        Immutable mapping of period index to fused closure.

    """
    variable_names = (
        *state_action_space.state_names,
        *state_action_space.action_names,
    )
    built: dict[int, Callable[..., DiagnosticReductions]] = {}
    for kernel in Q_and_F_functions.values():
        if id(kernel) in built:
            continue
        mapped = _productmap_over_state_action_space(
            func=get_intermediates(Q_and_F=kernel),
            action_names=state_action_space.action_names,
            state_names=state_action_space.state_names,
            state_batch_sizes=frozendict.fromkeys(state_action_space.state_names, 0),
        )
        fused = _wrap_with_reduction(func=mapped, variable_names=variable_names)
        built[id(kernel)] = jax.jit(fused) if enable_jit else fused
    return frozendict(
        {period: built[id(kernel)] for period, kernel in Q_and_F_functions.items()}
    )


def _wrap_with_reduction(
    *,
    func: Callable[..., Intermediates],
    variable_names: tuple[str, ...],
) -> Callable[..., DiagnosticReductions]:
    """Fuse a productmap'd intermediates function with on-device reductions.

    The wrapped function returns a flat pytree of scalars and per-dimension
    vectors instead of full state-action-shaped arrays. It evaluates the product
    in blocks of cells and reduces each block to counts before the next one, so
    memory does not grow with the number of cells.

    Args:
        func: Productmap'd closure returning
            `(U_arr, F_arr, CE, Q_arr, regime_probs)`. `regime_probs`
            is a mapping of target regime names to per-point probability
            arrays.
        variable_names: Tuple of state + action names in the order that
            matches the productmap axes of `func`. Used to label the
            `{metric}_by_{name}` reductions.

    Returns:
        Callable taking the same kwargs as `func` and returning a read-only
        mapping with `{Y}_overall` scalars and `{Y}_by_{name}` vectors for `Y`
        in {`U_nan`, `CE_nan`, `Q_nan`, `F_feasible`}, plus `regime_probs` as
        a read-only mapping of per-target scalar means. The `{U,CE,Q}_nan_*` fractions
        are conditional on feasibility (numerator restricted to feasible
        cells, denominator is the feasible-cell count); `F_feasible_*`
        is the plain mean over all cells.

    """

    return _ReducedIntermediates(func=func, variable_names=variable_names)


@dataclass(frozen=True, kw_only=True, eq=False)
class _ReducedIntermediates:
    """Productmap'd intermediates fused with on-device NaN/feasibility reductions."""

    func: Callable[..., Intermediates]
    """Productmap'd function returning `(U_arr, F_arr, CE, Q_arr, regime_probs)`."""
    variable_names: tuple[str, ...]
    """State + action names in the order of `func`'s productmap axes."""

    # `kwargs` carries the wrapped function's full input map: the
    # `next_regime_to_V_arr` mapping alongside the Float/Int/Bool-valued
    # state/action inputs.
    # The kernel is traced with whatever leaves its caller supplies -- tracers,
    # Python scalars, arrays of either integer width -- so its annotations
    # document the contract and are not enforced at call time.
    @no_type_check
    def __call__(
        self,
        **kwargs: frozendict[RegimeName, FloatND] | FloatND | IntND | BoolND,
    ) -> DiagnosticReductions:
        sizes = tuple(kwargs[name].shape[0] for name in self.variable_names)
        n_blocks = prod(
            sizes[: _n_looped_axes(sizes=sizes, block_rows=_OFF_GRID_BLOCK_ROWS)]
        )
        if n_blocks > np.iinfo(np.int32).max:
            raise ExecutionPlanningError(
                f"The NaN diagnostics need {n_blocks} blocks, more than one int32 "
                "loop can address."
            )
        count_block = partial(self._count_block, kwargs=frozendict(kwargs), sizes=sizes)
        # The barrier hides the trip count for the reason given in
        # `_off_grid_counts_law`.
        # ponytail: counts add up as canonical floats, so in single precision they
        # round beyond 2**24 cells; use integer pairs if a digit ever matters.
        counts, mean_probs = jax.lax.fori_loop(
            jnp.int32(0),
            jax.lax.optimization_barrier(jnp.int32(n_blocks)),
            lambda index, total: jax.tree.map(
                jnp.add, total, count_block(index=jnp.asarray(index, dtype=jnp.int32))
            ),
            jax.tree.map(
                lambda leaf: jnp.zeros(leaf.shape, dtype=leaf.dtype),
                jax.eval_shape(count_block, index=jnp.int32(0)),
            ),
        )

        # The NaN fractions are conditional on feasibility. F itself is a plain
        # mean over all cells — it is their denominator's source.
        n_cells = prod(sizes)
        feasible = counts["F_feasible"]
        out: dict[str, FloatND | frozendict[RegimeName, FloatND]] = {}
        for metric, count in counts.items():
            conditional = metric != "F_feasible"
            out[f"{metric}_overall"] = count["overall"] / (
                jnp.maximum(feasible["overall"], 1.0) if conditional else n_cells
            )
            for name, size in zip(self.variable_names, sizes, strict=True):
                out[f"{metric}_by_{name}"] = count["by"][name] / (
                    jnp.maximum(feasible["by"][name], 1.0)
                    if conditional
                    else n_cells // size
                )
        out["regime_probs"] = frozendict(
            {name: total / n_blocks for name, total in mean_probs.items()}
        )
        return frozendict(out)

    @no_type_check
    def _count_block(
        self,
        *,
        index: ScalarInt | int,
        kwargs: frozendict[
            str, frozendict[RegimeName, FloatND] | FloatND | IntND | BoolND
        ],
        sizes: tuple[int, ...],
    ) -> tuple[
        frozendict[str, frozendict[str, FloatND | frozendict[str, FloatND]]],
        frozendict[RegimeName, FloatND],
    ]:
        """Count one block's feasible and NaN cells, overall and along each variable.

        A vector along a variable has the length of the whole grid and is zero
        outside the block, so the counts of all blocks add up. The second output
        is the block's mean transition probability of each target regime.
        """
        names = self.variable_names
        block = _grid_block(
            grid_args=frozendict({name: kwargs[name] for name in names}),
            grid_names=names,
            block_rows=_OFF_GRID_BLOCK_ROWS,
            index=index,
        )
        U_arr, F_arr, CE, Q_arr, regime_probs = self.func(**(kwargs | block))
        F_float = jnp.asarray(F_arr, dtype=float)
        # NaN-count arrays are masked by feasibility: only feasible cells
        # contribute to numerators. Infeasible cells are zeroed out because
        # the solver masks them before the max, so a NaN there never
        # propagates to V_arr — reporting it would conflate causes.
        cells = {
            "U_nan": _nan_at_cell(values=U_arr, mask=F_float) * F_float,
            "CE_nan": _nan_at_cell(values=CE, mask=F_float) * F_float,
            "Q_nan": _nan_at_cell(values=Q_arr, mask=F_float) * F_float,
            "F_feasible": F_float,
        }
        split = _n_looped_axes(sizes=sizes, block_rows=_OFF_GRID_BLOCK_ROWS)
        looped = jnp.unravel_index(jnp.int32(index), sizes[:split]) if split else ()
        starts = (*looped, *(0 for _ in sizes[split:]))

        def along(*, arr: FloatND, axis: int) -> FloatND:
            counts = jnp.sum(arr, axis=tuple(j for j in range(arr.ndim) if j != axis))
            return jax.lax.dynamic_update_slice_in_dim(
                jnp.zeros(sizes[axis], dtype=counts.dtype), counts, starts[axis], 0
            )

        counts = {
            metric: frozendict(
                {
                    "overall": jnp.sum(arr),
                    "by": frozendict(
                        {
                            name: along(arr=arr, axis=axis)
                            for axis, name in enumerate(names)
                        }
                    ),
                }
            )
            for metric, arr in cells.items()
        }
        return frozendict(counts), frozendict(
            {name: jnp.mean(probs) for name, probs in regime_probs.items()}
        )


def _nan_at_cell(*, values: FloatND, mask: FloatND) -> FloatND:
    """Return 1.0 where a cell's value is NaN, at the shape of the cell mask.

    In a regime with several members, the values carry a trailing member axis
    the mask does not. Such a cell counts as NaN where any member's value is.
    """
    return jnp.any(jnp.isnan(values).reshape(*mask.shape, -1), axis=-1).astype(float)


def _productmap_over_state_action_space(
    *,
    func: Callable[..., Intermediates],
    action_names: tuple[ActionName, ...],
    state_names: tuple[StateName, ...],
    state_batch_sizes: frozendict[StateName, int],
) -> Callable[..., Intermediates]:
    """Wrap a scalar state-action function with productmap over actions then states.

    Matches the pattern used by `get_max_Q_over_a`: actions form the inner
    Cartesian product (unbatched), states form the outer loop (with batching).

    Args:
        func: Scalar function taking state and action values as keyword
            arguments.
        action_names: Tuple of action variable names; becomes the inner
            productmap (unbatched).
        state_names: Tuple of state variable names; becomes the outer
            productmap.
        state_batch_sizes: Mapping of state name to productmap batch size.

    Returns:
        Callable taking the same kwargs as `func` but expecting grid arrays
        instead of scalars for state and action variables. Output axes are
        ordered as `(*state_names, *action_names)`.

    """
    inner = productmap(
        func=func,
        variables=action_names,
        batch_sizes=frozendict.fromkeys(action_names, 0),
    )
    return productmap(
        func=inner,
        variables=state_names,
        batch_sizes=state_batch_sizes,
    )
