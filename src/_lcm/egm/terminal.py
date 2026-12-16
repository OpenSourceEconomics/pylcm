"""Carry producers for regimes targeted by DC-EGM / NBEGM regimes.

A regime an endogenous-grid regime transitions into must publish its value and
marginal value of resources on its own state grid so the parent can interpolate
them as a continuation. Terminal targets carry their utility in closed form;
living brute (`GridSearch`) targets carry their solved value array and its
gradient. This module builds both.

A terminal regime's value is its utility, so its carry rows are closed-form
rather than the output of an EGM step. Two cases:

- *Terminal with a wealth state* (e.g. a bequest motive): the carry holds the
  terminal utility and its `jax.grad` with respect to the wealth state on the
  regime's own wealth grid. The grid lives in M-space with $R \\equiv M$; the
  parent's composed-gradient factor $\\partial R'/\\partial A$ handles the
  space uniformly. The terminal may additionally carry discrete states shared
  with the parent (e.g. a fixed `pref_type` whose bequest weight differs by
  type): the carry then has those discrete axes leading (in V state order,
  matching the value-function array's layout), one wealth row per discrete
  combo, and the parent selects its own combo by integer indexing the leading
  axes — the same alignment the non-terminal child read uses.
- *Stateless terminal* (e.g. `dead` with `utility=lambda: 0.0`): there is no
  wealth grid and the marginal value of resources is identically zero. The
  carry holds constant-value, zero-marginal-utility broadcast rows; a parent
  whose entire continuation is such a regime hits the degenerate-inversion
  guard and correctly produces the consume-everything policy.
"""

import functools
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import jax
import jax.numpy as jnp

from _lcm.dtypes import canonical_float_dtype
from _lcm.egm.carry import EGMCarry
from _lcm.egm.preferences import concatenate_felicity
from _lcm.typing import (
    EconFunctionArg,
    EconFunctionKwargs,
    EconFunctionsMapping,
    EGMCarryProducer,
    FunctionName,
    StateName,
)
from lcm.typing import FloatND, IntND, ReferenceName, ScalarFloat

# Static row count of a stateless terminal carry: two grid slots suffice to
# represent a constant function under linear interpolation.
N_STATELESS_CARRY_ROWS = 2


def get_stateless_terminal_carry_producer() -> EGMCarryProducer:
    """Build the carry producer for a terminal regime without states.

    Returns:
        Producer mapping the regime's scalar value-function array to
        constant-value, zero-marginal-utility carry rows.

    """
    return _produce_stateless_carry


def _produce_stateless_carry(
    *,
    V_arr: FloatND,
    **kwargs: EconFunctionArg,  # noqa: ARG001
) -> EGMCarry:
    """Broadcast the scalar terminal value into constant carry rows."""
    dtype = canonical_float_dtype()
    zeros = jnp.zeros(N_STATELESS_CARRY_ROWS, dtype=dtype)
    return EGMCarry(
        endog_grid=jnp.linspace(0.0, 1.0, N_STATELESS_CARRY_ROWS, dtype=dtype),
        value=jnp.broadcast_to(
            jnp.asarray(V_arr, dtype=dtype), (N_STATELESS_CARRY_ROWS,)
        ),
        marginal_utility=zeros,
        taste_shock_scale=jnp.asarray(0.0, dtype=dtype),
    )


def get_terminal_wealth_carry_producer(
    *,
    functions: EconFunctionsMapping,
    utility_name: FunctionName,
    state_name: StateName,
    discrete_state_names: tuple[StateName, ...] = (),
    passive_state_names: tuple[StateName, ...] = (),
    continuous_state_order: tuple[StateName, ...] = (),
) -> EGMCarryProducer:
    """Build the carry producer for a terminal regime with one Euler state.

    The carry's value rows are the regime's value-function array (terminal
    value equals utility on the state grid) and its marginal-utility rows
    are `jax.grad` of the utility DAG with respect to the Euler state. The
    rows live in M-space ($R \\equiv M$), so the endogenous grid is the
    Euler-state grid itself.

    The carry's leading axes are the shared discrete states, then the passive
    continuous states (the durable / outer margin of a NEGM parent), both in
    value-function-array order; the Euler state is the trailing (row) axis. Each
    leading combo holds the terminal utility and its Euler-state gradient
    evaluated at that combo's discrete codes and passive node values. The parent
    integer-indexes the discrete axes and interpolates the passive axes — the
    same alignment the non-terminal child read uses.

    Args:
        functions: The terminal regime's processed functions (params renamed
            to qualified names).
        utility_name: Name of the utility function of the regime's one member.
        state_name: Name of the regime's Euler state (the parent's continuous
            state, gradient and endogenous-grid axis).
        discrete_state_names: Shared discrete-state names in value-function
            (carry leading-axis) order; empty for a single-Euler-state carry.
        passive_state_names: Passive continuous-state names in value-function
            order — carried as interpolated leading axes; empty for a single
            continuous state.
        continuous_state_order: The value-function array's continuous-axis
            order, used to transpose `V_arr` into `(discrete…, passive…,
            Euler)`; empty defaults to `(state_name,)`.

    Returns:
        Producer mapping the state grids, the regime's flat params, and its
        value-function array to the terminal carry.

    """
    utility_func = concatenate_felicity(functions=functions, utility_name=utility_name)
    supplied = frozenset((state_name, *discrete_state_names, *passive_state_names))
    utility_extra_arg_names = tuple(
        name
        for name in inspect.signature(utility_func).parameters
        if name not in supplied
    )
    return _TerminalWealthCarryProducer(
        utility_func=utility_func,
        utility_extra_arg_names=utility_extra_arg_names,
        state_name=state_name,
        discrete_state_names=discrete_state_names,
        passive_state_names=passive_state_names,
        continuous_state_order=continuous_state_order or (state_name,),
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class _TerminalWealthCarryProducer:
    """Carry producer of a terminal regime with one Euler state.

    See `get_terminal_wealth_carry_producer` for the carry's layout.
    """

    utility_func: Callable[..., ScalarFloat]
    """The terminal regime's concatenated utility DAG."""

    utility_extra_arg_names: tuple[ReferenceName, ...]
    """Arguments of `utility_func` beyond the regime's states (its params)."""

    state_name: StateName
    """Name of the regime's Euler state."""

    discrete_state_names: tuple[StateName, ...]
    """Shared discrete-state names in carry leading-axis order."""

    passive_state_names: tuple[StateName, ...]
    """Passive continuous-state names in carry leading-axis order."""

    continuous_state_order: tuple[StateName, ...]
    """The value-function array's continuous-axis order."""

    def __call__(self, *, V_arr: FloatND, **kwargs: EconFunctionArg) -> EGMCarry:
        """Evaluate the terminal value and its Euler-state gradient on the grid."""
        dtype = canonical_float_dtype()
        euler_grid = jnp.asarray(kwargs[self.state_name], dtype=dtype)
        passive_grids = tuple(
            jnp.asarray(kwargs[name], dtype=dtype) for name in self.passive_state_names
        )
        # The utility's further arguments are flat params, `period` and `age`.
        extra = frozendict(
            {name: kwargs[name] for name in self.utility_extra_arg_names}
        )
        discrete_grids = tuple(
            cast("FloatND | IntND", kwargs[name]) for name in self.discrete_state_names
        )
        euler_gradient_at_combo = functools.partial(
            _euler_gradient_at_combo,
            utility_func=self.utility_func,
            state_name=self.state_name,
            discrete_state_names=self.discrete_state_names,
            passive_state_names=self.passive_state_names,
            extra=extra,
            passive_grids=passive_grids,
            euler_grid=euler_grid,
        )
        value = _reorder_terminal_value(
            V_arr=jnp.asarray(V_arr, dtype=dtype),
            n_discrete=len(self.discrete_state_names),
            continuous_state_order=self.continuous_state_order,
            passive_state_names=self.passive_state_names,
            euler_state_name=self.state_name,
        )
        marginal_utility = _grad_over_discrete_combos(
            wealth_gradient_at_combo=euler_gradient_at_combo,
            discrete_grids=discrete_grids,
        )
        leading_shape = value.shape[:-1]
        endog_grid = jnp.broadcast_to(euler_grid, (*leading_shape, euler_grid.shape[0]))
        return EGMCarry(
            endog_grid=endog_grid,
            value=value,
            marginal_utility=jnp.where(
                jnp.isneginf(value), 0.0, marginal_utility
            ).astype(dtype),
            taste_shock_scale=jnp.asarray(0.0, dtype=dtype),
        )


def _euler_gradient_at_combo(
    *,
    discrete_codes: tuple[IntND, ...],
    utility_func: Callable[..., ScalarFloat],
    state_name: StateName,
    discrete_state_names: tuple[StateName, ...],
    passive_state_names: tuple[StateName, ...],
    extra: EconFunctionKwargs,
    passive_grids: tuple[FloatND, ...],
    euler_grid: FloatND,
) -> FloatND:
    """Euler-state gradient block for one shared discrete combo.

    Returns a `(passive…, Euler)` block — the gradient evaluated over the mesh
    of passive node values (leading) and the Euler grid (trailing).
    """
    discrete_kwargs = frozendict(zip(discrete_state_names, discrete_codes, strict=True))
    utility_at_point = functools.partial(
        _terminal_utility_at_point,
        utility_func=utility_func,
        state_name=state_name,
        passive_state_names=passive_state_names,
        discrete_kwargs=discrete_kwargs,
        extra=extra,
    )
    grad_euler = jax.grad(utility_at_point, argnums=0)
    mesh = jnp.meshgrid(*passive_grids, euler_grid, indexing="ij")
    flat = jnp.stack([axis.ravel() for axis in mesh], axis=-1)
    grad_flat = jax.vmap(
        functools.partial(_euler_gradient_at_mesh_row, grad_euler=grad_euler)
    )(flat)
    return grad_flat.reshape(mesh[0].shape)


# keyword-only-exempt: library-callback=jax.grad
def _terminal_utility_at_point(
    euler_value: ScalarFloat,
    passive_values: tuple[ScalarFloat, ...],
    *,
    utility_func: Callable[..., ScalarFloat],
    state_name: StateName,
    passive_state_names: tuple[StateName, ...],
    discrete_kwargs: frozendict[StateName, IntND],
    extra: EconFunctionKwargs,
) -> ScalarFloat:
    """Terminal utility at one Euler-state value and one passive node tuple."""
    passive_kwargs = dict(zip(passive_state_names, passive_values, strict=True))
    return utility_func(
        **{state_name: euler_value},
        **discrete_kwargs,
        **passive_kwargs,
        **extra,
    )


# keyword-only-exempt: library-callback=jax.vmap
def _euler_gradient_at_mesh_row(
    row: FloatND, *, grad_euler: Callable[..., FloatND]
) -> FloatND:
    """Euler-state gradient at one flattened mesh row `(passive…, Euler)`."""
    return grad_euler(row[-1], tuple(row[:-1]))


def get_brute_child_carry_producer(
    *,
    state_name: StateName,
    discrete_state_names: tuple[StateName, ...] = (),
    passive_state_names: tuple[StateName, ...] = (),
    continuous_state_order: tuple[StateName, ...] = (),
) -> EGMCarryProducer:
    """Build the carry producer for a living brute (`GridSearch`) carry target.

    A brute regime an endogenous-grid parent transitions into produces a solved
    value-function array rather than a closed-form value. Its carry holds that
    array as the value rows and the array's gradient with respect to the Euler
    state as the marginal-value-of-resources rows. The carry lives in M-space
    ($R \\equiv M$), so the endogenous grid is the Euler-state grid itself and
    the parent's composed-gradient factor $\\partial R'/\\partial A$ maps it into
    savings space.

    The carry's leading axes are the regime's discrete states (process states
    included, as node-valued discrete dimensions), then its passive continuous
    states, both in value-function-array order; the Euler state trails as the row
    axis. This matches the layout the parent's child read indexes.

    A brute carry's read convention is **bridged by construction**: it
    publishes no breakpoints, so the parent interpolates its value rows
    linearly across any value cliffs between grid nodes. One-sided topology
    cannot be recovered from the finite rows — a sampled row does not identify
    a jump's location between nodes, its side ownership, or whether it is
    institutional or a discrete-choice envelope switch — so sharp semantics
    for a brute child require declaration-published breakpoints or solving
    the child with a topology-publishing solver.

    Args:
        state_name: Name of the regime's Euler state (the parent's continuous
            state, gradient and endogenous-grid axis).
        discrete_state_names: Discrete-state names in value-function (carry
            leading-axis) order; empty for a single-Euler-state carry.
        passive_state_names: Passive continuous-state names in value-function
            order — carried as interpolated leading axes; empty for a single
            continuous state.
        continuous_state_order: The value-function array's continuous-axis
            order, used to transpose `V_arr` into `(discrete…, passive…,
            Euler)`; empty defaults to `(state_name,)`.

    Returns:
        Producer mapping the state grids and the regime's value-function array to
        the brute child's carry.

    """
    return _BruteChildCarryProducer(
        state_name=state_name,
        discrete_state_names=discrete_state_names,
        passive_state_names=passive_state_names,
        continuous_state_order=continuous_state_order or (state_name,),
    )


@dataclass(frozen=True, kw_only=True)
class _BruteChildCarryProducer:
    """Carry producer of a living brute (`GridSearch`) carry target.

    See `get_brute_child_carry_producer` for the carry's layout.
    """

    state_name: StateName
    """Name of the regime's Euler state."""

    discrete_state_names: tuple[StateName, ...]
    """Discrete-state names in carry leading-axis order."""

    passive_state_names: tuple[StateName, ...]
    """Passive continuous-state names in carry leading-axis order."""

    continuous_state_order: tuple[StateName, ...]
    """The value-function array's continuous-axis order."""

    def __call__(self, *, V_arr: FloatND, **kwargs: EconFunctionArg) -> EGMCarry:
        """Carry the solved value array and its Euler-state gradient."""
        dtype = canonical_float_dtype()
        euler_grid = jnp.asarray(kwargs[self.state_name], dtype=dtype)
        value = _reorder_terminal_value(
            V_arr=jnp.asarray(V_arr, dtype=dtype),
            n_discrete=len(self.discrete_state_names),
            continuous_state_order=self.continuous_state_order,
            passive_state_names=self.passive_state_names,
            euler_state_name=self.state_name,
        )
        marginal = _marginal_along_euler_grid(value=value, euler_grid=euler_grid)
        leading_shape = value.shape[:-1]
        endog_grid = jnp.broadcast_to(euler_grid, (*leading_shape, euler_grid.shape[0]))
        return EGMCarry(
            endog_grid=endog_grid,
            value=value,
            marginal_utility=marginal.astype(dtype),
            taste_shock_scale=jnp.asarray(0.0, dtype=dtype),
        )


def _marginal_along_euler_grid(*, value: FloatND, euler_grid: FloatND) -> FloatND:
    """Differentiate a value array along its Euler grid, one-sided at boundaries.

    The marginal value of resources is the value array's slope along the Euler
    grid. Infeasible states carry `-inf`, and a central difference straddling one
    of them says nothing, so each state is differentiated over the neighbours it
    actually has:

    - both neighbours feasible ⇒ the interior second-order stencil, which is what
      `jnp.gradient` computes and is exact for a linear value on any spacing;
    - one neighbour feasible ⇒ the one-sided difference toward it, so the state
      just above a feasibility boundary keeps the derivative it genuinely has;
    - neither ⇒ zero, an isolated feasible state having no slope to report;
    - the state itself infeasible ⇒ zero, so the parent's probability-weighted
      expectation stays finite.

    Returns:
        Array of the same shape as `value` holding the marginal along its last
        axis.
    """
    feasible = jnp.isfinite(value)
    # Differences are taken on a finite stand-in: an infeasible entry never
    # contributes to a selected branch, and substituting zero keeps every
    # unselected branch free of the `nan`/`inf` that would otherwise reach a
    # derivative through this function.
    safe_value = jnp.where(feasible, value, 0.0)

    forward_slope = jnp.diff(safe_value, axis=-1) / jnp.diff(euler_grid)
    zero_pad = jnp.zeros((*value.shape[:-1], 1), dtype=forward_slope.dtype)
    slope_toward_right = jnp.concatenate([forward_slope, zero_pad], axis=-1)
    slope_toward_left = jnp.concatenate([zero_pad, forward_slope], axis=-1)

    false_pad = jnp.zeros((*value.shape[:-1], 1), dtype=bool)
    has_right = jnp.concatenate([feasible[..., 1:], false_pad], axis=-1)
    has_left = jnp.concatenate([false_pad, feasible[..., :-1]], axis=-1)

    interior = jnp.gradient(safe_value, euler_grid, axis=-1)
    one_sided = jnp.where(
        has_right,
        slope_toward_right,
        jnp.where(has_left, slope_toward_left, 0.0),
    )
    marginal = jnp.where(has_left & has_right, jnp.asarray(interior), one_sided)
    return jnp.where(feasible, marginal, 0.0)


def _reorder_terminal_value(
    *,
    V_arr: FloatND,
    n_discrete: int,
    continuous_state_order: tuple[StateName, ...],
    passive_state_names: tuple[StateName, ...],
    euler_state_name: StateName,
) -> FloatND:
    """Transpose `V_arr` into carry layout `(discrete…, passive…, Euler)`.

    `V_arr` has its discrete axes leading, then its continuous axes in
    `continuous_state_order`. The carry wants the passive continuous states
    (in value-function order) before the Euler state, which trails as the row
    axis; the discrete axes keep their leading positions.
    """
    target_continuous = (*passive_state_names, euler_state_name)
    continuous_perm = [
        n_discrete + continuous_state_order.index(name) for name in target_continuous
    ]
    axes = list(range(n_discrete)) + continuous_perm
    return jnp.transpose(V_arr, axes)


def _grad_over_discrete_combos(
    *,
    wealth_gradient_at_combo: Callable[..., FloatND],
    discrete_grids: tuple[FloatND | IntND, ...],
) -> FloatND:
    """Stack the per-combo wealth gradients into the carry's leading-axis shape.

    Iterates the shared discrete grids in Python (their sizes are static), so
    each combo's gradient is a plain `jax.vmap` over the wealth grid. The
    result has the discrete axes leading (in the given order) and the wealth
    axis trailing, matching the value-function array's layout.
    `wealth_gradient_at_combo` is called with the combo's codes as the
    `discrete_codes` keyword argument.
    """
    return _stack_gradient_axis(
        prefix=(),
        remaining=discrete_grids,
        grad_at_combo=wealth_gradient_at_combo,
    )


def _stack_gradient_axis(
    *,
    prefix: tuple[IntND, ...],
    remaining: tuple[FloatND | IntND, ...],
    grad_at_combo: Callable[..., FloatND],
) -> FloatND:
    """Recursively stack one discrete axis of per-combo gradient blocks."""
    if not remaining:
        return grad_at_combo(discrete_codes=prefix)
    head, *tail = remaining
    rows = [
        _stack_gradient_axis(
            prefix=(*prefix, code), remaining=tuple(tail), grad_at_combo=grad_at_combo
        )
        for code in jnp.asarray(head)
    ]
    return jnp.stack(rows, axis=0)
