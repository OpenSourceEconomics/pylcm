"""Average a target's value function over a shock added to one of its states.

A law declared as `lcm.AdditiveShockTransition` reads `next_<state> = base + shock`,
where the shock reads draws of next period's stochastic states. The continuation
then needs `E_k[V(base + shock_k, ...)]` at every source point, and every node of
every draw the shock reads moves the interpolation coordinate.

This module takes the draws the target does not store — transition-local draws,
such as a shock that only the transition reads — out of that per-point
expectation. Once per call it forms, for every combination of the shock's
conditioners and of the stored draws the shock reads,

$$W(z) = \\sum_k w_k V(z + \\text{shock}_k),$$

and the continuation reads `W` at `z = base`: one coordinate per stored node rather
than one per node of every draw. Linear interpolation makes `V` linear between its
grid points `a_j`, so `W` is linear between the merged points `{a_j - shock_k}`.
Storing `W` there is exact, and reading it with the same linear interpolation
reproduces the per-node expectation up to rounding.

The sum over `k` takes the same arithmetic as the ordinary continuation: each node's
read `V(z + shock_k)` is formed first, and the node weights travel as scaled joint
products into `zero_safe_average`. A rare node whose probability the format cannot
hold as a plain number therefore still keeps an infinity standing at it, and still
contributes its share against a large finite value.
"""

import dataclasses
import inspect
import itertools
from collections.abc import Callable
from typing import NoReturn, no_type_check

import jax
import jax.numpy as jnp
import numpy as np
from dags import concatenate_functions, get_free_arguments
from dags.tree import qname_from_tree_path

from _lcm.params.edges import POINTS, target_grid_param_name
from _lcm.probability import is_represented_zero
from _lcm.regime_building.V import (
    VInterpolationInfo,
    _get_coordinate_finder,
    _get_interpolator,
    _get_lookup_function,
    _publish_signature,
)
from _lcm.regime_building.zero_safe import zero_safe_average
from _lcm.transition_plans import (
    LotteryLifetime,
    TargetTransitionPlan,
    TargetTransitionPlans,
)
from _lcm.typing import (
    EconFunctionArg,
    EconFunctionsMapping,
    FunctionName,
    QualifiedName,
    ReferenceName,
    RegimeName,
    StateName,
    TransitionFunction,
    TransitionFunctionName,
)
from _lcm.utils.functools import get_union_of_args
from _lcm.zero_safe import Arithmetic, joint_weight
from lcm.additive_shock_transition import AdditiveShockTransition
from lcm.exceptions import ModelInitializationError
from lcm.grids import IrregSpacedGrid, LinSpacedGrid
from lcm.typing import Float1D, FloatND, Int1D, IntND, ScalarInt, UserFunction

_TIME_NAMES = frozenset({"period", "age"})
# Knots `_merged_knots` adds beyond the merged points, one on each side.
_N_ANCHORS = 2
_HIGHEST = jax.lax.Precision.HIGHEST


def shock_reading_stencil(
    *,
    points: Float1D,
    coordinate: Callable[[FloatND], FloatND],
    shocks: Float1D,
) -> tuple[Float1D, FloatND]:
    """Return the merged points and every shock's interpolation stencil onto them.

    Entry `[j, k, m]` holds the weight the grid's node `j` receives when the
    value is read at merged point `m` plus shock `k`. A second slab marks the
    entries a read reaches under a nonzero interpolation weight, which decides
    whether a non-finite node reaches that read.

    Args:
        points: The grid points, ascending.
        coordinate: Map from a value to its fractional grid coordinate.
        shocks: One shock per node of the averaged draws.

    Returns:
        Tuple of the merged points `[M]` and the stencil `[2, n, K, M]`: the
        interpolation weights and the reach indicator.

    """
    knots = _merged_knots(points=points, shocks=shocks)
    coordinates = jax.vmap(lambda shock: coordinate(knots + shock))(shocks)
    n_points = points.shape[0]
    lower = jnp.clip(jnp.floor(coordinates), 0, n_points - 2).astype(jnp.int32)
    upper_weight = coordinates - lower
    lower_weight = 1 - upper_weight
    nodes = jnp.arange(n_points)[:, None, None]
    is_lower = nodes == lower[None]
    is_upper = nodes == (lower + 1)[None]
    stencil = jnp.where(is_lower, lower_weight[None], 0) + jnp.where(
        is_upper, upper_weight[None], 0
    )
    reach = (is_lower & ~is_represented_zero(lower_weight)[None]) | (
        is_upper & ~is_represented_zero(upper_weight)[None]
    )
    return knots, jnp.stack([stencil, reach.astype(stencil.dtype)])


def apply_averaging(
    *,
    values: FloatND,
    stencil: FloatND,
    coefficients: Float1D,
    shifts: IntND | None,
    subscripts: str,
) -> FloatND:
    """Read values at every shock, then average the reads over the shock's nodes.

    The reads run on the finite values. A read that reaches a `-inf` node under
    a nonzero interpolation weight is `-inf`, and one that reaches any other
    non-finite node is NaN, as an interpolated read touching it is. The average
    over the nodes is `zero_safe_average`: an exactly null node drops out
    whatever it reads, a live node keeps a non-finite read, and scaled weights
    keep a rare node's contribution against a large finite read.

    Args:
        values: The values, holding the grid axis named `n` in `subscripts`.
        stencil: The `[2, ..., n, K, M]` output of `shock_reading_stencil`, with
            any batch axes it shares with `values`.
        coefficients: The `[K]` node weights, or their scaled significands.
        shifts: Each node weight's base-two scale, or `None` when the weights
            are plain numbers.
        subscripts: The `einsum` contraction of `values` with one stencil slab,
            the node axis `z` last in its output.

    Returns:
        The averaged values, the node axis reduced away.

    """
    finite = jnp.isfinite(values)
    reads = jnp.einsum(
        subscripts,
        jnp.where(finite, values, 0),
        stencil[0],
        precision=_HIGHEST,
    )
    reach = stencil[1]
    infeasible = (
        jnp.einsum(
            subscripts,
            jnp.isneginf(values).astype(reach.dtype),
            reach,
            precision=_HIGHEST,
        )
        > 0
    )
    undefined = (
        jnp.einsum(
            subscripts,
            (~finite & ~jnp.isneginf(values)).astype(reach.dtype),
            reach,
            precision=_HIGHEST,
        )
        > 0
    )
    reads = jnp.where(infeasible, -jnp.inf, reads)
    reads = jnp.where(undefined, jnp.nan, reads)
    return zero_safe_average(a=reads, weights=coefficients, shifts=shifts, axis=-1)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ShockAveragePlan:
    """How one target's continuation averages its value over an additive shock."""

    law: AdditiveShockTransition
    """The declared law."""
    law_name: TransitionFunctionName
    """The `next_<state>` name of the law."""
    state_name: StateName
    """The target's continuous state the shock is added to."""
    conditioners: tuple[tuple[str, tuple[int | bool, ...]], ...]
    """The declared conditioners the shock reads, each with its support."""
    function_conditioners: tuple[str, ...]
    """The conditioners that are functions, evaluated with the next states."""
    integrated_draws: tuple[TransitionFunctionName, ...]
    """Transition-local draws the shock reads, averaged into the stored value."""
    kept_draws: tuple[TransitionFunctionName, ...]
    """Stored draws the shock reads, each an axis of the target's value."""
    shock_param_names: tuple[QualifiedName, ...]
    """What the shock reads besides its conditioners and the draws."""


def plan_shock_average(
    *,
    target_regime_name: RegimeName,
    bundle: frozendict[TransitionFunctionName, TransitionFunction],
    functions: EconFunctionsMapping,
    transition_plans: TargetTransitionPlans,
    v_interpolation_info: VInterpolationInfo,
    lottery_variables: tuple[TransitionFunctionName, ...],
    dependencies_by_law: frozendict[TransitionFunctionName, frozenset[str]],
    allowed_inputs: frozenset[str] | None,
    co_map_state_names: tuple[StateName, ...],
) -> ShockAveragePlan | None:
    """Return how a target averages over its additive shock, or `None` without one.

    Args:
        target_regime_name: Regime the continuation leads into.
        bundle: This target's unqualified `next_<state>` transition functions.
        functions: Immutable mapping of function names to internal user functions.
        transition_plans: Immutable mapping of target regime names to their
            transition laws.
        v_interpolation_info: The target's V-interpolation info.
        lottery_variables: The target's stochastic `next_<state>` names.
        dependencies_by_law: Per draw-dependent law, the draws it reads.
        allowed_inputs: Names the shock may read besides its conditioners, the
            draws and the time coordinates: the source's parameters. `None`
            skips that check.
        co_map_state_names: States whose axes are sliced off the value array.

    Returns:
        The plan, or `None` when no law is an additive shock transition or the
        target's coordinate map has no established physical piecewise-linear
        interpolation and end-segment extrapolation contract.

    Raises:
        ModelInitializationError: If the declaration cannot be averaged exactly.

    """
    laws = {
        name: law
        for name, law in bundle.items()
        if isinstance(law, AdditiveShockTransition)
    }
    if not laws:
        return None
    if len(laws) > 1:
        _fail(
            target_regime_name=target_regime_name,
            reason=f"is declared on several laws, {sorted(laws)}",
        )
    ((law_name, law),) = laws.items()
    state_name = law_name.removeprefix("next_")
    if state_name not in v_interpolation_info.continuous_states:
        _fail(
            target_regime_name=target_regime_name,
            reason=(
                f"is added to '{state_name}', which the target does not carry "
                "as a continuous state"
            ),
        )
    if state_name in co_map_state_names:
        _fail(
            target_regime_name=target_regime_name,
            reason=f"is added to the sliced axis '{state_name}'",
        )

    integrated, kept = _split_shock_draws(
        target_regime_name=target_regime_name,
        law_name=law_name,
        plans=transition_plans[target_regime_name],
        v_interpolation_info=v_interpolation_info,
        lottery_variables=lottery_variables,
        dependencies_by_law=dependencies_by_law,
        allowed_inputs=allowed_inputs,
        co_map_state_names=co_map_state_names,
    )

    base_reads = _reads(functions=functions, bundle=bundle, targets=(law.base,))
    if base_reads & set(lottery_variables):
        _fail(
            target_regime_name=target_regime_name,
            reason=(
                f"has a base '{law.base}' that reads the draws "
                f"{sorted(base_reads & set(lottery_variables))}"
            ),
        )

    shock_args = get_union_of_args(_shock_function(functions=functions, law=law))
    # The averaged value's leading axes follow the order in which the shock's
    # signatures declare its inputs, not the written order of `conditioners`.
    conditioners = tuple(
        (name, law.conditioners[name])
        for name in _declared_reads(functions=functions, name=law.shock)
        if name in law.conditioners and name in shock_args
    )
    shock_param_names = tuple(
        sorted(shock_args - set(law.conditioners) - set(lottery_variables))
    )
    if allowed_inputs is not None:
        unexplained = sorted(set(shock_param_names) - allowed_inputs - _TIME_NAMES)
        if unexplained:
            _fail(
                target_regime_name=target_regime_name,
                reason=(
                    f"reads the source's {unexplained} through '{law.shock}'; declare "
                    "each such input, or a function of it, as a conditioner with its "
                    "finite support"
                ),
            )
    function_conditioners = tuple(name for name, _ in conditioners if name in functions)
    conditioner_reads = _reads(
        functions=functions, bundle=bundle, targets=function_conditioners
    )
    if conditioner_reads & set(lottery_variables):
        _fail(
            target_regime_name=target_regime_name,
            reason=(
                f"has conditioners {list(function_conditioners)} that read the draws "
                f"{sorted(conditioner_reads & set(lottery_variables))}"
            ),
        )
    # Merged physical knots preserve the ordinary reader only when the complete
    # coordinate geometry is linear between these nodes and uses the endpoint
    # segments outside them. LogSpacedGrid has further virtual geometric cells;
    # arbitrary subclasses can change coordinate semantics as well. Keep the
    # ordinary law/draw reader for every grid outside this explicit contract.
    # All declaration/dependency validation above still runs before fallback.
    if type(v_interpolation_info.continuous_states[state_name]) not in (
        LinSpacedGrid,
        IrregSpacedGrid,
    ):
        return None
    return ShockAveragePlan(
        law=law,
        law_name=law_name,
        state_name=state_name,
        conditioners=conditioners,
        function_conditioners=function_conditioners,
        integrated_draws=integrated,
        kept_draws=kept,
        shock_param_names=shock_param_names,
    )


def _split_shock_draws(
    *,
    target_regime_name: RegimeName,
    law_name: TransitionFunctionName,
    plans: TargetTransitionPlan,
    v_interpolation_info: VInterpolationInfo,
    lottery_variables: tuple[TransitionFunctionName, ...],
    dependencies_by_law: frozendict[TransitionFunctionName, frozenset[str]],
    allowed_inputs: frozenset[str] | None,
    co_map_state_names: tuple[StateName, ...],
) -> tuple[tuple[TransitionFunctionName, ...], tuple[TransitionFunctionName, ...]]:
    """Split the draws a shock reads into those averaged and those kept as axes.

    Returns:
        Tuple of the averaged draws and the kept draws, in lottery order.

    Raises:
        ModelInitializationError: If a kept draw has no nodes to index, or an
            averaged draw is read by another law too.

    """
    read_draws = dependencies_by_law.get(law_name, frozenset())
    # A draw the transition alone makes, with probabilities no source point
    # moves, is averaged into the stored value. Every other draw the shock reads
    # keeps its node axis, and the averaged value gets one axis per node.
    integrated = tuple(
        name
        for name in lottery_variables
        if name in read_draws
        and plans.lotteries[name].lifetime is LotteryLifetime.TRANSITION_LOCAL
        and _reads_only(
            func=plans.lotteries[name].probabilities, allowed_inputs=allowed_inputs
        )
    )
    kept = tuple(
        name
        for name in lottery_variables
        if name in read_draws and name not in integrated
    )
    for name in kept:
        state = name.removeprefix("next_")
        is_axis = (
            plans.lotteries[name].lifetime is not LotteryLifetime.TRANSITION_LOCAL
            and state in v_interpolation_info.discrete_states
            and state not in co_map_state_names
        )
        is_local = (
            plans.lotteries[name].lifetime is LotteryLifetime.TRANSITION_LOCAL
            and plans.lotteries[name].support_provider_name is not None
            and _reads_only(
                func=plans.lotteries[name].support_provider,
                allowed_inputs=allowed_inputs,
            )
        )
        if not (is_axis or is_local):
            _fail(
                target_regime_name=target_regime_name,
                reason=(
                    f"reads the draw '{name}', which is neither an axis of the "
                    "target's value nor drawn on nodes no source point moves"
                ),
            )
    for other, draws in dependencies_by_law.items():
        shared = sorted(draws & set(integrated))
        if other != law_name and shared:
            _fail(
                target_regime_name=target_regime_name,
                reason=(
                    f"averages {shared} into the stored value, but '{other}' reads "
                    "them too, so the draw would no longer be shared"
                ),
            )

    return integrated, kept


def get_shock_average_reader(
    *,
    plan: ShockAveragePlan,
    arithmetic: Arithmetic,
    functions: EconFunctionsMapping,
    target_regime_name: RegimeName,
    transition_plans: TargetTransitionPlans,
    v_interpolation_info: VInterpolationInfo,
    co_map_state_names: tuple[StateName, ...],
    V_arr_name: str,
) -> _ShockAverageReader:
    """Build the reader of one target's value averaged over its shock.

    Args:
        plan: How the target averages over its shock.
        arithmetic: How the average over the draws' nodes is computed.
        functions: Immutable mapping of function names to internal user functions.
        target_regime_name: Regime the continuation leads into.
        transition_plans: Immutable mapping of target regime names to their
            transition laws.
        v_interpolation_info: The target's V-interpolation info.
        co_map_state_names: States whose axes are sliced off the value array.
        V_arr_name: Name under which the target's value array arrives.

    Returns:
        The reader, called at one node of the target's remaining lottery axes.

    """
    plans = transition_plans[target_regime_name]
    grid = v_interpolation_info.continuous_states[plan.state_name]
    runtime_points = isinstance(grid, IrregSpacedGrid) and grid.pass_points_at_runtime
    n_points = grid.n_points if runtime_points else len(grid.to_jax())
    n_nodes = int(
        np.prod(
            [
                plans.lotteries[name].support_signature.size
                for name in plan.integrated_draws
            ]
        )
    )
    array_state_names = tuple(
        name
        for name in v_interpolation_info.state_names
        if name not in co_map_state_names
    )
    averaged_name = f"averaged_{plan.state_name}"
    averaged_coordinate = f"next_{averaged_name}"
    averaged_points = qname_from_tree_path((averaged_name, "points"))
    condition_index_names = tuple(f"__{name}_index__" for name, _ in plan.conditioners)
    # The averaged value carries the conditioners' axes ahead of the target's
    # own, all read by index, so one gather picks the cell a read needs.
    funcs: dict[str, Callable[..., FloatND]] = {
        "__interpolation_data__": _get_lookup_function(
            array_name=V_arr_name,
            axis_names=(
                *condition_index_names,
                *(
                    name
                    for name in plan.kept_draws
                    if plans.lotteries[name].lifetime
                    is LotteryLifetime.TRANSITION_LOCAL
                ),
                *(
                    f"next_{name}"
                    for name in array_state_names
                    if name in v_interpolation_info.discrete_states
                ),
            ),
        )
    }
    continuous_coordinates = []
    for name in array_state_names:
        if name == plan.state_name:
            funcs[f"__{averaged_name}_coord__"] = _get_coordinate_finder(
                in_name=averaged_coordinate,
                grid=IrregSpacedGrid(n_points=n_points * n_nodes + _N_ANCHORS),
            )
            continuous_coordinates.append(f"__{averaged_name}_coord__")
        elif name in v_interpolation_info.continuous_states:
            funcs[f"__{name}_coord__"] = _get_coordinate_finder(
                in_name=f"next_{name}",
                grid=v_interpolation_info.continuous_states[name],
                points_regime=target_regime_name,
            )
            continuous_coordinates.append(f"__{name}_coord__")
    funcs["__fval__"] = _get_interpolator(
        name_of_values_on_grid="__interpolation_data__",
        axis_names=tuple(continuous_coordinates),
    )
    inner = concatenate_functions(
        functions=funcs, targets="__fval__", set_annotations=True
    )
    inner_args = frozenset(get_union_of_args(inner))
    points_param = (
        target_grid_param_name(
            target=target_regime_name, state=plan.state_name, param=POINTS
        )
        if runtime_points
        else None
    )
    integrated = tuple(
        _IntegratedDraw(
            name=name,
            weight_name=plans.lotteries[name].weight_name,
            support_name=_support_name(
                target_regime_name=target_regime_name,
                name=name,
                support_name=plans.lotteries[name].support_provider_name,
            ),
        )
        for name in plan.integrated_draws
    )
    kept = tuple(
        _KeptDraw(
            name=name,
            state_name=None,
            size=plans.lotteries[name].support_signature.size,
            node_values=None,
            support_name=plans.lotteries[name].support_provider_name,
        )
        if plans.lotteries[name].lifetime is LotteryLifetime.TRANSITION_LOCAL
        else _KeptDraw(
            name=name,
            state_name=name.removeprefix("next_"),
            size=len(
                v_interpolation_info.discrete_states[
                    name.removeprefix("next_")
                ].to_jax()
            ),
            node_values=v_interpolation_info.discrete_states[
                name.removeprefix("next_")
            ].to_jax(),
            support_name=None,
        )
        for name in plan.kept_draws
    )
    arg_names = sorted(
        (inner_args - {averaged_coordinate, averaged_points, *condition_index_names})
        | {plan.law.base, *(name for name, _ in plan.conditioners)}
        | {draw.weight_name for draw in integrated}
        | {draw.support_name for draw in integrated}
        | {draw.support_name for draw in kept if draw.support_name is not None}
        | {draw.name for draw in kept}
        | set(plan.shock_param_names)
        | ({points_param} if points_param is not None else set())
    )
    return _ShockAverageReader(
        inner=inner,
        inner_args=inner_args,
        V_arr_name=V_arr_name,
        averaged_coordinate=averaged_coordinate,
        averaged_points=averaged_points,
        condition_index_names=condition_index_names,
        base_name=plan.law.base,
        array_state_names=array_state_names,
        state_name=plan.state_name,
        find_coordinate=_get_coordinate_finder(
            in_name=f"next_{plan.state_name}",
            grid=grid,
            points_regime=target_regime_name,
        ),
        grid_points=None if runtime_points else grid.to_jax(),
        points_param=points_param,
        conditioners=plan.conditioners,
        kept=kept,
        integrated=integrated,
        shock=_shock_function(functions=functions, law=plan.law),
        shock_param_names=plan.shock_param_names,
        arithmetic=arithmetic,
        arg_names=tuple(arg_names),
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _IntegratedDraw:
    """A transition-local draw averaged into the stored value."""

    name: TransitionFunctionName
    """The draw's `next_<state>` name, under which the shock reads its value."""
    weight_name: str
    """Argument carrying the draw's node probabilities."""
    support_name: str
    """Argument carrying the draw's node values."""


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _KeptDraw:
    """A stored draw the shock reads, an axis of the target's value."""

    name: TransitionFunctionName
    """The draw's `next_<state>` name; its argument is the node index."""
    state_name: StateName | None
    """The target state whose axis the draw indexes, or `None` for a draw the
    transition alone makes, which gets an axis of its own."""
    size: int
    """The number of the draw's nodes."""
    node_values: Float1D | Int1D | None
    """A stored draw's node values (category codes or process nodes)."""
    support_name: str | None
    """Argument carrying a transition-local draw's node values."""


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _ShockAverageReader:
    """Read a target's value averaged over an additive shock, at one node."""

    inner: Callable[..., FloatND]
    """Interpolator of the averaged value on the merged points."""
    inner_args: frozenset[ReferenceName]
    """Every argument `inner` reads."""
    V_arr_name: str
    """Argument carrying the target's value array."""
    averaged_coordinate: str
    """Argument of `inner` taking the base."""
    averaged_points: str
    """Argument of `inner` taking the merged points."""
    condition_index_names: tuple[str, ...]
    """Arguments of `inner` taking each conditioner's index in its support."""
    base_name: str
    """Argument carrying the base."""
    array_state_names: tuple[StateName, ...]
    """States of the received value array, in axis order."""
    state_name: StateName
    """The state the shock is added to."""
    find_coordinate: Callable[..., FloatND]
    """The coordinate finder of the state's grid."""
    grid_points: Float1D | None
    """The state's grid points, or `None` when they arrive at runtime."""
    points_param: str | None
    """Argument carrying the state's runtime grid points, if any."""
    conditioners: tuple[tuple[str, tuple[int | bool, ...]], ...]
    """The shock's conditioners with their supports."""
    kept: tuple[_KeptDraw, ...]
    """Stored draws the shock reads."""
    integrated: tuple[_IntegratedDraw, ...]
    """Transition-local draws averaged into the stored value."""
    shock: Callable[..., FloatND]
    """The shock as a function of conditioners, draws and parameters."""
    shock_param_names: tuple[QualifiedName, ...]
    """What the shock reads besides its conditioners and the draws."""
    arithmetic: Arithmetic
    """How the average over the draws' nodes is computed."""
    arg_names: tuple[ReferenceName, ...]
    """The published argument names."""

    def __post_init__(self) -> None:
        _publish_signature(
            target=self,
            args=tuple((arg, "FloatND") for arg in self.arg_names),
            return_annotation="FloatND",
            name="read_shock_average",
        )

    @no_type_check
    def __call__(self, **kwargs: EconFunctionArg) -> FloatND:
        averaged, knots = self._average(frozendict(kwargs))
        condition_index = []
        known = jnp.ones((), dtype=bool)
        for name, support in self.conditioners:
            matches = jnp.asarray(kwargs[name]) == jnp.asarray(support)
            condition_index.append(jnp.argmax(matches).astype(jnp.int32))
            known = known & jnp.any(matches)
        kept_index = [
            jnp.asarray(kwargs[draw.name]).astype(jnp.int32) for draw in self.kept
        ]
        inner_kwargs = {
            name: kwargs[name] for name in self.inner_args if name in kwargs
        }
        inner_kwargs[self.V_arr_name] = averaged
        inner_kwargs[self.averaged_coordinate] = kwargs[self.base_name]
        inner_kwargs[self.averaged_points] = knots[(*condition_index, *kept_index)]
        inner_kwargs.update(
            zip(self.condition_index_names, condition_index, strict=True)
        )
        return jnp.where(known, self.inner(**inner_kwargs), jnp.nan)

    @no_type_check
    def _average(
        self, kwargs: frozendict[ReferenceName, EconFunctionArg]
    ) -> tuple[FloatND, FloatND]:
        """Return the averaged value and its merged points for every combination.

        The averaged value carries the conditioners' supports as leading axes,
        then the received value array's axes with the shock's state replaced by
        the merged points. The merged points carry the conditioners' axes and
        one axis per stored draw the shock reads. Neither depends on the source
        point, so under the point map both are formed once.
        """
        values = kwargs[self.V_arr_name]
        fixed = {name: kwargs[name] for name in self.shock_param_names}

        supports = [support for _, support in self.conditioners]
        combos = list(itertools.product(*supports))
        # Integer codes take the engine's integer dtype, booleans stay booleans,
        # matching the values the conditioners take at a source point.
        condition_values = {
            name: jnp.asarray(
                [combo[i] for combo in combos],
                dtype=bool if isinstance(support[0], bool) else jnp.int32,
            )
            for i, (name, support) in enumerate(self.conditioners)
        }
        kept_sizes = [draw.size for draw in self.kept]
        kept_combos = list(itertools.product(*(range(n) for n in kept_sizes)))
        kept_values = {
            draw.name: (
                draw.node_values
                if draw.support_name is None
                else kwargs[draw.support_name]
            )[np.asarray([combo[i] for combo in kept_combos], dtype=np.int32)]
            for i, draw in enumerate(self.kept)
        }
        if self.integrated:
            node_values = jnp.meshgrid(
                *(kwargs[draw.support_name] for draw in self.integrated),
                indexing="ij",
            )
            node_weights = jnp.meshgrid(
                *(kwargs[draw.weight_name] for draw in self.integrated),
                indexing="ij",
            )
            draw_values = {
                draw.name: grid.ravel()
                for draw, grid in zip(self.integrated, node_values, strict=True)
            }
            # A product of normal marginals can fall below every representable
            # magnitude; `joint_weight` keeps such a node possible.
            coefficients, shift = joint_weight(
                factors=jnp.stack([w.ravel() for w in node_weights]),
                arithmetic=self.arithmetic,
            )
            shifts = (
                None if shift is None else jnp.broadcast_to(shift, coefficients.shape)
            )
        else:
            draw_values = {}
            coefficients = jnp.ones(1, dtype=values.dtype)
            shifts = None

        def shock_at(
            *, combo: ScalarInt, kept_combo: ScalarInt, node: ScalarInt
        ) -> FloatND:
            return self.shock(
                **{name: v[combo] for name, v in condition_values.items()},
                **{name: v[kept_combo] for name, v in kept_values.items()},
                **{name: v[node] for name, v in draw_values.items()},
                **fixed,
            )

        n_nodes = coefficients.shape[0]
        shape = (len(combos), len(kept_combos), n_nodes)
        grid = jnp.meshgrid(
            *(jnp.arange(n, dtype=jnp.int32) for n in shape), indexing="ij"
        )
        combo_axis, kept_axis, node_axis = (axis.ravel() for axis in grid)
        # `vmap` maps every keyword argument over its leading axis.
        shocks = jax.vmap(shock_at)(
            combo=combo_axis, kept_combo=kept_axis, node=node_axis
        ).reshape(shape)
        points = (
            kwargs[self.points_param]
            if self.points_param is not None
            else self.grid_points
        )
        points_kwargs = (
            {self.points_param: points} if self.points_param is not None else {}
        )

        def coordinate(value: FloatND) -> FloatND:
            return self.find_coordinate(
                **{f"next_{self.state_name}": value}, **points_kwargs
            )

        def stencil_at(shocks_row: Float1D) -> tuple[Float1D, FloatND]:
            return shock_reading_stencil(
                points=points, coordinate=coordinate, shocks=shocks_row
            )

        knots, stencil = jax.vmap(jax.vmap(stencil_at))(shocks)
        condition_sizes = [len(support) for support in supports]
        n_knots = knots.shape[-1]
        knots = knots.reshape(*condition_sizes, *kept_sizes, n_knots)
        stencil = jnp.moveaxis(stencil, 2, 0).reshape(
            2, *condition_sizes, *kept_sizes, len(points), n_nodes, n_knots
        )
        return (
            apply_averaging(
                values=values,
                stencil=stencil,
                coefficients=coefficients,
                shifts=shifts,
                subscripts=self._subscripts(n_conditions=len(condition_sizes)),
            ),
            knots,
        )

    def _subscripts(self, *, n_conditions: int) -> str:
        """Return the contraction of the value array with one stencil slab.

        The shock's node axis is `z`, kept last in the output so the average
        over the nodes reduces it.
        """
        letters = iter("abcdefghijklopqrstuvwxyABCDEFGHIJKLOPQRSTUVWXY")
        condition_letters = "".join(next(letters) for _ in range(n_conditions))
        axis_letters = {name: next(letters) for name in self.array_state_names}
        axis_letters[self.state_name] = "n"
        value_letters = "".join(axis_letters[name] for name in self.array_state_names)
        kept_letters = "".join(
            axis_letters[draw.state_name]
            if draw.state_name is not None
            else next(letters)
            for draw in self.kept
        )
        local_letters = "".join(
            letter
            for letter, draw in zip(kept_letters, self.kept, strict=True)
            if draw.state_name is None
        )
        output_letters = (
            condition_letters + local_letters + value_letters.replace("n", "m")
        )
        return (
            f"{value_letters},{condition_letters}{kept_letters}nzm->{output_letters}z"
        )


def _merged_knots(*, points: Float1D, shocks: Float1D) -> Float1D:
    """Return `{a_j - shock_k}` ascending, framed by two anchors a span away.

    Below the smallest merged point every term of the average extrapolates along
    the grid's first segment, and above the largest along its last, so the
    average is linear in both regions and a point placed there costs no
    exactness. Every coincident copy moves above the top. One anchor sits a
    span below the smallest point and one a span above the largest: a read
    beyond the merged points then extrapolates along a segment as long as the
    grid, not along the shortest gap between two merged points, whose rounded
    endpoint values would set the slope.
    """
    merged = jnp.sort((points[:, None] - shocks[None, :]).ravel())
    is_copy = jnp.concatenate([jnp.zeros(1, dtype=bool), merged[1:] <= merged[:-1]])
    bottom = merged[0]
    top = merged[-1]
    span = top - bottom + 1
    lifted = top + span * jnp.cumsum(is_copy).astype(merged.dtype)
    knots = jnp.sort(jnp.where(is_copy, lifted, merged))
    return jnp.concatenate([(bottom - span)[None], knots, (knots[-1] + span)[None]])


def _shock_function(
    *, functions: EconFunctionsMapping, law: AdditiveShockTransition
) -> Callable[..., FloatND]:
    """Return the shock as a function of its conditioners, draws and parameters."""
    return concatenate_functions(
        functions={
            name: func
            for name, func in functions.items()
            if name not in law.conditioners
        },
        targets=law.shock,
        enforce_signature=False,
        set_annotations=True,
    )


def _declared_reads(
    *,
    functions: EconFunctionsMapping,
    name: FunctionName,
    seen: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Return every name `name` reads, directly or through helpers.

    Depth first through each function's declared parameters, so the order is the
    signatures' and no mapping's.
    """
    reads = seen
    for arg in get_free_arguments(functions[name]):
        if arg not in reads:
            reads = (*reads, arg)
            if arg in functions:
                reads = _declared_reads(functions=functions, name=arg, seen=reads)
    return reads


def _reads(
    *,
    functions: EconFunctionsMapping,
    bundle: frozendict[TransitionFunctionName, TransitionFunction],
    targets: tuple[FunctionName | TransitionFunctionName, ...],
) -> frozenset[str]:
    """Return every input the targets read, through helpers."""
    if not targets:
        return frozenset()
    func = concatenate_functions(
        functions=dict(bundle) | dict(functions),
        targets=list(targets),
        return_type="dict",
        return_immutables=True,
        enforce_signature=False,
    )
    return frozenset(inspect.signature(func).parameters)


def _reads_only(
    *, func: UserFunction | None, allowed_inputs: frozenset[str] | None
) -> bool:
    """Return whether a function reads nothing but parameters and time."""
    if allowed_inputs is None or not callable(func):
        return False
    return get_union_of_args(func) <= allowed_inputs | _TIME_NAMES


def _support_name(
    *, target_regime_name: RegimeName, name: str, support_name: str | None
) -> str:
    """Return the argument carrying a transition-local draw's node values."""
    if support_name is None:
        _fail(
            target_regime_name=target_regime_name,
            reason=(
                f"averages the draw '{name}', whose node values no function supplies"
            ),
        )
    return support_name


def _fail(*, target_regime_name: RegimeName, reason: str) -> NoReturn:
    msg = (
        f"The additive shock transition toward regime '{target_regime_name}' "
        f"{reason}. The average over the shock is exact only when the law is "
        "`base + shock`, the base reads no draw, and the shock reads nothing but "
        "its declared conditioners, next period's draws, the period or age, and "
        "parameters."
    )
    raise ModelInitializationError(msg)
