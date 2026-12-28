"""The default grid-search solver.

`GridSearch` runs the max-Q-over-a grid search. Its `build_period_kernels`
returns one `PeriodKernel` per period. Eligible ordinary hard-max kernels declare their
canonical action product for blockwise execution, and the engine binds the block width
before lowering. EV1 kernels deliberately retain their canonical dense reduction
order. Each streamed period program also names its exact value-input artifacts and
argument paths so the engine can resolve their transfers.
Fixed distributed states co-map ordinary continuation leaves with the streamed state
cell. Co-map routes with separate same-period or edge-reference value channels retain
the dense kernel. The adapter assembles the resulting `KernelOutput` outside JIT.

The max-Q kernel-building imports are function-local so
the public `lcm.solvers` façade stays a thin re-export that pulls in no
numerical engine modules.
"""

import functools
import inspect
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Annotated, cast

import jax
import jax.numpy as jnp
from beartype import beartype
from beartype.vale import Is
from dags import with_signature

from _lcm.beartype_conf import REGIME_CONF
from _lcm.constraints.routes import (
    ConstraintRoute,
    ConstraintRouteKey,
    ConstraintSite,
)
from _lcm.continuation import EGMContinuationLayout
from _lcm.engine import (
    CurrentIIDPlan,
    StateActionSpace,
    _build_regime_sharding,
    _RegimeSharding,
    placed_devices_for_ids,
)
from _lcm.execution.core_program import (
    CoreArguments,
    CoreBuildContext,
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    InvariantBinding,
    ReducedAxis,
    SolveBuildContext,
    TiledOutputAxis,
    ValueRead,
    solve_context,
)
from _lcm.execution.invariant_blocks import block_state_action_space
from _lcm.execution.output_layout import (
    VALUE,
    StateAxesLeading,
)
from _lcm.execution.value_transfer import (
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueConsumerAddress,
    ValueInputChannel,
)
from _lcm.params.edges import regime_kernel_params
from _lcm.solution.action_reduction import (
    COLLECTIVE_HARD_MAX_REDUCTION,
)
from _lcm.solution.continuation_reads import rekeyed_value_reads
from _lcm.solution.contract import (
    ConstraintRouteContext,
    ContinuationPayload,
    PeriodKernel,
    SolutionKernels,
    Solver,
    SolverBuildContext,
    simulation_route,
)
from _lcm.solution.dcegm import CELL_AXIS
from _lcm.solution.feasibility import (
    BoundedResult,
    BoundInputStatus,
    CountedGridSearch,
    FeasibilityCount,
    FeasibilityKernelOutput,
    _fail_if_feasibility_count_exceeds_capacity,
    get_feasibility_count_dtype,
    output_channels,
)
from _lcm.time import TimeAxis, landing_step
from _lcm.transition_plans import SupportOrigin
from _lcm.typing import (
    ArgumentTree,
    FlatParams,
    LandingCheck,
    PytreeValue,
    QAndFArg,
    QAndFFunction,
    ReferenceName,
    RegimeName,
    StateName,
    ValueTemplate,
)
from _lcm.utils.containers import by_position
from lcm._solver_api.capabilities import SolverExecutionCapabilities
from lcm.exceptions import ExecutionPlanningError, ModelInitializationError
from lcm.solver_api import KernelOutput
from lcm.typing import (
    FloatND,
    IntND,
    ScalarBool,
)
lazy from _lcm.current_iid import (
    CURRENT_IID_ARGUMENT,
    CURRENT_IID_NODES_ARGUMENT,
    CURRENT_IID_ROWS_ARGUMENT,
)
lazy from _lcm.regime_building.age_normalization import continuation_info_lookup
lazy from _lcm.regime_building.decoupled import get_decoupled_max_Q_over_a
lazy from _lcm.regime_building.max_Q_over_a import (
    continuation_in_axes,
    get_action_partitioned_max_Q_over_a,
    get_max_Q_over_a,
    get_streaming_max_Q_over_a,
)
lazy from _lcm.regime_building.Q_and_F import has_objective_profile, runtime_bound_specs
lazy from _lcm.solution.action_refinement import action_refinement
lazy from _lcm.solution.landing_counts import (
    LandingCountedGridSearch,
    fail_on_reached_landings,
    get_landing_counting_max_Q_over_a,
    landing_checks_of,
)

# Planner name of the flattened Cartesian action axis grid search reduces.
ACTION_PRODUCT_AXIS = "action_product"

_ACTION_WIDTH_KEYWORD = "_lcm_action_block_width"
_CELL_WIDTH_KEYWORD = "_lcm_cell_width"
_CORE_RUNTIME_ARG_NAMES = frozenset(
    {
        "next_regime_to_V_arr",
        "edge_reference_regime_to_V_arr",
        "edge_reference_regime_to_params",
        "period",
        "age",
    }
)


class _ActionStreamingDisposition(StrEnum):
    """Why one GridSearch solve route streams actions or keeps the dense core."""

    STREAMED = "streamed"
    DENSE_EV1_NONCANONICAL = "deliberately_dense:ev1_canonical_reduction_order"
    DENSE_TRIVIAL_ACTION_PRODUCT = "deliberately_dense:trivial_action_product"
    DENSE_CO_MAP_REFERENCE_CHANNEL = (
        "deliberately_dense:co_map_with_separate_reference_channel"
    )
    DENSE_OFF_GRID_RAISE_COUNT = "deliberately_dense:off_grid_raise_count"
    DENSE_DECOUPLED = "deliberately_dense:decoupled"
    UNSUPPORTED_EV1_WITHOUT_DISCRETE_ACTION = "unsupported:ev1_without_discrete_action"

    @property
    def category(self) -> str:
        """Return the stable streamed/deliberately-dense/unsupported category."""
        return self.value.partition(":")[0]


def _select_action_width_keyword(*, context: SolverBuildContext) -> str:
    """Choose a deterministic planner keyword outside the model namespace."""
    return _select_width_keyword(context=context, prefix=_ACTION_WIDTH_KEYWORD)


def _select_cell_width_keyword(*, context: SolverBuildContext) -> str:
    """Choose the state-cell width keyword outside every model input namespace."""
    return _select_width_keyword(context=context, prefix=_CELL_WIDTH_KEYWORD)


def _select_width_keyword(*, context: SolverBuildContext, prefix: str) -> str:
    """Select an unoccupied deterministic suffix for a planner-owned width."""
    occupied = set(_CORE_RUNTIME_ARG_NAMES)
    occupied.update(context.flat_param_names)
    occupied.update(context.state_action_space.action_names)
    occupied.update(context.state_action_space.state_names)
    for Q_and_F in context.Q_and_F_functions.values():
        occupied.update(inspect.signature(Q_and_F).parameters)
    occupied.update(context.pareto_weights.param_names)

    candidate = prefix
    suffix = 0
    while candidate in occupied:
        suffix += 1
        candidate = f"{prefix}_{suffix}"
    return candidate


type _ProgramKey = tuple[int, frozendict[RegimeName, tuple[StateName, ...]]]


def _co_map_target_states(
    *, context: SolverBuildContext, step: int, target_regimes: tuple[RegimeName, ...]
) -> frozendict[RegimeName, tuple[StateName, ...]]:
    """Read each continuation layout on its target-period grid."""
    if not context.co_map_state_names:
        return frozendict()
    target_info = continuation_info_lookup(
        period_to_regime_v_interp=context.period_to_regime_v_interp,
        regime_to_v_interpolation_info=context.regime_to_v_interpolation_info,
    )(step)
    return frozendict({name: target_info[name].state_names for name in target_regimes})


# `True` is an `int`, but it is not a number of steps.
type _StepCount = Annotated[
    int, Is[lambda steps: not isinstance(steps, bool) and steps >= 0]
]


@beartype(conf=REGIME_CONF)
@dataclass(frozen=True, kw_only=True)
class GridSearch(Solver):
    """Grid-search solver over the full state-action product (the default)."""

    action_refinement_steps: _StepCount = field(
        default=0, metadata={"fingerprint_omit_if_default": True}
    )
    """How many steps improve the continuous actions between the grid's points.

    `0` chooses every action from its grid. With `n` steps, the search over the grid
    is followed, at each state, by a search between the chosen point of each
    continuous action and its two neighbours on the grid; discrete actions stay as
    chosen. Each step halves the distance between the points around the best one, so
    the last distance is the grid's divided by `2 ** n`. Solve, simulation and
    `Model.lookup_policy` run the same search. The refined action satisfies the
    constraints, and its value is never below the grid's: if the search finds
    nothing better, the grid point stays.

    The search finds the best action between the neighbours if the action value has
    one peak there. It costs `(2 * n + 3) ** d` more evaluations of the action value
    at each state, with `d` continuous actions, which are searched jointly.

    Not available with taste shocks, a `Decoupled` aggregator, composition actions,
    action partitions, or a next state on a grid with `off_grid="raise"`.
    """

    lottery_contraction: bool = False
    """Whether to sum eligible draws into the next-period value once per call.

    A draw qualifies when its weights read no state or action of the regime
    other than the drawn state itself, and no law reads the draw, so it only
    selects a slice of the target's value function. Its expectation is then the
    same at every action, and the solve takes it once per kernel call instead of
    once per state-action candidate. This holds in every kernel: the ordinary
    one, the composition and consent queries that solve a regime with a
    composition action, and a collective regime's, per member. `False` keeps
    every draw a node axis of the continuation and leaves every program
    unchanged. Values agree with the per-candidate expectation to rounding
    relative to the largest next-period value magnitude across the draws, not
    relative to the expectation itself: with large cancelling values, either
    summation order can lose a small term. The simulation and
    `Model.lookup_policy` contract the same draws as the solve, except a process
    draw whose weights read the agent's own value: a simulated value may lie
    between the process's nodes, so this draw stays enumerated in the simulation
    for every agent, even one on a node. A query evaluates its regime at
    projected states, so it keeps that draw enumerated in the solve as well. With
    cancelling values, the simulated choice can differ from the solve's by more
    than a tie where only the solve contracts it. A regime with a gated edge
    contracts in neither phase, and a query keeps every draw toward a target
    whose `off_grid="raise"` landings it counts.

    Off by default: the ordinary kernel builds the table inside its tile loops,
    and on GPU the compiler does not hoist it, so it is rebuilt for every cell,
    action and agent tile. A period solved in a few wide tiles gains; one split
    into many narrow tiles, as fixed `axis_widths` or unbudgeted widths can force,
    loses. A query builds each table once per call, before its loops, and so
    trades compile time and host memory for solve time: in a model with
    composition actions and collective regimes, whose queries each prepare their
    own tables, compile time and host memory rise while each period can solve
    faster.
    """

    @property
    def capabilities(self) -> SolverExecutionCapabilities:
        """Describe this configured solver without building numerical kernels."""
        return SolverExecutionCapabilities(
            required_declaration="Regime or a specialized regime",
            problem_shape="General discrete-continuous action product",
            prerequisites=(
                "Ordinary callable constraints; EV1 taste shocks; transition-local "
                "joint lotteries"
            ),
            main_tradeoff=(
                "Broad representation; eligible hard-max routes stream actions, "
                "while EV1 reductions use dense actions"
            ),
            reduced_axes=("action_product",),
            tiled_axes=("cell",),
            host_axes=(),
            host_driven_programs=(),
            supports_ev1_taste_shocks=True,
            supports_nonlinear_certainty_equivalent=True,
            supports_several_members=True,
        )

    @property
    def transition_local_lottery_origins(self) -> frozenset[SupportOrigin]:
        """Grid search enumerates every transition-local lottery inside Q."""
        return frozenset({SupportOrigin.DECLARED, SupportOrigin.SOURCE_PROCESS})

    @property
    def egm_continuation_layout(self) -> EGMContinuationLayout:
        """A brute child publishes one action-maxed row on its state grid."""
        return EGMContinuationLayout(
            retains_discrete_action_rows=False,
            rows_share_state_grid=True,
        )

    def build_constraint_routes(
        self, *, context: ConstraintRouteContext
    ) -> tuple[ConstraintRoute, ...]:
        """Declare the one route grid search walks: whole candidates, nothing hidden.

        The search enumerates the entire state-action product, so every name a
        constraint could read is bound where it evaluates. There is no inner
        stage to fall through to and nothing its construction enforces on a
        constraint's behalf, which is why the route is one unrestricted site
        carrying neither a proof nor a compiler.

        One route, not one per period: the search does not resolve its pool
        differently at any age, so a per-period key would put an entry per
        period in the plan where there is a single fact.
        """
        if context.phase == "simulate":
            return (simulation_route(context=context, solver_path=("grid_search",)),)
        return (
            ConstraintRoute(
                key=ConstraintRouteKey(
                    phase="solve",
                    period_group=None,
                    solver_path=("grid_search",),
                ),
                sites=(
                    ConstraintSite(
                        stage="state_action",
                        function_pool=context.functions,
                        available_names=None,
                    ),
                ),
            ),
        )

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        """Build one max-Q-over-a period adapter per period.

        Periods sharing the same Q_and_F object and target layouts reuse the program
        function so the execution layer can deduplicate their lowerings. An eligible
        route constructs only the streamed function; its dense evaluator remains an
        independently constructed test oracle rather than a second production path.
        """
        program_functions: dict[_ProgramKey, Callable[..., PytreeValue]] = {}
        broadcast_extents: dict[_ProgramKey, int] = {}
        result: dict[int, PeriodKernel] = {}
        action_streaming = _classify_action_streaming(context=context)
        if self.action_refinement_steps:
            _fail_if_action_refinement_is_unsupported(
                context=context, action_streaming=action_streaming
            )
        stream_actions = action_streaming is _ActionStreamingDisposition.STREAMED
        action_partition_mesh = _action_partition_mesh(
            context=context, action_streaming=action_streaming
        )
        action_width_keyword = _select_action_width_keyword(context=context)
        action_names = context.state_action_space.action_names
        action_extents = context.state_action_space.actions_grid_shapes
        _fail_if_feasibility_count_exceeds_capacity(
            n_states=math.prod(
                grid.shape[0] for grid in context.state_action_space.states.values()
            )
        )
        count_dtype = get_feasibility_count_dtype()
        untiled_state_names = tuple(
            name
            for name in context.state_action_space.state_names
            if name in context.sharded_state_names
            and name not in context.co_map_state_names
        )
        inner_state_names = tuple(
            name
            for name in context.state_action_space.state_names
            if name not in context.co_map_state_names
            and name not in untiled_state_names
        )
        # A blocked state enters each block program at its one bound code.
        state_extents = {
            name: 1
            if name in context.invariant_bindings
            else context.state_action_space.states[name].shape[0]
            for name in context.state_action_space.state_names
        }
        cell_extent = math.prod(state_extents[name] for name in inner_state_names)
        cell_width_keyword = (
            _select_cell_width_keyword(context=context) if cell_extent > 1 else None
        )
        n_discrete_action_axes = len(context.state_action_space.discrete_actions)
        flattened_bound_programs: set[_ProgramKey] = set()
        for step, Q_and_F in context.Q_and_F_functions.items():
            current_iid_plan = context.current_iid_plans.get(step)
            target_regimes = (
                ()
                if step == context.solution_reachability.n_steps - 1
                else context.solution_reachability.targets(
                    step=step,
                    source=context.regime_name,
                )
            )
            target_states = _co_map_target_states(
                context=context, step=step, target_regimes=target_regimes
            )
            q_id: _ProgramKey = (
                id(current_iid_plan) if current_iid_plan is not None else id(Q_and_F),
                target_states,
            )
            if q_id not in program_functions:
                broadcast_state_names = (
                    _continuation_unread_state_names(
                        Q_and_F=Q_and_F, inner_state_names=inner_state_names
                    )
                    if cell_width_keyword is not None
                    else ()
                )
                broadcast_extents[q_id] = math.prod(
                    state_extents[name] for name in broadcast_state_names
                )
                common_kwargs = {
                    "Q_and_F": Q_and_F,
                    "batch_sizes": frozendict.fromkeys(
                        context.state_action_space.state_names, 0
                    ),
                    "action_names": action_names,
                    "state_names": context.state_action_space.state_names,
                    "cell_width_keyword": cell_width_keyword,
                    "untiled_state_names": untiled_state_names,
                    "broadcast_state_names": broadcast_state_names,
                    "co_map_state_names": context.co_map_state_names,
                    "co_map_v_arr_in_axes": continuation_in_axes(
                        co_map_state_names=context.co_map_state_names,
                        target_states=target_states,
                    ),
                    "members": context.members,
                    "pareto_weights": context.pareto_weights,
                }
                if has_objective_profile(Q_and_F=Q_and_F):
                    _fail_if_decoupled_route_is_unsupported(
                        context=context, Q_and_F=Q_and_F
                    )
                    reducer = get_decoupled_max_Q_over_a(
                        Q_and_F=Q_and_F,
                        batch_sizes=common_kwargs["batch_sizes"],
                        action_names=action_names,
                        state_names=context.state_action_space.state_names,
                        cell_width_keyword=cell_width_keyword,
                        untiled_state_names=untiled_state_names,
                        broadcast_state_names=broadcast_state_names,
                        n_discrete_action_axes=len(
                            context.state_action_space.discrete_actions
                        ),
                        has_taste_shocks=context.has_taste_shocks,
                        members=context.members,
                        pareto_weights=context.pareto_weights,
                    )
                elif landing_checks_of(Q_and_F):
                    reducer = get_landing_counting_max_Q_over_a(
                        **common_kwargs,
                        n_discrete_action_axes=n_discrete_action_axes,
                        has_taste_shocks=context.has_taste_shocks,
                    )
                elif action_partition_mesh is not None:
                    reducer = get_action_partitioned_max_Q_over_a(
                        Q_and_F=Q_and_F,
                        batch_sizes=common_kwargs["batch_sizes"],
                        action_names=action_names,
                        state_names=context.state_action_space.state_names,
                        n_partitions=context.action_partitions,
                        mesh=action_partition_mesh,
                        action_width_keyword=action_width_keyword,
                        cell_width_keyword=cell_width_keyword,
                        untiled_state_names=untiled_state_names,
                        broadcast_state_names=broadcast_state_names,
                        members=context.members,
                        pareto_weights=context.pareto_weights,
                    )
                else:
                    reducer = (
                        get_streaming_max_Q_over_a(
                            **common_kwargs,
                            co_map_target_states=target_states,
                            current_iid_plan=current_iid_plan,
                            action_width_keyword=action_width_keyword,
                            refinement=action_refinement(
                                context=context, Q_and_F=Q_and_F
                            ),
                        )
                        if stream_actions
                        else get_max_Q_over_a(
                            **common_kwargs,
                            # A route smoothing over discrete actions is never
                            # streamed, so only the dense reducers take these.
                            n_discrete_action_axes=n_discrete_action_axes,
                            has_taste_shocks=context.has_taste_shocks,
                            current_iid_plan=current_iid_plan,
                        )
                    )
                counted = CountedGridSearch(
                    function=reducer, current_iid=current_iid_plan is not None
                )
                program_functions[q_id] = with_signature(
                    LandingCountedGridSearch(counted=counted)
                    if landing_checks_of(Q_and_F)
                    else counted,
                    args=list(inspect.signature(reducer).parameters),
                    enforce=False,
                )
            n_runtime_bounds = len(runtime_bound_specs(function=Q_and_F))
            if n_runtime_bounds and q_id not in flattened_bound_programs:
                counted_program = program_functions[q_id]
                program_functions[q_id] = with_signature(
                    _FlattenBoundedGridSearch(
                        function=counted_program,
                        landings=bool(landing_checks_of(Q_and_F)),
                    ),
                    args=list(inspect.signature(counted_program).parameters),
                    enforce=False,
                )
                flattened_bound_programs.add(q_id)
            argument_builder, value_reads = grid_search_query_inputs(
                context=context, period=step
            )
            requirements = CoreExecutionRequirements(
                reduced_axes=(
                    (
                        ReducedAxis(
                            name=ACTION_PRODUCT_AXIS,
                            coordinate_names=action_names,
                            coordinate_extents=action_extents,
                            canonical_order="c",
                            reduction=COLLECTIVE_HARD_MAX_REDUCTION,
                            width_keyword=action_width_keyword,
                        ),
                    )
                    if stream_actions
                    else ()
                ),
                tiled_axes=(
                    (
                        TiledOutputAxis(
                            name=CELL_AXIS,
                            state_names=inner_state_names,
                            extent=cell_extent,
                            width_keyword=cell_width_keyword,
                            # A width counts whole product points. The
                            # continuation is broadcast only at multiples of
                            # the broadcast extent, so the planner prefers them;
                            # every other width runs the plain layout.
                            preferred_alignment=broadcast_extents[q_id],
                            halve_on_materialised_gather=True,
                        ),
                    )
                    if cell_width_keyword is not None
                    else ()
                ),
                value_reads=value_reads,
            )
            # A bound continuation needs its selected-view transfer even when all
            # local state and action products have extent one. A read of a value
            # on other devices needs no rule here: the engine plans any program
            # that reads across devices.
            requires_plan = bool(requirements.axes) or bool(context.invariant_bindings)
            program = CoreProgram(
                name="main",
                function=program_functions[q_id],
                argument_builder=argument_builder,
                requirements=requirements,
                output_roles=(
                    VALUE,
                    StateAxesLeading(state_names=(), dtype=count_dtype, shape=()),
                    StateAxesLeading(state_names=(), dtype=count_dtype, shape=()),
                    *(
                        (StateAxesLeading(state_names=(), dtype=jnp.bool_, shape=()),)
                        if current_iid_plan is not None
                        else ()
                    ),
                    *(
                        StateAxesLeading(state_names=(), dtype=jnp.bool_, shape=())
                        for _ in range(2 * n_runtime_bounds)
                    ),
                    # One raw landing total per raise-rule check the kernel counts.
                    *(
                        (
                            StateAxesLeading(
                                state_names=(),
                                dtype=jnp.int32,
                                shape=(len(landing_checks_of(Q_and_F)),),
                            ),
                        )
                        if landing_checks_of(Q_and_F)
                        else ()
                    ),
                ),
                disposition=(
                    CoreExecutionDisposition.PLANNED
                    if requires_plan
                    else CoreExecutionDisposition.DENSE
                ),
                disposition_reason=(None if requires_plan else action_streaming.value),
                donation_candidates=(),
            )
            result[step] = _GridSearchPeriodKernel(
                current_iid=current_iid_plan is not None,
                _core_programs=frozendict({"main": program})
                if not context.invariant_bindings
                else _bound_programs(program=program, context=context),
                landing_checks=landing_checks_of(Q_and_F),
                n_runtime_bounds=n_runtime_bounds,
            )
        return SolutionKernels(
            period_kernels=frozendict(result),
            period_group_keys=frozendict(
                {
                    step: (
                        "current-iid",
                        step,
                        tuple(
                            (name, nodes.fingerprint)
                            for name, _, nodes in plan.bindings
                        ),
                    )
                    for step, plan in context.current_iid_plans.items()
                    if plan is not None
                }
            ),
        )


def _bound_programs(
    *, program: CoreProgram, context: SolverBuildContext
) -> frozendict[str, CoreProgram]:
    """Declare one copy of `program` per code of the regime's blocked state.

    Each copy is named after its code, bound to it, and owns the reads `program`
    declared. All copies share `program`'s function, so they form one family
    that compiles once.
    """
    (state_name,) = context.invariant_bindings
    codes = context.state_action_space.states[state_name].tolist()
    programs = {}
    for start, code in enumerate(codes):
        name = f"{program.name}[{state_name}={int(code)}]"
        programs[name] = replace(
            program,
            name=name,
            requirements=replace(
                program.requirements,
                value_reads=rekeyed_value_reads(
                    reads=program.requirements.value_reads, core_key=name
                ),
            ),
            invariant_binding=InvariantBinding(
                state_name=state_name,
                start=start,
                code=int(code),
                family=program.name,
            ),
        )
    return frozendict(programs)


def _action_partition_mesh(
    *,
    context: SolverBuildContext,
    action_streaming: _ActionStreamingDisposition,
) -> jax.sharding.Mesh | None:
    """Return the regime's mesh when its action product is shared, else `None`.

    Model construction admits a partition request only on the ordinary
    streamed route without co-mapped states;
    reaching here with anything else is an internal planning error.
    """
    if context.action_partitions == 1:
        return None
    unserved = [
        reason
        for failed, reason in (
            (
                action_streaming is not _ActionStreamingDisposition.STREAMED,
                f"its actions are not streamed ({action_streaming.value})",
            ),
            (bool(context.co_map_state_names), "it co-maps a sharded state"),
        )
        if failed
    ]
    if unserved:
        msg = (
            f"Regime {context.regime_name!r} cannot share its actions over "
            f"{context.action_partitions} devices: " + "; ".join(unserved) + ". "
            "Remove the regime from ExecutionConfig.action_partitions."
        )
        raise ExecutionPlanningError(msg)
    plan = _build_regime_sharding(
        state_order=context.state_action_space.state_names,
        grids=context.grids,
        sharded_state_names=context.sharded_state_names,
        devices=placed_devices_for_ids(submesh_device_ids=context.submesh_device_ids),
        action_partitions=context.action_partitions,
    )
    return cast("_RegimeSharding", plan).mesh


def _continuation_unread_state_names(
    *, Q_and_F: QAndFFunction, inner_state_names: tuple[StateName, ...]
) -> tuple[StateName, ...]:
    """Cell states the continuation of `Q_and_F` never reads, in cell order.

    Such a state enters `Q` through utility, feasibility and the aggregator
    only, so the continuation is constant along its axis. Mapping it outside the
    flat cell lets the continuation be computed once per remaining cell and
    broadcast along it. The result is empty when:

    - the kernel does not state what its continuation reads (terminal
      kernels, or a dependency with variadic arguments);
    - the continuation reads every cell state, or none of them, so no state
      would remain to tile.
    """
    reads = getattr(Q_and_F, "continuation_reads", None)
    if reads is None:
        return ()
    unread = tuple(name for name in inner_state_names if name not in reads)
    return unread if 0 < len(unread) < len(inner_state_names) else ()


def _fail_if_decoupled_route_is_unsupported(
    *, context: SolverBuildContext, Q_and_F: QAndFFunction
) -> None:
    """Refuse a `Decoupled` regime on a route its reduction does not cover."""
    unsupported = [
        reason
        for failed, reason in (
            (bool(landing_checks_of(Q_and_F)), "it counts raise-rule landings"),
            (bool(context.co_map_state_names), "it co-maps a sharded state"),
        )
        if failed
    ]
    if unsupported:
        msg = (
            f"Regime {context.regime_name!r} declares a `Decoupled` Koopmans "
            "aggregator, whose reduction does not support this route: "
            + "; ".join(unsupported)
            + "."
        )
        raise ExecutionPlanningError(msg)


_REASONS_AGAINST_REFINEMENT: frozendict[_ActionStreamingDisposition, str] = frozendict(
    {
        _ActionStreamingDisposition.DENSE_TRIVIAL_ACTION_PRODUCT: (
            "its actions have one grid point, so there is nothing to search between"
        ),
        _ActionStreamingDisposition.DENSE_EV1_NONCANONICAL: (
            "it has taste shocks, which need the best continuous action for every "
            "discrete action, not only for the chosen one"
        ),
        _ActionStreamingDisposition.DENSE_DECOUPLED: (
            "its `Decoupled` aggregator chooses with one value and stores another"
        ),
        _ActionStreamingDisposition.DENSE_CO_MAP_REFERENCE_CHANNEL: (
            "it combines a gated edge with a sharded state that never changes"
        ),
    }
)


def _fail_if_action_refinement_is_unsupported(
    *, context: SolverBuildContext, action_streaming: _ActionStreamingDisposition
) -> None:
    """Refuse `action_refinement_steps` in a regime it does not cover.

    The search follows the hard maximum over the streamed action product, so every
    regime that reduces its actions otherwise is refused.

    Raises:
        ModelInitializationError: The regime is not covered; the reason is named.

    """
    if not context.state_action_space.continuous_actions:
        reason = "it has no continuous action"
    elif any(
        grid.off_grid == "raise"
        for step in context.Q_and_F_functions
        if step < context.solution_reachability.n_steps - 1
        for target in context.solution_reachability.targets(
            step=step, source=context.regime_name
        )
        for grid in context.regime_to_v_interpolation_info[
            target
        ].continuous_states.values()
    ):
        reason = (
            'a next state\'s grid has `off_grid="raise"`, which the solve checks at '
            "the points of the action grid only"
        )
    elif action_streaming in _REASONS_AGAINST_REFINEMENT:
        reason = _REASONS_AGAINST_REFINEMENT[action_streaming]
    else:
        return
    msg = (
        f"Regime {context.regime_name!r} cannot use "
        f"`GridSearch(action_refinement_steps=...)`: {reason}. Leave "
        "`action_refinement_steps` at 0 in this regime."
    )
    raise ModelInitializationError(msg)


def _classify_action_streaming(
    *, context: SolverBuildContext
) -> _ActionStreamingDisposition:
    """Classify one solve route without conflating dense and unsupported cases."""
    action_extents = context.state_action_space.actions_grid_shapes
    if context.has_taste_shocks and not context.state_action_space.discrete_actions:
        disposition = (
            _ActionStreamingDisposition.UNSUPPORTED_EV1_WITHOUT_DISCRETE_ACTION
        )
    elif not context.state_action_space.action_names or math.prod(action_extents) <= 1:
        disposition = _ActionStreamingDisposition.DENSE_TRIVIAL_ACTION_PRODUCT
    elif context.co_map_state_names and context.edge_reference_regimes:
        disposition = _ActionStreamingDisposition.DENSE_CO_MAP_REFERENCE_CHANNEL
    elif any(
        has_objective_profile(Q_and_F=Q_and_F)
        for Q_and_F in context.Q_and_F_functions.values()
    ):
        disposition = _ActionStreamingDisposition.DENSE_DECOUPLED
    elif context.has_taste_shocks:
        disposition = _ActionStreamingDisposition.DENSE_EV1_NONCANONICAL
    elif any(map(landing_checks_of, context.Q_and_F_functions.values())):
        # The dense reduction sums each action's raw raise-rule landings over
        # the feasible actions in the pass that takes the maximum.
        disposition = _ActionStreamingDisposition.DENSE_OFF_GRID_RAISE_COUNT
    else:
        disposition = _ActionStreamingDisposition.STREAMED
    return disposition


def grid_search_query_inputs(
    *,
    context: SolverBuildContext,
    period: int,
) -> tuple[_GridSearchArgumentBuilder, tuple[ValueRead, ...]]:
    """Share canonical Q/F operand and continuation paths without another max."""
    targets = (
        ()
        if period == context.solution_reachability.n_steps - 1
        else context.solution_reachability.targets(
            step=period, source=context.regime_name
        )
    )
    references = _edge_reference_regimes_for_targets(
        context=context, target_regimes=targets
    )
    builder = _GridSearchArgumentBuilder(
        current_iid_plan=context.current_iid_plans.get(period),
        regime_name=context.regime_name,
        target_regimes=targets,
        edge_reference_regimes=references,
        edge_target_regimes=context.edge_target_regimes,
    )
    reads = _value_reads(
        regime_name=context.regime_name,
        period=period,
        target_regimes=targets,
        ages=context.ages,
        edge_reference_regimes=references,
        edge_target_regimes=context.edge_target_regimes,
    )
    return builder, reads


def _edge_reference_regimes_for_targets(
    *,
    context: SolverBuildContext,
    target_regimes: tuple[RegimeName, ...],
) -> tuple[RegimeName, ...]:
    """Return only edge references read by targets reachable this period."""
    law = context.laws[context.regime_name]
    references: set[RegimeName] = set()
    for target in target_regimes:
        edge = law.gated_edges.get(target)
        if edge is not None:
            references.update(edge.reference_regimes(phases=("solve",)))
    return tuple(name for name in context.regime_names_by_id if name in references)


def _value_reads(
    *,
    regime_name: RegimeName,
    ages: TimeAxis,
    period: int,
    target_regimes: tuple[RegimeName, ...],
    edge_reference_regimes: tuple[RegimeName, ...],
    edge_target_regimes: tuple[RegimeName, ...],
) -> tuple[ValueRead, ...]:
    """Declare every stored value leaf read by one GridSearch program."""
    reads: list[ValueRead] = []
    for target_regime in target_regimes:
        target = (
            ValueArtifactAddress(
                kind=ValueArtifactKind.GATED_CONTINUATION,
                period=period + 1,
                regime=regime_name,
                target_regime=target_regime,
            )
            if target_regime in edge_target_regimes
            else ValueArtifactAddress(
                kind=ValueArtifactKind.REGIME_VALUE,
                period=landing_step(ages=ages, step=period, target=target_regime),
                regime=target_regime,
            )
        )
        reads.append(
            _value_read(
                regime_name=regime_name,
                period=period,
                target=target,
                channel=ValueInputChannel.NEXT_REGIME_VALUE,
                path=(target_regime,),
            )
        )
    reads.extend(
        _value_read(
            regime_name=regime_name,
            period=period,
            target=ValueArtifactAddress(
                kind=ValueArtifactKind.REGIME_VALUE,
                period=period + 1,
                regime=reference_regime,
            ),
            channel=ValueInputChannel.EDGE_REFERENCE_VALUE,
            path=(reference_regime,),
        )
        for reference_regime in edge_reference_regimes
    )
    return tuple(reads)


def _value_read(
    *,
    regime_name: RegimeName,
    period: int,
    target: ValueArtifactAddress,
    channel: ValueInputChannel,
    path: tuple[str | int, ...],
) -> ValueRead:
    """Pair one logical target artifact with its exact program-argument leaf."""
    return ValueRead(
        target=target,
        source=ValueConsumerAddress(
            source_period=period,
            source_regime=regime_name,
            core_key="main",
            channel=channel,
            path=path,
        ),
    )


@dataclass(frozen=True, kw_only=True)
class _GridSearchArgumentBuilder:
    """Build the one GridSearch program's arguments for lowering and execution."""

    regime_name: RegimeName
    current_iid_plan: CurrentIIDPlan | None = None
    """Current joint support whose group parameters are shared model operands."""
    target_regimes: tuple[RegimeName, ...]
    """The period targets whose next-period values the program reads."""
    edge_reference_regimes: tuple[RegimeName, ...] = ()
    edge_target_regimes: tuple[RegimeName, ...] = ()

    def __call__(self, context: CoreBuildContext) -> CoreArguments:
        """Return the exact kwargs shared by lowering and the runtime call."""
        context = solve_context(context)
        state_action_space = context.state_action_space
        next_regime_to_V_arr = context.next_regime_to_V_arr
        flat_params = context.flat_params
        ages = context.ages
        raw_next_regime_to_V_arr = next_regime_to_V_arr
        next_regime_to_V_arr = self._with_edge_substitution(
            next_regime_to_V_arr=frozendict(
                {name: raw_next_regime_to_V_arr[name] for name in self.target_regimes}
            ),
            edge_regime_to_V_arr=context.edge_regime_to_V_arr,
        )
        arguments: dict[ReferenceName, ArgumentTree] = {
            **state_action_space.states,
            **state_action_space.actions,
            "next_regime_to_V_arr": next_regime_to_V_arr,
            **regime_kernel_params(
                flat_params=flat_params, regime_name=self.regime_name
            ),
            "period": jnp.int32(context.period),
            "age": ages.values[context.period],
        }
        if self.current_iid_plan is not None:
            arguments[CURRENT_IID_ARGUMENT] = frozendict(
                {
                    name: flat_params.get(name, frozendict())
                    for name, _, _ in self.current_iid_plan.bindings
                }
            )
            arguments[CURRENT_IID_NODES_ARGUMENT] = self.current_iid_plan.node_operands
            arguments[CURRENT_IID_ROWS_ARGUMENT] = self.current_iid_plan.indices
        arguments.update(
            self._edge_reference_args(
                next_regime_to_V_arr=raw_next_regime_to_V_arr,
                flat_params=flat_params,
            )
        )
        return frozendict(arguments)

    def _with_edge_substitution(
        self,
        *,
        next_regime_to_V_arr: frozendict[RegimeName, ValueTemplate],
        edge_regime_to_V_arr: frozendict[RegimeName, ValueTemplate] | None,
    ) -> frozendict[RegimeName, ValueTemplate]:
        """Replace gated targets' raw values with their continuation objects."""
        if not self.edge_target_regimes:
            return next_regime_to_V_arr
        if edge_regime_to_V_arr is None:
            msg = (
                f"Regime '{self.regime_name}' declares gated edges into "
                f"{self.edge_target_regimes} but the solve loop passed no edge "
                "continuation arrays."
            )
            raise RuntimeError(msg)
        return frozendict(
            {
                name: (
                    edge_regime_to_V_arr[name]
                    if name in self.edge_target_regimes
                    else arr
                )
                for name, arr in next_regime_to_V_arr.items()
            }
        )

    def _edge_reference_args(
        self,
        *,
        next_regime_to_V_arr: frozendict[RegimeName, ValueTemplate],
        flat_params: FlatParams,
    ) -> CoreArguments:
        """Build the edge-reference value and parameter channels."""
        if not self.edge_reference_regimes:
            return frozendict()
        return frozendict(
            {
                "edge_reference_regime_to_V_arr": frozendict(
                    {
                        name: next_regime_to_V_arr[name]
                        for name in self.edge_reference_regimes
                    }
                ),
                "edge_reference_regime_to_params": frozendict(
                    {
                        name: regime_kernel_params(
                            flat_params=flat_params, regime_name=name
                        )
                        for name in self.edge_reference_regimes
                    }
                ),
            }
        )


def _split_bound_status(
    *, outputs: PytreeValue, n_runtime_bounds: int
) -> tuple[tuple[PytreeValue, ...], tuple[BoundInputStatus, ...]]:
    """Split a core's value and counts from the scalar bound flags that follow them.

    Raises:
        TypeError: When the flags are missing or do not match the declared bounds.

    """
    if not isinstance(outputs, tuple | list):
        raise TypeError("Mandatory bound records are missing.")
    flag_values = outputs[3:]
    if len(flag_values) != 2 * n_runtime_bounds:
        raise TypeError("Mandatory bound records do not match declared scalar outputs.")
    return tuple(outputs[:3]), tuple(
        BoundInputStatus(
            nonfinite_floor=cast("jax.Array", flag_values[index]),
            invalid_shifted_grid=cast("jax.Array", flag_values[index + 1]),
        )
        for index in range(0, len(flag_values), 2)
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class _FlattenBoundedGridSearch:
    """Expose ordinary outputs and mandatory scalar flags to the role-owning core."""

    function: Callable[..., PytreeValue]
    landings: bool = False

    def __call__(self, **kwargs: QAndFArg) -> tuple[PytreeValue, ...]:
        result = self.function(**kwargs)
        if type(result) is not BoundedResult or not result.bound_status:
            raise TypeError(
                "A runtime-bound core must produce mandatory integrity records."
            )
        outputs = result.output
        if not isinstance(outputs, tuple | list):
            raise TypeError("A runtime-bound core must produce a tuple of outputs.")
        flags = tuple(*status for status in result.bound_status)
        if self.landings:
            return (*outputs[:-1], *flags, outputs[-1])
        return (*outputs, *flags)


@dataclass(frozen=True, kw_only=True)
class _GridSearchPeriodKernel:
    """One period adapter whose native program graph is its sole core authority."""

    n_runtime_bounds: int = field(
        default=0, metadata={"fingerprint_omit_if_default": True}
    )
    """Number of independently declared mandatory bound records."""
    current_iid: bool = field(
        default=False, metadata={"fingerprint_omit_if_default": True}
    )
    """Whether the native output must include current-law validity."""
    _core_programs: frozendict[str, CoreProgram]
    """The immutable GridSearch program graph: `main`, or one program per code."""
    landing_checks: tuple[LandingCheck, ...] = field(
        default=(), metadata={"fingerprint_omit_if_default": True}
    )
    """The `(target, state)` raise-rule landings the program counts, in order.

    A nonzero total is a reached raw landing outside a grid declaring
    `off_grid="raise"`, and fails the solve.
    """

    def __post_init__(self) -> None:
        """Snapshot and require the one mathematical GridSearch core family."""
        programs = frozendict(self._core_programs)
        blocked = bool(programs) and all(
            program.invariant_binding is not None
            and program.invariant_binding.family == "main"
            for program in programs.values()
        )
        if programs.keys() != {"main"} and not blocked:
            msg = (
                "GridSearch requires exactly one core program named 'main', or "
                "one bound program per code of an invariant state."
            )
            raise ValueError(msg)
        object.__setattr__(self, "_core_programs", programs)

    def core_programs(self) -> frozendict[str, CoreProgram]:
        """Return the sole native declaration used by eager, JIT, and AOT paths."""
        return self._core_programs

    def core_program_order(self) -> tuple[str, ...]:
        """Return `main`, or the bound programs by their position on the state grid."""
        starts = {
            name: (
                -1
                if program.invariant_binding is None
                else program.invariant_binding.start
            )
            for name, program in self._core_programs.items()
        }
        return tuple(by_position(items=frozenset(starts), position=starts.__getitem__))

    def with_fixed_params(
        self, *, fixed_flat_params: FlatParams
    ) -> _GridSearchPeriodKernel:
        """Bind the regime's fixed params into the core.

        The core threads its `**kwargs` into the per-combo pool, so binding the
        regime's own fixed params restores the values removed from the live
        `flat_params`; the captured functions read only the keys they need.
        """
        program = self._core_programs[self.core_program_order()[0]]
        argument_builder = cast("_GridSearchArgumentBuilder", program.argument_builder)
        regime_fixed = dict(
            regime_kernel_params(
                flat_params=fixed_flat_params, regime_name=argument_builder.regime_name
            )
        )
        if not regime_fixed:
            return self
        bound_program = replace(
            program,
            function=functools.partial(program.function, **regime_fixed),
        )
        # Programs of one family share one function, so they share one binding.
        return replace(
            self,
            _core_programs=frozendict(
                {
                    name: replace(member, function=bound_program.function)
                    for name, member in self._core_programs.items()
                }
            ),
        )

    def __call__(
        self,
        *,
        compiled_cores: frozendict[str, Callable[..., PytreeValue]],
        state_action_space: StateActionSpace,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload],
        flat_params: FlatParams,
        period: int,
        ages: TimeAxis,
        logger: logging.Logger,  # noqa: ARG002
        edge_regime_to_V_arr: frozendict[RegimeName, FloatND] | None = None,
    ) -> KernelOutput:
        """Evaluate the grid search and assemble the `KernelOutput`.

        `edge_regime_to_V_arr` is passed by the solve loop only for a regime
        with gated edges (substituted into `next_regime_to_V_arr` before the
        core call). Every other kernel keeps
        the uniform `PeriodKernel` call signature.

        A regime solved one invariant code at a time is handed exactly one of
        its bound programs per call and evaluates it on that code's block of
        the state grid.
        """
        (core_key,) = (name for name in compiled_cores if name in self._core_programs)
        program = self._core_programs[core_key]
        if program.invariant_binding is not None:
            state_action_space = block_state_action_space(
                space=state_action_space, binding=program.invariant_binding
            )
        argument_builder = cast("_GridSearchArgumentBuilder", program.argument_builder)
        arguments = program.argument_builder(
            SolveBuildContext(
                state_action_space=state_action_space,
                next_regime_to_V_arr=next_regime_to_V_arr,
                next_regime_to_continuation=next_regime_to_continuation,
                flat_params=flat_params,
                period=period,
                ages=ages,
                edge_regime_to_V_arr=edge_regime_to_V_arr,
            )
        )
        out = compiled_cores[core_key](**arguments)
        current_iid_invalid = None
        if self.current_iid:
            # The integrity leaf follows the value and counts, before any bound
            # records and landing totals.
            n_outputs = 4 + 2 * self.n_runtime_bounds + bool(self.landing_checks)
            if not isinstance(out, tuple) or len(out) != n_outputs:
                raise TypeError("Mandatory current-IID integrity output is missing.")
            current_iid_invalid = cast("ScalarBool", out[3])
            if (
                current_iid_invalid.shape != ()
                or current_iid_invalid.dtype != jnp.bool_
            ):
                raise TypeError("Current-IID integrity must be a scalar Boolean.")
            out = (*out[:3], *out[4:])
        landing_totals = None
        if self.landing_checks:
            if not isinstance(out, tuple | list) or not out:
                raise TypeError("Mandatory landing totals are missing.")
            landing_totals = out[-1]
            out = tuple(out[:-1])
            if not self.n_runtime_bounds:
                fail_on_reached_landings(
                    totals=cast("IntND", landing_totals),
                    checks=self.landing_checks,
                    regime_name=argument_builder.regime_name,
                    period=period,
                )
        bound_status = ()
        if self.n_runtime_bounds:
            out, bound_status = _split_bound_status(
                outputs=out, n_runtime_bounds=self.n_runtime_bounds
            )
        # A program declaring the value alone publishes no feasibility counts.
        if program.output_roles is VALUE:
            return KernelOutput(value=cast("FloatND", out))
        V_arr, empty_count, other_inf_count = output_channels(evaluated=out, count=3)
        return FeasibilityKernelOutput(
            value=cast("FloatND", V_arr),
            current_iid_invalid=current_iid_invalid,
            feasibility_counts=(
                cast("FeasibilityCount", empty_count),
                cast("FeasibilityCount", other_inf_count),
            ),
            bound_status=bound_status,
            landing_totals=cast("IntND | None", landing_totals)
            if self.n_runtime_bounds
            else None,
            landing_checks=self.landing_checks if self.n_runtime_bounds else (),
        )
