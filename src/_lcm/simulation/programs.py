"""Forward simulation's per-regime work, declared as planner-owned programs.

Each regime publishes three families of `CoreProgram`, keyed by the period they
serve:

- `decision`: the argmax over the action product and the value it attains, at
  every agent's own state cell.
- `transition`: the laws of motion carrying each agent into the next period.
- `route`: the regime-transition probabilities the realized draw reads.

A singleton regime also publishes `action_values`, the dense decision that
additionally returns, from the one kernel evaluation it maximizes over, the
action values, their feasibility, the flow utility and the certainty-equivalent
continuation. With taste shocks it publishes the EV1 decision's conditional
values and choice probabilities in place of a drawn action. A regime with
several members and taste shocks publishes it too, with the deciding member's
conditional values and choice
probabilities, one value per member and no parts. Only policy lookup dispatches
it, so it compiles only when requested.

Every family tiles the agent axis, so the engine owns the width each body runs
at. A decision whose solve counterpart streams its action product declares that
product as a reduced axis too, with the same canonical order and the same exact
hard-max reduction; a decision whose solve counterpart keeps the canonical dense
reducer declares only the agent axis, and the absence of the reduced axis is
what says the action product stays materialized.

Every family declares an `output_roles` tree of the same structure its body
returns: a pair for the decision, one role per next-state leaf under its target
regime for the transition, and one role per drawable regime for the route.
"""

import dataclasses
import inspect
from collections.abc import Callable
from functools import partial
from typing import ClassVar, cast

import jax
import jax.numpy as jnp
from dags import with_signature

from _lcm.current_iid import (
    CURRENT_IID_KEYS_ARGUMENT,
    CURRENT_IID_OVERRIDES_ARGUMENT,
    CellArgmaxOutput,
)
from _lcm.dtypes import canonical_float_dtype
from _lcm.engine import Regime
from _lcm.execution.core_program import (
    CoreArguments,
    CoreBuildContext,
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    ReducedAxis,
    ValueRead,
)
from _lcm.execution.output_layout import StateAxesLeading
from _lcm.regime_building.collective import ParetoWeights
from _lcm.regime_building.decoupled import (
    DECOUPLED_LOOKUP_OUTPUT_ROLES,
    DECOUPLED_TASTE_SHOCK_LOOKUP_OUTPUT_ROLES,
    DecoupledTasteShockLookup,
    DecoupledWithActionParts,
)
from _lcm.regime_building.max_Q_over_a import (
    BoundedArgmaxOutput,
    _HardMaxArgmaxQOverA,
)
from _lcm.regime_building.Q_and_F import (
    BoundedQAndF,
    QAndFParts,
    get_Q_and_F_parts,
    has_action_integrity,
    has_objective_profile,
    runtime_bound_specs,
)
from _lcm.simulation.gated_routing import (
    simulation_gate_fold,
    simulation_gate_route_delta,
)
from _lcm.simulation.output_types import tree_tuple, tuple_of
from _lcm.simulation.program_arguments import ACTIVE_AGENTS_ARGUMENT
from _lcm.simulation.program_types import (
    ACTION_INDEX,
    ACTION_PARTS_ROLES,
    AGENT_AXIS,
    AGENT_WIDTH_KEYWORD,
    DECISION_PROGRAM,
    DECISION_VALUE,
    GATE_FOLD_PROGRAM,
    GATE_ROUTE_PROGRAM,
    GATED_CONTINUATION,
    GATED_NEXT_STATE,
    GATED_REGIME_ID,
    GATED_ROLE,
    GATED_ROUTE_MASK,
    LOOKUP_PART_ROLES,
    REFINED_ACTION_PREFIX,
    ROUTE_PROGRAM,
    TRANSITION_PROGRAM,
    SimulationBuildContext,
    SimulationPrograms,
    _PerAgentFunction,
    agent_axis,
)
from _lcm.simulation.taste_shock_lookup import (
    TASTE_SHOCK_LOOKUP_OUTPUT_ROLES,
    HouseholdTasteShockLookup,
)
from _lcm.solution.action_reduction import (
    COLLECTIVE_HARD_MAX_REDUCTION,
    CollectiveHardMaxResult,
)
from _lcm.solution.action_refinement import ActionRefinement, action_refinement
from _lcm.solution.action_streaming import (
    build_streaming_collective_max_Q_over_a,
)
from _lcm.solution.backward_induction import FoldAge
from _lcm.solution.continuation_reads import rekeyed_value_reads
from _lcm.solution.contract import SolverBuildContext
from _lcm.solution.feasibility import (
    BoundedResult,
    reduce_bound_input_status,
    reduce_query_input_status,
)
from _lcm.solution.grid_search import (
    ACTION_PRODUCT_AXIS,
    _ActionStreamingDisposition,
    _classify_action_streaming,
    _edge_reference_regimes_for_targets,
    _select_action_width_keyword,
    _value_reads,
)
from _lcm.time import TimeAxis, coordinate_kind, display_age_at, step_count
from _lcm.typing import (
    ActionName,
    FlatParams,
    PytreeValue,
    QAndFFunction,
    RegimeName,
    RegimeNamesToIds,
    StateOrActionName,
    StatesPerRegime,
)
from _lcm.utils.containers import by_position, unique_in_order
from _lcm.utils.dispatchers import map_over_leading_axis, productmap
from _lcm.utils.error_messages import format_messages
from lcm._solver_api.shared_cache import SharedCache
from lcm.exceptions import ExecutionPlanningError, ModelInitializationError
from lcm.shocks import Discrete
from lcm.typing import (
    Bool1D,
    BoolND,
    ContinuousState,
    DiscreteState,
    FloatND,
    Int1D,
    IntND,
    ReferenceName,
    StateName,
)
lazy from _lcm.regime_building.max_Q_over_a import _get_extra_param_names

# The index and value, the refined continuous actions if any, then Q, F, U and CE.
type ActionPartsDecisionOutput = tuple[
    IntND, *tuple[FloatND, ...], FloatND, BoolND, FloatND, FloatND
]


# Why a regime whose routing the host drives cedes its own width.
def build_simulation_programs(
    *,
    context: SolverBuildContext,
    Q_and_F_functions: frozendict[int, QAndFFunction],
    per_agent_decisions: frozendict[int, Callable[..., PytreeValue]],
    per_agent_transitions: frozendict[int, _PerAgentFunction],
    per_agent_route: _PerAgentFunction | None,
    simulation_state_names: tuple[StateOrActionName, ...],
    active_periods: tuple[int, ...],
    has_gated_edges: bool,
    type_local_Q_and_F_functions: frozendict[int, QAndFFunction] = (frozendict({})),
    type_local_per_agent_decisions: frozendict[
        int, Callable[..., PytreeValue]
    ] = frozendict({}),
) -> SimulationPrograms:
    """Declare one regime's decision, transition, and route programs.

    Args:
        context: The context the regime's solve programs were built under, read
            for the action product's shape, its streaming classification, and
            the value leaves each period's decision reads.
        Q_and_F_functions: The simulate phase's per-period action value and
            feasibility, whose object identity groups the periods that share a
            decision body.
        per_agent_decisions: Period to the dense canonical argmax reducer for
            that period, at one agent's state cell. Used where the solve
            classification keeps the action product materialized.
        per_agent_transitions: Period to the regime's law of motion at one
            agent's state cell, with the arguments that vary per agent.
        per_agent_route: The regime-transition probabilities at one agent's
            state cell, or `None` for a terminal regime.
        simulation_state_names: Per-agent state names, which is what the
            agent axis runs over.
        active_periods: Periods the regime is dispatched at.
        has_gated_edges: Whether the regime declares gated edges, whose routing
            a host loop drives.
        type_local_Q_and_F_functions: The simulate phase's per-period action
            value and feasibility reading every continuation that carries the
            blocked state without that axis; empty when no blocked state is
            carried.
        type_local_per_agent_decisions: The dense reducers over
            `type_local_Q_and_F_functions`, keyed like `per_agent_decisions`.

    Returns:
        The regime's declared programs.

    """
    del has_gated_edges
    streams_actions = (
        _classify_action_streaming(context=context)
        is _ActionStreamingDisposition.STREAMED
    )
    if streams_actions:
        _fail_if_the_streamed_reduction_is_wrong(
            regime_name=context.regime_name,
            has_taste_shocks=context.has_taste_shocks,
        )
    action_width_keyword = _select_action_width_keyword(context=context)

    decision = _decision_programs(
        context=context,
        Q_and_F_functions=Q_and_F_functions,
        per_agent_decisions=per_agent_decisions,
        simulation_state_names=simulation_state_names,
        active_periods=active_periods,
        streams_actions=streams_actions,
        action_width_keyword=action_width_keyword,
    )
    type_local_decision = (
        _decision_programs(
            context=context,
            Q_and_F_functions=type_local_Q_and_F_functions,
            per_agent_decisions=type_local_per_agent_decisions,
            simulation_state_names=simulation_state_names,
            active_periods=active_periods,
            streams_actions=streams_actions,
            action_width_keyword=action_width_keyword,
        )
        if type_local_Q_and_F_functions
        else frozendict()
    )

    # The dense decision with its parts, even where the decision streams: same
    # reads and agent tiling, no reduced action axis. A taste-shock regime
    # applies the solve's EV1 reduction to its simulation decision, which draws
    # nothing.
    action_value_bodies: dict[int, Callable[..., PytreeValue]] = {}
    action_value_roles: dict[int, tuple[str, ...]] = {}
    action_values: dict[int, CoreProgram] = {}
    space = context.state_action_space
    lookup_agent_arg_names = space.state_names
    for period in decision:
        kernel = Q_and_F_functions[period]
        declared_lookup_agent_names = (
            *lookup_agent_arg_names,
            *(
                (ACTIVE_AGENTS_ARGUMENT,)
                if has_action_integrity(function=kernel)
                else ()
            ),
        )
        group = id(kernel)
        if group not in action_value_bodies:
            body, action_value_roles[group] = _lookup_body_and_roles(
                Q_and_F=kernel,
                has_taste_shocks=context.has_taste_shocks,
                n_discrete_action_axes=len(space.discrete_actions),
                members=context.members,
                pareto_weights=context.pareto_weights,
                refinement=action_refinement(context=context, Q_and_F=kernel),
            )
            lookup = _decision_with_action_parts(
                Q_and_F=kernel,
                action_names=space.action_names,
                body=body,
                pareto_weights=context.pareto_weights,
            )
            action_value_bodies[group] = _AgentTiled(
                func=lookup,
                agent_arg_names=declared_lookup_agent_names,
                n_bound_records=len(runtime_bound_specs(function=kernel)),
            )
        action_values[period] = dataclasses.replace(
            decision[period],
            function=action_value_bodies[group],
            argument_builder=_ArgumentsBoundAtDispatch(
                program_name=DECISION_PROGRAM,
                agent_arg_names=declared_lookup_agent_names,
            ),
            requirements=dataclasses.replace(
                decision[period].requirements, reduced_axes=()
            ),
            output_roles=(
                *action_value_roles[group],
                *_bound_output_roles(function=kernel),
            ),
        )

    transition_bodies: dict[int, Callable[..., PytreeValue]] = {}
    transition: dict[int, CoreProgram] = {}
    for period in active_periods:
        built = per_agent_transitions.get(period)
        # A period whose targets carry no state has a law of motion that writes
        # nothing, so the regime publishes no program for it.
        if built is None or not jax.tree.leaves(built.output_roles):
            continue
        group = id(built.function)
        if group not in transition_bodies:
            transition_bodies[group] = _AgentTiled(
                func=built.function,
                agent_arg_names=built.agent_arg_names,
            )
        transition[period] = CoreProgram(
            name=TRANSITION_PROGRAM,
            function=transition_bodies[group],
            argument_builder=_ArgumentsBoundAtDispatch(
                program_name=TRANSITION_PROGRAM,
                agent_arg_names=built.agent_arg_names,
                read_arg_names=built.arg_names,
            ),
            requirements=CoreExecutionRequirements(
                tiled_axes=(agent_axis(state_names=simulation_state_names),)
            ),
            output_roles=built.output_roles,
            disposition=CoreExecutionDisposition.PLANNED,
            donation_candidates=(),
        )

    route: dict[int, CoreProgram] = {}
    if per_agent_route is not None:
        route_body = _AgentTiled(
            func=per_agent_route.function,
            agent_arg_names=per_agent_route.agent_arg_names,
        )
        for period in active_periods:
            route[period] = CoreProgram(
                name=ROUTE_PROGRAM,
                function=route_body,
                argument_builder=_ArgumentsBoundAtDispatch(
                    program_name=ROUTE_PROGRAM,
                    agent_arg_names=per_agent_route.agent_arg_names,
                    read_arg_names=per_agent_route.arg_names,
                ),
                requirements=CoreExecutionRequirements(
                    tiled_axes=(agent_axis(state_names=simulation_state_names),),
                ),
                output_roles=per_agent_route.output_roles,
                disposition=CoreExecutionDisposition.PLANNED,
                donation_candidates=(),
            )

    return SimulationPrograms(
        decision=frozendict(decision),
        transition=frozendict(transition),
        route=frozendict(route),
        type_local_decision=type_local_decision,
        action_values=frozendict(action_values),
    )


def _decision_programs(
    *,
    context: SolverBuildContext,
    Q_and_F_functions: frozendict[int, QAndFFunction],
    per_agent_decisions: frozendict[int, Callable[..., PytreeValue]],
    simulation_state_names: tuple[StateOrActionName, ...],
    active_periods: tuple[int, ...],
    streams_actions: bool,
    action_width_keyword: str,
) -> frozendict[int, CoreProgram]:
    """Declare one decision program per period, sharing a body per period group."""
    action_names = context.state_action_space.action_names
    action_extents = context.state_action_space.actions_grid_shapes
    decision_bodies: dict[int, Callable[..., PytreeValue]] = {}
    decision: dict[int, CoreProgram] = {}
    for period in active_periods:
        agent_arg_names = (
            *_decision_agent_arg_names(context=context),
            *(
                (ACTIVE_AGENTS_ARGUMENT,)
                if has_action_integrity(function=Q_and_F_functions[period])
                else ()
            ),
        )
        group = id(Q_and_F_functions[period])
        if group not in decision_bodies:
            decision_bodies[group] = _decision_body(
                Q_and_F=Q_and_F_functions[period],
                dense_reducer=per_agent_decisions[period],
                context=context,
                streams_actions=streams_actions,
                action_width_keyword=action_width_keyword,
                agent_arg_names=agent_arg_names,
            )
        decision[period] = CoreProgram(
            name=DECISION_PROGRAM,
            function=decision_bodies[group],
            argument_builder=_ArgumentsBoundAtDispatch(
                program_name=DECISION_PROGRAM,
                agent_arg_names=agent_arg_names,
            ),
            requirements=CoreExecutionRequirements(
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
                    if streams_actions
                    else ()
                ),
                tiled_axes=(agent_axis(state_names=simulation_state_names),),
                value_reads=rekeyed_value_reads(
                    reads=_decision_value_reads(context=context, period=period),
                    core_key=DECISION_PROGRAM,
                ),
            ),
            output_roles=(
                ACTION_INDEX,
                DECISION_VALUE,
                *_refined_action_roles(
                    refinement=action_refinement(
                        context=context, Q_and_F=Q_and_F_functions[period]
                    )
                ),
                *(
                    (
                        frozendict(
                            {
                                shock: StateAxesLeading(
                                    state_names=(),
                                    dtype=jnp.int32
                                    if isinstance(law, Discrete)
                                    else canonical_float_dtype(),
                                    shape=(),
                                )
                                for binding in (
                                    context.current_iid_draw_plan.bindings.values()
                                )
                                for shock, law in binding.group.shocks.items()
                            }
                        ),
                        StateAxesLeading(
                            state_names=(),
                            n_free_leading_axes=1,
                            dtype=jnp.bool_,
                        ),
                    )
                    if context.current_iid_draw_plan is not None
                    else ()
                ),
                *_bound_output_roles(function=Q_and_F_functions[period]),
            ),
            disposition=CoreExecutionDisposition.PLANNED,
            donation_candidates=(),
        )
    return frozendict(decision)


def attach_gated_simulation_programs(
    *,
    regimes: frozendict[RegimeName, Regime],
    regime_names_to_ids: RegimeNamesToIds,
) -> frozendict[RegimeName, Regime]:
    """Attach the two planned gated families after every edge is resolved."""
    attached = dict(regimes)
    n_steps = (
        max(step for regime in regimes.values() for step in regime.active_periods) + 1
    )
    for name, regime in regimes.items():
        if not regime.gated_edges:
            continue
        fold = {}
        route = {}
        for step in regime.active_periods:
            if step + 1 >= n_steps:
                continue
            folded_targets = tuple(
                target
                for target in by_position(
                    items=regime.gated_edges,
                    position=lambda target: regimes[target].regime_id,
                )
                if step + 1 in regime.gated_edges[target].folds_by_period
            )
            if not folded_targets:
                continue
            fold[step] = CoreProgram(
                name=GATE_FOLD_PROGRAM,
                function=_GateFoldBody(
                    regime=regime, name=name, regimes=regimes, period=step
                ),
                argument_builder=_ArgumentsBoundAtDispatch(
                    program_name=GATE_FOLD_PROGRAM
                ),
                requirements=CoreExecutionRequirements(),
                output_roles=frozendict(
                    dict.fromkeys(folded_targets, GATED_CONTINUATION)
                ),
                disposition=CoreExecutionDisposition.PLANNED,
                donation_candidates=(),
            )
            route[step] = CoreProgram(
                name=GATE_ROUTE_PROGRAM,
                function=_GateRouteBody(
                    regime=regime,
                    regime_names_to_ids=regime_names_to_ids,
                    fold_period=step + 1,
                ),
                argument_builder=_ArgumentsBoundAtDispatch(
                    program_name=GATE_ROUTE_PROGRAM,
                    agent_arg_names=_GATE_ROUTE_AGENT_ARG_NAMES,
                ),
                requirements=CoreExecutionRequirements(
                    tiled_axes=(agent_axis(state_names=regime.simulation.state_names),)
                ),
                output_roles=(
                    frozendict(
                        {
                            target: frozendict(
                                {
                                    "closed": GATED_ROUTE_MASK,
                                    "projected": frozendict(
                                        {
                                            fallback: frozendict(
                                                dict.fromkeys(
                                                    regimes[
                                                        fallback
                                                    ].simulation.state_names,
                                                    GATED_NEXT_STATE,
                                                )
                                            )
                                            for fallback in unique_in_order(
                                                tuple(
                                                    leg.realized_fallback.regime
                                                    for leg in regime.gated_edges[
                                                        target
                                                    ].legs
                                                )
                                            )
                                        }
                                    ),
                                }
                            )
                            for target in folded_targets
                        }
                    ),
                    GATED_REGIME_ID,
                    GATED_ROLE,
                ),
                disposition=CoreExecutionDisposition.PLANNED,
                donation_candidates=(),
            )
        attached[name] = dataclasses.replace(
            regime,
            simulation=dataclasses.replace(
                regime.simulation,
                programs=dataclasses.replace(
                    regime.simulation.programs,
                    gate_fold=frozendict(fold),
                    gate_route=frozendict(route),
                ),
            ),
        )
    return frozendict(attached)


# Payload consumer routes whose forward reads chunk admission profiles: the finite
# NNBEGM bank runs as declared programs. The flat EGM and NB-EGM state-grid
# policy-first reads (`egm_off_grid`, `nbegm_grid`) and the continuous-outer read
# (`nnbegm_nested`) each run as one compiled producer beside the grid argmax.
PROFILED_POLICY_ROUTES = frozenset(
    {"nnbegm_finite", "nnbegm_nested", "egm_off_grid", "nbegm_grid"}
)


def budgeted_simulation_programs_ready(
    *, regimes: frozendict[RegimeName, Regime], n_steps: int, enable_jit: bool
) -> bool:
    """Return whether budgeted simulation can profile every forward unit it runs.

    Requirements derive from `forward_regimes_by_period`, the inventory profiling
    and dispatch walk. A unit needs compiled programs, an in-graph decision route
    and the gate stages it folds; a registered regime no agent can occupy owes
    nothing, so its declaration never vetoes admission. Chunk admission and the
    simulation loop both ask this one question.
    """
    return enable_jit and all(
        gated_simulation_programs_ready(regime=regime, period=step, n_steps=n_steps)
        and not (
            regime.simulation.replay_route.policy_applicable
            and regime.simulation.replay_route.consumer_route
            not in PROFILED_POLICY_ROUTES
        )
        and regime.simulation.external_replay_route is None
        for step, active in enumerate(
            forward_regimes_by_period(regimes=regimes, n_steps=n_steps)
        )
        for _, regime in active
    )


def gated_simulation_programs_ready(
    *, regime: Regime, period: int, n_steps: int
) -> bool:
    """Return whether a forward unit's gate stages have planned programs.

    The unit owes a fold and a route program exactly when a gated edge folds at
    the next period. Otherwise its required gate domain is empty and satisfied.
    """
    if period + 1 >= n_steps or not any(
        period + 1 in edge.folds_by_period for edge in regime.gated_edges.values()
    ):
        return True
    programs = regime.simulation.programs
    return all(
        period in family
        and family[period].disposition is CoreExecutionDisposition.PLANNED
        for family in (programs.gate_fold, programs.gate_route)
    )


def forward_regimes_by_period(
    *, regimes: frozendict[RegimeName, Regime], n_steps: int
) -> tuple[tuple[tuple[RegimeName, Regime], ...], ...]:
    """Return, per period, the regimes whose forward programs simulation runs.

    A `(period, regime)` pair is forward work only when an agent can occupy it:
    the regime is active at the period and the simulation graph reaches it. A
    pair solved only for its value (a perceived target no agent physically
    enters) has no decision program and is absent here, while its solved value
    stays available to the decisions that read it. Each period follows regime IDs,
    except that a gated edge's target runs before
    its fallbacks (`order_targets_before_fallbacks`). Chunk
    profiling (the compilation wave and the
    sequential carrier walk) and dispatch all read this one inventory.
    """
    return tuple(
        order_targets_before_fallbacks(
            active=_forward_regimes_at(regimes=regimes, period=step),
            regimes=regimes,
            period=step,
        )
        for step in range(n_steps)
    )


def _forward_regimes_at(
    *, regimes: frozendict[RegimeName, Regime], period: int
) -> frozendict[RegimeName, Regime]:
    """Return the regimes with a decision program at `period`."""
    return frozendict(
        {
            name: regime
            for name, regime in regimes.items()
            if period in regime.simulation.programs.decision
        }
    )


def gated_fallback_pairs(
    *,
    active: frozenset[RegimeName],
    regimes: frozendict[RegimeName, Regime],
    period: int,
) -> frozenset[tuple[RegimeName, RegimeName]]:
    """Return the `(target, fallback)` pairs that order the regimes of `period`.

    An agent is rerouted out of a gated target only in a period in which the
    gate lands, so only those gates count. Both regimes must run in the period.
    A gate whose fallback is its own target is no pair: that regime decides
    again for its rerouted rows. The run order and the build check both read
    this one set, so they cannot disagree about a cycle.
    """
    return frozenset(
        (target, leg.realized_fallback.regime)
        for regime in regimes.values()
        for target, edge in regime.gated_edges.items()
        if target in active and period in edge.folds_by_period
        for leg in edge.legs
        if leg.realized_fallback.regime in active
        and leg.realized_fallback.regime != target
    )


def order_targets_before_fallbacks(
    *,
    active: frozendict[RegimeName, Regime],
    regimes: frozendict[RegimeName, Regime],
    period: int,
) -> tuple[tuple[RegimeName, Regime], ...]:
    """Order a period's regimes so each gated target runs before its fallbacks.

    An agent rerouted out of a gated target acts in a fallback regime in the
    same period, so that fallback must not have run yet. Only the gates that
    land in `period` order it (`gated_fallback_pairs`). The order is the regime
    ID order wherever that already satisfies this, and otherwise the regime with
    the lowest ID whose targets have all run comes next. Rows are disjoint
    across regimes and random keys are addressed by regime id, so the order does
    not change any other result.

    Raises:
        RuntimeError: No waiting regime is ready, so the gates form a cycle that
            `fail_if_gated_fallbacks_form_a_cycle` should have refused when the
            model was built.
    """
    pairs = gated_fallback_pairs(
        active=frozenset(active), regimes=regimes, period=period
    )
    must_follow = frozendict(
        {
            name: frozenset(target for target, fallback in pairs if fallback == name)
            for name in active
        }
    )
    waiting = by_position(items=active, position=lambda name: active[name].regime_id)
    ordered: tuple[RegimeName, ...] = ()
    while waiting:
        ready = next(
            (name for name in waiting if must_follow[name] <= frozenset(ordered)),
            None,
        )
        if ready is None:
            msg = (
                f"Internal error: at period {period} the gated targets and "
                f"fallbacks of {waiting} form a cycle. The build check "
                "`fail_if_gated_fallbacks_form_a_cycle` should have refused "
                "this model."
            )
            raise RuntimeError(msg)
        ordered = (*ordered, ready)
        waiting = tuple(name for name in waiting if name != ready)
    return tuple((name, active[name]) for name in ordered)


def fail_if_gated_fallbacks_form_a_cycle(
    *, regimes: frozendict[RegimeName, Regime], ages: TimeAxis
) -> None:
    """Refuse gates whose targets and fallbacks form a cycle within one period.

    A gate into `a` whose route falls back to `b`, and a gate into `b` whose
    route falls back to `a`, landing in the same period, leave no order in which
    every fallback runs after the targets it serves; longer loops likewise. A
    gate whose fallback is its own target is no cycle, and gates that land in
    different periods never meet. A `Transition.roles` entry is lowered into a
    gate that falls back to its own target, so roles never form a cycle. The
    check reads the same pairs as the run order (`gated_fallback_pairs`) and
    names every cycle of the model, its regimes in regime-id order, with every
    period in which it forms.

    Raises:
        ModelInitializationError: The gates form at least one cycle.
    """
    cycles_by_period = tuple(
        (
            step,
            _cycles(
                pairs=gated_fallback_pairs(
                    active=frozenset(_forward_regimes_at(regimes=regimes, period=step)),
                    regimes=regimes,
                    period=step,
                ),
                regimes=regimes,
            ),
        )
        for step in range(step_count(ages))
    )
    cycles = unique_in_order(
        tuple(cycle for _, period_cycles in cycles_by_period for cycle in period_cycles)
    )
    if not cycles:
        return
    raise ModelInitializationError(
        format_messages(
            tuple(
                _cycle_message(
                    cycle=cycle,
                    steps=tuple(
                        step
                        for step, period_cycles in cycles_by_period
                        if cycle in period_cycles
                    ),
                    ages=ages,
                )
                for cycle in cycles
            )
        )
    )


def _cycles(
    *,
    pairs: frozenset[tuple[RegimeName, RegimeName]],
    regimes: frozendict[RegimeName, Regime],
) -> tuple[tuple[RegimeName, ...], ...]:
    """Return the groups of regimes that reach each other through `pairs`.

    Each group lists its regimes in regime-id order; the groups follow the
    regime id of their first member.
    """
    names = frozenset(name for pair in pairs for name in pair)
    successors = frozendict(
        {
            name: frozenset(fallback for target, fallback in pairs if target == name)
            for name in names
        }
    )
    reach = frozendict(
        {name: _reachable(start=name, successors=successors) for name in names}
    )
    groups = frozenset(
        frozenset(
            other for other in names if other in reach[name] and name in reach[other]
        )
        for name in names
        if name in reach[name]
    )
    return by_position(
        items=frozenset(
            by_position(items=group, position=lambda name: regimes[name].regime_id)
            for group in groups
        ),
        position=lambda group: int(regimes[group[0]].regime_id),
    )


def _reachable(
    *,
    start: RegimeName,
    successors: frozendict[RegimeName, frozenset[RegimeName]],
) -> frozenset[RegimeName]:
    """Return every regime reachable from `start` in one or more steps."""
    reached: frozenset[RegimeName] = frozenset()
    frontier = successors[start]
    while frontier - reached:
        reached |= frontier
        frontier = frozenset(name for regime in frontier for name in successors[regime])
    return reached


def _cycle_message(
    *, cycle: tuple[RegimeName, ...], steps: tuple[int, ...], ages: TimeAxis
) -> str:
    """Name one cycle of gates and the periods in which it forms."""
    regimes = ", ".join(f"'{name}'" for name in cycle)
    kind = coordinate_kind(ages)
    labels = ", ".join(
        display_age_at(ages=ages, step=step) if kind == "age" else str(step)
        for step in steps
    )
    when = f"{kind}{'s' if len(steps) > 1 else ''} {labels}"
    return (
        f"The gates into {regimes} fall back to one another in a cycle at {when}. "
        "No order of these regimes runs every fallback after the targets it "
        "serves, so an agent rerouted within the cycle could not act in that "
        "period. Give one of these gates a fallback outside the cycle, or its own "
        "target, or let the gates land in different periods."
    )


#: Gate-route operands partitioned across agents; every other one is shared.
_GATE_ROUTE_AGENT_ARG_NAMES = (
    "next_states",
    "new_agent_regime_ids",
    "agents_in_regime",
    "own_member",
    "new_own_member",
)


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _GateFoldBody:
    """One period's gated continuations, folded on the regime-level grids.

    The fold reads the next period's value arrays over each
    target's own grid and writes the substituted continuation over that same
    grid. No operand and no output carries an agent axis, so the body is
    replicated rather than partitioned wherever the population is spread over
    several devices, and the grids it publishes stay shared operands of the
    gate route that consumes them.
    """

    regime: Regime
    name: RegimeName
    regimes: frozendict[RegimeName, Regime]
    period: int

    @property
    def agent_shard_arg_names(self) -> tuple[str, ...]:
        """Declare that the fold partitions nothing: it has no agent axis."""
        return ()

    def __call__(
        self,
        *,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        target_states_by_target: (
            frozendict[
                RegimeName, frozendict[StateName, ContinuousState | DiscreteState]
            ]
            | None
        ),
        edge_values: frozendict[RegimeName, frozendict[RegimeName, FloatND]],
        flat_params: FlatParams,
        fold_age: FoldAge,
        __lcm_agent_width__: int | None = None,
    ) -> PytreeValue:
        """Fold the gated continuations from the arguments the program hands over.

        The planner hands every simulation body its agent width under
        `AGENT_WIDTH_KEYWORD`, a static argument; the fold has no agent axis, so
        it accepts the width and does not read it.
        """
        del __lcm_agent_width__
        folded = simulation_gate_fold(
            regime=self.regime,
            regime_name=self.name,
            regimes=self.regimes,
            period=self.period,
            next_regime_to_V_arr=next_regime_to_V_arr,
            base_state_action_spaces=frozendict({}),
            target_states_by_target=target_states_by_target,
            edge_values=edge_values,
            flat_params=flat_params,
            fold_age=fold_age,
        )
        return frozendict(
            {
                target: folded[target]
                for target in self.regime.gated_edges
                if target in folded
            }
        )


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _GateRouteBody:
    """Each agent's own passage through its regime's gated edges.

    Every step is taken at the agent's own row: the gate is recomputed at
    that row's realized candidate state, its leg's destinations follow the role
    the row carries, and the fallback coordinates are written under an
    elementwise mask. Nothing reduces, sorts or scatters across rows, so the
    population may be partitioned over devices while the folded continuation
    grids and the params stay shared.
    """

    regime: Regime
    regime_names_to_ids: RegimeNamesToIds
    fold_period: int

    @property
    def agent_shard_arg_names(self) -> tuple[str, ...]:
        """Name the operands whose leaves carry the independent agent axis."""
        return _GATE_ROUTE_AGENT_ARG_NAMES

    def __call__(
        self,
        *,
        edge_values: frozendict[RegimeName, frozendict[RegimeName, FloatND]],
        next_states: StatesPerRegime,
        new_agent_regime_ids: Int1D,
        agents_in_regime: Bool1D,
        flat_params: FlatParams,
        own_member: Int1D,
        new_own_member: Int1D,
        fold_age: FoldAge,
        __lcm_agent_width__: int | None,
    ) -> PytreeValue:
        """Route each agent from the arguments and the planner's agent width.

        The width arrives under `AGENT_WIDTH_KEYWORD`, a named static argument.
        """
        return simulation_gate_route_delta(
            regime=self.regime,
            fold_period=self.fold_period,
            edge_values=edge_values,
            candidate_states=next_states,
            regime_names_to_ids=self.regime_names_to_ids,
            new_agent_regime_ids=new_agent_regime_ids,
            agents_in_regime=agents_in_regime,
            flat_params=flat_params,
            own_member=own_member,
            new_own_member=new_own_member,
            fold_age=fold_age,
            agent_width=__lcm_agent_width__,
        )


def _fail_if_the_streamed_reduction_is_wrong(
    *, regime_name: RegimeName, has_taste_shocks: bool
) -> None:
    """Refuse a streamed decision whose reduction is not the exact hard max.

    The simulate decision mirrors the solve: it streams exactly where the solve
    kernel streams, so both reduce the same canonical product with the same
    exact hard max and a period's two phases cannot disagree about the winner.
    That mirror is sound only for a regime whose action reduction *is* that hard
    max. A taste shock adds a per-agent Gumbel term to the choice, which makes
    the streamed body answer a different question than the regime asks, so the
    mismatch is refused here rather than left to the classifier's ordering.
    """
    if not has_taste_shocks:
        return
    msg = (
        f"Regime {regime_name!r} would declare a streamed simulation "
        "decision, but taste shocks draw a per-agent Gumbel term, so its "
        "action reduction is not the exact hard max the streamed body folds. "
        "Declare a dense action product for this regime instead."
    )
    raise ExecutionPlanningError(msg)


def _decision_agent_arg_names(*, context: SolverBuildContext) -> tuple[str, ...]:
    """Return the decision arguments carrying a per-agent leading axis."""
    names = context.state_action_space.state_names
    if context.has_taste_shocks:
        names = (*names, "taste_shock_key")
    if context.current_iid_draw_plan is not None:
        names = unique_in_order(
            (
                *names,
                *context.current_iid_draw_plan.state_input_order,
                CURRENT_IID_KEYS_ARGUMENT,
                CURRENT_IID_OVERRIDES_ARGUMENT,
            )
        )
    return names


def _decision_value_reads(
    *, context: SolverBuildContext, period: int
) -> tuple[ValueRead, ...]:
    """Declare every stored value leaf one period's decision reads."""
    target_regimes = (
        ()
        if period == context.solution_reachability.n_steps - 1
        else context.solution_reachability.targets(
            step=period, source=context.regime_name
        )
    )
    return _value_reads(
        regime_name=context.regime_name,
        ages=context.ages,
        period=period,
        target_regimes=target_regimes,
        edge_reference_regimes=_edge_reference_regimes_for_targets(
            context=context, target_regimes=target_regimes
        ),
        edge_target_regimes=context.edge_target_regimes,
    )


def _bound_output_roles(*, function: QAndFFunction) -> tuple[StateAxesLeading, ...]:
    """Declare one scalar Boolean leaf per mandatory canonical integrity flag."""
    return tuple(
        StateAxesLeading(state_names=(), dtype=jnp.bool_, shape=())
        for _ in range(2 * len(runtime_bound_specs(function=function)))
    )


def _flatten_agent_integrity[Output: PytreeValue](
    *, result: BoundedResult[Output], n_records: int, n_query_records: int
) -> tuple[PytreeValue, ...]:
    """Require scalar Boolean summaries before exposing the agent core's outputs."""
    if (
        not isinstance(result, BoundedResult)
        or len(result.bound_status) != n_records
        or len(result.query_status or ()) != n_query_records
    ):
        raise TypeError("Agent summaries must match model-owned declarations.")
    if any(
        flag.shape != () or flag.dtype != jnp.bool_
        for status in (*result.bound_status, *(result.query_status or ()))
        for flag in status
    ):
        raise TypeError("Agent integrity outputs must be scalar Boolean arrays.")
    outputs = tree_tuple(result.output)
    return (
        *outputs,
        *(
            flag
            for status in (*result.bound_status, *(result.query_status or ()))
            for flag in status
        ),
    )


def _refined_action_roles(*, refinement: ActionRefinement | None) -> tuple[str, ...]:
    """Name the refined continuous actions a decision publishes after its value."""
    if refinement is None:
        return ()
    return tuple(
        f"{REFINED_ACTION_PREFIX}{name}" for name in refinement.continuous_action_names
    )


def _decision_body(
    *,
    Q_and_F: QAndFFunction,
    dense_reducer: Callable[..., PytreeValue],
    context: SolverBuildContext,
    streams_actions: bool,
    action_width_keyword: str,
    agent_arg_names: tuple[ReferenceName, ...],
) -> Callable[..., PytreeValue]:
    """Build one period group's decision body, tiled over the agent axis."""
    n_bound_records = len(runtime_bound_specs(function=Q_and_F))
    if not streams_actions:
        return _AgentTiled(
            func=dense_reducer,
            agent_arg_names=agent_arg_names,
            n_bound_records=n_bound_records,
        )
    action_names = context.state_action_space.action_names
    state_names = context.state_action_space.state_names
    q_and_f_arg_names = frozenset(inspect.signature(Q_and_F).parameters)
    extra_param_names = _get_extra_param_names(
        Q_and_F=Q_and_F, action_names=action_names, state_names=state_names
    )
    extra_param_names = list(
        unique_in_order((*extra_param_names, *context.pareto_weights.param_names))
    )
    cell = with_signature(
        _StreamedArgmaxQOverA(
            Q_and_F=Q_and_F,
            action_names=action_names,
            q_and_f_arg_names=q_and_f_arg_names,
            action_width_keyword=action_width_keyword,
            members=context.members,
            pareto_weights=context.pareto_weights,
            refinement=action_refinement(context=context, Q_and_F=Q_and_F),
        ),
        args=[
            "next_regime_to_V_arr",
            *action_names,
            *state_names,
            *extra_param_names,
            action_width_keyword,
        ],
        return_annotation="tuple[IntND, FloatND]",
        enforce=False,
    )
    if context.current_iid_draw_plan is not None:
        cell = context.current_iid_draw_plan.wrap(cell)
    return _AgentTiled(
        func=cell,
        agent_arg_names=agent_arg_names,
        n_bound_records=n_bound_records,
    )


def _lookup_body_and_roles(
    *,
    Q_and_F: QAndFFunction,
    has_taste_shocks: bool,
    n_discrete_action_axes: int,
    members: tuple[str, ...],
    pareto_weights: ParetoWeights,
    refinement: ActionRefinement | None,
) -> tuple[Callable[..., Callable[..., PytreeValue]], tuple[str, ...]]:
    """Return the lookup body for one kernel and the roles it publishes, in order."""
    match has_objective_profile(Q_and_F=Q_and_F), has_taste_shocks:
        case True, True:
            return (
                partial(
                    DecoupledTasteShockLookup,
                    n_discrete_action_axes=n_discrete_action_axes,
                    members=members,
                    pareto_weights=pareto_weights,
                ),
                DECOUPLED_TASTE_SHOCK_LOOKUP_OUTPUT_ROLES,
            )
        case True, False:
            return (
                partial(
                    DecoupledWithActionParts,
                    members=members,
                    pareto_weights=pareto_weights,
                ),
                DECOUPLED_LOOKUP_OUTPUT_ROLES,
            )
        case False, True:
            return (
                partial(
                    HouseholdTasteShockLookup,
                    n_discrete_action_axes=n_discrete_action_axes,
                    members=members,
                    pareto_weights=pareto_weights,
                ),
                TASTE_SHOCK_LOOKUP_OUTPUT_ROLES,
            )
        case _:
            return (
                partial(
                    _DecisionWithActionParts,
                    members=members,
                    pareto_weights=pareto_weights,
                    refinement=refinement,
                ),
                (
                    ACTION_INDEX,
                    DECISION_VALUE,
                    *_refined_action_roles(refinement=refinement),
                    *ACTION_PARTS_ROLES,
                ),
            )


# Derived programs keyed by the source program's identity and the kept parts. The
# source is held alongside so its identity cannot be reused while the entry lives.
type KeptPartsPrograms = SharedCache[
    tuple[int, frozenset[str]], tuple[CoreProgram, CoreProgram]
]


def with_kept_action_parts(
    *, program: CoreProgram, roles: frozenset[str], cache: KeptPartsPrograms
) -> CoreProgram:
    """Return a lookup decision with its parts that publishes only the parts in `roles`.

    The decision's own outputs are always published, followed by the kept parts in
    the order the program publishes them. The selection is made at each state cell, so
    a dropped part is never stacked over the agents. Keeping every part returns
    `program` unchanged; one object per kept subset keeps the executor's
    compiled-route cache warm. `cache` belongs to the owner of `program`, so the
    derived programs live exactly as long as it does; the owner serializes calls.
    """
    unknown = roles - set(LOOKUP_PART_ROLES)
    if unknown:
        msg = (
            f"Unknown action part roles {sorted(unknown)}; known: {LOOKUP_PART_ROLES}."
        )
        raise ValueError(msg)
    published = tuple(
        role for role in tree_tuple(program.output_roles) if isinstance(role, str)
    )
    if roles >= {role for role in published if role in LOOKUP_PART_ROLES}:
        return program
    key = (id(program), roles)

    def derive() -> tuple[CoreProgram, CoreProgram]:
        kept = tuple(
            role for role in published if role not in LOOKUP_PART_ROLES or role in roles
        )
        return (
            program,
            dataclasses.replace(
                program,
                function=_select_cell_outputs(
                    function=program.function,
                    positions=tuple(published.index(role) for role in kept),
                ),
                output_roles=(
                    *kept,
                    *(
                        role
                        for role in tree_tuple(program.output_roles)
                        if not isinstance(role, str)
                    ),
                ),
            ),
        )

    return cache.get_or_build(key=key, build=derive)[1]


def _select_cell_outputs(
    *, function: Callable[..., PytreeValue], positions: tuple[int, ...]
) -> Callable[..., PytreeValue]:
    """Return `function` with its tiled cell body publishing only `positions`.

    `function` is an agent-tiled body, possibly under the keyword bindings the
    model layer wraps around it; the bindings are kept around the new body.
    """
    bindings: list[dict[str, PytreeValue]] = []
    inner = function
    while isinstance(inner, partial):
        if inner.args:
            msg = "A simulation body takes keyword bindings only."
            raise TypeError(msg)
        bindings.append(inner.keywords)
        inner = inner.func
    tiled = cast("_AgentTiled", inner)
    selected: Callable[..., PytreeValue] = dataclasses.replace(
        tiled,
        func=with_signature(
            _SelectedOutputs(body=tiled.func, positions=positions),
            args=list(inspect.signature(tiled.func).parameters),
            enforce=False,
        ),
    )
    for keywords in reversed(bindings):
        selected = partial(selected, **keywords)
    return selected


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _SelectedOutputs:
    """A cell body that publishes only some of the outputs of another."""

    __name__: ClassVar[str] = "argmax_and_max_Q_over_a_with_kept_parts"
    """Name `dags` reads off the callable when it reports an invalid argument."""

    body: Callable[..., PytreeValue]
    """The cell body whose output tuple is selected from."""

    positions: tuple[int, ...]
    """Positions of the published outputs in the output tuple of `body`."""

    def __call__(
        self, **kwargs: PytreeValue
    ) -> tuple[PytreeValue, ...] | BoundedResult[tuple[PytreeValue, ...]]:
        """Return the outputs of `body` at `positions`."""
        result = self.body(**kwargs)
        outputs = result.output if isinstance(result, BoundedResult) else result
        selected = tuple(tree_tuple(outputs)[position] for position in self.positions)
        return (
            BoundedResult[tuple[PytreeValue, ...]](
                output=selected,
                bound_status=result.bound_status,
                query_status=result.query_status,
            )
            if isinstance(result, BoundedResult)
            else selected
        )


def _decision_with_action_parts(
    *,
    Q_and_F: QAndFFunction,
    action_names: tuple[ActionName, ...],
    body: Callable[..., Callable[..., PytreeValue]],
    pareto_weights: ParetoWeights,
) -> Callable[..., PytreeValue]:
    """Return the dense decision extended by the parts it reduces.

    The result takes the arguments of the parts form of `Q_and_F` mapped once
    over the action product, plus every argument the regime's Pareto weights
    read, and calls `body` built from it: the hard max over that `Q` and `F`, or
    the EV1 reduction the solve applies, both without a taste-shock draw.
    """
    bounded = has_action_integrity(function=Q_and_F)
    parts = productmap(
        func=BoundedQAndF(function=Q_and_F, parts=True)
        if bounded
        else get_Q_and_F_parts(Q_and_F=Q_and_F),
        variables=action_names,
        batch_sizes=frozendict.fromkeys(action_names, 0),
        bound_summary=bounded,
    )
    return with_signature(
        (
            _BoundActionPartsBody(
                parts=cast("Callable[..., BoundedResult[QAndFParts]]", parts),
                body=body,
            )
            if bounded
            else body(parts=parts)
        ),
        args=list(
            unique_in_order(
                (
                    *inspect.signature(parts).parameters,
                    *pareto_weights.arg_names,
                )
            )
        ),
        return_annotation="tuple[FloatND | IntND | BoolND, ...]",
        enforce=False,
    )


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _BoundActionPartsBody:
    """Keep bound integrity beside a readout of the same evaluated action parts."""

    __name__: ClassVar[str] = "action_parts_with_bound_summary"
    """Name advertised by the canonical action readout wrapper."""

    parts: Callable[..., BoundedResult[QAndFParts]]
    """Canonical action evaluation with its integrity records."""
    body: Callable[..., Callable[..., PytreeValue]]
    """Readout constructor consuming already evaluated ordinary parts."""

    def __call__(self, **kwargs: PytreeValue) -> BoundedResult[PytreeValue]:
        evaluated = self.parts(**kwargs)
        readout = self.body(
            parts=partial(_evaluated_action_parts, parts=evaluated.output)
        )
        return BoundedResult(
            output=readout(**kwargs),
            bound_status=evaluated.bound_status,
            query_status=evaluated.query_status,
        )


def _evaluated_action_parts(*, parts: QAndFParts, **_kwargs: PytreeValue) -> QAndFParts:
    """Return the ordinary parts already evaluated by the canonical action owner."""
    return parts


def _given_action_values(
    *, Q: FloatND, F: BoolND, **_kwargs: PytreeValue
) -> tuple[FloatND, BoolND]:
    """Return action values and feasibility already evaluated over the product."""
    return Q, F


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _DecisionWithActionParts:
    """The dense hard-max decision at one state cell, with the parts it maximizes.

    Returns the chosen flat index and its value, followed by the action values
    `Q`, their feasibility `F`, the flow utility `U` and the certainty-equivalent
    continuation `CE` over the action product, all from one evaluation of the
    regime's kernel, reduced as the dense decision reduces them. A cell without a
    feasible action publishes index -1. `Q`, `U` and `CE` are unmasked: an
    infeasible entry holds what the action would have; the objective masks `Q`
    with `F`. The value, `Q`, `U` and `CE` carry the trailing member axis.
    """

    __name__: ClassVar[str] = "argmax_and_max_Q_over_a_with_action_parts"
    """Name `dags` reads off the callable when it reports an invalid argument."""

    parts: Callable[..., QAndFParts]
    """The kernel's parts, mapped over the action product."""

    members: tuple[str, ...]
    """Ordered member names of the regime."""

    pareto_weights: ParetoWeights
    """The regime's Pareto weight evaluator."""

    refinement: ActionRefinement | None = dataclasses.field(
        default=None, metadata={"fingerprint_omit_if_default": True}
    )
    """The search between grid points around the winner, or `None`."""

    def __call__(self, **kwargs: PytreeValue) -> ActionPartsDecisionOutput:
        """Return the chosen flat index, its value, and `Q`, `F`, `U` and `CE`.

        With a refinement, the value is the one at the refined continuous actions,
        which follow it.
        """
        parts = self.parts(**kwargs)
        # The argmax takes the parts' keyword arguments, which arrive as pytrees.
        decision = cast(
            "Callable[..., BoundedArgmaxOutput]",
            _HardMaxArgmaxQOverA(
                Q_and_F=partial(_given_action_values, Q=parts.Q, F=parts.F),
                members=self.members,
                pareto_weights=self.pareto_weights,
            ),
        )
        index, value = tuple_of(value=decision(**kwargs), leaf=jax.Array, length=2)
        refined: tuple[FloatND, ...] = ()
        if self.refinement is not None:
            value, refined = self.refinement(
                action_id=index, member_values=value, arguments=frozendict(kwargs)
            )
        return index, value, *refined, parts.Q, parts.F, parts.U, parts.CE


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _StreamedArgmaxQOverA:
    """The argmax of Q over a streamed action product, at one state cell.

    Publishes the flat identity of the winning action in the canonical C order
    of the action product, and every member's value there — the same pair the
    dense canonical reducer publishes, obtained by the exact collective stream of
    `build_streaming_collective_max_Q_over_a`, whose winner and tie rule are the
    dense collective argmax's. A block covering the whole product maps the
    named grids and is reduced as one block, so its value can differ from a
    narrower fold's by rounding. The identity is therefore not width-invariant
    either: on a near-tie, that rounding can make the two widths name different
    actions. The tie, NaN and empty-set rules are the same at every width. An
    all-infeasible cell publishes identity -1, as the dense reducer does; no
    action grid decodes it, so a caller refuses the cell before reading its
    action.
    """

    __name__: ClassVar[str] = "streamed_argmax_and_max_Q_over_a"
    """Name `dags` reads off the callable when it reports an invalid argument."""

    Q_and_F: QAndFFunction
    """The regime's action value and feasibility, evaluated per action block or
    mapped over the named grids when one block covers the product."""

    action_names: tuple[ActionName, ...]
    """Action variable names, spanning the canonical streamed product."""

    q_and_f_arg_names: frozenset[ReferenceName]
    """The argument names `Q_and_F` declares, which select what it is handed."""

    action_width_keyword: str
    """Name of the planner-bound static action-block width in the call."""

    members: tuple[str, ...]
    """Ordered member names of the regime."""

    pareto_weights: ParetoWeights
    """The regime's Pareto weight evaluator."""

    refinement: ActionRefinement | None = dataclasses.field(
        default=None, metadata={"fingerprint_omit_if_default": True}
    )
    """The search between grid points around the winner, or `None`."""

    def __call__(
        self,
        *,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        **states_actions_params: PytreeValue,
    ) -> CellArgmaxOutput:
        """Return the chosen action's flat identity and every member's value.

        With a refinement, the values are those at the refined continuous actions,
        which follow them; the identity stays the grid point the search started at.
        """
        block_width = cast("int", states_actions_params[self.action_width_keyword])
        q_and_f_params = {
            name: value
            for name, value in states_actions_params.items()
            if name in self.q_and_f_arg_names
        }
        fold = self._household_fold(
            states_actions_params=frozendict(states_actions_params),
            block_width=block_width,
        )
        evaluated = fold(next_regime_to_V_arr=next_regime_to_V_arr, **q_and_f_params)
        result = cast(
            "CollectiveHardMaxResult",
            evaluated.output if isinstance(evaluated, BoundedResult) else evaluated,
        )
        action_id = result.best_global_action_id.astype(jnp.int32)
        member_values, refined = result.best_member_values, ()
        if self.refinement is not None:
            member_values, refined = self.refinement(
                action_id=action_id,
                member_values=member_values,
                arguments=frozendict(
                    {
                        "next_regime_to_V_arr": next_regime_to_V_arr,
                        **states_actions_params,
                    }
                ),
            )
        output = (action_id, member_values, *refined)
        return (
            BoundedResult[tuple[IntND, FloatND, *tuple[FloatND, ...]]](
                output=output,
                bound_status=evaluated.bound_status,
                query_status=evaluated.query_status,
            )
            if isinstance(evaluated, BoundedResult)
            else output
        )

    def _household_fold(
        self,
        *,
        block_width: int,
        states_actions_params: frozendict[str, PytreeValue],
    ) -> Callable[
        ..., CollectiveHardMaxResult | BoundedResult[CollectiveHardMaxResult]
    ]:
        """Return the collective stream at the cell's Pareto weights."""
        weights = self.pareto_weights
        return build_streaming_collective_max_Q_over_a(
            Q_and_F=self.Q_and_F,
            action_names=self.action_names,
            block_width=block_width,
            members=self.members,
            publishes_identity=True,
            weights=weights.compute(
                **{name: states_actions_params[name] for name in weights.arg_names}
            ),
        )


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _AgentTiled:
    """One per-agent body evaluated over tiles of the agent axis.

    The tile width arrives as a planner-bound keyword and sets the compiled
    evaluation window; the tiles are concatenated, never folded, so the result
    is the same array the whole population would produce. A body with no
    per-agent argument has no axis to tile and is called once.
    """

    __name__: ClassVar[str] = "agent_tiled"
    """Name `dags` reads off the callable when it reports an invalid argument."""

    func: Callable[..., PytreeValue]
    """The body, at one agent's state cell."""

    agent_arg_names: tuple[ReferenceName, ...]
    """Arguments carrying the per-agent leading axis this splits into tiles."""
    n_bound_records: int = dataclasses.field(
        default=0,
        metadata={"fingerprint_omit_if_default": True},
    )
    """Declared mandatory records reduced separately before row concatenation."""
    n_query_records: int = dataclasses.field(
        default=0, metadata={"fingerprint_omit_if_default": True}
    )
    """Actual projected paired-read slots kept through the same agent reduction."""

    @property
    def agent_shard_arg_names(self) -> tuple[str, ...]:
        """Declare independent ordinary rows beside explicitly declared scalar roles."""
        if self.agent_arg_names == (ACTIVE_AGENTS_ARGUMENT,):
            return ()
        return self.agent_arg_names

    def __call__(self, **kwargs: PytreeValue) -> PytreeValue:
        """Return the body's output for every agent, evaluated in tiles."""
        width = cast("int", kwargs.pop(AGENT_WIDTH_KEYWORD))
        active = cast("BoolND | None", kwargs.pop(ACTIVE_AGENTS_ARGUMENT, None))
        if active is not None and (active.ndim != 1 or active.dtype != jnp.bool_):
            raise TypeError("Agent activity must be a Boolean row mask.")
        accepted = inspect.signature(self.func).parameters
        agent_arg_names = tuple(
            name for name in self.agent_arg_names if name != ACTIVE_AGENTS_ARGUMENT
        )
        if not agent_arg_names:
            result = self.func(
                **{name: value for name, value in kwargs.items() if name in accepted}
            )
            if active is not None and (self.n_bound_records or self.n_query_records):
                bounded = cast("BoundedResult[PytreeValue]", result)
                result = dataclasses.replace(
                    bounded,
                    bound_status=reduce_bound_input_status(
                        statuses=bounded.bound_status, active=jnp.any(active)
                    ),
                    query_status=reduce_query_input_status(
                        statuses=bounded.query_status, active=jnp.any(active)
                    ),
                )
            return (
                _flatten_agent_integrity(
                    result=cast("BoundedResult[PytreeValue]", result),
                    n_records=self.n_bound_records,
                    n_query_records=self.n_query_records,
                )
                if self.n_bound_records or self.n_query_records
                else result
            )
        tiles = {name: kwargs.pop(name) for name in agent_arg_names}
        agent_tiles = frozendict(tiles)
        shared = frozendict(
            {name: value for name, value in kwargs.items() if name in accepted}
        )
        if self.n_bound_records or self.n_query_records:
            result = map_over_leading_axis(
                func=partial(_evaluate_agent_tile, func=self.func, shared=shared),
                xs=agent_tiles,
                batch_size=width,
                bound_summary=True,
                active=active,
            )
            return _flatten_agent_integrity(
                result=cast("BoundedResult[PytreeValue]", result),
                n_records=self.n_bound_records,
                n_query_records=self.n_query_records,
            )
        # A remainder shorter than the width would be traced and compiled as a
        # second program, whose rounding need not match the full tiles'. Pad it
        # with copies of the last agent so every tile has the width's shape,
        # then drop the copies. Only the remainder is padded: padding the whole
        # agent axis would give it an extent the agent mesh cannot divide,
        # and the partitioner would then replicate the result. Full tiles and
        # the padded remainder call one jitted tile, so the body is traced once.
        tile = jax.jit(
            jax.vmap(partial(_evaluate_agent_tile, func=self.func, shared=shared))
        )
        n_agents = jax.tree.leaves(agent_tiles)[0].shape[0]
        n_rest = n_agents % width
        n_full = n_agents - n_rest
        parts = []
        if n_full:
            head = jax.tree.map(
                lambda leaf: leaf[:n_full].reshape(-1, width, *leaf.shape[1:]),
                agent_tiles,
            )
            full = jax.lax.map(tile, head)
            parts.append(
                jax.tree.map(
                    lambda leaf: leaf.reshape(
                        leaf.shape[0] * leaf.shape[1], *leaf.shape[2:]
                    ),
                    full,
                )
            )
        if n_rest:
            rest = jax.tree.map(
                lambda leaf: jnp.concatenate(
                    [leaf[n_full:], jnp.repeat(leaf[-1:], width - n_rest, axis=0)]
                ),
                agent_tiles,
            )
            parts.append(jax.tree.map(lambda leaf: leaf[:n_rest], tile(rest)))
        if len(parts) == 1:
            return parts[0]
        return jax.tree.map(lambda *leaves: jnp.concatenate(leaves), *parts)


# keyword-only-exempt: library-callback=jax.lax.map
def _evaluate_agent_tile(
    agent: frozendict[ReferenceName, PytreeValue],
    *,
    func: Callable[..., PytreeValue],
    shared: frozendict[ReferenceName, PytreeValue],
) -> PytreeValue:
    """Evaluate one agent's cell of a tiled simulation body."""
    return func(**agent, **shared)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ArgumentsBoundAtDispatch:
    """The argument contract of a simulation program, refused until it runs.

    A simulation program's arguments are a per-call fact: the agent population
    arrives with the initial conditions, and the states it carries are the ones
    the previous period wrote. Nothing binds them at model build, so asking for
    them there is a defect in the caller, and this says so rather than handing
    back an argument mapping the body would silently disagree with.
    """

    program_name: str
    """Name of the program whose arguments the caller asked to bind."""

    agent_arg_names: tuple[ReferenceName, ...] = ()
    """Arguments partitioned across agents; every other operand is shared."""

    read_arg_names: frozenset[ReferenceName] | None = None
    """Arguments the program reads; `None` passes every argument of the call."""

    def __call__(self, context: CoreBuildContext) -> CoreArguments:
        """Bind the forward arguments the program reads, refusing a model build."""
        if isinstance(context, SimulationBuildContext):
            if self.read_arg_names is None:
                return context.call_arguments
            return frozendict(
                {
                    name: value
                    for name, value in context.call_arguments.items()
                    if name in self.read_arg_names
                }
            )
        msg = (
            f"Simulation program {self.program_name!r} binds its arguments at "
            f"dispatch, from the simulated population of step {context.period}, "
            "not at model build."
        )
        raise ExecutionPlanningError(msg)


__all__ = [
    "AGENT_AXIS",
    "AGENT_WIDTH_KEYWORD",
    "SimulationPrograms",
    "build_simulation_programs",
]
