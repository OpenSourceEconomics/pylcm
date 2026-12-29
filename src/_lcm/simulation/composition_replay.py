"""Once-only decisions on the composition for a fixed chunk of original agent rows."""

from dataclasses import replace
from typing import TypeIs, cast

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.current_iid import CurrentIIDDrawFrame
from _lcm.engine import Regime
from _lcm.execution.core_program import (
    CoreArguments,
    SolveBuildContext,
)
from _lcm.execution.value_transfer import ValueArtifactKind
from _lcm.policy_queries import _definition_order
from _lcm.regime_building.collective import role_code
from _lcm.shock_registry import ShockBinding
from _lcm.simulation.agent_groups import AgentRows
from _lcm.simulation.chunk_operations import regime_mask
from _lcm.simulation.composition_actions import (
    CompositionRoute,
    CompositionSimulationPlan,
    OriginalCompositionOutput,
    ParticipatingCompositionOutput,
    PreparedCompositionDecision,
    apply_retained_state_updates,
    route_original_agents,
)
from _lcm.simulation.current_iid import prepare_current_iid_keys
from _lcm.simulation.current_iid_overrides import (
    CurrentIIDOverrides,
    gather_current_iid_overrides,
)
from _lcm.simulation.memory import (
    SimulationMemory,
    execute_unit_program,
    read_value,
    run_simulation_operation,
)
from _lcm.simulation.taste_stream import prepare_decision_taste_keys
from _lcm.simulation.value_reads import PeriodSimulationReads
from _lcm.solution.host_values import DeclaredValues, StoredValues
from _lcm.solution.landing_counts import fail_on_query_landings
from _lcm.time import TimeAxis, period_of_step
from _lcm.typing import (
    ArrayTree,
    FlatParams,
    PRNGKeyND,
    PytreeValue,
    QueryArguments,
    QueryKey,
    RegimeNamesToIds,
    StatesPerRegime,
)
from _lcm.utils.containers import by_position, unique_in_order
from _lcm.utils.counts import sum_counts
from lcm.exceptions import (
    ExecutionPlanningError,
    NoFeasibleActionError,
    ShockDeclarationError,
)
from lcm.shocks import Discrete, ShockName
from lcm.typing import BoolND, FloatND, IntND, RegimeName
lazy from _lcm.policy_queries import PolicyAnswer, ScalarPolicyQueries

type _OriginalAnswers = frozendict[RegimeName, tuple[PolicyAnswer, CurrentIIDDrawFrame]]
type _FinalDecisionOutput = tuple[
    IntND, FloatND, frozendict[str, FloatND | IntND], frozendict[str, FloatND | IntND]
]


def prepare_composition_period(  # noqa: C901, PLR0915 - retain replay's ordered owner walk
    *,
    regimes: frozendict[RegimeName, Regime],
    period: int,
    states: StatesPerRegime,
    regime_ids: IntND,
    roles: IntND,
    regime_names_to_ids: RegimeNamesToIds,
    flat_params: FlatParams,
    ages: TimeAxis,
    values: StoredValues,
    owner: PeriodSimulationReads,
    key: PRNGKeyND,
    agent_slice: slice | AgentRows,
    original_n_agents: int,
    memory: SimulationMemory | None,
    period_inputs: ArrayTree,
    current_iid_overrides: CurrentIIDOverrides | None = None,
    taste_key: PRNGKeyND | None = None,
    taste_addresses: frozendict[tuple[int, RegimeName], tuple[int, ...]] = frozendict(
        {}
    ),
) -> tuple[
    StatesPerRegime,
    IntND,
    IntND,
    frozendict[RegimeName, PreparedCompositionDecision],
    PeriodSimulationReads,
    SimulationMemory | None,
]:
    """Choose at entry, route simultaneously, reveal, then prepare final actions.

    The caller still needs `period_inputs` after both decisions.
    Also returns the period's reads, holding every value the queries read, and
    the memory holding every intermediate.
    """
    actors = frozendict(
        {
            name: regime
            for name, regime in regimes.items()
            if period in regime.simulation.composition_queries
        }
    )
    if not actors:
        return states, regime_ids, roles, frozendict({}), owner, memory
    actor_order = tuple(
        by_position(items=actors, position=lambda name: actors[name].regime_id)
    )
    # The union permission binding is used only to enumerate named key sites.
    # Physical laws are evaluated solely by their actual source/target producer.
    bindings = composition_action_bindings(
        actors=actors, period=period, actor_order=actor_order
    )
    if isinstance(agent_slice, AgentRows) and (
        bindings or any(regime.has_taste_shocks for regime in actors.values())
    ):
        raise ExecutionPlanningError(
            "Current composition action innovations do not cover grouped agent rows."
        )
    names = frozenset(shock for _, binding in bindings for shock in binding.group.order)
    keys, memory = (
        prepare_current_iid_keys(
            names=names,
            key=key,
            period=period,
            agent_slice=agent_slice,
            original_n_agents=original_n_agents,
            memory=memory,
        )
        if isinstance(agent_slice, slice)
        else (frozendict({}), memory)
    )
    taste_banks = {}
    overrides = gather_current_iid_overrides(
        bank=current_iid_overrides,
        names=names,
        period=period,
        agent_slice=agent_slice,
    )
    for name in actor_order:
        regime = actors[name]
        if regime.has_taste_shocks and isinstance(agent_slice, slice):
            _, taste_banks[name], memory = prepare_decision_taste_keys(
                key=key,
                taste_key=taste_key,
                taste_address=taste_addresses.get((period, name)),
                n_agents=original_n_agents,
                agent_slice=agent_slice,
                original_n_agents=original_n_agents,
                memory=memory,
                period=period,
            )
    originals: dict[RegimeName, tuple[PolicyAnswer, CurrentIIDDrawFrame]] = {}
    projected = {}
    adjustments = {}
    routes = []
    state_updates = []
    for name in actor_order:
        regime = actors[name]
        plan = regime.simulation.composition_queries[period]
        if plan.full is None:
            continue
        holders, memory = regime_mask(
            regime_ids=regime_ids, regime_id=regime_names_to_ids[name], memory=memory
        )
        arguments, owner, memory = _query_arguments(
            plan=plan,
            queries=plan.full,
            states=states[name],
            flat_params=flat_params,
            period=period,
            ages=ages,
            values=values,
            owner=owner,
            memory=memory,
            unit=name,
            family="exit_full",
            regime=regime,
        )
        output, memory = _dispatch(
            regime=regime,
            family="exit_full",
            period=period,
            arguments=frozendict(
                {
                    "states": states[name],
                    "keys": keys,
                    "overrides": overrides,
                    "query_arguments": arguments,
                    "_holders": holders,
                    "group_params": frozendict(
                        {
                            group: flat_params.get(group, frozendict())
                            for group, _ in bindings
                        }
                    ),
                }
            ),
            n_agents=regime_ids.size,
            memory=memory,
            roots=(
                period_inputs,
                states,
                regime_ids,
                roles,
                frozendict(originals),
                keys,
                frozendict(taste_banks),
                frozendict(projected),
                frozendict(adjustments),
                overrides,
            ),
        )
        answer, frame_payload, source_projections, source_adjustments = cast(
            "OriginalCompositionOutput", output
        )
        frame = CurrentIIDDrawFrame(*frame_payload)
        originals[name] = (answer, frame)
        memory = _check_answer(
            queries=plan.full,
            answer=answer,
            frame=frame,
            holders=holders,
            memory=memory,
            regime_name=name,
            period=period_of_step(ages=ages, step=period),
            states=states[name],
            refusal="no action is feasible and no move was taken",
        )
        root = plan.full.definitions[plan.full.root]
        if root.state_updates:
            address = f"{name}:{plan.full.root}"
            projected[address] = source_projections[plan.full.root]
            state_updates.append((name, address))
        for identifier, member, query in root.composition_routes:
            target = plan.full.definitions[query].read
            address = f"{name}:{query}"
            projected[address] = source_projections[query]
            adjustments[address] = source_adjustments[query]
            destination = regimes[target.target]
            routes.append(
                CompositionRoute(
                    source=name,
                    target=target.target,
                    identifier=identifier,
                    source_role=None
                    if member == "self"
                    else regime.member_names_to_ids[member],
                    target_role=role_code(
                        name=target.role or None,
                        role_ids=destination.member_names_to_ids,
                    ),
                    projection=address,
                )
            )
    decisions = frozendict({name: record[0][1] for name, record in originals.items()})
    (final_ids, final_roles, final_states, moved, paid), memory = (
        run_simulation_operation(
            memory=memory,
            function=route_original_agents,
            arguments=frozendict(
                {
                    "original_regime_ids": regime_ids,
                    "original_roles": roles,
                    "original_states": states,
                    "decisions": decisions,
                    "projections": frozendict(projected),
                    "adjustments": frozendict(adjustments),
                    "regime_ids": regime_names_to_ids,
                }
            ),
            static_arguments=frozendict(
                {
                    "state_updates": tuple(state_updates),
                    "routes": tuple(
                        (
                            route.source,
                            route.target,
                            route.identifier,
                            route.source_role,
                            route.target_role,
                            route.projection,
                        )
                        for route in routes
                    ),
                }
            ),
            agent_arg_names=(
                "original_regime_ids",
                "original_roles",
                "original_states",
                "decisions",
                "projections",
                "adjustments",
            ),
            agent_outputs=True,
        )
    )
    final_states = dict(final_states)
    source_order = tuple(name for name in actor_order if name in originals)
    bases, memory = _merge_bases(
        source_order=source_order,
        originals=frozendict(originals),
        regime_ids=regime_ids,
        regime_names_to_ids=regime_names_to_ids,
        memory=memory,
    )
    produced, memory = run_simulation_operation(
        memory=memory,
        function=_original_produced,
        arguments=frozendict(
            {
                "regime_ids": regime_ids,
                "availability": frozendict(
                    {
                        name: frame.information_available
                        for name, (_, frame) in originals.items()
                    }
                ),
                "regime_names_to_ids": regime_names_to_ids,
            }
        ),
        static_arguments=frozendict(
            {
                "physical_names": tuple(
                    (
                        name,
                        actors[name]
                        .simulation.composition_queries[period]
                        .original_physical_names,
                    )
                    for name in source_order
                ),
            }
        ),
        agent_arg_names=("regime_ids", "availability"),
        agent_outputs=True,
    )
    prepared = {}
    for name in actor_order:
        regime = actors[name]
        plan = regime.simulation.composition_queries[period]
        queries = plan.participating[name]
        # The source Full draw chose the composition action or the exact stay action
        # once. Only movers reveal and act, in the problem their move was priced at.
        holders, memory = run_simulation_operation(
            memory=memory,
            function=_moving_actor_rows,
            arguments=frozendict(
                {
                    "moved": moved,
                    "regime_ids": final_ids,
                    "regime_id": regime_names_to_ids[name],
                }
            ),
            agent_arg_names=("moved", "regime_ids"),
            agent_outputs=True,
        )
        arguments, owner, memory = _query_arguments(
            plan=plan,
            queries=queries,
            states=final_states[name],
            flat_params=flat_params,
            period=period,
            ages=ages,
            values=values,
            owner=owner,
            memory=memory,
            unit=name,
            family="exit_participating",
            regime=regime,
        )
        query_taste_keys = frozendict(
            {queries.root: taste_banks[name]} if name in taste_banks else {}
        )
        output, memory = _dispatch(
            regime=regime,
            family="exit_participating",
            period=period,
            arguments=frozendict(
                {
                    "states": final_states[name],
                    "keys": keys,
                    "held_bases": bases,
                    "produced": produced,
                    "overrides": overrides,
                    "_holders": holders,
                    "taste_keys": query_taste_keys,
                    "query_arguments": arguments,
                    "group_params": frozendict(
                        {
                            group: flat_params.get(group, frozendict())
                            for group, _ in bindings
                        }
                    ),
                }
            ),
            n_agents=regime_ids.size,
            memory=memory,
            roots=(
                period_inputs,
                states,
                regime_ids,
                roles,
                frozendict(originals),
                frozendict(final_states),
                final_ids,
                final_roles,
                frozendict(prepared),
                keys,
                frozendict(taste_banks),
                bases,
                moved,
                paid,
                frozendict(projected),
                frozendict(adjustments),
                overrides,
                produced,
            ),
        )
        answer, frame_payload, selected_states = cast(
            "ParticipatingCompositionOutput", output
        )
        frame = CurrentIIDDrawFrame(*frame_payload)
        memory = _check_answer(
            queries=queries,
            answer=answer,
            frame=frame,
            holders=holders,
            memory=memory,
            regime_name=name,
            period=period_of_step(ages=ages, step=period),
            states=final_states[name],
            refusal="the final current-period policy has no feasible action",
        )
        if selected_states:
            final_states[name], memory = run_simulation_operation(
                memory=memory,
                function=apply_retained_state_updates,
                arguments=frozendict(
                    {
                        "states": final_states[name],
                        "updates": selected_states,
                        "holders": holders,
                    }
                ),
                agent_arg_names=("states", "updates", "holders"),
                agent_outputs=True,
            )
        source_answer, source_frame = originals.get(name, (answer, frame))
        physical_names = plan.physical_names
        reporting_sources = {name} | {
            route.source for route in routes if route.target == name
        }
        selected, memory = run_simulation_operation(
            memory=memory,
            function=_final_decision,
            static_arguments=frozendict(
                {
                    "actor_name": name,
                    "categorical_names": _categorical_names(
                        actors=actors,
                        source_order=source_order,
                        period=period,
                        bindings=bindings,
                    ),
                    "member_ids": tuple(
                        role_code(name=member, role_ids=regime.member_names_to_ids)
                        for member in regime.members
                    ),
                }
            ),
            arguments=frozendict(
                {
                    "moved": moved,
                    "roles": final_roles,
                    "paid": paid,
                    "source_indices": source_answer[1],
                    "source_value": source_answer[0],
                    "source_physical": frozendict(
                        {
                            shock: source_frame.physical[shock]
                            for shock in physical_names
                        }
                    ),
                    "target_indices": answer[1],
                    "target_value": answer[0],
                    "target_physical": frozendict(
                        {shock: frame.physical[shock] for shock in physical_names}
                    ),
                    "original_regime_ids": regime_ids,
                    "regime_names_to_ids": regime_names_to_ids,
                    "original_physical": frozendict(
                        {
                            source: original.physical
                            for source, (_, original) in originals.items()
                            if source in reporting_sources
                        }
                    ),
                    "original_available": frozendict(
                        {
                            source: original.information_available
                            for source, (_, original) in originals.items()
                            if source in reporting_sources
                        }
                    ),
                }
            ),
            agent_arg_names=(
                "moved",
                "roles",
                "paid",
                "source_indices",
                "source_value",
                "source_physical",
                "target_indices",
                "target_value",
                "target_physical",
                "original_regime_ids",
                "original_physical",
                "original_available",
            ),
            agent_outputs=True,
        )
        prepared[name] = PreparedCompositionDecision(*selected)
    return (
        frozendict(final_states),
        final_ids,
        final_roles,
        frozendict(prepared),
        owner,
        memory,
    )


def composition_action_bindings(
    *,
    actors: frozendict[RegimeName, Regime],
    period: int,
    actor_order: tuple[RegimeName, ...],
) -> tuple[tuple[str, ShockBinding], ...]:
    """Visit each named base site once in actor, query, and draw order."""
    seen: set[str] = set()
    result = []
    for name in actor_order:
        plan = actors[name].simulation.composition_queries[period]
        for queries in (plan.full, plan.participating[name]):
            if queries is None:
                continue
            for key in _definition_order(definitions=queries.definitions):
                node = queries.definitions[key]
                draw = node.context.current_iid_draw_plan
                if draw is None:
                    continue
                for group in draw.group_order:
                    binding = draw.bindings[group]
                    if (
                        group not in seen
                        and node.read.policy_information & binding.group.shocks.keys()
                    ):
                        seen.add(group)
                        result.append((group, binding))
    return tuple(result)


def values_at_landing_steps(
    *, queries: ScalarPolicyQueries, values: DeclaredValues, period: int
) -> frozendict[RegimeName, FloatND | jax.ShapeDtypeStruct]:
    """The later values the queries read, each at its regime's next decision.

    A regime is in one stage, so all reads of it after `period` have one step.
    """
    return frozendict(
        {
            read.target.regime: values[read.target.period][read.target.regime]
            for read in queries.value_reads(core_key="main")
            if read.target.period > period
        }
    )


def _query_arguments(
    *,
    plan: CompositionSimulationPlan,
    queries: ScalarPolicyQueries,
    states: frozendict[str, FloatND | IntND],
    flat_params: FlatParams,
    period: int,
    ages: TimeAxis,
    values: StoredValues,
    owner: PeriodSimulationReads,
    memory: SimulationMemory | None,
    unit: RegimeName,
    family: str,
    regime: Regime,
) -> tuple[
    frozendict[QueryKey, QueryArguments], PeriodSimulationReads, SimulationMemory | None
]:
    """Return the query operands with every declared value read placed, the reads
    and the memory charging them."""
    context = queries.definitions[queries.root].context
    landing_values = values_at_landing_steps(
        queries=queries, values=values, period=period
    )
    rows = queries.arguments(
        context=SolveBuildContext(
            state_action_space=replace(
                context.state_action_space,
                states=frozendict(states),
            ),
            next_regime_to_V_arr=landing_values,
            next_regime_to_continuation=frozendict(),
            flat_params=flat_params,
            period=period,
            ages=ages,
            same_period_regime_to_V_arr=frozendict(values.get(period, {})),
            edge_regime_to_V_arr=landing_values,
        ),
        fixed_flat_params=plan.fixed_flat_params,
    )
    if not _has_concrete_leaves(rows):
        raise ExecutionPlanningError(
            "Composition action replay needs concrete query operands."
        )
    arguments = rows
    program = getattr(regime.simulation.programs, family)[period]
    for read in program.requirements.value_reads:
        if read.target.kind is ValueArtifactKind.REGIME_VALUE:
            stored = values[read.target.period][read.target.regime]
        else:
            raise ExecutionPlanningError(
                "Composition action replay needs canonical regime-value query operands."
            )
        array, owner, memory = read_value(
            reads=owner, memory=memory, unit=unit, read=read, value=stored
        )
        arguments = _with_query_read(
            arguments=arguments, path=read.source.path, array=array
        )
    return arguments, owner, memory


def _has_concrete_leaves(
    rows: frozendict[QueryKey, CoreArguments],
) -> TypeIs[frozendict[QueryKey, QueryArguments]]:
    """Whether no query operand is a shape descriptor."""
    return not any(
        isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(rows)
    )


def _with_query_read(
    *,
    arguments: frozendict[QueryKey, QueryArguments],
    path: tuple[str | int, ...],
    array: jax.Array,
) -> frozendict[QueryKey, QueryArguments]:
    """Replace the leaf a value read addresses inside one query's arguments."""
    match path:
        case (str() as query, str() as name, *remaining) if (
            query in arguments and name in arguments[query]
        ):
            row = arguments[query]
            return arguments | {
                query: row
                | {
                    name: _replace_query_read(
                        node=row[name], path=tuple(remaining), array=array
                    )
                }
            }
    raise ExecutionPlanningError(
        "A GridSearch query value read needs its declared mapping field path."
    )


def _replace_query_read(
    *, node: PytreeValue, path: tuple[str | int, ...], array: jax.Array
) -> PytreeValue:
    """Replace the exact leaf, without flattening or dropping nested query paths."""
    if not path:
        return array
    step, *remaining = path
    if isinstance(node, frozendict) and isinstance(step, str) and step in node:
        return frozendict(
            {
                **node,
                step: _replace_query_read(
                    node=node[step], path=tuple(remaining), array=array
                ),
            }
        )
    raise ExecutionPlanningError(
        "A GridSearch query value read needs its declared mapping field path."
    )


def _dispatch(
    *,
    regime: Regime,
    family: str,
    period: int,
    arguments: frozendict[str, PytreeValue],
    n_agents: int,
    memory: SimulationMemory | None,
    roots: PytreeValue,
) -> tuple[PytreeValue, SimulationMemory | None]:
    if memory is not None:
        # Native query outputs have array leaves, including resolved law operands.
        memory = memory.with_unit_inputs(tree=cast("ArrayTree", roots))
    return execute_unit_program(
        programs=regime.simulation.programs,
        family=family,
        period=period,
        arguments=arguments,
        n_agents=n_agents,
        memory=memory,
    )


def _answer_status(
    *, valid: BoolND, support: BoolND, law_valid: BoolND, holders: BoolND
) -> tuple[BoolND, BoolND]:
    return jnp.any(holders & ~(valid & law_valid)), jnp.any(holders & ~support)


def _query_reached_landing_totals(*, counts: IntND, holders: BoolND) -> IntND:
    """Count only actual actor rows; numerical integrity is checked separately."""
    return sum_counts(counts=jnp.where(holders[..., None], counts, 0), axis=0)


def _moving_actor_rows(
    *, moved: BoolND, regime_ids: IntND, regime_id: IntND | int
) -> BoolND:
    """Select only original movers acting in this one final regime."""
    return moved & (regime_ids == regime_id)


def _check_answer(
    *,
    queries: ScalarPolicyQueries,
    answer: PolicyAnswer,
    frame: CurrentIIDDrawFrame,
    holders: BoolND,
    memory: SimulationMemory | None,
    regime_name: RegimeName,
    period: int,
    states: frozendict[str, FloatND | IntND],
    refusal: str,
) -> SimulationMemory | None:
    (invalid, empty), memory = run_simulation_operation(
        memory=memory,
        function=_answer_status,
        arguments=frozendict(
            {
                "valid": answer[3],
                "support": answer[2],
                "law_valid": frame.valid,
                "holders": holders,
            }
        ),
    )
    if bool(invalid):
        raise ShockDeclarationError(
            "A current composition action's law or query is invalid or unresolved "
            "during replay."
        )
    if bool(empty):
        row = int(np.flatnonzero(np.asarray(holders & ~answer[2]))[0])
        state = {name: np.asarray(value)[row].item() for name, value in states.items()}
        raise NoFeasibleActionError(
            f"Regime '{regime_name}', period {period}, state {state}: {refusal}."
        )
    if queries.landing_checks:
        totals, memory = run_simulation_operation(
            memory=memory,
            function=_query_reached_landing_totals,
            arguments=frozendict({"counts": answer[4], "holders": holders}),
        )
        fail_on_query_landings(
            totals=totals, checks=queries.landing_checks, phase="simulate"
        )
    return memory


def _merge_bases(
    *,
    originals: _OriginalAnswers,
    source_order: tuple[RegimeName, ...],
    regime_ids: IntND,
    regime_names_to_ids: RegimeNamesToIds,
    memory: SimulationMemory | None,
) -> tuple[frozendict[str, FloatND], SimulationMemory | None]:
    return run_simulation_operation(
        memory=memory,
        function=_original_bases,
        static_arguments=frozendict({"source_order": source_order}),
        arguments=frozendict(
            {
                "regime_ids": regime_ids,
                "bases": frozendict(
                    {name: frame.held_bases for name, (_, frame) in originals.items()}
                ),
                "regime_names_to_ids": regime_names_to_ids,
            }
        ),
        agent_arg_names=("regime_ids", "bases"),
        agent_outputs=True,
    )


def _original_bases(
    *,
    regime_ids: IntND,
    bases: frozendict[RegimeName, frozendict[str, FloatND]],
    source_order: tuple[RegimeName, ...],
    regime_names_to_ids: RegimeNamesToIds,
) -> frozendict[str, FloatND]:
    combined = {
        shock: value for name in source_order for shock, value in bases[name].items()
    }
    for name in source_order:
        source = bases[name]
        for shock, value in source.items():
            combined[shock] = jnp.where(
                regime_ids == regime_names_to_ids[name], value, combined[shock]
            )
    return frozendict(combined)


def _original_produced(
    *,
    regime_ids: IntND,
    availability: frozendict[RegimeName, frozendict[ShockName, BoolND]],
    regime_names_to_ids: RegimeNamesToIds,
    physical_names: tuple[tuple[RegimeName, tuple[ShockName, ...]], ...],
) -> frozendict[ShockName, BoolND]:
    """Retain actual producing contexts in immutable original agent order."""
    produced = {
        shock: jnp.zeros_like(regime_ids, dtype=jnp.bool_)
        for _, names in physical_names
        for shock in names
    }
    for owner, names in physical_names:
        for shock in names:
            produced[shock] |= (
                regime_ids == regime_names_to_ids[owner]
            ) & availability[owner].get(shock, True)
    return frozendict(produced)


def _categorical_names(
    *,
    actors: frozendict[RegimeName, Regime],
    source_order: tuple[RegimeName, ...],
    period: int,
    bindings: tuple[tuple[str, ShockBinding], ...],
) -> tuple[ShockName, ...]:
    """Report categorical columns in original actor and observation order."""
    categorical = frozenset(
        shock
        for _, binding in bindings
        for shock, law in binding.group.shocks.items()
        if isinstance(law, Discrete)
    )
    return unique_in_order(
        tuple(
            shock
            for name in source_order
            for shock in actors[name]
            .simulation.composition_queries[period]
            .original_physical_names
            if shock in categorical
        )
    )


def _final_decision(
    *,
    moved: BoolND,
    roles: IntND,
    paid: FloatND,
    source_indices: IntND,
    source_value: FloatND,
    source_physical: frozendict[str, FloatND | IntND],
    target_indices: IntND,
    target_value: FloatND,
    target_physical: frozendict[str, FloatND | IntND],
    original_regime_ids: IntND,
    regime_names_to_ids: RegimeNamesToIds,
    original_physical: frozendict[RegimeName, frozendict[ShockName, FloatND | IntND]],
    original_available: frozendict[RegimeName, frozendict[ShockName, BoolND]],
    actor_name: RegimeName,
    categorical_names: tuple[ShockName, ...],
    member_ids: tuple[int, ...],
) -> _FinalDecisionOutput:
    mask = moved[:, None] if source_value.ndim > 1 else moved
    if member_ids:
        adjustment = jnp.stack(
            tuple(jnp.where(roles == role, paid, 0.0) for role in member_ids),
            axis=-1,
        )
    else:
        adjustment = paid
    physical = {
        name: jnp.where(moved, target_physical[name], value)
        for name, value in source_physical.items()
    }
    reported_shocks = dict(physical)
    for source, observations in original_physical.items():
        original_rows = original_regime_ids == regime_names_to_ids[source]
        availability = original_available[source]
        for name, value in observations.items():
            if source == actor_name and name in physical:
                continue
            column = f"source__{name}" if name in physical else name
            available = original_rows & availability.get(name, True)
            missing = -1 if name in categorical_names else jnp.nan
            reported_shocks[column] = jnp.where(
                available, value, reported_shocks.get(column, missing)
            )
    # Compiler metadata reconstructs this output with sharding/abstract leaves.
    # The runtime creates its array-only record after dispatch returns arrays.
    return (
        jnp.where(moved, target_indices, source_indices),
        jnp.where(mask, target_value + adjustment, source_value),
        frozendict(physical),
        frozendict(reported_shocks),
    )
