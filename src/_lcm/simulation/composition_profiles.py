"""Inventory the actual original-choice, route and revealed-action programs."""

import logging
from collections.abc import Callable
from typing import cast

import jax
import numpy as np

from _lcm.engine import Regime
from _lcm.execution.core_program import SolveBuildContext
from _lcm.regime_building.collective import role_code
from _lcm.shock_registry import ShockBinding
from _lcm.simulation.chunk_operations import _regime_mask
from _lcm.simulation.chunk_profile_inventory import ChunkProfileInventory, abstract_tree
from _lcm.simulation.composition_actions import (
    apply_retained_state_updates,
    route_original_agents,
)
from _lcm.simulation.composition_replay import (
    _answer_status,
    _categorical_names,
    _final_decision,
    _moving_actor_rows,
    _original_bases,
    _original_produced,
    _query_reached_landing_totals,
    composition_action_bindings,
    values_at_landing_steps,
)
from _lcm.simulation.current_iid_overrides import (
    CurrentIIDOverrideSchema,
    current_iid_override_prototype,
)
from _lcm.simulation.forward_program_profiles import (
    PreparedDecisionProfile,
    _concrete_widths,
    _profile_program,
)
from _lcm.simulation.operand_placement import agent_operand_sharding
from _lcm.simulation.output_types import mapping_of, tree_mapping, tree_tuple
from _lcm.simulation.random_address import draw_window_keys
from _lcm.simulation.taste_stream import draw_taste_shock_keys
from _lcm.simulation.value_placement import simulation_value_sharding
from _lcm.solution.backward_induction import (
    CompilationWave,
    ExecutableCache,
    _resolve_compilation_workers,
    close_lowered_wave,
)
from _lcm.solution.host_values import DeclaredValues
from _lcm.time import TimeAxis
from _lcm.typing import FlatParams, PytreeValue, RegimeNamesToIds, ShapeDtypePytree
from _lcm.utils.containers import by_position
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import RegimeName

type _Carrier = frozendict[str, frozendict[str, jax.ShapeDtypeStruct]]
type _Answer = tuple[jax.ShapeDtypeStruct, ...]
type _Frame = tuple[ShapeDtypePytree, ...]
type _RouteOutput = tuple[
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
    _Carrier,
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
]


def profile_composition_period(  # noqa: C901, PLR0915 - retain replay's ordered owner walk
    *,
    inventory: ChunkProfileInventory,
    regimes: frozendict[RegimeName, Regime],
    period: int,
    states: _Carrier,
    regime_ids: jax.ShapeDtypeStruct,
    roles: jax.ShapeDtypeStruct,
    regime_names_to_ids: RegimeNamesToIds,
    flat_params: FlatParams,
    values: DeclaredValues,
    ages: TimeAxis,
    key: jax.ShapeDtypeStruct,
    taste_key: jax.ShapeDtypeStruct | None,
    n_agents: int,
    widths: frozendict[str, int],
    logger: logging.Logger,
    max_compilation_workers: int | None = None,
    current_iid_override_schema: CurrentIIDOverrideSchema = frozendict(),
) -> tuple[
    _Carrier,
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
    frozendict[str, PreparedDecisionProfile],
    ChunkProfileInventory,
]:
    """Compile independent frontiers of composition decisions, then adopt profiles.

    Full decisions read the original carrier. Revealed decisions
    read their routed outputs, so their wave starts only after those compiled
    output layouts and the resulting bases are known. The ordered inventory
    adopts actual compiled outputs and complete reports from the shared cache.
    """
    actors = frozendict(
        {
            name: regime
            for name, regime in regimes.items()
            if period in regime.simulation.composition_queries
        }
    )
    if not actors:
        return states, regime_ids, roles, frozendict(), inventory
    actor_order = tuple(
        by_position(items=actors, position=lambda name: actors[name].regime_id)
    )
    bindings = composition_action_bindings(
        actors=actors, period=period, actor_order=actor_order
    )
    devices = inventory.runtime.agent_devices
    agent = agent_operand_sharding(devices=devices)
    shared = simulation_value_sharding(stored_sharding=agent, devices=devices)
    codes = frozendict(
        {
            name: jax.ShapeDtypeStruct(
                jax.typeof(code).shape,
                jax.typeof(code).dtype,
                weak_type=jax.typeof(code).weak_type,
                sharding=shared,
            )
            for name, code in regime_names_to_ids.items()
        }
    )

    keys, tastes, inventory = _profile_window_keys(
        inventory=inventory,
        bindings=bindings,
        actors=actors,
        key=key,
        taste_key=taste_key,
        n_agents=n_agents,
        shared=shared,
    )
    params = frozendict(
        {name: flat_params.get(name, frozendict()) for name, _ in bindings}
    )
    overrides = current_iid_override_prototype(
        schema=current_iid_override_schema,
        names=tuple(shock for _, binding in bindings for shock in binding.group.order),
        n_agents=n_agents,
        sharding=agent,
    )

    def native(
        *,
        inventory: ChunkProfileInventory,
        name: str,
        family: str,
        columns: _Carrier,
        holders: jax.ShapeDtypeStruct,
        bases: ShapeDtypePytree = None,
        produced: ShapeDtypePytree = None,
        wave: CompilationWave | None = None,
    ) -> tuple[
        tuple[ShapeDtypePytree, ...], CompilationWave | None, ChunkProfileInventory
    ]:
        regime = actors[name]
        plan = regime.simulation.composition_queries[period]
        queries = plan.full if family == "exit_full" else plan.participating[name]
        if queries is None:
            raise ExecutionPlanningError("An incoming-only actor has no Full program.")
        context = queries.definitions[queries.root].context
        landing_values = values_at_landing_steps(
            queries=queries, values=values, period=period
        )
        arguments = queries.arguments(
            context=SolveBuildContext(
                state_action_space=context.state_action_space,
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
        inputs = frozendict(
            {
                "states": columns[name],
                "keys": keys,
                "overrides": overrides,
                "_holders": holders,
                **(
                    {}
                    if family == "exit_full"
                    else {
                        "taste_keys": frozendict({queries.root: tastes[name]})
                        if name in tastes
                        else frozendict()
                    }
                ),
                "query_arguments": frozendict(
                    {
                        query: frozendict(
                            {
                                key: abstract_tree(tree=value, sharding=shared)
                                for key, value in row.items()
                            }
                        )
                        for query, row in arguments.items()
                    }
                ),
                "group_params": abstract_tree(tree=params, sharding=shared),
                **({"held_bases": bases} if bases is not None else {}),
                **({"produced": produced} if produced is not None else {}),
            }
        )
        program = getattr(regime.simulation.programs, family)[period]
        if wave is not None:
            # The prepass discards these lowered-only descriptors. Ordered
            # profiling below uses the compiled executable's actual layouts.
            concrete_widths = _concrete_widths(
                program=program, n_agents=n_agents, widths=widths
            )
            wave, lowered = inventory.runtime.lower_abstract(
                program=program,
                arguments=inputs,
                period=period,
                n_agents=n_agents,
                widths=concrete_widths,
                wave=wave,
                label=(
                    f"{name} {family} (period {period}, "
                    f"widths={dict(concrete_widths)!r})"
                ),
            )
            return tree_tuple(lowered), wave, inventory
        profile = _profile_program(
            runtime=inventory.runtime,
            program=program,
            arguments=inputs,
            period=period,
            n_agents=n_agents,
            widths=widths,
        )
        adopted, inventory = inventory.compiled(
            name=f"core:{family}",
            executable=profile.executable,
            memory=profile.memory,
            arguments=profile.arguments,
        )
        return tree_tuple(adopted), None, inventory

    def check(
        *,
        inventory: ChunkProfileInventory,
        answer: _Answer,
        frame: _Frame,
        holders: jax.ShapeDtypeStruct,
        landings: bool,
    ) -> ChunkProfileInventory:
        _, inventory = inventory.operation(
            function=_answer_status,
            arguments=frozendict(
                {
                    "valid": answer[3],
                    "support": answer[2],
                    "law_valid": frame[6],
                    "holders": holders,
                }
            ),
        )
        if landings:
            _, inventory = inventory.operation(
                function=_query_reached_landing_totals,
                arguments=frozendict({"counts": answer[4], "holders": holders}),
            )
        return inventory

    originals: dict[str, tuple[_Answer, _Frame]] = {}
    projections = {}
    adjustments = {}
    routes = []
    state_updates = []
    sources = []
    for name in actor_order:
        regime = actors[name]
        queries = regime.simulation.composition_queries[period].full
        if queries is None:
            continue
        mask, inventory = inventory.operation(
            function=_regime_mask,
            arguments=frozendict({"regime_ids": regime_ids, "regime_id": codes[name]}),
            agent_arg_names=("regime_ids",),
            agent_outputs=True,
        )
        holders = cast("jax.ShapeDtypeStruct", mask)
        sources.append((name, queries, holders))
    if sources:
        with _compilation_wave(
            inventory=inventory,
            max_compilation_workers=max_compilation_workers,
            logger=logger,
        ) as opened:
            wave: CompilationWave | None = opened
            for name, _, holders in sources:
                _, wave, _ = native(
                    inventory=inventory,
                    name=name,
                    family="exit_full",
                    columns=states,
                    holders=holders,
                    wave=wave,
                )
            close_lowered_wave(wave=wave)
    for name, queries, holders in sources:
        regime = actors[name]
        output, _, inventory = native(
            inventory=inventory,
            name=name,
            family="exit_full",
            columns=states,
            holders=holders,
        )
        answer, frame = cast("_Answer", output[0]), cast("_Frame", output[1])
        originals[name] = (answer, frame)
        inventory = check(
            inventory=inventory,
            answer=answer,
            frame=frame,
            holders=holders,
            landings=bool(queries.landing_checks),
        )
        projected = tree_mapping(output[2])
        paid = tree_mapping(output[3])
        root = queries.definitions[queries.root]
        if root.state_updates:
            address = f"{name}:{queries.root}"
            projections[address] = projected[queries.root]
            state_updates.append((name, address))
        for identifier, member, query in root.composition_routes:
            target = queries.definitions[query].read
            address = f"{name}:{query}"
            projections[address], adjustments[address] = (
                projected[query],
                paid[query],
            )
            destination = regimes[target.target]
            routes.append(
                (
                    name,
                    target.target,
                    identifier,
                    None if member == "self" else regime.member_names_to_ids[member],
                    role_code(
                        name=target.role or None,
                        role_ids=destination.member_names_to_ids,
                    ),
                    address,
                )
            )
    decisions = frozendict({name: answer[1] for name, (answer, _) in originals.items()})
    routed, inventory = inventory.operation(
        function=route_original_agents,
        arguments=frozendict(
            {
                "original_regime_ids": regime_ids,
                "original_roles": roles,
                "original_states": states,
                "decisions": decisions,
                "projections": frozendict(projections),
                "adjustments": frozendict(adjustments),
                "regime_ids": codes,
            }
        ),
        static_arguments=frozendict(
            {"state_updates": tuple(state_updates), "routes": tuple(routes)}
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
    final_ids, final_roles, final_states, moved, paid = cast("_RouteOutput", routed)
    source_order = tuple(name for name, _, _ in sources)
    bases, inventory = inventory.operation(
        function=_original_bases,
        static_arguments=frozendict({"source_order": source_order}),
        arguments=frozendict(
            {
                "regime_ids": regime_ids,
                "bases": frozendict(
                    {name: frame[2] for name, (_, frame) in originals.items()}
                ),
                "regime_names_to_ids": codes,
            }
        ),
        agent_arg_names=("regime_ids", "bases"),
        agent_outputs=True,
    )
    produced, inventory = inventory.operation(
        function=_original_produced,
        arguments=frozendict(
            {
                "regime_ids": regime_ids,
                "availability": frozendict(
                    {name: frame[7] for name, (_, frame) in originals.items()}
                ),
                "regime_names_to_ids": codes,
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
    moving_holders = {}
    for name in actor_order:
        moving, inventory = inventory.operation(
            function=_moving_actor_rows,
            arguments=frozendict(
                {
                    "moved": moved,
                    "regime_ids": final_ids,
                    "regime_id": codes[name],
                }
            ),
            agent_arg_names=("moved", "regime_ids"),
            agent_outputs=True,
        )
        holders = cast("jax.ShapeDtypeStruct", moving)
        moving_holders[name] = holders
    with _compilation_wave(
        inventory=inventory,
        max_compilation_workers=max_compilation_workers,
        logger=logger,
    ) as opened:
        wave: CompilationWave | None = opened
        for name, holders in moving_holders.items():
            _, wave, _ = native(
                inventory=inventory,
                name=name,
                family="exit_participating",
                columns=final_states,
                holders=holders,
                bases=bases,
                produced=produced,
                wave=wave,
            )
        close_lowered_wave(wave=wave)
    prepared = {}
    updated_states = dict(final_states)
    for name in actor_order:
        regime = actors[name]
        holders = moving_holders[name]
        output, _, inventory = native(
            inventory=inventory,
            name=name,
            family="exit_participating",
            columns=final_states,
            holders=holders,
            bases=bases,
            produced=produced,
        )
        answer, frame = cast("_Answer", output[0]), cast("_Frame", output[1])
        inventory = check(
            inventory=inventory,
            answer=answer,
            frame=frame,
            holders=holders,
            landings=bool(
                regime.simulation.composition_queries[period]
                .participating[name]
                .landing_checks
            ),
        )
        selected_states = mapping_of(value=output[2], leaf=jax.ShapeDtypeStruct)
        if selected_states:
            retained, inventory = inventory.operation(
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
            updated_states[name] = mapping_of(value=retained, leaf=jax.ShapeDtypeStruct)
        source_answer, source_frame = originals.get(name, (answer, frame))
        names = regime.simulation.composition_queries[period].physical_names
        source_physical = mapping_of(value=source_frame[0], leaf=jax.ShapeDtypeStruct)
        target_physical = mapping_of(value=frame[0], leaf=jax.ShapeDtypeStruct)
        reporting_sources = {name} | {
            source for source, target, *_ in routes if target == name
        }
        final, inventory = inventory.operation(
            function=_final_decision,
            arguments=frozendict(
                {
                    "moved": moved,
                    "roles": final_roles,
                    "paid": paid,
                    "source_indices": source_answer[1],
                    "source_value": source_answer[0],
                    "source_physical": frozendict(
                        {key: source_physical[key] for key in names}
                    ),
                    "target_indices": answer[1],
                    "target_value": answer[0],
                    "target_physical": frozendict(
                        {key: target_physical[key] for key in names}
                    ),
                    "original_regime_ids": regime_ids,
                    "regime_names_to_ids": codes,
                    "original_physical": frozendict(
                        {
                            source: original[0]
                            for source, (_, original) in originals.items()
                            if source in reporting_sources
                        }
                    ),
                    "original_available": frozendict(
                        {
                            source: original[7]
                            for source, (_, original) in originals.items()
                            if source in reporting_sources
                        }
                    ),
                }
            ),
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
        prepared[name] = cast("PreparedDecisionProfile", final)
    return (
        frozendict(updated_states),
        final_ids,
        final_roles,
        frozendict(prepared),
        inventory,
    )


def _profile_window_keys(
    *,
    inventory: ChunkProfileInventory,
    bindings: tuple[tuple[str, ShockBinding], ...],
    actors: frozendict[RegimeName, Regime],
    key: jax.ShapeDtypeStruct,
    taste_key: jax.ShapeDtypeStruct | None,
    n_agents: int,
    shared: jax.sharding.Sharding,
) -> tuple[
    frozendict[str, jax.ShapeDtypeStruct],
    frozendict[RegimeName, jax.ShapeDtypeStruct],
    ChunkProfileInventory,
]:
    """Profile one key window per bound shock, then one per actor with taste shocks."""
    keys = {}
    for _, binding in bindings:
        for shock in binding.group.order:
            keys[shock], inventory = _profile_window(
                inventory=inventory,
                function=draw_window_keys,
                root=key,
                n_agents=n_agents,
                shared=shared,
            )
    tastes = {}
    for name, regime in actors.items():
        if regime.has_taste_shocks:
            tastes[name], inventory = _profile_window(
                inventory=inventory,
                function=draw_taste_shock_keys,
                root=key if taste_key is None else taste_key,
                n_agents=n_agents,
                shared=shared,
            )
    return frozendict(keys), frozendict(tastes), inventory


def _profile_window(
    *,
    inventory: ChunkProfileInventory,
    function: Callable[..., PytreeValue],
    root: jax.ShapeDtypeStruct,
    n_agents: int,
    shared: jax.sharding.Sharding,
) -> tuple[jax.ShapeDtypeStruct, ChunkProfileInventory]:
    """Profile one addressed key window over the chunk's agents."""
    drawn, inventory = inventory.operation(
        function=function,
        arguments=frozendict(
            {
                "key": root,
                "address_words": jax.ShapeDtypeStruct((8,), np.uint32, sharding=shared),
                "agent_start": jax.ShapeDtypeStruct((2,), np.uint32, sharding=shared),
                "last_real_agent": jax.ShapeDtypeStruct(
                    (2,), np.uint32, sharding=shared
                ),
                "period": jax.ShapeDtypeStruct((), np.uint32, sharding=shared),
            }
        ),
        static_arguments=frozendict({"agent_count": n_agents}),
        agent_outputs=True,
    )
    return cast("jax.ShapeDtypeStruct", drawn), inventory


def _compilation_wave(
    *,
    inventory: ChunkProfileInventory,
    max_compilation_workers: int | None,
    logger: logging.Logger,
) -> CompilationWave:
    """Use the forward compiler's worker and publication contract for one frontier."""
    return CompilationWave.open(
        n_workers=_resolve_compilation_workers(
            max_compilation_workers=max_compilation_workers
        ),
        logger=logger,
        log_kernel_memory=False,
        cache=ExecutableCache(),
        compile_phase="simulation_compilation",
        admit=inventory.admission(),
    )
