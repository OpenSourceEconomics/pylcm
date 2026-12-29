"""Compile forward chunk stages and reserve their explicitly retained owners.

The profile executes no numerical stage. Real completed grids and retained solution
arrays supply only descriptors. Logical future slots are conservative reservations,
separate from both actual entry-buffer residency and raw compiler peaks.
"""

import math
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.dtypes import canonical_float_dtype
from _lcm.egm.nested_published_policy import NestedEGMSimPolicy
from _lcm.egm.published_policy import EGMSimPolicy, NBEGMGridPolicy, NNBEGMSimPolicy
from _lcm.engine import Regime, StateActionSpace
from _lcm.execution.core_program import ValueRead
from _lcm.execution.value_transfer import (
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueTransferKind,
    classify_value_transfer,
    resolve_value_transfer,
)
from _lcm.grids import ContinuousGrid
from _lcm.processes import _ContinuousStochasticProcess
from _lcm.regime_building.collective import NO_ROLE, role_code
from _lcm.simulation import (
    population_operations,
)
from _lcm.simulation.agent_groups import grouped_rows, type_local_transfer
from _lcm.simulation.assembly import (
    _concatenate_arrays,
    _slice_array,
    _take_rows,
)
from _lcm.simulation.chunk_offload import chunk_host_device
from _lcm.simulation.chunk_operations import (
    _broadcast_collective,
    _broadcast_value,
    _empty_fallback,
    _period_age,
    _regime_mask,
    _slice_population,
    _take_population,
)
from _lcm.simulation.chunk_planning import (
    SimulationChunkProfile,
    SimulationStageProfile,
    StageBudget,
)
from _lcm.simulation.chunk_profile_inventory import (
    ChunkProfileInventory,
    abstract_tree,
    add_bytes,
    maximum_bytes,
    payload_bytes,
)
from _lcm.simulation.composition_profiles import profile_composition_period
from _lcm.simulation.current_iid_overrides import CurrentIIDOverrideSchema
from _lcm.simulation.diagnostic_operations import diagnostic_bindings
from _lcm.simulation.dissolution_route import empty_gated_entries, record_open_entries
from _lcm.simulation.entry_allocations import _pad_initial_leaf
from _lcm.simulation.forward_program_profiles import (
    ForwardProgramProfile,
    _profile_program,
    gate_age_descriptor,
    lower_forward_units,
    profile_forward_unit,
)
from _lcm.simulation.gated_routing import (
    commit_gated_route_delta,
    gated_route_candidates,
)
from _lcm.simulation.host_operations import StaticArgument
from _lcm.simulation.initial_conditions import (
    MISSING_CAT_CODE,
    _cast_carrier,
    _fill_carrier,
)
from _lcm.simulation.membership import (
    _activate_agent_membership,
    _empty_agent_membership,
)
from _lcm.simulation.operand_placement import agent_operand_sharding
from _lcm.simulation.output_types import (
    mapping_of,
    nested_mapping_of,
    tree_tuple,
    tuple_of,
)
from _lcm.simulation.program_arguments import gate_route_arguments
from _lcm.simulation.program_types import split_refined_actions
from _lcm.simulation.programs import forward_regimes_by_period
from _lcm.simulation.random import (
    _create_simulation_key,
    _generate_rowed_simulation_keys,
    _generate_windowed_simulation_keys,
)
from _lcm.simulation.random_address import RandomAddress, draw_window_keys
from _lcm.simulation.replay_inputs import replay_payload_reads
from _lcm.simulation.runtime import SimulationRuntime
from _lcm.simulation.taste_stream import (
    draw_taste_shock_keys,
)
from _lcm.simulation.transitions import (
    _advance_states_for_agents,
    _clip_next_states,
    _count_drawn_off_grid_codes,
    _count_realized_grid_state,
    _draw_random_regime_ids_from_scalars,
    _strip_next_prefix,
    _update_regime_ids,
    drawn_code_checks,
    transition_lottery_names,
    transition_random_addresses,
)
from _lcm.simulation.value_placement import simulation_value_sharding
from _lcm.solution.backward_induction import (
    CompilationWave,
    ExecutableCache,
    _resolve_compilation_workers,
    close_lowered_wave,
)
from _lcm.solution.host_values import DeclaredValues, StoredPolicies
from _lcm.time import TimeAxis, step_count
from _lcm.transition_checks import (
    landing_state_axes,
    regime_probability_flags,
    regime_probability_inactive_indices,
)
from _lcm.typing import (
    FlatParams,
    InitialConditions,
    RegimeName,
    RegimeNamesToIds,
    ShapeDtypePytree,
)
from _lcm.utils.containers import (
    by_position,
    key_by_names,
    unique_in_order,
    values_by_position,
    values_in_order,
)
from _lcm.utils.logging import LogLevel, get_logger
from lcm.exceptions import ExecutionPlanningError
from lcm.grids import DiscreteGrid
from lcm.solver_api import SIMULATION_POLICY
lazy from _lcm.simulation.simulate import (
    _active_agents,
    _current_iid_invalid,
    _first_empty_action_row,
    _first_empty_fallback_row,
    _first_row_without_candidate,
)

type _ReplayedDecision = tuple[
    frozendict[str, jax.ShapeDtypeStruct], jax.ShapeDtypeStruct, jax.ShapeDtypeStruct
]

# Output descriptors of a gate route: the per-regime state delta, the routed regime
# ids and the routed member roles.
type _GateRouteOutput = tuple[
    frozendict[str, frozendict[str, ShapeDtypePytree]],
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
]


# Keep setup, per-unit publication and period cleanup in their lifetime order.
def profile_simulation_chunk(  # noqa: C901, PLR0912, PLR0915
    *,
    runtime: SimulationRuntime,
    regimes: frozendict[str, Regime],
    flat_params: FlatParams,
    base_spaces: frozendict[str, StateActionSpace],
    values: DeclaredValues,
    ages: TimeAxis,
    initial_conditions: InitialConditions,
    regime_names_to_ids: RegimeNamesToIds,
    n_agents: int,
    population: int,
    original_population: int,
    widths: frozendict[str, int],
    independent_taste: bool,
    prng_impl: str | None = None,
    taste_prng_impl: str = "threefry2x32",
    log_level: LogLevel,
    runtime_checks: bool = True,
    policies: StoredPolicies | None = None,
    max_compilation_workers: int | None = None,
    group_sizes: tuple[int, ...] | None = None,
    current_iid_override_schema: CurrentIIDOverrideSchema = frozendict(),
    stage_budget: StageBudget | None = None,
) -> SimulationChunkProfile:
    """Prepare actual compiled stages for one proposed outer population extent.

    The current route covers declared grid and finite-policy decisions without
    host gated or other replay adapters. Diagnostics, retained storage and outer
    assembly profiles feed the selector before any candidate chunk is allocated.

    Ordinary forward units are first lowered from the entry carrier on the calling
    thread into a compilation wave. Composition action units use two ready frontiers per
    period: original and incoming decisions, then revealed decisions after routing. Each
    wave compiles on the worker pool; the ordered walk adopts actual compiled layouts
    and memory reports from the shared exact-key cache.

    Lowering is serial whatever `max_compilation_workers` is: every program is
    traced and lowered on the calling thread, and only XLA compilation runs on the
    workers. More workers therefore do not shorten a plan whose time goes into
    lowering.

    With a `stage_budget`, profiling stops at the first program that alone exceeds
    it: compiles not yet started are cancelled and nothing more is lowered. A
    complete profile is only returned when every program was compiled.

    With `group_sizes`, the agents of each code of the grouping state form
    chunks of their own: the population is not padded to a chunk multiple, each
    chunk gathers its original rows and their keys, reads every value carrying
    the state through one code's block, and the outputs are gathered back into
    original order.

    Raises:
        StageOverBudgetError: A program alone exceeds `stage_budget`.

    """
    if population < original_population or original_population <= 0 or n_agents <= 0:
        raise ExecutionPlanningError("Chunk profiles need a valid positive population.")
    padded = (
        -(-population // n_agents) * n_agents if group_sizes is None else population
    )
    inventory = ChunkProfileInventory(runtime=runtime, stage_budget=stage_budget)
    devices = runtime.agent_devices
    agent = agent_operand_sharding(devices=devices)
    shared = simulation_value_sharding(stored_sharding=agent, devices=devices)
    scalar_int = jax.ShapeDtypeStruct((), np.dtype(np.int32), sharding=shared)
    agent_int = jax.ShapeDtypeStruct((n_agents,), np.dtype(np.int32), sharding=agent)
    full_int = jax.ShapeDtypeStruct((padded,), np.dtype(np.int32), sharding=agent)
    rows = (
        None
        if group_sizes is None
        else jax.ShapeDtypeStruct((n_agents,), np.dtype(np.int32), sharding=shared)
    )
    initial = frozendict(
        {
            name: jax.ShapeDtypeStruct(
                (n_agents, *array.shape[1:]), array.dtype, sharding=agent
            )
            for name, array in initial_conditions.items()
            if name not in {"regime_id", "own_member"}
        }
    )
    # These full-population products outlive every chunk. Setup's compiler peak
    # still includes its temporary age-validity summaries.
    roles, inventory = _profile_population_roles(
        inventory=inventory,
        regimes=regimes,
        initial_conditions=initial_conditions,
        full_int=full_int,
        scalar_int=scalar_int,
    )
    starting, inventory = inventory.operation(
        function=population_operations.starting_periods,
        arguments=frozendict(
            {
                "initial_ages": jax.ShapeDtypeStruct(
                    (padded,), initial_conditions["age"].dtype, sharding=shared
                ),
                "age_values": ages.values,
            }
        ),
        agent_arg_names=("initial_ages",),
    )
    entry_periods, _, _ = tuple_of(value=starting, leaf=jax.ShapeDtypeStruct, length=3)
    permanent = payload_bytes(tree=(roles, entry_periods))
    setup = permanent
    key, inventory = _profile_entry_key(
        inventory=inventory,
        shared=shared,
        impl=prng_impl or jax.config.jax_default_prng_impl,
    )
    taste_key = None
    if independent_taste:
        taste_key, inventory = _profile_entry_key(
            inventory=inventory, shared=shared, impl=taste_prng_impl
        )
    carrier, inventory = _profile_initial_carrier(
        inventory=inventory, initial=initial, regimes=regimes
    )
    forward_regimes = forward_regimes_by_period(
        regimes=regimes, n_steps=step_count(ages)
    )
    logger = get_logger(log_level=log_level, runtime_checks=runtime_checks)
    with CompilationWave.open(
        n_workers=_resolve_compilation_workers(
            max_compilation_workers=max_compilation_workers
        ),
        logger=logger,
        log_kernel_memory=False,
        cache=ExecutableCache(),
        compile_phase="simulation_compilation",
        admit=inventory.admission(),
    ) as opened:
        close_lowered_wave(
            wave=lower_forward_units(
                wave=opened,
                units=forward_regimes,
                runtime=runtime,
                regimes=regimes,
                flat_params=flat_params,
                base_spaces=base_spaces,
                values=values,
                ages=ages,
                n_agents=n_agents,
                widths=widths,
                carrier=carrier,
                ordinary_key=key,
                taste_key=taste_key,
                policies=policies,
                current_iid_override_schema=current_iid_override_schema,
            )
        )
    membership, inventory = inventory.operation(
        function=_empty_agent_membership,
        arguments=frozendict(
            {
                "initial_regime_ids": agent_int,
                "initial_own_member": agent_int,
            }
        ),
        agent_arg_names=("initial_regime_ids", "initial_own_member"),
        agent_outputs=True,
    )
    regime_ids, own_roles = tuple_of(
        value=membership, leaf=jax.ShapeDtypeStruct, length=2
    )
    permanent = add_bytes(
        target=permanent,
        source=payload_bytes(tree=(initial, agent_int, agent_int, agent_int)),
    )
    inventory = inventory.close_unit()
    published: frozendict[jax.Device, int] = frozendict()
    records: list[ShapeDtypePytree] = []
    maximum_period: frozendict[jax.Device, int] = frozendict()
    for step in range(step_count(ages)):
        period_values: list[jax.ShapeDtypeStruct] = []
        period_masks: list[jax.ShapeDtypeStruct] = []
        _, inventory = inventory.operation(
            function=_period_age,
            arguments=frozendict({"values": ages.values, "period": scalar_int}),
        )
        membership, inventory = inventory.operation(
            function=_activate_agent_membership,
            arguments=frozendict(
                {
                    "period": scalar_int,
                    "starting_periods": agent_int,
                    "initial_regime_ids": agent_int,
                    "initial_own_member": agent_int,
                    "regime_ids": regime_ids,
                    "own_member": own_roles,
                }
            ),
            agent_arg_names=(
                "starting_periods",
                "initial_regime_ids",
                "initial_own_member",
                "regime_ids",
                "own_member",
            ),
            agent_outputs=True,
        )
        regime_ids, own_roles = tuple_of(
            value=membership, leaf=jax.ShapeDtypeStruct, length=2
        )
        entries, inventory = inventory.operation(
            function=empty_gated_entries,
            arguments=frozendict({"regime_ids": regime_ids}),
            agent_arg_names=("regime_ids",),
            agent_outputs=True,
        )
        carrier, regime_ids, own_roles, prepared_composition_actions, inventory = (
            profile_composition_period(
                inventory=inventory,
                regimes=regimes,
                period=step,
                states=carrier,
                regime_ids=regime_ids,
                roles=own_roles,
                regime_names_to_ids=regime_names_to_ids,
                flat_params=flat_params,
                values=values,
                ages=ages,
                key=key,
                taste_key=taste_key,
                n_agents=n_agents,
                widths=widths,
                current_iid_override_schema=current_iid_override_schema,
                max_compilation_workers=max_compilation_workers,
                logger=logger,
            )
        )
        pending = payload_bytes(
            tree=(
                carrier,
                regime_ids,
                own_roles,
                entries,
                key,
                taste_key,
                prepared_composition_actions,
            )
        )
        inventory = inventory.close_unit()
        new_ids = regime_ids
        for name, regime in forward_regimes[step]:
            cores, _ = profile_forward_unit(
                runtime=runtime,
                regimes=regimes,
                regime=regime,
                name=name,
                period=step,
                flat_params=flat_params,
                base=base_spaces[name],
                base_spaces=base_spaces,
                values=values,
                ages=ages,
                n_agents=n_agents,
                widths=widths,
                columns=carrier[name],
                ordinary_key=key,
                taste_key=taste_key,
                policy=(policies or {}).get(step, {}).get(name),
                current_iid_override_schema=current_iid_override_schema,
                prepared_decision=prepared_composition_actions.get(name),
            )
            mask, inventory = inventory.operation(
                function=_regime_mask,
                arguments=frozendict(
                    {"regime_ids": regime_ids, "regime_id": scalar_int}
                ),
                agent_arg_names=("regime_ids",),
                agent_outputs=True,
            )
            if "gate_fold" in cores:
                _, inventory = _record_core(
                    inventory=inventory, profile=cores["gate_fold"], family="gate_fold"
                )
            if name not in prepared_composition_actions and regime.has_taste_shocks:
                inventory = _profile_taste(
                    inventory=inventory,
                    key=key,
                    taste_key=taste_key,
                    width=n_agents,
                    scalar_int=scalar_int,
                )
            if (
                name not in prepared_composition_actions
                and regime.simulation.current_iid_draw_plan is not None
            ):
                for _ in regime.simulation.current_iid_draw_plan.physical_names:
                    _, inventory = inventory.operation(
                        function=draw_window_keys,
                        arguments=frozendict(
                            {
                                "key": key,
                                "address_words": jax.ShapeDtypeStruct(
                                    (8,), np.uint32, sharding=shared
                                ),
                                "agent_start": jax.ShapeDtypeStruct(
                                    (2,), np.uint32, sharding=shared
                                ),
                                "last_real_agent": jax.ShapeDtypeStruct(
                                    (2,), np.uint32, sharding=shared
                                ),
                                "period": jax.ShapeDtypeStruct(
                                    (), np.uint32, sharding=shared
                                ),
                            }
                        ),
                        static_arguments=frozendict({"agent_count": n_agents}),
                        agent_outputs=True,
                    )
            physical = frozendict()
            if name in prepared_composition_actions:
                indices, value, _, physical = prepared_composition_actions[name]
                _, inventory = inventory.operation(
                    function=_first_empty_action_row,
                    arguments=frozendict({"indices": indices, "in_regime": mask}),
                    agent_arg_names=("indices", "in_regime"),
                )
                decoder = cores["action_decode"]
                actions, inventory = inventory.compiled(
                    name="_lookup_values_from_indices",
                    executable=decoder.executable,
                    memory=decoder.memory,
                    arguments=decoder.arguments,
                )
                fallback, inventory = inventory.operation(
                    function=_empty_fallback,
                    arguments=frozendict({"mask": mask}),
                    agent_arg_names=("mask",),
                    agent_outputs=True,
                )
            elif regime.simulation.replay_route.consumer_route == "nnbegm_finite":
                _, inventory = _record_core(
                    inventory=inventory,
                    profile=cores["policy_prepare"],
                    family="policy_prepare",
                )
                ranked, inventory = _record_core(
                    inventory=inventory,
                    profile=cores["decision"],
                    family="policy_rank",
                )
                rank_outputs = tree_tuple(ranked)
                actions, value, fallback = cast("_ReplayedDecision", rank_outputs[:3])
                _, inventory = inventory.operation(
                    function=_first_row_without_candidate,
                    arguments=frozendict({"value": value, "in_regime": mask}),
                    agent_arg_names=("value", "in_regime"),
                )
            else:
                if "policy_first" in cores:
                    _, inventory = inventory.operation(
                        function=_active_agents,
                        arguments=frozendict({"in_regime": mask, "genuine": mask}),
                        agent_arg_names=("in_regime", "genuine"),
                        agent_outputs=True,
                    )
                    _, inventory = _record_core(
                        inventory=inventory,
                        profile=cores["policy_first"],
                        family="policy_first",
                    )
                decision = cores["decision"]
                # Current IID replay also publishes its physical draws.
                decided, inventory = _record_core(
                    inventory=inventory, profile=decision, family="decision"
                )
                decision_outputs, refined = split_refined_actions(
                    outputs=tree_tuple(decided),
                    program=regime.simulation.programs.forward_decision[step],
                )
                refined = mapping_of(value=refined, leaf=jax.ShapeDtypeStruct)
                indices, value = tuple_of(
                    value=decision_outputs[:2], leaf=jax.ShapeDtypeStruct, length=2
                )
                if regime.simulation.current_iid_draw_plan is not None:
                    physical = decision_outputs[2]
                    _, inventory = inventory.operation(
                        function=_current_iid_invalid,
                        arguments=frozendict(
                            {"invalid": decision_outputs[3], "in_regime": mask}
                        ),
                        agent_arg_names=("invalid", "in_regime"),
                    )
                if not base_spaces[name].states and indices.ndim == 0:
                    broadcast, inventory = inventory.operation(
                        function=_broadcast_collective,
                        arguments=frozendict({"indices": indices, "value": value}),
                        static_arguments=frozendict({"n_agents": n_agents}),
                        agent_outputs=True,
                    )
                    indices, value = tuple_of(
                        value=broadcast, leaf=jax.ShapeDtypeStruct, length=2
                    )
                    for action_name, action in refined.items():
                        row_actions, inventory = inventory.operation(
                            function=_broadcast_value,
                            arguments=frozendict({"value": action}),
                            static_arguments=frozendict({"n_agents": n_agents}),
                            agent_outputs=True,
                        )
                        refined |= {
                            action_name: cast("jax.ShapeDtypeStruct", row_actions)
                        }
                _, inventory = inventory.operation(
                    function=_first_empty_action_row,
                    arguments=frozendict({"indices": indices, "in_regime": mask}),
                    agent_arg_names=("indices", "in_regime"),
                )
                decoder = decision.action_decoder
                if decoder is None:
                    raise ExecutionPlanningError(
                        "A decision chunk profile omitted its action decoder."
                    )
                actions, inventory = inventory.compiled(
                    name="_lookup_values_from_indices",
                    executable=decoder.executable,
                    memory=decoder.memory,
                    arguments=decoder.arguments,
                )
                if refined:
                    actions = (
                        key_by_names(
                            names=base_spaces[name].action_names,
                            values=tree_tuple(actions),
                        )
                        | refined
                    )
                if not value.shape:
                    broadcast_value, inventory = inventory.operation(
                        function=_broadcast_value,
                        arguments=frozendict({"value": value}),
                        static_arguments=frozendict({"n_agents": n_agents}),
                        agent_outputs=True,
                    )
                    value = cast("jax.ShapeDtypeStruct", broadcast_value)
                if "nested_replay" in cores:
                    replayed, inventory = _record_core(
                        inventory=inventory,
                        profile=cores["nested_replay"],
                        family="nested_replay",
                    )
                    actions, value, fallback = cast(
                        "_ReplayedDecision", tree_tuple(replayed)[:3]
                    )
                    _, inventory = inventory.operation(
                        function=_first_empty_fallback_row,
                        arguments=frozendict(
                            {
                                "indices": indices,
                                "fallback": fallback,
                                "in_regime": mask,
                            }
                        ),
                        agent_arg_names=("indices", "fallback", "in_regime"),
                    )
                else:
                    fallback, inventory = inventory.operation(
                        function=_empty_fallback,
                        arguments=frozendict({"mask": mask}),
                        agent_arg_names=("mask",),
                        agent_outputs=True,
                    )
            record = (
                value,
                actions,
                carrier[name],
                mask,
                own_roles,
                fallback,
                physical,
            )
            records.append(record)
            period_values.append(value)
            period_masks.append(cast("jax.ShapeDtypeStruct", mask))
            published = add_bytes(target=published, source=payload_bytes(tree=record))
            if not regime.terminal:
                carrier, key, new_ids, own_roles, inventory = _profile_next_agents(
                    inventory=inventory,
                    regime=regime,
                    name=name,
                    period=step,
                    cores=cores,
                    carrier=carrier,
                    mask=cast("jax.ShapeDtypeStruct", mask),
                    key=key,
                    new_ids=new_ids,
                    own_roles=own_roles,
                    flat_params=flat_params,
                    values=values,
                    ages=ages,
                    widths=widths,
                    scalar_int=scalar_int,
                    regime_names_to_ids=regime_names_to_ids,
                    population=padded,
                    original_population=original_population,
                    width=n_agents,
                    agent_rows=rows,
                    runtime_checks=runtime_checks,
                    regimes=regimes,
                    base_spaces=base_spaces,
                )
            # The real period owner retains every committed carry until finish.
            pending = add_bytes(
                target=pending,
                source=payload_bytes(tree=(carrier, new_ids, own_roles, key)),
            )
            inventory = inventory.close_unit()
        for binding in diagnostic_bindings(
            values=tuple(period_values),
            in_regime=tuple(period_masks),
            prev_regime_ids=regime_ids,
            new_regime_ids=new_ids,
            sorted_ids=tuple(
                sorted(int(code) for code in regime_names_to_ids.values())
            ),
            log_level=log_level,
            runtime_checks=runtime_checks,
        ):
            _, inventory = inventory.operation(
                function=binding.function,
                arguments=binding.arguments,
                agent_arg_names=binding.agent_arg_names,
                static_arguments=binding.static_arguments,
                agent_outputs=binding.agent_outputs,
            )
        inventory = inventory.close_unit()
        pending = add_bytes(
            target=pending,
            source=_period_copy_reservation(
                regimes=frozendict(forward_regimes[step]),
                values=values,
                policies=policies,
                period=step,
                devices=devices,
            ),
        )
        maximum_period = maximum_bytes(target=maximum_period, source=pending)
        regime_ids = new_ids
    permanent = add_bytes(target=permanent, source=maximum_period)
    host_stages, output_bank, padded_inputs, inventory = _profile_outer_storage(
        inventory=inventory,
        initial_conditions=initial_conditions,
        records=tuple(records),
        published=published,
        population=padded,
        original_population=original_population,
        width=n_agents,
        roles=roles,
        entry_periods=entry_periods,
        group_sizes=group_sizes,
    )
    permanent = add_bytes(target=permanent, source=padded_inputs)
    setup = add_bytes(target=setup, source=padded_inputs)
    permanent = add_bytes(target=permanent, source=inventory.maximum_unit)
    return SimulationChunkProfile(
        n_agents=n_agents,
        padded_population=(
            padded
            if group_sizes is None
            else grouped_rows(sizes=group_sizes, width=n_agents)
        ),
        stages=inventory.stages,
        fixed_reservation=permanent,
        output_reservation=output_bank,
        host_stages=host_stages,
        axis_widths=frozendict(widths),
        setup_reservation=setup,
    )


def _profile_next_agents(
    *,
    inventory: ChunkProfileInventory,
    regime: Regime,
    name: str,
    period: int,
    cores: frozendict[str, ForwardProgramProfile],
    carrier: frozendict[str, frozendict[str, jax.ShapeDtypeStruct]],
    mask: jax.ShapeDtypeStruct,
    key: jax.ShapeDtypeStruct,
    new_ids: jax.ShapeDtypeStruct,
    own_roles: jax.ShapeDtypeStruct,
    flat_params: FlatParams,
    values: DeclaredValues,
    ages: TimeAxis,
    widths: frozendict[str, int],
    scalar_int: jax.ShapeDtypeStruct,
    regime_names_to_ids: RegimeNamesToIds,
    population: int,
    original_population: int,
    width: int,
    agent_rows: jax.ShapeDtypeStruct | None = None,
    runtime_checks: bool = True,
    regimes: frozendict[str, Regime] = frozendict({}),
    base_spaces: frozendict[str, StateActionSpace] = frozendict({}),
) -> tuple[
    frozendict[str, frozendict[str, jax.ShapeDtypeStruct]],
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
    ChunkProfileInventory,
]:
    """Advance state, membership and ordinary-key metadata in actual dispatch order."""
    stochastic_names = transition_lottery_names(regime)
    _, _, inventory = _profile_keys(
        inventory=inventory,
        key=key,
        names=stochastic_names,
        population=population,
        original_population=original_population,
        width=width,
        scalar_int=scalar_int,
        rows=agent_rows,
        addresses=transition_random_addresses(
            regime=regime, regimes=regimes, names=stochastic_names
        ),
    )
    raw: ShapeDtypePytree = frozendict()
    if "transition" in cores:
        raw, inventory = _record_core(
            inventory=inventory,
            profile=cores["transition"],
            family="transition",
        )
    next_states = _strip_next_prefix(
        outputs=nested_mapping_of(value=raw, leaf=jax.ShapeDtypeStruct)
    )
    advanced, inventory = inventory.operation(
        function=_advance_states_for_agents,
        arguments=frozendict(
            {
                "states_per_regime": carrier,
                "next_states_per_regime": next_states,
                "agent_indices": mask,
            }
        ),
        agent_arg_names=(
            "states_per_regime",
            "next_states_per_regime",
            "agent_indices",
        ),
    )
    routed, inventory = _record_core(
        inventory=inventory, profile=cores["route"], family="route"
    )
    route = mapping_of(value=routed, leaf=jax.ShapeDtypeStruct)
    targets = regime.simulation.reachability.targets(step=period, source=name)
    route_names = tuple(
        sorted(route, key=lambda target: int(regime_names_to_ids[target]))
    )
    if runtime_checks:
        _, inventory = inventory.operation(
            function=regime_probability_flags,
            arguments=frozendict(
                {
                    "probabilities": values_in_order(mapping=route, names=route_names),
                    "rows": mask,
                }
            ),
            static_arguments=frozendict(
                {
                    "inactive_indices": regime_probability_inactive_indices(
                        names=route_names, active_regimes_next_period=targets
                    )
                }
            ),
        )
    names = sorted(
        (target for target in targets if target in route),
        key=lambda target: int(regime_names_to_ids[target]),
    )
    if not names:
        raise ExecutionPlanningError(
            "A simulation chunk profile has no active regime draw target."
        )
    _, draw_keys, inventory = _profile_keys(
        inventory=inventory,
        key=key,
        names=("regime_transition",),
        population=population,
        original_population=original_population,
        width=width,
        scalar_int=scalar_int,
        rows=agent_rows,
        addresses=frozendict(
            {"regime_transition": RandomAddress(kind="regime", name="regime")}
        ),
    )
    rows = tuple(route[target] for target in names)
    drawn, inventory = inventory.operation(
        function=_draw_random_regime_ids_from_scalars,
        arguments=frozendict(
            {
                "keys": draw_keys["key_regime_transition"],
                "prob_rows": rows,
                "regime_id_scalars": tuple(scalar_int for _ in names),
            }
        ),
        agent_arg_names=("keys", "prob_rows") if rows[0].shape else ("keys",),
    )
    updated_ids, inventory = inventory.operation(
        function=_update_regime_ids,
        arguments=frozendict(
            {
                "agents_in_regime": mask,
                "next_regime_ids": drawn,
                "new_agent_regime_ids": new_ids,
            }
        ),
        agent_arg_names=(
            "agents_in_regime",
            "next_regime_ids",
            "new_agent_regime_ids",
        ),
    )
    new_ids = cast("jax.ShapeDtypeStruct", updated_ids)
    if runtime_checks:
        checks = drawn_code_checks(
            next_state_names=frozendict(
                {
                    target: tuple(
                        name
                        for name in regimes[target].simulation.state_names
                        if name in states
                    )
                    for target, states in next_states.items()
                }
            ),
            regimes=regimes,
            targets=tuple(names),
        )
        if checks:
            _, inventory = inventory.operation(
                function=_count_drawn_off_grid_codes,
                arguments=frozendict(
                    {
                        "codes": tuple(
                            next_states[target][state] for target, state, _ in checks
                        ),
                        "n_codes": tuple(scalar_int for _ in checks),
                        "target_ids": tuple(scalar_int for _ in checks),
                        "agents": mask,
                        "new_regime_ids": new_ids,
                    }
                ),
                agent_arg_names=("codes", "agents", "new_regime_ids"),
            )
    carrier = nested_mapping_of(value=advanced, leaf=jax.ShapeDtypeStruct)
    if period in regime.simulation.programs.gate_route:
        shared = simulation_value_sharding(
            stored_sharding=mask.sharding,
            devices=inventory.runtime.agent_devices,
        )
        edge_values = frozendict(
            {
                target: frozendict(
                    {
                        reference: values[period + 1][reference]
                        for reference in unique_in_order(
                            (target, *edge.reference_regimes)
                        )
                    }
                )
                for target, edge in regime.gated_edges.items()
                if period + 1 in edge.folds_by_period
                and target in values.get(period + 1, {})
            }
        )
        gate_profile = _profile_program(
            runtime=inventory.runtime,
            program=regime.simulation.programs.gate_route[period],
            arguments=gate_route_arguments(
                # Values kept off the device arrive as shapes; either kind of
                # leaf gives only its metadata here.
                edge_values=abstract_tree(
                    tree=cast("ShapeDtypePytree", edge_values), sharding=shared
                ),
                next_states=gated_route_candidates(
                    regime=regime, next_states=frozendict(carrier)
                ),
                new_agent_regime_ids=new_ids,
                agents_in_regime=mask,
                flat_params=abstract_tree(tree=flat_params, sharding=shared),
                own_member=own_roles,
                new_own_member=own_roles,
                fold_age=gate_age_descriptor(ages=ages, period=period, sharding=shared),
            ),
            period=period,
            n_agents=mask.shape[0],
            widths=widths,
        )
        gate_outputs, inventory = _record_core(
            inventory=inventory,
            profile=gate_profile,
            family="gate_route",
        )
        route_delta, new_ids, own_roles = cast("_GateRouteOutput", gate_outputs)
        committed, inventory = inventory.operation(
            function=commit_gated_route_delta,
            arguments=frozendict({"delta": route_delta, "next_states": carrier}),
            agent_arg_names=("delta", "next_states"),
            agent_outputs=True,
        )
        carrier = nested_mapping_of(value=committed, leaf=jax.ShapeDtypeStruct)
        route_targets = tuple(
            sorted(route_delta, key=lambda target: int(regime_names_to_ids[target]))
        )
        _, inventory = inventory.operation(
            function=record_open_entries,
            arguments=frozendict(
                {
                    "closed_masks": tuple(
                        route_delta[target]["closed"] for target in route_targets
                    ),
                    "routed_ids": new_ids,
                    "agents_in_regime": mask,
                    "new_entered_through": new_ids,
                }
            ),
            agent_arg_names=(
                "closed_masks",
                "routed_ids",
                "agents_in_regime",
                "new_entered_through",
            ),
            static_arguments=frozendict(
                {
                    "source_id": int(regime_names_to_ids[name]),
                    "target_ids": tuple(
                        int(regime_names_to_ids[target]) for target in route_targets
                    ),
                }
            ),
            agent_outputs=True,
        )
    carrier, inventory = _profile_clip_next_states(
        inventory=inventory,
        regime=regime,
        regimes=regimes,
        base_spaces=base_spaces,
        targets=targets,
        carrier=carrier,
        mask=mask,
        new_ids=new_ids,
        scalar_int=scalar_int,
        regime_names_to_ids=regime_names_to_ids,
        ages=ages,
        step=period,
        runtime_checks=runtime_checks,
    )
    return carrier, key, new_ids, own_roles, inventory


def _profile_clip_next_states(
    *,
    inventory: ChunkProfileInventory,
    regime: Regime,
    regimes: frozendict[str, Regime],
    base_spaces: frozendict[str, StateActionSpace],
    targets: tuple[RegimeName, ...],
    carrier: frozendict[str, frozendict[str, jax.ShapeDtypeStruct]],
    mask: jax.ShapeDtypeStruct,
    new_ids: jax.ShapeDtypeStruct,
    scalar_int: jax.ShapeDtypeStruct,
    regime_names_to_ids: RegimeNamesToIds,
    ages: TimeAxis,
    step: int,
    runtime_checks: bool,
) -> tuple[
    frozendict[str, frozendict[str, jax.ShapeDtypeStruct]], ChunkProfileInventory
]:
    """Profile `clip_next_states`: realized off-grid counts, then economic clipping.

    The targets are the realized draw's and every gated fallback's, as the
    simulation passes them; a count runs where runtime checks or a raise rule
    ask for one, and the clip where any grid declares `off_grid="clip_state"`.
    """
    shared = simulation_value_sharding(
        stored_sharding=mask.sharding, devices=inventory.runtime.agent_devices
    )
    points: dict[str, dict[str, ShapeDtypePytree]] = {}
    for target in unique_in_order(
        (
            *targets,
            *(
                leg.realized_fallback.regime
                for destination in by_position(
                    items=regime.gated_edges,
                    position=lambda name: regimes[name].regime_id,
                )
                if step + 1 in regime.gated_edges[destination].folds_by_period
                for leg in regime.gated_edges[destination].legs
            ),
        )
    ):
        if target not in carrier or target not in regimes:
            continue
        target_regime = regimes[target]
        state_points = {
            **(base_spaces[target].states if target in base_spaces else {}),
            **landing_state_axes(regime=target_regime, ages=ages, step=step),
        }
        for state, values in carrier[target].items():
            grid = target_regime.simulation.grids.get(state)
            # A process value beyond its nodes is a state only its own
            # `off_grid` rule acts on; its reads already follow that rule.
            if not isinstance(grid, ContinuousGrid) or (
                isinstance(grid, _ContinuousStochasticProcess)
                and grid.off_grid not in ("raise", "clip_state")
            ):
                continue
            check = runtime_checks or grid.off_grid == "raise"
            if not check and grid.off_grid != "clip_state":
                continue
            nodes = abstract_tree(
                tree=state_points[state] if state in state_points else grid.to_jax(),
                sharding=shared,
            )
            if check:
                _, inventory = inventory.operation(
                    function=_count_realized_grid_state,
                    arguments=frozendict(
                        {
                            "values": values,
                            "points": nodes,
                            "agents": mask,
                            "new_regime_ids": new_ids,
                            "target_id": scalar_int,
                        }
                    ),
                    agent_arg_names=("values", "agents", "new_regime_ids"),
                )
            if grid.off_grid == "clip_state":
                points.setdefault(target, {})[state] = nodes
    if not points:
        return carrier, inventory
    clipped, inventory = inventory.operation(
        function=_clip_next_states,
        arguments=frozendict(
            {
                "states": carrier,
                "points": frozendict(
                    {target: frozendict(nodes) for target, nodes in points.items()}
                ),
                "agents": mask,
                "new_regime_ids": new_ids,
                "regime_ids": regime_names_to_ids,
            }
        ),
        agent_arg_names=("states", "agents", "new_regime_ids"),
        agent_outputs=True,
    )
    return nested_mapping_of(value=clipped, leaf=jax.ShapeDtypeStruct), inventory


def _profile_population_roles(
    *,
    inventory: ChunkProfileInventory,
    regimes: frozendict[str, Regime],
    initial_conditions: InitialConditions,
    full_int: jax.ShapeDtypeStruct,
    scalar_int: jax.ShapeDtypeStruct,
) -> tuple[jax.ShapeDtypeStruct, ChunkProfileInventory]:
    """Profile the existing supplied-role vocabulary and collective-role checks."""
    if "own_member" not in initial_conditions:
        default, inventory = inventory.operation(
            function=population_operations.default_roles,
            arguments=frozendict({"regime_ids": full_int}),
            agent_arg_names=("regime_ids",),
            agent_outputs=True,
        )
        return cast("jax.ShapeDtypeStruct", default), inventory
    role_ids = values_by_position(
        mapping=regimes, position=lambda item: item.regime_id
    )[0].member_names_to_ids
    canonical, inventory = inventory.operation(
        function=population_operations.canonical_roles,
        arguments=frozendict(
            {
                "declared": full_int,
                "known_role_ids": tuple(scalar_int for _ in role_ids),
            }
        ),
        agent_arg_names=("declared",),
    )
    roles, _ = tuple_of(value=canonical, leaf=jax.ShapeDtypeStruct, length=2)
    # The same regimes `_initial_own_member` checks: those with no member
    # `"self"`.
    for regime in regimes.values():
        codes = tuple(
            role_code(name=member, role_ids=role_ids) for member in regime.members
        )
        if NO_ROLE not in codes:
            _, inventory = inventory.operation(
                function=population_operations.role_mismatch,
                arguments=frozendict(
                    {
                        "roles": roles,
                        "regime_ids": full_int,
                        "regime_id": scalar_int,
                        "role_ids": tuple(scalar_int for _ in codes),
                    }
                ),
                agent_arg_names=("roles", "regime_ids"),
            )
    return roles, inventory


# CPU retention and GPU offload have distinct assembly/trim ownership branches.
def _profile_outer_storage(  # noqa: C901, PLR0912
    *,
    inventory: ChunkProfileInventory,
    initial_conditions: InitialConditions,
    records: tuple[ShapeDtypePytree, ...],
    published: frozendict[jax.Device, int],
    population: int,
    original_population: int,
    width: int,
    roles: jax.ShapeDtypeStruct,
    entry_periods: jax.ShapeDtypeStruct,
    group_sizes: tuple[int, ...] | None = None,
) -> tuple[
    tuple[SimulationStageProfile, ...],
    frozendict[jax.Device, int],
    frozendict[jax.Device, int],
    ChunkProfileInventory,
]:
    """Profile exact entry padding/windows and every final record concatenate/trim.

    Grouped by an invariant state, every chunk gathers its original rows, every
    group's chunks are concatenated, and one gather restores original order.

    CPU execution keeps all completed chunks and their assembled/trimmed outputs.
    GPU execution keeps one compute chunk while CPU assembly is separately profiled
    and explicitly outside its compute-device ceiling. Neither route assumes future
    output aliases from abstract descriptor identity.
    """
    devices = inventory.runtime.agent_devices
    scalar = jax.ShapeDtypeStruct(
        (),
        np.dtype(np.int32),
        sharding=jax.sharding.make_single_device_sharding(devices[0]),
    )
    population_columns = {}
    padded_inputs: frozendict[jax.Device, int] = frozendict()
    for name, array in initial_conditions.items():
        descriptor = array
        if array.shape[0] < population:
            descriptor, inventory = inventory.operation(
                function=_pad_initial_leaf,
                arguments=frozendict({"array": array}),
                static_arguments=frozendict({"pad": population - array.shape[0]}),
                devices=(devices[0],),
            )
            padded_inputs = add_bytes(
                target=padded_inputs, source=payload_bytes(tree=descriptor)
            )
        population_columns[name] = descriptor
    population_columns.update({"__roles__": roles, "__entry_periods__": entry_periods})
    if width < population or group_sizes is not None:
        for column in population_columns.values():
            if (
                not isinstance(column, jax.Array | jax.ShapeDtypeStruct)
                or column.sharding is None
            ):
                raise ExecutionPlanningError(
                    "Population windows need actual source layouts."
                )
            source_devices = tuple(
                device for device in devices if device in column.sharding.device_set
            )
            _, inventory = inventory.operation(
                function=_slice_population if group_sizes is None else _take_population,
                arguments=(
                    frozendict({"array": column, "start": scalar})
                    if group_sizes is None
                    else frozendict(
                        {
                            "array": column,
                            "rows": jax.ShapeDtypeStruct(
                                (width,), np.dtype(np.int32), sharding=scalar.sharding
                            ),
                        }
                    )
                ),
                static_arguments=frozendict({"width": width})
                if group_sizes is None
                else frozendict(),
                agent_arg_names=("array",) if len(source_devices) > 1 else (),
                agent_outputs=len(source_devices) > 1,
                devices=source_devices,
            )
    inventory = inventory.close_unit()
    chunks = (
        population // width
        if group_sizes is None
        else grouped_rows(sizes=group_sizes, width=width) // width
    )
    multiple = chunks > 1
    host = chunk_host_device(agent_devices=devices)
    gpu_offload = multiple and all(device.platform == "gpu" for device in devices)
    output_bank: frozendict[jax.Device, int] = frozendict()
    if multiple:
        # This destination bank survives every later chunk on CPU. The source
        # chunk and one payload scratch per copy remain charged on compute devices.
        if not gpu_offload:
            total = sum(
                leaf.dtype.itemsize * math.prod(leaf.shape)
                for record in records
                for leaf in jax.tree.leaves(record)
            )
            output_bank = frozendict({host: chunks * total})
            inventory = inventory.with_published(published=published)
        else:
            output_bank = add_bytes(target=output_bank, source=published)
        inventory = inventory.with_published(published=published)
    else:
        output_bank = add_bytes(target=output_bank, source=published)
    # GPU offload assembles on the host: its stages form a separate inventory.
    final_inventory = (
        ChunkProfileInventory(runtime=inventory.runtime) if gpu_offload else inventory
    )
    for record in records:
        for record_leaf in jax.tree.leaves(record):
            leaf = record_leaf
            if multiple:
                local = cast(
                    "jax.ShapeDtypeStruct",
                    abstract_tree(
                        tree=leaf,
                        sharding=jax.sharding.make_single_device_sharding(host),
                    ),
                )
                leaf, final_inventory = final_inventory.operation(
                    function=_concatenate_arrays,
                    arguments=frozendict(
                        {"arrays": tuple(local for _ in range(chunks))}
                    ),
                    agent_arg_names=("arrays",),
                    devices=(host,),
                )
            if group_sizes is not None:
                executing = (host,) if multiple else devices
                _, final_inventory = final_inventory.operation(
                    function=_take_rows,
                    arguments=frozendict(
                        {
                            "array": leaf,
                            "rows": jax.ShapeDtypeStruct(
                                (original_population,),
                                np.dtype(np.int32),
                                sharding=jax.sharding.make_single_device_sharding(
                                    executing[0]
                                ),
                            ),
                        }
                    ),
                    agent_arg_names=("array",),
                    devices=executing,
                )
            elif original_population < population:
                executing = (host,) if multiple else devices
                _, final_inventory = final_inventory.operation(
                    function=_slice_array,
                    arguments=frozendict({"array": leaf}),
                    agent_arg_names=("array",),
                    static_arguments=frozendict(
                        {"start": 0, "stop": original_population}
                    ),
                    devices=executing,
                )
    final_inventory = final_inventory.close_unit()
    if gpu_offload:
        return final_inventory.stages, output_bank, padded_inputs, inventory
    return (), output_bank, padded_inputs, final_inventory


def _record_core(
    *, inventory: ChunkProfileInventory, profile: ForwardProgramProfile, family: str
) -> tuple[ShapeDtypePytree, ChunkProfileInventory]:
    """Use the actual resolved core's compiler output metadata."""
    return inventory.compiled(
        name=f"core:{family}",
        executable=profile.executable,
        memory=profile.memory,
        arguments=profile.arguments,
    )


def _profile_initial_carrier(
    *,
    inventory: ChunkProfileInventory,
    initial: frozendict[str, jax.ShapeDtypeStruct],
    regimes: frozendict[str, Regime],
) -> tuple[
    frozendict[str, frozendict[str, jax.ShapeDtypeStruct]], ChunkProfileInventory
]:
    """Profile the same cast/fill branches as the canonical carrier writer."""
    template = initial["age"]
    result = {}
    for name, regime in regimes.items():
        columns = {}
        for state in regime.simulation.state_names:
            discrete = isinstance(regime.simulation.grids[state], DiscreteGrid)
            dtype = np.dtype(jnp.int32 if discrete else canonical_float_dtype())
            if state not in initial:
                column, inventory = inventory.operation(
                    function=_fill_carrier,
                    arguments=frozendict({"template": template}),
                    agent_arg_names=("template",),
                    static_arguments=frozendict(
                        {
                            "dtype": dtype.str,
                            "fill_value": MISSING_CAT_CODE
                            if discrete
                            else float("nan"),
                        }
                    ),
                    agent_outputs=True,
                )
            else:
                column, inventory = inventory.operation(
                    function=_cast_carrier,
                    arguments=frozendict({"value": initial[state]}),
                    agent_arg_names=("value",),
                    static_arguments=frozendict({"dtype": dtype.str}),
                    agent_outputs=True,
                )
            columns[state] = cast("jax.ShapeDtypeStruct", column)
        result[name] = frozendict(columns)
    return frozendict(result), inventory


def _profile_keys(
    *,
    inventory: ChunkProfileInventory,
    key: jax.ShapeDtypeStruct,
    names: tuple[str, ...],
    population: int,
    original_population: int,
    width: int,
    scalar_int: jax.ShapeDtypeStruct,
    rows: jax.ShapeDtypeStruct | None = None,
    addresses: frozendict[str, RandomAddress] = frozendict({}),
) -> tuple[
    jax.ShapeDtypeStruct, frozendict[str, jax.ShapeDtypeStruct], ChunkProfileInventory
]:
    """Profile the addressed innovations at a contiguous or grouped row window."""
    static_arguments: dict[str, StaticArgument] = {
        "names": names,
        "n_initial_states": population,
        "original_n_agents": original_population,
        "partitionable": jax.config.jax_threefry_partitionable,
        "addresses": tuple(
            addresses.get(name, RandomAddress(kind="state", name=name)).words()
            for name in names
        ),
    }
    period = jax.ShapeDtypeStruct((), np.uint32, sharding=scalar_int.sharding)
    if rows is None:
        function = _generate_windowed_simulation_keys
        arguments = frozendict(
            {
                "key": key,
                "start": jax.ShapeDtypeStruct(
                    (2,), np.uint32, sharding=scalar_int.sharding
                ),
                "period": period,
            }
        )
        static_arguments["width"] = width
    else:
        function = _generate_rowed_simulation_keys
        static_arguments.pop("n_initial_states")
        static_arguments.pop("original_n_agents")
        arguments = frozendict(
            {
                "key": key,
                "rows": jax.ShapeDtypeStruct(
                    (width, 2), np.uint32, sharding=rows.sharding
                ),
                "period": period,
            }
        )
    drawn_keys, inventory = inventory.operation(
        function=function,
        arguments=arguments,
        static_arguments=frozendict(static_arguments),
        agent_arg_names=() if rows is None else ("rows",),
        agent_outputs=True,
    )
    return key, mapping_of(value=drawn_keys, leaf=jax.ShapeDtypeStruct), inventory


def _profile_taste(
    *,
    inventory: ChunkProfileInventory,
    key: jax.ShapeDtypeStruct,
    taste_key: jax.ShapeDtypeStruct | None,
    width: int,
    scalar_int: jax.ShapeDtypeStruct,
) -> ChunkProfileInventory:
    """Include the exact ordinary or independent taste-key body and carry."""
    shared = scalar_int.sharding
    _, inventory = inventory.operation(
        function=draw_taste_shock_keys,
        arguments=frozendict(
            {
                "key": key if taste_key is None else taste_key,
                "address_words": jax.ShapeDtypeStruct(
                    (8,), np.dtype(np.uint32), sharding=shared
                ),
                "agent_start": jax.ShapeDtypeStruct(
                    (2,), np.dtype(np.uint32), sharding=shared
                ),
                "last_real_agent": jax.ShapeDtypeStruct(
                    (2,), np.dtype(np.uint32), sharding=shared
                ),
                "period": jax.ShapeDtypeStruct((), np.uint32, sharding=shared),
            }
        ),
        static_arguments=frozendict({"agent_count": width}),
        agent_outputs=True,
    )
    return inventory


def _period_copy_reservation(
    *,
    regimes: frozendict[str, Regime],
    values: DeclaredValues,
    period: int,
    devices: tuple[jax.Device, ...],
    policies: StoredPolicies | None = None,
) -> frozendict[jax.Device, int]:
    """Reserve declared nonaligned copies once per period/address/ordered layout."""
    policy_sources = _policy_read_sources(policies=policies, period=period)
    regime_order = tuple(
        by_position(items=regimes, position=lambda name: regimes[name].regime_id)
    )
    reads = tuple(
        read
        for name in regime_order
        for regime in (regimes[name],)
        for family in (
            regime.simulation.programs.policy_prepare,
            regime.simulation.programs.forward_decision,
            regime.simulation.programs.gate_fold,
            regime.simulation.programs.gate_route,
            regime.simulation.programs.exit_full,
            regime.simulation.programs.exit_participating,
        )
        if period in family
        for read in family[period].requirements.value_reads
        if read.target.kind is not ValueArtifactKind.GATED_CONTINUATION
    )
    # A grouped chunk reads one code's block of each value carrying the state;
    # every code's block has the same size.
    grouping = (
        regimes[regime_order[0]].simulation.programs.grouping if regime_order else None
    )
    seen = set()
    result: frozendict[jax.Device, int] = frozendict()
    host = _host_outside_device_ceiling(devices=devices)
    for read in reads:
        source = _retained_read_source(
            read=read,
            values=values,
            policy_sources=policy_sources,
        )
        required = simulation_value_sharding(
            stored_sharding=source.sharding, devices=devices
        )
        identity = (read.target, required)
        if identity in seen:
            continue
        seen.add(identity)
        if grouping is not None:
            transfer = type_local_transfer(
                route=grouping,
                code=grouping.codes[0],
                read=read,
                stored=source,
                required_sharding=required,
            )
            if transfer.delivers_stored_buffer:
                continue
        else:
            kind = classify_value_transfer(
                stored_sharding=source.sharding, required_sharding=required
            )
            if kind is ValueTransferKind.ALIGNED_LOCAL:
                continue
            transfer = resolve_value_transfer(
                target=read.target,
                source=read.source,
                kind=kind,
                stored_template=source,
                source_sharding=required,
            )
        result = add_bytes(
            target=result,
            source=frozendict.fromkeys(
                required.device_set, transfer.cost.per_device_bytes
            ),
        )
        result = add_bytes(
            target=result,
            source=frozendict.fromkeys(
                (required.device_set | source.sharding.device_set) - {host},
                transfer.cost.temporary_bytes,
            ),
        )
    return result


def _host_outside_device_ceiling(
    *, devices: tuple[jax.Device, ...]
) -> jax.Device | None:
    """Return the host CPU whose RAM stays outside these chunk devices' ceiling.

    GPU execution keeps host RAM out of the device budget, as completed-chunk
    offload does, so a source the solve retained on the host (a finite policy)
    stages its copy scratch outside it. A CPU chunk budgets its own host: `None`.
    """
    if all(device.platform == "gpu" for device in devices):
        return chunk_host_device(agent_devices=devices)
    return None


def _policy_read_sources(
    *, policies: StoredPolicies | None, period: int
) -> frozendict[ValueArtifactAddress, jax.Array | jax.ShapeDtypeStruct]:
    """Index canonical retained policy leaves by the actual period-owner addresses.

    A policy kept off the device arrives as its planning stand-in, with a shape
    for each leaf on the placement a read copies it to.
    """
    sources = {}
    for name, policy in (policies or frozendict()).get(period, frozendict()).items():
        if not isinstance(
            policy,
            NNBEGMSimPolicy | NestedEGMSimPolicy | EGMSimPolicy | NBEGMGridPolicy,
        ):
            raise ExecutionPlanningError(
                "Chunk policy copies require a built-in simulation policy."
            )
        leaves = jax.tree.leaves(policy)
        if not all(
            isinstance(leaf, jax.Array | jax.ShapeDtypeStruct) for leaf in leaves
        ):
            raise ExecutionPlanningError(
                "Chunk policy copies require canonical JAX leaves."
            )
        reads = replay_payload_reads(
            payload=policy,
            key=SIMULATION_POLICY,
            period=period,
            regime=name,
            core="simulation_policy_replay",
        )
        sources.update(
            (read.target, leaf) for read, leaf in zip(reads, leaves, strict=True)
        )
    return frozendict(sources)


def _retained_read_source(
    *,
    read: ValueRead,
    values: DeclaredValues,
    policy_sources: frozendict[ValueArtifactAddress, jax.Array | jax.ShapeDtypeStruct],
) -> jax.Array | jax.ShapeDtypeStruct:
    """Resolve only the declared value and finite-policy storage classes.

    A value kept off the device arrives as its shape on the device placement.
    """
    if read.target.kind is ValueArtifactKind.REGIME_VALUE:
        return values[read.target.period][read.target.regime]
    if (
        read.target.kind
        in (ValueArtifactKind.REPLAY_ARTIFACT_LEAF, ValueArtifactKind.CONTINUATION_LEAF)
        and read.target in policy_sources
    ):
        return policy_sources[read.target]
    raise ExecutionPlanningError(
        "Chunk copies require an explicit retained artifact schema for "
        f"{read.target!r}."
    )


def _profile_entry_key(
    *,
    inventory: ChunkProfileInventory,
    shared: jax.sharding.Sharding,
    impl: str,
) -> tuple[jax.ShapeDtypeStruct, ChunkProfileInventory]:
    """Describe the actual placed host seed and the selected key implementation."""
    entry_key, inventory = inventory.operation(
        function=_create_simulation_key,
        arguments=frozendict(
            {
                "seed": jax.ShapeDtypeStruct(
                    (),
                    jax.dtypes.canonicalize_dtype(np.dtype(np.int64)),
                    sharding=shared,
                )
            }
        ),
        static_arguments=frozendict(
            {
                "impl": impl,
                "seed_offset": jax.config.jax_random_seed_offset,
            }
        ),
    )
    return cast("jax.ShapeDtypeStruct", entry_key), inventory
