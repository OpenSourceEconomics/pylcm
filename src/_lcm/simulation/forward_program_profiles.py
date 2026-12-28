"""Lower the actual forward families from retained metadata, without populations."""

import logging
from dataclasses import dataclass, replace
from functools import partial
from typing import TypeIs, cast

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.dtypes import canonical_float_dtype
from _lcm.egm.nested_published_policy import NestedEGMSimPolicy
from _lcm.egm.published_policy import NNBEGMSimPolicy
from _lcm.engine import Regime, StateActionSpace
from _lcm.execution.core_program import CoreArguments, CoreProgram
from _lcm.execution.workspace_planning import CompilerMemoryReservation
from _lcm.params.edges import regime_kernel_params
from _lcm.regime_building.Q_and_F import (
    EDGE_REF_PARAMS_ARG,
    EDGE_REF_V_ARG,
)
from _lcm.simulation.agent_groups import type_local_template
from _lcm.simulation.current_iid_overrides import (
    CurrentIIDOverrideSchema,
    current_iid_override_prototype,
)
from _lcm.simulation.operand_placement import agent_operand_sharding
from _lcm.simulation.output_types import mapping_of, tree_mapping, tree_tuple, tuple_of
from _lcm.simulation.policy_programs import ReplayPayload
from _lcm.simulation.program_arguments import (
    current_iid_arguments,
    decision_arguments,
    declares_active_agents,
    gate_fold_arguments,
    policy_prepare_arguments,
    policy_rank_arguments,
    process_node_arguments,
    transition_arguments,
)
from _lcm.simulation.program_types import split_refined_actions
from _lcm.simulation.programs import (
    PROFILED_POLICY_ROUTES,
    forward_regimes_by_period,
)
from _lcm.simulation.random_address import scalar_draw_axis
from _lcm.simulation.runtime import SimulationRuntime
from _lcm.simulation.shock_paths import (
    parse_supplied_shock_argument,
    supplied_shock_argument_names,
)
from _lcm.simulation.transitions import transition_lottery_names
from _lcm.simulation.value_placement import simulation_value_sharding
from _lcm.solution.backward_induction import (
    CompilationWave,
    ExecutableCache,
    _resolve_compilation_workers,
    _states_for_period,
    close_lowered_wave,
)
from _lcm.solution.host_values import DeclaredValues, StoredPolicies
from _lcm.time import TimeAxis, coordinate_at, landing_step, step_count
from _lcm.transition_plans import supplied_draw_is_discrete
from _lcm.typing import (
    FlatParams,
    PytreeValue,
    QualifiedName,
    ShapeDtypePytree,
    SimulationPolicy,
)
from _lcm.utils.containers import key_by_names, unique_in_order, values_in_order
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import ActionName, ReferenceName, RegimeName, StateName
lazy from _lcm.simulation.simulate import (
    _lookup_values_from_indices,
    _reads_egm_policy_first,
    nested_passive_nodes,
    nested_replay_operation,
    policy_first_operation,
)

# Output descriptors of the finite ranking stage: the chosen actions, the value
# they attain, and the nested-policy fallback flag.
type _FiniteDecisionOutput = tuple[
    frozendict[ActionName, jax.ShapeDtypeStruct],
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
]
type PreparedDecisionProfile = tuple[
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
    frozendict[str, jax.ShapeDtypeStruct],
    frozendict[str, jax.ShapeDtypeStruct],
]


@dataclass(frozen=True, kw_only=True)
class AbstractSimulationProfile:
    """Actual code plus abstract inputs; output shape comes from compiled.out_info.

    `memory` is the exact executable's compiler report, already read once at
    compilation by the runtime's own executable cache
    (`CompiledSimulationProgram.memory` / `_ProfiledOperation.memory`). It is
    carried here so chunk-profile construction adopts it instead of rereading
    it from `executable` on every candidate.
    """

    executable: jax.stages.Compiled
    arguments: frozendict[ReferenceName, ShapeDtypePytree]
    memory: CompilerMemoryReservation

    def __post_init__(self) -> None:
        """Reject caller owners; a profile keeps only immutable descriptors."""
        if any(
            not isinstance(leaf, jax.ShapeDtypeStruct)
            for leaf in jax.tree.leaves(self.arguments)
        ):
            raise ExecutionPlanningError("Forward profiles require abstract arguments.")


@dataclass(frozen=True, kw_only=True)
class ForwardProgramProfile(AbstractSimulationProfile):
    """A declared core and its separately profiled action decoder when present."""

    action_decoder: AbstractSimulationProfile | None = None


def compile_forward_programs(
    *,
    runtime: SimulationRuntime,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    base_spaces: frozendict[RegimeName, StateActionSpace],
    values: DeclaredValues,
    ages: TimeAxis,
    states: frozendict[RegimeName, frozendict[StateName, jax.Array]],
    n_agents: int,
    key: jax.Array,
    taste_key: jax.Array | None,
    current_iid_override_schema: CurrentIIDOverrideSchema,
    logger: logging.Logger,
    max_compilation_workers: int | None,
) -> None:
    """Compile an unbudgeted simulation's programs in one wave before it needs them.

    The wave takes the decision, transition, route and gate-fold programs of every
    regime and period the forward loop runs, at the widths it selects. The programs
    are found again by the key the loop looks them up with, so one this wave
    misses is compiled when the loop reaches it.

    The decision of a regime that reads a published policy is left to the loop:
    whether it also needs its grid search is known only once the policy is read.
    A regime with an external policy reader is left to the loop entirely, because
    its later programs follow from the actions that reader returns.

    Only a runtime without compiled programs compiles ahead, so a repeated call
    pays nothing for it. A policy lookup for the same number of agents fills the
    runtime too, and the loop then compiles the rest when it reaches it. With agents
    on several devices nothing is compiled ahead:
    the loop's uncompiled steps let JAX choose where their outputs are placed, so
    the programs that take them are not known before.
    """
    if not runtime.enable_jit or runtime.cache or len(runtime.agent_devices) > 1:
        return
    with runtime.lock:
        if runtime.cache:
            # A concurrent first call compiled them.
            return
        agent = agent_operand_sharding(devices=runtime.agent_devices)
        shared = simulation_value_sharding(
            stored_sharding=agent, devices=runtime.agent_devices
        )
        with CompilationWave.open(
            n_workers=_resolve_compilation_workers(
                max_compilation_workers=max_compilation_workers
            ),
            logger=logger,
            log_kernel_memory=False,
            cache=ExecutableCache(),
            compile_phase="simulation_compilation",
        ) as wave:
            close_lowered_wave(
                wave=lower_forward_units(
                    wave=wave,
                    units=tuple(
                        tuple(
                            (name, regime)
                            for name, regime in active
                            if regime.simulation.external_replay_route is None
                        )
                        for active in forward_regimes_by_period(
                            regimes=regimes, n_steps=step_count(ages)
                        )
                    ),
                    runtime=runtime,
                    regimes=regimes,
                    flat_params=flat_params,
                    base_spaces=base_spaces,
                    values=values,
                    ages=ages,
                    n_agents=n_agents,
                    widths=None,
                    carrier=jax.tree.map(
                        partial(_placed_abstract_leaf, sharding=agent), states
                    ),
                    ordinary_key=jax.ShapeDtypeStruct((), key.dtype, sharding=shared),
                    taste_key=None
                    if taste_key is None
                    else jax.ShapeDtypeStruct((), taste_key.dtype, sharding=shared),
                    policies=None,
                    current_iid_override_schema=current_iid_override_schema,
                )
            )


def lower_forward_units(
    *,
    wave: CompilationWave,
    units: tuple[tuple[tuple[RegimeName, Regime], ...], ...],
    runtime: SimulationRuntime,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    base_spaces: frozendict[RegimeName, StateActionSpace],
    values: DeclaredValues,
    ages: TimeAxis,
    n_agents: int,
    widths: frozendict[str, int] | None,
    carrier: frozendict[RegimeName, frozendict[StateName, jax.ShapeDtypeStruct]],
    ordinary_key: jax.ShapeDtypeStruct,
    taste_key: jax.ShapeDtypeStruct | None,
    policies: StoredPolicies | None,
    current_iid_override_schema: CurrentIIDOverrideSchema,
) -> CompilationWave | None:
    """Lower each period's `units` from the entry carrier into `wave`.

    A unit whose composition decides first is skipped: its inputs follow from
    that decision's outputs.

    Returns:
        The wave with the units' programs added.
    """
    lowered: CompilationWave | None = wave
    for step, active in enumerate(units):
        for name, regime in active:
            if step in regime.simulation.composition_queries:
                continue
            _, lowered = profile_forward_unit(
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
                ordinary_key=ordinary_key,
                taste_key=taste_key,
                policy=(policies or {}).get(step, {}).get(name),
                wave=lowered,
                current_iid_override_schema=current_iid_override_schema,
            )
    return lowered


def profile_forward_unit(  # noqa: C901, PLR0912, PLR0915
    *,
    runtime: SimulationRuntime,
    regimes: frozendict[str, Regime],
    regime: Regime,
    name: str,
    period: int,
    flat_params: FlatParams,
    base: StateActionSpace,
    base_spaces: frozendict[str, StateActionSpace],
    values: DeclaredValues,
    ages: TimeAxis,
    n_agents: int,
    widths: frozendict[str, int] | None,
    columns: frozendict[str, jax.ShapeDtypeStruct],
    ordinary_key: jax.ShapeDtypeStruct,
    taste_key: jax.ShapeDtypeStruct | None,
    policy: SimulationPolicy | None = None,
    wave: CompilationWave | None = None,
    current_iid_override_schema: CurrentIIDOverrideSchema = frozendict(),
    prepared_decision: PreparedDecisionProfile | None = None,
) -> tuple[frozendict[str, ForwardProgramProfile], CompilationWave | None]:
    """Bind one actual current carrier to its decision, transition and route.

    All three families consume the pre-advance source states. The caller advances
    its complete carrier from the real merge out_info before profiling the next
    regime, including a successor later in this same period.

    With a `wave`, every program the cache lacks is lowered into it instead of
    compiled here, each program's inputs following from the lowered outputs of
    the one before; the wave compiles and publishes them to the runtime's cache
    when its owner closes it, and no profile is returned. `widths` of `None`, for
    a wave only, are those an unbudgeted dispatch selects. The action decoder then
    runs uncompiled and is not lowered, and neither is the decision of a regime
    that reads a published policy.

    Returns:
        The profiles by family, and the wave with the unit's programs added
        (`None` without a wave).
    """
    for descriptor in (ordinary_key, taste_key):
        if descriptor is not None and (
            descriptor.shape != ()
            or descriptor.sharding is None
            or not jax.dtypes.issubdtype(descriptor.dtype, jax.dtypes.prng_key)
        ):
            raise ExecutionPlanningError(
                "Forward key profiles require placed scalar PRNG descriptors."
            )
    reads_policy = regime.simulation.replay_route.policy_applicable
    if (
        widths is not None
        and reads_policy
        and regime.simulation.replay_route.consumer_route not in PROFILED_POLICY_ROUTES
    ) or regime.simulation.external_replay_route is not None:
        raise ExecutionPlanningError(
            "Forward profiles require compiled decision routes."
        )
    if set(columns) != set(regime.simulation.state_names) or any(
        not isinstance(leaf, jax.ShapeDtypeStruct)
        or leaf.shape != (n_agents,)
        or leaf.sharding is None
        for leaf in columns.values()
    ):
        raise ExecutionPlanningError(
            "Forward unit profiles require the complete placed current state carrier."
        )
    devices = runtime.agent_devices
    agent = agent_operand_sharding(devices=devices)
    shared = simulation_value_sharding(stored_sharding=agent, devices=devices)
    current = frozendict(
        {
            state: _placed_abstract(leaf=leaf, sharding=agent)
            for state, leaf in columns.items()
        }
    )
    states = frozendict({state: current[state] for state in base.states})
    carried = frozendict(
        {state: current[state] for state in regime.simulation.carried_grids}
    )
    params = _shared_tree(
        tree=regime_kernel_params(flat_params=flat_params, regime_name=name),
        devices=devices,
    )
    age = jax.ShapeDtypeStruct((), ages.values.dtype, sharding=shared)
    period_value = jax.ShapeDtypeStruct((), np.dtype(np.int32), sharding=shared)
    next_values = (
        frozendict(
            {
                target: values[landing_step(ages=ages, step=period, target=target)][
                    target
                ]
                for target in regime.solution.reachability.targets(
                    step=period, source=name
                )
            }
        )
        if period + 1 < step_count(ages)
        else frozendict({})
    )
    profiles: dict[str, ForwardProgramProfile] = {}
    if period in regime.simulation.programs.gate_fold:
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
        fold_arguments = frozendict(
            {
                **gate_fold_arguments(
                    edge_values=_shared_tree(tree=edge_values, devices=devices),
                    flat_params=_shared_tree(tree=flat_params, devices=devices),
                    fold_age=gate_age_descriptor(
                        ages=ages, period=period, sharding=shared
                    ),
                ),
                # As the live fold: edge values only, substitutions merged below.
                "next_regime_to_V_arr": frozendict({}),
                "target_states_by_target": _shared_tree(
                    tree=frozendict(
                        {
                            target: _states_for_period(
                                regime=regimes[target],
                                state_action_space=base_spaces[target],
                                period=period + 1,
                            )
                            for target in regime.gated_edges
                            if target in values.get(period + 1, {})
                        }
                    ),
                    devices=devices,
                ),
            }
        )
        folded, added, wave = _prepare_program(
            runtime=runtime,
            program=regime.simulation.programs.gate_fold[period],
            arguments=fold_arguments,
            period=period,
            n_agents=n_agents,
            widths=widths,
            family="gate_fold",
            regime_name=name,
            wave=wave,
            feeds_forward=True,
        )
        profiles.update(added)
        next_values = frozendict({**next_values, **tree_mapping(folded)})
    references = frozendict()
    edge_references = regime.simulation.edge_reference_regimes_by_period.get(period)
    if edge_references is not None:
        references = frozendict(
            {
                EDGE_REF_V_ARG: frozendict(
                    {ref: values[period + 1][ref] for ref in edge_references}
                ),
                EDGE_REF_PARAMS_ARG: frozendict(
                    {
                        ref: regime_kernel_params(
                            flat_params=flat_params, regime_name=ref
                        )
                        for ref in edge_references
                    }
                ),
            }
        )
    agent_key = jax.ShapeDtypeStruct((n_agents,), ordinary_key.dtype, sharding=agent)
    current_shocks = frozendict()
    decision_key = (
        jax.ShapeDtypeStruct((n_agents,), ordinary_key.dtype, sharding=agent)
        if taste_key is None
        else jax.ShapeDtypeStruct(
            (n_agents, *scalar_draw_axis(dtype=taste_key.dtype)),
            taste_key.dtype,
            sharding=agent,
        )
    )
    if prepared_decision is not None:
        indices, _, current_shocks, _ = prepared_decision
        decoder_arguments = frozendict(
            {
                "flat_indices": indices,
                "grids": values_in_order(
                    mapping=_shared_tree(tree=base.actions, devices=devices),
                    names=base.action_names,
                ),
            }
        )
        decoded = runtime.operations.prepare_abstract(
            function=_lookup_values_from_indices,
            arguments=decoder_arguments,
            agent_arg_names=("flat_indices",),
            devices=devices,
        )
        profiles["action_decode"] = ForwardProgramProfile(
            executable=decoded.executable,
            memory=decoded.memory,
            arguments=frozendict(decoder_arguments),
        )
        actions = key_by_names(
            names=base.action_names, values=decoded.executable.out_info
        )
    elif widths is None and reads_policy:
        # The engine's policy reads return actions in their grids' dtypes.
        actions = frozendict(
            {
                action: jax.ShapeDtypeStruct(
                    (n_agents,), jnp.asarray(grid).dtype, sharding=agent
                )
                for action, grid in base.actions.items()
            }
        )
    elif regime.simulation.replay_route.consumer_route == "nnbegm_finite":
        finite_outputs, added, wave = _profile_finite_decision(
            runtime=runtime,
            regime=regime,
            name=name,
            wave=wave,
            period=period,
            n_agents=n_agents,
            widths=widths,
            policy=policy,
            states=current,
            canonical_states=states,
            params=params,
            age=age,
            next_values=_shared_tree(tree=next_values, devices=devices),
            references=_shared_tree(tree=references, devices=devices),
        )
        profiles.update(added)
        actions, _, _ = cast("_FiniteDecisionOutput", finite_outputs)
    else:
        # A grouped decision reads each continuation carrying the grouping
        # state through one code's block, which has that axis removed.
        grouping = regime.simulation.programs.grouping
        decision_values = frozendict(
            {
                target: type_local_template(
                    route=grouping,
                    regime=target,
                    leaf=cast("jax.Array | jax.ShapeDtypeStruct", leaf),
                )
                for target, leaf in next_values.items()
            }
        )
        draw_plan = regime.simulation.current_iid_draw_plan
        arguments = decision_arguments(
            active_agents=jax.ShapeDtypeStruct((n_agents,), jnp.bool_, sharding=agent)
            if declares_active_agents(
                program=regime.simulation.programs.forward_decision[period]
            )
            else None,
            current_iid=current_iid_arguments(
                regime=regime,
                flat_params=_shared_tree(tree=flat_params, devices=devices),
                keys=frozendict(
                    {}
                    if draw_plan is None
                    else {
                        name: jax.ShapeDtypeStruct(
                            (n_agents, *scalar_draw_axis(dtype=ordinary_key.dtype)),
                            ordinary_key.dtype,
                            sharding=agent,
                        )
                        for name in draw_plan.physical_names
                    }
                ),
                overrides=current_iid_override_prototype(
                    schema=current_iid_override_schema,
                    names=()
                    if regime.simulation.current_iid_draw_plan is None
                    else regime.simulation.current_iid_draw_plan.physical_names,
                    n_agents=n_agents,
                    sharding=agent,
                ),
            ),
            states=frozendict(
                {
                    **states,
                    **(
                        {name: current[name] for name in draw_plan.state_inputs}
                        if draw_plan is not None
                        else {}
                    ),
                }
            ),
            discrete_actions=_shared_tree(tree=base.discrete_actions, devices=devices),
            continuous_actions=_shared_tree(
                tree=base.continuous_actions, devices=devices
            ),
            taste_keys=frozendict(
                {"taste_shock_key": decision_key} if regime.has_taste_shocks else {}
            ),
            next_values=_shared_tree(tree=decision_values, devices=devices),
            references=_shared_tree(tree=references, devices=devices),
            params=params,
            period=period_value,
            age=age,
        )
        prepared_outputs, added, wave = _prepare_program(
            runtime=runtime,
            program=regime.simulation.programs.forward_decision[period],
            arguments=arguments,
            period=period,
            n_agents=n_agents,
            widths=widths,
            family="decision",
            regime_name=name,
            wave=wave,
            feeds_forward=regime.simulation.current_iid_draw_plan is not None,
        )
        profiles.update(added)
        prepared_outputs, refined_actions = split_refined_actions(
            outputs=tree_tuple(prepared_outputs),
            program=regime.simulation.programs.forward_decision[period],
        )
        # Current IID replay also publishes its physical draws.
        (indices,) = tuple_of(
            value=tree_tuple(prepared_outputs)[:1], leaf=jax.ShapeDtypeStruct, length=1
        )
        if wave is None and _reads_egm_policy_first(
            regime=regime, sim_policy=policy, action_names=base.action_names
        ):
            # Policy-first runs its read before the grid argmax, which still
            # runs whenever some agent's read is rejected; both are profiled.
            # Containers mirror `_read_egm_policy_first`'s operands, so dispatch
            # finds this executable under the same producer key.
            policy_first_arguments = frozendict(
                {
                    "sim_policy": jax.tree.map(
                        partial(_abstract_policy_leaf, devices=devices), policy
                    ),
                    "states": frozendict(_shared_tree(tree=current, devices=devices)),
                    "canonical_states": frozendict(
                        dict(_shared_tree(tree=states, devices=devices))
                    ),
                    "next_regime_to_V_arr": _shared_tree(
                        tree=decision_values, devices=devices
                    ),
                    "flat_params": params,
                    "period": period_value,
                    "age": age,
                    "in_regime": jax.ShapeDtypeStruct(
                        (n_agents,), jnp.bool_, sharding=shared
                    ),
                    "referenced_value_kwargs": frozendict(
                        dict(_shared_tree(tree=references, devices=devices))
                    ),
                }
            )
            policy_first = runtime.operations.prepare_producer(
                function=policy_first_operation(
                    regime=regime,
                    period=period,
                    action_names=base.action_names,
                    action_dtypes=tuple(
                        (action, jnp.asarray(base.actions[action]).dtype.name)
                        for action in base.action_names
                    ),
                ),
                arguments=policy_first_arguments,
                devices=devices,
            )
            profiles["policy_first"] = ForwardProgramProfile(
                executable=policy_first.executable,
                memory=policy_first.memory,
                arguments=frozendict(policy_first_arguments),
            )
        if regime.simulation.current_iid_draw_plan is not None:
            current_shocks = mapping_of(
                value=tree_tuple(prepared_outputs)[2], leaf=jax.ShapeDtypeStruct
            )
        if not states and indices.ndim == 0:
            indices = jax.ShapeDtypeStruct((n_agents,), indices.dtype, sharding=agent)
        decoder_arguments = frozendict(
            {
                "flat_indices": _placed_abstract(
                    leaf=indices, sharding=agent if indices.ndim else shared
                ),
                "grids": values_in_order(
                    mapping=_shared_tree(tree=base.actions, devices=devices),
                    names=base.action_names,
                ),
            }
        )
        agent_arg_names = ("flat_indices",) if indices.ndim else ()
        if wave is None:
            decoded = runtime.operations.prepare_abstract(
                function=_lookup_values_from_indices,
                arguments=decoder_arguments,
                agent_arg_names=agent_arg_names,
                devices=devices,
            )
            profiles["decision"] = replace(
                profiles["decision"],
                action_decoder=AbstractSimulationProfile(
                    executable=decoded.executable,
                    arguments=decoder_arguments,
                    memory=decoded.memory,
                ),
            )
            decoded_info = decoded.executable.out_info
        elif widths is None:
            decoded_info = jax.tree.map(
                partial(_placed_abstract_leaf, sharding=agent),
                jax.eval_shape(_lookup_values_from_indices, **decoder_arguments),
            )
        else:
            wave, decoded_info = runtime.operations.lower_abstract(
                function=_lookup_values_from_indices,
                arguments=decoder_arguments,
                agent_arg_names=agent_arg_names,
                devices=devices,
                wave=wave,
                label=f"{name} action decoder (period {period})",
            )
        actions = key_by_names(
            names=base.action_names,
            values=tree_tuple(decoded_info),
        ) | frozendict(
            {
                action: jax.ShapeDtypeStruct((n_agents,), leaf.dtype, sharding=agent)
                for action, leaf in mapping_of(
                    value=refined_actions, leaf=jax.ShapeDtypeStruct
                ).items()
            }
        )
        if wave is None and isinstance(policy, NestedEGMSimPolicy):
            # Containers mirror `_replay_nested_policy`'s operands, so dispatch
            # finds this executable under the same producer key.
            (grid_values,) = tuple_of(
                value=tree_tuple(prepared_outputs)[1:2],
                leaf=jax.ShapeDtypeStruct,
                length=1,
            )
            replay_arguments = frozendict(
                {
                    "payload": jax.tree.map(
                        partial(_abstract_policy_leaf, devices=devices),
                        ReplayPayload.from_policy(policy),
                    ),
                    "optimal_actions": _shared_tree(tree=actions, devices=devices),
                    "grid_values": _placed_abstract(leaf=grid_values, sharding=shared),
                    "states": _shared_tree(tree=current, devices=devices),
                    "canonical_states": _shared_tree(tree=states, devices=devices),
                    "next_regime_to_V_arr": _shared_tree(
                        tree=decision_values, devices=devices
                    ),
                    "flat_params": params,
                    "period": period_value,
                    "age": age,
                    "referenced_value_kwargs": _shared_tree(
                        tree=references, devices=devices
                    ),
                    "passive_nodes": _shared_tree(
                        tree=nested_passive_nodes(
                            sim_policy=policy, regime=regime, base=base, period=period
                        ),
                        devices=devices,
                    ),
                }
            )
            nested = runtime.operations.prepare_producer(
                function=nested_replay_operation(
                    regime=regime, period=period, action_names=base.action_names
                ),
                arguments=replay_arguments,
                devices=devices,
            )
            profiles["nested_replay"] = ForwardProgramProfile(
                executable=nested.executable,
                memory=nested.memory,
                arguments=replay_arguments,
            )
    for family in ("transition", "route"):
        program = getattr(regime.simulation.programs, family).get(period)
        if program is None:
            continue
        keys = (
            dict(_stochastic_keys(regime=regime, key=agent_key))
            if family == "transition"
            else {}
        )
        if family == "transition":
            for argument in supplied_shock_argument_names(regime=regime, period=period):
                if (
                    shock := parse_supplied_shock_argument(argument=argument)
                ) is not None:
                    state, destination = shock
                    integer = any(
                        f"next_{state}" in plan.lotteries
                        and supplied_draw_is_discrete(
                            target_grid=regimes[target].simulation.grids.get(state),
                            lottery=plan.lotteries[f"next_{state}"],
                        )
                        for target, plan in regime.simulation.transition_plans.items()
                        if destination is None or target == destination
                    )
                    keys[argument] = jax.ShapeDtypeStruct(
                        (n_agents,),
                        np.dtype(np.int32 if integer else canonical_float_dtype()),
                        sharding=agent,
                    )
        arguments = transition_arguments(
            current_shocks=current_shocks,
            states=states,
            carried=carried,
            process_nodes=(
                frozendict(
                    {
                        key: _placed_abstract(leaf=nodes, sharding=shared)
                        for key, nodes in process_node_arguments(
                            regime=regime, regimes=regimes, base_spaces=base_spaces
                        ).items()
                    }
                )
                if family == "transition"
                else None
            ),
            actions=actions,
            keys=frozendict(keys),
            period=period_value,
            age=age,
            params=params,
        )
        _, added, wave = _prepare_program(
            runtime=runtime,
            program=program,
            arguments=arguments,
            period=period,
            n_agents=n_agents,
            widths=widths,
            family=family,
            regime_name=name,
            wave=wave,
        )
        profiles.update(added)
    return frozendict(profiles), wave


def _profile_finite_decision(
    *,
    runtime: SimulationRuntime,
    regime: Regime,
    name: str,
    wave: CompilationWave | None,
    period: int,
    n_agents: int,
    widths: frozendict[str, int] | None,
    policy: SimulationPolicy | None,
    states: frozendict[str, jax.ShapeDtypeStruct],
    canonical_states: frozendict[str, jax.ShapeDtypeStruct],
    params: frozendict[QualifiedName, ShapeDtypePytree],
    age: jax.ShapeDtypeStruct,
    next_values: frozendict[RegimeName, ShapeDtypePytree],
    references: frozendict[ReferenceName, ShapeDtypePytree],
) -> tuple[
    ShapeDtypePytree, frozendict[str, ForwardProgramProfile], CompilationWave | None
]:
    """Use actual payload metadata and the preparation stage's bank schema.

    Returns:
        The ranking stage's output descriptors, the profiles of the compiled
        stages by family, and the wave with the lowered stages added.

    """
    programs = regime.simulation.programs
    if (
        not isinstance(policy, NNBEGMSimPolicy)
        or period not in programs.policy_prepare
        or period not in programs.policy_rank
        or programs.decision[period] is not programs.policy_rank[period]
    ):
        raise ExecutionPlanningError(
            "Finite profiles require their declared policy stages."
        )
    payload = ReplayPayload.from_policy(policy)
    if not all(
        isinstance(leaf, jax.Array | jax.ShapeDtypeStruct) for leaf in payload.arrays
    ):
        raise ExecutionPlanningError(
            "Finite profiles require canonical policy arrays or their descriptors."
        )
    abstract_payload = jax.tree.map(
        partial(_abstract_policy_leaf, devices=runtime.agent_devices), payload
    )
    bank, prepared, wave = _prepare_program(
        runtime=runtime,
        program=programs.policy_prepare[period],
        arguments=policy_prepare_arguments(
            payload=abstract_payload, states=states, params=params, age=age
        ),
        period=period,
        n_agents=n_agents,
        widths=widths,
        family="policy_prepare",
        regime_name=name,
        wave=wave,
        feeds_forward=True,
    )
    outputs, ranked, wave = _prepare_program(
        runtime=runtime,
        program=programs.policy_rank[period],
        arguments=policy_rank_arguments(
            payload=abstract_payload,
            bank=bank,
            canonical_states=canonical_states,
            params=params,
            age=age,
            next_values=next_values,
            references=references,
        ),
        period=period,
        n_agents=n_agents,
        widths=widths,
        family="decision",
        regime_name=name,
        wave=wave,
        feeds_forward=True,
    )
    return outputs, prepared | ranked, wave


def gate_age_descriptor(
    *, ages: TimeAxis, period: int, sharding: jax.sharding.Sharding
) -> jax.ShapeDtypeStruct:
    """Describe the age a gate of `period` reads: the next step's coordinate.

    Dispatch passes that coordinate as a Python number, so the descriptor is
    weakly typed, unlike the age the other programs read from the age grid.
    """
    return _placed_abstract(
        leaf=jax.eval_shape(jnp.asarray, coordinate_at(ages=ages, step=period + 1)),
        sharding=sharding,
    )


# keyword-only-exempt: library-callback=jax.tree.map
def _abstract_policy_leaf(
    leaf: jax.Array | jax.ShapeDtypeStruct, *, devices: tuple[jax.Device, ...]
) -> jax.ShapeDtypeStruct:
    """Bind only required device metadata while abstracting a retained policy leaf."""
    return _placed_abstract(
        leaf=leaf,
        sharding=simulation_value_sharding(
            stored_sharding=leaf.sharding, devices=devices
        ),
    )


def _prepare_program(
    *,
    runtime: SimulationRuntime,
    program: CoreProgram,
    arguments: CoreArguments,
    period: int,
    n_agents: int,
    widths: frozendict[str, int] | None,
    family: str,
    regime_name: RegimeName,
    wave: CompilationWave | None,
    feeds_forward: bool = False,
) -> tuple[
    ShapeDtypePytree, frozendict[str, ForwardProgramProfile], CompilationWave | None
]:
    """Compile a forward program here, or lower it into `wave`.

    A compiled program's profile is returned under `family`. A lowered
    one is named in the wave's logs and error notes by regime, family, period and
    widths. When a later program of the unit reads this one's outputs unplaced,
    the caller sets `feeds_forward`: the wave then waits for the compile, so the
    descriptors carry the compiler's shardings, as the ordered walk sees them.

    Returns:
        The program's output descriptors, the compiled program's profile by
        family, empty for a lowered program, and the wave with a lowered
        program added.

    """
    if wave is None:
        if widths is None:
            raise ExecutionPlanningError("A forward profile needs concrete widths.")
        profile = _profile_program(
            runtime=runtime,
            program=program,
            arguments=arguments,
            period=period,
            n_agents=n_agents,
            widths=widths,
        )
        return profile.executable.out_info, frozendict({family: profile}), None
    concrete_widths = (
        None
        if widths is None
        else _concrete_widths(program=program, n_agents=n_agents, widths=widths)
    )
    at_widths = "" if concrete_widths is None else f", widths={dict(concrete_widths)!r}"
    wave, outputs = runtime.lower_abstract(
        program=program,
        arguments=arguments,
        period=period,
        n_agents=n_agents,
        widths=concrete_widths,
        wave=wave,
        label=f"{regime_name} {family} (period {period}{at_widths})",
        wait=feeds_forward,
    )
    return outputs, frozendict(), wave


def _profile_program(
    *,
    runtime: SimulationRuntime,
    program: CoreProgram,
    arguments: CoreArguments,
    period: int,
    n_agents: int,
    widths: frozendict[str, int],
) -> ForwardProgramProfile:
    """Resolve the same declared axes as dispatch at this concrete chunk extent."""
    compiled = runtime.prepare_abstract(
        program=program,
        arguments=arguments,
        period=period,
        n_agents=n_agents,
        widths=_concrete_widths(program=program, n_agents=n_agents, widths=widths),
    )
    if compiled.memory is None:
        raise ExecutionPlanningError(
            "Chunk profiling requires a compiled executable with cached "
            "compiler memory accounting."
        )
    return ForwardProgramProfile(
        executable=cast("jax.stages.Compiled", compiled.executable),
        arguments=_descriptor_arguments(arguments),
        memory=compiled.memory,
    )


def _descriptor_arguments(
    arguments: CoreArguments,
) -> frozendict[ReferenceName, ShapeDtypePytree]:
    """Return prepared arguments whose every leaf is a shape descriptor."""
    if not _has_descriptor_leaves(arguments):
        raise ExecutionPlanningError("Forward profiles require abstract arguments.")
    return arguments


def _has_descriptor_leaves(
    arguments: CoreArguments,
) -> TypeIs[frozendict[ReferenceName, ShapeDtypePytree]]:
    return all(
        isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(arguments)
    )


def _concrete_widths(
    *, program: CoreProgram, n_agents: int, widths: frozendict[str, int]
) -> frozendict[str, int]:
    """Clamp the chunk's widths to each declared axis at this agent extent."""
    return frozendict(
        {
            axis.name: min(
                widths.get(
                    axis.name, n_agents if axis.name == "agent" else axis.extent
                ),
                n_agents if axis.name == "agent" else axis.extent,
            )
            for axis in program.requirements.axes
            if axis.name != "agent" or n_agents > 1
        }
    )


def _stochastic_keys(
    *, regime: Regime, key: jax.ShapeDtypeStruct
) -> frozendict[str, jax.ShapeDtypeStruct]:
    """Use the same canonical stochastic transition key names as runtime."""
    names = transition_lottery_names(regime)
    return frozendict({f"key_{name}": key for name in names})


# keyword-only-exempt: library-callback=jax.tree.map
def _shared_leaf(
    leaf: jax.Array | jax.ShapeDtypeStruct, *, devices: tuple[jax.Device, ...]
) -> jax.ShapeDtypeStruct:
    """Project one retained leaf to the same shared destination layout.

    Module-level so the beartype claw decorates it once at import instead of on
    every `_shared_tree` call; see `_lcm/utils/functools.py`.
    """
    if not isinstance(leaf, jax.Array | jax.ShapeDtypeStruct):
        raise ExecutionPlanningError(
            "Forward retained inputs must be canonical JAX array metadata."
        )
    return _placed_abstract(
        leaf=leaf,
        sharding=simulation_value_sharding(
            stored_sharding=leaf.sharding, devices=devices
        ),
    )


def _shared_tree(
    *,
    tree: frozendict[
        str,
        PytreeValue
        | ShapeDtypePytree
        | jax.ShapeDtypeStruct
        | frozendict[str, jax.Array | jax.ShapeDtypeStruct],
    ],
    devices: tuple[jax.Device, ...],
) -> frozendict[str, ShapeDtypePytree]:
    """Project actual retained metadata to the same shared destination layout."""
    return jax.tree.map(partial(_shared_leaf, devices=devices), tree)


# keyword-only-exempt: library-callback=jax.tree.map
def _placed_abstract_leaf(
    leaf: jax.Array | jax.ShapeDtypeStruct, *, sharding: jax.sharding.Sharding
) -> jax.ShapeDtypeStruct:
    """Describe one tree leaf at the required placement."""
    return _placed_abstract(leaf=leaf, sharding=sharding)


def _placed_abstract(
    *, leaf: jax.Array | jax.ShapeDtypeStruct, sharding: jax.sharding.Sharding
) -> jax.ShapeDtypeStruct:
    """Keep shape, dtype and weak type while declaring the required placement."""
    return jax.ShapeDtypeStruct(
        leaf.shape, leaf.dtype, sharding=sharding, weak_type=leaf.weak_type
    )
