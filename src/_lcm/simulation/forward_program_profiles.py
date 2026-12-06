"""Lower the actual forward families from retained metadata, without populations."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from dags.tree import qname_from_tree_path

from _lcm.current_iid import CurrentIIDDrawPlan
from _lcm.dtypes import canonical_float_dtype
from _lcm.egm.published_policy import NNBEGMSimPolicy
from _lcm.engine import Regime, StateActionSpace
from _lcm.execution.core_program import CoreProgram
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
from _lcm.simulation.programs import PROFILED_POLICY_ROUTES
from _lcm.simulation.random_address import scalar_draw_axis
from _lcm.simulation.replay_inputs import PreparedReplayReader
from _lcm.simulation.runtime import SimulationRuntime
from _lcm.simulation.shock_paths import (
    parse_supplied_shock_argument,
    supplied_shock_argument_names,
)
from _lcm.simulation.value_placement import simulation_value_sharding
from _lcm.solution.backward_induction import CompilationWave, _states_for_period
from _lcm.time import TimeAxis, landing_step, step_count
from _lcm.typing import (
    FlatParams,
    PytreeValue,
    QualifiedName,
    ShapeDtypePytree,
    SimulationPolicy,
)
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import ActionName, ReferenceName, RegimeName

# Output descriptors of the finite ranking stage: the chosen actions, the value
# they attain, and the nested-policy fallback flag.
type _FiniteDecisionOutput = tuple[
    Mapping[ActionName, jax.ShapeDtypeStruct],
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
]
type PreparedDecisionProfile = tuple[
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
    Mapping[str, jax.ShapeDtypeStruct],
    Mapping[str, jax.ShapeDtypeStruct],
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
    arguments: MappingProxyType[ReferenceName, ShapeDtypePytree]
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


def profile_forward_unit(  # noqa: C901, PLR0912, PLR0915
    *,
    runtime: SimulationRuntime,
    regimes: Mapping[str, Regime],
    regime: Regime,
    name: str,
    period: int,
    flat_params: FlatParams,
    base: StateActionSpace,
    base_spaces: Mapping[str, StateActionSpace],
    values: Mapping[int, Mapping[str, jax.Array | jax.ShapeDtypeStruct]],
    ages: TimeAxis,
    n_agents: int,
    widths: Mapping[str, int],
    columns: Mapping[str, jax.ShapeDtypeStruct],
    ordinary_key: jax.ShapeDtypeStruct,
    taste_key: jax.ShapeDtypeStruct | None,
    policy: SimulationPolicy | None = None,
    wave: CompilationWave | None = None,
    current_iid_override_schema: CurrentIIDOverrideSchema = (),
    prepared_decision: PreparedDecisionProfile | None = None,
    replay_reader: PreparedReplayReader | None = None,
) -> Mapping[str, ForwardProgramProfile]:
    """Bind one actual current carrier to its decision, transition and route.

    All three families consume the pre-advance source states. The caller advances
    its complete carrier from the real merge out_info before profiling the next
    regime, including a successor later in this same period.

    With a `wave`, every program the cache lacks is lowered into it instead of
    compiled here, each program's inputs following from the lowered outputs of
    the one before; the wave compiles and publishes them to the runtime's cache,
    and no profile is returned.
    """
    # The dispatch module imports the complete chunk-profile constructor.
    from _lcm.simulation.simulate import (  # noqa: PLC0415
        _lookup_values_from_indices,
        _reads_egm_policy_first,
        policy_first_operation,
    )

    for descriptor in (ordinary_key, taste_key):
        if descriptor is not None and (
            descriptor.shape != ()
            or descriptor.sharding is None
            or not jax.dtypes.issubdtype(descriptor.dtype, jax.dtypes.prng_key)
        ):
            raise ExecutionPlanningError(
                "Forward key profiles require placed scalar PRNG descriptors."
            )
    external = regime.simulation.external_replay_route is not None
    if (
        not external
        and regime.simulation.replay_route.policy_applicable
        and regime.simulation.replay_route.consumer_route not in PROFILED_POLICY_ROUTES
    ):
        raise ExecutionPlanningError(
            "Forward profiles require compiled decision routes."
        )
    # a unit that acts through its composition action's queries decides there
    # (`prepared_decision`): a destination reached within the period may have no
    # solve of its own in it, hence no reader
    if external and replay_reader is None and prepared_decision is None:
        raise ExecutionPlanningError(
            "Profiling an external replay route requires its prepared reader."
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
    current = {
        state: _placed_abstract(leaf=leaf, sharding=agent)
        for state, leaf in columns.items()
    }
    states = {state: current[state] for state in base.states}
    carried = {state: current[state] for state in regime.simulation.carried_grids}
    params = _shared_tree(
        tree=regime_kernel_params(flat_params, regime_name=name), devices=devices
    )
    age = jax.ShapeDtypeStruct((), ages.values.dtype, sharding=shared)
    period_value = jax.ShapeDtypeStruct((), np.dtype(np.int32), sharding=shared)
    next_values = (
        MappingProxyType(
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
        else MappingProxyType({})
    )
    profiles: dict[str, ForwardProgramProfile] = {}
    if period in regime.simulation.programs.gate_fold:
        edge_values = MappingProxyType(
            {
                target: MappingProxyType(
                    {
                        reference: values[period + 1][reference]
                        for reference in dict.fromkeys(
                            (target, *edge.reference_regimes)
                        )
                    }
                )
                for target, edge in regime.gated_edges.items()
                if target in values.get(period + 1, {})
            }
        )
        fold_arguments = {
            **gate_fold_arguments(
                edge_values=_shared_tree(tree=edge_values, devices=devices),
                flat_params=_shared_tree(tree=flat_params, devices=devices),
                fold_age=age,
            ),
            "next_regime_to_V_arr": _shared_tree(tree=next_values, devices=devices),
            "target_states_by_target": _shared_tree(
                tree=MappingProxyType(
                    {
                        target: _states_for_period(
                            regime=regimes[target],
                            state_action_space=base_spaces[target],
                            period=period + 1,
                        )
                        for target in edge_values
                    }
                ),
                devices=devices,
            ),
        }
        folded = _prepare_program(
            runtime=runtime,
            program=regime.simulation.programs.gate_fold[period],
            arguments=fold_arguments,
            period=period,
            n_agents=n_agents,
            widths=widths,
            family="gate_fold",
            regime_name=name,
            profiles=profiles,
            wave=wave,
            feeds_forward=True,
        )
        next_values = MappingProxyType(
            {**next_values, **cast("Mapping[RegimeName, ShapeDtypePytree]", folded)}
        )
    references = {}
    edge_references = regime.simulation.edge_reference_regimes_by_period.get(period)
    if edge_references is not None:
        references[EDGE_REF_V_ARG] = MappingProxyType(
            {ref: values[period + 1][ref] for ref in edge_references}
        )
        references[EDGE_REF_PARAMS_ARG] = MappingProxyType(
            {
                ref: regime_kernel_params(flat_params, regime_name=ref)
                for ref in edge_references
            }
        )
    agent_key = jax.ShapeDtypeStruct((n_agents,), ordinary_key.dtype, sharding=agent)
    current_shocks = {}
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
        decoder_arguments = {
            "flat_indices": indices,
            "grids": _shared_tree(tree=base.actions, devices=devices),
        }
        decoded = runtime.operations.prepare_abstract(
            function=_lookup_values_from_indices,
            arguments=decoder_arguments,
            agent_arg_names=("flat_indices",),
            devices=devices,
        )
        profiles["action_decode"] = ForwardProgramProfile(
            executable=decoded.executable,
            memory=decoded.memory,
            arguments=MappingProxyType(decoder_arguments),
        )
        actions = decoded.executable.out_info
    elif external:
        # The reader's actions, one per agent in each action grid's dtype: known
        # without compiling, so the transitions lower from them in a wave too.
        action_dtypes = tuple(
            (action, jnp.asarray(base.actions[action]).dtype.name)
            for action in base.action_names
        )
        actions = MappingProxyType(
            {
                action: jax.ShapeDtypeStruct(
                    (n_agents,), np.dtype(dtype), sharding=agent
                )
                for action, dtype in action_dtypes
            }
        )
        if regime.simulation.current_iid_draw_plan is not None:
            # the realised current shocks feed the transitions below
            current_shocks = _external_current_shocks(
                regime=regime,
                states=current,
                flat_params=_shared_tree(tree=flat_params, devices=devices),
                age=age,
                n_agents=n_agents,
                ordinary_key=ordinary_key,
                agent=agent,
                current_iid_override_schema=current_iid_override_schema,
            )
        if wave is None:
            profiles["external_replay"] = _profile_external_replay(
                runtime=runtime,
                regime=regime,
                period=period,
                replay_reader=cast("PreparedReplayReader", replay_reader),
                action_names=base.action_names,
                action_dtypes=action_dtypes,
                states=current,
                canonical_states=states,
                actions=actions,
                next_values=_shared_tree(tree=next_values, devices=devices),
                flat_params=_shared_tree(tree=flat_params, devices=devices),
                params=params,
                age=age,
                references=_shared_tree(tree=references, devices=devices),
                n_agents=n_agents,
                agent=agent,
                devices=devices,
                n_combinations=math.prod(
                    int(np.shape(nodes)[0]) for nodes in base.discrete_actions.values()
                ),
                ordinary_key=ordinary_key,
                current_iid_override_schema=current_iid_override_schema,
            )
    elif regime.simulation.replay_route.consumer_route == "nnbegm_finite":
        actions, _, _ = cast(
            "_FiniteDecisionOutput",
            _profile_finite_decision(
                runtime=runtime,
                regime=regime,
                name=name,
                profiles=profiles,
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
            ),
        )
    else:
        # A grouped decision reads each continuation carrying the grouping
        # state through one code's block, which has that axis removed.
        grouping = regime.simulation.programs.grouping
        decision_values = MappingProxyType(
            {
                target: type_local_template(
                    route=grouping,
                    regime=target,
                    leaf=cast("jax.Array | jax.ShapeDtypeStruct", leaf),
                )
                for target, leaf in next_values.items()
            }
        )
        arguments = decision_arguments(
            active_agents=jax.ShapeDtypeStruct((n_agents,), jnp.bool_, sharding=agent)
            if declares_active_agents(
                program=regime.simulation.programs.forward_decision[period]
            )
            else None,
            current_iid=current_iid_arguments(
                regime=regime,
                flat_params=_shared_tree(tree=flat_params, devices=devices),
                keys={}
                if regime.simulation.current_iid_draw_plan is None
                else {
                    name: jax.ShapeDtypeStruct(
                        (n_agents, *scalar_draw_axis(dtype=ordinary_key.dtype)),
                        ordinary_key.dtype,
                        sharding=agent,
                    )
                    for name in regime.simulation.current_iid_draw_plan.physical_names
                },
                overrides=current_iid_override_prototype(
                    schema=current_iid_override_schema,
                    names=()
                    if regime.simulation.current_iid_draw_plan is None
                    else regime.simulation.current_iid_draw_plan.physical_names,
                    n_agents=n_agents,
                    sharding=agent,
                ),
            ),
            states={
                **states,
                **(
                    {
                        name: current[name]
                        for name in regime.simulation.current_iid_draw_plan.state_inputs
                    }
                    if regime.simulation.current_iid_draw_plan is not None
                    else {}
                ),
            },
            discrete_actions=_shared_tree(tree=base.discrete_actions, devices=devices),
            continuous_actions=_shared_tree(
                tree=base.continuous_actions, devices=devices
            ),
            taste_keys={"taste_shock_key": decision_key}
            if regime.has_taste_shocks
            else {},
            next_values=_shared_tree(tree=decision_values, devices=devices),
            references=_shared_tree(tree=references, devices=devices),
            params=params,
            period=period_value,
            age=age,
        )
        prepared_outputs = _prepare_program(
            runtime=runtime,
            program=regime.simulation.programs.forward_decision[period],
            arguments=arguments,
            period=period,
            n_agents=n_agents,
            widths=widths,
            family="decision",
            regime_name=name,
            profiles=profiles,
            wave=wave,
            feeds_forward=regime.simulation.current_iid_draw_plan is not None,
        )
        indices = cast("tuple[jax.ShapeDtypeStruct, ...]", prepared_outputs)[0]
        if wave is None and _reads_egm_policy_first(
            regime=regime, sim_policy=policy, action_names=base.action_names
        ):
            # Policy-first runs its read before the grid argmax, which still
            # runs whenever some agent's read is rejected; both are profiled.
            # Containers mirror `_read_egm_policy_first`'s operands, so dispatch
            # finds this executable under the same producer key.
            policy_first_arguments = {
                "sim_policy": jax.tree.map(
                    partial(_abstract_policy_leaf, devices=devices), policy
                ),
                "states": MappingProxyType(
                    dict(_shared_tree(tree=current, devices=devices))
                ),
                "canonical_states": MappingProxyType(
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
                "referenced_value_kwargs": MappingProxyType(
                    dict(_shared_tree(tree=references, devices=devices))
                ),
            }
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
                arguments=MappingProxyType(policy_first_arguments),
            )
        if regime.simulation.current_iid_draw_plan is not None:
            current_shocks = cast(
                "tuple[Mapping[str, jax.ShapeDtypeStruct], ...]", prepared_outputs
            )[2]
        if not states and indices.ndim == 0:
            indices = jax.ShapeDtypeStruct((n_agents,), indices.dtype, sharding=agent)
        decoder_arguments = MappingProxyType(
            {
                "flat_indices": _placed_abstract(
                    leaf=indices, sharding=agent if indices.ndim else shared
                ),
                "grids": _shared_tree(tree=base.actions, devices=devices),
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
            actions = decoded.executable.out_info
        else:
            actions = cast(
                "Mapping[ActionName, ShapeDtypePytree]",
                runtime.operations.lower_abstract(
                    function=_lookup_values_from_indices,
                    arguments=decoder_arguments,
                    agent_arg_names=agent_arg_names,
                    devices=devices,
                    wave=wave,
                    label=f"{name} action decoder (period {period})",
                ),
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
                        (f"next_{state}" in plan.lotteries)
                        and (
                            plan.lotteries[f"next_{state}"].node_annotation
                            == "DiscreteState"
                            or (
                                state in base_spaces[target].states
                                and np.issubdtype(
                                    base_spaces[target].states[state].dtype, np.integer
                                )
                            )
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
                {
                    key: _placed_abstract(leaf=nodes, sharding=shared)
                    for key, nodes in process_node_arguments(
                        regime=regime, regimes=regimes, base_spaces=base_spaces
                    ).items()
                }
                if family == "transition"
                else None
            ),
            actions=actions,
            keys=keys,
            period=period_value,
            age=age,
            params=params,
        )
        _prepare_program(
            runtime=runtime,
            program=program,
            arguments=arguments,
            period=period,
            n_agents=n_agents,
            widths=widths,
            family=family,
            regime_name=name,
            profiles=profiles,
            wave=wave,
        )
    return MappingProxyType(profiles)


def _profile_external_replay(
    *,
    runtime: SimulationRuntime,
    regime: Regime,
    period: int,
    replay_reader: PreparedReplayReader,
    action_names: tuple[ActionName, ...],
    action_dtypes: tuple[tuple[ActionName, str], ...],
    states: Mapping[str, jax.ShapeDtypeStruct],
    canonical_states: Mapping[str, jax.ShapeDtypeStruct],
    actions: Mapping[ActionName, jax.ShapeDtypeStruct],
    next_values: Mapping[RegimeName, ShapeDtypePytree],
    flat_params: ShapeDtypePytree,
    params: ShapeDtypePytree,
    age: jax.ShapeDtypeStruct,
    references: ShapeDtypePytree,
    n_agents: int,
    agent: jax.sharding.Sharding,
    devices: tuple[jax.Device, ...],
    n_combinations: int,
    ordinary_key: jax.ShapeDtypeStruct,
    current_iid_override_schema: CurrentIIDOverrideSchema = (),
) -> ForwardProgramProfile:
    """Profile an external route's reader and its canonical scoring, as dispatched.

    The reader is built from the preflighted snapshot it runs from; its decision
    and the engine's scoring of it are one producer over abstract agent operands.
    """
    # The dispatch module imports the complete chunk-profile constructor.
    from _lcm.simulation.simulate import external_replay_operation  # noqa: PLC0415

    route = replay_reader.route
    reader = route.build_reader(
        snapshot=replay_reader.snapshot, context=replay_reader.context
    )
    arguments: dict[str, ShapeDtypePytree] = {
        "states": MappingProxyType(dict(states)),
        "canonical_states": MappingProxyType(dict(canonical_states)),
        "fallback_actions": MappingProxyType(dict(actions)),
        "next_regime_to_V_arr": next_values,
        "flat_params": flat_params,
        "regime_params": params,
        "age": age,
        "in_regime": jax.ShapeDtypeStruct((n_agents,), jnp.bool_, sharding=agent),
        "referenced_value_kwargs": references,
    }
    if regime.has_taste_shocks:
        arguments["taste_shock_noise"] = jax.ShapeDtypeStruct(
            (n_agents, n_combinations), canonical_float_dtype(), sharding=agent
        )
    plan = regime.simulation.current_iid_draw_plan
    if plan is not None:
        arguments["current_iid_keys"] = _current_iid_key_descriptors(
            plan=plan, n_agents=n_agents, ordinary_key=ordinary_key, agent=agent
        )
        arguments["current_iid_overrides"] = current_iid_override_prototype(
            schema=current_iid_override_schema,
            names=plan.physical_names,
            n_agents=n_agents,
            sharding=agent,
        )
    producer = runtime.operations.prepare_producer(
        function=external_replay_operation(
            reader=reader,
            reads_inputs=bool(getattr(route, "reads_replay_inputs", False)),
            regime=regime,
            period=period,
            action_names=action_names,
            action_dtypes=action_dtypes,
        ),
        arguments=arguments,
        devices=devices,
    )
    return ForwardProgramProfile(
        executable=producer.executable,
        memory=producer.memory,
        arguments=MappingProxyType(arguments),
    )


def _current_iid_key_descriptors(
    *,
    plan: CurrentIIDDrawPlan,
    n_agents: int,
    ordinary_key: jax.ShapeDtypeStruct,
    agent: jax.sharding.Sharding,
) -> dict[str, jax.ShapeDtypeStruct]:
    """Per-agent key descriptors of the current shocks, as grid decisions take them."""
    return {
        name: jax.ShapeDtypeStruct(
            (n_agents, *scalar_draw_axis(dtype=ordinary_key.dtype)),
            ordinary_key.dtype,
            sharding=agent,
        )
        for name in plan.physical_names
    }


def _external_current_shocks(
    *,
    regime: Regime,
    states: Mapping[str, jax.ShapeDtypeStruct],
    flat_params: ShapeDtypePytree,
    age: jax.ShapeDtypeStruct,
    n_agents: int,
    ordinary_key: jax.ShapeDtypeStruct,
    agent: jax.sharding.Sharding,
    current_iid_override_schema: CurrentIIDOverrideSchema,
) -> Mapping[str, jax.ShapeDtypeStruct]:
    """Shapes of an external route's realised current shocks, per agent."""
    # The dispatch module imports the complete chunk-profile constructor.
    from _lcm.simulation.simulate import realise_current_shocks  # noqa: PLC0415

    plan = cast("CurrentIIDDrawPlan", regime.simulation.current_iid_draw_plan)
    physical, _ = jax.eval_shape(
        lambda keys, params, inputs, overrides, age_value: realise_current_shocks(
            plan=plan,
            keys=keys,
            group_params=params,
            state_inputs=inputs,
            overrides=overrides,
            period=jnp.zeros((), jnp.int32),
            age=age_value,
        ),
        _current_iid_key_descriptors(
            plan=plan, n_agents=n_agents, ordinary_key=ordinary_key, agent=agent
        ),
        {
            name: cast("Mapping[str, ShapeDtypePytree]", flat_params).get(name, {})
            for name in plan.bindings
        },
        {name: states[name] for name in plan.state_inputs},
        current_iid_override_prototype(
            schema=current_iid_override_schema,
            names=plan.physical_names,
            n_agents=n_agents,
            sharding=agent,
        ),
        age,
    )
    return MappingProxyType(
        {
            name: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=agent)
            for name, leaf in physical.items()
        }
    )


def _profile_finite_decision(
    *,
    runtime: SimulationRuntime,
    regime: Regime,
    name: str,
    profiles: dict[str, ForwardProgramProfile],
    wave: CompilationWave | None,
    period: int,
    n_agents: int,
    widths: Mapping[str, int],
    policy: SimulationPolicy | None,
    states: Mapping[str, jax.ShapeDtypeStruct],
    canonical_states: Mapping[str, jax.ShapeDtypeStruct],
    params: Mapping[QualifiedName, ShapeDtypePytree],
    age: jax.ShapeDtypeStruct,
    next_values: Mapping[RegimeName, ShapeDtypePytree],
    references: Mapping[ReferenceName, ShapeDtypePytree],
) -> ShapeDtypePytree:
    """Use actual payload metadata and the preparation stage's bank schema.

    Returns:
        The ranking stage's output descriptors.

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
    bank = _prepare_program(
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
        profiles=profiles,
        wave=wave,
        feeds_forward=True,
    )
    return _prepare_program(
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
        profiles=profiles,
        wave=wave,
        feeds_forward=True,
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
    arguments: Mapping[ReferenceName, PytreeValue | ShapeDtypePytree],
    period: int,
    n_agents: int,
    widths: Mapping[str, int],
    family: str,
    regime_name: RegimeName,
    profiles: dict[str, ForwardProgramProfile],
    wave: CompilationWave | None,
    feeds_forward: bool = False,
) -> ShapeDtypePytree:
    """Compile a forward program here, or lower it into `wave`.

    A compiled program's profile is stored in `profiles` under `family`. A lowered
    one is named in the wave's logs and error notes by regime, family, period and
    widths. When a later program of the unit reads this one's outputs unplaced,
    the caller sets `feeds_forward`: the wave then waits for the compile, so the
    descriptors carry the compiler's shardings, as the ordered walk sees them.

    Returns:
        The program's output descriptors.

    """
    if wave is None:
        profile = _profile_program(
            runtime=runtime,
            program=program,
            arguments=arguments,
            period=period,
            n_agents=n_agents,
            widths=widths,
        )
        profiles[family] = profile
        return profile.executable.out_info
    concrete_widths = _concrete_widths(
        program=program, n_agents=n_agents, widths=widths
    )
    return runtime.lower_abstract(
        program=program,
        arguments=arguments,
        period=period,
        n_agents=n_agents,
        widths=concrete_widths,
        wave=wave,
        label=(f"{regime_name} {family} (period {period}, widths={concrete_widths!r})"),
        wait=feeds_forward,
    )


def _profile_program(
    *,
    runtime: SimulationRuntime,
    program: CoreProgram,
    arguments: Mapping[ReferenceName, PytreeValue | ShapeDtypePytree],
    period: int,
    n_agents: int,
    widths: Mapping[str, int],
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
        # Preparation refused any argument leaf that is not a shape descriptor.
        arguments=MappingProxyType(
            dict(cast("Mapping[ReferenceName, ShapeDtypePytree]", arguments))
        ),
        memory=compiled.memory,
    )


def _concrete_widths(
    *, program: CoreProgram, n_agents: int, widths: Mapping[str, int]
) -> dict[str, int]:
    """Clamp the chunk's widths to each declared axis at this agent extent."""
    return {
        axis.name: min(
            widths.get(axis.name, n_agents if axis.name == "agent" else axis.extent),
            n_agents if axis.name == "agent" else axis.extent,
        )
        for axis in program.requirements.axes
        if axis.name != "agent" or n_agents > 1
    }


def _stochastic_keys(
    *, regime: Regime, key: jax.ShapeDtypeStruct
) -> Mapping[str, jax.ShapeDtypeStruct]:
    """Use the same canonical stochastic transition key names as runtime."""
    names = sorted(
        qname_from_tree_path((target, name))
        for target, bundle in regime.simulation.transitions.items()
        for name in bundle
        if regime.simulation.transition_plans[target].is_lottery(name)
    )
    return {f"key_{name}": key for name in names}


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
    tree: Mapping[
        str,
        PytreeValue
        | ShapeDtypePytree
        | jax.ShapeDtypeStruct
        | Mapping[str, jax.Array | jax.ShapeDtypeStruct],
    ],
    devices: tuple[jax.Device, ...],
) -> Mapping[str, ShapeDtypePytree]:
    """Project actual retained metadata to the same shared destination layout."""
    return jax.tree.map(partial(_shared_leaf, devices=devices), tree)


def _placed_abstract(
    *, leaf: jax.Array | jax.ShapeDtypeStruct, sharding: jax.sharding.Sharding
) -> jax.ShapeDtypeStruct:
    """Keep shape, dtype and weak type while declaring the required placement."""
    return jax.ShapeDtypeStruct(
        leaf.shape, leaf.dtype, sharding=sharding, weak_type=leaf.weak_type
    )
