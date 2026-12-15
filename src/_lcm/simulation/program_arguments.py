"""Metadata-only call bindings shared by forward dispatch and profiling."""

from typing import cast

import jax
import numpy as np

from _lcm.current_iid import (
    CURRENT_IID_ARGUMENT,
    CURRENT_IID_KEYS_ARGUMENT,
    CURRENT_IID_OVERRIDES_ARGUMENT,
)
from _lcm.engine import Regime, StateActionSpace
from _lcm.execution.core_program import CoreProgram
from _lcm.processes.base import _ContinuousStochasticProcess
from _lcm.shock_overrides import CurrentIIDOverride
from _lcm.simulation.operand_placement import AgentArgumentNames
from _lcm.typing import PRNGKeyND, PytreeValue, QualifiedName, ShapeDtypePytree
from lcm.typing import (
    BoolND,
    ContinuousState,
    DiscreteState,
    ReferenceName,
    ScalarFloat,
    ScalarInt,
    StateName,
)

ACTIVE_AGENTS_ARGUMENT = "_lcm_active_agents"


def declares_active_agents(*, program: CoreProgram) -> bool:
    """Whether a decision program declares the active-agent mask operand."""
    builder = program.argument_builder
    return (
        isinstance(builder, AgentArgumentNames)
        and ACTIVE_AGENTS_ARGUMENT in builder.agent_arg_names
    )


def decision_arguments(
    *,
    current_iid: frozendict[ReferenceName, PytreeValue | ShapeDtypePytree] = frozendict(
        {}
    ),
    states: frozendict[StateName, PytreeValue | ShapeDtypePytree],
    discrete_actions: frozendict[ReferenceName, PytreeValue | ShapeDtypePytree],
    continuous_actions: frozendict[ReferenceName, PytreeValue | ShapeDtypePytree],
    taste_keys: frozendict[ReferenceName, PRNGKeyND | jax.ShapeDtypeStruct],
    next_values: PytreeValue | ShapeDtypePytree,
    references: frozendict[ReferenceName, PytreeValue | ShapeDtypePytree],
    params: frozendict[QualifiedName, PytreeValue | ShapeDtypePytree],
    period: PytreeValue | ShapeDtypePytree,
    age: PytreeValue | ShapeDtypePytree,
    active_agents: BoolND
    | np.ndarray[tuple[int], np.dtype[np.bool_]]
    | jax.ShapeDtypeStruct
    | None = None,
) -> frozendict[ReferenceName, PytreeValue | ShapeDtypePytree]:
    """Preserve the decision call's existing last-writer precedence exactly."""
    return frozendict(
        {
            **states,
            **discrete_actions,
            **continuous_actions,
            **taste_keys,
            **current_iid,
            "next_regime_to_V_arr": next_values,
            **references,
            **params,
            "period": period,
            "age": age,
            **(
                {ACTIVE_AGENTS_ARGUMENT: active_agents}
                if active_agents is not None
                else {}
            ),
        }
    )


def current_iid_arguments(
    *,
    regime: Regime,
    flat_params: frozendict[str, PytreeValue | ShapeDtypePytree],
    keys: frozendict[str, PRNGKeyND | jax.ShapeDtypeStruct],
    overrides: frozendict[str, CurrentIIDOverride] = frozendict({}),
) -> frozendict[ReferenceName, PytreeValue | ShapeDtypePytree]:
    """Use the same group/key operands for forward profiling and dispatch."""
    plan = regime.simulation.current_iid_draw_plan
    if plan is None:
        return frozendict({})
    return cast(  # noqa: IMM008 - a frozendict display of key, override and parameter mappings; ty cannot widen their value types to the pytree union
        "frozendict[ReferenceName, PytreeValue | ShapeDtypePytree]",
        frozendict(
            {
                CURRENT_IID_KEYS_ARGUMENT: keys,
                CURRENT_IID_OVERRIDES_ARGUMENT: overrides,
                CURRENT_IID_ARGUMENT: frozendict(
                    {
                        name: flat_params.get(name, frozendict())
                        for name in plan.group_order
                    }
                ),
            }
        ),
    )


def process_node_arguments(
    *,
    regime: Regime,
    regimes: frozendict[str, Regime],
    base_spaces: frozendict[str, StateActionSpace],
) -> frozendict[ReferenceName, ContinuousState | DiscreteState]:
    """Supply resolved solve axes only for this source's node-draw targets."""
    return frozendict(
        {
            f"nodes_{target}__next_{state}": nodes
            for target in regime.simulation.transition_plans
            for state, nodes in base_spaces[target].states.items()
            if isinstance(
                process := regimes[target].simulation.grids[state],
                _ContinuousStochasticProcess,
            )
            and process.simulated_draws == "nodes"
        }
    )


def transition_arguments(
    *,
    current_shocks: frozendict[
        ReferenceName, PytreeValue | ShapeDtypePytree
    ] = frozendict({}),
    states: frozendict[StateName, PytreeValue | ShapeDtypePytree],
    carried: frozendict[StateName, PytreeValue | ShapeDtypePytree],
    actions: frozendict[ReferenceName, PytreeValue | ShapeDtypePytree],
    keys: frozendict[ReferenceName, PytreeValue | ShapeDtypePytree],
    period: PytreeValue | ShapeDtypePytree,
    age: PytreeValue | ShapeDtypePytree,
    params: frozendict[QualifiedName, PytreeValue | ShapeDtypePytree],
    process_nodes: frozendict[ReferenceName, PytreeValue | ShapeDtypePytree]
    | None = None,
) -> frozendict[ReferenceName, PytreeValue | ShapeDtypePytree]:
    """Preserve the state/route call's existing last-writer parameter precedence."""
    return frozendict(
        {
            **states,
            **carried,
            **current_shocks,
            **({} if process_nodes is None else process_nodes),
            **actions,
            **keys,
            "period": period,
            "age": age,
            **params,
        }
    )


def policy_prepare_arguments(
    *,
    payload: PytreeValue | ShapeDtypePytree,
    states: frozendict[StateName, PytreeValue]
    | frozendict[StateName, ShapeDtypePytree],
    params: frozendict[QualifiedName, PytreeValue]
    | frozendict[QualifiedName, ShapeDtypePytree],
    age: ScalarFloat | ScalarInt | jax.ShapeDtypeStruct,
) -> frozendict[ReferenceName, PytreeValue | ShapeDtypePytree]:
    """Bind the dynamic published bank to its declared reconstruction inputs."""
    return frozendict(
        {
            "payload": payload,
            # A copy of a concrete or an abstract mapping is that same kind of tree.
            "states": cast("PytreeValue | ShapeDtypePytree", frozendict(states)),
            "params": params,
            "age": age,
        }
    )


def policy_rank_arguments(
    *,
    payload: PytreeValue | ShapeDtypePytree,
    bank: PytreeValue | ShapeDtypePytree,
    canonical_states: frozendict[StateName, PytreeValue]
    | frozendict[StateName, ShapeDtypePytree],
    params: frozendict[QualifiedName, PytreeValue]
    | frozendict[QualifiedName, ShapeDtypePytree],
    age: PytreeValue | ShapeDtypePytree,
    next_values: PytreeValue | ShapeDtypePytree,
    references: frozendict[ReferenceName, PytreeValue | ShapeDtypePytree],
) -> frozendict[ReferenceName, PytreeValue | ShapeDtypePytree]:
    """Bind canonical ranking with the dispatch's final reference precedence."""
    return frozendict(
        {
            "payload": payload,
            "bank": bank,
            "canonical_states": cast(
                "PytreeValue | ShapeDtypePytree", frozendict(canonical_states)
            ),
            "params": params,
            "age": age,
            "next_regime_to_V_arr": next_values,
            **references,
        }
    )


def gate_fold_arguments(
    *,
    edge_values: PytreeValue | ShapeDtypePytree,
    flat_params: PytreeValue | ShapeDtypePytree,
    fold_age: PytreeValue | ShapeDtypePytree,
) -> frozendict[ReferenceName, PytreeValue | ShapeDtypePytree]:
    """Bind the raw addressed inputs of a gated-continuation fold."""
    return frozendict(
        {
            "edge_values": edge_values,
            "flat_params": flat_params,
            "fold_age": fold_age,
        }
    )


def gate_route_arguments(
    *,
    edge_values: PytreeValue | ShapeDtypePytree,
    next_states: PytreeValue | ShapeDtypePytree,
    new_agent_regime_ids: PytreeValue | ShapeDtypePytree,
    agents_in_regime: PytreeValue | ShapeDtypePytree,
    flat_params: PytreeValue | ShapeDtypePytree,
    own_member: PytreeValue | ShapeDtypePytree,
    new_own_member: PytreeValue | ShapeDtypePytree,
    fold_age: PytreeValue | ShapeDtypePytree,
) -> frozendict[ReferenceName, PytreeValue | ShapeDtypePytree]:
    """Bind realized-state gate operands and the current carrier."""
    return frozendict(
        {
            "edge_values": edge_values,
            "next_states": next_states,
            "new_agent_regime_ids": new_agent_regime_ids,
            "agents_in_regime": agents_in_regime,
            "flat_params": flat_params,
            "own_member": own_member,
            "new_own_member": new_own_member,
            "fold_age": fold_age,
        }
    )
