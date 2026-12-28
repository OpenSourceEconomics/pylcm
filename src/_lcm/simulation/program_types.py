"""The vocabulary forward simulation declares its programs in.

Separate from the builder so the canonical regime can publish a declaration
without the engine's low layers reaching the solver contract that builds one.

`output_roles` follows the same convention every solve program follows: the
declared tree is a pytree of the same structure as the body's own output, one
role leaf per output leaf, so the lowering path can check a lowered signature
against it. A body returning a nested mapping declares the same nesting, and the
role names what that position publishes.
"""

import dataclasses
import inspect
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from _lcm.execution.core_program import (
    CoreArguments,
    CoreBuildContext,
    CoreProgram,
    TiledOutputAxis,
)
from _lcm.execution.output_layout import OutputRoleTree
from _lcm.simulation.agent_groups import AgentGroupingRoute
from _lcm.simulation.output_types import tree_tuple
from _lcm.typing import ActionName, PytreeValue, RegimeName, StateOrActionName
from _lcm.utils.containers import key_by_names
from lcm.typing import ReferenceName

# Planner name of the per-agent axis every simulation program tiles.
AGENT_AXIS = "agent"

# Keyword each simulation program body accepts for the planner-bound tile width.
AGENT_WIDTH_KEYWORD = "__lcm_agent_width__"

# Graph key of the one program each simulation family publishes per period.
DECISION_PROGRAM = "simulate_decision"
TRANSITION_PROGRAM = "simulate_transition"
ROUTE_PROGRAM = "simulate_route"
GATE_FOLD_PROGRAM = "simulate_gate_fold"
GATE_ROUTE_PROGRAM = "simulate_gate_route"

# What one leaf of a simulation program's output publishes.
ACTION_INDEX = "action_index"
DECISION_VALUE = "decision_value"
# A continuous action the solver improved between the points of its grid; the role
# is this prefix and the action's name.
REFINED_ACTION_PREFIX = "refined_action:"
ACTION_VALUES = "action_values"
ACTION_FEASIBILITY = "action_feasibility"
FLOW_UTILITY = "flow_utility"
CONTINUATION_CE = "continuation_ce"
OBJECTIVE_PROFILE = "objective_profile"
CONDITIONAL_VALUE = "conditional_value"
CHOICE_PROBABILITIES = "choice_probabilities"
CONDITIONAL_ACTION_INDEX = "conditional_action_index"

# A decision publishes its index and value first.
_N_DECISION_LEAVES = 2

# What every policy-lookup program publishes after its own outputs: the kernel's
# parts over the action product.
ACTION_PARTS_ROLES = (ACTION_VALUES, ACTION_FEASIBILITY, FLOW_UTILITY, CONTINUATION_CE)
# The parts a policy lookup may keep: the kernel's parts, and the objective profile a
# `Decoupled` regime publishes beside them.
LOOKUP_PART_ROLES = (*ACTION_PARTS_ROLES, OBJECTIVE_PROFILE)
NEXT_STATE = "next_state"
REGIME_TRANSITION_PROB = "regime_transition_prob"
GATED_CONTINUATION = "gated_continuation"
GATED_NEXT_STATE = "gated_next_state"
GATED_REGIME_ID = "gated_regime_id"
GATED_ROLE = "gated_role"
GATED_ROUTE_MASK = "gated_route_mask"

# Agent count a declared tile axis carries until the lowering path rebinds it.
#
# The population is a runtime fact — it arrives with the initial conditions and
# is chunked per call — while the declaration is built once, at model build. The
# lowering path replaces the axis with the chunk width it lowers for, so this
# value never reaches a compiled program.
UNRESOLVED_AGENT_EXTENT = 1


@dataclasses.dataclass(frozen=True, kw_only=True)
class SimulationBuildContext(CoreBuildContext):
    """Complete dynamic arguments for one forward program invocation."""

    call_arguments: CoreArguments
    """Agent states, action operands, parameters, keys and addressed value reads."""


@runtime_checkable
class SimulationProgramExecutor(Protocol):
    """Dispatch a declared program against one population's live arguments."""

    def dispatch(
        self,
        *,
        program: CoreProgram,
        arguments: CoreArguments,
        period: int,
        n_agents: int,
    ) -> PytreeValue:
        """Select and invoke the executable for this argument signature."""
        ...


@dataclasses.dataclass(frozen=True, kw_only=True)
class _PerAgentFunction:
    """One simulation body at a single agent's state cell."""

    function: Callable[..., PytreeValue]
    """The body, taking one agent's states and actions as scalars."""

    agent_arg_names: tuple[ReferenceName, ...]
    """Arguments carrying a per-agent leading axis, which the tile splits."""

    output_roles: OutputRoleTree
    """Role tree of the same structure as the body's output, one role per leaf."""

    @property
    def arg_names(self) -> frozenset[ReferenceName]:
        """Every argument the body takes, per agent or shared."""
        return frozenset(inspect.signature(self.function).parameters)


@dataclasses.dataclass(frozen=True, kw_only=True)
class SimulationPrograms:
    """The programs one regime dispatches per period group."""

    decision: frozendict[int, CoreProgram]
    """Period to the selected decision: grid maximization or finite-bank ranking."""

    transition: frozendict[int, CoreProgram]
    """Period to the next-state program that period dispatches, over exactly the
    periods the regime publishes a law of motion for."""

    route: frozendict[int, CoreProgram]
    """Period to the regime-transition program that period dispatches; empty
    where the regime draws no successor, which is every terminal regime."""

    gate_fold: frozendict[int, CoreProgram] = dataclasses.field(
        default_factory=lambda: frozendict({})
    )
    """Period to the target-grid gated-continuation fold."""

    gate_route: frozendict[int, CoreProgram] = dataclasses.field(
        default_factory=lambda: frozendict({})
    )
    """Period to realized-state gate evaluation and fallback projection."""

    policy_prepare: frozendict[int, CoreProgram] = dataclasses.field(
        default_factory=lambda: frozendict({})
    )
    """Finite candidate reconstruction, before the host diagnostic."""

    policy_rank: frozendict[int, CoreProgram] = dataclasses.field(
        default_factory=lambda: frozendict({})
    )
    """Canonical ranking of the represented finite candidate bank."""

    type_local_decision: frozendict[int, CoreProgram] = dataclasses.field(
        default_factory=lambda: frozendict({})
    )
    """Period to the decision that reads each continuation carrying the blocked
    state through one code's block, without that axis; empty unless a blocked
    state is carried."""

    action_values: frozendict[int, CoreProgram] = dataclasses.field(
        default_factory=lambda: frozendict({})
    )
    """Period to the dense decision that also publishes, from the one kernel
    evaluation it maximizes over, the action values, their feasibility, the flow
    utility and the certainty-equivalent continuation, for policy lookup. A
    regime with taste shocks publishes, in place of the decision's pair, the
    smoothed maximum, the conditional values, the choice probabilities and the
    conditional continuous action. Empty for a regime with several
    members and without taste shocks.
    Compiled only when dispatched."""

    exit_full: frozendict[int, CoreProgram] = dataclasses.field(
        default_factory=lambda: frozendict({})
    )
    """Original occupants' Full choices and held current-period draw frames."""

    exit_participating: frozendict[int, CoreProgram] = dataclasses.field(
        default_factory=lambda: frozendict({})
    )
    """Final actors' Participating decisions after once-only routing/revelation."""

    grouping: AgentGroupingRoute | None = None
    """The invariant state forward simulation groups agents by, or `None`."""

    executor: SimulationProgramExecutor | None = None
    """Call-local lowering and dispatch owner, absent from model declarations."""

    @property
    def forward_decision(self) -> frozendict[int, CoreProgram]:
        """Return the decision forward simulation dispatches at each period.

        On the grouped route every agent of a dispatch holds one code of the
        grouping state, so the type-local decision replaces the ordinary one
        wherever it is declared.
        """
        if self.grouping is None or not self.type_local_decision:
            return self.decision
        return frozendict({**self.decision, **self.type_local_decision})


def split_refined_actions[Leaf](
    *, outputs: tuple[Leaf, ...], program: CoreProgram
) -> tuple[tuple[Leaf, ...], frozendict[ActionName, Leaf]]:
    """Separate the refined continuous actions from a decision's other outputs.

    They follow the decision's index and value. Without them, `outputs` comes back
    unchanged beside an empty mapping.
    """
    names = tuple(
        role.removeprefix(REFINED_ACTION_PREFIX)
        for role in tree_tuple(program.output_roles)
        if isinstance(role, str) and role.startswith(REFINED_ACTION_PREFIX)
    )
    stop = _N_DECISION_LEAVES + len(names)
    return (
        (*outputs[:_N_DECISION_LEAVES], *outputs[stop:]),
        key_by_names(names=names, values=outputs[_N_DECISION_LEAVES:stop]),
    )


def transition_output_roles(
    *,
    target_next_state_names: frozendict[RegimeName, tuple[str, ...]],
) -> frozendict[RegimeName, frozendict[str, str]]:
    """Declare the role of every leaf a law-of-motion body publishes.

    The body returns one inner mapping per target regime, keyed by the next-state
    name that target carries, so the role tree carries the same two levels.
    """
    return frozendict(
        {
            target: frozendict.fromkeys(next_state_names, NEXT_STATE)
            for target, next_state_names in target_next_state_names.items()
        }
    )


def route_output_roles(
    *, target_regime_names: tuple[RegimeName, ...]
) -> frozendict[RegimeName, str]:
    """Declare the role of every leaf a regime-transition body publishes.

    The body returns one probability per regime it can draw, as an immutable
    mapping whose key order is part of its pytree identity, so the role tree
    repeats that order.
    """
    return frozendict(dict.fromkeys(target_regime_names, REGIME_TRANSITION_PROB))


def agent_axis(*, state_names: tuple[StateOrActionName, ...]) -> TiledOutputAxis:
    """Declare the per-agent axis a simulation program tiles."""
    return TiledOutputAxis(
        name=AGENT_AXIS,
        state_names=state_names,
        extent=UNRESOLVED_AGENT_EXTENT,
        width_keyword=AGENT_WIDTH_KEYWORD,
    )
