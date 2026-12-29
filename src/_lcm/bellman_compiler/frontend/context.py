"""What the front end reads of a model: its regimes, targets and parameters."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import jax.numpy as jnp

from _lcm.bellman_compiler.ir.graph import (
    VarName,
)
from _lcm.bellman_compiler.ir.params import FlatParamsView
from _lcm.certainty_equivalent import CertaintyEquivalent
from _lcm.current_iid import CurrentIIDPlan
from _lcm.grids import Grid
from _lcm.typing import (
    ArgumentTree,
    ParamsLeaf,
    QualifiedName,
    ReadOnlyHostArray,
    ReferenceName,
)
from lcm import Regime
from lcm.regime import ActionEntry, FunctionEntry, StateEntry, StateTransitionEntry
from lcm.shocks import Discrete
from lcm.typing import (
    FloatND,
    FunctionName,
    RegimeName,
    ValueND,
)

# The draw over the rows of the current shocks' joint support.
CURRENT_DRAW = "shocks~"

# A regime function as pylcm finalized it, called with keyword arguments.
type Function = Callable[..., ArgumentTree]

# What a user regime declares for a state, action, law or function.
type Declaration = StateEntry | StateTransitionEntry | ActionEntry | FunctionEntry


@runtime_checkable
class Coordinates(Protocol):
    """A grid or process locating a value between its nodes, as GridSearch reads."""

    def get_coordinate(self, value: FloatND) -> FloatND:
        """Return the generalized coordinate of `value` on the nodes."""
        ...


class NotRepresentable(Exception):  # noqa: N818 - a reason, raised and reported
    """The regime contains a construct the IR cannot represent."""


@dataclass(frozen=True, kw_only=True)
class TargetContext:
    """A target regime as the source reads it, in the next period."""

    state_names: tuple[VarName, ...]
    grids: frozendict[VarName, ReadOnlyHostArray]
    """The state grids' points in the next period."""

    grid_objects: frozendict[VarName, Grid]
    """The state grids in the next period, as pylcm interpolates on them."""

    members: tuple[str, ...] = ("self",)
    """The target's members: its value has a trailing axis over them."""

    entries: frozenset[FunctionName] = frozenset()
    """The laws `next_<state>` that set a process state to a declared value.

    Each names one physical value instead of drawing the state from its process.
    V' is read at that value by interpolation on the process's nodes, NaN off
    their range. Its weight function `weight_<target>__next_<state>` is that
    interpolation's basis, no lottery.
    """


@dataclass(frozen=True, kw_only=True)
class ModelContext:
    """What the front end reads of one regime and period group, and of its targets."""

    regime: RegimeName
    user: Regime

    functions: frozendict[FunctionName, Function]
    """pylcm's finalized functions, resolved to the group's first period."""

    constraints: frozendict[FunctionName, Function]

    lottery_order: frozendict[RegimeName, tuple[str, ...]]
    """Lottery axes of each transition plan."""

    transitions: frozendict[RegimeName, frozendict[FunctionName, Function]]
    """Per target: the laws of motion, or a weight function per lottery."""

    regime_transition_probs: Callable[..., frozendict[RegimeName, FloatND]] | None
    """pylcm's regime transition probabilities; None for a terminal regime."""

    current_plan: CurrentIIDPlan | None
    """The current shocks' plan in the group's first period."""

    state_names: tuple[VarName, ...]
    action_names: tuple[VarName, ...]

    grids: frozendict[VarName, ReadOnlyHostArray]
    """The regime's state and action grids in the group's first period."""

    fixed: frozendict[QualifiedName, ParamsLeaf]
    """The regime's and its edges' fixed parameters."""

    terminal: bool
    targets: frozendict[RegimeName, TargetContext]

    flat: FlatParamsView
    """Every regime's flat parameters (shapes and keys matter, not values)."""

    ages: ValueND
    """The age of every period."""

    aggregator: Callable[..., FloatND] | None
    """The model's Koopmans aggregator, as the user wrote it."""

    certainty_equivalent: CertaintyEquivalent | None

    @property
    def runtime_keys(self) -> frozendict[QualifiedName, ParamsLeaf]:
        """Return the regime's runtime parameters."""
        return self.flat.get(self.regime, frozendict())

    def input_dtype(self, name: ReferenceName) -> jnp.dtype | None:
        """Return the dtype pylcm hands a function for a time or shock input.

        None for any other name.
        """
        if name == "period":
            return jnp.dtype(jnp.int32)
        if name == "age":
            # whole years are integers
            return jnp.asarray(self.ages[0]).dtype
        if self.current_plan is None or name not in self.current_plan.physical_names:
            return None
        law = next(
            binding.group.shocks[name]
            for _, binding, _ in self.current_plan.bindings
            if name in binding.group.shocks
        )
        # a discrete shock is realised as its category's code
        return (
            jnp.dtype(jnp.int32)
            if isinstance(law, Discrete)
            else jnp.result_type(float)
        )
