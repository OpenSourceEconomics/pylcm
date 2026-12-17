"""What every rule shares: names, decisions, conditions and the graph-rule interface."""

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from _lcm.bellman_compiler.ir.graph import BellmanIR, LoweringHooks
from _lcm.bellman_compiler.ir.params import FlatParamsView

type RuleName = Literal[
    "scopes",
    "declared_scopes",
    "additive_split",
    "split_reads",
    "early_expectation",
    "elimination_order",
    "stay_switch_split",
    "shared_draws",
    "target_mixing",
]

ALL_RULES: tuple[RuleName, ...] = (
    "scopes",
    "declared_scopes",
    "additive_split",
    "split_reads",
    "early_expectation",
    "elimination_order",
    "stay_switch_split",
    "shared_draws",
    "target_mixing",
)


@dataclass(frozen=True)
class Decision:
    """What a rule decided for one regime and period group."""

    rule: str
    """The rule."""

    status: Literal["applied", "refused", "disabled", "not used"]
    """Whether the rule applied."""

    detail: str
    """Why, and what it changed."""


class IllegalOverrideError(Exception):
    """An override asks for a rewrite whose conditions do not hold."""


@dataclass(frozen=True, kw_only=True)
class GraphTarget:
    """What a graph rule reads and rewrites: one IR, and the rules enabled for it."""

    ir: BellmanIR
    enabled: frozenset[RuleName]
    flat: FlatParamsView
    """The model's parameters (rules that trace factors read them)."""


@runtime_checkable
class Check[T](Protocol):
    """A condition's predicate on a rule's match: empty if it holds, else why not."""

    def __call__(self, *, target: T) -> str: ...


# A graph rule's result: the rewritten IR and what the rule decided.
type Rewritten = tuple[BellmanIR, tuple[Decision, ...]]


@runtime_checkable
class Rewrite(Protocol):
    """Return the target's IR rewritten (a new value) and say what changed."""

    def __call__(self, *, target: GraphTarget) -> Rewritten: ...


@dataclass(frozen=True)
class Condition[T]:
    """A named condition under which a rule's rewrite is exact."""

    name: str
    check: Check[T]


def first_failure[T](*, conditions: tuple[Condition[T], ...], target: T) -> str:
    """Return the reason of the first condition `target` fails, or an empty string."""
    for c in conditions:
        reason = c.check(target=target)
        if reason:
            return reason
    return ""


@dataclass(frozen=True, kw_only=True)
class GraphRule:
    """A rewrite of the factor graph: an identity under its conditions.

    `run` applies it when enabled and every condition holds (in order; the first that
    fails refuses it, with its reason), and otherwise builds the baseline it replaces.
    Either way it returns a new IR and leaves the target's unchanged.
    """

    name: RuleName
    statement: str
    """The identity, as the rule table states it."""

    rewrite: Rewrite
    off: Rewrite
    """The baseline when the rule is disabled."""

    conditions: tuple[Condition[GraphTarget], ...] = ()

    def run(self, *, target: GraphTarget) -> Rewritten:
        """Apply the rule, or its baseline, to `target`; return the IR and decisions."""
        if self.name not in target.enabled:
            return self.off(target=target)
        reason = first_failure(conditions=self.conditions, target=target)
        if reason:
            return target.ir, (Decision(self.name, "refused", reason),)
        return self.rewrite(target=target)


def hooks_of(ir: BellmanIR) -> LoweringHooks:
    """Return the front end's hooks; every lowered IR has them."""
    if ir.hooks is None:
        msg = f"{ir.regime}: the IR has no front-end hooks"
        raise RuntimeError(msg)
    return ir.hooks
