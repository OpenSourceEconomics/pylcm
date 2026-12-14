"""early_expectation: draws are summed one at a time, inside the expectation.

    pattern     sum[over d1, d2, ...](prod of weights * V')
    conditions  the certainty equivalent is linear: no transform comes before the sums
    rewrite     sum[over d1](... sum[over d2](...)): each sum carries only the tables
                that read its draw, the cheapest next

The expectation is a sum of products, so it distributes like a contraction. A
nonlinear certainty equivalent transforms V' at every node before anything is summed:
every target's nodes then meet in one lottery step. The rewrite is always profitable,
so the rule offers it alone; disabled, each block sums all its draws in one
contraction.
"""

from collections.abc import Sequence

from _lcm.bellman_compiler.ir.graph import BellmanIR
from _lcm.bellman_compiler.rules.base import (
    Condition,
    Decision,
    RuleName,
    first_failure,
)

NAME: RuleName = "early_expectation"


def _linear_ce(*, target: BellmanIR) -> str:
    lottery = target.lottery
    if lottery is None or not target.blocks:
        return ""
    return f"{type(lottery.ce).__name__}: the transform comes before any sum"


CONDITIONS: tuple[Condition[BellmanIR], ...] = (Condition("linear_ce", _linear_ce),)


def refusal(ir: BellmanIR) -> str:
    """Return why no draw may be summed early in `ir`, or an empty string."""
    return first_failure(conditions=CONDITIONS, target=ir)


def applies(*, ir: BellmanIR, enabled: frozenset[RuleName]) -> bool:
    """Return whether the plan sums draws one at a time."""
    return NAME in enabled and not refusal(ir)


def decide(*, early: bool, notes: Sequence[str]) -> Decision:
    """Return the rule's decision for a plan whose expectation it may have split."""
    if early:
        return Decision(
            NAME,
            "applied",
            "draws summed one at a time, inside every max: " + "; ".join(notes),
        )
    return Decision(
        NAME, "disabled", "each block sums all its draws in one contraction"
    )
