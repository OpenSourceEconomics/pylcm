"""split_reads: a multilinear read of V' becomes one linear read per axis.

    pattern     V'(c_1(d), ..., c_k(d)), read by multilinear interpolation
    conditions  the certainty equivalent is linear: no transform comes before the sums
    rewrite     one linear read per interpolated axis, each after the sums that
                precede it (exact in real arithmetic)

Unlike the other graph rules it is chosen at lowering: the front end lowers the regime
once with the reads split and once with one joint read, as GridSearch, and the search
costs both. Under a nonlinear certainty equivalent no draw may be summed before the
transform, which needs V' at every node, so each target is read jointly.
"""

from collections.abc import Sequence

from _lcm.bellman_compiler.ir.graph import Factor
from _lcm.bellman_compiler.rules.base import (
    Condition,
    Decision,
    RuleName,
    first_failure,
)
from _lcm.certainty_equivalent import CertaintyEquivalent

NAME: RuleName = "split_reads"


def _linear_ce(*, target: CertaintyEquivalent | None) -> str:
    if target is None:
        return ""
    return (
        f"{type(target).__name__} transforms V' at every node before any sum: each "
        "target is read jointly, as GridSearch"
    )


CONDITIONS: tuple[Condition[CertaintyEquivalent | None], ...] = (
    Condition("linear_ce", _linear_ce),
)


def refusal(certainty_equivalent: CertaintyEquivalent | None) -> str:
    """Return why no read may be split under the regime's certainty equivalent."""
    return first_failure(conditions=CONDITIONS, target=certainty_equivalent)


def alternatives(
    *, enabled: frozenset[RuleName], certainty_equivalent: CertaintyEquivalent | None
) -> list[bool]:
    """Return the lowerings the search costs: split reads first, then joint ones."""
    if NAME in enabled and not refusal(certainty_equivalent):
        return [True, False]
    return [False]


def decide(
    *,
    reads: Sequence[Factor],
    split: bool,
    enabled: frozenset[RuleName],
    certainty_equivalent: CertaintyEquivalent | None,
) -> Decision:
    """Return the rule's decision for one lowering of a regime with off-grid reads."""
    laws = sorted(
        {b for f in reads for b in (f.bodies or ())}
        | {c[4] for f in reads for c in f.coords}
    )
    reason = refusal(certainty_equivalent)
    if split:
        status = "applied"
        why = "interpolated axes read one at a time, after the sums that precede them"
    else:
        status = (
            "disabled" if NAME not in enabled else "refused" if reason else "not used"
        )
        why = reason or "one joint read of all interpolated axes, as GridSearch"
    return Decision(NAME, status, f"{why}: " + ", ".join(laws))
