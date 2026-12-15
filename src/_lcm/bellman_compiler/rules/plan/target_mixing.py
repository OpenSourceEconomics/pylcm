"""target_mixing: targets that share their expectation are mixed before it.

    pattern     P_a E[x_a] + P_b E[x_b]   (targets a, b summing the same draws)
    conditions  shared_draws and early_expectation applied; a partner; shared tables;
                one own table each
    rewrite     E[P_a x_a + P_b x_b]: the shared expectation runs once

The rest of the expectation is linear in each target's own table and reduces only
draws, never the states and actions the regime probabilities depend on, so the
identity holds. It is not always profitable: mixing many targets whose regime
probabilities depend on different states can make the shared expectation larger than
the separate ones. So the rule offers both plans and the cost model picks.
"""

from dataclasses import dataclass

from _lcm.bellman_compiler.ir.graph import BellmanIR, FactorId, VarName
from _lcm.bellman_compiler.rules import shared_table_id, table_axes
from _lcm.bellman_compiler.rules.base import (
    Condition,
    Decision,
    RuleName,
    first_failure,
)
from lcm.typing import RegimeName

NAME: RuleName = "target_mixing"

# Each mixed target: its name, its own tables and the draws only they carry.
type Part = tuple[RegimeName, tuple[FactorId, ...], tuple[VarName, ...]]

# Per target: the common tables, and every mixed target's part.
type MixingGroups = frozendict[
    RegimeName, tuple[tuple[FactorId, ...], tuple[Part, ...]]
]


@dataclass(frozen=True, kw_only=True)
class MixCandidate:
    """Targets that sum the same draws, with the tables each block builds."""

    ir: BellmanIR
    blocks: tuple[RegimeName, ...]
    tables: frozendict[RegimeName, tuple[FactorId, ...]]
    """Each target's weights and reads, by the table ids `shared_table_id` gives."""

    @property
    def common(self) -> tuple[FactorId, ...]:
        """Return the tables every target reads (in the first target's order)."""
        first = self.tables[self.blocks[0]]
        return tuple(t for t in first if all(t in self.tables[b] for b in self.blocks))


def _parts(c: MixCandidate) -> tuple[Part, ...] | None:
    """Return each target's own tables and only-draws; None if one cannot collapse.

    A target collapses when, after summing its own tables over the draws only they
    carry, exactly one table is left besides the shared ones.
    """
    common = c.common
    shared_axes = set().union(*(table_axes(ir=c.ir, factor_id=t) for t in common))
    parts: list[Part] = []
    for b in c.blocks:
        own = tuple(t for t in c.tables[b] if t not in common)
        only = tuple(
            d
            for d in c.ir.blocks[b]
            if d not in shared_axes
            and any(d in table_axes(ir=c.ir, factor_id=t) for t in own)
        )
        if not own or (len(own) > 1 and not only):
            return None
        parts.append((b, own, only))
    return tuple(parts)


def _partners(*, target: MixCandidate) -> str:
    return "" if len(target.blocks) > 1 else "nothing to mix with"


def _shares_tables(*, target: MixCandidate) -> str:
    return "" if target.common else "the targets share no table"


def _one_own_table(*, target: MixCandidate) -> str:
    if _parts(target) is not None:
        return ""
    return "a target keeps more than one own table"


CONDITIONS: tuple[Condition[MixCandidate], ...] = (
    Condition("partners", _partners),
    Condition("shares_tables", _shares_tables),
    Condition("one_own_table", _one_own_table),
)


def _candidates(ir: BellmanIR) -> tuple[MixCandidate, ...]:
    """Match the pattern: the targets summing each set of draws."""
    by_draws: dict[frozenset[VarName], list[RegimeName]] = {}
    groups: list[list[RegimeName]] = []
    for r in ir.target_order:
        draws = frozenset(ir.blocks[r])
        if draws:
            if draws not in by_draws:
                by_draws[draws] = []
                groups.append(by_draws[draws])
            by_draws[draws].append(r)
    return tuple(
        MixCandidate(
            ir=ir,
            blocks=tuple(blocks),
            tables=frozendict(
                {
                    b: tuple(
                        shared_table_id(ir=ir, factor=f)
                        for f in ir.factors
                        if f.block == b and f.kind in ("weight", "read")
                    )
                    for b in blocks
                }
            ),
        )
        for blocks in groups
    )


def groups(*, ir: BellmanIR, enabled: frozenset[RuleName]) -> MixingGroups:
    """Return the targets the rule mixes: each with the common tables and the parts.

    Table ids are as `shared_table_id` gives them, so the rule needs `shared_draws`;
    the shared rest is summed one draw at a time, so it needs `early_expectation`.
    """
    if not {NAME, "shared_draws", "early_expectation"} <= enabled:
        return frozendict()
    out: dict[RegimeName, tuple[tuple[FactorId, ...], tuple[Part, ...]]] = {}
    for c in _candidates(ir):
        if first_failure(conditions=CONDITIONS, target=c):
            continue
        parts = _parts(c)
        if parts is None:
            continue
        for b in c.blocks:
            out[b] = (c.common, parts)
    return frozendict(out)


def alternatives(
    *, enabled: frozenset[RuleName], force: frozenset[RuleName]
) -> tuple[frozenset[RuleName], ...]:
    """Return the rule sets the search builds a plan for: mixed and separate.

    Mixing is not always cheaper, so both are offered unless an override forces it.
    """
    if NAME in enabled and NAME not in force:
        return (enabled, enabled - {NAME})
    return (enabled,)


def decide(mixing: MixingGroups) -> Decision:
    """Return the rule's decision for a plan, from the targets it mixed."""
    if mixing:
        return Decision(
            NAME,
            "applied",
            "; ".join(
                f"{', '.join(b for b, _, _ in parts)} mixed before their "
                "shared expectation"
                for r, (_, parts) in mixing.items()
                if r == parts[0][0]
            ),
        )
    return Decision(
        NAME,
        "not used",
        "targets kept separate (none share their expectation, or separate is cheaper)",
    )
