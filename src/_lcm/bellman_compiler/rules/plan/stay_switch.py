"""stay_switch_split: the switch cost leaves the max.

    pattern     reduce[max over e](... + sign * [e != l] * d)
    conditions  one agent; idempotent(max); l is a state; same_grid(e, l); d reads
                neither e nor l
    rewrite     max(g(l, l), reduce[max over e != l](g) + d)

A plan rule: it does not rewrite the IR, it offers the planner an alternative step for
one max. It is always profitable (the max over `e` no longer carries `d`), so it offers
the rewrite alone when it applies.
"""

from dataclasses import dataclass

from _lcm.bellman_compiler.ir.graph import BellmanIR, Factor, VarName
from _lcm.bellman_compiler.ir.steps import StepId
from _lcm.bellman_compiler.rules.base import (
    Condition,
    Decision,
    RuleName,
    first_failure,
)

NAME: RuleName = "stay_switch_split"


@dataclass(frozen=True, kw_only=True)
class SwitchMatch:
    """A term `sign * where(e != l, d, 0)` under the max over the action `e`."""

    ir: BellmanIR
    factor: Factor
    action: VarName
    """`e`: the action the max reduces."""

    state: VarName
    """`l`: the other side of the comparison."""


def _match(*, ir: BellmanIR, factor: Factor, action: VarName) -> SwitchMatch | None:
    select = factor.select
    if select is None or action not in (select.a, select.b):
        return None
    state = select.b if action == select.a else select.a
    return SwitchMatch(ir=ir, factor=factor, action=action, state=state)


def _one_agent(*, target: SwitchMatch) -> str:
    if target.ir.collective:
        return "the members choose jointly, so the max is not each member's own"
    if target.ir.decoupled:
        return "one aggregator chooses and another is stored, so it is no plain max"
    return ""


def _idempotent(*, target: SwitchMatch) -> str:
    semiring = target.ir.semiring_of(target.action)
    if semiring.idempotent:
        return ""
    return (
        f"{semiring.describe()} is not idempotent, so "
        "max(g(l,l), max_e g - d) has no analogue"
    )


def _l_is_state(*, target: SwitchMatch) -> str:
    if target.ir.vars[target.state].kind == "state":
        return ""
    return f"{target.state} is not a state"


def _same_grid(*, target: SwitchMatch) -> str:
    act, st = target.ir.vars[target.action], target.ir.vars[target.state]
    # A state solved one code at a time holds one node, which stands for any code.
    if (
        act.discrete
        and st.discrete
        and st.size > 1
        and list(st.values) == list(act.values)
    ):
        return ""
    return f"{target.action} and {target.state} are not on the same discrete grid"


def _d_free(*, target: SwitchMatch) -> str:
    select = target.factor.select
    if select is None or not {target.action, target.state} & set(select.value_scope):
        return ""
    return f"the switch cost reads {target.action} or {target.state}"


CONDITIONS: tuple[Condition[SwitchMatch], ...] = (
    Condition("one_agent", _one_agent),
    Condition("idempotent", _idempotent),
    Condition("l_is_state", _l_is_state),
    Condition("same_grid", _same_grid),
    Condition("d_free", _d_free),
)


def describe(match: SwitchMatch) -> str:
    """Return what applying the rule to `match` does."""
    select = match.factor.select
    d = ", ".join(select.value_scope) if select is not None else ""
    return (
        f"{match.factor.id}: [{match.action} != {match.state}] * d({d}) leaves the max"
    )


@dataclass(frozen=True)
class Site:
    """One max the planner builds: a single action and the terms that read it."""

    action: VarName
    terms: tuple[tuple[StepId, Factor | None], ...]
    """Each term's step, and the factor it builds (None if it builds none)."""


def alternatives(
    *, ir: BellmanIR, site: Site, enabled: frozenset[RuleName]
) -> tuple[tuple[SwitchMatch, ...], tuple[str, ...]]:
    """Return the rewrites the rule offers at `site`, and why it refused the others.

    The first term that matches and meets every condition is the alternative; each
    term before it that matches but is refused (or the rule is disabled) is listed.
    """
    refused: list[str] = []
    for step, factor in site.terms:
        if factor is None:
            continue
        match = _match(ir=ir, factor=factor, action=site.action)
        if match is None:
            continue
        reason = first_failure(conditions=CONDITIONS, target=match)
        if not reason and NAME in enabled:
            return (match,), tuple(refused)
        refused.append(f"{step} over {site.action}: {reason or 'disabled'}")
    return (), tuple(refused)


def decide(
    *,
    ir: BellmanIR,
    enabled: frozenset[RuleName],
    applied: tuple[SwitchMatch, ...],
    refused: tuple[str, ...],
) -> Decision:
    """Return the rule's decision for a plan, from what it applied and refused."""
    if not any(f.select is not None for f in ir.factors):
        return Decision(
            NAME, "refused", "no term has a select fact (where(a != l, d, 0))"
        )
    if applied:
        return Decision(NAME, "applied", "; ".join(describe(m) for m in applied))
    if NAME not in enabled:
        return Decision(NAME, "disabled", "by override")
    return Decision(NAME, "refused", "; ".join(refused) or "no applicable max")
