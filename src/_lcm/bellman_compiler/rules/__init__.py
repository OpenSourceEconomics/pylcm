"""Rewrite rules.

Rules decide legality only: whether a rewrite is an identity in real arithmetic, checked
on the facts of the IR. Which legal plan runs, and whether its tables fit, is the cost
model's and admission's business (`planner.py`, `admission.py`).

| rule               | level        | rewrite                                          |
| ------------------ | ------------ | ------------------------------------------------ |
| scopes             | factor graph | every factor gets the exact scope its body       |
|                    |              | depends on                                       |
| declared_scopes    | factor graph | the baseline without `scopes`: the variables a   |
|                    |              | factor's functions declare (the full             |
|                    |              | state-action product if off)                     |
| additive_split     | factor graph | utility becomes one term per additive piece,     |
|                    |              | through the DAG and into function bodies         |
| split_reads        | factor graph | a multilinear read of V' becomes one linear read |
|                    |              | per axis (exact in real arithmetic), so sums can |
|                    |              | run before reads                                 |
| early_expectation  | plan         | draws are summed one at a time, inside the       |
|                    |              | expectation                                      |
| elimination_order  | plan         | actions are maxed out one at a time (max-plus    |
|                    |              | distributivity), in an order the cost model      |
|                    |              | picks                                            |
| stay_switch_split  | plan         | max_e [g(e,l) + [e != l] d]                      |
|                    |              |   = max(g(l,l), max_{e != l} g(e,l) + d):        |
|                    |              | the switch cost leaves the max                   |
| shared_draws       | factor graph | target regimes' draws over equal grids share one |
|                    |              | name (renaming a summation variable), and        |
|                    |              | factors that trace to the same jaxpr get one     |
|                    |              | key, so one table serves both                    |
| target_mixing      | plan         | P_a E[x_a] + P_b E[x_b] = E[P_a x_a + P_b x_b]   |
|                    |              | for targets whose expectations share every table |
|                    |              | but their own: the shared expectation runs once, |
|                    |              | on the mixed table                               |

Each rule returns `Decision`s, which the plan prints. The factor-graph rules are
`GraphRule`s, one module each in `graph/`, with their conditions named; `pipeline`
runs them in order. The plan rules' conditions are predicates the planner calls
(`legal_action_orders`, `joint_action_groups`, `stay_switch_legal`, `may_share`,
`mixing_groups`, `check_order`, `check_schedule`): the planner only searches and costs.
"""

import itertools

from _lcm.bellman_compiler import algebra
from _lcm.bellman_compiler.algebra import Semiring
from _lcm.bellman_compiler.ir import BellmanIR, Factor, FactorId, VarName
from _lcm.bellman_compiler.rules.base import (
    ALL_RULES,
    Condition,
    Decision,
    GraphRule,
    GraphTarget,
    IllegalOverrideError,
    RuleName,
)
from _lcm.bellman_compiler.rules.graph.additive_split import SignedSum
from _lcm.bellman_compiler.rules.pipeline import GRAPH_RULES, run_graph_rules
from _lcm.bellman_compiler.steps import Schedule

__all__ = [
    "ALL_RULES",
    "GRAPH_RULES",
    "Condition",
    "Decision",
    "GraphRule",
    "GraphTarget",
    "IllegalOverrideError",
    "MixingGroups",
    "RuleName",
    "SignedSum",
    "check_order",
    "check_schedule",
    "joint_action_groups",
    "legal_action_orders",
    "may_share",
    "mixing_groups",
    "nesting",
    "run_graph_rules",
    "shared_table_id",
    "split_reads_legal",
    "stay_switch_legal",
    "table_axes",
]
from _lcm.certainty_equivalent import CertaintyEquivalent
from lcm.typing import RegimeName

# Per target: the common tables, and each mixed target's own tables and only-draws.
type MixingGroups = dict[
    RegimeName,
    tuple[
        tuple[FactorId, ...],
        tuple[tuple[RegimeName, tuple[FactorId, ...], tuple[VarName, ...]], ...],
    ],
]


def split_reads_legal(
    certainty_equivalent: CertaintyEquivalent | None,
) -> tuple[bool, str]:
    """Return whether a continuation read may be split per interpolated axis, and why.

    A split read sums each interpolated axis's corners and lets the draws before it be
    summed first. Under a nonlinear certainty equivalent no draw may be summed before
    the transform, which needs V' at every node: every target is read jointly.
    """
    if certainty_equivalent is not None:
        return False, (
            f"{type(certainty_equivalent).__name__} transforms V' at every node before "
            "any sum: each target is read jointly, as GridSearch"
        )
    return True, ""


def stay_switch_legal(  # noqa: PLR0911 - one refusal per failed condition
    *, ir: BellmanIR, factor: Factor, action: VarName
) -> tuple[bool, str]:
    """Return whether the switch cost of `factor` may leave the max over `action`."""
    if factor.select is None:
        return False, "no select fact"
    select = factor.select
    if action not in (select.a, select.b):
        return False, "not this action"
    other = select.b if action == select.a else select.a
    if not ir.semiring_of(action).idempotent:
        return False, (
            f"{ir.semiring_of(action).describe()} is not idempotent, so "
            f"max(g(l,l), max_e g - d) has no analogue"
        )
    if ir.vars[other].kind != "state":
        return False, f"{other} is not a state"
    if not (ir.vars[other].discrete and ir.vars[action].discrete) or (
        list(ir.vars[other].values) != list(ir.vars[action].values)
    ):
        return False, f"{action} and {other} are not on the same discrete grid"
    if action in select.value_scope or other in select.value_scope:
        return False, f"the switch cost reads {action} or {other}"
    return (
        True,
        (
            f"{factor.id}: [{action} != {other}] * d({', '.join(select.value_scope)}) "
            "leaves the max"
        ),
    )


def check_order(
    *, ir: BellmanIR, order: tuple[VarName, ...]
) -> tuple[tuple[VarName, ...], tuple[VarName, ...]]:
    """Validate an elimination-order override.

    Returns:
        The draw order and the action order.

    Raises:
        IllegalOverrideError: If the order names unknown variables, misses an action,
            moves an expectation outside a max, or breaks the taste-shock order.
    """
    draws = set(ir.draws)
    actions = set(ir.actions)
    unknown = [v for v in order if v not in draws | actions]
    if unknown:
        msg = f"elimination_order names unknown variables {unknown}"
        raise IllegalOverrideError(msg)
    action_order = tuple(v for v in order if v in actions)
    if set(action_order) != actions:
        msg = f"elimination_order must contain every action {sorted(actions)}"
        raise IllegalOverrideError(msg)
    conflict = algebra.order_conflict(nesting=nesting(ir), order=order)
    if conflict is not None:
        early, late = conflict
        e, la = ir.reduction_of(early), ir.reduction_of(late)
        msg = (
            f"elimination_order reduces {early!r} ({e.describe()}) before {late!r} "
            f"({la.describe()}), but the Bellman equation reduces {late!r} inside "
            f"{early!r} and the two do not commute"
        )
        raise IllegalOverrideError(msg)
    return tuple(v for v in order if v in draws), action_order


def nesting(ir: BellmanIR) -> tuple[tuple[VarName, Semiring], ...]:
    """Return every reduced variable with its semiring, innermost reduction first.

    The Bellman equation's own order: the draws (the expectation inside every max),
    then the actions eliminated first (taste shocks: the continuous ones), then the
    other actions.
    """
    first = [a for a in ir.actions if a in ir.eliminate_first]
    rest = [a for a in ir.actions if a not in ir.eliminate_first]
    return tuple((v, ir.reduction_of(v)) for v in (*ir.draws, *first, *rest))


def _action_nesting(ir: BellmanIR) -> tuple[tuple[VarName, Semiring], ...]:
    return tuple((v, s) for v, s in nesting(ir) if v in ir.actions)


def legal_action_orders(ir: BellmanIR) -> list[tuple[VarName, ...]]:
    """Return every order in which the actions may be maxed out one at a time.

    The orders that keep each pair of non-commuting reductions in the Bellman
    equation's nesting (see `algebra`): any order under max-plus; under taste shocks
    the continuous actions before the smoothed max over the discrete ones.
    """
    acts = _action_nesting(ir)
    return [
        o
        for o in itertools.permutations(ir.actions)
        if algebra.order_conflict(nesting=acts, order=o) is None
    ] or [()]


def joint_action_groups(ir: BellmanIR) -> tuple[tuple[VarName, ...], ...]:
    """Return the reductions when actions are not eliminated one at a time.

    The nesting's runs of one semiring, each reduced jointly: one reduction over all
    actions, or, under taste shocks, the continuous ones and then the discrete ones.
    """
    return algebra.commuting_runs(_action_nesting(ir))


def may_share(*, built: Factor, factor: Factor) -> bool:
    """Return whether `factor` may reuse the table already built for `built`.

    Equal keys are equal tables, but only across target blocks: two equal factors of
    one block are both factors of its product (w * w), so each is built and multiplied.
    """
    return (
        built.key is not None
        and built.key == factor.key
        and built.block != factor.block
    )


def shared_table_id(*, ir: BellmanIR, factor: Factor) -> FactorId:
    """Return the id of the table `factor` reads: the first it may share, or its own."""
    if factor.key is None:
        return factor.id
    first = next(f for f in ir.factors if f.key == factor.key)
    return first.id if may_share(built=first, factor=factor) else factor.id


def table_axes(*, ir: BellmanIR, factor_id: FactorId) -> tuple[VarName, ...]:
    """Return the axes of a factor's table (a plain read: the axes of V' it reads)."""
    f = ir.factor(factor_id)
    return (
        tuple(f.read_axes) if f.kind == "read" and not f.coords else tuple(f.full_scope)
    )


def mixing_groups(*, ir: BellmanIR, enabled: set[RuleName]) -> MixingGroups:
    """Return the targets whose expectations differ only in tables they alone carry.

    Two targets qualify when they sum the same draws and, after collapsing the tables
    only they have (their V', their own weights) over the draws only those tables carry,
    each is left with exactly one table besides the shared ones (the same tables, by
    shared_draws). The rest of the expectation is linear in that table and reduces only
    draws, never the states and actions the regime probabilities depend on, so
    `P_a E[x_a] + P_b E[x_b] = E[P_a x_a + P_b x_b]`. Table ids are as
    `shared_table_id` gives them.
    """
    if "target_mixing" not in enabled or "shared_draws" not in enabled:
        return {}
    by_draws: dict[frozenset[VarName], list[RegimeName]] = {}
    for r, draws in ir.blocks.items():
        if draws:
            by_draws.setdefault(frozenset(draws), []).append(r)
    out: MixingGroups = {}
    for blocks in by_draws.values():
        if len(blocks) == 1:
            continue  # nothing to mix with
        lists = {
            b: [
                shared_table_id(ir=ir, factor=f)
                for f in ir.factors
                if f.block == b and f.kind in ("weight", "read")
            ]
            for b in blocks
        }
        common = [t for t in lists[blocks[0]] if all(t in lists[b] for b in blocks)]
        if not common:
            continue
        shared_axes = set().union(*(table_axes(ir=ir, factor_id=t) for t in common))
        parts = []
        for b in blocks:
            own = [t for t in lists[b] if t not in common]
            only = tuple(
                d
                for d in ir.blocks[b]
                if d not in shared_axes
                and any(d in table_axes(ir=ir, factor_id=t) for t in own)
            )
            if not own or (len(own) > 1 and not only):
                break
            parts.append((b, tuple(own), only))
        else:
            for b in blocks:
                out[b] = (tuple(common), tuple(parts))
    return out


def check_schedule(*, ir: BellmanIR, schedule: Schedule) -> None:
    """Check that a schedule override is exact.

    Raises:
        IllegalOverrideError: If the schedule loops over anything but a state, or with
            a width that does not divide the axis (a loop over an action would reduce
            it inside the loop).
    """
    for a, w in schedule.loops:
        if a not in ir.states:
            msg = (
                f"a loop over {a!r} would reduce it inside the loop; loops over "
                "actions must stream the max that reduces them (Schedule.stream)"
            )
            raise IllegalOverrideError(msg)
        if ir.vars[a].size % w:
            msg = f"width {w} does not divide the {a} grid ({ir.vars[a].size})"
            raise IllegalOverrideError(msg)
