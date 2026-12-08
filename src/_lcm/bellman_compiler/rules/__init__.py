"""Rewrite rules.

Rules decide legality only: whether a rewrite is an identity in real arithmetic, checked
on the facts of the IR. Which legal plan runs, and whether its tables fit, is the cost
model's and admission's business (`backend/planner.py`, `solver/admission.py`).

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
runs them in order. The plan rules, one module each in `plan/`, are the planner's
transformation rules: each matches a pattern, checks its named conditions and offers
the planner alternatives (every legal action order; mixed and separate targets; the
rewrite alone when it always pays). The planner only searches and costs. What stays
here is shared by several rules (`may_share`, `shared_table_id`, `table_axes`) and the
check of a schedule override (`check_schedule`).
"""

from _lcm.bellman_compiler.ir.graph import BellmanIR, Factor, FactorId, VarName
from _lcm.bellman_compiler.ir.steps import Schedule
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

__all__ = [
    "ALL_RULES",
    "GRAPH_RULES",
    "Condition",
    "Decision",
    "GraphRule",
    "GraphTarget",
    "IllegalOverrideError",
    "RuleName",
    "SignedSum",
    "check_schedule",
    "may_share",
    "run_graph_rules",
    "shared_table_id",
    "split_reads_legal",
    "table_axes",
]
from _lcm.certainty_equivalent import CertaintyEquivalent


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
