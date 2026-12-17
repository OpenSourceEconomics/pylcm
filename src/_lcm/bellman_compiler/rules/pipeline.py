"""The graph-rule pipeline: the factor-graph rewrites, in the order they run.

As XLA's `HloPassPipeline`: an ordered list of rules, each enabled by name, each
returning the rewritten IR and what it decided; the pipeline hands each rule the IR
the previous one returned. `shared_draws` runs first (it renames the draws the scopes
then read), `scopes` next (the split's pieces take the scope mode it sets), then
`additive_split`.
"""

from _lcm.bellman_compiler.ir.graph import BellmanIR
from _lcm.bellman_compiler.ir.params import FlatParamsView
from _lcm.bellman_compiler.rules.base import (
    Decision,
    GraphRule,
    GraphTarget,
    Rewritten,
    RuleName,
)
from _lcm.bellman_compiler.rules.graph.additive_split import ADDITIVE_SPLIT
from _lcm.bellman_compiler.rules.graph.scopes import SCOPES
from _lcm.bellman_compiler.rules.graph.shared_draws import SHARED_DRAWS

GRAPH_RULES: tuple[GraphRule, ...] = (SHARED_DRAWS, SCOPES, ADDITIVE_SPLIT)


def run_graph_rules(
    *, ir: BellmanIR, enabled: frozenset[RuleName], flat: FlatParamsView
) -> Rewritten:
    """Run every graph rule in order from `ir`; return the last IR and the decisions.

    `ir` itself is unchanged: each rule returns a new IR, which the next one reads.
    """
    decisions: tuple[Decision, ...] = ()
    for rule in GRAPH_RULES:
        ir, decided = rule.run(target=GraphTarget(ir=ir, enabled=enabled, flat=flat))
        decisions = (*decisions, *decided)
    return ir, decisions
