"""The graph-rule pipeline: the factor-graph rewrites, in the order they run.

As XLA's `HloPassPipeline`: an ordered list of rules, each enabled by name, each
returning what it decided. `shared_draws` runs first (it renames the draws the scopes
then read), `scopes` next (the split's pieces take the scope mode it sets), then
`additive_split`.
"""

from _lcm.bellman_compiler.ir.graph import BellmanIR
from _lcm.bellman_compiler.ir.params import FlatParamsView
from _lcm.bellman_compiler.rules.base import Decision, GraphRule, GraphTarget, RuleName
from _lcm.bellman_compiler.rules.graph.additive_split import ADDITIVE_SPLIT
from _lcm.bellman_compiler.rules.graph.scopes import SCOPES
from _lcm.bellman_compiler.rules.graph.shared_draws import SHARED_DRAWS

GRAPH_RULES: tuple[GraphRule, ...] = (SHARED_DRAWS, SCOPES, ADDITIVE_SPLIT)


def run_graph_rules(
    *, ir: BellmanIR, enabled: frozenset[RuleName], flat: FlatParamsView
) -> tuple[Decision, ...]:
    """Run every graph rule on `ir` in order; return their decisions."""
    target = GraphTarget(ir=ir, enabled=enabled, flat=flat)
    return tuple(d for rule in GRAPH_RULES for d in rule.run(target=target))
