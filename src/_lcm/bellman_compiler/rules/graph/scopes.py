"""scopes and declared_scopes: give every factor its scope.

- `scopes` (exact): the variables the body reads, from its traced jaxpr;
- `declared_scopes` (the baseline when `scopes` is off): the variables the body may
  read, from the declared arguments of its functions through the DAG, fed draws
  included. Known when the model is built, and an upper bound of the exact scope, so
  the exact scope is checked against it;
- both off: every state and action, as `GridSearch` evaluates the regime, plus the
  draws the body is declared to read (a fed draw is not a state or action). The
  current shocks' weight is the exception: the shocks are realised before the choice
  and summed outside the max, so their weight spans the states but no action.
"""

from _lcm.bellman_compiler.ir.graph import MEMBER, BellmanIR, VarName
from _lcm.bellman_compiler.rules.base import (
    Decision,
    GraphRule,
    GraphTarget,
    hooks_of,
)


def _rewrite(*, target: GraphTarget) -> tuple[Decision, ...]:
    ir = target.ir
    hooks_of(ir).scope_mode = "exact"
    outside = []
    for f in ir.factors:
        if f.id not in ir.exact_scopes:
            continue
        exact = set(ir.exact_scopes[f.id])
        if f.id in ir.declared_scopes:
            extra = exact - set(ir.declared_scopes[f.id]) - {f.out_var}
            if extra:
                # the analysis claims a read the declarations do not allow: keep
                # both, and say so (a fact-analysis bug)
                outside.append(f"{f.id} reads {sorted(extra)}")
                exact |= set(ir.declared_scopes[f.id])
        f.scope = ir.order(frozenset(exact))
    narrowed = [
        f"{f.id}({len(f.scope)})" for f in ir.factors if f.id in ir.exact_scopes
    ]
    detail = "exact scopes from the bodies: " + ", ".join(narrowed)
    if outside:
        detail += "; NOT within the declared scopes: " + "; ".join(outside)
    return (Decision("scopes", "applied", detail),)


def _off(*, target: GraphTarget) -> tuple[Decision, ...]:
    ir = target.ir
    mode = "declared" if "declared_scopes" in target.enabled else "full"
    hooks_of(ir).scope_mode = mode
    for f in ir.factors:
        if f.id not in ir.declared_scopes:
            continue
        if mode == "declared":
            f.scope = ir.order(ir.declared_scopes[f.id])
        else:
            # a factor summed outside the actions cannot carry one: the max has
            # already reduced it
            acts = set() if f.kind == "outer_weight" else set(ir.actions)
            f.scope = ir.order(
                frozenset(ir.states)
                | acts
                | declared_draws(ir=ir, names=ir.declared_scopes[f.id], out=f.out_var)
                | ({MEMBER} & set(ir.declared_scopes[f.id]))
            )
    what = (
        "declared scopes: each factor spans the variables its functions declare"
        if mode == "declared"
        else "every factor spans all states and actions (the current shocks' weight: "
        "the states), plus the draws it reads"
    )
    return (
        Decision("scopes", "disabled", what),
        Decision(
            "declared_scopes",
            "applied" if mode == "declared" else "disabled",
            what,
        ),
    )


SCOPES = GraphRule(
    name="scopes",
    statement="every factor gets the exact scope its body depends on",
    rewrite=_rewrite,
    off=_off,
)


def declared_draws(
    *, ir: BellmanIR, names: tuple[VarName, ...], out: VarName | None
) -> frozenset[VarName]:
    """Return the draws among `names` (but `out`)."""
    return frozenset(
        v for v in names if v in ir.vars and ir.vars[v].kind == "draw" and v != out
    )
