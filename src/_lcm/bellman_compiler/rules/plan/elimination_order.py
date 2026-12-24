"""elimination_order: actions are maxed out one at a time, in an order the cost picks.

    pattern     reduce[max over a, b, ...](...)
    conditions  the order keeps every pair of non-commuting reductions in the Bellman
                equation's nesting (`algebra`): an expectation inside every max; under
                taste shocks the continuous actions before the smoothed max
    rewrite     reduce[max over a](reduce[max over b](...)): one action at a time

Max-plus distributes over the sum, so each max only carries the terms that read its
action. Which legal order is cheapest depends on the scopes, so the rule offers every
legal order to the search (above `MAX_EXHAUSTIVE_ACTIONS` actions, the Bellman
equation's own order and the min-size greedy orders); disabled, the actions are reduced
jointly, one run of commuting reductions at a time. An override names one order,
checked by `check_order`.
"""

import itertools
import math

from _lcm.bellman_compiler.ir import algebra
from _lcm.bellman_compiler.ir.algebra import Semiring
from _lcm.bellman_compiler.ir.graph import BellmanIR, VarName
from _lcm.bellman_compiler.rules.base import Decision, IllegalOverrideError, RuleName
from _lcm.utils.containers import unique_in_order

NAME: RuleName = "elimination_order"

# Up to this many actions every legal order is offered (5! = 120 plans); above, the
# Bellman equation's own order and the min-size greedy orders, one per first action.
MAX_EXHAUSTIVE_ACTIONS = 5

# One reduction over actions: a single action, or several reduced jointly.
type ActionGroup = VarName | tuple[VarName, ...]

# The reductions over actions, innermost first.
type ActionOrder = tuple[ActionGroup, ...]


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


def legal_action_orders(ir: BellmanIR) -> tuple[tuple[VarName, ...], ...]:
    """Return every order in which the actions may be maxed out one at a time.

    The orders that keep each pair of non-commuting reductions in the Bellman
    equation's nesting (see `algebra`): any order under max-plus; under taste shocks
    the continuous actions before the smoothed max over the discrete ones.
    """
    acts = _action_nesting(ir)
    if len(ir.actions) > MAX_EXHAUSTIVE_ACTIONS:
        return _greedy_orders(ir=ir, nesting=acts) or ((),)
    return tuple(
        o
        for o in itertools.permutations(ir.actions)
        if algebra.order_conflict(nesting=acts, order=o) is None
    ) or ((),)


def _greedy_orders(
    *, ir: BellmanIR, nesting: tuple[tuple[VarName, Semiring], ...]
) -> tuple[tuple[VarName, ...], ...]:
    """Return the nesting's own order and one min-size greedy order per first action.

    The nesting's order is always legal, so there is at least one. Each next action is
    the legal one whose max merges the smallest table: the product of the sizes of the
    variables the factors reading it read. Polynomial in the number of actions, where
    every legal order is factorial.
    """
    nested = tuple(a for a, _ in nesting)

    def legal(prefix: tuple[VarName, ...]) -> bool:
        # the rest in the nesting's order adds no conflict of its own, so this holds
        # exactly if some completion of the prefix is legal
        rest = tuple(a for a in nested if a not in prefix)
        return algebra.order_conflict(nesting=nesting, order=(*prefix, *rest)) is None

    def merged_size(*, scopes: tuple[frozenset[VarName], ...], a: VarName) -> int:
        union = frozenset().union(*(sc for sc in scopes if a in sc))
        return math.prod(ir.vars[v].size for v in union if v in ir.vars)

    def complete(first: VarName) -> tuple[VarName, ...] | None:
        scopes = tuple(frozenset(f.scope) for f in ir.factors)
        order: tuple[VarName, ...] = ()
        nxt: VarName | None = first
        while nxt is not None:
            if not legal((*order, nxt)):
                return None
            order = (*order, nxt)
            merged = frozenset().union(*(sc for sc in scopes if nxt in sc)) - {nxt}
            scopes = (*(sc for sc in scopes if nxt not in sc), merged)
            left = [a for a in ir.actions if a not in order]
            choices = [a for a in left if legal((*order, a))]
            nxt = (
                min(
                    choices,
                    key=lambda a: (merged_size(scopes=scopes, a=a), left.index(a)),
                )
                if choices
                else None
            )
        return order if len(order) == len(ir.actions) else None

    orders = [nested] + [complete(a) for a in ir.actions]
    return tuple(
        o
        for o in unique_in_order(tuple(o for o in orders if o is not None))
        if algebra.order_conflict(nesting=nesting, order=o) is None
    )


def joint_action_groups(ir: BellmanIR) -> tuple[tuple[VarName, ...], ...]:
    """Return the reductions when actions are not eliminated one at a time.

    The nesting's runs of one semiring, each reduced jointly: one reduction over all
    actions, or, under taste shocks, the continuous ones and then the discrete ones.
    """
    return algebra.commuting_runs(_action_nesting(ir))


def alternatives(
    *,
    ir: BellmanIR,
    enabled: frozenset[RuleName],
    action_order: tuple[VarName, ...] | None,
) -> tuple[tuple[VarName, ...] | None, ...]:
    """Return the action orders the search builds a plan for.

    Every legal order, unless an override names one or the rule is disabled (then the
    plan reduces the actions jointly, and there is nothing to choose).
    """
    if action_order is not None or NAME not in enabled:
        return (action_order,)
    return legal_action_orders(ir)


def choose(
    *,
    ir: BellmanIR,
    enabled: frozenset[RuleName],
    action_order: tuple[VarName, ...] | None,
) -> tuple[ActionOrder, Decision]:
    """Return the reductions one plan runs over its actions, and the rule's decision.

    Without an `action_order`, the actions are reduced in the Bellman equation's order.

    Raises:
        RuntimeError: If the order reduces two actions against the Bellman equation's
            nesting although their reductions do not commute.
    """
    if NAME in enabled:
        action_nesting = _action_nesting(ir)
        order = action_order or tuple(a for a, _ in action_nesting)
        conflict = algebra.order_conflict(nesting=action_nesting, order=order)
        if conflict is not None:
            msg = (
                f"{ir.regime}: the planned action order {order} reduces "
                f"{conflict[0]!r} before {conflict[1]!r}, but the two do not commute"
            )
            raise RuntimeError(msg)
        return order, Decision(
            NAME,
            "applied",
            "actions maxed out one at a time: "
            + " -> ".join(group_label(a) for a in order),
        )
    return joint_action_groups(ir), Decision(
        NAME,
        "disabled",
        "one reduction over all actions jointly"
        + (" (continuous first, then discrete)" if ir.eliminate_first else ""),
    )


def group_label(group: ActionGroup) -> str:
    """Return a reduction's actions for printing."""
    return group if isinstance(group, str) else "+".join(group)
