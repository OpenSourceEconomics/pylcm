"""Rewrite rules.

Rules decide legality only: whether a rewrite is an identity in real arithmetic, checked
on the facts of the IR. Which legal plan runs, and whether its tables fit, is the cost
model's and admission's business (`planner.py`).

| rule               | level        | rewrite                                                   |
| ------------------ | ------------ | --------------------------------------------------------- |
| scopes             | factor graph | every factor gets the exact scope its body depends on     |
| additive_split     | factor graph | utility becomes one term per additive piece, through the  |
|                    |              | DAG and into function bodies                              |
| split_reads        | factor graph | a multilinear read of V' becomes one linear read per axis |
|                    |              | (exact in real arithmetic), so sums can run before reads  |
| early_expectation  | plan         | draws are summed one at a time, inside the expectation    |
| elimination_order  | plan         | actions are maxed out one at a time (max-plus             |
|                    |              | distributivity), in an order the cost model picks         |
| stay_switch_split  | plan         | max_e [g(e,l) + [e != l] d] = max(g(l,l),                 |
|                    |              | max_{e != l} g(e,l) + d): the switch cost leaves the max  |

Each rule returns `Decision`s, which the plan prints.
"""

from dataclasses import dataclass

from .facts import piece_function
from .ir import BellmanIR, Factor

ALL_RULES = ("scopes", "additive_split", "split_reads", "early_expectation",
             "elimination_order", "stay_switch_split")


@dataclass(frozen=True)
class Decision:
    rule: str
    status: str  # applied | refused | disabled
    detail: str


class IllegalOverride(Exception):
    """An override asks for a rewrite whose conditions do not hold."""


# --------------------------------------------------------------------------- scopes


def apply_scopes(ir: BellmanIR, enabled: bool) -> list[Decision]:
    if not enabled:
        return [Decision("scopes", "disabled", "every term and mask spans all states and actions")]
    for f in ir.factors:
        if f.id in ir.exact_scopes:
            f.scope = ir.order(ir.exact_scopes[f.id])
    narrowed = [f"{f.id}({len(f.scope)})" for f in ir.factors if f.id in ir.exact_scopes]
    return [Decision("scopes", "applied", "exact scopes from the bodies: " + ", ".join(narrowed))]


# --------------------------------------------------------------------------- additive split


@dataclass
class _Piece:
    function: str
    term: object | None  # facts.Term inside the function's body, None = whole function
    sign: int


def _expand(ir: BellmanIR, name: str, sign: int) -> list[_Piece]:
    fa = ir.bodies[name]
    funcs = ir.hooks["funcs"]
    if fa.opaque or fa.terms is None or len(fa.terms) <= 1:
        return [_Piece(name, None, sign)]
    out = []
    for t in fa.terms:
        if t.origin in funcs and not t.coefs:
            out += _expand(ir, t.origin, sign * t.sign)
        else:
            out.append(_Piece(name, t, sign * t.sign))
    return out


def apply_additive_split(ir: BellmanIR, enabled: bool) -> list[Decision]:
    util = ir.factor("u0")
    if not enabled:
        return [Decision("additive_split", "disabled", "utility stays one term")]
    fa = ir.bodies["utility"]
    if fa.opaque:
        return [Decision("additive_split", "refused", "utility is opaque: no additive facts")]
    if fa.terms is None or len(fa.terms) <= 1:
        return [Decision("additive_split", "refused",
                         "utility's body is not a sum of terms with parameter coefficients")]
    pieces = _expand(ir, "utility", 1)
    compose, scope_of = ir.hooks["compose"], ir.hooks["scope"]
    variables = ir.hooks["variables"]
    funcs = ir.hooks["funcs"]

    def piece_scope(p: _Piece) -> frozenset:
        if p.term is None:
            return frozenset(scope_of(p.function))
        out: set = set()
        for d in p.term.deps:
            out |= set(scope_of(d)) if d in funcs else ({d} & variables)
        return frozenset(out)

    # merge pieces over the same scope
    groups: dict = {}
    for p in pieces:
        groups.setdefault(piece_scope(p), []).append(p)
    new_factors: list[Factor] = []
    labels = []
    counts: dict = {}
    for i, (sc, ps) in enumerate(groups.items()):
        fns, names = [], []
        for p in ps:
            if p.term is None:
                fn = compose(p.function)
                label = p.function
            else:
                k = counts[p.function] = counts.get(p.function, -1) + 1
                label = f"{p.function}[{k}]"
                piece = piece_function(ir.bodies[p.function], p.term.ref, coefs=p.term.coefs)
                fn = compose(label, {label: piece})
            fns.append((fn, p.sign))
            names.append(("- " if fns[-1][1] < 0 else "+ ") + label)
        labels += names

        def term_fn(values, period, _fns=tuple(fns)):
            total = 0.0
            for fn, s in _fns:
                total = total + (fn(values, period) if s > 0 else -fn(values, period))
            return total

        fid = f"u{i}"
        facts = []
        select = None
        if len(ps) == 1 and ps[0].term is None:
            fa_p = ir.bodies[ps[0].function]
            facts = fa_p.describe()
            if fa_p.select is not None:
                select = _select_candidate(ir, ps[0], fa_p)
        new_factors.append(Factor(fid, "term", " ".join(names).lstrip("+ "), ir.order(sc),
                                  fn=term_fn, facts=tuple(facts), select=select,
                                  bodies=tuple(p.function for p in ps)))
        ir.exact_scopes[fid] = tuple(sc)
    ir.factors[:] = new_factors + [f for f in ir.factors if f.id != "u0"]
    expr = " ".join(labels).lstrip("+ ")
    return [Decision("additive_split", "applied",
                     f"utility = {expr}  ->  {len(new_factors)} terms")]


def _select_candidate(ir: BellmanIR, piece: _Piece, fa) -> tuple | None:
    """A term `sign * where(a != l, value, 0)`, with `value` free of `a` and `l`."""
    (op, lhs, rhs), value_ref, value_deps = fa.select
    if op != "ne" or not (isinstance(lhs, str) and isinstance(rhs, str)):
        return None
    compose, scope_of, funcs = ir.hooks["compose"], ir.hooks["scope"], ir.hooks["funcs"]
    variables = ir.hooks["variables"]
    vscope: set = set()
    for d in value_deps:
        vscope |= set(scope_of(d)) if d in funcs else ({d} & variables)
    label = f"{piece.function}.value"
    value = compose(label, {label: piece_function(fa, value_ref)})
    return (lhs, rhs, value, ir.order(vscope), piece.sign)


# --------------------------------------------------------------------------- plan-level legality


def stay_switch_legal(ir: BellmanIR, factor: Factor, action: str) -> tuple[bool, str]:
    if factor.select is None:
        return False, "no select fact"
    a, b, _value, vscope, _sign = factor.select
    if action not in (a, b):
        return False, "not this action"
    other = b if action == a else a
    if not ir.semiring_of(action).idempotent:
        return False, (f"{ir.semiring_of(action).describe()} is not idempotent, so "
                       f"max(g(l,l), max_e g - d) has no analogue")
    if ir.vars[other].kind != "state":
        return False, f"{other} is not a state"
    if not (ir.vars[other].discrete and ir.vars[action].discrete) or (
            list(ir.vars[other].values) != list(ir.vars[action].values)):
        return False, f"{action} and {other} are not on the same discrete grid"
    if action in vscope or other in vscope:
        return False, f"the switch cost reads {action} or {other}"
    return True, f"{factor.id}: [{action} != {other}] * d({', '.join(vscope)}) leaves the max"


def check_order(ir: BellmanIR, order: tuple[str, ...]) -> tuple[tuple, tuple]:
    """Validate a user elimination order; return (draw order, action order)."""
    draws = set(ir.draws)
    acts = set(ir.actions)
    unknown = [v for v in order if v not in draws | acts]
    if unknown:
        raise IllegalOverride(f"elimination_order names unknown variables {unknown}")
    a_order = tuple(v for v in order if v in acts)
    if set(a_order) != acts:
        raise IllegalOverride(f"elimination_order must contain every action {sorted(acts)}")
    seen_action = None
    for v in order:
        if v in acts:
            seen_action = seen_action or v
        elif seen_action is not None:
            msg = (f"elimination_order moves the expectation over {v!r} outside the max "
                   f"over {seen_action!r}: E[max] != max E[], an expectation must stay "
                   "inside every max")
            raise IllegalOverride(msg)
    first = set(ir.eliminate_first)
    if first:
        later = [a for a in a_order if a not in first]
        if later and any(a in first for a in a_order[a_order.index(later[0]):]):
            msg = (f"elimination_order reduces {later[0]!r} before {sorted(first)}: under "
                   "taste shocks the continuous actions are maxed out before the smoothed "
                   "max over the discrete ones, and the two do not commute")
            raise IllegalOverride(msg)
    return tuple(v for v in order if v in draws), a_order
