"""Rewrite rules.

Rules decide legality only: whether a rewrite is an identity in real arithmetic, checked
on the facts of the IR. Which legal plan runs, and whether its tables fit, is the cost
model's and admission's business (`planner.py`).

| rule               | level        | rewrite                                                   |
| ------------------ | ------------ | --------------------------------------------------------- |
| scopes             | factor graph | every factor gets the exact scope its body depends on     |
| declared_scopes    | factor graph | the baseline without `scopes`: the variables a factor's   |
|                    |              | functions declare (the full state-action product if off)  |
| additive_split     | factor graph | utility becomes one term per additive piece, through the  |
|                    |              | DAG and into function bodies                              |
| split_reads        | factor graph | a multilinear read of V' becomes one linear read per axis |
|                    |              | (exact in real arithmetic), so sums can run before reads  |
| early_expectation  | plan         | draws are summed one at a time, inside the expectation    |
| elimination_order  | plan         | actions are maxed out one at a time (max-plus             |
|                    |              | distributivity), in an order the cost model picks         |
| stay_switch_split  | plan         | max_e [g(e,l) + [e != l] d] = max(g(l,l),                 |
|                    |              | max_{e != l} g(e,l) + d): the switch cost leaves the max  |
| shared_draws       | factor graph | target regimes' draws over equal grids share one name     |
|                    |              | (renaming a summation variable), and factors that trace   |
|                    |              | to the same jaxpr get one key, so one table serves both   |
| target_mixing      | plan         | P_a E[x_a] + P_b E[x_b] = E[P_a x_a + P_b x_b] for targets |
|                    |              | whose expectations share every table but their own: the   |
|                    |              | shared expectation runs once, on the mixed table          |

Each rule returns `Decision`s, which the plan prints. The planner only searches and
costs: every condition under which a rewrite or a schedule is exact lives here, as a
predicate the planner calls (`legal_action_orders`, `joint_action_groups`,
`stay_switch_legal`, `may_share`, `mixing_groups`, `check_order`, `check_schedule`).
"""

from dataclasses import dataclass

from .facts import piece_function
from .ir import BellmanIR, Factor

ALL_RULES = (
    "scopes",
    "declared_scopes",
    "additive_split",
    "split_reads",
    "early_expectation",
    "elimination_order",
    "stay_switch_split",
    "shared_draws",
    "target_mixing",
)


@dataclass(frozen=True)
class Decision:
    rule: str
    status: str  # applied | refused | disabled
    detail: str


class IllegalOverride(Exception):
    """An override asks for a rewrite whose conditions do not hold."""


# --------------------------------------------------------------------------- scopes


def apply_scopes(ir: BellmanIR, enabled: bool, declared: bool = True) -> list[Decision]:
    """Give every factor its scope: exact, declared, or the full product.

    - `scopes` (exact): the variables the body reads, from its traced jaxpr;
    - `declared_scopes` (the baseline when `scopes` is off): the variables the body
      may read, from the declared arguments of its functions through the DAG, fed
      draws included. Known when the model is built, and an upper bound of the exact
      scope, so the exact scope is checked against it;
    - both off: every state and action, as GridSearch evaluates the regime, plus the
      draws the body is declared to read (a fed draw is not a state or action).
    """
    mode = "exact" if enabled else ("declared" if declared else "full")
    ir.hooks["scope_mode"] = mode
    if mode == "exact":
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
            f.scope = ir.order(exact)
        narrowed = [
            f"{f.id}({len(f.scope)})" for f in ir.factors if f.id in ir.exact_scopes
        ]
        detail = "exact scopes from the bodies: " + ", ".join(narrowed)
        if outside:
            detail += "; NOT within the declared scopes: " + "; ".join(outside)
        return [Decision("scopes", "applied", detail)]
    for f in ir.factors:
        if f.id not in ir.declared_scopes:
            continue
        if mode == "declared":
            f.scope = ir.order(ir.declared_scopes[f.id])
        else:
            draws = {
                v
                for v in ir.declared_scopes[f.id]
                if v in ir.vars and ir.vars[v].kind == "draw" and v != f.out_var
            }
            f.scope = ir.order(set(ir.states) | set(ir.actions) | draws)
    what = (
        "declared scopes: each factor spans the variables its functions declare"
        if mode == "declared"
        else "every factor spans all states and actions, plus the draws it reads"
    )
    return [
        Decision("scopes", "disabled", what),
        Decision(
            "declared_scopes",
            "applied" if mode == "declared" else "disabled",
            what,
        ),
    ]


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
    ir.factor("u0")  # the utility term must exist
    if not enabled:
        return [Decision("additive_split", "disabled", "utility stays one term")]
    util = ir.hooks["utility"]
    fa = ir.bodies[util]
    if fa.opaque:
        return [
            Decision(
                "additive_split", "refused", "utility is opaque: no additive facts"
            )
        ]
    if fa.terms is None or len(fa.terms) <= 1:
        return [
            Decision(
                "additive_split",
                "refused",
                "utility's body is not a sum of terms with parameter coefficients",
            )
        ]
    pieces = _expand(ir, util, 1)
    compose, scope_of = ir.hooks["compose"], ir.hooks["scope"]
    variables = ir.hooks["variables"]
    funcs = ir.hooks["funcs"]

    mode = ir.hooks.get("scope_mode", "exact")
    declared_of = ir.hooks["declared"]

    def piece_scope(p: _Piece) -> frozenset:
        if mode != "exact":
            # without the exact scopes a piece spans what its function declares (or,
            # for the full product, every state and action plus the draws it reads)
            dec = set(declared_of(p.function))
            if mode == "full":
                dec = (
                    set(ir.states)
                    | set(ir.actions)
                    | {v for v in dec if v in ir.vars and ir.vars[v].kind == "draw"}
                )
            return frozenset(dec)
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
                piece = piece_function(
                    ir.bodies[p.function], p.term.ref, coefs=p.term.coefs
                )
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
        new_factors.append(
            Factor(
                fid,
                "term",
                " ".join(names).lstrip("+ "),
                ir.order(sc),
                fn=term_fn,
                facts=tuple(facts),
                select=select,
                bodies=tuple(p.function for p in ps),
            )
        )
        ir.exact_scopes[fid] = tuple(sc)
        ir.declared_scopes[fid] = tuple(sc)
    ir.factors[:] = new_factors + [f for f in ir.factors if f.id != "u0"]
    expr = " ".join(labels).lstrip("+ ")
    return [
        Decision(
            "additive_split",
            "applied",
            f"utility = {expr}  ->  {len(new_factors)} terms",
        )
    ]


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


def split_reads_legal(certainty_equivalent) -> tuple[bool, str]:
    """A split read sums each interpolated axis's corners and lets the draws before it
    be summed first. Under a nonlinear certainty equivalent no draw may be summed before
    the transform, which needs V' at every node: every target is read jointly."""
    if certainty_equivalent is not None:
        return False, (
            f"{type(certainty_equivalent).__name__} transforms V' at every node before "
            "any sum: each target is read jointly, as GridSearch"
        )
    return True, ""


def stay_switch_legal(ir: BellmanIR, factor: Factor, action: str) -> tuple[bool, str]:
    if factor.select is None:
        return False, "no select fact"
    a, b, _value, vscope, _sign = factor.select
    if action not in (a, b):
        return False, "not this action"
    other = b if action == a else a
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
    if action in vscope or other in vscope:
        return False, f"the switch cost reads {action} or {other}"
    return (
        True,
        f"{factor.id}: [{action} != {other}] * d({', '.join(vscope)}) leaves the max",
    )


def check_order(ir: BellmanIR, order: tuple[str, ...]) -> tuple[tuple, tuple]:
    """Validate a user elimination order; return (draw order, action order)."""
    draws = set(ir.draws)
    acts = set(ir.actions)
    unknown = [v for v in order if v not in draws | acts]
    if unknown:
        raise IllegalOverride(f"elimination_order names unknown variables {unknown}")
    a_order = tuple(v for v in order if v in acts)
    if set(a_order) != acts:
        raise IllegalOverride(
            f"elimination_order must contain every action {sorted(acts)}"
        )
    seen_action = None
    for v in order:
        if v in acts:
            seen_action = seen_action or v
        elif seen_action is not None:
            msg = (
                f"elimination_order moves the expectation over {v!r} outside the max "
                f"over {seen_action!r}: E[max] != max E[], an expectation must stay "
                "inside every max"
            )
            raise IllegalOverride(msg)
    first = set(ir.eliminate_first)
    if first:
        later = [a for a in a_order if a not in first]
        if later and any(a in first for a in a_order[a_order.index(later[0]) :]):
            msg = (
                f"elimination_order reduces {later[0]!r} before {sorted(first)}: under "
                "taste shocks the continuous actions are maxed out before the smoothed "
                "max over the discrete ones, and the two do not commute"
            )
            raise IllegalOverride(msg)
    return tuple(v for v in order if v in draws), a_order


# --------------------------------------------------------------------------- shared draws


def apply_shared_draws(ir: BellmanIR, enabled: bool, flat) -> list[Decision]:
    """Share draws across target regimes, then key the factors that are now equal.

    Every block sums its own draws, so `sum_{d2} f(d2) = sum_{d1} f(d1)`: renaming a
    draw of one block to the name of an equal-gridded draw of another is an identity.
    It is paired by law and grid, so the factors two targets build from the same law
    (same object or same code, the same constants and runtime keys) become identical
    and the planner builds and sums them once. Keys come from the traced jaxprs, with
    the runtime parameters read recorded: equal keys are equal tables for any params.
    """
    if not enabled:
        return [
            Decision("shared_draws", "disabled", "every target builds its own tables")
        ]
    import numpy as np

    blocks = list(ir.blocks)
    rename: dict[str, str] = {}
    for i, b in enumerate(blocks[1:], 1):
        taken: set = set()
        for d2 in ir.blocks[b]:
            v2 = ir.vars[d2]
            for a in blocks[:i]:
                d1 = next(
                    (
                        d
                        for d in ir.blocks[a]
                        if d not in taken
                        and d not in rename
                        and ir.vars[d].law == v2.law
                        and ir.vars[d].size == v2.size
                        and np.array_equal(
                            np.asarray(ir.vars[d].values), np.asarray(v2.values)
                        )
                    ),
                    None,
                )
                if d1 is not None and d1 not in ir.blocks[b]:
                    rename[d2] = d1
                    taken.add(d1)
                    break
    if not rename:
        return [Decision("shared_draws", "not used", "no draws over equal grids")]
    _rename_draws(ir, rename)
    keyed = _key_factors(ir, flat)
    shared = sorted({f"{d2} = {d1}" for d2, d1 in rename.items()})
    return [
        Decision(
            "shared_draws",
            "applied",
            f"{len(rename)} draws renamed ({'; '.join(shared[:4])}"
            f"{' …' if len(shared) > 4 else ''}); tables shared: "
            + (", ".join(keyed) if keyed else "none"),
        )
    ]


def _rename_draws(ir: BellmanIR, rename: dict) -> None:
    r = lambda names: tuple(dict.fromkeys(rename.get(n, n) for n in names))
    for f in ir.factors:
        local = {d2: d1 for d2, d1 in rename.items() if ir.vars[d2].target == f.block}
        if f.block is None:
            continue
        f.scope = r(f.scope)
        f.out_var = rename.get(f.out_var, f.out_var)
        f.read_axes = tuple(rename.get(a, a) for a in f.read_axes)
        f.coords = tuple(
            (c[0], _injecting(c[1], local), r(c[2]), *c[3:]) for c in f.coords
        )
        if f.fn is not None and local:
            f.fn = _injecting(f.fn, local)
        if f.id in ir.exact_scopes:
            ir.exact_scopes[f.id] = r(ir.exact_scopes[f.id])
        if f.id in ir.declared_scopes:
            ir.declared_scopes[f.id] = r(ir.declared_scopes[f.id])
    ir.blocks = {b: r(ds) for b, ds in ir.blocks.items()}
    for d2 in rename:
        del ir.vars[d2]


def _injecting(fn, local: dict):
    """`fn` reading its own draw names, fed from the shared ones."""
    if not local:
        return fn

    def g(values, period):
        return fn(
            {**values, **{d2: values[d1] for d2, d1 in local.items() if d1 in values}},
            period,
        )

    return g


class _Recording:
    def __init__(self, flat, seen, prefix=()):
        self.flat, self.seen, self.prefix = flat, seen, prefix

    def __getitem__(self, k):
        v = self.flat[k]
        if hasattr(v, "keys") and not hasattr(v, "shape"):
            return _Recording(v, self.seen, (*self.prefix, k))
        self.seen.add((*self.prefix, k))
        return v


def _key_factors(ir: BellmanIR, flat) -> list[str]:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from . import params as P

    def key(f):
        if f.fn is None or f.table is not None or f.coords or f.kind == "read":
            return None
        # sorted, so the jaxpr's inputs come in the same order for both targets
        scope = tuple(
            sorted(
                a
                for a in set(f.scope) | set(ir.exact_scopes.get(f.id, ()))
                if a != f.out_var
            )
        )
        seen: set = set()
        xs = [jnp.asarray(np.asarray(ir.vars[v].values)[0]) for v in scope]
        try:
            with P.runtime(_Recording(flat, seen)):
                closed = jax.make_jaxpr(
                    lambda period, *xs: f.fn(dict(zip(scope, xs, strict=True)), period)
                )(jnp.asarray(0, jnp.int32), *xs)
        except Exception:
            return None
        consts = tuple(
            (np.shape(c), str(np.asarray(c).dtype), np.asarray(c).tobytes())
            for c in closed.consts
        )
        return (
            f.kind,
            f.interp,
            f.pinned,
            f.out_var,
            tuple(sorted(scope)),
            str(closed.jaxpr),
            consts,
            frozenset(seen),
        )

    first: dict = {}
    shared = []
    for f in ir.factors:
        if f.block is None:
            continue
        f.key = key(f)
        if f.key is None:
            continue
        if f.key in first and first[f.key].block != f.block:
            shared.append(f"{f.id}={first[f.key].id}")
        first.setdefault(f.key, f)
    return shared


# --------------------------------------------------------------------------- legality the planner queries


def legal_action_orders(ir: BellmanIR) -> list[tuple[str, ...]]:
    """Every order in which the actions may be maxed out one at a time.

    Max-plus reductions over different actions commute, so any order is exact, except
    that under taste shocks the continuous actions (`eliminate_first`) are maxed out
    before the smoothed max over the discrete ones: max and log-sum-exp do not commute.
    """
    import itertools

    first = set(ir.eliminate_first)
    return [
        o
        for o in itertools.permutations(ir.actions)
        if not first or all(a in first for a in o[: len(first)])
    ] or [()]


def joint_action_groups(ir: BellmanIR) -> tuple:
    """The reductions when actions are not eliminated one at a time.

    One joint reduction over all actions, or, under taste shocks, the continuous ones
    jointly first and then the discrete ones (see `legal_action_orders`).
    """
    first = tuple(a for a in ir.actions if a in ir.eliminate_first)
    rest = tuple(a for a in ir.actions if a not in ir.eliminate_first)
    if first:
        return tuple(g for g in (first, rest) if g)
    return (ir.actions,) if ir.actions else ()


def may_share(built: Factor, factor: Factor) -> bool:
    """Whether `factor` may reuse the table already built for `built` (shared_draws).

    Equal keys are equal tables, but only across target blocks: two equal factors of
    one block are both factors of its product (w * w), so each is built and multiplied.
    """
    return (
        built.key is not None
        and built.key == factor.key
        and built.block != factor.block
    )


def shared_table_id(ir: BellmanIR, factor: Factor) -> str:
    """The id of the table `factor` reads: the first factor it may share, or its own."""
    if factor.key is None:
        return factor.id
    first = next(f for f in ir.factors if f.key == factor.key)
    return first.id if may_share(first, factor) else factor.id


def table_axes(ir: BellmanIR, factor_id: str) -> tuple:
    """The axes of a factor's table (a plain read: the axes of V' it reads)."""
    f = next(f for f in ir.factors if f.id == factor_id)
    return (
        tuple(f.read_axes) if f.kind == "read" and not f.coords else tuple(f.full_scope)
    )


def mixing_groups(ir: BellmanIR, enabled: set) -> dict:
    """Targets whose expectations differ only in tables they alone carry (target_mixing).

    Two targets qualify when they sum the same draws and, after collapsing the tables
    only they have (their V', their own weights) over the draws only those tables carry,
    each is left with exactly one table besides the shared ones (the same tables, by
    shared_draws). The rest of the expectation is linear in that table and reduces only
    draws, never the states and actions the regime probabilities depend on, so
    P_a E[x_a] + P_b E[x_b] = E[P_a x_a + P_b x_b].
    Returns {block: (common table ids, ((block, own table ids, only draws), ...))}, with
    table ids as `shared_table_id` gives them.
    """
    if "target_mixing" not in enabled or "shared_draws" not in enabled:
        return {}
    by_draws: dict = {}
    for r, draws in ir.blocks.items():
        if draws:
            by_draws.setdefault(frozenset(draws), []).append(r)
    out = {}
    for blocks in by_draws.values():
        if len(blocks) < 2:
            continue
        lists = {
            b: [
                shared_table_id(ir, f)
                for f in ir.factors
                if f.block == b and f.kind in ("weight", "read")
            ]
            for b in blocks
        }
        common = [t for t in lists[blocks[0]] if all(t in lists[b] for b in blocks)]
        if not common:
            continue
        shared_axes = set().union(*(table_axes(ir, t) for t in common))
        parts = []
        for b in blocks:
            own = [t for t in lists[b] if t not in common]
            only = tuple(
                d
                for d in ir.blocks[b]
                if d not in shared_axes and any(d in table_axes(ir, t) for t in own)
            )
            if not own or (len(own) > 1 and not only):
                break
            parts.append((b, tuple(own), only))
        else:
            for b in blocks:
                out[b] = (tuple(common), tuple(parts))
    return out


def check_schedule(ir: BellmanIR, sched) -> None:
    """Raise unless a schedule override is exact: loops only over states, and widths
    that divide the axis (a loop over an action would reduce it inside the loop)."""
    for a, w in sched.loops:
        if a not in ir.states:
            msg = (
                f"a loop over {a!r} would reduce it inside the loop; loops over actions "
                "must stream the max that reduces them (Schedule.stream)"
            )
            raise IllegalOverride(msg)
        if ir.vars[a].size % w:
            raise IllegalOverride(
                f"width {w} does not divide the {a} grid ({ir.vars[a].size})"
            )
