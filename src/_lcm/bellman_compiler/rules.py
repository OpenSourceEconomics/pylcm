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

Each rule returns `Decision`s, which the plan prints. The planner only searches and
costs: every condition under which a rewrite or a schedule is exact lives here, as a
predicate the planner calls (`legal_action_orders`, `joint_action_groups`,
`stay_switch_legal`, `may_share`, `mixing_groups`, `check_order`, `check_schedule`).
"""

import functools
import itertools
import operator
from collections.abc import Hashable, Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.bellman_compiler import params
from _lcm.bellman_compiler.facts import Atom, Facts, Term, piece_function
from _lcm.bellman_compiler.ir import (
    MEMBER,
    BellmanIR,
    Factor,
    FactorFunction,
    FactorId,
    LoweringHooks,
    Period,
    StaySwitch,
    VarName,
    VarValues,
)
from _lcm.bellman_compiler.params import FlatParamsLevel, FlatParamsView
from _lcm.certainty_equivalent import CertaintyEquivalent
from _lcm.typing import ArgumentTree
from lcm.typing import FunctionName, RegimeName, ScalarInt, ValueND

if TYPE_CHECKING:
    from _lcm.bellman_compiler.planner import Schedule
else:
    # The planner imports this module, so the claw sees a wide fallback.
    type Schedule = object

type RuleName = Literal[
    "scopes",
    "declared_scopes",
    "additive_split",
    "split_reads",
    "early_expectation",
    "elimination_order",
    "stay_switch_split",
    "shared_draws",
    "target_mixing",
]

ALL_RULES: tuple[RuleName, ...] = (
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

# Renamed draws a decision lists before eliding the rest.
_SHOWN_RENAMES = 4

# Per target: the common tables, and each mixed target's own tables and only-draws.
type MixingGroups = dict[
    RegimeName,
    tuple[
        tuple[FactorId, ...],
        tuple[tuple[RegimeName, tuple[FactorId, ...], tuple[VarName, ...]], ...],
    ],
]


@dataclass(frozen=True)
class Decision:
    """What a rule decided for one regime and period group."""

    rule: str
    """The rule."""

    status: Literal["applied", "refused", "disabled", "not used"]
    """Whether the rule applied."""

    detail: str
    """Why, and what it changed."""


class IllegalOverrideError(Exception):
    """An override asks for a rewrite whose conditions do not hold."""


def apply_scopes(
    *, ir: BellmanIR, enabled: bool, declared: bool = True
) -> list[Decision]:
    """Give every factor its scope: exact, declared, or the full product.

    - `scopes` (exact): the variables the body reads, from its traced jaxpr;
    - `declared_scopes` (the baseline when `scopes` is off): the variables the body
      may read, from the declared arguments of its functions through the DAG, fed
      draws included. Known when the model is built, and an upper bound of the exact
      scope, so the exact scope is checked against it;
    - both off: every state and action, as `GridSearch` evaluates the regime, plus the
      draws the body is declared to read (a fed draw is not a state or action).
    """
    mode = "exact" if enabled else ("declared" if declared else "full")
    _hooks(ir).scope_mode = mode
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
            f.scope = ir.order(
                set(ir.states)
                | set(ir.actions)
                | _declared_draws(ir=ir, names=ir.declared_scopes[f.id], out=f.out_var)
                | ({MEMBER} & set(ir.declared_scopes[f.id]))
            )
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


def apply_additive_split(*, ir: BellmanIR, enabled: bool) -> list[Decision]:
    """Split utility into one term per additive piece over a distinct scope."""
    ir.factor("u0")  # the utility term must exist
    if not enabled:
        return [Decision("additive_split", "disabled", "utility stays one term")]
    hooks = _hooks(ir)
    utility = hooks.utility
    facts = ir.bodies[utility]
    refusal = _additive_split_refusal(ir=ir, facts=facts)
    if refusal:
        return [Decision("additive_split", "refused", refusal)]
    pieces = _expand(ir=ir, name=utility, sign=1)
    # merge pieces over the same scope
    groups: dict[frozenset[VarName], list[_Piece]] = {}
    for p in pieces:
        groups.setdefault(_piece_scope(ir=ir, piece=p), []).append(p)
    new_factors: list[Factor] = []
    labels: list[str] = []
    counts: dict[FunctionName, int] = {}
    for i, (scope, group) in enumerate(groups.items()):
        functions: list[tuple[FactorFunction, int]] = []
        names = []
        for p in group:
            if p.term is None:
                fn = hooks.compose(target=p.function)
                label = p.function
            else:
                k = counts[p.function] = counts.get(p.function, -1) + 1
                label = f"{p.function}[{k}]"
                piece = piece_function(
                    facts=ir.bodies[p.function],
                    out_ref=_traced_ref(term=p.term, label=label),
                    coefs=p.term.coefs,
                )
                fn = hooks.compose(target=label, extra={label: piece})
            functions.append((fn, p.sign))
            names.append(("- " if p.sign < 0 else "+ ") + label)
        labels += names
        fid = f"u{i}"
        described: list[str] = []
        select = None
        if len(group) == 1 and group[0].term is None:
            body = ir.bodies[group[0].function]
            described = body.describe()
            if body.select is not None:
                select = _select_candidate(ir=ir, piece=group[0], facts=body)
        new_factors.append(
            Factor(
                fid,
                "term",
                " ".join(names).lstrip("+ "),
                ir.order(scope),
                fn=SignedSum(functions=tuple(functions)),
                facts=tuple(described),
                select=select,
                bodies=tuple(p.function for p in group),
            )
        )
        ir.exact_scopes[fid] = tuple(scope)
        ir.declared_scopes[fid] = tuple(scope)
    ir.factors[:] = new_factors + [f for f in ir.factors if f.id != "u0"]
    expr = " ".join(labels).lstrip("+ ")
    return [
        Decision(
            "additive_split",
            "applied",
            f"utility = {expr}  ->  {len(new_factors)} terms",
        )
    ]


def _additive_split_refusal(*, ir: BellmanIR, facts: Facts) -> str:
    """Return why the utility cannot be split into terms, or an empty string."""
    if ir.collective:
        return "the members' utilities stay one term over the member axis"
    if facts.opaque:
        return "utility is opaque: no additive facts"
    if facts.terms is None or len(facts.terms) <= 1:
        return "utility's body is not a sum of terms with parameter coefficients"
    return ""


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
    seen_action = None
    for v in order:
        if v in actions:
            seen_action = seen_action or v
        elif seen_action is not None:
            msg = (
                f"elimination_order moves the expectation over {v!r} outside the max "
                f"over {seen_action!r}: E[max] != max E[], an expectation must stay "
                "inside every max"
            )
            raise IllegalOverrideError(msg)
    first = set(ir.eliminate_first)
    if first:
        later = [a for a in action_order if a not in first]
        if later and any(
            a in first for a in action_order[action_order.index(later[0]) :]
        ):
            msg = (
                f"elimination_order reduces {later[0]!r} before {sorted(first)}: under "
                "taste shocks the continuous actions are maxed out before the smoothed "
                "max over the discrete ones, and the two do not commute"
            )
            raise IllegalOverrideError(msg)
    return tuple(v for v in order if v in draws), action_order


def apply_shared_draws(
    *, ir: BellmanIR, enabled: bool, flat: FlatParamsView
) -> list[Decision]:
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
    blocks = list(ir.blocks)
    rename: dict[VarName, VarName] = {}
    for i, b in enumerate(blocks[1:], 1):
        taken: set[VarName] = set()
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
    _rename_draws(ir=ir, rename=rename)
    keyed = _key_factors(ir=ir, flat=flat)
    shared = sorted({f"{d2} = {d1}" for d2, d1 in rename.items()})
    return [
        Decision(
            "shared_draws",
            "applied",
            f"{len(rename)} draws renamed ({'; '.join(shared[:_SHOWN_RENAMES])}"
            f"{' …' if len(shared) > _SHOWN_RENAMES else ''}); tables shared: "
            + (", ".join(keyed) if keyed else "none"),
        )
    ]


def legal_action_orders(ir: BellmanIR) -> list[tuple[VarName, ...]]:
    """Return every order in which the actions may be maxed out one at a time.

    Max-plus reductions over different actions commute, so any order is exact, except
    that under taste shocks the continuous actions (`eliminate_first`) are maxed out
    before the smoothed max over the discrete ones: max and log-sum-exp do not commute.
    """
    first = set(ir.eliminate_first)
    return [
        o
        for o in itertools.permutations(ir.actions)
        if not first or all(a in first for a in o[: len(first)])
    ] or [()]


def joint_action_groups(ir: BellmanIR) -> tuple[tuple[VarName, ...], ...]:
    """Return the reductions when actions are not eliminated one at a time.

    One joint reduction over all actions, or, under taste shocks, the continuous ones
    jointly first and then the discrete ones (see `legal_action_orders`).
    """
    first = tuple(a for a in ir.actions if a in ir.eliminate_first)
    rest = tuple(a for a in ir.actions if a not in ir.eliminate_first)
    if first:
        return tuple(g for g in (first, rest) if g)
    return (ir.actions,) if ir.actions else ()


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


@dataclass(frozen=True)
class _Piece:
    function: FunctionName
    """The function the piece belongs to."""

    term: Term | None
    """The term inside the function's body; None for the whole function."""

    sign: int
    """The piece's sign in the utility."""


def _traced_ref(*, term: Term, label: str) -> Atom:
    """Return the jaxpr value a split term reads; every split term has one."""
    if term.ref is None:
        msg = f"{label}: a split term without a traced value"
        raise ValueError(msg)
    return term.ref


@dataclass(frozen=True, eq=False)
class SignedSum:
    """A term factor's function: the signed sum of its pieces."""

    functions: tuple[tuple[FactorFunction, int], ...]

    def __call__(self, *, values: VarValues, period: Period) -> ValueND:
        signed = []
        for fn, sign in self.functions:
            value = jnp.asarray(fn(values=values, period=period))
            signed.append(value if sign > 0 else -value)
        return functools.reduce(operator.add, signed)


@dataclass(frozen=True, eq=False)
class _Injecting:
    """A factor function reading its own draw names, fed from the shared ones."""

    fn: FactorFunction
    local: Mapping[VarName, VarName]

    def __call__(self, *, values: VarValues, period: Period) -> ArgumentTree:
        fed = {d2: values[d1] for d2, d1 in self.local.items() if d1 in values}
        return self.fn(values={**values, **fed}, period=period)


# A parameter leaf, or a recording view of the level below.
type _Recorded = ValueND | _Recording


class _Recording(Mapping[str, _Recorded]):
    """A read-only view of the flat parameters that records every leaf read.

    A `Mapping`, as `params.runtime` requires: its parameter check refuses anything
    else, and the refusal would leave every factor unkeyed and no table shared.
    """

    def __init__(
        self,
        *,
        flat: FlatParamsView | FlatParamsLevel,
        seen: set[tuple[str, ...]],
        prefix: tuple[str, ...] = (),
    ) -> None:
        self.flat = flat
        self.seen = seen
        self.prefix = prefix

    def __getitem__(self, key: str) -> _Recorded:
        value = self.flat[key]
        if hasattr(value, "keys") and not hasattr(value, "shape"):
            level = cast("FlatParamsLevel", value)
            return type(self)(flat=level, seen=self.seen, prefix=(*self.prefix, key))
        self.seen.add((*self.prefix, key))
        return cast("ValueND", value)

    def __iter__(self) -> Iterator[str]:
        return iter(self.flat)

    def __len__(self) -> int:
        return len(self.flat)


def _hooks(ir: BellmanIR) -> LoweringHooks:
    if ir.hooks is None:
        msg = f"{ir.regime}: the IR has no front-end hooks"
        raise RuntimeError(msg)
    return ir.hooks


def _declared_draws(
    *, ir: BellmanIR, names: tuple[VarName, ...], out: VarName | None
) -> set[VarName]:
    return {v for v in names if v in ir.vars and ir.vars[v].kind == "draw" and v != out}


def _expand(*, ir: BellmanIR, name: FunctionName, sign: int) -> list[_Piece]:
    facts = ir.bodies[name]
    funcs = _hooks(ir).funcs
    if facts.opaque or facts.terms is None or len(facts.terms) <= 1:
        return [_Piece(name, None, sign)]
    out = []
    for t in facts.terms:
        if t.origin is not None and t.origin in funcs and not t.coefs:
            out += _expand(ir=ir, name=t.origin, sign=sign * t.sign)
        else:
            out.append(_Piece(name, t, sign * t.sign))
    return out


def _piece_scope(*, ir: BellmanIR, piece: _Piece) -> frozenset[VarName]:
    hooks = _hooks(ir)
    if hooks.scope_mode != "exact":
        # without the exact scopes a piece spans what its function declares (or, for
        # the full product, every state and action plus the draws it reads)
        declared = set(hooks.declared(name=piece.function))
        if hooks.scope_mode == "full":
            declared = (
                set(ir.states)
                | set(ir.actions)
                | _declared_draws(ir=ir, names=tuple(declared), out=None)
            )
        return frozenset(declared)
    if piece.term is None:
        return frozenset(hooks.scope(name=piece.function))
    out: set[VarName] = set()
    for d in piece.term.deps:
        out |= set(hooks.scope(name=d)) if d in hooks.funcs else ({d} & hooks.variables)
    return frozenset(out)


def _select_candidate(
    *, ir: BellmanIR, piece: _Piece, facts: Facts
) -> StaySwitch | None:
    """Return a term `sign * where(a != l, value, 0)`, with `value` free of a and l."""
    if facts.select is None:
        return None
    (op, lhs, rhs), value_ref, value_deps = facts.select
    if op != "ne" or not (isinstance(lhs, str) and isinstance(rhs, str)):
        return None
    if value_ref is None:
        return None
    hooks = _hooks(ir)
    value_scope: set[VarName] = set()
    for d in value_deps:
        value_scope |= (
            set(hooks.scope(name=d)) if d in hooks.funcs else ({d} & hooks.variables)
        )
    label = f"{piece.function}.value"
    value = hooks.compose(
        target=label, extra={label: piece_function(facts=facts, out_ref=value_ref)}
    )
    return StaySwitch(
        a=lhs,
        b=rhs,
        value=value,
        value_scope=ir.order(value_scope),
        sign=piece.sign,
    )


def _rename_draws(*, ir: BellmanIR, rename: Mapping[VarName, VarName]) -> None:
    def renamed(names: tuple[VarName, ...]) -> tuple[VarName, ...]:
        return tuple(dict.fromkeys(rename.get(n, n) for n in names))

    for f in ir.factors:
        if f.block is None:
            continue
        local = {d2: d1 for d2, d1 in rename.items() if ir.vars[d2].target == f.block}
        f.scope = renamed(f.scope)
        f.out_var = rename.get(f.out_var, f.out_var) if f.out_var else None
        f.read_axes = tuple(rename.get(a, a) for a in f.read_axes)
        f.coords = tuple(
            (c[0], _injecting(fn=c[1], local=local), renamed(c[2]), *c[3:])
            for c in f.coords
        )
        if f.fn is not None and local:
            f.fn = _injecting(fn=f.fn, local=local)
        if f.id in ir.exact_scopes:
            ir.exact_scopes[f.id] = renamed(ir.exact_scopes[f.id])
        if f.id in ir.declared_scopes:
            ir.declared_scopes[f.id] = renamed(ir.declared_scopes[f.id])
    ir.blocks = {b: renamed(ds) for b, ds in ir.blocks.items()}
    for d2 in rename:
        del ir.vars[d2]


def _injecting(
    *, fn: FactorFunction, local: Mapping[VarName, VarName]
) -> FactorFunction:
    return _Injecting(fn=fn, local=local) if local else fn


def _key_factors(*, ir: BellmanIR, flat: FlatParamsView) -> list[str]:
    first: dict[Hashable, Factor] = {}
    shared = []
    for f in ir.factors:
        if f.block is None:
            continue
        f.key = _factor_key(ir=ir, factor=f, flat=flat)
        if f.key is None:
            continue
        if f.key in first and first[f.key].block != f.block:
            shared.append(f"{f.id}={first[f.key].id}")
        first.setdefault(f.key, f)
    return shared


def _factor_key(
    *, ir: BellmanIR, factor: Factor, flat: FlatParamsView
) -> Hashable | None:
    """Return what makes two factors build the same table, or None if not keyable."""
    f = factor
    if f.fn is None or f.coords or f.kind == "read":
        return None
    # sorted, so the jaxpr's inputs come in the same order for both targets
    scope = tuple(
        sorted(
            a
            for a in set(f.scope) | set(ir.exact_scopes.get(f.id, ()))
            if a != f.out_var
        )
    )
    seen: set[tuple[str, ...]] = set()
    xs = [jnp.asarray(np.asarray(ir.vars[v].values)[0]) for v in scope]
    fn: FactorFunction = f.fn

    def traced(period: ScalarInt, *values: ValueND) -> ArgumentTree:
        return fn(values=dict(zip(scope, values, strict=True)), period=period)

    try:
        with params.runtime(_Recording(flat=flat, seen=seen)):  # ty: ignore[invalid-argument-type] - each level reads through to `flat`'s own
            closed = jax.make_jaxpr(traced)(jnp.asarray(0, jnp.int32), *xs)
    except Exception:  # noqa: BLE001 - an untraceable factor is simply not shared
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
