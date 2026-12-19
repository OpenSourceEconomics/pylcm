"""additive_split: utility becomes one term per additive piece.

The utility's body is a sum of terms with parameter coefficients, followed through the
DAG and into function bodies; pieces over the same scope are merged into one term, so
each term spans only the variables it reads.
"""

import functools
import operator
from dataclasses import dataclass, replace

import jax.numpy as jnp

from _lcm.bellman_compiler.ir.facts import Atom, Facts, Term, piece_function
from _lcm.bellman_compiler.ir.graph import (
    BellmanIR,
    Factor,
    FactorFunction,
    Period,
    StaySwitch,
    VarName,
    VarValues,
)
from _lcm.bellman_compiler.ir.params import ParamAddress, Params, joined
from _lcm.bellman_compiler.rules.base import (
    Condition,
    Decision,
    GraphRule,
    GraphTarget,
    Rewritten,
    hooks_of,
)
from _lcm.bellman_compiler.rules.graph.scopes import declared_draws
from lcm.typing import FunctionName, ValueND


def _utility_facts(target: GraphTarget) -> Facts:
    ir = target.ir
    ir.factor("u0")  # the utility term must exist
    return ir.bodies[hooks_of(ir).utility]


def _one_agent(*, target: GraphTarget) -> str:
    if target.ir.collective:
        return "the members' utilities stay one term over the member axis"
    return ""


def _transparent(*, target: GraphTarget) -> str:
    if _utility_facts(target).opaque:
        return "utility is opaque: no additive facts"
    return ""


def _a_sum(*, target: GraphTarget) -> str:
    terms = _utility_facts(target).terms
    if terms is None or len(terms) <= 1:
        return "utility's body is not a sum of terms with parameter coefficients"
    return ""


def _off(*, target: GraphTarget) -> Rewritten:
    target.ir.factor("u0")  # the utility term must exist
    return target.ir, (
        Decision("additive_split", "disabled", "utility stays one term"),
    )


def _rewrite(*, target: GraphTarget) -> Rewritten:
    ir = target.ir
    hooks = hooks_of(ir)
    utility = hooks.utility
    pieces = _expand(ir=ir, name=utility, sign=1)
    # merge pieces over the same scope
    groups: dict[frozenset[VarName], list[_Piece]] = {}
    scopes: list[frozenset[VarName]] = []
    for p in pieces:
        scope = _piece_scope(ir=ir, piece=p)
        if scope not in groups:
            scopes.append(scope)
            groups[scope] = []
        groups[scope].append(p)
    new_factors: list[Factor] = []
    new_scopes: dict[str, tuple[VarName, ...]] = {}
    labels: list[str] = []
    counts: dict[FunctionName, int] = {}
    for i, scope in enumerate(scopes):
        group = groups[scope]
        functions: list[tuple[FactorFunction, int]] = []
        names = []
        for p in group:
            if p.term is None:
                fn = hooks.compose(vars=ir.vars, target=p.function)
                label = p.function
            else:
                k = counts[p.function] = counts.get(p.function, -1) + 1
                label = f"{p.function}[{k}]"
                piece = piece_function(
                    facts=ir.bodies[p.function],
                    out_ref=_traced_ref(term=p.term, label=label),
                    coefs=p.term.coefs,
                )
                fn = hooks.compose(
                    vars=ir.vars, target=label, extra=frozendict({label: piece})
                )
            functions.append((fn, p.sign))
            names.append(("- " if p.sign < 0 else "+ ") + label)
        labels += names
        fid = f"u{i}"
        described: tuple[str, ...] = ()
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
                facts=described,
                select=select,
                bodies=tuple(p.function for p in group),
            )
        )
        new_scopes[fid] = ir.order(scope)
    split = replace(
        ir,
        factors=(*new_factors, *(f for f in ir.factors if f.id != "u0")),
        exact_scopes=ir.exact_scopes | new_scopes,
        declared_scopes=ir.declared_scopes | new_scopes,
    )
    expr = " ".join(labels).lstrip("+ ")
    return split, (
        Decision(
            "additive_split",
            "applied",
            f"utility = {expr}  ->  {len(new_factors)} terms",
        ),
    )


ADDITIVE_SPLIT = GraphRule(
    name="additive_split",
    statement="u = sum_k u_k(scope_k): one term per additive piece",
    rewrite=_rewrite,
    off=_off,
    conditions=(
        Condition("one_agent", _one_agent),
        Condition("transparent", _transparent),
        Condition("a_sum", _a_sum),
    ),
)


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

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        return joined(*(fn.addresses for fn, _ in self.functions))

    def __call__(self, *, values: VarValues, period: Period, params: Params) -> ValueND:
        signed = []
        for fn, sign in self.functions:
            value = jnp.asarray(fn(values=values, period=period, params=params))
            signed.append(value if sign > 0 else -value)
        return functools.reduce(operator.add, signed)


def _expand(*, ir: BellmanIR, name: FunctionName, sign: int) -> tuple[_Piece, ...]:
    facts = ir.bodies[name]
    funcs = hooks_of(ir).funcs
    if facts.opaque or facts.terms is None or len(facts.terms) <= 1:
        return (_Piece(name, None, sign),)
    out = []
    for t in facts.terms:
        if t.origin is not None and t.origin in funcs and not t.coefs:
            out += _expand(ir=ir, name=t.origin, sign=sign * t.sign)
        else:
            out.append(_Piece(name, t, sign * t.sign))
    return tuple(out)


def _piece_scope(*, ir: BellmanIR, piece: _Piece) -> frozenset[VarName]:
    hooks = hooks_of(ir)
    if hooks.scope_mode != "exact":
        # without the exact scopes a piece spans what its function declares (or, for
        # the full product, every state and action plus the draws it reads)
        declared = set(hooks.declared(name=piece.function))
        if hooks.scope_mode == "full":
            declared = (
                set(ir.states)
                | set(ir.actions)
                | declared_draws(ir=ir, names=tuple(declared), out=None)
            )
        return frozenset(declared)
    if piece.term is None:
        return frozenset(hooks.scope(name=piece.function))
    return _inputs_scope(ir=ir, deps=piece.term.deps)


def _inputs_scope(*, ir: BellmanIR, deps: frozenset[str]) -> frozenset[VarName]:
    """Return the variables a body's inputs read: a shock's value reads its row."""
    hooks = hooks_of(ir)
    if hooks.inputs_scope is not None:
        return frozenset(hooks.inputs_scope(deps=deps))
    out: set[VarName] = set()
    for d in deps:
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
    hooks = hooks_of(ir)
    value_scope = _inputs_scope(ir=ir, deps=value_deps)
    label = f"{piece.function}.value"
    value = hooks.compose(
        vars=ir.vars,
        target=label,
        extra=frozendict({label: piece_function(facts=facts, out_ref=value_ref)}),
    )
    return StaySwitch(
        a=lhs,
        b=rhs,
        value=value,
        value_scope=ir.order(value_scope),
        sign=piece.sign,
    )
