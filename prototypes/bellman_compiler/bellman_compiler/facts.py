"""Bodies level of the IR: traced jaxprs and the facts derived from them.

Every function of a regime is traced with scalar abstract inputs, and an abstract
interpretation runs over its jaxpr. Each jaxpr variable gets an abstract value (`AV`):

- deps:   the non-parameter inputs it depends on (exact, through any primitive);
- terms:  an additive decomposition `sum_i sign_i * coef_i * t_i`, where the coefficients
          read only parameters (None once a non-linear primitive merges terms);
- mono:   the sign of monotonicity in each input (+1 / -1, None = unknown);
- pred:   for booleans, the comparison it came from, e.g. ("ne", "effort", "lagged_effort");
- select: `where(pred, value, 0)` with the jaxpr variable holding `value`;
- lookup: a parameter table indexed by inputs.

Dependence is derived for every primitive. All other facts need a whitelisted
primitive: a primitive without a transfer rule makes the facts of its output unknown,
and a function the user marks `opaque` keeps only its dependence.

Terms and select values remember the top-level jaxpr variable that holds them (`ref`),
so code generation can later evaluate a piece of a body on its own.
"""

import inspect
from dataclasses import dataclass, field, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend.core import ClosedJaxpr, Literal

WHITELIST = {
    "add",
    "sub",
    "neg",
    "mul",
    "div",
    "max",
    "min",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "not",
    "and",
    "or",
    "select_n",
    "convert_element_type",
    "squeeze",
    "dynamic_slice",
    "gather",
    "integer_pow",
    "pow",
    "exp",
    "log",
    "sqrt",
    "log1p",
    "jit",
    "pjit",
    "closed_call",
    "custom_jvp_call",
    "broadcast_in_dim",
    "reshape",
    "concatenate",
    "logistic",
    "expand_dims",
    "copy",
    "copy_p",
}
INCREASING = {"exp", "log", "sqrt", "log1p", "logistic"}
CMP = {"eq", "ne", "lt", "le", "gt", "ge"}
FLIP = {"eq": "ne", "ne": "eq", "lt": "ge", "ge": "lt", "le": "gt", "gt": "le"}
SHAPE_ONLY = {
    "convert_element_type",
    "squeeze",
    "broadcast_in_dim",
    "reshape",
    "expand_dims",
    "copy",
    "copy_p",
}


@dataclass(frozen=True)
class Term:
    """One additive term: `sign * prod(coefs) * value(ref)`."""

    deps: frozenset
    ref: Any = None  # top-level jaxpr var (or invar) holding the term's value
    sign: int = 1
    coefs: tuple = ()  # param-only jaxpr vars / literals multiplied in ("inv", x) divides
    origin: str | None = None  # the term is exactly this input


@dataclass(frozen=True)
class AV:
    deps: frozenset = frozenset()
    terms: tuple | None = ()  # () = parameter-only constant
    mono: dict | None = field(default=None, hash=False, compare=False)
    pred: tuple | None = None
    select: tuple | None = None  # (pred, value_ref, value_deps)
    lookup: tuple | None = None  # (index deps,)
    zero: bool = False
    sign: int | None = None  # known sign of a constant
    origin: str | None = None
    ref: Any = None


def _param_only(v: AV) -> bool:
    return not v.deps


def _lit(x) -> AV:
    val = np.asarray(x.val)
    if val.size != 1:
        return AV()
    s = float(val.reshape(()))
    return AV(zero=(s == 0), sign=(1 if s > 0 else -1 if s < 0 else 0), ref=x)


def _single(deps, ref) -> tuple:
    return (Term(frozenset(deps), ref),) if deps else ()


def _combine_mono(a: AV, b: AV, flip_b: bool = False) -> dict | None:
    if a.mono is None or b.mono is None:
        return None
    out = dict(a.mono)
    for k, s in b.mono.items():
        s = None if s is None else (-s if flip_b else s)
        out[k] = None if (k in out and out[k] != s) else s
    return out


def _scale(v: AV, coef: AV, *, divide: bool = False, ref=None) -> AV:
    """`v * coef` (or `v / coef`) where `coef` reads only parameters."""
    if coef.sign in (1, -1) and v.mono is not None:
        mono = {k: (None if s is None else s * coef.sign) for k, s in v.mono.items()}
    else:
        mono = dict.fromkeys(v.deps)
    c = ("inv", coef.ref) if divide else coef.ref
    if v.terms is None or coef.ref is None:
        terms = None if v.terms is None else _single(v.deps, ref)
    else:
        terms = tuple(replace(t, coefs=(*t.coefs, c), origin=None) for t in v.terms)
    return AV(deps=v.deps, terms=terms, mono=mono, ref=ref)


def _merged(*vs: AV, mono=None, ref=None) -> AV:
    deps = frozenset().union(*(v.deps for v in vs))
    return AV(deps=deps, terms=_single(deps, ref), mono=mono, ref=ref)


def _transfer(p: str, ins: list[AV], ref) -> AV:
    if p in ("add", "sub"):
        a, b = ins
        bt = b.terms
        if p == "sub" and bt is not None:
            bt = tuple(replace(t, sign=-t.sign) for t in bt)
        terms = None if a.terms is None or bt is None else a.terms + bt
        return AV(
            deps=a.deps | b.deps,
            terms=terms,
            mono=_combine_mono(a, b, p == "sub"),
            ref=ref,
        )
    if p == "neg":
        a = ins[0]
        terms = (
            None
            if a.terms is None
            else tuple(replace(t, sign=-t.sign) for t in a.terms)
        )
        mono = (
            None
            if a.mono is None
            else {k: (None if s is None else -s) for k, s in a.mono.items()}
        )
        return AV(deps=a.deps, terms=terms, mono=mono, ref=ref)
    if p in ("mul", "div"):
        a, b = ins
        if _param_only(b):
            return _scale(a, b, divide=(p == "div"), ref=ref)
        if _param_only(a) and p == "mul":
            return _scale(b, a, ref=ref)
        return _merged(a, b, ref=ref)
    if p in ("max", "min"):
        a, b = ins
        if _param_only(b):
            return AV(deps=a.deps, terms=_single(a.deps, ref), mono=a.mono, ref=ref)
        if _param_only(a):
            return AV(deps=b.deps, terms=_single(b.deps, ref), mono=b.mono, ref=ref)
        return _merged(a, b, mono=_combine_mono(a, b), ref=ref)
    if p in CMP:
        a, b = ins
        deps = a.deps | b.deps
        side = lambda v: v.origin or tuple(sorted(v.deps))
        return AV(
            deps=deps, terms=_single(deps, ref), pred=(p, side(a), side(b)), ref=ref
        )
    if p == "not":
        a = ins[0]
        pred = (FLIP[a.pred[0]], *a.pred[1:]) if a.pred and a.pred[0] in FLIP else None
        return AV(deps=a.deps, terms=a.terms, pred=pred, ref=ref)
    if p in ("and", "or"):
        a, b = ins
        deps = a.deps | b.deps
        return AV(deps=deps, terms=_single(deps, ref), ref=ref)
    if p == "select_n":
        which, *cases = ins
        deps = frozenset().union(which.deps, *(c.deps for c in cases))
        out = AV(deps=deps, terms=_single(deps, ref), ref=ref)
        if which.pred and len(cases) == 2 and any(c.zero for c in cases):
            # select_n(p, case_if_false, case_if_true)
            if cases[0].zero:
                cond, other = which.pred, cases[1]
            else:
                cond, other = (FLIP[which.pred[0]], *which.pred[1:]), cases[0]
            out = replace(out, select=(cond, other.ref, other.deps))
        return out
    if p in SHAPE_ONLY:
        return replace(ins[0], ref=ref if ins[0].ref is None else ins[0].ref)
    if p in ("dynamic_slice", "gather"):
        deps = frozenset().union(*(v.deps for v in ins))
        return AV(
            deps=deps, terms=_single(deps, ref), lookup=(tuple(sorted(deps)),), ref=ref
        )
    if p in INCREASING:
        a = ins[0]
        return AV(deps=a.deps, terms=_single(a.deps, ref), mono=a.mono, ref=ref)
    return _merged(*ins, ref=ref)


def _lift(av: AV, ref) -> AV:
    """Give the output of a nested jaxpr the outer variable that holds it.

    Terms born inside the nested jaxpr have no top-level variable, so they are merged
    into one term held by the outer variable (the function is then split less finely).
    """
    terms = av.terms
    if terms is not None and any(t.ref is None for t in terms):
        terms = (Term(av.deps, ref),) if av.deps else ()
    select = av.select if (av.select is None or av.select[1] is not None) else None
    return replace(
        av, terms=terms, select=select, ref=ref if ref is not None else av.ref
    )


def _eval(jaxpr, in_avs: list[AV], report: dict, *, top: bool) -> list[AV]:
    env: dict = {}

    def read(x):
        return _lit(x) if isinstance(x, Literal) else env[x]

    for var, av in zip(jaxpr.invars, in_avs, strict=True):
        if top:
            terms = (
                av.terms
                if av.terms is None
                else tuple(replace(t, ref=var) for t in av.terms)
            )
            av = replace(av, ref=var, terms=terms)
        env[var] = av
    for var in jaxpr.constvars:
        env[var] = AV(ref=var if top else None)
    for eqn in jaxpr.eqns:
        p = eqn.primitive.name
        ins = [read(x) for x in eqn.invars]
        sub = eqn.params.get("jaxpr") or eqn.params.get("call_jaxpr")
        if sub is not None:
            sub = getattr(sub, "jaxpr", sub)
            outs = [
                _lift(av, ov if top else None)
                for ov, av in zip(
                    eqn.outvars, _eval(sub, ins, report, top=False), strict=True
                )
            ]
        elif p not in WHITELIST or len(eqn.outvars) != 1:
            # dependence only: every output depends on every input
            if p not in WHITELIST:
                report.setdefault("unsupported", set()).add(p)
            outs = [_merged(*ins, ref=(ov if top else None)) for ov in eqn.outvars]
        else:
            outs = [_transfer(p, ins, eqn.outvars[0] if top else None)]
        for var, av in zip(eqn.outvars, outs, strict=True):
            if top and av.ref is None:
                av = replace(av, ref=var)
            env[var] = av
    return [read(x) for x in jaxpr.outvars]


@dataclass
class Facts:
    """What the compiler knows about one function's body."""

    name: str
    signature: list
    closed: ClosedJaxpr
    scope: frozenset  # direct dependence on inputs (variables and DAG nodes)
    terms: tuple | None
    mono: dict | None
    pred: tuple | None
    select: tuple | None
    lookup: tuple | None
    origin: str | None
    unsupported: set
    opaque: bool = False
    param_keys: tuple = ()  # (regime, key) of the jaxpr's trailing parameter inputs

    def describe(self) -> list[str]:
        out = []
        if self.opaque:
            out.append("opaque (user override)")
        if self.terms is not None and len(self.terms) > 1:
            parts = [
                ("-" if t.sign < 0 else "+") + "(" + ", ".join(sorted(t.deps)) + ")"
                for t in self.terms
            ]
            out.append("additive " + " ".join(parts))
        if self.select is not None:
            (op, lhs, rhs), _, vdeps = self.select
            out.append(
                f"select({lhs} {'!=' if op == 'ne' else op} {rhs}, "
                f"value over ({', '.join(sorted(vdeps))}), else 0)"
            )
        elif self.pred is not None:
            op, lhs, rhs = self.pred
            if op in ("ge", "le", "gt", "lt"):
                lhs_s = lhs if isinstance(lhs, str) else "g(" + ", ".join(lhs) + ")"
                rhs_s = rhs if isinstance(rhs, str) else "g(" + ", ".join(rhs) + ")"
                out.append(f"bound({lhs_s} {op} {rhs_s})")
        if self.mono:
            known = {k: v for k, v in self.mono.items() if v is not None}
            if known:
                out.append(
                    "monotone("
                    + ", ".join(
                        f"{k}{'+' if v > 0 else '-'}" for k, v in sorted(known.items())
                    )
                    + ")"
                )
        if self.lookup is not None:
            out.append("table lookup")
        if self.origin is not None:
            out.append(f"identity({self.origin})")
        if self.unsupported:
            out.append(f"no rule for {sorted(self.unsupported)}: dependence only")
        return out


def trace(fn, signature: list, dtypes: dict) -> tuple[ClosedJaxpr, tuple]:
    """Trace `fn` with scalar inputs; runtime parameters become trailing jaxpr inputs.

    A parameter read through `params.get` would otherwise enter the jaxpr as a constant
    with its value at lowering, and anything evaluated from the jaxpr (additive pieces,
    stay/switch values) would keep that value forever. So the body is traced once to
    record which parameters it reads, and again with those as inputs. Returns the
    closed jaxpr and the (regime, key) of each trailing input.
    """
    from . import params as P

    avals = [jax.ShapeDtypeStruct((), dtypes.get(a, jnp.float64)) for a in signature]

    def call(*xs):
        return fn(**dict(zip(signature, xs, strict=True)))

    if P.current() is None:
        return jax.make_jaxpr(call)(*avals), ()
    with P.recording() as seen:
        jax.make_jaxpr(call)(*avals)
    keys, specs = [], []
    for k in dict.fromkeys(seen):
        v = P.get(*k)
        if hasattr(v, "shape") and hasattr(
            v, "dtype"
        ):  # arrays; structured leaves stay
            keys.append(k)
            specs.append(jax.ShapeDtypeStruct(np.shape(v), v.dtype))
    n = len(signature)

    def call_with_params(*args):
        with P.overriding(dict(zip(keys, args[n:], strict=True))):
            return call(*args[:n])

    return jax.make_jaxpr(call_with_params)(*avals, *specs), tuple(keys)


def analyze(name: str, fn, *, inputs: set, dtypes: dict, opaque: bool = False) -> Facts:
    """Trace `fn` with scalar inputs and derive its facts.

    `inputs` are the arguments that carry grid axes or are other DAG nodes; every other
    argument (parameters, `period`) is treated as a parameter.
    """
    sig = list(inspect.signature(fn).parameters)
    closed, param_keys = trace(fn, sig, dtypes)
    avs = []
    for a in sig:
        if a in inputs:
            avs.append(
                AV(
                    deps=frozenset({a}),
                    terms=(Term(frozenset({a}), None, origin=a),),
                    mono={a: 1},
                    origin=a,
                )
            )
        else:
            avs.append(AV())
    avs += [AV() for _ in param_keys]  # runtime parameters: no grid axes
    report: dict = {}
    (out,) = _eval(closed.jaxpr, avs, report, top=True)
    # input terms reference their invars
    inv = dict(zip(sig, closed.jaxpr.invars[: len(sig)], strict=True))
    terms = out.terms
    if terms is not None:
        terms = tuple(
            replace(t, ref=inv[t.origin]) if t.ref is None and t.origin else t
            for t in terms
        )
    mono = (
        None
        if out.mono is None
        else {k: v for k, v in out.mono.items() if k in out.deps}
    )
    facts = Facts(
        name,
        sig,
        closed,
        out.deps,
        terms,
        mono,
        out.pred,
        out.select,
        out.lookup,
        out.origin,
        report.get("unsupported", set()),
        param_keys=param_keys,
    )
    if opaque:
        facts = Facts(
            name,
            sig,
            closed,
            out.deps,
            _single(out.deps, None),
            None,
            None,
            None,
            None,
            None,
            set(),
            opaque=True,
            param_keys=param_keys,
        )
    return facts


def piece_function(facts: Facts, out_ref, *, sign: int = 1, coefs: tuple = ()):
    """A function with the original signature that returns one value of the body.

    Evaluates the traced jaxpr with its outputs replaced by `out_ref` (and the
    coefficient variables), so a split function runs exactly the operations of its
    body that produce that piece.
    """
    closed = facts.closed
    jaxpr = closed.jaxpr
    refs = [out_ref] + [c[1] if isinstance(c, tuple) else c for c in coefs]
    new = jaxpr.replace(outvars=refs)
    fun = jax.extend.core.jaxpr_as_fun(ClosedJaxpr(new, closed.consts))
    sig = facts.signature
    inv_flags = [isinstance(c, tuple) for c in coefs]

    from . import params as P

    param_keys = facts.param_keys

    def piece(**kwargs):
        # the parameters current now, not at lowering (see `trace`)
        outs = fun(*[kwargs[a] for a in sig], *[P.get(*k) for k in param_keys])
        val = outs[0]
        for flag, c in zip(inv_flags, outs[1:], strict=True):
            val = val / c if flag else val * c
        return sign * val if sign != 1 else val

    piece.__signature__ = inspect.Signature(
        [inspect.Parameter(a, inspect.Parameter.KEYWORD_ONLY) for a in sig]
    )
    piece.__name__ = f"{facts.name}_piece"
    return piece
