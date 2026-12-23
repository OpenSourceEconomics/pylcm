"""Bodies level of the IR: traced jaxprs and the facts derived from them.

Every function of a regime is traced with scalar abstract inputs, and an abstract
interpretation runs over its jaxpr. Each jaxpr variable gets an abstract value
(`Abstract`):

- deps: the non-parameter inputs it depends on (exact, through any primitive);
- terms: an additive decomposition `sum_i sign_i * coef_i * t_i`, where the
  coefficients read only parameters (None once a non-linear primitive merges terms);
- mono: the sign of monotonicity in each input (+1 / -1, None = unknown);
- pred: for booleans, the comparison it came from, e.g. `("ne", "effort", "lagged")`;
- select: `where(pred, value, 0)` with the jaxpr variable holding `value`;
- lookup: a parameter table indexed by inputs.

Dependence is derived for every primitive. All other facts need a whitelisted
primitive: a primitive without a transfer rule makes the facts of its output unknown,
and a function the user marks `opaque` keeps only its dependence.

Terms and select values remember the top-level jaxpr variable that holds them (`ref`),
so code generation can later evaluate a piece of a body on its own.
"""

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from dags import get_free_arguments
from jax.extend.core import ClosedJaxpr, Jaxpr, JaxprEqn, Var, jaxpr_as_fun
from jax.extend.core import Literal as JaxprLiteral
from numpy.typing import DTypeLike

from _lcm.bellman_compiler.ir.params import (
    ParamAddress,
    Params,
    ParamValue,
    addresses_of,
    call,
)
from _lcm.typing import ArgumentTree, ReferenceName
from lcm.typing import ValueND

# Cases of a two-way `select_n`.
_BINARY = 2

# A jaxpr variable or literal.
type Atom = Var | JaxprLiteral

# What a regime function returns: an array, or a Python number for a constant.
type BodyValue = ValueND | float


@dataclass(frozen=True)
class NodeShape:
    """A structured value: a node of a joint support, or a function's output.

    The function reads it as a pytree (a mapping of arrays, say); the trace feeds one
    jaxpr input per leaf, and every leaf depends on the input as a whole.
    """

    treedef: jax.tree_util.PyTreeDef
    leaves: tuple[jax.ShapeDtypeStruct, ...]

    def example(self) -> ArgumentTree:
        """Return the abstract pytree the trace feeds the function."""
        return jax.tree.unflatten(self.treedef, self.leaves)


# How an argument is traced: a scalar of a dtype, or a structured node.
type InputSpec = DTypeLike | NodeShape


# The structure of a bare array.
_ONE_LEAF = jax.tree.structure(0)


def _n_leaves(spec: InputSpec | None) -> int:
    return len(spec.leaves) if isinstance(spec, NodeShape) else 1


# A parameter-only factor of a term; `("inv", x)` divides by `x`.
type Coefficient = Atom | tuple[Literal["inv"], Atom]

# One side of a comparison: the input it is, or the inputs it depends on.
type PredicateSide = ReferenceName | tuple[ReferenceName, ...]

# A comparison: its primitive (`"ne"`, `"le"`, ...) and its two sides.
type Predicate = tuple[str, PredicateSide, PredicateSide]

# `where(pred, value, 0)`: the predicate, the value's variable and its inputs.
type SelectFact = tuple[Predicate, Atom | None, frozenset[ReferenceName]]

# The sign of monotonicity in each input; None where unknown.
type Monotonicity = frozendict[ReferenceName, int | None]

# The (regime, flat key) of a runtime parameter a body reads.
type ParamKey = tuple[str, str]

WHITELIST = frozenset(
    {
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
)
INCREASING = frozenset({"exp", "log", "sqrt", "log1p", "logistic"})
COMPARISONS = frozenset({"eq", "ne", "lt", "le", "gt", "ge"})
FLIP = frozendict(
    {"eq": "ne", "ne": "eq", "lt": "ge", "ge": "lt", "le": "gt", "gt": "le"}
)
SHAPE_ONLY = frozenset(
    {
        "convert_element_type",
        "squeeze",
        "broadcast_in_dim",
        "reshape",
        "expand_dims",
        "copy",
        "copy_p",
    }
)


@dataclass(frozen=True)
class Term:
    """One additive term: `sign * prod(coefs) * value(ref)`."""

    deps: frozenset[ReferenceName]
    """The inputs the term depends on."""

    ref: Atom | None = None
    """The top-level jaxpr variable (or input) holding the term's value."""

    sign: int = 1
    """The term's sign."""

    coefs: tuple[Coefficient, ...] = ()
    """Parameter-only variables or literals multiplied in."""

    origin: ReferenceName | None = None
    """The input the term is exactly, if any."""


@dataclass(frozen=True)
class Abstract:
    """The abstract value of one jaxpr variable."""

    deps: frozenset[ReferenceName] = frozenset()
    """The non-parameter inputs the variable depends on."""

    terms: tuple[Term, ...] | None = ()
    """Its additive decomposition; `()` is the constant zero.

    A parameter-only value that is not known to be zero is one term with no
    dependencies, so a sum keeps it as a summand.
    """

    mono: Monotonicity | None = field(default=None, hash=False, compare=False)
    """Its monotonicity in each input."""

    pred: Predicate | None = None
    """For a Boolean: the comparison it came from."""

    select: SelectFact | None = None
    """`where(pred, value, 0)`."""

    lookup: tuple[tuple[ReferenceName, ...]] | None = None
    """A parameter table indexed by these inputs."""

    zero: bool = False
    """Whether the variable is the constant zero."""

    sign: int | None = None
    """The known sign of a constant."""

    origin: ReferenceName | None = None
    """The input the variable is exactly, if any."""

    ref: Atom | None = None
    """The jaxpr variable holding the value."""


@dataclass(frozen=True)
class Facts:
    """What the compiler knows about one function's body."""

    name: str
    """The function's name in the regime's DAG."""

    signature: tuple[ReferenceName, ...]
    """The function's arguments."""

    closed: ClosedJaxpr
    """The traced body; runtime parameters are its trailing inputs."""

    output: InputSpec
    """How the function's readers trace its output."""

    scope: frozenset[ReferenceName]
    """The inputs (variables and DAG nodes) the output depends on."""

    terms: tuple[Term, ...] | None
    """The output's additive decomposition."""

    mono: frozendict[ReferenceName, int | None] | None
    """The output's monotonicity in each input."""

    pred: Predicate | None
    """For a Boolean output: the comparison it came from."""

    select: SelectFact | None
    """For an output `where(pred, value, 0)`: its parts."""

    lookup: tuple[tuple[ReferenceName, ...]] | None
    """For an output read from a parameter table: the inputs indexing it."""

    origin: ReferenceName | None
    """The input the output is exactly, if any."""

    unsupported: frozenset[str]
    """Primitives without a transfer rule; the facts keep only dependence there."""

    opaque: bool = False
    """Whether the body is opaque by request: dependence only."""

    param_keys: tuple[ParamKey, ...] = ()
    """The (regime, key) of each of the jaxpr's trailing parameter inputs."""

    def describe(self) -> tuple[str, ...]:  # noqa: C901 - one line per kind of fact
        """Return the facts as text, one per line."""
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
            (op, lhs, rhs), _, value_deps = self.select
            out.append(
                f"select({lhs} {'!=' if op == 'ne' else op} {rhs}, "
                f"value over ({', '.join(sorted(value_deps))}), else 0)"
            )
        elif self.pred is not None:
            op, lhs, rhs = self.pred
            if op in ("ge", "le", "gt", "lt"):
                out.append(f"bound({_side(lhs)} {op} {_side(rhs)})")
        if self.mono:
            known = {k: v for k, v in self.mono.items() if v is not None}
            if known:
                signs = ", ".join(
                    f"{k}{'+' if v > 0 else '-'}" for k, v in sorted(known.items())
                )
                out.append(f"monotone({signs})")
        if self.lookup is not None:
            out.append("table lookup")
        if self.origin is not None:
            out.append(f"identity({self.origin})")
        if self.unsupported:
            out.append(f"no rule for {sorted(self.unsupported)}: dependence only")
        return tuple(out)


def analyze(
    *,
    name: str,
    fn: Callable[..., ArgumentTree],
    inputs: frozenset[ReferenceName],
    dtypes: frozendict[ReferenceName, InputSpec],
    params: Params,
    opaque: bool = False,
) -> Facts:
    """Trace `fn` with scalar inputs and derive its facts.

    Args:
        name: The function's name in the regime's DAG.
        fn: The function, parameters bound.
        inputs: The arguments that carry grid axes or are other DAG nodes; every
            other argument (parameters, `period`) is treated as a parameter.
        dtypes: The dtype of each argument, or its node shape when the argument is
            a structured node; float where missing.
        params: The parameters the trace reads; the array-valued ones `fn`
            declares become inputs of the trace.
        opaque: Whether to keep only the body's dependence.

    Returns:
        The facts of the body.
    """
    signature = tuple(get_free_arguments(fn, return_immutables=True))
    closed, param_keys, output = trace(
        fn=fn, signature=signature, dtypes=dtypes, params=params
    )
    in_abstract: list[Abstract] = []
    invars: dict[ReferenceName, Var] = {}
    position = 0
    for a in signature:
        spec = dtypes.get(a)
        if isinstance(spec, NodeShape):
            # each leaf of a structured node depends on the node, with no other facts
            in_abstract += [
                Abstract(
                    deps=frozenset({a}) if a in inputs else frozenset(), terms=None
                )
                for _ in spec.leaves
            ]
        else:
            in_abstract.append(
                Abstract(
                    deps=frozenset({a}),
                    terms=(Term(frozenset({a}), None, origin=a),),
                    mono=frozendict({a: 1}),
                    origin=a,
                )
                if a in inputs
                else Abstract(terms=_CONSTANT)
            )
            invars[a] = closed.jaxpr.invars[position]
        position += _n_leaves(spec)
    # runtime parameters, one input per leaf: constants with no grid axes
    in_abstract += [
        Abstract(terms=_CONSTANT) for _ in closed.jaxpr.invars[len(in_abstract) :]
    ]
    outs, unsupported = _evaluate(
        jaxpr=closed.jaxpr, in_abstract=tuple(in_abstract), top=True
    )
    # a structured output (a joint transition's support, a tuple of arrays) keeps only
    # its dependence, also when it holds a single array
    out = (
        outs[0]
        if not isinstance(output, NodeShape) or output.treedef == _ONE_LEAF
        else Abstract(deps=frozenset().union(*(o.deps for o in outs)), terms=None)
    )
    if opaque:
        return Facts(
            name=name,
            signature=signature,
            closed=closed,
            output=output,
            scope=out.deps,
            terms=_single(deps=out.deps, ref=None),
            mono=None,
            pred=None,
            select=None,
            lookup=None,
            origin=None,
            unsupported=frozenset(),
            opaque=True,
            param_keys=param_keys,
        )
    # input terms reference their invars
    terms = out.terms
    if terms is not None:
        terms = tuple(
            replace(t, ref=invars[t.origin]) if t.ref is None and t.origin else t
            for t in terms
        )
    mono = (
        None
        if out.mono is None
        else frozendict({k: v for k, v in out.mono.items() if k in out.deps})
    )
    return Facts(
        name=name,
        signature=signature,
        closed=closed,
        output=output,
        scope=out.deps,
        terms=terms,
        mono=mono,
        pred=out.pred,
        select=out.select,
        lookup=out.lookup,
        origin=out.origin,
        unsupported=unsupported,
        param_keys=param_keys,
    )


def trace(
    *,
    fn: Callable[..., ArgumentTree],
    signature: tuple[ReferenceName, ...],
    dtypes: frozendict[ReferenceName, InputSpec],
    params: Params,
) -> tuple[ClosedJaxpr, tuple[ParamKey, ...], InputSpec]:
    """Trace `fn` with scalar inputs; runtime parameters become trailing jaxpr inputs.

    A parameter read from `params` as it stands would enter the jaxpr as a constant
    with its value at lowering, and anything evaluated from the jaxpr (additive pieces,
    stay/switch values) would keep that value forever. So the parameters `fn` declares
    (its `addresses`) are the trace's inputs, read in their place. A structured node
    (`NodeShape`) is fed as its pytree, one jaxpr input per leaf.

    Returns:
        The closed jaxpr, the (regime, key) of each trailing input, and how the
        function's readers trace its output.
    """
    avals = [example_input(dtypes.get(a)) for a in signature]
    keys: list[ParamAddress] = []
    specs = []
    for k in addresses_of(fn):
        value = params.get(regime=k[0], key=k[1])
        leaves = jax.tree.leaves(value)
        if leaves and all(_array_like(leaf) for leaf in leaves):
            # every array leaf becomes an input, a structured parameter
            # (`MappingLeaf`, `SequenceLeaf`) one per leaf; anything else (a
            # string, a callable) is no number and stays a constant
            keys.append(k)
            specs.append(
                jax.tree.map(
                    lambda x: jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)),
                    value,
                )
            )

    # keyword-only-exempt: library-callback=jax.make_jaxpr
    def call_with_params(
        values: tuple[ArgumentTree, ...], param_values: tuple[ParamValue, ...]
    ) -> ArgumentTree:
        return call(
            fn=fn,
            params=params.replacing(frozendict(zip(keys, param_values, strict=True))),
            arguments=frozendict(zip(signature, values, strict=True)),
        )

    # the jaxpr's inputs: the arguments' leaves in order, then the parameters
    closed, output = jax.make_jaxpr(call_with_params, return_shape=True)(
        tuple(avals), tuple(specs)
    )
    return closed, tuple(keys), _output_spec(output)


def _output_spec(output: ArgumentTree) -> InputSpec:
    """Return how a function's readers trace its output.

    A scalar at each point is a dtype; an array or a pytree at each point is a node,
    which its readers see whole.
    """
    leaves, treedef = jax.tree.flatten(output)
    if treedef == _ONE_LEAF and not leaves[0].shape:
        return leaves[0].dtype
    return NodeShape(treedef=treedef, leaves=tuple(leaves))


def _array_like(leaf: object) -> bool:  # noqa: PAN001 - a parameter's leaf may be any value (a string, a callable)
    """Whether a parameter leaf is a number or an array of them."""
    return (hasattr(leaf, "shape") and hasattr(leaf, "dtype")) or isinstance(
        leaf, (bool, int, float, np.number)
    )


def param_leaves(*, keys: tuple[ParamKey, ...], params: Params) -> tuple[ValueND, ...]:
    """Return the value of each traced parameter, one entry per jaxpr input."""
    return tuple(
        leaf
        for k in keys
        for leaf in jax.tree.leaves(params.get(regime=k[0], key=k[1]))
    )


def example_input(spec: InputSpec | None) -> ArgumentTree:
    """Return the abstract value the trace feeds one argument."""
    if isinstance(spec, NodeShape):
        return spec.example()
    return jax.ShapeDtypeStruct(
        (), spec if spec is not None else jnp.result_type(float)
    )


class Piece:
    """One value of a traced body, as a function with the body's signature.

    Evaluates the traced jaxpr with its outputs replaced by `out_ref` (and the
    coefficient variables), so a split function runs exactly the operations of its
    body that produce that piece. The body's parameters are read from the `Params`
    of the call, not those of the lowering (see `trace`).
    """

    def __init__(
        self,
        *,
        facts: Facts,
        out_ref: Atom,
        sign: int = 1,
        coefs: tuple[Coefficient, ...] = (),
    ) -> None:
        closed = facts.closed
        # the body's value, of which the piece is a summand: a shape-only op after
        # the sum (a `squeeze` after a slice) leaves the piece's own value with
        # another shape
        self.shape = tuple(getattr(closed.jaxpr.outvars[0].aval, "shape", ()))
        refs = [out_ref] + [c[1] if isinstance(c, tuple) else c for c in coefs]
        self.fun = jaxpr_as_fun(
            ClosedJaxpr(closed.jaxpr.replace(outvars=refs), closed.consts)
        )
        self.arguments = facts.signature
        self.divides = tuple(isinstance(c, tuple) for c in coefs)
        self.addresses: tuple[ParamAddress, ...] = facts.param_keys
        self.sign = sign
        self.__signature__ = inspect.Signature(
            [
                inspect.Parameter(a, inspect.Parameter.KEYWORD_ONLY)
                for a in facts.signature
            ]
        )
        self.__name__ = f"{facts.name}_piece"

    def __call__(self, params: Params, /, **kwargs: ArgumentTree) -> BodyValue:
        outs = self.fun(
            # a structured node enters the jaxpr as its leaves
            *[leaf for a in self.arguments for leaf in jax.tree.leaves(kwargs[a])],
            *param_leaves(keys=self.addresses, params=params),
        )
        # an output that is a literal (a constant summand) comes back as a host value
        outs = [jnp.asarray(o) for o in outs]
        value = outs[0]
        for divide, c in zip(self.divides, outs[1:], strict=True):
            value = value / c if divide else value * c
        value = _shaped(value=value, shape=self.shape)
        return self.sign * value if self.sign != 1 else value


def piece_function(
    *, facts: Facts, out_ref: Atom, sign: int = 1, coefs: tuple[Coefficient, ...] = ()
) -> Piece:
    """Return one value of the body as a function with the body's signature."""
    return Piece(facts=facts, out_ref=out_ref, sign=sign, coefs=coefs)


def _shaped(*, value: BodyValue, shape: tuple[int, ...]) -> BodyValue:
    """Return a piece's value with the shape of the body's value it is a summand of.

    Between a piece and the body's value lie only the sum (which broadcasts) and
    shape-only ops, none of which reorders entries: a value with as many entries is
    reshaped, and one with fewer is broadcast.
    """
    value = jnp.asarray(value)
    if value.shape == shape:
        return value
    if value.size == math.prod(shape):
        return jnp.reshape(value, shape)
    return jnp.broadcast_to(value, shape)


def _side(side: PredicateSide) -> str:
    return side if isinstance(side, str) else "g(" + ", ".join(side) + ")"


def _param_only(value: Abstract) -> bool:
    return not value.deps


def _literal(x: JaxprLiteral) -> Abstract:
    value = np.asarray(x.val)
    if value.size != 1:
        return Abstract()
    s = float(value.reshape(()))
    return Abstract(
        terms=() if s == 0 else _single(deps=frozenset(), ref=x),
        zero=(s == 0),
        sign=(1 if s > 0 else -1 if s < 0 else 0),
        ref=x,
    )


def _single(*, deps: frozenset[ReferenceName], ref: Atom | None) -> tuple[Term, ...]:
    """Return the value as one term; a parameter-only one is a constant term."""
    return (Term(frozenset(deps), ref),)


# a parameter-only input or constant: one constant term, its variable set at the top
_CONSTANT = (Term(frozenset()),)


def _combine_mono(
    *, a: Abstract, b: Abstract, flip_b: bool = False
) -> Monotonicity | None:
    if a.mono is None or b.mono is None:
        return None
    out = dict(a.mono)
    for k, s in b.mono.items():
        signed = None if s is None else (-s if flip_b else s)
        out[k] = None if (k in out and out[k] != signed) else signed
    return frozendict(out)


def _scale(
    *, value: Abstract, coef: Abstract, divide: bool = False, ref: Atom | None
) -> Abstract:
    """Return `value * coef` (or `value / coef`) where `coef` reads only parameters."""
    if coef.sign in (1, -1) and value.mono is not None:
        mono = frozendict(
            {k: (None if s is None else s * coef.sign) for k, s in value.mono.items()}
        )
    else:
        mono = frozendict.fromkeys(value.deps)
    c = ("inv", coef.ref) if divide else coef.ref
    if value.terms is None or coef.ref is None:
        terms = None if value.terms is None else _single(deps=value.deps, ref=ref)
    else:
        terms = tuple(replace(t, coefs=(*t.coefs, c), origin=None) for t in value.terms)
    return Abstract(deps=value.deps, terms=terms, mono=mono, ref=ref)


def _merged(
    *values: Abstract, mono: Monotonicity | None = None, ref: Atom | None = None
) -> Abstract:
    deps = frozenset().union(*(v.deps for v in values))
    return Abstract(deps=deps, terms=_single(deps=deps, ref=ref), mono=mono, ref=ref)


def _transfer(  # noqa: C901, PLR0911, PLR0912 - one transfer rule per primitive
    *, primitive: str, ins: tuple[Abstract, ...], ref: Atom | None
) -> Abstract:
    """Return the abstract output of one whitelisted primitive."""
    p = primitive
    if p in ("add", "sub"):
        a, b = ins
        b_terms = b.terms
        if p == "sub" and b_terms is not None:
            b_terms = tuple(replace(t, sign=-t.sign) for t in b_terms)
        terms = None if a.terms is None or b_terms is None else a.terms + b_terms
        return Abstract(
            deps=a.deps | b.deps,
            terms=terms,
            mono=_combine_mono(a=a, b=b, flip_b=p == "sub"),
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
            else frozendict({k: (None if s is None else -s) for k, s in a.mono.items()})
        )
        return Abstract(deps=a.deps, terms=terms, mono=mono, ref=ref)
    if p in ("mul", "div"):
        a, b = ins
        if _param_only(b):
            return _scale(value=a, coef=b, divide=(p == "div"), ref=ref)
        if _param_only(a) and p == "mul":
            return _scale(value=b, coef=a, ref=ref)
        return _merged(a, b, ref=ref)
    if p in ("max", "min"):
        a, b = ins
        if _param_only(b):
            return Abstract(
                deps=a.deps, terms=_single(deps=a.deps, ref=ref), mono=a.mono, ref=ref
            )
        if _param_only(a):
            return Abstract(
                deps=b.deps, terms=_single(deps=b.deps, ref=ref), mono=b.mono, ref=ref
            )
        return _merged(a, b, mono=_combine_mono(a=a, b=b), ref=ref)
    if p in COMPARISONS:
        a, b = ins
        deps = a.deps | b.deps
        return Abstract(
            deps=deps,
            terms=_single(deps=deps, ref=ref),
            pred=(p, _predicate_side(a), _predicate_side(b)),
            ref=ref,
        )
    if p == "not":
        a = ins[0]
        pred = (FLIP[a.pred[0]], *a.pred[1:]) if a.pred and a.pred[0] in FLIP else None
        return Abstract(
            deps=a.deps, terms=_single(deps=a.deps, ref=ref), pred=pred, ref=ref
        )
    if p in ("and", "or"):
        a, b = ins
        deps = a.deps | b.deps
        return Abstract(deps=deps, terms=_single(deps=deps, ref=ref), ref=ref)
    if p == "select_n":
        which, *cases = ins
        deps = frozenset().union(which.deps, *(c.deps for c in cases))
        out = Abstract(deps=deps, terms=_single(deps=deps, ref=ref), ref=ref)
        if which.pred and len(cases) == _BINARY and any(c.zero for c in cases):
            # `select_n` takes the predicate, then the false case, then the true one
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
        return Abstract(
            deps=deps,
            terms=_single(deps=deps, ref=ref),
            lookup=(tuple(sorted(deps)),),
            ref=ref,
        )
    if p in INCREASING:
        a = ins[0]
        return Abstract(
            deps=a.deps, terms=_single(deps=a.deps, ref=ref), mono=a.mono, ref=ref
        )
    return _merged(*ins, ref=ref)


# Primitives that call a nested jaxpr once, so its facts are the call's. Every other
# primitive with a nested jaxpr (`scan`, `while`, `cond`) keeps dependence only.
_CALLS = frozenset(
    {"jit", "pjit", "closed_call", "core_call", "custom_jvp_call", "custom_vjp_call"}
)


def _lossy_cast(eqn: JaxprEqn) -> bool:
    """Whether a cast can change a value: to an integer or Boolean, or to fewer bits.

    Widening casts (Boolean to number, integer to float, float to a wider float) keep
    every value, so the cast is shape-only.
    """
    if eqn.primitive.name != "convert_element_type":
        return False
    src = np.dtype(getattr(eqn.invars[0].aval, "dtype", np.float64))
    dst = np.dtype(eqn.params["new_dtype"])
    if src in (dst, np.dtype(np.bool_)):
        return False
    if np.issubdtype(dst, np.floating):
        return np.issubdtype(src, np.floating) and dst.itemsize < src.itemsize
    if np.issubdtype(dst, np.integer):
        return not (np.issubdtype(src, np.integer) and dst.itemsize >= src.itemsize)
    return True


def _predicate_side(value: Abstract) -> PredicateSide:
    return value.origin or tuple(sorted(value.deps))


def _lift(*, value: Abstract, ref: Atom | None) -> Abstract:
    """Give the output of a nested jaxpr the outer variable that holds it.

    Terms born inside the nested jaxpr have no top-level variable, so they are merged
    into one term held by the outer variable (the function is then split less finely).
    """
    terms = value.terms
    if terms is not None and any(t.ref is None for t in terms):
        terms = _single(deps=value.deps, ref=ref)
    select = (
        value.select if (value.select is None or value.select[1] is not None) else None
    )
    return replace(
        value, terms=terms, select=select, ref=ref if ref is not None else value.ref
    )


def _evaluate(
    *,
    jaxpr: Jaxpr,
    in_abstract: tuple[Abstract, ...],
    top: bool,
) -> tuple[tuple[Abstract, ...], frozenset[str]]:
    """Return the abstract outputs and the primitives without a transfer rule."""
    env: dict[Var, Abstract] = {}
    unsupported: set[str] = set()

    def read(x: Atom) -> Abstract:
        return _literal(x) if isinstance(x, JaxprLiteral) else env[x]

    for var, value in zip(jaxpr.invars, in_abstract, strict=True):
        if top:
            terms = (
                value.terms
                if value.terms is None
                else tuple(replace(t, ref=var) for t in value.terms)
            )
            value = replace(value, ref=var, terms=terms)  # noqa: PLW2901
        env[var] = value
    for var in jaxpr.constvars:
        held = var if top else None
        env[var] = Abstract(terms=_single(deps=frozenset(), ref=held), ref=held)
    for eqn in jaxpr.eqns:
        p = eqn.primitive.name
        ins = tuple(read(x) for x in eqn.invars)
        sub = (
            eqn.params.get("jaxpr") or eqn.params.get("call_jaxpr")
            if p in _CALLS
            else None
        )
        if sub is not None:
            sub = getattr(sub, "jaxpr", sub)
            nested, nested_unsupported = _evaluate(
                jaxpr=sub, in_abstract=ins, top=False
            )
            unsupported |= nested_unsupported
            outs = [
                _lift(value=value, ref=outvar if top else None)
                for outvar, value in zip(eqn.outvars, nested, strict=True)
            ]
        elif p not in WHITELIST or len(eqn.outvars) != 1 or _lossy_cast(eqn):
            # dependence only: every output depends on every input (a loop's body
            # runs many times, a lossy cast is no identity)
            if p not in WHITELIST:
                unsupported.add(p)
            outs = [
                _merged(*ins, ref=(outvar if top else None)) for outvar in eqn.outvars
            ]
        else:
            outs = [
                _transfer(primitive=p, ins=ins, ref=eqn.outvars[0] if top else None)
            ]
        for var, value in zip(eqn.outvars, outs, strict=True):
            env[var] = replace(value, ref=var) if top and value.ref is None else value
    return tuple(read(x) for x in jaxpr.outvars), frozenset(unsupported)
