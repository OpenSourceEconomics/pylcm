"""Certify the exact coefficient of an outer post-decision map in its action.

N-NB-EGM retains post-decision targets and must recover the action that reaches
one. That recovery needs the map's slope in the outer action, and measuring the
slope by differencing two rounded evaluations is not accurate enough to use: for
`target = state + action` the secant is one ULP away from one, and dividing by it
carries the reassembled stock off the outer state's declared domain.

The coefficient is therefore read off the traced structure, in exact rational
arithmetic. A forward walk over the jaxpr seeds the outer action's variable with
coefficient one and propagates it through the affine primitives; a variable that
carries a coefficient is *tainted*, and any primitive that consumes a tainted
variable without an exact affine rule refuses the map.

Automatic differentiation cannot do this job. `stop_gradient` is invisible to it,
so `state + action + stop_gradient(2 * action)` linearizes as unit slope while the
map actually moves three units of stock per unit of action. The walk reads the
arithmetic rather than its derivative, so it sees the term AD drops.
"""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import jax
from beartype.roar import BeartypeException
from jax.extend.core import Jaxpr, JaxprEqn, Literal, Var

from lcm.typing import ActionName, FloatND, FunctionName, ReferenceName, ValueND

__all__ = ["OuterAffineCertificate", "certify_outer_coefficient"]

# Sub-jaxprs hang off different param keys per primitive: `closed_call` and
# `pjit` use `jaxpr`, `custom_jvp_call` uses `call_jaxpr`. Naming them keeps a
# primitive whose payload sits under an unlisted key from being walked as if it
# had no body -- it is refused instead.
_SUB_JAXPR_PARAM_KEYS = ("jaxpr", "call_jaxpr", "fun_jaxpr")

# Primitives with an exact affine rule in a tainted operand.
_ADD_PRIMS = frozenset({"add", "add_any"})
# `convert_element_type` is deliberately absent. It preserves an array's shape
# while discarding value bits, so a round trip through a narrower dtype leaves the
# structure affine and the arithmetic quantized: a float16 hop moves a target near
# ten by up to half that binade's spacing, 3.9e-3, and an int32 hop truncates the
# fraction away, so it moves one by up to a whole unit. Certifying either as slope
# one would then admit an interior action whose forward image is materially wrong
# -- and containment cannot reject that, because the wrong image is still inside
# the declared domain. A widening conversion is value-preserving and would be safe,
# but it is refused too rather than carrying a per-dtype rule for a form no
# supported map uses; a map that needs one is solved by `GridSearch`.
_PASS_THROUGH_PRIMS = frozenset(
    {
        "reshape",
        "broadcast_in_dim",
        "squeeze",
        "copy",
        "stop_gradient",
    }
)


@dataclass(frozen=True)
class OuterAffineCertificate:
    """The outcome of certifying one outer post-decision map."""

    coefficient: Fraction | None
    """The exact coefficient of the outer action, or `None` when refused."""

    violation: str | None
    """Why the map was refused, or `None` when it certified."""


def certify_outer_coefficient(
    *,
    func: Callable[..., FloatND],
    outer_action_name: ActionName,
    abstract_args: tuple[jax.ShapeDtypeStruct | ValueND, ...],
    arg_names: tuple[ReferenceName, ...],
) -> OuterAffineCertificate:
    """Return the exact coefficient of `outer_action_name` in `func`.

    Args:
        func: The traced outer post-decision map.
        outer_action_name: The argument whose coefficient is certified.
        abstract_args: Positional sample arguments to trace `func` against, as
            shapes and dtypes or as concrete arrays.
        arg_names: Positional names of `func`'s arguments, aligned with
            `abstract_args`, used to locate the outer action's input variable.

    Returns:
        An `OuterAffineCertificate` carrying either the exact coefficient or the
        reason the map was refused. A map that never reads the outer action
        certifies coefficient zero: whether a zero slope is usable belongs to the
        caller, and is a different complaint from an unreadable structure.
    """
    name = getattr(func, "__name__", "<unknown>")
    if outer_action_name not in arg_names:
        return OuterAffineCertificate(
            coefficient=None,
            violation=(
                f"{name!r} does not take the outer action {outer_action_name!r} "
                f"among its arguments {arg_names!r}, so no coefficient can be read."
            ),
        )
    try:
        closed = jax.make_jaxpr(func)(*abstract_args)
    except BeartypeException:
        raise
    except Exception as probe_error:  # noqa: BLE001 - any trace failure is unverified
        return OuterAffineCertificate(
            coefficient=None,
            violation=(
                f"{name!r} could not be traced on the build-time fills "
                f"({type(probe_error).__name__}: {probe_error}), so its dependence "
                "on the outer action is unverified."
            ),
        )

    position = arg_names.index(outer_action_name)
    jaxpr = closed.jaxpr
    if position >= len(jaxpr.invars):
        return OuterAffineCertificate(
            coefficient=None,
            violation=(
                f"{name!r} traced to {len(jaxpr.invars)} inputs, so the outer "
                f"action at position {position} could not be located."
            ),
        )

    seed = frozendict({jaxpr.invars[position]: Fraction(1)})
    try:
        coefficients = _walk(jaxpr=jaxpr, tainted=seed, func_name=name)
    except _RefusedError as refusal:
        return OuterAffineCertificate(coefficient=None, violation=str(refusal))

    outvars = list(jaxpr.outvars)
    if len(outvars) != 1:
        return OuterAffineCertificate(
            coefficient=None,
            violation=(
                f"{name!r} returns {len(outvars)} values; the outer post-decision "
                "map must return exactly one."
            ),
        )
    # A literal output is a constant, which the outer action never reaches.
    outvar = outvars[0]
    coefficient = (
        coefficients.get(outvar, Fraction(0))
        if isinstance(outvar, Var)
        else Fraction(0)
    )
    return OuterAffineCertificate(coefficient=coefficient, violation=None)


class _RefusedError(Exception):
    """Raised when a primitive consumes the outer action without an exact rule."""


def _walk(
    *, jaxpr: Jaxpr, tainted: frozendict[Var, Fraction], func_name: FunctionName
) -> frozendict[Var, Fraction]:
    """Propagate exact coefficients forward through one jaxpr's equations."""
    carried: dict[Var, Fraction] = dict(tainted)

    for eqn in jaxpr.eqns:
        prim = eqn.primitive.name
        # A jaxpr `Literal` is unhashable and, being a constant, never tainted.
        operands = tuple(
            None if type(var).__name__ == "Literal" else carried.get(var)
            for var in eqn.invars
        )
        if all(coefficient is None for coefficient in operands):
            # Nothing tainted flows in, so whatever this computes is a constant
            # with respect to the outer action -- however nonlinear it is.
            continue

        result = _apply(prim=prim, eqn=eqn, operands=operands, func_name=func_name)
        if result is None:
            raise _RefusedError(
                f"JAX primitive `{prim}` in {func_name!r} consumes the outer "
                "action, so the outer post-decision map is not affine in it. "
                "N-NB-EGM inverts that map exactly and cannot invert this one; "
                "reparametrize the law so the action enters affinely, or use "
                "`GridSearch`, which searches the outer action directly."
            )
        for var in eqn.outvars:
            carried[var] = result
    return frozendict(carried)


def _apply(
    *,
    prim: str,
    eqn: JaxprEqn,
    operands: tuple[Fraction | None, ...],
    func_name: FunctionName,
) -> Fraction | None:
    """Return the outgoing coefficient for one equation, or `None` to refuse."""
    if prim in _ADD_PRIMS:
        return sum((c for c in operands if c is not None), Fraction(0))

    if prim == "sub":
        left, right = operands[0] or Fraction(0), operands[1] or Fraction(0)
        return left - right

    if prim == "neg":
        return -(operands[0] or Fraction(0))

    if prim in _PASS_THROUGH_PRIMS:
        # `stop_gradient` belongs here deliberately: it changes what AD reports
        # and changes nothing about the value, so the term it hides still moves
        # the stock and still counts toward the coefficient.
        return operands[0]

    return _apply_structural(prim=prim, eqn=eqn, operands=operands, func_name=func_name)


def _apply_structural(
    *,
    prim: str,
    eqn: JaxprEqn,
    operands: tuple[Fraction | None, ...],
    func_name: FunctionName,
) -> Fraction | None:
    """Handle the primitives whose rule needs the equation's own structure."""
    if prim in {"mul", "div"}:
        return _scale(prim=prim, eqn=eqn, operands=operands)
    if prim in {"jit", "pjit", "closed_call", "custom_jvp_call", "custom_vjp_call"}:
        return _descend(eqn=eqn, operands=operands, func_name=func_name)
    return None


def _scale(
    *, prim: str, eqn: JaxprEqn, operands: tuple[Fraction | None, ...]
) -> Fraction | None:
    """Scale a tainted operand by a literal, refusing a non-literal factor.

    A factor that is itself a traced value -- a state, a parameter, another
    action -- makes the slope state-dependent, and a state-dependent slope has no
    single exact coefficient to certify.
    """
    tainted = [i for i, c in enumerate(operands) if c is not None]
    if len(tainted) != 1:
        return None
    position = tainted[0]
    coefficient = operands[position]
    # Dividing BY the action is not affine in it.
    if coefficient is None or (prim == "div" and position != 0):
        return None
    factor = _literal_factor(eqn=eqn, position=1 - position)
    if factor is None:
        return None
    if prim == "div":
        return None if factor == 0 else coefficient / factor
    return coefficient * factor


def _literal_factor(*, eqn: JaxprEqn, position: int) -> Fraction | None:
    """Return the exact rational value of an equation's literal operand."""
    literal = _literal_value(eqn.invars[position])
    if literal is None:
        return None
    try:
        return Fraction(literal)
    except TypeError, ValueError, OverflowError:
        return None


def _literal_value(var: Var | Literal) -> float | int | None:
    """Return a jaxpr `Literal`'s Python value, or `None` if it is not one."""
    value = getattr(var, "val", None)
    if value is None:
        return None
    try:
        item = value.item() if hasattr(value, "item") else value
    except AttributeError, ValueError:
        return None
    return item if isinstance(item, float | int) else None


def _descend(
    *, eqn: JaxprEqn, operands: tuple[Fraction | None, ...], func_name: FunctionName
) -> Fraction | None:
    """Walk a nested call's body, threading coefficients across its inputs."""
    body = None
    for key in _SUB_JAXPR_PARAM_KEYS:
        candidate = eqn.params.get(key)
        if candidate is not None:
            body = getattr(candidate, "jaxpr", candidate)
            break
    if body is None or not hasattr(body, "invars"):
        # A call whose body sits under a param key this walk does not know is
        # refused rather than treated as empty: an unwalked body is an unread one.
        return None

    inner_seed = frozendict(
        {
            invar: coefficient
            for invar, coefficient in zip(body.invars, operands, strict=False)
            if coefficient is not None and type(invar).__name__ != "Literal"
        }
    )
    inner = _walk(jaxpr=body, tainted=inner_seed, func_name=func_name)
    outvars = list(body.outvars)
    if len(outvars) != 1:
        return None
    outvar = outvars[0]
    return inner.get(outvar, Fraction(0)) if isinstance(outvar, Var) else Fraction(0)
