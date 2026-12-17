"""Smoothness gate for the declared functions of a NBEGM case split.

NBEGM lowers each case to a smooth DAG and runs EGM on it, which is only valid
if every declared formula is genuinely smooth within its case. Two complementary
static checks enforce that on the declared split functions — the boundary
predicates (AST-only, `"boundary"` mode) and the `when`/`otherwise` pieces
(AST plus JAXPR):

- AST: reject Python branching (`if`, conditional expression, `match`) and, in a
  smooth piece, bare comparisons / boolean logic / piecewise calls that hide an
  undeclared case boundary.
- JAXPR: trace the function and reject piecewise JAX primitives (`select_n`,
  `cond`, `lt`, `max`, `searchsorted`, …), including those nested in a `cond` or
  `scan` helper that the AST cannot see.

A reviewed numerical helper opts out with `lcm.smooth_helper`.
"""

import ast
import inspect
import textwrap
import warnings
from collections.abc import Iterator
from typing import Literal

import jax
from beartype.roar import BeartypeException
from jax.extend.core import Jaxpr, JaxprEqn

from lcm.typing import FloatND, UserFunction

type CheckMode = Literal["smooth_user", "boundary"]

_PIECEWISE_CALL_NAMES = frozenset(
    {
        "where",
        "select",
        "cond",
        "switch",
        "clip",
        "maximum",
        "minimum",
        "max",
        "min",
        "abs",
        "sign",
        "heaviside",
        "searchsorted",
        "digitize",
        "interp",
        "piecewise",
        "floor",
        "ceil",
        "trunc",
        "round",
        "argmax",
        "argmin",
        "greater",
        "greater_equal",
        "less",
        "less_equal",
        "equal",
        "not_equal",
        "logical_and",
        "logical_or",
        "logical_not",
    }
)

_SMOOTH_FORBIDDEN_PRIMS = frozenset(
    {
        "lt",
        "le",
        "gt",
        "ge",
        "eq",
        "ne",
        "select_n",
        "cond",
        "switch",
        "max",
        "min",
        "reduce_max",
        "reduce_min",
        "clamp",
        "abs",
        "sign",
        "floor",
        "ceil",
        "round",
        "argmax",
        "argmin",
        "sort",
        "searchsorted",
    }
)


def find_ast_violations(*, func: UserFunction, mode: CheckMode) -> tuple[str, ...]:
    """Find AST-level smoothness violations in a user function's source.

    Args:
        func: The user-authored economic function to inspect.
        mode: `"smooth_user"` for a smooth piece (bans comparisons / boolean
            logic / piecewise calls); `"boundary"` for a case-boundary predicate
            (permits comparisons, still bans Python branching).

    Returns:
        Tuple of human-readable violation messages; empty when the source is
        smooth. A function whose source cannot be read yields a single
        loud-failure message rather than silently passing.

    """
    try:
        source = textwrap.dedent(inspect.getsource(inspect.unwrap(func)))
    except (OSError, TypeError) as exc:
        name = getattr(func, "__name__", "<unknown>")
        return (f"source unavailable for AST validation of {name!r}: {exc}",)
    tree = ast.parse(source)
    checker = _PiecewiseASTChecker(mode=mode)
    checker.visit(tree)
    return checker.violations


def find_jaxpr_violations(
    *,
    func: UserFunction,
    abstract_args: tuple[FloatND | float, ...],
    mode: CheckMode,
    probe_failure: Literal["reject", "assume_declared"] = "reject",
) -> tuple[str, ...]:
    """Find piecewise JAX primitives in a user function's traced jaxpr.

    Args:
        func: The user-authored economic function to trace.
        abstract_args: Positional sample arguments to trace `func` against.
        mode: `"smooth_user"` bans piecewise primitives; `"boundary"` permits
            them (a predicate is meant to compare).
        probe_failure: What to do when `func` cannot be traced against
            `abstract_args` at all — a piece that indexes an array-valued or
            `MappingLeaf` parameter does not evaluate on the scalar fills:

            - `"reject"` reports the failure as a violation, so the build stops
              on an unverified piece.
            - `"assume_declared"` warns and reports no violation, leaving the
              smoothness claim to the model author.

    Returns:
        Tuple of human-readable violation messages; empty when the jaxpr uses no
        forbidden primitive.

    """
    if mode != "smooth_user":
        return ()
    name = getattr(func, "__name__", "<unknown>")
    try:
        jaxpr = jax.make_jaxpr(func)(*abstract_args)
    except BeartypeException:
        raise
    except Exception as probe_error:  # noqa: BLE001 - any trace failure is unverified
        msg = (
            f"NBEGM piece {name!r} could not be traced on the build-time scalar "
            f"fills ({type(probe_error).__name__}: {probe_error}), so its "
            "smoothness is unverified."
        )
        if probe_failure == "assume_declared":
            warnings.warn(
                msg + " Building anyway (`probe_failure='assume_declared'`): the "
                "model author asserts the piece is smooth; validate the solve "
                "against an independent reference.",
                stacklevel=2,
            )
            return ()
        return (
            msg + " Restructure it to evaluate on scalar inputs, mark a reviewed "
            "helper with `lcm.smooth_helper`, or set "
            "`probe_failure='assume_declared'` to assert smoothness yourself.",
        )
    return tuple(
        (
            f"JAX primitive `{prim}` in {name!r} indicates hidden piecewise "
            f"logic inside a smooth NBEGM formula. Expose it as a case "
            f"boundary or mark a reviewed helper with `lcm.smooth_helper`."
        )
        for prim in (eqn.primitive.name for eqn in _iter_jaxpr_eqns(jaxpr))
        if prim in _SMOOTH_FORBIDDEN_PRIMS
    )


def is_smooth_helper(func: UserFunction) -> bool:
    """Return whether a node is an `lcm.smooth_helper`-attested numerical helper."""
    return getattr(func, "__lcm_smooth_helper__", False) is True


class _PiecewiseASTChecker(ast.NodeVisitor):
    """Collect Python-level branching and undeclared-boundary AST violations."""

    def __init__(self, *, mode: CheckMode) -> None:
        self.mode = mode
        self.violations: tuple[str, ...] = ()

    def visit_If(self, node: ast.If) -> None:
        self.violations = (  # noqa: IMM013 - validator collecting the violations it raises together
            *self.violations,
            "Python `if` is not allowed in a NBEGM piece.",
        )
        self.generic_visit(node)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.violations = (  # noqa: IMM013 - validator collecting the violations it raises together
            *self.violations,
            "Conditional expression is not allowed in a piece.",
        )
        self.generic_visit(node)

    def visit_Match(self, node: ast.Match) -> None:
        self.violations = (  # noqa: IMM013 - validator collecting the violations it raises together
            *self.violations,
            "`match`/`case` is not allowed in a NBEGM piece.",
        )
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        if self.mode == "smooth_user":
            self.violations = (  # noqa: IMM013 - validator collecting the violations it raises together
                *self.violations,
                "Comparison in a smooth formula creates a hidden case boundary.",
            )
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if self.mode == "smooth_user":
            self.violations = (  # noqa: IMM013 - validator collecting the violations it raises together
                *self.violations,
                "Boolean logic in a smooth formula creates a hidden case boundary.",
            )
        self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if self.mode == "smooth_user" and isinstance(node.op, ast.Not):
            self.violations = (  # noqa: IMM013 - validator collecting the violations it raises together
                *self.violations,
                "`not` in a smooth formula creates a hidden case boundary.",
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node.func)
        leaf = name.split(sep=".")[-1] if name else None
        if self.mode == "smooth_user" and leaf in _PIECEWISE_CALL_NAMES:
            self.violations = (  # noqa: IMM013 - validator collecting the violations it raises together
                *self.violations,
                (
                    f"Call to piecewise function `{name}` is not allowed in a smooth "
                    f"NBEGM piece."
                ),
            )
        self.generic_visit(node)


def _call_name(node: ast.expr) -> str | None:
    """Return the dotted name of a call target, or `None` if it is not a name."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def _iter_jaxpr_eqns(jaxpr_like: Jaxpr) -> Iterator[JaxprEqn]:
    """Yield every equation of a closed jaxpr and any jaxprs nested in its params."""
    jaxpr = getattr(jaxpr_like, "jaxpr", jaxpr_like)
    for eqn in jaxpr.eqns:
        yield eqn
        for key in sorted(eqn.params):
            value = eqn.params[key]
            if hasattr(value, "jaxpr"):
                yield from _iter_jaxpr_eqns(value)
            elif isinstance(value, tuple | list):
                for item in value:
                    if hasattr(item, "jaxpr"):
                        yield from _iter_jaxpr_eqns(item)
