"""Collect and validate a regime's case-piece metadata for NBEGM.

A case-piece model declares, for one or more DAG outputs, a smooth formula per
side of a Boolean case boundary (see `lcm.case_piece`). NBEGM solves each case
separately so that within a case the Euler RHS is smooth. This module reads the
declarations off a regime's function pool — structured boundaries,
when/otherwise piece sets, piecewise-affine schedules — and validates coverage;
the solver resolves the collected registry into its per-case specification.
"""

import inspect
from dataclasses import dataclass

from _lcm.typing import EconFunctionsMapping, FunctionName
from _lcm.utils.containers import in_message_order
from _lcm.utils.error_messages import format_messages
from lcm.case_piece import CaseBoundary, PieceMeta, PiecewiseAffineMeta
from lcm.exceptions import NBEGMCaseError
from lcm.phased import Phased
from lcm.typing import UserFunction


@dataclass(frozen=True)
class PieceSet:
    """The pair of pieces covering both sides of one split output."""

    output: FunctionName
    """Name of the DAG output the pieces produce."""
    predicate_name: FunctionName
    """Name of the case-boundary predicate that splits the output."""
    when_func: FunctionName
    """Name of the piece producing the output where the predicate holds."""
    otherwise_func: FunctionName
    """Name of the piece producing the output where the predicate fails."""


@dataclass(frozen=True)
class NBEGMRegistry:
    """Collected case-piece metadata of one regime's function pool."""

    boundaries: frozendict[FunctionName, CaseBoundary]
    """Immutable mapping of predicate name to its structured comparison."""
    piece_sets: tuple[PieceSet, ...]
    """Fully-covered split outputs, one per output, in the order the function
    pool first names a piece of each."""
    piecewise_affine_schedules: frozendict[FunctionName, PiecewiseAffineMeta]
    """Schedules keyed by the producer that declares them."""

    def ordered_schedules(
        self, *, functions: EconFunctionsMapping, budget_target: FunctionName
    ) -> tuple[PiecewiseAffineMeta, ...]:
        """Visit each schedule at its first use in the budget's signature tree.

        A shared dependency owns one interval source. The build and query routes
        must agree on source positions even if their pools were rebuilt separately.
        """
        schedules = self.piecewise_affine_schedules
        if not schedules:
            return ()
        if len(schedules) == 1:
            (only,) = schedules.values()
            return (only,)
        visited: set[FunctionName] = set()
        ordered: list[PiecewiseAffineMeta] = []

        def visit(name: FunctionName) -> None:
            if name in visited or name not in functions:
                return
            visited.add(name)
            if name in schedules:
                ordered.append(schedules[name])
            for argument in inspect.signature(functions[name]).parameters:
                visit(argument)

        visit(budget_target)
        if len(ordered) != len(schedules):
            msg = (
                f"Multiple schedules require a dependency path from "
                f"the budget target {budget_target!r} to every schedule."
            )
            raise NBEGMCaseError(msg)
        return tuple(ordered)


def collect_nbegm_metadata(
    *,
    functions: frozendict[FunctionName, UserFunction | Phased | None],
) -> NBEGMRegistry:
    """Collect and validate the case-piece metadata of a function pool.

    Args:
        functions: Mapping of function name to a regime's DAG functions, some
            carrying `__lcm_case_boundary__` or `__lcm_piece__` metadata. A
            `Phased` entry is read through its solve-phase variant, which is
            where the declaration lives.

    Returns:
        The collected metadata as a `NBEGMRegistry`.

    Raises:
        NBEGMCaseError: If a split output is not covered by exactly one `when`
            and one `otherwise` piece, a piece references a predicate that is
            not a declared case boundary, a schedule declares no breakpoint or
            repeats another schedule's output, or an entry is neither callable
            nor inspectable.

    """
    resolved = resolve_declaration_pool(functions=functions)
    boundaries = _collect_boundaries(resolved)
    piece_sets = _collect_piece_sets(functions=resolved, boundaries=boundaries)
    schedules = _collect_piecewise_affine_schedules(resolved)
    return NBEGMRegistry(
        boundaries=boundaries,
        piece_sets=piece_sets,
        piecewise_affine_schedules=schedules,
    )


def resolve_declaration_pool(
    *,
    functions: frozendict[FunctionName, UserFunction | Phased | None],
) -> frozendict[FunctionName, UserFunction]:
    """Return the callable solve-phase pool the NB-EGM declarations live on.

    `Regime.functions` legitimately holds `Phased` entries (a solve/simulate
    pair) and `None` entries (model-level broadcast masks). Reading decorator
    attributes straight off those silently yields nothing, so a declaration on
    the solve variant would be invisible to every collector. Resolving here
    keeps the collectors' `getattr` fail-open behaviour honest: after this,
    a missing attribute really does mean "no declaration".

    Args:
        functions: Mapping of function name to a regime's DAG entries.

    Returns:
        Mapping of function name to the callable carrying its declarations.

    Raises:
        NBEGMCaseError: If an entry is neither `None`, a `Phased` pair, nor
            callable, so its declarations cannot be read.

    """
    entries = frozendict(
        {
            name: func.solve if isinstance(func, Phased) else func
            for name, func in functions.items()
        }
    )
    errors = tuple(
        f"Regime function {name!r} is a {type(entries[name]).__name__}, which "
        "NBEGM cannot inspect for case-piece or piecewise-affine "
        "declarations. Provide a callable (or a `Phased` pair of them)."
        for name in in_message_order(entries)
        if entries[name] is not None and not callable(entries[name])
    )
    if errors:
        raise NBEGMCaseError(format_messages(errors))
    return frozendict(
        {name: entry for name, entry in entries.items() if entry is not None}
    )


def _collect_piecewise_affine_schedules(
    functions: frozendict[FunctionName, UserFunction],
) -> frozendict[FunctionName, PiecewiseAffineMeta]:
    """Read every declared piecewise-affine schedule, one per schedule output."""
    schedules: frozendict[FunctionName, PiecewiseAffineMeta] = frozendict(
        {
            name: meta
            for name, func in functions.items()
            if (meta := getattr(func, "__lcm_piecewise_affine__", None)) is not None
        }
    )
    names = in_message_order(schedules)
    empty = tuple(
        f"Piecewise-affine schedule {name!r} declares no breakpoint. Add "
        "at least one `lcm.affine_breakpoint(threshold=..., kind=...)`, or "
        "drop the decorator — an empty schedule still routes the regime "
        "through the breakpoint-aware kernels."
        for name in names
        if not schedules[name].breakpoints
    )
    outputs = in_message_order(frozenset(meta.output for meta in schedules.values()))
    declaring = frozendict(
        {
            output: tuple(name for name in names if schedules[name].output == output)
            for output in outputs
        }
    )
    shared = tuple(
        f"Piecewise-affine schedules {declaring[output]!r} declare the same "
        f"output {output!r}. NBEGM "
        "reads one schedule per output; its threshold parameters are "
        "keyed by output name and would collide. Merge them into one "
        "schedule with all breakpoints."
        for output in outputs
        if len(declaring[output]) > 1
    )
    if empty or shared:
        raise NBEGMCaseError(format_messages((*empty, *shared)))
    return schedules


def _collect_boundaries(
    functions: frozendict[FunctionName, UserFunction],
) -> frozendict[FunctionName, CaseBoundary]:
    """Read every structured case boundary in the function pool."""
    boundaries: dict[FunctionName, CaseBoundary] = {}
    for name, func in functions.items():
        boundary = (
            func
            if isinstance(func, CaseBoundary)
            else getattr(func, "__lcm_case_boundary__", None)
        )
        if isinstance(boundary, CaseBoundary):
            boundaries[name] = boundary
    return frozendict(boundaries)


def _piece_boundary_errors(
    *,
    pieces: frozendict[FunctionName, PieceMeta],
    boundary_names_by_identity: frozendict[int, frozenset[FunctionName]],
) -> tuple[str, ...]:
    """Name every piece whose case boundary is missing or has several names."""
    errors = []
    for name in in_message_order(pieces):
        meta = pieces[name]
        predicate_names = boundary_names_by_identity.get(id(meta.predicate))
        if predicate_names is None:
            errors.append(
                f"Piece {name!r} splits {meta.output!r} on a case boundary that "
                "is not present in the regime's function mapping. Add that exact "
                "`lcm.case_boundary(...)` object to `functions`."
            )
        elif len(predicate_names) != 1:
            errors.append(
                f"Piece {name!r} references a case boundary declared under multiple "
                f"names {sorted(predicate_names)!r}. Give each referenced boundary "
                "one name so its parameter namespace is unambiguous."
            )
    return tuple(errors)


def _collect_piece_sets(
    *,
    functions: frozendict[FunctionName, UserFunction],
    boundaries: frozendict[FunctionName, CaseBoundary],
) -> tuple[PieceSet, ...]:
    """Group pieces by (output, predicate) and require both sides exactly once.

    The piece sets are ordered by output name, then by predicate name.
    """
    boundary_names_by_identity = frozendict(
        {
            identity: frozenset(
                name for name in boundaries if id(boundaries[name]) == identity
            )
            for identity in frozenset(map(id, boundaries.values()))
        }
    )
    pieces: frozendict[FunctionName, PieceMeta] = frozendict(
        {
            name: meta
            for name, func in functions.items()
            if (meta := getattr(func, "__lcm_piece__", None)) is not None
        }
    )
    names = in_message_order(pieces)
    errors = _piece_boundary_errors(
        pieces=pieces, boundary_names_by_identity=boundary_names_by_identity
    )
    if errors:
        raise NBEGMCaseError(format_messages(errors))
    covering: dict[tuple[FunctionName, FunctionName, str], list[FunctionName]] = {}
    for name in names:
        meta = pieces[name]
        (predicate_name,) = boundary_names_by_identity[id(meta.predicate)]
        covering.setdefault((meta.output, predicate_name, meta.side), []).append(name)
    duplicated = tuple(
        f"Output {key[0]!r} has {len(covering[key])} {key[2]!r} pieces for "
        f"{key[1]!r} {tuple(covering[key])!r}; each side must be covered "
        "exactly once."
        for key in in_message_order(frozenset(covering))
        if len(covering[key]) > 1
    )
    if duplicated:
        raise NBEGMCaseError(format_messages(duplicated))
    sides: dict[tuple[FunctionName, FunctionName], dict[str, FunctionName]] = {}
    for (output, predicate_name, side), (name,) in covering.items():
        sides.setdefault((output, predicate_name), {})[side] = name

    piece_sets: list[PieceSet] = []
    for output, predicate_name in sorted(sides):
        bucket = sides[(output, predicate_name)]
        missing = {"when", "otherwise"} - set(bucket)
        if missing:
            side = missing.pop()
            msg = (
                f"Output {output!r} split on {predicate_name!r} is missing its "
                f"{side!r} piece. Cover both sides with `@lcm.piece({output!r}, "
                f"{side}={predicate_name})`."
            )
            raise NBEGMCaseError(msg)
        if any(piece_set.output == output for piece_set in piece_sets):
            msg = f"Output {output!r} is split by more than one case boundary."
            raise NBEGMCaseError(msg)
        piece_sets.append(
            PieceSet(
                output=output,
                predicate_name=predicate_name,
                when_func=bucket["when"],
                otherwise_func=bucket["otherwise"],
            )
        )
    return tuple(piece_sets)
