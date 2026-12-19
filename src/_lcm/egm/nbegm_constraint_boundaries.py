"""Compile declarative liquid-state constraints into NBEGM boundary surfaces."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import jax
from dags.tree import qname_from_tree_path

from _lcm.axis_boundaries import (
    AxisBoundary,
    boundary_owner_for_feasible_region,
)
from _lcm.constraints.dispositions import (
    BoundaryProgram,
    CompileBoundary,
    ConstraintContext,
    Reject,
)
from _lcm.constraints.ir import Compare, Const
from _lcm.constraints.routes import BoundaryCompiler, BoundConstraint
from _lcm.typing import EconFunctionKwargs, FunctionName, QualifiedName
from lcm.condition import Ref
from lcm.typing import (
    BoolND,
    FloatND,
    IntND,
    ReferenceName,
    ScalarFloat,
    StateName,
)


@dataclass(frozen=True)
class NBEGMFeasibilitySurface:
    """One threshold and the side of it admitted by a constraint."""

    threshold: Ref | Const
    """Literal or flat parameter defining the boundary value."""

    feasible_side: Literal["below", "above"]
    """Side of the threshold admitted by the comparison."""

    includes_boundary: bool
    """Whether equality belongs to the feasible side."""


@dataclass(frozen=True, kw_only=True)
class BoundFeasibilitySurface:
    """One feasibility surface whose literal threshold is bound as a JAX scalar."""

    threshold: Ref | ScalarFloat
    """Flat parameter, or the literal at the precision the kernel is bound at."""

    feasible_side: Literal["below", "above"]
    """Side of the threshold admitted by the comparison."""

    includes_boundary: bool
    """Whether equality belongs to the feasible side."""


@dataclass(frozen=True)
class NBEGMFeasibilityBoundaryProgram:
    """All conjunctive feasibility surfaces compiled from one constraint."""

    constraint_name: FunctionName
    """Name under which the constraint was declared."""

    liquid_state: StateName
    """Current liquid state whose axis the solver partitions."""

    surfaces: tuple[NBEGMFeasibilitySurface, ...]
    """Conjunctive boundary surfaces in declaration order."""


def build_nbegm_feasibility_boundary_compiler(
    *,
    liquid_state: StateName,
    evaluated_predicate_names: tuple[FunctionName, ...] = (),
    evaluated_predicate_inputs: frozenset[ReferenceName] = frozenset(),
) -> BoundaryCompiler:
    """Build the compiler for constraints on one resolved NBEGM liquid state.

    Args:
        liquid_state: Current liquid state whose axis the solver partitions.

    Returns:
        A route capability compiling supported comparisons or rejecting the
        unsupported declaration with an attributed diagnostic.

    """
    return _NBEGMFeasibilityBoundaryCompiler(
        liquid_state=liquid_state,
        evaluated_predicate_names=evaluated_predicate_names,
        evaluated_predicate_inputs=evaluated_predicate_inputs,
    )


@dataclass(frozen=True, kw_only=True)
class _NBEGMFeasibilityBoundaryCompiler:
    """The `BoundaryCompiler` of one resolved NBEGM liquid state."""

    liquid_state: StateName
    """Current liquid state whose axis the solver partitions."""

    evaluated_predicate_names: tuple[FunctionName, ...] = field(
        default=(), metadata={"fingerprint_omit_if_default": True}
    )
    """Only canonical declarations qualified for actual state-node evaluation."""
    evaluated_predicate_inputs: frozenset[ReferenceName] = field(
        default=frozenset(), metadata={"fingerprint_omit_if_default": True}
    )
    """Actual states, discrete actions, clock and qualified parameter leaves."""

    def __call__(
        self,
        *,
        bound: BoundConstraint,
        context: ConstraintContext,
    ) -> CompileBoundary | Reject | None:
        if (
            bound.constraint.name in self.evaluated_predicate_names
            and bound.transitive_inputs <= self.evaluated_predicate_inputs
        ):
            return None
        surfaces = bound.constraint.boundary_surfaces
        if surfaces is None:
            detail = (
                "the declaration is opaque and exposes no boundary structure"
                if bound.constraint.is_opaque
                else (
                    "the declaration must be a comparison or a conjunction of "
                    "comparisons; unions, complements, and implications do not "
                    "define one intersected feasible region"
                )
            )
            return _reject(bound=bound, context=context, detail=detail)

        compiled: list[NBEGMFeasibilitySurface] = []
        for surface in surfaces:
            result = _compile_surface(
                surface=surface,
                constraint_name=bound.constraint.name,
                liquid_state=self.liquid_state,
                flat_param_names=context.param_names,
            )
            if isinstance(result, str):
                return _reject(bound=bound, context=context, detail=result)
            compiled.append(result)

        payload = NBEGMFeasibilityBoundaryProgram(
            constraint_name=bound.constraint.name,
            liquid_state=self.liquid_state,
            surfaces=tuple(compiled),
        )
        return CompileBoundary(
            constraint=bound.constraint,
            program=BoundaryProgram(surfaces=surfaces, payload=payload),
        )


def _compile_surface(
    *,
    surface: Compare,
    constraint_name: FunctionName,
    liquid_state: StateName,
    flat_param_names: frozenset[QualifiedName],
) -> NBEGMFeasibilitySurface | str:
    """Compile one ordered comparison or return its diagnostic detail."""
    if surface.op not in {"<", "<=", ">", ">="}:
        return (
            f"comparison {surface.op!r} does not select one feasible side; "
            "use <, <=, >, or >="
        )

    if isinstance(surface.left, Ref) and surface.left.name == liquid_state:
        threshold = surface.right
        feasible_side: Literal["below", "above"] = (
            "below" if surface.op in {"<", "<="} else "above"
        )
    elif isinstance(surface.right, Ref) and surface.right.name == liquid_state:
        threshold = surface.left
        feasible_side = "above" if surface.op in {"<", "<="} else "below"
    else:
        return (
            f"every comparison must place the liquid state {liquid_state!r} on "
            "exactly one side"
        )

    if not isinstance(threshold, Ref | Const):
        return "the threshold must be a literal or flat parameter"
    if isinstance(threshold, Ref) and threshold.name not in flat_param_names:
        qualified_name = qname_from_tree_path((constraint_name, threshold.name))
        if qualified_name not in flat_param_names:
            return (
                f"threshold reference {threshold.name!r} is not a flat parameter; "
                "the threshold must be a literal or flat parameter"
            )
        threshold = Ref(qualified_name)

    return NBEGMFeasibilitySurface(
        threshold=threshold,
        feasible_side=feasible_side,
        includes_boundary=surface.admits_equality,
    )


def bind_feasibility_surfaces[O](
    *,
    program: NBEGMFeasibilityBoundaryProgram,
    bind_literal: Callable[..., tuple[ScalarFloat, O]],
    owner: O,
) -> tuple[tuple[BoundFeasibilitySurface, ...], O]:
    """Bind every literal threshold of one program while its kernel is built.

    `bind_literal(value=..., owner=...)` materializes a literal, a flag read as
    `0.0` or `1.0`, at the precision of the kernel being bound, so no Python
    number reaches the traced boundary resolution; it returns the literal with
    the owner that holds it. The surfaces come with that owner.
    """
    bound: list[BoundFeasibilitySurface] = []
    for surface in program.surfaces:
        if isinstance(surface.threshold, Const):
            threshold, owner = bind_literal(
                value=float(surface.threshold.value), owner=owner
            )
        else:
            threshold = surface.threshold
        bound.append(
            BoundFeasibilitySurface(
                threshold=threshold,
                feasible_side=surface.feasible_side,
                includes_boundary=surface.includes_boundary,
            )
        )
    return tuple(bound), owner


def feasibility_axis_boundaries(
    *,
    surfaces: tuple[BoundFeasibilitySurface, ...],
    params: EconFunctionKwargs,
) -> tuple[AxisBoundary, ...]:
    """Resolve bound literal and flat-parameter thresholds into axis sources."""
    return tuple(
        AxisBoundary(
            value=(
                _threshold_param(params=params, name=surface.threshold.name)
                if isinstance(surface.threshold, Ref)
                else surface.threshold
            ),
            owner=boundary_owner_for_feasible_region(
                feasible_side=surface.feasible_side,
                includes_boundary=surface.includes_boundary,
            ),
            effect="feasibility",
        )
        for surface in surfaces
    )


def _threshold_param(
    *, params: EconFunctionKwargs, name: ReferenceName
) -> FloatND | IntND | BoolND:
    """Return the flat parameter a threshold names; it must be a JAX array."""
    value = params[name]
    if not isinstance(value, jax.Array):
        msg = (
            f"The feasibility threshold parameter {name!r} is not an array: "
            f"{type(value).__name__}."
        )
        raise TypeError(msg)
    return value


def _reject(
    *,
    bound: BoundConstraint,
    context: ConstraintContext,
    detail: str,
) -> Reject:
    """Attribute one compiler refusal to its constraint and regime."""
    return Reject(
        constraint=bound.constraint,
        reason=(
            f"NBEGM cannot compile constraint {bound.constraint.name!r} of "
            f"regime {context.regime_name!r}: {detail}."
        ),
    )
