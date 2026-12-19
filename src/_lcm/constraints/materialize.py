"""Turning a normalized constraint into a function the DAG can compose.

The DAG's annotation-consistency check requires every consumer of a value to
annotate it the same way its producer returns it, so a constraint cannot
annotate itself: `savings` is a float in one regime and an integer-coded state
in another, and only the surrounding functions know which. The annotation is
therefore read off the regime's own function pool, which is also the only way a
condition over a discrete state can compose at all.
"""

import inspect
from dataclasses import dataclass, replace
from typing import cast, no_type_check

from dags import concatenate_functions, get_annotations
from dags.annotations import ensure_annotations_are_strings

from _lcm.argument_annotations import RoleAlias, argument_annotation
from _lcm.constraints.processed import ProcessedConstraint
from _lcm.output_roles import OutputRole, in_role
from _lcm.typing import ConstraintFunction, FunctionName
from _lcm.utils.functools import get_union_of_args
from lcm.exceptions import ModelInitializationError
from lcm.transition import _AgeSpecialized
from lcm.typing import BoolND, ReferenceName, UserFunction, ValueND
lazy from _lcm.regime_building.age_normalization import PeriodizedUserFunction

# A condition reads two names that have no annotation to adopt: a parameter
# supplied at runtime (no function produces or annotates it, and it is no state or
# action) and a name produced by a function built per age, before that function
# is built. Both are read as continuous values.
PARAMETER_ANNOTATION = "FloatND"


def as_constraint_function(
    *,
    constraint: ProcessedConstraint,
    pool: frozendict[FunctionName, UserFunction],
    roles: frozendict[ReferenceName, RoleAlias],
) -> ConstraintFunction:
    """Build the DAG-composable function a constraint is evaluated through.

    Args:
        constraint: The normalized constraint.
        pool: The regime's functions, whose annotations the result adopts.
        roles: The role alias of each state and action of the regime.

    Returns:
        A callable whose signature names the constraint's dependencies and
        annotates each as the regime's own functions do.

    """
    if constraint.is_opaque:
        # An opaque constraint *is* a composable callable, carrying the
        # annotations its author wrote. Rebuilding it from the pool would
        # replace those with whatever the surrounding functions happen to say,
        # and the DAG requires every consumer of a name to annotate it as its
        # producer does — so a rewrite turns a composable predicate into an
        # annotation conflict. Only a condition built from references needs
        # annotations supplied, because it has none of its own. Its output is
        # converted where the engine receives it, so it may return `1` or `0`.
        declaration = constraint.declaration
        if isinstance(declaration, PeriodizedUserFunction):
            # Age-specialized: convert each period's concrete constraint.
            return cast(
                "ConstraintFunction",
                replace(
                    declaration,
                    representative=_as_boolean(declaration.representative),
                    concrete_by_period=frozendict(
                        {
                            period: _as_boolean(function)
                            for period, function in (
                                declaration.concrete_by_period.items()
                            )
                        }
                    ),
                ),
            )
        return cast(
            "ConstraintFunction",
            _as_boolean(declaration),
        )

    return cast(
        "ConstraintFunction",
        _ConstraintEvaluator(
            constraint=constraint,
            argument_annotations=tuple(
                (arg_name, annotation_of(pool=pool, name=arg_name, roles=roles))
                for arg_name in constraint.condition.arg_names
            ),
        ),
    )


def _as_boolean(function: UserFunction) -> UserFunction:
    """Return an opaque constraint whose output is converted to a Boolean."""
    return in_role(func=function, role=OutputRole.BOOL, kind="Constraint")


@dataclass(frozen=True, kw_only=True, eq=False)
class _ConstraintEvaluator:
    """A condition evaluated through the DAG under the regime's own annotations."""

    constraint: ProcessedConstraint
    """The normalized constraint, evaluated on each call."""
    argument_annotations: tuple[tuple[ReferenceName, str], ...]
    """Annotation of each dependency, in signature order."""

    def __post_init__(self) -> None:
        signature = inspect.Signature(
            [
                inspect.Parameter(
                    arg, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=annotation
                )
                for arg, annotation in self.argument_annotations
            ],
            return_annotation="BoolND",
        )
        object.__setattr__(self, "__signature__", signature)
        object.__setattr__(
            self,
            "__annotations__",
            {**dict(self.argument_annotations), "return": "BoolND"},
        )
        object.__setattr__(self, "__name__", self.constraint.name)

    # The kernel is traced with whatever leaves its caller supplies -- tracers,
    # Python scalars, arrays of either integer width -- so its annotations
    # document the contract and are not enforced at call time.
    @no_type_check
    def __call__(self, **values: ValueND) -> BoolND:
        return self.constraint.evaluate(**values)


def annotation_of(
    *,
    pool: frozendict[FunctionName, UserFunction],
    name: str,
    roles: frozendict[ReferenceName, RoleAlias],
) -> str:
    """Return the annotation a condition gives one name it reads.

    A name produced by a function in the pool takes that function's return
    annotation; a state or action takes its role alias; any other name takes
    the annotation its readers in the pool agree on. A name none of these
    covers is a parameter supplied at runtime.

    Args:
        pool: The regime's functions, keyed by the name each produces.
        name: The name whose annotation is wanted.
        roles: The role alias of each state and action of the regime.

    Returns:
        The annotation, as a string.

    Raises:
        ModelInitializationError: If the pool's functions annotate the name
            differently, or if the name's producer has no return annotation and
            no function annotates the name.

    """
    producer = pool.get(name)
    if isinstance(producer, PeriodizedUserFunction):
        # Every period's function has the representative's signature.
        producer = producer.representative
    if isinstance(producer, _AgeSpecialized):
        # Its functions are built per age only once the time axis is resolved;
        # until then it carries no return annotation to adopt.
        return PARAMETER_ANNOTATION
    if producer is not None:
        produced = ensure_annotations_are_strings(get_annotations(producer)).get(
            "return", "no_annotation_found"
        )
        if produced != "no_annotation_found":
            return produced
    annotation = argument_annotation(name=name, roles=roles, functions=pool)
    if annotation is not None:
        return annotation
    if producer is not None:
        msg = (
            f"The condition reads '{name}', whose function has no return "
            "annotation and which no function annotates as an argument; "
            "annotate its return."
        )
        raise ModelInitializationError(msg)
    return PARAMETER_ANNOTATION


def transitive_arg_names(
    *,
    constraint: ProcessedConstraint,
    pool: frozendict[FunctionName, UserFunction],
) -> frozenset[str]:
    """Return the names a constraint needs once resolved through a pool.

    What a constraint requires is not what it spells. `spendable >= 0` names a
    helper; where that helper is in the pool the requirement is really the
    helper's own leaves, and where it is not the name itself is the leaf. Both
    spellings of one requirement therefore resolve alike, which is the point:
    classifying them differently would make an equivalent declaration solvable
    under one wording and refused under the other.

    Args:
        constraint: The normalized constraint.
        pool: The functions in scope where the constraint is evaluated. A name
            this pool produces is resolved through it rather than demanded.

    Returns:
        Frozenset of the leaf names that must be available.

    """
    # Only the dependencies are read, so no annotation is set or compared.
    composed = concatenate_functions(
        functions={
            **dict(pool),
            constraint.name: as_constraint_function(
                constraint=constraint, pool=pool, roles=frozendict()
            ),
        },
        targets=constraint.name,
        enforce_signature=False,
        set_annotations=False,
    )
    return frozenset(get_union_of_args(composed))
