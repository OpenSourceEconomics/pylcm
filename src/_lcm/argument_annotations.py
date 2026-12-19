"""The annotation a function the engine builds gives each argument it reads.

A state or action is read under the alias of its role and grid kind, which the
model checks every user function for (`role_alias`). Any other name takes the
annotation its annotating functions agree on; the function graph requires one
annotation per name, so a disagreement is refused here, naming every function.
"""

import inspect
from typing import Literal

from dags import get_annotations
from dags.annotations import ensure_annotations_are_strings

from _lcm.utils.containers import in_message_order, unique_in_order
from lcm.condition import Condition
from lcm.exceptions import ModelInitializationError
from lcm.transition import _AgeSpecialized
from lcm.typing import ReferenceName, StateOrActionName
lazy from _lcm.engine import Variables

type RoleAlias = Literal[
    "ContinuousState", "DiscreteState", "ContinuousAction", "DiscreteAction"
]


def role_alias(*, state: bool, discrete: bool) -> RoleAlias:
    """Return the annotation of an argument that reads a state or action.

    Args:
        state: Whether the variable is a state (else an action).
        discrete: Whether its grid is discrete. A stochastic process is read at
            its node values and counts as continuous.

    Returns:
        The role alias.

    """
    if state:
        return "DiscreteState" if discrete else "ContinuousState"
    return "DiscreteAction" if discrete else "ContinuousAction"


def variable_roles(variables: Variables) -> frozendict[StateOrActionName, RoleAlias]:
    """Return the role alias of each state and action of a regime."""
    return frozendict(
        {
            name: role_alias(
                state=variables[name].kind == "state",
                discrete=variables[name].topology == "discrete"
                and not variables[name].is_process,
            )
            for name in variables.order
        }
    )


def argument_annotation(
    *,
    name: ReferenceName,
    roles: frozendict[ReferenceName, RoleAlias],
    functions: frozendict[str, object],  # noqa: PAN001 - regime slots hold functions, `Phased` pairs and `None` masks
) -> str | None:
    """Return the annotation of `name` as an argument of an engine-built function.

    Args:
        name: The argument.
        roles: The role alias of each state and action of the regime.
        functions: The functions that may read `name`.

    Returns:
        The role alias of a state or action; else the annotation every
        annotating function agrees on; `None` when no function annotates it.

    Raises:
        ModelInitializationError: If functions annotate `name` differently.

    """
    role = roles.get(name)
    if role is not None:
        return role
    return agreed_annotation(name=name, functions=functions)


def agreed_annotation(
    *,
    name: ReferenceName,
    functions: frozendict[str, object],  # noqa: PAN001 - regime slots hold functions, `Phased` pairs and `None` masks
) -> str | None:
    """Return the annotation every function that annotates `name` gives it.

    Conditions and builders of age-specialized functions carry no user
    annotation and are not consulted.

    Returns:
        The agreed annotation; `None` when no function annotates `name`.

    Raises:
        ModelInitializationError: If functions annotate `name` differently; the
            error names each function and its annotation.

    """
    annotated = tuple(
        (function_name, annotation)
        for function_name in in_message_order(functions)
        if callable(function := functions[function_name])
        and not isinstance(function, Condition | _AgeSpecialized)
        and (
            annotation := ensure_annotations_are_strings(get_annotations(function)).get(
                name
            )
        )
        not in {None, "no_annotation_found"}
    )
    distinct = unique_in_order(tuple(annotation for _, annotation in annotated))
    if len(distinct) > 1:
        listed = ", ".join(
            f"'{function_name}': {annotation}"
            for function_name, annotation in annotated
        )
        msg = (
            f"The argument '{name}' is annotated differently by the regime's "
            f"functions ({listed}). An argument has one annotation across them."
        )
        raise ModelInitializationError(msg)
    return distinct[0] if distinct else None


def replacement_annotation(
    *,
    name: ReferenceName,
    functions: frozendict[str, object],  # noqa: PAN001 - regime slots hold functions, `Phased` pairs and `None` masks
) -> str:
    """Return the annotation a function that replaces the producer of `name` returns.

    Its readers' agreed annotation, else the return annotation of the producer
    it replaces. A name that no function produces or reads takes `FloatND`:
    nothing in the graph compares its annotation.

    Raises:
        ModelInitializationError: If the readers disagree, if they disagree with
            the producer, or if a producer or reader exists and none annotates
            `name`.

    """
    read = agreed_annotation(name=name, functions=functions)
    producer = functions.get(name)
    produced = (
        ensure_annotations_are_strings(get_annotations(producer)).get("return")
        if callable(producer)
        else None
    )
    produced = None if produced == "no_annotation_found" else produced
    if read is not None and produced is not None and read != produced:
        msg = (
            f"'{name}' is returned as {produced} by its function and read as "
            f"{read}. A value has one annotation across the regime's functions."
        )
        raise ModelInitializationError(msg)
    annotation = read if read is not None else produced
    if (
        annotation is None
        and producer is None
        and not any(
            callable(function) and name in inspect.signature(function).parameters
            for function in functions.values()
        )
    ):
        return "FloatND"
    if annotation is None:
        msg = (
            f"Neither the function of '{name}' nor a function that reads it "
            "annotates it; annotate its return."
        )
        raise ModelInitializationError(msg)
    return annotation
