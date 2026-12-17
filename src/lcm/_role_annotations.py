"""Require the role alias on every argument that reads a state or an action.

A model function annotates an argument that names a declared state or action of
its regime with the alias of that role and grid kind: `ContinuousState`,
`DiscreteState`, `ContinuousAction` or `DiscreteAction`. The rule runs in one
direction only: a role alias on a name that is no state or action of the regime
(a derived value, a state that only another phase declares) stays allowed.
Return annotations are not covered.
"""

import inspect
from dataclasses import dataclass
from typing import Literal, cast

from dags import get_annotations
from dags.annotations import ensure_annotations_are_strings

from _lcm.grids import Grid
from _lcm.regime_building.transitions import _is_process_state
from _lcm.regime_law import RegimeLaw, RegimeLaws
from _lcm.typing import AgeValue
from _lcm.utils.containers import in_message_order, unique_in_order
from lcm.condition import Condition
from lcm.exceptions import ModelInitializationError
from lcm.grids import DiscreteGrid
from lcm.phased import Phased
from lcm.regime import ActionEntry, StateEntry
from lcm.regime import Regime as UserRegime
from lcm.transition import AgeSpecializedFunction, JointTransition, _AgeSpecialized
from lcm.typing import (
    FunctionName,
    Phase,
    RegimeName,
    StateName,
    StateOrActionName,
    UserFunction,
)

type RoleAlias = Literal[
    "ContinuousState", "DiscreteState", "ContinuousAction", "DiscreteAction"
]
type RegimeRoles = frozendict[Phase, frozendict[StateOrActionName, RoleAlias]]

PHASES: tuple[Phase, Phase] = ("solve", "simulate")


@dataclass(frozen=True, kw_only=True)
class RoleAnnotationViolation:
    """One argument that reads a state or action without its role alias."""

    regime_name: RegimeName
    function_name: FunctionName
    argument: StateOrActionName
    found: str | None
    """The argument's annotation, `None` when it has none."""
    expected: RoleAlias
    function: UserFunction
    """The function whose argument is annotated, for locating its source."""

    def describe(self) -> str:
        """Return the line the model error lists this violation on."""
        found = "no annotation" if self.found is None else self.found
        return (
            f"regime '{self.regime_name}', function '{self.function_name}', "
            f"argument '{self.argument}': {found}, expected {self.expected}"
        )


def declared_roles(
    *,
    regimes: frozendict[RegimeName, UserRegime],
    states: frozendict[StateName, StateEntry],
    actions: frozendict[StateOrActionName, ActionEntry],
) -> frozendict[RegimeName, RegimeRoles]:
    """Return the role alias of each declared state and action, per regime and phase.

    Model-level states and actions count in every regime that does not mask them
    with `None`. A `Phased` state is a state in a phase whose side is a grid and
    a derived value in a phase whose side is a function.

    Args:
        regimes: The regimes as the user declared them.
        states: Model-level states.
        actions: Model-level actions.

    Returns:
        Per regime and phase, each state or action name with its role alias.

    """
    return frozendict(
        {
            regime_name: frozendict(
                {
                    phase: frozendict(
                        {
                            **_phase_roles(
                                entries=frozendict({**states, **regime.states}),
                                phase=phase,
                                state=True,
                            ),
                            **_phase_roles(
                                entries=frozendict({**actions, **regime.actions}),
                                phase=phase,
                                state=False,
                            ),
                        }
                    )
                    for phase in PHASES
                }
            )
            for regime_name, regime in regimes.items()
        }
    )


def role_annotation_violations(
    *,
    roles: frozendict[RegimeName, RegimeRoles],
    regime_names: tuple[RegimeName, ...],
    regimes: frozendict[RegimeName, UserRegime],
    laws: RegimeLaws,
    coordinates: frozendict[RegimeName, frozendict[Phase, AgeValue]],
) -> tuple[RoleAnnotationViolation, ...]:
    """Return every argument of a model that reads a state or action without its alias.

    Args:
        roles: The declared roles (see `declared_roles`).
        regime_names: The regimes in declared order.
        regimes: The regimes with model-level slots merged.
        laws: Each regime's law; its regime transition is one of the functions.
        coordinates: Per regime and phase, the first age or period the phase
            evaluates the regime at, where a function built per age or period is
            built to read its annotations; every build has the same signature.

    Returns:
        The violations by regime in declared order, then by function name, then
        by argument in signature order. A function that runs in both phases
        appears once.

    """
    return unique_in_order(
        tuple(
            RoleAnnotationViolation(
                regime_name=regime_name,
                function_name=function_name,
                argument=argument,
                found=annotation,
                expected=expected,
                function=readers[function_name],
            )
            for regime_name in regime_names
            if regime_name in roles
            and regime_name in regimes
            # A state without a law refuses the model with its own error, once
            # the model inputs are validated; its functions are checked then.
            and not _lacks_a_state_law(
                regime=regimes[regime_name], law=laws.get(regime_name)
            )
            for phase in PHASES
            for readers in (
                _readers(
                    regime=regimes[regime_name],
                    phase=phase,
                    law=laws.get(regime_name),
                    coordinate=coordinates.get(regime_name, frozendict()).get(phase),
                ),
            )
            for function_name in in_message_order(readers)
            for argument in _parameters(readers[function_name])
            if (expected := roles[regime_name][phase].get(argument)) is not None
            if (
                annotation := _annotation(
                    function=readers[function_name], argument=argument
                )
            )
            != expected
        )
    )


def fail_if_role_annotations_are_missing(
    *,
    roles: frozendict[RegimeName, RegimeRoles],
    regime_names: tuple[RegimeName, ...],
    regimes: frozendict[RegimeName, UserRegime],
    laws: RegimeLaws,
    coordinates: frozendict[RegimeName, frozendict[Phase, AgeValue]],
) -> None:
    """Raise one error listing every argument that lacks its role alias.

    Raises:
        ModelInitializationError: If any function of a regime reads one of the
            regime's states or actions through an argument not annotated with
            the alias of its role and grid kind.

    """
    violations = role_annotation_violations(
        roles=roles,
        regime_names=regime_names,
        regimes=regimes,
        laws=laws,
        coordinates=coordinates,
    )
    if not violations:
        return
    listed = "\n".join(f"  - {v.describe()}" for v in violations)
    msg = (
        "An argument that names a state or action of its regime is annotated "
        "with the alias of its role and grid kind: ContinuousState, "
        "DiscreteState, ContinuousAction or DiscreteAction (from `lcm.typing`). "
        f"These arguments are not:\n{listed}"
    )
    raise ModelInitializationError(msg)


def _phase_roles(
    *,
    entries: frozendict[StateOrActionName, StateEntry | ActionEntry],
    phase: Phase,
    state: bool,
) -> frozendict[StateOrActionName, RoleAlias]:
    """Return the role alias of each entry a regime keeps in the phase.

    A regime entry replaces the model entry of its name; `None` masks it.
    """
    return frozendict(
        {
            name: alias
            for name, entry in entries.items()
            if (alias := _alias(entry=entry, phase=phase, state=state)) is not None
        }
    )


def _alias(
    *, entry: StateEntry | ActionEntry, phase: Phase, state: bool
) -> RoleAlias | None:
    side = (
        (entry.solve if phase == "solve" else entry.simulate)
        if isinstance(entry, Phased)
        else entry
    )
    # A joint normal group is a vector; its readers take the scalar coordinates
    # the engine derives from it, so the group name carries no role.
    if not isinstance(side, Grid | _AgeSpecialized):
        return None
    discrete = isinstance(side, DiscreteGrid)
    if state:
        return "DiscreteState" if discrete else "ContinuousState"
    return "DiscreteAction" if discrete else "ContinuousAction"


def _lacks_a_state_law(*, regime: UserRegime, law: RegimeLaw | None) -> bool:
    """Whether a state of a regime that has a continuation has no law of motion."""
    if law is not None and law.terminal:
        return False
    joint_outputs = frozenset(
        state_name
        for kernels in regime.joint_transitions.values()
        for raw in kernels.values()
        for joint in ((raw.solve, raw.simulate) if isinstance(raw, Phased) else (raw,))
        if isinstance(joint, JointTransition)
        for state_name in joint.outputs
    )
    return any(
        not _is_process_state(entry)
        and name not in regime.state_transitions
        and name not in joint_outputs
        for name, entry in regime.states.items()
    )


def _readers(
    *,
    regime: UserRegime,
    phase: Phase,
    law: RegimeLaw | None,
    coordinate: AgeValue | None,
) -> frozendict[FunctionName, UserFunction]:
    """Return every user function the regime evaluates in the phase.

    Constraints written as conditions, grid builders and `fixed_transition`
    identities carry no user annotation and are left out; the engine annotates
    an identity from its state's grid.
    """
    kernels = {
        f"joint_transitions['{target}']['{key}']": (
            (raw.solve if phase == "solve" else raw.simulate)
            if isinstance(raw, Phased)
            else raw
        )
        for target, by_key in regime.joint_transitions.items()
        for key, raw in by_key.items()
    }
    candidates = {
        **regime.get_all_functions(phase=phase, law=law),
        **{
            f"{prefix}.{part}": function
            for prefix, kernel in kernels.items()
            if isinstance(kernel, JointTransition)
            for part, function in {
                "support": kernel.support,
                "probabilities": kernel.probabilities,
                **{f"outputs['{name}']": out for name, out in kernel.outputs.items()},
            }.items()
        },
        **(
            {}
            if regime.pareto_objective is None
            else {
                f"pareto_objective.weights['{member}']": weight
                for member, weight in regime.pareto_objective.weights.items()
            }
        ),
    }
    return frozendict(
        {
            name: cast(
                "UserFunction",
                function.build(coordinate)
                if isinstance(function, AgeSpecializedFunction)
                # A finalized regime holds the engine's adapters, each naming
                # the function the user wrote.
                else getattr(function, "__lcm_source__", function),
            )
            for name, function in candidates.items()
            if callable(function)
            and not isinstance(function, Condition)
            and (
                not isinstance(function, _AgeSpecialized)
                or (
                    isinstance(function, AgeSpecializedFunction)
                    and coordinate is not None
                )
            )
            and not getattr(function, "_is_auto_identity", False)
        }
    )


def _parameters(function: UserFunction) -> tuple[StateOrActionName, ...]:
    """Return the function's arguments in signature order."""
    return tuple(inspect.signature(function).parameters)


def _annotation(*, function: UserFunction, argument: str) -> str | None:
    annotation = ensure_annotations_are_strings(get_annotations(function)).get(argument)
    if annotation in {None, "no_annotation_found"} and not inspect.isroutine(function):
        # A callable object is annotated on its `__call__`.
        annotation = ensure_annotations_are_strings(
            get_annotations(function.__call__)
        ).get(argument)
    return None if annotation in {None, "no_annotation_found"} else annotation
