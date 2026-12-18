"""Require the role alias on every argument that reads a state or an action.

A model function annotates an argument that names a declared state or action of
its regime with the alias of that role and grid kind: `ContinuousState`,
`DiscreteState`, `ContinuousAction` or `DiscreteAction`. The rule runs in one
direction only: a role alias on a name that is no state or action of the regime
(a derived value, a state that only another phase declares) stays allowed.
Return annotations are not covered.
"""

import inspect
from dataclasses import dataclass, fields
from typing import cast

from dags import get_annotations
from dags.annotations import ensure_annotations_are_strings

from _lcm.argument_annotations import RoleAlias, role_alias
from _lcm.composition_actions import (
    CompositionActionFunctionDemand,
    composition_action_functions,
)
from _lcm.gated_edge import GatedEdge
from _lcm.grids import Grid
from _lcm.regime_building.collective import member_slots
from _lcm.regime_building.transitions import _is_process_state
from _lcm.regime_law import RegimeLaw, RegimeLaws
from _lcm.shock_registry import ShockRegistry
from _lcm.typing import AgeValue
from _lcm.utils.containers import in_message_order, unique_in_order
from lcm.condition import Condition
from lcm.exceptions import ModelInitializationError
from lcm.grids import DiscreteGrid
from lcm.phased import Phased
from lcm.regime import ActionEntry, StateEntry
from lcm.regime import Regime as UserRegime
from lcm.transition import (
    AgeSpecializedFunction,
    AgeSpecializedGrid,
    JointTransition,
    _AgeSpecialized,
)
from lcm.typing import (
    FunctionName,
    Phase,
    RegimeName,
    StateName,
    StateOrActionName,
    UserFunction,
)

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


def regime_roles(
    *, regime: UserRegime, phase: Phase
) -> frozendict[StateOrActionName, RoleAlias]:
    """Return the role alias of each state and action a regime declares in a phase."""
    return frozendict(
        {
            **_phase_roles(entries=frozendict(regime.states), phase=phase, state=True),
            **_phase_roles(
                entries=frozendict(regime.actions), phase=phase, state=False
            ),
        }
    )


def role_annotation_violations(
    *,
    roles: frozendict[RegimeName, RegimeRoles],
    regime_names: tuple[RegimeName, ...],
    regimes: frozendict[RegimeName, UserRegime],
    laws: RegimeLaws,
    koopmans_aggregator: UserFunction,
    composition_demand: CompositionActionFunctionDemand,
    shock_registry: ShockRegistry,
    coordinates: frozendict[RegimeName, frozendict[Phase, AgeValue]],
) -> tuple[RoleAnnotationViolation, ...]:
    """Return every argument of a model that reads a state or action without its alias.

    A gate and the projections of its routes run on the target regime's grid,
    so they are checked against the target's states and actions.

    Args:
        roles: The declared roles (see `declared_roles`).
        regime_names: The regimes in declared order.
        regimes: The regimes with model-level slots merged.
        laws: Each regime's law; its regime transition is one of the functions.
        koopmans_aggregator: The model default for a regime with no override.
        composition_demand: Paths that the policy reads in each phase.
        shock_registry: Original law declarations and their consumer bindings.
        coordinates: Per regime and phase, the first age or period the phase
            evaluates the regime at, where a function built per age or period is
            built to read its annotations; every build has the same signature.

    Returns:
        The violations by regime in declared order, then by function name, then
        by argument in signature order; a regime's gates follow its own
        functions. A function that runs in both phases appears once.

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
            for readers, read_roles in (
                (
                    _readers(
                        koopmans_aggregator=koopmans_aggregator,
                        regime=regimes[regime_name],
                        phase=phase,
                        law=laws.get(regime_name),
                        coordinate=coordinates.get(regime_name, frozendict()).get(
                            phase
                        ),
                    ),
                    roles[regime_name][phase],
                ),
                (
                    _callback_readers(
                        regime_name=regime_name,
                        regime=regimes[regime_name],
                        phase=phase,
                        composition_demand=composition_demand,
                        shock_registry=shock_registry,
                        coordinate=coordinates.get(regime_name, frozendict()).get(
                            phase
                        ),
                    ),
                    roles[regime_name][phase],
                ),
                *(
                    (
                        _gate_readers(
                            edge=edge,
                            target=target,
                            phase=phase,
                            coordinate=coordinates.get(target, frozendict()).get(phase),
                        ),
                        roles[target][phase],
                    )
                    for target, edge in _gated_edges(laws.get(regime_name)).items()
                    if target in roles
                ),
            )
            for function_name in in_message_order(readers)
            for argument in _parameters(readers[function_name])
            if (expected := read_roles.get(argument)) is not None
            if (
                annotation := _annotation(
                    function=readers[function_name], argument=argument
                )
            )
            != expected
        )
    )


def _callback_readers(
    *,
    regime_name: RegimeName,
    regime: UserRegime,
    phase: Phase,
    composition_demand: CompositionActionFunctionDemand,
    shock_registry: ShockRegistry,
    coordinate: AgeValue | None,
) -> frozendict[FunctionName, UserFunction]:
    """Composition projections read the source, as do the other composition slots.

    Each shock law reads its own consuming regime, which can be a destination.
    Read its original callbacks before categorical adapters change their signatures.
    """
    paths = composition_demand[regime_name][phase]
    composition = composition_action_functions(
        declaration=regime.composition_action, phase=phase
    )
    return _checkable(
        candidates=frozendict(
            {
                **{
                    ".".join(path): function
                    for path, function in composition.items()
                    if path in paths
                },
                **{
                    f"shocks['{name}']['{shock}'].{field.name}": value
                    for name in regime.shocks
                    if (regime_name, phase, name) in shock_registry.bindings
                    for group in (shock_registry.groups[name],)
                    for shock in group.order
                    for law in (group.shocks[shock],)
                    for field in fields(law)
                    if field.name != "categories"
                    and callable(value := getattr(law, field.name))
                },
            }
        ),
        coordinate=coordinate,
    )


def _gated_edges(law: RegimeLaw | None) -> frozendict[RegimeName, GatedEdge]:
    return frozendict() if law is None else law.gated_edges


def _gate_readers(
    *,
    edge: GatedEdge,
    target: RegimeName,
    phase: Phase,
    coordinate: AgeValue | None,
) -> frozendict[FunctionName, UserFunction]:
    """Return the gate of an edge and the projections its routes use in the phase."""
    return _checkable(
        candidates=frozendict(
            {
                f"gates['{target}'].predicate": edge.gate,
                **{
                    f"gates['{target}'].routes['{leg}'].projection['{state}']": (
                        fallback.projection[state]
                    )
                    for leg in in_message_order(edge.legs)
                    for fallback in (
                        edge.legs[leg].solve_fallback
                        if phase == "solve"
                        else edge.legs[leg].simulate_fallback,
                    )
                    for state in in_message_order(frozendict(fallback.projection))
                },
            }
        ),
        coordinate=coordinate,
    )


def fail_if_role_annotations_are_missing(
    *,
    roles: frozendict[RegimeName, RegimeRoles],
    regime_names: tuple[RegimeName, ...],
    regimes: frozendict[RegimeName, UserRegime],
    laws: RegimeLaws,
    koopmans_aggregator: UserFunction,
    composition_demand: CompositionActionFunctionDemand,
    shock_registry: ShockRegistry,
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
        koopmans_aggregator=koopmans_aggregator,
        composition_demand=composition_demand,
        shock_registry=shock_registry,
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
    if not isinstance(side, Grid | AgeSpecializedGrid):
        return None
    return role_alias(state=state, discrete=isinstance(side, DiscreteGrid))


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


def _aggregator_readers(
    *,
    regime: UserRegime,
    phase: Phase,
    law: RegimeLaw | None,
    koopmans_aggregator: UserFunction,
) -> frozendict[FunctionName, UserFunction]:
    """Collect the value and choice functions active in this phase."""
    if law is None or law.terminal:
        return frozendict()
    value = regime.get_koopmans_aggregator(phase=phase)
    objective = regime.get_objective_aggregator(phase=phase)
    slots: tuple[tuple[str, UserFunction], ...] = member_slots(
        base="koopmans_aggregator",
        declaration=koopmans_aggregator if value is None else value,
        members=regime.members,
    )
    return frozendict(
        {
            **dict(slots),
            **(
                {"koopmans_aggregator.objective": objective}
                if objective is not None
                else {}
            ),
        }
    )


def _readers(
    *,
    regime: UserRegime,
    phase: Phase,
    law: RegimeLaw | None,
    koopmans_aggregator: UserFunction,
    coordinate: AgeValue | None,
) -> frozendict[FunctionName, UserFunction]:
    """Return every user function the regime evaluates in the phase (`_checkable`)."""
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
        **_aggregator_readers(
            regime=regime, phase=phase, law=law, koopmans_aggregator=koopmans_aggregator
        ),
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
    return _checkable(candidates=frozendict(candidates), coordinate=coordinate)


def _checkable(
    *,
    candidates: frozendict[str, object],  # noqa: PAN001 - regime slots hold functions, conditions, grid builders and `None` masks
    coordinate: AgeValue | None,
) -> frozendict[FunctionName, UserFunction]:
    """Return the functions the user wrote behind the candidates, built where needed.

    Constraints written as conditions, grid builders and `fixed_transition`
    identities carry no user annotation and are left out; the engine annotates
    an identity from its state's grid. A callable the engine built stands for
    the user functions it names (`_user_functions`); where it names several,
    each is listed under the candidate's name and its position.
    """
    built = tuple(
        (
            name,
            function.build(coordinate)
            if isinstance(function, AgeSpecializedFunction)
            else function,
        )
        for name in in_message_order(candidates)
        for function in (candidates[name],)
        if _carries_user_annotations(function)
        and (
            not isinstance(function, _AgeSpecialized)
            or (isinstance(function, AgeSpecializedFunction) and coordinate is not None)
        )
    )
    return frozendict(
        {
            (name if len(sources) == 1 else f"{name}[{position}]"): source
            for name, function in built
            for sources in (
                tuple(
                    source
                    for source in _user_functions(function)
                    if _carries_user_annotations(source)
                ),
            )
            for position, source in enumerate(sources)
        }
    )


def _carries_user_annotations(function: object) -> bool:  # noqa: PAN001 - any slot value
    return (
        callable(function)
        and not isinstance(function, Condition)
        and not getattr(function, "_is_auto_identity", False)
    )


def _user_functions(function: object) -> tuple[UserFunction, ...]:  # noqa: PAN001 - any callable a regime slot holds
    """Return the functions the user wrote that `function` stands for.

    A callable object the engine defines names them: `__lcm_source__` (one),
    `__lcm_sources__` (several, or none for a function the engine writes
    itself), or `__wrapped__`. A function, a callable object the user defines,
    and an engine object that holds no user function stand for themselves.

    Raises:
        ModelInitializationError: If a callable object the engine defines holds
            a user function and names no source; that function's annotations
            would go unchecked.

    """
    source = getattr(function, "__lcm_source__", None)
    if source is not None:
        return _user_functions(source)
    sources = getattr(function, "__lcm_sources__", None)
    if sources is not None:
        return tuple(found for item in sources for found in _user_functions(item))
    wrapped = getattr(function, "__wrapped__", None)
    if wrapped is not None and _is_engine_object(function):
        return _user_functions(wrapped)
    if not _is_engine_object(function) or not _holds_user_function(function):
        return (cast("UserFunction", function),)
    msg = (
        f"The engine's callable {type(function).__qualname__} holds a user "
        "function but names none it stands for, so the role annotations of its "
        "arguments cannot be checked."
    )
    raise ModelInitializationError(msg)


# Packages whose callables are no user functions when an engine object holds them.
_LIBRARY_PACKAGES = frozenset(
    {"lcm", "_lcm", "dags", "jax", "jaxlib", "numpy", "beartype", "builtins"}
)


def _package(value: object) -> str:  # noqa: PAN001 - any callable
    module = (
        getattr(value, "__module__", None)
        if inspect.isroutine(value)
        else type(value).__module__
    )
    return (module or "").split(".")[0]


def _is_engine_object(function: object) -> bool:  # noqa: PAN001 - any callable
    return not inspect.isroutine(function) and _package(function) in {"lcm", "_lcm"}


def _holds_user_function(function: object) -> bool:  # noqa: PAN001 - any callable
    """Whether an engine object holds a callable a user wrote (or a tuple of them)."""
    attributes = frozendict(getattr(function, "__dict__", {}))
    return any(
        callable(item) and _package(item) not in _LIBRARY_PACKAGES
        for name in in_message_order(attributes)
        for item in (
            attributes[name]
            if isinstance(attributes[name], tuple)
            else (attributes[name],)
        )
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
