"""Lower `ConditionalAction` declarations to the pin constraints they mean.

A conditional action is active where every condition on the regime's discrete
actions holds and takes its inactive node elsewhere. That is the feasible set of
the constraint `conditions hold | action == inactive node`, which this module adds
to the regime's constraints once model-level slots are merged, so every discrete
action a condition names is known.
"""

import inspect
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import jax.numpy as jnp
from dags import get_annotations
from dags.annotations import ensure_annotations_are_strings

from _lcm.regime_building.age_specialization import resolve_node
from _lcm.time import TimeAxis, specialization_coordinate_at
from _lcm.typing import DiscreteGridValue
from lcm.collective import CollectiveUtility
from lcm.grids import ConditionalAction, DiscreteGrid
from lcm.phased import Phased
from lcm.regime import (
    ActionEntry,
    ConstraintEntry,
    FunctionEntry,
    StateTransitionEntry,
)
from lcm.regime import Regime as UserRegime
from lcm.transition import AgeSpecializedFunction
from lcm.typing import (
    ActionName,
    BoolND,
    Float1D,
    FloatND,
    FunctionName,
    IntND,
    ReferenceName,
    RegimeName,
    UserFunction,
)

# A regime entry whose callables may read a conditional action's arguments.
type _Reader = FunctionEntry | ConstraintEntry | StateTransitionEntry


def add_conditional_action_pins(
    *,
    regime_name: RegimeName,
    actions: frozendict[ActionName, ActionEntry],
    action_order: tuple[ActionName, ...],
    constraints: frozendict[FunctionName, ConstraintEntry],
    readers: tuple[_Reader, ...],
) -> tuple[
    frozendict[FunctionName, ConstraintEntry],
    tuple[FunctionName, ...],
    tuple[str, ...],
]:
    """Add one pin constraint per conditional action of a merged regime.

    Args:
        regime_name: Name of the regime, for error messages.
        action_order: Names of the merged actions in declaration order.
        actions: Mapping of the regime's merged action names to their grids.
        constraints: Mapping of the regime's merged constraint names to
            constraints.
        readers: The regime's merged functions, constraints and state
            transitions, read for the annotations the pins copy.

    Returns:
        The constraints with the pins added, the pin names and error messages for
        conditions the regime cannot evaluate.

    """
    discrete = frozendict(
        {name: grid for name, grid in actions.items() if isinstance(grid, DiscreteGrid)}
    )
    pinned: dict[FunctionName, ConstraintEntry] = dict(constraints)
    errors: list[str] = []
    pin_names = []
    for action_name in action_order:
        grid = actions[action_name]
        if not isinstance(grid, ConditionalAction):
            continue
        pin_name = f"conditional_action_{action_name}"
        reserved = (
            (
                f"Regime {regime_name!r}: the constraint name {pin_name!r} is "
                f"reserved for the conditional action {action_name!r}."
            ),
        )
        # Model build turns the grid into the action's candidate values at the
        # current precision; the pin reads its node from that same generation.
        nodes = grid.to_jax()
        condition_errors = (
            *_condition_errors(
                regime_name=regime_name,
                action_name=action_name,
                action=grid,
                discrete=discrete,
            ),
            *(reserved if pin_name in pinned else ()),
            *_repeated_node_errors(
                regime_name=regime_name,
                action_name=action_name,
                action=grid,
                nodes=nodes,
            ),
        )
        errors.extend(condition_errors)
        if not condition_errors:
            pin_names.append(pin_name)
            pinned[pin_name] = _create_pin(
                action_order=action_order,
                action_name=action_name,
                action=grid,
                discrete=discrete,
                nodes=nodes,
                readers=readers,
            )
    return frozendict(pinned), tuple(pin_names), tuple(errors)


@dataclass(frozen=True, kw_only=True)
class _ConditionalActionPin:
    """The mask `conditions hold | action == inactive node`, read by name.

    Every field is a plain number, string or immutable container, so the model's
    durable fingerprint covers the mask completely. Conditions follow the
    action axes regardless of the order the conditions were written in. A shipped
    callable dataclass is how the fingerprint admits engine-built callables; a
    closure defined in this package is wrapped by beartype, which the fingerprint
    refuses.
    """

    action_name: ActionName
    """Name of the conditional action."""

    conditions: tuple[tuple[ActionName, frozenset[DiscreteGridValue]], ...]
    """Discrete action names and their activating values in action axis order."""

    inactive_node: float
    """The inactive node as the grid generates it at the model's build precision."""

    node_dtype: str
    """Name of the float dtype the grid generated its nodes in at model build."""

    def __post_init__(self) -> None:
        # `with_signature` names its wrapper after the wrapped callable.
        object.__setattr__(self, "__name__", f"conditional_action_{self.action_name}")
        object.__setattr__(
            self, "__qualname__", f"conditional_action_{self.action_name}"
        )

    @property
    def condition_names(self) -> tuple[ActionName, ...]:
        """Argument names for the pin's keyword-only signature."""
        return tuple(name for name, _ in self.conditions)

    def __call__(self, **actions: FloatND | IntND) -> BoolND:
        active = jnp.asarray(True)  # noqa: FBT003
        for name, values in self.conditions:
            matches = jnp.asarray(False)  # noqa: FBT003
            for listed in values:
                matches = matches | (actions[name] == listed)
            active = active & matches
        action = actions[self.action_name]
        _fail_if_precision_differs(
            action_name=self.action_name, action=action, node_dtype=self.node_dtype
        )
        # The action takes the grid's nodes, generated by the same call at the same
        # precision as `inactive_node`, and the nodes are strictly ascending. Equality
        # therefore holds at the inactive node and at no other.
        return active | (action == self.inactive_node)


@dataclass(frozen=True, kw_only=True)
class _SignedPin:
    """The pin under a keyword-only signature with the regime's annotations."""

    pin: _ConditionalActionPin
    """The mask."""

    annotations: frozendict[ActionName, str]
    """Mapping of the pin's argument names to their annotations."""

    def __post_init__(self) -> None:
        signature = inspect.Signature(
            [
                inspect.Parameter(
                    name,
                    inspect.Parameter.KEYWORD_ONLY,
                    annotation=self.annotations[name],
                )
                for name in (*self.pin.condition_names, self.pin.action_name)
            ],
            return_annotation="BoolND",
        )
        object.__setattr__(self, "__signature__", signature)
        object.__setattr__(
            self, "__annotations__", {**self.annotations, "return": "BoolND"}
        )
        name = f"conditional_action_{self.pin.action_name}"
        object.__setattr__(self, "__name__", name)
        object.__setattr__(self, "__qualname__", name)

    def __call__(self, **actions: FloatND | IntND) -> BoolND:
        return self.pin(**actions)


def _create_pin(
    *,
    action_order: tuple[ActionName, ...],
    action_name: ActionName,
    action: ConditionalAction,
    discrete: frozendict[ActionName, DiscreteGrid],
    nodes: Float1D,
    readers: tuple[_Reader, ...],
) -> _SignedPin:
    """Return the pin, signed with the annotations the regime's readers give.

    Each condition holds the listed values as the discrete grid takes them, so an
    integer grid compares integers: the float `2.0**24` names the int `2**24` and
    cannot round `2**24 + 1` onto it in float32. `_condition_errors` has checked
    that the grid takes every listed value.

    A reader built per age or period is not a callable yet, so its arguments keep
    the default annotations here; `bind_specialized_annotations` signs them once
    the model's time axis is known.
    """
    pin = _ConditionalActionPin(
        action_name=action_name,
        conditions=tuple(
            (
                name,
                frozenset(
                    value
                    for value in _values_taken(grid=discrete[name])
                    if value in action.active_when[name]
                ),
            )
            for name in action_order
            if name in action.active_when
        ),
        inactive_node=float(nodes[action.inactive_index]),
        node_dtype=str(nodes.dtype),
    )
    return _sign(pin=pin, readers=readers)


def bind_specialized_annotations(
    *,
    user_regimes: frozendict[RegimeName, UserRegime],
    ages: TimeAxis | None,
    active_periods_by_regime: frozendict[RegimeName, tuple[int, ...]] | None,
    visited_periods_by_regime: frozendict[RegimeName, tuple[int, ...]] | None = None,
) -> frozendict[RegimeName, UserRegime]:
    """Re-sign conditional-action pins whose readers are built per age or period.

    Every concrete callable such a reader builds has the same call signature at
    every age or period. Each phase's reader is built where that phase needs it:
    a solve reader at the regime's first solved period, a simulation reader at the
    first period agents visit, since a simulation factory need not be defined at
    a period the regime is only valued in.

    Args:
        user_regimes: Mapping of regime names to merged regimes.
        ages: The model's time axis; `None` leaves the regimes unchanged.
        active_periods_by_regime: The periods each regime is solved in; `None`
            leaves the regimes unchanged.
        visited_periods_by_regime: The periods agents can be in each regime;
            `None`, or no visited period, builds simulation readers at the first
            solved period too.

    Returns:
        The regimes, with re-signed pins where a reader is built per age or period.

    """
    if ages is None or active_periods_by_regime is None:
        return user_regimes
    bound: dict[RegimeName, UserRegime] = {}
    for name, regime in user_regimes.items():
        pins = {
            pin_name: constraint
            for pin_name, constraint in regime.constraints.items()
            if isinstance(constraint, _SignedPin)
        }
        readers = (
            *(regime.functions[key] for key in sorted(regime.functions)),
            *(regime.constraints[key] for key in sorted(regime.constraints)),
            *(
                regime.state_transitions[key]
                for key in sorted(regime.state_transitions)
            ),
        )
        periods = active_periods_by_regime.get(name, ())
        if not pins or not periods or not any(_specialized(readers)):
            bound[name] = regime
            continue
        visited = (
            periods
            if visited_periods_by_regime is None
            else visited_periods_by_regime.get(name, ()) or periods
        )
        resolved = tuple(
            _resolved(
                readers=readers,
                coordinate=specialization_coordinate_at(ages=ages, step=periods[0]),
                simulated_coordinate=specialization_coordinate_at(
                    ages=ages, step=visited[0]
                ),
            )
        )
        bound[name] = regime.rebuild(
            constraints={
                key: _sign(pin=pins[key].pin, readers=resolved)
                if key in pins
                else regime.constraints[key]
                for key in regime.constraint_order
            }
        )
    return frozendict(bound)


def _sign(*, pin: _ConditionalActionPin, readers: tuple[_Reader, ...]) -> _SignedPin:
    arg_names = (*pin.condition_names, pin.action_name)
    return _SignedPin(
        pin=pin,
        annotations=frozendict(
            (
                name,
                _find_annotation(callables=_callables(readers), arg_name=name)
                or (
                    "ContinuousAction" if name == pin.action_name else "DiscreteAction"
                ),
            )
            for name in arg_names
        ),
    )


def _resolved[A: (int, float)](
    *,
    readers: tuple[_Reader, ...],
    coordinate: A,
    simulated_coordinate: A,
) -> Iterator[_Reader]:
    """Yield `readers` with every callable built per age or period built, through
    phased and per-target entries.

    The simulation side of a phased reader is built at `simulated_coordinate`;
    everything else, including readers shared by both phases, at `coordinate`.
    """
    for reader in readers:
        if isinstance(reader, AgeSpecializedFunction):
            yield resolve_node(node=reader, age=coordinate)
        elif isinstance(reader, Phased):
            yield from _resolved(
                readers=(reader.solve,),
                coordinate=coordinate,
                simulated_coordinate=coordinate,
            )
            yield from _resolved(
                readers=(reader.simulate,),
                coordinate=simulated_coordinate,
                simulated_coordinate=simulated_coordinate,
            )
        elif isinstance(reader, Mapping):
            yield from _resolved(
                readers=tuple(reader[key] for key in sorted(reader)),
                coordinate=coordinate,
                simulated_coordinate=simulated_coordinate,
            )
        else:
            yield reader


def _repeated_node_errors(
    *,
    regime_name: RegimeName,
    action_name: ActionName,
    action: ConditionalAction,
    nodes: Float1D,
) -> tuple[str, ...]:
    """Return an error when the inactive node's value occurs at another node too.

    The pin identifies the inactive node by its value, which needs the value to be
    unique among the nodes the grid generates at the build precision. A very narrow
    or very fine grid can round neighbouring nodes to one value.
    """
    count = int((nodes == nodes[action.inactive_index]).sum())
    if count == 1:
        return ()
    node = float(nodes[action.inactive_index])
    return (
        (
            f"Regime {regime_name!r}: the inactive node {node!r} of the conditional "
            f"action {action_name!r} occurs {count} times among the grid's "
            f"{nodes.dtype} nodes, so it does not name one node. Use a grid whose "
            "nodes are distinct at this precision."
        ),
    )


def _fail_if_precision_differs(
    *, action_name: ActionName, action: FloatND, node_dtype: str
) -> None:
    if str(action.dtype) != node_dtype:
        raise TypeError(
            f"The conditional action {action_name!r} was built at {node_dtype} but is "
            f"evaluated at {action.dtype}. Build the model at the precision it is "
            "solved and simulated at."
        )


def _condition_errors(
    *,
    regime_name: RegimeName,
    action_name: ActionName,
    action: ConditionalAction,
    discrete: frozendict[ActionName, DiscreteGrid],
) -> tuple[str, ...]:
    errors = []
    for name, values in sorted(action.active_when.items()):
        if name not in discrete:
            errors.append(
                f"Regime {regime_name!r}: the conditional action {action_name!r} "
                f"depends on {name!r}, which is not a discrete action of the "
                f"regime. Its discrete actions are {sorted(discrete)}."
            )
            continue
        taken = _values_taken(grid=discrete[name])
        missing = sorted(values - taken)
        if missing:
            errors.append(
                f"Regime {regime_name!r}: the conditional action {action_name!r} "
                f"lists {missing} for {name!r}, which does not take them. It takes "
                f"{sorted(taken)}."
            )
    return tuple(errors)


def _values_taken(*, grid: DiscreteGrid) -> frozenset[DiscreteGridValue]:
    """Return the values user functions see for a discrete action."""
    return frozenset(grid.values if grid.values is not None else grid.codes)


def _find_annotation(
    *, callables: Iterator[UserFunction], arg_name: ReferenceName
) -> str | None:
    """Copy an agreed annotation, leaving conflicting reader types to DAG validation."""
    declared = set()
    for func in callables:
        if isinstance(func, _SignedPin):
            continue
        annotations = ensure_annotations_are_strings(get_annotations(func))
        if arg_name in annotations:
            declared.add(annotations[arg_name])
    if len(declared) != 1:
        return None
    (annotation,) = declared
    return annotation


def _callables(readers: tuple[_Reader, ...]) -> Iterator[UserFunction]:
    """Yield the plain callables in `readers`, through phased and per-target entries.

    Callables built per age or period are left to `_specialized`.
    """
    for reader in readers:
        if isinstance(reader, Phased):
            yield from _callables((reader.solve, reader.simulate))
        elif isinstance(reader, Mapping):
            yield from _callables(tuple(reader[key] for key in sorted(reader)))
        elif isinstance(reader, CollectiveUtility):
            yield from _callables(
                tuple(reader.utilities[key] for key in sorted(reader.utilities))
            )
        elif callable(reader) and not isinstance(
            reader, AgeSpecializedFunction | _SignedPin
        ):
            yield reader


def _specialized(readers: tuple[_Reader, ...]) -> Iterator[AgeSpecializedFunction]:
    """Yield the callables in `readers` built per age or period, through entries."""
    for reader in readers:
        if isinstance(reader, AgeSpecializedFunction):
            yield reader
        elif isinstance(reader, Phased):
            yield from _specialized((reader.solve, reader.simulate))
        elif isinstance(reader, Mapping):
            yield from _specialized(tuple(reader[key] for key in sorted(reader)))
        elif isinstance(reader, CollectiveUtility):
            yield from _specialized(
                tuple(reader.utilities[key] for key in sorted(reader.utilities))
            )
