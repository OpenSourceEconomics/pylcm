"""Lower `ConditionalAction` declarations to the pin constraints they mean.

A conditional action is active where every condition on the regime's discrete
actions holds and takes its inactive node elsewhere. That is the feasible set of
the constraint `conditions hold | action == inactive node`, which this module adds
to the regime's constraints once model-level slots are merged, so every discrete
action a condition names is known.
"""

import inspect
from dataclasses import dataclass

import jax.numpy as jnp

from _lcm.typing import DiscreteGridValue
from lcm.grids import ConditionalAction, DiscreteGrid
from lcm.regime import (
    ActionEntry,
    ConstraintEntry,
)
from lcm.typing import (
    ActionName,
    BoolND,
    Float1D,
    FloatND,
    FunctionName,
    IntND,
    RegimeName,
)


def add_conditional_action_pins(
    *,
    regime_name: RegimeName,
    actions: frozendict[ActionName, ActionEntry],
    action_order: tuple[ActionName, ...],
    constraints: frozendict[FunctionName, ConstraintEntry],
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
) -> _SignedPin:
    """Return the pin, signed with the role aliases of the actions it reads.

    Each condition holds the listed values as the discrete grid takes them, so an
    integer grid compares integers: the float `2.0**24` names the int `2**24` and
    cannot round `2**24 + 1` onto it in float32. `_condition_errors` has checked
    that the grid takes every listed value.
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
    return _sign(pin=pin)


def _sign(*, pin: _ConditionalActionPin) -> _SignedPin:
    """Sign the pin: it reads its conditional action and the discrete actions."""
    return _SignedPin(
        pin=pin,
        annotations=frozendict(
            {
                **dict.fromkeys(pin.condition_names, "DiscreteAction"),
                pin.action_name: "ContinuousAction",
            }
        ),
    )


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
