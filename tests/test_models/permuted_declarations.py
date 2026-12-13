"""Rebuild a model with its declaration mappings written in another key order.

A mapping carries names and no order, so the order in which a model's `regimes`
and `shocks`, the `shocks` of each `ShockGroup`, and each regime's `states`,
`state_transitions`, `actions`, `joint_transitions` (its targets and each
target's kernels) and the `utilities` of a `CollectiveUtility`, are written must
not change any result. `build_permuted` calls an unchanged model
factory and rewrites those mappings in the `Model(...)` call it makes. The order
of the members (`CollectiveUtility.tie_order`) and of the shocks inside one
`ShockGroup` (`ShockGroup.order`) is named by the API and left alone.
"""

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import pytest

from lcm import CollectiveUtility, Model
from lcm.regime import Regime
from lcm.shocks import ShockGroup

type KeyOrder = Callable[[tuple[str, ...]], tuple[str, ...]]

_MODEL_MAPPINGS = ("regimes", "shocks", "states", "state_transitions", "actions")


def reversed_order(names: tuple[str, ...]) -> tuple[str, ...]:
    """Return `names` back to front."""
    return names[::-1]


def rotated_order(names: tuple[str, ...]) -> tuple[str, ...]:
    """Return `names` with the first moved to the end; reverses two names."""
    return names[1:] + names[:1]


def build_permuted(*, factory: Callable[[], Model], order: KeyOrder) -> Model:
    """Build `factory()` with every declaration mapping's keys put in `order`."""
    original = Model.__init__
    changed = False

    def checked_order(names: tuple[str, ...]) -> tuple[str, ...]:
        nonlocal changed
        result = order(names)
        assert set(result) == set(names)
        assert len(result) == len(names)
        changed |= result != names
        return result

    def permuted_init(
        self: Model,
        **kwargs: Any,  # noqa: PAN002 - forwards `Model`'s keyword arguments
    ) -> None:
        for key in _MODEL_MAPPINGS:
            if key in kwargs:
                kwargs[key] = _permuted(mapping=kwargs[key], order=checked_order)
        if "shocks" in kwargs:
            kwargs["shocks"] = {
                name: _permuted_group(group=group, order=checked_order)
                for name, group in kwargs["shocks"].items()
            }
        if "regimes" in kwargs:
            kwargs["regimes"] = {
                name: _permuted_regime(regime=regime, order=checked_order)
                for name, regime in kwargs["regimes"].items()
            }
        original(self, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Model, "__init__", permuted_init)
        model = factory()
    assert changed, "The fixture must exercise a nontrivial permutation."
    return model


def _permuted_group(*, group: ShockGroup, order: KeyOrder) -> ShockGroup:
    return replace(group, shocks=_permuted(mapping=group.shocks, order=order))


def _permuted_regime(*, regime: Regime, order: KeyOrder) -> Regime:
    return regime.replace(
        states=_permuted(mapping=regime.states, order=order),
        state_transitions=_permuted(mapping=regime.state_transitions, order=order),
        actions=_permuted(mapping=regime.actions, order=order),
        joint_transitions={
            target: _permuted(mapping=kernels, order=order)
            for target, kernels in _permuted(
                mapping=regime.joint_transitions, order=order
            ).items()
        },
        functions={
            name: replace(
                function, utilities=_permuted(mapping=function.utilities, order=order)
            )
            if isinstance(function, CollectiveUtility)
            else function
            for name, function in regime.functions.items()
        },
    )


def _permuted[V](*, mapping: Mapping[str, V], order: KeyOrder) -> dict[str, V]:
    return {key: mapping[key] for key in order(tuple(mapping))}
