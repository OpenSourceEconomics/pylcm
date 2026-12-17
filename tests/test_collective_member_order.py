"""A collective regime names its member order; the `utilities` mapping carries none.

`CollectiveUtility.tie_order` orders the member axis of every published array and
breaks ties in the members' joint choice. The direction of an ordered Pareto
weight state (`PCOnWeight.increasing_favours`) and of the candidate transfers
(`Transfer.increasing_favours`) is named by member. Writing the `utilities` keys
in another order changes nothing.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.typing import DataclassInstance
from lcm import (
    CollectiveUtility,
    CompositionAction,
    Destination,
    DiscreteGrid,
    ExecutionConfig,
    InitialNodes,
    LinSpacedGrid,
    Model,
    MutualConsent,
    PCOnWeight,
    Regime,
    Transfer,
    categorical,
)
from lcm.exceptions import RegimeInitializationError
from lcm.typing import (
    DiscreteAction,
    DiscreteState,
    FloatND,
    MemberName,
    RegimeName,
    ScalarInt,
)

type _Order = tuple[MemberName, MemberName]

_ORDERS: tuple[_Order, _Order] = (("f", "m"), ("m", "f"))


@categorical(ordered=False)
class _Household:
    couple: ScalarInt
    single_f: ScalarInt
    single_m: ScalarInt


@categorical(ordered=False)
class _Couple:
    couple: ScalarInt


@categorical(ordered=True)
class _Weight:
    low: ScalarInt
    middle_low: ScalarInt
    middle_high: ScalarInt
    high: ScalarInt


@categorical(ordered=True)
class _Work:
    leisure: ScalarInt
    work: ScalarInt


def _zero() -> float:
    return 0.0


def _ordered_utilities[T](
    *, bodies: dict[MemberName, T], order: _Order
) -> dict[MemberName, T]:
    """The same utilities, with the keys written in `order`."""
    return {member: bodies[member] for member in order}


def _single() -> Regime:
    return Regime(functions={"utility": _zero})


def _solve(
    *,
    regimes: dict[RegimeName, Regime],
    regime_id_class: type[DataclassInstance] = _Household,
) -> np.ndarray:
    model = Model(
        regimes=regimes,
        n_periods=1,
        edges={},
        initial_nodes=InitialNodes(by_period={0: "couple"}),
        regime_id_class=regime_id_class,
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )
    return np.asarray(model.solve(params={}, log_level="off").values[0]["couple"])


def _by_name(*, values: np.ndarray, tie_order: _Order) -> dict[MemberName, np.ndarray]:
    return {member: values[..., tie_order.index(member)] for member in tie_order}


# The tie: equal Pareto weights and `f` values working as much as `m` values
# leisure, so both actions maximize the objective.


def _likes_work(*, work: DiscreteAction) -> FloatND:
    return jnp.asarray(work, dtype=float)


def _likes_leisure(*, work: DiscreteAction) -> FloatND:
    return 1.0 - work


def _tie_model(*, dict_order: _Order, tie_order: _Order) -> np.ndarray:
    return _solve(
        regimes={
            "couple": Regime(
                actions={"work": DiscreteGrid(category_class=_Work)},
                functions={
                    "utility": CollectiveUtility(
                        utilities=_ordered_utilities(
                            bodies={"f": _likes_work, "m": _likes_leisure},
                            order=dict_order,
                        ),
                        tie_order=tie_order,
                    )
                },
            ),
        },
        regime_id_class=_Couple,
    )


@pytest.mark.parametrize("tie_order", _ORDERS)
@pytest.mark.parametrize("dict_order", _ORDERS)
def test_a_tie_goes_to_the_first_member_of_the_tie_order(
    *, dict_order: _Order, tie_order: _Order
) -> None:
    """The member axis and the tie follow `tie_order`, whatever the dict order."""
    values = _by_name(
        values=_tie_model(dict_order=dict_order, tie_order=tie_order),
        tie_order=tie_order,
    )

    first = tie_order[0]
    assert {member: float(value) for member, value in values.items()} == {
        member: 1.0 if member == first else 0.0 for member in tie_order
    }


# The Pareto weight state: four ordered nodes, each member's stay value at a node
# minus a penalty for choosing away from it, and an outside value of zero.

_STAY: Mapping[MemberName, tuple[int, ...]] = {"f": (-3, -1, 1, 2), "m": (4, 3, 2, 1)}


@dataclass(frozen=True, kw_only=True)
class _Payoff:
    values: tuple[int, ...]

    def __call__(self, *, mu: DiscreteState, choice: DiscreteAction) -> FloatND:
        return jnp.asarray(self.values, dtype=float)[mu] - 3.0 * (choice - mu) ** 2


def _weight_model(
    *,
    dict_order: _Order,
    tie_order: _Order,
    increasing_favours: MemberName,
    stay: Mapping[MemberName, tuple[int, ...]],
) -> np.ndarray:
    return _solve(
        regimes={
            "couple": Regime(
                states={"mu": DiscreteGrid(category_class=_Weight)},
                actions={"choice": DiscreteGrid(category_class=_Weight)},
                functions={
                    "utility": CollectiveUtility(
                        utilities=_ordered_utilities(
                            bodies={
                                member: _Payoff(values=stay[member])
                                for member in ("f", "m")
                            },
                            order=dict_order,
                        ),
                        tie_order=tie_order,
                    )
                },
                composition_action=CompositionAction(
                    rule=PCOnWeight(state="mu", increasing_favours=increasing_favours),
                    destinations={
                        member: Destination(regime=f"single_{member}", projection={})
                        for member in dict_order
                    },
                ),
            ),
            "single_f": _single(),
            "single_m": _single(),
        }
    )


# Walking from each incumbent node toward the refusing member: node 0 moves up
# to node 2, node 1 to node 2, and nodes 2 and 3 keep both members.
_WEIGHT_EXPECTED = {"f": (1, 1, 1, 2), "m": (2, 2, 2, 1)}


@pytest.mark.parametrize("tie_order", _ORDERS)
@pytest.mark.parametrize("dict_order", _ORDERS)
def test_the_weight_state_favours_the_member_it_names(
    *, dict_order: _Order, tie_order: _Order
) -> None:
    """Increasing nodes favour `increasing_favours`; the orders change nothing.

    Naming `m` instead, with the stay values written for the nodes in reverse,
    mirrors the walk: node `k` then publishes what node `3 - k` publishes when
    `f` is favoured.
    """
    favours_f = _by_name(
        values=_weight_model(
            dict_order=dict_order,
            tie_order=tie_order,
            increasing_favours="f",
            stay=_STAY,
        ),
        tie_order=tie_order,
    )
    favours_m = _by_name(
        values=_weight_model(
            dict_order=dict_order,
            tie_order=tie_order,
            increasing_favours="m",
            stay={member: values[::-1] for member, values in _STAY.items()},
        ),
        tie_order=tie_order,
    )

    for member in tie_order:
        np.testing.assert_array_equal(favours_f[member], _WEIGHT_EXPECTED[member])
        np.testing.assert_array_equal(favours_m[member], _WEIGHT_EXPECTED[member][::-1])


# The transfer: both stay values are zero; at the default share 1/2, `m`'s outside
# value is 3 and `f`'s -1, so `m` wants to leave. `f` accepts the share nearest the
# default on its side at which its outside value is positive.


@dataclass(frozen=True, kw_only=True)
class _Outside:
    intercept: float
    slope: float
    mirrored: bool

    def __call__(self, *, share: FloatND) -> FloatND:
        point = 1.0 - share if self.mirrored else share
        return self.intercept + self.slope * point


def _half() -> float:
    return 0.5


def _transfer_model(
    *,
    dict_order: _Order,
    tie_order: _Order,
    increasing_favours: MemberName,
    mirrored: bool,
) -> np.ndarray:
    outside = {
        "f": _Outside(intercept=-3.0, slope=4.0, mirrored=mirrored),
        "m": _Outside(intercept=5.0, slope=-4.0, mirrored=mirrored),
    }
    return _solve(
        regimes={
            "couple": Regime(
                functions={
                    "utility": CollectiveUtility(
                        utilities=_ordered_utilities(
                            bodies={"f": _zero, "m": _zero}, order=dict_order
                        ),
                        tie_order=tie_order,
                    )
                },
                composition_action=CompositionAction(
                    rule=MutualConsent(
                        transfer=Transfer(
                            name="share",
                            candidates=LinSpacedGrid(start=0.0, stop=1.0, n_points=5),
                            default=_half,
                            increasing_favours=increasing_favours,
                        )
                    ),
                    destinations={
                        member: Destination(
                            regime=f"single_{member}",
                            projection={},
                            utility_adjustment=outside[member],
                        )
                        for member in dict_order
                    },
                ),
            ),
            "single_f": _single(),
            "single_m": _single(),
        }
    )


@pytest.mark.parametrize("tie_order", _ORDERS)
@pytest.mark.parametrize("dict_order", _ORDERS)
@pytest.mark.parametrize(
    ("increasing_favours", "mirrored", "separates"),
    [("f", False, True), ("m", True, True), ("m", False, False), ("f", True, False)],
)
def test_the_transfer_candidates_favour_the_member_they_name(
    *,
    dict_order: _Order,
    tie_order: _Order,
    increasing_favours: Literal["f", "m"],
    mirrored: bool,
    separates: bool,
) -> None:
    """The stayer `f` searches the shares on its side, which the field names.

    Favouring `f`, the shares above the default are on its side, and at share 1 it
    gains 1 by leaving while `m` keeps 1: the pair separates. Written for the
    mirrored share `1 - s` and favouring `m`, the search is the same. With the
    other direction, `f` finds no share on its side and the pair stays.
    """
    values = _by_name(
        values=_transfer_model(
            dict_order=dict_order,
            tie_order=tie_order,
            increasing_favours=increasing_favours,
            mirrored=mirrored,
        ),
        tie_order=tie_order,
    )

    expected = 1.0 if separates else 0.0
    assert {member: float(value) for member, value in values.items()} == {
        "f": expected,
        "m": expected,
    }


def test_a_weight_state_needs_the_member_it_favours() -> None:
    """`PCOnWeight(state=...)` without `increasing_favours` names the field."""
    with pytest.raises(RegimeInitializationError, match="increasing_favours"):
        PCOnWeight(state="mu")


def test_a_favoured_member_needs_a_weight_state() -> None:
    """Without a state nothing moves, so naming a favoured member is refused."""
    with pytest.raises(RegimeInitializationError, match="increasing_favours"):
        PCOnWeight(increasing_favours="f")


def test_a_transfer_needs_the_member_it_favours() -> None:
    """`increasing_favours` is a required field of `Transfer`."""
    with pytest.raises(TypeError, match="increasing_favours"):
        Transfer(  # ty: ignore[missing-argument]
            name="share",
            candidates=LinSpacedGrid(start=0.0, stop=1.0, n_points=5),
            default=_half,
        )


def test_a_weight_state_favouring_a_non_member_is_refused() -> None:
    """The favoured member must be one of the regime's members."""
    with pytest.raises(
        RegimeInitializationError, match=r"(?s)couple.*increasing_favours.*'x'"
    ):
        _weight_model(
            dict_order=("f", "m"),
            tie_order=("f", "m"),
            increasing_favours="x",
            stay=_STAY,
        )


def test_a_transfer_favouring_a_non_member_is_refused() -> None:
    """The favoured member must be one of the regime's members."""
    with pytest.raises(
        RegimeInitializationError, match=r"(?s)couple.*increasing_favours.*'x'"
    ):
        _transfer_model(
            dict_order=("f", "m"),
            tie_order=("f", "m"),
            increasing_favours="x",
            mirrored=False,
        )
