"""NBEGM offers the savings that lead exactly to the last liquid grid point.

The bequest is linear up to the last node and constant above it, so the best choice has
a closed form. The cases are not in `test_nbegm_jump_at_a_grid_point`, whose model they
use: the compiled programs of both together exceed the memory mappings that some hosts
allow for one process.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import tests.solution.test_nbegm_jump_at_a_grid_point as toy
from lcm.typing import ContinuousState, DiscreteState, UserFunction


def _next_liquid_steep(savings: ContinuousState) -> ContinuousState:
    return 8.0 * savings - 0.3


def _next_liquid_of_kind(
    *, savings: ContinuousState, kind: DiscreteState
) -> ContinuousState:
    return (8.0 - 2.0 * kind) * savings - 0.3


def _next_liquid_steeper_above_cut(
    *, savings: ContinuousState, liquid: ContinuousState, return_cut: float
) -> ContinuousState:
    return jnp.where(liquid >= return_cut, 8.0, 6.0) * savings - 0.3


@pytest.mark.parametrize(
    "kinds",
    [
        ("continuous_kink",),
        ("jump",),
        ("jump", "jump"),
        ("jump", "continuous_kink"),
    ],
)
@pytest.mark.parametrize(
    ("next_liquid", "further_axis"),
    [
        (toy._next_liquid, "none"),
        (toy._next_liquid, "state"),
        (toy._next_liquid, "action"),
        (_next_liquid_steep, "none"),
        (_next_liquid_steep, "state"),
        (_next_liquid_steep, "action"),
        (_next_liquid_of_kind, "state"),
        (_next_liquid_steeper_above_cut, "state"),
    ],
)
def test_rich_agents_save_exactly_up_to_the_last_liquid_node(
    *,
    next_liquid: UserFunction,
    further_axis: toy._FurtherAxis,
    kinds: tuple[toy._Kind, ...],
) -> None:
    """The bequest is constant above the last node, so nobody saves more than that.

    The savings grid reaches beyond that node, and with the steep laws the savings
    that lead to it lie between two savings nodes.
    """
    liquid = toy._liquid_nodes(start=1.0)
    cut = 4.03
    sides: tuple[toy._Side, ...] = ("above",) * len(kinds)
    params = toy._params(
        cut=cut,
        size=14.0,
        return_cut=cut if next_liquid is _next_liquid_steeper_above_cut else None,
    )
    values = toy._model(
        budget=toy._budget(kinds=kinds, sides=sides),
        further_axis=further_axis,
        next_liquid=next_liquid,
    ).solve(params=params, log_level="off")
    got = np.asarray(values.values[1]["working"]).reshape(-1, toy._N_LIQUID)
    cash = toy._cash(liquid=liquid, kinds=kinds, sides=sides, cut=cut, size=14.0)
    for kind, value in enumerate(got):
        slope = np.full(toy._N_LIQUID, 1.0 if next_liquid is toy._next_liquid else 8.0)
        if next_liquid is _next_liquid_of_kind:
            slope -= 2.0 * kind
        if next_liquid is _next_liquid_steeper_above_cut:
            slope = np.where(liquid >= cut, 8.0, 6.0)
        intercept = 0.0 if next_liquid is toy._next_liquid else -0.3
        to_last_node = (toy._STOP - intercept) / slope
        unbounded = cash - 1.0 / (toy._DISCOUNT * toy._BEQUEST_SLOPE * slope)
        savings = np.clip(unbounded, 1.0, to_last_node)
        expected = (
            np.log(cash - savings)
            + toy._DISCOUNT * toy._BEQUEST_SLOPE * (slope * savings + intercept)
            - (0.1 * kind if further_axis == "state" else 0.0)
        )
        # Next to a kink the value is interpolated between points of the savings grid.
        np.testing.assert_allclose(value, expected, atol=1e-4)
        np.testing.assert_allclose(
            value[unbounded > to_last_node],
            expected[unbounded > to_last_node],
            atol=1e-10 if got.dtype == np.float64 else 2e-6,
            rtol=0.0,
        )
