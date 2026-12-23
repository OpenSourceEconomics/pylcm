"""GridSearch solves a period that reads no value of a declared discrete action.

A period whose only continuation target carries no states does not evaluate the
law that reads a discrete action, so the period's flow does not mention that
action. The maximization still ranges over the full action product: the hard
maximum is unchanged, and the EV1-smoothed maximum adds `scale * log(n_values)`
for the unread discrete action.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal as aaae

from lcm import AgeGrid, DiscreteGrid, LinSpacedGrid, Model, Regime, categorical
from lcm.solvers import GridSearch
from lcm.taste_shocks import ExtremeValueTasteShocks
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    ScalarInt,
    UserParams,
)

SCALE = 0.7
DISCOUNT_FACTOR = 0.95
WEALTH_GRID = LinSpacedGrid(start=1.0, stop=10.0, n_points=5)
CONSUMPTION_GRID = LinSpacedGrid(start=0.5, stop=10.0, n_points=6)
# Largest feasible consumption at each wealth grid point.
BEST_CONSUMPTION = np.array([0.5, 2.4, 4.3, 6.2, 10.0])


@categorical(ordered=False)
class RegimeId:
    alive: ScalarInt
    dead: ScalarInt


@categorical(ordered=False)
class Colour:
    red: ScalarInt
    green: ScalarInt
    blue: ScalarInt
    grey: ScalarInt


@categorical(ordered=True)
class Mark:
    no: ScalarInt
    yes: ScalarInt


def utility(*, consumption: ContinuousAction, mark: DiscreteState) -> FloatND:
    return jnp.log(consumption) + 0.1 * mark


def affordable(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
    return consumption <= wealth


def next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction, interest_rate: float
) -> ContinuousState:
    return (1 + interest_rate) * (wealth - consumption) + 1.0


def next_mark(*, colour: DiscreteAction) -> DiscreteState:
    return jnp.where(colour >= 2, 1, 0)


def dead_utility() -> FloatND:
    return jnp.asarray(0.0)


def _model(*, taste_shocks: bool) -> Model:
    alive = Regime(
        states={"wealth": WEALTH_GRID, "mark": DiscreteGrid(category_class=Mark)},
        state_transitions={"wealth": next_wealth, "mark": next_mark},
        actions={
            "consumption": CONSUMPTION_GRID,
            "colour": DiscreteGrid(category_class=Colour),
        },
        functions={"utility": utility},
        constraints={"affordable": affordable},
        taste_shocks=ExtremeValueTasteShocks() if taste_shocks else None,
        solver=GridSearch(),
    )
    dead = Regime(functions={"utility": dead_utility})
    return Model(
        regimes={"alive": alive, "dead": dead},
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: "alive"},
        edges={"alive": {"alive": (0, 1), "dead": (2,)}},
    )


def _params(*, taste_shocks: bool) -> UserParams:
    alive = {"next_wealth": {"interest_rate": 0.05}}
    if taste_shocks:
        alive["taste_shocks"] = {"scale": SCALE}
    return {"discount_factor": DISCOUNT_FACTOR, "alive": alive}


def _expected_last_alive_value(*, taste_shocks: bool) -> np.ndarray:
    base = np.log(BEST_CONSUMPTION)
    if taste_shocks:
        base = base + SCALE * np.log(4.0)
    return np.stack([base, base + 0.1])


@pytest.mark.parametrize("taste_shocks", [True, False])
def test_grid_search_solves_period_that_reads_no_value_of_a_discrete_action(
    *, taste_shocks: bool
) -> None:
    """The last `alive` period is solved over all four `colour` values.

    In that period only `dead` is reachable, so no function, constraint or law
    reads `colour`. Solving gives the full action product's maximum: the hard
    maximum without taste shocks, and its EV1-smoothed value with them.
    """
    model = _model(taste_shocks=taste_shocks)

    values = model.solve(params=_params(taste_shocks=taste_shocks), log_level="off")

    got = np.asarray(values.values[2]["alive"])[..., 0]
    aaae(got, _expected_last_alive_value(taste_shocks=taste_shocks), decimal=5)


def test_simulation_runs_when_a_period_reads_no_value_of_a_discrete_action() -> None:
    """Simulation draws `colour` in a period whose flow does not read it."""
    model = _model(taste_shocks=True)
    params = _params(taste_shocks=True)
    solution = model.solve(params=params, log_level="off")

    simulation = model.simulate(
        params=params,
        solution=solution,
        initial_conditions={
            "wealth": jnp.array([2.0, 5.0]),
            "mark": jnp.array([0, 0]),
            "regime_id": jnp.array([0, 0]),
            "age": jnp.array([0, 0]),
        },
        log_level="off",
        seed=1,
    )

    frame = simulation.to_dataframe(use_categorical_codes=True)
    last_alive = frame.query("regime_name == 'alive' and period == 2")
    assert len(last_alive) == 2
    assert set(last_alive["colour"].unique()) <= {0.0, 1.0, 2.0, 3.0}
