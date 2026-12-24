"""An action that nothing reads in some period stays in the choice set there.

`alive` lasts three periods and is followed by the stateless `dead`. The actions
`colour` and `effort` enter only the law of `mark`. In the last period of `alive` no
state is handed on, so nothing reads them: every value of such an action is worth the
same. A hard maximum is unchanged by them, and the maximum smoothed by taste shocks
gains `scale * log(n)` for the `n` values of an unread discrete action.
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from lcm import (
    AgeGrid,
    DiscreteGrid,
    LinSpacedGrid,
    Model,
    Phased,
    Regime,
    StochasticTransition,
    categorical,
)
from lcm.solvers import FactoredGridSearch, GridSearch, Solver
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
from tests.conftest import DECIMAL_PRECISION

SCALE = 0.7
LAST_ALIVE_PERIOD = 2
WEALTH = np.linspace(1.0, 10.0, 5)
# The largest node of {0.5, 2.4, 4.3, 6.2, 8.1, 10.0} that each wealth node affords.
BEST_CONSUMPTION = np.array([0.5, 2.4, 4.3, 6.2, 10.0])


@categorical(ordered=False)
class RegimeId:
    alive: ScalarInt
    dead: ScalarInt


@categorical(ordered=False)
class BequestRegimeId:
    working: ScalarInt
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


@categorical(ordered=True)
class Income:
    low: ScalarInt
    high: ScalarInt


def utility(
    *, consumption: ContinuousAction, mark: DiscreteState, income: DiscreteState
) -> FloatND:
    return jnp.log(consumption) + 0.1 * mark + 0.2 * income


def affordable(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
    return consumption <= wealth


def next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return 1.05 * (wealth - consumption) + 1.0


def income_probabilities(*, income: DiscreteState) -> FloatND:
    return jnp.where(income == 0, jnp.array([0.7, 0.3]), jnp.array([0.4, 0.6]))


def mark_from_colour(*, colour: DiscreteAction) -> DiscreteState:
    return jnp.where(colour >= Colour.blue, 1, 0)


def mark_from_effort(*, effort: ContinuousAction) -> DiscreteState:
    return jnp.where(effort >= 0.5, 1, 0)


def mark_from_both(
    *, colour: DiscreteAction, effort: ContinuousAction
) -> DiscreteState:
    return jnp.where((colour >= Colour.blue) & (effort >= 0.5), 1, 0)


def zero_utility() -> FloatND:
    return jnp.asarray(0.0)


COLOUR = DiscreteGrid(category_class=Colour)
EFFORT = LinSpacedGrid(start=0.0, stop=1.0, n_points=3)
UNREAD_ACTIONS = {
    "colour": ({"colour": COLOUR}, mark_from_colour),
    "effort": ({"effort": EFFORT}, mark_from_effort),
    "both": ({"colour": COLOUR, "effort": EFFORT}, mark_from_both),
}

# Taste shocks need a discrete action, so `effort` alone goes without them.
CASES = (
    ("colour", False),
    ("colour", True),
    ("effort", False),
    ("both", False),
    ("both", True),
)
SOLVERS = (GridSearch(), FactoredGridSearch())


def _model(*, unread: str, taste_shocks: bool, solver: Solver) -> Model:
    actions, next_mark = UNREAD_ACTIONS[unread]
    alive = Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=5),
            "mark": DiscreteGrid(category_class=Mark),
            "income": DiscreteGrid(category_class=Income),
        },
        state_transitions={
            "wealth": next_wealth,
            "mark": next_mark,
            "income": StochasticTransition(func=income_probabilities),
        },
        actions={
            "consumption": LinSpacedGrid(start=0.5, stop=10.0, n_points=6),
            **actions,
        },
        functions={"utility": utility},
        constraints={"affordable": affordable},
        taste_shocks=ExtremeValueTasteShocks() if taste_shocks else None,
        solver=solver,
    )
    return Model(
        regimes={"alive": alive, "dead": Regime(functions={"utility": zero_utility})},
        ages=AgeGrid(start=0, inclusive_stop=LAST_ALIVE_PERIOD + 1, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: "alive"},
        edges={"alive": {"alive": (0, 1), "dead": (LAST_ALIVE_PERIOD,)}},
    )


def _params(*, taste_shocks: bool) -> UserParams:
    if taste_shocks:
        return {"discount_factor": 0.95, "alive": {"taste_shocks": {"scale": SCALE}}}
    return {"discount_factor": 0.95}


def _last_alive_value(*, unread: str, taste_shocks: bool) -> np.ndarray:
    """The closed-form value in the last period of `alive`: mark, income, wealth."""
    smoothing = SCALE * math.log(4) if taste_shocks and unread != "effort" else 0.0
    return (
        np.log(BEST_CONSUMPTION)[None, None, :]
        + 0.1 * np.arange(2)[:, None, None]
        + 0.2 * np.arange(2)[None, :, None]
        + smoothing
    )


@pytest.mark.parametrize("contraction", [False, True])
@pytest.mark.parametrize(("unread", "taste_shocks"), CASES)
def test_value_counts_every_value_of_an_unread_action(
    *, unread: str, taste_shocks: bool, contraction: bool
) -> None:
    """The value is the closed form, and `FactoredGridSearch`'s in every period."""
    grid_search, factored = (
        _model(unread=unread, taste_shocks=taste_shocks, solver=solver).solve(
            params=_params(taste_shocks=taste_shocks), log_level="off"
        )
        for solver in (
            GridSearch(lottery_contraction=contraction),
            FactoredGridSearch(),
        )
    )

    np.testing.assert_array_almost_equal(
        np.asarray(grid_search.values[LAST_ALIVE_PERIOD]["alive"])[..., 0],
        _last_alive_value(unread=unread, taste_shocks=taste_shocks),
        decimal=DECIMAL_PRECISION,
    )
    for period in range(LAST_ALIVE_PERIOD + 1):
        np.testing.assert_array_almost_equal(
            grid_search.values[period]["alive"],
            factored.values[period]["alive"],
            decimal=DECIMAL_PRECISION,
        )


@pytest.mark.parametrize("solver", SOLVERS, ids=repr)
def test_lookup_returns_the_first_value_of_each_unread_action(
    solver: Solver,
) -> None:
    """Without taste shocks, equal values are resolved to the first grid value."""
    model = _model(unread="both", taste_shocks=False, solver=solver)
    params = _params(taste_shocks=False)

    got = model.lookup_policy(
        params=params,
        solution=model.solve(params=params, log_level="off"),
        period=LAST_ALIVE_PERIOD,
        regime_name="alive",
        states={
            "wealth": jnp.asarray(WEALTH),
            "mark": jnp.ones(5, dtype=int),
            "income": jnp.zeros(5, dtype=int),
        },
    )

    assert got.actions is not None
    np.testing.assert_array_almost_equal(
        got.actions["consumption"], BEST_CONSUMPTION, decimal=DECIMAL_PRECISION
    )
    for name in ("colour", "effort"):
        np.testing.assert_array_equal(got.actions[name], np.zeros(5))
    np.testing.assert_array_almost_equal(
        got.value[:, 0],
        _last_alive_value(unread="both", taste_shocks=False)[1, 0],
        decimal=DECIMAL_PRECISION,
    )


@pytest.mark.parametrize("solver", SOLVERS, ids=repr)
def test_lookup_gives_the_values_of_an_unread_action_equal_probabilities(
    solver: Solver,
) -> None:
    """Under taste shocks, each value of the unread action is equally likely."""
    model = _model(unread="colour", taste_shocks=True, solver=solver)
    params = _params(taste_shocks=True)

    got = model.lookup_policy(
        params=params,
        solution=model.solve(params=params, log_level="off"),
        period=LAST_ALIVE_PERIOD,
        regime_name="alive",
        states={
            "wealth": jnp.asarray(WEALTH),
            "mark": jnp.zeros(5, dtype=int),
            "income": jnp.zeros(5, dtype=int),
        },
    )

    assert got.choice_probabilities is not None
    np.testing.assert_array_almost_equal(
        got.choice_probabilities, np.full((5, 4), 0.25), decimal=DECIMAL_PRECISION
    )
    np.testing.assert_array_almost_equal(
        got.value[:, 0],
        _last_alive_value(unread="colour", taste_shocks=True)[0, 0],
        decimal=DECIMAL_PRECISION,
    )


@pytest.mark.parametrize("solver", SOLVERS, ids=repr)
@pytest.mark.parametrize("taste_shocks", [False, True])
def test_simulation_records_a_choice_for_an_unread_action(
    *, taste_shocks: bool, solver: Solver
) -> None:
    """It is the first value, or under taste shocks a uniform draw over all values."""
    n_agents = 4_000
    model = _model(unread="colour", taste_shocks=taste_shocks, solver=solver)
    params = _params(taste_shocks=taste_shocks)

    simulated = model.simulate(
        params=params,
        solution=model.solve(params=params, log_level="off"),
        initial_conditions={
            "age": jnp.zeros(n_agents),
            "wealth": jnp.full(n_agents, 5.5),
            "mark": jnp.zeros(n_agents, dtype=jnp.int32),
            "income": jnp.zeros(n_agents, dtype=jnp.int32),
            "regime_id": jnp.full(n_agents, RegimeId.alive, dtype=jnp.int32),
        },
        log_level="off",
        seed=706,
    ).to_dataframe(use_categorical_codes=True)

    colour = simulated.query(f"period == {LAST_ALIVE_PERIOD}")["colour"].astype(int)
    shares = np.bincount(colour, minlength=4) / n_agents
    if taste_shocks:
        # Five standard errors of a share of one quarter.
        np.testing.assert_allclose(
            shares, 0.25, atol=5 * math.sqrt(0.25 * 0.75 / n_agents)
        )
    else:
        np.testing.assert_array_equal(shares, [1.0, 0.0, 0.0, 0.0])


def _solve_bequest(*, wealth: ContinuousState) -> FloatND:
    return jnp.log(wealth)


def _simulate_bequest(*, wealth: ContinuousState, effort: ContinuousAction) -> FloatND:
    return jnp.log(wealth) + effort


def keep_wealth(*, wealth: ContinuousState) -> ContinuousState:
    return wealth


def test_terminal_action_read_only_by_the_simulation_can_be_solved() -> None:
    """The solve ignores an action that only the simulated utility reads."""
    dead = Regime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        actions={"effort": EFFORT},
        functions={"utility": Phased(solve=_solve_bequest, simulate=_simulate_bequest)},
    )
    working = Regime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        state_transitions={"wealth": keep_wealth},
        functions={"utility": _solve_bequest},
    )
    model = Model(
        regimes={"working": working, "dead": dead},
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=BequestRegimeId,
        initial_nodes={0: "working"},
        edges={"working": {"dead": 0}},
    )

    solution = model.solve(params={"discount_factor": 0.95}, log_level="off")

    np.testing.assert_array_almost_equal(
        np.asarray(solution.values[1]["dead"])[..., 0],
        np.log(WEALTH),
        decimal=DECIMAL_PRECISION,
    )
