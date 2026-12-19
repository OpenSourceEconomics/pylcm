"""Test analytical solution and simulation with only discrete, deterministic actions."""

from collections.abc import Mapping
from typing import cast

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_almost_equal as aaae
from numpy.typing import NDArray
from pandas.testing import assert_frame_equal

from lcm import (
    AgeGrid,
    DeterministicTransition,
    DiscreteGrid,
    LinSpacedGrid,
    Model,
    Transition,
    categorical,
)
from lcm.regime import Regime as UserRegime
from lcm.typing import (
    BoolND,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    ScalarFloat,
    ScalarInt,
)
from tests.conftest import DECIMAL_PRECISION

type AnalyticalParams = Mapping[str, float | ScalarFloat]


@categorical(ordered=False)
class DiscreteConsumption:
    low: ScalarInt
    high: ScalarInt


@categorical(ordered=False)
class LaborSupply:
    do_not_work: ScalarInt
    work: ScalarInt


@categorical(ordered=False)
class RegimeId:
    alive: ScalarInt
    dead: ScalarInt


def utility(
    *,
    consumption: DiscreteAction,
    labor_supply: DiscreteAction,
    wealth: ContinuousState,  # noqa: ARG001
    health: DiscreteState,
) -> FloatND:
    return jnp.log(1.0 + health * consumption) - 0.5 * labor_supply


def next_wealth(
    *,
    wealth: ContinuousState,
    consumption: DiscreteAction,
    labor_supply: DiscreteAction,
) -> ContinuousState:
    return wealth - consumption + labor_supply


def next_regime(*, age: float, final_age_alive: float) -> ScalarInt:
    return jnp.where(age >= final_age_alive, RegimeId.dead, RegimeId.alive)


def borrowing_constraint(
    *, consumption: DiscreteAction, wealth: ContinuousState
) -> BoolND:
    return consumption <= wealth


alive_deterministic = UserRegime(
    actions={
        "consumption": DiscreteGrid(category_class=DiscreteConsumption),
        "labor_supply": DiscreteGrid(category_class=LaborSupply),
    },
    states={
        "wealth": LinSpacedGrid(
            start=0,
            stop=2,
            n_points=1,
        ),
    },
    state_transitions={
        "wealth": next_wealth,
    },
    functions={"utility": utility},
    constraints={
        "borrowing_constraint": borrowing_constraint,
    },
)


def zero_utility() -> FloatND:
    return jnp.asarray(0.0)


dead = UserRegime(
    functions={"utility": zero_utility},
)


def value_second_period_deterministic(
    wealth: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Value function in the second (last) period. Computed using pen and paper."""
    consumption = np.minimum(1, np.floor(wealth))
    return np.log(1 + consumption)


def policy_second_period_deterministic(
    wealth: NDArray[np.floating],
) -> dict[str, NDArray[np.integer]]:
    """Policy function in the second (last) period. Computed using pen and paper.

    First column corresponds to consumption choice, second to work choice.

    """
    policy = np.column_stack(
        (np.minimum(1, np.floor(wealth)), np.zeros_like(wealth)),
    ).astype(int)
    return matrix_to_dict_of_vectors(
        arr=policy, col_names=["consumption", "labor_supply"]
    )


def value_first_period_deterministic(
    *, wealth: NDArray[np.floating], params: AnalyticalParams
) -> NDArray[np.floating]:
    """Value function in the first period. Computed using pen and paper."""
    index = np.floor(wealth).astype(int)  # map wealth to index 0, 1 and 2
    values = np.array(
        [
            np.maximum(0, params["discount_factor"] * np.log(2) - 0.5),
            np.maximum(0, params["discount_factor"] * np.log(2) - 0.5) + np.log(2),
            (1 + params["discount_factor"]) * np.log(2),
        ],
    )
    return values[index]


def policy_first_period_deterministic(
    *, wealth: NDArray[np.floating], params: AnalyticalParams
) -> dict[str, NDArray[np.integer]]:
    """Policy function in the first period. Computed using pen and paper."""
    index = np.floor(wealth).astype(int)  # map wealth to indices 0, 1 and 2
    policies = np.array(
        [
            [0, np.argmax((0, params["discount_factor"] * np.log(2) - 0.5))],
            [1, np.argmax((0, params["discount_factor"] * np.log(2) - 0.5))],
            [1, 0],
        ],
        dtype=int,
    )
    policy = policies[index]
    return matrix_to_dict_of_vectors(
        arr=policy, col_names=["consumption", "labor_supply"]
    )


def analytical_solve_deterministic(
    *, wealth_grid: NDArray[np.floating], params: AnalyticalParams
) -> list[NDArray[np.floating]]:
    V_arr_0 = value_first_period_deterministic(wealth=wealth_grid, params=params)
    V_arr_1 = value_second_period_deterministic(wealth_grid)
    return [V_arr_0, V_arr_1]


def analytical_simulate_deterministic(
    *, initial_wealth: NDArray[np.floating], params: AnalyticalParams
) -> pd.DataFrame:
    """Compute analytical simulation results in the same format as to_dataframe().

    Returns DataFrame with columns: period, agent_id, regime_name, value, wealth,
    consumption, working. Sorted by (agent_id, period).
    Uses categorical dtypes for discrete variables to match to_dataframe() output.
    """
    n_agents = len(initial_wealth)

    # Period 0
    V_arr_0 = value_first_period_deterministic(wealth=initial_wealth, params=params)
    policy_0 = policy_first_period_deterministic(wealth=initial_wealth, params=params)

    # Period 1: the wealth law `next_wealth`, evaluated on the numpy arrays
    wealth_1 = initial_wealth - policy_0["consumption"] + policy_0["labor_supply"]
    V_arr_1 = value_second_period_deterministic(wealth_1)
    policy_1 = policy_second_period_deterministic(wealth_1)

    # Build DataFrame in the same format as to_dataframe()
    # Sorted by (agent_id, period)
    consumption_codes = np.concatenate(
        [policy_0["consumption"], policy_1["consumption"]]
    ).astype(int)
    work_codes = np.concatenate(
        [policy_0["labor_supply"], policy_1["labor_supply"]]
    ).astype(int)

    df = pd.DataFrame(
        {
            "period": np.concatenate([np.zeros(n_agents), np.ones(n_agents)]).astype(
                int
            ),
            "agent_id": np.tile(np.arange(n_agents), 2),
            "regime_name": pd.Categorical(
                ["alive"] * (2 * n_agents), categories=["alive", "dead"]
            ),
            "value": np.concatenate([V_arr_0, V_arr_1]),
            "wealth": np.concatenate([initial_wealth, wealth_1]),
            "consumption": pd.Categorical.from_codes(
                consumption_codes.tolist(),
                categories=pd.Index(["low", "high"]),
            ),
            "labor_supply": pd.Categorical.from_codes(
                work_codes.tolist(),
                categories=pd.Index(["do_not_work", "work"]),
            ),
        }
    )
    return df.sort_values(["agent_id", "period"]).reset_index(drop=True)


def matrix_to_dict_of_vectors(
    *, arr: NDArray[np.integer], col_names: list[str]
) -> dict[str, NDArray[np.integer]]:
    """Transform a matrix into a dict of vectors."""
    if arr.ndim != 2:
        raise ValueError("arr must be a two-dimensional array (matrix).")
    return dict(zip(col_names, arr.transpose(), strict=True))


THREE_PERIOD_EDGES = {
    "alive": Transition(
        targets={"alive": 0, "dead": (0, 1)},
        law=DeterministicTransition(func=next_regime),
    )
}


def dict_of_vectors_to_matrix(
    d: Mapping[str, NDArray[np.integer]],
) -> NDArray[np.integer]:
    """Stack the two policy columns in the matrix convention of this toy."""
    return np.column_stack((d["consumption"], d["labor_supply"]))


@pytest.mark.parametrize("discount_factor", [0.0, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("n_wealth_points", [100, 1_000])
def test_deterministic_solve(*, discount_factor: float, n_wealth_points: int) -> None:
    n_periods = 3
    ages = AgeGrid(start=0, inclusive_stop=n_periods - 1, step="Y")
    new_states = dict(alive_deterministic.states)
    new_states["wealth"] = cast("LinSpacedGrid", new_states["wealth"]).replace(
        n_points=n_wealth_points
    )
    model = Model(
        regimes={
            "alive": alive_deterministic.replace(states=new_states),
            "dead": dead,
        },
        ages=ages,
        regime_id_class=RegimeId,
        initial_nodes={ages.exact_values[0]: "alive"},
        edges=THREE_PERIOD_EDGES,
    )

    params_alive = {
        "utility": {"health": 1},
    }
    got = model.solve(
        log_level="debug",
        params={
            "discount_factor": discount_factor,
            "alive": params_alive,
            "edges": {"alive": {"final_age_alive": model.n_periods - 2}},
        },
    ).values

    wealth_grid_class = cast("LinSpacedGrid", new_states["wealth"])
    wealth_grid = np.linspace(
        start=wealth_grid_class.start,
        stop=wealth_grid_class.stop,
        num=wealth_grid_class.n_points,
    )
    analytical_params = {"discount_factor": discount_factor}
    expected = analytical_solve_deterministic(
        wealth_grid=wealth_grid, params=analytical_params
    )

    # Do not assert that in the first period, the arrays have the same values on the
    # first and last index: TODO (@timmens): THIS IS A BUG AND NEEDS TO BE INVESTIGATED.
    aaae(
        got[0]["alive"][slice(1, -1), 0],
        expected[0][slice(1, -1)],
        decimal=DECIMAL_PRECISION,
    )
    aaae(got[1]["alive"][..., 0], expected[1], decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("discount_factor", [0.0, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("n_wealth_points", [100, 1_000])
def test_deterministic_simulate(
    *, discount_factor: float, n_wealth_points: int
) -> None:
    n_periods = 3
    ages = AgeGrid(start=0, inclusive_stop=n_periods - 1, step="Y")
    new_states = dict(alive_deterministic.states)
    new_states["wealth"] = cast("LinSpacedGrid", new_states["wealth"]).replace(
        n_points=n_wealth_points
    )
    model = Model(
        regimes={
            "alive": alive_deterministic.replace(states=new_states),
            "dead": dead,
        },
        ages=ages,
        regime_id_class=RegimeId,
        initial_nodes={ages.exact_values[0]: "alive"},
        edges=THREE_PERIOD_EDGES,
    )

    params_alive = {
        "utility": {"health": 1},
    }
    result = model.simulate(
        log_level="debug",
        params={
            "discount_factor": discount_factor,
            "alive": params_alive,
            "edges": {"alive": {"final_age_alive": model.n_periods - 2}},
        },
        initial_conditions={
            "wealth": jnp.array([0.25, 0.75, 1.25, 1.75]),
            "age": jnp.array([0.0, 0.0, 0.0, 0.0]),
            "regime_id": jnp.array([RegimeId.alive] * 4),
        },
    )
    # Filter to alive regime only (dead regime has trivial values)
    got = (
        result.to_dataframe()
        .query('regime_name == "alive"')
        .drop(columns=["age"])  # Analytical function doesn't include age
        .reset_index(drop=True)
    )

    analytical_params = {"discount_factor": discount_factor}
    expected = analytical_simulate_deterministic(
        initial_wealth=np.array([0.25, 0.75, 1.25, 1.75]),
        params=analytical_params,
    )

    assert_frame_equal(
        got, expected, check_like=True, check_dtype=False, check_categorical=False
    )
