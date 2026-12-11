"""Example specification of a stochastic consumption-saving model.

This specification is motivated by the example model presented in the paper: "The
endogenous grid method for discrete-continuous dynamic action models with (or without)
taste shocks" by Fedor Iskhakov, Thomas H. Jørgensen, John Rust and Bertel Schjerning
(2017, https://doi.org/10.3982/QE643).

Extends the deterministic mortality model with Health and PartnerStatus states.
"""

import functools

import jax.numpy as jnp

from lcm import (
    AgeGrid,
    DiscreteGrid,
    ExecutionConfig,
    LinSpacedGrid,
    Model,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    Period,
    ScalarInt,
    UserParamsNode,
)
from lcm_examples.mortality import (
    RETIREMENT_LAW,
    WORKING_LIFE_LAW,
    LaborSupply,
    RegimeId,
    dead,
    is_working,
)
from lcm_examples.mortality import retirement as _base_retirement
from lcm_examples.mortality import working_life as _base_working_life


@categorical(ordered=True)
class Health:
    bad: ScalarInt
    good: ScalarInt


@categorical(ordered=False)
class PartnerStatus:
    single: ScalarInt
    partnered: ScalarInt


def utility_working(
    *,
    consumption: ContinuousAction,
    is_working: BoolND,
    health: DiscreteState,
    disutility_of_work: float,
    partner: DiscreteState,  # noqa: ARG001
) -> FloatND:
    work_disutility = jnp.where(is_working, disutility_of_work, 0.0)
    return jnp.log(consumption) - (1 - health / 2) * work_disutility


def utility_retirement(
    *,
    consumption: ContinuousAction,
    health: DiscreteState,  # noqa: ARG001
    partner: DiscreteState,  # noqa: ARG001
) -> FloatND:
    return jnp.log(consumption)


def labor_income(*, is_working: BoolND, wage: FloatND) -> FloatND:
    return jnp.where(is_working, wage, 0.0)


def next_wealth(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    labor_income: FloatND,
    partner: DiscreteState,
    interest_rate: float,
) -> ContinuousState:
    return (1 + interest_rate) * (wealth - consumption) + labor_income + partner


def next_health(*, health: DiscreteState, partner: DiscreteState) -> FloatND:
    """Stochastic transition with JIT-calculated markov transition probabilities."""
    return jnp.where(
        health == Health.bad,
        jnp.where(
            partner == PartnerStatus.single,
            jnp.array([0.9, 0.1]),
            jnp.array([0.5, 0.5]),
        ),
        jnp.where(
            partner == PartnerStatus.partnered,
            jnp.array([0.5, 0.5]),
            jnp.array([0.1, 0.9]),
        ),
    )


def next_partner(
    *,
    period: Period,
    labor_supply: DiscreteAction,
    partner: DiscreteState,
    probs_array: FloatND,
) -> FloatND:
    """Stochastic transition using pre-calculated markov transition probabilities."""
    return probs_array[period, labor_supply, partner]


def retired_labor_supply() -> DiscreteAction:
    """A retiree supplies no labor, so `next_partner` reads the `retire` branch."""
    return LaborSupply.retire


# Smaller grids than the base mortality model to keep solve time manageable with the
# additional stochastic states (health, partner).
WEALTH_GRID = LinSpacedGrid(start=1, stop=100, n_points=100, off_grid="extrapolate")
CONSUMPTION_GRID = LinSpacedGrid(start=1, stop=100, n_points=200)

working_life = _base_working_life.replace(
    states={
        "wealth": WEALTH_GRID,
        "partner": DiscreteGrid(category_class=PartnerStatus),
        "health": DiscreteGrid(category_class=Health),
    },
    state_transitions={
        "wealth": next_wealth,
        "partner": StochasticTransition(func=next_partner),
        "health": StochasticTransition(func=next_health),
    },
    actions={
        "labor_supply": DiscreteGrid(category_class=LaborSupply),
        "consumption": CONSUMPTION_GRID,
    },
    functions={
        "utility": utility_working,
        "labor_income": labor_income,
        "is_working": is_working,
    },
)

retirement = _base_retirement.replace(
    states={
        "wealth": WEALTH_GRID,
        "partner": DiscreteGrid(category_class=PartnerStatus),
        "health": DiscreteGrid(category_class=Health),
    },
    state_transitions={
        "wealth": next_wealth,
        "partner": StochasticTransition(func=next_partner),
        "health": StochasticTransition(func=next_health),
    },
    actions={"consumption": CONSUMPTION_GRID},
    functions={"utility": utility_retirement, "labor_supply": retired_labor_supply},
)


@functools.cache
def get_model(n_periods: int) -> Model:
    return build_model(n_periods=n_periods)


def build_model(
    *, n_periods: int, execution_config: ExecutionConfig | None = None
) -> Model:
    """Build the model under `execution_config`; `get_model` caches the default."""
    ages = AgeGrid(start=40, inclusive_stop=40 + (n_periods - 1) * 10, step="10Y")
    working_targets = {
        "dead": tuple(ages.exact_values[:-1]),
        **(
            {
                "working_life": tuple(ages.exact_values[:-2]),
                "retirement": tuple(ages.exact_values[:-2]),
            }
            if ages.exact_values[:-2]
            else {}
        ),
    }
    retirement_targets = {
        "dead": tuple(ages.exact_values[:-1]),
        **(
            {"retirement": tuple(ages.exact_values[:-2])}
            if ages.exact_values[:-2]
            else {}
        ),
    }
    return Model(
        edges={
            "working_life": Transition(targets=working_targets, law=WORKING_LIFE_LAW),
            "retirement": Transition(targets=retirement_targets, law=RETIREMENT_LAW),
        },
        regimes={
            "working_life": working_life,
            "retirement": retirement,
            "dead": dead,
        },
        ages=ages,
        regime_id_class=RegimeId,
        initial_nodes=((ages.exact_values[0], "working_life"),),
        execution_config=execution_config or ExecutionConfig(),
    )


def get_params(
    *,
    n_periods: int,
    discount_factor: float = 0.95,
    disutility_of_work: float = 0.5,
    interest_rate: float = 0.05,
    wage: float = 10.0,
    probs_array: FloatND | None = None,
) -> dict[str, UserParamsNode]:
    default_probs_array = jnp.array(
        [
            # Transition from period 0 to period 1
            [
                # Current labor decision 0
                [
                    # Current partner state 0
                    [0, 1.0],
                    # Current partner state 1
                    [1.0, 0],
                ],
                # Current labor decision 1
                [
                    # Current partner state 0
                    [0, 1.0],
                    # Current partner state 1
                    [0.0, 1.0],
                ],
            ],
            # Transition from period 1 to period 2
            [
                # Current labor decision 0
                [
                    # Current partner state 0
                    [0, 1.0],
                    # Current partner state 1
                    [1.0, 0],
                ],
                # Current labor decision 1
                [
                    # Current partner state 0
                    [0, 1.0],
                    # Current partner state 1
                    [0.0, 1.0],
                ],
            ],
        ],
    )
    if probs_array is None:
        probs_array = default_probs_array

    return {
        "discount_factor": discount_factor,
        "survival_probs": jnp.concatenate(
            [
                jnp.full(n_periods - 2, 0.97),
                jnp.array([0.0]),
            ]
        ),
        "working_life": {
            "utility": {"disutility_of_work": disutility_of_work},
            "next_wealth": {"interest_rate": interest_rate},
            "next_partner": {"probs_array": probs_array},
            "labor_income": {"wage": wage},
        },
        "retirement": {
            "next_wealth": {"interest_rate": interest_rate, "labor_income": 0.0},
            "next_partner": {"probs_array": probs_array},
        },
    }
