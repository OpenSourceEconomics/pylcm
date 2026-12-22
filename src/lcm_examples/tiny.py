"""A tiny two-regime consumption-savings model.

Three-period model with working life and retirement. The agent chooses whether to
work and how much to consume. A simple tax-and-transfer system guarantees a
consumption floor. Savings earn interest.

Based on docs/getting_started/tiny_example.ipynb.
"""

import jax.numpy as jnp

from lcm import (
    AgeGrid,
    DeterministicTransition,
    DiscreteGrid,
    LinSpacedGrid,
    LogSpacedGrid,
    Model,
    Regime,
    Transition,
    categorical,
)
from lcm.solvers import FactoredGridSearch, Solver
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    FloatND,
    ScalarInt,
    UserParamsNode,
)
from lcm_examples import with_solver


@categorical(ordered=True)
class LaborSupply:
    do_not_work: ScalarInt
    work: ScalarInt


@categorical(ordered=False)
class RegimeId:
    working_life: ScalarInt
    retirement: ScalarInt


def utility(
    *,
    consumption: ContinuousAction,
    labor_supply: DiscreteAction,
    disutility_of_work: float,
    risk_aversion: float,
) -> FloatND:
    return consumption ** (1 - risk_aversion) / (
        1 - risk_aversion
    ) - disutility_of_work * (labor_supply == LaborSupply.work)


def utility_retirement(*, wealth: ContinuousState, risk_aversion: float) -> FloatND:
    return wealth ** (1 - risk_aversion) / (1 - risk_aversion)


def earnings(*, labor_supply: DiscreteAction, wage: float) -> FloatND:
    return jnp.where(labor_supply == LaborSupply.work, wage, 0.0)


def taxes_transfers(
    *,
    earnings: FloatND,
    wealth: ContinuousState,
    consumption_floor: float,
    tax_rate: float,
) -> FloatND:
    return jnp.where(
        earnings >= consumption_floor,
        tax_rate * (earnings - consumption_floor),
        jnp.minimum(0.0, wealth + earnings - consumption_floor),
    )


def end_of_period_wealth(
    *,
    wealth: ContinuousState,
    earnings: FloatND,
    taxes_transfers: FloatND,
    consumption: ContinuousAction,
) -> FloatND:
    return wealth + earnings - taxes_transfers - consumption


def next_wealth(
    *, end_of_period_wealth: FloatND, interest_rate: float
) -> ContinuousState:
    return (1 + interest_rate) * end_of_period_wealth


def borrowing_constraint(end_of_period_wealth: FloatND) -> BoolND:
    return end_of_period_wealth >= 0


def next_regime(*, age: int, last_working_age: float) -> ScalarInt:
    return jnp.where(
        age >= last_working_age, RegimeId.retirement, RegimeId.working_life
    )


WEALTH_GRID = LinSpacedGrid(start=0, stop=50, n_points=25, off_grid="extrapolate")
CONSUMPTION_GRID = LogSpacedGrid(start=4, stop=50, n_points=100)


# Law of the `working_life` edges.
WORKING_LIFE_LAW = DeterministicTransition(func=next_regime)

working_life = Regime(
    states={"wealth": WEALTH_GRID},
    state_transitions={"wealth": next_wealth},
    actions={
        "labor_supply": DiscreteGrid(category_class=LaborSupply),
        "consumption": CONSUMPTION_GRID,
    },
    functions={
        "utility": utility,
        "earnings": earnings,
        "taxes_transfers": taxes_transfers,
        "end_of_period_wealth": end_of_period_wealth,
    },
    constraints={"borrowing_constraint": borrowing_constraint},
    solver=FactoredGridSearch(),
)

retirement = Regime(
    states={"wealth": WEALTH_GRID},
    functions={"utility": utility_retirement},
    solver=FactoredGridSearch(),
)


def get_model(
    *,
    n_periods: int = 3,
    step: str = "20Y",
    solver: Solver | None = None,
) -> Model:
    """Create the tiny consumption-savings model.

    Args:
        n_periods: Number of periods (default 3).
        step: Age step string for AgeGrid (default "20Y").
        solver: If given, the solver of every regime (say `GridSearch()`).

    Returns:
        A configured Model instance.

    """
    age_grid = AgeGrid(
        start=25, inclusive_stop=25 + (n_periods - 1) * int(step[:-1]), step=step
    )

    working_targets = {
        "retirement": tuple(age_grid.exact_values[:-1]),
        **(
            {"working_life": tuple(age_grid.exact_values[:-2])}
            if age_grid.exact_values[:-2]
            else {}
        ),
    }
    return Model(
        edges={
            "working_life": Transition(targets=working_targets, law=WORKING_LIFE_LAW)
        },
        regimes=with_solver(
            regimes={"working_life": working_life, "retirement": retirement},
            solver=solver,
        ),
        ages=age_grid,
        regime_id_class=RegimeId,
        initial_nodes={age_grid.exact_values[0]: "working_life"},
        description="A tiny consumption-savings model.",
    )


def get_params(
    *,
    n_periods: int = 3,
    step: str = "20Y",
) -> dict[str, UserParamsNode]:
    """Get default parameters for the tiny model.

    Args:
        n_periods: Number of periods (must match get_model).
        step: Age step string (must match get_model).

    Returns:
        Parameter dict ready for model.solve().

    """
    age_grid = AgeGrid(
        start=25, inclusive_stop=25 + (n_periods - 1) * int(step[:-1]), step=step
    )
    return {
        "discount_factor": 0.95,
        "risk_aversion": 1.5,
        "interest_rate": 0.03,
        "working_life": {
            "utility": {"disutility_of_work": 1.0},
            "earnings": {"wage": 20.0},
            "taxes_transfers": {"consumption_floor": 2.0, "tax_rate": 0.2},
        },
        "edges": {"working_life": {"last_working_age": age_grid.exact_values[-2]}},
    }
