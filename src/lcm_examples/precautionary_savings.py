"""Consumption-savings model with income shocks for economic validation tests.

Supports observed current IID income (Normal GH) and persistent AR(1) income
(Rouwenhorst, Tauchen), with configurable interest rate and wealth grid type.

With FGP-calibrated parameters (LogSpacedGrid for wealth, interest rate = 0.04,
rho = 0.95, sigma = 0.1269, beta = 0.96), this replicates the simplified benchmark
of Fella, Gallipoli & Pan (RED 2019). See `tests/test_fgp_model.py`.

"""

import functools
from typing import Literal

import numpy as np
from jax import numpy as jnp

from lcm import (
    AgeGrid,
    DeterministicTransition,
    IrregSpacedGrid,
    LinSpacedGrid,
    LogSpacedGrid,
    Model,
    Regime,
    RouwenhorstAR1Process,
    TauchenAR1Process,
    Transition,
    categorical,
)
from lcm.execution import ExecutionConfig
from lcm.shocks import GaussHermite, Normal, Product, ShockGroup
from lcm.solvers import Solver
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    FloatND,
    ScalarInt,
    UserParamsNode,
)
from lcm_examples import with_lottery_contraction, with_solver

type ShockType = Literal["normal_gh", "rouwenhorst", "tauchen"]
type WealthGridType = Literal["lin", "log", "irreg"]

_SHOCK_GRID_CLASSES = {
    "rouwenhorst": RouwenhorstAR1Process,
    "tauchen": TauchenAR1Process,
}

_SHOCK_GRID_KWARGS: dict[str, dict[str, bool | float]] = {
    "rouwenhorst": {},
    "tauchen": {"gauss_hermite": False, "n_std": 3.0},
}


def next_wealth(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    income: ContinuousState,
    interest_rate: float,
) -> FloatND:
    return (1 + interest_rate) * (wealth - consumption) + jnp.exp(income)


def next_regime(*, age: int, final_age_alive: float) -> ScalarInt:
    return jnp.where(age >= final_age_alive, RegimeId.dead, RegimeId.alive)


def wealth_constraint(
    *,
    consumption: ContinuousAction,
    wealth: ContinuousState,
) -> BoolND:
    return consumption <= wealth


def utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


@categorical(ordered=False)
class RegimeId:
    alive: ScalarInt
    dead: ScalarInt


def create_model(
    *,
    n_periods: int,
    shock_type: ShockType,
    wealth_grid_type: WealthGridType = "lin",
    wealth_start: float = 1.0,
    wealth_stop: float = 20.0,
    wealth_n_points: int = 7,
    consumption_n_points: int = 7,
    income_n_points: int = 5,
    execution_config: ExecutionConfig | None = None,
    lottery_contraction: bool = False,
    solver: Solver | None = None,
) -> Model:
    """Create the precautionary savings model.

    Args:
        n_periods: Number of periods.
        shock_type: Current IID income law or persistent income process.
        wealth_grid_type: "lin", "log", or "irreg" for wealth grid.
        wealth_start: Start of wealth grid.
        wealth_stop: Stop of wealth grid.
        wealth_n_points: Number of wealth grid points.
        consumption_n_points: Number of consumption grid points.
        income_n_points: IID base quadrature nodes or persistent income grid points.
        execution_config: Optional hardware-local execution controls.
        lottery_contraction: Passed to every regime's `GridSearch` solver.
        solver: If given, the solver of every regime instead (say
            `FactoredGridSearch()`).

    Returns:
        A configured Model instance.

    """
    final_age_alive = 20 + (n_periods - 2) * 10

    if wealth_grid_type == "irreg":
        lin_grid = LinSpacedGrid(
            start=wealth_start,
            stop=wealth_stop,
            n_points=wealth_n_points,
        )
        wealth_grid = IrregSpacedGrid(
            points=np.array(tuple(lin_grid.to_jax().tolist())), off_grid="extrapolate"
        )
    else:
        wealth_grid_cls = LogSpacedGrid if wealth_grid_type == "log" else LinSpacedGrid
        wealth_grid = wealth_grid_cls(
            start=wealth_start,
            stop=wealth_stop,
            n_points=wealth_n_points,
            off_grid="extrapolate",
        )

    income_grid = (
        None
        if shock_type == "normal_gh"
        else _SHOCK_GRID_CLASSES[shock_type](
            n_points=income_n_points,
            **_SHOCK_GRID_KWARGS[shock_type],  # ty: ignore[invalid-argument-type]
        )
    )

    alive_law = DeterministicTransition(func=next_regime)
    alive = Regime(
        states={
            "wealth": wealth_grid,
            **({} if income_grid is None else {"income": income_grid}),
        },
        state_transitions={
            "wealth": next_wealth,
        },
        actions={
            "consumption": LinSpacedGrid(
                start=0.1, stop=5, n_points=consumption_n_points
            ),
        },
        constraints={"wealth_constraint": wealth_constraint},
        functions={"utility": utility},
        shocks=("income_risk",) if shock_type == "normal_gh" else (),
    )

    dead = Regime(
        functions={"utility": lambda: 0.0},
    )

    alive_targets = {
        "dead": tuple(range(20, final_age_alive + 1, 10)),
        **(
            {"alive": tuple(range(20, final_age_alive, 10))}
            if tuple(range(20, final_age_alive, 10))
            else {}
        ),
    }
    return Model(
        edges={"alive": Transition(targets=alive_targets, law=alive_law)},
        regimes=with_solver(
            solver=solver,
            regimes=with_lottery_contraction(
                regimes={"alive": alive, "dead": dead},
                lottery_contraction=lottery_contraction,
            ),
        ),
        regime_id_class=RegimeId,
        initial_nodes={20: "alive"},
        ages=AgeGrid(start=20, inclusive_stop=20 + (n_periods - 1) * 10, step="10Y"),
        fixed_params={"final_age_alive": final_age_alive},
        shocks=(
            {
                "income_risk": ShockGroup(
                    shocks={"income": Normal()},
                    nodes=Product(income=GaussHermite(n=income_n_points)),
                )
            }
            if shock_type == "normal_gh"
            else {}
        ),
        execution_config=(
            ExecutionConfig() if execution_config is None else execution_config
        ),
    )


@functools.cache
def get_model(
    *,
    n_periods: int,
    shock_type: ShockType,
    wealth_grid_type: WealthGridType = "lin",
    wealth_start: float = 1.0,
    wealth_stop: float = 20.0,
    wealth_n_points: int = 7,
    consumption_n_points: int = 7,
    income_n_points: int = 5,
) -> Model:
    """Create and cache a precautionary-savings model with default execution."""
    return create_model(
        n_periods=n_periods,
        shock_type=shock_type,
        wealth_grid_type=wealth_grid_type,
        wealth_start=wealth_start,
        wealth_stop=wealth_stop,
        wealth_n_points=wealth_n_points,
        consumption_n_points=consumption_n_points,
        income_n_points=income_n_points,
    )


def get_params(
    *,
    shock_type: ShockType,
    sigma: float,
    mu: float = 0.0,
    rho: float = 0.0,
    interest_rate: float = 0.0,
    discount_factor: float = 0.95,
) -> dict[str, UserParamsNode]:
    """Get parameters for the precautionary savings model.

    Args:
        shock_type: Type of income shock grid.
        sigma: Standard deviation of income shocks.
        mu: Mean of income process.
        rho: Persistence of AR(1) process (ignored for normal_gh).
        interest_rate: Interest rate.
        discount_factor: Discount factor.

    Returns:
        Parameter dict ready for model.solve().

    """
    alive_params: dict[str, UserParamsNode] = {
        "next_wealth": {"interest_rate": interest_rate},
    }
    params: dict[str, UserParamsNode] = {
        "discount_factor": discount_factor,
        "alive": alive_params,
    }
    if shock_type == "normal_gh":
        params["income_risk"] = {"income__mu": mu, "income__sigma": sigma}
    else:
        alive_params["income"] = {"mu": mu, "sigma": sigma, "rho": rho}
    return params
