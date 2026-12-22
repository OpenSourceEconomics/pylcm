"""The dense layout: working and retirement as ages of one regime.

- `alive`: every age before the final year. It carries both the log earnings shock
  and earnings of the last working year; income is earnings before
  `retirement_age` and the pension from then on.
- `last_year`: the final year of life, over the same states and actions.
- `dead`: absorbing, with zero utility.

The income state that the current age does not read stays where it is: the earnings
shock keeps its law in retirement, and earnings of the last working year stay put
until the last working year sets them.
"""

import jax.numpy as jnp
import numpy as np

from lcm import (
    AgeRange,
    ByAge,
    InitialNodes,
    Model,
    Regime,
    Transition,
    categorical,
)
from lcm.solvers import FactoredGridSearch, Solver
from lcm.typing import Age, ContinuousState, FloatND, ScalarInt
from lcm_examples import with_solver
from lcm_examples.hurst_keys_seru_vavra_2016 import primitives, split
from lcm_examples.hurst_keys_seru_vavra_2016.primitives import (
    DEFAULT_GRIDS,
    FINAL_AGE,
    PAPER_DEFAULTS,
    RETIREMENT_AGE,
    START_AGE,
    Calibration,
    Grids,
)


@categorical(ordered=False)
class RegimeId:
    """Regimes of the dense layout."""

    alive: ScalarInt
    last_year: ScalarInt
    dead: ScalarInt


def create_dense_model(
    *,
    calibration: Calibration = PAPER_DEFAULTS,
    grids: Grids = DEFAULT_GRIDS,
    start_age: int = START_AGE,
    retirement_age: int = RETIREMENT_AGE,
    final_age: int = FINAL_AGE,
    solver: Solver | None = None,
) -> Model:
    """Create the model with working and retirement as ages of one regime.

    Args:
        calibration: Parameters, fixed at model build.
        grids: Grid sizes of the continuous states, actions and shocks.
        start_age: Age at which agents enter.
        retirement_age: First age of retirement.
        final_age: Age of the final year of life.
        solver: If given, the solver of every regime (say `GridSearch()`).

    Returns:
        The model. Its parameters are fixed, so it solves with `params={}`.

    """
    primitives.fail_if_ages_are_too_close(
        start_age=start_age, retirement_age=retirement_age, final_age=final_age
    )
    states = {
        **primitives.create_common_states(calibration=calibration, grids=grids),
        "log_income_shock": primitives.create_earnings_shock(
            calibration=calibration, grids=grids
        ),
        "final_earnings": primitives.create_final_earnings_grid(
            calibration=calibration,
            grids=grids,
            start_age=start_age,
            retirement_age=retirement_age,
        ),
    }
    actions = primitives.create_actions(grids)
    functions = {
        **primitives.create_common_functions(),
        "earnings": primitives.earnings,
        "pension": primitives.pension,
        "income": income,
    }
    constraints = {"feasible": primitives.feasible}
    lottery = primitives.create_regional_lottery(calibration=calibration, grids=grids)
    death, survives = primitives.create_mortality_transitions()
    alive = Regime(
        states=states,
        actions=actions,
        functions=functions,
        constraints=constraints,
        state_transitions={
            "housing": primitives.chosen_house,
            "rate_lock": primitives.next_rate,
            "final_earnings": next_final_earnings,
        },
        joint_transitions={
            "alive": {"regional_draw": lottery},
            "last_year": {"regional_draw": lottery},
        },
        solver=FactoredGridSearch(),
    )
    last_year = Regime(
        states=states,
        actions=actions,
        functions=functions,
        constraints=constraints,
        solver=FactoredGridSearch(),
    )
    return Model(
        regimes=with_solver(
            regimes={
                "alive": alive,
                "last_year": last_year,
                "dead": Regime(
                    functions={"utility": primitives.dead_utility},
                    solver=FactoredGridSearch(),
                ),
            },
            solver=solver,
        ),
        ages=primitives.create_age_grid(start_age=start_age, final_age=final_age),
        initial_nodes=InitialNodes(by_age={start_age: "alive"}),
        edges={
            "alive": Transition(
                law=ByAge(
                    cases={
                        AgeRange(start=start_age, exclusive_stop=retirement_age): (
                            "alive"
                        ),
                        AgeRange(start=retirement_age, exclusive_stop=final_age - 1): {
                            "dead": death,
                            "alive": survives,
                        },
                        final_age - 1: {"dead": death, "last_year": survives},
                    }
                )
            ),
        },
        regime_id_class=RegimeId,
        fixed_params=primitives.create_fixed_params(
            calibration=calibration,
            grids=grids,
            start_age=start_age,
            retirement_age=retirement_age,
            final_age=final_age,
        ),
        description=(
            "Hurst, Keys, Seru and Vavra (2016), working and retirement as ages of "
            "one regime."
        ),
    )


def create_initial_conditions(
    *,
    calibration: Calibration = PAPER_DEFAULTS,
    grids: Grids = DEFAULT_GRIDS,
    n_agents: int,
    seed: int,
    start_age: int = START_AGE,
    retirement_age: int = RETIREMENT_AGE,
) -> dict[str, np.ndarray]:
    """Draw the population of `split.create_initial_conditions`, in `alive`.

    The same `seed` gives the same agents. Earnings of the last working year start
    at their smallest node; no age before retirement reads them.
    """
    population = split.create_initial_conditions(
        calibration=calibration,
        grids=grids,
        n_agents=n_agents,
        seed=seed,
        start_age=start_age,
    )
    final_earnings, _ = primitives.create_pension_schedule(
        calibration=calibration,
        grids=grids,
        start_age=start_age,
        retirement_age=retirement_age,
    )
    return {
        **population,
        "regime_id": np.full(n_agents, RegimeId.alive, dtype=np.int32),
        "final_earnings": np.full(n_agents, float(final_earnings[0])),
    }


def income(
    *, age: Age, earnings: FloatND, pension: FloatND, retirement_age: ScalarInt
) -> FloatND:
    """Return earnings before `retirement_age` and the pension from then on."""
    return jnp.where(age < retirement_age, earnings, pension)


def next_final_earnings(
    *,
    age: Age,
    income: FloatND,
    final_earnings: ContinuousState,
    retirement_age: ScalarInt,
) -> ContinuousState:
    """Return earnings of the last working year: this year's income in that year."""
    return jnp.where(age == retirement_age - 1, income, final_earnings)
