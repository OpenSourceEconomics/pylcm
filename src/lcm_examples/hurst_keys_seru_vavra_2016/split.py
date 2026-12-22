"""The split layout: one regime per stage of life.

- `working`: ages before retirement; carries the log earnings shock.
- `retired`: retirement before the final year; carries earnings of the last working
  year, which set the pension, and faces mortality.
- `last_year`: the final year of life, after which the agent dies.
- `dead`: absorbing, with zero utility.

Each living regime carries only the income state it reads.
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
    fixed_transition,
)
from lcm.solvers import FactoredGridSearch, Solver
from lcm.typing import ContinuousState, FloatND, ScalarInt
from lcm_examples import with_solver
from lcm_examples.hurst_keys_seru_vavra_2016 import primitives
from lcm_examples.hurst_keys_seru_vavra_2016.primitives import (
    DEFAULT_GRIDS,
    FINAL_AGE,
    PAPER_DEFAULTS,
    RETIREMENT_AGE,
    START_AGE,
    Calibration,
    Grids,
)

OWNER_SHARE = 0.30
OWNER_HOUSE = 1.0
OWNER_LEVERAGE = 0.60
RENTER_SAVINGS = 0.08


@categorical(ordered=False)
class RegimeId:
    """Regimes of the split layout."""

    working: ScalarInt
    retired: ScalarInt
    last_year: ScalarInt
    dead: ScalarInt


def create_split_model(
    *,
    calibration: Calibration = PAPER_DEFAULTS,
    grids: Grids = DEFAULT_GRIDS,
    start_age: int = START_AGE,
    retirement_age: int = RETIREMENT_AGE,
    final_age: int = FINAL_AGE,
    solver: Solver | None = None,
) -> Model:
    """Create the model with one regime per stage of life.

    Args:
        calibration: Parameters, fixed at model build.
        grids: Grid sizes of the continuous states, actions and shocks.
        start_age: Age at which agents enter, working.
        retirement_age: First age of retirement.
        final_age: Age of the final year of life.
        solver: If given, the solver of every regime (say `GridSearch()`).

    Returns:
        The model. Its parameters are fixed, so it solves with `params={}`.

    """
    primitives.fail_if_ages_are_too_close(
        start_age=start_age, retirement_age=retirement_age, final_age=final_age
    )
    states = primitives.create_common_states(calibration=calibration, grids=grids)
    final_earnings = primitives.create_final_earnings_grid(
        calibration=calibration,
        grids=grids,
        start_age=start_age,
        retirement_age=retirement_age,
    )
    actions = primitives.create_actions(grids)
    functions = primitives.create_common_functions()
    constraints = {"feasible": primitives.feasible}
    transitions = {
        "housing": primitives.chosen_house,
        "rate_lock": primitives.next_rate,
    }
    lottery = primitives.create_regional_lottery(calibration=calibration, grids=grids)
    death, survives = primitives.create_mortality_transitions()
    retirement_states = {**states, "final_earnings": final_earnings}
    retirement_functions = {**functions, "income": primitives.pension}

    regimes = {
        "working": Regime(
            states={
                **states,
                "log_income_shock": primitives.create_earnings_shock(
                    calibration=calibration, grids=grids
                ),
            },
            actions=actions,
            functions={**functions, "income": primitives.earnings},
            constraints=constraints,
            state_transitions={
                **transitions,
                "final_earnings": {"retired": final_earnings_at_retirement},
            },
            joint_transitions={
                "working": {"regional_draw": lottery},
                "retired": {"regional_draw": lottery},
            },
            solver=FactoredGridSearch(),
        ),
        "retired": Regime(
            states=retirement_states,
            actions=actions,
            functions=retirement_functions,
            constraints=constraints,
            state_transitions={
                **transitions,
                "final_earnings": fixed_transition("final_earnings"),
            },
            joint_transitions={
                "retired": {"regional_draw": lottery},
                "last_year": {"regional_draw": lottery},
            },
            solver=FactoredGridSearch(),
        ),
        "last_year": Regime(
            states=retirement_states,
            actions=actions,
            functions=retirement_functions,
            constraints=constraints,
            solver=FactoredGridSearch(),
        ),
        "dead": Regime(
            functions={"utility": primitives.dead_utility}, solver=FactoredGridSearch()
        ),
    }
    return Model(
        regimes=with_solver(regimes=regimes, solver=solver),
        ages=primitives.create_age_grid(start_age=start_age, final_age=final_age),
        initial_nodes=InitialNodes(by_age={start_age: "working"}),
        edges={
            "working": {
                "working": AgeRange(start=start_age, exclusive_stop=retirement_age - 1),
                "retired": retirement_age - 1,
            },
            "retired": Transition(
                law=ByAge(
                    cases={
                        AgeRange(start=retirement_age, exclusive_stop=final_age - 1): {
                            "dead": death,
                            "retired": survives,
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
            "Hurst, Keys, Seru and Vavra (2016), one regime per stage of life."
        ),
    )


def create_initial_conditions(
    *,
    calibration: Calibration = PAPER_DEFAULTS,
    grids: Grids = DEFAULT_GRIDS,
    n_agents: int,
    seed: int,
    start_age: int = START_AGE,
) -> dict[str, np.ndarray]:
    """Draw a population entering `working` at `start_age`.

    The population is a placeholder. A share `OWNER_SHARE` owns `OWNER_HOUSE` units
    of housing, with a mortgage of `OWNER_LEVERAGE` times its value at the local
    market rate; the others rent and hold liquid savings of `RENTER_SAVINGS`.
    Regional activity and the earnings shock are drawn from the stationary
    distributions of their nodes.
    """
    rng = np.random.default_rng(seed=seed)
    region = np.asarray(
        primitives.create_region_nodes(calibration=calibration, grids=grids)
    )
    shocks = np.asarray(
        primitives.create_earnings_nodes(calibration=calibration, grids=grids)
    )
    region_weights, shock_weights = primitives.create_stationary_distributions(
        calibration=calibration, grids=grids
    )
    owner = rng.random(n_agents) < OWNER_SHARE
    log_region = region[rng.choice(len(region), size=n_agents, p=region_weights)]
    housing = np.where(owner, OWNER_HOUSE, 0.0)
    leverage = np.where(owner, OWNER_LEVERAGE, 0.0)
    policy = primitives.create_policy(calibration)
    house_price = np.exp(policy.price_elasticity * log_region)
    return {
        "regime_id": np.full(n_agents, RegimeId.working, dtype=np.int32),
        "age": np.full(n_agents, start_age, dtype=np.int32),
        "log_region": log_region,
        "log_income_shock": shocks[
            rng.choice(len(shocks), size=n_agents, p=shock_weights)
        ],
        "housing": housing,
        "equity": np.where(owner, 0.0, RENTER_SAVINGS)
        + (1 - calibration.down_payment - leverage) * house_price * housing,
        "rate_lock": np.asarray(
            primitives.market_rate(
                log_region=jnp.asarray(log_region),
                risk_free_rate=jnp.asarray(calibration.risk_free_rate),
                average_spread=jnp.asarray(calibration.average_spread),
                spread_elasticity=jnp.asarray(policy.spread_elasticity),
            )
        ),
    }


def final_earnings_at_retirement(income: FloatND) -> ContinuousState:
    """Return the earnings of the last working year, which set the pension."""
    return income
