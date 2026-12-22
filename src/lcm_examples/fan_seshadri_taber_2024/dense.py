"""The dense layout: the claim history as a state of one regime.

- `alive`: ages up to 79. It carries both AIME and the awarded benefit, the
  `claim_status` state and the claim decision. A constraint admits a claim only
  from age 62 and only once.
- `final_year`: the final decision at 80, with the bequest, over the same states
  and actions.

The pension state that the current claim status does not read stays where it is:
the benefit stays zero before a claim, and AIME stops growing after one.
"""

import numpy as np

from lcm import (
    AgeRange,
    DiscreteGrid,
    InitialNodes,
    Model,
    Regime,
    StochasticTransition,
    categorical,
    fixed_transition,
)
from lcm.solvers import FactoredGridSearch, Solver
from lcm.typing import ScalarInt
from lcm_examples import with_solver
from lcm_examples.fan_seshadri_taber_2024 import primitives, split
from lcm_examples.fan_seshadri_taber_2024.primitives import (
    DEFAULT_GRIDS,
    FIRST_AGE,
    LAST_AGE,
    PAPER_CALIBRATION,
    PLACEHOLDER_SCHEDULES,
    Calibration,
    ClaimDecision,
    ClaimStatus,
    Grids,
    Schedules,
)


@categorical(ordered=False)
class RegimeId:
    """Regimes of the dense layout."""

    alive: ScalarInt
    final_year: ScalarInt


def create_dense_model(
    *,
    calibration: Calibration = PAPER_CALIBRATION,
    grids: Grids = DEFAULT_GRIDS,
    schedules: Schedules = PLACEHOLDER_SCHEDULES,
    first_age: int = FIRST_AGE,
    solver: Solver | None = None,
) -> Model:
    """Create the model with the claim history as a state of one regime.

    Args:
        calibration: Parameters, fixed at model build.
        grids: Grids of the continuous states and actions.
        schedules: Age profiles the paper does not tabulate.
        first_age: Age at which agents enter; 18 in the paper.
        solver: If given, the solver of every regime (say `GridSearch()`).

    Returns:
        The model. Its parameters are fixed, so it solves with `params={}`.

    """
    states = {
        **primitives.create_common_states(calibration=calibration, grids=grids),
        "aime_monthly_dollars": primitives.create_aime_grid(grids),
        "annual_ss_benefit": primitives.create_benefit_grid(grids),
        "claim_status": DiscreteGrid(category_class=ClaimStatus),
    }
    actions = {
        **primitives.create_common_actions(grids),
        "claim_decision": DiscreteGrid(category_class=ClaimDecision),
    }
    functions = {
        "type_leisure_intercept": primitives.type_leisure_intercept,
        "human_capital": primitives.human_capital,
        "spouse_income": primitives.spouse_income,
        "consumption_shifter": primitives.consumption_shifter,
        "wage_income": primitives.wage_income,
        "gross_other_income": primitives.gross_other_income,
        "pia_monthly_dollars": primitives.pia_monthly_dollars,
        "initial_annual_ss_benefit": primitives.initial_annual_ss_benefit,
        "eligible_annual_ss_benefit": primitives.eligible_annual_ss_benefit,
        "earnings_test": primitives.earnings_test,
        "pre_tax_ss_benefit": primitives.pre_tax_ss_benefit,
        "taxable_ss_benefit": primitives.taxable_ss_benefit,
        "net_income": primitives.net_income,
        "asset_floor_for_next_period": primitives.asset_floor_for_next_period,
        "government_transfer": primitives.government_transfer,
        "saving": primitives.saving,
        "consumption": primitives.consumption,
        "leisure_utility": primitives.leisure_utility,
        "claiming_utility": primitives.claiming_utility,
        "utility_without_claiming": primitives.utility_without_claiming,
    }
    constraints = {
        "investment_only_while_working": primitives.investment_only_while_working,
        "claiming_is_admissible": primitives.claiming_is_admissible,
    }
    alive = Regime(
        states=states,
        actions=actions,
        functions={
            **functions,
            "type_productivity": primitives.type_productivity,
            "utility": primitives.utility,
        },
        state_transitions={
            "assets": primitives.next_assets,
            "human_capital_base": primitives.next_human_capital_base,
            "human_capital_investment_component": (
                primitives.next_human_capital_investment_component
            ),
            "family_status": StochasticTransition(func=primitives.next_family_status),
            "spouse_income_node": StochasticTransition(
                func=primitives.next_spouse_income_node
            ),
            "heterogeneity_type": fixed_transition("heterogeneity_type"),
            "aime_monthly_dollars": primitives.next_aime_monthly_dollars,
            "annual_ss_benefit": primitives.next_annual_ss_benefit,
            "claim_status": primitives.next_claim_status,
        },
        constraints=constraints,
        solver=FactoredGridSearch(),
    )
    final_year = Regime(
        states=states,
        actions=actions,
        functions={
            **functions,
            "flow_utility": primitives.utility,
            "bequest": primitives.bequest,
            "utility": primitives.terminal_utility,
        },
        constraints={**constraints, "bequest_is_finite": primitives.bequest_is_finite},
        solver=FactoredGridSearch(),
    )
    return Model(
        regimes=with_solver(
            regimes={"alive": alive, "final_year": final_year}, solver=solver
        ),
        ages=primitives.create_age_grid(first_age=first_age),
        initial_nodes=InitialNodes(by_age={first_age: "alive"}),
        edges={
            "alive": {
                "alive": AgeRange(start=first_age, exclusive_stop=LAST_AGE - 1),
                "final_year": LAST_AGE - 1,
            },
        },
        regime_id_class=RegimeId,
        fixed_params=primitives.create_fixed_params(
            calibration=calibration, schedules=schedules
        ),
        description=(
            "Fan, Seshadri and Taber (2024), the claim history as a state of one "
            "regime."
        ),
    )


def create_initial_conditions(
    *,
    calibration: Calibration = PAPER_CALIBRATION,
    n_agents: int,
    seed: int,
    first_age: int = FIRST_AGE,
) -> dict[str, np.ndarray]:
    """Draw the population of `split.create_initial_conditions`, in `alive`.

    The same `seed` gives the same agents: unclaimed, with a zero benefit.
    """
    population = split.create_initial_conditions(
        calibration=calibration, n_agents=n_agents, seed=seed, first_age=first_age
    )
    return {
        **population,
        "regime_id": np.full(n_agents, RegimeId.alive, dtype=np.int32),
        "annual_ss_benefit": np.zeros(n_agents),
        "claim_status": np.full(n_agents, ClaimStatus.not_claimed, dtype=np.int32),
    }
