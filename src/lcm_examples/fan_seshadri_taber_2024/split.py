"""The split layout: one regime per stage of the claim history.

- `before62`: ages before 62, no claim possible; carries AIME.
- `unclaimed`: ages 62 to 79, not yet claimed; carries AIME and chooses whether
  to claim.
- `claimed`: ages 63 to 79 after a claim; carries the awarded benefit.
- `terminal_unclaimed`, `terminal_claimed`: the final decision at 80, with the
  bequest.

Each regime carries only the pension state it reads, and only `unclaimed` and
`terminal_unclaimed` carry the claim decision.
"""

import jax.numpy as jnp
import numpy as np

from lcm import (
    AgeRange,
    DiscreteGrid,
    InitialNodes,
    Model,
    Regime,
    StochasticTransition,
    Transition,
    categorical,
    fixed_transition,
    time_varying_params,
)
from lcm.solvers import FactoredGridSearch, Solver
from lcm.typing import (
    Age,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    ScalarInt,
    UserFunction,
)
from lcm_examples import with_solver
from lcm_examples.fan_seshadri_taber_2024 import primitives
from lcm_examples.fan_seshadri_taber_2024.primitives import (
    CLAIM_AGE,
    DEFAULT_GRIDS,
    FIRST_AGE,
    LAST_AGE,
    PAPER_CALIBRATION,
    PLACEHOLDER_SCHEDULES,
    Calibration,
    ClaimDecision,
    FamilyStatus,
    Grids,
    Schedules,
)


@categorical(ordered=False)
class RegimeId:
    """Regimes of the split layout."""

    before62: ScalarInt
    unclaimed: ScalarInt
    claimed: ScalarInt
    terminal_unclaimed: ScalarInt
    terminal_claimed: ScalarInt


def create_split_model(
    *,
    calibration: Calibration = PAPER_CALIBRATION,
    grids: Grids = DEFAULT_GRIDS,
    schedules: Schedules = PLACEHOLDER_SCHEDULES,
    first_age: int = FIRST_AGE,
    solver: Solver | None = None,
) -> Model:
    """Create the model with one regime per stage of the claim history.

    Args:
        calibration: Parameters, fixed at model build.
        grids: Grids of the continuous states and actions.
        schedules: Age profiles the paper does not tabulate.
        first_age: Age at which agents enter; 18 in the paper. Must be below 61.
        solver: If given, the solver of every regime (say `GridSearch()`).

    Returns:
        The model. Its parameters are fixed, so it solves with `params={}`.

    Raises:
        ValueError: If `first_age` leaves `before62` without an age.

    """
    if first_age >= CLAIM_AGE - 1:
        msg = (
            f"first_age must be below {CLAIM_AGE - 1}, so that `before62` has an "
            f"age; got {first_age}."
        )
        raise ValueError(msg)
    states = primitives.create_common_states(calibration=calibration, grids=grids)
    aime = {"aime_monthly_dollars": primitives.create_aime_grid(grids)}
    benefit = {"annual_ss_benefit": primitives.create_benefit_grid(grids)}
    actions = primitives.create_common_actions(grids)
    claim = {"claim_decision": DiscreteGrid(category_class=ClaimDecision)}
    functions = {
        "type_leisure_intercept": primitives.type_leisure_intercept,
        "human_capital": primitives.human_capital,
        "spouse_income": primitives.spouse_income,
        "consumption_shifter": primitives.consumption_shifter,
        "wage_income": primitives.wage_income,
        "gross_other_income": primitives.gross_other_income,
        "asset_floor_for_next_period": primitives.asset_floor_for_next_period,
        "government_transfer": primitives.government_transfer,
        "saving": primitives.saving,
        "consumption": primitives.consumption,
        "leisure_utility": primitives.leisure_utility,
    }
    pension = {
        "earnings_test": primitives.earnings_test,
        "pre_tax_ss_benefit": primitives.pre_tax_ss_benefit,
        "taxable_ss_benefit": primitives.taxable_ss_benefit,
        "net_income": primitives.net_income,
    }
    claiming = {
        "pia_monthly_dollars": primitives.pia_monthly_dollars,
        "initial_annual_ss_benefit": primitives.initial_annual_ss_benefit,
        "eligible_annual_ss_benefit": eligible_benefit_when_unclaimed,
        "claiming_utility": primitives.claiming_utility,
        "utility_without_claiming": primitives.utility_without_claiming,
    }
    transitions = {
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
    }
    constraints: dict[str, UserFunction] = {
        "investment_only_while_working": primitives.investment_only_while_working,
    }
    terminal_functions = {
        "bequest": primitives.bequest,
        "utility": primitives.terminal_utility,
    }
    terminal_constraints = {
        **constraints,
        "bequest_is_finite": primitives.bequest_is_finite,
    }
    nonterminal_functions = {
        **functions,
        "type_productivity": primitives.type_productivity,
    }

    regimes = {
        "before62": Regime(
            states={**states, **aime},
            actions=actions,
            functions={
                **nonterminal_functions,
                "net_income": net_income_before_claim_age,
                "utility": primitives.utility_without_claiming,
            },
            state_transitions={
                **transitions,
                "aime_monthly_dollars": next_aime_while_unclaimed,
            },
            constraints=constraints,
            solver=FactoredGridSearch(),
        ),
        "unclaimed": Regime(
            states={**states, **aime},
            actions={**actions, **claim},
            functions={
                **nonterminal_functions,
                **pension,
                **claiming,
                "utility": primitives.utility,
            },
            state_transitions={
                **transitions,
                "aime_monthly_dollars": next_aime_while_unclaimed,
                "annual_ss_benefit": primitives.next_annual_ss_benefit,
            },
            constraints=constraints,
            solver=FactoredGridSearch(),
        ),
        "claimed": Regime(
            states={**states, **benefit},
            actions=actions,
            functions={
                **nonterminal_functions,
                **pension,
                "eligible_annual_ss_benefit": eligible_benefit_when_claimed,
                "utility": primitives.utility_without_claiming,
            },
            state_transitions={
                **transitions,
                "annual_ss_benefit": primitives.next_annual_ss_benefit,
            },
            constraints=constraints,
            solver=FactoredGridSearch(),
        ),
        "terminal_unclaimed": Regime(
            states={**states, **aime},
            actions={**actions, **claim},
            functions={
                **functions,
                **pension,
                **claiming,
                **terminal_functions,
                "flow_utility": primitives.utility,
            },
            constraints=terminal_constraints,
            solver=FactoredGridSearch(),
        ),
        "terminal_claimed": Regime(
            states={**states, **benefit},
            actions=actions,
            functions={
                **functions,
                **pension,
                **terminal_functions,
                "eligible_annual_ss_benefit": eligible_benefit_when_claimed,
                "flow_utility": primitives.utility_without_claiming,
            },
            constraints=terminal_constraints,
            solver=FactoredGridSearch(),
        ),
    }
    return Model(
        regimes=with_solver(regimes=regimes, solver=solver),
        ages=primitives.create_age_grid(first_age=first_age),
        initial_nodes=InitialNodes(by_age={first_age: "before62"}),
        edges={
            "before62": {
                "before62": AgeRange(start=first_age, exclusive_stop=CLAIM_AGE - 1),
                "unclaimed": CLAIM_AGE - 1,
            },
            "unclaimed": Transition(
                targets={
                    "unclaimed": AgeRange(start=CLAIM_AGE, exclusive_stop=LAST_AGE - 1),
                    "claimed": AgeRange(start=CLAIM_AGE, exclusive_stop=LAST_AGE - 1),
                    "terminal_unclaimed": LAST_AGE - 1,
                    "terminal_claimed": LAST_AGE - 1,
                },
                law=next_regime_from_unclaimed,
            ),
            "claimed": {
                "claimed": AgeRange(start=CLAIM_AGE + 1, exclusive_stop=LAST_AGE - 1),
                "terminal_claimed": LAST_AGE - 1,
            },
        },
        regime_id_class=RegimeId,
        fixed_params=primitives.create_fixed_params(
            calibration=calibration, schedules=schedules
        ),
        description=(
            "Fan, Seshadri and Taber (2024), one regime per stage of the claim history."
        ),
    )


def create_initial_conditions(
    *,
    calibration: Calibration = PAPER_CALIBRATION,
    n_agents: int,
    seed: int,
    first_age: int = FIRST_AGE,
) -> dict[str, np.ndarray]:
    """Draw a population entering `before62` at `first_age`.

    Agents start single, with no assets and no AIME. Types are drawn with their
    quadrature probabilities and initial human capital is log-normal around the
    type's mean, equation (23). The leisure shock and the spousal income node are
    drawn from their laws; the human-capital innovation sits at its mean of one.
    """
    rng = np.random.default_rng(seed=seed)
    leisure_taste, productivity, type_probabilities = primitives.create_type_support(
        calibration
    )
    types = rng.choice(len(type_probabilities), size=n_agents, p=type_probabilities)
    initial_human_capital = np.exp(
        calibration.initial_human_capital_intercept
        + calibration.initial_human_capital_leisure_loading * leisure_taste[types]
        + calibration.initial_human_capital_productivity_loading * productivity[types]
        + rng.normal(0.0, calibration.initial_human_capital_sd, size=n_agents)
    )
    spouse_nodes, spouse_weights = primitives.create_spouse_income_quadrature(
        calibration
    )
    return {
        "regime_id": np.full(n_agents, RegimeId.before62, dtype=np.int32),
        "age": np.full(n_agents, first_age, dtype=np.int32),
        "assets": np.zeros(n_agents),
        "human_capital_base": initial_human_capital,
        "human_capital_investment_component": np.zeros(n_agents),
        "human_capital_innovation": np.ones(n_agents),
        "leisure_shock": rng.normal(0.0, calibration.leisure_shock_sd, size=n_agents),
        "family_status": np.full(n_agents, FamilyStatus.single, dtype=np.int32),
        "spouse_income_node": spouse_nodes[
            rng.choice(len(spouse_nodes), size=n_agents, p=spouse_weights)
        ],
        "aime_monthly_dollars": np.zeros(n_agents),
        "heterogeneity_type": types.astype(np.int32),
    }


def net_income_before_claim_age(
    *, gross_other_income: FloatND, currency_unit_dollars: FloatND
) -> FloatND:
    """Return income after taxes before any benefit can be claimed (C1)."""
    return primitives.after_tax_income(
        taxable_income=gross_other_income, currency_unit_dollars=currency_unit_dollars
    )


def eligible_benefit_when_unclaimed(
    *, claim_decision: DiscreteAction, initial_annual_ss_benefit: FloatND
) -> FloatND:
    """Return the benefit awarded by claiming this year, zero otherwise."""
    return claim_decision * initial_annual_ss_benefit


def eligible_benefit_when_claimed(annual_ss_benefit: ContinuousState) -> FloatND:
    """Return the benefit awarded at the earlier claim."""
    return annual_ss_benefit


@time_varying_params("aime_share_min")
def next_aime_while_unclaimed(
    *,
    aime_monthly_dollars: ContinuousState,
    wage_income: FloatND,
    aime_share_min: FloatND,
    currency_unit_dollars: FloatND,
) -> ContinuousState:
    """Return next year's AIME, equation (C5).

    A claimed regime carries no AIME, so this law is read only by the targets
    that keep it.
    """
    included = jnp.minimum(wage_income * currency_unit_dollars, 87_900.0)
    return aime_monthly_dollars + jnp.maximum(
        0.0, included / (35.0 * 12.0) - aime_share_min * aime_monthly_dollars
    )


def next_regime_from_unclaimed(
    *, age: Age, claim_decision: DiscreteAction
) -> DiscreteState:
    """Route a claim to the claimed regimes, and age 79 to the final decision."""
    applies = claim_decision == ClaimDecision.apply
    return jnp.where(
        age == LAST_AGE - 1,
        jnp.where(applies, RegimeId.terminal_claimed, RegimeId.terminal_unclaimed),
        jnp.where(applies, RegimeId.claimed, RegimeId.unclaimed),
    )
