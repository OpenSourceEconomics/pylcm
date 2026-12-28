"""Primitives shared by both layouts of the Hurst, Keys, Seru and Vavra (2016) model.

Holds the calibration, the grids, the budget, preferences and laws of motion, and the
companion calculations (the regional rate policy and the pension schedule) that both
`split.create_split_model` and `dense.create_dense_model` read.
"""

from dataclasses import dataclass
from math import log1p, sqrt

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import ndtr

from lcm import (
    AgeGrid,
    DiscreteGrid,
    IrregSpacedGrid,
    JointTransition,
    LinSpacedGrid,
    StochasticTransition,
    TauchenAR1Process,
    TimeVarying,
    categorical,
    time_varying_params,
)
from lcm.typing import (
    ActionName,
    Age,
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    Float1D,
    FloatND,
    FunctionName,
    ScalarFloat,
    ScalarInt,
    StateName,
    UserFunction,
    UserParams,
)

START_AGE = 25
RETIREMENT_AGE = 60
FINAL_AGE = 85


@categorical(ordered=False)
class HousingAction:
    """The housing choice of the year."""

    adjust: ScalarInt
    keep: ScalarInt
    refinance: ScalarInt
    rent: ScalarInt


@dataclass(frozen=True)
class Calibration:
    """Parameters of the model, fixed at model build.

    The defaults are illustrative. The earnings profile, the mortality schedule and
    the starting population are placeholders for schedules the example does not take
    from the paper.
    """

    risk_free_rate: float = 0.03
    """Return on liquid savings."""
    average_spread: float = 0.01
    """Mortgage spread over the risk-free rate in an average region."""
    rate_increase: float = 0.0025
    """Rise of the mortgage rate at a two-standard-deviation regional downturn."""
    reference_rate_increase: float = 0.0025
    """Rate increase at which the feedback terms are calibrated (25 bp)."""
    earnings_elasticity: float = 1.0
    """Elasticity of earnings with respect to regional activity."""
    house_price_elasticity: float = 0.48
    """Elasticity of house prices with respect to regional activity."""
    earnings_feedback: float = -0.002
    """Log change of earnings caused by the rate increase at the downturn."""
    house_price_feedback: float = -0.004
    """Log change of house prices caused by the rate increase at the downturn."""
    rent_rate: float = 0.074
    """Rent per unit of housing services, relative to the house price."""
    depreciation: float = 0.03
    """Annual depreciation of an owned house, paid by its owner."""
    adjustment_cost: float = 0.05
    """Cost of selling a house, as a share of its depreciated value."""
    refinance_cost: float = 0.0
    """Cost of refinancing, as a share of the depreciated house value."""
    down_payment: float = 0.20
    """Share of the house value that cannot be borrowed."""
    discount_factor: float = 0.916
    """Annual discount factor."""
    nondurable_share: float = 0.88
    """Weight of nondurable consumption in the Cobb-Douglas bundle."""
    risk_aversion: float = 2.0
    """Relative risk aversion over the consumption bundle."""
    region_persistence: float = 0.947
    """Persistence of log regional activity."""
    region_innovation: float = 0.018
    """Standard deviation of the innovation to log regional activity."""
    earnings_persistence: float = 0.91
    """Persistence of the log idiosyncratic earnings shock."""
    earnings_innovation: float = 0.21
    """Standard deviation of the innovation to the log earnings shock."""
    retirement_lump_sum: float = 4.13
    """Payment in the first year of retirement, as a multiple of final earnings."""
    pension_bend_points: tuple[float, ...] = (0.3, 2.0, 4.1)
    """Upper ends of the pension brackets, in units of mean working earnings."""
    pension_replacement_rates: tuple[float, ...] = (0.9, 0.32, 0.15)
    """Replacement rate within each pension bracket."""
    earnings_profile_drop: float = 0.25
    """Placeholder: log earnings at entry lie this far below the peak."""
    earnings_peak_age: float = 45.0
    """Placeholder: age at which log earnings peak."""
    retirement_mortality: float = 0.01
    """Placeholder: annual mortality in the first year of retirement."""
    mortality_growth: float = 1.10
    """Placeholder: annual growth factor of mortality during retirement."""


@dataclass(frozen=True)
class Grids:
    """Grid sizes of the continuous states, actions and shocks."""

    region_points: int = 5
    """Nodes of log regional activity, spanning two stationary standard deviations."""
    earnings_points: int = 13
    """Nodes of the log earnings shock, spanning two stationary standard deviations."""
    equity_choice_points: int = 48
    """Nodes of chosen voluntary equity, between zero and `max_equity`."""
    housing_choice_points: int = 35
    """Nodes of the chosen house size, between `min_house` and `max_house`."""
    max_equity: float = 8.0
    """Largest chosen voluntary equity."""
    min_house: float = 0.10
    """Smallest house that can be bought or rented."""
    max_house: float = 4.0
    """Largest house that can be bought or rented."""


PAPER_DEFAULTS = Calibration()
DEFAULT_GRIDS = Grids()


@dataclass(frozen=True)
class Policy:
    """Regional elasticities implied by a rate policy."""

    spread_elasticity: float
    """Elasticity of the mortgage spread with respect to regional weakness."""
    earnings_elasticity: float
    """Total regional elasticity of earnings, including the rate feedback."""
    price_elasticity: float
    """Total regional elasticity of house prices, including the rate feedback."""


def fail_if_ages_are_too_close(
    *, start_age: int, retirement_age: int, final_age: int
) -> None:
    """Raise if a stage of life would have too few ages for the layouts."""
    if not (start_age < retirement_age - 1 and retirement_age < final_age - 1):
        msg = (
            "The model needs at least two working ages and three ages from retirement "
            f"on; got start_age={start_age}, retirement_age={retirement_age} and "
            f"final_age={final_age}."
        )
        raise ValueError(msg)


def create_policy(calibration: Calibration) -> Policy:
    """Return the regional elasticities implied by `calibration.rate_increase`.

    The spread elasticity makes the mortgage rate rise by `rate_increase` at a
    downturn of two stationary standard deviations of log regional activity. The
    feedback terms are calibrated at `reference_rate_increase` and scale with the
    spread elasticity, as in the paper (pp. 3012, 3016), so constant rates carry no
    feedback.
    """
    downturn = -2 * _stationary_sd(
        persistence=calibration.region_persistence,
        innovation=calibration.region_innovation,
    )
    spread_change = log1p(calibration.rate_increase / calibration.average_spread)
    feedback_scale = spread_change / log1p(
        calibration.reference_rate_increase / calibration.average_spread
    )
    return Policy(
        spread_elasticity=-spread_change / downturn,
        earnings_elasticity=calibration.earnings_elasticity
        + feedback_scale * log1p(calibration.earnings_feedback) / downturn,
        price_elasticity=calibration.house_price_elasticity
        + feedback_scale * log1p(calibration.house_price_feedback) / downturn,
    )


def create_region_nodes(*, calibration: Calibration, grids: Grids) -> Float1D:
    """Return the nodes of log regional activity."""
    bound = 2 * _stationary_sd(
        persistence=calibration.region_persistence,
        innovation=calibration.region_innovation,
    )
    return jnp.linspace(-bound, bound, grids.region_points)


def create_earnings_nodes(*, calibration: Calibration, grids: Grids) -> Float1D:
    """Return the nodes of the log earnings shock."""
    bound = 2 * _stationary_sd(
        persistence=calibration.earnings_persistence,
        innovation=calibration.earnings_innovation,
    )
    return jnp.linspace(-bound, bound, grids.earnings_points)


def create_rate_nodes(*, calibration: Calibration, grids: Grids) -> Float1D:
    """Return the nodes of the locked mortgage rate: the market rate of each region.

    With constant rates every region has the same market rate, and the grid gets a
    second node one representable step above it.
    """
    policy = create_policy(calibration)
    rates = market_rate(
        log_region=create_region_nodes(calibration=calibration, grids=grids),
        risk_free_rate=jnp.asarray(calibration.risk_free_rate),
        average_spread=jnp.asarray(calibration.average_spread),
        spread_elasticity=jnp.asarray(policy.spread_elasticity),
    )
    if policy.spread_elasticity > 0:
        return rates[::-1]
    return jnp.asarray([rates[0], jnp.nextafter(rates[0], jnp.inf)])


def create_common_states(
    *, calibration: Calibration, grids: Grids
) -> dict[StateName, IrregSpacedGrid]:
    """Return the states every living regime carries.

    Realized voluntary equity reaches below zero and above `max_equity` after a
    regional price change; its grid covers the largest such change.
    """
    region = create_region_nodes(calibration=calibration, grids=grids)
    prices = jnp.exp(create_policy(calibration).price_elasticity * region)
    revaluation = (1 - calibration.down_payment) * grids.max_house * jnp.ptp(prices)
    equity_choice = _create_equity_choice_nodes(grids)
    return {
        "equity": IrregSpacedGrid(
            points=jnp.concatenate(
                (
                    -revaluation[None],
                    equity_choice,
                    (equity_choice[-1] + revaluation)[None],
                )
            ),
            off_grid="clip_lookup",
        ),
        "housing": IrregSpacedGrid(
            points=jnp.concatenate((jnp.zeros(1), _create_house_nodes(grids))),
            off_grid="clip_lookup",
        ),
        "log_region": IrregSpacedGrid(points=region, off_grid="clip_lookup"),
        "rate_lock": IrregSpacedGrid(
            points=create_rate_nodes(calibration=calibration, grids=grids),
            off_grid="clip_lookup",
        ),
    }


def create_earnings_shock(
    *, calibration: Calibration, grids: Grids
) -> TauchenAR1Process:
    """Return the log earnings shock, a Tauchen process on fixed nodes."""
    return TauchenAR1Process.on_nodes(
        nodes=create_earnings_nodes(calibration=calibration, grids=grids),
        rho=calibration.earnings_persistence,
        sigma=calibration.earnings_innovation,
        simulated_draws="nodes",
    )


def create_final_earnings_grid(
    *, calibration: Calibration, grids: Grids, start_age: int, retirement_age: int
) -> IrregSpacedGrid:
    """Return the grid of earnings in the last working year."""
    final_earnings, _ = create_pension_schedule(
        calibration=calibration,
        grids=grids,
        start_age=start_age,
        retirement_age=retirement_age,
    )
    return IrregSpacedGrid(points=final_earnings, off_grid="clip_lookup")


def create_actions(grids: Grids) -> dict[ActionName, IrregSpacedGrid | DiscreteGrid]:
    """Return the actions of every living regime."""
    return {
        "equity_choice": IrregSpacedGrid(points=_create_equity_choice_nodes(grids)),
        "housing_choice": IrregSpacedGrid(points=_create_house_nodes(grids)),
        "housing_action": DiscreteGrid(category_class=HousingAction),
    }


def create_common_functions() -> dict[FunctionName, UserFunction]:
    """Return the functions every living regime reads, apart from income."""
    return {
        "utility": utility,
        "price": price,
        "market_rate": market_rate,
        "collateral": collateral,
        "assets": assets,
        "chosen_assets": chosen_assets,
        "owns": owns,
        "retains_house": retains_house,
        "chosen_house": chosen_house,
        "housing_services": housing_services,
        "applied_rate": applied_rate,
        "housing_cash_flow": housing_cash_flow,
        "consumption": consumption,
    }


def create_regional_lottery(
    *, calibration: Calibration, grids: Grids
) -> JointTransition:
    """Return the regional draw that moves both regional activity and equity."""
    region = create_region_nodes(calibration=calibration, grids=grids)
    return JointTransition(
        support_size=len(region),
        support=region,
        probabilities=regional_probabilities,
        outputs={"equity": next_equity, "log_region": next_region},
        output_order=("equity", "log_region"),
    )


def create_mortality_transitions() -> tuple[StochasticTransition, StochasticTransition]:
    """Return the laws of death and of survival."""
    return (
        StochasticTransition(func=mortality),
        StochasticTransition(func=survival),
    )


def create_age_grid(*, start_age: int, final_age: int) -> AgeGrid:
    """Return annual ages from `start_age` to `final_age`."""
    return AgeGrid(start=start_age, inclusive_stop=final_age, step="Y")


def create_fixed_params(
    *,
    calibration: Calibration,
    grids: Grids,
    start_age: int,
    retirement_age: int,
    final_age: int,
) -> UserParams:
    """Return the parameters every regime reads, fixed at model build."""
    policy = create_policy(calibration)
    ages = np.arange(start_age, final_age + 1)
    log_earnings_profile = (
        -calibration.earnings_profile_drop
        * (
            (ages - calibration.earnings_peak_age)
            / (START_AGE - calibration.earnings_peak_age)
        )
        ** 2
    )
    annual_mortality = np.where(
        ages >= retirement_age,
        calibration.retirement_mortality
        * calibration.mortality_growth ** (ages - retirement_age),
        0.0,
    )
    annual_mortality[-1] = 1.0
    pension_earnings, pension_benefits = create_pension_schedule(
        calibration=calibration,
        grids=grids,
        start_age=start_age,
        retirement_age=retirement_age,
    )
    age_labels = tuple(int(age) for age in ages)
    return {
        "risk_free_rate": calibration.risk_free_rate,
        "average_spread": calibration.average_spread,
        "rent_rate": calibration.rent_rate,
        "depreciation": calibration.depreciation,
        "adjustment_cost": calibration.adjustment_cost,
        "refinance_cost": calibration.refinance_cost,
        "down_payment": calibration.down_payment,
        "discount_factor": calibration.discount_factor,
        "nondurable_share": calibration.nondurable_share,
        "risk_aversion": calibration.risk_aversion,
        "region_persistence": calibration.region_persistence,
        "region_innovation": calibration.region_innovation,
        "retirement_lump_sum": calibration.retirement_lump_sum,
        "log_earnings_profile": TimeVarying(
            values=jnp.asarray(log_earnings_profile), ages=age_labels
        ),
        "annual_mortality": TimeVarying(
            values=jnp.asarray(annual_mortality), ages=age_labels
        ),
        "pension_earnings": pension_earnings,
        "pension_benefits": pension_benefits,
        "retirement_age": retirement_age,
        "spread_elasticity": policy.spread_elasticity,
        "earnings_elasticity": policy.earnings_elasticity,
        "price_elasticity": policy.price_elasticity,
        "region_nodes": create_region_nodes(calibration=calibration, grids=grids),
        "minimum_housing": grids.min_house,
    }


def create_pension_schedule(
    *,
    calibration: Calibration,
    grids: Grids,
    start_age: int = START_AGE,
    retirement_age: int = RETIREMENT_AGE,
) -> tuple[Float1D, Float1D]:
    """Return pension benefits at nodes of earnings in the last working year.

    Average working-life earnings are projected linearly on final earnings, using the
    moments of the discretized earnings and regional processes from the stationary
    start. The benefit applies the bracketed replacement rates to the projection.

    Returns:
        Tuple of the final-earnings nodes and the benefit at each node.

    """
    policy = create_policy(calibration)
    region = np.asarray(create_region_nodes(calibration=calibration, grids=grids))
    shocks = np.asarray(create_earnings_nodes(calibration=calibration, grids=grids))
    region_transition = _tauchen_matrix(
        nodes=region,
        persistence=calibration.region_persistence,
        innovation=calibration.region_innovation,
    )
    earnings_transition = _tauchen_matrix(
        nodes=shocks,
        persistence=calibration.earnings_persistence,
        innovation=calibration.earnings_innovation,
    )
    transition = np.kron(earnings_transition, region_transition)
    distribution = np.kron(
        _stationary_distribution(earnings_transition),
        _stationary_distribution(region_transition),
    )
    working_ages = np.arange(start_age, retirement_age)
    working_profile = (
        -calibration.earnings_profile_drop
        * (
            (working_ages - calibration.earnings_peak_age)
            / (START_AGE - calibration.earnings_peak_age)
        )
        ** 2
    )
    levels = np.exp((shocks[:, None] + policy.earnings_elasticity * region).ravel())
    earnings_by_age = np.exp(working_profile[:, None]) * levels
    final = earnings_by_age[-1]
    conditional_final = [final]
    for _ in working_profile[1:]:
        conditional_final.append(transition @ conditional_final[-1])

    mean_earnings = 0.0
    cross_moment = 0.0
    final_distribution = distribution
    for income, expected_final in zip(
        earnings_by_age, reversed(conditional_final), strict=True
    ):
        mean_earnings += distribution @ income / len(earnings_by_age)
        cross_moment += distribution @ (income * expected_final) / len(earnings_by_age)
        final_distribution = distribution
        distribution = distribution @ transition

    final_mean = final_distribution @ final
    final_variance = final_distribution @ (final - final_mean) ** 2
    slope = (cross_moment - final_mean * mean_earnings) / final_variance
    final_nodes = np.geomspace(final.min(), final.max(), grids.earnings_points)
    predicted = mean_earnings + slope * (final_nodes - final_mean)
    bend_points = np.asarray(calibration.pension_bend_points)
    lower_ends = np.concatenate(([0.0], bend_points[:-1]))
    portions = np.clip(
        predicted[:, None] / mean_earnings - lower_ends,
        0.0,
        bend_points - lower_ends,
    )
    benefits = mean_earnings * (
        portions @ np.asarray(calibration.pension_replacement_rates)
    )
    return jnp.asarray(final_nodes), jnp.asarray(benefits)


def create_stationary_distributions(
    *, calibration: Calibration, grids: Grids
) -> tuple[Float1D, Float1D]:
    """Return the stationary distributions of the region and earnings nodes."""
    region = np.asarray(create_region_nodes(calibration=calibration, grids=grids))
    shocks = np.asarray(create_earnings_nodes(calibration=calibration, grids=grids))
    region_matrix = _tauchen_matrix(
        nodes=region,
        persistence=calibration.region_persistence,
        innovation=calibration.region_innovation,
    )
    shock_matrix = _tauchen_matrix(
        nodes=shocks,
        persistence=calibration.earnings_persistence,
        innovation=calibration.earnings_innovation,
    )
    return (
        jnp.asarray(_stationary_distribution(region_matrix)),
        jnp.asarray(_stationary_distribution(shock_matrix)),
    )


def regional_probabilities(
    *,
    log_region: ContinuousState,
    region_nodes: Float1D,
    region_persistence: ScalarFloat,
    region_innovation: ScalarFloat,
) -> FloatND:
    """Return the Tauchen probabilities of next year's regional nodes."""
    midpoints = (region_nodes[:-1] + region_nodes[1:]) / 2
    cdf = ndtr((midpoints - region_persistence * log_region) / region_innovation)
    return jnp.diff(jnp.concatenate((jnp.zeros(1), cdf, jnp.ones(1))))


def market_rate(
    *,
    log_region: ContinuousState,
    risk_free_rate: ScalarFloat,
    average_spread: ScalarFloat,
    spread_elasticity: ScalarFloat,
) -> FloatND:
    """Return the mortgage rate offered in the region this year."""
    return risk_free_rate + average_spread * jnp.exp(-spread_elasticity * log_region)


def price(*, log_region: ContinuousState, price_elasticity: ScalarFloat) -> FloatND:
    """Return the house price in the region."""
    return jnp.exp(price_elasticity * log_region)


@time_varying_params("log_earnings_profile")
def earnings(
    *,
    log_income_shock: ContinuousState,
    log_region: ContinuousState,
    log_earnings_profile: ScalarFloat,
    earnings_elasticity: ScalarFloat,
) -> FloatND:
    """Return earnings while working."""
    return jnp.exp(
        log_earnings_profile + log_income_shock + earnings_elasticity * log_region
    )


def pension(
    *,
    age: Age,
    final_earnings: ContinuousState,
    pension_earnings: Float1D,
    pension_benefits: Float1D,
    retirement_age: ScalarInt,
    retirement_lump_sum: ScalarFloat,
) -> FloatND:
    """Return the pension, with the lump sum in the first year of retirement."""
    benefit = jnp.interp(final_earnings, pension_earnings, pension_benefits)
    return benefit + jnp.where(
        age == retirement_age, retirement_lump_sum * final_earnings, 0.0
    )


def owns(housing: ContinuousState) -> BoolND:
    """Return whether the agent enters the year owning a house."""
    return housing > 0


def retains_house(housing_action: DiscreteAction) -> BoolND:
    """Return whether the agent keeps its house, with or without refinancing."""
    return (housing_action == HousingAction.keep) | (
        housing_action == HousingAction.refinance
    )


def chosen_house(
    *,
    housing_action: DiscreteAction,
    housing: ContinuousState,
    housing_choice: ContinuousAction,
    retains_house: BoolND,
) -> FloatND:
    """Return the house owned after this year's choice; zero for a renter."""
    return jnp.where(
        housing_action == HousingAction.rent,
        0.0,
        jnp.where(retains_house, housing, housing_choice),
    )


def housing_services(
    *,
    housing_action: DiscreteAction,
    chosen_house: FloatND,
    housing_choice: ContinuousAction,
) -> FloatND:
    """Return the housing consumed: the rented size or the owned house."""
    return jnp.where(housing_action == HousingAction.rent, housing_choice, chosen_house)


def applied_rate(
    *,
    housing_action: DiscreteAction,
    rate_lock: ContinuousState,
    market_rate: FloatND,
) -> FloatND:
    """Return the mortgage rate paid this year.

    Keeping the house keeps the locked rate; every other choice takes the market
    rate.
    """
    return jnp.where(housing_action == HousingAction.keep, rate_lock, market_rate)


def next_rate(
    *,
    housing_action: DiscreteAction,
    applied_rate: FloatND,
    market_rate: FloatND,
) -> ContinuousState:
    """Return next year's locked rate; a renter carries the market rate."""
    return jnp.where(housing_action == HousingAction.rent, market_rate, applied_rate)


def collateral(*, price: FloatND, down_payment: ScalarFloat) -> FloatND:
    """Return the largest mortgage per unit of housing."""
    return (1 - down_payment) * price


def assets(
    *, equity: ContinuousState, housing: ContinuousState, collateral: FloatND
) -> FloatND:
    """Return net financial assets: voluntary equity net of the largest mortgage."""
    return equity - collateral * housing


def chosen_assets(
    *, equity_choice: ContinuousAction, chosen_house: FloatND, collateral: FloatND
) -> FloatND:
    """Return the net financial assets chosen for next year."""
    return equity_choice - collateral * chosen_house


def next_equity(
    *,
    regional_draw: FloatND,
    equity_choice: ContinuousAction,
    chosen_house: FloatND,
    price: FloatND,
    price_elasticity: ScalarFloat,
    down_payment: ScalarFloat,
) -> ContinuousState:
    """Return next year's voluntary equity after the regional price change."""
    next_price = jnp.exp(price_elasticity * regional_draw)
    return equity_choice + (1 - down_payment) * chosen_house * (next_price - price)


def next_region(regional_draw: FloatND) -> ContinuousState:
    """Return next year's regional activity, the drawn node."""
    return regional_draw


def housing_cash_flow(
    *,
    housing_action: DiscreteAction,
    housing: ContinuousState,
    housing_services: FloatND,
    retains_house: BoolND,
    price: FloatND,
    rent_rate: ScalarFloat,
    depreciation: ScalarFloat,
    adjustment_cost: ScalarFloat,
    refinance_cost: ScalarFloat,
) -> FloatND:
    """Return the cash from housing: sale net of purchase or rent, or upkeep."""
    old_value = price * housing
    sale = (1 - adjustment_cost) * (1 - depreciation) * old_value
    housing_expenditure = (
        jnp.where(housing_action == HousingAction.rent, rent_rate, 1.0)
        * price
        * housing_services
    )
    refinance_fee = jnp.where(
        housing_action == HousingAction.refinance,
        refinance_cost * (1 - depreciation) * old_value,
        0.0,
    )
    return jnp.where(
        retains_house,
        -depreciation * old_value - refinance_fee,
        sale - housing_expenditure,
    )


def consumption(
    *,
    assets: FloatND,
    chosen_assets: FloatND,
    applied_rate: FloatND,
    risk_free_rate: ScalarFloat,
    income: FloatND,
    housing_cash_flow: FloatND,
) -> FloatND:
    """Return nondurable consumption; debt pays the mortgage rate."""
    interest = jnp.where(assets >= 0, risk_free_rate, applied_rate)
    return (1 + interest) * assets + income + housing_cash_flow - chosen_assets


def feasible(
    *,
    consumption: FloatND,
    housing_services: FloatND,
    retains_house: BoolND,
    owns: BoolND,
    housing_action: DiscreteAction,
    housing: ContinuousState,
    housing_choice: ContinuousAction,
    minimum_housing: ScalarFloat,
) -> BoolND:
    """Return whether a choice is feasible.

    Keeping or refinancing requires a house and reads no chosen size, so those
    choices pin the size to its smallest node; adjusting requires a new size.
    """
    return (
        (consumption > 0)
        & (housing_services > 0)
        & (~retains_house | (owns & (housing_choice <= minimum_housing)))
        & ((housing_action != HousingAction.adjust) | (housing_choice != housing))
    )


def utility(
    *,
    consumption: FloatND,
    housing_services: FloatND,
    nondurable_share: ScalarFloat,
    risk_aversion: ScalarFloat,
) -> FloatND:
    """Return CRRA utility of the Cobb-Douglas bundle of consumption and housing."""
    log_c = jnp.log(jnp.where(consumption > 0, consumption, 1.0))
    log_h = jnp.log(jnp.where(housing_services > 0, housing_services, 1.0))
    log_bundle = nondurable_share * log_c + (1 - nondurable_share) * log_h
    return jnp.exp((1 - risk_aversion) * log_bundle) / (1 - risk_aversion)


@time_varying_params("annual_mortality")
def mortality(annual_mortality: ScalarFloat) -> FloatND:
    """Return the probability of dying this year."""
    return annual_mortality


@time_varying_params("annual_mortality")
def survival(annual_mortality: ScalarFloat) -> FloatND:
    """Return the probability of surviving this year."""
    return 1 - annual_mortality


def dead_utility() -> FloatND:
    """Return zero utility after death."""
    return jnp.asarray(0.0)


def _create_equity_choice_nodes(grids: Grids) -> Float1D:
    return grids.max_equity * jnp.linspace(0.0, 1.0, grids.equity_choice_points) ** 2


def _create_house_nodes(grids: Grids) -> Float1D:
    return LinSpacedGrid(
        start=grids.min_house,
        stop=grids.max_house,
        n_points=grids.housing_choice_points,
    ).to_jax()


def _stationary_sd(*, persistence: float, innovation: float) -> float:
    return innovation / sqrt(1 - persistence**2)


def _tauchen_matrix(
    *, nodes: np.ndarray, persistence: float, innovation: float
) -> np.ndarray:
    midpoints = (nodes[:-1] + nodes[1:]) / 2
    bounds = np.concatenate(([-np.inf], midpoints, [np.inf]))
    return np.diff(
        np.asarray(ndtr((bounds - persistence * nodes[:, None]) / innovation)), axis=1
    )


def _stationary_distribution(transition: np.ndarray) -> np.ndarray:
    equations = transition.T - np.eye(len(transition))
    equations[-1] = 1
    totals = np.zeros(len(transition))
    totals[-1] = 1
    return np.linalg.solve(equations, totals)
