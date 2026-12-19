"""Economic primitives shared by the split and the dense layout.

Both layouts declare the same states, actions, grids, parameters and economic
functions. They differ only in how the claim history is represented: as separate
regimes, or as a `claim_status` state of one regime. The functions below that read
`claim_status` or `claim_decision` serve the dense layout; the split layout
specializes them per regime.

Monetary stocks and annual flows use the paper's unit of 2,000 dollars of 2004.
`aime_monthly_dollars` is the exception: the bend points and the AIME recursion of
the paper's appendix C are stated in dollars per month.
"""

from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from lcm import (
    AgeGrid,
    DiscreteGrid,
    LinSpacedGrid,
    LogNormalIIDProcess,
    NormalIIDProcess,
    TimeVarying,
    categorical,
    time_varying_params,
)
from lcm.typing import (
    Age,
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    ScalarInt,
    UserParams,
)

# Age at which agents enter the model.
FIRST_AGE = 18
# Age of the final decision; the bequest is valued at the end of it.
LAST_AGE = 80
# First age at which Social Security can be claimed.
CLAIM_AGE = 62


@dataclass(frozen=True, kw_only=True)
class Calibration:
    """Parameters of the baseline model, at the paper's estimates by default."""

    interest_rate: float = 0.03
    """Annual interest rate."""
    discount_factor: float = 0.97
    """Annual discount factor."""
    consumption_floor: float = 2.19
    """Consumption guaranteed by the government transfer, equation (12)."""
    bequest_shift: float = 222.0
    """Shift of the bequest utility, equation (5)."""
    human_capital_depreciation: float = 0.087
    """Annual depreciation of human capital, equation (6)."""
    investment_elasticity: float = 0.102
    """Elasticity of new human capital with respect to time invested."""
    human_capital_elasticity: float = 0.050
    """Elasticity of new human capital with respect to the stock."""
    human_capital_innovation_sd: float = 0.004
    """Standard deviation of the mean-one human-capital innovation, equation (7)."""
    consumption_risk_aversion: float = 4.036
    """Curvature of consumption and bequest utility."""
    consumption_age_linear: float = 0.320e-1
    """Linear age term of the consumption shifter, equation (2)."""
    consumption_age_quadratic: float = 0.165e-2
    """Quadratic age term of the consumption shifter."""
    consumption_age_cubic: float = -0.043e-3
    """Cubic age term of the consumption shifter."""
    consumption_married: float = 0.898
    """Marriage term of the consumption shifter."""
    leisure_shock_sd: float = 0.133
    """Standard deviation of the leisure taste shock, equation (3)."""
    leisure_spouse_not_working: float = 0.201
    """Leisure taste of a married agent whose spouse does not work."""
    leisure_spouse_working: float = -0.404
    """Leisure taste of a married agent whose spouse works."""
    bequest_weight: float = 59_171_174.0
    """Weight of the bequest utility, equation (5)."""
    leisure_type_mean: float = -5.628
    """Mean of the permanent leisure taste `a_0`."""
    leisure_type_sd: float = 0.697
    """Standard deviation of the permanent leisure taste."""
    productivity_type_mean: float = 1.882
    """Mean of the permanent human-capital productivity `pi`."""
    productivity_type_sd: float = 0.750
    """Standard deviation of the permanent productivity."""
    type_correlation: float = -0.604
    """Correlation of leisure taste and productivity across types."""
    initial_human_capital_intercept: float = 1.467
    """Intercept of log initial human capital, equation (23)."""
    initial_human_capital_leisure_loading: float = 0.024
    """Loading of log initial human capital on the leisure taste."""
    initial_human_capital_productivity_loading: float = 0.577
    """Loading of log initial human capital on productivity."""
    initial_human_capital_sd: float = 0.007
    """Standard deviation of log initial human capital."""
    claiming_age_62_utility: float = 0.285e-3
    """Utility of claiming at age 62, equation (4)."""
    claiming_age_65_utility: float = 0.034e-3
    """Utility of claiming at age 65, equation (4)."""
    claiming_post_65_trend: float = 0.158e-3
    """Annual change of the claiming utility from 65 to 70."""
    currency_unit_dollars: float = 2_000.0
    """Dollars per model unit of money."""
    bequest_domain_epsilon: float = 1e-6
    """Distance of the borrowing limit from the pole of the bequest utility."""
    leisure_quadrature_nodes: int = 7
    """Gauss-Hermite nodes for the leisure shock."""
    human_capital_quadrature_nodes: int = 3
    """Gauss-Hermite nodes for the human-capital innovation."""
    type_quadrature_nodes: int = 3
    """Gauss-Hermite nodes per type dimension; types are their square."""
    spouse_quadrature_nodes: int = 3
    """Gauss-Hermite nodes for log spousal income."""


@dataclass(frozen=True, kw_only=True)
class Grids:
    """Grids of the continuous states and actions.

    The defaults are coarse; they keep a solve cheap and are no statement about the
    accuracy of the solution.
    """

    asset_min: float = -221.999999
    """Lowest asset node, in model units."""
    asset_max: float = 500.0
    """Highest asset node, in model units."""
    asset_points: int = 3
    """Number of asset nodes."""
    human_capital_base_max: float = 200.0
    """Highest node of the depreciated human-capital stock."""
    human_capital_base_points: int = 3
    """Number of nodes of the depreciated human-capital stock."""
    human_capital_investment_max: float = 5.0
    """Highest node of the human-capital investment component."""
    human_capital_investment_points: int = 3
    """Number of nodes of the human-capital investment component."""
    aime_monthly_max_dollars: float = 15_000.0
    """Highest AIME node, in monthly dollars."""
    aime_points: int = 3
    """Number of AIME nodes."""
    annual_benefit_max: float = 50.0
    """Highest node of the annual Social Security benefit, in model units."""
    annual_benefit_points: int = 3
    """Number of benefit nodes; the lowest is zero."""
    investment_points: int = 3
    """Number of nodes of the time share invested in human capital."""
    saving_share_points: int = 3
    """Number of nodes of the share of the feasible saving interval."""


@dataclass(frozen=True, kw_only=True)
class Schedules:
    """Age profiles that the paper does not tabulate, one row per age 18 to 80.

    The defaults are illustrative placeholders, not estimates.
    """

    family_transition_probs: np.ndarray = field(
        default_factory=lambda: np.broadcast_to(
            np.array([[0.90, 0.05, 0.05], [0.05, 0.90, 0.05], [0.05, 0.05, 0.90]]),
            (LAST_AGE - FIRST_AGE + 1, 3, 3),
        )
    )
    """Next year's family status (rows: current status; columns: next status)."""
    spouse_log_income_mean: np.ndarray = field(
        default_factory=lambda: np.linspace(-0.5, 1.0, LAST_AGE - FIRST_AGE + 1)
    )
    """Mean of the spouse's log annual income."""
    spouse_log_income_sd: np.ndarray = field(
        default_factory=lambda: np.linspace(0.1, 0.3, LAST_AGE - FIRST_AGE + 1)
    )
    """Standard deviation of the spouse's log annual income."""
    aime_share_min: np.ndarray = field(
        default_factory=lambda: np.linspace(0.001, 0.003, LAST_AGE - FIRST_AGE + 1)
    )
    """Share of AIME that a year's earnings must exceed to raise it, equation (C5)."""


PAPER_CALIBRATION = Calibration()
DEFAULT_GRIDS = Grids()
PLACEHOLDER_SCHEDULES = Schedules()


@categorical(ordered=True)
class FamilyStatus:
    """Family status, equation (14)."""

    single: ScalarInt
    spouse_not_working: ScalarInt
    spouse_working: ScalarInt


@categorical(ordered=True)
class Leisure:
    """Labor supply in the paper's convention: one means not working."""

    work: ScalarInt
    do_not_work: ScalarInt


@categorical(ordered=True)
class ClaimDecision:
    """The one-time application for Social Security benefits."""

    do_not_apply: ScalarInt
    apply: ScalarInt


@categorical(ordered=True)
class ClaimStatus:
    """Whether benefits were claimed before the current year."""

    not_claimed: ScalarInt
    claimed: ScalarInt


def create_age_grid(*, first_age: int) -> AgeGrid:
    """Create the annual age grid from `first_age` to the final decision at 80."""
    return AgeGrid(start=first_age, inclusive_stop=LAST_AGE, step="Y")


def create_type_support(
    calibration: Calibration,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return leisure tastes, productivities and probabilities of the types.

    The types are a tensor-product Gauss-Hermite rule over the joint normal
    distribution of `(a_0, pi)`, in row-major order.
    """
    nodes, weights = np.polynomial.hermite.hermgauss(calibration.type_quadrature_nodes)
    standard = np.sqrt(2.0) * nodes
    z_leisure, z_independent = np.meshgrid(standard, standard, indexing="ij")
    rho = calibration.type_correlation
    z_productivity = rho * z_leisure + np.sqrt(1.0 - rho**2) * z_independent
    leisure_taste = (
        calibration.leisure_type_mean + calibration.leisure_type_sd * z_leisure
    )
    productivity = (
        calibration.productivity_type_mean
        + calibration.productivity_type_sd * z_productivity
    )
    probabilities = np.outer(weights, weights) / np.pi
    return leisure_taste.ravel(), productivity.ravel(), probabilities.ravel()


def create_spouse_income_quadrature(
    calibration: Calibration,
) -> tuple[np.ndarray, np.ndarray]:
    """Return standard normal Gauss-Hermite nodes and weights for spousal income."""
    nodes, weights = np.polynomial.hermite.hermgauss(
        calibration.spouse_quadrature_nodes
    )
    return np.sqrt(2.0) * nodes, weights / np.sqrt(np.pi)


def create_common_states(
    *, calibration: Calibration, grids: Grids
) -> dict[str, LinSpacedGrid | LogNormalIIDProcess | NormalIIDProcess | DiscreteGrid]:
    """Create the states every regime of both layouts carries."""
    log_variance = np.log1p(calibration.human_capital_innovation_sd**2)
    n_types = calibration.type_quadrature_nodes**2
    heterogeneity_type = categorical(ordered=False)(
        type(
            "HeterogeneityType",
            (),
            {
                "__module__": __name__,
                "__annotations__": {f"type_{i}": ScalarInt for i in range(n_types)},
            },
        )
    )
    return {
        "assets": LinSpacedGrid(
            start=grids.asset_min, stop=grids.asset_max, n_points=grids.asset_points
        ),
        "human_capital_base": LinSpacedGrid(
            start=0.0,
            stop=grids.human_capital_base_max,
            n_points=grids.human_capital_base_points,
        ),
        "human_capital_investment_component": LinSpacedGrid(
            start=0.0,
            stop=grids.human_capital_investment_max,
            n_points=grids.human_capital_investment_points,
        ),
        "human_capital_innovation": LogNormalIIDProcess(
            n_points=calibration.human_capital_quadrature_nodes,
            gauss_hermite=True,
            mu=float(-0.5 * log_variance),
            sigma=float(np.sqrt(log_variance)),
        ),
        "leisure_shock": NormalIIDProcess(
            n_points=calibration.leisure_quadrature_nodes,
            gauss_hermite=True,
            mu=0.0,
            sigma=calibration.leisure_shock_sd,
        ),
        "family_status": DiscreteGrid(category_class=FamilyStatus),
        "spouse_income_node": DiscreteGrid(
            values=create_spouse_income_quadrature(calibration)[0]
        ),
        "heterogeneity_type": DiscreteGrid(category_class=heterogeneity_type),
    }


def create_aime_grid(grids: Grids) -> LinSpacedGrid:
    """Create the AIME grid."""
    return LinSpacedGrid(
        start=0.0, stop=grids.aime_monthly_max_dollars, n_points=grids.aime_points
    )


def create_benefit_grid(grids: Grids) -> LinSpacedGrid:
    """Create the benefit grid; its lowest node is zero."""
    return LinSpacedGrid(
        start=0.0, stop=grids.annual_benefit_max, n_points=grids.annual_benefit_points
    )


def create_common_actions(grids: Grids) -> dict[str, LinSpacedGrid | DiscreteGrid]:
    """Create the actions every regime of both layouts carries."""
    return {
        "leisure": DiscreteGrid(category_class=Leisure),
        "investment": LinSpacedGrid(
            start=0.0, stop=1.0, n_points=grids.investment_points
        ),
        "saving_share": LinSpacedGrid(
            start=0.0, stop=1.0, n_points=grids.saving_share_points
        ),
    }


def create_fixed_params(
    *, calibration: Calibration, schedules: Schedules
) -> UserParams:
    """Collect the calibration and schedules as the models' fixed parameters."""
    leisure_taste, productivity, _ = create_type_support(calibration)
    _, spouse_weights = create_spouse_income_quadrature(calibration)
    ages = tuple(range(FIRST_AGE, LAST_AGE + 1))
    scalar_names = (
        "discount_factor",
        "interest_rate",
        "consumption_floor",
        "bequest_shift",
        "human_capital_depreciation",
        "investment_elasticity",
        "human_capital_elasticity",
        "consumption_risk_aversion",
        "consumption_age_linear",
        "consumption_age_quadratic",
        "consumption_age_cubic",
        "consumption_married",
        "leisure_spouse_not_working",
        "leisure_spouse_working",
        "bequest_weight",
        "claiming_age_62_utility",
        "claiming_age_65_utility",
        "claiming_post_65_trend",
        "currency_unit_dollars",
        "bequest_domain_epsilon",
    )
    return {
        **{name: getattr(calibration, name) for name in scalar_names},
        "terminal_age": float(LAST_AGE),
        "type_leisure_taste_values": jnp.asarray(leisure_taste),
        "type_productivity_values": jnp.asarray(productivity),
        "spouse_income_weights": jnp.asarray(spouse_weights),
        "family_transition_probs": TimeVarying(
            values=jnp.asarray(schedules.family_transition_probs), ages=ages
        ),
        "spouse_log_income_mean": TimeVarying(
            values=jnp.asarray(schedules.spouse_log_income_mean), ages=ages
        ),
        "spouse_log_income_sd": TimeVarying(
            values=jnp.asarray(schedules.spouse_log_income_sd), ages=ages
        ),
        "aime_share_min": TimeVarying(
            values=jnp.asarray(schedules.aime_share_min), ages=ages
        ),
    }


def type_leisure_intercept(
    *, heterogeneity_type: DiscreteState, type_leisure_taste_values: FloatND
) -> FloatND:
    """Return the type's permanent leisure taste `a_0`."""
    return type_leisure_taste_values[heterogeneity_type]


def type_productivity(
    *, heterogeneity_type: DiscreteState, type_productivity_values: FloatND
) -> FloatND:
    """Return the type's permanent human-capital productivity `pi`."""
    return type_productivity_values[heterogeneity_type]


def human_capital(
    *,
    human_capital_base: ContinuousState,
    human_capital_investment_component: ContinuousState,
    human_capital_innovation: ContinuousState,
) -> FloatND:
    """Assemble this year's human capital from its two parts, equation (6).

    Both parts were chosen last year. The innovation, drawn on entry to this year,
    multiplies the part that last year's investment produced.
    """
    return (
        human_capital_base
        + human_capital_innovation * human_capital_investment_component
    )


def next_human_capital_base(
    *, human_capital: FloatND, human_capital_depreciation: FloatND
) -> ContinuousState:
    """Return the depreciated stock that enters next year's human capital."""
    return (1.0 - human_capital_depreciation) * human_capital


def next_human_capital_investment_component(
    *,
    investment: ContinuousAction,
    human_capital: FloatND,
    type_productivity: FloatND,
    investment_elasticity: FloatND,
    human_capital_elasticity: FloatND,
) -> ContinuousState:
    """Return the new human capital that next year's innovation multiplies."""
    return (
        type_productivity
        * investment**investment_elasticity
        * human_capital**human_capital_elasticity
    )


@time_varying_params("family_transition_probs")
def next_family_status(
    *, family_status: DiscreteState, family_transition_probs: FloatND
) -> FloatND:
    """Return the probabilities of next year's family status."""
    return family_transition_probs[family_status]


def next_spouse_income_node(spouse_income_weights: FloatND) -> FloatND:
    """Return the probabilities of next year's spousal income node."""
    return spouse_income_weights


@time_varying_params("spouse_log_income_mean", "spouse_log_income_sd")
def spouse_income(
    *,
    family_status: DiscreteState,
    spouse_income_node: DiscreteState,
    spouse_log_income_mean: FloatND,
    spouse_log_income_sd: FloatND,
) -> FloatND:
    """Return the working spouse's annual income, equation (11)."""
    log_income = spouse_log_income_mean + spouse_log_income_sd * spouse_income_node
    return jnp.where(
        family_status == FamilyStatus.spouse_working, jnp.exp(log_income), 0.0
    )


def consumption_shifter(
    *,
    age: Age,
    family_status: DiscreteState,
    consumption_age_linear: FloatND,
    consumption_age_quadratic: FloatND,
    consumption_age_cubic: FloatND,
    consumption_married: FloatND,
) -> FloatND:
    """Return the multiplicative shifter of consumption utility, equation (2)."""
    married = family_status != FamilyStatus.single
    return jnp.exp(
        consumption_age_linear * age
        + consumption_age_quadratic * age**2
        + consumption_age_cubic * age**3
        + consumption_married * married
    )


def wage_income(
    *,
    human_capital: FloatND,
    leisure: DiscreteAction,
    investment: ContinuousAction,
) -> FloatND:
    """Return labor income: human capital times paid working time, equation (8)."""
    return human_capital * (1.0 - leisure) * (1.0 - investment)


def gross_other_income(
    *,
    assets: ContinuousState,
    wage_income: FloatND,
    spouse_income: FloatND,
    interest_rate: FloatND,
) -> FloatND:
    """Return income other than benefits: positive interest, wages, spouse."""
    return jnp.maximum(interest_rate * assets, 0.0) + wage_income + spouse_income


def pia_monthly_dollars(aime_monthly_dollars: ContinuousState) -> FloatND:
    """Return the primary insurance amount from AIME, equation (C4)."""
    first = 0.90 * jnp.minimum(612.0, aime_monthly_dollars)
    second = 0.32 * jnp.minimum(
        3_689.0 - 612.0, jnp.maximum(0.0, aime_monthly_dollars - 612.0)
    )
    third = 0.15 * jnp.maximum(0.0, aime_monthly_dollars - 3_689.0)
    return first + second + third


def initial_annual_ss_benefit(
    *, age: Age, pia_monthly_dollars: FloatND, currency_unit_dollars: FloatND
) -> FloatND:
    """Return the annual benefit awarded when claiming at `age`, equation (C9)."""
    early_factor = 1.0 - ((65.0 - age) / 15.0) * (age < 65)
    delayed_years = jnp.minimum(4.0, jnp.maximum(0.0, age - 65.0))
    delayed_factor = 1.0 + 0.06 * delayed_years * (age > 65)
    return (
        12.0 * pia_monthly_dollars * early_factor * delayed_factor
    ) / currency_unit_dollars


def eligible_annual_ss_benefit(
    *,
    claim_status: DiscreteState,
    claim_decision: DiscreteAction,
    annual_ss_benefit: ContinuousState,
    initial_annual_ss_benefit: FloatND,
) -> FloatND:
    """Return this year's benefit entitlement before the earnings test."""
    return jnp.where(
        claim_status == ClaimStatus.claimed,
        annual_ss_benefit,
        jnp.where(
            claim_decision == ClaimDecision.apply, initial_annual_ss_benefit, 0.0
        ),
    )


def earnings_test(
    *,
    age: Age,
    eligible_annual_ss_benefit: FloatND,
    gross_other_income: FloatND,
    currency_unit_dollars: FloatND,
) -> FloatND:
    """Return the benefit withheld by the earnings test, equation (C6)."""
    gross_dollars = gross_other_income * currency_unit_dollars
    under_65 = jnp.maximum(0.0, (gross_dollars - 10_885.0) / 2.0)
    age_65_to_69 = jnp.maximum(0.0, (gross_dollars - 17_575.0) / 3.0)
    withheld_dollars = jnp.where(
        (age >= 62) & (age < 65),
        under_65,
        jnp.where((age >= 65) & (age < 70), age_65_to_69, 0.0),
    )
    return jnp.minimum(
        eligible_annual_ss_benefit, withheld_dollars / currency_unit_dollars
    )


def pre_tax_ss_benefit(
    *, eligible_annual_ss_benefit: FloatND, earnings_test: FloatND
) -> FloatND:
    """Return the benefit paid after the earnings test, equations (C2) and (C10)."""
    return eligible_annual_ss_benefit - earnings_test


def taxable_ss_benefit(
    *,
    gross_other_income: FloatND,
    eligible_annual_ss_benefit: FloatND,
    currency_unit_dollars: FloatND,
) -> FloatND:
    """Return the taxable part of the benefit, equation (C7)."""
    other_dollars = gross_other_income * currency_unit_dollars
    benefit_dollars = eligible_annual_ss_benefit * currency_unit_dollars
    combined = other_dollars + 0.5 * benefit_dollars
    taxable = jnp.minimum(
        0.85 * benefit_dollars,
        0.5 * jnp.minimum(benefit_dollars, jnp.minimum(combined - 25_000.0, 9_000.0))
        + 0.85 * jnp.maximum(0.0, combined - 34_000.0),
    )
    return jnp.where(combined <= 25_000.0, 0.0, taxable) / currency_unit_dollars


def after_tax_income(
    *, taxable_income: FloatND, currency_unit_dollars: FloatND
) -> FloatND:
    """Return income after federal taxes, the eight brackets of table C1."""
    income = taxable_income * currency_unit_dollars
    after_tax_dollars = jnp.select(
        [
            income <= 10_250.0,
            income <= 20_450.0,
            income <= 49_150.0,
            income <= 87_900.0,
            income <= 110_750.0,
            income <= 172_950.0,
            income <= 329_350.0,
        ],
        [
            0.9235 * income,
            9_465.88 + 0.8235 * (income - 10_250.0),
            17_865.58 + 0.7735 * (income - 20_450.0),
            40_065.03 + 0.6735 * (income - 49_150.0),
            66_163.15 + 0.7355 * (income - 87_900.0),
            82_969.33 + 0.7055 * (income - 110_750.0),
            126_851.43 + 0.6555 * (income - 172_950.0),
        ],
        229_371.63 + 0.6355 * (income - 329_350.0),
    )
    return after_tax_dollars / currency_unit_dollars


def net_income(
    *,
    gross_other_income: FloatND,
    taxable_ss_benefit: FloatND,
    pre_tax_ss_benefit: FloatND,
    currency_unit_dollars: FloatND,
) -> FloatND:
    """Return income after taxes, including the untaxed part of the benefit (C1)."""
    return (
        after_tax_income(
            taxable_income=gross_other_income + taxable_ss_benefit,
            currency_unit_dollars=currency_unit_dollars,
        )
        + pre_tax_ss_benefit
        - taxable_ss_benefit
    )


def asset_floor_for_next_period(
    *,
    age: Age,
    interest_rate: FloatND,
    bequest_shift: FloatND,
    terminal_age: FloatND,
    bequest_domain_epsilon: FloatND,
) -> FloatND:
    """Return the natural borrowing limit on next year's assets (footnote 4).

    At the limit the bequest utility is minus infinity; `bequest_domain_epsilon`
    keeps the lowest feasible bequest finite.
    """
    return (
        -bequest_shift / (1.0 + interest_rate) ** (terminal_age - age)
        + bequest_domain_epsilon
    )


def government_transfer(
    *,
    assets: ContinuousState,
    net_income: FloatND,
    asset_floor_for_next_period: FloatND,
    consumption_floor: FloatND,
) -> FloatND:
    """Return the transfer that guarantees the consumption floor, equation (12)."""
    return jnp.maximum(
        0.0, consumption_floor - (assets + net_income - asset_floor_for_next_period)
    )


def saving(
    *,
    assets: ContinuousState,
    net_income: FloatND,
    government_transfer: FloatND,
    asset_floor_for_next_period: FloatND,
    consumption_floor: FloatND,
    saving_share: ContinuousAction,
) -> FloatND:
    """Map the share action onto next year's feasible assets, equation (10).

    Next year's assets lie between the borrowing limit and cash on hand minus the
    consumption floor. Share zero borrows to the limit; share one consumes the
    floor.
    """
    upper = assets + net_income + government_transfer - consumption_floor
    return (1.0 - saving_share) * asset_floor_for_next_period + saving_share * upper


def consumption(
    *,
    assets: ContinuousState,
    net_income: FloatND,
    government_transfer: FloatND,
    saving: FloatND,
) -> FloatND:
    """Return consumption as the residual of the budget, equation (10)."""
    return assets + net_income + government_transfer - saving


def leisure_utility(
    *,
    leisure: DiscreteAction,
    leisure_shock: ContinuousState,
    family_status: DiscreteState,
    type_leisure_intercept: FloatND,
    leisure_spouse_not_working: FloatND,
    leisure_spouse_working: FloatND,
) -> FloatND:
    """Return the utility of not working, equation (3)."""
    family_effect = jnp.where(
        family_status == FamilyStatus.spouse_not_working,
        leisure_spouse_not_working,
        jnp.where(
            family_status == FamilyStatus.spouse_working, leisure_spouse_working, 0.0
        ),
    )
    return leisure * jnp.exp(type_leisure_intercept + family_effect + leisure_shock)


def claiming_utility(
    *,
    age: Age,
    claim_decision: DiscreteAction,
    claiming_age_62_utility: FloatND,
    claiming_age_65_utility: FloatND,
    claiming_post_65_trend: FloatND,
) -> FloatND:
    """Return the utility of claiming at `age`, equation (4)."""
    age_62 = claiming_age_62_utility * (age == 62)
    age_65_to_70 = (claiming_age_65_utility + claiming_post_65_trend * (age - 65)) * (
        (age >= 65) & (age <= 70)
    )
    return claim_decision * (age_62 + age_65_to_70)


def utility_without_claiming(
    *,
    consumption: FloatND,
    consumption_shifter: FloatND,
    leisure_utility: FloatND,
    consumption_risk_aversion: FloatND,
    consumption_floor: FloatND,
) -> FloatND:
    """Return the flow utility without the claiming term, equation (1).

    Consumption is clipped at the floor: at share one it can fall a rounding unit
    below it.
    """
    safe_consumption = jnp.maximum(consumption, consumption_floor)
    crra = safe_consumption ** (1.0 - consumption_risk_aversion) / (
        1.0 - consumption_risk_aversion
    )
    return consumption_shifter * crra + leisure_utility


def utility(*, utility_without_claiming: FloatND, claiming_utility: FloatND) -> FloatND:
    """Return the flow utility, equation (1)."""
    return utility_without_claiming + claiming_utility


def bequest(
    *,
    saving: FloatND,
    bequest_weight: FloatND,
    bequest_shift: FloatND,
    consumption_risk_aversion: FloatND,
) -> FloatND:
    """Return the utility of bequeathing next year's assets, equation (5)."""
    return (
        bequest_weight
        * (bequest_shift + saving) ** (1.0 - consumption_risk_aversion)
        / (1.0 - consumption_risk_aversion)
    )


def terminal_utility(
    *, flow_utility: FloatND, bequest: FloatND, discount_factor: FloatND
) -> FloatND:
    """Return the final year's flow utility plus the discounted bequest (15)."""
    return flow_utility + discount_factor * bequest


@time_varying_params("aime_share_min")
def next_aime_monthly_dollars(
    *,
    aime_monthly_dollars: ContinuousState,
    wage_income: FloatND,
    claim_status: DiscreteState,
    claim_decision: DiscreteAction,
    aime_share_min: FloatND,
    currency_unit_dollars: FloatND,
) -> ContinuousState:
    """Return next year's AIME, equation (C5); it stops growing once claimed."""
    included = jnp.minimum(wage_income * currency_unit_dollars, 87_900.0)
    increment = jnp.maximum(
        0.0, included / (35.0 * 12.0) - aime_share_min * aime_monthly_dollars
    )
    accumulating = (claim_status == ClaimStatus.not_claimed) & (
        claim_decision == ClaimDecision.do_not_apply
    )
    return jnp.where(
        accumulating, aime_monthly_dollars + increment, aime_monthly_dollars
    )


def next_annual_ss_benefit(
    *, age: Age, eligible_annual_ss_benefit: FloatND, earnings_test: FloatND
) -> ContinuousState:
    """Return next year's benefit, crediting withheld benefits, equation (C11)."""
    credit_rate = jnp.where(
        (age >= 62) & (age < 65),
        0.067,
        jnp.where((age >= 65) & (age < 70), 0.06, 0.0),
    )
    return eligible_annual_ss_benefit + earnings_test * credit_rate


def next_claim_status(
    *, claim_status: DiscreteState, claim_decision: DiscreteAction
) -> DiscreteState:
    """Return next year's claim status; claiming cannot be undone, equation (9)."""
    return jnp.maximum(claim_status, claim_decision)


def next_assets(saving: FloatND) -> ContinuousState:
    """Return next year's assets, equation (10)."""
    return saving


def investment_only_while_working(
    *, investment: ContinuousAction, leisure: DiscreteAction
) -> BoolND:
    """Allow investment in human capital only while working, equation (6)."""
    return investment <= 1.0 - leisure


def claiming_is_admissible(
    *, age: Age, claim_status: DiscreteState, claim_decision: DiscreteAction
) -> BoolND:
    """Allow an application only once and not before age 62, equation (9)."""
    return (claim_decision == ClaimDecision.do_not_apply) | (
        (claim_status == ClaimStatus.not_claimed) & (age >= CLAIM_AGE)
    )


def bequest_is_finite(*, saving: FloatND, bequest_shift: FloatND) -> BoolND:
    """Keep the bequest inside the domain of its utility, equation (5)."""
    return bequest_shift + saving > 0.0
