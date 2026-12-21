"""Mahler & Yum (2024): a finite-horizon discrete-continuous lifecycle model.

Example implementation of the lifecycle model from "Lifestyle Behaviors and
Wealth-Health Gaps in Germany" (Mahler & Yum, Econometrica 2024): working,
retirement, and death regimes with stochastic health and regime transitions,
an AR(1) productivity shock, and discount-factor heterogeneity. The retirement
regime omits labor supply and the productivity states, which cease to affect the
model at the mandatory retirement age.

The full replication — estimation against empirical moments and the paper's
tables and figures — lives in `lcm-replications`, which imports this model.

## This implements the PAPER, not the authors' Fortran

The two are not the same model. The authors' published Fortran builds its
continuation array `EV` at the *incoming* effort habit `f_{j-1}` and never
rebuilds it inside the golden-section search over the effort choice
(`sub_main.f90:464, 677, 681-686`; `mod_solve.f90:171-186`), so its agent does
not internalise that today's effort becomes tomorrow's habit — contradicting
the paper's own eq. (6), which discounts `E V_{j+1}(s_{j+1}, f_j)`. Its
*simulation* meanwhile does advance the habit (`mod_simul.f90:634`), so its
solve and simulate are mutually inconsistent.

What their solver omits is an interpolation along the habit axis: with
`puregrid = 2` the chosen effort lands off the 30-point habit grid (`nf = 30`),
so evaluating `EV` there needs one, and inside the effort objective they
interpolate over assets only (`lini(agrid, EV(:,h), ap)`). That is the mechanism;
the source does not reveal the motive, and it does not support calling the
omission *forced*. Their own simulator carries `effhabit` as `real(8)`, sets the
next habit to the continuous golden-section effort (`mod_simul.f90:634`), and
calls `bilini(agrid, fgrid, ...)` at that continuous habit throughout — the
two-dimensional interpolation the solver would have needed already existed.

`next_lagged_effort` below implements eq. (6). Consequently this model must NOT
be expected to reproduce the paper's published model column at the published
Table-II estimates: those estimates were fit against the other recursion.

Two further defects in the authors' code are likewise not reproduced: its
simulation reads survival at a stale education index (`mod_simul.f90:609`, `ie`
last assigned in a loop that has already closed), and it re-encodes the
permanent-type index with the opposite convention from the one the policy arrays
were solved under (`mod_simul.f90:365` vs `dimreduce3_new`), swapping beta and
eta for four of eight types.

Numerical scope: the paper's effort and saving choices are continuous, and the
Fortran searches both by golden section (`mod_parameters_v12.f90:140` sets
`puregrid = 2`, selecting the effort search at `sub_main.f90:777-831` around the
asset search at `mod_solve.f90:101-155`) with an interpolated continuation over
200 adjustment-cost nodes. pylcm's grid-search solvers take discrete grids
instead (40 effort levels, 50 saving points, 5 adjustment-cost nodes), so
quantities that depend on fine optimisation — the wealth moments especially —
carry a discretisation error that needs convergence evidence, not assumption.

Two consequences worth stating explicitly. (i) The adjust/no-adjust value is
convex and piecewise linear in the adjustment-cost draw, with one kink, so a
5-node equal-probability rule integrates it exactly only when a single branch
dominates over the whole support; the node count needs a refinement check. Note
that simulated adjustment shares are NOT restricted to multiples of 1/5 —
simulation draws the cost continuously. (ii) The simulated moments' numerical
derivative does not converge across finite-difference steps, which is why MSM
inference is withheld in the replication. The instability is a property of this
implementation, not of the paper's model — the authors searched continuously and
estimated successfully.

The mechanism behind (ii) is identified: the discrete action grid makes the MSM
criterion piecewise constant in the parameters, so the difference quotient is
zero almost everywhere and undefined on the jump set, and which of the two a
given column reports depends on the step size. What identifies it rather than
merely fitting it is how the Jacobian responds to the number of simulated
agents. Monte Carlo noise would shrink as `1/sqrt(n)` in *every* column;
instead, raising the agent count leaves columns that reach the moments through
an argmax flat while a column reaching them through a continuous channel
smooths. That split follows the channel exactly, and it is a prediction that
could have failed. It follows from the mechanism: an argmax flip at the action
grid changes a mass share, and a share is invariant to `n`.

What is *not* identified is exclusivity. Consequence (i) above could contribute
a second source, and the measurements do not separate the two.

Rank and conditioning do not detect any of this — the Jacobian is full rank at
a condition number an ordinary guard passes without comment. The only diagnostic
that catches it is recomputing the Jacobian at several finite-difference steps
and reading the columnwise spread.
"""

import dataclasses
import functools
from collections.abc import Mapping, Sequence
from dataclasses import make_dataclass
from pathlib import Path
from typing import TypedDict

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from beartype import beartype
from scipy.interpolate import make_interp_spline

from _lcm.beartype_conf import SIMULATION_INPUT_CONF
from _lcm.simulation.random import create_simulation_key
from _lcm.typing import DataclassInstance
from lcm import (
    AgeGrid,
    ByAge,
    DiscreteGrid,
    ExecutionConfig,
    IrregSpacedGrid,
    Model,
    Regime,
    RouwenhorstAR1Process,
    StochasticTransition,
    Transition,
    UniformIIDProcess,
    categorical,
    fixed_transition,
)
from lcm.solvers import FactoredGridSearch, GridSearch, Solver
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    Period,
    PRNGKey,
    ScalarFloat,
    ScalarInt,
    UserParamsNode,
)
from lcm_examples import with_solver

_DATA_DIR = Path(__file__).parent / "data"

productivity_type_multiplier = jnp.array([jnp.exp(-0.2898), jnp.exp(0.2898)])
ages = AgeGrid(start=25, inclusive_stop=101, step="2Y")
n_periods = ages.n_periods
retirement_age = 65
retirement_period = ages.age_to_period(retirement_age)
shock_persistence = 0.975
wealth_normalization = jnp.array([43978, 48201])


_WEALTH_GRID_POINTS = np.array(
    [float(30.0 * (jnp.exp(jnp.log(100.0) / 49 * i) - 1.0) / 99.0) for i in range(50)]
)


@categorical(ordered=True)
class LaborSupply:
    retired: ScalarInt
    part_time: ScalarInt
    full_time: ScalarInt


@categorical(ordered=True)
class Education:
    low: ScalarInt
    high: ScalarInt


Effort = categorical(ordered=True)(
    make_dataclass("Effort", [(f"level_{i}", ScalarInt) for i in range(40)])
)


@categorical(ordered=True)
class Health:
    bad: ScalarInt
    good: ScalarInt


@categorical(ordered=True)
class ProductivityType:
    low: ScalarInt
    high: ScalarInt


@categorical(ordered=True)
class HealthType:
    low: ScalarInt
    high: ScalarInt


@categorical(ordered=True)
class DiscountType:
    small: ScalarInt
    large: ScalarInt


@categorical(ordered=False)
class RegimeId:
    working: ScalarInt
    retirement: ScalarInt
    dead: ScalarInt


effort_grid = jnp.linspace(0, 1, 40)

prod_shock_grid = RouwenhorstAR1Process(
    n_points=5, rho=shock_persistence, mu=0, sigma=1
)

risk_aversion = 2.0

health_intercept = -0.906
health_age_effects = pd.Series(
    {
        25: 0.0,
        35: -0.289,
        45: -0.644,
        55: -0.881,
        65: -1.138,
        75: -1.586,
        85: -1.586,
        95: -1.586,
    },
).reindex(np.asarray(ages.values), method="ffill")
health_age_effects.index.name = "age"
health_effort_coefficient = 0.693
lagged_health_effort_coefficient = 0.734
good_health_coefficient = 2.311
health_type_coefficient = 0.632
college_coefficient = 0.238


def _load_survival_probs() -> pd.Series:
    """Load survival probabilities as labeled Series (age x education x health)."""
    surv_hs = np.loadtxt(_DATA_DIR / "surv_HS.txt", skiprows=1)
    surv_cl = np.loadtxt(_DATA_DIR / "surv_CL.txt", skiprows=1)
    age_values = np.asarray(ages.values)
    n_data_rows = len(surv_hs)
    records = []
    for period_idx, age in enumerate(age_values):
        for edu_label, surv_data in [("low", surv_hs), ("high", surv_cl)]:
            for health_idx, health_label in enumerate(["good", "bad"]):
                if period_idx >= n_data_rows - 1:
                    prob = 0.0
                else:
                    prob = surv_data[period_idx, health_idx]
                records.append((age, edu_label, health_label, prob))
    df = pd.DataFrame(
        records, columns=["age", "education", "health", "survival_probability"]
    )
    return df.set_index(["age", "education", "health"])["survival_probability"]


def working_utility(
    *,
    adjustment_cost_penalty: FloatND,
    effort_cost: FloatND,
    work_disutility: FloatND,
    consumption_utility: FloatND,
) -> FloatND:
    return consumption_utility - work_disutility - effort_cost - adjustment_cost_penalty


def retirement_utility(
    *,
    adjustment_cost_penalty: FloatND,
    effort_cost: FloatND,
    consumption_utility: FloatND,
) -> FloatND:
    return consumption_utility - effort_cost - adjustment_cost_penalty


def discount_factor(
    *,
    discount_type: DiscreteState,
    discount_factor_by_type: FloatND,
) -> FloatND:
    """Per-period discount factor indexed by `discount_type`.

    Wired as a DAG function on both living regimes; pylcm's default Bellman
    aggregator picks the scalar up as a DAG-output H input.
    """
    return discount_factor_by_type[discount_type]


def work_disutility(
    *,
    labor_supply: DiscreteAction,
    health: DiscreteState,
    education: DiscreteState,
    period: Period,
    work_disutility_grid: FloatND,
) -> FloatND:
    return (
        work_disutility_grid[period, education, health]
        * ((labor_supply / 2) ** (2))
        / 2
    )


def adjustment_cost_penalty(
    *,
    period: Period,
    adjustment_cost: ContinuousState,
    effort: DiscreteAction,
    lagged_effort: DiscreteState,
    adjustment_cost_envelope: FloatND,
) -> FloatND:
    return jnp.where(
        jnp.logical_not(effort == lagged_effort),
        adjustment_cost * adjustment_cost_envelope[period],
        0,
    )


def effort_value(*, effort: DiscreteAction, effort_grid: FloatND) -> FloatND:
    """Map effort class index to continuous [0, 1] value."""
    return effort_grid[effort]


def lagged_effort_value(
    *, lagged_effort: DiscreteState, effort_grid: FloatND
) -> FloatND:
    """Map lagged effort class index to continuous [0, 1] value."""
    return effort_grid[lagged_effort]


def consumption(
    *,
    net_income: FloatND,
    wealth: ContinuousState,
    saving: ContinuousAction,
    gross_interest_rate: FloatND,
    min_consumption: FloatND,
) -> ContinuousAction:
    """Consumption, with the government's consumption floor `c_tilde`.

    The floor is a *free top-up*: paired with `savings_constraint` (which only
    requires `saving <= resources`), an agent may save every euro of ordinary
    resources and still consume `c_tilde`. There is no asset test.

    This does not follow from the paper's displayed budget: substituting the
    transfer `T = c_tilde - c` into `c + a' <= resources + T` gives
    `2c + a' <= resources + c_tilde` on the below-floor branch, not the max
    rule. The max rule is what the authors' Fortran does (`mod_solve.f90:171`,
    `mod_simul.f90:579`) and is the standard means-tested-floor formulation in
    this literature, so it is kept — but it is a modelling choice the paper
    leaves unstated, not something its equations imply.
    """
    return jnp.maximum(
        net_income + wealth * gross_interest_rate - saving, min_consumption
    )


def consumption_utility(
    *,
    health: DiscreteState,
    consumption: ContinuousAction,
    health_consumption_penalty: FloatND,
    sigma: FloatND,
    utility_constant: FloatND,
) -> FloatND:
    mucon = jnp.where(health, 1, health_consumption_penalty)
    return (
        mucon * (consumption ** (1.0 - sigma) / (1.0 - sigma))
        + mucon * utility_constant
    )


def effort_cost(
    *,
    period: Period,
    education: DiscreteState,
    health: DiscreteState,
    effort_value: FloatND,
    effort_elasticity: FloatND,
    effort_cost_grid: FloatND,
) -> FloatND:
    return (
        effort_cost_grid[period, education, health]
        * (effort_value ** (1 + (1 / effort_elasticity)))
        / (1 + (1 / effort_elasticity))
    )


def working_net_income(*, benefits: FloatND, taxed_income: FloatND) -> FloatND:
    return taxed_income + benefits


def retirement_net_income(pension: FloatND) -> FloatND:
    return pension


def scaled_productivity_shock(
    *, productivity_shock: ContinuousState, productivity_shock_scale: FloatND
) -> FloatND:
    return productivity_shock * productivity_shock_scale


def base_income(
    *,
    period: Period,
    health: DiscreteState,
    education: DiscreteState,
    y1: FloatND,
    yt_s: FloatND,
    yt_sq: FloatND,
    wagep: FloatND,
    income_normalization: FloatND,
) -> FloatND:
    """Compute base income for a given (period, health, education) combination."""
    yt = (
        y1[education]
        * jnp.exp(yt_s[education] * period + yt_sq[education] * period**2.0)
        * (1.0 - wagep[education] * (1.0 - health))
    )
    return yt / income_normalization


def income(
    *,
    labor_supply: DiscreteAction,
    productivity: DiscreteState,
    scaled_productivity_shock: FloatND,
    base_income: FloatND,
    productivity_type_multiplier: FloatND,
) -> FloatND:
    return (
        base_income
        * (labor_supply / 2)
        * productivity_type_multiplier[productivity]
        * jnp.exp(scaled_productivity_shock)
    )


def taxed_income(
    *,
    income: FloatND,
    tax_scale: FloatND,
    labor_tax_rate: FloatND,
    avg_earnings: FloatND,
) -> FloatND:
    return (
        tax_scale * (income ** (1.0 - labor_tax_rate)) * (avg_earnings**labor_tax_rate)
    )


def benefits(
    *,
    health: DiscreteState,
    labor_supply: DiscreteAction,
    benefit_rate: FloatND,
    avg_earnings: FloatND,
) -> FloatND:
    """Return working-life welfare benefits for non-working agents in bad health."""
    eligible = jnp.logical_and(health == 0, labor_supply == 0)
    return jnp.where(eligible, benefit_rate * avg_earnings, 0)


def pension(
    *,
    education: DiscreteState,
    pension_base: FloatND,
    pension_replacement_rate: FloatND,
) -> FloatND:
    """Pension benefit `P(e)`: education-specific, scaled by `pension_replacement_rate`.

    Paid in every period of the retirement regime, which begins at the
    mandatory retirement age.

    `pension_base[e]` is what an agent of education `e` would have earned in the
    last working period, full time, in good health, at the median productivity
    shock — the paper's construction.

    The paper writes `P(e)`: the benefit depends on education and nothing else.
    The authors' Fortran additionally scales it by the permanent productivity
    type (it passes `yt(tr-1,:,:)*theta_val(itheta)` into its pension routine,
    `sub_main.f90:487`), which the text does not license — "median productivity
    shock" pins down `z`, not `theta`. Here it is education-only.
    """
    return pension_base[education] * pension_replacement_rate


def next_wealth(saving: ContinuousAction) -> ContinuousState:
    return saving


def next_health(
    *,
    period: Period,
    health: DiscreteState,
    effort_value: FloatND,
    lagged_effort_value: FloatND,
    education: DiscreteState,
    health_type: DiscreteState,
    health_intercept: FloatND,
    health_age_effects: FloatND,
    good_health_coefficient: FloatND,
    health_type_coefficient: FloatND,
    college_coefficient: FloatND,
    health_effort_coefficient: FloatND,
    lagged_health_effort_coefficient: FloatND,
) -> FloatND:
    """Compute health transition probabilities via logit model."""
    y = (
        health_intercept
        + health_age_effects[period]
        + education * college_coefficient
        + health * good_health_coefficient
        + health_type * health_type_coefficient
        + effort_value * health_effort_coefficient
        + lagged_effort_value * lagged_health_effort_coefficient
    )
    prob_good = jnp.exp(y) / (1.0 + jnp.exp(y))
    return jnp.array([1.0 - prob_good, prob_good])


def next_lagged_effort(effort: DiscreteAction) -> DiscreteState:
    return effort


def working_to_working_probability(
    *,
    period: Period,
    education: DiscreteState,
    health: DiscreteState,
    survival_probs: FloatND,
) -> ScalarFloat:
    survival_prob = survival_probs[period, education, health]
    return jnp.where(period < retirement_period - 1, survival_prob, 0.0)


def working_to_retirement_probability(
    *,
    period: Period,
    education: DiscreteState,
    health: DiscreteState,
    survival_probs: FloatND,
) -> ScalarFloat:
    survival_prob = survival_probs[period, education, health]
    return jnp.where(period >= retirement_period - 1, survival_prob, 0.0)


def working_to_dead_probability(
    *,
    period: Period,
    education: DiscreteState,
    health: DiscreteState,
    survival_probs: FloatND,
) -> ScalarFloat:
    return 1.0 - survival_probs[period, education, health]


def retirement_to_retirement_probability(
    *,
    period: Period,
    education: DiscreteState,
    health: DiscreteState,
    survival_probs: FloatND,
) -> ScalarFloat:
    return survival_probs[period, education, health]


def retirement_to_dead_probability(
    *,
    period: Period,
    education: DiscreteState,
    health: DiscreteState,
    survival_probs: FloatND,
) -> ScalarFloat:
    return 1.0 - survival_probs[period, education, health]


def savings_constraint(
    *,
    net_income: FloatND,
    wealth: ContinuousState,
    saving: ContinuousAction,
    gross_interest_rate: FloatND,
) -> BoolND:
    return net_income + wealth * gross_interest_rate >= saving


_WORKING_TO_DEAD = StochasticTransition(func=working_to_dead_probability)
_RETIREMENT_TO_DEAD = StochasticTransition(func=retirement_to_dead_probability)

# Work until the age before retirement, then retire or die.
WORKING_TRANSITIONS = ByAge.until(
    stop_age_exclusive=retirement_age,
    law={
        "working": StochasticTransition(func=working_to_working_probability),
        "dead": _WORKING_TO_DEAD,
    },
    then={
        "retirement": StochasticTransition(func=working_to_retirement_probability),
        "dead": _WORKING_TO_DEAD,
    },
)

# Retire from `retirement_age`; certain death before the last age.
RETIREMENT_TRANSITIONS = ByAge.until(
    stop_age_exclusive=ages.exact_values[-1],
    law={
        "retirement": StochasticTransition(func=retirement_to_retirement_probability),
        "dead": _RETIREMENT_TO_DEAD,
    },
    then={"dead": _RETIREMENT_TO_DEAD},
    start_age_inclusive=retirement_age,
)


_RETIREMENT_PERIOD = ages.exact_values.index(retirement_age)
MODEL_EDGES = {
    "working": Transition(
        targets={
            "working": tuple(ages.exact_values[: _RETIREMENT_PERIOD - 1]),
            "retirement": ages.exact_values[_RETIREMENT_PERIOD - 1],
            "dead": tuple(ages.exact_values[:_RETIREMENT_PERIOD]),
        },
        law=WORKING_TRANSITIONS,
    ),
    "retirement": Transition(
        targets={
            "retirement": tuple(ages.exact_values[_RETIREMENT_PERIOD:-2]),
            "dead": tuple(ages.exact_values[_RETIREMENT_PERIOD:-1]),
        },
        law=RETIREMENT_TRANSITIONS,
    ),
}


WORKING_REGIME = Regime(
    states={
        "wealth": IrregSpacedGrid(points=_WEALTH_GRID_POINTS, off_grid="extrapolate"),
        "health": DiscreteGrid(category_class=Health),
        "productivity_shock": prod_shock_grid,
        "lagged_effort": DiscreteGrid(category_class=Effort),
        "adjustment_cost": UniformIIDProcess(n_points=5, start=0, stop=1),
        "education": DiscreteGrid(category_class=Education),
        "productivity": DiscreteGrid(category_class=ProductivityType),
        "health_type": DiscreteGrid(category_class=HealthType),
        "discount_type": DiscreteGrid(category_class=DiscountType),
    },
    state_transitions={
        "wealth": next_wealth,
        "health": StochasticTransition(func=next_health),
        "lagged_effort": next_lagged_effort,
        "education": fixed_transition("education"),
        "productivity": fixed_transition("productivity"),
        "health_type": fixed_transition("health_type"),
        "discount_type": fixed_transition("discount_type"),
    },
    actions={
        "labor_supply": DiscreteGrid(category_class=LaborSupply),
        "saving": IrregSpacedGrid(points=_WEALTH_GRID_POINTS),
        "effort": DiscreteGrid(category_class=Effort),
    },
    functions={
        "utility": working_utility,
        "effort_value": effort_value,
        "lagged_effort_value": lagged_effort_value,
        "work_disutility": work_disutility,
        "effort_cost": effort_cost,
        "consumption_utility": consumption_utility,
        "consumption": consumption,
        "base_income": base_income,
        "income": income,
        "benefits": benefits,
        "adjustment_cost_penalty": adjustment_cost_penalty,
        "net_income": working_net_income,
        "taxed_income": taxed_income,
        "scaled_productivity_shock": scaled_productivity_shock,
        # Heterogeneous β: the scalar is produced by indexing
        # `discount_factor_by_type` by the `discount_type` state, and
        # pylcm's default Bellman aggregator picks it up as a
        # DAG-output H argument.
        "discount_factor": discount_factor,
    },
    constraints={
        "savings_constraint": savings_constraint,
    },
    solver=FactoredGridSearch(),
)


RETIREMENT_REGIME = Regime(
    states={
        "wealth": IrregSpacedGrid(points=_WEALTH_GRID_POINTS, off_grid="extrapolate"),
        "health": DiscreteGrid(category_class=Health),
        "lagged_effort": DiscreteGrid(category_class=Effort),
        "adjustment_cost": UniformIIDProcess(n_points=5, start=0, stop=1),
        "education": DiscreteGrid(category_class=Education),
        "health_type": DiscreteGrid(category_class=HealthType),
        "discount_type": DiscreteGrid(category_class=DiscountType),
    },
    state_transitions={
        "wealth": next_wealth,
        "health": StochasticTransition(func=next_health),
        "lagged_effort": next_lagged_effort,
        "education": fixed_transition("education"),
        "health_type": fixed_transition("health_type"),
        "discount_type": fixed_transition("discount_type"),
    },
    actions={
        "saving": IrregSpacedGrid(points=_WEALTH_GRID_POINTS),
        "effort": DiscreteGrid(category_class=Effort),
    },
    functions={
        "utility": retirement_utility,
        "effort_value": effort_value,
        "lagged_effort_value": lagged_effort_value,
        "effort_cost": effort_cost,
        "consumption_utility": consumption_utility,
        "consumption": consumption,
        "adjustment_cost_penalty": adjustment_cost_penalty,
        "net_income": retirement_net_income,
        "pension": pension,
        "discount_factor": discount_factor,
    },
    constraints={"savings_constraint": savings_constraint},
    solver=FactoredGridSearch(),
)


def dead_utility(discount_type: DiscreteState) -> FloatND:  # noqa: ARG001
    """Dead-regime utility: always zero.

    `discount_type` is a fixed state on each living regime (consumed by
    `discount_factor`), so their value functions integrate next-period
    continuation values along a `discount_type` axis. Because both regimes
    transition to `dead`, its value function must carry the same axis.
    pylcm enforces this by requiring every reachable target regime to
    declare the same fixed states as the source. Hence `discount_type`
    on `DEAD_REGIME.states` below, and hence `discount_type` in this
    signature so pylcm's usage check accepts the state declaration even
    though the value is identically zero.
    """
    return jnp.asarray(0.0)


DEAD_REGIME = Regime(
    states={
        # Mirrors the living regimes' `discount_type` so the dead value is
        # indexable along the same fixed-state axis. See `dead_utility`.
        "discount_type": DiscreteGrid(category_class=DiscountType),
    },
    functions={"utility": dead_utility},
    solver=FactoredGridSearch(),
)

_SURVIVAL_PROBS = _load_survival_probs()


def create_model(
    *,
    execution_config: ExecutionConfig = ExecutionConfig(),  # noqa: B008
    lottery_contraction: bool = False,
    solver: Solver | None = None,
) -> Model:
    """Build the lifecycle model with the requested hardware-local controls.

    The regimes are solved by `FactoredGridSearch` unless `solver` names another
    solver for all of them (`GridSearch()`, say). `FactoredGridSearch` takes no
    lottery contraction, so `lottery_contraction=True` without a `solver` solves
    every regime with `GridSearch(lottery_contraction=True)`.
    """
    if solver is None and lottery_contraction:
        solver = GridSearch(lottery_contraction=True)
    return Model(
        edges=MODEL_EDGES,
        regimes=with_solver(
            regimes={
                "working": WORKING_REGIME,
                "retirement": RETIREMENT_REGIME,
                "dead": DEAD_REGIME,
            },
            solver=solver,
        ),
        ages=ages,
        regime_id_class=RegimeId,
        initial_nodes={ages.exact_values[0]: "working"},
        fixed_params={
            "effort_grid": effort_grid,
            "productivity_type_multiplier": productivity_type_multiplier,
            "sigma": risk_aversion,
            "health_intercept": health_intercept,
            "health_age_effects": health_age_effects,
            "good_health_coefficient": good_health_coefficient,
            "health_type_coefficient": health_type_coefficient,
            "college_coefficient": college_coefficient,
            "health_effort_coefficient": health_effort_coefficient,
            "lagged_health_effort_coefficient": lagged_health_effort_coefficient,
            "survival_probs": _SURVIVAL_PROBS,
        },
        execution_config=execution_config,
    )


@functools.cache
def _default_model() -> Model:
    return create_model()


def __getattr__(name: str) -> Model:
    # Built on first use, not at import: a module-level `Model` resolves its
    # execution config at import, which a device-default budget may refuse.
    if name == "MAHLER_YUM_MODEL":
        return _default_model()
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


class IncomeProcessParams(TypedDict):
    """The education-specific wage profile and the shock variance."""

    y1: pd.Series
    """Wage at labour-market entry, by education."""
    yt_s: pd.Series
    """Linear age coefficient of the wage profile, by education."""
    yt_sq: pd.Series
    """Quadratic age coefficient of the wage profile, by education."""
    wagep: pd.Series
    """Wage penalty for bad health, by education."""
    sigx: float
    """Innovation variance of the productivity shock."""


class StructuralParams(TypedDict):
    """The estimated structural parameters `create_inputs` turns into model params."""

    work_disutility: Mapping[str, Mapping[str, float]]
    """Work-disutility knots by health and age."""
    education_disutility_adjustment: float
    """Log of the work-disutility multiplier for the low-educated."""
    effort_cost: Mapping[str, Mapping[str, Mapping[str, float]]]
    """Effort-cost knots by education, health and age."""
    income_process: IncomeProcessParams
    """The wage profile and the productivity-shock variance."""
    adjustment_cost: Sequence[float]
    """Scale and growth rate of the exponential adjustment-cost envelope."""
    discount_factor: pd.Series
    """Mean and spread of the two discount-factor types."""
    effort_elasticity: float
    """Curvature of the effort cost, which grows with effort to the `1 + 1/x`."""
    utility_constant: float
    """Constant added to the consumption utility."""
    health_consumption_penalty: float
    """Multiplier on the consumption utility in bad health."""
    pension_replacement_rate: float
    """Share of base income replaced by the pension."""


START_PARAMS: StructuralParams = {
    # Work disutility knot values at ages 27, 41, 51, 65
    "work_disutility": {
        "bad": {
            "27": 2.41177758126754,
            "41": 1.8133670880598,
            "51": 1.39103558901915,
            "65": 2.41466980231321,
        },
        "good": {
            "27": 2.63390750888379,
            "41": 1.66602983591164,
            "51": 1.27839561280412,
            "65": 1.71439043350863,
        },
    },
    "education_disutility_adjustment": 0.807247922589072,
    # Effort cost knot values at ages 27, 49, 65, 87
    "effort_cost": {
        "low": {
            "bad": {
                "27": 0.628031290227532,
                "49": 1.36593242946612,
                "65": 1.64963812690034,
                "87": 0.734873142494319,
            },
            "good": {
                "27": 0.146075197675677,
                "49": 0.55992411008533,
                "65": 1.04795036000287,
                "87": 1.60294886005945,
            },
        },
        "high": {
            "bad": {
                "27": 0.46921037985024,
                "49": 0.996665589702672,
                "65": 1.65388250352532,
                "87": 1.08866246911941,
            },
            "good": {
                "27": 0.091312997289004,
                "49": 0.302477689083851,
                "65": 0.739843441095022,
                "87": 1.36582077051777,
            },
        },
    },
    "income_process": {
        "y1": pd.Series({"low": 0.899399488241831, "high": 1.1654726432446}),
        "yt_s": pd.Series({"low": 0.0615804210614531, "high": 0.0874283672769353}),
        "yt_sq": pd.Series({"low": -0.00250769285750586, "high": -0.00293713499239749}),
        "wagep": pd.Series({"low": 0.17769766414897, "high": 0.144836058314823}),
        "sigx": 0.0289408524185787,
    },
    "adjustment_cost": [0.000120437772838191, 0.14468204213946],
    "discount_factor": pd.Series(
        {"mean": 0.942749393405227, "std": 0.0283688760224992}
    ),
    "effort_elasticity": 1.11497911620865,
    "utility_constant": 13.1079320277342,
    "health_consumption_penalty": 0.871503495423925,
    "pension_replacement_rate": 0.358766004066242,
}


def _age_keys_to_periods(
    *, age_keyed_dict: Mapping[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Convert {"27": val, "41": val, ...} to period-indexed arrays."""
    start_age = int(ages.values[0])
    step = int(ages.values[1] - ages.values[0])
    knots = {int(key): value for key, value in age_keyed_dict.items()}
    if len(knots) != len(age_keyed_dict):
        raise ValueError("An age was provided more than once.")
    keys = sorted(knots)
    knot_ages = np.array(keys)
    knot_periods = (knot_ages - start_age) // step
    values = np.array([knots[key] for key in keys])
    return knot_periods, values


def _interpolate_knots(
    *,
    age_keyed_dict: Mapping[str, float],
    period_range: np.ndarray,
    flat_after: int | None = None,
) -> np.ndarray:
    """Interpolate age-keyed knots over a period range with a cubic spline.

    A period outside the knot range has no knot on one side, so the cubic
    continues on its leading term alone and reports an artifact of the fit
    rather than a calibrated number. Such a query is refused rather than
    served, because the value would flow into the model's disutility and
    change what it says without any sign that it had.

    Periods the caller declares flat are not extrapolation: they take the last
    knot's value by construction, so they are exempt from the check.

    Args:
        age_keyed_dict: Dict mapping age strings to values.
        period_range: Array of periods to interpolate over.
        flat_after: If set, extend the last knot value for periods beyond this.

    Returns:
        Array of interpolated values, one per period in `period_range`.

    """
    knot_periods, knot_values = _age_keys_to_periods(age_keyed_dict=age_keyed_dict)
    spline = make_interp_spline(knot_periods, knot_values, k=3)
    values = np.asarray(spline(period_range))
    held_flat = (
        np.zeros_like(period_range, dtype=bool)
        if flat_after is None
        else period_range >= flat_after
    )
    values[held_flat] = knot_values[-1]
    _fail_if_periods_leave_the_knot_range(
        period_range=period_range, knot_periods=knot_periods, exempt=held_flat
    )
    # A cubic through non-negative knots is not itself non-negative: the feasible
    # knot vector [0.01, 2, 0.01, 2] dips below -0.3 in the interior. A negative
    # cost would make work or effort a *good*, so the whole sign of the choice
    # flips. The estimator bounds the knots, not the interpolated path, so it can
    # walk into that region; clamping the path is what keeps eqs (12)-(13) costs.
    return np.maximum(values, 0.0)


def _fail_if_periods_leave_the_knot_range(
    *, period_range: np.ndarray, knot_periods: np.ndarray, exempt: np.ndarray
) -> None:
    """Raise when a period the spline is read at lies outside the knot range."""
    low, high = knot_periods[0], knot_periods[-1]
    outside = ~exempt & ((period_range < low) | (period_range > high))
    if outside.any():
        offending = np.asarray(period_range)[outside]
        msg = (
            f"Periods {offending.tolist()} are outside the knot range "
            f"[{low}, {high}], so the spline would extrapolate rather than "
            f"interpolate. Add knots covering them, or declare them flat via "
            f"`flat_after`."
        )
        raise ValueError(msg)


def create_work_disutility_grid(
    *,
    work_disutility: Mapping[str, Mapping[str, float]],
    education_disutility_adjustment: float,
) -> pd.Series:
    """Interpolate work disutility knots to a labeled Series."""
    age_values = np.asarray(ages.values)
    period_range = np.arange(1, retirement_period + 1)
    records = []
    for health in ["bad", "good"]:
        values = _interpolate_knots(
            age_keyed_dict=work_disutility[health], period_range=period_range
        )
        for period_idx, age in enumerate(age_values):
            for edu in ["low", "high"]:
                if period_idx < retirement_period:
                    factor = (
                        np.exp(education_disutility_adjustment) if edu == "low" else 1.0
                    )
                    val = values[period_idx] * factor
                else:
                    val = 0.0
                records.append((age, edu, health, val))
    df = pd.DataFrame(records, columns=["age", "education", "health", "value"])
    return df.set_index(["age", "education", "health"])["value"]


def create_effort_cost_grid(
    *, effort_cost: Mapping[str, Mapping[str, Mapping[str, float]]]
) -> pd.Series:
    """Interpolate effort cost knots to a labeled Series (age x education x health)."""
    age_values = np.asarray(ages.values)
    period_range = np.arange(1, 31)
    records = []
    for edu in ["low", "high"]:
        for health in ["bad", "good"]:
            values = _interpolate_knots(
                age_keyed_dict=effort_cost[edu][health], period_range=period_range
            )
            last_knot = _age_keys_to_periods(age_keyed_dict=effort_cost[edu][health])[
                1
            ][-1]
            for period_idx, age in enumerate(age_values):
                if period_idx < len(period_range):
                    val = values[period_idx]
                else:
                    val = last_knot
                records.append((age, edu, health, val))
    df = pd.DataFrame(records, columns=["age", "education", "health", "value"])
    return df.set_index(["age", "education", "health"])["value"]


def create_adjustment_cost_envelope(*, adjustment_cost: Sequence[float]) -> pd.Series:
    """Build exponential adjustment cost envelope as a labeled Series (age)."""
    age_values = np.asarray(ages.values)
    t = np.arange(n_periods)
    values = np.maximum(adjustment_cost[0] * np.exp(adjustment_cost[1] * t), 0)
    return pd.Series(values, index=pd.Index(age_values, name="age"))


def _category_names(category_class: type[DataclassInstance]) -> tuple[str, ...]:
    """Return the category names of a `@categorical` class, in declaration order."""
    return tuple(f.name for f in dataclasses.fields(category_class))


EFFORT_FIELD_NAMES = np.array(_category_names(Effort))


def _build_type_distribution() -> pd.DataFrame:
    """Build initial type distribution as a DataFrame.

    Each row is one of 16 types (education x discount x productivity x health_type).
    Row ordering matches the file `init_distr_2b2t2h.txt`.

    """
    raw = np.loadtxt(_DATA_DIR / "init_distr_2b2t2h.txt", skiprows=1)
    index = pd.MultiIndex.from_product(
        [
            _category_names(Education),
            _category_names(DiscountType),
            _category_names(ProductivityType),
            _category_names(HealthType),
        ],
        names=["education", "discount_type", "productivity", "health_type"],
    )
    return pd.DataFrame(
        {
            "probability": np.asarray(jnp.diff(jnp.array(raw[:, 0]), prepend=0)),
            "health_threshold": raw[:, 1],
            "initial_effort": raw[:, 2],
        },
        index=index,
    ).reset_index()


def _compute_income_normalization(*, sigx: float) -> FloatND:
    r"""Mean of the multiplicative wage shock, $E[e^{\theta}] \cdot E[e^{z}]$.

    Dividing the deterministic profile by this makes the shock mean one, so that
    $\lambda_j(h, e)$ of eq. (18) is the *mean* wage profile rather than the
    profile of an agent with $\theta = z = 0$.

    $\theta$ is symmetric and equiprobable over $\pm 0.2898$, so
    $E[e^{\theta}] = \cosh(0.2898)$. `sigx` is the innovation *variance*
    $\sigma_\upsilon^2$ of the AR(1) (this is what `scaled_productivity_shock`
    assumes when it scales the unit-innovation chain by `sqrt(sigx)`), so
    $z$ is stationary normal with variance $\sigma_\upsilon^2 / (1 - \rho^2)$
    and $E[e^{z}] = \exp(\sigma_\upsilon^2 / (2(1 - \rho^2)))$.

    The authors' Fortran (`sub_main.f90:251-252`) instead reads `sigx` as a
    standard deviation *and* squares each correction twice, i.e. it uses
    $\exp(x^4/2)$ where $\exp(x^2/2)$ is meant. That yields 1.0037 instead of
    1.3966 — the shock mean is left essentially uncorrected. Reproduced here up
    to pylcm's commit history; corrected as of the paper-faithful pass.
    """
    log_theta = jnp.log(productivity_type_multiplier[1])
    stationary_variance = sigx / (1.0 - shock_persistence**2.0)
    return jnp.cosh(log_theta) * jnp.exp(stationary_variance / 2.0)


def _compute_pension_base(
    *, income_process: IncomeProcessParams, income_normalization: FloatND
) -> FloatND:
    """Compute base income at retirement age in good health, by education."""
    y1 = income_process["y1"]
    yt_s = income_process["yt_s"]
    yt_sq = income_process["yt_sq"]
    wagep = income_process["wagep"]
    period = float(retirement_period - 1)  # last working period
    health = 1.0  # good health
    pension_base = jnp.zeros(2)
    for edu_idx, edu_key in enumerate(["low", "high"]):
        yt = (
            y1[edu_key]
            * jnp.exp(yt_s[edu_key] * period + yt_sq[edu_key] * period**2.0)
            * (1.0 - wagep[edu_key] * (1.0 - health))
        )
        pension_base = pension_base.at[edu_idx].set(yt / income_normalization)
    return pension_base


@beartype(conf=SIMULATION_INPUT_CONF)
def create_inputs(
    *, seed: int | PRNGKey, n_simulation_agents: int, params: StructuralParams
) -> tuple[dict[str, UserParamsNode], pd.DataFrame]:
    """Build model params and initial conditions.

    The two-valued discount-factor grid (`mean ± std`) is exposed via
    `model_params["discount_factor_by_type"]`; the `discount_type` state picks
    the per-agent value at simulate time. Model-level parameters broadcast to
    each living regime that uses them.

    Returns:
        Tuple of (model_params, initial_conditions_df).

    """
    # Economy-wide constants. Kept inside `create_inputs` so the public
    # surface — including the DAG functions on the living regimes — has no
    # implicit dependency on module globals.
    avg_earnings_raw = 57706.57
    avg_earnings = avg_earnings_raw / wealth_normalization[1]
    min_consumption_share = 0.10
    min_consumption = min_consumption_share * avg_earnings
    gross_interest_rate = 1.04**2.0
    benefit_rate = 0.115
    labor_tax_rate = 0.128
    tax_scale = 1.0 - 0.321

    discount_factor_spec = params["discount_factor"]
    discount_factor_by_type = jnp.array(
        [
            discount_factor_spec["mean"] - discount_factor_spec["std"],
            discount_factor_spec["mean"] + discount_factor_spec["std"],
        ]
    )

    income_process = params["income_process"]
    income_norm = _compute_income_normalization(sigx=income_process["sigx"])

    model_params = {
        "gross_interest_rate": gross_interest_rate,
        "min_consumption": min_consumption,
        "tax_scale": tax_scale,
        "labor_tax_rate": labor_tax_rate,
        "avg_earnings": avg_earnings,
        "benefit_rate": benefit_rate,
        "work_disutility_grid": create_work_disutility_grid(
            work_disutility=params["work_disutility"],
            education_disutility_adjustment=params["education_disutility_adjustment"],
        ),
        "effort_elasticity": params["effort_elasticity"],
        "effort_cost_grid": create_effort_cost_grid(effort_cost=params["effort_cost"]),
        "utility_constant": params["utility_constant"],
        "health_consumption_penalty": params["health_consumption_penalty"],
        "y1": jnp.array([income_process["y1"]["low"], income_process["y1"]["high"]]),
        "yt_s": jnp.array(
            [income_process["yt_s"]["low"], income_process["yt_s"]["high"]]
        ),
        "yt_sq": jnp.array(
            [income_process["yt_sq"]["low"], income_process["yt_sq"]["high"]]
        ),
        "wagep": jnp.array(
            [income_process["wagep"]["low"], income_process["wagep"]["high"]]
        ),
        "income_normalization": income_norm,
        "pension_base": _compute_pension_base(
            income_process=income_process,
            income_normalization=income_norm,
        ),
        "pension_replacement_rate": params["pension_replacement_rate"],
        "adjustment_cost_envelope": create_adjustment_cost_envelope(
            adjustment_cost=params["adjustment_cost"],
        ),
        "productivity_shock_scale": jnp.sqrt(income_process["sigx"]),
        "discount_factor_by_type": discount_factor_by_type,
    }

    td = _build_type_distribution()
    # Split the root key ONCE and consume each child exactly once. Deriving
    # `type_indices` from `key` and then splitting that same `key` reuses a
    # consumed key, which JAX's key-reuse checker rejects: the type draw and the
    # three draws below are then not guaranteed independent. No bias was measured
    # at this calibration, but the guarantee is what the initial distribution
    # relies on, so it has to hold by construction rather than by luck.
    root_key, _ = create_simulation_key(seed=seed)
    type_key, health_key, adjustment_key, shock_key = jax.random.split(root_key, num=4)
    type_indices = np.asarray(
        jax.random.choice(
            type_key,
            jnp.arange(len(td)),
            (n_simulation_agents,),
            p=jnp.array(td["probability"].to_numpy()),
        )
    )

    health_draw = jax.random.uniform(health_key, (n_simulation_agents,))
    health_thresholds = np.asarray(td["health_threshold"])[type_indices]

    # Round the continuous initial habit to the NEAREST grid point. `searchsorted`
    # takes the first point at or above the target, biasing every agent's f_{-1}
    # upward by up to one grid interval (1/39). That bias is not harmless: the
    # non-adjuster moments key on `f_0 == f_{-1}`, and f_{-1} enters the health
    # logit with the larger of the two effort coefficients (lambda_2 = 0.734).
    grid = np.asarray(effort_grid)
    targets = np.asarray(td["initial_effort"])[type_indices]
    effort_codes = np.abs(grid[None, :] - targets[:, None]).argmin(axis=1)

    shock_gridpoints = prod_shock_grid.get_gridpoints()
    stationary_shock_dist = jax.lax.fori_loop(
        0,
        200,
        lambda _i, a: a @ prod_shock_grid.get_transition_probs().T,
        jnp.full(5, 1 / 5),
    )

    initial_conditions_df = pd.DataFrame(
        {
            "regime_name": "working",
            "age": ages.values[0],
            "wealth": np.zeros(n_simulation_agents),
            "health": np.where(health_draw > health_thresholds, "bad", "good"),
            "lagged_effort": EFFORT_FIELD_NAMES[effort_codes],
            "education": td["education"].to_numpy()[type_indices],
            "productivity": td["productivity"].to_numpy()[type_indices],
            "health_type": td["health_type"].to_numpy()[type_indices],
            "discount_type": td["discount_type"].to_numpy()[type_indices],
            "productivity_shock": np.asarray(
                shock_gridpoints[
                    jax.random.choice(
                        shock_key,
                        jnp.arange(5),
                        (n_simulation_agents,),
                        p=stationary_shock_dist,
                    )
                ]
            ),
            "adjustment_cost": np.asarray(
                jax.random.uniform(adjustment_key, (n_simulation_agents,))
            ),
        }
    )

    return model_params, initial_conditions_df


__all__ = [
    "DEAD_REGIME",
    "EFFORT_FIELD_NAMES",
    "MAHLER_YUM_MODEL",
    "RETIREMENT_REGIME",
    "START_PARAMS",
    "WORKING_REGIME",
    "DiscountType",
    "Education",
    "Effort",
    "Health",
    "HealthType",
    "LaborSupply",
    "ProductivityType",
    "RegimeId",
    "ages",
    "create_inputs",
    "n_periods",
    "prod_shock_grid",
    "retirement_age",
    "retirement_period",
    "wealth_normalization",
]
