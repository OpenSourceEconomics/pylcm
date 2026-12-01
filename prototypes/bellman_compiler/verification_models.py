"""Small GridSearch models that exercise the building blocks no example model uses.

Each entry is `(name, model, params, exercises)`; `exercises` maps a regime to the
registry blocks it uses that `coverage.blocks_used` cannot see from the declarations
(decorators that return plain functions, helper functions, edge-target declarations).
"""

import dataclasses

import jax
import jax.numpy as jnp

import lcm
from lcm import (
    AgeGrid,
    DiscreteGrid,
    GridBreakpoint,
    LinSpacedGrid,
    Model,
    NormalMixtureIIDProcess,
    PiecewiseLinSpacedGrid,
    PiecewiseLogSpacedGrid,
    Regime,
    TauchenNormalMixtureAR1Process,
    Transition,
    categorical,
)
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteState,
    FloatND,
    ScalarInt,
)


@categorical(ordered=False)
class RegimeId:
    alive: ScalarInt
    dead: ScalarInt


@categorical(ordered=True)
class Health:
    bad: ScalarInt
    good: ScalarInt


AGES = AgeGrid(start=0, inclusive_stop=3, step="Y")  # periods 0..3
ALIVE_EDGES = {"alive": {"alive": (0, 1), "dead": (2,)}}


def _utility(*, consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _dead_utility() -> FloatND:
    return jnp.asarray(0.0)


def _constraint(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
    return consumption <= wealth


DEAD = Regime(functions={"utility": _dead_utility})
CONSUMPTION = LinSpacedGrid(start=0.5, stop=10.0, n_points=12)


def _model(alive: Regime, *, edges=None, ages=AGES, **kw) -> Model:
    return Model(
        regimes={"alive": alive, "dead": DEAD},
        ages=ages,
        regime_id_class=RegimeId,
        initial_nodes={ages.exact_values[0]: "alive"},
        edges=edges if edges is not None else ALIVE_EDGES,
        **kw,
    )


# --------------------------------------------------------------------------- grids


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction, interest_rate: float
) -> ContinuousState:
    return (1 + interest_rate) * (wealth - consumption) + 1.0


def piecewise_grid_model(kind: str):
    grid_cls = PiecewiseLinSpacedGrid if kind == "lin" else PiecewiseLogSpacedGrid
    grid = grid_cls(
        start=1.0,
        stop=10.0,
        breakpoints=(GridBreakpoint(value=4.0),),
        points_per_segment=(5, 6),
    )
    alive = Regime(
        states={"wealth": grid},
        state_transitions={"wealth": _next_wealth},
        actions={"consumption": CONSUMPTION},
        functions={"utility": _utility},
        constraints={"c": _constraint},
    )
    return _model(alive), {
        "discount_factor": 0.95,
        "alive": {"next_wealth": {"interest_rate": 0.03}},
    }


# --------------------------------------------------------------------------- processes


def _next_wealth_income(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    income: ContinuousState,
    interest_rate: float,
) -> ContinuousState:
    return (1 + interest_rate) * (wealth - consumption) + jnp.exp(income)


def mixture_process_model(kind: str):
    if kind == "iid":
        income = NormalMixtureIIDProcess(
            n_points=5, n_std=3.0, p1=0.9, mu1=0.0, sigma1=0.1, mu2=-0.5, sigma2=0.3
        )
    else:
        income = TauchenNormalMixtureAR1Process(
            n_points=5,
            rho=0.9,
            mu=0.0,
            n_std=3.0,
            p1=0.7,
            mu1=0.0,
            sigma1=0.2,
            mu2=0.1,
            sigma2=0.3,
        )
    alive = Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8),
            "income": income,
        },
        state_transitions={"wealth": _next_wealth_income},
        actions={"consumption": CONSUMPTION},
        functions={"utility": _utility},
        constraints={"c": _constraint},
    )
    return _model(alive), {
        "discount_factor": 0.95,
        "alive": {"next_wealth": {"interest_rate": 0.03}},
    }


# --------------------------------------------------------------------------- time


@lcm.time_varying_params("wage")
def _wage_income(*, wage: FloatND) -> FloatND:
    return wage


def _next_wealth_wage(
    *, wealth: ContinuousState, consumption: ContinuousAction, wage_income: FloatND
) -> ContinuousState:
    return 1.03 * (wealth - consumption) + wage_income


def _alive_with_wage() -> Regime:
    return Regime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8)},
        state_transitions={"wealth": _next_wealth_wage},
        actions={"consumption": CONSUMPTION},
        functions={"utility": _utility, "wage_income": _wage_income},
        constraints={"c": _constraint},
    )


def _wage_params(*, ages: bool = False):
    label = {"ages": (0, 1, 2)} if ages else {"periods": (0, 1, 2)}
    return {
        "discount_factor": 0.95,
        "wage": lcm.TimeVarying(values=jnp.array([1.0, 1.5, 0.5]), **label),
    }


def temporal_model(edges: str):
    """Time-varying parameters, with the alive -> dead edges declared one of four ways."""
    if edges == "periods":
        e = {
            "alive": {
                "alive": lcm.Periods(values=(0, 1)),
                "dead": lcm.Periods(values=(2,)),
            }
        }
        return Model(
            regimes={"alive": _alive_with_wage(), "dead": DEAD},
            n_periods=4,
            regime_id_class=RegimeId,
            initial_nodes=lcm.InitialNodes(by_period={0: "alive"}),
            edges=e,
        ), _wage_params()
    if edges == "period_range":
        e = {
            "alive": {
                "alive": lcm.PeriodRange(start=0, exclusive_stop=2),
                "dead": lcm.PeriodRange(start=2, exclusive_stop=3),
            }
        }
        return Model(
            regimes={"alive": _alive_with_wage(), "dead": DEAD},
            n_periods=4,
            regime_id_class=RegimeId,
            initial_nodes=lcm.InitialNodes(by_period={0: "alive"}),
            edges=e,
        ), _wage_params()
    if edges == "age_range":
        e = {
            "alive": {
                "alive": lcm.AgeRange(start=0, exclusive_stop=2),
                "dead": lcm.AgeRange(start=2, exclusive_stop=3),
            }
        }
        return _model(_alive_with_wage(), edges=e), _wage_params(ages=True)
    if edges == "by_period":
        e = {
            "alive": Transition(
                law=lcm.ByPeriod(cases={0: "alive", 1: "alive", 2: "dead"})
            )
        }
        return Model(
            regimes={"alive": _alive_with_wage(), "dead": DEAD},
            n_periods=4,
            regime_id_class=RegimeId,
            initial_nodes=lcm.InitialNodes(by_period={0: "alive"}),
            edges=e,
        ), _wage_params()
    raise ValueError(edges)


# --------------------------------------------------------------------------- functions


@lcm.piecewise_affine(
    output="tax",
    variable="liquid",
    breakpoints=(lcm.affine_breakpoint(threshold="bracket"),),
)
def _tax(*, liquid: ContinuousState, rate: float, bracket: float) -> FloatND:
    return rate * jnp.maximum(liquid - bracket, 0.0)


@lcm.smooth_helper
def _floor(*, cash_on_hand: FloatND) -> FloatND:
    return jnp.maximum(cash_on_hand, 0.1)


def _resources(*, floored: FloatND, tax: FloatND) -> FloatND:
    return floored - tax


def _utility_liquid(*, consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _constraint_resources(
    *, consumption: ContinuousAction, resources: FloatND
) -> BoolND:
    return consumption <= resources


def _income() -> FloatND:
    return jnp.asarray(1.0)


@lcm.stochastic_transition()
def _next_health(*, health: DiscreteState, effort_probs: FloatND) -> FloatND:
    return effort_probs[health]


@lcm.deterministic_transition()
def _next_flag(*, flag: DiscreteState) -> DiscreteState:
    return flag


def _savings(*, resources: FloatND, consumption: ContinuousAction) -> FloatND:
    return resources - consumption


def function_model(law: str):
    """Decorated DAG functions, pylcm's helper functions and decorated laws."""
    functions = {
        "utility": _utility_liquid,
        "tax": _tax,
        "floored": _floor,
        "cash_on_hand": lcm.cash_on_hand_with_subsidy,
        "resources": _resources,
        "income": _income,
    }
    actions = {"consumption": CONSUMPTION}
    if law == "resources":
        liquid_law = lcm.liquid_law_from_resources
    else:
        liquid_law = lcm.liquid_law_from_savings
        functions["savings"] = _savings
    alive = Regime(
        states={
            "liquid": LinSpacedGrid(start=1.0, stop=10.0, n_points=8),
            "health": DiscreteGrid(category_class=Health),
            "flag": DiscreteGrid(category_class=Health),
        },
        state_transitions={
            "liquid": liquid_law,
            "health": _next_health,
            "flag": _next_flag,
        },
        actions=actions,
        functions=functions,
        constraints={"c": _constraint_resources},
    )
    params = {
        "discount_factor": 0.95,
        "alive": {
            "tax": {"rate": 0.2, "bracket": 5.0},
            "cash_on_hand": {"subsidy": 0.3},
            "next_liquid": {"return_liquid": 0.03},
            "next_health": {"effort_probs": jnp.array([[0.7, 0.3], [0.2, 0.8]])},
        },
    }
    return _model(alive), params


# --------------------------------------------------------------------------- group A


def _next_wealth_double(
    *, wealth: ContinuousState, consumption: ContinuousAction, interest_rate: float
) -> ContinuousState:
    return 2.0 * (wealth - consumption)


def phased_model():
    alive = Regime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8)},
        state_transitions={
            "wealth": lcm.Phased(solve=_next_wealth, simulate=_next_wealth_double)
        },
        actions={"consumption": CONSUMPTION},
        functions={"utility": _utility},
        constraints={"c": _constraint},
    )
    return _model(alive), {
        "discount_factor": 0.95,
        "alive": {"next_wealth": {"interest_rate": 0.03}},
    }


def off_grid_model(mode: str):
    alive = Regime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=6.0, n_points=6, off_grid=mode)
        },
        state_transitions={"wealth": _next_wealth},
        actions={"consumption": CONSUMPTION},
        functions={"utility": _utility},
        constraints={"c": _constraint},
    )
    return _model(alive), {
        "discount_factor": 0.95,
        "alive": {"next_wealth": {"interest_rate": 0.03}},
    }


def runtime_points_model():
    """A wealth grid whose points come from the parameters (`IrregSpacedGrid(n_points)`).

    The regime reads its own next-period wealth, so the continuation is interpolated on a
    grid that is only known at solve time.
    """
    alive = Regime(
        states={"wealth": lcm.IrregSpacedGrid(n_points=6)},
        state_transitions={"wealth": _next_wealth},
        actions={"consumption": CONSUMPTION},
        functions={"utility": _utility},
        constraints={"c": _constraint},
    )
    points = jnp.asarray([1.0, 1.5, 2.5, 3.5, 5.0, 7.0])
    return _model(alive), {
        "discount_factor": 0.95,
        "alive": {"next_wealth": {"interest_rate": 0.03}, "wealth": {"points": points}},
    }


def _bonus_at(period: int):
    def bonus() -> FloatND:
        return jnp.asarray(0.5 * period)

    return bonus


def _next_wealth_bonus(
    *, wealth: ContinuousState, consumption: ContinuousAction, bonus: FloatND
) -> ContinuousState:
    return 1.03 * (wealth - consumption) + 1.0 + bonus


def specialized_model(kind: str):
    """Wealth bounds and a bonus that change over time (age- or period-specialized)."""

    def wealth_at(c):
        return LinSpacedGrid(start=1.0, stop=8.0 + 2.0 * float(c), n_points=8)

    if kind == "age":
        grid = lcm.AgeSpecializedGrid(build=wealth_at, signature=None)
        bonus = lcm.AgeSpecializedFunction(
            build=lambda age: _bonus_at(int(age)), signature=lambda age: age
        )
    else:
        grid = lcm.PeriodSpecializedGrid(build=wealth_at, signature=None)
        bonus = lcm.PeriodSpecializedFunction(build=_bonus_at, signature=int)
    alive = Regime(
        states={"wealth": grid},
        state_transitions={"wealth": _next_wealth_bonus},
        actions={"consumption": CONSUMPTION},
        functions={"utility": _utility, "bonus": bonus},
        constraints={"c": _constraint},
    )
    if kind == "age":
        return _model(alive), {"discount_factor": 0.95}
    return Model(
        regimes={"alive": alive, "dead": DEAD},
        n_periods=4,
        regime_id_class=RegimeId,
        initial_nodes=lcm.InitialNodes(by_period={0: "alive"}),
        edges={
            "alive": {
                "alive": lcm.Periods(values=(0, 1)),
                "dead": lcm.Periods(values=(2,)),
            }
        },
    ), {"discount_factor": 0.95}


# --------------------------------------------------------------------------- group B


@categorical(ordered=True)
class Windfall:
    none: ScalarInt
    some: ScalarInt


def _next_wealth_shock(
    *, wealth: ContinuousState, consumption: ContinuousAction, income: ContinuousState
) -> ContinuousState:
    return 1.03 * (wealth - consumption) + jnp.exp(income)


def _next_wealth_two(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    income: ContinuousState,
    gift: ContinuousState,
) -> ContinuousState:
    return 1.03 * (wealth - consumption) + jnp.exp(income) + gift


def _next_wealth_windfall(
    *, wealth: ContinuousState, consumption: ContinuousAction, windfall: DiscreteState
) -> ContinuousState:
    return (
        1.03 * (wealth - consumption)
        + 1.0
        + jnp.where(windfall == Windfall.some, 1.0, 0.0)
    )


def shock_model(variant: str):
    """Current-period shocks: one law and node rule per variant."""
    from lcm import shocks as S

    group, law = {
        "lognormal": (
            S.ShockGroup(
                shocks={"income": S.LogNormal(mu=-1.0, sigma=0.3)},
                nodes=S.Product(income=S.EqualSpaced(n=5, n_std=3.0)),
            ),
            _next_wealth_shock,
        ),
        "uniform": (
            S.ShockGroup(
                shocks={"income": S.Uniform(start=-0.5, stop=0.5)},
                nodes=S.Product(income=S.EqualSpacedUniform(n=5)),
            ),
            _next_wealth_shock,
        ),
        "mixture": (
            S.ShockGroup(
                shocks={
                    "income": S.NormalMixture(
                        p1=0.8, mu1=0.0, sigma1=0.2, mu2=-0.5, sigma2=0.4
                    )
                },
                nodes=S.MonteCarlo(n=8, seed=0),
            ),
            _next_wealth_shock,
        ),
        "qmc": (
            S.ShockGroup(
                shocks={"income": S.Normal(mu=0.0, sigma=0.3)},
                nodes=S.QuasiMonteCarlo(n=8, seed=0),
            ),
            _next_wealth_shock,
        ),
        "two": (
            S.ShockGroup(
                shocks={
                    "income": S.Normal(mu=0.0, sigma=0.3),
                    "gift": S.Uniform(start=0.0, stop=1.0),
                },
                nodes=S.Product(
                    income=S.GaussHermite(n=4), gift=S.EqualSpacedUniform(n=3)
                ),
            ),
            _next_wealth_two,
        ),
        "user": (
            S.ShockGroup(
                shocks={"income": S.Normal(mu=0.0, sigma=0.3)},
                nodes=S.UserNodes(
                    nodes=jnp.array([[-1.0], [0.0], [1.0]]),
                    weights=jnp.array([0.25, 0.5, 0.25]),
                ),
            ),
            _next_wealth_shock,
        ),
        "discrete": (
            S.ShockGroup(
                shocks={
                    "windfall": S.Discrete(
                        categories=Windfall, probs=jnp.array([0.7, 0.3])
                    )
                }
            ),
            _next_wealth_windfall,
        ),
    }[variant]
    alive = Regime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8)},
        state_transitions={"wealth": law},
        actions={"consumption": CONSUMPTION},
        functions={"utility": _utility},
        constraints={"c": _constraint},
        shocks=("risk",),
    )
    return _model(alive, shocks={"risk": group}), {"discount_factor": 0.95}


# --------------------------------------------------------------------------- certainty equivalents


def _cara(value, cara):
    return -jnp.exp(-cara * value)


def _cara_inverse(value, cara):
    return -jnp.log(-value) / cara


@dataclasses.dataclass(frozen=True)
class EntropicRisk(lcm.CertaintyEquivalent):
    """A user's own certainty equivalent: -log(E[exp(-theta V')]) / theta."""

    @property
    def param_names(self) -> frozenset[str]:
        return frozenset({"theta"})

    def aggregate(self, *, values, weights, params):
        theta = params["theta"]
        lse = jax.scipy.special.logsumexp(-theta * values, b=weights, axis=-1)
        return -(lse - jnp.log(jnp.sum(weights, axis=-1))) / theta

    def aggregate_scaled(self, *, values, coefficients, shifts, params):
        weights = jnp.ldexp(coefficients, -jnp.asarray(shifts))
        return self.aggregate(values=values, weights=weights, params=params)


def certainty_equivalent_model(kind: str):
    """The Epstein-Zin example with a QuasiArithmeticMean (CARA) or a user's own CE."""
    from lcm_examples import epstein_zin

    if kind == "cara":
        ce = lcm.QuasiArithmeticMean(transform=_cara, inverse=_cara_inverse)
        ce_params = {"cara": 0.7}
    else:
        ce = EntropicRisk()
        ce_params = {"theta": 1.5}
    params = epstein_zin.get_params(
        risk_aversion=None, health_cost=0.3, income=1.0, bequest_scale=0.5
    )
    params["alive"]["certainty_equivalent"] = ce_params
    return epstein_zin.get_model(certainty_equivalent=ce), params


def models():
    """(name, model, params, exercises) for every verification model."""
    m, p = certainty_equivalent_model("cara")
    yield "epstein_zin (QuasiArithmeticMean, CARA)", m, p, {}
    m, p = certainty_equivalent_model("entropic")
    yield "epstein_zin (user CertaintyEquivalent, entropic)", m, p, {}
    for kind in ("lin", "log"):
        m, p = piecewise_grid_model(kind)
        yield f"piecewise {kind} grid", m, p, {}
    for kind in ("iid", "ar1"):
        m, p = mixture_process_model(kind)
        yield f"normal mixture ({kind})", m, p, {}
    for edges, block in (
        ("periods", "Periods"),
        ("period_range", "PeriodRange"),
        ("age_range", "AgeRange"),
        ("by_period", "ByPeriod"),
    ):
        m, p = temporal_model(edges)
        yield (
            f"time-varying wage, {edges} edges",
            m,
            p,
            {"alive": {block, "TimeVarying", "time_varying_params"}},
        )
    m, p = phased_model()
    yield "Phased law", m, p, {}
    for mode in ("clip_lookup", "clip_state"):
        m, p = off_grid_model(mode)
        yield f"off_grid={mode}", m, p, {}
    m, p = runtime_points_model()
    yield "grid points from the parameters", m, p, {}
    for kind, fn in (
        ("age", "AgeSpecializedFunction"),
        ("period", "PeriodSpecializedFunction"),
    ):
        m, p = specialized_model(kind)
        yield f"{kind}-specialized grid and function", m, p, {"alive": {fn}}
    for variant in (
        "lognormal",
        "uniform",
        "mixture",
        "qmc",
        "two",
        "user",
        "discrete",
    ):
        m, p = shock_model(variant)
        yield f"current shocks ({variant})", m, p, {}
    for law, helper in (
        ("resources", "liquid_law_from_resources"),
        ("savings", "liquid_law_from_savings"),
    ):
        m, p = function_model(law)
        yield (
            f"decorated functions, {helper}",
            m,
            p,
            {
                "alive": {
                    helper,
                    "piecewise_affine",
                    "affine_breakpoint",
                    "smooth_helper",
                    "cash_on_hand_with_subsidy",
                    "deterministic_transition",
                    "stochastic_transition",
                }
            },
        )
