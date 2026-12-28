"""Solving a model with an `AgeSpecializedFunction` reflects the per-age closure.

The driving end-to-end contract for period specialization: a function wrapped in
`AgeSpecializedFunction` is resolved to its concrete per-age closure at build
time. Binding
a bonus to `age` at build time must therefore produce the exact same value function
as the age-invariant baseline that reads pylcm's runtime `age` argument directly.
"""

from collections.abc import Callable, Mapping

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_almost_equal as aaae

from _lcm.simulation import initial_conditions
from _lcm.utils.logging import LogLevel
from lcm import (
    AgeGrid,
    AgeRange,
    CollectiveUtility,
    ConsumptionSavingsRegime,
    DeterministicTransition,
    DiscreteGrid,
    IrregSpacedGrid,
    LinSpacedGrid,
    LiquidMargin,
    Model,
    Phased,
    SimulationResult,
    Transition,
    categorical,
    fixed_transition,
    post_decision_lower_bound,
)
from lcm.condition import ref
from lcm.exceptions import (
    InvalidAdditionalTargetsError,
    InvalidInitialConditionsError,
)
from lcm.regime import ConstraintEntry, FunctionEntry
from lcm.regime import Regime as UserRegime
from lcm.solvers import DCEGM, LTMEnvelope
from lcm.transition import AgeSpecializedFunction
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    FunctionName,
    IntND,
    Period,
    RegimeName,
    ScalarInt,
    UserFunction,
)
from tests.conftest import DECIMAL_PRECISION


@categorical(ordered=True)
class Health:
    bad: ScalarInt
    good: ScalarInt


@categorical(ordered=False)
class RegimeId:
    working_life: ScalarInt
    dead: ScalarInt


def _next_regime(period: int) -> ScalarInt:
    # Transition to the terminal regime at the last working-life period (age 65).
    return jnp.where(period >= 4, RegimeId.dead, RegimeId.working_life)


def _unchanged_wealth(wealth: ContinuousState) -> ContinuousState:
    return wealth


def _next_wealth_with_bonus(
    *, wealth: ContinuousState, policy_bonus: float
) -> ContinuousState:
    return wealth + policy_bonus


def _utility_with_bonus(
    *, wealth: ContinuousState, health: DiscreteState, policy_bonus: float
) -> FloatND:
    return wealth + health + policy_bonus


def _utility_of_wealth(wealth: ContinuousState) -> FloatND:
    return wealth


def _dead_utility() -> float:
    return 0.0


def _bonus_of_runtime_age(age: float) -> float:
    """Return pylcm's runtime `age` as the policy bonus."""
    return age


def _age_signature(age: float) -> float:
    return age


def _is_under_thirty(age: float) -> bool:
    return age < 30.0


def _make_model(policy_bonus: UserFunction) -> Model:
    working_life = UserRegime(
        states={
            "wealth": LinSpacedGrid(start=0, stop=100, n_points=6),
            "health": DiscreteGrid(category_class=Health),
        },
        state_transitions={
            "wealth": _unchanged_wealth,
            "health": fixed_transition("health"),
        },
        functions={
            "utility": _utility_with_bonus,
            "policy_bonus": policy_bonus,
        },
    )
    dead = UserRegime(
        functions={"utility": _dead_utility},
    )
    return Model(
        regimes={"working_life": working_life, "dead": dead},
        ages=AgeGrid(start=25, inclusive_stop=75, step="10Y"),
        regime_id_class=RegimeId,
        initial_nodes={25: "working_life"},
        edges={
            "working_life": Transition(
                targets={
                    "working_life": AgeRange(exclusive_stop=65),
                    "dead": AgeRange(exclusive_stop=75),
                },
                law=DeterministicTransition(func=_next_regime),
            )
        },
    )


def _bonus_of_age(age: float) -> Callable[[], float]:
    """Return the age's concrete policy-bonus function (an additive constant)."""

    def policy_bonus() -> float:
        return float(age)

    return policy_bonus


def _make_next_state_model(policy_bonus: UserFunction) -> Model:
    """A model whose law of motion `next_wealth = wealth + policy_bonus` reads a fn."""
    working_life = UserRegime(
        states={"wealth": LinSpacedGrid(start=0, stop=2000, n_points=11)},
        state_transitions={
            "wealth": _next_wealth_with_bonus,
        },
        functions={"utility": _utility_of_wealth, "policy_bonus": policy_bonus},
    )
    dead = UserRegime(
        functions={"utility": _dead_utility},
    )
    return Model(
        regimes={"working_life": working_life, "dead": dead},
        ages=AgeGrid(start=25, inclusive_stop=75, step="10Y"),
        regime_id_class=RegimeId,
        initial_nodes={25: "working_life"},
        edges={
            "working_life": Transition(
                targets={
                    "working_life": AgeRange(exclusive_stop=65),
                    "dead": AgeRange(exclusive_stop=75),
                },
                law=DeterministicTransition(func=_next_regime),
            )
        },
    )


def test_age_specialized_next_state_matches_runtime_age_baseline() -> None:
    """A specialized function feeding `next_wealth` matches the runtime-`age` baseline.

    `next_wealth = wealth + policy_bonus` and `policy_bonus == age` both ways, so the
    simulated wealth trajectory is identical whether the bonus is bound per age at
    build time (through the periodized next-state) or read from pylcm's runtime `age`.
    """
    params = {"discount_factor": 0.95}
    initial_conditions = {
        "age": jnp.full(3, 25.0),
        "wealth": jnp.array([0.0, 100.0, 500.0]),
        "regime_id": jnp.full(3, RegimeId.working_life),
    }

    def _simulated_wealth(policy_bonus: UserFunction) -> np.ndarray:
        result = _make_next_state_model(policy_bonus).simulate(
            params=params,
            initial_conditions=initial_conditions,
            log_level="debug",
        )
        return result.to_dataframe()["wealth"].to_numpy()

    baseline = _simulated_wealth(_bonus_of_runtime_age)
    specialized = _simulated_wealth(
        AgeSpecializedFunction(build=_bonus_of_age, signature=_age_signature)
    )
    np.testing.assert_allclose(specialized, baseline, atol=1e-6)


def test_age_specialized_bonus_matches_runtime_age_baseline() -> None:
    """An `AgeSpecializedFunction` bonus bound to `age` equals the runtime baseline.

    Both regimes give `policy_bonus == age`: the baseline reads pylcm's runtime
    `age`; the specialized model binds it per period at build time. The two value
    functions must agree at every period and regime.
    """
    params = {"discount_factor": 0.95}
    baseline = (
        _make_model(_bonus_of_runtime_age)
        .solve(params=params, log_level="debug")
        .values
    )
    specialized = (
        _make_model(
            AgeSpecializedFunction(build=_bonus_of_age, signature=_age_signature)
        )
        .solve(params=params, log_level="debug")
        .values
    )

    assert baseline.keys() == specialized.keys()
    for period in baseline:
        for regime_name, V_arr in baseline[period].items():
            np.testing.assert_allclose(
                np.asarray(specialized[period][regime_name]),
                np.asarray(V_arr),
                atol=1e-6,
            )


def test_additional_target_depending_on_age_specialized_function_is_rejected() -> None:
    """`to_dataframe(additional_targets=[...])` rejects policy-specialized targets.

    Published simulation functions hold one representative-age closure, so a
    period-specific additional target that reads an `AgeSpecializedFunction` function
    (directly or through the DAG) would silently be computed under the wrong
    age's policy. It must raise instead.
    """
    model = _make_next_state_model(
        AgeSpecializedFunction(build=_bonus_of_age, signature=_age_signature)
    )
    result = model.simulate(
        params={"discount_factor": 0.95},
        initial_conditions={
            "age": jnp.full(3, 25.0),
            "wealth": jnp.array([0.0, 100.0, 500.0]),
            "regime_id": jnp.full(3, RegimeId.working_life),
        },
        log_level="debug",
    )

    with pytest.raises(InvalidAdditionalTargetsError, match="policy-specialized"):
        result.to_dataframe(additional_targets=["policy_bonus"])


@categorical(ordered=True)
class _Capital:
    c0: ScalarInt
    c1: ScalarInt
    c2: ScalarInt


@categorical(ordered=True)
class _Invest:
    no: ScalarInt
    yes: ScalarInt


def _f1_next_regime(period: Period) -> ScalarInt:
    return jnp.where(period >= 2, RegimeId.dead, RegimeId.working_life)


def _f1_next_capital(
    *, capital: DiscreteState, invest: DiscreteAction, boost: IntND
) -> DiscreteState:
    return jnp.clip(capital + invest * boost, 0, 2)


def _f1_utility(*, capital: DiscreteState, invest: DiscreteAction) -> FloatND:
    return capital * 1.0 - invest * 0.5


def _f1_boost_runtime(age: float) -> IntND:
    return jnp.where(age < 30.0, 0, 1)


def _f1_boost_of_age(age: float) -> Callable[[], IntND]:
    value = 0 if age < 30.0 else 1

    def boost() -> IntND:
        return jnp.asarray(value, dtype=jnp.int32)

    return boost


def _f1_make_model(boost: UserFunction) -> Model:
    working = UserRegime(
        states={"capital": DiscreteGrid(category_class=_Capital)},
        actions={"invest": DiscreteGrid(category_class=_Invest)},
        state_transitions={"capital": _f1_next_capital},
        functions={"utility": _f1_utility, "boost": boost},
    )
    dead = UserRegime(
        functions={"utility": _dead_utility},
    )
    return Model(
        regimes={"working_life": working, "dead": dead},
        ages=AgeGrid(start=25, inclusive_stop=55, step="10Y"),
        regime_id_class=RegimeId,
        initial_nodes={35: "working_life"},
        edges={
            "working_life": Transition(
                targets={"working_life": (25, 35), "dead": (25, 35, 45)},
                law=DeterministicTransition(func=_f1_next_regime),
            )
        },
    )


def test_simulation_continuation_resolves_age_specialized_helper_per_age() -> None:
    """The simulation continuation resolves an age-specialized helper at each
    period's own age, not at the regime's first active age.

    `next_capital = clip(capital + invest*boost, 0, 2)` reads `boost` (0 at age < 30,
    1 at age >= 30). Investing at age 35 raises next capital only under the correct
    age-35 boost, so the age-35 continuation (V at age 45) makes investing worth its
    cost -> invest. A pool frozen at the first active age (25, boost=0) would make
    investing useless -> a reversed no-invest argmax. The specialized model must match
    the runtime-`age` baseline, which never reads the frozen pool.
    """

    def _invest_at_age35(boost: UserFunction) -> str:
        result = _f1_make_model(boost).simulate(
            params={"discount_factor": 0.95},
            initial_conditions={
                "age": jnp.array([35.0]),
                "capital": jnp.array([0]),
                "regime_id": jnp.array([RegimeId.working_life]),
            },
            log_level="debug",
        )
        return str(result.to_dataframe()["invest"].to_numpy()[0])

    baseline = _invest_at_age35(_f1_boost_runtime)
    specialized = _invest_at_age35(
        AgeSpecializedFunction(build=_f1_boost_of_age, signature=_is_under_thirty)
    )
    assert baseline == "yes"
    assert specialized == baseline


def _utility_of_consumption(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _feasible_consumption(
    *, consumption: ContinuousAction, wealth: ContinuousState
) -> BoolND:
    return consumption <= wealth


def _next_wealth_spend(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption + 1.0


def _cap_of_age(age: float) -> Callable[..., BoolND]:
    """Return the age's concrete feasibility constraint (an `AgeSpecializedFunction`).

    `wealth_cap` is slack for every grid cell (age >= 60, wealth <= 100), so the
    feasible set is unchanged and the model solves; the point is only that a
    specialized *constraint* node exists in the target pool.
    """

    def wealth_cap(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
        return consumption <= wealth + age

    return wealth_cap


def _make_specialized_constraint_model(wealth_cap: UserFunction) -> Model:
    working_life = UserRegime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=8)},
        actions={"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        state_transitions={"wealth": _next_wealth_spend},
        constraints={
            "feasible_consumption": _feasible_consumption,
            "wealth_cap": wealth_cap,
        },
        functions={"utility": _utility_of_consumption},
    )
    dead = UserRegime(
        functions={"utility": _dead_utility},
    )
    return Model(
        regimes={"working_life": working_life, "dead": dead},
        ages=AgeGrid(start=25, inclusive_stop=75, step="10Y"),
        regime_id_class=RegimeId,
        initial_nodes={25: "working_life", 35: "working_life", 45: "working_life"},
        edges={
            "working_life": Transition(
                targets={
                    "working_life": AgeRange(exclusive_stop=65),
                    "dead": AgeRange(exclusive_stop=75),
                },
                law=DeterministicTransition(func=_next_regime),
            )
        },
    )


def _simulate_specialized_constraint_model() -> SimulationResult:
    model = _make_specialized_constraint_model(
        AgeSpecializedFunction(build=_cap_of_age, signature=_age_signature)
    )
    return model.simulate(
        params={"discount_factor": 0.95},
        initial_conditions={
            "age": jnp.full(3, 25.0),
            "wealth": jnp.array([10.0, 50.0, 100.0]),
            "regime_id": jnp.full(3, RegimeId.working_life),
        },
        log_level="debug",
    )


def test_additional_targets_all_rejects_age_specialized_constraint() -> None:
    """`additional_targets='all'` rejects a specialized constraint.

    `'all'` expands to every advertised target, which includes the specialized
    constraint; the guard must reject the batch rather than silently compute it at
    the wrong age's policy closure.
    """
    result = _simulate_specialized_constraint_model()
    with pytest.raises(InvalidAdditionalTargetsError, match="policy-specialized"):
        result.to_dataframe(additional_targets="all")


def _cap_falling_with_age(age: float) -> Callable[..., BoolND]:
    """Return the age's consumption cap, one unit of wealth tighter per year past 25.

    At 25 it coincides with `consumption <= wealth`; at 45 it demands twenty units
    of wealth beyond the consumption, so an agent's verdict depends on which
    age's closure judges it.
    """

    def wealth_cap(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
        return consumption <= wealth - (age - 25.0)

    return wealth_cap


def _simulate_with_falling_cap(
    *, ages: list[float], wealth: list[float], log_level: LogLevel
) -> SimulationResult:
    model = _make_specialized_constraint_model(
        AgeSpecializedFunction(build=_cap_falling_with_age, signature=_age_signature)
    )
    return model.simulate(
        params={"discount_factor": 0.95},
        initial_conditions={
            "age": jnp.array(ages),
            "wealth": jnp.array(wealth),
            "regime_id": jnp.full(len(ages), RegimeId.working_life),
        },
        log_level=log_level,
    )


@pytest.mark.parametrize("log_level", ["warning", "debug"])
def test_initial_feasibility_judges_a_late_starter_by_its_start_ages_constraint(
    log_level: LogLevel,
) -> None:
    """An agent at 45 with wealth 10 fails the initial feasibility check.

    The age-45 cap demands consumption at most -10, below every action node,
    while the age-25 cap would admit consumption up to 10. Rejection therefore
    shows the agent was judged by the constraint of its own start age.
    """
    with pytest.raises(
        InvalidInitialConditionsError, match="satisfies all constraints jointly"
    ):
        _simulate_with_falling_cap(ages=[45.0], wealth=[10.0], log_level=log_level)


def _cap_binding_at_age(age: float) -> Callable[..., BoolND]:
    """Return the age's concrete consumption cap, chosen to bind on the grid.

    The cap rises from the lowest action node at the first active age to the
    highest at the last, so the feasible set genuinely differs period by period
    rather than only being labelled per period.
    """
    cap = 1.0 + (age - 25.0) * 0.225

    def wealth_cap(consumption: ContinuousAction) -> BoolND:
        return consumption <= cap

    return wealth_cap


def _solve_with_cap(
    wealth_cap: UserFunction,
) -> Mapping[int, Mapping[RegimeName, FloatND]]:
    model = _make_specialized_constraint_model(wealth_cap)
    return model.solve(params={"discount_factor": 0.95}, log_level="off").values


def _solve_specialized() -> Mapping[int, Mapping[RegimeName, FloatND]]:
    return _solve_with_cap(
        AgeSpecializedFunction(build=_cap_binding_at_age, signature=_age_signature)
    )


def _last_active_period(solution: Mapping[int, Mapping[RegimeName, FloatND]]) -> int:
    """The last period in which the working-life regime is solved."""
    return max(
        period
        for period, regime_to_V in solution.items()
        if "working_life" in regime_to_V
    )


def _age_of_period(period: int) -> float:
    return 25.0 + 10.0 * period


def _last_period_value(
    solution: Mapping[int, Mapping[RegimeName, FloatND]],
) -> FloatND:
    period = _last_active_period(solution)
    return solution[period]["working_life"]


def test_the_final_period_is_solved_under_its_own_ages_constraint() -> None:
    """Each period is restricted by the constraint built for that period's age.

    The regime's last active period is the one period whose value depends on no
    other period's rule — its continuation is terminal — so it is where a
    period can be attributed to an age at all. Solving it under a uniform cap
    fixed at that same age must therefore reproduce the specialized solve
    exactly there. Both a specialization frozen at the first active age and one
    that permuted which period got which closure would put a different cap on
    this period, and neither raises: the model still solves, and the only trace
    is a value function restricted by the wrong rule.

    The attribution reaches that one period only. An earlier period's value
    also depends on every later period's cap, so no uniform-cap solve is a
    reference for it, and a permutation confined to the earlier periods would
    pass here.
    """
    specialized = _solve_specialized()
    last_age = _age_of_period(_last_active_period(specialized))
    uniform_at_that_age = _solve_with_cap(_cap_binding_at_age(last_age))

    aaae(
        _last_period_value(specialized),
        _last_period_value(uniform_at_that_age),
        decimal=DECIMAL_PRECISION,
    )


def _start_pool_partition(*, cohorts_route: bool) -> list[tuple[int, list[int]]]:
    """Return each start-pool group as (index of its period's pool, agents).

    Agents 7 and 9 start at 45, 2 and 5 at 25, and 4 at 35. Every start age
    resolves its own cap, so each start period has a pool of its own.
    """
    model = _make_specialized_constraint_model(
        AgeSpecializedFunction(build=_cap_falling_with_age, signature=_age_signature)
    )
    regime = model._regimes["working_life"]
    ages = np.full(10, 25.0)
    ages[[7, 9]] = 45.0
    ages[4] = 35.0
    agent_indices = (7, 2, 9, 4, 5)
    cohorts = (
        initial_conditions._InitialCohorts(
            indices=frozendict({"working_life": tuple(agent_indices)}),
            periods=tuple(int((age - 25.0) // 10.0) for age in ages),
        )
        if cohorts_route
        else None
    )
    views = initial_conditions._regime_views_by_start_pool(
        regime=regime,
        initial_states=frozendict({"age": jnp.asarray(ages)}),
        agent_indices=agent_indices,
        ages=model._time,
        cohorts=cohorts,
    )
    pools = regime.simulation.feasibility_pools_by_period
    return [
        (
            next(
                period
                for period, (functions, constraints) in pools.items()
                if view.simulation.functions is functions
                and view.simulation.constraints is constraints
            ),
            list(indices),
        )
        for view, indices in views
    ]


@pytest.mark.parametrize("cohorts_route", [False, True])
def test_regime_views_by_start_pool_groups_in_first_appearance_order(
    *,
    cohorts_route: bool,
) -> None:
    """Groups follow the first appearance of their start period among the agents,
    keep the agents' order within each group, and carry that period's pools."""
    assert _start_pool_partition(cohorts_route=cohorts_route) == [
        (2, [7, 9]),
        (0, [2, 5]),
        (1, [4]),
    ]


@categorical(ordered=False)
class _SaverRegimeId:
    alive: ScalarInt
    dead: ScalarInt


_LIQUID = LiquidMargin(
    state="wealth",
    action="consumption",
    resources="resources",
    post_decision_state="savings",
)

_HEALTH_GRIDS = {
    "category class": DiscreteGrid(category_class=Health),
    "values": DiscreteGrid(values=jnp.array([0.0, 0.2])),
}


def _log_utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _log_utility_with_health(
    *, consumption: ContinuousAction, health: DiscreteState
) -> FloatND:
    return (1.0 + health) * jnp.log(consumption)


def _resources(wealth: ContinuousState) -> FloatND:
    return wealth


def _savings(*, resources: FloatND, consumption: ContinuousAction) -> FloatND:
    return resources - consumption


def _next_wealth_from_savings(savings: FloatND) -> ContinuousState:
    return savings + 0.5


def _next_wealth_plus_one(savings: FloatND) -> ContinuousState:
    return savings + 1.0


def _bequest(wealth: ContinuousState) -> FloatND:
    return jnp.log(wealth)


def _saver_model(
    *,
    functions: Mapping[FunctionName, FunctionEntry],
    constraints: Mapping[FunctionName, ConstraintEntry] | None = None,
    bequest: FunctionEntry = _bequest,
    health: DiscreteGrid | None = None,
) -> Model:
    """A consumption-savings model alive at ages 0 and 1 and dead at age 2."""
    wealth = LinSpacedGrid(start=1, stop=5, n_points=9)
    return Model(
        regimes={
            "alive": UserRegime(
                states={"wealth": wealth},
                actions={"consumption": LinSpacedGrid(start=0.2, stop=0.8, n_points=7)},
                state_transitions={"wealth": _next_wealth_from_savings},
                functions={"resources": _resources, "savings": _savings, **functions},
                constraints=constraints or {},
            ),
            "dead": UserRegime(
                states={"wealth": wealth}, functions={"utility": bequest}
            ),
        },
        states={} if health is None else {"health": health},
        state_transitions={}
        if health is None
        else {"health": fixed_transition("health")},
        regime_id_class=_SaverRegimeId,
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        initial_nodes={0: "alive"},
        edges={"alive": {"alive": 0, "dead": 1}},
        fixed_params={"discount_factor": 0.95},
    )


def _assert_same_values_and_simulation(
    *, model: Model, reference: Model, health: FloatND | None = None
) -> None:
    """Both models have the same value functions and simulate the same panel."""
    values = model.solve(params={}, log_level="off").values
    reference_values = reference.solve(params={}, log_level="off").values
    assert values.keys() == reference_values.keys()
    for period, by_regime in reference_values.items():
        assert values[period].keys() == by_regime.keys()
        for regime_name, V_arr in by_regime.items():
            np.testing.assert_allclose(
                values[period][regime_name], V_arr, rtol=1e-5, atol=1e-6
            )

    initial_conditions = {
        "age": jnp.zeros(4),
        "wealth": jnp.array([1.0, 1.0, 1.5, 4.0]),
        "regime_id": jnp.full(4, _SaverRegimeId.alive),
        **({} if health is None else {"health": health}),
    }
    panel, reference_panel = (
        m.simulate(
            params={}, initial_conditions=initial_conditions, log_level="off"
        ).to_dataframe()
        for m in (model, reference)
    )
    pd.testing.assert_frame_equal(panel, reference_panel, rtol=1e-5, atol=1e-6)


def _utility_of_age(age: float) -> UserFunction:
    """Return the member's utility at `age`."""

    def utility(consumption: ContinuousAction) -> FloatND:
        return (1.0 + age) * jnp.log(consumption)

    return utility


def _weight_of_age(age: float) -> UserFunction:
    """Return the weight on log consumption at `age`."""

    def weight() -> FloatND:
        return jnp.asarray(1.0 + age)

    return weight


def _weighted_utility(*, consumption: ContinuousAction, weight: FloatND) -> FloatND:
    return weight * jnp.log(consumption)


@pytest.mark.parametrize("phased", [False, True])
def test_age_specialized_member_utility_matches_plain_reader(*, phased: bool) -> None:
    """A member's utility built per age equals a plain one that reads a helper."""

    def couple(first: UserFunction) -> CollectiveUtility:
        return CollectiveUtility(
            utilities={
                "f": Phased(solve=_log_utility, simulate=first) if phased else first,
                "m": _log_utility,
            },
            tie_order=("f", "m"),
        )

    bequest = CollectiveUtility(
        utilities={"f": _bequest, "m": _bequest}, tie_order=("f", "m")
    )
    _assert_same_values_and_simulation(
        model=_saver_model(
            functions={
                "utility": couple(
                    AgeSpecializedFunction(
                        build=_utility_of_age, signature=_age_signature
                    )
                )
            },
            bequest=bequest,
        ),
        reference=_saver_model(
            functions={
                "utility": couple(_weighted_utility),
                "weight": AgeSpecializedFunction(
                    build=_weight_of_age, signature=_age_signature
                ),
            },
            bequest=bequest,
        ),
    )


def _level_of_age(age: float) -> UserFunction:
    """Return the lowest savings at `age`."""

    def level() -> FloatND:
        return jnp.asarray(0.3 * (1.0 + age))

    return level


def _level_of_age_and_health(age: float) -> UserFunction:
    """Return the lowest savings at `age`, which health lowers."""

    def level(health: DiscreteState) -> FloatND:
        return 0.3 * (1.0 + age) - 0.1 * health

    return level


def _floor_at_level(level: FloatND) -> FloatND:
    return level


@pytest.mark.parametrize("build", [_level_of_age, _level_of_age_and_health])
@pytest.mark.parametrize("grid", list(_HEALTH_GRIDS))
def test_age_specialized_floor_beside_a_discrete_state_matches_plain_reader(
    *, grid: str, build: Callable[[float], UserFunction]
) -> None:
    """A lower bound built per age equals a plain one that reads a helper."""
    health = _HEALTH_GRIDS[grid]
    level = AgeSpecializedFunction(build=build, signature=_age_signature)

    def floor(lower: UserFunction) -> dict[FunctionName, ConstraintEntry]:
        return {"borrowing": post_decision_lower_bound(margin=_LIQUID, lower=lower)}

    _assert_same_values_and_simulation(
        model=_saver_model(
            functions={"utility": _log_utility_with_health},
            constraints=floor(level),
            health=health,
        ),
        reference=_saver_model(
            functions={"utility": _log_utility_with_health, "level": level},
            constraints=floor(_floor_at_level),
            health=health,
        ),
        health=(
            health.to_jax() if health.values is None else jnp.asarray(health.values)
        )[jnp.array([0, 1, 0, 1])],
    )


def _floor_of_health(health: DiscreteState) -> FloatND:
    return 0.3 + health


def _saves_floor_of_health(*, savings: FloatND, health: DiscreteState) -> BoolND:
    return savings >= 0.3 + health


def _floor_of_health_code(health_code: DiscreteState) -> FloatND:
    return 0.3 + 0.2 * health_code


def _saves_floor_of_health_code(
    *, savings: FloatND, health_code: DiscreteState
) -> BoolND:
    return savings >= 0.3 + 0.2 * health_code


@pytest.mark.parametrize(
    ("lower", "constraint"),
    [
        (_floor_of_health, _saves_floor_of_health),
        (_floor_of_health_code, _saves_floor_of_health_code),
    ],
)
def test_floor_reads_the_values_and_codes_of_a_value_grid(
    *, lower: UserFunction, constraint: UserFunction
) -> None:
    """A lower bound reading a value grid equals the constraint written by hand."""
    health = _HEALTH_GRIDS["values"]
    model, reference = (
        _saver_model(
            functions={"utility": _log_utility_with_health},
            constraints={"borrowing": entry},
            health=health,
        )
        for entry in (
            post_decision_lower_bound(margin=_LIQUID, lower=lower),
            constraint,
        )
    )
    _assert_same_values_and_simulation(
        model=model, reference=reference, health=jnp.array([0.0, 0.2, 0.0, 0.2])
    )


def _low_floor_of_health(health: DiscreteState) -> FloatND:
    return 0.35 + 0.2 * health


def _saves_low_floor_of_health(*, savings: FloatND, health: DiscreteState) -> BoolND:
    return savings >= 0.35 + 0.2 * health


@pytest.mark.parametrize("grid", list(_HEALTH_GRIDS))
def test_floor_of_a_couple_whose_member_utilities_are_adapted(*, grid: str) -> None:
    """A couple's lower bound equals the constraint written by hand.

    Finalization rewrites both the members' utilities, one of them built per age
    and the other a reader of health, and the bound.
    """
    health = _HEALTH_GRIDS[grid]
    specialized = AgeSpecializedFunction(
        build=_utility_of_age, signature=_age_signature
    )
    couple = CollectiveUtility(
        utilities={"f": specialized, "m": _log_utility_with_health},
        tie_order=("f", "m"),
    )
    model, reference = (
        _saver_model(
            functions={"utility": couple},
            constraints={"borrowing": entry},
            bequest=CollectiveUtility(
                utilities={"f": _bequest, "m": _bequest}, tie_order=("f", "m")
            ),
            health=health,
        )
        for entry in (
            post_decision_lower_bound(margin=_LIQUID, lower=_low_floor_of_health),
            _saves_low_floor_of_health,
        )
    )
    _assert_same_values_and_simulation(
        model=model,
        reference=reference,
        health=(
            health.to_jax() if health.values is None else jnp.asarray(health.values)
        )[jnp.array([0, 1, 0, 1])],
    )


def _utility_of_period(*, consumption: ContinuousAction, period: Period) -> FloatND:
    return (1.0 + period) * consumption


def _utility_of_period_at_age(age: float) -> UserFunction:  # noqa: ARG001
    return _utility_of_period


def _linear_utility(consumption: ContinuousAction) -> FloatND:
    return consumption


def _next_wealth_of_period(*, savings: FloatND, period: Period) -> ContinuousState:
    return 1.0 + 0.5 * savings * period


def _next_wealth_plain(savings: FloatND) -> ContinuousState:
    return 1.0 + 0.5 * savings


def _floor_of_period(period: Period) -> FloatND:
    return 0.25 + 0.5 * period


def _floor_of_period_at_age(age: float) -> UserFunction:  # noqa: ARG001
    return _floor_of_period


def _saves_floor_of_period(*, savings: FloatND, period: Period) -> BoolND:
    return savings >= 0.25 + 0.5 * period


def _saver_regimes(
    *,
    utility: FunctionEntry = _linear_utility,
    next_wealth: UserFunction = _next_wealth_plain,
    constraint: ConstraintEntry | None = None,
) -> frozendict[RegimeName, UserRegime]:
    wealth = LinSpacedGrid(start=1, stop=2, n_points=2)
    return frozendict(
        {
            "alive": UserRegime(
                states={"wealth": wealth},
                actions={
                    "consumption": LinSpacedGrid(start=0.25, stop=0.75, n_points=2)
                },
                state_transitions={"wealth": next_wealth},
                functions={
                    "utility": utility,
                    "resources": _resources,
                    "savings": _savings,
                },
                constraints={} if constraint is None else {"limit": constraint},
            ),
            "dead": UserRegime(
                states={"wealth": wealth}, functions={"utility": _resources}
            ),
        }
    )


def _bind_savers(
    *, regimes: Mapping[RegimeName, UserRegime], staged: bool = False
) -> Model:
    return Model(
        regimes=regimes,
        regime_id_class=_SaverRegimeId,
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        stages=(("finish", ("dead",)), ("spend", ("alive",))) if staged else None,
        initial_nodes={0: "alive"},
        edges={"alive": {"alive": 0, "dead": 1}},
        fixed_params={"discount_factor": 0.5},
    )


@pytest.mark.parametrize(
    "regimes",
    [
        _saver_regimes(utility=_utility_of_period),
        _saver_regimes(
            utility=AgeSpecializedFunction(
                build=_utility_of_period_at_age, signature=_age_signature
            )
        ),
        _saver_regimes(next_wealth=_next_wealth_of_period),
        _saver_regimes(constraint=_saves_floor_of_period),
        _saver_regimes(constraint=(ref("period") < 1) | (ref("savings") >= 0.75)),
        _saver_regimes(
            constraint=post_decision_lower_bound(margin=_LIQUID, lower=_floor_of_period)
        ),
        _saver_regimes(
            constraint=post_decision_lower_bound(
                margin=_LIQUID,
                lower=AgeSpecializedFunction(
                    build=_floor_of_period_at_age, signature=_age_signature
                ),
            )
        ),
    ],
    ids=[
        "function",
        "age-specialized function",
        "state law",
        "constraint",
        "condition",
        "lower bound",
        "age-specialized lower bound",
    ],
)
def test_regimes_of_a_staged_model_read_the_clock_of_the_model_they_enter(
    regimes: frozendict[RegimeName, UserRegime],
) -> None:
    """Regimes taken from a model with stages solve as the declared ones do.

    A model with two stages per period hands its functions half of its step. A model
    without stages that takes these regimes counts whole periods.
    """
    taken = _bind_savers(regimes=regimes, staged=True).user_regimes
    _assert_same_values_and_simulation(
        model=_bind_savers(regimes=taken), reference=_bind_savers(regimes=regimes)
    )


def _half_log_utility(consumption: ContinuousAction) -> FloatND:
    return 0.5 * jnp.log(consumption)


def _halved_after_age_zero(age: float) -> UserFunction:
    """Return the solved utility at age 0 and half of it later."""
    return _log_utility if age == 0 else _half_log_utility


@pytest.mark.parametrize("of_member", [False, True])
def test_simulated_utility_that_differs_at_a_later_age_only_is_used_there(
    *, of_member: bool
) -> None:
    """Agents maximize their own utility at an age at which it departs from the solve.

    With `a * log(c) + 0.5 * (5 - c)`, the best consumption out of 4 is `2 * a`: 2 at
    age 0 with `a = 1`, and 1 at age 1 with `a = 0.5`. Both are grid points.
    """
    utility = Phased(
        solve=_log_utility,
        simulate=AgeSpecializedFunction(
            build=_halved_after_age_zero, signature=_age_signature
        ),
    )
    model = Model(
        regimes={
            "alive": ConsumptionSavingsRegime(
                liquid=_LIQUID,
                solver=DCEGM(
                    savings_grid=IrregSpacedGrid(points=np.arange(25) / 4.0),
                    envelope=LTMEnvelope(),
                ),
                states={"wealth": LinSpacedGrid(start=1, stop=6, n_points=21)},
                actions={"consumption": IrregSpacedGrid(points=np.arange(1, 9) / 2.0)},
                functions={
                    "resources": _resources,
                    "savings": _savings,
                    "utility": CollectiveUtility(utilities={"f": utility})
                    if of_member
                    else utility,
                },
                state_transitions={"wealth": _next_wealth_plus_one},
            ),
            "dead": UserRegime(
                states={"wealth": LinSpacedGrid(start=1, stop=7, n_points=25)},
                functions={
                    "utility": CollectiveUtility(utilities={"f": _resources})
                    if of_member
                    else _resources
                },
            ),
        },
        regime_id_class=_SaverRegimeId,
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        initial_nodes={0: "alive", 1: "alive"},
        edges={"alive": {"dead": (0, 1)}},
        fixed_params={"discount_factor": 0.5},
    )
    panel = model.simulate(
        params={},
        initial_conditions={
            "age": jnp.array([0.0, 1.0]),
            "wealth": jnp.array([4.0, 4.0]),
            "regime_id": jnp.full(2, _SaverRegimeId.alive),
        },
        log_level="off",
    ).to_dataframe()
    alive = panel.query("regime_name == 'alive'").sort_values("age")
    np.testing.assert_array_equal(alive["consumption"], [2.0, 1.0])
