"""`GridSearch(action_refinement_steps=n)` chooses between the action grid's points.

The reference values are closed forms. Where the next state's value is linear, reading
it between grid points is exact, so a choice on the refined grid has to reproduce the
closed form to rounding, whereas the choice on the grid is off by the grid's spacing.
"""

import functools
import re
from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import lcm_examples.collective_household as household
from _lcm.regime_building import Q_and_F
from _lcm.regime_building.lottery_contraction import LotteryContraction
from _lcm.typing import PytreeValue
from lcm import (
    AgeGrid,
    CollectiveUtility,
    Decoupled,
    DiscreteGrid,
    ExecutionConfig,
    LinSpacedGrid,
    Model,
    Regime,
    StochasticTransition,
    categorical,
)
from lcm.exceptions import (
    ExecutionPlanningError,
    ModelInitializationError,
    NoFeasibleActionError,
)
from lcm.shocks import GaussHermite, Normal, Product, ShockGroup, ShockName
from lcm.solvers import FactoredGridSearch, GridSearch
from lcm.taste_shocks import ExtremeValueTasteShocks
from lcm.typing import (
    ActionName,
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    Intermediate,
    RegimeName,
    ScalarInt,
    UserParams,
)
from tests import conftest

# Enough halvings to reach the working precision from any grid used here.
_STEPS = 40
_REFINED = GridSearch(action_refinement_steps=_STEPS)

_BETA = 0.9
_GROSS_RETURN = 1.05
_SLOPE = 0.4
_WEALTH = LinSpacedGrid(start=1.0, stop=9.0, n_points=9)
_SPENDING = LinSpacedGrid(start=0.5, stop=9.0, n_points=18)


@categorical(ordered=False)
class _RegimeId:
    now: ScalarInt
    later: ScalarInt


@categorical(ordered=False)
class _Work:
    no: ScalarInt
    yes: ScalarInt


def _smooth_argmax_tolerance() -> float:
    # A smooth objective is flat at its maximum, so the working precision locates
    # the maximum only to about the square root of machine epsilon.
    return 1e-6 if conftest.X64_ENABLED else 5e-3


def _assert_values_agree(*, got: jax.Array, expected: np.ndarray) -> None:
    # Values here are of order one and pass through zero.
    np.testing.assert_allclose(
        got, expected, rtol=0, atol=10 * 10.0**-conftest.DECIMAL_PRECISION
    )


def _two_period_model(
    *,
    now: Regime,
    later: Regime,
    shocks: Mapping[ShockName, ShockGroup] | None = None,
    execution_config: ExecutionConfig | None = None,
) -> Model:
    return Model(
        regimes={"now": now, "later": later},
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "now"},
        edges={"now": {"later": 0}},
        shocks=shocks or {},
        execution_config=execution_config or ExecutionConfig(),
    )


# --- Consumption and saving without risk -------------------------------------


def _log_utility(*, consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return _GROSS_RETURN * (wealth - consumption)


def _affordable(*, wealth: ContinuousState, consumption: ContinuousAction) -> BoolND:
    return consumption <= wealth


def _linear_utility(*, wealth: ContinuousState) -> FloatND:
    return _SLOPE * wealth


_LATER = Regime(states={"wealth": _WEALTH}, functions={"utility": _linear_utility})


def _saver(solver: GridSearch) -> Regime:
    return Regime(
        states={"wealth": _WEALTH},
        state_transitions={"wealth": _next_wealth},
        actions={"consumption": _SPENDING},
        constraints={"affordable": _affordable},
        functions={"utility": _log_utility},
        solver=solver,
    )


def _saver_closed_form(wealth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Consumption and value of `max log(c) + beta * slope * R * (w - c)`, `c <= w`."""
    price = _BETA * _SLOPE * _GROSS_RETURN
    consumption = np.minimum(wealth, 1 / price)
    return consumption, np.log(consumption) + price * (wealth - consumption)


_PARAMS: UserParams = {"discount_factor": _BETA}


def test_refined_solve_attains_the_closed_form_value() -> None:
    """The constraint binds below 1 / price = 2.65 and is slack above."""
    model = _two_period_model(now=_saver(_REFINED), later=_LATER)
    value = model.solve(params=_PARAMS, log_level="off").values[0]["now"]
    _, expected = _saver_closed_form(np.asarray(_WEALTH.to_jax()))
    _assert_values_agree(got=value[..., 0], expected=expected)


def test_the_grid_alone_misses_the_closed_form_value() -> None:
    """The control: without refinement the same model is off by the grid's spacing."""
    model = _two_period_model(now=_saver(GridSearch()), later=_LATER)
    value = model.solve(params=_PARAMS, log_level="off").values[0]["now"]
    _, expected = _saver_closed_form(np.asarray(_WEALTH.to_jax()))
    assert np.max(np.abs(np.asarray(value[..., 0]) - expected)) > 1e-3


def test_refined_lookup_attains_the_closed_form_action_off_the_grid() -> None:
    """At wealth 1.7 and 2.4 the constraint binds between two grid points."""
    model = _two_period_model(now=_saver(_REFINED), later=_LATER)
    solution = model.solve(params=_PARAMS, log_level="off")
    wealth = np.array([1.7, 2.4, 3.1, 6.6])
    got = model.lookup_policy(
        params=_PARAMS,
        solution=solution,
        period=0,
        regime_name="now",
        states={"wealth": jnp.asarray(wealth)},
    )
    consumption, value = _saver_closed_form(wealth)
    assert got.actions is not None
    np.testing.assert_allclose(
        got.actions["consumption"], consumption, rtol=_smooth_argmax_tolerance()
    )
    _assert_values_agree(got=got.value[..., 0], expected=value)
    assert np.all(
        np.asarray(got.actions["consumption"]) <= np.asarray(jnp.asarray(wealth))
    )


def test_refined_solve_agrees_with_a_much_finer_action_grid() -> None:
    """2**14 times as many grid points come close to 14 halvings of the grid."""
    refined = _two_period_model(
        now=_saver(GridSearch(action_refinement_steps=8)), later=_LATER
    )
    n_fine = (_SPENDING.n_points - 1) * 2**8 + 1
    fine = _two_period_model(
        now=_saver(GridSearch()).replace(
            actions={"consumption": LinSpacedGrid(start=0.5, stop=9.0, n_points=n_fine)}
        ),
        later=_LATER,
    )
    got, expected = (
        model.solve(params=_PARAMS, log_level="off").values[0]["now"]
        for model in (refined, fine)
    )
    # Halving the bracket keeps to the fine grid's points, and the objective has one
    # peak, so both searches end at the same point.
    _assert_values_agree(got=got, expected=np.asarray(expected))


# --- A draw summed once per call ------------------------------------------------


@categorical(ordered=False)
class _Health:
    bad: ScalarInt
    good: ScalarInt


_HEALTH_LAW = np.array([[0.7, 0.3], [0.2, 0.8]])


def _next_health(*, health: DiscreteState) -> FloatND:
    return jnp.asarray(_HEALTH_LAW)[health]


def _utility_of_wealth_by_health(
    *, wealth: ContinuousState, health: DiscreteState
) -> FloatND:
    return _SLOPE * (1 + 0.5 * health) * wealth


@pytest.mark.parametrize("contract", [False, True], ids=["enumerated", "contracted"])
def test_refined_solve_with_a_health_risk_attains_the_closed_form(
    *, contract: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Contraction tabulates next period's value, not the actions, so both agree."""
    plans = []
    plan_contraction = Q_and_F.plan_lottery_contraction

    @functools.wraps(plan_contraction)
    def recorded(**arguments: PytreeValue) -> LotteryContraction | None:
        plans.append(
            plan_contraction(**arguments)  # ty: ignore[invalid-argument-type]
        )
        return plans[-1]

    monkeypatch.setattr(Q_and_F, "plan_lottery_contraction", recorded)
    health = {"health": DiscreteGrid(category_class=_Health)}
    saver = _saver(
        GridSearch(action_refinement_steps=_STEPS, lottery_contraction=contract)
    )
    model = _two_period_model(
        now=saver.replace(
            states={**saver.states, **health},
            state_transitions={
                **saver.state_transitions,
                "health": StochasticTransition(func=_next_health),
            },
        ),
        later=Regime(
            states={"wealth": _WEALTH, **health},
            functions={"utility": _utility_of_wealth_by_health},
        ),
    )
    assert any(plan is not None for plan in plans) == contract
    value = model.solve(params=_PARAMS, log_level="off").values[0]["now"]
    wealth = np.asarray(_WEALTH.to_jax())
    for code, chances in enumerate(_HEALTH_LAW):
        slope = _SLOPE * (1 + 0.5 * chances[1])
        price = _BETA * slope * _GROSS_RETURN
        consumption = np.minimum(wealth, 1 / price)
        _assert_values_agree(
            got=value[code, :, 0],
            expected=np.log(consumption) + price * (wealth - consumption),
        )


# --- Several periods ----------------------------------------------------------


def _log_wealth(*, log_wealth: ContinuousState) -> FloatND:
    return log_wealth


def _utility_of_share(
    *, log_wealth: ContinuousState, share: ContinuousAction
) -> FloatND:
    return jnp.log(share) + log_wealth


def _next_log_wealth(
    *, log_wealth: ContinuousState, share: ContinuousAction
) -> ContinuousState:
    return log_wealth + jnp.log1p(-share) + jnp.log(_GROSS_RETURN)


def _share_model(solver: GridSearch) -> Model:
    states = {"log_wealth": LinSpacedGrid(start=0.0, stop=2.0, n_points=5)}
    return Model(
        regimes={
            "now": Regime(
                states=states,
                state_transitions={"log_wealth": _next_log_wealth},
                actions={"share": LinSpacedGrid(start=0.05, stop=0.95, n_points=10)},
                functions={"utility": _utility_of_share},
                solver=solver,
            ),
            "later": Regime(states=states, functions={"utility": _log_wealth}),
        },
        ages=AgeGrid(start=0, inclusive_stop=4, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "now"},
        edges={"now": {"now": (0, 1, 2), "later": 3}},
    )


def test_refined_life_cycle_follows_the_closed_form() -> None:
    """With log utility the share is `1 / (1 + beta + ... )` at every wealth.

    The value is linear in log wealth, so every period's read is exact and the
    errors of five periods do not hide the refinement.
    """
    model = _share_model(_REFINED)
    solution = model.solve(params=_PARAMS, log_level="off")
    slope, constant = 1.0, 0.0
    expected_share = {}
    grid = np.linspace(0.0, 2.0, 5)
    for period in reversed(range(4)):
        # max over s of log(s) + x + beta * (constant + slope * (x + log(R(1 - s))))
        share = 1 / (1 + _BETA * slope)
        constant = np.log(share) + _BETA * (
            constant + slope * np.log(_GROSS_RETURN * (1 - share))
        )
        slope = 1 + _BETA * slope
        expected_share[period] = share
        _assert_values_agree(
            got=solution.values[period]["now"][..., 0], expected=constant + slope * grid
        )
    frame = model.simulate(
        params=_PARAMS,
        solution=solution,
        initial_conditions={
            "log_wealth": jnp.array([0.3, 1.1]),
            "age": jnp.zeros(2),
            "regime_id": jnp.zeros(2, dtype=jnp.int32),
        },
        log_level="off",
        seed=0,
    ).to_dataframe(use_categorical_codes=True)
    for period, share in expected_share.items():
        np.testing.assert_allclose(
            frame.loc[frame["period"] == period, "share"],
            share,
            rtol=_smooth_argmax_tolerance(),
        )


# --- Two continuous actions that share a constraint -----------------------------


def _utility_of_two_goods(
    *, food: ContinuousAction, housing: ContinuousAction, work: DiscreteAction
) -> FloatND:
    return jnp.log(food) + 0.8 * jnp.log(housing) - 0.3 * (work == _Work.yes)


def _within_budget(
    *,
    wealth: ContinuousState,
    food: ContinuousAction,
    housing: ContinuousAction,
    work: DiscreteAction,
) -> BoolND:
    return food + housing <= wealth + 1.0 * (work == _Work.yes)


def _leftover(
    *,
    wealth: ContinuousState,
    food: ContinuousAction,
    housing: ContinuousAction,
    work: DiscreteAction,
) -> ContinuousState:
    return wealth + 1.0 * (work == _Work.yes) - food - housing


def _shopper(solver: GridSearch) -> Regime:
    return Regime(
        states={"wealth": _WEALTH},
        state_transitions={"wealth": _leftover},
        # The discrete action is declared between the continuous ones on purpose.
        actions={
            "food": _SPENDING,
            "work": DiscreteGrid(category_class=_Work),
            "housing": _SPENDING,
        },
        constraints={"within_budget": _within_budget},
        functions={"utility": _utility_of_two_goods},
        solver=solver,
    )


def _shopper_closed_form(
    wealth: np.ndarray,
) -> tuple[dict[ActionName, np.ndarray], np.ndarray]:
    """Spend `w / 1.8` and `0.8 w / 1.8`, or the unconstrained amounts if lower."""
    price = _BETA * _SLOPE
    by_work = []
    for work in (0, 1):
        budget = wealth + work
        food = np.minimum(budget / 1.8, 1 / price)
        housing = 0.8 * food
        by_work.append(
            np.stack(
                [
                    np.log(food)
                    + 0.8 * np.log(housing)
                    - 0.3 * work
                    + price * (budget - food - housing),
                    food,
                    housing,
                    np.full_like(food, work),
                ]
            )
        )
    stacked = np.stack(by_work)
    best = np.argmax(stacked[:, 0], axis=0)
    value, food, housing, work = stacked[best, :, np.arange(len(wealth))].T
    return {"food": food, "housing": housing, "work": work}, value


@pytest.mark.parametrize(
    "execution_config",
    [
        ExecutionConfig(),
        ExecutionConfig(axis_widths={"action_product": 7, "cell": 2, "agent": 2}),
        ExecutionConfig(device_memory_bytes=2**28),
    ],
    ids=["default", "narrow-blocks", "budgeted"],
)
def test_two_actions_on_a_joint_constraint_attain_the_closed_form(
    execution_config: ExecutionConfig,
) -> None:
    """Where the budget binds, neither action can rise unless the other falls.

    A search over one action at a time stops there at once.
    """
    model = _two_period_model(
        now=_shopper(_REFINED), later=_LATER, execution_config=execution_config
    )
    solution = model.solve(params=_PARAMS, log_level="off")
    _, expected_value = _shopper_closed_form(np.asarray(_WEALTH.to_jax()))
    # At wealth 1 the grid's first points already exceed the best amounts.
    _assert_values_agree(
        got=solution.values[0]["now"][1:, 0], expected=expected_value[1:]
    )
    wealth = np.array([2.3, 3.7, 5.2, 7.9])
    expected_actions, _ = _shopper_closed_form(wealth)
    frame = model.simulate(
        params=_PARAMS,
        solution=solution,
        initial_conditions={
            "wealth": jnp.asarray(wealth),
            "age": jnp.zeros(4),
            "regime_id": jnp.zeros(4, dtype=jnp.int32),
        },
        log_level="off",
        seed=0,
    ).to_dataframe(use_categorical_codes=True)
    first = frame.query("period == 0")
    for name, expected in expected_actions.items():
        np.testing.assert_allclose(
            first[name].to_numpy(dtype=float),
            expected,
            rtol=_smooth_argmax_tolerance(),
            err_msg=name,
        )


# --- Solve, simulation and lookup --------------------------------------------------


@pytest.mark.parametrize("build", [_saver, _shopper], ids=["saver", "shopper"])
@pytest.mark.parametrize("keep_intermediates", [(), ("Q", "F")], ids=["plain", "parts"])
def test_solve_simulate_and_lookup_run_the_same_search(
    *,
    build: Callable[[GridSearch], Regime],
    keep_intermediates: tuple[Intermediate, ...],
) -> None:
    """At the solve's own states all three publish the same value and action."""
    model = _two_period_model(
        now=build(GridSearch(action_refinement_steps=6)), later=_LATER
    )
    solution = model.solve(params=_PARAMS, log_level="off")
    wealth = _WEALTH.to_jax()
    lookup = model.lookup_policy(
        params=_PARAMS,
        solution=solution,
        period=0,
        regime_name="now",
        states={"wealth": wealth},
        keep_intermediates=keep_intermediates,
    )
    frame = (
        model.simulate(
            params=_PARAMS,
            solution=solution,
            initial_conditions={
                "wealth": wealth,
                "age": jnp.zeros(wealth.shape),
                "regime_id": jnp.zeros(wealth.shape, dtype=jnp.int32),
            },
            log_level="off",
            seed=0,
        )
        .to_dataframe(use_categorical_codes=True)
        .query("period == 0")
    )
    conftest.assert_agrees_to_ulp(
        got=lookup.value, expected=solution.values[0]["now"], n_ulp=4
    )
    conftest.assert_agrees_to_ulp(
        got=frame["value"].to_numpy(), expected=lookup.value[..., 0], n_ulp=4
    )
    assert lookup.actions is not None
    for name, action in lookup.actions.items():
        np.testing.assert_allclose(
            frame[name].to_numpy(dtype=float),
            np.asarray(action, dtype=float),
            rtol=_smooth_argmax_tolerance(),
        )


def test_lookup_refines_within_the_grid_it_is_given() -> None:
    model = _two_period_model(now=_saver(_REFINED), later=_LATER)
    solution = model.solve(params=_PARAMS, log_level="off")
    lookup = model.lookup_policy(
        params=_PARAMS,
        solution=solution,
        period=0,
        regime_name="now",
        states={"wealth": jnp.array([6.0])},
        action_grids={"consumption": jnp.array([0.5, 1.0, 2.0])},
    )
    assert lookup.actions is not None
    np.testing.assert_allclose(lookup.actions["consumption"], [2.0])


# --- The guarantee --------------------------------------------------------------


def _wavy_utility(*, wealth: ContinuousState, consumption: ContinuousAction) -> FloatND:
    return jnp.sin(9.0 * consumption + wealth) + 0.1 * consumption


def test_the_refined_value_is_never_below_the_grid() -> None:
    """With several peaks between grid points the search may miss the best action."""
    values = [
        _two_period_model(
            now=_saver(GridSearch(action_refinement_steps=n)).replace(
                functions={"utility": _wavy_utility}
            ),
            later=_LATER,
        )
        .solve(params=_PARAMS, log_level="off")
        .values[0]["now"]
        for n in (0, 1, 5)
    ]
    assert np.all(np.asarray(values[1]) >= np.asarray(values[0]))
    assert np.all(np.asarray(values[2]) >= np.asarray(values[0]))
    assert np.any(np.asarray(values[2]) > np.asarray(values[0]))


def test_a_state_without_a_feasible_grid_action_stays_infeasible() -> None:
    model = _two_period_model(now=_saver(_REFINED), later=_LATER)
    solution = model.solve(params=_PARAMS, log_level="off")
    with pytest.raises(NoFeasibleActionError):
        model.lookup_policy(
            params=_PARAMS,
            solution=solution,
            period=0,
            regime_name="now",
            states={"wealth": jnp.array([0.4])},
        )


# --- Members and current shocks -----------------------------------------------------


def _utility_hers(*, wealth: ContinuousState, hers: ContinuousAction) -> FloatND:
    return jnp.log(hers) + 0.0 * wealth


def _utility_his(*, wealth: ContinuousState, hers: ContinuousAction) -> FloatND:
    return jnp.log(wealth - hers)


def _leaves_him_some(*, wealth: ContinuousState, hers: ContinuousAction) -> BoolND:
    return hers < wealth


def _no_utility(*, wealth: ContinuousState) -> FloatND:
    return 0.0 * wealth


def _same_wealth(*, wealth: ContinuousState) -> ContinuousState:
    return wealth


def test_members_read_their_values_at_the_common_refined_action() -> None:
    """Equal weights on `log(h) + log(w - h)` give each member half the wealth."""
    couple = Regime(
        states={"wealth": _WEALTH},
        state_transitions={"wealth": _same_wealth},
        actions={"hers": LinSpacedGrid(start=0.3, stop=8.0, n_points=12)},
        constraints={"leaves_him_some": _leaves_him_some},
        functions={
            "utility": CollectiveUtility(
                utilities={"f": _utility_hers, "m": _utility_his},
                tie_order=("f", "m"),
            )
        },
        solver=_REFINED,
    )
    later = Regime(
        states={"wealth": _WEALTH},
        functions={
            "utility": CollectiveUtility(
                utilities={"f": _no_utility, "m": _no_utility}, tie_order=("f", "m")
            )
        },
    )
    model = _two_period_model(now=couple, later=later)
    value = model.solve(params=_PARAMS, log_level="off").values[0]["now"]
    half = np.log(np.asarray(_WEALTH.to_jax()) / 2)
    # Each member's own value is not flat at the household's maximum.
    np.testing.assert_allclose(
        value, np.stack([half, half], axis=-1), atol=_smooth_argmax_tolerance()
    )


def _utility_with_taste(*, consumption: ContinuousAction, taste: FloatND) -> FloatND:
    return jnp.exp(taste) * jnp.log(consumption)


def test_a_current_shock_is_refined_draw_by_draw() -> None:
    """The action follows the draw: consumption is `exp(taste) / price`."""
    nodes = Product(taste=GaussHermite(5))
    model = _two_period_model(
        now=_saver(_REFINED).replace(
            functions={"utility": _utility_with_taste},
            shocks=("tastes",),
        ),
        later=_LATER,
        shocks={
            "tastes": ShockGroup(
                shocks={"taste": Normal(mu=0.0, sigma=0.3)}, nodes=nodes
            )
        },
    )
    solution = model.solve(params=_PARAMS, log_level="off")
    points, weights = np.polynomial.hermite_e.hermegauss(5)
    weights = weights / weights.sum()
    wealth = np.asarray(_WEALTH.to_jax())
    price = _BETA * _SLOPE * _GROSS_RETURN
    scale = np.exp(0.3 * points)[:, None]
    consumption = np.minimum(scale / price, wealth)
    by_draw = scale * np.log(consumption) + price * (wealth - consumption)
    # Wealth 1 lies below the first grid point's neighbour only for some draws.
    _assert_values_agree(
        got=solution.values[0]["now"][..., 0], expected=weights @ by_draw
    )
    frame = (
        model.simulate(
            params=_PARAMS,
            solution=solution,
            initial_conditions={
                "wealth": jnp.array([4.0, 5.0, 6.0]),
                "age": jnp.zeros(3),
                "regime_id": jnp.zeros(3, dtype=jnp.int32),
            },
            log_level="off",
            seed=3,
        )
        .to_dataframe(use_categorical_codes=True)
        .query("period == 0")
    )
    np.testing.assert_allclose(
        frame["consumption"],
        np.minimum(np.exp(frame["taste"]) / price, frame["wealth"]),
        rtol=_smooth_argmax_tolerance(),
    )


# --- A regime without states ----------------------------------------------------------


def _hump(*, effort: ContinuousAction) -> FloatND:
    return -((effort - 0.37) ** 2)


def _zero() -> FloatND:
    return jnp.zeros(())


def test_a_regime_without_states_publishes_the_refined_action_for_every_agent() -> None:
    model = _two_period_model(
        now=Regime(
            actions={"effort": LinSpacedGrid(start=0.0, stop=1.0, n_points=5)},
            functions={"utility": _hump},
            solver=_REFINED,
        ),
        later=Regime(functions={"utility": _zero}),
    )
    frame = model.simulate(
        params=_PARAMS,
        solution=model.solve(params=_PARAMS, log_level="off"),
        initial_conditions={
            "age": jnp.zeros(3),
            "regime_id": jnp.zeros(3, dtype=jnp.int32),
        },
        log_level="off",
        seed=0,
    ).to_dataframe(use_categorical_codes=True)
    np.testing.assert_allclose(
        frame.query("period == 0")["effort"],
        np.full(3, 0.37),
        atol=_smooth_argmax_tolerance(),
    )


# --- What is refused --------------------------------------------------------------


@pytest.mark.parametrize("steps", [-1, True, 2.0])
def test_the_number_of_steps_is_a_non_negative_integer(steps: float) -> None:
    with pytest.raises(Exception, match="action_refinement_steps"):
        GridSearch(action_refinement_steps=steps)  # ty: ignore[invalid-argument-type]


def test_factored_grid_search_refuses_refinement() -> None:
    with pytest.raises(ValueError, match="action_refinement_steps"):
        FactoredGridSearch(action_refinement_steps=3)


def _utility_of_work(*, wealth: ContinuousState, work: DiscreteAction) -> FloatND:
    return wealth - 0.3 * (work == _Work.yes)


def _sum_aggregator(*, utility: FloatND, CE: FloatND) -> FloatND:
    return utility + CE


_REFUSED = {
    "no continuous action": (
        _shopper(_REFINED).replace(
            actions={"work": DiscreteGrid(category_class=_Work)},
            constraints={},
            functions={"utility": _utility_of_work},
            state_transitions={"wealth": _same_wealth},
        ),
        _LATER,
        ExecutionConfig(),
        "it has no continuous action",
    ),
    "taste shocks": (
        _shopper(_REFINED).replace(taste_shocks=ExtremeValueTasteShocks()),
        _LATER,
        ExecutionConfig(),
        "it has taste shocks",
    ),
    "Decoupled": (
        _saver(_REFINED).replace(
            koopmans_aggregator=Decoupled(
                objective=_sum_aggregator, value=_sum_aggregator
            )
        ),
        _LATER,
        ExecutionConfig(),
        "its `Decoupled` aggregator",
    ),
    "one grid point": (
        _saver(_REFINED).replace(
            actions={"consumption": LinSpacedGrid(start=0.5, stop=1.0, n_points=1)}
        ),
        _LATER,
        ExecutionConfig(),
        "one grid point",
    ),
    "action partitions": (
        _saver(_REFINED),
        _LATER,
        ExecutionConfig(action_partitions={"now": 2}),
        "action_refinement_steps",
    ),
    "raising landing": (
        _saver(_REFINED),
        _LATER.replace(
            states={
                "wealth": LinSpacedGrid(
                    start=0.0, stop=9.5, n_points=9, off_grid="raise"
                )
            }
        ),
        ExecutionConfig(),
        'off_grid="raise"',
    ),
}


@pytest.mark.parametrize("case", _REFUSED)
def test_a_regime_the_search_does_not_cover_is_refused_at_construction(
    case: str,
) -> None:
    now, later, config, reason = _REFUSED[case]
    with pytest.raises(
        (ModelInitializationError, ExecutionPlanningError), match=re.escape(reason)
    ):
        _two_period_model(now=now, later=later, execution_config=config)


def _household_model(
    *,
    refined: RegimeName,
    without_composition: RegimeName | None,
    monkeypatch: pytest.MonkeyPatch,
) -> Model:
    """Build the marriage market with refinement in one regime only."""

    def adapt(
        *, regimes: Mapping[RegimeName, Regime], solver: GridSearch | None
    ) -> dict[RegimeName, Regime]:
        assert solver is None
        adapted = {
            name: regime.replace(solver=_REFINED if name == refined else GridSearch())
            for name, regime in regimes.items()
        }
        if without_composition is not None:
            adapted[without_composition] = adapted[without_composition].replace(
                composition_action=None
            )
        return adapted

    monkeypatch.setattr(household, "with_solver", adapt)
    return household.get_model(n_periods=3, wealth_n_points=4, consumption_n_points=4)


@pytest.mark.parametrize("without_composition", [None, "single_f"])
def test_a_regime_a_composition_action_evaluates_is_refused(
    *, without_composition: RegimeName | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A composition action computes values on the action grids it reads.

    `single_f` decides on marriage itself, or is only the outside option of the couple.
    """
    with pytest.raises(ModelInitializationError, match=r"'single_f'.*composition act"):
        _household_model(
            refined="single_f",
            without_composition=without_composition,
            monkeypatch=monkeypatch,
        )


def test_a_regime_reached_only_next_period_may_be_refined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The last age consumes everything: value `log(wealth)` at the top of the grid."""
    model = _household_model(
        refined="single_f_terminal", without_composition=None, monkeypatch=monkeypatch
    )
    value = model.solve(params=household.get_params(), log_level="off").values[2][
        "single_f_terminal"
    ]
    _assert_values_agree(got=value[..., 0], expected=np.log(np.linspace(1.0, 20.0, 4)))
