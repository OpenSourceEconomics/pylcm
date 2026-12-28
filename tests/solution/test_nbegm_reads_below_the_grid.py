"""NBEGM continues the next period's value below the first liquid node.

A liquid grid that starts above the borrowing limit leaves the saving choices near the
limit with landing points below its first node. `off_grid="extrapolate"` promises the
edge segment's slope there. A reader that holds the first node's value instead credits
an agent who saves nothing with that node's wealth.
"""

from collections.abc import Callable
from typing import Literal

import jax.numpy as jnp
import numpy as np
import pytest

import lcm
from _lcm.egm.interp import interp_on_padded_grid
from _lcm.egm.nbegm_step import (
    _interp_continuation_value,
    _jump_aware_interp,
    _kink_aware_interp,
    _marginal_with_edge_slope,
)
from _lcm.grids.base import Grid
from lcm import AgeGrid, DiscreteGrid, LinSpacedGrid, Model, categorical
from lcm.consumption_savings_regime import (
    ConsumptionSavingsRegime,
    LiquidMargin,
    post_decision_lower_bound,
)
from lcm.regime import Regime
from lcm.solvers import NBEGM
from lcm.typing import (
    ActionName,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    FloatND,
    FunctionName,
    ScalarInt,
    UserFunction,
    UserParams,
)
from tests.test_models import nbegm_medicaid_toy

_DISCOUNT = 0.95
_FEE = 0.5
_THRESHOLD = 7.0
_KINK = 12.0
type _Route = Literal["smooth", "work", "kink", "jump", "two_jumps", "jump_and_kink"]
_MARGIN = LiquidMargin(
    state="liquid",
    action="consumption",
    resources="resources",
    post_decision_state="savings",
)


@categorical(ordered=False)
class _RegimeId:
    working: ScalarInt
    dead: ScalarInt


@categorical(ordered=True)
class _Work:
    no: ScalarInt
    yes: ScalarInt


def _utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _utility_work(*, consumption: ContinuousAction, work: DiscreteAction) -> FloatND:
    return jnp.log(consumption) - 0.3 * work


def _resources(liquid: ContinuousState) -> FloatND:
    return liquid + 1.0


def _resources_work(*, liquid: ContinuousState, work: DiscreteAction) -> FloatND:
    return liquid + 1.0 + 2.0 * work


@lcm.piecewise_affine(
    output="tax",
    variable="liquid",
    breakpoints=(lcm.affine_breakpoint(threshold="cut", kind="jump"),),
)
def _tax_jump(*, liquid: ContinuousState, cut: float) -> FloatND:
    return jnp.where(liquid < cut, 0.0, 0.5)


@lcm.piecewise_affine(
    output="tax",
    variable="liquid",
    breakpoints=(lcm.affine_breakpoint(threshold="cut", kind="continuous_kink"),),
)
def _tax_kink(*, liquid: ContinuousState, cut: float) -> FloatND:
    return 0.2 * jnp.maximum(liquid - cut, 0.0)


@lcm.piecewise_affine(
    output="tax",
    variable="liquid",
    breakpoints=(
        lcm.affine_breakpoint(threshold="cut", kind="jump"),
        lcm.affine_breakpoint(threshold="second_cut", kind="jump"),
    ),
)
def _tax_two_jumps(
    *, liquid: ContinuousState, cut: float, second_cut: float
) -> FloatND:
    return jnp.where(liquid < cut, 0.0, jnp.where(liquid < second_cut, 0.5, 0.8))


@lcm.piecewise_affine(
    output="tax",
    variable="liquid",
    breakpoints=(
        lcm.affine_breakpoint(threshold="cut", kind="jump"),
        lcm.affine_breakpoint(threshold="second_cut", kind="continuous_kink"),
    ),
)
def _tax_jump_and_kink(
    *, liquid: ContinuousState, cut: float, second_cut: float
) -> FloatND:
    return jnp.where(liquid < cut, 0.0, 0.5) + 0.2 * jnp.maximum(
        liquid - second_cut, 0.0
    )


_TAXES: frozendict[str, UserFunction] = frozendict(
    {
        "kink": _tax_kink,
        "jump": _tax_jump,
        "two_jumps": _tax_two_jumps,
        "jump_and_kink": _tax_jump_and_kink,
    }
)


def _resources_tax(*, liquid: ContinuousState, tax: FloatND) -> FloatND:
    return liquid + 1.0 - tax


def _savings(*, resources: FloatND, consumption: ContinuousAction) -> ContinuousState:
    return resources - consumption


def _next_liquid(savings: ContinuousState) -> ContinuousState:
    return savings


def _next_liquid_after_fee(savings: ContinuousState) -> ContinuousState:
    return savings - _FEE


def _bequest(liquid: ContinuousState) -> FloatND:
    return jnp.log1p(liquid)


def _bequest_log(liquid: ContinuousState) -> FloatND:
    """Log of wealth, which is an infinite loss at zero wealth."""
    return jnp.log(liquid)


def _inverse_marginal_utility(marginal_continuation: FloatND) -> FloatND:
    return 1.0 / marginal_continuation


def _build_model(
    *,
    route: _Route,
    start: float = 1.0,
    bequest: Callable[[ContinuousState], FloatND] = _bequest,
    next_liquid: Callable[[ContinuousState], ContinuousState] = _next_liquid,
    n_consumption: int = 30,
    n_liquid: int = 200,
) -> Model:
    grid = LinSpacedGrid(start=start, stop=20.0, n_points=n_liquid)
    functions: dict[FunctionName, UserFunction] = {
        "utility": _utility,
        "resources": _resources,
        "savings": _savings,
        "inverse_marginal_utility": _inverse_marginal_utility,
    }
    actions: dict[ActionName, Grid] = {
        "consumption": LinSpacedGrid(start=0.1, stop=25.0, n_points=n_consumption)
    }
    if route == "work":
        actions = {**actions, "work": DiscreteGrid(category_class=_Work)}
        functions |= {"utility": _utility_work, "resources": _resources_work}
    if route in _TAXES:
        functions |= {"tax": _TAXES[route], "resources": _resources_tax}
    working = ConsumptionSavingsRegime(
        states={"liquid": grid},
        actions=actions,
        state_transitions={"liquid": next_liquid},
        functions=functions,
        constraints={
            "borrowing_limit": post_decision_lower_bound(margin=_MARGIN, lower=0.0)
        },
        liquid=_MARGIN,
        solver=NBEGM(
            savings_grid=LinSpacedGrid(start=0.0, stop=20.0, n_points=1001),
        ),
    )
    return Model(
        regimes={
            "working": working,
            "dead": Regime(states={"liquid": grid}, functions={"utility": bequest}),
        },
        regime_id_class=_RegimeId,
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        initial_nodes={0: "working"},
        edges={"working": {"dead": 0}},
    )


def _params(
    *, route: str, cut: float = _THRESHOLD, second_cut: float = _KINK
) -> UserParams:
    thresholds = {"cut": cut}
    if route in ("two_jumps", "jump_and_kink"):
        thresholds |= {"second_cut": second_cut}
    schedule = {"working": {"tax": thresholds}}
    return {"discount_factor": _DISCOUNT} | (schedule if route in _TAXES else {})


def _reference(
    *,
    route: str,
    start: float = 1.0,
    bequest: Callable[[np.ndarray], np.ndarray] = np.log1p,
    fee: float = 0.0,
    n_liquid: int = 200,
    cut: float = _THRESHOLD,
    second_cut: float = _KINK,
) -> np.ndarray:
    """Maximise over a dense saving share, reading the bequest off its grid.

    Below the first node the bequest follows the first segment's line. A segment with
    an infinite loss at one end is worth an infinite loss.
    """
    liquid = np.linspace(start, 20.0, n_liquid)
    with np.errstate(divide="ignore"):
        at_nodes = bequest(liquid)
    lower = 1 if np.isneginf(at_nodes[0]) else 0
    slope = (at_nodes[lower + 1] - at_nodes[lower]) / (liquid[1] - liquid[0])
    share = np.linspace(0.0, 1.0, 4_000, endpoint=False)
    best = np.full(len(liquid), -np.inf)
    for work in (0, 1) if route == "work" else (0,):
        resources = liquid + 1.0 + 2.0 * work
        if route in ("jump", "two_jumps", "jump_and_kink"):
            resources = resources - np.where(liquid < cut, 0.0, 0.5)
        if route == "two_jumps":
            resources = resources - np.where(liquid < second_cut, 0.0, 0.3)
        if route in ("kink", "jump_and_kink"):
            kink = cut if route == "kink" else second_cut
            resources = resources - 0.2 * np.maximum(liquid - kink, 0.0)
        savings = resources[:, None] * share
        landing = savings - fee
        gap = np.minimum(landing - liquid[lower], 0.0)
        continuation = np.interp(landing, liquid[lower:], at_nodes[lower:]) + (
            slope * gap if lower == 0 else np.where(gap < 0.0, -np.inf, 0.0)
        )
        value = np.log(resources[:, None] - savings) + _DISCOUNT * continuation
        best = np.maximum(best, value.max(axis=1) - 0.3 * work)
    return best


def _solved_value(*, model: Model, params: UserParams) -> np.ndarray:
    values = model.solve(params=params, log_level="off").values[0]["working"]
    return np.squeeze(np.asarray(values))


@pytest.mark.parametrize("route", ["smooth", "work", "kink", "jump"])
def test_value_extrapolates_a_landing_below_the_liquid_grid(route: _Route) -> None:
    """The value is the optimum when wealth below the grid follows the edge slope."""
    got = _solved_value(model=_build_model(route=route), params=_params(route=route))
    np.testing.assert_allclose(got, _reference(route=route), atol=1e-3)


@pytest.mark.parametrize(
    ("route", "cut", "second_cut"),
    [
        ("jump", 0.3, _KINK),
        ("two_jumps", 0.3, 7.0),
        ("two_jumps", 0.3, 0.6),
        ("jump_and_kink", 0.3, 7.0),
    ],
)
def test_a_jump_below_the_liquid_grid_does_not_raise_the_value(
    *, route: _Route, cut: float, second_cut: float
) -> None:
    """Saving up to a jump below the grid earns the edge line, not the first value."""
    got = _solved_value(
        model=_build_model(route=route),
        params=_params(route=route, cut=cut, second_cut=second_cut),
    )
    expected = _reference(route=route, cut=cut, second_cut=second_cut)
    np.testing.assert_allclose(got, expected, atol=1e-3)


def _bequest_steep(liquid: ContinuousState) -> FloatND:
    """Twice log wealth, so that saving nothing is a poor choice."""
    return 2.0 * jnp.log(liquid)


@pytest.mark.parametrize("cut", [0.9, 0.999, 1.0])
@pytest.mark.parametrize("route", ["two_jumps", "jump_and_kink"])
def test_a_jump_just_below_the_liquid_grid_does_not_lower_the_value(
    *, route: _Route, cut: float
) -> None:
    """The value at the first point is the best choice on the budget above the jump."""
    got = _solved_value(
        model=_build_model(route=route, bequest=_bequest_steep),
        params=_params(route=route, cut=cut, second_cut=7.0),
    )
    expected = _reference(
        route=route,
        bequest=lambda liquid: 2.0 * np.log(liquid),
        cut=cut,
        second_cut=7.0,
    )
    np.testing.assert_allclose(got, expected, atol=1e-3)


def _bequest_with_loss(liquid: ContinuousState) -> FloatND:
    return jnp.log1p(liquid) - jnp.where(liquid < 1.05, 0.0, 1.0)


def test_a_loss_between_the_first_two_points_is_not_extended_below_the_grid() -> None:
    """Saving up to a jump below the grid earns at most the first point's value."""
    got = _solved_value(
        model=_build_model(route="two_jumps", bequest=_bequest_with_loss),
        params=_params(route="two_jumps", cut=0.3, second_cut=1.05),
    )
    # The first point's value is held below the grid, so saving nothing is best.
    expected = np.log(1.5) + _DISCOUNT * np.log(2.0)
    np.testing.assert_allclose(got[0], expected, atol=1e-6)


@pytest.mark.parametrize("period", [0, 1])
@pytest.mark.parametrize("asset_limit", [8.0, 0.2])
def test_case_piece_value_agrees_with_grid_search_below_the_liquid_grid(
    *, period: int, asset_limit: float
) -> None:
    """A regime of case pieces values a landing below the grid as `GridSearch` does."""
    params = nbegm_medicaid_toy.build_params(
        income=0.0,
        subsidy_high=0.3,
        subsidy_low=0.0,
        medicaid_asset_limit=asset_limit,
    )

    def value(variant: Literal["nbegm", "brute"]) -> np.ndarray:
        model = nbegm_medicaid_toy.build_model(
            variant=variant,
            n_periods=3,
            n_consumption=4000,
            n_savings=400,
            liquid_grid=LinSpacedGrid(start=1.0, stop=20.0, n_points=200),
            envelope_arithmetic="ordinary",
        )
        values = model.solve(params=params, log_level="off").values
        return np.squeeze(np.asarray(values[period]["alive"]))

    np.testing.assert_allclose(value("nbegm"), value("brute"), atol=1e-2)


@pytest.mark.parametrize("route", ["smooth", "jump"])
def test_simulated_value_equals_the_solved_value_below_the_liquid_grid(
    route: _Route,
) -> None:
    """An agent who saves less than the first node gets the value the solve reports."""
    model = _build_model(route=route, n_consumption=5000)
    params = _params(route=route, cut=0.3)
    solution = model.solve(params=params, log_level="off")
    nodes = np.array([0, 1, 5])
    liquid = np.linspace(1.0, 20.0, 200)[nodes]
    simulated = (
        model.simulate(
            params=params,
            solution=solution,
            initial_conditions={
                "age": jnp.zeros(3),
                "liquid": jnp.asarray(liquid),
                "regime_id": jnp.full(3, _RegimeId.working, dtype=jnp.int32),
            },
            log_level="off",
        )
        .to_dataframe()
        .query("period == 0")
    )
    solved = np.squeeze(np.asarray(solution.values[0]["working"]))[nodes]
    assert (liquid + 1.0 - simulated["consumption"] < 1.0).all()
    np.testing.assert_allclose(simulated["value"], solved, atol=2e-3)


@pytest.mark.parametrize("start", [0.0, 0.01])
def test_log_bequest_near_zero_wealth_gives_a_finite_value(start: float) -> None:
    """Saving too little to cover a fee is never chosen, and no value is NaN.

    With a grid from zero the first node is an infinite loss, and so is every landing
    below it. With a grid from just above zero the loss there is large and finite.
    """
    model = _build_model(
        route="smooth",
        start=start,
        bequest=_bequest_log,
        next_liquid=_next_liquid_after_fee,
        n_liquid=2000,
    )
    got = _solved_value(model=model, params=_params(route="smooth"))
    expected = _reference(
        route="smooth", start=start, bequest=np.log, fee=_FEE, n_liquid=2000
    )
    np.testing.assert_allclose(got, expected, atol=2e-3)


_NODES = jnp.array([1.0, 2.0, 4.0])


@pytest.mark.parametrize(
    "values",
    [
        [0.0, 3.0, 5.0],
        [-jnp.inf, 3.0, 5.0],
        [0.0, -jnp.inf, 5.0],
        [-jnp.inf, -jnp.inf, 5.0],
    ],
)
def test_edge_read_equals_the_read_of_a_regime_with_a_further_state(
    values: list[float],
) -> None:
    """An infeasible node at the edge is treated as on the ride-along route."""
    query = jnp.array([-1.0, 0.5, 1.0, 4.0, 9.0])
    row = jnp.array(values)
    np.testing.assert_allclose(
        _interp_continuation_value(query=query, grid=_NODES, value=row),
        interp_on_padded_grid(x_query=query, xp=_NODES, fp=row),
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    ("limit", "owner", "value", "slope"),
    [
        # Both edge nodes on one branch: the line through (1, 0) and (2, 3).
        (3.0, "otherwise", -1.5, 3.0),
        (2.0, "when", -1.5, 3.0),
        (1.0, "otherwise", -1.5, 3.0),
        (0.2, "otherwise", -1.5, 3.0),
        # A jump between them: the first node's own value, which has no slope.
        (1.5, "otherwise", 0.0, 0.0),
        (2.0, "otherwise", 0.0, 0.0),
        (1.0, "when", 0.0, 0.0),
    ],
)
def test_jump_readers_extend_only_a_segment_of_one_branch(
    *,
    limit: float,
    owner: Literal["when", "otherwise"],
    value: float,
    slope: float,
) -> None:
    """The edge line applies when its two nodes lie on one side of the jump."""
    query = jnp.array([0.5])
    row = jnp.array([0.0, 3.0, 5.0])
    one = _kink_aware_interp(
        query=query,
        grid=_NODES,
        values=row,
        limit=jnp.asarray(limit),
        equality_owner=owner,
    )
    many = _jump_aware_interp(
        query=query,
        grid=_NODES,
        values=row,
        breakpoints=jnp.array([limit]),
        equality_owner=owner,
    )
    marginal = _marginal_with_edge_slope(
        query=query,
        grid=_NODES,
        values=row,
        marginal=jnp.array([7.0]),
        jumps=jnp.array([limit]),
        equality_owner=owner,
    )
    np.testing.assert_allclose(
        [one[0], many[0], marginal[0]], [value, value, slope], atol=1e-6
    )
