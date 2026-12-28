"""NBEGM next to grid points at which nothing can be chosen.

A committed expense leaves nothing to consume at the lowest liquid nodes, whose value
is `-inf`. Between such a node and the next one the continuation reads `-inf` as well,
as in `GridSearch`, so the lowest savings that can be chosen lie above the lowest
savings node.
The reference is a dense maximisation over savings with NumPy, backwards from the
bequest, that reads the next value linearly between the liquid nodes.
"""

import functools
from typing import Literal

import jax.numpy as jnp
import numpy as np
import pytest

import lcm
from lcm import (
    AgeGrid,
    DiscreteGrid,
    ExecutionConfig,
    LinSpacedGrid,
    Model,
    categorical,
)
from lcm.consumption_savings_regime import (
    ConsumptionSavingsRegime,
    LiquidMargin,
    post_decision_lower_bound,
)
from lcm.regime import Regime
from lcm.solvers import INTERVAL_AXIS, NBEGM, GridSearch
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    ScalarInt,
    UserFunction,
)

type _Budget = Literal[
    "smooth", "kink", "jump", "two jumps", "jump and kink", "kink and jump"
]
type _FurtherAxis = Literal["none", "state", "action", "bonus"]
type _Bequest = Literal["log1p", "log", "gap", "cap"]

_DISCOUNT = 0.95
_BONUS_CUT = 10.1
_BONUS = 0.3
_N_LIQUID = 161
# Every fourth savings node equals a liquid node in both precisions. A node rounded to
# just below a liquid node would read the infeasible cell under it.
_N_SAVINGS = 641
_STOP = 20.0
_MARGIN = LiquidMargin(
    state="liquid",
    action="consumption",
    resources="resources",
    post_decision_state="savings",
)


@categorical(ordered=False)
class RegimeId:
    working: ScalarInt
    dead: ScalarInt


@categorical(ordered=False)
class _Label:
    low: ScalarInt
    high: ScalarInt


def _utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _utility_of_kind(*, consumption: ContinuousAction, kind: DiscreteState) -> FloatND:
    return jnp.log(consumption) - 0.1 * kind


def _utility_of_work(*, consumption: ContinuousAction, work: DiscreteAction) -> FloatND:
    return jnp.log(consumption) - 0.1 * work


def _bequest_log1p(liquid: ContinuousState) -> FloatND:
    return jnp.log1p(liquid)


def _bequest_log(liquid: ContinuousState) -> FloatND:
    return jnp.log(liquid)


def _bequest_with_gap(liquid: ContinuousState) -> FloatND:
    is_infeasible = (liquid > 5.0) & (liquid < 8.0)
    return jnp.where(is_infeasible, -jnp.inf, 3.0 * jnp.log1p(liquid))


def _bequest_with_cap(liquid: ContinuousState) -> FloatND:
    return jnp.where(liquid > 12.0, -jnp.inf, 3.0 * jnp.log1p(liquid))


_BEQUESTS: dict[_Bequest, UserFunction] = {
    "log1p": _bequest_log1p,
    "log": _bequest_log,
    "gap": _bequest_with_gap,
    "cap": _bequest_with_cap,
}


def _savings(*, resources: FloatND, consumption: ContinuousAction) -> ContinuousState:
    return resources - consumption


def _next_liquid(savings: ContinuousState) -> ContinuousState:
    return savings


def _next_liquid_with_bonus(
    *, savings: ContinuousState, bonus: FloatND
) -> ContinuousState:
    return savings + bonus


@lcm.piecewise_affine(
    output="bonus",
    variable="liquid",
    breakpoints=(lcm.affine_breakpoint(threshold="bonus_cut", kind="jump"),),
)
def _bonus(*, liquid: ContinuousState, bonus_cut: float) -> FloatND:
    return jnp.where(liquid >= bonus_cut, _BONUS, 0.0)


def _inverse_marginal_utility(marginal_continuation: FloatND) -> FloatND:
    return 1.0 / marginal_continuation


_BREAKPOINT_KINDS: dict[_Budget, tuple[Literal["jump", "continuous_kink"], ...]] = {
    "smooth": (),
    "kink": ("continuous_kink",),
    "jump": ("jump",),
    "two jumps": ("jump", "jump"),
    "jump and kink": ("jump", "continuous_kink"),
    "kink and jump": ("continuous_kink", "jump"),
}


@functools.cache
def _budget(*, name: _Budget, has_bonus: bool) -> UserFunction:
    """Cash on hand after the expense and, from the first cut on, the drop.

    With a drop of zero the breakpoints change neither level nor slope. They select the
    solver's step for a budget with such breakpoints, so all budgets have the same
    solution. The bonus is part of next period's liquid wealth only, but the solver has
    to reach every schedule from the budget.

    Each budget is a function of its own, because a declaration is stored on the
    function it decorates.
    """

    def resources(
        *,
        liquid: ContinuousState,
        expense: float,
        drop: float,
        cut: float,
        second_cut: float,
    ) -> FloatND:
        loss = jnp.where(liquid >= cut, drop, 0.0)
        return liquid - expense - loss + 0.0 * second_cut

    def resources_naming_bonus(
        *,
        liquid: ContinuousState,
        bonus: FloatND,
        expense: float,
        drop: float,
        cut: float,
        second_cut: float,
    ) -> FloatND:
        loss = jnp.where(liquid >= cut, drop, 0.0)
        return liquid - expense - loss + 0.0 * (second_cut + bonus)

    budget = resources_naming_bonus if has_bonus else resources
    kinds = _BREAKPOINT_KINDS[name]
    if not kinds:
        return budget
    return lcm.piecewise_affine(
        output="resources",
        variable="liquid",
        breakpoints=tuple(
            lcm.affine_breakpoint(threshold=threshold, kind=kind)
            for threshold, kind in zip(("cut", "second_cut"), kinds, strict=False)
        ),
    )(budget)


def _model(
    *,
    budget: _Budget,
    further_axis: _FurtherAxis,
    bequest: _Bequest = "log1p",
    solver: Literal["NBEGM", "GridSearch"] = "NBEGM",
    arithmetic: Literal["ordinary", "certified"] = "ordinary",
    interval_width: int = 2,
) -> Model:
    liquid = LinSpacedGrid(start=0.0, stop=_STOP, n_points=_N_LIQUID)
    labels = DiscreteGrid(category_class=_Label)
    has_state = further_axis in ("state", "bonus")
    has_action = further_axis == "action"
    has_bonus = further_axis == "bonus"
    utilities: dict[_FurtherAxis, UserFunction] = {
        "none": _utility,
        "state": _utility_of_kind,
        "action": _utility_of_work,
        "bonus": _utility_of_kind,
    }
    is_nbegm = solver == "NBEGM"
    working = ConsumptionSavingsRegime(
        states={"liquid": liquid} | ({"kind": labels} if has_state else {}),
        actions={"consumption": LinSpacedGrid(start=0.0025, stop=_STOP, n_points=8_000)}
        | ({"work": labels} if has_action else {}),
        state_transitions={
            "liquid": _next_liquid_with_bonus if has_bonus else _next_liquid
        }
        | ({"kind": {"working": lcm.fixed_transition("kind")}} if has_state else {}),
        functions={
            "utility": utilities[further_axis],
            "resources": _budget(name=budget, has_bonus=has_bonus),
            "savings": _savings,
        }
        | ({"bonus": _bonus} if has_bonus else {})
        | ({"inverse_marginal_utility": _inverse_marginal_utility} if is_nbegm else {}),
        constraints={
            "borrowing_limit": post_decision_lower_bound(margin=_MARGIN, lower=0.0)
        },
        liquid=_MARGIN,
        solver=NBEGM(
            savings_grid=LinSpacedGrid(start=0.0, stop=_STOP, n_points=_N_SAVINGS),
            envelope_arithmetic=arithmetic,
        )
        if is_nbegm
        else GridSearch(),
    )
    return Model(
        regimes={
            "working": working,
            "dead": Regime(
                states={"liquid": liquid},
                functions={"utility": _BEQUESTS[bequest]},
            ),
        },
        regime_id_class=RegimeId,
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        initial_nodes={0: "working"},
        edges={"working": {"working": 0, "dead": 1}},
        execution_config=ExecutionConfig(
            axis_widths={INTERVAL_AXIS: interval_width} if has_bonus else {}
        ),
    )


def _solved(
    *,
    model: Model,
    expense: float,
    drop: float = 0.0,
    cut: float = 10.1,
    second_cut: float = 15.1,
) -> list[np.ndarray]:
    """Values of both decisions on the liquid nodes, in the first further category."""
    regime = model.user_regimes["working"]
    params = {
        "resources": {
            "expense": expense,
            "drop": drop,
            "cut": cut,
            "second_cut": second_cut,
        }
    } | ({"bonus": {"bonus_cut": _BONUS_CUT}} if "bonus" in regime.functions else {})
    values = model.solve(
        params={"discount_factor": _DISCOUNT, "working": params}, log_level="off"
    ).values
    return [
        np.asarray(values[period]["working"], dtype=float).reshape(-1, _N_LIQUID)[0]
        for period in (0, 1)
    ]


def _read(*, query: np.ndarray, nodes: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Linear between feasible nodes, `-inf` next to an infeasible one, held above."""
    right = np.clip(np.searchsorted(nodes, query, side="left"), 1, len(nodes) - 1)
    weight = np.clip(
        (query - nodes[right - 1]) / (nodes[right] - nodes[right - 1]), 0, 1
    )
    low, high = values[right - 1], values[right]
    is_feasible = np.isfinite(low) & np.isfinite(high)
    inside = np.where(is_feasible, low, 0.0) * (1 - weight) + weight * np.where(
        is_feasible, high, 0.0
    )
    return np.select(
        [weight == 0.0, weight == 1.0, is_feasible], [low, high, inside], -np.inf
    )


def _dense_reference(
    *, expense: float, bequest: _Bequest, has_bonus: bool
) -> list[np.ndarray]:
    """Values of both decisions from a maximisation over a dense savings grid."""
    liquid = np.linspace(0.0, _STOP, _N_LIQUID)
    savings = np.unique(np.concatenate([np.linspace(0.0, _STOP, 80_001), liquid]))
    value = np.asarray(_BEQUESTS[bequest](liquid=jnp.asarray(liquid)), dtype=float)
    out = []
    for _decision in range(2):
        nodes = np.full(_N_LIQUID, -np.inf)
        for position, wealth in enumerate(liquid):
            bonus = _BONUS if has_bonus and wealth >= _BONUS_CUT else 0.0
            affordable = savings[savings < wealth - expense - 1e-9]
            if affordable.size:
                continuation = _read(
                    query=affordable + bonus, nodes=liquid, values=value
                )
                nodes[position] = np.max(
                    np.log(wealth - expense - affordable) + _DISCOUNT * continuation
                )
        value = nodes
        out.insert(0, nodes)
    return out


def _assert_equal_next_to_infeasible_nodes(
    *, got: list[np.ndarray], expected: list[np.ndarray]
) -> None:
    """Same `-inf` nodes and same finite values.

    In the first cells above the infeasible nodes the value falls like a logarithm to
    `-inf`, so reads between nodes differ by a few percent however fine the grid is.
    """
    liquid = np.linspace(0.0, _STOP, _N_LIQUID)
    for value, reference in zip(got, expected, strict=True):
        assert not np.isnan(value).any()
        feasible = np.isfinite(reference)
        tolerance = np.where(liquid < liquid[feasible][0] + 1.5, 0.1, 5e-3)
        np.testing.assert_array_equal(np.isneginf(value), ~feasible)
        assert np.all(np.abs(value - reference)[feasible] < tolerance[feasible])


@pytest.mark.parametrize("further_axis", ["none", "state", "action"])
@pytest.mark.parametrize(
    "budget", ["smooth", "kink", "jump", "two jumps", "jump and kink", "kink and jump"]
)
@pytest.mark.parametrize(("expense", "bequest"), [(1.0, "log1p"), (0.0, "log")])
def test_values_next_to_infeasible_nodes_equal_a_dense_maximisation(
    *, budget: _Budget, further_axis: _FurtherAxis, expense: float, bequest: _Bequest
) -> None:
    """Both decisions are `-inf` where the reference is, and equal to it elsewhere."""
    got = _solved(
        model=_model(budget=budget, further_axis=further_axis, bequest=bequest),
        expense=expense,
    )
    _assert_equal_next_to_infeasible_nodes(
        got=got,
        expected=_dense_reference(expense=expense, bequest=bequest, has_bonus=False),
    )


@pytest.mark.parametrize("further_axis", ["none", "state"])
@pytest.mark.parametrize(
    "budget", ["smooth", "kink", "jump", "two jumps", "jump and kink", "kink and jump"]
)
@pytest.mark.parametrize("bequest", ["gap", "cap"])
def test_choice_binds_at_the_ends_of_every_feasible_stretch_of_savings(
    *, budget: _Budget, further_axis: _FurtherAxis, bequest: _Bequest
) -> None:
    """Values equal the reference if infeasible points lie above feasible ones.

    Agents who would like to save an infeasible amount choose the feasible amount just
    below or just above.
    """
    got = _solved(
        model=_model(budget=budget, further_axis=further_axis, bequest=bequest),
        expense=0.0,
    )
    _assert_equal_next_to_infeasible_nodes(
        got=got,
        expected=_dense_reference(expense=0.0, bequest=bequest, has_bonus=False),
    )


@pytest.mark.parametrize("interval_width", [1, 2])
@pytest.mark.parametrize("budget", ["smooth", "kink", "two jumps"])
def test_continuation_by_interval_next_to_infeasible_nodes_equals_the_reference(
    *, budget: _Budget, interval_width: int
) -> None:
    """The same holds where next period's liquid state depends on the interval."""
    got = _solved(
        model=_model(
            budget=budget, further_axis="bonus", interval_width=interval_width
        ),
        expense=1.0,
    )
    _assert_equal_next_to_infeasible_nodes(
        got=got,
        expected=_dense_reference(expense=1.0, bequest="log1p", has_bonus=True),
    )


@pytest.mark.parametrize("further_axis", ["none", "state", "action"])
@pytest.mark.parametrize("budget", ["jump", "kink and jump"])
@pytest.mark.parametrize("arithmetic", ["ordinary", "certified"])
def test_breakpoints_in_the_first_feasible_cells_leave_no_nan(
    *,
    budget: _Budget,
    further_axis: _FurtherAxis,
    arithmetic: Literal["ordinary", "certified"],
) -> None:
    """A value is `-inf` where nothing can be chosen and finite where the reference is.

    A jump at 1.03 splits the cell between the infeasible node 1 and the next one, whose
    upper part is feasible, so the nodes in between may have a finite value.
    """
    got = _solved(
        model=_model(budget=budget, further_axis=further_axis, arithmetic=arithmetic),
        expense=1.0,
        cut=1.03,
        second_cut=1.25,
    )
    expected = _dense_reference(expense=1.0, bequest="log1p", has_bonus=False)
    liquid = np.linspace(0.0, _STOP, _N_LIQUID)
    for value, reference, least in zip(got, expected, (2.0, 1.0), strict=True):
        assert not np.isnan(value).any()
        assert np.all(np.isneginf(value[liquid <= least]))
        assert np.all(np.isfinite(value[np.isfinite(reference)]))


@pytest.mark.parametrize("expense", [0.0, 1.0])
def test_infeasible_nodes_are_those_of_grid_search(expense: float) -> None:
    """NBEGM and grid search publish `-inf` at the same nodes."""
    nbegm = _solved(model=_model(budget="jump", further_axis="none"), expense=expense)
    grid_search = _solved(
        model=_model(budget="smooth", further_axis="none", solver="GridSearch"),
        expense=expense,
    )
    for value, reference in zip(nbegm, grid_search, strict=True):
        np.testing.assert_array_equal(np.isneginf(value), np.isneginf(reference))


@pytest.mark.parametrize("further_axis", ["none", "state", "action"])
@pytest.mark.parametrize("budget", ["jump", "jump and kink"])
@pytest.mark.parametrize("cut", [2.03, 2.0])
def test_infeasible_nodes_above_a_downward_jump_leave_no_nan(
    *, budget: _Budget, further_axis: _FurtherAxis, cut: float
) -> None:
    """Values equal the closed form on both sides of the infeasible nodes.

    From the cut up to 3 the drop exceeds liquid wealth.
    """
    drop = 3.0

    def resources(wealth: np.ndarray) -> np.ndarray:
        return wealth - np.where(wealth >= cut, drop, 0.0)

    def last_decision(wealth: np.ndarray) -> np.ndarray:
        budget = np.maximum(resources(wealth), 0.0)
        saved = np.maximum((_DISCOUNT * budget - 1.0) / (1.0 + _DISCOUNT), 0.0)
        with np.errstate(divide="ignore"):
            return np.log(budget - saved) + _DISCOUNT * np.log1p(saved)

    liquid = np.linspace(0.0, _STOP, _N_LIQUID)
    savings = np.unique(np.append(np.linspace(0.0, _STOP, 80_001), cut - 1e-9))
    first_decision = np.full(_N_LIQUID, -np.inf)
    for position, budget_left in enumerate(resources(liquid)):
        affordable = savings[savings < budget_left - 1e-9]
        if affordable.size:
            first_decision[position] = np.max(
                np.log(budget_left - affordable) + _DISCOUNT * last_decision(affordable)
            )
    got = _solved(
        model=_model(budget=budget, further_axis=further_axis),
        expense=0.0,
        drop=drop,
        cut=cut,
    )

    # Close to an infeasible node the value falls like a logarithm to `-inf`, and
    # reading it linearly between nodes is coarse.
    distance = np.where(liquid < drop, liquid, liquid - drop)
    away = distance > 0.5
    tolerance = np.where(distance > 1.0, 1e-2, 3e-2)
    for value, reference in zip(
        got, [first_decision, last_decision(liquid)], strict=True
    ):
        assert not np.isnan(value).any()
        np.testing.assert_array_equal(
            np.isneginf(value)[away], np.isneginf(reference)[away]
        )
        feasible = away & np.isfinite(reference)
        assert np.all(np.abs(value - reference)[feasible] < tolerance[feasible])
