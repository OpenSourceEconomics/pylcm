"""NBEGM solves the budget of the declared side at and next to a jump.

Log utility and a bequest that is linear in savings give the value of the last decision
in closed form for any cash on hand. Interpolating the bequest between grid points is
exact, so the value at every liquid node tells which budget the solver used there. The
reference for the decision before is a dense maximisation over savings, in which the
closed form is the continuation.
"""

import functools
from typing import Literal

import jax.numpy as jnp
import numpy as np
import pytest

import lcm
from _lcm.dtypes import canonical_float_dtype
from lcm import AgeGrid, DiscreteGrid, LinSpacedGrid, Model, categorical
from lcm.consumption_savings_regime import (
    ConsumptionSavingsRegime,
    LiquidMargin,
    post_decision_lower_bound,
)
from lcm.exceptions import RegimeInitializationError
from lcm.regime import Regime
from lcm.solvers import NBEGM
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    ScalarInt,
    UserFunction,
    UserParams,
)

type _Side = Literal["below", "above"]
type _Kind = Literal["jump", "continuous_kink"]
type _FurtherAxis = Literal["none", "state", "action"]

_DISCOUNT = 0.95
_INCOME = 3.0
_KINK_SLOPE = 0.1
_BEQUEST_SLOPE = 0.1
_N_LIQUID = 81
_STOP = 20.0
_MARGIN = LiquidMargin(
    state="liquid",
    action="consumption",
    resources="resources",
    post_decision_state="savings",
)
_NODE_POSITIONS = {"first node": 0, "inner node": 40, "last node": 80}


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


def _bequest(liquid: ContinuousState) -> FloatND:
    return _BEQUEST_SLOPE * liquid


def _savings(*, resources: FloatND, consumption: ContinuousAction) -> ContinuousState:
    return resources - consumption


def _next_liquid(savings: ContinuousState) -> ContinuousState:
    return savings


def _inverse_marginal_utility(marginal_continuation: FloatND) -> FloatND:
    return 1.0 / marginal_continuation


def _change(
    *, liquid: FloatND, threshold: FloatND, size: FloatND, kind: _Kind, side: _Side
) -> FloatND:
    """Change of cash on hand at one breakpoint."""
    if kind == "continuous_kink":
        return -_KINK_SLOPE * jnp.maximum(liquid - threshold, 0.0)
    is_upper = liquid >= threshold if side == "above" else liquid > threshold
    return jnp.where(is_upper, size, 0.0)


@functools.cache
def _budget(
    *,
    kinds: tuple[_Kind, ...],
    sides: tuple[_Side, ...],
    declared_sides: tuple[_Side, ...] | None = None,
) -> UserFunction:
    """Build cash on hand with up to two breakpoints and their declaration."""

    @lcm.piecewise_affine(
        output="resources",
        variable="liquid",
        breakpoints=tuple(
            lcm.affine_breakpoint(threshold=threshold, kind=kind, equality=side)
            for threshold, kind, side in zip(
                ("cut", "second_cut"), kinds, declared_sides or sides, strict=False
            )
        ),
    )
    def resources(
        *,
        liquid: ContinuousState,
        cut: float,
        size: float,
        second_cut: float,
        second_size: float,
    ) -> FloatND:
        cash = liquid + _INCOME
        for threshold, change, kind, side in zip(
            (cut, second_cut), (size, second_size), kinds, sides, strict=False
        ):
            cash = cash + _change(
                liquid=liquid,
                threshold=jnp.asarray(threshold),
                size=jnp.asarray(change),
                kind=kind,
                side=side,
            )
        return cash

    return resources


@functools.cache
def _model(
    *,
    budget: UserFunction,
    start: float = 1.0,
    further_axis: _FurtherAxis = "none",
    probe_schedule: Literal["first_solve", "every_solve", "never"] = "never",
    probe_failure: Literal["reject", "assume_declared"] = "reject",
) -> Model:
    liquid = LinSpacedGrid(start=start, stop=_STOP, n_points=_N_LIQUID)
    labels = DiscreteGrid(category_class=_Label)
    has_state = further_axis == "state"
    has_action = further_axis == "action"
    utilities: dict[_FurtherAxis, UserFunction] = {
        "none": _utility,
        "state": _utility_of_kind,
        "action": _utility_of_work,
    }
    working = ConsumptionSavingsRegime(
        states={"liquid": liquid} | ({"kind": labels} if has_state else {}),
        actions={"consumption": LinSpacedGrid(start=0.005, stop=26.0, n_points=50)}
        | ({"work": labels} if has_action else {}),
        state_transitions={"liquid": _next_liquid}
        | ({"kind": {"working": lcm.fixed_transition("kind")}} if has_state else {}),
        functions={
            "utility": utilities[further_axis],
            "resources": budget,
            "savings": _savings,
            "inverse_marginal_utility": _inverse_marginal_utility,
        },
        constraints={
            "borrowing_limit": post_decision_lower_bound(margin=_MARGIN, lower=start)
        },
        liquid=_MARGIN,
        solver=NBEGM(
            savings_grid=LinSpacedGrid(start=start, stop=26.0, n_points=1601),
            probe_schedule=probe_schedule,
            probe_failure=probe_failure,
        ),
    )
    return Model(
        regimes={
            "working": working,
            "dead": Regime(states={"liquid": liquid}, functions={"utility": _bequest}),
        },
        regime_id_class=RegimeId,
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        initial_nodes={0: "working"},
        edges={"working": {"working": 0, "dead": 1}},
    )


def _params(
    *, cut: float, size: float, second_cut: float = 9.03, second_size: float = -0.5
) -> UserParams:
    return {
        "discount_factor": _DISCOUNT,
        "working": {
            "resources": {
                "cut": cut,
                "size": size,
                "second_cut": second_cut,
                "second_size": second_size,
            }
        },
    }


def _liquid_nodes(start: float) -> np.ndarray:
    return np.asarray(
        LinSpacedGrid(start=start, stop=_STOP, n_points=_N_LIQUID).to_jax()
    )


def _shifted(*, node: np.floating, shift: Literal[-1, 0, 1]) -> float:
    """The node itself, or the number of the solve's precision next to it."""
    dtype = canonical_float_dtype()
    if shift == 0:
        return float(node)
    return float(np.nextafter(dtype(node), dtype(shift * np.inf)))


def _cash(
    *,
    liquid: np.ndarray,
    kinds: tuple[_Kind, ...],
    sides: tuple[_Side, ...],
    cut: float,
    size: float,
    second_cut: float = 9.03,
    second_size: float = -0.5,
) -> np.ndarray:
    """Cash on hand written with NumPy, independent of the model function."""
    cash = np.asarray(liquid, dtype=float) + _INCOME
    for threshold, change, kind, side in zip(
        (cut, second_cut), (size, second_size), kinds, sides, strict=False
    ):
        if kind == "continuous_kink":
            cash = cash - _KINK_SLOPE * np.maximum(liquid - threshold, 0.0)
        else:
            upper = liquid >= threshold if side == "above" else liquid > threshold
            cash = cash + np.where(upper, change, 0.0)
    return cash


def _last_value(*, cash: np.ndarray, start: float = 1.0) -> np.ndarray:
    """Maximum of `log(cash - s) + discount * slope * s` over `start <= s < cash`."""
    savings = np.maximum(start, cash - 1.0 / (_DISCOUNT * _BEQUEST_SLOPE))
    return np.log(cash - savings) + _DISCOUNT * _BEQUEST_SLOPE * savings


def _solved(*, model: Model, params: UserParams, period: int = 1) -> np.ndarray:
    """Value on the liquid nodes in the first category of a further state."""
    values = model.solve(params=params, log_level="off").values[period]["working"]
    return np.asarray(values).reshape(-1, _N_LIQUID)[0]


@pytest.mark.parametrize("further_axis", ["none", "state", "action"])
@pytest.mark.parametrize(
    ("position", "shift", "size"),
    [
        ("first node", 0, 1.4),
        ("first node", 0, -1.4),
        ("first node", 1, -1.4),
        ("inner node", -1, 1.4),
        ("inner node", 0, 1.4),
        ("inner node", 0, -1.4),
        ("inner node", 1, -1.4),
        ("last node", 0, -1.4),
    ],
)
@pytest.mark.parametrize(
    ("kinds", "sides"),
    [
        (("jump", "jump"), ("above", "above")),
        (("jump", "continuous_kink"), ("above", "above")),
        (("jump",), ("below",)),
        (("jump", "jump"), ("below", "above")),
        (("jump", "continuous_kink"), ("below", "above")),
    ],
)
def test_value_at_every_node_uses_the_budget_of_its_side(
    *,
    kinds: tuple[_Kind, ...],
    sides: tuple[_Side, ...],
    position: str,
    shift: Literal[-1, 0, 1],
    size: float,
    further_axis: _FurtherAxis,
) -> None:
    """A node on, just below or just above a jump gets the value of its own budget."""
    liquid = _liquid_nodes(start=1.0)
    cut = _shifted(node=liquid[_NODE_POSITIONS[position]], shift=shift)
    # The second breakpoint stays above the first one.
    second_cut = max(9.03, cut + 3.0)
    got = _solved(
        model=_model(
            budget=_budget(kinds=kinds, sides=sides), further_axis=further_axis
        ),
        params=_params(cut=cut, size=size, second_cut=second_cut),
    )
    expected = _last_value(
        cash=_cash(
            liquid=liquid,
            kinds=kinds,
            sides=sides,
            cut=cut,
            size=size,
            second_cut=second_cut,
        )
    )
    # Next to a kink the value is interpolated between points of the savings grid.
    np.testing.assert_allclose(got, expected, atol=1e-4)


@pytest.mark.parametrize("further_axis", ["none", "state", "action"])
@pytest.mark.parametrize("size", [1.4, -1.4])
@pytest.mark.parametrize("gap", [0.0, 3.0])
@pytest.mark.parametrize(
    ("kinds", "sides"),
    [
        (("jump", "jump"), ("above", "above")),
        (("jump", "continuous_kink"), ("above", "above")),
        (("jump",), ("below",)),
        (("jump", "jump"), ("below", "above")),
        (("continuous_kink", "jump"), ("below", "above")),
    ],
)
def test_saving_into_a_jump_on_a_node_earns_the_declared_side(
    *,
    kinds: tuple[_Kind, ...],
    sides: tuple[_Side, ...],
    size: float,
    gap: float,
    further_axis: _FurtherAxis,
) -> None:
    """The decision before the last one is the best choice across the jump on a node.

    With no gap the second breakpoint shares the threshold of the first one.
    """
    liquid = _liquid_nodes(start=1.0)
    cut = float(liquid[_NODE_POSITIONS["inner node"]])
    breakpoints = {"cut": cut, "size": size, "second_cut": cut + gap}
    got = _solved(
        model=_model(
            budget=_budget(kinds=kinds, sides=sides), further_axis=further_axis
        ),
        params=_params(**breakpoints),
        period=0,
    )
    cash = _cash(liquid=liquid, kinds=kinds, sides=sides, **breakpoints)
    around = [np.nextafter(cut, -np.inf), cut, np.nextafter(cut, np.inf)]
    savings = np.sort(np.concatenate([np.linspace(1.0, 26.0, 20_001), around]))
    continuation = _last_value(
        cash=_cash(liquid=savings, kinds=kinds, sides=sides, **breakpoints)
    )
    consumption = cash[:, None] - savings
    expected = np.where(
        consumption > 0.0,
        np.log(np.maximum(consumption, 1e-300)) + _DISCOUNT * continuation,
        -np.inf,
    ).max(axis=1)
    np.testing.assert_allclose(got, expected, atol=3e-3)


@pytest.mark.parametrize("further_axis", ["none", "state", "action"])
@pytest.mark.parametrize("cut", [0.0, 10.03])
@pytest.mark.parametrize("declared", ["below", "above"])
def test_a_jump_declared_on_the_wrong_side_is_refused(
    *, declared: _Side, cut: float, further_axis: _FurtherAxis
) -> None:
    """A budget that puts the threshold on the undeclared side raises an error."""
    actual: _Side = "above" if declared == "below" else "below"
    model = _model(
        budget=_budget(kinds=("jump",), sides=(actual,), declared_sides=(declared,)),
        start=0.0,
        further_axis=further_axis,
        probe_schedule="every_solve",
    )
    with pytest.raises(
        RegimeInitializationError, match=f'Declare `equality="{actual}"`'
    ):
        model.solve(params=_params(cut=cut, size=1.4), log_level="off")


@pytest.mark.parametrize("further_axis", ["none", "state", "action"])
@pytest.mark.parametrize("cut", [0.0, 10.03])
@pytest.mark.parametrize(
    ("kinds", "sides"),
    [
        (("jump",), ("below",)),
        (("jump", "continuous_kink"), ("above", "below")),
    ],
)
def test_a_jump_declared_on_its_own_side_passes_the_check(
    *,
    kinds: tuple[_Kind, ...],
    sides: tuple[_Side, ...],
    cut: float,
    further_axis: _FurtherAxis,
) -> None:
    """The check leaves the solved value of a correct declaration unchanged."""
    params = _params(cut=cut, size=1.4, second_cut=12.0)
    checked, unchecked = (
        _solved(
            model=_model(
                budget=_budget(kinds=kinds, sides=sides),
                start=0.0,
                further_axis=further_axis,
                probe_schedule=probe_schedule,
            ),
            params=params,
        )
        for probe_schedule in ("every_solve", "never")
    )
    np.testing.assert_array_equal(checked, unchecked)


def test_a_threshold_between_two_jumps_gets_a_budget_of_its_own() -> None:
    """Two jumps of opposite sides at one threshold leave it equal to neither side.

    The affinity check cannot look between the two and warns. The check of the sides
    accepts the budget.
    """
    model = _model(
        budget=_budget(kinds=("jump", "jump"), sides=("above", "below")),
        probe_schedule="every_solve",
        probe_failure="assume_declared",
    )
    liquid = _liquid_nodes(start=1.0)
    cut = float(liquid[40])
    with pytest.warns(UserWarning, match="could not verify"):
        got = _solved(model=model, params=_params(cut=cut, size=1.4, second_cut=cut))
    expected = _last_value(
        cash=_cash(
            liquid=liquid,
            kinds=("jump", "jump"),
            sides=("above", "below"),
            cut=cut,
            size=1.4,
            second_cut=cut,
        )
    )
    np.testing.assert_allclose(got, expected, atol=1e-4)
