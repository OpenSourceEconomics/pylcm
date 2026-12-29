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
from lcm import (
    AgeGrid,
    DiscreteGrid,
    LinSpacedGrid,
    Model,
    NormalIIDProcess,
    Phased,
    categorical,
)
from lcm.consumption_savings_regime import (
    ConsumptionSavingsRegime,
    LiquidMargin,
    post_decision_lower_bound,
)
from lcm.exceptions import RegimeInitializationError
from lcm.regime import Regime
from lcm.solvers import NBEGM, GridSearch
from lcm.typing import (
    Age,
    BoolND,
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
type _Breakpoints = dict[str, float]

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
_TWO_JUMPS: tuple[_Kind, ...] = ("jump", "jump")
_BOTH_ABOVE: tuple[_Side, ...] = ("above", "above")
_NO_HELPERS: frozendict[str, UserFunction] = frozendict()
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


def _next_liquid_with_noise(
    *, savings: ContinuousState, next_noise: ContinuousState
) -> ContinuousState:
    return savings + next_noise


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
    """Build cash on hand with up to three breakpoints and their declaration.

    The third one is a kink.
    """

    @lcm.piecewise_affine(
        output="resources",
        variable="liquid",
        breakpoints=tuple(
            lcm.affine_breakpoint(threshold=threshold, kind=kind, equality=side)
            for threshold, kind, side in zip(
                ("cut", "second_cut", "third_cut"),
                kinds,
                declared_sides or sides,
                strict=False,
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
        third_cut: float,
    ) -> FloatND:
        cash = liquid + _INCOME
        for threshold, change, kind, side in zip(
            (cut, second_cut, third_cut),
            (size, second_size, 0.0),
            kinds,
            sides,
            strict=False,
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


# A model holds its compiled programs, each in memory regions of its own. Keeping all
# models of this file exceeds a low `vm.max_map_count` and aborts the compiler.
@functools.lru_cache(maxsize=4)
def _model(
    *,
    budget: UserFunction,
    start: float = 1.0,
    further_axis: _FurtherAxis = "none",
    probe_schedule: Literal["first_solve", "every_solve", "never"] = "never",
    probe_failure: Literal["reject", "assume_declared"] = "reject",
    highest_savings: float = 26.0,
    helpers: frozendict[str, UserFunction] = _NO_HELPERS,
    next_liquid: UserFunction | Phased = _next_liquid,
    lower: UserFunction | None = None,
    noise: NormalIIDProcess | None = None,
    jump_read: Literal["one_sided", "bridged"] = "one_sided",
    rules: frozendict[str, UserFunction] = _NO_HELPERS,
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
        states={"liquid": liquid}
        | ({"kind": labels} if has_state else {})
        | ({} if noise is None else {"noise": noise}),
        actions={"consumption": LinSpacedGrid(start=0.005, stop=26.0, n_points=50)}
        | ({"work": labels} if has_action else {}),
        state_transitions={"liquid": next_liquid}
        | ({"kind": {"working": lcm.fixed_transition("kind")}} if has_state else {}),
        functions={
            "utility": utilities[further_axis],
            "resources": budget,
            "savings": _savings,
            "inverse_marginal_utility": _inverse_marginal_utility,
            **helpers,
        },
        constraints={
            "borrowing_limit": post_decision_lower_bound(
                margin=_MARGIN, lower=start if lower is None else lower
            ),
            **rules,
        },
        liquid=_MARGIN,
        solver=NBEGM(
            savings_grid=LinSpacedGrid(
                start=start, stop=highest_savings, n_points=1601
            ),
            probe_schedule=probe_schedule,
            probe_failure=probe_failure,
            jump_read=jump_read,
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
    *,
    cut: float,
    size: float,
    second_cut: float = 9.03,
    second_size: float = -0.5,
    third_cut: float = 16.0,
    return_cut: float | None = None,
    limit: float | None = None,
) -> UserParams:
    return {
        "discount_factor": _DISCOUNT,
        "working": {
            "resources": {
                "cut": cut,
                "size": size,
                "second_cut": second_cut,
                "second_size": second_size,
                "third_cut": third_cut,
            }
        }
        | ({} if return_cut is None else {"next_liquid": {"return_cut": return_cut}})
        | ({} if limit is None else {"borrowing_limit_lower": {"limit": limit}}),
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
    third_cut: float = 16.0,
) -> np.ndarray:
    """Cash on hand written with NumPy, independent of the model function."""
    cash = np.asarray(liquid, dtype=float) + _INCOME
    for threshold, change, kind, side in zip(
        (cut, second_cut, third_cut),
        (size, second_size, 0.0),
        kinds,
        sides,
        strict=False,
    ):
        if kind == "continuous_kink":
            cash = cash - _KINK_SLOPE * np.maximum(liquid - threshold, 0.0)
        else:
            upper = liquid >= threshold if side == "above" else liquid > threshold
            cash = cash + np.where(upper, change, 0.0)
    return cash


def _last_value(
    *, cash: np.ndarray, start: float = 1.0, highest_savings: float = 26.0
) -> np.ndarray:
    """Maximum of `log(cash - s) + discount * slope * s` over the affordable savings."""
    savings = np.clip(cash - 1.0 / (_DISCOUNT * _BEQUEST_SLOPE), start, highest_savings)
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
        ("last node", -1, -1.4),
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


@pytest.mark.parametrize("spacings", [2, 3, 4, 16])
def test_saving_into_a_narrow_interval_between_two_jumps(spacings: int) -> None:
    """A transfer paid only between two close jumps is reached by saving in between.

    With a further state the solution holds the value on both sides of each jump, so no
    grid point has to lie in the interval.
    """
    dtype = canonical_float_dtype()
    cut = float(dtype(5.005))
    size = 8.0
    breakpoints = {
        "cut": cut,
        "size": size,
        "second_cut": cut + spacings * float(np.spacing(dtype(cut))),
        "second_size": -size,
    }
    sides: tuple[_Side, ...] = ("above", "above")
    got = _solved(
        model=_model(
            budget=_budget(kinds=("jump", "jump"), sides=sides),
            further_axis="state",
        ),
        params=_params(**breakpoints),
        period=0,
    )
    liquid = _liquid_nodes(start=1.0)
    cash = _cash(liquid=liquid, kinds=("jump", "jump"), sides=sides, **breakpoints)
    savings = np.sort(np.append(np.linspace(1.0, 26.0, 20_001), cut))
    continuation = _last_value(
        cash=_cash(liquid=savings, kinds=("jump", "jump"), sides=sides, **breakpoints)
    )
    consumption = cash[:, None] - savings
    expected = np.where(
        consumption > 0.0,
        np.log(np.maximum(consumption, 1e-300)) + _DISCOUNT * continuation,
        -np.inf,
    )
    assert np.any(savings[expected.argmax(axis=1)] == cut)
    np.testing.assert_allclose(got, expected.max(axis=1), atol=3e-3)


def _narrow(*, first: float, second: float, second_size: float = -8.0) -> _Breakpoints:
    """Breakpoints of a transfer of 8 that starts at `first` and falls at `second`."""
    return {
        "cut": first,
        "size": 8.0,
        "second_cut": second,
        "second_size": second_size,
    }


def _first_value(
    *, cash: np.ndarray, savings: np.ndarray, continuation: np.ndarray
) -> np.ndarray:
    """Dense maximisation over savings with the closed form as the continuation."""
    consumption = cash[:, None] - savings
    return np.where(
        consumption > 0.0,
        np.log(np.maximum(consumption, 1e-300)) + _DISCOUNT * continuation,
        -np.inf,
    ).max(axis=1)


def _value_before_narrow_transfer(
    *,
    cash: np.ndarray,
    breakpoints: _Breakpoints,
    kinds: tuple[_Kind, ...] = _TWO_JUMPS,
    lower: tuple[float, float] = (1.0, 1.0),
) -> np.ndarray:
    """Value of a decision after which the transfer between the thresholds is paid.

    `lower` holds the borrowing limits of this decision and of the next one.
    """
    cuts = np.asarray([breakpoints["cut"], breakpoints["second_cut"]])
    savings = np.concatenate(
        [
            np.linspace(lower[0], lower[0] + 25.0, 20_001),
            cuts,
            np.nextafter(cuts, -np.inf),
        ]
    )
    return _first_value(
        cash=cash,
        savings=savings,
        continuation=_last_value(
            cash=_cash(
                liquid=np.minimum(savings, _STOP),
                kinds=kinds,
                sides=("above",) * len(kinds),
                **breakpoints,
            ),
            start=lower[1],
            highest_savings=lower[1] + 25.0,
        ),
    )


@pytest.mark.parametrize("further_axis", ["none", "action"])
@pytest.mark.parametrize(
    "breakpoints",
    [
        pytest.param(_narrow(first=5.005, second=5.015), id="up 8, down 8"),
        pytest.param(
            _narrow(first=5.005, second=5.015, second_size=-4.0), id="up 8, down 4"
        ),
        pytest.param(_narrow(first=1.22, second=1.23), id="first cell"),
        pytest.param(_narrow(first=19.98, second=19.99), id="last cell"),
    ],
)
def test_a_transfer_paid_only_between_two_grid_points_is_a_choice(
    *, breakpoints: _Breakpoints, further_axis: _FurtherAxis
) -> None:
    """The decision before saves into an interval that holds no liquid grid point."""
    got = _solved(
        model=_model(
            budget=_budget(kinds=_TWO_JUMPS, sides=_BOTH_ABOVE),
            further_axis=further_axis,
        ),
        params=_params(**breakpoints),
        period=0,
    )
    cash = _cash(
        liquid=_liquid_nodes(start=1.0),
        kinds=_TWO_JUMPS,
        sides=_BOTH_ABOVE,
        **breakpoints,
    )
    expected = _value_before_narrow_transfer(cash=cash, breakpoints=breakpoints)
    np.testing.assert_allclose(got, expected, atol=3e-3)


def _limit_of_one() -> FloatND:
    return jnp.asarray(1.0)


def _limit_from_parameter_and_age(*, limit: float, age: Age) -> FloatND:
    return limit + 0.5 * jnp.asarray(age)


@pytest.mark.parametrize(
    ("function", "limit", "further_axis", "kinds", "cases"),
    [
        pytest.param(
            _limit_of_one,
            None,
            "action",
            ("jump",),
            (_narrow(first=9.03, second=16.0),),
            id="constant",
        ),
        pytest.param(
            _limit_from_parameter_and_age,
            1.0,
            "none",
            _TWO_JUMPS,
            (
                _narrow(first=9.0, second=12.0),
                _narrow(first=5.005, second=5.015),
                _narrow(first=5.005, second=5.015, second_size=-4.0),
            ),
            id="parameter and age",
        ),
    ],
)
def test_a_limit_given_as_a_function_keeps_both_sides_of_each_jump(
    *,
    function: UserFunction,
    limit: float | None,
    further_axis: _FurtherAxis,
    kinds: tuple[_Kind, ...],
    cases: tuple[_Breakpoints, ...],
) -> None:
    """With a borrowing limit that is a function, savings can end next to a jump."""
    sides: tuple[_Side, ...] = ("above",) * len(kinds)
    model = _model(
        budget=_budget(kinds=kinds, sides=sides),
        further_axis=further_axis,
        lower=function,
    )
    for breakpoints in cases:
        got = _solved(model=model, params=_params(**breakpoints, limit=limit), period=0)
        expected = _value_before_narrow_transfer(
            cash=_cash(
                liquid=_liquid_nodes(start=1.0),
                kinds=kinds,
                sides=sides,
                **breakpoints,
            ),
            breakpoints=breakpoints,
            kinds=kinds,
            lower=(1.0, 1.0 if limit is None else 1.5),
        )
        np.testing.assert_allclose(got, expected, atol=3e-3)


_NOISE = NormalIIDProcess(
    n_points=3, gauss_hermite=True, mu=0.0, sigma=0.1, simulated_draws="nodes"
)


@pytest.mark.parametrize(
    ("further_axis", "kinds", "noise", "next_liquid", "jump_read"),
    [
        pytest.param(
            "action",
            ("jump",),
            _NOISE,
            _next_liquid_with_noise,
            "one_sided",
            id="shock and action",
        ),
        pytest.param(
            "none",
            ("jump",),
            _NOISE,
            Phased(solve=_next_liquid, simulate=_next_liquid_with_noise),
            "bridged",
            id="shock in the simulation only",
        ),
    ],
)
def test_a_limit_given_as_a_function_has_the_values_of_the_same_number(
    *,
    further_axis: _FurtherAxis,
    kinds: tuple[_Kind, ...],
    noise: NormalIIDProcess | None,
    next_liquid: UserFunction | Phased,
    jump_read: Literal["one_sided", "bridged"],
) -> None:
    """The jump is at a grid point.

    The two read the last value along different points, hence the tolerance.
    """
    cut = float(_liquid_nodes(start=1.0)[_NODE_POSITIONS["inner node"]])
    got, expected = (
        _solved(
            model=_model(
                budget=_budget(kinds=kinds, sides=("above",) * len(kinds)),
                further_axis=further_axis,
                lower=lower,
                noise=noise,
                next_liquid=next_liquid,
                jump_read=jump_read,
            ),
            params=_params(cut=cut, size=4.0, second_cut=cut + 0.1),
            period=0,
        )
        for lower in (_limit_of_one, None)
    )
    np.testing.assert_allclose(got, expected, atol=1e-3)


def _is_high(*, work: DiscreteAction) -> BoolND:
    return work.astype(bool)


def _not_high(*, is_high: BoolND) -> BoolND:
    return ~is_high


def _work_is_low(*, work: DiscreteAction) -> BoolND:
    return work == _Label.low


def test_a_constraint_may_read_a_helper_that_uses_array_methods_of_an_action() -> None:
    got, expected = (
        _solved(
            model=_model(
                budget=_resources_without_jump,
                further_axis="action",
                helpers=helpers,
                rules=frozendict({"work_is_low": rule}),
            ),
            params={"discount_factor": _DISCOUNT},
        )
        for helpers, rule in (
            (frozendict({"is_high": _is_high}), _not_high),
            (_NO_HELPERS, _work_is_low),
        )
    )
    np.testing.assert_array_equal(got, expected)


@categorical(ordered=False)
class _PairId:
    young: ScalarInt
    old: ScalarInt
    dead: ScalarInt


@lcm.piecewise_affine(
    output="resources",
    variable="liquid",
    breakpoints=(lcm.affine_breakpoint(threshold="limit", kind="jump"),),
)
def _resources_declaring_the_next_jump(
    *, liquid: ContinuousState, limit: float
) -> FloatND:
    return liquid + _INCOME + 0.0 * limit


@lcm.piecewise_affine(
    output="resources",
    variable="liquid",
    breakpoints=(lcm.affine_breakpoint(threshold="limit", kind="jump"),),
)
def _resources_with_income(
    *, liquid: ContinuousState, limit: float, income: float
) -> FloatND:
    return liquid + income + 0.0 * limit


def _resources_without_jump(liquid: ContinuousState) -> FloatND:
    return liquid + _INCOME


def _resources_with_untracked_jump(*, liquid: ContinuousState, limit: float) -> FloatND:
    return liquid + _INCOME + jnp.where(liquid >= limit, 8.0, 0.0)


def _deciding_regime(
    *,
    resources: UserFunction,
    solver: NBEGM | GridSearch,
    has_state: bool = False,
    lower: float | UserFunction = 1.0,
    noise: NormalIIDProcess | None = None,
    helpers: frozendict[str, UserFunction] = _NO_HELPERS,
) -> ConsumptionSavingsRegime:
    inverse: dict[str, UserFunction] = (
        {"inverse_marginal_utility": _inverse_marginal_utility}
        if isinstance(solver, NBEGM)
        else {}
    )
    return ConsumptionSavingsRegime(
        states={"liquid": LinSpacedGrid(start=1.0, stop=_STOP, n_points=_N_LIQUID)}
        | ({"kind": DiscreteGrid(category_class=_Label)} if has_state else {})
        | ({} if noise is None else {"noise": noise}),
        actions={"consumption": LinSpacedGrid(start=0.005, stop=26.0, n_points=5201)},
        state_transitions={
            "liquid": _next_liquid if noise is None else _next_liquid_with_noise
        }
        | ({"kind": {"young": lcm.fixed_transition("kind")}} if has_state else {}),
        functions={
            "utility": _utility_of_kind if has_state else _utility,
            "resources": resources,
            "savings": _savings,
            **inverse,
            **helpers,
        },
        constraints={
            "borrowing_limit": post_decision_lower_bound(margin=_MARGIN, lower=lower)
        },
        liquid=_MARGIN,
        solver=solver,
    )


def _value_of_young(
    *,
    young: ConsumptionSavingsRegime,
    old: ConsumptionSavingsRegime,
    params: UserParams,
) -> np.ndarray:
    """Value of the first of two regimes in the first category of a further state."""
    model = Model(
        regimes={
            "young": young,
            "old": old,
            "dead": Regime(
                states={"liquid": old.states["liquid"]},
                functions={"utility": _bequest},
            ),
        },
        regime_id_class=_PairId,
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        initial_nodes={0: "young"},
        edges={"young": {"old": 0}, "old": {"dead": 1}},
    )
    solution = model.solve(
        params={"discount_factor": _DISCOUNT, **params}, log_level="off"
    )
    return np.asarray(solution.values[0]["young"]).reshape(-1, _N_LIQUID)[0]


_NBEGM = NBEGM(savings_grid=LinSpacedGrid(start=1.0, stop=26.0, n_points=1601))


@pytest.mark.parametrize("has_state", [False, True])
def test_another_nbegm_regime_saves_into_a_narrow_transfer_of_the_next(
    *, has_state: bool
) -> None:
    """An earlier NBEGM regime sees the interval that holds no liquid grid point.

    Without a further state the earlier regime declares both thresholds, at which its
    own budget does not change. With one, a point of its savings grid lies inside.
    """
    breakpoints = _narrow(first=5.01, second=5.02)
    unchanged = breakpoints | {"size": 0.0, "second_size": 0.0}
    budget = _budget(kinds=_TWO_JUMPS, sides=_BOTH_ABOVE)
    got = _value_of_young(
        young=_deciding_regime(
            resources=_resources_without_jump if has_state else budget,
            solver=_NBEGM,
            has_state=has_state,
        ),
        old=_deciding_regime(resources=budget, solver=_NBEGM),
        params={"old": _params(**breakpoints)["working"]}
        | ({} if has_state else {"young": _params(**unchanged)["working"]}),
    )
    expected = _value_before_narrow_transfer(
        cash=_liquid_nodes(start=1.0) + _INCOME, breakpoints=breakpoints
    )
    np.testing.assert_allclose(got, expected, atol=3e-3)


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize("lower", [1.0, _limit_of_one])
@pytest.mark.parametrize(
    ("kinds", "cut", "declared", "savings", "noise"),
    [
        # Grid points of the next regime are at 9.075, 9.3125 and 10.5.
        pytest.param(("jump", "continuous_kink"), 9.13, 9.13, 9.19, None, id="kink"),
        pytest.param(("jump",), 9.2, 5.0, 9.2, _NOISE, id="shock"),
        # Both regimes declare the jump.
        pytest.param(("jump",), 10.5, 10.5, 10.5, _NOISE, id="shared jump"),
        pytest.param(("jump",), 10.5, 10.5, 10.6, _NOISE, id="above shared jump"),
        pytest.param(("jump",), 10.55, 10.55, 10.6, _NOISE, id="shared jump off grid"),
    ],
)
def test_savings_next_to_a_jump_get_the_value_of_the_right_side(
    *,
    lower: float | UserFunction,
    kinds: tuple[_Kind, ...],
    cut: float,
    declared: float,
    savings: float,
    noise: NormalIIDProcess | None,
) -> None:
    """The first of two regimes can only save the amount that its limit prescribes.

    By then resources of the next regime have jumped up by 8. The kink follows before
    the next grid point. By hand, with a consumption of 0.05 in the first regime.
    """
    size, kink = 8.0, 9.25
    node = 60
    resources = savings + 0.05
    income = resources - float(_liquid_nodes(start=1.0)[node])
    value = _value_of_young(
        young=_deciding_regime(
            resources=_resources_with_income,
            solver=NBEGM(
                savings_grid=LinSpacedGrid(start=savings, stop=26.0, n_points=101)
            ),
            lower=savings,
        ),
        old=_deciding_regime(
            resources=_budget(kinds=kinds, sides=("above",) * len(kinds)),
            solver=_NBEGM,
            lower=lower,
            noise=noise,
        ),
        params={
            "young": {"resources": {"limit": declared, "income": income}},
            "old": _params(cut=cut, size=size, second_cut=kink)["working"],
        },
    )[node]
    # The noise has mean zero and the last value is linear, so it drops out.
    consumption = 1.0 / (_DISCOUNT * _BEQUEST_SLOPE)
    cash = savings + _INCOME + size
    next_value = np.log(consumption) + _DISCOUNT * _BEQUEST_SLOPE * (cash - consumption)
    expected = np.log(0.05) + _DISCOUNT * next_value
    np.testing.assert_allclose(value, expected, atol=3e-3)


_SHARED_JUMP = 10.5
_UP_TO_THE_JUMP = lcm.case_boundary(
    condition=lcm.ref("liquid") <= _SHARED_JUMP, kind="jump"
)


@lcm.piece(output="subsidy", when=_UP_TO_THE_JUMP)
def _subsidy_up_to_the_jump() -> FloatND:
    return jnp.asarray(9.625)


@lcm.piece(output="subsidy", otherwise=_UP_TO_THE_JUMP)
def _subsidy_above_the_jump() -> FloatND:
    return jnp.asarray(9.75)


def _one_number_below(value: float) -> float:
    dtype = canonical_float_dtype()
    return float(np.nextafter(dtype(value), dtype(-np.inf)))


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize(
    "case", ["at the jump", "above the jump", "just below the jump", "two jumps"]
)
def test_savings_at_a_shared_jump_get_the_value_that_the_next_regime_pays(
    *, case: str
) -> None:
    """The first of two regimes saves the least it can, at or next to the jump.

    - At the jump: the first regime counts the jump point to the lower side of its own
      budget. The next regime has already lost 1.5 of its resources there.
    - Above the jump: both regimes count the jump point to the lower side.
    - Just below: the next regime cannot act at the grid point before the jump, but it
      can act just below the jump, where it still has 0.0625 more.
    - Two jumps: resources rise by 1 at the jump and fall by 2 just above it.
    """
    savings, resources, next_lower, next_change = {
        "at the jump": (_SHARED_JUMP, 10.625, 1.0, -1.5),
        "above the jump": (10.6, 10.625, 1.0, -1.5),
        "just below the jump": (
            _one_number_below(_SHARED_JUMP),
            10.53125,
            13.375,
            0.0,
        ),
        "two jumps": (_SHARED_JUMP, 10.625, 1.0, 1.0),
    }[case]
    solver = NBEGM(savings_grid=LinSpacedGrid(start=savings, stop=26.0, n_points=101))
    if case in ("at the jump", "above the jump"):
        young = _deciding_regime(
            resources=lcm.cash_on_hand_with_subsidy,
            solver=solver,
            lower=savings,
            helpers=frozendict(
                {
                    "split": _UP_TO_THE_JUMP,
                    "subsidy_up_to_the_jump": _subsidy_up_to_the_jump,
                    "subsidy_above_the_jump": _subsidy_above_the_jump,
                }
            ),
        )
        young_params: UserParams = {}
    else:
        young = _deciding_regime(
            resources=_resources_with_income, solver=solver, lower=savings
        )
        young_params = {
            "young": {"resources": {"limit": _SHARED_JUMP, "income": resources - 1.0}}
        }
    if case == "two jumps":
        # The second threshold belongs to the lower side, so the jump lies just above.
        sides: tuple[_Side, ...] = ("above", "below")
        old_params = _params(
            cut=_SHARED_JUMP, size=1.0, second_cut=_SHARED_JUMP, second_size=-2.0
        )
    else:
        sides = ("below" if case == "above the jump" else "above",)
        old_params = _params(
            cut=_SHARED_JUMP, size=-0.0625 if case == "just below the jump" else -1.5
        )
    value = _value_of_young(
        young=young,
        old=_deciding_regime(
            resources=_budget(kinds=("jump",) * len(sides), sides=sides),
            solver=NBEGM(
                savings_grid=LinSpacedGrid(start=next_lower, stop=26.0, n_points=1601)
            ),
            lower=next_lower,
            noise=_NOISE,
        ),
        params={**young_params, "old": old_params["working"]},
    )[0]
    # By hand: the last value is linear and the noise has mean zero.
    slope = _DISCOUNT * _BEQUEST_SLOPE
    cash = savings + _INCOME + next_change
    next_savings = max(next_lower, cash - 1.0 / slope)
    next_value = np.log(cash - next_savings) + slope * next_savings
    expected = np.log(resources - savings) + _DISCOUNT * next_value
    np.testing.assert_allclose(value, expected, atol=3e-3)


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize("declared", [10.6, 10.7])
@pytest.mark.parametrize("side", ["above", "below"])
@pytest.mark.parametrize("cut", [10.5, 10.55])
def test_a_jump_of_the_next_regime_below_a_declared_point_is_not_a_slope(
    *, cut: float, side: _Side, declared: float
) -> None:
    """The first of two regimes declares a point just above a jump of the next one.

    It does not declare that jump. The liquid grid has points at 10.5 and 10.7375.
    """
    size = 8.0
    got = _value_of_young(
        young=_deciding_regime(
            resources=_resources_declaring_the_next_jump, solver=_NBEGM
        ),
        old=_deciding_regime(
            resources=_budget(kinds=("jump",), sides=(side,)),
            solver=_NBEGM,
            noise=_NOISE,
        ),
        params={
            "young": {"resources": {"limit": declared}},
            "old": _params(cut=cut, size=size)["working"],
        },
    )
    savings = np.unique(np.append(np.linspace(1.0, 26.0, 20_001), cut))
    is_upper = savings >= cut if side == "above" else savings > cut
    expected = _first_value(
        cash=_liquid_nodes(start=1.0) + _INCOME,
        savings=savings,
        continuation=_last_value(cash=savings + _INCOME + size * is_upper),
    )
    # The read next to the declared point stays at the nearest point of the grid, so a
    # value can be too low, but not too high.
    assert np.max(got - expected) < 1e-3
    assert np.min(got - expected) > -0.07


def test_a_jump_of_the_next_regime_declared_in_this_regime_is_a_choice() -> None:
    """An NBEGM regime saves up to a jump of the next regime that its budget declares.

    The next regime is solved by grid search and cannot declare the jump. The budget of
    the NBEGM regime does not change at the threshold.
    """
    limit = 5.005
    budget = {"resources": {"limit": limit}}
    got = _value_of_young(
        young=_deciding_regime(
            resources=_resources_declaring_the_next_jump, solver=_NBEGM
        ),
        old=_deciding_regime(
            resources=_resources_with_untracked_jump, solver=GridSearch()
        ),
        params={"young": budget, "old": budget},
    )
    savings = np.append(np.linspace(1.0, 26.0, 20_001), limit)
    expected = _first_value(
        cash=_liquid_nodes(start=1.0) + _INCOME,
        savings=savings,
        continuation=_last_value(cash=savings + _INCOME + 8.0 * (savings >= limit)),
    )
    np.testing.assert_allclose(got, expected, atol=1e-2)


@pytest.mark.parametrize("further_axis", ["none", "state", "action"])
@pytest.mark.parametrize("sides", [("below", "above"), ("above", "below")])
def test_two_jumps_at_one_threshold_and_a_kink_solve_in_either_order(
    *, sides: tuple[_Side, _Side], further_axis: _FurtherAxis
) -> None:
    """The order in which two jumps of different sides are declared does not matter."""
    kinds: tuple[_Kind, ...] = ("jump", "jump", "continuous_kink")
    liquid = _liquid_nodes(start=1.0)
    cut = float(liquid[40])
    breakpoints = {"cut": cut, "size": 1.4, "second_cut": cut, "second_size": -0.5}
    got = _solved(
        model=_model(
            budget=_budget(kinds=kinds, sides=(*sides, "above")),
            further_axis=further_axis,
        ),
        params=_params(**breakpoints),
    )
    expected = _last_value(
        cash=_cash(liquid=liquid, kinds=kinds, sides=(*sides, "above"), **breakpoints)
    )
    np.testing.assert_allclose(got, expected, atol=1e-4)


@pytest.mark.parametrize("further_axis", ["none", "state", "action"])
@pytest.mark.parametrize("kinds", [("jump",), ("jump", "continuous_kink")])
def test_the_highest_savings_node_is_a_choice_on_both_sides_of_a_jump(
    *, kinds: tuple[_Kind, ...], further_axis: _FurtherAxis
) -> None:
    """Where the best saving lies above the savings grid, its last node is chosen."""
    sides: tuple[_Side, ...] = ("above", "above")
    liquid = _liquid_nodes(start=1.0)
    got = _solved(
        model=_model(
            budget=_budget(kinds=kinds, sides=sides[: len(kinds)]),
            further_axis=further_axis,
            highest_savings=4.0,
        ),
        params=_params(cut=15.03, size=1.4, second_cut=18.0),
    )
    cash = _cash(
        liquid=liquid, kinds=kinds, sides=sides, cut=15.03, size=1.4, second_cut=18.0
    )
    expected = _last_value(cash=cash, highest_savings=4.0)
    np.testing.assert_allclose(got, expected, atol=1e-4)


@pytest.mark.parametrize("further_axis", ["none", "state", "action"])
def test_two_jumps_one_number_apart_pass_the_check_of_the_sides(
    further_axis: _FurtherAxis,
) -> None:
    """A second jump next to the first one is not read as a wrong declared side.

    The affinity check cannot look between the two and warns.
    """
    cut = float(_liquid_nodes(start=1.0)[40])
    params = _params(
        cut=cut,
        size=0.5,
        second_cut=_shifted(node=canonical_float_dtype()(cut), shift=1),
        second_size=2.0,
    )
    with pytest.warns(UserWarning, match="could not verify"):
        checked, unchecked = (
            _solved(
                model=_model(
                    budget=_budget(kinds=("jump", "jump"), sides=("above", "above")),
                    further_axis=further_axis,
                    probe_schedule=probe_schedule,
                    probe_failure="assume_declared",
                ),
                params=params,
            )
            for probe_schedule in ("every_solve", "never")
        )
    np.testing.assert_array_equal(checked, unchecked)


def _gross(*, liquid: ContinuousState, rate: float, shift: float) -> FloatND:
    return rate * liquid + shift


@lcm.piecewise_affine(
    output="transfer",
    variable="gross",
    breakpoints=(lcm.affine_breakpoint(threshold="limit", kind="jump"),),
)
def _transfer(*, gross: FloatND, limit: float, amount: float) -> FloatND:
    return jnp.where(gross >= limit, amount, 0.0)


def _resources_with_transfer(*, liquid: ContinuousState, transfer: FloatND) -> FloatND:
    return liquid + _INCOME + transfer


@pytest.mark.parametrize("rate", [1.0, -1.0, 0.5, 2.0])
def test_a_node_gets_the_side_that_its_rounded_derived_variable_has(
    rate: float,
) -> None:
    """The test `gross >= limit` decides the transfer, also where `gross` is rounded."""
    dtype = canonical_float_dtype()
    liquid = _liquid_nodes(start=1.0)
    node = liquid[8]
    # `rate * node + shift` rounds to `limit`, and `(limit - shift) / rate` is not the
    # node.
    shift = dtype(rate) * np.nextafter(dtype(16.0), dtype(0.0))
    limit = dtype(rate) * node + shift
    assert (limit - shift) / dtype(rate) != node
    got = _solved(
        model=_model(
            budget=_resources_with_transfer,
            further_axis="state",
            helpers=frozendict({"gross": _gross, "transfer": _transfer}),
        ),
        params={
            "discount_factor": _DISCOUNT,
            "working": {
                "gross": {"rate": rate, "shift": float(shift)},
                "transfer": {"limit": float(limit), "amount": 4.0},
            },
        },
    )
    transfer = np.where(dtype(rate) * liquid + shift >= limit, 4.0, 0.0)
    np.testing.assert_allclose(
        got, _last_value(cash=liquid + _INCOME + transfer), atol=1e-4
    )


def test_the_lowest_node_keeps_the_side_that_its_rounded_derived_variable_has() -> None:
    """The budget of the narrow interval at the lowest node is read on the node's side.

    The jump lies a few floating-point steps above the lowest node, and the derived
    variable halfway to it already rounds to the threshold.
    """
    dtype = canonical_float_dtype()
    liquid = _liquid_nodes(start=1.0)
    step = np.spacing(dtype(16.0))
    shift = dtype(16.0) + step
    limit = dtype(17.0) + 2 * step
    assert liquid[0] + shift < limit
    assert dtype(1.0) + step / 2 + shift == limit
    got = _solved(
        model=_model(
            budget=_resources_with_transfer,
            further_axis="state",
            helpers=frozendict({"gross": _gross, "transfer": _transfer}),
        ),
        params={
            "discount_factor": _DISCOUNT,
            "working": {
                "gross": {"rate": 1.0, "shift": float(shift)},
                "transfer": {"limit": float(limit), "amount": 4.0},
            },
        },
    )
    transfer = np.where(liquid + shift >= limit, 4.0, 0.0)
    np.testing.assert_allclose(
        got, _last_value(cash=liquid + _INCOME + transfer), atol=1e-4
    )


@lcm.piecewise_affine(
    output="transfer",
    variable="gross",
    breakpoints=(lcm.affine_breakpoint(threshold="limit", kind="jump"),),
)
def _steep_transfer(*, gross: FloatND, limit: float, steepness: float) -> FloatND:
    return steepness * (gross - limit) - jnp.where(gross >= limit, 1.0, 0.0)


def _resources_with_scaled_transfer(
    *, liquid: ContinuousState, transfer: FloatND, scale: float
) -> FloatND:
    return liquid + _INCOME + scale * transfer


def test_the_check_of_the_sides_accepts_a_jump_as_large_as_one_step_of_the_slope() -> (
    None
):
    """The check does not mistake the slope of the schedule for a wrong side.

    The transfer rises by one from one floating-point number to the next and falls by
    one at the jump, so its value at the threshold equals the one just below.
    """
    cut = 2.5
    step = float(np.spacing(canonical_float_dtype()(cut)))
    params = {
        "discount_factor": _DISCOUNT,
        "working": {
            "gross": {"rate": 1.0, "shift": 0.0},
            "transfer": {"limit": cut, "steepness": 1.0 / step},
            "resources": {"scale": step},
        },
    }
    got = _solved(
        model=_model(
            budget=_resources_with_scaled_transfer,
            further_axis="state",
            probe_schedule="every_solve",
            highest_savings=_STOP,
            helpers=frozendict({"gross": _gross, "transfer": _steep_transfer}),
        ),
        params=params,
    )
    cash = _liquid_nodes(start=1.0).astype(float) * 2.0 + _INCOME - cut
    expected = _last_value(cash=cash, highest_savings=_STOP)
    np.testing.assert_allclose(got, expected, atol=1e-4)


def _next_liquid_halved_below_cut(
    *, savings: ContinuousState, liquid: ContinuousState, return_cut: float
) -> ContinuousState:
    return jnp.where(liquid >= return_cut, savings, 0.5 * savings)


@pytest.mark.parametrize("position", ["inner node", "last node"])
def test_a_law_that_changes_at_the_jump_uses_affordable_savings_only(
    position: str,
) -> None:
    """A jump one float below a grid point does not make unaffordable savings a choice.

    The return on savings changes at the jump as well, so each side has a continuation
    of its own.
    """
    liquid = _liquid_nodes(start=1.0)
    cut = _shifted(node=liquid[_NODE_POSITIONS[position]], shift=-1)
    got = _solved(
        model=_model(
            budget=_budget(kinds=("jump",), sides=("above",)),
            further_axis="state",
            next_liquid=_next_liquid_halved_below_cut,
        ),
        params={
            "discount_factor": _DISCOUNT,
            "working": {
                "next_liquid": {"return_cut": cut},
                "resources": {
                    "cut": cut,
                    "size": -2.0,
                    "second_cut": 0.0,
                    "second_size": 0.0,
                    "third_cut": 0.0,
                },
            },
        },
    )
    cash = _cash(liquid=liquid, kinds=("jump",), sides=("above",), cut=cut, size=-2.0)
    savings = np.linspace(1.0, 26.0, 25_001)
    share = np.where(liquid >= cut, 1.0, 0.5)[:, None]
    consumption = cash[:, None] - savings
    expected = np.where(
        consumption > 0.0,
        np.log(np.maximum(consumption, 1e-300))
        + _DISCOUNT * _BEQUEST_SLOPE * share * savings,
        -np.inf,
    ).max(axis=1)
    np.testing.assert_allclose(got, expected, atol=1e-4)


@pytest.mark.parametrize("cut", [1.75, 2.77, 5.005])
@pytest.mark.parametrize("size", [1.4, -1.4])
def test_simulated_savings_up_to_a_jump_end_on_the_side_that_pays(
    *, size: float, cut: float
) -> None:
    """Rounding of consumption does not carry a saver across the jump.

    The simulation computes savings as resources minus consumption. Whoever saves up to
    the jump has to reach the side with the higher budget.
    """
    model = _model(
        budget=_budget(kinds=("jump",), sides=("above",)), further_axis="state"
    )
    n_agents = 400
    panel = model.simulate(
        params=_params(cut=cut, size=size),
        initial_conditions={
            "liquid": jnp.linspace(1.3, 19.7, n_agents),
            "kind": jnp.zeros(n_agents, dtype=jnp.int32),
            "age": jnp.zeros(n_agents),
            "regime_id": jnp.full(n_agents, RegimeId.working, dtype=jnp.int32),
        },
        log_level="off",
        seed=0,
        use_categorical_codes=True,
    ).to_dataframe()
    reached = panel.loc[panel["period"] == 1, "liquid"].to_numpy()
    threshold = canonical_float_dtype()(cut)
    at_the_jump = reached[np.abs(reached - threshold) < 1e-3]
    assert at_the_jump.size > 0
    assert np.all(at_the_jump >= threshold if size > 0.0 else at_the_jump < threshold)
