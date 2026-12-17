"""User functions may return Python scalars where the engine expects arrays.

A felicity (under grid search and every endogenous-grid family), a constraint,
a next state, a regime-transition probability, a stochastic weight, a composition action
utility adjustment, composition action availability, a gate predicate, a
fallback projection, a joint-transition output or probability, a current-IID
law parameter and a borrowing floor may each return `0`, `0.0`, `True` or an
array. Each solves and simulates to the same values as its array-returning
twin, at the active precision.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, cast

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from lcm import (
    AgeGrid,
    ByAge,
    CompositionAction,
    Destination,
    DiscreteGrid,
    Gate,
    InitialNodes,
    IrregSpacedGrid,
    JointTransition,
    LinSpacedGrid,
    MemberRoute,
    Model,
    ProjectedRegimeValue,
    Regime,
    StochasticTransition,
    Transition,
    categorical,
    fixed_transition,
    post_decision_lower_bound,
    ref,
)
from lcm.certainty_equivalent import (
    CertaintyEquivalent,
    LinearExpectation,
    PowerMean,
)
from lcm.collective import CollectiveUtility
from lcm.composition_actions import PCOnActions
from lcm.exceptions import InvalidFunctionOutputError, InvalidValueFunctionError
from lcm.regime import StateTransitionEntry
from lcm.shocks import Discrete, GaussHermite, Normal, Product, ShockGroup
from lcm.transition import TransitionLaw
from lcm.typing import (
    BoolND,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    IntND,
    ScalarInt,
    UserFunction,
    UserFunctionResult,
)
from tests.collective_fixtures import (
    AGES,
    STATELESS_TARGET_V_PERIOD_0,
    STATELESS_TARGET_V_TERMINAL,
    CoupleRegimeId,
    make_stateless_collective_target_model,
)
from tests.constraints.test_dynamic_lower_bound import LIQUID
from tests.constraints.test_dynamic_lower_bound import _model as _floor_model
from tests.solution import test_egm_model_validation as egm_fixture
from tests.test_models import dcegm_paper_twin as dcegm_twin
from tests.test_models import nbegm_tax_toy as tax_toy
from tests.test_models.nbegm_common import make_alive_dead_model, resolve_solver


@categorical(ordered=False)
class RegimeId:
    alive: ScalarInt
    final: ScalarInt


@categorical(ordered=True)
class Health:
    bad: ScalarInt
    good: ScalarInt


_GRID = IrregSpacedGrid(points=jnp.asarray([1.0, 2.0]))
# A float role takes a number; a predicate a Boolean (see `_lcm.dtypes`).
_NUMBER_FORMS = ("python_int", "python_float", "int_array", "float_array")
_BOOLEAN_FORMS = ("python_bool", "bool_array")


def _constant(*, form: str, value: int) -> UserFunctionResult:
    """Spell `value` in one of the return forms a user function may use."""
    if form == "python_int":
        return value
    if form == "python_float":
        return float(value)
    if form == "python_bool":
        return bool(value)
    if form == "int_array":
        return jnp.asarray(value, dtype=jnp.int32)
    if form == "bool_array":
        return jnp.asarray(bool(value))
    return jnp.asarray(float(value))


def _identity_wealth(*, wealth: ContinuousState) -> ContinuousState:
    return wealth


def _wealth_utility(*, wealth: ContinuousState) -> FloatND:
    return wealth


def _zero_array_utility(*, wealth: ContinuousState) -> FloatND:
    return wealth * 0.0


def _two_period_model(
    *,
    alive_utility: UserFunction = _zero_array_utility,
    final_utility: UserFunction = _zero_array_utility,
    next_wealth: UserFunction = _identity_wealth,
    constraints: dict[str, UserFunction] | None = None,
    enable_jit: bool = True,
) -> Model:
    alive = Regime(
        states={"wealth": _GRID},
        state_transitions={"wealth": next_wealth},
        functions={"utility": alive_utility},
        constraints={} if constraints is None else constraints,
    )
    final = Regime(
        states={"wealth": _GRID},
        functions={"utility": final_utility},
        constraints={} if constraints is None else constraints,
    )
    return Model(
        regimes={"alive": alive, "final": final},
        regime_id_class=RegimeId,
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        initial_nodes={0: "alive"},
        edges={"alive": {"final": 0}},
        enable_jit=enable_jit,
    )


_PARAMS = {"alive": {"koopmans_aggregator": {"discount_factor": 1.0}}, "final": {}}
_INITIAL = {
    "age": jnp.array([0.0, 0.0]),
    "wealth": jnp.array([1.0, 2.0]),
    "regime_id": jnp.array([RegimeId.alive, RegimeId.alive]),
}


def _assert_values(*, model: Model, alive: np.ndarray, final: np.ndarray) -> None:
    values = model.solve(params=_PARAMS, log_level="off").values
    for got, expected in ((values[0]["alive"], alive), (values[1]["final"], final)):
        assert jnp.issubdtype(got.dtype, jnp.floating)
        np.testing.assert_array_equal(np.asarray(got)[..., 0], expected)


def _simulated(model: Model) -> pd.DataFrame:
    return (
        model.simulate(params=_PARAMS, initial_conditions=_INITIAL, log_level="off")
        .to_dataframe()
        .sort_values(["agent_id", "period"])
        .reset_index(drop=True)
    )


def _read_only(values: FloatND | np.ndarray | pd.Series) -> np.ndarray:
    """Return a read-only host copy, so a shared reference cannot be altered."""
    copy = np.array(values)
    copy.setflags(write=False)
    return copy


@pytest.mark.parametrize("value", [-1, 0, 1])
@pytest.mark.parametrize("form", _NUMBER_FORMS)
@pytest.mark.parametrize("enable_jit", [False, True])
def test_constant_felicity_solves_to_its_literal_sum(
    *, value: int, form: str, enable_jit: bool
) -> None:
    """A constant felicity `c` gives terminal value `c` and earlier value `2c`."""
    raw = _constant(form=form, value=value)

    def utility(*, wealth: ContinuousState) -> FloatND:  # noqa: ARG001
        return raw  # ty: ignore[invalid-explicit-return]

    model = _two_period_model(
        alive_utility=utility, final_utility=utility, enable_jit=enable_jit
    )
    _assert_values(model=model, alive=np.full(2, 2.0 * value), final=np.full(2, value))


@pytest.fixture(scope="module")
def felicity_twin_simulated_values() -> np.ndarray:
    """Simulate the array twin of the constant felicity once for every form."""

    def twin(*, wealth: ContinuousState) -> FloatND:
        return wealth * 0.0 + 1.0

    expected = _simulated(_two_period_model(alive_utility=twin, final_utility=twin))
    return _read_only(expected["value"])


@pytest.mark.parametrize("form", _NUMBER_FORMS)
def test_constant_felicity_simulates_like_its_array_twin(
    *, form: str, felicity_twin_simulated_values: np.ndarray
) -> None:
    """Simulated values of a constant felicity equal those of its array twin."""
    raw = _constant(form=form, value=1)

    def utility(*, wealth: ContinuousState) -> FloatND:  # noqa: ARG001
        return raw  # ty: ignore[invalid-explicit-return]

    got = _simulated(_two_period_model(alive_utility=utility, final_utility=utility))
    np.testing.assert_array_equal(got["value"], felicity_twin_simulated_values)
    np.testing.assert_array_equal(got["value"], [2.0, 1.0, 2.0, 1.0])


def _integer_utility_f(work: DiscreteAction) -> FloatND:
    return 10 * work


def _integer_utility_m(work: DiscreteAction) -> FloatND:
    return 5 * (1 - work)


def test_integer_collective_felicities_match_their_float_twins() -> None:
    """Integer-valued member felicities solve like their float spellings."""
    couple, couple_terminal = (
        make_stateless_collective_target_model()[0].user_regimes[name]
        for name in ("couple", "couple_terminal")
    )
    model = Model(
        regimes={
            "couple": couple,
            "couple_terminal": couple_terminal.replace(
                functions={
                    "utility": CollectiveUtility(
                        utilities={"m": _integer_utility_m, "f": _integer_utility_f},
                        tie_order=("f", "m"),
                    )
                }
            ),
        },
        ages=AGES,
        regime_id_class=CoupleRegimeId,
        initial_nodes={0: "couple"},
        edges={"couple": {"couple_terminal": 0}},
    )
    _, params = make_stateless_collective_target_model()
    values = model.solve(params=params, log_level="off").values
    np.testing.assert_array_equal(
        values[1]["couple_terminal"], STATELESS_TARGET_V_TERMINAL
    )
    np.testing.assert_allclose(
        values[0]["couple"], STATELESS_TARGET_V_PERIOD_0, rtol=1e-6
    )


def test_nan_diagnostics_read_a_constant_felicity() -> None:
    """The NaN diagnostics evaluate a regime whose felicity returns `0`."""

    def utility(*, wealth: ContinuousState) -> FloatND:  # noqa: ARG001
        return 0  # ty: ignore[invalid-explicit-return]

    model = _two_period_model(alive_utility=utility)
    params = {
        "alive": {"koopmans_aggregator": {"discount_factor": float("nan")}},
        "final": {},
    }
    with pytest.raises(InvalidValueFunctionError) as exc_info:
        model.solve(params=params, log_level="off")
    diagnostics = exc_info.value.diagnostics
    assert diagnostics is not None
    fractions = cast("Mapping[str, Mapping[str, float]]", diagnostics)
    assert fractions["U_nan_fraction"]["overall"] == 0.0
    assert fractions["Q_nan_fraction"]["overall"] == 1.0


@pytest.mark.parametrize("form", _BOOLEAN_FORMS)
@pytest.mark.parametrize("enable_jit", [False, True])
def test_constant_constraint_admits_every_action(
    *, form: str, enable_jit: bool
) -> None:
    """A constraint returning `True` leaves the unconstrained values unchanged."""
    raw = _constant(form=form, value=1)

    def allowed() -> BoolND:
        return raw  # ty: ignore[invalid-explicit-return]

    model = _two_period_model(
        final_utility=_wealth_utility,
        constraints={"allowed": allowed},
        enable_jit=enable_jit,
    )
    _assert_values(model=model, alive=np.array([1.0, 2.0]), final=np.array([1.0, 2.0]))
    df = _simulated(model)
    np.testing.assert_array_equal(df["value"], [1.0, 1.0, 2.0, 2.0])


@pytest.mark.parametrize("form", _NUMBER_FORMS)
def test_constant_continuous_next_state_lands_on_its_float_node(*, form: str) -> None:
    """`next_wealth = 1` moves every subject to the float node `1.0`."""
    raw = _constant(form=form, value=1)

    def next_wealth(*, wealth: ContinuousState) -> ContinuousState:  # noqa: ARG001
        return raw  # ty: ignore[invalid-explicit-return]

    model = _two_period_model(final_utility=_wealth_utility, next_wealth=next_wealth)
    _assert_values(model=model, alive=np.array([1.0, 1.0]), final=np.array([1.0, 2.0]))
    df = _simulated(model)
    final_rows = df[df["period"] == 1]
    assert final_rows["wealth"].dtype.kind == "f"
    np.testing.assert_array_equal(final_rows["wealth"], [1.0, 1.0])


def _health_utility(*, health: DiscreteState) -> FloatND:
    return jnp.where(health == Health.good, 1.0, 0.0)


def _no_health_utility(*, health: DiscreteState) -> FloatND:
    return jnp.where(health == Health.good, 0.0, 0.0)


def _health_model(*, health_law: StateTransitionEntry) -> Model:
    alive = Regime(
        states={"health": DiscreteGrid(category_class=Health)},
        state_transitions={"health": health_law},
        functions={"utility": _no_health_utility},
    )
    final = Regime(
        states={"health": DiscreteGrid(category_class=Health)},
        functions={"utility": _health_utility},
    )
    return Model(
        regimes={"alive": alive, "final": final},
        regime_id_class=RegimeId,
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        initial_nodes={0: "alive"},
        edges={"alive": {"final": 0}},
    )


@pytest.mark.parametrize("form", ["python_int", "int_array"])
def test_constant_discrete_next_state_names_a_code(*, form: str) -> None:
    """`next_health = Health.good` (an int code) moves everyone to good health."""
    raw = _constant(form=form, value=int(Health.good))

    def next_health() -> DiscreteState:
        return raw  # ty: ignore[invalid-explicit-return]

    values = _health_model(health_law=next_health).solve(
        params=_PARAMS, log_level="off"
    )
    np.testing.assert_array_equal(values.values[0]["alive"][..., 0], [1.0, 1.0])


@pytest.mark.parametrize("form", ["int_array", "float_array"])
def test_integer_stochastic_weights_match_their_float_twin(*, form: str) -> None:
    """Integer probabilities `[0, 1]` over health codes act as `[0.0, 1.0]`."""
    raw = (
        jnp.asarray([0, 1], dtype=jnp.int32)
        if form == "int_array"
        else jnp.asarray([0.0, 1.0])
    )

    def next_health() -> FloatND:
        return raw

    model = _health_model(health_law=StochasticTransition(func=next_health))
    values = model.solve(params=_PARAMS, log_level="off").values
    assert jnp.issubdtype(values[0]["alive"].dtype, jnp.floating)
    np.testing.assert_array_equal(values[0]["alive"][..., 0], [1.0, 1.0])


@categorical(ordered=False)
class BranchRegimeId:
    alive: ScalarInt
    final: ScalarInt
    other: ScalarInt


def _regime_model(*, law: TransitionLaw) -> Model:
    alive = Regime(
        states={"wealth": _GRID},
        state_transitions={"wealth": _identity_wealth},
        functions={"utility": _zero_array_utility},
    )
    final = Regime(states={"wealth": _GRID}, functions={"utility": _wealth_utility})
    other = Regime(states={"wealth": _GRID}, functions={"utility": _zero_array_utility})
    return Model(
        regimes={"alive": alive, "final": final, "other": other},
        regime_id_class=BranchRegimeId,
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        initial_nodes={0: "alive"},
        edges={"alive": Transition(targets={"final": 0, "other": 0}, law=law)},
    )


_BRANCH_PARAMS = {
    "alive": {"koopmans_aggregator": {"discount_factor": 1.0}},
    "final": {},
    "other": {},
}


@pytest.mark.parametrize("form", _NUMBER_FORMS)
def test_constant_per_target_regime_probability(*, form: str) -> None:
    """Per-target probabilities `1` and `0` put all mass on the final regime."""
    one = _constant(form=form, value=1)
    zero = _constant(form=form, value=0)

    def to_final() -> FloatND:
        return one  # ty: ignore[invalid-explicit-return]

    def to_other() -> FloatND:
        return zero  # ty: ignore[invalid-explicit-return]

    model = _regime_model(
        law={
            "final": StochasticTransition(func=to_final),
            "other": StochasticTransition(func=to_other),
        }
    )
    values = model.solve(params=_BRANCH_PARAMS, log_level="off").values
    assert jnp.issubdtype(values[0]["alive"].dtype, jnp.floating)
    np.testing.assert_array_equal(values[0]["alive"][..., 0], [1.0, 2.0])
    df = (
        model.simulate(
            params=_BRANCH_PARAMS,
            initial_conditions={
                **_INITIAL,
                "regime_id": jnp.array([BranchRegimeId.alive] * 2),
            },
            log_level="off",
        )
        .to_dataframe()
        .sort_values(["agent_id", "period"])
    )
    np.testing.assert_array_equal(df["regime_name"], ["alive", "final"] * 2)


@pytest.mark.parametrize("form", ["int_array", "float_array"])
def test_integer_regime_probability_vector(*, form: str) -> None:
    """A coarse probability vector `[0, 1, 0]` puts all mass on the final regime."""
    raw = (
        jnp.asarray([0, 1, 0], dtype=jnp.int32)
        if form == "int_array"
        else jnp.asarray([0.0, 1.0, 0.0])
    )

    def next_regime() -> FloatND:
        return raw

    model = _regime_model(law=StochasticTransition(func=next_regime))
    values = model.solve(params=_BRANCH_PARAMS, log_level="off").values
    np.testing.assert_array_equal(values[0]["alive"][..., 0], [1.0, 2.0])


@pytest.mark.parametrize("form", ["python_int", "int_array"])
def test_constant_deterministic_regime_code(*, form: str) -> None:
    """A deterministic regime selector may return a constant regime code."""
    raw = _constant(form=form, value=int(BranchRegimeId.final))

    def next_regime() -> ScalarInt:
        return raw  # ty: ignore[invalid-explicit-return]

    values = _regime_model(law=next_regime).solve(
        params=_BRANCH_PARAMS, log_level="off"
    )
    np.testing.assert_array_equal(values.values[0]["alive"][..., 0], [1.0, 2.0])


@pytest.mark.parametrize("form", ["python_float", "float_array"])
def test_float_regime_code_is_refused(*, form: str) -> None:
    """A regime code returned as a float is refused rather than one-hot encoded."""
    raw = _constant(form=form, value=int(BranchRegimeId.final))

    def next_regime() -> ScalarInt:
        return raw  # ty: ignore[invalid-explicit-return]

    model = _regime_model(law=next_regime)
    with pytest.raises(
        InvalidFunctionOutputError,
        match=r"^Regime selector 'next_regime' returned dtype 'float",
    ):
        model.solve(params=_BRANCH_PARAMS, log_level="off")


@categorical(ordered=False)
class ExitRegimeId:
    source: ScalarInt
    target: ScalarInt


def _source_utility() -> FloatND:
    return jnp.asarray(1.0)


def _stay(*, wealth: ContinuousState) -> FloatND:
    return wealth


def _composition_action_model(
    *,
    adjustment: UserFunction,
    projection: UserFunction = _stay,
    available: UserFunction | None = None,
) -> Model:
    return Model(
        regimes={
            "source": Regime(
                functions={"utility": _source_utility},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(
                            regime="target",
                            projection={"wealth": projection},
                            utility_adjustment=adjustment,
                        )
                    },
                    rule=PCOnActions(),
                    available=available,
                ),
            ),
            "target": Regime(functions={"utility": _stay}),
        },
        states={"wealth": LinSpacedGrid(start=0.0, stop=2.0, n_points=3)},
        n_periods=1,
        regime_id_class=ExitRegimeId,
        initial_nodes=InitialNodes(by_period={0: ("source", "target")}),
        edges={},
    )


@pytest.mark.parametrize("form", _NUMBER_FORMS)
def test_constant_composition_action_utility_adjustment(*, form: str) -> None:
    """A zero adjustment leaves the outside option at the target's value."""
    raw = _constant(form=form, value=0)

    def adjustment() -> FloatND:
        return raw  # ty: ignore[invalid-explicit-return]

    model = _composition_action_model(adjustment=adjustment)
    values = model.solve(params={}, log_level="off")
    np.testing.assert_array_equal(values.values[0]["source"][..., 0], [1.0, 1.0, 2.0])
    df = model.simulate(
        params={},
        initial_conditions={
            "period": jnp.array([0, 0]),
            "wealth": jnp.array([0.0, 2.0]),
            "regime_id": jnp.array([ExitRegimeId.source] * 2),
        },
        log_level="off",
    ).to_dataframe()
    np.testing.assert_array_equal(df.sort_values("agent_id")["value"], [1.0, 2.0])


def _floor_values(*, lower: UserFunction, handwritten: bool) -> FloatND:
    """Solve the borrowing-floor model with `lower` as its floor."""
    model = _floor_model(
        declaration=ref("savings") >= ref("floor")
        if handwritten
        else post_decision_lower_bound(margin=LIQUID, lower=lower),
        helper=None,
        functions={"floor": lower} if handwritten else None,
    )
    return model.solve(params={}, log_level="off").values[0]["done"]


@pytest.fixture(scope="module")
def float_floor_values() -> dict[bool, np.ndarray]:
    """Solve the floating floor `0.0` once per declaration mode, keyed by it."""

    def float_floor() -> FloatND:
        return jnp.asarray(0.0)

    return {
        handwritten: _read_only(
            _floor_values(lower=float_floor, handwritten=handwritten)
        )
        for handwritten in (False, True)
    }


@pytest.mark.parametrize("form", ["python_int", "python_float", "int_array"])
@pytest.mark.parametrize("handwritten", [False, True])
def test_constant_borrowing_floor(
    *, form: str, handwritten: bool, float_floor_values: dict[bool, np.ndarray]
) -> None:
    """A zero floor written as `0` binds like the floating floor `0.0`."""
    raw = _constant(form=form, value=0)

    def zero_floor() -> FloatND:
        return raw  # ty: ignore[invalid-explicit-return]

    np.testing.assert_array_equal(
        _floor_values(lower=zero_floor, handwritten=handwritten),
        float_floor_values[handwritten],
    )


@pytest.mark.parametrize(
    "form", ["python_int", "python_float", "int_array", "float_array"]
)
def test_constant_composition_action_projection_lands_on_its_float_node(
    *, form: str
) -> None:
    """Projecting every leaver to wealth `2` values leaving at the target's `2.0`."""
    raw = _constant(form=form, value=2)

    def projection() -> FloatND:
        return raw  # ty: ignore[invalid-explicit-return]

    def no_adjustment() -> FloatND:
        return jnp.asarray(0.0)

    model = _composition_action_model(adjustment=no_adjustment, projection=projection)
    values = model.solve(params={}, log_level="off").values
    np.testing.assert_array_equal(values[0]["source"][..., 0], [2.0, 2.0, 2.0])


def test_boolean_composition_action_projection_is_refused() -> None:
    """A projection onto a continuous state returns a number, not a comparison."""

    def projection() -> FloatND:
        return True  # ty: ignore[invalid-explicit-return]

    def no_adjustment() -> FloatND:
        return jnp.asarray(0.0)

    # The outside read's alignment analysis evaluates the projection when the
    # model is built, so the refusal can come from the build or the solve.
    with pytest.raises(
        InvalidFunctionOutputError,
        match=r"^The projection of state 'wealth' returned dtype 'bool'",
    ):
        _composition_action_model(
            adjustment=no_adjustment, projection=projection
        ).solve(params={}, log_level="off")


class _Solved(Protocol):
    """Solve one endogenous-grid twin at a terminal utility returning `raw`."""

    def __call__(
        self, *, raw: UserFunctionResult, monkeypatch: pytest.MonkeyPatch
    ) -> FloatND: ...


def _egm_solved(*, raw: UserFunctionResult, monkeypatch: pytest.MonkeyPatch) -> FloatND:
    def terminal(*, wealth: ContinuousState) -> FloatND:  # noqa: ARG001
        return raw  # ty: ignore[invalid-explicit-return]

    monkeypatch.setattr(egm_fixture, "terminal_utility", terminal)
    model = egm_fixture._model()
    values = model.solve(params={"discount_factor": 0.95}, log_level="off").values
    return values[0]["saving"]


def _nbegm_solved(
    *,
    raw: UserFunctionResult,
    monkeypatch: pytest.MonkeyPatch,  # noqa: ARG001
) -> FloatND:
    def terminal(*, liquid: ContinuousState) -> FloatND:  # noqa: ARG001
        return raw  # ty: ignore[invalid-explicit-return]

    params = tax_toy.build_params()
    params.pop("dead")
    model = _nbegm_model(terminal=terminal)
    return model.solve(params=params, log_level="off").values[0]["alive"]


def _dcegm_solved(
    *, raw: UserFunctionResult, monkeypatch: pytest.MonkeyPatch
) -> FloatND:
    def terminal(*, wealth: ContinuousState) -> FloatND:  # noqa: ARG001
        return raw  # ty: ignore[invalid-explicit-return]

    done = Regime(
        states={"wealth": dcegm_twin.WEALTH_GRID}, functions={"utility": terminal}
    )
    monkeypatch.setattr(dcegm_twin, "done_retired", done)
    model = dcegm_twin.build_dcegm_model()
    values = model.solve(params=dcegm_twin.get_params(), log_level="off").values
    return values[0]["working_life"]


@pytest.mark.parametrize("form", ["python_int", "python_float", "int_array"])
@pytest.mark.parametrize(
    "solved", [_egm_solved, _nbegm_solved, _dcegm_solved], ids=["egm", "nbegm", "dcegm"]
)
def test_constant_terminal_utility_under_endogenous_grids(
    *, form: str, solved: _Solved, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A terminal felicity `0` solves like the floating `0.0` in every EGM family."""
    got = solved(raw=_constant(form=form, value=0), monkeypatch=monkeypatch)
    expected = solved(
        raw=_constant(form="float_array", value=0), monkeypatch=monkeypatch
    )
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


def _no_adjustment() -> FloatND:
    return jnp.asarray(0.0)


@pytest.mark.parametrize("value", [0, 1])
@pytest.mark.parametrize("form", _BOOLEAN_FORMS)
@pytest.mark.parametrize("reads_state", [False, True])
def test_constant_composition_action_availability(
    *, value: int, form: str, reads_state: bool
) -> None:
    """Availability `True` or `False` opens or closes the composition action."""
    raw = _constant(form=form, value=value)

    def constant() -> BoolND:
        return raw  # ty: ignore[invalid-explicit-return]

    def by_state(*, wealth: ContinuousState) -> BoolND:  # noqa: ARG001
        return raw  # ty: ignore[invalid-explicit-return]

    model = _composition_action_model(
        adjustment=_no_adjustment, available=by_state if reads_state else constant
    )
    values = model.solve(params={}, log_level="off").values[0]["source"][..., 0]
    np.testing.assert_array_equal(values, [1.0, 1.0, 2.0] if value else [1.0] * 3)


@pytest.mark.parametrize("form", ["python_int", "int_array", "float_array"])
def test_numeric_composition_action_availability_is_refused(*, form: str) -> None:
    """An availability `1` is a number, not a Boolean, and is refused."""
    raw = _constant(form=form, value=1)

    def availability(*, wealth: ContinuousState) -> BoolND:  # noqa: ARG001
        return raw  # ty: ignore[invalid-explicit-return]

    model = _composition_action_model(adjustment=_no_adjustment, available=availability)
    with pytest.raises(
        InvalidFunctionOutputError,
        match=r"^Composition action availability 'availability' returned dtype",
    ):
        model.solve(params={}, log_level="off")


@categorical(ordered=False)
class GateRegimeId:
    source: ScalarInt
    target: ScalarInt
    fallback: ScalarInt


_GATE_WEALTH = LinSpacedGrid(start=0.0, stop=2.0, n_points=3)


def _certain(age: FloatND) -> FloatND:
    return jnp.ones_like(age, dtype=float)


def _ten_plus_wealth(*, wealth: ContinuousState) -> FloatND:
    return wealth + 10.0


def _gate_model(
    *,
    predicate: UserFunction,
    fallback: UserFunction = _stay,
    certainty_equivalent: CertaintyEquivalent | None = None,
) -> Model:
    route = MemberRoute(
        fallback=ProjectedRegimeValue(
            regime="fallback", projection={"wealth": fallback}
        )
    )
    gates = {"target": Gate(predicate=predicate, routes={"self": route})}
    return Model(
        regimes={
            "source": Regime(
                states={"wealth": _GATE_WEALTH},
                state_transitions={"wealth": fixed_transition("wealth")},
                functions={"utility": _zero_array_utility},
                certainty_equivalent=certainty_equivalent,
            ),
            "target": Regime(
                states={"wealth": _GATE_WEALTH}, functions={"utility": _ten_plus_wealth}
            ),
            "fallback": Regime(
                states={"wealth": _GATE_WEALTH}, functions={"utility": _stay}
            ),
        },
        ages=AgeGrid(start=40, inclusive_stop=45, step="5Y"),
        regime_id_class=GateRegimeId,
        initial_nodes={40: "source"},
        edges={
            "source": Transition(
                targets={"target": 40, "fallback": 40},
                law=ByAge(cases={40: {"target": StochasticTransition(func=_certain)}}),
                gates=gates,
            )
        },
    )


def _gated_values(model: Model) -> np.ndarray:
    values = model.solve(params={"discount_factor": 1.0}, log_level="off").values
    return np.asarray(values[0]["source"])[..., 0]


def _gated_landings(model: Model) -> pd.DataFrame:
    """Each agent's regime and wealth in the period after the gated edge."""
    frame = model.simulate(
        params={"discount_factor": 1.0},
        initial_conditions={
            "age": jnp.array([40.0, 40.0, 40.0]),
            "wealth": jnp.array([0.0, 1.0, 2.0]),
            "regime_id": jnp.array([GateRegimeId.source] * 3),
        },
        log_level="off",
    ).to_dataframe()
    landed = frame[frame["period"] == 1].sort_values("agent_id")
    return landed[["regime_name", "wealth"]].reset_index(drop=True)


@pytest.mark.parametrize("value", [0, 1])
@pytest.mark.parametrize("form", _BOOLEAN_FORMS)
def test_constant_landing_predicate(*, value: int, form: str) -> None:
    """A gate predicate `True` or `False` admits or diverts."""
    raw = _constant(form=form, value=value)

    def predicate() -> BoolND:
        return raw  # ty: ignore[invalid-explicit-return]

    model = _gate_model(predicate=predicate)
    np.testing.assert_array_equal(
        _gated_values(model), [10.0, 11.0, 12.0] if value else [0.0, 1.0, 2.0]
    )
    landed = _gated_landings(model)
    assert list(landed["regime_name"]) == ["target" if value else "fallback"] * 3
    np.testing.assert_array_equal(landed["wealth"], [0.0, 1.0, 2.0])


@pytest.mark.parametrize(
    "form", ["python_int", "python_float", "int_array", "float_array"]
)
def test_constant_gated_fallback_projection(*, form: str) -> None:
    """A fallback projecting every subject to wealth `2` lands there at 2.0."""
    raw = _constant(form=form, value=2)

    def projection() -> FloatND:
        return raw  # ty: ignore[invalid-explicit-return]

    def never() -> BoolND:
        return jnp.asarray(a=False)

    model = _gate_model(predicate=never, fallback=projection)
    np.testing.assert_array_equal(_gated_values(model), [2.0] * 3)
    landed = _gated_landings(model)
    assert list(landed["regime_name"]) == ["fallback"] * 3
    assert landed["wealth"].dtype.kind == "f"
    np.testing.assert_array_equal(landed["wealth"], [2.0] * 3)


def _nbegm_model(
    *,
    terminal: UserFunction | None = None,
    constraints: Mapping[str, UserFunction] | None = None,
) -> Model:
    return make_alive_dead_model(
        n_periods=2,
        n_liquid=8,
        liquid_max=30.0,
        n_consumption=8,
        alive_functions={
            "utility": tax_toy.utility,
            "tax": tax_toy.tax,
            "resources": tax_toy.resources,
            "savings": tax_toy.savings,
        },
        liquid_law=tax_toy.next_liquid_from_savings,
        alive_solver=resolve_solver(
            variant="nbegm",
            savings_grid=LinSpacedGrid(start=0.0, stop=28.0, n_points=8),
        ),
        constraints={} if constraints is None else constraints,
        dead_functions=None if terminal is None else {"utility": terminal},
    )


def _constrained_nbegm_values(constraint: UserFunction) -> np.ndarray:
    """Solve the NBEGM tax toy with `constraint` as its only constraint."""
    model = _nbegm_model(constraints={"allowed": constraint})
    values = model.solve(params=tax_toy.build_params(), log_level="off").values
    return np.asarray(values[0]["alive"])


@pytest.fixture(scope="module")
def admitted_nbegm_values() -> np.ndarray:
    """Solve once with the array predicate `True` that admits every action."""

    def admitted(*, liquid: ContinuousState) -> BoolND:  # noqa: ARG001
        return jnp.asarray(a=True)

    return _read_only(_constrained_nbegm_values(admitted))


@pytest.mark.parametrize("form", _BOOLEAN_FORMS)
def test_constant_constraint_under_endogenous_grids(
    *, form: str, admitted_nbegm_values: np.ndarray
) -> None:
    """An NBEGM predicate returning `True` admits every action."""
    raw = _constant(form=form, value=1)

    def allowed(*, liquid: ContinuousState) -> BoolND:  # noqa: ARG001
        return raw  # ty: ignore[invalid-explicit-return]

    np.testing.assert_array_equal(
        _constrained_nbegm_values(allowed), admitted_nbegm_values
    )


@categorical(ordered=False)
class JointRegimeId:
    source: ScalarInt
    target: ScalarInt


def _matched_income(match: frozendict[str, FloatND]) -> FloatND:
    return match["income"]


def _joint_model(
    *, wealth: UserFunction, probabilities: Callable[..., FloatND]
) -> Model:
    grid = LinSpacedGrid(start=0.0, stop=1.0, n_points=2)
    return Model(
        regimes={
            "source": Regime(
                functions={"utility": _source_utility},
                joint_transitions={
                    "target": {
                        "match": JointTransition(
                            support_size=2,
                            support={"income": jnp.asarray([0.0, 1.0])},
                            probabilities=probabilities,
                            outputs={"wealth": wealth, "income": _matched_income},
                            output_order=("wealth", "income"),
                        )
                    }
                },
            ),
            "target": Regime(
                states={"wealth": grid, "income": grid},
                functions={"utility": _joint_utility},
            ),
        },
        ages=AgeGrid(start=20, inclusive_stop=21, step="Y"),
        regime_id_class=JointRegimeId,
        initial_nodes={20: "source"},
        edges={"source": {"target": 20}},
    )


def _joint_utility(*, wealth: ContinuousState, income: ContinuousState) -> FloatND:
    return wealth + 2 * income


_JOINT_PARAMS = {
    "source": {
        "target": {
            "match": {"support": {}, "probabilities": {}},
            "next_wealth": {},
            "next_income": {},
        },
        "koopmans_aggregator": {"discount_factor": 1.0},
    },
    "target": {"utility": {}},
}


def _uniform_match() -> FloatND:
    return jnp.asarray([0.5, 0.5])


def _joint_landings(model: Model) -> pd.DataFrame:
    frame = model.simulate(
        params=_JOINT_PARAMS,
        initial_conditions={
            "age": jnp.full(4, 20.0),
            "regime_id": jnp.full(4, JointRegimeId.source),
        },
        log_level="off",
    ).to_dataframe(terminal_rows="all")
    return frame[frame["regime_name"] == "target"]


@pytest.mark.parametrize("form", _NUMBER_FORMS)
def test_constant_joint_transition_output(*, form: str) -> None:
    """A joint output `1` lands every agent on wealth 1.0."""
    raw = _constant(form=form, value=1)

    def wealth() -> ContinuousState:
        return raw  # ty: ignore[invalid-explicit-return]

    model = _joint_model(wealth=wealth, probabilities=_uniform_match)
    values = model.solve(params=_JOINT_PARAMS, log_level="off").values
    np.testing.assert_array_equal(np.asarray(values[0]["source"]), 3.0)
    landed = _joint_landings(model)
    assert landed["wealth"].dtype.kind == "f"
    np.testing.assert_array_equal(landed["wealth"], [1.0] * 4)


def _stay_wealth() -> FloatND:
    return jnp.asarray(0.0)


def test_integer_joint_transition_probabilities() -> None:
    """An integer one-hot probability vector selects its node like a float one."""

    def probabilities() -> FloatND:
        return jnp.asarray([0, 1], dtype=jnp.int32)

    model = _joint_model(wealth=_stay_wealth, probabilities=probabilities)
    values = model.solve(params=_JOINT_PARAMS, log_level="off").values
    np.testing.assert_array_equal(np.asarray(values[0]["source"]), 3.0)
    np.testing.assert_array_equal(_joint_landings(model)["income"], [1.0] * 4)


@categorical(ordered=False)
class ShockRegimeId:
    alive: ScalarInt


@categorical(ordered=True)
class Outcome:
    low: ScalarInt
    high: ScalarInt


def _shock_value(*, eps: FloatND) -> FloatND:
    return eps


def _shock_model(*, law: Normal | Discrete) -> Model:
    return Model(
        regimes={
            "alive": Regime(functions={"utility": _shock_value}, shocks=("innovation",))
        },
        n_periods=1,
        regime_id_class=ShockRegimeId,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={},
        shocks={
            "innovation": ShockGroup(
                shocks={"eps": law},
                nodes=Product(eps=GaussHermite(n=1))
                if isinstance(law, Normal)
                else Product(),
            )
        },
    )


@pytest.mark.parametrize(
    "form", ["python_int", "python_float", "int_array", "float_array"]
)
def test_constant_current_iid_law_parameters(*, form: str) -> None:
    """A degenerate law centred by `2` and a one-hot integer law both read 2.0."""
    raw = _constant(form=form, value=2)

    def location() -> FloatND:
        return raw  # ty: ignore[invalid-explicit-return]

    def one_hot() -> FloatND:
        if form == "float_array":
            return jnp.asarray([0.0, 1.0])
        return jnp.asarray([0, 1], dtype=jnp.int32)

    normal = _shock_model(law=Normal(mu=location, sigma=0))
    values = normal.solve(params={}, log_level="off").values[0]["alive"]
    np.testing.assert_array_equal(np.asarray(values), 2.0)
    # `one_hot` returns the same `int32` array for every form but `float_array`,
    # so the integer-probability law is solved once, under `python_int`.
    if form not in ("python_int", "float_array"):
        return
    discrete = _shock_model(law=Discrete(categories=Outcome, probs=one_hot))
    values = discrete.solve(params={}, log_level="off").values[0]["alive"]
    np.testing.assert_array_equal(np.asarray(values), 1.0)


# What each role refuses: a predicate refuses numbers, a discrete code refuses
# floats and a float role refuses Booleans. Only the returned dtype is checked.


@pytest.mark.parametrize("form", _BOOLEAN_FORMS)
def test_boolean_felicity_is_refused(*, form: str) -> None:
    """A Boolean utility is a comparison returned in place of its consequence."""
    raw = _constant(form=form, value=1)

    def utility(*, wealth: ContinuousState) -> FloatND:  # noqa: ARG001
        return raw  # ty: ignore[invalid-explicit-return]

    model = _two_period_model(final_utility=utility)
    with pytest.raises(
        InvalidFunctionOutputError, match=r"^Utility 'utility' returned dtype 'bool'"
    ):
        model.solve(params=_PARAMS, log_level="off")


@pytest.mark.parametrize("form", _BOOLEAN_FORMS)
def test_boolean_continuous_next_state_is_refused(*, form: str) -> None:
    """A continuous state's law returns a number, never a Boolean."""
    raw = _constant(form=form, value=1)

    def next_wealth(*, wealth: ContinuousState) -> ContinuousState:  # noqa: ARG001
        return raw  # ty: ignore[invalid-explicit-return]

    model = _two_period_model(next_wealth=next_wealth)
    with pytest.raises(
        InvalidFunctionOutputError, match="returned dtype 'bool', but must return a"
    ):
        model.solve(params=_PARAMS, log_level="off")


@pytest.mark.parametrize("form", _BOOLEAN_FORMS)
def test_boolean_regime_probability_is_refused(*, form: str) -> None:
    """A probability `True` is refused rather than read as 1.0."""
    one = _constant(form=form, value=1)

    def to_final() -> FloatND:
        return one  # ty: ignore[invalid-explicit-return]

    def to_other() -> FloatND:
        return jnp.asarray(0.0)

    model = _regime_model(
        law={
            "final": StochasticTransition(func=to_final),
            "other": StochasticTransition(func=to_other),
        }
    )
    with pytest.raises(
        InvalidFunctionOutputError,
        match=r"^Stochastic transition 'to_final' returned dtype 'bool'",
    ):
        model.solve(params=_BRANCH_PARAMS, log_level="off")


@pytest.mark.parametrize("form", ["python_int", "python_float", "int_array"])
def test_numeric_constraint_is_refused(*, form: str) -> None:
    """A constraint `1` is a number, not a Boolean, and is refused."""
    raw = _constant(form=form, value=1)

    def allowed() -> BoolND:
        return raw  # ty: ignore[invalid-explicit-return]

    model = _two_period_model(constraints={"allowed": allowed})
    with pytest.raises(
        InvalidFunctionOutputError, match=r"^Constraint 'allowed' returned dtype"
    ):
        model.solve(params=_PARAMS, log_level="off")


@dataclass(frozen=True, kw_only=True)
class _HarmonicExpectation(LinearExpectation):
    """A subclass of the linear expectation that states the harmonic mean."""

    def aggregate(
        self,
        *,
        values: FloatND,
        weights: FloatND,
        params: frozendict[str, FloatND],  # noqa: ARG002
    ) -> FloatND:
        return PowerMean().aggregate(
            values=values,
            weights=weights,
            params=frozendict({"risk_aversion": jnp.asarray(2.0)}),
        )

    def aggregate_scaled(
        self,
        *,
        values: FloatND,
        coefficients: FloatND,
        shifts: IntND,
        params: frozendict[str, FloatND],  # noqa: ARG002
    ) -> FloatND:
        return PowerMean().aggregate_scaled(
            values=values,
            coefficients=coefficients,
            shifts=shifts,
            params=frozendict({"risk_aversion": jnp.asarray(2.0)}),
        )


def _always(*, wealth: ContinuousState) -> BoolND:
    return wealth >= 0.0


@pytest.mark.parametrize(
    "certainty_equivalent",
    [PowerMean(), _HarmonicExpectation()],
    ids=["power_mean", "subclass_with_its_own_mean"],
)
def test_a_gated_source_with_a_nonlinear_certainty_equivalent_is_refused(
    certainty_equivalent: CertaintyEquivalent,
) -> None:
    """A gated edge from a regime with a nonlinear mean is refused when built.

    A subclass of `LinearExpectation` that restates its mean is a nonlinear one.
    """
    with pytest.raises(NotImplementedError, match="certainty-equivalent source"):
        _gate_model(predicate=_always, certainty_equivalent=certainty_equivalent)


@pytest.mark.parametrize("form", ["python_int", "int_array"])
def test_numeric_landing_predicate_is_refused(*, form: str) -> None:
    """A gate predicate `1` is refused rather than read as true."""
    raw = _constant(form=form, value=1)

    def predicate() -> BoolND:
        return raw  # ty: ignore[invalid-explicit-return]

    model = _gate_model(predicate=predicate)
    with pytest.raises(
        InvalidFunctionOutputError,
        match=r"returned dtype 'int(32|64)', but must return a Boolean",
    ):
        _gated_values(model)


@pytest.mark.parametrize("form", ["python_float", "float_array"])
def test_float_discrete_next_state_is_refused(*, form: str) -> None:
    """A float code would be truncated onto a code, so it is refused."""
    raw = _constant(form=form, value=int(Health.good))

    def next_health() -> DiscreteState:
        return raw  # ty: ignore[invalid-explicit-return]

    model = _health_model(health_law=next_health)
    with pytest.raises(
        InvalidFunctionOutputError, match="but must return an integer code"
    ):
        model.solve(params=_PARAMS, log_level="off")


def test_boolean_discrete_next_state_names_codes_zero_and_one() -> None:
    """`next_health = True` names the code 1, `Health.good`."""

    def next_health() -> DiscreteState:
        return True  # ty: ignore[invalid-explicit-return]

    values = _health_model(health_law=next_health).solve(
        params=_PARAMS, log_level="off"
    )
    np.testing.assert_array_equal(values.values[0]["alive"][..., 0], [1.0, 1.0])


def test_boolean_composition_action_utility_adjustment_is_refused() -> None:
    """A composition action's utility adjustment is a number, not a comparison."""

    def adjustment() -> FloatND:
        return True  # ty: ignore[invalid-explicit-return]

    model = _composition_action_model(adjustment=adjustment)
    with pytest.raises(
        InvalidFunctionOutputError, match="returned dtype 'bool', but must return a"
    ):
        model.solve(params={}, log_level="off")


def test_boolean_stochastic_state_weights_are_refused() -> None:
    """Weights over next codes are probabilities, never Booleans."""

    def next_health() -> FloatND:
        return jnp.asarray([False, True])

    model = _health_model(health_law=StochasticTransition(func=next_health))
    with pytest.raises(
        InvalidFunctionOutputError, match="returned dtype 'bool', but must return a"
    ):
        model.solve(params=_PARAMS, log_level="off")


def test_boolean_joint_transition_probabilities_are_refused() -> None:
    """A joint kernel's probabilities are numbers, never Booleans."""

    def probabilities() -> FloatND:
        return jnp.asarray([False, True])

    model = _joint_model(wealth=_stay_wealth, probabilities=probabilities)
    with pytest.raises(
        InvalidFunctionOutputError, match="returned dtype 'bool', but must return a"
    ):
        model.solve(params=_JOINT_PARAMS, log_level="off")


def test_numeric_constraint_under_endogenous_grids_is_refused() -> None:
    """An NBEGM predicate `1` is a number, not a Boolean."""

    def allowed(*, liquid: ContinuousState) -> BoolND:  # noqa: ARG001
        return jnp.asarray(1)

    with pytest.raises(InvalidFunctionOutputError, match="must return a Boolean"):
        _constrained_nbegm_values(allowed)


@pytest.mark.parametrize(
    "solved", [_egm_solved, _nbegm_solved, _dcegm_solved], ids=["egm", "nbegm", "dcegm"]
)
def test_boolean_terminal_utility_under_endogenous_grids_is_refused(
    *, solved: _Solved, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Boolean felicity is refused in every EGM family."""
    with pytest.raises(
        InvalidFunctionOutputError, match="returned dtype 'bool', but must return a"
    ):
        solved(raw=_constant(form="bool_array", value=0), monkeypatch=monkeypatch)
