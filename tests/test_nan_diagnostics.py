"""Tests for lazy NaN diagnostic enrichment in validate_V."""

from collections.abc import Mapping
from typing import NoReturn, cast

import jax.numpy as jnp
import pytest
from typing_extensions import TypedDict

from _lcm.engine import StateActionSpace
from _lcm.solution.validate_V import _Reductions, validate_V, value_function_nan_error
from _lcm.typing import JSONValue
from _lcm.utils.logging import LogLevel
from lcm import CollectiveUtility, ExecutionConfig, Model, categorical
from lcm.ages import AgeGrid
from lcm.exceptions import InvalidValueFunctionError
from lcm.grids import LinSpacedGrid
from lcm.regime import Regime as UserRegime
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    FloatND,
    ScalarFloat,
    ScalarInt,
    UserParams,
)


def _make_state_action_space(
    *,
    n_wealth: int = 3,
    n_consumption: int = 2,
) -> StateActionSpace:
    """Build a minimal `StateActionSpace` used across diagnostic tests."""
    return StateActionSpace(
        continuous_action_names=("consumption",),
        states=frozendict(
            {"wealth": jnp.linspace(1.0, 5.0, n_wealth)},
        ),
        discrete_actions=frozendict({}),
        continuous_actions=frozendict(
            {"consumption": jnp.linspace(0.1, 2.0, n_consumption)},
        ),
        state_and_discrete_action_names=("wealth",),
    )


def _make_nan_V(n_wealth: int = 3) -> jnp.ndarray:
    """Create a V array with NaN to trigger diagnostics."""
    return jnp.full(n_wealth, jnp.nan)


def test_diagnostic_arrays_have_state_action_grid_shape() -> None:
    """Diagnostic by_dim breakdown has entries for each state and action."""
    n_wealth, n_consumption = 3, 2
    sas = _make_state_action_space(n_wealth=n_wealth, n_consumption=n_consumption)

    def mock_compute_intermediates(**kwargs: jnp.ndarray) -> _Reductions:  # noqa: ARG001
        # Return the fused-reduction dict the real closure produces after
        # productmap-wrapping + on-device reduction.
        return frozendict(
            {
                "U_nan_overall": jnp.array(0.0),
                "U_nan_by_wealth": jnp.zeros(n_wealth),
                "U_nan_by_consumption": jnp.zeros(n_consumption),
                "CE_nan_overall": jnp.array(0.0),
                "CE_nan_by_wealth": jnp.zeros(n_wealth),
                "CE_nan_by_consumption": jnp.zeros(n_consumption),
                "Q_nan_overall": jnp.array(0.0),
                "Q_nan_by_wealth": jnp.zeros(n_wealth),
                "Q_nan_by_consumption": jnp.zeros(n_consumption),
                "F_feasible_overall": jnp.array(1.0),
                "F_feasible_by_wealth": jnp.ones(n_wealth),
                "F_feasible_by_consumption": jnp.ones(n_consumption),
                "regime_probs": frozendict({"alive": jnp.array(1.0)}),
            }
        )

    with pytest.raises(InvalidValueFunctionError) as exc_info:
        validate_V(
            V_arr=_make_nan_V(3),
            age=0.0,
            regime_name="alive",
            partial_solution=frozendict({}),
            compute_intermediates=mock_compute_intermediates,
            state_action_space=sas,
            next_regime_to_V_arr=frozendict(
                {"alive": jnp.zeros(3)},
            ),
            flat_params=frozendict({}),
        )

    exc = exc_info.value
    assert exc.diagnostics is not None
    diagnostics: Mapping[str, JSONValue] = exc.diagnostics
    u_by_dim = cast("_MetricSummary", diagnostics["U_nan_fraction"])["by_dim"]
    assert "wealth" in u_by_dim, f"Expected 'wealth' in by_dim, got: {u_by_dim}"
    assert "consumption" in u_by_dim, (
        f"Expected 'consumption' in by_dim, got: {u_by_dim}"
    )


def _build_nan_model(
    *,
    execution_config: ExecutionConfig | None = None,
    household: bool = False,
) -> tuple[Model, UserParams]:
    """Build a minimal model that produces NaN in V during backward induction.

    As a household, both regimes are couples whose members share each utility.
    """

    @categorical(ordered=False)
    class _Rid:
        non_terminal: ScalarInt
        terminal: ScalarInt

    def utility(
        *,
        consumption: ContinuousAction,
        wealth: ContinuousState,
    ) -> FloatND:
        nan_term = jnp.where(wealth < 1.1, jnp.nan, 0.0)
        return jnp.log(consumption) + nan_term

    def next_wealth(
        *, wealth: ContinuousState, consumption: ContinuousAction
    ) -> ContinuousState:
        return wealth - consumption

    def borrowing_constraint(
        *, consumption: ContinuousAction, wealth: ContinuousState
    ) -> BoolND:
        return consumption <= wealth

    def terminal_utility() -> FloatND:
        return jnp.asarray(0.0)

    non_terminal = UserRegime(
        actions={"consumption": LinSpacedGrid(start=1, stop=2, n_points=3)},
        states={"wealth": LinSpacedGrid(start=1, stop=2, n_points=3)},
        state_transitions={"wealth": next_wealth},
        functions={
            "utility": CollectiveUtility(
                utilities={"m": utility, "f": utility}, tie_order=("f", "m")
            )
            if household
            else utility
        },
        constraints={"borrowing_constraint": borrowing_constraint},
    )
    terminal = UserRegime(
        functions={
            "utility": CollectiveUtility(
                utilities={"m": terminal_utility, "f": terminal_utility},
                tie_order=("f", "m"),
            )
            if household
            else terminal_utility
        },
    )
    model = Model(
        regimes={"non_terminal": non_terminal, "terminal": terminal},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_Rid,
        initial_nodes={0: "non_terminal"},
        edges={"non_terminal": {"terminal": 0}},
        execution_config=execution_config or ExecutionConfig(),
    )
    params = {
        "discount_factor": 0.95,
        "terminal": {},
    }
    return model, params


def _build_always_nan_model() -> tuple[Model, UserParams]:
    """Build a model whose utility is unconditionally NaN.

    Used to test checked and explicitly unchecked simulation independently of output.
    """

    @categorical(ordered=False)
    class _Rid:
        non_terminal: ScalarInt
        terminal: ScalarInt

    def utility(consumption: ContinuousAction) -> FloatND:
        return jnp.full_like(consumption, jnp.nan)

    def next_wealth(
        *, wealth: ContinuousState, consumption: ContinuousAction
    ) -> ContinuousState:
        return wealth - consumption

    def borrowing_constraint(
        *, consumption: ContinuousAction, wealth: ContinuousState
    ) -> BoolND:
        return consumption <= wealth

    non_terminal = UserRegime(
        actions={"consumption": LinSpacedGrid(start=1, stop=2, n_points=3)},
        states={"wealth": LinSpacedGrid(start=1, stop=2, n_points=3)},
        state_transitions={"wealth": next_wealth},
        functions={"utility": utility},
        constraints={"borrowing_constraint": borrowing_constraint},
    )
    terminal = UserRegime(
        functions={"utility": lambda: 0.0},
    )
    model = Model(
        regimes={"non_terminal": non_terminal, "terminal": terminal},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_Rid,
        initial_nodes={0: "non_terminal"},
        edges={"non_terminal": {"terminal": 0}},
    )
    params = {
        "discount_factor": 0.95,
        "terminal": {},
    }
    return model, params


@pytest.mark.parametrize("log_level", ["off", "warning", "progress", "debug"])
def test_simulate_runtime_checks_reject_nan_at_every_log_level(
    log_level: LogLevel,
) -> None:
    """Automatic solve rejects NaN independently of diagnostic verbosity."""
    model, params = _build_always_nan_model()
    initial_conditions = {
        "wealth": jnp.array([1.5]),
        "age": jnp.array([0.0]),
        "regime_id": jnp.zeros(1, dtype=jnp.int32),
    }
    with pytest.raises(InvalidValueFunctionError, match="NaN"):
        model.simulate(
            params=params,
            initial_conditions=initial_conditions,
            log_level=log_level,
        )


@pytest.mark.parametrize("log_level", ["off", "warning", "progress", "debug"])
def test_simulate_runtime_checks_false_permits_nan_at_every_log_level(
    log_level: LogLevel,
) -> None:
    """Explicitly disabled checks permit NaN independently of output level."""
    model, params = _build_always_nan_model()
    initial_conditions = {
        "wealth": jnp.array([1.5]),
        "age": jnp.array([0.0]),
        "regime_id": jnp.zeros(1, dtype=jnp.int32),
    }
    result = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        log_level=log_level,
        runtime_checks=False,
    )
    assert set(result._raw_results) == {"non_terminal", "terminal"}


@pytest.mark.parametrize("household", [False, True], ids=["single", "household"])
@pytest.mark.parametrize("log_level", ["off", "warning", "progress", "debug"])
def test_nan_diagnostics_end_to_end(
    *, log_level: LogLevel, household: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    """Real model: `model.solve()` attaches a diagnostics dict when V has NaN.

    This exercises the full build → productmap → reduction → summarize
    chain. If `_build_compute_intermediates_per_period` does not produce
    a dict-returning closure, `_summarize_diagnostics` silently fails
    (broad try/except) and `exc.diagnostics` is missing. A household's
    intermediates carry a member axis, which the reduction folds into each
    state-action cell.
    """
    model, params = _build_nan_model(household=household)

    with pytest.raises(InvalidValueFunctionError) as exc_info:
        model.solve(log_level=log_level, params=params)

    if log_level == "off":
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""

    exc = exc_info.value
    assert exc.diagnostics is not None, (
        "Diagnostic enrichment failed: exception has no diagnostics attribute. "
        "Likely cause: compute_intermediates closure returns a tuple but "
        "_summarize_diagnostics expects a dict — see _wrap_with_reduction."
    )
    diagnostics: Mapping[str, JSONValue] = exc.diagnostics
    assert "U_nan_fraction" in diagnostics
    by_dim = cast("_MetricSummary", diagnostics["U_nan_fraction"])["by_dim"]
    assert "wealth" in by_dim
    assert "consumption" in by_dim


def test_diagnostic_failure_preserves_original_error() -> None:
    """If diagnostics crash, the original InvalidValueFunctionError survives."""
    sas = _make_state_action_space()

    def broken_compute_intermediates(**kwargs: jnp.ndarray) -> NoReturn:  # noqa: ARG001
        msg = "intentional diagnostic failure"
        raise RuntimeError(msg)

    with pytest.raises(InvalidValueFunctionError, match="NaN"):
        validate_V(
            V_arr=_make_nan_V(),
            age=0.0,
            regime_name="test",
            partial_solution=frozendict({}),
            compute_intermediates=broken_compute_intermediates,
            state_action_space=sas,
            next_regime_to_V_arr=frozendict(
                {"test": jnp.zeros(3)},
            ),
            flat_params=frozendict({}),
        )


class _MetricSummary(TypedDict):
    overall: float
    by_dim: frozendict[str, tuple[float, ...]]


@pytest.mark.parametrize(
    ("age", "printed"),
    [(jnp.int32(30), "30"), (jnp.asarray(30.0), "30"), (jnp.asarray(91 / 3), "30.33")],
    ids=["int", "whole-float", "fraction"],
)
def test_nan_error_names_the_age_as_integer_when_whole_else_two_decimals(
    *, age: ScalarInt | ScalarFloat, printed: str
) -> None:
    error = value_function_nan_error(n_nan=1, total=2, age=age)
    assert str(error).startswith(f"Value function at age {printed}: ")
