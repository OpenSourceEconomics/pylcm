"""Tests for lazy NaN diagnostic enrichment in validate_V."""

from collections.abc import Mapping
from typing import NoReturn, Unpack, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from typing_extensions import TypedDict

import _lcm.regime_building.diagnostics as diagnostics_module
import _lcm.solution.validate_V as value_validation
from _lcm.engine import StateActionSpace
from _lcm.execution.compiler_memory import compiler_memory_bytes
from _lcm.solution.validate_V import _Reductions, validate_V, value_function_nan_error
from _lcm.typing import JSONValue
from _lcm.utils.logging import LogLevel
from lcm import (
    CollectiveUtility,
    ExecutionConfig,
    Model,
    StochasticTransition,
    Transition,
    categorical,
    fixed_transition,
)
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
from tests.simulation._callback_types import DiagnosticEnrichment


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


@categorical(ordered=False)
class _RouletteRegimeId:
    alive: ScalarInt
    lucky: ScalarInt
    unlucky: ScalarInt


def _roulette_utility(
    *, wealth: ContinuousState, assets: ContinuousState, consumption: ContinuousAction
) -> FloatND:
    return jnp.where((assets > 0.6) & (consumption > 1.5), jnp.nan, wealth)


def _roulette_affordable(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> BoolND:
    return consumption <= wealth


def _roulette(wealth: ContinuousState) -> FloatND:
    share = jnp.where(wealth > 2.5, 0.5, 0.0)
    return jnp.stack([jnp.zeros_like(share), share, 1.0 - share])


def _lucky_utility() -> FloatND:
    return jnp.asarray(jnp.inf)


def _unlucky_utility() -> FloatND:
    return jnp.asarray(-jnp.inf)


def _build_roulette_model(*, n_points: tuple[int, int, int]) -> Model:
    """Build a one-decision model over wealth, assets and consumption.

    Utility is NaN where assets exceed 0.6 and consumption exceeds 1.5. The
    continuation is NaN where wealth exceeds 2.5, since the agent then draws a
    value of plus or minus infinity with probability one half each.
    """
    n_wealth, n_assets, n_consumption = n_points
    return Model(
        regimes={
            "alive": UserRegime(
                states={
                    "wealth": LinSpacedGrid(start=1.0, stop=3.0, n_points=n_wealth),
                    "assets": LinSpacedGrid(start=0.0, stop=1.0, n_points=n_assets),
                },
                actions={
                    "consumption": LinSpacedGrid(
                        start=1.0, stop=2.0, n_points=n_consumption
                    )
                },
                state_transitions={
                    "wealth": fixed_transition("wealth"),
                    "assets": fixed_transition("assets"),
                },
                functions={"utility": _roulette_utility},
                constraints={"affordable": _roulette_affordable},
            ),
            "lucky": UserRegime(functions={"utility": _lucky_utility}),
            "unlucky": UserRegime(functions={"utility": _unlucky_utility}),
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_RouletteRegimeId,
        initial_nodes={0: "alive"},
        edges={
            "alive": Transition(
                targets={"lucky": 0, "unlucky": 0},
                law=StochasticTransition(func=_roulette),
            )
        },
    )


@pytest.mark.parametrize("rows", [1, 12, None], ids=["cells", "two-axes", "default"])
def test_nan_diagnostics_are_the_fractions_over_the_whole_product(
    *, monkeypatch: pytest.MonkeyPatch, rows: int | None
) -> None:
    """The fractions equal those of a NumPy count, for any size of the blocks."""
    if rows is not None:
        monkeypatch.setattr(diagnostics_module, "_OFF_GRID_BLOCK_ROWS", rows)
    with pytest.raises(InvalidValueFunctionError) as exc_info:
        _build_roulette_model(n_points=(5, 4, 3)).solve(
            params={"discount_factor": 0.95}, log_level="warning"
        )

    wealth, assets, consumption = np.meshgrid(
        np.linspace(1.0, 3.0, 5),
        np.linspace(0.0, 1.0, 4),
        np.linspace(1.0, 2.0, 3),
        indexing="ij",
    )
    feasible = consumption <= wealth
    utility_nan = (assets > 0.6) & (consumption > 1.5)
    continuation_nan = wealth > 2.5
    share = np.where(wealth > 2.5, 0.5, 0.0)
    expected = {
        "lucky": float(share.mean()),
        "unlucky": float(1.0 - share.mean()),
    }
    for key, marked, counted in (
        ("U_nan_fraction", utility_nan & feasible, feasible),
        ("CE_nan_fraction", continuation_nan & feasible, feasible),
        ("Q_nan_fraction", (utility_nan | continuation_nan) & feasible, feasible),
        ("F_feasible_fraction", feasible, np.ones_like(feasible)),
    ):
        expected[key] = float(marked.sum() / counted.sum())
        for name, other in (
            ("wealth", (1, 2)),
            ("assets", (0, 2)),
            ("consumption", (0, 1)),
        ):
            by_node = marked.sum(axis=other) / counted.sum(axis=other)
            expected |= {
                f"{key}/{name}/{node}": float(fraction)
                for node, fraction in enumerate(by_node)
            }

    assert exc_info.value.diagnostics is not None
    diagnostics: Mapping[str, JSONValue] = exc_info.value.diagnostics
    actual = dict(cast("Mapping[str, float]", diagnostics["regime_probs"]))
    for key in (
        "U_nan_fraction",
        "CE_nan_fraction",
        "Q_nan_fraction",
        "F_feasible_fraction",
    ):
        metric = cast("_MetricSummary", diagnostics[key])
        actual[key] = metric["overall"]
        actual |= {
            f"{key}/{name}/{node}": fraction
            for name, fractions in metric["by_dim"].items()
            for node, fraction in enumerate(fractions)
        }
    assert actual == pytest.approx(expected, rel=1e-6)


def test_nan_diagnostics_need_less_memory_than_one_array_of_all_cells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The program for 128 x 128 x 128 cells never holds a number for each cell."""
    temporary_bytes: list[int] = []
    enrich = value_validation._enrich_with_diagnostics

    def observe(**inputs: Unpack[DiagnosticEnrichment]) -> None:
        program = cast("jax.stages.Wrapped", inputs["compute_intermediates"])

        def compute(**kwargs: jax.Array) -> _Reductions:
            memory = compiler_memory_bytes(compiled=program.lower(**kwargs).compile())
            assert memory is not None
            assert memory.temp_size_in_bytes is not None
            temporary_bytes.append(memory.temp_size_in_bytes)
            return cast("_Reductions", program(**kwargs))

        enrich(**(inputs | {"compute_intermediates": compute}))

    monkeypatch.setattr(value_validation, "_enrich_with_diagnostics", observe)
    with pytest.raises(InvalidValueFunctionError) as exc_info:
        _build_roulette_model(n_points=(128, 128, 128)).solve(
            params={"discount_factor": 0.95}, log_level="warning"
        )
    assert exc_info.value.diagnostics is not None
    assert len(temporary_bytes) == 1
    assert temporary_bytes[0] < 128**3 * jnp.zeros(()).dtype.itemsize


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (
            jax.errors.JaxRuntimeError("RESOURCE_EXHAUSTED: Out of memory\ndetails"),
            (
                "it did not fit into the device memory "
                "(JaxRuntimeError: RESOURCE_EXHAUSTED: Out of memory)."
            ),
        ),
        (
            RuntimeError("intentional diagnostic failure"),
            "its computation failed (RuntimeError: intentional diagnostic failure).",
        ),
    ],
    ids=["memory", "other"],
)
def test_nan_error_says_why_its_breakdown_is_missing(
    *, failure: RuntimeError, reason: str
) -> None:
    """The NaN error is raised with a note if the breakdown cannot be computed."""

    def failing_compute_intermediates(**kwargs: jnp.ndarray) -> NoReturn:  # noqa: ARG001
        raise failure

    with pytest.raises(InvalidValueFunctionError, match="NaN") as exc_info:
        validate_V(
            V_arr=_make_nan_V(),
            age=0.0,
            regime_name="test",
            compute_intermediates=failing_compute_intermediates,
            state_action_space=_make_state_action_space(),
            next_regime_to_V_arr=frozendict({"test": jnp.zeros(3)}),
            flat_params=frozendict({}),
        )
    assert exc_info.value.__notes__ == [
        "\nThe breakdown of the NaN values by U, F, CE and Q is missing because "
        + reason
    ]
