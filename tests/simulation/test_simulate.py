import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol, TypedDict

import jax
import jax.numpy as jnp
import pandas as pd
import pytest
from numpy.testing import assert_array_almost_equal, assert_array_equal
from pandas.testing import assert_frame_equal

from _lcm.engine import Regime
from _lcm.execution.core_program import CoreProgramGraphAware
from _lcm.regime_building.finalize import finalize_regimes
from _lcm.regime_building.processing import process_regimes
from _lcm.simulation.additional_targets import _resolve_targets
from _lcm.simulation.result_metadata import _get_output_dtypes
from _lcm.simulation.simulate import (
    _lookup_values_from_indices,
    simulate,
)
from _lcm.typing import RegimeNamesToIds
from _lcm.utils.logging import get_logger
from lcm import (
    DeterministicTransition,
    DiscreteGrid,
    ExecutionConfig,
    InitialNodes,
    LinearAggregator,
    LinearExpectation,
    LinSpacedGrid,
    Model,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.ages import AgeGrid
from lcm.exceptions import InvalidAdditionalTargetsError
from lcm.regime import Regime as UserRegime
from lcm.result import (
    SimulationResult,
    _collect_array_tree_leaf_sizes,
)
from lcm.solver_api import SolutionResult
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    FloatND,
    FunctionName,
    RegimeName,
    ScalarInt,
    UserFunction,
    UserParams,
)
from tests.conftest import DECIMAL_PRECISION, bind_laws, build_prepared_structure
from tests.simulation.test_runtime_helpers import bind_eager_simulation
from tests.test_models.deterministic.regression import (
    START_AGE,
    RegimeId,
    dead,
    get_model,
    get_params,
    graph_bound_working_life_transitions,
    working_life,
    working_life_edges,
)


class _SimulateInputs(TypedDict):
    """The kernel-level inputs `simulate` takes besides params, values and agents."""

    regimes: frozendict[RegimeName, Regime]
    regime_names_to_ids: RegimeNamesToIds
    ages: AgeGrid
    simulation_output_dtypes: frozendict[str, pd.CategoricalDtype]


class _SolveStrippedDown(Protocol):
    """Solve the stripped-down model for a number of periods."""

    def __call__(
        self, *, n_periods: int
    ) -> tuple[SolutionResult, UserParams, Model]: ...


@pytest.fixture
def simulate_inputs() -> _SimulateInputs:
    ages = AgeGrid(start=0, inclusive_stop=1, step="Y")
    final_age_alive = 0
    updated_working_life = working_life.replace(
        actions={
            **working_life.actions,
            "consumption": working_life.actions["consumption"].replace(stop=100),  # ty: ignore[missing-attribute]
        },
    )
    user_regimes = {"working_life": updated_working_life, "dead": dead}
    laws = bind_laws(
        {
            "working_life": graph_bound_working_life_transitions(
                last_age=final_age_alive + 1
            ),
            "dead": None,
        }
    )
    regime_names_to_ids = frozendict(
        {name: jnp.int32(idx) for idx, name in enumerate(("working_life", "dead"))}
    )
    finalized_user_regimes = finalize_regimes(
        user_regimes=frozendict(user_regimes),
        laws=laws,
        derived_categoricals=frozendict(),
        koopmans_aggregator=LinearAggregator(),
        certainty_equivalent=LinearExpectation(),
    )
    regimes = process_regimes(
        user_regimes=finalized_user_regimes,
        ages=ages,
        regime_names_to_ids=regime_names_to_ids,
        enable_jit=True,
        prepared_structure=build_prepared_structure(
            regime_order=tuple(
                sorted(
                    regime_names_to_ids, key=lambda name: int(regime_names_to_ids[name])
                )
            ),
            user_regimes=finalized_user_regimes,
            laws=laws,
            ages=ages,
        ),
    )

    return {
        "regimes": bind_eager_simulation(regimes=regimes),
        "regime_names_to_ids": regime_names_to_ids,
        "ages": ages,
        "simulation_output_dtypes": _get_output_dtypes(
            shocks=frozendict(),
            user_regimes=finalize_regimes(
                user_regimes=frozendict(user_regimes),
                laws=laws,
                derived_categoricals=frozendict(),
                koopmans_aggregator=LinearAggregator(),
                certainty_equivalent=LinearExpectation(),
            ),
            regime_names_to_ids=regime_names_to_ids,
        ),
    }


def test_simulate_using_raw_inputs(simulate_inputs: _SimulateInputs) -> None:
    flat_params = frozendict(
        {
            "working_life": frozendict(
                {
                    "koopmans_aggregator__discount_factor": jnp.asarray(1.0),
                    "utility__disutility_of_work": jnp.asarray(1.0),
                    "working_life__next_wealth__interest_rate": jnp.asarray(0.05),
                }
            ),
            "dead": frozendict(),
            "edges": frozendict(
                {
                    "working_life": frozendict(
                        {
                            # `simulate` consumes already-canonical params; an
                            # `int` leaf is `int32` (a bare `jnp.asarray(0)` would
                            # be `int64` under x64).
                            "final_age_alive": jnp.asarray(0, dtype=jnp.int32),
                        }
                    )
                }
            ),
        }
    )

    result = simulate(
        flat_params=flat_params,
        period_to_regime_to_V_arr=frozendict(
            {
                0: frozendict(
                    {"working_life": jnp.zeros((100, 1)), "dead": jnp.zeros((1,))}
                ),
                1: frozendict(
                    {"working_life": jnp.zeros((100, 1)), "dead": jnp.zeros((1,))}
                ),
            }
        ),
        initial_conditions=frozendict(
            {
                "wealth": jnp.array([1.0, 50.400803]),
                "age": jnp.array([0.0, 0.0]),
                "regime_id": jnp.array(
                    [simulate_inputs["regime_names_to_ids"]["working_life"]] * 2
                ),
            }
        ),
        logger=get_logger(log_level="debug"),
        **simulate_inputs,
    )
    got = result.to_dataframe().query('regime_name == "working_life"')

    assert (got["labor_supply"] == "retire").all()
    assert_array_almost_equal(got["consumption"], [1.0, 50.400803])


@pytest.fixture
def iskhakov_et_al_2017_stripped_down_model_solution() -> _SolveStrippedDown:
    def _model_solution(*, n_periods: int) -> tuple[SolutionResult, UserParams, Model]:
        # remove wage function so that wage becomes a parameter
        updated_functions = {
            name: func
            for name, func in working_life.functions.items()
            if name != "wage"
        }
        stop_age = START_AGE + n_periods - 1
        ages = AgeGrid(start=START_AGE, inclusive_stop=stop_age, step="Y")
        updated_working_life = working_life.replace(functions=updated_functions)
        params = get_params(n_periods=n_periods)
        # Since wage function is removed, wage becomes a parameter for labor_income
        params["working_life"]["labor_income"] = {"wage": 1.5}  # ty: ignore[invalid-assignment]
        model = Model(
            regimes={"working_life": updated_working_life, "dead": dead},
            ages=ages,
            regime_id_class=RegimeId,
            initial_nodes={ages.exact_values[0]: "working_life"},
            edges=working_life_edges(ages),
        )
        period_to_regime_to_V_arr = model.solve(log_level="debug", params=params)
        return period_to_regime_to_V_arr, params, model

    return _model_solution


def test_simulate_using_model_methods(
    iskhakov_et_al_2017_stripped_down_model_solution: _SolveStrippedDown,
) -> None:
    n_periods = 4
    period_to_regime_to_V_arr, params, model = (
        iskhakov_et_al_2017_stripped_down_model_solution(
            n_periods=n_periods,
        )
    )

    result = model.simulate(
        log_level="debug",
        params=params,
        solution=period_to_regime_to_V_arr,
        initial_conditions={
            "wealth": jnp.array([20.0, 150, 250, 320]),
            "age": jnp.array([18.0, 18.0, 18.0, 18.0]),
            "regime_id": jnp.array([RegimeId.working_life] * 4),
        },
    )
    df = result.to_dataframe(
        additional_targets=["utility", "borrowing_constraint"]
    ).query('regime_name == "working_life"')

    # Check expected columns. `nested_policy_fallback` is deliberately absent:
    # this is a plain discrete-continuous model with no nested (continuous-outer)
    # policy read, so there is no fallback that could ever fire. The column is
    # published only by regimes that can actually take that path -- see
    # `test_nested_policy_fallback_column_is_published` in
    # `test_simulate_n_nbegm_continuous.py` for the other half of the contract.
    expected_cols = {
        "period",
        "age",
        "value",
        "labor_supply",
        "consumption",
        "wealth",
        "utility",
        "borrowing_constraint",
        "agent_id",
        "regime_name",
    }
    assert expected_cols == set(df.columns)

    # Everyone retires in the last period
    assert (df.loc[df["period"] == n_periods - 1, "labor_supply"] == "retire").all()

    # Higher wealth leads to higher consumption and value in each period
    # (data is sorted by agent_id which corresponds to increasing initial wealth)
    for col in ["consumption", "value"]:
        is_monotonic = df.groupby("period")[col].apply(
            lambda x: x.is_monotonic_increasing
        )
        assert is_monotonic.all(), (
            f"{col} should increase with wealth within each period"
        )


def test_grid_search_simulation_with_supplied_values_dispatches_its_decision_program(
    iskhakov_et_al_2017_stripped_down_model_solution: _SolveStrippedDown,
) -> None:
    """Supplying solved values still computes the agent's own decision."""
    period_to_regime_to_V_arr, params, model = (
        iskhakov_et_al_2017_stripped_down_model_solution(n_periods=2)
    )
    regime = model._regimes["working_life"]

    assert isinstance(regime.solution.period_kernels[0], CoreProgramGraphAware)
    assert regime.simulation.programs.decision[0].name == "simulate_decision"

    result = model.simulate(
        log_level="debug",
        params=params,
        solution=period_to_regime_to_V_arr,
        initial_conditions={
            "wealth": jnp.array([20.0]),
            "age": jnp.array([18.0]),
            "regime_id": jnp.array([RegimeId.working_life]),
        },
    )

    assert result.n_agents == 1


def test_simulate_with_only_discrete_actions() -> None:
    from tests.test_models.deterministic.discrete import (  # noqa: PLC0415
        RegimeId as DiscreteRegimeId,
    )
    from tests.test_models.deterministic.discrete import (  # noqa: PLC0415
        get_model,
        get_params,
    )

    model = get_model(n_periods=3)
    params = get_params(n_periods=3, wage=1.5, discount_factor=1.0, interest_rate=0.0)

    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.array([0.0, 2.0]),
            "age": jnp.array([50.0, 50.0]),
            "regime_id": jnp.array([DiscreteRegimeId.working_life] * 2),
        },
    )
    got = result.to_dataframe().query('regime_name == "working_life"')

    # Expected: sorted by (agent_id, period)
    # Agent 0: wealth=low -> works, low consumption; wealth=high -> retires, high
    # Agent 1: wealth=high -> retires, high; wealth=medium -> retires, high
    expected = pd.DataFrame(
        {
            "agent_id": [0, 0, 1, 1],
            "period": [0, 1, 0, 1],
            "wealth": ["low", "high", "high", "medium"],
            "labor_supply": ["work", "retire", "retire", "retire"],
            "consumption": ["low", "high", "high", "high"],
        }
    )

    assert_frame_equal(
        got[
            ["agent_id", "period", "wealth", "labor_supply", "consumption"]
        ].reset_index(drop=True),
        expected,
        check_dtype=False,
        check_categorical=False,
    )


def test_effect_of_discount_factor_on_last_period() -> None:
    n_periods = 6
    model = get_model(n_periods=n_periods)

    # low discount_factor
    params_low = get_params(
        n_periods=n_periods,
        discount_factor=0.9,
        disutility_of_work=1.0,
    )

    # high discount_factor
    params_high = get_params(
        n_periods=n_periods,
        discount_factor=0.99,
        disutility_of_work=1.0,
    )

    initial_wealth = jnp.array([20.0, 50, 70])

    params_low = get_params(
        n_periods=n_periods, discount_factor=0.9, disutility_of_work=1.0
    )
    params_high = get_params(
        n_periods=n_periods, discount_factor=0.99, disutility_of_work=1.0
    )

    df_low = (
        model.simulate(
            log_level="debug",
            params=params_low,
            initial_conditions={
                "wealth": initial_wealth,
                "age": jnp.array([18.0, 18.0, 18.0]),
                "regime_id": jnp.array([RegimeId.working_life] * 3),
            },
        )
        .to_dataframe()
        .query('regime_name == "working_life"')
    )

    df_high = (
        model.simulate(
            log_level="debug",
            params=params_high,
            initial_conditions={
                "wealth": initial_wealth,
                "age": jnp.array([18.0, 18.0, 18.0]),
                "regime_id": jnp.array([RegimeId.working_life] * 3),
            },
        )
        .to_dataframe()
        .query('regime_name == "working_life"')
    )

    # Higher beta (more patient) should lead to higher value in later periods
    merged = df_low.merge(
        df_high, on=["agent_id", "period"], suffixes=("_low", "_high")
    )
    period_4 = merged.query("period == 4")
    assert (period_4["value_low"] <= period_4["value_high"]).all()


def test_effect_of_disutility_of_work() -> None:
    n_periods = 6
    model = get_model(n_periods=n_periods)

    # low disutility_of_work
    params_low = get_params(
        n_periods=n_periods,
        discount_factor=1.0,
        disutility_of_work=0.2,
    )

    # high disutility_of_work
    params_high = get_params(
        n_periods=n_periods,
        discount_factor=1.0,
        disutility_of_work=1.5,
    )

    initial_wealth = jnp.array([20.0, 50, 70])

    params_low = get_params(
        n_periods=n_periods, discount_factor=1.0, disutility_of_work=0.2
    )
    params_high = get_params(
        n_periods=n_periods, discount_factor=1.0, disutility_of_work=1.5
    )

    df_low = (
        model.simulate(
            log_level="debug",
            params=params_low,
            initial_conditions={
                "wealth": initial_wealth,
                "age": jnp.array([18.0, 18.0, 18.0]),
                "regime_id": jnp.array([RegimeId.working_life] * 3),
            },
        )
        .to_dataframe()
        .query('regime_name == "working_life"')
    )

    df_high = (
        model.simulate(
            log_level="debug",
            params=params_high,
            initial_conditions={
                "wealth": initial_wealth,
                "age": jnp.array([18.0, 18.0, 18.0]),
                "regime_id": jnp.array([RegimeId.working_life] * 3),
            },
        )
        .to_dataframe()
        .query('regime_name == "working_life"')
    )

    # Merge results for easy comparison
    merged = df_low.merge(
        df_high, on=["agent_id", "period"], suffixes=("_low", "_high")
    )

    # Lower disutility of work -> work more -> consume more
    assert (merged["consumption_low"] >= merged["consumption_high"]).all()

    # Lower disutility -> retire later (work=0, retire=1, lower code = more work)
    assert (
        merged["labor_supply_low"].cat.codes.to_numpy()
        <= merged["labor_supply_high"].cat.codes.to_numpy()
    ).all()


def test_to_dataframe_use_categorical_codes_parameter() -> None:
    """`use_categorical_codes` switches discrete columns between labels and codes."""

    model = get_model(n_periods=3)
    params = get_params(n_periods=3)
    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.array([20.0, 50.0]),
            "age": jnp.array([18.0, 18.0]),
            "regime_id": jnp.array([RegimeId.working_life] * 2),
        },
    )

    # By default, discrete columns are Categorical with string labels.
    df_labels = result.to_dataframe()
    for col in ["regime_name", "labor_supply"]:
        assert df_labels[col].dtype.name == "category", f"{col} should be categorical"
    assert set(df_labels["labor_supply"].cat.categories) == {"work", "retire"}

    # use_categorical_codes=True: discrete columns have numeric codes
    df_codes = result.to_dataframe(use_categorical_codes=True)
    assert df_codes["labor_supply"].dtype.kind in "iuf"  # integer/unsigned/float
    assert set(df_codes["labor_supply"].dropna().unique()).issubset({0, 1})


@pytest.fixture
def regression_simulation_result() -> SimulationResult:
    """Shared fixture for available_targets tests."""

    model = get_model(n_periods=3)
    params = get_params(n_periods=3)
    return model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.array([20.0, 50.0]),
            "age": jnp.array([18.0, 18.0]),
            "regime_id": jnp.array([RegimeId.working_life] * 2),
        },
    )


def test_available_targets_property(
    regression_simulation_result: SimulationResult,
) -> None:
    """Test that available_targets shows what can be computed."""
    result = regression_simulation_result
    assert {"utility", "borrowing_constraint"} <= set(result.available_targets)


_NAME_LISTINGS = ("regime_names", "state_names", "action_names", "available_targets")


@pytest.mark.parametrize("name", _NAME_LISTINGS)
def test_simulation_result_name_listing_is_a_tuple(
    *, regression_simulation_result: SimulationResult, name: str
) -> None:
    """Each name listing of a simulation result is a tuple."""
    assert isinstance(getattr(regression_simulation_result, name), tuple)


@pytest.mark.parametrize("name", _NAME_LISTINGS)
def test_simulation_result_name_listing_cannot_be_mutated(
    *, regression_simulation_result: SimulationResult, name: str
) -> None:
    """Writing into a name listing of a simulation result is refused."""
    names = getattr(regression_simulation_result, name)

    with pytest.raises(TypeError):
        names[0] = "renamed"


def test_additional_targets_all(
    regression_simulation_result: SimulationResult,
) -> None:
    """Test that additional_targets='all' computes all available targets."""
    result = regression_simulation_result
    df = result.to_dataframe(additional_targets="all")
    assert set(result.available_targets) <= set(df.columns)


@pytest.mark.parametrize("as_list", [False, True])
def test_published_targets_match_all(
    *, regression_simulation_result: SimulationResult, as_list: bool
) -> None:
    """The published target sequence computes the same columns and values as all."""
    result = regression_simulation_result
    targets = list(result.available_targets) if as_list else result.available_targets
    assert_frame_equal(
        result.to_dataframe(additional_targets=targets),
        result.to_dataframe(additional_targets="all"),
    )


@pytest.mark.parametrize("as_list", [False, True])
def test_save_published_targets_match_all(
    *, regression_simulation_result: SimulationResult, tmp_path: Path, as_list: bool
) -> None:
    """Saving an explicit published target sequence writes every target's values."""
    result = regression_simulation_result
    expected = result.to_dataframe(additional_targets="all")
    targets = list(result.available_targets) if as_list else result.available_targets
    result.save(directory=tmp_path / "result", df_additional_targets=targets)
    assert_frame_equal(
        pd.read_feather(tmp_path / "result/simulated_data.arrow"),
        expected.where(expected.notna(), None),
    )


@pytest.mark.parametrize("additional_targets", [("utility",), ["utility"], (), []])
def test_resolve_explicit_targets_as_tuple(
    additional_targets: Sequence[FunctionName],
) -> None:
    """Explicit target sequences retain their names and order in an immutable tuple."""
    assert _resolve_targets(
        additional_targets=tuple(additional_targets), available_targets=("utility",)
    ) == tuple(additional_targets)


@pytest.mark.parametrize("boundary", ["dataframe", "save"])
@pytest.mark.parametrize("targets", ["utility", "", "al"])
def test_target_boundaries_reject_bare_strings(
    *,
    regression_simulation_result: SimulationResult,
    tmp_path: Path,
    boundary: Literal["dataframe", "save"],
    targets: FunctionName,
) -> None:
    """Other bare strings are refused before persistence consumes the result."""
    result = regression_simulation_result
    if boundary == "save":
        with pytest.raises(InvalidAdditionalTargetsError, match=r"sequence.*all"):
            result.save(directory=tmp_path / "result", df_additional_targets=targets)
        assert not (tmp_path / "result").exists()
    else:
        with pytest.raises(InvalidAdditionalTargetsError, match=r"sequence.*all"):
            result.to_dataframe(additional_targets=targets)


def test_additional_targets_all_with_stochastic_transitions() -> None:
    """Test that additional_targets='all' works with stochastic transition models.

    Stochastic weight functions (e.g. `weight_next_health`) must not appear in
    `available_targets`, or `additional_targets='all'` fails.
    """
    from lcm_examples.mortality import RegimeId as StochasticRegimeId  # noqa: PLC0415
    from tests.test_models.stochastic import (  # noqa: PLC0415
        Health,
        PartnerStatus,
        get_model,
        get_params,
    )

    model = get_model(n_periods=3)
    params = get_params(n_periods=3)

    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.array([20.0, 50.0]),
            "health": jnp.array([Health.good, Health.bad]),
            "partner": jnp.array([PartnerStatus.single, PartnerStatus.partnered]),
            "age": jnp.array([40.0, 40.0]),
            "regime_id": jnp.array([StochasticRegimeId.working_life] * 2),
        },
    )

    # Stochastic weight functions should NOT be in available_targets
    for target in result.available_targets:
        assert not target.startswith("weight_"), (
            f"Stochastic weight function '{target}' should not be in available_targets"
        )

    # additional_targets="all" should work without error
    df = result.to_dataframe(additional_targets="all")
    assert set(result.available_targets) <= set(df.columns)


def test_retrieve_actions() -> None:
    got = _lookup_values_from_indices(
        flat_indices=jnp.array([0, 3, 7], dtype=jnp.int32),
        grids=(jnp.linspace(0, 1, 5), jnp.linspace(10, 20, 6)),
    )
    assert_array_equal(got[0], jnp.array([0, 0, 0.25]))
    assert_array_equal(got[1], jnp.array([10, 16, 12]))


def test_simulation_result_save_load_roundtrip(tmp_path: Path) -> None:
    """`SimulationResult.save(directory=...)` + `load(directory=...)` preserve content.

    A round-trip through the on-disk format must produce a result whose
    `to_dataframe()` output matches the original, including all metadata
    (regime / state / action names, available targets, period and agent
    counts).
    """
    model = get_model(n_periods=3)
    params = get_params(n_periods=3)
    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.array([20.0, 50.0]),
            "age": jnp.array([18.0, 18.0]),
            "regime_id": jnp.array([RegimeId.working_life] * 2),
        },
    )

    # `save` releases device-pinned state including `self._regimes`, so any
    # property derived from regimes must be captured before save runs.
    expected_df = result.to_dataframe()

    save_dir = tmp_path / "result"
    result.save(directory=save_dir)
    loaded = SimulationResult.load(directory=save_dir)

    assert loaded.n_periods == result.n_periods
    assert loaded.n_agents == result.n_agents
    assert loaded.regime_names == result.regime_names
    assert loaded.state_names == result.state_names
    assert loaded.action_names == result.action_names
    assert loaded.available_targets == result.available_targets

    assert_frame_equal(loaded.to_dataframe(), expected_df)


def test_load_solution_reads_value_arrays_without_the_per_agent_artifacts(
    tmp_path: Path,
) -> None:
    """`SimulationResult.load_solution` returns the saved value arrays alone.

    A consumer that only compares or reuses value functions reads `V_arr/` and
    nothing else, so the per-agent checkpoint and the metadata pickle are not
    needed — and neither is the device placement their leaves were saved under.
    """
    model = get_model(n_periods=3)
    params = get_params(n_periods=3)
    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.array([20.0, 50.0]),
            "age": jnp.array([18.0, 18.0]),
            "regime_id": jnp.array([RegimeId.working_life] * 2),
        },
    )
    # `save` releases the in-memory solution, so snapshot it beforehand.
    expected = {
        period: {name: jnp.asarray(V_arr) for name, V_arr in by_regime.items()}
        for period, by_regime in result.step_to_regime_to_V_arr.items()
    }

    save_dir = tmp_path / "result"
    result.save(directory=save_dir)
    shutil.rmtree(save_dir / "arrays")
    (save_dir / "metadata.pkl").unlink()

    got = SimulationResult.load_solution(directory=save_dir)

    assert {period: sorted(by_regime) for period, by_regime in got.items()} == {
        period: sorted(by_regime) for period, by_regime in expected.items()
    }
    for period, by_regime in expected.items():
        for name, V_arr in by_regime.items():
            assert_array_equal(got[period][name], V_arr)


def test_loaded_result_computes_additional_targets_matching_original(
    tmp_path: Path,
) -> None:
    """A loaded result computes `additional_targets` identically to the original.

    The target DAG is evaluated against the regime's `flat_params`, so this is the
    on-load consumer of the persisted parameters: `to_dataframe(additional_targets=
    ["utility"])` on the reloaded result must match the original run.
    """
    model = get_model(n_periods=3)
    params = get_params(n_periods=3)
    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.array([20.0, 50.0]),
            "age": jnp.array([18.0, 18.0]),
            "regime_id": jnp.array([RegimeId.working_life] * 2),
        },
    )
    expected_df = result.to_dataframe(additional_targets=["utility"])

    save_dir = tmp_path / "result"
    result.save(directory=save_dir, df_additional_targets=["utility"])
    loaded = SimulationResult.load(directory=save_dir)

    assert_frame_equal(loaded.to_dataframe(additional_targets=["utility"]), expected_df)


def test_save_overwrites_existing_output_directory(tmp_path: Path) -> None:
    """`save` into a directory that already holds a checkpoint overwrites it.

    Re-running a pipeline writes into the same output directory, so `save` must
    replace any `V_arr/` / `arrays/` checkpoint already present (and tolerate an
    orphaned `.orbax-checkpoint-tmp` left by an interrupted prior save) rather than
    failing. The reloaded result reflects the second run.
    """
    model = get_model(n_periods=3)
    params = get_params(n_periods=3)
    initial_conditions = {
        "wealth": jnp.array([20.0, 50.0]),
        "age": jnp.array([18.0, 18.0]),
        "regime_id": jnp.array([RegimeId.working_life] * 2),
    }
    save_dir = tmp_path / "result"

    first = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions=initial_conditions,
    )
    first.save(directory=save_dir)

    # An interrupted prior save can leave an orphaned orbax staging directory.
    (save_dir / "arrays.orbax-checkpoint-tmp-stale").mkdir()

    second = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions=initial_conditions,
    )
    expected_df = second.to_dataframe()
    second.save(directory=save_dir)

    loaded = SimulationResult.load(directory=save_dir)
    assert_frame_equal(loaded.to_dataframe(), expected_df)


def test_save_writes_simulated_data_arrow_matching_to_dataframe(tmp_path: Path) -> None:
    """`save(directory=...)` writes a `simulated_data.arrow` file at the directory root.

    The file's contents read back via `pd.read_feather` must match
    `result.to_dataframe(use_categorical_codes=False)` — i.e. the base columns only.
    `save` defaults to `df_additional_targets=None` to keep the artifact
    small; downstream consumers needing extra targets pass them
    explicitly or work with the full `SimulationResult` after `load`.
    """
    model = get_model(n_periods=3)
    params = get_params(n_periods=3)
    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.array([20.0, 50.0]),
            "age": jnp.array([18.0, 18.0]),
            "regime_id": jnp.array([RegimeId.working_life] * 2),
        },
    )

    expected = result.to_dataframe(use_categorical_codes=False)

    save_dir = tmp_path / "result"
    result.save(directory=save_dir)
    arrow_path = save_dir / "simulated_data.arrow"
    assert arrow_path.is_file()

    assert_frame_equal(pd.read_feather(arrow_path), expected, check_exact=True)


def test_save_leaves_the_result_usable_and_unchanged(tmp_path: Path) -> None:
    """`save` only writes: the result keeps its values, solution and regimes.

    A caller frees the result's device memory by dropping the result.
    """
    model = get_model(n_periods=3)
    params = get_params(n_periods=3)
    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.array([20.0, 50.0]),
            "age": jnp.array([18.0, 18.0]),
            "regime_id": jnp.array([RegimeId.working_life] * 2),
        },
    )
    before = {name: id(value) for name, value in vars(result).items()}
    expected = result.to_dataframe(use_categorical_codes=False)
    assert len(result.step_to_regime_to_V_arr) > 0
    assert result.solution is not None

    result.save(directory=tmp_path / "result")

    assert {name: id(value) for name, value in vars(result).items()} == before
    assert len(result.step_to_regime_to_V_arr) > 0
    assert_frame_equal(
        result.to_dataframe(use_categorical_codes=False), expected, check_exact=True
    )


def test_simulation_result_with_provenance_returns_a_new_result() -> None:
    """The published copy carries the provenance; the original is unchanged."""
    model = get_model(n_periods=3)
    params = get_params(n_periods=3)
    result = model.simulate(
        log_level="off",
        params=params,
        initial_conditions={
            "wealth": jnp.array([20.0, 50.0]),
            "age": jnp.array([18.0, 18.0]),
            "regime_id": jnp.array([RegimeId.working_life] * 2),
        },
    )
    before = {name: id(value) for name, value in vars(result).items()}

    published = result._with_provenance(
        regimes=frozendict({}), solution=None, durable_identity=False
    )

    assert published is not result
    assert {name: id(value) for name, value in vars(result).items()} == before
    assert published._regimes == frozendict({})
    assert published.solution is None
    assert published._durable_identity is False
    assert published._raw_results is result._raw_results


def test_collect_array_tree_leaf_sizes_orders_leaves_by_size_descending() -> None:
    """Leaves come back biggest-first with shape, dtype, and byte count.

    A `(100,)` float32 leaf at the same depth as a `(2,)` float32 leaf yields
    two entries ordered by descending byte count: 400 then 8.
    """
    tree = {
        "regime_A": {"big": jnp.zeros((100,), dtype=jnp.float32)},
        "regime_B": {"small": jnp.zeros((2,), dtype=jnp.float32)},
    }

    leaves = _collect_array_tree_leaf_sizes(tree=tree)

    assert [(leaf.shape, leaf.n_bytes) for leaf in leaves] == [((100,), 400), ((2,), 8)]


def test_collect_array_tree_leaf_sizes_ranks_ties_by_path() -> None:
    """Equal sizes are ranked by path, not by the order the tree was written in."""
    tree = {
        "regime_B": {"v": jnp.zeros((2,), dtype=jnp.float32)},
        "regime_A": {"v": jnp.zeros((2,), dtype=jnp.float32)},
    }

    leaves = _collect_array_tree_leaf_sizes(tree=tree)

    assert [leaf.path for leaf in leaves] == ["regime_A.v", "regime_B.v"]


def test_collect_array_tree_leaf_sizes_returns_a_tuple() -> None:
    """The leaf records come back as an immutable sequence."""
    tree = {"regime_A": {"big": jnp.zeros((2,), dtype=jnp.float32)}}

    assert isinstance(_collect_array_tree_leaf_sizes(tree=tree), tuple)


def test_collect_array_tree_leaf_sizes_records_path_dtype_and_size() -> None:
    """Each leaf carries the full dotted path, shape, dtype, and byte count.

    For a `(3, 4)` int32 leaf nested under `"raw_results.r.7.actions.foo"`,
    the helper records `n_bytes = 3 * 4 * 4`, `shape = (3, 4)`, and `dtype`
    matching `jnp.int32`.
    """
    tree = {
        "raw_results": {
            "r": {"7": {"actions": {"foo": jnp.zeros((3, 4), dtype=jnp.int32)}}}
        }
    }

    [leaf] = _collect_array_tree_leaf_sizes(tree=tree)

    assert leaf.path == "raw_results.r.7.actions.foo"
    assert leaf.shape == (3, 4)
    assert leaf.dtype == jnp.int32
    assert leaf.n_bytes == 3 * 4 * 4


def test_random_experiment_metadata_survives_save_load(
    *, tmp_path: Path, regression_simulation_result: SimulationResult
) -> None:
    """A saved panel identifies its random addresses, PRNG and floating precision."""
    result = regression_simulation_result
    assert dict(result.randomness) == {
        "address_version": "pylcm.random.v1",
        "prng_impl": "threefry2x32",
        "taste_prng_impl": "threefry2x32",
        "precision": "float64" if jax.config.jax_enable_x64 else "float32",
    }
    with pytest.raises(TypeError):
        result.randomness["precision"] = "altered"  # ty: ignore[invalid-assignment]
    directory = tmp_path / "random-panel"
    result.save(directory=directory)
    restored = SimulationResult.load(directory=directory)
    assert restored.randomness == result.randomness


# The names of a result follow the declared order


@categorical(ordered=False)
class _DeclaredOrderRegimeId:
    retirement: ScalarInt
    working_life: ScalarInt


@categorical(ordered=False)
class _SingleRegimeId:
    working_life: ScalarInt
    retirement: ScalarInt


@categorical(ordered=True)
class _Work:
    no: ScalarInt
    yes: ScalarInt


def _order_utility(
    *,
    consumption: ContinuousAction,
    work: DiscreteAction,
    health: ContinuousState,
    skill: ContinuousState,
) -> FloatND:
    return jnp.log(consumption) - 0.5 * work * (1.5 - health) + 0.01 * skill


def _order_earnings(*, work: DiscreteAction, skill: ContinuousState) -> FloatND:
    return work * (1.0 + skill)


def _order_next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction, earnings: FloatND
) -> ContinuousState:
    return wealth - consumption + earnings


def _order_next_pension(*, earnings: FloatND) -> ContinuousState:
    return 0.5 * earnings


def _order_budget(*, wealth: ContinuousState, consumption: ContinuousAction) -> BoolND:
    return consumption <= wealth


def _order_utility_retired(
    *, wealth: ContinuousState, pension: ContinuousState, health: ContinuousState
) -> FloatND:
    return jnp.log(wealth + pension) + 0.1 * health


def _order_utility_bare_retired() -> FloatND:
    return jnp.asarray(0.0)


def _order_next_regime_shared() -> ScalarInt:
    return _DeclaredOrderRegimeId.retirement


def _order_next_regime_single() -> ScalarInt:
    return _SingleRegimeId.retirement


def _unit_grid() -> LinSpacedGrid:
    return LinSpacedGrid(start=0, stop=1, n_points=2)


def _get_declared_order_model(*, retirement_shares_states: bool) -> Model:
    """Two periods of work, then retirement; every name group out of the alphabet.

    With `retirement_shares_states`, retirement has the lower regime id, is written
    second, and declares `wealth` and `health` in another order than working life.
    """
    wealth = LinSpacedGrid(start=1, stop=5, n_points=3, off_grid="extrapolate")
    ages = AgeGrid(start=20, inclusive_stop=21, step="Y")
    working_life = UserRegime(
        states={"skill": _unit_grid(), "wealth": wealth, "health": _unit_grid()},
        state_transitions={
            "skill": fixed_transition("skill"),
            "wealth": _order_next_wealth,
            "health": fixed_transition("health"),
            **({"pension": _order_next_pension} if retirement_shares_states else {}),
        },
        actions={
            "work": DiscreteGrid(category_class=_Work),
            "consumption": LinSpacedGrid(start=0.5, stop=2, n_points=3),
        },
        functions={"utility": _order_utility, "earnings": _order_earnings},
        constraints={"budget": _order_budget},
    )
    retirement = (
        UserRegime(
            states={"wealth": wealth, "pension": _unit_grid(), "health": _unit_grid()},
            functions={"utility": _order_utility_retired},
        )
        if retirement_shares_states
        else UserRegime(functions={"utility": _order_utility_bare_retired})
    )
    return Model(
        edges={
            "working_life": Transition(
                targets={"retirement": (20,)},
                law=DeterministicTransition(
                    func=_order_next_regime_shared
                    if retirement_shares_states
                    else _order_next_regime_single
                ),
            )
        },
        regimes={"working_life": working_life, "retirement": retirement},
        ages=ages,
        regime_id_class=(
            _DeclaredOrderRegimeId if retirement_shares_states else _SingleRegimeId
        ),
        initial_nodes={20: "working_life"},
    )


def _simulate_declared_order_model(
    *, retirement_shares_states: bool
) -> SimulationResult:
    model = _get_declared_order_model(retirement_shares_states=retirement_shares_states)
    return model.simulate(
        log_level="off",
        params={"discount_factor": 0.95},
        initial_conditions={
            "skill": jnp.array([0.0, 1.0]),
            "wealth": jnp.array([2.0, 4.0]),
            "health": jnp.array([1.0, 0.0]),
            "age": jnp.array([20.0, 20.0]),
            "regime_id": jnp.array([model.regime_names_to_ids["working_life"]] * 2),
        },
    )


@pytest.fixture(scope="module")
def single_regime_order_result() -> SimulationResult:
    return _simulate_declared_order_model(retirement_shares_states=False)


@pytest.fixture(scope="module")
def shared_states_order_result() -> SimulationResult:
    return _simulate_declared_order_model(retirement_shares_states=True)


def test_result_names_follow_the_declared_order_of_one_regime(
    single_regime_order_result: SimulationResult,
) -> None:
    """States and actions are listed as the regime declares them, not by alphabet."""
    assert single_regime_order_result.state_names == ("skill", "wealth", "health")
    assert single_regime_order_result.action_names == ("work", "consumption")


def test_dataframe_columns_follow_the_declared_order_of_one_regime(
    single_regime_order_result: SimulationResult,
) -> None:
    """The frame lists row identity, value, states, then actions, each as declared."""
    assert tuple(single_regime_order_result.to_dataframe().columns) == (
        "agent_id",
        "period",
        "regime_name",
        "value",
        "skill",
        "wealth",
        "health",
        "work",
        "consumption",
        "age",
    )


def test_shared_states_are_listed_where_the_first_regime_by_id_declares_them(
    shared_states_order_result: SimulationResult,
) -> None:
    """Regimes are read in the order of their ids; a name keeps its first place."""
    result = shared_states_order_result
    assert result.regime_names == ("retirement", "working_life")
    assert result.state_names == ("wealth", "pension", "health", "skill")
    assert result.action_names == ("work", "consumption")
    assert tuple(result.to_dataframe().columns) == (
        "agent_id",
        "period",
        "regime_name",
        "value",
        "wealth",
        "pension",
        "health",
        "skill",
        "work",
        "consumption",
        "age",
    )


def test_additional_targets_follow_the_declared_columns_in_request_order(
    single_regime_order_result: SimulationResult,
) -> None:
    """Requested targets come after `age`, in the order they were requested."""
    frame = single_regime_order_result.to_dataframe(
        additional_targets=("utility", "budget", "earnings")
    )
    assert tuple(frame.columns)[-7:] == (
        "health",
        "work",
        "consumption",
        "age",
        "utility",
        "budget",
        "earnings",
    )


def test_a_reloaded_result_keeps_the_declared_order(
    *, tmp_path: Path, shared_states_order_result: SimulationResult
) -> None:
    """Saving and loading returns the names and columns in the order they had."""
    result = shared_states_order_result
    expected = result.to_dataframe()
    result.save(directory=tmp_path / "result")

    loaded = SimulationResult.load(directory=tmp_path / "result")

    assert loaded.state_names == ("wealth", "pension", "health", "skill")
    assert loaded.action_names == ("work", "consumption")
    assert_frame_equal(loaded.to_dataframe(), expected)


def test_model_level_states_come_before_the_states_of_the_regime() -> None:
    """A regime lists the model-level names first, then its own as declared."""
    ages = AgeGrid(start=20, inclusive_stop=21, step="Y")
    working_life = UserRegime(
        states={
            "skill": _unit_grid(),
            "wealth": LinSpacedGrid(
                start=1, stop=5, n_points=3, off_grid="extrapolate"
            ),
        },
        state_transitions={
            "skill": fixed_transition("skill"),
            "wealth": _order_next_wealth,
        },
        actions={
            "work": DiscreteGrid(category_class=_Work),
            "consumption": LinSpacedGrid(start=0.5, stop=2, n_points=3),
        },
        functions={"utility": _order_utility, "earnings": _order_earnings},
        constraints={"budget": _order_budget},
    )
    model = Model(
        edges={
            "working_life": Transition(
                targets={"retirement": (20,)},
                law=DeterministicTransition(func=_order_next_regime_single),
            )
        },
        regimes={
            "working_life": working_life,
            "retirement": UserRegime(
                functions={"utility": _order_utility_bare_retired}
            ),
        },
        states={"health": _unit_grid()},
        state_transitions={"health": fixed_transition("health")},
        ages=ages,
        regime_id_class=_SingleRegimeId,
        initial_nodes={20: "working_life"},
    )

    result = model.simulate(
        log_level="off",
        params={"discount_factor": 0.95},
        initial_conditions={
            "skill": jnp.array([0.0, 1.0]),
            "wealth": jnp.array([2.0, 4.0]),
            "health": jnp.array([1.0, 0.0]),
            "age": jnp.array([20.0, 20.0]),
            "regime_id": jnp.array([_SingleRegimeId.working_life] * 2),
        },
    )

    assert result.state_names == ("health", "skill", "wealth")


def _offer_probs(labor_supply: DiscreteAction) -> FloatND:
    return jnp.array([0.1, 0.2, 0.3, 0.4]) + 0.0 * labor_supply


def _constant_offer_probs() -> FloatND:
    return jnp.array([0.1, 0.2, 0.3, 0.4])


def _single_offer(labor_supply: DiscreteAction) -> FloatND:
    return jnp.array([0.4]) + 0.0 * labor_supply


def _constant_single_offer() -> FloatND:
    return jnp.array([0.4])


def _best_offer(offer_probs: FloatND) -> FloatND:
    return offer_probs[-1]


def _result_with_array_function(
    *, offer_probs: UserFunction, agent_batch_size: int | None = None
) -> SimulationResult:
    """Simulate four agents in a model where one function returns four numbers."""
    ages = AgeGrid(start=START_AGE, inclusive_stop=START_AGE + 2, step="Y")
    return Model(
        regimes={
            "working_life": working_life.replace(
                functions={
                    **working_life.functions,
                    "offer_probs": offer_probs,
                    "best_offer": _best_offer,
                },
            ),
            "dead": dead,
        },
        output_only_functions=("best_offer",),
        ages=ages,
        regime_id_class=RegimeId,
        initial_nodes={START_AGE: "working_life"},
        edges=working_life_edges(ages),
        execution_config=ExecutionConfig(
            axis_widths={"agent": agent_batch_size} if agent_batch_size else {}
        ),
    ).simulate(
        log_level="off",
        params=get_params(n_periods=3),
        initial_conditions={
            "wealth": jnp.array([20.0, 30.0, 40.0, 50.0]),
            "age": jnp.full(4, float(START_AGE)),
            "regime_id": jnp.full(4, RegimeId.working_life, dtype=jnp.int32),
        },
    )


@pytest.mark.parametrize("agent_batch_size", [None, 4, 3])
@pytest.mark.parametrize("offer_probs", [_offer_probs, _constant_offer_probs])
def test_array_valued_target_is_refused_by_name(
    *, offer_probs: UserFunction, agent_batch_size: int | None
) -> None:
    """The message names function, regime and shape; other targets still work.

    The number of agents equals the number of entries, so an array that depends
    on no agent has the length of a column.
    """
    result = _result_with_array_function(
        offer_probs=offer_probs, agent_batch_size=agent_batch_size
    )
    for targets in (["offer_probs"], ["utility", "offer_probs"], "all"):
        with pytest.raises(
            InvalidAdditionalTargetsError,
            match=r"regime 'working_life'.*'offer_probs' \(shape \(4,\)\)",
        ):
            result.to_dataframe(additional_targets=targets)

    frame = result.to_dataframe(additional_targets=["best_offer", "utility"])
    alive = frame.loc[frame["regime_name"] == "working_life"]
    assert_array_almost_equal(
        alive["best_offer"], [0.4] * len(alive), decimal=DECIMAL_PRECISION
    )


@pytest.mark.parametrize("agent_batch_size", [None, 1, 3])
@pytest.mark.parametrize("offer_probs", [_single_offer, _constant_single_offer])
@pytest.mark.parametrize("targets", [("offer_probs",), ("utility", "offer_probs")])
def test_target_with_one_entry_is_a_number_per_row(
    *,
    targets: tuple[FunctionName, ...],
    offer_probs: UserFunction,
    agent_batch_size: int | None,
) -> None:
    """An array of length one counts as its entry, however the table is computed."""
    frame = _result_with_array_function(
        offer_probs=offer_probs, agent_batch_size=agent_batch_size
    ).to_dataframe(additional_targets=targets)
    alive = frame.loc[frame["regime_name"] == "working_life"]
    assert_array_almost_equal(
        alive["offer_probs"], [0.4] * len(alive), decimal=DECIMAL_PRECISION
    )


@categorical(ordered=False)
class _VisitedOrEmpty:
    visited: ScalarInt
    empty: ScalarInt


def _wealth_utility(wealth: ContinuousState) -> FloatND:
    return wealth


def _offers_by_wealth(wealth: ContinuousState) -> FloatND:
    return wealth * jnp.arange(4.0)


@pytest.mark.parametrize("offer_probs", [_offers_by_wealth, _constant_offer_probs])
def test_array_valued_target_is_refused_in_a_regime_without_agents(
    offer_probs: UserFunction,
) -> None:
    """The refusal does not depend on which regimes the simulated agents enter."""
    states = {"wealth": LinSpacedGrid(start=0.0, stop=1.0, n_points=2)}
    result = Model(
        n_periods=1,
        regimes={
            "visited": UserRegime(
                states=states, functions={"utility": _wealth_utility}
            ),
            "empty": UserRegime(
                states=states,
                functions={"utility": _wealth_utility, "offer_probs": offer_probs},
            ),
        },
        output_only_functions=("offer_probs",),
        regime_id_class=_VisitedOrEmpty,
        initial_nodes=InitialNodes(by_period={0: ("visited", "empty")}),
        edges={},
    ).simulate(
        log_level="off",
        params={},
        initial_conditions={
            "wealth": jnp.array([0.0, 1.0]),
            "period": jnp.zeros(2, dtype=jnp.int32),
            "regime_id": jnp.full(2, _VisitedOrEmpty.visited, dtype=jnp.int32),
        },
    )
    with pytest.raises(InvalidAdditionalTargetsError, match=r"regime 'empty'"):
        result.to_dataframe(additional_targets=("offer_probs",))
