import json
import math
import os
import shutil
import subprocess
import textwrap
from collections.abc import Callable, Mapping
from fractions import Fraction
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Literal, NamedTuple, cast

import jax
import numpy as np
import pandas as pd
import pytest
from jax import jacrev, jit, vmap
from jax import numpy as jnp
from numpy.testing import assert_array_almost_equal as aaae
from numpy.typing import NDArray
from pandas.testing import assert_frame_equal
from quantecon.markov.approximation import rouwenhorst as qe_rouwenhorst
from quantecon.markov.approximation import tauchen as qe_tauchen
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import norm
from typing_extensions import TypedDict

from _lcm.config import TEST_DATA
from _lcm.processes.ar1 import _AR1Process
from _lcm.processes.state_conditioned import conditioned_row
from _lcm.regime_building.processing import _get_weights_func_for_process
from _lcm.typing import DataclassInstance
from _lcm.utils.logging import LogLevel
from lcm import (
    AgeGrid,
    DiscreteGrid,
    InitialNodes,
    LinSpacedGrid,
    LogNormalIIDProcess,
    Model,
    NormalIIDProcess,
    NormalMixtureIIDProcess,
    Regime,
    RouwenhorstAR1Process,
    StateConditioned,
    TauchenAR1Process,
    TauchenNormalMixtureAR1Process,
    UniformIIDProcess,
    categorical,
)
from lcm.exceptions import GridInitializationError, InvalidValueFunctionError
from lcm.execution import ExecutionConfig
from lcm.solver_api import SolutionResult
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    Float1D,
    FloatND,
    Int1D,
    ParameterName,
    RegimeName,
    ScalarFloat,
    ScalarInt,
    UserParams,
)
from tests.conftest import DECIMAL_PRECISION, X64_ENABLED
from tests.test_models.on_nodes_oracles import (
    density_matrix,
    quadrature_matrix,
)
from tests.test_models.processes import (
    DistributionType,
    MultiRegimeId,
    RegimeId,
    get_initial_income,
    get_model,
    get_multi_regime_model,
    get_multi_regime_params,
    get_params,
)

# Grid centering is float-eps-limited at the active precision.
_CENTERING_DECIMAL = 10 if X64_ENABLED else 5
# Bound value error against independent finite-grid backward induction.
_LOGNORMAL_RELATIVE_VALUE_ERROR = 1e-4


def test_lognormal_fixture_wealth_transition_uses_income_levels() -> None:
    """Add a level-valued income draw once when carrying wealth forward."""
    model = get_model(n_periods=4, distribution_type="lognormal")
    transition = cast(
        "Callable[..., FloatND]",
        model.user_regimes["alive"].state_transitions["wealth"],
    )
    np.testing.assert_allclose(
        transition(
            wealth=jnp.asarray(1.0),
            consumption=jnp.asarray(0.5),
            income=jnp.asarray(2.0),
        ),
        2.5,
        rtol=10.0**-DECIMAL_PRECISION,
        atol=0,
    )


def test_lognormal_fixture_constraint_uses_income_levels() -> None:
    """Refuse consumption that exceeds wealth plus level-valued income."""
    model = get_model(n_periods=4, distribution_type="lognormal")
    constraint = cast(
        "Callable[..., BoolND]",
        model.user_regimes["alive"].constraints["wealth_constraint"],
    )
    np.testing.assert_array_equal(
        constraint(
            wealth=jnp.asarray(1.0),
            consumption=jnp.asarray(2.0),
            income=jnp.asarray(0.5),
        ),
        desired=False,
    )


def _solve_process_representation(
    distribution_type: Literal["normal", "lognormal"],
) -> tuple[SolutionResult, pd.DataFrame]:
    """Solve and simulate matched income economies with a common random seed."""
    model = get_model(n_periods=4, distribution_type=distribution_type)
    params = get_params(distribution_type)
    solution = model.solve(params=params, log_level="off")
    panel = model.simulate(
        params=params,
        initial_conditions={
            "health": jnp.asarray([0, 0], dtype=jnp.int32),
            "income": jnp.full(2, get_initial_income(distribution_type)),
            "wealth": jnp.asarray([1.0, 1.0]),
            "age": jnp.asarray([0.0, 0.0]),
            "regime_id": jnp.array([RegimeId.alive] * 2),
        },
        solution=solution,
        seed=42,
        log_level="off",
    ).to_dataframe()
    return solution, panel


@pytest.mark.skipif(
    not X64_ENABLED, reason="Income representation parity uses float64."
)
def test_lognormal_fixture_values_match_normal_income_representation() -> None:
    """Moving exponentiation into the income process preserves values and panel.

    Solved values agree in every period, and a common seed gives the same panel
    with income expressed in levels.
    """
    lognormal_solution, lognormal_panel = _solve_process_representation("lognormal")
    normal_solution, normal_panel = _solve_process_representation("normal")
    for period in (0, 1, 2):
        np.testing.assert_allclose(
            np.asarray(lognormal_solution.values[period]["alive"]),
            np.asarray(normal_solution.values[period]["alive"]),
            rtol=10.0**-DECIMAL_PRECISION,
            atol=0,
            err_msg=f"period {period}",
        )
    assert_frame_equal(
        lognormal_panel,
        normal_panel.assign(income=np.exp(normal_panel["income"])),
        rtol=10.0**-DECIMAL_PRECISION,
        atol=0,
    )


@pytest.mark.skipif(not X64_ENABLED, reason="Not working with 32-Bit because of RNG")
@pytest.mark.parametrize(
    "distribution_type", ["uniform", "normal", "lognormal", "tauchen", "rouwenhorst"]
)
def test_model_with_process(distribution_type: DistributionType) -> None:
    model = get_model(n_periods=4, distribution_type=distribution_type)
    params = get_params(distribution_type)

    got_solve = model.solve(
        log_level="debug",
        params=params,
    )

    got_simulate = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "health": jnp.asarray([0, 0], dtype=jnp.int32),
            "income": jnp.full(2, get_initial_income(distribution_type)),
            "wealth": jnp.asarray([1.0, 1.0]),
            "age": jnp.asarray([0.0, 0.0]),
            "regime_id": jnp.array([RegimeId.alive] * 2),
        },
        solution=got_solve,
        seed=42,
    ).to_dataframe()

    expected_simulate = pd.read_pickle(
        TEST_DATA / "processes" / "random-v1" / f"simulation_{distribution_type}.pkl"
    )
    expected_solve = (
        _lognormal_solution_reference()
        if distribution_type == "lognormal"
        else pd.read_pickle(
            TEST_DATA / "processes" / f"solution_{distribution_type}.pkl"
        )
    )
    # Compare solution (iterate over expected regimes — got may have additional ones)
    for period in expected_solve:
        for regime in expected_solve[period]:
            if distribution_type == "lognormal":
                np.testing.assert_allclose(
                    got_solve.values[period][regime][..., 0],
                    expected_solve[period][regime],
                    rtol=_LOGNORMAL_RELATIVE_VALUE_ERROR,
                    atol=0,
                )
            else:
                aaae(
                    expected_solve[period][regime],
                    got_solve.values[period][regime][..., 0],
                    decimal=5,
                )

    # Compare simulation (use tolerance to match solution comparison precision)
    # The stored frame is compared by column name; its column order is not pinned.
    assert set(got_simulate.columns) == set(expected_simulate.columns)
    assert_frame_equal(
        got_simulate,
        expected_simulate[list(got_simulate.columns)],
        check_dtype=False,
        atol=1e-5,
        check_column_type=False,
        check_categorical=False,
    )


def _lognormal_solution_reference() -> dict[int, dict[RegimeName, NDArray[np.float64]]]:
    """Enumerate actions and shocks independently on income/health/wealth axes."""
    roots, quadrature_weights = np.polynomial.hermite.hermgauss(5)
    income_nodes = np.exp(np.sqrt(2.0) * roots)
    probabilities = quadrature_weights / np.sqrt(np.pi)
    wealth_nodes = np.linspace(1.0, 5.0, 5)
    consumption_nodes = np.linspace(0.1, 2.0, 4)
    health_weights = (0.7, 1.0)
    continuation = np.zeros((5, 2, 5), dtype=np.float64)
    expected: dict[int, dict[RegimeName, NDArray[np.float64]]] = {
        3: {"dead": np.asarray(0.0, dtype=np.float64)}
    }
    for period in (2, 1, 0):
        expected_at_wealth_nodes = np.asarray(
            [
                math.fsum(
                    float(probabilities[income] * continuation[income, health, wealth])
                    / 2
                    for income in range(5)
                    for health in range(2)
                )
                for wealth in range(5)
            ]
        )
        values = np.empty_like(continuation)
        for income, level in enumerate(income_nodes):
            for health, preference in enumerate(health_weights):
                for wealth, assets in enumerate(wealth_nodes):
                    candidates = []
                    for consumption in consumption_nodes:
                        next_wealth = assets - consumption + level
                        if next_wealth < 0:
                            continue
                        following = float(
                            np.interp(
                                next_wealth, wealth_nodes, expected_at_wealth_nodes
                            )
                        )
                        if next_wealth < wealth_nodes[0]:
                            following = float(
                                expected_at_wealth_nodes[0]
                                + (next_wealth - wealth_nodes[0])
                                * (
                                    expected_at_wealth_nodes[1]
                                    - expected_at_wealth_nodes[0]
                                )
                            )
                        elif next_wealth > wealth_nodes[-1]:
                            following = float(
                                expected_at_wealth_nodes[-1]
                                + (next_wealth - wealth_nodes[-1])
                                * (
                                    expected_at_wealth_nodes[-1]
                                    - expected_at_wealth_nodes[-2]
                                )
                            )
                        candidates.append(
                            preference * math.log(float(consumption)) + following
                        )
                    values[income, health, wealth] = max(candidates)
        expected[period] = {"alive": values}
        continuation = values
    return expected


@pytest.mark.skipif(not X64_ENABLED, reason="The Bellman value bound is float64.")
@pytest.mark.coverage(backends=("cpu",), precisions="64")
def test_lognormal_values_match_the_discretized_bellman_recurrence() -> None:
    """Bound value errors against independent finite-grid backward induction."""
    model = get_model(n_periods=4, distribution_type="lognormal")
    params = get_params("lognormal")
    np.testing.assert_array_equal(params["alive"]["discount_factor"], 1.0)
    np.testing.assert_array_equal(
        params["alive"]["next_health"]["probs_array"], np.full((2, 2), 0.5)
    )
    assert tuple(model._regimes["alive"].solution.state_names) == (
        "income",
        "health",
        "wealth",
    )
    user_regime = model.user_regimes["alive"]
    consumption = user_regime.actions["consumption"]
    wealth = user_regime.states["wealth"]
    income = user_regime.states["income"]
    assert isinstance(consumption, LinSpacedGrid)
    assert isinstance(wealth, LinSpacedGrid)
    assert isinstance(income, LogNormalIIDProcess)
    np.testing.assert_array_equal(
        (params["alive"]["income"]["mu"], params["alive"]["income"]["sigma"]),
        (0.0, 1.0),
    )
    income_nodes = np.asarray(
        income.compute_gridpoints(mu=jnp.asarray(0.0), sigma=jnp.asarray(1.0))
    )
    consumption_nodes = np.asarray(consumption.to_jax())
    wealth_nodes = np.asarray(wealth.to_jax())
    assert income_nodes.shape == wealth_nodes.shape == (5,)
    assert consumption_nodes.shape == (4,)
    assert np.isfinite(income_nodes).all()
    assert (income_nodes > 0).all()
    np.testing.assert_allclose(
        consumption_nodes,
        np.linspace(0.1, 2.0, 4),
        rtol=10.0**-DECIMAL_PRECISION,
        atol=0,
    )
    np.testing.assert_array_equal(wealth_nodes, np.linspace(1.0, 5.0, 5))
    assert np.min(wealth_nodes) + np.min(income_nodes) > np.min(consumption_nodes)
    result = model.solve(params=params, log_level="off")
    for period, regimes in _lognormal_solution_reference().items():
        for regime, expected in regimes.items():
            actual = np.asarray(result.values[period][regime])[..., 0]
            assert actual.shape == expected.shape
            assert actual.dtype == np.asarray(jnp.asarray(0.0)).dtype
            np.testing.assert_allclose(
                actual, expected, rtol=_LOGNORMAL_RELATIVE_VALUE_ERROR, atol=0
            )


@pytest.mark.skipif(not X64_ENABLED, reason="Not working with 32-Bit because of RNG")
@pytest.mark.parametrize(
    "distribution_type", ["uniform", "normal", "lognormal", "tauchen", "rouwenhorst"]
)
def test_model_with_cross_regime_processes(distribution_type: DistributionType) -> None:
    """Verify cross-regime transitions work when both regimes have process grids.

    Reproducer for a crash where process-state `lambda: None` stubs leak from the
    source regime into cross-regime transition dicts, causing a `vmap` error in
    `joint_weights_from_marginals` (receives `None` instead of arrays).
    """
    model = get_multi_regime_model(
        n_periods=6,
        distribution_type=distribution_type,
    )
    params = get_multi_regime_params(distribution_type)

    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "health": jnp.zeros(2, dtype=jnp.int32),
            "income": jnp.full(2, get_initial_income(distribution_type)),
            "wealth": jnp.ones(2),
            "age": jnp.zeros(2),
            "regime_id": jnp.full(2, MultiRegimeId.work, dtype=jnp.int32),
        },
        seed=42,
    ).to_dataframe()
    assert set(result["regime_name"]) >= {"work", "retire"}


def test_multi_regime_reached_states_afford_the_lowest_consumption_node() -> None:
    """Income counted as spendable is carried forward, so no living row is stranded."""
    model = get_multi_regime_model(n_periods=6, distribution_type="normal")
    result = model.simulate(
        log_level="off",
        params=get_multi_regime_params("normal"),
        initial_conditions={
            "health": jnp.array([0, 1, 0, 1, 0, 1, 0], dtype=jnp.int32),
            "income": jnp.array([0.0, 0.5, -0.3, 0.2, 0.1, -0.1, 0.4]),
            "wealth": jnp.array([1.0, 2.0, 3.0, 1.5, 2.5, 4.0, 1.2]),
            "age": jnp.zeros(7),
            "regime_id": jnp.full(7, MultiRegimeId.work, dtype=jnp.int32),
        },
        seed=42,
    ).to_dataframe()
    living = result.loc[result["regime_name"].isin(["work", "retire"])]

    assert (living["wealth"] + np.exp(living["income"]) >= 0.1).all()


# Parametrized cases pair each class with its own keyword arguments, so the tests
# call a class as `Callable[..., _Process]` rather than through one signature.
type _Process = (
    UniformIIDProcess
    | NormalIIDProcess
    | LogNormalIIDProcess
    | NormalMixtureIIDProcess
    | TauchenAR1Process
    | RouwenhorstAR1Process
    | TauchenNormalMixtureAR1Process
)

_GRID_CLASSES_WITH_GH_KWARG = [
    (UniformIIDProcess, {}),
    (NormalIIDProcess, {"gauss_hermite": True}),
    (LogNormalIIDProcess, {"gauss_hermite": True}),
    (NormalMixtureIIDProcess, {}),
    (TauchenAR1Process, {"gauss_hermite": True}),
    (RouwenhorstAR1Process, {}),
    (TauchenNormalMixtureAR1Process, {}),
]


@pytest.mark.parametrize(("grid_cls", "extra_kw"), _GRID_CLASSES_WITH_GH_KWARG)
def test_process_grid_correct_shape_without_params(
    *, grid_cls: Callable[..., _Process], extra_kw: Mapping[str, float]
) -> None:
    """A process grid without params returns correct-shape arrays."""
    grid = grid_cls(n_points=3, **extra_kw)
    assert not grid.is_fully_specified
    assert grid.params_to_pass_at_runtime
    assert grid.get_gridpoints().shape == (3,)
    assert grid.get_transition_probs().shape == (3, 3)
    assert jnp.all(jnp.isnan(grid.get_gridpoints()))
    assert jnp.all(jnp.isnan(grid.get_transition_probs()))


@pytest.mark.parametrize(
    ("grid_cls", "kwargs"),
    [
        (UniformIIDProcess, {"start": 0.0, "stop": 1.0}),
        (
            NormalIIDProcess,
            {"gauss_hermite": True, "mu": 0.0, "sigma": 1.0},
        ),
        (
            NormalIIDProcess,
            {"gauss_hermite": False, "mu": 0.0, "sigma": 1.0, "n_std": 3.0},
        ),
        (
            LogNormalIIDProcess,
            {"gauss_hermite": True, "mu": 0.0, "sigma": 1.0},
        ),
        (
            LogNormalIIDProcess,
            {"gauss_hermite": False, "mu": 0.0, "sigma": 1.0, "n_std": 3.0},
        ),
        (
            TauchenAR1Process,
            {"gauss_hermite": True, "rho": 0.9, "sigma": 1.0, "mu": 0.0},
        ),
        (
            TauchenAR1Process,
            {"gauss_hermite": False, "rho": 0.9, "sigma": 1.0, "mu": 0.0, "n_std": 2},
        ),
        (
            NormalMixtureIIDProcess,
            {
                "n_std": 3.0,
                "p1": 0.9,
                "mu1": 0.0,
                "sigma1": 0.1,
                "mu2": -0.5,
                "sigma2": 0.3,
            },
        ),
        (RouwenhorstAR1Process, {"rho": 0.9, "sigma": 1.0, "mu": 0.0}),
        (
            TauchenNormalMixtureAR1Process,
            {
                "rho": 0.9,
                "mu": 1.0,
                "n_std": 3.0,
                "p1": 0.9,
                "mu1": 0.0,
                "sigma1": 0.1,
                "mu2": -0.5,
                "sigma2": 0.3,
            },
        ),
    ],
)
def test_process_grid_fully_specified_with_all_params(
    *, grid_cls: Callable[..., _Process], kwargs: Mapping[str, float]
) -> None:
    """A process grid with all params provided is fully specified."""
    grid = grid_cls(n_points=3, **kwargs)
    assert grid.is_fully_specified
    result = grid.get_gridpoints()
    assert result.shape == (3,)


type _AR1GridClass = type[
    TauchenAR1Process | RouwenhorstAR1Process | TauchenNormalMixtureAR1Process
]

_AR1_GRID_CLASSES = [TauchenAR1Process, RouwenhorstAR1Process]

_STATIONARY_GRID_CLASSES: list[_AR1GridClass] = [
    TauchenAR1Process,
    RouwenhorstAR1Process,
    TauchenNormalMixtureAR1Process,
]


def _make_ar1_grid(
    *, grid_cls: _AR1GridClass, rho: float
) -> TauchenAR1Process | RouwenhorstAR1Process | TauchenNormalMixtureAR1Process:
    if grid_cls is TauchenAR1Process:
        return TauchenAR1Process(
            n_points=5, rho=rho, sigma=0.5, mu=0.0, gauss_hermite=True
        )
    if grid_cls is RouwenhorstAR1Process:
        return RouwenhorstAR1Process(n_points=5, rho=rho, sigma=0.5, mu=0.0)
    return TauchenNormalMixtureAR1Process(
        n_points=5,
        rho=rho,
        mu=0.0,
        n_std=3.0,
        p1=0.7,
        mu1=0.0,
        sigma1=0.2,
        mu2=0.1,
        sigma2=0.3,
    )


@pytest.mark.parametrize("grid_cls", _STATIONARY_GRID_CLASSES)
@pytest.mark.parametrize("rho", [1.0, 1.2, -1.0, -1.2])
def test_ar1_rejects_nonstationary_persistence(
    *, grid_cls: _AR1GridClass, rho: float
) -> None:
    """A stationary grid cannot represent a unit-root or explosive process."""
    with pytest.raises(
        GridInitializationError,
        match=rf"{grid_cls.__name__}.*rho={rho}.*no stationary distribution",
    ):
        _make_ar1_grid(grid_cls=grid_cls, rho=rho)


@pytest.mark.parametrize("grid_cls", _STATIONARY_GRID_CLASSES)
@pytest.mark.parametrize("rho", [-0.9, 0.0, 0.9])
def test_ar1_stationary_nodes_are_finite(
    *, grid_cls: _AR1GridClass, rho: float
) -> None:
    """Stationary persistence gives finite grid nodes."""
    grid = _make_ar1_grid(grid_cls=grid_cls, rho=rho)
    assert jnp.isfinite(grid.get_gridpoints()).all()


@pytest.mark.parametrize("distribution_type", ["tauchen", "rouwenhorst"])
@pytest.mark.parametrize("rho", [1.0, 1.2, -1.0, -1.2])
def test_ar1_solve_rejects_nonstationary_runtime_persistence(
    *, distribution_type: Literal["tauchen", "rouwenhorst"], rho: float
) -> None:
    """Runtime persistence is checked before a solve places its process grid."""
    model = get_model(n_periods=2, distribution_type=distribution_type)
    params = get_params(distribution_type)
    params["alive"]["income"] = {**params["alive"]["income"], "rho": rho}
    with pytest.raises(GridInitializationError, match="no stationary distribution"):
        model.solve(params=params, log_level="off")


class _ScaleCase(NamedTuple):
    """A process whose standard deviations are still open."""

    name: str
    build: Callable[..., _Process]
    scales: tuple[ParameterName, ...]
    certain_value: float = math.nan
    """The shock without risk, for an IID process."""


_IID_SCALE_CASES = (
    _ScaleCase(
        name="NormalIIDProcess",
        build=partial(NormalIIDProcess, gauss_hermite=True, mu=1.0),
        scales=("sigma",),
        certain_value=1.0,
    ),
    _ScaleCase(
        name="NormalIIDProcess",
        build=partial(NormalIIDProcess, gauss_hermite=False, n_std=2.0, mu=1.0),
        scales=("sigma",),
        certain_value=1.0,
    ),
    _ScaleCase(
        name="LogNormalIIDProcess",
        build=partial(LogNormalIIDProcess, gauss_hermite=True, mu=0.0),
        scales=("sigma",),
        certain_value=1.0,
    ),
    _ScaleCase(
        name="LogNormalIIDProcess",
        build=partial(LogNormalIIDProcess, gauss_hermite=False, n_std=2.0, mu=0.0),
        scales=("sigma",),
        certain_value=1.0,
    ),
    _ScaleCase(
        name="NormalMixtureIIDProcess",
        build=partial(NormalMixtureIIDProcess, n_std=2.0, p1=0.3, mu1=0.7, mu2=0.7),
        scales=("sigma1", "sigma2"),
        certain_value=0.7,
    ),
)
_AR1_SCALE_CASES = (
    _ScaleCase(
        name="TauchenAR1Process",
        build=partial(TauchenAR1Process, gauss_hermite=True, rho=0.5, mu=0.0),
        scales=("sigma",),
    ),
    _ScaleCase(
        name="TauchenAR1Process",
        build=partial(
            TauchenAR1Process, gauss_hermite=False, n_std=2.0, rho=0.5, mu=0.0
        ),
        scales=("sigma",),
    ),
    _ScaleCase(
        name="RouwenhorstAR1Process",
        build=partial(RouwenhorstAR1Process, rho=0.5, mu=0.0),
        scales=("sigma",),
    ),
    _ScaleCase(
        name="TauchenNormalMixtureAR1Process",
        build=partial(
            TauchenNormalMixtureAR1Process,
            n_std=2.0,
            rho=0.5,
            mu=0.0,
            p1=0.3,
            mu1=0.7,
            mu2=0.7,
        ),
        scales=("sigma1", "sigma2"),
    ),
)
_SCALE_CASES = _IID_SCALE_CASES + _AR1_SCALE_CASES


def _case_id(case: _ScaleCase) -> str:
    return case.name


@pytest.mark.parametrize("case", _SCALE_CASES, ids=_case_id)
@pytest.mark.parametrize("value", [-0.2, math.nan, math.inf])
def test_process_refuses_an_impossible_standard_deviation(
    *, case: _ScaleCase, value: float
) -> None:
    """The message names the process and the parameter, for each parameter alone."""
    build, names = case.build, case.scales
    for name in names:
        scales = dict.fromkeys(names, 0.2) | {name: value}
        with pytest.raises(GridInitializationError, match=rf"{case.name}.*`{name}`"):
            build(n_points=5, **scales)


@pytest.mark.parametrize("entry", ["solve", "simulate"])
@pytest.mark.parametrize("case", _SCALE_CASES, ids=_case_id)
def test_negative_standard_deviation_in_params_is_refused(
    *, case: _ScaleCase, entry: str
) -> None:
    """A value given at solve time meets the same check as one in the model."""
    build, names = case.build, case.scales
    for name in names:
        model = _one_shock_model(
            build(n_points=5, **(dict.fromkeys(names, 0.2) | {name: None}))
        )
        with pytest.raises(
            GridInitializationError,
            match=rf"{case.name} 'shock' of regime 'alive': `{name}`.*-0.2",
        ):
            _run_one_shock_model(
                model=model, params=_shock_params({name: -0.2}), entry=entry, shock=1.0
            )


@pytest.mark.parametrize("at_runtime", [False, True])
@pytest.mark.parametrize("case", _AR1_SCALE_CASES, ids=_case_id)
def test_stationary_ar1_refuses_a_standard_deviation_of_zero(
    *, case: _ScaleCase, at_runtime: bool
) -> None:
    """Without risk the grid is one point and holds no other value of the process."""
    build, names = case.build, case.scales
    zeros = dict.fromkeys(names, 0.0)
    if not at_runtime:
        with pytest.raises(GridInitializationError, match="standard deviation of zero"):
            build(n_points=5, **zeros)
        return
    model = _one_shock_model(build(n_points=5))
    with pytest.raises(GridInitializationError, match="standard deviation of zero"):
        _run_one_shock_model(
            model=model, params=_shock_params(zeros), entry="solve", shock=0.0
        )


@pytest.mark.parametrize("at_runtime", [False, True])
@pytest.mark.parametrize("n_points", [4, 5])
@pytest.mark.parametrize("case", _IID_SCALE_CASES, ids=_case_id)
def test_iid_process_without_risk_gives_the_model_with_a_certain_shock(
    *, case: _ScaleCase, n_points: int, at_runtime: bool
) -> None:
    """Values and simulated choices are those of a direct maximization."""
    build, names = case.build, case.scales
    zeros = dict.fromkeys(names, 0.0)
    level = case.certain_value
    process = build(n_points=n_points, **({} if at_runtime else zeros))
    model = _one_shock_model(process)
    params = _shock_params(zeros) if at_runtime else {}

    solution = model.solve(params={"discount_factor": 0.95, **params}, log_level="off")
    values = (
        solution.value_array(step=0, regime="alive")
        .squeeze("member")
        .transpose("wealth", "shock")
    )
    grid = np.linspace(1.0, 5.0, 5)
    expected = np.array(
        [_value_with_certain_shock(wealth=w, level=level)[0] for w in grid]
    )
    aaae(
        np.asarray(values),
        np.repeat(expected[:, None], n_points, axis=1),
        decimal=DECIMAL_PRECISION,
    )

    frame = _run_one_shock_model(
        model=model, params=params, entry="simulate", shock=level
    )
    first = frame.query("period == 0")
    simulated = [
        _value_with_certain_shock(wealth=w, level=level) for w in (1.5, 3.0, 4.25)
    ]
    aaae(first["value"], [v for v, _ in simulated], decimal=DECIMAL_PRECISION)
    aaae(first["consumption"], [c for _, c in simulated], decimal=DECIMAL_PRECISION)
    last = frame.query("period == 1")
    aaae(last["shock"], np.full(3, level), decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("n_points", [4, 5])
@pytest.mark.parametrize("scales", [(0.0, 0.4), (0.4, 0.0), (0.0, 0.0)])
def test_mixture_with_a_certain_component_keeps_its_probability_in_one_bin(
    *, scales: tuple[float, float], n_points: int
) -> None:
    """A component without variance is a point, also on the edge of two bins."""
    p1, mu1, mu2 = 0.25, -0.3, 0.1
    process = NormalMixtureIIDProcess(
        n_points=n_points,
        n_std=2.0,
        p1=p1,
        mu1=mu1,
        mu2=mu2,
        sigma1=scales[0],
        sigma2=scales[1],
    )
    nodes = np.asarray(process.get_gridpoints())
    edges = (nodes[1:] + nodes[:-1]) / 2
    expected = np.zeros(n_points)
    for weight, mu, sigma in ((p1, mu1, scales[0]), (1 - p1, mu2, scales[1])):
        below = norm.cdf(edges, loc=mu, scale=sigma) if sigma else edges >= mu
        expected += weight * np.diff(np.concatenate([[0.0], below, [1.0]]))
    aaae(process.get_transition_probs()[0], expected, decimal=DECIMAL_PRECISION)


def test_symmetric_mixture_with_a_certain_component_on_a_bin_edge_sums_to_one() -> None:
    """A point between two bins belongs to exactly one of them."""
    for mean in (0.0, 0.1, 0.7, 3.3):
        rows = NormalMixtureIIDProcess(
            n_points=4, n_std=2.0, p1=0.5, mu1=mean, mu2=mean, sigma1=0.0, sigma2=0.3
        ).get_transition_probs()
        assert (np.asarray(rows) >= 0).all()
        aaae(rows.sum(axis=1), np.ones(4), decimal=DECIMAL_PRECISION)


def _exact_mixture_row(
    *,
    nodes: NDArray[np.floating],
    location: Fraction,
    components: tuple[tuple[float, float, float], ...],
) -> NDArray[np.float64]:
    """Bin a mixture on the exact midpoints of the nodes as stored.

    `components` holds the probability, mean and standard deviation of each.
    """
    exact = [Fraction(float(node)) for node in nodes]
    edges = [(low + high) / 2 for low, high in pairwise(exact)]
    row = np.zeros(len(nodes))
    for weight, mean, scale in components:
        distances = [float(edge - location - Fraction(mean)) for edge in edges]
        below = [norm.cdf(d / scale) if scale else float(d >= 0) for d in distances]
        row += weight * np.diff([0.0, *below, 1.0])
    return row


@pytest.mark.parametrize("intercept", ["zero", "income", "large", "neighbours"])
def test_mixture_ar1_bins_are_those_of_the_stored_nodes(intercept: str) -> None:
    """The intercept moves nodes and conditional mean together, at any size.

    With `neighbours`, the nodes are adjacent floating-point numbers, so that no bin
    edge can be represented.
    """
    neighbour = float(2 ** np.finfo(np.asarray(jnp.asarray(0.0)).dtype).nmant + 2)
    mu = {"zero": 0.0, "income": 0.5, "large": 1024.0, "neighbours": neighbour}[
        intercept
    ]
    process = TauchenNormalMixtureAR1Process(
        n_points=3,
        n_std=1.0,
        mu=mu,
        rho=0.0,
        p1=0.5,
        mu1=0.0,
        sigma1=1.0,
        mu2=0.0,
        sigma2=1.0,
    )
    nodes = np.asarray(process.get_gridpoints())
    expected = _exact_mixture_row(
        nodes=nodes, location=Fraction(mu), components=((1.0, 0.0, 1.0),)
    )
    rows = process.get_transition_probs()
    aaae(rows, np.tile(expected, (3, 1)), decimal=DECIMAL_PRECISION)
    value = jnp.asarray(nodes[0])
    aaae(
        process.transition_row_at(from_value=value, **process.params),
        expected,
        decimal=DECIMAL_PRECISION,
    )


def test_certain_mixture_component_belongs_to_the_bin_of_the_nearest_stored_node() -> (
    None
):
    """Also if the two nodes are adjacent floating-point numbers."""
    gap = float(np.finfo(np.asarray(jnp.asarray(0.0)).dtype).eps) / 2
    process = NormalMixtureIIDProcess(
        n_points=2,
        n_std=1.0,
        p1=0.5,
        mu1=1.0,
        sigma1=0.0,
        mu2=1.0 - gap,
        sigma2=gap,
    )
    expected = _exact_mixture_row(
        nodes=np.asarray(process.get_gridpoints()),
        location=Fraction(0),
        components=((0.5, 1.0, 0.0), (0.5, 1.0 - gap, gap)),
    )
    aaae(process.get_transition_probs()[0], expected, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("n_points", [2, 3, 5, 7])
@pytest.mark.parametrize("case", _IID_SCALE_CASES, ids=_case_id)
def test_outer_nodes_without_risk_equal_the_simulated_draw(
    *, case: _ScaleCase, n_points: int
) -> None:
    """The draw is a node, so the solved values and policies are read exactly."""
    means = ("mu1", "mu2") if "Mixture" in case.name else ("mu",)
    for level in (0.1, 0.7, 1.3, 7.72):
        process = cast(
            "NormalIIDProcess",
            case.build(
                n_points=n_points,
                **(dict.fromkeys(case.scales, 0.0) | dict.fromkeys(means, level)),
            ),
        )
        draw = process.draw_shock(params=process.params, key=jax.random.key(0))
        nodes = np.asarray(process.get_gridpoints())
        np.testing.assert_array_equal(nodes[[0, -1]], np.asarray(draw))


def test_tauchen_with_one_node_stays_on_it() -> None:
    """The only node takes all probability."""
    process = TauchenAR1Process(
        n_points=1, gauss_hermite=True, rho=0.5, mu=0.0, sigma=0.2
    )
    np.testing.assert_array_equal(process.get_transition_probs(), [[1.0]])


@pytest.mark.parametrize(
    ("grid_cls", "kwargs", "remedy"),
    [
        (NormalIIDProcess, {"gauss_hermite": False}, "gauss_hermite=True"),
        (LogNormalIIDProcess, {"gauss_hermite": False}, "gauss_hermite=True"),
        (TauchenAR1Process, {"gauss_hermite": False}, "gauss_hermite=True"),
        (NormalMixtureIIDProcess, {}, "at least two nodes"),
        (TauchenNormalMixtureAR1Process, {}, "at least two nodes"),
    ],
)
def test_one_equally_spaced_node_is_refused(
    *, grid_cls: Callable[..., _Process], kwargs: Mapping[str, bool], remedy: str
) -> None:
    """The only node would lie at the lower end of the grid, far from the mean."""
    with pytest.raises(
        GridInitializationError, match=rf"{remedy}.*replace the shock by a constant"
    ):
        grid_cls(n_points=1, **kwargs)


@pytest.mark.parametrize(
    ("process", "center"),
    [
        (NormalIIDProcess(n_points=1, gauss_hermite=True, mu=0.7, sigma=0.2), 0.7),
        (
            LogNormalIIDProcess(n_points=1, gauss_hermite=True, mu=0.7, sigma=0.2),
            np.exp(0.7),
        ),
        (
            TauchenAR1Process(
                n_points=1, gauss_hermite=True, rho=0.5, mu=0.7, sigma=0.2
            ),
            0.7 / (1 - 0.5),
        ),
        (RouwenhorstAR1Process(n_points=1, rho=0.5, mu=0.7, sigma=0.2), 0.7 / 0.5),
        (UniformIIDProcess(n_points=1, start=1.0, stop=2.0), 1.5),
    ],
    ids=["normal", "lognormal", "tauchen", "rouwenhorst", "uniform"],
)
def test_one_node_of_another_rule_lies_at_the_center(
    *, process: _Process, center: float
) -> None:
    """One node stands for the center of the distribution."""
    aaae(process.get_gridpoints(), [center], decimal=DECIMAL_PRECISION)


def test_mixture_with_equal_means_at_solve_time_is_certain() -> None:
    """A mean given in `params` equals the same mean given in the model."""
    model = _one_shock_model(
        TauchenNormalMixtureAR1Process(
            n_points=3,
            n_std=2.0,
            rho=0.5,
            mu=0.0,
            p1=0.3,
            mu1=0.1,
            sigma1=0.0,
            sigma2=0.0,
        )
    )
    with pytest.raises(GridInitializationError, match="standard deviation of zero"):
        _run_one_shock_model(
            model=model, params=_shock_params({"mu2": 0.1}), entry="solve", shock=0.0
        )


def test_tauchen_on_nodes_without_risk_moves_to_the_conditional_mean() -> None:
    """The nodes stay in place, so the next value is `rho * y`, split between nodes."""
    nodes = np.array([-1.0, 0.0, 1.0])
    build = partial(TauchenAR1Process.on_nodes, nodes=nodes, rho=0.25, sigma=0.0)
    quadrature = build(transition_rule="innovation_quadrature").get_transition_probs()
    aaae(
        quadrature,
        [[0.25, 0.75, 0.0], [0.0, 1.0, 0.0], [0.0, 0.75, 0.25]],
        decimal=DECIMAL_PRECISION,
    )
    # The mean 0.5 of the last row lies on the edge and belongs to one bin.
    midpoint = TauchenAR1Process.on_nodes(
        nodes=nodes, rho=0.5, sigma=0.0
    ).get_transition_probs()
    aaae(np.asarray(midpoint).sum(axis=1), np.ones(3), decimal=DECIMAL_PRECISION)
    np.testing.assert_array_equal(np.sort(np.asarray(midpoint))[:, :2], 0.0)
    with pytest.raises(GridInitializationError, match="no density"):
        build(transition_rule="density")


def test_conditioned_standard_deviation_names_the_process() -> None:
    """A category without a positive value is refused with process and parameter."""
    for value in (0.0, -0.2):
        with pytest.raises(
            GridInitializationError, match=r"NormalIIDProcess: a conditioned `sigma`"
        ):
            NormalIIDProcess(
                n_points=5,
                gauss_hermite=False,
                n_std=2.0,
                mu=0.0,
                sigma=StateConditioned(on="risk", by={"low": value, "high": 0.2}),
            )


@categorical(ordered=False)
class _AliveDeadId:
    alive: ScalarInt
    dead: ScalarInt


_CONSUMPTION = np.linspace(0.5, 5.0, 46)


def _utility_with_shock(
    *, consumption: ContinuousAction, shock: ContinuousState
) -> FloatND:
    return jnp.log(consumption) + 0.1 * shock


def _bequest_with_shock(*, wealth: ContinuousState, shock: ContinuousState) -> FloatND:
    return wealth + shock


def _wealth_after_consumption(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _within_budget(*, wealth: ContinuousState, consumption: ContinuousAction) -> BoolND:
    return consumption <= wealth


def _one_shock_model(process: _Process) -> Model:
    """Two periods of consumption and saving; the shock enters both of them."""
    wealth = LinSpacedGrid(start=1.0, stop=5.0, n_points=5)
    return Model(
        regimes={
            "alive": Regime(
                states={"wealth": wealth, "shock": process},
                actions={
                    "consumption": LinSpacedGrid(start=0.5, stop=5.0, n_points=46)
                },
                state_transitions={"wealth": _wealth_after_consumption},
                functions={"utility": _utility_with_shock},
                constraints={"budget": _within_budget},
            ),
            "dead": Regime(
                states={"wealth": wealth, "shock": process},
                functions={"utility": _bequest_with_shock},
            ),
        },
        regime_id_class=_AliveDeadId,
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        initial_nodes={0: "alive"},
        edges={"alive": {"dead": 0}},
    )


def _constant_payoff() -> FloatND:
    return jnp.asarray(1.0)


def _payoff_of_shock(shock: ContinuousState) -> FloatND:
    return 4.0 + shock


def _shock_on_entry(entry_shock: float) -> ContinuousState:
    return jnp.asarray(entry_shock)


@pytest.mark.parametrize("gauss_hermite", [False, True])
def test_entry_law_reaches_a_shock_without_risk(*, gauss_hermite: bool) -> None:
    """Entry at the only possible value works, and any other value is refused."""
    process = NormalIIDProcess(
        n_points=3,
        gauss_hermite=gauss_hermite,
        n_std=None if gauss_hermite else 2.0,
        mu=0.7,
        sigma=0.0,
    )
    model = Model(
        regimes={
            "alive": Regime(
                functions={"utility": _constant_payoff},
                state_transitions={"shock": {"dead": _shock_on_entry}},
            ),
            "dead": Regime(
                states={"shock": process}, functions={"utility": _payoff_of_shock}
            ),
        },
        regime_id_class=_AliveDeadId,
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        initial_nodes={0: "alive"},
        edges={"alive": {"dead": 0}},
    )

    def solve(entry_shock: float) -> SolutionResult:
        return model.solve(
            params={"discount_factor": 0.5, "entry_shock": entry_shock},
            log_level="warning",
        )

    value = solve(0.7).value_array(step=0, regime="alive")
    aaae(np.asarray(value).squeeze(), 1.0 + 0.5 * 4.7, decimal=DECIMAL_PRECISION)
    with pytest.raises(InvalidValueFunctionError):
        solve(0.8)


def _shock_params(values: dict[ParameterName, float]) -> UserParams:
    """Give both regimes the same parameters of the shock."""
    return {regime: {"shock": values} for regime in ("alive", "dead")}


def _value_with_certain_shock(*, wealth: float, level: float) -> tuple[float, float]:
    """Maximize over the same choices when both shocks equal `level`."""
    choices = _CONSUMPTION[wealth + 1e-6 >= _CONSUMPTION]
    values = np.log(choices) + 0.1 * level + 0.95 * (wealth - choices + level)
    best = int(np.argmax(values))
    return float(values[best]), float(choices[best])


def _run_one_shock_model(
    *, model: Model, params: UserParams, entry: str, shock: float
) -> pd.DataFrame:
    params = {"discount_factor": 0.95, **params}
    if entry == "solve":
        model.solve(params=params, log_level="off")
        return pd.DataFrame()
    return model.simulate(
        params=params,
        initial_conditions={
            "age": jnp.zeros(3),
            "wealth": jnp.array([1.5, 3.0, 4.25]),
            "shock": jnp.full(3, shock),
            "regime_id": jnp.full(3, _AliveDeadId.alive, dtype=jnp.int32),
        },
        log_level="off",
        seed=0,
    ).to_dataframe()


type _Ar1Kind = Literal["tauchen-gh", "tauchen-linspace", "rouwenhorst", "mixture"]
_AR1_KINDS: tuple[_Ar1Kind, ...] = (
    "tauchen-gh",
    "tauchen-linspace",
    "rouwenhorst",
    "mixture",
)


@categorical(ordered=False)
class _ActiveOnlyId:
    active: ScalarInt


@categorical(ordered=False)
class _ActiveDormantId:
    active: ScalarInt
    dormant: ScalarInt


def _unit_utility() -> ScalarFloat:
    return jnp.asarray(1.0)


def _income_utility(income: ContinuousState) -> FloatND:
    return income


def _ar1_grid_without_rho(
    grid_kind: _Ar1Kind,
) -> TauchenAR1Process | RouwenhorstAR1Process | TauchenNormalMixtureAR1Process:
    if grid_kind == "mixture":
        return TauchenNormalMixtureAR1Process(
            n_points=3,
            mu=0.0,
            n_std=3.0,
            p1=0.7,
            mu1=0.0,
            sigma1=0.2,
            mu2=0.1,
            sigma2=0.3,
        )
    if grid_kind == "rouwenhorst":
        return RouwenhorstAR1Process(n_points=3, sigma=0.2, mu=0.0)
    if grid_kind == "tauchen-gh":
        return TauchenAR1Process(n_points=3, gauss_hermite=True, sigma=0.2, mu=0.0)
    return TauchenAR1Process(
        n_points=3, gauss_hermite=False, n_std=3.0, sigma=0.2, mu=0.0
    )


def _terminal_model(
    *,
    regimes: dict[str, Regime],
    regime_id_class: type[DataclassInstance],
    enable_jit: bool,
) -> Model:
    return Model(
        regimes=regimes,
        edges={},
        n_periods=1,
        initial_nodes=InitialNodes(by_period={0: "active"}),
        regime_id_class=regime_id_class,
        enable_jit=enable_jit,
        durable_identity=False,
    )


def _active_agent() -> dict[str, Int1D]:
    return {
        "period": jnp.array([0], dtype=jnp.int32),
        "regime_id": jnp.full(1, _ActiveOnlyId.active, dtype=jnp.int32),
    }


def _float_dtype() -> np.dtype:
    return np.dtype(np.float64 if X64_ENABLED else np.float32)


@pytest.mark.parametrize("grid_kind", _AR1_KINDS)
@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("entry", ["solve", "simulate", "simulate-with-solution"])
def test_unreachable_regime_with_runtime_rho_needs_no_parameters(
    *, grid_kind: _Ar1Kind, enable_jit: bool, entry: str
) -> None:
    """A regime no agent can enter imposes no runtime-rho parameter.

    The active terminal cell has constant utility 1, so its value and its single
    simulated row are known exactly, independent of any model machinery.
    """
    model = _terminal_model(
        regimes={
            "active": Regime(functions={"utility": _unit_utility}),
            "dormant": Regime(
                states={"income": _ar1_grid_without_rho(grid_kind)},
                functions={"utility": _income_utility},
            ),
        },
        regime_id_class=_ActiveDormantId,
        enable_jit=enable_jit,
    )
    assert model.get_params_template()["dormant"] == {}
    expected = np.asarray([1.0], dtype=_float_dtype())
    if entry == "solve":
        solution = model.solve(params={}, log_level="off")
        got = np.asarray(solution.values[0]["active"]).reshape(1)
    else:
        frame = model.simulate(
            params={},
            initial_conditions=_active_agent(),
            solution=(
                model.solve(params={}, log_level="off")
                if entry == "simulate-with-solution"
                else None
            ),
            log_level="off",
            seed=0,
        ).to_dataframe()
        assert frame["regime_name"].tolist() == ["active"]
        got = frame["value"].to_numpy()
    assert got.tobytes() == expected.tobytes()


@pytest.mark.parametrize("grid_kind", _AR1_KINDS)
@pytest.mark.parametrize("rho", [1.0, -1.0, 1.2, -1.2])
@pytest.mark.parametrize("entry", ["solve", "simulate", "simulate-with-solution"])
def test_active_runtime_rho_rejected_before_grid_realization(
    *, grid_kind: _Ar1Kind, rho: float, entry: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every public entry rejects nonstationary rho before computing process nodes."""
    grid = _ar1_grid_without_rho(grid_kind)
    model = _terminal_model(
        regimes={
            "active": Regime(
                states={"income": grid}, functions={"utility": _income_utility}
            )
        },
        regime_id_class=_ActiveOnlyId,
        enable_jit=False,
    )
    solution = (
        model.solve(params={"active": {"income": {"rho": 0.5}}}, log_level="off")
        if entry == "simulate-with-solution"
        else None
    )

    monkeypatch.setattr(type(grid), "compute_gridpoints", _fail_if_nodes_realized)
    with pytest.raises(GridInitializationError, match="no stationary distribution"):
        _call_entry(
            model=model,
            entry=entry,
            params={"active": {"income": {"rho": rho}}},
            solution=solution,
        )


def _fail_if_nodes_realized(
    self: _AR1Process,  # noqa: ARG001
    **kwargs: ScalarFloat | ScalarInt,  # noqa: ARG001
) -> Float1D:
    raise AssertionError("process nodes realized before rho was validated")


def _call_entry(
    *, model: Model, entry: str, params: UserParams, solution: SolutionResult | None
) -> None:
    if entry == "solve":
        model.solve(params=params, log_level="off")
    else:
        model.simulate(
            params=params,
            initial_conditions={**_active_agent(), "income": jnp.array([0.25])},
            solution=solution,
            log_level="off",
            seed=0,
        )


@pytest.mark.parametrize("grid_cls", _AR1_GRID_CLASSES)
def test_ar1_grid_centers_on_unconditional_mean(
    grid_cls: Callable[..., TauchenAR1Process | RouwenhorstAR1Process],
) -> None:
    """Midpoint of AR(1) gridpoints is approximately mu / (1 - rho)."""
    mu, rho = 2.0, 0.8
    kwargs: dict[str, float] = {"rho": rho, "sigma": 0.5, "mu": mu}
    if grid_cls is TauchenAR1Process:
        kwargs["gauss_hermite"] = True
    grid = grid_cls(n_points=11, **kwargs)
    points = grid.get_gridpoints()
    midpoint = (points[0] + points[-1]) / 2
    expected = mu / (1 - rho)
    aaae(midpoint, expected, decimal=_CENTERING_DECIMAL)


@pytest.mark.parametrize("grid_cls", _AR1_GRID_CLASSES)
def test_ar1_transition_probs_rows_sum_to_one(
    grid_cls: Callable[..., TauchenAR1Process | RouwenhorstAR1Process],
) -> None:
    """Each row of the transition matrix sums to 1."""
    kwargs: dict[str, float] = {"rho": 0.9, "sigma": 0.5, "mu": 1.0}
    if grid_cls is TauchenAR1Process:
        kwargs["gauss_hermite"] = True
    grid = grid_cls(n_points=7, **kwargs)
    P = grid.get_transition_probs()
    row_sums = P.sum(axis=1)
    aaae(row_sums, jnp.ones(7), decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize(
    "grid_cls",
    [
        NormalIIDProcess,
        LogNormalIIDProcess,
        TauchenAR1Process,
    ],
    ids=lambda c: c.__name__,
)
@pytest.mark.parametrize("n_points", [2, 4, 10])
@pytest.mark.parametrize("compiled", [False, True])
def test_even_n_points_accepted_for_gauss_hermite(
    *,
    grid_cls: type[NormalIIDProcess | LogNormalIIDProcess | TauchenAR1Process],
    n_points: int,
    compiled: bool,
) -> None:
    """Even Gauss-Hermite grids preserve normal nodes and normalized probabilities."""
    mu, sigma = 0.7, 0.4
    mean, std = mu, sigma
    if grid_cls is TauchenAR1Process:
        rho = 0.6
        grid = TauchenAR1Process(
            n_points=n_points, gauss_hermite=True, mu=mu, sigma=sigma, rho=rho
        )
        mean, std = mu / (1 - rho), sigma / np.sqrt(1 - rho**2)
    else:
        grid = grid_cls(n_points=n_points, gauss_hermite=True, mu=mu, sigma=sigma)
    raw_nodes, raw_weights = np.polynomial.hermite_e.hermegauss(n_points)
    expected = mean + std * raw_nodes
    get_nodes = jit(grid.compute_gridpoints) if compiled else grid.compute_gridpoints
    get_probabilities = (
        jit(grid.compute_transition_probs)
        if compiled
        else grid.compute_transition_probs
    )
    got = get_nodes(**grid.params)
    if grid_cls is LogNormalIIDProcess:
        got = jnp.log(got)
    aaae(got, expected, decimal=DECIMAL_PRECISION)
    assert np.all(np.abs(np.asarray(got) - mean) > std * 0.1)
    probabilities = get_probabilities(**grid.params)
    aaae(probabilities.sum(axis=1), np.ones(n_points), decimal=DECIMAL_PRECISION)
    assert bool((probabilities >= 0).all())
    if grid_cls is not TauchenAR1Process:
        expected_weights = raw_weights / np.sqrt(2 * np.pi)
        aaae(
            probabilities,
            np.tile(expected_weights, (n_points, 1)),
            decimal=DECIMAL_PRECISION,
        )
        aaae(probabilities[0] @ got**2, mu**2 + sigma**2, decimal=DECIMAL_PRECISION)
    else:
        boundaries = np.concatenate(
            ([-np.inf], (expected[:-1] + expected[1:]) / 2, [np.inf])
        )
        conditional_mean = mu + rho * expected
        expected_probabilities = np.diff(
            ndtr((boundaries[None, :] - conditional_mean[:, None]) / sigma), axis=1
        )
        aaae(probabilities, expected_probabilities, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize(
    "grid_cls", [NormalIIDProcess, LogNormalIIDProcess, TauchenAR1Process]
)
@pytest.mark.parametrize("n_points", [0, -1, -2])
def test_gauss_hermite_rejects_nonpositive_node_counts(
    *,
    grid_cls: type[NormalIIDProcess | LogNormalIIDProcess | TauchenAR1Process],
    n_points: int,
) -> None:
    """A Gauss-Hermite support requires a positive node count at construction."""
    with pytest.raises(GridInitializationError, match="n_points must be positive"):
        grid_cls(n_points=n_points, gauss_hermite=True)


@pytest.mark.parametrize(
    "grid_cls_and_kwargs",
    [
        (NormalIIDProcess, {"gauss_hermite": False, "n_std": 3.0}),
        (LogNormalIIDProcess, {"gauss_hermite": False, "n_std": 3.0}),
        (TauchenAR1Process, {"gauss_hermite": False, "n_std": 3.0}),
        (UniformIIDProcess, {}),
        (NormalMixtureIIDProcess, {}),
        (RouwenhorstAR1Process, {}),
        (TauchenNormalMixtureAR1Process, {}),
    ],
)
def test_even_n_points_accepted_for_non_gauss_hermite(
    grid_cls_and_kwargs: tuple[Callable[..., _Process], Mapping[str, float]],
) -> None:
    """Non-GH grids accept even n_points (linspace grids work fine without a node at
    the mean)."""
    grid_cls, extra_kw = grid_cls_and_kwargs
    grid_cls(n_points=4, **extra_kw)  # should not raise


@pytest.mark.parametrize(
    "grid_cls",
    [
        NormalIIDProcess,
        LogNormalIIDProcess,
        TauchenAR1Process,
    ],
)
def test_gauss_hermite_and_n_std_mutual_exclusion(
    grid_cls: type[NormalIIDProcess | LogNormalIIDProcess | TauchenAR1Process],
) -> None:
    """gauss_hermite=True and n_std are mutually exclusive."""
    with pytest.raises(GridInitializationError, match="mutually exclusive"):
        grid_cls(n_points=3, gauss_hermite=True, n_std=2.0)


def test_gauss_hermite_required() -> None:
    """Normal(n_points=5) without gauss_hermite raises TypeError."""
    with pytest.raises(TypeError):
        NormalIIDProcess(n_points=5)  # ty: ignore[missing-argument]


def test_normal_gauss_hermite_weights_sum_to_one() -> None:
    """GH weights for iid Normal sum to 1."""
    grid = NormalIIDProcess(n_points=7, gauss_hermite=True, mu=0.0, sigma=1.0)
    P = grid.get_transition_probs()
    aaae(P[0].sum(), 1.0, decimal=DECIMAL_PRECISION)


def test_normal_linspace_transition_probs_rows_sum_to_one() -> None:
    """Non-GH Normal iid transition probability rows sum to 1."""
    grid = NormalIIDProcess(
        n_points=7, gauss_hermite=False, mu=0.0, sigma=1.0, n_std=3.0
    )
    P = grid.get_transition_probs()
    row_sums = P.sum(axis=1)
    aaae(row_sums, jnp.ones(7), decimal=DECIMAL_PRECISION)


def test_lognormal_linspace_transition_probs_rows_sum_to_one() -> None:
    """Non-GH LogNormal iid transition probability rows sum to 1."""
    grid = LogNormalIIDProcess(
        n_points=7, gauss_hermite=False, mu=0.0, sigma=1.0, n_std=3.0
    )
    P = grid.get_transition_probs()
    row_sums = P.sum(axis=1)
    aaae(row_sums, jnp.ones(7), decimal=DECIMAL_PRECISION)


def test_normal_gauss_hermite_n_std_not_in_params() -> None:
    """n_std is excluded from params_to_pass_at_runtime when gauss_hermite=True."""
    grid = NormalIIDProcess(n_points=5, gauss_hermite=True)
    assert "n_std" not in grid.params_to_pass_at_runtime


@pytest.mark.parametrize(
    "grid",
    [
        NormalIIDProcess(n_points=5, gauss_hermite=True, mu=0.0, sigma=1.0),
        LogNormalIIDProcess(n_points=5, gauss_hermite=True, mu=0.0, sigma=1.0),
        UniformIIDProcess(n_points=5, start=0.0, stop=1.0),
        TauchenAR1Process(n_points=5, gauss_hermite=True, rho=0.9, sigma=0.5, mu=0.0),
    ],
    ids=["normal", "lognormal", "uniform", "tauchen"],
)
def test_process_grid_params_excludes_distributed(grid: _Process) -> None:
    """`distributed` is a placement flag, not a distribution parameter.

    `ContinuousGrid` exposes `distributed` as a field, but it must not leak
    into `params` (the mapping of distribution-specific parameter names to
    their values used by `compute_gridpoints`).
    """
    assert "distributed" not in grid.params
    assert "distributed" not in grid.params_to_pass_at_runtime


def test_tauchen_gauss_hermite_transition_probs_rows_sum_to_one() -> None:
    """Each row of the GH Tauchen transition matrix sums to 1."""
    grid = TauchenAR1Process(n_points=7, gauss_hermite=True, rho=0.9, sigma=0.5, mu=1.0)
    P = grid.get_transition_probs()
    row_sums = P.sum(axis=1)
    aaae(row_sums, jnp.ones(7), decimal=DECIMAL_PRECISION)


def test_tauchen_linspace_transition_probs_rows_sum_to_one() -> None:
    """Each row of the non-GH Tauchen transition matrix sums to 1."""
    grid = TauchenAR1Process(
        n_points=7, gauss_hermite=False, rho=0.9, sigma=0.5, mu=1.0, n_std=3.0
    )
    P = grid.get_transition_probs()
    row_sums = P.sum(axis=1)
    aaae(row_sums, jnp.ones(7), decimal=DECIMAL_PRECISION)


def test_tauchen_gauss_hermite_centers_on_unconditional_mean() -> None:
    """GH Tauchen gridpoints center on mu / (1 - rho)."""
    mu, rho = 2.0, 0.8
    grid = TauchenAR1Process(n_points=11, gauss_hermite=True, rho=rho, sigma=0.5, mu=mu)
    points = grid.get_gridpoints()
    midpoint = (points[0] + points[-1]) / 2
    expected = mu / (1 - rho)
    aaae(midpoint, expected, decimal=_CENTERING_DECIMAL)


def test_lognormal_correct_shape_without_params() -> None:
    """LogNormal without params returns correct-shape NaN arrays."""
    grid = LogNormalIIDProcess(n_points=3, gauss_hermite=True)
    assert not grid.is_fully_specified
    assert grid.get_gridpoints().shape == (3,)
    assert grid.get_transition_probs().shape == (3, 3)


def test_lognormal_fully_specified_gauss_hermite() -> None:
    """LogNormal with gauss_hermite=True is fully specified with mu/sigma."""
    grid = LogNormalIIDProcess(n_points=5, gauss_hermite=True, mu=0.0, sigma=1.0)
    assert grid.is_fully_specified
    assert grid.get_gridpoints().shape == (5,)


def test_lognormal_fully_specified_n_std() -> None:
    """LogNormal with gauss_hermite=False is fully specified with mu/sigma/n_std."""
    grid = LogNormalIIDProcess(
        n_points=5, gauss_hermite=False, mu=0.0, sigma=1.0, n_std=3.0
    )
    assert grid.is_fully_specified
    assert grid.get_gridpoints().shape == (5,)


def test_lognormal_gridpoints_are_positive() -> None:
    """All LogNormal gridpoints are strictly positive."""
    grid = LogNormalIIDProcess(n_points=7, gauss_hermite=True, mu=0.0, sigma=1.0)
    assert jnp.all(grid.get_gridpoints() > 0)


def test_lognormal_gauss_hermite_weights_sum_to_one() -> None:
    """GH weights for iid LogNormal sum to 1."""
    grid = LogNormalIIDProcess(n_points=7, gauss_hermite=True, mu=0.0, sigma=1.0)
    P = grid.get_transition_probs()
    aaae(P[0].sum(), 1.0, decimal=DECIMAL_PRECISION)


class _MixtureOptions(TypedDict):
    n_std: float
    p1: float
    mu1: float
    sigma1: float
    mu2: float
    sigma2: float


class _TauchenMixtureOptions(_MixtureOptions):
    rho: float
    mu: float


_NORMAL_MIXTURE_KWARGS: _MixtureOptions = {
    "n_std": 3.0,
    "p1": 0.9,
    "mu1": 0.0,
    "sigma1": 0.1,
    "mu2": -0.5,
    "sigma2": 0.3,
}


def test_normal_mixture_transition_probs_rows_sum_to_one() -> None:
    """NormalMixture transition probability rows sum to 1."""
    grid = NormalMixtureIIDProcess(n_points=7, **_NORMAL_MIXTURE_KWARGS)
    P = grid.get_transition_probs()
    row_sums = P.sum(axis=1)
    aaae(row_sums, jnp.ones(7), decimal=DECIMAL_PRECISION)


def test_iid_normal_mixture_stationary_moments() -> None:
    """IID NormalMixture stationary mean and std match mixture moments."""
    kwargs = _NORMAL_MIXTURE_KWARGS
    grid = NormalMixtureIIDProcess(n_points=21, **kwargs)
    got_mean, got_std = _stationary_moments(
        gridpoints=grid.get_gridpoints(), P=grid.get_transition_probs()
    )
    p1 = kwargs["p1"]
    mu1, mu2 = kwargs["mu1"], kwargs["mu2"]
    sigma1, sigma2 = kwargs["sigma1"], kwargs["sigma2"]
    expected_mean = p1 * mu1 + (1 - p1) * mu2
    expected_var = (
        p1 * (sigma1**2 + mu1**2) + (1 - p1) * (sigma2**2 + mu2**2) - expected_mean**2
    )
    aaae(got_mean, expected_mean, decimal=1)
    aaae(got_std, float(jnp.sqrt(expected_var)), decimal=1)


_TAUCHEN_NORMAL_MIXTURE_KWARGS: _TauchenMixtureOptions = {
    "rho": 0.8,
    "mu": 1.0,
    "n_std": 3.0,
    "p1": 0.9,
    "mu1": 0.0,
    "sigma1": 0.1,
    "mu2": -0.5,
    "sigma2": 0.3,
}


def test_tauchen_normal_mixture_transition_probs_rows_sum_to_one() -> None:
    """TauchenNormalMixture transition probability rows sum to 1."""
    grid = TauchenNormalMixtureAR1Process(n_points=7, **_TAUCHEN_NORMAL_MIXTURE_KWARGS)
    P = grid.get_transition_probs()
    row_sums = P.sum(axis=1)
    aaae(row_sums, jnp.ones(7), decimal=DECIMAL_PRECISION)


def test_tauchen_normal_mixture_centers_on_unconditional_mean() -> None:
    """TauchenNormalMixture gridpoints center on (mu + mean_eps) / (1 - rho)."""
    kwargs = _TAUCHEN_NORMAL_MIXTURE_KWARGS
    grid = TauchenNormalMixtureAR1Process(n_points=11, **kwargs)
    points = grid.get_gridpoints()
    midpoint = (points[0] + points[-1]) / 2
    mean_eps = kwargs["p1"] * kwargs["mu1"] + (1 - kwargs["p1"]) * kwargs["mu2"]
    expected = (kwargs["mu"] + mean_eps) / (1 - kwargs["rho"])
    aaae(midpoint, expected, decimal=_CENTERING_DECIMAL)


def test_tauchen_normal_mixture_stationary_moments_and_autocorrelation() -> None:
    """TauchenNormalMixture stationary mean, std, and autocorrelation match theory."""
    kwargs = _TAUCHEN_NORMAL_MIXTURE_KWARGS
    grid = TauchenNormalMixtureAR1Process(n_points=21, **kwargs)
    points = grid.get_gridpoints()
    P = grid.get_transition_probs()

    p1, mu1, sigma1 = kwargs["p1"], kwargs["mu1"], kwargs["sigma1"]
    mu2, sigma2 = kwargs["mu2"], kwargs["sigma2"]
    rho = kwargs["rho"]

    mean_eps = p1 * mu1 + (1 - p1) * mu2
    expected_mean = (kwargs["mu"] + mean_eps) / (1 - rho)
    sigma_eps_sq = (
        p1 * (sigma1**2 + mu1**2) + (1 - p1) * (sigma2**2 + mu2**2) - mean_eps**2
    )
    expected_std = float(jnp.sqrt(sigma_eps_sq / (1 - rho**2)))

    got_mean, got_std = _stationary_moments(gridpoints=points, P=P)
    aaae(got_mean, expected_mean, decimal=1)
    aaae(got_std, expected_std, decimal=1)

    got_rho = _lag1_autocorrelation(gridpoints=points, P=P)
    aaae(got_rho, rho, decimal=1)


class _TauchenCase(TypedDict):
    rho: float
    sigma: float
    mu: float
    n_std: int
    n: int


class _RouwenhorstCase(TypedDict):
    rho: float
    sigma: float
    mu: float
    n: int


TAUCHEN_CASES: list[_TauchenCase] = [
    {"rho": 0.9, "sigma": 0.5, "mu": 0.0, "n_std": 3, "n": 7},
    {"rho": 0.7, "sigma": 1.0, "mu": 2.0, "n_std": 2, "n": 5},
    {"rho": 0.99, "sigma": 0.1, "mu": 0.0, "n_std": 3, "n": 11},
]

ROUWENHORST_CASES: list[_RouwenhorstCase] = [
    {"rho": 0.9, "sigma": 0.5, "mu": 0.0, "n": 7},
    {"rho": 0.7, "sigma": 1.0, "mu": 2.0, "n": 5},
    {"rho": 0.99, "sigma": 0.1, "mu": 0.0, "n": 11},
]


@pytest.mark.parametrize(
    "case", TAUCHEN_CASES, ids=lambda c: f"rho={c['rho']}_n={c['n']}"
)
def test_tauchen_matches_quantecon(case: _TauchenCase) -> None:
    """Tauchen (non-GH) gridpoints and transition probs match QuantEcon."""
    qe = qe_tauchen(**case)
    grid = TauchenAR1Process(
        n_points=case["n"],
        gauss_hermite=False,
        rho=case["rho"],
        sigma=case["sigma"],
        mu=case["mu"],
        n_std=case["n_std"],
    )
    aaae(grid.get_gridpoints(), qe.state_values, decimal=DECIMAL_PRECISION)
    aaae(grid.get_transition_probs(), qe.P, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize(
    "case", ROUWENHORST_CASES, ids=lambda c: f"rho={c['rho']}_n={c['n']}"
)
@pytest.mark.filterwarnings("ignore:The API of rouwenhorst has changed:UserWarning")
def test_rouwenhorst_matches_quantecon(case: _RouwenhorstCase) -> None:
    """Rouwenhorst gridpoints and transition probs match QuantEcon."""
    qe = qe_rouwenhorst(**case)
    grid = RouwenhorstAR1Process(
        n_points=case["n"],
        rho=case["rho"],
        sigma=case["sigma"],
        mu=case["mu"],
    )
    aaae(grid.get_gridpoints(), qe.state_values, decimal=DECIMAL_PRECISION)
    aaae(grid.get_transition_probs(), qe.P, decimal=DECIMAL_PRECISION)


def _rouwenhorst_recursion(
    *, n_points: int, rho: complex
) -> NDArray[np.floating | np.complexfloating]:
    """Rouwenhorst's matrix from the one with a point less, in 64-bit NumPy."""
    p = (1 + rho) / 2
    matrix = np.ones((1, 1), dtype=np.result_type(rho, np.float64))
    for size in range(2, n_points + 1):
        larger = np.zeros((size, size), dtype=matrix.dtype)
        larger[:-1, :-1] += p * matrix
        larger[:-1, 1:] += (1 - p) * matrix
        larger[1:, :-1] += (1 - p) * matrix
        larger[1:, 1:] += p * matrix
        larger[1:-1] /= 2
        matrix = larger
    return matrix


# From 35 points in 32 bit and 68 in 64 bit, a binomial coefficient of the matrix is
# above the largest integer. The persistences are exact in both precisions.
@pytest.mark.parametrize("n_points", [1, 2, 5, 34, 35, 67, 68, 101])
@pytest.mark.parametrize("rho", [0.96875, 0.0, -0.5])
def test_rouwenhorst_matrix_matches_the_recursion_at_every_size(
    *, n_points: int, rho: float
) -> None:
    """Each probability has a small relative error, and each row sums to one."""
    got = RouwenhorstAR1Process(
        n_points=n_points, rho=rho, sigma=0.1, mu=0.0
    ).get_transition_probs()
    info = jnp.finfo(got.dtype)
    np.testing.assert_allclose(
        got,
        _rouwenhorst_recursion(n_points=n_points, rho=rho),
        rtol=4 * n_points * float(info.eps),
        # Probabilities below the smallest normal number may be flushed to zero.
        atol=n_points * float(info.tiny),
    )
    np.testing.assert_allclose(
        np.asarray(got, dtype=np.float64).sum(axis=1),
        1.0,
        rtol=4 * n_points * float(info.eps),
    )


@pytest.mark.parametrize("n_points", [5, 34, 35, 68, 101])
def test_rouwenhorst_matrix_takes_rho_at_run_time_with_its_derivative(
    n_points: int,
) -> None:
    """Under `jit`, the matrix and its reverse-mode derivative match the recursion."""
    process = RouwenhorstAR1Process(n_points=n_points, sigma=0.1, mu=0.0)
    row, column = np.indices((n_points, n_points))
    weights = np.cos(row + 2 * column)

    def weighted_sum(rho: FloatND) -> FloatND:
        return jnp.sum(weights * process.compute_transition_probs(rho=rho))

    rho, step = 0.875, 1e-20
    value, derivative = jit(jax.value_and_grad(weighted_sum))(jnp.asarray(rho))
    # The complex step gives the derivative of the recursion without cancellation.
    reference = _rouwenhorst_recursion(n_points=n_points, rho=complex(rho, step))
    atol = n_points**2 * float(jnp.finfo(value.dtype).eps)
    np.testing.assert_allclose(
        value, np.sum(weights * reference.real), rtol=0, atol=atol
    )
    np.testing.assert_allclose(
        derivative, np.sum(weights * reference.imag) / step, rtol=0, atol=atol
    )


def _stationary_moments(*, gridpoints: Float1D, P: FloatND) -> tuple[float, float]:
    """Compute mean and variance from the stationary distribution of a Markov chain."""
    # Stationary distribution: solve pi @ P = pi via eigendecomposition
    eigvals, eigvecs = jnp.linalg.eig(P.T)
    idx = jnp.argmin(jnp.abs(eigvals - 1.0))
    pi = jnp.real(eigvecs[:, idx])
    pi = pi / pi.sum()
    mean = jnp.dot(pi, gridpoints)
    var = jnp.dot(pi, (gridpoints - mean) ** 2)
    return float(mean), float(jnp.sqrt(var))


def _lag1_autocorrelation(*, gridpoints: Float1D, P: FloatND) -> float:
    """Compute lag-1 autocorrelation from gridpoints and transition matrix."""
    eigvals, eigvecs = jnp.linalg.eig(P.T)
    idx = jnp.argmin(jnp.abs(eigvals - 1.0))
    pi = jnp.real(eigvecs[:, idx])
    pi = pi / pi.sum()
    mean = jnp.dot(pi, gridpoints)
    var = jnp.dot(pi, (gridpoints - mean) ** 2)
    # E[X_t * X_{t+1}] = sum_i sum_j pi_i * P_ij * x_i * x_j
    cross = float(jnp.sum(pi[:, None] * P * gridpoints[:, None] * gridpoints[None, :]))
    return (cross - float(mean) ** 2) / float(var)


@pytest.mark.parametrize("gauss_hermite", [True, False])
def test_iid_normal_stationary_moments(*, gauss_hermite: bool) -> None:
    """IID Normal stationary mean and std match mu and sigma."""
    mu, sigma = 1.5, 0.8
    grid = NormalIIDProcess(
        n_points=21,
        mu=mu,
        sigma=sigma,
        gauss_hermite=gauss_hermite,
        n_std=None if gauss_hermite else 4.0,
    )
    got_mean, got_std = _stationary_moments(
        gridpoints=grid.get_gridpoints(), P=grid.get_transition_probs()
    )
    aaae(got_mean, mu, decimal=1)
    aaae(got_std, sigma, decimal=1)


@pytest.mark.parametrize("gauss_hermite", [True, False])
def test_iid_lognormal_stationary_moments(*, gauss_hermite: bool) -> None:
    """IID LogNormal stationary log-mean and log-std match mu and sigma."""
    mu, sigma = 0.5, 0.3
    grid = LogNormalIIDProcess(
        n_points=21,
        mu=mu,
        sigma=sigma,
        gauss_hermite=gauss_hermite,
        n_std=None if gauss_hermite else 4.0,
    )
    points = grid.get_gridpoints()
    P = grid.get_transition_probs()
    got_mean, got_std = _stationary_moments(gridpoints=jnp.log(points), P=P)
    aaae(got_mean, mu, decimal=1)
    aaae(got_std, sigma, decimal=1)


@pytest.mark.parametrize(
    ("grid_cls", "extra_kw"),
    [
        (TauchenAR1Process, {"gauss_hermite": True}),
        (TauchenAR1Process, {"gauss_hermite": False, "n_std": 3.0}),
        (RouwenhorstAR1Process, {}),
    ],
    ids=["tauchen-gh", "tauchen-linspace", "rouwenhorst"],
)
def test_ar1_stationary_moments_and_autocorrelation(
    *,
    grid_cls: Callable[..., TauchenAR1Process | RouwenhorstAR1Process],
    extra_kw: Mapping[str, float],
) -> None:
    """AR(1) stationary mean, std, and lag-1 autocorrelation match theory."""
    rho, sigma, mu = 0.8, 0.4, 1.0
    grid = grid_cls(n_points=21, rho=rho, sigma=sigma, mu=mu, **extra_kw)
    points = grid.get_gridpoints()
    P = grid.get_transition_probs()

    expected_mean = mu / (1 - rho)
    expected_std = sigma / jnp.sqrt(1 - rho**2)

    got_mean, got_std = _stationary_moments(gridpoints=points, P=P)
    aaae(got_mean, expected_mean, decimal=1)
    aaae(got_std, expected_std, decimal=1)

    got_rho = _lag1_autocorrelation(gridpoints=points, P=P)
    aaae(got_rho, rho, decimal=1)


@pytest.mark.parametrize("hash_seed", [0, 1, 2])
def test_process_lottery_axes_follow_declaration_order_across_hash_seeds(
    hash_seed: int,
) -> None:
    """Continuation lottery axes retain process declaration order in fresh processes."""
    root = Path(__file__).resolve().parents[1]
    script = textwrap.dedent("""
        import json
        import os
        from typing import Any
        import jax.numpy as jnp
        import numpy as np
        from lcm import (AgeGrid, Model, Regime, UniformIIDProcess,
                         categorical)
        from lcm.typing import ContinuousState, FloatND, ScalarInt
        from _lcm.regime_building import Q_and_F

        @categorical(ordered=False)
        class RegimeId:
            alive: ScalarInt
            dead: ScalarInt

        def utility(*, gamma: ContinuousState, alpha: ContinuousState,
                    beta: ContinuousState) -> FloatND:
            return gamma + 2 * alpha + 3 * beta

        def dead_utility() -> FloatND:
            return jnp.asarray(0.0)

        observed = []
        original = Q_and_F._build_target_continuation
        def observe(**kwargs: Any) -> Any:
            result = original(**kwargs)
            if kwargs['target_regime_name'] == 'alive':
                observed.append(list(result.lottery_axis_names))
            return result
        Q_and_F._build_target_continuation = observe
        try:
            model = Model(
                edges={'alive': {'alive': 0, 'dead': 1}},
                regimes={
                    'alive': Regime(
                        states={
                            'gamma': UniformIIDProcess(n_points=4, start=0, stop=3),
                            'alpha': UniformIIDProcess(n_points=2, start=0, stop=1),
                            'beta': UniformIIDProcess(n_points=3, start=0, stop=2),
                        },
                        functions={'utility': utility},
                    ),
                    'dead': Regime(functions={'utility': dead_utility}),
                },
                ages=AgeGrid(start=0, inclusive_stop=2, step='Y'),
                regime_id_class=RegimeId,
                initial_nodes={0: 'alive'},
            )
            solution = model.solve(params={'discount_factor': 1.0}, log_level='off')
            values = solution.values
            grids = model.user_regimes['alive'].states
            gamma = np.asarray(grids['gamma'].get_gridpoints())[:, None, None]
            alpha = np.asarray(grids['alpha'].get_gridpoints())[None, :, None]
            beta = np.asarray(grids['beta'].get_gridpoints())[None, None, :]
            terminal = gamma + 2 * alpha + 3 * beta
            decimal_precision = int(os.environ['TEST_DECIMAL_PRECISION'])
            np.testing.assert_allclose(values[1]['alive'][..., 0], terminal,
                atol=10**(-decimal_precision), rtol=10**(-decimal_precision))
            np.testing.assert_allclose(values[0]['alive'][..., 0], terminal + 5.5,
                atol=10**(-decimal_precision), rtol=10**(-decimal_precision))
        finally:
            Q_and_F._build_target_continuation = original
        print('LOTTERY_AXES=' + json.dumps(observed))
    """)
    pixi = shutil.which("pixi")
    assert pixi is not None
    completed = subprocess.run(  # noqa: S603 - fixed, repository-owned test script
        [pixi, "run", "--as-is", "-e", "tests-cpu", "python", "-c", script],
        cwd=root,
        env={
            **os.environ,
            "PYTHONHASHSEED": str(hash_seed),
            "JAX_PLATFORMS": "cpu",
            "JAX_ENABLE_X64": str(X64_ENABLED).lower(),
            "TEST_DECIMAL_PRECISION": str(DECIMAL_PRECISION),
            "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root))),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    lines = [
        line
        for line in completed.stdout.splitlines()
        if line.startswith("LOTTERY_AXES=")
    ]
    assert len(lines) == 1, completed.stdout
    observed = json.loads(lines[0].removeprefix("LOTTERY_AXES="))
    assert observed, "The public model must construct an alive continuation"
    assert all(
        order == ["next_gamma", "next_alpha", "next_beta"] for order in observed
    ), (hash_seed, observed)


@pytest.mark.parametrize("rho", [-1.2, -1.0, 0.0, 0.8, 1.0, 1.2])
@pytest.mark.parametrize("mu", [-0.3, 0.0, 0.4])
def test_tauchen_on_nodes_matches_integrated_normal(*, rho: float, mu: float) -> None:
    """Physical node bins integrate the conditional normal, including unit roots."""
    nodes = (-1.4, -0.3, 0.2, 1.1)
    sigma = 0.6
    process = TauchenAR1Process.on_nodes(
        nodes=np.array(nodes), rho=rho, sigma=sigma, mu=mu
    )
    boundaries = [
        -np.inf,
        *[(a + b) / 2 for a, b in pairwise(nodes)],
        np.inf,
    ]
    expected = np.asarray(
        [
            [
                quad(
                    partial(norm.pdf, loc=mu + rho * source, scale=sigma),
                    lower,
                    upper,
                    epsabs=1e-13,
                    epsrel=1e-13,
                )[0]
                for lower, upper in pairwise(boundaries)
            ]
            for source in nodes
        ]
    )
    got = process.get_transition_probs()
    aaae(got, expected, decimal=DECIMAL_PRECISION)
    aaae(got.sum(axis=1), np.ones(len(nodes)), decimal=DECIMAL_PRECISION)
    np.testing.assert_array_equal(process.to_jax(), jnp.asarray(nodes))


@pytest.mark.parametrize("gauss_hermite", [False, True])
def test_tauchen_on_default_nodes_matches_stationary_process(
    *,
    gauss_hermite: bool,
) -> None:
    """Supplied stationary nodes preserve Tauchen probabilities with a drift."""
    ordinary = TauchenAR1Process(
        n_points=5,
        gauss_hermite=gauss_hermite,
        n_std=None if gauss_hermite else 3.0,
        rho=0.6,
        sigma=0.4,
        mu=0.3,
    )
    process = TauchenAR1Process.on_nodes(
        nodes=np.array(tuple(float(x) for x in ordinary.to_jax())),
        rho=0.6,
        sigma=0.4,
        mu=0.3,
    )
    aaae(
        process.get_transition_probs(),
        ordinary.get_transition_probs(),
        decimal=DECIMAL_PRECISION,
    )


@pytest.mark.parametrize(
    "nodes",
    [(), (0.0,), (0.0, 0.0), (1.0, -1.0), (0.0, float("nan")), (0.0, float("inf"))],
)
def test_tauchen_on_nodes_rejects_invalid_grid(nodes: tuple[float, ...]) -> None:
    """Supplied nodes require a finite strictly increasing interpolation axis."""
    with pytest.raises(GridInitializationError, match="nodes"):
        TauchenAR1Process.on_nodes(nodes=np.array(nodes), rho=1.0, sigma=0.3)


def test_tauchen_on_nodes_accepts_a_jax_array() -> None:
    """A JAX array of nodes gives the same physical axis as a NumPy array."""
    process = TauchenAR1Process.on_nodes(
        nodes=jnp.array([-1.0, 0.0, 2.0]), rho=1.0, sigma=0.3
    )
    np.testing.assert_array_equal(process.to_jax(), jnp.asarray([-1.0, 0.0, 2.0]))


def test_tauchen_on_nodes_runtime_parameters_keep_fixed_coordinates() -> None:
    """Runtime law parameters leave the supplied physical grid observable."""
    process = TauchenAR1Process.on_nodes(nodes=np.array([-1.0, 0.0, 2.0]))
    assert process.params_to_pass_at_runtime == ("rho", "sigma")
    np.testing.assert_array_equal(process.to_jax(), jnp.asarray([-1.0, 0.0, 2.0]))
    aaae(
        process.get_coordinate(jnp.asarray([-0.5, 1.0])),
        jnp.asarray([0.5, 1.5]),
        decimal=DECIMAL_PRECISION,
    )
    compiled = jit(process.compute_transition_probs)
    params = {
        "rho": jnp.asarray(1.0),
        "sigma": jnp.asarray(0.3),
        "mu": jnp.asarray(0.0),
    }
    aaae(
        compiled(**params),
        process.compute_transition_probs(**params),
        decimal=DECIMAL_PRECISION,
    )


@pytest.mark.parametrize("runtime", [False, True])
@pytest.mark.parametrize("log_level", ["off", "warning"])
@pytest.mark.parametrize("budget", [None, 2**28])
def test_tauchen_on_nodes_unit_root_native_solve_and_simulate(
    *, runtime: bool, log_level: LogLevel, budget: int | None
) -> None:
    """Native checked Bellman integration uses physical nodes and a unit-root law."""

    def income_squared(income: ContinuousState) -> FloatND:
        return income**2

    nodes = (-2.0, -0.5, 0.0, 0.8, 2.0)
    process = TauchenAR1Process.on_nodes(
        nodes=np.array(nodes),
        rho=None if runtime else 1.0,
        sigma=None if runtime else 0.1,
    )
    model = Model(
        regimes={
            "alive": Regime(
                states={"income": process}, functions={"utility": income_squared}
            ),
            "dead": Regime(
                states={"income": process}, functions={"utility": income_squared}
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: "alive"},
        edges={"alive": {"dead": 0}},
        execution_config=ExecutionConfig(device_memory_bytes=budget),
    )
    params = {
        "alive": {
            "discount_factor": 1.0,
            **({"income": {"rho": 1.0, "sigma": 0.1}} if runtime else {}),
        },
        "dead": {"income": {"rho": 1.0, "sigma": 0.1}} if runtime else {},
    }
    solution = model.solve(params=params, log_level=log_level, runtime_checks=True)
    expected = jnp.asarray(nodes) ** 2
    weights = process.compute_transition_probs(
        rho=jnp.asarray(1.0), sigma=jnp.asarray(0.1), mu=jnp.asarray(0.0)
    )
    aaae(solution.values[1]["dead"][..., 0], expected, decimal=DECIMAL_PRECISION)
    aaae(
        solution.values[0]["alive"][..., 0],
        expected + weights @ expected,
        decimal=DECIMAL_PRECISION,
    )
    result = model.simulate(
        params=params,
        solution=solution,
        log_level=log_level,
        runtime_checks=True,
        initial_conditions={
            "income": jnp.zeros(400),
            "age": jnp.zeros(400),
            "regime_id": jnp.full(400, RegimeId.alive),
        },
        seed=42,
    ).to_dataframe()
    draws = result.loc[result["age"] == 1.0, "income"].to_numpy()
    assert len(draws) == 400
    assert np.isfinite(draws).all()
    assert abs(draws.mean()) < 0.025
    assert 0.075 < draws.std() < 0.125


@pytest.mark.parametrize("rho", [1, 1.0])
def test_tauchen_on_nodes_integer_parameters_match_float_parameters(rho: float) -> None:
    """Canonical integer scalars preserve the physical conditional law."""
    nodes = (-1.0, 0.0, 2.0)
    actual = TauchenAR1Process.on_nodes(nodes=np.array(nodes), rho=rho, sigma=1, mu=0)
    expected = TauchenAR1Process.on_nodes(
        nodes=np.array(nodes), rho=1.0, sigma=1.0, mu=0.0
    )
    aaae(
        actual.get_transition_probs(),
        expected.get_transition_probs(),
        decimal=DECIMAL_PRECISION,
    )


@pytest.mark.parametrize("rho", [float("inf"), float("nan")])
def test_tauchen_on_nodes_rejects_nonfinite_persistence(rho: float) -> None:
    """Given nodes remove the stationary-grid restriction, not a finite-law boundary."""
    with pytest.raises(GridInitializationError, match="rho must be finite"):
        TauchenAR1Process.on_nodes(nodes=np.array([-1.0, 1.0]), rho=rho, sigma=0.1)


def test_tauchen_on_nodes_validates_active_precision() -> None:
    """Nodes that collapse at the working precision cannot be interpolated."""
    epsilon = float(np.finfo(np.float64 if X64_ENABLED else np.float32).eps)
    with pytest.raises(GridInitializationError, match="active precision"):
        TauchenAR1Process.on_nodes(
            nodes=np.array([1.0, 1.0 + epsilon / 4]), rho=1.0, sigma=0.1
        )


def test_tauchen_on_nodes_scale_derivative_matches_normal_bins() -> None:
    """Runtime innovation-scale derivatives follow the analytic normal-bin law."""
    nodes = (-1.4, -0.3, 0.2, 1.1)
    process = TauchenAR1Process.on_nodes(nodes=np.array(nodes))
    rho, mu, sigma = 1.0, 0.3, 0.4

    def matrix(scale: ScalarFloat) -> FloatND:
        return process.compute_transition_probs(
            rho=jnp.asarray(rho), mu=jnp.asarray(mu), sigma=scale
        )

    points = np.asarray(nodes)
    edges = (points[:-1] + points[1:]) / 2
    z = (edges[None, :] - mu - rho * points[:, None]) / sigma
    edge_derivatives = -z * norm.pdf(z) / sigma
    expected = np.concatenate(
        [
            edge_derivatives[:, :1],
            np.diff(edge_derivatives, axis=1),
            -edge_derivatives[:, -1:],
        ],
        axis=1,
    )
    aaae(jit(jacrev(matrix))(jnp.asarray(sigma)), expected, decimal=DECIMAL_PRECISION)


def test_tauchen_on_nodes_batched_runtime_scale_matches_normal_bins() -> None:
    """Batched runtime scales preserve independently integrated physical-bin rows."""
    nodes = (-1.4, -0.3, 0.2, 1.1)
    process = TauchenAR1Process.on_nodes(nodes=np.array(nodes))

    def matrix(scale: ScalarFloat) -> FloatND:
        return process.compute_transition_probs(
            rho=jnp.asarray(1.0), mu=jnp.asarray(0.3), sigma=scale
        )

    scales = (0.2, 0.4, 0.7)
    points = np.asarray(nodes)
    edges = (points[:-1] + points[1:]) / 2
    expected = []
    for sigma in scales:
        cumulative = norm.cdf((edges[None, :] - 0.3 - points[:, None]) / sigma)
        expected.append(
            np.concatenate(
                [
                    cumulative[:, :1],
                    np.diff(cumulative, axis=1),
                    1 - cumulative[:, -1:],
                ],
                axis=1,
            )
        )
    aaae(
        jit(vmap(matrix))(jnp.asarray(scales)),
        np.asarray(expected),
        decimal=DECIMAL_PRECISION,
    )


def _exact_normal_bin_matrix(
    *, nodes: tuple[float, ...], rho: float, mu: float, sigma: float
) -> np.ndarray:
    """Integrate the represented law over exactly centred midpoint bins.

    Rational arithmetic forms every standardized boundary
    $((a+b)/2 - \\mu - \\rho y) / \\sigma$ from the represented inputs before a
    single conversion to float, and a scalar `math.erfc` evaluates the CDF. Neither
    step shares arithmetic with the production row builders.
    """
    return np.asarray(
        [
            np.diff([0.0, *[_scalar_normal_cdf(float(z)) for z in row], 1.0])
            for row in _exact_standardized_edges(
                nodes=nodes, rho=rho, mu=mu, sigma=sigma
            )
        ]
    )


def _exact_standardized_edges(
    *, nodes: tuple[float, ...], rho: float, mu: float, sigma: float
) -> tuple[tuple[Fraction, ...], ...]:
    """Centre exact rational midpoints on each source's conditional mean."""
    exact_nodes = tuple(Fraction(value) for value in nodes)
    return tuple(
        tuple(
            ((left + right) / 2 - Fraction(mu) - Fraction(rho) * source)
            / Fraction(sigma)
            for left, right in pairwise(exact_nodes)
        )
        for source in exact_nodes
    )


def _scalar_normal_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _scalar_normal_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _adjacent_nodes(
    *, sign: float, offset_exponent: int
) -> tuple[tuple[float, float], float]:
    """Return two adjacent representable nodes and their exact positive spacing."""
    mantissa_bits = 52 if X64_ENABLED else 23
    offset = math.ldexp(1.0, offset_exponent)
    step = math.ldexp(1.0, offset_exponent - mantissa_bits)
    low, high = sorted((sign * offset, sign * (offset + step)))
    return (low, high), step


type _MatrixRoute = Literal["fixed", "runtime_eager", "runtime_jit"]


def _on_nodes_matrix(
    *,
    nodes: tuple[float, ...],
    rho: float,
    mu: float,
    sigma: float,
    route: _MatrixRoute,
) -> FloatND:
    """Evaluate the supplied-node matrix with a fixed or fully runtime law."""
    if route == "fixed":
        return TauchenAR1Process.on_nodes(
            nodes=np.array(nodes), rho=rho, mu=mu, sigma=sigma
        ).get_transition_probs()
    process = TauchenAR1Process.on_nodes(
        nodes=np.array(nodes), rho=None, mu=None, sigma=None
    )
    evaluate = (
        jit(process.compute_transition_probs)
        if route == "runtime_jit"
        else process.compute_transition_probs
    )
    return evaluate(rho=jnp.asarray(rho), mu=jnp.asarray(mu), sigma=jnp.asarray(sigma))


@pytest.mark.parametrize("route", ["fixed", "runtime_eager", "runtime_jit"])
def test_tauchen_on_adjacent_nodes_keeps_the_half_cell(route: _MatrixRoute) -> None:
    """Rows at adjacent nodes are (Phi(2), 1 - Phi(2)) and (Phi(-2), 1 - Phi(-2))."""
    nodes, step = _adjacent_nodes(sign=1.0, offset_exponent=0)
    expected = _exact_normal_bin_matrix(nodes=nodes, rho=1.0, mu=0.0, sigma=step / 4)
    actual = _on_nodes_matrix(nodes=nodes, rho=1.0, mu=0.0, sigma=step / 4, route=route)
    aaae(actual, expected, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize(
    ("sign", "offset_exponent"), [(1.0, 0), (-1.0, 0), (1.0, 16), (-1.0, -8)]
)
@pytest.mark.parametrize("sigma_in_steps", [0.25, 1.0])
@pytest.mark.parametrize("route", ["fixed", "runtime_eager", "runtime_jit"])
def test_tauchen_on_adjacent_offset_nodes_match_exact_bins(
    *, sign: float, offset_exponent: int, sigma_in_steps: float, route: _MatrixRoute
) -> None:
    """Both signs and several offsets keep the half-cell of an adjacent node pair."""
    nodes, step = _adjacent_nodes(sign=sign, offset_exponent=offset_exponent)
    sigma = step * sigma_in_steps
    expected = _exact_normal_bin_matrix(nodes=nodes, rho=1.0, mu=0.0, sigma=sigma)
    actual = _on_nodes_matrix(nodes=nodes, rho=1.0, mu=0.0, sigma=sigma, route=route)
    aaae(actual, expected, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("route", ["fixed", "runtime_eager", "runtime_jit"])
def test_tauchen_on_nodes_with_overflowing_endpoint_sum_split_at_midpoint(
    *, sign: float, route: _MatrixRoute
) -> None:
    """A finite midpoint whose endpoints' sum overflows still splits mass evenly."""
    scale = math.ldexp(1.0, 1023 if X64_ENABLED else 127)
    low, high = sorted((sign * scale, sign * 1.5 * scale))
    mu, sigma = sign * 1.25 * scale, scale / 4
    actual = _on_nodes_matrix(
        nodes=(low, high), rho=0.0, mu=mu, sigma=sigma, route=route
    )
    aaae(actual, np.full((2, 2), 0.5), decimal=DECIMAL_PRECISION)


def test_tauchen_on_adjacent_nodes_batched_scales_match_exact_bins() -> None:
    """Every vmapped scale integrates over the same exactly centred midpoint."""
    nodes, step = _adjacent_nodes(sign=1.0, offset_exponent=0)
    process = TauchenAR1Process.on_nodes(nodes=np.array(nodes))
    scales = (step / 4, step / 2, step)

    def matrix(scale: ScalarFloat) -> FloatND:
        return process.compute_transition_probs(
            rho=jnp.asarray(1.0), mu=jnp.asarray(0.0), sigma=scale
        )

    expected = np.stack(
        [
            _exact_normal_bin_matrix(nodes=nodes, rho=1.0, mu=0.0, sigma=scale)
            for scale in scales
        ]
    )
    aaae(jit(vmap(matrix))(jnp.asarray(scales)), expected, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_tauchen_on_adjacent_nodes_scale_derivative_matches_exact_bins(
    sign: float,
) -> None:
    """The derivative in the scale in cell widths uses the centred half-cell."""
    nodes, step = _adjacent_nodes(sign=sign, offset_exponent=0)
    process = TauchenAR1Process.on_nodes(nodes=np.array(nodes))
    ratio = 0.25

    def matrix(scale_in_steps: ScalarFloat) -> FloatND:
        return process.compute_transition_probs(
            rho=jnp.asarray(1.0), mu=jnp.asarray(0.0), sigma=step * scale_in_steps
        )

    edges = _exact_standardized_edges(nodes=nodes, rho=1.0, mu=0.0, sigma=step * ratio)
    expected = np.asarray(
        [
            np.diff(
                [
                    0.0,
                    *[-float(z) * _scalar_normal_pdf(float(z)) / ratio for z in row],
                    0.0,
                ]
            )
            for row in edges
        ]
    )
    aaae(jit(jacrev(matrix))(jnp.asarray(ratio)), expected, decimal=DECIMAL_PRECISION)


def test_tauchen_on_adjacent_nodes_preserve_a_finite_margin_choice() -> None:
    """A certain payoff of 1/4 beats the lottery paying one at the upper node."""
    nodes, step = _adjacent_nodes(sign=1.0, offset_exponent=0)
    upper_mass = TauchenAR1Process.on_nodes(
        nodes=np.array(nodes), rho=1.0, mu=0.0, sigma=step / 4
    ).get_transition_probs()[0, 1]
    assert int(np.argmax([0.25, float(upper_mass)])) == 0


@pytest.mark.parametrize("family", ["tauchen", "iid_normal"])
def test_state_conditioned_rows_on_adjacent_nodes_match_exact_bins(
    family: Literal["tauchen", "iid_normal"],
) -> None:
    """State-conditioned rows centre adjacent-node midpoints exactly, too."""
    nodes, step = _adjacent_nodes(sign=1.0, offset_exponent=0)
    sigma = step / 4
    rho = 1.0 if family == "tauchen" else 0.0
    mu = 0.0 if family == "tauchen" else nodes[0]
    expected = _exact_normal_bin_matrix(nodes=nodes, rho=rho, mu=mu, sigma=sigma)
    rows = [
        conditioned_row(
            family=family,
            nodes=jnp.asarray(nodes),
            sigma=jnp.asarray(sigma),
            from_value=jnp.asarray(source),
            mu=jnp.asarray(mu),
            rho=jnp.asarray(rho),
        )
        for source in nodes
    ]
    aaae(np.stack(rows), expected, decimal=DECIMAL_PRECISION)


@pytest.mark.slow
@pytest.mark.parametrize("runtime", [False, True])
def test_tauchen_on_adjacent_nodes_two_period_value_uses_exact_bins(
    *, runtime: bool
) -> None:
    """The first-period value is the exact-bin expectation of terminal payoffs 0, 1."""
    nodes, step = _adjacent_nodes(sign=1.0, offset_exponent=0)
    sigma = step / 4
    process = TauchenAR1Process.on_nodes(
        nodes=np.array(nodes),
        rho=None if runtime else 1.0,
        sigma=None if runtime else sigma,
    )

    def no_current_payoff(income: ContinuousState) -> FloatND:
        return jnp.zeros_like(income)

    def terminal_payoff(income: ContinuousState) -> FloatND:
        return (income - 1.0) / step

    model = Model(
        regimes={
            "alive": Regime(
                states={"income": process}, functions={"utility": no_current_payoff}
            ),
            "dead": Regime(
                states={"income": process}, functions={"utility": terminal_payoff}
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: "alive"},
        edges={"alive": {"dead": 0}},
    )
    law = {"income": {"rho": 1.0, "sigma": sigma}} if runtime else {}
    solution = model.solve(
        params={"alive": {"discount_factor": 1.0, **law}, "dead": law},
        log_level="off",
        runtime_checks=True,
    )
    expected = _exact_normal_bin_matrix(
        nodes=nodes, rho=1.0, mu=0.0, sigma=sigma
    ) @ np.asarray([0.0, 1.0])
    aaae(solution.values[0]["alive"][..., 0], expected, decimal=DECIMAL_PRECISION)


def _reference_on_nodes_rule(
    *,
    nodes: NDArray[np.float64],
    rho: float,
    sigma: float,
    mu: float,
    rule: Literal["density", "innovation_quadrature"],
) -> NDArray[np.float64]:
    """Scalar formulas, independent of the JAX row builders and scatter operations."""
    matrix = np.zeros((len(nodes), len(nodes)))
    if rule == "density":
        for i, source in enumerate(nodes):
            logs = [
                -0.5 * ((target - mu - rho * source) / sigma) ** 2 for target in nodes
            ]
            masses = [math.exp(value - max(logs)) for value in logs]
            matrix[i] = [mass / sum(masses) for mass in masses]
    else:
        shocks, weights = np.polynomial.hermite_e.hermegauss(9)
        weights /= weights.sum()
        for i, source in enumerate(nodes):
            for shock, weight in zip(shocks, weights, strict=True):
                target = min(
                    max(mu + rho * source + sigma * shock, nodes[0]), nodes[-1]
                )
                lower = 0
                while lower < len(nodes) - 2 and target > nodes[lower + 1]:
                    lower += 1
                share = (target - nodes[lower]) / (nodes[lower + 1] - nodes[lower])
                matrix[i, lower] += weight * (1 - share)
                matrix[i, lower + 1] += weight * share
    return matrix


@pytest.mark.parametrize("rule", ["density", "innovation_quadrature"])
@pytest.mark.parametrize("rho", [-1.2, 0.0, 0.9, 1.0])
@pytest.mark.parametrize("compiled", [False, True])
def test_tauchen_on_nodes_transition_rules_match_scalar_reference(
    *, rule: Literal["density", "innovation_quadrature"], rho: float, compiled: bool
) -> None:
    """Each selected rule gives the declared conditional law on irregular nodes."""
    nodes = np.array([-1.0, -0.4, 0.0, 0.5, 1.2])
    process = TauchenAR1Process.on_nodes(
        nodes=nodes, rho=rho, sigma=0.3, mu=0.2, transition_rule=rule
    )
    operation = (
        jit(process.compute_transition_probs)
        if compiled
        else process.compute_transition_probs
    )
    got = operation(rho=jnp.asarray(rho), sigma=jnp.asarray(0.3), mu=jnp.asarray(0.2))
    expected = _reference_on_nodes_rule(
        nodes=nodes, rho=rho, sigma=0.3, mu=0.2, rule=rule
    )
    aaae(got, expected, decimal=DECIMAL_PRECISION)
    aaae(got.sum(axis=1), np.ones(len(nodes)), decimal=DECIMAL_PRECISION)
    assert np.all(got >= 0)
    assert set(process.params) == {"rho", "sigma", "mu"}


@pytest.mark.parametrize("rule", ["density", "innovation_quadrature"])
@pytest.mark.parametrize("runtime", [False, True])
def test_tauchen_on_nodes_transition_rule_values_match_independent_bellman_sum(
    *, rule: Literal["density", "innovation_quadrature"], runtime: bool
) -> None:
    """Bellman values use the selected row, not an implicit midpoint approximation."""
    nodes = np.array([-1.0, -0.4, 0.0, 0.5, 1.2])
    process = TauchenAR1Process.on_nodes(
        nodes=nodes,
        rho=None if runtime else 1.0,
        sigma=None if runtime else 0.3,
        mu=None if runtime else 0.2,
        transition_rule=rule,
    )

    def square(income: ContinuousState) -> FloatND:
        return income**2

    model = Model(
        regimes={
            name: Regime(states={"income": process}, functions={"utility": square})
            for name in ("alive", "dead")
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: "alive"},
        edges={"alive": {"dead": 0}},
        fixed_params={"discount_factor": 0.9},
    )
    matrix = _reference_on_nodes_rule(
        nodes=nodes, rho=1.0, sigma=0.3, mu=0.2, rule=rule
    )
    expected = np.array(
        [
            source**2
            + 0.9
            * sum(
                weight * target**2
                for weight, target in zip(np.asarray(row), nodes, strict=True)
            )
            for source, row in zip(nodes, matrix, strict=True)
        ]
    )
    params = (
        {
            name: {"income": {"rho": 1.0, "sigma": 0.3, "mu": 0.2}}
            for name in ("alive", "dead")
        }
        if runtime
        else {}
    )
    got = model.solve(params=params, log_level="off", runtime_checks=True)
    aaae(got.values[0]["alive"][..., 0], expected, decimal=DECIMAL_PRECISION)


@categorical(ordered=False)
class _QuadratureRisk:
    low: ScalarInt
    high: ScalarInt


@pytest.mark.parametrize("rule", ["density", "innovation_quadrature"])
@pytest.mark.parametrize(("risk", "sigma"), [(0, 0.15), (1, 0.6)])
def test_tauchen_on_nodes_conditioned_transition_rule(
    *, rule: Literal["density", "innovation_quadrature"], risk: int, sigma: float
) -> None:
    """A conditioned scale selects the same rule as an unconditioned declaration."""
    nodes = np.array([-1.0, -0.4, 0.0, 0.5, 1.2])
    process = TauchenAR1Process.on_nodes(
        nodes=nodes,
        rho=1.0,
        mu=0.2,
        transition_rule=rule,
        sigma=StateConditioned(on="risk", by={"low": 0.15, "high": 0.6}),
    )
    operation = _get_weights_func_for_process(
        name="income",
        grid=process,
        grids=frozendict(
            {"income": process, "risk": DiscreteGrid(category_class=_QuadratureRisk)}
        ),
    )
    expected = _reference_on_nodes_rule(
        nodes=nodes, rho=1.0, sigma=sigma, mu=0.2, rule=rule
    )[3]
    got = jit(operation)(income=jnp.asarray(0.5), risk=jnp.int32(risk))
    aaae(got, expected, decimal=DECIMAL_PRECISION)


def test_tauchen_on_nodes_density_far_tail_remains_a_probability_law() -> None:
    """A distant conditional mean cannot turn every node density into zero."""
    process = TauchenAR1Process.on_nodes(
        nodes=np.array([-1.0, 0.0, 1.0]),
        rho=0.0,
        sigma=1e-10,
        mu=1e10,
        transition_rule="density",
    )
    got = jit(process.compute_transition_probs)(**process.params)
    np.testing.assert_array_equal(got, np.array([[0.0, 0.0, 1.0]] * 3))


def test_tauchen_on_nodes_custom_innovation_lottery_maps_and_clips() -> None:
    """Relative innovation masses split between adjacent nodes and clip at ends."""
    process = TauchenAR1Process.on_nodes(
        nodes=np.array([-2.0, 0.0, 1.0]),
        rho=0.0,
        sigma=1.0,
        transition_rule="innovation_quadrature",
        innovation_nodes=np.array([-9.0, -1.0, 0.25, 9.0]),
        innovation_weights=np.array([1.0, 2.0, 4.0, 1.0]),
    )
    expected = np.array([[2.0, 4.0, 2.0]] * 3) / 8
    aaae(process.get_transition_probs(), expected, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("count", [1, 3, 9])
def test_tauchen_on_nodes_quadrature_count_matches_explicit_nodes(count: int) -> None:
    """A Gauss-Hermite count and its explicit standardized lottery are equivalent."""
    points, weights = np.polynomial.hermite_e.hermegauss(count)
    nodes = np.array([-1.0, 0.0, 2.0])
    automatic = TauchenAR1Process.on_nodes(
        nodes=nodes,
        rho=1.0,
        sigma=0.2,
        transition_rule="innovation_quadrature",
        n_quadrature=count,
    )
    explicit = TauchenAR1Process.on_nodes(
        nodes=nodes,
        rho=1.0,
        sigma=0.2,
        transition_rule="innovation_quadrature",
        innovation_nodes=points,
        innovation_weights=weights,
    )
    aaae(
        automatic.get_transition_probs(),
        explicit.get_transition_probs(),
        decimal=DECIMAL_PRECISION,
    )


@pytest.mark.parametrize("rule", ["midpoint", "density", "innovation_quadrature"])
def test_tauchen_on_nodes_rule_preserves_continuous_draws(
    rule: Literal["midpoint", "density", "innovation_quadrature"],
) -> None:
    """Changing the solve rule does not change the continuous simulation law."""
    nodes = np.array([-1.0, 0.0, 1.0])
    ordinary = TauchenAR1Process.on_nodes(nodes=nodes, rho=0.8, sigma=0.3, mu=0.1)
    changed = TauchenAR1Process.on_nodes(
        nodes=nodes, rho=0.8, sigma=0.3, mu=0.1, transition_rule=rule
    )
    key = jax.random.key(72)
    expected = ordinary.draw_shock(
        params=ordinary.params, key=key, current_value=jnp.asarray(0.2)
    )
    got = changed.draw_shock(
        params=changed.params, key=key, current_value=jnp.asarray(0.2)
    )
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize(
    ("points", "weights"),
    [
        ((), ()),
        ((0.0,), (1.0, 2.0)),
        ((float("nan"),), (1.0,)),
        ((0.0,), (float("inf"),)),
        ((0.0,), (-1.0,)),
        ((0.0,), (0.0,)),
    ],
)
def test_tauchen_on_nodes_refuses_invalid_innovation_lotteries(
    *, points: tuple[float, ...], weights: tuple[float, ...]
) -> None:
    with pytest.raises(GridInitializationError):
        TauchenAR1Process.on_nodes(
            nodes=np.array([-1.0, 1.0]),
            transition_rule="innovation_quadrature",
            innovation_nodes=np.array(points),
            innovation_weights=np.array(weights),
        )


@pytest.mark.parametrize("count", [0, -1, True])
def test_tauchen_on_nodes_refuses_invalid_quadrature_count(count: int) -> None:
    with pytest.raises(GridInitializationError):
        TauchenAR1Process.on_nodes(
            nodes=np.array([-1.0, 1.0]),
            transition_rule="innovation_quadrature",
            n_quadrature=count,
        )


@pytest.mark.parametrize("rule", ["midpoint", "density"])
def test_tauchen_on_nodes_refuses_unused_quadrature_inputs(
    rule: Literal["midpoint", "density"],
) -> None:
    with pytest.raises(GridInitializationError, match="require innovation_quadrature"):
        TauchenAR1Process.on_nodes(
            nodes=np.array([-1.0, 1.0]), transition_rule=rule, n_quadrature=3
        )


def test_tauchen_on_nodes_requires_one_complete_quadrature_declaration() -> None:
    nodes = np.array([-1.0, 1.0])
    with pytest.raises(GridInitializationError, match="Supply both"):
        TauchenAR1Process.on_nodes(
            nodes=nodes,
            transition_rule="innovation_quadrature",
            innovation_nodes=np.array([0.0]),
        )
    with pytest.raises(GridInitializationError, match="Supply both"):
        TauchenAR1Process.on_nodes(
            nodes=nodes,
            transition_rule="innovation_quadrature",
            innovation_nodes=np.array([0.0]),
            innovation_weights=np.array([1.0]),
            n_quadrature=1,
        )


@pytest.mark.parametrize(
    ("nodes", "mu", "sigma", "expected"),
    [
        ((-1.0, 0.0, 1.0), 1e30, 1e-30, (0.0, 0.0, 1.0)),
        ((-1.0, 0.0, 1.0), -1e30, 1e-30, (1.0, 0.0, 0.0)),
        ((-1e20, 1e20), 0.0, 1e-20, (0.5, 0.5)),
    ],
)
def test_tauchen_on_nodes_density_extreme_tail_and_equal_distance_limits(
    *, nodes: tuple[float, ...], mu: float, sigma: float, expected: tuple[float, ...]
) -> None:
    """Tail mass lands at the nearest endpoint; equidistant nodes divide it equally."""
    process = TauchenAR1Process.on_nodes(
        nodes=np.array(nodes), rho=0.0, sigma=sigma, mu=mu, transition_rule="density"
    )
    got = jit(process.compute_transition_probs)(**process.params)
    np.testing.assert_array_equal(got, np.tile(expected, (len(nodes), 1)))


def _small_drift() -> tuple[float, float]:
    exponent = 56 if X64_ENABLED else 26
    return 2.0**-exponent, 2.0 ** (-exponent // 2)


def _large_radius() -> float:
    return 2.0 ** (1023 if X64_ENABLED else 127)


def _evaluate_node_numerics(
    *,
    process: TauchenAR1Process,
    rho: float,
    sigma: float,
    mu: float,
    route: Literal["fixed", "eager", "jit"],
) -> FloatND:
    if route == "fixed":
        return process.get_transition_probs()
    operation = (
        jax.jit(process.compute_transition_probs)
        if route == "jit"
        else process.compute_transition_probs
    )
    return operation(rho=jnp.asarray(rho), sigma=jnp.asarray(sigma), mu=jnp.asarray(mu))


@pytest.mark.parametrize("route", ["fixed", "eager", "jit"])
def test_density_small_drift_preserves_odds_and_a_finite_margin_choice(
    route: Literal["fixed", "eager", "jit"],
) -> None:
    """A small positive drift makes the upper-node lottery beat a sure payoff of 0.7."""
    nodes = (-1.0, 1.0)
    mu, sigma = _small_drift()
    process = TauchenAR1Process.on_nodes(
        nodes=np.asarray(nodes),
        rho=0.0,
        sigma=sigma,
        mu=mu,
        transition_rule="density",
    )
    got = _evaluate_node_numerics(
        process=process, rho=0.0, sigma=sigma, mu=mu, route=route
    )
    expected = density_matrix(nodes=nodes, rho=0.0, sigma=sigma, mu=mu)
    # Exact log odds are 2*mu/sigma**2 = 2, so the upper mass is about 0.880797.
    assert int(np.argmax([0.7, float(got[0, 1])])) == 1
    np.testing.assert_array_almost_equal(got, expected, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("route", ["fixed", "eager", "jit"])
def test_quadrature_finite_opposite_endpoints_preserve_a_half_lottery(
    route: Literal["fixed", "eager", "jit"],
) -> None:
    """A central target splits mass equally despite raw segment-width overflow."""
    radius = _large_radius()
    nodes = (-radius, radius)
    process = TauchenAR1Process.on_nodes(
        nodes=np.asarray(nodes),
        rho=0.0,
        sigma=1.0,
        mu=0.0,
        transition_rule="innovation_quadrature",
        innovation_nodes=np.asarray([0.0]),
        innovation_weights=np.asarray([1.0]),
    )
    got = _evaluate_node_numerics(
        process=process, rho=0.0, sigma=1.0, mu=0.0, route=route
    )
    expected = quadrature_matrix(
        nodes=nodes,
        rho=0.0,
        sigma=1.0,
        mu=0.0,
        innovations=(0.0,),
        relative_weights=(1.0,),
    )
    # Terminal values are (0,1), so the lottery must beat a certain payoff of 0.25.
    assert int(np.argmax([0.25, float(got[0, 1])])) == 1
    np.testing.assert_array_almost_equal(got, expected, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_quadrature_finite_endpoints_have_exact_unit_mass(
    *, compiled: bool, side: float
) -> None:
    """An exact endpoint target remains a valid unit mass on an overflowing span."""
    radius = _large_radius()
    nodes = (-radius, radius)
    process = TauchenAR1Process.on_nodes(
        nodes=np.asarray(nodes),
        transition_rule="innovation_quadrature",
        innovation_nodes=np.asarray([0.0]),
        innovation_weights=np.asarray([1.0]),
    )
    got = _evaluate_node_numerics(
        process=process,
        rho=0.0,
        sigma=1.0,
        mu=side * radius,
        route="jit" if compiled else "eager",
    )
    expected = quadrature_matrix(
        nodes=nodes,
        rho=0.0,
        sigma=1.0,
        mu=side * radius,
        innovations=(0.0,),
        relative_weights=(1.0,),
    )
    np.testing.assert_array_equal(got, expected)


@categorical(ordered=False)
class _BellmanRegime:
    alive: ScalarInt
    dead: ScalarInt


def _no_payoff(income: ContinuousState) -> FloatND:
    return jnp.zeros_like(income)


def _upper_node_payoff(income: ContinuousState) -> FloatND:
    return (income + 1.0) / 2.0


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
def test_density_two_period_bellman_value_retains_the_small_drift(
    *, enable_jit: bool
) -> None:
    """Bellman integration of terminal payoffs zero and one retains the density odds."""
    nodes = (-1.0, 1.0)
    mu, sigma = _small_drift()
    process = TauchenAR1Process.on_nodes(
        nodes=np.asarray(nodes),
        rho=0.0,
        sigma=sigma,
        mu=mu,
        transition_rule="density",
    )
    model = Model(
        regimes={
            "alive": Regime(
                states={"income": process}, functions={"utility": _no_payoff}
            ),
            "dead": Regime(
                states={"income": process}, functions={"utility": _upper_node_payoff}
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_BellmanRegime,
        initial_nodes={0: "alive"},
        edges={"alive": {"dead": 0}},
        fixed_params={"discount_factor": 1.0},
        enable_jit=enable_jit,
        durable_identity=False,
    )
    solution = model.solve(params={}, log_level="off", runtime_checks=True)
    expected = np.asarray(
        density_matrix(nodes=nodes, rho=0.0, sigma=sigma, mu=mu)
    ) @ np.asarray([0.0, 1.0])
    np.testing.assert_array_almost_equal(
        solution.values[0]["alive"][..., 0], expected, decimal=DECIMAL_PRECISION
    )
    np.testing.assert_array_equal(
        solution.values[1]["dead"][..., 0], np.asarray([0.0, 1.0])
    )
    # A caller comparing the resulting continuation with a sure 0.7 must choose it.
    assert int(np.argmax([0.7, float(solution.values[0]["alive"][0, 0])])) == 1


def _evaluate_node_boundaries(
    *, process: TauchenAR1Process, rho: float, sigma: float, mu: float, compiled: bool
) -> FloatND:
    operation = (
        jax.jit(process.compute_transition_probs)
        if compiled
        else process.compute_transition_probs
    )
    return operation(rho=jnp.asarray(rho), sigma=jnp.asarray(sigma), mu=jnp.asarray(mu))


def _assert_probability_matrix(
    *, actual: FloatND, expected: tuple[tuple[float, ...], ...]
) -> None:
    np.testing.assert_array_almost_equal(actual, expected, decimal=DECIMAL_PRECISION)
    assert np.isfinite(actual).all()
    assert (np.asarray(actual) >= 0).all()
    np.testing.assert_array_almost_equal(
        np.asarray(actual).sum(axis=1),
        np.ones(actual.shape[0]),
        decimal=DECIMAL_PRECISION,
    )


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("scale_exponent", [-8, 0, 16])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("neighbor", [-1, 0, 1])
def test_density_near_midpoint_drifts_survive_scaling_and_adjacent_float_changes(
    *, compiled: bool, scale_exponent: int, sign: float, neighbor: int
) -> None:
    """Small drift, its adjacent floats, and physical rescalings retain their odds."""
    dtype = np.float64 if X64_ENABLED else np.float32
    exponent = 56 if X64_ENABLED else 26
    radius = 2.0**scale_exponent
    drift = dtype(sign * radius * 2.0**-exponent)
    if neighbor:
        drift = np.nextafter(drift, dtype(np.inf if neighbor > 0 else -np.inf))
    mu = float(drift)
    sigma = radius * 2.0 ** (-exponent // 2)
    nodes = (-radius, radius)
    process = TauchenAR1Process.on_nodes(
        nodes=np.asarray(nodes), transition_rule="density"
    )
    got = _evaluate_node_boundaries(
        process=process, rho=0.0, sigma=sigma, mu=mu, compiled=compiled
    )
    expected = density_matrix(nodes=nodes, rho=0.0, sigma=sigma, mu=mu)
    _assert_probability_matrix(actual=got, expected=expected)
    # The direction of this O(1) probability difference is a structural assertion.
    assert bool(got[0, 1] > 0.5) == (sign > 0)
    assert bool(got[0, 1] < 0.5) == (sign < 0)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("offset_exponent", [-8, 0, 16])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_density_adjacent_nodes_preserve_an_unrepresentable_midpoint(
    *, compiled: bool, offset_exponent: int, sign: float
) -> None:
    """Adjacent physical nodes retain the half cell of an unrepresentable midpoint."""
    dtype = np.float64 if X64_ENABLED else np.float32
    first = dtype(sign * 2.0**offset_exponent)
    second = np.nextafter(first, dtype(np.inf))
    nodes = (float(first), float(second))
    sigma = float(second) - float(first)
    process = TauchenAR1Process.on_nodes(
        nodes=np.asarray(nodes), transition_rule="density"
    )
    got = _evaluate_node_boundaries(
        process=process, rho=1.0, sigma=sigma, mu=0.0, compiled=compiled
    )
    expected = density_matrix(nodes=nodes, rho=1.0, sigma=sigma, mu=0.0)
    _assert_probability_matrix(actual=got, expected=expected)
    # Rounding a midpoint before centering would turn one of these rows into a tie.
    assert bool(got[0, 0] > got[0, 1])
    assert bool(got[1, 1] > got[1, 0])


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("span", ["below_threshold", "at_threshold", "above_threshold"])
@pytest.mark.parametrize("target_in_radii", [-0.5, 0.0, 0.5])
def test_quadrature_linear_shares_cross_the_raw_width_overflow_threshold(
    *,
    compiled: bool,
    span: Literal["below_threshold", "at_threshold", "above_threshold"],
    target_in_radii: float,
) -> None:
    """Neighboring radii across the overflow threshold preserve linear allocation."""
    dtype = np.float64 if X64_ENABLED else np.float32
    radius = dtype(np.finfo(dtype).max / 2.0)
    if span == "below_threshold":
        radius = np.nextafter(radius, dtype(0.0))
    elif span == "above_threshold":
        radius = np.nextafter(radius, dtype(np.inf))
    a = float(radius)
    nodes = (-a, a)
    mu = target_in_radii * a
    process = TauchenAR1Process.on_nodes(
        nodes=np.asarray(nodes),
        transition_rule="innovation_quadrature",
        innovation_nodes=np.asarray([0.0]),
        innovation_weights=np.asarray([1.0]),
    )
    got = _evaluate_node_boundaries(
        process=process, rho=0.0, sigma=1.0, mu=mu, compiled=compiled
    )
    expected = quadrature_matrix(
        nodes=nodes,
        rho=0.0,
        sigma=1.0,
        mu=mu,
        innovations=(0.0,),
        relative_weights=(1.0,),
    )
    _assert_probability_matrix(actual=got, expected=expected)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("shape", ["symmetric", "long_left", "long_right"])
@pytest.mark.parametrize("tail_weights", ["zero", "positive"])
@pytest.mark.parametrize("reverse", [False, True], ids=["declared", "permuted"])
def test_quadrature_unequal_spans_clipping_and_zero_mass_respect_the_same_lottery(
    *,
    compiled: bool,
    shape: Literal["symmetric", "long_left", "long_right"],
    tail_weights: Literal["zero", "positive"],
    reverse: bool,
) -> None:
    """Unequal endpoints, clipping, zero masses, and ordering preserve the law."""
    a = 2.0 ** (1023 if X64_ENABLED else 127)
    left = -1.5 * a if shape == "long_left" else -a
    right = 1.5 * a if shape == "long_right" else a
    nodes = (left, right)
    innovations = (-16.0, -1.0, 0.0, 0.5, 16.0)
    weights = (
        (0.0, 1.0, 3.0, 2.0, 0.0)
        if tail_weights == "zero"
        else (2.0, 0.0, 3.0, 1.0, 2.0)
    )
    if reverse:
        innovations = innovations[::-1]
        weights = weights[::-1]
    # +/-16 innovations are outside the physical endpoints. The exact oracle clips
    # them before allocation, without requiring their unbounded targets to be floats.
    sigma = a / 4.0
    process = TauchenAR1Process.on_nodes(
        nodes=np.asarray(nodes),
        transition_rule="innovation_quadrature",
        innovation_nodes=np.asarray(innovations),
        innovation_weights=np.asarray(weights),
    )
    got = _evaluate_node_boundaries(
        process=process, rho=0.0, sigma=sigma, mu=0.0, compiled=compiled
    )
    expected = quadrature_matrix(
        nodes=nodes,
        rho=0.0,
        sigma=sigma,
        mu=0.0,
        innovations=innovations,
        relative_weights=weights,
    )
    _assert_probability_matrix(actual=got, expected=expected)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_density_conditional_mean_retains_a_sub_ulp_shift(
    *, compiled: bool, sign: float
) -> None:
    """A shift below the intercept's ULP still changes density odds materially."""
    exponent = 56 if X64_ENABLED else 26
    rho, sigma, mu = sign * 2.0 ** (-exponent - 1), 2.0 ** (-exponent // 2), 1.0
    nodes = (0.0, 2.0)
    process = TauchenAR1Process.on_nodes(
        nodes=np.asarray(nodes), transition_rule="density"
    )
    got = _evaluate_node_boundaries(
        process=process, rho=rho, sigma=sigma, mu=mu, compiled=compiled
    )
    expected = density_matrix(nodes=nodes, rho=rho, sigma=sigma, mu=mu)
    _assert_probability_matrix(actual=got, expected=expected)
    assert bool(got[1, 1] > 0.5) == (sign > 0)
    assert bool(got[1, 1] < 0.5) == (sign < 0)


def _density_product_case(
    *, sign: float, scale_exponent: int
) -> tuple[tuple[float, float], float, float, float, int]:
    epsilon = 2.0 ** (-52 if X64_ENABLED else -23)
    scale = 2.0**scale_exponent
    radius = (1.0 + epsilon) * scale
    nodes = (-radius, radius)
    rho, mu, sigma = 1.0 - epsilon, sign * scale, epsilon * scale
    source_index = 0 if sign > 0 else 1
    return nodes, rho, mu, sigma, source_index


@pytest.mark.parametrize("route", ["fixed", "eager", "jit"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("scale_exponent", [-8, 0, 16])
def test_density_retains_the_product_residual_in_the_conditional_mean(
    *, route: Literal["fixed", "eager", "jit"], sign: float, scale_exponent: int
) -> None:
    """The exact represented AR(1) law has log odds +/-2*(1+epsilon)."""
    nodes, rho, mu, sigma, source_index = _density_product_case(
        sign=sign, scale_exponent=scale_exponent
    )
    process = TauchenAR1Process.on_nodes(
        nodes=np.asarray(nodes),
        transition_rule="density",
        rho=rho if route == "fixed" else None,
        mu=mu if route == "fixed" else None,
        sigma=sigma if route == "fixed" else None,
    )
    if route == "fixed":
        actual = process.get_transition_probs()
    else:
        evaluate = process.compute_transition_probs
        if route == "jit":
            evaluate = jax.jit(evaluate)
        actual = evaluate(
            rho=jnp.asarray(rho), mu=jnp.asarray(mu), sigma=jnp.asarray(sigma)
        )
    expected = density_matrix(nodes=nodes, rho=rho, mu=mu, sigma=sigma)
    assert np.isfinite(actual).all()
    assert (np.asarray(actual) >= 0).all()
    np.testing.assert_array_almost_equal(
        np.asarray(actual).sum(axis=1), np.ones(2), decimal=DECIMAL_PRECISION
    )
    np.testing.assert_array_almost_equal(actual, expected, decimal=DECIMAL_PRECISION)

    # A two-node terminal payoff (0,1) has expectation equal to the upper mass.
    # The sure payoff has a finite margin on both sides of the lost-residual tie.
    sure = 0.7 if sign > 0 else 0.3
    expected_choice = 1 if sign > 0 else 0
    assert int(np.argmax([sure, float(actual[source_index, 1])])) == expected_choice


@categorical(ordered=False)
class _ProductResidualRegime:
    alive: ScalarInt
    dead: ScalarInt


def _product_residual_zero_payoff(income: ContinuousState) -> FloatND:
    return jnp.zeros_like(income)


def _product_residual_upper_payoff(income: ContinuousState) -> FloatND:
    return jnp.where(income > 0, 1.0, 0.0)


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_density_product_residual_enters_public_two_period_values(
    *, enable_jit: bool, sign: float
) -> None:
    """A checked public solve propagates the represented-input probability law."""
    nodes, rho, mu, sigma, source_index = _density_product_case(
        sign=sign, scale_exponent=0
    )
    process = TauchenAR1Process.on_nodes(
        nodes=np.asarray(nodes),
        transition_rule="density",
        rho=rho,
        mu=mu,
        sigma=sigma,
    )
    model = Model(
        regimes={
            "alive": Regime(
                states={"income": process},
                functions={"utility": _product_residual_zero_payoff},
            ),
            "dead": Regime(
                states={"income": process},
                functions={"utility": _product_residual_upper_payoff},
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_ProductResidualRegime,
        initial_nodes={0: "alive"},
        edges={"alive": {"dead": 0}},
        fixed_params={"discount_factor": 1.0},
        enable_jit=enable_jit,
        durable_identity=False,
    )
    solution = model.solve(params={}, log_level="off", runtime_checks=True)
    terminal = np.asarray([0.0, 1.0])
    expected = (
        np.asarray(density_matrix(nodes=nodes, rho=rho, mu=mu, sigma=sigma)) @ terminal
    )
    actual = solution.values[0]["alive"][..., 0]
    assert np.isfinite(actual).all()
    np.testing.assert_array_almost_equal(actual, expected, decimal=DECIMAL_PRECISION)
    np.testing.assert_array_equal(solution.values[1]["dead"][..., 0], terminal)
    sure = 0.7 if sign > 0 else 0.3
    expected_choice = 1 if sign > 0 else 0
    assert int(np.argmax([sure, float(actual[source_index])])) == expected_choice


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("neighbor", [1, 2, 3])
@pytest.mark.parametrize(
    "physical_scale", ["subnormal_residual", "small", "unit", "large"]
)
def test_density_product_neighborhood_retains_residuals_outside_physical_range(
    *, compiled: bool, sign: float, neighbor: int, physical_scale: str
) -> None:
    """Product neighborhoods and physical scales follow the exact-input law."""
    dtype = np.float64 if X64_ENABLED else np.float32
    epsilon = np.finfo(dtype).eps
    exponent = {
        "subnormal_residual": -1000 if X64_ENABLED else -110,
        "small": -400 if X64_ENABLED else -40,
        "unit": 0,
        "large": 400 if X64_ENABLED else 60,
    }[physical_scale]
    scale = 2.0**exponent
    radius = float(dtype((1.0 + neighbor * epsilon) * scale))
    rho = float(dtype(1.0 - epsilon))
    rounded_product = float(dtype(dtype(rho) * dtype(radius)))
    mu = sign * rounded_product
    sigma = float(dtype(epsilon * scale))
    nodes = (-radius, radius)
    assert np.isfinite([*nodes, rho, mu, sigma]).all()
    assert sigma > 0
    assert nodes[0] < nodes[1]
    process = TauchenAR1Process.on_nodes(
        nodes=np.asarray(nodes), transition_rule="density"
    )
    actual = _evaluate_node_boundaries(
        process=process, rho=rho, sigma=sigma, mu=mu, compiled=compiled
    )
    expected = density_matrix(nodes=nodes, rho=rho, sigma=sigma, mu=mu)
    _assert_probability_matrix(actual=actual, expected=expected)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_density_exact_reference_keeps_overflowing_contrasts_nonpositive(
    *, compiled: bool, sign: float
) -> None:
    """The product residual selects the correct saturated nearest-node mass."""
    epsilon = 2.0 ** (-52 if X64_ENABLED else -23)
    nodes = (-1.0 - epsilon, 1.0 + epsilon)
    rho, mu = 1.0 - epsilon, sign
    sigma = 2.0 ** (-600 if X64_ENABLED else -100)
    process = TauchenAR1Process.on_nodes(
        nodes=np.asarray(nodes), transition_rule="density"
    )
    actual = _evaluate_node_boundaries(
        process=process, rho=rho, sigma=sigma, mu=mu, compiled=compiled
    )
    expected = density_matrix(nodes=nodes, rho=rho, sigma=sigma, mu=mu)
    _assert_probability_matrix(actual=actual, expected=expected)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_density_stored_subnormal_nodes_retain_their_order_and_reference(
    *, compiled: bool, sign: float
) -> None:
    """Stored subnormal endpoints remain distinct in the selected density law."""
    dtype = np.float64 if X64_ENABLED else np.float32
    unit = float(np.nextafter(dtype(0.0), dtype(1.0)))
    nodes = (-2 * unit, 0.0, 3 * unit)
    assert np.isfinite(nodes).all()
    assert nodes[0] < nodes[1] < nodes[2]
    sigma, mu = unit, sign * unit
    process = TauchenAR1Process.on_nodes(
        nodes=np.asarray(nodes), transition_rule="density"
    )
    actual = _evaluate_node_boundaries(
        process=process, rho=0.0, sigma=sigma, mu=mu, compiled=compiled
    )
    expected = density_matrix(nodes=nodes, rho=0.0, sigma=sigma, mu=mu)
    _assert_probability_matrix(actual=actual, expected=expected)


def test_rouwenhorst_simulation_extrapolates_beyond_the_edge_nodes() -> None:
    """A simulated AR(1) value beyond the node range keeps a finite value."""
    model = get_model(n_periods=4, distribution_type="rouwenhorst")
    params = get_params("rouwenhorst")
    solution = model.solve(params=params, log_level="off")
    income_process = model.user_regimes["alive"].states["income"]
    assert isinstance(income_process, RouwenhorstAR1Process)
    top = float(
        income_process.compute_gridpoints(
            **{k: jnp.asarray(v) for k, v in params["alive"]["income"].items()}
        )[-1]
    )
    income = jnp.asarray([top, 1.02 * top, 1.5 * top, -1.5 * top])
    n = income.shape[0]
    result = model.simulate(
        params=params,
        initial_conditions={
            "health": jnp.zeros(n, dtype=jnp.int32),
            "income": income,
            "wealth": jnp.full(n, 3.0),
            "age": jnp.zeros(n),
            "regime_id": jnp.array([RegimeId.alive] * n),
        },
        solution=solution,
        seed=42,
        log_level="off",
    )
    first = result.to_dataframe().query("period == 0").sort_values("agent_id")

    assert np.isfinite(first["value"]).all()
    assert first["consumption"].iloc[1] == first["consumption"].iloc[0]


@pytest.mark.parametrize("n_points", [1, 2, 3, 5, 10])
def test_uniform_process_uses_the_midpoints_of_equal_cells(n_points: int) -> None:
    """The mean is exact, the variance is short by the variance within one cell."""
    process = UniformIIDProcess(n_points=n_points, start=-1.0, stop=3.0)
    nodes = np.asarray(process.get_gridpoints(), dtype=np.float64)
    weights = np.asarray(process.get_transition_probs(), dtype=np.float64)[0]

    edges = np.linspace(-1.0, 3.0, n_points + 1)
    aaae(nodes, (edges[1:] + edges[:-1]) / 2, decimal=DECIMAL_PRECISION)
    aaae(weights, np.full(n_points, 1 / n_points), decimal=DECIMAL_PRECISION)
    aaae(weights @ nodes, 1.0, decimal=DECIMAL_PRECISION)
    aaae(
        weights @ (nodes - 1.0) ** 2,
        4.0**2 / 12 * (1 - 1 / n_points**2),
        decimal=DECIMAL_PRECISION,
    )


@pytest.mark.parametrize(
    ("process", "expected"),
    [
        (UniformIIDProcess(n_points=5, start=0.0, stop=1.0), [0.1, 0.3, 0.5, 0.7, 0.9]),
        (
            UniformIIDProcess(n_points=4, start=-0.3, stop=0.5),
            [-0.2, 0.0, 0.2, 0.4],
        ),
        (
            NormalIIDProcess(
                n_points=7, gauss_hermite=False, mu=0.1, sigma=0.1, n_std=3.0
            ),
            [-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4],
        ),
    ],
    ids=["unit", "through_zero", "normal"],
)
def test_nodes_of_a_fixed_process_are_the_numbers_a_user_writes(
    *, process: UniformIIDProcess | NormalIIDProcess, expected: list[float]
) -> None:
    np.testing.assert_array_equal(
        np.asarray(process.get_gridpoints()), np.asarray(jnp.asarray(expected))
    )


def test_uniform_nodes_from_runtime_bounds_do_not_depend_on_the_program() -> None:
    """Eager, compiled and embedded in a larger program, the nodes are equal."""
    process = UniformIIDProcess(n_points=17)

    def nodes(*, start: ScalarFloat, stop: ScalarFloat) -> Float1D:
        return process.compute_gridpoints(start=start, stop=stop)

    def distance(*, start: ScalarFloat, stop: ScalarFloat, to: Float1D) -> Float1D:
        return nodes(start=start, stop=stop) - to

    for start, stop in ((-0.3, 0.5), (0.1, 1e4), (1 / 3, 2 / 3)):
        bounds = {"start": jnp.asarray(start), "stop": jnp.asarray(stop)}
        eager = nodes(**bounds)
        aaae(
            eager,
            start + (np.arange(17) + 0.5) / 17 * (stop - start),
            decimal=DECIMAL_PRECISION - 5,
        )
        np.testing.assert_array_equal(eager, jax.jit(nodes)(**bounds))
        np.testing.assert_array_equal(jax.jit(distance)(**bounds, to=eager), 0.0)


@categorical(ordered=False)
class _UncertainIncomeRegimeId:
    alive: ScalarInt
    dead: ScalarInt


def _inverse_consumption_utility(consumption: ContinuousAction) -> FloatND:
    return -1.0 / consumption


def _utility_of_wealth_and_income(
    *, wealth: ContinuousState, income: ContinuousState
) -> FloatND:
    return -1.0 / (wealth + income + 0.05)


def _unspent_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _spend_at_most_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> BoolND:
    return consumption <= wealth


@pytest.mark.parametrize("n_points", [1, 5, 21])
def test_saving_under_uniform_income_approaches_the_closed_form(n_points: int) -> None:
    """The value is the midpoint rule's, and near the exact integral with 21 points.

    With `y` uniform on [0, 1], `E[-1 / (s + y + 0.05)]` is
    `-log((s + 1.05) / (s + 0.05))`.
    """
    wealth = LinSpacedGrid(start=0.0, stop=1.0, n_points=1001)
    model = Model(
        regimes={
            "alive": Regime(
                states={"wealth": wealth},
                actions={
                    "consumption": LinSpacedGrid(start=0.001, stop=1.0, n_points=1000)
                },
                state_transitions={"wealth": _unspent_wealth},
                functions={"utility": _inverse_consumption_utility},
                constraints={"budget": _spend_at_most_wealth},
            ),
            "dead": Regime(
                states={
                    "wealth": wealth,
                    "income": UniformIIDProcess(n_points=n_points, start=0.0, stop=1.0),
                },
                functions={"utility": _utility_of_wealth_and_income},
            ),
        },
        regime_id_class=_UncertainIncomeRegimeId,
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        initial_nodes={0: "alive"},
        edges={"alive": {"dead": 0}},
    )
    simulated = model.simulate(
        params={"discount_factor": 1.0},
        initial_conditions={
            "age": jnp.zeros(2000),
            "wealth": jnp.ones(2000),
            "regime_id": jnp.zeros(2000, dtype=jnp.int32),
        },
        log_level="off",
        seed=0,
    ).to_dataframe()

    consumption = np.linspace(0.001, 1.0, 1000)
    savings = 1.0 - consumption
    midpoints = (np.arange(n_points) + 0.5) / n_points
    by_midpoints = -1.0 / consumption + np.mean(
        -1.0 / (savings[:, None] + midpoints + 0.05), axis=1
    )
    exact = -1.0 / consumption - np.log((savings + 1.05) / (savings + 0.05))
    alive = simulated.query("regime_name == 'alive'")
    value = alive["value"].iloc[0]
    assert value == pytest.approx(by_midpoints.max(), rel=1e-5)
    if n_points == 21:
        assert value == pytest.approx(exact.max(), abs=2e-3)

    # The simulation draws from the whole interval, also beyond the outer midpoints.
    income = simulated.query("regime_name == 'dead'")["income"].to_numpy()
    assert income.min() < 0.01
    assert income.max() > 0.99
    assert income.var() == pytest.approx(1 / 12, rel=0.1)
