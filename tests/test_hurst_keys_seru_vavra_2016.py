"""The split and the dense layout of Hurst, Keys, Seru and Vavra (2016) agree.

The split layout gives working and retirement their own regimes; the dense layout keeps
them as ages of one regime that carries both income states. Both declare the same
primitives, so the dense values restricted to a split regime's cells, the optimal
choices there and the simulated panel must be the same.

The fixture is small: agents enter at 25, retire at 27 and live at most until 29, so
two working years, two retirement years and the final year are solved, on three
regional nodes and five earnings nodes. Values and continuous paths are compared
element-wise with `|dense - split| <= 1e-12 + 1e-10 * |split|` at float64; a cell
with no feasible choice has value minus infinity in both layouts. Choices, grid
actions and the regime are compared exactly.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from lcm import Model
from lcm.solver_api import SolutionResult
from lcm.typing import RegimeName
from lcm_examples.hurst_keys_seru_vavra_2016 import (
    Grids,
    create_dense_model,
    create_split_model,
    dense,
    primitives,
    split,
)
from tests.conftest import X64_ENABLED

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not X64_ENABLED, reason="tolerances are stated at float64"),
]

START_AGE = 25
RETIREMENT_AGE = 27
FINAL_AGE = 29
GRIDS = Grids(
    region_points=3,
    earnings_points=5,
    equity_choice_points=5,
    housing_choice_points=4,
)
N_AGENTS = 256
POPULATION_SEED = 20161
SIMULATION_SEED = 20162
ATOL = 1e-12
RTOL = 1e-10

SPLIT_TO_DENSE: dict[RegimeName, RegimeName] = {
    "working": "alive",
    "retired": "alive",
    "last_year": "last_year",
    "dead": "dead",
}
SPLIT_NODES = [
    ("working", 25),
    ("working", 26),
    ("retired", 27),
    ("retired", 28),
    ("last_year", 29),
]
INCOME_STATES = ("log_income_shock", "final_earnings")
DISCRETE_PANEL_COLUMNS = (
    "agent_id",
    "period",
    "age",
    "regime_name",
    "housing_action",
    "equity_choice",
    "housing_choice",
)
CONTINUOUS_PANEL_COLUMNS = (
    "value",
    "equity",
    "housing",
    "log_region",
    "rate_lock",
    "log_income_shock",
    "final_earnings",
)


@pytest.fixture(scope="module")
def split_model() -> Model:
    return create_split_model(
        grids=GRIDS,
        start_age=START_AGE,
        retirement_age=RETIREMENT_AGE,
        final_age=FINAL_AGE,
    )


@pytest.fixture(scope="module")
def dense_model() -> Model:
    return create_dense_model(
        grids=GRIDS,
        start_age=START_AGE,
        retirement_age=RETIREMENT_AGE,
        final_age=FINAL_AGE,
    )


@pytest.fixture(scope="module")
def split_solution(split_model: Model) -> SolutionResult:
    return split_model.solve(params={}, log_level="off")


@pytest.fixture(scope="module")
def dense_solution(dense_model: Model) -> SolutionResult:
    return dense_model.solve(params={}, log_level="off")


@pytest.mark.parametrize(("regime", "age"), SPLIT_NODES)
def test_dense_values_equal_split_values(
    *,
    split_solution: SolutionResult,
    dense_solution: SolutionResult,
    regime: RegimeName,
    age: int,
) -> None:
    """On a split regime's cells the dense value function is the split one."""
    split_values, dense_values = _restricted_values(
        split_solution=split_solution,
        dense_solution=dense_solution,
        regime=regime,
        split_age=age,
        dense_age=age,
    )
    assert _count_outside_tolerance(reference=split_values, other=dense_values) == 0, (
        _describe_errors(reference=split_values, other=dense_values)
    )


def test_value_comparison_detects_the_wrong_age(
    *, split_solution: SolutionResult, dense_solution: SolutionResult
) -> None:
    """Compared one retirement year later, the retired values at 27 disagree."""
    split_values, dense_values = _restricted_values(
        split_solution=split_solution,
        dense_solution=dense_solution,
        regime="retired",
        split_age=27,
        dense_age=28,
    )
    assert _count_outside_tolerance(reference=split_values, other=dense_values) > 0


@pytest.mark.parametrize(("regime", "age"), SPLIT_NODES)
def test_split_values_are_mostly_feasible(
    *, split_solution: SolutionResult, regime: RegimeName, age: int
) -> None:
    """At least nine in ten cells of a split regime have a feasible choice."""
    values = split_solution.value_array(
        step=age - START_AGE, regime=regime, use_categorical_codes=True
    )
    assert np.isfinite(values.to_numpy()).mean() >= 0.9


@pytest.mark.parametrize(("regime", "age"), SPLIT_NODES)
def test_dense_choices_equal_split_choices(
    *,
    split_model: Model,
    dense_model: Model,
    split_solution: SolutionResult,
    dense_solution: SolutionResult,
    regime: RegimeName,
    age: int,
) -> None:
    """At every feasible node of a split regime both layouts choose the same actions.

    The dense layout reads the income state the split regime lacks at its first node.
    """
    period = age - START_AGE
    values = split_solution.value_array(
        step=period, regime=regime, use_categorical_codes=True
    )
    states = _grid_nodes(values)
    feasible = np.isfinite(values.to_numpy().ravel())
    states = {name: value[feasible] for name, value in states.items()}
    n_nodes = int(feasible.sum())
    dense_values = dense_solution.value_array(
        step=period, regime=SPLIT_TO_DENSE[regime], use_categorical_codes=True
    )
    dense_states = {
        **states,
        **{
            name: jnp.full(n_nodes, dense_values.indexes[name][0])
            for name in INCOME_STATES
            if name not in states
        },
    }
    split_actions = split_model.lookup_policy(
        params={},
        solution=split_solution,
        period=period,
        regime_name=regime,
        states=states,
        use_categorical_codes=True,
    ).actions
    dense_actions = dense_model.lookup_policy(
        params={},
        solution=dense_solution,
        period=period,
        regime_name=SPLIT_TO_DENSE[regime],
        states=dense_states,
        use_categorical_codes=True,
    ).actions
    assert split_actions is not None
    assert dense_actions is not None
    assert {
        name: np.asarray(value).tolist() for name, value in dense_actions.items()
    } == {name: np.asarray(value).tolist() for name, value in split_actions.items()}


@pytest.mark.parametrize("column", DISCRETE_PANEL_COLUMNS)
def test_simulated_discrete_paths_are_identical(
    *, simulated_panels: tuple[pd.DataFrame, pd.DataFrame], column: str
) -> None:
    """With the same population and seed both layouts make the same choices.

    Random draws are addressed by state or shock name, agent row and period, not
    by regime, so both layouts draw the same innovations and the same deaths. The
    row that enters `dead` carries no action in either layout.
    """
    split_panel, dense_panel = simulated_panels
    assert (
        dense_panel[column].fillna(-1).tolist()
        == split_panel[column].fillna(-1).tolist()
    )


@pytest.mark.parametrize("column", CONTINUOUS_PANEL_COLUMNS)
def test_simulated_continuous_paths_agree(
    *, simulated_panels: tuple[pd.DataFrame, pd.DataFrame], column: str
) -> None:
    """The continuous states and the value agree up to rounding along the paths.

    An income state is compared where the split regime carries it.
    """
    split_panel, dense_panel = simulated_panels
    carried = split_panel[column].notna()
    assert carried.any()
    reference = split_panel.loc[carried, column].to_numpy()
    other = dense_panel.loc[carried, column].to_numpy()
    assert _count_outside_tolerance(reference=reference, other=other) == 0, (
        _describe_errors(reference=reference, other=other)
    )


@pytest.fixture(scope="module")
def simulated_panels(
    *,
    split_model: Model,
    dense_model: Model,
    split_solution: SolutionResult,
    dense_solution: SolutionResult,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return both simulated panels, the split one in the dense regime names."""
    split_panel = split_model.simulate(
        params={},
        initial_conditions=split.create_initial_conditions(
            grids=GRIDS,
            n_agents=N_AGENTS,
            seed=POPULATION_SEED,
            start_age=START_AGE,
        ),
        solution=split_solution,
        log_level="off",
        seed=SIMULATION_SEED,
    ).to_dataframe(use_categorical_codes=True)
    dense_panel = dense_model.simulate(
        params={},
        initial_conditions=dense.create_initial_conditions(
            grids=GRIDS,
            n_agents=N_AGENTS,
            seed=POPULATION_SEED,
            start_age=START_AGE,
            retirement_age=RETIREMENT_AGE,
        ),
        solution=dense_solution,
        log_level="off",
        seed=SIMULATION_SEED,
    ).to_dataframe(use_categorical_codes=True)
    split_panel = split_panel.assign(
        regime_name=split_panel["regime_name"].astype(str).map(SPLIT_TO_DENSE)
    )
    dense_panel = dense_panel.assign(regime_name=dense_panel["regime_name"].astype(str))
    return split_panel, dense_panel


def _restricted_values(
    *,
    split_solution: SolutionResult,
    dense_solution: SolutionResult,
    regime: RegimeName,
    split_age: int,
    dense_age: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a split value array and the dense values on the same cells.

    The dense array keeps the income state the split regime lacks, at all of its
    nodes; the split values are broadcast along it.
    """
    split_values = split_solution.value_array(
        step=split_age - START_AGE, regime=regime, use_categorical_codes=True
    )
    dense_values = dense_solution.value_array(
        step=dense_age - START_AGE,
        regime=SPLIT_TO_DENSE[regime],
        use_categorical_codes=True,
    )
    split_values, dense_values = xr.align(split_values, dense_values, join="exact")
    split_values, dense_values = xr.broadcast(split_values, dense_values)
    return (
        split_values.to_numpy(),
        dense_values.transpose(*split_values.dims).to_numpy(),
    )


def _count_outside_tolerance(*, reference: np.ndarray, other: np.ndarray) -> int:
    """Count the cells where `|other - reference| > ATOL + RTOL * |reference|`.

    Two cells at minus infinity, with no feasible choice, agree.
    """
    both_infeasible = np.isneginf(reference) & np.isneginf(other)
    with np.errstate(invalid="ignore"):
        within = np.abs(other - reference) <= ATOL + RTOL * np.abs(reference)
    return int((~(within | both_infeasible)).sum())


def _describe_errors(*, reference: np.ndarray, other: np.ndarray) -> str:
    finite = np.isfinite(reference) & np.isfinite(other)
    error = np.abs(other[finite] - reference[finite])
    return (
        f"{_count_outside_tolerance(reference=reference, other=other)} of "
        f"{reference.size} cells outside tolerance; "
        f"{int((np.isfinite(reference) != np.isfinite(other)).sum())} cells finite "
        f"in one layout only; max abs error {np.max(error, initial=0.0)!r}, "
        f"max relative error "
        f"{np.max(error / np.abs(reference[finite]), initial=0.0)!r}"
    )


def _grid_nodes(values: xr.DataArray) -> dict[str, jax.Array]:
    """Return one row per grid node of a value array with categorical codes."""
    names = [name for name in values.dims if name != "member"]
    mesh = np.meshgrid(*(values.indexes[name] for name in names), indexing="ij")
    return {
        str(name): jnp.asarray(axis.ravel())
        for name, axis in zip(names, mesh, strict=True)
    }


@pytest.mark.parametrize(
    ("rate_increase", "earnings_elasticity"),
    [(0.0, 1.0), (0.0015, 1.0112), (0.0025, 1.0179), (0.0035, 1.0240)],
)
def test_rate_feedback_scales_with_the_rate_increase(
    *, rate_increase: float, earnings_elasticity: float
) -> None:
    policy = primitives.create_policy(
        primitives.Calibration(rate_increase=rate_increase)
    )
    assert policy.earnings_elasticity == pytest.approx(earnings_elasticity, abs=1e-4)


def test_constant_rates_carry_no_feedback() -> None:
    policy = primitives.create_policy(primitives.Calibration(rate_increase=0.0))
    assert policy.spread_elasticity == 0.0
    assert policy.earnings_elasticity == 1.0
    assert policy.price_elasticity == 0.48
