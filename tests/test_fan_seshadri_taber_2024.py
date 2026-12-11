"""The split and the dense layout of Fan, Seshadri and Taber (2024) agree.

The split layout gives each stage of the claim history its own regime; the dense
layout keeps the history as a `claim_status` state of one regime. Both declare the
same primitives, so the dense values restricted to a split regime's cells, the
optimal choices there and the simulated panel must be the same.

The fixture is small: agents enter at 58, so the four years before the claim age,
the claim window from 62 to 79 and the final year at 80 are all solved; every grid
has two nodes and there are four types. Values and continuous paths are compared
element-wise with `|dense - split| <= 1e-12 + 1e-10 * |split|` at float64. Values
near the pole of the bequest utility are of order 1e25, where one rounding step is
about 1e9, so the relative term is the one that binds there. Choices, discrete
states and the regime are compared exactly.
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
from lcm_examples.fan_seshadri_taber_2024 import (
    Calibration,
    ClaimDecision,
    ClaimStatus,
    Grids,
    create_dense_model,
    create_split_model,
    dense,
    split,
)
from tests.conftest import X64_ENABLED

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not X64_ENABLED, reason="tolerances are stated at float64"),
]

FIRST_AGE = 58
CALIBRATION = Calibration(
    leisure_quadrature_nodes=2,
    human_capital_quadrature_nodes=2,
    type_quadrature_nodes=2,
    spouse_quadrature_nodes=2,
)
GRIDS = Grids(
    asset_points=2,
    human_capital_base_points=2,
    human_capital_investment_points=2,
    aime_points=2,
    annual_benefit_points=2,
    investment_points=2,
    saving_share_points=2,
)
N_AGENTS = 512
POPULATION_SEED = 71411
SIMULATION_SEED = 71412
ATOL = 1e-12
RTOL = 1e-10

SPLIT_TO_DENSE: dict[RegimeName, tuple[RegimeName, int]] = {
    "before62": ("alive", int(ClaimStatus.not_claimed)),
    "unclaimed": ("alive", int(ClaimStatus.not_claimed)),
    "claimed": ("alive", int(ClaimStatus.claimed)),
    "terminal_unclaimed": ("final_year", int(ClaimStatus.not_claimed)),
    "terminal_claimed": ("final_year", int(ClaimStatus.claimed)),
}
SPLIT_AGES: dict[RegimeName, range] = {
    "before62": range(FIRST_AGE, 62),
    "unclaimed": range(62, 80),
    "claimed": range(63, 80),
    "terminal_unclaimed": range(80, 81),
    "terminal_claimed": range(80, 81),
}
SPLIT_NODES = [(regime, age) for regime, ages in SPLIT_AGES.items() for age in ages]
PENSION_STATES = frozenset({"aime_monthly_dollars", "annual_ss_benefit"})
DISCRETE_PANEL_COLUMNS = (
    "agent_id",
    "period",
    "age",
    "regime_name",
    "claim_status",
    "family_status",
    "heterogeneity_type",
    "spouse_income_node",
    "leisure",
    "investment",
    "saving_share",
    "claim_decision",
)
CONTINUOUS_PANEL_COLUMNS = (
    "value",
    "assets",
    "human_capital_base",
    "human_capital_investment_component",
    "human_capital_innovation",
    "leisure_shock",
    "aime_monthly_dollars",
    "annual_ss_benefit",
)


@pytest.fixture(scope="module")
def split_model() -> Model:
    return create_split_model(calibration=CALIBRATION, grids=GRIDS, first_age=FIRST_AGE)


@pytest.fixture(scope="module")
def dense_model() -> Model:
    return create_dense_model(calibration=CALIBRATION, grids=GRIDS, first_age=FIRST_AGE)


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
        claim_status=SPLIT_TO_DENSE[regime][1],
        age=age,
    )
    assert _count_outside_tolerance(reference=split_values, other=dense_values) == 0, (
        _describe_errors(reference=split_values, other=dense_values)
    )


def test_value_comparison_detects_the_wrong_claim_status(
    *, split_solution: SolutionResult, dense_solution: SolutionResult
) -> None:
    """Compared against the claimed cells, the unclaimed values at 70 disagree."""
    split_values, dense_values = _restricted_values(
        split_solution=split_solution,
        dense_solution=dense_solution,
        regime="unclaimed",
        claim_status=int(ClaimStatus.claimed),
        age=70,
    )
    assert _count_outside_tolerance(reference=split_values, other=dense_values) > 0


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
    """At every node of a split regime both layouts choose the same actions.

    Where the split regime has no claim decision, the dense layout does not apply.
    The dense layout reads the pension state the split regime lacks at zero.
    """
    period = age - FIRST_AGE
    states = _grid_nodes(
        split_solution.value_array(
            step=period, regime=regime, use_categorical_codes=True
        )
    )
    n_nodes = len(states["assets"])
    dense_regime, claim_status = SPLIT_TO_DENSE[regime]
    dense_states = {
        **states,
        **{name: jnp.zeros(n_nodes) for name in PENSION_STATES - set(states)},
        "claim_status": jnp.full(n_nodes, claim_status),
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
        regime_name=dense_regime,
        states=dense_states,
        use_categorical_codes=True,
    ).actions
    assert split_actions is not None
    assert dense_actions is not None
    expected = {
        "claim_decision": [int(ClaimDecision.do_not_apply)] * n_nodes,
        **{name: np.asarray(value).tolist() for name, value in split_actions.items()},
    }
    assert {
        name: np.asarray(value).tolist() for name, value in dense_actions.items()
    } == expected


@pytest.mark.parametrize("column", DISCRETE_PANEL_COLUMNS)
def test_simulated_discrete_paths_are_identical(
    *, simulated_panels: tuple[pd.DataFrame, pd.DataFrame], column: str
) -> None:
    """With the same population and seed both layouts make the same choices.

    Random draws are addressed by state or shock name, agent row and period, not
    by regime, so both layouts draw the same innovations, and the discrete states
    and the grid actions follow the same paths.
    """
    split_panel, dense_panel = simulated_panels
    assert dense_panel[column].tolist() == split_panel[column].tolist()


@pytest.mark.parametrize("column", CONTINUOUS_PANEL_COLUMNS)
def test_simulated_continuous_paths_agree(
    *, simulated_panels: tuple[pd.DataFrame, pd.DataFrame], column: str
) -> None:
    """The continuous states and the value agree up to rounding along the paths.

    They are not bitwise equal: the dense layout computes them in a different
    compiled program, and a few cells differ in the last bits. A pension state
    is compared where the split regime carries it.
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
            calibration=CALIBRATION,
            n_agents=N_AGENTS,
            seed=POPULATION_SEED,
            first_age=FIRST_AGE,
        ),
        solution=split_solution,
        log_level="off",
        seed=SIMULATION_SEED,
    ).to_dataframe(use_categorical_codes=True)
    dense_panel = dense_model.simulate(
        params={},
        initial_conditions=dense.create_initial_conditions(
            calibration=CALIBRATION,
            n_agents=N_AGENTS,
            seed=POPULATION_SEED,
            first_age=FIRST_AGE,
        ),
        solution=dense_solution,
        log_level="off",
        seed=SIMULATION_SEED,
    ).to_dataframe(use_categorical_codes=True)
    split_regimes = split_panel["regime_name"].astype(str)
    split_panel = split_panel.assign(
        regime_name=split_regimes.map({k: v[0] for k, v in SPLIT_TO_DENSE.items()}),
        claim_status=split_regimes.map({k: v[1] for k, v in SPLIT_TO_DENSE.items()}),
        claim_decision=split_panel["claim_decision"].fillna(
            int(ClaimDecision.do_not_apply)
        ),
    )
    dense_panel = dense_panel.assign(regime_name=dense_panel["regime_name"].astype(str))
    return split_panel, dense_panel


def _restricted_values(
    *,
    split_solution: SolutionResult,
    dense_solution: SolutionResult,
    regime: RegimeName,
    claim_status: int,
    age: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a split value array and the dense values on the same cells.

    The dense array keeps the pension state the split regime lacks, at all of its
    nodes; the split values are broadcast along it.
    """
    period = age - FIRST_AGE
    split_values = split_solution.value_array(
        step=period, regime=regime, use_categorical_codes=True
    )
    dense_values = dense_solution.value_array(
        step=period, regime=SPLIT_TO_DENSE[regime][0], use_categorical_codes=True
    ).sel(claim_status=claim_status, drop=True)
    split_values, dense_values = xr.align(split_values, dense_values, join="exact")
    split_values, dense_values = xr.broadcast(split_values, dense_values)
    return (
        split_values.to_numpy(),
        dense_values.transpose(*split_values.dims).to_numpy(),
    )


def _count_outside_tolerance(*, reference: np.ndarray, other: np.ndarray) -> int:
    """Count the cells where `|other - reference| > ATOL + RTOL * |reference|`."""
    within = np.abs(other - reference) <= ATOL + RTOL * np.abs(reference)
    return int((~within).sum())


def _describe_errors(*, reference: np.ndarray, other: np.ndarray) -> str:
    error = np.abs(other - reference)
    return (
        f"{_count_outside_tolerance(reference=reference, other=other)} of "
        f"{error.size} cells outside tolerance; max abs error {np.nanmax(error)!r}, "
        f"max relative error {np.nanmax(error / np.abs(reference))!r}"
    )


def _grid_nodes(values: xr.DataArray) -> dict[str, jax.Array]:
    """Return one row per grid node of a value array with categorical codes."""
    names = [name for name in values.dims if name != "member"]
    mesh = np.meshgrid(*(values.indexes[name] for name in names), indexing="ij")
    return {
        str(name): jnp.asarray(axis.ravel())
        for name, axis in zip(names, mesh, strict=True)
    }


def test_split_model_refuses_an_entry_age_without_a_year_before_claiming() -> None:
    with pytest.raises(ValueError, match=r"first_age must be below 61"):
        create_split_model(first_age=61)
