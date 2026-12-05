"""Construction spec for the DS-2024 Application 2 housing NEGM model.

The Dobrescu-Shanker (2024) §2.2 housing model maps onto pylcm's nested-EGM
solver: a liquid consumption-savings margin the Euler equation inverts on
(the inner DC-EGM), plus an illiquid housing margin with a proportional
transaction cost the inner Euler cannot invert (the outer durable search). The
discrete adjust/keep choice `d ∈ {0, 1}` is the NEGM dual-core contract — the
solver builds a keeper kernel (housing held, `H' = H`) and an adjuster kernel
(housing swept over the outer grid, paying `(1 + τ)·H'`) from one regime, so it
is *not* a user-declared discrete action.

These checks build the model at a tiny grid and assert structure only — no
`.solve()` runs here. The 2-D-continuous + AR1-process NEGM solve OOMs a small
box, so the solve/accuracy/timing sweep is a separate gpu-01 job. The ground
truth for the NEGM mapping is `validate_negm_regime`, which the `Model`
constructor runs on every NEGM regime at build: if the housing margin were
Euler-coupled in a way NEGM forbids, building the model would raise
`ModelInitializationError`. A model that builds therefore *is* an accepted NEGM
model.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from lcm import (
    ExecutionConfig,
    Model,
)
from lcm.consumption_savings_regime import (
    NestedConsumptionSavingsRegime,
    outer_unchanged,
)
from lcm.exceptions import ModelInitializationError
from lcm.solvers import DCEGM, NEGM
from tests.conftest import EXACT_KERNEL_SKIP_REASON, X64_ENABLED
from tests.test_models import ds_app2_housing

# The closed-form cost comparisons are float-eps-limited at the active precision.
_COST_ATOL = 1e-12 if X64_ENABLED else 1e-5
_COST_RTOL = 1e-12 if X64_ENABLED else 1e-5


@pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)
def test_model_builds_at_small_grid_without_solving() -> None:
    """The DS App.2 housing model builds at a tiny grid as a valid `Model`.

    Building the model runs the full regime-processing pipeline, including the
    NEGM contract validator. A returned `Model` instance means the housing
    margin fits the NEGM nesting contract — no solve is attempted.
    """
    model = ds_app2_housing.build_model(n_grid=5, n_periods=4)
    assert isinstance(model, Model)


@pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)
def test_negm_contract_accepts_the_housing_regimes() -> None:
    """`validate_negm_regime` accepts the working and retired NEGM regimes.

    The `Model` constructor runs `validate_negm_regime` on each NEGM regime; a
    successful build is the validator's acceptance. The working and retired
    regimes both carry an `NEGM` solver whose inner is a `DCEGM` on liquid
    assets, so both are checked.
    """
    model = ds_app2_housing.build_model(n_grid=5, n_periods=4)
    working = model.user_regimes["working"]
    assert isinstance(working, NestedConsumptionSavingsRegime)
    working_solver = working.solver
    retired_solver = model.user_regimes["retired"].solver
    assert isinstance(working_solver, NEGM)
    assert isinstance(retired_solver, NEGM)
    assert isinstance(working_solver.inner, DCEGM)
    assert working.liquid.state == "liquid"
    assert working.outer_continuous.action == "housing_investment"


@pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)
def test_expected_regimes_states_and_actions_are_present() -> None:
    """The model carries the working/retired/dead regimes with their variables.

    - liquid assets `liquid` and housing `housing` are the two continuous
      states of both non-terminal regimes,
    - the AR1 wage `wage` is a process state of the working regime (it drops at
      retirement),
    - consumption and the housing-investment outer action are the continuous
      actions of the working regime,
    - the terminal `dead` regime carries the two continuous states the bequest
      reads.
    """
    model = ds_app2_housing.build_model(n_grid=5, n_periods=4)
    assert set(model.regime_names_to_ids) == {"working", "retired", "dead"}

    working = model.user_regimes["working"]
    assert {"liquid", "housing", "wage"} <= set(working.states)
    assert {"consumption", "housing_investment"} <= set(working.actions)

    retired = model.user_regimes["retired"]
    assert {"liquid", "housing"} <= set(retired.states)
    assert "wage" not in retired.states

    dead = model.user_regimes["dead"]
    assert model.graph.laws["dead"].terminal
    assert {"liquid", "housing"} <= set(dead.states)


@pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)
def test_keeper_and_adjuster_are_solver_internal_not_user_actions() -> None:
    """The adjust/keep choice is the NEGM dual core, not a discrete action.

    NEGM builds the keeper (`H' = H`) and adjuster (`H'` chosen, paying the
    transaction cost) from a single regime, so the model declares no `adjust`
    discrete action — the dual core lives inside the solver.
    """
    model = ds_app2_housing.build_model(n_grid=5, n_periods=4)
    working = model.user_regimes["working"]
    assert isinstance(working, NestedConsumptionSavingsRegime)
    assert "adjust" not in working.actions
    solver = working.solver
    assert isinstance(solver, NEGM)
    assert working.outer_continuous.no_adjustment == outer_unchanged


def test_build_params_threads_the_transaction_cost() -> None:
    """`build_params(tau=...)` places the transaction cost on the housing law.

    The proportional transaction cost `τ` is the durable-margin friction; it
    enters the housing-cost function, so the params template carries it where
    that function reads it.
    """
    params_low = ds_app2_housing.build_params(tau=0.05)
    params_high = ds_app2_housing.build_params(tau=0.12)
    cost_fn = ds_app2_housing.HOUSING_COST_FUNCTION_NAME
    assert isinstance(params_low["working"], dict)
    low_cost = params_low["working"][cost_fn]
    assert isinstance(low_cost, dict)
    assert low_cost["tau"] == 0.05
    assert isinstance(params_high["working"], dict)
    high_cost = params_high["working"][cost_fn]
    assert isinstance(high_cost, dict)
    assert high_cost["tau"] == 0.12


def test_keeping_the_house_is_free() -> None:
    """Holding the house (`H' = H`) incurs no transaction cost.

    The keep branch of the DS adjust/keep choice pays nothing — the NEGM keeper
    kernel relies on this (its `credited(H, H) = 0` invariant), and the (S, s)
    inaction band is defined by the region where keeping for free dominates.
    """
    cost = ds_app2_housing.housing_cost(
        housing=jnp.asarray(4.0),
        new_housing=jnp.asarray(4.0),
        return_housing=0.03,
        tau=0.07,
    )
    np.testing.assert_allclose(float(cost), 0.0, atol=_COST_ATOL)


@pytest.mark.parametrize("new_housing", [6.0, 2.5])
def test_adjusting_pays_the_eq12_round_trip_cost(new_housing: float) -> None:
    """Adjusting the house pays the DS eq. 12 round-trip cost.

    The adjuster sells the whole old house at `(1 + r_H)·H` and rebuys the whole
    new house at `(1 + τ)·H'`, so the net liquid cost is
    `(1 + τ)·H' - (1 + r_H)·H` for any `H' ≠ H` — both when trading up and when
    trading down (the full stock turns over, not just the traded difference).
    """
    housing, tau, return_housing = 4.0, 0.07, 0.03
    cost = ds_app2_housing.housing_cost(
        housing=jnp.asarray(housing),
        new_housing=jnp.asarray(new_housing),
        return_housing=return_housing,
        tau=tau,
    )
    expected = (1.0 + tau) * new_housing - (1.0 + return_housing) * housing
    np.testing.assert_allclose(float(cost), expected, rtol=_COST_RTOL)


def test_round_trip_cost_creates_an_inaction_wedge() -> None:
    """Any adjustment jumps the cost discretely above the free keep.

    The round-trip cost charges the proportional `τ` on the *whole* new stock, so
    moving to a house infinitesimally larger than `H` costs about `τ·H` — a
    discrete jump from the zero cost of keeping. That wedge is what produces the
    DS (S, s) inaction band, unlike a net-investment cost (proportional to the
    small traded amount), which vanishes near the no-trade point.
    """
    housing, tau = 4.0, 0.07
    keep = ds_app2_housing.housing_cost(
        housing=jnp.asarray(housing),
        new_housing=jnp.asarray(housing),
        return_housing=0.0,
        tau=tau,
    )
    nudge = ds_app2_housing.housing_cost(
        housing=jnp.asarray(housing),
        new_housing=jnp.asarray(housing + 1e-6),
        return_housing=0.0,
        tau=tau,
    )
    assert float(keep) == 0.0
    # The wedge is ~τ·H, far above any net-investment cost on a 1e-6 trade.
    assert float(nudge) > 0.9 * tau * housing


@pytest.mark.requires(device="gpu")
@pytest.mark.coverage(backends=("gpu-small", "gpu-large"), precisions="representative")
def test_reduced_housing_model_solves_on_gpu() -> None:
    """A reduced DS App.2 model exercises the nested solve on every pull request.

    The small grids preserve the liquid-inner / housing-outer route while the
    full lifecycle keeps the model's fixed working, retirement, and terminal
    transition ages aligned with its active regimes.
    """
    model = ds_app2_housing.build_model(n_grid=12, n_periods=51)
    params = ds_app2_housing.build_params(tau=0.05)
    solution = model.solve(params=params, log_level="debug").values
    working = np.asarray(solution[0]["working"])
    assert working.size > 0
    assert np.all(np.isfinite(working))


@pytest.mark.requires(device="gpu")
@pytest.mark.coverage(backends=("gpu-small", "gpu-large"), precisions="both")
@pytest.mark.isolation(process="fresh")
@pytest.mark.ci(tier="nightly")
def test_production_housing_model_solves_on_gpu() -> None:
    """The production DS App.2 grid remains available to nightly and full runs."""
    model = ds_app2_housing.build_model(n_grid=250)
    params = ds_app2_housing.build_params(tau=0.05)
    solution = model.solve(params=params, log_level="debug").values
    assert solution[0]["working"] is not None


@pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)
@pytest.mark.parametrize("cell_width", [1, 4])
def test_cell_width_reaches_the_models_execution_plan(cell_width: int) -> None:
    """Housing state-cell widths belong to the model's execution plan."""
    model = ds_app2_housing.build_model(
        n_grid=5,
        n_periods=4,
        execution_config=ExecutionConfig(axis_widths={"cell": cell_width}),
    )
    assert dict(model._execution.axis_widths) == {"cell": cell_width}


def test_euler_coupled_housing_law_would_be_rejected() -> None:
    """An Euler-coupled housing law trips the NEGM contract, as a guardrail.

    If the outer housing post-decision fed the inner liquid Euler-state
    transition, the inner Euler inversion would depend on the housing choice —
    the DS pension coupling NEGM forbids. The validator must reject such a
    variant with the 2-D-EGM pointer, confirming the accepted model is not
    accepted by accident.
    """
    with pytest.raises(ModelInitializationError, match="2-D EGM foundation"):
        ds_app2_housing.build_model(n_grid=5, n_periods=4, _euler_couple_housing=True)
