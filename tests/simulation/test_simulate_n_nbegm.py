"""Forward simulation of an N-NB-EGM model.

The solve publishes the no-adjustment candidate's inner policy, and the
simulate phase re-optimizes both margins by grid argmax against the solved
value arrays. These tests drive the smooth two-asset toy end to end and assert
that the durable margin is genuinely re-optimized and that the inner choice
stays inside the budget the solve enforces intrinsically.
"""

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from lcm import (
    IrregSpacedGrid,
    LinSpacedGrid,
    LiquidMargin,
    Model,
    affine_breakpoint,
    piecewise_affine,
    post_decision_lower_bound,
)
from lcm.exceptions import NoFeasibleActionError
from lcm.solver_api import SIMULATION_POLICY, SolutionResult
from lcm.typing import ContinuousAction, ContinuousState, FloatND, UserParams
from tests.conftest import X64_ENABLED
from tests.test_models import n_nbegm_toy as toy
from tests.test_models.n_nbegm_toy import RegimeId

_PARAMS = {"discount_factor": 0.95}


def _alive_dataframe() -> pd.DataFrame:
    """Solve and simulate the smooth two-asset toy, returning the alive rows.

    Agents start spread across the liquid and durable grids so both the
    no-adjustment candidate and the adjuster sweep can win somewhere.
    """
    n_agents = 4
    initial_conditions = {
        "wealth": jnp.array([2.0, 8.0, 15.0, 28.0]),
        "illiquid": jnp.array([0.0, 5.0, 12.0, 20.0]),
        "age": jnp.full(n_agents, 20.0),
        "regime_id": jnp.full(n_agents, RegimeId.alive, dtype=jnp.int32),
    }
    result = toy.build_model(variant="n_nbegm", n_periods=3).simulate(
        params=_PARAMS,
        initial_conditions=initial_conditions,
        log_level="debug",
        seed=7,
    )
    return result.to_dataframe().query("regime_name == 'alive'")


def test_the_durable_margin_is_re_optimized_in_simulation() -> None:
    """Some agent moves the durable stock rather than holding it.

    The solve publishes the no-adjustment candidate's policy, so a simulation
    that read it without re-optimizing the outer margin would leave every
    agent's durable investment at zero.
    """
    investment = _alive_dataframe()["illiquid_investment"].to_numpy()
    assert np.any(np.abs(investment) > 1e-9)


def test_simulated_consumption_stays_inside_the_inner_budget() -> None:
    """Consumption never exceeds liquid resources less the borrowing limit.

    The inner solve enforces the limit through the Euler inversion, so the
    simulate-phase grid argmax needs it as an explicit mask; an unmasked argmax
    would let a poor agent pick consumption from the far end of the grid.
    """
    df = _alive_dataframe()
    illiquid = df["illiquid"].to_numpy()
    resources = np.asarray(
        toy.resources(
            wealth=jnp.asarray(df["wealth"].to_numpy()),
            illiquid=jnp.asarray(illiquid),
            new_illiquid=jnp.asarray(illiquid + df["illiquid_investment"].to_numpy()),
        )
    )
    borrowing_limit = toy.SAVINGS_FLOOR
    consumption = df["consumption"].to_numpy()
    assert np.all(consumption <= resources - borrowing_limit + 1e-9)


def test_simulated_consumption_is_strictly_positive() -> None:
    """Every simulated choice lies where the CRRA flow is defined."""
    assert np.all(_alive_dataframe()["consumption"].to_numpy() > 0.0)


def _solve_and_simulate_with_outer_action_points(
    points: tuple[float, ...],
) -> tuple[SolutionResult, pd.DataFrame]:
    """Return the solved policy-bearing model and its alive simulation rows."""
    model = toy.build_model(
        variant="n_nbegm",
        n_periods=2,
        illiquid_investment_grid=IrregSpacedGrid(points=np.array(points)),
    )
    solution = model.solve(
        params=_PARAMS,
        log_level="debug",
    )
    policies = solution.replay_artifacts.project(SIMULATION_POLICY)
    assert "alive" in policies[0], (
        "NNBEGM did not publish the keeper-plus-adjuster replay payload; "
        "simulation would re-optimize a foreign action-grid candidate set."
    )
    initial_conditions = {
        "wealth": jnp.array([4.0, 8.0, 15.0, 24.0]),
        "illiquid": jnp.array([0.0, 4.0, 12.0, 20.0]),
        "age": jnp.full(4, 20.0),
        "regime_id": jnp.full(4, RegimeId.alive, dtype=jnp.int32),
    }
    result = model.simulate(
        params=_PARAMS,
        initial_conditions=initial_conditions,
        solution=solution,
        log_level="debug",
        seed=19,
    )
    return solution, result.to_dataframe().query(
        "regime_name == 'alive' and period == 0"
    ).sort_index()


def test_simulation_replays_the_nnbegm_candidate_when_the_action_grid_changes() -> None:
    """A simulate-only outer-grid refinement cannot change the solved candidates.

    The narrow grid contains the review witness's 0.01 point; the refined grid
    inserts the foreign 5.0 point that baseline simulation can select. Neither
    grid is NNBEGM's candidate set: the solve ranks the state-specific keeper plus
    ``OUTER_GRID``. The replay must therefore be identical under both grids, and
    every emitted post-decision durable stock must be one of those solve candidates.
    """
    narrow_solution, narrow = _solve_and_simulate_with_outer_action_points(
        (-20.0, 0.01, 20.0)
    )
    wide_solution, wide = _solve_and_simulate_with_outer_action_points(
        (-20.0, 0.01, 5.0, 20.0)
    )

    np.testing.assert_array_equal(
        np.asarray(narrow_solution.values[0]["alive"]),
        np.asarray(wide_solution.values[0]["alive"]),
    )
    for column in ("illiquid_investment", "consumption", "value"):
        np.testing.assert_allclose(
            narrow[column].to_numpy(),
            wide[column].to_numpy(),
            rtol=2e-6,
            atol=2e-6,
            err_msg=column,
        )

    outer_nodes = np.asarray(toy.OUTER_GRID.to_jax())
    illiquid = narrow["illiquid"].to_numpy(dtype=float)
    targets = illiquid + narrow["illiquid_investment"].to_numpy(dtype=float)
    for target, current_illiquid in zip(targets, illiquid, strict=True):
        is_keeper = np.isclose(target, current_illiquid, rtol=2e-6, atol=2e-6)
        is_adjuster = np.any(np.isclose(target, outer_nodes, rtol=2e-6, atol=2e-6))
        assert is_keeper or is_adjuster, (
            f"simulation emitted foreign outer target {target}; "
            f"keeper={current_illiquid}, outer_grid={outer_nodes}"
        )


def _constant_bequest() -> FloatND:
    """A terminal value that no choice can change."""
    return jnp.asarray(-0.7)


def _constant_bequest_over_states(
    *, wealth: ContinuousState, illiquid: ContinuousState
) -> FloatND:
    """The same constant for a terminal regime that carries both stocks."""
    return -0.7 + 0.0 * (wealth + illiquid)


def _resources_with_expensive_durable(
    *,
    wealth: ContinuousState,
    illiquid: ContinuousState,
    new_illiquid: ContinuousAction,
) -> FloatND:
    """Resources when one unit of the durable costs 200 units of the liquid asset."""
    return wealth + 5.0 - 200.0 * (new_illiquid - illiquid)


def _resources_convex_in_durable(
    *,
    wealth: ContinuousState,
    illiquid: ContinuousState,
    new_illiquid: ContinuousAction,
) -> FloatND:
    """Resources that are slightly curved between two nodes of the durable."""
    return wealth + 5.0 - (new_illiquid - illiquid) + 0.01 * illiquid**2


@piecewise_affine(
    output="income_and_wealth",
    variable="wealth",
    breakpoints=(affine_breakpoint(threshold="cutoff", kind="continuous_kink"),),
)
def _income_and_wealth_with_floor(*, wealth: ContinuousState, cutoff: float) -> FloatND:
    """A consumption floor: wealth below the cutoff does not raise resources."""
    return jnp.maximum(wealth - cutoff, 0.0) + 3.0


def _resources_with_floor(
    *,
    income_and_wealth: FloatND,
    illiquid: ContinuousState,
    new_illiquid: ContinuousAction,
) -> FloatND:
    return income_and_wealth - (new_illiquid - illiquid)


def _first_period_choices(
    *,
    model: Model,
    wealth: np.ndarray,
    illiquid: np.ndarray,
    params: UserParams = _PARAMS,
) -> pd.DataFrame:
    n_agents = len(wealth)
    result = model.simulate(
        params=params,
        initial_conditions={
            "wealth": jnp.asarray(wealth),
            "illiquid": jnp.asarray(illiquid),
            "age": jnp.full(n_agents, 20.0),
            "regime_id": jnp.full(n_agents, RegimeId.alive, dtype=jnp.int32),
        },
        log_level="debug",
        seed=1,
    )
    return result.to_dataframe().query("period == 0").sort_index()


@pytest.mark.parametrize("terminal_has_states", [False, True])
@pytest.mark.parametrize("durable_price", [1.0, 200.0])
def test_agents_at_the_borrowing_limit_consume_all_their_resources(
    *,
    terminal_has_states: bool,
    durable_price: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agents who value nothing after today sell the durable and save nothing.

    The published consumption is read between grid nodes, so it reaches
    resources only up to rounding. No agent may lose its best choice to that
    rounding, and no agent may consume more than its resources. Simulation keeps
    consumption a few units of rounding below resources: the upper bound is exact,
    and the comparison with the known best choice needs a tolerance.
    """
    if durable_price != 1.0:
        monkeypatch.setattr(toy, "resources", _resources_with_expensive_durable)
    n_agents = 2000
    wealth = np.linspace(0.0, 25.0, n_agents)
    illiquid = np.linspace(0.0, 15.0, n_agents)[::-1].copy()

    choices = _first_period_choices(
        model=toy.build_model(
            variant="n_nbegm",
            n_periods=2,
            terminal_has_states=terminal_has_states,
            terminal_utility_function=(
                _constant_bequest_over_states
                if terminal_has_states
                else _constant_bequest
            ),
        ),
        wealth=wealth,
        illiquid=illiquid,
    )

    consumption = jnp.asarray(choices["consumption"].to_numpy())
    investment = jnp.asarray(choices["illiquid_investment"].to_numpy())
    assert bool(jnp.all(jnp.isfinite(consumption) & jnp.isfinite(investment)))
    held = jnp.asarray(illiquid)
    resources = toy.resources(
        wealth=jnp.asarray(wealth),
        illiquid=held,
        new_illiquid=toy.new_illiquid(illiquid=held, illiquid_investment=investment),
    )
    assert bool(jnp.all(consumption <= resources))
    is_fp32 = consumption.dtype == jnp.float32
    np.testing.assert_allclose(
        np.asarray(consumption),
        wealth + 5.0 + durable_price * illiquid,
        rtol=2e-5 if is_fp32 else 1e-12,
    )


@pytest.mark.parametrize("limit", [-2.7, 0.1, 1.3])
def test_a_declared_borrowing_limit_that_binds_leaves_no_agent_without_a_choice(
    *, limit: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The declared bound reads `resources - consumption >= limit`.

    For a limit other than zero this rounds differently from
    `consumption <= resources - limit`; the simulated choice satisfies both.
    """
    monkeypatch.setattr(
        toy, "SAVINGS_GRID", LinSpacedGrid(start=limit, stop=35.0, n_points=60)
    )
    margin = LiquidMargin(
        state="wealth",
        action="consumption",
        resources="resources",
        post_decision_state="liquid_savings",
    )
    n_agents = 2000
    wealth = np.linspace(0.0, 25.0, n_agents)
    illiquid = np.linspace(0.0, 15.0, n_agents)[::-1].copy()

    choices = _first_period_choices(
        model=toy.build_model(
            variant="n_nbegm",
            n_periods=2,
            terminal_has_states=False,
            terminal_utility_function=_constant_bequest,
            constraints={
                "borrowing_limit": post_decision_lower_bound(margin=margin, lower=limit)
            },
        ),
        wealth=wealth,
        illiquid=illiquid,
    )

    consumption = choices["consumption"].to_numpy()
    np.testing.assert_allclose(
        consumption,
        wealth + 5.0 + illiquid - limit,
        rtol=2e-5 if consumption.dtype == np.float32 else 1e-12,
    )


@pytest.mark.skipif(
    X64_ENABLED, reason="The curvature exceeds rounding in double precision."
)
def test_no_agent_loses_its_choice_to_rounding_between_two_programs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The trimmed choice also passes the second check of the constraints.

    The choice is trimmed in one compiled program and its value is computed, with
    the constraints, from another set of functions. The two can round a budget
    with a product differently. With 100 nodes the curvature of these resources
    is within single-precision rounding.
    """
    monkeypatch.setattr(toy, "resources", _resources_convex_in_durable)
    n_agents = 20_000
    draws = np.random.default_rng(5)
    wealth = draws.uniform(0.0, 25.0, n_agents)
    illiquid = draws.uniform(0.0, 15.0, n_agents)

    choices = _first_period_choices(
        model=toy.build_model(
            variant="n_nbegm",
            n_periods=2,
            illiquid_grid=LinSpacedGrid(start=0.0, stop=20.0, n_points=100),
            terminal_has_states=False,
            terminal_utility_function=_constant_bequest,
        ),
        wealth=wealth,
        illiquid=illiquid,
    )

    np.testing.assert_allclose(
        choices["consumption"].to_numpy(),
        wealth + 5.0 + illiquid + 0.01 * illiquid**2,
        rtol=2e-5,
    )


def test_an_agent_without_a_feasible_candidate_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulation names the failing agent's state, not returning missing actions.

    The first agent lies where resources are linear. The second lies between two
    wealth nodes on either side of the kink of a consumption floor. There the
    interpolated consumption exceeds resources by far more than rounding, for
    every candidate, so no candidate is trimmed to the budget.
    """
    monkeypatch.setattr(toy, "resources", _resources_with_floor)
    model = toy.build_model(
        variant="n_nbegm",
        n_periods=2,
        terminal_has_states=False,
        terminal_utility_function=_constant_bequest,
        extra_functions={"income_and_wealth": _income_and_wealth_with_floor},
    )
    params = {**_PARAMS, "cutoff": 7.0}
    wealth, illiquid = np.array([20.0, 7.0]), np.array([10.0, 1.0])
    assert 7.0 not in np.asarray(toy.WEALTH_GRID.to_jax())

    first = _first_period_choices(
        model=model, wealth=wealth[:1], illiquid=illiquid[:1], params=params
    )
    np.testing.assert_allclose(first["consumption"], [26.0], rtol=2e-5)
    with pytest.raises(
        NoFeasibleActionError,
        match=r"'alive', period 0, state \{'wealth': 7\.0, 'illiquid': 1\.0\}: "
        r"no feasible action",
    ):
        _first_period_choices(
            model=model, wealth=wealth, illiquid=illiquid, params=params
        )
