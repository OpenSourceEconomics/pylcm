"""Forward simulation of DC-EGM-solved models.

DC-EGM publishes V on the regime's exogenous grids in the same layout as the
brute-force solver, so simulation runs the standard per-agent grid argmax
over the regime's action grids against the stored next-period V. Two
properties anchor this:

- a DC-EGM regime's spec carries no borrowing constraint (the EGM solve
  enforces it intrinsically), so the simulate path must synthesize the
  intrinsic budget mask `consumption <= resources - savings_grid lower bound`
  — without it, consumption points above resources edge-clamp the
  continuation and can win the argmax;
- simulated consumption is grid-restricted (the argmax runs over the
  consumption action grid, not the exact EGM policy), so paths agree with the
  brute-force simulation of the equivalent spec up to the action-grid
  resolution wherever the two solves' V arrays agree.
"""

import os
import subprocess
import sys
import textwrap
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from lcm import (
    AgeGrid,
    AgeRange,
    Model,
    Phased,
    Transition,
    post_decision_lower_bound,
)
from lcm.typing import ContinuousAction, ContinuousState, FloatND, UserParamsNode

pytest.importorskip("lcm.solvers", reason="DC-EGM solver not yet implemented")

from tests.conftest import EXACT_KERNEL_SKIP_REASON
from tests.solution.test_egm_assets_law_terms import (
    LawTermRegimeId,
    _params,
    _phased_law_model,
)
from tests.solution.test_egm_markov_states import (
    Health as _MarkovHealth,
)
from tests.solution.test_egm_markov_states import (
    MarkovRegimeId,
    _same_grid_markov_model,
)
from tests.solution.test_egm_markov_states import (
    _params as _markov_params,
)
from tests.test_models import dcegm_paper_twin
from tests.test_models.deterministic import dcegm_variants, retirement_only
from tests.test_models.deterministic.base import RegimeId as FullRegimeId
from tests.test_models.deterministic.retirement_only import (
    RETIREMENT_LAW,
    RetirementOnlyRegimeId,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]

CONSUMPTION_GRID_STEP = float(
    dcegm_variants.CONSUMPTION_GRID.to_jax()[1]
    - dcegm_variants.CONSUMPTION_GRID.to_jax()[0]
)
SMALLEST_CONSUMPTION = float(dcegm_variants.CONSUMPTION_GRID.to_jax()[0])

pytestmark = [
    pytest.mark.slow,
    pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON),
]


def _pensioned_params(
    *, n_periods: int, pension: float = SMALLEST_CONSUMPTION
) -> dict[str, UserParamsNode]:
    """Retirement-only params with a pension paid into next-period wealth.

    Simulation refuses a reached state with no feasible action. Without income, a
    agent who consumes all but a fraction of a grid step enters the next period
    unable to afford the smallest consumption node; a pension of at least the
    resources that node uses keeps every reached state feasible.
    """
    return {
        **dcegm_variants.get_retirement_only_params(n_periods=n_periods),
        "retirement": {"next_wealth": {"labor_income": pension}},
    }


def test_dcegm_simulated_consumption_matches_brute_force() -> None:
    """Both solver variants simulate consumption paths within grid resolution.

    The two specs are mathematically equivalent, but their simulate-phase
    conventions differ: brute force argmaxes over the shared consumption
    grid, while DC-EGM interpolates its published off-grid policy at each
    agent's resources. At the first decision both see the same state, so
    they disagree by at most the brute's quantization — one grid step.
    Because the off-grid choice compounds into different wealth paths, later
    periods compare slightly different states; the disagreement stays within
    two grid steps over this horizon.
    """
    n_periods = 6
    params = _pensioned_params(n_periods=n_periods)
    n_agents = 4
    initial_conditions = {
        "wealth": jnp.array([10.0, 50.0, 150.0, 300.0]),
        "age": jnp.full(n_agents, 40.0),
        "regime_id": jnp.full(
            n_agents, RetirementOnlyRegimeId.retirement, dtype=jnp.int32
        ),
    }

    consumption = {}
    first_decision = {}
    for solver in ["brute_force", "dcegm"]:
        model = dcegm_variants.get_retirement_only_model(
            solver=solver, n_periods=n_periods
        )
        result = model.simulate(
            params=params,
            initial_conditions=initial_conditions,
            log_level="debug",
            seed=42,
        )
        df = (
            result.to_dataframe()
            .query("regime_name == 'retirement'")
            .sort_values(["agent_id", "period"])
        )
        consumption[solver] = df["consumption"].to_numpy()
        first_decision[solver] = df.query("period == 0")["consumption"].to_numpy()

    np.testing.assert_allclose(
        first_decision["dcegm"],
        first_decision["brute_force"],
        atol=CONSUMPTION_GRID_STEP + 1e-9,
    )
    np.testing.assert_allclose(
        consumption["dcegm"],
        consumption["brute_force"],
        atol=2.0 * CONSUMPTION_GRID_STEP + 1e-9,
    )


def test_dcegm_simulate_enforces_intrinsic_budget_constraint() -> None:
    """Simulated consumption never exceeds resources minus the borrowing limit.

    Low-wealth agents with a consumption grid reaching far above their
    wealth: an unmasked argmax would pick infeasible consumption, because
    `u(c)` grows in `c` while the below-limit savings it implies only
    edge-clamp the continuation to the lowest wealth node (for log utility,
    `log(400) + beta * V(w_min) > log(w) + beta * V(w - c)` at low `w`). The
    simulate path must mask those points exactly as a declared borrowing
    constraint would.
    """
    n_periods = 4
    model = dcegm_variants.get_retirement_only_model(
        solver="dcegm", n_periods=n_periods
    )
    params = dcegm_variants.get_retirement_only_params(n_periods=n_periods)
    savings_lower_bound = dcegm_variants.SAVINGS_FLOOR
    initial_wealth = jnp.array([5.0, 10.0, 50.0])
    # The infeasible region exists by construction: the consumption grid
    # extends far above every agent's wealth.
    assert float(dcegm_variants.CONSUMPTION_GRID.to_jax()[-1]) > float(
        jnp.max(initial_wealth)
    )

    result = model.simulate(
        params=params,
        initial_conditions={
            "wealth": initial_wealth,
            "age": jnp.full(3, 40.0),
            "regime_id": jnp.full(
                3, RetirementOnlyRegimeId.retirement, dtype=jnp.int32
            ),
        },
        log_level="debug",
        seed=7,
    )

    df = result.to_dataframe().query("regime_name == 'retirement'")
    # Resources are wealth in this model; the savings grid's lower bound is
    # the borrowing limit.
    budget = df["wealth"].to_numpy() - savings_lower_bound
    assert (df["consumption"].to_numpy() <= budget + 1e-9).all()


def test_dcegm_simulate_with_taste_shocks_work_share_decreases_in_wealth() -> None:
    """Gumbel-max simulation of a taste-shock DC-EGM model yields sane choices.

    Wealthier workers retire more often (the income motive for working
    weakens), so the simulated period-0 work share must decrease from the
    low-wealth to the high-wealth group.
    """
    model = dcegm_paper_twin.get_model("dcegm")
    params = dcegm_paper_twin.get_params(taste_shock_scale=0.2)
    n_per_group = 512
    initial_conditions = {
        "wealth": jnp.concatenate(
            [jnp.full(n_per_group, 1.0), jnp.full(n_per_group, 35.0)]
        ),
        "age": jnp.full(2 * n_per_group, float(dcegm_paper_twin.MIN_AGE)),
        "regime_id": jnp.full(
            2 * n_per_group,
            dcegm_paper_twin.TwinRegimeId.working_life,
            dtype=jnp.int32,
        ),
    }

    result = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        log_level="debug",
        seed=123,
    )

    df = result.to_dataframe()
    period_0 = df.query("period == 0 and regime_name == 'working_life'")
    assert len(period_0) == 2 * n_per_group
    work_share_low = (
        period_0.query("agent_id < @n_per_group")["work_choice"] == "work"
    ).mean()
    work_share_high = (
        period_0.query("agent_id >= @n_per_group")["work_choice"] == "work"
    ).mean()
    assert work_share_low > work_share_high


def test_dcegm_full_model_simulates_end_to_end() -> None:
    """The discrete-choice IJRS model with DC-EGM regimes simulates end to end.

    Workers choose labor supply and consumption each period; the simulated
    consumption respects the intrinsic budget in every regime and the result
    converts to a DataFrame.
    """
    n_periods = 6
    model = dcegm_variants.get_full_model(solver="dcegm", n_periods=n_periods)
    params = dcegm_variants.get_full_params(n_periods=n_periods)
    n_agents = 3
    savings_lower_bound = dcegm_variants.SAVINGS_FLOOR

    result = model.simulate(
        params=params,
        initial_conditions={
            "wealth": jnp.array([10.0, 100.0, 300.0]),
            "age": jnp.full(n_agents, 40.0),
            "regime_id": jnp.full(n_agents, FullRegimeId.working_life, dtype=jnp.int32),
        },
        log_level="debug",
        seed=99,
    )

    df = result.to_dataframe(additional_targets=["savings"])
    alive = df.query("regime_name in ['working_life', 'retirement']")
    assert not alive.empty
    # The intrinsic budget the EGM solve enforces holds row by row in the
    # simulated path: end-of-period savings is exactly wealth minus
    # consumption, never drops below the savings grid's lower bound (the
    # synthesized borrowing limit), and consumption stays strictly positive.
    consumption = alive["consumption"].to_numpy()
    wealth = alive["wealth"].to_numpy()
    savings = alive["savings"].to_numpy()
    np.testing.assert_allclose(savings, wealth - consumption, atol=1e-5)
    assert (savings >= savings_lower_bound - 1e-9).all()
    assert (consumption > 0.0).all()
    assert set(df.query("regime_name == 'working_life'")["labor_supply"]) <= {
        "work",
        "retire",
    }
    budget = alive["wealth"].to_numpy() - savings_lower_bound
    assert (alive["consumption"].to_numpy() <= budget + 1e-9).all()


def test_dcegm_simulate_consumes_the_provided_solution() -> None:
    """`simulate` reads the V arrays it is given, not a fresh solve.

    With the solved V, period-0 consumption at wealth 20 is interior (the
    continuation rewards saving); with an all-zero V there is nothing to save
    for, so the argmax picks the largest feasible consumption node. The two
    paths must differ, and the zero-V path must hit exactly that node.
    """
    n_periods = 4
    initial_wealth = 20.0
    # The V arrays drive the decision only on the grid route; the default
    # policy-first route reads the solved policy rows, so pin `replay="grid"`.
    ages = AgeGrid(start=40, inclusive_stop=40 + (n_periods - 1) * 10, step="10Y")
    model = Model(
        regimes={
            "retirement": dcegm_variants.dcegm_retirement.replace(
                solver=replace(dcegm_variants.DCEGM_SOLVER, replay="grid")
            ),
            "dead": dcegm_variants.dead,
        },
        ages=ages,
        regime_id_class=RetirementOnlyRegimeId,
        initial_nodes={ages.exact_values[0]: "retirement"},
        edges=retirement_only.retirement_edges(ages),
    )
    params = _pensioned_params(n_periods=n_periods)
    solution = model.solve(params=params, log_level="debug")
    zeroed_values = frozendict(
        {
            period: frozendict(
                {name: jnp.zeros_like(arr) for name, arr in regime_to_V.items()}
            )
            for period, regime_to_V in solution.values.items()
        }
    )
    zeroed = replace(solution, values=zeroed_values)

    consumption = {}
    for label, candidate_solution in {
        "solved": solution,
        "zeroed": zeroed,
    }.items():
        result = model.simulate(
            params=params,
            initial_conditions={
                "wealth": jnp.array([initial_wealth]),
                "age": jnp.array([40.0]),
                "regime_id": jnp.array(
                    [RetirementOnlyRegimeId.retirement], dtype=jnp.int32
                ),
            },
            solution=candidate_solution,
            log_level="debug",
            seed=1,
        )
        df = result.to_dataframe().query("regime_name == 'retirement' and period == 0")
        consumption[label] = float(df["consumption"].iloc[0])

    consumption_grid = np.asarray(dcegm_variants.CONSUMPTION_GRID.to_jax())
    budget = initial_wealth - dcegm_variants.SAVINGS_FLOOR
    largest_feasible_node = consumption_grid[consumption_grid <= budget + 1e-9].max()
    assert consumption["zeroed"] == pytest.approx(largest_feasible_node)
    assert consumption["solved"] < consumption["zeroed"]


def _simulation_savings_with_double_consumption(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> FloatND:
    return wealth - 2.0 * consumption


def _phase_variant_savings_model(n_periods: int) -> Model:
    ages = AgeGrid(start=40, inclusive_stop=40 + (n_periods - 1) * 10, step="10Y")
    last_age = ages.exact_values[-1]
    retirement = dcegm_variants.dcegm_retirement.replace(
        constraints={
            "borrowing_limit": post_decision_lower_bound(
                margin=dcegm_variants.LIQUID_MARGIN,
                lower=dcegm_variants.SAVINGS_FLOOR,
            )
        },
        functions={
            **dict(dcegm_variants.dcegm_retirement.functions),
            "savings": Phased(
                solve=dcegm_variants.savings,
                simulate=_simulation_savings_with_double_consumption,
            ),
        },
    )
    return Model(
        regimes={"retirement": retirement, "dead": dcegm_variants.dead},
        ages=ages,
        regime_id_class=RetirementOnlyRegimeId,
        initial_nodes={ages.exact_values[0]: "retirement"},
        edges={
            "retirement": Transition(
                targets={
                    "retirement": AgeRange(exclusive_stop=ages.exact_values[-2]),
                    "dead": AgeRange(exclusive_stop=last_age),
                },
                law=RETIREMENT_LAW,
            )
        },
    )


def test_dcegm_simulation_evaluates_a_phase_resolved_savings_bound() -> None:
    """The simulation predicate reads the simulation post-decision function."""
    n_periods = 4
    initial_wealth = 10.0
    model = _phase_variant_savings_model(n_periods)
    # Simulated savings spend twice the consumption, so the pension pays for two
    # smallest nodes.
    params = _pensioned_params(n_periods=n_periods, pension=2 * SMALLEST_CONSUMPTION)
    solution = model.solve(params=params, log_level="off")
    zeroed_values = frozendict(
        {
            period: frozendict(
                {name: jnp.zeros_like(arr) for name, arr in regime_to_V.items()}
            )
            for period, regime_to_V in solution.values.items()
        }
    )
    zeroed = replace(solution, values=zeroed_values)

    result = model.simulate(
        params=params,
        initial_conditions={
            "wealth": jnp.array([initial_wealth]),
            "age": jnp.array([40.0]),
            "regime_id": jnp.array(
                [RetirementOnlyRegimeId.retirement], dtype=jnp.int32
            ),
        },
        solution=zeroed,
        log_level="off",
        seed=1,
    )

    period_0 = result.to_dataframe().query(
        "regime_name == 'retirement' and period == 0"
    )
    consumption = float(period_0["consumption"].iloc[0])
    grid = np.asarray(dcegm_variants.CONSUMPTION_GRID.to_jax())
    expected = grid[2.0 * grid <= initial_wealth].max()
    assert consumption == pytest.approx(expected)


def test_dcegm_solver_machinery_is_not_a_result_target() -> None:
    """DC-EGM solver machinery never surfaces in the result API.

    `available_targets` and `to_dataframe(additional_targets="all")` expose
    the user-declared functions and constraints. Two pieces of solver
    machinery stay invisible: the synthesized budget mask (an implementation
    detail of the simulate-phase argmax) and `inverse_marginal_utility`
    (whose `marginal_continuation` argument exists only inside the Euler
    inversion, so it is not computable from simulation data).
    """
    n_periods = 3
    model = dcegm_variants.get_retirement_only_model(
        solver="dcegm", n_periods=n_periods
    )
    params = dcegm_variants.get_retirement_only_params(n_periods=n_periods)

    result = model.simulate(
        params=params,
        initial_conditions={
            "wealth": jnp.array([20.0]),
            "age": jnp.array([40.0]),
            "regime_id": jnp.array(
                [RetirementOnlyRegimeId.retirement], dtype=jnp.int32
            ),
        },
        log_level="debug",
        seed=1,
    )

    assert "dcegm_budget_constraint" not in result.available_targets
    assert "inverse_marginal_utility" not in result.available_targets
    assert "_lcm_direct_liquid_resources" not in result.available_targets
    df = result.to_dataframe(additional_targets="all")
    assert "dcegm_budget_constraint" not in df.columns
    assert "inverse_marginal_utility" not in df.columns
    assert "_lcm_direct_liquid_resources" not in df.columns


def test_phase_variant_law_term_simulates_with_the_simulate_variant() -> None:
    """A `Phased` Euler law's simulate variant governs the simulated path.

    The solve-phase law adds a constant adjustment to savings (embedded in
    the solved V); the simulate-phase law is `savings` alone, so the
    simulated wealth path obeys `wealth_{t+1} = wealth_t - consumption_t`
    exactly.
    """
    model = _phased_law_model("dcegm")
    params = _params()

    result = model.simulate(
        params=params,
        initial_conditions={
            "wealth": jnp.array([30.0, 60.0]),
            "age": jnp.array([40.0, 40.0]),
            "regime_id": jnp.full(2, LawTermRegimeId.working_life, dtype=jnp.int32),
        },
        log_level="debug",
        seed=7,
    )

    df = (
        result.to_dataframe()
        .query("regime_name == 'working_life'")
        .sort_values(["agent_id", "period"])
    )
    for _, agent in df.groupby("agent_id"):
        wealth = agent["wealth"].to_numpy()
        consumption = agent["consumption"].to_numpy()
        np.testing.assert_allclose(
            wealth[1:], wealth[:-1] - consumption[:-1], atol=1e-6
        )


def test_dcegm_simulated_markov_health_path_matches_brute_force() -> None:
    """A Markov discrete state evolves identically under both solvers.

    The forward draw of `next_health` is solver-agnostic: both solves publish
    the same `weight_working_life__next_health` vector and simulation draws
    from it with per-agent keys, so under one seed the realized health path
    is identical whether the regime was solved by brute force or DC-EGM. The
    health law reads only `health` and `age`, so a consumption-grid
    disagreement in the wealth path cannot perturb it — the realized paths
    match exactly. This is the simulate-side property of carrying a stochastic
    discrete state through a DC-EGM regime; consumption parity itself is
    covered by `test_dcegm_simulated_consumption_matches_brute_force`.
    """
    params = _markov_params()
    n_agents = 6
    initial_conditions = {
        "wealth": jnp.array([10.0, 30.0, 50.0, 70.0, 90.0, 40.0]),
        "health": jnp.array(
            [
                _MarkovHealth.good,
                _MarkovHealth.bad,
                _MarkovHealth.good,
                _MarkovHealth.bad,
                _MarkovHealth.good,
                _MarkovHealth.bad,
            ],
            dtype=jnp.int32,
        ),
        "age": jnp.full(n_agents, 40.0),
        "regime_id": jnp.full(n_agents, MarkovRegimeId.working_life, dtype=jnp.int32),
    }

    realized = {}
    for solver in ["brute_force", "dcegm"]:
        result = _same_grid_markov_model(solver).simulate(
            params=params,
            initial_conditions=initial_conditions,
            log_level="debug",
            seed=7,
        )
        realized[solver] = (
            result.to_dataframe(use_categorical_codes=True)
            .query("regime_name == 'working_life'")
            .sort_values(["agent_id", "period"])
        )

    np.testing.assert_array_equal(
        realized["dcegm"]["health"].to_numpy(),
        realized["brute_force"]["health"].to_numpy(),
    )


_CO_ACTIVE_DEAD_SCRIPT = textwrap.dedent(
    """
    import sys

    import jax
    import jax.numpy as jnp
    import numpy as np

    from tests.simulation.test_simulate_dcegm import _pensioned_params
    from tests.test_models.deterministic import dcegm_variants
    from tests.test_models.deterministic.retirement_only import (
        RetirementOnlyRegimeId,
    )

    n_devices, out = int(sys.argv[1]), sys.argv[2]
    assert jax.device_count() == n_devices, jax.devices()

    n_periods = 4
    model = dcegm_variants.get_retirement_only_model(
        solver="dcegm", n_periods=n_periods
    )
    placed = {
        name: model._regimes[name].solution.submesh_device_ids
        for name in ("retirement", "dead")
    }
    if n_devices > 1:
        # The condition under test: the DC-EGM reader and the stateless terminal
        # regime whose carry it reads are co-active, so they sit on different
        # devices.
        assert placed["retirement"] != placed["dead"], placed
    params = _pensioned_params(n_periods=n_periods)
    solution = model.solve(params=params, log_level="off")
    result = model.simulate(
        params=params,
        solution=solution,
        initial_conditions={
            "wealth": jnp.array([10.0, 50.0, 150.0]),
            "age": jnp.full(3, 40.0),
            "regime_id": jnp.full(
                3, RetirementOnlyRegimeId.retirement, dtype=jnp.int32
            ),
        },
        seed=3,
        log_level="off",
    )
    frame = result.to_dataframe(use_categorical_codes=True).reset_index()

    def comparable(column):
        return column.astype(str) if column.dtype == object else column

    np.savez(
        out,
        **{
            f"value/{period}/{regime}": np.asarray(value)
            for period, by_regime in solution.values.items()
            for regime, value in by_regime.items()
        },
        **{
            f"simulated/{column}": comparable(frame[column].to_numpy())
            for column in frame.columns
        },
    )
    print("CO-ACTIVE-DEAD-OK", placed)
    """
)


def _solve_and_simulate_with_co_active_dead(
    *, n_devices: int, out: Path
) -> dict[str, np.ndarray]:
    env = {
        **os.environ,
        "XLA_FLAGS": f"--xla_force_host_platform_device_count={n_devices}",
        "JAX_NUM_CPU_DEVICES": str(n_devices),
        "JAX_PLATFORMS": "cpu",
    }
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _CO_ACTIVE_DEAD_SCRIPT, str(n_devices), str(out)],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        env=env,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-4000:] + result.stdout[-2000:]
    assert "CO-ACTIVE-DEAD-OK" in result.stdout, result.stdout[-2000:]
    with np.load(out, allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}


def test_stateless_terminal_carry_on_another_device_matches_one_device(
    tmp_path: Path,
) -> None:
    """A DC-EGM regime reads the carry of a stateless terminal regime placed apart.

    On two devices the co-active `retirement` (DC-EGM) and stateless `dead`
    regimes take different devices. `dead`'s carry template must sit on `dead`'s
    own device, and `retirement` must receive the carry through a planned
    transfer; the solved values and simulated outcomes are bitwise those of one
    device.
    """
    reference = _solve_and_simulate_with_co_active_dead(
        n_devices=1, out=tmp_path / "one-device.npz"
    )
    placed = _solve_and_simulate_with_co_active_dead(
        n_devices=2, out=tmp_path / "two-devices.npz"
    )

    assert placed.keys() == reference.keys()
    for key, expected in reference.items():
        np.testing.assert_array_equal(placed[key], expected, err_msg=key)
