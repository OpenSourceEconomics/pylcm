"""End-to-end continuous-outer NNBEGM simulation through the nested read.

Simulation must preserve off-grid outer actions without snapping them to the
finite action grid, recover consumption from the conditional inner policies,
and remain deterministic without taste shocks.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Unpack

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from jax import config as jax_config
from pandas.testing import assert_frame_equal

from _lcm.grids.base import Grid
from _lcm.simulation.chunk_admission import PreparedSimulationChunks
from _lcm.simulation.chunk_planning import SimulationChunkPlan
from _lcm.simulation.host_operations import ProfiledSimulationOperations
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.residency import DeviceBufferFootprint
from _lcm.simulation.simulate import (
    _evaluate_rounding_each_operation,
    _nested_replay_body,
)
from lcm import (
    AgeGrid,
    ExecutionConfig,
    IrregSpacedGrid,
    LinSpacedGrid,
    Model,
    Regime,
    categorical,
    fixed_transition,
)
from lcm.consumption_savings_regime import (
    LiquidMargin,
    NestedConsumptionSavingsRegime,
    OuterContinuousMargin,
    outer_unchanged,
    post_decision_lower_bound,
)
from lcm.exceptions import ExecutionPlanningError, NoFeasibleActionError
from lcm.persistence import load_solution, save_solution
from lcm.solver_api import SolutionResult
from lcm.solvers import AdaptiveOuterMesh
from lcm.transition import AgeSpecializedFunction, AgeSpecializedGrid
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    FloatND,
    ScalarInt,
    UserFunction,
    UserInitialConditions,
)
from tests.conftest import DECIMAL_PRECISION
from tests.simulation._callback_types import ProducerAdmission
from tests.simulation.test_nnbegm_candidate_ranking import _record_canonical_q_batching
from tests.test_models import n_nbegm_toy as toy

# The module-scoped simulation runs up against the per-test timeout on the
# macOS and Windows runners, so the module runs in the Linux slow lane.
pytestmark = pytest.mark.slow

_PARAMS = {"discount_factor": 0.95}
# The settings the solve battery converges under (its 120 cells spread their
# optimum basins over the whole outer axis).
_MESH = AdaptiveOuterMesh(
    initial_grid=toy.OUTER_GRID,
    max_nodes=513,
    max_refinement_rounds=10,
    value_atol=1e-4,
    value_rtol=1e-4,
    golden_iterations=40,
)
# Agents strictly between grid nodes on both asset axes, plus two exactly
# on-grid corners: the off-grid agents are the case the grid argmax cannot
# represent.
_INITIAL = {
    "wealth": jnp.array([4.3, 11.7, 19.9, 27.2727272727272727, 8.1]),
    "illiquid": jnp.array([1.37, 6.6, 13.2, 8.8888888888888889, 17.5]),
    "age": jnp.full(5, 20.0),
    "regime_id": jnp.zeros(5, dtype=jnp.int32),
}
_MIXED_INITIAL = {
    "wealth": jnp.array([4.3, 11.7]),
    "illiquid": jnp.array([1.37, 6.6]),
    "age": jnp.full(2, 20.0),
    "regime_id": jnp.array(
        [toy.RegimeId.alive, toy.RegimeId.dead],
        dtype=jnp.int32,
    ),
}


def _simulate(
    *,
    seed: int,
    initial_conditions: UserInitialConditions = _INITIAL,
) -> pd.DataFrame:
    model = toy.build_model(
        variant="n_nbegm",
        n_periods=3,
        outer_search=_MESH,
    )
    return model.simulate(
        params=_PARAMS,
        initial_conditions=dict(initial_conditions),
        log_level="debug",
        seed=seed,
    ).to_dataframe()


@pytest.fixture(scope="module")
def simulated() -> pd.DataFrame:
    if not jax_config.read("jax_enable_x64"):
        pytest.skip("x64 run only")
    return _simulate(seed=42)


def test_outer_actions_leave_the_finite_action_grid(simulated: pd.DataFrame) -> None:
    """No silent grid snapping: some accepted outer actions are off-grid.

    The legacy finite path can only record nodes of the investment action
    grid; the continuous read must produce interior refined actions for
    off-grid agents.
    """
    alive = simulated[simulated["regime_name"] == "alive"]
    actions = np.asarray(alive["illiquid_investment"], dtype=float)
    action_grid = np.asarray(toy.ILLIQUID_INVESTMENT_GRID.to_jax())
    distance = np.min(np.abs(actions[:, None] - action_grid[None, :]), axis=1)
    assert np.any(distance > 1e-6), "every outer action snapped to the grid"


def test_consumption_is_continuous_or_fallback_is_explicit(
    simulated: pd.DataFrame,
) -> None:
    """A value-controlled refusal may keep the safe finite-grid consumption."""
    alive = simulated[simulated["regime_name"] == "alive"]
    consumption = np.asarray(alive["consumption"], dtype=float)
    grid = np.asarray(toy.CONSUMPTION_GRID.to_jax())
    distance = np.min(np.abs(consumption[:, None] - grid[None, :]), axis=1)
    fallback = np.asarray(alive["nested_policy_fallback"], dtype=bool)
    assert np.any(distance > 1e-6) or np.all(fallback)


def test_recorded_pairs_respect_the_intrinsic_budget(simulated: pd.DataFrame) -> None:
    """Consumption positive and within resources at the recorded outer action."""
    alive = simulated[simulated["regime_name"] == "alive"]
    wealth = np.asarray(alive["wealth"], dtype=float)
    illiquid = np.asarray(alive["illiquid"], dtype=float)
    investment = np.asarray(alive["illiquid_investment"], dtype=float)
    consumption = np.asarray(alive["consumption"], dtype=float)
    resources = wealth + toy.LABOUR_INCOME - investment
    assert np.all(consumption > 0.0)
    assert np.all(consumption <= resources + 1e-9)
    # The chosen next durable stays inside the outer search domain.
    next_illiquid = illiquid + investment
    assert np.all(next_illiquid >= toy.OUTER_GRID.start - 1e-9)
    assert np.all(next_illiquid <= toy.OUTER_GRID.stop + 1e-9)


def test_nested_policy_fallback_column_is_published(simulated: pd.DataFrame) -> None:
    """The refused-nested-read flag is observable in the simulated frame.

    A regime that can take the nested continuous-outer policy read must publish
    the per-agent flag saying whether that read was refused and the grid
    argmax kept, otherwise inference on this path cannot refuse the fallback
    rows. The complementary half -- that models without a nested read do NOT
    get the column -- is asserted in `test_simulate.py`.
    """
    assert "nested_policy_fallback" in simulated.columns
    # Rows of the other regime are NaN-padded, as for any regime-specific column,
    # so only the nested-read regime's own rows carry the flag.
    alive = simulated[simulated["regime_name"] == "alive"]
    flags = alive["nested_policy_fallback"]
    assert flags.notna().all()
    assert set(np.unique(np.asarray(flags))) <= {False, True}


def test_mixed_regime_placeholders_do_not_abort_nested_replay() -> None:
    """Only the agents currently alive govern nested-policy replay safety."""
    mixed = _simulate(
        seed=42,
        initial_conditions=_MIXED_INITIAL,
    )
    period0 = mixed[mixed["period"] == 0].sort_values("agent_id")

    assert list(zip(period0["agent_id"], period0["regime_name"], strict=True)) == [
        (0, "alive"),
        (1, "dead"),
    ]
    alive = period0.iloc[0]
    resources = (
        float(alive["wealth"]) + toy.LABOUR_INCOME - float(alive["illiquid_investment"])
    )
    assert 0.0 < float(alive["consumption"]) <= resources
    assert pd.notna(alive["nested_policy_fallback"])
    assert pd.isna(period0.iloc[1]["nested_policy_fallback"])


def test_simulation_is_deterministic(simulated: pd.DataFrame) -> None:
    again = _simulate(seed=42)
    for column in ("wealth", "illiquid", "consumption", "illiquid_investment"):
        np.testing.assert_array_equal(
            np.asarray(simulated[column], dtype=float),
            np.asarray(again[column], dtype=float),
        )


def _terminal_strictly_prefers_the_lower_durable(
    *, wealth: ContinuousState, illiquid: ContinuousState
) -> FloatND:
    """Keep a positive liquid marginal while making stock zero the strict optimum."""
    return jnp.log1p(wealth) - 100.0 * jnp.square(illiquid)


def test_a_legal_narrow_adjuster_mesh_preserves_the_exact_keeper() -> None:
    """End-to-end replay keeps stock zero outside the adjuster mesh `[2, 18]`.

    The adaptive mesh governs adjustment targets only. The keeper is solved as a
    separate exact branch over the outer state's declared `[0, 20]` domain. Whether
    the proposal is accepted directly or another guard selects the canonical
    fallback bank, the narrower mesh must not turn keeping into stock two.
    """
    mesh = AdaptiveOuterMesh(
        initial_grid=LinSpacedGrid(start=2.0, stop=18.0, n_points=3),
        max_nodes=9,
        max_refinement_rounds=2,
        value_atol=1e-4,
        value_rtol=1e-4,
        golden_iterations=12,
        fail_closed=False,
    )
    model = toy.build_model(
        variant="n_nbegm",
        n_periods=2,
        outer_search=mesh,
        terminal_utility_function=_terminal_strictly_prefers_the_lower_durable,
    )
    result = model.simulate(
        params=_PARAMS,
        initial_conditions={
            "wealth": jnp.asarray([10.0]),
            "illiquid": jnp.asarray([0.0]),
            "age": jnp.asarray([20.0]),
            "regime_id": jnp.asarray([toy.RegimeId.alive], dtype=jnp.int32),
        },
        log_level="debug",
        seed=42,
    ).to_dataframe()
    row = result.query("period == 0 and regime_name == 'alive'").iloc[0]

    assert float(row["illiquid_investment"]) == pytest.approx(0.0, abs=0.0)
    assert float(row["illiquid"] + row["illiquid_investment"]) == pytest.approx(
        0.0, abs=0.0
    )


def test_nested_replay_scores_canonical_q_once_on_the_read_winner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The nested read's winner is emitted; canonical Q scores only that pair.

    No grid baseline and no keeper-plus-mesh bank is rescored: one canonical-Q
    evaluation per regime-period, unbatched over any candidate axis.
    """
    calls = _record_canonical_q_batching(monkeypatch)
    mesh = AdaptiveOuterMesh(
        initial_grid=LinSpacedGrid(start=0.0, stop=20.0, n_points=5),
        max_nodes=17,
        max_refinement_rounds=2,
        value_atol=1e-4,
        value_rtol=1e-4,
        golden_iterations=12,
        fail_closed=False,
    )
    toy.build_model(variant="n_nbegm", n_periods=2, outer_search=mesh).simulate(
        params=_PARAMS,
        initial_conditions=dict(_INITIAL),
        log_level="debug",
        seed=42,
    )
    assert calls
    assert all(actions == states for actions, states, _ in calls), calls
    # One regime-period replays, as one compiled program that is traced once.
    assert len(calls) == 1, calls


# A coarse mesh: these tests compare a budgeted with an unbudgeted run, so the
# outer search need not converge.
_COARSE_MESH = AdaptiveOuterMesh(
    initial_grid=LinSpacedGrid(start=0.0, stop=20.0, n_points=5),
    max_nodes=17,
    max_refinement_rounds=2,
    value_atol=1e-4,
    value_rtol=1e-4,
    golden_iterations=12,
    fail_closed=False,
)
_AMPLE_BUDGET = 2**32
_ATOL = 10.0**-DECIMAL_PRECISION


def _depreciated_stock(
    *, illiquid: ContinuousState, illiquid_investment: ContinuousAction
) -> ContinuousAction:
    """The stock chosen this period when a tenth of the old stock is lost."""
    return 0.9 * illiquid + illiquid_investment


def _coarse_model(
    *,
    budget: int | None,
    agent_width: int,
    outer_post_decision_function: UserFunction | None = None,
) -> Model:
    return toy.build_model(
        variant="n_nbegm",
        n_periods=3,
        outer_search=_COARSE_MESH,
        outer_post_decision_function=outer_post_decision_function,
        execution_config=ExecutionConfig(
            device_memory_bytes=budget, axis_widths={"agent": agent_width}
        ),
    )


def _coarse_panel(
    *,
    model: Model,
    solution: SolutionResult | None,
    initial_conditions: UserInitialConditions,
) -> pd.DataFrame:
    return model.simulate(
        params=_PARAMS,
        initial_conditions=dict(initial_conditions),
        solution=solution,
        log_level="off",
        seed=42,
    ).to_dataframe()


def _record_replays_and_plans(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[jax.stages.Compiled], list[SimulationChunkPlan]]:
    """Observe each dispatched nested replay and the chunk plan it runs under."""
    replays: list[jax.stages.Compiled] = []
    plans: list[SimulationChunkPlan] = []
    admit_producer = ProfiledSimulationOperations.admit_producer
    require_chunk = PreparedSimulationChunks.require_chunk

    def observe_producer(
        self: ProfiledSimulationOperations, **call: Unpack[ProducerAdmission]
    ) -> jax.stages.Compiled:
        executable = admit_producer(self, **call)
        if getattr(call["function"], "func", None) is _nested_replay_body:
            replays.append(executable)
        return executable

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def observe_chunk(
        self: PreparedSimulationChunks,
        *,
        memory: SimulationMemory,
        completed_setup: DeviceBufferFootprint | None = None,
    ) -> None:
        plans.append(self.plan)
        require_chunk(self, memory=memory, completed_setup=completed_setup)

    monkeypatch.setattr(
        ProfiledSimulationOperations, "admit_producer", observe_producer
    )
    monkeypatch.setattr(PreparedSimulationChunks, "require_chunk", observe_chunk)
    return replays, plans


def test_a_budget_leaves_the_nested_replay_panel_unchanged(tmp_path: Path) -> None:
    """One solution gives the same panel bit for bit with and without a budget.

    Both panels start from the budgeted solution, because a budgeted solve may use
    other block widths and then differs from an unbudgeted one by rounding. Some
    agents take the continuous-outer read, so the panel compares it. A fresh budgeted
    model whose first call is `simulate` gives the same panel.
    """
    budgeted = _coarse_model(budget=_AMPLE_BUDGET, agent_width=2)
    solution = budgeted.solve(params=_PARAMS, log_level="off")
    path = save_solution(solution=solution, path=tmp_path / "solution.lcm")
    expected = _coarse_panel(
        model=_coarse_model(budget=None, agent_width=2),
        solution=load_solution(path=path),
        initial_conditions=_INITIAL,
    )

    alive = expected.query("regime_name == 'alive'")
    assert not alive["nested_policy_fallback"].astype(bool).all()
    split = _coarse_panel(
        model=budgeted, solution=solution, initial_conditions=_INITIAL
    )
    automatic = _coarse_panel(
        model=_coarse_model(budget=_AMPLE_BUDGET, agent_width=2),
        solution=None,
        initial_conditions=_INITIAL,
    )
    assert_frame_equal(split, expected, check_exact=True)
    assert_frame_equal(automatic, expected, check_exact=True)


def test_chunk_admission_profiles_every_nested_replay_it_dispatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each replay runs an executable the admitted chunk plan has already sized.

    The stage's bytes cover at least the published policy the replay reads.
    """
    model = _coarse_model(budget=_AMPLE_BUDGET, agent_width=2)
    solution = model.solve(params=_PARAMS, log_level="off")
    largest_policy = max(
        sum(leaf.nbytes for leaf in jax.tree.leaves(policy))
        for policy in solution.replay_artifacts.values()
    )
    replays, plans = _record_replays_and_plans(monkeypatch)

    _coarse_panel(model=model, solution=solution, initial_conditions=_INITIAL)

    stages = [
        stage for stage in plans[0].profile.stages if stage.name == "core:nested_replay"
    ]
    # Two living periods; five agents in chunks of two.
    assert len(stages) == 2
    assert len(replays) == 2 * 3
    assert {id(replay) for replay in replays} == {
        id(stage.executable) for stage in stages
    }
    assert max(stage.reservation_bytes for stage in stages) >= largest_policy


def test_nested_replay_is_admitted_at_its_bound_and_refused_one_byte_below(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bytes a plan requires are the smallest budget that admits it.

    One byte less is refused with an error that names the budget, before any
    replay runs. The agent width is fixed, so no narrower chunk can fit instead.
    """
    n_agents = 4096
    initial_conditions = {
        "wealth": jnp.linspace(1.0, 29.0, n_agents),
        "illiquid": jnp.linspace(19.0, 1.0, n_agents),
        "age": jnp.full(n_agents, 20.0),
        "regime_id": jnp.zeros(n_agents, dtype=jnp.int32),
    }
    replays, plans = _record_replays_and_plans(monkeypatch)
    ample = _coarse_model(budget=_AMPLE_BUDGET, agent_width=n_agents)
    expected = _coarse_panel(
        model=ample,
        solution=ample.solve(params=_PARAMS, log_level="off"),
        initial_conditions=initial_conditions,
    )
    (required,) = plans[0].required_bytes.values()

    exact = _coarse_model(budget=required, agent_width=n_agents)
    actual = _coarse_panel(
        model=exact,
        solution=exact.solve(params=_PARAMS, log_level="off"),
        initial_conditions=initial_conditions,
    )
    assert_frame_equal(actual, expected, check_exact=True)

    below = _coarse_model(budget=required - 1, agent_width=n_agents)
    solution = below.solve(params=_PARAMS, log_level="off")
    replays.clear()
    with pytest.raises(ExecutionPlanningError, match=f"{required - 1} bytes"):
        _coarse_panel(
            model=below, solution=solution, initial_conditions=initial_conditions
        )
    assert not replays


def test_selling_a_depreciated_stock_completely_is_not_a_fallback() -> None:
    """An agent who wants no durable stock gets the off-grid choice, not the grid's.

    In the last living period the stock has no later use beyond its bequest, so
    poor agents sell all of it. Zero is an endpoint of the outer mesh, where the
    replay requires the declared law to reach the target exactly. The law
    `0.9 * stock + investment` reaches it if the product is rounded before the sum,
    and misses it by a rounding error if both are fused into one operation.
    """
    n_agents = 200
    model = _coarse_model(
        budget=None,
        agent_width=n_agents,
        outer_post_decision_function=_depreciated_stock,
    )
    panel = _coarse_panel(
        model=model,
        solution=model.solve(params=_PARAMS, log_level="off"),
        initial_conditions={
            "wealth": jnp.linspace(0.5, 3.0, n_agents),
            "illiquid": jnp.linspace(0.1, 19.0, n_agents),
            "age": jnp.full(n_agents, 20.0),
            "regime_id": jnp.zeros(n_agents, dtype=jnp.int32),
        },
    )

    alive = panel.query("regime_name == 'alive'")
    next_stock = 0.9 * alive["illiquid"] + alive["illiquid_investment"]
    sold_out = next_stock.abs() < 1e-5
    assert sold_out.any()
    assert not alive["nested_policy_fallback"].astype(bool).any()


def _solved_panel(
    *, model: Model, initial_conditions: UserInitialConditions
) -> pd.DataFrame:
    return _coarse_panel(
        model=model,
        solution=model.solve(params=_PARAMS, log_level="off"),
        initial_conditions=initial_conditions,
    )


def _stock_by_comparison(
    *, illiquid: ContinuousState, illiquid_investment: ContinuousAction
) -> ContinuousAction:
    """The standard law, written with a comparison."""
    return jnp.where(illiquid > 0.0, illiquid, 0.0) + illiquid_investment


def _stock_by_index(
    *, illiquid: ContinuousState, illiquid_investment: ContinuousAction
) -> ContinuousAction:
    """The standard law, written with an integer index into a table."""
    bracket = jnp.asarray(illiquid > 10.0, dtype=jnp.int32)
    return jnp.array([1.0, 1.0])[bracket] * illiquid + illiquid_investment


@pytest.mark.parametrize("budget", [None, _AMPLE_BUDGET])
@pytest.mark.parametrize("law", [_stock_by_comparison, _stock_by_index])
def test_a_law_may_compute_comparisons_and_integers(
    *, law: UserFunction, budget: int | None
) -> None:
    """Two ways to write one law of the outer state give the same panel."""
    plain, actual = (
        _solved_panel(
            model=_coarse_model(
                budget=budget, agent_width=5, outer_post_decision_function=function
            ),
            initial_conditions=_INITIAL,
        )
        for function in (toy.new_illiquid, law)
    )

    alive = actual.query("regime_name == 'alive'")
    assert not alive["nested_policy_fallback"].astype(bool).all()
    assert_frame_equal(actual, plain, check_exact=False, atol=_ATOL, rtol=_ATOL)


def _constant(illiquid: ContinuousState) -> FloatND:  # noqa: ARG001
    return jnp.float32(2.0)


def test_a_declared_function_with_a_constant_value_returns_an_array() -> None:
    value = _evaluate_rounding_each_operation(
        func=_constant, arguments=frozendict({"illiquid": jnp.arange(3.0)})
    )
    assert isinstance(value, jax.Array)
    assert value == 2.0


@categorical(ordered=False)
class _LateRegimeId:
    waiting: ScalarInt
    alive: ScalarInt
    dead: ScalarInt


def _no_utility(wealth: ContinuousState) -> FloatND:
    return 0.0 * wealth


def _simulate_after_waiting(
    *, wealth: tuple[float, ...], least_consumption: float, budget: int | None
) -> pd.DataFrame:
    """Return the choices of agents who reach the nested regime with `wealth`.

    They wait for one period without a choice, because initial conditions without a
    feasible grid action are refused. The action grids allow no sale of the durable
    stock and no consumption below `least_consumption`. Income is 5, so an agent has
    a feasible grid action if and only if `wealth + 5 >= least_consumption`.
    """
    liquid = LiquidMargin(
        state="wealth",
        action="consumption",
        resources="resources",
        post_decision_state="liquid_savings",
    )
    states = {"wealth": toy.WEALTH_GRID, "illiquid": toy.ILLIQUID_GRID}
    model = Model(
        regimes={
            "waiting": Regime(
                states=states,
                state_transitions={name: fixed_transition(name) for name in states},
                functions={"utility": _no_utility},
            ),
            "alive": NestedConsumptionSavingsRegime(
                states=states,
                state_transitions={
                    "wealth": toy.next_wealth,
                    "illiquid": toy.durable_transition,
                },
                actions={
                    "consumption": LinSpacedGrid(
                        start=least_consumption, stop=20.0, n_points=30
                    ),
                    "illiquid_investment": LinSpacedGrid(
                        start=0.0, stop=20.0, n_points=21
                    ),
                },
                functions={
                    "utility": toy.utility,
                    "new_illiquid": toy.new_illiquid,
                    "resources": toy.resources,
                    "liquid_savings": toy.liquid_savings,
                },
                constraints={
                    "borrowing_limit": post_decision_lower_bound(
                        margin=liquid, lower=0.0
                    )
                },
                solver=toy.build_solver(variant="n_nbegm", outer_search=_COARSE_MESH),
                liquid=liquid,
                outer_continuous=OuterContinuousMargin(
                    state="illiquid",
                    action="illiquid_investment",
                    post_decision_state="new_illiquid",
                    no_adjustment=outer_unchanged,
                ),
            ),
            "dead": Regime(states=states, functions={"utility": toy.terminal_utility}),
        },
        regime_id_class=_LateRegimeId,
        ages=AgeGrid(start=20, inclusive_stop=30, step="5Y"),
        initial_nodes={20: "waiting"},
        edges={"waiting": {"alive": 20}, "alive": {"dead": 25}},
        execution_config=ExecutionConfig(
            device_memory_bytes=budget, axis_widths={"agent": 2}
        ),
    )
    n_agents = len(wealth)
    panel = _solved_panel(
        model=model,
        initial_conditions={
            "wealth": jnp.array(wealth),
            "illiquid": jnp.zeros(n_agents),
            "age": jnp.full(n_agents, 20.0),
            "regime_id": jnp.full(n_agents, _LateRegimeId.waiting, dtype=jnp.int32),
        },
    )
    return panel.query("regime_name == 'alive'")


@pytest.mark.parametrize("budget", [None, _AMPLE_BUDGET])
def test_a_fallback_without_a_feasible_grid_action_raises(budget: int | None) -> None:
    """Wealth -6 is outside the solved policy, and no grid action is affordable."""
    with pytest.raises(NoFeasibleActionError, match=r"'alive', period 1, .*-6\.0"):
        _simulate_after_waiting(
            wealth=(10.0, -3.0, -6.0), least_consumption=0.1, budget=budget
        )


@pytest.mark.parametrize("budget", [None, _AMPLE_BUDGET])
def test_a_fallback_with_a_feasible_grid_action_is_kept(budget: int | None) -> None:
    """Wealth -3 is outside the solved policy, but 2 units can be spent."""
    alive = _simulate_after_waiting(
        wealth=(10.0, -3.0), least_consumption=0.1, budget=budget
    )
    assert alive["nested_policy_fallback"].astype(bool).tolist() == [False, True]
    spending = alive["consumption"] + alive["illiquid_investment"]
    assert (spending <= alive["wealth"] + toy.LABOUR_INCOME + _ATOL).all()


@pytest.mark.parametrize("budget", [None, _AMPLE_BUDGET])
def test_the_policy_read_needs_no_feasible_grid_action(budget: int | None) -> None:
    """Wealth 2 is inside the solved policy; 7 units do not buy the 8 of the grid."""
    alive = _simulate_after_waiting(
        wealth=(2.0, 2.5), least_consumption=8.0, budget=budget
    )
    assert not alive["nested_policy_fallback"].astype(bool).any()
    spending = alive["consumption"] + alive["illiquid_investment"]
    assert (spending <= alive["wealth"] + toy.LABOUR_INCOME + _ATOL).all()


_EARLY_STOCKS = IrregSpacedGrid(
    points=np.array([0.0, 2.0, 5.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]),
    off_grid="extrapolate",
)
_LATE_STOCKS = IrregSpacedGrid(
    points=np.array([0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 13.0, 16.0, 20.0]),
    off_grid="extrapolate",
)


def _stocks_at_age(age: float) -> IrregSpacedGrid:
    return _EARLY_STOCKS if age < 25 else _LATE_STOCKS


def _resources_with_transfer(
    *,
    wealth: ContinuousState,
    illiquid: ContinuousState,
    new_illiquid: ContinuousAction,
) -> FloatND:
    return 3.0 + toy.resources(
        wealth=wealth, illiquid=illiquid, new_illiquid=new_illiquid
    )


def _resources_at_age(age: float) -> UserFunction:
    return toy.resources if age < 25 else _resources_with_transfer


def _stock_law_at_age(age: float) -> UserFunction:
    return toy.new_illiquid if age < 25 else _depreciated_stock


def _is_late(age: float) -> bool:
    return age >= 25


@pytest.mark.parametrize(
    "outer_search", [_COARSE_MESH, None], ids=["continuous", "finite"]
)
@pytest.mark.parametrize("budget", [None, _AMPLE_BUDGET])
@pytest.mark.parametrize(
    ("dated_grid", "late_grid", "dated_functions", "late_functions"),
    [
        (AgeSpecializedGrid(build=_stocks_at_age), _LATE_STOCKS, {}, {}),
        (
            toy.ILLIQUID_GRID,
            toy.ILLIQUID_GRID,
            {
                "resources": AgeSpecializedFunction(
                    build=_resources_at_age, signature=_is_late
                )
            },
            {"resources": _resources_with_transfer},
        ),
        (
            toy.ILLIQUID_GRID,
            toy.ILLIQUID_GRID,
            {
                "new_illiquid": AgeSpecializedFunction(
                    build=_stock_law_at_age, signature=_is_late
                )
            },
            {"new_illiquid": _depreciated_stock},
        ),
    ],
    ids=["grid", "resources", "law"],
)
def test_the_replay_reads_the_grid_and_the_functions_of_its_period(
    *,
    dated_grid: Grid | AgeSpecializedGrid,
    late_grid: Grid,
    dated_functions: Mapping[str, AgeSpecializedFunction],
    late_functions: Mapping[str, UserFunction],
    budget: int | None,
    outer_search: AdaptiveOuterMesh | None,
) -> None:
    """At age 25 the replay uses what holds at age 25, not what holds at age 20.

    Age 25 is the last living period. A model that starts there, with one grid and
    one set of functions, solves the same problem, so agents with the same assets
    must choose the same actions.
    """
    config = ExecutionConfig(device_memory_bytes=budget, axis_widths={"agent": 5})
    model = toy.build_model(
        variant="n_nbegm",
        n_periods=3,
        outer_search=outer_search,
        illiquid_grid=dated_grid,
        extra_functions=dated_functions,
        execution_config=config,
    )
    panel = _solved_panel(model=model, initial_conditions=_INITIAL)
    actual = panel.query("regime_name == 'alive' and period == 1")
    n_agents = len(actual)

    late_model = toy.build_model(
        variant="n_nbegm",
        n_periods=2,
        outer_search=outer_search,
        illiquid_grid=late_grid,
        extra_functions=late_functions,
        execution_config=config,
    )
    late_panel = _solved_panel(
        model=late_model,
        initial_conditions={
            "wealth": jnp.asarray(actual["wealth"].to_numpy()),
            "illiquid": jnp.asarray(actual["illiquid"].to_numpy()),
            "age": jnp.full(n_agents, 20.0),
            "regime_id": jnp.zeros(n_agents, dtype=jnp.int32),
        },
    )
    expected = late_panel.query("regime_name == 'alive'")

    columns = ["consumption", "illiquid_investment", "value"]
    if outer_search is not None:
        columns = [*columns, "nested_policy_fallback"]
        assert not expected["nested_policy_fallback"].astype(bool).any()
    assert_frame_equal(
        actual[columns].reset_index(drop=True),
        expected[columns].reset_index(drop=True),
        check_exact=False,
        atol=_ATOL,
        rtol=_ATOL,
    )
