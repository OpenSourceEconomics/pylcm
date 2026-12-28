"""Plain DC-EGM simulation is policy-first.

The solve publishes each branch's conditional value and policy rows on the
endogenous resources grid. Simulation picks the discrete branch by the largest
interpolated conditional value and reads the winner's policy row at the
agent's resources, so the dense action-grid argmax (`decide()`, the
`"decision"` simulation program) is neither traced nor executed while every
agent's read is accepted. `DCEGM(replay="grid")` keeps the grid argmax and
serves as the reference route.
"""

import dataclasses
import os
import subprocess
import sys
import textwrap
from collections.abc import Callable, Hashable, Mapping
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

import _lcm.simulation.simulate as simulation
import lcm_examples.iskhakov_et_al_2017 as iskhakov
from _lcm.egm.published_policy import EGMSimPolicy
from _lcm.engine import PeriodRegimeSimulationData
from _lcm.simulation import host_operations
from _lcm.simulation.dissolution_route import DissolutionFallback
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.value_reads import PeriodSimulationReads
from _lcm.typing import PytreeValue, StatesPerRegime
from lcm import (
    AgeGrid,
    ConsumptionSavingsRegime,
    DiscreteGrid,
    ExecutionConfig,
    InitialNodes,
    IrregSpacedGrid,
    LinSpacedGrid,
    LiquidMargin,
    Model,
    NormalIIDProcess,
    Periods,
    Regime,
    categorical,
    fixed_transition,
    post_decision_lower_bound,
)
from lcm.persistence import load_solution, save_solution
from lcm.solver_api import SolutionResult
from lcm.solvers import DCEGM, EGM, RFCEnvelope
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    Int1D,
    ScalarInt,
)
from lcm_examples.iskhakov_et_al_2017 import CONSUMPTION_GRID, dead, get_edges
from tests.conftest import DECIMAL_PRECISION, invariance_tolerances
from tests.test_models.deterministic import base
from tests.test_models.deterministic.dcegm_variants import (
    DCEGM_SOLVER,
    dcegm_retirement,
    dcegm_working_life,
    get_full_params,
)

pytestmark = pytest.mark.slow

_N_PERIODS = 4
_REPO_ROOT = Path(__file__).resolve().parents[2]
_EGM_REGIMES = ("working_life", "retirement")


def _model(*, replay: str, execution_config: ExecutionConfig | None = None) -> Model:
    solver = dataclasses.replace(DCEGM_SOLVER, replay=replay)
    ages = AgeGrid(start=40, inclusive_stop=40 + (_N_PERIODS - 1) * 10, step="10Y")
    return Model(
        edges=get_edges(ages=ages),
        regimes={
            "working_life": dcegm_working_life.replace(solver=solver),
            "retirement": dcegm_retirement.replace(solver=solver),
            "dead": dead,
        },
        ages=ages,
        regime_id_class=base.RegimeId,
        initial_nodes={40: ("working_life", "retirement")},
        execution_config=ExecutionConfig()
        if execution_config is None
        else execution_config,
    )


def _initial_conditions(*, wealth: np.ndarray) -> dict[str, jnp.ndarray]:
    return {
        "wealth": jnp.asarray(wealth),
        "age": jnp.full(wealth.shape, 40.0),
        "regime_id": jnp.full(wealth.shape, base.RegimeId.working_life),
    }


def _decision_program_owners(*, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the regime of every executed `"decision"` simulation program."""
    running: list[str] = []
    executed: list[str] = []
    run_regime = simulation._simulate_regime_in_period
    run_program = simulation.execute_unit_program

    def record_regime(
        **kwargs: Any,  # noqa: PAN002 - forwards whatever the regime step receives
    ) -> tuple[
        PeriodRegimeSimulationData,
        StatesPerRegime,
        Int1D,
        Int1D,
        Int1D,
        Int1D,
        Int1D | None,
        Int1D | None,
        tuple[DissolutionFallback, ...],
        PeriodSimulationReads,
        SimulationMemory | None,
    ]:
        running.append(kwargs["regime_name"])
        try:
            return run_regime(**kwargs)
        finally:
            running.pop()

    def record_program(
        *,
        family: str,
        **kwargs: Any,  # noqa: PAN002 - forwards whatever the program receives
    ) -> tuple[PytreeValue, SimulationMemory | None]:
        if family == "decision":
            executed.append(running[-1])
        return run_program(family=family, **kwargs)

    monkeypatch.setattr(simulation, "_simulate_regime_in_period", record_regime)
    monkeypatch.setattr(simulation, "execute_unit_program", record_program)
    return executed


def _simulate(*, model: Model, wealth: np.ndarray) -> pd.DataFrame:
    return model.simulate(
        params=get_full_params(n_periods=_N_PERIODS),
        initial_conditions=_initial_conditions(wealth=wealth),
        seed=0,
        log_level="off",
    ).to_dataframe(use_categorical_codes=True)


_IN_SUPPORT_WEALTH = np.linspace(20.5, 180.5, 9)


def test_default_dcegm_simulate_does_not_run_the_grid_argmax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-support agents never reach the dense decision program of an EGM regime."""
    model = _model(replay="candidate")
    executed = _decision_program_owners(monkeypatch=monkeypatch)

    _simulate(model=model, wealth=_IN_SUPPORT_WEALTH)

    assert not set(executed) & set(_EGM_REGIMES), executed


def test_grid_replay_runs_the_grid_argmax(monkeypatch: pytest.MonkeyPatch) -> None:
    """Positive control: the spy sees the decision program on the grid route."""
    model = _model(replay="grid")
    executed = _decision_program_owners(monkeypatch=monkeypatch)

    _simulate(model=model, wealth=_IN_SUPPORT_WEALTH)

    assert set(_EGM_REGIMES) <= set(executed), executed


def _consumption_step() -> float:
    nodes = np.asarray(CONSUMPTION_GRID.to_jax())
    return float(np.max(np.diff(nodes)))


def _per_period_means(frame: pd.DataFrame) -> Mapping[int, tuple[float, float]]:
    alive = frame[frame["regime_name"].isin(_EGM_REGIMES)]
    grouped = alive.groupby("period")
    return {
        int(cast("int", period)): (
            float(group["consumption"].mean()),
            float(group["value"].mean()),
        )
        for period, group in grouped
    }


def test_budgeted_simulate_reads_the_policy_first_and_matches_unbudgeted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A device-memory budget admits the policy-first route and changes no result.

    The last agent starts beyond the published rows, so its period-0 read is
    rejected and the budgeted grid-argmax fallback runs as well.
    """
    wealth = np.append(_IN_SUPPORT_WEALTH, 1000.0)
    unbudgeted = _simulate(
        model=_model(
            replay="candidate",
            execution_config=ExecutionConfig(device_memory_bytes=None),
        ),
        wealth=wealth,
    )
    budgeted_model = _model(
        replay="candidate",
        execution_config=ExecutionConfig(device_memory_bytes=2**30),
    )
    executed = _decision_program_owners(monkeypatch=monkeypatch)

    budgeted = _simulate(model=budgeted_model, wealth=wealth)

    assert "working_life" in executed
    assert list(budgeted.columns) == list(unbudgeted.columns)
    for column in budgeted.columns:
        got, expected = budgeted[column].to_numpy(), unbudgeted[column].to_numpy()
        if np.issubdtype(expected.dtype, np.floating):
            rtol, atol = invariance_tolerances(expected)
            np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)
        else:
            np.testing.assert_array_equal(got, expected)


def test_policy_first_tracks_the_grid_route_within_the_action_grid_step() -> None:
    """Mean consumption and value agree with the grid route up to grid error.

    The grid route picks consumption on `CONSUMPTION_GRID`, so each of its
    choices is within one grid step `h` of the policy read (half a step from
    the continuous optimum, plus the read's own interpolation error). Wealth
    carries those differences forward one-for-one at zero interest, so after
    `t` periods the mean consumption gap is bounded by `(t + 1) * h`. The
    value gap is first-order in the action gap only through `u'(c) * h`
    along the path, and log utility at the sampled consumption keeps
    `u'(c) = 1 / c <= 1`, so the same `(t + 1) * h` bound applies to the
    mean value per period.
    """
    rng = np.random.default_rng(0)
    wealth = rng.uniform(20.0, 180.0, size=200)
    policy = _per_period_means(
        _simulate(model=_model(replay="candidate"), wealth=wealth)
    )
    grid = _per_period_means(_simulate(model=_model(replay="grid"), wealth=wealth))

    step = _consumption_step()
    assert policy.keys() == grid.keys()
    for period in policy:
        band = (period + 1) * step
        policy_c, policy_v = policy[period]
        grid_c, grid_v = grid[period]
        assert abs(policy_c - grid_c) <= band, (period, policy_c, grid_c, band)
        assert abs(policy_v - grid_v) <= band, (period, policy_v, grid_v, band)


def test_lookup_policy_on_default_dcegm_returns_the_simulated_decision() -> None:
    """`lookup_policy` answers on a default DC-EGM model with `simulate`'s choice.

    At every simulated working-life state, the looked-up labor supply equals the
    simulated one, and the looked-up consumption and value agree with the
    simulated ones up to the reassociation a different row count allows. The
    last agent starts beyond the published rows, so its period-0 read is
    rejected and both take the grid argmax there.
    """
    n_periods = 4
    model = iskhakov.get_dcegm_model(n_periods)
    params = iskhakov.get_params(n_periods=n_periods)
    solution = model.solve(params=params, log_level="off")
    wealth = np.append(np.linspace(5.0, 180.0, 12), 1000.0)
    frame = model.simulate(
        params=params,
        initial_conditions={
            "wealth": jnp.asarray(wealth),
            "age": jnp.full(wealth.shape, 40.0),
            "regime_id": jnp.full(wealth.shape, iskhakov.RegimeId.working_life),
        },
        solution=solution,
        seed=0,
        log_level="off",
    ).to_dataframe(use_categorical_codes=True)

    for period in (0, 1):
        rows = frame[
            (frame["period"] == period) & (frame["regime_name"] == "working_life")
        ]
        lookup = model.lookup_policy(
            params=params,
            solution=solution,
            period=period,
            regime_name="working_life",
            states={"wealth": jnp.asarray(rows["wealth"].to_numpy())},
            use_categorical_codes=True,
        )
        assert lookup.actions is not None
        np.testing.assert_array_equal(
            np.asarray(lookup.actions["labor_supply"]),
            rows["labor_supply"].to_numpy(),
        )
        for got, expected in (
            (lookup.actions["consumption"], rows["consumption"]),
            (lookup.value[..., 0], rows["value"]),
        ):
            reference = expected.to_numpy()
            rtol, atol = invariance_tolerances(reference)
            np.testing.assert_allclose(np.asarray(got), reference, rtol=rtol, atol=atol)


# Node-state DC-EGM: an IID process declared as a state is a node-valued row axis
# of the published policy. Simulated draws are continuous, so they fall between
# nodes; the read blends the two bracketing node rows linearly in the process
# coordinate, which is how the transition weights of an off-node value are formed.
# The shock enters resources only (a shock entering utility is refused at build),
# so every node row is the same policy of resources and the blend is exact.


@categorical(ordered=False)
class _NodeRegimeId:
    alive: ScalarInt
    done: ScalarInt


@categorical(ordered=True)
class _NodeHealth:
    bad: ScalarInt
    good: ScalarInt


_NODE_SAVINGS_GRID = IrregSpacedGrid(points=np.linspace(0.5, 6.0, 12))
_SHOCK = NormalIIDProcess(n_points=5, gauss_hermite=True, mu=0.0, sigma=1.0)


def _cost_resources(*, wealth: ContinuousState, shock: ContinuousState) -> FloatND:
    return wealth + 2.0 - 0.5 * shock


def _health_resources(*, wealth: ContinuousState, health: DiscreteState) -> FloatND:
    return wealth + 2.0 + 0.5 * health


def _health_cost_resources(
    *, wealth: ContinuousState, shock: ContinuousState, health: DiscreteState
) -> FloatND:
    return wealth + 2.0 - 0.5 * shock + 0.5 * health


def _log_utility(*, consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _inverse_log_marginal(*, marginal_continuation: FloatND) -> FloatND:
    return 1.0 / marginal_continuation


def _node_savings(*, resources: FloatND, consumption: ContinuousAction) -> FloatND:
    return resources - consumption


def _node_next_wealth(*, savings: FloatND) -> ContinuousState:
    return savings


def _node_bequest(*, wealth: ContinuousState) -> FloatND:
    return jnp.log(wealth)


def _health_bequest(*, wealth: ContinuousState, health: DiscreteState) -> FloatND:
    # `health` rides along into the terminal without changing the bequest.
    return jnp.log(wealth) + 0.0 * health


def _node_state_model(
    *,
    with_health: bool = False,
    execution_config: ExecutionConfig | None = None,
) -> Model:
    """Two-period DC-EGM source whose IID cost shock is a process state.

    The shock subtracts a cost from resources, so every node row is the same
    function of resources. `with_health` adds an ordinary discrete state raising
    resources by `0.5 * health`, a second, per-agent row axis. With log bequest
    utility and no discounting the optimum is `R / 2`.
    """
    functions = {
        "utility": _log_utility,
        "resources": _health_cost_resources if with_health else _cost_resources,
        "inverse_marginal_utility": _inverse_log_marginal,
    }
    states: dict[str, LinSpacedGrid | NormalIIDProcess | DiscreteGrid] = {
        "wealth": LinSpacedGrid(start=1.0, stop=5.0, n_points=5),
        "shock": _SHOCK,
    }
    transitions = {"wealth": {"done": _node_next_wealth}}
    done_states: dict[str, IrregSpacedGrid | DiscreteGrid] = {
        "wealth": _NODE_SAVINGS_GRID
    }
    if with_health:
        states["health"] = done_states["health"] = DiscreteGrid(
            category_class=_NodeHealth
        )
        transitions["health"] = {"done": fixed_transition("health")}
    alive = ConsumptionSavingsRegime(
        states=states,
        actions={"consumption": LinSpacedGrid(start=0.5, stop=6.0, n_points=12)},
        functions={**functions, "savings": _node_savings},
        state_transitions=transitions,
        liquid=LiquidMargin(
            state="wealth",
            action="consumption",
            resources="resources",
            post_decision_state="savings",
        ),
        solver=DCEGM(savings_grid=_NODE_SAVINGS_GRID, envelope=RFCEnvelope()),
    )
    return Model(
        regimes={
            "done": Regime(
                states=done_states,
                functions={
                    "utility": _health_bequest if with_health else _node_bequest
                },
            ),
            "alive": alive,
        },
        n_periods=2,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={"alive": {"done": Periods(values=(0,))}},
        regime_id_class=_NodeRegimeId,
        fixed_params={"discount_factor": 1.0},
        execution_config=ExecutionConfig()
        if execution_config is None
        else execution_config,
    )


def _simulate_node_state(*, model: Model, n_agents: int = 200) -> pd.DataFrame:
    """Period-0 rows of a panel whose shock draws are continuous (off node)."""
    rng = np.random.default_rng(0)
    initial_conditions = {
        "wealth": jnp.asarray(rng.uniform(1.0, 5.0, size=n_agents)),
        "shock": jnp.asarray(rng.standard_normal(n_agents)),
        "period": jnp.zeros(n_agents, dtype=jnp.int32),
        "regime_id": jnp.zeros(n_agents, dtype=jnp.int32),
    }
    if "health" in model.state_names(regime_name="alive"):
        initial_conditions["health"] = jnp.asarray(
            rng.integers(0, 2, size=n_agents), dtype=jnp.int32
        )
    frame = model.simulate(
        params={},
        initial_conditions=initial_conditions,
        seed=0,
        log_level="off",
    ).to_dataframe(use_categorical_codes=True)
    frame = frame.sort_values(["agent_id", "period"])
    return frame[frame["period"] == 0]


def test_node_state_dcegm_simulate_does_not_run_the_grid_argmax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off-node process draws are decided from the node rows, not the grid argmax."""
    model = _node_state_model()
    executed = _decision_program_owners(monkeypatch=monkeypatch)

    _simulate_node_state(model=model)

    assert "alive" not in executed, executed


@pytest.mark.parametrize("with_health", [False, True])
def test_node_state_dcegm_reads_the_euler_policy_at_off_node_draws(
    with_health: bool,  # noqa: FBT001
) -> None:
    """Consumption is the continuous optimum `R / 2`, not an action-grid point.

    The cost shock only shifts resources, so every node row is the same Euler
    policy of resources, and the blend of the two bracketing node rows reads it
    exactly. A further discrete state selects its own rows per agent alongside
    the blend.
    """
    first = _simulate_node_state(model=_node_state_model(with_health=with_health))

    shock = first["shock"].to_numpy(dtype=float)
    resources = first["wealth"].to_numpy(dtype=float) + 2.0 - 0.5 * shock
    if with_health:
        resources += 0.5 * first["health"].to_numpy(dtype=float)
    assert np.any(np.abs(np.remainder(resources, 1.0)) > 0.1)
    np.testing.assert_array_almost_equal(
        first["consumption"].to_numpy(dtype=float),
        resources / 2.0,
        decimal=DECIMAL_PRECISION,
    )


def test_budgeted_node_state_simulate_reads_the_policy_and_matches_unbudgeted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A device-memory budget admits the node-state policy read; results agree."""
    unbudgeted = _simulate_node_state(
        model=_node_state_model(
            execution_config=ExecutionConfig(device_memory_bytes=None),
        )
    )
    budgeted_model = _node_state_model(
        execution_config=ExecutionConfig(device_memory_bytes=2**30)
    )
    executed = _decision_program_owners(monkeypatch=monkeypatch)

    budgeted = _simulate_node_state(model=budgeted_model)

    assert "alive" not in executed, executed
    for column in ("consumption", "value", "wealth", "shock"):
        expected = unbudgeted[column].to_numpy(dtype=float)
        rtol, atol = invariance_tolerances(expected)
        np.testing.assert_allclose(
            budgeted[column].to_numpy(dtype=float), expected, rtol=rtol, atol=atol
        )


@categorical(ordered=False)
class _Work:
    no: ScalarInt
    yes: ScalarInt


def _work_resources(*, wealth: ContinuousState, work: DiscreteAction) -> FloatND:
    return wealth - 1.0 + 2.0 * work


def _work_utility(
    *, consumption: ContinuousAction, work: DiscreteAction, work_cost: FloatND
) -> FloatND:
    return jnp.log(consumption) - work_cost * work


def _work_branch_model(*, work_cost: float = 0.1) -> Model:
    """Two-period DC-EGM source whose `no`-work branch can be unaffordable.

    Not working leaves `wealth - 1` resources, which for `wealth < 1.5` lies
    below the savings floor `0.5`: no consumption is feasible on that branch.
    Working adds `2`, so with log bequest utility and no discounting the optimum
    of an agent left with only the work branch is `R / 2`.
    """
    alive = ConsumptionSavingsRegime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=5.0, n_points=5)},
        actions={
            "work": DiscreteGrid(category_class=_Work),
            "consumption": LinSpacedGrid(start=0.5, stop=6.0, n_points=12),
        },
        functions={
            "utility": _work_utility,
            "resources": _work_resources,
            "inverse_marginal_utility": _inverse_log_marginal,
            "savings": _node_savings,
        },
        state_transitions={"wealth": {"done": _node_next_wealth}},
        liquid=LiquidMargin(
            state="wealth",
            action="consumption",
            resources="resources",
            post_decision_state="savings",
        ),
        solver=DCEGM(savings_grid=_NODE_SAVINGS_GRID),
    )
    return Model(
        regimes={
            "done": Regime(
                states={"wealth": _NODE_SAVINGS_GRID},
                functions={"utility": _node_bequest},
            ),
            "alive": alive,
        },
        n_periods=2,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={"alive": {"done": Periods(values=(0,))}},
        regime_id_class=_NodeRegimeId,
        fixed_params={"discount_factor": 1.0, "work_cost": work_cost},
    )


def test_unaffordable_branch_does_not_send_agents_to_the_grid_argmax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A branch whose resources lie below the savings floor is dead, not unread.

    Its row read extrapolates below the row's support; that must not reject the
    agent, whose other branch decides it from the policy.
    """
    model = _work_branch_model()
    executed = _decision_program_owners(monkeypatch=monkeypatch)
    wealth = np.linspace(1.0, 5.0, 41)
    assert np.any(wealth - 1.0 < 0.5)

    frame = model.simulate(
        params={},
        initial_conditions={
            "wealth": jnp.asarray(wealth),
            "period": jnp.zeros(wealth.shape, dtype=jnp.int32),
            "regime_id": jnp.zeros(wealth.shape, dtype=jnp.int32),
        },
        seed=0,
        log_level="off",
    ).to_dataframe(use_categorical_codes=True)

    assert "alive" not in executed, executed
    first = frame[frame["period"] == 0].sort_values("agent_id")
    poor = first["wealth"].to_numpy(dtype=float) - 1.0 < 0.5
    assert np.all(first["work"].to_numpy()[poor] == _Work.yes)
    np.testing.assert_array_almost_equal(
        first["consumption"].to_numpy(dtype=float)[poor],
        (first["wealth"].to_numpy(dtype=float)[poor] + 1.0) / 2.0,
        decimal=DECIMAL_PRECISION,
    )


def test_budgeted_warm_simulate_reuses_the_policy_read_executable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second budgeted simulate lowers no policy-first read again.

    Each regime-period dispatches a copy of the regime bound to its unit
    executor; the read's executable must be keyed by the model's regime, the one
    chunk admission profiles, not by that per-dispatch copy.
    """
    model = _node_state_model(
        with_health=True,
        execution_config=ExecutionConfig(device_memory_bytes=2**30),
    )
    _simulate_node_state(model=model)
    lowered: list[str] = []
    lower = host_operations._lower_operation

    def record(
        *,
        function: Callable[..., PytreeValue],
        **kwargs: Any,  # noqa: PAN002 - forwards whatever the lowering receives
    ) -> jax.stages.Lowered:
        lowered.append(getattr(getattr(function, "func", function), "__name__", ""))
        return lower(function=function, **kwargs)

    monkeypatch.setattr(host_operations, "_lower_operation", record)

    _simulate_node_state(model=model)

    assert "_policy_first_body" not in lowered, lowered


def _producer_identity(regime: object) -> Hashable:  # noqa: PAN001 - any bound value
    return host_operations._bound_identity(regime)


def test_a_regime_bound_to_another_executor_keys_the_same_producer() -> None:
    """A dispatch copy differing only in its executor shares the producer key.

    A runtime regime bound for another compile width is such a copy; a producer
    that binds it must still find the model regime's executable. Any other
    difference keeps the keys apart.
    """
    model = _node_state_model()
    regime = model._regimes["alive"]
    bound = [
        model._runtime_regimes_for_shape(compile_batch_size=width)["alive"]
        for width in (1, 2)
    ]
    assert (
        bound[0].simulation.programs.executor is not regime.simulation.programs.executor
    )
    assert (
        bound[0].simulation.programs.executor
        is not bound[1].simulation.programs.executor
    )

    assert _producer_identity(bound[0]) == _producer_identity(regime)
    assert _producer_identity(bound[1]) == _producer_identity(regime)
    assert _producer_identity(
        dataclasses.replace(regime, name="other")
    ) != _producer_identity(regime)


@pytest.mark.parametrize("work_cost", [0.1, 40.0])
def test_constrained_segment_below_the_row_is_read_without_the_grid_argmax(
    *,
    monkeypatch: pytest.MonkeyPatch,
    work_cost: float,
) -> None:
    """Resources between the floor and a row's first node decide from the policy.

    Below the row's first (borrowing-constrained) node the branch still consumes
    everything above the floor, `R - floor`. An agent whose `no`-work branch
    lands there is decided without the grid argmax: by the work branch when work
    is cheap, and by the constrained `no`-work choice when work is costly
    enough to outweigh consuming almost nothing.
    """
    model = _work_branch_model(work_cost=work_cost)
    executed = _decision_program_owners(monkeypatch=monkeypatch)
    wealth = np.array([1.5 + 1e-6, 3.0])

    frame = model.simulate(
        params={},
        initial_conditions={
            "wealth": jnp.asarray(wealth),
            "period": jnp.zeros(wealth.shape, dtype=jnp.int32),
            "regime_id": jnp.zeros(wealth.shape, dtype=jnp.int32),
        },
        seed=0,
        log_level="off",
    ).to_dataframe(use_categorical_codes=True)

    assert "alive" not in executed, executed
    near_floor = frame[(frame["period"] == 0) & (frame["agent_id"] == 0)]
    work = int(near_floor["work"].iloc[0])
    consumption = float(near_floor["consumption"].iloc[0])
    if work_cost < 1.0:
        assert work == _Work.yes
        np.testing.assert_allclose(consumption, (wealth[0] + 1.0) / 2.0)
    else:
        assert work == _Work.no
        # The simulated wealth at the active precision: at float32 `1.5 + 1e-6`
        # rounds, and `R - floor` is exact against the stored value.
        held = float(near_floor["wealth"].iloc[0])
        np.testing.assert_allclose(consumption, held - 1.0 - 0.5, rtol=1e-6)


_TARGET_PARAMS_SCRIPT = textwrap.dedent(
    """
    import sys

    import jax
    import numpy as np

    from lcm import ExecutionConfig
    from tests.simulation.test_egm_policy_first_replay import (
        _IN_SUPPORT_WEALTH,
        _model,
        _simulate,
    )

    n_devices, out = int(sys.argv[1]), sys.argv[2]
    assert jax.device_count() == n_devices, jax.devices()

    model = _model(
        replay="candidate",
        execution_config=ExecutionConfig(device_memory_bytes=2**30),
    )
    placed = {
        name: model._regimes[name].solution.submesh_device_ids
        for name in ("working_life", "retirement")
    }
    if n_devices > 1:
        # The condition under test: `working_life` reads the params of its
        # transition target `retirement`, which sits on another device.
        assert placed["working_life"] != placed["retirement"], placed
    frame = _simulate(model=model, wealth=np.append(_IN_SUPPORT_WEALTH, 1000.0))

    def comparable(column):
        return column.astype(str) if column.dtype == object else column

    np.savez(
        out,
        **{column: comparable(frame[column].to_numpy()) for column in frame.columns},
    )
    print("TARGET-PARAMS-OK", placed)
    """
)


def _budgeted_simulation(*, n_devices: int, out: Path) -> dict[str, np.ndarray]:
    env = {
        **os.environ,
        "XLA_FLAGS": f"--xla_force_host_platform_device_count={n_devices}",
        "JAX_NUM_CPU_DEVICES": str(n_devices),
        "JAX_PLATFORMS": "cpu",
    }
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _TARGET_PARAMS_SCRIPT, str(n_devices), str(out)],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        env=env,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-4000:] + result.stdout[-2000:]
    assert "TARGET-PARAMS-OK" in result.stdout, result.stdout[-2000:]
    with np.load(out, allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}


def test_budgeted_reader_of_target_params_on_another_device_matches_one_device(
    tmp_path: Path,
) -> None:
    """A DC-EGM regime reads its transition target's params across devices.

    Under a device-memory budget every parameter root is committed to its
    regime's devices. `working_life` evaluates `retirement`'s transition law,
    so it needs `retirement`'s params on its own device: they must arrive as an
    admitted copy in its parameter view, and the simulated panel is bitwise the
    one-device panel.
    """
    reference = _budgeted_simulation(n_devices=1, out=tmp_path / "one-device.npz")
    placed = _budgeted_simulation(n_devices=2, out=tmp_path / "two-devices.npz")

    assert placed.keys() == reference.keys()
    for key, expected in reference.items():
        np.testing.assert_array_equal(placed[key], expected, err_msg=key)


# Plain EGM: log utility without discounting or interest. With `n` periods left,
# the terminal bequest period included, optimal consumption is `wealth / n` and the
# value is `n * log(wealth / n)`. An income received with the last transition makes
# the borrowing limit bind below `wealth = income` in the last decision period.
_EGM_WEALTH_GRID = LinSpacedGrid(start=0.5, stop=30.0, n_points=300)
_EGM_SAVINGS_GRID = LinSpacedGrid(start=0.0, stop=30.0, n_points=400)
_EGM_N_PERIODS = 5
_EGM_INCOME = 4.0


def _egm_next_wealth_with_income(*, savings: FloatND) -> ContinuousState:
    return savings + _EGM_INCOME


def _egm_savings(*, wealth: ContinuousState, consumption: ContinuousAction) -> FloatND:
    return wealth - consumption


def _egm_model(
    *,
    n_periods: int = _EGM_N_PERIODS,
    has_income: bool = False,
    execution_config: ExecutionConfig | None = None,
) -> Model:
    """Consumption--saving model solved by plain `EGM` on a coarse action grid."""
    liquid = LiquidMargin(
        state="wealth",
        action="consumption",
        resources="wealth",
        post_decision_state="savings",
    )
    return Model(
        regimes={
            "done": Regime(
                states={"wealth": LinSpacedGrid(start=0.05, stop=35.0, n_points=700)},
                functions={"utility": _node_bequest},
            ),
            "alive": ConsumptionSavingsRegime(
                states={"wealth": _EGM_WEALTH_GRID},
                actions={
                    "consumption": LinSpacedGrid(start=0.25, stop=30.0, n_points=12)
                },
                functions={"utility": _log_utility, "savings": _egm_savings},
                state_transitions={
                    "wealth": _egm_next_wealth_with_income
                    if has_income
                    else _node_next_wealth
                },
                constraints={
                    "borrowing": post_decision_lower_bound(margin=liquid, lower=0.0)
                },
                liquid=liquid,
                solver=EGM(savings_grid=_EGM_SAVINGS_GRID),
            ),
        },
        n_periods=n_periods,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={
            "alive": {
                "done": Periods(values=(n_periods - 2,)),
                **(
                    {"alive": Periods(values=tuple(range(n_periods - 2)))}
                    if n_periods > 2
                    else {}
                ),
            }
        },
        regime_id_class=_NodeRegimeId,
        fixed_params={"discount_factor": 1.0},
        execution_config=ExecutionConfig()
        if execution_config is None
        else execution_config,
    )


def _simulate_egm(
    *, model: Model, wealth: np.ndarray, solution: SolutionResult | None = None
) -> pd.DataFrame:
    """Living periods of a panel, sorted by agent and period."""
    frame = model.simulate(
        params={},
        initial_conditions={
            "wealth": jnp.asarray(wealth),
            "period": jnp.zeros(wealth.shape, dtype=jnp.int32),
            "regime_id": jnp.zeros(wealth.shape, dtype=jnp.int32),
        },
        solution=solution,
        seed=0,
        log_level="off",
    ).to_dataframe(use_categorical_codes=True)
    alive = frame[frame["regime_name"] == "alive"]
    return alive.sort_values(["agent_id", "period"]).reset_index(drop=True)


_EGM_WEALTH = np.linspace(10.0, 11.0, 101)


def test_egm_simulates_the_consumption_function_it_solved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Consumption and value are the closed form in every period, off every grid.

    The action grid has steps of 2.7, so its best point is far from the optimum
    and does not move with small differences in wealth.
    """
    executed = _decision_program_owners(monkeypatch=monkeypatch)

    frame = _simulate_egm(model=_egm_model(), wealth=_EGM_WEALTH)

    remaining = _EGM_N_PERIODS - frame["period"].to_numpy()
    optimum = frame["wealth"].to_numpy(dtype=float) / remaining
    np.testing.assert_allclose(frame["consumption"], optimum, rtol=2e-3)
    np.testing.assert_allclose(frame["value"], remaining * np.log(optimum), rtol=2e-3)
    first = frame.loc[frame["period"] == 0, "consumption"].to_numpy(dtype=float)
    slope = np.polyfit(_EGM_WEALTH, first, 1)[0]
    np.testing.assert_allclose(slope, 1.0 / _EGM_N_PERIODS, rtol=1e-2)
    assert "alive" not in executed, executed


def test_egm_consumes_all_wealth_where_the_borrowing_limit_binds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Consumption is `min(wealth, (wealth + income) / 2)`, the kink included.

    The first agent starts below the wealth grid and the kink lies between two
    wealth nodes.
    """
    executed = _decision_program_owners(monkeypatch=monkeypatch)
    wealth = np.array([0.3, 0.5, 2.2, 3.9, 3.99, 4.0, 4.01, 4.1, 7.7, 25.0])

    frame = _simulate_egm(model=_egm_model(n_periods=2, has_income=True), wealth=wealth)

    consumption = np.minimum(wealth, (wealth + _EGM_INCOME) / 2.0)
    value = np.log(consumption) + np.log(wealth - consumption + _EGM_INCOME)
    np.testing.assert_allclose(frame["consumption"], consumption, rtol=2e-3)
    binding = wealth < _EGM_INCOME - 0.05
    np.testing.assert_array_equal(
        frame["consumption"].to_numpy()[binding], frame["wealth"].to_numpy()[binding]
    )
    np.testing.assert_allclose(frame["value"], value, atol=2e-3)
    assert "alive" not in executed, executed


def test_egm_agent_above_the_solved_wealth_takes_the_action_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wealth above the last solved point has no consumption to read."""
    executed = _decision_program_owners(monkeypatch=monkeypatch)
    model = _egm_model(n_periods=2)

    frame = _simulate_egm(model=model, wealth=np.array([10.0, 500.0]))

    nodes = np.linspace(0.25, 30.0, 12)
    np.testing.assert_allclose(frame["consumption"].iloc[0], 5.0, rtol=2e-3)
    np.testing.assert_allclose(
        np.min(np.abs(nodes - frame["consumption"].iloc[1])), 0.0, atol=1e-5
    )
    assert "alive" in executed


def test_egm_publishes_one_policy_row_per_decision_period() -> None:
    """The terminal regime, solved without `EGM`, publishes no policy."""
    solution = _egm_model().solve(params={}, log_level="off")

    rows = {
        (ref.step, ref.regime): payload
        for ref, payload in solution.replay_artifacts.items()
    }

    assert set(rows) == {(period, "alive") for period in range(_EGM_N_PERIODS - 1)}
    for payload in rows.values():
        assert isinstance(payload, EGMSimPolicy)
        for leaf in jax.tree.leaves(payload):
            assert leaf.shape == (400,)
        np.testing.assert_allclose(
            payload.endog_grid - payload.policy,
            np.asarray(_EGM_SAVINGS_GRID.to_jax()),
            atol=1e-4,
        )


@pytest.mark.parametrize("variant", ["budget", "host", "disk"])
def test_egm_simulates_alike_under_a_budget_and_every_storage(
    *, variant: str, tmp_path: Path
) -> None:
    """A device-memory budget or another value storage changes no result.

    The last agent has no policy to read, so the action-grid search runs too.
    """
    wealth = np.append(_EGM_WEALTH, 500.0)
    config = {
        "budget": ExecutionConfig(device_memory_bytes=2**30),
        "host": ExecutionConfig(value_storage="host"),
        "disk": ExecutionConfig(value_storage=tmp_path),
    }[variant]
    expected = _simulate_egm(
        model=_egm_model(execution_config=ExecutionConfig(device_memory_bytes=None)),
        wealth=wealth,
    )

    actual = _simulate_egm(model=_egm_model(execution_config=config), wealth=wealth)

    for column in ("wealth", "consumption", "value"):
        reference = expected[column].to_numpy(dtype=float)
        rtol, atol = invariance_tolerances(reference)
        np.testing.assert_allclose(actual[column], reference, rtol=rtol, atol=atol)


def test_a_saved_egm_policy_simulates_in_a_fresh_model(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model that loads the archive has never solved."""
    source = _egm_model()
    solution = source.solve(params={}, log_level="off")
    expected = _simulate_egm(model=source, wealth=_EGM_WEALTH, solution=solution)
    restored = load_solution(
        path=save_solution(solution=solution, path=tmp_path / "egm.lcm")
    )
    executed = _decision_program_owners(monkeypatch=monkeypatch)

    actual = _simulate_egm(model=_egm_model(), wealth=_EGM_WEALTH, solution=restored)

    pd.testing.assert_frame_equal(actual, expected)
    assert "alive" not in executed, executed


def test_lookup_policy_on_egm_returns_the_simulated_decision() -> None:
    """`lookup_policy` answers at simulated states with `simulate`'s decision."""
    model = _egm_model()
    solution = model.solve(params={}, log_level="off")
    frame = _simulate_egm(model=model, wealth=_EGM_WEALTH, solution=solution)
    rows = frame[frame["period"] == 1]

    lookup = model.lookup_policy(
        params={},
        solution=solution,
        period=1,
        regime_name="alive",
        states={"wealth": jnp.asarray(rows["wealth"].to_numpy())},
    )

    assert lookup.actions is not None
    for got, expected in (
        (lookup.actions["consumption"], rows["consumption"]),
        (lookup.value[..., 0], rows["value"]),
    ):
        reference = expected.to_numpy(dtype=float)
        rtol, atol = invariance_tolerances(reference)
        np.testing.assert_allclose(np.asarray(got), reference, rtol=rtol, atol=atol)
