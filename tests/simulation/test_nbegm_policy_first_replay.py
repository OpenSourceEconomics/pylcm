"""NB-EGM simulation is policy-first.

A regime solved by `NBEGM` with a state besides its liquid state publishes the
optimal consumption on its state grid every period. Simulation reads that policy
at each agent's realized state: linear in the liquid state, and, for a process
state between its nodes, linear in the node coordinate, the rule the process's
transition weights follow off node. The dense action-grid argmax (`decide()`,
the `"decision"` simulation program) then runs only for agents whose read is
rejected, for example a liquid state outside the published grid.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from _lcm.egm.published_policy import NBEGMGridPolicy
from lcm import (
    ConsumptionSavingsRegime,
    DiscreteGrid,
    ExecutionConfig,
    InitialNodes,
    IrregSpacedGrid,
    LinSpacedGrid,
    LiquidMargin,
    Model,
    Periods,
    PeriodSpecializedFunction,
    PeriodSpecializedGrid,
    Regime,
    affine_breakpoint,
    categorical,
    fixed_transition,
    piecewise_affine,
    post_decision_lower_bound,
)
from lcm.persistence import load_solution, save_solution
from lcm.solver_api import (
    SIMULATION_POLICY,
    PersistencePolicy,
    ResultRetention,
    SolutionResult,
)
from lcm.solvers import DCEGM, EGM, NBEGM
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    ScalarInt,
    UserFunction,
)
from tests.conftest import DECIMAL_PRECISION, invariance_tolerances
from tests.simulation.test_egm_policy_first_replay import (
    _NODE_SAVINGS_GRID,
    _SHOCK,
    _cost_resources,
    _decision_program_owners,
    _egm_next_wealth_with_income,
    _health_bequest,
    _health_resources,
    _inverse_log_marginal,
    _log_utility,
    _node_bequest,
    _node_next_wealth,
    _node_savings,
    _NodeHealth,
    _NodeRegimeId,
)

pytestmark = pytest.mark.slow

_WEALTH_GRID = LinSpacedGrid(start=1.0, stop=5.0, n_points=5)
_WORK_INCOME = 1.5
_WORK_DISUTILITY = 0.4


@categorical(ordered=False)
class _Work:
    no: ScalarInt
    yes: ScalarInt


def _work_resources(
    *, wealth: ContinuousState, health: DiscreteState, work: DiscreteAction
) -> FloatND:
    return wealth + 2.0 + 0.5 * health + _WORK_INCOME * work


def _work_utility(*, consumption: ContinuousAction, work: DiscreteAction) -> FloatND:
    return jnp.log(consumption) - _WORK_DISUTILITY * work


def _nbegm_model(
    *, ride: str, execution_config: ExecutionConfig | None = None
) -> Model:
    """Two-period NB-EGM source with one ride-along state besides wealth.

    `ride="health"` adds a discrete state raising resources by `0.5 * health`;
    `ride="work"` adds to that a work choice raising resources by `1.5` at a
    utility cost of `0.4`; `ride="shock"` adds an IID process state subtracting
    `0.5 * shock`. With log utility, log bequest utility and no discounting the
    optimum given the work choice is `R / 2`.
    """
    actions: dict[str, LinSpacedGrid | DiscreteGrid] = {
        "consumption": LinSpacedGrid(start=0.5, stop=6.0, n_points=12)
    }
    utility = _log_utility
    if ride in {"health", "work"}:
        states = {
            "wealth": _WEALTH_GRID,
            "health": DiscreteGrid(category_class=_NodeHealth),
        }
        resources = _health_resources
        done_states = {"wealth": _NODE_SAVINGS_GRID, "health": states["health"]}
        transitions = {
            "wealth": {"done": _node_next_wealth},
            "health": {"done": fixed_transition("health")},
        }
        bequest = _health_bequest
        if ride == "work":
            actions["work"] = DiscreteGrid(category_class=_Work)
            resources = _work_resources
            utility = _work_utility
    else:
        states = {"wealth": _WEALTH_GRID, "shock": _SHOCK}
        resources = _cost_resources
        done_states = {"wealth": _NODE_SAVINGS_GRID}
        transitions = {"wealth": {"done": _node_next_wealth}}
        bequest = _node_bequest
    alive = ConsumptionSavingsRegime(
        states=states,
        actions=actions,
        functions={
            "utility": utility,
            "resources": resources,
            "inverse_marginal_utility": _inverse_log_marginal,
            "savings": _node_savings,
        },
        state_transitions=transitions,
        liquid=LiquidMargin(
            state="wealth",
            action="consumption",
            resources="resources",
            post_decision_state="savings",
        ),
        solver=NBEGM(savings_grid=_NODE_SAVINGS_GRID),
    )
    return Model(
        regimes={
            "done": Regime(states=done_states, functions={"utility": bequest}),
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


def _initial_conditions(
    *, ride: str, n_agents: int, wealth: np.ndarray | None = None
) -> dict[str, jnp.ndarray]:
    rng = np.random.default_rng(0)
    if wealth is None:
        wealth = rng.uniform(1.0, 5.0, size=n_agents)
    conditions = {
        "wealth": jnp.asarray(wealth),
        "period": jnp.zeros(wealth.shape, dtype=jnp.int32),
        "regime_id": jnp.zeros(wealth.shape, dtype=jnp.int32),
    }
    if ride in {"health", "work"}:
        conditions["health"] = jnp.asarray(
            rng.integers(0, 2, size=wealth.shape), dtype=jnp.int32
        )
    else:
        conditions["shock"] = jnp.asarray(rng.standard_normal(wealth.shape))
    return conditions


def _simulate(
    *,
    model: Model,
    ride: str,
    n_agents: int = 200,
    solution: SolutionResult | None = None,
) -> pd.DataFrame:
    """Panel of a simulate run, sorted by agent and period."""
    frame = model.simulate(
        params={},
        initial_conditions=_initial_conditions(ride=ride, n_agents=n_agents),
        seed=0,
        log_level="off",
        solution=solution,
    ).to_dataframe(use_categorical_codes=True)
    return frame.sort_values(["agent_id", "period"]).reset_index(drop=True)


def _resources(*, first: pd.DataFrame, ride: str) -> np.ndarray:
    wealth = first["wealth"].to_numpy(dtype=float)
    if ride == "health":
        return wealth + 2.0 + 0.5 * first["health"].to_numpy(dtype=float)
    return wealth + 2.0 - 0.5 * first["shock"].to_numpy(dtype=float)


@pytest.mark.parametrize("ride", ["health", "work", "shock"])
def test_default_nbegm_simulate_does_not_run_the_grid_argmax(
    *, ride: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Agents inside the published state grid never reach the decision program."""
    model = _nbegm_model(ride=ride)
    executed = _decision_program_owners(monkeypatch=monkeypatch)

    _simulate(model=model, ride=ride)

    assert "alive" not in executed, executed


def test_an_agent_off_the_published_grid_takes_the_grid_argmax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive control: a liquid state beyond the state grid runs the fallback."""
    model = _nbegm_model(ride="health")
    executed = _decision_program_owners(monkeypatch=monkeypatch)
    wealth = np.array([1.5, 3.25, 9.0])

    model.simulate(
        params={},
        initial_conditions=_initial_conditions(
            ride="health", n_agents=3, wealth=wealth
        ),
        seed=0,
        log_level="off",
    )

    assert "alive" in executed, executed


def test_nbegm_reads_the_euler_policy_between_wealth_nodes() -> None:
    """Consumption is the continuous optimum `R / 2`, and savings carry it forward.

    With a discrete ride-along state the solve publishes `R / 2` at every
    state-grid node, so the linear read in wealth is exact between nodes. Next
    period's wealth is the savings of the same consumption the agent reports.
    """
    frame = _simulate(model=_nbegm_model(ride="health"), ride="health")
    first = frame[frame["period"] == 0]
    second = frame[frame["period"] == 1]
    resources = _resources(first=first, ride="health")
    consumption = first["consumption"].to_numpy(dtype=float)

    assert np.any(
        np.abs(np.remainder(first["wealth"].to_numpy(dtype=float), 1.0)) > 0.1
    )
    np.testing.assert_array_almost_equal(
        consumption, resources / 2.0, decimal=DECIMAL_PRECISION
    )
    np.testing.assert_array_almost_equal(
        second["wealth"].to_numpy(dtype=float),
        resources - consumption,
        decimal=DECIMAL_PRECISION,
    )


def test_work_choice_follows_the_larger_published_branch_value() -> None:
    """The branch whose published value reads larger wins, with its own policy.

    The solve publishes each work choice's conditional value and consumption on
    the state grid. Each agent reads both values linearly in wealth at its
    health row, takes the larger, and consumes that branch's policy read the same
    way. Both choices occur in the panel, and the budget is the chosen branch's.
    """
    model = _nbegm_model(ride="work")
    solution = model.solve(params={}, log_level="off")
    (policy,) = solution.replay_artifacts.values()
    assert isinstance(policy, NBEGMGridPolicy)
    assert policy.state_names == ("health", "wealth")
    assert policy.branch_value is not None
    assert policy.branch_inner_action is not None
    frame = _simulate(model=model, ride="work", solution=solution)
    first = frame[frame["period"] == 0]
    second = frame[frame["period"] == 1]

    wealth_nodes = np.asarray(_WEALTH_GRID.to_jax(), dtype=float)
    wealth = first["wealth"].to_numpy(dtype=float)
    health = first["health"].to_numpy()

    def read(bank: FloatND) -> np.ndarray:
        return np.stack(
            [
                np.array(
                    [
                        np.interp(at, wealth_nodes, branch[row])
                        for at, row in zip(wealth, health, strict=True)
                    ]
                )
                for branch in np.asarray(bank, dtype=float)
            ]
        )

    work = first["work"].to_numpy()
    expected_work = np.argmax(read(policy.branch_value), axis=0)
    expected_consumption = read(policy.branch_inner_action)[
        expected_work, np.arange(work.size)
    ]
    consumption = first["consumption"].to_numpy(dtype=float)

    assert set(np.unique(work)) == {0, 1}
    np.testing.assert_array_equal(work, expected_work)
    np.testing.assert_array_almost_equal(
        consumption, expected_consumption, decimal=DECIMAL_PRECISION
    )
    np.testing.assert_array_almost_equal(
        second["wealth"].to_numpy(dtype=float),
        _resources(first=first, ride="health") + _WORK_INCOME * work - consumption,
        decimal=DECIMAL_PRECISION,
    )


def test_lookup_policy_on_nbegm_returns_the_simulated_decision() -> None:
    """`lookup_policy` answers at simulated states with `simulate`'s decision."""
    model = _nbegm_model(ride="work")
    solution = model.solve(params={}, log_level="off")
    frame = _simulate(model=model, ride="work", solution=solution)
    first = frame[frame["period"] == 0]

    lookup = model.lookup_policy(
        params={},
        solution=solution,
        period=0,
        regime_name="alive",
        states={
            "wealth": jnp.asarray(first["wealth"].to_numpy()),
            "health": jnp.asarray(first["health"].to_numpy(), dtype=jnp.int32),
        },
        use_categorical_codes=True,
    )

    assert lookup.actions is not None
    np.testing.assert_array_equal(
        np.asarray(lookup.actions["work"]), first["work"].to_numpy()
    )
    for got, expected in (
        (lookup.actions["consumption"], first["consumption"]),
        (lookup.value[..., 0], first["value"]),
    ):
        reference = expected.to_numpy(dtype=float)
        rtol, atol = invariance_tolerances(reference)
        np.testing.assert_allclose(np.asarray(got), reference, rtol=rtol, atol=atol)


def test_off_node_draw_reads_the_bilinear_blend_of_the_published_policy() -> None:
    """An off-node draw blends its two bracketing node policies, each linear in wealth.

    The published policy holds one consumption per (shock node, wealth node).
    An agent at wealth coordinate `i + u` and shock coordinate `j + v` reads
    `sum (1 - u | u) (1 - v | v) c[j | j + 1, i | i + 1]`; the shock coordinate
    extrapolates along the edge segment beyond the outer nodes, as the transition
    weights of an off-node process value do. Next period's wealth is the savings
    of the same consumption the agent reports.
    """
    model = _nbegm_model(ride="shock")
    solution = model.solve(params={}, log_level="off")
    (policy,) = solution.replay_artifacts.values()
    assert isinstance(policy, NBEGMGridPolicy)
    assert policy.state_names == ("shock", "wealth")
    frame = _simulate(model=model, ride="shock", solution=solution)
    first = frame[frame["period"] == 0]
    second = frame[frame["period"] == 1]

    published = np.asarray(policy.action, dtype=float)
    nodes = np.asarray(_SHOCK.get_gridpoints(), dtype=float)
    wealth_nodes = np.asarray(_WEALTH_GRID.to_jax(), dtype=float)
    shock = first["shock"].to_numpy(dtype=float)
    wealth = first["wealth"].to_numpy(dtype=float)
    j = np.clip(np.searchsorted(nodes, shock, side="right") - 1, 0, nodes.size - 2)
    v = (shock - nodes[j]) / (nodes[j + 1] - nodes[j])
    i = np.clip(
        np.searchsorted(wealth_nodes, wealth, side="right") - 1,
        0,
        wealth_nodes.size - 2,
    )
    u = (wealth - wealth_nodes[i]) / (wealth_nodes[i + 1] - wealth_nodes[i])
    expected = (1.0 - v) * (
        (1.0 - u) * published[j, i] + u * published[j, i + 1]
    ) + v * ((1.0 - u) * published[j + 1, i] + u * published[j + 1, i + 1])
    consumption = first["consumption"].to_numpy(dtype=float)

    assert np.any(np.min(np.abs(shock[:, None] - nodes[None, :]), axis=1) > 0.1)
    assert np.any(np.abs(shock) > nodes[-1])
    np.testing.assert_array_almost_equal(
        consumption, expected, decimal=DECIMAL_PRECISION
    )
    np.testing.assert_array_almost_equal(
        second["wealth"].to_numpy(dtype=float),
        _resources(first=first, ride="shock") - consumption,
        decimal=DECIMAL_PRECISION,
    )


def test_budgeted_nbegm_simulate_reads_the_policy_and_matches_unbudgeted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A device-memory budget admits the NB-EGM policy read; results agree."""
    unbudgeted = _simulate(
        model=_nbegm_model(
            ride="shock", execution_config=ExecutionConfig(device_memory_bytes=None)
        ),
        ride="shock",
    )
    budgeted_model = _nbegm_model(
        ride="shock", execution_config=ExecutionConfig(device_memory_bytes=2**30)
    )
    executed = _decision_program_owners(monkeypatch=monkeypatch)

    budgeted = _simulate(model=budgeted_model, ride="shock")

    assert "alive" not in executed, executed
    for column in ("consumption", "value", "wealth", "shock"):
        expected = unbudgeted[column].to_numpy(dtype=float)
        rtol, atol = invariance_tolerances(expected)
        np.testing.assert_allclose(
            budgeted[column].to_numpy(dtype=float), expected, rtol=rtol, atol=atol
        )


def test_saved_nbegm_policy_simulates_in_a_fresh_model(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A saved NB-EGM policy is model-verifiable and replays after loading.

    The model that loads the archive has never solved, so its declarations alone
    reconstruct the policy's layout.
    """
    source_model = _nbegm_model(ride="shock")
    solution = source_model.solve(
        params={},
        log_level="off",
        retention=ResultRetention.ALL_PERSISTABLE_ARTIFACTS,
    )
    policy_refs = tuple(
        ref for ref in solution.replay_artifacts if ref.key == SIMULATION_POLICY
    )
    descriptors = solution.metadata.artifact_descriptors
    assert policy_refs
    assert all(
        type(solution.replay_artifacts[ref]) is NBEGMGridPolicy for ref in policy_refs
    )
    assert all(
        descriptors[ref].persistence is PersistencePolicy.MODEL_VERIFIABLE
        for ref in policy_refs
    )
    expected = _simulate(model=source_model, ride="shock", solution=solution)

    restored = load_solution(
        path=save_solution(solution=solution, path=tmp_path / "nbegm.lcm")
    )
    fresh_model = _nbegm_model(ride="shock")
    executed = _decision_program_owners(monkeypatch=monkeypatch)
    actual = _simulate(model=fresh_model, ride="shock", solution=restored)

    assert "alive" not in executed, executed
    assert_frame_equal(actual, expected)


# A budget with a jump: resources are `wealth + 3`, plus a transfer of 1 below the
# asset limit. Many agents save up to just below the limit to receive the transfer
# next period, so a linear read of next period's value across the limit misses it.
_JUMP_GRID = LinSpacedGrid(start=0.0, stop=20.0, n_points=81)
_JUMP_DISCOUNT = 0.5
_JUMP_BEQUEST_SLOPE = 0.125


@piecewise_affine(
    output="transfer",
    variable="wealth",
    breakpoints=(affine_breakpoint(threshold="limit", kind="jump", equality="above"),),
)
def _transfer(*, wealth: ContinuousState, limit: float) -> FloatND:
    return jnp.where(wealth < limit, 1.0, 0.0)


def _jump_resources(*, wealth: ContinuousState, transfer: FloatND) -> FloatND:
    return wealth + 3.0 + transfer


def _jump_work_resources(
    *, wealth: ContinuousState, transfer: FloatND, work: DiscreteAction
) -> FloatND:
    return wealth + 3.0 + transfer + _WORK_INCOME * work


def _jump_utility(*, consumption: ContinuousAction, health: DiscreteState) -> FloatND:
    return jnp.log(consumption) - 0.1 * health


def _jump_work_utility(
    *, consumption: ContinuousAction, health: DiscreteState, work: DiscreteAction
) -> FloatND:
    return jnp.log(consumption) - 0.1 * health - _WORK_DISUTILITY * work


def _jump_bequest(*, wealth: ContinuousState) -> FloatND:
    return _JUMP_BEQUEST_SLOPE * wealth


def _jump_model(
    *, has_work: bool, execution_config: ExecutionConfig | None = None
) -> Model:
    """Two decision periods with the asset-limit transfer and a health state."""
    actions: dict[str, LinSpacedGrid | DiscreteGrid] = {
        "consumption": LinSpacedGrid(start=0.01, stop=25.0, n_points=50)
    }
    if has_work:
        actions["work"] = DiscreteGrid(category_class=_Work)
    alive = ConsumptionSavingsRegime(
        states={
            "wealth": _JUMP_GRID,
            "health": DiscreteGrid(category_class=_NodeHealth),
        },
        actions=actions,
        functions={
            "transfer": _transfer,
            "utility": _jump_work_utility if has_work else _jump_utility,
            "resources": _jump_work_resources if has_work else _jump_resources,
            "inverse_marginal_utility": _inverse_log_marginal,
            "savings": _node_savings,
        },
        state_transitions={
            "wealth": _node_next_wealth,
            "health": {"alive": fixed_transition("health")},
        },
        liquid=LiquidMargin(
            state="wealth",
            action="consumption",
            resources="resources",
            post_decision_state="savings",
        ),
        solver=NBEGM(savings_grid=LinSpacedGrid(start=0.0, stop=20.0, n_points=401)),
    )
    return Model(
        regimes={
            "done": Regime(
                states={"wealth": _JUMP_GRID}, functions={"utility": _jump_bequest}
            ),
            "alive": alive,
        },
        n_periods=3,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={"alive": {"alive": Periods(values=(0,)), "done": Periods(values=(1,))}},
        regime_id_class=_NodeRegimeId,
        fixed_params={"discount_factor": _JUMP_DISCOUNT},
        execution_config=ExecutionConfig()
        if execution_config is None
        else execution_config,
    )


def _jump_simulate(
    *,
    model: Model,
    wealth: np.ndarray,
    limit: float,
    solution: SolutionResult | None = None,
) -> pd.DataFrame:
    """First-period rows of healthy (`health = 0`) agents, one per wealth."""
    frame = model.simulate(
        params={"alive": {"transfer": {"limit": limit}}},
        initial_conditions={
            "wealth": jnp.asarray(wealth),
            "health": jnp.zeros(wealth.shape, dtype=jnp.int32),
            "period": jnp.zeros(wealth.shape, dtype=jnp.int32),
            "regime_id": jnp.zeros(wealth.shape, dtype=jnp.int32),
        },
        solution=solution,
        seed=0,
        log_level="off",
    ).to_dataframe(use_categorical_codes=True)
    first = frame[frame["period"] == 0]
    return first.sort_values("agent_id").reset_index(drop=True)


def _jump_reference_value(
    *, wealth: np.ndarray, limit: float, has_work: bool
) -> np.ndarray:
    """First-period value from closed-form last-decision values and a dense search.

    With one decision left, consumption is `min(resources, 1 / slope)` for the
    discounted bequest slope. The first decision maximizes over 200,001 savings
    levels and the level just below the asset limit.
    """
    slope = _JUMP_DISCOUNT * _JUMP_BEQUEST_SLOPE
    savings = np.append(np.linspace(0.0, 20.0, 200_001), limit - 1e-9)

    def resources(*, at: np.ndarray, work: int) -> np.ndarray:
        return at + 3.0 + (at < limit) + _WORK_INCOME * work

    choices = (0, 1) if has_work else (0,)
    last = np.max(
        [
            np.log(np.minimum(cash, 1.0 / slope))
            + slope * np.maximum(cash - 1.0 / slope, 0.0)
            - _WORK_DISUTILITY * work
            for work in choices
            for cash in (resources(at=savings, work=work),)
        ],
        axis=0,
    )
    best = np.full(wealth.shape, -np.inf)
    for work in choices:
        for agent, cash in enumerate(resources(at=wealth, work=work)):
            affordable = savings < cash
            value = (
                np.log(cash - savings[affordable])
                + _JUMP_DISCOUNT * last[affordable]
                - _WORK_DISUTILITY * work
            )
            best[agent] = max(best[agent], value.max())
    return best


@pytest.mark.parametrize("has_work", [False, True])
def test_reported_value_at_a_wealth_node_is_the_solved_value(*, has_work: bool) -> None:
    """An agent on a node reports the solved value, also when it saves to the jump."""
    model = _jump_model(has_work=has_work)
    limit = 0.75
    solution = model.solve(
        params={"alive": {"transfer": {"limit": limit}}}, log_level="off"
    )
    nodes = np.asarray(_JUMP_GRID.to_jax())

    first = _jump_simulate(model=model, wealth=nodes, limit=limit, solution=solution)

    solved = np.asarray(solution.values[0]["alive"])[0, :, 0]
    np.testing.assert_array_almost_equal(
        first["value"].to_numpy(dtype=float), solved, decimal=DECIMAL_PRECISION
    )
    np.testing.assert_allclose(
        solved,
        _jump_reference_value(wealth=nodes, limit=limit, has_work=has_work),
        atol=1e-3,
    )


@pytest.mark.parametrize("has_work", [False, True])
@pytest.mark.parametrize("limit", [0.75, 0.6])
def test_reported_value_between_nodes_stays_on_the_agents_side_of_the_jump(
    *, has_work: bool, limit: float
) -> None:
    """Between two nodes no read crosses the jump, whichever side the agent is on.

    The nodes are 0.25 apart. With a limit of 0.75 only the lower node lies on
    the side of the agents at 0.55 to 0.74; with a limit of 0.6 the cell holds
    agents on both sides.
    """
    wealth = np.array([0.1, 0.3, 0.55, 0.59, 0.61, 0.7, 0.74, 0.8, 1.1, 5.1, 12.4])

    first = _jump_simulate(
        model=_jump_model(has_work=has_work), wealth=wealth, limit=limit
    )

    np.testing.assert_allclose(
        first["value"].to_numpy(dtype=float),
        _jump_reference_value(wealth=wealth, limit=limit, has_work=has_work),
        atol=4e-3,
    )


@pytest.mark.parametrize("has_work", [False, True])
@pytest.mark.parametrize("variant", ["budget", "host", "disk", "reloaded"])
def test_the_jump_policy_replays_alike_from_every_store(
    *, variant: str, has_work: bool, tmp_path: Path
) -> None:
    """A budget, another value storage or a reloaded solution changes no result."""
    wealth = np.array([0.1, 0.5, 0.55, 0.61, 0.7, 0.75, 0.8, 5.1])
    limit = 0.6
    params = {"alive": {"transfer": {"limit": limit}}}
    source = _jump_model(
        has_work=has_work, execution_config=ExecutionConfig(device_memory_bytes=None)
    )
    solution = source.solve(params=params, log_level="off")
    expected = _jump_simulate(
        model=source, wealth=wealth, limit=limit, solution=solution
    )
    restored = None
    config = ExecutionConfig(device_memory_bytes=None)
    if variant == "reloaded":
        restored = load_solution(
            path=save_solution(solution=solution, path=tmp_path / "jump.lcm")
        )
    elif variant == "budget":
        config = ExecutionConfig(device_memory_bytes=2**30)
    else:
        config = ExecutionConfig(
            value_storage="host" if variant == "host" else tmp_path
        )

    actual = _jump_simulate(
        model=_jump_model(has_work=has_work, execution_config=config),
        wealth=wealth,
        limit=limit,
        solution=restored,
    )

    for column in ("consumption", "value"):
        reference = expected[column].to_numpy(dtype=float)
        rtol, atol = invariance_tolerances(reference)
        np.testing.assert_allclose(actual[column], reference, rtol=rtol, atol=atol)


# Two decision periods with another wealth grid, or another income, in each. The
# last one is also a model of its own that starts there.
_FIRST_WEALTH = IrregSpacedGrid(
    points=np.array([0.0, 4.0, 7.0, 9.0, 11.0, 13.0, 15.0, 18.0, 25.0]),
    off_grid="extrapolate",
)
_LAST_WEALTH = IrregSpacedGrid(
    points=np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 11.0, 15.0, 25.0]),
    off_grid="extrapolate",
)
_PERIOD_SAVINGS_GRID = LinSpacedGrid(start=0.0, stop=25.0, n_points=51)
_PERIOD_LIMIT = 6.0
_AMPLE_BUDGET = 2**30


def _wealth_at(period: int) -> IrregSpacedGrid:
    return _FIRST_WEALTH if period < 1 else _LAST_WEALTH


def _low_income_resources(*, wealth: ContinuousState) -> FloatND:
    return wealth + 1.0


def _wealth_resources(*, wealth: ContinuousState) -> FloatND:
    return wealth


def _high_income_resources(*, wealth: ContinuousState) -> FloatND:
    return wealth + 4.0


def _low_income_jump_resources(
    *, wealth: ContinuousState, transfer: FloatND
) -> FloatND:
    return wealth + 1.0 + transfer


def _high_income_jump_resources(
    *, wealth: ContinuousState, transfer: FloatND
) -> FloatND:
    return wealth + 4.0 + transfer


def _resources_at(period: int) -> UserFunction:
    return _low_income_resources if period < 1 else _high_income_resources


def _jump_resources_at(period: int) -> UserFunction:
    return _low_income_jump_resources if period < 1 else _high_income_jump_resources


def _is_last_decision(period: int) -> bool:
    return period >= 1


def _log_bequest(*, wealth: ContinuousState) -> FloatND:
    return jnp.log(wealth + 1.0)


def _solver(*, name: str) -> NBEGM | DCEGM | EGM:
    return {"nbegm": NBEGM, "nbegm_jump": NBEGM, "dcegm": DCEGM, "egm": EGM}[name](
        savings_grid=_PERIOD_SAVINGS_GRID
    )


def _period_model(
    *,
    solver: str,
    wealth: IrregSpacedGrid | PeriodSpecializedGrid,
    resources: UserFunction | PeriodSpecializedFunction,
    n_decisions: int,
    budget: int | None,
) -> Model:
    """Consumption--saving model, with a health state unless `EGM` solves it."""
    has_health = solver != "egm"
    has_jump = solver == "nbegm_jump"
    liquid = LiquidMargin(
        state="wealth",
        action="consumption",
        resources="resources",
        post_decision_state="savings",
    )
    alive = ConsumptionSavingsRegime(
        states={
            "wealth": wealth,
            **(
                {"health": DiscreteGrid(category_class=_NodeHealth)}
                if has_health
                else {}
            ),
        },
        actions={"consumption": LinSpacedGrid(start=0.1, stop=30.0, n_points=12)},
        functions={
            "utility": _jump_utility if has_health else _log_utility,
            "resources": resources,
            "inverse_marginal_utility": _inverse_log_marginal,
            "savings": _node_savings,
            **({"transfer": _transfer} if has_jump else {}),
        },
        state_transitions={
            "wealth": _node_next_wealth if has_health else _egm_next_wealth_with_income,
            **({"health": {"alive": fixed_transition("health")}} if has_health else {}),
        },
        constraints={"borrowing": post_decision_lower_bound(margin=liquid, lower=0.0)},
        liquid=liquid,
        solver=_solver(name=solver),
    )
    return Model(
        regimes={
            "done": Regime(
                states={"wealth": _FIRST_WEALTH}, functions={"utility": _log_bequest}
            ),
            "alive": alive,
        },
        n_periods=n_decisions + 1,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={
            "alive": {
                "done": Periods(values=(n_decisions - 1,)),
                **({"alive": Periods(values=(0,))} if n_decisions > 1 else {}),
            }
        },
        regime_id_class=_NodeRegimeId,
        fixed_params={
            "discount_factor": 0.95,
            **({"limit": _PERIOD_LIMIT} if has_jump else {}),
        },
        execution_config=ExecutionConfig(
            device_memory_bytes=budget, axis_widths={"agent": 3}
        ),
    )


def _last_decision(
    *, model: Model, solution: SolutionResult, solver: str, wealth: np.ndarray
) -> pd.DataFrame:
    """Rows of the last period in which a decision is made, one per agent."""
    frame = model.simulate(
        params={},
        initial_conditions={
            "wealth": jnp.asarray(wealth),
            "period": jnp.zeros(wealth.shape, dtype=jnp.int32),
            "regime_id": jnp.zeros(wealth.shape, dtype=jnp.int32),
            **(
                {}
                if solver == "egm"
                else {"health": jnp.zeros(wealth.shape, dtype=jnp.int32)}
            ),
        },
        solution=solution,
        seed=0,
        log_level="off",
    ).to_dataframe(use_categorical_codes=True)
    alive = frame[frame["regime_name"] == "alive"]
    last = alive[alive["period"] == alive["period"].max()]
    return last.sort_values("agent_id").reset_index(drop=True)


@pytest.mark.parametrize("budget", [None, _AMPLE_BUDGET])
@pytest.mark.parametrize(
    ("solver", "dated"),
    [
        ("nbegm", "grid"),
        ("nbegm", "resources"),
        ("nbegm_jump", "grid"),
        ("nbegm_jump", "resources"),
        ("dcegm", "grid"),
        ("dcegm", "resources"),
        # `EGM` requires that resources are the liquid state itself.
        ("egm", "grid"),
    ],
)
def test_the_policy_read_uses_the_grid_and_the_functions_of_its_period(
    *, solver: str, dated: str, budget: int | None
) -> None:
    """The last decision uses what holds in its period, not in the first period.

    A model that starts in that period, with one grid and one budget, solves the
    same problem, so agents with the same wealth must decide alike, in `simulate`
    and in `lookup_policy`.
    """
    early, late, at_period = (
        (_low_income_jump_resources, _high_income_jump_resources, _jump_resources_at)
        if solver == "nbegm_jump"
        else (
            _wealth_resources if solver == "egm" else _low_income_resources,
            _high_income_resources,
            _resources_at,
        )
    )
    dated_grid = dated == "grid"
    model = _period_model(
        solver=solver,
        wealth=PeriodSpecializedGrid(build=_wealth_at) if dated_grid else _FIRST_WEALTH,
        resources=early
        if dated_grid
        else PeriodSpecializedFunction(build=at_period, signature=_is_last_decision),
        n_decisions=2,
        budget=budget,
    )
    solution = model.solve(params={}, log_level="off")
    actual = _last_decision(
        model=model,
        solution=solution,
        solver=solver,
        wealth=np.array([3.3, 6.2, 9.1, 12.7, 17.7, 21.4]),
    )
    late_model = _period_model(
        solver=solver,
        wealth=_LAST_WEALTH if dated_grid else _FIRST_WEALTH,
        resources=early if dated_grid else late,
        n_decisions=1,
        budget=budget,
    )
    expected = _last_decision(
        model=late_model,
        solution=late_model.solve(params={}, log_level="off"),
        solver=solver,
        wealth=actual["wealth"].to_numpy(),
    )
    lookup = model.lookup_policy(
        params={},
        solution=solution,
        period=1,
        regime_name="alive",
        states={
            name: jnp.asarray(actual[name].to_numpy())
            for name in (("wealth",) if solver == "egm" else ("wealth", "health"))
        },
        use_categorical_codes=True,
    )

    assert lookup.actions is not None
    for name, looked_up in (
        ("consumption", lookup.actions["consumption"]),
        ("value", lookup.value[..., 0]),
    ):
        reference = expected[name].to_numpy(dtype=float)
        rtol, atol = invariance_tolerances(reference)
        for got in (actual[name].to_numpy(dtype=float), np.asarray(looked_up)):
            np.testing.assert_allclose(got, reference, rtol=rtol, atol=atol)
