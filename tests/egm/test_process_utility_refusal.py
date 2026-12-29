"""An EGM regime refuses a process entering utility unless it simulates on nodes.

Simulation reads an EGM policy at a process value between nodes by blending the two
bracketing node rows, which is exact only for a process that shifts resources. A
process declared with `simulated_draws="nodes"` is only ever drawn at its nodes, so the
read takes one node row with coefficient exactly one. An agent who holds another value,
such as an initial condition, takes the best action on the action grid instead.
"""

from typing import Literal

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from lcm import (
    ConsumptionSavingsRegime,
    DiscreteGrid,
    InitialNodes,
    IrregSpacedGrid,
    LinSpacedGrid,
    LiquidMargin,
    Model,
    NormalIIDProcess,
    Periods,
    Regime,
    RouwenhorstAR1Process,
    TauchenAR1Process,
    categorical,
    post_decision_lower_bound,
)
from lcm.exceptions import ModelInitializationError
from lcm.solvers import DCEGM, NBEGM, OneMarginSolver
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    FloatND,
    ScalarInt,
    UserFunction,
    UserParams,
)
from tests.conftest import DECIMAL_PRECISION
from tests.simulation.test_egm_policy_first_replay import _decision_program_owners

_MARGIN = LiquidMargin(
    state="wealth",
    action="consumption",
    resources="resources",
    post_decision_state="savings",
)
_SAVINGS_GRID = IrregSpacedGrid(points=np.linspace(0.5, 6.0, 12))
type _Process = NormalIIDProcess | RouwenhorstAR1Process | TauchenAR1Process


@categorical(ordered=False)
class _RegimeId:
    alive: ScalarInt
    done: ScalarInt


def _shocked_utility(
    *, consumption: ContinuousAction, shock: ContinuousState
) -> FloatND:
    return (1.0 + 0.2 * shock) * jnp.log(consumption)


def _shocked_inverse_marginal_utility(
    *, marginal_continuation: FloatND, shock: ContinuousState
) -> FloatND:
    return (1.0 + 0.2 * shock) / marginal_continuation


def _log_utility(*, consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _inverse_marginal_utility(*, marginal_continuation: FloatND) -> FloatND:
    return 1.0 / marginal_continuation


def _resources(*, wealth: ContinuousState) -> FloatND:
    return wealth + 1.5


def _shocked_resources(*, wealth: ContinuousState, shock: ContinuousState) -> FloatND:
    return wealth + 1.5 + 0.2 * shock


def _savings(*, resources: FloatND, consumption: ContinuousAction) -> FloatND:
    return resources - consumption


def _next_wealth(*, savings: FloatND) -> ContinuousState:
    return savings


def _log_wealth(*, wealth: ContinuousState) -> FloatND:
    return jnp.log(wealth)


def _ar1(*, simulated_draws: Literal["continuous", "nodes"]) -> TauchenAR1Process:
    return TauchenAR1Process(
        n_points=3,
        gauss_hermite=False,
        rho=0.8,
        sigma=0.5,
        mu=0.0,
        n_std=2,
        simulated_draws=simulated_draws,
    )


def _model(*, solver: str, shock: _Process, enters: str) -> Model:
    """Three-period savings model whose process state enters utility or resources."""
    in_utility = enters == "utility"
    alive = ConsumptionSavingsRegime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=5.0, n_points=5),
            "shock": shock,
        },
        actions={"consumption": LinSpacedGrid(start=0.5, stop=6.0, n_points=12)},
        functions={
            "utility": _shocked_utility if in_utility else _log_utility,
            "inverse_marginal_utility": (
                _shocked_inverse_marginal_utility
                if in_utility
                else _inverse_marginal_utility
            ),
            "resources": _resources if in_utility else _shocked_resources,
            "savings": _savings,
        },
        state_transitions={"wealth": dict.fromkeys(("alive", "done"), _next_wealth)},
        liquid=_MARGIN,
        solver=(DCEGM if solver == "dcegm" else NBEGM)(savings_grid=_SAVINGS_GRID),
    )
    done = Regime(states={"wealth": _SAVINGS_GRID}, functions={"utility": _log_wealth})
    return Model(
        regimes={"done": done, "alive": alive},
        n_periods=3,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={"alive": {"alive": Periods(values=(0,)), "done": Periods(values=(1,))}},
        regime_id_class=_RegimeId,
        fixed_params={"discount_factor": 0.95},
    )


_REFUSAL = (
    r"(?s){solver} regime 'alive' reads the process state\(s\) \['shock'\] other "
    r"than through resources \('resources'\).*Move the process into resources "
    r"\('resources'\), declare it with `simulated_draws=\"nodes\"`, or use "
    r"GridSearch for this regime\."
)


@pytest.mark.parametrize(
    "shock",
    [
        _ar1(simulated_draws="continuous"),
        RouwenhorstAR1Process(n_points=3, rho=0.8, sigma=0.5, mu=0.0),
        TauchenAR1Process.on_nodes(
            nodes=np.asarray([-1.0, 0.0, 1.0]), rho=0.8, sigma=0.5
        ),
    ],
    ids=["tauchen", "rouwenhorst", "on_nodes"],
)
@pytest.mark.parametrize("solver", ["dcegm", "nbegm"])
def test_ar1_process_entering_utility_with_continuous_draws_is_refused(
    *, solver: str, shock: _Process
) -> None:
    """A Markov process drawn off its nodes may not enter EGM utility."""
    with pytest.raises(
        ModelInitializationError, match=_REFUSAL.format(solver=solver.upper())
    ):
        _model(solver=solver, shock=shock, enters="utility")


@pytest.mark.parametrize(
    "shock",
    [
        _ar1(simulated_draws="nodes"),
        NormalIIDProcess(
            n_points=3, gauss_hermite=True, mu=0.0, sigma=0.5, simulated_draws="nodes"
        ),
    ],
    ids=["ar1", "iid"],
)
@pytest.mark.parametrize("solver", ["dcegm", "nbegm"])
def test_process_entering_utility_on_node_draws_builds_and_simulates(
    *, solver: str, shock: _Process
) -> None:
    """A process simulated on its nodes is read at one node row, exactly.

    Every simulated value is a solve node, bit for bit, so the policy read's
    bracket gives that node's row coefficient exactly one and no blend.
    """
    model = _model(solver=solver, shock=shock, enters="utility")
    assert model._regimes["alive"].simulation.egm_policy_read is not None
    nodes = np.asarray(model._regimes["alive"].simulation.grids["shock"].to_jax())
    panel = model.simulate(
        params={},
        initial_conditions={
            "wealth": jnp.linspace(1.5, 4.5, 20),
            "shock": jnp.asarray(np.resize(nodes, 20)),
            "period": jnp.zeros(20, dtype=jnp.int32),
            "regime_id": jnp.zeros(20, dtype=jnp.int32),
        },
        seed=0,
        log_level="off",
    ).to_dataframe()
    draws = panel.loc[panel["regime_name"] == "alive", "shock"].to_numpy()
    assert len(draws) > 20
    assert np.isin(draws, nodes).all()
    lo = np.clip(np.searchsorted(nodes, draws, side="right") - 1, 0, len(nodes) - 2)
    weights = (draws - nodes[lo]) / (nodes[lo + 1] - nodes[lo])
    assert np.isin(weights, [0.0, 1.0]).all()
    assert np.isfinite(panel["consumption"].dropna().to_numpy()).all()


@pytest.mark.parametrize(
    "shock",
    [
        _ar1(simulated_draws="continuous"),
        NormalIIDProcess(n_points=3, gauss_hermite=True, mu=0.0, sigma=0.5),
    ],
    ids=["ar1", "iid"],
)
@pytest.mark.parametrize("solver", ["dcegm", "nbegm"])
def test_process_entering_resources_only_builds(
    *, solver: str, shock: _Process
) -> None:
    """A process that shifts resources only keeps the exact blended read."""
    model = _model(solver=solver, shock=shock, enters="resources")
    assert model._regimes["alive"].simulation.egm_policy_read is not None


# One period of work or leisure, then a bequest: with 5 units of resources at wealth 4,
# optimal consumption is 4 on and off the action grid, whatever the shock.
_WORK_WEALTH = LinSpacedGrid(start=0.0, stop=12.0, n_points=49)
_WORK_CONSUMPTION = LinSpacedGrid(start=0.25, stop=12.0, n_points=48)
_WORK_DISCOUNT_FACTOR = 0.5


@categorical(ordered=False)
class _Work:
    no: ScalarInt
    yes: ScalarInt


def _work_utility(
    *, consumption: ContinuousAction, work: DiscreteAction, shock: ContinuousState
) -> FloatND:
    return jnp.log(consumption) + work * jnp.where(shock > 0, 0.75, -0.25)


def _plain_work_utility(
    *, consumption: ContinuousAction, work: DiscreteAction
) -> FloatND:
    return jnp.log(consumption) - 0.25 * work


def _rewarded_work_utility(
    *, consumption: ContinuousAction, work: DiscreteAction
) -> FloatND:
    return jnp.log(consumption) + 0.75 * work


def _job_offer(*, shock: ContinuousState) -> BoolND:
    return shock > 0


def _work_needs_a_positive_shock(
    *, work: DiscreteAction, shock: ContinuousState
) -> BoolND:
    return (work == _Work.no) | (shock > 0)


def _work_needs_an_offer(*, work: DiscreteAction, job_offer: BoolND) -> BoolND:
    return (work == _Work.no) | job_offer


def _good_offer(*, job_offer: BoolND) -> BoolND:
    return job_offer


def _work_needs_a_good_offer(*, work: DiscreteAction, good_offer: BoolND) -> BoolND:
    return (work == _Work.no) | good_offer


def _job_offer_above(*, shock: ContinuousState, reservation_shock: float) -> BoolND:
    return shock > reservation_shock


def _work_needs_resources(*, work: DiscreteAction, resources: FloatND) -> BoolND:
    return (work == _Work.no) | (resources > 0.0)


def _shocked_borrowing_limit(*, shock: ContinuousState) -> FloatND:
    return 0.5 * jnp.exp(shock)


def _unit_income_resources(*, wealth: ContinuousState) -> FloatND:
    return wealth + 1.0


def _shocked_income_resources(
    *, wealth: ContinuousState, shock: ContinuousState, work: DiscreteAction
) -> FloatND:
    return wealth + 1.0 + 0.2 * shock + 0.1 * work


def _log1p_wealth(*, wealth: ContinuousState) -> FloatND:
    return jnp.log1p(wealth)


_SOLVERS: dict[str, OneMarginSolver] = {
    "dcegm": DCEGM(savings_grid=_WORK_WEALTH),
    "nbegm": NBEGM(savings_grid=_WORK_WEALTH),
}


def _normal(
    *,
    n_points: int,
    sigma: float,
    simulated_draws: Literal["continuous", "nodes"] = "nodes",
) -> NormalIIDProcess:
    return NormalIIDProcess(
        n_points=n_points,
        gauss_hermite=True,
        mu=0.0,
        sigma=sigma,
        simulated_draws=simulated_draws,
    )


def _work_model(
    *,
    solver: OneMarginSolver,
    shock: _Process,
    enters: str = "utility",
    n_alive: int = 1,
) -> Model:
    """Model of consumption and work whose shock enters where `enters` says.

    In `"constraint"`, `"constraint_through_helper"` and
    `"constraint_through_two_helpers"` the shock decides whether work is allowed, in
    `"borrowing_limit"` it sets the lower bound on savings, and in
    `"resources_in_constraint"` a constraint reads the resources that it shifts.
    """
    utilities = {
        "utility": _work_utility,
        "resources": _plain_work_utility,
        "resources_in_constraint": _plain_work_utility,
    }
    constraints = {
        "constraint": {"work_allowed": _work_needs_a_positive_shock},
        "constraint_through_helper": {"work_allowed": _work_needs_an_offer},
        "constraint_through_two_helpers": {"work_allowed": _work_needs_a_good_offer},
        "resources_in_constraint": {"work_allowed": _work_needs_resources},
    }
    helpers: dict[str, dict[str, UserFunction]] = {
        "constraint_through_helper": {"job_offer": _job_offer},
        "constraint_through_two_helpers": {
            "job_offer": _job_offer_above,
            "good_offer": _good_offer,
        },
    }
    limit = _shocked_borrowing_limit if enters == "borrowing_limit" else 0.0
    alive = ConsumptionSavingsRegime(
        states={"wealth": _WORK_WEALTH, "shock": shock},
        actions={
            "consumption": _WORK_CONSUMPTION,
            "work": DiscreteGrid(category_class=_Work),
        },
        functions={
            "utility": utilities.get(enters, _rewarded_work_utility),
            "inverse_marginal_utility": _inverse_marginal_utility,
            "resources": (
                _shocked_income_resources
                if enters in ("resources", "resources_in_constraint")
                else _unit_income_resources
            ),
            "savings": _savings,
            **helpers.get(enters, {}),
        },
        state_transitions={"wealth": _next_wealth},
        constraints={
            "borrowing": post_decision_lower_bound(margin=_MARGIN, lower=limit),
            **constraints.get(enters, {}),
        },
        liquid=_MARGIN,
        solver=solver,
    )
    last = n_alive - 1
    return Model(
        regimes={
            "alive": alive,
            "done": Regime(
                states={"wealth": _WORK_WEALTH}, functions={"utility": _log1p_wealth}
            ),
        },
        n_periods=n_alive + 1,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={
            "alive": {
                "done": Periods(values=(last,)),
                **({"alive": Periods(values=tuple(range(last)))} if last else {}),
            }
        },
        regime_id_class=_RegimeId,
        fixed_params={"discount_factor": _WORK_DISCOUNT_FACTOR},
    )


def _work_initial_conditions(
    *, wealth: np.ndarray, shock: np.ndarray
) -> dict[str, jnp.ndarray]:
    return {
        "wealth": jnp.asarray(wealth),
        "shock": jnp.asarray(shock),
        "period": jnp.zeros(len(wealth), dtype=jnp.int32),
        "regime_id": jnp.full(len(wealth), _RegimeId.alive, dtype=jnp.int32),
    }


def _simulate_work(
    *,
    model: Model,
    wealth: np.ndarray,
    shock: np.ndarray,
    shock_path: np.ndarray | None = None,
    params: UserParams = frozendict(),
) -> pd.DataFrame:
    """Return the working periods of a simulation, with integer `work` codes."""
    panel = model.simulate(
        params=params,
        initial_conditions=_work_initial_conditions(wealth=wealth, shock=shock),
        shock_paths=None if shock_path is None else {"shock": shock_path},
        seed=0,
        log_level="off",
    ).to_dataframe(use_categorical_codes=True)
    return panel.loc[panel["regime_name"] == "alive"]


def _best_grid_choice(
    *, wealth: float, shock: float, enters: str = "utility"
) -> tuple[int, float, float]:
    """Maximise last-period utility plus the discounted bequest over the action grid."""
    lower = 0.5 * np.exp(shock) if enters == "borrowing_limit" else 0.0
    pay_of_work = {
        "utility": 0.75 if shock > 0 else -0.25,
        "constraint": 0.75 if shock > 0 else -np.inf,
        "borrowing_limit": 0.75,
    }[enters]
    consumption = np.linspace(0.25, 12.0, 48)
    wealth_nodes = np.linspace(0.0, 12.0, 49)
    savings = wealth + 1.0 - consumption
    bequest = np.interp(savings, wealth_nodes, np.log1p(wealth_nodes))
    of_consumption = np.where(
        savings >= lower,
        np.log(consumption) + _WORK_DISCOUNT_FACTOR * bequest,
        -np.inf,
    )
    of_work = np.array([0.0, pay_of_work])
    work, best = int(np.argmax(of_work)), int(np.argmax(of_consumption))
    return work, float(consumption[best]), float(of_consumption[best] + of_work[work])


def _optimal_consumption(wealth: np.ndarray) -> np.ndarray:
    """Solve `1 / c = 0.5 / (1 + savings)`, the last working period's Euler equation."""
    return (wealth + 2.0) / (1.0 + _WORK_DISCOUNT_FACTOR)


@pytest.mark.parametrize("enters", ["utility", "constraint"])
@pytest.mark.parametrize(("n_points", "sigma"), [(3, 0.5), (3, 2.0), (1, 0.5)])
@pytest.mark.parametrize("solver", ["dcegm", "nbegm"])
def test_start_between_nodes_takes_the_best_action_at_its_own_shock(
    *, enters: str, solver: str, n_points: int, sigma: float
) -> None:
    """An agent who starts between two nodes chooses and values at its actual shock."""
    model = _work_model(
        solver=_SOLVERS[solver],
        enters=enters,
        shock=_normal(n_points=n_points, sigma=sigma),
    )
    row = _simulate_work(
        model=model, wealth=np.array([4.0]), shock=np.array([0.3])
    ).iloc[0]
    work, consumption, value = _best_grid_choice(enters=enters, wealth=4.0, shock=0.3)
    assert work == 1
    assert row["work"] == work
    np.testing.assert_almost_equal(
        row["consumption"], consumption, decimal=DECIMAL_PRECISION
    )
    np.testing.assert_almost_equal(row["value"], value, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("enters", ["utility", "constraint"])
@pytest.mark.parametrize("solver", ["dcegm", "nbegm"])
def test_agents_on_and_off_the_nodes_decide_side_by_side(
    *, enters: str, solver: str
) -> None:
    """On a node the solved policy decides, off a node the search over the action grid.

    The solved consumption at wealth 4.1 lies between two points of the action grid.
    """
    shock = _normal(n_points=3, sigma=0.5)
    nodes = np.asarray(shock.to_jax())
    shocks = np.array([nodes[0], 0.3, nodes[1], -0.4, nodes[2], 2.0])
    wealth = np.full(6, 4.1)
    on_node = np.array([True, False, True, False, True, False])
    model = _work_model(solver=_SOLVERS[solver], enters=enters, shock=shock)
    got = _simulate_work(model=model, wealth=wealth, shock=shocks)
    alone = _simulate_work(model=model, wealth=wealth[on_node], shock=shocks[on_node])

    np.testing.assert_array_equal(got["work"].to_numpy(), shocks > 0)
    np.testing.assert_array_almost_equal(
        got["consumption"].to_numpy()[on_node],
        _optimal_consumption(wealth[on_node]),
        decimal=DECIMAL_PRECISION,
    )
    for column in ("consumption", "value"):
        np.testing.assert_array_equal(
            got[column].to_numpy()[on_node], alone[column].to_numpy()
        )
    expected = [
        _best_grid_choice(enters=enters, wealth=4.1, shock=s) for s in shocks[~on_node]
    ]
    np.testing.assert_array_almost_equal(
        got[["consumption", "value"]].to_numpy()[~on_node],
        [choice[1:] for choice in expected],
        decimal=DECIMAL_PRECISION,
    )


@pytest.mark.parametrize("enters", ["utility", "constraint"])
@pytest.mark.parametrize("solver", ["dcegm", "nbegm"])
def test_shock_path_between_nodes_in_a_later_period(
    *, enters: str, solver: str
) -> None:
    """A supplied shock between the nodes is treated alike in every period."""
    model = _work_model(
        solver=_SOLVERS[solver],
        enters=enters,
        shock=_normal(n_points=3, sigma=2.0),
        n_alive=2,
    )
    rows = _simulate_work(
        model=model,
        wealth=np.array([10.0]),
        shock=np.array([0.0]),
        shock_path=np.array([0.0, 0.3, 0.3]),
    )
    later = rows.loc[rows["period"] == 1].iloc[0]
    work, consumption, value = _best_grid_choice(
        enters=enters, wealth=later["wealth"], shock=0.3
    )
    assert later["work"] == work
    np.testing.assert_array_almost_equal(
        later[["consumption", "value"]].to_numpy(dtype=float),
        [consumption, value],
        decimal=DECIMAL_PRECISION,
    )


@pytest.mark.parametrize("enters", ["utility", "constraint"])
@pytest.mark.parametrize("solver", ["dcegm", "nbegm"])
def test_policy_lookup_between_nodes_takes_the_best_action_at_that_shock(
    *, enters: str, solver: str
) -> None:
    """`lookup_policy` treats a shock between the nodes as `simulate` does."""
    model = _work_model(
        solver=_SOLVERS[solver], enters=enters, shock=_normal(n_points=3, sigma=2.0)
    )
    lookup = model.lookup_policy(
        params={},
        regime_name="alive",
        period=0,
        solution=model.solve(params={}, log_level="off"),
        states={"wealth": jnp.array([4.0]), "shock": jnp.array([0.3])},
        use_categorical_codes=True,
    )
    assert lookup.actions is not None
    work, _, value = _best_grid_choice(enters=enters, wealth=4.0, shock=0.3)
    assert int(lookup.actions["work"][0]) == work
    np.testing.assert_almost_equal(
        float(lookup.value[0, 0]), value, decimal=DECIMAL_PRECISION
    )


@pytest.mark.parametrize("solver", ["dcegm", "nbegm"])
def test_nodes_computed_in_double_precision_are_nodes(solver: str) -> None:
    """A node computed in 64 bit is read as that node, also by a 32-bit model.

    In 32 bit, the outer nodes of this law differ in the last digit from the rounded
    64-bit nodes.
    """
    raw_nodes, _ = np.polynomial.hermite.hermgauss(3)
    shocks = 0.5 * np.sqrt(2) * raw_nodes
    wealth = np.full(3, 4.1)
    got = _simulate_work(
        model=_work_model(
            solver=_SOLVERS[solver], shock=_normal(n_points=3, sigma=0.5)
        ),
        wealth=wealth,
        shock=shocks,
    )
    np.testing.assert_array_almost_equal(
        got["consumption"].to_numpy(),
        _optimal_consumption(wealth),
        decimal=DECIMAL_PRECISION,
    )


@pytest.mark.parametrize(
    "shock",
    [
        _normal(n_points=5, sigma=0.5),
        TauchenAR1Process(
            n_points=7,
            gauss_hermite=False,
            rho=0.8,
            sigma=0.7,
            mu=0.3,
            n_std=2,
            simulated_draws="nodes",
        ),
        RouwenhorstAR1Process(
            n_points=5, rho=0.8, sigma=0.5, mu=0.0, simulated_draws="nodes"
        ),
    ],
    ids=["normal", "tauchen", "rouwenhorst"],
)
@pytest.mark.parametrize("solver", ["dcegm", "nbegm"])
def test_simulated_draws_are_read_from_the_solved_policy(
    *, solver: str, shock: _Process, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every draw counts as a node, so no agent needs the search over the grid."""
    model = _work_model(solver=_SOLVERS[solver], shock=shock, n_alive=3)
    searched = _decision_program_owners(monkeypatch=monkeypatch)
    nodes = np.asarray(shock.to_jax())
    rows = _simulate_work(
        model=model,
        wealth=np.linspace(3.0, 5.0, 100),
        shock=np.resize(nodes, 100),
    )
    drawn = rows.loc[rows["period"] > 0, "shock"].to_numpy()
    assert np.isin(nodes, drawn).all()
    assert "alive" not in searched


@pytest.mark.parametrize("n_points", [1, 3])
@pytest.mark.parametrize(
    ("solver", "enters"),
    [
        ("dcegm", "resources"),
        ("nbegm", "resources"),
        ("dcegm", "resources_in_constraint"),
    ],
)
def test_process_in_resources_only_keeps_the_blended_read(
    *, solver: str, enters: str, n_points: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process that enters only resources is read from the policy between its nodes.

    The first period does not depend on how later shocks are drawn.
    """
    searched = _decision_program_owners(monkeypatch=monkeypatch)
    on_nodes, continuous = (
        _simulate_work(
            model=_work_model(
                solver=_SOLVERS[solver],
                shock=_normal(n_points=n_points, sigma=0.5, simulated_draws=draws),
                enters=enters,
            ),
            wealth=np.linspace(3.0, 5.0, 9),
            shock=np.linspace(-1.2, 1.2, 9),
        )
        for draws in ("nodes", "continuous")
    )
    assert "alive" not in searched
    for column in ("work", "consumption", "value"):
        np.testing.assert_array_equal(
            on_nodes[column].to_numpy(), continuous[column].to_numpy()
        )


def test_constraint_may_read_the_condition_from_other_functions() -> None:
    """The `NBEGM` solution is that of the condition written into the constraint.

    The constraint reads a function that reads another function, which reads the shock
    and a parameter.
    """
    params: UserParams = {"alive": {"job_offer": {"reservation_shock": 0.0}}}
    got, expected = (
        _work_model(
            solver=_SOLVERS["nbegm"],
            shock=_normal(n_points=3, sigma=0.5),
            enters=enters,
        )
        for enters in ("constraint_through_two_helpers", "constraint")
    )
    np.testing.assert_array_equal(
        got.solve(params=params, log_level="off").values[0]["alive"],
        expected.solve(params={}, log_level="off").values[0]["alive"],
    )
    wealth, shock = np.linspace(0.5, 9.1, 9), np.linspace(-1.2, 1.2, 9)
    pd.testing.assert_frame_equal(
        _simulate_work(model=got, params=params, wealth=wealth, shock=shock),
        _simulate_work(model=expected, wealth=wealth, shock=shock),
    )


_CONSTRAINT_REFUSAL = (
    r"(?s)constraint 'work_allowed' of {solver} regime 'alive' reads the "
    r"process state\(s\) \['shock'\] other than through resources "
    r"\('resources'\).*`simulated_draws=\"nodes\"`.*GridSearch"
)


@pytest.mark.parametrize(
    "shock",
    [
        _normal(n_points=3, sigma=0.5, simulated_draws="continuous"),
        _ar1(simulated_draws="continuous"),
    ],
    ids=["iid", "ar1"],
)
@pytest.mark.parametrize("enters", ["constraint", "constraint_through_helper"])
@pytest.mark.parametrize("solver", ["dcegm", "nbegm"])
def test_process_entering_a_constraint_with_continuous_draws_is_refused(
    *, solver: str, enters: str, shock: _Process
) -> None:
    """A constraint may not read a process whose draws lie between its nodes."""
    with pytest.raises(
        ModelInitializationError,
        match=_CONSTRAINT_REFUSAL.format(solver=solver.upper()),
    ):
        _work_model(solver=_SOLVERS[solver], shock=shock, enters=enters)


def test_constraint_may_read_continuous_draws_with_grid_replay() -> None:
    """`DCEGM(replay="grid")` searches the action grid at each agent's own shock."""
    model = _work_model(
        solver=DCEGM(savings_grid=_WORK_WEALTH, replay="grid"),
        shock=_normal(n_points=3, sigma=0.5, simulated_draws="continuous"),
        enters="constraint",
    )
    shocks = np.array([-0.6, -0.1, 0.1, 0.3, 0.6])
    got = _simulate_work(model=model, wealth=np.full(5, 4.0), shock=shocks)
    expected = [
        _best_grid_choice(wealth=4.0, shock=s, enters="constraint") for s in shocks
    ]
    np.testing.assert_array_almost_equal(
        got[["work", "consumption", "value"]].to_numpy(dtype=float),
        expected,
        decimal=DECIMAL_PRECISION,
    )


@pytest.mark.parametrize("draws", ["continuous", "nodes"])
@pytest.mark.parametrize("solver", ["dcegm", "nbegm"])
def test_borrowing_limit_may_read_a_process(
    *, solver: str, draws: Literal["continuous", "nodes"]
) -> None:
    """A limit that depends on the shock holds at each agent's own shock."""
    model = _work_model(
        solver=_SOLVERS[solver],
        shock=_normal(n_points=3, sigma=0.5, simulated_draws=draws),
        enters="borrowing_limit",
    )
    shocks = np.array([-0.6, -0.1, 0.1, 0.3, 0.6])
    got = _simulate_work(model=model, wealth=np.full(5, 0.5), shock=shocks)
    expected = [
        _best_grid_choice(wealth=0.5, shock=s, enters="borrowing_limit") for s in shocks
    ]
    np.testing.assert_array_almost_equal(
        got[["work", "consumption", "value"]].to_numpy(dtype=float),
        expected,
        decimal=DECIMAL_PRECISION,
    )
