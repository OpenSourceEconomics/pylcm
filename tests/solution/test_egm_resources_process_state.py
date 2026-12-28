"""DC-EGM whose own `resources` reads a runtime-param process state.

A process state with runtime-supplied distribution params (a
`RouwenhorstAR1Process` whose `rho` / `sigma` / `mu` arrive in the params dict)
is a node-valued discrete dimension whose grid points are resolved once per
solve. When the regime's own `resources` function reads that node value
directly — the wage level entering the budget as income — the kernel must feed
the *resolved* node value into the resources query, both on the publish grid
and inside the continuation's expectation over next-period nodes.

The oracle is a dense-grid brute-force solve of the same economics (same wealth
and wage grids, dense consumption grid, explicit borrowing constraint). The
process params flow through the same runtime channel in both solvers, so a
correct kernel matches the brute value function up to the brute solver's
consumption-grid resolution.
"""

import functools
from typing import Literal

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from lcm import (
    AgeGrid,
    DeterministicTransition,
    DiscreteGrid,
    IrregSpacedGrid,
    LinSpacedGrid,
    Model,
    NormalIIDProcess,
    RouwenhorstAR1Process,
    TauchenAR1Process,
    Transition,
    categorical,
)
from lcm.consumption_savings_regime import (
    ConsumptionSavingsRegime,
    LiquidMargin,
    post_decision_lower_bound,
)
from lcm.regime import Regime as UserRegime
from lcm.solvers import DCEGM, RFCEnvelope
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    FloatND,
    ScalarInt,
    UserParams,
)
from lcm_examples.iskhakov_et_al_2017 import dead
from tests.conftest import DECIMAL_PRECISION, EXACT_KERNEL_SKIP_REASON

pytestmark = pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)

N_PERIODS = 4
N_WAGE_NODES = 5


@categorical(ordered=False)
class ProcessResourcesRegimeId:
    alive: ScalarInt
    dead: ScalarInt


WEALTH_GRID = LinSpacedGrid(start=1.0, stop=60.0, n_points=120)
CONSUMPTION_GRID = LinSpacedGrid(start=0.25, stop=60.0, n_points=600)
SAVINGS_GRID = IrregSpacedGrid(
    points=np.array(tuple(60.0 * (i / 119) ** 3 for i in range(120)))
)

# The head-to-head lives on the wealth interior, where both solvers are
# well-defined. Below `N_BRUTE_LOW_NODES` the coarse consumption grid makes the
# brute oracle undershoot (log utility curves hardest near the borrowing limit,
# and the wage income shifts that region up the wealth grid), where DC-EGM's
# constrained segment is exact. Above the top `N_BRUTE_HIGH_NODES` the brute
# next-wealth lookup edge-clamps at the wealth grid's ceiling (the budget pushes
# the high-wealth continuation past the grid top), so its value saturates while
# DC-EGM keeps resolving.
N_BRUTE_LOW_NODES = 30
N_BRUTE_HIGH_NODES = 30


def wage_income(wage: ContinuousState) -> FloatND:
    """Labor income is the exponential of the Markov log-wage node."""
    return jnp.exp(wage)


def utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def resources(
    *, wealth: ContinuousState, wage_income: FloatND, interest_rate: float
) -> FloatND:
    """Financial resources: return on wealth plus the wage node's income.

    Reads the process state `wage` (through `wage_income`), so the kernel must
    bind the resolved wage node value here rather than a build-time placeholder.
    """
    return (1.0 + interest_rate) * wealth + wage_income


def savings(*, resources: FloatND, consumption: ContinuousAction) -> FloatND:
    return resources - consumption


def next_wealth(savings: FloatND) -> ContinuousState:
    return savings


def inverse_marginal_utility(marginal_continuation: FloatND) -> FloatND:
    return 1.0 / marginal_continuation


def next_wealth_brute(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    interest_rate: float,
    wage_income: FloatND,
) -> ContinuousState:
    return (1.0 + interest_rate) * wealth + wage_income - consumption


def borrowing_constraint(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    interest_rate: float,
    wage_income: FloatND,
) -> BoolND:
    return (
        next_wealth_brute(
            wealth=wealth,
            consumption=consumption,
            interest_rate=interest_rate,
            wage_income=wage_income,
        )
        >= 0.0
    )


def next_regime(*, age: int, final_age_alive: float) -> ScalarInt:
    return jnp.where(
        age >= final_age_alive,
        ProcessResourcesRegimeId.dead,
        ProcessResourcesRegimeId.alive,
    )


DCEGM_SOLVER = DCEGM(
    savings_grid=SAVINGS_GRID,
    n_constrained_points=64,
    envelope=RFCEnvelope(),
)


@functools.cache
def _get_model(solver: str) -> Model:
    ages = AgeGrid(start=40, inclusive_stop=40 + (N_PERIODS - 1) * 10, step="10Y")

    states = {
        "wealth": WEALTH_GRID,
        "wage": RouwenhorstAR1Process(n_points=N_WAGE_NODES),
    }
    if solver == "dcegm":
        alive = ConsumptionSavingsRegime(
            actions={"consumption": CONSUMPTION_GRID},
            states=states,
            state_transitions={"wealth": next_wealth},
            functions={
                "utility": utility,
                "wage_income": wage_income,
                "resources": resources,
                "savings": savings,
                "inverse_marginal_utility": inverse_marginal_utility,
            },
            solver=DCEGM_SOLVER,
            liquid=LiquidMargin(
                state="wealth",
                action="consumption",
                resources="resources",
                post_decision_state="savings",
            ),
        )
    else:
        alive = UserRegime(
            actions={"consumption": CONSUMPTION_GRID},
            states=states,
            state_transitions={"wealth": next_wealth_brute},
            constraints={"borrowing_constraint": borrowing_constraint},
            functions={"utility": utility, "wage_income": wage_income},
        )
    return Model(
        regimes={"dead": dead, "alive": alive},
        ages=ages,
        edges={
            "alive": Transition(
                targets={"alive": (40, 50), "dead": (40, 50, 60)},
                law=DeterministicTransition(func=next_regime),
            )
        },
        regime_id_class=ProcessResourcesRegimeId,
        initial_nodes={ages.exact_values[0]: "alive"},
    )


def _get_params(solver: str) -> UserParams:
    final_age_alive = 40 + (N_PERIODS - 2) * 10
    wage_params = {"mu": 0.0, "sigma": 0.25, "rho": 0.6}
    if solver == "dcegm":
        alive_params = {
            "wage": wage_params,
            "resources": {"interest_rate": 0.0},
        }
    else:
        alive_params = {
            "wage": wage_params,
            "next_wealth": {"interest_rate": 0.0},
            "borrowing_constraint": {"interest_rate": 0.0},
        }
    return {
        "discount_factor": 0.95,
        "final_age_alive": final_age_alive,
        "alive": alive_params,
    }


def test_dcegm_resources_reading_process_matches_dense_brute_force() -> None:
    """DC-EGM with a process-reading `resources` matches dense brute force.

    The wage node enters the budget as income through the regime's own
    resources function. A correct kernel binds the resolved wage grid into both
    the publish-grid resources and the continuation's node expectation, so the
    value function matches the brute oracle up to the brute consumption-grid
    resolution, excluding the lowest wealth nodes.
    """
    dcegm_solution = (
        _get_model("dcegm").solve(params=_get_params("dcegm"), log_level="debug").values
    )
    brute_solution = (
        _get_model("brute").solve(params=_get_params("brute"), log_level="debug").values
    )

    for period in sorted(brute_solution)[:-1]:
        brute_V = np.asarray(brute_solution[period]["alive"])
        dcegm_V = np.asarray(dcegm_solution[period]["alive"])
        assert brute_V.shape == dcegm_V.shape == (N_WAGE_NODES, 120, 1)
        interior = slice(N_BRUTE_LOW_NODES, 120 - N_BRUTE_HIGH_NODES)
        np.testing.assert_allclose(
            dcegm_V[:, interior],
            brute_V[:, interior],
            atol=1e-2,
            rtol=1e-3,
            err_msg=f"period={period}",
        )


_MARGIN = LiquidMargin(
    state="wealth",
    action="consumption",
    resources="resources",
    post_decision_state="savings",
)
_LAWS = {
    "normal": (
        functools.partial(NormalIIDProcess, n_points=3, gauss_hermite=True),
        {"mu": 0.1, "sigma": 0.2},
    ),
    "tauchen": (
        functools.partial(TauchenAR1Process, n_points=3, gauss_hermite=False),
        {"mu": 0.1, "sigma": 0.2, "rho": 0.5, "n_std": 2.0},
    ),
    "rouwenhorst": (
        functools.partial(RouwenhorstAR1Process, n_points=3),
        {"mu": 0.1, "sigma": 0.2, "rho": 0.5},
    ),
}
type _Process = NormalIIDProcess | TauchenAR1Process | RouwenhorstAR1Process


def bequest(wealth: ContinuousState) -> FloatND:
    return jnp.log1p(wealth)


def resources_with_shock(*, wealth: ContinuousState, shock: ContinuousState) -> FloatND:
    return wealth + jnp.exp(shock)


def resources_with_certain_income(*, wealth: ContinuousState, income: float) -> FloatND:
    return wealth + income


def _income_model(
    *, process: _Process | None, replay: Literal["candidate", "grid"]
) -> Model:
    """Two periods of saving out of a risky income, then a bequest.

    Without a process, income is the parameter `income`.
    """
    wealth = LinSpacedGrid(start=0.0, stop=10.0, n_points=21)
    return Model(
        regimes={
            "alive": ConsumptionSavingsRegime(
                states={"wealth": wealth}
                | ({} if process is None else {"shock": process}),
                actions={
                    "consumption": LinSpacedGrid(start=0.01, stop=12.0, n_points=100)
                },
                state_transitions={"wealth": next_wealth},
                functions={
                    "utility": utility,
                    "resources": resources_with_certain_income
                    if process is None
                    else resources_with_shock,
                    "savings": savings,
                    "inverse_marginal_utility": inverse_marginal_utility,
                },
                constraints={
                    "borrowing": post_decision_lower_bound(margin=_MARGIN, lower=0.0)
                },
                liquid=_MARGIN,
                solver=DCEGM(
                    savings_grid=LinSpacedGrid(start=0.0, stop=12.0, n_points=121),
                    replay=replay,
                ),
            ),
            "dead": UserRegime(
                states={"wealth": wealth}, functions={"utility": bequest}
            ),
        },
        regime_id_class=ProcessResourcesRegimeId,
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        initial_nodes={0: "alive"},
        edges={"alive": {"alive": 0, "dead": 1}},
    )


def _solve_and_simulate(
    *, model: Model, params: UserParams, shock: float | None
) -> tuple[FloatND, pd.DataFrame]:
    """First-period values with wealth first, and the simulated panel."""
    params = {"discount_factor": 0.95, **params}
    solution = model.solve(params=params, log_level="off")
    values = solution.value_array(step=0, regime="alive").squeeze("member")
    if shock is not None:
        values = values.transpose("wealth", "shock")
    wealth = jnp.array([0.7, 2.2, 5.0, 8.1])
    frame = model.simulate(
        params=params,
        initial_conditions={
            "age": jnp.zeros(4),
            "wealth": wealth,
            "regime_id": jnp.full(4, ProcessResourcesRegimeId.alive, dtype=jnp.int32),
            **({} if shock is None else {"shock": jnp.full(4, shock)}),
        },
        solution=solution,
        log_level="off",
        seed=3,
    ).to_dataframe()
    return jnp.asarray(values), frame


@pytest.mark.parametrize("law", list(_LAWS))
def test_dcegm_with_runtime_process_parameters_matches_fixed_parameters(
    law: str,
) -> None:
    """Parameters of an income shock give one result in the model and in `params`.

    A regime whose process has parameters in `params` chooses from its action grid in
    the simulation, so the model with fixed parameters does the same here.
    """
    build, parameters = _LAWS[law]
    fixed, fixed_frame = _solve_and_simulate(
        model=_income_model(process=build(**parameters), replay="grid"),
        params={},
        shock=0.15,
    )
    runtime, runtime_frame = _solve_and_simulate(
        model=_income_model(process=build(), replay="candidate"),
        params={"alive": {"shock": parameters}},
        shock=0.15,
    )
    assert np.isfinite(np.asarray(fixed)).all()
    np.testing.assert_array_almost_equal(runtime, fixed, decimal=DECIMAL_PRECISION - 1)
    for column in ("value", "consumption", "wealth", "shock"):
        np.testing.assert_array_almost_equal(
            runtime_frame[column], fixed_frame[column], decimal=DECIMAL_PRECISION - 1
        )


@pytest.mark.parametrize("at_runtime", [False, True])
@pytest.mark.parametrize("gauss_hermite", [False, True])
def test_dcegm_with_a_shock_without_risk_matches_certain_income(
    *, gauss_hermite: bool, at_runtime: bool
) -> None:
    """With `sigma=0`, values and simulated choices are those of the riskless model."""
    build = functools.partial(
        NormalIIDProcess,
        n_points=3,
        gauss_hermite=gauss_hermite,
        n_std=None if gauss_hermite else 2.0,
    )
    parameters = {"mu": 0.1, "sigma": 0.0}
    replay = "grid" if at_runtime else "candidate"
    risky, risky_frame = _solve_and_simulate(
        model=_income_model(
            process=build(**({} if at_runtime else parameters)), replay=replay
        ),
        params={"alive": {"shock": parameters}} if at_runtime else {},
        shock=0.1,
    )
    certain, certain_frame = _solve_and_simulate(
        model=_income_model(process=None, replay=replay),
        params={"alive": {"resources": {"income": float(np.exp(0.1))}}},
        shock=None,
    )
    np.testing.assert_array_almost_equal(
        risky,
        np.repeat(np.asarray(certain)[:, None], 3, axis=1),
        decimal=DECIMAL_PRECISION - 1,
    )
    for column in ("value", "consumption", "wealth"):
        np.testing.assert_array_almost_equal(
            risky_frame[column], certain_frame[column], decimal=DECIMAL_PRECISION - 1
        )


@pytest.mark.parametrize("at_runtime", [False, True])
def test_dcegm_with_one_income_node_matches_certain_income(*, at_runtime: bool) -> None:
    """An AR(1) income with one node is a certain income at that node."""
    build = functools.partial(TauchenAR1Process, n_points=1, gauss_hermite=True)
    parameters = {"mu": 0.1, "rho": 0.5, "sigma": 0.2}
    values, _ = _solve_and_simulate(
        model=_income_model(
            process=build(**({} if at_runtime else parameters)), replay="candidate"
        ),
        params={"alive": {"shock": parameters}} if at_runtime else {},
        shock=0.2,
    )
    certain, _ = _solve_and_simulate(
        model=_income_model(process=None, replay="candidate"),
        params={"alive": {"resources": {"income": float(np.exp(0.2))}}},
        shock=None,
    )
    np.testing.assert_array_almost_equal(
        values, np.asarray(certain)[:, None], decimal=DECIMAL_PRECISION - 1
    )


@categorical(ordered=False)
class Work:
    no: ScalarInt
    yes: ScalarInt


def utility_with_wage_shock(
    *, consumption: ContinuousAction, work: DiscreteAction, shock: ContinuousState
) -> FloatND:
    """Work pays 0.75 at a positive shock and costs 0.25 otherwise."""
    return jnp.log(consumption) + work * jnp.where(shock > 0, 0.75, -0.25)


def resources_plus_one(wealth: ContinuousState) -> FloatND:
    return wealth + 1.0


@pytest.mark.parametrize("replay", ["candidate", "grid"])
def test_dcegm_chooses_at_the_simulated_shock_if_all_nodes_coincide(
    replay: Literal["candidate", "grid"],
) -> None:
    """No policy is read for a shock that is not the common node.

    With log utility, a discount factor of 1/2 and the value `log(1 + savings)` of
    savings, resources of 5 give consumption 4 at either choice of work.
    """
    wealth = LinSpacedGrid(start=0.0, stop=12.0, n_points=49)
    model = Model(
        regimes={
            "alive": ConsumptionSavingsRegime(
                states={
                    "wealth": wealth,
                    "shock": NormalIIDProcess(
                        n_points=3,
                        gauss_hermite=True,
                        mu=0.0,
                        sigma=0.0,
                        simulated_draws="nodes",
                    ),
                },
                actions={
                    "consumption": LinSpacedGrid(start=0.25, stop=12.0, n_points=48),
                    "work": DiscreteGrid(category_class=Work),
                },
                state_transitions={"wealth": next_wealth},
                functions={
                    "utility": utility_with_wage_shock,
                    "resources": resources_plus_one,
                    "savings": savings,
                    "inverse_marginal_utility": inverse_marginal_utility,
                },
                constraints={
                    "borrowing": post_decision_lower_bound(margin=_MARGIN, lower=0.0)
                },
                liquid=_MARGIN,
                solver=DCEGM(savings_grid=wealth, replay=replay),
            ),
            "dead": UserRegime(
                states={"wealth": wealth}, functions={"utility": bequest}
            ),
        },
        regime_id_class=ProcessResourcesRegimeId,
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        initial_nodes={0: "alive"},
        edges={"alive": {"dead": 0}},
    )
    first = (
        model.simulate(
            params={"discount_factor": 0.5},
            initial_conditions={
                "age": jnp.zeros(3),
                "wealth": jnp.full(3, 4.0),
                "shock": jnp.array([-1.0, 0.0, 1.0]),
                "regime_id": jnp.full(
                    3, ProcessResourcesRegimeId.alive, dtype=jnp.int32
                ),
            },
            log_level="off",
            seed=0,
        )
        .to_dataframe(use_categorical_codes=True)
        .query("period == 0")
    )
    np.testing.assert_array_equal(first["work"], [0, 0, 1])
    np.testing.assert_array_almost_equal(
        first["consumption"], np.full(3, 4.0), decimal=DECIMAL_PRECISION - 1
    )
    np.testing.assert_array_almost_equal(
        first["value"],
        np.log(4.0) + 0.5 * np.log(2.0) + np.array([0.0, 0.0, 0.75]),
        decimal=DECIMAL_PRECISION - 1,
    )
