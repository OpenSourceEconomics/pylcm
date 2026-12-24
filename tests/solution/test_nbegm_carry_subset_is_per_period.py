"""A ride-along NB-EGM kernel carries only the targets its own period reads.

The continuation carries are passed to a period's compiled core as a pytree. A
period reads the targets its own period reaches, which in a model whose reachable
set varies over the lifecycle is narrower than the union across all periods.
Filtering to the union would hand each core carries it never indexes.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from lcm import (
    AgeGrid,
    ByAge,
    ConsumptionSavingsRegime,
    LinSpacedGrid,
    LiquidMargin,
    Model,
    Regime,
    StochasticTransition,
    TauchenAR1Process,
    Transition,
    categorical,
)
from lcm.exceptions import RegimeInitializationError
from lcm.solvers import DCEGM, NBEGM, GridSearch, OneMarginSolver, RFCEnvelope
from lcm.typing import ContinuousAction, ContinuousState, FloatND, ScalarInt
from tests.conftest import DECIMAL_PRECISION
from tests.test_models import nbegm_jump_ride_along_toy as toy

_REGIME = "alive"

_DISCOUNT_FACTOR = 0.95
_INTEREST_RATE = 0.03
_VALUE_OF_DEATH = 2.5
_SAVINGS_GRID = LinSpacedGrid(start=0.0, stop=14.0, n_points=281)


@pytest.fixture(scope="module")
def model() -> Model:
    """A ride-along NB-EGM model whose reachable target set varies by period."""
    return toy.build_model(
        variant="nbegm",
        n_periods=4,
        n_liquid=8,
        n_consumption=8,
        liquid_max=10.0,
        n_savings=8,
        savings_max=8.0,
    )


def test_the_toy_reaches_different_targets_in_different_periods(
    model: Model,
) -> None:
    """The union of reachable targets is strictly wider than any single period's.

    Without this the carry-subset invariant below would hold trivially.
    """
    reachability = model.reachability.solution
    union = set(reachability.union_targets(source=_REGIME))
    per_period = [
        set(reachability.targets(step=period, source=_REGIME))
        for period in model._regimes[_REGIME].solution.period_kernels
    ]
    assert all(targets < union for targets in per_period)


def test_each_period_kernel_carries_exactly_its_own_periods_targets(
    model: Model,
) -> None:
    """A period's carry set is that period's reachable targets, not the union."""
    reachability = model.reachability.solution
    period_kernels = model._regimes[_REGIME].solution.period_kernels
    carried = {
        period: set(kernel.stateful_targets)  # ty: ignore[missing-attribute]
        for period, kernel in period_kernels.items()
    }
    expected = {
        period: set(reachability.targets(step=period, source=_REGIME))
        for period in period_kernels
    }
    assert carried == expected


def test_a_target_without_states_is_among_the_carries(
    stateless_terminal_models: dict[str, Model],
) -> None:
    """The stateless `dead` is carried in every period in which it is reachable."""
    kernels = stateless_terminal_models["nbegm"]._regimes["a"].solution.period_kernels
    carried = {
        period: set(kernel.stateful_targets)  # ty: ignore[missing-attribute]
        for period, kernel in kernels.items()
    }
    living = set(stateless_terminal_models["nbegm"]._regimes) - {"dead"}
    assert carried == {0: living | {"dead"}, 1: {"dead"}}


def test_last_decision_before_a_stateless_terminal_regime_has_the_closed_form_value(
    stateless_terminal_models: dict[str, Model],
) -> None:
    """The agent consumes all resources and gets the discounted value of death."""
    model = stateless_terminal_models["nbegm"]
    solution = model.solve(
        params={"discount_factor": _DISCOUNT_FACTOR}, log_level="debug"
    )
    liquid = _LIQUID_GRID.to_jax()
    for regime_name in solution.values[1]:
        if regime_name == "dead":
            continue
        income = _INCOME[regime_name].get_gridpoints()
        resources = (1 + _INTEREST_RATE) * liquid + jnp.exp(income)[:, None]
        expected = jnp.log(resources) + _DISCOUNT_FACTOR * _VALUE_OF_DEATH
        np.testing.assert_array_almost_equal(
            np.squeeze(solution.values[1][regime_name]),
            expected,
            decimal=DECIMAL_PRECISION,
        )


def test_stateless_terminal_regime_has_the_values_of_one_with_an_unused_state(
    stateless_terminal_models: dict[str, Model],
) -> None:
    """Giving `dead` a state its utility ignores leaves every value unchanged."""
    params = {"discount_factor": _DISCOUNT_FACTOR}
    stateless = stateless_terminal_models["nbegm"]
    with_state = _model_ending_in_dead(
        solver=NBEGM(savings_grid=_SAVINGS_GRID),
        n_living=len(stateless._regimes) - 1,
        dead=Regime(
            states={"liquid": _LIQUID_GRID},
            functions={"utility": _utility_dead_with_liquid},
        ),
    )
    got = stateless.solve(params=params, log_level="debug").values
    expected = with_state.solve(params=params, log_level="debug").values
    for period in (0, 1):
        for regime_name in set(got[period]) - {"dead"}:
            np.testing.assert_array_almost_equal(
                got[period][regime_name],
                expected[period][regime_name],
                decimal=DECIMAL_PRECISION,
            )


@pytest.mark.parametrize("reference", ["dcegm", "grid_search"])
def test_stateless_terminal_regime_values_match_other_solvers(
    *, stateless_terminal_models: dict[str, Model], reference: str
) -> None:
    """NBEGM agrees with DCEGM and with a fine grid search at every decision age."""
    params = {"discount_factor": _DISCOUNT_FACTOR}
    got = (
        stateless_terminal_models["nbegm"]
        .solve(params=params, log_level="debug")
        .values
    )
    expected = (
        stateless_terminal_models[reference]
        .solve(params=params, log_level="debug")
        .values
    )
    for period in (0, 1):
        for regime_name in got[period]:
            np.testing.assert_allclose(
                np.squeeze(got[period][regime_name]),
                np.squeeze(expected[period][regime_name]),
                atol=2e-3,
            )


def test_nbegm_with_one_state_refuses_a_target_without_states() -> None:
    """With liquid wealth as the only state, the target must carry it too."""
    with pytest.raises(
        RegimeInitializationError,
        match=r"'dead', which does not carry the state 'liquid'.*DCEGM",
    ):
        _one_state_model(
            solver=NBEGM(savings_grid=_SAVINGS_GRID),
            dead=Regime(functions={"utility": _utility_dead}),
        )


@pytest.mark.parametrize("alternative", ["dcegm", "grid_search", "state_in_dead"])
def test_each_alternative_the_refusal_names_solves_the_model(alternative: str) -> None:
    """The agent consumes all resources and gets the discounted value of death."""
    solver, dead = {
        "dcegm": (
            DCEGM(savings_grid=_SAVINGS_GRID),
            Regime(functions={"utility": _utility_dead}),
        ),
        "grid_search": (
            GridSearch(),
            Regime(functions={"utility": _utility_dead}),
        ),
        "state_in_dead": (
            NBEGM(savings_grid=_SAVINGS_GRID),
            Regime(
                states={"liquid": _LIQUID_GRID},
                functions={"utility": _utility_dead_with_liquid},
            ),
        ),
    }[alternative]
    solution = _one_state_model(solver=solver, dead=dead).solve(
        params={"discount_factor": _DISCOUNT_FACTOR}, log_level="debug"
    )
    # An agent without liquid wealth has nothing to consume.
    liquid = _LIQUID_GRID.to_jax()[1:]
    expected = (
        jnp.log((1 + _INTEREST_RATE) * liquid) + _DISCOUNT_FACTOR * _VALUE_OF_DEATH
    )
    np.testing.assert_allclose(
        np.squeeze(solution.values[0]["a"])[1:],
        expected,
        atol=2e-2 if alternative == "grid_search" else 10.0**-DECIMAL_PRECISION,
    )


def _one_state_model(*, solver: OneMarginSolver | GridSearch, dead: Regime) -> Model:
    return Model(
        regimes={"a": _living_regime(solver=solver, income=None), "dead": dead},
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_OneLivingRegimeId,
        initial_nodes={0: ("a",)},
        edges={"a": Transition(law=ByAge(cases={0: "dead"}))},
    )


@categorical(ordered=False)
class _OneLivingRegimeId:
    a: ScalarInt
    dead: ScalarInt


@categorical(ordered=False)
class _TwoLivingRegimesId:
    a: ScalarInt
    b: ScalarInt
    dead: ScalarInt


# The lowest node is the liquid wealth of an agent who saves nothing, so no solver
# reads the next value function below its grid.
_LIQUID_GRID = LinSpacedGrid(start=0.0, stop=14.0, n_points=225)
_N_CONSUMPTION_GRID_SEARCH = 20001
_INCOME = {
    name: TauchenAR1Process(
        n_points=3,
        gauss_hermite=False,
        rho=rho,
        sigma=0.2,
        mu=0.0,
        n_std=2.0,
        simulated_draws="continuous",
    )
    for name, rho in {"a": 0.3, "b": 0.8}.items()
}


def _utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _utility_dead() -> FloatND:
    return jnp.asarray(_VALUE_OF_DEATH)


def _utility_dead_with_liquid(liquid: ContinuousState) -> FloatND:
    return _VALUE_OF_DEATH + 0.0 * liquid


def _resources(*, liquid: ContinuousState, income: ContinuousState) -> FloatND:
    return (1 + _INTEREST_RATE) * liquid + jnp.exp(income)


def _resources_without_income(liquid: ContinuousState) -> FloatND:
    return (1 + _INTEREST_RATE) * liquid


def _savings(*, resources: FloatND, consumption: ContinuousAction) -> FloatND:
    return resources - consumption


def _next_liquid(savings: FloatND) -> ContinuousState:
    return savings


def _inverse_marginal_utility(marginal_continuation: FloatND) -> FloatND:
    return 1.0 / marginal_continuation


def _feasible(savings: FloatND) -> FloatND:
    return savings >= 0


def _probability_half() -> FloatND:
    return jnp.asarray(0.5)


def _probability_quarter() -> FloatND:
    return jnp.asarray(0.25)


@pytest.fixture(scope="module", params=[1, 2], ids=["one_living", "two_living"])
def stateless_terminal_models(request: pytest.FixtureRequest) -> dict[str, Model]:
    """The same model under three solvers; `dead` has no states.

    Death is possible after the first age and certain after the second.
    """
    solvers = {
        "nbegm": NBEGM(savings_grid=_SAVINGS_GRID),
        "dcegm": DCEGM(savings_grid=_SAVINGS_GRID, envelope=RFCEnvelope()),
        "grid_search": GridSearch(),
    }
    return {
        name: _model_ending_in_dead(
            solver=solver,
            n_living=request.param,
            dead=Regime(functions={"utility": _utility_dead}),
        )
        for name, solver in solvers.items()
    }


def _living_regime(
    *, solver: OneMarginSolver | GridSearch, income: TauchenAR1Process | None
) -> ConsumptionSavingsRegime:
    functions = {
        "utility": _utility,
        "resources": _resources_without_income if income is None else _resources,
        "savings": _savings,
    }
    if isinstance(solver, GridSearch):
        n_consumption = _N_CONSUMPTION_GRID_SEARCH
        constraints = {"feasible": _feasible}
    else:
        n_consumption = 9
        constraints = {}
        functions["inverse_marginal_utility"] = _inverse_marginal_utility
    return ConsumptionSavingsRegime(
        states={"liquid": _LIQUID_GRID}
        | ({} if income is None else {"income": income}),
        state_transitions={"liquid": _next_liquid},
        actions={
            "consumption": LinSpacedGrid(start=0.01, stop=18.0, n_points=n_consumption)
        },
        constraints=constraints,
        functions=functions,
        solver=solver,
        liquid=LiquidMargin(
            state="liquid",
            action="consumption",
            resources="resources",
            post_decision_state="savings",
        ),
    )


def _model_ending_in_dead(
    *, solver: OneMarginSolver | GridSearch, n_living: int, dead: Regime
) -> Model:
    half = StochasticTransition(func=_probability_half)
    quarter = StochasticTransition(func=_probability_quarter)
    if n_living == 1:
        names = ("a",)
        first_law = {"a": half, "dead": half}
    else:
        names = ("a", "b")
        first_law = {"a": half, "b": quarter, "dead": quarter}
    return Model(
        regimes={
            **{
                name: _living_regime(solver=solver, income=_INCOME[name])
                for name in names
            },
            "dead": dead,
        },
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_OneLivingRegimeId if n_living == 1 else _TwoLivingRegimesId,
        initial_nodes={0: names},
        edges={
            name: Transition(law=ByAge(cases={0: first_law, 1: "dead"}))
            for name in names
        },
    )
