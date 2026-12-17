"""Carried states: imputed during solve, seeded and evolved during simulate.

A `Phased(solve=callable, simulate=Grid)` value in `Regime.states` gives a
quantity two roles:
- solve: a derived function (here, pension wealth imputed from AIME) that never
  becomes a grid dimension, so the solve grid is unchanged;
- simulate: a genuine state seeded from the initial conditions and carried
  forward each period via its regular `state_transitions` law, read by
  simulate functions instead of the solve-phase imputation.
"""

from collections.abc import Mapping
from typing import cast

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from lcm import (
    AgeGrid,
    DeterministicTransition,
    DiscreteGrid,
    LinSpacedGrid,
    Model,
    Phased,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm.exceptions import InvalidInitialConditionsError, ModelInitializationError
from lcm.regime import Regime as UserRegime
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteState,
    FloatND,
    ScalarInt,
)


@categorical(ordered=False)
class RegimeId:
    working: ScalarInt
    dead: ScalarInt


def _next_regime(age: float) -> ScalarInt:
    return jnp.where(age < 62, RegimeId.working, RegimeId.dead)


WORKING_EDGES = {
    "working": Transition(
        targets={"working": 60, "dead": (60, 62)},
        law=DeterministicTransition(func=_next_regime),
    )
}


def _impute_pension_wealth(aime: ContinuousState) -> ContinuousState:
    """Solve-phase pension wealth: imputed from AIME."""
    return aime * 0.1


def _evolve_pension_wealth(pension_wealth: ContinuousState) -> ContinuousState:
    """Simulate-phase pension wealth: grows by a fixed factor each period."""
    return pension_wealth * 1.03


def _utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _next_wealth(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    pension_wealth: ContinuousState,
) -> ContinuousState:
    return wealth - consumption + pension_wealth


def _next_aime(aime: ContinuousState) -> ContinuousState:
    return aime


def _consumption_leq_wealth(
    *, consumption: ContinuousAction, wealth: ContinuousState
) -> BoolND:
    return consumption <= wealth


def _build_pension_regime() -> UserRegime:
    """A non-terminal regime whose pension wealth is a carried state."""
    return UserRegime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10),
            "aime": LinSpacedGrid(start=1.0, stop=50.0, n_points=5),
            "pension_wealth": Phased(
                solve=_impute_pension_wealth,
                simulate=LinSpacedGrid(start=0.0, stop=20.0, n_points=4),
            ),
        },
        state_transitions={
            "wealth": _next_wealth,
            "aime": _next_aime,
            "pension_wealth": _evolve_pension_wealth,
        },
        actions={"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        constraints={"feasible_consumption": _consumption_leq_wealth},
        functions={"utility": _utility},
    )


def _zero_utility() -> float:
    return 0.0


_DEAD = UserRegime(functions={"utility": _zero_utility})


def _build_pension_model(*, pension_as_pair: bool) -> Model:
    """A two-regime model with pension wealth as a state pair or a plain function.

    With `pension_as_pair=False` pension wealth is an ordinary derived function
    of AIME, present in both phases; this is the behavior the state-pair's solve
    phase must reproduce exactly.
    """
    if pension_as_pair:
        working = _build_pension_regime()
    else:
        working = UserRegime(
            states={
                "wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10),
                "aime": LinSpacedGrid(start=1.0, stop=50.0, n_points=5),
            },
            state_transitions={"wealth": _next_wealth, "aime": _next_aime},
            actions={"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
            constraints={"feasible_consumption": _consumption_leq_wealth},
            functions={"utility": _utility, "pension_wealth": _impute_pension_wealth},
        )
    return Model(
        regimes={"working": working, "dead": _DEAD},
        ages=AgeGrid(start=60, inclusive_stop=64, step="2Y"),
        regime_id_class=RegimeId,
        initial_nodes={60: "working"},
        edges=WORKING_EDGES,
    )


def test_regime_accepts_carried_state_in_states() -> None:
    """A `Phased(solve=callable, simulate=Grid)` is a valid value in `Regime.states`."""
    regime = _build_pension_regime()
    assert isinstance(regime.states["pension_wealth"], Phased)


def test_get_all_functions_exposes_carried_law() -> None:
    """`get_all_functions` exposes a carried state's law under `next_<name>`.

    The params template lists the law's parameters under `next_<name>`, so
    Series-parameter conversion (which looks each template function up by
    that name) requires the law to be resolvable there as well.
    """
    regime = _build_pension_regime()
    funcs = regime.get_all_functions()
    assert funcs["next_pension_wealth"] is _evolve_pension_wealth


def test_solve_grid_excludes_carried_state() -> None:
    """A carried state is a function in solve, so it is not a solve grid dimension."""
    model = _build_pension_model(pension_as_pair=True)
    solve_state_names = model._regimes["working"].solution.state_names
    assert set(solve_state_names) == {"wealth", "aime"}


def _solve_pension_model(model: Model) -> Mapping[int, Mapping[str, FloatND]]:
    params = cast("dict[str, dict[str, dict[str, float]]]", model.get_params_template())
    params["working"]["koopmans_aggregator"]["discount_factor"] = 0.95
    return model.solve(params=params, log_level="debug").values


def test_carried_state_solves_like_plain_function() -> None:
    """Imputing pension wealth via a carried state gives the same value function
    as imputing it via an ordinary derived function."""
    pair_solution = _solve_pension_model(_build_pension_model(pension_as_pair=True))
    plain_solution = _solve_pension_model(_build_pension_model(pension_as_pair=False))

    for period, regime_to_V in plain_solution.items():
        for regime_name, expected_V in regime_to_V.items():
            assert bool(jnp.allclose(pair_solution[period][regime_name], expected_V))


def _simulate_pension(*, model: Model, pension_seed: list[float]) -> pd.DataFrame:
    params = cast("dict[str, dict[str, dict[str, float]]]", model.get_params_template())
    params["working"]["koopmans_aggregator"]["discount_factor"] = 0.95
    n = len(pension_seed)
    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.full(n, 50.0),
            "aime": jnp.full(n, 20.0),
            "pension_wealth": jnp.asarray(pension_seed),
            "age": jnp.full(n, 60.0),
            "regime_id": jnp.array([RegimeId.working] * n),
        },
    )
    working = result.to_dataframe().query('regime_name == "working"')
    return working.set_index(["agent_id", "period"]).sort_index()


def test_simulate_seeds_and_evolves_true_pension_wealth() -> None:
    """Pension wealth is seeded from the initial conditions and evolved by its own
    transition each period (the true value, not the AIME imputation)."""
    sim = _simulate_pension(
        model=_build_pension_model(pension_as_pair=True), pension_seed=[5.0, 15.0]
    )
    pension = sim["pension_wealth"]
    np.testing.assert_allclose(pension.loc[(0, 0)], 5.0)
    np.testing.assert_allclose(pension.loc[(1, 0)], 15.0)
    np.testing.assert_allclose(pension.loc[(0, 1)], 5.0 * 1.03)
    np.testing.assert_allclose(pension.loc[(1, 1)], 15.0 * 1.03)


def test_simulate_decides_on_imputed_but_accounts_on_true_pension() -> None:
    """Two agents with equal AIME impute equal pension, so they choose the same
    consumption; their realized next wealth differs by exactly the true-pension gap."""
    sim = _simulate_pension(
        model=_build_pension_model(pension_as_pair=True), pension_seed=[5.0, 15.0]
    )
    consumption = sim["consumption"]
    np.testing.assert_allclose(consumption.loc[(0, 0)], consumption.loc[(1, 0)])

    wealth = sim["wealth"]
    np.testing.assert_allclose(wealth.loc[(1, 1)] - wealth.loc[(0, 1)], 15.0 - 5.0)


def test_simulate_compiled_runtime_carries_carried_state() -> None:
    """Compiled next-state dispatch consumes the seeded simulation-only state."""
    model = Model(
        regimes={"working": _build_pension_regime(), "dead": _DEAD},
        ages=AgeGrid(start=60, inclusive_stop=64, step="2Y"),
        regime_id_class=RegimeId,
        initial_nodes={60: "working"},
        edges=WORKING_EDGES,
    )
    params = cast("dict[str, dict[str, dict[str, float]]]", model.get_params_template())
    params["working"]["koopmans_aggregator"]["discount_factor"] = 0.95
    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.full(2, 50.0),
            "aime": jnp.full(2, 20.0),
            "pension_wealth": jnp.asarray([5.0, 15.0]),
            "age": jnp.full(2, 60.0),
            "regime_id": jnp.array([RegimeId.working] * 2),
        },
    )
    sim = (
        result.to_dataframe()
        .query('regime_name == "working"')
        .set_index(["agent_id", "period"])
        .sort_index()
    )
    np.testing.assert_allclose(sim["pension_wealth"].loc[(0, 1)], 5.0 * 1.03)


@categorical(ordered=False)
class _ThreeRegimeId:
    working: ScalarInt
    retired: ScalarInt
    dead: ScalarInt


def _retired_imputed_pension_wealth() -> ContinuousState:
    return jnp.asarray(12.0)


def _retired_utility(pension_wealth: ContinuousState) -> FloatND:
    return jnp.log(pension_wealth)


_DEAD3 = UserRegime(functions={"utility": _zero_utility})


def _build_handover_model() -> Model:
    """Three regimes where retirement keeps only the carried pension wealth.

    The working regime hands over nothing but the carried state to `retired`
    (no ordinary state is shared), so the carried law is the only state
    hand-over on the crossing.
    """
    working = UserRegime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10),
            "aime": LinSpacedGrid(start=1.0, stop=50.0, n_points=5),
            "pension_wealth": Phased(
                solve=_impute_pension_wealth,
                simulate=LinSpacedGrid(start=0.0, stop=20.0, n_points=4),
            ),
        },
        state_transitions={
            "wealth": _next_wealth,
            "aime": _next_aime,
            "pension_wealth": _evolve_pension_wealth,
        },
        actions={"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        constraints={"feasible_consumption": _consumption_leq_wealth},
        functions={"utility": _utility},
    )
    retired = UserRegime(
        states={
            "pension_wealth": Phased(
                solve=_retired_imputed_pension_wealth,
                simulate=LinSpacedGrid(start=0.0, stop=20.0, n_points=4),
            ),
        },
        state_transitions={"pension_wealth": _evolve_pension_wealth},
        functions={"utility": _retired_utility},
    )
    return Model(
        regimes={"working": working, "retired": retired, "dead": _DEAD3},
        ages=AgeGrid(start=60, inclusive_stop=66, step="2Y"),
        regime_id_class=_ThreeRegimeId,
        initial_nodes={60: "working"},
        edges={"working": {"working": 60, "retired": 62}, "retired": {"dead": 64}},
    )


def test_simulate_evolves_carried_state_across_carried_only_handover() -> None:
    """The carried value is evolved, not frozen, on a carried-only crossing.

    Retirement keeps only pension wealth; entering it, the working regime's
    carried law must apply, so the carried value grows by its factor instead
    of being copied unchanged.
    """
    model = _build_handover_model()
    params = cast("dict[str, dict[str, dict[str, float]]]", model.get_params_template())
    params["working"]["koopmans_aggregator"]["discount_factor"] = 0.95
    params["retired"]["koopmans_aggregator"]["discount_factor"] = 0.95
    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.full(1, 50.0),
            "aime": jnp.full(1, 20.0),
            "pension_wealth": jnp.asarray([10.0]),
            "age": jnp.full(1, 60.0),
            "regime_id": jnp.array([_ThreeRegimeId.working]),
        },
    )
    sim = result.to_dataframe().set_index(["agent_id", "period"]).sort_index()
    assert sim.loc[(0, 2), "regime_name"] == "retired"
    np.testing.assert_allclose(
        float(cast("float", sim.loc[(0, 2), "pension_wealth"])), 10.0 * 1.03**2
    )


def test_solve_V_axis_order_follows_canonical_state_order() -> None:
    """V arrays are indexed by the solve states in canonical order.

    The productmap axis order is the engine's load-bearing invariant: V's
    axes are exactly the solve grid states (a carried state contributes none),
    ordered
    discrete-first then continuous in declaration order. Distinct grid sizes
    pin each axis to its state.
    """
    model = _build_pension_model(pension_as_pair=True)
    solution = _solve_pension_model(model)
    for regime_to_V in solution.values():
        if "working" in regime_to_V:
            # wealth has 10 points, aime 5; pension_wealth contributes no axis;
            # the trailing axis is the member axis.
            assert regime_to_V["working"].shape == (10, 5, 1)


def _pension_double(pension_wealth: ContinuousState) -> FloatND:
    return pension_wealth * 2.0


def test_additional_targets_read_carried_value() -> None:
    """`to_dataframe(additional_targets=...)` evaluates on the carried value.

    Simulate-phase consumers must see the carried state as the agent's true
    value, not the solve-phase imputation — only the decision (argmax over
    the solved policy) reads the imputed value.
    """
    regime = _build_pension_regime()
    regime = regime.replace(
        functions={**regime.functions, "pension_double": _pension_double},
        output_only_functions=("pension_double",),
    )
    model = Model(
        regimes={"working": regime, "dead": _DEAD},
        ages=AgeGrid(start=60, inclusive_stop=64, step="2Y"),
        regime_id_class=RegimeId,
        initial_nodes={60: "working"},
        edges=WORKING_EDGES,
    )
    params = cast("dict[str, dict[str, dict[str, float]]]", model.get_params_template())
    params["working"]["koopmans_aggregator"]["discount_factor"] = 0.95
    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.full(1, 50.0),
            "aime": jnp.full(1, 20.0),
            "pension_wealth": jnp.asarray([5.0]),
            "age": jnp.full(1, 60.0),
            "regime_id": jnp.array([RegimeId.working]),
        },
    )
    sim = (
        result.to_dataframe(additional_targets=["pension_double"])
        .query('regime_name == "working"')
        .set_index(["agent_id", "period"])
        .sort_index()
    )
    np.testing.assert_allclose(
        float(cast("float", sim.loc[(0, 0), "pension_double"])), 2.0 * 5.0
    )


def _pension_leq_four(pension_wealth: ContinuousState) -> BoolND:
    return pension_wealth <= 4.0


def test_initial_feasibility_checks_seeded_carried_value() -> None:
    """A constraint on a carried state is checked against the seeded value.

    The solve-phase imputation may be feasible while the agent's true carried
    value violates the constraint; the initial-conditions feasibility check
    must catch that.
    """
    regime = _build_pension_regime()
    regime = regime.replace(
        constraints={**regime.constraints, "pension_cap": _pension_leq_four}
    )
    model = Model(
        regimes={"working": regime, "dead": _DEAD},
        ages=AgeGrid(start=60, inclusive_stop=64, step="2Y"),
        regime_id_class=RegimeId,
        initial_nodes={60: "working"},
        edges=WORKING_EDGES,
    )
    params = cast("dict[str, dict[str, dict[str, float]]]", model.get_params_template())
    params["working"]["koopmans_aggregator"]["discount_factor"] = 0.95
    # Imputed pension is aime * 0.1 = 2.0 (feasible); the carried value 5.0
    # violates the cap and must be rejected.
    with pytest.raises(InvalidInitialConditionsError):
        model.simulate(
            log_level="debug",
            params=params,
            initial_conditions={
                "wealth": jnp.full(1, 50.0),
                "aime": jnp.full(1, 20.0),
                "pension_wealth": jnp.asarray([5.0]),
                "age": jnp.full(1, 60.0),
                "regime_id": jnp.array([RegimeId.working]),
            },
        )


def test_constraint_reading_next_carried_state_is_rejected_early() -> None:
    """A constraint reading a carried state's next value is rejected at model build.

    The solve phase imputes a carried state, so its next value has no producer
    there and the solve feasibility DAG would be left with an unsupplied argument.
    The model is rejected at construction, naming the carried next-state. Reading
    the current carried value stays valid — see
    `test_initial_feasibility_checks_seeded_carried_value`.
    """

    def _cap_on_next_pension(next_pension_wealth: float) -> bool:
        return next_pension_wealth >= 0.0

    working = UserRegime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10),
            "aime": LinSpacedGrid(start=1.0, stop=50.0, n_points=5),
            "pension_wealth": Phased(
                solve=_impute_pension_wealth,
                simulate=LinSpacedGrid(start=0.0, stop=20.0, n_points=4),
            ),
        },
        state_transitions={
            "wealth": _next_wealth,
            "aime": _next_aime,
            "pension_wealth": _evolve_pension_wealth,
        },
        actions={"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        constraints={"cap_on_next_pension": _cap_on_next_pension},
        functions={"utility": _utility},
    )
    with pytest.raises(ModelInitializationError, match="next value of a carried state"):
        Model(
            regimes={"working": working, "dead": _DEAD},
            ages=AgeGrid(start=60, inclusive_stop=64, step="2Y"),
            regime_id_class=RegimeId,
            initial_nodes={60: "working"},
            edges=WORKING_EDGES,
        )


def test_solved_V_is_accepted_back_by_simulate() -> None:
    """A solved value function round-trips into `simulate` for a carried state.

    A carried state is derived during backward induction, so it contributes no
    axis to the solved value function. Handing that value function straight
    back to `simulate` — the estimation loop's pattern, one solve reused across
    many simulations — must be accepted rather than rejected for having one
    axis fewer than the regime declares states.
    """
    model = _build_pension_model(pension_as_pair=True)
    params = cast("dict[str, dict[str, dict[str, float]]]", model.get_params_template())
    params["working"]["koopmans_aggregator"]["discount_factor"] = 0.95
    period_to_regime_to_V_arr = model.solve(params=params, log_level="debug")
    result = model.simulate(
        log_level="debug",
        params=params,
        solution=period_to_regime_to_V_arr,
        initial_conditions={
            "wealth": jnp.full(1, 50.0),
            "aime": jnp.full(1, 20.0),
            "pension_wealth": jnp.asarray([2.0]),
            "age": jnp.full(1, 60.0),
            "regime_id": jnp.array([RegimeId.working]),
        },
    )
    assert result.n_agents == 1


@categorical(ordered=False)
class _MarkovRegimeId:
    source: ScalarInt
    target: ScalarInt
    done: ScalarInt


@categorical(ordered=False)
class _Level:
    low: ScalarInt
    high: ScalarInt


def _level_row() -> FloatND:
    return jnp.asarray([0.25, 0.75])


def _impute_level() -> DiscreteState:
    return jnp.int32(_Level.low)


def _keep_level(level: DiscreteState) -> DiscreteState:
    return level


def _level_utility(level: DiscreteState) -> FloatND:
    return 1.0 * level


def _build_markov_entry_model(*, carried: bool) -> Model:
    """A Markov law in `source` draws the `level` that `target` keeps.

    With `carried=True` the target keeps `level` only during simulation.
    """
    grid = DiscreteGrid(category_class=_Level)
    return Model(
        regimes={
            "source": UserRegime(
                states={"level": grid},
                state_transitions={"level": StochasticTransition(func=_level_row)},
                functions={"utility": _level_utility},
            ),
            "target": UserRegime(
                states={
                    "level": Phased(solve=_impute_level, simulate=grid)
                    if carried
                    else grid
                },
                state_transitions={"level": _keep_level},
                functions={"utility": _level_utility},
            ),
            "done": UserRegime(functions={"utility": _zero_utility}),
        },
        edges={"source": {"target": 0}, "target": {"done": 1}},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_MarkovRegimeId,
        initial_nodes={0: "source"},
    )


def _simulated_levels(model: Model) -> pd.Series:
    n_agents = 2_000
    result = model.simulate(
        log_level="off",
        params={"discount_factor": 1.0},
        seed=0,
        initial_conditions={
            "level": jnp.zeros(n_agents, dtype=jnp.int32),
            "age": jnp.zeros(n_agents),
            "regime_id": jnp.full(n_agents, _MarkovRegimeId.source, dtype=jnp.int32),
        },
    )
    sim = result.to_dataframe(use_categorical_codes=True)
    return sim[sim["period"] == 1].set_index("agent_id")["level"].sort_index()


def test_markov_law_draws_a_carried_state_of_its_target() -> None:
    """A Markov draw into a state the target carries only in simulation.

    The draw has no solve axis in the target, but simulation still has to draw
    it. The carried target must see exactly the draws of the same model with
    an ordinary grid state, at the same seed.
    """
    carried = _simulated_levels(_build_markov_entry_model(carried=True))
    ordinary = _simulated_levels(_build_markov_entry_model(carried=False))
    pd.testing.assert_series_equal(carried, ordinary)
    assert abs(float((carried == _Level.high).mean()) - 0.75) < 0.05
