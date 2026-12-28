"""The `Phased` container and the phase-broadcast grammar of regime slots.

Phase is a broadcast dimension of the regime spec: a bare slot value applies
to both the solve and simulate phases; `Phased(solve=..., simulate=...)`
specifies each phase explicitly. `normalize_regime_phases` expands every slot
into per-phase specs and rejects combinations without defined semantics.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Never, Unpack, cast

import jax.numpy as jnp
import numpy as np
import pytest
from dags import rename_arguments

import lcm.model as model_module
import lcm_examples.collective_household as household
from _lcm.grids import Grid
from _lcm.regime_building.finalize import finalize_regimes
from _lcm.regime_building.phases import normalize_regime_phases
from _lcm.regime_law import RegimeLaw, RegimeLawDeclaration, bind_regime_law
from _lcm.user_regime_validation import validate_regime_law
from lcm import (
    AgeGrid,
    ConsumptionSavingsRegime,
    DeterministicTransition,
    DiscreteGrid,
    ExecutionConfig,
    IrregSpacedGrid,
    LinearAggregator,
    LinearExpectation,
    LinSpacedGrid,
    LiquidMargin,
    Model,
    NormalIIDProcess,
    Phased,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm.exceptions import (
    InvalidSimulationInputError,
    RegimeInitializationError,
)
from lcm.persistence import load_solution
from lcm.regime import Regime as UserRegime
from lcm.regime import RegimeReplacement, StateEntry, StateTransitionEntry
from lcm.solvers import EGM, FactoredGridSearch, GridSearch, Solver
from lcm.transition import TransitionLaw
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    FloatND,
    RegimeName,
    ScalarFloat,
    ScalarInt,
    UserFunction,
    UserParams,
)


def _keep_aime(aime: ContinuousState) -> ContinuousState:
    return aime


def _zero_utility() -> float:
    return 0.0


def _solve_variant(wealth: float) -> FloatND:
    return jnp.asarray(wealth)


def _simulate_variant(wealth: float) -> FloatND:
    return jnp.asarray(wealth * 2.0)


def test_phased_stores_both_variants() -> None:
    """`Phased` exposes its variants under `.solve` and `.simulate`."""
    phased = Phased(solve=_solve_variant, simulate=_simulate_variant)
    assert phased.solve is _solve_variant
    assert phased.simulate is _simulate_variant


def test_phased_requires_keyword_arguments() -> None:
    """Both variants must be passed by keyword."""
    with pytest.raises(TypeError):
        Phased(_solve_variant, _simulate_variant)  # ty: ignore[missing-argument, too-many-positional-arguments]


def test_phased_rejects_nested_phased() -> None:
    """A `Phased` variant cannot itself be a `Phased`."""
    inner = Phased(solve=_solve_variant, simulate=_simulate_variant)
    with pytest.raises(RegimeInitializationError, match=r"[Nn]ested"):
        Phased(solve=inner, simulate=_simulate_variant)


def test_phased_accepts_grid_and_callable() -> None:
    """The container is value-agnostic: a grid/callable mix is stored as-is.

    Admissibility of the combination is the per-slot grammar's job, not the
    container's.
    """
    grid = LinSpacedGrid(start=0.0, stop=20.0, n_points=4)
    phased = Phased(solve=_solve_variant, simulate=grid)
    assert phased.solve is _solve_variant
    assert phased.simulate is grid


def _utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _next_regime(age: float) -> ScalarInt:  # noqa: ARG001
    return jnp.asarray(0, dtype=jnp.int32)


def _next_regime_probs(age: float) -> FloatND:  # noqa: ARG001
    return jnp.asarray([1.0, 0.0])


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _impute_pension_wealth(aime: ContinuousState) -> ContinuousState:
    return aime * 0.1


def _evolve_pension_wealth(pension_wealth: ContinuousState) -> ContinuousState:
    return pension_wealth * 1.03


def _evolve_pension_wealth_probs(pension_wealth: float) -> FloatND:
    return jnp.asarray(pension_wealth)


def _pension_grid() -> LinSpacedGrid:
    return LinSpacedGrid(start=0.0, stop=20.0, n_points=4)


def _build_regime(
    *, law: RegimeLawDeclaration = _next_regime, **overrides: Unpack[RegimeReplacement]
) -> tuple[UserRegime, RegimeLaw]:
    """A small valid regime validated under `law`; tests override individual slots.

    Returns the regime together with `law` bound as `Model(edges=...)` binds it.
    """
    spec: RegimeReplacement = {
        "states": {
            "wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10),
        },
        "state_transitions": {"wealth": _next_wealth},
        "actions": {"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        "functions": {"utility": _utility},
    }
    spec.update(overrides)
    regime = UserRegime(**spec)
    bound = bind_regime_law(transition=law)
    validate_regime_law(regime=regime, law=bound)
    return regime, bound


def _carried_states() -> dict[str, StateEntry]:
    return {
        "wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10),
        "aime": LinSpacedGrid(start=1.0, stop=50.0, n_points=5),
        "pension_wealth": Phased(
            solve=_impute_pension_wealth, simulate=_pension_grid()
        ),
    }


def _carried_state_transitions() -> dict[str, StateTransitionEntry]:
    return {
        "wealth": _next_wealth,
        "aime": _keep_aime,
        "pension_wealth": _evolve_pension_wealth,
    }


def test_bare_slot_values_broadcast_to_both_phases() -> None:
    """A regime without `Phased` values normalizes to two identical phase specs."""
    regime, law = _build_regime()
    spec = normalize_regime_phases(user_regime=regime, law=law)
    assert spec.solution.functions["utility"] is _utility
    assert spec.simulation.functions["utility"] is _utility
    assert dict(spec.solution.grid_states) == dict(spec.simulation.grid_states)
    assert spec.solution.state_transitions["wealth"] is _next_wealth
    assert spec.simulation.state_transitions["wealth"] is _next_wealth
    assert spec.solution.regime_transition is _next_regime
    assert spec.simulation.regime_transition is _next_regime
    assert spec.carried_only_state_names == frozenset()


def test_phased_function_splits_into_phase_variants() -> None:
    """`Phased` in `functions` assigns each variant to its phase."""
    regime, law = _build_regime(
        functions={
            "utility": _utility,
            "bonus": Phased(solve=_solve_variant, simulate=_simulate_variant),
        }
    )
    spec = normalize_regime_phases(user_regime=regime, law=law)
    assert spec.solution.functions["bonus"] is _solve_variant
    assert spec.simulation.functions["bonus"] is _simulate_variant


def test_carried_state_derivation() -> None:
    """`Phased(solve=callable, simulate=Grid)` declares a carried state.

    The solve phase computes the name as a derived function (no grid axis);
    the simulate phase carries it as a genuine state whose law of motion is
    the regular `state_transitions` entry, consumed only in simulation.
    """
    regime, law = _build_regime(
        states=_carried_states(),
        state_transitions=_carried_state_transitions(),
    )
    spec = normalize_regime_phases(user_regime=regime, law=law)
    assert spec.carried_only_state_names == frozenset({"pension_wealth"})
    assert spec.solution.functions["pension_wealth"] is _impute_pension_wealth
    assert "pension_wealth" not in spec.solution.grid_states
    assert "pension_wealth" not in spec.solution.state_transitions
    assert "pension_wealth" not in spec.simulation.functions
    assert isinstance(spec.simulation.grid_states["pension_wealth"], LinSpacedGrid)
    assert spec.simulation.state_transitions["pension_wealth"] is _evolve_pension_wealth


def test_phased_state_transition_splits_into_phase_variants() -> None:
    """`Phased` in `state_transitions` assigns each law to its phase."""

    def _belief_law(wealth: float) -> float:
        return wealth

    def _true_law(wealth: float) -> float:
        return wealth * 1.01

    regime, law = _build_regime(
        state_transitions={"wealth": Phased(solve=_belief_law, simulate=_true_law)}
    )
    spec = normalize_regime_phases(user_regime=regime, law=law)
    assert spec.solution.state_transitions["wealth"] is _belief_law
    assert spec.simulation.state_transitions["wealth"] is _true_law


def test_phased_regime_transition_splits_into_phase_variants() -> None:
    """`Phased` in `transition` assigns each variant to its phase."""

    def _planned(age: float) -> ScalarInt:  # noqa: ARG001
        return jnp.asarray(0, dtype=jnp.int32)

    regime, law = _build_regime(law=Phased(solve=_planned, simulate=_next_regime))
    spec = normalize_regime_phases(user_regime=regime, law=law)
    assert spec.solution.regime_transition is _planned
    assert spec.simulation.regime_transition is _next_regime
    assert spec.solution.stochastic_regime_transition is False
    assert spec.simulation.stochastic_regime_transition is False
    assert law.terminal is False


def test_phased_markov_regime_transition_sets_stochastic_flags() -> None:
    """Markov variants on both sides mark both phases stochastic."""
    regime, law = _build_regime(
        law=Phased(
            solve=StochasticTransition(func=_next_regime_probs),
            simulate=StochasticTransition(func=_next_regime_probs),
        )
    )
    spec = normalize_regime_phases(user_regime=regime, law=law)
    assert spec.solution.stochastic_regime_transition is True
    assert spec.simulation.stochastic_regime_transition is True


@pytest.mark.parametrize(
    ("solve_side", "simulate_side", "match"),
    [
        (
            LinSpacedGrid(start=0.0, stop=20.0, n_points=4),
            LinSpacedGrid(start=0.0, stop=20.0, n_points=4),
            "bare Grid",
        ),
        (
            LinSpacedGrid(start=0.0, stop=20.0, n_points=4),
            _impute_pension_wealth,
            "not yet supported",
        ),
        (_impute_pension_wealth, _impute_pension_wealth, "functions"),
    ],
)
def test_invalid_phased_state_combinations_are_rejected(
    *,
    solve_side: LinSpacedGrid | UserFunction,
    simulate_side: LinSpacedGrid | UserFunction,
    match: str,
) -> None:
    """Of the states matrix, only `Phased(solve=callable, simulate=Grid)` is valid."""
    with pytest.raises(RegimeInitializationError, match=match):
        _build_regime(
            states={
                "wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10),
                "pension_wealth": Phased(solve=solve_side, simulate=simulate_side),
            },
            state_transitions={
                "wealth": _next_wealth,
                "pension_wealth": _evolve_pension_wealth,
            },
        )


def test_process_grid_inside_phased_is_rejected() -> None:
    """Stochastic-process grids have intrinsic transitions and cannot be
    phase-variant."""
    process = NormalIIDProcess(n_points=5, gauss_hermite=True)
    with pytest.raises(RegimeInitializationError, match="process"):
        _build_regime(
            states={
                "wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10),
                "shock": Phased(solve=_impute_pension_wealth, simulate=process),
            },
            state_transitions={
                "wealth": _next_wealth,
                "shock": _evolve_pension_wealth,
            },
        )


def test_carried_state_without_law_of_motion_is_rejected() -> None:
    """A carried state is a genuine simulate-phase state and needs a
    `state_transitions` entry like any other state. Coverage is validated
    when the model finalizes its regimes."""
    regime, law = _build_regime(
        states=_carried_states(),
        state_transitions={"wealth": _next_wealth, "aime": _keep_aime},
    )
    with pytest.raises(RegimeInitializationError, match="state_transitions"):
        finalize_regimes(
            user_regimes=frozendict({"regime": regime}),
            laws=frozendict({"regime": law}),
            derived_categoricals=frozendict(),
            koopmans_aggregator=LinearAggregator(),
            certainty_equivalent=LinearExpectation(),
        )


def test_carried_state_with_markov_law_is_rejected() -> None:
    """A carried state's law of motion must be deterministic."""
    with pytest.raises(RegimeInitializationError, match="not yet supported"):
        _build_regime(
            states=_carried_states(),
            state_transitions={
                **_carried_state_transitions(),
                "pension_wealth": StochasticTransition(
                    func=_evolve_pension_wealth_probs
                ),
            },
        )


def test_carried_state_name_colliding_with_function_is_rejected() -> None:
    """A carried state registers its imputation under the state's name, so a
    regime function of the same name has no unambiguous meaning."""
    with pytest.raises(RegimeInitializationError, match="collid"):
        _build_regime(
            states=_carried_states(),
            state_transitions=_carried_state_transitions(),
            functions={
                "utility": _utility,
                "pension_wealth": _impute_pension_wealth,
            },
        )


def test_terminal_regime_with_carried_state_is_rejected() -> None:
    """Terminal regimes have no next period to carry a state into."""
    with pytest.raises(RegimeInitializationError, match=r"[Tt]erminal"):
        validate_regime_law(
            regime=UserRegime(
                states={
                    "pension_wealth": Phased(
                        solve=_impute_pension_wealth, simulate=_pension_grid()
                    ),
                },
                functions={"utility": lambda pension_wealth: pension_wealth},
            ),
            law=bind_regime_law(transition=None),
        )


def test_phased_in_constraints_is_rejected() -> None:
    """Constraints cannot be phase-variant: a phase-specific feasible set would
    let the simulated argmax range over actions the value function was never
    computed for."""
    with pytest.raises(RegimeInitializationError, match="feasible"):
        _build_regime(
            constraints={
                "cap": Phased(solve=_solve_variant, simulate=_simulate_variant)
            }
        )


def test_phased_inside_per_target_dict_is_rejected() -> None:
    """`Phased` is outermost-only: it wraps a whole slot value, never a
    per-target entry."""
    with pytest.raises(RegimeInitializationError, match="outermost"):
        _build_regime(
            state_transitions={
                "wealth": {"working": Phased(solve=_next_wealth, simulate=_next_wealth)}
            }
        )


def test_phased_regime_transition_with_none_side_is_rejected() -> None:
    """Terminality is phase-invariant: a regime is terminal in both phases or
    neither, so `None` cannot be a `Phased` variant."""
    with pytest.raises(RegimeInitializationError, match=r"[Tt]erminal"):
        _build_regime(law=Phased(solve=None, simulate=_next_regime))


def test_phased_regime_transition_with_mixed_stochasticity_is_rejected() -> None:
    """Both regime-transition variants must agree on stochasticity."""
    with pytest.raises(RegimeInitializationError, match="stochastic"):
        _build_regime(
            law=Phased(
                solve=StochasticTransition(func=_next_regime_probs),
                simulate=_next_regime,
            )
        )


@categorical(ordered=False)
class _RegimeId:
    working: ScalarInt
    dead: ScalarInt


def _next_regime_working(age: float) -> ScalarInt:
    return jnp.where(age < 62, _RegimeId.working, _RegimeId.dead)


def _belief_next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> FloatND:
    return wealth - consumption


def _true_next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> FloatND:
    return (wealth - consumption) * 1.1


def _consumption_leq_wealth(
    *, consumption: ContinuousAction, wealth: ContinuousState
) -> BoolND:
    return consumption <= wealth


def _exit_at_62(*, law: TransitionLaw) -> dict[str, Transition]:
    """Stay or die at 60 as `law` chooses; die at 62."""
    return {"working": Transition(targets={"working": 60, "dead": (60, 62)}, law=law)}


def _build_phased_law_model(*, phased_law: bool) -> Model:
    dead = UserRegime(functions={"utility": _zero_utility})
    working = UserRegime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10)},
        state_transitions={
            "wealth": Phased(solve=_belief_next_wealth, simulate=_true_next_wealth)
            if phased_law
            else _belief_next_wealth
        },
        actions={"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        constraints={"feasible_consumption": _consumption_leq_wealth},
        functions={"utility": _utility},
    )
    return Model(
        regimes={"working": working, "dead": dead},
        ages=AgeGrid(start=60, inclusive_stop=64, step="2Y"),
        edges=_exit_at_62(law=DeterministicTransition(func=_next_regime_working)),
        regime_id_class=_RegimeId,
        initial_nodes={60: "working"},
    )


def _solve_params(model: Model) -> dict[str, dict[str, dict[str, float]]]:
    params = cast("dict[str, dict[str, dict[str, float]]]", model.get_params_template())
    params["working"]["koopmans_aggregator"]["discount_factor"] = 0.95
    return params


def test_phased_law_simulation_evolves_state_under_simulate_law() -> None:
    """With `Phased` laws, the panel evolves the state under the simulate law.

    The agent decides under the solved policy (computed with the solve law),
    but the realized next state follows the simulate law.
    """
    model = _build_phased_law_model(phased_law=True)
    params = _solve_params(model)
    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.asarray([50.0]),
            "age": jnp.asarray([60.0]),
            "regime_id": jnp.asarray([_RegimeId.working]),
        },
    )
    sim = (
        result.to_dataframe()
        .query('regime_name == "working"')
        .set_index(["agent_id", "period"])
        .sort_index()
    )
    wealth_0 = float(cast("float", sim.loc[(0, 0), "wealth"]))
    consumption_0 = float(cast("float", sim.loc[(0, 0), "consumption"]))
    np.testing.assert_allclose(
        float(cast("float", sim.loc[(0, 1), "wealth"])),
        (wealth_0 - consumption_0) * 1.1,
        rtol=1e-6,
    )


def test_phased_law_solution_matches_bare_solve_law() -> None:
    """The value function only sees the solve law: a `Phased` law's simulate
    variant leaves V identical to the bare solve-law model."""
    phased_solution = (
        _build_phased_law_model(phased_law=True)
        .solve(
            params=_solve_params(_build_phased_law_model(phased_law=True)),
            log_level="debug",
        )
        .values
    )
    bare_solution = (
        _build_phased_law_model(phased_law=False)
        .solve(
            params=_solve_params(_build_phased_law_model(phased_law=False)),
            log_level="debug",
        )
        .values
    )
    for period, regime_to_V in bare_solution.items():
        for regime_name, expected_V in regime_to_V.items():
            assert bool(jnp.allclose(phased_solution[period][regime_name], expected_V))


def _belief_drift_law(
    *, wealth: ContinuousState, belief_drift: float
) -> ContinuousState:
    return wealth * belief_drift


def _true_drift_law(*, wealth: ContinuousState, true_drift: float) -> ContinuousState:
    return wealth * true_drift


def test_phased_law_params_template_unions_both_variants() -> None:
    """The params template lists both laws' parameters under `next_<state>`."""
    dead = UserRegime(functions={"utility": _zero_utility})
    working = UserRegime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10)},
        state_transitions={
            "wealth": Phased(solve=_belief_drift_law, simulate=_true_drift_law)
        },
        actions={"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        functions={"utility": _utility},
    )
    model = Model(
        regimes={"working": working, "dead": dead},
        ages=AgeGrid(start=60, inclusive_stop=64, step="2Y"),
        edges=_exit_at_62(law=DeterministicTransition(func=_next_regime_working)),
        regime_id_class=_RegimeId,
        initial_nodes={60: "working"},
    )
    template = model.get_params_template()
    assert "belief_drift" in template["working"]["next_wealth"]
    assert "true_drift" in template["working"]["next_wealth"]


def _income_law(
    *, income: ContinuousState, rho: float, sigma: float
) -> ContinuousState:
    return rho * income + sigma


def _wrong_beliefs_utility(
    *, consumption: ContinuousAction, income: ContinuousState
) -> FloatND:
    return jnp.log(consumption + 0.1 * income)


def _build_wrong_beliefs_model() -> Model:
    """One shared law, `rho` renamed apart per phase, `sigma` shared."""
    dead = UserRegime(functions={"utility": _zero_utility})
    working = UserRegime(
        states={"income": LinSpacedGrid(start=0.0, stop=10.0, n_points=11)},
        state_transitions={
            "income": Phased(
                solve=rename_arguments(_income_law, mapper={"rho": "rho_belief"}),
                simulate=rename_arguments(_income_law, mapper={"rho": "rho_true"}),
            ),
        },
        actions={"consumption": LinSpacedGrid(start=0.1, stop=1.0, n_points=3)},
        functions={"utility": _wrong_beliefs_utility},
    )
    return Model(
        regimes={"working": working, "dead": dead},
        ages=AgeGrid(start=60, inclusive_stop=64, step="2Y"),
        edges=_exit_at_62(law=DeterministicTransition(func=_next_regime_working)),
        regime_id_class=_RegimeId,
        initial_nodes={60: "working"},
    )


def _simulate_income_panel(
    *, model: Model, rho_belief: float, rho_true: float
) -> np.ndarray:
    result = model.simulate(
        params={
            "discount_factor": 0.95,
            "working": {
                "next_income": {
                    "rho_belief": rho_belief,
                    "rho_true": rho_true,
                    "sigma": 0.5,
                },
            },
        },
        initial_conditions={
            "age": jnp.array([60.0, 60.0]),
            "income": jnp.array([2.0, 4.0]),
            "regime_id": jnp.array([_RegimeId.working] * 2),
        },
        log_level="debug",
    )
    df = result.to_dataframe().query("regime_name == 'working'")
    return df.sort_values(["agent_id", "period"])["income"].to_numpy()


def _wrong_beliefs_params(*, rho_belief: float, rho_true: float) -> UserParams:
    """Return separately named belief and truth parameters with a shared intercept."""
    return {
        "discount_factor": 0.95,
        "working": {
            "next_income": {
                "rho_belief": rho_belief,
                "rho_true": rho_true,
                "sigma": 0.5,
            },
        },
    }


def test_renamed_phased_law_params_union_with_shared_name() -> None:
    """Per-side `rename_arguments` splits a param across phases while a name
    kept on both sides stays one shared parameter: the template holds
    `{rho_belief, rho_true, sigma}` under the law's single key."""
    model = _build_wrong_beliefs_model()
    template = model.get_params_template()
    assert set(template["working"]["next_income"]) == {
        "rho_belief",
        "rho_true",
        "sigma",
    }


def test_renamed_phased_law_realized_path_follows_rho_true() -> None:
    """The simulated income path follows the simulate-side persistence:
    `next_income = rho_true * income + sigma`."""
    model = _build_wrong_beliefs_model()
    income = _simulate_income_panel(model=model, rho_belief=0.95, rho_true=0.8)
    np.testing.assert_allclose(
        income,
        [2.0, 0.8 * 2.0 + 0.5, 4.0, 0.8 * 4.0 + 0.5],
        atol=1e-6,
    )


def test_renamed_phased_law_realized_path_ignores_rho_belief() -> None:
    """`rho_belief` enters only the solve side: changing it leaves the
    realized income path untouched."""
    model = _build_wrong_beliefs_model()
    income_high = _simulate_income_panel(model=model, rho_belief=0.95, rho_true=0.8)
    income_low = _simulate_income_panel(model=model, rho_belief=0.2, rho_true=0.8)
    np.testing.assert_allclose(income_high, income_low, atol=0)


def test_persisted_solution_binds_beliefs_but_accepts_new_transition_truth(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replay a solved result under new truth while retaining its solved beliefs."""
    solve_params = _wrong_beliefs_params(rho_belief=0.95, rho_true=0.8)
    source_model = _build_wrong_beliefs_model()
    solution = source_model.solve(params=solve_params, log_level="off")
    restored = load_solution(path=solution.save(path=tmp_path / "wrong-beliefs.lcm"))
    rebuilt_model = _build_wrong_beliefs_model()
    initial_conditions = {
        "age": jnp.asarray([60.0]),
        "income": jnp.asarray([2.0]),
        "regime_id": jnp.asarray([_RegimeId.working]),
    }
    true_changed_params = _wrong_beliefs_params(
        rho_belief=0.95,
        rho_true=0.25,
    )

    realized = rebuilt_model.simulate(
        params=true_changed_params,
        initial_conditions=initial_conditions,
        solution=restored,
        log_level="off",
    )
    income = (
        realized.to_dataframe()
        .query("regime_name == 'working'")
        .sort_values(["agent_id", "period"])["income"]
        .to_numpy()
    )
    np.testing.assert_array_equal(income, np.asarray([2.0, 1.0]))

    def _forward_loop_must_not_run(**_kwargs: Never) -> None:
        raise AssertionError("forward simulation ran before belief preflight")

    monkeypatch.setattr(
        model_module, "simulate_with_progress", _forward_loop_must_not_run
    )
    belief_changed_params = _wrong_beliefs_params(
        rho_belief=0.75,
        rho_true=0.25,
    )
    with pytest.raises(InvalidSimulationInputError, match="params_fingerprint"):
        rebuilt_model.simulate(
            params=belief_changed_params,
            initial_conditions=initial_conditions,
            solution=restored,
            log_level="off",
        )


def _markov_law(wealth: float) -> FloatND:  # noqa: ARG001
    return jnp.asarray([0.5, 0.5])


def test_markov_variant_in_phased_law_is_accepted() -> None:
    """A `Phased` law may be stochastic: solve = perceived law, simulate = true law.

    The solve variant supplies the probabilities Q integrates the continuation over; the
    simulate variant is the law the next state is actually drawn from. See
    `tests/regime_building/test_perceived_stochastic_transitions.py` for the behavioural
    split.
    """
    _build_regime(
        state_transitions={
            "wealth": Phased(
                solve=StochasticTransition(func=_markov_law),
                simulate=StochasticTransition(func=_markov_law),
            )
        }
    )


def test_mixed_stochastic_and_deterministic_phased_law_is_accepted() -> None:
    """The two phases need NOT agree on whether the law is stochastic.

    A deterministic law is a degenerate kernel, so the state has the same domain either
    way, and the two phase cores classify their stochastic names independently. A
    perceived kernel with a point-valued truth is a coherent model, not a kind error.
    `tests/regime_building/test_mixed_stochasticity_phases.py` pins the behaviour in
    both directions.
    """
    _build_regime(
        state_transitions={
            "wealth": Phased(
                solve=StochasticTransition(func=_markov_law), simulate=_next_wealth
            )
        }
    )
    _build_regime(
        state_transitions={
            "wealth": Phased(
                solve=_next_wealth, simulate=StochasticTransition(func=_markov_law)
            )
        }
    )


def test_mixed_per_target_dict_phased_law_is_accepted() -> None:
    """Same for the per-target-dict form, where the cells carry the stochastic-ness."""
    _build_regime(
        state_transitions={
            "wealth": Phased(
                solve={"working": StochasticTransition(func=_markov_law)},
                simulate={"working": _next_wealth},
            )
        }
    )


def test_per_target_dict_with_bare_other_phase_is_accepted() -> None:
    """A per-target dict one side and a bare law the other is ACCEPTED (map-vs-bare).

    The bare law broadcasts over the per-target side's targets — the same meaning a
    bare state law has outside `Phased`. Each phase's declaration shape governs its
    own side, so the coarse side merges and the per-target side conflicts
    independently. Two per-target dicts may also declare different destinations.
    """
    _build_regime(
        state_transitions={
            "wealth": Phased(
                solve={"working": StochasticTransition(func=_markov_law)},
                simulate=_next_wealth,
            )
        }
    )


def test_bare_solve_per_target_simulate_is_accepted() -> None:
    """The mirror spelling — bare solve, per-target simulate dict — is accepted too."""
    _build_regime(
        state_transitions={
            "wealth": Phased(
                solve=_next_wealth,
                simulate={"working": _next_wealth},
            )
        }
    )


def test_per_target_dicts_with_different_targets_are_phase_local() -> None:
    """Keep each phase's state handoffs under its declared target names."""
    regime, law = _build_regime(
        state_transitions={
            "wealth": Phased(
                solve={"working": _next_wealth},
                simulate={"retired": _next_wealth},
            )
        }
    )
    spec = normalize_regime_phases(user_regime=regime, law=law)
    assert spec.solution.state_transitions["wealth"] == {"working": _next_wealth}
    assert spec.simulation.state_transitions["wealth"] == {"retired": _next_wealth}


def _plan_next_regime(age: float) -> ScalarInt:
    """Solve-phase plan: stay working until 62."""
    return jnp.where(age < 62, _RegimeId.working, _RegimeId.dead)


def _realized_next_regime(age: float) -> ScalarInt:  # noqa: ARG001
    """Simulate-phase realization: death after the first period."""
    return jnp.asarray(_RegimeId.dead, dtype=jnp.int32)


def _build_phased_transition_model(*, phased_transition: bool) -> Model:
    dead = UserRegime(functions={"utility": _zero_utility})
    law = (
        Phased(solve=_plan_next_regime, simulate=_realized_next_regime)
        if phased_transition
        else _plan_next_regime
    )
    working = UserRegime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10)},
        state_transitions={"wealth": _next_wealth},
        actions={"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        constraints={"feasible_consumption": _consumption_leq_wealth},
        functions={"utility": _utility},
    )
    return Model(
        regimes={"working": working, "dead": dead},
        ages=AgeGrid(start=60, inclusive_stop=64, step="2Y"),
        edges=_exit_at_62(law=law),
        regime_id_class=_RegimeId,
        initial_nodes={60: "working"},
    )


def test_phased_regime_transition_realized_draw_follows_simulate_variant() -> None:
    """The realized regime draw follows the simulate variant of a `Phased`
    regime transition, while the policy was solved under the solve variant."""
    model = _build_phased_transition_model(phased_transition=True)
    params = _solve_params(model)
    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.asarray([50.0]),
            "age": jnp.asarray([60.0]),
            "regime_id": jnp.asarray([_RegimeId.working]),
        },
    )
    sim = result.to_dataframe().set_index(["agent_id", "period"]).sort_index()
    assert sim.loc[(0, 0), "regime_name"] == "working"
    assert sim.loc[(0, 1), "regime_name"] == "dead"


def test_phased_regime_transition_solution_matches_bare_solve_variant() -> None:
    """V only sees the solve variant of a `Phased` regime transition."""
    phased_solution = (
        _build_phased_transition_model(phased_transition=True)
        .solve(
            params=_solve_params(
                _build_phased_transition_model(phased_transition=True)
            ),
            log_level="debug",
        )
        .values
    )
    bare_solution = (
        _build_phased_transition_model(phased_transition=False)
        .solve(
            params=_solve_params(
                _build_phased_transition_model(phased_transition=False)
            ),
            log_level="debug",
        )
        .values
    )
    for period, regime_to_V in bare_solution.items():
        for regime_name, expected_V in regime_to_V.items():
            assert bool(jnp.allclose(phased_solution[period][regime_name], expected_V))


def _retire_when_pension_rich(
    *, pension_wealth: ContinuousState, age: float
) -> ScalarInt:
    return jnp.where(
        (pension_wealth > 10.0) | (age >= 62), _RegimeId.dead, _RegimeId.working
    )


def test_regime_draw_reads_carried_value() -> None:
    """The realized regime draw reads carried values, not solve imputations.

    Two agents with equal AIME (equal imputation) but different carried
    pension wealth get different realized regime draws when the transition
    reads the carried state; the decision itself still follows the policy
    solved on the imputation.
    """
    dead = UserRegime(functions={"utility": _zero_utility})
    working = UserRegime(
        states={
            "wealth": LinSpacedGrid(start=1.0, stop=100.0, n_points=10),
            "aime": LinSpacedGrid(start=1.0, stop=50.0, n_points=5),
            "pension_wealth": Phased(
                solve=_impute_pension_wealth, simulate=_pension_grid()
            ),
        },
        state_transitions={
            "wealth": _next_wealth,
            "aime": _keep_aime,
            "pension_wealth": _evolve_pension_wealth,
        },
        actions={"consumption": LinSpacedGrid(start=1.0, stop=10.0, n_points=5)},
        constraints={"feasible_consumption": _consumption_leq_wealth},
        functions={"utility": _utility},
    )
    model = Model(
        regimes={"working": working, "dead": dead},
        ages=AgeGrid(start=60, inclusive_stop=64, step="2Y"),
        edges=_exit_at_62(law=DeterministicTransition(func=_retire_when_pension_rich)),
        regime_id_class=_RegimeId,
        initial_nodes={60: "working"},
    )
    declarations = model.initial_state_grids(regime_name="working")
    assert declarations["pension_wealth"] is working.states["pension_wealth"]
    assert isinstance(declarations["pension_wealth"], Phased)
    params = _solve_params(model)
    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "wealth": jnp.full(2, 50.0),
            "aime": jnp.full(2, 20.0),  # imputation = 2.0 for both agents
            "pension_wealth": jnp.asarray([5.0, 15.0]),
            "age": jnp.full(2, 60.0),
            "regime_id": jnp.asarray([_RegimeId.working] * 2),
        },
    )
    sim = result.to_dataframe().set_index(["agent_id", "period"]).sort_index()
    assert sim.loc[(0, 1), "regime_name"] == "working"
    assert sim.loc[(1, 1), "regime_name"] == "dead"


def test_model_builds_when_a_transition_reads_a_phased_function() -> None:
    """A model whose state transition reads a `Phased` function builds.

    Both slots accept `Phased`, so a law reaching a phased function through the
    functions it reads is ordinary. The template carries both variants' params.
    """

    @categorical(ordered=False)
    class RegimeId:
        working: ScalarInt
        dead: ScalarInt

    def solve_adjustment(
        *, wealth: ContinuousState, solve_rate: ScalarFloat
    ) -> ScalarFloat:
        return wealth * solve_rate

    def simulate_adjustment(
        *, wealth: ContinuousState, simulate_rate: ScalarFloat
    ) -> ScalarFloat:
        return wealth * simulate_rate

    def next_wealth(adjustment: ScalarFloat) -> ScalarFloat:
        return adjustment

    def utility(wealth: ContinuousState) -> ScalarFloat:
        return wealth

    wealth_grid = LinSpacedGrid(start=1.0, stop=2.0, n_points=2)
    model = Model(
        edges={"working": {"dead": (20, 21)}},
        regimes={
            "working": UserRegime(
                states={"wealth": wealth_grid},
                state_transitions={"wealth": {"dead": next_wealth}},
                functions={
                    "utility": utility,
                    "adjustment": Phased(
                        solve=solve_adjustment, simulate=simulate_adjustment
                    ),
                },
            ),
            "dead": UserRegime(
                states={"wealth": wealth_grid},
                functions={"utility": utility},
            ),
        },
        ages=AgeGrid(start=20, inclusive_stop=22, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={20: "working"},
    )

    assert model.get_params_template()["working"]["adjustment"] == {
        "solve_rate": "ScalarFloat",
        "simulate_rate": "ScalarFloat",
    }


# --- One action grid per phase ------------------------------------------------


@categorical(ordered=False)
class _SaverRegimeId:
    now: ScalarInt
    later: ScalarInt


_SAVER_WEALTH = LinSpacedGrid(start=1.0, stop=9.0, n_points=9)
_COARSE = LinSpacedGrid(start=0.5, stop=9.0, n_points=18)
# Neither grid contains the other's points between the ends.
_FINE = LinSpacedGrid(start=0.5, stop=9.0, n_points=1000)


def _affordable(*, wealth: ContinuousState, consumption: ContinuousAction) -> BoolND:
    return consumption <= wealth


def _later_utility(wealth: ContinuousState) -> FloatND:
    return 0.4 * wealth


def _saver_model(
    *,
    consumption: Grid | Phased,
    solver: Solver,
    budget: int | None = None,
    model_level: bool = False,
) -> Model:
    """Build a saver whose action the regime or, for all regimes, the model declares."""
    return Model(
        regimes={
            "now": UserRegime(
                states={"wealth": _SAVER_WEALTH},
                state_transitions={"wealth": _next_wealth},
                actions={} if model_level else {"consumption": consumption},
                constraints={"affordable": _affordable},
                functions={"utility": _utility},
                solver=solver,
            ),
            "later": UserRegime(
                states={"wealth": _SAVER_WEALTH},
                actions={"consumption": None} if model_level else {},
                functions={"utility": _later_utility},
            ),
        },
        actions={"consumption": consumption} if model_level else {},
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_SaverRegimeId,
        initial_nodes={0: "now"},
        edges={"now": {"later": 0}},
        execution_config=ExecutionConfig(device_memory_bytes=budget),
    )


def _best_spending(*, wealth: np.ndarray, menu: np.ndarray) -> np.ndarray:
    """Return the best affordable point of the menu, computed without the engine.

    The last period's value is linear, so reading it between grid points is exact.
    """
    value = np.log(menu) + 0.9 * 0.4 * (wealth[:, None] - menu)
    return menu[np.argmax(np.where(menu <= wealth[:, None], value, -np.inf), axis=1)]


@pytest.mark.parametrize(
    ("budget", "model_level"), [(None, False), (2**30, False), (None, True)]
)
@pytest.mark.parametrize("solver", [GridSearch(), FactoredGridSearch()])
def test_simulation_and_lookup_choose_from_the_simulate_grid(
    *, solver: Solver, budget: int | None, model_level: bool
) -> None:
    """The value function comes from the solve grid, the choices from the other."""
    params = {"discount_factor": 0.9}
    model = _saver_model(
        consumption=Phased(solve=_COARSE, simulate=_FINE),
        solver=solver,
        budget=budget,
        model_level=model_level,
    )
    solution = model.solve(params=params, log_level="off")
    coarse = _saver_model(consumption=_COARSE, solver=solver, budget=budget).solve(
        params=params, log_level="off"
    )
    np.testing.assert_array_equal(solution.values[0]["now"], coarse.values[0]["now"])

    wealth = np.array([1.3, 2.05, 2.6, 4.4, 8.7])
    expected = _best_spending(wealth=wealth, menu=np.asarray(_FINE.to_jax()))
    assert not np.isin(expected, np.asarray(_COARSE.to_jax())).any()
    lookup = model.lookup_policy(
        params=params,
        solution=solution,
        period=0,
        regime_name="now",
        states={"wealth": jnp.asarray(wealth)},
    )
    assert lookup.actions is not None
    np.testing.assert_allclose(lookup.actions["consumption"], expected, rtol=1e-6)
    frame = (
        model.simulate(
            params=params,
            solution=solution,
            initial_conditions={
                "wealth": jnp.asarray(wealth),
                "age": jnp.zeros(wealth.shape),
                "regime_id": jnp.zeros(wealth.shape, dtype=jnp.int32),
            },
            log_level="debug",
            seed=0,
        )
        .to_dataframe()
        .query("period == 0")
    )
    np.testing.assert_allclose(
        frame["consumption"].to_numpy(dtype=float), expected, rtol=1e-6
    )


def test_refinement_searches_around_the_simulate_grid() -> None:
    """With a search between grid points, the simulation reaches the closed form."""
    params = {"discount_factor": 0.9}
    model = _saver_model(
        consumption=Phased(solve=_COARSE, simulate=_FINE),
        solver=GridSearch(action_refinement_steps=20),
    )
    lookup = model.lookup_policy(
        params=params,
        solution=model.solve(params=params, log_level="off"),
        period=0,
        regime_name="now",
        states={"wealth": jnp.array([1.3, 8.7])},
    )
    assert lookup.actions is not None
    np.testing.assert_allclose(
        lookup.actions["consumption"], [1.3, 1 / (0.9 * 0.4)], rtol=5e-3
    )
    value = np.log([1.3, 1 / 0.36]) + 0.36 * (np.array([1.3, 8.7]) - [1.3, 1 / 0.36])
    np.testing.assert_allclose(lookup.value[..., 0], value, rtol=1e-6)


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        (
            Phased(
                solve=_COARSE, simulate=LinSpacedGrid(start=0.5, stop=8, n_points=9)
            ),
            "same range",
        ),
        (
            Phased(solve=_COARSE, simulate=LinSpacedGrid(start=1, stop=9, n_points=9)),
            "same range",
        ),
        (
            Phased(
                solve=DiscreteGrid(category_class=_SaverRegimeId),
                simulate=DiscreteGrid(category_class=_SaverRegimeId),
            ),
            "continuous action",
        ),
        (Phased(solve=_solve_variant, simulate=_FINE), "continuous action"),
        (
            Phased(solve=_COARSE, simulate=IrregSpacedGrid(n_points=9)),
            "must be given with the grid",
        ),
    ],
    ids=["shorter-top", "shorter-bottom", "discrete", "function", "runtime-points"],
)
def test_action_grids_that_do_not_match_are_refused(
    *, entry: Phased, reason: str
) -> None:
    with pytest.raises(RegimeInitializationError, match=reason):
        _saver_model(consumption=entry, solver=GridSearch())


def _consumption_saver(solver: EGM | GridSearch) -> ConsumptionSavingsRegime:
    return ConsumptionSavingsRegime(
        states={"wealth": _SAVER_WEALTH},
        state_transitions={"wealth": _wealth_from_savings},
        actions={"consumption": Phased(solve=_COARSE, simulate=_FINE)},
        functions={
            "utility": _utility,
            "inverse_marginal_utility": _inverse_marginal_utility,
            "savings": _next_wealth,
        },
        liquid=LiquidMargin(
            state="wealth",
            action="consumption",
            resources="wealth",
            post_decision_state="savings",
        ),
        solver=solver,
    )


def test_one_action_grid_per_phase_needs_a_grid_search() -> None:
    """Endogenous grid methods do not choose from the action grid."""
    with pytest.raises(RegimeInitializationError, match="solved by GridSearch"):
        _consumption_saver(EGM(savings_grid=_COARSE))
    assert isinstance(_consumption_saver(GridSearch()).actions["consumption"], Phased)


def _wealth_from_savings(savings: ContinuousState) -> ContinuousState:
    return savings


def _inverse_marginal_utility(marginal_continuation: FloatND) -> FloatND:
    return 1.0 / marginal_continuation


@pytest.mark.parametrize("solver", [GridSearch(), FactoredGridSearch()])
@pytest.mark.parametrize("without_composition", [None, "single_f"])
def test_a_regime_a_composition_action_evaluates_refuses_one_grid_per_phase(
    *,
    solver: Solver,
    without_composition: RegimeName | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A composition action computes the values it compares on one action grid.

    `single_f` decides on marriage itself, or is only the outside option of the couple.
    """

    def adapt(
        *,
        regimes: Mapping[RegimeName, UserRegime],
        solver: Solver,
    ) -> dict[RegimeName, UserRegime]:
        adapted = {
            name: regime.replace(solver=solver) for name, regime in regimes.items()
        }
        share = adapted["single_f"].actions["consumption_share"]
        assert isinstance(share, LinSpacedGrid)
        adapted["single_f"] = adapted["single_f"].replace(
            actions={
                "consumption_share": Phased(
                    solve=share, simulate=share.replace(n_points=50)
                )
            }
        )
        if without_composition is not None:
            adapted[without_composition] = adapted[without_composition].replace(
                composition_action=None
            )
        return adapted

    monkeypatch.setattr(household, "with_solver", adapt)
    with pytest.raises(RegimeInitializationError, match=r"'single_f'.*one grid per"):
        household.get_model(
            n_periods=3, wealth_n_points=4, consumption_n_points=4, solver=solver
        )
