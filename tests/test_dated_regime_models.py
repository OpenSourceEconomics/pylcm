"""Models built from dated regime declarations: coverage, support and values."""

from collections.abc import Callable, Mapping
from fractions import Fraction
from inspect import get_annotations
from typing import Literal, cast

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.model_graph import _bind_law
from _lcm.regime_building.transition_support import (
    _SupportedDeterministicTransition,
    _SupportedStochasticTransition,
)
from _lcm.utils.logging import LogLevel
from lcm import (
    AgeGrid,
    AgeRange,
    ByAge,
    DeterministicTransition,
    DiscreteGrid,
    Gate,
    LinSpacedGrid,
    Model,
    StochasticTransition,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.exceptions import (
    InvalidInitialConditionsError,
    InvalidRegimeTransitionProbabilitiesError,
    ModelInitializationError,
    RegimeInitializationError,
)
from lcm.initial_nodes import UserInitialNodes
from lcm.phased import Phased
from lcm.regime import Regime
from lcm.result import SimulationResult
from lcm.transition import (
    AgeCaseLaw,
    AgeSelector,
    ModelEdges,
    PhaseEdges,
    TransitionLaw,
)
from lcm.typing import (
    BoolND,
    ContinuousState,
    DiscreteState,
    FloatND,
    Period,
    RegimeName,
    ScalarInt,
    UserAge,
    UserFunction,
)
from tests.regime_building.test_gate_output_dtype import _boolean_gate
from tests.regime_building.test_gate_output_dtype import _make_model as _gated_model

AGES = AgeGrid(start=25, inclusive_stop=75, step="10Y")
ROOTS: dict[AgeSelector, RegimeName] = {25: "working"}
DATED_TARGETS = {"working": (25, 35, 45), "dead": (25, 35, 45), "retirement": 55}
CHOICE_TARGETS = {"working": (25, 35, 45), "retirement": 55, "dead": 55}
# Working may die at every age and retires at 55: two outgoing edges at each age.
TWO_EDGE_TARGETS = {
    "working": (25, 35, 45),
    "dead": (25, 35, 45, 55),
    "retirement": 55,
}
RETIREMENT_EDGES = {"dead": 65}


@categorical(ordered=True)
class Health:
    bad: ScalarInt
    good: ScalarInt


@categorical(ordered=False)
class RegimeId:
    working: ScalarInt
    retirement: ScalarInt
    dead: ScalarInt


def _stay(health: DiscreteState) -> FloatND:
    return jnp.where(health == Health.good, 0.9, 0.7)


def _die(health: DiscreteState) -> FloatND:
    return 1 - _stay(health)


def _utility(*, wealth: ContinuousState, health: DiscreteState) -> FloatND:
    return wealth + health


def _keep_wealth(wealth: ContinuousState) -> ContinuousState:
    return wealth


def _regime() -> Regime:
    return Regime(
        states={
            "health": DiscreteGrid(category_class=Health),
            "wealth": LinSpacedGrid(start=0, stop=100, n_points=5),
        },
        state_transitions={
            "health": fixed_transition("health"),
            "wealth": _keep_wealth,
        },
        functions={"utility": _utility},
    )


def _zero_utility() -> FloatND:
    return jnp.asarray(0.0)


DEAD = Regime(functions={"utility": _zero_utility})


def _working_law() -> ByAge:
    """Survive or die before 65, retiring on the grid predecessor of 65."""
    return ByAge.until(
        stop_age_exclusive=65,
        law={
            "working": StochasticTransition(func=_stay),
            "dead": StochasticTransition(func=_die),
        },
        then="retirement",
    )


def _dated_edges(
    *, working_law: TransitionLaw | None = None
) -> dict[RegimeName, Transition | dict[RegimeName, int]]:
    """Working dies or survives until it retires at 55; retirement dies at 65."""
    return {
        "working": Transition(
            targets=DATED_TARGETS,
            law=_working_law() if working_law is None else working_law,
        ),
        "retirement": RETIREMENT_EDGES,
    }


def _choice_edges(*, working_law: TransitionLaw) -> PhaseEdges:
    """Working stays until 55, where `working_law` picks retirement or death."""
    return {
        "working": Transition(targets=CHOICE_TARGETS, law=working_law),
        "retirement": RETIREMENT_EDGES,
    }


def _dated_model(*, edges: ModelEdges | None = None, **overrides: Regime) -> Model:
    regimes = {"working": _regime(), "retirement": _regime(), "dead": DEAD}
    return Model(
        regimes=regimes | overrides,
        ages=AGES,
        regime_id_class=RegimeId,
        initial_nodes=ROOTS,
        edges=_dated_edges() if edges is None else edges,
    )


def _hand_masked_model() -> Model:
    def stay(*, period: Period, health: DiscreteState) -> FloatND:
        return jnp.where(period < 3, _stay(health), 0.0)

    def die(*, period: Period, health: DiscreteState) -> FloatND:
        return jnp.where(period < 3, _die(health), 0.0)

    def retire(period: Period) -> FloatND:
        return jnp.where(period == 3, 1.0, 0.0)

    return Model(
        regimes={"working": _regime(), "retirement": _regime(), "dead": DEAD},
        ages=AGES,
        regime_id_class=RegimeId,
        initial_nodes=ROOTS,
        edges={
            "working": Transition(
                targets=TWO_EDGE_TARGETS,
                law=ByAge.until(
                    stop_age_exclusive=65,
                    law={
                        "working": StochasticTransition(func=stay),
                        "dead": StochasticTransition(func=die),
                    },
                    then={
                        "dead": StochasticTransition(func=die),
                        "retirement": StochasticTransition(func=retire),
                    },
                ),
            ),
            "retirement": RETIREMENT_EDGES,
        },
    )


def _solve_dated_and_hand_masked() -> tuple[
    Mapping[int, Mapping[RegimeName, FloatND]],
    Mapping[int, Mapping[RegimeName, FloatND]],
]:
    params = {"discount_factor": 0.95}
    dated = _dated_model().solve(params=params, log_level="off").values
    masked = _hand_masked_model().solve(params=params, log_level="off").values
    return dated, masked


def test_hand_masked_model_additionally_solves_only_the_dead_problem_at_65() -> None:
    """The masked law names death as a zero-mass target of the exit at 55.

    Only that zero-mass target demands the dead problem at 65, so it is the one
    (period, regime) pair the masked model solves beyond the dated model.
    """
    dated, masked = _solve_dated_and_hand_masked()
    masked_keys = {(p, r) for p, by_regime in masked.items() for r in by_regime}
    dated_keys = {(p, r) for p, by_regime in dated.items() for r in by_regime}
    assert masked_keys - dated_keys == {(4, "dead")}


def test_dated_model_values_equal_the_hand_masked_model() -> None:
    """A schedule solves to exactly the values of its hand-written masked law."""
    dated, masked = _solve_dated_and_hand_masked()
    np.testing.assert_equal(
        {(p, r): np.asarray(v) for p, by in dated.items() for r, v in by.items()},
        {(p, r): np.asarray(masked[p][r]) for p, by in dated.items() for r in by},
    )


def test_dated_model_solves_exactly_the_problems_demanded_from_its_root() -> None:
    """Schedules say where a law is available; the root decides what is solved.

    From working at 25, death is first reached at 35. The exit at 55 leads only
    to retirement, so nobody is dead at 65 and death is next reached at 75.
    """
    reachability = _dated_model().reachability.solution
    assert reachability.active_regimes_by_period == (
        frozenset({"working"}),
        frozenset({"working", "dead"}),
        frozenset({"working", "dead"}),
        frozenset({"working", "dead"}),
        frozenset({"retirement"}),
        frozenset({"dead"}),
    )


@pytest.mark.parametrize("period", [0, 3])
def test_dated_model_edges_are_the_declared_support_at_each_period(
    period: int,
) -> None:
    """The exit age reaches only `then`; earlier ages only the ordinary law."""
    expected = {0: ("working", "dead"), 3: ("retirement",)}[period]
    targets = _dated_model().reachability.solution.targets_by_period[period]
    assert targets["working"] == expected


def test_target_age_mapping_declares_edges_at_source_age() -> None:
    """A destination's selector restricts source ages and next-age value reads."""
    model = _dated_model(
        edges={
            "working": {"working": AgeRange(exclusive_stop=55), "retirement": 55},
            "retirement": RETIREMENT_EDGES,
        },
    )
    targets = model.reachability.solution.targets_by_period
    assert targets[0]["working"] == ("working",)
    assert targets[3]["working"] == ("retirement",)
    assert model.reachability.solution.active_regimes_by_period == (
        frozenset({"working"}),
        frozenset({"working"}),
        frozenset({"working"}),
        frozenset({"working"}),
        frozenset({"retirement"}),
        frozenset({"dead"}),
    )


@pytest.mark.parametrize(
    ("wrapper", "func"),
    [
        (DeterministicTransition, lambda: RegimeId.working),
        (StochasticTransition, lambda: jnp.asarray([1.0, 0.0, 0.0])),
    ],
)
def test_target_age_mapping_rejects_mass_outside_current_support(
    *,
    wrapper: Callable[..., DeterministicTransition | StochasticTransition],
    func: UserFunction,
) -> None:
    """A target allowed at another age cannot receive mass at the current age."""
    model = _dated_model(
        edges={
            "working": Transition(
                targets={
                    "working": AgeRange(exclusive_stop=55),
                    "retirement": 55,
                    "dead": 55,
                },
                law=wrapper(func=func),
            ),
            "retirement": RETIREMENT_EDGES,
        },
    )
    with pytest.raises(InvalidRegimeTransitionProbabilitiesError):
        model.solve(params={"discount_factor": 0.95}, log_level="off")


@pytest.mark.parametrize(
    "transition",
    [
        lambda: RegimeId.dead,
        StochasticTransition(func=lambda: jnp.array([0.0, 0.0, 1.0])),
    ],
    ids=["bare-callable", "targetless-vector"],
)
def test_dated_model_accepts_targetless_kernels_with_explicit_graph(
    *, transition: UserFunction | StochasticTransition
) -> None:
    """Numerical kernels get their structural support solely from Model.edges."""
    model = _dated_model(
        edges={
            "working": Transition(targets=TWO_EDGE_TARGETS, law=transition),
            "retirement": RETIREMENT_EDGES,
        },
    )
    assert model.reachability.solution.targets_by_period[3]["working"] == (
        "retirement",
        "dead",
    )


def test_dated_model_rejects_a_target_not_covered_at_the_next_age() -> None:
    """Declared support must be solved at the next age; nothing is dropped."""
    with pytest.raises(ModelInitializationError, match="retirement"):
        _dated_model(
            edges={
                "working": _dated_edges()["working"],
                "retirement": {"dead": 55},
            },
        )


def test_target_age_mapping_rejects_unknown_target_only_named_at_final_age() -> None:
    """Validate every destination name even when its age has no outgoing edge."""
    with pytest.raises(ModelInitializationError, match="typo"):
        _dated_model(edges={"working": {"dead": 25, "typo": 75}})


@pytest.mark.parametrize("typos", [("typo_a", "typo_b"), ("typo_b", "typo_a")])
def test_graph_names_every_unknown_target_in_one_error(
    typos: tuple[str, str],
) -> None:
    """Two unknown targets give one error naming both, whatever the edge order."""
    destinations = {"dead": 25} | dict.fromkeys(typos, 75)
    with pytest.raises(ModelInitializationError, match="typo_a") as error:
        _dated_model(edges={"working": destinations})

    message = str(error.value)
    assert message.index("'typo_a'") < message.index("'typo_b'")


def test_choose_routes_to_the_returned_regime_code() -> None:
    """A deterministic selector's regime code picks the target."""

    def retire_if_healthy(health: DiscreteState) -> ScalarInt:
        return jnp.where(health == Health.good, RegimeId.retirement, RegimeId.dead)

    model = _dated_model(
        edges=_choice_edges(
            working_law=ByAge(
                cases={
                    AgeRange(exclusive_stop=55): "working",
                    55: DeterministicTransition(func=retire_if_healthy),
                }
            )
        ),
    )
    targets = model.reachability.solution.targets_by_period[3]
    assert targets["working"] == ("retirement", "dead")


def _model_with_entries(initial_nodes: UserInitialNodes) -> Model:
    return Model(
        regimes={"working": _regime(), "retirement": _regime(), "dead": DEAD},
        ages=AGES,
        regime_id_class=RegimeId,
        initial_nodes=initial_nodes,
        edges=_dated_edges(),
    )


def test_reachability_nodes_are_the_exact_demanded_age_regime_pairs() -> None:
    """Every demanded problem appears once, keyed by its exact grid age."""
    expected = frozenset(
        {(age, "working") for age in (25, 35, 45, 55)}
        | {(65, "retirement")}
        | {(age, "dead") for age in (35, 45, 55, 75)}
    )
    assert _dated_model().reachability.nodes == expected


@pytest.mark.parametrize(
    ("initial_nodes", "expected"),
    [
        (
            {
                25: "working",
                AgeRange(start=65, exclusive_stop=75): ("retirement", "dead"),
            },
            frozenset({(25, "working"), (65, "retirement"), (65, "dead")}),
        ),
        (
            {25: "working", (25, 35): "working"},
            frozenset({(25, "working"), (35, "working")}),
        ),
    ],
    ids=["rules", "overlapping-rules-union"],
)
def test_initial_nodes_are_the_permitted_covered_pairs(
    *, initial_nodes: UserInitialNodes, expected: frozenset[tuple[UserAge, RegimeName]]
) -> None:
    """Entry rules select exact covered pairs and union across rules."""
    assert _model_with_entries(initial_nodes).graph.initial_nodes == expected


@pytest.mark.parametrize(
    ("initial_nodes", "match"),
    [
        (
            {25: "retirement"},
            (
                r"requires 'retirement' at age 25, where `edges` declares no edge "
                r"out of 'retirement' at that age"
            ),
        ),
        ({25: "unknown"}, r"names unknown regime\(s\) \['unknown'\]"),
        ({61: "working"}, r"^Age 61 in selector 61 is not an age of the model"),
        (
            {AgeRange(start=80): "dead"},
            (
                r"selector AgeRange\(start=80, exclusive_stop=None\) "
                r"selects no age of the model"
            ),
        ),
    ],
    ids=["uncovered-pair", "unknown-regime", "off-grid-age", "empty-selector"],
)
def test_initial_nodes_rejects_pairs_that_are_not_declared_problems(
    *, initial_nodes: UserInitialNodes, match: str
) -> None:
    """Entry rules name covered pairs; nothing is filtered away."""
    with pytest.raises(ModelInitializationError, match=match):
        _model_with_entries(initial_nodes)


def test_simulation_input_outside_the_entry_permissions_raises() -> None:
    """A covered pair that is not an admissible entry is rejected before evaluation."""
    model = _model_with_entries({25: "working"})
    with pytest.raises(InvalidInitialConditionsError, match="retirement"):
        model.validate_initial_conditions(
            initial_conditions={
                "regime_id": jnp.array([RegimeId.working, RegimeId.retirement]),
                "age": jnp.array([25.0, 65.0]),
                "health": jnp.array([Health.good, Health.good]),
                "wealth": jnp.array([10.0, 10.0]),
            },
            params={"discount_factor": 0.95},
        )


_ALREADY_VISITED_ROOTS: UserInitialNodes = {25: "working", 65: "retirement"}


def test_a_root_already_visited_leaves_solved_values_unchanged() -> None:
    """Admitting a start the base root already reaches changes no solved value."""
    params = {"discount_factor": 0.95}
    wide = (
        _model_with_entries(_ALREADY_VISITED_ROOTS)
        .solve(params=params, log_level="off")
        .values
    )
    base = _dated_model().solve(params=params, log_level="off").values
    assert {p: set(r) for p, r in wide.items()} == {p: set(r) for p, r in base.items()}
    for period, by_regime in base.items():
        for regime, values in by_regime.items():
            np.testing.assert_array_equal(wide[period][regime], values)


def test_a_root_already_visited_leaves_the_model_identity_unchanged() -> None:
    """Models that differ only in an already-visited start share their identity."""
    assert (
        _model_with_entries(_ALREADY_VISITED_ROOTS)._model_structure_fingerprint
        == _dated_model()._model_structure_fingerprint
    )


def _choose_working(health: DiscreteState) -> ScalarInt:
    return jnp.where(health == Health.good, RegimeId.working, RegimeId.dead)


def _leaky_vector(health: DiscreteState) -> FloatND:
    return jnp.array([0.1, 0.0, 0.9]) + 0.0 * health


def _short_mass(health: DiscreteState) -> FloatND:
    return 0.8 * _stay(health)


@pytest.mark.parametrize(
    "transition",
    [
        DeterministicTransition(func=_choose_working),
        StochasticTransition(func=_leaky_vector),
        {
            "retirement": StochasticTransition(func=_short_mass),
            "dead": StochasticTransition(func=_die),
        },
    ],
    ids=["choose-outside-support", "vector-mass-outside-support", "short-mass"],
)
@pytest.mark.parametrize("log_level", ["off", "warning"])
def test_invalid_regime_selection_raises_at_every_log_level(
    *, transition: AgeCaseLaw, log_level: LogLevel
) -> None:
    """Regime-selection validity does not depend on verbosity in a dated model."""
    model = _dated_model(
        edges=_choice_edges(
            working_law=ByAge(
                cases={AgeRange(exclusive_stop=55): "working", 55: transition},
            )
        ),
    )
    with pytest.raises(InvalidRegimeTransitionProbabilitiesError):
        model.solve(params={"discount_factor": 0.95}, log_level=log_level)


def test_shared_state_law_may_name_targets_outside_the_declared_support() -> None:
    """Support comes from the graph; extra per-target state laws go unused."""
    shared_wealth_law = {
        "working": _keep_wealth,
        "retirement": _keep_wealth,
    }
    retirement = Regime(
        states={
            "health": DiscreteGrid(category_class=Health),
            "wealth": LinSpacedGrid(start=0, stop=100, n_points=5),
        },
        state_transitions={
            "health": fixed_transition("health"),
            "wealth": shared_wealth_law,
        },
        functions={"utility": _utility},
    )
    model = _dated_model(retirement=retirement)
    assert model.reachability.solution.targets_by_period[4] == {"retirement": ("dead",)}


def _is_healthy(health: DiscreteState) -> BoolND:
    return health == Health.good


def _stay_if_healthy(is_healthy: BoolND) -> FloatND:
    return jnp.where(is_healthy, 0.9, 0.7)


def _die_if_frail(is_healthy: BoolND) -> FloatND:
    return 1 - _stay_if_healthy(is_healthy)


def test_scheduled_cells_keep_the_annotations_of_the_laws_they_wrap() -> None:
    """A period-masked cell reading an annotated DAG output builds and solves."""
    working = Regime(
        states={
            "health": DiscreteGrid(category_class=Health),
            "wealth": LinSpacedGrid(start=0, stop=100, n_points=5),
        },
        state_transitions={
            "health": fixed_transition("health"),
            "wealth": _keep_wealth,
        },
        functions={"utility": _utility, "is_healthy": _is_healthy},
    )
    params = {"discount_factor": 0.95}
    edges = _dated_edges(
        working_law=ByAge.until(
            stop_age_exclusive=65,
            law={
                "working": StochasticTransition(func=_stay_if_healthy),
                "dead": StochasticTransition(func=_die_if_frail),
            },
            then="retirement",
        )
    )
    values = _dated_model(working=working, edges=edges).solve(
        params=params, log_level="off"
    )
    expected = _dated_model().solve(params=params, log_level="off")
    np.testing.assert_array_equal(
        values.values[0]["working"], expected.values[0]["working"]
    )


def test_model_edges_keep_the_dated_declaration() -> None:
    """A model publishes each regime's transition law exactly as declared."""
    declared = _working_law()
    model = _dated_model(edges=_dated_edges(working_law=declared))
    edges = cast("Mapping[RegimeName, Transition]", model.edges)
    assert edges["working"].law is declared


def _declared_transition_ids(model: Model) -> dict[str, dict[RegimeName, int]]:
    """The identity of each declared `Transition`, by phase and source."""
    return {
        phase: {source: id(transition) for source, transition in transitions.items()}
        for phase, transitions in model.declared_transitions.items()
    }


def _go_dead() -> ScalarInt:
    return RegimeId.dead


def test_declared_transitions_hold_the_same_transition_in_both_phases() -> None:
    """Edges declared for both phases give each phase the same `Transition`."""
    edges = _dated_edges()
    model = _dated_model(edges=edges)
    assert _declared_transition_ids(model) == {
        "solve": {"working": id(edges["working"])},
        "simulate": {"working": id(edges["working"])},
    }


def test_declared_transitions_hold_each_phase_transition_of_phased_edges() -> None:
    """Under `Phased` edges each phase holds the `Transition` that phase declares."""
    solve_edges, simulate_edges = _dated_edges(), _dated_edges()
    model = _dated_model(edges=Phased(solve=solve_edges, simulate=simulate_edges))
    assert _declared_transition_ids(model) == {
        "solve": {"working": id(solve_edges["working"])},
        "simulate": {"working": id(simulate_edges["working"])},
    }


def test_declared_transitions_omit_a_source_from_a_phase_without_one() -> None:
    """A source with a `Transition` in one phase only is absent from the other."""
    retirement = Transition(
        targets=RETIREMENT_EDGES, law=DeterministicTransition(func=_go_dead)
    )
    solve_edges = _dated_edges()
    simulate_edges = solve_edges | {"retirement": retirement}
    model = _dated_model(edges=Phased(solve=solve_edges, simulate=simulate_edges))
    assert _declared_transition_ids(model) == {
        "solve": {"working": id(solve_edges["working"])},
        "simulate": {
            "working": id(solve_edges["working"]),
            "retirement": id(retirement),
        },
    }


def test_declared_transitions_carry_the_targets_a_law_names() -> None:
    """A `Transition` declared without targets reads back with the derived ones."""
    model = _dated_model(
        edges={
            "working": Transition(law=_working_law()),
            "retirement": RETIREMENT_EDGES,
        }
    )
    targets = model.declared_transitions["simulate"]["working"].targets
    assert targets == {
        "working": (25, 35, 45),
        "dead": (25, 35, 45),
        "retirement": (55,),
    }


def test_a_bare_name_case_beside_per_target_cases_derives_its_edge() -> None:
    """A `ByAge` mixing per-target cases with a bare-name case derives an edge
    to the named regime at that case's age."""
    law = ByAge(
        cases={
            AgeRange(exclusive_stop=55): {
                "working": StochasticTransition(func=_stay),
                "dead": StochasticTransition(func=_die),
            },
            55: "retirement",
        }
    )
    model = _dated_model(
        edges={"working": Transition(law=law), "retirement": RETIREMENT_EDGES}
    )
    targets = model.declared_transitions["solve"]["working"].targets
    assert targets == {
        "working": (25, 35, 45),
        "dead": (25, 35, 45),
        "retirement": (55,),
    }


def test_declared_transitions_read_the_declared_law_typed() -> None:
    """A declared `Transition`'s law reads back as declared, typed `TransitionLaw`."""
    declared = _working_law()
    model = _dated_model(edges=_dated_edges(working_law=declared))
    law: TransitionLaw = model.declared_transitions["solve"]["working"].law
    assert law is declared


def test_declared_transitions_read_a_declared_gate_typed() -> None:
    """A `Gate` declared on a `Transition` reads back typed from the built model."""
    model = _gated_model(gate=_boolean_gate)
    gate: Gate = model.declared_transitions["solve"]["source"].gates["target"]
    assert gate.predicate is _boolean_gate


def test_declared_transitions_read_a_gate_route_fallback_regime_typed() -> None:
    """A declared gate route's fallback regime reads back as a regime name."""
    model = _gated_model(gate=_boolean_gate)
    gate = model.declared_transitions["simulate"]["source"].gates["target"]
    regime: RegimeName = gate.routes["only"].simulate_fallback.regime
    assert regime == "fallback"


def test_declared_transitions_reject_replacing_a_phase() -> None:
    """The declared transitions of a built model cannot be replaced per phase."""
    model = _dated_model()
    with pytest.raises(TypeError):
        model.declared_transitions["solve"] = {}  # ty: ignore[invalid-assignment]


def test_declared_transitions_reject_replacing_a_source_transition() -> None:
    """The declared transitions of a built model cannot be replaced per source."""
    model = _dated_model()
    with pytest.raises(TypeError):
        model.declared_transitions["solve"]["working"] = "dead"  # ty: ignore[invalid-assignment]


def test_declared_transitions_cannot_be_rebound() -> None:
    """The declared transitions cannot be rebound on a built model."""
    model = _dated_model()
    with pytest.raises(AttributeError):
        model.declared_transitions = {}  # ty: ignore[invalid-assignment]


_EARLY_STAGES = (AgeRange(start=25, exclusive_stop=55),)


def _stay_by_stage(health: DiscreteState) -> FloatND:
    stage = _EARLY_STAGES[0]
    return _stay(health) * (stage.start is not None)


def test_laws_may_read_age_ranges_from_module_constants() -> None:
    """An `AgeRange` held in a module constant is part of the model identity."""
    edges = _dated_edges(
        working_law=ByAge.until(
            stop_age_exclusive=65,
            law={
                "working": StochasticTransition(func=_stay_by_stage),
                "dead": StochasticTransition(func=_die),
            },
            then="retirement",
        )
    )
    assert _dated_model(edges=edges).reachability.nodes == (
        _dated_model().reachability.nodes
    )


@categorical(ordered=False)
class _VectorRegimeId:
    alive: ScalarInt
    done: ScalarInt


def _support_only_vector() -> FloatND:
    """One entry per declared target, not one per regime id."""
    return jnp.asarray([1.0])


def test_a_vector_law_shorter_than_the_regime_ids_is_refused() -> None:
    """A vector `StochasticTransition` returns one entry per regime id.

    A vector holding only its declared targets' entries has no position for the
    other regimes; reading them anyway would repeat the last entry and double the
    mass, so the solve refuses the law and names both lengths.
    """
    model = Model(
        regimes={
            "alive": Regime(functions={"utility": _zero_utility}),
            "done": Regime(functions={"utility": _zero_utility}),
        },
        regime_id_class=_VectorRegimeId,
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        initial_nodes={0: "alive"},
        edges={
            "alive": Transition(
                targets={"alive": 0, "done": (0, 1)},
                law=StochasticTransition(func=_support_only_vector),
            )
        },
    )
    with pytest.raises(
        InvalidRegimeTransitionProbabilitiesError, match=r"1 entries.*2 regime"
    ):
        model.solve(params={"alive": {"discount_factor": 0.9}}, log_level="off")


MONTHLY_AGES = AgeGrid(start=0, inclusive_stop=Fraction(1, 4), step="M")


@categorical(ordered=False)
class _MonthlyRegimeId:
    end: ScalarInt


def _monthly_model(initial_nodes: UserInitialNodes) -> Model:
    return Model(
        ages=MONTHLY_AGES,
        edges={},
        regime_id_class=_MonthlyRegimeId,
        initial_nodes=initial_nodes,
        regimes={"end": Regime(functions={"utility": _zero_utility})},
    )


def _monthly_start(
    *,
    age: FloatND,
    log_level: LogLevel,
    initial_nodes: UserInitialNodes,
    runtime_checks: bool = True,
) -> SimulationResult:
    return _monthly_model(initial_nodes).simulate(
        params={},
        initial_conditions={
            "age": age,
            "regime_id": jnp.array([_MonthlyRegimeId.end]),
        },
        seed=0,
        log_level=log_level,
        runtime_checks=runtime_checks,
    )


def _first_month(age_source: Literal["grid", "literal"]) -> FloatND:
    """The age one month in, read off the grid or written as a Python float."""
    return MONTHLY_AGES.values[1:2] if age_source == "grid" else jnp.array([1 / 12])


@pytest.mark.parametrize("age_source", ["grid", "literal"])
@pytest.mark.parametrize("log_level", ["off", "warning"])
def test_undeclared_monthly_start_raises_at_every_log_level(
    *, age_source: Literal["grid", "literal"], log_level: LogLevel
) -> None:
    """A start one month in is refused when only age 0 is an admissible entry."""
    with pytest.raises(InvalidInitialConditionsError, match=r"\(1/12, 'end'\)"):
        _monthly_start(
            age=_first_month(age_source),
            log_level=log_level,
            initial_nodes={0: "end"},
        )


@pytest.mark.parametrize("age_source", ["grid", "literal"])
@pytest.mark.parametrize("log_level", ["off", "warning"])
def test_declared_monthly_start_simulates_from_its_period(
    *, age_source: Literal["grid", "literal"], log_level: LogLevel
) -> None:
    """An agent admitted one month in to a terminal regime is recorded at period 1."""
    result = _monthly_start(
        age=_first_month(age_source),
        log_level=log_level,
        initial_nodes={0: "end", Fraction(1, 12): "end"},
    )
    assert result.to_dataframe()["period"].tolist() == [1]


@pytest.mark.parametrize("runtime_checks", [False, True])
@pytest.mark.parametrize("log_level", ["off", "warning", "progress", "debug"])
def test_off_grid_monthly_start_raises_at_every_log_level(
    *, log_level: LogLevel, runtime_checks: bool
) -> None:
    """An age between two grid months is reported as off the age grid."""
    with pytest.raises(InvalidInitialConditionsError, match="Invalid age values"):
        _monthly_start(
            age=jnp.array([0.05]),
            log_level=log_level,
            initial_nodes={0: "end", Fraction(1, 12): "end"},
            runtime_checks=runtime_checks,
        )


@pytest.mark.parametrize(
    "wrapper",
    [_SupportedDeterministicTransition, _SupportedStochasticTransition],
    ids=lambda w: w.__name__,
)
def test_the_graph_supplies_the_destinations_of_a_target_tagged_law(
    *, wrapper: type[_SupportedDeterministicTransition | _SupportedStochasticTransition]
) -> None:
    """A law tagged with its own destinations is bound to the graph's edges."""
    bound = _bind_law(
        law=wrapper(func=lambda: RegimeId.dead, targets=("dead",)),
        targets=("working", "dead", "retirement"),
        fallbacks=frozenset(),
        source="working",
        age=25,
        side="solve",
        regime_names=("working", "retirement", "dead"),
    )
    assert isinstance(
        bound, _SupportedDeterministicTransition | _SupportedStochasticTransition
    )
    assert bound.targets == ("working", "dead", "retirement")


def test_a_phased_pair_of_transitions_names_the_supported_form() -> None:
    """A source mapped to `Phased(Transition, Transition)` is told the supported form.

    The law is phased inside one `Transition` whose targets both phases share.
    """
    law = DeterministicTransition(func=lambda: RegimeId.dead)
    with pytest.raises(
        ModelInitializationError,
        match=(
            r"'working'.*inside one `Transition`.*"
            r"Transition\(targets=\{\.\.\.\}, law=Phased\(solve=\.\.\., "
            r"simulate=\.\.\.\)\)"
        ),
    ):
        _dated_model(
            edges={  # ty: ignore[invalid-argument-type]
                "working": Phased(
                    solve=Transition(targets=TWO_EDGE_TARGETS, law=law),
                    simulate=Transition(targets=TWO_EDGE_TARGETS, law=law),
                ),
                "retirement": RETIREMENT_EDGES,
            },
        )


def test_a_regime_without_outgoing_edges_is_told_why_it_is_terminal() -> None:
    """A regime with state transitions and no edge out is told both ways out."""
    with pytest.raises(
        RegimeInitializationError,
        match=(
            r"no outgoing edge in `Model\(edges=\.\.\.\)`.*\['health', 'wealth'\].*"
            r"Declare an edge from it.*or drop its `state_transitions`"
        ),
    ):
        _dated_model(
            edges={
                "working": Transition(targets=DATED_TARGETS, law=_working_law()),
            },
        )


def test_model_edges_is_typed_as_the_edges_declaration() -> None:
    """`Model.edges` returns the `ModelEdges` declaration type."""
    annotation = get_annotations(vars(Model)["edges"].fget)["return"]
    assert (annotation.__module__, annotation.__name__) == (
        "lcm.transition",
        "ModelEdges",
    )


def test_model_edges_is_read_only() -> None:
    """The declared edges cannot be rebound on a built model."""
    model = _dated_model()
    with pytest.raises(AttributeError):
        model.edges = {}  # ty: ignore[invalid-assignment]
