"""Reproducer: discrete state with different categories across regimes."""

from typing import Literal

import jax.numpy as jnp
import pytest

from _lcm.reachability import ModelReachability, PhaseReachability
from _lcm.regime_building.processing import (
    _merge_ordered_categories,
    _validate_categoricals,
)
from lcm import (
    AgeGrid,
    ByAge,
    DeterministicTransition,
    DiscreteGrid,
    LinSpacedGrid,
    Model,
    Phased,
    StochasticTransition,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.exceptions import (
    ModelInitializationError,
)
from lcm.regime import Regime as UserRegime
from lcm.transition import TransitionLaw
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteState,
    FloatND,
    IntND,
    RegimeName,
    ScalarInt,
)


@categorical(ordered=False)
class HealthWorkingLife:
    disabled: ScalarInt
    bad: ScalarInt
    good: ScalarInt


@categorical(ordered=False)
class HealthRetirement:
    bad: ScalarInt
    good: ScalarInt


@categorical(ordered=False)
class RegimeId:
    working_life: ScalarInt
    retirement: ScalarInt
    dead: ScalarInt


def _dead_utility() -> float:
    return 0.0


def _health_utility(health: DiscreteState) -> IntND:
    return health


def _keep_status(status: DiscreteState) -> DiscreteState:
    return status


def _status_utility(*, consumption: ContinuousAction, status: DiscreteState) -> FloatND:
    return jnp.log(consumption) + status


def hm_utility_working(
    *, consumption: ContinuousAction, health: DiscreteState
) -> FloatND:
    return jnp.log(consumption) + health * 0.1


def hm_utility_retirement(
    *, consumption: ContinuousAction, health: DiscreteState
) -> FloatND:
    return jnp.log(consumption) + health * 0.05


def hm_next_health_working(health: DiscreteState) -> DiscreteState:
    """Identity transition within working regime (3 categories).

    When transitioning working -> retired, we would need a DIFFERENT function
    that maps {0, 1, 2} -> {0, 1} (e.g., disabled -> bad, bad -> bad,
    good -> good). But the API has no way to attach a separate boundary
    transition for different target regimes.
    """
    return health


def hm_next_regime_working(age: float) -> ScalarInt:
    return jnp.where(
        age >= 3,
        RegimeId.dead,
        jnp.where(
            age >= 2,
            RegimeId.retirement,
            RegimeId.working_life,
        ),
    )


def hm_next_regime_retired(age: float) -> ScalarInt:
    return jnp.where(age >= 3, RegimeId.dead, RegimeId.retirement)


_WORKING_RETIRED_EDGES = {
    "working_life": Transition(
        targets={
            "dead": (0, 1, 2),
            "retirement": (0, 1, 2),
            "working_life": (0, 1),
        },
        law=DeterministicTransition(func=hm_next_regime_working),
    ),
    "retirement": Transition(
        targets={"dead": (0, 1, 2, 3), "retirement": (0, 1, 2)},
        law=DeterministicTransition(func=hm_next_regime_retired),
    ),
}


def _a_to_b_edges(
    *, law_a: TransitionLaw, law_b: TransitionLaw
) -> dict[str, Transition]:
    return {
        "regime_a": Transition(
            targets={"dead": (0, 1, 2), "regime_b": (0, 1, 2), "regime_a": (0, 1)},
            law=law_a,
        ),
        "regime_b": Transition(
            targets={"dead": (0, 1, 2, 3), "regime_b": (0, 1, 2)}, law=law_b
        ),
    }


def test_discrete_state_different_categories_across_regimes() -> None:
    """Single transition for a state with different categories across regimes.

    A 'health' state has 3 categories (disabled, bad, good) during working life
    but only 2 (bad, good) during retirement. The system needs to map 3 -> 2 at
    the working -> retired boundary. While a per-target dict transition can handle
    this (see `test_per_target_dict_transitions`), this test uses a single
    transition function for all targets.

    Model construction should raise a validation error for this category mismatch.
    """
    working = UserRegime(
        states={
            "health": DiscreteGrid(category_class=HealthWorkingLife),
        },
        state_transitions={
            "health": hm_next_health_working,
        },
        actions={"consumption": LinSpacedGrid(start=1, stop=10, n_points=5)},
        functions={"utility": hm_utility_working},
    )

    retired = UserRegime(
        states={
            "health": DiscreteGrid(category_class=HealthRetirement),
        },
        state_transitions={
            "health": fixed_transition("health"),
        },
        actions={"consumption": LinSpacedGrid(start=1, stop=10, n_points=5)},
        functions={"utility": hm_utility_retirement},
    )

    dead = UserRegime(functions={"utility": _dead_utility})

    with pytest.raises(ModelInitializationError, match="health"):
        Model(
            regimes={"working_life": working, "retirement": retired, "dead": dead},
            edges=_WORKING_RETIRED_EDGES,
            ages=AgeGrid(start=0, inclusive_stop=4, step="Y"),
            regime_id_class=RegimeId,
            initial_nodes={0: "working_life"},
        )


def test_deterministic_target_only_state() -> None:
    """Target-only state with a deterministic per-target transition.

    alive transitions to dead, which has an heir_present state that alive
    does not. Whether the deceased has an heir is determined by their
    wealth (never mind the reverse causality).
    """

    @categorical(ordered=False)
    class HeirPresent:
        no: ScalarInt
        yes: ScalarInt

    @categorical(ordered=False)
    class _RegimeId:
        alive: ScalarInt
        dead: ScalarInt

    def next_regime(age: float) -> ScalarInt:
        return jnp.where(age >= 1, _RegimeId.dead, _RegimeId.alive)

    def alive_utility(wealth: ContinuousState) -> FloatND:
        return wealth

    def keep_wealth(wealth: ContinuousState) -> ContinuousState:
        return wealth

    def next_heir_present(wealth: ContinuousState) -> DiscreteState:
        return jnp.where(wealth >= 50, HeirPresent.yes, HeirPresent.no)

    def dead_utility(
        *, wealth: ContinuousState, heir_present: DiscreteState
    ) -> FloatND:
        return wealth * heir_present

    alive = UserRegime(
        functions={"utility": alive_utility},
        states={
            "wealth": LinSpacedGrid(start=1, stop=100, n_points=10),
        },
        state_transitions={
            "wealth": keep_wealth,
            "heir_present": {"dead": next_heir_present},
        },
    )

    dead = UserRegime(
        functions={"utility": dead_utility},
        states={
            "wealth": LinSpacedGrid(start=1, stop=100, n_points=10),
            "heir_present": DiscreteGrid(category_class=HeirPresent),
        },
    )

    model = Model(
        regimes={"alive": alive, "dead": dead},
        edges={
            "alive": Transition(
                targets={"alive": 0, "dead": (0, 1)},
                law=DeterministicTransition(func=next_regime),
            )
        },
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "alive"},
    )

    params = {"discount_factor": 0.95}
    period_to_regime_to_V_arr = model.solve(log_level="debug", params=params)
    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "age": jnp.array([0.0, 0.0]),
            "wealth": jnp.array([20.0, 80.0]),
            "regime_id": jnp.array([_RegimeId.alive] * 2),
        },
        solution=period_to_regime_to_V_arr,
    )
    df = result.to_dataframe(use_categorical_codes=True)
    dead_rows = df[df["regime_name"] == "dead"]
    valid_codes = {float(HeirPresent.no), float(HeirPresent.yes)}
    assert not dead_rows.empty, "Expected some rows in the dead regime"
    assert dead_rows["heir_present"].isin(valid_codes).all()
    # Wealthy agent (wealth=80 >= 50) should have heir
    # Poor agent (wealth=20 < 50) should not
    wealthy_dead = dead_rows[dead_rows["wealth"] >= 50]
    poor_dead = dead_rows[dead_rows["wealth"] < 50]
    if not wealthy_dead.empty:
        assert (wealthy_dead["heir_present"] == HeirPresent.yes).all()
    if not poor_dead.empty:
        assert (poor_dead["heir_present"] == HeirPresent.no).all()


def test_stochastic_target_only_state() -> None:
    """Target-only state with a stochastic per-target transition.

    Same scenario as the deterministic test, but heir_present is assigned
    stochastically: wealthier individuals are more likely to have an heir.
    """

    @categorical(ordered=False)
    class HeirPresent:
        no: ScalarInt
        yes: ScalarInt

    @categorical(ordered=False)
    class _RegimeId:
        alive: ScalarInt
        dead: ScalarInt

    def next_regime(age: float) -> ScalarInt:
        return jnp.where(age >= 1, _RegimeId.dead, _RegimeId.alive)

    def heir_present_probs(wealth: ContinuousState) -> FloatND:
        return jnp.where(
            wealth >= 50,
            jnp.array([0.2, 0.8]),  # mostly yes
            jnp.array([0.7, 0.3]),  # mostly no
        )

    def utility_alive(wealth: ContinuousState) -> FloatND:
        return wealth

    def next_wealth(wealth: ContinuousState) -> ContinuousState:
        return wealth

    def utility_dead(
        *, wealth: ContinuousState, heir_present: DiscreteState
    ) -> FloatND:
        return wealth * heir_present

    alive = UserRegime(
        functions={"utility": utility_alive},
        states={
            "wealth": LinSpacedGrid(start=1, stop=100, n_points=10),
        },
        state_transitions={
            "wealth": next_wealth,
            "heir_present": {
                "dead": StochasticTransition(func=heir_present_probs),
            },
        },
    )

    dead = UserRegime(
        functions={"utility": utility_dead},
        states={
            "wealth": LinSpacedGrid(start=1, stop=100, n_points=10),
            "heir_present": DiscreteGrid(category_class=HeirPresent),
        },
    )

    model = Model(
        regimes={"alive": alive, "dead": dead},
        edges={
            "alive": Transition(
                targets={"alive": 0, "dead": (0, 1)},
                law=DeterministicTransition(func=next_regime),
            )
        },
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "alive"},
    )

    params = {"discount_factor": 0.95}
    period_to_regime_to_V_arr = model.solve(log_level="debug", params=params)
    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "age": jnp.array([0.0, 0.0]),
            "wealth": jnp.array([20.0, 80.0]),
            "regime_id": jnp.array([_RegimeId.alive] * 2),
        },
        solution=period_to_regime_to_V_arr,
    )
    df = result.to_dataframe(use_categorical_codes=True)
    dead_rows = df[df["regime_name"] == "dead"]
    valid_codes = {float(HeirPresent.no), float(HeirPresent.yes)}
    assert not dead_rows.empty, "Expected some rows in the dead regime"
    assert dead_rows["heir_present"].isin(valid_codes).all()


def map_working_health_to_retired(health: DiscreteState) -> DiscreteState:
    """Map 3 working-life health categories to 2 retirement categories.

    Working: disabled=0, bad=1, good=2
    Retired: bad=0, good=1

    Mapping: disabled -> bad (0->0), bad -> bad (1->0), good -> good (2->1).
    """
    return jnp.where(health >= 2, HealthRetirement.good, HealthRetirement.bad)


def test_per_target_dict_transitions() -> None:
    """Per-target dict transitions correctly handle different categories across regimes.

    Uses the per-target dict syntax in `state_transitions` to provide a boundary
    transition that maps 3 working-life health states to 2 retirement health states
    when transitioning from working to retired.
    """
    working = UserRegime(
        states={
            "health": DiscreteGrid(category_class=HealthWorkingLife),
        },
        state_transitions={
            "health": {
                "working_life": hm_next_health_working,
                "retirement": map_working_health_to_retired,
                "dead": hm_next_health_working,
            },
        },
        actions={"consumption": LinSpacedGrid(start=1, stop=10, n_points=5)},
        functions={"utility": hm_utility_working},
    )

    retired = UserRegime(
        states={
            "health": DiscreteGrid(category_class=HealthRetirement),
        },
        state_transitions={
            "health": fixed_transition("health"),
        },
        actions={"consumption": LinSpacedGrid(start=1, stop=10, n_points=5)},
        functions={"utility": hm_utility_retirement},
    )

    dead = UserRegime(functions={"utility": _dead_utility})

    model = Model(
        regimes={"working_life": working, "retirement": retired, "dead": dead},
        edges=_WORKING_RETIRED_EDGES,
        ages=AgeGrid(start=0, inclusive_stop=4, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: "working_life"},
    )

    params = {"discount_factor": 0.95}
    period_to_regime_to_V_arr = model.solve(log_level="debug", params=params)

    n_agents = 4
    # Use codes 0 (disabled) and 1 (bad) — valid in both regimes.
    # Code 2 (good) is only valid in working and fails cross-regime validation.
    initial_health = jnp.array(
        [
            HealthWorkingLife.disabled,
            HealthWorkingLife.disabled,
            HealthWorkingLife.bad,
            HealthWorkingLife.bad,
        ]
    )

    result = model.simulate(
        log_level="debug",
        params=params,
        initial_conditions={
            "age": jnp.zeros(n_agents),
            "health": initial_health,
            "regime_id": jnp.array([RegimeId.working_life] * n_agents),
        },
        solution=period_to_regime_to_V_arr,
    )
    df = result.to_dataframe(use_categorical_codes=True)

    retired_rows = df[df["regime_name"] == "retirement"]
    valid_retired_codes = {float(HealthRetirement.bad), float(HealthRetirement.good)}
    assert not retired_rows.empty, "Expected some rows in the retired regime"
    assert retired_rows["health"].isin(valid_retired_codes).all(), (
        f"Retired health codes should be in {valid_retired_codes}, "
        f"got {sorted(retired_rows['health'].unique())}"
    )


def test_outer_phased_per_target_dict_spans_grids() -> None:
    """`Phased` of two per-target dicts is a per-target law, not a broadcast one.

    The categorical validator rejects a *simple* transition that spans mismatched
    discrete grids, because one function applied to every target would silently clip
    indices. A per-target dict is exempt: it maps each target explicitly. Left wrapped,
    a `Phased` of two such dicts is neither a `Mapping` nor an identity law, so it fell
    through to the broadcast branch and was rejected for exactly the category
    difference the dicts exist to express (3 working health states -> 2 retired ones).
    """
    per_target = {
        "working_life": hm_next_health_working,
        "retirement": map_working_health_to_retired,
        "dead": hm_next_health_working,
    }
    working = UserRegime(
        states={"health": DiscreteGrid(category_class=HealthWorkingLife)},
        state_transitions={
            "health": Phased(solve=per_target, simulate=per_target),
        },
        actions={"consumption": LinSpacedGrid(start=1, stop=10, n_points=5)},
        functions={"utility": hm_utility_working},
    )
    # The regime snapshots both sides even when the caller supplied one object.
    per_target.clear()
    phased = working.state_transitions["health"]
    assert isinstance(phased, Phased)
    assert isinstance(phased.solve, frozendict)
    assert phased.solve is phased.simulate
    assert phased.solve["retirement"] is map_working_health_to_retired
    retired = UserRegime(
        states={"health": DiscreteGrid(category_class=HealthRetirement)},
        state_transitions={"health": fixed_transition("health")},
        actions={"consumption": LinSpacedGrid(start=1, stop=10, n_points=5)},
        functions={"utility": hm_utility_retirement},
    )
    dead = UserRegime(functions={"utility": _dead_utility})

    model = Model(
        regimes={"working_life": working, "retirement": retired, "dead": dead},
        edges=_WORKING_RETIRED_EDGES,
        ages=AgeGrid(start=0, inclusive_stop=4, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: "working_life"},
    )
    model.solve(log_level="off", params={"discount_factor": 0.95})


def test_discrete_state_same_count_different_names() -> None:
    """Same number of categories but different names should still raise."""

    @categorical(ordered=False)
    class StatusA:
        employed: ScalarInt
        unemployed: ScalarInt

    @categorical(ordered=False)
    class StatusB:
        married: ScalarInt
        single: ScalarInt

    @categorical(ordered=False)
    class _RegimeId:
        work: ScalarInt
        retire: ScalarInt
        dead: ScalarInt

    work = UserRegime(
        states={"status": DiscreteGrid(category_class=StatusA)},
        state_transitions={"status": _keep_status},
        actions={"consumption": LinSpacedGrid(start=1, stop=10, n_points=5)},
        functions={"utility": _status_utility},
    )

    retire = UserRegime(
        states={"status": DiscreteGrid(category_class=StatusB)},
        state_transitions={"status": fixed_transition("status")},
        actions={"consumption": LinSpacedGrid(start=1, stop=10, n_points=5)},
        functions={"utility": _status_utility},
    )

    dead = UserRegime(functions={"utility": _dead_utility})

    def next_regime_retire(age: float) -> ScalarInt:
        return jnp.where(age >= 2, _RegimeId.dead, _RegimeId.retire)

    with pytest.raises(ModelInitializationError, match="status"):
        Model(
            regimes={"work": work, "retire": retire, "dead": dead},
            edges={
                "work": {"retire": (0, 1)},
                "retire": Transition(
                    targets={"dead": (0, 1, 2), "retire": (0, 1)},
                    law=DeterministicTransition(func=next_regime_retire),
                ),
            },
            ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
            regime_id_class=_RegimeId,
            initial_nodes={0: "work"},
        )


def test_mixed_ordered_flags_raises() -> None:
    """Mixed ordered flags (True in one regime, False in another) should raise."""

    @categorical(ordered=True)
    class HealthOrdered:
        bad: ScalarInt
        good: ScalarInt

    @categorical(ordered=False)
    class HealthUnordered:
        bad: ScalarInt
        good: ScalarInt

    @categorical(ordered=False)
    class _RegimeId:
        a: ScalarInt
        b: ScalarInt
        dead: ScalarInt

    a = UserRegime(
        states={"health": DiscreteGrid(category_class=HealthOrdered)},
        state_transitions={"health": fixed_transition("health")},
        functions={"utility": _health_utility},
    )
    b = UserRegime(
        states={"health": DiscreteGrid(category_class=HealthUnordered)},
        state_transitions={"health": fixed_transition("health")},
        functions={"utility": _health_utility},
    )
    dead = UserRegime(functions={"utility": _dead_utility})

    with pytest.raises(ModelInitializationError, match="inconsistent ordered flags"):
        Model(
            regimes={"a": a, "b": b, "dead": dead},
            edges={"a": {"dead": (0, 1)}, "b": {"dead": (0, 1)}},
            ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
            regime_id_class=_RegimeId,
            initial_nodes={0: "a"},
        )


def test_both_ordered_same_categories_passes() -> None:
    """Both ordered with same categories should pass without error."""

    @categorical(ordered=True)
    class HealthA:
        bad: ScalarInt
        good: ScalarInt

    @categorical(ordered=True)
    class HealthB:
        bad: ScalarInt
        good: ScalarInt

    @categorical(ordered=False)
    class _RegimeId:
        a: ScalarInt
        b: ScalarInt
        dead: ScalarInt

    a = UserRegime(
        states={"health": DiscreteGrid(category_class=HealthA)},
        state_transitions={"health": fixed_transition("health")},
        functions={"utility": _health_utility},
    )
    b = UserRegime(
        states={"health": DiscreteGrid(category_class=HealthB)},
        state_transitions={"health": fixed_transition("health")},
        functions={"utility": _health_utility},
    )
    dead = UserRegime(functions={"utility": _dead_utility})

    # Should not raise
    Model(
        regimes={"a": a, "b": b, "dead": dead},
        edges={"a": {"dead": (0, 1)}, "b": {"dead": (0, 1)}},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "a"},
    )


def test_both_ordered_different_categories_ambiguous_raises() -> None:
    """Both ordered with ambiguous merge should raise."""
    # p < r and q < r — p vs q ordering is undetermined
    result = _merge_ordered_categories(
        (
            ("regime_a", ("p", "r")),
            ("regime_b", ("q", "r")),
        )
    )
    assert result is None


def test_both_ordered_different_categories_unique_merge() -> None:
    """Both ordered with unique topological merge should succeed."""
    # p < q from regime_a, q < r from regime_b → p < q < r
    result = _merge_ordered_categories(
        (
            ("regime_a", ("p", "q")),
            ("regime_b", ("q", "r")),
        )
    )
    assert result == ("p", "q", "r")


def test_both_ordered_contradictory_raises() -> None:
    """Contradictory orderings (cycle) should fail merge."""
    # a < b from regime_a, b < a from regime_b → cycle
    result = _merge_ordered_categories(
        (
            ("regime_a", ("a", "b")),
            ("regime_b", ("b", "a")),
        )
    )
    assert result is None


def _next_health_3to3(health: DiscreteState) -> FloatND:
    """Stochastic same-grid transition (3→3)."""
    return jnp.where(
        health == HealthWorkingLife.good,
        jnp.array([0.05, 0.15, 0.8]),
        jnp.where(
            health == HealthWorkingLife.bad,
            jnp.array([0.1, 0.7, 0.2]),
            jnp.array([0.8, 0.15, 0.05]),
        ),
    )


def _next_health_3to2(health: DiscreteState) -> FloatND:
    """Stochastic cross-grid transition (3→2)."""
    return jnp.where(
        health == HealthWorkingLife.good,
        jnp.array([0.1, 0.9]),
        jnp.array([0.7, 0.3]),
    )


def _next_health_2to2(health: DiscreteState) -> FloatND:
    """Stochastic same-grid transition (2→2)."""
    return jnp.where(
        health == HealthRetirement.good,
        jnp.array([0.2, 0.8]),
        jnp.array([0.6, 0.4]),
    )


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _borrowing(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
    return consumption <= wealth


def _utility_health_weight_0_1(
    *, consumption: ContinuousAction, health: DiscreteState
) -> FloatND:
    return jnp.log(consumption) + 0.1 * health


def _utility_health_weight_0_05(
    *, consumption: ContinuousAction, health: DiscreteState
) -> FloatND:
    return jnp.log(consumption) + 0.05 * health


_BORROWING_CONSTRAINT = {"borrowing": _borrowing}
_WEALTH_GRID = LinSpacedGrid(start=1, stop=50, n_points=10)
_CONSUMPTION_GRID = LinSpacedGrid(start=1, stop=50, n_points=20)


def test_incomplete_per_target_reachable_target() -> None:
    """Per-target dict omits a target the source can reach.

    Regime A's coarse transition reaches every regime, but A's per-target
    dict does not list B. This is a user error — the missing law means B's
    continuation value cannot be computed — and the model rejects it at
    build time.
    """

    @categorical(ordered=False)
    class _RegimeId:
        regime_a: ScalarInt
        regime_b: ScalarInt
        dead: ScalarInt

    def next_regime_a(age: float) -> ScalarInt:
        """A → B at age 1. B IS reachable."""
        return jnp.where(
            age >= 2,
            _RegimeId.dead,
            jnp.where(
                age >= 1,
                _RegimeId.regime_b,
                _RegimeId.regime_a,
            ),
        )

    def next_regime_b(age: float) -> ScalarInt:
        return jnp.where(age >= 3, _RegimeId.dead, _RegimeId.regime_b)

    # A only lists A and dead — NOT B (but A can reach B).
    regime_a = UserRegime(
        states={
            "health": DiscreteGrid(category_class=HealthWorkingLife),
            "wealth": _WEALTH_GRID,
        },
        state_transitions={
            "health": {
                "regime_a": StochasticTransition(func=_next_health_3to3),
                "dead": StochasticTransition(func=_next_health_3to3),
            },
            "wealth": _next_wealth,
        },
        actions={"consumption": _CONSUMPTION_GRID},
        constraints=_BORROWING_CONSTRAINT,
        functions={
            "utility": _utility_health_weight_0_1,
        },
    )

    regime_b = UserRegime(
        states={
            "health": DiscreteGrid(category_class=HealthRetirement),
            "wealth": _WEALTH_GRID,
        },
        state_transitions={
            "health": fixed_transition("health"),
            "wealth": _next_wealth,
        },
        actions={"consumption": _CONSUMPTION_GRID},
        constraints=_BORROWING_CONSTRAINT,
        functions={
            "utility": _utility_health_weight_0_05,
        },
    )

    dead = UserRegime(functions={"utility": _dead_utility})

    with pytest.raises(
        ModelInitializationError,
        match=r"does not cover reachable target",
    ):
        Model(
            regimes={"regime_a": regime_a, "regime_b": regime_b, "dead": dead},
            edges=_a_to_b_edges(
                law_a=DeterministicTransition(func=next_regime_a),
                law_b=DeterministicTransition(func=next_regime_b),
            ),
            ages=AgeGrid(start=0, inclusive_stop=4, step="Y"),
            regime_id_class=_RegimeId,
            initial_nodes={0: "regime_a"},
        )


def test_complete_per_target_stochastic_cross_grid() -> None:
    """Per-target dict covers all targets, with cross-grid stochastic transition.

    Regime A (3-state) → B (2-state) via stochastic cross-grid. All active
    targets are listed in the per-target dict. Solve should succeed.
    """

    @categorical(ordered=False)
    class _RegimeId:
        regime_a: ScalarInt
        regime_b: ScalarInt
        dead: ScalarInt

    def next_regime_a(age: float) -> ScalarInt:
        return jnp.where(
            age >= 2,
            _RegimeId.dead,
            jnp.where(
                age >= 1,
                _RegimeId.regime_b,
                _RegimeId.regime_a,
            ),
        )

    def next_regime_b(age: float) -> ScalarInt:
        return jnp.where(age >= 3, _RegimeId.dead, _RegimeId.regime_b)

    regime_a = UserRegime(
        states={
            "health": DiscreteGrid(category_class=HealthWorkingLife),
            "wealth": _WEALTH_GRID,
        },
        state_transitions={
            "health": {
                "regime_a": StochasticTransition(func=_next_health_3to3),
                "regime_b": StochasticTransition(func=_next_health_3to2),
                "dead": StochasticTransition(func=_next_health_3to3),
            },
            "wealth": _next_wealth,
        },
        actions={"consumption": _CONSUMPTION_GRID},
        constraints=_BORROWING_CONSTRAINT,
        functions={
            "utility": _utility_health_weight_0_1,
        },
    )

    regime_b = UserRegime(
        states={
            "health": DiscreteGrid(category_class=HealthRetirement),
            "wealth": _WEALTH_GRID,
        },
        state_transitions={
            "health": fixed_transition("health"),
            "wealth": _next_wealth,
        },
        actions={"consumption": _CONSUMPTION_GRID},
        constraints=_BORROWING_CONSTRAINT,
        functions={
            "utility": _utility_health_weight_0_05,
        },
    )

    dead = UserRegime(functions={"utility": _dead_utility})

    model = Model(
        regimes={"regime_a": regime_a, "regime_b": regime_b, "dead": dead},
        edges=_a_to_b_edges(
            law_a=DeterministicTransition(func=next_regime_a),
            law_b=DeterministicTransition(func=next_regime_b),
        ),
        ages=AgeGrid(start=0, inclusive_stop=4, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "regime_a"},
    )
    model.solve(log_level="debug", params={"discount_factor": 0.95})


def test_incomplete_per_target_unreachable_target() -> None:
    """Per-target dict omits a target the source declares unreachable.

    Regime A lists transitions to A and B only and declares exactly those
    (plus dead) as its edges in `Model(edges=...)`. C is
    reachable from B but structurally unreachable from A, so A owes no law
    toward C. Solve must handle this gracefully.
    """

    @categorical(ordered=False)
    class _RegimeId:
        regime_a: ScalarInt
        regime_b: ScalarInt
        regime_c: ScalarInt
        dead: ScalarInt

    # A declares A, B, dead as its targets — NOT C.
    regime_a = UserRegime(
        states={
            "health": DiscreteGrid(category_class=HealthWorkingLife),
            "wealth": _WEALTH_GRID,
        },
        state_transitions={
            "health": {
                "regime_a": StochasticTransition(func=_next_health_3to3),
                "regime_b": StochasticTransition(func=_next_health_3to2),
                "dead": StochasticTransition(func=_next_health_3to3),
            },
            "wealth": _next_wealth,
        },
        actions={"consumption": _CONSUMPTION_GRID},
        constraints=_BORROWING_CONSTRAINT,
        functions={
            "utility": _utility_health_weight_0_1,
        },
    )

    def a_to_a_prob(age: float) -> FloatND:
        return jnp.where(age < 1, 1.0, 0.0)

    def a_to_b_prob(age: float) -> FloatND:
        return jnp.where((age >= 1) & (age < 2), 1.0, 0.0)

    def a_to_dead_prob(age: float) -> FloatND:
        return jnp.where(age >= 2, 1.0, 0.0)

    a_to_b = StochasticTransition(func=a_to_b_prob)
    a_to_dead = StochasticTransition(func=a_to_dead_prob)
    law_a = ByAge(
        cases={
            (0, 1): {
                "regime_a": StochasticTransition(func=a_to_a_prob),
                "regime_b": a_to_b,
                "dead": a_to_dead,
            },
            2: {"regime_b": a_to_b, "dead": a_to_dead},
        }
    )

    regime_b = UserRegime(
        states={
            "health": DiscreteGrid(category_class=HealthRetirement),
            "wealth": _WEALTH_GRID,
        },
        state_transitions={
            "health": {
                "regime_b": StochasticTransition(func=_next_health_2to2),
                "regime_c": StochasticTransition(func=_next_health_2to2),
                "dead": StochasticTransition(func=_next_health_2to2),
            },
            "wealth": _next_wealth,
        },
        actions={"consumption": _CONSUMPTION_GRID},
        constraints=_BORROWING_CONSTRAINT,
        functions={
            "utility": _utility_health_weight_0_05,
        },
    )

    def b_to_b_prob(age: float) -> FloatND:
        return jnp.where(age < 2, 1.0, 0.0)

    def b_to_c_prob(age: float) -> FloatND:
        return jnp.where((age >= 2) & (age < 3), 1.0, 0.0)

    def b_to_dead_prob(age: float) -> FloatND:
        return jnp.where(age >= 3, 1.0, 0.0)

    b_to_dead = StochasticTransition(func=b_to_dead_prob)
    law_b = ByAge(
        cases={
            (0, 1, 2): {
                "regime_b": StochasticTransition(func=b_to_b_prob),
                "regime_c": StochasticTransition(func=b_to_c_prob),
                "dead": b_to_dead,
            },
            3: {"dead": b_to_dead},
        }
    )

    regime_c = UserRegime(
        states={
            "health": DiscreteGrid(category_class=HealthRetirement),
            "wealth": _WEALTH_GRID,
        },
        state_transitions={
            "health": fixed_transition("health"),
            "wealth": _next_wealth,
        },
        actions={"consumption": _CONSUMPTION_GRID},
        constraints=_BORROWING_CONSTRAINT,
        functions={
            "utility": _utility_health_weight_0_05,
        },
    )

    def next_regime_c(age: float) -> ScalarInt:
        return jnp.where(age >= 3, _RegimeId.dead, _RegimeId.regime_c)

    law_c = DeterministicTransition(func=next_regime_c)

    dead = UserRegime(functions={"utility": _dead_utility})

    model = Model(
        regimes={
            "regime_a": regime_a,
            "regime_b": regime_b,
            "regime_c": regime_c,
            "dead": dead,
        },
        edges={
            "regime_a": Transition(
                targets={"regime_a": (0, 1), "regime_b": (0, 1, 2), "dead": (0, 1, 2)},
                law=law_a,
            ),
            "regime_b": Transition(
                targets={
                    "regime_b": (0, 1, 2),
                    "regime_c": (0, 1, 2),
                    "dead": (0, 1, 2, 3),
                },
                law=law_b,
            ),
            "regime_c": Transition(
                targets={"dead": (0, 1, 2, 3), "regime_c": (0, 1, 2)}, law=law_c
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=4, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "regime_a"},
    )
    model.solve(log_level="debug", params={"discount_factor": 0.95})


@pytest.mark.parametrize("phased_law", [False, True])
def test_simple_law_ignores_regimes_without_outgoing_edge(*, phased_law: bool) -> None:
    """A post-switch law is checked only against its own phase's targets."""
    per_target = {
        "working_life": hm_next_health_working,
        "retirement": map_working_health_to_retired,
        "dead": hm_next_health_working,
    }
    working = UserRegime(
        states={"health": DiscreteGrid(category_class=HealthWorkingLife)},
        state_transitions={"health": per_target},
        functions={"utility": hm_utility_working},
        actions={"consumption": LinSpacedGrid(start=1, stop=10, n_points=5)},
    )
    retired = UserRegime(
        states={"health": DiscreteGrid(category_class=HealthRetirement)},
        state_transitions={
            "health": Phased(
                solve=hm_next_health_working, simulate=hm_next_health_working
            )
            if phased_law
            else hm_next_health_working,
        },
        functions={"utility": hm_utility_retirement},
        actions={"consumption": LinSpacedGrid(start=1, stop=10, n_points=5)},
    )
    model = Model(
        regimes={
            "working_life": working,
            "retirement": retired,
            "dead": UserRegime(functions={"utility": _dead_utility}),
        },
        edges=_WORKING_RETIRED_EDGES,
        ages=AgeGrid(start=0, inclusive_stop=4, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: "working_life"},
    )
    assert set(model.regime_names_to_ids) == {"working_life", "retirement", "dead"}


@pytest.mark.parametrize("simple_phase", ["solve", "simulate"])
@pytest.mark.parametrize("mismatched_target", [False, True])
def test_simple_law_uses_targets_from_its_own_phase(
    *, simple_phase: Literal["solve", "simulate"], mismatched_target: bool
) -> None:
    """Check each simple law against its phase targets, including mismatches."""
    working = UserRegime(
        states={"health": DiscreteGrid(category_class=HealthWorkingLife)},
        functions={"utility": hm_utility_working},
        actions={"consumption": LinSpacedGrid(start=1, stop=10, n_points=5)},
    )
    retired = UserRegime(
        states={"health": DiscreteGrid(category_class=HealthRetirement)},
        state_transitions={
            "health": Phased(
                solve=hm_next_health_working
                if simple_phase == "solve"
                else {"working_life": hm_next_health_working},
                simulate=hm_next_health_working
                if simple_phase == "simulate"
                else {"working_life": hm_next_health_working},
            ),
        },
        functions={"utility": hm_utility_retirement},
        actions={"consumption": LinSpacedGrid(start=1, stop=10, n_points=5)},
    )
    simple_target = "working_life" if mismatched_target else "retirement"

    def phase_graph(target: RegimeName) -> PhaseReachability:
        return PhaseReachability(
            regime_names_by_id=("working_life", "retirement"),
            n_steps=2,
            active_regimes_by_period=(frozenset({"working_life", "retirement"}),) * 2,
            candidate_targets_by_source=frozendict({"retirement": (target,)}),
            targets_by_period=(frozendict({"retirement": (target,)}),),
        )

    simple_graph = phase_graph(simple_target)
    explicit_graph = phase_graph("working_life")
    reachability = ModelReachability(
        solution=simple_graph if simple_phase == "solve" else explicit_graph,
        simulation=simple_graph if simple_phase == "simulate" else explicit_graph,
    )
    regimes = frozendict({"working_life": working, "retirement": retired})
    if mismatched_target:
        with pytest.raises(ModelInitializationError, match="Discrete state 'health'"):
            _validate_categoricals(user_regimes=regimes, reachability=reachability)
    else:
        _validate_categoricals(user_regimes=regimes, reachability=reachability)
