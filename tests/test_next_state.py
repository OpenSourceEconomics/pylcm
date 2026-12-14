import jax
import jax.numpy as jnp

from _lcm.grids import categorical
from _lcm.regime_building.finalize import finalize_regimes
from _lcm.regime_building.next_state import (
    _create_discrete_stochastic_next_func,
    get_next_state_function_for_simulation,
    get_next_state_function_for_solution,
)
from _lcm.regime_building.processing import (
    _build_transition_plans,
    process_regimes,
)
from lcm import LinearAggregator, LinearExpectation
from lcm.ages import AgeGrid
from lcm.grids import DiscreteGrid
from lcm.typing import ContinuousState, ScalarInt
from tests.conftest import bind_laws, build_prepared_structure
from tests.test_models.deterministic.regression import (
    dead,
    graph_bound_working_life_transitions,
    working_life,
)


def test_get_next_state_function_with_solve_target() -> None:
    ages = AgeGrid(start=0, inclusive_stop=4, step="Y")
    user_regimes = {"working_life": working_life, "dead": dead}
    laws = bind_laws(
        {
            "working_life": graph_bound_working_life_transitions(last_age=4),
            "dead": None,
        }
    )
    regime_names_to_ids = frozendict(
        {name: jnp.int32(idx) for idx, name in enumerate(("working_life", "dead"))}
    )
    finalized_user_regimes = finalize_regimes(
        user_regimes=frozendict(user_regimes),
        laws=laws,
        derived_categoricals=frozendict(),
        koopmans_aggregator=LinearAggregator(),
        certainty_equivalent=LinearExpectation(),
    )
    regimes = process_regimes(
        user_regimes=finalized_user_regimes,
        ages=ages,
        regime_names_to_ids=regime_names_to_ids,
        enable_jit=True,
        prepared_structure=build_prepared_structure(
            regime_order=tuple(
                sorted(
                    regime_names_to_ids, key=lambda name: int(regime_names_to_ids[name])
                )
            ),
            user_regimes=finalized_user_regimes,
            laws=laws,
            ages=ages,
        ),
    )

    internal_working = regimes["working_life"]

    got_func = get_next_state_function_for_solution(
        transitions=internal_working.solution.transitions["working_life"],
        functions=internal_working.solution.functions,
    )

    flat_regime_params = {
        "discount_factor": jnp.asarray(1.0),
        "utility__disutility_of_work": jnp.asarray(1.0),
        "working_life__next_wealth__interest_rate": jnp.asarray(0.05),
    }
    action = {"labor_supply": jnp.asarray(1), "consumption": jnp.asarray(10.0)}
    state = {"wealth": jnp.asarray(20.0)}

    got = got_func(
        **action,
        **state,
        period=jnp.int32(1),
        age=jnp.asarray(1.0),
        **flat_regime_params,
    )
    assert isinstance(got, frozendict)
    assert got == {"next_wealth": 1.05 * (20 - 10)}


def test_get_next_state_function_with_simulate_target() -> None:
    """Outputs are nested by target regime: `{target: {next_state: array}}`.

    The combined function dispatches inputs to the per-target DAG and
    returns a mapping from target regime name to that target's
    `{next_<state>: array}` outputs, matching what
    `_update_states_for_agents` consumes.
    """

    def f_a(state: ContinuousState) -> ContinuousState:
        return state * 2.0

    def f_b(state: ContinuousState) -> ContinuousState:
        return state + 1.0

    @categorical(ordered=False)
    class MockCategory:
        cat_0: ScalarInt
        cat_1: ScalarInt

    all_grids = frozendict(
        {"mock": frozendict({"b": DiscreteGrid(category_class=MockCategory)})}
    )
    transitions = frozendict({"mock": frozendict({"next_a": f_a, "next_b": f_b})})
    functions = frozendict({"utility": lambda: 0})

    got_func = get_next_state_function_for_simulation(
        transitions=transitions,  # ty: ignore[invalid-argument-type]
        functions=functions,  # ty: ignore[invalid-argument-type]
        all_grids=all_grids,
        transition_plans=_build_transition_plans(
            carried_order=frozendict({"mock": ("a",)}),
            source_regime_name="source",
            transitions=transitions,  # ty: ignore[invalid-argument-type]
            processed_functions=functions,
            all_grids=all_grids,
            entered_processes=frozenset(),
            explicit_entry_processes=frozenset(),
            support_index_processes=frozenset(),
            joint_transitions=frozendict(),
            state_order_by_regime=frozendict({"mock": ("b",)}),
            phase_name="simulation",
        ),
    )

    got = got_func(state=jnp.array([1.0, 2.0]))

    assert isinstance(got, frozendict)
    assert isinstance(got["mock"], frozendict)
    assert set(got.keys()) == {"mock"}
    assert set(got["mock"].keys()) == {"next_a", "next_b"}
    assert jnp.array_equal(got["mock"]["next_a"], jnp.array([2.0, 4.0]))
    assert jnp.array_equal(got["mock"]["next_b"], jnp.array([2.0, 3.0]))


def test_create_stochastic_next_func() -> None:
    labels = jnp.arange(2, dtype=jnp.int32)
    got_func = _create_discrete_stochastic_next_func(
        target_regime_name="t", next_state_name="next_a", labels=labels
    )

    key = jax.random.key(0)
    weights = jnp.array([0.0, 1])

    got = got_func(key_t__next_a=key, weight_t__next_a=weights)

    assert jnp.array_equal(got, jnp.array(1))
