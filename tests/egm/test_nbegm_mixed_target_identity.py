"""Equal-shaped living and terminal targets retain their canonical producer roles."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.egm.carry import EGMCarry
from _lcm.egm.continuation import _BoundContinuation, bind_continuation
from _lcm.regime_building.processing import _TerminalCarryPeriodKernel
from _lcm.solution.continuation_target import union_free_params
from _lcm.solution.nbegm import _RideAlongNBEGMPeriodKernel
from _lcm.typing import EconFunctionKwargs
from lcm import (
    AgeGrid,
    ByAge,
    ConsumptionSavingsRegime,
    IrregSpacedGrid,
    LiquidMargin,
    Model,
    Regime,
    StochasticTransition,
    Transition,
    categorical,
    fixed_transition,
    post_decision_lower_bound,
)
from lcm.solvers import NBEGM, GridSearch
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    FloatND,
    ScalarInt,
    UserParams,
)
from tests.conftest import EXACT_KERNEL_SKIP_REASON
from tests.solution._nbegm_direct_oracle import ride_along_kernel

pytestmark = pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)


@categorical(ordered=False)
class _RegimeId:
    parent: ScalarInt
    living: ScalarInt
    done: ScalarInt


def test_equal_shaped_living_and_terminal_targets_keep_distinct_marginals() -> None:
    """Blend genuine same-period targets using each target's own producer contract."""
    model, params = _model_and_params()
    _assert_canonical_target_identity(model=model)
    kernel, context = ride_along_kernel(
        model=model, params=params, regime_name="parent", period=0
    )
    assert isinstance(kernel, _RideAlongNBEGMPeriodKernel)
    assert kernel.regime_name == "parent"
    assert context["period"] == 0
    plan = kernel.continuation_plan
    assert set(plan.stateful_targets) == {"living", "done"}
    assert plan.scalar_targets == plan.query_targets == ()
    assert plan.risk_aversion_param_name is None
    carries = {}
    expected_values = jnp.asarray([[1.0, 8.0], [1.0, 8.0]])
    expected_grid = jnp.asarray([[1.0, 2.0], [1.0, 2.0]])
    for target in ("living", "done"):
        read = plan.child_reads[target]
        assert read.query is None
        assert read.query_target is None
        assert read.passive_state_names == ("z",)
        assert read.row_block_shape == (2,)
        assert read.query_action_names == read.discrete_state_names == ()
        carry = context["next_regime_to_continuation"][target]
        assert isinstance(carry, EGMCarry)
        assert carry.value.dtype == expected_values.dtype
        assert carry.marginal_utility.dtype == expected_values.dtype
        assert carry.marginal_utility.shape == carry.value.shape
        assert carry.query_data_for_transport() is None
        np.testing.assert_array_equal(carry.endog_grid, expected_grid)
        np.testing.assert_array_equal(carry.value, expected_values)
        np.testing.assert_array_equal(
            context["next_regime_to_V_arr"][target][..., 0], expected_values.T
        )
        carries[target] = carry
    np.testing.assert_array_equal(
        carries["living"].marginal_utility, [[7.0, 7.0], [7.0, 7.0]]
    )
    np.testing.assert_array_equal(
        carries["done"].marginal_utility, [[3.0, 12.0], [3.0, 12.0]]
    )
    pool: EconFunctionKwargs = frozendict(
        {
            **union_free_params(
                flat_params=context["flat_params"],
                regime_name="parent",
                transition_target_names=kernel.transition_target_names,
            ),
            "period": jnp.int32(0),
            "age": context["ages"].values[0],
            "liquid": jnp.asarray(2.0),
            "z": jnp.asarray(0.5),
        }
    )
    continuation = bind_continuation(
        plan=plan,
        combo_pool=pool,
        next_regime_to_continuation=frozendict(carries),
        dtype=carries["living"].value.dtype,
    )
    assert isinstance(continuation, _BoundContinuation)
    assert continuation.plan is plan
    for target in ("living", "done"):
        assert continuation.next_regime_to_continuation[target] is carries[target]
    _assert_actual_mixed_read(continuation=continuation, pool=pool)


def _assert_canonical_target_identity(*, model: Model) -> None:
    """Distinguish graph laws even when both kernels share one decorator class."""
    living, done = model._regimes["living"], model._regimes["done"]
    assert not living.terminal
    assert done.terminal
    assert not model._graph.laws["living"].terminal
    assert model._graph.laws["done"].terminal
    assert living.active_periods == (1,)
    assert done.active_periods == (1, 2)
    assert set(model.reachability.solution.targets(step=0, source="parent")) == {
        "living",
        "done",
    }
    assert model.reachability.solution.targets(step=1, source="living") == ("done",)
    assert living.solution.state_names == ("liquid", "z")
    assert done.solution.state_names == ("liquid", "z")
    assert living.solution.discrete_state_names == ()
    assert done.solution.discrete_state_names == ()
    assert isinstance(model.user_regimes["living"].solver, GridSearch)
    assert not living.solution.action_names
    assert not done.solution.action_names
    for regime in (living, done):
        kernel = regime.solution.period_kernels[1]
        assert isinstance(kernel, _TerminalCarryPeriodKernel)
        assert kernel.regime_name == regime.name


def _assert_actual_mixed_read(
    *, continuation: _BoundContinuation, pool: EconFunctionKwargs
) -> None:
    """Check both actual readers and their original half-weight continuation fold."""
    for target, expected in (
        ("living", (9.0 / 2.0, 7.0)),
        ("done", (27.0 / 8.0, 15.0 / 2.0)),
    ):
        np.testing.assert_array_equal(continuation.regime_transition_probs[target], 0.5)
        read = continuation.plan.child_reads[target]
        np.testing.assert_array_equal(
            read.euler_state_func(**pool, savings=jnp.asarray(1.5))["next_liquid"],
            1.5,
        )
        np.testing.assert_array_equal(read.resources_func(liquid=jnp.asarray(1.5)), 1.5)
        reader = continuation.child_readers[target]
        for call in (reader, jax.jit(reader)):
            np.testing.assert_array_equal(call(jnp.asarray(1.5)), expected)
    for call in (continuation, jax.jit(continuation)):
        np.testing.assert_array_equal(call(jnp.asarray(1.5)), [63.0 / 16.0, 29.0 / 4.0])


def _parent_utility(*, consumption: ContinuousAction, z: ContinuousState) -> FloatND:
    return jnp.log(consumption) + 0.0 * z


def _resources(liquid: ContinuousState) -> FloatND:
    return liquid


def _savings(*, resources: FloatND, consumption: ContinuousAction) -> FloatND:
    return resources - consumption


def _next_liquid(savings: FloatND) -> ContinuousState:
    return savings


def _identity_liquid(liquid: ContinuousState) -> ContinuousState:
    return liquid


def _zero_utility(*, liquid: ContinuousState, z: ContinuousState) -> FloatND:
    return 0.0 * liquid + 0.0 * z


def _terminal_utility(*, liquid: ContinuousState, z: ContinuousState) -> FloatND:
    return liquid**3 + 0.0 * z


def _half() -> FloatND:
    return jnp.asarray(0.5)


def _model_and_params() -> tuple[Model, UserParams]:
    """Construct a live zero-flow bridge and a terminal with identical value nodes."""
    passive = IrregSpacedGrid(points=np.array([0.0, 1.0]))
    margin = LiquidMargin(
        state="liquid",
        action="consumption",
        resources="resources",
        post_decision_state="savings",
    )
    parent = ConsumptionSavingsRegime(
        liquid=margin,
        states={"z": passive, "liquid": IrregSpacedGrid(points=np.array([2.0, 3.0]))},
        actions={
            "consumption": IrregSpacedGrid(
                points=np.array([0.125, 0.25, 0.5, 1.0, 2.0])
            )
        },
        functions={
            "utility": _parent_utility,
            "resources": _resources,
            "savings": _savings,
        },
        constraints={"borrowing": post_decision_lower_bound(margin=margin, lower=1.0)},
        state_transitions={
            "z": {"living": fixed_transition("z"), "done": fixed_transition("z")},
            "liquid": {"living": _next_liquid, "done": _next_liquid},
        },
        solver=NBEGM(savings_grid=IrregSpacedGrid(points=np.array([1.0, 1.5, 2.0]))),
    )
    child_states = {
        "liquid": IrregSpacedGrid(points=np.array([1.0, 2.0])),
        "z": passive,
    }
    living = Regime(
        states=child_states,
        functions={"utility": _zero_utility},
        state_transitions={"z": fixed_transition("z"), "liquid": _identity_liquid},
        solver=GridSearch(),
    )
    done = Regime(
        states=child_states,
        functions={"utility": _terminal_utility},
        solver=GridSearch(),
    )
    model = Model(
        regimes={"parent": parent, "living": living, "done": done},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        edges={
            "parent": Transition(
                targets={"living": 0, "done": 0},
                law=ByAge(
                    cases={
                        0: {
                            "living": StochasticTransition(func=_half),
                            "done": StochasticTransition(func=_half),
                        }
                    }
                ),
            ),
            "living": {"done": 1},
        },
        regime_id_class=_RegimeId,
        initial_nodes={0: "parent"},
    )
    return model, {
        "parent": {"koopmans_aggregator": {"discount_factor": 1.0}},
        "living": {"koopmans_aggregator": {"discount_factor": 1.0}},
        "done": {},
    }


@categorical(ordered=False)
class _TerminalRegimeId:
    parent: ScalarInt
    done: ScalarInt


def _named_euler_parent() -> ConsumptionSavingsRegime:
    """A parent whose Euler state `liquid` is declared before the passive `z`."""
    margin = LiquidMargin(
        state="liquid",
        action="consumption",
        resources="resources",
        post_decision_state="savings",
    )
    return ConsumptionSavingsRegime(
        liquid=margin,
        states={
            "liquid": IrregSpacedGrid(points=np.array([2.0, 3.0])),
            "z": IrregSpacedGrid(points=np.array([0.0, 1.0])),
        },
        actions={
            "consumption": IrregSpacedGrid(
                points=np.array([0.125, 0.25, 0.5, 1.0, 2.0])
            )
        },
        functions={
            "utility": _parent_utility,
            "resources": _resources,
            "savings": _savings,
        },
        constraints={"borrowing": post_decision_lower_bound(margin=margin, lower=1.0)},
        state_transitions={"liquid": _next_liquid, "z": fixed_transition("z")},
        solver=NBEGM(
            savings_grid=IrregSpacedGrid(points=np.array([1.0, 1.5, 2.0])),
            envelope_arithmetic="ordinary",
        ),
    )


def _child_states(*, passive_first: bool) -> dict[str, IrregSpacedGrid]:
    """The child's `liquid` and passive `z`, `z` declared first or second."""
    liquid = IrregSpacedGrid(points=np.array([1.0, 2.0]))
    passive = IrregSpacedGrid(points=np.array([0.0, 1.0]))
    return (
        {"z": passive, "liquid": liquid}
        if passive_first
        else {"liquid": liquid, "z": passive}
    )


def _terminal_child_model(*, passive_first: bool) -> Model:
    """A parent whose terminal child declares `z` before or after `liquid`."""
    done = Regime(
        states=_child_states(passive_first=passive_first),
        functions={"utility": _terminal_utility},
        solver=GridSearch(),
    )
    return Model(
        regimes={"parent": _named_euler_parent(), "done": done},
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        edges={"parent": {"done": 0}},
        regime_id_class=_TerminalRegimeId,
        initial_nodes={0: "parent"},
    )


def _living_child_model(*, passive_first: bool) -> Model:
    """A parent whose living child declares `z` before or after `liquid`."""
    living = Regime(
        states=_child_states(passive_first=passive_first),
        functions={"utility": _zero_utility},
        state_transitions={"liquid": _identity_liquid, "z": fixed_transition("z")},
        solver=GridSearch(),
    )
    done = Regime(
        states=_child_states(passive_first=False),
        functions={"utility": _terminal_utility},
        solver=GridSearch(),
    )
    return Model(
        regimes={"parent": _named_euler_parent(), "living": living, "done": done},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        edges={"parent": {"living": 0}, "living": {"done": 1}},
        regime_id_class=_RegimeId,
        initial_nodes={0: "parent"},
    )


def _parent_values_and_consumption(
    *, model: Model, params: UserParams, z: tuple[float, float] = (0.0, 1.0)
) -> tuple[np.ndarray, np.ndarray]:
    """The parent's first-period values and simulated consumption at liquid = 2."""
    solution = model.solve(params=params, log_level="off")
    values = np.asarray(solution.values[0]["parent"])
    dtype = values.dtype
    frame = (
        model.simulate(
            params=params,
            solution=solution,
            seed=0,
            log_level="off",
            initial_conditions={
                "age": np.zeros(2, dtype=np.int32),
                "regime_id": np.full(
                    2, model.regime_names_to_ids["parent"], dtype=np.int32
                ),
                "liquid": np.full(2, 2.0, dtype=dtype),
                "z": np.array(z, dtype=dtype),
            },
        )
        .to_dataframe()
        .reset_index()
    )
    first = frame.loc[frame["period"] == 0].sort_values("agent_id")
    return values, first["consumption"].to_numpy(dtype=dtype)


def test_a_terminal_child_reads_the_parents_euler_state_by_name() -> None:
    """The order of the child's continuous states does not change the solution.

    The child's `liquid` carries the parent's Euler equation in both declaration
    orders. Before, a child that declared the passive `z` first had `z` read as
    the Euler state, which changed the parent's value at liquid = 2 from
    4.745649577850099 to 3.8068528194400547.
    """
    params: UserParams = {
        "parent": {"koopmans_aggregator": {"discount_factor": 1.0}},
        "done": {},
    }
    values, consumption = zip(
        *(
            _parent_values_and_consumption(
                model=_terminal_child_model(passive_first=passive_first),
                params=params,
            )
            for passive_first in (False, True)
        ),
        strict=True,
    )
    expected = np.repeat([4.745649577850099, 8.0], 2).reshape(2, 2, 1)
    np.testing.assert_allclose(
        values[0], expected, rtol=64 * np.finfo(values[0].dtype).eps, atol=0
    )
    np.testing.assert_array_equal(values[1], values[0])
    np.testing.assert_array_equal(consumption[1], consumption[0])


def test_a_living_child_reads_the_parents_euler_state_by_name() -> None:
    """The order of a living child's continuous states does not change the solution.

    The living child is solved by grid search and carries `liquid` to a terminal
    regime. Before, a living child that declared the passive `z` first had `z` read
    as the Euler state, which changed the parent's value at liquid = 2 from
    5.054089850944687 to 3.8068528194400547.
    """
    params: UserParams = {
        "parent": {"koopmans_aggregator": {"discount_factor": 1.0}},
        "living": {"koopmans_aggregator": {"discount_factor": 1.0}},
        "done": {},
    }
    values, consumption = zip(
        *(
            _parent_values_and_consumption(
                model=_living_child_model(passive_first=passive_first),
                params=params,
            )
            for passive_first in (False, True)
        ),
        strict=True,
    )
    expected = np.repeat([5.054089850944687, 8.0], 2).reshape(2, 2, 1)
    np.testing.assert_allclose(
        values[0], expected, rtol=64 * np.finfo(values[0].dtype).eps, atol=0
    )
    np.testing.assert_array_equal(values[1], values[0])
    np.testing.assert_array_equal(consumption[1], consumption[0])


def _reciprocal_utility(
    *, consumption: ContinuousAction, z: ContinuousState
) -> FloatND:
    return -1.0 / consumption + 0.0 * z


def _bequest(*, liquid: ContinuousState, z: ContinuousState) -> FloatND:
    return liquid + 0.0 * z


def _configured_nb(*, floor: float, passive_first: bool) -> ConsumptionSavingsRegime:
    margin = LiquidMargin(
        state="liquid",
        action="consumption",
        resources="resources",
        post_decision_state="savings",
    )
    liquid = IrregSpacedGrid(points=np.array([floor + 1.0, floor + 2.0]))
    z = IrregSpacedGrid(points=np.array([1.0, 2.0]))
    return ConsumptionSavingsRegime(
        liquid=margin,
        states={"z": z, "liquid": liquid}
        if passive_first
        else {"liquid": liquid, "z": z},
        actions={
            "consumption": IrregSpacedGrid(
                points=np.array([0.125, 0.25, 0.5, 1.0, 2.0])
            )
        },
        functions={
            "utility": _reciprocal_utility,
            "resources": _resources,
            "savings": _savings,
        },
        constraints={
            "borrowing": post_decision_lower_bound(margin=margin, lower=floor)
        },
        state_transitions={"liquid": _next_liquid, "z": fixed_transition("z")},
        solver=NBEGM(
            savings_grid=IrregSpacedGrid(points=np.array([floor, floor + 1.0])),
            envelope_arithmetic="ordinary",
        ),
    )


@pytest.mark.parametrize("passive_first", [False, True])
def test_parent_reads_nb_child_at_savings(*, passive_first: bool) -> None:
    """The child configures liquid even when its first continuous state is z."""
    done = Regime(
        states={
            "liquid": IrregSpacedGrid(points=np.array([0.0, 1.0])),
            "z": IrregSpacedGrid(points=np.array([1.0, 2.0])),
        },
        functions={"utility": _bequest},
        solver=GridSearch(),
    )
    model = Model(
        regimes={
            "parent": _configured_nb(floor=1.0, passive_first=False),
            "living": _configured_nb(floor=0.0, passive_first=passive_first),
            "done": done,
        },
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        edges={"parent": {"living": 0}, "living": {"done": 1}},
        regime_id_class=_RegimeId,
        initial_nodes={0: "parent"},
    )
    params: UserParams = {
        "parent": {"koopmans_aggregator": {"discount_factor": 1.0 / 16}},
        "living": {"koopmans_aggregator": {"discount_factor": 1.0 / 16}},
        "done": {},
    }
    values, consumption = _parent_values_and_consumption(
        model=model, params=params, z=(1.0, 2.0)
    )
    # At c <= 2 the marginal cost of saving is at least 1/4. The discounted
    # marginal gain is at most 1/16 in either period. The child saves zero
    # and has W(x) = -1/x. The parent saves one and must read W(1) even at z=2.
    np.testing.assert_array_equal(consumption, np.ones(2))
    expected = np.array([[-17.0, -17.0], [-9.0, -9.0]]) / 16
    np.testing.assert_array_equal(values, expected[..., None])
