"""The order in which a model's declaration mappings are written changes nothing.

A mapping carries names and no order. Writing a model's `regimes` or `shocks`,
the `shocks` of a `ShockGroup`, or a regime's `states`, `state_transitions`,
`actions` or collective `utilities`, with the keys in another order yields the
same value functions and the same simulated panel, once both are aligned by
name: a value array may order its axes by declaration, but every axis keeps its
name and coordinates and every row its labels. The `regime_name` column lists
its categories in the order of the regime ids, and the member roles are numbered
by regime id, then by each regime's member order.
"""

import inspect
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from _lcm.egm.validation import _declared_transition_variants
from _lcm.engine import StateActionSpace
from _lcm.entry_validation import fail_if_arguments_mistyped
from _lcm.params.processing import _edge_slot_hints
from _lcm.regime_building.broadcast import _merge_one_slot
from _lcm.regime_building.conditional_actions import _condition_errors
from _lcm.regime_building.invariant_blocking import _request_failures
from _lcm.regime_building.invariant_components import (
    fail_if_invariant_blocking_is_unsafe,
)
from _lcm.regime_building.processing import _route_target_regime_names
from _lcm.simulation import transitions
from _lcm.solution.nbegm import _discrete_actions_of
from _lcm.time_validation import _declarations
from _lcm.typing import EconFunctionArg
from _lcm.utils.containers import in_message_order
from lcm import (
    AgeGrid,
    CollectiveUtility,
    ConditionalAction,
    DiscreteGrid,
    ExecutionConfig,
    InitialNodes,
    JointTransition,
    LinSpacedGrid,
    Model,
    Phased,
    Regime,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm.exceptions import ExecutionPlanningError, ModelInitializationError
from lcm.persistence import load_solution, save_solution
from lcm.shocks import Discrete, GaussHermite, Normal, Product, ShockGroup
from lcm.solver_api import SolutionResult
from lcm.solvers import FactoredGridSearch, GridSearch, Solver
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    IntND,
    ScalarInt,
    UserParams,
)
from tests.collective_fixtures import (
    make_couple_initial_conditions,
    make_two_member_model,
)
from tests.test_models import many_actions, stochastic
from tests.test_models.permuted_declarations import (
    KeyOrder,
    build_permuted,
    build_with_engine_regime_order,
    reversed_order,
    rotated_order,
)

type _InitialConditions = dict[str, FloatND | IntND]

_SEED = 11


@categorical(ordered=False)
class _ShockRegimeId:
    alive: ScalarInt
    dead: ScalarInt


@categorical(ordered=True)
class _Windfall:
    none: ScalarInt
    some: ScalarInt


def _log_utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _bequest(wealth: ContinuousState) -> FloatND:
    return jnp.sqrt(wealth)


def _next_wealth(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    income: FloatND,
    bonus: FloatND,
    excess_return: FloatND,
    windfall: IntND,
) -> ContinuousState:
    return (
        (1.03 + excess_return) * (wealth - consumption)
        + jnp.exp(income)
        + bonus
        + windfall
    )


def _affordable(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
    return consumption <= wealth


def _three_shocks_model() -> Model:
    """One deciding regime reading three shock groups, one of them correlated."""
    wealth = LinSpacedGrid(start=1.0, stop=20.0, n_points=10, off_grid="extrapolate")
    return Model(
        regimes={
            "alive": Regime(
                states={"wealth": wealth},
                state_transitions={"wealth": _next_wealth},
                actions={
                    "consumption": LinSpacedGrid(start=0.5, stop=10.0, n_points=15)
                },
                functions={"utility": _log_utility},
                constraints={"affordable": _affordable},
                shocks=("windfall_risk", "return_risk", "income_risk"),
            ),
            "dead": Regime(states={"wealth": wealth}, functions={"utility": _bequest}),
        },
        shocks={
            "income_risk": ShockGroup(
                shocks={
                    "income": Normal(mu=0.0, sigma=0.2),
                    "bonus": Normal(mu=0.0, sigma=0.1),
                },
                order=("income", "bonus"),
                correlation=((1.0, 0.4), (0.4, 1.0)),
                nodes=Product(income=GaussHermite(n=3), bonus=GaussHermite(n=5)),
            ),
            "return_risk": ShockGroup(
                shocks={"excess_return": Normal(mu=0.0, sigma=0.05)},
                nodes=Product(excess_return=GaussHermite(n=3)),
            ),
            "windfall_risk": ShockGroup(
                shocks={"windfall": Discrete(categories=_Windfall, probs=(0.8, 0.2))}
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_ShockRegimeId,
        initial_nodes={0: "alive"},
        edges={"alive": {"alive": (0, 1), "dead": 2}},
    )


def test_current_shock_axes_follow_the_regime_then_each_group() -> None:
    """Group and column declarations fix the solve and replay layout."""
    model = build_permuted(factory=_three_shocks_model, order=reversed_order)
    regime = model._regimes["alive"]
    plan = regime.solution.current_iid_plans[0]
    draw = regime.simulation.current_iid_draw_plan
    assert plan is not None
    assert draw is not None
    groups = tuple(name for name, _, _ in plan.bindings)
    assert groups == model.user_regimes["alive"].shocks
    expected = ("windfall", "excess_return", "income", "bonus")
    assert plan.physical_names == frozenset(expected)
    assert draw.physical_names == expected


def _many_actions_model() -> Model:
    return many_actions.get_model(typed=True, type_at_model_level=True)


def _stochastic_model() -> Model:
    return stochastic.build_model(n_periods=3)


def _collective_model() -> Model:
    return make_two_member_model()[0]


@categorical(ordered=False)
class _TwoCouplesRegimeId:
    couple_fm: ScalarInt
    couple_mf: ScalarInt


@categorical(ordered=True)
class _Work:
    leisure: ScalarInt
    work: ScalarInt


def _likes_work(work: DiscreteAction) -> FloatND:
    return 2.0 * work


def _likes_leisure(work: DiscreteAction) -> FloatND:
    return 1.0 - work


def _couple(tie_order: tuple[str, str]) -> Regime:
    return Regime(
        actions={"work": DiscreteGrid(category_class=_Work)},
        functions={
            "utility": CollectiveUtility(
                utilities={"m": _likes_leisure, "f": _likes_work}, tie_order=tie_order
            )
        },
    )


def _mixed_member_orders_model() -> Model:
    """Two collective regimes naming their members in opposite orders."""
    return Model(
        regimes={
            "couple_fm": _couple(("f", "m")),
            "couple_mf": _couple(("m", "f")),
        },
        n_periods=1,
        regime_id_class=_TwoCouplesRegimeId,
        initial_nodes=InitialNodes(by_period={0: ("couple_fm", "couple_mf")}),
        edges={},
    )


def _mixed_member_orders_start(model: Model) -> _InitialConditions:
    ids = model.regime_names_to_ids
    return {
        "period": jnp.zeros(4, dtype=jnp.int32),
        "regime_id": jnp.asarray(
            [ids["couple_mf"], ids["couple_fm"], ids["couple_mf"], ids["couple_fm"]],
            dtype=jnp.int32,
        ),
    }


def _many_actions_start(model: Model) -> _InitialConditions:
    return {
        "wealth": jnp.asarray([2.0, 5.0, 8.0]),
        "pref_type": jnp.asarray([0, 1, 2], dtype=jnp.int32),
        "age": jnp.zeros(3),
        "regime_id": jnp.full(3, model.regime_names_to_ids["working"], jnp.int32),
    }


def _stochastic_start(model: Model) -> _InitialConditions:
    return {
        "health": jnp.asarray([1, 1, 0, 0], dtype=jnp.int32),
        "partner": jnp.asarray([0, 1, 0, 1], dtype=jnp.int32),
        "wealth": jnp.asarray([10.0, 50.0, 30.0, 80.0]),
        "age": jnp.full(4, 40.0),
        "regime_id": jnp.full(4, model.regime_names_to_ids["working_life"], jnp.int32),
    }


def _three_shocks_start(model: Model) -> _InitialConditions:
    return {
        "wealth": jnp.asarray([2.0, 6.0, 12.0, 18.0]),
        "age": jnp.zeros(4),
        "regime_id": jnp.full(4, model.regime_names_to_ids["alive"], jnp.int32),
    }


def _collective_start(model: Model) -> _InitialConditions:  # noqa: ARG001
    return make_couple_initial_conditions(n_agents=4)


@dataclass(frozen=True, kw_only=True)
class _Case:
    factory: Callable[[], Model]
    params: UserParams
    initial_conditions: Callable[[Model], _InitialConditions]


_CASES = {
    "two_states_two_actions": _Case(
        factory=_many_actions_model,
        params=many_actions.get_params(typed=True),
        initial_conditions=_many_actions_start,
    ),
    "three_regimes": _Case(
        factory=_stochastic_model,
        params=stochastic.get_params(n_periods=3),
        initial_conditions=_stochastic_start,
    ),
    "three_shock_groups": _Case(
        factory=_three_shocks_model,
        params={"discount_factor": 0.95},
        initial_conditions=_three_shocks_start,
    ),
    "collective": _Case(
        factory=_collective_model,
        params=make_two_member_model()[1],
        initial_conditions=_collective_start,
    ),
    "collective_mixed_member_orders": _Case(
        factory=_mixed_member_orders_model,
        params={},
        initial_conditions=_mixed_member_orders_start,
    ),
}


@pytest.mark.parametrize("order", [reversed_order, rotated_order])
@pytest.mark.parametrize("case_name", list(_CASES))
def test_declaration_order_changes_no_value_and_no_simulated_path(
    *, case_name: str, order: KeyOrder
) -> None:
    """Values and the simulated panel agree by name under reordered declarations."""
    case = _CASES[case_name]
    declared = case.factory()
    reordered = build_permuted(factory=case.factory, order=order)

    expected = declared.solve(params=case.params, log_level="off")
    got = reordered.solve(params=case.params, log_level="off")
    assert {step: set(regimes) for step, regimes in got.values.items()} == {
        step: set(regimes) for step, regimes in expected.values.items()
    }
    for step, regimes in expected.values.items():
        for regime in regimes:
            want = expected.value_array(step=step, regime=regime)
            have = got.value_array(step=step, regime=regime)
            assert set(have.dims) == set(want.dims)
            have = have.transpose(*want.dims)
            for dim in want.dims:
                np.testing.assert_array_equal(
                    have.coords[dim].to_numpy(), want.coords[dim].to_numpy()
                )
            _assert_agrees(
                got=have.to_numpy(),
                expected=want.to_numpy(),
                context=f"V at step {step}, regime {regime}",
            )

    expected_panel = _panel(model=declared, case=case, solution=expected)
    got_panel = _panel(model=reordered, case=case, solution=got)
    assert set(got_panel.columns) == set(expected_panel.columns)
    got_panel = got_panel.loc[expected_panel.index, expected_panel.columns]
    for column in expected_panel.columns:
        if pd.api.types.is_float_dtype(expected_panel[column]):
            _assert_agrees(
                got=got_panel[column].to_numpy(),
                expected=expected_panel[column].to_numpy(),
                context=column,
            )
        else:
            pd.testing.assert_series_equal(got_panel[column], expected_panel[column])


def _panel(
    *,
    model: Model,
    case: _Case,
    solution: SolutionResult,
) -> pd.DataFrame:
    return (
        model.simulate(
            params=case.params,
            initial_conditions=case.initial_conditions(model),
            solution=solution,
            seed=_SEED,
            log_level="off",
        )
        .to_dataframe()
        .set_index(["agent_id", "period"])
    )


def _assert_agrees(*, got: np.ndarray, expected: np.ndarray, context: str) -> None:
    np.testing.assert_array_equal(got, expected, err_msg=context)


def _value_layout(model: Model) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """Each regime's state and action axes, in the order its arrays lay them out."""
    return {
        name: (regime.solution.state_names, regime.solution.action_names)
        for name, regime in model._regimes.items()
    }


@pytest.mark.parametrize("order", [reversed_order, rotated_order])
@pytest.mark.parametrize("case_name", list(_CASES))
def test_model_fingerprint_moves_only_with_the_array_layout(
    *, case_name: str, order: KeyOrder
) -> None:
    """Written order reaches the model fingerprint only through the axis layout.

    A value array lays out its state axes, and a program its action axes, in
    declaration order within each group, and a stored solution is read by those
    positions; the fingerprint binds that layout through the regime's named axis
    tuples. Any other reordering of a declaration mapping leaves it unchanged.
    """
    case = _CASES[case_name]
    declared = case.factory()
    reordered = build_permuted(factory=case.factory, order=order)

    same_layout = _value_layout(reordered) == _value_layout(declared)
    same_fingerprint = (
        reordered._model_structure_fingerprint == declared._model_structure_fingerprint
    )
    assert same_fingerprint == same_layout


def test_reordering_only_the_regimes_keeps_the_model_fingerprint() -> None:
    """The written order of `regimes` alone does not change the model fingerprint."""
    regime_names = frozenset(_stochastic_model().user_regimes)

    def regimes_reversed(names: tuple[str, ...]) -> tuple[str, ...]:
        return names[::-1] if frozenset(names) == regime_names else names

    declared = _stochastic_model()
    reordered = build_permuted(factory=_stochastic_model, order=regimes_reversed)
    assert _value_layout(reordered) == _value_layout(declared)

    assert (
        reordered._model_structure_fingerprint == declared._model_structure_fingerprint
    )


def test_model_stores_its_regimes_in_the_order_of_the_regime_ids() -> None:
    """`Model` puts `regimes` in the field order of `regime_id_class`."""
    regime_names = frozenset(_stochastic_model().user_regimes)

    def regimes_reversed(names: tuple[str, ...]) -> tuple[str, ...]:
        return names[::-1] if frozenset(names) == regime_names else names

    reordered = build_permuted(factory=_stochastic_model, order=regimes_reversed)
    ids = reordered.regime_names_to_ids
    declared = tuple(sorted(ids, key=ids.__getitem__))
    assert tuple(reordered.user_regimes) == declared
    assert tuple(reordered._regimes) == declared


@pytest.mark.parametrize("order", [reversed_order, rotated_order])
@pytest.mark.parametrize("case_name", list(_CASES))
def test_engine_takes_no_position_from_the_regimes_mapping(
    *, case_name: str, order: KeyOrder
) -> None:
    """The engine gives the same model whatever order its regimes mapping is in.

    `Model` hands the engine its regimes in the order of the regime ids. Here
    the engine receives them in another order, which must change no bit of a
    value function, of the simulated panel or of a fingerprint, and no key
    order the user sees.
    """
    case = _CASES[case_name]
    declared = case.factory()
    reordered = build_with_engine_regime_order(factory=case.factory, order=order)
    assert tuple(reordered._regimes) != tuple(declared._regimes)

    assert _value_layout(reordered) == _value_layout(declared)
    assert reordered._declaration_fingerprint == declared._declaration_fingerprint
    assert (
        reordered._model_structure_fingerprint == declared._model_structure_fingerprint
    )
    assert reordered.get_params_template() == declared.get_params_template()

    expected = declared.solve(params=case.params, log_level="off")
    got = reordered.solve(params=case.params, log_level="off")
    assert got.metadata.model_fingerprint == expected.metadata.model_fingerprint
    assert got.metadata.params_fingerprint == expected.metadata.params_fingerprint
    assert got.metadata.regime_names == expected.metadata.regime_names
    assert {step: set(regimes) for step, regimes in got.values.items()} == {
        step: set(regimes) for step, regimes in expected.values.items()
    }
    for step, regimes in expected.values.items():
        for regime in regimes:
            want = expected.value_array(step=step, regime=regime)
            have = got.value_array(step=step, regime=regime)
            assert have.dims == want.dims
            _assert_agrees(
                got=have.to_numpy(),
                expected=want.to_numpy(),
                context=f"V at step {step}, regime {regime}",
            )

    pd.testing.assert_frame_equal(
        _panel(model=reordered, case=case, solution=got),
        _panel(model=declared, case=case, solution=expected),
    )


@pytest.mark.parametrize("order", [reversed_order, rotated_order])
def test_role_codes_follow_the_regime_ids(order: KeyOrder) -> None:
    """Roles are numbered by regime id, then by each regime's member order.

    `couple_fm` (id 0) names `("f", "m")` and `couple_mf` (id 1) `("m", "f")`,
    so writing `couple_mf` first must not hand `m` the first code, neither in the
    vocabulary nor in the simulated role column.
    """
    case = _CASES["collective_mixed_member_orders"]
    declared = case.factory()
    reordered = build_permuted(factory=case.factory, order=order)

    assert dict(declared.member_names_to_ids) == {"f": 0, "m": 1}
    assert dict(reordered.member_names_to_ids) == {"f": 0, "m": 1}

    roles = [
        model.simulate(
            params=case.params,
            initial_conditions=case.initial_conditions(model),
            solution=model.solve(params=case.params, log_level="off"),
            seed=_SEED,
            log_level="off",
        )
        .to_dataframe()
        .set_index(["agent_id", "period"])["own_member"]
        .sort_index()
        for model in (declared, reordered)
    ]
    assert list(roles[0].cat.categories) == ["f", "m"]
    pd.testing.assert_series_equal(roles[1], roles[0])


@pytest.mark.parametrize("saver_is_declared", [True, False])
def test_a_saved_solution_loads_in_a_model_with_reordered_regimes(
    *, tmp_path: Path, saver_is_declared: bool
) -> None:
    """A stored solution names its regimes by id and fits either written order.

    The archive lists the regimes in the order of their ids, so a model whose
    `regimes` are written in another order, and that has the same fingerprint,
    accepts it, and simulating from it gives the saver's panel.
    """
    regime_names = frozenset(_stochastic_model().user_regimes)

    def regimes_reversed(names: tuple[str, ...]) -> tuple[str, ...]:
        return names[::-1] if frozenset(names) == regime_names else names

    declared = _stochastic_model()
    reordered = build_permuted(factory=_stochastic_model, order=regimes_reversed)
    saver, loader = (
        (declared, reordered) if saver_is_declared else (reordered, declared)
    )
    case = _CASES["three_regimes"]
    solution = saver.solve(params=case.params, log_level="off")
    path = tmp_path / "solution.lcm"
    save_solution(solution=solution, path=path)
    loaded = load_solution(path=path)

    ids = loader.regime_names_to_ids
    assert loaded.metadata.regime_names == tuple(sorted(ids, key=ids.__getitem__))
    expected = _panel(model=saver, case=case, solution=solution)
    got = _panel(model=loader, case=case, solution=loaded)
    pd.testing.assert_frame_equal(got.loc[expected.index, expected.columns], expected)


@categorical(ordered=False)
class _JointRegimeId:
    source: ScalarInt
    target: ScalarInt


def _alpha_output(alpha: FloatND) -> ContinuousState:
    return alpha


def _beta_output(beta: FloatND) -> ContinuousState:
    return beta


def _gamma_output(gamma: FloatND) -> ContinuousState:
    return gamma


def _alpha_probabilities() -> FloatND:
    return jnp.asarray([0.3725, 0.6275])


def _beta_probabilities() -> FloatND:
    return jnp.asarray([0.211, 0.2907, 0.4983])


def _gamma_probabilities() -> FloatND:
    return jnp.asarray([0.5909, 0.1092, 0.077, 0.2229])


def _joint_target_utility(
    *, g: ContinuousState, a: ContinuousState, b: ContinuousState
) -> FloatND:
    return jnp.log1p(g) + jnp.sqrt(1.0 + a) + jnp.exp(0.1 * b)


def _joint_source_utility() -> FloatND:
    return jnp.asarray(0.0)


def _three_joint_kernels_model() -> Model:
    """One source whose three joint kernels each set one state of the target."""
    return Model(
        regimes={
            "source": Regime(
                functions={"utility": _joint_source_utility},
                joint_transitions={
                    "target": {
                        "alpha": JointTransition(
                            support_size=2,
                            support=jnp.arange(2, dtype=float),
                            probabilities=_alpha_probabilities,
                            outputs={"a": _alpha_output},
                        ),
                        "beta": JointTransition(
                            support_size=3,
                            support=jnp.arange(3, dtype=float),
                            probabilities=_beta_probabilities,
                            outputs={"b": _beta_output},
                        ),
                        "gamma": JointTransition(
                            support_size=4,
                            support=jnp.arange(4, dtype=float),
                            probabilities=_gamma_probabilities,
                            outputs={"g": _gamma_output},
                        ),
                    }
                },
            ),
            "target": Regime(
                states={
                    "g": LinSpacedGrid(start=0.0, stop=3.0, n_points=4),
                    "a": LinSpacedGrid(start=0.0, stop=1.0, n_points=2),
                    "b": LinSpacedGrid(start=0.0, stop=2.0, n_points=3),
                },
                functions={"utility": _joint_target_utility},
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_JointRegimeId,
        initial_nodes={0: "source"},
        edges={"source": {"target": 0}},
    )


def test_written_order_of_joint_kernels_changes_no_bit() -> None:
    """Two models differing only in how `joint_transitions` is written agree exactly.

    Each kernel's draw is an axis of the continuation; the axes are ordered by the
    target's state layout, so the written order of the kernels reaches no sum.
    """
    kernel_names = frozenset({"alpha", "beta", "gamma"})

    def kernels_reversed(names: tuple[str, ...]) -> tuple[str, ...]:
        return names[::-1] if frozenset(names) == kernel_names else names

    declared = _three_joint_kernels_model()
    reordered = build_permuted(
        factory=_three_joint_kernels_model, order=kernels_reversed
    )
    for model in (declared, reordered):
        source = model._regimes["source"]
        for phase in (source.solution, source.simulation):
            plan = phase.transition_plans["target"]
            assert plan.output_order == ("g", "a", "b")
    assert (
        set(reordered.user_regimes["source"].joint_transitions["target"])
        == kernel_names
    )
    params = {"source": {"koopmans_aggregator": {"discount_factor": 0.95}}}

    expected = declared.solve(params=params, log_level="off")
    got = reordered.solve(params=params, log_level="off")
    for step, regimes in expected.values.items():
        for regime in regimes:
            np.testing.assert_array_equal(
                got.value_array(step=step, regime=regime).to_numpy(),
                expected.value_array(step=step, regime=regime).to_numpy(),
                err_msg=f"V at step {step}, regime {regime}",
            )


@categorical(ordered=True)
class _AlphaLevel:
    low: ScalarInt
    high: ScalarInt


@categorical(ordered=True)
class _BetaLevel:
    low: ScalarInt
    middle: ScalarInt
    high: ScalarInt


@categorical(ordered=True)
class _GammaLevel:
    first: ScalarInt
    second: ScalarInt
    third: ScalarInt
    fourth: ScalarInt


def _markov_target_utility(
    *, g: DiscreteState, a: DiscreteState, b: DiscreteState
) -> FloatND:
    return jnp.log1p(g) + jnp.sqrt(1.0 + a) + jnp.exp(0.1 * b)


def _three_markov_laws_model(*, law_order: tuple[str, ...]) -> Model:
    """One source whose three Markov laws, written in `law_order`, feed the target."""
    laws = {
        "a": StochasticTransition(func=_alpha_probabilities),
        "b": StochasticTransition(func=_beta_probabilities),
        "g": StochasticTransition(func=_gamma_probabilities),
    }
    return Model(
        regimes={
            "source": Regime(
                functions={"utility": _joint_source_utility},
                state_transitions={name: laws[name] for name in law_order},
            ),
            "target": Regime(
                states={
                    "g": DiscreteGrid(category_class=_GammaLevel),
                    "a": DiscreteGrid(category_class=_AlphaLevel),
                    "b": DiscreteGrid(category_class=_BetaLevel),
                },
                functions={"utility": _markov_target_utility},
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_JointRegimeId,
        initial_nodes={0: "source"},
        edges={"source": {"target": 0}},
    )


def test_draw_addresses_follow_the_target_lottery_axes() -> None:
    """Replay binds named draws by the lottery plan even for permuted laws."""
    model = _three_markov_laws_model(law_order=("b", "g", "a"))
    plan = model._regimes["source"].simulation.transition_plans["target"]
    assert plan.lottery_order == ("next_g", "next_a", "next_b")
    with patch.object(
        transitions,
        "transition_random_addresses",
        wraps=transitions.transition_random_addresses,
    ) as addresses:
        model.simulate(
            params={"source": {"koopmans_aggregator": {"discount_factor": 0.95}}},
            initial_conditions={
                "age": jnp.array([0]),
                "regime_id": jnp.array([_JointRegimeId.source]),
            },
            seed=23,
            log_level="off",
        )
    assert addresses.call_count
    for call in addresses.call_args_list:
        assert call.kwargs["names"] == (
            "target__next_g",
            "target__next_a",
            "target__next_b",
        )


def test_written_order_of_markov_laws_changes_no_bit() -> None:
    """Two models differing only in how `state_transitions` is written agree exactly.

    Each law's draw is an axis of the continuation; the axes are ordered by the
    target's state layout, so the written order of the laws reaches no sum.
    """
    params = {"source": {"koopmans_aggregator": {"discount_factor": 0.95}}}
    expected = _three_markov_laws_model(law_order=("a", "b", "g")).solve(
        params=params, log_level="off"
    )
    for law_order in (("g", "b", "a"), ("b", "g", "a")):
        got = _three_markov_laws_model(law_order=law_order).solve(
            params=params, log_level="off"
        )
        for step, regimes in expected.values.items():
            for regime in regimes:
                np.testing.assert_array_equal(
                    got.value_array(step=step, regime=regime).to_numpy(),
                    expected.value_array(step=step, regime=regime).to_numpy(),
                    err_msg=f"{law_order}: V at step {step}, regime {regime}",
                )


def test_nbegm_branch_actions_follow_the_variable_order() -> None:
    """NB-EGM lists its discrete actions in the space's variable order, not by key."""
    space = StateActionSpace(
        states=frozendict({"wealth": jnp.linspace(0.0, 1.0, 3)}),
        discrete_actions=frozendict(
            {
                "work": jnp.arange(2, dtype=jnp.int32),
                "retire": jnp.arange(3, dtype=jnp.int32),
            }
        ),
        continuous_actions=frozendict({}),
        state_and_discrete_action_names=("wealth", "retire", "work"),
    )
    assert space.action_names == ("retire", "work")
    assert space.actions_grid_shapes == (3, 2)
    assert _discrete_actions_of(space=space) == (
        ("retire", (0, 1, 2)),
        ("work", (0, 1)),
    )


def test_granular_probability_cells_follow_regime_ids() -> None:
    """A missing middle cell does not reorder the two declared destinations."""

    def probability(*_args: EconFunctionArg, **_kwargs: EconFunctionArg) -> FloatND:
        return jnp.asarray(0.5)

    assert _route_target_regime_names(
        regime_names_to_ids=frozendict(
            {"a": jnp.asarray(2), "b": jnp.asarray(1), "z": jnp.asarray(0)}
        ),
        next_regime_cells=frozendict({"a": probability, "z": probability}),
    ) == ("z", "a")


def test_message_order_is_total_over_mixed_key_types() -> None:
    """Names of several types are listed in one order, whatever order they come in."""
    assert in_message_order(("b", 2, (1,), "a")) == (2, "a", "b", (1,))
    assert in_message_order(frozendict({(1,): 0, "a": 0, 2: 0, "b": 0})) == (
        2,
        "a",
        "b",
        (1,),
    )


def _takes_late_then_early(*, late: dict[str, int], early: dict[str, int]) -> None:
    del late, early


def _takes_early_then_late(*, early: dict[str, int], late: dict[str, int]) -> None:
    del early, late


def _mistyped_arguments_message(function: Callable[..., None]) -> str:
    with pytest.raises(TypeError) as raised:
        fail_if_arguments_mistyped(
            signature=inspect.signature(function),
            label="f",
            error=TypeError,
            arguments=frozendict({"early": {"k": "x"}, "late": {"k": "y"}}),
        )
    return str(raised.value)


def test_mistyped_argument_messages_do_not_follow_the_signature_order() -> None:
    """Two wrong arguments are reported in one order for either signature."""
    assert _mistyped_arguments_message(
        _takes_late_then_early
    ) == _mistyped_arguments_message(_takes_early_then_late)


def _idle() -> FloatND:
    return jnp.asarray(0.0)


def _always_feasible() -> BoolND:
    return jnp.ones((), dtype=bool)


def _likes_a(a: ContinuousState) -> FloatND:
    return a


def _plain_next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _pension_from_wealth(wealth: ContinuousState) -> ContinuousState:
    return wealth


def _per_target_variants(order: tuple[str, ...]) -> tuple[str, ...]:
    laws = {"early": _plain_next_wealth, "late": _pension_from_wealth}
    return tuple(
        f"{getattr(func, '__name__', '')}{label}"
        for label, func in _declared_transition_variants(
            value=frozendict({name: laws[name] for name in order})
        )
    )


def _edge_hints(order: tuple[str, ...]) -> tuple[str, ...]:
    return _edge_slot_hints(
        unknown=frozenset({"work__utility__wage"}),
        template_flat=frozendict(
            {f"edges__work__{target}__wage": "float" for target in order}
        ),
    )


def _mask_errors(order: tuple[str, ...]) -> tuple[str, ...]:
    return _merge_one_slot(
        slot_name="functions",
        regime_name="work",
        regime_slot=frozendict(dict.fromkeys(order)),
        model_slot=frozendict(),
    )


def _conditional_action_errors(order: tuple[str, ...]) -> tuple[str, ...]:
    return _condition_errors(
        regime_name="work",
        action_name="hours",
        action=ConditionalAction(
            grid=LinSpacedGrid(start=0.0, stop=40.0, n_points=5),
            active_when=dict.fromkeys(order, 1),
            inactive_value=0.0,
        ),
        discrete=frozendict(),
    )


def _blocking_request_failures(order: tuple[str, ...]) -> tuple[str, ...]:
    return _request_failures(
        user_regimes=frozendict(),
        block_widths=frozendict(dict.fromkeys(order, 2)),
        sharded_states=frozenset(),
    )


def _unsafe_blocking_message(order: tuple[str, ...]) -> tuple[str, ...]:
    with pytest.raises(ExecutionPlanningError) as raised:
        fail_if_invariant_blocking_is_unsafe(
            components=frozendict(),
            block_widths=frozendict(dict.fromkeys(order, 2)),
            phase="solve",
        )
    return (str(raised.value),)


def _walked_declarations(order: tuple[str, ...]) -> tuple[str, ...]:
    laws = {"early": _plain_next_wealth, "late": _pension_from_wealth}
    return tuple(
        getattr(declaration, "__name__", "")
        for declaration in _declarations(
            frozendict({name: laws[name] for name in order})
        )
    )


def _phase_variant_constraint_errors(order: tuple[str, ...]) -> tuple[str, ...]:
    with pytest.raises(ModelInitializationError) as raised:
        Regime(
            constraints=dict.fromkeys(
                order, Phased(solve=_always_feasible, simulate=_always_feasible)
            ),
            functions={"utility": _idle},
        )
    return (str(raised.value),)


def _phase_variant_state_errors(order: tuple[str, ...]) -> tuple[str, ...]:
    solve = LinSpacedGrid(start=0.5, stop=10.0, n_points=5)
    simulate = LinSpacedGrid(start=0.5, stop=10.0, n_points=7)
    with pytest.raises(ModelInitializationError) as raised:
        Regime(
            states=dict.fromkeys(order, Phased(solve=solve, simulate=simulate)),
            functions={"utility": _idle},
        )
    return (str(raised.value),)


@categorical(ordered=False)
class _WorkerRegimeId:
    early: ScalarInt
    late: ScalarInt
    dead: ScalarInt


def _defective_model_message(*, defect: str, order: tuple[str, ...]) -> tuple[str, ...]:
    """Build a model whose two working regimes share one defect; return the refusal."""
    wealth = LinSpacedGrid(start=1.0, stop=20.0, n_points=5)
    worker = Regime(
        states={"wealth": wealth},
        state_transitions={
            "wealth": _plain_next_wealth,
            **({"pension": _pension_from_wealth} if defect == "stray law" else {}),
        },
        actions={"consumption": LinSpacedGrid(start=0.5, stop=10.0, n_points=5)},
        functions={
            "utility": _log_utility,
            **({"idle": _idle} if defect == "unused function" else {}),
        },
        constraints={"affordable": _affordable},
    )
    regimes = {
        "early": worker,
        "late": worker,
        "dead": Regime(states={"wealth": wealth}, functions={"utility": _bequest}),
    }
    with pytest.raises(ModelInitializationError) as raised:
        Model(
            regimes={name: regimes[name] for name in order},
            functions={"utility": _log_utility} if defect == "two levels" else {},
            ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
            regime_id_class=_WorkerRegimeId,
            initial_nodes={0: "early"},
            edges={"early": {"early": 0, "late": 1}, "late": {"dead": 2}},
        )
    return (str(raised.value),)


def _stray_law_message(order: tuple[str, ...]) -> tuple[str, ...]:
    return _defective_model_message(defect="stray law", order=order)


def _unused_function_message(order: tuple[str, ...]) -> tuple[str, ...]:
    return _defective_model_message(defect="unused function", order=order)


def _two_levels_message(order: tuple[str, ...]) -> tuple[str, ...]:
    return _defective_model_message(defect="two levels", order=order)


def _claimed_by_three_kernels_message(order: tuple[str, ...]) -> tuple[str, ...]:
    kernels = {
        name: JointTransition(
            support_size=2,
            support=jnp.arange(2, dtype=float),
            probabilities=_alpha_probabilities,
            outputs={"a": _alpha_output},
        )
        for name in ("alpha", "beta", "gamma")
    }
    with pytest.raises(ModelInitializationError) as raised:
        Model(
            regimes={
                "source": Regime(
                    functions={"utility": _joint_source_utility},
                    joint_transitions={
                        "target": {name: kernels[name] for name in order}
                    },
                ),
                "target": Regime(
                    states={"a": LinSpacedGrid(start=0.0, stop=1.0, n_points=2)},
                    functions={"utility": _likes_a},
                ),
            },
            ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
            regime_id_class=_JointRegimeId,
            initial_nodes={0: "source"},
            edges={"source": {"target": 0}},
        )
    return (str(raised.value),)


_MESSAGE_SOURCES: dict[
    str, tuple[Callable[[tuple[str, ...]], tuple[str, ...]], tuple[str, ...]]
] = {
    "egm/validation.py": (_per_target_variants, ("early", "late")),
    "params/processing.py": (_edge_hints, ("early", "late")),
    "regime_building/broadcast.py, one slot": (_mask_errors, ("early", "late")),
    "regime_building/broadcast.py, regimes": (
        _two_levels_message,
        ("early", "late", "dead"),
    ),
    "regime_building/conditional_actions.py": (
        _conditional_action_errors,
        ("early", "late"),
    ),
    "regime_building/invariant_blocking.py": (
        _blocking_request_failures,
        ("early", "late"),
    ),
    "regime_building/invariant_components.py": (
        _unsafe_blocking_message,
        ("early", "late"),
    ),
    "time_validation.py": (_walked_declarations, ("early", "late")),
    "user_regime_validation.py": (_phase_variant_constraint_errors, ("early", "late")),
    "regime_building/phases.py": (_phase_variant_state_errors, ("early", "late")),
    "model_graph.py": (_stray_law_message, ("early", "late", "dead")),
    "model_processing.py": (_unused_function_message, ("early", "late", "dead")),
    "regime_building/canonicalize.py": (
        _claimed_by_three_kernels_message,
        ("alpha", "beta", "gamma"),
    ),
}


@pytest.mark.parametrize("case_name", list(_MESSAGE_SOURCES))
def test_messages_do_not_depend_on_the_written_order(case_name: str) -> None:
    """A refusal lists its items in one order, whatever order the mapping had."""
    collect, names = _MESSAGE_SOURCES[case_name]
    expected = collect(names)
    assert expected, "The fixture must produce a message."
    assert len(expected) > 1 or any(
        all(name in item for name in names[:2]) for item in expected
    ), "The fixture must report at least two of the names."
    assert collect(names[::-1]) == expected


def test_every_kernel_claiming_one_cell_is_named() -> None:
    """A cell claimed by three kernels names all three, not the first and one other."""
    (message,) = _claimed_by_three_kernels_message(("gamma", "alpha", "beta"))
    assert "joint kernels 'alpha' and 'beta' and 'gamma'" in message


@categorical(ordered=False)
class _LargeFirstIds:
    source: ScalarInt
    d: ScalarInt
    a: ScalarInt
    b: ScalarInt
    bb: ScalarInt
    c: ScalarInt


@categorical(ordered=False)
class _LargeLastIds:
    source: ScalarInt
    a: ScalarInt
    b: ScalarInt
    bb: ScalarInt
    c: ScalarInt
    d: ScalarInt


@categorical(ordered=False)
class _RenamedLargeFirstIds:
    source: ScalarInt
    a: ScalarInt
    w: ScalarInt
    x: ScalarInt
    y: ScalarInt
    z: ScalarInt


@categorical(ordered=False)
class _RenamedLargeLastIds:
    source: ScalarInt
    w: ScalarInt
    x: ScalarInt
    y: ScalarInt
    z: ScalarInt
    a: ScalarInt


type _ThresholdIds = type[
    _LargeFirstIds | _LargeLastIds | _RenamedLargeFirstIds | _RenamedLargeLastIds
]


@categorical(ordered=True)
class _Gamble:
    safe: ScalarInt
    risk: ScalarInt


def _gamble_utility(*, gamble: DiscreteAction) -> FloatND:
    return jnp.where(gamble == _Gamble.safe, 0.5, 0.0)


def _unit_threshold(*, utility: FloatND, CE: FloatND) -> FloatND:
    return utility + jnp.where(CE >= 1.0, 1.0, 0.0)


def _zero_utility() -> FloatND:
    return jnp.asarray(0.0)


def _unit_utility() -> FloatND:
    return jnp.asarray(1.0)


def _threshold_model(
    *,
    ids: _ThresholdIds,
    large: str,
    enable_jit: bool,
    tiny: float,
    koopmans_aggregator: Callable[..., FloatND] | None,
    solver: Solver,
) -> Model:
    """One source, one winning target of mass `1 - 4 tiny`, four losing ones.

    The safe action lands in the first losing target for sure and is worth 1/2.
    Under `_unit_threshold` the risky action is worth 1 only if its certainty
    equivalent reaches 1; the exact one is `1 - 4 tiny`, so the safe action is
    right. Under the model's linear aggregator the risky action is right, worth
    exactly `1 - 4 tiny` at a unit discount factor.
    """
    names = tuple(field.name for field in fields(ids) if field.name != "source")
    small = tuple(name for name in names if name != large)

    def large_probability(*, gamble: DiscreteAction) -> FloatND:
        return jnp.where(gamble == _Gamble.safe, 0.0, 1.0 - 4.0 * tiny)

    def safe_probability(*, gamble: DiscreteAction) -> FloatND:
        return jnp.where(gamble == _Gamble.safe, 1.0, tiny)

    def tiny_probability(*, gamble: DiscreteAction) -> FloatND:
        return jnp.where(gamble == _Gamble.safe, 0.0, tiny)

    law = {
        large: large_probability,
        small[0]: safe_probability,
        **dict.fromkeys(small[1:], tiny_probability),
    }
    return Model(
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=ids,
        initial_nodes={0: "source"},
        regimes={
            "source": Regime(
                actions={"gamble": DiscreteGrid(category_class=_Gamble)},
                functions={"utility": _gamble_utility},
                koopmans_aggregator=koopmans_aggregator,
                solver=solver,
            ),
            **{
                name: Regime(
                    functions={
                        "utility": _unit_utility if name == large else _zero_utility
                    }
                )
                for name in names
            },
        },
        edges={
            "source": Transition(
                targets=dict.fromkeys(names, 0),
                law={name: StochasticTransition(func=law[name]) for name in names},
            )
        },
        enable_jit=enable_jit,
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )


@pytest.mark.parametrize("enable_jit", [False, True])
@pytest.mark.parametrize(
    ("ids", "large"),
    [
        (_LargeFirstIds, "d"),
        (_LargeLastIds, "d"),
        (_RenamedLargeFirstIds, "a"),
        (_RenamedLargeLastIds, "a"),
    ],
)
def test_regime_mass_depends_on_neither_regime_ids_nor_names(
    *, ids: _ThresholdIds, large: str, enable_jit: bool
) -> None:
    """The mass divided into a regime mixture is summed in value order.

    Summed in regime id order, `(1 - 4 tiny) + tiny` rounds to one when the
    winning target comes first, the risky certainty equivalent becomes exactly 1
    and the risky action is chosen at value 1. In value order the four tiny
    masses meet first, the mass is exactly 1 and the safe action wins at 1/2.
    """
    tiny = 2.0 ** (-54 if jax.config.jax_enable_x64 else -25)
    model = _threshold_model(
        ids=ids,
        large=large,
        enable_jit=enable_jit,
        tiny=tiny,
        koopmans_aggregator=_unit_threshold,
        solver=GridSearch(),
    )
    solution = model.solve(params={}, log_level="off")
    got = model.lookup_policy(
        params={},
        solution=solution,
        period=0,
        regime_name="source",
        states={},
        keep_intermediates=("Q", "CE"),
    )
    np.testing.assert_array_equal(np.asarray(got.CE).ravel(), [0.0, 1.0 - 4.0 * tiny])
    np.testing.assert_array_equal(np.asarray(got.Q).ravel(), [0.5, 0.0])
    assert got.actions is not None
    assert np.asarray(got.actions["gamble"]).item() == _Gamble.safe
    assert np.asarray(solution.values[0]["source"]).item() == 0.5
    simulated = model.simulate(
        params={},
        solution=solution,
        seed=0,
        log_level="off",
        initial_conditions={
            "age": jnp.zeros(1),
            "regime_id": jnp.full(1, ids.source, dtype=jnp.int32),
        },
    ).to_dataframe(use_categorical_codes=True)
    assert simulated.loc[simulated["period"] == 0, "gamble"].tolist() == [_Gamble.safe]


@pytest.mark.parametrize("enable_jit", [False, True])
@pytest.mark.parametrize(
    ("ids", "large"),
    [
        (_LargeFirstIds, "d"),
        (_LargeLastIds, "d"),
        (_RenamedLargeFirstIds, "a"),
        (_RenamedLargeLastIds, "a"),
    ],
)
def test_factored_regime_mixture_depends_on_neither_regime_ids_nor_names(
    *, ids: _ThresholdIds, large: str, enable_jit: bool
) -> None:
    """`FactoredGridSearch` sums a regime mixture and its mass in value order too.

    Summed in regime id order, the mass `(1 - 4 tiny) + tiny + ...` rounds to one
    when the winning target comes first and the value of the risky action becomes
    exactly 1. In value order it is exactly `1 - 4 tiny`, bit for bit what
    `GridSearch` gives.
    """
    tiny = 2.0 ** (-54 if jax.config.jax_enable_x64 else -25)
    params = {"source": {"koopmans_aggregator": {"discount_factor": 1.0}}}
    values = {
        type(solver).__name__: np.asarray(
            _threshold_model(
                ids=ids,
                large=large,
                enable_jit=enable_jit,
                tiny=tiny,
                koopmans_aggregator=None,
                solver=solver,
            )
            .solve(params=params, log_level="off")
            .values[0]["source"]
        )
        for solver in (GridSearch(), FactoredGridSearch())
    }
    np.testing.assert_array_equal(values["GridSearch"], 1.0 - 4.0 * tiny)
    assert values["FactoredGridSearch"].tobytes() == values["GridSearch"].tobytes()
