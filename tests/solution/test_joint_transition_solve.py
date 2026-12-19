"""A joint transition prices one shared support node in backward induction."""

from collections.abc import Callable
from typing import cast

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.transition_plans import (
    TargetTransitionPlan,
    TransitionLotteryInfo,
    TransitionOutputInfo,
)
from lcm import (
    AgeGrid,
    CollectiveUtility,
    DiscreteGrid,
    ExecutionConfig,
    Gate,
    IrregSpacedGrid,
    JointTransition,
    LinSpacedGrid,
    MemberRoute,
    Model,
    ProjectedRegimeValue,
    Regime,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm.exceptions import (
    InvalidStateTransitionProbabilitiesError,
    RegimeInitializationError,
)
from lcm.transition import LiteralJointSupport
from lcm.typing import (
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    IntND,
    ScalarInt,
    UserFunction,
    UserParams,
)
from tests.conftest import DECIMAL_PRECISION


@categorical(ordered=False)
class RegimeId:
    source: ScalarInt
    target: ScalarInt


def _joint_probabilities() -> FloatND:
    return jnp.asarray([0.5, 0.5])


def _too_many_joint_probabilities() -> FloatND:
    return jnp.asarray([0.2, 0.3, 0.5])


def _negative_joint_probabilities() -> FloatND:
    return jnp.asarray([1.1, -0.1])


def _nonunit_joint_probabilities() -> FloatND:
    return jnp.asarray([0.2, 0.3])


def _nonfinite_joint_probabilities() -> FloatND:
    return jnp.asarray([jnp.nan, 0.5])


def _wrong_sized_support() -> frozendict[str, FloatND]:
    return frozendict(
        {
            "wealth": jnp.asarray([0.0, 0.5, 1.0]),
            "income": jnp.asarray([0.0, 0.5, 1.0]),
        }
    )


_SUPPORT = {
    "wealth": jnp.asarray([0.0, 1.0]),
    "income": jnp.asarray([0.0, 1.0]),
}


def _next_wealth(match: frozendict[str, FloatND]) -> FloatND:
    return match["wealth"]


def _next_income(match: frozendict[str, FloatND]) -> FloatND:
    return match["income"]


def _zero_utility() -> FloatND:
    return jnp.asarray(0.0)


def _target_utility(*, wealth: ContinuousState, income: ContinuousState) -> FloatND:
    return wealth + 2 * income


def _build_model(
    *,
    enable_jit: bool,
    probabilities: Callable[[], FloatND] = _joint_probabilities,
    support: LiteralJointSupport | UserFunction = _SUPPORT,
) -> Model:
    return Model(
        regimes={
            "target": Regime(
                states={
                    "wealth": LinSpacedGrid(start=0.0, stop=1.0, n_points=2),
                    "income": LinSpacedGrid(start=0.0, stop=1.0, n_points=2),
                },
                functions={"utility": _target_utility},
            ),
            "source": Regime(
                functions={"utility": _zero_utility},
                joint_transitions={
                    "target": {
                        "match": JointTransition(
                            support_size=2,
                            support=support,
                            probabilities=probabilities,
                            outputs={
                                "wealth": _next_wealth,
                                "income": _next_income,
                            },
                            output_order=("wealth", "income"),
                        )
                    }
                },
            ),
        },
        ages=AgeGrid(start=20, inclusive_stop=21, step="Y"),
        regime_id_class=RegimeId,
        enable_jit=enable_jit,
        execution_config=ExecutionConfig(device_memory_bytes=None),
        initial_nodes={20: "source"},
        edges={"source": {"target": 20}},
    )


def _params() -> UserParams:
    return {
        "source": {
            "target": {
                "match": {"support": {}, "probabilities": {}},
                "next_wealth": {},
                "next_income": {},
            },
            "koopmans_aggregator": {"discount_factor": 1.0},
        },
        "target": {"utility": {}},
    }


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
def test_joint_transition_prices_shared_nodes_without_a_cartesian_product(
    *, enable_jit: bool
) -> None:
    """The source continuation averages the two declared pairs, not four marginals."""
    model = _build_model(enable_jit=enable_jit)

    solution = model.solve(params=_params(), log_level="debug")

    np.testing.assert_array_almost_equal(
        np.asarray(solution.values[0]["source"]), 1.5, decimal=DECIMAL_PRECISION
    )


def test_joint_transition_rejects_probability_vector_with_wrong_length() -> None:
    """A joint kernel probability axis must match its declared support size."""
    model = _build_model(enable_jit=False, probabilities=_too_many_joint_probabilities)

    with pytest.raises(
        InvalidStateTransitionProbabilitiesError,
        match=r"match.*shape \(3,\).*expected \(2,\).*support_size is 2",
    ):
        model.solve(params=_params(), log_level="debug")


def test_callable_joint_support_rejects_a_mutable_mapping() -> None:
    """Literal support is frozen on declaration, callable support must arrive frozen."""

    def mutable_support() -> frozendict[str, FloatND]:
        return cast("frozendict[str, FloatND]", _SUPPORT)

    model = _build_model(enable_jit=False, support=mutable_support)
    with pytest.raises(TypeError, match=r"support.*frozendict"):
        model.solve(params=_params(), log_level="debug")


def test_callable_joint_support_matches_declared_size_after_params_are_bound() -> None:
    """A callable support keeps its declared leading node dimension at runtime."""
    model = _build_model(enable_jit=False, support=_wrong_sized_support)

    with pytest.raises(
        RegimeInitializationError,
        match=r"match\.support.*leading axis.*support_size=2",
    ):
        model.solve(params=_params(), log_level="debug")


@pytest.mark.parametrize(
    "probabilities",
    [
        _negative_joint_probabilities,
        _nonunit_joint_probabilities,
        _nonfinite_joint_probabilities,
    ],
    ids=["out-of-range", "nonunit", "nonfinite"],
)
def test_joint_transition_rejects_invalid_probability_values(
    probabilities: Callable[[], FloatND],
) -> None:
    """Joint probabilities must be finite, bounded, and sum to one row-wise."""
    model = _build_model(enable_jit=False, probabilities=probabilities)

    with pytest.raises(
        InvalidStateTransitionProbabilitiesError,
        match=(
            "contains nonfinite or out-of-range values, or rows that do not sum to one"
        ),
    ):
        model.solve(params=_params(), log_level="debug")


def test_simulation_shares_one_realization_and_hides_the_joint_node() -> None:
    """All outputs use one sampled node, which never appears in the result schema."""
    model = _build_model(enable_jit=False)
    n_agents = 200

    result = model.simulate(
        params=_params(),
        initial_conditions={
            "age": jnp.full(n_agents, 20.0),
            "regime_id": jnp.full(n_agents, RegimeId.source),
        },
        log_level="debug",
    )
    frame = result.to_dataframe(terminal_rows="all")
    target = frame.query('regime_name == "target"')

    np.testing.assert_array_equal(target["wealth"], target["income"])
    assert set(target["wealth"]) == {0.0, 1.0}
    assert "match" not in frame.columns
    assert "match" not in result.state_names
    assert "match" not in result.available_targets


def test_joint_transition_lowers_to_one_lottery_and_two_outputs() -> None:
    """The canonical target plan separates one lottery from genuine outputs."""
    model = _build_model(enable_jit=False)

    plan = model._regimes["source"].solution.transition_plans["target"]

    assert isinstance(plan, TargetTransitionPlan)
    assert plan.lottery_order == ("match",)
    assert plan.lotteries.keys() == {"match"}
    assert isinstance(plan.lotteries["match"], TransitionLotteryInfo)
    assert plan.outputs.keys() == {"wealth", "income"}
    assert all(
        isinstance(output, TransitionOutputInfo) for output in plan.outputs.values()
    )
    assert all(
        output.lottery_dependencies == frozenset({"match"})
        for output in plan.outputs.values()
    )
    assert plan.output_order == ("wealth", "income")


@categorical(ordered=False)
class BDYRegimeId:
    single: ScalarInt
    single_terminal: ScalarInt
    couple: ScalarInt


@categorical(ordered=False)
class BDYEps:
    low: ScalarInt
    high: ScalarInt


@categorical(ordered=False)
class BDYChoice:
    only: ScalarInt


_BDY_WEALTH_POINTS = tuple(float(value) for value in range(6))
_BDY_MATCH_SUPPORT = {
    "partner_wealth": jnp.asarray([0.25, 0.75]),
    "ybar_p": jnp.asarray([-1.0, 1.0]),
    "eps_p": jnp.asarray([BDYEps.high, BDYEps.low]),
}
_BDY_EXPECTED = np.asarray([2.0, 5.5, 11.0, 18.5, 28.0])


def _bdy_certain_couple() -> FloatND:
    return jnp.asarray(1.0)


def _bdy_match_support_with_size(
    support_size: int,
) -> dict[str, FloatND | IntND]:
    indices = jnp.arange(support_size) % 2
    return {name: values[indices] for name, values in _BDY_MATCH_SUPPORT.items()}


def _bdy_probabilities_with_size(support_size: int) -> Callable[[], FloatND]:
    def probabilities() -> FloatND:
        return jnp.full((support_size,), 1.0 / support_size)

    return probabilities


def _bdy_next_wealth(
    *, wealth: ContinuousState, partner_match: frozendict[str, FloatND | IntND]
) -> FloatND:
    return wealth + partner_match["partner_wealth"]


def _bdy_next_ybar_p(
    partner_match: frozendict[str, FloatND | IntND],
) -> FloatND:
    return partner_match["ybar_p"]


def _bdy_next_eps_p(
    partner_match: frozendict[str, FloatND | IntND],
) -> IntND:
    return partner_match["eps_p"].astype(jnp.int32)


def _bdy_couple_utility_f(
    *,
    wealth: ContinuousState,
    ybar_p: ContinuousState,
    eps_p: DiscreteState,
    household_choice: DiscreteAction,
) -> FloatND:
    return (
        wealth**2
        + 1.5 * wealth
        + 0.75
        + ybar_p
        + (2 * eps_p - 1)
        + 0.0 * household_choice
    )


def _bdy_couple_utility_m(
    *,
    wealth: ContinuousState,
    ybar_p: ContinuousState,
    eps_p: DiscreteState,
    household_choice: DiscreteAction,
) -> FloatND:
    return 2 * _bdy_couple_utility_f(
        wealth=wealth, ybar_p=ybar_p, eps_p=eps_p, household_choice=household_choice
    )


def _bdy_single_utility(wealth: ContinuousState) -> FloatND:
    return 0.0 * wealth


def _bdy_fallback_utility(wealth: ContinuousState) -> FloatND:
    return -100.0 + 0.0 * wealth


def _bdy_identity_wealth(wealth: ContinuousState) -> FloatND:
    return wealth


def _bdy_gate_always_open(wealth: ContinuousState) -> jnp.ndarray:
    return jnp.ones_like(wealth, dtype=bool)


def _bdy_model(*, enable_jit: bool, support_size: int = 2) -> Model:
    single_law = {"couple": StochasticTransition(func=_bdy_certain_couple)}
    couple_gate = Gate(
        predicate=_bdy_gate_always_open,
        routes={
            "f": MemberRoute(
                target_member="f",
                fallback=ProjectedRegimeValue(
                    regime="single_terminal",
                    projection={"wealth": _bdy_identity_wealth},
                ),
            )
        },
    )
    return Model(
        regimes={
            "single": Regime(
                states={
                    "wealth": IrregSpacedGrid(points=np.array(_BDY_WEALTH_POINTS[:-1]))
                },
                functions={"utility": _bdy_single_utility},
                joint_transitions={
                    "couple": {
                        "partner_match": JointTransition(
                            support_size=support_size,
                            support=_bdy_match_support_with_size(support_size),
                            probabilities=_bdy_probabilities_with_size(support_size),
                            outputs={
                                "wealth": _bdy_next_wealth,
                                "ybar_p": _bdy_next_ybar_p,
                                "eps_p": _bdy_next_eps_p,
                            },
                            output_order=("wealth", "ybar_p", "eps_p"),
                        )
                    }
                },
            ),
            "single_terminal": Regime(
                states={
                    "wealth": IrregSpacedGrid(points=np.array(_BDY_WEALTH_POINTS[:-1]))
                },
                functions={"utility": _bdy_fallback_utility},
            ),
            "couple": Regime(
                actions={"household_choice": DiscreteGrid(category_class=BDYChoice)},
                states={
                    "wealth": IrregSpacedGrid(points=np.array(_BDY_WEALTH_POINTS)),
                    "ybar_p": IrregSpacedGrid(points=np.array([-1.0, 1.0])),
                    "eps_p": DiscreteGrid(category_class=BDYEps),
                },
                functions={
                    "utility": CollectiveUtility(
                        utilities={
                            "m": _bdy_couple_utility_m,
                            "f": _bdy_couple_utility_f,
                        },
                        tie_order=("f", "m"),
                    )
                },
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=BDYRegimeId,
        enable_jit=enable_jit,
        execution_config=ExecutionConfig(device_memory_bytes=None),
        initial_nodes={0: "single"},
        edges={
            "single": Transition(
                targets={"couple": 0, "single_terminal": 0},
                law=single_law,
                gates={"couple": couple_gate},
            )
        },
    )


def _bdy_params() -> UserParams:
    return {
        "single": {
            "couple": {
                "partner_match": {"support": {}, "probabilities": {}},
                "next_wealth": {},
                "next_ybar_p": {},
                "next_eps_p": {},
            },
            "koopmans_aggregator": {"discount_factor": 0.95},
        },
        "single_terminal": {"utility": {}},
        "couple": {"utility_f": {}, "utility_m": {}},
    }


def _bdy_scalar_oracle() -> np.ndarray:
    target_grid = np.asarray(_BDY_WEALTH_POINTS)
    probabilities = np.asarray([0.5, 0.5])
    expected = []
    for wealth in _BDY_WEALTH_POINTS[:-1]:
        continuation = 0.0
        for node, probability in enumerate(probabilities):
            pooled = wealth + float(_BDY_MATCH_SUPPORT["partner_wealth"][node])
            lower = int(np.floor(pooled))
            fraction = pooled - target_grid[lower]
            ybar_p = float(_BDY_MATCH_SUPPORT["ybar_p"][node])
            eps_p = int(_BDY_MATCH_SUPPORT["eps_p"][node])

            landed_wealth = target_grid[lower : lower + 2]
            values = (
                landed_wealth**2 + 1.5 * landed_wealth + 0.75 + ybar_p + (2 * eps_p - 1)
            )
            interpolated = (1 - fraction) * values[0] + fraction * values[1]
            continuation += probability * interpolated
        expected.append(continuation)
    return np.asarray(expected)


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
def test_bdy_joint_match_matches_scalar_oracle_without_a_stored_match_axis(
    *, enable_jit: bool
) -> None:
    """BDY matching folds one mixed-coordinate draw before collective V storage."""
    model = _bdy_model(enable_jit=enable_jit)

    solution = model.solve(params=_bdy_params(), log_level="debug")
    oracle = _bdy_scalar_oracle()

    np.testing.assert_array_almost_equal(
        oracle, _BDY_EXPECTED, decimal=DECIMAL_PRECISION
    )
    np.testing.assert_array_almost_equal(
        np.asarray(solution.values[0]["single"])[..., 0],
        0.95 * _BDY_EXPECTED,
        decimal=DECIMAL_PRECISION,
    )
    assert np.asarray(solution.values[1]["couple"]).shape == (2, 6, 2, 2)
    assert "partner_match" not in model._regimes["couple"].solution.state_names


def test_bdy_target_storage_is_independent_of_match_support_size() -> None:
    """Transient BDY match nodes never become stored value-function axes."""
    storage_signatures = []
    for support_size in (5, 45, 225):
        model = _bdy_model(enable_jit=False, support_size=support_size)
        solution = model.solve(params=_bdy_params(), log_level="debug")
        target = solution.values[1]["couple"]
        total_entries = sum(
            np.asarray(array).size
            for regimes in solution.values.values()
            for array in regimes.values()
        )
        storage_signatures.append(
            (target.ndim, target.shape, type(target.sharding), total_entries)
        )

    assert (
        storage_signatures
        == [(4, (2, 6, 2, 2), type(solution.values[1]["couple"].sharding), 58)] * 3
    )


def test_bdy_simulation_samples_one_shared_match_and_agrees_with_solve() -> None:
    """BDY simulation samples one row whose outputs reproduce the folded value."""
    model = _bdy_model(enable_jit=False)
    solution = model.solve(params=_bdy_params(), log_level="debug")
    n_agents = 10_000

    result = model.simulate(
        params=_bdy_params(),
        initial_conditions={
            "age": jnp.zeros(n_agents),
            "wealth": jnp.full(n_agents, 2.0),
            "regime_id": jnp.full(n_agents, BDYRegimeId.single),
        },
        solution=solution,
        log_level="debug",
    )
    frame = result.to_dataframe(use_categorical_codes=True, terminal_rows="all")
    couple = frame.query('regime_name == "couple"')

    realized_pairs = set(zip(couple["ybar_p"], couple["eps_p"], strict=True))
    assert realized_pairs == {(-1.0, 1), (1.0, 0)}
    expected_wealth = np.where(couple["ybar_p"].to_numpy() == -1.0, 2.25, 2.75)
    np.testing.assert_array_equal(couple["wealth"], expected_wealth)

    folded_node_values = np.where(expected_wealth == 2.25, 9.375, 12.625)
    solved_continuation = float(np.asarray(solution.values[0]["single"])[2, 0] / 0.95)
    assert abs(folded_node_values.mean() - solved_continuation) < 0.08
    assert "partner_match" not in frame.columns
    assert "partner_match" not in result.state_names
    assert "partner_match" not in result.available_targets
