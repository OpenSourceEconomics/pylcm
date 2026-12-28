from collections.abc import Callable
from typing import NotRequired, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dags import concatenate_functions
from jax.typing import DTypeLike
from numpy.testing import assert_allclose, assert_array_equal
from typing_extensions import TypedDict

from _lcm.certainty_equivalent import CertaintyEquivalent
from _lcm.grids import categorical
from _lcm.params.processing import create_params_template, get_flat_param_names
from _lcm.probability import regime_mass_is_a_distribution
from _lcm.regime_building.collective import member_name
from _lcm.regime_building.finalize import finalize_regimes
from _lcm.regime_building.processing import process_regimes
from _lcm.regime_building.Q_and_F import (
    _aggregate_joint_lottery,
    _as_lottery,
    _CollectiveQAndF,
    _get_feasibility,
    _get_joint_weights_function,
    _get_U_and_F,
    _unit_regime_mass_or_nan,
    get_Q_and_F_collective,
    get_Q_and_F_terminal_collective,
)
from _lcm.regime_building.V import VInterpolationInfo
from _lcm.transition_plans import TargetTransitionPlan
from _lcm.typing import (
    EconFunction,
    FlatRegimeParams,
    QualifiedName,
    RegimeName,
)
from lcm import (
    AgeGrid,
    ByAge,
    DeterministicTransition,
    LinearAggregator,
    LinearExpectation,
    PowerMean,
    Transition,
)
from lcm.exceptions import InvalidRegimeTransitionProbabilitiesError
from lcm.grids import DiscreteGrid, LinSpacedGrid
from lcm.model import Model
from lcm.regime import Regime as UserRegime
from lcm.regime import StochasticTransition
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    Int1D,
    IntND,
    Period,
    ScalarInt,
    UserFunction,
)
from tests.conftest import bind_laws, build_prepared_structure
from tests.hash_seed import run_with_hash_seed
from tests.params._process_params import process_params
from tests.single_member import SELF
from tests.test_models.deterministic.regression import (
    LaborSupply,
    dead,
    get_params,
    graph_bound_working_life_transitions,
    utility,
    working_life,
)


@pytest.mark.illustrative
def test_get_Q_and_F_function() -> None:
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

    raw_params = get_params(n_periods=4)

    params_template = create_params_template(regimes=regimes)
    flat_params = process_params(params=raw_params, params_template=params_template)

    # Compute flat param names for the working regime's regime_params_template
    flat_param_names = frozenset(
        get_flat_param_names(regimes["working_life"].regime_params_template)
    )

    # Test terminal period Q_and_F where Q = U (no continuation value)
    solve = regimes["working_life"].solution
    Q_and_F = get_Q_and_F_terminal_collective(
        flat_param_names=flat_param_names,
        action_names=(),
        functions=solve.functions,
        constraints=solve.constraints,
        constraint_order=solve.constraint_order,
        members=SELF,
    )

    consumption = jnp.array([10, 20, 30])
    labor_supply = jnp.array([0, 1, 0])
    wealth = jnp.array([20, 20, 20])

    Q_arr, F_arr = Q_and_F(
        consumption=consumption,
        labor_supply=labor_supply,
        wealth=wealth,
        **cast("FlatRegimeParams", flat_params["working_life"]),
        next_regime_to_V_arr=frozendict(),
        period=3,
        age=ages.period_to_age(3),
    )

    assert_array_equal(
        Q_arr[..., 0],
        utility(
            consumption=consumption,
            is_working=labor_supply == LaborSupply.work,
            disutility_of_work=0.5,  # matches get_params default
        ),
    )
    assert_array_equal(F_arr, jnp.array([True, True, False]))


class _FeasibilityInputs(TypedDict, closed=True):
    """User-signature functions and constraints for `_get_feasibility`."""

    functions: frozendict[str, UserFunction]
    constraints: frozendict[str, UserFunction]
    constraint_order: tuple[str, ...]


def _zero_utility() -> FloatND:
    return jnp.asarray(0.0)


@pytest.fixture
def internal_functions_illustrative() -> _FeasibilityInputs:
    def age(period: Period) -> int | Int1D:
        return period + 18

    def mandatory_retirement_constraint(
        *,
        retirement: DiscreteAction,
        age: int | Int1D,
    ) -> BoolND:
        # Individuals must be retired from age 65 onwards
        return jnp.logical_or(retirement == 1, age < 65)

    def mandatory_lagged_retirement_constraint(
        *,
        lagged_retirement: DiscreteState,
        age: int | Int1D,
    ) -> BoolND:
        # Individuals must have been retired last year from age 66 onwards
        return jnp.logical_or(lagged_retirement == 1, age < 66)

    def absorbing_retirement_constraint(
        *,
        retirement: DiscreteAction,
        lagged_retirement: DiscreteState,
    ) -> BoolND:
        # If an individual was retired last year, it must be retired this year
        return jnp.logical_or(retirement == 1, lagged_retirement == 0)

    constraints = frozendict(
        {
            "mandatory_retirement_constraint": mandatory_retirement_constraint,
            "mandatory_lagged_retirement_constraint": (
                mandatory_lagged_retirement_constraint
            ),
            "absorbing_retirement_constraint": absorbing_retirement_constraint,
        }
    )

    functions = frozendict({"utility": _zero_utility, "age": age})

    return {
        "functions": functions,
        "constraints": constraints,
        "constraint_order": (
            "mandatory_retirement_constraint",
            "mandatory_lagged_retirement_constraint",
            "absorbing_retirement_constraint",
        ),
    }


@pytest.mark.illustrative
def test_get_combined_constraint_illustrative(
    internal_functions_illustrative: _FeasibilityInputs,
) -> None:
    combined_constraint = _get_feasibility(**internal_functions_illustrative)  # ty: ignore[invalid-argument-type]

    age, retirement, lagged_retirement = jnp.array(
        [
            # feasible cases
            [60, 0, 0],  # Young, never retired
            [64, 1, 0],  # Near retirement, newly retired
            [70, 1, 1],  # Properly retired with lagged retirement
            # infeasible cases
            [65, 0, 0],  # Must be retired at 65
            [66, 0, 1],  # Must have lagged retirement at 66
            [60, 0, 1],  # Can't be not retired if was retired before
        ]
    ).T

    # combined constraint expects period not age
    period = age - 18

    exp = jnp.array(3 * [True] + 3 * [False])
    got = combined_constraint(
        period=period,
        retirement=retirement,
        lagged_retirement=lagged_retirement,
    )
    assert_array_equal(got, exp)


def test_get_multiply_weights() -> None:
    multiply_weights = _get_joint_weights_function(
        regime_name="test",
        variables=("next_a", "next_b"),
        arithmetic="exact",
    )

    a = jnp.array([1.0, 2.0])
    b = jnp.array([3.0, 4.0])

    got, shifts = multiply_weights(weight_test__next_a=a, weight_test__next_b=b)
    expected = jnp.array([[3.0, 4.0], [6.0, 8.0]])
    assert_array_equal(got, expected)
    assert_array_equal(shifts, jnp.zeros_like(expected, dtype=jnp.int32))


def test_joint_weight_without_stochastic_axes_is_the_certain_event() -> None:
    """A target with no stochastic next-state axis has weight one at scale zero."""
    weight, shift = _get_joint_weights_function(
        regime_name="test", variables=(), arithmetic="exact"
    )()

    assert shift is not None
    assert (weight.dtype, float(weight), shift.dtype, int(shift)) == (
        jnp.zeros(()).dtype,
        1.0,
        jnp.dtype(jnp.int32),
        0,
    )


def test_joint_weight_without_stochastic_axes_closes_over_no_empty_array() -> None:
    """The weight's staged program reads no zero-size array.

    An array a simulation body closes over becomes an operand of the
    `shard_map` that splits agents over devices, and the CPU compiler crashes
    on a zero-size operand of a manual computation.
    """
    weights = _get_joint_weights_function(
        regime_name="test", variables=(), arithmetic="exact"
    )
    closed = jax.make_jaxpr(weights)()

    assert [np.shape(const) for const in closed.consts if np.size(const) == 0] == []


def test_joint_weights_axes_follow_the_declared_variable_order() -> None:
    """The axis order of the outer product is the order the caller passes in.

    The caller productmaps the value surface over the same tuple, so the two
    orderings have to agree; reversing the tuple must transpose the result.
    """
    a = jnp.array([1.0, 2.0])
    b = jnp.array([3.0, 4.0, 5.0])

    forward, _ = _get_joint_weights_function(
        regime_name="test", variables=("next_a", "next_b"), arithmetic="exact"
    )(weight_test__next_a=a, weight_test__next_b=b)
    reversed_order, _ = _get_joint_weights_function(
        regime_name="test", variables=("next_b", "next_a"), arithmetic="exact"
    )(weight_test__next_a=a, weight_test__next_b=b)

    assert forward.shape == (2, 3)
    assert_array_equal(reversed_order, forward.T)


def test_get_combined_constraint() -> None:
    def f() -> bool:
        return True

    def g() -> bool:
        return False

    def h() -> None:
        return None

    with pytest.raises(ValueError, match="each active constraint once"):
        _get_feasibility(
            functions=frozendict(),
            constraints=frozendict({"f": f, "g": g}),  # ty: ignore[invalid-argument-type]
            constraint_order=("f", "f"),
        )
    combined_constraint = _get_feasibility(
        constraint_order=("g", "f"),
        functions=frozendict({"utility": _zero_utility, "h": h}),  # ty: ignore[invalid-argument-type]
        constraints=frozendict({"f": f, "g": g}),  # ty: ignore[invalid-argument-type]
    )
    feasibility: BoolND = cast("BoolND", combined_constraint())
    assert feasibility.item() is False


def test_get_U_and_F_with_annotated_constraints() -> None:
    """Test that _get_U_and_F works when constraints and utility have type annotations.

    This test verifies that dags handles the case where:
    1. Constraint functions have type annotations
    2. The utility function has type annotations for the same arguments
    3. The combined feasibility function (created with an aggregator) may have
       "no_annotation_found" for some arguments due to functools.wraps behavior

    With dags < 0.4.3, this would raise AnnotationMismatchError because the
    feasibility function's "no_annotation_found" annotations conflict with the
    proper annotations from the utility and other functions.
    """

    # Constraint with type annotations
    def budget_constraint(
        *,
        consumption: float,
        wealth: float,
    ) -> bool:
        return consumption <= wealth

    # Another constraint with type annotations
    def positive_consumption_constraint(
        consumption: float,
    ) -> bool:
        return consumption >= 0

    # Utility function with type annotations for the same arguments
    def utility_func(
        consumption: float,
    ) -> jax.Array:
        return jnp.log(consumption + 1)

    # This should not raise AnnotationMismatchError
    U_and_F = _get_U_and_F(
        constraint_order=("budget_constraint", "positive_consumption_constraint"),
        functions=frozendict({"utility": utility_func}),  # ty: ignore[invalid-argument-type]
        constraints=frozendict(  # ty: ignore[invalid-argument-type]
            {
                "budget_constraint": budget_constraint,
                "positive_consumption_constraint": positive_consumption_constraint,
            }
        ),
    )

    # Verify it works correctly
    U, F = U_and_F(consumption=5.0, wealth=10.0)
    assert jnp.isclose(U, jnp.log(6.0))
    assert bool(F) is True

    # Test infeasible case
    U, F = U_and_F(consumption=15.0, wealth=10.0)
    assert bool(F) is False


def _health_probs(*, health: DiscreteState, probs_array: FloatND) -> FloatND:
    return probs_array[health]


@categorical(ordered=True)
class _PartialCoverageHealth:
    bad: ScalarInt
    good: ScalarInt


@categorical(ordered=False)
class _PartialCoverageRegimeId:
    work: ScalarInt
    retire: ScalarInt
    dead: ScalarInt


def _build_partial_coverage_model(
    *,
    work_transition: dict[str, StochasticTransition],
    next_regime_func: UserFunction,
) -> tuple[Model, dict[str, float | FloatND]]:
    """Build a model whose "work" regime covers `health` only toward "work".

    "retire" also carries `health`; whether the model is valid depends on
    whether "work"'s edges declare "retire" reachable.
    """

    def _utility(
        *,
        consumption: ContinuousAction,
        health: DiscreteState,
    ) -> FloatND:
        return jnp.log(consumption)

    def _next_wealth(
        *, consumption: ContinuousAction, wealth: ContinuousState
    ) -> ContinuousState:
        return wealth - consumption

    work = UserRegime(
        states={
            "wealth": LinSpacedGrid(start=1, stop=5, n_points=3),
            "health": DiscreteGrid(category_class=_PartialCoverageHealth),
        },
        state_transitions={
            "wealth": _next_wealth,
            "health": {
                "work": StochasticTransition(func=_health_probs),
            },
        },
        actions={
            "consumption": LinSpacedGrid(start=0.1, stop=2, n_points=3),
        },
        functions={"utility": _utility},
    )
    retire = UserRegime(
        states={
            "wealth": LinSpacedGrid(start=1, stop=5, n_points=3),
            "health": DiscreteGrid(category_class=_PartialCoverageHealth),
        },
        state_transitions={
            "wealth": _next_wealth,
            "health": StochasticTransition(func=_health_probs),
        },
        actions={
            "consumption": LinSpacedGrid(start=0.1, stop=2, n_points=3),
        },
        functions={"utility": _utility},
    )
    dead_regime = UserRegime(
        functions={"utility": _zero_utility},
    )

    model = Model(
        regimes={"work": work, "retire": retire, "dead": dead_regime},
        edges={
            "work": Transition(
                targets={"work": (0, 1), "dead": (0, 1, 2)},
                law=ByAge.until(stop_age_exclusive=3, law=work_transition, then="dead"),
            ),
            "retire": Transition(
                targets={"work": (0, 1), "retire": (0, 1), "dead": (0, 1, 2)},
                law=DeterministicTransition(func=next_regime_func),
            ),
        },
        regime_id_class=_PartialCoverageRegimeId,
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        initial_nodes={0: ("work", "retire")},
    )
    params = {
        "discount_factor": 0.9,
        "probs_array": jnp.array([[0.8, 0.2], [0.3, 0.7]]),
    }
    return model, params


def _work_before_age_two(age: float) -> FloatND:
    return jnp.where(age >= 2, 0.0, 1.0)


def _dead_from_age_two(age: float) -> FloatND:
    return jnp.where(age >= 2, 1.0, 0.0)


def test_partial_state_laws_solve_with_declared_targets() -> None:
    """Per-target state laws covering exactly the declared targets solve.

    "work" declares only itself and "dead" as targets; "retire" carries
    `health` but is structurally unreachable from "work", so no law toward
    it is needed.
    """

    def _next_regime(age: float) -> ScalarInt:
        return jnp.where(
            age >= 2, _PartialCoverageRegimeId.dead, _PartialCoverageRegimeId.work
        )

    work_transition = {
        "work": StochasticTransition(func=_work_before_age_two),
        "dead": StochasticTransition(func=_dead_from_age_two),
    }
    model, params = _build_partial_coverage_model(
        work_transition=work_transition, next_regime_func=_next_regime
    )
    period_to_regime_to_V_arr = model.solve(log_level="debug", params=params)

    # Consumption is unconstrained by wealth in this model, so the optimum is
    # the largest consumption node (c = 2) in every state, giving flow utility
    # log(2) each active period. The value is the discounted sum of log(2) over
    # the remaining active periods (discount_factor 0.9) and is constant across
    # the (health, wealth) grid; the terminal "dead" regime yields exactly 0.
    log_two = float(jnp.log(2.0))
    beta = 0.9
    expected_alive = {
        0: log_two * (1 + beta + beta**2),
        1: log_two * (1 + beta),
        2: log_two,
    }
    for period, expected in expected_alive.items():
        for regime_name in ("work", "retire"):
            V_arr = period_to_regime_to_V_arr.values[period][regime_name]
            assert V_arr.shape == (2, 3, 1)
            assert_allclose(V_arr, expected, atol=1e-5)
    dead_periods = [
        period
        for period, regime_to_V_arr in period_to_regime_to_V_arr.values.items()
        if "dead" in regime_to_V_arr
    ]
    # Death is first reached from a start at 0, so it is solved from period 1.
    assert sorted(dead_periods) == [1, 2, 3]
    for period in dead_periods:
        dead_V = period_to_regime_to_V_arr.values[period]["dead"]
        assert dead_V.shape == (1,)
        assert_allclose(dead_V, 0.0, atol=1e-6)


def _sum_utility(utility_level: FloatND) -> FloatND:
    return utility_level


def _epstein_zin_W(*, utility: FloatND, CE: FloatND) -> FloatND:
    return utility + CE


def _low_and_high_probs(regime_prob_low: FloatND) -> frozendict[str, FloatND]:
    return frozendict(
        {"low": regime_prob_low, "high": 1.0 - regime_prob_low},
    )


def _raw_low_and_high_probs(
    *, regime_prob_low: FloatND, regime_prob_high: FloatND
) -> frozendict[str, FloatND]:
    """Return two raw probabilities without forcing their represented sum to one."""
    return frozendict({"low": regime_prob_low, "high": regime_prob_high})


# A target regime without states: its value function array is a scalar, so the
# interpolator is the identity and each target contributes a single lottery node.
_STATELESS_V_INFO = VInterpolationInfo(
    state_names=(),
    discrete_states=frozendict(),
    continuous_states=frozendict(),
)


def _plans_without_state_laws(
    targets: tuple[RegimeName, ...],
) -> frozendict[RegimeName, TargetTransitionPlan]:
    """Return one transition plan per target regime, each without a state law."""
    return frozendict(
        {
            target: TargetTransitionPlan(
                source="source",
                target=target,
                phase="solution",
                lotteries=frozendict(),
                outputs=frozendict(),
                output_order=(),
                lottery_order=(),
            )
            for target in targets
        }
    )


def _build_two_target_closure(
    *,
    certainty_equivalent: CertaintyEquivalent | None,
    probs_function: Callable[
        ..., frozendict[RegimeName, FloatND]
    ] = _low_and_high_probs,
    flat_param_names: frozenset[QualifiedName] = frozenset(
        {"certainty_equivalent__risk_aversion"}
    ),
    period_targets: tuple[RegimeName, ...] = ("low", "high"),
    scalar_targets: tuple[RegimeName, ...] = (),
) -> Callable[..., tuple[FloatND, BoolND]]:
    """Build a single's `Q_and_F` over two stateless target regimes.

    The single is the household of the one member `"self"`; the returned
    function takes and returns its values without that member's axis.
    """
    kernel = get_Q_and_F_collective(
        phase_name="solution",
        arithmetic="exact",
        members=SELF,
        co_map_state_names=(),
        flat_param_names=flat_param_names,
        action_names=(),
        functions=frozendict({"utility": cast("EconFunction", _sum_utility)}),
        koopmans_aggregator=cast("EconFunction", _epstein_zin_W),
        constraint_order=(),
        constraints=frozendict(),
        period_targets=period_targets,
        scalar_targets=scalar_targets,
        transitions=frozendict(),
        transition_plans=_plans_without_state_laws(period_targets),
        compute_regime_transition_probs=concatenate_functions(
            functions={"regime_transition_probs": probs_function},
            targets="regime_transition_probs",
            enforce_signature=False,
            set_annotations=True,
        ),
        regime_to_v_interpolation_info=frozendict(
            {"low": _STATELESS_V_INFO, "high": _STATELESS_V_INFO}
        ),
        certainty_equivalent=certainty_equivalent,
    )

    def single(
        *,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        **kwargs: FloatND | IntND,
    ) -> tuple[FloatND, BoolND]:
        Q, F = kernel(
            next_regime_to_V_arr=frozendict(
                {
                    name: value[..., jnp.newaxis]
                    for name, value in next_regime_to_V_arr.items()
                }
            ),
            **kwargs,
        )
        return Q[..., 0], F

    return single


@pytest.mark.parametrize("member_names", [SELF, ("a", "b")], ids=["single", "pair"])
def test_one_aggregator_for_every_member_is_traced_as_one_call(
    member_names: tuple[str, ...],
) -> None:
    """A `W` and an objective `W` declared once serve all members in one call.

    The program the kernel's aggregators trace to on the stacked member values is
    the aggregator's own program on them: no member's slice is cut out and no
    per-member result is stacked back.
    """
    kernel = cast(
        "_CollectiveQAndF",
        get_Q_and_F_collective(
            phase_name="solution",
            arithmetic="exact",
            members=member_names,
            flat_param_names=frozenset(),
            action_names=(),
            functions=frozendict(
                {
                    member_name(base="utility", member=member): cast(
                        "EconFunction", _sum_utility
                    )
                    for member in member_names
                }
            ),
            koopmans_aggregator=cast("EconFunction", LinearAggregator()),
            objective_aggregator=cast("EconFunction", LinearAggregator()),
            constraint_order=(),
            constraints=frozendict(),
            period_targets=("low", "high"),
            transitions=frozendict(),
            transition_plans=_plans_without_state_laws(("low", "high")),
            compute_regime_transition_probs=concatenate_functions(
                functions={"regime_transition_probs": _low_and_high_probs},
                targets="regime_transition_probs",
                enforce_signature=False,
                set_annotations=True,
            ),
            regime_to_v_interpolation_info=frozendict(
                {"low": _STATELESS_V_INFO, "high": _STATELESS_V_INFO}
            ),
        ),
    )
    stacked = {
        "utility": jnp.arange(len(member_names), dtype=float),
        "CE": jnp.arange(len(member_names), dtype=float) + 1.0,
        "discount_factor": jnp.asarray(0.5),
    }
    expected = str(jax.make_jaxpr(LinearAggregator())(**stacked))

    assert kernel.objective_aggregator is not None
    for aggregator in (kernel.koopmans_aggregator, kernel.objective_aggregator):
        assert str(jax.make_jaxpr(aggregator)(**stacked)) == expected


class _TwoTargetCallKwargs(TypedDict, closed=True):
    """Named operands of the two-target continuation tests."""

    next_regime_to_V_arr: frozendict[RegimeName, FloatND]
    utility_level: FloatND
    regime_prob_low: FloatND
    regime_prob_high: NotRequired[FloatND]
    age: IntND
    period: IntND
    certainty_equivalent__risk_aversion: NotRequired[FloatND]


def _two_target_call_kwargs(
    *,
    values: tuple[float, float],
    regime_prob_low: float,
    utility_level: float,
    risk_aversion: float,
    dtype: DTypeLike,
) -> _TwoTargetCallKwargs:
    return {
        "next_regime_to_V_arr": frozendict(
            {
                "low": jnp.asarray(values[0], dtype=dtype),
                "high": jnp.asarray(values[1], dtype=dtype),
            }
        ),
        "utility_level": jnp.asarray(utility_level, dtype=dtype),
        "regime_prob_low": jnp.asarray(regime_prob_low, dtype=dtype),
        "age": jnp.asarray(25),
        "period": jnp.asarray(0),
        "certainty_equivalent__risk_aversion": jnp.asarray(risk_aversion, dtype=dtype),
    }


def _linear_expectation_action_values(
    *, dtype: DTypeLike
) -> tuple[np.ndarray, np.ndarray]:
    """Return Q values for an accepted near-unit-mass lottery and a safe action."""
    Q_and_F = _build_two_target_closure(
        certainty_equivalent=LinearExpectation(),
        probs_function=_raw_low_and_high_probs,
        flat_param_names=frozenset(),
    )

    def evaluate(*, value: float, probability_high: float) -> FloatND:
        kwargs: _TwoTargetCallKwargs = {
            "next_regime_to_V_arr": frozendict(
                {
                    "low": jnp.asarray(value, dtype=dtype),
                    "high": jnp.asarray(value, dtype=dtype),
                }
            ),
            "utility_level": jnp.asarray(0.0, dtype=dtype),
            "regime_prob_low": jnp.asarray(0.5, dtype=dtype),
            "regime_prob_high": jnp.asarray(probability_high, dtype=dtype),
            "age": jnp.asarray(25),
            "period": jnp.asarray(0),
        }
        return Q_and_F(**kwargs)[0]

    def both_actions() -> FloatND:
        return jnp.asarray(
            [
                evaluate(value=1.0, probability_high=0.500005),
                evaluate(value=1.000003, probability_high=0.5),
            ]
        )

    return np.asarray(both_actions()), np.asarray(jax.jit(both_actions)())


@pytest.mark.parametrize(
    ("fixture_name", "dtype", "rtol"),
    [
        ("x64_enabled", jnp.float64, 1e-12),
        ("x64_disabled", jnp.float32, 1e-6),
    ],
)
def test_linear_expectation_fast_path_normalizes_accepted_regime_mass(
    *,
    request: pytest.FixtureRequest,
    fixture_name: str,
    dtype: DTypeLike,
    rtol: float,
) -> None:
    """The shortcut equals `LinearExpectation.aggregate` on accepted probabilities."""
    request.getfixturevalue(fixture_name)
    represented_mass = jnp.asarray(0.5, dtype=dtype) + jnp.asarray(
        0.500005, dtype=dtype
    )
    assert jnp.allclose(represented_mass, 1.0)

    eager, jitted = _linear_expectation_action_values(dtype=dtype)
    expected = np.asarray([1.0, 1.000003], dtype=np.dtype(dtype))
    np.testing.assert_allclose(eager, expected, rtol=rtol, atol=0.0)
    np.testing.assert_allclose(jitted, expected, rtol=rtol, atol=0.0)
    assert int(np.argmax(eager)) == 1
    assert int(np.argmax(jitted)) == 1


def test_linear_expectation_normalizes_mass_carried_by_stateless_targets(
    x64_enabled: None,
) -> None:
    """A stateless target's probability counts toward the mass the fast path divides by.

    Every reachable target here carries no state, so the whole continuation is
    seeded from the stateless route and none of it flows through the loop over
    targets that carry state. The represented mass is still the sum over both
    targets, so a lottery paying the same value at every node is worth exactly
    that value.
    """
    Q_and_F = _build_two_target_closure(
        certainty_equivalent=LinearExpectation(),
        probs_function=_raw_low_and_high_probs,
        flat_param_names=frozenset(),
        period_targets=(),
        scalar_targets=("low", "high"),
    )
    represented_mass = 0.5 + 0.500005
    assert jnp.allclose(jnp.asarray(represented_mass), 1.0)

    value = 3.0
    got = Q_and_F(
        next_regime_to_V_arr=frozendict(
            {
                "low": jnp.asarray(value),
                "high": jnp.asarray(value),
            }
        ),
        utility_level=jnp.asarray(0.0),
        regime_prob_low=jnp.asarray(0.5),
        regime_prob_high=jnp.asarray(0.500005),
        age=jnp.asarray(25),
        period=jnp.asarray(0),
    )[0]

    np.testing.assert_allclose(np.asarray(got), value, rtol=1e-12, atol=0.0)


def test_power_mean_regime_lottery_stays_finite_in_float64(x64_enabled: None) -> None:
    """A `(1e-50, 2e-50)` regime lottery at risk aversion 8 keeps its exact value."""
    Q_and_F = _build_two_target_closure(certainty_equivalent=PowerMean())
    got = jax.jit(
        lambda: Q_and_F(
            **_two_target_call_kwargs(
                values=(1e-50, 2e-50),
                regime_prob_low=0.5,
                utility_level=0.0,
                risk_aversion=8.0,
                dtype=jnp.float64,
            )
        )[0]
    )()
    np.testing.assert_allclose(float(got), 1.102862741485982e-50, rtol=5e-5, atol=0.0)


def test_power_mean_regime_lottery_stays_finite_in_float32(x64_disabled: None) -> None:
    """A `(1e-8, 2e-8)` regime lottery at risk aversion 8 keeps its exact value."""
    Q_and_F = _build_two_target_closure(certainty_equivalent=PowerMean())
    got = jax.jit(
        lambda: Q_and_F(
            **_two_target_call_kwargs(
                values=(1e-8, 2e-8),
                regime_prob_low=0.5,
                utility_level=0.0,
                risk_aversion=8.0,
                dtype=jnp.float32,
            )
        )[0]
    )()
    np.testing.assert_allclose(float(got), 1.102862741485982e-8, rtol=5e-5, atol=0.0)


# Risk aversion and lottery scale at which the naive
# `inverse(Σ w · transform(v))` route overflows the dtype.
_FLOAT64_ACTION_CASES = [(8.0, 1e-50), (12.0, 1e-30), (20.0, 1e-20), (50.0, 1e-8)]
_FLOAT32_ACTION_CASES = [(8.0, 1e-8), (12.0, 1e-5), (20.0, 1e-3)]


def _assert_the_even_lottery_wins(
    *,
    risk_aversion: float,
    scale: float,
    dtype: DTypeLike,
    rtol: float,
) -> None:
    """Assert `Q` ranks two actions over a `(scale, 2 * scale)` regime lottery.

    Both actions face the same two-point lottery under different regime
    probabilities. The even lottery has the higher power mean by more than
    the skewed action's utility advantage, so it is optimal at every scale.
    """
    values = (scale, 2.0 * scale)

    def certainty_equivalent(weights: tuple[float, float]) -> float:
        return float(
            PowerMean().aggregate(
                values=jnp.asarray(values, dtype=dtype),
                weights=jnp.asarray(weights, dtype=dtype),
                params=frozendict(
                    {"risk_aversion": jnp.asarray(risk_aversion, dtype=dtype)}
                ),
            )
        )

    skewed = certainty_equivalent((0.9, 0.1))
    even = certainty_equivalent((0.5, 0.5))
    assert even > skewed > 0.0
    utility_advantage = 0.4 * (even - skewed)

    Q_and_F = _build_two_target_closure(certainty_equivalent=PowerMean())
    Q_per_action = jax.jit(
        lambda: jnp.asarray(
            [
                Q_and_F(
                    **_two_target_call_kwargs(
                        values=values,
                        regime_prob_low=prob_low,
                        utility_level=utility,
                        risk_aversion=risk_aversion,
                        dtype=dtype,
                    )
                )[0]
                for prob_low, utility in ((0.9, utility_advantage), (0.5, 0.0))
            ]
        )
    )()
    expected = jnp.asarray([utility_advantage + skewed, even], dtype=dtype)
    np.testing.assert_allclose(
        np.asarray(Q_per_action), np.asarray(expected), rtol=rtol
    )
    assert int(jnp.argmax(Q_per_action)) == 1


@pytest.mark.parametrize(("risk_aversion", "scale"), _FLOAT64_ACTION_CASES)
def test_bellman_prefers_the_higher_certainty_equivalent_at_any_scale(
    *,
    x64_enabled: None,
    risk_aversion: float,
    scale: float,
) -> None:
    """The action with the larger certainty equivalent wins however small values are."""
    _assert_the_even_lottery_wins(
        risk_aversion=risk_aversion, scale=scale, dtype=jnp.float64, rtol=8e-5
    )


@pytest.mark.parametrize(("risk_aversion", "scale"), _FLOAT32_ACTION_CASES)
def test_bellman_prefers_the_higher_certainty_equivalent_at_any_scale_float32(
    *,
    x64_disabled: None,
    risk_aversion: float,
    scale: float,
) -> None:
    """The float32 Bellman ranks the same two actions the same way."""
    _assert_the_even_lottery_wins(
        risk_aversion=risk_aversion, scale=scale, dtype=jnp.float32, rtol=5e-4
    )


def _tiny_anchor_action_values(
    *,
    risky_values: tuple[float, float],
    risky_prob_low: float,
    safe_value: float,
    dtype: DTypeLike,
) -> tuple[float, float]:
    """Return `Q` for a near-degenerate risky action and a deterministic safe one.

    The risky action puts a near-zero probability on a continuation value far
    below the other branch; the safe action pays `safe_value` for certain.
    """
    Q_and_F = _build_two_target_closure(certainty_equivalent=PowerMean())
    risky = Q_and_F(
        **_two_target_call_kwargs(
            values=risky_values,
            regime_prob_low=risky_prob_low,
            utility_level=0.0,
            risk_aversion=8.0,
            dtype=dtype,
        )
    )[0]
    safe = Q_and_F(
        **_two_target_call_kwargs(
            values=(safe_value, safe_value),
            regime_prob_low=0.5,
            utility_level=0.0,
            risk_aversion=8.0,
            dtype=dtype,
        )
    )[0]
    return float(risky), float(safe)


def test_bellman_keeps_the_safe_action_at_a_tiny_anchor_weight_float64(
    x64_enabled: None,
) -> None:
    """A near-zero-probability low branch stays finite and loses to a safe action."""
    risky, safe = _tiny_anchor_action_values(
        risky_values=(1e-50, 1.0),
        risky_prob_low=1e-20,
        safe_value=1e-40,
        dtype=jnp.float64,
    )
    assert safe > risky


def test_bellman_keeps_the_safe_action_at_a_tiny_anchor_weight_float32(
    x64_disabled: None,
) -> None:
    """The float32 Bellman comparison keeps the safe action too."""
    risky, safe = _tiny_anchor_action_values(
        risky_values=(1e-8, 1.0),
        risky_prob_low=1e-8,
        safe_value=1e-4,
        dtype=jnp.float32,
    )
    assert safe > risky


def test_bellman_tiny_anchor_weight_matches_the_oracle_float64(
    x64_enabled: None,
) -> None:
    """The near-degenerate float64 regime lottery evaluates to `7.1969e-48`."""
    risky, _ = _tiny_anchor_action_values(
        risky_values=(1e-50, 1.0),
        risky_prob_low=1e-20,
        safe_value=1e-40,
        dtype=jnp.float64,
    )
    np.testing.assert_allclose(risky, 7.196856730011521e-48, rtol=1e-12, atol=0.0)


def test_bellman_tiny_anchor_weight_matches_the_oracle_float32(
    x64_disabled: None,
) -> None:
    """The near-degenerate float32 regime lottery evaluates to `1.3895e-7`."""
    risky, _ = _tiny_anchor_action_values(
        risky_values=(1e-8, 1.0),
        risky_prob_low=1e-8,
        safe_value=1e-4,
        dtype=jnp.float32,
    )
    np.testing.assert_allclose(risky, 1.3894954943731376e-7, rtol=5e-5, atol=0.0)


def test_as_lottery_gives_a_degenerate_target_no_mass() -> None:
    """A target whose stochastic weights sum to zero contributes no probability.

    Its nodes must not become NaN: they are concatenated into the joint
    lottery alongside every other target, so a NaN there would destroy the
    certainty equivalent of branches that are perfectly well specified.
    """
    _, weights, _ = _as_lottery(
        values=jnp.array([[1.0], [2.0]]),
        weights=jnp.array([0.0, 0.0]),
        shifts=jnp.zeros(2, dtype=jnp.int32),
        has_stochastic_states=True,
        n_members=1,
        arithmetic="exact",
    )
    assert_array_equal(np.asarray(weights), np.zeros(2))


@categorical(ordered=False)
class _MassRegimeId:
    alive: ScalarInt
    dead: ScalarInt


def _spend_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _consumption_utility(consumption: ContinuousAction) -> FloatND:
    return consumption


def _bequest_utility(wealth: ContinuousState) -> FloatND:
    return wealth + 1.0


def _model_emitting_total_regime_mass(
    *, total_mass: float, certainty_equivalent: CertaintyEquivalent
) -> Model:
    """A two-regime model whose transition emits `total_mass` in every period.

    `alive` splits its outgoing mass between itself and `dead` while it is
    active, and sends all of it to `dead` at the last transition, so the only
    departure from unit mass is the one `total_mass` states. Utility and the
    terminal value are strictly positive everywhere on the grid, which every
    certainty equivalent admits.
    """
    wealth = LinSpacedGrid(start=1.0, stop=10.0, n_points=5)

    def dead_probability(age: float) -> FloatND:
        return jnp.where(age < 1, total_mass * 0.4, total_mass)

    def alive_probability(age: float) -> FloatND:
        return jnp.where(age < 1, total_mass * 0.6, 0.0)

    to_dead = StochasticTransition(func=dead_probability)
    alive_law = ByAge.until(
        stop_age_exclusive=2,
        law={
            "alive": StochasticTransition(func=alive_probability),
            "dead": to_dead,
        },
        then={"dead": to_dead},
    )
    alive = UserRegime(
        states={"wealth": wealth},
        state_transitions={"wealth": _spend_wealth},
        actions={"consumption": LinSpacedGrid(start=0.1, stop=1.0, n_points=4)},
        functions={"utility": _consumption_utility},
        certainty_equivalent=certainty_equivalent,
    )
    dead = UserRegime(
        states={"wealth": wealth},
        functions={"utility": _bequest_utility},
    )
    return Model(
        regimes={"alive": alive, "dead": dead},
        edges={
            "alive": Transition(targets={"alive": 0, "dead": (0, 1)}, law=alive_law)
        },
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_MassRegimeId,
        initial_nodes={0: "alive"},
    )


def _solve_alive_at_log_level_off(
    *, total_mass: float, certainty_equivalent: CertaintyEquivalent
) -> FloatND:
    """Solve at `log_level="off"` and return `alive`'s first V array for its member."""
    alive_params: dict[str, float | dict[str, float]] = {"discount_factor": 0.95}
    if not isinstance(certainty_equivalent, LinearExpectation):
        alive_params["certainty_equivalent"] = {"risk_aversion": 2.0}
    model = _model_emitting_total_regime_mass(
        total_mass=total_mass, certainty_equivalent=certainty_equivalent
    )
    return model.solve(params={"alive": alive_params}, log_level="off").values[0][
        "alive"
    ][..., 0]


@pytest.mark.parametrize(
    "certainty_equivalent", [LinearExpectation(), PowerMean()], ids=["linear", "power"]
)
def test_solve_at_log_level_off_refuses_a_regime_transition_that_drops_mass(
    *, certainty_equivalent: CertaintyEquivalent, x64_enabled: None
) -> None:
    """A regime transition emitting 0.977 of unit mass is refused.

    Every aggregation route divides the continuation by the mass it received,
    so dropped mass would otherwise be divided straight back out and leave no
    trace in the result. Regime selection is validated at every log level, so
    even `log_level="off"` names the offending regime and its mass.
    """
    with pytest.raises(
        InvalidRegimeTransitionProbabilitiesError, match=r"do not sum to 1\.0"
    ):
        _solve_alive_at_log_level_off(
            total_mass=0.977, certainty_equivalent=certainty_equivalent
        )


@pytest.mark.parametrize(
    ("certainty_equivalent", "expected"),
    [
        (
            LinearExpectation(),
            [1.95, 4.023375, 6.096749999999999, 8.170124999999999, 10.2435],
        ),
        (
            PowerMean(),
            [
                1.95,
                4.02247464898596,
                6.094616451016636,
                8.16671454366382,
                10.238798370672098,
            ],
        ),
    ],
    ids=["linear", "power"],
)
def test_solve_at_unit_regime_mass_reproduces_the_unchecked_arithmetic(
    *,
    certainty_equivalent: CertaintyEquivalent,
    expected: list[float],
    x64_enabled: None,
) -> None:
    """Unit regime mass reaches the value function the unchecked arithmetic gives.

    The tolerance is one part in `1e-15`, not exact equality: these are the
    values of a whole solve, and XLA fuses the surrounding interpolation
    differently on CPU and GPU, which moves the last ulp. That the check itself
    adds no arithmetic is a separate, backend-independent claim, tested against
    the predicate rather than against a solve.
    """
    V_arr = _solve_alive_at_log_level_off(
        total_mass=1.0, certainty_equivalent=certainty_equivalent
    )
    np.testing.assert_allclose(
        np.asarray(V_arr), np.array(expected), rtol=1e-15, atol=0.0
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_unit_regime_mass_divisor_is_exactly_one(
    *, dtype: DTypeLike, x64_enabled: None
) -> None:
    """At unit mass the per-target route divides by exactly `1.0`.

    Division by exactly one is the identity in IEEE754, so the check cannot
    perturb a well-formed model however the surrounding solve is fused.
    """
    mass = jnp.ones((3,), dtype=dtype)
    no_negative = jnp.zeros((3,), dtype=bool)
    assert (
        _unit_regime_mass_or_nan(
            probability_mass=mass, has_negative_probability=no_negative
        ).tolist()
        == [1.0] * 3
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_unit_regime_mass_predicate_passes_accumulated_float_error(
    *, dtype: DTypeLike, x64_enabled: None
) -> None:
    """Mass that misses one by realistic accumulation error is accepted.

    The tolerance is a backstop against a misspecified model, not a numerical
    check: summing a handful of transition probabilities lands within a few
    ulps of one, three orders of magnitude inside it.
    """
    accumulated = jnp.asarray(1.0, dtype=dtype) + 32.0 * jnp.finfo(dtype).eps
    no_negative = jnp.zeros((), dtype=bool)
    assert bool(
        regime_mass_is_a_distribution(
            probability_mass=accumulated, has_negative_probability=no_negative
        )
    )


def _dtype() -> np.dtype:
    """The precision the suite is running at."""
    return np.dtype(jnp.zeros(()).dtype)


def test_joint_weights_of_one_target_keep_each_nodes_own_scale() -> None:
    """Nodes whose products need different scales each come back holding one.

    A node's joint product picks the scale that keeps it a normal number, and
    keeps it: the pair of coefficient and scale states the model's probability
    exactly, at a spread no single scale for the lottery could hold.
    """
    dtype = _dtype()
    smallest_normal = np.finfo(dtype).tiny
    factor = dtype.type(2.0**-20)
    first = jnp.asarray([1.0, smallest_normal], dtype=dtype)
    second = jnp.asarray([1.0, factor], dtype=dtype)

    weights, shifts = _get_joint_weights_function(
        regime_name="test", variables=("next_a", "next_b"), arithmetic="exact"
    )(weight_test__next_a=first, weight_test__next_b=second)

    def decoded(index: tuple[int, int]) -> np.longdouble:
        return np.longdouble(np.asarray(weights)[index]) * np.exp2(
            -np.longdouble(np.asarray(shifts)[index])
        )

    exact = np.longdouble(smallest_normal) * np.longdouble(factor)
    assert decoded((1, 1)) / decoded((0, 0)) == exact
    assert float(np.asarray(weights)[1, 1]) > 0.0


def test_a_joint_lottery_reads_its_arms_against_their_own_scales() -> None:
    """Two targets whose weights carry different scales aggregate as one lottery.

    Each arm arrives holding its weights at whatever scale kept them normal, so
    laying the coefficients end to end while dropping the scales would compare a
    probability in one currency against a probability in another.
    """
    dtype = _dtype()

    class _Linear(CertaintyEquivalent):
        @property
        def param_names(self) -> frozenset[str]:
            return frozenset()

        def aggregate(
            self, *, values: FloatND, weights: FloatND, params: frozendict[str, FloatND]
        ) -> FloatND:
            del params
            return jnp.sum(weights * values) / jnp.sum(weights)

        def aggregate_scaled(
            self,
            *,
            values: FloatND,
            coefficients: FloatND,
            shifts: IntND,
            params: frozendict[str, FloatND],
        ) -> FloatND:
            # A plain expectation, so the shipped one states the same quantity;
            # declaring it is what says this mean can read per-node scales.
            return LinearExpectation().aggregate_scaled(
                values=values,
                coefficients=coefficients,
                shifts=shifts,
                params=params,
            )

    # The second arm's weight stands for `1.0 * 2**-40` — the same number the
    # first arm's second entry carries outright.
    got = _aggregate_joint_lottery(
        certainty_equivalent=_Linear(),
        lottery_values=(
            jnp.asarray([1.0, 5.0], dtype=dtype),
            jnp.asarray([5.0], dtype=dtype),
        ),
        lottery_weights=(
            jnp.asarray([1.0, dtype.type(2.0**-40)], dtype=dtype),
            jnp.asarray([1.0], dtype=dtype),
        ),
        lottery_shifts=(jnp.zeros((), jnp.int32), jnp.asarray(40, jnp.int32)),
        ce_flat_param_names=frozendict(),
        states_actions_params=frozendict(),
    )

    rare = np.longdouble(2.0**-40)
    exact = (np.longdouble(1.0) + 5 * rare + 5 * rare) / (np.longdouble(1.0) + 2 * rare)
    np.testing.assert_allclose(float(np.asarray(got)), float(exact), rtol=1e-6)


def _reads_out_of_name_order(*, wealth: float, age: float, delta: float) -> float:
    return wealth + age + delta


@pytest.mark.parametrize("hash_seed", [1, 2])
def test_published_arg_names_of_a_collective_kernel_are_sorted(hash_seed: int) -> None:
    """The argument names a kernel publishes are sorted by name in every process."""
    reader = _reads_out_of_name_order.__name__
    script = (
        "from _lcm.regime_building.Q_and_F import _get_arg_names_of_Q_and_F\n"
        f"from tests.test_Q_and_F import {reader}\n"
        "report(list(_get_arg_names_of_Q_and_F(\n"
        f"    deps=({reader},),\n"
        "    include=frozenset({'period', 'next_regime_to_V_arr', 'charlie'}),\n"
        ")))\n"
    )

    got = run_with_hash_seed(script=script, hash_seed=hash_seed)

    assert got == [
        "age",
        "charlie",
        "delta",
        "next_regime_to_V_arr",
        "period",
        "wealth",
    ]
