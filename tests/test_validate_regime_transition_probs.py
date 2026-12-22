import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.dtypes import canonical_float_dtype
from _lcm.transition_checks import (
    _format_sum_violation,
    _validate_regime_transition_probs,
    validate_state_transitions_all_periods,
)
from _lcm.utils.logging import get_logger
from lcm import (
    AgeGrid,
    DiscreteGrid,
    ExecutionConfig,
    LinSpacedGrid,
    Model,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm.exceptions import (
    InvalidRegimeTransitionProbabilitiesError,
    InvalidStateTransitionProbabilitiesError,
)
from lcm.regime import Regime as UserRegime
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    ScalarFloat,
    ScalarInt,
    UserParams,
)
from lcm_examples.mortality import RegimeId as MortalityRegimeId
from lcm_examples.mortality import get_model, get_params


def test_valid_probs_accept_boundary_inputs() -> None:
    """Inclusive [0, 1] bounds and a sum within tolerance pass validation.

    Agent 0 splits probability exactly `[1.0, 0.0]` — values at the
    inclusive bounds. Agent 1 falls short of unit mass by a few epsilons
    of the working dtype, the rounding slack a genuine probability sum can
    accumulate. The validator must accept both.
    """
    eps = float(jnp.finfo(canonical_float_dtype()).eps)
    probs = frozendict(
        {
            "working_life": jnp.array([1.0, 0.5 - 4 * eps]),
            "retirement": jnp.array([0.0, 0.5]),
        }
    )
    _validate_regime_transition_probs(
        regime_transition_probs=probs,
        regime_order=("working_life", "retirement", "dead"),
        active_regimes_next_period=("working_life", "retirement"),
        regime_name="working_life",
        age=25.0,
        next_age=26.0,
    )


def test_raises_for_mass_large_enough_to_reverse_an_argmax() -> None:
    """A total mass of `1.000005` is rejected, not absorbed as rounding.

    At float32 that much excess mass is enough to flip a Bellman `argmax`,
    so it is a defect in the transition rather than accumulated rounding.
    """
    probs = frozendict(
        {
            "working_life": jnp.array([0.500005]),
            "retirement": jnp.array([0.5]),
        }
    )
    with pytest.raises(
        InvalidRegimeTransitionProbabilitiesError,
        match=r"1 of 1 probability vectors do not sum to 1\.0",
    ):
        _validate_regime_transition_probs(
            regime_transition_probs=probs,
            regime_order=("working_life", "retirement", "dead"),
            active_regimes_next_period=("working_life", "retirement"),
            regime_name="working_life",
            age=25.0,
            next_age=26.0,
        )


def test_valid_probs_with_undeclared_target_at_zero() -> None:
    """A target outside the declared support with zero probability passes validation."""
    probs = frozendict(
        {
            "working_life": jnp.array([0.7, 0.6]),
            "retirement": jnp.array([0.3, 0.4]),
            "dead": jnp.array([0.0, 0.0]),
        }
    )
    _validate_regime_transition_probs(
        regime_transition_probs=probs,
        regime_order=("working_life", "retirement", "dead"),
        active_regimes_next_period=("working_life", "retirement"),
        regime_name="working_life",
        age=25.0,
        next_age=26.0,
    )


def test_raises_for_probs_not_summing_to_one() -> None:
    """Per-agent probabilities that don't sum to 1 show a DataFrame summary."""
    probs = frozendict(
        {
            "working_life": jnp.array([0.5, 0.6, 0.7]),
            "retirement": jnp.array([0.3, 0.3, 0.3]),
        }
    )
    with pytest.raises(
        InvalidRegimeTransitionProbabilitiesError,
        match=r"2 of 3 probability vectors do not sum to 1\.0",
    ):
        _validate_regime_transition_probs(
            regime_transition_probs=probs,
            regime_order=("working_life", "retirement", "dead"),
            active_regimes_next_period=("working_life", "retirement"),
            regime_name="working_life",
            age=25.0,
            next_age=26.0,
        )


def test_raises_for_positive_probability_outside_the_declared_targets() -> None:
    """Positive probability outside the declared targets raises an error."""
    probs = frozendict(
        {
            "working_life": jnp.array([0.7, 0.6]),
            "retirement": jnp.array([0.1, 0.2]),
            "dead": jnp.array([0.2, 0.2]),
        }
    )
    with pytest.raises(
        InvalidRegimeTransitionProbabilitiesError,
        match=r"'dead' is outside the declared targets of 'working_life'",
    ):
        _validate_regime_transition_probs(
            regime_transition_probs=probs,
            regime_order=("working_life", "retirement", "dead"),
            active_regimes_next_period=("working_life", "retirement"),
            regime_name="working_life",
            age=25.0,
            next_age=26.0,
        )


def test_raises_for_out_of_bounds_values() -> None:
    """Probabilities outside [0, 1] that sum to 1 raise an error."""
    probs = frozendict(
        {
            "working_life": jnp.array([1.5, 0.8]),
            "retirement": jnp.array([-0.5, 0.2]),
        }
    )
    with pytest.raises(
        InvalidRegimeTransitionProbabilitiesError,
        match=r"values outside \[0, 1\]",
    ):
        _validate_regime_transition_probs(
            regime_transition_probs=probs,
            regime_order=("working_life", "retirement", "dead"),
            active_regimes_next_period=("working_life", "retirement"),
            regime_name="working_life",
            age=25.0,
            next_age=26.0,
        )


def test_raises_for_nan_values() -> None:
    """NaN values in probabilities raise an error."""
    probs = frozendict(
        {
            "working_life": jnp.array([jnp.nan, 0.5]),
            "retirement": jnp.array([jnp.nan, 0.5]),
        }
    )
    with pytest.raises(
        InvalidRegimeTransitionProbabilitiesError,
        match=r"Non-finite values.*between ages 25 and 26\.",
    ):
        _validate_regime_transition_probs(
            regime_transition_probs=probs,
            regime_order=("working_life", "retirement", "dead"),
            active_regimes_next_period=("working_life", "retirement"),
            regime_name="working_life",
            age=25.0,
            next_age=26.0,
        )


def test_raises_for_inf_values() -> None:
    """Inf values in probabilities raise an error."""
    probs = frozendict(
        {
            "working_life": jnp.array([jnp.inf, 0.5]),
            "retirement": jnp.array([0.0, 0.5]),
        }
    )
    with pytest.raises(
        InvalidRegimeTransitionProbabilitiesError,
        match="Non-finite values",
    ):
        _validate_regime_transition_probs(
            regime_transition_probs=probs,
            regime_order=("working_life", "retirement", "dead"),
            active_regimes_next_period=("working_life", "retirement"),
            regime_name="working_life",
            age=25.0,
            next_age=26.0,
        )


def test_format_sum_violation_with_scalar_input() -> None:
    """A 0-d array (scalar) input does not raise IndexError."""
    result = _format_sum_violation(sum_all=jnp.array(0.5))
    assert "1 of 1 probability vectors do not sum to 1.0" in result


def test_format_sum_violation_with_scalar_input_and_state_action_values() -> None:
    """0-d inputs for both sum_all and state_action_values work correctly."""
    result = _format_sum_violation(
        sum_all=jnp.array(0.5),
        state_action_values=frozendict({"wealth": jnp.array(10.0)}),
    )
    assert "1 of 1 probability vectors do not sum to 1.0" in result
    assert "wealth" in result


@categorical(ordered=False)
class _Action:
    stay: ScalarInt
    leave: ScalarInt


@categorical(ordered=False)
class _RegimeId:
    active: ScalarInt
    terminal: ScalarInt


def _next_regime_only_fails_for_leave(action: DiscreteAction) -> FloatND:
    """Transition function that is valid for action=0 but invalid for action=1.

    When action=stay (0): returns [1.0, 0.0] — valid.
    When action=leave (1): returns [1.5, -0.5] — out of bounds.

    """
    return jnp.where(
        action == _Action.leave,
        jnp.array([1.5, -0.5]),
        jnp.array([1.0, 0.0]),
    )


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _budget(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
    return consumption <= wealth


def _active_utility(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _terminal_utility(wealth: ContinuousState) -> FloatND:
    return jnp.log(wealth)


def _build_action_dependent_model() -> tuple[Model, UserParams]:
    """Build a minimal model whose transition bug only shows for the second action."""
    active = UserRegime(
        actions={
            "action": DiscreteGrid(category_class=_Action),
            "consumption": LinSpacedGrid(start=1, stop=10, n_points=5),
        },
        states={"wealth": LinSpacedGrid(start=1, stop=10, n_points=5)},
        state_transitions={"wealth": _next_wealth},
        constraints={"budget": _budget},
        functions={"utility": _active_utility},
    )
    terminal = UserRegime(
        states={"wealth": LinSpacedGrid(start=1, stop=10, n_points=5)},
        functions={"utility": _terminal_utility},
    )
    model = Model(
        regimes={"active": active, "terminal": terminal},
        ages=AgeGrid(start=25, inclusive_stop=27, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={25: "active"},
        edges={
            "active": Transition(
                targets={"active": 25, "terminal": (25, 26)},
                law=StochasticTransition(func=_next_regime_only_fails_for_leave),
            )
        },
    )
    params: UserParams = {"discount_factor": 0.95}
    return model, params


def test_solve_catches_transition_bug_hidden_at_first_grid_point() -> None:
    """Pre-solve validation catches invalid probs even if first action value is ok."""
    model, params = _build_action_dependent_model()
    with pytest.raises(InvalidRegimeTransitionProbabilitiesError, match="outside"):
        model.solve(log_level="debug", params=params)


def test_regime_transition_validation_passes_period_as_int32() -> None:
    """Regime-transition validation hands the transition function a 0-d int32 `period`.

    The x64-enabled test suite would otherwise trace a Python-int `period` as
    int64 inside `jax.vmap`, breaking any consumer that dtype-checks its
    `period` slot (e.g. a beartyped `Period` hint).
    """
    seen_period_dtypes: list[np.dtype | None] = []

    def _transition_recording_period(
        *, action: DiscreteAction, period: ScalarInt
    ) -> FloatND:
        seen_period_dtypes.append(getattr(period, "dtype", None))
        # `action` keeps a grid variable in the signature so validation takes
        # the `jax.vmap` path; both outcomes route to the always-active
        # terminal regime so the probabilities are valid at every transition.
        return jnp.where(
            action == _Action.leave,
            jnp.array([0.0, 1.0]),
            jnp.array([0.0, 1.0]),
        )

    active = UserRegime(
        actions={
            "action": DiscreteGrid(category_class=_Action),
            "consumption": LinSpacedGrid(start=1, stop=10, n_points=5),
        },
        states={"wealth": LinSpacedGrid(start=1, stop=10, n_points=5)},
        state_transitions={"wealth": _next_wealth},
        constraints={"budget": _budget},
        functions={"utility": _active_utility},
    )
    terminal = UserRegime(
        states={"wealth": LinSpacedGrid(start=1, stop=10, n_points=5)},
        functions={"utility": _terminal_utility},
    )
    model = Model(
        regimes={"active": active, "terminal": terminal},
        ages=AgeGrid(start=25, inclusive_stop=27, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={25: "active"},
        edges={
            "active": Transition(
                targets={"active": 25, "terminal": (25, 26)},
                law=StochasticTransition(func=_transition_recording_period),
            )
        },
    )
    model.solve(log_level="debug", params={"discount_factor": 0.95})

    assert seen_period_dtypes
    assert all(dtype == jnp.int32 for dtype in seen_period_dtypes)


N_PERIODS = 4


def _invalid_survival_probs(n_periods: int) -> jnp.ndarray:
    """Build survival probs with an out-of-bounds entry (2.0 → death prob = -1.0)."""
    return jnp.array([2.0] + [0.0] * (n_periods - 2))


def test_solve_raises_for_invalid_regime_transition_probs() -> None:
    """model.solve() raises for out-of-bounds regime transition probabilities."""
    model = get_model(n_periods=N_PERIODS)
    params = get_params(
        n_periods=N_PERIODS, survival_probs=_invalid_survival_probs(N_PERIODS)
    )
    with pytest.raises(InvalidRegimeTransitionProbabilitiesError):
        model.solve(log_level="debug", params=params)


def test_simulate_raises_for_invalid_regime_transition_probs() -> None:
    """model.simulate() raises for out-of-bounds regime transition probabilities."""
    model = get_model(n_periods=N_PERIODS)
    bad_params = get_params(
        n_periods=N_PERIODS, survival_probs=_invalid_survival_probs(N_PERIODS)
    )
    solution = model.solve(log_level="off", params=get_params(n_periods=N_PERIODS))
    initial_conditions = {
        "age": jnp.array([40.0]),
        "wealth": jnp.array([10.0]),
        "regime_id": jnp.array([MortalityRegimeId.working_life]),
    }
    with pytest.raises(InvalidRegimeTransitionProbabilitiesError):
        model.simulate(
            log_level="debug",
            params=bad_params,
            initial_conditions=initial_conditions,
            solution=solution,
        )


def test_simulate_with_solve_raises_for_invalid_regime_transition_probs() -> None:
    """model.simulate() raises for out-of-bounds probs."""
    model = get_model(n_periods=N_PERIODS)
    params = get_params(
        n_periods=N_PERIODS, survival_probs=_invalid_survival_probs(N_PERIODS)
    )
    initial_conditions = {
        "age": jnp.array([40.0]),
        "wealth": jnp.array([10.0]),
        "regime_id": jnp.array([MortalityRegimeId.working_life]),
    }
    with pytest.raises(InvalidRegimeTransitionProbabilitiesError):
        model.simulate(
            log_level="debug",
            params=params,
            initial_conditions=initial_conditions,
        )


def test_dual_invalid_regime_probs_report_sum_error_first() -> None:
    """When both the sum-to-one and graph-membership checks fail, sum wins.

    Restores the validation order (range in `[0, 1]` -> sum-to-one ->
    positive mass confined to active regimes) so a doubly-broken
    `next_regime` reports a stable, deterministic message regardless of
    which check would otherwise run first.
    """
    probs = frozendict(
        {
            "working_life": jnp.array([0.5]),
            "dead": jnp.array([0.3]),
        }
    )
    with pytest.raises(
        InvalidRegimeTransitionProbabilitiesError,
        match=r"do not sum to 1\.0",
    ):
        _validate_regime_transition_probs(
            regime_transition_probs=probs,
            regime_order=("working_life", "retirement", "dead"),
            active_regimes_next_period=("working_life",),
            regime_name="working_life",
            age=25.0,
            next_age=26.0,
        )


@categorical(ordered=False)
class _AuxOutcome:
    low: ScalarInt
    high: ScalarInt


@categorical(ordered=False)
class _SoloTermRegimeId:
    solo: ScalarInt
    term: ScalarInt


def _zero_utility() -> ScalarFloat:
    return jnp.float32(0)


def _aux_is_valid(aux: DiscreteState) -> BoolND:
    return aux >= 0


def _malformed_aux_probs() -> FloatND:
    """Deliberately invalid: [0.5, 0.6] does not sum to 1."""
    return jnp.array([0.5, 0.6])


def test_coarse_state_transition_is_checked_with_empty_period_targets() -> None:
    """A coarse stochastic state law is checked at every age its regime is solved.

    `solo` is solved only at age 21 and moves to the terminal `term`. The coarse
    (`target_regime_name is None`) `StochasticTransition` on state `aux` is
    numerically validated there.
    """
    model = Model(
        regimes={
            "solo": UserRegime(
                states={"aux": DiscreteGrid(category_class=_AuxOutcome)},
                state_transitions={
                    "aux": StochasticTransition(func=_malformed_aux_probs)
                },
                constraints={"aux_is_valid": _aux_is_valid},
                functions={"utility": _zero_utility},
            ),
            "term": UserRegime(
                functions={"utility": _zero_utility},
            ),
        },
        ages=AgeGrid(start=20, inclusive_stop=22, step="Y"),
        regime_id_class=_SoloTermRegimeId,
        enable_jit=False,
        execution_config=ExecutionConfig(device_memory_bytes=None),
        initial_nodes={21: "solo"},
        edges={"solo": {"term": 21}},
    )
    flat_params = model._process_params(params={"discount_factor": 1.0})
    logger = get_logger(log_level="debug")

    assert model.ages is not None
    with pytest.raises(InvalidStateTransitionProbabilitiesError):
        validate_state_transitions_all_periods(
            regimes=model._regimes,
            flat_params=flat_params,
            ages=model.ages,
            logger=logger,
        )


def test_validate_transitions_sweeps_every_action_and_matches_solve() -> None:
    """A law valid at the first action still fails the no-solve public check."""
    model, params = _build_action_dependent_model()
    with pytest.raises(InvalidRegimeTransitionProbabilitiesError) as preflight:
        model.validate_transitions(params=params)
    with pytest.raises(InvalidRegimeTransitionProbabilitiesError) as solve:
        model.solve(params=params, log_level="off")
    assert str(preflight.value) == str(solve.value)


@pytest.mark.parametrize(
    ("age", "next_age", "span"),
    [
        (jnp.int32(25), jnp.int32(26), "between ages 25 and 26"),
        (jnp.asarray(25.0), jnp.asarray(26.0), "between ages 25 and 26"),
        (jnp.asarray(25.25), jnp.asarray(91 / 3), "between ages 25.25 and 30.33"),
    ],
    ids=["int", "whole-float", "fraction"],
)
def test_error_names_ages_as_integers_when_whole_else_two_decimals(
    *, age: ScalarInt | ScalarFloat, next_age: ScalarInt | ScalarFloat, span: str
) -> None:
    probs = frozendict({"working_life": jnp.array([1.5, -0.5])})
    with pytest.raises(InvalidRegimeTransitionProbabilitiesError) as error:
        _validate_regime_transition_probs(
            regime_transition_probs=probs,
            regime_order=("working_life", "retirement", "dead"),
            active_regimes_next_period=("working_life",),
            regime_name="working_life",
            age=age,
            next_age=next_age,
        )
    assert f"from 'working_life' {span} contain" in str(error.value)
