"""Test that a custom Koopmans aggregator can be used in a model."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import jax.numpy as jnp
import numpy as np
import pandas as pd
from numpy.testing import assert_array_equal

from _lcm.regime_building.finalize import finalize_regimes
from lcm import (
    AgeGrid,
    CESAggregator,
    DeterministicTransition,
    DiscreteGrid,
    ExecutionConfig,
    LinearAggregator,
    LinearExpectation,
    LinSpacedGrid,
    Model,
    Phased,
    PowerMean,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.regime import Regime as UserRegime
from lcm.regime import StateEntry, StateTransitionEntry
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    FunctionName,
    Period,
    ScalarInt,
    StateName,
    UserFacingRegimeParamsTemplate,
    UserFunction,
    _UserFacingTemplateNode,
)
from tests.conftest import bind_laws


@categorical(ordered=False)
class LaborSupply:
    work: ScalarInt
    retire: ScalarInt


@categorical(ordered=False)
class RegimeId:
    working_life: ScalarInt
    dead: ScalarInt


def utility(
    *, consumption: ContinuousAction, is_working: BoolND, disutility_of_work: float
) -> FloatND:
    # Multiplicative disutility ensures positive utility for CES aggregator
    work_factor = jnp.where(is_working, 1.0 / (1.0 + disutility_of_work), 1.0)
    return consumption * work_factor


def labor_income(is_working: BoolND) -> FloatND:
    return jnp.where(is_working, 1.5, 0.0)


def is_working(labor_supply: DiscreteAction) -> BoolND:
    return labor_supply == LaborSupply.work


def next_wealth(
    *,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    labor_income: FloatND,
) -> ContinuousState:
    return wealth - consumption + labor_income


def next_regime(*, age: float, final_age_alive: float) -> ScalarInt:
    return jnp.where(age >= final_age_alive, RegimeId.dead, RegimeId.working_life)


def borrowing_constraint(
    *, consumption: ContinuousAction, wealth: ContinuousState
) -> BoolND:
    return consumption <= wealth


def ces_W(
    *,
    utility: float,
    CE: float,
    discount_factor: float,
    ies: float,
) -> float:
    rho = 1 - ies
    return ((1 - discount_factor) * utility**rho + discount_factor * CE**rho) ** (
        1 / rho
    )


START_AGE = 0
N_PERIODS = 4
FINAL_AGE_ALIVE = START_AGE + N_PERIODS - 2  # = 2


@categorical(ordered=False)
class PrefType:
    type_0: ScalarInt
    type_1: ScalarInt
    type_2: ScalarInt


def discount_factor_from_type(
    *,
    pref_type: DiscreteState,
    discount_factor_by_type: FloatND,
) -> FloatND:
    """Index a per-type discount factor Series by the pref_type state.

    Wiring this as `functions["discount_factor"]` exercises pylcm's
    ability to resolve a `W` argument from a DAG function output when
    the name is not in `states_actions_params`.
    """
    return discount_factor_by_type[pref_type]


def _make_model(
    *, custom_W: UserFunction | None = None, with_pref_type: bool = False
) -> Model:
    """Create a simple model, optionally with a custom `W` and pref_type state.

    When `with_pref_type=True`, the working-life regime gains a
    `pref_type` discrete state (three categories) and
    wires `discount_factor` as a DAG function that indexes
    `discount_factor_by_type` by the state. This exercises the
    "DAG output feeds `W`" path in pylcm's Q_and_F — and relies on
    `_validate_all_variables_used` treating aggregator-DAG targets as reachable
    so `pref_type` counts as used without any workaround in `utility`.
    """
    functions: dict[FunctionName, UserFunction] = {
        "utility": utility,
        "labor_income": labor_income,
        "is_working": is_working,
    }
    if with_pref_type:
        functions["discount_factor"] = discount_factor_from_type

    working_life_states: dict[StateName, StateEntry] = {
        "wealth": LinSpacedGrid(start=0.5, stop=10, n_points=30),
    }
    working_life_state_transitions: dict[StateName, StateTransitionEntry] = {
        "wealth": next_wealth,
    }
    dead_states: dict[StateName, StateEntry] = {}
    if with_pref_type:
        working_life_states["pref_type"] = DiscreteGrid(category_class=PrefType)
        working_life_state_transitions["pref_type"] = fixed_transition("pref_type")
        dead_states["pref_type"] = DiscreteGrid(category_class=PrefType)

    working_life_regime = UserRegime(
        actions={
            "labor_supply": DiscreteGrid(category_class=LaborSupply),
            "consumption": LinSpacedGrid(start=0.5, stop=10, n_points=50),
        },
        states=working_life_states,
        state_transitions=working_life_state_transitions,
        constraints={"borrowing_constraint": borrowing_constraint},
        functions=functions,
        koopmans_aggregator=custom_W,
    )

    # Terminal regime: when pref_type is declared as a state across
    # regimes, dead_utility must reference it so pylcm's state-usage
    # check accepts the declaration (terminal regimes have no aggregator,
    # so the aggregator-DAG reachability fix does not apply here).
    if with_pref_type:

        def dead_utility(pref_type: DiscreteState) -> FloatND:  # noqa: ARG001
            return jnp.asarray(0.0)
    else:

        def dead_utility() -> float:
            return 0.0

    dead_regime = UserRegime(
        functions={"utility": dead_utility},
        states=dead_states,
    )

    return Model(
        regimes={"working_life": working_life_regime, "dead": dead_regime},
        ages=AgeGrid(start=START_AGE, inclusive_stop=FINAL_AGE_ALIVE + 1, step="Y"),
        regime_id_class=RegimeId,
        execution_config=ExecutionConfig(axis_widths={"cell": 1}),
        initial_nodes={0: "working_life"},
        edges={
            "working_life": Transition(
                targets={"working_life": (0, 1), "dead": (0, 1, 2)},
                law=DeterministicTransition(func=next_regime),
            )
        },
    )


def test_custom_ces_aggregator_differs_from_default() -> None:
    """A CES aggregator with ies != 1 should produce different value functions."""
    model_default = _make_model()
    model_ces = _make_model(custom_W=ces_W)

    params_default = {
        "discount_factor": 0.95,
        "working_life": {"utility": {"disutility_of_work": 0.5}},
        "final_age_alive": FINAL_AGE_ALIVE,
    }
    params_ces = {
        "working_life": {
            "koopmans_aggregator": {"discount_factor": 0.95, "ies": 0.5},
            "utility": {"disutility_of_work": 0.5},
        },
        "dead": {},
        "final_age_alive": FINAL_AGE_ALIVE,
    }

    V_default = model_default.solve(log_level="debug", params=params_default).values
    V_ces = model_ces.solve(log_level="debug", params=params_ces).values

    # The value functions should differ because the aggregation rule differs
    has_difference = False
    for period in V_default:
        for regime_name in V_default[period]:
            if not jnp.allclose(
                V_default[period][regime_name], V_ces[period][regime_name]
            ):
                has_difference = True
                break

    assert has_difference, (
        "CES and default aggregator should produce different value functions"
    )


def _zero_utility() -> float:
    return 0.0


def _always_to_a() -> frozendict[str, float]:
    return frozendict({"a": 1.0})


def test_default_H_injected_for_non_terminal() -> None:
    """The model-level aggregator is injected on the non-terminal finalized regime."""
    regime = UserRegime(functions={"utility": _zero_utility})
    finalized = finalize_regimes(
        user_regimes=frozendict({"regime": regime}),
        laws=bind_laws({"regime": _always_to_a}),
        derived_categoricals=frozendict(),
        koopmans_aggregator=LinearAggregator(),
        certainty_equivalent=LinearExpectation(),
    )["regime"]
    assert finalized.koopmans_aggregator == LinearAggregator()


def test_default_W_not_injected_for_terminal() -> None:
    """Terminal regimes have no continuation, so they get no aggregator."""
    r = UserRegime(functions={"utility": _zero_utility})
    finalized = finalize_regimes(
        user_regimes=frozendict({"regime": r}),
        laws=bind_laws({"regime": None}),
        derived_categoricals=frozendict(),
        koopmans_aggregator=LinearAggregator(),
        certainty_equivalent=LinearExpectation(),
    )["regime"]
    assert finalized.koopmans_aggregator is None


def test_custom_W_not_overwritten() -> None:
    """A regime-level aggregator survives finalization."""

    def my_W(*, utility: float, CE: float) -> float:
        return utility + CE

    r = UserRegime(
        functions={"utility": _zero_utility},
        koopmans_aggregator=my_W,
    )
    finalized = finalize_regimes(
        user_regimes=frozendict({"regime": r}),
        laws=bind_laws({"regime": _always_to_a}),
        derived_categoricals=frozendict(),
        koopmans_aggregator=LinearAggregator(),
        certainty_equivalent=LinearExpectation(),
    )["regime"]
    assert finalized.koopmans_aggregator is my_W


def test_params_template_includes_W() -> None:
    """The default aggregator's `discount_factor` surfaces in the template."""
    model = _make_model()
    template = model._params_template
    assert "discount_factor" in template["working_life"]["koopmans_aggregator"]


def test_params_template_custom_W() -> None:
    """A custom aggregator's params should appear in the template."""
    model = _make_model(custom_W=ces_W)
    template = model._params_template
    assert "discount_factor" in template["working_life"]["koopmans_aggregator"]
    assert "ies" in template["working_life"]["koopmans_aggregator"]


def test_terminal_regime_value_unchanged_by_W() -> None:
    """Terminal regimes have no aggregator, so varying it leaves their values alone."""
    model_default = _make_model()
    model_ces = _make_model(custom_W=ces_W)

    params_default = {
        "discount_factor": 0.95,
        "working_life": {"utility": {"disutility_of_work": 0.5}},
        "final_age_alive": FINAL_AGE_ALIVE,
    }
    params_ces = {
        "working_life": {
            "koopmans_aggregator": {"discount_factor": 0.95, "ies": 0.5},
            "utility": {"disutility_of_work": 0.5},
        },
        "dead": {},
        "final_age_alive": FINAL_AGE_ALIVE,
    }

    V_default = model_default.solve(log_level="debug", params=params_default).values
    V_ces = model_ces.solve(log_level="debug", params=params_ces).values

    # Last period is terminal — value functions should be identical
    last_period = max(V_default.keys())
    assert_array_equal(
        V_default[last_period]["dead"],
        V_ces[last_period]["dead"],
    )


# DAG-output feeds `W`: `discount_factor` computed by a DAG function that
# indexes a per-type Series by the `pref_type` state.


def test_model_constructs_when_state_reachable_only_via_w_dag() -> None:
    """State reached only via the aggregator's DAG deps passes the usage check.

    `pref_type` is used by `discount_factor_from_type`, whose output
    feeds the default `W`. `utility` / `feasibility` / transitions do
    not reference `pref_type`. The state-usage walk treats aggregator-DAG
    targets as reachable, so this must not raise "states defined but never
    used".
    """
    _make_model(with_pref_type=True)


def test_dag_output_feeds_default_h_monotone_in_discount_factor() -> None:
    """Higher per-type discount factor ⇒ higher value function.

    The working-life regime uses the default `W` (which expects a scalar
    `discount_factor`). That scalar is produced by a DAG function that
    indexes `discount_factor_by_type` by the `pref_type` state. This
    only works if pylcm's Q_and_F resolves `W` arguments from DAG
    function outputs when they are not in `states_actions_params`.
    """
    model = _make_model(with_pref_type=True)

    params = {
        "discount_factor_by_type": jnp.array([0.7, 0.85, 0.99]),
        "working_life": {"utility": {"disutility_of_work": 0.5}},
        "final_age_alive": FINAL_AGE_ALIVE,
    }
    V = model.solve(log_level="debug", params=params).values

    # Pick a non-terminal period; slice each pref_type.
    non_terminal_periods = [p for p in V if p < max(V.keys())]
    assert non_terminal_periods
    for period in non_terminal_periods:
        # Shape is (..., n_pref_type, 1), the last axis the single member. Compare
        # averages across the other axes so the comparison is robust to the grid
        # layout.
        v = V[period]["working_life"][..., 0]
        # pref_type is the innermost batched state ⇒ last axis of the member slice.
        v_type_0 = jnp.mean(v[..., 0])
        v_type_1 = jnp.mean(v[..., 1])
        v_type_2 = jnp.mean(v[..., 2])
        assert v_type_0 < v_type_1 < v_type_2, (
            f"Expected V monotone in discount factor at period {period}; "
            f"got {v_type_0:.4f} < {v_type_1:.4f} < {v_type_2:.4f}"
        )


# `W`'s permissive kwarg contract: it may name any argument supported by
# regime functions — states, actions, flat params, or DAG-output
# functions. The following tests lock that contract in.


def wealth_W(
    *,
    utility: float,
    CE: float,
    discount_factor: float,
    wealth: ContinuousState,
    wealth_weight: float,
) -> FloatND:
    return utility + discount_factor * CE + wealth_weight * wealth


def test_h_consumes_continuous_state() -> None:
    """Solve when `W` names a continuous state; exact lift at the last period.

    Regression guard against a refactor that narrows `_H_accepted_params`
    to reject state names. At the last period where `working_life` is
    active, `CE = 0` (dead utility is zero), so adding
    `wealth_weight * wealth` to `Q` shifts `V` by exactly that term —
    independent of the argmax.
    """
    model = _make_model(custom_W=wealth_W)
    common = {"utility": {"disutility_of_work": 0.5}}
    V_zero = model.solve(
        log_level="debug",
        params={
            "working_life": {
                "koopmans_aggregator": {"discount_factor": 0.95, "wealth_weight": 0.0},
                **common,
            },
            "dead": {},
            "edges": {"working_life": {"final_age_alive": FINAL_AGE_ALIVE}},
        },
    ).values
    V_pos = model.solve(
        log_level="debug",
        params={
            "working_life": {
                "koopmans_aggregator": {"discount_factor": 0.95, "wealth_weight": 0.1},
                **common,
            },
            "dead": {},
            "edges": {"working_life": {"final_age_alive": FINAL_AGE_ALIVE}},
        },
    ).values
    lift_at_terminal = (
        V_pos[FINAL_AGE_ALIVE]["working_life"] - V_zero[FINAL_AGE_ALIVE]["working_life"]
    )[..., 0]
    expected = 0.1 * jnp.linspace(0.5, 10.0, 30)
    assert bool(jnp.allclose(lift_at_terminal, expected, atol=1e-5))


def consumption_W(
    *,
    utility: float,
    CE: float,
    discount_factor: float,
    consumption: ContinuousAction,
    action_weight: float,
) -> FloatND:
    return utility + discount_factor * CE + action_weight * consumption


def test_h_consumes_continuous_action() -> None:
    """`W` may name a continuous action; non-zero weight shifts V.

    Regression guard: when `W` names `consumption`, the scalar at the
    current action-gridpoint is bound at Q evaluation (before argmax).
    A positive `action_weight` therefore shifts `V` relative to the
    `action_weight=0` baseline.
    """
    model = _make_model(custom_W=consumption_W)
    common = {"utility": {"disutility_of_work": 0.5}}
    V_zero = model.solve(
        log_level="debug",
        params={
            "working_life": {
                "koopmans_aggregator": {"discount_factor": 0.95, "action_weight": 0.0},
                **common,
            },
            "dead": {},
            "edges": {"working_life": {"final_age_alive": FINAL_AGE_ALIVE}},
        },
    ).values
    V_pos = model.solve(
        log_level="debug",
        params={
            "working_life": {
                "koopmans_aggregator": {"discount_factor": 0.95, "action_weight": 0.1},
                **common,
            },
            "dead": {},
            "edges": {"working_life": {"final_age_alive": FINAL_AGE_ALIVE}},
        },
    ).values
    non_terminal = [p for p in V_zero if p <= FINAL_AGE_ALIVE]
    assert non_terminal
    diffs_exist = any(
        not jnp.allclose(V_zero[p]["working_life"], V_pos[p]["working_life"])
        for p in non_terminal
    )
    assert diffs_exist, "action_weight>0 must shift V at some working-life period"


def labor_supply_W(
    *,
    utility: float,
    CE: float,
    discount_factor: float,
    labor_supply: DiscreteAction,
    bonus: float,
) -> FloatND:
    return utility + discount_factor * CE + bonus * labor_supply.astype(jnp.float32)


def test_h_consumes_discrete_action() -> None:
    """`W` may name a discrete action; solve compiles and V shapes match baseline.

    Regression guard: discrete action scalars reach `W` via
    `states_actions_params` the same way continuous ones do.
    """
    model = _make_model(custom_W=labor_supply_W)
    V = model.solve(
        log_level="debug",
        params={
            "working_life": {
                "koopmans_aggregator": {"discount_factor": 0.95, "bonus": 0.1},
                "utility": {"disutility_of_work": 0.5},
            },
            "dead": {},
            "final_age_alive": FINAL_AGE_ALIVE,
        },
    ).values
    baseline = (
        _make_model()
        .solve(
            log_level="debug",
            params={
                "discount_factor": 0.95,
                "working_life": {"utility": {"disutility_of_work": 0.5}},
                "final_age_alive": FINAL_AGE_ALIVE,
            },
        )
        .values
    )
    for period in V:
        for regime in V[period]:
            assert V[period][regime].shape == baseline[period][regime].shape


def pref_type_direct_W(
    *,
    utility: float,
    CE: float,
    discount_factor: float,
    pref_type: DiscreteState,
) -> FloatND:
    return utility + discount_factor * CE + 0.1 * pref_type.astype(jnp.float32)


def test_h_consumes_discrete_state() -> None:
    """`W` may name a discrete state directly, without a DAG function of that name.

    Regression guard: `pref_type` reaches `W` as a scalar per
    state-action gridpoint — the same path utility uses.
    `discount_factor` here is still a DAG output
    (`discount_factor_from_type`), proving state-direct and
    DAG-output paths can coexist in one `W`.
    """
    model = _make_model(custom_W=pref_type_direct_W, with_pref_type=True)
    V = model.solve(
        log_level="debug",
        params={
            "discount_factor_by_type": jnp.array([0.7, 0.85, 0.99]),
            "working_life": {"utility": {"disutility_of_work": 0.5}},
            "final_age_alive": FINAL_AGE_ALIVE,
        },
    ).values
    non_terminal = [p for p in V if p <= FINAL_AGE_ALIVE]
    assert non_terminal
    for period in non_terminal:
        v = V[period]["working_life"]
        assert 3 in v.shape, f"Period {period}: pref_type axis missing ({v.shape})"
        assert bool(jnp.all(jnp.isfinite(v)))


def mixed_W(
    *,
    utility: float,
    CE: float,
    discount_factor: float,
    ies: float,
    wealth: ContinuousState,
    consumption: ContinuousAction,
    pref_type: DiscreteState,
) -> FloatND:
    rho = 1 - ies
    u_eff = utility + 1e-3 * wealth
    v_eff = CE + 1e-3 * consumption
    combined = ((1 - discount_factor) * u_eff**rho + discount_factor * v_eff**rho) ** (
        1 / rho
    )
    return combined + 1e-3 * pref_type.astype(jnp.float32)


def test_h_consumes_flat_param_state_action_and_dag_output() -> None:
    """`W` may name a flat param, a state, an action, and a DAG output at once.

    Regression guard: every kwarg-resolution path fires at once —
    `states_actions_params` supplies wealth/consumption/pref_type,
    flat params supply `ies`, the DAG supplies `discount_factor`.
    """
    model = _make_model(custom_W=mixed_W, with_pref_type=True)
    V = model.solve(
        log_level="debug",
        params={
            "discount_factor_by_type": jnp.array([0.7, 0.85, 0.99]),
            "working_life": {
                "koopmans_aggregator": {"ies": 0.5},
                "utility": {"disutility_of_work": 0.5},
            },
            "final_age_alive": FINAL_AGE_ALIVE,
        },
    ).values
    for period in V:
        if "working_life" in V[period]:
            v = V[period]["working_life"]
            assert bool(jnp.all(jnp.isfinite(v))), (
                f"Non-finite working_life V at period {period}"
            )
            assert 3 in v.shape


@categorical(ordered=False)
class _AgeIndexedRegimeId:
    alive: ScalarInt
    dead: ScalarInt


def _wealth_after_consumption(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _consumption_utility(consumption: ContinuousAction) -> FloatND:
    return consumption


def _wealth_bequest(wealth: ContinuousState) -> FloatND:
    return wealth + 1.0


def _alive_before_age_41(age: float) -> ScalarInt:
    return jnp.where(age < 41, _AgeIndexedRegimeId.alive, _AgeIndexedRegimeId.dead)


def _alive_before_age_1(age: float) -> ScalarInt:
    return jnp.where(age < 1, _AgeIndexedRegimeId.alive, _AgeIndexedRegimeId.dead)


def _W_age_varying_discount(
    *, utility: FloatND, CE: FloatND, discount_factor: FloatND, period: Period
) -> FloatND:
    """Read an age-labelled discount factor from its normalized period position."""
    return utility + discount_factor[period] * CE


@dataclass(frozen=True, kw_only=True)
class _AgeVaryingDiscountAggregator:
    """The same aggregator, written as a callable specification object."""

    def __call__(
        self, *, utility: FloatND, CE: FloatND, discount_factor: FloatND, period: Period
    ) -> FloatND:
        return utility + discount_factor[period] * CE


def _solve_with_age_varying_discount(
    koopmans_aggregator: UserFunction | Phased,
) -> FloatND:
    """Solve a two-regime model whose discount factor is a `Series` over ages."""
    wealth = LinSpacedGrid(start=1.0, stop=10.0, n_points=5)
    alive = UserRegime(
        states={"wealth": wealth},
        state_transitions={"wealth": _wealth_after_consumption},
        actions={"consumption": LinSpacedGrid(start=0.1, stop=1.0, n_points=4)},
        functions={"utility": _consumption_utility},
        koopmans_aggregator=koopmans_aggregator,
    )
    dead = UserRegime(
        states={"wealth": wealth},
        functions={"utility": _wealth_bequest},
    )
    model = Model(
        regimes={"dead": dead, "alive": alive},
        ages=AgeGrid(start=40, inclusive_stop=42, step="Y"),
        regime_id_class=_AgeIndexedRegimeId,
        initial_nodes={40: "alive"},
        edges={
            "alive": Transition(
                targets={"alive": 40, "dead": (40, 41)},
                law=DeterministicTransition(func=_alive_before_age_41),
            )
        },
    )
    discount_factor = pd.Series(
        [0.99, 0.90, 0.80], index=pd.Index([40.0, 41.0, 42.0], name="age")
    )
    params = {"alive": {"koopmans_aggregator": {"discount_factor": discount_factor}}}
    return model.solve(params=params, log_level="debug").values[0]["alive"]


def test_callable_object_aggregator_indexing_a_series_matches_the_function_form() -> (
    None
):
    """A callable-object aggregator resolves a `Series` parameter like a function.

    The `Series` is scattered into an array along the axis its subscript
    names, which the engine reads off the aggregator's body — for a callable
    object, the body of its `__call__`.
    """
    assert_array_equal(
        np.asarray(_solve_with_age_varying_discount(_AgeVaryingDiscountAggregator())),
        np.asarray(_solve_with_age_varying_discount(_W_age_varying_discount)),
    )


def _solve_with_aggregator_slot(
    *, koopmans_aggregator: UserFunction | Phased, aggregator_params: dict[str, float]
) -> tuple[Mapping[str, _UserFacingTemplateNode], FloatND]:
    """Return the aggregator params template and `alive`'s first V array."""
    wealth = LinSpacedGrid(start=1.0, stop=10.0, n_points=5)
    alive = UserRegime(
        states={"wealth": wealth},
        state_transitions={"wealth": _wealth_after_consumption},
        actions={"consumption": LinSpacedGrid(start=0.1, stop=1.0, n_points=4)},
        functions={"utility": _consumption_utility},
        koopmans_aggregator=koopmans_aggregator,
        certainty_equivalent=PowerMean(),
    )
    dead = UserRegime(
        states={"wealth": wealth},
        functions={"utility": _wealth_bequest},
    )
    model = Model(
        regimes={"dead": dead, "alive": alive},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_AgeIndexedRegimeId,
        initial_nodes={0: "alive"},
        edges={
            "alive": Transition(
                targets={"alive": 0, "dead": (0, 1)},
                law=DeterministicTransition(func=_alive_before_age_1),
            )
        },
    )
    template = dict(
        cast("dict[str, UserFacingRegimeParamsTemplate]", model.get_params_template())[
            "alive"
        ]["koopmans_aggregator"]
    )
    params = {
        "alive": {
            "koopmans_aggregator": aggregator_params,
            "certainty_equivalent": {"risk_aversion": 2.0},
        }
    }
    return template, model.solve(params=params, log_level="debug").values[0]["alive"]


_PHASED_AGGREGATOR_PARAMS = {
    "discount_factor": 0.95,
    "intertemporal_elasticity_of_substitution": 0.8,
}


def test_phased_aggregator_objects_declare_the_union_of_their_parameters() -> None:
    """`Phased` over two aggregator objects surfaces both variants' parameters."""
    template, _ = _solve_with_aggregator_slot(
        koopmans_aggregator=Phased(solve=LinearAggregator(), simulate=CESAggregator()),
        aggregator_params=_PHASED_AGGREGATOR_PARAMS,
    )
    assert set(template) == set(_PHASED_AGGREGATOR_PARAMS)


def test_phased_aggregator_objects_solve_with_the_solve_variant() -> None:
    """Backward induction uses the `solve` variant of a phased aggregator slot."""
    _, phased_V_arr = _solve_with_aggregator_slot(
        koopmans_aggregator=Phased(solve=LinearAggregator(), simulate=CESAggregator()),
        aggregator_params=_PHASED_AGGREGATOR_PARAMS,
    )
    _, bare_V_arr = _solve_with_aggregator_slot(
        koopmans_aggregator=LinearAggregator(),
        aggregator_params={"discount_factor": 0.95},
    )
    assert_array_equal(np.asarray(phased_V_arr), np.asarray(bare_V_arr))
