"""A Markov state declaring a fixed component solves as the hand-split model does.

The toy state `kind_health` codes (kind, health) as `2 * kind + health`; the law keeps
`kind` and moves `health`. Declaring `fixed_component` must give the value function
of the model in which `kind` is its own identity-law state, and carry the state as a
group axis and a within-group axis instead of one axis over every code.
"""

import importlib
import logging
from collections.abc import Callable, Mapping
from typing import Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from _lcm.regime_building.fixed_components import _restricted_law
from _lcm.regime_building.next_state import _DiscreteStochasticNextState
from _lcm.simulation.transitions import transition_random_addresses
from lcm import (
    AgeGrid,
    DeterministicTransition,
    DiscreteGrid,
    ExecutionConfig,
    JointTransition,
    LinSpacedGrid,
    Model,
    Phased,
    Regime,
    StochasticTransition,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.exceptions import (
    InvalidStateTransitionProbabilitiesError,
    RegimeInitializationError,
)
from lcm.params import UserMappingLeaf
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteState,
    FloatND,
    IntND,
    RegimeName,
    ScalarFloat,
    ScalarInt,
    UserFunction,
    UserInitialConditions,
)
from tests.conftest import DECIMAL_PRECISION, assert_agrees_to_ulp


def _assert_independent_values_agree(
    *, got: NDArray[np.floating], expected: NDArray[np.floating]
) -> None:
    """Compare value metadata exactly and allow five array-scale ULPs."""
    assert (got.shape, got.dtype) == (expected.shape, expected.dtype)
    assert_agrees_to_ulp(
        got=got,
        expected=expected,
        n_ulp=5,
        operand_magnitude=float(
            np.abs(expected[np.isfinite(expected)]).max(initial=0.0)
        ),
    )


@categorical(ordered=False)
class _RegimeId:
    alive: ScalarInt
    dead: ScalarInt


@categorical(ordered=False)
class _KindHealth:
    k0_h0: ScalarInt
    k0_h1: ScalarInt
    k1_h0: ScalarInt
    k1_h1: ScalarInt


@categorical(ordered=False)
class _Kind:
    k0: ScalarInt
    k1: ScalarInt


@categorical(ordered=False)
class _Health:
    h0: ScalarInt
    h1: ScalarInt


_HEALTH_LAW = jnp.array([[[0.9, 0.1], [0.3, 0.7]], [[0.6, 0.4], [0.2, 0.8]]])


def _utility(
    *,
    consumption: ContinuousAction,
    wealth: ContinuousState,
    kind_health: DiscreteState,
) -> FloatND:
    return jnp.log(consumption) + 0.1 * kind_health + 0.01 * wealth


def _next_kind_health(kind_health: DiscreteState) -> FloatND:
    kind, health = kind_health // 2, kind_health % 2
    within = _HEALTH_LAW[kind, health]
    return jnp.where(jnp.arange(4) // 2 == kind, within[jnp.arange(4) % 2], 0.0)


def _code_view(kind_health: DiscreteState) -> DiscreteState:
    return kind_health


def _nested_code_view(code_view: DiscreteState) -> DiscreteState:
    return code_view


def _next_kind_health_via_helper(code_view: DiscreteState) -> FloatND:
    return _next_kind_health(code_view)


def _next_kind_health_via_chain(nested_code_view: DiscreteState) -> FloatND:
    return _next_kind_health(nested_code_view)


def _constant_code_probabilities() -> FloatND:
    return jnp.full(4, 0.25)


def _next_health(*, kind: DiscreteState, kind_health: DiscreteState) -> FloatND:
    return _HEALTH_LAW[kind, kind_health]


def _original_code(*, kind: DiscreteState, kind_health: DiscreteState) -> DiscreteState:
    return 2 * kind + kind_health


def _split_utility(
    *,
    consumption: ContinuousAction,
    wealth: ContinuousState,
    original_code: DiscreteState,
) -> FloatND:
    return _utility(consumption=consumption, wealth=wealth, kind_health=original_code)


def _feasible(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
    return consumption <= wealth


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption + 2


def _next_regime(age: float) -> ScalarInt:
    return jnp.where(age < 2, _RegimeId.alive, _RegimeId.dead)


def _zero_utility() -> float:
    return 0.0


def _unit_helper() -> float:
    return 1.0


def _kind_and_group_utility(
    *, kind_health: DiscreteState, kind_health_fixed: DiscreteState
) -> FloatND:
    return 1.0 * kind_health + kind_health_fixed


def _reset_kind_health() -> DiscreteState:
    return jnp.asarray(0, dtype=jnp.int32)


def _always_feasible() -> BoolND:
    return jnp.ones((), dtype=bool)


def _model(
    *,
    factored: bool,
    fixed_component: tuple[int, ...] | None = (0, 0, 1, 1),
    sharded: bool = False,
    law_dependency: Literal["direct", "helper", "chain"] = "direct",
    enable_jit: bool = True,
    law: Callable[..., FloatND] | None = None,
) -> Model:
    model_states: dict[str, DiscreteGrid] = {}
    model_laws = {}
    if factored:
        states = {"kind_health": DiscreteGrid(category_class=_KindHealth)}
        laws = {
            "kind_health": StochasticTransition(
                func=law
                or {
                    "direct": _next_kind_health,
                    "helper": _next_kind_health_via_helper,
                    "chain": _next_kind_health_via_chain,
                }[law_dependency],
                fixed_component=fixed_component,
            )
        }
        functions = {}
        if law_dependency != "direct":
            functions["code_view"] = _code_view
        if law_dependency == "chain":
            functions["nested_code_view"] = _nested_code_view
    else:
        # Couple the hand split through the same authored state innovation.
        states = {"kind_health": DiscreteGrid(category_class=_Health)}
        laws = {"kind_health": StochasticTransition(func=_next_health)}
        model_states = {"kind": DiscreteGrid(category_class=_Kind)}
        model_laws = {"kind": fixed_transition("kind")}
        functions = {"utility": _split_utility, "original_code": _original_code}
    return Model(
        regimes={
            "dead": Regime(functions={"utility": _zero_utility}),
            "alive": Regime(
                states={
                    "wealth": LinSpacedGrid(start=1, stop=10, n_points=5),
                    **states,
                },
                actions={"consumption": LinSpacedGrid(start=1, stop=3, n_points=3)},
                functions={"utility": _utility, **functions},
                constraints={"feasible": _feasible},
                state_transitions={
                    "wealth": _next_wealth,
                    **laws,
                },
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=4, step="Y"),
        regime_id_class=_RegimeId,
        enable_jit=enable_jit,
        states=model_states,
        state_transitions=model_laws,
        execution_config=ExecutionConfig(
            # Eager execution cannot infer compiler-derived memory admission.
            device_memory_bytes="device" if enable_jit else None,
            sharded_states=(("kind_health_fixed" if factored else "kind"),)
            if sharded
            else (),
        ),
        initial_nodes={0: ("alive", "dead")},
        edges={
            "alive": Transition(
                targets={"alive": (0, 1), "dead": (0, 1, 2)},
                law=DeterministicTransition(func=_next_regime),
            )
        },
    )


def _values(model: Model) -> dict[tuple[int, RegimeName], np.ndarray]:
    solution = model.solve(params={"discount_factor": 0.95}, log_level="off")
    return {
        (period, regime): np.asarray(v)
        for period, by_regime in solution.values.items()
        for regime, v in by_regime.items()
    }


def test_fixed_component_carries_group_and_position_as_separate_axes() -> None:
    """The alive value function has a position axis and a group axis, not 4 codes."""
    values = _values(_model(factored=True))
    assert values[(0, "alive")].shape == (2, 2, 5, 1)


def test_fixed_component_solve_equals_the_hand_split_model() -> None:
    """Declaring the fixed component reproduces the hand-split value functions."""
    factored, split = _values(_model(factored=True)), _values(_model(factored=False))
    assert factored.keys() == split.keys()
    for key, expected in split.items():
        _assert_independent_values_agree(got=factored[key], expected=expected)


def test_fixed_component_rejects_unequal_groups() -> None:
    """Groups of different sizes cannot share one within-group axis."""
    with pytest.raises(RegimeInitializationError, match="equal size"):
        _model(factored=True, fixed_component=(0, 0, 0, 1))


def test_fixed_component_preserves_original_lottery_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Linear expectation retains every original code slot, including zero weights."""
    module = importlib.import_module("_lcm.regime_building.Q_and_F")
    original = module.zero_safe_average
    observed: set[tuple[int, ...]] = set()

    def record_support(
        *,
        a: FloatND,
        weights: FloatND,
        shifts: IntND | None,
        axis: int | None = None,
    ) -> FloatND:
        observed.add(weights.shape)
        return original(a=a, weights=weights, shifts=shifts, axis=axis)

    monkeypatch.setattr(module, "zero_safe_average", record_support)
    _model(factored=True, enable_jit=False).solve(
        params={"discount_factor": 0.95}, log_level="off"
    )
    assert observed == {(4,)}


def test_fixed_component_is_shardable_like_the_hand_split_model() -> None:
    """Naming the fixed component in `sharded_states` solves as the sharded split."""
    factored = _values(_model(factored=True, sharded=True))
    split = _values(_model(factored=False, sharded=True))
    assert factored.keys() == split.keys()
    for key, expected in split.items():
        _assert_independent_values_agree(got=factored[key], expected=expected)


def _initial(*, factored: bool, as_frame: bool) -> UserInitialConditions | pd.DataFrame:
    code = np.arange(8) % 4
    common = {"wealth": np.linspace(1.0, 10.0, 8), "age": np.zeros(8)}
    if as_frame:
        kind_health = np.array(["k0_h0", "k0_h1", "k1_h0", "k1_h1"])[code]
        parts = (
            {"kind_health": kind_health}
            if factored
            else {
                "kind": np.array(["k0", "k1"])[code // 2],
                "kind_health": np.array(["h0", "h1"])[code % 2],
            }
        )
        return pd.DataFrame(common | parts | {"regime_name": ["alive"] * 8})
    parts = (
        {"kind_health": code}
        if factored
        else {"kind": code // 2, "kind_health": code % 2}
    )
    return {
        name: jnp.asarray(value)
        for name, value in (common | parts | {"regime_id": np.zeros(8, int)}).items()
    }


def _simulated_value(
    *,
    factored: bool,
    as_frame: bool,
    law_dependency: Literal["direct", "helper", "chain"] = "direct",
    enable_jit: bool = True,
) -> np.ndarray:
    model = _model(
        factored=factored, law_dependency=law_dependency, enable_jit=enable_jit
    )
    params = {"discount_factor": 0.95}
    result = model.simulate(
        params=params,
        solution=model.solve(params=params, log_level="off"),
        initial_conditions=_initial(factored=factored, as_frame=as_frame),
        seed=1,
        log_level="off",
    )
    return np.asarray(result.to_dataframe()["value"])


@pytest.mark.parametrize("as_frame", [False, True])
def test_fixed_component_simulates_from_the_declared_code(*, as_frame: bool) -> None:
    """Initial conditions name the declared state and simulate as the hand split."""
    _assert_independent_values_agree(
        got=_simulated_value(factored=True, as_frame=as_frame),
        expected=_simulated_value(factored=False, as_frame=as_frame),
    )


def _code_utility(kind_health: DiscreteState) -> FloatND:
    return 1.0 * kind_health


def _two_code_utility(*, kind_health: DiscreteState, other: DiscreteState) -> FloatND:
    return 1.0 * kind_health + 10.0 * other


@pytest.mark.parametrize("form", ["local", "model", "per_target", "phased"])
@pytest.mark.parametrize("terminal_carries", [False, True])
def test_fixed_component_lowering_covers_declarations_and_terminal(
    *, form: str, terminal_carries: bool
) -> None:
    """Each declaration lowers every carrier and preserves public initial values."""
    law = StochasticTransition(func=_next_kind_health, fixed_component=(0, 0, 1, 1))
    grid = DiscreteGrid(category_class=_KindHealth)
    local_states = {"kind_health": grid}
    local_laws = {"kind_health": law}
    model_states, model_laws = {}, {}
    if form == "model":
        model_states, model_laws = local_states, local_laws
        local_states, local_laws = {}, {}
    elif form == "per_target":
        local_laws = {"kind_health": {"dead": law}}
    elif form == "phased":
        local_laws = {"kind_health": Phased(solve=law, simulate=law)}
    if not terminal_carries and form == "per_target":
        local_laws = {"kind_health": {"alive": law}}
    alive = Regime(
        states=local_states,
        state_transitions=local_laws,
        functions={"utility": _code_utility},
    )
    dead = Regime(
        states={"kind_health": grid} if terminal_carries and form != "model" else {},
        functions={"utility": _code_utility}
        if terminal_carries
        else {"utility": _zero_utility},
    )
    model = Model(
        regimes={"dead": dead, "alive": alive},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_RegimeId,
        states=model_states,
        state_transitions=model_laws,
        initial_nodes={0: "alive"},
        edges={"alive": {"dead": 0}}
        if terminal_carries
        else {
            "alive": Transition(
                targets={"alive": 0, "dead": (0, 1)},
                law=DeterministicTransition(func=_next_regime),
            )
        },
    )
    assert {"kind_health_rest", "kind_health_fixed"} <= model.user_regimes[
        "alive"
    ].states.keys()
    if terminal_carries:
        assert {"kind_health_rest", "kind_health_fixed"} <= model.user_regimes[
            "dead"
        ].states.keys()


@pytest.mark.parametrize("helper_name", ["unused", "kind_health"])
def test_fixed_component_lowering_keeps_unread_user_helper_validation(
    *, helper_name: str
) -> None:
    """Generated reconstruction does not exempt a terminal's declared helpers."""
    with pytest.raises(
        RegimeInitializationError, match=rf"dead.*unread.*{helper_name}"
    ):
        Model(
            regimes={
                "dead": Regime(
                    functions={"utility": _zero_utility, helper_name: _unit_helper}
                ),
                "alive": Regime(
                    states={"kind_health": DiscreteGrid(category_class=_KindHealth)},
                    state_transitions={
                        "kind_health": StochasticTransition(
                            func=_next_kind_health, fixed_component=(0, 0, 1, 1)
                        )
                    },
                    functions={"utility": _code_utility},
                ),
            },
            ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
            regime_id_class=_RegimeId,
            initial_nodes={0: "alive"},
            edges={"alive": {"dead": 0}},
        )


@pytest.mark.parametrize("inactive", [None, np.nan, "irrelevant"])
@pytest.mark.parametrize("reverse", [False, True])
def test_fixed_component_initial_labels_are_scoped_to_the_initial_regime(
    *, inactive: float | str | None, reverse: bool
) -> None:
    """Rows in a state-absent regime do not require that state's label."""
    model = _model(factored=True)
    frame = pd.DataFrame(
        {
            "regime_name": ["alive", "dead"],
            "age": [0.0, 0.0],
            "wealth": [2.0, np.nan],
            "kind_health": ["k0_h1", inactive],
        }
    )
    if reverse:
        frame = frame.iloc[::-1].reset_index(drop=True)
    original = frame.copy(deep=True)
    result = model.simulate(
        params={"discount_factor": 0.95},
        initial_conditions=frame,
        seed=1,
        log_level="off",
    ).to_dataframe()
    pd.testing.assert_frame_equal(frame, original)
    reference_frame = frame.drop(columns="kind_health").assign(
        kind=frame["regime_name"].map({"alive": "k0"}),
        kind_health=frame["regime_name"].map({"alive": "h1"}),
    )
    reference = (
        _model(factored=False)
        .simulate(
            params={"discount_factor": 0.95},
            initial_conditions=reference_frame,
            seed=1,
            log_level="off",
        )
        .to_dataframe()
    )
    _assert_independent_values_agree(
        got=result["value"].to_numpy(), expected=reference["value"].to_numpy()
    )


def test_fixed_component_rejects_an_occupied_model_state_name() -> None:
    """A user state cannot alias the generated fixed coordinate."""
    with pytest.raises(RegimeInitializationError, match="kind_health_fixed"):
        Model(
            regimes={
                "dead": Regime(functions={"utility": _zero_utility}),
                "alive": Regime(
                    states={"kind_health": DiscreteGrid(category_class=_KindHealth)},
                    state_transitions={
                        "kind_health": StochasticTransition(
                            func=_next_kind_health, fixed_component=(0, 0, 1, 1)
                        )
                    },
                    functions={"utility": _kind_and_group_utility},
                ),
            },
            states={"kind_health_fixed": DiscreteGrid(category_class=_Kind)},
            state_transitions={
                "kind_health_fixed": fixed_transition("kind_health_fixed")
            },
            ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
            regime_id_class=_RegimeId,
            initial_nodes={0: "alive"},
            edges={"alive": {"dead": 0}},
        )


@pytest.mark.parametrize("as_frame", [False, True])
@pytest.mark.parametrize("state_absent", [False, True])
def test_fixed_component_public_validation_accepts_original_observations(
    *,
    as_frame: bool,
    state_absent: bool,
) -> None:
    """Validation and feasibility share the original-state input contract."""
    model = _model(factored=True)
    if as_frame:
        initial = pd.DataFrame(
            {
                "regime_name": ["dead"] if state_absent else ["alive", "dead"],
                "age": [0.0] if state_absent else [0.0, 0.0],
            }
        )
        if not state_absent:
            initial["wealth"] = [2.0, np.nan]
            initial["kind_health"] = ["k0_h1", "irrelevant"]
    else:
        initial = {
            "regime_id": jnp.array([1] if state_absent else [0, 1]),
            "age": jnp.zeros(1 if state_absent else 2),
        }
        if not state_absent:
            initial.update(
                wealth=jnp.array([2.0, np.nan]),
                kind_health=jnp.array([1, np.iinfo(np.int32).min]),
            )
    model.validate_initial_conditions(
        initial_conditions=initial, params={"discount_factor": 0.95}
    )
    np.testing.assert_array_equal(
        model.initial_conditions_feasibility(
            initial_conditions=initial, params={"discount_factor": 0.95}
        ),
        [True] if state_absent else [True, True],
    )


def _next_kind_health_with_persistence(
    *,
    kind_health: DiscreteState,
    persistence: float,
) -> FloatND:
    return persistence * (jnp.arange(4) == kind_health) + (
        1 - persistence
    ) * _next_kind_health(kind_health)


def _next_kind_health_with_payload(
    *,
    kind_health: DiscreteState,
    payload: UserMappingLeaf,
) -> FloatND:
    inner = cast("UserMappingLeaf", payload.data["next_kind_health"])
    persistence = cast("ScalarFloat", inner.data["next_kind_health"])
    return persistence * (jnp.arange(4) == kind_health) + (
        1 - persistence
    ) * _next_kind_health(kind_health)


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("per_target", [False, True])
@pytest.mark.parametrize("payload", [False, True])
def test_fixed_component_transition_parameters_keep_their_public_names(
    *,
    fixed: bool,
    per_target: bool,
    payload: bool,
) -> None:
    """Original transition names bind fixed and runtime parameters at either scope."""
    law = StochasticTransition(
        func=_next_kind_health_with_payload
        if payload
        else _next_kind_health_with_persistence,
        fixed_component=(0, 0, 1, 1),
    )
    transition_params = {
        "next_kind_health": {
            "payload": UserMappingLeaf(
                {"next_kind_health": UserMappingLeaf({"next_kind_health": 0.5})}
            )
        }
        if payload
        else {"persistence": 0.5}
    }
    named_params = {
        "alive": {"dead": transition_params} if per_target else transition_params
    }
    model = Model(
        regimes={
            "dead": Regime(
                states={"kind_health": DiscreteGrid(category_class=_KindHealth)},
                functions={"utility": _code_utility},
            ),
            "alive": Regime(
                states={"kind_health": DiscreteGrid(category_class=_KindHealth)},
                functions={"utility": _code_utility},
                state_transitions={"kind_health": {"dead": law} if per_target else law},
            ),
        },
        fixed_params=named_params if fixed else {},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "alive"},
        edges={"alive": {"dead": 0}},
    )
    params = {"discount_factor": 0.5} | ({} if fixed else named_params)
    panel = (
        model.simulate(
            params=params,
            initial_conditions={
                "regime_id": jnp.zeros(4, dtype=jnp.int32),
                "age": jnp.zeros(4),
                "kind_health": jnp.arange(4),
            },
            seed=1,
            log_level="off",
        )
        .to_dataframe()
        .reset_index()
    )
    np.testing.assert_allclose(
        panel.loc[panel["period"] == 0, "value"],
        [0.025, 1.425, 3.1, 4.45],
        rtol=10**-DECIMAL_PRECISION,
    )


@categorical(ordered=False)
class _CarrierRegimeId:
    first: ScalarInt
    middle: ScalarInt
    last: ScalarInt


def _interleaved_kind_health(kind_health: DiscreteState) -> FloatND:
    return 0.75 * (jnp.arange(4) == kind_health) + 0.25 * (
        jnp.arange(4) == (kind_health ^ 2)
    )


def _interleaved_other(other: DiscreteState) -> FloatND:
    return 0.75 * (jnp.arange(4) == other) + 0.25 * (jnp.arange(4) == (other ^ 2))


@pytest.mark.parametrize(
    ("enable_jit", "sharded"), [(False, False), (True, False), (True, True)]
)
def test_two_fixed_components_cross_adjacent_carriers_and_terminal(
    *,
    enable_jit: bool,
    sharded: bool,
) -> None:
    """Independent interleaved chains preserve values and original initial codes."""
    states = {
        "kind_health": DiscreteGrid(category_class=_KindHealth),
        "other": DiscreteGrid(category_class=_KindHealth),
    }
    laws = {
        "kind_health": StochasticTransition(
            func=_interleaved_kind_health, fixed_component=(0, 1, 0, 1)
        ),
        "other": StochasticTransition(
            func=_interleaved_other, fixed_component=(0, 1, 0, 1)
        ),
    }
    functions = {"utility": _two_code_utility}
    model = Model(
        regimes={
            "first": Regime(
                states=states,
                state_transitions=laws,
                functions=functions,
            ),
            "middle": Regime(
                states=states,
                state_transitions=laws,
                functions=functions,
            ),
            "last": Regime(states=states, functions=functions),
        },
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_CarrierRegimeId,
        enable_jit=enable_jit,
        execution_config=ExecutionConfig(
            sharded_states=("kind_health_fixed",) if sharded else ()
        ),
        initial_nodes={0: "first"},
        edges={"first": {"middle": 0}, "middle": {"last": 1}},
    )
    first = np.repeat(np.arange(4), 4)
    other = np.tile(np.arange(4), 4)
    panel = (
        model.simulate(
            params={"discount_factor": 0.5},
            initial_conditions={
                "regime_id": jnp.zeros(16, dtype=jnp.int32),
                "age": jnp.zeros(16),
                "kind_health": first,
                "other": other,
            },
            seed=42,
            log_level="off",
        )
        .to_dataframe(additional_targets=["kind_health", "other"])
        .reset_index()
    )
    initial = panel.loc[panel["period"] == 0].sort_values("agent_id")
    # Two literal Bernoulli steps give P²(stay)=5/8, P²(switch)=3/8.
    expected_first = 1.53125 * first + 0.21875 * (first ^ 2)
    expected_other = 1.53125 * other + 0.21875 * (other ^ 2)
    np.testing.assert_allclose(
        initial["value"],
        expected_first + 10 * expected_other,
        rtol=10**-DECIMAL_PRECISION,
    )
    np.testing.assert_array_equal(initial["kind_health"], first)
    np.testing.assert_array_equal(initial["other"], other)


@pytest.mark.parametrize("reset", [False, True])
def test_fixed_component_rejects_incoherent_handoff_laws(*, reset: bool) -> None:
    """Every carrier must preserve the same declared group identity."""
    first_law = StochasticTransition(
        func=_interleaved_kind_health, fixed_component=(0, 1, 0, 1)
    )
    incompatible = (
        _reset_kind_health
        if reset
        else StochasticTransition(func=_next_kind_health, fixed_component=(0, 0, 1, 1))
    )
    states = {"kind_health": DiscreteGrid(category_class=_KindHealth)}
    functions = {"utility": _code_utility}
    with pytest.raises(RegimeInitializationError, match=r"group|fixed_component"):
        Model(
            regimes={
                "first": Regime(
                    states=states,
                    state_transitions={"kind_health": first_law},
                    functions=functions,
                ),
                "middle": Regime(
                    states=states,
                    state_transitions={"kind_health": incompatible},
                    functions=functions,
                ),
                "last": Regime(states=states, functions=functions),
            },
            ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
            regime_id_class=_CarrierRegimeId,
            initial_nodes={0: "first"},
            edges={"first": {"middle": 0}, "middle": {"last": 1}},
        )


@pytest.mark.parametrize("slot", ["constraints", "derived_categoricals"])
def test_fixed_component_generated_names_do_not_shadow_regime_slots(
    *, slot: str
) -> None:
    """Generated state names cannot occupy user constraint or categorical slots."""
    with pytest.raises(RegimeInitializationError, match="kind_health_fixed"):
        Model(
            regimes={
                "dead": Regime(functions={"utility": _zero_utility}),
                "alive": Regime(
                    states={"kind_health": DiscreteGrid(category_class=_KindHealth)},
                    state_transitions={
                        "kind_health": StochasticTransition(
                            func=_next_kind_health, fixed_component=(0, 0, 1, 1)
                        )
                    },
                    functions={"utility": _code_utility},
                    constraints={"kind_health_fixed": _always_feasible}
                    if slot == "constraints"
                    else {},
                    derived_categoricals={
                        "kind_health_fixed": DiscreteGrid(category_class=_Kind)
                    }
                    if slot == "derived_categoricals"
                    else {},
                ),
            },
            ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
            regime_id_class=_RegimeId,
            initial_nodes={0: "alive"},
            edges={"alive": {"dead": 0}},
        )


def test_fixed_component_ignores_object_codes_for_a_wholly_absent_cohort() -> None:
    """An irrelevant mapping column is never converted to categorical codes."""
    model = _model(factored=True)
    initial = {
        "regime_id": np.array([1]),
        "age": np.array([0.0]),
        "kind_health": np.array(["irrelevant"], dtype=object),
    }
    np.testing.assert_array_equal(
        model.initial_conditions_feasibility(
            initial_conditions=initial, params={"discount_factor": 0.95}
        ),
        [True],
    )


def test_fixed_component_rejects_cross_state_identity_at_model_level() -> None:
    """A law named for another state cannot establish this state's group identity."""
    with pytest.raises(RegimeInitializationError, match="names must match"):
        Model(
            regimes={
                "dead": Regime(functions={"utility": _zero_utility}),
                "alive": Regime(
                    states={"kind_health": DiscreteGrid(category_class=_KindHealth)},
                    functions={"utility": _code_utility},
                ),
            },
            state_transitions={
                "kind_health": Phased(
                    solve=StochasticTransition(
                        func=_next_kind_health, fixed_component=(0, 0, 1, 1)
                    ),
                    simulate=fixed_transition("other"),
                )
            },
            ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
            regime_id_class=_RegimeId,
            initial_nodes={0: "alive"},
            edges={
                "alive": Transition(
                    targets={"alive": 0, "dead": (0, 1)},
                    law=DeterministicTransition(func=_next_regime),
                )
            },
        )


def test_fixed_component_eager_sharding_with_a_state_absent_terminal() -> None:
    """Eager sharded reconstruction preserves values before dropping the state."""
    model = Model(
        regimes={
            "dead": Regime(functions={"utility": _zero_utility}),
            "alive": Regime(
                states={"kind_health": DiscreteGrid(category_class=_KindHealth)},
                state_transitions={
                    "kind_health": StochasticTransition(
                        func=_next_kind_health, fixed_component=(0, 0, 1, 1)
                    )
                },
                functions={"utility": _code_utility},
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_RegimeId,
        enable_jit=False,
        execution_config=ExecutionConfig(sharded_states=("kind_health_fixed",)),
        initial_nodes={0: "alive"},
        edges={"alive": {"dead": 0}},
    )
    panel = (
        model.simulate(
            params={"discount_factor": 0.5},
            initial_conditions={
                "regime_id": jnp.zeros(4, dtype=jnp.int32),
                "age": jnp.zeros(4),
                "kind_health": jnp.arange(4),
            },
            seed=1,
            log_level="off",
        )
        .to_dataframe()
        .reset_index()
    )
    initial = panel.loc[panel["period"] == 0].sort_values("agent_id")
    np.testing.assert_array_equal(initial["value"], [0.0, 1.0, 2.0, 3.0])


@pytest.mark.parametrize("law_dependency", ["helper", "chain"])
@pytest.mark.parametrize("enable_jit", [False, True])
def test_fixed_component_law_preserves_indirect_state_dependencies(
    *, law_dependency: Literal["helper", "chain"], enable_jit: bool
) -> None:
    """A law reading the state through helpers matches the hand-split values."""
    observed = _simulated_value(
        factored=True,
        as_frame=False,
        law_dependency=law_dependency,
        enable_jit=enable_jit,
    )
    expected = _simulated_value(factored=False, as_frame=False, enable_jit=enable_jit)
    _assert_independent_values_agree(got=observed, expected=expected)


@pytest.mark.parametrize("enable_jit", [False, True])
def test_fixed_component_constant_law_preserves_single_group_probabilities(
    *, enable_jit: bool
) -> None:
    """A constant law accepts the adapter's state without forwarding it."""
    law = _restricted_law(
        func=_constant_code_probabilities,
        state_name="kind_health",
        fixed_of_code=np.zeros(4, dtype=np.int32),
        code_by_parts=np.arange(4, dtype=np.int32).reshape(4, 1),
    )
    if enable_jit:
        law = jax.jit(law)
    for code in range(4):
        np.testing.assert_array_equal(
            law(kind_health=jnp.asarray(code)), np.full(4, 0.25)
        )


@pytest.mark.parametrize("enable_jit", [False, True])
def test_fixed_component_simulation_preserves_original_sampling_support(
    *, monkeypatch: pytest.MonkeyPatch, enable_jit: bool
) -> None:
    """Simulation samples original code slots and returns their within-group code."""
    observed: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    original = _DiscreteStochasticNextState.__call__

    def record_support(
        self: _DiscreteStochasticNextState, **kwargs: FloatND
    ) -> DiscreteState:
        if self.qname == "alive__next_kind_health_rest":
            observed.add((self.labels.shape, kwargs[f"weight_{self.qname}"].shape))
        return original(self, **kwargs)

    monkeypatch.setattr(_DiscreteStochasticNextState, "__call__", record_support)
    panels = []
    for annotation in (None, (0, 0, 1, 1)):
        model = _model(factored=True, fixed_component=annotation, enable_jit=enable_jit)
        params = {"discount_factor": 0.95}
        result = model.simulate(
            params=params,
            solution=model.solve(params=params, log_level="off"),
            initial_conditions=_initial(factored=True, as_frame=False),
            seed=1,
            log_level="off",
        )
        frame = result.to_dataframe()
        frame = frame.loc[frame["regime_name"] == "alive"].sort_values(
            ["period", "agent_id"]
        )
        if annotation is None:
            codes = frame["kind_health"].cat.codes.to_numpy()
        else:
            codes = (
                2 * frame["kind_health_fixed"].cat.codes.to_numpy()
                + frame["kind_health_rest"].cat.codes.to_numpy()
            )
        panels.append(codes)
    np.testing.assert_array_equal(panels[0], panels[1])
    assert observed == {((4,), (4,))}


@categorical(ordered=False)
class _NextOutputRegimeId:
    source: ScalarInt
    end: ScalarInt


@categorical(ordered=False)
class _NextOutputCode:
    c0: ScalarInt
    c1: ScalarInt
    c2: ScalarInt
    c3: ScalarInt


def _next_output_utility(*, s: DiscreteState, y: DiscreteState) -> FloatND:
    return 1.0 * (s + y)


def _next_output_law(*, s: DiscreteState) -> FloatND:
    groups = jnp.array([0, 0, 1, 1])
    return jnp.where(groups == groups[s], 0.5, 0.0)


def _next_output_copy(*, next_s: DiscreteState) -> DiscreteState:
    return next_s


def _next_output_from_landing(*, landing: DiscreteState) -> DiscreteState:
    return landing


type _TemplateNode = str | Mapping[str, _TemplateNode]


def _next_output_parameter_leaves(
    *, value: _TemplateNode, prefix: tuple[str, ...] = ()
) -> list[tuple[str, ...]]:
    if not isinstance(value, Mapping):
        return []
    found: list[tuple[str, ...]] = []
    for name, child in value.items():
        path = (*prefix, str(name))
        if str(name) == "next_s" and not isinstance(child, Mapping):
            found.append(path)
        found.extend(_next_output_parameter_leaves(value=child, prefix=path))
    return found


@pytest.mark.parametrize("annotated", [False, True])
@pytest.mark.parametrize("through_helper", [False, True])
def test_fixed_component_preserves_a_transition_reading_its_next_code(
    *, annotated: bool, through_helper: bool
) -> None:
    """A deterministic transition shares the original code of the same draw."""
    grid = DiscreteGrid(category_class=_NextOutputCode)
    functions: dict[str, UserFunction] = {"utility": _next_output_utility}
    if through_helper:
        functions["landing"] = _next_output_copy
    model = Model(
        regimes={
            "source": Regime(
                states={"y": grid, "s": grid},
                state_transitions={
                    "y": _next_output_from_landing
                    if through_helper
                    else _next_output_copy,
                    "s": StochasticTransition(
                        func=_next_output_law,
                        fixed_component=(0, 0, 1, 1) if annotated else None,
                    ),
                },
                functions=functions,
            ),
            "end": Regime(
                states={"y": grid, "s": grid},
                functions={"utility": _next_output_utility},
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_NextOutputRegimeId,
        initial_nodes={0: "source"},
        edges={"source": {"end": 0}},
    )
    assert _next_output_parameter_leaves(value=model.get_params_template()) == []
    params = {"discount_factor": 0.5}
    solution = model.solve(params=params, log_level="off")
    s = jnp.repeat(jnp.arange(4, dtype=jnp.int32), 4)
    y = jnp.tile(jnp.arange(4, dtype=jnp.int32), 4)
    panel = model.simulate(
        params=params,
        solution=solution,
        initial_conditions={
            "regime_id": jnp.zeros(16, dtype=jnp.int32),
            "age": jnp.zeros(16),
            "s": s,
            "y": y,
        },
        seed=123,
        log_level="off",
    ).to_dataframe(use_categorical_codes=True)
    if "period" not in panel.columns:
        panel = panel.reset_index()
    first = panel.loc[panel["period"] == 0].sort_values("agent_id")
    expected = np.repeat([0.5, 1.5, 4.5, 5.5], 4) + np.tile(np.arange(4), 4)
    np.testing.assert_array_equal(first["value"].to_numpy(), expected)
    last = panel.loc[panel["period"] == 1].sort_values("agent_id")
    next_s = last["s_rest"] + 2 * last["s_fixed"] if annotated else last["s"]
    np.testing.assert_array_equal(last["y"].to_numpy(), next_s.to_numpy())


@categorical(ordered=False)
class _ConsumerRegimeId:
    source: ScalarInt
    middle: ScalarInt
    end: ScalarInt


def _consumer_utility(*, s: DiscreteState, t: DiscreteState) -> FloatND:
    return 1.0 * (s + t)


def _consumer_identity_probabilities(s: DiscreteState) -> FloatND:
    return jnp.where(jnp.arange(4) == s, 1.0, 0.0)


def _consumer_probabilities(*, t: DiscreteState, next_s: DiscreteState) -> FloatND:
    destination = 2 * (t // 2) + next_s % 2
    return jnp.where(jnp.arange(4) == destination, 1.0, 0.0)


def _consumer_joint_probabilities() -> FloatND:
    return jnp.ones(1)


def _consumer_joint_output(
    *, draw: DiscreteState, next_s: DiscreteState
) -> DiscreteState:
    return next_s ^ draw


@pytest.mark.parametrize("annotated", [False, True])
@pytest.mark.parametrize("kind", ["probability", "joint"])
def test_fixed_component_preserves_next_code_probability_and_joint_consumers(
    *, annotated: bool, kind: str
) -> None:
    """Probability laws and joint outputs consume the original next-state code."""
    grid = DiscreteGrid(category_class=_NextOutputCode)
    grouping = (0, 0, 1, 1) if annotated else None
    if kind == "probability":
        states = {"s": grid, "t": grid}
        utility: Callable[..., FloatND] = _consumer_utility
        regimes = {
            "source": Regime(
                states=states,
                state_transitions={
                    "t": StochasticTransition(
                        func=_consumer_probabilities, fixed_component=grouping
                    ),
                    "s": fixed_transition("s"),
                },
                functions={"utility": utility},
            ),
            "middle": Regime(
                states=states,
                state_transitions={
                    "t": fixed_transition("t"),
                    "s": StochasticTransition(
                        func=_consumer_identity_probabilities, fixed_component=grouping
                    ),
                },
                functions={"utility": utility},
            ),
        }
        last_period = 2
    else:
        states = {"s": grid, "y": grid}
        utility = _next_output_utility
        regimes = {
            "source": Regime(
                states=states,
                state_transitions={
                    "s": StochasticTransition(
                        func=_next_output_law, fixed_component=grouping
                    )
                },
                joint_transitions={
                    "end": {
                        "draw": JointTransition(
                            support_size=1,
                            support=jnp.zeros(1, dtype=jnp.int32),
                            probabilities=_consumer_joint_probabilities,
                            outputs={"y": _consumer_joint_output},
                        )
                    },
                },
                functions={"utility": utility},
            ),
        }
        last_period = 1
    regimes["end"] = Regime(states=states, functions={"utility": utility})
    model = Model(
        regimes=regimes,
        ages=AgeGrid(start=0, inclusive_stop=last_period, step="Y"),
        regime_id_class=_ConsumerRegimeId
        if kind == "probability"
        else _NextOutputRegimeId,
        initial_nodes={0: "source"},
        edges={"source": {"middle": 0}, "middle": {"end": 1}}
        if kind == "probability"
        else {"source": {"end": 0}},
    )
    assert _next_output_parameter_leaves(value=model.get_params_template()) == []
    s = np.repeat(np.arange(4, dtype=np.int32), 4)
    second = np.tile(np.arange(4, dtype=np.int32), 4)
    second_name = "t" if kind == "probability" else "y"
    for beta in (0.5, 0.25):
        params = {"discount_factor": beta}
        solution = model.solve(params=params, log_level="off")
        panel = model.simulate(
            params=params,
            solution=solution,
            initial_conditions={
                "regime_id": np.zeros(16, dtype=np.int32),
                "age": np.zeros(16),
                "s": s,
                second_name: second,
            },
            seed=123,
            log_level="off",
        ).to_dataframe(use_categorical_codes=True)
        if "period" not in panel.columns:
            panel = panel.reset_index()
        first = panel.loc[panel["period"] == 0].sort_values("agent_id")
        following = panel.loc[panel["period"] == 1].sort_values("agent_id")
        next_s = (
            following["s_rest"] + 2 * following["s_fixed"]
            if annotated
            else following["s"]
        )
        if kind == "probability":
            expected_t = 2 * (second // 2) + s % 2
            expected_value = s + second + (beta + beta**2) * (s + expected_t)
            np.testing.assert_array_equal(next_s, s)
            next_t = (
                following["t_rest"] + 2 * following["t_fixed"]
                if annotated
                else following["t"]
            )
            np.testing.assert_array_equal(next_t, expected_t)
            terminal = panel.loc[panel["period"] == 2].sort_values("agent_id")
            terminal_s = (
                terminal["s_rest"] + 2 * terminal["s_fixed"]
                if annotated
                else terminal["s"]
            )
            terminal_t = (
                terminal["t_rest"] + 2 * terminal["t_fixed"]
                if annotated
                else terminal["t"]
            )
            np.testing.assert_array_equal(terminal_s, s)
            np.testing.assert_array_equal(terminal_t, expected_t)
        else:
            expected_value = s + second + beta * (4 * (s // 2) + 1)
            np.testing.assert_array_equal(following["y"], next_s)
        np.testing.assert_array_equal(first["value"], expected_value)


def _next_kind_health_short_of_unit_mass(kind_health: DiscreteState) -> FloatND:
    return 0.8 * _next_kind_health(kind_health)


def _next_kind_health_leaking_across_groups(kind_health: DiscreteState) -> FloatND:
    return 0.9 * _next_kind_health(kind_health) + 0.025


@pytest.mark.parametrize("fixed_component", [None, (0, 0, 1, 1)])
def test_fixed_component_law_rows_short_of_unit_mass_raise(
    *, fixed_component: tuple[int, ...] | None
) -> None:
    """A law whose rows sum to 0.8 fails validation with or without the annotation."""
    model = _model(
        factored=True,
        fixed_component=fixed_component,
        law=_next_kind_health_short_of_unit_mass,
    )
    with pytest.raises(InvalidStateTransitionProbabilitiesError, match="sum to 1"):
        model.solve(params={"discount_factor": 0.95}, log_level="debug")


def test_fixed_component_law_leaking_mass_across_groups_raises() -> None:
    """Mass from code 0 (group 0) to code 2 (group 1) violates the annotation."""
    model = _model(factored=True, law=_next_kind_health_leaking_across_groups)
    with pytest.raises(
        InvalidStateTransitionProbabilitiesError,
        match=r"state 'kind_health'.*from code 0 \(group 0\) to code 2 \(group 1\)",
    ):
        model.solve(params={"discount_factor": 0.95}, log_level="debug")


def test_fixed_component_valid_law_is_numerically_validated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A valid annotated law is evaluated by the validator, not skipped."""
    with caplog.at_level(logging.WARNING, logger="lcm"):
        _model(factored=True).solve(
            params={"discount_factor": 0.95}, log_level="warning"
        )
    skips = [
        r.message for r in caplog.records if "not numerically validated" in r.message
    ]
    assert skips == []


def test_fixed_component_valid_law_matches_the_unannotated_law_under_validation() -> (
    None
):
    """Keep value metadata exact and agree to one array-scale ULP under validation."""
    params = {"discount_factor": 0.95}
    factored = _model(factored=True).solve(params=params, log_level="debug")
    unannotated = _model(factored=True, fixed_component=None).solve(
        params=params, log_level="debug"
    )
    # Code `2 * group + position` sits at `[group, position]` in the factored layout.
    got = np.asarray(factored.values[0]["alive"]).reshape(4, 5, 1)
    expected = np.asarray(unannotated.values[0]["alive"])
    assert (got.shape, got.dtype) == (expected.shape, expected.dtype)
    assert_agrees_to_ulp(
        got=got,
        expected=expected,
        n_ulp=1,
        operand_magnitude=float(
            np.abs(expected[np.isfinite(expected)]).max(initial=0.0)
        ),
    )


@pytest.mark.parametrize("law_dependency", ["direct", "helper", "chain"])
def test_hand_split_and_fixed_component_share_the_authored_innovation(
    *,
    law_dependency: Literal["direct", "helper", "chain"],
) -> None:
    """Storage factorization and helper paths retain the authored state stream."""
    for factored in (True, False):
        model = _model(
            factored=factored, law_dependency=law_dependency, enable_jit=False
        )
        regime = model._regimes["alive"]
        names = tuple(
            f"alive__{transition}"
            for transition in regime.simulation.transition_plans["alive"].lotteries
        )
        addresses = transition_random_addresses(
            regime=regime, regimes=model._regimes, names=names
        )
        assert {address.kind for address in addresses.values()} == {"state"}
        assert {address.name for address in addresses.values()} == {"kind_health"}
