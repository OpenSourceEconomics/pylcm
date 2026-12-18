"""Composition actions choose with caller information and act once after revelation."""

import math
import weakref
from functools import partial
from typing import Literal, Unpack, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.extend.core import ClosedJaxpr, Jaxpr
from numpy.testing import assert_array_almost_equal
from pandas.testing import assert_frame_equal

from _lcm.current_iid import _draw_base_value
from _lcm.execution.workspace_planning import BOOTSTRAP_TILE_WIDTH_CAP
from _lcm.params.edges import regime_kernel_params
from _lcm.simulation import membership
from _lcm.simulation.chunk_operations import _period_age
from _lcm.simulation.chunk_profiles import profile_simulation_chunk
from _lcm.simulation.composition_actions import (
    CompositionRoute,
    OriginalCompositionOutput,
    ParticipatingCompositionOutput,
    _BatchedCompositionDecision,
    apply_retained_state_updates,
    route_original_agents,
)
from _lcm.simulation.dissolution_route import empty_gated_entries
from _lcm.simulation.host_operations import ProfiledSimulationOperations
from _lcm.simulation.random_address import (
    RandomAddress,
    draw_window_keys,
    encode_agent_row,
)
from _lcm.simulation.residency import measure_buffer_footprint, resident_bytes_by_device
from _lcm.simulation.runtime import SimulationRuntime
from _lcm.typing import PytreeValue
from lcm import (
    CompositionAction,
    Destination,
    DiscreteGrid,
    ExecutionConfig,
    InitialNodes,
    LinSpacedGrid,
    Model,
    Periods,
    Phased,
    Regime,
    categorical,
)
from lcm.composition_actions import CompositionRule, Consent, Counterparty, PCOnActions
from lcm.exceptions import (
    InvalidSimulationInputError,
    ShockDeclarationError,
)
from lcm.shocks import (
    BaseInnovations,
    Discrete,
    GaussHermite,
    Normal,
    PhysicalValues,
    Product,
    ShockGroup,
)
from lcm.solver_api import ValueStore
from lcm.typing import (
    BoolND,
    ContinuousState,
    DiscreteAction,
    FloatND,
    RegimeName,
    ScalarInt,
)
from tests.conftest import DECIMAL_PRECISION, assert_agrees_to_ulp
from tests.simulation._callback_types import HostDispatch, RuntimeDispatch
from tests.simulation.test_aot_collective_and_gated import _capture_compiled_dispatches
from tests.solution import test_renegotiation as renegotiation
from tests.solution.test_public_composition_action_queries import (
    _household,
    _newlywed,
    _rule_model,
)


@categorical(ordered=False)
class _RegimeId:
    source: ScalarInt
    target: ScalarInt


@categorical(ordered=True)
class _Binary:
    low: ScalarInt
    high: ScalarInt


@categorical(ordered=False)
class _OpposingRegimes:
    source: ScalarInt
    target: ScalarInt
    source_done: ScalarInt
    target_done: ScalarInt


def _addressed_taste_actions(*, regime: RegimeName, values: FloatND) -> np.ndarray:
    """Literal choice from the named original-row taste address, seed17."""
    keys = draw_window_keys(
        key=jax.random.key(17),
        address_words=np.asarray(
            RandomAddress(kind="taste", name=regime).words(), dtype=np.uint32
        ),
        agent_start=encode_agent_row(row=0),
        last_real_agent=encode_agent_row(row=11),
        agent_count=12,
        period=0,
    )
    noise = jax.vmap(
        partial(jax.random.gumbel, shape=values.shape, dtype=values.dtype)
    )(keys)
    return np.asarray(jnp.argmax(values + noise, axis=-1))


@pytest.mark.parametrize("reverse", [False, True])
def test_opposing_routes_read_original_membership_and_coordinates(
    *, reverse: bool
) -> None:
    """An entrant cannot take the composition action of the original occupants."""
    routes = (
        CompositionRoute(
            source="source",
            target="target",
            identifier=1,
            source_role=None,
            target_role=-1,
            projection="outward",
        ),
        CompositionRoute(
            source="target",
            target="source",
            identifier=1,
            source_role=None,
            target_role=-1,
            projection="inward",
        ),
    )
    ids, _, states, moved, paid = route_original_agents(
        original_regime_ids=jnp.asarray([0, 1, 0], dtype=jnp.int32),
        original_roles=jnp.full(3, -1, dtype=jnp.int32),
        original_states=frozendict(
            {
                "source": frozendict({"x": jnp.asarray([10.0, 11.0, 12.0])}),
                "target": frozendict({"y": jnp.asarray([20.0, 21.0, 22.0])}),
            }
        ),
        decisions=frozendict(
            {
                "source": jnp.asarray([1, 0, 0], dtype=jnp.int32),
                "target": jnp.asarray([0, 1, 0], dtype=jnp.int32),
            }
        ),
        projections=frozendict(
            {
                "outward": frozendict({"y": jnp.asarray([110.0, 111.0, 112.0])}),
                "inward": frozendict({"x": jnp.asarray([220.0, 221.0, 222.0])}),
            }
        ),
        adjustments=frozendict(
            {
                "outward": jnp.full(3, -0.25),
                "inward": jnp.full(3, -0.5),
            }
        ),
        routes=routes[::-1] if reverse else routes,
        regime_ids=frozendict({"source": 0, "target": 1}),
    )
    np.testing.assert_array_equal(ids, [1, 0, 0])
    np.testing.assert_array_equal(states["source"]["x"], [10, 221, 12])
    np.testing.assert_array_equal(states["target"]["y"], [110, 21, 22])
    np.testing.assert_array_equal(moved, [True, True, False])
    np.testing.assert_array_equal(paid, [-0.25, -0.5, 0])


def _stay() -> float:
    return 0.5


def _source_shock_flow(*, eps: FloatND) -> FloatND:
    return 2.0 * eps


def _five() -> float:
    return 5.0


def _shock_location(*, wealth: ContinuousState) -> FloatND:
    return wealth


@pytest.mark.coverage(
    backends=("cpu", "gpu-small", "gpu-large"), precisions="representative"
)
@pytest.mark.parametrize("enable_jit", [False, True])
@pytest.mark.parametrize("n_periods", [1, 3])
def test_mover_rows_publish_original_current_shocks(
    *, enable_jit: bool, n_periods: int
) -> None:
    """Mover rows retain the composition action's draw."""
    wealth = LinSpacedGrid(start=0, stop=5, n_points=3)
    model = Model(
        regimes={
            "source": Regime(
                states={"wealth": wealth},
                functions={"utility": _source_shock_flow},
                shocks=("innovation",),
                state_transitions={"wealth": _shock_location} if n_periods > 1 else {},
                composition_action=CompositionAction(
                    destinations={"self": Destination(regime="target", projection={})},
                    rule=PCOnActions(),
                    available=_first_period,
                ),
            ),
            "target": Regime(functions={"utility": _five}),
            **(
                {
                    "source_done": Regime(functions={"utility": _five}),
                    "target_done": Regime(functions={"utility": _five}),
                }
                if n_periods > 1
                else {}
            ),
        },
        shocks={
            "innovation": ShockGroup(
                shocks={"eps": Normal(mu=_shock_location, sigma=1)},
                nodes=Product(eps=GaussHermite(3)),
            )
        },
        n_periods=n_periods,
        regime_id_class=_OpposingRegimes if n_periods > 1 else _RegimeId,
        initial_nodes=InitialNodes(by_period={0: "source"}),
        edges={
            "source": {
                "source": Periods(values=(0,)),
                "source_done": Periods(values=(1,)),
            },
            "target": {
                "target": Periods(values=(0,)),
                "target_done": Periods(values=(1,)),
            },
        }
        if n_periods > 1
        else {},
        enable_jit=enable_jit,
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )
    frame = (
        model.simulate(
            params={"discount_factor": 0.0} if n_periods > 1 else {},
            initial_conditions={
                "period": jnp.zeros(2, dtype=jnp.int32),
                "regime_id": jnp.zeros(2, dtype=jnp.int32),
                "wealth": jnp.asarray([1.0, 4.0]),
            },
            shock_paths={
                "eps": BaseInnovations(
                    values=jnp.broadcast_to(
                        jnp.asarray([[-1.0], [1.0]]), (2, n_periods)
                    )
                )
            },
            seed=17,
            log_level="off",
            runtime_checks=False,
        )
        .to_dataframe(use_categorical_codes=True)
        .sort_values("agent_id")
    )
    entry = frame.loc[frame["period"] == 0]
    np.testing.assert_array_equal(entry["regime_name"], ["target", "source"])
    assert_array_almost_equal(entry["value"], [5.0, 10.0], decimal=DECIMAL_PRECISION)
    assert_array_almost_equal(entry["eps"], [0.0, 5.0], decimal=DECIMAL_PRECISION)
    if n_periods > 1:
        later = frame.loc[(frame["period"] > 0) & (frame["agent_id"] == 0)]
        assert len(later) == n_periods - 1
        assert later["eps"].isna().all()


@pytest.mark.coverage(
    backends=("cpu", "gpu-small", "gpu-large"), precisions="representative"
)
@pytest.mark.parametrize("use_categorical_codes", [False, True])
def test_composition_action_source_observations_keep_discrete_codes_and_labels(
    *, use_categorical_codes: bool
) -> None:
    """Observed source draws retain their category meaning on both final actors."""
    model = _hidden_offer_model(observed=True, enable_jit=True, start_in_target=True)
    result = model.simulate(
        params={},
        initial_conditions={
            "period": jnp.zeros(3, dtype=jnp.int32),
            "regime_id": jnp.asarray([0, 0, 1], dtype=jnp.int32),
        },
        shock_paths={
            "offer": PhysicalValues(
                values=jnp.asarray([[0], [1], [0]], dtype=jnp.int32)
            )
        },
        seed=17,
        log_level="off",
        runtime_checks=False,
    )
    frame = result.to_dataframe(
        use_categorical_codes=use_categorical_codes
    ).sort_values("agent_id")
    np.testing.assert_array_equal(
        frame["offer"], [0, 1, 0] if use_categorical_codes else ["low", "high", "low"]
    )
    np.testing.assert_array_equal(
        frame.loc[frame["agent_id"] == 1, "source__offer"],
        [1] if use_categorical_codes else ["high"],
    )
    source_codes = result.raw_results["target"][0].shocks["source__offer"]
    assert source_codes.dtype == jnp.int32
    np.testing.assert_array_equal(source_codes, [0, 1, -1])
    assert frame.loc[frame["agent_id"] == 2, "source__offer"].isna().all()


def _target(*, offer: ScalarInt, choice: DiscreteAction) -> FloatND:
    return offer + choice * (2.0 * offer - 1.0)


def _adjustment() -> float:
    return -0.25


def _unused_probabilities() -> FloatND:
    raise AssertionError("An unread permitted shock law must not execute.")


def _hidden_offer_model(
    *,
    observed: bool,
    enable_jit: bool,
    permit_unused: bool = False,
    execution_config: ExecutionConfig | None = None,
    start_in_target: bool = False,
) -> Model:
    return Model(
        regimes={
            "target": Regime(
                functions={"utility": _target},
                actions={"choice": DiscreteGrid(category_class=_Binary)},
                shocks=("innovation",),
            ),
            "source": Regime(
                functions={"utility": _stay},
                shocks=("unused",) if permit_unused else (),
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(
                            regime="target",
                            projection={},
                            utility_adjustment=_adjustment,
                        )
                    },
                    rule=PCOnActions(),
                    observes=("offer",) if observed else (),
                ),
            ),
        },
        shocks={
            "innovation": ShockGroup(
                shocks={"offer": Discrete(categories=_Binary, probs=(0.5, 0.5))},
                nodes=Product(),
            ),
            **(
                {
                    "unused": ShockGroup(
                        shocks={
                            "unused_signal": Discrete(
                                categories=_Binary, probs=_unused_probabilities
                            )
                        },
                        nodes=Product(),
                    )
                }
                if permit_unused
                else {}
            ),
        },
        n_periods=1,
        regime_id_class=_RegimeId,
        initial_nodes=InitialNodes(
            by_period={0: ("source", "target") if start_in_target else "source"}
        ),
        edges={},
        enable_jit=enable_jit,
        # Compiler-derived admission requires compiled execution.
        execution_config=execution_config
        if execution_config is not None
        else ExecutionConfig()
        if enable_jit
        else ExecutionConfig(device_memory_bytes=None),
    )


@pytest.mark.coverage(
    backends=("cpu", "gpu-small", "gpu-large"), precisions="representative"
)
@pytest.mark.parametrize("enable_jit", [False, True])
def test_hidden_target_reveals_action_and_value_after_irrevocable_composition_action(
    *,
    enable_jit: bool,
) -> None:
    """A mover keeps its prior choice even when the revealed payoff is lower."""
    model = _hidden_offer_model(observed=False, enable_jit=enable_jit)
    solution = model.solve(params={}, log_level="off", runtime_checks=False)
    # The source prices the target policy at E[max u] minus the one-off fee.
    assert_array_almost_equal(
        solution.values[0]["source"], 0.75, decimal=DECIMAL_PRECISION
    )
    frame = model.simulate(
        params={},
        solution=solution,
        initial_conditions={
            "period": jnp.zeros(12, dtype=jnp.int32),
            "regime_id": jnp.zeros(12, dtype=jnp.int32),
        },
        seed=17,
        log_level="off",
        runtime_checks=False,
    ).to_dataframe(use_categorical_codes=True)
    np.testing.assert_array_equal(frame["regime_name"], "target")
    assert set(frame["offer"]) == {0, 1}
    np.testing.assert_array_equal(frame["choice"], frame["offer"])
    assert_array_almost_equal(
        frame["value"], 2.0 * frame["offer"] - 0.25, decimal=DECIMAL_PRECISION
    )


def test_original_composition_frame_evaluates_only_demanded_permitted_groups() -> None:
    """Permission alone does not execute a law in the occupant's source frame."""
    model = _hidden_offer_model(observed=False, enable_jit=True, permit_unused=True)
    solution = model.solve(params={}, log_level="off", runtime_checks=False)
    frame = model.simulate(
        params={},
        solution=solution,
        initial_conditions={
            "period": jnp.zeros(1, dtype=jnp.int32),
            "regime_id": jnp.zeros(1, dtype=jnp.int32),
        },
        seed=17,
        log_level="off",
        runtime_checks=False,
    ).to_dataframe(use_categorical_codes=True)
    np.testing.assert_array_equal(frame["regime_name"], "target")


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize("entry", [False, True])
def test_tagged_composition_action_innovations_preserve_hidden_pricing(
    *, entry: bool
) -> None:
    """A supplied low target draw changes the final action, not hidden pricing."""
    model = _hidden_offer_model(observed=False, enable_jit=True)
    initial = {
        "period": jnp.zeros(1, dtype=jnp.int32),
        "regime_id": jnp.zeros(1, dtype=jnp.int32),
    }
    tagged = BaseInnovations(values=jnp.asarray([0.25]))
    frame = model.simulate(
        params={},
        initial_conditions={**initial, **({"offer": tagged} if entry else {})},
        shock_paths=None if entry else {"offer": tagged},
        seed=17,
        log_level="off",
        runtime_checks=False,
    ).to_dataframe(use_categorical_codes=True)
    np.testing.assert_array_equal(frame["regime_name"], "target")
    np.testing.assert_array_equal(frame["offer"], 0)
    np.testing.assert_array_equal(frame["choice"], 0)
    assert_array_almost_equal(frame["value"], -0.25, decimal=DECIMAL_PRECISION)


@categorical(ordered=False)
class _DatedOverrideRegimes:
    start: ScalarInt
    source: ScalarInt
    target: ScalarInt
    source_done: ScalarInt
    target_done: ScalarInt


def _start_flow(source_signal: FloatND) -> FloatND:
    return 0.0 * source_signal


def _dated_override_model() -> Model:
    return Model(
        regimes={
            "start": Regime(
                functions={"utility": _start_flow}, shocks=("source_innovation",)
            ),
            "source": Regime(
                functions={"utility": _stay},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(
                            regime="target",
                            projection={},
                            utility_adjustment=_adjustment,
                        )
                    },
                    rule=PCOnActions(),
                ),
            ),
            "target": Regime(
                functions={"utility": _target},
                actions={"choice": DiscreteGrid(category_class=_Binary)},
                shocks=("innovation",),
            ),
            "source_done": Regime(functions={"utility": _zero}),
            "target_done": Regime(functions={"utility": _zero}),
        },
        shocks={
            "source_innovation": ShockGroup(
                shocks={"source_signal": Normal(mu=0, sigma=1)},
                nodes=Product(source_signal=GaussHermite(3)),
            ),
            "innovation": ShockGroup(
                shocks={"offer": Discrete(categories=_Binary, probs=(0.5, 0.5))}
            ),
        },
        n_periods=3,
        regime_id_class=_DatedOverrideRegimes,
        initial_nodes=InitialNodes(by_period={0: "start", 1: "source"}),
        edges={
            "start": {"source": Periods(values=(0,))},
            "source": {"source_done": Periods(values=(1,))},
            "target": {"target_done": Periods(values=(1,))},
        },
    )


def _dated_override_initial() -> dict[str, jax.Array]:
    return {
        "period": jnp.asarray([1, 0, 1], dtype=jnp.int32),
        "regime_id": jnp.asarray([1, 0, 1], dtype=jnp.int32),
    }


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_target_only_history_covers_incoming_participating_period() -> None:
    """An incoming-only final actor at period one needs that dated input cell."""
    model = _dated_override_model()
    with pytest.raises(InvalidSimulationInputError, match=r"offer.*cover period 1"):
        model.simulate(
            params={"discount_factor": 0.5},
            initial_conditions=_dated_override_initial(),
            shock_paths={"offer": BaseInnovations(values=jnp.asarray([0.25]))},
            seed=17,
            log_level="off",
            runtime_checks=False,
        )


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize("physical", [False, True])
def test_target_only_complete_history_keeps_original_rows(*, physical: bool) -> None:
    """Staggered original rows reach the incoming Part actor and its own edge."""
    model = _dated_override_model()
    values = (
        PhysicalValues(values=jnp.asarray([[0, 0], [0, 1], [1, 0]], dtype=jnp.int32))
        if physical
        else BaseInnovations(values=jnp.asarray([[0.1, 0.1], [0.1, 0.9], [0.9, 0.1]]))
    )
    frame = model.simulate(
        params={"discount_factor": 0.5},
        initial_conditions=_dated_override_initial(),
        shock_paths={"offer": values},
        seed=17,
        log_level="off",
        runtime_checks=False,
    ).to_dataframe(use_categorical_codes=True)
    acting = frame.loc[frame["period"] == 1].sort_values("agent_id")
    np.testing.assert_array_equal(acting["regime_name"], "target")
    np.testing.assert_array_equal(acting["offer"], [0, 1, 0])
    np.testing.assert_array_equal(acting["choice"], [0, 1, 0])
    assert_array_almost_equal(
        acting["value"], [-0.25, 1.75, -0.25], decimal=DECIMAL_PRECISION
    )
    np.testing.assert_array_equal(
        frame.loc[frame["period"] == 2, "regime_name"], "target_done"
    )


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_unread_target_history_does_not_replace_fresh_target_draws() -> None:
    """A source-only prefix leaves the later target's named random address intact."""
    model = _dated_override_model()
    frames = [
        model.simulate(
            params={"discount_factor": 0.5},
            initial_conditions=_dated_override_initial(),
            shock_paths=paths,
            seed=17,
            log_level="off",
            runtime_checks=False,
        ).to_dataframe(use_categorical_codes=True)
        for paths in (
            None,
            {"source_signal": BaseInnovations(values=jnp.asarray([123.0]))},
        )
    ]
    assert_frame_equal(
        frames[0].loc[frames[0]["period"] == 1],
        frames[1].loc[frames[1]["period"] == 1],
    )


def _correlated_override_utility(
    *, first_signal: FloatND, second_signal: FloatND, choice: DiscreteAction
) -> FloatND:
    return first_signal + second_signal + choice * (first_signal - 3)


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize("complete", [False, True])
@pytest.mark.parametrize("runtime_checks", [False, True])
def test_target_only_correlated_physical_frame_uses_mapped_producer(
    *, complete: bool, runtime_checks: bool
) -> None:
    """A complete low physical frame reveals after leaving; a partial frame refuses."""
    model = Model(
        regimes={
            "target": Regime(
                functions={"utility": _correlated_override_utility},
                actions={"choice": DiscreteGrid(category_class=_Binary)},
                shocks=("signals",),
            ),
            "source": Regime(
                functions={"utility": _stay},
                composition_action=CompositionAction(
                    destinations={"self": Destination(regime="target", projection={})},
                    rule=PCOnActions(),
                ),
            ),
        },
        shocks={
            "signals": ShockGroup(
                shocks={
                    "first_signal": Normal(mu=2, sigma=2),
                    "second_signal": Normal(mu=4, sigma=2),
                },
                order=("second_signal", "first_signal"),
                correlation=((1.0, 0.5), (0.5, 1.0)),
                nodes=Product(
                    first_signal=GaussHermite(3), second_signal=GaussHermite(3)
                ),
            )
        },
        n_periods=1,
        regime_id_class=_RegimeId,
        initial_nodes=InitialNodes(by_period={0: "source"}),
        edges={},
    )
    paths = {
        "first_signal": PhysicalValues(values=jnp.asarray([-4.0])),
        **(
            {"second_signal": PhysicalValues(values=jnp.asarray([-4.0]))}
            if complete
            else {}
        ),
    }
    if not complete:
        with pytest.raises(
            ShockDeclarationError, match=r"complete physical|invalid or unresolved"
        ):
            model.simulate(
                params={},
                initial_conditions={
                    "period": jnp.asarray([0]),
                    "regime_id": jnp.asarray([0]),
                },
                shock_paths=paths,
                seed=17,
                log_level="off",
                runtime_checks=runtime_checks,
            )
        return
    frame = model.simulate(
        params={},
        initial_conditions={"period": jnp.asarray([0]), "regime_id": jnp.asarray([0])},
        shock_paths=paths,
        seed=17,
        log_level="off",
        runtime_checks=runtime_checks,
    ).to_dataframe(use_categorical_codes=True)
    np.testing.assert_array_equal(frame["regime_name"], "target")
    np.testing.assert_array_equal(frame["first_signal"], -4.0)
    np.testing.assert_array_equal(frame["second_signal"], -4.0)
    np.testing.assert_array_equal(frame["choice"], 0)
    assert_array_almost_equal(frame["value"], -8.0, decimal=DECIMAL_PRECISION)


def _shared_source_flow(shared_signal: FloatND) -> FloatND:
    return 0.5 + 0.0 * shared_signal


def _mapped_location(location: ContinuousState) -> FloatND:
    return location + 10


def _location_mean(location: ContinuousState) -> FloatND:
    return location


@pytest.mark.coverage(
    backends=("cpu", "gpu-small", "gpu-large"), precisions="representative"
)
@pytest.mark.parametrize("enable_jit", [False, True])
def test_observed_target_choice_uses_same_original_innovation(
    *, enable_jit: bool
) -> None:
    """Observation changes the choice order, while original row addresses stay put."""
    model = _hidden_offer_model(observed=True, enable_jit=enable_jit)
    solution = model.solve(params={}, log_level="off", runtime_checks=False)
    assert_array_almost_equal(
        solution.values[0]["source"], 1.125, decimal=DECIMAL_PRECISION
    )
    frame = (
        model.simulate(
            params={},
            solution=solution,
            initial_conditions={
                "period": jnp.zeros(12, dtype=jnp.int32),
                "regime_id": jnp.zeros(12, dtype=jnp.int32),
            },
            seed=17,
            log_level="off",
            runtime_checks=False,
        )
        .to_dataframe(use_categorical_codes=True)
        .sort_values("agent_id")
    )
    keys = draw_window_keys(
        key=jax.random.key(17),
        address_words=np.asarray(
            RandomAddress(kind="shock", name="offer").words(), dtype=np.uint32
        ),
        agent_start=encode_agent_row(row=0),
        last_real_agent=encode_agent_row(row=11),
        agent_count=12,
        period=0,
    )
    expected_offer = np.asarray(jax.vmap(jax.random.uniform)(keys)) >= 0.5
    np.testing.assert_array_equal(
        frame["regime_name"], np.where(expected_offer, "target", "source")
    )
    assert_array_almost_equal(
        frame["value"], np.where(expected_offer, 1.75, 0.5), decimal=DECIMAL_PRECISION
    )
    movers = frame["regime_name"] == "target"
    np.testing.assert_array_equal(frame.loc[movers, "offer"], 1)
    np.testing.assert_array_equal(frame.loc[movers, "choice"], 1)


@pytest.mark.coverage(
    backends=("cpu", "gpu-small", "gpu-large"), precisions="representative"
)
def test_composition_action_replay_uses_compiled_programs_across_original_row_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Actual outer chunks keep the same original-row observations and actions."""
    compiled = _capture_compiled_dispatches(monkeypatch=monkeypatch)
    seen = set()
    native_dispatch = SimulationRuntime.dispatch

    def observe_native(
        self: SimulationRuntime, **call: Unpack[RuntimeDispatch]
    ) -> PytreeValue:
        if call["program"].name in {
            "simulate_exit_full",
            "simulate_exit_participating",
        }:
            seen.add((call["program"].name, call["n_agents"]))
        return native_dispatch(self, **call)

    monkeypatch.setattr(SimulationRuntime, "dispatch", observe_native)
    frames = []
    for width in (3, 12):
        model = _hidden_offer_model(
            observed=True,
            enable_jit=True,
            execution_config=ExecutionConfig(
                device_memory_bytes=None, axis_widths={"agent": width}
            ),
        )
        solution = model.solve(params={}, log_level="off", runtime_checks=False)
        frames.append(
            model.simulate(
                params={},
                solution=solution,
                initial_conditions={
                    "period": jnp.zeros(12, dtype=jnp.int32),
                    "regime_id": jnp.zeros(12, dtype=jnp.int32),
                },
                seed=17,
                log_level="off",
                runtime_checks=False,
            )
            .to_dataframe(use_categorical_codes=True)
            .sort_values("agent_id")
            .reset_index(drop=True)
        )
    assert compiled
    assert {
        (name, width)
        for name in ("simulate_exit_full", "simulate_exit_participating")
        for width in (3, 12)
    } <= seen
    assert_frame_equal(frames[0], frames[1])


@pytest.mark.coverage(
    backends=("cpu", "gpu-small", "gpu-large"), precisions="representative"
)
def test_composition_chunk_profile_inventories_native_queries_and_frames() -> None:
    """Outer admission includes the actual once-only route, not just final actions."""
    model = _hidden_offer_model(observed=True, enable_jit=True)
    solution = model.solve(params={}, log_level="off", runtime_checks=False)
    assert isinstance(solution.values, ValueStore)
    regimes = model._runtime_regimes_for_shape(compile_batch_size=3)
    runtime = regimes["source"].simulation.programs.executor
    assert isinstance(runtime, SimulationRuntime)
    flat_params = model._process_params(params={})
    spaces = frozendict(
        {
            name: regime.solution.state_action_space(
                regime_params=regime_kernel_params(
                    flat_params=flat_params, regime_name=name
                )
            )
            for name, regime in regimes.items()
        }
    )
    profile = profile_simulation_chunk(
        runtime=runtime,
        regimes=regimes,
        flat_params=flat_params,
        base_spaces=spaces,
        values=solution.values,
        ages=model._time,
        initial_conditions=frozendict(
            {
                "age": jnp.zeros(3, dtype=jnp.int32),
                "regime_id": jnp.zeros(3, dtype=jnp.int32),
            }
        ),
        regime_names_to_ids=model.regime_names_to_ids,
        n_agents=3,
        population=3,
        original_population=3,
        widths=frozendict({"agent": 3}),
        independent_taste=False,
        log_level="off",
    )
    assert {
        "core:exit_full",
        "core:exit_participating",
        "route_original_agents",
        "_original_bases",
        "_answer_status",
        "_final_decision",
    } <= {stage.name for stage in profile.stages}


def test_original_innovation_keys_remain_charged_until_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A native output must not discard the still-needed original key bank owner."""
    banks: list[PytreeValue] = []
    checkpoints: list[str] = []
    native_dispatch = SimulationRuntime.dispatch
    host_dispatch = ProfiledSimulationOperations.dispatch

    def observe_native(
        self: SimulationRuntime, **call: Unpack[RuntimeDispatch]
    ) -> PytreeValue:
        if call["program"].name == "simulate_exit_full":
            bank = call["arguments"]["keys"]
            assert all(isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(bank))
            banks.append(cast("PytreeValue", bank))
        return native_dispatch(self, **call)

    def observe_host(
        self: ProfiledSimulationOperations, **call: Unpack[HostDispatch]
    ) -> PytreeValue:
        if call["function"] is route_original_agents:
            assert banks
            missing = resident_bytes_by_device(
                live=measure_buffer_footprint(tree=tuple(banks)),
                arguments=call["live_footprint"](),
                devices=call["budget_devices"],
            )
            assert all(size == 0 for size in missing.values()), (
                f"Original innovation key bank omitted at routing: {dict(missing)}"
            )
            checkpoints.append("route")
        return host_dispatch(self, **call)

    model = _hidden_offer_model(
        observed=False,
        enable_jit=True,
        execution_config=ExecutionConfig(device_memory_bytes=2**26),
    )
    solution = model.solve(params={}, log_level="off", runtime_checks=False)
    with monkeypatch.context() as capture:
        capture.setattr(SimulationRuntime, "dispatch", observe_native)
        capture.setattr(ProfiledSimulationOperations, "dispatch", observe_host)
        model.simulate(
            params={},
            solution=solution,
            initial_conditions={
                "period": jnp.zeros(3, dtype=jnp.int32),
                "regime_id": jnp.zeros(3, dtype=jnp.int32),
            },
            seed=17,
            log_level="off",
            runtime_checks=False,
        )
    assert checkpoints


@pytest.mark.coverage(
    backends=("cpu", "gpu-small", "gpu-large"), precisions="representative"
)
@pytest.mark.parametrize("newlywed", [False, True])
def test_simulated_formation_uses_mapped_lag_and_fresh_consent(
    *, newlywed: bool
) -> None:
    """The same mapped household policy prices formation and acts after routing."""
    model = _household(newlywed=newlywed, enable_jit=True, source_only=True)
    solution = model.solve(params={}, log_level="off", runtime_checks=False)
    frame = model.simulate(
        params={},
        solution=solution,
        initial_conditions={
            "period": jnp.zeros(2, dtype=jnp.int32),
            "regime_id": jnp.zeros(2, dtype=jnp.int32),
            "wealth": jnp.asarray([0.25, 0.75]),
        },
        seed=17,
        log_level="off",
        runtime_checks=False,
    ).to_dataframe(use_categorical_codes=True)
    np.testing.assert_array_equal(
        frame["regime_name"], "couple" if newlywed else "single_f"
    )
    if newlywed:
        assert_array_almost_equal(
            frame[["value_f", "value_m"]], 6.0, decimal=DECIMAL_PRECISION
        )
        np.testing.assert_array_equal(
            frame["own_member"],
            model._regimes["couple"].member_names_to_ids["f"],
        )
        np.testing.assert_array_equal(frame["married_last_period"], 0)
        np.testing.assert_array_equal(frame["action"], 1)
    else:
        assert_array_almost_equal(frame["value"], 5.0, decimal=DECIMAL_PRECISION)


@pytest.mark.coverage(
    backends=("cpu", "gpu-small", "gpu-large"), precisions="representative"
)
def test_simulated_formation_keeps_nested_mapped_lagged_outside_states() -> None:
    """The newborn household's schooling outside options block formation."""
    model = _household(
        newlywed=True, enable_jit=True, source_only=True, outside_lag=True
    )
    solution = model.solve(params={}, log_level="off", runtime_checks=False)
    frame = model.simulate(
        params={},
        solution=solution,
        initial_conditions={
            "period": jnp.zeros(2, dtype=jnp.int32),
            "regime_id": jnp.zeros(2, dtype=jnp.int32),
            "wealth": jnp.asarray([0.25, 0.75]),
        },
        seed=17,
        log_level="off",
        runtime_checks=False,
    ).to_dataframe(use_categorical_codes=True)
    # Nested lag0 maps both single benchmarks to schooling7; no common tuple
    # clears both thresholds, so the source keeps its actual current wealth.
    np.testing.assert_array_equal(frame["regime_name"], "single_f")
    assert_array_almost_equal(frame["value"], [5.5, 6.5], decimal=DECIMAL_PRECISION)


@pytest.mark.coverage(
    backends=("cpu", "gpu-small", "gpu-large"), precisions="representative"
)
def test_hidden_destination_taste_acts_after_strict_leaving_without_repricing() -> None:
    """Source prices log4, commits, then target draws its own unshocked action."""
    model = _rule_model(rule=PCOnActions(tie="leave"), target_taste=True)
    solution = model.solve(params={}, log_level="off", runtime_checks=False)
    assert_array_almost_equal(
        solution.values[0]["single_f"], np.log(4.0), decimal=DECIMAL_PRECISION
    )
    frame = model.simulate(
        params={},
        solution=solution,
        initial_conditions={
            "period": jnp.zeros(12, dtype=jnp.int32),
            "regime_id": jnp.zeros(12, dtype=jnp.int32),
            "wealth": jnp.zeros(12),
        },
        seed=17,
        log_level="off",
        runtime_checks=False,
    ).to_dataframe(use_categorical_codes=True)
    expected = _addressed_taste_actions(
        regime="single_m", values=jnp.asarray([0.0, jnp.log(3.0)])
    )
    np.testing.assert_array_equal(frame["regime_name"], "single_m")
    np.testing.assert_array_equal(frame["action"], expected)
    assert_array_almost_equal(
        frame["value"], np.log(3.0) * expected, decimal=DECIMAL_PRECISION
    )


def _three() -> float:
    return 3.0


def _zero() -> float:
    return 0.0


def _x_flow(x: ContinuousState) -> FloatND:
    return x


def _y_flow(y: ContinuousState) -> FloatND:
    return y


def _into_target(x: ContinuousState) -> FloatND:
    return 10.0 + 0.5 * x


def _into_source(y: ContinuousState) -> FloatND:
    return 20.0 + 0.5 * y


def _next_x(x: ContinuousState) -> FloatND:
    return jnp.minimum(x + 1.0, 100.0)


def _next_y(y: ContinuousState) -> FloatND:
    return jnp.minimum(y + 2.0, 100.0)


def _first_period(period: ScalarInt) -> BoolND:
    return period == 0


def _return_fee() -> float:
    return -0.5


def _opposing_model(*, rule: CompositionRule, reverse: bool = False) -> Model:
    grid = LinSpacedGrid(start=0, stop=100, n_points=3)
    regimes = {
        "source": Regime(
            functions={"utility": _x_flow},
            states={"x": grid},
            state_transitions={"x": _next_x},
            composition_action=CompositionAction(
                destinations={
                    "self": Destination(
                        regime="target",
                        projection={"y": _into_target},
                        utility_adjustment=_adjustment,
                    )
                },
                rule=rule,
                available=_first_period,
            ),
        ),
        "target": Regime(
            functions={"utility": _y_flow},
            states={"y": grid},
            state_transitions={"y": _next_y},
            composition_action=CompositionAction(
                destinations={
                    "self": Destination(
                        regime="source",
                        projection={"x": _into_source},
                        utility_adjustment=_return_fee,
                    )
                },
                rule=rule,
                available=_first_period,
            ),
        ),
        "source_done": Regime(functions={"utility": _x_flow}, states={"x": grid}),
        "target_done": Regime(functions={"utility": _y_flow}, states={"y": grid}),
    }
    return Model(
        regimes=dict(reversed(tuple(regimes.items()))) if reverse else regimes,
        n_periods=2,
        regime_id_class=_OpposingRegimes,
        initial_nodes=InitialNodes(by_period={0: ("source", "target")}),
        edges={
            "source": {"source_done": Periods(values=(0,))},
            "target": {"target_done": Periods(values=(0,))},
        },
    )


def test_reciprocal_unilateral_composition_actions_read_each_other_s_problem() -> None:
    """Each regime leaves from its lowest cell for the other's problem value.

    With discount factor 0.5, a stay is worth `x + 0.5 * (x + 1)` in the source and
    `y + 0.5 * (y + 2)` in the target, capped at 100 next period. At x = 0 the
    target's problem at y = 10 is worth 16, less the fee 0.25; at y = 0 the source's
    problem at x = 20 is worth 30.5, less the fee 0.5. Every other cell stays.
    """
    solution = _opposing_model(rule=PCOnActions()).solve(
        params={"discount_factor": 0.5}, log_level="off", runtime_checks=False
    )
    assert_array_almost_equal(
        np.stack((solution.values[0]["source"], solution.values[0]["target"])),
        [[[15.75], [75.5], [150.0]], [[30.0], [76.0], [150.0]]],
        decimal=DECIMAL_PRECISION,
    )


def _two() -> float:
    return 2.0


def _solve_flow() -> float:
    return 1.0


def _helper_flow(*, benefit: float) -> float:
    return benefit


@pytest.mark.coverage(
    backends=("cpu", "gpu-small", "gpu-large"), precisions="representative"
)
def test_public_composition_action_replay_uses_simulation_phase_helper_closure() -> (
    None
):
    """A target's actual helper yields3 while its solve-period price was2."""
    model = Model(
        regimes={
            "target": Regime(
                functions={
                    "utility": _helper_flow,
                    "benefit": Phased(solve=_two, simulate=_three),
                }
            ),
            "source": Regime(
                functions={"utility": _solve_flow},
                composition_action=CompositionAction(
                    destinations={"self": Destination(regime="target", projection={})},
                    rule=PCOnActions(),
                ),
            ),
        },
        n_periods=1,
        regime_id_class=_RegimeId,
        initial_nodes=InitialNodes(by_period={0: "source"}),
        edges={},
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )
    solution = model.solve(params={}, log_level="off", runtime_checks=False)
    assert_array_almost_equal(
        solution.values[0]["source"], 2.0, decimal=DECIMAL_PRECISION
    )
    frame = model.simulate(
        params={},
        solution=solution,
        initial_conditions={
            "period": jnp.zeros(1, dtype=jnp.int32),
            "regime_id": jnp.zeros(1, dtype=jnp.int32),
        },
        seed=17,
        log_level="off",
        runtime_checks=False,
    ).to_dataframe(use_categorical_codes=True)
    np.testing.assert_array_equal(frame["regime_name"], "target")
    assert_array_almost_equal(frame["value"], 3.0, decimal=DECIMAL_PRECISION)


_SCALE = 3.0

# Agent counts below, at and just above one block of agents evaluated together,
# and one spanning three blocks with a padded remainder.
_MULTI_TILE_AGENT_COUNT = 2 * BOOTSTRAP_TILE_WIDTH_CAP + 2


def _branching_agent(
    *,
    x: ContinuousState,
    threefry_key: jax.Array,
    rbg_key: jax.Array,
    empty: FloatND,
    scale: FloatND,
) -> ParticipatingCompositionOutput:
    """One agent whose untaken branch is undefined: a log of a negative number.

    `empty` is a per-agent array without elements, such as a roster no agent
    fills; it is read and published with nothing but its shape.
    """
    taken = x > 0
    value = jax.lax.cond(taken, lambda: jnp.log(x) * scale, lambda: -x) + jnp.sum(empty)
    physical = {
        "uniform": _draw_base_value(key=threefry_key, uniform=True),
        "normal": _draw_base_value(key=rbg_key, uniform=False),
    }
    answer = (value, taken.astype(jnp.int32), taken, ~taken, jnp.ones((), jnp.int32))
    frame = (
        frozendict(physical),
        frozendict(),
        frozendict(),
        frozendict(),
        frozendict(),
        frozendict(),
        taken,
        frozendict(),
    )
    return answer, frame, frozendict({"value": value, "empty": empty * scale})


def _published(
    output: OriginalCompositionOutput | ParticipatingCompositionOutput,
) -> dict[str, jax.Array]:
    answer, frame = output[0], output[1]
    return {
        "decision_value": jnp.asarray(answer[0]),
        "action_index": jnp.asarray(answer[1]),
        "support": jnp.asarray(answer[2]),
        "uniform": jnp.asarray(frame[0]["uniform"]),
        "normal": jnp.asarray(frame[0]["normal"]),
    }


def _agent_rows(*, n_agents: int, rbg: bool) -> dict[str, jax.Array]:
    threefry = jax.random.split(jax.random.key(0), n_agents)
    return {
        "x": jnp.linspace(-1.0, 1.0, n_agents),
        "threefry_key": threefry,
        # A key implementation other than threefry carries the scalar-dispatch axis.
        "rbg_key": (
            jax.random.split(jax.random.key(1, impl="rbg"), n_agents)[:, None]
            if rbg
            else threefry
        ),
        "empty": jnp.zeros((n_agents, 0)),
    }


def _decide_batched(rows: dict[str, jax.Array]) -> dict[str, jax.Array]:
    decision = _BatchedCompositionDecision(body=_branching_agent)
    return _published(jax.vmap(partial(decision, scale=jnp.asarray(_SCALE)))(**rows))


def _decide_one_agent(row: dict[str, jax.Array]) -> dict[str, jax.Array]:
    return _published(_branching_agent(**row, scale=jnp.asarray(_SCALE)))


def _decide_one_by_one(rows: dict[str, jax.Array]) -> dict[str, jax.Array]:
    return jax.lax.map(_decide_one_agent, rows)


def _scan_lengths(*, jaxpr: Jaxpr) -> list[int]:
    """Return the trip count of every scan in a jaxpr and in its nested jaxprs."""
    lengths = []
    for equation in jaxpr.eqns:
        if equation.primitive.name == "scan":
            lengths.append(int(equation.params["length"]))
        for param in equation.params.values():
            for inner in param if isinstance(param, tuple) else (param,):
                if isinstance(inner, ClosedJaxpr):
                    lengths.extend(_scan_lengths(jaxpr=inner.jaxpr))
                elif isinstance(inner, Jaxpr):
                    lengths.extend(_scan_lengths(jaxpr=inner))
    return lengths


@pytest.mark.parametrize("n_agents", [_MULTI_TILE_AGENT_COUNT])
def test_composition_action_decision_loops_over_blocks_not_agents(
    n_agents: int,
) -> None:
    """Batched agents run vectorized in blocks; no loop steps once per agent."""
    rows = _agent_rows(n_agents=n_agents, rbg=False)
    traced = jax.make_jaxpr(_decide_batched)(rows)
    assert max(_scan_lengths(jaxpr=traced.jaxpr), default=1) <= math.ceil(
        n_agents / BOOTSTRAP_TILE_WIDTH_CAP
    )


@pytest.mark.parametrize("output", ["action_index", "support", "uniform", "normal"])
@pytest.mark.parametrize("n_agents", [_MULTI_TILE_AGENT_COUNT])
def test_composition_action_decision_choices_and_draws_match_one_agent_at_a_time(
    *, n_agents: int, output: str
) -> None:
    """Branch choices and both key implementations' draws are each agent's own."""
    rows = _agent_rows(n_agents=n_agents, rbg=True)
    got = jax.jit(_decide_batched)(rows)[output]
    expected = jax.jit(_decide_one_by_one)(rows)[output]
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("n_agents", [_MULTI_TILE_AGENT_COUNT])
def test_composition_action_decision_values_match_one_agent_at_a_time(
    n_agents: int,
) -> None:
    """The taken branch's value reaches each agent; the untaken branch's never."""
    rows = _agent_rows(n_agents=n_agents, rbg=True)
    got = jax.jit(_decide_batched)(rows)["decision_value"]
    expected = jax.jit(_decide_one_by_one)(rows)["decision_value"]
    assert_agrees_to_ulp(got=got, expected=expected, n_ulp=4)


def _joining_household(*, config: ExecutionConfig) -> Model:
    """A new couple starts at node zero and renegotiates before choosing."""
    base = renegotiation._model(values=renegotiation._VALUES)
    single = Regime(
        functions={"utility": _zero},
        composition_action=CompositionAction(
            destinations={
                "self": Destination(
                    regime="couple", role="f", projection={"mu": _newlywed}
                )
            },
            rule=Consent(
                counterparty=Counterparty(regime="single_m", role="m", projection={})
            ),
        ),
    )
    return Model(
        regimes={**base.user_regimes, "single_f": single},
        initial_nodes=InitialNodes(by_period={0: "single_f"}),
        regime_id_class=renegotiation._Household,
        n_periods=1,
        edges={},
        execution_config=config,
        enable_jit=True,
    )


@pytest.mark.parametrize("case", ["none", "original", "participating"])
def test_profile_covers_composition_update_specializations(
    *,
    monkeypatch: pytest.MonkeyPatch,
    case: Literal["none", "original", "participating"],
) -> None:
    """Profile each exact host specialization before the first concrete dispatch."""
    config = ExecutionConfig(device_memory_bytes=2**30, axis_widths={"agent": 3})
    if case == "none":
        model = _hidden_offer_model(
            observed=True, enable_jit=True, execution_config=config
        )
        initial = "source"
    elif case == "original":
        model = renegotiation._model(
            values=renegotiation._VALUES, execution_config=config
        )
        initial = "couple"
    else:
        model = _joining_household(config=config)
        initial = "single_f"
    inputs = {
        "period": jnp.zeros(3, dtype=jnp.int32),
        "regime_id": jnp.full(3, model.regime_names_to_ids[initial], dtype=jnp.int32),
    }
    if case == "original":
        inputs["mu"] = jnp.asarray([0, 3, 1], dtype=jnp.int32)
        inputs["own_member"] = jnp.full(
            3, model.member_names_to_ids["f"], dtype=jnp.int32
        )

    dispatched = set()
    missing = []
    dispatch = ProfiledSimulationOperations.dispatch

    def observe_host(
        self: ProfiledSimulationOperations, **call: Unpack[HostDispatch]
    ) -> PytreeValue:
        operation = call["function"]
        if operation is route_original_agents:
            name = "route_original_agents"
        elif operation is apply_retained_state_updates:
            name = "apply_retained_state_updates"
        else:
            return dispatch(self, **call)
        before = set(self.cache)
        output = dispatch(self, **call)
        dispatched.add(name)
        if self.cache.keys() - before:
            missing.append(name)
        return output

    solution = model.solve(params={}, log_level="off", runtime_checks=False)
    monkeypatch.setattr(ProfiledSimulationOperations, "dispatch", observe_host)
    frame = (
        model.simulate(
            params={},
            solution=solution,
            initial_conditions=inputs,
            seed=17,
            log_level="off",
            runtime_checks=False,
        )
        .to_dataframe(use_categorical_codes=True)
        .sort_values("agent_id")
    )
    np.testing.assert_array_equal(frame["agent_id"], [0, 1, 2])
    if case != "none":
        np.testing.assert_array_equal(frame["regime_name"], "couple")
        expected = [2, 3, 2] if case == "original" else [2, 2, 2]
        np.testing.assert_array_equal(frame["mu"], expected)
        np.testing.assert_array_equal(frame["choice"], expected)
        assert "apply_retained_state_updates" in dispatched
    assert "route_original_agents" in dispatched
    assert not missing


def test_composition_dispatch_owns_only_live_membership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replace the empty membership and keep every pending period input charged."""
    spent: list[weakref.ReferenceType[jax.Array]] = []
    pending: list[weakref.ReferenceType[jax.Array]] = []
    seen: set[str] = set()
    host_dispatch = ProfiledSimulationOperations.dispatch
    native_dispatch = SimulationRuntime.dispatch

    def observe_host(
        self: ProfiledSimulationOperations, **call: Unpack[HostDispatch]
    ) -> PytreeValue:
        operation = call["function"]
        if operation is membership._activate_agent_membership:
            for name in ("regime_ids", "own_member"):
                original = call["arguments"][name]
                assert isinstance(original, jax.Array)
                spent.append(weakref.ref(original))
        output = host_dispatch(self, **call)
        if operation in (
            _period_age,
            membership._activate_agent_membership,
            empty_gated_entries,
        ):
            pending.extend(weakref.ref(leaf) for leaf in jax.tree.leaves(output))
        return output

    def observe_native(
        self: SimulationRuntime, **call: Unpack[RuntimeDispatch]
    ) -> PytreeValue:
        family = call["program"].name
        if family in {"simulate_exit_full", "simulate_exit_participating"}:
            seen.add(family)
            assert len(spent) == 2
            assert all(ref() is None for ref in spent)
            live = tuple(ref() for ref in pending)
            assert len(live) == 4
            assert all(leaf is not None for leaf in live)
            residency = call["residency"]
            assert residency is not None
            missing = resident_bytes_by_device(
                live=measure_buffer_footprint(tree=live),
                arguments=residency.live_footprint(),
                devices=residency.budget_devices,
            )
            assert all(size == 0 for size in missing.values())
        return native_dispatch(self, **call)

    model = _hidden_offer_model(
        observed=True,
        enable_jit=True,
        execution_config=ExecutionConfig(
            device_memory_bytes=2**30, axis_widths={"agent": 3}
        ),
    )
    solution = model.solve(params={}, log_level="off", runtime_checks=False)
    monkeypatch.setattr(ProfiledSimulationOperations, "dispatch", observe_host)
    monkeypatch.setattr(SimulationRuntime, "dispatch", observe_native)
    model.simulate(
        params={},
        solution=solution,
        initial_conditions={
            "period": jnp.zeros(3, dtype=jnp.int32),
            "regime_id": jnp.full(
                3, model.regime_names_to_ids["source"], dtype=jnp.int32
            ),
        },
        seed=17,
        log_level="off",
        runtime_checks=False,
    )
    assert seen == {"simulate_exit_full", "simulate_exit_participating"}
