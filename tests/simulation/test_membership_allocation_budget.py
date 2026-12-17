"""Agent membership allocations must enter the simulation workspace guard."""

import dataclasses
import functools
import inspect
import sys
import weakref
from collections.abc import Callable, Mapping
from types import CodeType
from typing import Concatenate, NotRequired, TypedDict, Unpack

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.engine import Regime
from _lcm.simulation import initial_conditions
from _lcm.simulation import membership as membership_module
from _lcm.simulation import simulate as simulation_module
from _lcm.simulation.chunk_operations import _period_age
from _lcm.simulation.host_operations import ProfiledSimulationOperations
from _lcm.simulation.membership import (
    activate_agent_membership,
    initialize_agent_membership,
)
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    measure_buffer_footprint,
    resident_bytes_by_device,
)
from _lcm.typing import PlacedTree, PytreeByPeriod, PytreeValue, StatesPerRegime
from lcm import DiscreteGrid, Model, categorical
from lcm.execution import ExecutionConfig
from lcm.typing import (
    ContinuousState,
    DiscreteState,
    Float1D,
    FloatND,
    Int1D,
    RegimeName,
    ScalarInt,
    StateName,
)
from tests.simulation._callback_types import HostDispatch, OperandPlacement
from tests.simulation.test_budget_lifecycle import (
    _LifecycleRegimeId,
    _stateful_target_model,
)
from tests.test_models.initial_nodes import initial_nodes_of


class _InitialStateInputs(TypedDict):
    initial_states: Mapping[StateName, Float1D | Int1D]
    regimes: frozendict[RegimeName, Regime]
    device_ids: NotRequired[tuple[int, ...]]
    memory: NotRequired[SimulationMemory | None]


def _run_with_membership_guard[**P, Result](
    *,
    original: Callable[P, Result],
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    observations: list[bool],
) -> Callable[P, Result]:
    def call(*args: P.args, **kwargs: P.kwargs) -> Result:
        """Inspect the pure membership body during abstract profiling or execution."""
        function_name = "full_like" if operation == "empty_carriers" else "where"
        target_name = (
            "_empty_agent_membership"
            if operation == "empty_carriers"
            else "_activate_agent_membership"
        )
        target_code = inspect.unwrap(getattr(membership_module, target_name)).__code__
        numerical_function = getattr(jnp, function_name)
        with monkeypatch.context() as guard:
            guard.setattr(
                jnp,
                function_name,
                _guard_first_agent_allocation(
                    original=numerical_function,
                    operation=operation,
                    observations=observations,
                    target_code=target_code,
                ),
            )
            return original(*args, **kwargs)

    return call


def _guard_first_agent_allocation[**P, Result](
    *,
    original: Callable[P, Result],
    operation: str,
    observations: list[bool],
    target_code: CodeType,
) -> Callable[P, Result]:
    def call(*args: P.args, **kwargs: P.kwargs) -> Result:
        """The first agent-sized operation must be traced before it executes."""
        operand = (
            args[0]
            if args
            else kwargs["a" if operation == "empty_carriers" else "condition"]
        )
        if (
            sys._getframe(1).f_code is target_code
            and not observations
            and getattr(operand, "shape", None) == (1,)
        ):
            traced = isinstance(operand, jax.core.Tracer)
            observations.append(traced)
            if not traced:
                raise AssertionError(
                    f"Unprofiled simulation membership allocation: {operation}"
                )
        return original(*args, **kwargs)

    return call


@pytest.mark.parametrize("operation", ["empty_carriers", "activation"])
def test_budgeted_membership_setup_allocates_inside_profiled_code(
    *, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """Workspace admission covers empty membership and each agent's entry."""
    model = _stateful_target_model()
    params = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
    initial = {
        "wealth": jnp.asarray([2.0]),
        "age": jnp.asarray([0.0]),
        "regime_id": jnp.asarray([_LifecycleRegimeId.alive], dtype=jnp.int32),
    }
    solution = model.solve(params=params, log_level="off")
    observations: list[bool] = []
    # Whole-chunk admission traces the body before entering the agent loop.
    # Observe its primitives across the whole call, keeping its function identity.
    result = _run_with_membership_guard(
        original=model.simulate,
        monkeypatch=monkeypatch,
        operation=operation,
        observations=observations,
    )(
        params=params,
        initial_conditions=initial,
        solution=solution,
        log_level="off",
        seed=42,
    )
    assert observations == [True]
    np.testing.assert_array_equal(result.raw_results["alive"][0].in_regime, [True])


@pytest.mark.parametrize("budgeted", [False, True])
def test_membership_activation_preserves_rows_outside_their_entry_period(
    *,
    budgeted: bool,
) -> None:
    """A row-wise entry rule preserves prior regimes and roles at every other age."""
    inputs = {
        "starting_periods": jnp.asarray([0, 2, 1, 2], dtype=jnp.int32),
        "initial_regime_ids": jnp.asarray([1, 2, 3, 4], dtype=jnp.int32),
        "initial_own_member": jnp.asarray([5, 6, 7, 8], dtype=jnp.int32),
        "regime_ids": jnp.asarray([11, 12, 13, 14], dtype=jnp.int32),
        "own_member": jnp.asarray([21, 22, 23, 24], dtype=jnp.int32),
    }
    originals = {name: np.asarray(value).copy() for name, value in inputs.items()}
    devices = (jax.devices()[0],)
    memory = (
        SimulationMemory.open(
            budget_bytes=2**28,
            devices=devices,
            agent_devices=devices,
            operations=ProfiledSimulationOperations(),
            inputs=measure_buffer_footprint(tree=frozendict(inputs)),
        )
        if budgeted
        else None
    )
    (empty_regimes, empty_roles), _ = initialize_agent_membership(
        initial_regime_ids=inputs["initial_regime_ids"],
        initial_own_member=inputs["initial_own_member"],
        memory=memory,
    )
    np.testing.assert_array_equal(empty_regimes, [-(2**31)] * 4)
    np.testing.assert_array_equal(empty_roles, [-1, -1, -1, -1])
    for period in range(4):
        (regimes, roles), _ = activate_agent_membership(
            period=period, memory=memory, **inputs
        )
        for actual, old_name, initial_name in (
            (regimes, "regime_ids", "initial_regime_ids"),
            (roles, "own_member", "initial_own_member"),
        ):
            expected = [
                initial if entry == period else old
                for entry, initial, old in zip(
                    originals["starting_periods"],
                    originals[initial_name],
                    originals[old_name],
                    strict=True,
                )
            ]
            assert actual.dtype == np.dtype(np.int32)
            np.testing.assert_array_equal(actual, expected)
    for name, original in originals.items():
        np.testing.assert_array_equal(inputs[name], original)
    if memory is not None:
        # Period is a dynamic input: one executable for setup and one for entry.
        assert len(memory.operations.cache) == 2


@categorical(ordered=False)
class _MembershipKind:
    first: ScalarInt
    second: ScalarInt


def _membership_next_kind() -> ScalarInt:
    return _MembershipKind.second


def _membership_terminal_utility(
    *, wealth: ContinuousState, kind: DiscreteState
) -> FloatND:
    return wealth + kind


@dataclasses.dataclass(kw_only=True)
class _ObservedMembershipRoots:
    channel: str
    initial: DeviceBufferFootprint | None = None
    states: tuple[weakref.ReferenceType[jax.Array], ...] = ()
    age: weakref.ReferenceType[jax.Array] | None = None
    original_ages: DeviceBufferFootprint | None = None
    expected_age: np.ndarray | None = None
    reached: int = 0
    produced: tuple[weakref.ReferenceType[jax.Array], ...] = ()


def _capture_initial_state_roots(
    *,
    original: Callable[..., tuple[StatesPerRegime, SimulationMemory | None]],
    observed: _ObservedMembershipRoots,
    **kwargs: Unpack[_InitialStateInputs],
) -> tuple[StatesPerRegime, SimulationMemory | None]:
    observed.initial = measure_buffer_footprint(
        tree=frozendict(kwargs["initial_states"])
    )
    states, memory = original(**kwargs)
    observed.states = tuple(weakref.ref(array) for array in jax.tree.leaves(states))
    return states, memory


def _capture_placed_age(
    *,
    original: Callable[..., frozendict[str, PlacedTree]],
    observed: _ObservedMembershipRoots,
    **kwargs: Unpack[OperandPlacement],
) -> frozendict[str, PlacedTree]:
    result = original(**kwargs)
    if set(kwargs["arguments"]) == {"age"}:
        age = result["age"]
        assert isinstance(age, jax.Array)
        observed.age = weakref.ref(age)
        observed.expected_age = np.asarray(kwargs["arguments"]["age"]).copy()
    return result


# keyword-only-exempt: library-callback=functools.partialmethod
def _inspect_membership_roots(
    self: ProfiledSimulationOperations,
    *,
    original: Callable[Concatenate[ProfiledSimulationOperations, ...], PytreeValue],
    observed: _ObservedMembershipRoots,
    **kwargs: Unpack[HostDispatch],
) -> PytreeValue:
    target = (
        membership_module._empty_agent_membership
        if observed.channel == "states"
        else membership_module._activate_agent_membership
    )
    if kwargs["function"] is target:
        devices = kwargs["budget_devices"]
        if observed.channel == "states":
            arrays = tuple(reference() for reference in observed.states)
            originals = observed.initial
        else:
            assert observed.age is not None
            arrays = (observed.age(),)
            originals = observed.original_ages
            np.testing.assert_array_equal(arrays[0], observed.expected_age)
        assert arrays
        assert all(array is not None for array in arrays)
        assert originals is not None
        actual = measure_buffer_footprint(tree=arrays)
        fresh = resident_bytes_by_device(
            live=actual, arguments=originals, devices=devices
        )
        assert sum(fresh.values()) > 0, "Inventory fixture must expose fresh payload"
        missing = resident_bytes_by_device(
            live=actual, arguments=kwargs["live_footprint"](), devices=devices
        )
        assert all(size == 0 for size in missing.values()), (
            f"Membership {observed.channel} missing from live inventory: "
            f"{dict(missing)}"
        )
        assert all(
            array is not None and array.sharding.device_set == set(kwargs["devices"])
            for array in arrays
        )
        observed.reached += 1
    result = original(self, **kwargs)
    producer_functions = (
        (initial_conditions._cast_carrier, initial_conditions._fill_carrier)
        if observed.channel == "states"
        else (_period_age,)
    )
    if kwargs["function"] in producer_functions:
        # Capture before SimulationMemory.run enrolls this operation's result.
        # The later explicit handoff may enroll the same arrays a second time.
        observed.produced += tuple(
            weakref.ref(array) for array in jax.tree.leaves(result)
        )
    return result


# keyword-only-exempt: library-callback=jax.tree.map
def _omit_membership_leaf(
    value: PytreeByPeriod, *, observed: _ObservedMembershipRoots
) -> PytreeByPeriod:
    """Omit only the captured new roots, preserving every unrelated live operand."""
    return None if any(value is ref() for ref in observed.produced) else value


# keyword-only-exempt: library-callback=functools.partialmethod
def _omit_observed_membership_hold(
    self: SimulationMemory,
    *,
    tree: PytreeByPeriod,
    original: Callable[..., SimulationMemory],
    observed: _ObservedMembershipRoots,
) -> SimulationMemory:
    return original(
        self,
        tree=jax.tree.map(
            functools.partial(_omit_membership_leaf, observed=observed), tree
        ),
    )


def _assert_public_membership_inventory(
    *, monkeypatch: pytest.MonkeyPatch, channel: str, omit_hold: bool
) -> None:
    base = _stateful_target_model()
    model = Model(
        edges=base.edges,
        regimes={
            name: dataclasses.replace(
                regime,
                functions={
                    **regime.functions,
                    "utility": (
                        _membership_terminal_utility
                        if base.graph.laws[name].terminal
                        else regime.functions["utility"]
                    ),
                },
                state_order=(
                    (*regime.state_order, "kind")
                    if base.graph.laws[name].terminal
                    else regime.state_order
                ),
                states=(
                    {
                        **regime.states,
                        "kind": DiscreteGrid(category_class=_MembershipKind),
                    }
                    if base.graph.laws[name].terminal
                    else regime.states
                ),
                state_transitions=(
                    {}
                    if base.graph.laws[name].terminal
                    else {**regime.state_transitions, "kind": _membership_next_kind}
                ),
            )
            for name, regime in base.user_regimes.items()
        },
        ages=base.ages,
        regime_id_class=_LifecycleRegimeId,
        execution_config=ExecutionConfig(device_memory_bytes=2**32),
        initial_nodes=initial_nodes_of(model=base),
    )
    params = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
    initial = {
        "wealth": jnp.asarray([2.0]),
        "age": jnp.asarray([0.0]),
        "regime_id": jnp.asarray([_LifecycleRegimeId.alive], dtype=jnp.int32),
    }
    solution = model.solve(params=params, log_level="off")
    assert model.ages is not None
    observed = _ObservedMembershipRoots(
        channel=channel, original_ages=measure_buffer_footprint(tree=model.ages.values)
    )
    monkeypatch.setattr(
        simulation_module,
        "build_initial_states",
        functools.partial(
            _capture_initial_state_roots,
            original=simulation_module.build_initial_states,
            observed=observed,
        ),
    )
    monkeypatch.setattr(
        simulation_module,
        "place_simulation_arguments",
        functools.partial(
            _capture_placed_age,
            original=simulation_module.place_simulation_arguments,
            observed=observed,
        ),
    )
    monkeypatch.setattr(
        ProfiledSimulationOperations,
        "dispatch",
        functools.partialmethod(
            _inspect_membership_roots,
            original=ProfiledSimulationOperations.dispatch,
            observed=observed,
        ),
    )
    if omit_hold:
        monkeypatch.setattr(
            SimulationMemory,
            "with_held",
            functools.partialmethod(
                _omit_observed_membership_hold,
                original=SimulationMemory.with_held,
                observed=observed,
            ),
        )
    result = model.simulate(
        params=params,
        initial_conditions=initial,
        solution=solution,
        log_level="off",
        seed=42,
    )
    assert observed.reached == (1 if channel == "states" else model.n_periods)
    np.testing.assert_array_equal(result.raw_results["done"][1].states["kind"], [1])
    np.testing.assert_array_equal(initial["wealth"], [2.0])


@pytest.mark.parametrize("channel", ["states", "age"])
def test_membership_admission_counts_new_public_path_roots(
    *, monkeypatch: pytest.MonkeyPatch, channel: str
) -> None:
    """Actual filled/cast state and placed age arrays enter the next admission."""
    _assert_public_membership_inventory(
        monkeypatch=monkeypatch, channel=channel, omit_hold=False
    )


@pytest.mark.parametrize("channel", ["states", "age"])
def test_missing_membership_root_handoff_is_detected(
    *, monkeypatch: pytest.MonkeyPatch, channel: str
) -> None:
    """Reject omission from both the profiled result and explicit handoff owners."""
    with pytest.raises(AssertionError, match=f"Membership {channel} missing"):
        _assert_public_membership_inventory(
            monkeypatch=monkeypatch, channel=channel, omit_hold=True
        )
