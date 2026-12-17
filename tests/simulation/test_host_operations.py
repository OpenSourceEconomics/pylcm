"""Budgeted host operations keep exact arithmetic and recheck live residency.

Run this file alone: its ordered-mesh control requires a fresh four-device process.
"""

import dataclasses
import gc
import weakref
from collections.abc import Callable, Mapping
from functools import partialmethod
from typing import TypedDict

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.execution.workspace_planning import compiler_peak_bytes
from _lcm.simulation.host_operations import (
    ProfiledSimulationOperations,
    _abstract_operation,
    store_entry,
)
from _lcm.simulation.membership import initialize_agent_membership
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.operand_placement import agent_operand_sharding
from _lcm.simulation.residency import DeviceBufferFootprint, measure_buffer_footprint
from _lcm.simulation.runtime import _build_context, _operand_signature
from _lcm.simulation.simulate import _lookup_values_from_indices
from _lcm.simulation.transitions import (
    _advance_states_for_agents,
    _draw_random_regime_ids,
)
from _lcm.typing import FootprintTree, PytreeValue, ShapeDtypePytree
from lcm._solver_api.shared_cache import SharedCache
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import ReferenceName
from tests.conftest import assert_agrees_to_ulp

try:
    jax.config.update("jax_num_cpu_devices", 4)
    jax.config.update("jax_platform_name", "cpu")
    _TOPOLOGY_AVAILABLE = True
except RuntimeError:
    _TOPOLOGY_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not _TOPOLOGY_AVAILABLE, reason="Requires a fresh four-CPU-device process"
)


class _DispatchArguments(TypedDict):
    function: Callable[..., PytreeValue]
    arguments: frozendict[ReferenceName, PytreeValue]
    agent_arg_names: tuple[ReferenceName, ...]
    devices: tuple[jax.Device, ...]
    live_footprint: Callable[[], DeviceBufferFootprint]
    budget_devices: tuple[jax.Device, ...]


class _BudgetedDispatchArguments(_DispatchArguments):
    budget_bytes: int


@dataclasses.dataclass(frozen=True, kw_only=True)
class _OwnedInputs:
    arrays: list[FootprintTree]

    def __call__(self) -> DeviceBufferFootprint:
        jax.block_until_ready(self.arrays)
        return measure_buffer_footprint(tree=tuple(self.arrays))


def _shift(*, state: jax.Array, offset: float = 1.0) -> jax.Array:
    return state + offset


def _typed_static_shift(*, state: jax.Array, selector: bool | int) -> jax.Array:
    return state + (1 if type(selector) is bool else 2)


def _static_zero_sign(*, state: jax.Array, selector: float) -> jax.Array:
    return jnp.full(state.shape, jnp.signbit(selector))


def _operation_case(
    *, name: str
) -> tuple[
    Callable[..., PytreeValue], dict[ReferenceName, PytreeValue], tuple[str, ...]
]:
    if name == "merge":
        return (
            _advance_states_for_agents,
            {
                "states_per_regime": frozendict(
                    {"target": frozendict({"wealth": jnp.arange(6.0)})}
                ),
                "next_states_per_regime": frozendict(
                    {"target": frozendict({"wealth": jnp.arange(6.0) + 2})}
                ),
                "agent_indices": jnp.asarray([True, False, True, False, True, False]),
            },
            ("states_per_regime", "next_states_per_regime", "agent_indices"),
        )
    if name == "draw":
        return (
            _draw_random_regime_ids,
            {
                "keys": jax.random.split(jax.random.key(72), 6),
                "prob_rows": (jnp.full(6, 0.3), jnp.full(6, 0.7)),
                "regime_ids": jnp.asarray([2, 5], dtype=jnp.int32),
            },
            ("keys", "prob_rows"),
        )
    return (
        _lookup_values_from_indices,
        {
            "flat_indices": jnp.asarray([0, 3, 7, 12, 1, 14], dtype=jnp.int32),
            "grids": (jnp.arange(3.0), jnp.arange(5.0)),
        },
        ("flat_indices",),
    )


@pytest.mark.parametrize("operation", ["merge", "draw", "gather"])
def test_profiled_operations_preserve_original_arithmetic(*, operation: str) -> None:
    function, arguments, agent_names = _operation_case(name=operation)
    expected = function(**arguments)
    dispatcher = ProfiledSimulationOperations()
    actual = dispatcher.dispatch(
        function=function,
        arguments=frozendict(arguments),
        agent_arg_names=agent_names,
        devices=(jax.devices()[0],),
        live_footprint=_OwnedInputs(arrays=[frozendict(arguments)]),
        budget_devices=(jax.devices()[0],),
        budget_bytes=1_000_000,
    )
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for got, wanted in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert got.dtype == wanted.dtype
        if np.issubdtype(got.dtype, np.floating):
            assert_agrees_to_ulp(
                got=np.asarray(got), expected=np.asarray(wanted), n_ulp=0
            )
        else:
            np.testing.assert_array_equal(got, wanted)
    assert len(dispatcher.cache) == 1
    assert next(iter(dispatcher.cache.values())).peak_bytes > 0


def test_retained_growth_rechecks_the_same_cached_executable() -> None:
    state = jnp.arange(4.0)
    provider = _OwnedInputs(arrays=[state])
    dispatcher = ProfiledSimulationOperations()
    kwargs: _DispatchArguments = {
        "function": _shift,
        "arguments": frozendict({"state": state}),
        "agent_arg_names": ("state",),
        "devices": (jax.devices()[0],),
        "live_footprint": provider,
        "budget_devices": (jax.devices()[0],),
    }
    result = dispatcher.dispatch(**kwargs, budget_bytes=1_000_000)
    compiled = next(iter(dispatcher.cache.values()))
    budget = compiled.reservation_bytes + 20
    del result
    provider.arrays.append(jnp.ones(16, dtype=jnp.uint8))
    result = dispatcher.dispatch(**kwargs, budget_bytes=budget)
    assert next(iter(dispatcher.cache.values())) is compiled
    del result
    provider.arrays.append(jnp.ones(16, dtype=jnp.uint8))
    with pytest.raises(ExecutionPlanningError, match="No workspace-width candidate"):
        dispatcher.dispatch(**kwargs, budget_bytes=budget)
    assert next(iter(dispatcher.cache.values())) is compiled
    assert len(dispatcher.cache) == 1
    state_ref, provider_ref = weakref.ref(state), weakref.ref(provider)
    del kwargs, provider, state
    gc.collect()
    assert state_ref() is None
    assert provider_ref() is None


def test_impossible_inventory_refuses_before_compilation() -> None:
    state = jnp.arange(4.0)
    dispatcher = ProfiledSimulationOperations()
    with pytest.raises(ExecutionPlanningError, match="budget"):
        dispatcher.dispatch(
            function=_shift,
            arguments=frozendict({"state": state}),
            agent_arg_names=("state",),
            devices=(jax.devices()[0],),
            live_footprint=_OwnedInputs(arrays=[state]),
            budget_devices=(jax.devices()[0],),
            budget_bytes=1,
        )
    assert dispatcher.cache == {}


def test_dispatch_rejects_a_closure_before_caching_it() -> None:
    """A dispatched closure raises and leaves the operation cache empty."""
    offset = 1.0

    def shift_by_offset(state: jax.Array) -> jax.Array:
        return state + offset

    state = jnp.arange(4.0)
    dispatcher = ProfiledSimulationOperations()
    with pytest.raises(ExecutionPlanningError, match="module-level"):
        dispatcher.dispatch(
            function=shift_by_offset,
            arguments=frozendict({"state": state}),
            agent_arg_names=("state",),
            devices=(jax.devices()[0],),
            live_footprint=_OwnedInputs(arrays=[state]),
            budget_devices=(jax.devices()[0],),
            budget_bytes=1_000_000,
        )
    assert dispatcher.cache == {}


def test_static_bindings_include_types() -> None:
    dispatcher = ProfiledSimulationOperations()
    state = jnp.arange(4.0)
    kwargs: _BudgetedDispatchArguments = {
        "function": _typed_static_shift,
        "arguments": frozendict({"state": state}),
        "agent_arg_names": ("state",),
        "devices": (jax.devices()[0],),
        "live_footprint": _OwnedInputs(arrays=[state]),
        "budget_devices": (jax.devices()[0],),
        "budget_bytes": 1_000_000,
    }
    boolean = dispatcher.dispatch(
        **kwargs, static_arguments=frozendict({"selector": True})
    )
    integer = dispatcher.dispatch(
        **kwargs, static_arguments=frozendict({"selector": 1})
    )
    np.testing.assert_array_equal(boolean, np.arange(4.0) + 1)
    np.testing.assert_array_equal(integer, np.arange(4.0) + 2)
    assert len(dispatcher.cache) == 2


def test_ordered_agent_meshes_have_distinct_compiled_placement() -> None:
    devices = jax.devices()
    dispatcher = ProfiledSimulationOperations()
    for ordered in (
        (devices[3], devices[1], devices[2]),
        (devices[2], devices[3], devices[1]),
    ):
        mesh = jax.make_mesh(
            (3,), ("X",), (jax.sharding.AxisType.Auto,), devices=ordered
        )
        state = jax.device_put(jnp.arange(6.0), jax.NamedSharding(mesh, jax.P("X")))
        result = dispatcher.dispatch(
            function=_shift,
            arguments=frozendict({"state": state}),
            agent_arg_names=("state",),
            devices=ordered,
            live_footprint=_OwnedInputs(arrays=[state]),
            budget_devices=tuple(devices),
            budget_bytes=1_000_000,
        )
        assert isinstance(result, jax.Array)
        assert isinstance(result.sharding, jax.NamedSharding)
        assert tuple(result.sharding.mesh.devices.flat) == ordered
        np.testing.assert_array_equal(result, np.arange(6.0) + 1)
    assert len(dispatcher.cache) == 2


def test_static_float_bindings_preserve_signed_zero() -> None:
    dispatcher = ProfiledSimulationOperations()
    state = jnp.arange(4.0)
    for selector in (0.0, -0.0):
        result = dispatcher.dispatch(
            function=_static_zero_sign,
            arguments=frozendict({"state": state}),
            agent_arg_names=("state",),
            devices=(jax.devices()[0],),
            live_footprint=_OwnedInputs(arrays=[state]),
            budget_devices=(jax.devices()[0],),
            budget_bytes=1_000_000,
            static_arguments=frozendict({"selector": selector}),
        )
        np.testing.assert_array_equal(result, np.full(4, np.signbit(selector)))
    assert len(dispatcher.cache) == 2


def test_constant_membership_outputs_keep_the_actual_ordered_agent_layout() -> None:
    """Constant-output initialization cannot widen to excluded or replicated devices."""
    devices = jax.devices()
    operations = ProfiledSimulationOperations()
    for ordered in (
        (devices[3], devices[1], devices[2]),
        (devices[2], devices[3], devices[1]),
    ):
        mesh = jax.make_mesh(
            (3,), ("X",), (jax.sharding.AxisType.Auto,), devices=ordered
        )
        sharding = jax.NamedSharding(mesh, jax.P("X"))
        regimes = jax.device_put(np.arange(6, dtype=np.int32), sharding)
        roles = jax.device_put(np.arange(10, 16, dtype=np.int32), sharding)
        expected, _ = initialize_agent_membership(
            initial_regime_ids=regimes,
            initial_own_member=roles,
        )
        memory = SimulationMemory.open(
            budget_bytes=2**24,
            devices=tuple(devices),
            agent_devices=ordered,
            operations=operations,
            inputs=measure_buffer_footprint(tree=(regimes, roles, expected)),
        )
        actual, _ = initialize_agent_membership(
            initial_regime_ids=regimes,
            initial_own_member=roles,
            memory=memory,
        )
        for output, direct in zip(actual, expected, strict=True):
            assert isinstance(output.sharding, jax.NamedSharding)
            assert tuple(output.sharding.mesh.devices.flat) == ordered
            assert output.sharding.spec == jax.P("X")
            assert output.sharding.device_set == set(ordered)
            np.testing.assert_array_equal(output, direct)
        np.testing.assert_array_equal(actual[0], np.full(6, -(2**31), dtype=np.int32))
        np.testing.assert_array_equal(actual[1], np.full(6, -1, dtype=np.int32))
        np.testing.assert_array_equal(regimes, np.arange(6, dtype=np.int32))
        np.testing.assert_array_equal(roles, np.arange(10, 16, dtype=np.int32))
    assert len(operations.cache) == 2


# keyword-only-exempt: library-callback=functools.partialmethod
def _record_compiled_output[Result: PytreeValue](
    self: jax.stages.Compiled,
    *,
    original: Callable[..., Result],
    calls: list[tuple[jax.stages.Compiled, PytreeValue]],
    **kwargs: PytreeValue,
) -> Result:
    result = original(self, **kwargs)
    calls.append((self, result))
    return result


def test_agent_output_contract_selects_its_own_profile_and_executable(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Identical arguments keep distinct replicated and agent-output profiles."""
    all_devices = jax.devices()
    ordered = (all_devices[3], all_devices[1], all_devices[2])
    mesh = jax.make_mesh((3,), ("X",), (jax.sharding.AxisType.Auto,), devices=ordered)
    state = jax.device_put(
        np.arange(6, dtype=np.int32), jax.NamedSharding(mesh, jax.P("X"))
    )
    owner = _OwnedInputs(arrays=[state])
    operations = ProfiledSimulationOperations()
    calls: list[tuple[jax.stages.Compiled, PytreeValue]] = []
    monkeypatch.setattr(
        jax.stages.Compiled,
        "__call__",
        partialmethod(
            _record_compiled_output,
            original=jax.stages.Compiled.__call__,
            calls=calls,
        ),
    )
    profiles = []
    for agent_outputs in (False, True, False):
        result = operations.dispatch(
            function=_static_zero_sign,
            arguments=frozendict({"state": state}),
            static_arguments=frozendict({"selector": -0.0}),
            agent_arg_names=("state",),
            agent_outputs=agent_outputs,
            devices=ordered,
            live_footprint=owner,
            budget_devices=tuple(all_devices),
            budget_bytes=2**24,
        )
        assert len(calls) == len(profiles) + 1
        executable, dispatched = calls[-1]
        assert result is dispatched  # No placement after the profiled dispatch.
        profile = next(
            item for item in operations.cache.values() if item.executable is executable
        )
        profiles.append(profile)
        assert profile.peak_bytes == compiler_peak_bytes(
            compiled=executable, widths=frozendict({})
        )
        assert isinstance(result, jax.Array)
        assert isinstance(result.sharding, jax.NamedSharding)
        assert tuple(result.sharding.mesh.devices.flat) == ordered
        assert result.sharding.spec == (jax.P("X") if agent_outputs else jax.P())
        assert result.sharding.is_equivalent_to(executable.output_shardings, ndim=1)
        assert {shard.device for shard in result.addressable_shards} == set(ordered)
        assert all(
            shard.data.nbytes == (2 if agent_outputs else 6) * result.dtype.itemsize
            for shard in result.addressable_shards
        )
        np.testing.assert_array_equal(result, np.ones(6, dtype=np.bool_))
    assert len(operations.cache) == 2
    assert profiles[0] is profiles[2]
    assert profiles[0] is not profiles[1]
    np.testing.assert_array_equal(state, np.arange(6, dtype=np.int32))


def _difference(
    *, left: jax.Array, right: jax.Array, scale: int, offset: int
) -> jax.Array:
    return scale * (left - right) + offset


def test_preparation_reuses_frozen_argument_tables() -> None:
    """Hand the original immutable bindings to the builder and static adapter."""
    devices = (jax.devices()[0],)
    shape = jax.ShapeDtypeStruct(
        (2,), jnp.int32, sharding=agent_operand_sharding(devices=devices)
    )
    arguments = frozendict({"right": shape, "left": shape})
    static = frozendict({"scale": 3, "offset": 1})
    context = _build_context(arguments=arguments, period=0)
    _, _, validated, _ = _abstract_operation(
        function=_difference,
        arguments=arguments,
        static_arguments=static,
        agent_arg_names=("left", "right"),
        devices=devices,
        agent_outputs=False,
    )
    assert context.call_arguments is arguments
    assert validated is static


def test_dispatch_binds_reordered_operands_by_name() -> None:
    """An abstract profile survives independently reordered static and array inputs."""
    devices = (jax.devices()[0],)
    sharding = agent_operand_sharding(devices=devices)
    shape = jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sharding)
    operations = ProfiledSimulationOperations()
    profile = operations.prepare_abstract(
        function=_difference,
        arguments=frozendict({"right": shape, "left": shape}),
        static_arguments=frozendict({"scale": 3, "offset": 1}),
        agent_arg_names=("left", "right"),
        devices=devices,
    )
    left = jax.device_put(np.array([5, 9], dtype=np.int32), sharding)
    right = jax.device_put(np.array([3, 5], dtype=np.int32), sharding)
    arguments = frozendict({"left": left, "right": right})
    assert _operand_signature(arguments=arguments) == _operand_signature(
        arguments=frozendict({"right": right, "left": left})
    )
    actual = operations.dispatch(
        function=_difference,
        arguments=arguments,
        static_arguments=frozendict({"offset": 1, "scale": 3}),
        agent_arg_names=("left", "right"),
        devices=devices,
        live_footprint=_OwnedInputs(arrays=[left, right]),
        budget_devices=devices,
        budget_bytes=1_000_000,
    )
    np.testing.assert_array_equal(actual, [7, 13])
    assert len(operations.cache) == 1
    assert next(iter(operations.cache.values())) is profile


def _abstract_shift_operands() -> Mapping[ReferenceName, ShapeDtypePytree]:
    device = jax.devices()[0]
    state = jax.ShapeDtypeStruct(
        (4,), jnp.float32, sharding=agent_operand_sharding(devices=(device,))
    )
    _key, abstract, _static, _output_sharding = _abstract_operation(
        function=_shift,
        arguments=frozendict({"state": state}),
        agent_arg_names=("state",),
        devices=(device,),
        static_arguments=frozendict({}),
        agent_outputs=False,
    )
    return abstract


def test_abstract_operation_returns_read_only_operands() -> None:
    """The abstract operands an operation is keyed and lowered on are read-only."""
    assert type(_abstract_shift_operands()) is frozendict


def test_abstract_operands_round_trip_through_jax_tree_utilities() -> None:
    """Abstract operands flatten and rebuild as a read-only view of the same items."""
    abstract = _abstract_shift_operands()
    leaves, treedef = jax.tree_util.tree_flatten(abstract)

    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)

    assert (type(rebuilt), dict(rebuilt)) == (frozendict, dict(abstract))


@pytest.mark.parametrize("max_entries", [None, 2])
def test_store_entry_replaces_the_entry_under_its_key(max_entries: int | None) -> None:
    """A stored value replaces whatever another call stored under the key."""
    cache: SharedCache[str, jax.Array] = SharedCache(max_entries=max_entries)
    first, second = jnp.zeros(1), jnp.zeros(1)
    store_entry(cache=cache, key="key", value=first)
    store_entry(cache=cache, key="key", value=second)
    assert cache.get("key") is second
