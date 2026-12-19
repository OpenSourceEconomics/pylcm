"""Addressed taste keys use admitted profiles without retaining call owners."""

import dataclasses
import gc
import weakref
from collections.abc import Callable
from functools import partialmethod

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.execution.workspace_planning import compiler_peak_bytes
from _lcm.simulation.host_operations import ProfiledSimulationOperations
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.residency import measure_buffer_footprint
from _lcm.simulation.taste_stream import (
    create_taste_shock_key,
    generate_taste_shock_keys,
)
from _lcm.typing import FootprintTree, PytreeValue
from lcm.exceptions import ExecutionPlanningError


def _memory(
    *,
    roots: FootprintTree = (),
    operations: ProfiledSimulationOperations | None = None,
) -> SimulationMemory:
    devices = (jax.devices()[0],)
    return SimulationMemory.open(
        budget_bytes=2**24,
        devices=devices,
        agent_devices=devices,
        operations=ProfiledSimulationOperations() if operations is None else operations,
        inputs=measure_buffer_footprint(tree=roots),
    )


def _invoke(
    *, operation: str, key: jax.Array, memory: SimulationMemory | None
) -> jax.Array:
    if operation == "root":
        created, _ = create_taste_shock_key(seed=2**40 + 17, memory=memory)
        assert isinstance(created, jax.Array)
        return created
    keys, _ = generate_taste_shock_keys(
        key=key,
        address_words=tuple(range(8)),
        agent_slice=slice(4, 10),
        original_n_agents=8,
        memory=memory,
    )
    return keys


# keyword-only-exempt: library-callback=functools.partialmethod
def _record_dispatch[Result](
    self: jax.stages.Compiled,
    *,
    original: Callable[..., Result],
    calls: list[jax.stages.Compiled],
    **arguments: PytreeValue,
) -> Result:
    calls.append(self)
    return original(self, **arguments)


@pytest.mark.parametrize("operation", ["root", "keys"])
def test_taste_allocations_use_the_profile_and_refuse_tiny_budgets_before_dispatch(
    *, operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real reported peaks admit exact outputs, then prevent an impossible dispatch."""
    key = jax.random.key(31, impl="threefry2x32")
    expected = np.asarray(
        jax.random.key_data(_invoke(operation=operation, key=key, memory=None))
    )
    memory = _memory(roots=key)
    calls: list[jax.stages.Compiled] = []
    monkeypatch.setattr(
        jax.stages.Compiled,
        "__call__",
        partialmethod(
            _record_dispatch, original=jax.stages.Compiled.__call__, calls=calls
        ),
    )

    actual = _invoke(operation=operation, key=key, memory=memory)
    np.testing.assert_array_equal(jax.random.key_data(actual), expected)
    assert len(calls) == 1
    profile = next(iter(memory.operations.cache.values()))
    assert profile.executable is calls[0]
    assert profile.peak_bytes == compiler_peak_bytes(
        compiled=calls[0], widths=frozendict({})
    )
    assert profile.peak_bytes > 0
    del actual
    memory = dataclasses.replace(memory, budget_bytes=1)
    with pytest.raises(ExecutionPlanningError, match="budget"):
        _invoke(operation=operation, key=key, memory=memory)
    assert len(calls) == 1
    assert next(iter(memory.operations.cache.values())) is profile
    np.testing.assert_array_equal(
        jax.random.key_data(key),
        jax.random.key_data(jax.random.key(31, impl="threefry2x32")),
    )


def test_growing_residency_rechecks_the_cached_taste_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid cached executable cannot authorize newly retained output payloads."""
    key = jax.random.key(11, impl="threefry2x32")
    memory = _memory(roots=key)
    result = _invoke(operation="keys", key=key, memory=memory)
    profile = next(iter(memory.operations.cache.values()))
    del result
    memory = dataclasses.replace(memory, budget_bytes=profile.reservation_bytes + 16)
    calls: list[jax.stages.Compiled] = []
    monkeypatch.setattr(
        jax.stages.Compiled,
        "__call__",
        partialmethod(
            _record_dispatch, original=jax.stages.Compiled.__call__, calls=calls
        ),
    )
    accepted = _invoke(operation="keys", key=key, memory=memory)
    assert calls == [profile.executable]
    del accepted
    retained = jnp.ones(32, dtype=jnp.uint8)
    memory = memory.with_held(tree=retained)
    with pytest.raises(ExecutionPlanningError, match="No workspace-width candidate"):
        _invoke(operation="keys", key=key, memory=memory)
    assert calls == [profile.executable]
    assert next(iter(memory.operations.cache.values())) is profile


def test_dynamic_age_and_global_row_words_reuse_one_taste_executable() -> None:
    """Only chunk shape specializes the profile; age, population and row words vary."""
    key = jax.random.key(47, impl="threefry2x32")
    memory = _memory(roots=key)
    compiled = []
    host_results = []
    for address, start, population in (
        (tuple(range(8)), 0, 9),
        (tuple(range(10, 18)), 2**32 - 1, 2**32 + 3),
        (tuple(range(8)), 0, 9),
    ):
        result, _ = generate_taste_shock_keys(
            key=key,
            address_words=address,
            agent_slice=slice(start, start + 6),
            original_n_agents=population,
            memory=memory,
        )
        assert len(memory.operations.cache) == 1
        compiled.append(next(iter(memory.operations.cache.values())))
        host_results.append(np.array(jax.random.key_data(result), copy=True))
    assert compiled[0] is compiled[1] is compiled[2]
    np.testing.assert_array_equal(host_results[0], host_results[2])
    assert np.any(host_results[0] != host_results[1])
    np.testing.assert_array_equal(host_results[1][-1], host_results[1][-2])


def test_taste_profile_cache_retains_no_root_output_or_memory_owner() -> None:
    """Closing the call releases arrays while the reusable compiler cache survives."""
    operations = ProfiledSimulationOperations()
    key, memory = create_taste_shock_key(seed=71, memory=_memory(operations=operations))
    assert isinstance(key, jax.Array)
    assert memory is not None
    result = _invoke(operation="keys", key=key, memory=memory)
    references = (weakref.ref(key), weakref.ref(result), weakref.ref(memory))
    del key, result, memory
    gc.collect()
    assert len(operations.cache) == 2
    assert all(reference() is None for reference in references)
