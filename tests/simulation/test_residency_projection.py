"""Projected residency preserves byte accounting without revisiting other devices."""

import dataclasses
from typing import cast
from unittest.mock import Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.simulation import residency
from _lcm.simulation.host_operations import ProfiledSimulationOperations
from _lcm.simulation.memory import SimulationMemory
from lcm.exceptions import ExecutionPlanningError


def _no_op() -> None:
    """Module-level pure callable accepted by the profiled operation boundary."""


def _device(*, platform: str, index: int) -> jax.Device:
    return cast(
        "jax.Device",
        Mock(spec=jax.Device, id=index, platform=platform, process_index=0),
    )


def _bytes(spans: tuple[tuple[int, int], ...]) -> set[int]:
    """Enumerate individual byte addresses, independently of interval algorithms."""
    return {address for start, stop in spans for address in range(start, stop)}


def _scope(
    *, devices: tuple[jax.Device, ...], inputs: residency.DeviceBufferFootprint
) -> SimulationMemory:
    return SimulationMemory.open(
        budget_bytes=1_000_000,
        devices=devices,
        agent_devices=devices[:1],
        operations=ProfiledSimulationOperations(),
        inputs=inputs,
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_projected_union_matches_independent_byte_oracle(seed: int) -> None:
    """Overlaps, repeated aliases and equal pointers on different devices stay exact."""
    rng = np.random.default_rng(seed)
    devices = (
        _device(platform="cpu", index=0),
        _device(platform="gpu", index=0),
        _device(platform="gpu", index=1),
    )
    sources = []
    for _ in range(3):
        spans = {}
        for device in devices:
            bounds = rng.integers(0, 64, size=(12, 2))
            spans[device] = tuple((int(min(a, b)), int(max(a, b))) for a, b in bounds)
        sources.append(spans)
    footprints = tuple(
        residency.DeviceBufferFootprint(spans=frozendict(s)) for s in sources
    )
    arguments = residency.DeviceBufferFootprint(
        spans=frozendict(dict.fromkeys(devices, ((10, 35), (30, 50))))
    )
    for selected in ((), devices[:1], devices[1:], devices):
        projected = residency.union_buffer_footprints(
            footprints=(*footprints, footprints[0]), devices=selected
        )
        got = residency.resident_bytes_by_device(
            live=projected, arguments=arguments, devices=selected
        )
        expected = {
            device: len(
                set().union(*(_bytes(s[device]) for s in sources)) - set(range(10, 50))
            )
            for device in selected
        }
        assert dict(got) == expected
        assert set(projected.spans) == set(selected)
    assert all(set(f.spans) == set(devices) for f in footprints)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_a_few_new_spans_join_a_long_history_exactly(seed: int) -> None:
    """New, repeated, bridging and touching spans each count every byte once."""
    rng = np.random.default_rng(seed)
    device = _device(platform="gpu", index=0)
    n_history = 1000
    history = tuple((10 * i, 10 * i + 6) for i in range(n_history))
    occupied = np.zeros(10 * n_history + 200, dtype=bool)
    for start, stop in history:
        occupied[start:stop] = True
    live = residency.DeviceBufferFootprint(spans=frozendict({device: history}))
    for _ in range(20):
        starts = rng.integers(0, 10 * n_history, size=4)
        lengths = rng.integers(0, 40, size=4)
        added = tuple(
            (int(start), int(start + length))
            for start, length in zip(starts, lengths, strict=True)
        )
        live = residency.union_buffer_footprints(
            footprints=(
                residency.DeviceBufferFootprint(spans=frozendict({device: added})),
                live,
            )
        )
        for start, stop in added:
            occupied[start:stop] = True
        arguments = np.zeros_like(occupied)
        arguments[added[0][0] : added[0][0] + 100] = True
        got = residency.resident_bytes_by_device(
            live=live,
            arguments=residency.DeviceBufferFootprint(
                spans=frozendict({device: ((added[0][0], added[0][0] + 100),)})
            ),
            devices=(device,),
        )
        assert got == {device: np.count_nonzero(occupied & ~arguments)}
    edges = np.flatnonzero(np.diff(occupied.astype(np.int8), prepend=0))
    assert live.spans[device] == tuple(
        (int(start), int(stop)) for start, stop in edges.reshape(-1, 2)
    )


def test_budget_projection_keeps_foreign_gpu_and_full_cpu_inventory() -> None:
    """The existing budget device set includes retained same-backend sources."""
    cpu = _device(platform="cpu", index=0)
    gpu = _device(platform="gpu", index=0)
    other_gpu = _device(platform="gpu", index=1)
    live = residency.DeviceBufferFootprint(
        spans=frozendict({cpu: ((0, 200),), gpu: ((0, 30),), other_gpu: ((0, 50),)})
    )
    budget_devices = residency.resolve_budget_devices(
        execution_devices=(gpu,), live=live
    )
    scope = _scope(devices=budget_devices, inputs=live)
    assert set(scope.budget_snapshot().spans) == {gpu, other_gpu}
    assert scope.snapshot().spans == live.spans
    cpu_scope = _scope(devices=(cpu,), inputs=live)
    cpu_live = cpu_scope.budget_snapshot()
    assert cpu_live.spans == {cpu: ((0, 200),)}
    assert cpu_scope.snapshot().spans == live.spans


@pytest.mark.parametrize("history", [0, 1000, 50000])
def test_budget_snapshot_interval_work_excludes_unselected_history(
    *, history: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Count normalized intervals instead of asserting noisy wall-clock speed."""
    cpu = _device(platform="cpu", index=0)
    gpu = _device(platform="gpu", index=0)
    live = residency.DeviceBufferFootprint(spans=frozendict({gpu: ((10, 20),)}))
    scope = _scope(devices=(gpu,), inputs=live)
    published = residency.DeviceBufferFootprint(
        spans=frozendict({cpu: tuple((i * 4, i * 4 + 2) for i in range(history))})
    )
    merge = Mock(wraps=residency._merge_spans)
    monkeypatch.setattr(residency, "_merge_spans", merge)
    # A published history measured elsewhere, bound as the outputs owner. The
    # ledger folds it into the budget projection once, at the binding.
    scope = dataclasses.replace(
        scope,
        outputs=published,
        ledger=scope.ledger.with_bound(owner="outputs", footprint=published),
    )
    for _ in range(3):
        assert scope.budget_snapshot().spans == live.spans
    merged = [len(call.kwargs["spans"]) for call in merge.call_args_list]
    # The memory carries the budget projection alone, and the history has no span
    # on the budget device. So neither its binding nor a later snapshot merges
    # anything, and the unselected CPU history is never read.
    assert sum(merged) == 0
    assert len(scope.outputs.spans[cpu]) == history


def test_budget_snapshot_rereads_live_roots_after_previous_snapshot() -> None:
    """A previous metadata query neither owns arrays nor caches later live roots."""
    device = jax.devices()[0]
    scope = _scope(
        devices=(device,),
        inputs=residency.DeviceBufferFootprint(spans=frozendict({})),
    )
    first = jnp.arange(2, dtype=jnp.int32)
    scope = scope.with_held(tree=first)
    previous = scope.budget_snapshot()
    scope = scope.with_unit_closed()
    second = jnp.arange(5, dtype=jnp.int32)
    scope = scope.with_held(tree=second)
    current = scope.budget_snapshot()
    empty = residency.DeviceBufferFootprint(spans=frozendict({}))
    assert dict(
        residency.resident_bytes_by_device(
            live=previous, arguments=empty, devices=(device,)
        )
    ) == {device: 8}
    assert dict(
        residency.resident_bytes_by_device(
            live=current, arguments=empty, devices=(device,)
        )
    ) == {device: 20}


def test_run_passes_projected_live_callback_to_host_operations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The profiled operation sees current budget metadata, not foreign history."""
    cpu = _device(platform="cpu", index=0)
    gpu = _device(platform="gpu", index=0)
    live = residency.DeviceBufferFootprint(
        spans=frozendict({cpu: ((0, 200),), gpu: ((0, 30),)})
    )
    scope = _scope(devices=(gpu,), inputs=live)
    dispatch = Mock(return_value=None)
    monkeypatch.setattr(ProfiledSimulationOperations, "dispatch", dispatch)
    scope.run(function=_no_op, arguments=frozendict({}))
    callback = dispatch.call_args.kwargs["live_footprint"]
    assert callback().spans == {gpu: ((0, 30),)}
    assert scope.snapshot().spans == live.spans


def test_host_operation_refuses_execution_outside_projection_budget() -> None:
    """A CPU consumer cannot lose its own bytes through a GPU-only projection."""
    cpu = _device(platform="cpu", index=0)
    gpu = _device(platform="gpu", index=0)
    live = Mock(side_effect=AssertionError("admission must refuse before querying"))
    with pytest.raises(ExecutionPlanningError, match="omits executing devices"):
        ProfiledSimulationOperations().dispatch(
            function=_no_op,
            arguments=frozendict({}),
            agent_arg_names=(),
            devices=(cpu,),
            live_footprint=live,
            budget_devices=(gpu,),
            budget_bytes=1000,
        )
    live.assert_not_called()
