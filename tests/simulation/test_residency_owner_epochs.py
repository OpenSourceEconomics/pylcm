"""A call-local owner ledger reuses spans only inside one unchanged ownership epoch.

Every case here uses real JAX buffers on real devices. The ledger is metadata only:
it records measured address spans, never an array, and it lives no longer than the
`SimulationMemory` that owns it. Admission is always recomputed from the latest
snapshot; no verdict is ever cached.
"""

import dataclasses
from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp
import pytest

from _lcm.engine import PeriodRegimeSimulationData
from _lcm.simulation import residency
from _lcm.simulation.host_operations import ProfiledSimulationOperations
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    OwnerLedger,
    measure_buffer_footprint,
)
from _lcm.simulation.value_reads import PeriodSimulationReads
from _lcm.typing import FootprintTree
from lcm.exceptions import ExecutionPlanningError

_UNION = residency.union_buffer_footprints


def _device() -> jax.Device:
    """Use the actual default device the test buffers are created on."""
    return jax.devices()[0]


def _scope(
    *,
    budget_bytes: int = 1_000_000_000,
    inputs: DeviceBufferFootprint | None = None,
) -> SimulationMemory:
    """Build one call-local budgeted accounting scope on the real default device."""
    device = _device()
    return SimulationMemory.open(
        budget_bytes=budget_bytes,
        devices=(device,),
        agent_devices=(device,),
        operations=ProfiledSimulationOperations(),
        inputs=DeviceBufferFootprint(spans=frozendict({}))
        if inputs is None
        else inputs,
    )


def _residency_epoch(*, memory: SimulationMemory) -> tuple[int, int | None]:
    """Identify the current ownership, including the period reads' generation."""
    return (
        memory.ledger.epoch,
        None if memory.reads is None else memory.reads.generation,
    )


def _resident(*, memory: SimulationMemory) -> int:
    """Charge the current snapshot on the scope's single budgeted device."""
    return residency.resident_bytes_by_device(
        live=memory.budget_snapshot(),
        arguments=DeviceBufferFootprint(spans=frozendict({})),
        devices=memory.devices,
    )[memory.devices[0]]


class _CountingMeasure:
    """Count full root walks without changing what a measurement returns."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, *, tree: FootprintTree) -> DeviceBufferFootprint:
        self.calls += 1
        return measure_buffer_footprint(tree=tree)


class _CountingUnion:
    """Count the ledger's own merges without changing what they return."""

    def __init__(self) -> None:
        self.footprints: list[int] = []

    @property
    def calls(self) -> int:
        return len(self.footprints)

    def __call__(
        self,
        *,
        footprints: tuple[DeviceBufferFootprint, ...],
        devices: tuple[jax.Device, ...] | None = None,
    ) -> DeviceBufferFootprint:
        self.footprints.append(len(footprints))
        return _UNION(footprints=footprints, devices=devices)


@pytest.fixture
def counted_measure(monkeypatch: pytest.MonkeyPatch) -> _CountingMeasure:
    """Replace the measurement used by every ledger-integrated owner."""
    spy = _CountingMeasure()
    monkeypatch.setattr(residency, "measure_buffer_footprint", spy)
    monkeypatch.setattr(
        "_lcm.simulation.memory.measure_buffer_footprint", spy, raising=True
    )
    return spy


# --------------------------------------------------------------------------- ledger


def _footprint(
    *, device: jax.Device, spans: tuple[tuple[int, int], ...]
) -> DeviceBufferFootprint:
    return DeviceBufferFootprint(spans=frozendict({device: spans}))


def test_ledger_reuses_one_union_while_its_epoch_is_unchanged() -> None:
    """Repeated snapshots in a stable epoch return the identical merged metadata."""
    device = _device()
    ledger = OwnerLedger.open().with_bound(
        owner="a", footprint=_footprint(device=device, spans=((0, 16),))
    )
    first = ledger.union()
    assert ledger.union() is first
    assert ledger.epoch == 1


def _bind_new(*, ledger: OwnerLedger, device: jax.Device) -> OwnerLedger:
    return ledger.with_bound(
        owner="b", footprint=_footprint(device=device, spans=((32, 48),))
    )


def _rebind(*, ledger: OwnerLedger, device: jax.Device) -> OwnerLedger:
    return ledger.with_bound(
        owner="a", footprint=_footprint(device=device, spans=((0, 8),))
    )


def _release(*, ledger: OwnerLedger, device: jax.Device) -> OwnerLedger:
    del device
    return ledger.without_prefix(prefix="a")


def _release_family(*, ledger: OwnerLedger, device: jax.Device) -> OwnerLedger:
    del device
    return ledger.without_prefix(prefix="a")


@pytest.mark.parametrize("change", [_bind_new, _rebind, _release, _release_family])
def test_every_ledger_change_advances_the_epoch_and_the_union(
    change: Callable[..., OwnerLedger],
) -> None:
    """Publication, replacement and release each return a new union."""
    device = _device()
    ledger = OwnerLedger.open().with_bound(
        owner="a", footprint=_footprint(device=device, spans=((0, 16),))
    )
    before = ledger.union()
    changed = change(ledger=ledger, device=device)
    assert changed.epoch > ledger.epoch
    assert changed.union() is not before
    assert ledger.union() is before


def test_ledger_projection_is_kept_per_declared_device_set() -> None:
    """A projected union and an unprojected union are separate stable answers."""
    device = _device()
    ledger = OwnerLedger.open(projections=(None, (device,))).with_bound(
        owner="a", footprint=_footprint(device=device, spans=((0, 16),))
    )
    projected = ledger.union(devices=(device,))
    assert ledger.union(devices=(device,)) is projected
    assert ledger.union() is not projected
    assert dict(projected.spans) == {device: ((0, 16),)}


def test_the_unprojected_union_is_merged_on_request_when_not_declared() -> None:
    """A ledger carrying only a device projection still answers the whole union."""
    device = _device()
    ledger = OwnerLedger.open(projections=((device,),)).with_bound(
        owner="a", footprint=_footprint(device=device, spans=((0, 16),))
    )
    assert dict(ledger.union().spans) == {device: ((0, 16),)}
    assert ledger.union(devices=(device,)) is ledger.union(devices=(device,))


def test_an_undeclared_device_projection_is_refused() -> None:
    """Only the unprojected union may be asked without declaring it."""
    ledger = OwnerLedger.open()
    with pytest.raises(ExecutionPlanningError, match="no union for the projection"):
        ledger.union(devices=(_device(),))


def _empty_over_empty(*, ledger: OwnerLedger, device: jax.Device) -> OwnerLedger:
    return ledger.with_bound(
        owner="empty", footprint=_footprint(device=device, spans=())
    )


def _empty_new(*, ledger: OwnerLedger, device: jax.Device) -> OwnerLedger:
    return ledger.with_bound(owner="b", footprint=_footprint(device=device, spans=()))


def _release_absent_family(*, ledger: OwnerLedger, device: jax.Device) -> OwnerLedger:
    del device
    return ledger.without_prefix(prefix="held:")


def _release_empty(*, ledger: OwnerLedger, device: jax.Device) -> OwnerLedger:
    del device
    return ledger.without_prefix(prefix="empty")


@pytest.mark.parametrize(
    "change", [_empty_over_empty, _empty_new, _release_absent_family, _release_empty]
)
def test_a_change_that_moves_no_span_merges_nothing(
    *, change: Callable[..., OwnerLedger], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The epoch advances, and the carried union is the same merged value."""
    device = _device()
    ledger = (
        OwnerLedger.open()
        .with_bound(owner="a", footprint=_footprint(device=device, spans=((0, 16),)))
        .with_bound(owner="empty", footprint=_footprint(device=device, spans=()))
    )
    before = ledger.union()
    unions = _CountingUnion()
    monkeypatch.setattr(residency, "union_buffer_footprints", unions)
    changed = change(ledger=ledger, device=device)
    assert changed.epoch == ledger.epoch + 1
    assert changed.union() is before
    assert unions.calls == 0


def test_filling_an_empty_owner_folds_it_into_the_carried_union(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replacing an owner that held no span reads no other owner's spans."""
    device = _device()
    ledger = (
        OwnerLedger.open()
        .with_bound(owner="a", footprint=_footprint(device=device, spans=((0, 16),)))
        .with_bound(owner="b", footprint=_footprint(device=device, spans=()))
        .with_bound(owner="c", footprint=_footprint(device=device, spans=((64, 80),)))
    )
    unions = _CountingUnion()
    monkeypatch.setattr(residency, "union_buffer_footprints", unions)
    changed = ledger.with_bound(
        owner="b", footprint=_footprint(device=device, spans=((32, 48),))
    )
    assert dict(changed.union().spans) == {device: ((0, 16), (32, 48), (64, 80))}
    assert unions.footprints == [2]


def test_new_unit_roots_merge_the_budget_projection_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dropping the held family and rebinding the roots is one re-merge, of one
    projection: the unprojected union is not carried by a memory."""
    memory = (
        _scope()
        .with_unit_inputs(tree=(jnp.arange(8, dtype=jnp.int32),))
        .with_held(tree=(jnp.arange(256, dtype=jnp.int32),))
    )
    unions = _CountingUnion()
    monkeypatch.setattr(residency, "union_buffer_footprints", unions)
    memory = memory.with_unit_inputs(tree=(jnp.arange(16, dtype=jnp.int32),))
    assert unions.calls == 1
    assert _resident(memory=memory) == 16 * 4


def test_ledger_never_retains_the_measured_arrays() -> None:
    """A measured binding keeps address metadata only, not the array owner."""
    array = jnp.arange(8, dtype=jnp.int32)
    ledger = OwnerLedger.open().with_measured(owner="held:0", tree=(array,))
    assert dict(ledger.union().spans)
    assert not any(
        isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(ledger.union())
    )


# ------------------------------------------------------------------ real buffers


def test_aliased_buffers_are_charged_once_across_separate_bindings() -> None:
    """Two bindings of the same physical payload occupy one span, not two."""
    array = jnp.arange(64, dtype=jnp.int32)
    memory = _scope().with_held(tree=(array,))
    once = _resident(memory=memory)
    memory = memory.with_held(tree=(frozendict({"alias": array}),))
    assert _resident(memory=memory) == once == int(array.nbytes)


def test_a_larger_owner_under_a_smaller_view_keeps_its_whole_extent() -> None:
    """A retained base allocation stays charged while only a view is published."""
    base = jnp.arange(256, dtype=jnp.int32)
    memory = _scope().with_held(tree=(base,)).with_published(tree=(base[:4],))
    assert _resident(memory=memory) >= int(base.nbytes)


def test_distinct_buffers_are_charged_separately() -> None:
    """Identical descriptors that do not alias occupy the sum of their payloads."""
    first = jnp.arange(64, dtype=jnp.int32)
    second = jnp.arange(64, dtype=jnp.int32) + 1
    memory = _scope().with_held(tree=(first,)).with_held(tree=(second,))
    assert _resident(memory=memory) == int(first.nbytes) + int(second.nbytes)


# ------------------------------------------------------------------ stable epoch


def test_a_stable_epoch_does_no_further_root_walk(
    counted_measure: _CountingMeasure,
) -> None:
    """Repeated admission checks on unchanged owners re-measure nothing."""
    memory = _scope().with_held(tree=(jnp.arange(64, dtype=jnp.int32),))
    baseline = counted_measure.calls
    for _ in range(5):
        memory.budget_snapshot()
    assert counted_measure.calls == baseline


def test_holding_more_owners_measures_only_the_new_tree(
    counted_measure: _CountingMeasure,
) -> None:
    """The accumulated unit roots are never re-walked when one owner is added."""
    memory = _scope()
    for index in range(4):
        memory = memory.with_held(tree=(jnp.arange(8, dtype=jnp.int32) + index,))
        memory.budget_snapshot()
    assert counted_measure.calls == 4


def test_supplied_additional_roots_are_always_measured_afresh(
    counted_measure: _CountingMeasure,
) -> None:
    """A caller's transient tree is never assumed to belong to the stable epoch."""
    memory = _scope().with_held(tree=(jnp.arange(8, dtype=jnp.int32),))
    baseline = counted_measure.calls
    transient = jnp.arange(8, dtype=jnp.int32) + 5
    memory.budget_snapshot(additional=(transient,))
    memory.budget_snapshot(additional=(transient,))
    assert counted_measure.calls == baseline + 2


# --------------------------------------------------------------- owner changes


def _empty_reads() -> PeriodSimulationReads:
    """Open a period's reads with no declared read."""
    return PeriodSimulationReads.open(
        period=0,
        devices=tuple(jax.devices()[:1]),
        reads_by_unit=frozendict(),
        release_enabled=False,
    )


def test_every_change_of_ownership_returns_a_memory_of_a_new_epoch() -> None:
    """Each change the ownership design names gives a new residency epoch."""
    memory = _scope()
    array = jnp.arange(16, dtype=jnp.int32)
    output = PeriodRegimeSimulationData(
        V_arr=jnp.ones((16, 1)),
        actions=frozendict(),
        states=frozendict({"age": array}),
        in_regime=array >= 0,
        own_member=array,
        nested_policy_fallback=array < 0,
    )
    reads = _empty_reads()
    changes: tuple[
        tuple[
            str,
            Mapping[str, FootprintTree | DeviceBufferFootprint | PeriodSimulationReads],
        ],
        ...,
    ] = (
        ("with_held", {"tree": (array,)}),
        ("with_derived", {"tree": (array,)}),
        ("with_chunk_inputs", {"tree": (array,)}),
        ("with_published", {"tree": (array,)}),
        (
            "with_outputs",
            {"tree": (frozendict({"alive": frozendict({0: output})}),)},
        ),
        ("with_unit_inputs", {"tree": (array,)}),
        ("with_inputs", {"footprint": measure_buffer_footprint(tree=(array,))}),
        ("with_parked", {"tree": (array,)}),
        ("with_reads", {"reads": reads}),
        ("with_unit_closed", {}),
    )
    for name, arguments in changes:
        before = _residency_epoch(memory=memory)
        memory = getattr(memory, name)(**arguments)
        assert _residency_epoch(memory=memory) != before, name


def test_rebinding_unit_roots_releases_the_previous_unit_temporaries() -> None:
    """New unit roots discard earlier held temporaries, as before."""
    memory = _scope().with_held(tree=(jnp.arange(256, dtype=jnp.int32),))
    charged = _resident(memory=memory)
    memory = memory.with_unit_inputs(tree=(jnp.arange(8, dtype=jnp.int32),))
    assert _resident(memory=memory) < charged
    assert memory.held == ()


def test_closing_a_unit_releases_only_call_local_temporaries() -> None:
    """Published outputs and entry inputs survive a unit's temporaries."""
    entry = jnp.arange(128, dtype=jnp.int32)
    published = jnp.arange(64, dtype=jnp.int32)
    memory = (
        _scope(inputs=measure_buffer_footprint(tree=(entry,)))
        .with_published(tree=(published,))
        .with_held(tree=(jnp.arange(512, dtype=jnp.int32),))
        .with_unit_closed()
    )
    assert _resident(memory=memory) == int(entry.nbytes) + int(published.nbytes)


def test_an_exception_inside_a_unit_preserves_the_caller_owners() -> None:
    """A failed unit's holds go with it; the caller's memory keeps its owners.

    The memory a failed call made is never returned, so what it held is
    released with the exception rather than when the caller closes its unit.
    """
    entry = jnp.arange(128, dtype=jnp.int32)
    memory = _scope(inputs=measure_buffer_footprint(tree=(entry,))).with_published(
        tree=(jnp.arange(64, dtype=jnp.int32),)
    )
    before = _resident(memory=memory)

    def failing_unit(memory: SimulationMemory) -> SimulationMemory:
        memory = memory.with_held(tree=(jnp.arange(4096, dtype=jnp.int32),))
        assert _resident(memory=memory) > before
        raise ExecutionPlanningError("unit failed")

    with pytest.raises(ExecutionPlanningError):
        memory = failing_unit(memory)
    assert _resident(memory=memory) == before


def test_the_memory_charges_the_reads_it_is_given() -> None:
    """Reads holding a materialized copy are charged by the memory given them."""
    memory = _scope()
    empty = _empty_reads()
    memory = memory.with_reads(reads=empty)
    before = _resident(memory=memory)
    materialized = jnp.arange(256, dtype=jnp.int32)
    holding = dataclasses.replace(empty, pending_outputs=(materialized,), generation=1)
    assert _resident(memory=memory.with_reads(reads=holding)) == before + int(
        materialized.nbytes
    )
    assert _resident(memory=memory.with_reads(reads=None)) == before


# ------------------------------------------------------------------- admission


@pytest.mark.parametrize("slack", [-1, 0, 1])
def test_budgets_below_at_and_above_the_requirement(slack: int) -> None:
    """Admission refuses only strictly above the budget, at the exact boundary."""
    array = jnp.arange(64, dtype=jnp.int32)
    required = int(array.nbytes)
    memory = _scope(budget_bytes=required + slack).with_held(tree=(array,))
    if slack < 0:
        with pytest.raises(ExecutionPlanningError):
            memory.check_resident()
    else:
        memory.check_resident()


def test_admission_always_reads_the_latest_snapshot() -> None:
    """A previous acceptance is never reusable once an owner is published."""
    array = jnp.arange(64, dtype=jnp.int32)
    memory = _scope(budget_bytes=int(array.nbytes)).with_held(tree=(array,))
    memory.check_resident()
    memory = memory.with_published(tree=(jnp.arange(64, dtype=jnp.int32) + 1,))
    with pytest.raises(ExecutionPlanningError):
        memory.check_resident()


def test_refusal_precedes_any_allocation() -> None:
    """A transfer that cannot fit is refused before its destination is created."""
    array = jnp.arange(64, dtype=jnp.int32)
    memory = _scope(budget_bytes=int(array.nbytes) + 8).with_held(tree=(array,))
    device = memory.devices[0]
    with pytest.raises(ExecutionPlanningError, match="before allocation"):
        residency.require_transfer_headroom(
            live=memory.budget_snapshot(),
            destination_bytes=frozendict({device: 64}),
            scratch_bytes=frozendict({}),
            budget_bytes=memory.budget_bytes,
            devices=memory.devices,
        )


def test_retained_same_backend_devices_stay_in_the_budget_projection() -> None:
    """A non-selected same-backend source device keeps its own ceiling."""
    device = _device()
    live = DeviceBufferFootprint(spans=frozendict({device: ((0, 16),)}))
    assert residency.resolve_budget_devices(execution_devices=(device,), live=live) == (
        device,
    )


def test_compiler_kept_inputs_are_subtracted_only_on_actual_intersections() -> None:
    """A distinct buffer of the same size never cancels a compiler argument."""
    live_only = jnp.arange(64, dtype=jnp.int32)
    memory = _scope().with_held(tree=(live_only,))
    unrelated = jnp.arange(64, dtype=jnp.int32) + 7
    charged: Mapping[jax.Device, int] = residency.resident_bytes_by_device(
        live=memory.budget_snapshot(),
        arguments=measure_buffer_footprint(tree=(unrelated,)),
        devices=memory.devices,
    )
    assert charged[memory.devices[0]] == int(live_only.nbytes)


def test_ledger_bindings_are_not_shared_between_two_scopes() -> None:
    """Two call-local scopes never observe each other's owners."""
    first = _scope()
    second = _scope()
    first = first.with_held(tree=(jnp.arange(64, dtype=jnp.int32),))
    assert _resident(memory=first) > 0
    assert _resident(memory=second) == 0
    assert dict(second.budget_snapshot().spans) in ({}, {second.devices[0]: ()})


def test_memory_is_a_value_and_every_change_returns_the_next() -> None:
    """No change of ownership touches an earlier memory value."""
    device = _device()
    memory = SimulationMemory.open(
        budget_bytes=1_000_000_000,
        devices=(device,),
        agent_devices=(device,),
        operations=ProfiledSimulationOperations(),
        inputs=DeviceBufferFootprint(spans=frozendict({})),
    )
    held = jnp.arange(256, dtype=jnp.int32)
    after = memory.with_held(tree=(held,))
    assert _resident(memory=memory) == 0
    assert _resident(memory=after) >= held.nbytes
    assert _resident(memory=after.with_unit_closed()) == 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        memory.outputs = measure_buffer_footprint(tree=(held,))  # ty: ignore[invalid-assignment]
