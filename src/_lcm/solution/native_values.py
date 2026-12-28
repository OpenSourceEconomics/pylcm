"""The values of a loaded solution archive, read by a simulation off the device.

Public store code receives only lazy entries. This engine boundary recognizes the
exact built-in archive handle and never dispatches an arbitrary lazy decoder.
"""

import dataclasses
from functools import partial
from typing import cast

import jax

from _lcm.solution.host_values import (
    HOST_MEMORY_KIND,
    DerivedValueEntry,
    HostValueEntry,
    StoredValues,
    copy_values_to_host,
    device_read_view,
)
from lcm._solver_api.entries import _CanonicalValueEntry, _LazyEntry
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import RegimeName
lazy from _lcm.persistence.solution import LoadedValueEntry, _LazyHdf5Entry


def is_native_value_entry(*, entry: _LazyEntry) -> bool:
    """Whether `entry` is an exact built-in single-array archive handle.

    A value the engine computes from such a handle on every read counts as well.
    """
    if type(entry) is DerivedValueEntry:
        entry = entry.source
    return (
        type(entry) is _LazyHdf5Entry
        and entry.payload_kind == "array"
        and len(entry.leaves) == 1
        and entry.standard_template_snapshot is None
    )


def require_native_value_entry(*, entry: _LazyEntry) -> None:
    """Reject unsupported decoders before any archive leaf is read."""
    if not is_native_value_entry(entry=entry):
        raise ExecutionPlanningError(
            "Budgeted native materialization requires an exact built-in "
            "single-array value entry; arbitrary decoders and artifacts "
            "are not profiled."
        )


def native_read_view(
    *,
    # The store's entries, not the store: a runtime check of a store samples a
    # value, which would load it onto the device.
    entries: frozendict[tuple[int, RegimeName], _LazyEntry],
    device: jax.Device,
    read_from_archive: bool,
) -> StoredValues | None:
    """Return a loaded archive's values as a view that hands out device copies.

    With `read_from_archive` every read goes to the archive file; otherwise each
    value is read into pinned host memory, once for every model that simulates the
    loaded solution. Either way a value's checksum
    is verified whenever it is read from the file, and the device holds only the
    periods the view keeps. An eager value stored beside archive values goes to
    pinned host memory.

    `None` without archive values, or with a lazy entry of another kind.
    """
    native = {
        coordinate
        for coordinate, entry in entries.items()
        if is_native_value_entry(entry=entry)
    }
    if not native or any(
        type(entry) is not _CanonicalValueEntry
        for coordinate, entry in entries.items()
        if coordinate not in native
    ):
        return None
    on_device = jax.sharding.make_single_device_sharding(device, memory_kind="device")
    pinned = on_device.with_memory_kind(HOST_MEMORY_KIND)

    def stored(
        *, step: int, regime: RegimeName
    ) -> jax.Array | LoadedValueEntry | DerivedValueEntry:
        entry = entries[step, regime]
        if (step, regime) not in native:
            value = cast("jax.Array", cast("_CanonicalValueEntry", entry).value)
            return copy_values_to_host(period=step, values=frozendict({regime: value}))[
                regime
            ]
        source = entry.source if type(entry) is DerivedValueEntry else entry
        loaded = LoadedValueEntry(
            source=cast("_LazyHdf5Entry", source), sharding=on_device
        )
        kept = (
            loaded
            if read_from_archive
            else loaded.source.host_copies.get_or_build(
                key=pinned, build=partial(loaded.placed, sharding=pinned)
            )
        )
        if type(entry) is not DerivedValueEntry:
            return kept
        return dataclasses.replace(
            entry,
            source=HostValueEntry(value=kept) if isinstance(kept, jax.Array) else kept,
            layout=jax.ShapeDtypeStruct(
                entry.layout.shape, entry.layout.dtype, sharding=on_device
            ),
        )

    return device_read_view(
        values=frozendict(
            {
                step: frozendict(
                    {
                        regime: stored(step=step, regime=regime)
                        for period, regime in entries
                        if period == step
                    }
                )
                for step in sorted({step for step, _ in entries})
            }
        )
    )
