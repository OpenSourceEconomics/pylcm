"""Solved values kept in pinned host memory, read back onto the device.

Under `ExecutionConfig.value_storage="host"` a solve keeps each period's values in
pinned host memory. Nothing outside the solve computes on those arrays: arithmetic
on a host-memory array runs as slow host compute and leaves its result in host
memory. Every reader instead receives a device copy, so results, reads and panels
are those of device storage.
"""

import operator
import weakref
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Annotated, Literal, cast

import jax
import numpy as np
from beartype.vale import Is

from _lcm.execution.footprint import per_device_footprint
from _lcm.typing import (
    ArtifactPayload,
    PeriodToRegimeToSimulationPolicy,
    PeriodToRegimeToVArr,
    SimulationPolicy,
)
from lcm._solver_api.entries import _LazyEntry
from lcm._solver_api.identity import LoadState
from lcm._solver_api.shared_cache import SharedCache
from lcm.exceptions import ExecutionPlanningError, ValueStorageError
from lcm.typing import FloatND, RegimeName

# The memory kind a stored value lives in.
HOST_MEMORY_KIND: Literal["pinned_host"] = "pinned_host"

# Periods whose device copies a read-through view keeps at once: a simulation
# step reads its own period, the one its agents land in and, replaying a
# same-period decision on the composition, the one after that; the next period's
# reads, copied early while this period runs, add one more. A simulation also drops
# the periods it has finished; the bound is for readers that do not.
_CACHED_PERIODS = 4

# What a read-through view reads from, hands out, and describes to planners: a
# value array or a simulation policy, kept in host memory or as a lazy entry.
type _Stored = jax.Array | SimulationPolicy | _LazyEntry
type _OnDevice = jax.Array | SimulationPolicy
type _StandIn = jax.ShapeDtypeStruct | SimulationPolicy


# Use the shared shallow checks. Sampling a lazy period can copy a value
# onto the device before the reader has requested it.
type StoredValues = PeriodToRegimeToVArr
type StoredPolicies = PeriodToRegimeToSimulationPolicy
# What `stored_form` returns: the stored policies, or a period table of lazy
# read-through regime maps.
type StoredPolicyForm = (
    StoredPolicies | frozendict[int, _LazyReadMapping[RegimeName, SimulationPolicy]]
)

if TYPE_CHECKING:
    type DeclaredValues = (
        StoredValues
        | frozendict[int, frozendict[RegimeName, jax.Array | jax.ShapeDtypeStruct]]
    )
    type _ViewPeriod[V: _OnDevice] = _DeviceReadPeriod[V]
else:
    type DeclaredValues = StoredValues
    # Reading a regime to check its type would copy its arrays to the device.
    type _ViewPeriod[V] = Annotated[
        object, Is[lambda view: isinstance(view, _DeviceReadPeriod)]
    ]


# Where a host copy goes, as a failed copy names it.
_HOST_DESTINATION = "pinned host memory"


def copy_values_to_host[T: jax.Array | SimulationPolicy](
    *, period: int, values: frozendict[RegimeName, T]
) -> frozendict[RegimeName, T]:
    """Start copying one period's arrays or policies to pinned host memory.

    Each array leaf keeps its sharding, so every device copies its own slice,
    and its copy runs while the device computes whatever is dispatched after it;
    a policy's structure and any non-array leaf are kept.

    Raises:
        ValueStorageError: A copy could not be started, naming its period and
            regime.

    """
    copies: dict[RegimeName, T] = {}
    for regime_name, value in values.items():
        try:
            copies[regime_name] = jax.tree.map(
                lambda leaf: (
                    _to_pinned_host(leaf) if isinstance(leaf, jax.Array) else leaf
                ),
                value,
            )
        except RuntimeError as error:
            raise value_storage_error(
                action="copy",
                period=period,
                regime=regime_name,
                destination=_HOST_DESTINATION,
            ) from error
    return frozendict(copies)


def _to_pinned_host(value: jax.Array) -> jax.Array:
    """Dispatch one array's copy to pinned host memory on its own sharding."""
    return jax.device_put(value, value.sharding.with_memory_kind(HOST_MEMORY_KIND))


def wait_for_host_copies(
    *, copies: tuple[tuple[int, RegimeName, jax.Array], ...]
) -> None:
    """Wait until every `(period, regime, copy)` has arrived in pinned host memory.

    Raises:
        ValueStorageError: A copy failed, naming its period and regime.

    """
    for period, regime_name, copy in copies:
        try:
            jax.block_until_ready(copy)
        except RuntimeError as error:
            raise value_storage_error(
                action="copy",
                period=period,
                regime=regime_name,
                destination=_HOST_DESTINATION,
            ) from error


def value_storage_error(
    *,
    action: Literal["copy", "write"],
    period: int,
    regime: RegimeName,
    destination: str,
    code: int | None = None,
) -> ValueStorageError:
    """Return the error for a value that did not reach its value storage."""
    of_code = "" if code is None else f"code {code} of "
    return ValueStorageError(
        f"Could not {action} {of_code}step {period}, regime {regime!r} to "
        f"{destination}."
    )


def is_host_value(value: jax.Array) -> bool:
    """Whether `value` is an array a solve stored in pinned host memory."""
    return value.sharding.memory_kind == HOST_MEMORY_KIND


def to_device(value: jax.Array) -> jax.Array:
    """Copy a stored array back to device memory on its own sharding."""
    return jax.device_put(value, value.sharding.with_memory_kind("device"))


@dataclass(frozen=True, kw_only=True, eq=False)
class HostValueEntry(_LazyEntry):
    """One stored value in pinned host memory, copied to the device when read."""

    value: FloatND
    """The stored value, in pinned host memory."""

    budget_bytes: int | None = None
    """Per-device budget of the solve that stored the value; `None` unbudgeted."""

    @property
    def load_state(self) -> LoadState:
        """Nothing of a host-stored value is on a device until it is read."""
        return LoadState.UNLOADED

    def materialize(self, *, template: ArtifactPayload | None = None) -> FloatND:
        """Copy the value onto its devices."""
        del template
        return to_device(self.value)

    def fresh_value(self) -> FloatND:
        """Copy the value into a device buffer owned by this reader alone."""
        return to_device(self.value)

    def host_value(self) -> np.ndarray:
        """Return the value as a host array without placing it on a device."""
        return np.asarray(self.value)

    def device_stand_in(self) -> jax.ShapeDtypeStruct:
        """Describe the value as the array a read places on its devices."""
        return cast("jax.ShapeDtypeStruct", _device_stand_in(stored=self.value))

    @classmethod
    def _admit_joint_materialization(cls, *, entries: tuple[_LazyEntry, ...]) -> None:
        """Refuse to place host-stored values on the devices together above budget."""
        admit_values_on_devices(
            layouts=tuple(
                (entry.value, entry.budget_bytes)
                for entry in entries
                if isinstance(entry, HostValueEntry)
            ),
            where="host-stored",
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class DerivedValueEntry(_LazyEntry):
    """A value computed from a stored one whenever it is read, one at a time."""

    source: _LazyEntry
    """The stored value; it stays where it is stored."""

    derive: Callable[..., FloatND]
    """Computes the value on the device from the source, passed as `value`."""

    layout: jax.ShapeDtypeStruct
    """Shape, dtype and placement of the computed value."""

    budget_bytes: int | None = None
    """Per-device budget of the solve that stored the source; `None` unbudgeted."""

    @property
    def load_state(self) -> LoadState:
        """Nothing of the computed value is kept by this entry."""
        return LoadState.UNLOADED

    def device_stand_in(self) -> jax.ShapeDtypeStruct:
        """Describe the value as the array a read places on its devices."""
        return self.layout

    def materialize(self, *, template: ArtifactPayload | None = None) -> FloatND:
        """Read the source onto its devices and compute the value there."""
        del template
        return self.derive(value=self.source.materialize())

    def fresh_value(self) -> FloatND:
        """Compute the value into a device buffer owned by this reader alone."""
        return self.materialize()

    @classmethod
    def _admit_joint_materialization(cls, *, entries: tuple[_LazyEntry, ...]) -> None:
        """Refuse to place computed values on the devices together above budget."""
        admit_values_on_devices(
            layouts=tuple(
                (entry.layout, entry.budget_bytes)
                for entry in entries
                if isinstance(entry, DerivedValueEntry)
            ),
            where="stored",
        )


def derived_read_view(
    *,
    view: StoredValues,
    derive: Callable[[tuple[int, RegimeName], _LazyEntry], _LazyEntry],
) -> StoredValues:
    """Return a read-through view whose values are computed from those of `view`."""
    copies = _copies_of(view)
    if copies is None:
        raise TypeError("Only a read-through view stores entries to derive from.")
    return device_read_view(
        values=frozendict(
            {
                period: frozendict(
                    {
                        regime: derive(
                            (period, regime),
                            stored
                            if isinstance(stored, _LazyEntry)
                            else HostValueEntry(value=cast("jax.Array", stored)),
                        )
                        for regime, stored in regimes.items()
                    }
                )
                for period, regimes in copies.stored.items()
            }
        )
    )


def admit_values_on_devices(
    *,
    layouts: tuple[tuple[jax.Array | jax.ShapeDtypeStruct, int | None], ...],
    where: str,
) -> None:
    """Refuse to place stored values on their devices at once above the budget.

    Each layout is a value's array or shape, on the sharding it is read onto,
    with the per-device budget of the solve that stored it.

    Raises:
        ExecutionPlanningError: Naming each device whose need exceeds the
            budget, with the remedies.

    """
    budgets = {budget for _, budget in layouts if budget is not None}
    if not budgets:
        return
    budget = min(budgets)
    need: dict[int, int] = {}
    for layout, _ in layouts:
        footprint = per_device_footprint(array=layout)
        for device in footprint.device_ids:
            need[device] = need.get(device, 0) + footprint.bytes_per_device
    over = {device: count for device, count in need.items() if count > budget}
    if not over:
        return
    msg = (
        f"Materializing {len(layouts)} {where} values at once needs "
        f"{dict(sorted(over.items()))!r} bytes on devices whose budget is "
        f"{budget} bytes. The solve kept them off the devices with "
        "ExecutionConfig.value_storage because they do not fit together. Read "
        "them one at a time with SolutionResult.value(step=..., regime=...), "
        "save the result with SolutionResult.save, or raise "
        "ExecutionConfig.device_memory_bytes."
    )
    raise ExecutionPlanningError(msg)


class _RecentDeviceCopies:
    """Device copies of the stored arrays of the most recently read periods.

    The copies of one period live in a cache of their own, and the caches of
    the `_CACHED_PERIODS` periods read most recently in a bounded one: opening
    a period beyond the bound drops the period read least recently, and with
    it the cache's hold on that period's copies. A copy is a pure function of its
    stored value and is made again when its period is read again, unless a reader
    still holds the earlier copy: then that array is handed out again, so a step
    that reads more periods than the cache keeps sees one array per value.
    """

    def __init__(
        self,
        *,
        stand_in: frozendict[int, frozendict[RegimeName, _StandIn]],
        stored: frozendict[int, frozendict[RegimeName, _Stored]],
    ) -> None:
        # A value read from disk early is a future until it is first read.
        self._periods: SharedCache[int, SharedCache[RegimeName, _OnDevice | Future]] = (
            SharedCache(max_entries=_CACHED_PERIODS)
        )
        # The array last handed out for each value, for as long as anyone holds it.
        self._handed_out: SharedCache[
            tuple[int, RegimeName], weakref.ref[jax.Array]
        ] = SharedCache()
        self.stand_in = stand_in
        """The view's values as shapes on their device placement, for planners."""
        self.stored = stored
        """What the view reads from: host-memory arrays or lazy entries."""

    def device_arrays(self) -> tuple[jax.Array, ...]:
        """Return every device array the kept copies hold."""
        return tuple(
            leaf
            for regime_to_copy in self.held()
            for copy in regime_to_copy.values()  # noqa: MOR002 - device copies for buffer accounting
            for leaf in jax.tree.leaves(copy)
            if isinstance(leaf, jax.Array)
        )

    def held(self) -> tuple[frozendict[RegimeName, _OnDevice], ...]:
        """Return the device copies kept, one mapping per cached period.

        A copy still being read from disk is not held yet and is left out.
        """
        return tuple(
            frozendict(
                {
                    regime: copy.result() if isinstance(copy, Future) else copy
                    for regime, copy in copies.entries.items()
                    if not isinstance(copy, Future)
                    or (copy.done() and copy.exception() is None)
                }
            )
            for copies in self._periods.entries.values()  # noqa: MOR002 - retained buffers are counted without positional reads
        )

    def read(self, *, period: int, regime: RegimeName, stored: _Stored) -> _OnDevice:
        """Return the device copy of one stored value, copying it on first read.

        The period read least recently is dropped first. A reader holds a value
        to the same object while its period is open, so a period still in use
        must outlive one that was merely copied earlier.
        """
        copies = self._open_period(period=period)
        address = (period, regime)
        copy = copies.get_or_build(
            key=regime,
            build=partial(self._held_or_copied, address=address, stored=stored),
        )
        if isinstance(copy, Future):
            # Waited for outside the period's lock; the copy replaces its future.
            copy = copies.get_or_build(
                key=regime,
                build=partial(_same, cast("_OnDevice", copy.result())),
                accept=_is_copied,
            )
        if isinstance(copy, jax.Array):
            self._handed_out.get_or_build(
                key=address,
                build=partial(weakref.ref, copy),
                accept=partial(_refers_to, copy),
            )
        return cast("_OnDevice", copy)

    def prefetch(self, *, period: int, regime: RegimeName, stored: _Stored) -> None:
        """Start copying one stored value onto the device, without waiting for it.

        A host-memory copy is dispatched as a read would; a lazy entry, such as a
        value on disk, is read by a background thread, so the caller goes on
        while the file is read. The next read of the value waits for it.
        """
        self._open_period(period=period).get_or_build(
            key=regime,
            build=partial(
                self._held_or_copied,
                address=(period, regime),
                stored=stored,
                early=True,
            ),
        )

    def drop_before(self, *, period: int) -> None:
        """Drop the copies of every period before `period`."""
        self._periods.discard(selected=partial(operator.gt, period))

    def _held_or_copied(
        self, *, address: tuple[int, RegimeName], stored: _Stored, early: bool = False
    ) -> _OnDevice | Future:
        """Return the array a reader still holds for the value, or a new copy."""
        reference = self._handed_out.get(address)
        held = None if reference is None else reference()
        if held is not None and not held.is_deleted():
            return held
        return _early_device_copy(stored) if early else _device_copy(stored)

    def _open_period(
        self, *, period: int
    ) -> SharedCache[RegimeName, _OnDevice | Future]:
        """Make one period the most recent, dropping the least recent period for it."""
        return self._periods.get_or_build(key=period, build=SharedCache)


def _device_copy(stored: _Stored) -> _OnDevice:
    """Copy one stored value onto its devices."""
    return (
        cast("_OnDevice", stored.materialize())
        if isinstance(stored, _LazyEntry)
        else _copy_to_device(stored)
    )


def _early_device_copy(stored: _Stored) -> _OnDevice | Future:
    """Start copying one stored value: a lazy entry on the reader thread."""
    return (
        _DISK_READER.submit(stored.materialize)
        if isinstance(stored, _LazyEntry)
        else _copy_to_device(stored)
    )


def _is_copied(copy: _OnDevice | Future) -> bool:
    """Tell a finished device copy from one still being read."""
    return not isinstance(copy, Future)


# keyword-only-exempt: library-callback=functools.partial
def _refers_to(copy: jax.Array, reference: weakref.ref[jax.Array]) -> bool:
    """Tell whether `reference` is one to `copy`."""
    return reference() is copy


def _same[T](value: T) -> T:
    """Return `value`; the builder of an entry that is already made."""
    return value


def _copy_to_device(stored: jax.Array | SimulationPolicy) -> _OnDevice:
    """Dispatch the copy of every host-memory leaf back onto its devices."""
    return jax.tree.map(
        lambda leaf: to_device(leaf) if isinstance(leaf, jax.Array) else leaf,
        stored,
    )


# Reads lazy entries a read-through view copies early; one at a time, in order.
_DISK_READER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lcm-value-read")


def prefetch_from_view(
    *, view: StoredValues | StoredPolicies, period: int, regime: RegimeName
) -> None:
    """Start copying one stored value or policy of a read-through view early.

    Anything that is not a view, or a pair it does not store, is left alone.
    """
    copies = _copies_of(view)
    if copies is None or regime not in copies.stored.get(period, {}):
        return
    copies.prefetch(period=period, regime=regime, stored=copies.stored[period][regime])


def drop_copies_before(*, view: StoredValues | StoredPolicies, period: int) -> None:
    """Drop the device copies a read-through view keeps of periods before `period`.

    A simulation never reads back in time, so once every chunk is past a period
    its copies serve nobody. Anything that is not a view is left alone.
    """
    copies = _copies_of(view)
    if copies is not None:
        copies.drop_before(period=period)


class _DeviceReadPeriod[V: _OnDevice](Mapping[RegimeName, V]):
    """One period's stored arrays or policies, each handed out as a device copy."""

    def __init__(
        self,
        *,
        period: int,
        stored: frozendict[RegimeName, _Stored],
        copies: _RecentDeviceCopies,
    ) -> None:
        self._period = period
        self._stored = stored
        self._copies = copies

    def __getitem__(self, regime: RegimeName) -> V:
        # The copy of a stored `V` is a `V`; the shared cache holds both kinds.
        return cast(
            "V",
            self._copies.read(
                period=self._period, regime=regime, stored=self._stored[regime]
            ),
        )

    def __contains__(self, regime: object) -> bool:
        # Asking whether a regime is stored reads nothing: the mixin's default
        # would look the value up, copying it onto the device.
        return regime in self._stored

    def __iter__(self) -> Iterator[RegimeName]:
        return iter(self._stored)

    def __len__(self) -> int:
        return len(self._stored)


def policy_read_view(
    *,
    policies: frozendict[int, frozendict[RegimeName, SimulationPolicy | _LazyEntry]],
) -> StoredPolicies:
    """Return stored simulation policies as a mapping that hands out device copies.

    It caches as `device_read_view` does, so the chunks of a period share one
    copy of each policy they read.
    """
    return cast("StoredPolicies", device_read_view(values=policies))


def stored_form(
    values: StoredPolicies,
) -> StoredPolicyForm:
    """Return a read-through view's stored contents for a host-side check.

    Host-memory arrays come as they are; a lazy entry is read onto the CPU device
    (`host_payload`) when it is looked up, so a check walking the periods holds
    one at a time. Anything that is not a view comes back as it is.
    """
    copies = _copies_of(values)
    if copies is None:
        return values
    return frozendict(
        {
            period: _LazyReadMapping[RegimeName, SimulationPolicy](
                # The view stores what it was built from, policies or lazy entries.
                entries=frozendict(
                    {
                        regime: _stored_policy(stored)
                        for regime, stored in regime_to_stored.items()
                    }
                ),
                read=lambda entry: cast("SimulationPolicy", _host_payload(entry)),
            )
            for period, regime_to_stored in copies.stored.items()
        }
    )


def _stored_policy(stored: _Stored) -> SimulationPolicy | _LazyEntry:
    """Return a policy view's stored entry, refusing a value array."""
    if isinstance(stored, jax.Array):
        raise TypeError("A policy read-through view stores no value arrays.")
    return stored


def _host_payload(entry: _LazyEntry) -> ArtifactPayload:
    """Read a lazy entry onto the CPU device, as a disk policy entry does."""
    return getattr(entry, "host_payload")()  # noqa: B009


def device_read_view(
    *, values: frozendict[int, frozendict[RegimeName, _Stored]]
) -> StoredValues:
    """Return host-stored arrays as a mapping that hands out device copies.

    A value is copied when it is first read and kept while its period is one of
    the four most recently read, so a reader that walks the periods in order holds
    at most four periods on the device and copies each period once per walk.
    """
    copies = _RecentDeviceCopies(
        stand_in=frozendict(
            {
                period: frozendict(
                    {
                        regime: _device_stand_in(stored=value)
                        for regime, value in stored.items()
                    }
                )
                for period, stored in values.items()
            }
        ),
        stored=values,
    )
    # A view of values hands out arrays; `policy_read_view` recasts its own.
    return _ViewPeriods[jax.Array](
        periods=frozendict(
            {
                period: _DeviceReadPeriod[jax.Array](
                    period=period, stored=stored, copies=copies
                )
                for period, stored in values.items()
            }
        ),
        copies=copies,
    )


class _LazyReadMapping[K, V](Mapping[K, V]):
    """A read-only mapping that reads each lazy entry when it is looked up.

    `read` reads an entry; `None` materializes it onto its devices.
    """

    def __init__(
        self,
        *,
        entries: frozendict[K, V | _LazyEntry],
        read: Callable[[_LazyEntry], V] | None = None,
    ) -> None:
        self.entries = entries
        self._read = read

    def __getitem__(self, key: K) -> V:
        entry = self.entries[key]
        if not isinstance(entry, _LazyEntry):
            return entry
        return (
            cast("V", entry.materialize()) if self._read is None else self._read(entry)
        )

    def __contains__(self, key: object) -> bool:
        # Membership reads nothing; the mixin's default would read the entry.
        return key in self.entries

    def __iter__(self) -> Iterator[K]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)


def lazy_read_view[K, V](
    *, entries: frozendict[K, V | _LazyEntry]
) -> _LazyReadMapping[K, V]:
    """Return a mapping that reads each lazy entry, such as a policy on disk, on lookup.

    Nothing read is kept: each lookup reads the entry again, so the view holds
    no device memory.
    """
    return _LazyReadMapping[K, V](entries=entries)


class _ViewPeriods[V: _OnDevice](Mapping[int, _DeviceReadPeriod[V]]):
    """A read-through view: its periods, each handing out device copies."""

    def __init__(
        self,
        *,
        # Unsubscripted: a runtime check of `_DeviceReadPeriod[V]` could read a
        # period's entry, copying it onto the device.
        periods: frozendict[int, _DeviceReadPeriod],
        copies: _RecentDeviceCopies,
    ) -> None:
        self._periods = periods
        self.copies = copies
        """The view's copy cache."""

    def __getitem__(self, period: int) -> _ViewPeriod[V]:
        return self._periods[period]

    def __iter__(self) -> Iterator[int]:
        return iter(self._periods)

    def __len__(self) -> int:
        return len(self._periods)


def _copies_of(
    values: StoredValues | StoredPolicies,
) -> _RecentDeviceCopies | None:
    """The copy cache of a read-through view, else `None`."""
    return values.copies if isinstance(values, _ViewPeriods) else None


def is_device_read_view(values: DeclaredValues | StoredPolicies | None) -> bool:
    """Whether `values`, or policies, are a view of arrays kept off the device."""
    return isinstance(values, _ViewPeriods)


def _device_stand_in(*, stored: _Stored) -> _StandIn:
    """Describe a stored value as what a read would place on the device."""
    if isinstance(stored, _LazyEntry):
        # A disk entry records the shapes, dtypes and shardings it was solved on.
        return cast("_StandIn", getattr(stored, "device_stand_in")())  # noqa: B009
    return jax.tree.map(
        lambda leaf: (
            jax.ShapeDtypeStruct(
                leaf.shape,
                leaf.dtype,
                sharding=leaf.sharding.with_memory_kind("device"),
                weak_type=leaf.weak_type,
            )
            if isinstance(leaf, jax.Array)
            else leaf
        ),
        stored,
    )


def planning_stand_in[T](values: T) -> T:
    """Return a read-through view as shapes, or any other values as they are.

    Planners need only the shape, dtype and placement of stored values or
    policies; reading a view for them would copy each onto the device. A stand-in
    keeps a policy's structure with a `jax.ShapeDtypeStruct` for each array.
    """
    if isinstance(values, _ViewPeriods):
        return cast("T", values.copies.stand_in)
    return values
