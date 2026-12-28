"""Known simulation payload bytes, deduplicated on each actual device.

Snapshots hold device descriptors and integer address intervals, never arrays. Their
caller owns the buffers and must discard a snapshot when those owners are released:
an allocator can reuse a departed owner's pointer for an unrelated allocation.

The concrete measurement uses JAX's low-level `unsafe_buffer_pointer` on individual
addressable shards and assumes the shard's logical payload occupies a contiguous
interval starting there. It measures known payload bytes, not allocator capacity,
padding, reserved memory, executable storage or another process's allocations. A
view can only establish the extent it exposes; retain the original's footprint too
when its larger allocation remains live. Required non-addressable shards are refused.

Compiler-retained executable arguments are subtracted only from these external
resident bytes, under the convention that compiler peaks already include their
payload. Eliminated arguments stay resident while their callers own them. The
compiler argument-byte convention must be verified for the execution backend.

A call-local `OwnerLedger` records each live binding once, at its placement, and
carries the merged union of its bindings as a value. It is metadata,
not an owner: the existing owner managers keep the arrays alive for their declared
lifetime, and no pointer survives the call that measured it.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import reduce
from operator import itemgetter
from typing import Self

import jax

from _lcm.execution.footprint import per_device_footprint
from _lcm.solution.host_values import _ViewPeriods
from _lcm.typing import FootprintTree, PytreeByPeriod
from _lcm.utils.containers import unique_in_order
from lcm.exceptions import ExecutionPlanningError

type _Spans = tuple[tuple[int, int], ...]

_START = itemgetter(0)
_STOP = itemgetter(1)

# Inserting a span moves the spans behind it, so adding many spans one by one is
# slower than sorting them all again. The two routes give the same spans.
_INSERTION_FACTOR = 16


class _MergedSpans(tuple[tuple[int, int], ...]):  # noqa: SLOT001 - a tuple subclass cannot declare a slot for its total
    """Ascending, disjoint, non-empty and non-adjacent intervals with their total.

    The type records that the intervals are merged, so nothing merges them again.
    """

    _total_bytes: int

    def __new__(cls, *, spans: _Spans, total_bytes: int) -> Self:
        """Wrap intervals the caller has merged and added up."""
        merged = super().__new__(cls, spans)
        merged._total_bytes = total_bytes
        return merged

    @property
    def total_bytes(self) -> int:
        """Sum of the interval lengths."""
        return self._total_bytes


@dataclass(frozen=True, kw_only=True)
class DeviceBufferFootprint:
    """A union of half-open payload address intervals on each actual device."""

    spans: frozendict[jax.Device, _Spans]
    """Merged address intervals; CPU0 and GPU0 remain different device keys."""

    @property
    def devices(self) -> tuple[jax.Device, ...]:
        """Name resident devices by backend, process and device ID."""
        return tuple(
            sorted(
                self.spans,  # noqa: MOR002 - the backend, process and device ID uniquely identify a device
                key=lambda item: (item.platform, item.process_index, item.id),
            )
        )

    def __post_init__(self) -> None:
        """Merge each device's caller intervals into normalized spans."""
        object.__setattr__(
            self,
            "spans",
            frozendict(
                {
                    device: _as_merged(spans=spans)
                    for device, spans in self.spans.items()
                }
            ),
        )


def measure_buffer_footprint(
    *, tree: FootprintTree, measured_ids: frozenset[int] = frozenset()
) -> DeviceBufferFootprint:
    """Measure every live addressable JAX payload in an explicitly supplied tree.

    Plain Python and NumPy leaves occupy no JAX device storage until placed. Opaque
    containers are not introspected: callers supply their actual array-bearing trees.
    A deleted or partly non-addressable array cannot establish a complete inventory.
    Arrays whose `id` is in `measured_ids` are left out: the caller holds them and
    adds the footprint it already has of them.
    """
    # The leaf test asks by class, without a typed parameter a runtime check would
    # sample, since sampling a view copies a value onto the device.
    nodes = jax.tree.leaves(tree, is_leaf=lambda node: isinstance(node, _ViewPeriods))
    # A read-through view of values kept off the device pins only the copies
    # it keeps; reading every entry would copy each value onto the device.
    leaves = tuple(
        leaf
        for node in nodes
        for leaf in (
            node.copies.device_arrays() if isinstance(node, _ViewPeriods) else (node,)
        )
    )
    spans_by_device: dict[jax.Device, list[tuple[int, int]]] = {}
    # An array that the tree holds several times is read once.
    for leaf in {id(leaf): leaf for leaf in leaves}.values():  # noqa: MOR002 - a union of footprints
        if id(leaf) in measured_ids or not isinstance(leaf, jax.Array):
            continue
        if leaf.is_deleted():
            raise ExecutionPlanningError(
                "A deleted array has no live payload footprint."
            )
        if not leaf.is_fully_addressable:
            raise ExecutionPlanningError(
                "Simulation residency requires every stored shard to be addressable."
            )
        for shard in leaf.addressable_shards:
            data = shard.data
            if size := int(data.nbytes):
                start = data.unsafe_buffer_pointer()
                spans_by_device.setdefault(shard.device, []).append(
                    (start, start + size)
                )
    return DeviceBufferFootprint(
        spans=frozendict(
            {device: tuple(spans) for device, spans in spans_by_device.items()}
        )
    )


def declared_bytes_by_device(
    *,
    arrays: tuple[jax.Array | jax.ShapeDtypeStruct, ...],
    devices: tuple[jax.Device, ...],
) -> frozendict[jax.Device, int]:
    """Sum the bytes `arrays` take on each of `devices` once they are placed.

    Reads each array's shape, dtype and sharding alone, so a description of an
    array nobody has allocated yet counts like the array.
    """
    needs = tuple(per_device_footprint(array=array) for array in arrays)
    return frozendict(
        {
            device: sum(
                need.bytes_per_device for need in needs if device.id in need.device_ids
            )
            for device in devices
        }
    )


def union_buffer_footprints(
    *,
    footprints: tuple[DeviceBufferFootprint, ...],
    devices: tuple[jax.Device, ...] | None = None,
) -> DeviceBufferFootprint:
    """Combine live metadata, optionally only on an explicit consumer device set.

    Projection precedes interval normalization: unrelated retained history costs
    only a device-key lookup. The original footprints remain complete for other
    consumers. Callers must select every device their admission check requires.
    """
    spans_by_device: dict[jax.Device, list[_Spans]] = {}
    for footprint in footprints:
        selected = footprint.spans if devices is None else devices
        for device in selected:
            spans = footprint.spans.get(device, ())
            spans_by_device.setdefault(device, []).append(spans)
    return DeviceBufferFootprint(
        spans=frozendict(
            {
                device: reduce(_add_spans, sorted(parts, key=len, reverse=True))
                for device, parts in spans_by_device.items()
            }
        )
    )


def resolve_budget_devices(
    *, execution_devices: tuple[jax.Device, ...], live: DeviceBufferFootprint
) -> tuple[jax.Device, ...]:
    """Include actual retained sources under the execution backend's device ceiling.

    Preserve execution order, then append same-backend sources by process and device ID.
    Host storage on another backend does not acquire an accelerator memory ceiling.
    This inventory changes neither execution placement nor any array's sharding.
    """
    platforms = {device.platform for device in execution_devices}
    return unique_in_order(
        (
            *execution_devices,
            *(
                device
                for device in live.devices
                if live.spans[device] and device.platform in platforms
            ),
        )
    )


def resident_bytes_by_device(
    *,
    live: DeviceBufferFootprint,
    arguments: DeviceBufferFootprint,
    devices: tuple[jax.Device, ...],
) -> frozendict[jax.Device, int]:
    """Count live bytes outside the actual arguments already in compiler peaks.

    Subtract only each argument's covered address range on the same actual device.
    A source array whose copied destination is an argument remains charged, and a
    larger source sharing a smaller argument's start retains its uncovered bytes.
    """
    return frozendict(
        {
            device: _uncovered_bytes(
                live=live.spans.get(device, ()),
                arguments=arguments.spans.get(device, ()),
            )
            for device in devices
        }
    )


def require_transfer_headroom(
    *,
    live: DeviceBufferFootprint,
    destination_bytes: frozendict[jax.Device, int],
    scratch_bytes: frozendict[jax.Device, int],
    budget_bytes: int,
    devices: tuple[jax.Device, ...],
    budget_note: str = "",
) -> None:
    """Refuse a fresh transfer before its source, destination and scratch can overlap.

    Callers project fresh destination payloads onto their required devices and include
    every still-pending temporary reservation in `scratch_bytes`. Live source and
    existing-copy storage is already in `live`; this stage excludes no arguments.
    Uncertain destination aliases may be conservatively projected as fresh storage.
    The callback authorizes no allocation beyond the explicitly supplied cost model.
    `budget_note` is appended to a refusal, so a caller whose budget was capped
    below the request can say so where the ceiling is named.
    """
    if type(budget_bytes) is not int or budget_bytes <= 0:
        raise ExecutionPlanningError("A transfer budget must be a positive integer.")
    if not devices or len(set(devices)) != len(devices):
        raise ExecutionPlanningError("A transfer budget needs distinct actual devices.")
    for costs in (destination_bytes, scratch_bytes):
        if any(type(value) is not int or value < 0 for value in costs.values()):
            raise ExecutionPlanningError(
                "Transfer destination and scratch bytes must be nonnegative integers."
            )
    resident = resident_bytes_by_device(
        live=live,
        arguments=DeviceBufferFootprint(spans=frozendict({})),
        devices=devices,
    )
    for device in devices:
        required = (
            resident[device]
            + destination_bytes.get(device, 0)
            + scratch_bytes.get(device, 0)
        )
        if required > budget_bytes:
            raise ExecutionPlanningError(
                f"Simulation transfer requires {required} bytes on {device!s} "
                f"against a {budget_bytes}-byte budget before allocation."
                f"{budget_note}"
            )


def _merge_spans(*, spans: _Spans) -> _MergedSpans:
    """Merge overlapping or adjacent half-open byte intervals."""
    merged: list[tuple[int, int]] = []
    for start, stop in sorted(spans):
        if type(start) is not int or type(stop) is not int or start < 0 or stop < start:
            raise ExecutionPlanningError(
                "Payload intervals require nonnegative integer bounds, "
                f"got {(start, stop)!r}."
            )
        if start == stop:
            continue
        if merged and start <= merged[-1][1]:
            previous_start, previous_stop = merged[-1]
            merged[-1] = (previous_start, max(previous_stop, stop))
        else:
            merged.append((start, stop))
    return _MergedSpans(
        spans=tuple(merged), total_bytes=sum(stop - start for start, stop in merged)
    )


def _as_merged(*, spans: _Spans) -> _MergedSpans:
    """Return merged intervals as they are and merge all others."""
    return spans if isinstance(spans, _MergedSpans) else _merge_spans(spans=spans)


# keyword-only-exempt: library-callback=functools.reduce
def _add_spans(base: _Spans, added: _Spans) -> _MergedSpans:
    """Return the union of two interval lists.

    Operands are mostly arrays whose owners are counted already, so the spans that
    `base` covers are dropped first. The others are inserted, if they are few.
    """
    base = _as_merged(spans=base)
    new = tuple(
        (start, stop)
        for start, stop in _as_merged(spans=added)
        if not (index := bisect_right(base, start, key=_START))
        or base[index - 1][1] < stop
    )
    if not new:
        return base
    if len(new) * _INSERTION_FACTOR > len(base):
        return _merge_spans(spans=(*base, *new))
    merged = list(base)
    total_bytes = base.total_bytes
    for start, stop in new:
        # The spans that overlap or touch the new one.
        first = bisect_left(merged, start, key=_STOP)
        last = bisect_right(merged, stop, lo=first, key=_START)
        touched = merged[first:last]
        joined = (
            min((start, *map(_START, touched))),
            max((stop, *map(_STOP, touched))),
        )
        merged[first:last] = [joined]
        total_bytes += joined[1] - joined[0]
        total_bytes -= sum(span[1] - span[0] for span in touched)
    return _MergedSpans(spans=tuple(merged), total_bytes=total_bytes)


def _uncovered_bytes(*, live: _Spans, arguments: _Spans) -> int:
    """Subtract argument intersections from the total of the live intervals."""
    live = _as_merged(spans=live)
    remaining = live.total_bytes
    for argument_start, argument_stop in arguments:
        index = bisect_right(live, argument_start, key=_STOP)
        while index < len(live) and live[index][0] < argument_stop:
            live_start, live_stop = live[index]
            remaining -= min(live_stop, argument_stop) - max(live_start, argument_start)
            index += 1
    return remaining


@dataclass(frozen=True, kw_only=True, eq=False)
class OwnerLedger:
    """Call-local metadata for owners measured once, at their binding.

    A ledger records the address spans of bindings an external owner manager keeps
    alive; it never retains an array and never outlives its call. It is a value:
    every bind, rebind and release returns the next ledger, carrying the merged
    union of each declared device projection, and advances `epoch`. A change that
    only adds address ranges is folded into the carried unions; a change that
    takes ranges away re-merges every binding, once per declared projection; a
    change that moves no range keeps the carried unions as they are.

    A stale binding can only over-charge: spans are unioned, so an address recycled
    by a live owner is counted once, which is that owner's own charge. Admission can
    therefore never become more permissive than a full re-measure would be.
    """

    epoch: int = 0
    """Advances with every change of ownership; identifies an unchanged union."""

    bindings: frozendict[str, DeviceBufferFootprint] = frozendict()
    """Measured spans per owner name, in binding order."""

    unions: frozendict[tuple[jax.Device, ...] | None, DeviceBufferFootprint] = (
        frozendict({None: DeviceBufferFootprint(spans=frozendict())})
    )
    """The merged union of every binding, one per declared device projection;
    `None` is the unprojected union."""

    @classmethod
    def open(
        cls, *, projections: tuple[tuple[jax.Device, ...] | None, ...] = (None,)
    ) -> OwnerLedger:
        """Start an empty ledger carrying the unions of exactly `projections`."""
        return cls(
            unions=frozendict(
                {
                    devices: union_buffer_footprints(footprints=(), devices=devices)
                    for devices in projections
                }
            )
        )

    def with_bound(
        self,
        *,
        owner: str,
        footprint: DeviceBufferFootprint,
        without_prefix: str | None = None,
    ) -> OwnerLedger:
        """Return the ledger recording already-measured spans for `owner`.

        `without_prefix` drops one owner family in the same change, so a unit's
        new roots and the release of its predecessor's temporaries are one merge.
        """
        kept = (
            self.bindings
            if without_prefix is None
            else frozendict(
                {
                    name: spans
                    for name, spans in self.bindings.items()
                    if not name.startswith(without_prefix)
                }
            )
        )
        return self._changed(bindings=kept | {owner: footprint}, added=footprint)

    def with_measured(
        self, *, owner: str, tree: PytreeByPeriod, without_prefix: str | None = None
    ) -> OwnerLedger:
        """Await and measure one owner tree exactly once, at its placement.

        The readiness barrier moves to the binding instead of repeating on every
        later snapshot. It is never removed and never deferred, so the completion
        boundary each admission check relied on is preserved.
        """
        jax.block_until_ready(tree)
        return self.with_bound(
            owner=owner,
            footprint=measure_buffer_footprint(tree=tree),
            without_prefix=without_prefix,
        )

    def without_prefix(self, *, prefix: str) -> OwnerLedger:
        """Return the ledger without one owner family, such as a unit's temporaries."""
        return self._changed(
            bindings=frozendict(
                {
                    name: spans
                    for name, spans in self.bindings.items()
                    if not name.startswith(prefix)
                }
            ),
            added=None,
        )

    def union(
        self, *, devices: tuple[jax.Device, ...] | None = None
    ) -> DeviceBufferFootprint:
        """Return the merged union of one device projection.

        A declared projection is the carried value. The unprojected union of a
        ledger that does not carry it is merged from the bindings on each
        request; any other undeclared projection is refused.
        """
        merged = self.unions.get(devices)
        if merged is not None:
            return merged
        if devices is None:
            return union_buffer_footprints(
                footprints=tuple(self.bindings.values())  # noqa: MOR002 - a union of footprints
            )
        msg = f"The owner ledger has no union for the projection {devices!r}."
        raise ExecutionPlanningError(msg)

    def _changed(
        self,
        *,
        bindings: frozendict[str, DeviceBufferFootprint],
        added: DeviceBufferFootprint | None,
    ) -> OwnerLedger:
        """Return the next ledger, merging no more than the change requires.

        A binding that held a span and is gone or replaced may have taken address
        ranges away, so every projection is re-merged from `bindings`. Otherwise
        the change only adds the spans of `added`: `union_buffer_footprints` is
        associative over address ranges and `_merge_spans` is idempotent, so
        folding them into a carried union is exactly the full re-merge. With no
        span added either, the carried unions already are the answer.
        """
        if any(
            _has_spans(footprint=previous) and bindings.get(name) is not previous
            for name, previous in self.bindings.items()
        ):
            unions = frozendict(
                {
                    devices: union_buffer_footprints(
                        footprints=tuple(bindings.values()),  # noqa: MOR002 - a union of footprints
                        devices=devices,
                    )
                    for devices in self.unions
                }
            )
        elif added is not None and _has_spans(footprint=added):
            unions = frozendict(
                {
                    devices: union_buffer_footprints(
                        footprints=(merged, added), devices=devices
                    )
                    for devices, merged in self.unions.items()
                }
            )
        else:
            unions = self.unions
        return OwnerLedger(epoch=self.epoch + 1, bindings=bindings, unions=unions)


def _has_spans(*, footprint: DeviceBufferFootprint) -> bool:
    """Tell whether a footprint covers any address on any device."""
    return any(footprint.spans.values())
