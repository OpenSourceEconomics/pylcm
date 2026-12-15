"""Runtime-owned bounded cache of abstract multi-stage chunk profiles.

A cache entry holds only the immutable `SimulationChunkProfile` returned by
`profile_simulation_chunk` (compiled executables, compiler reports, and byte
counts) never caller arrays, results, masks, probabilities, grids, or
closures over one call's arguments. A hit never skips admission: the caller
still runs the unchanged `_required_bytes` formula against the returned
profile and the call-local resident-bytes ledger.

The cache is bounded in aggregate across every `SimulationRuntime` a model
builds for its distinct `_simulate_runtime_regimes` shapes, not merely within
one runtime: entries carry each runtime's private `ProfileCacheToken`, and
eviction (LRU by entry count, then by an aggregate metadata-byte budget)
operates over one process-wide table.

Entries do not outlive the runtime that produced them. A cached profile holds
compiled executables, so the registry watches each token with a weak
reference and releases that token's entries as soon as the owning runtime
becomes unreachable, instead of holding executables until LRU eviction. The
release is deferred rather than performed inside the weak-reference callback,
which can run at an arbitrary point during garbage collection and must
therefore not take this registry's lock; every entry point drains the pending
releases first, so a dropped runtime's entries are gone before any lookup can
observe them.
"""

import queue
import threading
import weakref
from collections.abc import Callable, Hashable
from dataclasses import dataclass

from _lcm.simulation.chunk_planning import SimulationChunkProfile
from _lcm.utils.containers import without_key

# Capacity policy: documented, fixed bounds shared by every model runtime in
# this process. Both bounds are enforced together; either one being exceeded
# evicts the least-recently-used entry first.
PROFILE_CACHE_MAX_ENTRIES = 64
PROFILE_CACHE_MAX_METADATA_BYTES = 33_554_432  # 32 MiB of abstract metadata


class ProfileCacheToken:
    """Weak-referenceable identity of one `SimulationRuntime`'s cached profiles.

    A bare marker carrying no state: never a caller array, a compiled
    executable, or a closure. It exists as its own class rather than a plain
    `object()` because the registry takes a weak reference to it, so that the
    runtime's profiles are released when the runtime itself is dropped.
    """

    __slots__ = ("__weakref__",)


def _estimate_metadata_bytes[ProfileT](*, profile: ProfileT) -> int:
    """Approximate this profile's own bookkeeping footprint, not device bytes.

    This sizes the cached Python/metadata object graph (stage count, device
    tuples, mapping entries) so the aggregate cache is bounded even when a
    heterogeneous population of runtimes each contributes many stages. It is
    deliberately not the device-resident byte totals the profile reserves;
    those remain part of the unchanged admission formula, not cache policy.
    Non-`SimulationChunkProfile` values (only ever exercised by this module's
    own unit tests, never by production dispatch) get a fixed minimal size.
    """
    if not isinstance(profile, SimulationChunkProfile):
        return 128
    per_stage = 256
    per_mapping_entry = 64
    return (
        128
        + per_stage * len(profile.stages)
        + per_mapping_entry
        * (len(profile.fixed_reservation) + len(profile.output_reservation))
    )


@dataclass(frozen=True, kw_only=True)
class _ProfileCacheEntry[ProfileT]:
    profile: ProfileT
    metadata_bytes: int


class ChunkProfileCacheRegistry[ProfileT]:
    """Process-wide, aggregate-bounded LRU shared by every `SimulationRuntime`.

    Keys are `(token_id, canonical_key)` pairs, where `token_id` is the
    identity of the owning runtime's `ProfileCacheToken` (never a caller
    array), so profiles built under different runtimes (different execution
    configs, devices, or JIT dispositions) never collide even if their
    canonical keys happen to coincide.

    Reusing a token's identity is safe because a dead token's entries are
    always released before the next lookup runs: the identity of a live token
    cannot equal that of a token which died before the live one was built.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # Writers replace these snapshots under `_lock`; recency is the explicit
        # `_order`, least recently used first, never the mapping's own order.
        self._entries: frozendict[
            tuple[int, Hashable], _ProfileCacheEntry[ProfileT]
        ] = frozendict()
        self._order: tuple[tuple[int, Hashable], ...] = ()
        self._metadata_bytes = 0
        self._in_flight: frozendict[tuple[int, Hashable], threading.Event] = (
            frozendict()
        )
        self._watched_token_ids: frozenset[int] = frozenset()
        # A weak-reference callback may run while `_lock` is held, so released
        # ids travel through a reentrant queue it can put to without the lock.
        self._released_token_ids: queue.SimpleQueue[int] = queue.SimpleQueue()

    def clear(self) -> None:
        """Drop every cached profile; used only by tests and explicit resets."""
        with self._lock:
            self._entries = frozendict()
            self._order = ()
            self._metadata_bytes = 0
            self._watched_token_ids = frozenset()
            self._released_token_ids = queue.SimpleQueue()

    def __len__(self) -> int:
        self._release_dropped_runtimes()
        return len(self._entries)

    @property
    def metadata_bytes(self) -> int:
        """Aggregate estimated metadata footprint of every live entry."""
        self._release_dropped_runtimes()
        with self._lock:
            return self._metadata_bytes

    def _release_dropped_runtimes(self) -> None:
        """Drop the entries of every runtime whose token has become unreachable.

        A weak-reference callback only puts to the reentrant queue, so this can
        take the registry lock safely while a collection is in progress.
        """
        dropped: frozenset[int] = frozenset()
        while True:
            try:
                dropped = dropped | {self._released_token_ids.get_nowait()}
            except queue.Empty:
                break
        if not dropped:
            return
        with self._lock:
            self._watched_token_ids = self._watched_token_ids - dropped
            released = tuple(key for key in self._order if key[0] in dropped)
            self._metadata_bytes -= sum(
                self._entries[key].metadata_bytes for key in released
            )
            self._order = tuple(key for key in self._order if key[0] not in dropped)
            self._entries = frozendict({key: self._entries[key] for key in self._order})

    def get_or_build(
        self,
        *,
        runtime_token: ProfileCacheToken,
        key: Hashable,
        build: Callable[[], ProfileT],
    ) -> ProfileT:
        """Resolve one immutable profile under single-flight, keyed by identity.

        Concurrent callers requesting the same runtime and `key` share one
        build and observe the same immutable profile object. A failed build
        publishes nothing at all, so a waiter never adopts a partial entry; it
        retries, which either finds a profile another caller published or
        makes the waiter the next builder and surfaces the failure to it.

        A published entry was produced by a builder invoked under the same
        `(runtime_token, key)`, and the key carries the runtime's own identity
        plus the caller's canonical argument metadata, so a hit returns what
        this caller's own builder would have returned.
        """
        self._release_dropped_runtimes()
        full_key = (id(runtime_token), key)
        while True:
            with self._lock:
                cached = self._entries.get(full_key)
                if cached is not None:
                    self._order = (
                        *(other for other in self._order if other != full_key),
                        full_key,
                    )
                    return cached.profile
                event = self._in_flight.get(full_key)
                if event is None:
                    event = threading.Event()
                    self._in_flight = self._in_flight | {full_key: event}
                    owns_build = True
                else:
                    owns_build = False
            if not owns_build:
                event.wait()
                # Either the entry is now published, or the builder failed and
                # published nothing; retry resolves both.
                continue
            try:
                profile = build()
            except BaseException:
                with self._lock:
                    self._in_flight = without_key(mapping=self._in_flight, key=full_key)
                event.set()
                raise
            self._watch(runtime_token=runtime_token)
            with self._lock:
                self._publish(full_key=full_key, profile=profile)
                self._in_flight = without_key(mapping=self._in_flight, key=full_key)
            event.set()
            return profile

    def _watch(self, *, runtime_token: ProfileCacheToken) -> None:
        """Arrange for this token's entries to be released when it dies."""
        token_id = id(runtime_token)
        with self._lock:
            if token_id in self._watched_token_ids:
                return
            self._watched_token_ids = self._watched_token_ids | {token_id}
        weakref.finalize(runtime_token, self._released_token_ids.put, token_id)

    def _publish(self, *, full_key: tuple[int, Hashable], profile: ProfileT) -> None:
        """Insert one entry and evict LRU entries until both bounds hold.

        The caller holds `_lock`.
        """
        metadata_bytes = _estimate_metadata_bytes(profile=profile)
        order = (*(other for other in self._order if other != full_key), full_key)
        entries = self._entries | {
            full_key: _ProfileCacheEntry(profile=profile, metadata_bytes=metadata_bytes)
        }
        total = sum(entries[key].metadata_bytes for key in order)
        while order and (
            len(order) > PROFILE_CACHE_MAX_ENTRIES
            or total > PROFILE_CACHE_MAX_METADATA_BYTES
        ):
            total -= entries[order[0]].metadata_bytes
            order = order[1:]
        self._order = order
        self._entries = frozendict({key: entries[key] for key in order})
        self._metadata_bytes = total


_REGISTRY = ChunkProfileCacheRegistry[SimulationChunkProfile]()


def profile_cache_registry() -> ChunkProfileCacheRegistry[SimulationChunkProfile]:
    """Return the one process-wide registry shared by every model runtime."""
    return _REGISTRY
