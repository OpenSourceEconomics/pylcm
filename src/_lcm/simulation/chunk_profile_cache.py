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

The table is a `SharedCache`: a profile is a pure function of its key and is
rebuilt on a miss, so a copy or a pickle of the registry starts empty.
"""

import queue
import weakref
from collections.abc import Callable, Hashable
from functools import partial

from _lcm.simulation.chunk_planning import SimulationChunkProfile
from lcm._solver_api.shared_cache import SharedCache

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


def _metadata_bytes[ProfileT](profile: ProfileT) -> int:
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

    The profiles live in one `SharedCache` carrying both bounds; the registry
    itself holds nothing that changes after construction but that cache and
    the queue of released token identities.
    """

    __slots__ = ("_profiles", "_released_token_ids")

    def __init__(self) -> None:
        self._profiles: SharedCache[tuple[int, Hashable], ProfileT] = SharedCache(
            max_entries=PROFILE_CACHE_MAX_ENTRIES,
            max_weight=PROFILE_CACHE_MAX_METADATA_BYTES,
            weight=_metadata_bytes,
        )
        # A weak-reference callback may run while the cache's lock is held, so
        # released ids travel through a reentrant queue it can put to without it.
        self._released_token_ids: queue.SimpleQueue[int] = queue.SimpleQueue()

    def clear(self) -> None:
        """Drop every cached profile; used only by tests and explicit resets."""
        _drain(released=self._released_token_ids)
        self._profiles.discard(selected=_every_key)

    def __len__(self) -> int:
        self._release_dropped_runtimes()
        return len(self._profiles)

    @property
    def metadata_bytes(self) -> int:
        """Aggregate estimated metadata footprint of every live entry."""
        self._release_dropped_runtimes()
        return sum(
            _metadata_bytes(profile) for profile in self._profiles.entries.values()
        )

    def _release_dropped_runtimes(self) -> None:
        """Drop the entries of every runtime whose token has become unreachable.

        A weak-reference callback only puts to the reentrant queue, so this can
        take the cache's lock safely while a collection is in progress.
        """
        dropped = _drain(released=self._released_token_ids)
        if dropped:
            self._profiles.discard(selected=partial(_owned_by, token_ids=dropped))

    def get_or_build(
        self,
        *,
        runtime_token: ProfileCacheToken,
        key: Hashable,
        build: Callable[[], ProfileT],
    ) -> ProfileT:
        """Resolve one immutable profile, keyed by identity.

        A build runs without the cache's lock, so a request for any other
        profile never waits for it. Concurrent callers requesting the same
        runtime and `key` may each build; the first profile published is kept
        and every caller observes that one object, the others being dropped. A
        failed build publishes nothing at all, and the failure surfaces to the
        caller whose build it was.

        A published entry was produced by a builder invoked under the same
        `(runtime_token, key)`, and the key carries the runtime's own identity
        plus the caller's canonical argument metadata, so a hit returns what
        this caller's own builder would have returned.
        """
        self._release_dropped_runtimes()
        return self._profiles.get_or_build_outside_lock(
            key=(id(runtime_token), key),
            build=partial(
                _build_watched,
                build=build,
                runtime_token=runtime_token,
                released=self._released_token_ids,
            ),
        )


def _build_watched[ProfileT](
    *,
    build: Callable[[], ProfileT],
    runtime_token: ProfileCacheToken,
    released: queue.SimpleQueue[int],
) -> ProfileT:
    """Build one profile and arrange its release when its runtime's token dies."""
    profile = build()
    weakref.finalize(runtime_token, released.put, id(runtime_token))
    return profile


def _drain(*, released: queue.SimpleQueue[int]) -> frozenset[int]:
    """Take every released token identity off the queue."""
    dropped: frozenset[int] = frozenset()
    while True:
        try:
            dropped = dropped | {released.get_nowait()}
        except queue.Empty:
            return dropped


# keyword-only-exempt: primary-argument=key
def _owned_by(key: tuple[int, Hashable], *, token_ids: frozenset[int]) -> bool:
    """Tell whether a cache key belongs to one of the given runtime tokens."""
    return key[0] in token_ids


def _every_key(key: tuple[int, Hashable]) -> bool:
    """Select every cache key."""
    del key
    return True


_REGISTRY = ChunkProfileCacheRegistry[SimulationChunkProfile]()


def profile_cache_registry() -> ChunkProfileCacheRegistry[SimulationChunkProfile]:
    """Return the one process-wide registry shared by every model runtime."""
    return _REGISTRY
