"""Runtime-owned bounded cache of abstract multi-stage chunk profiles.

A cache entry holds only the immutable `SimulationChunkProfile` returned by
`profile_simulation_chunk` (compiled executables, compiler reports, and byte
counts), or the `OverBudgetStage` at which profiling a candidate stopped, never
caller arrays, results, masks, probabilities, grids, or closures over one call's
arguments. A hit never skips admission: the caller
still runs the unchanged `_required_bytes` formula against the returned
profile and the call-local resident-bytes ledger.

The cache is bounded in aggregate across every `SimulationRuntime` a model
builds for its distinct `_simulate_runtime_regimes` shapes, not merely within
one runtime: each key holds a weak reference to its runtime's private
`ProfileCacheToken`, and eviction (LRU by entry count, then by an aggregate
metadata-byte budget) operates over one process-wide table.

Entries do not outlive the runtime that produced them. A cached profile holds
compiled executables, so every entry point of the registry first drops the
entries whose token reference has died, instead of holding executables until
LRU eviction. No callback runs during garbage collection and no watch is
registered per token or per build. A dead reference compares equal only to
itself, so a dead runtime's entry can never match a new runtime's token, even
one at the same address.

The table is a `SharedCache`: a profile is a pure function of its key and is
rebuilt on a miss, so a copy or a pickle of the registry starts empty.
"""

import weakref
from collections.abc import Callable, Hashable

from _lcm.simulation.chunk_planning import OverBudgetStage, SimulationChunkProfile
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
    Any other value, such as an `OverBudgetStage`, gets a fixed minimal size.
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


type _ProfileKey = tuple[weakref.ReferenceType[ProfileCacheToken], Hashable]


class ChunkProfileCacheRegistry[ProfileT]:
    """Process-wide, aggregate-bounded LRU shared by every `SimulationRuntime`.

    Keys are `(token_ref, canonical_key)` pairs, where `token_ref` is a weak
    reference to the owning runtime's `ProfileCacheToken` (never a caller
    array), so profiles built under different runtimes (different execution
    configs, devices, or JIT dispositions) never collide even if their
    canonical keys happen to coincide. Two live references compare by their
    token; a dead one compares equal only to itself.

    The profiles live in one `SharedCache` carrying both bounds; the registry
    itself holds nothing else.
    """

    __slots__ = ("_profiles",)

    def __init__(self) -> None:
        self._profiles: SharedCache[_ProfileKey, ProfileT] = SharedCache(
            max_entries=PROFILE_CACHE_MAX_ENTRIES,
            max_weight=PROFILE_CACHE_MAX_METADATA_BYTES,
            weight=_metadata_bytes,
        )

    def clear(self) -> None:
        """Drop every cached profile; used only by tests and explicit resets."""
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
        """Drop the entries of every runtime whose token has become unreachable."""
        self._profiles.discard(selected=_owned_by_dead_token)

    def get_or_build(
        self,
        *,
        runtime_token: ProfileCacheToken,
        key: Hashable,
        build: Callable[[], ProfileT],
        accept: Callable[[ProfileT], bool] | None = None,
    ) -> ProfileT:
        """Resolve one immutable profile, keyed by identity.

        An entry `accept` turns down is built again and replaced.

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
            key=(weakref.ref(runtime_token), key), build=build, accept=accept
        )


def _owned_by_dead_token(key: _ProfileKey) -> bool:
    """Tell whether a cache key's runtime token has become unreachable."""
    return key[0]() is None


def _every_key(key: _ProfileKey) -> bool:
    """Select every cache key."""
    del key
    return True


_REGISTRY = ChunkProfileCacheRegistry[SimulationChunkProfile | OverBudgetStage]()


def profile_cache_registry() -> ChunkProfileCacheRegistry[
    SimulationChunkProfile | OverBudgetStage
]:
    """Return the one process-wide registry shared by every model runtime."""
    return _REGISTRY
