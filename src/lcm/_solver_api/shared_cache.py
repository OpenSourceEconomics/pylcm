"""A process-wide cache whose entries are a frozen snapshot replaced under a lock.

It imports nothing but the standard library and lives beside the solver API,
which imports nothing from `_lcm`, so that the solver API and the engine hold
the same class.
"""

import functools
import threading
from collections.abc import Callable


class SharedCache[K, V]:
    """A process-wide cache whose entries are a snapshot replaced under a lock.

    Readers take the snapshot without the lock. `get_or_build` builds a missing
    or rejected entry under the lock, so concurrent callers of one key share
    one value and one build. `get_or_build_outside_lock` builds without the
    lock and publishes under it, so a build of one key never makes a request
    for another wait. With `max_entries` the cache keeps the most recently used
    entries, tracking their order of use in a tuple, never in the mapping.
    With `max_weight` it also drops the least recently used entries until the
    `weight` of the kept ones fits; an entry heavier than the bound is built,
    returned and not kept.
    """

    __slots__ = (
        "__weakref__",
        "_entries",
        "_lock",
        "_max_entries",
        "_max_weight",
        "_recency",
        "_weight",
    )

    def __init__(
        self,
        *,
        max_entries: int | None = None,
        max_weight: int | None = None,
        weight: Callable[[V], int] | None = None,
    ) -> None:
        if max_entries is not None and (
            type(max_entries) is not int or max_entries <= 0
        ):
            raise ValueError("max_entries must be a positive integer or None.")
        if (max_weight is None) != (weight is None) or (
            max_weight is not None and (type(max_weight) is not int or max_weight <= 0)
        ):
            raise ValueError(
                "max_weight must be a positive integer given together with weight, "
                "or both None."
            )
        self._entries: frozendict[K, V] = frozendict()
        self._lock = threading.Lock()
        self._max_entries = max_entries
        self._max_weight = max_weight
        self._weight = weight
        # The bounded cache's keys, least recently used first; read under the lock.
        self._recency: tuple[K, ...] = ()

    def __reduce__(self) -> tuple[Callable[[], SharedCache], tuple[()]]:
        """Copy or pickle as an empty cache with the same bounds.

        The entries are compiled programs of this process, often closing over
        weak references; a copy or a pickle rebuilds them on first use.
        """
        return (
            functools.partial(
                SharedCache,
                max_entries=self._max_entries,
                max_weight=self._max_weight,
                weight=self._weight,
            ),
            (),
        )

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def max_entries(self) -> int | None:
        """The most entries kept, or `None` for no bound."""
        return self._max_entries

    @property
    def entries(self) -> frozendict[K, V]:
        """The entries built so far."""
        return self._entries

    def get(self, key: K) -> V | None:
        """Return the entry for `key`, or `None`; a read is not a use."""
        return self._entries.get(key)

    def get_or_build(
        self,
        *,
        key: K,
        build: Callable[[], V],
        accept: Callable[[V], bool] | None = None,
    ) -> V:
        """Return the entry for `key`, building it if missing or not accepted."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or (accept is not None and not accept(entry)):
                entry = build()
            elif not self._is_bounded():
                return entry
            self._keep_as_most_recent(key=key, entry=entry)
            return entry

    def get_or_build_outside_lock(
        self,
        *,
        key: K,
        build: Callable[[], V],
        accept: Callable[[V], bool] | None = None,
    ) -> V:
        """Return the entry for `key`, building without the lock if needed.

        A missing entry is built, and so is one `accept` turns down. A hit is a
        use. On a miss `build` runs while other keys stay available; the result
        is then published under the lock unless another caller published an
        accepted entry meanwhile, in which case that entry is returned and this
        one dropped.
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and (accept is None or accept(entry)):
                if self._is_bounded():
                    self._keep_as_most_recent(key=key, entry=entry)
                return entry
        built = build()
        with self._lock:
            published = self._entries.get(key)
            entry = (
                built
                if published is None or (accept is not None and not accept(published))
                else published
            )
            self._keep_as_most_recent(key=key, entry=entry)
            return entry

    def _is_bounded(self) -> bool:
        return self._max_entries is not None or self._weight is not None

    def _keep_as_most_recent(self, *, key: K, entry: V) -> None:
        """Store `entry` as the most recently used, within the bounds; lock held."""
        if not self._is_bounded():
            self._entries = self._entries | {key: entry}  # noqa: IMM007 - cache: replaces a frozen snapshot of the entries under the lock
            return
        recency = (*(other for other in self._recency if other != key), key)
        if self._max_entries is not None:
            recency = recency[max(len(recency) - self._max_entries, 0) :]
        entries = self._entries | {key: entry}
        if self._weight is not None and self._max_weight is not None:
            total = sum(self._weight(entries[other]) for other in recency)
            while recency and total > self._max_weight:
                total -= self._weight(entries[recency[0]])
                recency = recency[1:]
        self._entries = frozendict({other: entries[other] for other in recency})  # noqa: IMM007 - cache: replaces a frozen snapshot of the entries under the lock
        self._recency = recency  # noqa: IMM007 - cache: replaces a frozen snapshot of the entries under the lock

    def discard(self, *, selected: Callable[[K], bool]) -> None:
        """Drop every entry whose key `selected` accepts."""
        with self._lock:
            self._entries = frozendict(  # noqa: IMM007 - cache: replaces a frozen snapshot of the entries under the lock
                {
                    key: entry
                    for key, entry in self._entries.items()
                    if not selected(key)
                }
            )
            self._recency = tuple(key for key in self._recency if not selected(key))  # noqa: IMM007 - cache: replaces a frozen snapshot of the entries under the lock
