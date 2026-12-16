"""A process-wide cache whose entries are a frozen snapshot replaced under a lock.

Its own module, with no import from `lcm` or `_lcm`, so that a module that
`_lcm.utils.containers` imports transitively can still hold one.
"""

import threading
from collections.abc import Callable


class SharedCache[K, V]:
    """A process-wide cache whose entries are a snapshot replaced under a lock.

    Readers take the snapshot without the lock. `get_or_build` builds a missing
    or rejected entry under the lock, so concurrent callers of one key share
    one value.
    """

    __slots__ = ("_entries", "_lock")

    def __init__(self) -> None:
        self._entries: frozendict[K, V] = frozendict()
        self._lock = threading.Lock()

    def __reduce__(self) -> tuple[type[SharedCache], tuple[()]]:
        """Copy or pickle as an empty cache.

        The entries are compiled programs of this process, often closing over
        weak references; a copy or a pickle rebuilds them on first use.
        """
        return (SharedCache, ())

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> frozendict[K, V]:
        """The entries built so far."""
        return self._entries

    def get(self, key: K) -> V | None:
        """Return the entry for `key`, or `None`."""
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
                self._entries = self._entries | {key: entry}
            return entry
