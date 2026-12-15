"""Observe what a `BufferRegistry` declares, for tests of its lifetime rule."""

from _lcm.execution.scheduler import BufferRegistry, ShardIdentity, _declared_with


def declared_shards(*, registry: BufferRegistry) -> frozenset[ShardIdentity]:
    """Return every shard identity a live declaring array still declares.

    Reads the registry's private state through the pruning every declaration
    runs, without changing it. The registry's own query, `is_not_produced`, would
    add the queried array as a weak owner and so extend the lifetime a test is
    measuring.
    """
    return frozenset(
        _declared_with(declarations=registry._unproduced_shards, additions=())
    )
