"""Observe what a `BufferRegistry` declares, for tests of its lifetime rule."""

from _lcm.execution.scheduler import BufferRegistry, ShardIdentity, _declared_with


def declared_shards(*, registry: BufferRegistry) -> frozenset[ShardIdentity]:
    """Return every shard identity a live declaring array still declares.

    Reads the registry through the pruning every declaration runs, so a shard
    whose declaring arrays are all gone does not count.
    """
    return frozenset(
        _declared_with(declarations=registry.unproduced_shards, additions=())
    )
