"""A transfer several consumers of one period share is executed once."""

import dataclasses
import logging
from collections.abc import Hashable, Mapping
from typing import NoReturn

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.execution import scheduler
from _lcm.execution.output_layout import VALUE, PlannedCore, resolve_output_layout
from _lcm.execution.scheduler import BufferRegistry, PeriodTransferCache
from _lcm.execution.value_transfer import (
    ResolvedValueTransfer,
    SharedTransferCopy,
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueConsumerAddress,
    ValueInputChannel,
    ValueTransferKind,
    apply_value_transfer_plan,
    transfer_result_key,
)
from _lcm.solution.backward_induction import _period_shared_transfer_plan
from _lcm.typing import ArgumentTree
from lcm.exceptions import ExecutionPlanningError


def _shardings() -> tuple[jax.sharding.Sharding, jax.sharding.Sharding]:
    # A `NamedSharding` stored layout copied onto a single-device source layout
    # classifies as `COPY_TO_SOURCE_LAYOUT` even on one device, since the
    # catalogue keys on the layout *kind*, not the device count; two identical
    # single-device shardings would instead classify as `ALIGNED_LOCAL`.
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("device",))
    stored_sharding = jax.sharding.NamedSharding(mesh=mesh, spec=jax.P())
    source_sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])
    return stored_sharding, source_sharding


def _stored_value(*, sharding: jax.sharding.Sharding) -> jax.Array:
    return jax.device_put(jnp.arange(3.0), sharding)


def _copy_transfer(
    *,
    reused: bool,
    stored: jax.Array,
    source_sharding: jax.sharding.Sharding,
) -> ResolvedValueTransfer:
    return ResolvedValueTransfer(
        target=ValueArtifactAddress(
            kind=ValueArtifactKind.REGIME_VALUE, period=1, regime="target"
        ),
        source=ValueConsumerAddress(
            source_period=0,
            source_regime="source",
            core_key="main",
            channel=ValueInputChannel.NEXT_REGIME_VALUE,
            path=("target",),
        ),
        kind=ValueTransferKind.COPY_TO_SOURCE_LAYOUT,
        stored_sharding=stored.sharding,
        source_sharding=source_sharding,
        expected_shape=stored.shape,
        expected_dtype=stored.dtype,
        reused_by_several_consumers=reused,
    )


def _arguments(*, stored: jax.Array) -> frozendict[str, ArgumentTree]:
    return frozendict({"next_regime_to_V_arr": frozendict({"target": stored})})


def _key(
    *, transfer: ResolvedValueTransfer
) -> tuple[ValueArtifactAddress, jax.sharding.Sharding]:
    return (transfer.target, transfer.source_sharding)


def test_a_shared_transfer_is_served_the_copy_its_owner_made() -> None:
    """Two consumers of one period receive the identical copy the loop made."""
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    copy = jax.device_put(stored, source_sharding)
    shared = frozendict({transfer: SharedTransferCopy(stored=stored, copy=copy)})
    arguments = _arguments(stored=stored)

    first = apply_value_transfer_plan(
        arguments=arguments, plan=(transfer,), shared_copies=shared
    )
    second = apply_value_transfer_plan(
        arguments=arguments, plan=(transfer,), shared_copies=shared
    )

    assert _produced_target_leaf(result=first) is copy
    assert _produced_target_leaf(result=second) is copy


def test_a_shared_transfer_without_a_prepared_copy_is_refused() -> None:
    """A core never makes a shared copy itself: a missing one is a planning error."""
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )

    with pytest.raises(ExecutionPlanningError, match="No shared copy"):
        apply_value_transfer_plan(
            arguments=_arguments(stored=stored),
            plan=(transfer,),
            shared_copies=frozendict(),
        )


def test_a_shared_copy_of_another_array_is_refused() -> None:
    """The leaf a shared copy replaces must be the stored array it was made from."""
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    other = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    shared = frozendict(
        {
            transfer: SharedTransferCopy(
                stored=other, copy=jax.device_put(other, source_sharding)
            )
        }
    )

    with pytest.raises(ExecutionPlanningError, match="not the stored artifact"):
        apply_value_transfer_plan(
            arguments=_arguments(stored=stored), plan=(transfer,), shared_copies=shared
        )


def test_a_deleted_shared_copy_is_refused() -> None:
    """A shared copy deleted while a consumer still reads it is never served."""
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    copy = jax.device_put(np.arange(3.0), source_sharding)
    copy.delete()
    shared = frozendict({transfer: SharedTransferCopy(stored=stored, copy=copy)})

    with pytest.raises(ExecutionPlanningError, match="deleted"):
        apply_value_transfer_plan(
            arguments=_arguments(stored=stored), plan=(transfer,), shared_copies=shared
        )


def test_an_unshared_transfer_is_copied_per_call_beside_shared_copies() -> None:
    """A transfer one consumer reads is copied per call, never looked up."""
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=False, stored=stored, source_sharding=source_sharding
    )
    arguments = _arguments(stored=stored)

    first = apply_value_transfer_plan(
        arguments=arguments, plan=(transfer,), shared_copies=frozendict()
    )
    second = apply_value_transfer_plan(
        arguments=arguments, plan=(transfer,), shared_copies=frozendict()
    )

    assert _produced_target_leaf(result=first) is not _produced_target_leaf(
        result=second
    )


def test_adding_a_copy_leaves_the_cache_it_was_added_to_unchanged() -> None:
    """A cache is a value: `with_copy` and a commit return a new one."""
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    key = _key(transfer=transfer)
    empty = PeriodTransferCache(consumer_counts=frozendict({key: 2}))
    copy = jax.device_put(np.arange(3.0), source_sharding)

    held = empty.with_copy(transfer=transfer, array=copy, stored=stored)
    committed = held.with_committed_consumer(
        key=key, pending_outputs=(), registry=BufferRegistry()
    ).cache

    assert (len(empty), held.committed, committed.committed) == (
        0,
        frozendict(),
        frozendict({key: 1}),
    )


def _produced_target_leaf(*, result: Mapping[str, ArgumentTree]) -> jax.Array:
    """Return a transfer-plan result's produced `target` leaf, type-narrowed."""
    next_regime_to_V_arr = result["next_regime_to_V_arr"]
    assert isinstance(next_regime_to_V_arr, Mapping)
    produced = next_regime_to_V_arr["target"]
    assert isinstance(produced, jax.Array)
    return produced


def test_a_plan_without_a_cache_copies_as_before() -> None:
    """The cache is optional; a plan applied without one copies every time."""
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    arguments = _arguments(stored=stored)

    first = apply_value_transfer_plan(arguments=arguments, plan=(transfer,))
    second = apply_value_transfer_plan(arguments=arguments, plan=(transfer,))

    first_target_values = first["next_regime_to_V_arr"]
    second_target_values = second["next_regime_to_V_arr"]
    assert isinstance(first_target_values, Mapping)
    assert isinstance(second_target_values, Mapping)
    assert first_target_values["target"] is not second_target_values["target"]


def test_the_cache_keys_a_copy_by_artifact_and_required_layout() -> None:
    """One artifact copied onto one layout is served from a stored cache row."""
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    cache = PeriodTransferCache(consumer_counts=frozendict({}))
    copy = jax.device_put(stored, source_sharding)
    cache = cache.with_copy(transfer=transfer, array=copy, stored=copy)

    assert cache.get(transfer=transfer) is not None


def test_the_cache_holds_one_row_per_artifact_and_layout() -> None:
    """One artifact copied onto one layout is exactly one cache row."""
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    cache = PeriodTransferCache(consumer_counts=frozendict({}))
    copy = jax.device_put(stored, source_sharding)
    cache = cache.with_copy(transfer=transfer, array=copy, stored=copy)

    assert len(cache) == 1


def test_a_period_cache_does_not_serve_a_copy_made_in_another_periods_cache() -> None:
    """A fresh `PeriodTransferCache` is built each period; none carries state across."""
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    key = _key(transfer=transfer)
    period_t_cache = PeriodTransferCache(consumer_counts=frozendict({key: 1}))
    period_t_cache = period_t_cache.with_copy(
        transfer=transfer, array=jax.device_put(stored, source_sharding), stored=stored
    )
    assert period_t_cache.get(transfer=transfer) is not None

    period_t_minus_1_cache = PeriodTransferCache(consumer_counts=frozendict({key: 1}))

    assert period_t_minus_1_cache.get(transfer=transfer) is None


def test_a_genuinely_new_copy_is_registered_with_the_buffer_registry() -> None:
    """A copy whose buffer differs from the stored artifact's enters the registry."""
    registry = BufferRegistry()
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    key = _key(transfer=transfer)
    cache = PeriodTransferCache(consumer_counts=frozendict({key: 2}))
    copy = jax.device_put(np.arange(3.0), source_sharding)

    cache = cache.with_copy(transfer=transfer, array=copy, stored=stored)
    registry = cache.registered_into(registry=registry)

    assert registry.artifacts_sharing(array=copy)


def test_a_genuinely_new_copy_is_alive_after_one_of_two_sources_commits() -> None:
    """A copy two sources share stays alive once only one of them has committed."""
    registry = BufferRegistry()
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    key = _key(transfer=transfer)
    cache = PeriodTransferCache(consumer_counts=frozendict({key: 2}))
    copy = jax.device_put(np.arange(3.0), source_sharding)
    cache = cache.with_copy(transfer=transfer, array=copy, stored=stored)

    cache = cache.with_committed_consumer(
        key=key, pending_outputs=(), registry=cache.registered_into(registry=registry)
    ).cache

    assert not copy.is_deleted()


def test_a_genuinely_new_copy_is_deleted_after_both_sources_commit() -> None:
    """A copy two sources share is released once every sharing source has committed."""
    registry = BufferRegistry()
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    key = _key(transfer=transfer)
    cache = PeriodTransferCache(consumer_counts=frozendict({key: 2}))
    copy = jax.device_put(np.arange(3.0), source_sharding)
    cache = cache.with_copy(transfer=transfer, array=copy, stored=stored)
    cache = cache.with_committed_consumer(
        key=key, pending_outputs=(), registry=cache.registered_into(registry=registry)
    ).cache

    cache = cache.with_committed_consumer(
        key=key, pending_outputs=(), registry=cache.registered_into(registry=registry)
    ).cache

    assert copy.is_deleted()


def test_a_same_buffer_device_put_is_not_registered_with_the_buffer_registry() -> None:
    """A `device_put` returning the stored buffer unchanged registers no new copy.

    `transfer` is a genuine `COPY_TO_SOURCE_LAYOUT` (its two layouts classify as
    a copy, not as `ALIGNED_LOCAL`); what is exercised here is the physical
    degeneracy where the copy JAX actually returns is the stored buffer itself,
    named directly rather than reproduced via a device-topology-specific
    `device_put` call.
    """
    registry = BufferRegistry()
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    key = _key(transfer=transfer)
    cache = PeriodTransferCache(consumer_counts=frozendict({key: 1}))

    cache = cache.with_copy(transfer=transfer, array=stored, stored=stored)
    registry = cache.registered_into(registry=registry)

    assert not registry.artifacts_sharing(array=stored)


def test_a_same_buffer_device_put_survives_the_caches_commit() -> None:
    """A `device_put` returning the stored buffer unchanged is not deleted by the cache.

    That buffer is the stored artifact itself, released under its own artifact's
    lifetime rather than the transfer cache's.
    """
    registry = BufferRegistry()
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    key = _key(transfer=transfer)
    cache = PeriodTransferCache(consumer_counts=frozendict({key: 1}))
    cache = cache.with_copy(transfer=transfer, array=stored, stored=stored)

    cache = cache.with_committed_consumer(
        key=key, pending_outputs=(), registry=cache.registered_into(registry=registry)
    ).cache

    assert not stored.is_deleted()


def test_a_not_produced_registered_copy_survives_its_consumers_commit() -> None:
    """A registered copy declared as a buffer no dispatch produced is never released.

    `commit_consumer` routes a genuinely registered copy through
    `release_closed_artifacts`, which refuses to delete a buffer any of whose
    shards the registry marks as one no dispatch produced — the guard a
    manual delete-on-zero-count implementation could skip.
    """
    registry = BufferRegistry()
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    key = _key(transfer=transfer)
    cache = PeriodTransferCache(consumer_counts=frozendict({key: 1}))
    copy = jax.device_put(np.arange(3.0), source_sharding)
    cache = cache.with_copy(transfer=transfer, array=copy, stored=stored)
    registry = registry.with_not_produced(tree=(copy,))

    cache = cache.with_committed_consumer(
        key=key, pending_outputs=(), registry=cache.registered_into(registry=registry)
    ).cache

    assert not copy.is_deleted()


def _sole_blocked_on_argument(
    *, blocked_on: list[tuple[jax.Array, ...]]
) -> tuple[jax.Array, ...]:
    """Return the single argument a barrier spy recorded, type-narrowed to a tuple."""
    assert len(blocked_on) == 1
    (recorded,) = blocked_on
    assert isinstance(recorded, tuple)
    return recorded


def test_commit_consumer_blocks_on_the_periods_pending_outputs_not_the_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Releasing a registered copy blocks on the period's pending outputs.

    A manual `jax.block_until_ready(array)` on the copy itself, instead of on
    the outputs the period has dispatched so far, is exactly the barrier
    `release_closed_artifacts` avoids: the barrier call observed here carries
    the outputs the commit passed, never the copy.
    """
    registry = BufferRegistry()
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    key = _key(transfer=transfer)
    cache = PeriodTransferCache(consumer_counts=frozendict({key: 1}))
    copy = jax.device_put(np.arange(3.0), source_sharding)
    cache = cache.with_copy(transfer=transfer, array=copy, stored=stored)
    blocked_on: list[tuple[jax.Array, ...]] = []
    monkeypatch.setattr(
        scheduler.jax, "block_until_ready", blocked_on.append, raising=True
    )

    output = jax.device_put(np.zeros(2), source_sharding)
    cache = cache.with_committed_consumer(
        key=key,
        pending_outputs=(output,),
        registry=cache.registered_into(registry=registry),
    ).cache

    blocked = _sole_blocked_on_argument(blocked_on=blocked_on)
    assert len(blocked) == 1
    assert blocked[0] is output


def test_commit_consumer_logs_a_release_record_for_a_registered_copy() -> None:
    """Releasing a registered copy is logged exactly like any other closed artifact."""
    registry = BufferRegistry()
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    key = _key(transfer=transfer)
    cache = PeriodTransferCache(consumer_counts=frozendict({key: 1}))
    copy = jax.device_put(np.arange(3.0), source_sharding)
    cache = cache.with_copy(transfer=transfer, array=copy, stored=stored)
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # ty: ignore[invalid-assignment]
    release_logger = logging.getLogger(scheduler.__name__)
    release_logger.setLevel(logging.DEBUG)
    release_logger.addHandler(handler)
    try:
        cache.with_committed_consumer(
            key=key,
            pending_outputs=(),
            registry=cache.registered_into(registry=registry),
        )
    finally:
        release_logger.removeHandler(handler)

    assert records


def _released_artifacts(
    *, records: tuple[scheduler.ReleaseRecord, ...]
) -> tuple[Hashable, ...]:
    """Return the artifacts a `commit_consumer` result named, type-narrowed."""
    assert isinstance(records, tuple)
    return tuple(record.artifact for record in records)


def test_commit_consumer_returns_a_release_record_naming_the_released_key() -> None:
    """The return value names the artifact a registered copy's release closed."""
    registry = BufferRegistry()
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    key = _key(transfer=transfer)
    cache = PeriodTransferCache(consumer_counts=frozendict({key: 1}))
    copy = jax.device_put(np.arange(3.0), source_sharding)
    cache = cache.with_copy(transfer=transfer, array=copy, stored=stored)

    records = cache.with_committed_consumer(
        key=key, pending_outputs=(), registry=cache.registered_into(registry=registry)
    ).outcome.records

    assert _released_artifacts(records=records) == (key,)


def test_committing_more_consumers_than_the_period_declared_names_the_key() -> None:
    """One commit past the declared count is a planning error naming the key."""
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    key = _key(transfer=transfer)
    cache = PeriodTransferCache(consumer_counts=frozendict({key: 1}))
    cache = cache.with_committed_consumer(
        key=key,
        pending_outputs=(),
        registry=cache.registered_into(registry=BufferRegistry()),
    ).cache

    with pytest.raises(ExecutionPlanningError, match="declared consumer"):
        cache.with_committed_consumer(
            key=key,
            pending_outputs=(),
            registry=cache.registered_into(registry=BufferRegistry()),
        )


def _planned_core(*, name: str, transfer: ResolvedValueTransfer) -> PlannedCore:
    """A core carrying one resolved input transfer and nothing else."""
    return PlannedCore(
        compiled=_unreachable_core,
        layout=resolve_output_layout(
            core_key=name,
            value_template=jnp.arange(3.0),
            state_order=("wealth",),
            output_roles=VALUE,
        ),
        tile_widths=frozendict({}),
        input_transfer_plan=(transfer,),
        name=name,
    )


def _unreachable_core[Ignored](**_kwargs: Ignored) -> NoReturn:
    """Stand in for a compiled core the plan never calls."""
    raise AssertionError


def test_a_two_core_regime_declares_one_consumer_of_a_shared_read() -> None:
    """A regime commits once per period, so its cores are one consumer together."""
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    cores = frozendict(
        {name: _planned_core(name=name, transfer=transfer) for name in ("main", "tail")}
    )

    consumer_counts, keys_by_regime = _period_shared_transfer_plan(
        compiled_cores_by_regime=frozendict({"source": cores}),
        program_order_by_regime=frozendict({"source": ("main", "tail")}),
    )

    assert dict(consumer_counts) == {_key(transfer=transfer): 1}
    assert keys_by_regime["source"] == (_key(transfer=transfer),)


def test_a_regime_commits_its_shared_keys_in_declared_program_order() -> None:
    """The commit order is program order, then each program's transfer order.

    Neither the order of the core mapping nor the copy generation, which enters
    every key's hash, moves a key: the order is a tuple, not a set.
    """
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    read = _copy_transfer(reused=True, stored=stored, source_sharding=source_sharding)
    other = dataclasses.replace(
        read,
        target=dataclasses.replace(read.target, regime="other"),
        source=dataclasses.replace(read.source, path=("other",)),
    )
    main = _planned_core(name="main", transfer=read)
    tail = _planned_core(name="tail", transfer=other)

    for cores in (
        frozendict({"main": main, "tail": tail}),
        frozendict({"tail": tail, "main": main}),
    ):
        for salt in range(32):
            generation = f"generation-{salt}"
            _, keys_by_regime = _period_shared_transfer_plan(
                compiled_cores_by_regime=frozendict({"source": cores}),
                program_order_by_regime=frozendict({"source": ("tail", "main")}),
                generation=generation,
            )

            assert keys_by_regime["source"] == tuple(
                transfer_result_key(transfer=transfer, generation=generation)
                for transfer in (other, read)
            )


def test_a_cache_that_does_not_release_keeps_its_copy_after_every_commit() -> None:
    """An eager solve's cache frees no buffer, however many consumers commit.

    An eager dispatch is an ordinary Python call whose result may be any object
    its arguments contained, so no buffer it touched is known to be one the
    engine produced — the same reason the period's other release paths do
    nothing when releasing is off.
    """
    registry = BufferRegistry()
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    key = _key(transfer=transfer)
    cache = PeriodTransferCache(
        consumer_counts=frozendict({key: 1}),
        release_enabled=False,
    )
    copy = jax.device_put(np.arange(3.0), source_sharding)
    cache = cache.with_copy(transfer=transfer, array=copy, stored=stored)

    cache = cache.with_committed_consumer(
        key=key, pending_outputs=(), registry=cache.registered_into(registry=registry)
    ).cache

    assert not copy.is_deleted()


def test_a_cache_that_does_not_release_still_refuses_an_undeclared_commit() -> None:
    """Consumer counting is a plan check, not a release decision."""
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    key = _key(transfer=transfer)
    cache = PeriodTransferCache(
        consumer_counts=frozendict({key: 1}),
        release_enabled=False,
    )
    cache = cache.with_committed_consumer(
        key=key,
        pending_outputs=(),
        registry=cache.registered_into(registry=BufferRegistry()),
    ).cache

    with pytest.raises(ExecutionPlanningError, match="declared consumer"):
        cache.with_committed_consumer(
            key=key,
            pending_outputs=(),
            registry=cache.registered_into(registry=BufferRegistry()),
        )


def test_a_cache_holds_no_registry_and_registers_into_the_one_it_is_given() -> None:
    """A core reaches the cache, never a registry; the owner folds the copies in."""
    registry = BufferRegistry()
    stored_sharding, source_sharding = _shardings()
    stored = _stored_value(sharding=stored_sharding)
    transfer = _copy_transfer(
        reused=True, stored=stored, source_sharding=source_sharding
    )
    key = _key(transfer=transfer)
    cache = PeriodTransferCache(consumer_counts=frozendict({key: 2}))
    copy = jax.device_put(np.arange(3.0), source_sharding)

    cache = cache.with_copy(transfer=transfer, array=copy, stored=stored)
    folded = cache.registered_into(registry=registry)

    assert not any(
        isinstance(getattr(cache, slot), BufferRegistry)
        for slot in PeriodTransferCache.__slots__
    )
    assert (
        registry.artifacts_sharing(array=copy),
        folded.artifacts_sharing(array=copy),
    ) == (
        frozenset(),
        frozenset({key}),
    )
