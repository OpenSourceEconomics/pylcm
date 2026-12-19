"""Physical release of solve-time buffers: registry, eligibility, substitution.

A release only ever frees a buffer a dispatch produced. A buffer declared
foreign — one the model holds, or one an output took straight from an input —
is kept, and says so on its own log-record attribute.
"""

import dataclasses
import gc
import logging

import jax
import jax.numpy as jnp
import pytest

from _lcm.execution.liveness import PlannedInputLiveness
from _lcm.execution.scheduler import (
    BufferRegistry,
    DispatchUnit,
    ReleaseRecord,
    ScheduledNode,
    buffer_identity,
    plan_period_waves,
    release_closed_artifacts,
    replace_leaf_by_identity,
    shard_identities,
)
from lcm.exceptions import ExecutionPlanningError
from lcm.solver_api import ArtifactKey
from lcm.typing import RegimeName
from tests.execution._buffer_registry import declared_shards


def _logger() -> logging.Logger:
    logger = logging.getLogger("lcm.tests.scheduler")
    logger.setLevel(logging.DEBUG)
    return logger


def test_buffer_identity_is_shared_by_two_names_of_one_array() -> None:
    """Identity follows the buffer, not the Python object."""
    array = jnp.arange(4.0)
    alias = jnp.asarray(array)

    assert buffer_identity(array=array) == buffer_identity(array=alias)


def test_buffer_identity_separates_a_copy_from_its_source() -> None:
    """A device_put that forbids aliasing the source buffer is a new buffer.

    A plain `jax.device_put(array, array.sharding)` is a documented no-op fast
    path on this JAX version when the array already lives on the requested
    sharding, so it returns a new Python wrapper over the *same* buffer.
    `may_alias=False` is the JAX-level request for a genuine copy.
    """
    array = jnp.arange(4.0)
    copy = jax.device_put(array, array.sharding, may_alias=False)

    assert buffer_identity(array=array) != buffer_identity(array=copy)


def test_without_identity_drops_every_key_of_a_buffer_by_its_identity() -> None:
    """A buffer can be forgotten by the identity it had before it was deleted."""
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    registry = registry.with_registered(array=array, artifact="value")
    identity = buffer_identity(array=array)

    registry = registry.without_identity(identity=identity)

    assert registry.artifacts_sharing(array=array) == frozenset()


def test_registry_reports_every_key_registered_on_one_buffer() -> None:
    """Two keys on one buffer are both visible from either key's array."""
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    registry = registry.with_registered(array=array, artifact="value")
    registry = registry.with_registered(array=jnp.asarray(array), artifact="leaf")

    assert registry.artifacts_sharing(array=array) == frozenset({"value", "leaf"})


def test_release_deletes_a_buffer_whose_only_key_closed() -> None:
    """A closed, unretained, unaliased artifact is deleted."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"node": ("x",)})
    )
    ledger, _ = ledger.with_committed(dispatch="node")
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    registry = registry.with_registered(array=array, artifact="x")

    release_closed_artifacts(
        ledger=ledger,
        registry=registry,
        artifacts=("x",),
        arrays_by_artifact=frozendict({"x": array}),
        pending_outputs=(),
        closing_dispatch="node",
        logger=_logger(),
    )

    assert array.is_deleted()


def test_release_returns_one_record_per_released_key() -> None:
    """The record names the artifact and the dispatch that closed it."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"node": ("x",)})
    )
    ledger, _ = ledger.with_committed(dispatch="node")
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    registry = registry.with_registered(array=array, artifact="x")

    records = release_closed_artifacts(
        ledger=ledger,
        registry=registry,
        artifacts=("x",),
        arrays_by_artifact=frozendict({"x": array}),
        pending_outputs=(),
        closing_dispatch="node",
        logger=_logger(),
    ).records

    assert records == (ReleaseRecord(artifact="x", closing_dispatch="node"),)


def test_release_of_an_artifact_with_a_remaining_consumer_is_refused() -> None:
    """Dropping a buffer a planned consumer still reads is a planning error."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"first": ("x",), "second": ("x",)})
    )
    ledger, _ = ledger.with_committed(dispatch="first")
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    registry = registry.with_registered(array=array, artifact="x")

    with pytest.raises(ExecutionPlanningError, match="remaining consumer"):
        release_closed_artifacts(
            ledger=ledger,
            registry=registry,
            artifacts=("x",),
            arrays_by_artifact=frozendict({"x": array}),
            pending_outputs=(),
            closing_dispatch="first",
            logger=_logger(),
        )


def test_a_buffer_shared_with_an_open_key_survives_its_closed_key() -> None:
    """A leaf that is also a retained value is kept while the value is retained."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"node": ("leaf",)}), retained_artifacts=("value",)
    )
    ledger, _ = ledger.with_committed(dispatch="node")
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    registry = registry.with_registered(array=array, artifact="value")
    registry = registry.with_registered(array=array, artifact="leaf")

    release_closed_artifacts(
        ledger=ledger,
        registry=registry,
        artifacts=("leaf",),
        arrays_by_artifact=frozendict({"leaf": array}),
        pending_outputs=(),
        closing_dispatch="node",
        logger=_logger(),
    )

    assert not array.is_deleted()


def test_release_blocks_on_the_pending_outputs_before_deleting() -> None:
    """Every output the period dispatched is ready before a buffer goes."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"node": ("x",)})
    )
    ledger, _ = ledger.with_committed(dispatch="node")
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    registry = registry.with_registered(array=array, artifact="x")
    output = jnp.cumsum(jnp.arange(1024.0))

    release_closed_artifacts(
        ledger=ledger,
        registry=registry,
        artifacts=("x",),
        arrays_by_artifact=frozendict({"x": array}),
        pending_outputs=(output,),
        closing_dispatch="node",
        logger=_logger(),
    )

    assert output.is_fully_replicated
    assert not output.is_deleted()


def test_release_logs_the_artifact_key_and_the_closing_dispatch() -> None:
    """The debug record carries both facts as attributes, not only as text."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"node": ("x",)})
    )
    ledger, _ = ledger.with_committed(dispatch="node")
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    registry = registry.with_registered(array=array, artifact="x")
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # ty: ignore[invalid-assignment]
    logger = _logger()
    logger.addHandler(handler)
    try:
        release_closed_artifacts(
            ledger=ledger,
            registry=registry,
            artifacts=("x",),
            arrays_by_artifact=frozendict({"x": array}),
            pending_outputs=(),
            closing_dispatch="node",
            logger=logger,
        )
    finally:
        logger.removeHandler(handler)

    logged = [
        (r.artifact_key, r.closing_dispatch)  # ty: ignore[missing-attribute]
        for r in records
    ]

    assert logged == [("x", "node")]


def test_replace_leaf_by_identity_swaps_exactly_the_named_leaf() -> None:
    """Only the leaf that is the old object is replaced; equal values stay."""
    old = jnp.zeros(2)
    equal_but_other = jnp.zeros(2)
    tree = frozendict({"a": old, "b": equal_but_other})
    new = jnp.ones(2)

    replaced = replace_leaf_by_identity(tree=tree, old=old, new=new)

    assert (replaced["a"] is new, replaced["b"] is equal_but_other) == (True, True)


def test_replace_leaf_by_identity_refuses_a_leaf_that_is_not_in_the_tree() -> None:
    """A substitution that would change nothing is a caller error."""
    with pytest.raises(ValueError, match="not a leaf"):
        replace_leaf_by_identity(
            tree=frozendict({"a": jnp.zeros(2)}),
            old=jnp.zeros(2),
            new=jnp.ones(2),
        )


def test_a_declared_foreign_buffer_is_reported_as_unproduced() -> None:
    """An array declared through a tree is recognised on its buffer."""
    registry = BufferRegistry()
    array = jnp.arange(4.0)

    registry = registry.with_not_produced(
        tree=frozendict({"grids": frozendict({"wealth": array})})
    )

    assert registry.is_not_produced(array=array)


def test_an_undeclared_buffer_is_reported_as_produced() -> None:
    """A buffer no declaration named belongs to the dispatch that made it."""
    registry = BufferRegistry()
    registry = registry.with_not_produced(
        tree=frozendict({"grids": frozendict({"wealth": jnp.arange(4.0)})})
    )

    assert not registry.is_not_produced(array=jnp.arange(4.0) + 1.0)


def test_a_declared_foreign_buffer_survives_a_closed_key() -> None:
    """A release leaves a buffer no dispatch produced in place."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"node": ("x",)})
    )
    ledger, _ = ledger.with_committed(dispatch="node")
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    registry = registry.with_registered(array=array, artifact="x")
    registry = registry.with_not_produced(tree=(array,))

    release_closed_artifacts(
        ledger=ledger,
        registry=registry,
        artifacts=("x",),
        arrays_by_artifact=frozendict({"x": array}),
        pending_outputs=(),
        closing_dispatch="node",
        logger=_logger(),
    )

    assert not array.is_deleted()


def test_a_kept_buffer_yields_no_release_record() -> None:
    """Keeping a buffer is not a release, so it reports none."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"node": ("x",)})
    )
    ledger, _ = ledger.with_committed(dispatch="node")
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    registry = registry.with_registered(array=array, artifact="x")
    registry = registry.with_not_produced(tree=(array,))

    records = release_closed_artifacts(
        ledger=ledger,
        registry=registry,
        artifacts=("x",),
        arrays_by_artifact=frozendict({"x": array}),
        pending_outputs=(),
        closing_dispatch="node",
        logger=_logger(),
    ).records

    assert records == ()


def test_a_kept_buffer_is_logged_under_its_own_record_attribute() -> None:
    """The debug record of a kept key is distinct from a released one."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"node": ("x",)})
    )
    ledger, _ = ledger.with_committed(dispatch="node")
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    registry = registry.with_registered(array=array, artifact="x")
    registry = registry.with_not_produced(tree=(array,))
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # ty: ignore[invalid-assignment]
    logger = _logger()
    logger.addHandler(handler)
    try:
        release_closed_artifacts(
            ledger=ledger,
            registry=registry,
            artifacts=("x",),
            arrays_by_artifact=frozendict({"x": array}),
            pending_outputs=(),
            closing_dispatch="node",
            logger=logger,
        )
    finally:
        logger.removeHandler(handler)

    logged = [
        (r.kept_artifact_key, r.closing_dispatch)  # ty: ignore[missing-attribute]
        for r in records
        if hasattr(r, "kept_artifact_key")
    ]

    assert logged == [("x", "node")]


def test_an_output_on_an_input_buffer_is_marked_unproduced() -> None:
    """An output the dispatch handed straight through is not its own product."""
    registry = BufferRegistry()
    array = jnp.arange(4.0)

    registry = registry.with_passed_through(
        inputs=(array,), outputs=(jnp.asarray(array),)
    )

    assert registry.is_not_produced(array=array)


def test_a_freshly_computed_output_stays_produced() -> None:
    """An output on its own buffer remains one the dispatch produced."""
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    computed = array + 1.0

    registry = registry.with_passed_through(inputs=(array,), outputs=(computed,))

    assert not registry.is_not_produced(array=computed)


def test_an_input_no_output_reused_stays_releasable() -> None:
    """Declaring a pass-through leaves the dispatch's other inputs alone."""
    registry = BufferRegistry()
    consumed = jnp.arange(4.0)
    passed = jnp.arange(3.0)

    registry = registry.with_passed_through(
        inputs=(consumed, passed), outputs=(jnp.asarray(passed),)
    )

    assert not registry.is_not_produced(array=consumed)


def test_a_same_period_value_handed_on_is_marked_unproduced() -> None:
    """A regime republishing another's value of this period did not produce it."""
    registry = BufferRegistry()
    reference_value = jnp.arange(4.0)
    period_solution = {"reference": reference_value}

    registry = registry.with_passed_through(
        inputs=(frozendict({}), period_solution),
        outputs=(jnp.asarray(reference_value),),
    )

    assert registry.is_not_produced(array=reference_value)


def test_an_unfolded_edge_carried_forward_is_marked_unproduced() -> None:
    """An edge the fold left alone keeps the buffer it already had."""
    registry = BufferRegistry()
    carried = jnp.arange(4.0)
    edges = frozendict({("source", "target"): carried})

    registry = registry.with_passed_through(inputs=(edges,), outputs=(dict(edges),))

    assert registry.is_not_produced(array=carried)


def test_a_declaration_over_two_channels_marks_the_shared_buffer() -> None:
    """A payload retained on one channel protects the array another published."""
    registry = BufferRegistry()
    shared = jnp.arange(4.0)

    registry = registry.with_not_produced(
        tree=frozendict(
            {("regime", "replay-key"): shared, ("regime", "aux-key"): shared}
        )
    )

    assert registry.is_not_produced(array=shared)


def test_declared_shards_names_the_shards_of_a_live_declaration() -> None:
    """The declared set is exactly the shards of the array that declared them."""
    registry = BufferRegistry()
    array = jnp.arange(4.0)

    registry = registry.with_not_produced(tree=(array,))

    assert declared_shards(registry=registry) == shard_identities(array=array)


def test_a_declaration_expires_when_its_array_is_deleted() -> None:
    """A declaration ends with the buffer of the array that made it."""
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    registry = registry.with_not_produced(tree=(array,))

    array.delete()

    assert declared_shards(registry=registry) == frozenset()


def test_a_declaration_expires_when_its_array_is_collected() -> None:
    """A declaration ends when the last reference to its array is gone."""
    registry = BufferRegistry()
    tree = frozendict({"grids": frozendict({"wealth": jnp.arange(4.0)})})
    registry = registry.with_not_produced(tree=tree)

    del tree
    gc.collect()

    assert declared_shards(registry=registry) == frozenset()


def test_a_live_declaration_stays_live_after_a_collection() -> None:
    """A declaration whose array is still held survives a collection."""
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    registry = registry.with_not_produced(
        tree=frozendict({"grids": frozendict({"wealth": array})})
    )

    gc.collect()

    assert registry.is_not_produced(array=array)


def test_a_passed_through_declaration_expires_with_its_arrays() -> None:
    """A pass-through declaration ends once neither side's array is left."""
    registry = BufferRegistry()
    source = jnp.arange(4.0)
    registry = registry.with_passed_through(
        inputs=(source,), outputs=(jax.device_put(source, source.sharding),)
    )

    del source
    gc.collect()

    assert declared_shards(registry=registry) == frozenset()


def test_a_passed_through_declaration_lives_while_its_input_lives() -> None:
    """A buffer an output took from an input stays declared while the input does."""
    registry = BufferRegistry()
    source = jnp.arange(4.0)
    registry = registry.with_passed_through(
        inputs=(source,), outputs=(jax.device_put(source, source.sharding),)
    )

    gc.collect()

    assert declared_shards(registry=registry) == shard_identities(array=source)


def test_a_registration_expires_when_its_array_is_collected() -> None:
    """A key names a buffer only while the array registered under it is alive."""
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    alias = jax.device_put(array, array.sharding)
    registry = registry.with_registered(array=array, artifact="x")

    del array
    gc.collect()

    assert registry.artifacts_sharing(array=alias) == frozenset()


def test_a_registration_stays_live_while_its_array_lives() -> None:
    """A key stays on its buffer while the array registered under it is held."""
    registry = BufferRegistry()
    array = jnp.arange(4.0)
    alias = jax.device_put(array, array.sharding)
    registry = registry.with_registered(array=array, artifact="x")

    gc.collect()

    assert registry.artifacts_sharing(array=alias) == frozenset({"x"})


def _node(*, regime: RegimeName, program: str = "main") -> ScheduledNode:
    return ScheduledNode(period=3, regime=regime, program=program)


def test_units_sharing_a_device_dispatch_in_separate_waves() -> None:
    """Concurrency needs disjoint submeshes; a shared device serializes."""
    waves = plan_period_waves(
        nodes=(_node(regime="a"), _node(regime="b")),
        device_sets=frozendict({"a": frozenset({0, 1}), "b": frozenset({1})}),
    )

    assert [tuple(unit.regime for unit in wave) for wave in waves] == [
        ("a",),
        ("b",),
    ]


def test_the_programs_of_one_kernel_form_one_unit_in_topological_order() -> None:
    """A kernel's internal edge keeps its programs in one dispatch unit."""
    waves = plan_period_waves(
        nodes=(
            _node(regime="a", program="keeper"),
            _node(regime="a", program="sweep"),
        ),
        device_sets=frozendict({"a": frozenset({0})}),
    )

    assert waves == (
        (DispatchUnit(period=3, regime="a", programs=("keeper", "sweep")),),
    )


def test_a_regime_missing_from_device_sets_is_refused_by_name() -> None:
    """A regime with no declared device set is a planning error, not a KeyError."""
    with pytest.raises(ExecutionPlanningError, match="b"):
        plan_period_waves(
            nodes=(_node(regime="a"), _node(regime="b")),
            device_sets=frozendict({"a": frozenset({0})}),
        )


def test_nodes_of_two_periods_are_refused() -> None:
    """A wave plan covers one period; periods stay strictly backward."""
    with pytest.raises(ValueError, match="one period"):
        plan_period_waves(
            nodes=(
                _node(regime="a"),
                ScheduledNode(period=2, regime="b", program="main"),
            ),
            device_sets=frozendict({"a": frozenset({0}), "b": frozenset({1})}),
        )


def test_a_held_array_keeps_the_declaration_it_sits_on_alive() -> None:
    """An array taken as a holder owns every declared shard it occupies."""
    registry = BufferRegistry()
    temporary = jnp.arange(4.0)
    alias = jax.device_put(temporary, temporary.sharding)
    registry = registry.with_not_produced(tree=(temporary,))
    registry = registry.with_holder(array=alias)

    del temporary
    gc.collect()

    assert registry.is_not_produced(array=alias)


def test_a_declaration_drops_the_shards_no_live_array_declares() -> None:
    """Declaring prunes every dead entry, not only the one being queried."""
    registry = BufferRegistry()
    stale = jnp.arange(4.0)
    registry = registry.with_not_produced(tree=(stale,))
    stale.delete()
    fresh = jnp.arange(5.0)

    registry = registry.with_not_produced(tree=(fresh,))

    assert frozenset(registry.unproduced_shards) == shard_identities(array=fresh)


def test_with_not_produced_admits_artifact_keyed_payload_maps() -> None:
    """Retained payloads keyed by regime and artifact key are declared."""
    array = jnp.arange(4.0)
    registry = BufferRegistry()
    registry = registry.with_not_produced(
        tree=(frozendict({("working", ArtifactKey(type_id="example.carry")): array}),)
    )
    assert declared_shards(registry=registry) == frozenset(
        shard_identities(array=array)
    )


def test_a_release_leaves_the_registry_it_was_given_unchanged() -> None:
    """A release returns the registry it leaves behind; the one passed in stays."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"node": ("x",)})
    )
    ledger, _ = ledger.with_committed(dispatch="node")
    array = jnp.arange(4.0)
    given = BufferRegistry().with_registered(array=array, artifact="x")
    index_before = given.keys_by_shard

    outcome = release_closed_artifacts(
        ledger=ledger,
        registry=given,
        artifacts=("x",),
        arrays_by_artifact=frozendict({"x": array}),
        pending_outputs=(),
        closing_dispatch="node",
        logger=_logger(),
    )

    assert (given.keys_by_shard is index_before, outcome.registry.keys_by_shard) == (
        True,
        frozendict(),
    )
    assert array.is_deleted()


def test_a_dead_registration_is_absent_before_the_next_change_prunes_it() -> None:
    """A reader treats an expired entry as absent; the next change drops it."""
    array = jnp.arange(4.0)
    alias = jax.device_put(array, array.sharding)
    registry = BufferRegistry().with_registered(array=array, artifact="x")
    array.delete()

    still_indexed = bool(registry.keys_by_shard)
    sharing = registry.artifacts_sharing(array=jnp.arange(2.0))
    pruned = registry.with_registered(array=jnp.arange(2.0), artifact="y")

    assert (still_indexed, sharing, alias.is_deleted()) == (True, frozenset(), True)
    assert "x" not in {key for keys in pruned.keys_by_shard.values() for key in keys}


def test_a_registry_value_cannot_be_written_into() -> None:
    """Every change is a new value: the fields of a registry cannot be rebound."""
    registry = BufferRegistry()

    with pytest.raises(dataclasses.FrozenInstanceError):
        registry.keys_by_shard = frozendict()  # ty: ignore[invalid-assignment]
