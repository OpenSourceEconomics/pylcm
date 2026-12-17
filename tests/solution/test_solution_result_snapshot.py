"""Single-traversal ownership of caller-visible solution mappings."""

import copy
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Never, Self, cast

import cloudpickle
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from beartype.door import is_bearable

import lcm.solver_api as solver_api_module
from _lcm.engine import StateActionSpace
from _lcm.solution import model_authority as model_authority_module
from _lcm.solution.result_snapshot import (
    capture_exact_mapping,
    snapshot_artifact_authorities,
    snapshot_artifact_store,
    snapshot_artifact_template_declaration,
    snapshot_solution_metadata,
)
from _lcm.typing import (
    ArtifactPayload,
    PeriodToRegimeToSimulationPolicy,
    PeriodToRegimeToVArr,
    PytreeChild,
)
from lcm import ExecutionConfig, LinSpacedGrid, Model
from lcm._solver_api import authority as authority_module
from lcm.exceptions import (
    InvalidSimulationInputError,
)
from lcm.persistence import save_solution
from lcm.solver_api import (
    ArtifactAuthority,
    ArtifactChannel,
    ArtifactDescriptor,
    ArtifactKey,
    ArtifactRef,
    ArtifactStore,
    AxisAuthority,
    AxisRole,
    CategoryDomain,
    LeafAuthority,
    LeafDescriptor,
    LoadState,
    PersistencePolicy,
    ResultRetention,
    SolutionMetadata,
    SolutionResult,
    ValueArraySchema,
    ValueStore,
)
from lcm.typing import FloatND
from tests.test_models.deterministic.regression import (
    RegimeId,
    get_model,
    get_params,
)


class _OneShotMapping[Key, Value](Mapping[Key, Value]):
    """Expose one item stream while refusing independent size/value observations."""

    def __init__(self, entries: Mapping[Key, Value]) -> None:
        self._entries = dict(entries)
        self.traversals = 0

    def __getitem__(self, key: Key) -> Value:
        return self._entries[key]

    def __iter__(self) -> Iterator[Key]:
        self.traversals += 1
        if self.traversals > 1:
            raise RuntimeError("mapping was traversed more than once")
        return iter(self._entries)

    def __len__(self) -> int:
        raise RuntimeError("mapping length was observed independently")

    def values(self) -> Never:
        raise RuntimeError("mapping values were traversed independently")


class _SingleItemMapping[Key, Value](Mapping[Key, Value]):
    """Yield one raw pair without hashing its caller-owned key."""

    def __init__(self, *, key: Key, value: Value) -> None:
        self._key = key
        self._value = value

    def __getitem__(self, key: Key) -> Value:
        if key is not self._key:
            raise KeyError(key)
        return self._value

    def __iter__(self) -> Iterator[Key]:
        return iter((self._key,))

    def __len__(self) -> Never:
        raise RuntimeError("single-item mapping length must not be observed")


class _RaisingPathComponent:
    """Expose any hash/equality use before exact TreePath validation."""

    def __hash__(self) -> Never:
        raise RuntimeError("invalid TreePath component was hashed")

    def __eq__(self, _other: object) -> Never:
        raise RuntimeError("invalid TreePath component was compared")


class _RaisingMapping[Key, Value](_OneShotMapping[Key, Value]):
    """Fail while the sole item stream is being advanced."""

    def __iter__(self) -> Iterator[Key]:
        self.traversals += 1
        raise RuntimeError("mapping item traversal failed")


class _CountingLazyEntry(solver_api_module._LazyEntry):
    """Record any payload materialization past structural preflight."""

    def __init__(self, value: ArtifactPayload) -> None:
        self.value = value
        self.materialization_count = 0

    @property
    def load_state(self) -> LoadState:
        return LoadState.UNLOADED

    def materialize(
        self, *, template: ArtifactPayload | None = None
    ) -> ArtifactPayload:
        del template
        self.materialization_count += 1
        return self.value


class _DeletingLazyEntry(solver_api_module._LazyEntry):
    """Delete retained arrays when materialized to exercise cross-entry isolation."""

    def __init__(self, *, targets: tuple[jax.Array, ...], value: jax.Array) -> None:
        self.targets = targets
        self.value = value
        self.materialization_count = 0

    @property
    def load_state(self) -> LoadState:
        return LoadState.UNLOADED

    def materialize(
        self, *, template: ArtifactPayload | None = None
    ) -> ArtifactPayload:
        del template
        self.materialization_count += 1
        for target in self.targets:
            target.delete()
        return self.value


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _CountingTree[Value]:
    """Frozen test PyTree whose flatten callback records every invocation."""

    value: Value
    flatten_count: ClassVar[int] = 0
    unflatten_count: ClassVar[int] = 0

    def tree_flatten(self) -> tuple[tuple[Value], None]:
        """Expose one numerical leaf and count this callback."""
        type(self).flatten_count += 1
        return (self.value,), None

    # keyword-only-exempt: library-callback=jax.tree_util.register_pytree_node
    @classmethod
    def tree_unflatten(
        cls,
        _metadata: None,
        children: tuple[Value],
    ) -> _CountingTree[Value]:
        """Rebuild the test tree from its sole numerical leaf."""
        cls.unflatten_count += 1
        return cls(children[0])


@dataclass(frozen=True)
class _PlanBox[Value]:
    """Nested callback result used to witness repeated-container aliasing."""

    value: Value


@dataclass(frozen=True)
class _TrustedStaticPlanBox[Value]:
    """Identity-registered test record for inert callback metadata."""

    value: Value


solver_api_module._register_artifact_static_metadata_dataclass(
    cls=_TrustedStaticPlanBox,
    field_names=("value",),
)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _SharedInertTupleTree[Value]:
    """Custom tree whose callback reuses one immutable metadata tuple."""

    value: Value
    left_names: tuple[str, ...]
    right_names: tuple[str, ...]
    flatten_count: ClassVar[int] = 0
    unflatten_count: ClassVar[int] = 0

    def tree_flatten(self) -> tuple[tuple[Value], None]:
        type(self).flatten_count += 1
        return (self.value,), None

    # keyword-only-exempt: library-callback=jax.tree_util.register_pytree_node
    @classmethod
    def tree_unflatten(
        cls,
        _metadata: None,
        children: tuple[Value],
    ) -> _SharedInertTupleTree[Value]:
        cls.unflatten_count += 1
        shared = ("illiquid",)
        return cls(children[0], shared, shared)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _SharedTrustedStaticTree[Value]:
    """Custom tree whose callback reuses one trusted static record."""

    value: Value
    left: _TrustedStaticPlanBox[tuple[str]]
    right: _TrustedStaticPlanBox[tuple[str]]
    flatten_count: ClassVar[int] = 0
    unflatten_count: ClassVar[int] = 0

    def tree_flatten(self) -> tuple[tuple[Value], None]:
        type(self).flatten_count += 1
        return (self.value,), None

    # keyword-only-exempt: library-callback=jax.tree_util.register_pytree_node
    @classmethod
    def tree_unflatten(
        cls,
        _metadata: None,
        children: tuple[Value],
    ) -> _SharedTrustedStaticTree[Value]:
        cls.unflatten_count += 1
        shared = _TrustedStaticPlanBox(("illiquid",))
        return cls(children[0], shared, shared)


type _PlanChild = (
    PytreeChild
    | _PlanBox[_PlanChild]
    | _TrustedStaticPlanBox[_PlanChild]
    | tuple[_PlanChild]
)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _AdversarialPlanTree:
    """Two-leaf PyTree whose unflatten behavior selects an attack class."""

    left: _PlanChild
    right: _PlanChild
    mode: ClassVar[str] = "normal"
    flatten_count: ClassVar[int] = 0
    unflatten_count: ClassVar[int] = 0
    singleton: ClassVar[_AdversarialPlanTree | None] = None

    def tree_flatten(self) -> tuple[tuple[_PlanChild, _PlanChild], None]:
        type(self).flatten_count += 1
        return (self.left, self.right), None

    # keyword-only-exempt: library-callback=jax.tree_util.register_pytree_node
    @classmethod
    def tree_unflatten(
        cls,
        _metadata: None,
        children: tuple[_PlanChild, _PlanChild],
    ) -> _AdversarialPlanTree:
        cls.unflatten_count += 1
        if cls.mode == "singleton":
            if cls.singleton is None:
                cls.singleton = cls(0.0, 1.0)
            return cls.singleton
        if cls.mode == "drop":
            return cls(children[0], 0.0)
        if cls.mode == "duplicate":
            return cls(children[0], children[0])
        if cls.mode == "transform":
            return cls(0.0, children[1])
        if cls.mode in {"alias", "tuple_alias", "trusted_alias"}:
            if cls.mode == "alias":
                shared = _PlanBox(children[0])
            elif cls.mode == "tuple_alias":
                shared = (children[0],)
            else:
                shared = _TrustedStaticPlanBox(children[0])
            return cls(shared, shared)
        return cls(children[0], children[1])


@jax.tree_util.register_pytree_node_class
class _NonEmptyTupleSubclass[Value](tuple[Value]):
    """A tuple subclass remains unsupported even when it has numerical leaves."""

    __slots__ = ()

    flatten_count: ClassVar[int] = 0
    unflatten_count: ClassVar[int] = 0

    def __new__(cls, value: Value) -> Self:
        return tuple.__new__(cls, (value,))

    def tree_flatten(self) -> tuple[tuple[Value], None]:
        type(self).flatten_count += 1
        return (self[0],), None

    # keyword-only-exempt: library-callback=jax.tree_util.register_pytree_node
    @classmethod
    def tree_unflatten(
        cls,
        _metadata: None,
        children: tuple[Value],
    ) -> _NonEmptyTupleSubclass[Value]:
        cls.unflatten_count += 1
        return cls(children[0])


@dataclass(frozen=True)
class _FakeMarkerDonor[Value]:
    """Source of genuine dataclass marker objects for a forged class."""

    value: Value


@jax.tree_util.register_pytree_node_class
class _FakeMarkerTree[Value]:
    """Mutable marker copy with hidden storage outside its declared field set."""

    __dataclass_fields__ = _FakeMarkerDonor.__dataclass_fields__
    __dataclass_params__ = _FakeMarkerDonor.__dataclass_params__
    flatten_count: ClassVar[int] = 0
    unflatten_count: ClassVar[int] = 0

    def __init__(self, value: Value) -> None:
        self.value = value
        self.hidden = []

    def tree_flatten(self) -> tuple[tuple[Value], None]:
        type(self).flatten_count += 1
        return (self.value,), None

    # keyword-only-exempt: library-callback=jax.tree_util.register_pytree_node
    @classmethod
    def tree_unflatten(
        cls,
        _metadata: None,
        children: tuple[Value],
    ) -> _FakeMarkerTree[Value]:
        cls.unflatten_count += 1
        return cls(children[0])


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _ReentrantTree[Value]:
    """Template whose sole flatten attempts nested authority initialization."""

    value: Value
    target: ClassVar[ArtifactAuthority | None] = None
    flatten_count: ClassVar[int] = 0
    reentry_error: ClassVar[BaseException | None] = None

    def tree_flatten(self) -> tuple[tuple[Value], None]:
        cls = type(self)
        cls.flatten_count += 1
        if cls.target is not None:
            try:
                cls.target.__post_init__()
            except BaseException as error:  # noqa: BLE001
                cls.reentry_error = error
        return (self.value,), None

    # keyword-only-exempt: library-callback=jax.tree_util.register_pytree_node
    @classmethod
    def tree_unflatten(
        cls,
        _metadata: None,
        children: tuple[Value],
    ) -> _ReentrantTree[Value]:
        return cls(children[0])


def _custom_tree_authority(
    *,
    template: ArtifactPayload,
    runtime_type: type[ArtifactPayload],
    leaf_count: int,
) -> ArtifactAuthority:
    """Declare one scalar-leaf custom tree for plan-contract regressions."""
    leaf_authorities = tuple(
        LeafAuthority(
            path=(f"flattened:{index}",),
            runtime_type=jax.Array,
            shape=(),
            dtype="float32",
            axis_names=(),
        )
        for index in range(leaf_count)
    )
    descriptor = ArtifactDescriptor(
        key=ArtifactKey(type_id=f"tests.plan.{runtime_type.__name__}"),
        channel=ArtifactChannel.AUXILIARY,
        persistence=PersistencePolicy.NOT_PERSISTED,
        payload_type_id=f"tests.{runtime_type.__name__}",
        leaf_descriptors=tuple(leaf.descriptor for leaf in leaf_authorities),
    )
    return ArtifactAuthority(
        descriptor=descriptor,
        payload_runtime_type=runtime_type,
        template=template,
        container_runtime_types=frozendict({(): runtime_type}),
        leaves=frozendict({leaf.path: leaf for leaf in leaf_authorities}),
    )


def _counting_tree_authority(*, value: float = 0.0) -> ArtifactAuthority:
    """Declare one scalar custom PyTree authority for cache-boundary tests."""
    leaf_path = ("flattened:0",)
    leaf = LeafAuthority(
        path=leaf_path,
        runtime_type=jax.Array,
        shape=(),
        dtype="float32",
        axis_names=(),
    )
    descriptor = ArtifactDescriptor(
        key=ArtifactKey(type_id="tests.counting-tree"),
        channel=ArtifactChannel.AUXILIARY,
        persistence=PersistencePolicy.NOT_PERSISTED,
        payload_type_id="tests.CountingTree",
        leaf_descriptors=(leaf.descriptor,),
    )
    return ArtifactAuthority(
        descriptor=descriptor,
        payload_runtime_type=_CountingTree,
        template=_CountingTree(jnp.asarray(value, dtype=jnp.float32)),
        container_runtime_types=frozendict({(): _CountingTree}),
        leaves=frozendict({leaf_path: leaf}),
    )


def _tuple_tree_authority(
    *, template: tuple[ArtifactPayload, ...]
) -> ArtifactAuthority:
    """Declare a tuple with one scalar leaf and optional zero-leaf children."""
    leaf_path = ("sequence:0",)
    leaf = LeafAuthority(
        path=leaf_path,
        runtime_type=jax.Array,
        shape=(),
        dtype="float32",
        axis_names=(),
    )
    descriptor = ArtifactDescriptor(
        key=ArtifactKey(type_id="tests.tuple-tree"),
        channel=ArtifactChannel.AUXILIARY,
        persistence=PersistencePolicy.NOT_PERSISTED,
        payload_type_id="builtins.tuple",
        leaf_descriptors=(leaf.descriptor,),
    )
    return ArtifactAuthority(
        descriptor=descriptor,
        payload_runtime_type=tuple,
        template=template,
        container_runtime_types=frozendict({(): tuple}),
        leaves=frozendict({leaf_path: leaf}),
    )


def _array_authority(*, value: float = 0.0) -> ArtifactAuthority:
    """Declare one bare scalar JAX array authority."""
    leaf = LeafAuthority(
        path=(),
        runtime_type=jax.Array,
        shape=(),
        dtype="float32",
        axis_names=(),
    )
    descriptor = ArtifactDescriptor(
        key=ArtifactKey(type_id="tests.root-array"),
        channel=ArtifactChannel.AUXILIARY,
        persistence=PersistencePolicy.NOT_PERSISTED,
        payload_type_id="jax.Array",
        leaf_descriptors=(leaf.descriptor,),
    )
    return ArtifactAuthority(
        descriptor=descriptor,
        payload_runtime_type=jax.Array,
        template=jnp.asarray(value, dtype=jnp.float32),
        leaves=frozendict({(): leaf}),
    )


def _minimal_metadata() -> SolutionMetadata:
    return SolutionMetadata(
        retention=ResultRetention.VALUES,
        n_steps=1,
        regime_names=("working",),
        solver_types=frozendict({"working": "example.GridSearch"}),
        model_instance_id="model-1",
        params_fingerprint="0" * 64,
        value_schemas=frozendict(
            {
                (0, "working"): ValueArraySchema(
                    shape=(1,),
                    dtype="float32",
                    axis_names=("wealth",),
                )
            }
        ),
    )


def _minimal_lazy_result() -> tuple[SolutionResult, _CountingLazyEntry]:
    lazy = _CountingLazyEntry(jnp.asarray([1.0], dtype=jnp.float32))
    result = SolutionResult(
        values=ValueStore(frozendict({(0, "working"): lazy})),
        metadata=_minimal_metadata(),
    )
    return result, lazy


def _replace_first_value_with_counter(
    solution: SolutionResult,
) -> tuple[SolutionResult, _CountingLazyEntry]:
    values = cast("ValueStore", solution.values)
    entries = dict(values._entries)
    coordinate = next(iter(entries))
    lazy = _CountingLazyEntry(values[coordinate[0]][coordinate[1]])
    entries[coordinate] = lazy
    return replace(solution, values=ValueStore(frozendict(entries))), lazy


def test_metadata_snapshot_refuses_a_mapping_that_is_no_frozendict() -> None:
    """A mapping of another class is refused before it is traversed."""
    metadata = _minimal_metadata()
    backing = _OneShotMapping({"working": "example.GridSearch"})
    object.__setattr__(metadata, "solver_types", backing)

    with pytest.raises(TypeError, match="immutable exact mapping"):
        snapshot_solution_metadata(metadata)

    assert backing.traversals == 0


def test_period_table_checks_do_not_load_values() -> None:
    result, lazy = _minimal_lazy_result()
    store = cast("ValueStore", result.values)
    assert is_bearable(store, PeriodToRegimeToVArr)
    assert not is_bearable(store, PeriodToRegimeToSimulationPolicy)
    row = store[0]
    assert lazy.materialization_count == 0
    np.testing.assert_array_equal(row["working"], lazy.value)
    assert lazy.materialization_count == 1


def test_period_tables_require_immutable_rows() -> None:
    """The result constructor checks every row, including empty ones."""
    table = frozendict({0: frozendict({"working": jnp.ones(1)}), 1: {}})
    with pytest.raises(TypeError, match="step 1 must map to a frozendict"):
        SolutionResult(
            values=cast("frozendict[int, frozendict[str, FloatND]]", table),
            metadata=_minimal_metadata(),
        )


def test_result_envelope_is_snapshotted_without_loading() -> None:
    result, lazy = _minimal_lazy_result()
    object.__setattr__(
        result.metadata,
        "solver_types",
        frozendict({"working": "example.GridSearch"}),
    )
    values = cast("ValueStore", result.values)
    object.__setattr__(values, "_entries", frozendict({(0, "working"): lazy}))

    copied = Model._snapshot_solution_envelope(solution=result, entry_allocations=None)[
        0
    ]

    assert copied.metadata.solver_types == {"working": "example.GridSearch"}
    assert lazy.materialization_count == 0


def test_descriptor_and_authority_use_frozen_mappings_without_flattening_again() -> (
    None
):
    key = ArtifactKey(type_id="example.payload")
    ref = ArtifactRef(step=0, regime="working", key=key)
    domain = CategoryDomain(labels=("no", "yes"), codes=(0, 1), ordered=False)
    leaf_path = ("flattened:0",)
    leaf_descriptor = LeafDescriptor(
        path=leaf_path,
        shape=(),
        dtype="float32",
        axis_names=(),
    )
    leaf_authority = LeafAuthority(
        path=leaf_path,
        runtime_type=jax.Array,
        shape=(),
        dtype="float32",
        axis_names=(),
    )
    descriptor_categories = frozendict({"status": domain})
    descriptor = ArtifactDescriptor(
        key=key,
        channel=ArtifactChannel.AUXILIARY,
        persistence=PersistencePolicy.NOT_PERSISTED,
        payload_type_id="example.CountingTree",
        leaf_descriptors=(leaf_descriptor,),
        state_roles=("status",),
        categorical_domains=descriptor_categories,
    )
    containers: frozendict[tuple[str, ...], type[ArtifactPayload]] = frozendict(
        {(): _CountingTree}
    )
    leaves: frozendict[tuple[str, ...], LeafAuthority] = frozendict(
        {leaf_path: leaf_authority}
    )
    authority_categories = frozendict({"status": domain})
    authority = ArtifactAuthority(
        descriptor=descriptor,
        payload_runtime_type=_CountingTree,
        template=_CountingTree(jnp.asarray(1.0, dtype=jnp.float32)),
        container_runtime_types=containers,
        leaves=leaves,
        state_roles=("status",),
        categorical_domains=authority_categories,
    )
    outer = frozendict({ref: authority})
    _CountingTree.flatten_count = 0

    copied = snapshot_artifact_authorities(authorities=outer, array_copier=None)[0]

    assert copied[ref].descriptor.categorical_domains == {"status": domain}
    assert _CountingTree.flatten_count == 0


@pytest.mark.parametrize("spoof_location", ["mapping_key", "leaf_path"])
def test_authority_tree_paths_are_validated_before_hashing(
    spoof_location: str,
) -> None:
    """Caller objects cannot execute hash/equality before exact path validation."""
    leaf_path = ("flattened:0",)
    leaf_descriptor = LeafDescriptor(
        path=leaf_path,
        shape=(),
        dtype="float32",
        axis_names=(),
    )
    leaf_authority = LeafAuthority(
        path=leaf_path,
        runtime_type=jax.Array,
        shape=(),
        dtype="float32",
        axis_names=(),
    )
    invalid_component = _RaisingPathComponent()
    mapping_path: tuple[str, ...] | tuple[_RaisingPathComponent] = leaf_path
    if spoof_location == "mapping_key":
        mapping_path = (invalid_component,)
    else:
        object.__setattr__(leaf_authority, "path", (invalid_component,))

    if spoof_location == "mapping_key":
        # Reject the foreign container before it can hash its invalid key.
        leaves = cast(
            "frozendict[tuple[str, ...], LeafAuthority]",
            _SingleItemMapping(key=mapping_path, value=leaf_authority),
        )
        expected = "frozendict"
    else:
        leaves = frozendict[tuple[str, ...], LeafAuthority]({leaf_path: leaf_authority})
        expected = "TreePath"
    with pytest.raises(TypeError, match=expected):
        ArtifactAuthority(
            descriptor=ArtifactDescriptor(
                key=ArtifactKey(type_id="example.prehash"),
                channel=ArtifactChannel.AUXILIARY,
                persistence=PersistencePolicy.NOT_PERSISTED,
                payload_type_id="example.CountingTree",
                leaf_descriptors=(leaf_descriptor,),
            ),
            payload_runtime_type=_CountingTree,
            template=_CountingTree(jnp.asarray(1.0, dtype=jnp.float32)),
            leaves=leaves,
        )


def test_public_and_engine_authorities_observe_each_template_exactly_once() -> None:
    """Declaration, model binding, and envelope copying share one observation."""
    _CountingTree.flatten_count = 0
    public = _counting_tree_authority()
    assert _CountingTree.flatten_count == 1

    _CountingTree.flatten_count = 0
    engine = model_authority_module._authority_from_template(
        key=ArtifactKey(type_id="tests.engine-counting-tree"),
        channel=ArtifactChannel.AUXILIARY,
        persistence=PersistencePolicy.NOT_PERSISTED,
        payload_runtime_type=_CountingTree,
        template=_CountingTree(jnp.asarray(0.0, dtype=jnp.float32)),
        applicable=True,
        required=False,
        array_copier=None,
    )[0]
    assert _CountingTree.flatten_count == 1

    model = get_model(
        n_periods=2,
        wealth_grid=LinSpacedGrid(start=1, stop=3, n_points=3),
        consumption_grid=LinSpacedGrid(start=1, stop=3, n_points=3),
    )
    regime = next(iter(model._regimes.values()))
    state_action_space = StateActionSpace(
        states=frozendict({}),
        discrete_actions=frozendict({}),
        continuous_actions=frozendict({}),
        state_and_discrete_action_names=(),
    )
    bound = model_authority_module._bind_model_owned_artifact_facts(
        authority=engine,
        regime=regime,
        state_action_space=state_action_space,
        array_copier=None,
    )[0]
    assert _CountingTree.flatten_count == 1

    public_ref = ArtifactRef(
        step=0,
        regime="working",
        key=public.descriptor.key,
    )
    copied = snapshot_artifact_authorities(
        authorities=frozendict({public_ref: public}), array_copier=None
    )[0]
    assert copied[public_ref].template is not public.template
    assert (
        snapshot_artifact_template_declaration(authority=bound, array_copier=None)[0]
        is not None
    )
    assert _CountingTree.flatten_count == 1


def test_authority_cache_forgery_cannot_replace_reconstruction_semantics() -> None:
    """Coherent exposed-field replacement cannot replace the private binding."""
    _CountingTree.flatten_count = 0
    authority = _counting_tree_authority(value=1.0)
    declaration = snapshot_artifact_template_declaration(
        authority=authority, array_copier=None
    )[0]
    assert declaration is not None
    forged_template = _CountingTree(jnp.asarray(99.0, dtype=jnp.float32))
    forged_snapshot = solver_api_module._CanonicalArtifactTemplate(
        payload=forged_template,
        tree=declaration.tree,
        leaf_paths=declaration.leaf_paths,
        leaves=(jnp.asarray(99.0, dtype=jnp.float32),),
        construction_plan=declaration.construction_plan,
    )
    object.__setattr__(authority, "template", forged_template)
    object.__setattr__(authority, "_template_snapshot", forged_snapshot)
    _CountingTree.flatten_count = 0

    with pytest.raises(TypeError, match="reconstruction fields differ"):
        snapshot_artifact_template_declaration(authority=authority, array_copier=None)[
            0
        ]

    assert _CountingTree.flatten_count == 0


def test_detached_template_snapshot_mutation_does_not_touch_binding() -> None:
    """The cache accessor never returns the registry's own declaration object."""
    authority = _counting_tree_authority(value=2.0)
    first = snapshot_artifact_template_declaration(
        authority=authority, array_copier=None
    )[0]
    assert first is not None
    object.__setattr__(first, "leaf_paths", (("forged",),))

    second = snapshot_artifact_template_declaration(
        authority=authority, array_copier=None
    )[0]

    assert second is not None
    assert second is not first
    assert second.leaf_paths == (("flattened:0",),)


def test_copied_authority_identity_has_no_template_binding() -> None:
    """A generic object copy cannot inherit private reconstruction authority."""
    authority = _counting_tree_authority()
    _CountingTree.flatten_count = 0
    copied = copy.copy(authority)
    assert copied is not authority

    with pytest.raises(TypeError, match="no identity-bound template"):
        snapshot_artifact_template_declaration(authority=copied, array_copier=None)[0]

    assert _CountingTree.flatten_count == 0


def test_deepcopied_authority_identity_has_no_template_binding() -> None:
    """A detached generic deep copy also receives no reconstruction authority."""
    authority = _counting_tree_authority(value=2.0)
    _CountingTree.flatten_count = 0
    _CountingTree.unflatten_count = 0

    copied = copy.deepcopy(authority)

    assert copied is not authority
    assert copied.template is not authority.template
    with pytest.raises(TypeError, match="no identity-bound template"):
        snapshot_artifact_template_declaration(authority=copied, array_copier=None)[0]
    assert _CountingTree.flatten_count == 0
    assert _CountingTree.unflatten_count == 0


def test_pickled_authority_rebinds_without_template_callbacks() -> None:
    """Trusted Python transport rebinds the sealed callback-free declaration."""
    _CountingTree.flatten_count = 0
    _CountingTree.unflatten_count = 0
    authority = _counting_tree_authority(value=3.0)
    declaration_counts = (
        _CountingTree.flatten_count,
        _CountingTree.unflatten_count,
    )

    restored = cloudpickle.loads(cloudpickle.dumps(authority))
    declaration = snapshot_artifact_template_declaration(
        authority=restored, array_copier=None
    )[0]

    assert declaration is not None
    payload = cast("_CountingTree", declaration.payload)
    assert float(cast("jax.Array", payload.value)) == pytest.approx(3.0)
    assert (
        _CountingTree.flatten_count,
        _CountingTree.unflatten_count,
    ) == declaration_counts


def test_authority_post_init_reentry_fails_before_mapping_or_template_callback() -> (
    None
):
    """A live identity cannot reseal hostile replacement fields."""
    authority = _counting_tree_authority()
    hostile = _RaisingMapping({(): _CountingTree})
    object.__setattr__(
        authority,
        "container_runtime_types",
        hostile,
    )
    _CountingTree.flatten_count = 0

    with pytest.raises(TypeError, match="write-once"):
        authority.__post_init__()

    assert hostile.traversals == 0
    assert _CountingTree.flatten_count == 0


def test_safe_nested_zero_leaf_nodes_roundtrip_without_public_container_entries() -> (
    None
):
    """Exact tuple and None nodes are owned while numerical paths stay unchanged."""
    supplied = (jnp.asarray(3.0, dtype=jnp.float32), (), (None, ()))
    authority = _tuple_tree_authority(template=supplied)

    canonical = solver_api_module._canonicalize_artifact_payload(
        payload=supplied, authority=authority, array_copier=None
    )[0]

    assert type(canonical) is tuple
    assert canonical[1:] == ((), (None, ()))
    assert authority.container_runtime_types == {(): tuple}
    assert tuple(authority.leaves) == (("sequence:0",),)


@pytest.mark.parametrize(
    ("zero_node", "path_pattern", "type_name"),
    [
        ([], r"pytree-child:1", "list"),
        (((), []), r"pytree-child:1.*pytree-child:1", "list"),
    ],
)
def test_mutable_zero_leaf_nodes_are_rejected_at_unique_structural_paths(
    *,
    zero_node: ArtifactPayload,
    path_pattern: str,
    type_name: str,
) -> None:
    """Every hidden mutable zero-node is named and rejected before unflatten."""
    template = (jnp.asarray(1.0, dtype=jnp.float32), zero_node)

    with pytest.raises(
        TypeError,
        match=rf"{path_pattern}.*{type_name}",
    ):
        _tuple_tree_authority(template=template)


@pytest.mark.parametrize("key", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_mapping_tree_path_keys_are_rejected(*, key: float) -> None:
    """Nonfinite mapping keys cannot collapse distinct paths to one spelling."""
    with pytest.raises(ValueError, match="must be finite"):
        solver_api_module._normalize_jax_tree_path((jax.tree_util.DictKey(key),))


def test_whole_payload_zero_leaf_nodes_have_intentional_boundary_semantics() -> None:
    """Empty tuple is not an artifact; None remains the no-template sentinel."""
    for payload in ((), None):
        with_paths, tree = jax.tree_util.tree_flatten_with_path(payload)
        paths = tuple(
            solver_api_module._normalize_jax_tree_path(path)
            for path, _leaf in with_paths
        )
        assert (
            solver_api_module._container_types_from_tree(
                tree=tree,
                leaf_paths=paths,
            )
            == {}
        )

    descriptor = ArtifactDescriptor(
        key=ArtifactKey(type_id="tests.empty-tuple"),
        channel=ArtifactChannel.AUXILIARY,
        persistence=PersistencePolicy.NOT_PERSISTED,
        payload_type_id="builtins.tuple",
    )
    with pytest.raises(TypeError, match=r"non-array artifact payload.*root container"):
        ArtifactAuthority(
            descriptor=descriptor,
            payload_runtime_type=tuple,
            template=(),
        )


def test_container_types_from_tree_returns_a_read_only_mapping() -> None:
    """The container classes derived from a PyTree come back read-only."""
    with_paths, tree = jax.tree_util.tree_flatten_with_path((jnp.zeros(2), jnp.ones(3)))
    paths = tuple(
        solver_api_module._normalize_jax_tree_path(path) for path, _leaf in with_paths
    )

    containers = solver_api_module._container_types_from_tree(
        tree=tree, leaf_paths=paths
    )

    assert (type(containers), dict(containers)) == (frozendict, {(): tuple})


def test_template_snapshot_returns_read_only_container_types() -> None:
    """Observing a template once yields its container classes read-only."""
    _snapshot, containers = solver_api_module._snapshot_artifact_template_once(
        template=(jnp.zeros(2),), payload_runtime_type=tuple, array_copier=None
    )[:2]

    assert (type(containers), dict(containers)) == (frozendict, {(): tuple})


@dataclass(frozen=True, slots=True)
class _SlottedRecord:
    values: jax.Array


def test_frozen_dataclass_layout_returns_read_only_slot_descriptors() -> None:
    """A closed dataclass record's slot descriptors come back read-only."""
    layout = authority_module._frozen_dataclass_layout(_SlottedRecord)
    slot_descriptors = None if layout is None else layout[3]

    assert type(slot_descriptors) is frozendict


def test_root_array_authority_owns_public_private_and_fresh_buffers() -> None:
    """Deleting one exposed root array cannot poison the private declaration."""
    authority = _array_authority(value=4.0)
    public = cast("jax.Array", authority.template)
    first = snapshot_artifact_template_declaration(
        authority=authority, array_copier=None
    )[0]
    assert first is not None
    assert first.payload is not public
    first_array = cast("jax.Array", first.payload)
    first_array.delete()

    second = snapshot_artifact_template_declaration(
        authority=authority, array_copier=None
    )[0]

    assert second is not None
    second_array = cast("jax.Array", second.payload)
    assert second_array is not public
    assert second_array is not first_array
    assert float(second_array) == pytest.approx(4.0)

    public.delete()
    with pytest.raises(TypeError, match=r"deleted|differs from its binding"):
        snapshot_artifact_template_declaration(authority=authority, array_copier=None)[
            0
        ]


def test_owned_artifact_store_returns_fresh_callback_free_graphs() -> None:
    """Direct public reads never expose retained containers or array buffers."""
    _CountingTree.flatten_count = 0
    _CountingTree.unflatten_count = 0
    authority = _counting_tree_authority(value=5.0)
    ref = ArtifactRef(step=0, regime="working", key=authority.descriptor.key)
    store = snapshot_artifact_store(
        store=ArtifactStore(
            frozendict({ref: _CountingTree(jnp.asarray(5.0, dtype=jnp.float32))})
        ),
        authorities=frozendict({ref: authority}),
        array_copier=None,
    )[0]
    declaration_counts = (
        _CountingTree.flatten_count,
        _CountingTree.unflatten_count,
    )

    first = cast("_CountingTree", store[ref])
    second = cast("_CountingTree", store[ref])

    assert first is not second
    assert first.value is not second.value
    first_leaf = cast("jax.Array", first.value)
    first_leaf.delete()
    object.__setattr__(first, "value", jnp.asarray(99.0, dtype=jnp.float32))
    third = cast("_CountingTree", store[ref])
    assert float(cast("jax.Array", third.value)) == pytest.approx(5.0)
    assert (
        _CountingTree.flatten_count,
        _CountingTree.unflatten_count,
    ) == declaration_counts


def test_nested_public_template_mutation_is_detected_without_callbacks() -> None:
    """Direct field replacement cannot alter the registry's reconstruction plan."""
    _CountingTree.flatten_count = 0
    _CountingTree.unflatten_count = 0
    authority = _counting_tree_authority(value=6.0)
    declaration_counts = (
        _CountingTree.flatten_count,
        _CountingTree.unflatten_count,
    )
    public = cast("_CountingTree", authority.template)
    object.__setattr__(public, "value", jnp.asarray(7.0, dtype=jnp.float32))

    with pytest.raises(TypeError, match="numerical fields differ"):
        snapshot_artifact_template_declaration(authority=authority, array_copier=None)[
            0
        ]

    assert (
        _CountingTree.flatten_count,
        _CountingTree.unflatten_count,
    ) == declaration_counts


@pytest.mark.parametrize(
    "mode",
    [
        "singleton",
        "drop",
        "duplicate",
        "transform",
        "alias",
        "tuple_alias",
        "trusted_alias",
    ],
)
def test_unflatten_plan_rejects_every_leaf_fidelity_attack(*, mode: str) -> None:
    """One token observation rejects shared, dropped, duplicated, or aliased state."""
    _AdversarialPlanTree.mode = mode
    _AdversarialPlanTree.flatten_count = 0
    _AdversarialPlanTree.unflatten_count = 0
    _AdversarialPlanTree.singleton = None
    template = _AdversarialPlanTree(
        jnp.asarray(1.0, dtype=jnp.float32),
        jnp.asarray(2.0, dtype=jnp.float32),
    )

    with pytest.raises(TypeError, match=r"leaf token|alias"):
        _custom_tree_authority(
            template=template,
            runtime_type=_AdversarialPlanTree,
            leaf_count=2,
        )

    assert _AdversarialPlanTree.flatten_count == 1
    assert _AdversarialPlanTree.unflatten_count == 1


def test_unflatten_plan_owns_repeated_inert_metadata_without_aliasing() -> None:
    """Repeated token-free metadata is copied, not treated as a dynamic alias."""
    _SharedInertTupleTree.flatten_count = 0
    _SharedInertTupleTree.unflatten_count = 0
    template = _SharedInertTupleTree(
        jnp.asarray(1.0, dtype=jnp.float32),
        ("illiquid",),
        ("illiquid",),
    )

    authority = _custom_tree_authority(
        template=template,
        runtime_type=_SharedInertTupleTree,
        leaf_count=1,
    )
    first_declaration = snapshot_artifact_template_declaration(
        authority=authority, array_copier=None
    )[0]
    second_declaration = snapshot_artifact_template_declaration(
        authority=authority, array_copier=None
    )[0]
    assert first_declaration is not None
    assert second_declaration is not None
    first = cast("_SharedInertTupleTree", first_declaration.payload)
    second = cast("_SharedInertTupleTree", second_declaration.payload)

    assert first.left_names == ("illiquid",)
    assert first.right_names == ("illiquid",)
    assert first.left_names is not first.right_names
    assert first.left_names is not template.left_names
    assert first.left_names is not second.left_names
    assert _SharedInertTupleTree.flatten_count == 1
    assert _SharedInertTupleTree.unflatten_count == 1


def test_unflatten_plan_owns_repeated_trusted_static_metadata() -> None:
    """Repeated registered static records and their fields are copied independently."""
    _SharedTrustedStaticTree.flatten_count = 0
    _SharedTrustedStaticTree.unflatten_count = 0
    template = _SharedTrustedStaticTree(
        jnp.asarray(1.0, dtype=jnp.float32),
        _TrustedStaticPlanBox(("illiquid",)),
        _TrustedStaticPlanBox(("illiquid",)),
    )

    authority = _custom_tree_authority(
        template=template,
        runtime_type=_SharedTrustedStaticTree,
        leaf_count=1,
    )
    first_declaration = snapshot_artifact_template_declaration(
        authority=authority, array_copier=None
    )[0]
    second_declaration = snapshot_artifact_template_declaration(
        authority=authority, array_copier=None
    )[0]
    assert first_declaration is not None
    assert second_declaration is not None
    first = cast("_SharedTrustedStaticTree", first_declaration.payload)
    second = cast("_SharedTrustedStaticTree", second_declaration.payload)

    assert first.left.value == ("illiquid",)
    assert first.right.value == ("illiquid",)
    assert first.left is not first.right
    assert first.left.value is not first.right.value
    assert first.left is not template.left
    assert first.left is not second.left
    assert _SharedTrustedStaticTree.flatten_count == 1
    assert _SharedTrustedStaticTree.unflatten_count == 1


def test_nonempty_tuple_subclass_is_rejected_before_unflatten() -> None:
    """Tuple safety is exact-class, including for nodes with numerical children."""
    _NonEmptyTupleSubclass.flatten_count = 0
    _NonEmptyTupleSubclass.unflatten_count = 0

    with pytest.raises(TypeError, match=r"exact tuple|closed dataclass"):
        _custom_tree_authority(
            template=_NonEmptyTupleSubclass(jnp.asarray(1.0, dtype=jnp.float32)),
            runtime_type=_NonEmptyTupleSubclass,
            leaf_count=1,
        )

    assert _NonEmptyTupleSubclass.flatten_count == 1
    assert _NonEmptyTupleSubclass.unflatten_count == 0


def test_forged_dataclass_markers_cannot_hide_mutable_instance_state() -> None:
    """Copied dataclass markers do not authorize undeclared callback storage."""
    _FakeMarkerTree.flatten_count = 0
    _FakeMarkerTree.unflatten_count = 0

    with pytest.raises(TypeError, match="hidden instance dictionary state"):
        _custom_tree_authority(
            template=cast(
                "ArtifactPayload", _FakeMarkerTree(jnp.asarray(1.0, dtype=jnp.float32))
            ),
            runtime_type=cast("type[ArtifactPayload]", _FakeMarkerTree),
            leaf_count=1,
        )

    assert _FakeMarkerTree.flatten_count == 1
    assert _FakeMarkerTree.unflatten_count == 1


def test_authority_initialization_reentry_is_atomic() -> None:
    """A flatten callback cannot bind the same preallocated authority recursively."""
    leaf_path = ("flattened:0",)
    leaf = LeafAuthority(
        path=leaf_path,
        runtime_type=jax.Array,
        shape=(),
        dtype="float32",
        axis_names=(),
    )
    descriptor = ArtifactDescriptor(
        key=ArtifactKey(type_id="tests.reentrant-tree"),
        channel=ArtifactChannel.AUXILIARY,
        persistence=PersistencePolicy.NOT_PERSISTED,
        payload_type_id="tests.ReentrantTree",
        leaf_descriptors=(leaf.descriptor,),
    )
    authority = object.__new__(ArtifactAuthority)
    object.__setattr__(authority, "descriptor", descriptor)
    object.__setattr__(authority, "payload_runtime_type", _ReentrantTree)
    object.__setattr__(
        authority,
        "template",
        _ReentrantTree(jnp.asarray(1.0, dtype=jnp.float32)),
    )
    object.__setattr__(
        authority, "container_runtime_types", frozendict({(): _ReentrantTree})
    )
    object.__setattr__(authority, "leaves", frozendict({leaf_path: leaf}))
    object.__setattr__(authority, "axes", ())
    object.__setattr__(authority, "state_roles", ())
    object.__setattr__(authority, "action_roles", ())
    object.__setattr__(authority, "categorical_domains", frozendict({}))
    object.__setattr__(authority, "consumer_route", None)
    object.__setattr__(authority, "applicable", True)
    object.__setattr__(authority, "required", False)
    _ReentrantTree.target = authority
    _ReentrantTree.flatten_count = 0
    _ReentrantTree.reentry_error = None
    try:
        authority.__post_init__()
    finally:
        _ReentrantTree.target = None

    assert isinstance(_ReentrantTree.reentry_error, TypeError)
    assert "re-entrant" in str(_ReentrantTree.reentry_error)
    assert _ReentrantTree.flatten_count == 1
    assert (
        snapshot_artifact_template_declaration(authority=authority, array_copier=None)[
            0
        ]
        is not None
    )


def test_value_store_returns_fresh_owned_arrays() -> None:
    """Public value reads cannot delete the store's retained numerical buffer."""
    source = jnp.asarray([1.0, 2.0], dtype=jnp.float32)
    store = ValueStore(frozendict({(0, "working"): source}))
    source.delete()

    first = store[0]["working"]
    first.delete()
    second = store[0]["working"]

    assert second is not source
    assert second is not first
    np.testing.assert_array_equal(np.asarray(second), np.asarray([1.0, 2.0]))


def test_value_materialization_isolates_cross_entry_lazy_deletion() -> None:
    """Each lazy result is copied before the next callback can delete its source."""
    first_source = jnp.asarray([1.0], dtype=jnp.float32)
    eager_source = jnp.asarray([3.0], dtype=jnp.float32)
    first_lazy = _CountingLazyEntry(first_source)
    deleting_lazy = _DeletingLazyEntry(
        targets=(first_source, eager_source),
        value=jnp.asarray([2.0], dtype=jnp.float32),
    )
    store = ValueStore(
        frozendict(
            {
                (0, "first"): first_lazy,
                (0, "deleting"): deleting_lazy,
                (0, "eager"): eager_source,
            }
        )
    )

    materialized = store.materialize()

    np.testing.assert_array_equal(np.asarray(materialized[0]["first"]), [1.0])
    np.testing.assert_array_equal(np.asarray(materialized[0]["deleting"]), [2.0])
    np.testing.assert_array_equal(np.asarray(materialized[0]["eager"]), [3.0])
    assert first_lazy.materialization_count == 1
    assert deleting_lazy.materialization_count == 1


def test_simulate_refuses_an_inexact_mapping_before_lazy_load() -> None:
    # Unbudgeted: a budget refuses the test's own lazy entry type as unsupported
    # retained storage before the mapping is ever traversed.
    model = get_model(
        n_periods=2,
        wealth_grid=LinSpacedGrid(start=1, stop=3, n_points=3),
        consumption_grid=LinSpacedGrid(start=1, stop=3, n_points=3),
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )
    params = get_params(n_periods=2)
    solution = model.solve(params=params, log_level="off")
    malformed, lazy = _replace_first_value_with_counter(solution)
    metadata = replace(solution.metadata)
    backing = _RaisingMapping({})
    object.__setattr__(metadata, "solver_types", backing)
    object.__setattr__(malformed, "metadata", metadata)

    with pytest.raises(InvalidSimulationInputError, match="cannot be snapshotted"):
        model.simulate(
            params=params,
            initial_conditions={
                "wealth": jnp.asarray([2.0]),
                "age": jnp.asarray([18.0]),
                "regime_id": jnp.asarray(
                    [RegimeId.working_life],
                    dtype=jnp.int32,
                ),
            },
            solution=malformed,
            log_level="off",
        )

    assert backing.traversals == 0
    assert lazy.materialization_count == 0


def test_save_refuses_an_inexact_mapping_before_lazy_load(tmp_path: Path) -> None:
    result, lazy = _minimal_lazy_result()
    backing = _RaisingMapping({})
    object.__setattr__(
        result.metadata,
        "solver_types",
        backing,
    )
    destination = tmp_path / "solution.h5"

    with pytest.raises(TypeError, match="immutable and exact"):
        save_solution(solution=result, path=destination)

    assert backing.traversals == 0
    assert lazy.materialization_count == 0
    assert not destination.exists()


def test_captured_mapping_copy_is_read_only() -> None:
    """The owned copy of a captured mapping is itself read-only."""
    copied = capture_exact_mapping(
        mapping=frozendict({"a": 1}),
        label="example",
        snapshot_key=str,
        snapshot_value=int,
    )
    assert type(copied) is frozendict


def test_axis_check_names_every_defective_leaf_whatever_the_mapping_order() -> None:
    """The refusal does not depend on the order in which the leaves were written."""
    axes = (AxisAuthority(name="wealth", length=3, role=AxisRole.STATE),)
    short = LeafAuthority(
        path=("short",),
        runtime_type=jax.Array,
        shape=(2,),
        dtype="float32",
        axis_names=("wealth",),
    )
    undeclared = LeafAuthority(
        path=("undeclared",),
        runtime_type=jax.Array,
        shape=(3,),
        dtype="float32",
        axis_names=("age",),
    )
    messages = set()
    for ordered in ((short, undeclared), (undeclared, short)):
        with pytest.raises(ValueError, match="requires 2") as error:
            authority_module._validate_axes_and_leaves(
                axes=axes, leaves=frozendict({leaf.path: leaf for leaf in ordered})
            )
        messages.add(str(error.value))
    (message,) = messages
    assert "undeclared axis 'age'" in message
