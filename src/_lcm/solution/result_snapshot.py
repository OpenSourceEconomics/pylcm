"""Explicit immutable snapshots for caller-visible solution envelopes.

The public result dataclasses are frozen, but a hostile lazy decoder can still retain
one of them and mutate it with :func:`object.__setattr__`.  Mapping copies alone are
therefore not a trust boundary: every dataclass wrapper inspected after decoding must
be reconstructed while preserving only the deliberately trusted runtime types and
artifact templates.
"""

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import jax

from _lcm.solution.contract import SolvedValues
from _lcm.solution.host_values import HostValueEntry, is_host_value
from _lcm.solution.native_values import require_native_value_entry
from _lcm.typing import ArtifactPayload, JSONScalar
from lcm._solver_api.authority import _ArrayCopier
from lcm._solver_api.stores import ArtifactStoreBoundary, ValueStoreBoundary
from lcm.exceptions import ExecutionPlanningError
from lcm.solver_api import (
    ArtifactAuthority,
    ArtifactChannel,
    ArtifactDescriptor,
    ArtifactKey,
    ArtifactRef,
    ArtifactStore,
    AxisAuthority,
    AxisDescriptor,
    AxisRole,
    CategoryDomain,
    LeafAuthority,
    LeafDescriptor,
    OmissionReason,
    PersistencePolicy,
    ReplayRouteIdentity,
    ResultRetention,
    SolutionMetadata,
    SolutionSource,
    SolverIdentity,
    TreePath,
    ValueArraySchema,
    ValueStore,
    _artifact_authority_from_template_snapshot,
    _artifact_authority_template_snapshot,
    _canonical_artifact_entry_from_authority,
    _CanonicalArtifactEntry,
    _CanonicalArtifactTemplate,
    _CanonicalValueEntry,
    _LazyEntry,
    _same_exact_artifact_contract,
    _validate_axes_and_leaves,
)
from lcm.typing import RegimeName

if TYPE_CHECKING:
    type _InputItems[K, V] = frozendict[K, V]
    type _UntrustedArtifactStore = ArtifactStore
    type _UntrustedValueStore = ValueStore
else:
    # Explicit body checks own these hostile-input boundaries; runtime annotation
    # traversal must not inspect their contents first.
    type _InputItems[K, V] = object
    type _UntrustedArtifactStore = object
    type _UntrustedValueStore = object

type _OmissionsInput = _InputItems[ArtifactRef, OmissionReason]
type _AuthoritiesInput = _InputItems[ArtifactRef, ArtifactAuthority]


# keyword-only-exempt: primary-argument=mapping
def capture_exact_mapping[RawKey, RawValue, Key, Value](
    mapping: _InputItems[RawKey, RawValue],
    *,
    label: str,
    snapshot_key: Callable[[RawKey], Key],
    snapshot_value: Callable[[RawValue], Value],
) -> frozendict[Key, Value]:
    """Own one exact mapping through one canonicalizing item traversal.

    Reject subclasses before traversal. Consume one item iterator, normalize
    traversal failures and only hash keys after their canonical snapshot exists.
    """
    if type(mapping) is not frozendict:
        raise TypeError(f"{label} must be an immutable exact mapping.")
    try:
        iterator = iter(mapping.items())
    except Exception as error:
        raise TypeError(
            f"{label} cannot be traversed as exact mapping items."
        ) from error

    copied: dict[Key, Value] = {}
    while True:
        try:
            item = next(iterator)
        except StopIteration:
            break
        except Exception as error:
            raise TypeError(
                f"{label} cannot be traversed as exact mapping items."
            ) from error
        if type(item) is not tuple or len(item) != 2:  # noqa: PLR2004
            raise TypeError(f"{label} items must be exact key-value pairs.")
        raw_key, raw_value = item
        key = snapshot_key(raw_key)
        value = snapshot_value(raw_value)
        if key in copied:
            raise ValueError(f"{label} keys collide after exact reconstruction.")
        copied[key] = value
    return frozendict(copied)


def snapshot_artifact_key(key: ArtifactKey) -> ArtifactKey:
    """Reconstruct one exact public artifact identity."""
    if type(key) is not ArtifactKey:
        raise TypeError("Artifact keys must be exact ArtifactKey objects.")
    _require_nonempty_exact_str(key.type_id, label="ArtifactKey.type_id")
    _require_positive_exact_int(
        key.schema_version,
        label="ArtifactKey.schema_version",
    )
    return ArtifactKey(type_id=key.type_id, schema_version=key.schema_version)


def snapshot_artifact_ref(ref: ArtifactRef) -> ArtifactRef:
    """Reconstruct one exact public artifact address and its nested key."""
    if type(ref) is not ArtifactRef:
        raise TypeError("Artifact addresses must be exact ArtifactRef objects.")
    _require_nonnegative_exact_int(ref.step, label="ArtifactRef.period")
    _require_nonempty_exact_str(ref.regime, label="ArtifactRef.regime")
    return ArtifactRef(
        step=ref.step,
        regime=ref.regime,
        key=snapshot_artifact_key(ref.key),
    )


def snapshot_artifact_store[C: _ArrayCopier | None](
    *,
    store: _UntrustedArtifactStore,
    authorities: _AuthoritiesInput | None = None,
    array_copier: C,
    host_uploads: bool = False,
) -> tuple[ArtifactStoreBoundary, C]:
    """Copy addresses and detach every authority-backed eager payload.

    With `host_uploads` the owner of the copies also admits the upload of a host
    leaf. The store comes with the owner that holds its leaves.
    """
    if type(store) is not ArtifactStore:
        raise TypeError("Artifact stores must be exact ArtifactStore objects.")
    entries = capture_exact_mapping(
        store._entries,  # noqa: SLF001
        label="Artifact store entries",
        snapshot_key=snapshot_artifact_ref,
        snapshot_value=_keep_payload,
    )
    if authorities is not None:
        detached = dict(entries)
        for ref, payload in entries.items():
            authority = authorities.get(ref)
            if authority is None:
                continue
            if type(payload) is _CanonicalArtifactEntry:
                (
                    owned_payload,
                    array_copier,
                ) = payload.materialize_from_template_snapshot(
                    template_snapshot=payload.plan_snapshot,
                    array_copier=array_copier,
                    host_uploads=host_uploads,
                )
            elif isinstance(payload, _LazyEntry):
                continue
            else:
                owned_payload = payload
            detached[ref], array_copier = _canonical_artifact_entry_from_authority(
                payload=owned_payload,
                authority=authority,
                array_copier=array_copier,
                host_uploads=host_uploads,
            )
        entries = frozendict(detached)
    return ArtifactStore(entries), array_copier


def own_artifact_store[C: _ArrayCopier | None](
    *,
    entries: frozendict[ArtifactRef, ArtifactPayload | _LazyEntry],
    authorities: frozendict[ArtifactRef, ArtifactAuthority],
    array_copier: C,
) -> tuple[ArtifactStoreBoundary, C]:
    """Build a store around buffers the engine's own solve allocated.

    Each authority-backed payload is validated against its authority and kept by
    reference rather than copied: nothing outside the engine holds these arrays.
    A payload without an authority, or one that is a lazy entry, is stored as
    supplied. The store comes with the owner of the template copies.
    """
    owned: dict[ArtifactRef, ArtifactPayload | _LazyEntry] = {}
    for ref, payload in entries.items():
        authority = authorities.get(ref)
        # A lazy entry, such as a policy a solve wrote to disk, reads its own
        # payload back when it is looked up.
        if authority is None or isinstance(payload, _LazyEntry):
            owned[ref] = payload
        else:
            owned[ref], array_copier = _canonical_artifact_entry_from_authority(
                payload=payload,
                authority=authority,
                borrow=True,
                array_copier=array_copier,
            )
    return ArtifactStore(frozendict(owned)), array_copier


# keyword-only-exempt: primary-argument=values
def own_value_store(
    values: SolvedValues,
    *,
    coordinates: tuple[tuple[int, RegimeName], ...],
    host_budget_bytes: int | None = None,
) -> ValueStoreBoundary:
    """Build a value store around the engine's own value arrays, uncopied.

    The public constructor copies every value it admits because it cannot know
    who else holds them; the engine knows nobody does. An entry that is already
    a lazy handle, such as a block-major value assembled when read, is kept as
    it is. A value a solve stored in pinned host memory becomes a lazy entry
    that copies it to the device when read; `host_budget_bytes` is the solve's
    per-device budget, against which such entries admit a full materialization.
    """
    entries: dict[tuple[int, RegimeName], _LazyEntry] = {}
    names: dict[int, list[RegimeName]] = {}
    for period, regime_name in coordinates:
        names.setdefault(period, []).append(regime_name)
        value = values[period][regime_name]
        if isinstance(value, _LazyEntry):
            entry = value
        elif is_host_value(value):
            entry = HostValueEntry(value=value, budget_bytes=host_budget_bytes)
        else:
            entry = _CanonicalValueEntry(value=value)
        entries[(period, regime_name)] = entry
    if len(entries) != sum(map(len, values.values())):
        raise ValueError("The publication coordinates must cover every solved value.")
    regimes_by_period = {step: tuple(group) for step, group in names.items()}
    store = object.__new__(ValueStore)
    object.__setattr__(store, "_entries", frozendict(entries))
    object.__setattr__(store, "_regimes_by_step", frozendict(regimes_by_period))
    return store


# keyword-only-exempt: primary-argument=store
def snapshot_value_store[C: _ArrayCopier | None](
    store: _UntrustedValueStore,
    *,
    array_copier: C,
    native_values: bool = False,
) -> tuple[ValueStoreBoundary, C]:
    """Own value coordinates and detach eager payloads before later lazy reads.

    With `native_values` an exact built-in archive value entry stays lazy for the
    native loader. The store comes with the owner that holds its copies.
    """
    if type(store) is not ValueStore:
        raise TypeError("Solution values must be an exact ValueStore.")
    entries = capture_exact_mapping(
        store._entries,  # noqa: SLF001
        label="Solution value entries",
        snapshot_key=_snapshot_value_coordinate,
        snapshot_value=_keep_payload,
    )
    if array_copier is not None:
        for entry in entries.values():
            if type(entry) is not _CanonicalValueEntry:
                if native_values:
                    require_native_value_entry(entry=entry)
                    continue
                raise ExecutionPlanningError(
                    "Budgeted foreign value materialization requires eager canonical "
                    "values; native archive and other lazy uploads are not profiled."
                )
            if not isinstance(entry.value, jax.Array):
                raise TypeError("Model solution values must contain JAX arrays.")
        return ValueStore._from_entries_with_copy(  # noqa: SLF001 — trusted store boundary
            entries=entries, array_copier=array_copier
        )
    return ValueStore(entries), array_copier


def snapshot_omissions(
    omissions: _OmissionsInput,
) -> frozendict[ArtifactRef, OmissionReason]:
    """Copy omission addresses while retaining exact enum values for later checks."""
    return capture_exact_mapping(
        omissions,
        label="Solution omissions",
        snapshot_key=snapshot_artifact_ref,
        snapshot_value=_snapshot_omission_reason,
    )


def snapshot_solution_metadata(metadata: SolutionMetadata) -> SolutionMetadata:
    """Reconstruct the complete public metadata graph without shared wrappers."""
    if type(metadata) is not SolutionMetadata:
        raise TypeError("Solution metadata must be exact SolutionMetadata.")
    _validate_solution_metadata_fields(metadata)
    retention = metadata.retention
    n_periods = metadata.n_steps
    regime_names = tuple(metadata.regime_names)
    model_instance_id = metadata.model_instance_id
    params_fingerprint = metadata.params_fingerprint
    model_fingerprint = metadata.model_fingerprint
    durable_identity = metadata.durable_identity
    source = metadata.source
    pylcm_version = metadata.pylcm_version
    solver_api_version = metadata.solver_api_version
    solution_schema_version = metadata.solution_schema_version
    solver_types_source = metadata.solver_types
    value_schemas_source = metadata.value_schemas
    solver_identities_source = metadata.solver_identities
    replay_routes_source = metadata.replay_routes
    artifact_descriptors_source = metadata.artifact_descriptors
    solver_types = capture_exact_mapping(
        solver_types_source,
        label="solver_types",
        snapshot_key=partial(_snapshot_nonempty_exact_str, label="solver_types regime"),
        snapshot_value=partial(
            _snapshot_nonempty_exact_str, label="solver_types value"
        ),
    )
    value_schemas = capture_exact_mapping(
        value_schemas_source,
        label="value_schemas",
        snapshot_key=_snapshot_value_coordinate,
        snapshot_value=_snapshot_value_array_schema,
    )
    solver_identities = capture_exact_mapping(
        solver_identities_source,
        label="solver_identities",
        snapshot_key=partial(
            _snapshot_nonempty_exact_str, label="solver_identities regime"
        ),
        snapshot_value=_snapshot_solver_identity,
    )
    replay_routes = capture_exact_mapping(
        replay_routes_source,
        label="replay_routes",
        snapshot_key=partial(
            _snapshot_nonempty_exact_str, label="replay_routes regime"
        ),
        snapshot_value=_snapshot_optional_replay_route_identity,
    )
    artifact_descriptors = capture_exact_mapping(
        artifact_descriptors_source,
        label="artifact_descriptors",
        snapshot_key=snapshot_artifact_ref,
        snapshot_value=snapshot_artifact_descriptor,
    )
    return SolutionMetadata(
        retention=retention,
        n_steps=n_periods,
        regime_names=regime_names,
        solver_types=solver_types,
        model_instance_id=model_instance_id,
        params_fingerprint=params_fingerprint,
        value_schemas=value_schemas,
        model_fingerprint=model_fingerprint,
        durable_identity=durable_identity,
        solver_identities=solver_identities,
        replay_routes=replay_routes,
        artifact_descriptors=artifact_descriptors,
        source=source,
        pylcm_version=pylcm_version,
        solver_api_version=solver_api_version,
        solution_schema_version=solution_schema_version,
    )


def snapshot_artifact_descriptor(
    descriptor: ArtifactDescriptor,
) -> ArtifactDescriptor:
    """Reconstruct a public artifact schema and every nested wrapper."""
    if type(descriptor) is not ArtifactDescriptor:
        raise TypeError(
            "Artifact descriptors must be exact ArtifactDescriptor objects."
        )
    _validate_artifact_descriptor_fields(descriptor)
    key = snapshot_artifact_key(descriptor.key)
    channel = descriptor.channel
    persistence = descriptor.persistence
    payload_type_id = descriptor.payload_type_id
    payload_version = descriptor.payload_version
    leaf_descriptors = tuple(
        _snapshot_leaf_descriptor(leaf) for leaf in descriptor.leaf_descriptors
    )
    named_axes = tuple(
        _snapshot_axis_descriptor(axis) for axis in descriptor.named_axes
    )
    state_roles = tuple(descriptor.state_roles)
    action_roles = tuple(descriptor.action_roles)
    required_for = frozenset(
        _snapshot_replay_route_identity(identity)
        for identity in descriptor.required_for
    )
    required = descriptor.required
    categorical_domains = capture_exact_mapping(
        descriptor.categorical_domains,
        label="categorical_domains",
        snapshot_key=partial(
            _snapshot_nonempty_exact_str, label="categorical domain name"
        ),
        snapshot_value=_snapshot_category_domain,
    )
    return ArtifactDescriptor(
        key=key,
        channel=channel,
        persistence=persistence,
        payload_type_id=payload_type_id,
        payload_version=payload_version,
        leaf_descriptors=leaf_descriptors,
        named_axes=named_axes,
        state_roles=state_roles,
        action_roles=action_roles,
        categorical_domains=categorical_domains,
        required_for=required_for,
        required=required,
    )


# keyword-only-exempt: primary-argument=authorities
def snapshot_artifact_authorities[C: _ArrayCopier | None](
    authorities: _AuthoritiesInput,
    *,
    array_copier: C,
) -> tuple[frozendict[ArtifactRef, ArtifactAuthority], C]:
    """Copy private authority wrappers while preserving trusted templates/types.

    Every address is reconstructed before the first wrapper is copied. The
    wrappers come with the owner that holds their template copies.
    """
    copied: dict[ArtifactRef, ArtifactAuthority] = {}
    for ref, authority in capture_exact_mapping(
        authorities,
        label="Artifact authority",
        snapshot_key=snapshot_artifact_ref,
        snapshot_value=_keep_payload,
    ).items():
        copied[ref], array_copier = _snapshot_artifact_authority(
            authority, array_copier=array_copier
        )
    return frozendict(copied), array_copier


# keyword-only-exempt: primary-argument=authority
def snapshot_artifact_template_declaration[C: _ArrayCopier | None](
    authority: ArtifactAuthority,
    *,
    array_copier: C,
) -> tuple[_CanonicalArtifactTemplate | None, C]:
    """Return an owned cached declaration without rerunning its flatten callback.

    The declaration comes with the owner that holds its copies.
    """
    try:
        return _artifact_authority_template_snapshot(
            authority, array_copier=array_copier
        )
    except TypeError, ValueError:
        raise
    except Exception as error:
        raise TypeError("Artifact template cannot be snapshotted exactly.") from error


# keyword-only-exempt: primary-argument=authority
def _snapshot_artifact_authority[C: _ArrayCopier | None](
    authority: ArtifactAuthority, *, array_copier: C
) -> tuple[ArtifactAuthority, C]:
    """Rebuild one authority wrapper from its cached PyTree declaration.

    The wrapper comes with the owner that holds its template copies.
    """
    if type(authority) is not ArtifactAuthority:
        raise TypeError("Artifact authorities must be exact ArtifactAuthority objects.")
    try:
        template_snapshot, array_copier = _artifact_authority_template_snapshot(
            authority, array_copier=array_copier
        )
    except TypeError, ValueError:
        raise
    except Exception as error:
        raise TypeError("Artifact template cannot be snapshotted exactly.") from error
    _validate_artifact_authority_fields(authority)
    descriptor_source = authority.descriptor
    payload_runtime_type = authority.payload_runtime_type
    containers_source = authority.container_runtime_types
    leaves_source = authority.leaves
    axes_source = authority.axes
    state_roles_source = authority.state_roles
    action_roles_source = authority.action_roles
    categories_source = authority.categorical_domains
    consumer_route_source = authority.consumer_route
    applicable = authority.applicable
    required = authority.required
    descriptor = snapshot_artifact_descriptor(descriptor_source)
    axes = tuple(_snapshot_axis_authority(axis) for axis in axes_source)
    state_roles = tuple(state_roles_source)
    action_roles = tuple(action_roles_source)
    consumer_route = (
        None
        if consumer_route_source is None
        else _snapshot_replay_route_identity(consumer_route_source)
    )
    containers = capture_exact_mapping(
        containers_source,
        label="authority container_runtime_types",
        snapshot_key=_snapshot_tree_path,
        snapshot_value=_snapshot_runtime_type,
    )
    leaves = capture_exact_mapping(
        leaves_source,
        label="authority leaves",
        snapshot_key=_snapshot_tree_path,
        snapshot_value=_snapshot_leaf_authority,
    )
    categories = capture_exact_mapping(
        categories_source,
        label="authority categorical_domains",
        snapshot_key=partial(
            _snapshot_nonempty_exact_str, label="authority categorical domain name"
        ),
        snapshot_value=_snapshot_category_domain,
    )
    _validate_authority_copy(
        descriptor=descriptor,
        leaves=leaves,
        axes=axes,
        state_roles=state_roles,
        action_roles=action_roles,
        categories=categories,
        consumer_route=consumer_route,
        applicable=applicable,
        required=required,
    )

    return _artifact_authority_from_template_snapshot(
        descriptor=descriptor,
        payload_runtime_type=payload_runtime_type,
        template_snapshot=template_snapshot,
        container_runtime_types=containers,
        leaves=leaves,
        axes=axes,
        state_roles=state_roles,
        action_roles=action_roles,
        categorical_domains=categories,
        consumer_route=consumer_route,
        applicable=applicable,
        required=required,
        array_copier=array_copier,
    )


def _validate_authority_copy(
    *,
    descriptor: ArtifactDescriptor,
    leaves: frozendict[TreePath, LeafAuthority],
    axes: tuple[AxisAuthority, ...],
    state_roles: tuple[str, ...],
    action_roles: tuple[str, ...],
    categories: frozendict[str, CategoryDomain],
    consumer_route: ReplayRouteIdentity | None,
    applicable: bool,
    required: bool,
) -> None:
    """Validate copied wrapper relations without touching the executable template."""
    if type(applicable) is not bool or type(required) is not bool:
        raise TypeError("Artifact applicability and requiredness must be exact bools.")
    if not _same_exact_artifact_contract(
        actual=descriptor.named_axes,
        expected=tuple(axis.descriptor for axis in axes),
    ):
        raise ValueError("Artifact descriptive axes differ from model authority.")
    if not _same_exact_artifact_contract(
        actual=(state_roles, action_roles),
        expected=(descriptor.state_roles, descriptor.action_roles),
    ):
        raise ValueError("Artifact descriptive roles differ from model authority.")
    if not _same_exact_artifact_contract(
        actual=categories,
        expected=descriptor.categorical_domains,
    ):
        raise ValueError("Artifact descriptive categories differ from model authority.")
    expected_required_for = (
        frozenset({consumer_route})
        if required and consumer_route is not None
        else frozenset()
    )
    if not _same_exact_artifact_contract(
        actual=descriptor.required_for,
        expected=expected_required_for,
    ):
        raise ValueError("Artifact descriptor routes differ from model authority.")
    if type(applicable) is not bool or type(required) is not bool:
        raise TypeError("Artifact applicability and requiredness must be exact bools.")
    if descriptor.required is not required:
        raise ValueError("Artifact descriptive requiredness differs from authority.")
    _validate_axes_and_leaves(axes=axes, leaves=leaves)


def _snapshot_value_array_schema(schema: ValueArraySchema) -> ValueArraySchema:
    if type(schema) is not ValueArraySchema:
        raise TypeError("Value schemas must be exact ValueArraySchema objects.")
    _require_exact_shape(schema.shape, label="value schema shape")
    _require_nonempty_exact_str(schema.dtype, label="value schema dtype")
    _require_exact_names(schema.axis_names, label="value schema axis_names")
    if len(schema.axis_names) != len(schema.shape):
        raise ValueError("Value schema axis_names must name every dimension.")
    return ValueArraySchema(
        shape=tuple(schema.shape),
        dtype=schema.dtype,
        axis_names=tuple(schema.axis_names),
        named_axes=tuple(_snapshot_axis_descriptor(axis) for axis in schema.named_axes),
        categorical_domains=capture_exact_mapping(
            schema.categorical_domains,
            label="value categorical_domains",
            snapshot_key=partial(
                _snapshot_nonempty_exact_str, label="value category name"
            ),
            snapshot_value=_snapshot_category_domain,
        ),
    )


def _snapshot_value_coordinate(
    coordinate: tuple[int, RegimeName],
) -> tuple[int, RegimeName]:
    if type(coordinate) is not tuple or len(coordinate) != 2:  # noqa: PLR2004
        raise TypeError("Solution value coordinates must be exact pairs.")
    period, regime = coordinate
    if type(period) is not int or type(regime) is not str:
        raise TypeError(
            "Solution value coordinates must pair an exact int period with an "
            "exact str regime."
        )
    _require_nonnegative_exact_int(period, label="solution value period")
    _require_nonempty_exact_str(regime, label="solution value regime")
    return period, regime


def _snapshot_omission_reason(reason: OmissionReason) -> OmissionReason:
    if type(reason) is not OmissionReason:
        raise TypeError(
            "Solution omission reasons must be exact OmissionReason values."
        )
    return reason


def _keep_payload[Payload](payload: Payload) -> Payload:
    """Return a store payload as is; only its address is reconstructed."""
    return payload


# keyword-only-exempt: primary-argument=value
def _snapshot_nonempty_exact_str(value: str, *, label: str) -> str:
    _require_nonempty_exact_str(value, label=label)
    return value


def _snapshot_runtime_type[Runtime](value: type[Runtime]) -> type[Runtime]:
    if not isinstance(value, type):
        raise TypeError("Artifact container runtime declarations must be types.")
    return value


def _snapshot_solver_identity(identity: SolverIdentity) -> SolverIdentity:
    if type(identity) is not SolverIdentity:
        raise TypeError("Solver identities must be exact SolverIdentity objects.")
    _require_nonempty_exact_str(identity.plugin_id, label="solver plugin_id")
    _require_nonempty_exact_str(identity.plugin_version, label="solver plugin_version")
    _require_positive_exact_int(
        identity.solver_api_version,
        label="solver API version",
    )
    return SolverIdentity(
        plugin_id=identity.plugin_id,
        plugin_version=identity.plugin_version,
        solver_api_version=identity.solver_api_version,
    )


def _snapshot_replay_route_identity(
    identity: ReplayRouteIdentity,
) -> ReplayRouteIdentity:
    if type(identity) is not ReplayRouteIdentity:
        raise TypeError("Replay identities must be exact ReplayRouteIdentity objects.")
    _require_nonempty_exact_str(identity.route_id, label="replay route_id")
    _require_positive_exact_int(identity.route_version, label="replay route_version")
    return ReplayRouteIdentity(
        route_id=identity.route_id,
        route_version=identity.route_version,
    )


def _snapshot_optional_replay_route_identity(
    identity: ReplayRouteIdentity | None,
) -> ReplayRouteIdentity | None:
    if identity is None:
        return None
    if type(identity) is not ReplayRouteIdentity:
        raise TypeError("Replay identities must be exact ReplayRouteIdentity objects.")
    return _snapshot_replay_route_identity(identity)


def _snapshot_category_domain(domain: CategoryDomain) -> CategoryDomain:
    if type(domain) is not CategoryDomain:
        raise TypeError("Categorical domains must be exact CategoryDomain objects.")
    _require_exact_names(domain.labels, label="category labels")
    _require_exact_tuple(domain.codes, label="category codes")
    if any(type(code) is not int for code in domain.codes):
        raise TypeError("Category codes must be exact ints.")
    if type(domain.ordered) is not bool:
        raise TypeError("Category ordering must be an exact bool.")
    return CategoryDomain(
        labels=tuple(domain.labels),
        codes=tuple(domain.codes),
        ordered=domain.ordered,
    )


def _snapshot_axis_descriptor(axis: AxisDescriptor) -> AxisDescriptor:
    if type(axis) is not AxisDescriptor:
        raise TypeError("Axis descriptors must be exact AxisDescriptor objects.")
    _validate_axis_fields(
        name=axis.name,
        length=axis.length,
        role=axis.role,
        coordinates=axis.coordinates,
        label="axis descriptor",
    )
    return AxisDescriptor(
        name=axis.name,
        length=axis.length,
        role=axis.role,
        coordinates=tuple(axis.coordinates),
    )


def _snapshot_axis_authority(axis: AxisAuthority) -> AxisAuthority:
    if type(axis) is not AxisAuthority:
        raise TypeError("Axis authorities must be exact AxisAuthority objects.")
    _validate_axis_fields(
        name=axis.name,
        length=axis.length,
        role=axis.role,
        coordinates=axis.coordinates,
        label="axis authority",
    )
    return AxisAuthority(
        name=axis.name,
        length=axis.length,
        role=axis.role,
        coordinates=tuple(axis.coordinates),
    )


def _snapshot_leaf_descriptor(leaf: LeafDescriptor) -> LeafDescriptor:
    if type(leaf) is not LeafDescriptor:
        raise TypeError("Leaf descriptors must be exact LeafDescriptor objects.")
    _validate_leaf_fields(
        path=leaf.path,
        shape=leaf.shape,
        dtype=leaf.dtype,
        axis_names=leaf.axis_names,
        label="leaf descriptor",
    )
    return LeafDescriptor(
        path=_snapshot_tree_path(leaf.path),
        shape=tuple(leaf.shape),
        dtype=leaf.dtype,
        axis_names=tuple(leaf.axis_names),
    )


def _snapshot_leaf_authority(leaf: LeafAuthority) -> LeafAuthority:
    if type(leaf) is not LeafAuthority:
        raise TypeError("Leaf authorities must be exact LeafAuthority objects.")
    if not isinstance(leaf.runtime_type, type):
        raise TypeError("Leaf authority runtime_type must be a type.")
    _validate_leaf_fields(
        path=leaf.path,
        shape=leaf.shape,
        dtype=leaf.dtype,
        axis_names=leaf.axis_names,
        label="leaf authority",
    )
    return LeafAuthority(
        path=_snapshot_tree_path(leaf.path),
        runtime_type=leaf.runtime_type,
        shape=tuple(leaf.shape),
        dtype=leaf.dtype,
        axis_names=tuple(leaf.axis_names),
    )


def _snapshot_tree_path(path: TreePath) -> TreePath:
    _require_exact_tuple(path, label="tree path")
    if any(type(component) is not str or not component for component in path):
        raise TypeError("Tree paths must contain nonempty exact strs.")
    return tuple(path)


def _validate_solution_metadata_fields(
    metadata: SolutionMetadata,
) -> None:
    """Reject noncanonical metadata before any value is compared or hashed."""
    if type(metadata.retention) is not ResultRetention:
        raise TypeError("Solution metadata retention must be exact ResultRetention.")
    _require_positive_exact_int(metadata.n_steps, label="solution n_periods")
    _require_exact_names(metadata.regime_names, label="solution regime_names")
    for field_name in (
        "model_instance_id",
        "params_fingerprint",
        "model_fingerprint",
        "pylcm_version",
    ):
        # A mutated record can hold any object here, so the check runs before
        # any typed helper and names the field.
        if type(getattr(metadata, field_name)) is not str:
            raise TypeError(f"{field_name} must be an exact str.")
    if type(metadata.source) is not SolutionSource:
        raise TypeError("Solution metadata source must be exact SolutionSource.")
    if type(metadata.durable_identity) is not bool:
        raise TypeError("Solution metadata durable_identity must be an exact bool.")
    _require_positive_exact_int(
        metadata.solver_api_version,
        label="solution solver_api_version",
    )
    _require_positive_exact_int(
        metadata.solution_schema_version,
        label="solution solution_schema_version",
    )

    for label, mapping in (
        ("solver_types", metadata.solver_types),
        ("value_schemas", metadata.value_schemas),
        ("solver_identities", metadata.solver_identities),
        ("replay_routes", metadata.replay_routes),
        ("artifact_descriptors", metadata.artifact_descriptors),
    ):
        _require_exact_mapping(mapping, label=label)


def _validate_artifact_descriptor_fields(
    descriptor: ArtifactDescriptor,
) -> None:
    """Validate every descriptor field before its public constructor hashes it."""
    if type(descriptor.key) is not ArtifactKey:
        raise TypeError("Artifact descriptor key must be exact ArtifactKey.")
    if type(descriptor.channel) is not ArtifactChannel:
        raise TypeError("Artifact descriptor channel must be exact ArtifactChannel.")
    if type(descriptor.persistence) is not PersistencePolicy:
        raise TypeError(
            "Artifact descriptor persistence must be exact PersistencePolicy."
        )
    _require_nonempty_exact_str(
        descriptor.payload_type_id,
        label="artifact payload_type_id",
    )
    _require_positive_exact_int(
        descriptor.payload_version,
        label="artifact payload_version",
    )
    if type(descriptor.required) is not bool:
        raise TypeError("Artifact descriptor required must be an exact bool.")

    _require_exact_tuple(descriptor.leaf_descriptors, label="leaf_descriptors")
    if any(type(leaf) is not LeafDescriptor for leaf in descriptor.leaf_descriptors):
        raise TypeError("Artifact descriptor leaves must be exact LeafDescriptor.")
    _require_exact_tuple(descriptor.named_axes, label="named_axes")
    if any(type(axis) is not AxisDescriptor for axis in descriptor.named_axes):
        raise TypeError("Artifact descriptor axes must be exact AxisDescriptor.")
    _require_exact_names(descriptor.state_roles, label="state_roles")
    _require_exact_names(descriptor.action_roles, label="action_roles")

    _require_exact_mapping(
        descriptor.categorical_domains,
        label="categorical_domains",
    )

    if type(descriptor.required_for) is not frozenset:
        raise TypeError("Artifact descriptor required_for must be an exact frozenset.")
    if any(
        type(identity) is not ReplayRouteIdentity
        for identity in descriptor.required_for
    ):
        raise TypeError("Artifact descriptor routes must be exact replay identities.")


def _validate_artifact_authority_fields(
    authority: ArtifactAuthority,
) -> None:
    """Validate authority scalars and outer containers before copying its template."""
    if type(authority.descriptor) is not ArtifactDescriptor:
        raise TypeError("Artifact authority descriptor must be exact.")
    if not isinstance(authority.payload_runtime_type, type):
        raise TypeError("Artifact authority payload_runtime_type must be a type.")
    if type(authority.applicable) is not bool or type(authority.required) is not bool:
        raise TypeError("Artifact applicability and requiredness must be exact bools.")
    if (
        authority.consumer_route is not None
        and type(authority.consumer_route) is not ReplayRouteIdentity
    ):
        raise TypeError("Artifact consumer route must be an exact replay identity.")

    _require_exact_mapping(
        authority.container_runtime_types,
        label="authority container_runtime_types",
    )

    _require_exact_mapping(authority.leaves, label="authority leaves")

    _require_exact_tuple(authority.axes, label="authority axes")
    if any(type(axis) is not AxisAuthority for axis in authority.axes):
        raise TypeError("Artifact authority axes must be exact AxisAuthority.")
    _require_exact_names(authority.state_roles, label="authority state_roles")
    _require_exact_names(authority.action_roles, label="authority action_roles")

    _require_exact_mapping(
        authority.categorical_domains,
        label="authority categorical_domains",
    )


def _validate_axis_fields(
    *,
    name: str,
    length: int,
    role: AxisRole,
    coordinates: tuple[JSONScalar, ...],
    label: str,
) -> None:
    _require_nonempty_exact_str(name, label=f"{label} name")
    _require_nonnegative_exact_int(length, label=f"{label} length")
    if type(role) is not AxisRole:
        raise TypeError(f"{label} role must be exact AxisRole.")
    _require_exact_json_scalars(coordinates, label=f"{label} coordinates")


def _validate_leaf_fields(
    *,
    path: TreePath,
    shape: tuple[int, ...],
    dtype: str,
    axis_names: tuple[str, ...],
    label: str,
) -> None:
    _snapshot_tree_path(path)
    _require_exact_shape(shape, label=f"{label} shape")
    _require_nonempty_exact_str(dtype, label=f"{label} dtype")
    _require_exact_names(axis_names, label=f"{label} axis_names")
    if len(axis_names) != len(shape):
        raise ValueError(f"{label} axis_names must name every dimension.")


# keyword-only-exempt: primary-argument=value
def _require_exact_mapping[Key, Value](
    value: _InputItems[Key, Value],
    *,
    label: str,
) -> None:

    if type(value) is not frozendict:
        raise TypeError(f"{label} must be an immutable exact mapping.")


# keyword-only-exempt: primary-argument=value
def _require_exact_tuple[Item](value: tuple[Item, ...], *, label: str) -> None:
    if type(value) is not tuple:
        raise TypeError(f"{label} must be an exact tuple.")


# keyword-only-exempt: primary-argument=value
def _require_exact_str(value: str, *, label: str) -> None:
    if type(value) is not str:
        raise TypeError(f"{label} must be an exact str.")


# keyword-only-exempt: primary-argument=value
def _require_nonempty_exact_str(value: str, *, label: str) -> None:
    _require_exact_str(value, label=label)
    if not value:
        raise ValueError(f"{label} must not be empty.")


# keyword-only-exempt: primary-argument=value
def _require_nonnegative_exact_int(value: int, *, label: str) -> None:
    if type(value) is not int:
        raise TypeError(f"{label} must be an exact int.")
    if value < 0:
        raise ValueError(f"{label} must be nonnegative.")


# keyword-only-exempt: primary-argument=value
def _require_positive_exact_int(value: int, *, label: str) -> None:
    if type(value) is not int:
        raise TypeError(f"{label} must be an exact int.")
    if value < 1:
        raise ValueError(f"{label} must be positive.")


# keyword-only-exempt: primary-argument=value
def _require_exact_shape(value: tuple[int, ...], *, label: str) -> None:
    _require_exact_tuple(value, label=label)
    if any(type(size) is not int for size in value):
        raise TypeError(f"{label} must contain exact ints.")
    if any(size < 0 for size in value):
        raise ValueError(f"{label} must contain nonnegative sizes.")


# keyword-only-exempt: primary-argument=value
def _require_exact_names(value: tuple[str, ...], *, label: str) -> None:
    _require_exact_tuple(value, label=label)
    if any(type(name) is not str or not name for name in value):
        raise TypeError(f"{label} must contain nonempty exact strs.")


# keyword-only-exempt: primary-argument=value
def _require_exact_json_scalars(value: tuple[JSONScalar, ...], *, label: str) -> None:
    _require_exact_tuple(value, label=label)
    allowed = (bool, int, float, str)
    if any(not any(type(item) is cls for cls in allowed) for item in value):
        raise TypeError(f"{label} must contain exact JSON scalars.")
