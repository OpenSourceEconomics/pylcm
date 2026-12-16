"""Solution metadata, addressed artifact references, and exact artifact-contract
comparison."""

import dataclasses
import struct
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from threading import Lock
from typing import (
    TYPE_CHECKING,
    TypeGuard,
    cast,
)

from lcm._solver_api.descriptors import (
    ArtifactDescriptor,
)
from lcm._solver_api.identity import (
    _SHA256_HEX_LENGTH,
    PYLCM_VERSION,
    SOLUTION_SCHEMA_VERSION,
    SOLVER_API_VERSION,
    ArtifactChannel,
    ArtifactKey,
    ArtifactRecord,
    ArtifactValue,
    AxisAuthority,
    AxisDescriptor,
    AxisRole,
    CategoryDomain,
    InertMetadata,
    LeafAuthority,
    LeafDescriptor,
    LoadState,
    PersistencePolicy,
    ReplayRouteIdentity,
    ResultRetention,
    SolutionSource,
    SolverIdentity,
    TreePath,
)
from lcm.typing import RegimeName

if TYPE_CHECKING:
    # A value of the closed artifact contract: a scalar, an enumeration member, a
    # class, a contract record, or a tuple, frozenset or mapping of these.
    type ArtifactContractValue = (
        bool
        | int
        | float
        | complex
        | str
        | bytes
        | Fraction
        | type[ArtifactValue]
        | ArtifactContractDataclass
        | tuple[ArtifactContractValue, ...]
        | frozenset[ArtifactContractValue]
        | frozendict[str, ArtifactContractValue]
        | frozendict[TreePath, ArtifactContractValue]
        | frozendict[tuple[int, str], ArtifactContractValue]
        | frozendict[ArtifactRef, ArtifactContractValue]
        | None
    )
else:
    # The comparison answers `False` for any value outside the closed contract,
    # including plugin objects, without running their code; the claw checks nothing
    # here.
    type ArtifactContractValue = object

# Registered at import time by engine modules; a frozen snapshot that a
# registration replaces under the lock, so a reader never sees a partial update.
_TRUSTED_ARTIFACT_STATIC_DATACLASSES_LOCK = Lock()
_TRUSTED_ARTIFACT_STATIC_DATACLASSES: tuple[
    tuple[type[ArtifactRecord], tuple[str, ...]], ...
] = ()
_INERT_ARTIFACT_STATIC_SCALAR_TYPES = (
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
)


# `type(x) is C` excludes subclasses, so an exact container in a value grammar
# `T | C[T]` is its `C[T]` member; the checker cannot express an exact type and
# widens the check through protocol members of `T`.
def _is_exact_tuple[T](value: T | tuple[T, ...]) -> TypeGuard[tuple[T, ...]]:
    """Return whether `value` is exactly a tuple, without running its class code."""
    return type(value) is tuple


def _is_exact_frozenset[T](value: T | frozenset[T]) -> TypeGuard[frozenset[T]]:
    """Return whether `value` is exactly a frozenset, without running its class code."""
    return type(value) is frozenset


def _is_exact_frozendict[T](value: T | frozendict[T, T]) -> TypeGuard[frozendict[T, T]]:
    """Return whether `value` is exactly a frozendict, running none of its code."""
    return type(value) is frozendict


def _artifact_static_metadata_field_names(
    cls: type[ArtifactValue],
) -> tuple[str, ...] | None:
    """Look up a trusted class by identity without invoking metaclass equality."""
    for registered, field_names in _TRUSTED_ARTIFACT_STATIC_DATACLASSES:
        if cls is registered:
            return field_names
    return None


def _register_artifact_static_metadata_dataclass(
    *, cls: type[ArtifactRecord], field_names: tuple[str, ...]
) -> None:
    """Register one engine-owned frozen dataclass for inert metadata snapshots."""
    global _TRUSTED_ARTIFACT_STATIC_DATACLASSES  # noqa: PLW0603 - snapshot replaced under the lock
    params = getattr(cls, "__dataclass_params__", None)
    if not dataclasses.is_dataclass(cls) or params is None or not params.frozen:
        raise TypeError(
            "Artifact static metadata registrations must be frozen dataclasses."
        )
    if type(field_names) is not tuple or any(
        type(name) is not str or not name for name in field_names
    ):
        raise TypeError("Artifact static metadata field names must be exact strings.")
    actual_fields = tuple(field.name for field in dataclasses.fields(cls))
    if actual_fields != field_names:
        raise ValueError(
            "Artifact static metadata registration fields differ from class."
        )
    with _TRUSTED_ARTIFACT_STATIC_DATACLASSES_LOCK:
        previous = _artifact_static_metadata_field_names(cls)
        if previous is not None and previous != field_names:
            raise ValueError(
                "Artifact static metadata class has conflicting registrations."
            )
        if previous is None:
            _TRUSTED_ARTIFACT_STATIC_DATACLASSES = (
                *_TRUSTED_ARTIFACT_STATIC_DATACLASSES,
                (cls, field_names),
            )


def _snapshot_inert_pytree_metadata(  # noqa: C901
    *, value: ArtifactValue, active_ids: frozenset[int] = frozenset()
) -> InertMetadata:
    """Own one closed-grammar static value without reducers or user constructors.

    `active_ids` holds the containers on the descent path.
    """
    value_type = type(value)
    if any(value_type is allowed for allowed in _INERT_ARTIFACT_STATIC_SCALAR_TYPES):
        return cast("InertMetadata", value)
    if value_type is Fraction:
        fraction = cast("Fraction", value)
        numerator = fraction.numerator
        denominator = fraction.denominator
        if (
            type(numerator) is not int
            or type(denominator) is not int
            or denominator == 0
        ):
            raise TypeError("Artifact PyTree Fraction metadata is non-canonical.")
        canonical = Fraction(numerator, denominator)
        if canonical.numerator != numerator or canonical.denominator != denominator:
            raise TypeError(
                "Artifact PyTree Fraction metadata must already be normalized."
            )
        return canonical

    field_names = _artifact_static_metadata_field_names(value_type)
    if value_type is not tuple and value_type is not frozenset and field_names is None:
        raise TypeError(
            "Artifact PyTree static metadata has unsupported exact type "
            f"{value_type.__name__!r}."
        )
    marker = id(value)
    if marker in active_ids:
        raise TypeError("Artifact PyTree static metadata must be acyclic.")
    inner = active_ids | {marker}
    if _is_exact_tuple(value):
        return tuple(
            _snapshot_inert_pytree_metadata(value=item, active_ids=inner)
            for item in value
        )
    if _is_exact_frozenset(value):
        return frozenset(
            _snapshot_inert_pytree_metadata(value=item, active_ids=inner)
            for item in value
        )
    if field_names is None:
        raise TypeError("Artifact static metadata registration disappeared.")
    owned = object.__new__(value_type)
    for name in field_names:
        object.__setattr__(
            owned,
            name,
            _snapshot_inert_pytree_metadata(
                value=object.__getattribute__(value, name),
                active_ids=inner,
            ),
        )
    return cast("ArtifactRecord", owned)


def _same_inert_pytree_metadata(  # noqa: C901, PLR0911
    *, actual: ArtifactValue, expected: InertMetadata
) -> bool:
    """Compare validated static values with exact types and no custom equality."""
    actual_type = type(actual)
    if actual_type is not type(expected):
        return False
    if actual_type is float:
        return struct.pack("!d", cast("float", actual)) == struct.pack(
            "!d", cast("float", expected)
        )
    if actual_type is complex:
        actual_complex = cast("complex", actual)
        expected_complex = cast("complex", expected)
        return struct.pack(
            "!dd", actual_complex.real, actual_complex.imag
        ) == struct.pack("!dd", expected_complex.real, expected_complex.imag)
    if any(actual_type is allowed for allowed in (type(None), bool, int, str, bytes)):
        return bool(actual == expected)
    if actual_type is Fraction:
        actual_fraction = cast("Fraction", actual)
        expected_fraction = cast("Fraction", expected)
        return (
            actual_fraction.numerator == expected_fraction.numerator
            and actual_fraction.denominator == expected_fraction.denominator
        )
    # The exact types are equal here; each is narrowed on its own for the checker.
    if _is_exact_tuple(actual) and _is_exact_tuple(expected):
        return len(actual) == len(expected) and all(
            _same_inert_pytree_metadata(
                actual=actual_item,
                expected=expected_item,
            )
            for actual_item, expected_item in zip(actual, expected, strict=True)
        )
    if _is_exact_frozenset(actual) and _is_exact_frozenset(expected):
        unmatched = list(expected)
        for actual_item in actual:
            for index, expected_item in enumerate(unmatched):
                if _same_inert_pytree_metadata(
                    actual=actual_item,
                    expected=expected_item,
                ):
                    unmatched.pop(index)
                    break
            else:
                return False
        return not unmatched
    field_names = _artifact_static_metadata_field_names(actual_type)
    if field_names is None:
        raise TypeError("Artifact PyTree static metadata escaped validation.")
    return all(
        _same_inert_pytree_metadata(
            actual=object.__getattribute__(actual, name),
            expected=object.__getattribute__(expected, name),
        )
        for name in field_names
    )


class ReplayMode(StrEnum):
    """How a regime's simulation obtains each period's decision."""

    EXACT_REPLAY = "exact_replay"
    """The retained replay artifact names the decision the solve took;
    simulation replays it and never runs the grid argmax."""

    VALID_RECOMPUTATION = "valid_recomputation"
    """Simulation recomputes the decision on the grid, refined by a published
    read where the route declares one."""

    UNSUPPORTED = "unsupported"
    """The solve's decision cannot be reproduced in simulation, so simulating
    the regime is refused."""


@dataclass(frozen=True, order=True, kw_only=True)
class ArtifactRef:
    """Address of one artifact in a solution cell of one step and regime."""

    step: int
    """Step of the solution cell; see `Model.step_of`."""
    regime: RegimeName
    """Name of the regime of the solution cell."""
    key: ArtifactKey
    """Versioned identity of the artifact schema."""

    def __post_init__(self) -> None:
        if type(self.step) is not int:
            raise TypeError("ArtifactRef.step must be an exact int.")
        if self.step < 0:
            raise ValueError("ArtifactRef.step must be non-negative.")
        if type(self.regime) is not str:
            raise TypeError("ArtifactRef.regime must be an exact str.")
        if not self.regime:
            raise ValueError("ArtifactRef.regime must not be empty.")
        if type(self.key) is not ArtifactKey:
            raise TypeError("ArtifactRef.key must be an exact ArtifactKey.")


class OmissionReason(StrEnum):
    """Why an otherwise identifiable solution artifact is absent."""

    NOT_APPLICABLE = "not_applicable"
    NOT_REQUESTED = "not_requested"
    UNSUPPORTED = "unsupported"
    NOT_PERSISTED = "not_persisted"


@dataclass(frozen=True, order=True, kw_only=True)
class ValueArraySchema:
    """Logical identity of one stored value-function array.

    ``axis_names`` names the canonical state axes in order and then the
    trailing ``"member"`` axis. The schema is
    deliberately lightweight: it describes an in-memory result array without
    importing any engine-private grid or layout type.
    """

    shape: tuple[int, ...]
    """Exact array shape."""
    dtype: str
    """NumPy dtype name."""
    axis_names: tuple[str, ...]
    """Canonical axis name behind each array dimension, in order."""
    named_axes: tuple[AxisDescriptor, ...] = ()
    """Resolved grid coordinates in the same order as the value dimensions."""
    categorical_domains: frozendict[str, CategoryDomain] = frozendict({})
    """Labels and ordering for discrete state axes."""

    def __post_init__(self) -> None:
        if any(size < 0 for size in self.shape):
            raise ValueError("ValueArraySchema.shape entries must be non-negative.")
        if not self.dtype:
            raise ValueError("ValueArraySchema.dtype must not be empty.")
        if len(self.axis_names) != len(self.shape):
            raise ValueError(
                "ValueArraySchema.axis_names must name every array dimension."
            )
        if self.named_axes:
            if tuple((axis.name, axis.length) for axis in self.named_axes) != tuple(
                zip(self.axis_names, self.shape, strict=True)
            ):
                raise ValueError(
                    "ValueArraySchema named axes must match names and shape."
                )
            if any(len(axis.coordinates) != axis.length for axis in self.named_axes):
                raise ValueError("ValueArraySchema requires every grid coordinate.")
        self._validate_domains()

    def _validate_domains(self) -> None:
        """Match every declared category domain to the corresponding axis."""
        if type(self.categorical_domains) is not frozendict:
            raise TypeError(
                "ValueArraySchema.categorical_domains must be a frozendict."
            )
        domains = self.categorical_domains
        if not domains.keys() <= set(self.axis_names):
            raise ValueError("ValueArraySchema categorical domains must name axes.")
        for axis in self.named_axes:
            if (
                axis.role is AxisRole.STATE
                and axis.name in domains
                and axis.coordinates != domains[axis.name].codes
            ):
                raise ValueError(
                    "ValueArraySchema category codes must match coordinates."
                )


@dataclass(frozen=True, kw_only=True)
class SolutionMetadata:
    """In-memory identity and retention facts for one solve.

    ``model_fingerprint`` binds either the durable semantics or an ephemeral
    model instance. ``model_instance_id`` guards in-memory consumption;
    ephemeral results always require the producing instance. ``params_fingerprint``
    binds the result to the canonical solve parameters used by that solve.
    """

    retention: ResultRetention
    """The retention the solve was requested with."""
    n_steps: int
    """Number of steps: the model's periods times the stages of a period."""
    regime_names: tuple[RegimeName, ...]
    """Names of every regime, in model order."""
    # Callers pass any mappings; `__post_init__` stores read-only copies of them.
    solver_types: frozendict[RegimeName, str]
    """Qualified class name of each regime's solver."""
    model_instance_id: str
    """Token of the producing model instance; guards in-memory consumption."""
    params_fingerprint: str
    """Digest of the canonical parameters the solve depends on."""
    value_schemas: frozendict[tuple[int, RegimeName], ValueArraySchema]
    """Schema of every stored value array, keyed by step and regime."""
    model_fingerprint: str = "0" * _SHA256_HEX_LENGTH
    """Model identity digest; durable results may use it after restoration."""
    durable_identity: bool = True
    """Whether this result has a persistable semantic model identity."""
    solver_identities: frozendict[RegimeName, SolverIdentity] = frozendict({})
    """Package-owned identity of each regime's solver."""
    replay_routes: frozendict[RegimeName, ReplayRouteIdentity | None] = frozendict({})
    """Durable identity of each regime's replay route."""
    artifact_descriptors: frozendict[ArtifactRef, ArtifactDescriptor] = frozendict({})
    """Descriptor of every artifact the solve accounted for, present or omitted."""
    source: SolutionSource = SolutionSource.IN_MEMORY
    """Whether the result lives in the producing process or was restored."""
    pylcm_version: str = PYLCM_VERSION
    """The pylcm release that produced the result."""
    solver_api_version: int = SOLVER_API_VERSION
    """The public solver API version of that release."""
    solution_schema_version: int = SOLUTION_SCHEMA_VERSION
    """Version of the result container's schema."""

    def __post_init__(self) -> None:  # noqa: C901, PLR0912
        if self.n_steps < 1:
            raise ValueError("SolutionMetadata.n_steps must be positive.")
        if type(self.pylcm_version) is not str or not self.pylcm_version:
            raise ValueError("SolutionMetadata.pylcm_version must be a non-empty str.")
        if self.solution_schema_version < 1:
            raise ValueError(
                "SolutionMetadata.solution_schema_version must be at least 1."
            )
        if self.solver_api_version < 1:
            raise ValueError("SolutionMetadata.solver_api_version must be at least 1.")
        for name in (
            "solver_types",
            "value_schemas",
            "solver_identities",
            "replay_routes",
            "artifact_descriptors",
        ):
            if type(getattr(self, name)) is not frozendict:
                raise TypeError(f"SolutionMetadata.{name} must be a frozendict.")
        if set(self.solver_types) != set(self.regime_names):
            raise ValueError(
                "SolutionMetadata.solver_types must cover exactly regime_names."
            )
        if not self.model_instance_id:
            raise ValueError("SolutionMetadata.model_instance_id must not be empty.")
        if type(self.durable_identity) is not bool:
            raise TypeError("SolutionMetadata.durable_identity must be an exact bool.")
        if len(self.params_fingerprint) != _SHA256_HEX_LENGTH or any(
            character not in "0123456789abcdef" for character in self.params_fingerprint
        ):
            raise ValueError(
                "SolutionMetadata.params_fingerprint must be a lowercase SHA-256 "
                "hex digest."
            )
        if len(self.model_fingerprint) != _SHA256_HEX_LENGTH or any(
            character not in "0123456789abcdef" for character in self.model_fingerprint
        ):
            raise ValueError(
                "SolutionMetadata.model_fingerprint must be a lowercase SHA-256 "
                "hex digest."
            )
        if any(
            type(coordinate) is not tuple
            or len(coordinate) != 2  # noqa: PLR2004
            or type(coordinate[0]) is not int
            or coordinate[0] < 0
            or coordinate[0] >= self.n_steps
            or type(coordinate[1]) is not str
            or coordinate[1] not in self.regime_names
            for coordinate in self.value_schemas
        ):
            raise ValueError(
                "SolutionMetadata.value_schemas contains an invalid coordinate."
            )
        identities = self.solver_identities or frozendict(
            {
                regime: SolverIdentity(
                    plugin_id=solver_type,
                    plugin_version="unversioned",
                    solver_api_version=self.solver_api_version,
                )
                for regime, solver_type in self.solver_types.items()
            }
        )
        if set(identities) != set(self.regime_names):
            raise ValueError(
                "SolutionMetadata.solver_identities must cover exactly regime_names."
            )
        routes = self.replay_routes
        if routes and set(routes) != set(self.regime_names):
            raise ValueError(
                "SolutionMetadata.replay_routes must cover exactly regime_names."
            )
        if any(
            type(ref) is not ArtifactRef
            or ref.regime not in self.regime_names
            or ref.step < 0
            or ref.step >= self.n_steps
            or type(descriptor) is not ArtifactDescriptor
            or not _same_exact_artifact_contract(
                actual=ref.key,
                expected=descriptor.key,
            )
            for ref, descriptor in self.artifact_descriptors.items()
        ):
            raise ValueError(
                "SolutionMetadata.artifact_descriptors keys must address each "
                "descriptor's ArtifactKey."
            )
        object.__setattr__(self, "solver_identities", identities)


_ARTIFACT_CONTRACT_ENUM_TYPES = (
    LoadState,
    ArtifactChannel,
    PersistencePolicy,
    SolutionSource,
    ResultRetention,
    AxisRole,
    ReplayMode,
    OmissionReason,
)
# A record of the closed artifact contract, compared field by field.
type ArtifactContractDataclass = (
    ArtifactKey
    | SolverIdentity
    | ReplayRouteIdentity
    | CategoryDomain
    | AxisDescriptor
    | AxisAuthority
    | LeafDescriptor
    | LeafAuthority
    | ArtifactDescriptor
    | ArtifactRef
    | ValueArraySchema
    | SolutionMetadata
)

_ARTIFACT_CONTRACT_DATACLASS_FIELDS: tuple[
    tuple[type[ArtifactContractDataclass], tuple[str, ...]], ...
] = (
    (ArtifactKey, ("type_id", "schema_version")),
    (
        SolverIdentity,
        ("plugin_id", "plugin_version", "solver_api_version"),
    ),
    (ReplayRouteIdentity, ("route_id", "route_version")),
    (CategoryDomain, ("labels", "codes", "ordered")),
    (AxisDescriptor, ("name", "length", "role", "coordinates")),
    (AxisAuthority, ("name", "length", "role", "coordinates")),
    (LeafDescriptor, ("path", "shape", "dtype", "axis_names")),
    (
        LeafAuthority,
        ("path", "runtime_type", "shape", "dtype", "axis_names"),
    ),
    (
        ArtifactDescriptor,
        (
            "key",
            "channel",
            "persistence",
            "payload_type_id",
            "payload_version",
            "leaf_descriptors",
            "named_axes",
            "state_roles",
            "action_roles",
            "categorical_domains",
            "required_for",
            "required",
        ),
    ),
    (ArtifactRef, ("step", "regime", "key")),
    (ValueArraySchema, ("shape", "dtype", "axis_names")),
    (
        SolutionMetadata,
        (
            "retention",
            "n_steps",
            "regime_names",
            "solver_types",
            "model_instance_id",
            "params_fingerprint",
            "value_schemas",
            "model_fingerprint",
            "durable_identity",
            "solver_identities",
            "replay_routes",
            "artifact_descriptors",
            "source",
            "pylcm_version",
            "solver_api_version",
            "solution_schema_version",
        ),
    ),
)


def _artifact_contract_dataclass_fields(
    cls: type[ArtifactContractValue],
) -> tuple[str, ...] | None:
    """Look up one contract wrapper by class identity."""
    for registered, field_names in _ARTIFACT_CONTRACT_DATACLASS_FIELDS:
        if cls is registered:
            return field_names
    return None


def _same_exact_artifact_contract(  # noqa: C901, PLR0911, PLR0912
    *,
    actual: ArtifactContractValue,
    expected: ArtifactContractValue,
    _active_pairs: frozenset[tuple[int, int]] = frozenset(),
) -> bool:
    """Compare the closed artifact contract without weak or user-defined equality.

    `_active_pairs` holds the compared pairs on the descent path.
    """
    actual_type = type(actual)
    expected_type = type(expected)
    if actual_type is not expected_type:
        return False
    if actual_type is float:
        return struct.pack("!d", cast("float", actual)) == struct.pack(
            "!d", cast("float", expected)
        )
    if actual_type is complex:
        actual_complex = cast("complex", actual)
        expected_complex = cast("complex", expected)
        return struct.pack(
            "!dd", actual_complex.real, actual_complex.imag
        ) == struct.pack("!dd", expected_complex.real, expected_complex.imag)
    if any(
        actual_type is scalar_type
        for scalar_type in (type(None), bool, int, str, bytes)
    ):
        return bool(actual == expected)
    if any(actual_type is enum_type for enum_type in _ARTIFACT_CONTRACT_ENUM_TYPES):
        return actual is expected
    if isinstance(actual, type):
        return actual is expected
    if actual_type is Fraction:
        try:
            actual_fraction = _snapshot_inert_pytree_metadata(
                value=cast("Fraction", actual)
            )
            expected_fraction = _snapshot_inert_pytree_metadata(
                value=cast("Fraction", expected)
            )
        except TypeError:
            return False
        return _same_inert_pytree_metadata(
            actual=actual_fraction,
            expected=expected_fraction,
        )

    field_names = _artifact_contract_dataclass_fields(actual_type)
    if (
        actual_type is not frozendict
        and actual_type is not tuple
        and actual_type is not frozenset
        and field_names is None
    ):
        return False
    marker = (id(actual), id(expected))
    if marker in _active_pairs:
        return False
    _active_pairs = _active_pairs | {marker}
    # The exact types are equal here; each is narrowed on its own for the checker.
    if _is_exact_frozendict(actual) and _is_exact_frozendict(expected):
        # Own names: `expected` is a tuple or frozenset in the branches below.
        actual_mapping, expected_mapping = actual, expected
        actual_items = tuple(
            actual_mapping.items()  # noqa: MOR002 - pairs are matched regardless of order
        )
        unmatched = list(
            expected_mapping.items()  # noqa: MOR002 - pairs are matched regardless of order
        )
        if len(actual_items) != len(unmatched):
            return False
        for actual_key, actual_value in actual_items:
            for index, (expected_key, expected_value) in enumerate(unmatched):
                if _same_exact_artifact_contract(
                    actual=actual_key,
                    expected=expected_key,
                    _active_pairs=_active_pairs,
                ) and _same_exact_artifact_contract(
                    actual=actual_value,
                    expected=expected_value,
                    _active_pairs=_active_pairs,
                ):
                    unmatched.pop(index)
                    break
            else:
                return False
        return not unmatched
    if _is_exact_tuple(actual) and _is_exact_tuple(expected):
        actual_entries: tuple[ArtifactContractValue, ...] = actual
        expected_entries: tuple[ArtifactContractValue, ...] = expected
        return len(actual_entries) == len(expected_entries) and all(
            _same_exact_artifact_contract(
                actual=actual_item,
                expected=expected_item,
                _active_pairs=_active_pairs,
            )
            for actual_item, expected_item in zip(
                actual_entries, expected_entries, strict=True
            )
        )
    if _is_exact_frozenset(actual) and _is_exact_frozenset(expected):
        expected_members: frozenset[ArtifactContractValue] = expected
        unmatched = list(expected_members)  # noqa: MOR006 - members are matched regardless of order
        for actual_item in actual:
            for index, expected_item in enumerate(unmatched):
                if _same_exact_artifact_contract(
                    actual=actual_item,
                    expected=expected_item,
                    _active_pairs=_active_pairs,
                ):
                    unmatched.pop(index)
                    break
            else:
                return False
        return not unmatched
    if field_names is None:
        return False
    return all(
        _same_exact_artifact_contract(
            actual=object.__getattribute__(actual, name),
            expected=object.__getattribute__(expected, name),
            _active_pairs=_active_pairs,
        )
        for name in field_names
    )
