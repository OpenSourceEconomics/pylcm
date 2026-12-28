"""Versioned, atomic persistence for complete labelled solution results.

The archive contains JSON metadata and numerical HDF5 datasets only.  Every
value or artifact leaf has its own address and checksum; no model, callable,
plugin object, Python class, or executable code is serialized.
"""

# Archive parsing deliberately translates every low-level validation failure into the
# public persistence exceptions at its trust boundary.
# ruff: noqa: TRY301

import collections
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import weakref
from collections.abc import Generator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, cast

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from beartype.roar import BeartypeCallHintViolation
from h5py import h5o  # ty: ignore[missing-module-member] - compiled extension, no stub

# JAX exposes no public way to restore the weak type a solve published.
from jax._src.lax.lax import _convert_element_type

from _lcm import version as _version
from _lcm.dtypes import CanonicalArrayWriter
from _lcm.solution.host_values import admit_values_on_devices, value_storage_error
from _lcm.solution.result_snapshot import (
    snapshot_artifact_authorities,
    snapshot_artifact_store,
    snapshot_omissions,
    snapshot_solution_metadata,
    snapshot_value_store,
)
from _lcm.solution.solver_diagnostics import diagnostics_template_snapshot
from _lcm.typing import (
    ArtifactPayload,
    FrozenJSONValue,
    HostArray,
    JSONScalar,
    JSONValue,
    ReadOnlyHostArray,
    SimulationPolicy,
    SolutionResultBoundary,
    UncheckedArtifact,
    ValueND,
)
from _lcm.utils.containers import freeze_json, in_message_order
from _lcm.utils.error_messages import format_messages
from lcm._solver_api.authority import _ArrayCopier
from lcm._solver_api.shared_cache import SharedCache
from lcm._solver_api.stores import ArtifactStoreBoundary, ValueStoreBoundary
from lcm.exceptions import (
    IncompatibleSolutionError,
    SolutionIntegrityError,
    ValueStorageError,
)
from lcm.solver_api import (
    SIMULATION_POLICY,
    SOLUTION_FORMAT_VERSION,
    SOLUTION_SCHEMA_VERSION,
    SOLVER_API_VERSION,
    SOLVER_DIAGNOSTICS,
    ArtifactAuthority,
    ArtifactChannel,
    ArtifactDescriptor,
    ArtifactKey,
    ArtifactRef,
    ArtifactStore,
    AxisDescriptor,
    AxisRole,
    CategoryDomain,
    LeafDescriptor,
    LoadState,
    OmissionReason,
    PersistencePolicy,
    ReplayRouteIdentity,
    ResultRetention,
    SolutionMetadata,
    SolutionResult,
    SolutionSource,
    SolverIdentity,
    ValueArraySchema,
    ValueStore,
    _CanonicalArtifactPayload,
    _CanonicalArtifactTemplate,
    _canonicalize_artifact_payload_snapshot,
    _copy_artifact_array_leaf,
    _LazyEntry,
    _normalize_jax_tree_path,
    _reconstruct_artifact_from_template_snapshot,
    _same_exact_artifact_contract,
    _snapshot_artifact_template_once,
)
from lcm.typing import FloatND, RegimeName

type _ArtifactStores = tuple[tuple[ArtifactChannel, ArtifactStoreBoundary], ...]

if TYPE_CHECKING:
    type _UncheckedStores = _ArtifactStores
else:
    # _snapshot_solution_for_save checks each caller-supplied store before
    # looking at its entries. A decorator must not traverse those inputs.
    type _UncheckedStores = object  # noqa: PAN001 - runtime fallback, explained in the comment above


class _Unloaded(Enum):
    """Marks a lazy entry whose payload has not been read yet."""

    UNLOADED = auto()


_MANIFEST_DATASET: Final = "manifest"
_PAYLOAD_GROUP: Final = "payloads"
_UNLOADED: Final = _Unloaded.UNLOADED
_PAYLOAD_ADDRESS_LENGTH: Final = 8
_SHA256_HEX_LENGTH: Final = 64
PYLCM_VERSION: Final = _version.__version__


def _require_exact_str(*, value: JSONValue, label: str) -> str:
    """Return one exact JSON string or raise an archive-integrity error."""
    if type(value) is not str:
        raise SolutionIntegrityError(f"Persisted {label} is not an exact string.")
    return value


def _require_nonempty_exact_str(*, value: JSONValue, label: str) -> str:
    """Return one nonempty exact JSON string."""
    result = _require_exact_str(value=value, label=label)
    if not result:
        raise SolutionIntegrityError(f"Persisted {label} is empty.")
    return result


def _require_exact_list(*, value: JSONValue, label: str) -> tuple[JSONValue, ...]:
    """Return one exact JSON list, a decoded `list` or a frozen `tuple`, as a tuple."""
    if type(value) is not list and type(value) is not tuple:
        raise SolutionIntegrityError(f"Persisted {label} is not an exact list.")
    return tuple(value)


def _require_nonnegative_exact_int(*, value: JSONValue, label: str) -> int:
    """Return one nonnegative exact JSON integer."""
    if type(value) is not int or value < 0:
        raise SolutionIntegrityError(
            f"Persisted {label} is not a nonnegative exact integer."
        )
    return value


def _require_positive_exact_int(*, value: JSONValue, label: str) -> int:
    """Return one positive exact JSON integer."""
    result = _require_nonnegative_exact_int(value=value, label=label)
    if result == 0:
        raise SolutionIntegrityError(f"Persisted {label} is not positive.")
    return result


def _require_exact_bool(*, value: JSONValue, label: str) -> bool:
    """Return one exact JSON Boolean."""
    if type(value) is not bool:
        raise SolutionIntegrityError(f"Persisted {label} is not an exact Boolean.")
    return value


def _require_exact_json_scalar(*, value: JSONValue, label: str) -> JSONScalar:
    """Return one finite exact JSON scalar without truthy-type coercion."""
    if not any(type(value) is allowed for allowed in (bool, int, float, str)):
        raise SolutionIntegrityError(f"Persisted {label} is not an exact JSON scalar.")
    if type(value) is float and not math.isfinite(value):
        raise SolutionIntegrityError(f"Persisted {label} is not finite.")
    return cast("JSONScalar", value)


def _require_exact_dict(*, value: JSONValue, label: str) -> frozendict[str, JSONValue]:
    """Return one exact JSON object with exact string keys as a frozendict."""
    if (type(value) is not dict and type(value) is not frozendict) or any(
        type(key) is not str for key in value
    ):
        raise SolutionIntegrityError(f"Persisted {label} is not an exact object.")
    return frozendict(value)


def _require_exact_str_mapping(*, value: JSONValue, label: str) -> frozendict[str, str]:
    """Return one exact JSON string-to-string mapping."""
    raw = _require_exact_dict(value=value, label=label)
    strings = {key: item for key, item in raw.items() if type(item) is str}
    if len(strings) != len(raw):
        raise SolutionIntegrityError(
            f"Persisted {label} does not contain exact string values."
        )
    return frozendict(strings)


def _exact_ints(
    *, values: tuple[JSONValue, ...], nonnegative: bool
) -> tuple[int, ...] | None:
    """Return `values` as exact integers, or `None` if one is not one."""
    ints = tuple(
        value
        for value in values
        if type(value) is int and (not nonnegative or value >= 0)
    )
    return ints if len(ints) == len(values) else None


def _exact_shape(*, value: JSONValue, label: str) -> tuple[int, ...]:
    """Return one exact nonnegative JSON shape."""
    shape = _exact_ints(
        values=_require_exact_list(value=value, label=label), nonnegative=True
    )
    if shape is None:
        raise SolutionIntegrityError(
            f"Persisted {label} is not an exact nonnegative shape."
        )
    return shape


def _require_numeric_dtype(*, value: JSONValue, label: str) -> str:
    """Return one exact numerical-or-Boolean NumPy dtype string."""
    dtype_string = _require_nonempty_exact_str(value=value, label=label)
    try:
        dtype = np.dtype(dtype_string)
    except (TypeError, ValueError) as error:
        raise SolutionIntegrityError(
            f"Persisted {label} is not a valid NumPy dtype."
        ) from error
    if not (np.issubdtype(dtype, np.number) or np.issubdtype(dtype, np.bool_)):
        raise SolutionIntegrityError(f"Persisted {label} is not numerical or Boolean.")
    return dtype_string


def _require_sha256(*, value: JSONValue, label: str) -> str:
    """Return one exact lowercase SHA-256 hex digest."""
    digest = _require_exact_str(value=value, label=label)
    if len(digest) != _SHA256_HEX_LENGTH or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise SolutionIntegrityError(f"Persisted {label} is not a SHA-256 digest.")
    return digest


def _json_object_without_duplicate_keys(
    pairs: list[tuple[str, JSONValue]],  # noqa: IMM001 - `json.loads` passes the pairs as a list
) -> frozendict[str, JSONValue]:
    """Build one JSON object while rejecting duplicate names."""
    result: dict[str, JSONValue] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object field {key!r}")
        result[key] = value
    return frozendict(result)


@dataclass(frozen=True, slots=True, kw_only=True)
class _LoadedEntryPayload:
    """Private numerical state and optional callback-free reconstruction plan."""

    leaves: tuple[jax.Array, ...]
    template_snapshot: _CanonicalArtifactTemplate | None


@dataclass  # noqa: IMM004 - holds a lazy entry's loaded payload behind its locks
class _EntryCache:
    """Mutable synchronization state hidden behind one frozen lazy handle."""

    value: _LoadedEntryPayload | Literal[_Unloaded.UNLOADED] = _UNLOADED
    lock: threading.Lock = field(default_factory=threading.Lock)
    """Brief cache peek/publication lock; never spans admission or allocation."""
    materialization_lock: threading.Lock = field(default_factory=threading.Lock)
    """Serialize first materialization while leaving cache observation available."""


@dataclass(frozen=True, kw_only=True)
class _PreparedPayload:
    """One payload copied into a stable numerical representation before writing."""

    identity: frozendict[str, JSONValue]
    payload_kind: str
    leaf_paths: tuple[tuple[str, ...], ...]
    leaves: tuple[ReadOnlyHostArray, ...]


@dataclass(frozen=True, kw_only=True)
class _SaveSnapshot:
    """Complete immutable-by-ownership snapshot consumed by the archive writer."""

    metadata: frozendict[str, FrozenJSONValue]
    values: tuple[_PreparedPayload, ...]
    artifacts: tuple[_PreparedPayload, ...]
    omissions: tuple[tuple[ArtifactRef, OmissionReason], ...]
    reused_artifacts: tuple[ArtifactRef, ...] = ()
    """Artifacts already in the archive that its manifest lists as they are."""


@dataclass(frozen=True, kw_only=True)
class _SaveEnvelope:
    """Engine-owned copy of every caller field inspected during save preflight."""

    metadata: SolutionMetadata
    values: ValueStoreBoundary
    stores: _ArtifactStores
    omissions: frozendict[ArtifactRef, OmissionReason]
    authorities: frozendict[ArtifactRef, ArtifactAuthority]


@dataclass(frozen=True, kw_only=True)
class _LeafRecord:
    """One payload leaf as its manifest entry describes it."""

    dataset: str
    path: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: str
    identity: frozendict[str, FrozenJSONValue]
    sha256: str


@dataclass(frozen=True, kw_only=True)
class _WrittenPayload:
    """One payload this process has just written, and its manifest entry."""

    address: str
    """Payload group of the payload in the archive."""
    channel: JSONValue
    """The `channel` of the payload's identity; `None` for a value."""
    leaves: tuple[_LeafRecord, ...]
    """The payload's leaves as its manifest entry describes them."""
    entry: frozendict[str, FrozenJSONValue]
    """The manifest entry, serialised into the archive manifest."""


@dataclass(frozen=True, kw_only=True)
class _LazyHdf5Entry(_LazyEntry):
    """One independently addressed and checksummed archive payload."""

    path: Path
    address: str
    label: str
    payload_kind: str
    identity: frozendict[str, FrozenJSONValue]
    leaves: tuple[_LeafRecord, ...]
    standard_template_snapshot: _CanonicalArtifactTemplate | None = None
    """Reconstruction plan of a pylcm-owned payload whose layout its descriptor
    fixes completely, so it reads back without a model; `None` for every
    payload that needs the consuming model's template."""
    _cache: _EntryCache = field(default_factory=_EntryCache, repr=False, compare=False)
    host_copies: SharedCache[jax.sharding.Sharding, jax.Array] = field(
        default_factory=SharedCache, repr=False, compare=False
    )
    """The value's pinned host copies, shared by every model that simulates it."""

    @property
    def load_state(self) -> LoadState:
        """Return the current state without opening the archive."""
        return (
            LoadState.UNLOADED if self._cache.value is _UNLOADED else LoadState.LOADED
        )

    def materialize(
        self, *, template: UncheckedArtifact | None = None
    ) -> ArtifactPayload:
        """Load through the compatibility path that accepts a template object."""
        if template is None and self.standard_template_snapshot is not None:
            return self._materialize(
                template=None,
                template_snapshot=self.standard_template_snapshot,
                array_copier=None,
            )[0]
        return self._materialize(
            template=template, template_snapshot=None, array_copier=None
        )[0]

    def materialize_from_template_snapshot[C: _ArrayCopier | None](
        self,
        *,
        template_snapshot: _CanonicalArtifactTemplate,
        array_copier: C,
        host_uploads: bool = False,
    ) -> tuple[ArtifactPayload, C]:
        """Load a PyTree directly from its model-authoritative cached declaration."""
        if type(template_snapshot) is not _CanonicalArtifactTemplate:
            raise TypeError("Lazy materialization requires an exact template snapshot.")
        return self._materialize(
            template=None,
            template_snapshot=template_snapshot,
            array_copier=array_copier,
            host_uploads=host_uploads,
        )

    def _materialize[C: _ArrayCopier | None](  # noqa: C901, PLR0912
        self,
        *,
        template: UncheckedArtifact | None,
        template_snapshot: _CanonicalArtifactTemplate | None,
        array_copier: C,
        host_uploads: bool = False,
    ) -> tuple[ArtifactPayload, C]:
        """Cache private numerical state and return a fresh detached graph.

        Admission may snapshot every native cache. Hold only the separate load
        lock across callbacks, never a cache peek/publication lock, so concurrent
        entries cannot invert observation locks. The owner stays call-local: with
        `host_uploads` it admits the uploads into this entry's cache, and it
        admits every detached copy; it comes back with the graph.
        """
        if (
            self.payload_kind != "array"
            and array_copier is not None
            and (template_snapshot is None or not host_uploads)
        ):
            raise TypeError(
                "Owned PyTree loading requires the original snapshot and an owner "
                "that admits the uploads."
            )
        if template is not None and template_snapshot is not None:
            raise TypeError("Supply a template or a template snapshot, not both.")
        requested_snapshot = template_snapshot
        if (
            self.payload_kind != "array"
            and requested_snapshot is None
            and template is not None
        ):
            requested_snapshot, _containers, _ = _snapshot_artifact_template_once(
                template=template,
                payload_runtime_type=(
                    jax.Array if isinstance(template, jax.Array) else type(template)
                ),
                array_copier=None,
            )

        with self._cache.materialization_lock:
            with self._cache.lock:
                cached = self._cache.value
            if cached is _UNLOADED:
                if self.payload_kind != "array" and requested_snapshot is None:
                    raise IncompatibleSolutionError(
                        f"Persisted {self.label} is a plugin-defined PyTree. Install "
                        "the matching plugin and replay it through Model.simulate(), "
                        "which supplies the model-authoritative template."
                    )
                arrays = _read_and_verify_leaves(
                    path=self.path,
                    label=self.label,
                    address=self.address,
                    identity=self.identity,
                    leaves=self.leaves,
                )
                if self.payload_kind == "array" and len(arrays) != 1:
                    raise SolutionIntegrityError(
                        f"Persisted {self.label} declares one array but contains "
                        f"{len(arrays)} leaves."
                    )
                if self.payload_kind != "array":
                    if requested_snapshot is None:
                        raise TypeError(
                            "A PyTree cache requires a reconstruction plan."
                        )
                    self._validate_template_snapshot(
                        template_snapshot=requested_snapshot,
                        arrays=arrays,
                    )
                uploaded: list[jax.Array] = []
                for index, array in enumerate(arrays):
                    if host_uploads:
                        leaf, array_copier = _to_jax_without_narrowing(
                            array=array,
                            label=f"{self.label} leaf {index}",
                            array_writer=array_copier,
                        )
                    else:
                        leaf, _ = _to_jax_without_narrowing(
                            array=array,
                            label=f"{self.label} leaf {index}",
                            array_writer=None,
                        )
                    uploaded.append(leaf)
                cached = _LoadedEntryPayload(
                    leaves=tuple(uploaded),
                    template_snapshot=(
                        None if self.payload_kind == "array" else requested_snapshot
                    ),
                )
                with self._cache.lock:
                    self._cache.value = cached  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state

        if type(cached) is not _LoadedEntryPayload:
            raise TypeError("Lazy payload cache contains unsupported state.")
        if self.payload_kind == "array":
            if cached.template_snapshot is not None or len(cached.leaves) != 1:
                raise TypeError("Lazy array cache is inconsistent.")
            return _copy_artifact_array_leaf(
                leaf=cached.leaves[0],
                label=self.label,
                array_copier=array_copier,
            )

        reconstruction_snapshot = (
            requested_snapshot
            if requested_snapshot is not None
            else cached.template_snapshot
        )
        if reconstruction_snapshot is None:
            raise IncompatibleSolutionError(
                f"Persisted {self.label} has no PyTree reconstruction plan."
            )
        self._validate_template_snapshot(
            template_snapshot=reconstruction_snapshot,
            arrays=cached.leaves,
        )
        fresh_leaves: list[jax.Array] = []
        for index, leaf in enumerate(cached.leaves):
            fresh, array_copier = _copy_artifact_array_leaf(
                leaf=leaf,
                label=f"{self.label} leaf {index}",
                array_copier=array_copier,
            )
            fresh_leaves.append(fresh)
        return (
            _reconstruct_artifact_from_template_snapshot(
                template_snapshot=reconstruction_snapshot,
                leaves=tuple(fresh_leaves),
            ),
            array_copier,
        )

    def _validate_template_snapshot(
        self,
        *,
        template_snapshot: _CanonicalArtifactTemplate,
        arrays: tuple[ValueND, ...] | tuple[HostArray, ...],
    ) -> None:
        """Validate one requested plan against persisted or privately cached leaves."""
        persisted_paths = tuple(leaf.path for leaf in self.leaves)
        if template_snapshot.leaf_paths != persisted_paths:
            raise IncompatibleSolutionError(
                f"Persisted {self.label} leaf paths differ from the installed "
                "route's model-authoritative template."
            )
        if len(arrays) != len(template_snapshot.leaves):
            raise IncompatibleSolutionError(
                f"Persisted {self.label} leaf count differs from the installed "
                "route's model-authoritative template."
            )
        for index, (array, expected) in enumerate(
            zip(arrays, template_snapshot.leaves, strict=True)
        ):
            if isinstance(array, jax.Array) and array.is_deleted():
                raise TypeError(f"Persisted {self.label} private leaf was deleted.")
            if tuple(getattr(array, "shape", ())) != tuple(expected.shape) or np.dtype(
                getattr(array, "dtype", None)
            ) != np.dtype(expected.dtype):
                raise IncompatibleSolutionError(
                    f"Persisted {self.label} leaf {index} differs from the installed "
                    "route's model-authoritative template."
                )

    def host_leaves(self) -> tuple[np.ndarray, ...]:
        """Read and verify every leaf without caching it or changing load state."""
        return _read_and_verify_leaves(
            path=self.path,
            label=self.label,
            address=self.address,
            identity=self.identity,
            leaves=self.leaves,
        )

    def verify(self) -> None:
        """Verify every leaf without changing load state."""
        self.host_leaves()


@dataclass(frozen=True, kw_only=True, eq=False)
class LoadedValueEntry(_LazyEntry):
    """One value of a loaded archive, read and verified anew for every reader."""

    source: _LazyHdf5Entry
    """The value's handle in the archive; reading here never fills its cache."""

    sharding: jax.sharding.Sharding
    """Device placement a read hands the value out on."""

    @property
    def load_state(self) -> LoadState:
        """Nothing of the value is kept in memory by this entry."""
        return LoadState.UNLOADED

    def device_stand_in(self) -> jax.ShapeDtypeStruct:
        """Describe the value as the array a read places on its device."""
        leaf = self.source.leaves[0]
        return jax.ShapeDtypeStruct(
            leaf.shape, np.dtype(leaf.dtype), sharding=self.sharding
        )

    def materialize(self, *, template: UncheckedArtifact | None = None) -> jax.Array:
        """Read the value, verify its checksum and place it on its device.

        Raises:
            SolutionIntegrityError: The archive cannot be read or was changed.
            IncompatibleSolutionError: The active JAX configuration would narrow it.

        """
        del template
        return self.placed(sharding=self.sharding)

    def placed(self, *, sharding: jax.sharding.Sharding) -> jax.Array:
        """Read and verify the value, and place it on `sharding`."""
        return place_stored_leaf(
            array=self.source.host_leaves()[0],
            sharding=sharding,
            weak_type=False,
            label=self.source.label,
        )


def save_solution_archive(*, solution: SolutionResultBoundary, path: Path) -> Path:
    """Write a complete solution archive through an atomic sibling file."""
    if not path.parent.is_dir():
        raise FileNotFoundError(f"Parent directory does not exist: {path.parent}")

    # A result whose solve streamed it to disk is already that archive.
    streamed = _streamed_archive_of(solution=solution)
    # Materialize, validate, and copy the entire result before creating even a
    # temporary archive.  The writer therefore cannot observe a different user
    # container or mutable array from the object that passed preflight.
    snapshot = (
        None if streamed is not None else _prepare_solution_for_save(solution=solution)
    )

    tmp_path: Path | None = None
    try:
        descriptor, tmp_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        os.close(descriptor)
        tmp_path = Path(tmp_name)
        if snapshot is None:
            shutil.copyfile(cast("Path", streamed), tmp_path)
        else:
            _write_archive(snapshot=snapshot, path=tmp_path)
        # Opened for writing without truncation: the flush needs a writable
        # handle, since Windows refuses to flush a read-only one.
        with tmp_path.open("r+b") as file_handle:
            os.fsync(file_handle.fileno())
        tmp_path.replace(path)
        directory_open_flag = getattr(os, "O_DIRECTORY", None)
        if directory_open_flag is not None:
            with contextlib.suppress(OSError):
                directory_fd = os.open(
                    path.parent,
                    os.O_RDONLY | directory_open_flag,
                )
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        tmp_path = None
        return path
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def load_solution_archive(  # noqa: C901, PLR0912, PLR0915
    *, path: Path, verify_checksums: bool
) -> SolutionResult:
    """Read archive metadata and return a lazy complete solution result."""
    if not path.is_file():
        raise FileNotFoundError(path)
    path = path.resolve()
    try:
        archive_context = h5py.File(path, "r")
    except OSError as error:
        raise SolutionIntegrityError(
            f"Solution archive {path} is not a readable HDF5 file."
        ) from error
    with archive_context as archive:
        try:
            if set(archive) != {_MANIFEST_DATASET, _PAYLOAD_GROUP} or set(
                archive.attrs
            ):
                raise TypeError("archive root membership is not exact")
            manifest_link = archive.get(_MANIFEST_DATASET, getlink=True)
            if not isinstance(manifest_link, h5py.HardLink):
                raise TypeError("manifest is not a local dataset")
            manifest_dataset = archive.get(_MANIFEST_DATASET)
            if (
                not isinstance(manifest_dataset, h5py.Dataset)
                or manifest_dataset.ndim != 1
                or manifest_dataset.dtype != np.dtype(np.uint8)
                or manifest_dataset.is_virtual
                or manifest_dataset.external is not None
            ):
                raise TypeError("manifest is not a dataset")
            if set(manifest_dataset.attrs) != {"sha256"}:
                raise TypeError("manifest attributes are not exact")
            payload_link = archive.get(_PAYLOAD_GROUP, getlink=True)
            if not isinstance(payload_link, h5py.HardLink):
                raise TypeError("payloads is not a local group")
            payload_group = archive.get(_PAYLOAD_GROUP)
            if not isinstance(payload_group, h5py.Group):
                raise TypeError("payloads is not a local group")
            manifest_bytes = bytes(manifest_dataset[()])
            expected_manifest_checksum = _require_sha256(
                value=manifest_dataset.attrs["sha256"],
                label="manifest checksum",
            )
        except (
            BeartypeCallHintViolation,
            KeyError,
            OSError,
            TypeError,
            ValueError,
        ) as error:
            raise SolutionIntegrityError(
                f"Solution archive {path} has no valid manifest."
            ) from error
    actual_manifest_checksum = hashlib.sha256(manifest_bytes).hexdigest()
    if actual_manifest_checksum != expected_manifest_checksum:
        raise SolutionIntegrityError(
            f"Solution archive {path} manifest checksum does not match."
        )
    try:
        manifest = json.loads(
            manifest_bytes,
            object_pairs_hook=_json_object_without_duplicate_keys,
        )
    except (
        RecursionError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
    ) as error:
        raise SolutionIntegrityError(
            f"Solution archive {path} manifest is not valid JSON."
        ) from error
    if type(manifest) is not frozendict:
        raise SolutionIntegrityError(
            f"Solution archive {path} manifest must be a JSON object."
        )
    # The decoded manifest is frozen once here: objects and arrays alike.
    typed_manifest = freeze_json(manifest)
    _check_archive_versions(manifest=typed_manifest)
    if set(typed_manifest) != {
        "format_version",
        "pylcm_version",
        "solver_api_version",
        "solution_schema_version",
        "metadata",
        "values",
        "artifacts",
        "omissions",
    }:
        raise SolutionIntegrityError(
            f"Solution archive {path} manifest has invalid top-level fields."
        )

    raw_metadata = typed_manifest.get("metadata")
    if type(raw_metadata) is not frozendict:
        raise SolutionIntegrityError(
            f"Solution archive {path} metadata is not an object."
        )
    metadata = _metadata_from_manifest(raw_metadata)
    if metadata.pylcm_version != PYLCM_VERSION:
        raise IncompatibleSolutionError(
            "Solution archive metadata uses incompatible pylcm_version="
            f"{metadata.pylcm_version!r} (expected {PYLCM_VERSION!r})."
        )

    value_entries: dict[tuple[int, RegimeName], _LazyHdf5Entry] = {}
    addresses: set[str] = set()
    for raw_entry in _require_exact_list(
        value=typed_manifest.get("values"), label="value manifest"
    ):
        if type(raw_entry) is not frozendict:
            raise SolutionIntegrityError("Value manifest entry is not an object.")
        entry = raw_entry
        period = _require_nonnegative_exact_int(
            value=entry.get("step"), label="value step"
        )
        regime = _require_nonempty_exact_str(
            value=entry.get("regime"), label="value regime"
        )
        coordinate = (period, regime)
        if period >= metadata.n_steps or regime not in metadata.regime_names:
            raise SolutionIntegrityError(
                f"Persisted value {coordinate!r} has an invalid step or regime."
            )
        if coordinate in value_entries:
            raise SolutionIntegrityError(
                f"Solution archive contains duplicate value coordinate {coordinate!r}."
            )
        identity = frozendict({"kind": "value", "step": period, "regime": regime})
        lazy = _lazy_entry(
            path=path,
            entry=entry,
            label=f"value at step={period}, regime={regime!r}",
            identity=identity,
        )
        schema = metadata.value_schemas.get(coordinate)
        if (
            schema is None
            or lazy.payload_kind != "array"
            or lazy.leaves[0].shape != schema.shape
            or lazy.leaves[0].dtype != np.dtype(schema.dtype).str
        ):
            raise SolutionIntegrityError(
                f"Persisted value at {coordinate!r} does not match its schema."
            )
        if lazy.address in addresses:
            raise SolutionIntegrityError(
                f"Solution archive reuses payload address {lazy.address!r}."
            )
        addresses.add(lazy.address)
        value_entries[coordinate] = lazy
    if set(value_entries) != set(metadata.value_schemas):
        raise SolutionIntegrityError(
            "Solution archive value entries do not match its value schemas."
        )
    values = ValueStore(frozendict(value_entries))

    stores: dict[ArtifactChannel, dict[ArtifactRef, _LazyHdf5Entry]] = {
        channel: {} for channel in ArtifactChannel
    }
    artifact_refs: set[ArtifactRef] = set()
    for raw_entry in _require_exact_list(
        value=typed_manifest.get("artifacts"), label="artifact manifest"
    ):
        if type(raw_entry) is not frozendict:
            raise SolutionIntegrityError("Artifact manifest entry is not an object.")
        entry = raw_entry
        ref = _artifact_ref_from_manifest(entry)
        _validate_persisted_ref(ref=ref, metadata=metadata, label="artifact")
        if ref in artifact_refs:
            raise SolutionIntegrityError(
                f"Solution archive contains duplicate artifact address {ref!r}."
            )
        artifact_refs.add(ref)
        try:
            channel = ArtifactChannel(
                _require_exact_str(value=entry.get("channel"), label="artifact channel")
            )
        except ValueError as error:
            raise SolutionIntegrityError(
                f"Artifact {ref!r} has an invalid channel."
            ) from error
        descriptor = metadata.artifact_descriptors.get(ref)
        if (
            descriptor is None
            or descriptor.channel is not channel
            or descriptor.persistence is not PersistencePolicy.MODEL_VERIFIABLE
        ):
            raise SolutionIntegrityError(
                f"Persisted artifact {ref!r} has no matching persistable descriptor."
            )
        if not _retention_keeps_present_artifact(
            metadata=metadata,
            descriptor=descriptor,
        ):
            raise SolutionIntegrityError(
                f"Persisted artifact {ref!r} is present although result retention "
                "does not select it."
            )
        identity = frozendict(
            {
                "kind": "artifact",
                "step": ref.step,
                "regime": ref.regime,
                "type_id": ref.key.type_id,
                "schema_version": ref.key.schema_version,
                "channel": channel.value,
            }
        )
        lazy = _lazy_entry(
            path=path,
            entry=entry,
            label=(
                f"artifact {ref.key.type_id!r} version {ref.key.schema_version} "
                f"at step={ref.step}, regime={ref.regime!r}"
            ),
            identity=identity,
        )
        actual_leaf_descriptors = tuple(
            (leaf.path, leaf.shape, np.dtype(leaf.dtype)) for leaf in lazy.leaves
        )
        declared_leaf_descriptors = tuple(
            (leaf.path, leaf.shape, np.dtype(leaf.dtype))
            for leaf in descriptor.leaf_descriptors
        )
        if actual_leaf_descriptors != declared_leaf_descriptors:
            raise SolutionIntegrityError(
                f"Persisted artifact {ref!r} leaves do not match its descriptor."
            )
        if lazy.address in addresses:
            raise SolutionIntegrityError(
                f"Solution archive reuses payload address {lazy.address!r}."
            )
        addresses.add(lazy.address)
        stores[channel][ref] = _with_standard_template(
            lazy=lazy, ref=ref, descriptor=descriptor
        )

    omission_entries: dict[ArtifactRef, OmissionReason] = {}
    for raw_entry in _require_exact_list(
        value=typed_manifest.get("omissions"), label="omission manifest"
    ):
        if type(raw_entry) is not frozendict:
            raise SolutionIntegrityError("Omission manifest entry is not an object.")
        entry = raw_entry
        if set(entry) != {
            "step",
            "regime",
            "type_id",
            "schema_version",
            "reason",
        }:
            raise SolutionIntegrityError("Omission manifest entry has invalid fields.")
        ref = _artifact_ref_from_manifest(entry)
        _validate_persisted_ref(ref=ref, metadata=metadata, label="omission")
        if ref in omission_entries:
            raise SolutionIntegrityError(
                f"Solution archive contains duplicate omission address {ref!r}."
            )
        if ref in artifact_refs:
            raise SolutionIntegrityError(
                f"Artifact {ref!r} is both present and explicitly omitted."
            )
        try:
            reason = OmissionReason(
                _require_exact_str(value=entry.get("reason"), label="omission reason")
            )
        except ValueError as error:
            raise SolutionIntegrityError(
                f"Omission {ref!r} has an invalid reason."
            ) from error
        descriptor = metadata.artifact_descriptors.get(ref)
        if descriptor is not None:
            _validate_persisted_omission_semantics(
                ref=ref,
                reason=reason,
                descriptor=descriptor,
                metadata=metadata,
            )
        omission_entries[ref] = reason
    descriptor_refs = set(metadata.artifact_descriptors)
    described_omissions = set(omission_entries) & descriptor_refs
    if artifact_refs | described_omissions != descriptor_refs:
        raise SolutionIntegrityError(
            "Solution archive artifact entries and omissions do not exactly cover "
            "its artifact descriptors."
        )
    if set(omission_entries) - descriptor_refs:
        raise SolutionIntegrityError(
            "Solution archive contains an omission with no artifact descriptor."
        )
    omissions = frozendict(omission_entries)
    result = SolutionResult(
        values=values,
        metadata=replace(metadata, source=SolutionSource.PERSISTED),
        retained_continuations=ArtifactStore(
            frozendict(stores[ArtifactChannel.CONTINUATION])
        ),
        replay_artifacts=ArtifactStore(frozendict(stores[ArtifactChannel.REPLAY])),
        auxiliary_artifacts=ArtifactStore(
            frozendict(stores[ArtifactChannel.AUXILIARY])
        ),
        diagnostics=ArtifactStore(frozendict(stores[ArtifactChannel.DIAGNOSTIC])),
        omissions=omissions,
    )
    _validate_archive_structure(
        path=path,
        entries=tuple(value_entries.values())  # noqa: MOR002 - validated as a set of addresses
        + tuple(entry for store in stores.values() for entry in store.values()),  # noqa: MOR002 - archive validation compares sets of addresses
    )
    if verify_checksums:
        _verify_result_entries(result=result)
    return result


def _with_standard_template(
    *, lazy: _LazyHdf5Entry, ref: ArtifactRef, descriptor: ArtifactDescriptor
) -> _LazyHdf5Entry:
    """Attach the reconstruction plan of a pylcm-owned payload to its lazy entry.

    Solver diagnostics are the one payload whose descriptor fixes its layout
    completely, so the archive reader rebuilds them from the descriptor alone;
    every other PyTree waits for the consuming model's template.
    """
    if descriptor.channel is not ArtifactChannel.DIAGNOSTIC or not (
        _same_exact_artifact_contract(actual=ref.key, expected=SOLVER_DIAGNOSTICS)
    ):
        return lazy
    try:
        snapshot = diagnostics_template_snapshot(
            descriptor=descriptor,
            label=f"Persisted solver diagnostics at ({ref.step}, {ref.regime!r})",
        )
    except (TypeError, ValueError) as error:
        raise SolutionIntegrityError(
            f"Persisted artifact {ref!r} has a diagnostics descriptor no solver "
            f"could publish: {error}"
        ) from error
    return replace(lazy, standard_template_snapshot=snapshot)


def _prepare_solution_for_save(  # noqa: C901, PLR0912, PLR0915
    *,
    solution: SolutionResultBoundary,
    written_values: frozendict[tuple[int, RegimeName], jax.ShapeDtypeStruct]
    | None = None,
    written_artifacts: frozendict[ArtifactRef, _WrittenPayload] = frozendict({}),
) -> _SaveSnapshot:
    """Validate and copy one complete result before the archive writer runs.

    `written_values` are the shape and dtype of each value already in the
    archive, by coordinate; they are checked against their schemas and not
    prepared again. `written_artifacts` are the manifest entries of artifacts
    already in the archive, by address; each one the result persists is checked
    against its descriptor and listed in `reused_artifacts` instead of being read
    back and prepared again.
    """
    envelope = _snapshot_solution_for_save(solution=solution)
    metadata = envelope.metadata
    values = envelope.values
    stores = envelope.stores
    omissions = envelope.omissions
    authorities = envelope.authorities

    _require_save_compatibility(metadata=metadata)

    try:
        metadata_manifest = _metadata_to_manifest(metadata)
    except SolutionIntegrityError as error:
        raise IncompatibleSolutionError(
            "Solution descriptive metadata is malformed."
        ) from error

    value_coordinates = {
        (period, regime) for period in values for regime in values[period]
    }
    invalid_value_coordinates = tuple(
        sorted(
            (period, regime)
            for period, regime in value_coordinates
            if period >= metadata.n_steps or regime not in metadata.regime_names
        )
    )
    if invalid_value_coordinates:
        raise IncompatibleSolutionError(
            "Solution values contain invalid step or regime coordinates: "
            f"{invalid_value_coordinates!r}."
        )
    if value_coordinates != set(metadata.value_schemas):
        raise IncompatibleSolutionError(
            "Solution value entries do not match the declared value schemas."
        )
    prepared_values: list[_PreparedPayload] = []
    if written_values is not None:
        if set(written_values) != value_coordinates:
            raise IncompatibleSolutionError(
                "The values written to the archive do not match the declared value "
                "schemas."
            )
        for coordinate, written in written_values.items():
            schema = metadata.value_schemas[coordinate]
            if written.shape != schema.shape or written.dtype != np.dtype(schema.dtype):
                raise IncompatibleSolutionError(
                    f"Value at {coordinate!r} does not match its declared schema."
                )
    for period, regime in sorted(value_coordinates if written_values is None else ()):
        schema = metadata.value_schemas[(period, regime)]
        identity: frozendict[str, JSONValue] = frozendict(
            {"kind": "value", "step": period, "regime": regime}
        )
        # A value its entry can assemble on the host is written from there,
        # never placed on a device first.
        raw = values._raw(step=period, regime=regime)  # noqa: SLF001
        host_value = raw.host_value() if isinstance(raw, _LazyEntry) else None
        prepared = _prepare_payload(
            payload=values[period][regime] if host_value is None else host_value,
            identity=identity,
        )
        if (
            prepared.payload_kind != "array"
            or len(prepared.leaves) != 1
            or prepared.leaf_paths != ((),)
            or prepared.leaves[0].shape != schema.shape
            or prepared.leaves[0].dtype != np.dtype(schema.dtype)
        ):
            raise IncompatibleSolutionError(
                f"Value at {(period, regime)!r} does not match its declared schema."
            )
        prepared_values.append(prepared)

    descriptors = metadata.artifact_descriptors
    if metadata.source is SolutionSource.PERSISTED:
        prepared_artifacts, persisted_omissions = _prepare_persisted_artifacts(
            metadata=metadata,
            stores=stores,
            omissions=omissions,
            authorities=authorities,
            descriptors=descriptors,
        )
        return _SaveSnapshot(
            metadata=metadata_manifest,
            values=tuple(prepared_values),
            artifacts=prepared_artifacts,
            omissions=persisted_omissions,
        )
    if set(authorities) != set(descriptors):
        raise IncompatibleSolutionError(
            "Solution artifact descriptors do not have exact model-issued authority "
            "coverage. Save the original SolutionResult returned by Model.solve()."
        )
    for ref, descriptor in descriptors.items():
        authority = authorities[ref]
        descriptor_agrees = _same_exact_artifact_contract(
            actual=authority.descriptor,
            expected=descriptor,
        )
        if type(authority) is not ArtifactAuthority or not descriptor_agrees:
            raise IncompatibleSolutionError(
                f"Descriptive metadata for artifact {ref!r} differs from its "
                "model-issued persistence authority."
            )

    omission_entries: dict[ArtifactRef, OmissionReason] = {}
    for ref, reason in omissions.items():
        _validate_result_ref(ref=ref, metadata=metadata, label="omission")
        if type(reason) is not OmissionReason:
            raise TypeError(f"Omission {ref!r} has a non-canonical reason {reason!r}.")
        descriptor = descriptors.get(ref)
        if (
            reason is OmissionReason.NOT_PERSISTED
            and descriptor is not None
            and descriptor.persistence is not PersistencePolicy.NOT_PERSISTED
        ):
            raise IncompatibleSolutionError(
                f"Omission {ref!r} claims NOT_PERSISTED although its descriptor is "
                "model-verifiable."
            )
        omission_entries[ref] = reason

    prepared_artifacts: list[_PreparedPayload] = []
    reused_artifacts: list[ArtifactRef] = []
    present_refs: set[ArtifactRef] = set()
    for channel, store in stores:
        for ref in sorted(store):
            _validate_result_ref(ref=ref, metadata=metadata, label="artifact")
            if ref in present_refs:
                raise IncompatibleSolutionError(
                    f"Artifact {ref!r} occurs in more than one channel."
                )
            if ref in omission_entries:
                raise IncompatibleSolutionError(
                    f"Artifact {ref!r} is both present and explicitly omitted."
                )
            present_refs.add(ref)
            descriptor = descriptors.get(ref)
            authority = authorities.get(ref)
            if descriptor is None or authority is None:
                raise IncompatibleSolutionError(
                    f"Artifact {ref!r} has no model-issued persistence authority."
                )
            if descriptor.channel is not channel:
                raise IncompatibleSolutionError(
                    f"Artifact {ref!r} is stored on {channel.value!r}, but its "
                    f"descriptor declares {descriptor.channel.value!r}."
                )
            _validate_present_artifact_semantics(
                ref=ref,
                descriptor=descriptor,
                authority=authority,
                metadata=metadata,
            )
            if descriptor.persistence is PersistencePolicy.NOT_PERSISTED:
                omission_entries[ref] = OmissionReason.NOT_PERSISTED
                continue
            if ref in written_artifacts:
                _check_written_artifact(
                    written=written_artifacts[ref], ref=ref, descriptor=descriptor
                )
                reused_artifacts.append(ref)
                continue
            try:
                canonical, _ = _canonicalize_artifact_payload_snapshot(
                    payload=store[ref], authority=authority, array_copier=None
                )
                prepared = _prepare_canonical_artifact_payload(
                    canonical=canonical,
                    identity=frozendict(
                        {
                            "kind": "artifact",
                            "step": ref.step,
                            "regime": ref.regime,
                            "type_id": ref.key.type_id,
                            "schema_version": ref.key.schema_version,
                            "channel": channel.value,
                        }
                    ),
                )
            except IncompatibleSolutionError, SolutionIntegrityError:
                raise
            except Exception as error:
                raise IncompatibleSolutionError(
                    f"Artifact {ref!r} differs from its model-issued persistence "
                    f"authority: {error}"
                ) from error
            _check_prepared_artifact(
                prepared=prepared,
                ref=ref,
                descriptor=descriptor,
            )
            prepared_artifacts.append(prepared)

    described_present = {
        ref
        for ref in present_refs
        if ref in descriptors
        and descriptors[ref].persistence is PersistencePolicy.MODEL_VERIFIABLE
    }
    described_omitted = set(omission_entries) & set(descriptors)
    if described_present | described_omitted != set(descriptors):
        missing = sorted(set(descriptors) - described_present - described_omitted)
        raise IncompatibleSolutionError(
            "Every artifact descriptor must have exactly one present payload or "
            f"omission record; missing {missing!r}."
        )
    if set(omission_entries) - set(descriptors):
        raise IncompatibleSolutionError(
            "An omission without an artifact descriptor cannot be persisted."
        )
    for ref in described_omitted:
        _validate_omission_semantics(
            ref=ref,
            reason=omission_entries[ref],
            descriptor=descriptors[ref],
            authority=authorities[ref],
            metadata=metadata,
        )

    return _SaveSnapshot(
        metadata=frozendict(metadata_manifest),
        values=tuple(prepared_values),
        artifacts=tuple(prepared_artifacts),
        omissions=tuple(sorted(omission_entries.items())),
        reused_artifacts=tuple(reused_artifacts),
    )


def _prepare_persisted_artifacts(  # noqa: C901, PLR0912
    *,
    metadata: SolutionMetadata,
    stores: _ArtifactStores,
    omissions: frozendict[ArtifactRef, OmissionReason],
    authorities: frozendict[ArtifactRef, ArtifactAuthority],
    descriptors: frozendict[ArtifactRef, ArtifactDescriptor],
) -> tuple[
    tuple[_PreparedPayload, ...],
    tuple[tuple[ArtifactRef, OmissionReason], ...],
]:
    """Copy a restored result's artifacts from its archive into a new one.

    A restored result holds no model authority: the archive it was read from
    was validated against one when it was written, and its manifest fixes every
    fact the new archive needs. Each payload is re-read from that archive and
    verified against its checksum and its descriptor, and every omission is
    checked against descriptive metadata alone.
    """
    if authorities:
        raise IncompatibleSolutionError(
            "A restored solution carries no model-issued authority, yet this one "
            "declares some. Save the original SolutionResult returned by "
            "Model.solve(), or the result exactly as load_solution() returned it."
        )
    omission_entries: dict[ArtifactRef, OmissionReason] = {}
    for ref, reason in omissions.items():
        _validate_result_ref(ref=ref, metadata=metadata, label="omission")
        if type(reason) is not OmissionReason:
            raise TypeError(f"Omission {ref!r} has a non-canonical reason {reason!r}.")
        descriptor = descriptors.get(ref)
        if descriptor is None:
            raise IncompatibleSolutionError(
                "An omission without an artifact descriptor cannot be persisted."
            )
        _validate_persisted_omission_semantics(
            ref=ref,
            reason=reason,
            descriptor=descriptor,
            metadata=metadata,
        )
        omission_entries[ref] = reason

    prepared_artifacts: list[_PreparedPayload] = []
    present_refs: set[ArtifactRef] = set()
    for channel, store in stores:
        for ref in sorted(store):
            _validate_result_ref(ref=ref, metadata=metadata, label="artifact")
            if ref in present_refs:
                raise IncompatibleSolutionError(
                    f"Artifact {ref!r} occurs in more than one channel."
                )
            if ref in omission_entries:
                raise IncompatibleSolutionError(
                    f"Artifact {ref!r} is both present and explicitly omitted."
                )
            present_refs.add(ref)
            descriptor = descriptors.get(ref)
            if descriptor is None:
                raise IncompatibleSolutionError(
                    f"Artifact {ref!r} has no artifact descriptor."
                )
            if descriptor.channel is not channel:
                raise IncompatibleSolutionError(
                    f"Artifact {ref!r} is stored on {channel.value!r}, but its "
                    f"descriptor declares {descriptor.channel.value!r}."
                )
            if descriptor.persistence is not PersistencePolicy.MODEL_VERIFIABLE:
                raise IncompatibleSolutionError(
                    f"Artifact {ref!r} is present although its descriptor is not "
                    "model-verifiable."
                )
            if not _retention_keeps_present_artifact(
                metadata=metadata,
                descriptor=descriptor,
            ):
                raise IncompatibleSolutionError(
                    f"Artifact {ref!r} is present although result retention does "
                    "not select it."
                )
            entry = store._raw(ref)  # noqa: SLF001
            if type(entry) is not _LazyHdf5Entry:
                raise IncompatibleSolutionError(
                    f"Artifact {ref!r} of a restored solution is not an archive "
                    "entry. Save the result exactly as load_solution() returned it."
                )
            identity = {
                "kind": "artifact",
                "step": ref.step,
                "regime": ref.regime,
                "type_id": ref.key.type_id,
                "schema_version": ref.key.schema_version,
                "channel": channel.value,
            }
            if entry.identity != identity:
                raise IncompatibleSolutionError(
                    f"Artifact {ref!r} of a restored solution is filed under another "
                    "address in its archive."
                )
            arrays = _read_and_verify_leaves(
                path=entry.path,
                label=entry.label,
                address=entry.address,
                identity=entry.identity,
                leaves=entry.leaves,
            )
            copies: list[np.ndarray] = []
            for array in arrays:
                copy = np.array(array, copy=True, order="C", subok=False)
                copy.flags.writeable = False
                copies.append(copy)
            prepared = _PreparedPayload(
                identity=frozendict(identity),
                payload_kind=entry.payload_kind,
                leaf_paths=tuple(leaf.path for leaf in entry.leaves),
                leaves=tuple(copies),
            )
            _check_prepared_artifact(prepared=prepared, ref=ref, descriptor=descriptor)
            prepared_artifacts.append(prepared)

    if present_refs | set(omission_entries) != set(descriptors):
        missing = sorted(set(descriptors) - present_refs - set(omission_entries))
        raise IncompatibleSolutionError(
            "Every artifact descriptor must have exactly one present payload or "
            f"omission record; missing {missing!r}."
        )
    return tuple(prepared_artifacts), tuple(sorted(omission_entries.items()))


def _snapshot_solution_for_save(  # noqa: C901
    *, solution: SolutionResultBoundary
) -> _SaveEnvelope:
    """Copy the complete save envelope before any lazy entry can run user code."""
    if type(solution) is not SolutionResult:
        raise TypeError("save_solution requires an exact SolutionResult.")
    supplied_values = solution.values
    supplied_metadata = solution.metadata
    supplied_stores = _solution_stores(solution=solution)
    supplied_omissions = solution.omissions
    supplied_authorities = solution._artifact_authority  # noqa: SLF001

    if type(supplied_values) is not ValueStore:
        raise TypeError("SolutionResult.values must be an exact ValueStore.")
    if type(supplied_metadata) is not SolutionMetadata:
        raise TypeError("SolutionResult.metadata must be exact SolutionMetadata.")
    _require_save_compatibility(metadata=supplied_metadata)
    if type(supplied_values._entries) is not frozendict:  # noqa: SLF001
        raise TypeError("SolutionResult value entries must be immutable.")
    for _channel, store in supplied_stores:
        if type(store) is not ArtifactStore:
            raise TypeError(
                "SolutionResult artifact stores must be exact ArtifactStore objects."
            )
        if type(store._entries) is not frozendict:  # noqa: SLF001
            raise TypeError("SolutionResult artifact entries must be immutable.")
    if type(supplied_omissions) is not frozendict:
        raise TypeError("SolutionResult omissions must be an immutable exact mapping.")
    if type(supplied_authorities) is not frozendict:
        raise TypeError(
            "SolutionResult artifact authority must be an immutable exact mapping."
        )
    metadata_mappings = (
        supplied_metadata.solver_types,
        supplied_metadata.value_schemas,
        supplied_metadata.solver_identities,
        supplied_metadata.replay_routes,
        supplied_metadata.artifact_descriptors,
    )
    if any(type(mapping) is not frozendict for mapping in metadata_mappings):
        raise TypeError("SolutionResult metadata mappings must be immutable and exact.")

    try:
        metadata = snapshot_solution_metadata(supplied_metadata)
        authorities, _ = snapshot_artifact_authorities(
            authorities=supplied_authorities, array_copier=None
        )
        values, _ = snapshot_value_store(store=supplied_values, array_copier=None)
        stores = tuple(
            (
                channel,
                snapshot_artifact_store(
                    store=store, authorities=authorities, array_copier=None
                )[0],
            )
            for channel, store in supplied_stores
        )
        omissions = snapshot_omissions(supplied_omissions)
    except (BeartypeCallHintViolation, TypeError, ValueError) as error:
        raise IncompatibleSolutionError(
            "Solution save envelope cannot be copied into exact engine-owned "
            "containers."
        ) from error
    return _SaveEnvelope(
        metadata=metadata,
        values=values,
        stores=stores,
        omissions=omissions,
        authorities=authorities,
    )


def _require_save_compatibility(*, metadata: SolutionMetadata) -> None:
    """Reject incompatible versions before authority PyTree callbacks can run."""
    if metadata.durable_identity is not True:
        raise IncompatibleSolutionError(
            "An ephemeral solution cannot be persisted; "
            "use its local model to simulate."
        )
    if (
        type(metadata.solver_api_version) is not int
        or metadata.solver_api_version != SOLVER_API_VERSION
    ):
        raise IncompatibleSolutionError(
            "Cannot save a solution with solver_api_version="
            f"{metadata.solver_api_version!r}; expected {SOLVER_API_VERSION}."
        )
    if (
        type(metadata.solution_schema_version) is not int
        or metadata.solution_schema_version != SOLUTION_SCHEMA_VERSION
    ):
        raise IncompatibleSolutionError(
            "Cannot save a solution with solution_schema_version="
            f"{metadata.solution_schema_version!r}; expected "
            f"{SOLUTION_SCHEMA_VERSION}."
        )
    if (
        type(metadata.pylcm_version) is not str
        or metadata.pylcm_version != PYLCM_VERSION
    ):
        raise IncompatibleSolutionError(
            f"Cannot save a solution with pylcm_version={metadata.pylcm_version!r}; "
            f"expected {PYLCM_VERSION!r}."
        )


def _prepare_payload(
    *,
    payload: FloatND | HostArray | SimulationPolicy,
    identity: frozendict[str, JSONValue],
) -> _PreparedPayload:
    """Copy a numerical PyTree into independent contiguous NumPy arrays."""
    with_paths, tree = jax.tree_util.tree_flatten_with_path(payload)
    if not with_paths:
        raise TypeError(f"Persisted {dict(identity)!r} contains no numerical leaves.")
    arrays: list[np.ndarray] = []
    leaf_paths: list[tuple[str, ...]] = []
    for path, leaf in with_paths:
        leaf_paths.append(_normalize_jax_tree_path(path))
        array = np.array(np.asarray(leaf), copy=True, order="C", subok=False)
        if not (
            np.issubdtype(array.dtype, np.number)
            or np.issubdtype(array.dtype, np.bool_)
        ):
            raise TypeError(
                f"Persisted {dict(identity)!r} contains an object-dtype or other "
                "non-numerical leaf; only numerical or Boolean arrays and scalars "
                "are supported."
            )
        array.flags.writeable = False
        arrays.append(array)
    return _PreparedPayload(
        identity=identity,
        payload_kind=(
            "array" if tree.num_leaves == 1 and tuple(leaf_paths) == ((),) else "pytree"
        ),
        leaf_paths=tuple(leaf_paths),
        leaves=tuple(arrays),
    )


def _prepare_canonical_artifact_payload(
    *,
    canonical: _CanonicalArtifactPayload,
    identity: frozendict[str, JSONValue],
) -> _PreparedPayload:
    """Copy exactly the leaves returned by artifact canonicalization."""
    if not canonical.leaves:
        raise TypeError(f"Persisted {dict(identity)!r} contains no numerical leaves.")
    if len(canonical.leaf_paths) != len(canonical.leaves):
        raise TypeError("Canonical artifact paths and leaves differ in length.")
    if canonical.payload_kind not in {"array", "pytree"}:
        raise TypeError("Canonical artifact has an invalid payload kind.")

    arrays: list[np.ndarray] = []
    for leaf in canonical.leaves:
        array = np.array(np.asarray(leaf), copy=True, order="C", subok=False)
        if not (
            np.issubdtype(array.dtype, np.number)
            or np.issubdtype(array.dtype, np.bool_)
        ):
            raise TypeError(
                f"Persisted {dict(identity)!r} contains an object-dtype or other "
                "non-numerical leaf; only numerical or Boolean arrays and scalars "
                "are supported."
            )
        array.flags.writeable = False
        arrays.append(array)
    return _PreparedPayload(
        identity=identity,
        payload_kind=canonical.payload_kind,
        leaf_paths=canonical.leaf_paths,
        leaves=tuple(arrays),
    )


def _check_prepared_artifact(
    *,
    prepared: _PreparedPayload,
    ref: ArtifactRef,
    descriptor: ArtifactDescriptor,
) -> None:
    """Ensure canonicalization did not alter any model-authoritative leaf dtype."""
    declared_leaves = descriptor.leaf_descriptors
    if len(declared_leaves) != len(prepared.leaves):
        raise IncompatibleSolutionError(
            f"Artifact {ref!r} does not match its declared leaf count."
        )
    for index, (path, array, declared) in enumerate(
        zip(
            prepared.leaf_paths,
            prepared.leaves,
            declared_leaves,
            strict=True,
        )
    ):
        if (
            path != declared.path
            or array.shape != declared.shape
            or array.dtype != np.dtype(declared.dtype)
        ):
            raise IncompatibleSolutionError(
                f"Artifact {ref!r} leaf {index} differs from its descriptor."
            )


def _check_written_artifact(
    *,
    written: _WrittenPayload,
    ref: ArtifactRef,
    descriptor: ArtifactDescriptor,
) -> None:
    """Ensure an artifact written during the solve is the one its descriptor fixes.

    Raises:
        IncompatibleSolutionError: Its channel, leaf count, or a leaf's path,
            shape or dtype differs from the descriptor.

    """
    leaves = written.leaves
    declared_leaves = descriptor.leaf_descriptors
    if written.channel != descriptor.channel.value or len(leaves) != len(
        declared_leaves
    ):
        raise IncompatibleSolutionError(
            f"Written artifact {ref!r} does not match its descriptor."
        )
    for index, (leaf, declared) in enumerate(zip(leaves, declared_leaves, strict=True)):
        if (
            leaf.path != declared.path
            or leaf.shape != declared.shape
            or np.dtype(leaf.dtype) != np.dtype(declared.dtype)
        ):
            raise IncompatibleSolutionError(
                f"Written artifact {ref!r} leaf {index} differs from its descriptor."
            )


def _validate_result_ref(
    *, ref: ArtifactRef, metadata: SolutionMetadata, label: str
) -> None:
    """Validate one in-memory artifact address without coercing weak types."""
    if (
        type(ref) is not ArtifactRef
        or type(ref.step) is not int
        or ref.step < 0
        or ref.step >= metadata.n_steps
        or type(ref.regime) is not str
        or ref.regime not in metadata.regime_names
    ):
        raise IncompatibleSolutionError(
            f"Solution {label} has an invalid step or regime address: {ref!r}."
        )


def _validate_omission_semantics(
    *,
    ref: ArtifactRef,
    reason: OmissionReason,
    descriptor: ArtifactDescriptor,
    authority: ArtifactAuthority,
    metadata: SolutionMetadata,
) -> None:
    """Require an omission reason to agree with authority and retention."""
    selected = _retention_selects_artifact(
        metadata=metadata,
        descriptor=descriptor,
    )
    if not authority.applicable:
        expected = OmissionReason.NOT_APPLICABLE
    elif not selected:
        expected = OmissionReason.NOT_REQUESTED
    elif descriptor.persistence is PersistencePolicy.NOT_PERSISTED:
        expected = OmissionReason.NOT_PERSISTED
    elif authority.required:
        raise IncompatibleSolutionError(
            f"Required model-verifiable artifact {ref!r} is absent."
        )
    else:
        expected = OmissionReason.UNSUPPORTED
    if reason is not expected:
        raise IncompatibleSolutionError(
            f"Artifact {ref!r} has omission reason {reason.value!r}; expected "
            f"{expected.value!r} from model authority and retention."
        )


def _validate_present_artifact_semantics(
    *,
    ref: ArtifactRef,
    descriptor: ArtifactDescriptor,
    authority: ArtifactAuthority,
    metadata: SolutionMetadata,
) -> None:
    """Require a present artifact to be both applicable and selected."""
    if not authority.applicable:
        raise IncompatibleSolutionError(
            f"Artifact {ref!r} is present although it is not applicable."
        )
    if not _retention_keeps_present_artifact(
        metadata=metadata,
        descriptor=descriptor,
    ):
        raise IncompatibleSolutionError(
            f"Artifact {ref!r} is present although result retention does not select it."
        )


def _retention_keeps_present_artifact(
    *, metadata: SolutionMetadata, descriptor: ArtifactDescriptor
) -> bool:
    """Keep selected payloads; diagnostics follow their original log-level policy."""
    return descriptor.channel is ArtifactChannel.DIAGNOSTIC or (
        (
            metadata.retention is not ResultRetention.ALL_PERSISTABLE_ARTIFACTS
            or descriptor.persistence is PersistencePolicy.MODEL_VERIFIABLE
        )
        and _retention_selects_artifact(metadata=metadata, descriptor=descriptor)
    )


def _retention_selects_artifact(
    *, metadata: SolutionMetadata, descriptor: ArtifactDescriptor
) -> bool:
    """Select channels and required continuations of the actual recorded routes."""
    return metadata.retention is ResultRetention.ALL_PERSISTABLE_ARTIFACTS or (
        metadata.retention is ResultRetention.VALUES_AND_REPLAY
        and (
            descriptor.channel is ArtifactChannel.REPLAY
            or (
                descriptor.channel is ArtifactChannel.CONTINUATION
                and descriptor.persistence is PersistencePolicy.MODEL_VERIFIABLE
                and descriptor.required
                and any(
                    route in descriptor.required_for
                    for route in metadata.replay_routes.values()
                    if route is not None
                )
            )
        )
    )


def _write_archive(*, snapshot: _SaveSnapshot, path: Path) -> None:
    """Write one preflighted complete archive to a path that is not yet public."""
    with h5py.File(path, "w") as archive:
        _write_archive_contents(
            archive=archive,
            payloads=archive.create_group(_PAYLOAD_GROUP),
            snapshot=snapshot,
            value_entries=(),
            counter=0,
        )


def _write_archive_contents(
    *,
    archive: h5py.File,
    payloads: h5py.Group,
    snapshot: _SaveSnapshot,
    value_entries: tuple[FrozenJSONValue, ...],
    counter: int,
    artifact_entries: tuple[FrozenJSONValue, ...] = (),
) -> None:
    """Write a snapshot's payloads after those already written, then the manifest.

    `value_entries` and `artifact_entries` are the manifest entries of values and
    artifacts already in `payloads`, and `counter` the next free payload address.
    """
    values = list(value_entries)
    for prepared in snapshot.values:
        address = f"{counter:08d}"
        counter += 1
        values.append(
            _write_payload_entry(
                payloads=payloads,
                address=address,
                prepared=prepared,
            ).entry
        )

    artifacts = list(artifact_entries)
    for prepared in snapshot.artifacts:
        address = f"{counter:08d}"
        counter += 1
        artifacts.append(
            _write_payload_entry(
                payloads=payloads,
                address=address,
                prepared=prepared,
            ).entry
        )

    manifest = {
        "format_version": SOLUTION_FORMAT_VERSION,
        "pylcm_version": PYLCM_VERSION,
        "solver_api_version": SOLVER_API_VERSION,
        "solution_schema_version": SOLUTION_SCHEMA_VERSION,
        "metadata": snapshot.metadata,
        "values": values,
        "artifacts": artifacts,
        "omissions": [
            {
                "step": ref.step,
                "regime": ref.regime,
                "type_id": ref.key.type_id,
                "schema_version": ref.key.schema_version,
                "reason": reason.value,
            }
            for ref, reason in snapshot.omissions
        ],
    }
    manifest_bytes = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    manifest_dataset = archive.create_dataset(
        _MANIFEST_DATASET,
        data=np.frombuffer(manifest_bytes, dtype=np.uint8),
    )
    manifest_dataset.attrs["sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    archive.flush()


def _write_payload_entry(
    *,
    payloads: h5py.Group,
    address: str,
    prepared: _PreparedPayload,
) -> _WrittenPayload:
    """Write one preflighted payload and return it with its manifest entry."""
    group = payloads.create_group(address)
    leaves = []
    for index, array in enumerate(prepared.leaves):
        dataset_name = f"leaf_{index:04d}"
        group.create_dataset(dataset_name, data=array)
        leaf_identity = freeze_json(
            prepared.identity
            | {"address": address, "leaf": index, "path": prepared.leaf_paths[index]}
        )
        leaves.append(
            _LeafRecord(
                dataset=f"{_PAYLOAD_GROUP}/{address}/{dataset_name}",
                path=prepared.leaf_paths[index],
                shape=array.shape,
                dtype=array.dtype.str,
                identity=leaf_identity,
                sha256=_array_checksum(identity=leaf_identity, array=array),
            )
        )
    return _WrittenPayload(
        address=address,
        channel=prepared.identity.get("channel"),
        leaves=tuple(leaves),
        entry=_payload_entry(
            identity=prepared.identity,
            address=address,
            payload_kind=prepared.payload_kind,
            leaves=tuple(leaves),
        ),
    )


def _payload_entry(
    *,
    identity: frozendict[str, JSONValue],
    address: str,
    payload_kind: str,
    leaves: tuple[_LeafRecord, ...],
) -> frozendict[str, FrozenJSONValue]:
    """Return the manifest entry of one payload and its leaves."""
    return freeze_json(
        identity
        | {
            "address": address,
            "payload_kind": payload_kind,
            "leaves": [
                {
                    "dataset": leaf.dataset,
                    "path": leaf.path,
                    "shape": leaf.shape,
                    "dtype": leaf.dtype,
                    "identity": leaf.identity,
                    "sha256": leaf.sha256,
                }
                for leaf in leaves
            ],
        }
    )


def _lazy_entry(  # noqa: C901, PLR0912
    *,
    path: Path,
    entry: frozendict[str, JSONValue],
    label: str,
    identity: frozendict[str, JSONValue],
) -> _LazyHdf5Entry:
    """Construct one checked lazy handle from manifest metadata."""
    try:
        if set(entry) != set(identity) | {"address", "payload_kind", "leaves"}:
            raise ValueError("invalid payload entry fields")
        if any(
            type(entry.get(name)) is not type(expected) or entry.get(name) != expected
            for name, expected in identity.items()
        ):
            raise ValueError("payload identity differs from its address")
        address = _require_exact_str(
            value=entry.get("address"), label=f"{label} address"
        )
        if (
            len(address) != _PAYLOAD_ADDRESS_LENGTH
            or not address.isascii()
            or not address.isdigit()
        ):
            raise ValueError("invalid address")
        payload_kind = _require_exact_str(
            value=entry.get("payload_kind"), label=f"{label} payload kind"
        )
        if payload_kind not in {"array", "pytree"}:
            raise ValueError("invalid payload kind")
        raw_leaves = _require_exact_list(
            value=entry.get("leaves"), label=f"{label} leaves"
        )
        leaves: list[_LeafRecord] = []
        for index, raw_leaf in enumerate(raw_leaves):
            if type(raw_leaf) is not frozendict:
                raise TypeError("leaf is not an object")
            leaf = raw_leaf
            leaf_path = tuple(
                _require_nonempty_exact_str(
                    value=component, label=f"{label} leaf {index} path component"
                )
                for component in _require_exact_list(
                    value=leaf.get("path"),
                    label=f"{label} leaf {index} path",
                )
            )
            expected_leaf_identity = identity | {
                "address": address,
                "leaf": index,
                "path": leaf_path,
            }
            expected_dataset = f"{_PAYLOAD_GROUP}/{address}/leaf_{index:04d}"
            if set(leaf) != {
                "dataset",
                "path",
                "shape",
                "dtype",
                "identity",
                "sha256",
            }:
                raise ValueError("invalid leaf fields")
            if leaf.get("dataset") != expected_dataset:
                raise ValueError("leaf dataset does not match its address")
            raw_leaf_identity = _require_exact_dict(
                value=leaf.get("identity"), label=f"{label} leaf {index} identity"
            )
            if set(raw_leaf_identity) != set(expected_leaf_identity) or any(
                type(raw_leaf_identity[name]) is not type(expected)
                or raw_leaf_identity[name] != expected
                for name, expected in expected_leaf_identity.items()
            ):
                raise ValueError("leaf identity does not match its parent")
            shape = _exact_ints(
                values=_require_exact_list(
                    value=leaf.get("shape"), label=f"{label} leaf {index} shape"
                ),
                nonnegative=True,
            )
            if shape is None:
                raise TypeError("leaf shape is not exact")
            dtype = _require_numeric_dtype(
                value=leaf.get("dtype"), label=f"{label} leaf {index} dtype"
            )
            checksum = _require_sha256(
                value=leaf.get("sha256"), label=f"{label} leaf {index} checksum"
            )
            leaves.append(
                _LeafRecord(
                    dataset=expected_dataset,
                    path=leaf_path,
                    shape=shape,
                    dtype=dtype,
                    identity=freeze_json(expected_leaf_identity),
                    sha256=checksum,
                )
            )
        if not leaves:
            raise ValueError("no leaves")
        if len({leaf.path for leaf in leaves}) != len(leaves):
            raise ValueError("duplicate leaf path")
        if payload_kind == "array" and len(leaves) != 1:
            raise ValueError("array payload does not have exactly one leaf")
        if payload_kind == "array" and leaves[0].path != ():
            raise ValueError("array payload leaf is not at the root path")
        if payload_kind == "pytree" and len(leaves) == 1 and leaves[0].path == ():
            raise ValueError("single-root-leaf payload must use array kind")
        return _LazyHdf5Entry(
            path=path,
            address=address,
            label=label,
            payload_kind=payload_kind,
            identity=freeze_json(identity),
            leaves=tuple(leaves),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise SolutionIntegrityError(
            f"Persisted {label} has invalid metadata."
        ) from error


def _read_and_verify_leaves(
    *,
    path: Path,
    label: str,
    address: str,
    identity: frozendict[str, JSONValue],
    leaves: tuple[_LeafRecord, ...],
) -> tuple[np.ndarray, ...]:
    """Read and verify all leaves of one independently addressed payload."""
    arrays: list[np.ndarray] = []
    try:
        archive_context = h5py.File(path, "r")
    except OSError as error:
        raise SolutionIntegrityError(
            f"Persisted {label} cannot reopen its solution archive."
        ) from error
    with archive_context as archive:
        try:
            if set(archive) != {_MANIFEST_DATASET, _PAYLOAD_GROUP} or set(
                archive.attrs
            ):
                raise TypeError("archive root membership is not exact")
            _require_local_dataset(
                parent=archive,
                name=_MANIFEST_DATASET,
                label="manifest",
                allowed_attributes=frozenset({"sha256"}),
            )
            payloads = _require_local_group(
                parent=archive,
                name=_PAYLOAD_GROUP,
                label="payload root",
            )
            group = _require_local_group(
                parent=payloads,
                name=address,
                label=f"{label} payload group",
            )
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise SolutionIntegrityError(
                f"Persisted {label} has an invalid HDF5 ancestor."
            ) from error
        expected_members = {f"leaf_{index:04d}" for index in range(len(leaves))}
        if set(group) != expected_members or set(group.attrs):
            raise SolutionIntegrityError(
                f"Persisted {label} payload group membership is invalid."
            )
        for index, leaf in enumerate(leaves):
            dataset_name = leaf.dataset
            expected_dataset = f"{_PAYLOAD_GROUP}/{address}/leaf_{index:04d}"
            expected_identity = identity | {
                "address": address,
                "leaf": index,
                "path": leaf.path,
            }
            if dataset_name != expected_dataset or leaf.identity != expected_identity:
                raise SolutionIntegrityError(
                    f"Persisted {label} leaf {index} has an invalid logical address."
                )
            try:
                dataset = _require_local_dataset(
                    parent=group,
                    name=f"leaf_{index:04d}",
                    label=f"{label} leaf {index}",
                )
                array = np.asarray(dataset[()])
            except (KeyError, OSError, TypeError, ValueError) as error:
                raise SolutionIntegrityError(
                    f"Persisted {label} leaf {index} cannot be read."
                ) from error
            if array.shape != leaf.shape or array.dtype.str != leaf.dtype:
                raise SolutionIntegrityError(
                    f"Persisted {label} leaf {index} shape or dtype does not match "
                    "its manifest."
                )
            actual = _array_checksum(identity=leaf.identity, array=array)
            if actual != leaf.sha256:
                raise SolutionIntegrityError(
                    f"Persisted {label} leaf {index} checksum does not match."
                )
            # Keep the verified payload on immutable storage. The upload
            # writer can use these bytes directly even though an ordinary
            # read-only NumPy owner could have a writable sibling.
            arrays.append(
                np.ndarray(
                    array.shape, dtype=array.dtype, buffer=array.tobytes(order="C")
                )
            )
    return tuple(arrays)


def _validate_archive_structure(  # noqa: C901
    *, path: Path, entries: tuple[_LazyHdf5Entry, ...]
) -> None:
    """Reject non-local links, aliases, and undeclared HDF5 objects."""
    by_address = {entry.address: entry for entry in entries}
    if len(by_address) != len(entries):
        raise SolutionIntegrityError("Solution archive reuses a payload address.")
    try:
        with h5py.File(path, "r") as archive:
            if set(archive) != {_MANIFEST_DATASET, _PAYLOAD_GROUP} or set(
                archive.attrs
            ):
                raise TypeError("archive root membership is not exact")
            manifest = _require_local_dataset(
                parent=archive,
                name=_MANIFEST_DATASET,
                label="manifest",
                allowed_attributes=frozenset({"sha256"}),
            )
            payloads = _require_local_group(
                parent=archive,
                name=_PAYLOAD_GROUP,
                label="payload root",
            )
            if set(payloads) != set(by_address) or set(payloads.attrs):
                raise TypeError("payload root membership is not exact")

            object_addresses = {_hdf5_object_address(manifest)}
            payload_root_address = _hdf5_object_address(payloads)
            if payload_root_address in object_addresses:
                raise TypeError("archive objects are hard-link aliases")
            object_addresses.add(payload_root_address)
            for address, entry in by_address.items():
                group = _require_local_group(
                    parent=payloads,
                    name=address,
                    label=f"payload group {address}",
                )
                group_address = _hdf5_object_address(group)
                if group_address in object_addresses:
                    raise TypeError("payload groups are hard-link aliases")
                object_addresses.add(group_address)
                expected_members = {
                    f"leaf_{index:04d}" for index in range(len(entry.leaves))
                }
                if set(group) != expected_members or set(group.attrs):
                    raise TypeError("payload group membership is not exact")
                for index, leaf in enumerate(entry.leaves):
                    dataset = _require_local_dataset(
                        parent=group,
                        name=f"leaf_{index:04d}",
                        label=f"payload {address} leaf {index}",
                    )
                    dataset_address = _hdf5_object_address(dataset)
                    if dataset_address in object_addresses:
                        raise TypeError("payload datasets are hard-link aliases")
                    object_addresses.add(dataset_address)
                    if (
                        dataset.shape != leaf.shape
                        or dataset.dtype.str != leaf.dtype
                        or dataset.is_virtual
                        or dataset.external is not None
                    ):
                        raise TypeError("payload dataset representation is invalid")
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise SolutionIntegrityError(
            "Solution archive HDF5 structure does not exactly match its manifest."
        ) from error


def _require_local_group(*, parent: h5py.Group, name: str, label: str) -> h5py.Group:
    """Return one direct hard-linked HDF5 group."""
    link = parent.get(name, getlink=True)
    if not isinstance(link, h5py.HardLink):
        raise TypeError(f"{label} is not a direct local group")
    value = parent.get(name)
    if not isinstance(value, h5py.Group):
        raise TypeError(f"{label} is not a direct local group")
    return value


def _require_local_dataset(
    *,
    parent: h5py.Group,
    name: str,
    label: str,
    allowed_attributes: frozenset[str] = frozenset(),
) -> h5py.Dataset:
    """Return one direct hard-linked, internally stored HDF5 dataset."""
    link = parent.get(name, getlink=True)
    if not isinstance(link, h5py.HardLink):
        raise TypeError(f"{label} is not a direct local dataset")
    value = parent.get(name)
    if (
        not isinstance(value, h5py.Dataset)
        or value.is_virtual
        or value.external is not None
        or set(value.attrs) != set(allowed_attributes)
    ):
        raise TypeError(f"{label} is not a direct local dataset")
    return value


def _hdf5_object_address(value: h5py.Group | h5py.Dataset) -> int:
    """Return the stable file-local object address used to reject hard-link aliases."""
    return int(h5o.get_info(value.id).addr)


def _to_jax_without_narrowing[W: CanonicalArrayWriter | None](
    *, array: np.ndarray, label: str, array_writer: W
) -> tuple[jax.Array, W]:
    """Convert one restored leaf while refusing JAX's implicit x64 narrowing.

    The leaf comes with the owner that holds its upload.
    """
    owner = array_writer
    if array_writer is not None:
        target_dtype = np.dtype(jax.dtypes.canonicalize_dtype(array.dtype))
        if target_dtype != array.dtype:
            raise IncompatibleSolutionError(
                f"Persisted {label} has dtype {array.dtype!s}, but the active JAX "
                f"configuration would materialize it as {target_dtype!s}. Enable the "
                "matching JAX dtype configuration instead of narrowing the solution."
            )
    try:
        if array_writer is None:
            result = jnp.asarray(array)
        else:
            result, owner = array_writer.with_written(
                value=array, dtype=array.dtype, name=f"native_value:{label}"
            )
    except (TypeError, ValueError) as error:
        raise IncompatibleSolutionError(
            f"Persisted {label} has dtype {array.dtype!s}, which the active JAX "
            "configuration cannot materialize."
        ) from error
    if np.dtype(result.dtype) != array.dtype:
        raise IncompatibleSolutionError(
            f"Persisted {label} has dtype {array.dtype!s}, but the active JAX "
            f"configuration would materialize it as {result.dtype!s}. Enable the "
            "matching JAX dtype configuration instead of narrowing the solution."
        )
    if array_writer is not None:
        result.block_until_ready()
    return result, owner


def _array_checksum(
    *, identity: frozendict[str, FrozenJSONValue], array: np.ndarray
) -> str:
    """Hash one array together with its logical address and representation."""
    digest = hashlib.sha256()
    framed_identity = json.dumps(
        identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()
    for part in (
        framed_identity,
        json.dumps(list(array.shape), separators=(",", ":")).encode(),
        array.dtype.str.encode(),
        array.tobytes(order="C"),
    ):
        digest.update(len(part).to_bytes(8, byteorder="big"))
        digest.update(part)
    return digest.hexdigest()


def _solution_stores(*, solution: SolutionResult) -> _UncheckedStores:
    """Return each public artifact store paired with its semantic channel."""
    return (
        (ArtifactChannel.CONTINUATION, solution.retained_continuations),
        (ArtifactChannel.REPLAY, solution.replay_artifacts),
        (ArtifactChannel.AUXILIARY, solution.auxiliary_artifacts),
        (ArtifactChannel.DIAGNOSTIC, solution.diagnostics),
    )


def _verify_result_entries(*, result: SolutionResult) -> None:
    """Verify all lazy entries without materializing or caching any of them."""
    values = cast("ValueStore", result.values)
    for period in values:
        for regime in values[period]:
            raw = values._raw(step=period, regime=regime)  # noqa: SLF001
            if isinstance(raw, _LazyHdf5Entry):
                raw.verify()
    for _channel, store in _solution_stores(solution=result):
        for ref in store:
            raw = store._raw(ref)  # noqa: SLF001
            if isinstance(raw, _LazyHdf5Entry):
                raw.verify()


def _metadata_to_manifest(
    metadata: SolutionMetadata,
) -> frozendict[str, FrozenJSONValue]:
    """Encode descriptive metadata without serializing Python implementations.

    Raises:
        SolutionIntegrityError: A field is weakly typed, so the archive parser
            would refuse it.

    """
    raw = {
        "pylcm_version": metadata.pylcm_version,
        "retention": metadata.retention.value,
        "n_steps": metadata.n_steps,
        "regime_names": list(metadata.regime_names),
        "solver_types": dict(metadata.solver_types),
        "model_instance_id": metadata.model_instance_id,
        "model_fingerprint": metadata.model_fingerprint,
        "params_fingerprint": metadata.params_fingerprint,
        "solver_identities": {
            regime: {
                "plugin_id": identity.plugin_id,
                "plugin_version": identity.plugin_version,
                "solver_api_version": identity.solver_api_version,
            }
            for regime, identity in metadata.solver_identities.items()
        },
        "replay_routes": {
            regime: (
                None
                if identity is None
                else {
                    "route_id": identity.route_id,
                    "route_version": identity.route_version,
                }
            )
            for regime, identity in metadata.replay_routes.items()
        },
        "value_schemas": [
            {
                "step": period,
                "regime": regime,
                "shape": list(schema.shape),
                "dtype": schema.dtype,
                "axis_names": list(schema.axis_names),
                "named_axes": [
                    {
                        "name": axis.name,
                        "length": axis.length,
                        "role": axis.role.value,
                        "coordinates": list(axis.coordinates),
                    }
                    for axis in schema.named_axes
                ],
                "categorical_domains": {
                    name: {
                        "labels": list(domain.labels),
                        "codes": list(domain.codes),
                        "ordered": domain.ordered,
                        "values": None
                        if domain.values is None
                        else list(domain.values),
                    }
                    for name, domain in schema.categorical_domains.items()
                },
            }
            for (period, regime), schema in sorted(metadata.value_schemas.items())
        ],
        "artifact_descriptors": [
            {
                "step": ref.step,
                "regime": ref.regime,
                "type_id": ref.key.type_id,
                "schema_version": ref.key.schema_version,
                "channel": descriptor.channel.value,
                "persistence": descriptor.persistence.value,
                "payload_type_id": descriptor.payload_type_id,
                "payload_version": descriptor.payload_version,
                "leaf_descriptors": [
                    {
                        "path": list(leaf.path),
                        "shape": list(leaf.shape),
                        "dtype": leaf.dtype,
                        "axis_names": list(leaf.axis_names),
                    }
                    for leaf in descriptor.leaf_descriptors
                ],
                "named_axes": [
                    {
                        "name": axis.name,
                        "length": axis.length,
                        "role": axis.role.value,
                        "coordinates": list(axis.coordinates),
                    }
                    for axis in descriptor.named_axes
                ],
                "state_roles": list(descriptor.state_roles),
                "action_roles": list(descriptor.action_roles),
                "categorical_domains": {
                    name: {
                        "labels": list(domain.labels),
                        "codes": list(domain.codes),
                        "ordered": domain.ordered,
                        "values": None
                        if domain.values is None
                        else list(domain.values),
                    }
                    for name, domain in sorted(descriptor.categorical_domains.items())
                },
                "required_for": [
                    {
                        "route_id": route.route_id,
                        "route_version": route.route_version,
                    }
                    for route in sorted(descriptor.required_for)
                ],
                "required": descriptor.required,
            }
            for ref, descriptor in sorted(metadata.artifact_descriptors.items())
        ],
    }
    try:
        frozen = freeze_json(raw)
    except TypeError as error:
        # A weakly typed scalar field that is not iterable, a NumPy integer say.
        raise SolutionIntegrityError(
            "Solution archive contains malformed descriptive metadata."
        ) from error
    # Reuse the hostile-input parser as a strict check of the in-memory
    # descriptive copy.  It rejects weakly typed dataclass fields before JSON
    # encoding has a chance to coerce them.
    _metadata_from_manifest(frozen)
    return frozen


def _leaf_descriptors_from_manifest(value: JSONValue) -> tuple[LeafDescriptor, ...]:
    """Decode one exact ordered artifact-leaf schema."""
    result: list[LeafDescriptor] = []
    for index, raw_leaf in enumerate(
        _require_exact_list(value=value, label="artifact leaf descriptors")
    ):
        leaf = _require_exact_dict(
            value=raw_leaf, label=f"artifact leaf descriptor {index}"
        )
        if set(leaf) != {"path", "shape", "dtype", "axis_names"}:
            raise SolutionIntegrityError(
                f"Artifact leaf descriptor {index} has invalid fields."
            )
        result.append(
            LeafDescriptor(
                path=tuple(
                    _require_nonempty_exact_str(
                        value=component,
                        label=f"artifact leaf descriptor {index} path component",
                    )
                    for component in _require_exact_list(
                        value=leaf.get("path"),
                        label=f"artifact leaf descriptor {index} path",
                    )
                ),
                shape=_exact_shape(
                    value=leaf.get("shape"),
                    label=f"artifact leaf descriptor {index} shape",
                ),
                dtype=_require_numeric_dtype(
                    value=leaf.get("dtype"),
                    label=f"artifact leaf descriptor {index} dtype",
                ),
                axis_names=tuple(
                    _require_nonempty_exact_str(
                        value=name,
                        label=f"artifact leaf descriptor {index} axis name",
                    )
                    for name in _require_exact_list(
                        value=leaf.get("axis_names"),
                        label=f"artifact leaf descriptor {index} axis names",
                    )
                ),
            )
        )
    return tuple(result)


def _axis_descriptors_from_manifest(value: JSONValue) -> tuple[AxisDescriptor, ...]:
    """Decode one exact ordered named-axis schema."""
    result: list[AxisDescriptor] = []
    for index, raw_axis in enumerate(
        _require_exact_list(value=value, label="artifact named axes")
    ):
        axis = _require_exact_dict(value=raw_axis, label=f"artifact named axis {index}")
        if set(axis) != {"name", "length", "role", "coordinates"}:
            raise SolutionIntegrityError(
                f"Artifact named axis {index} has invalid fields."
            )
        result.append(
            AxisDescriptor(
                name=_require_nonempty_exact_str(
                    value=axis.get("name"), label=f"artifact named axis {index} name"
                ),
                length=_require_nonnegative_exact_int(
                    value=axis.get("length"),
                    label=f"artifact named axis {index} length",
                ),
                role=AxisRole(
                    _require_exact_str(
                        value=axis.get("role"),
                        label=f"artifact named axis {index} role",
                    )
                ),
                coordinates=tuple(
                    _require_exact_json_scalar(
                        value=coordinate,
                        label=f"artifact named axis {index} coordinate",
                    )
                    for coordinate in _require_exact_list(
                        value=axis.get("coordinates"),
                        label=f"artifact named axis {index} coordinates",
                    )
                ),
            )
        )
    return tuple(result)


def _categorical_domains_from_manifest(
    value: JSONValue,
) -> frozendict[str, CategoryDomain]:
    """Decode exact categorical labels, integer codes, and order.

    Every malformed domain is named in one error, so a corrupt manifest reads the
    same whatever the order of its entries.
    """
    raw_domains = _require_exact_dict(value=value, label="artifact categorical domains")
    result: dict[str, CategoryDomain] = {}
    errors = []
    for name in in_message_order(raw_domains):
        try:
            result[name] = _categorical_domain_from_manifest(
                name=name, raw_domain=raw_domains[name]
            )
        except SolutionIntegrityError as error:
            errors.append(str(error))
    if errors:
        raise SolutionIntegrityError(format_messages(tuple(errors)))
    return frozendict({name: result[name] for name in raw_domains})


def _categorical_domain_from_manifest(
    *, name: str, raw_domain: JSONValue
) -> CategoryDomain:
    if not name:
        raise SolutionIntegrityError("Artifact categorical role name is empty.")
    domain = _require_exact_dict(
        value=raw_domain, label=f"artifact categorical domain {name!r}"
    )
    if set(domain) != {"labels", "codes", "ordered", "values"}:
        raise SolutionIntegrityError(
            f"Artifact categorical domain {name!r} has invalid fields."
        )
    codes_raw = _require_exact_list(
        value=domain.get("codes"),
        label=f"artifact categorical domain {name!r} codes",
    )
    codes = _exact_ints(values=codes_raw, nonnegative=False)
    if codes is None:
        raise SolutionIntegrityError(
            f"Artifact categorical domain {name!r} has non-exact codes."
        )
    return CategoryDomain(
        labels=tuple(
            _require_nonempty_exact_str(
                value=label,
                label=f"artifact categorical domain {name!r} label",
            )
            for label in _require_exact_list(
                value=domain.get("labels"),
                label=f"artifact categorical domain {name!r} labels",
            )
        ),
        codes=codes,
        ordered=_require_exact_bool(
            value=domain.get("ordered"),
            label=f"artifact categorical domain {name!r} ordering",
        ),
        values=_category_values(
            value=domain.get("values"),
            n_codes=len(codes),
            label=f"artifact categorical domain {name!r} values",
        ),
    )


def _category_values(
    *, value: JSONValue, n_codes: int, label: str
) -> tuple[int, ...] | tuple[float, ...] | None:
    """Return a value grid's numbers, one per code; `None` for named categories."""
    if value is None:
        return None
    numbers = _require_exact_list(value=value, label=label)
    ints = tuple(number for number in numbers if type(number) is int)
    floats = tuple(
        number for number in numbers if type(number) is float and math.isfinite(number)
    )
    if len(numbers) != n_codes or n_codes not in (len(ints), len(floats)):
        raise SolutionIntegrityError(
            f"Persisted {label} are not one finite exact number per code."
        )
    return ints or floats


def _required_routes_from_manifest(value: JSONValue) -> frozenset[ReplayRouteIdentity]:
    """Decode an exact set of route identities requiring one artifact."""
    raw_routes = _require_exact_list(value=value, label="artifact required routes")
    routes: list[ReplayRouteIdentity] = []
    for index, raw_route in enumerate(raw_routes):
        route = _require_exact_dict(
            value=raw_route, label=f"artifact required route {index}"
        )
        if set(route) != {"route_id", "route_version"}:
            raise SolutionIntegrityError(
                f"Artifact required route {index} has invalid fields."
            )
        routes.append(
            ReplayRouteIdentity(
                route_id=_require_nonempty_exact_str(
                    value=route.get("route_id"),
                    label=f"artifact required route {index} ID",
                ),
                route_version=_require_positive_exact_int(
                    value=route.get("route_version"),
                    label=f"artifact required route {index} version",
                ),
            )
        )
    if len(set(routes)) != len(routes):
        raise SolutionIntegrityError("Artifact required routes contain a duplicate.")
    return frozenset(routes)


def _metadata_from_manifest(  # noqa: C901, PLR0912, PLR0915
    raw: frozendict[str, JSONValue],
) -> SolutionMetadata:
    """Decode descriptive solution metadata into exact immutable public types."""
    try:
        if set(raw) != {
            "pylcm_version",
            "retention",
            "n_steps",
            "regime_names",
            "solver_types",
            "model_instance_id",
            "model_fingerprint",
            "params_fingerprint",
            "solver_identities",
            "replay_routes",
            "value_schemas",
            "artifact_descriptors",
        }:
            raise ValueError("invalid metadata fields")
        regimes = tuple(
            _require_nonempty_exact_str(value=name, label="regime name")
            for name in _require_exact_list(
                value=raw.get("regime_names"), label="regime names"
            )
        )
        if len(set(regimes)) != len(regimes):
            raise ValueError("duplicate regime name")

        value_schemas: dict[tuple[int, str], ValueArraySchema] = {}
        for item in _require_exact_list(
            value=raw.get("value_schemas"), label="value schemas"
        ):
            if type(item) is not frozendict:
                raise TypeError("value schema is not an object")
            entry = item
            if set(entry) != {
                "step",
                "regime",
                "shape",
                "dtype",
                "axis_names",
                "named_axes",
                "categorical_domains",
            }:
                raise ValueError("invalid value schema fields")
            coordinate = (
                _require_nonnegative_exact_int(
                    value=entry.get("step"), label="value-schema step"
                ),
                _require_nonempty_exact_str(
                    value=entry.get("regime"), label="value-schema regime"
                ),
            )
            if coordinate in value_schemas:
                raise ValueError("duplicate value schema")
            shape = _exact_ints(
                values=_require_exact_list(
                    value=entry.get("shape"), label="value-schema shape"
                ),
                nonnegative=True,
            )
            if shape is None:
                raise TypeError("value-schema shape is not exact")
            axis_names_raw = _require_exact_list(
                value=entry.get("axis_names"), label="value-schema axis names"
            )
            value_schemas[coordinate] = ValueArraySchema(
                shape=shape,
                dtype=_require_numeric_dtype(
                    value=entry.get("dtype"), label="value-schema dtype"
                ),
                axis_names=tuple(
                    _require_nonempty_exact_str(
                        value=name, label="value-schema axis name"
                    )
                    for name in axis_names_raw
                ),
                named_axes=_axis_descriptors_from_manifest(entry.get("named_axes")),
                categorical_domains=_categorical_domains_from_manifest(
                    entry.get("categorical_domains")
                ),
            )

        descriptors: dict[ArtifactRef, ArtifactDescriptor] = {}
        for item in _require_exact_list(
            value=raw.get("artifact_descriptors"), label="artifact descriptors"
        ):
            if type(item) is not frozendict:
                raise TypeError("artifact descriptor is not an object")
            entry = item
            if set(entry) != {
                "step",
                "regime",
                "type_id",
                "schema_version",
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
            }:
                raise ValueError("invalid artifact descriptor fields")
            key = ArtifactKey(
                type_id=_require_nonempty_exact_str(
                    value=entry.get("type_id"), label="artifact type ID"
                ),
                schema_version=_require_positive_exact_int(
                    value=entry.get("schema_version"), label="artifact schema version"
                ),
            )
            ref = ArtifactRef(
                step=_require_nonnegative_exact_int(
                    value=entry.get("step"), label="artifact-descriptor step"
                ),
                regime=_require_nonempty_exact_str(
                    value=entry.get("regime"), label="artifact-descriptor regime"
                ),
                key=key,
            )
            if ref in descriptors:
                raise ValueError("duplicate artifact descriptor")
            descriptors[ref] = ArtifactDescriptor(
                key=key,
                channel=ArtifactChannel(
                    _require_exact_str(
                        value=entry.get("channel"), label="artifact-descriptor channel"
                    )
                ),
                persistence=PersistencePolicy(
                    _require_exact_str(
                        value=entry.get("persistence"),
                        label="artifact-descriptor persistence",
                    )
                ),
                payload_type_id=_require_nonempty_exact_str(
                    value=entry.get("payload_type_id"),
                    label="artifact payload type ID",
                ),
                payload_version=_require_positive_exact_int(
                    value=entry.get("payload_version"),
                    label="artifact payload version",
                ),
                leaf_descriptors=_leaf_descriptors_from_manifest(
                    entry.get("leaf_descriptors")
                ),
                named_axes=_axis_descriptors_from_manifest(entry.get("named_axes")),
                state_roles=tuple(
                    _require_nonempty_exact_str(value=name, label="artifact state role")
                    for name in _require_exact_list(
                        value=entry.get("state_roles"), label="artifact state roles"
                    )
                ),
                action_roles=tuple(
                    _require_nonempty_exact_str(
                        value=name, label="artifact action role"
                    )
                    for name in _require_exact_list(
                        value=entry.get("action_roles"), label="artifact action roles"
                    )
                ),
                categorical_domains=_categorical_domains_from_manifest(
                    entry.get("categorical_domains")
                ),
                required_for=_required_routes_from_manifest(entry.get("required_for")),
                required=_require_exact_bool(
                    value=entry.get("required"), label="artifact requiredness"
                ),
            )

        solver_types = _require_exact_str_mapping(
            value=raw.get("solver_types"), label="solver types"
        )
        identities_raw = _require_exact_dict(
            value=raw.get("solver_identities"), label="solver identities"
        )
        if set(identities_raw) != set(regimes):
            raise ValueError("solver identity coverage")
        identities: dict[str, SolverIdentity] = {}
        for regime in regimes:
            identity_raw = _require_exact_dict(
                value=identities_raw[regime], label="solver identity"
            )
            if set(identity_raw) != {
                "plugin_id",
                "plugin_version",
                "solver_api_version",
            }:
                raise ValueError("invalid solver identity fields")
            identities[regime] = SolverIdentity(
                plugin_id=_require_nonempty_exact_str(
                    value=identity_raw.get("plugin_id"), label="plugin ID"
                ),
                plugin_version=_require_nonempty_exact_str(
                    value=identity_raw.get("plugin_version"), label="plugin version"
                ),
                solver_api_version=_require_positive_exact_int(
                    value=identity_raw.get("solver_api_version"),
                    label="solver API version",
                ),
            )

        routes_raw = _require_exact_dict(
            value=raw.get("replay_routes"), label="replay routes"
        )
        if routes_raw and set(routes_raw) != set(regimes):
            raise ValueError("replay route coverage")
        routes: dict[str, ReplayRouteIdentity | None] = {}
        for regime, route_value in routes_raw.items():
            if route_value is None:
                routes[regime] = None
                continue
            route_raw = _require_exact_dict(value=route_value, label="replay route")
            if set(route_raw) != {"route_id", "route_version"}:
                raise ValueError("invalid replay route fields")
            routes[regime] = ReplayRouteIdentity(
                route_id=_require_nonempty_exact_str(
                    value=route_raw.get("route_id"), label="replay route ID"
                ),
                route_version=_require_positive_exact_int(
                    value=route_raw.get("route_version"), label="replay route version"
                ),
            )
        return SolutionMetadata(
            pylcm_version=_require_nonempty_exact_str(
                value=raw.get("pylcm_version"), label="pylcm version"
            ),
            retention=ResultRetention(
                _require_exact_str(value=raw.get("retention"), label="retention")
            ),
            n_steps=_require_positive_exact_int(
                value=raw.get("n_steps"), label="step count"
            ),
            regime_names=regimes,
            solver_types=frozendict(solver_types),
            model_instance_id=_require_nonempty_exact_str(
                value=raw.get("model_instance_id"), label="model instance ID"
            ),
            model_fingerprint=_require_sha256(
                value=raw.get("model_fingerprint"), label="model fingerprint"
            ),
            params_fingerprint=_require_sha256(
                value=raw.get("params_fingerprint"), label="parameter fingerprint"
            ),
            value_schemas=frozendict(value_schemas),
            solver_identities=frozendict(identities),
            replay_routes=frozendict(routes),
            artifact_descriptors=frozendict(descriptors),
            source=SolutionSource.PERSISTED,
            solver_api_version=SOLVER_API_VERSION,
            solution_schema_version=SOLUTION_SCHEMA_VERSION,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise SolutionIntegrityError(
            "Solution archive contains malformed descriptive metadata."
        ) from error


def _artifact_ref_from_manifest(
    entry: frozendict[str, JSONValue],
) -> ArtifactRef:
    """Decode one exact artifact address from an archive manifest entry."""
    try:
        return ArtifactRef(
            step=_require_nonnegative_exact_int(
                value=entry.get("step"), label="artifact step"
            ),
            regime=_require_nonempty_exact_str(
                value=entry.get("regime"), label="artifact regime"
            ),
            key=ArtifactKey(
                type_id=_require_nonempty_exact_str(
                    value=entry.get("type_id"), label="artifact type ID"
                ),
                schema_version=_require_positive_exact_int(
                    value=entry.get("schema_version"), label="artifact schema version"
                ),
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise SolutionIntegrityError(
            "Archive contains an invalid artifact address."
        ) from error


def _validate_persisted_ref(
    *, ref: ArtifactRef, metadata: SolutionMetadata, label: str
) -> None:
    """Require one persisted address to name a declared step and regime."""
    if ref.step >= metadata.n_steps or ref.regime not in metadata.regime_names:
        raise SolutionIntegrityError(
            f"Persisted {label} {ref!r} has an invalid step or regime."
        )


def _validate_persisted_omission_semantics(
    *,
    ref: ArtifactRef,
    reason: OmissionReason,
    descriptor: ArtifactDescriptor,
    metadata: SolutionMetadata,
) -> None:
    """Check omission facts that are decidable from descriptive metadata alone."""
    selected = _retention_selects_artifact(
        metadata=metadata,
        descriptor=descriptor,
    )
    if not selected and reason not in {
        OmissionReason.NOT_APPLICABLE,
        OmissionReason.NOT_REQUESTED,
    }:
        raise SolutionIntegrityError(
            f"Omission {ref!r} has a reason inconsistent with result retention."
        )
    if (
        selected
        and descriptor.persistence is PersistencePolicy.NOT_PERSISTED
        and reason not in {OmissionReason.NOT_APPLICABLE, OmissionReason.NOT_PERSISTED}
    ):
        raise SolutionIntegrityError(
            f"Omission {ref!r} has a reason inconsistent with persistence policy."
        )
    if (
        selected
        and descriptor.persistence is PersistencePolicy.MODEL_VERIFIABLE
        and reason not in {OmissionReason.NOT_APPLICABLE, OmissionReason.UNSUPPORTED}
    ):
        raise SolutionIntegrityError(
            f"Omission {ref!r} has a reason inconsistent with result retention."
        )
    if (
        descriptor.persistence is PersistencePolicy.MODEL_VERIFIABLE
        and reason is OmissionReason.NOT_PERSISTED
    ):
        raise SolutionIntegrityError(
            f"Omission {ref!r} claims NOT_PERSISTED although its descriptor is "
            "model-verifiable."
        )
    if (
        selected
        and descriptor.persistence is PersistencePolicy.MODEL_VERIFIABLE
        and descriptor.required
        and reason is OmissionReason.UNSUPPORTED
    ):
        raise SolutionIntegrityError(
            f"Required artifact {ref!r} cannot use the UNSUPPORTED omission reason."
        )


def _check_archive_versions(*, manifest: frozendict[str, JSONValue]) -> None:
    """Reject unsupported archive, solver, and solution schema versions exactly."""
    expected_ints = (
        ("format_version", SOLUTION_FORMAT_VERSION),
        ("solver_api_version", SOLVER_API_VERSION),
        ("solution_schema_version", SOLUTION_SCHEMA_VERSION),
    )
    mismatches = [
        f"{name}={manifest.get(name)!r} (expected {version})"
        for name, version in expected_ints
        if type(manifest.get(name)) is not int or manifest.get(name) != version
    ]
    if (
        type(manifest.get("pylcm_version")) is not str
        or manifest.get("pylcm_version") != PYLCM_VERSION
    ):
        mismatches.append(
            f"pylcm_version={manifest.get('pylcm_version')!r} "
            f"(expected {PYLCM_VERSION!r})"
        )
    if mismatches:
        raise IncompatibleSolutionError(
            "Solution archive uses incompatible versions: " + "; ".join(mismatches)
        )


__all__ = ["load_solution_archive", "save_solution_archive"]


# An archive is written under this suffix until it is complete or left unfinished.
_PARTIAL_SUFFIX: Final = ".h5.partial"
_COMPLETE_SUFFIX: Final = ".h5"
_INCOMPLETE_SUFFIX: Final = ".incomplete"
# The dataset holding an unfinished archive's record, in place of the manifest.
_INCOMPLETE_DATASET: Final = "incomplete"


class _ArchiveFile:
    """Where one archive's file is, and its handle while it is written.

    A complete archive is deleted once nothing reads it any more: every value
    entry holds this object, so the file goes with the last of them. One that
    was never finished, because the call writing it failed, is closed and kept
    as incomplete, with the record it already holds.
    """

    def __init__(self, *, path: Path, handle: h5py.File) -> None:
        self.path = path
        self.handle: h5py.File | None = handle
        self.lock = threading.Lock()
        self.completed_for: weakref.ref[SolutionResult] | None = None
        self._fate = _ArchiveFate(path=path, handle=handle)
        weakref.finalize(self, _settle_archive, self._fate)

    def publish(self, *, path: Path, deletable: bool) -> None:
        """Record the archive's final name, and whether it goes with its readers."""
        self.path = path  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state
        self.handle = None  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state
        self._fate.path = path  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state
        self._fate.handle = None  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state
        self._fate.delete = deletable  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state

    def read(self, *, dataset: str) -> np.ndarray:
        """Read one dataset, through the writing handle while the file is open."""
        with self.lock:
            if self.handle is not None:
                return np.asarray(self.handle[dataset][()])
            with h5py.File(self.path, "r") as archive:
                return np.asarray(archive[dataset][()])


@dataclass(kw_only=True)  # noqa: IMM004 - follows the archive file until its last reader is gone
class _ArchiveFate:
    """What becomes of an archive's file once nothing reads it any more."""

    path: Path
    """Where the file is now."""

    handle: h5py.File | None
    """The writing handle while the file was never published."""

    delete: bool = False
    """Whether the published file goes with its last reader."""


@dataclass(frozen=True, kw_only=True, eq=False)
class DiskValueEntry(_LazyEntry):
    """One value a solve wrote to its archive, read back onto its sharding."""

    file: _ArchiveFile
    """The archive file the value is in."""

    dataset: str
    """Path of the value's dataset in the archive."""

    identity: frozendict[str, FrozenJSONValue]
    """The identity the value's checksum covers."""

    sha256: str
    """Checksum of the value as written."""

    sharding: jax.sharding.Sharding
    """Sharding the solve published the value on."""

    shape: tuple[int, ...]
    """Shape of the value."""

    dtype: np.dtype
    """Dtype of the value."""

    weak_type: bool = False
    """Whether the solve published the value weakly typed."""

    budget_bytes: int | None = None
    """Per-device budget of the solve that wrote the value; `None` unbudgeted."""

    @property
    def load_state(self) -> LoadState:
        """Nothing of a value on disk is in memory until it is read."""
        return LoadState.UNLOADED

    @classmethod
    def _admit_joint_materialization(cls, *, entries: tuple[_LazyEntry, ...]) -> None:
        """Refuse to place disk-stored values on the devices together above budget."""
        admit_values_on_devices(
            layouts=tuple(
                (
                    jax.ShapeDtypeStruct(
                        entry.shape, entry.dtype, sharding=entry.sharding
                    ),
                    entry.budget_bytes,
                )
                for entry in entries
                if isinstance(entry, DiskValueEntry)
            ),
            where="disk-stored",
        )

    def device_stand_in(self) -> jax.ShapeDtypeStruct:
        """Describe the value as the array a read places on its devices."""
        return jax.ShapeDtypeStruct(
            self.shape,
            self.dtype,
            sharding=self.sharding.with_memory_kind("device"),
            weak_type=self.weak_type,
        )

    def host_value(self) -> np.ndarray:
        """Read the value from the archive and verify it against its checksum.

        Raises:
            SolutionIntegrityError: The bytes read differ from those written.

        """
        array = self.file.read(dataset=self.dataset)
        if _array_checksum(identity=self.identity, array=array) != self.sha256:
            raise SolutionIntegrityError(
                f"Value {self.dataset!r} in {self.file.path} differs from what the "
                "solve wrote."
            )
        return array

    def materialize(self, *, template: UncheckedArtifact | None = None) -> jax.Array:
        """Read the value onto the devices it was solved on.

        Raises:
            SolutionIntegrityError: The bytes read differ from those written.
            IncompatibleSolutionError: The active JAX configuration would narrow it.

        """
        del template
        return place_stored_leaf(
            array=self.host_value(),
            sharding=self.sharding.with_memory_kind("device"),
            weak_type=self.weak_type,
            label=f"value {self.dataset!r}",
        )

    def fresh_value(self) -> jax.Array:
        """Read the value into device buffers owned by this reader alone."""
        return self.materialize()


@dataclass(frozen=True, kw_only=True, eq=False)
class DiskPolicyEntry(_LazyEntry):
    """One simulation policy a solve wrote to its archive, read back onto devices.

    It is written as `SolutionResult.save` writes the policy artifact, one
    checksummed leaf per array of the policy, so the completed archive refers to
    it without writing it again.
    """

    file: _ArchiveFile
    """The archive file the policy is in."""

    tree: jax.tree_util.PyTreeDef
    """Structure of the policy, rebuilt around the leaves read back."""

    leaves: tuple[_LeafRecord, ...]
    """Manifest entry of each leaf: its dataset, identity and checksum."""

    shardings: tuple[jax.sharding.Sharding, ...]
    """Sharding the solve published each leaf on."""

    weak_types: tuple[bool, ...]
    """Whether the solve published each leaf weakly typed."""

    @property
    def load_state(self) -> LoadState:
        """Nothing of a policy on disk is in memory until it is read."""
        return LoadState.UNLOADED

    def materialize(
        self, *, template: UncheckedArtifact | None = None
    ) -> ArtifactPayload:
        """Read the policy and place each leaf on the devices it was solved on.

        Raises:
            SolutionIntegrityError: The bytes read differ from those written.
            IncompatibleSolutionError: The active JAX configuration would narrow a
                leaf.

        """
        del template
        return jax.tree_util.tree_unflatten(
            self.tree,
            [
                place_stored_leaf(
                    array=array,
                    sharding=sharding.with_memory_kind("device"),
                    weak_type=weak_type,
                    label=f"policy leaf {leaf.dataset!r}",
                )
                for array, sharding, weak_type, leaf in zip(
                    self._read_leaves(),
                    self.shardings,
                    self.weak_types,
                    self.leaves,
                    strict=True,
                )
            ],
        )

    def host_payload(self) -> SimulationPolicy:
        """Read the policy onto the CPU device, for checks that run on the host.

        Raises:
            SolutionIntegrityError: The bytes read differ from those written.
            IncompatibleSolutionError: The active JAX configuration would narrow a
                leaf.

        """
        cpu = jax.sharding.make_single_device_sharding(
            jax.devices("cpu")[0], memory_kind="device"
        )
        return jax.tree_util.tree_unflatten(
            self.tree,
            [
                place_stored_leaf(
                    array=array,
                    sharding=cpu,
                    weak_type=weak_type,
                    label=f"policy leaf {leaf.dataset!r}",
                )
                for array, weak_type, leaf in zip(
                    self._read_leaves(), self.weak_types, self.leaves, strict=True
                )
            ],
        )

    def device_stand_in(self) -> SimulationPolicy:
        """Describe the policy as the one a read places on its devices."""
        return jax.tree_util.tree_unflatten(
            self.tree,
            [
                jax.ShapeDtypeStruct(
                    leaf.shape,
                    np.dtype(leaf.dtype),
                    sharding=sharding.with_memory_kind("device"),
                    weak_type=weak_type,
                )
                for leaf, sharding, weak_type in zip(
                    self.leaves, self.shardings, self.weak_types, strict=True
                )
            ],
        )

    def _read_leaves(self) -> tuple[np.ndarray, ...]:
        """Read every leaf from the archive and verify it against its checksum.

        Raises:
            SolutionIntegrityError: The bytes read differ from those written.

        """
        arrays = []
        for leaf in self.leaves:
            array = self.file.read(dataset=leaf.dataset)
            if _array_checksum(identity=leaf.identity, array=array) != leaf.sha256:
                raise SolutionIntegrityError(
                    f"Policy leaf {leaf.dataset!r} in {self.file.path} differs "
                    "from what the solve wrote."
                )
            arrays.append(array)
        return tuple(arrays)


class _SolutionArchiveFile:
    """A solve's archive file while values are written to it, and how it ends.

    The file is `<name>.h5.partial` in `directory` while it is written. From its
    creation it holds a record of the solve and of how far the solve got, kept
    current as each period or code lands, so a failure anywhere leaves the record
    on disk with nothing to do on the way out; once nothing reads the file it is
    renamed to `<name>.incomplete`, which `load_solution` refuses. Completing it
    replaces the record with the result's artifacts and the manifest, in the
    format `SolutionResult.save` writes, and renames it to `<name>.h5`.

    Should flushing or renaming the completed file fail, that error is raised and
    the file is kept as `<name>.incomplete`. It then holds the full manifest and
    no record, and `load_solution` accepts it, since it verifies every payload
    against its checksum.
    """

    def __init__(
        self,
        *,
        directory: Path,
        name: str,
        record: frozendict[str, JSONValue],
        budget_bytes: int | None = None,
    ) -> None:
        """Create the file with `record`, the facts known before the solve runs.

        Raises:
            ValueStorageError: The file could not be created in `directory`.

        """
        self._directory = directory
        self._name = name
        self._budget_bytes = budget_bytes
        self._record = record
        path = directory / f"{name}{_PARTIAL_SUFFIX}"
        try:
            handle = h5py.File(path, "x")
        except OSError as error:
            raise ValueStorageError(
                f"Could not create the value archive {path} in the directory "
                f"ExecutionConfig.value_storage names, {directory}."
            ) from error
        self._file = _ArchiveFile(path=path, handle=handle)
        self._handle = handle
        self._payloads = handle.create_group(_PAYLOAD_GROUP)
        self._counter = 0
        with self._file.lock:
            self._write_record()

    @property
    def path(self) -> Path:
        """The file's current path, `<name>.h5.partial` while it is written."""
        return self._file.path

    def describe(self, **fields: JSONValue) -> None:
        """Add facts about the solve to the record in the file."""
        with self._file.lock:
            self._record = self._record | fields  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state
            self._write_record()

    def _write_record(self) -> None:
        """Replace the record in the file and flush it; the caller holds the lock.

        Raises:
            ValueStorageError: The record could not be written.

        """
        encoded = json.dumps(self._record, sort_keys=True, allow_nan=False).encode()
        try:
            if _INCOMPLETE_DATASET in self._handle:
                del self._handle[_INCOMPLETE_DATASET]  # noqa: IMM007 - writer: records what the open archive holds so far
            self._handle.create_dataset(
                _INCOMPLETE_DATASET, data=np.frombuffer(encoded, dtype=np.uint8)
            )
            self._handle.flush()
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueStorageError(
                f"Could not record how far the solve got in {self._file.path}."
            ) from error

    def _complete(
        self,
        *,
        solution: SolutionResultBoundary,
        value_entries: tuple[FrozenJSONValue, ...],
        written: frozendict[tuple[int, RegimeName], jax.ShapeDtypeStruct],
        artifact_entries: frozendict[ArtifactRef, _WrittenPayload] = frozendict({}),
    ) -> Path:
        """Add the result's artifacts and manifest beside written payloads; publish.

        `artifact_entries` are the manifest entries of artifacts already written.
        """
        snapshot = _prepare_solution_for_save(
            solution=solution,
            written_values=written,
            written_artifacts=artifact_entries,
        )
        with self._file.lock:
            # A written artifact the result does not persist leaves the file, so
            # the archive holds exactly what its manifest lists.
            for ref, written_artifact in artifact_entries.items():
                if ref not in snapshot.reused_artifacts:
                    del self._payloads[written_artifact.address]  # noqa: IMM007 - writer: records what the open archive holds so far
            _write_archive_contents(
                archive=self._handle,
                payloads=self._payloads,
                snapshot=snapshot,
                value_entries=value_entries,
                counter=self._counter,
                artifact_entries=tuple(
                    artifact_entries[ref].entry for ref in snapshot.reused_artifacts
                ),
            )
            # The record goes only once the manifest is in, so the file always
            # holds one of the two.
            del self._handle[_INCOMPLETE_DATASET]  # noqa: IMM007 - writer: records what the open archive holds so far
            self._handle.flush()
            self._handle.close()
            with self._file.path.open("r+b") as file_handle:
                os.fsync(file_handle.fileno())
            path = self._directory / f"{self._name}{_COMPLETE_SUFFIX}"
            self._file.path.replace(path)
            self._file.publish(path=path, deletable=True)
            self._file.completed_for = weakref.ref(solution)  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state
            return path


class StreamedSolutionArchive(_SolutionArchiveFile):
    """One period-major solve's archive, written value by value while it runs."""

    def __init__(
        self,
        *,
        directory: Path,
        name: str,
        record: frozendict[str, JSONValue],
        budget_bytes: int | None = None,
    ) -> None:
        super().__init__(
            directory=directory,
            name=name,
            record=frozendict({**record, "last_completed_step": None}),
            budget_bytes=budget_bytes,
        )
        self._written_periods: frozenset[int] = frozenset()
        self._value_entries: list[FrozenJSONValue] = []  # noqa: IMM001 - writer-owned, filled per value; handed out as a tuple
        self._written: dict[tuple[int, RegimeName], jax.ShapeDtypeStruct] = {}  # noqa: IMM001 - writer-owned, filled per value; handed out as a frozendict
        self._artifact_entries: dict[ArtifactRef, _WrittenPayload] = {}  # noqa: IMM001 - writer-owned, filled per policy; handed out as a frozendict

    def write_value(
        self,
        *,
        period: int,
        regime: RegimeName,
        value: np.ndarray,
        sharding: jax.sharding.Sharding,
        weak_type: bool = False,
    ) -> DiskValueEntry:
        """Write one value and return the entry that reads it back.

        `weak_type` is whether the solve published the value weakly typed, which a
        read restores.
        """
        prepared = _prepare_payload(
            payload=value,
            identity=frozendict({"kind": "value", "step": period, "regime": regime}),
        )
        with self._file.lock:
            address = f"{self._counter:08d}"
            self._counter += 1  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state
            written = _write_payload_entry(
                payloads=self._payloads, address=address, prepared=prepared
            )
            self._value_entries.append(written.entry)
            self._written[(period, regime)] = jax.ShapeDtypeStruct(  # noqa: IMM007 - writer: records what the open archive holds so far
                value.shape, value.dtype
            )
        leaf = written.leaves[0]
        return DiskValueEntry(
            file=self._file,
            dataset=leaf.dataset,
            identity=leaf.identity,
            sha256=leaf.sha256,
            sharding=sharding,
            shape=value.shape,
            dtype=value.dtype,
            weak_type=weak_type,
            budget_bytes=self._budget_bytes,
        )

    def write_policy(
        self, *, period: int, regime: RegimeName, policy: SimulationPolicy
    ) -> DiskPolicyEntry:
        """Write one simulation policy as its replay artifact; return its reader."""
        ref = ArtifactRef(step=period, regime=regime, key=SIMULATION_POLICY)
        prepared = _prepare_payload(
            payload=policy,
            identity=frozendict(
                {
                    "kind": "artifact",
                    "step": period,
                    "regime": regime,
                    "type_id": SIMULATION_POLICY.type_id,
                    "schema_version": SIMULATION_POLICY.schema_version,
                    "channel": ArtifactChannel.REPLAY.value,
                }
            ),
        )
        with self._file.lock:
            address = f"{self._counter:08d}"
            self._counter += 1  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state
            written = _write_payload_entry(
                payloads=self._payloads, address=address, prepared=prepared
            )
            self._artifact_entries[ref] = written  # noqa: IMM007 - writer: records what the open archive holds so far
        leaves, tree = jax.tree_util.tree_flatten(policy)
        return DiskPolicyEntry(
            file=self._file,
            tree=tree,
            leaves=written.leaves,
            shardings=tuple(leaf.sharding for leaf in leaves),
            weak_types=tuple(leaf.weak_type for leaf in leaves),
        )

    def mark_period_written(self, *, period: int) -> None:
        """Record, in the file too, that every value of `period` is in it.

        Raises:
            ValueStorageError: The record could not be written.

        """
        with self._file.lock:
            self._written_periods |= {period}  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state
            self._record = self._record | {  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state
                "last_completed_step": min(self._written_periods)
            }
            self._write_record()

    def complete(self, *, solution: SolutionResultBoundary) -> Path:
        """Add the result's artifacts and manifest, and publish the archive.

        Returns:
            The path of the complete archive.

        """
        return self._complete(
            solution=solution,
            value_entries=tuple(self._value_entries),
            written=frozendict(self._written),
            artifact_entries=frozendict(self._artifact_entries),
        )


class BlockedSolutionArchive(_SolutionArchiveFile):
    """One block-major solve's archive, filled one code's blocks at a time.

    Each value has one dataset of its full shape; a code's block goes into the
    code's slice along the blocked state's axis, or fills the dataset of a value
    without that axis, which is the same for every code. A value's checksum covers the
    complete value, so it is computed at completion, reading each value back once.
    """

    def __init__(
        self,
        *,
        directory: Path,
        name: str,
        record: frozendict[str, JSONValue],
        budget_bytes: int | None = None,
    ) -> None:
        super().__init__(
            directory=directory,
            name=name,
            record=frozendict(
                {**record, "last_completed_step": None, "completed_codes": ()}
            ),
            budget_bytes=budget_bytes,
        )
        self._codes: tuple[int, ...] = ()
        self._coordinates: tuple[tuple[int, RegimeName], ...] = ()
        self._datasets: dict[tuple[int, RegimeName], tuple[str, int | None]] = {}  # noqa: IMM001 - writer-owned dataset per value, filled per block; never handed out
        self._written_codes: tuple[int, ...] = ()

    def prepare(
        self, *, codes: tuple[int, ...], coordinates: tuple[tuple[int, RegimeName], ...]
    ) -> None:
        """Record the block axis and the time and regime layout for publication."""
        self._codes = codes  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state
        self._coordinates = coordinates  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state

    def write_block(
        self,
        *,
        code: int,
        coordinate: tuple[int, RegimeName],
        block: np.ndarray,
        axis: int | None,
        full_shape: tuple[int, ...],
    ) -> None:
        """Write one code's block of one value into the value's dataset."""
        with self._file.lock:
            if coordinate not in self._datasets:
                address = f"{self._counter:08d}"
                self._counter += 1  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state
                self._payloads.create_group(address).create_dataset(
                    "leaf_0000", shape=full_shape, dtype=block.dtype
                )
                self._datasets[coordinate] = (address, axis)  # noqa: IMM007 - writer: records what the open archive holds so far
            address, _ = self._datasets[coordinate]
            dataset = self._payloads[address]["leaf_0000"]
            dataset[self._slice(code=code, axis=axis, ndim=len(full_shape))] = block

    def read_block(
        self, *, code: int, coordinate: tuple[int, RegimeName]
    ) -> np.ndarray:
        """Read one code's block of one value back from the file."""
        address, axis = self._datasets[coordinate]
        dataset_path = f"{_PAYLOAD_GROUP}/{address}/leaf_0000"
        with self._file.lock:
            if self._file.handle is not None:
                dataset = self._file.handle[dataset_path]
                return np.asarray(
                    dataset[self._slice(code=code, axis=axis, ndim=dataset.ndim)]
                )
            with h5py.File(self._file.path, "r") as archive:
                dataset = archive[dataset_path]
                return np.asarray(
                    dataset[self._slice(code=code, axis=axis, ndim=dataset.ndim)]
                )

    def mark_code_written(self, *, code: int) -> None:
        """Record, in the file too, that every block of `code` is in it.

        Raises:
            ValueStorageError: The record could not be written.

        """
        with self._file.lock:
            self._written_codes = (*self._written_codes, code)  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state
            self._record = self._record | {"completed_codes": self._written_codes}  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state
            self._write_record()

    @property
    def archive_file(self) -> _ArchiveFile:
        """The file every block of this archive is read from."""
        return self._file

    def complete(self, *, solution: SolutionResultBoundary) -> Path:
        """Checksum every assembled value, add artifacts and manifest; publish.

        Returns:
            The path of the complete archive.

        """
        value_entries: list[FrozenJSONValue] = []
        written: dict[tuple[int, RegimeName], jax.ShapeDtypeStruct] = {}
        with self._file.lock:
            handle = cast("h5py.File", self._file.handle)
            if self._datasets.keys() != set(self._coordinates):
                raise SolutionIntegrityError(
                    "Blocked archive is missing solved values."
                )
            for period, regime in self._coordinates:
                address, _ = self._datasets[period, regime]
                array = np.asarray(handle[f"{_PAYLOAD_GROUP}/{address}/leaf_0000"][()])
                identity: frozendict[str, JSONValue] = frozendict(
                    {"kind": "value", "step": period, "regime": regime}
                )
                leaf_identity = freeze_json(
                    identity | {"address": address, "leaf": 0, "path": ()}
                )
                value_entries.append(
                    _payload_entry(
                        identity=identity,
                        address=address,
                        payload_kind="array",
                        leaves=(
                            _LeafRecord(
                                dataset=f"{_PAYLOAD_GROUP}/{address}/leaf_0000",
                                path=(),
                                shape=array.shape,
                                dtype=array.dtype.str,
                                identity=leaf_identity,
                                sha256=_array_checksum(
                                    identity=leaf_identity, array=array
                                ),
                            ),
                        ),
                    )
                )
                written[(period, regime)] = jax.ShapeDtypeStruct(
                    array.shape, array.dtype
                )
        return self._complete(
            solution=solution,
            value_entries=tuple(value_entries),
            written=frozendict(written),
        )

    def _slice(self, *, code: int, axis: int | None, ndim: int) -> tuple[slice, ...]:
        """Select one code's position along the blocked axis; everything without one."""
        position = self._codes.index(code)
        return tuple(
            slice(position, position + 1) if dim == axis else slice(None)
            for dim in range(ndim)
        )


# The repository root of a source checkout of pylcm, this file's fourth parent.
_PYLCM_CHECKOUT: Final = Path(__file__).resolve().parents[3]


def pylcm_commit() -> str | None:
    """The git commit of the running pylcm, as an incomplete archive records it.

    A source checkout, as in an editable install, answers from git itself, so a
    commit made after installing counts; `-dirty` marks changed tracked files.
    Otherwise the commit the build recorded is used, then the one in the version
    string; `None` when neither names one.
    """
    commit = checkout_commit(checkout=_PYLCM_CHECKOUT)
    if commit is not None:
        return commit
    if _version.commit_id is not None:
        return _version.commit_id
    match = re.search(r"\+g([0-9a-f]+)", PYLCM_VERSION)
    return None if match is None else match.group(1)


def checkout_commit(*, checkout: Path) -> str | None:
    """The commit of the repository rooted at `checkout`, `-dirty` if changed.

    `None` without git, or when `checkout` is not a repository's root: inside
    another repository, as an install in a project's virtual environment is,
    git would answer for that repository instead.
    """

    def git(*args: str) -> str:
        return subprocess.run(  # noqa: S603
            ["git", "-C", str(checkout), *args],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() != checkout.resolve():
            return None
        head = git("rev-parse", "HEAD")
        changed = git("status", "--porcelain", "--untracked-files=no")
    except OSError, subprocess.CalledProcessError:
        return None
    return head + ("-dirty" if changed else "")


def place_stored_leaf(
    *,
    array: np.ndarray | jax.Array,
    sharding: jax.sharding.Sharding,
    weak_type: bool,
    label: str,
) -> jax.Array:
    """Place one leaf a solve stored off the device as the solve published it.

    Raises:
        IncompatibleSolutionError: The active JAX configuration would narrow the
            leaf, as when x64 was turned off after the solve.

    """
    target_dtype = np.dtype(jax.dtypes.canonicalize_dtype(array.dtype))
    if target_dtype != np.dtype(array.dtype):
        raise IncompatibleSolutionError(
            f"Stored {label} has dtype {array.dtype!s}, but the active JAX "
            f"configuration would materialize it as {target_dtype!s}. Enable the "
            "dtype configuration the solve ran with instead of narrowing its values."
        )
    placed = jax.device_put(array, sharding)
    return _convert_element_type(placed, weak_type=True) if weak_type else placed


class WrittenPeriod(NamedTuple):
    """One period a writer has put in the archive, with the entries reading it."""

    period: int
    values: frozendict[RegimeName, DiskValueEntry]
    policies: frozendict[RegimeName, DiskPolicyEntry]


class PeriodValueWriter:
    """Writes a solve's host-stored values to its archive from a background thread.

    Each period's values and simulation policies go in one job, in solve order. A
    submit returns the periods whose writes have finished, with the entries that
    read them back, so the caller can drop their host copies. A submit queues its
    period first and then waits while more than `max_pending` periods are still
    unwritten, so host memory holds at most `max_pending + 1` unwritten periods,
    three by default.

    The wait has no timeout, by design: a write that never returns, as on a
    stalled network volume, holds the solve until it does. A solve cannot go on
    without its values, and giving up on a write that may still land would leave
    a file whose record no longer says what is in it.
    """

    def __init__(
        self, *, archive: StreamedSolutionArchive, max_pending: int = 2
    ) -> None:
        self._archive = archive
        self._max_pending = max_pending
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="lcm-value-writer"
        )
        self._pending: collections.deque[Future[WrittenPeriod]] = collections.deque()  # noqa: IMM001 - writer queue of in-flight periods, drained in order
        # Set by the writer thread once a period's job fails. Later periods are then
        # not written, so the written periods stay those from the end of the solve.
        self._failed = False

    def submit(
        self,
        *,
        period: int,
        values: frozendict[RegimeName, jax.Array],
        policies: frozendict[RegimeName, SimulationPolicy] = frozendict({}),
    ) -> tuple[WrittenPeriod, ...]:
        """Queue one period's host copies; return the periods now written."""
        self._pending.append(
            self._executor.submit(
                self._write, period=period, values=values, policies=policies
            )
        )
        written = []
        while self._pending and (
            len(self._pending) > self._max_pending or self._pending[0].done()
        ):
            written.append(self._pending.popleft().result())
        return tuple(written)

    def drain(self) -> tuple[WrittenPeriod, ...]:
        """Wait for every queued period and return them all."""
        written = tuple(future.result() for future in self._pending)
        self._pending.clear()
        return written

    def close(self) -> None:
        """Let queued writes finish, so the archive records how far they got."""
        self._executor.shutdown(wait=True)

    def _write(
        self,
        *,
        period: int,
        values: frozendict[RegimeName, jax.Array],
        policies: frozendict[RegimeName, SimulationPolicy],
    ) -> WrittenPeriod:
        """Write one period, naming the value or policy and file of a failed write.

        Raises:
            ValueStorageError: A value or policy could not be written, or an
                earlier period's write failed.

        """
        if self._failed:
            msg = f"Did not write step {period}: an earlier step's write failed."
            raise ValueStorageError(msg)
        try:
            return self._write_period(period=period, values=values, policies=policies)
        except BaseException:
            self._failed = True  # noqa: IMM007 - file writer's bookkeeping of the archive it writes, not engine state
            raise

    def _write_period(
        self,
        *,
        period: int,
        values: frozendict[RegimeName, jax.Array],
        policies: frozendict[RegimeName, SimulationPolicy],
    ) -> WrittenPeriod:
        """Write one period's values and policies, then record it in the file.

        Raises:
            ValueStorageError: A value, policy or the record could not be written.

        """
        entries: dict[RegimeName, DiskValueEntry] = {}
        for regime, value in values.items():
            with self._naming_failure(period=period, regime=regime):
                entries[regime] = self._archive.write_value(
                    period=period,
                    regime=regime,
                    value=np.asarray(value),
                    sharding=value.sharding,
                    weak_type=value.weak_type,
                )
        policy_entries: dict[RegimeName, DiskPolicyEntry] = {}
        for regime, policy in policies.items():
            with self._naming_failure(period=period, regime=regime):
                policy_entries[regime] = self._archive.write_policy(
                    period=period, regime=regime, policy=policy
                )
        self._archive.mark_period_written(period=period)
        return WrittenPeriod(
            period=period,
            values=frozendict(entries),
            policies=frozendict(policy_entries),
        )

    @contextlib.contextmanager
    def _naming_failure(self, *, period: int, regime: RegimeName) -> Generator[None]:
        """Turn a failed write into an error naming its period, regime and file.

        Raises:
            ValueStorageError: The write in the block failed.

        """
        try:
            yield
        except (OSError, RuntimeError, ValueError) as error:
            raise value_storage_error(
                action="write",
                period=period,
                regime=regime,
                destination=str(self._archive.path),
            ) from error


def _settle_archive(fate: _ArchiveFate) -> None:
    """Delete a complete archive, or keep a never-finished one as incomplete."""
    with contextlib.suppress(OSError, ValueError):
        if fate.handle is not None:
            fate.handle.close()
            fate.path.replace(
                fate.path.with_name(
                    fate.path.name.removesuffix(_PARTIAL_SUFFIX) + _INCOMPLETE_SUFFIX
                )
            )
        elif fate.delete:
            fate.path.unlink()


def _archive_file_of(*, entry: _LazyEntry | FloatND) -> _ArchiveFile | None:
    """Return the archive file a value entry reads from, if it reads from one.

    A block-major entry reads through its retention, which knows its archive.
    """
    if isinstance(entry, DiskValueEntry):
        return entry.file
    owner = getattr(entry, "owner", None)
    archive_file = getattr(owner, "archive_file", None)
    return archive_file if isinstance(archive_file, _ArchiveFile) else None


def _streamed_archive_of(*, solution: SolutionResultBoundary) -> Path | None:
    """Return the archive a solve wrote for exactly this result, if there is one.

    Every value of the result must read from one complete archive that was
    completed from this very result object, so the file holds what saving the
    result would write.
    """
    values = solution.values if type(solution) is SolutionResult else None
    if type(values) is not ValueStore:
        return None
    file = None
    for entry in values._entries.values():  # noqa: SLF001
        candidate = _archive_file_of(entry=entry)
        if candidate is None or (file is not None and file is not candidate):
            return None
        file = candidate
    if file is None:
        return None
    if (
        file.handle is not None
        or file.completed_for is None
        or file.completed_for() is not solution
    ):
        return None
    return file.path
