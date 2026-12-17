"""Lazy entries that materialize a canonical value or artifact payload once."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Protocol, cast, runtime_checkable

import jax
import numpy as np
import numpy.typing as npt

from lcm._solver_api.authority import (
    ArtifactAuthority,
    _ArrayCopier,
    _artifact_authority_template_snapshot,
    _CanonicalArtifactTemplate,
    _canonicalize_artifact_payload_snapshot,
    _copy_artifact_array_leaf,
    _reconstruct_artifact_from_template_snapshot,
)
from lcm._solver_api.identity import (
    ArtifactPayload,
    LoadState,
    UncheckedArtifact,
    may_be_written,
)
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import FloatND
lazy from _lcm.persistence.solution import _LazyHdf5Entry
lazy from _lcm.typing import ReadOnlyHostArray

# One numerical solution value: a device or host array, a NumPy scalar, or a real
# Python number.
type _SolutionValue = (
    jax.Array | npt.NDArray[np.generic] | np.generic | bool | int | float
)
# One owned copy of a solution value; its host arrays are read-only.
type _OwnedSolutionValue = (
    jax.Array | ReadOnlyHostArray | np.generic | bool | int | float
)


@runtime_checkable
class _ValueMaterializer(Protocol):  # noqa: PYI046 — private store boundary protocol
    """Call-local trusted value loader; never retained by a public store."""

    def __call__[C: _ArrayCopier](
        self, *, entry: _LazyEntry, array_copier: C
    ) -> tuple[ArtifactPayload, C]:
        """Materialize one explicitly admitted entry with its private ownership.

        Returns the payload and the owner that holds its upload and copy.
        """
        ...


class _LazyEntry(ABC):
    """Private implementation hook shared by value and artifact stores."""

    @property
    @abstractmethod
    def load_state(self) -> LoadState:
        """Return the materialization state without loading the entry."""

    @abstractmethod
    def materialize(
        self, *, template: UncheckedArtifact | None = None
    ) -> ArtifactPayload:
        """Load and verify the entry, optionally rebuilding a declared PyTree."""

    def host_value(self) -> npt.NDArray[np.generic] | None:
        """Return the value as a host array without placing it on a device.

        `None` for an entry whose value is only available on a device.
        """
        return None

    def fresh_value(self) -> FloatND | None:
        """Return the value in a validated buffer no other reader can reach.

        A store hands such a value out as it is, without its defensive copy.
        `None` for an entry that cannot establish that ownership, whose value the
        store copies instead.
        """
        return None

    @classmethod
    def _admit_joint_materialization(cls, *, entries: tuple[_LazyEntry, ...]) -> None:
        """Refuse, before any is loaded, entries of this kind that cannot coexist.

        A store calls this once with every entry of this kind it is about to
        materialize together. Entries that load independently admit anything.
        """
        del entries

    def materialize_from_template_snapshot[C: _ArrayCopier | None](
        self,
        *,
        template_snapshot: _CanonicalArtifactTemplate,
        array_copier: C,
        host_uploads: bool = False,
    ) -> tuple[ArtifactPayload, C]:
        """Fallback for lazy implementations that only consume a template object."""
        del host_uploads
        if array_copier is not None:
            raise ExecutionPlanningError(
                "This lazy entry has no owned artifact materialization route."
            )
        if type(template_snapshot) is not _CanonicalArtifactTemplate:
            raise TypeError("Lazy materialization requires an exact template snapshot.")
        template = _reconstruct_artifact_from_template_snapshot(
            template_snapshot=template_snapshot,
            leaves=tuple(template_snapshot.leaves),
        )
        return self.materialize(template=template), array_copier


def _materialize_entry[C: _ArrayCopier | None](
    *,
    entry: _LazyEntry | UncheckedArtifact,
    template: UncheckedArtifact | None = None,
    template_snapshot: _CanonicalArtifactTemplate | None = None,
    array_copier: C,
    host_uploads: bool = False,
) -> tuple[ArtifactPayload, C]:
    """Materialize an internal lazy entry while leaving eager objects untouched.

    With `host_uploads` the owner of the copies also admits the uploads. The
    payload comes with the owner that holds its leaves.
    """
    if isinstance(entry, _LazyEntry):
        if template is not None and template_snapshot is not None:
            raise TypeError("Supply a template or a template snapshot, not both.")
        if template_snapshot is not None:
            if array_copier is None:
                return (
                    _frozen_host_leaves(
                        entry.materialize_from_template_snapshot(
                            template_snapshot=template_snapshot, array_copier=None
                        )[0]
                    ),
                    array_copier,
                )
            if type(entry) not in {_CanonicalArtifactEntry, _LazyHdf5Entry}:
                raise ExecutionPlanningError(
                    "Owned artifact loading requires an exact built-in entry."
                )
            return entry.materialize_from_template_snapshot(
                template_snapshot=template_snapshot,
                array_copier=array_copier,
                host_uploads=host_uploads,
            )
        if array_copier is not None:
            raise ExecutionPlanningError(
                "Owned artifact loading requires its original template snapshot."
            )
        return _frozen_host_leaves(entry.materialize(template=template)), array_copier
    return entry, array_copier


def _frozen_host_leaves(payload: UncheckedArtifact) -> ArtifactPayload:
    """Replace a writable host array a lazy entry returned by a read-only copy.

    A lazy entry may hand back an array it still holds or shares with a user, so
    the engine never flips that array's flag: it stores its own frozen copy. An
    artifact graph is rebuilt from its plan around device leaves and is returned
    as is: walking it would run its plugin's flatten callbacks.
    """
    return _frozen_host_leaf(payload)


def _frozen_host_leaf(leaf: UncheckedArtifact) -> UncheckedArtifact:
    """Return a read-only copy of a writable NumPy leaf, any other leaf as is.

    A read-only view of a writable array is refused rather than copied: an
    artifact can be large, and the entry would see the holder's later writes.
    """
    if not isinstance(leaf, np.ndarray):
        return leaf
    if not leaf.flags.writeable:
        if may_be_written(leaf):
            raise TypeError(
                "A lazy artifact entry returned a read-only view of a writable "
                "NumPy array, so a later write to that array would reach pylcm. "
                "Return an array that owns its memory, or a read-only copy."
            )
        return leaf
    copied = np.array(leaf, copy=True)
    copied.flags.writeable = False
    return copied


@dataclass(frozen=True, slots=True, kw_only=True)
class _CanonicalArtifactEntry(_LazyEntry):
    """Private artifact state that returns a fresh detached graph on every read."""

    plan_snapshot: _CanonicalArtifactTemplate
    leaves: tuple[jax.Array, ...]

    @property
    def load_state(self) -> LoadState:
        """An owned eager entry is already loaded."""
        return LoadState.LOADED

    def _fresh[C: _ArrayCopier | None](
        self,
        *,
        template_snapshot: _CanonicalArtifactTemplate,
        array_copier: C,
    ) -> tuple[ArtifactPayload, C]:
        """Copy private buffers and reconstruct without a plugin callback."""
        if type(template_snapshot) is not _CanonicalArtifactTemplate:
            raise TypeError("Owned artifact reconstruction requires an exact snapshot.")
        if template_snapshot.leaf_paths != self.plan_snapshot.leaf_paths:
            raise TypeError("Owned artifact TreePaths differ from model authority.")
        if len(self.leaves) != len(template_snapshot.leaves):
            raise TypeError("Owned artifact leaf count differs from model authority.")
        copied: list[jax.Array] = []
        for index, (leaf, expected) in enumerate(
            zip(self.leaves, template_snapshot.leaves, strict=True)
        ):
            if not isinstance(leaf, jax.Array) or leaf.is_deleted():
                raise TypeError("Owned artifact private leaf was deleted.")
            if tuple(leaf.shape) != tuple(expected.shape) or np.dtype(
                leaf.dtype
            ) != np.dtype(expected.dtype):
                raise TypeError("Owned artifact leaf differs from model authority.")
            fresh, array_copier = _copy_artifact_array_leaf(
                leaf=leaf,
                label=f"Owned artifact leaf {index}",
                array_copier=array_copier,
            )
            copied.append(fresh)
        return (
            _reconstruct_artifact_from_template_snapshot(
                template_snapshot=template_snapshot,
                leaves=tuple(copied),
            ),
            array_copier,
        )

    def materialize(
        self, *, template: UncheckedArtifact | None = None
    ) -> ArtifactPayload:
        """Return a fresh graph; eager-entry compatibility ignores raw templates."""
        del template
        return self._fresh(template_snapshot=self.plan_snapshot, array_copier=None)[0]

    def materialize_from_template_snapshot[C: _ArrayCopier | None](
        self,
        *,
        template_snapshot: _CanonicalArtifactTemplate,
        array_copier: C,
        host_uploads: bool = False,
    ) -> tuple[ArtifactPayload, C]:
        """Return a fresh graph through the current model-authoritative plan."""
        del host_uploads  # Source leaves are already validated JAX arrays.
        if type(template_snapshot) is not _CanonicalArtifactTemplate:
            raise TypeError("Owned artifact reconstruction requires an exact snapshot.")
        return self._fresh(
            template_snapshot=template_snapshot, array_copier=array_copier
        )


def _canonical_artifact_entry_from_authority[C: _ArrayCopier | None](
    *,
    payload: UncheckedArtifact,
    authority: ArtifactAuthority,
    borrow: bool = False,
    array_copier: C,
    host_uploads: bool = False,
) -> tuple[_CanonicalArtifactEntry, C]:
    """Detach one eager artifact before any other result callback may run.

    With `borrow` set the entry keeps the validated leaves themselves rather than
    private copies: the engine uses it for buffers its own solve allocated. The
    entry comes with the owner that holds its copies.
    """
    canonical, array_copier = _canonicalize_artifact_payload_snapshot(
        payload=payload,
        authority=authority,
        borrow=borrow,
        array_copier=array_copier,
        host_uploads=host_uploads,
    )
    plan_snapshot, array_copier = _artifact_authority_template_snapshot(
        authority=authority, array_copier=array_copier
    )
    if plan_snapshot is None:
        raise TypeError("Model authority supplies no artifact reconstruction plan.")
    if borrow:
        private_leaves = canonical.leaves
    else:
        copied: list[jax.Array] = []
        for index, leaf in enumerate(canonical.leaves):
            private, array_copier = _copy_artifact_array_leaf(
                leaf=leaf,
                label=f"Owned artifact private leaf {index}",
                array_copier=array_copier,
            )
            copied.append(private)
        private_leaves = tuple(copied)
    return (
        _CanonicalArtifactEntry(plan_snapshot=plan_snapshot, leaves=private_leaves),
        array_copier,
    )


def _copy_solution_value[C: _ArrayCopier | None](
    *,
    value: UncheckedArtifact | _LazyEntry,
    label: str,
    array_copier: C,
) -> tuple[_OwnedSolutionValue, C]:
    """Copy one numerical value without changing its concrete representation.

    Only a JAX array is copied through the owner, which comes back with the copy.
    """
    if isinstance(value, jax.Array):
        return _copy_artifact_array_leaf(
            leaf=value, label=label, array_copier=array_copier
        )
    if isinstance(value, np.ndarray):
        copied = np.array(value, copy=True, order="K", subok=False)
        if not (
            np.issubdtype(copied.dtype, np.number)
            or np.issubdtype(copied.dtype, np.bool_)
        ):
            raise TypeError(f"{label} is not numerical or Boolean.")
        copied.flags.writeable = False
        return copied, array_copier
    if isinstance(value, np.generic):
        if not (
            np.issubdtype(value.dtype, np.number)
            or np.issubdtype(value.dtype, np.bool_)
        ):
            raise TypeError(f"{label} is not numerical or Boolean.")
        return np.array(value, copy=True)[()], array_copier
    if any(type(value) is allowed for allowed in (bool, int, float)):
        return cast("bool | int | float", value), array_copier
    raise TypeError(f"{label} is not a supported numerical value.")


@dataclass(frozen=True, slots=True, kw_only=True)
class _CanonicalValueEntry(_LazyEntry):
    """Private numerical state that returns a fresh value on every read."""

    value: _OwnedSolutionValue

    @property
    def load_state(self) -> LoadState:
        """An owned eager value is already loaded."""
        return LoadState.LOADED

    def materialize(
        self, *, template: UncheckedArtifact | None = None
    ) -> _OwnedSolutionValue:
        """Return an independent numerical value."""
        del template
        return self._fresh(array_copier=None)[0]

    def _fresh[C: _ArrayCopier | None](
        self, *, array_copier: C
    ) -> tuple[_OwnedSolutionValue, C]:
        """Copy with an optional call-local owner, without storing the copy."""
        return _copy_solution_value(
            value=self.value, label="Owned solution value", array_copier=array_copier
        )


def _canonical_value_entry[C: _ArrayCopier | None](
    *, value: _SolutionValue | _LazyEntry, array_copier: C
) -> tuple[_CanonicalValueEntry, C]:
    """Detach one eager value before any lazy result callback may run."""
    source: _SolutionValue | _LazyEntry
    if type(value) is _CanonicalValueEntry:
        source, array_copier = value._fresh(array_copier=array_copier)  # noqa: SLF001
    else:
        source = value
    private, array_copier = _copy_solution_value(
        value=source, label="Solution value", array_copier=array_copier
    )
    return _CanonicalValueEntry(value=private), array_copier
