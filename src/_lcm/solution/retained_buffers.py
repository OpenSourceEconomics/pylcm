"""Observe known retained solution payloads without decoding or copying them.

This budget-only ownership boundary reads exact built-in stores, canonical entries,
HDF5 cache state and authority bindings. It never uses public store getters, template
snapshot accessors, plugin PyTree callbacks or lazy decoders. Unknown lazy owners and
opaque raw payload types are refused, even if they report themselves unloaded.

The returned tuple temporarily borrows existing JAX arrays. Measure it immediately,
discard it, and retain only footprint metadata while the original owners stay alive.
Call after solution validation has populated its caches and consumed views; subsequent
cache growth needs another observation. Locks protect each cache/binding observation,
not concurrent mutation of an entire SolutionResult by another consumer.

Supported payloads are numerical host leaves, plain containers, canonical entry leaf
banks and the explicitly listed built-in policy/diagnostics records. Prepared replay
readers expose their snapshot payloads, authority templates and grid context. Route
code, arbitrary callable closure captures, allocator/executable storage and other
models' global state are outside this known payload inventory. Canonical descriptive
metadata contains no payload arrays. Host NumPy storage is not JAX device storage.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import jax
import numpy as np

from _lcm.egm.carry import EGMCarry
from _lcm.egm.nested_published_policy import NestedEGMSimPolicy, OuterPolicyBank
from _lcm.egm.outer_inversion import DeclaredOuterInverse
from _lcm.egm.outer_replay_capability import OuterReplayCapability
from _lcm.egm.published_policy import EGMSimPolicy, NBEGMGridPolicy, NNBEGMSimPolicy
from _lcm.solution.artifacts import OwnedSolutionView
from _lcm.solution.block_major import _ComponentValueEntry
from _lcm.solution.generation import CanonicalModelGeneration
from _lcm.solution.host_values import (
    HostValueEntry,
    device_copies_of_view,
    is_host_value,
    lazy_entries_of_view,
)
from _lcm.solution.model_authority import SolutionAuthority
from _lcm.solution.solver_diagnostics import SolverDiagnostics
from lcm._solver_api import authority as authority_module
from lcm._solver_api.entries import (
    _CanonicalArtifactEntry,
    _CanonicalValueEntry,
    _LazyEntry,
)
from lcm._solver_api.result import SolutionResult
from lcm._solver_api.stores import ArtifactStore, ValueStore
from lcm.exceptions import ExecutionPlanningError

if TYPE_CHECKING:
    from _lcm.simulation.replay_inputs import PreparedReplayReader
    from _lcm.typing import ArtifactPayload
    from lcm._solver_api.identity import ArtifactKey
    from lcm.solver_api import ArtifactRef
    from lcm.typing import RegimeName

    type _SolutionInput = SolutionResult
    # A value the budget walk reaches: a store, entry, authority, owned view or
    # prepared reader, a payload or inert metadata, or a container of those.
    type _RetainedValue = (
        ArtifactPayload
        | ValueStore
        | ArtifactStore
        | _LazyEntry
        | authority_module.ArtifactAuthority
        | SolutionAuthority
        | OwnedSolutionView
        | PreparedReplayReader
        | complex
        | str
        | bytes
        | Fraction
        | tuple[_RetainedValue, ...]
        | list[_RetainedValue]
        | Mapping[int, _RetainedValue]
        | Mapping[RegimeName, _RetainedValue]
        | Mapping[tuple[int, RegimeName], _RetainedValue]
        | Mapping[tuple[str, str], _RetainedValue]
        | Mapping[ArtifactRef, _RetainedValue]
        | Mapping[ArtifactKey, _RetainedValue]
        | None
    )
else:
    # The walk refuses a result or storage outside its known inventory with the
    # budget planning error; the claw checks nothing here so that refusal stays
    # reachable for any value.
    type _SolutionInput = object
    type _RetainedValue = object

_PAYLOAD_RECORDS = (
    EGMCarry,
    EGMSimPolicy,
    NBEGMGridPolicy,
    NNBEGMSimPolicy,
    NestedEGMSimPolicy,
    OuterPolicyBank,
    OuterReplayCapability,
    DeclaredOuterInverse,
    SolverDiagnostics,
)

type _PayloadRecord = (
    EGMCarry
    | EGMSimPolicy
    | NBEGMGridPolicy
    | NNBEGMSimPolicy
    | NestedEGMSimPolicy
    | OuterPolicyBank
    | OuterReplayCapability
    | SolverDiagnostics
    | DeclaredOuterInverse
)


def retained_solution_buffers(*, solution: _SolutionInput) -> tuple[jax.Array, ...]:
    """Borrow all known arrays held by an already-resolved exact solution result."""
    if type(solution) is not SolutionResult:
        raise _unsupported(solution)
    collector = _RetainedBuffers()
    for store in (
        solution.values,
        solution.retained_continuations,
        solution.replay_artifacts,
        solution.auxiliary_artifacts,
        solution.diagnostics,
    ):
        collector.collect(store)
    collector.collect(solution._artifact_authority)  # noqa: SLF001
    collector.collect(solution._engine_view)  # noqa: SLF001
    collector.collect(solution._consumed_views)  # noqa: SLF001
    return tuple(collector.arrays.values())


def retained_artifact_authority_buffers(
    *, authority: authority_module.ArtifactAuthority
) -> tuple[jax.Array, ...]:
    """Borrow both original identity-bound template banks without copying."""
    collector = _RetainedBuffers()
    collector.collect_authority(authority)
    return tuple(collector.arrays.values())


def _is_registered_pytree_node(value: _RetainedValue) -> bool:
    """Whether `value` is a container JAX flattens by a registration of its type."""
    _, treedef = jax.tree.flatten(value)
    return not jax.tree_util.treedef_is_leaf(treedef)


@dataclass(kw_only=True)
class _RetainedBuffers:
    """One transient traversal; no array-bearing state escapes except its result."""

    arrays: dict[int, jax.Array] = field(default_factory=dict)
    seen: set[int] = field(default_factory=set)

    def collect(self, value: _RetainedValue) -> None:  # noqa: C901, PLR0912
        """Read only explicit payload owners, never an arbitrary object's fields."""
        if isinstance(value, jax.Array):
            # An array a solve stored in pinned host memory holds no device memory.
            if not is_host_value(value):
                self.arrays[id(value)] = value
            return
        if type(value) in (type(None), bool, int, float, complex, str, bytes, Fraction):
            return
        if isinstance(value, np.ndarray | np.generic):
            if value.dtype.hasobject:
                raise _unsupported(value)
            return
        if id(value) in self.seen:
            return
        self.seen.add(id(value))
        if type(value) in (ValueStore, ArtifactStore):
            store = cast("ValueStore | ArtifactStore", value)
            self.collect(store._entries)  # noqa: SLF001
        elif (view_copies := device_copies_of_view(view_id=id(value))) is not None:
            # A read-through view pins only the device copies it keeps; reading
            # every entry to inventory it would copy each period onto a device.
            self.collect(view_copies)
        elif (lazy_entries := lazy_entries_of_view(view_id=id(value))) is not None:
            # Reading an entry would load it; the stored entries are what it holds.
            self.collect(lazy_entries)
        elif type(value) in (dict, MappingProxyType) and isinstance(
            value, dict | MappingProxyType
        ):
            for child in value.values():
                self.collect(child)
        elif type(value) in (tuple, list) and isinstance(value, tuple | list):
            for child in value:
                self.collect(child)
        elif type(value) is _CanonicalValueEntry:
            self.collect(value.value)
        elif type(value) is _CanonicalArtifactEntry:
            self.collect(value.leaves)
            self.collect(value.plan_snapshot.leaves)
        elif isinstance(value, _LazyEntry):
            self.collect_lazy(value)
        elif type(value) is authority_module.ArtifactAuthority:
            self.collect_authority(value)
        elif type(value) is SolutionAuthority:
            self.collect(value.artifacts)
        elif type(value) is OwnedSolutionView:
            generation = value.generation
            if generation is not None:
                if type(generation) is not CanonicalModelGeneration:
                    raise _unsupported(generation)
                self.collect(generation.live_roots())
            for name in (
                "values",
                "simulation_policies",
                "replay_artifacts",
                "authority",
            ):
                self.collect(getattr(value, name))
        elif type(value) in _PAYLOAD_RECORDS:
            for descriptor in fields(cast("_PayloadRecord", value)):
                self.collect(getattr(value, descriptor.name))
        elif _is_registered_pytree_node(value):
            # A solver plugin's payload: a JAX pytree its artifact authority
            # validated, read through JAX's own registration, not its fields.
            self.collect(jax.tree.leaves(value))
        else:
            self.collect_reader(value)

    def collect_lazy(self, entry: _LazyEntry) -> None:
        """Pin a known archive cache without calling its materialization API.

        A block-major value entry pins nothing: its retention holds host NumPy
        blocks, and nothing of the value is on a device until it is read. Nor
        does a value or policy host or disk storage kept: it is in pinned host
        memory or in an archive until it is read.
        """
        if type(entry) in (_ComponentValueEntry, HostValueEntry):
            return
        # The archive imports solution ownership; resolve this type only at call time.
        from _lcm.persistence import solution as persistence  # noqa: PLC0415

        if type(entry) in (persistence.DiskValueEntry, persistence.DiskPolicyEntry):
            return
        if type(entry) is not persistence._LazyHdf5Entry:  # noqa: SLF001
            raise _unsupported(entry)
        with entry._cache.lock:  # noqa: SLF001
            cached = entry._cache.value  # noqa: SLF001
        if entry.standard_template_snapshot is not None:
            self.collect(entry.standard_template_snapshot.leaves)
        if cached is persistence._UNLOADED:  # noqa: SLF001
            return
        if type(cached) is not persistence._LoadedEntryPayload:  # noqa: SLF001
            raise _unsupported(cached)
        self.collect(cached.leaves)
        if cached.template_snapshot is not None:
            self.collect(cached.template_snapshot.leaves)

    def collect_authority(self, authority: authority_module.ArtifactAuthority) -> None:
        """Observe both identity-bound leaf banks without the copying accessor."""
        with authority_module._ARTIFACT_AUTHORITY_TEMPLATE_LOCK:  # noqa: SLF001
            binding = authority_module._ARTIFACT_AUTHORITY_TEMPLATE_BINDINGS.get(  # noqa: SLF001
                id(authority)
            )
            if binding is None or binding.authority_ref() is not authority:
                raise _unsupported(authority)
            if (
                authority.template is not binding.template
                or authority.payload_runtime_type is not binding.payload_runtime_type
                or authority.container_runtime_types
                is not binding.container_runtime_types
                or authority.leaves is not binding.leaves
            ):
                raise _unsupported(authority)
            public = binding.public_template_leaves
            snapshot = binding.snapshot
        self.collect(public)
        if snapshot is not None:
            self.collect(snapshot.leaves)

    def collect_reader(self, value: _RetainedValue) -> None:
        """Read built-in future carries and prepared roots without building readers."""
        # Model imports the ownership boundary before simulation readers are complete.
        from _lcm.egm.upper_envelope.segment_envelope import (  # noqa: PLC0415
            OwnedEnvelope,
        )
        from _lcm.simulation.replay_inputs import PreparedReplayReader  # noqa: PLC0415
        from _lcm.solution.feasibility import (  # noqa: PLC0415
            BoundInputStatus,
            ContinuationReadCounts,
            QueryInputStatus,
        )

        if type(value) in (
            OwnedEnvelope,
            BoundInputStatus,
            QueryInputStatus,
            ContinuationReadCounts,
        ):
            for child in tuple.__iter__(cast("tuple[_RetainedValue, ...]", value)):
                self.collect(child)
            return
        if type(value) is not PreparedReplayReader:
            raise _unsupported(value)
        self.collect(value.snapshot.artifacts)
        self.collect(value.snapshot.authorities)
        self.collect(value.context.state_nodes)
        self.collect(value.context.action_nodes)


def _unsupported(value: object) -> ExecutionPlanningError:  # noqa: PAN001 - names the type of any value outside the known payload inventory
    """Refuse incomplete budget provenance rather than reporting fictitious zero."""
    return ExecutionPlanningError(
        "Budgeted simulation encountered unsupported retained solution storage: "
        f"{type(value).__module__}.{type(value).__qualname__}."
    )
