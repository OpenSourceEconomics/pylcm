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

from dataclasses import fields
from fractions import Fraction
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
    DerivedValueEntry,
    HostValueEntry,
    _LazyReadMapping,
    _ViewPeriods,
    is_host_value,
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
lazy from _lcm.egm.upper_envelope.segment_envelope import OwnedEnvelope
lazy from _lcm.persistence import solution as persistence
lazy from _lcm.simulation.replay_inputs import PreparedReplayReader
lazy from _lcm.solution.feasibility import (
    BoundInputStatus,
    ContinuationReadCounts,
    QueryInputStatus,
)
lazy from _lcm.typing import ArtifactPayload, SolutionResultBoundary
lazy from lcm._solver_api.identity import ArtifactKey
lazy from lcm.solver_api import ArtifactRef
lazy from lcm.typing import RegimeName

if TYPE_CHECKING:
    from _lcm.typing import (
        PeriodToRegimeToSimulationPolicy,
        PeriodToRegimeToVArr,
        PytreeValue,
    )
    from lcm._solver_api.result import _SolutionValuesInput
    from lcm._solver_api.stores import _ArtifactEntriesInput

    # A value the budget walk reaches: a store, entry, authority, owned view or
    # prepared reader, a payload or inert metadata, or a container of those.
    type _RetainedValue = (
        ArtifactPayload
        | PytreeValue
        | _SolutionValuesInput
        | _ArtifactEntriesInput
        | PeriodToRegimeToVArr
        | PeriodToRegimeToSimulationPolicy
        | ArtifactStore
        | _LazyEntry
        | authority_module.ArtifactAuthority
        | SolutionAuthority
        | OwnedSolutionView
        | PreparedReplayReader
        | _LazyReadMapping[ArtifactRef, ArtifactPayload]
        | complex
        | str
        | bytes
        | Fraction
        | tuple[_RetainedValue, ...]
        | frozendict[int, _RetainedValue]
        | frozendict[RegimeName, _RetainedValue]
        | frozendict[tuple[int, RegimeName], _RetainedValue]
        | frozendict[tuple[str, str], _RetainedValue]
        | frozendict[ArtifactRef, _RetainedValue]
        | frozendict[ArtifactKey, _RetainedValue]
        | None
    )
else:
    # The walk refuses a result or storage outside its known inventory with the
    # budget planning error; the claw checks nothing here so that refusal stays
    # reachable for any value.
    type _RetainedValue = object  # noqa: PAN001 - runtime fallback, explained in the comment above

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


def retained_solution_buffers(
    *, solution: SolutionResultBoundary
) -> tuple[jax.Array, ...]:
    """Borrow all known arrays held by an already-resolved exact solution result."""
    if type(solution) is not SolutionResult:
        raise _unsupported(solution)
    return _collect(
        roots=(
            solution.values,
            solution.retained_continuations,
            solution.replay_artifacts,
            solution.auxiliary_artifacts,
            solution.diagnostics,
            solution._artifact_authority,  # noqa: SLF001
            solution._engine_view,  # noqa: SLF001
            solution._consumed_views.entries,  # noqa: SLF001
        )
    )


def retained_artifact_authority_buffers(
    *, authority: authority_module.ArtifactAuthority
) -> tuple[jax.Array, ...]:
    """Borrow both original identity-bound template banks without copying."""
    return _collect(roots=_authority_children(authority))


def _collect(*, roots: tuple[_RetainedValue, ...]) -> tuple[jax.Array, ...]:
    """Walk the roots depth first and return the device arrays they reach, once each.

    The walk is iterative: its stack, the arrays found and the visited owners are
    local to this call. `visited` keeps each expanded owner alive until the walk
    ends, so a temporary container's identity cannot be reused by a later one.
    """
    arrays: dict[int, jax.Array] = {}
    visited: dict[int, _RetainedValue] = {}
    stack = list(reversed(roots))
    while stack:
        value = stack.pop()
        if isinstance(value, jax.Array):
            # An array a solve stored in pinned host memory holds no device memory.
            if not is_host_value(value):
                arrays[id(value)] = value
            continue
        if type(value) in (type(None), bool, int, float, complex, str, bytes, Fraction):
            continue
        if isinstance(value, np.ndarray | np.generic):
            if value.dtype.hasobject:
                raise _unsupported(value)
            continue
        if id(value) in visited:
            continue
        visited[id(value)] = value
        stack.extend(reversed(_children(value)))
    return tuple(arrays.values())  # noqa: MOR002 - buffer roots for memory accounting


def _children(value: _RetainedValue) -> tuple[_RetainedValue, ...]:  # noqa: C901, PLR0911, PLR0912
    """Read only explicit payload owners, never an arbitrary object's fields."""
    if type(value) in (ValueStore, ArtifactStore):
        store = cast("ValueStore | ArtifactStore", value)
        return (store._entries,)  # noqa: SLF001
    if isinstance(value, _ViewPeriods):
        # A read-through view pins only the device copies it keeps; reading
        # every entry to inventory it would copy each period onto a device.
        return (value.copies.device_arrays(),)
    if isinstance(value, _LazyReadMapping):
        # Reading an entry would load it; the stored entries are what it holds.
        return tuple(value.entries.values())  # noqa: MOR002 - stored entries for buffer accounting
    if type(value) in (dict, frozendict) and isinstance(value, dict | frozendict):
        return tuple(value.values())  # noqa: MOR002 - buffer roots for memory accounting
    if type(value) in (tuple, list) and isinstance(value, tuple | list):
        return tuple(value)
    if type(value) is _CanonicalValueEntry:
        return (value.value,)
    if type(value) is _CanonicalArtifactEntry:
        return (value.leaves, _template_arrays(snapshot=value.plan_snapshot))
    if isinstance(value, _LazyEntry):
        return _lazy_children(value)
    if type(value) is authority_module.ArtifactAuthority:
        return _authority_children(value)
    if type(value) is SolutionAuthority:
        return (value.artifacts,)
    if type(value) is OwnedSolutionView:
        generation = value.generation
        roots: tuple[_RetainedValue, ...] = ()
        if generation is not None:
            if type(generation) is not CanonicalModelGeneration:
                raise _unsupported(generation)
            roots = (generation.live_roots(),)
        return (
            *roots,
            value.values,
            value.simulation_policies,
            value.replay_artifacts,
            value.authority,
        )
    if type(value) in _PAYLOAD_RECORDS:
        record = cast("_PayloadRecord", value)
        return tuple(getattr(record, descriptor.name) for descriptor in fields(record))
    return _reader_children(value)


def _lazy_children(entry: _LazyEntry) -> tuple[_RetainedValue, ...]:
    """Pin a known archive cache without calling its materialization API.

    A block-major value entry pins nothing: its retention holds host NumPy
    blocks, and nothing of the value is on a device until it is read. Nor
    does a value or policy host or disk storage kept: it is in pinned host
    memory or in an archive until it is read. A value computed when it is read
    pins what its source pins.
    """
    if type(entry) is DerivedValueEntry:
        return (entry.source,)
    if type(entry) in (_ComponentValueEntry, HostValueEntry):
        return ()
    if type(entry) in (persistence.DiskValueEntry, persistence.DiskPolicyEntry):
        return ()
    if type(entry) is not persistence._LazyHdf5Entry:  # noqa: SLF001
        raise _unsupported(entry)
    with entry._cache.lock:  # noqa: SLF001
        cached = entry._cache.value  # noqa: SLF001
    standard = entry.standard_template_snapshot
    snapshot_leaves = () if standard is None else (_template_arrays(snapshot=standard),)
    if cached is persistence._UNLOADED:  # noqa: SLF001
        return snapshot_leaves
    if type(cached) is not persistence._LoadedEntryPayload:  # noqa: SLF001
        raise _unsupported(cached)
    template = cached.template_snapshot
    return (
        *snapshot_leaves,
        cached.leaves,
        *(() if template is None else (_template_arrays(snapshot=template),)),
    )


def _authority_children(
    authority: authority_module.ArtifactAuthority,
) -> tuple[_RetainedValue, ...]:
    """Observe both identity-bound leaf banks without the copying accessor."""
    binding = authority_module._held_template_binding(authority)  # noqa: SLF001
    if binding is None or (
        authority.template is not binding.template
        or authority.payload_runtime_type is not binding.payload_runtime_type
        or authority.container_runtime_types is not binding.container_runtime_types
        or authority.leaves is not binding.leaves
    ):
        raise _unsupported(authority)
    public = tuple(
        leaf for leaf in binding.public_template_leaves if isinstance(leaf, jax.Array)
    )
    snapshot = binding.snapshot
    return (public, () if snapshot is None else _template_arrays(snapshot=snapshot))


def _template_arrays(
    *, snapshot: authority_module._CanonicalArtifactTemplate
) -> tuple[jax.Array, ...]:
    """Return the template leaves that hold a buffer; an abstract leaf holds none."""
    return tuple(leaf for leaf in snapshot.leaves if isinstance(leaf, jax.Array))


def _reader_children(value: _RetainedValue) -> tuple[_RetainedValue, ...]:
    """Read built-in future carries and prepared roots without building readers."""
    if type(value) in (
        OwnedEnvelope,
        BoundInputStatus,
        QueryInputStatus,
        ContinuationReadCounts,
    ) and isinstance(value, tuple):
        return tuple(tuple.__iter__(value))
    if type(value) is not PreparedReplayReader:
        raise _unsupported(value)
    return (
        value.snapshot.artifacts,
        value.snapshot.authorities,
        value.context.state_nodes,
        value.context.action_nodes,
    )


def _unsupported(value: object) -> ExecutionPlanningError:  # noqa: PAN001 - names the type of any value outside the known payload inventory
    """Refuse incomplete budget provenance rather than reporting fictitious zero."""
    return ExecutionPlanningError(
        "Budgeted simulation encountered unsupported retained solution storage: "
        f"{type(value).__module__}.{type(value).__qualname__}."
    )
