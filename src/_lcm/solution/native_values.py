"""Call-local admission for built-in, independently verified archive value arrays.

Public store code receives only the structural loader protocol. This engine boundary
recognizes the exact native handle and never dispatches an arbitrary lazy decoder.
"""

from typing import cast

from _lcm.typing import ArtifactPayload
from lcm._solver_api.authority import _ArrayCopier
from lcm._solver_api.entries import _LazyEntry
from lcm.exceptions import ExecutionPlanningError
lazy from _lcm.persistence.solution import _LazyHdf5Entry


def require_native_value_entry(*, entry: _LazyEntry) -> None:
    """Reject unsupported decoders before any archive leaf is read."""
    if (
        type(entry) is not _LazyHdf5Entry
        or entry.payload_kind != "array"
        or len(entry.leaves) != 1
        or entry.standard_template_snapshot is not None
    ):
        raise ExecutionPlanningError(
            "Budgeted native materialization requires an exact built-in "
            "single-array value entry; arbitrary decoders and artifacts "
            "are not profiled."
        )


def materialize_native_value[C: _ArrayCopier](
    *, entry: _LazyEntry, array_copier: C
) -> tuple[ArtifactPayload, C]:
    """Verify/upload one cache bank, then return an admitted detached copy.

    The owner admits the verified host leaf on the first selected device and the
    detached copy in the cached array's exact layout; it comes back holding both.
    """
    require_native_value_entry(entry=entry)
    native = cast("_LazyHdf5Entry", entry)
    return native._materialize(  # noqa: SLF001 — trusted native engine boundary
        template=None,
        template_snapshot=None,
        array_copier=array_copier,
        host_uploads=True,
    )
