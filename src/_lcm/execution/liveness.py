"""Conservative remaining-consumer accounting for planned solve inputs.

The execution planner declares each dispatch's logical artifact accesses before a
solve starts.  The runtime commits those accesses only after the corresponding core
returns successfully.  Reaching zero on every key of a buffer's alias group makes an
unpinned, unretained buffer *eligible* for a later release decision; this module
never releases, donates, or offloads an array.
"""

import dataclasses
from collections.abc import Hashable, Mapping
from typing import Self

from _lcm.utils.containers import in_message_order
from lcm.exceptions import ExecutionPlanningError


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True, eq=False)
class PlannedInputLiveness[DispatchKey: Hashable, ArtifactKey: Hashable]:
    """The planned consumers, retention and aliases of solve-time artifacts.

    An immutable value: a commit returns a new ledger and leaves the one it was
    made from as it was, so the owner of a solve threads the ledger and rebinds
    it to what each commit returns. Build one with `declared`.

    ``dispatch_accesses`` maps each immutable dispatch ID to its logical artifact
    accesses. An ID names one unit of work the runtime commits as a whole:

    - a ``(period, regime)`` core dispatch — one regime's compiled cores at one
      period;
    - a ``(period, source, target)`` gated-edge fold — the engine's own fold of one
      declared edge onto the target's grid at the period it folds.

    Three further facts qualify a count of zero:

    - ``pinned_artifacts`` have consumers no declaration names, so zero is not
      permission to release them;
    - ``retained_artifacts`` are kept on device by the solve result, so they are
      never released however their counts move;
    - ``aliases`` map an artifact key to the key of the same buffer one period
      later — a rolled entry whose producer does not run at its own period. The
      keys of one buffer form an alias group, and the group is release eligible
      only when every key in it has a count of zero, none is pinned and none is
      retained.

    An artifact is counted once per dispatch; duplicate declarations inside one
    dispatch are errors. A dispatch stays pending until that exact ID commits, so
    repeating a peer with the same access set cannot mask a skipped node.

    The ledger is separate from physical memory management. Call
    :meth:`with_committed` only after a core has returned successfully; a failed
    dispatch therefore has no liveness side effect. The scheduler that deletes
    buffers reads :meth:`is_release_eligible` and
    :meth:`has_sole_remaining_consumer`; this module never releases, donates or
    offloads an array.
    """

    dispatch_accesses: frozendict[DispatchKey, tuple[ArtifactKey, ...]]
    """Each planned dispatch's accesses, in declaration order."""

    pinned_artifacts: frozenset[ArtifactKey]
    """Artifacts consumers no declaration names keep."""

    retained_artifacts: frozenset[ArtifactKey]
    """The artifacts the solve result keeps on device."""

    aliases: frozendict[ArtifactKey, ArtifactKey]
    """The declared alias map, artifact to the key one period later."""

    alias_groups: frozendict[ArtifactKey, frozenset[ArtifactKey]]
    """Every aliased key's alias group, itself included."""

    remaining_counts: frozendict[ArtifactKey, int]
    """The planned consumers each known artifact has left."""

    pending_dispatches: frozenset[DispatchKey]
    """The exact dispatch IDs not yet committed."""

    @classmethod
    def declared(
        cls,
        *,
        dispatch_accesses: frozendict[DispatchKey, tuple[ArtifactKey, ...]],
        pinned_artifacts: tuple[ArtifactKey, ...] = (),
        retained_artifacts: tuple[ArtifactKey, ...] = (),
        aliases: frozendict[ArtifactKey, ArtifactKey] = frozendict({}),
    ) -> Self:
        """Build remaining-consumer counts from the declared dispatch accesses."""
        if not isinstance(dispatch_accesses, Mapping):
            msg = "dispatch_accesses must map immutable dispatch IDs to accesses."
            raise TypeError(msg)
        if not isinstance(aliases, Mapping):
            msg = "aliases must map an artifact key to the key it aliases."
            raise TypeError(msg)

        planned_dispatches: dict[DispatchKey, tuple[ArtifactKey, ...]] = {}

        remaining_by_artifact: dict[ArtifactKey, int] = {}
        for dispatch, accesses in dispatch_accesses.items():
            _require_hashable(value=dispatch, label="planned dispatch ID")
            snapshot = _snapshot_unique_hashable(
                values=accesses,
                label=f"planned dispatch {dispatch!r} accesses",
            )
            for artifact in snapshot:
                remaining_by_artifact[artifact] = (
                    remaining_by_artifact.get(artifact, 0) + 1
                )
            planned_dispatches[dispatch] = snapshot

        pinned = frozenset(
            _snapshot_unique_hashable(
                values=pinned_artifacts,
                label="pinned artifacts",
            )
        )
        retained = frozenset(
            _snapshot_unique_hashable(
                values=retained_artifacts,
                label="retained artifacts",
            )
        )
        for artifact in pinned | retained:
            remaining_by_artifact.setdefault(artifact, 0)

        alias_of: dict[ArtifactKey, ArtifactKey] = {}
        for artifact, target in aliases.items():
            _require_hashable(value=artifact, label="alias artifact")
            _require_hashable(value=target, label="alias target")
            if artifact == target:
                msg = f"An artifact cannot alias itself: {artifact!r}."
                raise ValueError(msg)
            remaining_by_artifact.setdefault(artifact, 0)
            remaining_by_artifact.setdefault(target, 0)
            alias_of[artifact] = target

        return cls(
            dispatch_accesses=frozendict(planned_dispatches),
            pinned_artifacts=pinned,
            retained_artifacts=retained,
            aliases=frozendict(alias_of),
            alias_groups=_alias_groups(alias_of=frozendict(alias_of)),
            remaining_counts=frozendict(remaining_by_artifact),
            pending_dispatches=frozenset(planned_dispatches),
        )

    def accesses_of(self, *, dispatch: DispatchKey) -> tuple[ArtifactKey, ...]:
        """Return one dispatch's planned accesses, in declaration order.

        A pure read of the immutable plan: it neither moves a count nor commits
        the dispatch, so a planner may walk the whole schedule ahead of the run
        and a committed dispatch still reports what it declared.
        """
        _require_hashable(value=dispatch, label="planned dispatch ID")
        if dispatch not in self.dispatch_accesses:
            msg = f"Unknown planned dispatch ID: {dispatch!r}."
            raise ExecutionPlanningError(msg)
        return self.dispatch_accesses[dispatch]

    def is_known(self, *, artifact: ArtifactKey) -> bool:
        """Report whether the artifact is part of the immutable logical plan."""
        _require_hashable(value=artifact, label="artifact")
        return artifact in self.remaining_counts

    def is_retained(self, *, artifact: ArtifactKey) -> bool:
        """Report whether the solve result keeps the artifact on device."""
        self._require_known(artifact=artifact)
        return artifact in self.retained_artifacts

    def is_pinned(self, *, artifact: ArtifactKey) -> bool:
        """Report whether consumers no declaration names keep the artifact."""
        self._require_known(artifact=artifact)
        return artifact in self.pinned_artifacts

    def alias_group(self, *, artifact: ArtifactKey) -> frozenset[ArtifactKey]:
        """Return every key that shares the artifact's buffer, itself included."""
        self._require_known(artifact=artifact)
        return self.alias_groups.get(artifact, frozenset({artifact}))

    def is_release_eligible(self, *, artifact: ArtifactKey) -> bool:
        """Report whether the artifact's whole alias group may be released.

        ``True`` is permission for a separate scheduler to consider releasing the
        buffer: every key on it has zero planned consumers, none is pinned and
        none is retained. It is not a release operation.
        """
        return all(
            self.remaining_counts[member] == 0
            and member not in self.pinned_artifacts
            and member not in self.retained_artifacts
            for member in self.alias_group(artifact=artifact)
        )

    def has_sole_remaining_consumer(
        self, *, artifact: ArtifactKey, dispatch: DispatchKey
    ) -> bool:
        """Report whether ``dispatch`` is the one planned consumer still pending.

        An artifact outside the immutable logical plan trivially has no planned
        consumer, so this answers ``False`` for it rather than raising — unlike
        the other per-artifact queries, which reject an unknown key.
        """
        _require_hashable(value=artifact, label="artifact")
        _require_hashable(value=dispatch, label="dispatch ID")
        if dispatch not in self.pending_dispatches:
            return False
        if artifact not in self.remaining_counts:
            return False
        return (
            self.remaining_counts[artifact] == 1
            and artifact in self.dispatch_accesses[dispatch]
        )

    def with_committed(
        self, *, dispatch: DispatchKey
    ) -> tuple[Self, tuple[ArtifactKey, ...]]:
        """Consume the exact identified dispatch's planned accesses.

        Returns the ledger with the dispatch committed — `self` is unchanged — and
        every key of every alias group that became release eligible at this
        commit; no physical release occurs here. The keys follow the dispatch's
        declared accesses: each access that closed, then the rest of its alias
        group ordered by `repr`, each key once. Unknown and already-committed
        IDs are rejected. The caller commits only after the named core dispatch
        returned successfully.
        """
        _require_hashable(value=dispatch, label="successful dispatch ID")
        if dispatch not in self.dispatch_accesses:
            msg = f"Successful dispatch named unknown planned ID: {dispatch!r}."
            raise KeyError(msg)
        if dispatch not in self.pending_dispatches:
            msg = f"Planned dispatch was already committed: {dispatch!r}."
            raise RuntimeError(msg)

        snapshot = self.dispatch_accesses[dispatch]
        exhausted = [
            artifact for artifact in snapshot if self.remaining_counts[artifact] == 0
        ]
        if exhausted:
            msg = (
                "Successful dispatch would underflow remaining-consumer counts for "
                f"artifacts: {exhausted!r}."
            )
            raise RuntimeError(msg)

        ledger = dataclasses.replace(
            self,
            remaining_counts=self.remaining_counts
            | {artifact: self.remaining_counts[artifact] - 1 for artifact in snapshot},
            pending_dispatches=self.pending_dispatches - {dispatch},
        )
        closed: list[ArtifactKey] = []
        for artifact in snapshot:
            if ledger.remaining_counts[artifact] == 0 and ledger.is_release_eligible(
                artifact=artifact
            ):
                group = ledger.alias_group(artifact=artifact)
                closed.append(artifact)
                closed.extend(sorted(group - {artifact}, key=repr))  # noqa: MOR006 - the fixed rule for the keys of one alias group: repr order
        return ledger, tuple(dict.fromkeys(closed))

    def assert_solve_complete(self) -> None:
        """Reject a successful solve that skipped any exact planned dispatch."""
        if self.pending_dispatches:
            pending = tuple(sorted(self.pending_dispatches, key=repr))  # noqa: MOR006 - message; repr order
            msg = f"Successful solve left planned dispatches uncommitted: {pending!r}."
            raise RuntimeError(msg)

        unfinished = {
            artifact: remaining
            for artifact, remaining in self.remaining_counts.items()
            if remaining != 0
        }
        if unfinished:
            msg = (
                "Every planned dispatch committed, but input counts remain: "
                f"{unfinished!r}."
            )
            raise RuntimeError(msg)

    def _require_known(self, *, artifact: ArtifactKey) -> None:
        """Reject queries for artifacts outside the immutable logical plan."""
        _require_hashable(value=artifact, label="artifact")
        if artifact not in self.remaining_counts:
            msg = f"Unknown planned input artifact: {artifact!r}."
            raise KeyError(msg)


def _alias_groups[ArtifactKey: Hashable](
    *, alias_of: frozendict[ArtifactKey, ArtifactKey]
) -> frozendict[ArtifactKey, frozenset[ArtifactKey]]:
    """Return every aliased key's group: the keys whose chains share its root.

    A cycle would leave a chain without a root; it is rejected here, once, at
    declaration.
    """
    root_of: dict[ArtifactKey, ArtifactKey] = {}
    for artifact in in_message_order(frozenset((*alias_of, *alias_of.values()))):
        root = artifact
        seen: list[ArtifactKey] = [root]
        while root in alias_of:
            root = alias_of[root]
            if root in seen:
                msg = f"Alias declarations form a cycle through {root!r}."
                raise ValueError(msg)
            seen.append(root)
        root_of[artifact] = root
    members: dict[ArtifactKey, set[ArtifactKey]] = {}
    for artifact, root in root_of.items():
        members.setdefault(root, set()).add(artifact)
    return frozendict(
        {artifact: frozenset(members[root]) for artifact, root in root_of.items()}
    )


def _snapshot_unique_hashable[Value: Hashable](
    *,
    values: tuple[Value, ...],
    label: str,
) -> tuple[Value, ...]:
    """Snapshot one declaration while rejecting unhashable or duplicate keys."""
    snapshot: list[Value] = []
    seen: set[Value] = set()
    for value in values:
        _require_hashable(value=value, label=label)
        if value in seen:
            msg = f"{label.capitalize()} contain duplicate artifact {value!r}."
            raise ValueError(msg)
        seen.add(value)
        snapshot.append(value)
    return tuple(snapshot)


def _require_hashable(*, value: Hashable, label: str) -> None:
    """Give invalid logical artifact keys a local, actionable error."""
    try:
        hash(value)
    except TypeError as error:
        msg = f"{label.capitalize()} must use hashable logical artifact keys."
        raise TypeError(msg) from error
