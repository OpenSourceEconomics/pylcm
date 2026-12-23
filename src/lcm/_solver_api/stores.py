"""Lazy, exactly-addressed value and artifact stores."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Annotated,
    cast,
)

import jax
from beartype import beartype
from beartype.vale import Is

from lcm._solver_api.authority import _ArrayCopier, _CanonicalArtifactTemplate
from lcm._solver_api.beartype_conf import SOLVER_API_CONF
from lcm._solver_api.contract import (
    ArtifactRef,
    _same_exact_artifact_contract,
)
from lcm._solver_api.entries import (
    _canonical_value_entry,
    _CanonicalValueEntry,
    _copy_solution_value,
    _LazyEntry,
    _materialize_entry,
    _SolutionValue,
    _ValueMaterializer,
)
from lcm._solver_api.identity import (
    ArtifactKey,
    ArtifactPayload,
    LoadState,
    UncheckedArtifact,
)
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import FloatND, RegimeName

# The exact address of one value-store entry.
type _ValueCoordinate = tuple[int, RegimeName]
# One value-store entry as supplied: a numerical value or a lazy handle to one.
type _ValueEntry = _SolutionValue | _LazyEntry

if TYPE_CHECKING:
    type _StoredValue = FloatND
    type ValueStoreBoundary = ValueStore
    type ArtifactStoreBoundary = ArtifactStore
    type _ValueStepBoundary = _ValueStepView
    type _ValueEntriesInput = (
        frozendict[_ValueCoordinate, _ValueEntry]
        | frozendict[int, frozendict[RegimeName, _ValueEntry]]
    )
    type _ArtifactEntriesInput = frozendict[ArtifactRef, ArtifactPayload | _LazyEntry]
else:
    # Solved models return JAX arrays. A store can also hold a NumPy value
    # until archive validation reports an unsupported dtype, such as longdouble.
    type _StoredValue = _SolutionValue
    # Beartype normally reads a sample entry to check its type. In a saved
    # solution that could load a value function from disk. Check only the
    # class of the store and of the view for each period.
    type ValueStoreBoundary = Annotated[
        object, Is[lambda value: type(value) is ValueStore]
    ]
    type ArtifactStoreBoundary = Annotated[
        object, Is[lambda value: type(value) is ArtifactStore]
    ]
    type _ValueStepBoundary = Annotated[
        object, Is[lambda value: type(value) is _ValueStepView]
    ]
    # Validate the container before sampling could inspect an untrusted key.
    type _ValueEntriesInput = object  # noqa: PAN001 - runtime fallback, explained in the comment above
    type _ArtifactEntriesInput = object  # noqa: PAN001 - runtime fallback, explained in the comment above


@beartype(conf=SOLVER_API_CONF)
def _traverse_public_mapping_items[K, V](
    *, mapping: frozendict[K, V], label: str
) -> tuple[tuple[K, V], ...]:
    """Require a frozen table and expose each raw coordinate for exact validation."""
    if type(mapping) is not frozendict:
        raise TypeError(f"{label} must be a frozendict.")
    return tuple(mapping.items())  # noqa: MOR002 - items are hashed into a store


@beartype(conf=SOLVER_API_CONF)
def _require_exact_value_step(step: int) -> int:
    if type(step) is not int:
        raise TypeError("Value steps must be exact ints.")
    if step < 0:
        raise ValueError("Value steps must be nonnegative.")
    return step


@beartype(conf=SOLVER_API_CONF)
def _require_exact_regime_name(regime: RegimeName) -> RegimeName:
    if type(regime) is not str:
        raise TypeError("Value regime names must be exact strs.")
    if not regime:
        raise ValueError("Value regime names must not be empty.")
    return regime


@beartype(conf=SOLVER_API_CONF)
def _require_exact_artifact_key(key: ArtifactKey) -> ArtifactKey:
    if type(key) is not ArtifactKey:
        raise TypeError("Artifact keys must be exact ArtifactKey objects.")
    if type(key.type_id) is not str or not key.type_id:
        raise TypeError("Artifact key type_id must be a nonempty exact str.")
    if type(key.schema_version) is not int or key.schema_version < 1:
        raise TypeError("Artifact key schema_version must be a positive exact int.")
    return key


@beartype(conf=SOLVER_API_CONF)
def _require_exact_artifact_ref(ref: ArtifactRef) -> ArtifactRef:
    if type(ref) is not ArtifactRef:
        raise TypeError("Artifact addresses must be exact ArtifactRef objects.")
    _require_exact_value_step(ref.step)
    _require_exact_regime_name(ref.regime)
    _require_exact_artifact_key(ref.key)
    return ref


@beartype(conf=SOLVER_API_CONF)
@dataclass(frozen=True, eq=False)
class _ValueStepView(Mapping[RegimeName, FloatND]):
    """Read-through view of one step in a :class:`ValueStore`."""

    store: ValueStoreBoundary
    step: int

    def __getitem__(self, regime: RegimeName) -> _StoredValue:
        return self.store._load(step=self.step, regime=regime, array_copier=None)[0]  # noqa: SLF001

    def __iter__(self) -> Iterator[RegimeName]:
        return iter(self.store._regimes_by_step[self.step])  # noqa: SLF001

    def __len__(self) -> int:
        return len(self.store._regimes_by_step[self.step])  # noqa: SLF001

    def __contains__(self, regime: object) -> bool:
        """Check one regime coordinate without materializing its value."""
        if type(regime) is not str or not regime:
            return False
        return regime in self.store._regimes_by_step[self.step]  # noqa: SLF001


@beartype(conf=SOLVER_API_CONF)
def _value_coordinate(
    *,
    step: int,
    regime: RegimeName,
    value: _ValueEntry,
) -> _ValueCoordinate:
    """Check one raw coordinate and the type of its value exactly."""
    del value
    return (
        _require_exact_value_step(step),
        _require_exact_regime_name(regime),
    )


def _owned_value_entry[C: _ArrayCopier | None](
    *, value: _ValueEntry, array_copier: C
) -> tuple[_LazyEntry, C]:
    """Own one checked value; a foreign lazy entry is kept as it is.

    The entry comes with the owner that holds its copy.
    """
    if isinstance(value, _LazyEntry) and type(value) is not _CanonicalValueEntry:
        return value, array_copier
    return _canonical_value_entry(value=value, array_copier=array_copier)


@beartype(conf=SOLVER_API_CONF)
@dataclass(frozen=True, eq=False, init=False)
class ValueStore(Mapping[int, _ValueStepView]):
    """Immutable, independently materializable value-function store.

    Eager solves and restored archives expose the same mapping interface.  The
    latter keep a lazy entry per ``(step, regime)``; inspecting coordinates or
    load state never reads a numerical payload.
    """

    _entries: frozendict[_ValueCoordinate, _LazyEntry] = field(repr=False)
    _regimes_by_step: frozendict[int, tuple[RegimeName, ...]] = field(repr=False)

    def __init__(self, _entries: _ValueEntriesInput = frozendict({})) -> None:
        # `__post_init__` replaces the supplied mapping with its canonical form.
        object.__setattr__(self, "_entries", _entries)
        self.__post_init__()

    def __post_init__(self) -> None:
        entries, regimes_by_step, _ = ValueStore._initialize(
            supplied=cast("_ValueEntriesInput", self._entries), array_copier=None
        )
        object.__setattr__(self, "_entries", entries)
        object.__setattr__(self, "_regimes_by_step", regimes_by_step)

    @staticmethod
    def _from_entries_with_copy[C: _ArrayCopier](
        *, entries: _ValueEntriesInput, array_copier: C
    ) -> tuple[ValueStoreBoundary, C]:
        """Use the public constructor's checks with a call-local owner of the copies.

        The store comes with the owner that holds the copies.
        """
        owned, regimes_by_step, array_copier = ValueStore._initialize(
            supplied=entries, array_copier=array_copier
        )
        store = object.__new__(ValueStore)
        object.__setattr__(store, "_entries", owned)
        object.__setattr__(store, "_regimes_by_step", regimes_by_step)
        return store, array_copier

    @staticmethod
    def _initialize[C: _ArrayCopier | None](
        *, supplied: _ValueEntriesInput, array_copier: C
    ) -> tuple[
        frozendict[_ValueCoordinate, _LazyEntry],
        frozendict[int, tuple[RegimeName, ...]],
        C,
    ]:
        """Return the canonical flat entries, the regimes of each step, the owner.

        Each coordinate is checked before it is rehashed into the flat store. The
        owner holds the copies of the entries.
        """
        items = _traverse_public_mapping_items(
            mapping=supplied, label="ValueStore entries"
        )
        is_flat = [type(key) is tuple for key, _ in items]
        if any(is_flat) and not all(is_flat):
            raise TypeError(
                "ValueStore entries must be keyed either by (step, regime) tuples "
                "or by steps, not by both."
            )

        entries: dict[_ValueCoordinate, _LazyEntry] = {}
        regimes_by_step: dict[int, list[RegimeName]] = {}

        def admit(
            *,
            step: int,
            regime: RegimeName,
            value: _ValueEntry,
            copier: C,
        ) -> C:
            # Writes only the two locals above; checks the coordinate for
            # uniqueness before owning the value. Returns the owner of the copy.
            coordinate = _value_coordinate(step=step, regime=regime, value=value)
            if coordinate in entries:
                raise ValueError(f"ValueStore coordinate {coordinate!r} appears twice.")
            entries[coordinate], copier = _owned_value_entry(  # noqa: IMM008 - fills the entries this call returns, from either way of keying them
                value=value, array_copier=copier
            )
            regimes_by_step.setdefault(coordinate[0], []).append(coordinate[1])
            return copier

        if all(is_flat):
            for coordinate, value in items:
                if len(coordinate) != 2:  # noqa: PLR2004
                    raise ValueError("A ValueStore coordinate must have two entries.")
                array_copier = admit(
                    step=coordinate[0],
                    regime=coordinate[1],
                    value=value,
                    copier=array_copier,
                )
        else:
            for step, regime_to_value in items:
                exact_step = _require_exact_value_step(step)
                if (
                    not isinstance(regime_to_value, frozendict)
                    or type(regime_to_value) is not frozendict
                ):
                    raise TypeError(
                        f"ValueStore step {exact_step} must map to a frozendict of "
                        "regime names to values."
                    )
                for regime, value in _traverse_public_mapping_items(
                    mapping=regime_to_value,
                    label=f"ValueStore step {exact_step} entries",
                ):
                    array_copier = admit(
                        step=exact_step,
                        regime=regime,
                        value=value,
                        copier=array_copier,
                    )
        return (
            frozendict(entries),
            frozendict(
                {step: tuple(regimes) for step, regimes in regimes_by_step.items()}
            ),
            array_copier,
        )

    def __getitem__(self, step: int) -> _ValueStepBoundary:
        step = _require_exact_value_step(step)
        if step not in self._regimes_by_step:
            raise KeyError(
                f"No values stored for step {step}; stored steps: "
                f"{tuple(sorted(self._regimes_by_step))!r}."
            )
        return _ValueStepView(store=self, step=step)

    def __iter__(self) -> Iterator[int]:
        return iter(sorted(self._regimes_by_step))

    def __len__(self) -> int:
        return len(self._regimes_by_step)

    def __contains__(self, step: object) -> bool:
        """Check one step coordinate without materializing a value."""
        if type(step) is not int or step < 0:
            return False
        return step in self._regimes_by_step

    def _load[C: _ArrayCopier | None](
        self,
        *,
        step: int,
        regime: RegimeName,
        array_copier: C,
        value_materializer: _ValueMaterializer | None = None,
    ) -> tuple[_StoredValue, C]:
        step = _require_exact_value_step(step)
        regime = _require_exact_regime_name(regime)
        try:
            entry = self._entries[(step, regime)]
        except KeyError:
            raise KeyError(
                f"No stored value for regime {regime!r} in step {step}; "
                f"stored regimes: {self._regimes_by_step.get(step, ())!r}."
            ) from None
        if array_copier is not None and isinstance(entry, _LazyEntry):
            if type(entry) is _CanonicalValueEntry:
                value, array_copier = entry._fresh(array_copier=array_copier)  # noqa: SLF001
            elif value_materializer is not None:
                value, array_copier = value_materializer(
                    entry=entry, array_copier=array_copier
                )
                if not isinstance(value, jax.Array):
                    raise TypeError(
                        "The native value materializer must return a JAX array."
                    )
                # The trusted loader already returned a guarded detached copy.
                return value, array_copier
            else:
                raise ExecutionPlanningError(
                    "Budgeted foreign value materialization requires an eager "
                    "canonical value; lazy decoder uploads are not profiled."
                )
        else:
            fresh = entry.fresh_value() if isinstance(entry, _LazyEntry) else None
            if fresh is not None:
                return fresh, array_copier
            value = _materialize_entry(entry=entry, array_copier=None)[0]
        if type(entry) is not _CanonicalValueEntry:
            value, array_copier = _copy_solution_value(
                value=value,
                label=f"Solution value at step={step}, regime={regime!r}",
                array_copier=array_copier,
            )
        return cast("_StoredValue", value), array_copier

    def _block_until_ready(self) -> None:
        """Wait for every owned eager value without handing out a copy.

        A read through the public mapping returns an independent buffer, so a
        wait routed through it would copy every value it waited on. Lazy
        entries hold no device computation to wait for and are left alone.
        """
        jax.block_until_ready(
            [
                entry.value
                for entry in self._entries.values()  # noqa: MOR002 - readiness barrier waits on every buffer
                if type(entry) is _CanonicalValueEntry
            ]
        )

    def _raw(self, *, step: int, regime: RegimeName) -> _LazyEntry:
        """Return one value's entry without materializing it."""
        step = _require_exact_value_step(step)
        regime = _require_exact_regime_name(regime)
        return self._entries[(step, regime)]

    def load_state(self, *, step: int, regime: RegimeName) -> LoadState:
        """Return one value entry's state without materializing it."""
        step = _require_exact_value_step(step)
        regime = _require_exact_regime_name(regime)
        entry = self._entries[(step, regime)]
        return entry.load_state if isinstance(entry, _LazyEntry) else LoadState.LOADED

    def materialize(self) -> frozendict[int, frozendict[RegimeName, _StoredValue]]:
        """Return an exact immutable built-in snapshot of every value entry."""
        return self._materialize_with_copy(array_copier=None)[0]

    def _materialize_with_copy[C: _ArrayCopier | None](
        self,
        *,
        array_copier: C,
        value_materializer: _ValueMaterializer | None = None,
    ) -> tuple[frozendict[int, frozendict[RegimeName, _StoredValue]], C]:
        """Materialize through a call-local owner of the copies, not retained.

        Every kind of lazy entry is first asked, once, to admit all of its
        entries together, so a set that cannot coexist is refused before any
        entry loads. The values come with the owner that holds their copies.
        """
        # Entries by step and regime; a kind is asked where its first entry is.
        lazy = tuple(
            entry
            for key in sorted(self._entries)
            for entry in (self._entries[key],)
            if isinstance(entry, _LazyEntry)
        )
        asked: frozenset[type[_LazyEntry]] = frozenset()
        for entry in lazy:
            kind = type(entry)
            if kind in asked:
                continue
            asked |= {kind}
            kind._admit_joint_materialization(  # noqa: SLF001
                entries=tuple(other for other in lazy if type(other) is kind)
            )
        # Each load returns the owner the next load copies through.
        loaded: frozendict[_ValueCoordinate, _StoredValue] = frozendict()
        for step, view in self.items():
            for regime in view:
                value, array_copier = self._load(
                    step=step,
                    regime=regime,
                    array_copier=array_copier,
                    value_materializer=value_materializer,
                )
                loaded |= {(step, regime): value}
        return (
            frozendict(
                {
                    step: frozendict({regime: loaded[step, regime] for regime in view})
                    for step, view in self.items()
                }
            ),
            array_copier,
        )


@beartype(conf=SOLVER_API_CONF)
@dataclass(frozen=True, eq=False)
class ArtifactStore(Mapping[ArtifactRef, ArtifactPayload]):
    """Immutable store of explicitly addressed solution artifacts.

    The mapping interface keeps artifacts solver-extensible. ``project`` gives engine
    consumers the nested ``step -> regime -> payload`` view for one known artifact
    key.
    """

    _entries: _ArtifactEntriesInput = field(default=frozendict({}), repr=False)

    def __post_init__(self) -> None:
        # One item traversal; each raw address is an exact ``ArtifactRef`` and unique
        # before it is inserted, so no equality alias or repeat can contract.
        entries: dict[ArtifactRef, ArtifactPayload | _LazyEntry] = {}
        for raw_ref, payload in _traverse_public_mapping_items(
            mapping=self._entries, label="ArtifactStore entries"
        ):
            ref = _require_exact_artifact_ref(raw_ref)
            if ref in entries:
                raise ValueError(f"ArtifactStore address {ref!r} appears twice.")
            entries[ref] = payload
        object.__setattr__(self, "_entries", frozendict(entries))

    def __getitem__(self, ref: ArtifactRef) -> ArtifactPayload:
        ref = _require_exact_artifact_ref(ref)
        return _materialize_entry(entry=self._entries[ref], array_copier=None)[0]

    def __iter__(self) -> Iterator[ArtifactRef]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, ref: object) -> bool:
        """Check one artifact address without materializing its payload."""
        if type(ref) is not ArtifactRef:
            return False
        try:
            ref = _require_exact_artifact_ref(ref)
        except TypeError, ValueError:
            return False
        return ref in self._entries

    def project(
        self, key: ArtifactKey
    ) -> frozendict[int, frozendict[RegimeName, ArtifactPayload]]:
        """Project one artifact schema to an immutable nested step mapping."""
        key = _require_exact_artifact_key(key)
        projected: dict[int, dict[RegimeName, ArtifactPayload]] = {}
        for ref in self._entries:
            _require_exact_artifact_ref(ref)
            if _same_exact_artifact_contract(actual=ref.key, expected=key):
                projected.setdefault(ref.step, {})[ref.regime] = self[ref]
        return frozendict(
            {
                step: frozendict(regime_to_payload)
                for step, regime_to_payload in sorted(projected.items())
            }
        )

    def _raw(self, ref: ArtifactRef) -> UncheckedArtifact | _LazyEntry:
        """Return one eager payload or lazy handle without materializing it."""
        ref = _require_exact_artifact_ref(ref)
        return self._entries[ref]

    def load_state(self, ref: ArtifactRef) -> LoadState:
        """Return one artifact entry's state without materializing it."""
        ref = _require_exact_artifact_ref(ref)
        entry = self._entries[ref]
        return entry.load_state if isinstance(entry, _LazyEntry) else LoadState.LOADED

    def materialize(
        self, *, ref: ArtifactRef, template: UncheckedArtifact | None = None
    ) -> ArtifactPayload:
        """Load one entry and optionally rebuild its declared PyTree shape."""
        ref = _require_exact_artifact_ref(ref)
        return _materialize_entry(
            entry=self._entries[ref], template=template, array_copier=None
        )[0]

    def _materialize_from_template_snapshot[C: _ArrayCopier | None](
        self,
        *,
        ref: ArtifactRef,
        template_snapshot: _CanonicalArtifactTemplate | None,
        array_copier: C,
        host_uploads: bool = False,
    ) -> tuple[ArtifactPayload, C]:
        """Load one entry through an engine-owned cached PyTree declaration.

        The payload comes with the owner that holds its leaves.
        """
        ref = _require_exact_artifact_ref(ref)
        return _materialize_entry(
            entry=self._entries[ref],
            template_snapshot=template_snapshot,
            array_copier=array_copier,
            host_uploads=host_uploads,
        )
