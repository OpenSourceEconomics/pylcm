"""Native value archives retain lazy ownership under an explicit device budget."""

import gc
import hashlib
import threading
import weakref
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partialmethod
from pathlib import Path
from typing import Concatenate, Never, NotRequired, Self, TypedDict, Unpack, cast

import h5py
import jax
import jax.stages
import numpy as np
import pytest
from pandas.testing import assert_frame_equal

import lcm.model as model_module
from _lcm.persistence import solution as archive
from _lcm.simulation.entry_allocations import SimulationEntryAllocations
from _lcm.simulation.entry_inputs import SimulationEntryInputs
from _lcm.simulation.host_operations import ProfiledSimulationOperations
from _lcm.simulation.residency import (
    measure_buffer_footprint,
    resident_bytes_by_device,
    union_buffer_footprints,
)
from _lcm.solution import native_values as native_module
from _lcm.solution.native_values import materialize_native_value
from _lcm.solution.result_snapshot import snapshot_artifact_template_declaration
from _lcm.solution.retained_buffers import retained_artifact_authority_buffers
from _lcm.typing import ArtifactPayload, PytreeValue, SolutionResultBoundary
from lcm import ExecutionConfig
from lcm._solver_api.entries import _LazyEntry
from lcm.exceptions import (
    ExecutionPlanningError,
    IncompatibleSolutionError,
    InvalidSimulationInputError,
    SolutionIntegrityError,
)
from lcm.persistence import load_solution
from lcm.solver_api import ArtifactStore, LoadState, SolutionResult, ValueStore
from tests.solution.test_solution_persistence import (
    _make_stateful_pytree_solution,
    _make_values_only_solution,
    _StatefulPersistenceTree,
)
from tests.solution.test_solution_result import _small_grid_search_inputs


@dataclass(frozen=True, kw_only=True)
class _WriteObservingOwner:
    """An entry owner that calls `before_write` ahead of each of its uploads."""

    owner: SimulationEntryAllocations
    before_write: Callable[..., None]

    def with_written(
        self, *, value: np.ndarray | jax.Array, dtype: np.dtype, name: str
    ) -> tuple[jax.Array, Self]:
        self.before_write(owner=self.owner, name=name)
        result, owner = self.owner.with_written(value=value, dtype=dtype, name=name)
        return result, replace(self, owner=owner)

    def with_copied_leaf(
        self, *, leaf: jax.Array, label: str
    ) -> tuple[jax.Array, Self]:
        result, owner = self.owner.with_copied_leaf(leaf=leaf, label=label)
        return result, replace(self, owner=owner)


class _NativeReadInputs(TypedDict):
    path: archive.Path
    label: str
    address: str
    identity: frozendict[str, archive.FrozenJSONValue]
    leaves: tuple[archive._LeafRecord, ...]


@pytest.mark.parametrize("preloaded", [False, True])
def test_budgeted_native_value_archive_replays_and_reuses_its_resolution(
    *, tmp_path: Path, preloaded: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The archive and the original owned result replay the same small model."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(device_memory_bytes=2**28)
    )
    original = model.solve(params=params, log_level="off")
    expected = model.simulate(
        params=params,
        initial_conditions=initial,
        solution=original,
        log_level="off",
        seed=17,
    ).to_dataframe()
    path = original.save(path=tmp_path / "values.h5")
    digest = hashlib.sha256(path.read_bytes()).digest()
    loaded = load_solution(path=path, verify_checksums=True)
    assert isinstance(loaded.values, ValueStore)
    coordinates = [
        (period, regime) for period in loaded.values for regime in loaded.values[period]
    ]
    assert coordinates
    assert all(
        loaded.values.load_state(step=period, regime=regime) is LoadState.UNLOADED
        for period, regime in coordinates
    )
    if preloaded:
        loaded.values.materialize()
    pairs: list[tuple[jax.Array, jax.Array]] = []
    original_copy = SimulationEntryAllocations.with_copied_leaf

    # keyword-only-exempt: library-callback=pytest.MonkeyPatch.setattr
    def observe_copy(
        self: SimulationEntryAllocations, *, leaf: jax.Array, label: str
    ) -> tuple[jax.Array, SimulationEntryAllocations]:
        detached, owner = original_copy(self, leaf=leaf, label=label)
        pairs.append((leaf, detached))
        return detached, owner

    monkeypatch.setattr(SimulationEntryAllocations, "with_copied_leaf", observe_copy)
    actual = model.simulate(
        params=params,
        initial_conditions=initial,
        solution=loaded,
        log_level="off",
        seed=17,
    ).to_dataframe()
    assert_frame_equal(actual, expected, check_exact=True)
    assert len(pairs) == len(coordinates)
    cached = [
        _native_cache(entry).leaves[0] for entry in _native_entries(loaded).values()
    ]
    assert {id(leaf) for leaf, _ in pairs} == {id(leaf) for leaf in cached}
    for leaf, detached in pairs:
        assert leaf.unsafe_buffer_pointer() != detached.unsafe_buffer_pointer()
        np.testing.assert_array_equal(np.asarray(leaf), np.asarray(detached))
    assert all(
        loaded.values.load_state(step=period, regime=regime) is LoadState.LOADED
        for period, regime in coordinates
    )
    # The accepted consumed view must survive independent deletion of a fresh
    # public read: neither its archive cache nor the replay owns that wrapper.
    period, regime = coordinates[0]
    public_read = loaded.values[period][regime]
    public_read.delete()
    repeated = model.simulate(
        params=params,
        initial_conditions=initial,
        solution=loaded,
        log_level="off",
        seed=17,
    ).to_dataframe()
    assert_frame_equal(repeated, expected, check_exact=True)
    for leaf, detached in pairs:
        before = np.asarray(leaf).copy()
        detached.delete()
        np.testing.assert_array_equal(np.asarray(leaf), before)
    assert hashlib.sha256(path.read_bytes()).digest() == digest


class _EntryOwnerInputs(TypedDict):
    original_inputs: SimulationEntryInputs
    solution: SolutionResultBoundary | None
    model_roots: tuple[PytreeValue, ...]
    devices: tuple[jax.Device, ...]
    budget_bytes: int
    operations: NotRequired[ProfiledSimulationOperations]


class _UnadmittedAllocationError(AssertionError):
    """A real allocation reached the sentinel after headroom was exhausted."""


# keyword-only-exempt: library-callback=functools.partialmethod
def _fill_budget_before_verified_upload(
    self: SimulationEntryAllocations,
    *,
    original: Callable[..., tuple[jax.Array, SimulationEntryAllocations]],
    verified: list[np.ndarray],
    value: np.ndarray | jax.Array,
    dtype: np.dtype,
    name: str,
) -> tuple[jax.Array, SimulationEntryAllocations]:
    owner = self
    if any(value is array for array in verified):
        live = self.snapshot()
        owner = replace(
            self,
            budget_bytes=max(
                sum(stop - start for start, stop in spans)
                for spans in live.spans.values()
            ),
        )
        assert owner.budget_bytes > 1
    return original(owner, value=value, dtype=dtype, name=name)


@pytest.mark.parametrize("failed_upload", [False, True])
def test_native_upload_is_admitted_after_verification_before_device_put(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_upload: bool
) -> None:
    """A valid host read cannot upload when existing live payload fills the budget."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(device_memory_bytes=2**28)
    )
    original = model.solve(params=params, log_level="off")
    loaded = load_solution(path=original.save(path=tmp_path / "values.h5"))
    verified: list[np.ndarray] = []
    detections: list[bool] = []
    original_read = archive._read_and_verify_leaves
    original_put = jax.device_put

    def wrap_put[Value, **P, Result](
        original: Callable[Concatenate[Value, P], Result],
    ) -> Callable[Concatenate[Value, P], Result]:
        def guard(value: Value, /, *args: P.args, **kwargs: P.kwargs) -> Result:
            if any(value is array for array in verified):
                detections.append(True)
                raise _UnadmittedAllocationError(
                    "Verified archive leaf uploaded without headroom"
                )
            return original(value, *args, **kwargs)

        return guard

    def read(**kwargs: Unpack[_NativeReadInputs]) -> tuple[np.ndarray, ...]:
        arrays = original_read(**kwargs)
        verified.extend(arrays)
        with pytest.raises(_UnadmittedAllocationError):
            jax.device_put(arrays[0])
        return arrays

    monkeypatch.setattr(archive, "_read_and_verify_leaves", read)
    monkeypatch.setattr(jax, "device_put", wrap_put(original_put))
    if not failed_upload:
        monkeypatch.setattr(
            SimulationEntryAllocations,
            "with_written",
            partialmethod(
                _fill_budget_before_verified_upload,
                original=SimulationEntryAllocations.with_written,
                verified=verified,
            ),
        )
    with pytest.raises(
        _UnadmittedAllocationError if failed_upload else ExecutionPlanningError
    ):
        model.simulate(
            params=params,
            initial_conditions=initial,
            solution=loaded,
            seed=17,
            log_level="off",
        )
    assert len(verified) == 1, "The native guard must not replace upload admission"
    assert detections == ([True, True] if failed_upload else [True])
    assert all(
        entry.load_state is LoadState.UNLOADED
        for entry in _native_entries(loaded).values()
    )


# keyword-only-exempt: library-callback=functools.partialmethod
def _limit_after_first_copy(
    self: SimulationEntryAllocations,
    *,
    leaf: jax.Array,
    label: str,
    original: Callable[..., tuple[jax.Array, SimulationEntryAllocations]],
    completed: list[weakref.ReferenceType[jax.Array]],
    requested: list[bool],
    snapshots: list[bool],
    owners: list[weakref.ReferenceType[SimulationEntryAllocations]],
) -> tuple[jax.Array, SimulationEntryAllocations]:
    requested.append(True)
    result, owner = original(self, leaf=leaf, label=label)
    owners.append(weakref.ref(owner))
    completed.append(weakref.ref(result))
    live = owner.snapshot()
    expected = measure_buffer_footprint(tree=(leaf, result))
    missing = resident_bytes_by_device(
        live=expected,
        arguments=live,
        devices=tuple(expected.spans),
    )
    assert not any(missing.values()), (
        "Cache upload and detached copy must remain charged"
    )
    snapshots.append(True)
    limited = replace(
        owner,
        budget_bytes=max(
            sum(stop - start for start, stop in spans) for spans in live.spans.values()
        ),
    )
    owners.append(weakref.ref(limited))
    return result, limited


def test_native_detached_copy_bank_is_charged_before_the_next_dispatch(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After one copy fills the budget, the next copy must refuse before execution."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(device_memory_bytes=2**28)
    )
    original = model.solve(params=params, log_level="off")
    loaded = load_solution(path=original.save(path=tmp_path / "values.h5"))
    entries = _native_entries(loaded)
    assert len(entries) >= 2
    # Preload the bank so the next admission is a copy of another entry.
    assert isinstance(loaded.values, ValueStore)
    loaded.values.materialize()
    owners: list[weakref.ReferenceType[SimulationEntryAllocations]] = []
    completed: list[weakref.ReferenceType[jax.Array]] = []
    requested: list[bool] = []
    snapshots: list[bool] = []
    original_dispatch = jax.stages.Compiled.__call__

    def dispatch(
        self: jax.stages.Compiled, *args: PytreeValue, **kwargs: PytreeValue
    ) -> PytreeValue:
        if completed:
            raise _UnadmittedAllocationError(
                "Second detached copy dispatched without headroom"
            )
        return original_dispatch(self, *args, **kwargs)

    monkeypatch.setattr(
        SimulationEntryAllocations,
        "with_copied_leaf",
        partialmethod(
            _limit_after_first_copy,
            original=SimulationEntryAllocations.with_copied_leaf,
            completed=completed,
            requested=requested,
            snapshots=snapshots,
            owners=owners,
        ),
    )
    monkeypatch.setattr(jax.stages.Compiled, "__call__", dispatch)
    with pytest.raises(ExecutionPlanningError):
        model.simulate(
            params=params,
            initial_conditions=initial,
            solution=loaded,
            seed=17,
            log_level="off",
        )
    assert requested == [True, True], "Refusal must follow a successful first copy"
    assert snapshots == [True]
    assert len(completed) == 1
    assert owners
    assert all(owner() is None for owner in owners)
    cached = [
        entry
        for entry in _native_entries(loaded).values()
        if entry.load_state is LoadState.LOADED
    ]
    assert len(cached) == len(entries)
    assert np.asarray(_native_cache(cached[0]).leaves[0]).size > 0


@pytest.mark.parametrize("malformed", ["model", "coverage", "schema"])
def test_invalid_native_envelope_is_rejected_before_archive_read(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, malformed: str
) -> None:
    """Whole-result metadata and coordinate checks precede the trusted loader."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(device_memory_bytes=2**28)
    )
    original = model.solve(params=params, log_level="off")
    loaded = load_solution(path=original.save(path=tmp_path / "values.h5"))
    if malformed == "model":
        loaded = replace(
            loaded, metadata=replace(loaded.metadata, model_fingerprint="0" * 64)
        )
    elif malformed == "coverage":
        coordinates = dict(_native_entries(loaded))
        coordinates.pop(next(reversed(coordinates)))
        loaded = replace(loaded, values=ValueStore(frozendict(coordinates)))
    else:
        schemas = dict(loaded.metadata.value_schemas)
        schemas.pop(next(reversed(schemas)))
        loaded = replace(
            loaded, metadata=replace(loaded.metadata, value_schemas=frozendict(schemas))
        )

    def forbidden[Ignored](**kwargs: Ignored) -> Never:
        del kwargs
        raise AssertionError("Invalid envelope reached a native payload read")

    monkeypatch.setattr(archive, "_read_and_verify_leaves", forbidden)
    with pytest.raises(InvalidSimulationInputError):
        model.simulate(
            params=params, initial_conditions=initial, solution=loaded, log_level="off"
        )
    assert all(
        entry.load_state is LoadState.UNLOADED
        for entry in _native_entries(loaded).values()
    )


def test_native_checksum_failure_leaves_no_uploaded_cache(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real HDF5 payload corruption must fail before the writer is invoked."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(device_memory_bytes=2**28)
    )
    original = model.solve(params=params, log_level="off")
    path = original.save(path=tmp_path / "values.h5")
    loaded = load_solution(path=path)
    first = next(iter(_native_entries(loaded).values()))
    with h5py.File(path, "r+") as handle:
        dataset = handle[first.leaves[0].dataset]
        dataset[...] = np.asarray(dataset[()]) + 1
    original_write = SimulationEntryAllocations.with_written

    # keyword-only-exempt: library-callback=SimulationEntryAllocations.with_written
    def guard(
        self: SimulationEntryAllocations,
        *,
        name: str,
        value: np.ndarray | jax.Array,
        dtype: np.dtype,
    ) -> tuple[jax.Array, SimulationEntryAllocations]:
        assert not name.startswith("native_value:"), (
            "Corrupt native value reached upload"
        )
        return original_write(self, name=name, value=value, dtype=dtype)

    monkeypatch.setattr(SimulationEntryAllocations, "with_written", guard)
    with pytest.raises(SolutionIntegrityError, match="checksum"):
        model.simulate(
            params=params, initial_conditions=initial, solution=loaded, log_level="off"
        )
    assert all(
        entry.load_state is LoadState.UNLOADED
        for entry in _native_entries(loaded).values()
    )


@pytest.mark.parametrize("same_entry", [False, True])
def test_concurrent_native_materialization_observes_unlocked_cache_bank(
    *, tmp_path: Path, same_entry: bool
) -> None:
    """Two concurrent loaders can snapshot the bank and publish each entry only once."""
    model, params, _initial = _small_grid_search_inputs()
    original = model.solve(params=params, log_level="off")
    loaded = load_solution(path=original.save(path=tmp_path / "values.h5"))
    entries = tuple(_native_entries(loaded).values())
    assert len(entries) >= 2
    selected = (entries[0], entries[0] if same_entry else entries[1])
    starts = threading.Barrier(2)
    uploads = threading.Barrier(2) if not same_entry else None
    counts: list[str] = []
    owners = tuple(
        SimulationEntryAllocations(
            original_inputs=SimulationEntryInputs(arrays=()),
            solution=loaded,
            model_roots=(),
            devices=(jax.devices()[0],),
            budget_bytes=2**20,
        )
        for _ in selected
    )

    def run(index: int) -> ArtifactPayload:
        def before_write(*, owner: SimulationEntryAllocations, name: str) -> None:
            counts.append(name)
            if uploads is not None:
                uploads.wait(timeout=10)
            # This detects unsafe held locks before a real snapshot could deadlock.
            # Both entries have reached their writer when checking the two-entry case.
            cache = selected[index]._cache
            acquired = cache.lock.acquire(blocking=False)
            assert acquired, "Materializer holds a cache lock across admission"
            cache.lock.release()
            if uploads is not None:
                uploads.wait(timeout=10)
            owner.snapshot()

        starts.wait(timeout=10)
        return materialize_native_value(
            entry=selected[index],
            array_copier=_WriteObservingOwner(
                owner=owners[index], before_write=before_write
            ),
        )[0]

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = tuple(executor.submit(run, index) for index in range(2))
        results = tuple(future.result(timeout=20) for future in futures)
    assert len(counts) == (1 if same_entry else 2)
    for result, entry in zip(results, selected, strict=True):
        assert isinstance(result, jax.Array)
        assert result is not _native_cache(entry).leaves[0]
        np.testing.assert_array_equal(result, _native_cache(entry).leaves[0])


@pytest.mark.parametrize("fail_copy", [False, True])
def test_native_dependencies_and_temporary_copies_do_not_escape_the_call(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_copy: bool
) -> None:
    """Published banks survive while transient dependencies leave no memo roots."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(device_memory_bytes=2**28)
    )
    original = model.solve(params=params, log_level="off")
    loaded = load_solution(path=original.save(path=tmp_path / "values.h5"))
    owners: list[weakref.ReferenceType[SimulationEntryAllocations]] = []
    temporaries: list[weakref.ReferenceType[jax.Array]] = []

    def create_owner(**kwargs: Unpack[_EntryOwnerInputs]) -> SimulationEntryAllocations:
        owner = SimulationEntryAllocations(**kwargs)
        owners.append(weakref.ref(owner))
        return owner

    original_copy = SimulationEntryAllocations.with_copied_leaf

    # keyword-only-exempt: library-callback=with_copied_leaf
    def copy(
        self: SimulationEntryAllocations, *, leaf: jax.Array, label: str
    ) -> tuple[jax.Array, SimulationEntryAllocations]:
        result, owner = original_copy(self, leaf=leaf, label=label)
        temporaries.append(weakref.ref(result))
        owners.append(weakref.ref(owner))
        if fail_copy:
            raise RuntimeError("injected later-copy failure")
        return result, owner

    monkeypatch.setattr(model_module, "SimulationEntryAllocations", create_owner)
    monkeypatch.setattr(SimulationEntryAllocations, "with_copied_leaf", copy)
    if fail_copy:
        # The copy validation boundary normalizes unexpected copier errors.
        with pytest.raises(InvalidSimulationInputError, match="copied safely"):
            model.simulate(
                params=params,
                initial_conditions=initial,
                solution=loaded,
                log_level="off",
            )
    else:
        model.simulate(
            params=params, initial_conditions=initial, solution=loaded, log_level="off"
        )
    gc.collect()
    assert owners
    assert temporaries
    assert all(ref() is None for ref in owners)
    if fail_copy:
        assert all(ref() is None for ref in temporaries)
    cache_arrays = tuple(
        _native_cache(entry).leaves[0]
        for entry in _native_entries(loaded).values()
        if entry.load_state is LoadState.LOADED
    )
    assert cache_arrays
    assert all(not value.is_deleted() for value in cache_arrays)


def test_admitted_native_upload_refuses_dtype_narrowing_before_writer(
    *, tmp_path: Path
) -> None:
    """A verified float64 payload cannot enter a float32 upload operation."""

    with jax.enable_x64(new_val=True):
        original = _make_values_only_solution(value=[1.0, 2.0], dtype="float64")
        path = original.save(path=tmp_path / "float64.h5")
    loaded = load_solution(path=path)
    owner = SimulationEntryAllocations(
        original_inputs=SimulationEntryInputs(arrays=()),
        solution=loaded,
        model_roots=(),
        devices=(jax.devices()[0],),
        budget_bytes=2**20,
    )

    def forbidden(*, owner: SimulationEntryAllocations, name: str) -> None:
        del owner, name
        raise AssertionError("Narrowed native dtype reached its upload writer")

    entry = next(iter(_native_entries(loaded).values()))
    with (
        jax.enable_x64(new_val=False),
        pytest.raises(IncompatibleSolutionError, match="would materialize it as"),
    ):
        materialize_native_value(
            entry=entry,
            array_copier=_WriteObservingOwner(owner=owner, before_write=forbidden),
        )
    assert entry.load_state is LoadState.UNLOADED


def _native_entries(
    solution: SolutionResult,
) -> Mapping[tuple[int, str], archive._LazyHdf5Entry]:
    """Verify that a native fixture really carries trusted archive handles."""
    assert isinstance(solution.values, ValueStore)
    entries = solution.values._entries
    assert all(type(entry) is archive._LazyHdf5Entry for entry in entries.values())
    return cast("Mapping[tuple[int, str], archive._LazyHdf5Entry]", entries)


def _native_cache(entry: archive._LazyHdf5Entry) -> archive._LoadedEntryPayload:
    """Observe a real published native leaf bank without public detached reads."""
    cached = entry._cache.value
    assert isinstance(cached, archive._LoadedEntryPayload)
    return cached


def _pytree_archive_owner(
    *, tmp_path: Path
) -> tuple[
    archive._LazyHdf5Entry,
    archive._CanonicalArtifactTemplate,
    SimulationEntryAllocations,
]:
    """Use the complete original PyTree fixture and its real sealed declaration."""
    source, ref = _make_stateful_pytree_solution()
    loaded = load_solution(path=source.save(path=tmp_path / "pytree-admission.lcm"))
    authority = source._artifact_authority[ref]
    declaration = snapshot_artifact_template_declaration(
        authority=authority, array_copier=None
    )[0]
    assert declaration is not None
    entry = loaded.replay_artifacts._entries[ref]
    assert type(entry) is archive._LazyHdf5Entry
    assert entry.payload_kind != "array"
    assert entry.load_state is LoadState.UNLOADED
    owner = SimulationEntryAllocations(
        original_inputs=SimulationEntryInputs(arrays=()),
        solution=loaded,
        model_roots=(
            declaration.leaves,
            retained_artifact_authority_buffers(authority=authority),
        ),
        devices=(jax.devices()[0],),
        budget_bytes=2**20,
    )
    _StatefulPersistenceTree.reset()
    return entry, declaration, owner


@pytest.mark.parametrize("exhausted", [False, True])
def test_pytree_upload_admits_verified_leaves_before_device_put(  # noqa: PLR0915 - real archive verification, live-budget and same-run effect controls
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exhausted: bool
) -> None:
    """A complete PyTree uploads only after its real owner admits the verified leaf."""
    owner = None
    try:
        entry, declaration, owner = _pytree_archive_owner(tmp_path=tmp_path)
        verified: list[np.ndarray] = []
        effects: list[str] = []
        probing = False
        original_read = archive._read_and_verify_leaves
        original_put = jax.device_put

        def wrap_put[Value, **P, Result](
            original: Callable[Concatenate[Value, P], Result],
        ) -> Callable[Concatenate[Value, P], Result]:
            def guard(value: Value, /, *args: P.args, **kwargs: P.kwargs) -> Result:
                if any(value is array for array in verified):
                    effects.append("probe" if probing else "upload")
                    if probing or exhausted:
                        raise _UnadmittedAllocationError(
                            "Verified PyTree leaf uploaded without headroom"
                        )
                return original(value, *args, **kwargs)

            return guard

        def read(**kwargs: Unpack[_NativeReadInputs]) -> tuple[np.ndarray, ...]:
            nonlocal probing
            arrays = original_read(**kwargs)
            verified.extend(arrays)
            probing = True
            try:
                with pytest.raises(_UnadmittedAllocationError):
                    jax.device_put(arrays[0])
            finally:
                probing = False
            return arrays

        monkeypatch.setattr(archive, "_read_and_verify_leaves", read)
        monkeypatch.setattr(jax, "device_put", wrap_put(original_put))
        if exhausted:
            # Nothing is placed before the archive read, so the live footprint
            # at the upload is the one the owner has now.
            live = owner.snapshot()
            owner = replace(
                owner,
                budget_bytes=max(
                    sum(stop - start for start, stop in spans)
                    for spans in live.spans.values()
                ),
            )
            assert owner.budget_bytes > 1
            with pytest.raises(ExecutionPlanningError):
                entry._materialize(
                    template=None,
                    template_snapshot=declaration,
                    array_copier=owner,
                    host_uploads=True,
                )
            assert effects == ["probe"]
            assert entry.load_state is LoadState.UNLOADED
            assert not owner.pending
            assert not owner.foreign_copies
        else:
            payload, owner = entry._materialize(
                template=None,
                template_snapshot=declaration,
                array_copier=owner,
                host_uploads=True,
            )
            assert isinstance(payload, _StatefulPersistenceTree)
            actual = cast("_StatefulPersistenceTree[jax.Array]", payload)
            cache = _native_cache(entry)
            assert effects == ["probe", "upload"]
            assert entry.load_state is LoadState.LOADED
            assert actual.value is not cache.leaves[0]
            assert actual.value.shape == (2,)
            assert actual.value.dtype == np.dtype("float32")
            assert actual.value.sharding == cache.leaves[0].sharding
            np.testing.assert_array_equal(
                actual.value, np.asarray([10.0, 20.0], dtype=np.float32)
            )
            expected = measure_buffer_footprint(
                tree=(cache.leaves, actual.value, declaration.leaves)
            )
            live = owner.snapshot()
            assert (
                union_buffer_footprints(footprints=(live, expected)).spans == live.spans
            )
        assert verified
        assert _StatefulPersistenceTree.flatten_sources == []
        assert _StatefulPersistenceTree.emitted_leaves == []
        assert _StatefulPersistenceTree.unflatten_count == 0
    finally:
        _StatefulPersistenceTree.reset()


def test_pytree_completed_cache_and_copy_bank_admit_before_next_dispatch(  # noqa: PLR0915 - real copy, same-run dispatch probe, live-budget and cache-only controls
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cached PyTree charges its first copy before planning another."""
    owner = None
    try:
        entry, declaration, owner = _pytree_archive_owner(tmp_path=tmp_path)
        completed: list[weakref.ReferenceType[jax.Array]] = []
        requested: list[bool] = []
        snapshots: list[bool] = []
        owners: list[weakref.ReferenceType[SimulationEntryAllocations]] = []
        compiled: list[jax.stages.Compiled] = []
        original_dispatch = jax.stages.Compiled.__call__

        def dispatch(
            self: jax.stages.Compiled, *args: PytreeValue, **kwargs: PytreeValue
        ) -> PytreeValue:
            if completed:
                raise _UnadmittedAllocationError(
                    "Another PyTree detached copy dispatched without headroom"
                )
            compiled.append(self)
            return original_dispatch(self, *args, **kwargs)

        monkeypatch.setattr(
            SimulationEntryAllocations,
            "with_copied_leaf",
            partialmethod(
                _limit_after_first_copy,
                original=SimulationEntryAllocations.with_copied_leaf,
                completed=completed,
                requested=requested,
                snapshots=snapshots,
                owners=owners,
            ),
        )
        monkeypatch.setattr(jax.stages.Compiled, "__call__", dispatch)
        payload, owner = entry._materialize(
            template=None,
            template_snapshot=declaration,
            array_copier=owner,
            host_uploads=True,
        )
        assert isinstance(payload, _StatefulPersistenceTree)
        actual = cast("_StatefulPersistenceTree[jax.Array]", payload)
        cache = _native_cache(entry)
        assert entry.load_state is LoadState.LOADED
        assert requested == [True]
        assert snapshots == [True]
        assert actual.value is not cache.leaves[0]
        np.testing.assert_array_equal(
            actual.value, np.asarray([10.0, 20.0], dtype=np.float32)
        )
        assert compiled
        with pytest.raises(_UnadmittedAllocationError):
            compiled[0]()

        def forbidden_read(**kwargs: Unpack[_NativeReadInputs]) -> Never:
            del kwargs
            raise AssertionError("A loaded PyTree unexpectedly read its archive again")

        # keyword-only-exempt: library-callback=SimulationEntryAllocations.with_written
        def forbidden_write(
            self: SimulationEntryAllocations,
            *,
            value: np.ndarray | jax.Array,
            dtype: np.dtype,
            name: str,
        ) -> Never:
            del self, value, dtype, name
            raise AssertionError("A loaded PyTree unexpectedly uploaded again")

        with monkeypatch.context() as patch:
            patch.setattr(archive, "_read_and_verify_leaves", forbidden_read)
            patch.setattr(SimulationEntryAllocations, "with_written", forbidden_write)
            with pytest.raises(ExecutionPlanningError):
                entry._materialize(
                    template=None,
                    template_snapshot=declaration,
                    array_copier=owner,
                    host_uploads=True,
                )
        assert requested == [True, True]
        assert snapshots == [True]
        assert len(completed) == 1
        assert _native_cache(entry) is cache
        assert not cache.leaves[0].is_deleted()
        assert not actual.value.is_deleted()
        expected = measure_buffer_footprint(
            tree=(cache.leaves, actual.value, declaration.leaves)
        )
        live = owner.snapshot()
        assert union_buffer_footprints(footprints=(live, expected)).spans == live.spans
        assert _StatefulPersistenceTree.flatten_sources == []
        assert _StatefulPersistenceTree.emitted_leaves == []
        assert _StatefulPersistenceTree.unflatten_count == 0
    finally:
        _StatefulPersistenceTree.reset()


def test_owned_artifact_store_refuses_unknown_entry_before_override(
    *, tmp_path: Path
) -> None:
    """An owned artifact store refuses unknown decoder overrides before dispatch."""
    owner = None
    effects: list[str] = []

    class UnknownEntry(_LazyEntry):
        @property
        def load_state(self) -> LoadState:
            return LoadState.UNLOADED

        def materialize(self, *, template: ArtifactPayload | None = None) -> Never:
            del template
            effects.append("materialize")
            raise _UnadmittedAllocationError("Unknown decoder executed")

        def materialize_from_template_snapshot(
            self,
            *,
            template_snapshot: archive._CanonicalArtifactTemplate,
            array_copier: native_module._ArrayCopier | None,
            host_uploads: bool = False,
        ) -> Never:
            del template_snapshot, array_copier, host_uploads
            effects.append("snapshot")
            raise _UnadmittedAllocationError("Unknown snapshot override executed")

    try:
        original, declaration, owner = _pytree_archive_owner(tmp_path=tmp_path)
        assert isinstance(owner.solution, SolutionResult)
        ref = next(
            ref
            for ref, entry in owner.solution.replay_artifacts._entries.items()
            if entry is original
        )
        unknown = UnknownEntry()
        with pytest.raises(_UnadmittedAllocationError):
            unknown.materialize_from_template_snapshot(
                template_snapshot=declaration, array_copier=None
            )
        assert effects == ["snapshot"]
        effects.clear()
        store = ArtifactStore(frozendict({ref: unknown}))
        # Unknown entries must be rejected before their snapshot override runs.
        materialize = cast(
            "Callable[..., ArtifactPayload]", store._materialize_from_template_snapshot
        )
        with pytest.raises(ExecutionPlanningError):
            materialize(
                ref=ref,
                template_snapshot=declaration,
                array_copier=owner,
                host_uploads=True,
            )
        assert effects == []
        assert unknown.load_state is LoadState.UNLOADED
        assert original.load_state is LoadState.UNLOADED
    finally:
        _StatefulPersistenceTree.reset()
