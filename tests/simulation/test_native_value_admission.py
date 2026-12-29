"""Native value archives retain lazy ownership under an explicit device budget."""

import gc
import hashlib
import sys
import threading
import weakref
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial, partialmethod
from pathlib import Path
from typing import (
    Concatenate,
    Literal,
    Never,
    NotRequired,
    Self,
    TypedDict,
    Unpack,
    cast,
)

import h5py
import jax
import jax.numpy as jnp
import jax.stages
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import lcm.model as model_module
from _lcm.persistence import solution as archive
from _lcm.simulation import residency
from _lcm.simulation.entry_allocations import SimulationEntryAllocations
from _lcm.simulation.entry_inputs import SimulationEntryInputs
from _lcm.simulation.host_operations import ProfiledSimulationOperations
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    measure_buffer_footprint,
    resident_bytes_by_device,
    union_buffer_footprints,
)
from _lcm.solution.result_snapshot import snapshot_artifact_template_declaration
from _lcm.solution.retained_buffers import retained_artifact_authority_buffers
from _lcm.typing import ArtifactPayload, PytreeValue, SolutionResultBoundary
from lcm import ExecutionConfig, LinSpacedGrid, Model
from lcm._solver_api.authority import _ArrayCopier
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
from tests.test_models.deterministic import regression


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


class _HeadroomInputs(TypedDict):
    live: DeviceBufferFootprint
    destination_bytes: frozendict[jax.Device, int]
    scratch_bytes: frozendict[jax.Device, int]
    budget_bytes: int
    devices: tuple[jax.Device, ...]
    budget_note: NotRequired[str]


class _NativeReadInputs(TypedDict):
    path: archive.Path
    label: str
    address: str
    identity: frozendict[str, archive.FrozenJSONValue]
    leaves: tuple[archive._LeafRecord, ...]


@pytest.mark.parametrize("preloaded", [False, True])
def test_budgeted_native_value_archive_replays_and_reuses_its_resolution(
    *, tmp_path: Path, preloaded: bool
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
    actual = model.simulate(
        params=params,
        initial_conditions=initial,
        solution=loaded,
        log_level="off",
        seed=17,
    ).to_dataframe()
    assert_frame_equal(actual, expected, check_exact=True)
    # The simulation reads the archive without filling the caller's entries.
    state = LoadState.LOADED if preloaded else LoadState.UNLOADED
    assert all(
        loaded.values.load_state(step=period, regime=regime) is state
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


@pytest.mark.parametrize("storage", ["device", "disk"])
def test_a_changed_archive_value_is_refused_under_every_storage(
    *, tmp_path: Path, storage: Literal["device", "disk"]
) -> None:
    """No simulation reads a value whose checksum differs, wherever values are kept."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(
            device_memory_bytes=2**28,
            value_storage=tmp_path if storage == "disk" else storage,
        )
    )
    original = model.solve(params=params, log_level="off")
    path = original.save(path=tmp_path / "values.h5")
    loaded = load_solution(path=path)
    first = next(iter(_native_entries(loaded).values()))
    with h5py.File(path, "r+") as handle:
        dataset = handle[first.leaves[0].dataset]
        dataset[...] = np.asarray(dataset[()]) + 1
    with pytest.raises(SolutionIntegrityError, match="checksum"):
        model.simulate(
            params=params, initial_conditions=initial, solution=loaded, log_level="off"
        )
    assert all(
        entry.load_state is LoadState.UNLOADED
        for entry in _native_entries(loaded).values()
    )


def test_a_second_simulation_reads_the_archive_again_under_a_directory(
    tmp_path: Path,
) -> None:
    """A value damaged between two simulations is refused by the second one."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(value_storage=tmp_path)
    )
    original = model.solve(params=params, log_level="off")
    path = original.save(path=tmp_path / "values.h5")
    loaded = load_solution(path=path)
    simulate = partial(
        model.simulate,
        params=params,
        initial_conditions=initial,
        solution=loaded,
        log_level="off",
    )
    simulate()
    last = _native_entries(loaded)[max(_native_entries(loaded))]
    with h5py.File(path, "r+") as handle:
        dataset = handle[last.leaves[0].dataset]
        dataset[...] = np.asarray(dataset[()]) + 1
    with pytest.raises(SolutionIntegrityError, match="checksum"):
        simulate()


def test_models_share_the_host_copies_of_a_loaded_solution(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each value is read from the archive once, however many models simulate it."""
    models = [_small_grid_search_inputs()[0] for _ in range(2)]
    _, params, initial = _small_grid_search_inputs()
    original = models[0].solve(params=params, log_level="off")
    loaded = load_solution(path=original.save(path=tmp_path / "values.h5"))
    read = archive._read_and_verify_leaves
    addresses: list[str] = []

    def record(**kwargs: Unpack[_NativeReadInputs]) -> tuple[np.ndarray, ...]:
        addresses.append(kwargs["address"])
        return read(**kwargs)

    monkeypatch.setattr(archive, "_read_and_verify_leaves", record)
    for model in (*models, *models):
        model.simulate(
            params=params, initial_conditions=initial, solution=loaded, log_level="off"
        )
    assert sorted(addresses) == sorted(
        entry.address for entry in _native_entries(loaded).values()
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
        return selected[index]._materialize(
            template=None,
            template_snapshot=None,
            host_uploads=True,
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


def test_no_entry_owner_escapes_a_simulation_from_an_archive(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The call's memory owner is gone when the simulation has returned."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(device_memory_bytes=2**28)
    )
    original = model.solve(params=params, log_level="off")
    loaded = load_solution(path=original.save(path=tmp_path / "values.h5"))
    owners: list[weakref.ReferenceType[SimulationEntryAllocations]] = []

    def create_owner(**kwargs: Unpack[_EntryOwnerInputs]) -> SimulationEntryAllocations:
        owner = SimulationEntryAllocations(**kwargs)
        owners.append(weakref.ref(owner))
        return owner

    monkeypatch.setattr(model_module, "SimulationEntryAllocations", create_owner)
    model.simulate(
        params=params, initial_conditions=initial, solution=loaded, log_level="off"
    )
    gc.collect()
    assert owners
    assert all(ref() is None for ref in owners)


_LEDGER_PERIODS = 8
_LEDGER_WEALTH_POINTS = 20_000


def _ledger_model(*, value_storage: Literal["device", "host"] | Path) -> Model:
    """A model whose values, not its other arrays, fill the device."""
    return regression.get_model(
        n_periods=_LEDGER_PERIODS,
        wealth_grid=LinSpacedGrid(
            start=1, stop=400, n_points=_LEDGER_WEALTH_POINTS, off_grid="extrapolate"
        ),
        consumption_grid=LinSpacedGrid(start=0.01, stop=400, n_points=50),
        execution_config=ExecutionConfig(
            device_memory_bytes=2**30, value_storage=value_storage
        ),
    )


def _simulate_ledger_model(*, model: Model, solution: SolutionResult) -> pd.DataFrame:
    n_agents = 50
    return model.simulate(
        params=regression.get_params(n_periods=_LEDGER_PERIODS),
        initial_conditions={
            "wealth": jnp.linspace(20.0, 380.0, n_agents),
            "age": jnp.full(n_agents, float(regression.START_AGE)),
            "regime_id": jnp.zeros(n_agents, dtype=jnp.int32),
        },
        solution=solution,
        log_level="off",
        seed=17,
    ).to_dataframe()


def _largest_requirement(
    *, monkeypatch: pytest.MonkeyPatch, simulate: Callable[[], pd.DataFrame]
) -> int:
    """The most device memory any transfer or program of `simulate` was charged."""
    original = residency.require_transfer_headroom
    required: list[int] = []

    def record(**kwargs: Unpack[_HeadroomInputs]) -> None:
        live = resident_bytes_by_device(
            live=kwargs["live"],
            arguments=DeviceBufferFootprint(spans=frozendict({})),
            devices=kwargs["devices"],
        )
        required.extend(
            live[device]
            + kwargs["destination_bytes"].get(device, 0)
            + kwargs["scratch_bytes"].get(device, 0)
            for device in kwargs["devices"]
        )
        original(**kwargs)

    with monkeypatch.context() as patch:
        for module in tuple(sys.modules.values()):
            if vars(module).get("require_transfer_headroom") is original:
                patch.setattr(module, "require_transfer_headroom", record)
        simulate()
    assert required
    return max(required)


@pytest.mark.parametrize("storage", ["device", "host", "disk"])
def test_a_loaded_solution_needs_the_memory_of_values_kept_off_the_device(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    storage: Literal["device", "host", "disk"],
) -> None:
    """The planner charges a few periods of a loaded solution, never all of them."""
    model = _ledger_model(value_storage=tmp_path if storage == "disk" else storage)
    off_device = _ledger_model(value_storage="host")
    params = regression.get_params(n_periods=_LEDGER_PERIODS)
    path = model.solve(params=params, log_level="off").save(path=tmp_path / "values.h5")
    loaded = load_solution(path=path)
    same_process = off_device.solve(params=params, log_level="off")

    stored = _largest_requirement(
        monkeypatch=monkeypatch,
        simulate=partial(_simulate_ledger_model, model=model, solution=loaded),
    )
    reference = _largest_requirement(
        monkeypatch=monkeypatch,
        simulate=partial(
            _simulate_ledger_model, model=off_device, solution=same_process
        ),
    )

    assert stored == reference


@pytest.mark.parametrize("budget", [None, 2**30])
@pytest.mark.parametrize("storage", ["device", "host", "disk"])
def test_a_loaded_solution_simulates_the_same_process_panel(
    *,
    tmp_path: Path,
    storage: Literal["device", "host", "disk"],
    budget: int | None,
) -> None:
    """The panel is that of the solution in memory, bit for bit, on every call."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(
            device_memory_bytes=budget,
            value_storage=tmp_path if storage == "disk" else storage,
        )
    )
    original = model.solve(params=params, log_level="off")
    loaded = load_solution(path=original.save(path=tmp_path / "values.h5"))
    expected, first, second = (
        model.simulate(
            params=params,
            initial_conditions=initial,
            solution=solution,
            log_level="off",
            seed=17,
        ).to_dataframe()
        for solution in (original, loaded, loaded)
    )
    assert_frame_equal(first, expected, check_exact=True)
    assert_frame_equal(second, expected, check_exact=True)


@pytest.mark.parametrize("budget", [None, 2**30])
def test_a_value_in_memory_beside_archive_values_simulates_the_same_panel(
    *, tmp_path: Path, budget: int | None
) -> None:
    """A result may mix archive entries with values handed over in memory."""
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(device_memory_bytes=budget)
    )
    original = model.solve(params=params, log_level="off")
    loaded = load_solution(path=original.save(path=tmp_path / "values.h5"))
    period, regime = min(_native_entries(loaded))
    mixed = replace(
        loaded,
        values=ValueStore(
            frozendict(
                {
                    **_native_entries(loaded),
                    (period, regime): original.values[period][regime],
                }
            )
        ),
    )
    expected, actual = (
        model.simulate(
            params=params,
            initial_conditions=initial,
            solution=solution,
            log_level="off",
            seed=17,
        ).to_dataframe()
        for solution in (original, mixed)
    )
    assert_frame_equal(actual, expected, check_exact=True)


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
        entry._materialize(
            template=None,
            template_snapshot=None,
            host_uploads=True,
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
            tuple(leaf for leaf in declaration.leaves if isinstance(leaf, jax.Array)),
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
            array_copier: _ArrayCopier | None,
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
