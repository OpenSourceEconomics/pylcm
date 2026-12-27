"""Numeric entry staging uses the first selected device before agent sharding.

Run alone in a fresh four-CPU-device process.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import partialmethod
from pathlib import Path
from types import MethodType
from typing import Never, NotRequired, Self, TypedDict, Unpack

import jax
import numpy as np
import pytest

from _lcm.dtypes import safe_to_int_dtype_with_writer
from _lcm.engine import Regime as EngineRegime
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.simulation import process_grids
from _lcm.simulation.chunk_admission import PreparedSimulationChunks
from _lcm.simulation.chunk_planning import SimulationChunkProfile
from _lcm.simulation.entry_allocations import SimulationEntryAllocations
from _lcm.simulation.entry_inputs import SimulationEntryInputs
from _lcm.simulation.host_operations import ProfiledSimulationOperations, StaticArgument
from _lcm.simulation.initial_conditions import canonicalize_initial_conditions
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.operand_placement import place_simulation_arguments
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    measure_buffer_footprint,
    resident_bytes_by_device,
)
from _lcm.solution.host_values import StoredPolicies, StoredValues
from _lcm.time import TimeAxis
from _lcm.typing import (
    ArrayTree,
    FlatParams,
    PytreeValue,
    RegimeNamesToIds,
)
from _lcm.utils.logging import LogLevel
from lcm import NormalIIDProcess
from lcm.exceptions import ExecutionPlanningError
from lcm.solver_api import SolutionResult
from lcm.typing import (
    ActionName,
    FloatND,
    IntND,
    ParameterName,
    ReferenceName,
    RegimeName,
    ValueND,
)
from tests.simulation._process_grid_owner import ProcessGridOwner


@dataclass(frozen=True, kw_only=True)
class _FunctionWriter:
    """An owner that places each leaf with `write`, copies plainly, holds nothing."""

    write: Callable[..., jax.Array]

    def with_written(
        self, *, value: np.ndarray | jax.Array, dtype: np.dtype, name: str
    ) -> tuple[jax.Array, Self]:
        return self.write(value=value, dtype=dtype, name=name), self

    def with_copied_leaf(
        self, *, leaf: jax.Array, label: str
    ) -> tuple[jax.Array, Self]:
        del label
        return jax.device_put(leaf, may_alias=False), self


class PrepareChunkArguments(TypedDict):
    regimes: frozendict[RegimeName, EngineRegime]
    flat_params: FlatParams
    values: StoredValues
    ages: TimeAxis
    initial_conditions: frozendict[str, jax.Array]
    regime_names_to_ids: RegimeNamesToIds
    original_population: int
    independent_taste: bool
    log_level: LogLevel
    policies: NotRequired[StoredPolicies | None]
    process_grid_resolver: NotRequired[ProcessGridResolver | None]
    max_compilation_workers: NotRequired[int | None]
    group_sizes: NotRequired[tuple[int, ...] | None]


class RequiredBytesArguments(TypedDict):
    profile: SimulationChunkProfile
    resident: frozendict[jax.Device, int]
    devices: tuple[jax.Device, ...]


class HeadroomArguments(TypedDict):
    live: DeviceBufferFootprint
    destination_bytes: frozendict[jax.Device, int]
    scratch_bytes: frozendict[jax.Device, int]
    budget_bytes: int
    devices: tuple[jax.Device, ...]
    budget_note: NotRequired[str]


class DispatchArguments(TypedDict):
    function: Callable[..., PytreeValue]
    arguments: frozendict[ReferenceName, PytreeValue]
    agent_arg_names: tuple[ReferenceName, ...]
    devices: tuple[jax.Device, ...]
    live_footprint: Callable[[], DeviceBufferFootprint]
    budget_devices: tuple[jax.Device, ...]
    budget_bytes: int
    static_arguments: NotRequired[frozendict[str, StaticArgument]]
    agent_outputs: NotRequired[bool]


class ActionGridArguments(TypedDict):
    action_names: tuple[ActionName, ...]
    grids: frozendict[ActionName, FloatND | IntND]
    retained_arrays: ArrayTree
    memory: SimulationMemory | None


class ProcessStageArguments(TypedDict):
    parameters: frozendict[ParameterName, process_grids.ProcessValue]
    n_points: int
    required: jax.sharding.Sharding
    stage: NotRequired[process_grids._GridStage]
    exponent: NotRequired[int]
    dtype: NotRequired[str]
    weak_type: NotRequired[bool]
    process_stage: NotRequired[bool]
    live_footprint: Callable[[], DeviceBufferFootprint]
    temporary: tuple[process_grids._TemporaryRoot, ...]


try:
    jax.config.update("jax_num_cpu_devices", 4)
    jax.config.update("jax_platform_name", "cpu")
    _TOPOLOGY_AVAILABLE = True
except RuntimeError:
    _TOPOLOGY_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not _TOPOLOGY_AVAILABLE, reason="Requires a fresh four-CPU-device process"
)


@pytest.mark.parametrize("order", [(3, 1, 2), (2, 3, 1)])
def test_numeric_entry_stages_and_pads_on_the_first_actual_device(
    order: tuple[int, ...],
) -> None:
    """A seven-row source remains readable while staged padding creates nine rows."""
    devices = tuple(jax.devices()[index] for index in order)
    source = jax.device_put(np.arange(7, dtype=np.int32), device=jax.devices()[0])
    owner = SimulationEntryAllocations(
        original_inputs=SimulationEntryInputs(arrays=(source,)),
        solution=None,
        model_roots=(),
        devices=devices,
        budget_bytes=2**20,
    )
    initial, owner = canonicalize_initial_conditions(
        initial_conditions={"regime_id": source},
        regimes=frozendict({}),
        array_writer=owner,
    )
    owner = owner.with_published(stage="initial", tree=initial)
    assert initial["regime_id"].devices() == {devices[0]}
    padded, count, owner = owner.with_padded(initial_conditions=initial, multiple=3)
    assert count == 7
    assert padded["regime_id"].devices() == {devices[0]}
    np.testing.assert_array_equal(padded["regime_id"], [0, 1, 2, 3, 4, 5, 6, 6, 6])
    owner = owner.with_published(stage="initial", tree=padded)
    placed = place_simulation_arguments(
        arguments=frozendict(padded),
        agent_arg_names=("regime_id",),
        value_reads=(),
        devices=devices,
        budget_bytes=owner.budget_bytes,
        budget_devices=tuple(jax.devices()),
        live_footprint=owner.snapshot(),
    )["regime_id"]
    assert isinstance(placed, jax.Array)
    assert isinstance(placed.sharding, jax.NamedSharding)
    assert tuple(placed.sharding.mesh.devices.flat) == devices
    assert placed.sharding.spec == jax.P("X")
    assert all(shard.data.shape == (3,) for shard in placed.addressable_shards)
    np.testing.assert_array_equal(placed, [0, 1, 2, 3, 4, 5, 6, 6, 6])
    np.testing.assert_array_equal(source, np.arange(7, dtype=np.int32))


def test_retained_source_on_an_excluded_device_still_consumes_its_budget() -> None:
    """A small destination cannot hide a larger retained bank on source device zero."""
    source = jax.device_put(np.arange(16, dtype=np.int32), device=jax.devices()[0])
    assert source.nbytes == 64
    owner = SimulationEntryAllocations(
        original_inputs=SimulationEntryInputs(arrays=(source,)),
        solution=None,
        model_roots=(),
        devices=tuple(jax.devices()[1:]),
        budget_bytes=63,
    )
    with pytest.raises(ExecutionPlanningError, match="budget"):
        safe_to_int_dtype_with_writer(
            value=np.array([1], dtype=np.int64), name="small", array_writer=owner
        )
    np.testing.assert_array_equal(source, np.arange(16, dtype=np.int32))


@pytest.mark.parametrize("order", [(3, 1, 2), (2, 3, 1)])
def test_foreign_value_copies_preserve_ordered_source_mesh(
    order: tuple[int, ...],
) -> None:
    """Private copies keep the solve layout even when simulation selects a subset."""
    devices = tuple(jax.devices()[index] for index in order)
    sharding = jax.NamedSharding(
        jax.make_mesh((3,), ("source",), devices=devices), jax.P("source")
    )
    levels = np.arange(12, dtype=np.float64 if jax.config.x64_enabled else np.float32)
    source = jax.device_put(levels, sharding)
    owner = SimulationEntryAllocations(
        original_inputs=SimulationEntryInputs(arrays=(source,)),
        solution=None,
        model_roots=(),
        devices=tuple(jax.devices()[1:3]),
        budget_bytes=2**20,
    )
    first, owner = owner.with_copied_leaf(leaf=source, label="first")
    second, owner = owner.with_copied_leaf(leaf=source, label="second")
    assert len(owner.operations.cache) == 1
    for array in (first, second):
        assert array.sharding == sharding
        assert isinstance(array.sharding, jax.NamedSharding)
        assert tuple(array.sharding.mesh.devices.flat) == devices
        np.testing.assert_array_equal(array, levels)
    owner = owner.without_foreign_copies()
    first.delete()
    np.testing.assert_array_equal(source, levels)
    np.testing.assert_array_equal(second, levels)


def test_foreign_copy_peak_is_charged_on_excluded_source_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty simulation-device budget cannot hide a copy executing on CPU0."""
    source = jax.device_put(np.arange(257, dtype=np.float32), jax.devices()[0])
    owner = SimulationEntryAllocations(
        original_inputs=SimulationEntryInputs(arrays=(source,)),
        solution=None,
        model_roots=(),
        devices=tuple(jax.devices()[1:]),
        budget_bytes=2**20,
    )
    copied, owner = owner.with_copied_leaf(leaf=source, label="profile")
    assert copied.devices() == {jax.devices()[0]}
    compiled = next(iter(owner.operations.cache.values()))
    owner = owner.without_foreign_copies()
    copied.delete()
    owner = replace(owner, budget_bytes=compiled.peak_bytes - 1)
    assert owner.budget_bytes >= source.nbytes

    def forbidden[T](*args: T, **kwargs: T) -> Never:
        del args, kwargs
        raise AssertionError("Unadmitted copy reached its excluded source device")

    monkeypatch.setattr(jax.stages.Compiled, "__call__", forbidden)
    with pytest.raises(ExecutionPlanningError, match="budget"):
        owner.with_copied_leaf(leaf=source, label="rejected")
    np.testing.assert_array_equal(source, np.arange(257, dtype=np.float32))


def test_foreign_copy_cache_distinguishes_source_device_order() -> None:
    """Equal shapes and device sets with different ordering need separate profiles."""
    owner = SimulationEntryAllocations(
        original_inputs=SimulationEntryInputs(arrays=()),
        solution=None,
        model_roots=(),
        devices=tuple(jax.devices()[1:]),
        budget_bytes=2**20,
    )
    for order in ((3, 1, 2), (2, 3, 1)):
        devices = tuple(jax.devices()[index] for index in order)
        layout = jax.NamedSharding(
            jax.make_mesh((3,), ("source",), devices=devices), jax.P("source")
        )
        source = jax.device_put(np.arange(12, dtype=np.float32), layout)
        copy, owner = owner.with_copied_leaf(leaf=source, label="ordered")
        assert copy.sharding == layout
        np.testing.assert_array_equal(copy, np.arange(12, dtype=np.float32))
    assert len(owner.operations.cache) == 2


@pytest.mark.parametrize("order", [(3, 1, 2), (2, 3, 1)])
@pytest.mark.parametrize("preloaded", [False, True])
def test_native_archive_upload_and_copy_keep_actual_device_ownership(
    *, tmp_path: Path, order: tuple[int, ...], preloaded: bool
) -> None:
    """Native uploads use selected staging; preloaded banks keep their ordered mesh."""
    from pandas.testing import assert_frame_equal  # noqa: PLC0415

    from lcm import ExecutionConfig  # noqa: PLC0415
    from lcm.persistence import load_solution  # noqa: PLC0415
    from tests.simulation.test_native_value_admission import (  # noqa: PLC0415
        _native_cache,
        _native_entries,
    )
    from tests.solution.test_solution_result import (  # noqa: PLC0415
        _small_grid_search_inputs,
    )

    devices = tuple(jax.devices()[index] for index in order)
    execution = ExecutionConfig(devices=(order[1], order[2]), device_memory_bytes=2**28)
    model, params, initial = _small_grid_search_inputs(execution_config=execution)
    solution = model.solve(params=params, log_level="off")
    expected = model.simulate(
        params=params, initial_conditions=initial, solution=solution, log_level="off"
    ).to_dataframe()
    loaded = load_solution(path=solution.save(path=tmp_path / "values.h5"))
    entries = tuple(_native_entries(loaded).values())
    source_mesh = jax.make_mesh((3,), ("native_source",), devices=devices)
    # Value leaves end in their member axis, which stays replicated; a stateless
    # regime's value is that axis alone and is replicated whole.
    source_layout = jax.NamedSharding(source_mesh, jax.P("native_source", None))
    scalar_layout = jax.NamedSharding(source_mesh, jax.P(None))
    if preloaded:
        # This explicitly constructs an already-loaded caller cache on its source
        # mesh before the budgeted public call; it is not a budgeted upload claim.
        def preload(
            *, value: np.ndarray | jax.Array, dtype: np.dtype, name: str
        ) -> jax.Array:
            del name
            assert value.dtype == dtype
            layout = scalar_layout if value.ndim == 1 else source_layout
            return jax.device_put(value, layout)

        for entry in entries:
            entry._materialize(
                template=None,
                template_snapshot=None,
                array_copier=_FunctionWriter(write=preload),
                host_uploads=True,
            )
    actual = model.simulate(
        params=params, initial_conditions=initial, solution=loaded, log_level="off"
    ).to_dataframe()
    assert_frame_equal(actual, expected)
    cache_arrays = tuple(_native_cache(entry).leaves[0] for entry in entries)
    assert {value.ndim for value in cache_arrays} == {1, 2}
    if preloaded:
        for value in cache_arrays:
            expected_layout = scalar_layout if value.ndim == 1 else source_layout
            assert value.sharding == expected_layout
            assert isinstance(value.sharding, jax.NamedSharding)
            assert tuple(value.sharding.mesh.devices.flat) == devices
            if value.ndim == 2:
                shards = value.addressable_shards
                assert len(shards) == 3
                assert {shard.device for shard in shards} == set(devices)
                assert len({repr(shard.index) for shard in shards}) == 3
                assert all(shard.data.shape == (1, 1) for shard in shards)
                assert not value.sharding.is_fully_replicated
    else:
        # The public model resolves selected IDs in ascending order; staging uses
        # that actual order, while the caller's preloaded source mesh stays ordered.
        first_selected = jax.devices()[model.execution_devices[0]]
        assert all(value.devices() == {first_selected} for value in cache_arrays)
    # Resolved private leaves preserve cache layout even when its source mesh
    # includes a same-platform device excluded from the simulation execution mesh.
    resolved = next(iter(loaded._consumed_views.entries.values()))[0]
    for period, by_regime in resolved.items():
        for regime, value in by_regime.items():
            cached = _native_cache(_native_entries(loaded)[(period, regime)]).leaves[0]
            assert value.sharding == cached.sharding
            assert value is not cached
            np.testing.assert_array_equal(value, cached)
    public = loaded.values[next(iter(loaded.values))][
        next(iter(loaded.values[next(iter(loaded.values))]))
    ]
    public.delete()
    assert all(not array.is_deleted() for array in cache_arrays)


def test_native_source_budget_includes_retained_bank_and_future_copy_scratch(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real excluded-source bank leaves no room for its profiled transfer scratch."""

    import lcm.model as model_module  # noqa: PLC0415
    from _lcm.simulation import chunk_admission  # noqa: PLC0415
    from _lcm.simulation.residency import (  # noqa: PLC0415
        DeviceBufferFootprint,
        measure_buffer_footprint,
        resident_bytes_by_device,
        union_buffer_footprints,
    )
    from lcm import ExecutionConfig  # noqa: PLC0415
    from lcm.persistence import load_solution  # noqa: PLC0415
    from tests.simulation.test_native_value_admission import (  # noqa: PLC0415
        _native_entries,
    )
    from tests.solution.test_solution_result import (  # noqa: PLC0415
        _small_grid_search_inputs,
    )

    # Leave room for addressed keys; the excluded-source bank still fills the cap.
    budget = 8192
    source_device = jax.devices()[3]
    selected = (jax.devices()[1], jax.devices()[2])
    model, params, initial = _small_grid_search_inputs(
        execution_config=ExecutionConfig(devices=(1, 2), device_memory_bytes=budget)
    )
    solution = model.solve(params=params, log_level="off")
    loaded = load_solution(path=solution.save(path=tmp_path / "source-budget.h5"))
    entries = tuple(_native_entries(loaded).values())
    source_mesh = jax.make_mesh(
        (3,), ("native_source",), devices=(source_device, *selected)
    )

    def preload(
        *, value: np.ndarray | jax.Array, dtype: np.dtype, name: str
    ) -> jax.Array:
        del name
        assert value.dtype == dtype
        spec = jax.P(None) if value.ndim == 1 else jax.P("native_source", None)
        return jax.device_put(value, jax.NamedSharding(source_mesh, spec))

    for entry in entries:
        entry._materialize(
            template=None,
            template_snapshot=None,
            array_copier=_FunctionWriter(write=preload),
            host_uploads=True,
        )
    original_prepare = model_module.prepare_simulation_chunks
    original_required = chunk_admission._required_bytes
    banks: list[jax.Array] = []
    requirements: list[tuple[dict[jax.Device, int], int]] = []

    def prepare(
        *,
        retained_footprint: DeviceBufferFootprint,
        **kwargs: Unpack[PrepareChunkArguments],
    ) -> PreparedSimulationChunks:
        existing = resident_bytes_by_device(
            live=retained_footprint,
            arguments=DeviceBufferFootprint(spans=frozendict({})),
            devices=(source_device,),
        )[source_device]
        assert 0 < existing < budget
        # A test-owned, actual array fills exactly the remaining source capacity.
        # This is fixture allocation, not a claim of library admission for it.
        bank = jax.device_put(
            np.zeros(budget - existing, dtype=np.uint8), source_device
        ).block_until_ready()
        banks.append(bank)
        live = union_buffer_footprints(
            footprints=(retained_footprint, measure_buffer_footprint(tree=bank))
        )
        assert (
            resident_bytes_by_device(
                live=live,
                arguments=DeviceBufferFootprint(spans=frozendict({})),
                devices=(source_device,),
            )[source_device]
            == budget
        )
        return original_prepare(retained_footprint=live, **kwargs)

    def required(**kwargs: Unpack[RequiredBytesArguments]) -> Mapping[jax.Device, int]:
        result = original_required(**kwargs)
        profile = kwargs["profile"]
        scratch = profile.fixed_reservation[source_device]
        assert scratch > 0
        assert kwargs["resident"][source_device] == budget
        assert all(result[device] <= budget for device in selected)
        requirements.append((dict(result), scratch))
        return result

    monkeypatch.setattr(model_module, "prepare_simulation_chunks", prepare)
    monkeypatch.setattr(chunk_admission, "_required_bytes", required)
    monkeypatch.setattr(
        model_module, "simulate_with_progress", _forbid_source_overflow_dispatch
    )
    with pytest.raises(ExecutionPlanningError, match="No simulation chunk"):
        model.simulate(
            params=params, initial_conditions=initial, solution=loaded, log_level="off"
        )
    assert requirements, "The real compiler profile must establish source headroom"
    assert all(
        result[source_device] == budget + scratch for result, scratch in requirements
    )
    _assert_native_bank_and_caches_readable(
        banks=banks, solution=loaded, devices=(source_device, *selected)
    )


def _assert_native_bank_and_caches_readable(
    *, banks: list[jax.Array], solution: SolutionResult, devices: tuple[jax.Device, ...]
) -> None:
    """Real test-owned storage and every published cache survive the refusal."""
    from tests.simulation.test_native_value_admission import (  # noqa: PLC0415
        _native_cache,
        _native_entries,
    )

    assert len(banks) == 1
    np.testing.assert_array_equal(banks[0], np.zeros(banks[0].shape, dtype=np.uint8))
    for (period, regime), entry in _native_entries(solution).items():
        value = _native_cache(entry).leaves[0]
        assert not value.is_deleted()
        assert isinstance(value.sharding, jax.NamedSharding)
        assert tuple(value.sharding.mesh.devices.flat) == devices
        np.testing.assert_array_equal(value, solution.values[period][regime])


def _forbid_source_overflow_dispatch[T](**kwargs: T) -> Never:
    """Detect any public execution after the deliberately overflowing source bank."""
    del kwargs
    raise AssertionError("An overflowing source reservation reached simulation")


@pytest.mark.parametrize("selected", [(1,), (3, 1)])
def test_preflight_action_products_use_the_selected_entry_device(  # noqa: PLR0915
    *, monkeypatch: pytest.MonkeyPatch, selected: tuple[int, ...]
) -> None:
    """Cartesian products land on the selected entry device beside live source grids."""

    from _lcm.simulation import operand_placement  # noqa: PLC0415
    from _lcm.simulation.action_grids import PreflightActionGrids  # noqa: PLC0415
    from _lcm.simulation.host_operations import (  # noqa: PLC0415
        ProfiledSimulationOperations,
    )
    from _lcm.simulation.residency import (  # noqa: PLC0415
        DeviceBufferFootprint,
        measure_buffer_footprint,
        resident_bytes_by_device,
        union_buffer_footprints,
    )
    from tests.simulation.initial_conditions.test_admission_action_grid_entry import (  # noqa: PLC0415
        _inputs,
    )

    model, params, initial = _inputs(budget=2**28, devices=selected)
    entry_device = jax.devices()[min(selected)]
    solution = model.solve(params=params, log_level="off")
    original_resolve = PreflightActionGrids.resolve
    original_dispatch = ProfiledSimulationOperations.dispatch
    products: list[Mapping[str, jax.Array]] = []
    source_checks: list[int] = []
    source_accounting_checks: list[bool] = []
    active_sources: DeviceBufferFootprint | None = None
    active_owners: DeviceBufferFootprint | None = None
    original_headroom = operand_placement.require_transfer_headroom

    def headroom(**kwargs: Unpack[HeadroomArguments]) -> None:
        if active_sources is not None:
            assert active_owners is not None
            # Admission reads the live inventory only on the devices it budgets,
            # so the guarded property is what it charges there, not which
            # unread devices the inventory object happens to carry. Observe both
            # halves directly: the sources are accounted on every budgeted
            # device they occupy, and the projected inventory charges exactly
            # what the complete owner union plus these sources would charge.
            budgeted = tuple(kwargs["devices"])
            assert budgeted
            missing = resident_bytes_by_device(
                live=active_sources,
                arguments=kwargs["live"],
                devices=tuple(
                    device for device in active_sources.spans if device in budgeted
                ),
            )
            assert not any(missing.values())
            nothing = DeviceBufferFootprint(spans=frozendict({}))
            complete = union_buffer_footprints(
                footprints=(active_owners, active_sources)
            )
            assert dict(
                resident_bytes_by_device(
                    live=kwargs["live"], arguments=nothing, devices=budgeted
                )
            ) == dict(
                resident_bytes_by_device(
                    live=complete, arguments=nothing, devices=budgeted
                )
            )
            source_accounting_checks.append(True)
        original_headroom(**kwargs)

    def dispatch(
        self: ProfiledSimulationOperations, **kwargs: Unpack[DispatchArguments]
    ) -> PytreeValue:
        nonlocal active_sources, active_owners
        arguments = kwargs["arguments"]
        if tuple(arguments) == ("grids",):
            sources = measure_buffer_footprint(tree=arguments)
            # The dispatch callback deliberately projects onto budget devices;
            # source ownership is a separate assertion against the complete owner.
            provider = kwargs["live_footprint"]
            assert isinstance(provider, MethodType)
            owner = provider.__self__
            assert isinstance(owner, SimulationMemory)
            full = owner.snapshot()
            projected = kwargs["live_footprint"]()
            # A budget device holding no buffer projects to an empty span tuple.
            assert {
                device: spans for device, spans in projected.spans.items() if spans
            } == {
                device: spans
                for device, spans in full.spans.items()
                if device in kwargs["budget_devices"] and spans
            }
            missing = resident_bytes_by_device(
                live=sources,
                arguments=full,
                devices=tuple(sources.spans),
            )
            assert not any(missing.values())
            assert kwargs["devices"] == (entry_device,)
            source_checks.append(len(sources.spans))
            active_sources = sources
            active_owners = full
        try:
            return original_dispatch(self, **kwargs)
        finally:
            active_sources = None
            active_owners = None

    def resolve(
        self: PreflightActionGrids, **kwargs: Unpack[ActionGridArguments]
    ) -> tuple[
        frozendict[ActionName, FloatND | IntND],
        PreflightActionGrids,
        SimulationMemory | None,
    ]:
        product, grids, memory = original_resolve(self, **kwargs)
        products.append(product)
        return product, grids, memory

    monkeypatch.setattr(operand_placement, "require_transfer_headroom", headroom)
    monkeypatch.setattr(ProfiledSimulationOperations, "dispatch", dispatch)
    monkeypatch.setattr(PreflightActionGrids, "resolve", resolve)
    result = model.simulate(
        params=params, initial_conditions=initial, solution=solution, log_level="debug"
    )
    assert source_checks == [1]
    assert source_accounting_checks == [True]
    assert len(products) == 1
    assert all(array.devices() == {entry_device} for array in products[0].values())
    # Every action combination once; which action varies fastest is not pinned.
    assert sorted(
        zip(products[0]["choice"].tolist(), products[0]["saving"].tolist(), strict=True)
    ) == [(choice, saving) for choice in (0, 1) for saving in (0, 1, 2)]
    np.testing.assert_array_equal(
        result.to_dataframe(use_categorical_codes=True)
        .iloc[0][["choice", "saving", "value"]]
        .to_numpy(dtype=float),
        [1, 1, 6],
    )


# keyword-only-exempt: library-callback=functools.partialmethod
def _observe_selected_stages(
    self: process_grids.SimulationProcessGrids,
    *,
    original: Callable[..., ValueND],
    produced: list[ValueND],
    **kwargs: Unpack[ProcessStageArguments],
) -> ValueND:
    assert kwargs["temporary"]
    placed_parameters = kwargs["temporary"][0]
    assert isinstance(placed_parameters, Mapping)
    for parameter in placed_parameters.values():
        assert parameter.devices() == set(self.devices)
        missing = resident_bytes_by_device(
            live=measure_buffer_footprint(tree=parameter),
            arguments=self._snapshot(
                live_footprint=kwargs["live_footprint"],
                temporary=kwargs["temporary"],
            ),
            devices=self.devices,
        )
        assert not any(missing.values())
    for previous in produced:
        missing = resident_bytes_by_device(
            live=measure_buffer_footprint(tree=previous),
            arguments=self._snapshot(
                live_footprint=kwargs["live_footprint"],
                temporary=kwargs["temporary"],
            ),
            devices=self.devices,
        )
        assert not any(missing.values())
    result = original(self, **kwargs)
    assert result.sharding == kwargs["required"]
    assert result.devices() == kwargs["required"].device_set
    produced.append(result)
    return result


@pytest.mark.parametrize("order", [(3, 1), (2, 3, 1)])
def test_normal_stages_preserve_selected_mesh_and_cumulative_ownership(
    *, monkeypatch: pytest.MonkeyPatch, order: tuple[int, ...]
) -> None:
    """Replicated scalars and support keep ordered devices and caller data."""
    devices = tuple(jax.devices()[index] for index in order)
    required = jax.NamedSharding(
        jax.make_mesh((len(devices),), ("support",), devices=devices), jax.P()
    )
    dtype = np.float64 if jax.config.x64_enabled else np.float32
    parameters = frozendict(
        {
            name: jax.device_put(np.asarray(value, dtype=dtype), jax.devices()[0])
            for name, value in (("mu", 2.0), ("sigma", 1.0), ("n_std", 2.0))
        }
    )
    owner = ProcessGridOwner(
        live=parameters,
        devices=devices,
        budget_bytes=2**20,
        operations=ProfiledSimulationOperations(),
    )
    produced: list[ValueND] = []
    monkeypatch.setattr(
        process_grids.SimulationProcessGrids,
        "_produce",
        partialmethod(
            _observe_selected_stages,
            original=process_grids.SimulationProcessGrids._produce,
            produced=produced,
        ),
    )
    grid = owner(
        spec=NormalIIDProcess(n_points=5, gauss_hermite=False),
        parameters=parameters,
        required=required,
    )
    assert len(produced) == 5
    np.testing.assert_array_equal(grid, [0.0, 1.0, 2.0, 3.0, 4.0])
    assert grid.dtype == np.dtype(dtype)
    assert isinstance(grid.sharding, jax.NamedSharding)
    assert tuple(grid.sharding.mesh.devices.flat) == devices
    for shard in grid.addressable_shards:
        np.testing.assert_array_equal(shard.data, [0.0, 1.0, 2.0, 3.0, 4.0])
    for name, value in (("mu", 2.0), ("sigma", 1.0), ("n_std", 2.0)):
        assert parameters[name].devices() == {jax.devices()[0]}
        np.testing.assert_array_equal(parameters[name], value)
