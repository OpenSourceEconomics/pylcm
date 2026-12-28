"""A solve places every regime on a submesh of the visible devices.

Runs on a four-CPU-device topology pinned at import; the file skips wholesale
in a process whose backend is already initialized, so it runs in its own
process. Placement is a partition of the solve, never a change to it: the
values two placements of one model publish name the same real numbers, and a
simulation reads them off the canonical layout either way.
"""

import dataclasses
import functools
import logging
import subprocess
import sys
import weakref
from collections.abc import Callable, Hashable, Mapping
from fractions import Fraction
from pathlib import Path
from typing import NoReturn, NotRequired, Protocol, Unpack, cast

import jax
import numpy as np
import pandas as pd
import pytest
from jax import numpy as jnp
from numpy.typing import ArrayLike
from typing_extensions import TypedDict

import _lcm.simulation.simulate as simulation
import lcm.model as model_module
from _lcm.execution import placement, scheduler, workspace_planning
from _lcm.execution import value_transfer as transfers_module
from _lcm.execution.core_program import (
    CoreArguments,
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    ResolvedCoreProgram,
    ValueRead,
)
from _lcm.execution.eager_core import make_eager_core
from _lcm.execution.footprint import (
    ResidentInventory,
    concrete_device_bytes,
)
from _lcm.execution.output_layout import (
    VALUE,
    assert_output_layout,
    resolve_output_layout,
)
from _lcm.execution.runtime_sharding import runtime_shardings_match
from _lcm.execution.scheduler import (
    BufferRegistry,
    PeriodTransferCache,
    TransferCommit,
    shares_a_buffer,
)
from _lcm.execution.value_transfer import (
    MaterializedTransferObserver,
    ResolvedValueTransfer,
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueConsumerAddress,
    ValueInputChannel,
    ValueTransferKind,
)
from _lcm.execution.workspace_planning import compiler_peak_bytes, plan_workspace
from _lcm.grids import categorical
from _lcm.regime_building import processing
from _lcm.simulation import entry_allocations, process_grids
from _lcm.simulation.entry_allocations import SimulationEntryAllocations
from _lcm.simulation.initial_conditions import build_initial_states
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.process_grids import SimulationProcessGrids
from _lcm.simulation.program_types import SimulationPrograms
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    measure_buffer_footprint,
    resident_bytes_by_device,
)
from _lcm.solution import backward_induction
from _lcm.solution.artifacts import OwnedSolutionView
from _lcm.solution.solve_inputs import SolveInputMappings
from _lcm.solution.v_topology import _get_regime_V_shapes_and_shardings
from _lcm.typing import ArgumentTree, PytreeValue, RegimeName
from _lcm.utils.logging import LogLevel
from _lcm.zero_safe import Arithmetic
from lcm import (
    ByAge,
    DeterministicTransition,
    Gate,
    MemberRoute,
    ProjectedRegimeValue,
    StochasticTransition,
    Transition,
    fixed_transition,
)
from lcm.ages import AgeGrid
from lcm.exceptions import ExecutionPlanningError
from lcm.execution import ExecutionConfig
from lcm.grids import DiscreteGrid, IrregSpacedGrid, LinSpacedGrid
from lcm.model import Model
from lcm.persistence import PeriodCapture, load_solution
from lcm.regime import Regime as UserRegime
from lcm.solver_api import ContinuationReader, SolutionResult
from lcm.solvers import GridSearch, Solver
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteState,
    Float1D,
    FloatND,
    ScalarFloat,
    ScalarInt,
    UserParams,
    ValueND,
)
from tests.conftest import (
    DECIMAL_PRECISION,
    INVARIANCE_EPS_MULTIPLE,
    AttachResolvedOutputLayoutKwargs,
    ResidentInventoryKwargs,
    assert_agrees_to_ulp,
)
from tests.execution.test_eager_core import eager_program, internal_eager_program
from tests.simulation._profile_comparison import (
    assert_same_bytes,
    assert_values_agree,
)


class _ResolveArguments(TypedDict, closed=True):
    all_programs: frozendict[
        backward_induction._CoreTriple, backward_induction.CoreProgram
    ]
    regimes: frozendict[backward_induction.RegimeName, backward_induction.Regime]
    program_fingerprint: str
    flat_params: backward_induction.FlatParams
    solve_parameter_views: NotRequired[
        frozendict[backward_induction.RegimeName, backward_induction.FlatParams]
    ]
    ages: backward_induction.TimeAxis
    next_regime_to_V_arr: frozendict[
        backward_induction.RegimeName, backward_induction.FloatND
    ]
    next_regime_to_continuation: frozendict[
        backward_induction.RegimeName, backward_induction.ContinuationPayload
    ]
    next_edge_to_V_arr: frozendict[
        backward_induction._EdgeKey, backward_induction.FloatND
    ]
    budget_bytes: int | None
    execution_widths: backward_induction.ResolvedExecution
    enable_jit: bool
    continuous_sharded_state: NotRequired[backward_induction.StateName | None]
    donate_buffers: NotRequired[bool]
    persistable_artifact_refs: frozenset[backward_induction.ArtifactRef]
    process_grid_resolver: NotRequired[backward_induction.ProcessGridResolver | None]
    structural_blueprints: NotRequired[
        backward_induction.StructuralBlueprintCache[
            backward_induction._StructuralBlueprint
        ]
        | None
    ]
    base_state_action_spaces: NotRequired[
        frozendict[backward_induction.RegimeName, backward_induction.StateActionSpace]
        | None
    ]
    logger: NotRequired[logging.Logger | None]


type _ResolveArgumentsResult = tuple[
    frozendict[backward_induction._CoreTriple, backward_induction.ResolvedOutputLayout],
    frozendict[backward_induction._CoreCandidate, Hashable],
    frozendict[
        backward_induction._CoreCandidate, backward_induction.ResolvedCoreProgram
    ],
    frozendict[
        backward_induction._CoreCandidate,
        frozendict[
            backward_induction.ReferenceName, backward_induction.ShapeDtypePytree
        ],
    ],
    backward_induction.PlannedInputLiveness[
        backward_induction._InputDispatch, backward_induction.ValueArtifactAddress
    ],
    frozendict[
        backward_induction._CoreCandidate,
        tuple[backward_induction.ResolvedDonation, ...],
    ],
    frozendict[
        backward_induction._CoreTriple, backward_induction._ProgramExecutionMetadata
    ],
    backward_induction._LazyCandidateFrontier,
]


class _KernelArguments(TypedDict, closed=True):
    regime: backward_induction.Regime
    regime_name: backward_induction.RegimeName
    period: int
    compiled_cores: frozendict[str, backward_induction.PlannedCore]
    capture_target: backward_induction.PeriodCaptureTarget | None
    state_action_space: backward_induction.StateActionSpace
    flat_params: backward_induction.FlatParams
    ages: backward_induction.TimeAxis
    next_regime_to_V_arr: frozendict[
        backward_induction.RegimeName, backward_induction.FloatND
    ]
    next_regime_to_continuation: frozendict[
        backward_induction.RegimeName, backward_induction.ContinuationPayload
    ]
    logger: logging.Logger
    next_edge_to_V_arr: frozendict[
        backward_induction._EdgeKey, backward_induction.FloatND
    ]
    period_solution: frozendict[
        backward_induction.RegimeName, backward_induction.FloatND
    ]
    retain_replay: bool
    selected_artifact_keys: frozenset[backward_induction.ArtifactKey]
    period_capture: NotRequired[backward_induction.CaptureContext | None]
    captured_admission: NotRequired[frozendict[str, frozendict[str, int | None]]]


type _KernelArgumentsResult = backward_induction.KernelOutput


class _SolveArguments(TypedDict, closed=True):
    flat_params: model_module.FlatParams
    params: model_module.UserParams
    log: logging.Logger
    retention: model_module.ResultRetention
    max_compilation_workers: int | None
    log_path: str | model_module.Path | None
    log_keep_n_latest: int
    retained_input_arrays: NotRequired[model_module._RetainedInputArrays]
    process_grid_resolver: NotRequired[model_module.ProcessGridResolver | None]
    call_id: NotRequired[model_module.CallId | None]
    period_capture: NotRequired[model_module.CaptureContext | None]


class _SolvePlacementArguments(TypedDict, closed=True):
    flat_params: entry_allocations.FlatParams
    regimes: Mapping[entry_allocations.RegimeName, entry_allocations.Regime]


class _ProcessArguments(TypedDict, closed=True):
    spec: process_grids._ContinuousStochasticProcess
    parameters: Mapping[str, process_grids.ScalarFloat]
    required: jax.sharding.Sharding
    live_footprint: Callable[[], DeviceBufferFootprint]
    temporary: tuple[process_grids._TemporaryRoot, ...]


class _WaveArguments(TypedDict, closed=True):
    nodes: tuple[scheduler.ScheduledNode, ...]
    device_sets: frozendict[scheduler.RegimeName, frozenset[int]]


class _PeakArguments[Compiled](TypedDict, closed=True):
    compiled: Compiled
    widths: frozendict[str, int]


class _DevicePutArguments(TypedDict, closed=True):
    src: NotRequired[jax.Device | jax.sharding.Sharding | None]
    donate: NotRequired[bool]
    may_alias: NotRequired[bool | None]


class _WavePlanner(Protocol):
    def __call__(
        self, **kwargs: Unpack[_WaveArguments]
    ) -> tuple[tuple[scheduler.DispatchUnit, ...], ...]: ...


class _SolveOriginal(Protocol):
    def __call__(
        self, model: Model, **kwargs: Unpack[_SolveArguments]
    ) -> SolutionResult: ...


class _SolvePlacementOriginal(Protocol):
    def __call__(
        self,
        allocations: SimulationEntryAllocations,
        **kwargs: Unpack[_SolvePlacementArguments],
    ) -> tuple[entry_allocations.FlatParams, SimulationEntryAllocations]: ...


class _ProcessOriginal(Protocol):
    def __call__(
        self, grids: SimulationProcessGrids, **kwargs: Unpack[_ProcessArguments]
    ) -> Float1D: ...


# Run these tests on a four-CPU-device topology. The pin only applies in a
# process whose JAX backends are not yet initialized; otherwise the tests skip.
# The device-count update is attempted FIRST because it is the one that raises
# after initialization, which keeps the pin atomic.
try:
    jax.config.update("jax_num_cpu_devices", 4)
    jax.config.update("jax_platform_name", "cpu")
    _PYTEST_PARALLEL = False
except RuntimeError:
    _PYTEST_PARALLEL = True

_skip_pytest_parallel = pytest.mark.skipif(
    _PYTEST_PARALLEL, reason="Can't set num cpus in pytest paralellel"
)


@_skip_pytest_parallel
@pytest.mark.parametrize("partitioned", [False, True])
def test_eager_internal_input_preserves_its_ordered_producer_layout(
    *, monkeypatch: pytest.MonkeyPatch, partitioned: bool
) -> None:
    """A layout-free internal template never turns a producer shard into a replica."""
    devices = (jax.devices()[3], jax.devices()[1])
    mesh = jax.sharding.Mesh(np.array(devices), ("state",))
    target = jax.NamedSharding(
        mesh,
        jax.sharding.PartitionSpec("state")
        if partitioned
        else jax.sharding.PartitionSpec(),
    )
    source = jax.device_put(np.arange(8, dtype=np.int32), target)
    original_put = jax.device_put
    destinations: list[tuple[jax.Device, ...]] = []

    # keyword-only-exempt: library-callback=jax.device_put
    def record_put[Tree](
        value: Tree,
        device: jax.Device | jax.sharding.Sharding | None = None,
        **kwargs: Unpack[_DevicePutArguments],
    ) -> Tree:
        assert isinstance(device, jax.sharding.Sharding)
        destinations.append(tuple(device.device_set))
        return original_put(value, device, **kwargs)

    adapter = make_eager_core(
        program=internal_eager_program(function=lambda produced: produced),
        internal_input_templates=frozendict(
            {"produced": jax.ShapeDtypeStruct((8,), np.int32)}
        ),
        execution_sharding=target,
    )
    with monkeypatch.context() as probe:
        probe.setattr(jax, "device_put", record_put)
        output = adapter(produced=source)
    assert isinstance(output, jax.Array)
    assert runtime_shardings_match(actual=output.sharding, expected=target, ndim=1)
    assert isinstance(output.sharding, jax.NamedSharding)
    assert tuple(output.sharding.mesh.devices.flat) == devices
    assert all(set(destination) == set(devices) for destination in destinations)
    assert len(destinations) <= 1
    np.testing.assert_array_equal(output, np.arange(8))
    np.testing.assert_array_equal(source, np.arange(8))
    assert not source.is_deleted()


_PARAMS = {"discount_factor": 0.95}


@pytest.mark.parametrize("persistent_compilation_cache", [False], indirect=True)
@_skip_pytest_parallel
def test_public_replay_uploads_saved_values_directly_to_the_recorded_device(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    persistent_compilation_cache: bool,
) -> None:
    """Restoring a capture never stages its value arrays on an excluded device."""
    assert persistent_compilation_cache is False
    model = _make_three_type_model(distributed=False, devices=(1,))
    fresh = _make_three_type_model(distributed=False, devices=(1,))
    identity = {"model": "three-type-device-placement"}
    result = model.solve(
        params=_PARAMS,
        log_level="off",
        period_capture=PeriodCapture(
            directory=tmp_path,
            steps=(("working", 0),),
            source_identity=identity,
        ),
    )
    original_put = jax.device_put
    uploaded_devices: list[set[jax.Device]] = []

    # keyword-only-exempt: library-callback=jax.device_put
    def record_put[Tree](
        value: Tree,
        device: jax.Device | jax.sharding.Sharding | None = None,
        **kwargs: Unpack[_DevicePutArguments],
    ) -> Tree:
        uploaded = original_put(value, device, **kwargs)
        # Each persisted value has three types and twelve wealth points. Grid
        # construction has smaller leaves; retain the real transfer in every case.
        if isinstance(value, np.ndarray) and value.size == 36:
            assert isinstance(uploaded, jax.Array)
            uploaded_devices.append(uploaded.devices())
        return uploaded

    with monkeypatch.context() as probe:
        probe.setattr(jax, "device_put", record_put)
        replay = fresh.replay_period(
            directory=tmp_path / "working@0",
            params=_PARAMS,
            source_identity=identity,
        )
    assert uploaded_devices
    assert all(devices == {jax.devices()[1]} for devices in uploaded_devices)
    assert replay.reference_matches is True
    assert replay.optimized_hlo_matches is True
    np.testing.assert_array_equal(
        np.asarray(replay.value).view(np.uint8),
        np.asarray(result.values[0]["working"]).view(np.uint8),
    )


def _ordered_eager_sharding(*, explicit: bool = False) -> jax.NamedSharding:
    """Build an actual ordered submesh, bypassing model device-set sorting."""
    mesh = jax.sharding.Mesh(
        np.asarray([jax.devices()[i] for i in (3, 1, 2)]),
        ("kind",),
        axis_types=(
            jax.sharding.AxisType.Explicit if explicit else jax.sharding.AxisType.Auto,
        ),
    )
    return jax.NamedSharding(mesh, jax.P("kind", None))


@_skip_pytest_parallel
@pytest.mark.parametrize("operand", ["uncommitted", "committed"])
@pytest.mark.parametrize("constant", [False, True])
def test_eager_ordered_mesh_preserves_owners_and_outputs_at_birth(
    *, operand: str, constant: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = _ordered_eager_sharding()
    source = jnp.arange(6, dtype=jnp.float32).reshape(3, 2)
    if operand == "committed":
        source = jax.device_put(source, expected)
    before = np.asarray(source).copy()
    fixed = jnp.asarray(2.0)
    observed: list[PytreeValue] = []
    body_finished = False
    original_put = jax.device_put

    def recording[**P, Result](callback: Callable[P, Result]) -> Callable[P, Result]:
        def observed_put(*args: P.args, **kwargs: P.kwargs) -> Result:
            assert not body_finished, (
                "eager adapter repaired an already produced output"
            )
            return callback(*args, **kwargs)

        return observed_put

    observed_put = recording(original_put)

    def body(*, value: jax.Array, offset: jax.Array) -> PytreeValue:
        nonlocal body_finished
        assert offset is fixed
        result = (
            jax.vmap(lambda _row: jnp.full((2,), 7.0))(value)
            if constant
            else value + offset
        )
        tree = frozendict({"payload": (result, None)})
        observed.append(tree)
        body_finished = True
        return tree

    function = functools.partial(body, offset=fixed)
    arguments: dict[str, ArgumentTree] = {
        "value": jax.ShapeDtypeStruct(source.shape, source.dtype, sharding=expected)
    }
    adapter = make_eager_core(
        program=eager_program(function=function, arguments=arguments),
        execution_sharding=expected,
    )
    with monkeypatch.context() as scoped:
        scoped.setattr(jax, "device_put", observed_put)
        result = adapter(value=source)
    assert result is observed[0]
    value = cast("dict[str, tuple[jax.Array, None]]", result)["payload"][0]
    assert isinstance(value.sharding, jax.NamedSharding)
    assert tuple(value.sharding.mesh.devices.flat) == tuple(
        jax.devices()[i] for i in (3, 1, 2)
    )
    assert value.sharding.mesh.devices.shape == (3,)
    assert value.sharding.mesh.axis_names == ("kind",)
    assert value.sharding.memory_kind == expected.memory_kind
    assert value.sharding.devices_indices_map(
        value.shape
    ) == expected.devices_indices_map((3, 2))
    assert {shard.data.shape for shard in value.addressable_shards} == {(1, 2)}
    assert jax.devices()[0] not in value.devices()
    np.testing.assert_array_equal(
        value, np.full((3, 2), 7.0) if constant else before + 2
    )
    np.testing.assert_array_equal(source, before)
    np.testing.assert_array_equal(fixed, np.asarray(2.0))
    assert not source.is_deleted()


@_skip_pytest_parallel
def test_eager_committed_operand_is_not_silently_moved() -> None:
    expected = _ordered_eager_sharding()
    source = jax.device_put(jnp.ones((3, 2)), jax.devices()[0])

    def forbidden(*, value: ArgumentTree) -> NoReturn:
        pytest.fail(f"a misplaced committed operand reached the body: {value!r}")

    adapter = make_eager_core(
        program=eager_program(
            function=forbidden,
            arguments={
                "value": jax.ShapeDtypeStruct(
                    source.shape, source.dtype, sharding=expected
                )
            },
        ),
        execution_sharding=expected,
    )
    with pytest.raises(ExecutionPlanningError, match="committed eager operand"):
        adapter(value=source)
    assert source.devices() == {jax.devices()[0]}
    np.testing.assert_array_equal(source, np.ones((3, 2)))


@_skip_pytest_parallel
def test_eager_nested_aliases_and_context_restoration() -> None:
    expected = _ordered_eager_sharding()
    source = jnp.arange(6, dtype=jnp.float32).reshape(3, 2)
    original = frozendict({"second": source, "first": (source, None)})
    descriptor = jax.ShapeDtypeStruct(source.shape, source.dtype, sharding=expected)
    descriptors = frozendict({"second": descriptor, "first": (descriptor, None)})
    outside_mesh = jax.get_mesh()
    outside_device = jax.config.jax_default_device

    def body(
        *, values: Mapping[str, jax.Array | tuple[jax.Array, None]]
    ) -> PytreeValue:
        assert type(values) is frozendict
        assert values.keys() == original.keys()
        assert jax.tree.structure(values) == jax.tree.structure(original)
        second, first = values["second"], values["first"]
        assert isinstance(second, jax.Array)
        assert isinstance(first, tuple)
        assert shares_a_buffer(first=second, second=first[0])
        assert tuple(jax.get_mesh().devices.flat) == tuple(expected.mesh.devices.flat)
        assert jax.config.jax_default_device == jax.devices()[3]
        raise RuntimeError("body failure after observing placed aliases")

    adapter = make_eager_core(
        program=eager_program(function=body, arguments={"values": descriptors}),
        execution_sharding=expected,
    )
    with pytest.raises(
        RuntimeError, match="body failure after observing placed aliases"
    ):
        adapter(values=original)
    assert original["second"] is original["first"][0]
    assert jax.get_mesh() == outside_mesh
    assert jax.config.jax_default_device == outside_device
    np.testing.assert_array_equal(source, np.arange(6).reshape(3, 2))


@_skip_pytest_parallel
def test_eager_repeated_original_keeps_distinct_declared_layouts() -> None:
    sharded = _ordered_eager_sharding()
    replicated = jax.NamedSharding(sharded.mesh, jax.P())
    source = jnp.arange(6, dtype=jnp.float32).reshape(3, 2)

    def body(*, partitioned: jax.Array, whole: jax.Array) -> PytreeValue:
        assert partitioned is not whole
        assert partitioned.sharding.devices_indices_map(
            source.shape
        ) == sharded.devices_indices_map(source.shape)
        assert whole.sharding.devices_indices_map(
            source.shape
        ) == replicated.devices_indices_map(source.shape)
        np.testing.assert_array_equal(partitioned, source)
        np.testing.assert_array_equal(whole, source)
        return partitioned, whole

    adapter = make_eager_core(
        program=eager_program(
            function=body,
            arguments={
                "partitioned": jax.ShapeDtypeStruct(
                    source.shape, source.dtype, sharding=sharded
                ),
                "whole": jax.ShapeDtypeStruct(
                    source.shape, source.dtype, sharding=replicated
                ),
            },
        ),
        execution_sharding=sharded,
    )
    adapter(partitioned=source, whole=source)
    np.testing.assert_array_equal(source, np.arange(6).reshape(3, 2))


@_skip_pytest_parallel
@pytest.mark.parametrize(
    "difference",
    [
        "wrong_device",
        "reordered",
        "replicated",
        "axis_names",
        "mesh_shape",
        "memory_kind",
    ],
)
def test_physical_layout_guard_rejects_actual_placement_changes(
    *, difference: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = _ordered_eager_sharding()
    actual = jax.NamedSharding(expected.mesh, jax.P("kind"))
    assert runtime_shardings_match(actual=actual, expected=expected, ndim=2)
    if difference == "wrong_device":
        actual = jax.NamedSharding(
            jax.sharding.Mesh(np.asarray(jax.devices()[:3]), ("kind",)), jax.P("kind")
        )
    elif difference == "reordered":
        actual = jax.NamedSharding(
            jax.sharding.Mesh(
                np.asarray([jax.devices()[i] for i in (1, 3, 2)]), ("kind",)
            ),
            jax.P("kind"),
        )
    elif difference == "replicated":
        actual = jax.NamedSharding(expected.mesh, jax.P())
    elif difference == "axis_names":
        actual = jax.NamedSharding(
            jax.sharding.Mesh(expected.mesh.devices, ("other",)), jax.P("other")
        )
    elif difference == "mesh_shape":
        expected = jax.NamedSharding(
            jax.sharding.Mesh(np.asarray(jax.devices()).reshape(2, 2), ("a", "b")),
            jax.P(),
        )
        actual = jax.NamedSharding(
            jax.sharding.Mesh(np.asarray(jax.devices()).reshape(4, 1), ("a", "b")),
            jax.P(),
        )
        assert actual.is_equivalent_to(expected, 2)
    else:
        # CPU metadata mutation: this backend need not expose a second memory kind.
        monkeypatch.setattr(
            jax.NamedSharding,
            "memory_kind",
            property(lambda self: "pinned_host" if self is actual else "device"),
        )
    assert not runtime_shardings_match(actual=actual, expected=expected, ndim=2)


@_skip_pytest_parallel
def test_equivalent_eager_output_flows_through_declared_transfer_unchanged() -> None:
    planned = _ordered_eager_sharding()
    template = jax.device_put(jnp.arange(6, dtype=jnp.float32).reshape(3, 2), planned)
    layout = resolve_output_layout(
        core_key="main",
        value_template=template,
        state_order=("kind", "wealth"),
        output_roles=VALUE,
    )
    actual_sharding = jax.NamedSharding(
        _ordered_eager_sharding(explicit=True).mesh, jax.P("kind")
    )
    output = jax.device_put(template, actual_sharding)
    transfer = transfers_module.resolve_value_transfer(
        target=ValueArtifactAddress(
            kind=ValueArtifactKind.REGIME_VALUE, period=1, regime="working"
        ),
        source=ValueConsumerAddress(
            source_period=0,
            source_regime="working",
            core_key="main",
            channel=ValueInputChannel.NEXT_REGIME_VALUE,
            path=("working",),
        ),
        kind=ValueTransferKind.ALIGNED_LOCAL,
        stored_template=template,
        source_sharding=planned,
    )
    original_key = transfer.specialization_key
    assert_output_layout(output=output, layout=layout)
    assert (
        transfers_module.apply_value_transfer(value=output, transfer=transfer) is output
    )
    assert transfer.specialization_key == original_key
    assert transfer.stored_sharding == planned
    assert transfer.source_sharding == planned
    wrong = jax.device_put(template, jax.NamedSharding(planned.mesh, jax.P()))
    with pytest.raises(AssertionError, match="output sharding"):
        assert_output_layout(output=wrong, layout=layout)
    with pytest.raises(ValueError, match="sharding"):
        transfers_module.apply_value_transfer(value=wrong, transfer=transfer)
    np.testing.assert_array_equal(output, template)


@categorical(ordered=False)
class _ThreeTypeRegimeId:
    """Regime vocabulary of the three-valued-type model."""

    working: ScalarInt
    retired: ScalarInt


@categorical(ordered=True)
class _Type:
    """A three-valued preference type; its extent is the mesh size."""

    low: ScalarInt
    mid: ScalarInt
    high: ScalarInt


def _constant_retired_value(
    *, wealth: ContinuousState, type1: DiscreteState
) -> jax.Array:
    """Declare both state axes without reading either in the numerical body."""
    del wealth, type1
    return jnp.asarray(2.0)


def _three_type_working_utility(
    *, wealth: ContinuousState, consumption: ContinuousAction, type1: DiscreteState
) -> FloatND:
    return (jnp.log(consumption) + wealth * 0.001) * (type1 + 1)


def _spend_consumption(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _half_wealth_utility(*, wealth: ContinuousState) -> FloatND:
    return wealth * 0.5


def _next_three_type_regime(*, age: ScalarFloat) -> ScalarInt:
    return jnp.where(age >= 3, _ThreeTypeRegimeId.retired, _ThreeTypeRegimeId.working)


def _make_three_type_model(
    *,
    distributed: bool,
    sharded: tuple[str, ...] = (),
    devices: tuple[int, ...] | None = None,
    solver: Solver | None = None,
    budget_bytes: int | None = None,
    enable_jit: bool = True,
    constant_retired: bool = False,
    arithmetic: Arithmetic = "fast",
) -> Model:
    """A working regime over a three-valued type beside a single-device terminal one.

    The working regime starts at age 0 and names the terminal one in its support
    at every source age, so both are solved at every period between the first
    and the last and read nothing of each other within a period: on four devices
    the working regime runs on three and the terminal one on the fourth.
    `sharded` names the same axis through `ExecutionConfig`; either spelling
    places the regime the same way.
    `devices` restricts the model to a subset of the four.
    """
    working = UserRegime(
        solver=GridSearch() if solver is None else solver,
        functions={"utility": _three_type_working_utility},
        states={"wealth": LinSpacedGrid(start=1, stop=100, n_points=12)},
        state_transitions={"wealth": _spend_consumption},
        actions={"consumption": LinSpacedGrid(start=1, stop=50, n_points=10)},
    )
    retired = UserRegime(
        functions={
            "utility": (
                _constant_retired_value if constant_retired else _half_wealth_utility
            )
        },
        states={"wealth": LinSpacedGrid(start=1, stop=100, n_points=12)},
    )
    return Model(
        regimes={"working": working, "retired": retired},
        ages=AgeGrid(start=0, inclusive_stop=4, step="Y"),
        regime_id_class=_ThreeTypeRegimeId,
        enable_jit=enable_jit,
        states={"type1": DiscreteGrid(category_class=_Type)},
        state_transitions={"type1": fixed_transition("type1")},
        execution_config=ExecutionConfig(
            device_memory_bytes=budget_bytes,
            sharded_states=tuple(
                dict.fromkeys((*sharded, *(("type1",) if distributed else ())))
            ),
            devices=devices,
            arithmetic=arithmetic,
        ),
        initial_nodes={0: "working"},
        edges={
            "working": Transition(
                targets={"working": (0, 1, 2), "retired": (0, 1, 2, 3)},
                law=DeterministicTransition(func=_next_three_type_regime),
            )
        },
    )


@_skip_pytest_parallel
@pytest.mark.parametrize(
    ("budget_bytes", "enable_jit", "devices"),
    [
        (None, True, None),
        (128 * 1024 * 1024, True, None),
        (None, True, (3, 1, 2, 0)),
        (128 * 1024 * 1024, True, (3, 1, 2, 0)),
        (None, False, (0,)),
    ],
)
def test_solve_planning_keeps_descriptors_instead_of_transferred_buffers(
    *,
    monkeypatch: pytest.MonkeyPatch,
    budget_bytes: int | None,
    devices: tuple[int, ...] | None,
    enable_jit: bool,
) -> None:
    """All width candidates resolve before admission without copying real values."""
    model = _make_three_type_model(
        distributed=enable_jit,
        budget_bytes=budget_bytes,
        devices=devices,
        enable_jit=enable_jit,
    )
    original_resolve = backward_induction._resolve_output_layouts_and_lowering_keys
    original_transfer = transfers_module.apply_value_transfer
    original_peak = backward_induction.compiler_memory_reservation
    planning = False
    peak_calls: list[jax.stages.Compiled] = []
    planning_copies: list[tuple[weakref.ReferenceType[jax.Array], int]] = []
    runtime_copies: list[ResolvedValueTransfer] = []
    runtime_reads: list[ResolvedValueTransfer] = []
    candidate_counts: list[int] = []

    def observe_peak(
        **kwargs: Unpack[_PeakArguments[jax.stages.Compiled]],
    ) -> workspace_planning.CompilerMemoryReservation:
        peak_calls.append(kwargs["compiled"])
        return original_peak(**kwargs)

    def observe_transfer(
        *,
        value: ArgumentTree,
        transfer: ResolvedValueTransfer,
        on_materialized: MaterializedTransferObserver | None = None,
    ) -> ValueND:
        copied = original_transfer(
            value=value, transfer=transfer, on_materialized=on_materialized
        )
        if not planning:
            assert isinstance(value, jax.Array)
            runtime_reads.append(transfer)
        if transfer.kind is not ValueTransferKind.ALIGNED_LOCAL:
            assert isinstance(value, jax.Array)
            if planning:
                assert not shares_a_buffer(first=value, second=copied)
                assert copied.sharding == transfer.source_sharding
                planning_copies.append((weakref.ref(copied), copied.nbytes))
            else:
                runtime_copies.append(transfer)
        return copied

    def observe_planning(
        **kwargs: Unpack[_ResolveArguments],
    ) -> _ResolveArgumentsResult:
        nonlocal planning
        planning = True
        try:
            result = original_resolve(**kwargs)
        finally:
            planning = False
        programs = result[2]
        candidate_counts.append(len(programs))
        assert not peak_calls, "Compiler admission must follow candidate resolution."
        _assert_only_planning_descriptors(programs=programs, copies=planning_copies)
        return result

    monkeypatch.setattr(backward_induction, "compiler_memory_reservation", observe_peak)
    monkeypatch.setattr(transfers_module, "apply_value_transfer", observe_transfer)
    monkeypatch.setattr(
        backward_induction,
        "_resolve_output_layouts_and_lowering_keys",
        observe_planning,
    )

    solution = model.solve(params=_PARAMS, log_level="off")

    assert candidate_counts
    assert candidate_counts[0] > 1
    assert runtime_reads, "Real dispatch must still consume concrete value operands."
    if enable_jit:
        assert runtime_copies, "The compiled solve still needs cross-mesh value copies."
    for values in solution.values.values():
        if "retired" in values:
            expected = np.linspace(1.0, 100.0, 12) * 0.5
            assert_agrees_to_ulp(
                got=values["retired"], expected=expected[:, None], n_ulp=8
            )


def _assert_only_planning_descriptors[Key: Hashable](
    *,
    programs: Mapping[Key, ResolvedCoreProgram],
    copies: list[tuple[weakref.ReferenceType[jax.Array], int]],
) -> None:
    """Check the real pre-admission candidate tree and any copied buffers."""
    retained = {
        id(leaf)
        for program in programs.values()
        for leaf in jax.tree.leaves(program.arguments)
        if isinstance(leaf, jax.Array)
    }
    live = [(ref(), size) for ref, size in copies]
    assert all(array is not None and id(array) in retained for array, _ in live)
    assert not live, (
        f"Solve planning allocated and retained {len(live)} concrete copies "
        f"({sum(size for _, size in live)} global bytes) across "
        f"{len(programs)} candidates before width admission."
    )
    assert all(
        isinstance(leaf, jax.ShapeDtypeStruct)
        for program in programs.values()
        for leaf in jax.tree.leaves(program.arguments)
    )


@_skip_pytest_parallel
@pytest.mark.parametrize("devices", [None, (1, 2, 3)])
@pytest.mark.parametrize("constant_retired", [False, True])
def test_eager_solve_respects_planned_regime_layouts(
    *, devices: tuple[int, ...] | None, constant_retired: bool
) -> None:
    """Eager computations, including constant bodies, obey actual regime placement.

    Layouts are checked against the compiled solve of the same placement. Values
    are checked against the eager solve on the other device set: placement never
    changes eager arithmetic, so the two publish the same bytes. The compiled
    solve is no value reference here, because XLA contracts multiply-adds into
    fused ones that eager dispatch rounds twice, and this fixture amplifies that
    rounding: consumption above wealth reads the continuation value by linear
    extrapolation far below the wealth grid, and at the lowest wealth node the
    utility and the continuation cancel to near zero.
    """
    eager = _make_three_type_model(
        distributed=True,
        enable_jit=False,
        devices=devices,
        constant_retired=constant_retired,
    ).solve(params=_PARAMS, log_level="off")
    compiled = _make_three_type_model(
        distributed=True, devices=devices, constant_retired=constant_retired
    ).solve(params=_PARAMS, log_level="off")
    other_placement = _make_three_type_model(
        distributed=True,
        enable_jit=False,
        devices=(1, 2, 3) if devices is None else None,
        constant_retired=constant_retired,
    ).solve(params=_PARAMS, log_level="off")

    assert set(eager.values) == set(compiled.values)
    for period, values in eager.values.items():
        assert set(values) == set(compiled.values[period])
        for regime, value in values.items():
            expected = compiled.values[period][regime]
            assert value.shape == expected.shape
            assert value.dtype == expected.dtype
            assert value.sharding.is_equivalent_to(expected.sharding, value.ndim)
            assert value.sharding.memory_kind == expected.sharding.memory_kind
            assert value.sharding.devices_indices_map(value.shape) == (
                expected.sharding.devices_indices_map(expected.shape)
            )
            assert tuple(shard.data.shape for shard in value.addressable_shards) == (
                tuple(shard.data.shape for shard in expected.addressable_shards)
            )
            if devices is not None:
                assert value.devices() <= {jax.devices()[index] for index in devices}
                assert jax.devices()[0] not in value.devices()
            assert_same_bytes(
                got=np.asarray(value),
                expected=np.asarray(other_placement.values[period][regime]),
                err_msg=f"regime {regime!r}, period {period}",
            )


@_skip_pytest_parallel
def test_sharded_state_from_execution_config_places_the_regime_on_the_submesh() -> None:
    """Declaring a state in `sharded_states` places its regime's nodes on a submesh."""
    model = _make_three_type_model(distributed=False, sharded=("type1",))

    assert model._regimes["working"].solution.submesh_device_ids == (0, 1, 2)


@_skip_pytest_parallel
def test_sharded_state_from_execution_config_shards_the_value() -> None:
    """A state named in `sharded_states` carries the same device axis as the field."""
    solution = _make_three_type_model(distributed=False, sharded=("type1",)).solve(
        params=_PARAMS, log_level="off"
    )
    mesh = solution.values[0]["working"].sharding.mesh  # ty: ignore[missing-attribute]

    assert tuple(device.id for device in mesh.devices.flat) == (0, 1, 2)


@_skip_pytest_parallel
def test_execution_devices_reports_the_configured_device_ids() -> None:
    """`Model.execution_devices` names exactly the ids the configuration gave."""
    model = _make_three_type_model(distributed=False, devices=(2, 3))

    assert model.execution_devices == (2, 3)


@_skip_pytest_parallel
def test_the_planner_partitions_the_models_own_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The submesh planner is given the model's device count, not JAX's."""
    recorded: list[int] = []
    original = processing.plan_submesh_placement

    def _recording(
        *, requests: tuple[placement.PlacementRequest, ...], n_devices: int
    ) -> placement.SubmeshPlacement:
        recorded.append(n_devices)
        return original(requests=requests, n_devices=n_devices)

    monkeypatch.setattr(processing, "plan_submesh_placement", _recording)
    _make_three_type_model(distributed=False, devices=(2, 3))

    assert recorded == [2]


@_skip_pytest_parallel
def test_a_sharded_regime_is_placed_on_the_configured_device_ids() -> None:
    """The planner's block positions are read back as the model's own device ids."""
    model = _make_three_type_model(
        distributed=False, sharded=("type1",), devices=(1, 2, 3)
    )

    assert model._regimes["working"].solution.submesh_device_ids == (1, 2, 3)


@_skip_pytest_parallel
def test_a_model_restricted_to_two_devices_publishes_every_value_on_them() -> None:
    """Every value a solve publishes lives on a device the configuration named."""
    solution = _make_three_type_model(distributed=False, devices=(2, 3)).solve(
        params=_PARAMS, log_level="off"
    )

    published_device_ids = {
        device.id
        for by_regime in solution.values.values()
        for value in by_regime.values()
        for device in value.sharding.device_set
    }

    assert published_device_ids <= {2, 3}


@_skip_pytest_parallel
def test_the_regime_beside_a_sharded_one_stays_on_the_configured_devices() -> None:
    """A single-device regime of a restricted model keeps off the excluded devices."""
    solution = _make_three_type_model(
        distributed=False, sharded=("type1",), devices=(1, 2, 3)
    ).solve(params=_PARAMS, log_level="off")
    value = solution.values[1]["retired"]

    assert {device.id for device in value.sharding.device_set} <= {1, 2, 3}


@_skip_pytest_parallel
def test_seeded_agent_states_of_a_restricted_model_stay_on_its_devices() -> None:
    """Per-agent simulate arrays are seeded on a device the configuration named."""
    model = _make_three_type_model(distributed=False, devices=(2, 3))
    states_per_regime, _ = build_initial_states(
        initial_states=frozendict(
            {
                "wealth": jnp.full(4, 50.0),
                "type1": jnp.asarray([0, 1, 2, 0]),
            }
        ),
        regimes=model._regimes,
        device_ids=model.execution_devices,
    )

    seeded_device_ids = {
        device.id
        for regime_states in states_per_regime.values()
        for array in regime_states.values()
        for device in array.sharding.device_set
    }

    assert seeded_device_ids <= {2, 3}


@_skip_pytest_parallel
def test_a_three_valued_type_is_sharded_over_three_devices() -> None:
    """The working regime's value lives on a three-device mesh."""
    solution = _make_three_type_model(distributed=True).solve(
        params=_PARAMS, log_level="off"
    )
    value = solution.values[0]["working"]

    mesh = value.sharding.mesh  # ty: ignore[missing-attribute]

    assert tuple(device.id for device in mesh.devices.flat) == (0, 1, 2)


@_skip_pytest_parallel
def test_the_single_device_regime_takes_the_idle_device() -> None:
    """The terminal regime's value lives on the device the mesh leaves idle."""
    solution = _make_three_type_model(distributed=True).solve(
        params=_PARAMS, log_level="off"
    )
    value = solution.values[1]["retired"]

    assert value.sharding == jax.sharding.make_single_device_sharding(jax.devices()[3])


@_skip_pytest_parallel
@pytest.mark.parametrize("arithmetic", ["fast", "exact"])
@pytest.mark.parametrize("regime", ["working", "retired"])
def test_two_placements_of_one_model_publish_the_same_values(
    *, regime: RegimeName, arithmetic: Arithmetic
) -> None:
    """Placement partitions a solve without changing what it computes.

    Sharding the type axis over three devices and keeping the whole regime on
    one are the same arithmetic in a different partition, and XLA vectorizes
    each at its own width, so the two runs name the same real number rather
    than the same bit pattern. Under the fast arithmetic a value that is zero up to
    rounding can be a different tiny number, so the bound is relative to the
    largest value of the period.
    """
    placed = _make_three_type_model(distributed=True, arithmetic=arithmetic).solve(
        params=_PARAMS, log_level="off"
    )
    canonical = _make_three_type_model(distributed=False, arithmetic=arithmetic).solve(
        params=_PARAMS, log_level="off"
    )

    expected_roster = {0: {"working"}} | {
        period: {"working", "retired"} if period < 4 else {"retired"}
        for period in range(1, 5)
    }
    assert {period: set(values) for period, values in placed.values.items()} == (
        expected_roster
    )
    assert {period: set(values) for period, values in canonical.values.items()} == (
        expected_roster
    )
    for period, active in expected_roster.items():
        if regime not in active:
            continue
        got = np.asarray(placed.values[period][regime])
        expected = np.asarray(canonical.values[period][regime])
        err_msg = f"regime {regime!r}, period {period}"
        if arithmetic == "exact":
            assert_values_agree(got=got, expected=expected, n_ulp=8, err_msg=err_msg)
        else:
            np.testing.assert_allclose(
                got,
                expected,
                rtol=0,
                atol=8 * np.finfo(expected.dtype).eps * np.max(np.abs(expected)),
                err_msg=err_msg,
            )


@_skip_pytest_parallel
def test_independent_regimes_of_one_period_share_one_wave(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both regimes of a period are dispatched together in the period's first wave.

    Only the working regime is solved at the root period.
    """
    units_by_period: dict[int, int] = {}
    recorder = _WavePlanRecorder(
        planner=backward_induction.plan_period_waves, units_by_period=units_by_period
    )
    monkeypatch.setattr(backward_induction, "plan_period_waves", recorder)
    _make_three_type_model(distributed=True).solve(params=_PARAMS, log_level="off")

    assert units_by_period == {0: 1, 1: 2, 2: 2, 3: 2, 4: 1}


class _WavePlanRecorder:
    """Call the real wave planner and record each period's first wave width."""

    def __init__(
        self, *, planner: _WavePlanner, units_by_period: dict[int, int]
    ) -> None:
        """Keep the planner to delegate to and the mapping to record into."""
        self._planner = planner
        self._units_by_period = units_by_period

    def __call__(
        self, **kwargs: Unpack[_WaveArguments]
    ) -> tuple[tuple[scheduler.DispatchUnit, ...], ...]:
        """Plan the period's waves and record how many units the first one holds."""
        waves = self._planner(**kwargs)
        self._units_by_period[waves[0][0].period] = len(waves[0])
        return waves


@_skip_pytest_parallel
def test_a_model_with_one_regime_per_period_is_placed_on_device_zero() -> None:
    """Where nothing is co-active, a single-device regime keeps today's placement."""
    from tests.test_distributed import (  # noqa: PLC0415
        _make_correct_distributed_model,
    )

    solution = _make_correct_distributed_model(
        distributed=False, one_regime_per_period=True
    ).solve(params=_PARAMS, log_level="off")
    value = solution.values[5]["retirement"]

    assert value.sharding.device_set == {jax.devices()[0]}


@_skip_pytest_parallel
def test_simulating_a_submesh_placed_solution_uses_the_agent_devices() -> None:
    """Agents span four devices while the original three-device value survives."""
    model = _make_three_type_model(distributed=True)
    solution = model.solve(params=_PARAMS, log_level="off")
    view = solution._engine_view
    assert isinstance(view, OwnedSolutionView)
    original = view.values[0]["working"]
    original_values = np.asarray(original).copy()
    assert original.sharding.device_set == set(jax.devices()[:3])

    result = model.simulate(
        params=_PARAMS,
        initial_conditions={
            "wealth": jnp.array([10.0, 20.0, 30.0, 40.0]),
            "type1": jnp.array([0, 1, 2, 1]),
            "age": jnp.zeros(4),
            "regime_id": jnp.array([0, 0, 0, 0]),
        },
        solution=solution,
        log_level="off",
        seed=42,
    )
    assert result.n_agents == 4
    assert result.raw_results["working"][0].V_arr.sharding.device_set == (
        set(jax.devices())
    )
    np.testing.assert_array_equal(np.asarray(original), original_values)


@_skip_pytest_parallel
def test_simulating_co_active_single_device_regimes_matches_one_device(
    tmp_path: Path,
) -> None:
    """Values placed off device zero are brought back before simulation."""
    code = (
        "import jax; jax.config.update('jax_num_cpu_devices', 1); "
        "import sys; import numpy as np; "
        "from tests.test_distributed_placement import _simulate_two_single_regimes; "
        "np.save(sys.argv[1], _simulate_two_single_regimes())"
    )
    reference = tmp_path / "one-device.npy"
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code, str(reference)],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).parent.parent,
    )
    assert result.returncode == 0, result.stderr

    np.testing.assert_array_equal(_simulate_two_single_regimes(), np.load(reference))


def _simulate_two_single_regimes() -> np.ndarray:
    """Solve and simulate the two-regime out-of-tree model; return its wealth.

    Its `alive` and `dead` regimes are co-active in every period but the last,
    so on four devices `alive` sits on device 0 and `dead` on device 1.
    """
    from tests.test_solver_api_out_of_tree import (  # noqa: PLC0415
        WealthSolver,
        _two_regime_model,
    )

    model = _two_regime_model(solver=WealthSolver())
    result = model.simulate(
        params={"discount_factor": 1.0},
        initial_conditions={
            "wealth": jnp.array([1.0, 2.0, 3.0, 4.0]),
            "age": jnp.zeros(4),
            "regime_id": jnp.array([0, 0, 0, 0]),
        },
        log_level="off",
    )
    return np.asarray(result.to_dataframe()["wealth"])


@categorical(ordered=False)
class _TwoMeshRegimeId:
    """Regime vocabulary of the two-sharded-regime model."""

    alpha: ScalarInt
    beta: ScalarInt
    retired: ScalarInt


def _make_two_mesh_model() -> Model:
    """Two co-active regimes over one three-valued type beside a terminal one.

    Both sharded regimes are roots at the first age and take the same
    three-device block, and the terminal regime — which does not read the type —
    takes the device that block leaves idle. Each sharded regime therefore
    reads the terminal value across disjoint devices, into the one replicated
    layout their shared mesh defines.
    """

    def _utility(
        *, wealth: ContinuousState, consumption: ContinuousAction, type1: DiscreteState
    ) -> FloatND:
        return jnp.log(consumption) + wealth * 0.001 * (type1 + 1)

    def _worker() -> UserRegime:
        return UserRegime(
            functions={"utility": _utility},
            states={"wealth": LinSpacedGrid(start=1, stop=100, n_points=8)},
            state_transitions={"wealth": _spend_consumption},
            actions={"consumption": LinSpacedGrid(start=1, stop=50, n_points=6)},
        )

    return Model(
        regimes={
            "alpha": _worker(),
            "beta": _worker(),
            "retired": UserRegime(
                functions={"utility": _half_wealth_utility},
                states={"wealth": LinSpacedGrid(start=1, stop=100, n_points=8)},
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_TwoMeshRegimeId,
        states={"type1": DiscreteGrid(category_class=_Type)},
        execution_config=ExecutionConfig(sharded_states=("type1",)),
        state_transitions={"type1": fixed_transition("type1")},
        initial_nodes={0: ("alpha", "beta")},
        edges={"alpha": {"retired": (0, 1, 2)}, "beta": {"retired": (0, 1, 2)}},
    )


class _SharedCopyLog:
    """Registered shared-transfer copies and their liveness after every commit."""

    def __init__(self) -> None:
        """Start with no copy recorded and no commit observed."""
        self.copies: list[jax.Array] = []
        self.deleted_after_commit: list[bool] = []


def _record_shared_copy_lifetime(*, monkeypatch: pytest.MonkeyPatch) -> _SharedCopyLog:
    """Solve the two-mesh model, recording each registered copy's liveness.

    Every commit of a shared-transfer key appends whether the copy the period
    registered is already deleted, so the recorded sequence says exactly when
    the copy was freed relative to its declared consumers.
    """
    log = _SharedCopyLog()
    with_copy = PeriodTransferCache.with_copy
    with_committed_consumer = PeriodTransferCache.with_committed_consumer

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def recording_with_copy(
        self: PeriodTransferCache,
        *,
        transfer: ResolvedValueTransfer,
        array: jax.Array,
        stored: jax.Array,
    ) -> PeriodTransferCache:
        cache = with_copy(self, transfer=transfer, array=array, stored=stored)
        if not shares_a_buffer(first=array, second=stored):
            log.copies.append(array)
        return cache

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def recording_with_committed_consumer(
        self: PeriodTransferCache,
        *,
        key: tuple[Hashable, Hashable],
        pending_outputs: tuple[jax.Array, ...],
        registry: BufferRegistry,
    ) -> TransferCommit:
        commit = with_committed_consumer(
            self, key=key, pending_outputs=pending_outputs, registry=registry
        )
        if log.copies:
            log.deleted_after_commit.append(log.copies[-1].is_deleted())
        return commit

    monkeypatch.setattr(PeriodTransferCache, "with_copy", recording_with_copy)
    monkeypatch.setattr(
        PeriodTransferCache,
        "with_committed_consumer",
        recording_with_committed_consumer,
    )
    _make_two_mesh_model().solve(params=_PARAMS, log_level="off")
    return log


@_skip_pytest_parallel
def test_a_cross_device_regime_value_copy_is_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reading a value from off the reader's mesh makes a copy the engine owns."""
    log = _record_shared_copy_lifetime(monkeypatch=monkeypatch)

    assert log.copies


@_skip_pytest_parallel
def test_a_shared_copy_survives_its_first_consumers_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The copy stays alive while a second declared consumer has not committed."""
    log = _record_shared_copy_lifetime(monkeypatch=monkeypatch)

    assert log.deleted_after_commit[0] is False


@_skip_pytest_parallel
def test_a_shared_copy_is_deleted_after_its_last_consumers_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The copy is released once every declared consumer has committed."""
    log = _record_shared_copy_lifetime(monkeypatch=monkeypatch)

    assert log.deleted_after_commit[1] is True


@_skip_pytest_parallel
def test_two_co_active_sharded_regimes_take_the_same_block() -> None:
    """Blocks follow declaration order, so two equal meshes may overlap."""
    solution = _make_two_mesh_model().solve(params=_PARAMS, log_level="off")

    assert solution.values[0]["alpha"].sharding == solution.values[0]["beta"].sharding


@categorical(ordered=False)
class _TwoBlockRegimeId:
    """Regime vocabulary of the two-block model."""

    first: ScalarInt
    second: ScalarInt
    dead: ScalarInt


@categorical(ordered=True)
class _TwoValuedType:
    """A two-valued preference type; its extent is each block's mesh size."""

    low: ScalarInt
    high: ScalarInt


def _make_two_block_model(*, distributed: bool, exact_layout: bool = False) -> Model:
    """Two sharded regimes over a two-valued type; the first enters the second.

    Both regimes carry the type, so each takes a two-device block, and on four
    devices the blocks are disjoint. The first regime's continuation therefore
    reads the second regime's value from devices its own mesh does not hold.
    """

    def _utility(
        *, wealth: ContinuousState, consumption: ContinuousAction, type1: DiscreteState
    ) -> ScalarFloat:
        if exact_layout:
            return (wealth + consumption) * (type1 + 1)
        return (jnp.log(consumption) + wealth * 0.001) * (type1 + 1)

    def _next_wealth(
        *, wealth: ContinuousState, consumption: ContinuousAction
    ) -> ContinuousState:
        return wealth - consumption

    def _worker() -> UserRegime:
        return UserRegime(
            functions={"utility": _utility},
            states={
                "wealth": LinSpacedGrid(start=8, stop=72, n_points=9)
                if exact_layout
                else LinSpacedGrid(start=1, stop=100, n_points=10)
            },
            state_transitions={"wealth": _next_wealth},
            actions={
                "consumption": LinSpacedGrid(start=1, stop=9, n_points=9)
                if exact_layout
                else LinSpacedGrid(start=1, stop=50, n_points=10)
            },
        )

    def _dead_utility(*, wealth: ContinuousState, type1: DiscreteState) -> FloatND:
        return 0.0 * wealth * type1

    def _next_regime(*, age: ScalarFloat) -> ScalarInt:
        return jnp.where(age >= 3, _TwoBlockRegimeId.dead, _TwoBlockRegimeId.second)

    first = _worker()
    second = _worker()
    dead = UserRegime(
        functions={"utility": _dead_utility},
        states={
            "wealth": LinSpacedGrid(start=8, stop=72, n_points=9)
            if exact_layout
            else LinSpacedGrid(start=1, stop=100, n_points=10)
        },
    )
    return Model(
        regimes={"first": first, "second": second, "dead": dead},
        ages=AgeGrid(start=0, inclusive_stop=4, step="Y"),
        regime_id_class=_TwoBlockRegimeId,
        states={"type1": DiscreteGrid(category_class=_TwoValuedType)},
        state_transitions={"type1": fixed_transition("type1")},
        execution_config=ExecutionConfig(
            sharded_states=("type1",) if distributed else ()
        ),
        initial_nodes={0: "first"},
        edges={
            "first": {"first": 0, "second": (1, 2)},
            "second": Transition(
                targets={"second": (0, 1, 2), "dead": (0, 1, 2, 3)},
                law=DeterministicTransition(func=_next_regime),
            ),
        },
    )


def _get_exact_two_block_values() -> dict[int, np.ndarray]:
    """Solve the affine two-block problem with independent rational arithmetic.

    The terminal payoff is zero. For each type the dated value is affine in
    wealth; enumerate every consumption action with discount one-half. Integer
    grids, spacing eight and bounded dyadic coefficients keep intermediate
    interpolation arithmetic exactly representable at both suite precisions.
    Each value carries the trailing member axis of the regime's one member.
    """
    values = {period: np.empty((2, 9)) for period in range(4)}
    for type1 in range(2):
        slope = Fraction(0)
        intercept = Fraction(0)
        for period in reversed(range(4)):
            intercept = intercept / 2 + max(
                (type1 + 1 - slope / 2) * consumption for consumption in range(1, 10)
            )
            slope = type1 + 1 + slope / 2
            values[period][type1] = [
                float(slope * wealth + intercept) for wealth in range(8, 73, 8)
            ]
    return {period: value[..., None] for period, value in values.items()}


def _assert_exact_two_block_grids(*, model: Model) -> None:
    """Check the realized grids required by the rational two-block reference."""
    for name, internal in model._regimes.items():
        np.testing.assert_array_equal(
            internal.solution.grids["wealth"].to_jax(), np.arange(8, 73, 8)
        )
        if name != "dead":
            np.testing.assert_array_equal(
                internal.solution.grids["consumption"].to_jax(), np.arange(1, 10)
            )


def _assert_exact_two_block_values(
    *, values: Mapping[int, Mapping[RegimeName, ArrayLike]], regime: RegimeName
) -> None:
    """Check the type order and every stored cell against the rational solution."""
    periods = (0, 1) if regime == "first" else (2, 3)
    assert (
        tuple(sorted(period for period in values if regime in values[period]))
        == periods
    )
    expected = _get_exact_two_block_values()
    for period in periods:
        np.testing.assert_array_equal(values[period][regime], expected[period])


@pytest.mark.parametrize("regime", ["first", "second"])
@pytest.mark.parametrize("mutation", ["type", "copy", "value"])
def test_two_block_reference_rejects_misordered_copied_or_changed_values(
    *, regime: RegimeName, mutation: str
) -> None:
    """Wrong type order, wrong-period copies and adjacent values remain observable."""
    expected = _get_exact_two_block_values()
    values = {
        period: {"first" if period < 2 else "second": value.copy()}
        for period, value in expected.items()
    }
    _assert_exact_two_block_values(values=values, regime=regime)
    period = 0 if regime == "first" else 2
    if mutation == "copy":
        values[period][regime] = values[period + 1][regime].copy()
    elif mutation == "type":
        values[period][regime] = np.roll(values[period][regime], 1, axis=0)
    else:
        values[period][regime][0, 0] = np.nextafter(
            values[period][regime][0, 0], np.inf
        )
    with pytest.raises(AssertionError):
        _assert_exact_two_block_values(values=values, regime=regime)


@_skip_pytest_parallel
def test_a_value_read_across_disjoint_blocks_is_a_cross_mesh_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first block's regime reads the second block's value by cross-mesh copy."""
    captured: list[backward_induction.PlannedCore] = []
    original = backward_induction._attach_resolved_output_layout

    def capture(
        **kwargs: Unpack[AttachResolvedOutputLayoutKwargs],
    ) -> backward_induction.PlannedCore:
        core = original(**kwargs)
        captured.append(core)
        return core

    monkeypatch.setattr(backward_induction, "_attach_resolved_output_layout", capture)
    _make_two_block_model(distributed=True).solve(params=_PARAMS, log_level="off")
    kinds = {
        transfer.kind
        for core in captured
        for transfer in core.input_transfer_plan
        if transfer.target.regime == "second"
    }

    assert ValueTransferKind.CROSS_MESH_COPY in kinds


@_skip_pytest_parallel
@pytest.mark.parametrize("regime", ["first", "second"])
@pytest.mark.parametrize("exact_layout", [False, True], ids=["nonlinear", "exact"])
def test_a_two_block_solve_publishes_the_single_device_values(
    *, regime: RegimeName, exact_layout: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Independent solves agree at array scale and simulate the same choices.

    Actual copies preserve every byte.
    """
    copied_periods: set[int] = set()
    original_transfer = transfers_module.apply_value_transfer

    def observe_transfer(
        *,
        value: ArgumentTree,
        transfer: ResolvedValueTransfer,
        on_materialized: MaterializedTransferObserver | None = None,
    ) -> jax.Array:
        copied = original_transfer(
            value=value, transfer=transfer, on_materialized=on_materialized
        )
        if (
            transfer.kind is ValueTransferKind.CROSS_MESH_COPY
            and transfer.target.regime == "second"
            and transfer.source.source_regime == "first"
        ):
            assert isinstance(value, jax.Array)
            assert not transfer.selects
            assert not value.is_deleted()
            assert value.devices() == set(jax.devices()[2:4])
            assert copied.devices() == set(jax.devices()[:2])
            assert not shares_a_buffer(first=value, second=copied)
            assert_same_bytes(got=copied, expected=value)
            copied_periods.add(transfer.target.period)
        return copied

    models = tuple(
        _make_two_block_model(distributed=distributed, exact_layout=exact_layout)
        for distributed in (True, False)
    )
    if exact_layout:
        for model in models:
            _assert_exact_two_block_grids(model=model)
    params = {"discount_factor": 0.5} if exact_layout else _PARAMS
    with monkeypatch.context() as probe:
        probe.setattr(transfers_module, "apply_value_transfer", observe_transfer)
        placed = models[0].solve(params=params, log_level="off")
    assert copied_periods
    reference = models[1].solve(params=params, log_level="off")
    if exact_layout:
        _assert_exact_two_block_values(values=placed.values, regime=regime)
        _assert_exact_two_block_values(values=reference.values, regime=regime)

    last_period = max(placed.values)
    for period in placed.values:
        if regime in placed.values[period]:
            actual = np.asarray(placed.values[period][regime])
            expected = np.asarray(reference.values[period][regime])
            assert (actual.shape, actual.dtype) == (expected.shape, expected.dtype)
            if exact_layout:
                np.testing.assert_array_equal(actual, expected)
            else:
                # Two device layouts are two compiled programs; a last-bit
                # difference compounds backward, one allowance per period to go.
                assert_agrees_to_ulp(
                    got=actual,
                    expected=expected,
                    n_ulp=int(INVARIANCE_EPS_MULTIPLE) * (last_period - period),
                    operand_magnitude=float(
                        max(np.abs(actual).max(), np.abs(expected).max())
                    ),
                )

    initial_conditions = {
        "wealth": jnp.linspace(8.0, 72.0, 8),
        "type1": jnp.array([0, 1] * 4),
        "age": jnp.zeros(8),
        "regime_id": jnp.full(8, _TwoBlockRegimeId.first),
    }
    placed_panel, reference_panel = (
        model.simulate(
            params=params,
            initial_conditions=initial_conditions,
            solution=solution,
            log_level="off",
            seed=0,
        ).to_dataframe()
        for model, solution in zip(models, (placed, reference), strict=True)
    )
    pd.testing.assert_frame_equal(
        placed_panel.drop(columns="value"),
        reference_panel.drop(columns="value"),
        check_exact=True,
    )


def _nbegm_toy(*, distributed_kind: bool) -> Model:
    """The NB-EGM ride-along toy at its smallest grids.

    Its terminal `dead` regime does not read the ride-along type, so on four
    devices the sharded `alive` regime takes a two-device block and `dead` is
    placed on a device that block leaves free.
    """
    from tests.test_models import nbegm_ride_along_toy  # noqa: PLC0415

    return nbegm_ride_along_toy.build_model(
        variant="nbegm",
        n_periods=4,
        n_liquid=24,
        n_savings=32,
        distributed_kind=distributed_kind,
    )


def _nbegm_toy_params() -> UserParams:
    """The toy's parameters."""
    from tests.test_models import nbegm_ride_along_toy  # noqa: PLC0415

    return nbegm_ride_along_toy.build_params()


def _carry_template_devices(
    *, model: Model, regime_name: RegimeName
) -> set[jax.Device]:
    """Return every device one regime's continuation template leaves sit on."""
    template = model._regimes[regime_name].solution.continuation_template
    assert isinstance(template, ContinuationReader)
    return {
        device
        for leaf in template.leaves().values()
        for device in leaf.sharding.device_set
    }


@_skip_pytest_parallel
def test_the_terminal_egm_regime_beside_a_sharded_one_is_placed_off_device_zero() -> (
    None
):
    """The block the sharded regime takes leaves the terminal regime elsewhere."""
    model = _nbegm_toy(distributed_kind=True)

    assert model._regimes["dead"].solution.submesh_device_ids != (0,)


@_skip_pytest_parallel
def test_a_placed_single_device_regime_keeps_its_carry_template_on_its_device() -> None:
    """An EGM carry template lives on the devices its regime was placed on."""
    model = _nbegm_toy(distributed_kind=True)
    placed = set(model._regimes["dead"].solution.placed_devices())

    assert _carry_template_devices(model=model, regime_name="dead") == placed


@_skip_pytest_parallel
@pytest.mark.parametrize("regime", ["alive", "dead"])
def test_the_nbegm_toy_publishes_the_same_values_under_both_placements(
    *, regime: RegimeName, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Co-mapped NB-EGM keeps ordinary ownership and the same solved values."""
    params = _nbegm_toy_params()
    run = backward_induction._run_period_kernel
    nominations: list[tuple[str, ...]] = []

    def observe(**kwargs: Unpack[_KernelArguments]) -> _KernelArgumentsResult:
        if kwargs["regime_name"] == "alive":
            nominations.extend(
                core.donated_arguments for core in kwargs["compiled_cores"].values()
            )
        return run(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(backward_induction, "_run_period_kernel", observe)
        placed = _nbegm_toy(distributed_kind=True).solve(params=params, log_level="off")
    assert nominations
    assert not any(nominations)
    canonical = _nbegm_toy(distributed_kind=False).solve(params=params, log_level="off")

    for period in placed.values:
        if regime not in placed.values[period]:
            continue
        assert_values_agree(
            got=np.asarray(placed.values[period][regime]),
            expected=np.asarray(canonical.values[period][regime]),
            n_ulp=8,
            err_msg=f"regime {regime!r}, period {period}",
        )


@_skip_pytest_parallel
def test_simulation_topology_reads_a_proper_submesh_on_all_agent_devices() -> None:
    """The three-type value keeps its shape in a four-device replicated read."""
    model = _make_three_type_model(distributed=True)
    topologies = {
        phase: _get_regime_V_shapes_and_shardings(
            regimes=model._regimes,
            flat_params=model._process_params(params=_PARAMS),
            phase=phase,
        )
        for phase in ("solve", "simulate")
    }
    stored = topologies["solve"]["working"]
    read = topologies["simulate"]["working"]
    assert stored.shape == read.shape == (3, 12, 1)
    assert {device.id for device in stored.sharding.device_set} == {0, 1, 2}
    assert {device.id for device in read.sharding.device_set} == {0, 1, 2, 3}
    assert read.sharding.is_fully_replicated


def _shape_only_transfer_inputs(*, values: Mapping[str, jax.Array]) -> jax.Array:
    """Both runtime copies are pruned; only the declared shape affects output."""
    return jnp.arange(values["first"].size, dtype=values["first"].dtype)


@_skip_pytest_parallel
@pytest.mark.parametrize("shared", [False, True])
def test_pruned_transfer_destinations_remain_budgeted_before_dispatch(
    *, monkeypatch: pytest.MonkeyPatch, shared: bool
) -> None:
    """Device3 originals and distinct device2 copies survive compiler pruning."""
    payload = 1024 * 1024
    dtype = jnp.zeros(()).dtype
    stored = jax.sharding.make_single_device_sharding(jax.devices()[3])
    required = jax.sharding.make_single_device_sharding(jax.devices()[2])
    source = jax.device_put(np.full(payload // dtype.itemsize, -3, dtype=dtype), stored)
    lowering_value = jax.device_put(source, required)
    address = ValueArtifactAddress(
        kind=ValueArtifactKind.REGIME_VALUE, period=1, regime="done"
    )
    transfers = tuple(
        ResolvedValueTransfer(
            target=address,
            source=ValueConsumerAddress(
                source_period=0,
                source_regime="acting",
                core_key="main",
                channel=ValueInputChannel.NEXT_REGIME_VALUE,
                argument="values",
                path=(name,),
            ),
            kind=ValueTransferKind.COPY_TO_SOURCE_LAYOUT,
            stored_sharding=stored,
            source_sharding=required,
            expected_shape=source.shape,
            expected_dtype=source.dtype,
            reused_by_several_consumers=shared,
        )
        for name in ("first", "second")
    )
    program = ResolvedCoreProgram(
        name="main",
        function=_shape_only_transfer_inputs,
        arguments=frozendict(
            {"values": frozendict({"first": lowering_value, "second": lowering_value})}
        ),
        static_kwargs=frozendict({}),
        requirements=CoreExecutionRequirements(
            value_reads=tuple(
                ValueRead(target=address, source=transfer.source)
                for transfer in transfers
            )
        ),
        output_roles=VALUE,
        disposition=CoreExecutionDisposition.PLANNED,
        donation_candidates=(),
        tile_widths=frozendict({}),
        specialization_key=(),
        input_transfer_plan=transfers,
    )
    metadata = backward_induction._ProgramExecutionMetadata(
        requirements=program.requirements,
        disposition=program.disposition,
        scope=program.scope,
        input_transfer_plan=transfers,
    )
    copies = backward_induction._period_copy_reservations(
        period=0,
        metadata=frozendict({("acting", 0, "main"): metadata}),
    )
    inventory = ResidentInventory(
        device_ids=(2,),
        live=frozendict({}),
        peer_bytes=frozendict({2: 0}),
        declared_inputs=(),
        shared_copies=copies,
    )
    layout = resolve_output_layout(
        core_key="main",
        value_template=lowering_value,
        state_order=("wealth",),
        output_roles=VALUE,
    )
    triple = ("acting", 0, "main")
    candidate = (triple, frozendict({}))
    cache = backward_induction.ExecutableCache()
    backward_induction._lower_and_compile_wave(
        new_lowerings=(("transferred", candidate),),
        resolved_programs=frozendict({candidate: program}),
        all_layouts=frozendict({triple: layout}),
        internal_templates=frozendict({candidate: frozendict({})}),
        donations=frozendict({candidate: ()}),
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        n_triples_per_lowering=frozendict({"transferred": 1}),
        log_kernel_memory=False,
        n_workers=1,
        logger=logging.getLogger(__name__),
        cache=cache,
    )
    executable = cache.compiled["transferred"]
    assert all(
        value is None for value in executable.input_shardings[1]["values"].values()
    )
    peak = compiler_peak_bytes(compiled=executable, widths=frozendict({}))
    copy_count = 1 if shared else 2

    def resident(comp: jax.stages.Compiled) -> int:
        return backward_induction._candidate_resident_bytes(
            compiled=comp,
            program=program,
            internal_arguments=frozendict({}),
            inventory=inventory,
        )

    assert resident(executable) == copy_count * payload
    copies_made: list[jax.Array] = []
    apply = transfers_module.apply_value_transfer

    def observe(
        *,
        value: ArgumentTree,
        transfer: ResolvedValueTransfer,
        on_materialized: MaterializedTransferObserver | None = None,
    ) -> jax.Array:
        result = apply(value=value, transfer=transfer, on_materialized=on_materialized)
        copies_made.append(result)
        return result

    monkeypatch.setattr(transfers_module, "apply_value_transfer", observe)
    with pytest.raises(ExecutionPlanningError, match="No workspace-width candidate"):
        plan_workspace(
            axes=(),
            compile_candidate=lambda _widths: executable,
            budget_bytes=peak + copy_count * payload - 1,
            resident_bytes_for=resident,
        )
    assert copies_made == []
    generous = plan_workspace(
        axes=(),
        compile_candidate=lambda _widths: executable,
        budget_bytes=peak + copy_count * payload,
        resident_bytes_for=resident,
    )
    core = backward_induction._attach_resolved_output_layout(
        compiled=generous.compiled,
        layout=layout,
        tile_widths=frozendict(),
        input_transfer_plan=transfers,
        name="main",
    )
    if shared:
        # The solve loop makes the shared copy before the unit dispatches.
        prepared = backward_induction._prepare_shared_transfer_copies(
            cores=frozendict({"main": core}),
            program_order=("main",),
            cache=PeriodTransferCache(
                consumer_counts=frozendict({(address, required): 1}),
            ),
            inputs=SolveInputMappings(
                next_regime_to_V_arr=frozendict({"done": source}),
                next_regime_to_continuation=frozendict({}),
                next_edge_to_V_arr=frozendict({}),
            ),
            pending_work=None,
        )
        core = dataclasses.replace(core, shared_copies=prepared.shared_copies)
    output = core(values=frozendict({"first": source, "second": source}))
    assert isinstance(output, jax.Array)
    jax.block_until_ready((output, copies_made))
    assert len(copies_made) == copy_count
    assert concrete_device_bytes(tree=tuple(copies_made))[2] == copy_count * payload
    assert (
        concrete_device_bytes(tree=(output, tuple(copies_made)))[2]
        == (copy_count + 1) * payload
    )
    assert output.devices() == {jax.devices()[2]}
    assert source.devices() == {jax.devices()[3]}
    assert not source.is_deleted()
    np.testing.assert_array_equal(source, np.full(source.shape, -3))
    np.testing.assert_array_equal(output, np.arange(source.size))


@_skip_pytest_parallel
@pytest.mark.parametrize(
    ("sharded", "supplied"),
    [(False, False), (False, True), (True, True), (True, False)],
)
@pytest.mark.parametrize("log_level", ["off", "debug"])
def test_uniform_entry_grid_uses_selected_device_and_keeps_source_owners(
    *,
    monkeypatch: pytest.MonkeyPatch,
    sharded: bool,
    log_level: LogLevel,
    supplied: bool,
) -> None:
    """Uniform support and its live sources are charged on every consuming device."""

    selected = (1, 3) if sharded else (2,)
    model = _uniform_placement_model(selected=selected, sharded=sharded)
    params = frozendict(
        {
            "alive": frozendict(
                {
                    "income": frozendict(
                        {"start": jnp.asarray(1.0), "stop": jnp.asarray(3.0)}
                    ),
                    "koopmans_aggregator": frozendict({"discount_factor": 0.9}),
                }
            ),
            "done": frozendict(),
        }
    )
    initial = frozendict(
        {
            "income": jnp.asarray([2.0, 2.0]),
            "kind": jnp.asarray([0, 1]),
            "age": jnp.asarray([0.0, 0.0]),
            "regime_id": jnp.asarray([0, 0]),
        }
    )
    values = model.solve(params=params, log_level=log_level) if supplied else None
    sources = measure_buffer_footprint(tree=(params, initial, values))
    assert jax.devices()[0] in sources.spans
    grids: list[Float1D] = []
    monkeypatch.setattr(
        SimulationProcessGrids,
        "_produce",
        functools.partialmethod(
            _observe_selected_uniform_grid,
            original=SimulationProcessGrids._produce,
            selected=selected,
            sources=sources,
            grids=grids,
        ),
    )
    solve_calls: list[bool] = []
    monkeypatch.setattr(
        Model,
        "_solve_from_flat_params",
        functools.partialmethod(
            _observe_placed_solve_parameters,
            original=Model._solve_from_flat_params,
            selected=selected,
            sources=sources,
            calls=solve_calls,
        ),
    )
    result = model.simulate(
        params=params, initial_conditions=initial, solution=values, log_level=log_level
    )
    assert len(grids) == 1
    assert len(solve_calls) == (0 if supplied else 1)
    np.testing.assert_array_equal(
        grids[0], np.asarray([1.2, 1.6, 2.0, 2.4, 2.8], dtype=grids[0].dtype)
    )
    assert result.raw_results["alive"][0].V_arr.sharding.device_set == {
        jax.devices()[device] for device in selected
    }
    rows = result.to_dataframe(use_categorical_codes=True)
    np.testing.assert_array_equal(
        rows.loc[
            rows["regime_name"] == "alive", ["income", "saving", "value"]
        ].to_numpy(),
        [[2.0, 1.0, 3.0], [2.0, 1.0, 3.0]],
    )
    for leaf in jax.tree.leaves((params, initial)):
        if isinstance(leaf, jax.Array):
            assert not leaf.is_deleted()


# keyword-only-exempt: library-callback=functools.partialmethod
def _observe_placed_solve_parameters(
    self: Model,
    *,
    original: _SolveOriginal,
    selected: tuple[int, ...],
    sources: DeviceBufferFootprint,
    calls: list[bool],
    **kwargs: Unpack[_SolveArguments],
) -> SolutionResult:
    """Check parameter contents and ownership at the public automatic-solve seam."""
    flat = kwargs["flat_params"]["alive"]
    for leaf in jax.tree.leaves(flat):
        assert leaf.devices() == {jax.devices()[device] for device in selected}
        assert leaf.is_fully_replicated
    np.testing.assert_array_equal(flat["income__start"], 1.0)
    np.testing.assert_array_equal(flat["income__stop"], 3.0)
    retained = measure_buffer_footprint(tree=kwargs["retained_input_arrays"])
    for expected in (sources, measure_buffer_footprint(tree=kwargs["flat_params"])):
        missing = resident_bytes_by_device(
            live=expected, arguments=retained, devices=tuple(expected.spans)
        )
        assert not any(missing.values()), "Automatic solve omitted parameter owners"
    calls.append(True)
    return original(self, **kwargs)


@_skip_pytest_parallel
def test_automatic_parameter_transfer_refuses_before_allocating_a_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exhausted entry budget refuses replication while keeping caller owners."""
    model = _uniform_placement_model(selected=(1, 3), sharded=True)
    params = {
        "alive": {
            "income": {"start": jnp.asarray(1.0), "stop": jnp.asarray(3.0)},
            "koopmans_aggregator": {"discount_factor": 0.9},
        },
        "done": {},
    }
    initial = {
        "income": jnp.asarray([2.0, 2.0]),
        "kind": jnp.asarray([0, 1]),
        "age": jnp.asarray([0.0, 0.0]),
        "regime_id": jnp.asarray([0, 0]),
    }
    calls: list[bool] = []
    monkeypatch.setattr(
        SimulationEntryAllocations,
        "with_solve_parameters",
        functools.partialmethod(
            _exhaust_solve_parameter_budget,
            original=SimulationEntryAllocations.with_solve_parameters,
            monkeypatch=monkeypatch,
            calls=calls,
        ),
    )
    with pytest.raises(ExecutionPlanningError):
        model.simulate(params=params, initial_conditions=initial, log_level="off")
    assert calls == [True]
    for leaf in jax.tree.leaves((params, initial)):
        if isinstance(leaf, jax.Array):
            assert not leaf.is_deleted()
    np.testing.assert_array_equal(params["alive"]["income"]["start"], 1.0)
    np.testing.assert_array_equal(initial["income"], [2.0, 2.0])


# keyword-only-exempt: library-callback=functools.partialmethod
def _exhaust_solve_parameter_budget(
    self: SimulationEntryAllocations,
    *,
    original: _SolvePlacementOriginal,
    monkeypatch: pytest.MonkeyPatch,
    calls: list[bool],
    **kwargs: Unpack[_SolvePlacementArguments],
) -> tuple[entry_allocations.FlatParams, SimulationEntryAllocations]:
    calls.append(True)
    with monkeypatch.context() as probe:
        probe.setattr(jax, "device_put", _forbid_solve_parameter_copy)
        return original(dataclasses.replace(self, budget_bytes=0), **kwargs)


def _forbid_solve_parameter_copy[Arg, Kwarg](*_args: Arg, **_kwargs: Kwarg) -> NoReturn:
    raise AssertionError("Parameter copy allocated before transfer admission")


@_skip_pytest_parallel
@pytest.mark.parametrize("sharded", ["young", "old"])
def test_supplied_grid_points_reach_a_regime_on_other_devices(
    *, sharded: RegimeName
) -> None:
    """A panel does not depend on whether `params` or the grids hold the points.

    One regime is sharded over devices 0 and 1, the other runs on device 0, and each
    has points of its own. The young regime reads the old one's value; the old one
    reads nothing of the young one.
    """
    got, expected = (
        _simulate_two_point_sets(sharded=sharded, supplied=supplied)
        for supplied in (True, False)
    )
    pd.testing.assert_frame_equal(
        got,
        expected,
        rtol=10.0**-DECIMAL_PRECISION,
        atol=10.0**-DECIMAL_PRECISION,
    )


@categorical(ordered=False)
class _TwoPointSetsRegimeId:
    young: ScalarInt
    old: ScalarInt


_POINTS = frozendict(
    {
        "young": (1.0, 2.0, 3.5, 5.0, 6.0, 7.5, 9.0, 10.0),
        "old": (1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0),
    }
)


def _simulate_two_point_sets(*, sharded: RegimeName, supplied: bool) -> pd.DataFrame:
    """Simulate two regimes with own wealth points, one of them sharded by type."""

    def utility(*, consumption: ContinuousAction) -> FloatND:
        return jnp.log(consumption)

    def utility_by_type(
        *, consumption: ContinuousAction, type1: DiscreteState
    ) -> FloatND:
        return jnp.log(consumption) * (1 + type1)

    def bequest(*, wealth: ContinuousState) -> FloatND:
        return jnp.log(wealth)

    def bequest_by_type(*, wealth: ContinuousState, type1: DiscreteState) -> FloatND:
        return jnp.log(wealth) * (1 + type1)

    def affordable(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
        return consumption <= wealth

    def next_wealth(
        *, consumption: ContinuousAction, wealth: ContinuousState
    ) -> ContinuousState:
        return 1.03 * (wealth - consumption) + 1.0

    def type_from_wealth(*, wealth: ContinuousState) -> DiscreteState:
        return jnp.where(wealth > 4.0, _TwoValuedType.high, _TwoValuedType.low)

    def wealth_grid(name: RegimeName) -> IrregSpacedGrid:
        points = _POINTS[name]
        return (
            IrregSpacedGrid(n_points=len(points))
            if supplied
            else IrregSpacedGrid(points=np.array(points))
        )

    model = Model(
        regimes={
            "young": UserRegime(
                states={"wealth": wealth_grid("young")},
                state_transitions={"wealth": next_wealth},
                actions={"consumption": LinSpacedGrid(start=0.5, stop=8, n_points=16)},
                functions={
                    "utility": utility_by_type if sharded == "young" else utility
                },
                constraints={"affordable": affordable},
            ),
            "old": UserRegime(
                states={"wealth": wealth_grid("old")},
                functions={"utility": bequest_by_type if sharded == "old" else bequest},
            ),
        },
        states={"type1": DiscreteGrid(category_class=_TwoValuedType)},
        state_transitions={
            "type1": (
                fixed_transition("type1") if sharded == "young" else type_from_wealth
            )
        },
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_TwoPointSetsRegimeId,
        initial_nodes={0: "young"},
        edges={"young": {"young": (0,), "old": (1,)}},
        # Only a budgeted simulation commits each regime's params to its devices.
        execution_config=ExecutionConfig(
            devices=(0, 1), sharded_states=("type1",), device_memory_bytes=2**28
        ),
    )
    assert {
        name: regime.solution.sharded_state_names
        for name, regime in model._regimes.items()
    } == {
        name: frozenset({"type1"} if name == sharded else ())
        for name in ("young", "old")
    }
    params: UserParams = {
        "discount_factor": 0.95,
        **(
            {
                name: {"wealth": {"points": jnp.asarray(points)}}
                for name, points in _POINTS.items()
            }
            if supplied
            else {}
        ),
    }
    return model.simulate(
        params=params,
        initial_conditions={
            "wealth": jnp.array([1.0, 2.7, 4.4, 10.0]),
            "age": jnp.zeros(4),
            "regime_id": jnp.zeros(4, dtype=jnp.int32),
            **({"type1": jnp.array([0, 1, 0, 1])} if sharded == "young" else {}),
        },
        log_level="off",
        seed=1,
    ).to_dataframe()


# keyword-only-exempt: library-callback=functools.partialmethod
def _observe_selected_uniform_grid(
    self: SimulationProcessGrids,
    *,
    original: _ProcessOriginal,
    selected: tuple[int, ...],
    sources: DeviceBufferFootprint,
    grids: list[Float1D],
    **kwargs: Unpack[_ProcessArguments],
) -> Float1D:

    missing = resident_bytes_by_device(
        live=sources,
        arguments=self._snapshot(
            live_footprint=kwargs["live_footprint"],
            temporary=kwargs["temporary"],
        ),
        devices=tuple(sources.spans),
    )
    assert not any(missing.values()), (
        "Original source buffers were omitted before grid allocation"
    )
    grid = original(self, **kwargs)
    assert grid.sharding.device_set == {jax.devices()[device] for device in selected}
    grids.append(grid)
    return grid


@categorical(ordered=False)
class _UniformPlacementRegimeId:
    alive: ScalarInt
    done: ScalarInt


def _uniform_placement_utility(
    *, income: ContinuousState, saving: ContinuousAction, kind: DiscreteState
) -> ScalarFloat:
    return income + saving + 0 * kind


def _uniform_placement_terminal(*, kind: DiscreteState) -> ScalarFloat:
    return 0.0 * kind


def _stateless_placement_terminal(*, bequest: ScalarFloat) -> ScalarFloat:
    return bequest


@_skip_pytest_parallel
@pytest.mark.parametrize("selected", [(2,), (1, 3)])
@pytest.mark.parametrize("log_level", ["off", "debug"])
@pytest.mark.parametrize("supplied", [False, True])
def test_stateless_terminal_decision_preserves_scalar_profile_and_agent_rows(
    *, selected: tuple[int, ...], log_level: LogLevel, supplied: bool
) -> None:
    """A shared terminal payoff retains one published value per actual agent."""
    model = _uniform_placement_model(
        selected=selected, sharded=len(selected) > 1, stateless_terminal=True
    )
    params = {
        "alive": {
            "income": {"start": 1.0, "stop": 3.0},
            "koopmans_aggregator": {"discount_factor": 0.5},
        },
        "done": {"utility": {"bequest": 4.0}},
    }
    initial = {
        "income": jnp.asarray([1.0, 2.0, 3.0]),
        "kind": jnp.asarray([0, 1, 0]),
        "age": jnp.zeros(3),
        "regime_id": jnp.zeros(3, dtype=jnp.int32),
    }
    solution = model.solve(params=params, log_level=log_level) if supplied else None
    if solution is not None:
        assert solution.values[1]["done"].shape == (1,)
        np.testing.assert_array_equal(solution.values[1]["done"], 4.0)
    result = model.simulate(
        params=params,
        initial_conditions=initial,
        solution=solution,
        log_level=log_level,
    )
    rows = result.to_dataframe(use_categorical_codes=True)
    np.testing.assert_array_equal(
        rows.loc[rows["regime_name"] == "alive", ["saving", "value"]].to_numpy(),
        [[1.0, 4.0], [1.0, 5.0], [1.0, 6.0]],
    )
    terminal = result.raw_results["done"][1]
    assert terminal.V_arr.shape == (3, 1)
    assert not terminal.actions
    np.testing.assert_array_equal(terminal.V_arr[..., 0], [4.0, 4.0, 4.0])
    assert terminal.V_arr.devices() == {jax.devices()[device] for device in selected}


def _uniform_placement_model(
    *, selected: tuple[int, ...], sharded: bool, stateless_terminal: bool = False
) -> Model:
    from lcm import UniformIIDProcess  # noqa: PLC0415

    return Model(
        regimes={
            "alive": UserRegime(
                states={"income": UniformIIDProcess(n_points=5)},
                actions={"saving": LinSpacedGrid(start=0, stop=1, n_points=2)},
                functions={"utility": _uniform_placement_utility},
            ),
            "done": UserRegime(
                functions={
                    "utility": _stateless_placement_terminal
                    if stateless_terminal
                    else _uniform_placement_terminal
                },
            ),
        },
        states={"kind": DiscreteGrid(category_class=_TwoValuedType)},
        state_transitions={"kind": fixed_transition("kind")},
        regime_id_class=_UniformPlacementRegimeId,
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        execution_config=ExecutionConfig(
            device_memory_bytes=2**28,
            devices=selected,
            sharded_states=("kind",) if sharded else (),
        ),
        initial_nodes={0: "alive"},
        edges={"alive": {"done": 0}},
    )


@_skip_pytest_parallel
@pytest.mark.parametrize(("execution_device", "admitted"), [(0, (0,)), (1, (0, 1))])
def test_solve_admission_covers_code_owners_held_off_the_execution_device(
    *,
    execution_device: int,
    admitted: tuple[int, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codes a law keeps on device 0 are admitted when the solve runs elsewhere.

    The model is built under device 0, so the two-code int32 array its stochastic
    law keeps for validation lives there. A budgeted solve on device 1 still
    decides every candidate on device 0 as well, charging at least those 8 bytes.
    """
    from tests.test_transition_checks import (  # noqa: PLC0415
        _health_probs_reading_effort,
        _model_with_function_reading_health_probs,
    )

    with jax.default_device(jax.devices()[0]):
        model = _model_with_function_reading_health_probs(
            next_health_func=_health_probs_reading_effort,
            execution_config=ExecutionConfig(
                devices=(execution_device,), device_memory_bytes=2**28
            ),
        )
    codes = tuple(
        code
        for regime in model._regimes.values()
        for code in regime.derived_categorical_code_arrays
    )
    assert [(code.nbytes, code.devices()) for code in codes] == [
        (8, {jax.devices()[0]})
    ]
    captured: list[frozendict[backward_induction._CoreTriple, ResidentInventory]] = []
    original = backward_induction._resident_inventory_by_triple

    def record(
        **kwargs: Unpack[ResidentInventoryKwargs],
    ) -> frozendict[backward_induction._CoreTriple, ResidentInventory]:
        inventories = original(**kwargs)
        captured.append(inventories)
        return inventories

    monkeypatch.setattr(backward_induction, "_resident_inventory_by_triple", record)
    model.solve(params={"discount_factor": 0.95}, log_level="off")

    inventories = [inventory for mapping in captured for inventory in mapping.values()]
    assert inventories
    assert {
        (
            inventory.admission_device_ids,
            inventory.fixed_bytes.get(0, 0) >= 8,
            inventory.resident_bytes(consumes=()) >= inventory.fixed_bytes[0],
        )
        for inventory in inventories
    } == {(admitted, True, True)}


@_skip_pytest_parallel
@pytest.mark.parametrize("execution_device", [0, 1])
def test_solve_counter_reservation_keeps_every_original_fixed_owner(
    *, execution_device: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Counter reserves add to execution devices and keep every original owner.

    Each predicted inventory charges every original fixed owner its original
    bytes, adds two native feasibility counters per active regime plus one merge
    pair at the configured integer precision on each execution device only, and
    admits every nonzero owner together with the execution devices.
    The model keeps 8 bytes of codes on device 0.
    """
    from tests.test_transition_checks import (  # noqa: PLC0415
        _health_probs_reading_effort,
        _model_with_function_reading_health_probs,
    )

    with jax.default_device(jax.devices()[0]):
        model = _model_with_function_reading_health_probs(
            next_health_func=_health_probs_reading_effort,
            execution_config=ExecutionConfig(
                devices=(execution_device,), device_memory_bytes=2**28
            ),
        )
    observed: list[tuple[dict[int, int], tuple[int, ...]]] = []
    expected: list[tuple[dict[int, int], tuple[int, ...]]] = []
    original = backward_induction._resident_inventory_by_triple

    def record(
        **kwargs: Unpack[ResidentInventoryKwargs],
    ) -> frozendict[backward_induction._CoreTriple, ResidentInventory]:
        inventories = original(**kwargs)
        original_fixed = dict(kwargs.get("fixed_bytes", {}))
        execution = set(kwargs["device_ids"])
        owners = {device for device, nbytes in original_fixed.items() if nbytes > 0}
        for (_, period, _), inventory in inventories.items():
            n_active = sum(
                period in regime.active_periods for regime in kwargs["regimes"].values()
            )
            count_dtype = np.int64 if jax.config.x64_enabled else np.int32
            reserve = 2 * np.dtype(count_dtype).itemsize * (n_active + 1)
            expected.append(
                (
                    {
                        device: original_fixed.get(device, 0)
                        + (reserve if device in execution else 0)
                        for device in set(original_fixed) | execution
                    },
                    tuple(sorted(owners | execution)),
                )
            )
            observed.append(
                (dict(inventory.fixed_bytes), inventory.admission_device_ids)
            )
        return inventories

    monkeypatch.setattr(backward_induction, "_resident_inventory_by_triple", record)
    model.solve(params={"discount_factor": 0.95}, log_level="off")

    assert (
        any(fixed.get(0, 0) >= 8 for fixed, _ in expected),
        observed,
    ) == (True, expected)


@categorical(ordered=False)
class _GateRegimeId:
    latent: ScalarInt
    end: ScalarInt


def _gate_utility(*, wealth: ContinuousState) -> FloatND:
    return wealth


def _gate_end_utility(*, wealth: ContinuousState) -> FloatND:
    return 2.0 * wealth


def _gate_probability() -> FloatND:
    return jnp.asarray(1.0)


def _gate_open(*, wealth: ContinuousState) -> BoolND:
    return wealth > 1.6


def _gate_projection(*, wealth: ContinuousState) -> ContinuousState:
    return wealth * 0.0 + 1.0


def _gate_regime(*, terminal: bool) -> UserRegime:
    return UserRegime(
        states={"wealth": LinSpacedGrid(start=1.0, stop=2.0, n_points=5)},
        state_transitions={} if terminal else {"wealth": fixed_transition("wealth")},
        functions={"utility": _gate_end_utility if terminal else _gate_utility},
    )


class _UnitProgramKwargs(TypedDict):
    programs: SimulationPrograms
    family: str
    period: int
    arguments: CoreArguments
    n_agents: int
    memory: SimulationMemory | None


@_skip_pytest_parallel
def test_the_gate_fold_receives_only_the_values_its_reads_acquired(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No raw continuation reaches the fold, so none moves outside a declared read.

    `end` is stored on device 0 and the agents run on devices 0 and 1; the fold's
    declared read acquires `end` on both. The raw mapping the caller keeps is
    merged with the fold's substitutions afterwards, so the fold needs none of it.
    """
    model = Model(
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regimes={
            "latent": _gate_regime(terminal=False),
            "end": _gate_regime(terminal=True),
        },
        regime_id_class=_GateRegimeId,
        initial_nodes={0: "latent"},
        edges={
            "latent": Transition(
                targets={"end": 0},
                law=ByAge(
                    cases={0: {"end": StochasticTransition(func=_gate_probability)}}
                ),
                gates={
                    "end": Gate(
                        predicate=_gate_open,
                        routes={
                            "only": MemberRoute(
                                target_member=None,
                                fallback=ProjectedRegimeValue(
                                    regime="end",
                                    projection={"wealth": _gate_projection},
                                ),
                            )
                        },
                    )
                },
            )
        },
        execution_config=ExecutionConfig(
            devices=(0, 1), simulation_sharding="agents", device_memory_bytes=2**28
        ),
    )
    params = {"discount_factor": 0.5}
    stored = load_solution(
        path=model.solve(params=params, log_level="off").save(
            path=tmp_path / "values.h5"
        )
    )
    fold_arguments: list[CoreArguments] = []
    real = simulation.execute_unit_program

    def record(
        **kwargs: Unpack[_UnitProgramKwargs],
    ) -> tuple[PytreeValue, SimulationMemory | None]:
        if kwargs["family"] == "gate_fold":
            fold_arguments.append(kwargs["arguments"])
        return real(**kwargs)

    monkeypatch.setattr(simulation, "execute_unit_program", record)
    result = model.simulate(
        params=params,
        initial_conditions={
            "wealth": jnp.asarray([1.0, 1.25, 1.5, 2.0]),
            "age": jnp.zeros(4),
            "regime_id": jnp.full(4, model.regime_names_to_ids["latent"]),
        },
        solution=stored,
        log_level="off",
        seed=7,
    )

    ((arguments),) = fold_arguments
    edge_values = cast(
        "frozendict[RegimeName, frozendict[RegimeName, FloatND]]",
        arguments["edge_values"],
    )
    assert tuple(edge_values) == ("end",)
    assert arguments["next_regime_to_V_arr"] == frozendict({})
    np.testing.assert_array_equal(
        result.to_dataframe()["value"].to_numpy(dtype=float),
        [2.0, 2.0, 2.25, 2.0, 2.5, 2.0, 4.0, 4.0],
    )
