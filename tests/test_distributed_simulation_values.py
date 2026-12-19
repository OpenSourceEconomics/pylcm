"""Simulation reads placed values without changing the owned solution.

Run this module alone so its four-CPU-device topology precedes JAX initialization.
"""

# Test-model declarations must run after the four-device configuration below.
# ruff: noqa: PLC0415
import dataclasses
from functools import cache
from pathlib import Path
from typing import Literal, Never, Unpack, cast

import jax
import jax.numpy as jnp
import pandas as pd
import pytest

from _lcm.engine import PeriodRegimeSimulationData
from _lcm.engine import Regime as EngineRegime
from _lcm.simulation.chunk_inputs import SimulationChunkInputs
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.runtime import CompiledSimulationProgram
from _lcm.simulation.simulate import AgentChunkInputs
from _lcm.solution.artifacts import OwnedSolutionView
from _lcm.typing import PytreeByPeriod, PytreeValue
from lcm import (
    AgeGrid,
    DeterministicTransition,
    DiscreteGrid,
    ExecutionConfig,
    LinSpacedGrid,
    Model,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.regime import Regime
from lcm.result import SimulationResult
from lcm.solver_api import SolutionResult
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    DiscreteState,
    Int1D,
    RegimeName,
    ScalarFloat,
    ScalarInt,
)
from tests.conftest import (
    PrepareMaterializedKwargs,
)
from tests.simulation._callback_types import ChunkInputPlacement, PeriodValidation
from tests.simulation._period_lifetime import (
    TurnoverLifetimes,
    observe_turnover_lifetimes,
)
from tests.simulation._profile_comparison import (
    assert_values_agree as assert_agrees_to_ulp,
)

try:
    jax.config.update("jax_num_cpu_devices", 4)
    jax.config.update("jax_platform_name", "cpu")
    _TOPOLOGY_AVAILABLE = True
except RuntimeError:
    _TOPOLOGY_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not _TOPOLOGY_AVAILABLE, reason="Requires a fresh four-CPU-device process"
)


@pytest.mark.parametrize("reverse_order", [False, True])
def test_abstract_read_preserves_required_ordered_device_identity(
    *, monkeypatch: pytest.MonkeyPatch, reverse_order: bool
) -> None:
    """Equal device sets cannot replace the exact required replica ordering."""
    from dataclasses import replace

    from _lcm.execution.core_program import resolve_core_program
    from _lcm.execution.value_transfer import ValueTransferKind, resolve_value_transfer
    from tests.execution.test_abstract_core_program import _inputs

    program, aligned = _inputs()
    devices = (jax.devices()[1], jax.devices()[3])
    required = jax.NamedSharding(
        jax.make_mesh((2,), ("copy",), devices=devices), jax.P()
    )
    observed = jax.NamedSharding(
        jax.make_mesh(
            (2,), ("copy",), devices=devices[::-1] if reverse_order else devices
        ),
        jax.P(),
    )
    transfer = resolve_value_transfer(
        target=aligned.target,
        source=aligned.source,
        kind=ValueTransferKind.COPY_TO_SOURCE_LAYOUT,
        stored_template=cast("jax.ShapeDtypeStruct", program.arguments["extra"]),
        source_sharding=required,
    )
    candidate = replace(
        program,
        arguments=frozendict(
            {
                "next_regime_to_V_arr": frozendict(
                    {
                        "future": jax.ShapeDtypeStruct(
                            (3,), jnp.float32, sharding=observed
                        )
                    }
                ),
                "extra": program.arguments["extra"],
            }
        ),
    )

    # keyword-only-exempt: library-callback=jax.device_put
    def forbid_copy(
        _value: PytreeValue, _device: jax.Device | jax.sharding.Sharding | None = None
    ) -> Never:
        raise AssertionError("Abstract metadata resolution allocated a copy")

    monkeypatch.setattr(jax, "device_put", forbid_copy)
    if reverse_order:
        with pytest.raises(ValueError, match="required-sharding"):
            resolve_core_program(
                program=candidate, input_transfer_plan=(transfer,), abstract_inputs=True
            )
    else:
        resolved = resolve_core_program(
            program=candidate, input_transfer_plan=(transfer,), abstract_inputs=True
        )
        assert resolved.input_transfer_plan == (transfer,)
        assert resolved.input_transfer_plan[0].source_sharding == required


def test_chunk_offload_admits_source_destination_overlap_on_selected_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    import numpy as np

    from _lcm.simulation.host_operations import ProfiledSimulationOperations
    from _lcm.simulation.memory import SimulationMemory
    from _lcm.simulation.residency import measure_buffer_footprint
    from lcm.exceptions import ExecutionPlanningError
    from tests.simulation.test_population_allocation_budget import _forbid_concrete

    devices = (jax.devices()[1], jax.devices()[3])
    mesh = jax.make_mesh(
        (2,), ("agent",), (jax.sharding.AxisType.Auto,), devices=devices
    )
    original = jax.device_put(
        np.arange(8, dtype=np.int32), jax.NamedSharding(mesh, jax.P("agent"))
    )
    memory = SimulationMemory.open(
        budget_bytes=24,
        devices=devices,
        agent_devices=devices,
        operations=ProfiledSimulationOperations(),
        inputs=measure_buffer_footprint(tree=original),
    )
    module = importlib.import_module("_lcm.simulation.chunk_offload")
    with monkeypatch.context() as guard:
        guard.setattr(jax, "device_put", _forbid_concrete)
        with pytest.raises(ExecutionPlanningError):
            module.offload_chunk(
                tree=frozendict({"value": original}),
                host_device=devices[0],
                memory=memory,
            )
    memory = dataclasses.replace(memory, budget_bytes=1_000_000)
    actual, _ = module.offload_chunk(
        tree=frozendict({"value": original}), host_device=devices[0], memory=memory
    )
    np.testing.assert_array_equal(actual["value"], np.arange(8))
    assert actual["value"].devices() == {devices[0]}
    assert original.devices() == set(devices)
    np.testing.assert_array_equal(original, np.arange(8))


def test_chunk_assembly_cannot_exempt_an_excluded_cpu_from_a_cpu_budget() -> None:
    import numpy as np

    from _lcm.simulation.assembly import concatenate_arrays
    from _lcm.simulation.host_operations import ProfiledSimulationOperations
    from _lcm.simulation.memory import SimulationMemory
    from _lcm.simulation.residency import measure_buffer_footprint
    from lcm.exceptions import ExecutionPlanningError

    source = jax.device_put(np.arange(4, dtype=np.int32), jax.devices()[0])
    devices = (jax.devices()[3],)
    memory = SimulationMemory.open(
        budget_bytes=1_000_000,
        devices=devices,
        agent_devices=devices,
        operations=ProfiledSimulationOperations(),
        inputs=measure_buffer_footprint(tree=source),
    )
    with pytest.raises(ExecutionPlanningError, match="budget omits"):
        concatenate_arrays(arrays=(source, source), memory=memory)
    np.testing.assert_array_equal(source, np.arange(4))


def test_chunk_stage_devices_must_match_actual_executable_placement() -> None:
    import numpy as np

    from _lcm.execution.workspace_planning import compiler_memory_reservation
    from _lcm.simulation.chunk_planning import SimulationStageProfile
    from lcm.exceptions import ExecutionPlanningError

    def actual_body(*, values: jax.Array) -> jax.Array:
        return values + 1

    placement = jax.sharding.make_single_device_sharding(jax.devices()[3])
    abstract = jax.ShapeDtypeStruct((4,), np.dtype(np.int32), sharding=placement)
    compiled = jax.jit(actual_body).lower(values=abstract).compile()
    memory = compiler_memory_reservation(compiled=compiled, widths=frozendict({}))
    with pytest.raises(ExecutionPlanningError, match="compiled placement"):
        SimulationStageProfile(
            name="actual",
            executable=compiled,
            devices=(jax.devices()[1],),
            memory=memory,
        )
    valid = SimulationStageProfile(
        name="actual", executable=compiled, devices=(jax.devices()[3],), memory=memory
    )
    assert valid.peak_bytes > 0


@categorical(ordered=False)
class _RegimeId:
    working: ScalarInt
    retired: ScalarInt


@categorical(ordered=True)
class _ThreeTypes:
    low: ScalarInt
    middle: ScalarInt
    high: ScalarInt


@categorical(ordered=True)
class _FourTypes:
    low: ScalarInt
    lower_middle: ScalarInt
    upper_middle: ScalarInt
    high: ScalarInt


def _utility(
    *, wealth: ContinuousState, consumption: ContinuousAction, preference: DiscreteState
) -> ScalarFloat:
    return jnp.log(consumption) + (preference + 1) * wealth * 0.001


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ScalarFloat:
    return wealth - consumption


def _transition(age: ScalarFloat) -> ScalarInt:
    return jnp.where(age >= 1, _RegimeId.retired, _RegimeId.working)


def _terminal_utility(wealth: ContinuousState) -> ScalarFloat:
    return wealth * 0.5


def _build_model(
    *,
    n_types: int,
    devices: tuple[int, ...],
    sharded: bool,
    agent_width: int | None = None,
    budget: int | None = None,
    value_storage: Literal["device", "host"] | Path = "device",
) -> Model:
    """Build a sharded preference axis beside an unsharded terminal regime."""
    wealth = LinSpacedGrid(start=1, stop=20, n_points=6)
    return Model(
        regimes={
            "working": Regime(
                states={"wealth": wealth},
                state_transitions={"wealth": _next_wealth},
                actions={"consumption": LinSpacedGrid(start=1, stop=5, n_points=5)},
                functions={"utility": _utility},
            ),
            "retired": Regime(
                states={"wealth": wealth},
                functions={"utility": _terminal_utility},
            ),
        },
        states={
            "preference": DiscreteGrid(
                category_class=_ThreeTypes if n_types == 3 else _FourTypes
            )
        },
        state_transitions={"preference": fixed_transition("preference")},
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_RegimeId,
        execution_config=ExecutionConfig(
            sharded_states=("preference",) if sharded else (),
            devices=devices,
            axis_widths={} if agent_width is None else {"agent": agent_width},
            device_memory_bytes=budget,
            value_storage=value_storage,
        ),
        initial_nodes={0: "working"},
        edges={
            "working": Transition(
                targets={"working": (0, 1), "retired": (0, 1, 2)},
                law=DeterministicTransition(func=_transition),
            )
        },
    )


@cache
def _simulate(
    *, n_types: int, devices: tuple[int, ...], sharded: bool
) -> tuple[SolutionResult, SimulationResult, SimulationResult]:
    """Replay the same owned solution twice with a population requiring padding."""
    model = _build_model(n_types=n_types, devices=devices, sharded=sharded)
    params = {"discount_factor": 0.95}
    solution = model.solve(params=params, log_level="off")
    initial = {
        "wealth": jnp.full(7, 12.0),
        "age": jnp.zeros(7),
        "preference": jnp.arange(7, dtype=jnp.int32) % n_types,
        "regime_id": jnp.full(7, _RegimeId.working),
    }
    first = model.simulate(
        params=params,
        initial_conditions=initial,
        solution=solution,
        seed=0,
        log_level="off",
    )
    second = model.simulate(
        params=params,
        initial_conditions=initial,
        solution=solution,
        seed=0,
        log_level="off",
    )
    return solution, first, second


_PLACEMENTS = [(3, (0, 1, 2, 3)), (4, (0, 1, 2, 3)), (3, (1, 2, 3))]


@pytest.mark.parametrize(("n_types", "devices"), _PLACEMENTS)
def test_placed_solution_simulates_to_the_single_device_result(
    *, n_types: int, devices: tuple[int, ...]
) -> None:
    """Full and proper submeshes preserve all seven agents' simulated paths."""
    _, actual, _ = _simulate(n_types=n_types, devices=devices, sharded=True)
    _, expected, _ = _simulate(n_types=n_types, devices=(0,), sharded=False)
    got = actual.to_dataframe(use_categorical_codes=True)
    want = expected.to_dataframe(use_categorical_codes=True)
    pd.testing.assert_index_equal(got.index, want.index)
    pd.testing.assert_index_equal(got.columns, want.columns)
    for column in want:
        if column == "value":
            assert_agrees_to_ulp(
                got=got[column].to_numpy(),
                expected=want[column].to_numpy(),
                n_ulp=8,
                err_msg=f"{column=}, {n_types=}, {devices=}",
            )
        else:
            pd.testing.assert_series_equal(got[column], want[column], check_exact=True)


@pytest.mark.parametrize(("n_types", "devices"), _PLACEMENTS)
def test_simulation_retains_original_value_arrays_on_their_solve_placements(
    *, n_types: int, devices: tuple[int, ...]
) -> None:
    """Published value mappings keep the original arrays alive after repeated replay."""
    solution, first, second = _simulate(n_types=n_types, devices=devices, sharded=True)
    # Public ValueStore reads deliberately return detached copies. The engine's
    # immutable owned view is the original placement/lifetime contract being tested.
    owned = cast("OwnedSolutionView", solution._engine_view)
    for period, values in owned.values.items():
        for regime, value in values.items():
            assert not value.is_deleted()
            assert first.step_to_regime_to_V_arr[period][regime] is value
            assert second.step_to_regime_to_V_arr[period][regime] is value


@pytest.mark.parametrize(("n_types", "devices"), _PLACEMENTS)
def test_repeated_simulation_of_the_same_placed_solution_is_identical(
    *, n_types: int, devices: tuple[int, ...]
) -> None:
    """Temporary transfers from one replay never invalidate the next replay."""
    _, first, second = _simulate(n_types=n_types, devices=devices, sharded=True)
    pd.testing.assert_frame_equal(
        first.to_dataframe(), second.to_dataframe(), check_exact=True
    )


@pytest.mark.parametrize("devices", [(0, 1, 2, 3), (1, 3)])
def test_fixed_inner_agent_width_survives_outer_device_alignment(
    *,
    devices: tuple[int, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W=3 stays three while an unlimited budget admits one whole-population cohort."""
    import numpy as np

    import _lcm.simulation.simulate as simulation
    from _lcm.simulation.runtime import SimulationRuntime

    model = _build_model(
        n_types=4, devices=devices, sharded=True, agent_width=3, budget=2**32
    )
    params = {"discount_factor": 0.95}
    solution = model.solve(params=params, log_level="off")
    initial = {
        "wealth": jnp.full(7, 12.0),
        "age": jnp.zeros(7),
        "preference": jnp.arange(7, dtype=jnp.int32) % 4,
        "regime_id": jnp.full(7, _RegimeId.working),
    }
    chunks: list[int] = []
    widths: list[int] = []
    run_chunk = simulation._simulate_agent_chunk
    prepare = SimulationRuntime._prepare_materialized

    def observe_chunk(
        *, inputs: AgentChunkInputs, memory: SimulationMemory | None
    ) -> simulation.ChunkOutcome:
        chunks.append(inputs.width)
        return run_chunk(inputs=inputs, memory=memory)

    def observe_width(
        self: SimulationRuntime, **call: Unpack[PrepareMaterializedKwargs]
    ) -> CompiledSimulationProgram:
        selected = prepare(self, **call)
        if "agent" in selected.widths:
            widths.append(selected.widths["agent"])
        return selected

    with monkeypatch.context() as capture:
        capture.setattr(simulation, "_simulate_agent_chunk", observe_chunk)
        capture.setattr(SimulationRuntime, "_prepare_materialized", observe_width)
        actual = model.simulate(
            params=params,
            initial_conditions=initial,
            solution=solution,
            seed=0,
            log_level="off",
        )
    assert chunks == [8]
    assert widths
    assert set(widths) == {3}
    assert actual.n_agents == 7
    all_devices = {jax.devices()[index] for index in devices}
    assert all(
        array.devices() == all_devices for array in jax.tree.leaves(actual.raw_results)
    )
    _, expected, _ = _simulate(n_types=4, devices=(0,), sharded=False)
    got, want = (
        actual.to_dataframe(use_categorical_codes=True),
        expected.to_dataframe(use_categorical_codes=True),
    )
    for name in want:
        if name == "value":
            assert_agrees_to_ulp(
                got=got[name].to_numpy(), expected=want[name].to_numpy(), n_ulp=8
            )
        else:
            pd.testing.assert_series_equal(got[name], want[name], check_exact=True)
    np.testing.assert_array_equal(initial["preference"], np.arange(7) % 4)


def _turnover_lifetimes(*, devices: tuple[int, ...], keep: bool) -> TurnoverLifetimes:
    return observe_turnover_lifetimes(
        model=_build_model(
            n_types=4, devices=devices, sharded=True, agent_width=3, budget=2**32
        ),
        params={"discount_factor": 0.95},
        initial_conditions={
            "wealth": jnp.full(7, 12.0),
            "age": jnp.zeros(7),
            "preference": jnp.arange(7, dtype=jnp.int32) % 4,
            "regime_id": jnp.full(7, _RegimeId.working),
        },
        keep=keep,
    )


@pytest.mark.parametrize("devices", [(0, 1, 2, 3), (1, 3)])
def test_no_peer_replica_outlives_its_period_turnover(
    *, devices: tuple[int, ...]
) -> None:
    """A period's partially aliased replica dies before the next period's age read."""
    lifetimes = _turnover_lifetimes(devices=devices, keep=False)
    assert {replica.next_period for replica in lifetimes.replicas} == {1, 2, 3}
    assert not [replica for replica in lifetimes.replicas if replica.alive]
    assert lifetimes.owners_alive == ((1, 0), (2, 0), (3, 0))
    assert lifetimes.period_locals_alive == ((1, 0), (2, 0), (3, 0))


@pytest.mark.parametrize("devices", [(0, 1, 2, 3), (1, 3)])
def test_a_kept_peer_replica_reads_alive_and_uncharged_at_turnover(
    *, devices: tuple[int, ...]
) -> None:
    """Positive control: a replica the observer keeps is alive and charged nowhere."""
    lifetimes = _turnover_lifetimes(devices=devices, keep=True)
    assert {replica.next_period for replica in lifetimes.replicas} == {1, 2, 3}
    for replica in lifetimes.replicas:
        assert replica.alive
        assert len(replica.unaccounted_peer_bytes) == len(devices) - 1
        assert all(n > 0 for _, n in replica.unaccounted_peer_bytes)


def _simulator_holders(*, target: jax.Array) -> tuple[tuple[str, str], ...]:
    """Name the live simulator frames whose records or memory still hold `target`."""
    import inspect

    import _lcm.simulation.simulate as simulation

    holders: list[tuple[str, str]] = []
    frame = inspect.currentframe()
    try:
        while frame is not None:
            if frame.f_globals.get("__name__") == simulation.__name__:
                for name, value in frame.f_locals.items():
                    items = value if isinstance(value, (list, tuple)) else (value,)
                    if any(
                        getattr(item, "initial_regime_ids", None) is target
                        for item in items
                    ):
                        holders.append((frame.f_code.co_name, name))
                held = getattr(frame.f_locals.get("memory"), "held", ())
                if any(leaf is target for leaf in jax.tree.leaves(held)):
                    holders.append((frame.f_code.co_name, "memory.held"))
            frame = frame.f_back
    finally:
        del frame
    return tuple(holders)


def _uncharged_bytes(
    *, array: jax.Array, memory: SimulationMemory | None
) -> tuple[tuple[int, int], ...]:
    """Per device id, the bytes of `array` outside every span `memory` charges."""
    if memory is None:
        return ()
    spans = memory.snapshot().spans
    return tuple(
        (
            shard.device.id,
            sum(
                not any(
                    low <= address < high for low, high in spans.get(shard.device, ())
                )
                for address in range(
                    shard.data.unsafe_buffer_pointer(),
                    shard.data.unsafe_buffer_pointer() + shard.data.nbytes,
                )
            ),
        )
        for shard in array.addressable_shards
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _WindowSource:
    """One window's raw regime ids, seen at one observation point."""

    phase: str
    turn: int
    window: int
    alive: bool
    holders: tuple[tuple[str, str], ...]
    uncharged: tuple[tuple[int, int], ...]


@dataclasses.dataclass(frozen=True, kw_only=True)
class _WindowRun:
    """What a two-window period-major simulation showed of its raw windows."""

    sources: tuple[_WindowSource, ...]
    charged_at_placement: tuple[tuple[tuple[int, int], ...], ...]
    turns: tuple[tuple[int, int], ...]
    phases: tuple[tuple[str, int, int], ...]
    n_agents: int


def _observe_window_sources(  # noqa: C901, PLR0915 - one closure per observed seam
    *,
    monkeypatch: pytest.MonkeyPatch,
    devices: tuple[int, ...],
    n_agents: int,
    width: int,
    budgeted: bool,
    keep: bool,
) -> _WindowRun:
    """Simulate two period-major windows and look at each raw window after placement.

    Budgeted, the candidate list is restricted to `width` at a large budget, so the
    run is period-major under a memory owner. With `keep`, the observer holds each
    raw window itself: the positive control of the weak observation.
    """
    import gc
    import weakref

    import _lcm.simulation.simulate as simulation
    from _lcm.simulation import chunk_admission

    def only_the_width(
        *, population: int, alignment: int, agent_width: int
    ) -> tuple[int, ...]:
        del population, alignment, agent_width
        return (width,)

    if budgeted:
        monkeypatch.setattr(
            chunk_admission, "_independent_outer_candidates", only_the_width
        )
    model = _build_model(
        n_types=4,
        devices=devices,
        sharded=True,
        agent_width=width,
        budget=2**32 if budgeted else None,
        value_storage="host",
    )
    params = {"discount_factor": 0.95}
    solution = model.solve(params=params, log_level="off")
    initial = {
        "wealth": jnp.full(n_agents, 12.0),
        "age": jnp.zeros(n_agents),
        "preference": jnp.arange(n_agents, dtype=jnp.int32) % 4,
        "regime_id": jnp.full(n_agents, _RegimeId.working, dtype=jnp.int32),
    }
    sources: list[weakref.ReferenceType[jax.Array]] = []
    placed: list[weakref.ReferenceType[jax.Array]] = []
    kept: list[jax.Array] = []
    seen: list[_WindowSource] = []
    charged_at_placement: list[tuple[tuple[int, int], ...]] = []
    turns: list[tuple[int, int]] = []
    phases: list[tuple[str, int, int]] = []
    prepare = simulation.prepare_simulation_chunk_inputs
    activate = simulation.activate_agent_membership
    validate = simulation._validate_period_values
    offload = simulation.offload_chunk
    assemble = simulation._concatenate_chunk_results

    def observe(*, phase: str, memory: SimulationMemory | None) -> None:
        gc.collect()
        phases.append((phase, len(turns), len(sources)))
        for window, reference in enumerate(sources):
            source = reference()
            alive = source is not None and not source.is_deleted()
            seen.append(
                _WindowSource(
                    phase=phase,
                    turn=len(turns),
                    window=window,
                    alive=alive,
                    holders=_simulator_holders(target=source) if alive else (),
                    uncharged=_uncharged_bytes(array=source, memory=memory)
                    if alive
                    else (),
                )
            )
            del source

    def prepared(
        **call: Unpack[ChunkInputPlacement],
    ) -> tuple[SimulationChunkInputs, SimulationMemory | None]:
        memory = call["memory"]
        observe(phase="before-window", memory=memory)
        source = call["initial_regime_ids"]
        charged_at_placement.append(_uncharged_bytes(array=source, memory=memory))
        result = prepare(**call)
        destination = result[0].initial_regime_ids
        jax.block_until_ready(destination)
        assert source is not destination
        assert len(source.devices()) == 1
        assert {device.id for device in destination.devices()} == set(devices)
        assert source.shape == destination.shape == (width,)
        sources.append(weakref.ref(source))
        placed.append(weakref.ref(destination))
        if keep:
            kept.append(source)
        return result

    def activated(
        *,
        period: int,
        starting_periods: Int1D,
        initial_regime_ids: Int1D,
        initial_own_member: Int1D,
        regime_ids: Int1D,
        own_member: Int1D,
        memory: SimulationMemory | None = None,
    ) -> tuple[tuple[Int1D, Int1D], SimulationMemory | None]:
        # The placed copy stays usable every period, the last included.
        window = len(turns) % 2
        assert initial_regime_ids is placed[window]()
        assert not initial_regime_ids.is_deleted()
        turns.append((period, window))
        return activate(
            period=period,
            starting_periods=starting_periods,
            initial_regime_ids=initial_regime_ids,
            initial_own_member=initial_own_member,
            regime_ids=regime_ids,
            own_member=own_member,
            memory=memory,
        )

    def diagnostic(**call: Unpack[PeriodValidation]) -> SimulationMemory | None:
        memory = call.get("memory")
        assert (memory is not None) == budgeted
        observe(phase="diagnostic", memory=memory)
        return validate(**call)

    def offloaded[T: PytreeByPeriod](
        *, tree: T, host_device: jax.Device, memory: SimulationMemory | None
    ) -> tuple[T, SimulationMemory | None]:
        result = offload(tree=tree, host_device=host_device, memory=memory)
        observe(phase="offload", memory=memory)
        return result

    def assembled(
        *,
        chunk_results: tuple[simulation.AgentChunkResults, ...],
        regimes: frozendict[RegimeName, EngineRegime],
        memory: SimulationMemory | None = None,
    ) -> tuple[
        frozendict[RegimeName, frozendict[int, PeriodRegimeSimulationData]],
        SimulationMemory | None,
    ]:
        observe(phase="assembly", memory=memory)
        return assemble(chunk_results=chunk_results, regimes=regimes, memory=memory)

    monkeypatch.setattr(simulation, "prepare_simulation_chunk_inputs", prepared)
    monkeypatch.setattr(simulation, "activate_agent_membership", activated)
    monkeypatch.setattr(simulation, "_validate_period_values", diagnostic)
    monkeypatch.setattr(simulation, "offload_chunk", offloaded)
    monkeypatch.setattr(simulation, "_concatenate_chunk_results", assembled)
    panel = model.simulate(
        params=params,
        initial_conditions=initial,
        solution=solution,
        seed=0,
        log_level="off",
    )
    return _WindowRun(
        sources=tuple(seen),
        charged_at_placement=tuple(charged_at_placement),
        turns=tuple(turns),
        phases=tuple(phases),
        n_agents=panel.n_agents,
    )


_WINDOW_LAYOUTS = [
    pytest.param((0, 1, 2, 3), 7, 4, False, id="padded"),
    pytest.param((1, 3), 4, 2, False, id="submesh"),
    pytest.param((0, 1, 2, 3), 7, 4, True, id="budgeted"),
]


def _assert_two_period_major_windows(*, run: _WindowRun, n_agents: int) -> None:
    """The run placed two windows and took them through four periods in turns."""
    assert run.n_agents == n_agents
    assert run.turns == tuple(
        (period, window) for period in range(4) for window in (0, 1)
    )
    assert [turn for phase, turn, _ in run.phases if phase == "diagnostic"] == list(
        range(1, 9)
    )
    assert run.phases[-1][:2] == ("assembly", 8)
    assert [n for phase, _, n in run.phases if phase == "before-window"] == [0, 1]


@pytest.mark.parametrize(("devices", "n_agents", "width", "budgeted"), _WINDOW_LAYOUTS)
def test_no_raw_window_outlives_its_placement(
    *,
    monkeypatch: pytest.MonkeyPatch,
    devices: tuple[int, ...],
    n_agents: int,
    width: int,
    budgeted: bool,
) -> None:
    """Once placed, a window's raw regime ids are held by nothing and charged nowhere.

    Before its placement a raw window is charged exactly: no byte of it lies outside
    the memory's spans.
    """
    run = _observe_window_sources(
        monkeypatch=monkeypatch,
        devices=devices,
        n_agents=n_agents,
        width=width,
        budgeted=budgeted,
        keep=False,
    )
    _assert_two_period_major_windows(run=run, n_agents=n_agents)
    assert len(run.charged_at_placement) == 2
    uncharged_at_placement = [
        window
        for window, charged in enumerate(run.charged_at_placement)
        if any(n > 0 for _, n in charged)
    ]
    held = [source for source in run.sources if source.alive and source.holders]
    uncharged = [
        source
        for source in run.sources
        if source.alive and any(n > 0 for _, n in source.uncharged)
    ]
    assert (uncharged_at_placement, held, uncharged) == ([], [], []), (
        uncharged_at_placement,
        held,
        uncharged,
    )


@pytest.mark.parametrize(("devices", "n_agents", "width", "budgeted"), _WINDOW_LAYOUTS)
def test_a_kept_raw_window_reads_alive_after_its_placement(
    *,
    monkeypatch: pytest.MonkeyPatch,
    devices: tuple[int, ...],
    n_agents: int,
    width: int,
    budgeted: bool,
) -> None:
    """Positive control: a raw window the observer keeps reads alive at every look."""
    run = _observe_window_sources(
        monkeypatch=monkeypatch,
        devices=devices,
        n_agents=n_agents,
        width=width,
        budgeted=budgeted,
        keep=True,
    )
    _assert_two_period_major_windows(run=run, n_agents=n_agents)
    assert run.sources
    assert all(source.alive for source in run.sources)
    if budgeted:
        # Kept by the observer alone, it is charged nowhere once its unit closes.
        assert any(any(n > 0 for _, n in source.uncharged) for source in run.sources)
