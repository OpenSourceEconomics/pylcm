"""Each forward dispatch fits actual live buffers, even after compilation is cached."""

import dataclasses
import gc
import importlib.util
import weakref
from collections.abc import Callable, Mapping
from functools import partial, partialmethod
from typing import Unpack, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import _lcm.simulation.runtime as runtime_module
from _lcm.execution.compiler_memory import CompilerMemoryReport
from _lcm.execution.core_program import (
    CoreExecutionDisposition,
    MaterializedCoreProgram,
)
from _lcm.execution.execution_plan import ResolvedExecution
from _lcm.execution.workspace_planning import WorkspacePlan, compiler_peak_bytes
from _lcm.simulation.host_operations import ProfiledSimulationOperations
from _lcm.simulation.memory import SimulationMemory, execute_unit_program
from _lcm.simulation.program_types import SimulationPrograms
from _lcm.simulation.residency import DeviceBufferFootprint, measure_buffer_footprint
from _lcm.simulation.runtime import (
    CompiledSimulationProgram,
    SimulationDispatchContext,
    SimulationRuntime,
)
from _lcm.typing import PytreeValue
from lcm.exceptions import ExecutionPlanningError
from tests.execution.test_compiler_allocation_reservation import memory_stats
from tests.simulation._callback_types import WorkspacePlanning
from tests.simulation.test_program_runtime import _program


@dataclasses.dataclass(frozen=True, kw_only=True)
class _LiveArrays:
    """The outer owner retains these arrays; snapshots contain no array references."""

    arrays: list[jax.Array]

    def __call__(self) -> DeviceBufferFootprint:
        jax.block_until_ready(self.arrays)
        return measure_buffer_footprint(tree=tuple(self.arrays))


def _runtime(*, budget: int, enable_jit: bool = True) -> SimulationRuntime:
    return SimulationRuntime(
        execution=ResolvedExecution(
            device_ids=(0,),
            sharded_states=frozenset(),
            axis_widths=frozendict({}),
            device_memory_bytes=budget,
        ),
        enable_jit=enable_jit,
        agent_devices=(jax.devices()[0],),
    )


def _controlled_width_output(*, state: jax.Array, width: int) -> jax.Array:
    """Make a selected test width visible through a genuine compiled output."""
    return jnp.full_like(state, width)


# keyword-only-exempt: library-callback=functools.partialmethod
def _controlled_memory_analysis(
    self: jax.stages.Compiled,
    *,
    original: Callable[..., CompilerMemoryReport | None],
    executable_widths: dict[int, int],
) -> CompilerMemoryReport | None:
    width = executable_widths.get(id(self))
    if width is None:
        return original(self)
    return memory_stats(peak={4: 80, 2: 67, 1: 40}[width])


# keyword-only-exempt: library-callback=functools.partialmethod
def _observe_controlled_execution[Result](
    self: jax.stages.Compiled,
    *args: PytreeValue,
    original: Callable[..., CompilerMemoryReport | None],
    executable_widths: dict[int, int],
    executions: list[int],
    **kwargs: PytreeValue,
) -> CompilerMemoryReport | None:
    width = executable_widths.get(id(self))
    if width is not None:
        executions.append(width)
    return original(self, *args, **kwargs)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ControlledCompiler:
    """Compile one controlled report per actual width requested by the planner."""

    program: MaterializedCoreProgram
    enable_jit: bool
    agent_width: int
    abstract_inputs: bool
    agent_devices: tuple[jax.Device, ...]
    compilations: list[int]
    executable_widths: dict[int, int]
    shard_agents: bool = False

    def __call__(self, widths: Mapping[str, int]) -> CompiledSimulationProgram:
        assert self.agent_devices == (jax.devices()[0],)
        width = widths["agent"]
        self.compilations.append(width)
        # The controlled peak includes this still-owned shape-only state operand.
        # A real Compiled object publishes its actual kept input-sharding tree.
        compiled = (
            jax.jit(partial(_controlled_width_output, width=width), keep_unused=True)
            .lower(state=self.program.arguments["state"])
            .compile()
        )
        self.executable_widths[id(compiled)] = width
        return CompiledSimulationProgram(
            executable=compiled,
            static_kwargs=frozendict({}),
        )


def test_cached_candidates_are_rechecked_after_retained_outputs_grow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wider cached code cannot reuse an admission made before outputs accumulated."""
    compilations: list[int] = []
    executions: list[int] = []
    executable_widths: dict[int, int] = {}
    monkeypatch.setattr(
        runtime_module,
        "_SimulationCandidateCompiler",
        partial(
            _ControlledCompiler,
            compilations=compilations,
            executable_widths=executable_widths,
        ),
    )
    monkeypatch.setattr(
        jax.stages.Compiled,
        "memory_analysis",
        partialmethod(
            _controlled_memory_analysis,
            original=jax.stages.Compiled.memory_analysis,
            executable_widths=executable_widths,
        ),
    )
    monkeypatch.setattr(
        jax.stages.Compiled,
        "__call__",
        partialmethod(
            _observe_controlled_execution,
            original=jax.stages.Compiled.__call__,
            executable_widths=executable_widths,
            executions=executions,
        ),
    )
    runtime = _runtime(budget=100)
    program = _program()
    state = jnp.arange(4, dtype=jnp.uint8)
    provider = _LiveArrays(arrays=[state, jnp.ones(10, dtype=jnp.uint8)])
    residency = SimulationDispatchContext(
        live_footprint=provider, budget_devices=(jax.devices()[0],)
    )
    # The caller keeps each output among its live arrays, as a unit's memory does.
    outputs = [
        runtime.dispatch(
            program=program,
            arguments=frozendict({"state": state}),
            period=0,
            n_agents=4,
            residency=residency,
        )
    ]
    provider.arrays.extend(
        (cast("jax.Array", outputs[0]), jnp.ones(20, dtype=jnp.uint8))
    )
    outputs.append(
        runtime.dispatch(
            program=program,
            arguments=frozendict({"state": state}),
            period=0,
            n_agents=4,
            residency=residency,
        )
    )
    provider.arrays.extend(
        (cast("jax.Array", outputs[1]), jnp.ones(40, dtype=jnp.uint8))
    )
    with pytest.raises(ExecutionPlanningError, match="No workspace-width candidate"):
        runtime.dispatch(
            program=program,
            arguments=frozendict({"state": state}),
            period=0,
            n_agents=4,
            residency=residency,
        )
    # The first four-byte output is decisive: without it in the live inventory,
    # external=30 would admit width 2 (peak 67), whereas actual external=34 does not.
    assert executions == [4, 1]
    assert compilations == [4, 2, 1]
    np.testing.assert_array_equal(outputs[0], np.full(4, 4))
    np.testing.assert_array_equal(outputs[1], np.full(4, 1))
    assert len(runtime.cache) == 3
    provider_ref = weakref.ref(provider)
    output_refs = [weakref.ref(output) for output in outputs]
    del outputs, residency, provider
    gc.collect()
    assert provider_ref() is None
    assert all(reference() is None for reference in output_refs)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ObservedPlanner[Compiled]:
    original: Callable[..., WorkspacePlan[Compiled]]
    observations: list[tuple[int, int | None]]

    def __call__(
        self, **kwargs: Unpack[WorkspacePlanning[Compiled]]
    ) -> WorkspacePlan[Compiled]:
        plan = self.original(**kwargs)
        self.observations.append((kwargs["resident_bytes"], plan.peak_bytes))
        return plan


def test_real_compiler_peak_excludes_only_actual_argument_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real XLA report and a retained unrelated array both reach budget planning."""
    observations: list[tuple[int, int | None]] = []
    monkeypatch.setattr(
        runtime_module,
        "plan_workspace",
        _ObservedPlanner(
            original=runtime_module.plan_workspace, observations=observations
        ),
    )
    runtime = _runtime(budget=1_000_000)
    state = jnp.arange(4.0)
    retained = jnp.ones(32)
    result = runtime.dispatch(
        program=_program(),
        arguments=frozendict({"state": state}),
        period=0,
        n_agents=4,
        residency=SimulationDispatchContext(
            live_footprint=_LiveArrays(arrays=[state, retained]),
            budget_devices=(jax.devices()[0],),
        ),
    )
    compiled = next(iter(runtime.cache.values()))
    actual_peak = compiler_peak_bytes(
        compiled=compiled.executable, widths=frozendict({"agent": 4})
    )
    assert actual_peak > 0
    assert observations == [(retained.nbytes, actual_peak)]
    np.testing.assert_array_equal(result, np.arange(4.0) + 1)


def test_no_unit_object_stands_beside_the_memory() -> None:
    """A unit's raw outputs are held by the memory value, by nothing else."""
    assert importlib.util.find_spec("_lcm.simulation.unit_executor") is None


def test_the_memory_holds_a_unit_program_output_until_the_unit_closes() -> None:
    """A host replacement cannot free a raw output the unit is still charged for."""
    device = jax.devices()[0]
    state = jnp.arange(4.0)
    runtime = _runtime(budget=1_000_000)
    memory = SimulationMemory.open(
        budget_bytes=1_000_000,
        devices=(device,),
        agent_devices=(device,),
        operations=ProfiledSimulationOperations(),
        inputs=measure_buffer_footprint(tree=(state,)),
    )
    result, memory = execute_unit_program(
        programs=SimulationPrograms(
            decision=frozendict({}),
            transition=frozendict({0: _program()}),
            route=frozendict({}),
            executor=runtime,
        ),
        family="transition",
        period=0,
        arguments=frozendict({"state": state}),
        n_agents=4,
        memory=memory,
    )
    assert memory is not None
    assert all(leaf.is_ready() for leaf in jax.tree.leaves(result))
    assert memory.held[-1] is result
    charged = memory.budget_snapshot()
    reference = weakref.ref(result)
    del result
    gc.collect()
    assert reference() is not None, "Raw output lost its owner before unit close"
    memory = memory.with_unit_closed()
    gc.collect()
    assert reference() is None
    assert memory.budget_snapshot().spans != charged.spans


def test_budgeted_dispatch_requires_a_call_scoped_live_inventory() -> None:
    """A persistent runtime cannot authorize execution from argument-only residency."""
    with pytest.raises(ExecutionPlanningError, match=r"live.*context"):
        _runtime(budget=1_000_000).dispatch(
            program=_program(),
            arguments=frozendict({"state": jnp.arange(4.0)}),
            period=0,
            n_agents=4,
        )


@pytest.mark.parametrize("adapter", ["eager", "host"])
def test_budgeted_unprofiled_adapters_refuse_before_dispatch(*, adapter: str) -> None:
    """An explicit inventory does not supply an unmeasured adapter workspace bound."""
    state = jnp.arange(4.0)
    program = _program()
    if adapter == "host":
        program = dataclasses.replace(
            program,
            disposition=CoreExecutionDisposition.HOST_DRIVEN,
            requirements=dataclasses.replace(program.requirements, tiled_axes=()),
        )
    runtime = _runtime(budget=1_000_000, enable_jit=adapter != "eager")
    with pytest.raises(ExecutionPlanningError, match="no profiled workspace bound"):
        runtime.dispatch(
            program=program,
            arguments=frozendict({"state": state}),
            period=0,
            n_agents=4,
            residency=SimulationDispatchContext(
                live_footprint=_LiveArrays(arrays=[state]),
                budget_devices=(jax.devices()[0],),
            ),
        )
    assert runtime.cache == {}
