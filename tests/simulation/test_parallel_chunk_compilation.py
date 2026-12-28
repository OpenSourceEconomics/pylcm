"""Simulation lowers its programs on the caller and compiles them on a pool.

With a device-memory budget this happens while the chunks are planned, without one
before the first period runs.
"""

import re
import threading
from collections import Counter
from collections.abc import Hashable
from concurrent.futures import ThreadPoolExecutor
from typing import Never, TypedDict, Unpack
from weakref import WeakKeyDictionary

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

import _lcm.simulation.simulate as simulate_module
import lcm.model as model_module
from _lcm.dtypes import canonical_float_dtype
from _lcm.execution.compiler_memory import CompilerMemoryReport
from _lcm.execution.workspace_planning import CompilerMemoryReservation
from _lcm.simulation.chunk_planning import SimulationChunkPlan
from _lcm.simulation.chunk_profile_inventory import ChunkProfileInventory
from _lcm.simulation.runtime import (
    CompiledSimulationProgram,
    SimulationRuntime,
    _SimulationCandidateCompiler,
)
from _lcm.typing import PytreeValue, ShapeDtypePytree
from lcm import ExecutionConfig, Model
from lcm.exceptions import ExecutionPlanningError
from lcm.solvers import GridSearch
from lcm.typing import UserInitialConditions, UserParams
from lcm_examples import collective_household as household
from lcm_examples import mortality
from tests.execution._jax_callback_types import (
    CompileOptions,
    CompilerOptions,
    LowerOptions,
)
from tests.simulation import test_dissolution_route_scheduling as gate_scheduling
from tests.simulation import test_egm_policy_first_replay as policy_first
from tests.simulation._callback_types import (
    ChunkPreparation,
    ChunkPreparationResult,
    InventoryCompiled,
    RuntimePreparation,
)
from tests.simulation.test_budget_lifecycle import (
    _LifecycleRegimeId,
    _stateful_target_model,
)

_PARAMS = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
_DEBUG_SECTIONS = frozenset(
    {"FileNames", "FunctionNames", "FileLocations", "StackFrames"}
)
_WORKERS = (1, 2)


type _ChunkContract = tuple[
    int,
    int,
    tuple[tuple[str, int, int], ...],
    dict[jax.Device, int],
    dict[jax.Device, int],
    dict[jax.Device, int],
    dict[jax.Device, int],
]


class _Observation(TypedDict):
    lowerings: list[bool]
    compiles: list[tuple[bool, str]]
    published: dict[Hashable, str]
    contract: _ChunkContract
    panel: pd.DataFrame
    program_lowerings: list[tuple[str, bool]]
    program_compiles: list[tuple[str, bool, str]]
    publications: dict[Hashable, tuple[str, int, int]]
    prepared: list[tuple[Hashable, int, int]]
    report_reads: dict[int, int]
    inventory_composition_actions: list[tuple[int, int]]
    raw_tree: str
    raw_arrays: tuple[tuple[tuple[int, ...], str, bytes], ...]


def _program_text(*, hlo: str) -> str:
    """Return compiled HLO without source-location metadata.

    The metadata names source files and wrapper addresses, which differ between
    two otherwise identical compilations.
    """
    blocks = (
        block
        for block in hlo.split("\n\n")
        if block.strip().split("\n", 1)[0] not in _DEBUG_SECTIONS
    )
    return re.sub(r", metadata=\{[^}]*\}", "", "\n\n".join(blocks))


def _readable_key(key: Hashable) -> tuple[Hashable, ...]:
    """Project a runtime lowering key onto its argument names and specialization.

    The program identity is an object address, so it is dropped; the argument
    names, agent extent and axis widths identify each forward program of the
    small model.
    """
    _, arguments, specialization, *_ = key  # ty: ignore[not-iterable]
    n_agents, widths = specialization[:2]
    return (tuple(sorted(arguments)), n_agents, tuple(sorted(widths.items())))


def _simulate_and_observe(  # noqa: C901, PLR0915 - keep scoped observers at the real public boundary
    *,
    monkeypatch: pytest.MonkeyPatch,
    max_compilation_workers: int,
    composition_actions: bool = False,
) -> _Observation:
    """Simulate a fresh budgeted model, recording chunk planning's lowerings,
    compiles, published forward executables and plan."""
    if composition_actions:
        model = household.get_model(
            n_periods=3,
            wealth_n_points=3,
            consumption_n_points=2,
            execution_config=ExecutionConfig(
                axis_widths={"query_cell": 1}, device_memory_bytes=2**31
            ),
            solver=GridSearch(),
        )
        params = household.get_params()
        initial = household.get_initial_conditions(n_agents=4, model=model)
        assert all(
            model._regimes[name].simulation.composition_queries
            for name in ("couple", "single_f", "single_m")
        )
    else:
        model = _stateful_target_model()
        params = _PARAMS
        initial = {
            "wealth": jnp.asarray([1.0, 2.0, 3.0]),
            "age": jnp.zeros(3),
            "regime_id": jnp.full(3, _LifecycleRegimeId.alive, dtype=jnp.int32),
        }
    solution = model.solve(params=params, log_level="off", max_compilation_workers=1)
    caller = threading.get_ident()
    planning = [False]
    lock = threading.Lock()
    lowerings: list[bool] = []
    compiles: list[tuple[bool, str]] = []
    published: dict[Hashable, str] = {}
    program_lowerings: list[tuple[str, bool]] = []
    program_compiles: list[tuple[str, bool, str]] = []
    program_names: WeakKeyDictionary[jax.stages.Lowered, str] = WeakKeyDictionary()
    candidate_lower = _SimulationCandidateCompiler.lower
    publish = SimulationRuntime._publish
    prepare_abstract = SimulationRuntime.prepare_abstract
    analyze = jax.stages.Compiled.memory_analysis
    publications: dict[Hashable, tuple[str, int, int]] = {}
    prepared_entries: list[tuple[Hashable, int, int]] = []
    compiled_names: dict[int, str] = {}
    report_reads: Counter[int] = Counter()
    inventory_compiled = ChunkProfileInventory.compiled
    inventory_composition_actions: list[tuple[int, int]] = []
    plans: list[SimulationChunkPlan] = []
    lower_body = jax.stages.Traced.lower
    compile_body = jax.stages.Lowered.compile
    prepare = model_module.prepare_simulation_chunks

    def observe_lower(
        self: jax.stages.Traced, *args: Never, **kwargs: Unpack[LowerOptions]
    ) -> jax.stages.Lowered:
        lowered = lower_body(self, *args, **kwargs)
        if planning[0]:
            with lock:
                lowerings.append(threading.get_ident() == caller)
        return lowered

    # keyword-only-exempt: library-callback=_SimulationCandidateCompiler.lower
    def observe_candidate_lower(
        self: _SimulationCandidateCompiler, widths: frozendict[str, int]
    ) -> jax.stages.Lowered:
        lowered = candidate_lower(self, widths)
        if planning[0]:
            with lock:
                program_names[lowered] = self.program.name
                program_lowerings.append(
                    (self.program.name, threading.get_ident() == caller)
                )
        return lowered

    # keyword-only-exempt: library-callback=jax.stages.Lowered.compile
    def observe_compile(
        self: jax.stages.Lowered,
        compiler_options: CompilerOptions | None = None,
        **kwargs: Unpack[CompileOptions],
    ) -> jax.stages.Compiled:
        compiled = compile_body(self, compiler_options, **kwargs)
        if planning[0]:
            with lock:
                text = _program_text(hlo=compiled.as_text() or "")
                on_caller = threading.get_ident() == caller
                compiles.append((on_caller, text))
                if self in program_names:
                    program_compiles.append((program_names[self], on_caller, text))
                    compiled_names[id(compiled)] = program_names[self]
        return compiled

    def observe_analysis(self: jax.stages.Compiled) -> CompilerMemoryReport | None:
        if planning[0] and id(self) in compiled_names:
            report_reads[id(self)] += 1
        return analyze(self)

    # keyword-only-exempt: library-callback=SimulationRuntime._publish
    def observe_publish(
        self: SimulationRuntime,
        *,
        executable: jax.stages.Compiled,
        memory: CompilerMemoryReservation,
        key: Hashable,
        widths: frozendict[str, int],
    ) -> None:
        publish(self, executable=executable, memory=memory, key=key, widths=widths)
        if planning[0] and id(executable) in compiled_names:
            entry = self.cache[key]
            assert entry.memory is not None
            assert entry.memory.records
            assert entry.executable is executable
            assert dict(entry.widths) == dict(widths)
            assert key not in publications
            publications[key] = (
                compiled_names[id(executable)],
                id(executable),
                id(entry.memory),
            )

    def observe_abstract(
        self: SimulationRuntime, **call: Unpack[RuntimePreparation]
    ) -> CompiledSimulationProgram:
        entry = prepare_abstract(self, **call)
        if planning[0] and call["program"].name.startswith("simulate_exit_"):
            keys = [key for key, cached in self.cache.items() if cached is entry]
            assert len(keys) == 1
            assert dict(entry.widths) == dict(call["widths"])
            prepared_entries.append((keys[0], id(entry.executable), id(entry.memory)))
        return entry

    def observe_inventory(
        self: ChunkProfileInventory, **call: Unpack[InventoryCompiled]
    ) -> tuple[ShapeDtypePytree, ChunkProfileInventory]:
        output = inventory_compiled(self, **call)
        if planning[0] and call["name"].startswith("core:exit_"):
            inventory_composition_actions.append(
                (id(call["executable"]), id(call["memory"]))
            )
        return output

    def observe_prepare(**call: Unpack[ChunkPreparation]) -> ChunkPreparationResult:
        runtime = next(iter(call["regimes"].values())).simulation.programs.executor
        assert isinstance(runtime, SimulationRuntime)
        before = set(runtime.cache)
        planning[0] = True
        try:
            prepared = prepare(**call)
        finally:
            planning[0] = False
        for key, entry in runtime.cache.items():
            if key not in before:
                assert isinstance(entry.executable, jax.stages.Compiled)
                assert entry.memory is not None
                assert entry.memory.records
                published[key] = _program_text(hlo=entry.executable.as_text() or "")
        plans.append(prepared.plan)
        return prepared

    with monkeypatch.context() as patch:
        patch.setattr(jax.stages.Traced, "lower", observe_lower)
        patch.setattr(_SimulationCandidateCompiler, "lower", observe_candidate_lower)
        patch.setattr(jax.stages.Lowered, "compile", observe_compile)
        patch.setattr(model_module, "prepare_simulation_chunks", observe_prepare)
        patch.setattr(SimulationRuntime, "_publish", observe_publish)
        patch.setattr(SimulationRuntime, "prepare_abstract", observe_abstract)
        patch.setattr(jax.stages.Compiled, "memory_analysis", observe_analysis)
        patch.setattr(ChunkProfileInventory, "compiled", observe_inventory)
        result = model.simulate(
            params=params,
            initial_conditions=initial,
            solution=solution,
            seed=17,
            log_level="off",
            max_compilation_workers=max_compilation_workers,
        )
    (plan,) = plans
    profile = plan.profile
    contract = (
        profile.n_agents,
        profile.padded_population,
        tuple(
            (stage.name, stage.peak_bytes, stage.reservation_bytes)
            for stage in profile.stages
        ),
        dict(profile.fixed_reservation),
        dict(profile.output_reservation),
        dict(profile.setup_reservation),
        dict(plan.required_bytes),
    )
    return {
        "lowerings": lowerings,
        "compiles": compiles,
        "published": published,
        "contract": contract,
        "panel": result.to_dataframe(),
        "program_lowerings": program_lowerings,
        "program_compiles": program_compiles,
        "publications": publications,
        "prepared": prepared_entries,
        "report_reads": dict(report_reads),
        "inventory_composition_actions": inventory_composition_actions,
        "raw_tree": str(jax.tree.structure(result.raw_results)),
        "raw_arrays": tuple(
            (tuple(array.shape), array.dtype.str, array.tobytes())
            for array in map(np.asarray, jax.tree.leaves(result.raw_results))
        ),
    }


@pytest.fixture(scope="module")
def observed() -> dict[int, _Observation]:
    with pytest.MonkeyPatch.context() as monkeypatch:
        return {
            workers: _simulate_and_observe(
                monkeypatch=monkeypatch, max_compilation_workers=workers
            )
            for workers in _WORKERS
        }


@pytest.mark.parametrize("workers", _WORKERS)
def test_chunk_planning_lowers_every_program_on_the_calling_thread(
    *, observed: dict[int, _Observation], workers: int
) -> None:
    lowerings = observed[workers]["lowerings"]
    assert (len(lowerings) > 0, all(lowerings)) == (True, True)


@pytest.mark.parametrize("workers", _WORKERS)
def test_chunk_planning_compiles_every_forward_program_off_the_calling_thread(
    *, observed: dict[int, _Observation], workers: int
) -> None:
    pooled = {
        text for on_caller, text in observed[workers]["compiles"] if not on_caller
    }
    assert set(observed[workers]["published"].values()) - pooled == set()


@pytest.mark.parametrize("workers", _WORKERS)
def test_chunk_planning_publishes_one_executable_per_forward_program(
    *, observed: dict[int, _Observation], workers: int
) -> None:
    """The small model's four forward programs, each at three agents."""
    keys = sorted(map(_readable_key, observed[workers]["published"]), key=repr)
    assert keys == [
        # The alive decision, over its two-point action product.
        (
            (
                "age",
                "koopmans_aggregator__discount_factor",
                "next_regime_to_V_arr",
                "period",
                "saving",
                "wealth",
            ),
            3,
            (("action_product", 2), ("agent", 3)),
        ),
        # The terminal done decision.
        (("age", "next_regime_to_V_arr", "period", "wealth"), 3, (("agent", 3),)),
        # The alive transition, which takes what the law of motion reads.
        (("saving", "wealth"), 3, (("agent", 3),)),
        # The alive route, mapped over the regime's states and actions.
        (("saving", "wealth"), 3, (("agent", 3),)),
    ]


def test_chunk_planning_compiles_the_same_forward_programs_for_every_worker_count(
    observed: dict[int, _Observation],
) -> None:
    def programs(workers: int) -> list[str]:
        return sorted(observed[workers]["published"].values())

    assert (all("ENTRY" in text for text in programs(1)), programs(2)) == (
        True,
        programs(1),
    )


def test_chunk_planning_admits_the_same_chunk_contract_for_every_worker_count(
    observed: dict[int, _Observation],
) -> None:
    assert observed[2]["contract"] == observed[1]["contract"]


def test_chunk_planning_simulates_the_same_panel_for_every_worker_count(
    observed: dict[int, _Observation],
) -> None:
    pd.testing.assert_frame_equal(
        observed[2]["panel"], observed[1]["panel"], check_exact=True
    )


@pytest.fixture(scope="module")
def composition_action_observed() -> dict[int, _Observation]:
    with pytest.MonkeyPatch.context() as monkeypatch:
        return {
            workers: _simulate_and_observe(
                monkeypatch=monkeypatch,
                max_compilation_workers=workers,
                composition_actions=True,
            )
            for workers in _WORKERS
        }


@pytest.mark.slow
@pytest.mark.parametrize("workers", _WORKERS)
def test_composition_action_programs_compile_off_the_calling_thread(
    *, composition_action_observed: dict[int, _Observation], workers: int
) -> None:
    """Full and revealed decisions compile without blocking lowering."""
    observation = composition_action_observed[workers]
    expected = {"simulate_exit_full", "simulate_exit_participating"}
    composition_actions = [
        (name, on_caller, text)
        for name, on_caller, text in observation["program_compiles"]
        if name.split(":", 1)[0] in expected
    ]
    assert {name.split(":", 1)[0] for name, _, _ in composition_actions} == expected
    assert all("ENTRY" in text for _, _, text in composition_actions)
    assert all(on_caller for name, on_caller in observation["program_lowerings"])
    assert all(not on_caller for _, on_caller, _ in composition_actions), [
        name for name, on_caller, _ in composition_actions if on_caller
    ]
    assert {text for _, _, text in composition_actions} <= set(
        observation["published"].values()
    )


@pytest.mark.slow
@pytest.mark.parametrize("workers", _WORKERS)
def test_composition_action_profiles_reuse_the_exact_published_executable_and_report(
    *, composition_action_observed: dict[int, _Observation], workers: int
) -> None:
    """Reuse the exact published executable and report without rereading counters."""
    observed = composition_action_observed[workers]
    assert observed["prepared"]
    families = set()
    for key, executable, memory in observed["prepared"]:
        name, published_executable, published_memory = observed["publications"][key]
        assert (executable, memory) == (published_executable, published_memory)
        assert observed["report_reads"][executable] == 1
        families.add(name.split(":", 1)[0])
    assert Counter(observed["inventory_composition_actions"]) == Counter(
        (executable, memory) for _, executable, memory in observed["prepared"]
    )
    assert families == {"simulate_exit_full", "simulate_exit_participating"}


@pytest.mark.slow
def test_composition_action_profiles_keep_the_same_inventory_for_every_worker_count(
    composition_action_observed: dict[int, _Observation],
) -> None:
    assert (
        composition_action_observed[2]["contract"]
        == composition_action_observed[1]["contract"]
    )


@pytest.mark.slow
def test_composition_action_profiles_keep_every_raw_array_for_every_worker_count(
    composition_action_observed: dict[int, _Observation],
) -> None:
    expected, actual = composition_action_observed[1], composition_action_observed[2]
    assert expected["raw_arrays"]
    assert actual["raw_tree"] == expected["raw_tree"]
    # Includes every mask, role, state, shock, action and member value,
    # preserving dtype, signed zeros and NaN payloads as well as numeric values.
    assert actual["raw_arrays"] == expected["raw_arrays"]
    pd.testing.assert_frame_equal(actual["panel"], expected["panel"], check_exact=True)


class _CompositionCompileError(RuntimeError):
    """A real exit program's compile boundary refused its lowered body."""


@pytest.mark.slow
@pytest.mark.parametrize("failure", ["compile", "report"])
def test_composition_action_frontiers_refuse_compile_and_report_failures(  # noqa: C901, PLR0915 - scope fault custody and observations together
    *, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """A failed original or revealed program is never adopted or dispatched."""
    caller = threading.get_ident()
    target = (
        "simulate_exit_full" if failure == "compile" else "simulate_exit_participating"
    )
    lowered_names: WeakKeyDictionary[jax.stages.Lowered, str] = WeakKeyDictionary()
    refused: set[int] = set()
    attempts: list[bool] = []
    adopted: list[str] = []
    dispatched: list[int] = []
    cached: list[int] = []
    lower = _SimulationCandidateCompiler.lower
    compile_body = jax.stages.Lowered.compile
    analysis = jax.stages.Compiled.memory_analysis
    inventory_compiled = ChunkProfileInventory.compiled
    publish = SimulationRuntime._publish
    execute = jax.stages.Compiled.__call__

    # keyword-only-exempt: library-callback=_SimulationCandidateCompiler.lower
    def record_lower(
        self: _SimulationCandidateCompiler, widths: frozendict[str, int]
    ) -> jax.stages.Lowered:
        lowered = lower(self, widths)
        lowered_names[lowered] = self.program.name
        return lowered

    # keyword-only-exempt: library-callback=jax.stages.Lowered.compile
    def refuse_compile(
        self: jax.stages.Lowered,
        compiler_options: CompilerOptions | None = None,
        **kwargs: Unpack[CompileOptions],
    ) -> jax.stages.Compiled:
        if lowered_names.get(self) == target and failure == "compile":
            attempts.append(threading.get_ident() != caller)
            raise _CompositionCompileError("exit frontier compile failed")
        compiled = compile_body(self, compiler_options, **kwargs)
        if lowered_names.get(self) == target and failure == "report":
            refused.add(id(compiled))
        return compiled

    def refuse_report(self: jax.stages.Compiled) -> CompilerMemoryReport | None:
        if id(self) in refused:
            attempts.append(True)
            return None
        return analysis(self)

    def record_inventory(
        self: ChunkProfileInventory, **call: Unpack[InventoryCompiled]
    ) -> tuple[ShapeDtypePytree, ChunkProfileInventory]:
        output = inventory_compiled(self, **call)
        adopted.append(call["name"])
        return output

    # keyword-only-exempt: library-callback=SimulationRuntime._publish
    def record_cache(
        self: SimulationRuntime,
        *,
        executable: jax.stages.Compiled,
        memory: CompilerMemoryReservation,
        key: Hashable,
        widths: frozendict[str, int],
    ) -> None:
        try:
            publish(self, executable=executable, memory=memory, key=key, widths=widths)
        finally:
            cached.extend(id(entry.executable) for entry in self.cache.values())

    def record_dispatch(
        self: jax.stages.Compiled, *args: PytreeValue, **kwargs: PytreeValue
    ) -> PytreeValue:
        if id(self) in refused:
            dispatched.append(id(self))
        return execute(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_SimulationCandidateCompiler, "lower", record_lower)
        patch.setattr(jax.stages.Lowered, "compile", refuse_compile)
        patch.setattr(jax.stages.Compiled, "memory_analysis", refuse_report)
        patch.setattr(jax.stages.Compiled, "__call__", record_dispatch)
        patch.setattr(ChunkProfileInventory, "compiled", record_inventory)
        patch.setattr(SimulationRuntime, "_publish", record_cache)
        if failure == "compile":
            with pytest.raises(
                _CompositionCompileError, match="exit frontier compile failed"
            ) as raised:
                _simulate_and_observe(
                    monkeypatch=patch,
                    max_compilation_workers=1,
                    composition_actions=True,
                )
            assert any(
                "while compiling" in note and "exit_full" in note
                for note in raised.value.__notes__
            )
        else:
            with pytest.raises(
                ExecutionPlanningError, match="not an allocation record"
            ):
                _simulate_and_observe(
                    monkeypatch=patch,
                    max_compilation_workers=1,
                    composition_actions=True,
                )
            assert refused
            assert not refused.intersection(cached)
    assert attempts
    assert all(attempts)
    assert adopted
    assert f"core:{target.removeprefix('simulate_')}" not in adopted
    assert not dispatched


_N_PERIODS = 4
_N_AGENTS = 5


def _unbudgeted_call() -> tuple[Model, UserParams, UserInitialConditions]:
    """A fresh model with three regimes, two of which act and may end in the third."""
    initial = {
        "wealth": jnp.linspace(10.0, 300.0, _N_AGENTS, dtype=canonical_float_dtype()),
        "age": jnp.full(_N_AGENTS, 40.0),
        "regime_id": jnp.full(
            _N_AGENTS, mortality.RegimeId.working_life, dtype=jnp.int32
        ),
    }
    return (
        mortality.get_model(n_periods=_N_PERIODS, solver=GridSearch()),
        mortality.get_params(n_periods=_N_PERIODS),
        initial,
    )


def _raw_bytes(*, model: Model, workers: int | None) -> tuple[tuple[str, bytes], ...]:
    """Simulate and return every raw result array's dtype and bytes."""
    _, params, initial = _unbudgeted_call()
    result = model.simulate(
        params=params,
        initial_conditions=initial,
        seed=3,
        log_level="off",
        max_compilation_workers=workers,
    )
    return tuple(
        (array.dtype.str, array.tobytes())
        for array in map(np.asarray, jax.tree.leaves(result.raw_results))
    )


def _runtime_of(model: Model) -> SimulationRuntime:
    """Return the one simulation runtime a fresh model built for its agents."""
    (regimes,) = model._simulate_runtime_regimes.entries.values()
    runtime = next(iter(regimes.values())).simulation.programs.executor
    assert isinstance(runtime, SimulationRuntime)
    return runtime


def _record_programs(
    *, patch: pytest.MonkeyPatch
) -> tuple[list[tuple[str, bool]], list[str], set[int]]:
    """Record lowered programs by thread, those compiled on demand, and those run.

    Returns:
        Each lowered program's name and whether the calling thread lowered it, the
        names of programs compiled when the period loop reached them, and the
        identities of the executables the loop ran.
    """
    caller = threading.get_ident()
    lowered: list[tuple[str, bool]] = []
    on_demand: list[str] = []
    ran: set[int] = set()
    lower = _SimulationCandidateCompiler.lower
    compile_here = _SimulationCandidateCompiler.__call__
    run = CompiledSimulationProgram.__call__

    # keyword-only-exempt: library-callback=_SimulationCandidateCompiler.lower
    def record_lower(
        self: _SimulationCandidateCompiler, widths: frozendict[str, int]
    ) -> jax.stages.Lowered:
        lowered.append((self.program.name, threading.get_ident() == caller))
        return lower(self, widths)

    # keyword-only-exempt: library-callback=_SimulationCandidateCompiler.__call__
    def record_on_demand(
        self: _SimulationCandidateCompiler, widths: frozendict[str, int]
    ) -> CompiledSimulationProgram:
        on_demand.append(self.program.name)
        return compile_here(self, widths)

    def record_run(
        self: CompiledSimulationProgram, **arguments: PytreeValue
    ) -> PytreeValue:
        ran.add(id(self.executable))
        return run(self, **arguments)

    patch.setattr(_SimulationCandidateCompiler, "lower", record_lower)
    patch.setattr(_SimulationCandidateCompiler, "__call__", record_on_demand)
    patch.setattr(CompiledSimulationProgram, "__call__", record_run)
    return lowered, on_demand, ran


def test_unbudgeted_simulation_compiles_exactly_the_programs_it_runs_ahead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The period loop compiles nothing itself, and runs every program compiled."""
    model, _, _ = _unbudgeted_call()
    lowered, on_demand, ran = _record_programs(patch=monkeypatch)
    _raw_bytes(model=model, workers=2)
    assert lowered
    assert all(on_caller for _, on_caller in lowered)
    assert on_demand == []
    assert ran == {id(entry.executable) for entry in _runtime_of(model).cache.values()}


def test_a_grid_search_no_agent_needs_is_not_compiled_ahead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regimes that read their published policy compile only their transitions."""
    model = policy_first._model(replay="candidate")
    lowered, on_demand, ran = _record_programs(patch=monkeypatch)
    policy_first._simulate(model=model, wealth=policy_first._IN_SUPPORT_WEALTH)
    assert any(name.startswith("simulate_transition") for name, _ in lowered)
    assert on_demand == []
    assert ran == {id(entry.executable) for entry in _runtime_of(model).cache.values()}


@pytest.mark.parametrize("budget_bytes", [None, 2**31])
def test_gates_acting_in_different_periods_compile_only_programs_that_run(
    *, monkeypatch: pytest.MonkeyPatch, budget_bytes: int | None
) -> None:
    """A gate program is described by the gates of its period, not by every gate.

    The gate into `a` acts at period 1 and the one into `b` at period 2, while both
    regimes are solved in both periods.
    """
    model = gate_scheduling._gates_landing_in_different_periods_model(
        regime_id_class=gate_scheduling.RouteId,
        execution_config=ExecutionConfig(device_memory_bytes=budget_bytes),
    )
    params = {
        name: {"koopmans_aggregator": {"discount_factor": 1.0}}
        if name == "source"
        else {}
        for name in model.regime_names_to_ids
    }
    _, _, ran = _record_programs(patch=monkeypatch)
    model.simulate(
        params=params,
        initial_conditions={
            "wage": jnp.asarray([2.25]),
            "age": jnp.zeros(1),
            "regime_id": jnp.full(1, model.regime_names_to_ids["source"], jnp.int32),
        },
        seed=0,
        log_level="off",
    )
    assert ran == {id(entry.executable) for entry in _runtime_of(model).cache.values()}


@pytest.mark.parametrize("workers", _WORKERS)
def test_compiling_ahead_keeps_every_raw_array_of_an_unbudgeted_simulation(
    *, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """The result is bit for bit that of compiling each program on demand."""
    ahead, _, _ = _unbudgeted_call()
    actual = _raw_bytes(model=ahead, workers=workers)
    on_demand, _, _ = _unbudgeted_call()
    with monkeypatch.context() as patch:
        patch.setattr(simulate_module, "compile_forward_programs", _compile_nothing)
        expected = _raw_bytes(model=on_demand, workers=workers)
    assert expected
    assert actual == expected


def _compile_nothing(**_: Never) -> None:
    """Leave every program to the period loop."""


class _LoweringError(RuntimeError):
    """A program's lowering failed."""


def test_a_program_that_fails_ahead_is_named_and_leaves_nothing_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, _, _ = _unbudgeted_call()
    lower = _SimulationCandidateCompiler.lower

    # keyword-only-exempt: library-callback=_SimulationCandidateCompiler.lower
    def refuse_transitions(
        self: _SimulationCandidateCompiler, widths: frozendict[str, int]
    ) -> jax.stages.Lowered:
        if self.program.name.startswith("simulate_transition"):
            raise _LoweringError("refused")
        return lower(self, widths)

    with monkeypatch.context() as patch:
        patch.setattr(_SimulationCandidateCompiler, "lower", refuse_transitions)
        with pytest.raises(_LoweringError) as raised:
            _raw_bytes(model=model, workers=1)
    assert raised.value.__notes__ == [
        "while lowering working_life transition (period 0)"
    ]
    assert not _runtime_of(model).cache
    fresh, _, _ = _unbudgeted_call()
    assert _raw_bytes(model=model, workers=1) == _raw_bytes(model=fresh, workers=1)


def test_concurrent_first_simulations_share_one_compilation_of_each_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, params, initial = _unbudgeted_call()
    solution = model.solve(params=params, log_level="off")
    lowered, on_demand, _ = _record_programs(patch=monkeypatch)
    start = threading.Barrier(2)

    def simulate_once(_: int) -> pd.DataFrame:
        start.wait()
        return model.simulate(
            params=params,
            initial_conditions=initial,
            solution=solution,
            log_level="off",
            seed=3,
        ).to_dataframe()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(simulate_once, range(2))
    assert len(lowered) == len(_runtime_of(model).cache)
    assert on_demand == []
    pd.testing.assert_frame_equal(first, second, check_exact=True)
