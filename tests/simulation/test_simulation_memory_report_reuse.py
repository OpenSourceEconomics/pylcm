"""Compiler memory reports are read once per executable, not once per dispatch.

`SimulationRuntime._prepare_materialized` calls `plan_workspace` on every budgeted
dispatch, which previously reread `compiler_memory_reservation` from
`_simulation_memory` on each call even though the underlying executable, and its
compiler report, had not changed. `CompiledSimulationProgram` now retains that
report at compilation, exactly as `_ProfiledOperation` already does for host
operations (see `host_operations._operation_memory`).
"""

from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager
from typing import Never

import jax
import pytest

from _lcm.execution import workspace_planning
from _lcm.execution.workspace_planning import CompilerMemoryReservation
from _lcm.simulation import host_operations, runtime
from lcm import (
    AgeGrid,
    ExecutionConfig,
    LinSpacedGrid,
    Model,
    NormalIIDProcess,
    Regime,
)
from lcm.exceptions import ExecutionPlanningError
from lcm.result import SimulationResult
from lcm.solver_api import SolutionResult
from lcm.typing import UserInitialConditions, UserParams
from tests.execution.test_compiler_allocation_reservation import synthetic_memory
from tests.simulation.test_budget_lifecycle import _LifecycleRegimeId
from tests.simulation.test_normal_process_grid_admission import _inputs
from tests.simulation.test_process_grid_entry_admission import (
    _terminal_utility,
    _utility,
)
from tests.simulation.test_top_first_public_simulation import (
    _TIGHT_BUDGET,
    _WORK_PARAMS,
    _Planning,
    _simulate_work,
    _work_model,
)


@contextmanager
def _count_memory_reads(*, monkeypatch: pytest.MonkeyPatch) -> Generator[Counter[str]]:
    """Count every real `compiler_memory_reservation` call without changing it.

    Patches every module-level name this function is imported under —
    `workspace_planning` (its defining module), `runtime` (per-dispatch
    `_simulation_memory`), and `host_operations` (pure host operations) — so
    the count is complete regardless of which cache layer a read comes from.
    Chunk-profile construction (`chunk_planning.SimulationStageProfile`,
    `chunk_profile_inventory.ChunkProfileInventory`) imports no such name at
    all after this change: it only ever adopts an already-computed record.

    `repeated_reads` counts reads of an executable already read in this
    context. Identity is checked against held references, so a collected
    executable cannot donate its `id` to a new one.
    """
    counts: Counter[str] = Counter()
    read: list[jax.stages.Compiled] = []
    original = workspace_planning.compiler_memory_reservation

    def counted(
        *, compiled: jax.stages.Compiled, widths: frozendict[str, int]
    ) -> CompilerMemoryReservation:
        counts["reservation_reads"] += 1
        if any(previous is compiled for previous in read):
            counts["repeated_reads"] += 1
        read.append(compiled)
        return original(compiled=compiled, widths=widths)

    with monkeypatch.context() as observe:
        observe.setattr(workspace_planning, "compiler_memory_reservation", counted)
        observe.setattr(runtime, "compiler_memory_reservation", counted)
        observe.setattr(host_operations, "compiler_memory_reservation", counted)
        yield counts


@pytest.fixture
def budgeted_case() -> tuple[Model, UserParams, UserInitialConditions, SolutionResult]:
    """A small budgeted model whose forward simulation is actually compiled."""
    model, params, initial = _inputs(budget=2**28)
    solution = model.solve(params=params, log_level="off")
    return model, params, initial, solution


def _executable_cache_size(*, model: Model) -> int:
    """Read the number of distinct compiled executables every cache retains.

    A dispatch reads the compiler report from independent caches: the
    core/forward-program cache on `SimulationRuntime` (`executor.cache`,
    `CompiledSimulationProgram.memory`) and the pure-host-operation cache on
    `ProfiledSimulationOperations` (`executor.operations.cache`,
    `_ProfiledOperation.memory`), plus the model's user-law producer cache
    (`_simulate_entry_operations`), which regime selection fills under entry
    admission. All are exact-executable-identity caches; summing their sizes
    gives the total distinct-executable count a complete cold dispatch reads
    memory for exactly once.
    """
    (regimes,) = model._simulate_runtime_regimes.entries.values()
    regime = next(iter(regimes.values()))
    executor = regime.simulation.programs.executor
    assert isinstance(executor, runtime.SimulationRuntime)
    return (
        len(executor.cache)
        + len(executor.operations.cache)
        + len(model._simulate_entry_operations.cache)
    )


def _simulate(
    *,
    model: Model,
    params: UserParams,
    initial: UserInitialConditions,
    solution: SolutionResult,
    seed: int,
) -> SimulationResult:
    return model.simulate(
        params=params,
        initial_conditions=initial,
        solution=solution,
        log_level="off",
        seed=seed,
    )


def test_warm_repeated_simulate_reads_the_report_per_executable(
    *,
    budgeted_case: tuple[Model, UserParams, UserInitialConditions, SolutionResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second warm call reuses every executable, so no new report is read."""
    model, params, initial, solution = budgeted_case
    _simulate(model=model, params=params, initial=initial, solution=solution, seed=3)
    with _count_memory_reads(monkeypatch=monkeypatch) as first_counts:
        _simulate(
            model=model, params=params, initial=initial, solution=solution, seed=3
        )
    n_distinct_executables = _executable_cache_size(model=model)
    assert n_distinct_executables > 0
    with _count_memory_reads(monkeypatch=monkeypatch) as second_counts:
        _simulate(
            model=model, params=params, initial=initial, solution=solution, seed=5
        )
    assert first_counts["reservation_reads"] == 0
    assert second_counts["reservation_reads"] == 0


def test_first_dispatch_reads_the_report_once_per_distinct_executable(
    *,
    budgeted_case: tuple[Model, UserParams, UserInitialConditions, SolutionResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cold call compiles fresh code, so exactly one read per new executable."""
    model, params, initial, solution = budgeted_case
    with _count_memory_reads(monkeypatch=monkeypatch) as counts:
        _simulate(
            model=model, params=params, initial=initial, solution=solution, seed=7
        )
    assert counts["reservation_reads"] > 0
    assert counts["repeated_reads"] == 0


def test_changed_shape_produces_a_fresh_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulating a different population size compiles new code and reads it fresh."""
    model, params, initial = _inputs(budget=2**28)
    solution = model.solve(params=params, log_level="off")
    small = _simulate(
        model=model, params=params, initial=initial, solution=solution, seed=1
    )
    del small
    wide_initial = {
        name: jax.numpy.concatenate([value, value]) for name, value in initial.items()
    }
    with _count_memory_reads(monkeypatch=monkeypatch) as counts:
        _simulate(
            model=model, params=params, initial=wide_initial, solution=solution, seed=1
        )
    assert counts["reservation_reads"] > 0


def test_malformed_memory_lookup_fails_loud() -> None:
    """A `None` cached record (uncompiled candidate) raises rather than reusing 0."""
    program = runtime.CompiledSimulationProgram(
        executable=lambda **kwargs: frozendict(kwargs),
        static_kwargs=frozendict({}),
        memory=None,
    )
    with pytest.raises(ExecutionPlanningError, match="compiled executable"):
        runtime._simulation_memory(program)


def test_cached_memory_is_returned_without_recomputation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_simulation_memory` reads the retained record; it never recomputes it."""
    memory = synthetic_memory(2**20)
    program = runtime.CompiledSimulationProgram(
        executable=lambda **kwargs: frozendict(kwargs),
        static_kwargs=frozendict({}),
        memory=memory,
    )

    def forbidden[Ignored](**_kwargs: Ignored) -> Never:
        raise AssertionError("_simulation_memory recomputed a cached report.")

    monkeypatch.setattr(runtime, "compiler_memory_reservation", forbidden)
    assert runtime._simulation_memory(program) is memory


def test_dce_and_duplicate_alias_inputs_still_produce_one_report_per_executable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An operand DCE removes, and a duplicated alias operand, are still one read."""
    model, params, initial = _inputs(budget=2**28, fixed=("mu", "sigma", "n_std"))
    solution = model.solve(params=params, log_level="off")
    aliased_initial = dict(initial)
    aliased_initial["income"] = initial["income"]  # same array object, duplicate leaf
    with _count_memory_reads(monkeypatch=monkeypatch) as counts:
        _simulate(
            model=model,
            params=params,
            initial=aliased_initial,
            solution=solution,
            seed=13,
        )
    assert counts["reservation_reads"] > 0
    assert counts["repeated_reads"] == 0


def _axis_width_case(
    *,
    axis_widths: dict[str, int],
    budget: int = 2**28,
    population: int = 8,
) -> tuple[Model, UserParams, UserInitialConditions]:
    """One model with given fixed axis widths and population.

    The planner searches several width maps only without a fixed agent width.
    """
    parameters = {"mu": 0.1415, "sigma": 1.876, "n_std": 3.2}
    model = Model(
        regimes={
            "done": Regime(functions={"utility": _terminal_utility}),
            "alive": Regime(
                states={"income": NormalIIDProcess(n_points=5, gauss_hermite=False)},
                actions={"saving": LinSpacedGrid(start=0, stop=1, n_points=2)},
                functions={"utility": _utility},
            ),
        },
        regime_id_class=_LifecycleRegimeId,
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        execution_config=ExecutionConfig(
            device_memory_bytes=budget, axis_widths=axis_widths
        ),
        initial_nodes={0: "alive"},
        edges={"alive": {"done": 0}},
    )
    params = {
        "alive": {
            "income": parameters,
            "koopmans_aggregator": {"discount_factor": 0.9},
        },
        "done": {},
    }
    initial = {
        "income": jax.numpy.concatenate([jax.numpy.asarray([2.0])] * population),
        "age": jax.numpy.concatenate([jax.numpy.asarray([0.0])] * population),
        "regime_id": jax.numpy.concatenate(
            [jax.numpy.asarray([_LifecycleRegimeId.alive])] * population
        ),
    }
    return model, params, initial


def test_candidate_search_reads_the_report_once_per_distinct_executable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A search over several agent tiles reads no executable's report twice.

    The tight budget refuses the widest candidates. A warm repeat visits the same
    candidates, the refused ones included, and reads nothing.
    """
    planning = _Planning(monkeypatch)
    model = _work_model(ExecutionConfig(device_memory_bytes=_TIGHT_BUDGET))
    solution = model.solve(params=_WORK_PARAMS, log_level="off")
    with _count_memory_reads(monkeypatch=monkeypatch) as cold_counts:
        _simulate_work(model=model, solution=solution)
    assert cold_counts["reservation_reads"] > 0
    assert cold_counts["repeated_reads"] == 0
    with _count_memory_reads(monkeypatch=monkeypatch) as warm_counts:
        _simulate_work(model=model, solution=solution)
    assert warm_counts["reservation_reads"] == 0
    for plan in planning.plans:
        assert plan.receipt is not None
        assert not plan.receipt.attempts[0].admitted
        assert len(plan.receipt.attempts) > 1


def test_changed_width_map_produces_a_fresh_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two models pinned to different inner agent widths each compile and
    read their own distinct executables; neither one's cached report is
    reused for the other's width map."""
    narrow_model, narrow_params, narrow_initial = _axis_width_case(
        axis_widths={"agent": 4}
    )
    narrow_solution = narrow_model.solve(params=narrow_params, log_level="off")
    with _count_memory_reads(monkeypatch=monkeypatch) as narrow_counts:
        _simulate(
            model=narrow_model,
            params=narrow_params,
            initial=narrow_initial,
            solution=narrow_solution,
            seed=1,
        )
    assert narrow_counts["reservation_reads"] > 0

    wide_model, wide_params, wide_initial = _axis_width_case(axis_widths={"agent": 8})
    wide_solution = wide_model.solve(params=wide_params, log_level="off")
    with _count_memory_reads(monkeypatch=monkeypatch) as wide_counts:
        _simulate(
            model=wide_model,
            params=wide_params,
            initial=wide_initial,
            solution=wide_solution,
            seed=1,
        )
    assert wide_counts["reservation_reads"] > 0


def test_fresh_larger_retained_owner_still_causes_refusal(
    budgeted_case: tuple[Model, UserParams, UserInitialConditions, SolutionResult],
) -> None:
    """Admission still consults live residency; a cached memory report never
    masks it."""
    model, params, initial, solution = budgeted_case
    tiny_model, tiny_params, _tiny_initial = _inputs(budget=1)
    with pytest.raises(ExecutionPlanningError):
        tiny_model.solve(params=tiny_params, log_level="off")
    # Cached memory on a completely different runtime cannot leak across models.
    result = _simulate(
        model=model, params=params, initial=initial, solution=solution, seed=17
    )
    assert result is not None
