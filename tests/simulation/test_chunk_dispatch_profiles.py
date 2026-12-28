"""The complete public profile prepares the same stages actual chunks dispatch."""

import importlib
from typing import Literal, Unpack, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import _lcm.simulation.simulate as simulation
from _lcm.params.edges import regime_kernel_params
from _lcm.simulation import chunk_admission
from _lcm.simulation.chunk_planning import SimulationChunkPlan
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.program_types import GATE_FOLD_PROGRAM, GATE_ROUTE_PROGRAM
from _lcm.simulation.runtime import CompiledSimulationProgram, SimulationRuntime
from _lcm.simulation.transitions import _advance_states_for_agents
from _lcm.solution.artifacts import OwnedSolutionView
from lcm import (
    DiscreteGrid,
    ExecutionConfig,
    Model,
    Regime,
    categorical,
)
from lcm.ages import AgeGrid
from lcm.typing import (
    DiscreteState,
    ScalarInt,
)
from tests.conftest import PrepareMaterializedKwargs
from tests.simulation import test_shock_paths as shocks
from tests.simulation._callback_types import ChunkResults
from tests.simulation.test_budget_lifecycle import (
    _LifecycleRegimeId,
    _stateful_target_model,
)
from tests.solution.test_period_target_value_reads import _gated_model, _GatedRegimeId
from tests.test_models.initial_nodes import initial_nodes_of


@categorical(ordered=False)
class _Flag:
    zero: ScalarInt
    one: ScalarInt


def _flag_utility(flag: DiscreteState) -> jax.Array:
    return flag + 1.0


def _promote_flag(flag: DiscreteState) -> jax.Array:
    return flag.astype(jnp.int64)


def _keep_flag(flag: DiscreteState) -> jax.Array:
    return flag


def test_profile_preserves_same_kind_categorical_storage_dtype(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same-kind integer updates retain the carrier's canonical integer storage."""
    model = Model(
        regimes={
            "done": Regime(functions={"utility": _flag_utility}),
            "alive": Regime(functions={"utility": _flag_utility}),
        },
        states={"flag": DiscreteGrid(category_class=_Flag)},
        state_transitions={
            "flag": _promote_flag if jax.config.x64_enabled else _keep_flag
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_LifecycleRegimeId,
        execution_config=ExecutionConfig(device_memory_bytes=2**32),
        initial_nodes={0: "alive"},
        edges={"alive": {"done": 0}},
    )
    params = {"discount_factor": 0.0}
    solution = model.solve(params=params, log_level="off")
    start_counts: list[tuple[SimulationRuntime, int]] = []
    run_chunk = simulation._simulate_agent_chunk

    def observe_chunk(
        *, inputs: simulation.AgentChunkInputs, memory: SimulationMemory | None
    ) -> ChunkResults:
        runtime = next(iter(inputs.regimes.values())).simulation.programs.executor
        assert isinstance(runtime, SimulationRuntime)
        start_counts.append((runtime, len(runtime.cache)))
        return run_chunk(inputs=inputs, memory=memory)

    monkeypatch.setattr(simulation, "_simulate_agent_chunk", observe_chunk)
    result = model.simulate(
        params=params,
        solution=solution,
        initial_conditions={
            "flag": jnp.asarray([0, 1], dtype=jnp.int32),
            "age": jnp.zeros(2),
            "regime_id": jnp.full(2, _LifecycleRegimeId.alive, dtype=jnp.int32),
        },
        seed=3,
        log_level="off",
    )
    assert result.raw_results["done"][1].states["flag"].dtype == jnp.int32
    assert start_counts
    assert all(count == len(runtime.cache) for runtime, count in start_counts), (
        "Promoted consumers compiled only after the outer admission"
    )


def test_unit_profile_uses_real_merged_carrier_descriptors() -> None:
    """Metadata follows actual cross-kind merge outputs, without grid-dtype guesses."""

    model = _stateful_target_model()
    params = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
    solution = model.solve(params=params, log_level="off")
    regimes = model._runtime_regimes_for_shape(compile_batch_size=2)
    runtime = next(iter(regimes.values())).simulation.programs.executor
    assert isinstance(runtime, SimulationRuntime)
    layout = jax.sharding.make_single_device_sharding(runtime.agent_devices[0])
    before = frozendict(
        {
            name: frozendict(
                {"wealth": jax.ShapeDtypeStruct((2,), jnp.int32, sharding=layout)}
            )
            for name in regimes
        }
    )
    updates = frozendict(
        {
            name: frozendict(
                {"wealth": jax.ShapeDtypeStruct((2,), jnp.float32, sharding=layout)}
            )
            for name in regimes
        }
    )
    merge = runtime.operations.prepare_abstract(
        function=_advance_states_for_agents,
        arguments=frozendict(
            {
                "states_per_regime": before,
                "next_states_per_regime": updates,
                "agent_indices": jax.ShapeDtypeStruct((2,), jnp.bool_, sharding=layout),
            }
        ),
        agent_arg_names=(
            "states_per_regime",
            "next_states_per_regime",
            "agent_indices",
        ),
        devices=runtime.agent_devices,
    )
    columns = merge.executable.out_info["alive"]
    assert columns["wealth"].dtype == jnp.float32
    flat_params = model._process_params(params=params)
    base_spaces = frozendict(
        {
            name: each.solution.state_action_space(
                regime_params=regime_kernel_params(
                    flat_params=flat_params, regime_name=name
                )
            )
            for name, each in regimes.items()
        }
    )
    unit = getattr(
        importlib.import_module("_lcm.simulation.forward_program_profiles"),
        "profile_forward_unit",
        None,
    )
    assert callable(unit), (
        "Forward metadata needs a unit boundary consuming the actual current carrier"
    )
    engine_view = cast("OwnedSolutionView", solution._engine_view)
    profiles, _ = unit(
        runtime=runtime,
        regimes=regimes,
        regime=regimes["alive"],
        name="alive",
        period=0,
        flat_params=flat_params,
        base=base_spaces["alive"],
        base_spaces=base_spaces,
        values=engine_view.values,
        ages=model.ages,
        n_agents=2,
        widths=frozendict({"agent": 2}),
        columns=columns,
        ordinary_key=jax.ShapeDtypeStruct((), jax.random.key(0).dtype, sharding=layout),
        taste_key=None,
    )
    wealth = profiles["decision"].arguments["wealth"]
    assert wealth.dtype == columns["wealth"].dtype
    assert wealth.shape == columns["wealth"].shape
    assert wealth.sharding == columns["wealth"].sharding


def test_profiled_public_chunks_need_no_additional_core_compilation(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _stateful_target_model()
    model = Model(
        edges=base.edges,
        regimes=dict(base.user_regimes),
        ages=base.ages,
        regime_id_class=_LifecycleRegimeId,
        execution_config=ExecutionConfig(
            axis_widths=frozendict({"agent": 2}), device_memory_bytes=2**32
        ),
        initial_nodes=initial_nodes_of(model=base),
    )
    params = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
    solution = model.solve(params=params, log_level="off")
    before: list[tuple[SimulationRuntime, int]] = []
    actual_chunk = simulation._simulate_agent_chunk

    def observe_chunk(
        *, inputs: simulation.AgentChunkInputs, memory: SimulationMemory | None
    ) -> ChunkResults:
        runtime = next(iter(inputs.regimes.values())).simulation.programs.executor
        assert isinstance(runtime, SimulationRuntime)
        before.append((runtime, len(runtime.cache)))
        return actual_chunk(inputs=inputs, memory=memory)

    monkeypatch.setattr(simulation, "_simulate_agent_chunk", observe_chunk)
    result = model.simulate(
        params=params,
        solution=solution,
        initial_conditions={
            "wealth": jnp.linspace(1, 3, 5),
            "age": jnp.zeros(5),
            "regime_id": jnp.full(5, _LifecycleRegimeId.alive, dtype=jnp.int32),
        },
        seed=17,
        log_level="debug",
    )
    assert result.n_agents == 5
    # Five agents in chunks of two.
    assert len(before) == 3
    assert all(count == len(runtime.cache) for runtime, count in before)


def test_nongated_chunk_does_not_allocate_an_unused_edge_age(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _stateful_target_model()
    params = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
    solution = model.solve(params=params, log_level="off")
    actual_chunk = simulation._simulate_agent_chunk
    active = [False]
    get_age = AgeGrid.period_to_age

    # keyword-only-exempt: library-callback=AgeGrid.period_to_age
    def guarded_age(self: AgeGrid, period: int) -> int | float:
        assert not active[0], (
            "Nongated chunk allocated the unused next-edge age outside admission"
        )
        return get_age(self, period)

    def observe_chunk(
        *, inputs: simulation.AgentChunkInputs, memory: SimulationMemory | None
    ) -> ChunkResults:
        active[0] = True
        try:
            return actual_chunk(inputs=inputs, memory=memory)
        finally:
            active[0] = False

    monkeypatch.setattr(AgeGrid, "period_to_age", guarded_age)
    monkeypatch.setattr(simulation, "_simulate_agent_chunk", observe_chunk)
    result = model.simulate(
        params=params,
        solution=solution,
        initial_conditions={
            "wealth": jnp.asarray([1.0, 2.0]),
            "age": jnp.zeros(2),
            "regime_id": jnp.full(2, _LifecycleRegimeId.alive, dtype=jnp.int32),
        },
        seed=17,
        log_level="off",
    )
    assert result.n_agents == 2


class _Dispatches:
    """Every budgeted program call of a test, and whether its plan charged it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.plans: list[SimulationChunkPlan] = []
        self.calls: list[tuple[str, bool]] = []
        plan_chunks = chunk_admission._plan_independent_chunks
        prepare = SimulationRuntime._prepare_materialized

        def record_plan(
            *, profiler: chunk_admission._ChunkProfiler, alignment: int
        ) -> SimulationChunkPlan:
            self.plans.append(plan_chunks(profiler=profiler, alignment=alignment))
            return self.plans[-1]

        def record_call(
            runtime: SimulationRuntime, **call: Unpack[PrepareMaterializedKwargs]
        ) -> CompiledSimulationProgram:
            compiled = prepare(runtime, **call)
            if call.get("residency") is not None:
                self.calls.append(
                    (
                        call["program"].name,
                        any(
                            stage.executable is compiled.executable
                            for stage in self.plans[-1].profile.stages
                        ),
                    )
                )
            return compiled

        monkeypatch.setattr(chunk_admission, "_plan_independent_chunks", record_plan)
        monkeypatch.setattr(SimulationRuntime, "_prepare_materialized", record_call)

    @property
    def uncharged(self) -> set[str]:
        """The programs that ran without a stage in the selected profile."""
        return {name for name, charged in self.calls if not charged}


@pytest.mark.parametrize("axis_widths", [{}, {"agent": 1}, {"agent": 2}])
def test_the_selected_profile_charges_both_gate_programs(
    *, monkeypatch: pytest.MonkeyPatch, axis_widths: dict[str, int]
) -> None:
    """The fold and the route run at the chunk's extent, a padded chunk included."""
    model = _gated_model(
        ExecutionConfig(axis_widths=axis_widths, device_memory_bytes=2**30)
    )
    solution = model.solve(params={"discount_factor": 0.95}, log_level="off")
    dispatches = _Dispatches(monkeypatch)
    model.simulate(
        params={"discount_factor": 0.95},
        solution=solution,
        initial_conditions={
            "regime_id": jnp.full(3, _GatedRegimeId.src, dtype=jnp.int32),
            "age": jnp.zeros(3),
            "wealth": jnp.array([1.0, 4.5, 2.0]),
            "health": jnp.array([1, 0, 1]),
        },
        seed=3,
        log_level="off",
    )
    assert {GATE_FOLD_PROGRAM, GATE_ROUTE_PROGRAM} <= {
        name for name, _ in dispatches.calls
    }
    assert dispatches.uncharged == set()


@pytest.mark.parametrize("first", ["drawn", "supplied"])
def test_a_kept_profile_is_not_used_for_the_other_kind_of_shock(
    *, monkeypatch: pytest.MonkeyPatch, first: Literal["drawn", "supplied"]
) -> None:
    """A transition that draws its shock and one that reads it are two programs."""
    model = shocks._model(execution=ExecutionConfig(device_memory_bytes=2**30))
    params = {"discount_factor": 0.9}
    solution = model.solve(params=params, log_level="off")
    paths = {"shock": np.array([1.0, -1.0, 2.0])}
    dispatches = _Dispatches(monkeypatch)
    for shock_paths in (None, paths) if first == "drawn" else (paths, None):
        model.simulate(
            params=params,
            solution=solution,
            initial_conditions=shocks._initial(),
            shock_paths=shock_paths,
            seed=3,
            log_level="off",
        )
    assert len(dispatches.plans) == 2
    assert dispatches.uncharged == set()


def test_a_kept_profile_is_not_used_under_another_trace_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A trace setting changes the compiled programs, so it changes the profile."""
    model = shocks._model(execution=ExecutionConfig(device_memory_bytes=2**30))
    params = {"discount_factor": 0.9}
    solution = model.solve(params=params, log_level="off")
    dispatches = _Dispatches(monkeypatch)
    for precision in ("float32", "highest"):
        with jax.default_matmul_precision(precision):
            model.simulate(
                params=params,
                solution=solution,
                initial_conditions=shocks._initial(),
                seed=3,
                log_level="off",
            )
    assert len(dispatches.plans) == 2
    assert dispatches.uncharged == set()
