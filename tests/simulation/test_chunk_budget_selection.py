"""Budgeted public chunks are admitted abstractly before padding or execution."""

from typing import Never, Unpack

import jax.numpy as jnp
import pytest

import _lcm.simulation.simulate as simulation
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.runtime import CompiledSimulationProgram, SimulationRuntime
from lcm import ExecutionConfig, Model
from tests.simulation._callback_types import RuntimePreparation
from tests.simulation.test_budget_lifecycle import (
    _LifecycleRegimeId,
    _stateful_target_model,
)
from tests.test_models.initial_nodes import initial_nodes_of


@pytest.mark.parametrize("count", [1, 6])
def test_budgeted_public_chunks_prepare_without_real_prewarm_templates(
    *, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    base = _stateful_target_model()
    model = Model(
        edges=base.edges,
        regimes=dict(base.user_regimes),
        ages=base.ages,
        regime_id_class=_LifecycleRegimeId,
        execution_config=ExecutionConfig(
            axis_widths={"agent": 2}, device_memory_bytes=2**32
        ),
        initial_nodes=initial_nodes_of(model=base),
    )
    params = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
    solution = model.solve(params=params, log_level="off")
    abstract_preparations: list[int] = []
    chunk_sizes: list[int] = []
    prepare = SimulationRuntime.prepare_abstract
    run_chunk = simulation._simulate_agent_chunk

    def observe_abstract(
        self: SimulationRuntime, **call: Unpack[RuntimePreparation]
    ) -> CompiledSimulationProgram:
        abstract_preparations.append(call["n_agents"])
        return prepare(self, **call)

    def observe_chunk(
        *,
        inputs: simulation.AgentChunkInputs,
        memory: SimulationMemory | None,
    ) -> simulation.ChunkOutcome:
        assert abstract_preparations, (
            "The whole chunk was dispatched before abstract admission"
        )
        chunk_sizes.append(inputs.width)
        return run_chunk(inputs=inputs, memory=memory)

    def forbid_real_templates[Ignored](*_args: Ignored, **_kwargs: Ignored) -> Never:
        raise AssertionError("Budgeted chunk planning entered real-template prewarm")

    monkeypatch.setattr(SimulationRuntime, "prepare_abstract", observe_abstract)
    monkeypatch.setattr(SimulationRuntime, "prepare", forbid_real_templates)
    monkeypatch.setattr(simulation, "_simulate_agent_chunk", observe_chunk)
    result = model.simulate(
        params=params,
        solution=solution,
        initial_conditions={
            "wealth": jnp.linspace(1, 3, count),
            "age": jnp.zeros(count),
            "regime_id": jnp.full(count, _LifecycleRegimeId.alive, dtype=jnp.int32),
        },
        seed=17,
        log_level="off",
    )
    assert result.n_agents == count
    # The fixed width of two, or everyone if fewer.
    width = min(2, count)
    assert chunk_sizes == [width] * (count // width)
    assert set(abstract_preparations) == {width}
