"""A real public call cannot narrow away its complete retained CPU result bank."""

import dataclasses
from typing import Never

import jax
import jax.numpy as jnp
import pytest

import _lcm.simulation.simulate as simulation
from _lcm.simulation.chunk_admission import _ChunkProfiler
from _lcm.simulation.chunk_planning import SimulationChunkProfile
from _lcm.simulation.memory import SimulationMemory
from lcm import ExecutionConfig, Model
from lcm.exceptions import ExecutionPlanningError
from tests.simulation._callback_types import ChunkResults
from tests.simulation.test_budget_lifecycle import (
    _LifecycleRegimeId,
    _stateful_target_model,
)
from tests.test_models.initial_nodes import initial_nodes_of


def test_public_chunk_selection_refuses_the_irreducible_retained_output_floor(
    *,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every candidate map at the anchor is profiled before any chunk starts."""
    model = _stateful_target_model()
    params = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
    initial = {
        "wealth": jnp.linspace(1, 3, 64),
        "age": jnp.zeros(64),
        "regime_id": jnp.full(64, _LifecycleRegimeId.alive, dtype=jnp.int32),
    }
    solution = model.solve(params=params, log_level="off")
    full_chunks: list[int] = []
    run_chunk = simulation._simulate_agent_chunk

    def observe_chunk(
        *, inputs: simulation.AgentChunkInputs, memory: SimulationMemory | None
    ) -> ChunkResults:
        full_chunks.append(inputs.initial_regime_ids.shape[0])
        return run_chunk(inputs=inputs, memory=memory)

    with monkeypatch.context() as capture:
        capture.setattr(simulation, "_simulate_agent_chunk", observe_chunk)
        expected = model.simulate(
            params=params,
            solution=solution,
            initial_conditions=initial,
            seed=3,
            log_level="off",
        )
    assert full_chunks == [64]
    # Independent publication-slot oracle: every field of every retained record,
    # including rows outside a regime's current membership, is a future slot.
    output_slots = sum(
        leaf.nbytes
        for periods in expected.raw_results.values()
        for record in periods.values()
        for leaf in jax.tree.leaves(
            tuple(getattr(record, field.name) for field in dataclasses.fields(record))
        )
    )
    budgeted = Model(
        edges=model.edges,
        regimes=dict(model.user_regimes),
        ages=model.ages,
        regime_id_class=_LifecycleRegimeId,
        execution_config=ExecutionConfig(device_memory_bytes=output_slots - 1),
        initial_nodes=initial_nodes_of(model=model),
    )
    budgeted_solution = budgeted.solve(params=params, log_level="off")
    candidates: list[int] = []
    profile_widths = _ChunkProfiler.profile_widths

    # keyword-only-exempt: library-callback=_ChunkProfiler.profile_widths
    def observe_profile(
        self: _ChunkProfiler, *, n_agents: int, widths: frozendict[str, int]
    ) -> SimulationChunkProfile:
        candidates.append(n_agents)
        return profile_widths(self, n_agents=n_agents, widths=widths)

    def forbid_chunk[Ignored](**_call: Ignored) -> Never:
        raise AssertionError("A chunk allocated before its retained output bank fit")

    monkeypatch.setattr(_ChunkProfiler, "profile_widths", observe_profile)
    monkeypatch.setattr(simulation, "_simulate_agent_chunk", forbid_chunk)
    with pytest.raises(ExecutionPlanningError, match="no anchor map fits"):
        budgeted.simulate(
            params=params,
            solution=budgeted_solution,
            initial_conditions=initial,
            seed=3,
            log_level="off",
        )
    # The irreducible output floor is chunk-size invariant, so the top-first
    # planner tries both anchor maps (full, then bootstrap) and gives up
    # rather than sweeping smaller extents that could never help.
    assert candidates == [64, 64]
