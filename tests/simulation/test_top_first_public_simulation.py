"""A supported-stack integration witness for one-profile independent admission."""

from typing import Unpack

import jax
import jax.numpy as jnp
import pytest

import _lcm.simulation.chunk_admission as admission
import _lcm.simulation.simulate as simulation
from _lcm.simulation.chunk_planning import SimulationChunkProfile
from _lcm.simulation.memory import SimulationMemory
from lcm import ExecutionConfig, Model
from tests.simulation._callback_types import (
    ChunkResults,
    WidthProfileInputs,
)
from tests.simulation.test_budget_lifecycle import (
    _LifecycleRegimeId,
    _stateful_target_model,
)
from tests.test_models.initial_nodes import initial_nodes_of


def test_full_cohort_is_profiled_once_before_dispatch_on_each_public_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _stateful_target_model()
    model = Model(
        edges=base.edges,
        regimes=dict(base.user_regimes),
        ages=base.ages,
        regime_id_class=_LifecycleRegimeId,
        execution_config=ExecutionConfig(
            devices=(jax.devices()[0].id,),
            axis_widths={"agent": 2},
            device_memory_bytes=2**32,
        ),
        initial_nodes=initial_nodes_of(model=base),
    )
    params = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
    solution = model.solve(params=params, log_level="off")
    profiles: list[int] = []
    chunks: list[int] = []
    profile_widths = admission._ChunkProfiler.profile_widths
    run_chunk = simulation._simulate_agent_chunk

    def observe_profile(
        self: admission._ChunkProfiler, **kwargs: Unpack[WidthProfileInputs]
    ) -> SimulationChunkProfile:
        profiles.append(kwargs["n_agents"])
        return profile_widths(self, **kwargs)

    def observe_chunk(
        *, inputs: simulation.AgentChunkInputs, memory: SimulationMemory | None
    ) -> ChunkResults:
        # A whole-shape profile must finish before this numerical execution starts.
        assert len(profiles) == len(chunks) + 1
        chunks.append(int(inputs.initial_regime_ids.shape[0]))
        return run_chunk(inputs=inputs, memory=memory)

    monkeypatch.setattr(admission._ChunkProfiler, "profile_widths", observe_profile)
    monkeypatch.setattr(simulation, "_simulate_agent_chunk", observe_chunk)
    for _ in range(2):
        result = model.simulate(
            params=params,
            solution=solution,
            initial_conditions={
                "wealth": jnp.linspace(1, 3, 7),
                "age": jnp.zeros(7),
                "regime_id": jnp.full(7, _LifecycleRegimeId.alive, dtype=jnp.int32),
            },
            seed=17,
            log_level="off",
        )
        assert result.n_agents == 7
        del result
    # Compiled programs may be reused; current-call admission is never skipped.
    assert profiles == [7, 7]
    assert chunks == [7, 7]
