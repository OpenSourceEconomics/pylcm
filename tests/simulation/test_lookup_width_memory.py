"""Repeated policy lookups do not compile again what ran out of device memory."""

from typing import Unpack

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.simulation.runtime import CompiledSimulationProgram, SimulationRuntime
from lcm import ExecutionConfig, Model
from lcm.exceptions import ExecutionPlanningError
from tests.simulation._callback_types import CandidateCompilation
from tests.simulation.test_budget_lifecycle import (
    _LifecycleRegimeId,
    _stateful_target_model,
)
from tests.test_models.initial_nodes import initial_nodes_of

_N_ROWS = 8


def _budgeted_model() -> Model:
    base = _stateful_target_model()
    return Model(
        edges=base.edges,
        regimes=dict(base.user_regimes),
        ages=base.ages,
        regime_id_class=_LifecycleRegimeId,
        execution_config=ExecutionConfig(device_memory_bytes=2**32),
        initial_nodes=initial_nodes_of(model=base),
    )


def _fail_wide_compiles(
    *, monkeypatch: pytest.MonkeyPatch, widest_agent_width: int
) -> list[int]:
    """Let wider agent blocks run out of device memory; list the failed widths."""
    compile_candidate = SimulationRuntime.compile_candidate
    failed: list[int] = []

    def failing(
        self: SimulationRuntime, **call: Unpack[CandidateCompilation]
    ) -> CompiledSimulationProgram:
        width = call["widths"].get("agent", 1)
        if width > widest_agent_width:
            failed.append(width)
            raise jax.errors.JaxRuntimeError("RESOURCE_EXHAUSTED: Out of memory")
        return compile_candidate(self, **call)

    monkeypatch.setattr(SimulationRuntime, "compile_candidate", failing)
    return failed


def test_a_repeated_lookup_does_not_retry_a_width_that_ran_out_of_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _budgeted_model()
    params = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
    solution = model.solve(params=params, log_level="off")
    states = {"wealth": jnp.linspace(1, 3, _N_ROWS)}
    failed = _fail_wide_compiles(monkeypatch=monkeypatch, widest_agent_width=2)

    first = model.lookup_policy(
        params=params, solution=solution, period=0, regime_name="alive", states=states
    )
    n_failed = len(failed)
    second = model.lookup_policy(
        params=params, solution=solution, period=0, regime_name="alive", states=states
    )

    assert n_failed > 0
    assert len(failed) == n_failed
    np.testing.assert_array_equal(second.value, first.value)


def test_a_lookup_that_fit_at_no_width_is_tried_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Memory may be free again later, so a complete failure is not remembered."""
    model = _budgeted_model()
    params = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
    solution = model.solve(params=params, log_level="off")
    states = {"wealth": jnp.linspace(1, 3, _N_ROWS)}
    with monkeypatch.context() as patch:
        _fail_wide_compiles(monkeypatch=patch, widest_agent_width=0)
        with pytest.raises(ExecutionPlanningError, match="ran out of device memory"):
            model.lookup_policy(
                params=params,
                solution=solution,
                period=0,
                regime_name="alive",
                states=states,
            )

    lookup = model.lookup_policy(
        params=params, solution=solution, period=0, regime_name="alive", states=states
    )

    assert lookup.value.shape[0] == _N_ROWS
