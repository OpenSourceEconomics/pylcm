"""Finite replay executes declared programs without a Cartesian decision."""

import importlib
from functools import partial
from typing import TypedDict, Unpack

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pandas.testing import assert_frame_equal

from _lcm.egm.published_policy import NNBEGMSimPolicy
from _lcm.engine import Regime
from _lcm.execution.core_program import CoreProgram
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.runtime import SimulationRuntime
from _lcm.typing import (
    ActionName,
    FlatRegimeParams,
    PytreeValue,
    QAndFKwargs,
    RegimeName,
    ShapeDtypePytree,
    StateName,
    StateOrActionName,
)
from lcm import ExecutionConfig, Model
from lcm.typing import (
    BoolND,
    FloatND,
    IntND,
    ReferenceName,
    ScalarFloat,
    ScalarInt,
)
from tests.test_models import n_nbegm_discrete_toy as discrete_toy
from tests.test_models import n_nbegm_toy as toy
from tests.test_models.initial_nodes import initial_nodes_of

_replay = importlib.import_module("_lcm.simulation.simulate")


class _FiniteReplayArguments(TypedDict):
    """The `_execute_finite_replay` arguments the legacy coordinator also takes."""

    regime: Regime
    sim_policy: NNBEGMSimPolicy
    states: frozendict[StateOrActionName, FloatND | IntND]
    canonical_states: frozendict[StateName, FloatND | IntND]
    flat_params: FlatRegimeParams
    period: int
    age: ScalarFloat | ScalarInt
    next_regime_to_V_arr: frozendict[RegimeName, FloatND]
    referenced_value_kwargs: QAndFKwargs


def _legacy_finite_replay(
    *,
    n_agents: int,
    memory: SimulationMemory | None,
    **arguments: Unpack[_FiniteReplayArguments],
) -> tuple[
    tuple[frozendict[ActionName, FloatND | IntND], FloatND, BoolND],
    SimulationMemory | None,
]:
    """Use the unchanged pre-program coordinator as the comparison route."""
    actions, values = _replay._replay_nnbegm_candidates(
        optimal_actions=frozendict({}),
        action_names=arguments["regime"].simulation.action_names,
        **arguments,
    )
    return (actions, values, jnp.zeros(n_agents, dtype=bool)), memory


def test_finite_replay_dispatches_reconstruction_and_ranking_programs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observe actual public forward dispatch, not just a solver's metadata."""
    observed = []
    dispatched = []
    original = SimulationRuntime.dispatch

    # keyword-only-exempt: library-callback=SimulationRuntime.dispatch
    def record(
        self: SimulationRuntime,
        *,
        program: CoreProgram,
        arguments: frozendict[ReferenceName, PytreeValue | ShapeDtypePytree],
        period: int,
        n_agents: int,
    ) -> PytreeValue:
        observed.append((program.name, period))
        dispatched.append(program)
        return original(
            self,
            program=program,
            arguments=arguments,
            period=period,
            n_agents=n_agents,
        )

    monkeypatch.setattr(SimulationRuntime, "dispatch", record)
    model = toy.build_model(
        variant="n_nbegm",
        n_periods=2,
        # Unbudgeted: `record` mirrors the plain dispatch signature; budgeted units
        # dispatch with a residency context.
        execution_config=ExecutionConfig(
            axis_widths={"agent": 1}, device_memory_bytes=None
        ),
    )
    result = model.simulate(
        params={"discount_factor": 0.95},
        initial_conditions={
            "wealth": np.array([1.0467, 4.3]),
            "illiquid": np.array([2.04, 1.37]),
            "age": np.array([20.0, 20.0]),
            "regime_id": np.zeros(2, dtype=np.int32),
        },
        log_level="off",
        seed=17,
    )
    rows = result.to_dataframe().query("regime_name == 'alive' and period == 0")
    assert len(rows) == 2
    assert np.isfinite(rows["value"]).all()
    assert ("simulate_policy_prepare", 0) in observed
    assert ("simulate_policy_rank", 0) in observed
    # The agents start in `alive`, whose finite replay runs no Cartesian
    # decision; the terminal `dead` regime is also solved at period 0 and runs
    # its own.
    dead_decisions = {
        id(program)
        for program in model._regimes["dead"].simulation.programs.decision.values()
    }
    assert all(
        id(program) in dead_decisions
        for program in dispatched
        if program.name == "simulate_decision"
    )


@pytest.mark.parametrize("discrete", [False, True])
def test_planned_replay_preserves_public_legacy_frames(
    *, monkeypatch: pytest.MonkeyPatch, discrete: bool
) -> None:
    """Real fixed-parameter and discrete routes keep the declared choices."""
    factory = discrete_toy if discrete else toy
    base = factory.build_model(variant="n_nbegm", n_periods=2)
    model = Model(
        edges=base.edges,
        regimes=base.user_regimes,
        ages=base.ages,
        regime_id_class=toy.RegimeId,
        fixed_params=base.fixed_params,
        execution_config=ExecutionConfig(axis_widths={"agent": 1}),
        initial_nodes=initial_nodes_of(model=base),
    )
    params = {"discount_factor": 0.95}
    if discrete:
        params["premium"] = 0.25
    solution = model.solve(params=params, log_level="off")
    initial = {
        "wealth": np.array([4.3, 11.7]),
        "illiquid": np.array([1.37, 6.6]),
        "age": np.array([20.0, 20.0]),
        "regime_id": np.zeros(2, dtype=np.int32),
    }
    simulate = partial(
        model.simulate,
        params=params,
        solution=solution,
        initial_conditions=initial,
        log_level="off",
        seed=17,
    )
    planned = simulate().to_dataframe(use_categorical_codes=True)
    monkeypatch.setattr(_replay, "_execute_finite_replay", _legacy_finite_replay)
    legacy = simulate().to_dataframe(use_categorical_codes=True)
    dtype = np.float64 if jax.config.x64_enabled else np.float32
    tolerance = float(8 * np.finfo(dtype).eps)
    assert_frame_equal(planned, legacy, rtol=tolerance, atol=tolerance)
