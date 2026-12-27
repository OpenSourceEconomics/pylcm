"""Chunk planning of public simulations: what is profiled, lowered and admitted."""

import logging
import re
from typing import Unpack

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

import _lcm.simulation.chunk_admission as admission
import _lcm.simulation.simulate as simulation
from _lcm.simulation.chunk_planning import (
    ChunkCandidateReceipt,
    OverBudgetStage,
    SimulationChunkPlan,
    SimulationChunkProfile,
    StageBudget,
)
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.runtime import _SimulationCandidateCompiler
from _lcm.utils.logging import LogLevel
from lcm import (
    AgeGrid,
    AgeSpecializedFunction,
    DeterministicTransition,
    ExecutionConfig,
    LinSpacedGrid,
    Model,
    Regime,
    Transition,
    categorical,
)
from lcm.exceptions import ExecutionPlanningError
from lcm.result import SimulationResult
from lcm.solver_api import SolutionResult
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    FloatND,
    ScalarFloat,
    ScalarInt,
    UserFunction,
)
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
        chunks.append(inputs.width)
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


_N_AGENTS = 401
_N_WORKING_PERIODS = 4
# A decision and a transition per working age, one route, and the last decision.
_PROGRAMS_PER_PROFILE = 2 * _N_WORKING_PERIODS + 2
# Below the decision's reservation at the whole population and action product,
# which is above 401 agents * 800 action pairs * 4 bytes.
_TIGHT_BUDGET = 1_200_000
_AMPLE_BUDGET = 2**28
_WORK_PARAMS = {"work": {"koopmans_aggregator": {"discount_factor": 0.95}}}


@categorical(ordered=False)
class _WorkId:
    work: ScalarInt
    done: ScalarInt


def _work_utility(age: float) -> UserFunction:
    """Build a utility whose cost of effort differs by age, so no age shares code."""

    def utility(
        *,
        wealth: ContinuousState,
        consumption: ContinuousAction,
        effort: ContinuousAction,
    ) -> FloatND:
        return jnp.log(consumption) - (1 + age) * effort**2 + 0.01 * wealth

    return utility


def _done_utility(wealth: ContinuousState) -> FloatND:
    return jnp.log(wealth)


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction, effort: ContinuousAction
) -> ContinuousState:
    return 4 + 0.5 * wealth - consumption + effort


def _next_regime(age: ScalarFloat) -> ScalarInt:
    return jnp.where(age < _N_WORKING_PERIODS - 1, _WorkId.work, _WorkId.done)


def _work_model(config: ExecutionConfig) -> Model:
    last = _N_WORKING_PERIODS - 1
    return Model(
        regimes={
            "work": Regime(
                actions={
                    "consumption": LinSpacedGrid(start=0.1, stop=3, n_points=40),
                    "effort": LinSpacedGrid(start=0, stop=1, n_points=20),
                },
                functions={
                    "utility": AgeSpecializedFunction(
                        build=_work_utility, signature=float
                    )
                },
            ),
            "done": Regime(functions={"utility": _done_utility}),
        },
        states={"wealth": LinSpacedGrid(start=1, stop=20, n_points=5)},
        state_transitions={"wealth": _next_wealth},
        ages=AgeGrid(start=0, inclusive_stop=_N_WORKING_PERIODS, step="Y"),
        regime_id_class=_WorkId,
        execution_config=config,
        initial_nodes={0: "work"},
        edges={
            "work": Transition(
                targets={"work": tuple(range(last)), "done": (last,)},
                law=DeterministicTransition(func=_next_regime),
            )
        },
    )


class _Planning:
    """The candidates, lowerings and plans of every simulation in a test."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.lowered: list[str] = []
        self.attempts: list[tuple[ChunkCandidateReceipt, int]] = []
        self.plans: list[SimulationChunkPlan] = []
        lower = _SimulationCandidateCompiler.lower
        profile_candidate = admission._profile_independent_candidate
        plan_chunks = admission._plan_independent_chunks

        # keyword-only-exempt: library-callback=_SimulationCandidateCompiler.lower
        def record_lower(
            compiler: _SimulationCandidateCompiler, widths: frozendict[str, int]
        ) -> jax.stages.Lowered:
            self.lowered.append(compiler.program.name)
            return lower(compiler, widths)

        def record_candidate(
            *,
            profiler: admission._ChunkProfiler,
            n_agents: int,
            widths: frozendict[str, int],
        ) -> tuple[SimulationChunkPlan | None, ChunkCandidateReceipt]:
            before = len(self.lowered)
            plan, receipt = profile_candidate(
                profiler=profiler, n_agents=n_agents, widths=widths
            )
            self.attempts.append((receipt, len(self.lowered) - before))
            return plan, receipt

        def record_plan(
            *, profiler: admission._ChunkProfiler, alignment: int
        ) -> SimulationChunkPlan:
            self.plans.append(plan_chunks(profiler=profiler, alignment=alignment))
            return self.plans[-1]

        monkeypatch.setattr(_SimulationCandidateCompiler, "lower", record_lower)
        monkeypatch.setattr(
            admission, "_profile_independent_candidate", record_candidate
        )
        monkeypatch.setattr(admission, "_plan_independent_chunks", record_plan)


def _simulate_work(
    *,
    model: Model,
    solution: SolutionResult | None = None,
    log_level: LogLevel = "off",
    max_compilation_workers: int = 1,
) -> SimulationResult:
    return model.simulate(
        params=_WORK_PARAMS,
        solution=solution or model.solve(params=_WORK_PARAMS, log_level="off"),
        initial_conditions={
            "wealth": np.linspace(5.0, 15.0, _N_AGENTS),
            "age": np.zeros(_N_AGENTS),
            "regime_id": np.zeros(_N_AGENTS, dtype=np.int32),
        },
        seed=17,
        log_level=log_level,
        max_compilation_workers=max_compilation_workers,
    )


# keyword-only-exempt: library-callback=StageBudget.refuses
def _never_refuses(self: StageBudget, stage: OverBudgetStage) -> bool:
    """Let every candidate be profiled to the end, as the reference."""
    del self, stage
    return False


def test_a_refused_candidate_stops_at_its_first_program_over_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One worker compiles in lowering order, so the first decision ends the pass."""
    planning = _Planning(monkeypatch)
    _simulate_work(
        model=_work_model(ExecutionConfig(device_memory_bytes=_TIGHT_BUDGET))
    )
    refused = [n for receipt, n in planning.attempts if not receipt.admitted]
    admitted = [n for receipt, n in planning.attempts if receipt.admitted]
    assert refused
    assert set(refused) == {1}
    assert max(admitted) == _PROGRAMS_PER_PROFILE


@pytest.mark.parametrize("max_compilation_workers", [1, 3])
def test_stopping_early_selects_the_plan_of_complete_profiles(
    *, monkeypatch: pytest.MonkeyPatch, max_compilation_workers: int
) -> None:
    config = ExecutionConfig(device_memory_bytes=_TIGHT_BUDGET)
    planning = _Planning(monkeypatch)
    _simulate_work(
        model=_work_model(config), max_compilation_workers=max_compilation_workers
    )
    with monkeypatch.context() as complete:
        complete.setattr(StageBudget, "refuses", _never_refuses)
        _simulate_work(model=_work_model(config))
    early, reference = planning.plans
    assert early.receipt is not None
    assert reference.receipt is not None
    assert early.required_bytes == reference.required_bytes
    assert early.profile.axis_widths == reference.profile.axis_widths
    assert [(a.axis_widths, a.admitted) for a in early.receipt.attempts] == [
        (a.axis_widths, a.admitted) for a in reference.receipt.attempts
    ]
    assert not all(a.complete for a in early.receipt.attempts)
    assert all(a.complete for a in reference.receipt.attempts)


def test_a_repeated_call_refuses_the_same_candidates_without_lowering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    planning = _Planning(monkeypatch)
    model = _work_model(ExecutionConfig(device_memory_bytes=_TIGHT_BUDGET))
    _simulate_work(model=model)
    first = [receipt.admitted for receipt, _ in planning.attempts]
    planning.attempts.clear()
    _simulate_work(model=model)
    assert [receipt.admitted for receipt, _ in planning.attempts] == first
    assert not all(first)
    assert {n for _, n in planning.attempts} == {0}


def test_a_refusal_is_logged_with_candidate_program_bytes_and_budget(
    *, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    planning = _Planning(monkeypatch)
    with caplog.at_level(logging.INFO, logger="lcm"):
        _simulate_work(
            model=_work_model(ExecutionConfig(device_memory_bytes=_TIGHT_BUDGET)),
            log_level="progress",
        )
    lines = [m for m in caplog.messages if m.startswith("Simulation chunk refused")]
    refused = [receipt for receipt, _ in planning.attempts if not receipt.admitted]
    assert len(lines) == len(refused) > 0
    device = refused[0].limiting_device
    assert f"{_N_AGENTS} agents at widths {dict(refused[0].axis_widths)}" in lines[0]
    assert f"at least {device.required_bytes} bytes" in lines[0]
    assert f"the budget is {_TIGHT_BUDGET} (" in lines[0]
    assert re.search(
        rf"\(work decision \(period 0, .*\) reserves {device.max_stage_bytes},",
        lines[0],
    )


def test_an_explicit_agent_width_profiles_one_candidate_at_that_extent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    planning = _Planning(monkeypatch)
    result = _simulate_work(
        model=_work_model(
            ExecutionConfig(
                axis_widths={"agent": 200}, device_memory_bytes=_AMPLE_BUDGET
            )
        )
    )
    ((receipt, lowerings),) = planning.attempts
    assert receipt.n_agents == 200
    assert lowerings == len(planning.lowered) == _PROGRAMS_PER_PROFILE
    assert result.plan_summary is not None
    assert result.plan_summary.admitted_chunk_widths == (200, 200, 200)


def test_an_explicit_agent_width_that_does_not_fit_is_refused_without_a_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    planning = _Planning(monkeypatch)
    with pytest.raises(ExecutionPlanningError) as error:
        _simulate_work(
            model=_work_model(
                ExecutionConfig(
                    axis_widths={"agent": _N_AGENTS}, device_memory_bytes=_TIGHT_BUDGET
                )
            )
        )
    ((receipt, lowerings),) = planning.attempts
    assert lowerings == 1
    required = receipt.limiting_device.required_bytes
    assert required > _TIGHT_BUDGET
    assert f"needs at least {required} bytes" in str(error.value)
    assert f"the {_TIGHT_BUDGET}-byte device budget" in str(error.value)
    assert "axis_widths['agent'] fixes this width" in str(error.value)


@pytest.mark.parametrize("axis_widths", [{}, {"agent": 200}, {"agent": 300}])
def test_an_agent_ceiling_bounds_the_outer_chunk_and_keeps_the_panel(
    axis_widths: dict[str, int],
) -> None:
    """The panel is the one of the whole population in one unbudgeted chunk."""
    capped = _simulate_work(
        model=_work_model(
            ExecutionConfig(
                axis_widths=axis_widths,
                axis_width_ceilings={"agent": 200},
                device_memory_bytes=_AMPLE_BUDGET,
            )
        )
    )
    whole = _simulate_work(model=_work_model(ExecutionConfig(device_memory_bytes=None)))
    assert capped.plan_summary is not None
    assert capped.plan_summary.admitted_chunk_widths == (200, 200, 200)
    pd.testing.assert_frame_equal(capped.to_dataframe(), whole.to_dataframe())
