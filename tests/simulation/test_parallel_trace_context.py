"""Chunk planning traces under the caller's scoped JAX trace settings.

JAX keeps settings such as dtype promotion, matmul precision and x64 in
thread-local state. Chunk planning lowers every forward program on the calling
thread and hands only compilation to the worker pool, so a simulation that is
valid under the caller's scoped settings simulates the same panel for every
worker count, and every program is traced under the caller's settings.
"""

import contextvars
import logging
import re
import threading
from collections.abc import Callable, Generator, Hashable, Sequence
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from typing import Never, NotRequired, TypedDict, Unpack

import jax
import jax.numpy as jnp
import pandas as pd
import pytest

from _lcm.solution import backward_induction
from _lcm.solution.backward_induction import (
    CompilationWave,
    ExecutableCache,
    close_lowered_wave,
)
from lcm import (
    AgeGrid,
    LinSpacedGrid,
    Model,
    Regime,
    categorical,
)
from lcm.exceptions import ExecutionPlanningError
from lcm.execution import ExecutionConfig
from lcm.solver_api import SolutionResult
from lcm.typing import ContinuousAction, ContinuousState, FloatND, RegimeName, ScalarInt
from tests.execution._jax_callback_types import (
    CompileOptions,
    CompilerOptions,
    LowerOptions,
)
from tests.solution.test_pipelined_lowering import _CompileKwargs

type TraceSettings = tuple[str, str | None, bool]
type TraceObservation = tuple[int, str, str, str | None, bool]


class _PanelRow(TypedDict):
    agent_id: int
    period: int
    regime_name: RegimeName
    wealth: float
    value: float
    saving: NotRequired[float]


_PARAMS = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}

_CALLER_TOKEN = contextvars.ContextVar("caller_token", default="outside")


@categorical(ordered=False)
class _RegimeId:
    alive: ScalarInt
    done: ScalarInt


def _utility(*, wealth: ContinuousState, saving: ContinuousAction) -> FloatND:
    # A strongly typed int32 operand traces only under standard promotion.
    return wealth + saving + jnp.asarray(1, dtype=jnp.int32)


def _terminal_utility(wealth: ContinuousState) -> FloatND:
    return wealth


def _next_wealth(*, wealth: ContinuousState, saving: ContinuousAction) -> FloatND:
    return wealth + saving


def _model() -> Model:
    return Model(
        regimes={
            "done": Regime(functions={"utility": _terminal_utility}),
            "alive": Regime(
                functions={"utility": _utility},
                actions={"saving": LinSpacedGrid(start=1, stop=2, n_points=2)},
            ),
        },
        states={"wealth": LinSpacedGrid(start=1, stop=5, n_points=5)},
        state_transitions={"wealth": _next_wealth},
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_RegimeId,
        execution_config=ExecutionConfig(device_memory_bytes=2**32),
        initial_nodes={0: "alive"},
        edges={"alive": {"done": 0}},
    )


def _initial_wealths(*, population: int, reverse: bool) -> list[float]:
    wealths = [float(1 + agent % 3) for agent in range(population)]
    return wealths[::-1] if reverse else wealths


def _simulate_panels(
    *, workers: int, population: int, seed: int, reverse: bool, repeats: int
) -> list[pd.DataFrame]:
    """Solve serially, then simulate `repeats` times on one fresh model."""
    model = _model()
    wealths = _initial_wealths(population=population, reverse=reverse)
    initial = {
        "wealth": jnp.asarray(wealths),
        "age": jnp.zeros(population),
        "regime_id": jnp.full(population, _RegimeId.alive, dtype=jnp.int32),
    }
    solution = model.solve(params=_PARAMS, log_level="off", max_compilation_workers=1)
    return [
        model.simulate(
            params=_PARAMS,
            initial_conditions=initial,
            solution=solution,
            log_level="off",
            max_compilation_workers=workers,
            seed=seed,
        ).to_dataframe(use_categorical_codes=True)
        for _ in range(repeats)
    ]


def _simulate_under_scoped_standard_promotion(
    *, workers: int, population: int, seed: int, reverse: bool, repeats: int
) -> list[pd.DataFrame]:
    """Simulate with strict promotion process-wide and standard promotion scoped."""
    previous = jax.config.jax_numpy_dtype_promotion
    try:
        jax.config.update("jax_numpy_dtype_promotion", "strict")
        with jax.numpy_dtype_promotion("standard"):
            return _simulate_panels(
                workers=workers,
                population=population,
                seed=seed,
                reverse=reverse,
                repeats=repeats,
            )
    finally:
        jax.config.update("jax_numpy_dtype_promotion", previous)


def _reference_rows(wealths: Sequence[float]) -> list[_PanelRow]:
    """Return the panel rows of the two-period economy in exact arithmetic.

    With discount factor zero, saving in {1, 2}, utility `w + a + 1`, next wealth
    `w + a` and terminal utility `w`, saving 2 is the unique optimum for every
    initial wealth in [1, 3]; next wealth then stays on the model's grid.
    """
    rows: list[_PanelRow] = []
    for agent, value in enumerate(wealths):
        wealth = Fraction(value)
        utility, saving = max((wealth + action + 1, action) for action in (1, 2))
        rows.append(
            {
                "agent_id": agent,
                "period": 0,
                "regime_name": "alive",
                "wealth": float(wealth),
                "saving": float(saving),
                "value": float(utility),
            }
        )
        rows.append(
            {
                "agent_id": agent,
                "period": 1,
                "regime_name": "done",
                "wealth": float(wealth + saving),
                "value": float(wealth + saving),
            }
        )
    return rows


_CASES = [
    pytest.param(2, 3, 0, False, id="two_workers"),
    pytest.param(4, 7, 1, True, id="four_workers_reversed"),
]


@pytest.mark.parametrize(("workers", "population", "seed", "reverse"), _CASES)
def test_parallel_planning_under_scoped_promotion_simulates_the_serial_panel(
    *, workers: int, population: int, seed: int, reverse: bool
) -> None:
    """Cold and warm parallel-planned panels equal the serial panel exactly."""
    (serial,) = _simulate_under_scoped_standard_promotion(
        workers=1, population=population, seed=seed, reverse=reverse, repeats=1
    )
    parallel = _simulate_under_scoped_standard_promotion(
        workers=workers, population=population, seed=seed, reverse=reverse, repeats=2
    )
    pd.testing.assert_frame_equal(
        pd.concat(parallel, ignore_index=True),
        pd.concat([serial, serial], ignore_index=True),
        check_exact=True,
    )


@pytest.mark.parametrize(
    ("workers", "population", "seed", "reverse"),
    [pytest.param(1, 1, 0, False, id="serial"), *_CASES],
)
def test_parallel_planning_under_scoped_promotion_matches_the_exact_reference(
    *, workers: int, population: int, seed: int, reverse: bool
) -> None:
    """Every simulated row equals the exact-arithmetic optimum of its agent."""
    (panel,) = _simulate_under_scoped_standard_promotion(
        workers=workers, population=population, seed=seed, reverse=reverse, repeats=1
    )
    actual = panel.sort_values(["agent_id", "period"]).to_dict("records")
    expected = _reference_rows(_initial_wealths(population=population, reverse=reverse))
    mismatches = [
        (row, target)
        for row, target in zip(actual, expected, strict=True)
        if any(row[name] != value for name, value in target.items())
    ]
    assert (len(actual), mismatches) == (len(expected), [])


@contextmanager
def _scoped_settings(*, setting: str) -> Generator[TraceSettings]:
    """Scope JAX trace settings that differ from the process-wide ones.

    Yields the effective promotion, matmul precision and x64 inside the scope.
    Process-wide promotion is strict whenever standard promotion is scoped, so the
    model's utility traces only under the scoped setting.
    """
    old_promotion = jax.config.jax_numpy_dtype_promotion
    old_precision = jax.config.jax_default_matmul_precision
    old_x64 = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_default_matmul_precision", "default")
        with ExitStack() as stack:
            if setting in ("promotion", "combined"):
                jax.config.update("jax_numpy_dtype_promotion", "strict")
                stack.enter_context(jax.numpy_dtype_promotion("standard"))
            if setting in ("precision", "combined"):
                stack.enter_context(jax.default_matmul_precision("highest"))
            if setting in ("x64", "combined"):
                stack.enter_context(jax.enable_x64(not old_x64))
            yield (
                jax.config.jax_numpy_dtype_promotion,
                jax.config.jax_default_matmul_precision,
                jax.config.jax_enable_x64,
            )
    finally:
        jax.config.update("jax_numpy_dtype_promotion", old_promotion)
        jax.config.update("jax_default_matmul_precision", old_precision)


def _simulate_recording_traces(
    *, monkeypatch: pytest.MonkeyPatch, workers: int
) -> list[TraceObservation]:
    """Solve serially, then simulate with `workers` compile threads.

    Returns, for every program lowered by the simulation, the lowering thread,
    the caller's context token and the effective JAX trace settings there. JAX
    traces a program on the thread that lowers it.
    """
    model = _model()
    solution = model.solve(params=_PARAMS, log_level="off", max_compilation_workers=1)
    traces: list[TraceObservation] = []
    lower_body = jax.stages.Traced.lower

    def record_and_lower(
        self: jax.stages.Traced, *args: Never, **kwargs: Unpack[LowerOptions]
    ) -> jax.stages.Lowered:
        traces.append(
            (
                threading.get_ident(),
                _CALLER_TOKEN.get(),
                jax.config.jax_numpy_dtype_promotion,
                jax.config.jax_default_matmul_precision,
                jax.config.jax_enable_x64,
            )
        )
        return lower_body(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(jax.stages.Traced, "lower", record_and_lower)
        model.simulate(
            params=_PARAMS,
            initial_conditions={
                "wealth": jnp.asarray([1.0, 2.0, 3.0]),
                "age": jnp.zeros(3),
                "regime_id": jnp.full(3, _RegimeId.alive, dtype=jnp.int32),
            },
            solution=solution,
            log_level="off",
            max_compilation_workers=workers,
            seed=0,
        )
    return traces


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    "setting", ["process_wide", "promotion", "precision", "x64", "combined"]
)
def test_every_simulated_program_traces_on_the_caller_under_its_settings(
    *, monkeypatch: pytest.MonkeyPatch, setting: str, workers: int
) -> None:
    """Each simulated program is traced on the calling thread, under the caller's
    contextvars and the caller's scoped JAX trace settings."""
    reset = _CALLER_TOKEN.set("caller")
    try:
        with _scoped_settings(setting=setting) as expected:
            traces = _simulate_recording_traces(
                monkeypatch=monkeypatch, workers=workers
            )
    finally:
        _CALLER_TOKEN.reset(reset)
    caller = (threading.get_ident(), "caller", *expected)
    assert (len(traces) > 0, [row for row in traces if row != caller]) == (True, [])


class _CompileFailedError(Exception):
    """A compile on the worker pool failed."""


def _raise_on_pool_threads(caller: int) -> Callable[..., jax.stages.Compiled]:
    """Return a `Lowered.compile` that fails on every thread but `caller`."""
    compile_body = jax.stages.Lowered.compile

    # keyword-only-exempt: library-callback=jax.stages.Lowered.compile
    def compile_or_fail(
        self: jax.stages.Lowered,
        compiler_options: CompilerOptions | None = None,
        **kwargs: Unpack[CompileOptions],
    ) -> jax.stages.Compiled:
        if threading.get_ident() != caller:
            raise _CompileFailedError("the pool refused to compile")
        return compile_body(self, compiler_options, **kwargs)

    return compile_or_fail


_PROGRAM = r"(alive|done) (decision|transition|route|action decoder) \(period \d+\)"


def _program_notes(error: BaseException) -> list[str]:
    """Return the notes naming a program, without JAX's traceback notes."""
    return [
        note for note in getattr(error, "__notes__", []) if note.startswith("while ")
    ]


def _without_widths(note: str) -> str:
    """Drop the axis widths from a note naming a program."""
    return re.sub(r", widths=\{[^}]*\}", "", note)


class _LoweringRefusedError(Exception):
    """Lowering a forward program failed."""


def _refuse_forward_lowerings() -> Callable[..., jax.stages.Lowered]:
    """Return a `Traced.lower` that fails for every forward simulation program.

    Forward programs are traced as the planner's agent-tiled body; host
    operations keep their own function names and lower normally.
    """
    lower_body = jax.stages.Traced.lower

    def lower_or_fail(
        self: jax.stages.Traced, *args: Never, **kwargs: Unpack[LowerOptions]
    ) -> jax.stages.Lowered:
        if self.fun_name == "agent_tiled":
            raise _LoweringRefusedError("the forward program refused to lower")
        return lower_body(self, *args, **kwargs)

    return lower_or_fail


@pytest.mark.parametrize("workers", [1, 2])
def test_a_lowering_error_is_raised_on_the_caller_naming_the_program(
    *, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """A forward program that fails to lower raises its own error, noted with the
    first program of the forward inventory."""
    model = _model()
    solution = model.solve(params=_PARAMS, log_level="off", max_compilation_workers=1)
    monkeypatch.setattr(jax.stages.Traced, "lower", _refuse_forward_lowerings())
    with pytest.raises(_LoweringRefusedError) as raised:
        _simulate_two_agents(model=model, solution=solution, workers=workers)
    notes = _program_notes(raised.value)
    assert list(map(_without_widths, notes)) == [
        "while lowering alive decision (period 0)"
    ]


def _simulate_two_agents(
    *, model: Model, solution: SolutionResult, workers: int
) -> None:
    """Simulate two alive agents with `workers` compile threads."""
    model.simulate(
        params=_PARAMS,
        initial_conditions={
            "wealth": jnp.asarray([1.0, 2.0]),
            "age": jnp.zeros(2),
            "regime_id": jnp.full(2, _RegimeId.alive, dtype=jnp.int32),
        },
        solution=solution,
        log_level="off",
        max_compilation_workers=workers,
        seed=0,
    )


@pytest.mark.parametrize("workers", [1, 2])
def test_a_compile_error_is_raised_on_the_caller_naming_the_program(
    *, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """A forward program that fails to compile on the pool raises its own error,
    noted with the program being compiled."""
    model = _model()
    solution = model.solve(params=_PARAMS, log_level="off", max_compilation_workers=1)
    monkeypatch.setattr(
        jax.stages.Lowered, "compile", _raise_on_pool_threads(threading.get_ident())
    )
    with pytest.raises(_CompileFailedError) as raised:
        _simulate_two_agents(model=model, solution=solution, workers=workers)
    notes = _program_notes(raised.value)
    assert [
        re.fullmatch(rf"while compiling {_PROGRAM}", _without_widths(note)) is not None
        for note in notes
    ] == [True]


def _run_out_of_memory_compiling(
    *, monkeypatch: pytest.MonkeyPatch, program: str
) -> None:
    """Make XLA's compile of `program` run out of device memory on the pool."""
    compile_and_log = backward_induction._compile_and_log

    def failing(
        **kwargs: Unpack[_CompileKwargs],
    ) -> tuple[Hashable, jax.stages.Compiled]:
        if _without_widths(kwargs["label"]) == program:
            raise jax.errors.JaxRuntimeError(
                "RESOURCE_EXHAUSTED: Out of memory while trying to allocate 64B"
            )
        return compile_and_log(**kwargs)

    monkeypatch.setattr(backward_induction, "_compile_and_log", failing)


@pytest.mark.parametrize("workers", [1, 2])
def test_a_compile_running_out_of_memory_is_raised_naming_the_program(
    *, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """Simulation refuses no compile: a program whose compile runs out of device
    memory is raised when its wave closes, noted with the program."""
    model = _model()
    solution = model.solve(params=_PARAMS, log_level="off", max_compilation_workers=1)
    _run_out_of_memory_compiling(
        monkeypatch=monkeypatch, program="alive decision (period 0)"
    )
    with pytest.raises(
        jax.errors.JaxRuntimeError, match=r"^RESOURCE_EXHAUSTED"
    ) as raised:
        _simulate_two_agents(model=model, solution=solution, workers=workers)
    assert list(map(_without_widths, _program_notes(raised.value))) == [
        "while compiling alive decision (period 0)"
    ]


def test_closing_a_simulation_wave_that_refuses_a_compile_is_refused() -> None:
    """A wave that may refuse a compile would leave a program without an
    executable; simulation closes no such wave."""
    with (
        CompilationWave.open(
            n_workers=1,
            logger=logging.getLogger(__name__),
            log_kernel_memory=False,
            cache=ExecutableCache(),
            refusable=frozenset({"program"}),
        ) as wave,
        pytest.raises(ExecutionPlanningError, match="refuses no compile"),
    ):
        close_lowered_wave(wave=wave)
