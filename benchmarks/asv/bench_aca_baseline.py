"""End-to-end benchmark for the aca baseline model (benchmark-sized grids).

Uses `aca_model.benchmark.create_benchmark_model()` — the full 18-regime
aca baseline with tiny continuous grids (`BENCHMARK_GRID_CONFIG`) and a
2-type `BenchmarkPrefType` (half the compile + execution volume of the
production 3-type `PrefType`). The kernel exercised here keeps the
expensive parts of aca-baseline's cost structure (compile pipeline
over 19 regimes, DAG resolution, pref_type batching) while shrinking
per-call numerical work so the benchmark fits in an asv invocation.

Two simulate variants run as separate benchmark classes:

- `AcaBaseline` — `log_level="off"`, `log_path=None`: runtime validation
  and diagnostic logging disabled.
- `AcaBaselineDebugLog` — `log_level="debug"` with snapshots written to a
  temporary directory: the slow path that runs every validation check
  and persists diagnostic snapshots. The gap to `AcaBaseline` is the
  validation + logging overhead.

Requires the `aca_model` package to be importable. Use the
`benchmarks-cuda12` pixi environment, which pulls aca-model from its
public git URL. Inside the aca-dev monorepo the editable path install
takes precedence. Benchmark params are loaded from a frozen pickle
shipped in aca-model — no aca-data pipeline run required.

ASV wiring notes:

- `AcaBaseline` and `AcaBaselineDebugLog` use the combined cold/warm timing and
  CPU-memory measurement (`_gpu_mem.measure_combined`): one isolated subprocess
  builds once, runs one cold simulate (compilation time + CPU peak) and one warm
  simulate, and three cheap `track_*` methods read the shared result.
- `AcaBaselineDebugLog` has its own `setup_cache` definition so ASV gives the
  debug configuration a separate combined subprocess. The PR benchmark run
  deselects it (see the `asv-run-and-pr-comment` pixi task); the main-branch run
  measures it.
- There is no ACA GPU-memory profile: peak GPU memory under the default policy
  reflects the policy's budget rather than the code, and each profile costs a
  full cold ACA run per phase.
- XLA autotuning is disabled and preallocation is on in the measurement
  subprocess, and the model is built without an execution policy, so planning
  and admission follow the production path: aca-model's default policy derives
  the budget from the preallocated device pool. The model is only built inside
  that subprocess and in `benchmarks.preflight`, which runs with JAX's default
  preallocation.
"""

import atexit
import pathlib
import shutil
import tempfile
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

    from lcm import DiscreteGrid, Model
    from lcm.typing import UserInitialConditions, UserParams

from . import _gpu_mem

_N_AGENTS = 1000
_SIMULATION_SEED = 0

_LOG_DIR_PREFIX = "aca-bench-debug-log-"

# Longer than any individual measurement subprocess timeout, so the sweep below
# can never remove a directory belonging to a live run.
_STALE_LOG_DIR_AGE_SECONDS = 24 * 3600


def _sweep_stale_log_dirs() -> None:
    """Remove debug-log directories orphaned by a process that died before cleanup.

    `atexit` covers a normal exit, but not `SIGKILL` -- an OOM kill, an ASV
    timeout, or a cancelled CI job. Without this backstop those directories
    accumulate at ~455 MB each until something else fills the disk, which is
    how the benchmark runner ran out of space (186 directories, 63 GB, the
    oldest 30 days old).
    """
    root = pathlib.Path(tempfile.gettempdir())
    cutoff = time.time() - _STALE_LOG_DIR_AGE_SECONDS
    for path in root.glob(f"{_LOG_DIR_PREFIX}*"):
        try:
            if path.is_dir() and path.stat().st_mtime < cutoff:
                shutil.rmtree(path, ignore_errors=True)
        except OSError:
            continue


def _make_log_dir() -> str:
    """Create a debug-log directory that cleans itself up when the process exits."""
    _sweep_stale_log_dirs()
    path = tempfile.mkdtemp(prefix=_LOG_DIR_PREFIX)
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


def _build(
    *, factored: bool = False
) -> tuple[Model, UserParams, UserInitialConditions]:
    """Build the aca-baseline model, params, and initial conditions.

    `factored` solves every grid-search regime with `FactoredGridSearch`.

    aca_model and lcm imports are deferred to the function body — ASV's
    forkserver runs `preimport` to discover benchmarks across every
    `bench_*.py` module before forking workers. Importing JAX at module
    top loads the multithreaded XLA backend into the forkserver; every
    subsequent `os.fork()` inherits a corrupted CUDA context and the
    first device op in the worker aborts with
    `CUDA_ERROR_NOT_INITIALIZED`. Per-call imports keep JAX out of the
    forkserver and confine it to the worker process.
    """
    from aca_model.agent.preferences import BenchmarkPrefType
    from aca_model.benchmark import (
        create_benchmark_model,
        get_benchmark_initial_conditions,
        get_benchmark_params,
    )

    from lcm import DiscreteGrid

    pref_type_grid = DiscreteGrid(category_class=BenchmarkPrefType)
    model = (
        _create_factored_model(pref_type_grid=pref_type_grid)
        if factored
        else create_benchmark_model(
            pref_type_grid=pref_type_grid,
            **_gpu_mem.lottery_contraction_kwargs(create_benchmark_model),
        )
    )
    edge_periods = model.reachability.solution.steps_for_edge(
        source="retiree_oamc_forced_forcedout",
        target="nongroup_dimc_choose_canwork",
    )
    if edge_periods:
        msg = (
            "ACA activity windows must exclude the forced-out to can-work edge; "
            f"retained periods: {edge_periods}."
        )
        raise AssertionError(msg)
    model_params = get_benchmark_params(model=model)[2]
    initial_conditions = get_benchmark_initial_conditions(
        model=model, n_agents=_N_AGENTS, seed=0
    )
    return model, model_params, initial_conditions


def _create_factored_model(*, pref_type_grid: DiscreteGrid) -> Model:
    """Build the benchmark model, every grid-search regime solved by FGS.

    `aca_model.benchmark.create_benchmark_model` builds the spec and passes it to
    `create_model`; this calls it with that one call wrapped to swap the solver of
    the spec's regimes, so the benchmark follows the factory as it changes.
    """
    from aca_model import benchmark

    create_model = benchmark.create_model

    # aca-model types its spec and options as `Any`; the wrapper keeps its signature
    def create_factored(
        *,
        spec: Mapping[str, Any],  # noqa: PAN002 - aca-model's create_model signature
        **options: Any,  # noqa: PAN002 - aca-model's create_model signature
    ) -> Model:
        regimes = _gpu_mem.with_factored_grid_search(spec["regimes"])
        return create_model(spec={**spec, "regimes": regimes}, **options)

    benchmark.create_model = create_factored
    try:
        return benchmark.create_benchmark_model(
            pref_type_grid=pref_type_grid,
            **_gpu_mem.lottery_contraction_kwargs(benchmark.create_benchmark_model),
        )
    finally:
        benchmark.create_model = create_model


class AcaBaseline:
    """aca-baseline simulate with runtime validation and logging off."""

    # Benchmark semantics version for deterministic forward simulation.
    version = "3"
    timeout = 14400
    # Simulate logging and validation configuration; `AcaBaselineDebugLog`
    # overrides all three.
    log_level = "off"
    log_path: str | None = None
    runtime_checks = False

    def setup_cache(self) -> dict[str, float]:
        return _gpu_mem.measure_combined(
            bench_module="benchmarks.asv.bench_aca_baseline",
            bench_class="AcaBaseline",
        )

    def setup(self, cache: dict[str, float]) -> None:
        self._measurements = cache

    def setup_for_gpu_measurement(self) -> None:
        # Called inside the isolated combined-measurement subprocess. This only
        # builds the model and inputs; the collector owns the cold and warm runs.
        self.model, self.model_params, self.initial_conditions = _build()

    def execute_for_measurement(self) -> None:
        self.model.simulate(
            params=self.model_params,
            initial_conditions=self.initial_conditions,
            seed=_SIMULATION_SEED,
            log_level=self.log_level,
            log_path=self.log_path,
            runtime_checks=self.runtime_checks,
        )

    def track_execution_time(self, cache: dict[str, float] | None = None) -> float:
        return self._measurements["execution_time"]

    track_execution_time.unit = "seconds"

    def track_peak_cpu_mem(self, cache: dict[str, float] | None = None) -> float:
        return self._measurements["peak_cpu_mem"]

    track_peak_cpu_mem.unit = "bytes"

    def track_compilation_time(self, cache: dict[str, float] | None = None) -> float:
        return self._measurements["compilation_time"]

    track_compilation_time.unit = "seconds"


class AcaBaselineDebugLog(AcaBaseline):
    """aca-baseline simulate at `log_level="debug"` with snapshot logging.

    Runs every runtime-validation check and persists diagnostic
    snapshots to a temporary directory. Measured against `AcaBaseline`
    (`log_level="off"`), the difference is the validation + logging
    overhead.
    """

    log_level = "debug"
    runtime_checks = True

    def setup_cache(self) -> dict[str, float]:
        return _gpu_mem.measure_combined(
            bench_module="benchmarks.asv.bench_aca_baseline",
            bench_class="AcaBaselineDebugLog",
        )

    def setup_for_gpu_measurement(self) -> None:
        # Mirror `setup`'s log_path setup so the measurement subprocess
        # exercises snapshot writing too. It exits without ASV teardown, so
        # cleanup rides on `atexit` inside `_make_log_dir` instead.
        self.log_path = _make_log_dir()
        super().setup_for_gpu_measurement()


class AcaBaselineSolveFactored(_gpu_mem.FactoredSolve, AcaBaseline):
    """The aca-baseline model solved with `FactoredGridSearch`: the solve only.

    `AcaBaseline` measures `GridSearch` through solve and simulate.
    """

    version = "1"

    def setup_cache(self) -> dict[str, float] | None:
        if not _gpu_mem.has_factored_grid_search():
            return None
        return _gpu_mem.measure_combined(
            bench_module="benchmarks.asv.bench_aca_baseline",
            bench_class="AcaBaselineSolveFactored",
        )

    def setup_for_gpu_measurement(self) -> None:
        self.model, self.model_params, _ = _build(factored=True)

    def execute_for_measurement(self) -> None:
        self.model.solve(
            params=self.model_params, log_level="off", runtime_checks=False
        )
