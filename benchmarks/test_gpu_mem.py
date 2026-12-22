"""Tests for the GPU peak-memory measurement harness."""

# ruff: noqa: SLF001

import importlib
import json
import os
import pkgutil
import secrets
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict, Unpack

import pytest
from asv_runner.benchmarks._base import get_setup_cache_key
from asv_runner.discovery import disc_benchmarks, update_sys_path

from benchmarks.asv import _gpu_mem, bench_mahler_yum
from benchmarks.asv._gpu_mem import _PROJECT_ROOT, _subprocess_env

if TYPE_CHECKING:
    from _lcm.typing import JSONValue
    from lcm.solver_api import ResultRetention

# Blocks the `resource` module before the harness is imported, so the fresh
# interpreter sees exactly what a host without that module (Windows) sees.
_WITHOUT_RESOURCE_PREAMBLE = "import sys; sys.modules['resource'] = None\n"


def _run_without_resource_module(*, code: str) -> subprocess.CompletedProcess[str]:
    """Run `code` in a fresh interpreter that cannot import `resource`."""
    return subprocess.run(
        [sys.executable, "-c", _WITHOUT_RESOURCE_PREAMBLE + code],
        capture_output=True,
        text=True,
        check=False,
        cwd=_PROJECT_ROOT,
    )


class _FakeCombinedBenchmark:
    def __init__(self) -> None:
        self.setup_calls = 0
        self.execution_calls = 0

    def setup_for_gpu_measurement(self) -> None:
        self.setup_calls += 1

    def execute_for_measurement(self) -> None:
        self.execution_calls += 1


def test_combined_warm_samples_runs_one_cold_and_exactly_n_warm_executions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One cold call plus exactly `warm_samples` warm calls, not one per metric."""
    benchmark = _FakeCombinedBenchmark()
    clock = iter((10.0, 13.0, 20.0, 21.0, 30.0, 32.5, 40.0, 44.0))
    monkeypatch.setattr(_gpu_mem.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(_gpu_mem, "_get_cpu_peak_bytes", lambda: 123_000)

    result = _gpu_mem._collect_combined_measurements_with_warm_samples(
        instance=benchmark, warm_samples=3
    )

    assert benchmark.setup_calls == 1
    assert benchmark.execution_calls == 4  # one cold + three warm
    assert result == {
        "compilation_time": 3.0,
        "peak_cpu_mem": 123_000,
        "warm_samples": [1.0, 2.5, 4.0],
    }


def test_combined_warm_samples_gpu_peak_reads_peak_before_any_warm_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The GPU peak is read once, right after the cold call, before warm calls."""
    benchmark = _FakeCombinedBenchmark()
    clock = iter((10.0, 13.0, 20.0, 21.0, 30.0, 32.5, 40.0, 44.0))
    monkeypatch.setattr(_gpu_mem.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(_gpu_mem, "_get_cpu_peak_bytes", lambda: 123_000)

    gpu_peak_calls_at_execution_count: list[int] = []

    def _fake_gpu_peak() -> int:
        gpu_peak_calls_at_execution_count.append(benchmark.execution_calls)
        return 555_000

    monkeypatch.setattr(_gpu_mem, "_get_gpu_peak_bytes", _fake_gpu_peak)

    result = _gpu_mem._collect_combined_measurements_with_warm_samples_and_gpu_peak(
        instance=benchmark, warm_samples=3
    )

    assert benchmark.setup_calls == 1
    assert benchmark.execution_calls == 4  # one cold + three warm
    # The GPU peak was read right after the cold call (1 execution so far),
    # not after any of the three warm calls.
    assert gpu_peak_calls_at_execution_count == [1]
    assert result == {
        "compilation_time": 3.0,
        "peak_cpu_mem": 123_000,
        "peak_gpu_mem_automatic_solve_simulate": 555_000,
        "warm_samples": [1.0, 2.5, 4.0],
    }


class _FakeModernBenchmark:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def setup_for_gpu_measurement(self) -> None:
        self.calls.append("setup_for_gpu_measurement")

    def execute_for_measurement(self) -> None:
        self.calls.append("execute_for_measurement")


def test_gpu_peak_measured_call_prefers_execute_for_measurement() -> None:
    """A benchmark on the modern one-cold-call protocol is not asked for
    `time_execution`, the ASV-native name it no longer has (regression:
    this crashed six benchmark-pr GpuPeakMem probes in production)."""
    benchmark = _FakeModernBenchmark()

    _gpu_mem._run_gpu_peak_measured_call(benchmark)

    assert benchmark.calls == ["setup_for_gpu_measurement", "execute_for_measurement"]


def test_cold_measurements_isolate_caches(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every cold call starts empty, even when the runner has warm caches."""
    keys = ("JAX_COMPILATION_CACHE_DIR", "XDG_CACHE_HOME")
    for key in keys:
        monkeypatch.setenv(key, str(tmp_path))
    (tmp_path / "warm").touch()
    seen: set[Path] = set()

    # keyword-only-exempt: library-callback=subprocess.run
    def _run(
        command: list[str],
        *,
        capture_output: bool,
        text: bool,
        check: bool,
        cwd: Path,
        env: dict[str, str],
    ) -> subprocess.CompletedProcess[str]:
        assert capture_output
        assert text
        assert not check
        assert cwd == _PROJECT_ROOT
        for key in keys:
            cache = Path(env[key])
            assert cache not in seen
            assert not list(cache.iterdir())
            seen.add(cache)
            (cache / "compiled").touch()
        return subprocess.CompletedProcess(command, 1, "", "failure after compilation")

    monkeypatch.setattr(subprocess, "run", _run)
    for measure in (_gpu_mem.measure_gpu_peak, _gpu_mem.measure_combined):
        with pytest.raises(RuntimeError, match="failure after compilation"):
            measure(bench_module="bench", bench_class="Example")
    for sampled in (
        _gpu_mem.measure_combined_with_warm_samples,
        _gpu_mem.measure_combined_with_warm_samples_and_gpu_peak,
    ):
        with pytest.raises(RuntimeError, match="failure after compilation"):
            sampled(bench_module="bench", bench_class="Example", warm_samples=2)

    assert len(seen) == 8
    assert all(not cache.exists() for cache in seen)
    assert all(os.environ[key] == str(tmp_path) for key in keys)
    assert (tmp_path / "warm").exists()


def test_subprocess_env_disables_autotuning():
    """GPU-mem subprocess disables XLA autotuning for a deterministic compile."""
    env = _subprocess_env({"PATH": "/usr/bin"})
    assert "--xla_gpu_autotune_level=0" in env["XLA_FLAGS"]


def test_subprocess_env_appends_to_existing_xla_flags():
    """Existing `XLA_FLAGS` are kept; the autotune flag is appended, not clobbered."""
    env = _subprocess_env({"XLA_FLAGS": "--xla_gpu_foo=1"})
    assert "--xla_gpu_foo=1" in env["XLA_FLAGS"]
    assert "--xla_gpu_autotune_level=0" in env["XLA_FLAGS"]


def test_subprocess_env_drops_mem_fraction():
    """The subprocess gets full GPU memory: the MEM_FRACTION cap is removed."""
    env = _subprocess_env({"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.3"})
    assert "XLA_PYTHON_CLIENT_MEM_FRACTION" not in env


def test_subprocess_env_preallocates_even_when_the_parent_does_not():
    """The subprocess preallocates its pool, as production does, so pylcm's default
    device-memory budget is admitted there whatever the ASV parent sets."""
    env = _subprocess_env({"XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
    assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "true"


def test_gpu_mem_imports_on_a_host_without_resource_module():
    """The harness imports on hosts whose Python has no `resource` module."""
    result = _run_without_resource_module(code="import benchmarks.asv._gpu_mem\n")
    assert result.returncode == 0, result.stderr


def test_cpu_peak_bytes_is_nan_on_a_host_without_resource_module():
    """Without `resource`, the host peak is reported as NaN — unknown, not zero."""
    result = _run_without_resource_module(
        code=(
            "from benchmarks.asv._gpu_mem import _get_cpu_peak_bytes\n"
            "print(repr(_get_cpu_peak_bytes()))\n"
        )
    )
    assert result.stdout.strip() == "nan", result.stderr


@pytest.mark.parametrize("raw_peak", [True, 1.5, "123", -1])
def test_gpu_peak_bytes_rejects_non_exact_backend_values(
    *,
    raw_peak: bool | float | str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backend statistics must already be an exact non-negative byte count."""

    class _Device:
        def memory_stats(self) -> dict[str, bool | int | float | str]:
            return {"peak_bytes_in_use": raw_peak}

    monkeypatch.setattr("jax.effects_barrier", lambda: None)

    with pytest.raises(RuntimeError, match="non-negative exact int"):
        _gpu_mem._get_gpu_peak_bytes(device=_Device())


def test_gpu_memory_profile_runs_three_fresh_phases_sequentially(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each exact phase contributes its own untouched child-process peak."""
    peaks = {
        _gpu_mem.AUTOMATIC_SOLVE_SIMULATE: 101,
        _gpu_mem.SOLVE_SAVE_ALL_PERSISTABLE: 202,
        _gpu_mem.LOAD_SUPPLIED_SOLUTION_SIMULATE: 303,
    }
    calls: list[str] = []
    phase_roots: list[Path] = []
    tokens: list[str] = []

    # keyword-only-exempt: library-callback=subprocess.run
    def _run(
        command: list[str],
        *,
        capture_output: bool,
        text: bool,
        check: bool,
        cwd: Path,
        env: dict[str, str],
    ) -> subprocess.CompletedProcess[str]:
        assert capture_output
        assert text
        assert not check
        assert cwd == _PROJECT_ROOT
        phase = command[command.index("--profile-phase") + 1]
        archive_path = Path(command[command.index("--archive") + 1])
        token = command[command.index("--invocation-token") + 1]
        calls.append(phase)
        tokens.append(token)
        phase_roots.append(Path(env["TMPDIR"]).parent)

        if phase == _gpu_mem.SOLVE_SAVE_ALL_PERSISTABLE:
            archive_path.write_bytes(b"persisted solution")
        elif phase == _gpu_mem.LOAD_SUPPLIED_SOLUTION_SIMULATE:
            assert archive_path.read_bytes() == b"persisted solution"

        archive = (
            None
            if phase == _gpu_mem.AUTOMATIC_SOLVE_SIMULATE
            else _gpu_mem._file_provenance(archive_path)
        )
        record = {
            "protocol_version": 1,
            "phase": phase,
            "bench_module": "benchmarks.fake",
            "bench_class": "FakeBenchmark",
            "invocation_token": token,
            "pid": 1000 + len(calls),
            "project_root": str(_PROJECT_ROOT),
            "executable": str(Path(sys.executable).resolve()),
            "environment": {key: env[key] for key in _gpu_mem._PROFILE_ENV_KEYS},
            "device": {"id": 0, "kind": "Fake GPU", "platform": "gpu"},
            "archive": archive,
            "peak_bytes_in_use": peaks[phase],
        }
        stdout = f"diagnostic\n{_gpu_mem._PROFILE_MARKER} {json.dumps(record)}\n"
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(_gpu_mem.subprocess, "run", _run)

    result = _gpu_mem.measure_gpu_memory_profile(
        bench_module="benchmarks.fake",
        bench_class="FakeBenchmark",
    )

    assert calls == list(_gpu_mem.GPU_MEMORY_PHASES)
    assert result == peaks
    assert len(set(tokens)) == 3
    assert len(set(phase_roots)) == 3
    assert [path.name for path in phase_roots] == list(_gpu_mem.GPU_MEMORY_PHASES)


def test_gpu_memory_profile_rejects_reused_child_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Separate phase invocations must use distinct operating-system children."""
    child_pids = iter((123, 123))

    # keyword-only-exempt: library-callback=subprocess.run
    def _run(
        command: list[str],
        *,
        capture_output: bool,
        text: bool,
        check: bool,
        cwd: Path,
        env: dict[str, str],
    ) -> subprocess.CompletedProcess[str]:
        assert capture_output
        assert text
        assert not check
        assert cwd == _PROJECT_ROOT
        assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "true"
        phase = command[command.index("--profile-phase") + 1]
        if phase == _gpu_mem.SOLVE_SAVE_ALL_PERSISTABLE:
            archive_path = Path(command[command.index("--archive") + 1])
            archive_path.write_bytes(b"persisted solution")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    def _parse[T](**_: T) -> tuple[int, int]:
        return 1, next(child_pids)

    monkeypatch.setattr(_gpu_mem.subprocess, "run", _run)
    monkeypatch.setattr(_gpu_mem, "_parse_profile_child_result", _parse)

    with pytest.raises(RuntimeError, match="reused child pid 123"):
        _gpu_mem.measure_gpu_memory_profile(
            bench_module="benchmarks.fake",
            bench_class="FakeBenchmark",
        )


def _profile_test_env(*, root: Path) -> dict[str, str]:
    env = _subprocess_env({})
    env.update(
        {
            "TMPDIR": str(root / "tmp"),
            "XDG_CACHE_HOME": str(root / "xdg"),
            "JAX_COMPILATION_CACHE_DIR": str(root / "jax"),
        }
    )
    return env


def _valid_profile_child_record(
    *,
    env: dict[str, str],
    invocation_token: str,
) -> dict[str, JSONValue]:
    return {
        "protocol_version": 1,
        "phase": _gpu_mem.AUTOMATIC_SOLVE_SIMULATE,
        "bench_module": "benchmarks.fake",
        "bench_class": "FakeBenchmark",
        "invocation_token": invocation_token,
        "pid": 123,
        "project_root": str(_PROJECT_ROOT),
        "executable": str(Path(sys.executable).resolve()),
        "environment": {key: env[key] for key in _gpu_mem._PROFILE_ENV_KEYS},
        "device": {"id": 0, "kind": "Fake GPU", "platform": "gpu"},
        "archive": None,
        "peak_bytes_in_use": 1234,
    }


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("phase", "wrong_phase"),
        ("pid", True),
        ("peak_bytes_in_use", True),
        ("device", {"id": 0, "kind": "CPU", "platform": "cpu"}),
    ],
)
def test_gpu_memory_profile_rejects_malformed_child_provenance(
    *,
    field: str,
    bad_value: JSONValue,
    tmp_path: Path,
) -> None:
    """A successful exit cannot admit a mislabeled or non-GPU measurement."""
    env = _profile_test_env(root=tmp_path)
    invocation_token = secrets.token_hex(16)
    record = _valid_profile_child_record(
        env=env,
        invocation_token=invocation_token,
    )
    record[field] = bad_value

    with pytest.raises(RuntimeError):
        _gpu_mem._validate_profile_child_result(
            record=record,
            phase=_gpu_mem.AUTOMATIC_SOLVE_SIMULATE,
            bench_module="benchmarks.fake",
            bench_class="FakeBenchmark",
            invocation_token=invocation_token,
            env=env,
            archive=None,
        )


def test_gpu_memory_profile_requires_exactly_one_child_marker(
    tmp_path: Path,
) -> None:
    """Duplicate success records are ambiguous and fail closed."""
    env = _profile_test_env(root=tmp_path)
    invocation_token = secrets.token_hex(16)
    payload = json.dumps(
        _valid_profile_child_record(
            env=env,
            invocation_token=invocation_token,
        )
    )
    result = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout=(
            f"{_gpu_mem._PROFILE_MARKER} {payload}\n"
            f"{_gpu_mem._PROFILE_MARKER} {payload}\n"
        ),
        stderr="",
    )

    with pytest.raises(RuntimeError, match="2 result markers"):
        _gpu_mem._parse_profile_child_result(
            result=result,
            phase=_gpu_mem.AUTOMATIC_SOLVE_SIMULATE,
            bench_module="benchmarks.fake",
            bench_class="FakeBenchmark",
            invocation_token=invocation_token,
            env=env,
            archive=None,
        )


def test_mahler_yum_asv_surface_has_exact_phase_trackers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MahlerYumBudgetedGpuPeakMem covers only the two remaining fresh-process
    phases; automatic_solve_simulate moved to MahlerYumBudgetedGpu's own
    setup_cache (see test_gpu_peak_is_captured_before_warm_calls below)."""
    expected_phases = (
        _gpu_mem.SOLVE_SAVE_ALL_PERSISTABLE,
        _gpu_mem.LOAD_SUPPLIED_SOLUTION_SIMULATE,
    )
    measured = dict(zip(expected_phases, (202, 303), strict=True))

    def _measure(
        *, bench_module: str, bench_class: str, phases: tuple[str, ...]
    ) -> dict[str, int]:
        assert bench_module == "benchmarks.asv.bench_mahler_yum"
        assert bench_class == "MahlerYumBudgetedGpu"
        assert phases == expected_phases
        return measured

    monkeypatch.setattr(_gpu_mem, "measure_gpu_memory_profile", _measure)

    instance = bench_mahler_yum.MahlerYumBudgetedGpuPeakMem()
    assert instance.phases == expected_phases
    cache = instance.setup_cache()
    instance.setup(cache)

    assert instance.track_peak_gpu_mem_solve_save_all_persistable(cache) == 202
    assert instance.track_peak_gpu_mem_load_supplied_solution_simulate(cache) == 303
    metric_names = {
        name
        for name in dir(type(instance))
        if name.startswith(("time_", "peakmem_", "track_"))
    }
    assert metric_names == {
        "track_peak_gpu_mem_solve_save_all_persistable",
        "track_peak_gpu_mem_load_supplied_solution_simulate",
    }


def test_gpu_peak_is_captured_before_warm_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MahlerYumBudgetedGpu.setup_cache sources its own automatic-solve-simulate
    GPU peak from the combined producer, not a separate isolated process."""
    calls: list[dict[str, str | int]] = []

    def _fake_measure(*, bench_module: str, bench_class: str, warm_samples: int):
        calls.append(
            {
                "bench_module": bench_module,
                "bench_class": bench_class,
                "warm_samples": warm_samples,
            }
        )
        return {
            "compilation_time": 5.0,
            "peak_cpu_mem": 999.0,
            "peak_gpu_mem_automatic_solve_simulate": 777.0,
            "warm_samples": [1.0, 2.0, 3.0],
        }

    monkeypatch.setattr(
        _gpu_mem, "measure_combined_with_warm_samples_and_gpu_peak", _fake_measure
    )

    instance = bench_mahler_yum.MahlerYumBudgetedGpu()
    cache = instance.setup_cache()
    instance.setup(cache)

    assert calls == [
        {
            "bench_module": "benchmarks.asv.bench_mahler_yum",
            "bench_class": "MahlerYumBudgetedGpu",
            "warm_samples": bench_mahler_yum._WARM_SAMPLES,
        }
    ]
    assert instance.track_peak_gpu_mem_automatic_solve_simulate(cache) == 777.0
    assert instance.track_peak_cpu_mem(cache) == 999.0
    assert instance.track_compilation_time(cache) == 5.0
    assert instance.track_execution_time(cache) == 2.0
    assert (
        bench_mahler_yum.MahlerYumBudgetedGpu.version
        == f"6-{bench_mahler_yum.POLICY_LABEL}"
    )


def test_teardown_accepts_the_cache_asv_passes_once_setup_cache_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`Benchmark._build_params` prepends the cache once `setup_cache` exists,
    so ASV's real `do_teardown` calls `teardown(cache)`, not `teardown()`."""
    cleared: list[str] = []
    monkeypatch.setattr("jax.clear_caches", lambda: cleared.append("jax.clear_caches"))
    monkeypatch.setattr("gc.collect", lambda: cleared.append("gc.collect"))

    instance = bench_mahler_yum.MahlerYumBudgetedGpu()
    instance.teardown({"compilation_time": 1.0})  # ASV's real call shape

    assert cleared == ["jax.clear_caches", "gc.collect"]


class _FakeMahlerSolution:
    def __init__(self) -> None:
        self.saved_paths: list[Path] = []

    def save(self, *, path: Path) -> None:
        self.saved_paths.append(path)


class _SolveKwargs(TypedDict):
    params: dict[str, int]
    log_level: str
    runtime_checks: bool
    retention: ResultRetention


class _SimulateKwargs(TypedDict):
    params: dict[str, int]
    initial_conditions: dict[str, object]  # noqa: PAN001 - opaque state-identity sentinels are only forwarded.
    seed: int
    log_level: str
    runtime_checks: bool
    solution: NotRequired[_FakeMahlerSolution]


class _FakeMahlerModel:
    def __init__(self, solution: _FakeMahlerSolution) -> None:
        self.solution = solution
        self.solve_calls: list[_SolveKwargs] = []
        self.simulate_calls: list[_SimulateKwargs] = []

    def solve(self, **kwargs: Unpack[_SolveKwargs]) -> _FakeMahlerSolution:
        self.solve_calls.append(kwargs)
        return self.solution

    def simulate(self, **kwargs: Unpack[_SimulateKwargs]) -> object:  # noqa: PAN001 - opaque result sentinel, never inspected.
        self.simulate_calls.append(kwargs)
        return object()


def test_mahler_yum_gpu_memory_phases_dispatch_exact_workloads(
    *,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Mahler-Yum dispatches automatic, persistence, and supplied-solution work."""
    saved = _FakeMahlerSolution()
    loaded = _FakeMahlerSolution()
    model = _FakeMahlerModel(saved)
    benchmark = bench_mahler_yum.MahlerYumBudgetedGpu()
    benchmark.model = model
    benchmark.model_params = {"p": 1}
    benchmark.initial_conditions = {"state": object()}
    archive = tmp_path / "solution.lcm"
    load_calls: list[Path] = []

    def _load_solution(*, path: Path) -> _FakeMahlerSolution:
        load_calls.append(path)
        return loaded

    monkeypatch.setattr("lcm.persistence.load_solution", _load_solution)

    benchmark.execute_gpu_memory_phase(
        phase=_gpu_mem.AUTOMATIC_SOLVE_SIMULATE,
        archive_path=archive,
    )
    assert model.simulate_calls[-1] == {
        "params": benchmark.model_params,
        "initial_conditions": benchmark.initial_conditions,
        "seed": 0,
        "log_level": "off",
        "runtime_checks": False,
    }

    benchmark.execute_gpu_memory_phase(
        phase=_gpu_mem.SOLVE_SAVE_ALL_PERSISTABLE,
        archive_path=archive,
    )
    from lcm.solver_api import ResultRetention

    assert model.solve_calls[-1] == {
        "params": benchmark.model_params,
        "log_level": "off",
        "runtime_checks": False,
        "retention": ResultRetention.ALL_PERSISTABLE_ARTIFACTS,
    }
    assert saved.saved_paths == [archive]

    benchmark.execute_gpu_memory_phase(
        phase=_gpu_mem.LOAD_SUPPLIED_SOLUTION_SIMULATE,
        archive_path=archive,
    )
    assert load_calls == [archive]
    assert model.simulate_calls[-1] == {
        "params": benchmark.model_params,
        "initial_conditions": benchmark.initial_conditions,
        "solution": loaded,
        "seed": 0,
        "log_level": "off",
        "runtime_checks": False,
    }


def test_mahler_yum_asv_discovers_only_the_budgeted_fp64_series() -> None:
    """ASV discovers only the configured timing, memory-phase and FGS identities."""
    benchmark_root = _PROJECT_ROOT / "benchmarks" / "asv"
    original_meta_path = sys.meta_path.copy()
    original_asv_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "asv" or name.startswith("asv.")
    }
    for name in original_asv_modules:
        del sys.modules[name]

    try:
        update_sys_path(str(benchmark_root))
        discovered = {
            benchmark.name
            for benchmark in disc_benchmarks(str(benchmark_root))
            if benchmark.name.startswith("bench_mahler_yum.")
        }
    finally:
        sys.meta_path[:] = original_meta_path
        for name in tuple(sys.modules):
            if name == "asv" or name.startswith("asv."):
                del sys.modules[name]
        sys.modules.update(original_asv_modules)

    assert discovered == {
        "bench_mahler_yum.MahlerYumBudgetedGpuSolveFactored.track_execution_time",
        "bench_mahler_yum.MahlerYumBudgetedGpuSolveFactored.track_peak_cpu_mem",
        "bench_mahler_yum.MahlerYumBudgetedGpuSolveFactored.track_compilation_time",
        "bench_mahler_yum.MahlerYumBudgetedGpu.track_execution_time",
        "bench_mahler_yum.MahlerYumBudgetedGpu.track_peak_cpu_mem",
        "bench_mahler_yum.MahlerYumBudgetedGpu.track_compilation_time",
        (
            "bench_mahler_yum.MahlerYumBudgetedGpu."
            "track_peak_gpu_mem_automatic_solve_simulate"
        ),
        (
            "bench_mahler_yum.MahlerYumBudgetedGpuPeakMem."
            "track_peak_gpu_mem_load_supplied_solution_simulate"
        ),
        (
            "bench_mahler_yum.MahlerYumBudgetedGpuPeakMem."
            "track_peak_gpu_mem_solve_save_all_persistable"
        ),
    }


def test_budgeted_mahler_build_keeps_production_input_arguments(
    *,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model = object()
    receipt = tmp_path / "capacity.json"
    input_calls: list[dict[str, int | dict[str, int]]] = []

    def _configured_model() -> tuple[object, Path]:  # noqa: PAN001 - model identity sentinel, never executed.
        return model, receipt

    def _create_inputs(
        **kwargs: int | dict[str, int],
    ) -> tuple[dict[str, int], dict[str, int]]:
        input_calls.append(kwargs)
        return {"params": 1}, {"initial": 2}

    benchmark = bench_mahler_yum.MahlerYumBudgetedGpu()
    monkeypatch.setattr(bench_mahler_yum, "create_mahler_gpu_model", _configured_model)
    monkeypatch.setattr(
        bench_mahler_yum,
        "_load_inputs_api",
        lambda: ({"start": 1}, _create_inputs),
    )

    benchmark._build()

    assert benchmark.model is model
    assert benchmark.capacity_receipt == receipt
    assert benchmark.model_params == {"params": 1}
    assert benchmark.initial_conditions == {"initial": 2}
    assert input_calls == [
        {"seed": 0, "n_simulation_agents": 10_000, "params": {"start": 1}}
    ]


def test_budgeted_mahler_refusal_precedes_input_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    benchmark = bench_mahler_yum.MahlerYumBudgetedGpu()
    monkeypatch.setattr(
        bench_mahler_yum,
        "create_mahler_gpu_model",
        lambda: (_ for _ in ()).throw(ValueError("refused")),
    )
    monkeypatch.setattr(
        bench_mahler_yum,
        "_load_inputs_api",
        lambda: pytest.fail("input creation must follow capacity admission"),
    )

    with pytest.raises(ValueError, match="refused"):
        benchmark._build()


def test_default_budget_kwargs_are_the_device_default_as_an_explicit_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The explicit budget equals what the default resolves to on a preallocated pool,
    and is admitted with preallocation off."""
    from _lcm.execution import execution_plan
    from lcm.execution import ExecutionConfig

    limits = frozendict({0: 48_000_000_000, 1: 40_000_000_000})
    monkeypatch.setattr(execution_plan, "visible_device_pool_limits", lambda: limits)
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
    default = execution_plan.resolve_execution_config(
        config=ExecutionConfig(),
        visible_device_ids=(0, 1),
        state_names=frozenset(),
        device_pool_limit_bytes=limits,
    )
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    config = _gpu_mem.default_budget_execution_kwargs()["execution_config"]
    explicit = execution_plan.resolve_execution_config(
        config=config,
        visible_device_ids=(0, 1),
        state_names=frozenset(),
        device_pool_limit_bytes=limits,
    )

    assert config.device_memory_bytes == default.device_memory_bytes
    assert explicit.device_memory_bytes == default.device_memory_bytes


def test_default_budget_kwargs_keep_the_default_without_a_pool_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backend reporting no pool, as CPU, keeps the unbudgeted device default."""
    from _lcm.execution import execution_plan

    monkeypatch.setattr(
        execution_plan, "visible_device_pool_limits", lambda: frozendict({0: None})
    )

    assert _gpu_mem.default_budget_execution_kwargs() == {}


def test_default_budget_kwargs_leave_a_revision_without_the_device_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A historical revision whose default is unbudgeted has nothing to replace."""
    import lcm

    monkeypatch.delattr(lcm, "ExecutionConfig")

    assert _gpu_mem.default_budget_execution_kwargs() == {}


def test_helpers_carry_no_asv_benchmark_prefix() -> None:
    """ASV runs every module-level function named like a benchmark, helpers too."""
    prefixes = ("time_", "timeraw_", "mem_", "peakmem_", "track_")
    assert [
        name
        for name, obj in vars(_gpu_mem).items()
        if callable(obj) and name.startswith(prefixes)
    ] == []


def _discoverable_gpu_profile_classes() -> tuple[type[_gpu_mem.GpuPeakMemProfile], ...]:
    """Every `GpuPeakMemProfile` subclass ASV discovers in `benchmarks/asv`."""
    for module_info in pkgutil.iter_modules(
        [str(_PROJECT_ROOT / "benchmarks" / "asv")]
    ):
        if module_info.name.startswith("bench_"):
            importlib.import_module(f"benchmarks.asv.{module_info.name}")
    pending = list(_gpu_mem.GpuPeakMemProfile.__subclasses__())
    found: list[type[_gpu_mem.GpuPeakMemProfile]] = []
    while pending:
        cls = pending.pop()
        pending.extend(cls.__subclasses__())
        if not cls.__name__.startswith("_") and cls.__module__.startswith(
            "benchmarks.asv."
        ):
            found.append(cls)
    return tuple(sorted(found, key=lambda cls: cls.__qualname__))


def test_discoverable_gpu_profile_classes_are_the_budgeted_mahler_series() -> None:
    """The only GPU-memory profile is the budgeted Mahler series."""
    assert [cls.__qualname__ for cls in _discoverable_gpu_profile_classes()] == [
        "MahlerYumBudgetedGpuPeakMem",
    ]


def test_gpu_profile_setup_cache_keys_are_distinct_per_class() -> None:
    """ASV caches each profile class's `setup_cache` result under its own key."""
    keys = [
        get_setup_cache_key(cls.setup_cache)
        for cls in _discoverable_gpu_profile_classes()
    ]
    assert len(set(keys)) == len(keys)


@pytest.mark.parametrize(
    "cls", _discoverable_gpu_profile_classes(), ids=lambda cls: cls.__qualname__
)
def test_gpu_profile_setup_cache_measures_its_own_benchmark(
    *, cls: type[_gpu_mem.GpuPeakMemProfile], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each profile class's `setup_cache` profiles its own module, class and phases."""
    calls: list[tuple[str, str, tuple[str, ...]]] = []

    def _record(
        *, bench_module: str, bench_class: str, phases: tuple[str, ...]
    ) -> dict[str, int]:
        calls.append((bench_module, bench_class, phases))
        return {}

    monkeypatch.setattr(_gpu_mem, "measure_gpu_memory_profile", _record)

    cls().setup_cache()

    assert calls == [(cls.bench_module, cls.bench_class, cls.phases)]


def test_gpu_profile_subclass_without_its_own_setup_cache_is_rejected() -> None:
    """A discoverable profile class must define `setup_cache` in its own body."""
    with pytest.raises(TypeError, match="must define its own `setup_cache`"):

        class InheritsSetupCache(_gpu_mem.GpuPeakMemProfile):
            bench_module = "benchmarks.asv.bench_mahler_yum"
            bench_class = "MahlerYumBudgetedGpu"


def test_contracted_grid_search_kwargs_follow_the_factory_signature() -> None:
    """A factory gets the keyword through which it contracts lotteries."""
    from lcm import Model
    from lcm.solvers import GridSearch
    from lcm_examples import mahler_yum_2024

    def historical_factory(*, lottery_contraction: bool = False) -> Model:
        raise NotImplementedError

    assert (
        _gpu_mem.contracted_grid_search_kwargs(mahler_yum_2024.create_model),
        _gpu_mem.contracted_grid_search_kwargs(historical_factory),
        _gpu_mem.contracted_grid_search_kwargs(None),
    ) == (
        {"solver": GridSearch(lottery_contraction=True)},
        {"lottery_contraction": True},
        {},
    )
