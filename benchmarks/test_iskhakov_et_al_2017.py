"""Tests for the shared-measurement Iskhakov et al. (2017) benchmark."""

import pytest

from benchmarks.asv import _gpu_mem, bench_iskhakov_et_al_2017


def test_the_class_reads_its_shared_cache_for_all_three_trackers(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """setup_cache is the sole producer; the three trackers only read it."""
    calls: list[tuple[str, str]] = []

    def _fake_measure_combined_with_warm_samples(
        *, bench_module: str, bench_class: str, warm_samples: int
    ):
        calls.append((bench_module, bench_class))
        return {
            "compilation_time": 1.5,
            "peak_cpu_mem": 42.0,
            "warm_samples": [1.0, 2.0, 3.0][:warm_samples],
        }

    monkeypatch.setattr(
        _gpu_mem,
        "measure_combined_with_warm_samples",
        _fake_measure_combined_with_warm_samples,
    )

    benchmark_class = bench_iskhakov_et_al_2017.IskhakovEtAl2017DCEGMSolve
    instance = benchmark_class()
    cache = instance.setup_cache()
    instance.setup(cache)

    assert calls == [
        ("benchmarks.asv.bench_iskhakov_et_al_2017", benchmark_class.__name__)
    ]
    assert instance.track_execution_time(cache) == 2.0
    assert instance.track_peak_cpu_mem(cache) == 42.0
    assert instance.track_compilation_time(cache) == 1.5
    assert benchmark_class.version == "3"
    assert not hasattr(benchmark_class, "time_execution")
    assert not hasattr(benchmark_class, "peakmem_execution")
