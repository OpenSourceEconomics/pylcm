"""Time FactoredGridSearch against GridSearch on full Mahler-Yum.

    pixi run -e tests-cuda13 python prototypes/bellman_compiler/bench_speed.py

Both are timed in one process, each several times: the first call includes tracing and
compilation (JAX's persistent compilation cache, if configured, may shorten it), later
calls are warm.
"""

import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lcm_examples.mahler_yum_2024 as my
from bellman_compiler.solver import FactoredGridSearch, solve
from lcm.solver_api import ResultRetention

REPS = 2


def main():
    print(
        f"devices {jax.devices()}, compilation cache dir "
        f"{jax.config.jax_compilation_cache_dir!r}"
    )
    model = my.create_model()
    params, _ = my.create_inputs(
        seed=0, n_simulation_subjects=4, params=my.START_PARAMS
    )

    rows = []
    for label, kw in (
        ("GridSearch model.solve (defaults)", {}),
        (
            "GridSearch model.solve (runtime_checks=False, retention=VALUES)",
            {"runtime_checks": False, "retention": ResultRetention.VALUES},
        ),
    ):
        times = []
        for _ in range(REPS):
            t0 = time.perf_counter()
            res = model.solve(params=params, log_level="off", **kw)
            times.append(time.perf_counter() - t0)
        rows.append((label, times))
    gs = {p: {r: np.asarray(v) for r, v in res.values[p].items()} for p in res.values}

    times, runs, compiles = [], [], []
    for _ in range(REPS):
        t0 = time.perf_counter()
        sol = solve(model, params, FactoredGridSearch())
        times.append(time.perf_counter() - t0)
        compiles.append(sol.compile_seconds)
        runs.append(sol.run_seconds)
    rows.append(
        ("FactoredGridSearch (lower + plan + compile + backward induction)", times)
    )
    rows.append(("  of which compile (lower, rules, plan, XLA)", compiles))
    rows.append(("  of which backward induction (39 periods)", runs))

    # warm backward induction only, with the programs already compiled
    by_period: dict = {}
    for g in sol.groups:
        for p in g.periods:
            by_period.setdefault(p, []).append(g)
    warm = []
    for _ in range(2):
        t0 = time.perf_counter()
        V: dict = {}
        for p in sorted(by_period, reverse=True):
            V[p] = {
                g.regime: g.compiled(
                    jnp.asarray(p, jnp.int32), {t: V[p + 1][t] for t in g.targets}
                )
                for g in by_period[p]
            }
        jax.block_until_ready(V)
        warm.append(time.perf_counter() - t0)
    rows.append(("FactoredGridSearch backward induction, programs reused", warm))

    worst = max(
        float(
            np.max(
                np.abs(np.asarray(V[p][r]) - gs[p][r])
                / np.maximum(1.0, np.abs(gs[p][r]))
            )
        )
        for p in gs
        for r in gs[p]
    )
    print(f"\nvalues agree with GridSearch: max rel diff {worst:.1e}\n")
    print(f"{'':72s} {'first':>8s} {'best':>8s}")
    for label, ts in rows:
        print(f"{label:72s} {ts[0]:7.2f}s {min(ts):7.2f}s")
    gs_best = min(rows[1][1])
    print(
        f"\nspeedup, warm: GridSearch {gs_best:.2f} s / factored {min(warm):.3f} s = "
        f"{gs_best / min(warm):.0f}x"
    )
    print(
        f"speedup, including compile (first calls): {rows[0][1][0]:.1f} s / "
        f"{times[0]:.1f} s = {rows[0][1][0] / times[0]:.0f}x"
    )
    w = sol.plan("working", 0)
    print(
        f"\nworking regime, per period: {w.work / 1e6:.0f}M operations vs "
        f"{w.brute_work() / 1e9:.0f}G brute force ({w.brute_work() / w.work:.0f}x less work)"
    )


if __name__ == "__main__":
    main()
