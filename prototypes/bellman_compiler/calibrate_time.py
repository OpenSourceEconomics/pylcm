"""Fit the planner's time model to measured runs of one regime under many schedules.

    pixi run -e tests-cuda13 python prototypes/bellman_compiler/calibrate_time.py

For each schedule: compile the plan (compile_group with the schedule as override), run
it twice and time the second (warm) run. Then fit seconds per period =
work / throughput + executions * per_execution + iterations * per_iteration by
non-negative least squares on (work, executions, iterations) from `time_terms`, and
print the fit next to planner.TIME_MODEL.
"""

import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[2]))
import run_mahler_yum as R
from bellman_compiler import codegen
from bellman_compiler.frontend import model_context
from bellman_compiler.planner import TIME_MODEL, Schedule
from bellman_compiler.solver import FactoredGridSearch, compile_group

SCHEDULES = [
    (),
    (("lagged_effort", 20),),
    (("lagged_effort", 10),),
    (("lagged_effort", 8),),
    (("lagged_effort", 5),),
    (("lagged_effort", 4),),
    (("lagged_effort", 2),),
    (("lagged_effort", 1),),
    (("wealth", 25),),
    (("wealth", 10),),
    (("wealth", 5),),
    (("wealth", 2),),
    (("wealth", 1),),
    (("productivity_shock", 1),),
    (("adjustment_cost", 1),),
    (("lagged_effort", 4), ("health", 1)),
    (("lagged_effort", 1), ("health", 1)),
    (("wealth", 5), ("lagged_effort", 4)),
    (("lagged_effort", 1), ("wealth", 10)),
    (("lagged_effort", 2), ("wealth", 5)),
]


def nnls(a, b):
    """Non-negative least squares for a few columns (active-set, small problems)."""
    from itertools import combinations

    best = (np.inf, np.zeros(a.shape[1]))
    cols = range(a.shape[1])
    for k in range(1, a.shape[1] + 1):
        for sub in combinations(cols, k):
            x, *_ = np.linalg.lstsq(a[:, sub], b, rcond=None)
            if np.all(x >= 0):
                full = np.zeros(a.shape[1])
                full[list(sub)] = x
                r = float(np.sum((a @ full - b) ** 2 / np.maximum(b, 1e-6) ** 2))
                if r < best[0]:
                    best = (r, full)
    return best[1]


def main():
    model, params = R.full_model()
    ctx = model_context(model, params)
    periods, targets = ctx.period_groups("working")[0]
    p = periods[-1]
    shapes = codegen.v_specs(ctx, targets)
    nxt = {t: jnp.zeros(s.shape) for t, s in shapes.items()}
    rows = []
    print(
        f"{'schedule':46s} {'work':>9s} {'execs':>7s} {'iters':>6s} {'moved':>8s} {'ms':>8s} "
        f"{'model ms':>9s}"
    )
    for loops in SCHEDULES:
        sched = Schedule(loops=loops)
        g = compile_group(
            ctx,
            "working",
            periods,
            targets,
            FactoredGridSearch(schedule={"working": sched}, memory_budget=2**36),
        )
        args = codegen.arguments(ctx, "working", p, nxt)
        jax.block_until_ready(g.compiled(args))  # first run (compiled already)
        t0 = time.perf_counter()
        jax.block_until_ready(g.compiled(args))
        ms = (time.perf_counter() - t0) * 1e3
        w, e, i, m = g.plan.time_terms()
        rows.append((w, e, i, m, ms / 1e3))
        print(
            f"{sched.describe()[:46]:46s} {w:9.3g} {e:7.0f} {i:6.0f} {m / 2**30:7.2f}G {ms:8.1f} "
            f"{g.plan.time_estimate() * 1e3:9.1f}",
            flush=True,
        )
    a = np.array([[w, m, e, i] for w, e, i, m, _ in rows])
    b = np.array([s for *_, s in rows])
    x = nnls(a, b)
    fit = {
        "throughput": 1 / x[0] if x[0] > 0 else float("inf"),
        "bandwidth": 1 / x[1] if x[1] > 0 else float("inf"),
        "per_execution": x[2],
        "per_iteration": x[3],
    }
    pred = a @ x
    err = np.abs(pred - b) / b
    print(
        f"\nfit: {fit}\n  median rel error {np.median(err):.0%}, max {np.max(err):.0%}"
    )
    print(f"current TIME_MODEL: {TIME_MODEL}")
    order_meas = np.argsort(b)
    order_pred = np.argsort(pred)
    print(
        f"  fastest measured: {SCHEDULES[order_meas[0]]}, fastest predicted: "
        f"{SCHEDULES[order_pred[0]]}"
    )


if __name__ == "__main__":
    main()
