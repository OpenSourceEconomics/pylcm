"""Compile time of FactoredGridSearch vs GridSearch, with an empty compilation cache.

    pixi run -e tests-cuda13 python prototypes/bellman_compiler/bench_compile.py SOLVER MODEL

SOLVER is `gridsearch` or `factored`. Run each in a fresh process: JAX_COMPILATION_CACHE_DIR
is pointed at a new empty directory before JAX is imported, so nothing is reused from
earlier runs. Two solves: the first compiles, the second is warm; compile ~ first - second.
"""

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["JAX_COMPILATION_CACHE_DIR"] = tempfile.mkdtemp(prefix="jaxcache_")

import jax

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[2]))
from bellman_compiler.solver import FactoredGridSearch, solve
from lcm.solver_api import ResultRetention
from survey_models import models


def main(solver, wanted):
    for name, model, params in models():
        if wanted not in name:
            continue
        times = []
        for _ in range(2):
            t0 = time.perf_counter()
            if solver == "gridsearch":
                res = model.solve(
                    params=params,
                    log_level="off",
                    runtime_checks=False,
                    retention=ResultRetention.VALUES,
                )
                jax.block_until_ready(res.values[0])
                extra = ""
            else:
                sol = solve(model, params, FactoredGridSearch())
                extra = (
                    (
                        f"  (of the first run: compile {sol.compile_seconds:.2f} s, "
                        f"backward induction {sol.run_seconds:.2f} s)"
                    )
                    if not times
                    else ""
                )
            times.append(time.perf_counter() - t0)
            if extra:
                first_extra = extra
        print(
            f"{solver:10s} {name:30s} first {times[0]:7.2f} s  warm {times[1]:7.2f} s  "
            f"compile ~ {times[0] - times[1]:6.2f} s"
            + (first_extra if solver != "gridsearch" else ""),
            flush=True,
        )
        return


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
