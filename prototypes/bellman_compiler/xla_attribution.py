"""Attribute XLA's buffer allocations of one compiled ACA regime to the plan's steps.

    XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async \
        pixi run -e benchmarks-cuda12 python prototypes/bellman_compiler/xla_attribution.py \
        [--production] [--budget=GiB] REGIME DUMP_DIR

Compiles the plan with XLA's dumps on, reads the memory-usage report of the program
(allocations after buffer assignment: fusion internals never get one), and matches each
value's shape against the steps' tables (same multiset of axis sizes, ignoring size-1
axes). Prints the planner's per-step bytes and temporaries for the same steps.
"""

import os
import re
import sys
from collections import Counter
from pathlib import Path

dump = Path(sys.argv[-1]).resolve()
os.environ["XLA_FLAGS"] = f"--xla_dump_to={dump} --xla_dump_hlo_as_text"
sys.path.insert(0, str(Path(__file__).parent))
import jax
import jax.numpy as jnp

import xla_memory_aca as X
from bellman_compiler import codegen
from bellman_compiler.frontend import model_context
from bellman_compiler.planner import BellmanPlan

GiB = 2**30


def main(argv):
    production = "--production" in argv
    budget = next(
        (int(a.split("=")[1]) for a in argv if a.startswith("--budget=")), None
    )
    regime = [a for a in argv[:-1] if not a.startswith("--")][0]
    model, params = X.build(production)
    ctx = model_context(model, params)
    best, periods, targets = X.cheapest_plan(ctx, regime)
    plan = BellmanPlan(
        best.ir, best.steps, best.decisions, best.order, X.schedule_for(best, budget)
    )
    args = codegen.arguments(ctx, regime, periods[0], {})
    specs = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(jnp.shape(x), jnp.asarray(x).dtype), args
    )
    specs["next_regime_to_V_arr"] = dict(codegen.v_specs(ctx, targets))
    before = set(dump.glob("*memory-usage-report.txt")) if dump.exists() else set()
    compiled = jax.jit(lambda kw: codegen.emit(plan)(**kw)).lower(specs).compile()
    m = compiled.memory_analysis()
    reports = sorted(
        set(dump.glob("*memory-usage-report.txt")) - before,
        key=lambda p: p.stat().st_size,
    )
    report = reports[-1].read_text()
    ir = plan.ir
    depth = plan.placement()

    def key(sizes):
        return tuple(sorted(s for s in sizes if s != 1))

    by_shape: dict = {}
    for s in plan.steps:
        sizes = [ir.vars[a].size for a in s.axes]
        for a, w in plan.schedule.loops[: depth[s.id]]:
            sizes[s.axes.index(a)] = w
        by_shape.setdefault(key(sizes), []).append(s)
    print(
        f"{regime}: {plan.schedule.describe()}, planner peak {plan.peak_bytes() / GiB:.3f} GiB, "
        f"XLA {(m.temp_size_in_bytes + m.output_size_in_bytes) / GiB:.3f} GiB"
    )
    print("  largest allocations (size, values) -> matching steps")
    for line in report.splitlines():
        mm = re.match(
            r"\s*[\d.]+[KMG]iB\(\s*\d+%\);\s*([\d.]+[KMG]iB);\s*\d+;\s*(\d+); (.*)",
            line,
        )
        if not mm:
            continue
        size, n, shapes = mm.groups()
        found = Counter()
        for _dt, dims in re.findall(
            r"(f64|f32|s32|s64|u32|pred|u8)\[([0-9,]*)\]", shapes
        ):
            sizes = [int(d) for d in dims.split(",") if d]
            for s in by_shape.get(key(sizes), []):
                found[f"{s.id}:{s.kind}"] += 1
        print(
            f"  {size:>10s} {n:>3s} values  {shapes[:90]:90s} -> {', '.join(found) or '?'}"
        )
    print("  planner, largest steps: output / temporaries (per block)")
    rows = [
        (plan.block_bytes(s, depth[s.id]), plan.temp_bytes(s, depth[s.id], depth), s)
        for s in plan.steps
    ]
    for out, tmp, s in sorted(rows, key=lambda r: -(r[0] + r[1]))[:12]:
        print(
            f"    {s.id:5s} {s.kind:8s} out {out / 2**20:9.1f} MiB  temp {tmp / 2**20:9.1f} MiB  "
            f"[{', '.join(s.axes)}]  {s.note[:50]}"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
