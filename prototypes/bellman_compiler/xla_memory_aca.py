"""Compile one ACA regime and print XLA's memory analysis next to the planner's estimate.

    XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async \
        pixi run -e benchmarks-cuda12 python prototypes/bellman_compiler/xla_memory_aca.py \
        [--production] [--budget=GiB ...] [--buffers] REGIME

Compiling only plans XLA's buffers, nothing is executed, so a program larger than the GPU
still compiles. `--budget=8` picks the planner's schedule for an 8 GiB budget
(`--budget=none`: no loops); `--buffers` lists the largest buffers of the optimized HLO.
"""

import re
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "prototypes/bellman_compiler"))
sys.path.insert(0, str(root))
from bellman_compiler import codegen
from bellman_compiler import rules as R
from bellman_compiler.frontend import lower, model_context
from bellman_compiler.planner import BellmanPlan, auto_schedules, candidate_plans
from bellman_compiler.solver import FactoredGridSearch

GiB = 2**30
_BYTES = {"f64": 8, "f32": 4, "s32": 4, "s64": 8, "pred": 1, "u8": 1, "s8": 1}


# the benchmark grids, smaller still: enough to verify results, cheap to compile
SMALL_GRIDS = dict(
    aime_points_per_segment=(2, 2, 2, 2),
    n_hcc_persistent_gridpoints=2,
    n_hcc_transitory_gridpoints=2,
    n_wage_res_gridpoints=2,
)


def build(production: bool | str):
    """ACA: `True` production grids, `False` benchmark grids, `"small"` SMALL_GRIDS."""
    import dataclasses

    from aca_model.agent.preferences import BenchmarkPrefType, PrefType
    from aca_model.benchmark import create_benchmark_model, get_benchmark_params
    from aca_model.config import BENCHMARK_GRID_CONFIG, GRID_CONFIG

    from lcm import DiscreteGrid

    if production == "small":
        kw = dict(
            pref_type_grid=DiscreteGrid(category_class=BenchmarkPrefType),
            grid_config=dataclasses.replace(BENCHMARK_GRID_CONFIG, **SMALL_GRIDS),
        )
    elif production:
        kw = dict(
            pref_type_grid=DiscreteGrid(category_class=PrefType),
            grid_config=GRID_CONFIG,
        )
    else:
        kw = dict(pref_type_grid=DiscreteGrid(category_class=BenchmarkPrefType))
    model = create_benchmark_model(lottery_contraction=True, **kw)
    return model, get_benchmark_params(model=model)[2]


def cheapest_plan(ctx, regime):
    periods, targets = ctx.period_groups(regime)[0]
    enabled = FactoredGridSearch().enabled
    plans = []
    for split in (True, False):
        ir = lower(ctx, regime, periods, targets, split_reads=split)
        dec = (
            R.apply_shared_draws(ir, True, ctx.flat)
            + R.apply_scopes(ir, True)
            + R.apply_additive_split(ir, True)
        )
        plans += candidate_plans(ir, enabled, dec)
    plans.sort(key=lambda p: (p.work, p.peak_bytes()))
    return plans[0], periods, targets


def schedule_for(plan, gib):
    if gib is None:
        return plan.schedule
    for s in auto_schedules(plan, gib * GiB):
        if (
            BellmanPlan(plan.ir, plan.steps, plan.decisions, plan.order, s).peak_bytes()
            <= gib * GiB
        ):
            return s
    return s


def largest_buffers(hlo: str, k: int = 10):
    rows = {}
    for line in hlo.splitlines():
        m = re.match(
            r"\s*(?:ROOT )?%?[\w.\-]+ = (f64|f32|s32|s64|pred|u8|s8)\[([0-9,]*)\]", line
        )
        if m:
            dt, dims = m.groups()
            n = 1
            for d in filter(None, dims.split(",")):
                n *= int(d)
            rows[f"{dt}[{dims}]"] = n * _BYTES[dt]
    return sorted(rows.items(), key=lambda kv: -kv[1])[:k]


def main(argv):
    production = "--production" in argv
    budgets = [
        None if a.split("=")[1] == "none" else int(a.split("=")[1])
        for a in argv
        if a.startswith("--budget=")
    ] or [None]
    regimes = [a for a in argv if not a.startswith("--")]
    model, params = build(production)
    ctx = model_context(model, params)
    if regimes == ["all"]:
        regimes = [r for r in ctx.regimes if not ctx.regimes[r].terminal]
    for regime in regimes:
        measure(ctx, regime, budgets, production, argv)


def admit(ctx, regime, gib):
    """The solver's own admission: compile_group with a memory budget (compiles only)."""
    from bellman_compiler.solver import compile_group

    periods, targets = ctx.period_groups(regime)[0]
    t0 = time.perf_counter()
    g = compile_group(
        ctx,
        regime,
        periods,
        targets,
        FactoredGridSearch(memory_budget=gib * GiB, max_compiles=8),
    )
    p = g.plan
    print(
        f"  admit at {gib} GiB: {p.schedule.describe()} ({p.iterations()} iterations), "
        f"{p.admission}, {len(p.dropped)} schedules skipped, "
        f"{time.perf_counter() - t0:.0f} s"
    )
    for d in p.dropped[-3:]:
        print(f"      skipped: {d[:150]}")


def measure(ctx, regime, budgets, production, argv):
    if "--admit" in argv:
        print(regime)
        for gib in budgets:
            admit(ctx, regime, gib)
        return
    best, periods, targets = cheapest_plan(ctx, regime)
    codegen.attach_chunk_workspace(best, ctx, regime, periods[0])
    print(
        f"{regime} ({'production' if production else 'benchmark'} grids): "
        f"work {best.work:.3g}/period, device {jax.devices()[0]}"
    )
    args = codegen.arguments(ctx, regime, periods[0], {})
    specs = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(jnp.shape(x), jnp.asarray(x).dtype), args
    )
    specs["next_regime_to_V_arr"] = dict(codegen.v_specs(ctx, targets))
    for gib in budgets:
        sched = schedule_for(best, gib)
        plan = BellmanPlan(best.ir, best.steps, best.decisions, best.order, sched)
        t0 = time.perf_counter()
        compiled = (
            jax.jit(lambda kw, _p=plan: codegen.emit(_p)(**kw)).lower(specs).compile()
        )
        m = compiled.memory_analysis()
        label = "no loops" if gib is None else f"budget {gib} GiB"
        est, xla = plan.peak_bytes(), m.temp_size_in_bytes + m.output_size_in_bytes
        print(
            f"  {label:14s} {sched.describe()[:44]:44s} planner {est / GiB:7.2f} GiB | "
            f"XLA {xla / GiB:7.2f} GiB | planner/XLA {est / max(xla, 1):5.2f} "
            f"(compile {time.perf_counter() - t0:.0f} s)",
            flush=True,
        )
        if "--buffers" in argv:
            for shape, b in largest_buffers(compiled.as_text()):
                print(f"      {b / GiB:7.2f} GiB  {shape}")


if __name__ == "__main__":
    main(sys.argv[1:])
