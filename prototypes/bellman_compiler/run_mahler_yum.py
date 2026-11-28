"""Demonstrate the Bellman compiler prototype on Mahler & Yum (2024).

Every section checks its result against pylcm's GridSearch, which stays the oracle.

    pixi run -e tests-cuda13 python prototypes/bellman_compiler/run_mahler_yum.py [sections]

Sections: ir, solve, overrides, schedules, admission, rules, semiring, numerics
(default: all). GridSearch solutions are cached in prototypes/bellman_compiler/.cache.
"""

import dataclasses
import sys
import time
from dataclasses import make_dataclass
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import lcm_examples.mahler_yum_2024 as my
from bellman_compiler import codegen
from bellman_compiler import rules as R
from bellman_compiler import tables as T
from bellman_compiler.frontend import lower, model_context
from bellman_compiler.ir import log_sum_exp
from bellman_compiler.planner import Schedule
from bellman_compiler.solver import FactoredGridSearch, compile_group, solve
from lcm import DiscreteGrid, IrregSpacedGrid, Model, categorical
from lcm.typing import ScalarInt
from oracle import gridsearch_values

LINE = "=" * 100


def header(title):
    print(f"\n{LINE}\n{title}\n{LINE}", flush=True)


def compare(values, reference, label, regimes=None) -> float:
    worst_abs = worst_rel = 0.0
    n = 0
    for p, vs in values.items():
        for r, v in vs.items():
            if regimes and r not in regimes:
                continue
            ref = reference[p][r]
            assert v.shape == ref.shape, (p, r, v.shape, ref.shape)
            assert np.array_equal(np.isfinite(v), np.isfinite(ref)), (
                p,
                r,
                "finite pattern",
            )
            assert np.array_equal(np.isnan(v), np.isnan(ref)), (p, r, "NaN pattern")
            fin = np.isfinite(ref)
            d = np.abs(v[fin] - ref[fin])
            if d.size:
                worst_abs = max(worst_abs, float(d.max()))
                worst_rel = max(
                    worst_rel, float((d / np.maximum(1.0, np.abs(ref[fin]))).max())
                )
            n += 1
    print(
        f"  {label}: {n} value arrays, same finite/NaN pattern, max abs diff {worst_abs:.2e}, "
        f"max rel diff {worst_rel:.2e}",
        flush=True,
    )
    return worst_rel


# --------------------------------------------------------------------------- models


def full_model():
    model = my.create_model()
    params, _ = my.create_inputs(
        seed=0, n_simulation_subjects=4, params=my.START_PARAMS
    )
    return model, params


def small_model(n_wealth=10, n_effort=4):
    """Mahler-Yum with coarser wealth/saving and effort grids, for brute-force plans."""
    effort = categorical(ordered=True)(
        make_dataclass("Effort", [(f"level_{i}", ScalarInt) for i in range(n_effort)])
    )
    pts = np.array(
        [
            float(30.0 * (np.exp(np.log(100.0) / (n_wealth - 1) * i) - 1.0) / 99.0)
            for i in range(n_wealth)
        ]
    )

    def shrink(r):
        states, actions = dict(r.states), dict(r.actions)
        for d, k in ((states, "wealth"), (actions, "saving")):
            if k in d:
                d[k] = IrregSpacedGrid(points=pts)
        for d, k in ((states, "lagged_effort"), (actions, "effort")):
            if k in d:
                d[k] = DiscreteGrid(category_class=effort)
        return dataclasses.replace(r, states=states, actions=actions)

    regimes = {
        "working": shrink(my.WORKING_REGIME),
        "retirement": shrink(my.RETIREMENT_REGIME),
        "dead": my.DEAD_REGIME,
    }
    model = Model(
        edges=my.MODEL_EDGES,
        regimes=regimes,
        ages=my.ages,
        regime_id_class=my.RegimeId,
        initial_nodes={my.ages.exact_values[0]: "working"},
        fixed_params={
            "effort_grid": jnp.linspace(0, 1, n_effort),
            "productivity_type_multiplier": my.productivity_type_multiplier,
            "sigma": my.risk_aversion,
            "health_intercept": my.health_intercept,
            "health_age_effects": my.health_age_effects,
            "good_health_coefficient": my.good_health_coefficient,
            "health_type_coefficient": my.health_type_coefficient,
            "college_coefficient": my.college_coefficient,
            "health_effort_coefficient": my.health_effort_coefficient,
            "lagged_health_effort_coefficient": my.lagged_health_effort_coefficient,
            "survival_probs": my._SURVIVAL_PROBS,
        },
    )
    params, _ = my.create_inputs(
        seed=0, n_simulation_subjects=4, params=my.START_PARAMS
    )
    return model, params


# --------------------------------------------------------------------------- sections


def section_ir(model, params, gs):
    header("1. Front end: bodies (facts per function) and the factor graph")
    ctx = model_context(model, params)
    periods, targets = ctx.period_groups("working")[0]
    ir = lower(ctx, "working", periods, targets)
    print("facts per function (from the traced jaxprs)")
    for name, fa in ir.bodies.items():
        facts = "; ".join(fa.describe())
        print(
            f"  {name:32s} reads ({', '.join(sorted(fa.scope))})"
            + (f"  {{{facts}}}" if facts else "")
        )
    print("\nlowered IR (no rewrites yet: full scopes, utility is one term)\n")
    print(ir.pretty())
    decisions = R.apply_scopes(ir, True) + R.apply_additive_split(ir, True)
    print("\nIR' after the factor-graph rules\n")
    for d in decisions:
        print(f"  {d.rule:16s} {d.status}: {d.detail}")
    print()
    print(ir.pretty())


def section_solve(model, params, gs, gs_seconds):
    header("2. Full solve with FactoredGridSearch() vs GridSearch")
    sol = solve(model, params, FactoredGridSearch())
    print(sol.plan("working", 0).pretty())
    print()
    compare(sol.values, gs, "FactoredGridSearch vs GridSearch")
    t0 = time.perf_counter()
    sol2 = solve(model, params, FactoredGridSearch())
    print(
        f"  compile (all {len(sol.groups)} groups) {sol.compile_seconds:.1f} s, backward "
        f"induction {sol.run_seconds * 1e3:.0f} ms (first) / {sol2.run_seconds * 1e3:.0f} ms "
        f"(second run, {time.perf_counter() - t0:.1f} s with compile)"
    )
    t0 = time.perf_counter()
    model.solve(params=params, log_level="off")
    print(
        f"  GridSearch model.solve: {time.perf_counter() - t0:.1f} s in this process "
        f"({gs_seconds:.1f} s when the cache was filled)"
    )
    return sol


def section_overrides(model, params, gs, base):
    header("3. Inspecting and overriding plans")
    print("opaque=('adjustment_cost_penalty',): its select fact is not used\n")
    sol = solve(
        model,
        params,
        FactoredGridSearch(opaque=("adjustment_cost_penalty",)),
        regimes=("working", "retirement", "dead"),
    )
    p = sol.plan("working", 0)
    for d in p.decisions:
        if d.rule in ("stay_switch_split", "additive_split"):
            print(f"  {d.rule:18s} {d.status:8s} {d.detail}")
    print(
        f"  work per period {p.work / 1e6:.0f}M (default plan {base.plan('working', 0).work / 1e6:.0f}M)"
    )
    compare(sol.values, gs, "opaque penalty vs GridSearch")

    print("\nillegal override: an expectation outside a max")
    try:
        solve(
            model,
            params,
            FactoredGridSearch(
                elimination_order={
                    "working": ("labor_supply", "health'@working", "effort", "saving")
                }
            ),
            regimes=("working",),
        )
    except R.IllegalOverride as e:
        print(f"  IllegalOverride: {e}")

    print("\nlegal override: elimination_order effort -> labor_supply -> saving")
    ctx = model_context(model, params)
    periods, targets = ctx.period_groups("working")[0]
    g = compile_group(
        ctx,
        "working",
        periods,
        targets,
        FactoredGridSearch(
            elimination_order={"working": ("effort", "labor_supply", "saving")}
        ),
    )
    print("\n".join("  " + line for line in g.plan.pretty().splitlines()))
    p = periods[-1]
    v = np.asarray(
        g.compiled(
            codegen.arguments(
                ctx, "working", p, {t: jnp.asarray(gs[p + 1][t]) for t in targets}
            )
        )
    )
    compare({p: {"working": v}}, gs, f"period {p}, overridden order vs GridSearch")


def section_schedules(model, params, gs, base):
    header("4. Schedules: no outer state loop, loops placed per step")
    ctx = model_context(model, params)
    periods, targets = ctx.period_groups("working")[0]
    p = periods[-1]
    nxt = {t: jnp.asarray(gs[p + 1][t]) for t in targets}
    ref = None
    for sched in (
        Schedule(),
        Schedule(loops=(("wealth", 10),)),
        Schedule(loops=(("wealth", 10),), store=frozenset({"t4"})),
        Schedule(stream=("t6", 10)),
        Schedule(loops=(("lagged_effort", 8),), stream=("t6", 5)),
        Schedule(loops=(("wealth", 5), ("lagged_effort", 4))),
    ):
        g = compile_group(
            ctx,
            "working",
            periods,
            targets,
            FactoredGridSearch(schedule={"working": sched}),
        )
        v = np.asarray(g.compiled(codegen.arguments(ctx, "working", p, nxt)))
        t0 = time.perf_counter()
        for _ in range(5):
            out = g.compiled(codegen.arguments(ctx, "working", p, nxt))
        jax.block_until_ready(out)
        ms = (time.perf_counter() - t0) / 5 * 1e3
        if ref is None:
            ref = v
            verdict = "reference"
        elif np.array_equal(v, ref):
            verdict = "bit-identical to the unlooped plan"
        else:
            verdict = f"max abs diff {float(np.max(np.abs(v - ref))):.1e} vs the unlooped plan"
        print(
            f"\n  {sched.describe()}: {ms:.1f} ms/period, {verdict}; {g.plan.admission}"
        )
        if (
            sched.loops in ((("wealth", 10),), (("wealth", 5), ("lagged_effort", 4)))
            or sched.stream
        ):
            print("\n".join("    " + line for line in g.plan.schedule_lines()))
    print("\n  illegal schedule: a loop over an action")
    try:
        compile_group(
            ctx,
            "working",
            periods,
            targets,
            FactoredGridSearch(schedule={"working": Schedule(loops=(("saving", 10),))}),
        )
    except R.IllegalOverride as e:
        print(f"  IllegalOverride: {e}")


def section_program(model, params, gs):
    header("1b. The computation that runs: the working regime's plan as emitted code")
    ctx = model_context(model, params)
    periods, targets = ctx.period_groups("working")[0]
    g = compile_group(ctx, "working", periods, targets, FactoredGridSearch())
    print(g.plan.program())
    hlo = g.compiled.as_text()
    print(
        f"\n  XLA program: {hlo.count(' fusion(') + hlo.count('fusion.')} fusion "
        f"references, {len(hlo.splitlines())} HLO lines; {g.plan.admission}"
    )
    gl = compile_group(
        ctx,
        "working",
        periods,
        targets,
        FactoredGridSearch(
            schedule={
                "working": Schedule(loops=(("lagged_effort", 8),), stream=("t6", 10))
            }
        ),
    )
    print(
        "\nthe same plan under a schedule with a loop and a streamed max-plus product:\n"
    )
    print(gl.plan.program())


def section_admission(model, params, gs):
    header("5. Automatic scheduling: the same plan under shrinking memory budgets")
    ctx = model_context(model, params)
    periods, targets = ctx.period_groups("working")[0]
    p = periods[-1]
    nxt = {t: jnp.asarray(gs[p + 1][t]) for t in targets}
    print(
        f"  {'budget':>8s}  {'schedule':44s} {'estimate':>9s} {'XLA':>9s} {'ms/period':>9s}  "
        "candidates dropped  check"
    )
    last = None
    for mib in (512, 128, 64, 32, 24, 16):
        try:
            g = compile_group(
                ctx,
                "working",
                periods,
                targets,
                FactoredGridSearch(memory_budget=mib * 2**20, max_compiles=12),
            )
        except MemoryError as e:
            n = len(str(e).splitlines()) - 1
            print(
                f"  {mib:6d}MiB  no plan fits ({n} candidates dropped; the output V alone is "
                "13.7 MiB, and the loop's concatenation needs about another copy)"
            )
            continue
        out = g.compiled(codegen.arguments(ctx, "working", p, nxt))
        jax.block_until_ready(out)
        t0 = time.perf_counter()
        out = g.compiled(codegen.arguments(ctx, "working", p, nxt))
        jax.block_until_ready(out)
        ms = (time.perf_counter() - t0) * 1e3
        ref = gs[p]["working"]
        rel = float(np.max(np.abs(np.asarray(out) - ref) / np.maximum(1, np.abs(ref))))
        xla = g.plan.admission.split("output ")[1].split(" (")[0]
        print(
            f"  {mib:6d}MiB  {g.plan.schedule.describe()[:44]:44s} "
            f"{g.plan.peak_bytes() / 2**20:7.1f}Mi {xla:>9s} {ms:9.1f}  "
            f"{len([d for d in g.plan.dropped if 'falling' not in d]):18d}  "
            f"rel diff {rel:.1e} vs GridSearch"
        )
        last = (mib, g)  # the tightest budget that admitted a plan
    if last is not None:
        print(f"\n  the {last[0]} MiB search, as the plan records it:")
        for d in last[1].plan.dropped[-6:]:
            print(f"    dropped {d}")
    print("\n  full solve at a 32 MiB budget")
    sol = solve(
        model, params, FactoredGridSearch(memory_budget=32 * 2**20, max_compiles=12)
    )
    for g in sol.groups:
        print(
            f"    {g.regime:10s} periods {g.periods[0]:2d}..{g.periods[-1]:2d}: "
            f"{g.plan.schedule.describe()}, {g.plan.admission.split(': ')[1]}"
        )
    compare(sol.values, gs, "32 MiB budget vs GridSearch")
    print(f"    backward induction {sol.run_seconds:.2f} s")


def section_rules(gs_small, model, params):
    header(
        "6. Rule by rule on a smaller Mahler-Yum (wealth/saving 10 points, effort 4 levels)"
    )
    print("Each rule disabled on its own, then all of them (the brute-force plan).")
    for disable in (
        (),
        ("stay_switch_split",),
        ("elimination_order",),
        ("early_expectation",),
        ("additive_split",),
        ("scopes",),
        R.ALL_RULES,
    ):
        opts = FactoredGridSearch(disable_rules=disable)
        sol = solve(model, params, opts)
        work = sol.plan("working", 0).work
        label = (
            "all rules (default)"
            if not disable
            else (
                "no rules (brute force)"
                if disable == R.ALL_RULES
                else f"without {disable[0]}"
            )
        )
        print(
            f"\n  {label}: working work/period {work / 1e6:.1f}M, run {sol.run_seconds:.2f} s, "
            f"schedule {sol.plan('working', 0).schedule.describe()}"
        )
        compare(sol.values, gs_small, "vs GridSearch")


def section_semiring(model, params):
    header("7. Another semiring: log-sum-exp over actions (smoothed max), small model")
    lse = log_sum_exp(0.05)
    fac = solve(model, params, FactoredGridSearch(semiring=lse))
    brute = solve(
        model, params, FactoredGridSearch(semiring=lse, disable_rules=R.ALL_RULES)
    )
    for d in fac.plan("working", 0).decisions:
        print(f"  {d.rule:18s} {d.status:8s} {d.detail}")
    compare(
        fac.values,
        brute.values,
        "factored log-sum-exp plan vs brute-force log-sum-exp plan",
    )


def section_numerics():
    header(
        "8. Numerical contract: support tracked apart from the weight's value (float64)"
    )
    w1 = T.Weight(jnp.array([1e-200, 1.0 - 1e-200]), ("d1",))
    w2 = T.Weight(jnp.array([1e-200, 1.0 - 1e-200]), ("d2",))
    v = jnp.array([[-jnp.inf, 0.0], [1.0, 2.0]])
    plain = jnp.einsum("a,b,ab->", w1.w, w2.w, jnp.where(jnp.isfinite(v), v, 0.0))
    naive = jnp.einsum("a,b,ab->", w1.w, w2.w, v)
    e = T.finalize(T.contract([w1, w2], T.etable(v, ("d1", "d2")), ()))
    print(f"  weights 1e-200 * 1e-200 underflow to {float(w1.w[0] * w2.w[0])}")
    print(
        f"  plain einsum of finite parts {float(plain):.6f}; einsum with the -inf "
        f"{float(naive)}; support-tracked expectation {float(e.value)}"
    )
    assert float(e.value) == -np.inf


def main(argv):
    sections = argv or [
        "ir",
        "program",
        "solve",
        "overrides",
        "schedules",
        "admission",
        "rules",
        "semiring",
        "numerics",
    ]
    print(f"devices {jax.devices()}, x64 {jax.config.jax_enable_x64}")
    model, params = full_model()
    gs, gs_seconds = gridsearch_values(model, params, "mahler_yum_full")
    base = None
    if "ir" in sections:
        section_ir(model, params, gs)
    if "program" in sections:
        section_program(model, params, gs)
    if set(sections) & {"solve", "overrides", "schedules"}:
        base = (
            section_solve(model, params, gs, gs_seconds)
            if "solve" in sections
            else solve(model, params, FactoredGridSearch())
        )
    if "overrides" in sections:
        section_overrides(model, params, gs, base)
    if "schedules" in sections:
        section_schedules(model, params, gs, base)
    if "admission" in sections:
        section_admission(model, params, gs)
    if set(sections) & {"rules", "semiring"}:
        smodel, sparams = small_model()
        gs_small, _ = gridsearch_values(smodel, sparams, "mahler_yum_small_10_4")
        if "rules" in sections:
            section_rules(gs_small, smodel, sparams)
        if "semiring" in sections:
            section_semiring(smodel, sparams)
    if "numerics" in sections:
        section_numerics()


if __name__ == "__main__":
    main(sys.argv[1:])
