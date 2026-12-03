"""`FactoredGridSearch`: the compiler pipeline and a backward induction around it.

    regime DAG --lower--> IR --rewrite--> IR' --plan--> BellmanPlan --codegen--> program
                (bodies,     (scopes,       (order, schedule,      (one JAX function per
                 facts)       split)         store vs recompute)    regime and period group)

Choosing a plan, in three layers:

1. rules produce the legal rewrites (brute force, with no rewrites, is always legal);
2. the cost model ranks candidate plans (every legal elimination order) and their
   schedules by work, and drops every one whose estimated tables exceed the budget;
3. admission compiles the best remaining candidate and checks it against XLA's own
   memory report; if it does not fit, the next candidate is tried, down to brute force.

The prototype runs its own backward induction over all regimes of a pylcm model and
stores one value function per regime and period, exactly like `GridSearch`.
"""

import time
from dataclasses import dataclass, field

import jax
import numpy as np

from lcm.solvers import GridSearch as _GridSearch

from . import codegen
from . import rules as R
from .frontend import (
    ModelContext,
    NotRepresentable,
    aggregation,
    lower,
    model_context,
)
from .ir import MAX_PLUS, Semiring
from .opaque import OpaqueRegime
from .planner import BellmanPlan, Schedule, auto_schedules, candidate_plans


@dataclass(frozen=True, kw_only=True)
class FactoredGridSearch(_GridSearch):
    """The factored solver, as a pylcm solver and as options of the standalone `solve`.

    In pylcm: `Regime(..., solver=FactoredGridSearch())`, solved by `model.solve()`. A
    subclass of `GridSearch`, so pylcm treats it as shipped: regimes the IR cannot
    lower get GridSearch's own kernels, and simulation replays decisions as for
    GridSearch (the values are GridSearch's to rounding). All options default to
    letting the compiler decide.
    """

    elimination_order: dict | None = None  # regime -> order (actions, optionally draws)
    store: tuple[str, ...] = ()  # step ids forced out of every loop
    disable_rules: tuple[str, ...] = ()
    force_rules: tuple[
        str, ...
    ] = ()  # optional rules applied even when not cheaper (tests)
    opaque: tuple[str, ...] = ()  # functions whose bodies are not used for facts
    schedule: dict | None = None  # regime -> Schedule override
    semiring: Semiring = MAX_PLUS
    memory_budget: int = 4 * 2**30
    max_compiles: int = 6
    fallback: bool = True  # unrepresentable regimes run GridSearch's own period core
    force_fallback: tuple[str, ...] = ()  # regimes always run as the fallback
    verbose: bool = False  # progress lines (planning, admission) in pylcm's solve

    def __hash__(
        self,
    ):  # dict-valued options: hash by value, as pylcm may key on solvers
        return hash(repr(self))

    def build_period_kernels(self, *, context):
        """pylcm's hook: the factored kernels, or GridSearch's where the IR does not lower."""
        from .pylcm_solver import build_factored_kernels

        if context.regime_name not in self.force_fallback:
            kernels = build_factored_kernels(self, context)
            if kernels is not None:
                return kernels
        return super().build_period_kernels(context=context)

    @property
    def enabled(self) -> set:
        unknown = set(self.disable_rules) - set(R.ALL_RULES)
        if unknown:
            raise R.IllegalOverride(f"unknown rules {sorted(unknown)}")
        return set(R.ALL_RULES) - set(self.disable_rules)


@dataclass
class CompiledGroup:
    regime: str
    periods: tuple[int, ...]
    targets: tuple[str, ...]
    plan: BellmanPlan
    compiled: object
    compile_seconds: float


@dataclass
class Solution:
    values: dict  # period -> regime -> np.ndarray
    groups: list[CompiledGroup] = field(default_factory=list)
    fallbacks: list = field(default_factory=list)  # opaque.OpaquePeriod
    compile_seconds: float = 0.0
    run_seconds: float = 0.0

    def plan(self, regime: str, period: int) -> BellmanPlan:
        return next(
            g.plan for g in self.groups if g.regime == regime and period in g.periods
        )


def compile_group(
    ctx: ModelContext,
    regime: str,
    periods,
    targets,
    opts: FactoredGridSearch,
    _dropped: list | None = None,
    log=None,
) -> CompiledGroup:
    t0 = time.perf_counter()
    enabled = opts.enabled
    # the rules that change the factor graph give IR variants; the cost model picks
    plans = []
    variants = [True, False] if "split_reads" in enabled else [False]
    split_ok, split_why = R.split_reads_legal(aggregation(ctx, regime)[1])
    if not split_ok:
        variants = [False]
    for split in variants:
        ir = lower(
            ctx,
            regime,
            periods,
            targets,
            opaque=opts.opaque,
            semiring=opts.semiring,
            split_reads=split,
        )
        reads = [f for f in ir.factors if f.interp or f.coords]
        if split and not reads:
            variants = [True]  # nothing to split: one variant is enough
        decisions = R.apply_shared_draws(ir, "shared_draws" in enabled, ctx.flat)
        decisions += R.apply_scopes(
            ir, "scopes" in enabled, "declared_scopes" in enabled
        )
        decisions += R.apply_additive_split(ir, "additive_split" in enabled)
        if reads:
            laws = sorted(
                {b for f in reads for b in (f.bodies or ())}
                | {c[4] for f in reads for c in f.coords}
            )
            decisions.append(
                R.Decision(
                    "split_reads",
                    "applied"
                    if split
                    else (
                        "disabled"
                        if "split_reads" not in enabled
                        else ("refused" if not split_ok else "not used")
                    ),
                    (
                        "interpolated axes read one at a time, after the sums that precede them: "
                        if split
                        else (
                            split_why + ": "
                            if not split_ok
                            else "one joint read of all interpolated axes, as GridSearch: "
                        )
                    )
                    + ", ".join(laws),
                )
            )
        draw_order = action_order = None
        order = (opts.elimination_order or {}).get(regime)
        if order is not None:
            draw_order, action_order = R.check_order(ir, tuple(order))
        plans += candidate_plans(
            ir,
            enabled,
            decisions,
            force=set(opts.force_rules),
            action_order=action_order,
            draw_order=draw_order,
        )
        if split and not reads:
            break
    plans.sort(key=lambda p: (p.work, p.peak_bytes()))
    override = (opts.schedule or {}).get(regime)
    if override is not None:
        R.check_schedule(ir, override)
    specs = codegen.v_specs(ctx, targets)
    dropped: list[str] = list(_dropped or [])
    compiles = 0
    for plan in plans:
        codegen.attach_chunk_workspace(plan, ctx, regime, periods[0])
        scheds = (
            [override]
            if override is not None
            else list(auto_schedules(plan, opts.memory_budget, opts.store))
        )
        # XLA reorders independent steps, so the planner's absolute peak is off by a
        # factor that depends on the plan but barely on its schedule: the first compile
        # of a plan calibrates the estimates of its other schedules. Schedules run from
        # loose to tight; after calibrating, a looser one skipped by the raw estimate
        # that now fits is tried first.
        ratio = None
        skipped: list = []
        pending = list(scheds)
        best_fit = None
        while pending:
            sched = pending.pop(0)
            p_s = _with_schedule(plan, sched)
            order_s = " -> ".join(
                a if isinstance(a, str) else "+".join(a) for a in p_s.order[1]
            )
            label = f"order {order_s or '-'}, {sched.describe()}"
            est = p_s.peak_bytes() * (ratio or 1.0)
            if est > opts.memory_budget:
                dropped.append(
                    f"{label}: estimated {est / 2**20:.0f} MiB > budget "
                    f"{opts.memory_budget / 2**20:.0f} MiB"
                    + (f" (calibrated x{ratio:.2f} by XLA)" if ratio else "")
                )
                if ratio is None:
                    skipped.append(sched)
                continue
            if compiles >= opts.max_compiles:
                break
            compiles += 1
            tc = time.perf_counter()
            compiled, need = codegen.compile_and_measure(
                codegen.emit(p_s),
                ir,
                specs,
                codegen.arguments(ctx, regime, periods[0], {}),
            )
            if log:
                log(
                    f"    XLA compile {compiles}: {label[:70]}: needs {need / 2**20:.0f} MiB "
                    f"(estimate {p_s.peak_bytes() / 2**20:.0f} MiB), "
                    f"{time.perf_counter() - tc:.1f} s"
                )
            first = ratio is None
            if need and p_s.peak_bytes():
                ratio = need / p_s.peak_bytes()
            if need > opts.memory_budget:
                dropped.append(
                    f"{label}: XLA needs {need / 2**20:.0f} MiB > budget "
                    f"{opts.memory_budget / 2**20:.0f} MiB"
                )
                continue
            if first and ratio is not None and best_fit is None:
                looser = [
                    s
                    for s in skipped
                    if _with_schedule(plan, s).peak_bytes() * ratio
                    <= opts.memory_budget
                ]
                if looser:
                    # the raw estimate was too high: try the loosest schedule that fits now
                    best_fit = (p_s, compiled, need)
                    pending = looser[:1]
                    continue
            p_s.dropped = dropped
            p_s.admission = (
                f"admitted: XLA temp+output {need / 2**20:.1f} MiB "
                f"(budget {opts.memory_budget / 2**20:.0f} MiB, "
                f"estimate x{need / max(p_s.peak_bytes(), 1):.2f})"
            )
            return CompiledGroup(
                regime,
                tuple(periods),
                tuple(targets),
                p_s,
                compiled,
                time.perf_counter() - t0,
            )
        if best_fit is not None:
            # the looser schedule did not fit after all: keep the one that did
            p_s, compiled, need = best_fit
            p_s.dropped = dropped
            p_s.admission = (
                f"admitted: XLA temp+output {need / 2**20:.1f} MiB "
                f"(budget {opts.memory_budget / 2**20:.0f} MiB, "
                f"estimate x{need / max(p_s.peak_bytes(), 1):.2f})"
            )
            return CompiledGroup(
                regime,
                tuple(periods),
                tuple(targets),
                p_s,
                compiled,
                time.perf_counter() - t0,
            )
    if enabled:
        # last resort: the brute-force plan
        brute = FactoredGridSearch(
            disable_rules=R.ALL_RULES,
            memory_budget=opts.memory_budget,
            semiring=opts.semiring,
            max_compiles=opts.max_compiles,
        )
        if log:
            log("    no factored plan fits: trying the brute-force plan")
        return compile_group(
            ctx,
            regime,
            periods,
            targets,
            brute,
            _dropped=dropped + ["-> falling back to the brute-force plan"],
            log=log,
        )
    msg = f"{regime}: no plan fits the memory budget\n  " + "\n  ".join(dropped)
    raise MemoryError(msg)


def _with_schedule(plan: BellmanPlan, sched: Schedule) -> BellmanPlan:
    return BellmanPlan(plan.ir, plan.steps, plan.decisions, plan.order, sched)


# compiled groups and fallback regimes, reused by every solve of the same model whose
# parameters have the same shapes: (id(model), regime, ...) -> (model, compiled)
_CACHE: dict = {}

_T0 = time.perf_counter()


def _log(msg: str) -> None:
    """A progress line with elapsed time and the process's current host RAM."""
    try:
        with open("/proc/self/statm") as f:
            rss = int(f.read().split()[1]) * 4096 / 2**20
    except OSError:
        rss = float("nan")
    print(f"[{time.perf_counter() - _T0:7.1f}s {rss:7.0f} MiB] {msg}", flush=True)


def solve(
    model,
    params,
    opts: FactoredGridSearch | None = None,
    *,
    regimes: tuple[str, ...] | None = None,
    verbose: bool = False,
) -> Solution:
    """Backward induction: compiled plans where the IR applies, GridSearch's core elsewhere."""
    opts = opts or FactoredGridSearch()
    t0 = time.perf_counter()
    ctx = model_context(model, params)
    shapes = str(
        jax.tree.map(lambda x: (np.shape(x), str(np.asarray(x).dtype)), ctx.flat)
    )
    sol = Solution(values={})
    runners: dict = {}  # period -> [(regime, targets, run)]
    log = _log if verbose else None
    todo = [
        (r, pg) for r in (regimes or tuple(ctx.regimes)) for pg in ctx.period_groups(r)
    ]
    n_groups, i_group = len(todo), 0
    for r in regimes or tuple(ctx.regimes):
        opaque_regime = None
        for periods, targets in ctx.period_groups(r):
            i_group += 1
            reason = None
            tg = time.perf_counter()
            if log:
                log(
                    f"group {i_group}/{n_groups}: {r} periods {periods[0]}..{periods[-1]}"
                )
            if r in opts.force_fallback:
                reason = "forced by force_fallback"
            else:
                key = (id(model), r, periods, targets, repr(opts), shapes)
                try:
                    hit = _CACHE.get(key)
                    g = (
                        hit[1]
                        if hit is not None and hit[0] is model
                        else compile_group(ctx, r, periods, targets, opts, log=log)
                    )
                    _CACHE[key] = (model, g)
                except NotRepresentable as e:
                    if not opts.fallback:
                        raise
                    reason = str(e)
                except MemoryError as e:
                    if not opts.fallback:
                        raise
                    reason = (
                        f"no factored plan fits the budget ({str(e).splitlines()[0]})"
                    )
            if reason is None:
                sol.groups.append(g)
                for p in periods:
                    runners.setdefault(p, []).append((r, g.targets, g))
                if log:
                    log(
                        f"  compiled in {time.perf_counter() - tg:.1f} s: "
                        f"{g.plan.schedule.describe()}, {g.plan.admission}"
                    )
                continue
            if opaque_regime is None:
                okey = (id(model), r, repr(opts), shapes)
                hit = _CACHE.get(okey)
                if hit is not None and hit[0] is model:
                    opaque_regime = hit[1]
                    opaque_regime.refresh(ctx)
                else:
                    opaque_regime = OpaqueRegime(ctx, r, reason, opts.memory_budget)
                    _CACHE[okey] = (model, opaque_regime)
            for p in periods:
                targets_p = ctx.targets(r, p)
                op = opaque_regime.periods.get(p) or opaque_regime.compile(
                    p, codegen.value_specs(ctx, targets_p)
                )
                sol.fallbacks.append(op)
                runners.setdefault(p, []).append((r, None, opaque_regime))
            if log:
                log(f"  fallback in {time.perf_counter() - tg:.1f} s: {reason[:120]}")
    sol.compile_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    V: dict = {}
    C: dict = {}  # continuation payloads published by fallback kernels, rolled like pylcm
    if log:
        log(f"compiled all {n_groups} groups in {sol.compile_seconds:.1f} s; solving")
    for p in sorted(runners, reverse=True):
        V[p] = {}
        published = {}
        tp = time.perf_counter()
        for r, targets, runner in _same_period_order(runners[p], p):
            if isinstance(runner, OpaqueRegime):
                V[p][r], payload = runner.run(p, dict(V.get(p + 1, {})), dict(C), V[p])
                if payload is not None:
                    published[r] = payload
            else:
                # values keep pylcm's layout (a trailing axis of the regime's one
                # member); the program reads the targets' states only
                ranks = {
                    t: len(spec.shape)
                    for t, spec in codegen.v_specs(ctx, targets).items()
                }
                V_next = {
                    t: codegen.without_members_axis(V[p + 1][t], ranks[t], t)
                    for t in targets
                }
                V[p][r] = runner.compiled(codegen.arguments(ctx, r, p, V_next))[
                    ..., None
                ]
        if log:
            jax.block_until_ready(V[p])
            log(f"period {p}: {len(V[p])} regimes in {time.perf_counter() - tp:.2f} s")
        for r, internal in ctx.model._regimes.items():
            spec = internal.solution.continuation_spec
            if spec is None:
                continue
            if r in published:
                C[r] = published[r]
            elif spec.templates_by_period:
                C.pop(r, None)
    jax.block_until_ready(V)
    sol.run_seconds = time.perf_counter() - t0
    sol.values = {p: {r: np.asarray(v) for r, v in vs.items()} for p, vs in V.items()}
    sol.ctx = ctx
    return sol


def _same_period_reads(runner, period: int) -> set:
    """Regimes whose value of this period a runner reads (pylcm's transfer plans).

    Only fallback kernels read one: the IR refuses same-period references.
    """
    if not isinstance(runner, OpaqueRegime):
        return set()
    from _lcm.execution.scheduler import same_period_reads

    return {
        r
        for core in runner.periods[period].cores.values()
        for r in same_period_reads(plan=getattr(core, "input_transfer_plan", ()))
    }


def _same_period_order(runs, period: int):
    """Regimes another regime reads in the same period are solved first."""
    refs = {r: _same_period_reads(runner, period) for r, _, runner in runs}
    done, out, todo = set(), [], list(runs)
    while todo:
        for item in todo:
            if refs[item[0]] <= done | {item[0]} or not (
                refs[item[0]] & {x[0] for x in todo}
            ):
                out.append(item)
                done.add(item[0])
                todo.remove(item)
                break
        else:
            out += todo
            break
    return out
