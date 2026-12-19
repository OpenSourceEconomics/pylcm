"""Compile a regime's candidate plans and admit the first that fits the memory budget.

    regime DAG --lower--> IR --rewrite--> IR' --plan--> BellmanPlan --codegen--> program

- lower: the bodies and their facts;
- rewrite: scopes, splits;
- plan: elimination order, schedule, store vs recompute;
- codegen: one JAX function per regime and period group.

Choosing a plan, in three layers:

1. rules produce the legal rewrites (brute force, with no rewrites, is always legal);
2. the cost model ranks candidate plans (every legal elimination order) and their
   schedules by work, and drops every one whose estimated tables exceed the budget;
3. admission compiles the best remaining candidate and checks it against XLA's own
   memory report; if it does not fit, the next candidate is tried, down to brute force.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

import jax

from _lcm.bellman_compiler import rules
from _lcm.bellman_compiler.backend import codegen
from _lcm.bellman_compiler.backend.planner import (
    BellmanPlan,
    Schedule,
    StepId,
    auto_schedules,
    candidate_plans,
)
from _lcm.bellman_compiler.frontend.context import ModelContext
from _lcm.bellman_compiler.frontend.lower import lower
from _lcm.bellman_compiler.frontend.support import aggregation
from _lcm.bellman_compiler.ir.algebra import MAX_PLUS, Semiring
from _lcm.bellman_compiler.ir.graph import BellmanIR, VarName
from _lcm.bellman_compiler.rules.graph import split_reads
from _lcm.bellman_compiler.rules.plan import elimination_order
from lcm.typing import FunctionName, RegimeName

# Where admission reports its progress, line by line.
type Log = Callable[[str], None]

_logger = logging.getLogger("lcm")

_MIB = 2**20

# How far over the budget a raw estimate may be for admission to compile it anyway.
_CALIBRATE_WITHIN = 2.0


@dataclass(frozen=True, kw_only=True)
class PlanOptions:
    """How the compiler chooses a regime's plan; every option defaults to its choice.

    Not part of `FactoredGridSearch`'s public options: tests and diagnostics use them
    to force a plan, a schedule or a rule set.
    """

    memory_budget: int = 4 * 2**30

    elimination_order: frozendict[RegimeName, tuple[VarName, ...]] | None = None
    """Per regime: the order actions (and, optionally, draws) are eliminated in.

    A test instrument production never sets: forcing an action or draw order lets
    tests reach plans the planner does not choose on small models.
    """

    store: tuple[StepId, ...] = ()
    """Steps forced out of every loop.

    A test instrument production never sets: storing a step outside the loops lets
    tests reach plans the planner does not choose on small models.
    """

    disable_rules: tuple[rules.RuleName, ...] = ()
    """Rules the planner may not apply.

    Production disables all of them only for the brute-force fallback; disabling
    some is a test instrument that lets tests reach plans the planner does not choose
    on small models.
    """

    force_rules: tuple[rules.RuleName, ...] = ()
    """Optional rules applied even when they are not cheaper."""

    opaque: tuple[FunctionName, ...] = ()
    """Functions whose bodies are not read for facts."""

    schedule: frozendict[RegimeName, Schedule] | None = None
    """Per regime: a schedule that overrides the memory-driven ones.

    A test instrument production never sets: forcing loops or a streamed max step
    lets tests reach plans the planner does not choose on small models.
    """

    semiring: Semiring = MAX_PLUS

    max_compiles: int = 6
    """XLA compiles admission spends on a regime before it gives up a plan."""

    keep: tuple[VarName, ...] = ()
    """Actions and draws the plan leaves unreduced (`BellmanIR.keep`)."""

    @property
    def enabled(self) -> frozenset[rules.RuleName]:
        """Return the rules not disabled (`RuleName` admits only known rules)."""
        return frozenset(rules.ALL_RULES) - frozenset(self.disable_rules)


@dataclass(frozen=True, kw_only=True)
class CompiledGroup:
    """A regime and period group's admitted plan."""

    regime: RegimeName
    periods: tuple[int, ...]
    targets: tuple[RegimeName, ...]
    plan: BellmanPlan
    compile_seconds: float
    candidate: int
    """The plan's index among the candidates, cheapest first (`_candidates`)."""

    brute_force: bool
    """Whether the candidates are the brute-force plan's (every rule disabled)."""


def compile_group(
    *,
    ctx: ModelContext,
    regime: RegimeName,
    periods: tuple[int, ...],
    targets: tuple[RegimeName, ...],
    opts: PlanOptions,
    log: Log | None = None,
    dropped: tuple[str, ...] = (),
) -> CompiledGroup:
    """Return the cheapest plan whose program fits the memory budget.

    Raises `MemoryError` when not even the brute-force plan fits.
    """
    t0 = time.perf_counter()
    enabled = opts.enabled
    plans, ir = _candidates(
        ctx=ctx, regime=regime, periods=periods, targets=targets, opts=opts
    )
    override = (opts.schedule or {}).get(regime)
    if override is not None:
        rules.check_schedule(ir=ir, schedule=override)
    admission = _Admission(
        ctx=ctx,
        regime=regime,
        period=periods[0],
        opts=opts,
        specs=codegen.v_specs(ctx=ctx, targets=targets),
        log=log,
    )
    tally = _Tally(dropped=dropped)
    # the candidates of one group share their bodies, so one measurement serves all
    workspaces: codegen.ChunkWorkspaces = frozendict()
    for index, candidate in enumerate(plans):
        # the candidates were ranked on the default workspace estimate; the plan
        # admission reads is the candidate with its measured workspace
        plan, workspaces = codegen.attach_chunk_workspace(
            plan=candidate,
            ctx=ctx,
            period=periods[0],
            workspaces=workspaces,
        )
        schedules = (
            (override,)
            if override is not None
            else tuple(
                auto_schedules(plan=plan, budget=opts.memory_budget, store=opts.store)
            )
        )
        admitted, tally = admission.admit(plan=plan, schedules=schedules, tally=tally)
        if admitted is not None:
            return CompiledGroup(
                regime=regime,
                periods=periods,
                targets=targets,
                plan=admitted,
                compile_seconds=time.perf_counter() - t0,
                candidate=index,
                brute_force=not enabled,
            )
    if enabled:
        # last resort: the brute-force plan
        if log:
            log("    no factored plan fits: trying the brute-force plan")
        return compile_group(
            ctx=ctx,
            regime=regime,
            periods=periods,
            targets=targets,
            # every other option holds: the kept axes, a forced schedule or order
            opts=replace(opts, disable_rules=rules.ALL_RULES, force_rules=()),
            log=log,
            dropped=(*tally.dropped, "-> falling back to the brute-force plan"),
        )
    msg = f"{regime}: no plan fits the memory budget\n  " + "\n  ".join(tally.dropped)
    raise MemoryError(msg)


def _candidates(
    *,
    ctx: ModelContext,
    regime: RegimeName,
    periods: tuple[int, ...],
    targets: tuple[RegimeName, ...],
    opts: PlanOptions,
) -> tuple[tuple[BellmanPlan, ...], BellmanIR]:
    """Return every IR variant's candidate plans, cheapest first, and the last IR."""
    enabled = opts.enabled
    plans: list[BellmanPlan] = []
    ce = aggregation(ctx)[1]
    variants = split_reads.alternatives(enabled=enabled, certainty_equivalent=ce)
    ir = None
    for split in variants:
        ir = lower(
            ctx=ctx,
            periods=periods,
            targets=targets,
            opaque=opts.opaque,
            semiring=opts.semiring,
            split_reads=split,
            keep=tuple(opts.keep),
        )
        reads = tuple(f for f in ir.factors if f.interp or f.coords)
        ir, decisions = rules.run_graph_rules(ir=ir, enabled=enabled, flat=ctx.flat)
        if reads:
            decisions = (
                *decisions,
                split_reads.decide(
                    reads=reads, split=split, enabled=enabled, certainty_equivalent=ce
                ),
            )
        draw_order = action_order = None
        order = (opts.elimination_order or {}).get(regime)
        if order is not None:
            draw_order, action_order = elimination_order.check_order(
                ir=ir, order=tuple(order)
            )
        plans += candidate_plans(
            ir=ir,
            enabled=enabled,
            decisions=decisions,
            force=frozenset(opts.force_rules),
            action_order=action_order,
            draw_order=draw_order,
        )
        if split and not reads:
            break  # nothing to split: one variant is enough
    if ir is None:
        msg = "no IR variant was lowered"
        raise RuntimeError(msg)
    return tuple(sorted(plans, key=lambda p: (p.work, p.peak_bytes()))), ir


@dataclass(frozen=True, kw_only=True)
class _Tally:
    """What one regime's admission has spent and refused so far."""

    dropped: tuple[str, ...]
    """Why each plan or schedule that did not fit was dropped."""
    compiles: int = 0
    """XLA compiles spent so far."""
    calibration_failed: bool = False
    """A calibration compile did not fit: the other plans' would not either."""

    def dropping(self, reason: str) -> _Tally:
        return replace(self, dropped=(*self.dropped, reason))


@dataclass(frozen=True, kw_only=True)
class _Admission:
    """Compiles a plan's schedules until one fits; collects why the others did not.

    Each step takes the regime's `_Tally` and returns it updated with its result.
    """

    ctx: ModelContext
    regime: RegimeName
    period: int
    opts: PlanOptions
    specs: frozendict[RegimeName, jax.ShapeDtypeStruct]
    log: Log | None

    def _need(
        self, *, plan: BellmanPlan, label: str, tally: _Tally
    ) -> tuple[int, _Tally]:
        """Compile the plan's program; return the bytes XLA says it needs."""
        tally = replace(tally, compiles=tally.compiles + 1)
        tc = time.perf_counter()
        _, need = codegen.compile_and_measure(
            fn=codegen.emit(plan),
            v_specs=self.specs,
            example=codegen.arguments(
                ctx=self.ctx, period=self.period, v_next=frozendict()
            ),
        )
        if self.log:
            self.log(
                f"    XLA compile {tally.compiles}: {label[:70]}: needs "
                f"{need / _MIB:.0f} MiB (estimate {plan.peak_bytes() / _MIB:.0f} MiB), "
                f"{time.perf_counter() - tc:.1f} s"
            )
        return need, tally

    def admit(  # noqa: C901 - one branch per way a schedule is dropped
        self, *, plan: BellmanPlan, schedules: tuple[Schedule, ...], tally: _Tally
    ) -> tuple[BellmanPlan | None, _Tally]:
        """Return the plan under the first schedule that fits, or None.

        XLA reorders independent steps, so the planner's absolute peak is off by a
        factor that depends on the plan but barely on its schedule: the first compile
        of a plan calibrates the estimates of its other schedules. Schedules run from
        loose to tight; after calibrating, a looser one skipped by the raw estimate
        that now fits is tried first. When every schedule's raw estimate is over the
        budget, the tightest within `_CALIBRATE_WITHIN` of it is compiled anyway: the
        estimate may be the only thing that does not fit. Once such a compile does not
        fit, no other plan of the regime is calibrated: their tightest schedules
        estimate alike.
        """
        budget = self.opts.memory_budget
        ratio: float | None = None
        skipped: list[Schedule] = []
        pending = list(schedules)
        best_fit: tuple[BellmanPlan, int] | None = None
        while True:
            while pending:
                schedule = pending.pop(0)
                candidate = plan.with_schedule(schedule)
                label = self._label(candidate=candidate, schedule=schedule)
                est = candidate.peak_bytes() * (ratio or 1.0)
                if est > budget:
                    tally = tally.dropping(
                        f"{label}: estimated {est / _MIB:.0f} MiB > budget "
                        f"{budget / _MIB:.0f} MiB"
                        + (f" (calibrated x{ratio:.2f} by XLA)" if ratio else "")
                    )
                    if ratio is None:
                        skipped.append(schedule)
                    continue
                if tally.compiles >= self.opts.max_compiles:
                    break
                need, tally = self._measure(plan=candidate, label=label, tally=tally)
                if need is None:
                    continue
                first = ratio is None
                if need and candidate.peak_bytes():
                    ratio = need / candidate.peak_bytes()
                if need > budget:
                    tally = tally.dropping(
                        f"{label}: XLA needs {need / _MIB:.0f} MiB > budget "
                        f"{budget / _MIB:.0f} MiB"
                    )
                    continue
                if first and ratio is not None and best_fit is None:
                    looser = [
                        s
                        for s in skipped
                        if plan.with_schedule(s).peak_bytes() * ratio <= budget
                    ]
                    if looser:
                        # the raw estimate was too high: try the loosest that fits
                        best_fit = (candidate, need)
                        pending = looser[:1]
                        continue
                return self._admitted(plan=candidate, need=need, tally=tally), tally
            if best_fit is not None:
                # the looser schedule did not fit after all: keep the one that did
                return (
                    self._admitted(plan=best_fit[0], need=best_fit[1], tally=tally),
                    tally,
                )
            # no schedule fit by its raw estimate: calibrate on the tightest one
            calibrated, tally = (
                (None, tally)
                if ratio is not None
                else self._calibrate(plan=plan, skipped=tuple(skipped), tally=tally)
            )
            if calibrated is None:
                return None, tally
            best_fit, ratio, probe = calibrated
            # retry the looser schedules under the calibrated estimate, loose first
            pending = [
                s
                for s in skipped
                if s is not probe
                and plan.with_schedule(s).peak_bytes() * ratio <= budget
            ][:1]
            skipped = []

    def _calibrate(
        self, *, plan: BellmanPlan, skipped: tuple[Schedule, ...], tally: _Tally
    ) -> tuple[tuple[tuple[BellmanPlan, int] | None, float, Schedule] | None, _Tally]:
        """Compile the tightest skipped schedule; None when it is not compiled.

        Return the schedule's plan and need when it fits, XLA's ratio to the
        estimate, and the schedule.
        """
        if not skipped:
            return None, tally
        budget = self.opts.memory_budget
        probe = min(skipped, key=lambda s: plan.with_schedule(s).peak_bytes())
        candidate = plan.with_schedule(probe)
        peak = candidate.peak_bytes()
        if (
            tally.calibration_failed
            or peak > _CALIBRATE_WITHIN * budget
            or tally.compiles >= self.opts.max_compiles
        ):
            return None, tally
        label = self._label(candidate=candidate, schedule=probe)
        need, tally = self._measure(
            plan=candidate, label=f"{label} (calibration)", tally=tally
        )
        if need is None or need > budget:
            tally = replace(tally, calibration_failed=True)
            if need is not None:
                tally = tally.dropping(
                    f"{label}: XLA needs {need / _MIB:.0f} MiB > budget "
                    f"{budget / _MIB:.0f} MiB (calibration)"
                )
            return None, tally
        return (
            ((candidate, need), (need / peak if need and peak else 1.0), probe),
            tally,
        )

    @staticmethod
    def _label(*, candidate: BellmanPlan, schedule: Schedule) -> str:
        order = " -> ".join(
            a if isinstance(a, str) else "+".join(a) for a in candidate.order[1]
        )
        return f"order {order or '-'}, {schedule.describe()}"

    def _measure(
        self, *, plan: BellmanPlan, label: str, tally: _Tally
    ) -> tuple[int | None, _Tally]:
        """Return XLA's need for the plan; None when its compile runs out of memory."""
        try:
            return self._need(plan=plan, label=label, tally=tally)
        except jax.errors.JaxRuntimeError as e:
            if "RESOURCE_EXHAUSTED" not in str(e):
                raise
            # XLA's autotuning allocates while it compiles: a schedule whose
            # compile does not fit in the device's free memory does not fit
            return None, replace(
                tally,
                compiles=tally.compiles + 1,
                dropped=(
                    *tally.dropped,
                    f"{label}: XLA ran out of memory compiling it",
                ),
            )

    def _admitted(self, *, plan: BellmanPlan, need: int, tally: _Tally) -> BellmanPlan:
        return replace(
            plan,
            dropped=tally.dropped,
            admission=(
                f"admitted: XLA temp+output {need / _MIB:.1f} MiB "
                f"(budget {self.opts.memory_budget / _MIB:.0f} MiB, "
                f"estimate x{need / max(plan.peak_bytes(), 1):.2f})"
            ),
        )


def log_progress(line: str) -> None:
    """Report one line of admission's progress to pylcm's logger."""
    _logger.info("%s", line)
