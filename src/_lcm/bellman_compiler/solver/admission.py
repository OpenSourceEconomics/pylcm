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

import dataclasses
import logging
import time
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import jax

from _lcm.bellman_compiler import rules
from _lcm.bellman_compiler.backend import codegen
from _lcm.bellman_compiler.backend.planner import (
    MAX_LOOPS,
    BellmanPlan,
    Schedule,
    StepId,
    auto_schedules,
    candidate_plans,
)
from _lcm.bellman_compiler.frontend.lower import ModelContext, aggregation, lower
from _lcm.bellman_compiler.ir.algebra import MAX_PLUS, Semiring
from _lcm.bellman_compiler.ir.graph import BellmanIR, Factor, VarName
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

    elimination_order: Mapping[RegimeName, tuple[VarName, ...]] | None = None
    """Per regime: the order actions (and, optionally, draws) are eliminated in."""

    store: tuple[StepId, ...] = ()
    """Steps forced out of every loop."""

    disable_rules: tuple[rules.RuleName, ...] = ()

    force_rules: tuple[rules.RuleName, ...] = ()
    """Optional rules applied even when they are not cheaper."""

    opaque: tuple[FunctionName, ...] = ()
    """Functions whose bodies are not read for facts."""

    schedule: Mapping[RegimeName, Schedule] | None = None
    """Per regime: a schedule that overrides the memory-driven ones."""

    semiring: Semiring = MAX_PLUS

    max_compiles: int = 6
    """XLA compiles admission spends on a regime before it gives up a plan."""

    keep: tuple[VarName, ...] = ()
    """Actions and draws the plan leaves unreduced (`BellmanIR.keep`)."""

    @property
    def enabled(self) -> set[rules.RuleName]:
        """Return the rules not disabled."""
        unknown = set(self.disable_rules) - set(rules.ALL_RULES)
        if unknown:
            msg = f"unknown rules {sorted(unknown)}"
            raise rules.IllegalOverrideError(msg)
        return set(rules.ALL_RULES) - set(self.disable_rules)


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
    periods: Sequence[int],
    targets: Sequence[RegimeName],
    opts: PlanOptions,
    log: Log | None = None,
    dropped: Sequence[str] = (),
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
        dropped=list(dropped),
        log=log,
    )
    for index, plan in enumerate(plans):
        codegen.attach_chunk_workspace(
            plan=plan, ctx=ctx, regime=regime, period=periods[0]
        )
        schedules = (
            [override]
            if override is not None
            else list(
                auto_schedules(plan=plan, budget=opts.memory_budget, store=opts.store)
            )
        )
        admitted = admission.admit(plan=plan, schedules=schedules)
        if admitted is not None:
            return CompiledGroup(
                regime=regime,
                periods=tuple(periods),
                targets=tuple(targets),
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
            opts=PlanOptions(
                disable_rules=rules.ALL_RULES,
                memory_budget=opts.memory_budget,
                semiring=opts.semiring,
                max_compiles=opts.max_compiles,
            ),
            log=log,
            dropped=[*admission.dropped, "-> falling back to the brute-force plan"],
        )
    msg = f"{regime}: no plan fits the memory budget\n  " + "\n  ".join(
        admission.dropped
    )
    raise MemoryError(msg)


# ------------------------------------------------------------ the recorded plan

PLAN_RECORD_VERSION = 1
# What each entry of a plan record holds; a loop's state is its index in the IR's.
PLAN_RECORD_FIELDS = (
    "version",
    "brute_force",
    "candidate",
    "checksum",
    "n_loops",
    *(f"loop{i}_{part}" for i in range(MAX_LOOPS) for part in ("state", "width")),
)

PLAN_RECORD_SIZE = len(PLAN_RECORD_FIELDS)


def plan_record(group: CompiledGroup) -> tuple[int, ...]:
    """Return the admitted plan as integers, from which `rebuild_plan` restores it.

    The candidates do not depend on the memory budget, only the choice among them and
    the schedule do: the record names the candidate, a checksum of it, and the loops.
    """
    plan = group.plan
    schedule = plan.schedule
    if schedule.stream is not None or schedule.store or len(schedule.loops) > MAX_LOOPS:
        msg = f"only memory-driven schedules are recorded, not {schedule.describe()}"
        raise ValueError(msg)
    states = plan.ir.states
    loops = [x for a, w in schedule.loops for x in (states.index(a), w)]
    loops += [-1, 0] * (MAX_LOOPS - len(schedule.loops))
    return (
        PLAN_RECORD_VERSION,
        int(group.brute_force),
        group.candidate,
        plan_checksum(plan),
        len(schedule.loops),
        *loops,
    )


def plan_checksum(plan: BellmanPlan) -> int:
    """Return a 31-bit checksum of the plan's order, rule decisions and steps."""
    identity = (
        plan.order,
        [(d.rule, d.status) for d in plan.decisions],
        [s.id for s in plan.steps],
    )
    return zlib.crc32(repr(identity).encode()) & 0x7FFFFFFF


def rebuild_plan(
    *,
    ctx: ModelContext,
    regime: RegimeName,
    periods: Sequence[int],
    targets: Sequence[RegimeName],
    opts: PlanOptions,
    record: Sequence[int],
) -> BellmanPlan:
    """Return the plan `plan_record` recorded, without admission (no XLA compile).

    Raises `ValueError` when the record does not name one of this model's candidates.
    """
    if len(record) != PLAN_RECORD_SIZE or record[0] != PLAN_RECORD_VERSION:
        msg = f"{regime}: not a plan record of this version: {tuple(record)}"
        raise ValueError(msg)
    _, brute_force, index, checksum, n_loops, *loops = (int(x) for x in record)
    if brute_force:
        opts = dataclasses.replace(opts, disable_rules=rules.ALL_RULES)
    plans, _ = _candidates(
        ctx=ctx, regime=regime, periods=periods, targets=targets, opts=opts
    )
    if not 0 <= index < len(plans) or plan_checksum(plans[index]) != checksum:
        msg = (
            f"{regime}: the recorded plan (candidate {index}) is not one of this "
            "model's candidate plans; was the solution solved with another model "
            "or pylcm version?"
        )
        raise ValueError(msg)
    plan = plans[index]
    states = plan.ir.states
    schedule = Schedule(
        loops=tuple((states[loops[2 * i]], loops[2 * i + 1]) for i in range(n_loops))
    )
    return plan.with_schedule(schedule)


def _candidates(
    *,
    ctx: ModelContext,
    regime: RegimeName,
    periods: Sequence[int],
    targets: Sequence[RegimeName],
    opts: PlanOptions,
) -> tuple[list[BellmanPlan], BellmanIR]:
    """Return every IR variant's candidate plans, cheapest first, and the last IR."""
    enabled = opts.enabled
    plans: list[BellmanPlan] = []
    split_ok, split_why = rules.split_reads_legal(aggregation(ctx)[1])
    variants = [True, False] if "split_reads" in enabled and split_ok else [False]
    ir = None
    for split in variants:
        ir = lower(
            ctx=ctx,
            periods=tuple(periods),
            targets=tuple(targets),
            opaque=opts.opaque,
            semiring=opts.semiring,
            split_reads=split,
        )
        ir.keep = tuple(opts.keep)
        reads = [f for f in ir.factors if f.interp or f.coords]
        decisions = rules.run_graph_rules(ir=ir, enabled=enabled, flat=ctx.flat)
        if reads:
            decisions.append(
                _split_reads_decision(
                    reads=reads,
                    split=split,
                    enabled=enabled,
                    split_ok=split_ok,
                    split_why=split_why,
                )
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
    plans.sort(key=lambda p: (p.work, p.peak_bytes()))
    return plans, ir


def _split_reads_decision(
    *,
    reads: Sequence[Factor],
    split: bool,
    enabled: set[rules.RuleName],
    split_ok: bool,
    split_why: str,
) -> rules.Decision:
    laws = sorted(
        {b for f in reads for b in (f.bodies or ())}
        | {c[4] for f in reads for c in f.coords}
    )
    if split:
        status = "applied"
        why = "interpolated axes read one at a time, after the sums that precede them"
    else:
        if "split_reads" not in enabled:
            status = "disabled"
        else:
            status = "refused" if not split_ok else "not used"
        why = (
            split_why
            if not split_ok
            else "one joint read of all interpolated axes, as GridSearch"
        )
    return rules.Decision("split_reads", status, f"{why}: " + ", ".join(laws))


class _Admission:
    """Compiles a plan's schedules until one fits; collects why the others did not."""

    def __init__(
        self,
        *,
        ctx: ModelContext,
        regime: RegimeName,
        period: int,
        opts: PlanOptions,
        specs: Mapping[RegimeName, jax.ShapeDtypeStruct],
        dropped: list[str],
        log: Log | None,
    ) -> None:
        self.ctx = ctx
        self.regime = regime
        self.period = period
        self.opts = opts
        self.specs = specs
        self.dropped = dropped
        self.log = log
        self.compiles = 0
        self.calibration_failed = False
        """A calibration compile did not fit: the other plans' would not either."""

    def _need(self, *, plan: BellmanPlan, label: str) -> int:
        """Compile the plan's program; return the bytes XLA says it needs."""
        self.compiles += 1
        tc = time.perf_counter()
        _, need = codegen.compile_and_measure(
            fn=codegen.emit(plan),
            v_specs=self.specs,
            example=codegen.arguments(ctx=self.ctx, period=self.period, v_next={}),
        )
        if self.log:
            self.log(
                f"    XLA compile {self.compiles}: {label[:70]}: needs "
                f"{need / _MIB:.0f} MiB (estimate {plan.peak_bytes() / _MIB:.0f} MiB), "
                f"{time.perf_counter() - tc:.1f} s"
            )
        return need

    def admit(  # noqa: C901 - one branch per way a schedule is dropped
        self, *, plan: BellmanPlan, schedules: list[Schedule]
    ) -> BellmanPlan | None:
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
                    self.dropped.append(
                        f"{label}: estimated {est / _MIB:.0f} MiB > budget "
                        f"{budget / _MIB:.0f} MiB"
                        + (f" (calibrated x{ratio:.2f} by XLA)" if ratio else "")
                    )
                    if ratio is None:
                        skipped.append(schedule)
                    continue
                if self.compiles >= self.opts.max_compiles:
                    break
                need = self._measure(plan=candidate, label=label)
                if need is None:
                    continue
                first = ratio is None
                if need and candidate.peak_bytes():
                    ratio = need / candidate.peak_bytes()
                if need > budget:
                    self.dropped.append(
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
                return self._admitted(plan=candidate, need=need)
            if best_fit is not None:
                # the looser schedule did not fit after all: keep the one that did
                return self._admitted(plan=best_fit[0], need=best_fit[1])
            # no schedule fit by its raw estimate: calibrate on the tightest one
            calibrated = (
                None
                if ratio is not None
                else self._calibrate(plan=plan, skipped=skipped)
            )
            if calibrated is None:
                return None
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
        self, *, plan: BellmanPlan, skipped: list[Schedule]
    ) -> tuple[tuple[BellmanPlan, int] | None, float, Schedule] | None:
        """Compile the tightest skipped schedule; None when it is not compiled.

        Return the schedule's plan and need when it fits, XLA's ratio to the
        estimate, and the schedule.
        """
        if not skipped:
            return None
        budget = self.opts.memory_budget
        probe = min(skipped, key=lambda s: plan.with_schedule(s).peak_bytes())
        candidate = plan.with_schedule(probe)
        peak = candidate.peak_bytes()
        if (
            self.calibration_failed
            or peak > _CALIBRATE_WITHIN * budget
            or self.compiles >= self.opts.max_compiles
        ):
            return None
        label = self._label(candidate=candidate, schedule=probe)
        need = self._measure(plan=candidate, label=f"{label} (calibration)")
        if need is None or need > budget:
            self.calibration_failed = True
            if need is not None:
                self.dropped.append(
                    f"{label}: XLA needs {need / _MIB:.0f} MiB > budget "
                    f"{budget / _MIB:.0f} MiB (calibration)"
                )
            return None
        return (candidate, need), (need / peak if need and peak else 1.0), probe

    @staticmethod
    def _label(*, candidate: BellmanPlan, schedule: Schedule) -> str:
        order = " -> ".join(
            a if isinstance(a, str) else "+".join(a) for a in candidate.order[1]
        )
        return f"order {order or '-'}, {schedule.describe()}"

    def _measure(self, *, plan: BellmanPlan, label: str) -> int | None:
        """Return XLA's need for the plan; None when its compile runs out of memory."""
        try:
            return self._need(plan=plan, label=label)
        except jax.errors.JaxRuntimeError as e:
            if "RESOURCE_EXHAUSTED" not in str(e):
                raise
            # XLA's autotuning allocates while it compiles: a schedule whose
            # compile does not fit in the device's free memory does not fit
            self.dropped.append(f"{label}: XLA ran out of memory compiling it")
            return None

    def _admitted(self, *, plan: BellmanPlan, need: int) -> BellmanPlan:
        plan.dropped = self.dropped
        plan.admission = (
            f"admitted: XLA temp+output {need / _MIB:.1f} MiB "
            f"(budget {self.opts.memory_budget / _MIB:.0f} MiB, "
            f"estimate x{need / max(plan.peak_bytes(), 1):.2f})"
        )
        return plan


def log_progress(line: str) -> None:
    """Report one line of admission's progress to pylcm's logger."""
    _logger.info("%s", line)
