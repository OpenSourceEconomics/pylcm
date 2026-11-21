"""Plans: variable elimination over the IR, the cost model and schedules.

A plan is a list of steps in dependency order:

- build:       evaluate one factor over its scope (the user's function, mapped over
               its scope with vmap; split functions run the piece of their body);
- sum:         sum out one or more draws: an einsum of weights and a value table;
- combine:     beta * sum_r P_r * E_r, finalized into a term;
- max:         max (or log-sum-exp) out one or more actions, over the tables that
               contain them, under their masks;
- stay_switch: the stay/switch split of a max;
- final:       add the remaining terms; infeasible cells become -inf.

The cost model counts work (the size of the union scope a step touches) and the bytes
of every table. A schedule places loops: which axes are split, at what width, and which
steps each loop encloses. Steps that do not read the looped axis are outside the loop
(stored once); steps that do are recomputed per block. A max step can also stream over
the action it reduces.
"""

import itertools
from dataclasses import dataclass, field

from . import rules as R
from .ir import BellmanIR, Factor


@dataclass
class Step:
    id: str
    kind: str
    inputs: tuple[str, ...]
    axes: tuple[str, ...]  # output axes
    reduces: tuple[str, ...] = ()
    work: int = 0
    note: str = ""
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Schedule:
    loops: tuple[tuple[str, int], ...] = ()  # (axis, width), outermost first
    stream: tuple[str, int] | None = None  # (max step id, block width over its action)
    store: frozenset = frozenset()  # step ids forced out of every loop

    def describe(self) -> str:
        parts = [f"loop {a} (width {w})" for a, w in self.loops]
        if self.stream:
            parts.append(f"stream {self.stream[0]} (width {self.stream[1]})")
        if self.store:
            parts.append("store " + ",".join(sorted(self.store)))
        return ", ".join(parts) or "no loops"


@dataclass
class BellmanPlan:
    ir: BellmanIR
    steps: list[Step]
    decisions: list
    order: tuple[tuple, tuple]
    schedule: Schedule = Schedule()
    dropped: list[str] = field(default_factory=list)
    admission: str = ""

    # ----------------------------------------------------------------- costs

    @property
    def work(self) -> int:
        return sum(s.work for s in self.steps)

    def bytes(self, step: Step) -> int:
        n = self.ir.size(step.axes)
        return n * (8 + (1 if step.kind in ("max", "stay_switch", "final") else 0))

    def placement(self) -> dict[str, int]:
        """Loop depth of every step: 0 = outside every loop."""
        depth = {}
        by_id = {s.id: s for s in self.steps}
        forced = set(self.schedule.store)
        # ancestors of forced steps are forced too
        stack = list(forced)
        while stack:
            s = by_id.get(stack.pop())
            if s is None:
                continue
            for i in s.inputs:
                if i not in forced:
                    forced.add(i)
                    stack.append(i)
        for s in self.steps:
            d = 0
            if s.id not in forced:
                for a, _ in self.schedule.loops:
                    if a in s.axes:
                        d += 1
                    else:
                        break
            depth[s.id] = d
        return depth

    def peak_bytes(self) -> int:
        """Stored tables are live together; in-loop tables count per block."""
        depth = self.placement()
        total = 0
        for s in self.steps:
            b = self.bytes(s)
            for a, w in self.schedule.loops[: depth[s.id]]:
                b = b * w // self.ir.vars[a].size
            total += b
        return total

    def brute_work(self) -> int:
        ir = self.ir
        n = ir.size(ir.states + ir.actions)
        return sum(n * ir.size(d) for d in ir.blocks.values()) or n

    # ----------------------------------------------------------------- printing

    def schedule_lines(self) -> list[str]:
        """One line per step: where it runs and whether its table is stored."""
        depth = self.placement()
        out = []
        for s in self.steps:
            if s.kind == "build" and s.extra["factor"].kind == "read":
                continue
            loops = self.schedule.loops[: depth[s.id]]
            where = "no loop" if not loops else "loop " + " > ".join(
                f"{a}[{w}]" for a, w in loops)
            what = s.extra["factor"].source if s.kind == "build" else (
                f"{s.kind} {','.join(s.reduces)}".strip())
            if self.schedule.stream and self.schedule.stream[0] == s.id:
                what += f"  (streams {s.reduces[0]} in blocks of {self.schedule.stream[1]})"
            kept = "stored" if not loops else "per block"
            out.append(f"{where:28s} {s.id:6s} {what[:52]:52s} {kept}")
        return out

    def pretty(self) -> str:
        ir = self.ir
        lines = [f"BellmanPlan(regime={ir.regime!r}, periods={_fmt(ir.periods)}, "
                 f"semiring={ir.semiring.describe()})", "  rules"]
        for d in self.decisions:
            lines.append(f"    {d.rule:20s} {d.status:9s} {d.detail}")
        lines.append("  steps")
        depth = self.placement()
        loops = self.schedule.loops
        for s in self.steps:
            if s.kind == "build":
                continue
            where = "no loop" if depth[s.id] == 0 else "loop " + ",".join(
                a for a, _ in loops[: depth[s.id]])
            stored = "stored" if depth[s.id] == 0 else "per block"
            red = f" {','.join(s.reduces)}" if s.reduces else ""
            lines.append(f"    {s.id:4s} = {s.kind}{red}({', '.join(s.inputs)})")
            lines.append(f"           [{_fmt_axes(s.axes)}]  {_n(ir.size(s.axes))} entries "
                         f"{_mib(self.bytes(s))}  work {_n(s.work)}  {where}, {stored}"
                         + (f"\n           {s.note}" if s.note else ""))
        lines.append(f"  schedule   {self.schedule.describe()}")
        lines.append(f"  memory     estimated peak {_mib(self.peak_bytes())}"
                     + (f", {self.admission}" if self.admission else ""))
        for d in self.dropped:
            lines.append(f"  dropped    {d}")
        lines.append(f"  work per period {_n(self.work)}  (brute force: {_n(self.brute_work())} "
                     f"= states x actions x draws)")
        return "\n".join(lines)


# --------------------------------------------------------------------------- elimination


def build_plan(ir: BellmanIR, enabled: set, *, decisions: list,
               action_order: tuple | None = None, draw_order: tuple | None = None) -> BellmanPlan:
    steps: list[Step] = []
    order = tuple(ir.vars)
    by_factor = {f.id: f for f in ir.factors}
    counter = itertools.count()
    new_id = lambda: f"t{next(counter)}"  # noqa: E731
    decisions = list(decisions)

    def build(f: Factor) -> str:
        if not any(s.id == f.id for s in steps):
            axes = ir.order(f.full_scope) if f.kind != "read" else f.read_axes
            steps.append(Step(f.id, "build", (), tuple(axes), work=ir.size(axes),
                              extra={"factor": f}))
        return f.id

    def axes_of(i):
        return next(s.axes for s in steps if s.id == i)

    def union(ids):
        return ir.order(set().union(*(axes_of(i) for i in ids)))

    # ---- expectation, one block per target regime
    block_tables = []
    early = "early_expectation" in enabled
    notes_early = []
    for r, draws in ir.blocks.items():
        tables = [build(f) for f in ir.factors if f.block == r and f.kind in ("weight", "read")]
        if not draws:
            e = tables[-1]
        elif early:
            left = [d for d in (draw_order or ()) if d in draws] or None
            todo = list(draws)
            while todo:
                if left:
                    d = left.pop(0)
                else:
                    d = min(todo, key=lambda d: ir.size(set(union(
                        [t for t in tables if d in axes_of(t)])) - {d}))
                todo.remove(d)
                used = [t for t in tables if d in axes_of(t)]
                u = union(used)
                out = tuple(a for a in u if a != d)
                sid = new_id()
                acts = [a for a in out if a in ir.actions]
                steps.append(Step(sid, "sum", tuple(used), out, (d,), ir.size(u)))
                notes_early.append(f"{d}" + (f" (keeps {','.join(acts)})" if acts else ""))
                tables = [t for t in tables if t not in used] + [sid]
            e = tables[0] if len(tables) == 1 else None
            assert e is not None, tables
        else:
            u = union(tables)
            out = tuple(a for a in u if a not in draws)
            sid = new_id()
            steps.append(Step(sid, "sum", tuple(tables), out, tuple(draws), ir.size(u),
                              note="all draws of the block in one contraction"))
            e = sid
        p = [build(f) for f in ir.factors if f.block == r and f.kind == "regime_weight"]
        block_tables.append((e, tuple(p)))
    if ir.blocks:
        decisions.append(R.Decision("early_expectation", "applied" if early else "disabled",
                                    ("draws summed one at a time, inside every max: "
                                     + "; ".join(notes_early)) if early else
                                    "each block sums all its draws in one contraction"))
        disc = [build(f) for f in ir.factors if f.kind == "discount"]
        flat = [i for e, ps in block_tables for i in (e, *ps)] + disc
        u = union(flat)
        cont = new_id()
        steps.append(Step(cont, "combine", tuple(flat), u, (), ir.size(u) * len(ir.blocks),
                          note="beta * sum_r P_r E_r, finalized (support-tracked)",
                          extra={"blocks": tuple(block_tables), "disc": tuple(disc)}))
        terms = [cont]
    else:
        terms = []

    # ---- choices
    terms += [build(f) for f in ir.factors if f.kind == "term"]
    masks = [build(f) for f in ir.factors if f.kind == "mask"]
    if "elimination_order" in enabled:
        a_order = action_order or ir.actions
        decisions.append(R.Decision("elimination_order", "applied",
                                    "actions maxed out one at a time: " + " -> ".join(a_order)))
    else:
        a_order = (ir.actions,) if ir.actions else ()
        decisions.append(R.Decision("elimination_order", "disabled",
                                    "one max over all actions jointly"))
    ss_done = []
    ss_refused = []
    for acts in a_order:
        acts = (acts,) if isinstance(acts, str) else tuple(acts)
        used_t = [t for t in terms if set(acts) & set(axes_of(t))]
        used_m = [m for m in masks if set(acts) & set(axes_of(m))]
        sel = None
        if len(acts) == 1:
            for t in used_t:
                f = by_factor.get(t)
                if f is None or f.select is None:
                    continue
                ok, why = R.stay_switch_legal(ir, f, acts[0])
                if ok and "stay_switch_split" in enabled:
                    sel = f
                    ss_done.append(why)
                    break
                if why != "not this action":
                    ss_refused.append(f"{t} over {acts[0]}: {why}" if not ok else
                                      f"{t} over {acts[0]}: disabled")
        sid = new_id()
        if sel is not None:
            a, b, _v, vscope, sign = sel.select
            state = b if acts[0] == a else a
            dfac = Factor(f"{sel.id}.d", "term", f"switch cost of {sel.id}", tuple(vscope),
                          fn=_signed(_v, sign))
            did = build(dfac)
            g_in = [t for t in used_t if t != sel.id] + used_m
            ug = union(g_in + [did]) if not g_in else union(g_in)
            ug = ir.order(set(ug) | {state})
            out = ir.order((set(ug) - set(acts)) | set(vscope))
            work = ir.size(ug) + ir.size(out)
            steps.append(Step(sid, "stay_switch", tuple(g_in + [did]), out, acts, work,
                              note=f"stay/switch on {sel.id}: {', '.join(vscope)} leaves the "
                                   f"inner max", extra={"g": tuple(g_in), "d": did,
                                                        "state": state}))
        else:
            u = union(used_t + used_m)
            out = tuple(a for a in u if a not in acts)
            note = ""
            if len(used_t) == 2 and not used_m:
                pa, pb = set(axes_of(used_t[0])), set(axes_of(used_t[1]))
                if (pa - pb - set(acts)) and (pb - pa - set(acts)):
                    note = f"max-plus product over {acts[0]}"
            steps.append(Step(sid, "max", tuple(used_t + used_m), out, acts, ir.size(u), note))
        terms = [t for t in terms if t not in used_t] + [sid]
        masks = [m for m in masks if m not in used_m]
    if any(f.select is not None for f in ir.factors):
        if ss_done:
            decisions.append(R.Decision("stay_switch_split", "applied", "; ".join(ss_done)))
        elif "stay_switch_split" not in enabled:
            decisions.append(R.Decision("stay_switch_split", "disabled", "by override"))
        else:
            decisions.append(R.Decision("stay_switch_split", "refused",
                                        "; ".join(ss_refused) or "no applicable max"))
    else:
        decisions.append(R.Decision("stay_switch_split", "refused",
                                    "no term has a select fact (where(a != l, d, 0))"))
    steps.append(Step("V", "final", tuple(terms + masks), ir.states, (), ir.size(ir.states)))
    return BellmanPlan(ir, steps, decisions, (draw_order or (), a_order))


def _signed(fn, sign):
    def d(values, period):
        v = fn(values, period)
        return v if sign > 0 else -v
    return d


# --------------------------------------------------------------------------- candidates


def candidate_plans(ir: BellmanIR, enabled: set, decisions: list, *,
                    action_order=None, draw_order=None) -> list[BellmanPlan]:
    """Every legal elimination order, cheapest work first."""
    if action_order is not None or "elimination_order" not in enabled:
        orders = [action_order]
    else:
        orders = list(itertools.permutations(ir.actions)) or [()]
    plans = [build_plan(ir, enabled, decisions=decisions, action_order=o,
                        draw_order=draw_order) for o in orders]
    plans.sort(key=lambda p: (p.work, p.peak_bytes()))
    return plans


def schedules(plan: BellmanPlan, store=frozenset()) -> list[Schedule]:
    """Schedule templates, most memory first: no loops, loops over the largest state
    axes at decreasing widths, a streamed max-plus product."""
    ir = plan.ir
    out = [Schedule(store=frozenset(store))]
    big = sorted(ir.states, key=lambda a: -ir.vars[a].size)[:2]
    for a in big:
        n = ir.vars[a].size
        for w in sorted({d for d in range(1, n + 1) if n % d == 0 and d < n}, reverse=True)[:4]:
            out.append(Schedule(loops=((a, w),), store=frozenset(store)))
    if len(big) == 2:
        a, b = big
        out.append(Schedule(loops=((a, 1), (b, 1)), store=frozenset(store)))
    for s in plan.steps:
        if s.kind == "max" and "max-plus" in s.note:
            n = ir.vars[s.reduces[0]].size
            w = max(d for d in range(1, n) if n % d == 0 and d <= max(1, n // 5))
            out.insert(1, Schedule(stream=(s.id, w), store=frozenset(store)))
            for a in big[:1]:
                out.append(Schedule(loops=((a, 1),), stream=(s.id, w), store=frozenset(store)))
    return out


def _fmt(periods):
    periods = list(periods)
    return f"{periods[0]}..{periods[-1]}" if len(periods) > 1 else str(periods[0])


def _fmt_axes(axes):
    return ", ".join(axes) if len(axes) <= 6 else f"{len(axes)} axes: " + ", ".join(
        a.split("@")[0] for a in axes)


def _n(n):
    for unit, s in ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if n >= unit:
            return f"{n / unit:.3g}{s}"
    return f"{n:.0f}"


def _mib(b):
    return f"{b / 2**20:.1f} MiB" if b < 2**30 else f"{b / 2**30:.2f} GiB"
