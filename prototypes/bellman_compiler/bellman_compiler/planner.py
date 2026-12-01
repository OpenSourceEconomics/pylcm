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
import math
from dataclasses import dataclass, field

from . import rules as R
from .ir import BellmanIR, Factor

EVAL_CHUNK = 2**18  # codegen evaluates larger builds in blocks of this many points

# seconds per period = work / throughput + bytes moved / bandwidth
#     + executions * per_execution + iterations * per_iteration. Fitted by
# calibrate_time.py on Mahler-Yum (RTX 3050, 20 schedules): the bytes and execution
# terms fit to zero, median error 19%, max 46%, and the ranking is wrong (XLA's
# per-shape fusion and layout dominate), so the scheduler does not rank by it yet.
TIME_MODEL = {
    "throughput": 3.33e9,
    "bandwidth": float("inf"),
    "per_execution": 0.0,
    "per_iteration": 1.12e-4,
}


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
        """Bytes of a step's table: float64 values, plus a mask or the three
        support-tracking flags of an expectation table."""
        n = self.ir.size(step.axes)
        if step.kind in ("sum",) or (
            step.kind == "build" and step.extra["factor"].kind == "read"
        ):
            return n * 11
        if step.kind == "build" and step.extra["factor"].kind == "mask":
            return n
        if step.kind == "build" and step.extra["factor"].interp:
            return (
                n // self.ir.vars[step.extra["factor"].out_var].size * 8
            )  # the coordinate
        return n * (9 if step.kind in ("max", "stay_switch", "final") else 8)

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

    def run_order(self) -> list[Step]:
        """Steps in the order the emitted code runs them (outer loops first)."""
        depth = self.placement()
        return sorted(self.steps, key=lambda s: depth[s.id])  # stable

    def temp_bytes(self, step: Step, depth: int, place: dict | None = None) -> int:
        """Bytes a step needs while it runs, beyond its inputs and output (freed after).

        Modelled on what `codegen` and `tables` materialize, per kind:
        - build: a chunked evaluation keeps its padded output while slicing it, and a
          chunk of the body's intermediates (measured by XLA, see codegen);
        - sum, split read: the finalized input and one int32 linear index per entry;
        - sum, contraction: the input's three support flags as float64 and each
          weight's support, and the four float64 einsum results before the flags;
        - mix, combine, max, stay_switch: one more copy of the result (XLA fuses the
          elementwise parts and the add into the reduction);
        - inside a loop: the block slice of every input stored outside the loop.
        """
        ir = self.ir
        by_id = {s.id: s for s in self.steps}
        out = self.ir.size(step.axes)
        k = step.kind

        def size(i):
            """Entries a step's table really holds (a read coordinate has no read axis)."""
            if i not in by_id:
                return 0
            s = by_id[i]
            n = ir.size(s.axes)
            f = s.extra.get("factor") if s.kind == "build" else None
            if f is not None and f.interp:
                n //= ir.vars[f.out_var].size
            return n

        if k == "build":
            f = step.extra["factor"]
            if f.kind == "read" and not f.coords:
                b = 0
            else:
                n = out // (ir.vars[f.out_var].size if f.interp else 1)
                # a chunked build keeps its padded output and one chunk of its body's
                # intermediates: measured by XLA when codegen.attach_chunk_workspace ran,
                # otherwise 16 values per point of a chunk
                ws = ir.hooks.get("chunk_ws", {}).get(step.id)
                if n > EVAL_CHUNK:
                    b = n * 8 + (ws if ws is not None else EVAL_CHUNK * 8 * 16)
                else:
                    b = n * 8 * 2
                if f.coords:
                    # a joint read: per point and corner an int32 linear index and a value
                    b += out * (4 + 8) * 2 ** sum(not c[3] for c in f.coords)
        elif k == "sum" and "split read" in step.note:
            # the finalized input, and per point and corner a linear index and a value
            x = max(
                (
                    size(i)
                    for i in step.inputs
                    if not (
                        by_id[i].kind == "build" and by_id[i].extra["factor"].interp
                    )
                ),
                default=0,
            )
            b = x * 8 + out * 4  # XLA fuses the corner values into the weighted sum
        elif k == "sum":
            xs = [size(i) for i in step.inputs]
            b = (
                max(xs, default=0) * 8 + out * 16
            )  # XLA fuses the flag casts into the einsums
        elif k == "lottery":
            # the concatenated lottery: values, weights, the neutralized values and the
            # transformed values over every node (work = the nodes over the output)
            b = step.work * 8 * 4
        elif k in ("mix", "combine", "max", "stay_switch", "koopmans"):
            # elementwise, or an add fused into its reduction: XLA materializes the
            # result only (once more while it is finalized)
            b = out * 8
        else:
            b = out * 8
        b = b * self._block_fraction(depth)
        # inputs stored outside the loop are sliced into each block
        place = place if place is not None else self.placement()
        for i in step.inputs:
            if i in by_id and place[i] < depth:
                b += self.block_bytes(by_id[i], depth)
        return int(b)

    def _block_fraction(self, depth: int) -> float:
        fr = 1.0
        for a, w in self.schedule.loops[:depth]:
            fr *= w / self.ir.vars[a].size
        return fr

    def block_bytes(self, step: Step, depth: int) -> int:
        b = self.bytes(step)
        for a, w in self.schedule.loops[:depth]:
            b = b * w // self.ir.vars[a].size
        return b

    def peak_bytes(self) -> int:
        """Peak of the live tables: a table lives from its step to its last use.

        Tables inside a loop count per block; the final value is always whole (the
        loop concatenates it). Inputs V' are not counted (they are the arguments).
        """
        depth = self.placement()
        seq = self.run_order()
        pos = {s.id: i for i, s in enumerate(seq)}
        last = {s.id: pos[s.id] for s in seq}
        for s in seq:
            for i in s.inputs:
                last[i] = max(last.get(i, 0), pos[s.id])
        live = peak = 0
        frees: dict = {}
        for k, s in enumerate(seq):
            if (
                s.kind == "build"
                and s.extra["factor"].kind == "read"
                and not s.extra["factor"].coords
            ):
                b = 0  # the argument V' itself
            elif s.kind == "final":
                b = self.bytes(s)
            else:
                b = self.block_bytes(s, depth[s.id])
            live += b
            peak = max(peak, live + self.temp_bytes(s, depth[s.id], depth))
            frees.setdefault(last[s.id], []).append(b)
            live -= sum(frees.pop(k, []))
        return peak

    def time_terms(self) -> tuple[float, float, float, float]:
        """(work, step executions, loop iterations, bytes moved) per period.

        A step inside the loops runs once per iteration of the loops around it, on its
        block: its work is the same in total, but it pays a fixed cost per execution and
        moves its inputs as the block sees them. An input stored outside the loop that
        lacks a loop's axis is not sliced by it, so every iteration reads it again.
        """
        depth = self.placement()
        by_id = {s.id: s for s in self.steps}
        loops = self.schedule.loops
        work = execs = moved = 0.0
        for s in self.steps:
            d = depth[s.id]
            n = 1
            for a, w in loops[:d]:
                n *= self.ir.vars[a].size // w
            work += s.work
            execs += n
            b = (
                self.block_bytes(s, d)
                if not (s.kind == "build" and s.extra["factor"].kind == "read")
                else 0
            )
            for i in s.inputs:
                src = by_id.get(i)
                if src is None:
                    continue
                ib = self.bytes(src)
                for a, w in loops[:d]:
                    if a in src.axes:
                        ib = ib * w // self.ir.vars[a].size
                b += ib
            moved += n * b
        return work, execs, float(self.iterations()), moved

    def time_estimate(self) -> float:
        """Estimated seconds per period: work / throughput + bytes moved / bandwidth +
        executions x per-execution cost + iterations x loop overhead (`TIME_MODEL`,
        fitted to measured runs by calibrate_time.py)."""
        w, e, i, m = self.time_terms()
        return (
            w / TIME_MODEL["throughput"]
            + m / TIME_MODEL["bandwidth"]
            + e * TIME_MODEL["per_execution"]
            + i * TIME_MODEL["per_iteration"]
        )

    def iterations(self) -> int:
        return math.prod(self.ir.vars[a].size // w for a, w in self.schedule.loops)

    def brute_work(self) -> int:
        """States x actions x (draws, with a read counted as its 2 corners per axis)."""
        ir = self.ir
        n = ir.size(ir.states + ir.actions)
        out = 0
        for r, draws in ir.blocks.items():
            k = 1
            for d in draws:
                f = next((f for f in ir.factors if f.out_var == d), None)
                k *= (
                    2
                    if f is not None and f.interp and not f.pinned
                    else (1 if f is not None and f.interp else ir.vars[d].size)
                )
            read = next(f for f in ir.factors if f.kind == "read" and f.block == r)
            k *= 2 ** sum(not c[3] for c in read.coords)
            out += n * k
        return out or n

    # ----------------------------------------------------------------- printing

    def schedule_lines(self) -> list[str]:
        """One line per step: where it runs and whether its table is stored."""
        depth = self.placement()
        out = []
        for s in self.steps:
            if s.kind == "build" and s.extra["factor"].kind == "read":
                continue
            loops = self.schedule.loops[: depth[s.id]]
            where = (
                "no loop"
                if not loops
                else "loop " + " > ".join(f"{a}[{w}]" for a, w in loops)
            )
            what = (
                s.extra["factor"].source
                if s.kind == "build"
                else (f"{s.kind} {','.join(s.reduces)}".strip())
            )
            if self.schedule.stream and self.schedule.stream[0] == s.id:
                what += (
                    f"  (streams {s.reduces[0]} in blocks of {self.schedule.stream[1]})"
                )
            kept = "stored" if not loops else "per block"
            out.append(f"{where:28s} {s.id:6s} {what[:52]:52s} {kept}")
        return out

    def program(self) -> str:
        """The emitted computation as pseudo-code, in the order and loop nest it runs."""
        ir = self.ir
        short = _short_names(tuple(ir.vars))
        ax = lambda axes: ",".join(short[a] for a in axes)
        depth = self.placement()
        sched = self.schedule

        def line(s: Step) -> str:
            out = f"{s.id}[{ax(s.axes)}]"
            if s.kind == "build":
                f = s.extra["factor"]
                if f.kind == "read" and f.coords:
                    at = ", ".join(
                        f"{short.get(f.read_axes[i].split('=@')[0], f.read_axes[i].split('=@')[0])}"
                        f"={law}({ax(sc)})"
                        for i, _, sc, _, law in f.coords
                    )
                    return f"{out} = map_coordinates({f.source.split()[0]}, at {at})   # joint read"
                if f.kind == "read":
                    return f"{out} = input {f.source.split()[0]}"
                if f.table is not None:
                    return f"{out} = transition matrix of {f.source.split(' ->')[0]}"
                what = {
                    "mask": "mask",
                    "weight": "read coordinate" if f.interp else "probabilities",
                }.get(f.kind, "")
                return (
                    f"{out} = vmap({f.source}) over ({ax(tuple(a for a in s.axes if a != f.out_var))})"
                    + (f"   # {what}" if what else "")
                )
            ins = ", ".join(s.inputs)
            if s.kind == "sum":
                if "split read" in s.note:
                    w, x = s.inputs
                    return f"{out} = map_coordinates({x}, {ax(s.reduces)} at {w})   # split read"
                return (
                    f"{out} = einsum({ins}) summing {ax(s.reduces)}   # support-tracked"
                )
            if s.kind == "mix":
                parts = " + ".join("*".join((x, *ps)) for x, ps in s.extra["parts"])
                return (
                    f"{out} = {parts}   # targets mixed before their shared expectation"
                )
            if s.kind == "combine":
                mixed = s.extra.get("mixed", {})
                blocks = " + ".join(
                    e if e in mixed else "*".join((e, *ps))
                    for e, ps in s.extra["blocks"]
                )
                mass = " + ".join(
                    " + ".join(p[0] for p in mixed[e]) if e in mixed else ps[0]
                    for e, ps in s.extra["blocks"]
                )
                disc = "*".join(s.extra["disc"])
                return f"{out} = {disc} * finalize({blocks}) / ({mass})   # NaN unless a distribution"
            masks = [i for i in s.inputs if i.startswith("c")]
            vals = [i for i in s.inputs if i not in masks]
            body = " + ".join(vals)
            if s.kind == "max":
                red = "max" if ir.semiring_of(s.reduces[0]).name == "max" else "lse"
                inner = f"where({' & '.join(masks)}, {body}, -inf)" if masks else body
                stream = (
                    f"   # streamed over {short[s.reduces[0]]} in blocks of {sched.stream[1]}"
                    if sched.stream and sched.stream[0] == s.id
                    else ""
                )
                note = f"   # {s.note}" if s.note and not stream else stream
                return f"{out} = {red}_{{{ax(s.reduces)}}} {inner}{note}"
            if s.kind == "stay_switch":
                a, l_ = short[s.reduces[0]], short[s.extra["state"]]
                g = " + ".join(i for i in s.extra["g"])
                return (
                    f"{out} = max( g[{a}={l_}],  max_{{{a}!={l_}}} g + {s.extra['d']} )"
                    f"   with g = {g}"
                )
            if s.kind == "outer_sum":
                parts = " + ".join(s.extra["parts"])
                return (
                    f"{out} = sum_{{{ax(s.reduces)}}} {s.extra['weight']} * ({parts})"
                    "   # current shocks, outside the actions"
                )
            if s.kind == "final":
                return f"V[{ax(s.axes)}] = " + (
                    f"where({' & '.join(masks)}, {body}, -inf)" if masks else body
                )
            return f"{out} = {s.kind}({ins})"

        lines = [
            f"def period_{ir.regime}(period, V_next):   # periods {_fmt(ir.periods)}",
            "    # axes: " + ", ".join(f"{v}={k}" for k, v in short.items()),
        ]

        def emit(level, steps, indent):
            if level == len(sched.loops):
                lines.extend(indent + line(s) for s in steps)
                return
            a, w = sched.loops[level]
            lines.extend(indent + line(s) for s in steps if depth[s.id] == level)
            inner = [s for s in steps if depth[s.id] > level]
            lines.append(
                f"{indent}for {short[a]} in {ir.vars[a].size // w} blocks of {w}:"
                "   # lax.map, results concatenated"
            )
            emit(level + 1, inner, indent + "    ")

        emit(0, self.steps, "    ")
        lines.append("    return V")
        return "\n".join(lines)

    def pretty(self) -> str:
        ir = self.ir
        lines = [
            f"BellmanPlan(regime={ir.regime!r}, periods={_fmt(ir.periods)}, "
            f"semiring={ir.semiring.describe()})",
            "  rules",
        ]
        for d in self.decisions:
            lines.append(f"    {d.rule:20s} {d.status:9s} {d.detail}")
        lines.append("  steps")
        depth = self.placement()
        loops = self.schedule.loops
        for s in self.steps:
            if s.kind == "build":
                continue
            where = (
                "no loop"
                if depth[s.id] == 0
                else "loop " + ",".join(a for a, _ in loops[: depth[s.id]])
            )
            stored = "stored" if depth[s.id] == 0 else "per block"
            red = f" {','.join(s.reduces)}" if s.reduces else ""
            lines.append(f"    {s.id:4s} = {s.kind}{red}({', '.join(s.inputs)})")
            lines.append(
                f"           [{_fmt_axes(s.axes)}]  {_n(ir.size(s.axes))} entries "
                f"{_mib(self.bytes(s))}  work {_n(s.work)}  {where}, {stored}"
                + (f"\n           {s.note}" if s.note else "")
            )
        lines.append(f"  schedule   {self.schedule.describe()}")
        lines.append(
            f"  memory     estimated peak {_mib(self.peak_bytes())}"
            + (f", {self.admission}" if self.admission else "")
        )
        for d in self.dropped:
            lines.append(f"  dropped    {d}")
        lines.append(
            f"  work per period {_n(self.work)}  (brute force: {_n(self.brute_work())} "
            f"= states x actions x draws)"
        )
        return "\n".join(lines)


# --------------------------------------------------------------------------- elimination


def build_plan(
    ir: BellmanIR,
    enabled: set,
    *,
    decisions: list,
    action_order: tuple | None = None,
    draw_order: tuple | None = None,
) -> BellmanPlan:
    steps: list[Step] = []
    by_factor = {f.id: f for f in ir.factors}
    counter = itertools.count()
    new_id = lambda: f"t{next(counter)}"
    decisions = list(decisions)

    def build(f: Factor) -> str:
        if "shared_draws" in enabled:
            # an equal table of another target (shared_draws): build that one, once
            shared = R.shared_table_id(ir, f)
            if shared != f.id:
                return build(by_factor[shared])
        if not any(s.id == f.id for s in steps):
            axes = (
                f.read_axes
                if f.kind == "read" and not f.coords
                else ir.order(f.full_scope)
            )
            work = ir.size(axes) * (
                2 ** sum(not c[3] for c in f.coords) if f.coords else 1
            )
            if f.kind == "weight" and f.interp:
                # a split read stores the coordinate, not dense weights over the read axis
                work //= ir.vars[f.out_var].size
            steps.append(
                Step(f.id, "build", (), tuple(axes), work=work, extra={"factor": f})
            )
        return f.id

    def axes_of(i):
        return next(s.axes for s in steps if s.id == i)

    def union(ids):
        return ir.order(set().union(*(axes_of(i) for i in ids)))

    # ---- expectation, one block per target regime
    block_tables = []
    early = "early_expectation" in enabled
    notes_early = []

    def eliminate(tables, draws):
        """Sum the draws out of `tables` one at a time (the cheapest next); one table back."""
        left = [d for d in (draw_order or ()) if d in draws] or None
        todo = list(draws)
        while todo:
            if left:
                d = left.pop(0)
            else:
                d = min(
                    todo,
                    key=lambda d: ir.size(
                        set(union([t for t in tables if d in axes_of(t)])) - {d}
                    ),
                )
            todo.remove(d)
            used = [t for t in tables if d in axes_of(t)]
            u = union(used)
            out = tuple(a for a in u if a != d)
            sid = new_id()
            acts = [a for a in out if a in ir.actions]
            read = [t for t in used if t in by_factor and by_factor[t].interp]
            same = next(
                (
                    s
                    for s in steps
                    if s.kind == "sum"
                    and s.reduces == (d,)
                    and set(s.inputs) == set(used)
                    and s.axes == out
                ),
                None,
            )
            if same is not None and "shared_draws" in enabled:
                sid = same.id  # the same sum in another target's block: reuse it
            elif read and len(used) == 2:
                steps.append(
                    Step(
                        sid,
                        "sum",
                        tuple(used),
                        out,
                        (d,),
                        2 * ir.size(out),
                        note="split read: map_coordinates along one axis",
                    )
                )
            else:
                steps.append(Step(sid, "sum", tuple(used), out, (d,), ir.size(u)))
            notes_early.append(f"{d}" + (f" (keeps {','.join(acts)})" if acts else ""))
            tables = [t for t in tables if t not in used] + [sid]
        assert len(tables) == 1, tables
        return tables[0]

    def block_inputs(r):
        tables = [
            build(f)
            for f in ir.factors
            if f.block == r and f.kind in ("weight", "read")
        ]
        p = [build(f) for f in ir.factors if f.block == r and f.kind == "regime_weight"]
        return tables, tuple(p)

    if ir.lottery is not None and ir.blocks:
        # a nonlinear certainty equivalent: no draw is summed before its transform, so
        # every target's nodes meet in one lottery step (no early sums, no mixing)
        terms = [_lottery_step(ir, steps, decisions, block_inputs, union, new_id)]
    else:
        groups = R.mixing_groups(ir, enabled) if early else {}
        for r in groups:  # build the grouped blocks' tables first, in block order
            block_inputs(r)
        mixed: dict = {}
        done: set = set()
        for r, draws in ir.blocks.items():
            if r in done:
                continue
            tables, p = block_inputs(r)
            group = groups.get(r)
            if group is not None:
                # target_mixing: collapse each target's own tables (its V' and the weights
                # only it has) over the draws only they carry, weight it by P_target and
                # add; the shared rest of the expectation, linear in V', then runs once
                common, parts = group
                xs = []
                for b, own, only in parts:
                    if only:
                        u = union(own)
                        out = tuple(a for a in u if a not in only)
                        sid = new_id()
                        steps.append(
                            Step(
                                sid,
                                "sum",
                                tuple(own),
                                out,
                                tuple(only),
                                ir.size(u),
                                note=f"{b}'s own tables, before the targets are mixed",
                            )
                        )
                        notes_early.append(",".join(only))
                        xs.append((sid, block_inputs(b)[1]))
                    else:
                        xs.append((own[0], block_inputs(b)[1]))
                ids = [i for x, ps in xs for i in (x, *ps)]
                u = union(ids)
                mid = new_id()
                steps.append(
                    Step(
                        mid,
                        "mix",
                        tuple(ids),
                        u,
                        (),
                        ir.size(u) * len(xs),
                        note="sum_r P_r x_r over targets with the same draws",
                        extra={"parts": tuple(xs)},
                    )
                )
                rest = tuple(d for d in draws if d in union([mid, *common]))
                e = eliminate([mid, *common], rest) if rest else mid
                mixed[e] = tuple(ps for _, ps in xs)
                block_tables.append((e, tuple(i for _, ps in xs for i in ps)))
                done.update(b for b, _, _ in parts)
                continue
            if not draws:
                e = tables[-1]
            elif early:
                e = eliminate(tables, draws)
            else:
                u = union(tables)
                out = tuple(a for a in u if a not in draws)
                sid = new_id()
                steps.append(
                    Step(
                        sid,
                        "sum",
                        tuple(tables),
                        out,
                        tuple(draws),
                        ir.size(u),
                        note="all draws of the block in one contraction",
                    )
                )
                e = sid
            block_tables.append((e, p))
        if groups:
            decisions.append(
                R.Decision(
                    "target_mixing",
                    "applied",
                    "; ".join(
                        f"{', '.join(b for b, _, _ in parts)} mixed before their shared expectation"
                        for r, (common, parts) in groups.items()
                        if r == parts[0][0]
                    ),
                )
            )
        else:
            decisions.append(
                R.Decision(
                    "target_mixing",
                    "not used",
                    "targets kept separate (none share their expectation, or separate is cheaper)",
                )
            )
        if ir.blocks:
            decisions.append(
                R.Decision(
                    "early_expectation",
                    "applied" if early else "disabled",
                    (
                        "draws summed one at a time, inside every max: "
                        + "; ".join(notes_early)
                    )
                    if early
                    else "each block sums all its draws in one contraction",
                )
            )
            disc = [build(f) for f in ir.factors if f.kind == "discount"]
            flat = [i for e, ps in block_tables for i in (e, *ps)] + disc
            u = union(flat)
            cont = new_id()
            steps.append(
                Step(
                    cont,
                    "combine",
                    tuple(flat),
                    u,
                    (),
                    ir.size(u) * len(ir.blocks),
                    note="beta * sum_r P_r E_r / sum_r P_r, finalized (support-tracked)",
                    extra={
                        "blocks": tuple(block_tables),
                        "disc": tuple(disc),
                        "mixed": mixed,
                    },
                )
            )
            terms = [cont]
        else:
            terms = []

    # ---- choices
    terms += [build(f) for f in ir.factors if f.kind == "term"]
    if ir.aggregator is not None:
        terms = [_koopmans_step(ir, steps, build, union, new_id, terms)]
    masks = [build(f) for f in ir.factors if f.kind == "mask"]
    if "elimination_order" in enabled:
        a_order = action_order or ir.actions
        decisions.append(
            R.Decision(
                "elimination_order",
                "applied",
                "actions maxed out one at a time: " + " -> ".join(a_order),
            )
        )
    else:
        a_order = R.joint_action_groups(ir)
        decisions.append(
            R.Decision(
                "elimination_order",
                "disabled",
                "one reduction over all actions jointly"
                + (" (continuous first, then discrete)" if ir.eliminate_first else ""),
            )
        )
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
                    ss_refused.append(
                        f"{t} over {acts[0]}: {why}"
                        if not ok
                        else f"{t} over {acts[0]}: disabled"
                    )
        sid = new_id()
        if sel is not None:
            a, b, _v, vscope, sign = sel.select
            state = b if acts[0] == a else a
            dfac = Factor(
                f"{sel.id}.d",
                "term",
                f"switch cost of {sel.id}",
                tuple(vscope),
                fn=_signed(_v, sign),
            )
            did = build(dfac)
            g_in = [t for t in used_t if t != sel.id] + used_m
            ug = union(g_in + [did]) if not g_in else union(g_in)
            ug = ir.order(set(ug) | {state})
            out = ir.order((set(ug) - set(acts)) | set(vscope))
            work = ir.size(ug) + ir.size(out)
            steps.append(
                Step(
                    sid,
                    "stay_switch",
                    tuple(g_in + [did]),
                    out,
                    acts,
                    work,
                    note=f"stay/switch on {sel.id}: {', '.join(vscope)} leaves the "
                    f"inner max",
                    extra={"g": tuple(g_in), "d": did, "state": state},
                )
            )
        else:
            u = union(used_t + used_m)
            out = tuple(a for a in u if a not in acts)
            note = ""
            if len(used_t) == 2 and not used_m:
                pa, pb = set(axes_of(used_t[0])), set(axes_of(used_t[1]))
                if (pa - pb - set(acts)) and (pb - pa - set(acts)):
                    note = f"max-plus product over {acts[0]}"
            steps.append(
                Step(sid, "max", tuple(used_t + used_m), out, acts, ir.size(u), note)
            )
        terms = [t for t in terms if t not in used_t] + [sid]
        masks = [m for m in masks if m not in used_m]
    if any(f.select is not None for f in ir.factors):
        if ss_done:
            decisions.append(
                R.Decision("stay_switch_split", "applied", "; ".join(ss_done))
            )
        elif "stay_switch_split" not in enabled:
            decisions.append(R.Decision("stay_switch_split", "disabled", "by override"))
        else:
            decisions.append(
                R.Decision(
                    "stay_switch_split",
                    "refused",
                    "; ".join(ss_refused) or "no applicable max",
                )
            )
    else:
        decisions.append(
            R.Decision(
                "stay_switch_split",
                "refused",
                "no term has a select fact (where(a != l, d, 0))",
            )
        )
    if ir.outer:
        # current shocks are realised before the choice: sum them outside every action
        ow = [build(f) for f in ir.factors if f.kind == "outer_weight"]
        sid = new_id()
        steps.append(
            Step(
                sid,
                "outer_sum",
                tuple(terms + masks + ow),
                ir.states,
                ir.outer,
                ir.size(ir.states + ir.outer),
                note="sum over the current shocks' rows, outside the actions",
                extra={"weight": ow[0], "parts": tuple(terms + masks)},
            )
        )
        terms, masks = [sid], []
    steps.append(
        Step("V", "final", tuple(terms + masks), ir.states, (), ir.size(ir.states))
    )
    return BellmanPlan(ir, steps, decisions, (draw_order or (), a_order))


def _lottery_step(ir, steps, decisions, block_inputs, union, new_id) -> str:
    """CE over the joint lottery: every node of every target, weighted by P_target."""
    blocks, ids, work = [], [], 0
    for r, draws in ir.blocks.items():
        tables, p = block_inputs(r)
        blocks.append((tuple(tables), p, tuple(draws)))
        ids += [*tables, *p]
        work += ir.size(union([*tables, *p]))
    draws = set(ir.draws)
    out = tuple(a for a in union(ids) if a not in draws)
    sid = new_id()
    steps.append(
        Step(
            sid,
            "lottery",
            tuple(dict.fromkeys(ids)),
            out,
            tuple(sorted(draws)),
            work,
            note=f"{type(ir.lottery['ce']).__name__} of every target's nodes, "
            "weighted by P_r (normalized; NaN unless the P_r are a distribution)",
            extra={"blocks": tuple(blocks)},
        )
    )
    why = f"{type(ir.lottery['ce']).__name__}: the transform comes before any sum"
    decisions.append(R.Decision("early_expectation", "refused", why))
    decisions.append(R.Decision("target_mixing", "refused", why))
    return sid


def _koopmans_step(ir, steps, build, union, new_id, terms) -> str:
    """W(utility, CE, args): the sum of the terms and the continuation meet in W."""
    cont = [t for t in terms if not any(
        s.id == t and s.kind == "build" for s in steps
    )]
    utility = [t for t in terms if t not in cont]
    args = {
        name: build(ir.factor(ref)) if kind == "factor" else None
        for name, (kind, ref) in ir.aggregator["args"].items()
    }
    ins = utility + cont + [i for i in args.values() if i is not None]
    u = union(ins)
    sid = new_id()
    steps.append(
        Step(
            sid,
            "koopmans",
            tuple(ins),
            u,
            (),
            ir.size(u),
            note=f"W = {type(ir.aggregator['fn']).__name__}(utility, CE)",
            extra={"utility": tuple(utility), "ce": cont[0], "args": args},
        )
    )
    return sid


def _signed(fn, sign):
    def d(values, period):
        v = fn(values, period)
        return v if sign > 0 else -v

    return d


# --------------------------------------------------------------------------- candidates


def candidate_plans(
    ir: BellmanIR,
    enabled: set,
    decisions: list,
    *,
    force=frozenset(),
    action_order=None,
    draw_order=None,
) -> list[BellmanPlan]:
    """Every legal elimination order, cheapest work first."""
    if action_order is not None or "elimination_order" not in enabled:
        orders = [action_order]
    else:
        orders = R.legal_action_orders(ir)
    # target_mixing is a choice: mixing many targets whose regime probabilities depend
    # on different states can make the shared expectation larger than the separate ones
    variants = (
        [enabled, enabled - {"target_mixing"}]
        if "target_mixing" in enabled and "target_mixing" not in force
        else [enabled]
    )
    plans = [
        build_plan(ir, en, decisions=decisions, action_order=o, draw_order=draw_order)
        for en in variants
        for o in orders
    ]
    plans.sort(key=lambda p: (p.work, p.peak_bytes()))
    return plans


def auto_schedules(
    plan: BellmanPlan, budget: int, store=frozenset(), max_loops: int = 3
):
    """Memory-driven schedules, from no loops to ever tighter loop nests.

    While the estimated peak exceeds the budget, take the loop that lowers it the most
    (a new innermost loop over any state axis, or a narrower innermost width); among
    the loops that fit, take the one with the fewest iterations. Once a schedule fits,
    keep yielding tighter ones, so admission can move on when XLA needs more memory
    than estimated.
    """
    ir = plan.ir
    store = frozenset(store)

    def est(s: Schedule):
        return BellmanPlan(ir, plan.steps, plan.decisions, plan.order, s).peak_bytes()

    def iters(s: Schedule):
        return math.prod(ir.vars[a].size // w for a, w in s.loops)

    cur = Schedule(store=store)
    yield cur
    while True:
        cands = []
        looped = {a for a, _ in cur.loops}
        if len(cur.loops) < max_loops:
            for a in ir.states:
                n = ir.vars[a].size
                if a in looped or n == 1:
                    continue
                cands += [
                    Schedule(loops=(*cur.loops, (a, w)), store=store)
                    for w in _divisors(n)
                    if w < n
                ]
        if cur.loops:
            a, w = cur.loops[-1]
            cands += [
                Schedule(loops=(*cur.loops[:-1], (a, v)), store=store)
                for v in _divisors(ir.vars[a].size)
                if v < w
            ]
        here = est(cur)
        cands = [(s, est(s)) for s in cands]
        cands = [(s, e) for s, e in cands if e < here]
        if not cands:
            return
        fitting = [(s, e) for s, e in cands if e <= budget]
        if fitting:
            cur = min(fitting, key=lambda se: (iters(se[0]), se[1]))[0]
        else:
            cur = min(cands, key=lambda se: (se[1], iters(se[0])))[0]
        yield cur


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def _fmt(periods):
    periods = list(periods)
    return f"{periods[0]}..{periods[-1]}" if len(periods) > 1 else str(periods[0])


def _fmt_axes(axes):
    return (
        ", ".join(axes)
        if len(axes) <= 6
        else f"{len(axes)} axes: " + ", ".join(a.split("@")[0] for a in axes)
    )


def _n(n):
    for unit, s in ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if n >= unit:
            return f"{n / unit:.3g}{s}"
    return f"{n:.0f}"


def _mib(b):
    return f"{b / 2**20:.1f} MiB" if b < 2**30 else f"{b / 2**30:.2f} GiB"


def _short_names(names) -> dict[str, str]:
    """health_type -> ht, adjustment_cost'@working -> ac'; colliding initials use the
    first three letters (education -> edu, effort -> eff)."""

    def parts(n):
        base, prime = n.split("@")[0].rstrip("'"), "'" if "'" in n else ""
        return base, prime

    initials = {
        n: "".join(w[0] for w in parts(n)[0].split("_")) + parts(n)[1] for n in names
    }
    counts: dict = {}
    for s in initials.values():
        counts[s] = counts.get(s, 0) + 1
    out = {}
    for n in names:
        base, prime = parts(n)
        out[n] = initials[n] if counts[initials[n]] == 1 else base[:3] + prime
    return out
