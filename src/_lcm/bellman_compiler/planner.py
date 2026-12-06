"""Plans: variable elimination over the IR, the cost model and schedules.

A plan is a list of steps in dependency order:

- build:       evaluate one factor over its scope (the user's function, mapped over
               its scope with vmap; split functions run the piece of their body);
- sum:         sum out one or more draws: an einsum of weights and a value table;
- mix:         weight targets with the same draws by their regime probabilities and
               add them, before their shared expectation;
- combine:     beta * sum_r P_r * E_r, finalized into a term;
- lottery:     a nonlinear certainty equivalent over every target's nodes;
- koopmans:    a Koopmans aggregator of the utility and the continuation;
- max:         max (or log-sum-exp) out one or more actions, over the tables that
               contain them, under their masks;
- stay_switch: the stay/switch split of a max;
- outer_sum:   sum out the current shocks, outside every action;
- final:       add the remaining terms; infeasible cells become -inf.

The cost model counts work (the size of the union scope a step touches) and the bytes
of every table. A schedule places loops: which axes are split, at what width, and which
steps each loop encloses. Steps that do not read the looped axis are outside the loop
(stored once); steps that do are recomputed per block. A max step can also stream over
the action it reduces.
"""

import dataclasses
import itertools
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Literal

from _lcm.bellman_compiler import rules
from _lcm.bellman_compiler.ir import BellmanIR, Factor, VarName
from lcm.typing import ParameterName, RegimeName

# Points per block when codegen evaluates a factor over a large product.
EVAL_CHUNK = 2**18

# Most loops a memory-driven schedule nests (`auto_schedules`).
MAX_LOOPS = 3

# A split read sums a coordinate table and the value it reads.
_SPLIT_READ_INPUTS = 2

# A max over two terms that each carry an axis the other lacks is a product.
_PRODUCT_TERMS = 2

# A step's id: its factor's id for a build, `t<n>` otherwise, `V` for the final.
type StepId = str

type StepKind = Literal[
    "build",
    "sum",
    "mix",
    "combine",
    "lottery",
    "koopmans",
    "max",
    "stay_switch",
    "outer_sum",
    "final",
]

# Actions reduced by one max step.
type ActionGroup = VarName | tuple[VarName, ...]

# The max steps' actions, innermost first.
type ActionOrder = tuple[ActionGroup, ...]

# The draw order and the action order a plan was built with.
type PlanOrder = tuple[tuple[VarName, ...], ActionOrder]


@dataclass(frozen=True, kw_only=True)
class Mixing:
    """A mix step's parts: each target's own table and its regime weights."""

    parts: tuple[tuple[StepId, tuple[StepId, ...]], ...]


@dataclass(frozen=True, kw_only=True)
class Combination:
    """A combine step's blocks, discount factors and mixed expectations."""

    blocks: tuple[tuple[StepId, tuple[StepId, ...]], ...]
    """Per target: its expectation and its regime weights."""

    discount: tuple[StepId, ...]
    """The discount factors' tables."""

    mixed: Mapping[StepId, tuple[tuple[StepId, ...], ...]]
    """Mixed expectations: the regime weights of every target mixed into them."""


@dataclass(frozen=True, kw_only=True)
class LotteryNodes:
    """A lottery step's blocks: per target its tables, regime weights and draws."""

    blocks: tuple[
        tuple[tuple[StepId, ...], tuple[StepId, ...], tuple[VarName, ...]], ...
    ]


@dataclass(frozen=True, kw_only=True)
class Koopmans:
    """A koopmans step's utility tables, continuation and aggregator arguments."""

    utility: tuple[StepId, ...]
    continuation: StepId
    args: Mapping[ParameterName, StepId | None]


@dataclass(frozen=True, kw_only=True)
class StaySwitchParts:
    """A stay_switch step's value tables, switch cost and the state it compares."""

    values: tuple[StepId, ...]
    switch_cost: StepId
    state: VarName


@dataclass(frozen=True, kw_only=True)
class OuterSum:
    """An outer_sum step's shock weights and the tables it sums."""

    weight: StepId
    parts: tuple[StepId, ...]


type StepDetail = (
    Factor | Mixing | Combination | LotteryNodes | Koopmans | StaySwitchParts | OuterSum
)


@dataclass(frozen=True, kw_only=True)
class Step:
    """One step of a plan: a table computed from earlier steps' tables."""

    id: StepId
    kind: StepKind
    inputs: tuple[StepId, ...]
    axes: tuple[VarName, ...]
    """The output table's axes."""

    reduces: tuple[VarName, ...] = ()
    work: int = 0
    note: str = ""
    detail: StepDetail | None = None
    """The factor a build evaluates, or what a composite step combines."""

    @property
    def factor(self) -> Factor | None:
        """Return the factor a build step evaluates, or None for other steps."""
        return self.detail if isinstance(self.detail, Factor) else None

    @property
    def is_input_read(self) -> bool:
        """Return whether the step is the next-period value itself (no joint read)."""
        f = self.factor
        return f is not None and f.kind == "read" and not f.coords


@dataclass(frozen=True, kw_only=True)
class Schedule:
    """Where a plan's loops go: split axes, a streamed max, and stored steps."""

    loops: tuple[tuple[VarName, int], ...] = ()
    """(axis, width), outermost first."""

    stream: tuple[StepId, int] | None = None
    """A max step and the block width over its action."""

    store: frozenset[StepId] = frozenset()
    """Steps forced out of every loop."""

    def describe(self) -> str:
        """Return the schedule in one line."""
        parts = [f"loop {a} (width {w})" for a, w in self.loops]
        if self.stream:
            parts.append(f"stream {self.stream[0]} (width {self.stream[1]})")
        if self.store:
            parts.append("store " + ",".join(sorted(self.store)))
        return ", ".join(parts) or "no loops"


@dataclass(kw_only=True)
class BellmanPlan:
    """A regime's elimination plan, its rule decisions and its schedule."""

    ir: BellmanIR
    steps: list[Step]
    decisions: list[rules.Decision]
    order: PlanOrder
    schedule: Schedule = Schedule()
    dropped: list[str] = field(default_factory=list)
    """Rules admission dropped to fit the plan."""

    admission: str = ""
    """How admission fitted the plan, for the log."""

    def with_schedule(self, schedule: Schedule) -> BellmanPlan:
        """Return the plan under another schedule."""
        return dataclasses.replace(self, schedule=schedule, dropped=[], admission="")

    @property
    def work(self) -> int:
        """Return the plan's work per period."""
        return sum(s.work for s in self.steps)

    def table_bytes(self, step: Step) -> int:
        """Return the bytes of a step's table.

        Float64 values, plus a mask or the three support-tracking flags of an
        expectation table.
        """
        n = self.ir.size(step.axes)
        f = step.factor
        if step.kind == "sum" or (f is not None and f.kind == "read"):
            return n * 11
        if f is not None and f.kind == "mask":
            return n
        if f is not None and f.interp:
            return n // self.ir.vars[_out_var(f)].size * 8  # the coordinate
        return n * (9 if step.kind in ("max", "stay_switch", "final") else 8)

    def placement(self) -> dict[StepId, int]:
        """Return every step's loop depth: 0 = outside every loop."""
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
        depth = {}
        for s in self.steps:
            d = 0
            if s.id not in forced:
                for a, _ in self.schedule.loops:
                    if a not in s.axes:
                        break
                    d += 1
            depth[s.id] = d
        return depth

    def run_order(self) -> list[Step]:
        """Return the steps in the order the emitted code runs them."""
        depth = self.placement()
        return sorted(self.steps, key=lambda s: depth[s.id])  # stable

    def temp_bytes(  # noqa: C901 - one cost rule per step kind
        self, *, step: Step, depth: int, place: Mapping[StepId, int] | None = None
    ) -> int:
        """Return the bytes a step needs while it runs, beyond its inputs and output.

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
        out = ir.size(step.axes)

        def size(i: StepId) -> int:
            """Return the entries a table holds (a read coordinate has no read axis)."""
            if i not in by_id:
                return 0
            s = by_id[i]
            n = ir.size(s.axes)
            f = s.factor
            if f is not None and f.interp:
                n //= ir.vars[_out_var(f)].size
            return n

        f = step.factor
        if f is not None:
            if f.kind == "read" and not f.coords:
                b = 0
            else:
                n = out // (ir.vars[_out_var(f)].size if f.interp else 1)
                # a chunked build keeps its padded output and one chunk of its body's
                # intermediates: measured by XLA when
                # codegen.attach_chunk_workspace ran, otherwise 16 values per point of
                # a chunk
                ws = ir.hooks.chunk_workspace.get(step.id) if ir.hooks else None
                if n > EVAL_CHUNK:
                    b = n * 8 + (ws if ws is not None else EVAL_CHUNK * 8 * 16)
                else:
                    b = n * 8 * 2
                if f.coords:
                    # a joint read: per point and corner an int32 index and a value
                    b += out * (4 + 8) * 2 ** sum(not c[3] for c in f.coords)
        elif step.kind == "sum" and "split read" in step.note:
            # the finalized input, and per point and corner a linear index and a value
            x = max(
                (size(i) for i in step.inputs if not _is_coordinate(by_id[i])),
                default=0,
            )
            b = x * 8 + out * 4  # XLA fuses the corner values into the weighted sum
        elif step.kind == "sum":
            # XLA fuses the flag casts into the einsums
            b = max((size(i) for i in step.inputs), default=0) * 8 + out * 16
        elif step.kind == "lottery":
            # the concatenated lottery: values, weights, the neutralized values and the
            # transformed values over every node (work = the nodes over the output)
            b = step.work * 8 * 4
        else:
            # elementwise, or an add fused into its reduction: XLA materializes the
            # result only (once more while it is finalized)
            b = out * 8
        b *= self._block_fraction(depth)
        # inputs stored outside the loop are sliced into each block
        place = place if place is not None else self.placement()
        for i in step.inputs:
            if i in by_id and place[i] < depth:
                b += self.block_bytes(step=by_id[i], depth=depth)
        return int(b)

    def _block_fraction(self, depth: int) -> float:
        fr = 1.0
        for a, w in self.schedule.loops[:depth]:
            fr *= w / self.ir.vars[a].size
        return fr

    def block_bytes(self, *, step: Step, depth: int) -> int:
        """Return the bytes of one block of a step's table at a loop depth."""
        b = self.table_bytes(step)
        for a, w in self.schedule.loops[:depth]:
            b = b * w // self.ir.vars[a].size
        return b

    def peak_bytes(self) -> int:
        """Return the peak of the live tables: a table lives to its last use.

        Tables inside a loop count per block; the final value is always whole (the
        loop concatenates it). Inputs V' are not counted (they are the arguments).
        """
        depth = self.placement()
        seq = self.run_order()
        pos = {s.id: i for i, s in enumerate(seq)}
        last = dict(pos)
        for s in seq:
            for i in s.inputs:
                last[i] = max(last.get(i, 0), pos[s.id])
        live = peak = 0
        frees: dict[int, list[int]] = {}
        for k, s in enumerate(seq):
            if s.is_input_read:
                b = 0  # the argument V' itself
            elif s.kind == "final":
                b = self.table_bytes(s)
            else:
                b = self.block_bytes(step=s, depth=depth[s.id])
            live += b
            peak = max(
                peak, live + self.temp_bytes(step=s, depth=depth[s.id], place=depth)
            )
            frees.setdefault(last[s.id], []).append(b)
            live -= sum(frees.pop(k, []))
        return peak


def _out_var(factor: Factor) -> VarName:
    if factor.out_var is None:
        msg = f"factor {factor.id} has no output variable"
        raise ValueError(msg)
    return factor.out_var


def _is_coordinate(step: Step) -> bool:
    f = step.factor
    return f is not None and f.interp


# ------------------------------------------------------------------------- elimination


def build_plan(
    *,
    ir: BellmanIR,
    enabled: set[rules.RuleName],
    decisions: Iterable[rules.Decision],
    action_order: tuple[VarName, ...] | None = None,
    draw_order: tuple[VarName, ...] | None = None,
) -> BellmanPlan:
    """Return the plan that eliminates the IR's variables in the given orders."""
    return _PlanBuilder(ir=ir, enabled=enabled, decisions=list(decisions)).build_plan(
        action_order=action_order, draw_order=draw_order or ()
    )


class _PlanBuilder:
    """Appends a plan's steps: one builder per plan."""

    def __init__(
        self,
        *,
        ir: BellmanIR,
        enabled: set[rules.RuleName],
        decisions: list[rules.Decision],
    ) -> None:
        self.ir = ir
        self.enabled = enabled
        self.decisions = decisions
        self.steps: list[Step] = []
        self.by_factor = {f.id: f for f in ir.factors}
        self.counter = itertools.count()
        self.early_notes: list[str] = []

    def new_id(self) -> StepId:
        return f"t{next(self.counter)}"

    def add(self, step: Step) -> StepId:
        self.steps.append(step)
        return step.id

    def axes_of(self, step_id: StepId) -> tuple[VarName, ...]:
        return next(s.axes for s in self.steps if s.id == step_id)

    def union(self, ids: Iterable[StepId]) -> tuple[VarName, ...]:
        return self.ir.order(set[VarName]().union(*(self.axes_of(i) for i in ids)))

    def build(self, factor: Factor) -> StepId:
        """Add the step that evaluates a factor, once; return its id."""
        ir = self.ir
        if "shared_draws" in self.enabled:
            # an equal table of another target (shared_draws): build that one, once
            shared = rules.shared_table_id(ir=ir, factor=factor)
            if shared != factor.id:
                return self.build(self.by_factor[shared])
        if not any(s.id == factor.id for s in self.steps):
            axes = (
                factor.read_axes
                if factor.kind == "read" and not factor.coords
                else ir.order(factor.full_scope)
            )
            work = ir.size(axes) * (
                2 ** sum(not c[3] for c in factor.coords) if factor.coords else 1
            )
            if factor.kind == "weight" and factor.interp:
                # a split read stores the coordinate, not weights over the read axis
                work //= ir.vars[_out_var(factor)].size
            self.add(
                Step(
                    id=factor.id,
                    kind="build",
                    inputs=(),
                    axes=tuple(axes),
                    work=work,
                    detail=factor,
                )
            )
        return factor.id

    def block_inputs(
        self, target: RegimeName
    ) -> tuple[list[StepId], tuple[StepId, ...]]:
        """Build a target's weights and read, and its regime weights."""
        tables = [
            self.build(f)
            for f in self.ir.factors
            if f.block == target and f.kind in ("weight", "read")
        ]
        p = tuple(
            self.build(f)
            for f in self.ir.factors
            if f.block == target and f.kind == "regime_weight"
        )
        return tables, p

    def eliminate(
        self,
        *,
        tables: list[StepId],
        draws: Iterable[VarName],
        draw_order: tuple[VarName, ...],
    ) -> StepId:
        """Sum the draws out of `tables` one at a time (the cheapest next)."""
        ir = self.ir
        todo = list(draws)
        left = [d for d in draw_order if d in todo]
        while todo:
            if left:
                d = left.pop(0)
            else:
                d = min(
                    todo,
                    key=lambda d: ir.size(
                        set(self.union([t for t in tables if d in self.axes_of(t)]))
                        - {d}
                    ),
                )
            todo.remove(d)
            used = [t for t in tables if d in self.axes_of(t)]
            u = self.union(used)
            out = tuple(a for a in u if a != d)
            sid = self.new_id()
            acts = [a for a in out if a in ir.actions]
            read = [t for t in used if t in self.by_factor and self.by_factor[t].interp]
            same = next(
                (
                    s
                    for s in self.steps
                    if s.kind == "sum"
                    and s.reduces == (d,)
                    and set(s.inputs) == set(used)
                    and s.axes == out
                ),
                None,
            )
            if same is not None and "shared_draws" in self.enabled:
                sid = same.id  # the same sum in another target's block: reuse it
            elif read and len(used) == _SPLIT_READ_INPUTS:
                self.add(
                    Step(
                        id=sid,
                        kind="sum",
                        inputs=tuple(used),
                        axes=out,
                        reduces=(d,),
                        work=2 * ir.size(out),
                        note="split read: map_coordinates along one axis",
                    )
                )
            else:
                self.add(
                    Step(
                        id=sid,
                        kind="sum",
                        inputs=tuple(used),
                        axes=out,
                        reduces=(d,),
                        work=ir.size(u),
                    )
                )
            self.early_notes.append(
                f"{d}" + (f" (keeps {','.join(acts)})" if acts else "")
            )
            tables = [t for t in tables if t not in used] + [sid]
        if len(tables) != 1:
            msg = f"eliminating the draws left {len(tables)} tables: {tables}"
            raise RuntimeError(msg)
        return tables[0]

    def build_plan(
        self,
        *,
        action_order: tuple[VarName, ...] | None,
        draw_order: tuple[VarName, ...],
    ) -> BellmanPlan:
        ir = self.ir
        if ir.lottery is not None and ir.blocks:
            # a nonlinear certainty equivalent: no draw is summed before its
            # transform, so every target's nodes meet in one lottery step (no early
            # sums, no mixing)
            terms = [self.lottery_step()]
        else:
            terms = self.expectation_steps(draw_order=draw_order)
        terms += [self.build(f) for f in ir.factors if f.kind == "term"]
        if ir.aggregator is not None:
            terms = [self.koopmans_step(terms)]
        a_order = self.action_steps(terms=terms, action_order=action_order)
        return BellmanPlan(
            ir=ir,
            steps=self.steps,
            decisions=self.decisions,
            order=(draw_order, a_order),
        )

    def expectation_steps(  # noqa: C901, PLR0912 - mixed, early and joint blocks
        self, *, draw_order: tuple[VarName, ...]
    ) -> list[StepId]:
        """Add the expectation, one block per target regime; return its terms."""
        ir = self.ir
        early = "early_expectation" in self.enabled
        groups = rules.mixing_groups(ir=ir, enabled=self.enabled) if early else {}
        for r in groups:  # build the grouped blocks' tables first, in block order
            self.block_inputs(r)
        block_tables: list[tuple[StepId, tuple[StepId, ...]]] = []
        mixed: dict[StepId, tuple[tuple[StepId, ...], ...]] = {}
        done: set[RegimeName] = set()
        for r, draws in ir.blocks.items():
            if r in done:
                continue
            tables, p = self.block_inputs(r)
            group = groups.get(r)
            if group is not None:
                # target_mixing: collapse each target's own tables (its V' and the
                # weights only it has) over the draws only they carry, weight it by
                # P_target and add; the shared rest of the expectation, linear in V',
                # then runs once
                common, parts = group
                xs: list[tuple[StepId, tuple[StepId, ...]]] = []
                for b, own, only in parts:
                    if only:
                        u = self.union(own)
                        sid = self.add(
                            Step(
                                id=self.new_id(),
                                kind="sum",
                                inputs=tuple(own),
                                axes=tuple(a for a in u if a not in only),
                                reduces=tuple(only),
                                work=ir.size(u),
                                note=f"{b}'s own tables, before the targets are mixed",
                            )
                        )
                        self.early_notes.append(",".join(only))
                        xs.append((sid, self.block_inputs(b)[1]))
                    else:
                        xs.append((own[0], self.block_inputs(b)[1]))
                ids = [i for x, ps in xs for i in (x, *ps)]
                u = self.union(ids)
                mid = self.add(
                    Step(
                        id=self.new_id(),
                        kind="mix",
                        inputs=tuple(ids),
                        axes=u,
                        work=ir.size(u) * len(xs),
                        note="sum_r P_r x_r over targets with the same draws",
                        detail=Mixing(parts=tuple(xs)),
                    )
                )
                rest = tuple(d for d in draws if d in self.union([mid, *common]))
                e = (
                    self.eliminate(
                        tables=[mid, *common], draws=rest, draw_order=draw_order
                    )
                    if rest
                    else mid
                )
                mixed[e] = tuple(ps for _, ps in xs)
                block_tables.append((e, tuple(i for _, ps in xs for i in ps)))
                done.update(b for b, _, _ in parts)
                continue
            if not draws:
                e = tables[-1]
            elif early:
                e = self.eliminate(tables=tables, draws=draws, draw_order=draw_order)
            else:
                u = self.union(tables)
                e = self.add(
                    Step(
                        id=self.new_id(),
                        kind="sum",
                        inputs=tuple(tables),
                        axes=tuple(a for a in u if a not in draws),
                        reduces=tuple(draws),
                        work=ir.size(u),
                        note="all draws of the block in one contraction",
                    )
                )
            block_tables.append((e, p))
        if groups:
            self.decisions.append(
                rules.Decision(
                    "target_mixing",
                    "applied",
                    "; ".join(
                        f"{', '.join(b for b, _, _ in parts)} mixed before their "
                        "shared expectation"
                        for r, (_, parts) in groups.items()
                        if r == parts[0][0]
                    ),
                )
            )
        else:
            self.decisions.append(
                rules.Decision(
                    "target_mixing",
                    "not used",
                    "targets kept separate (none share their expectation, or separate "
                    "is cheaper)",
                )
            )
        if not ir.blocks:
            return []
        self.decisions.append(
            rules.Decision(
                "early_expectation",
                "applied" if early else "disabled",
                (
                    "draws summed one at a time, inside every max: "
                    + "; ".join(self.early_notes)
                )
                if early
                else "each block sums all its draws in one contraction",
            )
        )
        disc = tuple(self.build(f) for f in ir.factors if f.kind == "discount")
        flat = [i for e, ps in block_tables for i in (e, *ps)] + list(disc)
        u = self.union(flat)
        return [
            self.add(
                Step(
                    id=self.new_id(),
                    kind="combine",
                    inputs=tuple(flat),
                    axes=u,
                    work=ir.size(u) * len(ir.blocks),
                    note="beta * sum_r P_r E_r / sum_r P_r, finalized "
                    "(support-tracked)",
                    detail=Combination(
                        blocks=tuple(block_tables), discount=disc, mixed=mixed
                    ),
                )
            )
        ]

    def action_steps(  # noqa: C901, PLR0912 - max, stay/switch and outer sums
        self, *, terms: list[StepId], action_order: tuple[VarName, ...] | None
    ) -> ActionOrder:
        """Add the max steps, the outer sum and the final step; return the order."""
        ir = self.ir
        masks = [self.build(f) for f in ir.factors if f.kind == "mask"]
        a_order: ActionOrder
        if "elimination_order" in self.enabled:
            a_order = action_order or ir.actions
            self.decisions.append(
                rules.Decision(
                    "elimination_order",
                    "applied",
                    "actions maxed out one at a time: "
                    + " -> ".join(_group_label(a) for a in a_order),
                )
            )
        else:
            a_order = rules.joint_action_groups(ir)
            self.decisions.append(
                rules.Decision(
                    "elimination_order",
                    "disabled",
                    "one reduction over all actions jointly"
                    + (
                        " (continuous first, then discrete)"
                        if ir.eliminate_first
                        else ""
                    ),
                )
            )
        ss_done: list[str] = []
        ss_refused: list[str] = []
        for group in a_order:
            # a kept action (`BellmanIR.keep`) stays an axis of the output
            acts = tuple(
                a
                for a in ((group,) if isinstance(group, str) else group)
                if a not in ir.keep
            )
            if not acts:
                continue
            used_t = [t for t in terms if set(acts) & set(self.axes_of(t))]
            used_m = [m for m in masks if set(acts) & set(self.axes_of(m))]
            sel = None
            if len(acts) == 1:
                for t in used_t:
                    f = self.by_factor.get(t)
                    if f is None or f.select is None:
                        continue
                    ok, why = rules.stay_switch_legal(ir=ir, factor=f, action=acts[0])
                    if ok and "stay_switch_split" in self.enabled:
                        sel = f
                        ss_done.append(why)
                        break
                    if why != "not this action":
                        ss_refused.append(
                            f"{t} over {acts[0]}: {why if not ok else 'disabled'}"
                        )
            if sel is not None:
                sid = self.stay_switch_step(
                    factor=sel, action=acts[0], used=used_t + used_m
                )
            else:
                u = self.union(used_t + used_m)
                note = ""
                if len(used_t) == _PRODUCT_TERMS and not used_m:
                    pa, pb = set(self.axes_of(used_t[0])), set(self.axes_of(used_t[1]))
                    if (pa - pb - set(acts)) and (pb - pa - set(acts)):
                        note = f"max-plus product over {acts[0]}"
                sid = self.add(
                    Step(
                        id=self.new_id(),
                        kind="max",
                        inputs=tuple(used_t + used_m),
                        axes=tuple(a for a in u if a not in acts),
                        reduces=acts,
                        work=ir.size(u),
                        note=note,
                    )
                )
            terms = [t for t in terms if t not in used_t] + [sid]
            masks = [m for m in masks if m not in used_m]
        self.decisions.append(
            _stay_switch_decision(
                ir=ir, enabled=self.enabled, done=ss_done, refused=ss_refused
            )
        )
        if ir.outer and not set(ir.outer) <= set(ir.keep):
            # current shocks are realised before the choice: sum them outside the
            # actions (unless the output keeps their rows)
            ow = [self.build(f) for f in ir.factors if f.kind == "outer_weight"]
            sid = self.add(
                Step(
                    id=self.new_id(),
                    kind="outer_sum",
                    inputs=tuple(terms + masks + ow),
                    axes=ir.value_axes,
                    reduces=ir.outer,
                    work=ir.size(ir.value_axes + ir.outer),
                    note="sum over the current shocks' rows, outside the actions",
                    detail=OuterSum(weight=ow[0], parts=tuple(terms + masks)),
                )
            )
            terms, masks = [sid], []
        self.add(
            Step(
                id="V",
                kind="final",
                inputs=tuple(terms + masks),
                axes=ir.output_axes,
                work=ir.size(ir.output_axes),
            )
        )
        return a_order

    def stay_switch_step(
        self, *, factor: Factor, action: VarName, used: list[StepId]
    ) -> StepId:
        """Add the stay/switch split of the max over `action` on `factor`."""
        ir = self.ir
        select = factor.select
        if select is None:
            msg = f"factor {factor.id} has no stay/switch select"
            raise ValueError(msg)
        state = select.b if action == select.a else select.a
        switch_cost = self.build(
            Factor(
                id=f"{factor.id}.d",
                kind="term",
                source=f"switch cost of {factor.id}",
                scope=tuple(select.value_scope),
                fn=rules.SignedSum(functions=((select.value, select.sign),)),
            )
        )
        values = [t for t in used if t != factor.id]
        ug = ir.order(set(self.union(values or [switch_cost])) | {state})
        out = ir.order((set(ug) - {action}) | set(select.value_scope))
        return self.add(
            Step(
                id=self.new_id(),
                kind="stay_switch",
                inputs=(*values, switch_cost),
                axes=out,
                reduces=(action,),
                work=ir.size(ug) + ir.size(out),
                note=f"stay/switch on {factor.id}: {', '.join(select.value_scope)} "
                "leaves the inner max",
                detail=StaySwitchParts(
                    values=tuple(values), switch_cost=switch_cost, state=state
                ),
            )
        )

    def lottery_step(self) -> StepId:
        """Add the CE over the joint lottery: every target's nodes, weighted by P_r."""
        ir = self.ir
        if ir.lottery is None:
            msg = "the IR has no lottery"
            raise ValueError(msg)
        blocks: list[
            tuple[tuple[StepId, ...], tuple[StepId, ...], tuple[VarName, ...]]
        ] = []
        ids: list[StepId] = []
        work = 0
        for r, draws in ir.blocks.items():
            tables, p = self.block_inputs(r)
            blocks.append((tuple(tables), p, tuple(draws)))
            ids += [*tables, *p]
            work += ir.size(self.union([*tables, *p]))
        draws = set(ir.draws)
        ce = type(ir.lottery.ce).__name__
        sid = self.add(
            Step(
                id=self.new_id(),
                kind="lottery",
                inputs=tuple(dict.fromkeys(ids)),
                axes=tuple(a for a in self.union(ids) if a not in draws),
                reduces=tuple(sorted(draws)),
                work=work,
                note=f"{ce} of every target's nodes, weighted by P_r (normalized; NaN "
                "unless the P_r are a distribution)",
                detail=LotteryNodes(blocks=tuple(blocks)),
            )
        )
        why = f"{ce}: the transform comes before any sum"
        self.decisions.append(rules.Decision("early_expectation", "refused", why))
        self.decisions.append(rules.Decision("target_mixing", "refused", why))
        return sid

    def koopmans_step(self, terms: list[StepId]) -> StepId:
        """Add W(utility, CE, args): the terms and the continuation meet in W."""
        ir = self.ir
        if ir.aggregator is None:
            msg = "the IR has no aggregator"
            raise ValueError(msg)
        built = {s.id for s in self.steps if s.kind == "build"}
        cont = [t for t in terms if t not in built]
        utility = [t for t in terms if t not in cont]
        args = {
            name: self.build(ir.factor(arg[1])) if arg[0] == "factor" else None
            for name, arg in ir.aggregator.args.items()
        }
        ins = utility + cont + [i for i in args.values() if i is not None]
        u = self.union(ins)
        return self.add(
            Step(
                id=self.new_id(),
                kind="koopmans",
                inputs=tuple(ins),
                axes=u,
                work=ir.size(u),
                note=f"W = {type(ir.aggregator.fn).__name__}(utility, CE)",
                detail=Koopmans(
                    utility=tuple(utility), continuation=cont[0], args=args
                ),
            )
        )


def _group_label(group: ActionGroup) -> str:
    return group if isinstance(group, str) else "+".join(group)


def _stay_switch_decision(
    *,
    ir: BellmanIR,
    enabled: set[rules.RuleName],
    done: list[str],
    refused: list[str],
) -> rules.Decision:
    if not any(f.select is not None for f in ir.factors):
        return rules.Decision(
            "stay_switch_split",
            "refused",
            "no term has a select fact (where(a != l, d, 0))",
        )
    if done:
        return rules.Decision("stay_switch_split", "applied", "; ".join(done))
    if "stay_switch_split" not in enabled:
        return rules.Decision("stay_switch_split", "disabled", "by override")
    return rules.Decision(
        "stay_switch_split", "refused", "; ".join(refused) or "no applicable max"
    )


# --------------------------------------------------------------------------- candidates


def candidate_plans(
    *,
    ir: BellmanIR,
    enabled: set[rules.RuleName],
    decisions: Iterable[rules.Decision],
    force: frozenset[rules.RuleName] = frozenset(),
    action_order: tuple[VarName, ...] | None = None,
    draw_order: tuple[VarName, ...] | None = None,
) -> list[BellmanPlan]:
    """Return every legal elimination order's plan, cheapest work first."""
    decisions = tuple(decisions)
    if action_order is not None or "elimination_order" not in enabled:
        orders: list[tuple[VarName, ...] | None] = [action_order]
    else:
        orders = list(rules.legal_action_orders(ir))
    # target_mixing is a choice: mixing many targets whose regime probabilities depend
    # on different states can make the shared expectation larger than the separate ones
    variants = (
        [enabled, enabled - {"target_mixing"}]
        if "target_mixing" in enabled and "target_mixing" not in force
        else [enabled]
    )
    plans = [
        build_plan(
            ir=ir,
            enabled=en,
            decisions=decisions,
            action_order=o,
            draw_order=draw_order,
        )
        for en in variants
        for o in orders
    ]
    plans.sort(key=lambda p: (p.work, p.peak_bytes()))
    return plans


def auto_schedules(
    *,
    plan: BellmanPlan,
    budget: int,
    store: Iterable[StepId] = (),
    max_loops: int = MAX_LOOPS,
) -> Iterator[Schedule]:
    """Yield memory-driven schedules, from no loops to ever tighter loop nests.

    While the estimated peak exceeds the budget, take the loop that lowers it the most
    (a new innermost loop over any state axis, or a narrower innermost width); among
    the loops that fit, take the one with the fewest iterations. Once a schedule fits,
    keep yielding tighter ones, so admission can move on when XLA needs more memory
    than estimated.
    """
    ir = plan.ir
    store = frozenset(store)

    def iterations(s: Schedule) -> int:
        return math.prod(ir.vars[a].size // w for a, w in s.loops)

    cur = Schedule(store=store)
    yield cur
    while True:
        cands: list[Schedule] = []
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
        here = plan.with_schedule(cur).peak_bytes()
        estimates = [(s, plan.with_schedule(s).peak_bytes()) for s in cands]
        estimates = [(s, e) for s, e in estimates if e < here]
        if not estimates:
            return
        fitting = [(s, e) for s, e in estimates if e <= budget]
        if fitting:
            cur = min(fitting, key=lambda se: (iterations(se[0]), se[1]))[0]
        else:
            cur = min(estimates, key=lambda se: (se[1], iterations(se[0])))[0]
        yield cur


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]
