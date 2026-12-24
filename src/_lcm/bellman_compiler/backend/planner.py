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
import math
from collections.abc import Iterator
from dataclasses import dataclass, field

from dags import get_free_arguments

from _lcm.bellman_compiler import rules
from _lcm.bellman_compiler.ir.graph import BellmanIR, Factor, FactorId, VarName
from _lcm.bellman_compiler.ir.steps import (
    Combination,
    Koopmans,
    LotteryNodes,
    Mixing,
    OuterSum,
    Schedule,
    StaySwitchParts,
    Step,
    StepDetail,
    StepId,
    StepKind,
)
from _lcm.bellman_compiler.primitives import PRIMITIVES
from _lcm.bellman_compiler.primitives.registry import infer
from _lcm.bellman_compiler.rules.plan import (
    early_expectation,
    elimination_order,
    stay_switch,
    target_mixing,
)
from _lcm.bellman_compiler.rules.plan.elimination_order import ActionOrder
from _lcm.utils.containers import unique_in_order
from lcm.typing import ParameterName, RegimeName

# Most loops a memory-driven schedule nests (`auto_schedules`).
MAX_LOOPS = 3

# A split read sums a coordinate table and the value it reads.
_SPLIT_READ_INPUTS = 2

# A max over two terms that each carry an axis the other lacks is a product.
_PRODUCT_TERMS = 2


# The draw order and the action order a plan was built with.
type PlanOrder = tuple[tuple[VarName, ...], ActionOrder]


@dataclass(frozen=True, kw_only=True)
class BellmanPlan:
    """A regime's elimination plan, its rule decisions and its schedule."""

    ir: BellmanIR
    steps: tuple[Step, ...]
    decisions: tuple[rules.Decision, ...]
    order: PlanOrder
    schedule: Schedule = field(default_factory=Schedule)
    dropped: tuple[str, ...] = ()
    """Rules admission dropped to fit the plan."""

    admission: str = ""
    """How admission fitted the plan, for the log."""

    chunk_workspace: frozendict[StepId, int] = frozendict()
    """Each chunked build's workspace in bytes, as the code generator measured it
    (`codegen.attach_chunk_workspace`); a step without one is estimated."""

    def with_schedule(self, schedule: Schedule) -> BellmanPlan:
        """Return the plan under another schedule."""
        return dataclasses.replace(self, schedule=schedule, dropped=(), admission="")

    @property
    def work(self) -> int:
        """Return the plan's work per period."""
        return sum(s.work for s in self.steps)

    def table_bytes(self, step: Step) -> int:
        """Return the bytes of a step's table, by its primitive's rule."""
        return PRIMITIVES[step.kind].table_bytes(ir=self.ir, step=step)

    def placement(self) -> frozendict[StepId, int]:
        """Return every step's loop depth: 0 = outside every loop."""
        by_id = {s.id: s for s in self.steps}
        forced = set(self.schedule.store)
        # ancestors of forced steps are forced too
        stack = list(forced)  # noqa: MOR006 - worklist of a closure; the result is a set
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
        return frozendict(depth)

    def run_order(self) -> tuple[Step, ...]:
        """Return the steps in the order the emitted code runs them."""
        depth = self.placement()
        return tuple(sorted(self.steps, key=lambda s: depth[s.id]))  # stable

    def temp_bytes(
        self, *, step: Step, depth: int, place: frozendict[StepId, int] | None = None
    ) -> int:
        """Return the bytes a step needs while it runs, beyond its inputs and output.

        The whole step's need is its primitive's rule (`primitives/`), modelled on what
        the rule's evaluation and `tables` materialize; inside a loop it scales to one
        block, plus the block slice of every input stored outside the loop.
        """
        by_id = {s.id: s for s in self.steps}
        b = PRIMITIVES[step.kind].temp_bytes(
            ir=self.ir,
            step=step,
            inputs=tuple(by_id[i] for i in step.inputs if i in by_id),
            workspace=self.chunk_workspace.get(step.id),
        )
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


# ------------------------------------------------------------------------- elimination


def build_plan(
    *,
    ir: BellmanIR,
    enabled: frozenset[rules.RuleName],
    decisions: tuple[rules.Decision, ...],
    action_order: tuple[VarName, ...] | None = None,
    draw_order: tuple[VarName, ...] | None = None,
) -> BellmanPlan:
    """Return the plan that eliminates the IR's variables in the given orders."""
    planning = _Planning(
        ir=ir, enabled=enabled, by_factor=frozendict({f.id: f for f in ir.factors})
    )
    order = draw_order or ()
    built = _Built(decisions=decisions)
    if early_expectation.refusal(ir):
        # a nonlinear certainty equivalent: no draw is summed before its transform,
        # so every target's nodes meet in one lottery step (no early sums, no mixing)
        built, lottery = _lottery_step(planning=planning, built=built)
        terms: tuple[StepId, ...] = (lottery,)
    else:
        built, terms = _expectation_steps(
            planning=planning, built=built, draw_order=order
        )
    built, utility = _builds(
        planning=planning,
        built=built,
        factors=tuple(f for f in ir.factors if f.kind == "term"),
    )
    terms = (*terms, *utility)
    if ir.aggregator is not None:
        built, koopmans = _koopmans_step(planning=planning, built=built, terms=terms)
        terms = (koopmans,)
    built, a_order = _action_steps(
        planning=planning, built=built, terms=terms, action_order=action_order
    )
    return BellmanPlan(
        ir=ir,
        steps=built.steps,
        decisions=built.decisions,
        order=(order, a_order),
    )


@dataclass(frozen=True, kw_only=True)
class _Planning:
    """What a plan's elimination reads: the IR, the rules enabled, factors by id."""

    ir: BellmanIR
    enabled: frozenset[rules.RuleName]
    by_factor: frozendict[FactorId, Factor]


@dataclass(frozen=True, kw_only=True)
class _Built:
    """A plan's elimination so far: its steps, notes and decisions.

    Each planning function takes the value built so far and returns it extended.
    """

    steps: tuple[Step, ...] = ()
    next_id: int = 0
    """The number of the next generated step id (`t<n>`)."""

    notes: tuple[str, ...] = ()
    """The draws summed early, for the early_expectation decision."""

    decisions: tuple[rules.Decision, ...] = ()

    def step_of(self, step_id: StepId) -> Step:
        return next(s for s in self.steps if s.id == step_id)

    def axes_of(self, step_id: StepId) -> tuple[VarName, ...]:
        return self.step_of(step_id).axes

    def with_step(self, step: Step) -> _Built:
        return dataclasses.replace(self, steps=(*self.steps, step))

    def with_note(self, note: str) -> _Built:
        return dataclasses.replace(self, notes=(*self.notes, note))

    def with_decisions(self, *decisions: rules.Decision) -> _Built:
        return dataclasses.replace(self, decisions=(*self.decisions, *decisions))


def _union(
    *, planning: _Planning, built: _Built, ids: tuple[StepId, ...]
) -> tuple[VarName, ...]:
    return planning.ir.order(
        frozenset[VarName]().union(*(built.axes_of(i) for i in ids))
    )


def _infer(
    *,
    planning: _Planning,
    built: _Built,
    kind: StepKind,
    inputs: tuple[StepId, ...],
    sid: StepId | None = None,
    reduces: tuple[VarName, ...] = (),
    note: str = "",
    detail: StepDetail | None = None,
) -> tuple[_Built, Step]:
    """Return a step, its axes and work inferred by its primitive's rules.

    A step without an id takes the next generated one, used or not.
    """
    if sid is None:
        sid = f"t{built.next_id}"
        built = dataclasses.replace(built, next_id=built.next_id + 1)
    step = Step(
        id=sid,
        kind=kind,
        inputs=inputs,
        axes=(),
        reduces=reduces,
        note=note,
        detail=detail,
    )
    return built, infer(
        primitives=PRIMITIVES,
        ir=planning.ir,
        step=step,
        inputs=tuple(built.step_of(i) for i in inputs),
    )


def _emit(
    *,
    planning: _Planning,
    built: _Built,
    kind: StepKind,
    inputs: tuple[StepId, ...],
    sid: StepId | None = None,
    reduces: tuple[VarName, ...] = (),
    note: str = "",
    detail: StepDetail | None = None,
) -> tuple[_Built, StepId]:
    """Add a step, its axes and work inferred by its primitive's rules."""
    built, step = _infer(
        planning=planning,
        built=built,
        kind=kind,
        inputs=inputs,
        sid=sid,
        reduces=reduces,
        note=note,
        detail=detail,
    )
    return built.with_step(step), step.id


def _build(
    *, planning: _Planning, built: _Built, factor: Factor
) -> tuple[_Built, StepId]:
    """Add the step that evaluates a factor, once; return its id."""
    if "shared_draws" in planning.enabled:
        # an equal table of another target (shared_draws): build that one, once
        shared = rules.shared_table_id(ir=planning.ir, factor=factor)
        if shared != factor.id:
            return _build(
                planning=planning, built=built, factor=planning.by_factor[shared]
            )
    if not any(s.id == factor.id for s in built.steps):
        built, _ = _emit(
            planning=planning,
            built=built,
            kind="build",
            inputs=(),
            sid=factor.id,
            detail=factor,
        )
    return built, factor.id


def _builds(
    *, planning: _Planning, built: _Built, factors: tuple[Factor, ...]
) -> tuple[_Built, tuple[StepId, ...]]:
    """Add the steps that evaluate the factors, in order; return their ids."""
    ids: list[StepId] = []
    for f in factors:
        built, sid = _build(planning=planning, built=built, factor=f)
        ids.append(sid)
    return built, tuple(ids)


def _block_inputs(
    *, planning: _Planning, built: _Built, target: RegimeName
) -> tuple[_Built, tuple[tuple[StepId, ...], tuple[StepId, ...]]]:
    """Build a target's weights and read, and its regime weights."""
    factors = planning.ir.factors
    built, tables = _builds(
        planning=planning,
        built=built,
        factors=tuple(
            f for f in factors if f.block == target and f.kind in ("weight", "read")
        ),
    )
    built, p = _builds(
        planning=planning,
        built=built,
        factors=tuple(
            f for f in factors if f.block == target and f.kind == "regime_weight"
        ),
    )
    return built, (tables, p)


def _eliminate(
    *,
    planning: _Planning,
    built: _Built,
    tables: tuple[StepId, ...],
    draws: tuple[VarName, ...],
    draw_order: tuple[VarName, ...],
) -> tuple[_Built, StepId]:
    """Sum the draws out of `tables` one at a time (the cheapest next)."""
    ir = planning.ir
    by_factor = planning.by_factor
    todo = list(draws)
    left = [d for d in draw_order if d in todo]
    while todo:
        if left:
            d = left.pop(0)
        else:
            sizes = {
                d: ir.size(
                    tuple(
                        a
                        for a in _union(
                            planning=planning,
                            built=built,
                            ids=tuple(t for t in tables if d in built.axes_of(t)),
                        )
                        if a != d
                    )
                )
                for d in todo
            }
            d = min(todo, key=sizes.__getitem__)
        todo.remove(d)
        # the last sum also multiplies in the tables no draw is left in
        used = tuple(t for t in tables if not todo or d in built.axes_of(t))
        read = [
            t
            for t in used
            if t in by_factor and by_factor[t].interp and d in built.axes_of(t)
        ]
        built, step = _infer(
            planning=planning,
            built=built,
            kind="sum",
            inputs=used,
            reduces=(d,),
            note=(
                "split read: map_coordinates along one axis"
                if read and len(used) == _SPLIT_READ_INPUTS
                else ""
            ),
        )
        sid = step.id
        acts = [a for a in step.axes if a in ir.actions]
        same = next(
            (
                s
                for s in built.steps
                if s.kind == "sum"
                and s.reduces == (d,)
                and set(s.inputs) == set(used)
                and s.axes == step.axes
            ),
            None,
        )
        if same is not None and "shared_draws" in planning.enabled:
            sid = same.id  # the same sum in another target's block: reuse it
        else:
            built = built.with_step(step)
        built = built.with_note(f"{d}" + (f" (keeps {','.join(acts)})" if acts else ""))
        tables = (*(t for t in tables if t not in used), sid)
    if len(tables) != 1:
        msg = f"eliminating the draws left {len(tables)} tables: {tables}"
        raise RuntimeError(msg)
    return built, tables[0]


def _expectation_steps(  # noqa: C901, PLR0912 - one block per target, mixed or separate
    *, planning: _Planning, built: _Built, draw_order: tuple[VarName, ...]
) -> tuple[_Built, tuple[StepId, ...]]:
    """Add the expectation, one block per target regime; return its terms."""
    ir = planning.ir
    enabled = planning.enabled
    early = early_expectation.applies(ir=ir, enabled=enabled)
    groups = target_mixing.groups(ir=ir, enabled=enabled)
    for r in (target for target in ir.target_order if target in groups):
        built, _ = _block_inputs(planning=planning, built=built, target=r)
    block_tables: list[tuple[StepId, tuple[StepId, ...]]] = []
    mixed: dict[StepId, tuple[tuple[StepId, ...], ...]] = {}
    done: set[RegimeName] = set()
    for r in ir.target_order:
        draws = ir.blocks[r]
        if r in done:
            continue
        built, (tables, p) = _block_inputs(planning=planning, built=built, target=r)
        group = groups.get(r)
        if group is not None:
            # target_mixing: collapse each target's own tables (its V' and the
            # weights only it has) over the draws only they carry, weight it by
            # P_target and add; the shared rest of the expectation, linear in V',
            # then runs once
            common, parts = group
            xs: list[tuple[StepId, tuple[StepId, ...]]] = []
            for block, own, only in parts:
                if only:
                    built, sid = _emit(
                        planning=planning,
                        built=built,
                        kind="sum",
                        inputs=own,
                        reduces=only,
                        note=f"{block}'s own tables, before the targets are mixed",
                    )
                    built = built.with_note(",".join(only))
                else:
                    sid = own[0]
                built, (_, ps) = _block_inputs(
                    planning=planning, built=built, target=block
                )
                xs.append((sid, ps))
            ids = tuple(i for x, ps in xs for i in (x, *ps))
            built, mid = _emit(
                planning=planning,
                built=built,
                kind="mix",
                inputs=ids,
                note="sum_r P_r x_r over targets with the same draws",
                detail=Mixing(parts=tuple(xs)),
            )
            rest = tuple(
                d
                for d in draws
                if d in _union(planning=planning, built=built, ids=(mid, *common))
            )
            if rest:
                built, e = _eliminate(
                    planning=planning,
                    built=built,
                    tables=(mid, *common),
                    draws=rest,
                    draw_order=draw_order,
                )
            else:
                e = mid
            mixed[e] = tuple(ps for _, ps in xs)
            block_tables.append((e, tuple(i for _, ps in xs for i in ps)))
            done.update(block for block, _, _ in parts)
            continue
        if not draws:
            e = tables[-1]
        elif early:
            built, e = _eliminate(
                planning=planning,
                built=built,
                tables=tables,
                draws=draws,
                draw_order=draw_order,
            )
        else:
            built, e = _emit(
                planning=planning,
                built=built,
                kind="sum",
                inputs=tables,
                reduces=draws,
                note="all draws of the block in one contraction",
            )
        block_tables.append((e, p))
    built = built.with_decisions(target_mixing.decide(groups))
    if not ir.blocks:
        return built, ()
    built = built.with_decisions(
        early_expectation.decide(early=early, notes=built.notes)
    )
    built, disc = _builds(
        planning=planning,
        built=built,
        factors=tuple(f for f in ir.factors if f.kind == "discount"),
    )
    flat = (*(i for e, ps in block_tables for i in (e, *ps)), *disc)
    built, combined = _emit(
        planning=planning,
        built=built,
        kind="combine",
        inputs=flat,
        note="beta * sum_r P_r E_r / sum_r P_r, finalized (support-tracked)",
        detail=Combination(
            blocks=tuple(block_tables),
            discount=disc,
            mixed=frozendict(mixed),
        ),
    )
    return built, (combined,)


def _action_steps(
    *,
    planning: _Planning,
    built: _Built,
    terms: tuple[StepId, ...],
    action_order: tuple[VarName, ...] | None,
) -> tuple[_Built, ActionOrder]:
    """Add the max steps, the outer sum and the final step; return the order."""
    ir = planning.ir
    enabled = planning.enabled
    built, masks = _builds(
        planning=planning,
        built=built,
        factors=tuple(f for f in ir.factors if f.kind == "mask"),
    )
    a_order, decision = elimination_order.choose(
        ir=ir, enabled=enabled, action_order=action_order
    )
    built = built.with_decisions(decision)
    ss_applied: list[stay_switch.SwitchMatch] = []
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
        used_t = tuple(t for t in terms if set(acts) & set(built.axes_of(t)))
        used_m = tuple(m for m in masks if set(acts) & set(built.axes_of(m)))
        sel = None
        if len(acts) == 1:
            site = stay_switch.Site(
                action=acts[0],
                terms=tuple((t, planning.by_factor.get(t)) for t in used_t),
            )
            offered, refused = stay_switch.alternatives(
                ir=ir, site=site, enabled=enabled
            )
            ss_refused += refused
            if offered:
                # always profitable: the rule offers its rewrite alone
                sel = offered[0].factor
                ss_applied.append(offered[0])
        if sel is not None:
            built, sid = _stay_switch_step(
                planning=planning,
                built=built,
                factor=sel,
                action=acts[0],
                used=used_t + used_m,
            )
        else:
            note = ""
            if len(used_t) == _PRODUCT_TERMS and not used_m:
                pa = set(built.axes_of(used_t[0]))
                pb = set(built.axes_of(used_t[1]))
                if (pa - pb - set(acts)) and (pb - pa - set(acts)):
                    note = f"max-plus product over {acts[0]}"
            built, sid = _emit(
                planning=planning,
                built=built,
                kind="max",
                inputs=used_t + used_m,
                reduces=acts,
                note=note,
            )
        terms = (*(t for t in terms if t not in used_t), sid)
        masks = tuple(m for m in masks if m not in used_m)
    built = built.with_decisions(
        stay_switch.decide(
            ir=ir,
            enabled=enabled,
            applied=tuple(ss_applied),
            refused=tuple(ss_refused),
        )
    )
    if ir.outer and not set(ir.outer) <= set(ir.keep):
        # current shocks are realised before the choice: sum them outside the
        # actions (unless the output keeps their rows)
        built, ow = _builds(
            planning=planning,
            built=built,
            factors=tuple(f for f in ir.factors if f.kind == "outer_weight"),
        )
        built, sid = _emit(
            planning=planning,
            built=built,
            kind="outer_sum",
            inputs=terms + masks + ow,
            reduces=ir.outer,
            note="sum over the current shocks' rows, outside the actions",
            detail=OuterSum(weight=ow[0], parts=terms + masks),
        )
        terms, masks = (sid,), ()
    built, _ = _emit(
        planning=planning, built=built, kind="final", inputs=terms + masks, sid="V"
    )
    return built, a_order


def _stay_switch_step(
    *,
    planning: _Planning,
    built: _Built,
    factor: Factor,
    action: VarName,
    used: tuple[StepId, ...],
) -> tuple[_Built, StepId]:
    """Add the stay/switch split of the max over `action` on `factor`."""
    select = factor.select
    if select is None:
        msg = f"factor {factor.id} has no stay/switch select"
        raise ValueError(msg)
    state = select.b if action == select.a else select.a
    built, switch_cost = _build(
        planning=planning,
        built=built,
        factor=Factor(
            id=f"{factor.id}.d",
            kind="term",
            source=f"switch cost of {factor.id}",
            scope=tuple(select.value_scope),
            fn=rules.SignedSum(functions=((select.value, select.sign),)),
        ),
    )
    values = tuple(t for t in used if t != factor.id)
    return _emit(
        planning=planning,
        built=built,
        kind="stay_switch",
        inputs=(*values, switch_cost),
        reduces=(action,),
        note=f"stay/switch on {factor.id}: {', '.join(select.value_scope)} "
        "leaves the inner max",
        detail=StaySwitchParts(values=values, switch_cost=switch_cost, state=state),
    )


def _lottery_step(*, planning: _Planning, built: _Built) -> tuple[_Built, StepId]:
    """Add the CE over the joint lottery: every target's nodes, weighted by P_r."""
    ir = planning.ir
    if ir.lottery is None:
        msg = "the IR has no lottery"
        raise ValueError(msg)
    blocks: list[
        tuple[tuple[StepId, ...], tuple[StepId, ...], tuple[VarName, ...]]
    ] = []
    ids: list[StepId] = []
    for r in ir.target_order:
        draws = ir.blocks[r]
        built, (tables, p) = _block_inputs(planning=planning, built=built, target=r)
        blocks.append((tuple(tables), p, tuple(draws)))
        ids += [*tables, *p]
    ce = type(ir.lottery.ce).__name__
    built, sid = _emit(
        planning=planning,
        built=built,
        kind="lottery",
        inputs=unique_in_order(tuple(ids)),
        reduces=ir.order(ir.draws),
        note=f"{ce} of every target's nodes, weighted by P_r (normalized; NaN "
        "unless the P_r are a distribution)",
        detail=LotteryNodes(blocks=tuple(blocks)),
    )
    why = early_expectation.refusal(ir)
    built = built.with_decisions(
        *(
            rules.Decision(name, "refused", why)
            for name in (early_expectation.NAME, target_mixing.NAME)
        )
    )
    return built, sid


def _koopmans_step(
    *, planning: _Planning, built: _Built, terms: tuple[StepId, ...]
) -> tuple[_Built, StepId]:
    """Add W(utility, CE, args): the terms and the continuation meet in W."""
    ir = planning.ir
    if ir.aggregator is None:
        msg = "the IR has no aggregator"
        raise ValueError(msg)
    made = {s.id for s in built.steps if s.kind == "build"}
    cont = [t for t in terms if t not in made]
    utility = [t for t in terms if t not in cont]
    args: dict[ParameterName, StepId | None] = {}
    ins = utility + cont
    for name in get_free_arguments(ir.aggregator.fn, return_immutables=True):
        if name in ir.aggregator.args:
            arg = ir.aggregator.args[name]
            step = None
            if arg[0] == "factor":
                built, step = _build(
                    planning=planning, built=built, factor=ir.factor(arg[1])
                )
            args[name] = step
            if step is not None:
                ins.append(step)
    return _emit(
        planning=planning,
        built=built,
        kind="koopmans",
        inputs=tuple(ins),
        note=f"W = {type(ir.aggregator.fn).__name__}(utility, CE)",
        detail=Koopmans(
            utility=tuple(utility), continuation=cont[0], args=frozendict(args)
        ),
    )


# --------------------------------------------------------------------------- candidates


def candidate_plans(
    *,
    ir: BellmanIR,
    enabled: frozenset[rules.RuleName],
    decisions: tuple[rules.Decision, ...],
    force: frozenset[rules.RuleName] = frozenset(),
    action_order: tuple[VarName, ...] | None = None,
    draw_order: tuple[VarName, ...] | None = None,
) -> tuple[BellmanPlan, ...]:
    """Return every legal elimination order's plan, cheapest work first."""
    # the plan rules that offer more than one plan: the search builds each
    orders = elimination_order.alternatives(
        ir=ir, enabled=enabled, action_order=action_order
    )
    variants = target_mixing.alternatives(enabled=enabled, force=force)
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
    return tuple(sorted(plans, key=lambda p: (p.work, p.peak_bytes())))


def auto_schedules(
    *,
    plan: BellmanPlan,
    budget: int,
    store: tuple[StepId, ...] = (),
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
    store_ids = frozenset(store)

    def iterations(s: Schedule) -> int:
        return math.prod(ir.vars[a].size // w for a, w in s.loops)

    cur = Schedule(store=store_ids)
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
                    Schedule(loops=(*cur.loops, (a, w)), store=store_ids)
                    for w in _divisors(n)
                    if w < n
                ]
        if cur.loops:
            a, w = cur.loops[-1]
            cands += [
                Schedule(loops=(*cur.loops[:-1], (a, v)), store=store_ids)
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


def _divisors(n: int) -> tuple[int, ...]:
    return tuple(d for d in range(1, n + 1) if n % d == 0)
