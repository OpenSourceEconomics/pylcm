"""Code generation: a plan and its schedule become one JAX function.

The emitted function is an ordinary closure over the plan that calls `jnp`/`lax` and the
user's functions; JAX traces it and XLA compiles it. The compiler never writes jaxprs.

- a factor no rule touched runs the user's function, mapped over exactly its scope with
  `vmap`; a split function runs the piece of its traced body;
- the elimination steps are array operations on named axes (`tables.py`);
- there is no outer loop over the state space: loops come from the schedule. A loop
  over a state axis encloses exactly the steps that read that axis (`lax.map` over
  blocks, results concatenated); everything else runs once, outside. A max step can
  stream over the action it reduces (`lax.fori_loop` with a running max).
"""

import contextlib
import functools
import math
from collections.abc import Iterable, Mapping

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from _lcm.bellman_compiler import params
from _lcm.bellman_compiler import tables as tb
from _lcm.bellman_compiler.frontend import ModelContext
from _lcm.bellman_compiler.ir import FactorFunction, Period, VarName
from _lcm.bellman_compiler.params import FlatParamsView
from _lcm.bellman_compiler.planner import (
    EVAL_CHUNK,
    BellmanPlan,
    Combination,
    Koopmans,
    LotteryNodes,
    Mixing,
    OuterSum,
    Schedule,
    StaySwitchParts,
    Step,
    StepId,
)
from _lcm.typing import ArgumentTree
from lcm.typing import (
    FloatND,
    ParameterName,
    ReferenceName,
    RegimeName,
    ScalarInt,
    ValueND,
)

type EnvTable = tb.Table | tb.ETable | tb.Weight
"""What a step leaves behind: a table, an expectation table or weights."""

type Env = dict[StepId, EnvTable]

type Grids = Mapping[VarName, ValueND]

type Blocks = Mapping[VarName, tuple[ScalarInt | int, int]]
"""The loop blocks a step runs in: per looped axis its start and width."""

type ValueInputs = Mapping[RegimeName, FloatND]
"""Each target's next-period value, over its states."""

type ProgramArguments = dict[ReferenceName, ArgumentTree]
"""A program's inputs, laid out like GridSearch's CoreProgram arguments."""

type Actions = dict[VarName, ValueND]


_NOISE = "taste_shock_noise~"
"""An agent's noise row, mapped beside its states."""

_SHOCK = "current_shock~"
"""The prefix of an agent's realised current shocks."""


def _evaluate(
    *, fn: FactorFunction, scope: tuple[VarName, ...], grids: Grids, period: Period
) -> ValueND:
    """Return `fn` at every point of the product of `scope`'s grids.

    Up to `EVAL_CHUNK` points: one vmap over a meshgrid. Beyond it, blocks of
    `EVAL_CHUNK` points in a `lax.map`, each point's inputs read from the grids at its
    unravelled flat index: no meshgrid of the inputs and no full-size intermediate of
    `fn`'s body is materialized, only the output (which the planner charges).
    """
    if not scope:
        return jnp.asarray(fn(values={}, period=period))
    f = jax.vmap(
        lambda *xs: jnp.asarray(
            fn(values=dict(zip(scope, xs, strict=True)), period=period)
        )
    )
    sizes = tuple(int(grids[v].shape[0]) for v in scope)
    n = math.prod(sizes)
    if n <= EVAL_CHUNK:
        mesh = jnp.meshgrid(*[grids[v] for v in scope], indexing="ij")
        out = f(*[m.ravel() for m in mesh])
        return out.reshape(sizes + out.shape[1:])
    n_blocks = -(-n // EVAL_CHUNK)

    def block(b: ScalarInt) -> ValueND:
        ids = jnp.minimum(b * EVAL_CHUNK + jnp.arange(EVAL_CHUNK), n - 1)
        idx = jnp.unravel_index(ids, sizes)
        return f(*[jnp.asarray(grids[v])[i] for v, i in zip(scope, idx, strict=True)])

    out = jax.lax.map(block, jnp.arange(n_blocks, dtype=jnp.int32))
    out = out.reshape((n_blocks * EVAL_CHUNK, *out.shape[2:]))[:n]
    return out.reshape(sizes + out.shape[1:])


def _slice(*, arr: ValueND, axes: tuple[VarName, ...], blocks: Blocks) -> ValueND:
    for a, (start, width) in blocks.items():
        if a in axes:
            arr = jax.lax.dynamic_slice_in_dim(arr, start, width, axis=axes.index(a))
    return arr


def _slice_obj(*, obj: EnvTable, blocks: Blocks) -> EnvTable:
    def cut(*, arr: ValueND, axes: tuple[VarName, ...]) -> ValueND:
        return _slice(arr=arr, axes=axes, blocks=blocks)

    if isinstance(obj, tb.Table):
        return tb.Table(
            None if obj.value is None else cut(arr=obj.value, axes=obj.axes),
            obj.axes,
            None if obj.feas is None else cut(arr=obj.feas, axes=obj.axes),
        )
    if isinstance(obj, tb.ETable):
        return tb.ETable(
            cut(arr=obj.val, axes=obj.axes),
            obj.axes,
            cut(arr=obj.ninf, axes=obj.axes),
            cut(arr=obj.pinf, axes=obj.axes),
            cut(arr=obj.nan, axes=obj.axes),
        )
    if obj.coord is not None:
        return tb.Weight(
            w=None,
            axes=obj.axes,
            interp=True,
            coord=cut(arr=obj.coord, axes=obj.axes[:-1]),
            pinned=obj.pinned,
            n=obj.n,
        )
    return tb.Weight(
        w=cut(arr=obj.dense(), axes=obj.axes),
        axes=obj.axes,
        interp=obj.interp,
        signed=obj.signed,
    )


def _table(obj: EnvTable) -> tb.Table:
    if not isinstance(obj, tb.Table):
        msg = f"expected a table, got {type(obj).__name__}"
        raise TypeError(msg)
    return obj


def _etable(obj: EnvTable) -> tb.ETable:
    if not isinstance(obj, tb.ETable):
        msg = f"expected an expectation table, got {type(obj).__name__}"
        raise TypeError(msg)
    return obj


def _weight(obj: EnvTable) -> tb.Weight:
    if not isinstance(obj, tb.Weight):
        msg = f"expected weights, got {type(obj).__name__}"
        raise TypeError(msg)
    return obj


def _value(t: tb.Table) -> ValueND:
    if t.value is None:
        msg = f"the table over {t.axes} is a pure mask"
        raise ValueError(msg)
    return t.value


class Program:
    """A plan's regime and period group as one function of the program inputs.

    Called with GridSearch's CoreProgram inputs, it returns V over the states. With
    `decide`, `decide_at` returns the actions that attain V instead: every max step
    keeps its argmax, and the actions are read back from the outermost max inwards.
    The state grids are then one agent's states (length 1 each).
    """

    def __init__(self, *, plan: BellmanPlan, decide: bool = False) -> None:
        if decide:
            # one agent at a time: no loops (they only block the same arithmetic)
            plan = plan.with_schedule(Schedule())
        self.plan = plan
        self.ir = plan.ir
        self.decide = decide
        self.order = tuple(self.ir.vars)
        self.schedule = plan.schedule
        # actions reduced by a smoothed max (taste shocks): drawn in a decision
        self.drawn = tuple(
            a for a in self.ir.actions if self.ir.semiring_of(a).name != "max"
        )
        self.depth = plan.placement()
        self.consumers: dict[StepId, list[StepId]] = {}
        for s in plan.steps:
            for i in s.inputs:
                self.consumers.setdefault(i, []).append(s.id)
        # numpy, made jax arrays at each call: an array made while some caller traces
        # (the first call may run inside one) belongs to that trace, and a later trace
        # reusing this program would take it as an input JAX does not account for
        self.full_grids = {v: np.asarray(var.values) for v, var in self.ir.vars.items()}
        self.argmaxes: dict[StepId, tb.ArgmaxTables] = {}

    def __call__(
        self,
        *,
        period: Period,
        age: ValueND | None,
        next_regime_to_V_arr: ValueInputs,
        flat_params: FlatParamsView,
        taste_shock_noise: FloatND | None = None,
        **grids: ValueND,
    ) -> FloatND:
        """Return V over the regime's states.

        `age` and `taste_shock_noise` are accepted for the CoreProgram layout;
        functions read the age as `ages[period]`.
        """
        del age, taste_shock_noise
        env = self._run_all(
            period=period,
            next_regime_to_V_arr=next_regime_to_V_arr,
            flat_params=flat_params,
            grids=self._grids(grids),
        )
        return _value(_table(env["V"]))

    def decide_at(
        self,
        *,
        period: Period,
        next_regime_to_V_arr: ValueInputs,
        flat_params: FlatParamsView,
        taste_shock_noise: FloatND | None,
        grids: Grids,
    ) -> tuple[Actions, FloatND]:
        """Return the actions attaining V at one agent's states, and that V."""
        g = self._grids(grids)
        for a in self.ir.outer:  # the realised shocks: one row (see `params.realised`)
            g[a] = jnp.zeros((1,), dtype=g[a].dtype)
        self.argmaxes = {}
        env = self._run_all(
            period=period,
            next_regime_to_V_arr=next_regime_to_V_arr,
            flat_params=flat_params,
            grids=g,
        )
        if self.drawn:
            chosen, value = self._draw_discrete(
                table=_table(env["V"]), grids=g, noise=taste_shock_noise
            )
            return self._backtrack(grids=g, chosen=chosen), value
        v = _value(_table(env["V"]))
        return self._backtrack(grids=g, chosen={}), (
            v.reshape(()) if v.size == 1 else v
        )

    def _grids(self, grids: Grids) -> dict[VarName, ValueND]:
        return {
            **{v: jnp.asarray(x) for v, x in self.full_grids.items()},
            **{k: jnp.asarray(grids[k]) for k in self.ir.states + self.ir.actions},
        }

    def _run_all(
        self,
        *,
        period: Period,
        next_regime_to_V_arr: ValueInputs,
        flat_params: FlatParamsView,
        grids: Grids,
    ) -> Env:
        with params.runtime(flat_params):
            return self._run(
                level=0,
                steps=list(self.plan.steps),
                env={},
                grids=grids,
                blocks={},
                period=period,
                v_next=next_regime_to_V_arr,
            )

    def _at_agent(
        self,
        *,
        arr: ValueND,
        axes: tuple[VarName, ...],
        grids: Grids,
        interpolate: bool,
    ) -> ValueND:
        """Return an array indexed by current states, at one agent's states.

        On the solve's grid a plain current-state axis is the state's own grid. An
        agent's state is a node for discrete states and for processes (a table's
        rows: the node itself) but may lie between nodes for a continuous state read
        by an identity law: there V' is interpolated linearly, as on the grid.
        """
        ir = self.ir
        for i, a in enumerate(axes):
            if a not in ir.states:
                continue
            nodes, x = jnp.asarray(self.full_grids[a]), jnp.asarray(grids[a])
            if ir.vars[a].discrete or not interpolate:
                k = jnp.argmin(jnp.abs(nodes[:, None] - x[None, :]), axis=0)
                arr = jnp.take(arr, k, axis=i)
                continue
            lo = jnp.clip(
                jnp.searchsorted(nodes, x, side="right") - 1, 0, nodes.size - 2
            )
            u = (x - nodes[lo]) / (nodes[lo + 1] - nodes[lo])
            a_lo, a_hi = jnp.take(arr, lo, axis=i), jnp.take(arr, lo + 1, axis=i)
            shape = [1] * arr.ndim
            shape[i] = -1
            u = u.reshape(shape)
            arr = jnp.where(
                u == 0, a_lo, jnp.where(u == 1, a_hi, (1 - u) * a_lo + u * a_hi)
            )
        return arr

    def _run_step(  # noqa: C901, PLR0911, PLR0912 - one branch per step kind
        self,
        *,
        step: Step,
        env: Env,
        grids: Grids,
        blocks: Blocks,
        period: Period,
        v_next: ValueInputs,
    ) -> EnvTable:
        s, ir, order = step, self.ir, self.order
        if s.factor is not None:
            return self._build(
                step=s, grids=grids, blocks=blocks, period=period, v_next=v_next
            )
        ins = [env[i] for i in s.inputs]
        detail = s.detail
        if s.kind == "sum":
            ws = [x for x in ins if isinstance(x, tb.Weight)]
            ets = [x for x in ins if isinstance(x, tb.ETable)]
            out_axes = tuple(
                a for a in tb.union(*(t.axes for t in ins), order=order) if a in s.axes
            )
            if not ets:  # a draw summed out of weights only (before V' is read)
                return tb.mix_weights(weights=ws, out_axes=out_axes)
            (x,) = ets
            return tb.contract(weights=ws, x=x, out_axes=out_axes)
        if isinstance(detail, Mixing):
            return self._mix(detail=detail, env=env)
        if isinstance(detail, Combination):
            return self._combine(detail=detail, env=env)
        if isinstance(detail, LotteryNodes):
            return self._lottery(step=s, detail=detail, env=env)
        if isinstance(detail, Koopmans):
            return self._koopmans(step=s, detail=detail, env=env)
        if isinstance(detail, StaySwitchParts):
            return self._stay_switch(step=s, detail=detail, env=env, grids=grids)
        if isinstance(detail, OuterSum):
            return self._outer_sum(step=s, detail=detail, env=env)
        tables = [_table(x) for x in ins]
        if s.kind == "max":
            semiring = ir.semiring_of(s.reduces[0])
            if self.schedule.stream and self.schedule.stream[0] == s.id:
                return self._streamed_max(
                    step=s, tables=tables, width=self.schedule.stream[1]
                )
            t = tb.add(tables=tables, order=order)
            if self.decide and semiring.name != "max":
                # taste shocks: the discrete choice is a draw over the conditional
                # values, so keep the discrete axes (see `_draw_discrete`)
                return t
            if self.decide:
                self.argmaxes[s.id] = tb.argmax(t=t, axes_out=s.axes)
            return tb.reduce(t=t, axes_out=s.axes, semiring=semiring)
        if s.kind == "final":
            t = (
                tb.add(tables=tables, order=order)
                if tables
                else tb.Table(jnp.zeros(()), ())
            )
            if self.decide and self.drawn:
                return t  # the conditional values over the discrete actions
            shape = tuple(grids[a].shape[0] for a in ir.states)
            return tb.Table(
                jnp.broadcast_to(
                    tb.expand(x=tb.masked(t), axes=t.axes, target=ir.states), shape
                ),
                ir.states,
            )
        raise NotImplementedError(s.kind)

    def _mix(self, *, detail: Mixing, env: Env) -> tb.ETable:
        # target_mixing: sum_r P_r x_r, each x_r scaled by all its block's weights
        xs = []
        for x_id, p_ids in detail.parts:
            x = _etable(env[x_id])
            for p in p_ids:
                x = tb.scale(x=x, w=_weight(env[p]), order=self.order)
            xs.append(x)
        return tb.esum(xs=xs, order=self.order)

    def _combine(self, *, detail: Combination, env: Env) -> tb.Table:
        order = self.order
        parts: list[tb.ETable] = []
        probs: list[tb.Weight] = []
        prescaled: list[int] = []
        for e_id, p_ids in detail.blocks:
            e = _etable(env[e_id])
            if e_id in detail.mixed:
                # already P-weighted; a NaN from a zero-mass draw counts only where
                # some mixed target has positive probability, as in separate blocks
                ws = [_weight(env[ps[0]]) for ps in detail.mixed[e_id]]
                parts.append(tb.mask_nan(x=e, probs=ws, order=order))
                probs.extend(ws)
                prescaled.append(len(ws))
                continue
            for p in p_ids[1:]:
                e = tb.scale(x=e, w=_weight(env[p]), order=order)
            parts.append(e)
            probs.append(_weight(env[p_ids[0]]))
            prescaled.append(0)
        mix = tb.regime_mixture(
            parts=parts, probs=probs, order=order, prescaled=prescaled
        )
        for d in detail.discount:
            w = _weight(env[d])
            axes = tb.union(mix.axes, w.axes, order=order)
            mix = tb.Table(
                tb.expand(x=_value(mix), axes=mix.axes, target=axes)
                * tb.expand(x=w.dense(), axes=w.axes, target=axes),
                axes,
                None,
            )
        return mix

    def _lottery(self, *, step: Step, detail: LotteryNodes, env: Env) -> tb.Table:
        lottery = self.ir.lottery
        if lottery is None:
            msg = "a lottery step needs the IR's lottery"
            raise ValueError(msg)
        blocks_in: list[tb.LotteryBlock] = []
        for tables, p_ids, _ in detail.blocks:
            xs = [env[i] for i in tables]
            blocks_in.append(
                (
                    [x for x in xs if isinstance(x, tb.ETable)],
                    [x for x in xs if isinstance(x, tb.Weight)]
                    + [_weight(env[p]) for p in p_ids],
                    _weight(env[p_ids[0]]) if p_ids else None,
                )
            )

        def aggregate(*, values: FloatND, weights: FloatND) -> FloatND:
            ce_params = {
                a: jnp.asarray(params.get(regime=k[0], key=k[1]))
                for a, k in lottery.params.items()
            }
            return lottery.ce.aggregate(
                values=values, weights=weights, params=ce_params
            )

        return tb.lottery(
            blocks=blocks_in, out_axes=step.axes, order=self.order, aggregate=aggregate
        )

    def _koopmans(self, *, step: Step, detail: Koopmans, env: Env) -> tb.Table:
        aggregator = self.ir.aggregator
        if aggregator is None:
            msg = "a koopmans step needs the IR's aggregator"
            raise ValueError(msg)
        u = tb.add(tables=[_table(env[i]) for i in detail.utility], order=self.order)
        ce = _table(env[detail.continuation])
        axes = step.axes
        kw: dict[ParameterName, ValueND] = {}
        for name, (kind, ref) in aggregator.args.items():
            if kind == "param":
                kw[name] = jnp.asarray(params.get(regime=ref[0], key=ref[1]))
            else:
                ref_id = detail.args[name]
                if ref_id is None:
                    msg = f"the aggregator's argument {name} has no table"
                    raise ValueError(msg)
                a = _table(env[ref_id])
                kw[name] = tb.expand(x=_value(a), axes=a.axes, target=axes)
        w = aggregator.fn(
            utility=tb.expand(x=_value(u), axes=u.axes, target=axes),
            CE=tb.expand(x=_value(ce), axes=ce.axes, target=axes),
            **kw,
        )
        inputs = [_table(env[i]) for i in step.inputs]
        shape = jnp.broadcast_shapes(
            jnp.shape(w),
            *(
                tb.expand(x=t.value, axes=t.axes, target=axes).shape
                for t in inputs
                if t.value is not None
            ),
        )
        return tb.Table(jnp.broadcast_to(w, shape), axes, None)

    def _stay_switch(
        self, *, step: Step, detail: StaySwitchParts, env: Env, grids: Grids
    ) -> tb.Table:
        action = step.reduces[0]
        g = tb.add(tables=[_table(env[i]) for i in detail.values], order=self.order)
        d = _table(env[detail.switch_cost])
        grid_a, grid_l = grids[action], grids[detail.state]
        if not self.decide:
            return tb.stay_switch(
                g=g,
                action=action,
                state=detail.state,
                d=d,
                order=self.order,
                grid_a=grid_a,
                grid_l=grid_l,
            )
        out, self.argmaxes[step.id] = tb.stay_switch_with_argmax(
            g=g,
            action=action,
            state=detail.state,
            d=d,
            order=self.order,
            grid_a=grid_a,
            grid_l=grid_l,
        )
        return out

    def _outer_sum(self, *, step: Step, detail: OuterSum, env: Env) -> tb.Table:
        t = tb.add(tables=[_table(env[i]) for i in detail.parts], order=self.order)
        if self.decide:
            # the agent's shocks are realised: one row, nothing to sum
            keep = tuple(a for a in t.axes if a not in step.reduces)
            take = tuple(0 if a in step.reduces else slice(None) for a in t.axes)
            return tb.Table(
                _value(t)[take], keep, None if t.feas is None else t.feas[take]
            )
        v = tb.masked(t)  # infeasible -> -inf
        w = _weight(env[detail.weight])
        axes = tb.union(t.axes, w.axes, order=self.order)
        vv = tb.expand(x=v, axes=t.axes, target=axes)
        ww = tb.expand(x=w.dense(), axes=w.axes, target=axes)
        # a zero-weight row contributes nothing, whatever its value
        terms = jnp.where(ww == 0, 0.0, ww * vv)
        red = tuple(i for i, a in enumerate(axes) if a in step.reduces)
        return tb.Table(
            jnp.sum(terms, axis=red),
            tuple(a for a in axes if a not in step.reduces),
            None,
        )

    def _build(  # noqa: C901, PLR0911, PLR0912 - one branch per factor kind
        self,
        *,
        step: Step,
        grids: Grids,
        blocks: Blocks,
        period: Period,
        v_next: ValueInputs,
    ) -> EnvTable:
        ir = self.ir
        f = step.factor
        if f is None:
            msg = f"step {step.id} builds no factor"
            raise ValueError(msg)
        if f.kind == "read":
            if f.block is None:
                msg = f"read {f.id} has no target"
                raise ValueError(msg)
            arr = _slice(
                arr=jnp.asarray(v_next[f.block]), axes=f.read_axes, blocks=blocks
            )
            if self.decide:
                arr = self._at_agent(
                    arr=arr, axes=f.read_axes, grids=grids, interpolate=True
                )
            if not f.coords:
                return tb.etable(v=arr, axes=f.read_axes)
            # joint read of every interpolated axis, as GridSearch: one map_coordinates
            coords = {
                i: (_evaluate(fn=fn, scope=sc, grids=grids, period=period), sc)
                for i, fn, sc, _, _ in f.coords
            }
            # the axes the read depends on (V''s plain axes and the coordinates'); a
            # declared axis beyond those (all states and actions, with `scopes` off)
            # is broadcast by name downstream
            carried = {a for i, a in enumerate(f.read_axes) if i not in coords}
            carried |= {a for _, sc in coords.values() for a in sc}
            have = tuple(a for a in step.axes if a in carried)
            out = tb.read_linear(
                values=arr,
                axes=f.read_axes,
                coords=coords,
                out_axes=have,
                pinned=[c[0] for c in f.coords if c[3]],
            )
            return tb.etable(v=out, axes=have)
        if f.kind == "weight" and f.table is not None:
            axes = f.full_scope
            table = _slice(arr=jnp.asarray(f.table), axes=axes, blocks=blocks)
            if self.decide:
                table = self._at_agent(
                    arr=table, axes=axes, grids=grids, interpolate=False
                )
            return tb.Weight(w=table, axes=axes)
        if f.fn is None:
            msg = f"factor {f.id} has no function"
            raise ValueError(msg)
        scope = tuple(a for a in step.axes if a != f.out_var)
        val = _evaluate(fn=f.fn, scope=scope, grids=grids, period=period)
        if f.kind == "mask":
            return tb.Table(None, scope, val.astype(bool))
        if f.kind not in ("weight", "regime_weight", "discount", "outer_weight"):
            return tb.Table(val.astype(jnp.result_type(float)), scope)
        if f.out_var is None:
            return tb.Weight(w=val, axes=scope)
        if f.interp:
            return tb.Weight(
                w=None,
                axes=(*scope, f.out_var),
                interp=True,
                coord=val,
                pinned=f.pinned,
                n=ir.vars[f.out_var].size,
            )
        if f.extend is not None and (self.decide or f.extend[2]):
            # beyond the outer nodes, pylcm's linear extension of the
            # continuation: w + d * (w - neighbour) (d = 0 between nodes)
            nb = _evaluate(fn=f.extend[0], scope=scope, grids=grids, period=period)
            dist = _evaluate(fn=f.extend[1], scope=scope, grids=grids, period=period)
            return tb.Weight(
                w=val + jnp.asarray(dist)[..., None] * (val - nb),
                axes=(*scope, f.out_var),
                interp=f.interp,
                signed=True,
            )
        return tb.Weight(w=val, axes=(*scope, f.out_var), interp=f.interp)

    def _run(
        self,
        *,
        level: int,
        steps: list[Step],
        env: Env,
        grids: Grids,
        blocks: Blocks,
        period: Period,
        v_next: ValueInputs,
    ) -> Env:
        ir, depth = self.ir, self.depth

        def run_step(s: Step) -> EnvTable:
            return self._run_step(
                step=s,
                env=env,
                grids=grids,
                blocks=blocks,
                period=period,
                v_next=v_next,
            )

        if level == len(self.schedule.loops):
            for s in steps:
                env[s.id] = run_step(s)
            return env
        axis, width = self.schedule.loops[level]
        outer = [s for s in steps if depth[s.id] == level]
        inner = [s for s in steps if depth[s.id] > level]
        inner_ids = {s.id for s in inner}
        for s in outer:
            if any(i in inner_ids for i in s.inputs):
                msg = f"{s.id} reads a table built inside the loop over {axis}"
                raise ValueError(msg)
            env[s.id] = run_step(s)
        needed = [
            s.id
            for s in inner
            if s.id == "V"
            or any(c not in inner_ids for c in self.consumers.get(s.id, []))
        ]
        out_axes: dict[StepId, tuple[tuple[VarName, ...], bool]] = {}

        def body(b: ScalarInt) -> list[tuple[ValueND, ValueND]]:
            start = b * width
            here = {axis: (start, width)}
            out = self._run(
                level=level + 1,
                steps=inner,
                env={k: _slice_obj(obj=v, blocks=here) for k, v in env.items()},
                grids={
                    **grids,
                    axis: jax.lax.dynamic_slice_in_dim(grids[axis], start, width),
                },
                blocks={**blocks, **here},
                period=period,
                v_next=v_next,
            )
            res = []
            for i in needed:
                tab = _table(out[i])
                out_axes[i] = (tab.axes, tab.feas is not None)
                res.append(
                    (
                        _value(tab),
                        tab.feas if tab.feas is not None else jnp.zeros((), bool),
                    )
                )
            return res

        stacked = jax.lax.map(
            body, jnp.arange(ir.vars[axis].size // width, dtype=jnp.int32)
        )
        for i, (value, feas) in zip(needed, stacked, strict=True):
            axes, has_feas = out_axes[i]
            k = axes.index(axis)
            env[i] = tb.Table(
                _merge(x=value, axis=k),
                axes,
                _merge(x=feas, axis=k) if has_feas else None,
            )
        return env

    def _streamed_max(
        self, *, step: Step, tables: list[tb.Table], width: int
    ) -> tb.Table:
        """Return the max over one action in blocks of `width`, folded as it runs."""
        a = step.reduces[0]
        semiring = self.ir.semiring_of(a)

        def part(b: ScalarInt | int) -> tb.Table:
            here = {a: (b * width, width)}
            blk = [_table(_slice_obj(obj=t, blocks=here)) for t in tables]
            r = tb.reduce(
                t=tb.add(tables=blk, order=self.order),
                axes_out=step.axes,
                semiring=semiring,
            )
            f = r.feas if r.feas is not None else jnp.ones(_value(r).shape, bool)
            return tb.Table(r.value, r.axes, f)

        init = part(0)

        # keyword-only-exempt: library-callback=jax.lax.fori_loop
        def body(
            b: ScalarInt | int, carry: tuple[ValueND, ValueND | None]
        ) -> tuple[ValueND, ValueND | None]:
            acc = tb.combine(
                a=tb.Table(carry[0], init.axes, carry[1]), b=part(b), semiring=semiring
            )
            return _value(acc), acc.feas

        v, f = jax.lax.fori_loop(
            1, self.ir.vars[a].size // width, body, (_value(init), init.feas)
        )
        return tb.Table(v, init.axes, f)

    def _draw_discrete(
        self, *, table: tb.Table, grids: Grids, noise: FloatND | None
    ) -> tuple[Actions, FloatND]:
        """Return the drawn discrete choice: the argmax of value plus taste noise.

        As pylcm's replay: the conditional values (the continuous actions maxed out,
        -inf where infeasible) flattened over the discrete actions in action order, one
        noise draw per combination. One agent (one-point state grids). Returns the
        chosen index of every drawn action and the conditional value of the
        combination.
        """
        if noise is None:
            msg = "a taste-shock decision needs the simulation's taste-shock noise"
            raise ValueError(msg)
        ir, drawn = self.ir, self.drawn
        sizes = tuple(int(jnp.shape(grids[a])[0]) for a in drawn)
        v = tb.expand(x=tb.masked(table), axes=table.axes, target=ir.states + drawn)
        v = jnp.broadcast_to(v, v.shape[: len(ir.states)] + sizes).reshape(-1)
        flat = jnp.argmax(v + jnp.reshape(noise, (-1,)))
        idx = jnp.unravel_index(flat, sizes)
        shape = (1,) * len(ir.states)
        return (
            {a: jnp.reshape(i, shape) for a, i in zip(drawn, idx, strict=True)},
            v[flat],
        )

    def _backtrack(self, *, grids: Grids, chosen: Actions) -> Actions:
        """Return the actions attaining V: each max's argmax at the actions chosen.

        A max step's output keeps the actions eliminated after it, so reading the steps
        from the last one back, every action an argmax table is indexed by is chosen.
        The result is over the state grids (one point each for an agent).
        """
        ir = self.ir
        sizes = [int(jnp.shape(grids[s])[0]) for s in ir.states]

        def state_index(a: VarName) -> ValueND:
            k = ir.states.index(a)
            shape = [1] * len(sizes)
            shape[k] = sizes[k]
            return jnp.arange(sizes[k]).reshape(shape)

        chosen = dict(chosen)
        steps = [s for s in self.plan.steps if s.kind in ("max", "stay_switch")]
        for s in reversed(steps):
            if s.id not in self.argmaxes:
                continue  # a smoothed max: its actions were drawn
            kept, idx = self.argmaxes[s.id]
            sel = []
            for a in kept:
                if a in ir.actions:
                    sel.append(chosen[a])
                else:  # a state axis (or a broadcast one of size 1)
                    sel.append(state_index(a) if a in ir.states else 0)
            for a, table in idx.items():
                full = jnp.broadcast_to(
                    table,
                    tuple(
                        sizes[ir.states.index(k)] if k in ir.states else t
                        for k, t in zip(kept, table.shape, strict=True)
                    ),
                )
                chosen[a] = full[tuple(sel)]
        shape = tuple(sizes)
        return {
            a: jnp.broadcast_to(jnp.asarray(grids[a])[chosen[a]], shape)
            for a in ir.actions
        }


def emit(plan: BellmanPlan) -> Program:
    """Return `fn(period, V_next, ...) -> V` for the plan's regime and period group."""
    return Program(plan=plan)


def _merge(*, x: ValueND, axis: int) -> ValueND:
    """Return (n_blocks, ..., width at axis, ...) as (..., n_blocks * width, ...)."""
    x = jnp.moveaxis(x, 0, axis)
    return x.reshape(
        (*x.shape[:axis], x.shape[axis] * x.shape[axis + 1], *x.shape[axis + 2 :])
    )


class DecisionProgram:
    """The plan evaluated at each agent's states, with every max step's argmax.

    The actions that attain the plan's V there, ties broken as the max steps break
    them (the first index). Agents run in vmapped blocks: one agent's tables times the
    block must fit the memory budget.
    """

    def __init__(self, *, plan: BellmanPlan, memory_budget: int = 2**30) -> None:
        self.program = Program(plan=plan, decide=True)
        self.ir = plan.ir
        self.memory_budget = memory_budget
        # compiled, as the solve is: XLA's fusion rounds like the solve's program, so
        # the decision run reproduces the solve's V bit for bit (un-jitted, op by op,
        # it can differ in the last bit and turn a tie within one ulp)
        self.one_jitted = jax.jit(self.one)
        self.widths: dict[str, int] = {}

    def one(
        self,
        *,
        state_values: Mapping[ReferenceName, ValueND],
        nodes: Grids,
        v_next: ValueInputs,
        flat_params: FlatParamsView,
        period: Period,
    ) -> tuple[Actions, FloatND]:
        """Return one agent's actions and value."""
        ir = self.ir
        # the solve's grids and dtypes (pylcm's nodes): a simulated state may arrive
        # wider (int64 for int32), and the IR's own copy of a grid is numpy's
        grids = {
            s: jnp.asarray(state_values[s], dtype=jnp.asarray(nodes[s]).dtype)[None]
            for s in ir.states
        }
        grids |= {a: jnp.asarray(nodes[a]) for a in ir.actions}
        shocks = {
            k[len(_SHOCK) :]: v for k, v in state_values.items() if k.startswith(_SHOCK)
        }
        with params.realised(shocks) if shocks else contextlib.nullcontext():
            actions, value = self.program.decide_at(
                period=jnp.asarray(period, jnp.int32),  # as the solve passes it
                next_regime_to_V_arr=v_next,
                flat_params=flat_params,
                taste_shock_noise=state_values.get(_NOISE),
                grids=grids,
            )
        return {a: x.reshape(()) for a, x in actions.items()}, value.reshape(())

    def __call__(
        self,
        *,
        states: Mapping[VarName, ValueND],
        nodes: Grids,
        next_regime_to_V_arr: ValueInputs,
        flat_params: FlatParamsView,
        period: Period,
        n_agents: int | None = None,
        taste_shock_noise: FloatND | None = None,
        current_shocks: Mapping[VarName, ValueND] | None = None,
    ) -> tuple[Actions, FloatND]:
        """Return the chosen actions per agent and the V they attain.

        `nodes`: the regime's state and action grids as the solve had them.
        `taste_shock_noise`: per agent, the noise of every discrete combination
        (taste shocks: the discrete choice is a draw).
        """
        ir = self.ir
        inputs: dict[ParameterName, ArgumentTree] = {
            "nodes": nodes,
            "v_next": next_regime_to_V_arr,
            "flat_params": flat_params,
            "period": period,
        }
        one = functools.partial(
            self.one_jitted,
            nodes=nodes,
            v_next=next_regime_to_V_arr,
            flat_params=flat_params,
            period=period,
        )
        if not ir.states and taste_shock_noise is None and not current_shocks:
            # a regime without states decides once, for every agent alike
            out, value = one(state_values={})
            shape = () if n_agents is None else (n_agents,)
            return (
                {a: jnp.broadcast_to(v, shape) for a, v in out.items()},
                jnp.broadcast_to(value, shape),
            )
        xs = {s: jnp.asarray(states[s]) for s in ir.states}
        if taste_shock_noise is not None:
            xs[_NOISE] = jnp.asarray(taste_shock_noise)  # one row per agent
        for name, value in (current_shocks or {}).items():
            xs[_SHOCK + name] = jnp.asarray(value)  # the agent's realised shock
        n = int(next(iter(xs.values())).shape[0])
        # inside a caller's trace (pylcm profiles and runs the reader compiled) the
        # caller's jit compiles this too: no jit or compile of our own there
        traced = any(
            isinstance(leaf, Tracer)
            for leaf in jax.tree.leaves((xs, next_regime_to_V_arr, flat_params))
        )
        width = max(1, min(n, self._agent_block(xs=xs, inputs=inputs)))
        if traced:
            one = functools.partial(
                self.one,
                nodes=nodes,
                v_next=next_regime_to_V_arr,
                flat_params=flat_params,
                period=period,
            )
        return jax.lax.map(lambda x: one(state_values=x), xs, batch_size=width)

    def _agent_block(
        self,
        *,
        xs: Mapping[ReferenceName, ValueND],
        inputs: Mapping[ParameterName, ArgumentTree],
    ) -> int:
        key = str(_abstract(inputs))
        if key not in self.widths:
            # one agent's program, lowered from shapes only (also inside a trace)
            spec = {
                s: jax.ShapeDtypeStruct(jnp.shape(x)[1:], jnp.result_type(x))
                for s, x in xs.items()
            }
            abstract = {
                k: (v if k == "period" else _abstract(v)) for k, v in inputs.items()
            }
            mem = (
                jax.jit(self.one)
                .lower(state_values=spec, **abstract)
                .compile()
                .memory_analysis()
            )
            per_agent = max(
                1, int(mem.temp_size_in_bytes + mem.output_size_in_bytes) if mem else 1
            )
            self.widths[key] = self.memory_budget // per_agent
        return self.widths[key]


def decision_program(
    *, plan: BellmanPlan, memory_budget: int = 2**30
) -> DecisionProgram:
    """Return the plan's decision program (see `DecisionProgram`)."""
    return DecisionProgram(plan=plan, memory_budget=memory_budget)


def _abstract(tree: ArgumentTree) -> ArgumentTree:
    return jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)), tree
    )


# --------------------------------------------------------------------------- admission


def compile_and_measure(
    *,
    fn: Program,
    v_specs: Mapping[RegimeName, jax.ShapeDtypeStruct],
    example: ProgramArguments,
) -> tuple[jax.stages.Compiled, int]:
    """Compile for the example's input shapes; return it and the bytes it needs.

    The compiled program is called with one mapping of the CoreProgram-style inputs
    (`arguments`), so it serves every parameter vector of the same shapes.
    """
    jitted = jax.jit(lambda kw: fn(**kw))
    specs = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(np.shape(x), jnp.asarray(x).dtype), example
    )
    specs["next_regime_to_V_arr"] = dict(v_specs)
    compiled = jitted.lower(specs).compile()
    mem = compiled.memory_analysis()
    need = (
        int(mem.temp_size_in_bytes + mem.output_size_in_bytes) if mem is not None else 0
    )
    return compiled, need


def arguments(
    *, ctx: ModelContext, period: int, v_next: ValueInputs
) -> ProgramArguments:
    """Return the program's inputs, laid out like GridSearch's CoreProgram's."""
    return {
        **{name: jnp.asarray(ctx.grids[name]) for name in ctx.state_names},
        **{name: jnp.asarray(ctx.grids[name]) for name in ctx.action_names},
        "next_regime_to_V_arr": dict(v_next),
        "flat_params": ctx.flat,
        "period": jnp.asarray(period, jnp.int32),
        "age": jnp.asarray(ctx.ages[period]),
    }


def without_members_axis(*, v: FloatND, rank: int, target: RegimeName) -> FloatND:
    """Return V' of one target without its trailing members axis.

    pylcm stores every regime's value with a trailing axis of its members. The IR
    reads a target's states only; a target with one member gives its value, one with
    several cannot be read as one value.
    """
    if np.ndim(v) == rank + 1 and np.shape(v)[-1] == 1:
        return v[..., 0]
    msg = (
        f"V'[{target}] has shape {np.shape(v)}, the program reads {rank} state axes "
        "(a target with several members is not supported)"
    )
    raise ValueError(msg)


def v_specs(
    *, ctx: ModelContext, targets: Iterable[RegimeName]
) -> dict[RegimeName, jax.ShapeDtypeStruct]:
    """Return each target's next-period value shape, over its states."""
    out = {}
    for t in targets:
        target = ctx.targets[t]
        out[t] = jax.ShapeDtypeStruct(
            tuple(np.shape(target.grids[s])[0] for s in target.state_names),
            jnp.result_type(float),
        )
    return out


_WORKSPACE: dict[tuple[RegimeName, int, str, bool, tuple[VarName, ...]], int] = {}


def attach_chunk_workspace(
    *, plan: BellmanPlan, ctx: ModelContext, regime: RegimeName, period: int
) -> None:
    """Measure, with XLA, the memory of one chunk of every build evaluated in chunks.

    A chunked build (`_evaluate`, more than `EVAL_CHUNK` points) holds one chunk of its
    body's intermediates at a time; how many XLA keeps alive depends on the body (what
    fuses), so it is measured rather than guessed: one small compile per build, cached.
    The planner reads the result from `ir.hooks.chunk_workspace`.
    """
    ir = plan.ir
    if ir.hooks is None:
        return
    ws = ir.hooks.chunk_workspace
    args = arguments(ctx=ctx, period=period, v_next={})
    full = {v: jnp.asarray(var.values) for v, var in ir.vars.items()}
    for s in plan.steps:
        f = s.factor
        if f is None or s.id in ws:
            continue
        if f.fn is None or f.table is not None or f.coords or f.kind == "read":
            continue
        scope = tuple(a for a in s.axes if a != f.out_var)
        sizes = tuple(ir.vars[a].size for a in scope)
        n = math.prod(sizes)
        if n <= EVAL_CHUNK:
            continue
        key = (regime, period, f.source, f.interp, scope)
        if key not in _WORKSPACE:
            fn = f.fn

            def chunk(
                *,
                flat_params: FlatParamsView,
                grids: Grids,
                period: Period,
                fn: FactorFunction = fn,
                scope: tuple[VarName, ...] = scope,
                sizes: tuple[int, ...] = sizes,
                n: int = n,
            ) -> ValueND:
                with params.runtime(flat_params):
                    g = {**full, **grids}
                    ids = jnp.minimum(jnp.arange(EVAL_CHUNK), n - 1)
                    idx = jnp.unravel_index(ids, sizes)
                    xs = [jnp.asarray(g[v])[i] for v, i in zip(scope, idx, strict=True)]
                    return jax.vmap(
                        lambda *x: jnp.asarray(
                            fn(values=dict(zip(scope, x, strict=True)), period=period)
                        )
                    )(*xs)

            grids = {k: args[k] for k in ir.states + ir.actions if k in args}
            compiled = (
                jax.jit(chunk)
                .lower(
                    flat_params=_abstract(args["flat_params"]),
                    grids=_abstract(grids),
                    period=_abstract(args["period"]),
                )
                .compile()
            )
            m = compiled.memory_analysis()
            _WORKSPACE[key] = (
                int(m.temp_size_in_bytes + m.output_size_in_bytes) if m else 0
            )
        ws[s.id] = _WORKSPACE[key]
