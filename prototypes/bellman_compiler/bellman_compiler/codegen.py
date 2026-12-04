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
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import params as P
from . import tables as T
from .planner import (
    EVAL_CHUNK,  # points per block when a factor is evaluated over a large product
    BellmanPlan,
    Schedule,
    Step,
)


def _evaluate(fn, scope, grids, period):
    """`fn` at every point of the product of `scope`'s grids.

    Up to `EVAL_CHUNK` points: one vmap over a meshgrid. Beyond it, blocks of
    `EVAL_CHUNK` points in a `lax.map`, each point's inputs read from the grids at its
    unravelled flat index: no meshgrid of the inputs and no full-size intermediate of
    `fn`'s body is materialized, only the output (which the planner charges).
    """
    if not scope:
        return jnp.asarray(fn({}, period))
    f = jax.vmap(lambda *xs: fn(dict(zip(scope, xs, strict=True)), period))
    sizes = tuple(int(grids[v].shape[0]) for v in scope)
    n = math.prod(sizes)
    if n <= EVAL_CHUNK:
        mesh = jnp.meshgrid(*[grids[v] for v in scope], indexing="ij")
        out = f(*[m.ravel() for m in mesh])
        return out.reshape(sizes + out.shape[1:])
    n_blocks = -(-n // EVAL_CHUNK)

    def block(b):
        ids = jnp.minimum(b * EVAL_CHUNK + jnp.arange(EVAL_CHUNK), n - 1)
        idx = jnp.unravel_index(ids, sizes)
        return f(*[jnp.asarray(grids[v])[i] for v, i in zip(scope, idx, strict=True)])

    out = jax.lax.map(block, jnp.arange(n_blocks))
    out = out.reshape((n_blocks * EVAL_CHUNK,) + out.shape[2:])[:n]
    return out.reshape(sizes + out.shape[1:])


def _slice(arr, axes, blocks):
    for a, (start, width) in blocks.items():
        if a in axes:
            arr = jax.lax.dynamic_slice_in_dim(arr, start, width, axis=axes.index(a))
    return arr


def _slice_obj(obj, blocks):
    if isinstance(obj, T.Table):
        return T.Table(
            None if obj.value is None else _slice(obj.value, obj.axes, blocks),
            obj.axes,
            None if obj.feas is None else _slice(obj.feas, obj.axes, blocks),
        )
    if isinstance(obj, T.ETable):
        return T.ETable(
            *(
                _slice(getattr(obj, k), obj.axes, blocks) if k != "axes" else obj.axes
                for k in ("val", "axes", "ninf", "pinf", "nan")
            )
        )
    if isinstance(obj, T.Weight):
        if obj.coord is not None:
            return T.Weight(
                None,
                obj.axes,
                True,
                _slice(obj.coord, obj.axes[:-1], blocks),
                obj.pinned,
                obj.n,
            )
        return T.Weight(
            _slice(obj.w, obj.axes, blocks), obj.axes, obj.interp, signed=obj.signed
        )
    return obj


def emit(plan: BellmanPlan, *, debug_env: bool = False, decide: bool = False):
    """Return `fn(period, V_next) -> V` for the plan's regime and period group.

    `debug_env`: return every step's table instead of V (unlooped plans; debugging).
    `decide`: return the actions that attain V instead (see `decision_program`): every
    max step keeps its argmax, and the actions are read back from the outermost max
    inwards. The state grids are then one agent's states (length 1 each).
    """
    if decide:
        unsupported = decision_unsupported(plan)
        if unsupported:
            raise NotImplementedError(unsupported)
        # one agent at a time: no loops (they only block the same arithmetic)
        plan = BellmanPlan(plan.ir, plan.steps, plan.decisions, plan.order, Schedule())
    ir = plan.ir
    order = tuple(ir.vars)
    sched = plan.schedule
    # actions reduced by a smoothed max (taste shocks): drawn in a decision
    drawn = tuple(a for a in ir.actions if ir.semiring_of(a).name != "max")
    depth = plan.placement()
    consumers: dict = {}
    for s in plan.steps:
        for i in s.inputs:
            consumers.setdefault(i, []).append(s.id)
    # numpy, made jax arrays at each call: an array made while some caller traces
    # (the first call may run inside one) belongs to that trace, and a later trace
    # reusing this closure would take it as an input JAX does not account for
    full_grids = {v: np.asarray(var.values) for v, var in ir.vars.items()}

    def _at_agent(arr, axes, grids, *, interpolate):
        """An array indexed by current states, at one agent's states.

        On the solve's grid a plain current-state axis is the state's own grid. An
        agent's state is a node for discrete states and for processes (a table's
        rows: the node itself) but may lie between nodes for a continuous state read
        by an identity law: there V' is interpolated linearly, as on the grid.
        """
        for i, a in enumerate(axes):
            if a not in ir.states:
                continue
            nodes, x = jnp.asarray(full_grids[a]), jnp.asarray(grids[a])
            var = ir.vars[a]
            if var.discrete or not interpolate:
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

    def run_step(s: Step, env, grids, blocks, period, V_next):
        if s.kind == "build":
            return _build(s, grids, blocks, period, V_next)
        ins = [env[i] for i in s.inputs]
        if s.kind == "sum":
            ws = [x for x in ins if isinstance(x, T.Weight)]
            ets = [x for x in ins if isinstance(x, T.ETable)]
            if not ets:  # a draw summed out of weights only (before V' is read)
                out_axes = tuple(
                    a for a in T.union(order, *(t.axes for t in ins)) if a in s.axes
                )
                return T.mix_weights(ws, out_axes)
            (x,) = ets
            out_axes = tuple(
                a for a in T.union(order, *(t.axes for t in ins)) if a in s.axes
            )
            return T.contract(ws, x, out_axes)
        if s.kind == "mix":
            # target_mixing: sum_r P_r x_r, each x_r scaled by all its block's weights
            xs = []
            for x_id, p_ids in s.extra["parts"]:
                x = env[x_id]
                for p in p_ids:
                    x = T.scale(x, env[p], order)
                xs.append(x)
            return T.esum(xs, order)
        if s.kind == "combine":
            parts, probs, prescaled = [], [], []
            mixed = s.extra.get("mixed", {})
            for e_id, p_ids in s.extra["blocks"]:
                e = env[e_id]
                if e_id in mixed:
                    # already P-weighted; a NaN from a zero-mass draw counts only where
                    # some mixed target has positive probability, as in separate blocks
                    ws = [env[ps[0]] for ps in mixed[e_id]]
                    e = T.mask_nan(e, ws, order)
                    parts.append(e)
                    probs.extend(ws)
                    prescaled.append(len(ws))
                    continue
                for p in p_ids[1:]:
                    e = T.scale(e, env[p], order)
                parts.append(e)
                probs.append(env[p_ids[0]])
                prescaled.append(0)
            mix = T.regime_mixture(parts, probs, order, prescaled)
            for d in s.extra["disc"]:
                w = env[d]
                axes = T.union(order, mix.axes, w.axes)
                mix = T.Table(
                    T.expand(mix.value, mix.axes, axes) * T.expand(w.w, w.axes, axes),
                    axes,
                    None,
                )
            return mix
        if s.kind == "lottery":
            lot = ir.lottery
            blocks_in = []
            for tables, p_ids, _ in s.extra["blocks"]:
                xs = [env[i] for i in tables]
                blocks_in.append(
                    (
                        [x for x in xs if isinstance(x, T.ETable)],
                        [x for x in xs if isinstance(x, T.Weight)]
                        + [env[p] for p in p_ids],
                        env[p_ids[0]] if p_ids else None,
                    )
                )

            def aggregate(values, weights):
                params = {a: jnp.asarray(P.get(*k)) for a, k in lot["params"].items()}
                return lot["ce"].aggregate(
                    values=values, weights=weights, params=params
                )

            return T.lottery(blocks_in, s.axes, order, aggregate)
        if s.kind == "koopmans":
            u = T.add([env[i] for i in s.extra["utility"]], order)
            ce = env[s.extra["ce"]]
            axes = s.axes
            kw = {}
            for name, (kind, ref) in ir.aggregator["args"].items():
                if kind == "param":
                    kw[name] = jnp.asarray(P.get(*ref))
                else:
                    a = env[s.extra["args"][name]]
                    kw[name] = T.expand(a.value, a.axes, axes)
            w = ir.aggregator["fn"](
                utility=T.expand(u.value, u.axes, axes),
                CE=T.expand(ce.value, ce.axes, axes),
                **kw,
            )
            shape = jnp.broadcast_shapes(
                jnp.shape(w),
                *(
                    T.expand(env[i].value, env[i].axes, axes).shape
                    for i in s.inputs
                    if env[i].value is not None
                ),
            )
            return T.Table(jnp.broadcast_to(w, shape), axes, None)
        if s.kind == "max":
            if sched.stream and sched.stream[0] == s.id:
                return _streamed_max(s, ins, ir, order, sched.stream[1])
            t = T.add(ins, order)
            if decide and ir.semiring_of(s.reduces[0]).name != "max":
                # taste shocks: the discrete choice is a draw over the conditional
                # values, so keep the discrete axes (see `_draw_discrete`)
                return t
            if decide:
                env[s.id + "#arg"] = T.argmax(t, s.axes)
            return T.reduce(t, s.axes, ir.semiring_of(s.reduces[0]))
        if s.kind == "stay_switch":
            g = T.add([env[i] for i in s.extra["g"]], order)
            d = env[s.extra["d"]]
            out = T.stay_switch(
                g,
                s.reduces[0],
                s.extra["state"],
                d,
                order,
                grids[s.reduces[0]],
                grids[s.extra["state"]],
                with_argmax=decide,
            )
            if decide:
                out, env[s.id + "#arg"] = out
            return out
        if s.kind == "outer_sum":
            t = T.add([env[i] for i in s.extra["parts"]], order)
            if decide:
                # the agent's shocks are realised: one row, nothing to sum
                keep = tuple(a for a in t.axes if a not in s.reduces)
                take = tuple(0 if a in s.reduces else slice(None) for a in t.axes)
                return T.Table(
                    t.value[take], keep, None if t.feas is None else t.feas[take]
                )
            v = T.final(t, order)  # infeasible -> -inf
            w = env[s.extra["weight"]]
            axes = T.union(order, t.axes, w.axes)
            vv, ww = T.expand(v, t.axes, axes), T.expand(w.w, w.axes, axes)
            # a zero-weight row contributes nothing, whatever its value
            terms = jnp.where(ww == 0, 0.0, ww * vv)
            red = tuple(i for i, a in enumerate(axes) if a in s.reduces)
            return T.Table(
                jnp.sum(terms, axis=red),
                tuple(a for a in axes if a not in s.reduces),
                None,
            )
        if s.kind == "final":
            t = T.add(ins, order) if ins else T.Table(jnp.zeros(()), ())
            if decide and drawn:
                return t  # the conditional values over the discrete actions
            v = T.final(t, order)
            axes = t.axes
            shape = tuple(grids[a].shape[0] for a in ir.states)
            return T.Table(
                jnp.broadcast_to(T.expand(v, axes, ir.states), shape), ir.states
            )
        raise NotImplementedError(s.kind)

    def _build(s, grids, blocks, period, V_next):
        f = s.extra["factor"]
        if f.kind == "read":
            arr = _slice(jnp.asarray(V_next[f.block]), f.read_axes, blocks)
            if decide:
                arr = _at_agent(arr, f.read_axes, grids, interpolate=True)
            if not f.coords:
                return T.etable(arr, f.read_axes)
            # joint read of every interpolated axis, as GridSearch: one map_coordinates
            coords = {
                i: (_evaluate(fn, sc, grids, period), sc)
                for i, fn, sc, _, _ in f.coords
            }
            pinned = [c[0] for c in f.coords if c[3]]
            # the axes the read depends on (V''s plain axes and the coordinates'); a
            # declared axis beyond those (all states and actions, with `scopes` off)
            # is broadcast by name downstream
            carried = {a for i, a in enumerate(f.read_axes) if i not in coords}
            carried |= {a for _, sc in coords.values() for a in sc}
            have = tuple(a for a in s.axes if a in carried)
            out = T.read_linear(arr, f.read_axes, coords, have, pinned)
            return T.etable(out, have)
        if f.kind == "weight" and f.table is not None:
            axes = f.full_scope
            table = f.table() if callable(f.table) else f.table
            table = _slice(jnp.asarray(table), axes, blocks)
            if decide:
                table = _at_agent(table, axes, grids, interpolate=False)
            return T.Weight(table, axes)
        scope = tuple(a for a in s.axes if a != f.out_var)
        val = _evaluate(f.fn, scope, grids, period)
        if f.kind == "mask":
            return T.Table(None, scope, val.astype(bool))
        if f.kind in ("weight", "regime_weight", "discount", "outer_weight"):
            if f.out_var is not None and f.interp:
                return T.Weight(
                    None,
                    scope + (f.out_var,),
                    True,
                    val,
                    f.pinned,
                    ir.vars[f.out_var].size,
                )
            if f.out_var is not None:
                if f.extend is not None and (decide or f.extend[2]):
                    # beyond the outer nodes, pylcm's linear extension of the
                    # continuation: w + d * (w - neighbour) (d = 0 between nodes)
                    nb = _evaluate(f.extend[0], scope, grids, period)
                    dist = _evaluate(f.extend[1], scope, grids, period)
                    val = val + jnp.asarray(dist)[..., None] * (val - nb)
                    return T.Weight(val, scope + (f.out_var,), f.interp, signed=True)
                return T.Weight(val, scope + (f.out_var,), f.interp)
            return T.Weight(val, scope)
        return T.Table(val.astype(jnp.float64), scope)

    def run(level, steps, env, grids, blocks, period, V_next):
        if level == len(sched.loops):
            for s in steps:
                env[s.id] = run_step(s, env, grids, blocks, period, V_next)
            return env
        axis, width = sched.loops[level]
        outer = [s for s in steps if depth[s.id] == level]
        inner = [s for s in steps if depth[s.id] > level]
        inner_ids = {s.id for s in inner}
        for s in outer:
            if any(i in inner_ids for i in s.inputs):
                msg = f"{s.id} reads a table built inside the loop over {axis}"
                raise ValueError(msg)
            env[s.id] = run_step(s, env, grids, blocks, period, V_next)
        needed = [
            s.id
            for s in inner
            if s.id == "V" or any(c not in inner_ids for c in consumers.get(s.id, []))
        ]
        n = ir.vars[axis].size // width

        out_axes: dict = {}

        def body(b):
            start = b * width
            blk = {**blocks, axis: (start, width)}
            sub_env = {k: _slice_obj(v, {axis: (start, width)}) for k, v in env.items()}
            sub_grids = {
                **grids,
                axis: jax.lax.dynamic_slice_in_dim(grids[axis], start, width),
            }
            out = run(level + 1, inner, sub_env, sub_grids, blk, period, V_next)
            res = []
            for i in needed:
                tab = out[i]
                out_axes[i] = (tab.axes, tab.feas is not None)
                res.append(
                    (
                        tab.value,
                        tab.feas if tab.feas is not None else jnp.zeros((), bool),
                    )
                )
            return res

        stacked = jax.lax.map(body, jnp.arange(n))
        for i, (value, feas) in zip(needed, stacked, strict=True):
            axes, has_feas = out_axes[i]
            env[i] = T.Table(
                _merge(value, axes.index(axis)),
                axes,
                _merge(feas, axes.index(axis)) if has_feas else None,
            )
        return env

    grid_names = ir.states + ir.actions

    def fn(
        *,
        period,
        age,
        next_regime_to_V_arr,
        flat_params,
        taste_shock_noise=None,
        **grids,
    ):
        """The CoreProgram-style inputs: grids, next-period values, flat params, period.

        `age` is accepted for the same layout; functions read it as `ages[period]`.
        """
        del age
        g = {
            **{v: jnp.asarray(x) for v, x in full_grids.items()},
            **{k: jnp.asarray(grids[k]) for k in grid_names},
        }
        if decide:
            for a in ir.outer:  # the realised shocks: one row (see `P.realised`)
                g[a] = jnp.zeros((1,), dtype=g[a].dtype)
        with P.runtime(flat_params):
            env = run(0, list(plan.steps), {}, g, {}, period, next_regime_to_V_arr)
        if decide and drawn:
            chosen, value = _draw_discrete(ir, env["V"], g, drawn, taste_shock_noise)
            return _backtrack(plan, env, g, chosen), value
        if decide:
            # the actions, and the value they attain (the same run's V)
            v = env["V"].value
            return _backtrack(plan, env, g), (v.reshape(()) if v.size == 1 else v)
        return env if debug_env else env["V"].value

    return fn


def decision_unsupported(plan: BellmanPlan) -> str | None:
    """Why a plan's decisions cannot be read back by `emit(..., decide=True)`.

    None for every plan now: max and stay/switch steps keep their argmax, logsum
    steps their discrete axes (a draw), outer sums take the realised shocks.
    """
    del plan
    return None


def _draw_discrete(ir, table, grids, drawn, noise):
    """The drawn discrete choice: argmax of conditional value plus taste noise.

    As pylcm's replay: the conditional values (the continuous actions maxed out,
    -inf where infeasible) flattened over the discrete actions in action order, one
    noise draw per combination. One agent (one-point state grids). Returns the chosen
    index of every drawn action and the conditional value of the combination.
    """
    if noise is None:
        msg = "a taste-shock decision needs the simulation's taste-shock noise"
        raise ValueError(msg)
    v = (
        table.value
        if table.feas is None
        else jnp.where(table.feas, table.value, -jnp.inf)
    )
    sizes = tuple(int(jnp.shape(grids[a])[0]) for a in drawn)
    v = T.expand(v, table.axes, ir.states + drawn)
    v = jnp.broadcast_to(v, v.shape[: len(ir.states)] + sizes).reshape(-1)
    flat = jnp.argmax(v + jnp.reshape(noise, (-1,)))
    idx = jnp.unravel_index(flat, sizes)
    shape = (1,) * len(ir.states)
    return (
        {a: jnp.reshape(i, shape) for a, i in zip(drawn, idx, strict=True)},
        v[flat],
    )


def _backtrack(plan: BellmanPlan, env, grids, chosen=None) -> dict:
    """The actions attaining V: each max step's argmax at the actions already chosen.

    A max step's output keeps the actions eliminated after it, so reading the steps
    from the last one back, every action an argmax table is indexed by is chosen.
    The result is over the state grids (one point each for an agent).
    """
    ir = plan.ir
    sizes = [int(jnp.shape(grids[s])[0]) for s in ir.states]

    def state_index(a):
        k = ir.states.index(a)
        shape = [1] * len(sizes)
        shape[k] = sizes[k]
        return jnp.arange(sizes[k]).reshape(shape)

    chosen = dict(chosen or {})
    for s in reversed([s for s in plan.steps if s.kind in ("max", "stay_switch")]):
        if s.id + "#arg" not in env:
            continue  # a smoothed max: its actions were drawn
        kept, idx = env[s.id + "#arg"]
        sel = []
        for a in kept:
            if a in ir.actions:
                sel.append(chosen[a])
            else:  # a state axis (or a broadcast one of size 1)
                sel.append(state_index(a) if a in ir.states else 0)
        for a, table in idx.items():
            table = jnp.broadcast_to(
                table,
                tuple(
                    sizes[ir.states.index(k)] if k in ir.states else t
                    for k, t in zip(kept, table.shape, strict=True)
                ),
            )
            chosen[a] = table[tuple(sel)]
    shape = tuple(sizes)
    return {
        a: jnp.broadcast_to(jnp.asarray(grids[a])[chosen[a]], shape) for a in ir.actions
    }


_NOISE = "taste_shock_noise~"  # an agent's noise row, mapped beside its states
_SHOCK = "current_shock~"  # prefix of an agent's realised current shocks


def decision_program(plan: BellmanPlan, memory_budget: int = 2**30):
    """`fn(states, nodes, next_regime_to_V_arr, flat_params, period) -> (actions, V)`.

    The plan evaluated at each agent's states (one-point state grids, vmapped over
    agents) with every max step's argmax kept: the actions that attain the plan's V
    there, ties broken as the max steps break them (the first index).
    """
    fn = emit(plan, decide=True)
    ir = plan.ir

    def one(state_values, nodes, V_next, flat_params, period):
        # the solve's grids and dtypes (pylcm's nodes): a simulated state may arrive
        # wider (int64 for int32), and the IR's own copy of a grid is numpy's
        grids = {
            s: jnp.asarray(state_values[s], dtype=jnp.asarray(nodes[s]).dtype)[None]
            for s in ir.states
        }
        shocks = {
            k[len(_SHOCK) :]: v for k, v in state_values.items() if k.startswith(_SHOCK)
        }
        with P.realised(shocks) if shocks else contextlib.nullcontext():
            actions, value = _call(
                state_values, grids, nodes, V_next, flat_params, period
            )
        return {a: x.reshape(()) for a, x in actions.items()}, value.reshape(())

    def _call(state_values, grids, nodes, V_next, flat_params, period):
        return fn(
            period=jnp.asarray(period, jnp.int32),  # as the solve passes it
            age=None,
            next_regime_to_V_arr=V_next,
            flat_params=flat_params,
            taste_shock_noise=state_values.get(_NOISE),
            **grids,
            **{a: jnp.asarray(nodes[a]) for a in ir.actions},
        )

    # compiled, as the solve is: XLA's fusion rounds like the solve's program, so the
    # decision run reproduces the solve's V bit for bit (un-jitted, op by op, it can
    # differ in the last bit and turn a tie within one ulp)
    one_raw, one = one, jax.jit(one)

    def decide(
        *,
        states,
        nodes,
        next_regime_to_V_arr,
        flat_params,
        period,
        n_agents=None,
        taste_shock_noise=None,
        current_shocks=None,
    ):
        """(actions, value) per agent: the chosen actions and the V they attain.

        `nodes`: the regime's state and action grids as the solve had them.
        `taste_shock_noise`: per agent, the noise of every discrete combination
        (taste shocks: the discrete choice is a draw).
        """
        if not ir.states and taste_shock_noise is None and not current_shocks:
            # a regime without states decides once, for every agent alike
            out, value = one({}, nodes, next_regime_to_V_arr, flat_params, period)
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
            isinstance(leaf, jax.core.Tracer)
            for leaf in jax.tree.leaves((xs, next_regime_to_V_arr, flat_params))
        )
        width = _agent_block(xs, nodes, next_regime_to_V_arr, flat_params, period)
        width = max(1, min(n, width))
        fn = one_raw if traced else one
        # agents in blocks (each block vmapped): one agent's tables times the block
        # must fit the budget; the arithmetic per agent is the same in any block
        return jax.lax.map(
            lambda x: fn(x, nodes, next_regime_to_V_arr, flat_params, period),
            xs,
            batch_size=width,
        )

    def _abstract(tree):
        return jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)), tree
        )

    def _agent_block(xs, nodes, V_next, flat_params, period):
        key = str(_abstract((nodes, V_next, flat_params)))
        if key not in widths:
            # one agent's program, lowered from shapes only (also inside a trace)
            spec = {
                s: jax.ShapeDtypeStruct(jnp.shape(x)[1:], jnp.result_type(x))
                for s, x in xs.items()
            }
            mem = (
                jax.jit(one_raw)
                .lower(
                    spec,
                    _abstract(nodes),
                    _abstract(V_next),
                    _abstract(flat_params),
                    period,
                )
                .compile()
                .memory_analysis()
            )
            per_agent = max(
                1, int(mem.temp_size_in_bytes + mem.output_size_in_bytes) if mem else 1
            )
            widths[key] = memory_budget // per_agent
        return widths[key]

    widths: dict = {}

    return decide


def _merge(x, i):
    """(n_blocks, ..., width at i, ...) -> (..., n_blocks * width at i, ...)."""
    x = jnp.moveaxis(x, 0, i)
    return x.reshape(x.shape[:i] + (x.shape[i] * x.shape[i + 1],) + x.shape[i + 2 :])


def _streamed_max(s: Step, ins, ir, order, width):
    """max over one action in blocks of `width`, folded with a running (max, feasible)."""
    a = s.reduces[0]
    n = ir.vars[a].size

    def part(b):
        blk = [_slice_obj(t, {a: (b * width, width)}) for t in ins]
        r = T.reduce(T.add(blk, order), s.axes, ir.semiring_of(a))
        f = r.feas if r.feas is not None else jnp.ones(r.value.shape, bool)
        return T.Table(r.value, r.axes, f)

    init = part(0)

    def body(b, carry):
        acc = T.combine(
            T.Table(carry[0], init.axes, carry[1]), part(b), ir.semiring_of(a)
        )
        return acc.value, acc.feas

    v, f = jax.lax.fori_loop(1, n // width, body, (init.value, init.feas))
    return T.Table(v, init.axes, f)


# --------------------------------------------------------------------------- admission


def compile_and_measure(fn, ir, V_specs: dict, example: dict | None = None):
    """Compile for the given input shapes; return (compiled, bytes the program needs).

    The compiled program is called with one mapping of the CoreProgram-style inputs
    (`arguments`), so it serves every parameter vector of the same shapes.
    """
    jitted = jax.jit(lambda kw: fn(**kw))
    specs = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(np.shape(x), jnp.asarray(x).dtype), example
    )
    specs["next_regime_to_V_arr"] = dict(V_specs)
    compiled = jitted.lower(specs).compile()
    mem = compiled.memory_analysis()
    need = (
        int(mem.temp_size_in_bytes + mem.output_size_in_bytes) if mem is not None else 0
    )
    return compiled, need


def arguments(ctx, regime: str, period: int, V_next: dict) -> dict:
    """The program's inputs, laid out like GridSearch's CoreProgram arguments."""
    r = ctx.regimes[regime]
    grids = ctx.grids_at(regime, period)
    return {
        **{name: jnp.asarray(grids[name]) for name in r.state_names + r.action_names},
        "next_regime_to_V_arr": dict(V_next),
        "flat_params": ctx.flat,
        "period": jnp.asarray(period, jnp.int32),
        "age": jnp.asarray(ctx.ages[period]),
    }


def without_members_axis(v, rank: int, target: str):
    """V' of one target without its trailing members axis.

    pylcm stores every regime's value with a trailing axis of its members. The IR
    reads a target's states only; a target with one member gives its value, one with
    several cannot be read as one value.
    """
    ndim = len(np.shape(v))
    if ndim == rank + 1 and np.shape(v)[-1] == 1:
        return v[..., 0]
    msg = (
        f"V'[{target}] has shape {np.shape(v)}, the program reads {rank} state axes "
        "(a target with several members is not supported)"
    )
    raise ValueError(msg)


def v_specs(ctx, targets) -> dict:
    out = {}
    for t in targets:
        r = ctx.regimes[t]
        out[t] = jax.ShapeDtypeStruct(
            tuple(np.shape(r.grids[s])[0] for s in r.state_names), jnp.float64
        )
    return out


def value_specs(ctx, targets) -> dict:
    """`v_specs` in pylcm's layout: a trailing axis of each target's members."""
    return {
        t: jax.ShapeDtypeStruct(
            spec.shape + (len(ctx.regimes[t].user.members),), spec.dtype
        )
        for t, spec in v_specs(ctx, targets).items()
    }


_WORKSPACE: dict = {}


def attach_chunk_workspace(plan: BellmanPlan, ctx, regime: str, period: int) -> None:
    """Measure, with XLA, the memory of one chunk of every build evaluated in chunks.

    A chunked build (`_evaluate`, more than `EVAL_CHUNK` points) holds one chunk of its
    body's intermediates at a time; how many XLA keeps alive depends on the body (what
    fuses), so it is measured rather than guessed: one small compile per build, cached.
    The planner reads the result from `ir.hooks["chunk_ws"]`.
    """
    ir = plan.ir
    ws = ir.hooks.setdefault("chunk_ws", {})
    args = arguments(ctx, regime, period, {})
    full = {v: jnp.asarray(var.values) for v, var in ir.vars.items()}
    for s in plan.steps:
        if s.kind != "build" or s.id in ws:
            continue
        f = s.extra["factor"]
        if f.fn is None or f.table is not None or f.coords or f.kind == "read":
            continue
        scope = tuple(a for a in s.axes if a != f.out_var)
        sizes = tuple(ir.vars[a].size for a in scope)
        n = math.prod(sizes)
        if n <= EVAL_CHUNK:
            continue
        key = (regime, period, f.source, f.interp, scope)
        if key not in _WORKSPACE:

            def chunk(
                flat_params, grids, period, _f=f, _scope=scope, _sizes=sizes, _n=n
            ):
                with P.runtime(flat_params):
                    g = {**full, **grids}
                    ids = jnp.minimum(jnp.arange(EVAL_CHUNK), _n - 1)
                    idx = jnp.unravel_index(ids, _sizes)
                    xs = [
                        jnp.asarray(g[v])[i] for v, i in zip(_scope, idx, strict=True)
                    ]
                    return jax.vmap(
                        lambda *x: _f.fn(dict(zip(_scope, x, strict=True)), period)
                    )(*xs)

            spec = lambda x: jax.ShapeDtypeStruct(np.shape(x), jnp.asarray(x).dtype)
            grids = {k: args[k] for k in ir.states + ir.actions if k in args}
            compiled = (
                jax.jit(chunk)
                .lower(
                    jax.tree.map(spec, args["flat_params"]),
                    jax.tree.map(spec, grids),
                    spec(args["period"]),
                )
                .compile()
            )
            m = compiled.memory_analysis()
            _WORKSPACE[key] = (
                int(m.temp_size_in_bytes + m.output_size_in_bytes) if m else 0
            )
        ws[s.id] = _WORKSPACE[key]
