"""Code generation: a plan and its schedule become one JAX function.

The emitted function is an ordinary closure over the plan that calls `jnp`/`lax` and the
user's functions; JAX traces it and XLA compiles it. The compiler never writes jaxprs.

- a factor no rule touched runs the user's function, mapped over exactly its scope with
  `vmap`; a split function runs the piece of its traced body;
- the elimination steps are array operations on named axes (`primitives/tables.py`);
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

from _lcm.bellman_compiler.backend.planner import BellmanPlan
from _lcm.bellman_compiler.frontend.context import ModelContext
from _lcm.bellman_compiler.ir import params
from _lcm.bellman_compiler.ir.graph import (
    FactorFunction,
    Period,
    VarName,
    carries_member_axis,
)
from _lcm.bellman_compiler.ir.params import FlatParamsView
from _lcm.bellman_compiler.ir.steps import EVAL_CHUNK, Schedule, Step, StepId
from _lcm.bellman_compiler.primitives import EvalContext
from _lcm.bellman_compiler.primitives import run_step as run_step_by_rule
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import (
    Actions,
    Blocks,
    Env,
    EnvTable,
    Grids,
    ProgramArguments,
    ValueInputs,
)
from _lcm.bellman_compiler.primitives.env import as_table as _table
from _lcm.bellman_compiler.primitives.env import slice_table as _slice_obj
from _lcm.bellman_compiler.primitives.env import value_of as _value
from _lcm.typing import ArgumentTree
from lcm.typing import (
    FloatND,
    ReferenceName,
    RegimeName,
    ScalarInt,
    ValueND,
)

# An agent's noise row, mapped beside its states.
_NOISE = "taste_shock_noise~"

# The prefix of an agent's realised current shocks.
_SHOCK = "current_shock~"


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

    def table(
        self,
        *,
        period: Period,
        next_regime_to_V_arr: ValueInputs,
        flat_params: FlatParamsView,
        grids: Grids,
    ) -> tb.Table:
        """Return the plan's output table: values (-inf where infeasible) and mask.

        Over `BellmanIR.output_axes`: the value's axes, then the kept ones.
        """
        env = self._run_all(
            period=period,
            next_regime_to_V_arr=next_regime_to_V_arr,
            flat_params=flat_params,
            grids=self._grids(grids),
        )
        return _table(env["V"])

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

        ctx = EvalContext(
            ir=ir,
            order=self.order,
            grids=grids,
            full_grids=self.full_grids,
            blocks=blocks,
            period=period,
            v_next=v_next,
            schedule=self.schedule,
            drawn=self.drawn,
            decide=self.decide,
        )

        def run_step(s: Step) -> EnvTable:
            table, argmax = run_step_by_rule(ctx=ctx, step=s, env=env)
            if self.decide and argmax is not None:
                self.argmaxes[s.id] = argmax
            return table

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
    them (the first index). Agents are vmapped: pylcm's simulation admits the reader
    against the device budget and hands it as many agents as fit.
    """

    def __init__(self, *, plan: BellmanPlan) -> None:
        self.program = Program(plan=plan, decide=True)
        self.ir = plan.ir
        # compiled, as the solve is: XLA's fusion rounds like the solve's program, so
        # the decision run reproduces the solve's V bit for bit (un-jitted, op by op,
        # it can differ in the last bit and turn a tie within one ulp)
        self.one_jitted = jax.jit(self.one)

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
        # the value: a scalar, or one per member
        shape = (len(ir.members),) if ir.collective else ()
        return {a: x.reshape(()) for a, x in actions.items()}, value.reshape(shape)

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
                jnp.broadcast_to(value, shape + value.shape),
            )
        xs = {s: jnp.asarray(states[s]) for s in ir.states}
        if taste_shock_noise is not None:
            xs[_NOISE] = jnp.asarray(taste_shock_noise)  # one row per agent
        for name, value in (current_shocks or {}).items():
            xs[_SHOCK + name] = jnp.asarray(value)  # the agent's realised shock
        # inside a caller's trace (pylcm profiles and runs the reader compiled) the
        # caller's jit compiles this too: no jit of our own there
        traced = any(
            isinstance(leaf, Tracer)
            for leaf in jax.tree.leaves((xs, next_regime_to_V_arr, flat_params))
        )
        if traced:
            one = functools.partial(
                self.one,
                nodes=nodes,
                v_next=next_regime_to_V_arr,
                flat_params=flat_params,
                period=period,
            )
        return jax.vmap(lambda x: one(state_values=x))(xs)


def decision_program(*, plan: BellmanPlan) -> DecisionProgram:
    """Return the plan's decision program (see `DecisionProgram`)."""
    return DecisionProgram(plan=plan)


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
    """Return V' of one target as the program reads it.

    pylcm stores every regime's value with a trailing axis of its members. The IR
    reads a target of one member over its states only, and a target of several
    members with the member axis (`rank` counts it).
    """
    if np.ndim(v) == rank:
        return v
    if np.ndim(v) == rank + 1 and np.shape(v)[-1] == 1:
        return v[..., 0]
    msg = f"V'[{target}] has shape {np.shape(v)}, the program reads {rank} axes"
    raise ValueError(msg)


def v_specs(
    *, ctx: ModelContext, targets: Iterable[RegimeName]
) -> dict[RegimeName, jax.ShapeDtypeStruct]:
    """Return each target's next-period value shape: its states, then its members.

    A target of one member is read without its member axis.
    """
    out = {}
    for t in targets:
        target = ctx.targets[t]
        members = (len(target.members),) if carries_member_axis(target.members) else ()
        out[t] = jax.ShapeDtypeStruct(
            (*(np.shape(target.grids[s])[0] for s in target.state_names), *members),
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
        if f.fn is None or f.coords or f.kind == "read":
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
