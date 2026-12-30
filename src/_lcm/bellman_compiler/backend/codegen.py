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

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.bellman_compiler.backend.planner import BellmanPlan
from _lcm.bellman_compiler.frontend.context import ModelContext
from _lcm.bellman_compiler.ir.graph import (
    FactorFunction,
    Period,
    VarName,
    carries_member_axis,
    read_only_grid,
)
from _lcm.bellman_compiler.ir.params import FlatParamsView, Params
from _lcm.bellman_compiler.ir.steps import EVAL_CHUNK, Step, StepId
from _lcm.bellman_compiler.primitives import PRIMITIVES, EvalContext
from _lcm.bellman_compiler.primitives import run_step as run_step_by_rule
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import (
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
from _lcm.typing import ArgumentTree, ReadOnlyHostArray
from lcm.typing import (
    FloatND,
    RegimeName,
    ScalarInt,
    ValueND,
)


class Program:
    """A plan's regime and period group as one function of the program inputs.

    Called with GridSearch's CoreProgram inputs, it returns V over the states.
    """

    def __init__(self, *, plan: BellmanPlan) -> None:
        self.plan = plan
        self.ir = plan.ir
        self.order = self.ir.axis_order
        self.schedule = plan.schedule
        self.depth = plan.placement()
        consumers: dict[StepId, list[StepId]] = {}
        for s in plan.steps:
            for i in s.inputs:
                consumers.setdefault(i, []).append(s.id)
        self.consumers: frozendict[StepId, tuple[StepId, ...]] = frozendict(
            {i: tuple(c) for i, c in consumers.items()}
        )
        # numpy, made jax arrays at each call: an array made while some caller traces
        # (the first call may run inside one) belongs to that trace, and a later trace
        # reusing this program would take it as an input JAX does not account for
        self.full_grids: frozendict[VarName, ReadOnlyHostArray] = frozendict(
            {v: read_only_grid(var.values) for v, var in self.ir.vars.items()}
        )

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
            grids=self._grids(frozendict(grids)),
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

    def _grids(self, grids: Grids) -> Grids:
        return frozendict(
            {
                **{v: jnp.asarray(x) for v, x in self.full_grids.items()},
                **{k: jnp.asarray(grids[k]) for k in self.ir.states + self.ir.actions},
            }
        )

    def _run_all(
        self,
        *,
        period: Period,
        next_regime_to_V_arr: ValueInputs,
        flat_params: FlatParamsView,
        grids: Grids,
    ) -> Env:
        return self._run(
            level=0,
            steps=self.plan.steps,
            env=frozendict(),
            grids=grids,
            blocks=frozendict(),
            period=period,
            v_next=next_regime_to_V_arr,
            params=Params(flat=flat_params),
        )

    def _run(
        self,
        *,
        level: int,
        steps: tuple[Step, ...],
        env: Env,
        grids: Grids,
        blocks: Blocks,
        period: Period,
        v_next: ValueInputs,
        params: Params,
    ) -> Env:
        """Return `env` and the tables of `steps`, run in the loops from `level` on.

        The tables fill a working dict step by step; each step reads only its own
        inputs' tables, taken from it as they stand.
        """
        ir, depth = self.ir, self.depth
        # working table of this level, filled step by step and frozen on return
        table = dict(env)

        ctx = EvalContext(
            ir=ir,
            order=self.order,
            grids=grids,
            blocks=blocks,
            period=period,
            v_next=v_next,
            schedule=self.schedule,
            params=params,
        )

        def run_step(s: Step) -> EnvTable:
            return run_step_by_rule(
                primitives=PRIMITIVES,
                ctx=ctx,
                step=s,
                env=frozendict({i: table[i] for i in s.inputs}),
            )

        if level == len(self.schedule.loops):
            for s in steps:
                table[s.id] = run_step(s)
            return frozendict(table)
        axis, width = self.schedule.loops[level]
        outer = [s for s in steps if depth[s.id] == level]
        inner = tuple(s for s in steps if depth[s.id] > level)
        inner_ids = {s.id for s in inner}
        for s in outer:
            if any(i in inner_ids for i in s.inputs):
                msg = f"{s.id} reads a table built inside the loop over {axis}"
                raise ValueError(msg)
            table[s.id] = run_step(s)
        outer_env = frozendict(table)
        needed = [
            s.id
            for s in inner
            if s.id == "V"
            or any(c not in inner_ids for c in self.consumers.get(s.id, ()))
        ]
        out_axes: dict[StepId, tuple[tuple[VarName, ...], bool]] = {}

        def body(b: ScalarInt) -> tuple[tuple[ValueND, ValueND], ...]:
            start = b * width
            here = frozendict({axis: (start, width)})
            out = self._run(
                level=level + 1,
                steps=inner,
                env=frozendict(
                    {k: _slice_obj(obj=v, blocks=here) for k, v in outer_env.items()}
                ),
                grids=frozendict(
                    {
                        **grids,
                        axis: jax.lax.dynamic_slice_in_dim(grids[axis], start, width),
                    }
                ),
                blocks=frozendict({**blocks, **here}),
                period=period,
                v_next=v_next,
                params=params,
            )
            res = []
            for i in needed:
                tab = _table(out[i])
                out_axes[i] = (tab.axes, tab.feas is not None)  # noqa: IMM008 - a traced function passes out static axis names, which `jax.lax.map` cannot return
                res.append(
                    (
                        _value(tab),
                        tab.feas if tab.feas is not None else jnp.zeros((), bool),
                    )
                )
            return tuple(res)

        stacked = jax.lax.map(
            body, jnp.arange(ir.vars[axis].size // width, dtype=jnp.int32)
        )
        for i, (value, feas) in zip(needed, stacked, strict=True):
            axes, has_feas = out_axes[i]
            k = axes.index(axis)
            table[i] = tb.Table(
                _merge(x=value, axis=k),
                axes,
                _merge(x=feas, axis=k) if has_feas else None,
            )
        return frozendict(table)


def emit(plan: BellmanPlan) -> Program:
    """Return `fn(period, V_next, ...) -> V` for the plan's regime and period group."""
    return Program(plan=plan)


def _merge(*, x: ValueND, axis: int) -> ValueND:
    """Return (n_blocks, ..., width at axis, ...) as (..., n_blocks * width, ...)."""
    x = jnp.moveaxis(x, 0, axis)
    return x.reshape(
        (*x.shape[:axis], x.shape[axis] * x.shape[axis + 1], *x.shape[axis + 2 :])
    )


def _abstract(tree: ArgumentTree) -> ArgumentTree:
    return jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)), tree
    )


# --------------------------------------------------------------------------- admission


def compile_and_measure(
    *,
    fn: Program,
    v_specs: frozendict[RegimeName, jax.ShapeDtypeStruct],
    example: ProgramArguments,
) -> tuple[jax.stages.Compiled, int]:
    """Compile for the example's input shapes; return it and the bytes it needs.

    The compiled program is called with one mapping of the CoreProgram-style inputs
    (`arguments`), so it serves every parameter vector of the same shapes.
    """
    jitted = jax.jit(lambda kw: fn(**kw))
    specs = frozendict(
        {
            **jax.tree.map(
                lambda x: jax.ShapeDtypeStruct(np.shape(x), jnp.asarray(x).dtype),
                example,
            ),
            "next_regime_to_V_arr": v_specs,
        }
    )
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
    return frozendict(
        {
            **{name: jnp.asarray(ctx.grids[name]) for name in ctx.state_names},
            **{name: jnp.asarray(ctx.grids[name]) for name in ctx.action_names},
            "next_regime_to_V_arr": v_next,
            "flat_params": ctx.flat,
            "period": jnp.asarray(period, jnp.int32),
            "age": jnp.asarray(ctx.ages[period]),
        }
    )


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
    *, ctx: ModelContext, targets: tuple[RegimeName, ...]
) -> frozendict[RegimeName, jax.ShapeDtypeStruct]:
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
    return frozendict(out)


# Measured chunk workspaces of one regime and period group, by factor source,
# interpolation and scope.
type ChunkWorkspaces = frozendict[tuple[str, bool, tuple[VarName, ...]], int]


def attach_chunk_workspace(
    *,
    plan: BellmanPlan,
    ctx: ModelContext,
    period: int,
    workspaces: ChunkWorkspaces,
) -> tuple[BellmanPlan, ChunkWorkspaces]:
    """Measure, with XLA, the memory of one chunk of every build evaluated in chunks.

    A chunked build (`_evaluate`, more than `EVAL_CHUNK` points) holds one chunk of its
    body's intermediates at a time; how many XLA keeps alive depends on the body (what
    fuses), so it is measured rather than guessed: one small compile per build. The
    measurements already taken are passed in `workspaces`, and the function returns
    them with its own added; the caller shares them between the candidate plans of
    one context (one regime and period group) only, so a body is never planned with
    another model's measurement. Returns the plan with its steps' workspaces
    (`BellmanPlan.chunk_workspace`, which the cost model reads) and the measurements;
    `plan` itself, and every other candidate, keeps its estimate.
    """
    ir = plan.ir
    if ir.hooks is None:
        return plan, workspaces
    ws = dict(plan.chunk_workspace)
    measured = dict(workspaces)
    args = arguments(ctx=ctx, period=period, v_next=frozendict())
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
        key = (f.source, f.interp, scope)
        if key not in measured:
            fn = f.fn

            def chunk(
                *,
                flat_params: FlatParamsView,
                grids: Grids,
                period: Period,
                fn: FactorFunction = fn,
                scope: tuple[VarName, ...] = scope,
                sizes: tuple[int, ...] = sizes,
            ) -> ArgumentTree:
                params = Params(flat=flat_params)
                g = {**full, **grids}
                # the first block: the step has more than `EVAL_CHUNK` points
                idx = jnp.unravel_index(jnp.arange(EVAL_CHUNK), sizes)
                xs = [jnp.asarray(g[v])[i] for v, i in zip(scope, idx, strict=True)]
                return jax.vmap(
                    lambda *x: jax.tree.map(
                        jnp.asarray,
                        fn(
                            values=frozendict(zip(scope, x, strict=True)),
                            period=period,
                            params=params,
                        ),
                    )
                )(*xs)

            grids = frozendict(
                {k: args[k] for k in ir.states + ir.actions if k in args}
            )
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
            measured[key] = (
                int(m.temp_size_in_bytes + m.output_size_in_bytes) if m else 0
            )
        ws[s.id] = measured[key]
    return dataclasses.replace(plan, chunk_workspace=frozendict(ws)), frozendict(
        measured
    )
