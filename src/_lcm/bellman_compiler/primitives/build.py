"""build: evaluate one factor over its scope.

A read takes V' (a plain read keeps V''s axes; a joint read interpolates every
interpolated axis, as GridSearch); any other factor runs its function over the product
of its scope's grids. Deciding, a read is taken at the agent's states, and a weight
past the outer nodes extends linearly as pylcm's continuation does.
"""

import jax.numpy as jnp

from _lcm.bellman_compiler.ir.graph import BellmanIR, Factor, VarName
from _lcm.bellman_compiler.ir.steps import EVAL_CHUNK, Step
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import Env, EnvTable, evaluate, slice_array
from _lcm.bellman_compiler.primitives.registry import (
    Argmax,
    EvalContext,
    Primitive,
    at_agent,
    register,
)


def _build(  # noqa: C901, PLR0911 - one branch per factor kind
    *, ctx: EvalContext, step: Step, agent: bool
) -> EnvTable:
    ir, grids, period = ctx.ir, ctx.grids, ctx.period
    f = step.factor
    if f is None:
        msg = f"step {step.id} builds no factor"
        raise ValueError(msg)
    if f.kind == "read":
        if f.block is None:
            msg = f"read {f.id} has no target"
            raise ValueError(msg)
        arr = slice_array(
            arr=jnp.asarray(ctx.v_next[f.block]), axes=f.read_axes, blocks=ctx.blocks
        )
        if agent:
            arr = at_agent(ctx=ctx, arr=arr, axes=f.read_axes, interpolate=True)
        if not f.coords:
            return tb.etable(v=arr, axes=f.read_axes)
        # joint read of every interpolated axis, as GridSearch: one map_coordinates
        coords = {
            i: (evaluate(fn=fn, scope=sc, grids=grids, period=period), sc)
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
    if f.fn is None:
        msg = f"factor {f.id} has no function"
        raise ValueError(msg)
    scope = tuple(a for a in step.axes if a != f.out_var)
    val = evaluate(fn=f.fn, scope=scope, grids=grids, period=period)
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
    if f.extend is not None and (agent or f.extend[2]):
        # beyond the outer nodes, pylcm's linear extension of the
        # continuation: w + d * (w - neighbour) (d = 0 between nodes)
        nb = evaluate(fn=f.extend[0], scope=scope, grids=grids, period=period)
        dist = evaluate(fn=f.extend[1], scope=scope, grids=grids, period=period)
        return tb.Weight(
            w=val + jnp.asarray(dist)[..., None] * (val - nb),
            axes=(*scope, f.out_var),
            interp=f.interp,
            signed=True,
        )
    return tb.Weight(w=val, axes=(*scope, f.out_var), interp=f.interp)


def _impl(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    del env
    return _build(ctx=ctx, step=step, agent=False)


def _decide(*, ctx: EvalContext, step: Step, env: Env) -> tuple[EnvTable, Argmax]:
    del env
    return _build(ctx=ctx, step=step, agent=True), None


def _table_bytes(*, ir: BellmanIR, step: Step) -> int:
    """Float64 values; a read's support flags; a mask's booleans; a coordinate."""
    n = ir.size(step.axes)
    f = step.factor
    if f is not None and f.kind == "read":
        return n * 11
    if f is not None and f.kind == "mask":
        return n
    if f is not None and f.interp and f.out_var is not None:
        return n // ir.vars[f.out_var].size * 8  # the coordinate
    return n * 8


def _temp_bytes(*, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]) -> int:
    """A chunked evaluation keeps its padded output while slicing it, and a chunk of
    the body's intermediates (measured by XLA, see `codegen.attach_chunk_workspace`);
    a joint read keeps per point and corner an int32 index and a value."""
    del inputs
    f = step.factor
    if f is None:
        msg = f"step {step.id} builds no factor"
        raise ValueError(msg)
    if f.kind == "read" and not f.coords:
        return 0
    out = ir.size(step.axes)
    n = out // (ir.vars[f.out_var].size if f.interp and f.out_var is not None else 1)
    # otherwise 16 values per point of a chunk
    ws = ir.hooks.chunk_workspace.get(step.id) if ir.hooks else None
    if n > EVAL_CHUNK:
        b = n * 8 + (ws if ws is not None else EVAL_CHUNK * 8 * 16)
    else:
        b = n * 8 * 2
    if f.coords:
        b += out * (4 + 8) * 2 ** sum(not c[3] for c in f.coords)
    return b


def _factor(step: Step) -> Factor:
    f = step.factor
    if f is None:
        msg = f"step {step.id} builds no factor"
        raise ValueError(msg)
    return f


def _abstract_eval(
    *, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]
) -> tuple[VarName, ...]:
    """A plain read: the axes of V' it reads; any other factor: its full scope."""
    del inputs
    f = _factor(step)
    return (
        tuple(f.read_axes)
        if f.kind == "read" and not f.coords
        else ir.order(f.full_scope)
    )


def _work(*, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]) -> int:
    """Every entry, once per interpolation corner; a split read only its
    coordinate."""
    del inputs
    f = _factor(step)
    n = ir.size(step.axes) * (2 ** sum(not c[3] for c in f.coords) if f.coords else 1)
    if f.kind == "weight" and f.interp and f.out_var is not None:
        # a split read stores the coordinate, not weights over the read axis
        n //= ir.vars[f.out_var].size
    return n


register(
    Primitive(
        kind="build",
        abstract_eval=_abstract_eval,
        work=_work,
        impl=_impl,
        decide=_decide,
        table_bytes=_table_bytes,
        temp_bytes=_temp_bytes,
        doc=__doc__ or "",
    )
)
