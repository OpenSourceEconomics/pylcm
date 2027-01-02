"""max: max (or log-sum-exp) one or more actions out of the tables that hold them.

- impl: add the tables under their masks and reduce by the action's semiring;
- members: the members' common choice, by the Pareto-weighted objective, each member
  keeping its own value at it (`tables.collective_max`);
- decoupled: the choice of the objective, with the stored value there
  (`tables.decoupled_max`), or the stored value's mean over the smoothed choice
  (`tables.decoupled_logsumexp`);
- stream: the max in blocks of the schedule's width, folded as it runs.
"""

import math

import jax
import jax.numpy as jnp

from _lcm.bellman_compiler.ir.algebra import Semiring
from _lcm.bellman_compiler.ir.graph import (
    MEMBER,
    PROFILE,
    BellmanIR,
    ParetoFunction,
    VarName,
)
from _lcm.bellman_compiler.ir.steps import Step
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import (
    Env,
    EnvTable,
    as_table,
    member_weights,
    slice_table,
    value_of,
)
from _lcm.bellman_compiler.primitives.registry import (
    EvalContext,
    Primitive,
    masked_table_bytes,
    reduced_axes,
)
from lcm.typing import BoolND, FloatND, LoopIndex, ValueND


def _added(*, ctx: EvalContext, step: Step, env: Env) -> tb.Table:
    return tb.add(tables=tuple(as_table(env[i]) for i in step.inputs), order=ctx.order)


def _with_unread(
    *,
    out: tb.Table,
    added: tb.Table,
    sizes: frozendict[VarName, int],
    semiring: Semiring,
    scale: float | FloatND,
) -> tb.Table:
    """Return `out` lifted by `scale * log(n)` for the `n` options no input reads.

    The smoothed max over n equal options is the value plus `scale * log(n)`: an
    action no input reads still widens the choice set, as under GridSearch. `sizes`:
    the options each reduced action contributes (a streamed block counts its width).
    """
    n = math.prod(size for a, size in sizes.items() if a not in added.axes)
    if semiring.name == "max" or n == 1:
        return out
    lift = scale * jnp.log(jnp.asarray(n, value_of(out).dtype))
    return tb.Table(value_of(out) + lift, out.axes, out.feas)


def _impl(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    semiring = ctx.ir.semiring_of(step.reduces[0])
    scale = semiring.scale_value(params=ctx.params)
    added = _added(ctx=ctx, step=step, env=env)
    return _with_unread(
        out=tb.reduce(t=added, axes_out=step.axes, semiring=semiring, scale=scale),
        added=added,
        sizes=frozendict({a: ctx.ir.vars[a].size for a in step.reduces}),
        semiring=semiring,
        scale=scale,
    )


def _members(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    if ctx.schedule.stream and ctx.schedule.stream[0] == step.id:
        msg = "a streamed max over a regime with several members"
        raise NotImplementedError(msg)
    added = _added(ctx=ctx, step=step, env=env)
    if MEMBER not in added.axes:
        # no member's value reads the reduced axes (an action only a constraint
        # reads): the common choice over them is the plain max of the feasibility
        semiring = ctx.ir.semiring_of(step.reduces[0])
        return tb.reduce(
            t=added,
            axes_out=step.axes,
            semiring=semiring,
            scale=semiring.scale_value(params=ctx.params),
        )
    weights, axes = member_weights(
        pareto=ctx.ir.pareto, grids=ctx.grids, period=ctx.period, params=ctx.params
    )
    if not set(axes) <= set(added.axes):
        # the members' values are the same along a state only their weights read
        target = tb.union(added.axes, axes, order=ctx.order)
        shape = tuple(ctx.grids[a].shape[0] if a in axes else 1 for a in target)
        added = tb.Table(
            _along(x=value_of(added), axes=added.axes, target=target, shape=shape),
            target,
            None
            if added.feas is None
            else _along(x=added.feas, axes=added.axes, target=target, shape=shape),
        )
    table, _ = tb.collective_max(
        t=added,
        axes_out=step.axes,
        member=MEMBER,
        weights=weights,
        weight_axes=axes,
    )
    return table


def _along[T: (ValueND, BoolND)](
    *, x: T, axes: tb.Axes, target: tb.Axes, shape: tuple[int, ...]
) -> T:
    """Return `x` over `target`, repeated along the axes `shape` gives a length."""
    wide = tb.expand(x=x, axes=axes, target=target)
    return jnp.broadcast_to(wide, jnp.broadcast_shapes(wide.shape, shape))


def _max_axes(
    *, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]
) -> tuple[VarName, ...]:
    """The inputs' joint axes less the reduced ones, and the Pareto weights' states."""
    axes = reduced_axes(ir=ir, step=step, inputs=inputs)
    if MEMBER in axes and isinstance(ir.pareto, ParetoFunction):
        return ir.order((*axes, *ir.pareto.scope))
    return axes


def _decoupled(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    if ctx.schedule.stream and ctx.schedule.stream[0] == step.id:
        msg = "a streamed max over a regime that chooses and stores two values"
        raise NotImplementedError(msg)
    added = _added(ctx=ctx, step=step, env=env)
    if PROFILE not in added.axes:
        # the terms that read these actions enter both values alike
        return _impl(ctx=ctx, step=step, env=env)
    semiring = ctx.ir.semiring_of(step.reduces[0])
    scale = semiring.scale_value(params=ctx.params)
    out = (
        tb.decoupled_max(t=added, axes_out=step.axes, profile=PROFILE)
        if semiring.name == "max"
        else tb.decoupled_logsumexp(
            t=added, axes_out=step.axes, profile=PROFILE, scale=scale
        )
    )
    return _with_unread(
        out=out,
        added=added,
        sizes=frozendict({a: ctx.ir.vars[a].size for a in step.reduces}),
        semiring=semiring,
        scale=scale,
    )


def _stream(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    """Return the max over one action in blocks of `width`, folded as it runs."""
    if not ctx.schedule.stream:
        msg = f"max step {step.id} is not streamed"
        raise ValueError(msg)
    tables = tuple(as_table(env[i]) for i in step.inputs)
    a = step.reduces[0]
    n = ctx.ir.vars[a].size
    width = min(ctx.schedule.stream[1], n)
    semiring = ctx.ir.semiring_of(a)
    scale = semiring.scale_value(params=ctx.params)

    def part(*, start: LoopIndex, block: int) -> tb.Table:
        """The max over the `block` points of `a` from `start`."""
        # each block adds scale * log(block) for an unread streamed action; folding
        # the blocks by the semiring adds the rest of scale * log(n)
        sizes = frozendict(
            {x: block if x == a else ctx.ir.vars[x].size for x in step.reduces}
        )
        here = frozendict({a: (start, block)})
        blk = tuple(as_table(slice_table(obj=t, blocks=here)) for t in tables)
        added = tb.add(tables=blk, order=ctx.order)
        r = _with_unread(
            out=tb.reduce(t=added, axes_out=step.axes, semiring=semiring, scale=scale),
            added=added,
            sizes=sizes,
            semiring=semiring,
            scale=scale,
        )
        f = r.feas if r.feas is not None else jnp.ones(value_of(r).shape, bool)
        return tb.Table(r.value, r.axes, f)

    init = part(start=0, block=width)

    # keyword-only-exempt: library-callback=jax.lax.fori_loop
    def body(
        b: LoopIndex, carry: tuple[ValueND, ValueND | None]
    ) -> tuple[ValueND, ValueND | None]:
        acc = tb.combine(
            a=tb.Table(carry[0], init.axes, carry[1]),
            b=part(start=b * width, block=width),
            semiring=semiring,
            scale=scale,
        )
        return value_of(acc), acc.feas

    full = n // width
    v, f = jax.lax.fori_loop(1, full, body, (value_of(init), init.feas))
    acc = tb.Table(v, init.axes, f)
    if n % width:
        # a width that does not divide the action leaves a shorter last block
        acc = tb.combine(
            a=acc,
            b=part(start=full * width, block=n % width),
            semiring=semiring,
            scale=scale,
        )
    return acc


PRIMITIVE = Primitive(
    kind="max",
    abstract_eval=_max_axes,
    table_bytes=masked_table_bytes,
    impl=_impl,
    members=_members,
    decoupled=_decoupled,
    stream=_stream,
    doc=__doc__ or "",
)
