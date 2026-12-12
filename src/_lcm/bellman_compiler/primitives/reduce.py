"""max: max (or log-sum-exp) one or more actions out of the tables that hold them.

- impl: add the tables under their masks and reduce by the action's semiring;
- members: the members' common choice, by the Pareto-weighted objective, each member
  keeping its own value at it (`tables.collective_max`);
- stream: the max in blocks of the schedule's width, folded as it runs.
"""

import math

import jax
import jax.numpy as jnp

from _lcm.bellman_compiler.ir.algebra import Semiring
from _lcm.bellman_compiler.ir.graph import MEMBER, VarName
from _lcm.bellman_compiler.ir.steps import Step
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import (
    Env,
    EnvTable,
    as_table,
    slice_table,
    value_of,
)
from _lcm.bellman_compiler.primitives.registry import (
    EvalContext,
    Primitive,
    masked_table_bytes,
    register,
)
from lcm.typing import LoopIndex, ValueND


def _added(*, ctx: EvalContext, step: Step, env: Env) -> tb.Table:
    return tb.add(tables=[as_table(env[i]) for i in step.inputs], order=ctx.order)


def _with_unread(
    *,
    out: tb.Table,
    added: tb.Table,
    sizes: frozendict[VarName, int],
    semiring: Semiring,
) -> tb.Table:
    """Return `out` lifted by `scale * log(n)` for the `n` options no input reads.

    The smoothed max over n equal options is the value plus `scale * log(n)`: an
    action no input reads still widens the choice set, as under GridSearch. `sizes`:
    the options each reduced action contributes (a streamed block counts its width).
    """
    n = math.prod(size for a, size in sizes.items() if a not in added.axes)
    if semiring.name == "max" or n == 1:
        return out
    lift = semiring.scale_value() * jnp.log(jnp.asarray(n, value_of(out).dtype))
    return tb.Table(value_of(out) + lift, out.axes, out.feas)


def _impl(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    semiring = ctx.ir.semiring_of(step.reduces[0])
    added = _added(ctx=ctx, step=step, env=env)
    return _with_unread(
        out=tb.reduce(t=added, axes_out=step.axes, semiring=semiring),
        added=added,
        sizes=frozendict({a: ctx.ir.vars[a].size for a in step.reduces}),
        semiring=semiring,
    )


def _members(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    if ctx.schedule.stream and ctx.schedule.stream[0] == step.id:
        msg = "a streamed max over a regime with several members"
        raise NotImplementedError(msg)
    added = _added(ctx=ctx, step=step, env=env)
    if MEMBER not in added.axes:
        # no member's value reads the reduced axes (an action only a constraint
        # reads): the common choice over them is the plain max of the feasibility
        return tb.reduce(
            t=added, axes_out=step.axes, semiring=ctx.ir.semiring_of(step.reduces[0])
        )
    table, _ = tb.collective_max(
        t=added,
        axes_out=step.axes,
        member=MEMBER,
        weights=ctx.ir.pareto,
    )
    return table


def _stream(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    """Return the max over one action in blocks of `width`, folded as it runs."""
    if not ctx.schedule.stream:
        msg = f"max step {step.id} is not streamed"
        raise ValueError(msg)
    width = ctx.schedule.stream[1]
    tables = [as_table(env[i]) for i in step.inputs]
    a = step.reduces[0]
    semiring = ctx.ir.semiring_of(a)

    # each block adds scale * log(width) for an unread streamed action; folding the
    # n / width blocks by the semiring adds the rest of scale * log(n)
    sizes = frozendict(
        {x: width if x == a else ctx.ir.vars[x].size for x in step.reduces}
    )

    def part(b: LoopIndex) -> tb.Table:
        here = frozendict({a: (b * width, width)})
        blk = [as_table(slice_table(obj=t, blocks=here)) for t in tables]
        added = tb.add(tables=blk, order=ctx.order)
        r = _with_unread(
            out=tb.reduce(t=added, axes_out=step.axes, semiring=semiring),
            added=added,
            sizes=sizes,
            semiring=semiring,
        )
        f = r.feas if r.feas is not None else jnp.ones(value_of(r).shape, bool)
        return tb.Table(r.value, r.axes, f)

    init = part(0)

    # keyword-only-exempt: library-callback=jax.lax.fori_loop
    def body(
        b: LoopIndex, carry: tuple[ValueND, ValueND | None]
    ) -> tuple[ValueND, ValueND | None]:
        acc = tb.combine(
            a=tb.Table(carry[0], init.axes, carry[1]), b=part(b), semiring=semiring
        )
        return value_of(acc), acc.feas

    v, f = jax.lax.fori_loop(
        1, ctx.ir.vars[a].size // width, body, (value_of(init), init.feas)
    )
    return tb.Table(v, init.axes, f)


register(
    Primitive(
        kind="max",
        table_bytes=masked_table_bytes,
        impl=_impl,
        members=_members,
        stream=_stream,
        doc=__doc__ or "",
    )
)
