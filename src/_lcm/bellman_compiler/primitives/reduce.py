"""max: max (or log-sum-exp) one or more actions out of the tables that hold them.

- impl: add the tables under their masks and reduce by the action's semiring;
- members: the members' common choice, by the Pareto-weighted objective, each member
  keeping its own value at it (`tables.collective_max`);
- stream: the max in blocks of the schedule's width, folded as it runs.
"""

import jax
import jax.numpy as jnp

from _lcm.bellman_compiler.ir.graph import MEMBER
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
from lcm.typing import ScalarInt, ValueND


def _added(*, ctx: EvalContext, step: Step, env: Env) -> tb.Table:
    return tb.add(tables=[as_table(env[i]) for i in step.inputs], order=ctx.order)


def _impl(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    semiring = ctx.ir.semiring_of(step.reduces[0])
    return tb.reduce(
        t=_added(ctx=ctx, step=step, env=env), axes_out=step.axes, semiring=semiring
    )


def _members(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    if ctx.schedule.stream and ctx.schedule.stream[0] == step.id:
        msg = "a streamed max over a regime with several members"
        raise NotImplementedError(msg)
    table, _ = tb.collective_max(
        t=_added(ctx=ctx, step=step, env=env),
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

    def part(b: ScalarInt | int) -> tb.Table:
        here = {a: (b * width, width)}
        blk = [as_table(slice_table(obj=t, blocks=here)) for t in tables]
        r = tb.reduce(
            t=tb.add(tables=blk, order=ctx.order), axes_out=step.axes, semiring=semiring
        )
        f = r.feas if r.feas is not None else jnp.ones(value_of(r).shape, bool)
        return tb.Table(r.value, r.axes, f)

    init = part(0)

    # keyword-only-exempt: library-callback=jax.lax.fori_loop
    def body(
        b: ScalarInt | int, carry: tuple[ValueND, ValueND | None]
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
