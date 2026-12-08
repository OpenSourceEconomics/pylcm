"""final: add the remaining terms; infeasible cells become -inf.

The value is broadcast over its axes and any axes the plan keeps (`BellmanIR.keep`),
with its feasibility mask. Deciding under taste shocks, the conditional values over
the discrete actions are kept for the draw.
"""

import jax.numpy as jnp

from _lcm.bellman_compiler.ir.graph import BellmanIR, VarName
from _lcm.bellman_compiler.ir.steps import Step
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import Env, EnvTable, as_table
from _lcm.bellman_compiler.primitives.registry import (
    Argmax,
    EvalContext,
    Primitive,
    masked_table_bytes,
    register,
)


def _added(*, ctx: EvalContext, step: Step, env: Env) -> tb.Table:
    tables = [as_table(env[i]) for i in step.inputs]
    return (
        tb.add(tables=tables, order=ctx.order)
        if tables
        else tb.Table(jnp.zeros(()), ())
    )


def _impl(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    t = _added(ctx=ctx, step=step, env=env)
    shape = tuple(ctx.grids[a].shape[0] for a in step.axes)
    return tb.Table(
        jnp.broadcast_to(
            tb.expand(x=tb.masked(t), axes=t.axes, target=step.axes), shape
        ),
        step.axes,
        None
        if t.feas is None
        else jnp.broadcast_to(
            tb.expand(x=t.feas, axes=t.axes, target=step.axes), shape
        ),
    )


def _decide(*, ctx: EvalContext, step: Step, env: Env) -> tuple[EnvTable, Argmax]:
    if ctx.drawn:
        return _added(
            ctx=ctx, step=step, env=env
        ), None  # the conditional values to draw over
    return _impl(ctx=ctx, step=step, env=env), None


def _abstract_eval(
    *, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]
) -> tuple[VarName, ...]:
    """The value function's axes."""
    del step, inputs
    return ir.output_axes


def _work(*, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]) -> int:
    del inputs
    return ir.size(step.axes)


register(
    Primitive(
        kind="final",
        abstract_eval=_abstract_eval,
        work=_work,
        table_bytes=masked_table_bytes,
        impl=_impl,
        decide=_decide,
        doc=__doc__ or "",
    )
)
