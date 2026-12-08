"""outer_sum: sum the current shocks out, outside every action.

A zero-weight row contributes nothing, whatever its value. Deciding, the agent's
shocks are realised: one row, nothing to sum.
"""

import jax.numpy as jnp

from _lcm.bellman_compiler.ir.steps import OuterSum, Step
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import (
    Env,
    EnvTable,
    as_table,
    as_weight,
    value_of,
)
from _lcm.bellman_compiler.primitives.registry import (
    Argmax,
    EvalContext,
    Primitive,
    register,
)


def _summed(*, ctx: EvalContext, step: Step, env: Env) -> tuple[tb.Table, OuterSum]:
    detail = step.detail
    if not isinstance(detail, OuterSum):
        msg = f"outer_sum step {step.id} has no parts"
        raise TypeError(msg)
    t = tb.add(tables=[as_table(env[i]) for i in detail.parts], order=ctx.order)
    return t, detail


def _impl(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    t, detail = _summed(ctx=ctx, step=step, env=env)
    v = tb.masked(t)  # infeasible -> -inf
    w = as_weight(env[detail.weight])
    axes = tb.union(t.axes, w.axes, order=ctx.order)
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


def _decide(*, ctx: EvalContext, step: Step, env: Env) -> tuple[EnvTable, Argmax]:
    t, _ = _summed(ctx=ctx, step=step, env=env)
    keep = tuple(a for a in t.axes if a not in step.reduces)
    take = tuple(0 if a in step.reduces else slice(None) for a in t.axes)
    return tb.Table(
        value_of(t)[take], keep, None if t.feas is None else t.feas[take]
    ), None


register(Primitive(kind="outer_sum", impl=_impl, decide=_decide, doc=__doc__ or ""))
