"""stay_switch: the stay/switch split of a max.

`max_e [g(e, l) + [e != l] d] = max(g(l, l), max_{e != l} g(e, l) + d)`: the switch
cost leaves the max. Deciding, the argmax over `e` is kept for the backtrack.
"""

from _lcm.bellman_compiler.ir.steps import StaySwitchParts, Step
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import Env, EnvTable, as_table
from _lcm.bellman_compiler.primitives.registry import (
    Argmax,
    EvalContext,
    Primitive,
    masked_table_bytes,
    register,
)


def _parts(
    *, ctx: EvalContext, step: Step, env: Env
) -> tuple[tb.Table, tb.Table, StaySwitchParts]:
    detail = step.detail
    if not isinstance(detail, StaySwitchParts):
        msg = f"stay_switch step {step.id} has no parts"
        raise TypeError(msg)
    g = tb.add(tables=[as_table(env[i]) for i in detail.values], order=ctx.order)
    return g, as_table(env[detail.switch_cost]), detail


def _impl(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    g, d, detail = _parts(ctx=ctx, step=step, env=env)
    action = step.reduces[0]
    return tb.stay_switch(
        g=g,
        action=action,
        state=detail.state,
        d=d,
        order=ctx.order,
        grid_a=ctx.grids[action],
        grid_l=ctx.grids[detail.state],
    )


def _decide(*, ctx: EvalContext, step: Step, env: Env) -> tuple[EnvTable, Argmax]:
    g, d, detail = _parts(ctx=ctx, step=step, env=env)
    action = step.reduces[0]
    return tb.stay_switch_with_argmax(
        g=g,
        action=action,
        state=detail.state,
        d=d,
        order=ctx.order,
        grid_a=ctx.grids[action],
        grid_l=ctx.grids[detail.state],
    )


register(
    Primitive(
        kind="stay_switch",
        table_bytes=masked_table_bytes,
        impl=_impl,
        decide=_decide,
        doc=__doc__ or "",
    )
)
