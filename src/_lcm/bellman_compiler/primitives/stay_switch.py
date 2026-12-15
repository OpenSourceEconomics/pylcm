"""stay_switch: the stay/switch split of a max.

`max_e [g(e, l) + [e != l] d] = max(g(l, l), max_{e != l} g(e, l) + d)`: the switch
cost leaves the max.
"""

from _lcm.bellman_compiler.ir.graph import BellmanIR, VarName
from _lcm.bellman_compiler.ir.steps import StaySwitchParts, Step
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import Env, EnvTable, as_table
from _lcm.bellman_compiler.primitives.registry import (
    EvalContext,
    Primitive,
    joint_axes,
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
    g = tb.add(tables=tuple(as_table(env[i]) for i in detail.values), order=ctx.order)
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


def _axes(
    *, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]
) -> tuple[tuple[VarName, ...], tuple[VarName, ...]]:
    """Return the inner max's axes and the step's: the values (or, with none, the
    switch cost) and the state; then those less the action, plus the switch cost's."""
    if not isinstance(step.detail, StaySwitchParts):
        msg = f"step {step.id} has no stay/switch parts"
        raise TypeError(msg)
    parts = step.detail
    by_id = {s.id: s for s in inputs}
    values = tuple(by_id[i] for i in parts.values) or (by_id[parts.switch_cost],)
    inner = ir.order(frozenset(joint_axes(ir=ir, inputs=values)) | {parts.state})
    out = ir.order(
        (frozenset(inner) - set(step.reduces)) | set(by_id[parts.switch_cost].axes)
    )
    return inner, out


def _abstract_eval(
    *, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]
) -> tuple[VarName, ...]:
    """The values' axes and the state, less the action, plus the switch cost's."""
    return _axes(ir=ir, step=step, inputs=inputs)[1]


def _work(*, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]) -> int:
    """The inner max over every entry, then the comparison with staying."""
    inner, out = _axes(ir=ir, step=step, inputs=inputs)
    return ir.size(inner) + ir.size(out)


register(
    Primitive(
        kind="stay_switch",
        abstract_eval=_abstract_eval,
        work=_work,
        table_bytes=masked_table_bytes,
        impl=_impl,
        doc=__doc__ or "",
    )
)
