"""koopmans: a Koopmans aggregator of the utility and the continuation.

`W(utility, CE, ...)` over the step's axes, its other arguments read from parameters
or from tables the plan built.
"""

import jax.numpy as jnp

from _lcm.bellman_compiler.ir import params
from _lcm.bellman_compiler.ir.steps import Koopmans, Step
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import Env, EnvTable, as_table, value_of
from _lcm.bellman_compiler.primitives.registry import EvalContext, Primitive, register
from lcm.typing import ParameterName, ValueND


def _impl(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    detail = step.detail
    aggregator = ctx.ir.aggregator
    if not isinstance(detail, Koopmans) or aggregator is None:
        msg = f"koopmans step {step.id} needs its parts and the IR's aggregator"
        raise TypeError(msg)
    u = tb.add(tables=tuple(as_table(env[i]) for i in detail.utility), order=ctx.order)
    ce = as_table(env[detail.continuation])
    axes = step.axes
    kw: dict[ParameterName, ValueND] = {}
    for name, (kind, ref) in aggregator.args.items():
        if kind == "param":
            kw[name] = jnp.asarray(params.get(regime=ref[0], key=ref[1]))
        else:
            ref_id = detail.args[name]
            if ref_id is None:
                msg = f"the aggregator's argument {name} has no table"
                raise ValueError(msg)
            a = as_table(env[ref_id])
            kw[name] = tb.expand(x=value_of(a), axes=a.axes, target=axes)
    w = aggregator.fn(
        utility=tb.expand(x=value_of(u), axes=u.axes, target=axes),
        CE=tb.expand(x=value_of(ce), axes=ce.axes, target=axes),
        **kw,
    )
    inputs = [as_table(env[i]) for i in step.inputs]
    shape = jnp.broadcast_shapes(
        jnp.shape(w),
        *(
            tb.expand(x=t.value, axes=t.axes, target=axes).shape
            for t in inputs
            if t.value is not None
        ),
    )
    return tb.Table(jnp.broadcast_to(w, shape), axes, None)


register(Primitive(kind="koopmans", impl=_impl, doc=__doc__ or ""))
