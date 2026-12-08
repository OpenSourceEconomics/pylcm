"""mix: weight targets with the same draws by their regime probabilities and add them.

The `target_mixing` rule's step: `sum_r P_r x_r`, each `x_r` scaled by all its block's
weights, before the shared expectation runs once on the mixed table.
"""

from _lcm.bellman_compiler.ir.steps import Mixing, Step
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import Env, EnvTable, as_etable, as_weight
from _lcm.bellman_compiler.primitives.registry import EvalContext, Primitive, register


def _impl(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    detail = step.detail
    if not isinstance(detail, Mixing):
        msg = f"mix step {step.id} has no mixing parts"
        raise TypeError(msg)
    xs = []
    for x_id, p_ids in detail.parts:
        x = as_etable(env[x_id])
        for p in p_ids:
            x = tb.scale(x=x, w=as_weight(env[p]), order=ctx.order)
        xs.append(x)
    return tb.esum(xs=xs, order=ctx.order)


register(Primitive(kind="mix", impl=_impl, doc=__doc__ or ""))
