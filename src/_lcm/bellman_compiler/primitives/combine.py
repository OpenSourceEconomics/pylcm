"""combine: beta * sum_r P_r E_r / sum_r P_r, finalized into a term.

Each target's expectation is scaled by its own weights and mixed by its regime
probability (`tables.regime_mixture`, support-tracked); a mixed expectation is already
P-weighted. The discount factors multiply the result.
"""

from _lcm.bellman_compiler.ir.graph import BellmanIR
from _lcm.bellman_compiler.ir.steps import Combination, Step
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import (
    Env,
    EnvTable,
    as_etable,
    as_weight,
    value_of,
)
from _lcm.bellman_compiler.primitives.registry import (
    EvalContext,
    Primitive,
    joint_work,
    register,
)


def _impl(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    detail = step.detail
    if not isinstance(detail, Combination):
        msg = f"combine step {step.id} has no blocks"
        raise TypeError(msg)
    order = ctx.order
    parts: list[tb.ETable] = []
    probs: list[tb.Weight] = []
    prescaled: list[int] = []
    for e_id, p_ids in detail.blocks:
        e = as_etable(env[e_id])
        if e_id in detail.mixed:
            # already P-weighted; a NaN from a zero-mass draw counts only where
            # some mixed target has positive probability, as in separate blocks
            ws = tuple(as_weight(env[ps[0]]) for ps in detail.mixed[e_id])
            parts.append(tb.mask_nan(x=e, probs=ws, order=order))
            probs.extend(ws)
            prescaled.append(len(ws))
            continue
        for p in p_ids[1:]:
            e = tb.scale(x=e, w=as_weight(env[p]), order=order)
        parts.append(e)
        probs.append(as_weight(env[p_ids[0]]))
        prescaled.append(0)
    mix = tb.regime_mixture(
        parts=tuple(parts),
        probs=tuple(probs),
        order=order,
        prescaled=tuple(prescaled),
    )
    for d in detail.discount:
        w = as_weight(env[d])
        axes = tb.union(mix.axes, w.axes, order=order)
        mix = tb.Table(
            tb.expand(x=value_of(mix), axes=mix.axes, target=axes)
            * tb.expand(x=w.dense(), axes=w.axes, target=axes),
            axes,
            None,
        )
    return mix


def _work(*, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]) -> int:
    """Every entry of the joint axes, once per target block."""
    return joint_work(ir=ir, step=step, inputs=inputs) * len(ir.blocks)


register(Primitive(kind="combine", work=_work, impl=_impl, doc=__doc__ or ""))
