"""lottery: a nonlinear certainty equivalent over every target's nodes.

No draw is summed before the transform: every target's nodes meet in one step, laid
end to end, and the certainty equivalent reduces the whole joint lottery, as GridSearch.
"""

import jax.numpy as jnp

from _lcm.bellman_compiler.ir.graph import BellmanIR
from _lcm.bellman_compiler.ir.steps import LotteryNodes, Step
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import Env, EnvTable, as_weight
from _lcm.bellman_compiler.primitives.registry import (
    EvalContext,
    Primitive,
    joint_axes,
)
from lcm.typing import FloatND, IntND


def _impl(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    detail = step.detail
    lottery = ctx.ir.lottery
    if not isinstance(detail, LotteryNodes) or lottery is None:
        msg = f"lottery step {step.id} needs its nodes and the IR's lottery"
        raise TypeError(msg)
    blocks_in: list[tb.LotteryBlock] = []
    for tables, p_ids, _ in detail.blocks:
        xs = [env[i] for i in tables]
        blocks_in.append(
            (
                tuple(x for x in xs if isinstance(x, tb.ETable)),
                (
                    *(x for x in xs if isinstance(x, tb.Weight)),
                    *(as_weight(env[p]) for p in p_ids),
                ),
                as_weight(env[p_ids[0]]) if p_ids else None,
            )
        )

    def aggregate_scaled(
        *, values: FloatND, coefficients: FloatND, shifts: IntND
    ) -> FloatND:
        ce_params = frozendict(
            {
                a: jnp.asarray(ctx.params.get(regime=k[0], key=k[1]))
                for a, k in lottery.params.items()
            }
        )
        return lottery.ce.aggregate_scaled(
            values=values, coefficients=coefficients, shifts=shifts, params=ce_params
        )

    return tb.lottery(
        blocks=tuple(blocks_in),
        out_axes=step.axes,
        order=ctx.order,
        aggregate_scaled=aggregate_scaled,
    )


def _temp_bytes(
    *, ir: BellmanIR, step: Step, inputs: tuple[Step, ...], workspace: int | None
) -> int:
    """The concatenated lottery over every node (the step's work: the nodes over
    the output): values, coefficients, the neutralized values and the transformed
    values, each node's int32 shift, and the stacked factors of its probability,
    at most one per table and regime weight of its block."""
    del ir, inputs, workspace
    if not isinstance(step.detail, LotteryNodes):
        msg = f"step {step.id} has no lottery nodes"
        raise TypeError(msg)
    n_factors = max(
        (len(tables) + len(p) for tables, p, _ in step.detail.blocks), default=0
    )
    return step.work * (8 * 4 + 4 + 8 * n_factors)


def _work(*, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]) -> int:
    """Every entry of each target's joint axes, once."""
    if not isinstance(step.detail, LotteryNodes):
        msg = f"step {step.id} has no lottery nodes"
        raise TypeError(msg)
    by_id = {s.id: s for s in inputs}
    return sum(
        ir.size(joint_axes(ir=ir, inputs=tuple(by_id[i] for i in (*tables, *p))))
        for tables, p, _ in step.detail.blocks
    )


PRIMITIVE = Primitive(
    kind="lottery",
    work=_work,
    impl=_impl,
    temp_bytes=_temp_bytes,
    doc=__doc__ or "",
)
