"""sum: sum draws out of weights and, once V' is read, out of an expectation table.

Before V' is read the weights alone are mixed (`tables.mix_weights`); after, the draw
is contracted against one expectation table (`tables.contract`, support-tracked).
"""

from _lcm.bellman_compiler.ir.graph import BellmanIR
from _lcm.bellman_compiler.ir.steps import Step
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import Env, EnvTable
from _lcm.bellman_compiler.primitives.registry import (
    EvalContext,
    Primitive,
    entries,
    joint_work,
)


def _impl(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    ins = [env[i] for i in step.inputs]
    ws = tuple(x for x in ins if isinstance(x, tb.Weight))
    ets = [x for x in ins if isinstance(x, tb.ETable)]
    out_axes = tuple(
        a for a in tb.union(*(t.axes for t in ins), order=ctx.order) if a in step.axes
    )
    if not ets:  # a draw summed out of weights only (before V' is read)
        return tb.mix_weights(weights=ws, out_axes=out_axes)
    (x,) = ets
    return tb.contract(weights=ws, x=x, out_axes=out_axes)


def _table_bytes(*, ir: BellmanIR, step: Step) -> int:
    """Float64 values and the three support flags of an expectation table."""
    return ir.size(step.axes) * 11


def _temp_bytes(
    *, ir: BellmanIR, step: Step, inputs: tuple[Step, ...], workspace: int | None
) -> int:
    """A split read: the finalized input and per point and corner a linear index (XLA
    fuses the corner values into the weighted sum). A contraction: the input's three
    support flags as float64 and each weight's support, and the four float64 einsum
    results before the flags (XLA fuses the flag casts into the einsums)."""
    del workspace
    out = ir.size(step.axes)
    if "split read" in step.note:
        x = max(
            (
                entries(ir=ir, step=s)
                for s in inputs
                if not (s.factor is not None and s.factor.interp)
            ),
            default=0,
        )
        return x * 8 + out * 4
    return max((entries(ir=ir, step=s) for s in inputs), default=0) * 8 + out * 16


def _work(*, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]) -> int:
    """A split read: two corners per output entry; a contraction: every entry of
    its inputs' joint axes."""
    if "split read" in step.note:
        return 2 * ir.size(step.axes)
    return joint_work(ir=ir, step=step, inputs=inputs)


PRIMITIVE = Primitive(
    kind="sum",
    work=_work,
    impl=_impl,
    table_bytes=_table_bytes,
    temp_bytes=_temp_bytes,
    doc=__doc__ or "",
)
