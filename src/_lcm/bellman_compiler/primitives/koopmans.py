"""koopmans: a Koopmans aggregator of the utility and the continuation.

`W(utility, CE, ...)` over the step's axes, its other arguments read from tables the
plan built. The aggregator is called with one cell's values, as under GridSearch: the
utility and the continuation as scalars, any other argument as its function returns it,
a tuple or a mapping included. A regime that chooses with one aggregator and stores
another evaluates both, on the `PROFILE` axis.
"""

from typing import cast

import jax
import jax.numpy as jnp
from dags import get_free_arguments

from _lcm.bellman_compiler.ir.graph import PROFILE, BellmanIR, VarName
from _lcm.bellman_compiler.ir.steps import Koopmans, Step
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import (
    Env,
    EnvTable,
    as_cells,
    as_table,
    value_of,
)
from _lcm.bellman_compiler.primitives.registry import (
    EvalContext,
    Primitive,
    joint_axes,
)
from _lcm.typing import ArgumentTree
from lcm.typing import ReferenceName, ValueND


def _impl(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    detail = step.detail
    aggregator = ctx.ir.aggregator
    if not isinstance(detail, Koopmans) or aggregator is None:
        msg = f"koopmans step {step.id} needs its parts and the IR's aggregator"
        raise TypeError(msg)
    utility = tb.add(
        tables=tuple(as_table(env[i]) for i in detail.utility), order=ctx.order
    )
    continuation = as_table(env[detail.continuation])
    inputs = frozendict(
        {
            "utility": tb.Cells(value_of(utility), utility.axes),
            "CE": tb.Cells(value_of(continuation), continuation.axes),
            **{name: as_cells(env[ref]) for name, ref in detail.args.items()},
        }
    )
    axes = tuple(a for a in step.axes if a != PROFILE)

    reads = tuple(
        frozenset(get_free_arguments(fn, return_immutables=True))
        for fn in aggregator.fns
    )

    def cell(values: frozendict[ReferenceName, ArgumentTree]) -> ValueND:
        """Return each aggregator's value at one cell; the one's alone if one."""
        out = tuple(
            cast(
                "ValueND",
                fn(
                    ctx.params,
                    **{name: value for name, value in values.items() if name in read},
                ),
            )
            for fn, read in zip(aggregator.fns, reads, strict=True)
        )
        return jnp.stack(out) if ctx.ir.decoupled else out[0]

    over_axes = cell
    for a in reversed(axes):
        carried = frozendict(
            {name: 0 if a in t.axes else None for name, t in inputs.items()}
        )
        over_axes = jax.vmap(over_axes, in_axes=(carried,))
    w = over_axes(frozendict({name: t.value for name, t in inputs.items()}))
    if not ctx.ir.decoupled:
        return tb.Table(w, axes, None)
    # the aggregators' own axis comes out last
    return tb.Table(jnp.moveaxis(w, -1, step.axes.index(PROFILE)), step.axes, None)


def _abstract_eval(
    *, ir: BellmanIR, step: Step, inputs: tuple[Step, ...]
) -> tuple[VarName, ...]:
    """The inputs' joint axes, and the two aggregators' with a `Decoupled` one."""
    del step
    axes = frozenset(joint_axes(ir=ir, inputs=inputs))
    return ir.order(axes | {PROFILE}) if ir.decoupled else ir.order(axes)


PRIMITIVE = Primitive(
    kind="koopmans", impl=_impl, abstract_eval=_abstract_eval, doc=__doc__ or ""
)
