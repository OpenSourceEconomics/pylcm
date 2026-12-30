"""koopmans: a Koopmans aggregator of the utility and the continuation.

`W(utility, CE, ...)` over the step's axes, its other arguments read from tables the
plan built. Each cell has scalar utility and continuation; other arguments retain
their original pytree containers, leaf dtypes and event shapes. A regime that chooses
with one aggregator and stores another evaluates both, on the `PROFILE` axis.
"""

from typing import cast

import jax
import jax.numpy as jnp
from dags import get_free_arguments

from _lcm.bellman_compiler.ir.graph import PROFILE, BellmanIR, VarName
from _lcm.bellman_compiler.ir.steps import Koopmans, Step
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.bellman_compiler.primitives.env import Env, EnvTable, as_table, value_of
from _lcm.bellman_compiler.primitives.registry import (
    EvalContext,
    Primitive,
    joint_axes,
)
from lcm.typing import ReferenceName, ValueND


def _impl(*, ctx: EvalContext, step: Step, env: Env) -> EnvTable:
    detail = step.detail
    aggregator = ctx.ir.aggregator
    if not isinstance(detail, Koopmans) or aggregator is None:
        msg = f"koopmans step {step.id} needs its parts and the IR's aggregator"
        raise TypeError(msg)
    inputs = frozendict(
        {
            ("utility", 0): tb.add(
                tables=tuple(as_table(env[i]) for i in detail.utility), order=ctx.order
            ),
            ("CE", 0): as_table(env[detail.continuation]),
            **{
                (argument.name, i): as_table(env[ref])
                for argument in aggregator.args
                for i, ref in enumerate(detail.args[argument.name])
            },
        }
    )
    axes = tuple(a for a in step.axes if a != PROFILE)

    reads = tuple(
        frozenset(get_free_arguments(fn, return_immutables=True))
        for fn in aggregator.fns
    )

    def cell(values: frozendict[tuple[ReferenceName, int], ValueND]) -> ValueND:
        """Return each aggregator's value at one cell; the one's alone if one."""
        arguments = frozendict(
            {
                "utility": values[("utility", 0)],
                "CE": values[("CE", 0)],
                **{
                    argument.name: jax.tree.unflatten(
                        argument.treedef,
                        tuple(
                            values[(argument.name, i)]
                            for i in range(len(argument.factors))
                        ),
                    )
                    for argument in aggregator.args
                },
            }
        )
        out = tuple(
            cast(
                "ValueND",
                fn(
                    ctx.params,
                    **{name: arguments[name] for name in arguments if name in read},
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
    w = over_axes(frozendict({name: value_of(t) for name, t in inputs.items()}))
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
