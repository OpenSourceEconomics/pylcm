"""The values a plan's steps leave behind, and the helpers every interpreter shares.

A step's output is a table, an expectation table or weights (`tables.py`). These helpers
evaluate a factor over its scope, cut a table to a loop block, and check what kind of
table a rule receives.
"""

import math
from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Int

from _lcm.bellman_compiler.ir.graph import (
    FactorFunction,
    ParetoFunction,
    Period,
    VarName,
    VarValues,
)
from _lcm.bellman_compiler.ir.params import Params
from _lcm.bellman_compiler.ir.steps import EVAL_CHUNK, StepId
from _lcm.bellman_compiler.primitives import tables as tb
from _lcm.typing import ArgumentTree
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import FloatND, ReferenceName, RegimeName, ScalarInt, ValueND

# What a step leaves behind: a table, an expectation table, weights or an aggregator's
# argument.
type EnvTable = tb.Table | tb.ETable | tb.Weight | tb.Cells

# The tables a step reads, by step id: its inputs' tables (`Step.inputs`).
type Env = frozendict[StepId, EnvTable]

type Grids = frozendict[VarName, ValueND]

# The loop blocks a step runs in: per looped axis its start and width.
type Blocks = frozendict[VarName, tuple[ScalarInt | int, int]]

# Indices into one grid, in JAX's default integer width.
type IndexVector = Int[jax.Array, "_"]  # noqa: F821

# Each target's next-period value, over its states.
type ValueInputs = frozendict[RegimeName, FloatND]

# A program's inputs, laid out like GridSearch's CoreProgram arguments.
type ProgramArguments = frozendict[ReferenceName, ArgumentTree]


def evaluate(
    *,
    fn: FactorFunction,
    scope: tuple[VarName, ...],
    grids: Grids,
    period: Period,
    params: Params,
) -> ValueND:
    """Return the array `fn` gives at every point of the product of `scope`'s grids."""

    def at(values: VarValues) -> ValueND:
        return jnp.asarray(fn(values=values, period=period, params=params))

    return cast("ValueND", _over_scope(at=at, scope=scope, grids=grids))


def member_weights(
    *,
    pareto: tuple[float, ...] | ParetoFunction,
    grids: Grids,
    period: Period,
    params: Params,
) -> tuple[tuple[float | FloatND, ...], tuple[VarName, ...]]:
    """Return each member's Pareto weight, and the axes the weights are tables over."""
    if not isinstance(pareto, ParetoFunction):
        return pareto, ()
    table = evaluate(
        fn=pareto.fn, scope=pareto.scope, grids=grids, period=period, params=params
    )
    return tuple(table[..., k] for k in range(table.shape[-1])), pareto.scope


def evaluate_cells(
    *,
    fn: FactorFunction,
    scope: tuple[VarName, ...],
    grids: Grids,
    period: Period,
    params: Params,
) -> tb.Cells:
    """Return the tuple or mapping `fn` gives at every point of `scope`'s grids.

    One evaluation of `fn` per point fills every leaf.
    """

    def at(values: VarValues) -> ArgumentTree:
        return jax.tree.map(
            jnp.asarray, fn(values=values, period=period, params=params)
        )

    return tb.Cells(_over_scope(at=at, scope=scope, grids=grids), scope)


def _over_scope(
    *,
    at: Callable[[VarValues], ArgumentTree],
    scope: tuple[VarName, ...],
    grids: Grids,
) -> ArgumentTree:
    """Return `at` at every point of the product of `scope`'s grids, leaf by leaf.

    Up to `EVAL_CHUNK` points: one vmap over a meshgrid. Beyond it, blocks of
    `EVAL_CHUNK` points in a `lax.map`, each point's inputs read from the grids at its
    unravelled flat index: no meshgrid of the inputs and no full-size intermediate of
    the body is materialized, only the output (which the planner charges).
    """
    if not scope:
        return at(frozendict())
    f = jax.vmap(lambda *xs: at(frozendict(zip(scope, xs, strict=True))))
    sizes = tuple(int(grids[v].shape[0]) for v in scope)
    n = math.prod(sizes)
    if n <= EVAL_CHUNK:
        mesh = jnp.meshgrid(*[grids[v] for v in scope], indexing="ij")
        out = f(*[m.ravel() for m in mesh])
        return jax.tree.map(lambda x: x.reshape(sizes + x.shape[1:]), out)
    n_blocks = -(-n // EVAL_CHUNK)

    def block(b: ScalarInt) -> ArgumentTree:
        idx = block_coordinates(block=b, sizes=sizes)
        return f(*[jnp.asarray(grids[v])[i] for v, i in zip(scope, idx, strict=True)])

    out = jax.lax.map(block, jnp.arange(n_blocks, dtype=jnp.int32))
    return jax.tree.map(
        lambda x: x.reshape((n_blocks * EVAL_CHUNK, *x.shape[2:]))[:n].reshape(
            sizes + x.shape[2:]
        ),
        out,
    )


def block_coordinates(
    *, block: ScalarInt, sizes: tuple[int, ...]
) -> tuple[IndexVector, ...]:
    """Return the grid index along each axis of the points of one evaluation block.

    Block `block` holds the `EVAL_CHUNK` points of the product of `sizes` from flat
    index `block * EVAL_CHUNK` on. Entries beyond the product are padding: valid
    indices of no particular point.

    The block number is an int32 at either precision, so a flat index is formed only
    while int32 holds every one. A larger product adds the offset within the block to
    the block's first point axis by axis, carrying from the last axis to the first.

    Raises:
        ExecutionPlanningError: One axis is so long that an int32 cannot hold an index
            along it plus the offset within a block.
    """
    n = math.prod(sizes)
    if n <= 2**31:
        ids = jnp.minimum(block * EVAL_CHUNK + jnp.arange(EVAL_CHUNK), n - 1)
        return jnp.unravel_index(ids, sizes)
    if max(sizes) > 2**31 - EVAL_CHUNK:
        msg = (
            "FactoredGridSearch cannot evaluate a function on a grid of "
            f"{max(sizes):,} points along one state or action; the limit is "
            f"{2**31 - EVAL_CHUNK:,}."
        )
        raise ExecutionPlanningError(msg)
    first_points = np.unravel_index(np.arange(0, n, EVAL_CHUNK, dtype=np.int64), sizes)
    carry = jnp.arange(EVAL_CHUNK, dtype=jnp.int32)
    coordinates: tuple[IndexVector, ...] = ()
    for first, size in zip(reversed(first_points), reversed(sizes), strict=True):
        carry, index = jnp.divmod(
            jnp.asarray(first, dtype=jnp.int32)[block] + carry, size
        )
        coordinates = (index, *coordinates)
    return coordinates


def slice_array(*, arr: ValueND, axes: tuple[VarName, ...], blocks: Blocks) -> ValueND:
    for a, (start, width) in blocks.items():
        if a in axes:
            arr = jax.lax.dynamic_slice_in_dim(arr, start, width, axis=axes.index(a))
    return arr


def slice_table(*, obj: EnvTable, blocks: Blocks) -> EnvTable:
    def cut(*, arr: ValueND, axes: tuple[VarName, ...]) -> ValueND:
        return slice_array(arr=arr, axes=axes, blocks=blocks)

    if isinstance(obj, tb.Table):
        return tb.Table(
            None if obj.value is None else cut(arr=obj.value, axes=obj.axes),
            obj.axes,
            None if obj.feas is None else cut(arr=obj.feas, axes=obj.axes),
        )
    if isinstance(obj, tb.Cells):
        return tb.Cells(
            jax.tree.map(lambda x: cut(arr=x, axes=obj.axes), obj.value), obj.axes
        )
    if isinstance(obj, tb.ETable):
        return tb.ETable(
            cut(arr=obj.val, axes=obj.axes),
            obj.axes,
            cut(arr=obj.ninf, axes=obj.axes),
            cut(arr=obj.pinf, axes=obj.axes),
            cut(arr=obj.nan, axes=obj.axes),
        )
    if obj.coord is not None:
        return tb.Weight(
            w=None,
            axes=obj.axes,
            interp=True,
            coord=cut(arr=obj.coord, axes=obj.axes[:-1]),
            pinned=obj.pinned,
            n=obj.n,
        )
    return tb.Weight(
        w=cut(arr=obj.dense(), axes=obj.axes),
        axes=obj.axes,
        interp=obj.interp,
        signed=obj.signed,
        sup=None if obj.sup is None else cut(arr=obj.sup, axes=obj.axes),
    )


def as_table(obj: EnvTable) -> tb.Table:
    if not isinstance(obj, tb.Table):
        msg = f"expected a table, got {type(obj).__name__}"
        raise TypeError(msg)
    return obj


def as_cells(obj: EnvTable) -> tb.Cells:
    if not isinstance(obj, tb.Cells):
        msg = f"expected an aggregator's argument, got {type(obj).__name__}"
        raise TypeError(msg)
    return obj


def as_etable(obj: EnvTable) -> tb.ETable:
    if not isinstance(obj, tb.ETable):
        msg = f"expected an expectation table, got {type(obj).__name__}"
        raise TypeError(msg)
    return obj


def as_weight(obj: EnvTable) -> tb.Weight:
    if not isinstance(obj, tb.Weight):
        msg = f"expected weights, got {type(obj).__name__}"
        raise TypeError(msg)
    return obj


def value_of(t: tb.Table) -> ValueND:
    if t.value is None:
        msg = f"the table over {t.axes} is a pure mask"
        raise ValueError(msg)
    return t.value
