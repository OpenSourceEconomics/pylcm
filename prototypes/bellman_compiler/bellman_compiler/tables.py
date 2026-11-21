"""Named-axis tables: what the emitted code computes with.

A `Table` is a dense array with one name per axis and an optional feasibility mask.
Constraints are masks, never an added -inf: masks combine with AND, and a value is only
looked at where it is feasible. This keeps GridSearch's value contract through every
rewrite: an infeasible candidate never contributes, and a NaN is published only when a
feasible candidate is NaN.

An `ETable` is a table inside an expectation. Following the numerical contract of the
proposal (float64), it keeps the finite part of the values separate from three flags
(a supported weight met -inf / +inf / NaN). The support of a product of weights is the
AND of the supports, decided before multiplying, so a weight product that underflows
to 0 still lets a -inf through. Expectations then become plain `einsum`s.
"""

import string
from dataclasses import dataclass

import jax
import jax.numpy as jnp

HIGHEST = jax.lax.Precision.HIGHEST


@dataclass
class Table:
    value: jax.Array | None  # None: a pure mask
    axes: tuple[str, ...]
    feas: jax.Array | None = None  # None: everywhere feasible


@dataclass
class ETable:
    val: jax.Array  # finite part, specials replaced by 0
    axes: tuple[str, ...]
    ninf: jax.Array  # bool
    pinf: jax.Array
    nan: jax.Array


@dataclass
class Weight:
    w: jax.Array
    axes: tuple[str, ...]


def expand(x: jax.Array, axes: tuple[str, ...], target: tuple[str, ...]) -> jax.Array:
    """Transpose `x` to the order of `target` and insert size-1 axes for the rest."""
    present = [a for a in target if a in axes]
    x = jnp.transpose(x, [axes.index(a) for a in present]) if present else x
    shape = [x.shape[present.index(a)] if a in axes else 1 for a in target]
    return jnp.reshape(x, shape)


def union(order, *axes_lists) -> tuple[str, ...]:
    names = set().union(*map(set, axes_lists))
    return tuple(a for a in order if a in names)


def add(tables: list[Table], order) -> Table:
    """Semiring product (+) of tables; feasibility is the AND of the masks."""
    axes = union(order, *(t.axes for t in tables))
    values = [expand(t.value, t.axes, axes) for t in tables if t.value is not None]
    masks = [expand(t.feas, t.axes, axes) for t in tables if t.feas is not None]
    shape = jnp.broadcast_shapes(*(x.shape for x in values + masks))
    value = sum(values[1:], values[0]) if values else jnp.zeros((), jnp.float64)
    feas = None
    for m in masks:
        feas = m if feas is None else feas & m
    value = jnp.broadcast_to(value, shape)
    feas = None if feas is None else jnp.broadcast_to(feas, shape)
    return Table(value, axes, feas)


def reduce(t: Table, axes_out: tuple[str, ...], semiring) -> Table:
    """Reduce every axis of `t` not in `axes_out` with the semiring's sum."""
    red = tuple(i for i, a in enumerate(t.axes) if a not in axes_out)
    v = t.value if t.feas is None else jnp.where(t.feas, t.value, -jnp.inf)
    if semiring.name == "max":
        out = jnp.max(v, axis=red)
    else:
        s = semiring.scale
        out = s * jax.nn.logsumexp(v / s, axis=red)
    feas = None if t.feas is None else jnp.any(t.feas, axis=red)
    kept = tuple(a for a in t.axes if a not in set(t.axes[i] for i in red))
    return Table(out, kept, feas)


def combine(a: Table, b: Table, semiring) -> Table:
    """Semiring sum of two tables over the same axes (used by the streamed max)."""
    va = a.value if a.feas is None else jnp.where(a.feas, a.value, -jnp.inf)
    vb = b.value if b.feas is None else jnp.where(b.feas, b.value, -jnp.inf)
    v = jnp.maximum(va, vb) if semiring.name == "max" else (
        semiring.scale * jnp.logaddexp(va / semiring.scale, vb / semiring.scale))
    feas = None if a.feas is None or b.feas is None else a.feas | b.feas
    return Table(v, a.axes, feas)


def stay_switch(g: Table, action: str, state: str, d: Table, order, grid_a, grid_l) -> Table:
    """max_a [g(a, l) + [a != l] d] = max(g(l, l), max_{a != l} g(a, l) + d), exactly.

    The diagonal a = l comes from the grid values, so a loop may slice either axis.
    """
    for ax, grid in ((action, grid_a), (state, grid_l)):  # g may not read one of them
        if ax not in g.axes:
            axes = union(order, g.axes, (ax,))
            shape = tuple(grid.shape[0] if a == ax else g.value.shape[g.axes.index(a)]
                          for a in axes)
            g = Table(jnp.broadcast_to(expand(g.value, g.axes, axes), shape), axes,
                      None if g.feas is None else jnp.broadcast_to(
                          expand(g.feas, g.axes, axes), shape))
    ia = g.axes.index(action)
    eye = expand(grid_a[:, None] == grid_l[None, :], (action, state), g.axes)
    stay_v = jnp.sum(jnp.where(eye, g.value, 0.0), axis=ia)
    stay_f = None if g.feas is None else jnp.any(g.feas & eye, axis=ia)
    kept = tuple(a for a in g.axes if a != action)
    # switch: max over a != l
    sw_f = ~eye if g.feas is None else (g.feas & ~eye)
    sw = reduce(Table(g.value, g.axes, sw_f), kept, _MAX)
    switch = add([sw, d], order)
    stay = Table(stay_v, kept, stay_f)
    axes = switch.axes
    stay_b = Table(jnp.broadcast_to(expand(stay.value, kept, axes), switch.value.shape), axes,
                   None if stay_f is None else jnp.broadcast_to(expand(stay_f, kept, axes),
                                                                switch.value.shape))
    return combine(stay_b, switch, _MAX)


class _Max:
    name = "max"


_MAX = _Max()


def final(t: Table, order) -> jax.Array:
    v = t.value if t.feas is None else jnp.where(t.feas, t.value, -jnp.inf)
    return v


# --------------------------------------------------------------------------- expectations


def etable(v: jax.Array, axes) -> ETable:
    return ETable(jnp.where(jnp.isfinite(v), v, 0.0), tuple(axes), jnp.isneginf(v),
                  jnp.isposinf(v), jnp.isnan(v))


def contract(weights: list[Weight], x: ETable, out_axes: tuple[str, ...]) -> ETable:
    """sum over the axes not in `out_axes` of prod(weights) * x, with support tracking."""
    letters = {}
    for t in [*weights, x]:
        for a in t.axes:
            letters.setdefault(a, string.ascii_letters[len(letters)])
    spec = lambda axes: "".join(letters[a] for a in axes)  # noqa: E731
    eq = ",".join([*(spec(w.axes) for w in weights), spec(x.axes)]) + "->" + spec(out_axes)
    ws = [w.w for w in weights]
    sup = [(w.w > 0).astype(jnp.float64) for w in weights]
    val = jnp.einsum(eq, *ws, x.val, precision=HIGHEST)
    flags = [jnp.einsum(eq, *sup, f.astype(jnp.float64), precision=HIGHEST) > 0
             for f in (x.ninf, x.pinf, x.nan)]
    return ETable(val, out_axes, *flags)


def scale(x: ETable, w: Weight, order) -> ETable:
    axes = union(order, x.axes, w.axes)
    wv = expand(w.w, w.axes, axes)
    sup = wv > 0
    def b(a):
        return expand(a, x.axes, axes)
    return ETable(b(x.val) * wv, axes, b(x.ninf) & sup, b(x.pinf) & sup, b(x.nan) & sup)


def esum(xs: list[ETable], order) -> ETable:
    axes = union(order, *(x.axes for x in xs))
    def b(a, x):
        return expand(a, x.axes, axes)
    val = sum(b(x.val, x) for x in xs)
    out = ETable(val, axes, *(
        jnp.any(jnp.stack(jnp.broadcast_arrays(*(b(getattr(x, k), x) for x in xs))), axis=0)
        for k in ("ninf", "pinf", "nan")))
    return out


def finalize(x: ETable) -> Table:
    v = jnp.where(x.nan | (x.pinf & x.ninf), jnp.nan,
                  jnp.where(x.pinf, jnp.inf, jnp.where(x.ninf, -jnp.inf, x.val)))
    return Table(v, x.axes, None)
