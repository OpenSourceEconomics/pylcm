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
import numpy as np

from _lcm.logsum import logsum_and_softmax
from _lcm.regime_building.ndimage import map_coordinates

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
    w: jax.Array | None  # dense weights over `axes` (None for a split read)
    axes: tuple[str, ...]
    interp: bool = False  # split read along axes[-1]: `coord` over axes[:-1]
    coord: jax.Array | None = None
    pinned: bool = False  # discrete target grid: the coordinate names one node
    n: int = 0  # nodes of the read's axis
    signed: bool = False  # an extended process row: entries may be negative

    @property
    def support(self) -> jax.Array:
        w = self.dense()
        return (w != 0) if (self.interp or self.signed) else (w > 0)

    def dense(self) -> jax.Array:
        """Dense read weights over the nodes (only for the brute-force contraction)."""
        if self.coord is None:
            return self.w
        k = jnp.arange(self.n)
        c = self.coord[..., None]
        if self.pinned:
            return (k == jnp.round(c)).astype(jnp.float64)
        lo = jnp.clip(jnp.floor(c), 0, self.n - 2)
        up = c - lo
        return jnp.where(k == lo, 1.0 - up, 0.0) + jnp.where(k == lo + 1, up, 0.0)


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
    else:  # pylcm's own smoothed max: m + s * logsumexp((v - m) / s), -inf safe
        out, _ = logsum_and_softmax(values=v, scale=_scale(semiring), axes=red)
    feas = None if t.feas is None else jnp.any(t.feas, axis=red)
    kept = tuple(a for a in t.axes if a not in set(t.axes[i] for i in red))
    return Table(out, kept, feas)


def argmax(t: Table, axes_out: tuple[str, ...]):
    """`reduce`'s max with its argument: (kept axes, {reduced axis: index table}).

    The reduced axes are flattened in the table's axis order and the first maximal
    entry wins, the entry `jnp.max` returns; an all-infeasible cell gives index 0.
    """
    kept = [i for i, a in enumerate(t.axes) if a in axes_out]
    red = [i for i, a in enumerate(t.axes) if a not in axes_out]
    v = t.value if t.feas is None else jnp.where(t.feas, t.value, -jnp.inf)
    v = jnp.transpose(v, kept + red)
    sizes = v.shape[len(kept) :]
    flat = jnp.argmax(v.reshape(v.shape[: len(kept)] + (-1,)), axis=-1)
    idx = jnp.unravel_index(flat, sizes)
    return (
        tuple(t.axes[i] for i in kept),
        {t.axes[r]: ix for r, ix in zip(red, idx, strict=True)},
    )


def _scale(semiring):
    return (
        semiring.scale_value() if hasattr(semiring, "scale_value") else semiring.scale
    )


def combine(a: Table, b: Table, semiring) -> Table:
    """Semiring sum of two tables over the same axes (used by the streamed max)."""
    va = a.value if a.feas is None else jnp.where(a.feas, a.value, -jnp.inf)
    vb = b.value if b.feas is None else jnp.where(b.feas, b.value, -jnp.inf)
    s = None if semiring.name == "max" else _scale(semiring)
    v = (
        jnp.maximum(va, vb)
        if semiring.name == "max"
        else s * jnp.logaddexp(va / s, vb / s)
    )
    feas = None if a.feas is None or b.feas is None else a.feas | b.feas
    return Table(v, a.axes, feas)


def stay_switch(
    g: Table,
    action: str,
    state: str,
    d: Table,
    order,
    grid_a,
    grid_l,
    *,
    with_argmax: bool = False,
) -> Table:
    """max_a [g(a, l) + [a != l] d] = max(g(l, l), max_{a != l} g(a, l) + d), exactly.

    The diagonal a = l comes from the grid values, so a loop may slice either axis.
    """
    for ax, grid in ((action, grid_a), (state, grid_l)):  # g may not read one of them
        if ax not in g.axes:
            axes = union(order, g.axes, (ax,))
            shape = tuple(
                grid.shape[0] if a == ax else g.value.shape[g.axes.index(a)]
                for a in axes
            )
            g = Table(
                jnp.broadcast_to(expand(g.value, g.axes, axes), shape),
                axes,
                None
                if g.feas is None
                else jnp.broadcast_to(expand(g.feas, g.axes, axes), shape),
            )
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
    stay_b = Table(
        jnp.broadcast_to(expand(stay.value, kept, axes), switch.value.shape),
        axes,
        None
        if stay_f is None
        else jnp.broadcast_to(expand(stay_f, kept, axes), switch.value.shape),
    )
    out = combine(stay_b, switch, _MAX)
    if not with_argmax:
        return out
    # the action attaining it: the stay action (a = l) unless switching is strictly
    # better, then the best a != l; on a tie both attain the max and stay is taken
    _, sw_arg = argmax(Table(g.value, g.axes, sw_f), kept)
    stay_idx = jnp.argmax(grid_a[:, None] == grid_l[None, :], axis=0)  # over l
    stay_idx = expand(stay_idx, (state,), axes)
    va = (
        jnp.where(stay_b.feas, stay_b.value, -jnp.inf)
        if stay_b.feas is not None
        else stay_b.value
    )
    vb = (
        jnp.where(switch.feas, switch.value, -jnp.inf)
        if switch.feas is not None
        else switch.value
    )
    pick = jnp.where(va >= vb, stay_idx, expand(sw_arg[action], kept, axes))
    return out, (axes, {action: jnp.broadcast_to(pick, out.value.shape)})


class _Max:
    name = "max"


_MAX = _Max()


def final(t: Table, order) -> jax.Array:
    v = t.value if t.feas is None else jnp.where(t.feas, t.value, -jnp.inf)
    return v


# --------------------------------------------------------------------------- expectations


def etable(v: jax.Array, axes) -> ETable:
    return ETable(
        jnp.where(jnp.isfinite(v), v, 0.0),
        tuple(axes),
        jnp.isneginf(v),
        jnp.isposinf(v),
        jnp.isnan(v),
    )


def contract(weights: list[Weight], x: ETable, out_axes: tuple[str, ...]) -> ETable:
    """sum over the axes not in `out_axes` of prod(weights) * x, with support tracking."""
    if len(weights) == 1 and weights[0].coord is not None:
        return read_along(weights[0], x, out_axes)
    weights = [Weight(w.dense(), w.axes, w.interp, signed=w.signed) for w in weights]
    letters = {}
    for t in [*weights, x]:
        for a in t.axes:
            letters.setdefault(a, string.ascii_letters[len(letters)])
    spec = lambda axes: "".join(letters[a] for a in axes)
    eq = (
        ",".join([*(spec(w.axes) for w in weights), spec(x.axes)])
        + "->"
        + spec(out_axes)
    )
    ws = [w.w for w in weights]
    sup = [w.support.astype(jnp.float64) for w in weights]
    val = jnp.einsum(eq, *ws, x.val, precision=HIGHEST)
    flags = [
        jnp.einsum(eq, *sup, f.astype(jnp.float64), precision=HIGHEST) > 0
        for f in (x.ninf, x.pinf, x.nan)
    ]
    # mass normalization, as GridSearch: sum(w v) / sum(w), NaN where the mass is zero
    probs = [w for w in weights if not w.interp]
    if probs:
        w_axes = union(out_axes, *(w.axes for w in probs))
        m_axes = tuple(a for a in out_axes if a in w_axes)
        m_eq = ",".join(spec(w.axes) for w in probs) + "->" + spec(m_axes)
        mass = expand(
            jnp.einsum(m_eq, *(w.w for w in probs), precision=HIGHEST), m_axes, out_axes
        )
        val = val / jnp.where(mass == 0, 1.0, mass)
        flags[2] = flags[2] | (mass == 0)
    return ETable(val, out_axes, *flags)


def mix_weights(weights: list[Weight], out_axes: tuple[str, ...]) -> Weight:
    """sum over the axes not in `out_axes` of prod(weights): read weights mixed over a draw.

    The probability weights are normalized over the summed draws (the mass the later
    contraction would divide by), so the result is a read weight (interp, not
    renormalized again): sum_d p(d) tent(c(d)) / sum_d p(d).
    """
    reads = [w for w in weights if w.coord is not None]
    if len(reads) == 1 and reads[0].axes[-1] in out_axes:
        # one read weight: build the mixture node by node of the read axis, so its
        # dense weights (coordinate x nodes) are never materialized
        r = reads[0]
        k_axis = r.axes[-1]
        rest = tuple(a for a in out_axes if a != k_axis)
        others = [
            Weight(w.dense(), w.axes, w.interp, signed=w.signed)
            for w in weights
            if w is not r
        ]
        letters = {}
        for a in (*r.axes, *(a for w in others for a in w.axes)):
            letters.setdefault(a, string.ascii_letters[len(letters)])
        spec = lambda axes: "".join(letters[a] for a in axes)
        c_axes = r.axes[:-1]
        eq = (
            ",".join([spec(c_axes), *(spec(w.axes) for w in others)])
            + "->"
            + spec(rest)
        )
        c = r.coord
        lo = jnp.clip(jnp.floor(c), 0, r.n - 2)
        up = c - lo

        def node(k):
            tent = (
                (jnp.round(c) == k).astype(c.dtype)
                if r.pinned
                else (
                    jnp.where(lo == k, 1.0 - up, 0.0) + jnp.where(lo + 1 == k, up, 0.0)
                )
            )
            return jnp.einsum(eq, tent, *(w.w for w in others), precision=HIGHEST)

        val = jax.lax.map(node, jnp.arange(r.n, dtype=c.dtype))  # (k, *rest)
        val = jnp.moveaxis(val, 0, out_axes.index(k_axis))
        weights = others
    else:
        weights = [
            Weight(w.dense(), w.axes, w.interp, signed=w.signed) for w in weights
        ]
        letters = {}
        for w in weights:
            for a in w.axes:
                letters.setdefault(a, string.ascii_letters[len(letters)])
        spec = lambda axes: "".join(letters[a] for a in axes)
        eq = ",".join(spec(w.axes) for w in weights) + "->" + spec(out_axes)
        val = jnp.einsum(eq, *(w.w for w in weights), precision=HIGHEST)
    probs = [w for w in weights if not w.interp]
    if probs:
        m_axes = tuple(a for a in out_axes if any(a in w.axes for w in probs))
        m_eq = ",".join(spec(w.axes) for w in probs) + "->" + spec(m_axes)
        mass = expand(
            jnp.einsum(m_eq, *(w.w for w in probs), precision=HIGHEST), m_axes, out_axes
        )
        val = val / jnp.where(mass == 0, 1.0, mass)
    return Weight(val, out_axes, True)


def read_values(values, axes, coords: dict, out_axes, pinned) -> jax.Array:
    """Read `values` (named `axes`) at coordinates with pylcm's `map_coordinates`.

    `coords` maps the position of each interpolated axis to its coordinate array and
    that array's axes. `map_coordinates` runs over the interpolated axes only; every
    other axis is vmapped over (sharing the coordinate's axis where they coincide), so
    no index array is built for it. `pinned` lists interpolated positions on discrete
    grids, read at one node. The result is named `out_axes`.
    """
    K = sorted(coords)
    plain = [i for i in range(len(axes)) if i not in coords]
    U = tuple(a for a in out_axes if any(a in c_axes for _, c_axes in coords.values()))
    shared = tuple(axes[i] for i in plain if axes[i] in U)
    priv = tuple(axes[i] for i in plain if axes[i] not in U)
    inner = tuple(a for a in U if a not in shared)
    target = shared + inner
    shape = tuple(values.shape[axes.index(a)] if a in axes else None for a in target)
    cs = []
    for i in K:
        c, c_axes = coords[i]
        e = expand(c, c_axes, target)
        cs.append(e)
    full = jnp.broadcast_shapes(*(c.shape for c in cs))
    cs = [jnp.broadcast_to(c, full) for c in cs]
    del shape
    v = jnp.transpose(values, [axes.index(a) for a in shared + priv] + K)
    pin = tuple(j for j, i in enumerate(K) if i in pinned)

    def f(v, *cs):
        return map_coordinates(input=v, coordinates=list(cs), pinned_axes=pin)

    fn = f
    for _ in priv:  # v's leading private axes, coordinates unchanged
        fn = jax.vmap(fn, in_axes=(0,) + (None,) * len(cs))
    for _ in shared:  # axes the coordinates also carry
        fn = jax.vmap(fn, in_axes=(0,) + (0,) * len(cs))
    out = fn(v, *cs)  # axes: shared + priv + inner
    got = shared + priv + inner
    return jnp.transpose(out, [got.index(a) for a in out_axes])


def read_along(wt: Weight, x: ETable, out_axes) -> ETable:
    """A split read: interpolate one axis of an expectation table at a coordinate."""
    k = wt.axes[-1]
    v = finalize(x).value
    out = read_one_axis(v, x.axes, k, wt.coord, wt.axes[:-1], out_axes, wt.pinned)
    return etable(out, out_axes)


def read_one_axis(values, axes, k, coord, c_axes, out_axes, pinned) -> jax.Array:
    """`map_coordinates` along one axis (see `read_linear`)."""
    return read_linear(
        values,
        axes,
        {axes.index(k): (coord, c_axes)},
        out_axes,
        [axes.index(k)] if pinned else [],
    )


def read_linear(values, axes, coords: dict, out_axes, pinned) -> jax.Array:
    """pylcm's `map_coordinates` with one linear int32 index per point and corner.

    The arithmetic of `map_coordinates`: its index and weight helpers per axis, the
    corners in `itertools.product` order, each corner's weight the product over the
    axes in order, zero-safe corner terms summed in that order, and -inf where a
    nonzero weight meets -inf. Each corner is one 1-D gather from the flattened values
    at `sum_axis index * stride`, so no per-point index tuple over every axis (which a
    vmapped or `take_along_axis` gather materializes) is built. `coords` maps the
    position of each interpolated axis to (coordinate, its axes); every other axis of
    `values` must be in `out_axes`.
    """
    import itertools

    from _lcm.probability import is_represented_zero
    from _lcm.regime_building.ndimage import (
        _compute_indices_and_weights,
        _compute_pinned_index_and_weight,
    )
    from _lcm.zero_safe import zero_safe_weighted_term

    tgt = tuple(out_axes)
    strides = [int(np.prod(values.shape[i + 1 :])) for i in range(len(axes))]
    base = jnp.zeros((), jnp.int32)
    for i, a in enumerate(axes):
        if i in coords:
            continue
        base = base + expand(
            jnp.arange(values.shape[i], dtype=jnp.int32) * strides[i], (a,), tgt
        )
    data = []
    for i in sorted(coords):
        c, c_axes = coords[i]
        helper = (
            _compute_pinned_index_and_weight
            if i in pinned
            else _compute_indices_and_weights
        )
        data.append(
            [
                (expand(idx, c_axes, tgt) * strides[i], expand(w, c_axes, tgt))
                for idx, w in helper(coordinate=c, input_size=values.shape[i])
            ]
        )
    flat = values.reshape(-1)
    total = touches = None
    for corner in itertools.product(*data):
        lin = base
        for off, _ in corner:
            lin = lin + off
        w = corner[0][1]
        for _, wi in corner[1:]:
            w = w * wi
        shape = jnp.broadcast_shapes(jnp.shape(lin), jnp.shape(w))
        contrib = jnp.take(flat, jnp.broadcast_to(lin, shape), mode="clip")
        term = zero_safe_weighted_term(
            weight=w, value=contrib, subnormal_is_accounted_for=True
        )
        hit = jnp.isneginf(contrib) & ~is_represented_zero(w)
        total = term if total is None else total + term
        touches = hit if touches is None else touches | hit
    out = jnp.where(touches, jnp.asarray(-jnp.inf, total.dtype), total)
    sizes = {a: values.shape[i] for i, a in enumerate(axes) if i not in coords}
    for c, c_axes in coords.values():
        sizes.update({a: c.shape[j] for j, a in enumerate(c_axes)})
    return jnp.broadcast_to(out, tuple(sizes[a] for a in tgt))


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
    out = ETable(
        val,
        axes,
        *(
            jnp.any(
                jnp.stack(jnp.broadcast_arrays(*(b(getattr(x, k), x) for x in xs))),
                axis=0,
            )
            for k in ("ninf", "pinf", "nan")
        ),
    )
    return out


MAX_REGIME_MASS_DEVIATION = 1e-3  # pylcm's tolerance for a regime mixture


def regime_mixture(
    parts: list[ETable], probs: list[Weight], order, prescaled: list[int] | None = None
) -> Table:
    """sum_r P_r E_r / sum_r P_r; NaN unless the P_r form a distribution (as GridSearch).

    `prescaled[i] = k > 0`: part i is already weighted (target_mixing) and stands for the
    next k entries of `probs`, which then only enter the mass.
    """
    prescaled = prescaled or [0] * len(parts)
    scaled, k = [], 0
    for x, n in zip(parts, prescaled, strict=True):
        if n:
            scaled.append(x)
            k += n
        else:
            scaled.append(scale(x, probs[k], order))
            k += 1
    e = finalize(esum(scaled, order))
    axes = union(order, e.axes, *(p.axes for p in probs))
    mass = sum(expand(p.w, p.axes, axes) for p in probs)
    negative = jnp.any(
        jnp.stack(
            jnp.broadcast_arrays(*(expand(p.w, p.axes, axes) < 0 for p in probs))
        ),
        axis=0,
    )
    bad = negative | ~(jnp.abs(mass - 1.0) <= MAX_REGIME_MASS_DEVIATION)
    v = expand(e.value, e.axes, axes) / jnp.where(bad, 1.0, mass)
    return Table(jnp.where(bad, jnp.nan, v), axes, None)


def mask_nan(x: ETable, probs: list[Weight], order) -> ETable:
    """Keep x's NaN flag only where some of `probs` is positive."""
    axes = union(order, x.axes, *(p.axes for p in probs))
    pos = jnp.any(
        jnp.stack(
            jnp.broadcast_arrays(*(expand(p.w, p.axes, axes) > 0 for p in probs))
        ),
        axis=0,
    )
    shape = jnp.broadcast_shapes(pos.shape, expand(x.val, x.axes, axes).shape)
    b = lambda a: jnp.broadcast_to(expand(a, x.axes, axes), shape)
    return ETable(b(x.val), axes, b(x.ninf), b(x.pinf), b(x.nan) & pos)


def finalize(x: ETable) -> Table:
    v = jnp.where(
        x.nan | (x.pinf & x.ninf),
        jnp.nan,
        jnp.where(x.pinf, jnp.inf, jnp.where(x.ninf, -jnp.inf, x.val)),
    )
    return Table(v, x.axes, None)


# --------------------------------------------------------------------------- lotteries


def lottery(
    blocks: list[tuple[list[ETable], list[Weight], Weight | None]],
    out_axes: tuple[str, ...],
    order,
    aggregate,
) -> Table:
    """A nonlinear certainty equivalent of the joint lottery, as GridSearch.

    `blocks`: per target its read, its node weights and its regime weight P_r. Every
    axis of a block outside `out_axes` is one of its nodes: each block's nodes are
    flattened onto one trailing axis with weight P_r * prod(node weights), the blocks
    are laid end to end and `aggregate(values, weights)` reduces the whole lottery.
    A zero-weight node takes a live node's value (pylcm's
    `_values_without_impossible_nodes`); NaN where the P_r are not a distribution.
    """
    from _lcm.probability import is_represented_zero, regime_mass_is_a_distribution

    arms = []
    for reads, ws, _ in blocks:
        axes = union(order, *(x.axes for x in reads), *(w.axes for w in ws))
        nodes = tuple(a for a in axes if a not in out_axes)
        target = tuple(a for a in out_axes) + nodes
        (x,) = reads
        v = expand(finalize(x).value, x.axes, target)
        w = jnp.ones((), jnp.float64)
        for wt in ws:
            w = w * expand(wt.dense(), wt.axes, target)
        arms.append((v, w))
    # the output's shape: every block broadcast over the output axes
    out_shape = jnp.broadcast_shapes(
        *(a.shape[: len(out_axes)] for v, w in arms for a in (v, w))
    )
    values, weights = [], []
    for v, w in arms:
        node_shape = jnp.broadcast_shapes(
            v.shape[len(out_axes) :], w.shape[len(out_axes) :]
        )
        shape = out_shape + node_shape
        values.append(jnp.broadcast_to(v, shape).reshape(out_shape + (-1,)))
        weights.append(jnp.broadcast_to(w, shape).reshape(out_shape + (-1,)))
    values = jnp.concatenate(values, axis=-1)
    weights = jnp.concatenate(weights, axis=-1)
    # pylcm's `_values_without_impossible_nodes`, batched over the output cells: a
    # node that is zero in its bits takes the value of the cell's likeliest node
    stand_in = jnp.take_along_axis(
        values, jnp.argmax(weights, axis=-1)[..., None], axis=-1
    )
    values = jnp.where(is_represented_zero(weights), stand_in, values)
    ce = aggregate(values, weights)
    probs = [p for _, _, p in blocks if p is not None]
    mass = sum(expand(p.w, p.axes, out_axes) for p in probs)
    negative = jnp.any(
        jnp.stack(
            jnp.broadcast_arrays(*(expand(p.w, p.axes, out_axes) < 0 for p in probs))
        ),
        axis=0,
    )
    ok = regime_mass_is_a_distribution(
        probability_mass=mass, has_negative_probability=negative
    )
    return Table(jnp.where(ok, ce, jnp.nan), out_axes, None)
