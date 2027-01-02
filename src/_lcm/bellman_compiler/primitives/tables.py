"""Named-axis tables: what the emitted code computes with.

A `Table` is a dense array with one name per axis and an optional feasibility mask.
Constraints are masks, never an added -inf: masks combine with AND, and a value is only
looked at where it is feasible. This keeps GridSearch's value contract through every
rewrite: an infeasible candidate never contributes, and a NaN is published only when a
feasible candidate is NaN.

An `ETable` is a table inside an expectation. It keeps the finite part of the values
separate from three flags (a supported weight met -inf / +inf / NaN). The support of a
product of weights is the AND of the supports, decided before multiplying, so a weight
product that underflows to 0 still lets a -inf through. Expectations then become plain
`einsum`s.
"""

import itertools
import math
import string
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from _lcm.bellman_compiler.ir.algebra import MAX_PLUS, Semiring
from _lcm.bellman_compiler.ir.graph import VarName
from _lcm.logsum import logsum_and_softmax
from _lcm.probability import is_represented_zero, regime_mass_is_a_distribution
from _lcm.regime_building.argmax import NO_ID, max_lexicographic_and_smallest_id
from _lcm.regime_building.decoupled import ConditionalProfiles, decoupled_logsum
from _lcm.regime_building.ndimage import (
    _compute_indices_and_weights,
    _compute_pinned_index_and_weight,
)
from _lcm.regime_building.Q_and_F import QAndFParts
from _lcm.typing import ArgumentTree
from _lcm.zero_safe import (
    scaled_joint_weight,
    sum_in_value_order,
    sum_terms_in_value_order,
    zero_safe_weighted_term,
)
from lcm.exceptions import ExecutionPlanningError, PyLCMError
from lcm.typing import BoolND, FloatND, IntND, ValueND

HIGHEST = jax.lax.Precision.HIGHEST

# pylcm's tolerance for the mass of a regime mixture.
MAX_REGIME_MASS_DEVIATION = 1e-3

# The largest index an int32 holds.
_MAX_FLAT_INDEX = 2**31 - 1

# An array's axis names, in its axis order.
type Axes = tuple[VarName, ...]

# Per interpolated axis position: its coordinate array and that array's axes.
type Coordinates = frozendict[int, tuple[FloatND | IntND, Axes]]

# The axes an argmax is indexed by and, per reduced axis, the index table.
type ArgmaxTables = tuple[Axes, frozendict[VarName, IntND]]

# A target's read, its node weights and its regime weight.
type LotteryBlock = tuple[tuple[ETable, ...], tuple[Weight, ...], Weight | None]


@dataclass(frozen=True)
class Table:
    """A dense array with named axes and an optional feasibility mask."""

    value: ValueND | None
    """The values; None for a pure mask."""

    axes: Axes

    feas: BoolND | None = None
    """Where the values are feasible; None for everywhere."""


@dataclass(frozen=True)
class Cells:
    """A structured value at every point: an aggregator's argument.

    Every leaf of the tuple or mapping has the named axes first, then its own.
    """

    value: ArgumentTree
    axes: Axes


@dataclass(frozen=True)
class ETable:
    """A table inside an expectation: finite part and special-value flags."""

    val: FloatND
    """The finite part, specials replaced by 0."""

    axes: Axes
    ninf: BoolND
    pinf: BoolND
    nan: BoolND


@dataclass(frozen=True, kw_only=True)
class Weight:
    """Weights over named axes: dense, or a read coordinate along the last axis."""

    w: ValueND | None
    """Dense weights over `axes`; None for a split read."""

    axes: Axes

    interp: bool = False
    """A split read along `axes[-1]`: `coord` over `axes[:-1]`."""

    coord: FloatND | IntND | None = None

    pinned: bool = False
    """A discrete target grid: the coordinate names one node."""

    n: int = 0
    """Nodes of the read's axis."""

    signed: bool = False
    """An extended process row: entries may be negative."""

    sup: BoolND | None = None
    """Where the weights are nonzero, when known apart from `w`: a mixed weight's
    entry can underflow to 0 although some draw reaches the node."""

    @property
    def support(self) -> BoolND:
        """Return where the weights are nonzero (positive, for probabilities)."""
        if self.sup is not None:
            return self.sup
        w = self.dense()
        return (w != 0) if (self.interp or self.signed) else (w > 0)

    def dense(self) -> ValueND:
        """Return dense weights over the nodes (for the brute-force contraction)."""
        if self.coord is None:
            if self.w is None:
                msg = "a weight needs dense weights or a coordinate"
                raise ValueError(msg)
            return self.w
        k = jnp.arange(self.n)
        c = self.coord[..., None]
        if self.pinned:
            return (k == jnp.round(c)).astype(jnp.result_type(float))
        lo = jnp.clip(jnp.floor(c), 0, self.n - 2)
        up = c - lo
        tent = jnp.where(k == lo, 1.0 - up, 0.0) + jnp.where(k == lo + 1, up, 0.0)
        # a NaN coordinate (an entry off a process's nodes) reads NaN, as GridSearch
        return jnp.where(jnp.isnan(c), jnp.nan, tent)

    def densified(self) -> Weight:
        """Return the weight with dense weights over every axis."""
        return Weight(
            w=self.dense(),
            axes=self.axes,
            interp=self.interp,
            signed=self.signed,
            sup=self.sup,
        )


def expand(*, x: ValueND, axes: Axes, target: Axes) -> ValueND:
    """Transpose `x` to the order of `target` and insert size-1 axes for the rest."""
    present = [a for a in target if a in axes]
    x = jnp.transpose(x, [axes.index(a) for a in present]) if present else x
    shape = [x.shape[present.index(a)] if a in axes else 1 for a in target]
    return jnp.reshape(x, shape)


def union(*axes_lists: Axes | frozenset[VarName], order: Axes) -> Axes:
    """Return the union of axis lists, in `order`."""
    names = set[VarName]().union(*map(set, axes_lists))
    return tuple(a for a in order if a in names)


def _value(t: Table) -> ValueND:
    if t.value is None:
        msg = f"the table over {t.axes} is a pure mask"
        raise ValueError(msg)
    return t.value


def masked(t: Table) -> ValueND:
    """Return the values, -inf where infeasible."""
    return _value(t) if t.feas is None else jnp.where(t.feas, _value(t), -jnp.inf)


def add(*, tables: tuple[Table, ...], order: Axes) -> Table:
    """Return the semiring product (+) of tables; feasibility is the AND of masks."""
    axes = union(*(t.axes for t in tables), order=order)
    values = [
        expand(x=t.value, axes=t.axes, target=axes)
        for t in tables
        if t.value is not None
    ]
    masks = [
        expand(x=t.feas, axes=t.axes, target=axes) for t in tables if t.feas is not None
    ]
    shape = jnp.broadcast_shapes(*(x.shape for x in values + masks))
    value = sum(values[1:], values[0]) if values else jnp.zeros(())
    feas = None
    for m in masks:
        feas = m if feas is None else feas & m
    return Table(
        jnp.broadcast_to(value, shape),
        axes,
        None if feas is None else jnp.broadcast_to(feas, shape),
    )


def reduce(
    *, t: Table, axes_out: Axes, semiring: Semiring, scale: float | FloatND
) -> Table:
    """Reduce every axis of `t` not in `axes_out` with the semiring's sum.

    `scale`: the semiring's temperature (`Semiring.scale_value`); a max reads none.
    """
    red = tuple(i for i, a in enumerate(t.axes) if a not in axes_out)
    v = masked(t)
    if semiring.name == "max":
        out = jnp.max(v, axis=red)
    else:  # pylcm's own smoothed max: m + s * logsumexp((v - m) / s), -inf safe
        out, _ = logsum_and_softmax(values=v, scale=scale, axes=red)
    feas = None if t.feas is None else jnp.any(t.feas, axis=red)
    gone = {t.axes[i] for i in red}
    return Table(out, tuple(a for a in t.axes if a not in gone), feas)


def decoupled_max(*, t: Table, axes_out: Axes, profile: VarName) -> Table:
    """Return the objective's max and the stored value at that choice, on `profile`.

    The choice maximizes slot 0 over the reduced axes; ties go to the larger stored
    value (slot 1). Reducing one axis after another gives the joint choice, as the
    pair is ordered lexicographically. A NaN in either slot at a feasible entry makes
    both NaN, as GridSearch's `household_argmax_and_readout`.
    """
    best, _ = collective_max(t=t, axes_out=axes_out, member=profile, weights=(1.0, 0.0))
    undefined = jnp.any(
        jnp.isnan(masked(t)),
        axis=tuple(
            i for i, a in enumerate(t.axes) if a not in axes_out or a == profile
        ),
        keepdims=True,
    )
    undefined = jnp.squeeze(
        undefined, axis=tuple(i for i, a in enumerate(t.axes) if a not in axes_out)
    )
    return Table(jnp.where(undefined, jnp.nan, _value(best)), best.axes, best.feas)


def decoupled_logsumexp(
    *, t: Table, axes_out: Axes, profile: VarName, scale: float | FloatND
) -> Table:
    """Return the objective's smoothed max and the stored value's mean, on `profile`.

    The probabilities are the softmax of slot 0 over the reduced axes. Slot 1 becomes
    its mean under them plus `scale` times their entropy: the expected stored value at
    the noisy choice, shock included (pylcm's `decoupled_logsum`). By the chain rule
    of the entropy, reducing one axis after another gives the joint reduction.
    """
    m = t.axes.index(profile)
    kept = [i for i, a in enumerate(t.axes) if a in axes_out and a != profile]
    red = [i for i, a in enumerate(t.axes) if a not in axes_out]
    v = jnp.transpose(masked(t), [m, *kept, *red])
    lead = v.shape[1 : 1 + len(kept)]
    objective, stored = (
        x.reshape((-1, math.prod(v.shape[1 + len(kept) :]))) for x in v
    )
    feasible = (
        jnp.ones(objective.shape, dtype=bool)
        if t.feas is None
        else jnp.transpose(jnp.broadcast_to(t.feas, _value(t).shape), [m, *kept, *red])[
            0
        ].reshape(objective.shape)
    )

    # keyword-only-exempt: library-callback=jax.vmap
    def cell(o: FloatND, s: FloatND, f: BoolND) -> tuple[FloatND, FloatND]:
        smoothed, _ = logsum_and_softmax(values=o, scale=scale, axes=(0,))
        value, _ = decoupled_logsum(
            conditional=ConditionalProfiles(
                objective=o, value=s, continuous_index=jnp.zeros(o.shape, jnp.int32)
            ),
            scale=jnp.asarray(scale),
            parts=QAndFParts(U=o, F=f, CE=o, Q=s, Q_objective=o),
        )
        return jnp.where(jnp.isnan(value), jnp.nan, smoothed), value

    pair = jnp.stack(
        [x.reshape(lead) for x in jax.vmap(cell)(objective, stored, feasible)]
    )
    any_feasible = jnp.broadcast_to(
        jnp.any(feasible, axis=-1).reshape(lead), pair.shape
    )
    names = (profile, *(t.axes[i] for i in kept))
    out_axes = tuple(a for a in t.axes if a in names)
    perm = [names.index(a) for a in out_axes]
    return Table(jnp.transpose(pair, perm), out_axes, jnp.transpose(any_feasible, perm))


def stored_value(*, t: Table, profile: VarName) -> Table:
    """Return the stored value (slot 1) of `t`; NaN where the objective is NaN."""
    m = t.axes.index(profile)
    objective, stored = jnp.moveaxis(_value(t), m, 0)
    return Table(
        jnp.where(jnp.isnan(objective), jnp.nan, stored),
        tuple(a for a in t.axes if a != profile),
        None if t.feas is None else jnp.take(t.feas, 1, axis=m),
    )


def collective_max(
    *,
    t: Table,
    axes_out: Axes,
    member: VarName,
    weights: tuple[float | FloatND, ...],
    weight_axes: Axes = (),
) -> tuple[Table, ArgmaxTables]:
    """Return the members' values at their common choice, and that choice.

    `t` carries the member axis `member`. Each member's weight is a number, or a table
    over `weight_axes`, which `t` carries and no step reduces. The choice maximizes the
    Pareto-weighted objective over the reduced axes, flattened in the table's axis
    order; ties go to the members' values in member order, then to the first entry, as
    GridSearch's
    collective readout (`collective_argmax_and_readout`). Every member's value is
    its own at that choice. A NaN objective at a feasible entry makes every member's
    value NaN; a cell with no feasible entry is infeasible (-inf).

    Raises:
        ExecutionPlanningError: The reduced axes hold more entries than int32 can
            number.
    """
    red = [i for i, a in enumerate(t.axes) if a not in axes_out]
    kept = [i for i, a in enumerate(t.axes) if a in axes_out and a != member]
    m = t.axes.index(member)
    v = masked(t)
    f = (
        jnp.ones(v.shape, dtype=bool)
        if t.feas is None
        else jnp.broadcast_to(t.feas, v.shape)
    )
    order = [*kept, *red, m]
    v, f = jnp.transpose(v, order), jnp.transpose(f, order)
    lead = v.shape[: len(kept)]
    sizes = v.shape[len(kept) : -1]
    if math.prod(sizes) > _MAX_FLAT_INDEX:
        msg = (
            "FactoredGridSearch cannot choose among "
            f"{math.prod(sizes):,} combinations of actions in one step; "
            f"the limit is {_MAX_FLAT_INDEX:,}."
        )
        raise ExecutionPlanningError(msg)
    q = v.reshape((*lead, -1, v.shape[-1]))
    feasible = f.reshape(q.shape)[..., 0]
    lead_axes = tuple(t.axes[i] for i in kept)
    objective = sum_in_value_order(
        values=jnp.stack(
            [
                zero_safe_weighted_term(
                    weight=expand(
                        x=jnp.asarray(w, dtype=q.dtype),
                        axes=weight_axes,
                        target=lead_axes,
                    )[..., None]
                    if weight_axes
                    else jnp.asarray(w, dtype=q.dtype),
                    value=q[..., k],
                    subnormal_is_accounted_for=False,
                )
                for k, w in enumerate(weights)
            ]
        ),
        axis=0,
    )
    (_, *best), flat, undefined = max_lexicographic_and_smallest_id(
        values=(objective, *(q[..., k] for k in range(len(weights)))),
        ids=jnp.broadcast_to(
            jnp.arange(objective.shape[-1], dtype=jnp.int32), objective.shape
        ),
        where=feasible,
    )
    none = flat == NO_ID
    values = jnp.stack(best, axis=-1)
    values = jnp.where(
        undefined[..., None], jnp.nan, jnp.where(none[..., None], -jnp.inf, values)
    )
    feas = jnp.broadcast_to(~none[..., None], values.shape)
    names = (*lead_axes, member)
    out_axes = tuple(a for a in t.axes if a in names)
    perm = [names.index(a) for a in out_axes]
    choice = jnp.where(undefined | none, 0, flat)
    idx = [i.astype(jnp.int32) for i in jnp.unravel_index(choice, sizes)]
    return (
        Table(jnp.transpose(values, perm), out_axes, jnp.transpose(feas, perm)),
        (
            lead_axes,
            frozendict({t.axes[r]: ix for r, ix in zip(red, idx, strict=True)}),
        ),
    )


def combine(*, a: Table, b: Table, semiring: Semiring, scale: float | FloatND) -> Table:
    """Return the semiring sum of two tables over equal axes (`scale`: see `reduce`)."""
    va, vb = masked(a), masked(b)
    if semiring.name == "max":
        v = jnp.maximum(va, vb)
    else:
        v = scale * jnp.logaddexp(va / scale, vb / scale)
    feas = None if a.feas is None or b.feas is None else a.feas | b.feas
    return Table(v, a.axes, feas)


def stay_switch(
    *,
    g: Table,
    action: VarName,
    state: VarName,
    d: Table,
    order: Axes,
    grid_a: ValueND,
    grid_l: ValueND,
) -> Table:
    """Return max_a [g(a, l) + [a != l] d] = max(g(l, l), max_{a != l} g(a, l) + d).

    Exactly. The diagonal a = l comes from the grid values, so a loop may slice
    either axis.
    """
    return _stay_switch(
        g=g, action=action, state=state, d=d, order=order, grid_a=grid_a, grid_l=grid_l
    )[0]


def _stay_switch(
    *,
    g: Table,
    action: VarName,
    state: VarName,
    d: Table,
    order: Axes,
    grid_a: ValueND,
    grid_l: ValueND,
) -> tuple[Table, Table, Table, Table]:
    """Return the split's result, the switch candidates, stay and switch.

    The switch candidates are g masked to a != l, before their max.
    """
    for ax, grid in ((action, grid_a), (state, grid_l)):  # g may not read one of them
        if ax not in g.axes:
            axes = union(g.axes, (ax,), order=order)
            shape = tuple(
                grid.shape[0] if a == ax else _value(g).shape[g.axes.index(a)]
                for a in axes
            )
            g = Table(
                jnp.broadcast_to(expand(x=_value(g), axes=g.axes, target=axes), shape),
                axes,
                None
                if g.feas is None
                else jnp.broadcast_to(
                    expand(x=g.feas, axes=g.axes, target=axes), shape
                ),
            )
    ia = g.axes.index(action)
    eye = expand(
        x=grid_a[:, None] == grid_l[None, :], axes=(action, state), target=g.axes
    )
    stay_v = jnp.sum(jnp.where(eye, _value(g), 0.0), axis=ia)
    stay_f = None if g.feas is None else jnp.any(g.feas & eye, axis=ia)
    kept = tuple(a for a in g.axes if a != action)
    # switch: max over a != l
    candidates = Table(g.value, g.axes, ~eye if g.feas is None else (g.feas & ~eye))
    switch = add(
        tables=(
            reduce(
                t=candidates, axes_out=kept, semiring=MAX_PLUS, scale=MAX_PLUS.scale
            ),
            d,
        ),
        order=order,
    )
    axes = switch.axes
    shape = _value(switch).shape
    stay = Table(
        jnp.broadcast_to(expand(x=stay_v, axes=kept, target=axes), shape),
        axes,
        None
        if stay_f is None
        else jnp.broadcast_to(expand(x=stay_f, axes=kept, target=axes), shape),
    )
    out = combine(a=stay, b=switch, semiring=MAX_PLUS, scale=MAX_PLUS.scale)
    return out, candidates, stay, switch


# ------------------------------------------------------------------------ expectations


def etable(*, v: FloatND, axes: Axes) -> ETable:
    """Return an expectation table of values: finite part and special flags."""
    return ETable(
        jnp.where(jnp.isfinite(v), v, 0.0),
        axes,
        jnp.isneginf(v),
        jnp.isposinf(v),
        jnp.isnan(v),
    )


def _speller(*axes_lists: Axes) -> Callable[[Axes], str]:
    """Return a function spelling axes as einsum letters, one letter per axis name."""
    letters: dict[VarName, str] = {}
    for axes in axes_lists:
        for a in axes:
            letters.setdefault(a, string.ascii_letters[len(letters)])

    def spell(axes: Axes) -> str:
        return "".join(letters[a] for a in axes)

    return spell


def contract(*, weights: tuple[Weight, ...], x: ETable, out_axes: Axes) -> ETable:
    """Sum prod(weights) * x over the axes not in `out_axes`, tracking support."""
    if len(weights) == 1 and weights[0].coord is not None:
        return read_along(wt=weights[0], x=x, out_axes=out_axes)
    weights = tuple(w.densified() for w in weights)
    spec = _speller(*(w.axes for w in weights), x.axes)
    eq = (
        ",".join([*(spec(w.axes) for w in weights), spec(x.axes)])
        + "->"
        + spec(out_axes)
    )
    dtype = x.val.dtype
    sup = tuple(w.support.astype(dtype) for w in weights)
    clean, off = _split_nan_reads(weights=weights, sup=sup)
    val = jnp.einsum(eq, *clean, x.val, precision=HIGHEST)
    ninf, pinf, nan = (
        jnp.einsum(eq, *sup, f.astype(dtype), precision=HIGHEST) > 0
        for f in (x.ninf, x.pinf, x.nan)
    )
    for factors in off:
        nan = nan | (
            jnp.einsum(eq, *factors, jnp.ones_like(x.val), precision=HIGHEST) > 0
        )
    # mass normalization, as GridSearch: sum(w v) / sum(w), NaN where the mass is zero
    probs = tuple(w for w in weights if not w.interp)
    if probs:
        w_axes = union(*(w.axes for w in probs), order=out_axes)
        m_axes = tuple(a for a in out_axes if a in w_axes)
        mass = _mass(probs=probs, spec=spec, m_axes=m_axes, out_axes=out_axes)
        val = val / jnp.where(mass == 0, 1.0, mass)
        nan = nan | (mass == 0)
    return ETable(val, out_axes, ninf, pinf, nan)


def _split_nan_reads(
    *, weights: tuple[Weight, ...], sup: tuple[FloatND, ...]
) -> tuple[tuple[FloatND, ...], tuple[tuple[FloatND, ...], ...]]:
    """Split the NaN entries off the read weights: an entry off a process's nodes.

    A read weight is NaN where its coordinate is NaN: V' read there is NaN. Return
    the weights with those entries 0, and per such weight the einsum operands that
    mark where it is NaN, reached through every other factor's support. A draw with
    probability 0 thus reaches nothing, as in GridSearch's lottery, instead of
    multiplying 0 by NaN.
    """
    dense = tuple(w.dense() for w in weights)
    clean = tuple(
        jnp.where(jnp.isnan(d), 0.0, d) if w.interp else d
        for w, d in zip(weights, dense, strict=True)
    )
    off = tuple(
        tuple(
            jnp.isnan(d).astype(sup[i].dtype) if j == i else sup[j]
            for j in range(len(weights))
        )
        for i, (w, d) in enumerate(zip(weights, dense, strict=True))
        if w.interp
    )
    return clean, off


def _mass(
    *,
    probs: tuple[Weight, ...],
    spec: Callable[[Axes], str],
    m_axes: Axes,
    out_axes: Axes,
) -> FloatND:
    m_eq = ",".join(spec(w.axes) for w in probs) + "->" + spec(m_axes)
    return expand(
        x=jnp.einsum(m_eq, *(w.w for w in probs), precision=HIGHEST),
        axes=m_axes,
        target=out_axes,
    )


def mix_weights(*, weights: tuple[Weight, ...], out_axes: Axes) -> Weight:
    """Return read weights mixed over a draw: prod(weights) summed over the rest.

    The probability weights are normalized over the summed draws (the mass the later
    contraction would divide by), so the result is a read weight (interp, not
    renormalized again): sum_d p(d) tent(c(d)) / sum_d p(d). Its support is mixed
    from the factors' supports, so a node some draw reaches stays supported when its
    mixed weight underflows to 0.
    """
    reads = [w for w in weights if w.coord is not None]
    if len(reads) == 1 and reads[0].axes[-1] in out_axes:
        # one read weight: build the mixture node by node of the read axis, so its
        # dense weights (coordinate x nodes) are never materialized
        r = reads[0]
        c = r.coord
        if c is None:
            msg = "a read weight needs a coordinate"
            raise ValueError(msg)
        k_axis = r.axes[-1]
        rest = tuple(a for a in out_axes if a != k_axis)
        others = tuple(w.densified() for w in weights if w is not r)
        spec = _speller(r.axes, *(w.axes for w in others))
        eq = (
            ",".join([spec(r.axes[:-1]), *(spec(w.axes) for w in others)])
            + "->"
            + spec(rest)
        )
        lo = jnp.clip(jnp.floor(c), 0, r.n - 2)
        up = c - lo
        dtype = c.dtype

        others_sup = tuple(w.support.astype(dtype) for w in others)
        others_clean, others_off = _split_nan_reads(weights=others, sup=others_sup)
        # a NaN coordinate (an entry off a process's nodes) reads NaN, as GridSearch,
        # but only where a draw with positive probability reaches it; a pinned read
        # (a discrete grid) keeps its tent, 0 at a NaN coordinate
        off_nodes = (jnp.isnan(c) & (not r.pinned)).astype(dtype)
        poisoned = jnp.einsum(eq, off_nodes, *others_sup, precision=HIGHEST) > 0
        for factors in others_off:
            poisoned = poisoned | (
                jnp.einsum(eq, jnp.ones_like(c), *factors, precision=HIGHEST) > 0
            )

        def node(k: FloatND) -> tuple[FloatND, BoolND]:
            tent = (
                (jnp.round(c) == k).astype(c.dtype)
                if r.pinned
                else jnp.where(lo == k, 1.0 - up, 0.0) + jnp.where(lo + 1 == k, up, 0.0)
            )
            tent = jnp.where(jnp.isnan(c), 0.0, tent)
            mixed = jnp.einsum(eq, tent, *others_clean, precision=HIGHEST)
            mixed = jnp.where(poisoned, jnp.nan, mixed)
            # the node's support from the factors' supports, not from `mixed`: a
            # draw's weight times its tent weight can underflow to 0 and must still
            # let a -inf at the node through, as GridSearch's scaled lottery does
            reached = jnp.einsum(
                eq, (tent != 0).astype(dtype), *others_sup, precision=HIGHEST
            )
            return mixed, (reached > 0) | poisoned

        val, sup = jax.lax.map(node, jnp.arange(r.n, dtype=c.dtype))  # (k, *rest)
        val = jnp.moveaxis(val, 0, out_axes.index(k_axis))
        sup = jnp.moveaxis(sup, 0, out_axes.index(k_axis))
        weights = others
    else:
        weights = tuple(w.densified() for w in weights)
        spec = _speller(*(w.axes for w in weights))
        eq = ",".join(spec(w.axes) for w in weights) + "->" + spec(out_axes)
        dtype = jnp.result_type(*(w.dense() for w in weights))
        supports = tuple(w.support.astype(dtype) for w in weights)
        clean, off = _split_nan_reads(weights=weights, sup=supports)
        val = jnp.einsum(eq, *clean, precision=HIGHEST)
        for factors in off:
            val = jnp.where(
                jnp.einsum(eq, *factors, precision=HIGHEST) > 0, jnp.nan, val
            )
        sup = jnp.einsum(eq, *supports, precision=HIGHEST) > 0
    probs = tuple(w for w in weights if not w.interp)
    if probs:
        m_axes = tuple(a for a in out_axes if any(a in w.axes for w in probs))
        mass = _mass(probs=probs, spec=spec, m_axes=m_axes, out_axes=out_axes)
        val = val / jnp.where(mass == 0, 1.0, mass)
    return Weight(w=val, axes=out_axes, interp=True, sup=sup)


def read_along(*, wt: Weight, x: ETable, out_axes: Axes) -> ETable:
    """Return a split read: one axis of an expectation table read at a coordinate."""
    if wt.coord is None:
        msg = "a split read needs a coordinate"
        raise ValueError(msg)
    k = x.axes.index(wt.axes[-1])
    out = read_linear(
        values=_value(finalize(x)),
        axes=x.axes,
        coords=frozendict({k: (wt.coord, wt.axes[:-1])}),
        out_axes=out_axes,
        pinned=(k,) if wt.pinned else (),
    )
    return etable(v=out, axes=out_axes)


def read_linear(
    *,
    values: FloatND,
    axes: Axes,
    coords: Coordinates,
    out_axes: Axes,
    pinned: tuple[int, ...],
) -> FloatND:
    """Return pylcm's `map_coordinates` with one linear int32 index per corner.

    The arithmetic of `map_coordinates`: its index and weight helpers per axis, the
    corners in `itertools.product` order, each corner's weight the product over the axes
    in order, zero-safe corner terms summed in that order, and -inf where a corner
    without a zero axis weight holds -inf. Each corner is one 1-D gather from the
    flattened values at `sum_axis index * stride`, so no per-point index tuple over
    every axis (which a vmapped or `take_along_axis` gather materializes) is built. A
    table with more entries than int32 can index is read as a matrix, by a row index
    over its leading axes and a column index over the others. `coords` maps the position
    of each interpolated axis to (coordinate, its axes); every other axis of `values`
    must be in `out_axes`.
    """
    extents = values.shape
    n_row_axes = next(
        k for k in range(len(axes) + 1) if math.prod(extents[k:]) <= _MAX_FLAT_INDEX
    )
    strides = [
        math.prod(extents[i + 1 : n_row_axes if i < n_row_axes else None])
        for i in range(len(axes))
    ]
    # the row and the column index; without row axes the row index stays 0
    zero = jnp.zeros((), jnp.int32)
    base = (zero, zero)
    for i, a in enumerate(axes):
        if i in coords:
            continue
        offset = expand(
            x=jnp.arange(extents[i], dtype=jnp.int32) * strides[i],
            axes=(a,),
            target=out_axes,
        )
        base = _add_offset(index=base, offset=offset, to_row=i < n_row_axes)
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
                (
                    expand(x=idx, axes=c_axes, target=out_axes) * strides[i],
                    expand(x=w, axes=c_axes, target=out_axes),
                    expand(x=is_represented_zero(w), axes=c_axes, target=out_axes),
                )
                for idx, w in helper(coordinate=c, input_size=values.shape[i])
            ]
        )
    entries = values.reshape(
        (-1, math.prod(extents[n_row_axes:])) if n_row_axes else -1
    )
    total = touches = None
    for corner in itertools.product(*data):
        index = base
        for i, (off, _, _) in zip(sorted(coords), corner, strict=True):
            index = _add_offset(index=index, offset=off, to_row=i < n_row_axes)
        _, w, w_is_zero = corner[0]
        for _, wi, wi_is_zero in corner[1:]:
            w = w * wi
            w_is_zero = w_is_zero | wi_is_zero
        shape = jnp.broadcast_shapes(*map(jnp.shape, (*index, w)))
        row, column = (jnp.broadcast_to(part, shape) for part in index)
        contrib = (
            entries.at[row, column].get(mode="clip")
            if n_row_axes
            else jnp.take(entries, column, mode="clip")
        )
        term = zero_safe_weighted_term(
            weight=w, value=contrib, subnormal_is_accounted_for=True
        )
        hit = jnp.isneginf(contrib) & ~w_is_zero
        total = term if total is None else total + term
        touches = hit if touches is None else touches | hit
    if total is None or touches is None:
        msg = "a read needs at least one interpolated axis"
        raise ValueError(msg)
    out = jnp.where(touches, jnp.asarray(-jnp.inf, total.dtype), total)
    sizes = {a: values.shape[i] for i, a in enumerate(axes) if i not in coords}
    for c, c_axes in coords.values():
        sizes.update({a: c.shape[j] for j, a in enumerate(c_axes)})
    return jnp.broadcast_to(out, tuple(sizes[a] for a in out_axes))


def _add_offset(
    *, index: tuple[IntND, IntND], offset: IntND, to_row: bool
) -> tuple[IntND, IntND]:
    """Add an axis's offset to the row or to the column index of a table read."""
    row, column = index
    return (row + offset, column) if to_row else (row, column + offset)


def scale(*, x: ETable, w: Weight, order: Axes) -> ETable:
    """Return x weighted by `w`; the flags hold only where `w` is positive."""
    axes = union(x.axes, w.axes, order=order)
    wv = expand(x=w.dense(), axes=w.axes, target=axes)
    sup = wv > 0

    def b(a: ValueND) -> ValueND:
        return expand(x=a, axes=x.axes, target=axes)

    return ETable(b(x.val) * wv, axes, b(x.ninf) & sup, b(x.pinf) & sup, b(x.nan) & sup)


def _any(arrays: Iterator[BoolND]) -> BoolND:
    return jnp.any(jnp.stack(jnp.broadcast_arrays(*arrays)), axis=0)


def esum(*, xs: tuple[ETable, ...], order: Axes) -> ETable:
    """Return the sum of expectation tables; the flags are ORed.

    The tables are targets of one regime transition, so the values are summed in
    value order, as `GridSearch` sums its regime mixture: neither the regime ids
    nor the names reach the order of the sum.
    """
    axes = union(*(x.axes for x in xs), order=order)
    return ETable(
        sum_terms_in_value_order(
            terms=tuple(expand(x=x.val, axes=x.axes, target=axes) for x in xs)
        ),
        axes,
        _any(expand(x=x.ninf, axes=x.axes, target=axes) for x in xs),
        _any(expand(x=x.pinf, axes=x.axes, target=axes) for x in xs),
        _any(expand(x=x.nan, axes=x.axes, target=axes) for x in xs),
    )


def regime_mixture(
    *,
    parts: tuple[ETable, ...],
    probs: tuple[Weight, ...],
    order: Axes,
    prescaled: tuple[int, ...],
) -> Table:
    """Return sum_r P_r E_r / sum_r P_r; NaN unless the P_r form a distribution.

    As GridSearch. `prescaled[i] = k > 0`: part i is already weighted
    (target_mixing) and stands for the next k entries of `probs`, which then only
    enter the mass.
    """
    scaled, k = [], 0
    for x, n in zip(parts, prescaled, strict=True):
        if n:
            scaled.append(x)
            k += n
        else:
            scaled.append(scale(x=x, w=probs[k], order=order))
            k += 1
    e = finalize(esum(xs=tuple(scaled), order=order))
    axes = union(e.axes, *(p.axes for p in probs), order=order)
    # In value order, like the numerator: a fold in target order rounds
    # `(1 - 4 tiny) + tiny` to one when the large probability comes first. The
    # leading `0 +` is the start of the former `sum(...)`; it is exact and keeps
    # the program of a one-target mixture as it was.
    mass = 0 + sum_terms_in_value_order(
        terms=tuple(expand(x=p.dense(), axes=p.axes, target=axes) for p in probs)
    )
    negative = _any(expand(x=p.dense(), axes=p.axes, target=axes) < 0 for p in probs)
    bad = negative | ~(jnp.abs(mass - 1.0) <= MAX_REGIME_MASS_DEVIATION)
    v = expand(x=_value(e), axes=e.axes, target=axes) / jnp.where(bad, 1.0, mass)
    return Table(jnp.where(bad, jnp.nan, v), axes, None)


def _scaled_node_weights(
    *, factors: tuple[ValueND, ...], shape: tuple[int, ...]
) -> tuple[FloatND, IntND]:
    """Return each node's probability as a coefficient and its own base-two shift.

    Every node gets its own shift, so a node whose product of factors lies below
    the format keeps its exact probability beside nodes of order one.
    """
    if not factors:
        return jnp.ones(shape), jnp.zeros(shape, dtype=jnp.int32)
    stacked = jnp.stack(tuple(jnp.broadcast_to(f, shape) for f in factors))
    coefficient, shift = jax.vmap(scaled_joint_weight, in_axes=1)(
        stacked.reshape((len(factors), -1))
    )
    return coefficient.reshape(shape), shift.reshape(shape)


def mask_nan(*, x: ETable, probs: tuple[Weight, ...], order: Axes) -> ETable:
    """Keep x's NaN flag only where some of `probs` is positive."""
    axes = union(x.axes, *(p.axes for p in probs), order=order)
    pos = _any(expand(x=p.dense(), axes=p.axes, target=axes) > 0 for p in probs)
    shape = jnp.broadcast_shapes(
        pos.shape, expand(x=x.val, axes=x.axes, target=axes).shape
    )

    def b(a: ValueND) -> ValueND:
        return jnp.broadcast_to(expand(x=a, axes=x.axes, target=axes), shape)

    return ETable(b(x.val), axes, b(x.ninf), b(x.pinf), b(x.nan) & pos)


def finalize(x: ETable) -> Table:
    """Return the values of an expectation table, specials restored."""
    v = jnp.where(
        x.nan | (x.pinf & x.ninf),
        jnp.nan,
        jnp.where(x.pinf, jnp.inf, jnp.where(x.ninf, -jnp.inf, x.val)),
    )
    return Table(v, x.axes, None)


# --------------------------------------------------------------------------- lotteries


class InterpolationInLotteryError(PyLCMError):
    """An interpolation weight reached the lottery a certainty equivalent reduces."""


def lottery(
    *,
    blocks: tuple[LotteryBlock, ...],
    out_axes: Axes,
    order: Axes,
    aggregate_scaled: Callable[..., FloatND],
) -> Table:
    """Return a nonlinear certainty equivalent of the joint lottery, as GridSearch.

    `blocks`: per target its read, its node weights and its regime weight P_r. Every
    axis of a block outside `out_axes` is one of its nodes: each block's nodes are
    flattened onto one trailing axis, the blocks are laid end to end and
    `aggregate_scaled(values=, coefficients=, shifts=)` reduces the whole lottery.
    A node's probability P_r * prod(node weights) is carried as a coefficient and
    its own base-two shift, as GridSearch carries it: a product below the format's
    range is still a node that can occur. A node with a zero factor cannot occur
    and takes a live node's value (pylcm's `_values_without_impossible_nodes`);
    NaN where the P_r are not a distribution.

    The lottery consists of genuine draws and target regimes only. An interpolation
    weight is no probability: a read between nodes is interpolated before this step,
    at each draw, so a block that still holds one is refused.
    """
    arms = []
    for reads, ws, _ in blocks:
        if any(wt.interp for wt in ws):
            msg = (
                "A nonlinear certainty equivalent was asked to reduce a lottery "
                "with interpolation weights among its node weights. Interpolation "
                "weights sum to one but are not probabilities: the read must be "
                "interpolated first, at each draw."
            )
            raise InterpolationInLotteryError(msg)
        axes = union(*(x.axes for x in reads), *(w.axes for w in ws), order=order)
        target = out_axes + tuple(a for a in axes if a not in out_axes)
        (x,) = reads
        v = expand(x=_value(finalize(x)), axes=x.axes, target=target)
        factors = tuple(expand(x=wt.dense(), axes=wt.axes, target=target) for wt in ws)
        arms.append((v, factors))
    # the output's shape: every block broadcast over the output axes
    out_shape = jnp.broadcast_shapes(
        *(a.shape[: len(out_axes)] for v, fs in arms for a in (v, *fs))
    )
    values, coefficients, shifts = [], [], []
    for v, fs in arms:
        node_shape = jnp.broadcast_shapes(*(a.shape[len(out_axes) :] for a in (v, *fs)))
        shape = out_shape + node_shape
        values.append(jnp.broadcast_to(v, shape).reshape((*out_shape, -1)))
        coefficient, shift = _scaled_node_weights(factors=fs, shape=shape)
        coefficients.append(coefficient.reshape((*out_shape, -1)))
        shifts.append(shift.reshape((*out_shape, -1)))
    all_values = jnp.concatenate(values, axis=-1)
    all_coefficients = jnp.concatenate(coefficients, axis=-1)
    # pylcm's `_values_without_impossible_nodes`, batched over the output cells: a
    # node with a zero factor has a coefficient that is zero in its bits, and it
    # takes the value of the node with the largest coefficient
    stand_in = jnp.take_along_axis(
        all_values, jnp.argmax(all_coefficients, axis=-1)[..., None], axis=-1
    )
    all_values = jnp.where(is_represented_zero(all_coefficients), stand_in, all_values)
    ce = aggregate_scaled(
        values=all_values,
        coefficients=all_coefficients,
        shifts=jnp.concatenate(shifts, axis=-1),
    )
    probs = [p for _, _, p in blocks if p is not None]
    mass = sum_terms_in_value_order(
        terms=tuple(expand(x=p.dense(), axes=p.axes, target=out_axes) for p in probs)
    )
    negative = _any(
        expand(x=p.dense(), axes=p.axes, target=out_axes) < 0 for p in probs
    )
    ok = regime_mass_is_a_distribution(
        probability_mass=mass, has_negative_probability=negative
    )
    return Table(jnp.where(ok, ce, jnp.nan), out_axes, None)
