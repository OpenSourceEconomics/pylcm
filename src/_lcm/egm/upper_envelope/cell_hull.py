r"""Exact owner sequence of the affine envelope inside one node cell.

A node cell is covered by at most one affine link from each monotone run. The
upper envelope is therefore the maximum of a fixed, small set of rational lines
whose coefficients are determined by stored IEEE endpoint operands.

The owner sequence and the states at which it changes are structural predicates:
a rounded product may neither invent a tie nor move a right-continuous handover
by one representable state. They are consequently resolved together by the
fixed-width exact kernel in ``_exact_affine``. Every float is decoded as a signed
dyadic, comparisons are integer determinants, and a crossing is rounded directly
to the least IEEE state at or above its exact rational root.

Keeping the whole cell inside one FFI call is part of the contract. Expanding the
integer limbs, or calling one exact product at each arithmetic site, would make
the traced solve scale with the representation and recreate the compile failure
that motivated this boundary. The JAX program instead sees one operation per
cell regardless of limb count or owner-walk length.

`ordinary_hull_owners` walks the same envelope with working-precision readings
of the lines at the two cell edges, in plain JAX.
"""

import jax
import jax.numpy as jnp

from _lcm.egm.comparison_arithmetic import ComparisonArithmetic
from _lcm.egm.upper_envelope._exact_affine.ffi import exact_cell_hull
from lcm.typing import (
    BoolND,
    Float1D,
    FloatND,
    Int1D,
    IntND,
    ScalarBool,
    ScalarFloat,
    ScalarInt,
)


def hull_owners(
    *,
    left: FloatND,
    right: FloatND,
    live: BoolND,
    low: IntND,
    high: IntND,
    endog_grid: Float1D,
    value: Float1D,
    max_runs: int,
    arithmetic: ComparisonArithmetic,
) -> tuple[Float1D, Int1D, ScalarBool]:
    """Return breakpoints and owners across one node cell.

    Args:
        left: Abscissa of the cell's left edge.
        right: Abscissa of the cell's right edge.
        live: Boolean ``(max_runs,)`` mask; whether each run covers the cell.
        low: Candidate index of each link's lower endpoint, ``(max_runs,)``.
        high: Candidate index of each link's upper endpoint, ``(max_runs,)``.
        endog_grid: Candidate endogenous grid points in producer order.
        value: Candidate value-correspondence points at ``endog_grid``.
        max_runs: Static capacity for the number of monotone runs.
        arithmetic: `"certified"` resolves the cell exactly in the native kernel,
            `"ordinary"` in the working precision.

    Returns:
        The ``max_runs + 1`` weakly ascending breakpoints, the ``max_runs``
        owner indices, and whether exact resolution failed. Slots after the last
        positive-width piece are parked at ``right`` and repeat the last owner.

    """
    if arithmetic == "ordinary":
        return ordinary_hull_owners(
            left=left,
            right=right,
            live=live,
            low=low,
            high=high,
            endog_grid=endog_grid,
            value=value,
            max_runs=max_runs,
        )
    # The call receives a copy of its operands per cell, so it gets the endpoints of
    # this cell's own lines instead of the whole candidate row.
    endpoints = jnp.concatenate([low, high])
    run = jnp.arange(max_runs, dtype=jnp.int32)
    bounds, owners, status = exact_cell_hull(
        left=left,
        right=right,
        live=live,
        low=run,
        high=run + max_runs,
        endog_grid=endog_grid[endpoints],
        value=value[endpoints],
        max_runs=max_runs,
    )
    return bounds, owners, status != 0


def line_values(
    *, x0: FloatND, x1: FloatND, v0: FloatND, v1: FloatND, x_query: FloatND
) -> tuple[FloatND, BoolND]:
    """Read affine lines at `x_query` in the working precision.

    A reading at either endpoint is the stored ordinate itself, so two links of
    one run agree exactly at the node they share.

    Returns:
        Tuple of the readings and whether each is resolved: both ordinates and
        the reading are finite, and the link has positive width.

    """
    share = (x_query - x0) / (x1 - x0)
    read = jnp.where(x_query == x1, v1, v0 + share * (v1 - v0))
    resolved = (x1 > x0) & jnp.isfinite(v0) & jnp.isfinite(v1) & jnp.isfinite(read)
    return read, resolved


type _WalkCarry = tuple[ScalarInt, ScalarInt, ScalarFloat, Float1D, Int1D]


def ordinary_hull_owners(
    *,
    left: FloatND,
    right: FloatND,
    live: BoolND,
    low: IntND,
    high: IntND,
    endog_grid: Float1D,
    value: Float1D,
    max_runs: int,
) -> tuple[Float1D, Int1D, ScalarBool]:
    """Return working-precision breakpoints and owners across one node cell.

    Each line enters only through its rounded readings at the two cell edges.
    The line with the highest reading at the left edge owns the cell there; on
    equal readings the one with the higher reading at the right edge does, and
    on two equal readings the first in run order. The walk then hands over at
    the earliest crossing with a line that is strictly higher at the right edge,
    with the same order of preference among lines crossing at one state.

    The reading at the right edge rises strictly from owner to owner, so the walk
    visits each line at most once and no rounding can leave it undecided. The
    cell is unresolved only where a live line has no finite reading, or where the
    gaps between the readings overflow.

    Args and returns are those of `hull_owners`.
    """
    x0, x1, v0, v1 = endog_grid[low], endog_grid[high], value[low], value[high]
    at_left, left_resolved = line_values(x0=x0, x1=x1, v0=v0, v1=v1, x_query=left)
    at_right, right_resolved = line_values(x0=x0, x1=x1, v0=v0, v1=v1, x_query=right)
    spread = _spread(readings=at_left, live=live) + _spread(
        readings=at_right, live=live
    )
    unresolved = jnp.any(live & ~(left_resolved & right_resolved)) | jnp.isposinf(
        spread
    )
    at_left = jnp.where(live, at_left, -jnp.inf)
    at_right = jnp.where(live, at_right, -jnp.inf)

    highest = at_left == jnp.max(at_left)
    first = jnp.argmax(jnp.where(highest, at_right, -jnp.inf)).astype(jnp.int32)
    slots = jnp.arange(max_runs)

    def rises(carry: _WalkCarry) -> ScalarBool:
        _, owner, _, _, _ = carry
        return jnp.any(at_right > at_right[owner]) & ~unresolved

    def hand_over(carry: _WalkCarry) -> _WalkCarry:
        piece, owner, reached, bounds, owners = carry
        # A rival that is not below the owner at the left edge ties with it to
        # rounding where the owner took over, so its lead is zero.
        lead = jnp.maximum(at_left[owner] - at_left, 0.0)
        gain = at_right - at_right[owner]
        rival = gain > 0
        # The share of the cell at which each rival overtakes the owner, never
        # before the owner itself took over.
        share = jnp.where(rival, lead / jnp.where(rival, lead + gain, 1.0), jnp.inf)
        share = jnp.where(rival, jnp.clip(share, reached, 1.0), jnp.inf)
        earliest = jnp.min(share)
        successor = jnp.argmax(jnp.where(share == earliest, at_right, -jnp.inf)).astype(
            jnp.int32
        )
        state = jnp.clip(left + earliest * (right - left), left, right)
        return (
            piece + 1,
            successor,
            earliest,
            bounds.at[piece].set(state),
            jnp.where(slots >= piece, successor, owners),
        )

    _, _, _, bounds, owners = jax.lax.while_loop(
        rises,
        hand_over,
        (
            jnp.int32(1),
            first,
            jnp.zeros((), dtype=left.dtype),
            jnp.full(max_runs + 1, right).at[0].set(left),
            jnp.full(max_runs, first),
        ),
    )
    return bounds, owners, unresolved


def _spread(*, readings: FloatND, live: BoolND) -> ScalarFloat:
    """Return the largest gap between two live readings, `-inf` without any."""
    return jnp.max(jnp.where(live, readings, -jnp.inf)) - jnp.min(
        jnp.where(live, readings, jnp.inf)
    )
