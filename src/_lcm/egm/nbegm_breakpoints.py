"""Breakpoint geometry on the liquid axis.

NBEGM merges every institutional boundary on the liquid axis into one sorted
interval partition: each interval is lower-closed/upper-open, so a liquid value
exactly on a breakpoint belongs to the interval above it. The helpers here map
declared thresholds to their liquid-space preimages, clamp them to the grid
span, and derive per-interval representative points and affine segment
coefficients — consumed by the NBEGM solver's core builders.
"""

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp

from lcm.typing import Float1D, FloatND, ScalarFloat


def affine_coefficients(
    z_of_liquid: Callable[[ScalarFloat], ScalarFloat],
) -> tuple[ScalarFloat, ScalarFloat]:
    """Recover the slope and intercept of an affine boundary variable.

    For a boundary variable `z(assets) = slope * assets + intercept` the slope is
    its derivative (constant for an affine map) and the intercept is its value at
    zero assets. Both are read at zero, so the result is a traced quantity in any
    runtime parameter the function closes over.

    Args:
        z_of_liquid: The boundary variable as a function of the scalar liquid
            state, with every other argument bound.

    Returns:
        Tuple `(slope, intercept)` of the affine map in the liquid state.

    """
    zero = jnp.zeros(())
    slope = jax.grad(z_of_liquid)(zero)
    intercept = z_of_liquid(zero)
    return slope, intercept


def linear_asset_selection_preimage(
    *,
    z_of_liquid: Callable[[ScalarFloat], ScalarFloat],
    threshold: ScalarFloat,
    equality_owner: Literal["below", "above"],
) -> ScalarFloat:
    """Map a coordinate threshold to the first float owned by its right interval.

    The schedule declares ownership in its own coordinate. A decreasing affine
    map reverses that ownership on the liquid axis. Returning the right interval
    selection threshold states the open side exactly on the representable domain:
    a left-owned boundary advances to the next liquid value above it.
    """
    slope, intercept = affine_coefficients(z_of_liquid=z_of_liquid)
    preimage = (threshold - intercept) / slope
    coordinate_above_is_liquid_right = slope > 0.0
    liquid_right_owns = coordinate_above_is_liquid_right == (equality_owner == "above")
    return jnp.where(liquid_right_owns, preimage, next_liquid_above(preimage))


def align_cut_with_grid_sides(
    *,
    cut: ScalarFloat,
    z_of_liquid: Callable[[ScalarFloat], ScalarFloat],
    threshold: ScalarFloat,
    equality_owner: Literal["below", "above"],
    liquid_grid: Float1D,
) -> ScalarFloat:
    """Move a cut so that each grid node lies on the side its coordinate gives it.

    The cut is the rounded inverse of the coordinate map, and the coordinate of a grid
    node next to the threshold is rounded as well. A cut between the last node on the
    left side and the first one on the right side stays where it is. A coordinate that
    does not vary in the liquid state has no sides on the grid, and its cut stays too.
    """
    coordinate = jax.vmap(z_of_liquid)(liquid_grid)
    is_above = (
        coordinate >= threshold if equality_owner == "above" else coordinate > threshold
    )
    slope, _intercept = affine_coefficients(z_of_liquid=z_of_liquid)
    is_right = is_above == (slope > 0.0)
    last_left = jnp.max(jnp.where(is_right, -jnp.inf, liquid_grid))
    first_right = jnp.min(jnp.where(is_right, liquid_grid, jnp.inf))
    aligned = jnp.minimum(jnp.maximum(cut, next_liquid_above(last_left)), first_right)
    return jnp.where(slope == 0.0, cut, aligned)


def next_liquid_above(liquid: FloatND) -> FloatND:
    """Return the first liquid value a comparison can tell from `liquid` from above.

    This is the next float, except next to zero. Compiled comparisons treat
    subnormal numbers as zero, so the first value above zero is the smallest normal
    number.
    """
    tiny = jnp.finfo(liquid.dtype).tiny
    above = jnp.nextafter(liquid, jnp.inf)
    return jnp.where(
        jnp.abs(above) < tiny, jnp.where(liquid < 0.0, 0.0, tiny), above
    ).astype(liquid.dtype)


def clamp_breakpoints_to_grid(*, breakpoints: Float1D, liquid_grid: Float1D) -> Float1D:
    """Clamp asset breakpoints to a margin just outside the liquid grid.

    A boundary whose derived variable has (near-)zero slope in the liquid state has no
    finite asset preimage: `linear_asset_selection_preimage` sends it to `±inf` (the
    threshold is never crossed within reach) or `NaN` (the whole cell sits on the
    boundary). A non-finite breakpoint would make the adjacent interval's midpoint
    non-finite and poison that interval's recovered affine segment — including the live
    interval that holds the query grid. Clamping every breakpoint into a margin one
    grid-width outside `[grid_min, grid_max]` collapses such a boundary to an empty edge
    interval whose midpoint stays finite, while leaving every genuine in-grid breakpoint
    untouched. A `NaN` breakpoint is sent to the upper margin.

    Args:
        breakpoints: Asset breakpoints on the liquid axis, in any order.
        liquid_grid: Ascending liquid-state grid; its endpoints bound the grid.

    Returns:
        The breakpoints clamped into `[grid_min - margin, grid_max + margin]`, all
        finite.

    """
    grid_min = liquid_grid[0]
    grid_max = liquid_grid[-1]
    margin = jnp.maximum(grid_max - grid_min, 1.0)
    lower = grid_min - margin
    upper = grid_max + margin
    finite = jnp.where(jnp.isnan(breakpoints), upper, breakpoints)
    return jnp.clip(finite, lower, upper)


def interval_midpoints(*, liquid_grid: Float1D, breakpoints: Float1D) -> Float1D:
    """Return one interior representative liquid point per interval.

    The outer intervals are unbounded, so the liquid grid's endpoints close them:
    interval 0 spans `[grid_min, b_0)`, interval N spans `[b_{N-1}, grid_max]`, and
    each interior interval the gap between consecutive sorted breakpoints. The
    representative is the midpoint of each closed interval — a point strictly
    inside it (away from the kinks) where the active affine segment is read. An
    interval that holds only its lower edge is read there.

    Args:
        liquid_grid: Liquid-state grid; its endpoints bound the outer intervals.
        breakpoints: Asset breakpoints on the liquid axis, in any order.

    Returns:
        One representative liquid point per interval, length
        `len(breakpoints) + 1`.

    """
    sorted_breakpoints = jnp.sort(a=breakpoints)
    grid_min = liquid_grid[0]
    grid_max = liquid_grid[-1]
    lower_edges = jnp.concatenate([grid_min[None], sorted_breakpoints])
    upper_edges = jnp.concatenate([sorted_breakpoints, grid_max[None]])
    midpoints = 0.5 * (lower_edges + upper_edges)
    # An interval that holds a single float has no interior, and its midpoint can
    # round to the upper edge, which belongs to the next interval.
    holds_one_float = (midpoints == upper_edges) & (lower_edges < upper_edges)
    return jnp.where(holds_one_float, lower_edges, midpoints)


def interval_segment_coefficients(
    *,
    schedule: Callable[[ScalarFloat], ScalarFloat],
    interval_midpoints: Float1D,
) -> tuple[Float1D, Float1D]:
    """Recover a schedule's active affine segment per interval.

    A piecewise-affine schedule of the liquid state is affine inside each interval.
    Reading its slope (by differentiation) and value at the interval's interior
    representative recovers the active segment `value = slope * liquid + intercept`
    that holds throughout that interval. Sampling away from the kinks gives the
    correct one-sided segment at each interval.

    Args:
        schedule: The schedule as a function of the scalar liquid state, with every
            other argument bound.
        interval_midpoints: One interior representative liquid point per interval.

    Returns:
        Tuple `(slopes, intercepts)` of the active affine segment per interval.

    """
    slopes = jax.vmap(jax.grad(schedule))(interval_midpoints)
    values = jax.vmap(schedule)(interval_midpoints)
    intercepts = values - slopes * interval_midpoints
    return slopes, intercepts
