"""Functions to generate and work with different kinds of grids.

The `get_*_coordinate` helpers take JAX arrays of any rank: a `Grid`
method passes a 0-d value, while a piecewise dispatch selects segments
via `searchsorted` and passes `start` / `stop` / `n_points` indexed by
an N-d `segment_idx`. `linspace` / `logspace` build a grid from JAX scalar
bounds and a host node count.
"""

import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from lcm.typing import Float1D, FloatND, IntND, ScalarFloat


def linspace(
    *,
    start: ScalarFloat,
    stop: ScalarFloat,
    n_points: int,
) -> Float1D:
    """Wrapper around jnp.linspace.

    Returns a linearly spaced grid between start and stop with n_points, including both
    endpoints.

    """
    return jnp.linspace(start, stop, n_points)


def get_linspace_coordinate(
    *,
    value: FloatND,
    start: FloatND,
    stop: FloatND,
    n_points: IntND,
) -> FloatND:
    """Map a value into the input needed for jax.scipy.ndimage.map_coordinates.

    A one-point grid has no spacing to divide by and holds a single value, so every
    value maps to its only index.

    The spacing of a grid known before tracing is computed on the host, so it
    enters a compiled program as one correctly rounded constant. Computed inside
    the program, it is folded by the compiler, which may replace the division by a
    multiplication with the reciprocal depending on the order it folds the
    operands in; two programs reading the same grid then disagree in the last
    place. A traced grid (a piecewise segment, a log-space bound) keeps the
    in-program spacing.
    """
    if not any(isinstance(arg, Tracer) for arg in (start, stop, n_points)):
        start_host = np.asarray(start)
        n_steps_host = np.asarray(n_points) - 1
        step_length_host = (np.asarray(stop) - start_host) / np.where(
            n_steps_host > 0, n_steps_host, 1
        ).astype(start_host.dtype)
        return jnp.where(n_steps_host > 0, (value - start) / step_length_host, 0.0)
    n_steps = n_points - 1
    step_length = (stop - start) / jnp.where(n_steps > 0, n_steps, 1)
    return jnp.where(n_steps > 0, (value - start) / step_length, 0.0)


def logspace(
    *,
    start: ScalarFloat,
    stop: ScalarFloat,
    n_points: int,
) -> Float1D:
    """Wrapper around jnp.logspace.

    Returns a logarithmically spaced grid between start and stop with n_points,
    including both endpoints.

    From the JAX documentation:

        In linear space, the sequence starts at base ** start (base to the power of
        start) and ends with base ** stop [...].

    Note: Due to numerical precision in exp/log operations, we explicitly set the
    first and last points to exactly start and stop.

    """
    start_linear = jnp.log(start)
    stop_linear = jnp.log(stop)
    grid = jnp.logspace(start_linear, stop_linear, n_points, base=jnp.e)
    return grid.at[0].set(start).at[-1].set(stop)


def get_logspace_coordinate(
    *,
    value: FloatND,
    start: FloatND,
    stop: FloatND,
    n_points: IntND,
) -> FloatND:
    """Map a value into the input needed for jax.scipy.ndimage.map_coordinates.

    A one-point grid holds a single value, so every value maps to its only index
    with a zero derivative. Its inactive arithmetic uses regular positive bounds
    and a regular query, keeping both branches of the final selection finite.
    """
    n_steps = n_points - 1
    has_steps = n_steps > 0
    start = jnp.where(has_steps, start, 1.0)
    stop = jnp.where(has_steps, stop, 2.0)
    value = jnp.where(has_steps, value, 1.0)

    # Transform start, stop, and value to linear scale
    start_linear = jnp.log(start)
    stop_linear = jnp.log(stop)
    value_linear = jnp.log(value)

    # Calculate coordinate in linear space
    coordinate_in_linear_space = get_linspace_coordinate(
        value=value_linear,
        start=start_linear,
        stop=stop_linear,
        n_points=n_points,
    )

    # Calculate rank of lower and upper point in logarithmic space
    rank_lower_gridpoint = jnp.floor(coordinate_in_linear_space)
    rank_upper_gridpoint = rank_lower_gridpoint + 1

    # Calculate lower and upper point in logarithmic space
    step_length_linear = (stop_linear - start_linear) / jnp.where(has_steps, n_steps, 1)
    lower_gridpoint = jnp.exp(start_linear + step_length_linear * rank_lower_gridpoint)
    upper_gridpoint = jnp.exp(start_linear + step_length_linear * rank_upper_gridpoint)

    # Calculate the decimal part of coordinate
    logarithmic_step_size_at_coordinate = upper_gridpoint - lower_gridpoint
    distance_from_lower_gridpoint = value - lower_gridpoint

    # If the distance from the lower gridpoint is zero, the coordinate corresponds to
    # the rank of the lower gridpoint. The other extreme is when the distance is equal
    # to the logarithmic step size at the coordinate, in which case the coordinate
    # corresponds to the rank of the upper gridpoint. For values in between, the
    # coordinate lies on a linear scale between the ranks of the lower and upper
    # gridpoints.
    decimal_part = distance_from_lower_gridpoint / logarithmic_step_size_at_coordinate
    return jnp.where(has_steps, rank_lower_gridpoint + decimal_part, 0.0)


def get_process_coordinate(*, value: FloatND, nodes: Float1D) -> FloatND:
    """Return the generalized coordinate of a value among the nodes of a process.

    As `get_irreg_coordinate`, except that the nodes may all coincide, as they do for
    a process without risk. Their common value then has coordinate zero. Any other
    value has no finite coordinate.
    """
    return jnp.where(
        (nodes[0] == nodes[-1]) & (value == nodes[0]),
        0.0,
        get_irreg_coordinate(value=value, points=nodes),
    )


def get_irreg_coordinate(
    *,
    value: FloatND,
    points: Float1D,
) -> FloatND:
    """Return the generalized coordinate of a value in an irregularly spaced grid.

    Uses binary search (jnp.searchsorted) to find the position of the value among
    the grid points, then linearly interpolates (or extrapolates) to get a
    fractional coordinate.

    `_lcm.egm.interp.locate_on_grid` brackets a query on a sorted grid the same
    way and differs deliberately at the edges: it edge-clamps so a read never
    extrapolates, whereas this one extrapolates along the nearest segment's slope.
    A bug found in one bracket lookup is worth checking against the other.

    Args:
        value: The value to find the coordinate for.
        points: The grid points as a JAX array in ascending order.

    Returns:
        The generalized coordinate of the value in the grid. For a value equal to
        points[i], returns i. For values between grid points, returns a fractional
        coordinate based on linear interpolation. For values outside the grid
        range, extrapolates using the slope of the nearest segment.

    """
    n_points = len(points)

    # A single point holds the whole grid: there is no segment to interpolate
    # along, and every value resolves to that one index.
    if n_points == 1:
        return jnp.zeros_like(value)

    # Find the index of the first point greater than value. An unrolled search is
    # the same bisection without a loop instruction, so a compiled program that
    # reads many grids stays one program.
    idx_upper = jnp.searchsorted(points, value, side="right", method="scan_unrolled")

    # Clamp to valid range for interpolation
    idx_upper = jnp.clip(idx_upper, 1, n_points - 1)
    idx_lower = idx_upper - 1

    # Get the lower and upper grid points
    lower_point = points[idx_lower]
    upper_point = points[idx_upper]

    # Linear interpolation between grid points
    step_size = upper_point - lower_point
    distance_from_lower = value - lower_point
    decimal_part = distance_from_lower / step_size

    return idx_lower + decimal_part
