"""Functions to generate and work with different kinds of grids.

The `get_*_coordinate` helpers take JAX arrays of any rank: a `Grid`
method passes a 0-d value, while a piecewise dispatch selects segments
via `searchsorted` and passes `start` / `stop` / `n_points` indexed by
an N-d `segment_idx`. `linspace`, `midpoints` and `logspace` build nodes on the
host from bounds known before tracing.
"""

from decimal import Decimal, localcontext
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax.core import Tracer

from lcm.typing import Float1D, FloatND, IntND

# Decimal digits of the log-spaced nodes before their single rounding.
_LOG_NODE_DIGITS = 40


def as_written(value: float) -> Fraction:
    """Return the decimal number a float was written as, e.g. 1/10 for `0.1`.

    This is the shortest decimal that names the float.
    """
    return Fraction(repr(float(value)))


def linspace(
    *, start: Fraction, stop: Fraction, n_points: int
) -> npt.NDArray[np.float64]:
    """Return equally spaced nodes from `start` to `stop`, both included.

    Every node is computed exactly and rounded once, to float64. A node that is a
    round number is therefore the float a user gets by writing that number, and a
    constraint such as `savings >= 0.9` keeps a node at 0.9.
    """
    if n_points == 1:
        return np.array([float(start)])
    return _equal_steps(
        start=start, stop=stop, positions=range(n_points), n_steps=n_points - 1
    )


def midpoints(
    *, start: Fraction, stop: Fraction, n_points: int
) -> npt.NDArray[np.float64]:
    """Return the midpoints of `n_points` equal cells, each rounded once."""
    return _equal_steps(
        start=start,
        stop=stop,
        positions=range(1, 2 * n_points, 2),
        n_steps=2 * n_points,
    )


def _equal_steps(
    *, start: Fraction, stop: Fraction, positions: range, n_steps: int
) -> npt.NDArray[np.float64]:
    """Return `start + position / n_steps * (stop - start)`, rounded once.

    Python rounds the quotient of two integers correctly.
    """
    lower = start.numerator * stop.denominator
    upper = stop.numerator * start.denominator
    denominator = start.denominator * stop.denominator * n_steps
    return np.array(
        [
            (lower * (n_steps - position) + upper * position) / denominator
            for position in positions
        ]
    )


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
    place. A traced grid (a piecewise segment) keeps the in-program
    spacing.

    A value on a node gets that node's index exactly (`_snap_to_node`).
    """
    if not any(isinstance(arg, Tracer) for arg in (start, stop, n_points)):
        start_host = np.asarray(start)
        n_steps_host = np.asarray(n_points) - 1
        step_length_host = (np.asarray(stop) - start_host) / np.where(
            n_steps_host > 0, n_steps_host, 1
        ).astype(start_host.dtype)
        largest_host = np.maximum(np.abs(start_host), np.abs(np.asarray(stop)))
        return jnp.where(
            n_steps_host > 0,
            _snap_to_node(
                coordinate=(value - start) / step_length_host,
                rounding=jnp.asarray(
                    _ROUNDING_STEPS
                    * np.finfo(start_host.dtype).eps
                    * (largest_host / step_length_host + n_steps_host),
                    dtype=start_host.dtype,
                ),
            ),
            0.0,
        )
    n_steps = n_points - 1
    step_length = (stop - start) / jnp.where(n_steps > 0, n_steps, 1)
    largest = jnp.maximum(jnp.abs(start), jnp.abs(stop))
    return jnp.where(
        n_steps > 0,
        _snap_to_node(
            coordinate=(value - start) / step_length,
            rounding=_ROUNDING_STEPS
            * jnp.finfo(step_length.dtype).eps
            * (largest / step_length + n_steps),
        ),
        0.0,
    )


# Bound on the rounding of a node's linear coordinate, see `_snap_to_node`. With
# `u = eps / 2`, a node, `start` and `stop` are each off by at most `u` times the
# largest bound, and `start` and `stop` of a piecewise segment by one more float. That
# moves the coordinate of a node by at most `4 * eps * largest / step`. The
# subtractions and divisions add less than `4 * eps * n_steps`.
_ROUNDING_STEPS = 4

# The same bound for a logarithmic coordinate, where `log` and `exp` round too.
_LOG_ROUNDING_STEPS = 8


def _snap_to_node(*, coordinate: FloatND, rounding: FloatND) -> FloatND:
    """Return the node's index for a coordinate that differs from it by rounding only.

    A node is the rounded exact number, so its coordinate computed from `start` and
    the step can miss the index by a few floating-point steps. The read would then
    put a tiny weight on the neighbouring node, and a neighbour with the value `-inf`
    would make it `-inf`. The derivative with respect to the value is unchanged.
    """
    distance = jnp.round(coordinate) - coordinate
    return coordinate + jax.lax.stop_gradient(
        jnp.where(jnp.abs(distance) <= rounding, distance, 0.0)
    )


def logspace(
    *, start: Fraction, stop: Fraction, n_points: int
) -> npt.NDArray[np.float64]:
    """Return logarithmically spaced nodes from `start` to `stop`, both included.

    The nodes are computed with `_LOG_NODE_DIGITS` decimal digits and rounded once,
    to float64, so the middle node between 1 and 100 is 10.
    """
    if n_points == 1:
        return np.array([float(start)])
    with localcontext(prec=_LOG_NODE_DIGITS):
        first = Decimal(start.numerator) / Decimal(start.denominator)
        last = Decimal(stop.numerator) / Decimal(stop.denominator)
        log_ratio = (last / first).ln()
        nodes = [
            float(first * (log_ratio * position / (n_points - 1)).exp())
            for position in range(n_points)
        ]
    return np.array([float(start), *nodes[1:-1], float(stop)])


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
    step_length_linear = (stop_linear - start_linear) / jnp.where(has_steps, n_steps, 1)
    coordinate_in_linear_space = (value_linear - start_linear) / step_length_linear

    # Calculate rank of lower and upper point in logarithmic space
    rank_lower_gridpoint = jnp.floor(coordinate_in_linear_space)
    rank_upper_gridpoint = rank_lower_gridpoint + 1

    # Calculate lower and upper point in logarithmic space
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
    largest = 1 + jnp.maximum(jnp.abs(start_linear), jnp.abs(stop_linear))
    coordinate = _snap_to_node(
        coordinate=rank_lower_gridpoint + decimal_part,
        rounding=_LOG_ROUNDING_STEPS
        * jnp.finfo(step_length_linear.dtype).eps
        * (largest / step_length_linear + n_steps),
    )
    return jnp.where(has_steps, coordinate, 0.0)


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
