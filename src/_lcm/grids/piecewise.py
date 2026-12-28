"""The machinery behind the piecewise continuous grids of `lcm.grids`.

The public grids declare interior breakpoints with explicit equality ownership;
this module validates and caches their segments and builds their nodes and
coordinates.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np

from _lcm.axis_boundaries import BoundaryOwner, effective_segment_bounds
from _lcm.dtypes import canonical_float_dtype
from _lcm.grids import coordinates as grid_coordinates
from _lcm.typing import ReadOnlyHostArray, read_only_host_array
from _lcm.utils.error_messages import format_messages
from lcm.exceptions import GridInitializationError
from lcm.typing import Float1D, FloatND, Int1D, ScalarFloat

if TYPE_CHECKING:
    type PiecewisePointCounts = tuple[int, ...]
else:
    # The constructor's validator owns element errors and maps them to the
    # public GridInitializationError. The runtime alias keeps the package claw
    # from sampling an invalid tuple element before that validator runs.
    type PiecewisePointCounts = tuple[Any, ...]  # noqa: PAN002 - runtime fallback, explained in the comment above


def _piecewise_nodes(
    *,
    bounds: tuple[float, ...],
    segment_starts: Float1D,
    segment_stops: Float1D,
    points_per_segment: tuple[int, ...],
    logarithmic: bool,
) -> ReadOnlyHostArray:
    """Construct and concatenate every segment's output nodes on the host.

    The nodes of a segment come from its declared bounds. Clipping then moves an
    endpoint that the neighbouring segment owns to the next float inside.
    """
    space = grid_coordinates.logspace if logarithmic else grid_coordinates.linspace
    starts, stops = np.asarray(segment_starts), np.asarray(segment_stops)
    segments = [
        np.clip(
            space(
                start=grid_coordinates.as_written(bounds[i]),
                stop=grid_coordinates.as_written(bounds[i + 1]),
                n_points=n_points,
            ).astype(starts.dtype),
            starts[i],
            stops[i],
        )
        for i, n_points in enumerate(points_per_segment)
    ]
    return read_only_host_array(value=np.concatenate(segments), dtype=starts.dtype)


def piecewise_coordinate(
    *,
    value: FloatND,
    segment_selection_thresholds: Float1D,
    segment_starts: Float1D,
    segment_stops: Float1D,
    segment_n_points: Int1D,
    cumulative_offsets: Int1D,
    logarithmic: bool,
) -> FloatND:
    """Return the ownership-aware generalized coordinate of `value`."""
    segment_idx = jnp.searchsorted(segment_selection_thresholds, value, side="right")
    coordinate_function = (
        grid_coordinates.get_logspace_coordinate
        if logarithmic
        else grid_coordinates.get_linspace_coordinate
    )
    local_coordinate = coordinate_function(
        value=value,
        start=segment_starts[segment_idx],
        stop=segment_stops[segment_idx],
        n_points=segment_n_points[segment_idx],
    )
    return cumulative_offsets[segment_idx] + local_coordinate


@dataclass(frozen=True, kw_only=True)
class PiecewiseGridFields:
    """The validated fields of a piecewise grid, which its constructor stores."""

    start: float
    stop: float
    points_per_segment: tuple[int, ...]
    _breakpoint_values: Float1D
    _segment_selection_thresholds: Float1D
    _segment_starts: Float1D
    _segment_stops: Float1D
    _segment_n_points: Int1D
    _cumulative_offsets: Int1D
    _nodes: ReadOnlyHostArray


def piecewise_grid_fields(
    *,
    start: float,
    stop: float,
    breakpoint_values: tuple[float, ...],
    owners: tuple[BoundaryOwner, ...],
    points_per_segment: PiecewisePointCounts,
    logarithmic: bool,
) -> PiecewiseGridFields:
    """Cast and validate one breakpoint-first grid declaration; return its fields.

    The public piecewise grid hands in its breakpoints split into their values and
    owners and stores the declarations itself.
    """
    dtype = canonical_float_dtype()
    start_jax = jnp.asarray(start, dtype=dtype)
    stop_jax = jnp.asarray(stop, dtype=dtype)
    breakpoint_values_jax = jnp.asarray(breakpoint_values, dtype=dtype)
    integer_counts = _integer_point_counts(points_per_segment=points_per_segment)
    segment_n_points = jnp.asarray(integer_counts, dtype=jnp.int32)
    segment_starts, segment_stops = effective_segment_bounds(
        start=start_jax,
        stop=stop_jax,
        breakpoints=breakpoint_values_jax,
        owners=owners,
    )
    _validate_piecewise_grid(
        start=start_jax,
        stop=stop_jax,
        breakpoint_values=breakpoint_values_jax,
        owners=owners,
        segment_n_points=segment_n_points,
        n_declared_point_counts=len(points_per_segment),
        segment_starts=segment_starts,
        segment_stops=segment_stops,
        requires_positive_bounds=logarithmic,
    )
    cumulative_offsets = jnp.concatenate(
        (
            jnp.asarray((0,), dtype=jnp.int32),
            jnp.cumsum(segment_n_points[:-1], dtype=jnp.int32),
        )
    )

    return PiecewiseGridFields(
        start=start,
        stop=stop,
        points_per_segment=integer_counts,
        _breakpoint_values=breakpoint_values_jax,
        _segment_selection_thresholds=segment_starts[1:],
        _segment_starts=segment_starts,
        _segment_stops=segment_stops,
        _segment_n_points=segment_n_points,
        _cumulative_offsets=cumulative_offsets,
        _nodes=_piecewise_nodes(
            bounds=(start, *breakpoint_values, stop),
            segment_starts=segment_starts,
            segment_stops=segment_stops,
            points_per_segment=integer_counts,
            logarithmic=logarithmic,
        ),
    )


def _integer_point_counts(
    *, points_per_segment: PiecewisePointCounts
) -> tuple[int, ...]:
    """Return the counts, refusing anything but a Python integer."""
    errors = [
        f"points_per_segment[{index}] must be a Python integer >= 2, but is "
        f"{type(value).__name__}"
        for index, value in enumerate(points_per_segment)
        if isinstance(value, bool) or not isinstance(value, int)
    ]
    if errors:
        raise GridInitializationError(format_messages(tuple(errors)))
    return tuple(points_per_segment)


_MIN_POINTS_PER_SEGMENT = 2


def _validate_piecewise_grid(
    *,
    start: ScalarFloat,
    stop: ScalarFloat,
    breakpoint_values: Float1D,
    owners: tuple[BoundaryOwner, ...],
    segment_n_points: Int1D,
    n_declared_point_counts: int,
    segment_starts: Float1D,
    segment_stops: Float1D,
    requires_positive_bounds: bool,
) -> None:
    """Validate a canonical breakpoint-first piecewise-grid declaration."""
    errors = _boundary_validation_errors(
        start=start,
        stop=stop,
        breakpoint_values=breakpoint_values,
        requires_positive_bounds=requires_positive_bounds,
    ) + _segment_validation_errors(
        breakpoint_values=breakpoint_values,
        owners=owners,
        segment_n_points=segment_n_points,
        n_declared_point_counts=n_declared_point_counts,
        segment_starts=segment_starts,
        segment_stops=segment_stops,
    )
    if errors:
        raise GridInitializationError(format_messages(errors))


def _boundary_validation_errors(
    *,
    start: ScalarFloat,
    stop: ScalarFloat,
    breakpoint_values: Float1D,
    requires_positive_bounds: bool,
) -> tuple[str, ...]:
    """Return endpoint and nominal-breakpoint validation messages."""
    errors: list[str] = []
    finite_outer = bool(jnp.isfinite(start) & jnp.isfinite(stop))
    finite_breakpoints = bool(jnp.all(jnp.isfinite(breakpoint_values)))

    if not finite_outer:
        errors.append("start and stop must be finite")
    elif not bool(start < stop):
        errors.append(f"start < stop is required, but got {start} and {stop}")

    if not finite_breakpoints:
        errors.append("all breakpoint values must be finite")
    elif finite_outer and breakpoint_values.size:
        if not bool(jnp.all((start < breakpoint_values) & (breakpoint_values < stop))):
            errors.append(
                "all breakpoint values must lie strictly between start and stop"
            )
        if not bool(jnp.all(jnp.diff(breakpoint_values) > 0)):
            errors.append("breakpoint values must be strictly increasing")

    if requires_positive_bounds:
        all_bounds = jnp.concatenate((start[None], breakpoint_values, stop[None]))
        if not bool(jnp.all(all_bounds > 0)):
            errors.append("all log-grid boundaries must be strictly positive")

    return tuple(errors)


def _segment_validation_errors(
    *,
    breakpoint_values: Float1D,
    owners: tuple[BoundaryOwner, ...],
    segment_n_points: Int1D,
    n_declared_point_counts: int,
    segment_starts: Float1D,
    segment_stops: Float1D,
) -> tuple[str, ...]:
    """Return point-count, ownership, and effective-bound validation messages."""
    errors: list[str] = []
    expected_counts = int(breakpoint_values.size) + 1
    if n_declared_point_counts != expected_counts:
        errors.append(
            "points_per_segment must contain one count per segment: "
            f"expected {expected_counts}, got {n_declared_point_counts}"
        )
    if segment_n_points.size and not bool(
        jnp.all(segment_n_points >= _MIN_POINTS_PER_SEGMENT)
    ):
        errors.append("every points_per_segment count must be an integer >= 2")

    if any(owner not in ("left", "right") for owner in owners):
        errors.append("every breakpoint owner must be exactly 'left' or 'right'")

    finite_bounds = bool(
        jnp.all(jnp.isfinite(segment_starts)) & jnp.all(jnp.isfinite(segment_stops))
    )
    if finite_bounds and not bool(jnp.all(segment_starts < segment_stops)):
        errors.append(
            "every segment must retain distinct representable bounds after "
            "applying breakpoint ownership"
        )
    return tuple(errors)
