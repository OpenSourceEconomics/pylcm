"""Original grid construction stages admitted by the existing entry owner.

Declarations already exist when this boundary is entered. Their actual buffers
must be retained by the owner before the first stage. This module neither creates
a Grid surrogate nor changes the coordinate arithmetic or endpoint ownership.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.grids import Grid
from _lcm.processes.base import _ContinuousStochasticProcess
from lcm.exceptions import ExecutionPlanningError
from lcm.grids import (
    DiscreteGrid,
    IrregSpacedGrid,
    LinSpacedGrid,
    LogSpacedGrid,
    PiecewiseLinSpacedGrid,
    PiecewiseLogSpacedGrid,
)
from lcm.typing import Float1D, Int1D
lazy from _lcm.materialization import DatedGenerationMaterializer


def admitted_grid_extent(*, spec: Grid) -> int:
    """Read original built-in dimensions without calling a numerical producer."""
    if type(spec) is DiscreteGrid:
        return len(spec.categories)
    if isinstance(spec, PiecewiseLinSpacedGrid | PiecewiseLogSpacedGrid) and type(
        spec
    ) in (PiecewiseLinSpacedGrid, PiecewiseLogSpacedGrid):
        count = spec.n_points
        if count > np.iinfo(np.int32).max:
            raise ExecutionPlanningError(
                "Admitted piecewise grid extent exceeds the original int32 axis."
            )
        return count
    if isinstance(spec, LinSpacedGrid | LogSpacedGrid | IrregSpacedGrid) and type(
        spec
    ) in (LinSpacedGrid, LogSpacedGrid, IrregSpacedGrid):
        return spec.n_points
    if isinstance(spec, _ContinuousStochasticProcess):
        # Process dimensions are plain declaration metadata; .params is not.
        return int(spec.n_points)
    raise ExecutionPlanningError(
        f"Cold dated grid {type(spec).__qualname__} has no admitted original "
        "construction route."
    )


def _grid_linspace(*, start: jax.Array, stop: jax.Array, n_points: int) -> jax.Array:
    """Original single linspace stage with the same represented endpoints."""
    return jnp.linspace(start, stop, n_points)


def _grid_log(*, value: jax.Array) -> jax.Array:
    """Original separately rounded logarithm stage."""
    return jnp.log(value)


def _grid_logspace(*, start: jax.Array, stop: jax.Array, n_points: int) -> jax.Array:
    """Original logspace call, without absorbing its eager logarithms or scatters."""
    return jnp.logspace(start, stop, n_points, base=jnp.e)


def _grid_set_endpoint(*, grid: jax.Array, value: jax.Array, index: int) -> jax.Array:
    """Original separate endpoint update."""
    return grid.at[index].set(value)


def _grid_index(*, array: jax.Array, index: int) -> jax.Array:
    """Original piecewise scalar indexing operation."""
    return array[index]


def _grid_concatenate(*, segments: tuple[jax.Array, ...]) -> jax.Array:
    """Original piecewise concatenation."""
    return jnp.concatenate(segments)


def _grid_placeholder(*, n_points: int) -> jax.Array:
    """Original NaN support placeholder; it is not a resolved support."""
    return jnp.full(n_points, jnp.nan)


def _uniform_points[O: DatedGenerationMaterializer](
    *,
    owner: O,
    start: jax.Array,
    stop: jax.Array,
    n_points: int,
    logarithmic: bool,
) -> tuple[jax.Array, O]:
    if not logarithmic:
        return owner.with_produced(
            function=partial(_grid_linspace, n_points=n_points),
            arguments=frozendict({"start": start, "stop": stop}),
        )
    start_linear, owner = owner.with_produced(
        function=_grid_log, arguments=frozendict({"value": start})
    )
    stop_linear, owner = owner.with_produced(
        function=_grid_log, arguments=frozendict({"value": stop})
    )
    grid, owner = owner.with_produced(
        function=partial(_grid_logspace, n_points=n_points),
        arguments=frozendict({"start": start_linear, "stop": stop_linear}),
    )
    grid, owner = owner.with_produced(
        function=partial(_grid_set_endpoint, index=0),
        arguments=frozendict({"grid": grid, "value": start}),
    )
    return owner.with_produced(
        function=partial(_grid_set_endpoint, index=-1),
        arguments=frozendict({"grid": grid, "value": stop}),
    )


def materialize_original_grid[O: DatedGenerationMaterializer](
    *, owner: O, spec: Grid, placeholder: bool
) -> tuple[Float1D | Int1D, O]:
    """Run only original built-in factories after their source roots are retained.

    Each factory is admitted against the owner holding the stages before it; the
    owner comes back holding every stage.

    Continuous process supports use the owner's existing process resolver, not
    this module. Custom Grid factories remain unsupported before invocation.
    """
    count = admitted_grid_extent(spec=spec)
    if type(spec) is DiscreteGrid:
        return owner.with_written(
            value=np.asarray(spec.codes, dtype=np.int32),
            dtype=np.dtype(np.int32),
            name="dated_grid_codes",
        )
    if type(spec) is IrregSpacedGrid:
        if spec.pass_points_at_runtime:
            if not placeholder:
                # Preserve its original diagnostic without a numerical allocation.
                return spec.to_jax(), owner
            return owner.with_produced(
                function=partial(_grid_placeholder, n_points=count),
                arguments=frozendict({}),
            )
        points = spec.to_jax()
        return owner.with_written(
            value=points, dtype=points.dtype, name="dated_grid_points"
        )
    if isinstance(spec, LinSpacedGrid | LogSpacedGrid) and type(spec) in (
        LinSpacedGrid,
        LogSpacedGrid,
    ):
        return _uniform_points(
            owner=owner,
            start=spec._start,  # noqa: SLF001 - the bound canonical operand
            stop=spec._stop,  # noqa: SLF001 - the bound canonical operand
            n_points=count,
            logarithmic=type(spec) is LogSpacedGrid,
        )
    if isinstance(spec, PiecewiseLinSpacedGrid | PiecewiseLogSpacedGrid) and type(
        spec
    ) in (PiecewiseLinSpacedGrid, PiecewiseLogSpacedGrid):
        segments = []
        for index, n in enumerate(spec.points_per_segment):
            start, owner = owner.with_produced(
                function=partial(_grid_index, index=index),
                arguments=frozendict({"array": spec._segment_starts}),  # noqa: SLF001 - original stored geometry
            )
            stop, owner = owner.with_produced(
                function=partial(_grid_index, index=index),
                arguments=frozendict({"array": spec._segment_stops}),  # noqa: SLF001 - original stored geometry
            )
            segment, owner = _uniform_points(
                owner=owner,
                start=start,
                stop=stop,
                n_points=n,
                logarithmic=type(spec) is PiecewiseLogSpacedGrid,
            )
            segments.append(segment)
        return owner.with_produced(
            function=_grid_concatenate,
            arguments=frozendict({"segments": tuple(segments)}),
        )
    raise ExecutionPlanningError(
        "Continuous processes require the existing admitted process support owner."
    )
