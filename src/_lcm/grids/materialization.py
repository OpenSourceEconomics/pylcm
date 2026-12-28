"""Original grid construction stages admitted by the existing entry owner.

Declarations already exist when this boundary is entered, and hold their nodes on
the host. This module only places them on the device through the owner.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.grids import Grid
from _lcm.grids.continuous import UniformContinuousGrid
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


def _grid_placeholder(*, n_points: int) -> jax.Array:
    """Original NaN support placeholder; it is not a resolved support."""
    return jnp.full(n_points, jnp.nan)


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
    if isinstance(
        spec, UniformContinuousGrid | PiecewiseLinSpacedGrid | PiecewiseLogSpacedGrid
    ):
        nodes = spec._nodes  # noqa: SLF001 - the host nodes `to_jax` places
        return owner.with_written(
            value=nodes, dtype=nodes.dtype, name="dated_grid_points"
        )
    raise ExecutionPlanningError(
        "Continuous processes require the existing admitted process support owner."
    )
