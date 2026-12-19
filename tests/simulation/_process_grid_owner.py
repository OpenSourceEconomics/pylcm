"""A test-side owner of one call's process supports.

`SimulationProcessGrids` is a value: admitting a support returns the next one. The
entry owner rebinds it; this owner does the same for tests that admit supports
directly, so a test reads `owner(...)` as "admit, then read".
"""

from functools import partial

import jax

from _lcm.processes.base import _ContinuousStochasticProcess
from _lcm.simulation.host_operations import ProfiledSimulationOperations
from _lcm.simulation.process_grids import SimulationProcessGrids
from _lcm.simulation.residency import measure_buffer_footprint
from _lcm.typing import FootprintTree
from lcm.typing import Float1D, ScalarFloat


class ProcessGridOwner:
    """Hold the current supports and the caller's buffers they are admitted against."""

    def __init__(
        self,
        *,
        live: FootprintTree,
        devices: tuple[jax.Device, ...],
        budget_bytes: int,
        operations: ProfiledSimulationOperations,
    ) -> None:
        self.supports = SimulationProcessGrids(
            devices=devices, budget_bytes=budget_bytes, operations=operations
        )
        self._live = live

    def __call__(
        self,
        *,
        spec: _ContinuousStochasticProcess,
        parameters: frozendict[str, ScalarFloat],
        required: jax.sharding.Sharding,
    ) -> Float1D:
        """Admit the support, keep the next value and read the support from it."""
        self.supports = self.supports.with_support(
            spec=spec,
            parameters=parameters,
            required=required,
            live_footprint=partial(measure_buffer_footprint, tree=self._live),
        )
        return self.supports(spec=spec, parameters=parameters, required=required)

    def seal(self) -> None:
        """Keep the sealed value."""
        self.supports = self.supports.with_seal()
