"""Keep one regime unit's budget context outside the persistent runtime cache."""

import dataclasses
from collections.abc import Callable

import jax

from _lcm.execution.core_program import CoreProgram
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    measure_buffer_footprint,
    union_buffer_footprints,
)
from _lcm.simulation.runtime import SimulationDispatchContext, SimulationRuntime
from _lcm.typing import PytreeValue, ShapeDtypePytree
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import ReferenceName


@dataclasses.dataclass(kw_only=True, eq=False)
class SimulationUnitExecutor:
    """Own raw program outputs while one regime unit consumes and publishes them.

    A host merge may replace a raw program output before the next program runs.
    Keep its actual owner beside its footprint until the whole-unit commit, then
    explicitly close this wrapper. The caller separately retains published and
    merged results. It never stores the wrapper in a persisted regime bundle.
    The callback drains represented transfers before measuring live buffers.
    No arrays, metadata or callback enter the shared executable cache.
    """

    runtime: SimulationRuntime
    live_footprint: Callable[[], DeviceBufferFootprint]
    budget_devices: tuple[jax.Device, ...]
    axis_widths: frozendict[str, int] = dataclasses.field(
        default_factory=lambda: frozendict({})
    )
    on_output: Callable[[PytreeValue], None] | None = None
    _outputs: list[DeviceBufferFootprint] = dataclasses.field(  # noqa: IMM001 - ledger: the unit's outputs, appended per operation and cleared at the whole-unit commit
        default_factory=list,  # noqa: IMM003 - ledger: the unit's outputs, appended per operation and cleared at the whole-unit commit
        init=False,
        repr=False,
    )
    _owned_outputs: list[PytreeValue] = dataclasses.field(  # noqa: IMM001 - ledger: the unit's outputs, appended per operation and cleared at the whole-unit commit
        default_factory=list,  # noqa: IMM003 - ledger: the unit's outputs, appended per operation and cleared at the whole-unit commit
        init=False,
        repr=False,
    )
    _closed: bool = dataclasses.field(default=False, init=False, repr=False)
    _union: tuple[DeviceBufferFootprint, int, DeviceBufferFootprint] | None = (
        dataclasses.field(default=None, init=False, repr=False)
    )
    """Last merged answer, with the caller footprint and count that produced it."""

    def _live(self) -> DeviceBufferFootprint:
        """Merge this unit's published outputs into the caller's current inventory.

        The caller returns the identical footprint object while its ownership epoch
        is unchanged, so an unchanged unit re-merges nothing. Metadata only; the
        actual outputs stay owned by `_owned_outputs` until the whole-unit commit.
        """
        if self._closed:
            raise ExecutionPlanningError("This simulation unit is closed.")
        caller = self.live_footprint()
        cached = self._union
        if (
            cached is not None
            and cached[0] is caller
            and cached[1] == len(self._outputs)
        ):
            return cached[2]
        merged = union_buffer_footprints(footprints=(caller, *self._outputs))
        self._union = (caller, len(self._outputs), merged)
        return merged

    def dispatch(
        self,
        *,
        program: CoreProgram,
        arguments: frozendict[ReferenceName, PytreeValue | ShapeDtypePytree],
        period: int,
        n_agents: int,
    ) -> PytreeValue:
        """Budget each dispatch afresh and finish its workspace before the next one."""
        if self._closed:
            raise ExecutionPlanningError("This simulation unit is closed.")
        budgeted = self.runtime.execution.device_memory_bytes is not None
        result = self.runtime.dispatch(
            program=program,
            arguments=arguments,
            period=period,
            n_agents=n_agents,
            residency=(
                SimulationDispatchContext(
                    live_footprint=self._live,
                    budget_devices=self.budget_devices,
                    axis_widths=self.axis_widths,
                )
                if budgeted
                else None
            ),
        )
        if budgeted:
            jax.block_until_ready(result)
            self._owned_outputs.append(result)
            self._outputs.append(measure_buffer_footprint(tree=result))
            if self.on_output is not None:
                self.on_output(result)
        return result

    def close(self) -> None:
        """End intermediate ownership after the caller's whole-unit commit barrier."""
        self._outputs.clear()
        self._owned_outputs.clear()
        self._union = None
        self._closed = True
