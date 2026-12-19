"""Own admitted Cartesian action products through preflight and serial diagnostics."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import jax

from _lcm.simulation.memory import SimulationMemory
from _lcm.typing import ArrayTree
from lcm.typing import ActionName, FloatND, IntND


@dataclass(frozen=True, kw_only=True)
class PreflightActionGrids:
    """Reuse exact action products while retaining their coordinates and outputs.

    A value: `resolve` returns the next grids, which the caller rebinds. The
    caller releases the products by dropping the value and the memory that
    holds them.
    """

    build: Callable[..., frozendict[ActionName, FloatND | IntND]]
    """Module-level numerical producer using the declared Cartesian order."""
    bindings: frozendict[
        tuple[tuple[ActionName, ...], tuple[tuple[int, jax.sharding.Sharding], ...]],
        tuple[
            frozendict[ActionName, FloatND | IntND],
            frozendict[ActionName, FloatND | IntND],
        ],
    ] = frozendict()
    """Exact identity/layout keys with input owners and admitted output owners."""

    def resolve(
        self,
        *,
        action_names: tuple[ActionName, ...],
        grids: frozendict[ActionName, FloatND | IntND],
        retained_arrays: ArrayTree,
        memory: SimulationMemory | None,
    ) -> tuple[
        frozendict[ActionName, FloatND | IntND],
        PreflightActionGrids,
        SimulationMemory | None,
    ]:
        """Admit each distinct Cartesian product once within the validation call.

        Returns:
            The flat action product, the next grids and the next memory.

        """
        if memory is None:
            return self.build(action_names=action_names, grids=grids), self, None
        memory = memory.with_derived(tree=retained_arrays)
        if len(action_names) == 1:
            return self.build(action_names=action_names, grids=grids), self, memory
        key = (
            action_names,
            tuple((id(grids[name]), grids[name].sharding) for name in action_names),
        )
        if key in self.bindings:
            return self.bindings[key][1], self, memory
        flat, memory = memory.run(
            function=self.build,
            arguments=frozendict({"grids": grids}),
            static_arguments=frozendict({"action_names": action_names}),
        )
        memory = memory.with_published(tree=(grids, flat))
        return (
            flat,
            replace(self, bindings=self.bindings | {key: (grids, flat)}),
            memory,
        )
