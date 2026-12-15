"""Own admitted Cartesian action products through preflight and serial diagnostics."""

from collections.abc import Callable
from dataclasses import dataclass, field

import jax

from _lcm.simulation.memory import SimulationMemory
from _lcm.typing import ArrayTree
from lcm.typing import ActionName, FloatND, IntND


@dataclass(kw_only=True)
class PreflightActionGrids:
    """Reuse exact action products while retaining their coordinates and outputs."""

    memory: SimulationMemory | None
    """Current preflight accounting and pure-operation compiler owner."""
    build: Callable[..., frozendict[ActionName, FloatND | IntND]]
    """Module-level numerical producer using the declared Cartesian order."""
    bindings: dict[  # noqa: IMM001 - cache: admitted products of one validation call, cleared by close
        tuple[tuple[ActionName, ...], tuple[tuple[int, jax.sharding.Sharding], ...]],
        tuple[
            frozendict[ActionName, FloatND | IntND],
            frozendict[ActionName, FloatND | IntND],
        ],
    ] = field(default_factory=dict)  # noqa: IMM003 - cache: admitted products of one validation call, cleared by close
    """Exact identity/layout keys with input owners and admitted output owners."""

    def resolve(
        self,
        *,
        action_names: tuple[ActionName, ...],
        grids: frozendict[ActionName, FloatND | IntND],
        retained_arrays: ArrayTree,
    ) -> frozendict[ActionName, FloatND | IntND]:
        """Admit each distinct Cartesian product once within the validation call."""
        if self.memory is None:
            return self.build(action_names=action_names, grids=grids)
        self.memory.set_derived(retained_arrays)
        if len(action_names) == 1:
            return self.build(action_names=action_names, grids=grids)
        key = (
            action_names,
            tuple((id(grids[name]), grids[name].sharding) for name in action_names),
        )
        if key not in self.bindings:
            flat = self.memory.run(
                function=self.build,
                arguments=frozendict({"grids": grids}),
                static_arguments=frozendict({"action_names": action_names}),
            )
            self.bindings[key] = (grids, flat)
            self.memory.publish(tree=(grids, flat))
        return self.bindings[key][1]

    def close(self) -> None:
        """Release products after every validation exit, including exceptions."""
        self.bindings.clear()
        if self.memory is not None:
            self.memory.close_unit()
            self.memory.replace_outputs(tree=())
