"""Metadata-only inventory of actual compiled stages and future payload owners.

Future logical slots cannot establish physical aliases. Each declared occurrence
is therefore charged independently; concrete entry residency remains a separate
interval union. Argument-placement reservations deliberately overlap compiler
input bytes and retained originals. This is a conservative admission bound.
"""

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import jax

from _lcm.execution.core_program import CoreArguments
from _lcm.execution.workspace_planning import CompilerMemoryReservation
from _lcm.simulation.chunk_planning import SimulationStageProfile, StageBudget
from _lcm.simulation.host_operations import StaticArgument
from _lcm.simulation.operand_placement import agent_operand_sharding
from _lcm.simulation.runtime import SimulationRuntime
from _lcm.simulation.value_placement import simulation_value_sharding
from _lcm.typing import ArgumentTree, PytreeValue, ShapeDtypePytree
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import ReferenceName


# keyword-only-exempt: library-callback=jax.tree.map
def _abstract_leaf(
    leaf: jax.Array | jax.ShapeDtypeStruct, *, sharding: jax.sharding.Sharding
) -> jax.ShapeDtypeStruct:
    """Copy one leaf's shape/dtype metadata onto the required ordered layout.

    Module-level so the beartype claw decorates it once at import instead of on
    every `abstract_tree` call; see `_lcm/utils/functools.py` for why a nested
    `def` here would be re-wrapped and memoized per call.
    """
    if not isinstance(leaf, jax.Array | jax.ShapeDtypeStruct):
        raise ExecutionPlanningError("Chunk profiles need canonical array metadata.")
    return jax.ShapeDtypeStruct(
        leaf.shape, leaf.dtype, weak_type=leaf.weak_type, sharding=sharding
    )


def abstract_tree(
    *, tree: ArgumentTree, sharding: jax.sharding.Sharding
) -> ShapeDtypePytree:
    """Copy only shape/dtype metadata onto the required ordered layout."""
    return jax.tree.map(partial(_abstract_leaf, sharding=sharding), tree)


def payload_bytes(*, tree: ShapeDtypePytree) -> frozendict[jax.Device, int]:
    """Size declared shard payloads, including extended PRNG-key dtypes."""
    result: dict[jax.Device, int] = {}
    for leaf in jax.tree.leaves(tree):
        if not isinstance(leaf, jax.ShapeDtypeStruct) or leaf.sharding is None:
            raise ExecutionPlanningError(
                "A future payload requires placed abstract metadata."
            )
        # Extended key dtypes already expose the complete raw-key item size.
        # Reading it avoids retracing key_data for every declared owner slot.
        item_bytes = leaf.dtype.itemsize
        per_device = math.prod(leaf.sharding.shard_shape(leaf.shape)) * item_bytes
        for device in leaf.sharding.device_set:
            result[device] = result.get(device, 0) + per_device
    return frozendict(result)


def add_bytes(
    *, target: frozendict[jax.Device, int], source: frozendict[jax.Device, int]
) -> frozendict[jax.Device, int]:
    """Sum distinct declared storage slots per actual backend device."""
    return target | {
        device: target.get(device, 0) + count for device, count in source.items()
    }


def maximum_bytes(
    *, target: frozendict[jax.Device, int], source: frozendict[jax.Device, int]
) -> frozendict[jax.Device, int]:
    """Combine phases that cannot execute concurrently."""
    return target | {
        device: max(target.get(device, 0), count) for device, count in source.items()
    }


@dataclass(frozen=True, kw_only=True)
class ChunkProfileInventory:
    """Compile actual pure operations while accumulating only future metadata.

    A value: `operation`, `compiled`, `close_unit` and `with_published` return the
    next inventory and leave this one as it was. The profiling walk is its one
    owner and rebinds a local.
    """

    runtime: SimulationRuntime
    unit: frozendict[jax.Device, int] = frozendict()
    maximum_unit: frozendict[jax.Device, int] = frozendict()
    stages: tuple[SimulationStageProfile, ...] = ()
    """The stages profiled so far, in call order."""
    stage_budget: StageBudget | None = None
    """Bytes one stage may reserve; the walk stops at the first stage above them."""

    def operation(
        self,
        *,
        function: Callable[..., PytreeValue],
        arguments: CoreArguments,
        agent_arg_names: tuple[ReferenceName, ...] = (),
        static_arguments: frozendict[str, StaticArgument] = frozendict({}),
        agent_outputs: bool = False,
        devices: tuple[jax.Device, ...] | None = None,
    ) -> tuple[ShapeDtypePytree, ChunkProfileInventory]:
        """Use the same argument placement, compiler and numerical body as dispatch."""
        devices = self.runtime.agent_devices if devices is None else devices
        agent = agent_operand_sharding(devices=devices)
        shared = simulation_value_sharding(stored_sharding=agent, devices=devices)
        placed = frozendict(
            {
                name: abstract_tree(
                    tree=value, sharding=agent if name in agent_arg_names else shared
                )
                for name, value in arguments.items()
            }
        )
        compiled = self.runtime.operations.prepare_abstract(
            function=function,
            arguments=placed,
            agent_arg_names=agent_arg_names,
            static_arguments=static_arguments,
            agent_outputs=agent_outputs,
            devices=devices,
        )
        return self.compiled(
            name=getattr(function, "__name__", type(function).__qualname__),
            executable=compiled.executable,
            memory=compiled.memory,
            arguments=placed,
            devices=devices,
        )

    def compiled(
        self,
        *,
        name: str,
        executable: jax.stages.Compiled,
        memory: CompilerMemoryReservation,
        arguments: frozendict[ReferenceName, ShapeDtypePytree],
        devices: tuple[jax.Device, ...] | None = None,
    ) -> tuple[ShapeDtypePytree, ChunkProfileInventory]:
        """Adopt the caller's already-read compiler report; never reread it here.

        Raises:
            StageOverBudgetError: The stage alone exceeds the inventory's budget.

        """
        devices = self.runtime.agent_devices if devices is None else devices
        stage = SimulationStageProfile(
            name=name, executable=executable, memory=memory, devices=devices
        )
        if self.stage_budget is not None:
            self.stage_budget.require(name=name, memory=memory, devices=devices)
        # An operation may copy every argument and keep every returned leaf alive
        # through the unit. DCE and abstract pointer equality cannot erase owners.
        unit = add_bytes(target=self.unit, source=payload_bytes(tree=arguments))
        outputs = payload_bytes(tree=executable.out_info)
        return executable.out_info, dataclasses.replace(
            self,
            stages=(*self.stages, stage),
            unit=add_bytes(target=unit, source=outputs),
        )

    def admission(self) -> Callable[..., None] | None:
        """Return the check a compilation wave runs on each program it compiles."""
        if self.stage_budget is None:
            return None
        return partial(self.stage_budget.require, devices=self.runtime.agent_devices)

    def close_unit(self) -> ChunkProfileInventory:
        """Bound sequential units by their largest temporary inventory."""
        return dataclasses.replace(
            self,
            maximum_unit=maximum_bytes(target=self.maximum_unit, source=self.unit),
            unit=frozendict(),
        )

    def with_published(
        self, *, published: frozendict[jax.Device, int]
    ) -> ChunkProfileInventory:
        """Charge published records that outlive every sequential unit."""
        return dataclasses.replace(
            self, maximum_unit=add_bytes(target=self.maximum_unit, source=published)
        )
