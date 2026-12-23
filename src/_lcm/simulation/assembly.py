"""Profile final result assembly on its actual compute or offload device.

CPU assembly after GPU offload uses host RAM outside the selected GPU ceiling.
That narrow boundary still compiles the exact body and retains its real profile;
it does not extend to ordinary operand uploads or value transfers. CPU execution
charges assembly against its selected CPU device as every other operation does.
"""

from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.simulation.host_operations import StaticArgument, _abstract_operand
from _lcm.simulation.memory import SimulationMemory
from _lcm.typing import HostArray
from lcm.typing import ReferenceName, ValueND


def concatenate_arrays(
    *, arrays: tuple[jax.Array, ...], memory: SimulationMemory | None = None
) -> tuple[jax.Array, SimulationMemory | None]:
    """Concatenate one field, retaining earlier fields until assembly finishes."""
    if memory is None:
        return _concatenate_arrays(arrays=arrays), None
    return _run_assembly(
        memory=memory,
        arguments=frozendict({"arrays": arrays}),
        static_arguments=frozendict({}),
    )


def slice_array(
    *,
    array: jax.Array,
    start: int,
    stop: int,
    memory: SimulationMemory | None = None,
) -> tuple[jax.Array, SimulationMemory | None]:
    """Slice a published field without admitting a same-extent identity as a copy."""
    if start == 0 and stop == array.shape[0]:
        return array, memory
    if memory is None:
        return _slice_array(array=array, start=start, stop=stop), None
    return _run_assembly(
        memory=memory,
        arguments=frozendict({"array": array}),
        static_arguments=frozendict({"start": start, "stop": stop}),
    )


def take_rows(
    *, array: jax.Array, rows: np.ndarray, memory: SimulationMemory | None = None
) -> tuple[jax.Array, SimulationMemory | None]:
    """Gather a published field's rows, such as grouped outputs in original order."""
    if memory is None:
        return _take_rows(array=array, rows=rows), None
    return _run_assembly(
        memory=memory,
        arguments=frozendict({"array": array, "rows": rows}),
        static_arguments=frozendict({}),
        function=_take_rows,
    )


def _run_assembly(
    *,
    memory: SimulationMemory,
    arguments: frozendict[ReferenceName, ValueND | HostArray | tuple[ValueND, ...]],
    static_arguments: frozendict[str, StaticArgument],
    function: Callable[..., jax.Array] | None = None,
) -> tuple[jax.Array, SimulationMemory]:
    """Apply the CPU-host exclusion only to the final assembly bodies here.

    Every operand but the gathered `rows` carries the agent axis.
    """
    if function is None:
        function = _slice_array if "array" in arguments else _concatenate_arrays
    agent_arg_names = tuple(name for name in ("array", "arrays") if name in arguments)
    leaves = jax.tree.leaves({name: arguments[name] for name in agent_arg_names})
    devices = set().union(*(leaf.devices() for leaf in leaves))
    host_assembly = len(devices) == 1 and all(
        device.platform == "cpu" for device in devices
    )
    if host_assembly:
        (host_device,) = devices
        executing: tuple[jax.Device, ...] = (host_device,)
    else:
        executing = memory.agent_devices
    if (
        host_assembly
        and not devices.intersection(memory.devices)
        and all(device.platform == "gpu" for device in memory.devices)
    ):
        # These buffers have already completed the admitted GPU->CPU transfer.
        # Profile CPU assembly without pretending a GPU limit bounds host RAM.
        # The gathered `rows` are a NumPy array and join the buffers on that device.
        arguments = jax.tree.map(
            lambda leaf: (
                leaf
                if isinstance(leaf, jax.Array)
                else jax.device_put(leaf, host_device)
            ),
            arguments,
        )
        profile = memory.operations.prepare_abstract(
            function=function,
            arguments=jax.tree.map(_abstract_operand, arguments),
            agent_arg_names=agent_arg_names,
            static_arguments=static_arguments,
            devices=executing,
        )
        result = profile.executable(**arguments)
        jax.block_until_ready(result)
    else:
        result = memory.operations.dispatch(
            function=function,
            arguments=arguments,
            agent_arg_names=agent_arg_names,
            static_arguments=static_arguments,
            devices=executing,
            budget_devices=memory.devices,
            budget_bytes=memory.budget_bytes,
            live_footprint=memory.snapshot,
        )
    return cast("jax.Array", result), memory.with_held(tree=result)


def _concatenate_arrays(*, arrays: tuple[jax.Array, ...]) -> jax.Array:
    """The original concatenate along the global agent axis."""
    return jnp.concatenate(arrays)


def _slice_array(*, array: jax.Array, start: int, stop: int) -> jax.Array:
    """The original contiguous agent slice with immutable bounds."""
    return array[start:stop]


def _take_rows(*, array: jax.Array, rows: jax.Array | np.ndarray) -> jax.Array:
    """Gather agent rows, copying each row's bytes unchanged."""
    return jnp.take(array, rows, axis=0)
