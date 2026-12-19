"""Exact chunk-entry and publication operations with explicit admission.

Population slicing stays on its actual selected source devices. Only the narrow
result later moves to the agent layout, so a slice never first replicates the
whole population onto the agent mesh. Dynamic positions share code by width.
"""

from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.simulation.memory import SimulationMemory, run_simulation_operation
from lcm.exceptions import ExecutionPlanningError


def slice_population(
    *, array: jax.Array, start: int, width: int, memory: SimulationMemory | None
) -> tuple[jax.Array, SimulationMemory | None]:
    """Admit one exact valid agent window before its output is allocated."""
    if (
        type(start) is not int
        or type(width) is not int
        or start < 0
        or width <= 0
        or start + width > array.shape[0]
    ):
        raise ExecutionPlanningError("A population window must lie inside its source.")
    if start == 0 and width == array.shape[0]:
        return array, memory
    if memory is None:
        return array[start : start + width], None
    devices = tuple(
        device for device in memory.devices if device in array.sharding.device_set
    )
    if set(devices) != array.sharding.device_set:
        raise ExecutionPlanningError(
            "A population slice has an unbudgeted source device."
        )
    result = cast(
        "jax.Array",
        memory.operations.dispatch(
            function=_slice_population,
            arguments=frozendict({"array": array, "start": np.int32(start)}),
            static_arguments=frozendict({"width": width}),
            agent_arg_names=("array",) if len(devices) > 1 else (),
            agent_outputs=len(devices) > 1,
            devices=devices,
            live_footprint=memory.budget_snapshot,
            budget_devices=memory.devices,
            budget_bytes=memory.budget_bytes,
        ),
    )
    return result, memory.with_held(tree=result)


def take_population(
    *, array: jax.Array, rows: np.ndarray, memory: SimulationMemory | None
) -> tuple[jax.Array, SimulationMemory | None]:
    """Admit one grouped chunk's gather of original rows before it is allocated."""
    if (
        rows.ndim != 1
        or not rows.size
        or rows.min() < 0
        or rows.max() >= array.shape[0]
    ):
        raise ExecutionPlanningError("Grouped population rows must lie inside it.")
    if memory is None:
        return _take_population(array=array, rows=rows), None
    devices = tuple(
        device for device in memory.devices if device in array.sharding.device_set
    )
    if set(devices) != array.sharding.device_set:
        raise ExecutionPlanningError(
            "A population gather has an unbudgeted source device."
        )
    result = cast(
        "jax.Array",
        memory.operations.dispatch(
            function=_take_population,
            arguments=frozendict({"array": array, "rows": rows}),
            agent_arg_names=("array",) if len(devices) > 1 else (),
            agent_outputs=len(devices) > 1,
            devices=devices,
            live_footprint=memory.budget_snapshot,
            budget_devices=memory.devices,
            budget_bytes=memory.budget_bytes,
        ),
    )
    return result, memory.with_held(tree=result)


def _take_population(*, array: jax.Array, rows: jax.Array | np.ndarray) -> jax.Array:
    """Gather original rows in chunk order, with one compilation per width."""
    return jnp.take(array, rows, axis=0)


def _slice_population(*, array: jax.Array, start: jax.Array, width: int) -> jax.Array:
    """Use a dynamic start without changing the caller's validated slice range."""
    return jax.lax.dynamic_slice_in_dim(array, start, width, axis=0)


def period_age(
    *, values: jax.Array, period: int, memory: SimulationMemory | None
) -> tuple[jax.Array, SimulationMemory | None]:
    """Extract an exact grid age inside the profiled body, before scalar upload."""
    if type(period) is not int or not 0 <= period < values.shape[0]:
        raise ExecutionPlanningError("A simulation period must index its age grid.")
    if memory is None:
        return values[period], None
    return memory.run(
        function=_period_age,
        arguments=frozendict({"values": values, "period": np.int32(period)}),
    )


def _period_age(*, values: jax.Array, period: jax.Array) -> jax.Array:
    """Read the original age grid, with one compilation shared by all periods."""
    return jax.lax.dynamic_index_in_dim(values, period, axis=0, keepdims=False)


def regime_mask(
    *, regime_ids: jax.Array, regime_id: jax.Array, memory: SimulationMemory | None
) -> tuple[jax.Array, SimulationMemory | None]:
    """Publish the original exact categorical membership predicate."""
    return run_simulation_operation(
        memory=memory,
        function=_regime_mask,
        arguments=frozendict({"regime_ids": regime_ids, "regime_id": regime_id}),
        agent_arg_names=("regime_ids",),
        agent_outputs=True,
    )


def _regime_mask(*, regime_ids: jax.Array, regime_id: jax.Array) -> jax.Array:
    """Preserve membership equality without a concrete host-side temporary."""
    return jnp.asarray(regime_id == regime_ids)


def broadcast_collective(
    *,
    indices: jax.Array,
    value: jax.Array,
    n_agents: int,
    memory: SimulationMemory | None,
) -> tuple[tuple[jax.Array, jax.Array], SimulationMemory | None]:
    """Add the agent axis to stateless singleton or collective outputs."""
    return run_simulation_operation(
        memory=memory,
        function=_broadcast_collective,
        arguments=frozendict({"indices": indices, "value": value}),
        static_arguments=frozendict({"n_agents": n_agents}),
        agent_outputs=True,
    )


def _broadcast_collective(
    *, indices: jax.Array, value: jax.Array, n_agents: int
) -> tuple[jax.Array, jax.Array]:
    """Keep the original index and member-axis broadcast expressions."""
    return (
        jnp.broadcast_to(jnp.asarray(indices), (n_agents,)),
        jnp.broadcast_to(value[None, ...], (n_agents, *value.shape)),
    )


def broadcast_value(
    *, value: jax.Array, n_agents: int, memory: SimulationMemory | None
) -> tuple[jax.Array, SimulationMemory | None]:
    """Give a scalar terminal value the published agent extent."""
    return run_simulation_operation(
        memory=memory,
        function=_broadcast_value,
        arguments=frozendict({"value": value}),
        static_arguments=frozendict({"n_agents": n_agents}),
        agent_outputs=True,
    )


def _broadcast_value(*, value: jax.Array, n_agents: int) -> jax.Array:
    """Preserve the scalar value exactly, including its signed zero and NaN."""
    return jnp.broadcast_to(value, (n_agents,))


def empty_fallback(
    *, mask: jax.Array, memory: SimulationMemory | None
) -> tuple[jax.Array, SimulationMemory | None]:
    """Allocate the original all-false fallback publication inside admission."""
    return run_simulation_operation(
        memory=memory,
        function=_empty_fallback,
        arguments=frozendict({"mask": mask}),
        agent_arg_names=("mask",),
        agent_outputs=True,
    )


def _empty_fallback(*, mask: jax.Array) -> jax.Array:
    """Use the same shape and Boolean dtype as the existing publication."""
    return jnp.zeros_like(mask, dtype=bool)
