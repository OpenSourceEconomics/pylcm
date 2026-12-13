"""Engine simulation dataclasses keep their mapping fields as read-only views."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.execution.workspace_planning import compiler_memory_reservation
from _lcm.simulation.diagnostic_operations import DiagnosticBinding
from _lcm.simulation.forward_program_profiles import AbstractSimulationProfile
from _lcm.simulation.program_types import SimulationBuildContext
from _lcm.typing import PytreeValue, ShapeDtypePytree

type _EngineTree = frozendict[str, PytreeValue | ShapeDtypePytree]


def _increment(*, source: jax.Array) -> jax.Array:
    return source + 1


def _compiled() -> jax.stages.Compiled:
    source = jax.device_put(np.arange(4, dtype=np.int32), jax.devices()[0])
    return jax.jit(_increment).lower(source=source).compile()


def _abstract_profile() -> AbstractSimulationProfile:
    compiled = _compiled()
    return AbstractSimulationProfile(
        executable=compiled,
        arguments=frozendict({"source": jax.ShapeDtypeStruct((4,), jnp.int32)}),
        memory=compiler_memory_reservation(compiled=compiled, widths=frozendict({})),
    )


def _build_context() -> SimulationBuildContext:
    return SimulationBuildContext(
        state_action_space=None,
        next_regime_to_V_arr=frozendict({}),
        next_regime_to_continuation=frozendict({}),
        flat_params=frozendict({}),
        period=0,
        ages=None,
        call_arguments=frozendict({"state": jnp.zeros(4)}),
    )


_TREE_FIELDS: dict[str, Callable[[], _EngineTree]] = {
    "diagnostic.arguments": lambda: (
        DiagnosticBinding(
            function=_increment,
            arguments=frozendict({"source": jax.ShapeDtypeStruct((4,), jnp.int32)}),
            agent_arg_names=("source",),
        ).arguments
    ),
    "abstract_profile.arguments": lambda: _abstract_profile().arguments,
    "build_context.call_arguments": lambda: _build_context().call_arguments,
}


@pytest.mark.parametrize(
    "read", [pytest.param(read, id=name) for name, read in _TREE_FIELDS.items()]
)
def test_engine_tree_field_round_trips_through_jax_tree_utilities(
    read: Callable[[], _EngineTree],
) -> None:
    """A mapping field that reaches JAX tree utilities rebuilds as the same view."""
    field = read()
    leaves, treedef = jax.tree_util.tree_flatten(field)

    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)

    assert type(field) is type(rebuilt) is frozendict
    assert rebuilt.keys() == field.keys()
    assert all(rebuilt[name] is field[name] for name in field)
