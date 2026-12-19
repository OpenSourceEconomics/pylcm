"""Shared simulation operands follow the actual agent devices in both modes.

Run this module alone so its four-device CPU topology precedes initialization.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Never

import jax
import jax._src.core
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.execution.core_program import (
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    ValueRead,
)
from _lcm.execution.execution_plan import ResolvedExecution
from _lcm.execution.value_transfer import (
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueConsumerAddress,
    ValueInputChannel,
)
from _lcm.simulation.operand_placement import (
    _operand_leaves,
    place_simulation_arguments,
)
from _lcm.simulation.policy_programs import ReplayPayload
from _lcm.simulation.program_types import agent_axis
from _lcm.simulation.programs import _AgentTiled, _ArgumentsBoundAtDispatch
from _lcm.simulation.residency import measure_buffer_footprint
from _lcm.simulation.runtime import SimulationRuntime, _materialize_abstract
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import StateName
from tests.conftest import assert_agrees_to_ulp

try:
    jax.config.update("jax_num_cpu_devices", 4)
    jax.config.update("jax_platform_name", "cpu")
    _TOPOLOGY_AVAILABLE = True
except RuntimeError:
    _TOPOLOGY_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not _TOPOLOGY_AVAILABLE, reason="Requires a fresh four-CPU-device process"
)


def _agent_with_shared_operands(
    *,
    state: jax.Array,
    action_grid: jax.Array,
    params: Mapping[str, jax.Array],
    age: jax.Array,
    period: jax.Array,
    reference: Mapping[str, jax.Array],
) -> jax.Array:
    """Use the full shared arrays even when their size equals the population."""
    return (
        state
        + action_grid.sum()
        + params["weights"].sum()
        + age
        + period
        + reference["done"][0]
    )


def _program() -> CoreProgram:
    """Declare a real agent-tiled body and one already-placed value read."""
    name = "simulate_transition"
    return CoreProgram(
        name=name,
        function=_AgentTiled(
            func=_agent_with_shared_operands, agent_arg_names=("state",)
        ),
        argument_builder=_ArgumentsBoundAtDispatch(
            program_name=name, agent_arg_names=("state",)
        ),
        requirements=CoreExecutionRequirements(
            tiled_axes=(agent_axis(state_names=("state",)),),
            value_reads=(
                ValueRead(
                    target=ValueArtifactAddress(
                        kind=ValueArtifactKind.REGIME_VALUE, period=1, regime="done"
                    ),
                    source=ValueConsumerAddress(
                        source_period=0,
                        source_regime="alive",
                        core_key=name,
                        channel=ValueInputChannel.NEXT_REGIME_VALUE,
                        argument="reference",
                        path=("done",),
                    ),
                ),
            ),
        ),
        output_roles="next_state",
        disposition=CoreExecutionDisposition.PLANNED,
        donation_candidates=(),
    )


@pytest.mark.parametrize("prewarm", [False, True])
def test_runtime_places_shared_operands_on_agent_devices(*, prewarm: bool) -> None:
    """Lazy and AOT calls exclude device zero and keep equal-size grids shared."""
    devices = jax.devices()
    agent_devices = (devices[3], devices[1], devices[2])
    mesh = jax.make_mesh(
        (3,), ("X",), (jax.sharding.AxisType.Auto,), devices=agent_devices
    )
    agent_sharding = jax.NamedSharding(mesh, jax.P("X"))
    shared_sharding = jax.NamedSharding(mesh, jax.P())
    state = jax.device_put(jnp.arange(6, dtype=float), agent_sharding)
    action_grid = jax.device_put(jnp.arange(6, dtype=float), devices[0])
    reference = jax.device_put(jnp.full(6, 4.0), shared_sharding)
    arguments = frozendict(
        {
            "state": state,
            "action_grid": action_grid,
            "params": frozendict(
                {"weights": jax.device_put(jnp.arange(1, 7, dtype=float), devices[0])}
            ),
            "age": jax.device_put(jnp.asarray(2.0), devices[0]),
            "period": jax.device_put(jnp.int32(1), devices[0]),
            "reference": frozendict({"done": reference}),
        }
    )
    runtime = SimulationRuntime(
        execution=ResolvedExecution(
            device_ids=(1, 2, 3),
            sharded_states=frozenset({"state"}),
            axis_widths=frozendict({"agent": 3}),
            device_memory_bytes=None,
        ),
        enable_jit=True,
        agent_devices=agent_devices,
    )
    program = _program()
    if prewarm:
        runtime.prepare(program=program, arguments=arguments, period=0, n_agents=6)
    result = runtime.dispatch(
        program=program, arguments=arguments, period=0, n_agents=6
    )

    assert isinstance(result, jax.Array)
    assert_agrees_to_ulp(
        got=np.asarray(result), expected=np.arange(43.0, 49.0), n_ulp=0
    )
    result_sharding = result.sharding
    assert isinstance(result_sharding, jax.NamedSharding)
    assert tuple(result_sharding.mesh.devices.flat) == agent_devices
    assert arguments["state"] is state
    assert state.sharding == agent_sharding
    assert action_grid.sharding.device_set == {devices[0]}
    assert not reference.is_deleted()
    assert reference.sharding == shared_sharding


@pytest.mark.parametrize("budget_bytes", [None, 1_000_000])
def test_operand_placement_preserves_agents_and_addressed_values(
    *, budget_bytes: int | None
) -> None:
    """Exact names distinguish equal-size shared grids, agent keys and V leaves."""
    devices = jax.devices()
    agent_devices = (devices[3], devices[1], devices[2])
    mesh = jax.make_mesh(
        (3,), ("X",), (jax.sharding.AxisType.Auto,), devices=agent_devices
    )
    agent_sharding = jax.NamedSharding(mesh, jax.P("X"))
    shared_sharding = jax.NamedSharding(mesh, jax.P())
    state = jax.device_put(jnp.arange(6.0), agent_sharding)
    keys = jax.device_put(jax.random.split(jax.random.key(0), 6), devices[0])
    value = jax.device_put(jnp.arange(6.0), devices[0])
    placed = place_simulation_arguments(
        arguments=frozendict(
            {
                "state": state,
                "key": keys,
                "action_grid": jax.device_put(jnp.arange(6.0), devices[0]),
                "reference": frozendict({"done": value, "scale": 2.0}),
            }
        ),
        agent_arg_names=("state", "key"),
        value_reads=_program().requirements.value_reads,
        devices=agent_devices,
        budget_bytes=budget_bytes,
        live_footprint=measure_buffer_footprint(tree=(state, keys, value)),
        budget_devices=tuple(devices),
    )

    assert placed["state"] is state
    assert state.sharding == agent_sharding
    placed_keys = placed["key"]
    assert isinstance(placed_keys, jax.Array)
    assert placed_keys.sharding == agent_sharding
    np.testing.assert_array_equal(
        jax.random.key_data(placed_keys), jax.random.key_data(keys)
    )
    action_grid = placed["action_grid"]
    assert isinstance(action_grid, jax.Array)
    assert action_grid.sharding == shared_sharding
    reference = placed["reference"]
    assert isinstance(reference, Mapping)
    assert reference["done"] is value
    scale = reference["scale"]
    assert isinstance(scale, jax.Array)
    assert scale.sharding == shared_sharding
    assert not value.is_deleted()


def _refuse_operand_copy[Ignored](*args: Ignored, **kwargs: Ignored) -> Never:
    del args, kwargs
    raise AssertionError("A shared operand was copied before checking headroom")


def test_shared_operand_copy_checks_source_destination_and_scratch_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A proper-subset replica is refused before any destination allocation."""
    devices = tuple(jax.devices())
    source = jax.device_put(jnp.arange(6.0), devices[0])
    live = measure_buffer_footprint(tree=source)
    monkeypatch.setattr(jax, "device_put", _refuse_operand_copy)
    with pytest.raises(ExecutionPlanningError, match="budget"):
        place_simulation_arguments(
            arguments=frozendict({"action_grid": source}),
            agent_arg_names=(),
            value_reads=(),
            devices=(devices[3], devices[1], devices[2]),
            budget_bytes=2 * source.nbytes - 1,
            live_footprint=live,
            budget_devices=devices,
        )


def _describe_array(array: jax.Array) -> jax.ShapeDtypeStruct:
    """Preserve the actual leaf's layout and weak type in its shape descriptor."""
    return jax.ShapeDtypeStruct(
        array.shape, array.dtype, sharding=array.sharding, weak_type=array.weak_type
    )


def test_abstract_materialization_preserves_named_operands_and_value_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shape-only placement keeps named operands and protected value layouts."""
    devices = tuple(jax.devices())
    agent_devices = (devices[3], devices[1], devices[2])
    mesh = jax.make_mesh(
        (3,), ("X",), (jax.sharding.AxisType.Auto,), devices=agent_devices
    )
    agent = jax.NamedSharding(mesh, jax.P("X"))
    shared = jax.NamedSharding(mesh, jax.P())
    protected = jax.ShapeDtypeStruct(
        (6,), float, sharding=jax.sharding.make_single_device_sharding(devices[0])
    )
    weights = jax.ShapeDtypeStruct((6,), float, sharding=shared)
    scalar = jax.ShapeDtypeStruct((), float, sharding=shared, weak_type=True)
    arguments = frozendict(
        {
            "state": jax.ShapeDtypeStruct((6,), float, sharding=agent),
            "action_grid": weights,
            "params": frozendict({"zeta": scalar, "weights": weights, "alpha": scalar}),
            "age": scalar,
            "period": jax.ShapeDtypeStruct((), jnp.int32, sharding=shared),
            "reference": frozendict({"done": protected}),
        }
    )
    runtime = SimulationRuntime(
        execution=ResolvedExecution(
            device_ids=(1, 2, 3),
            sharded_states=frozenset({"state"}),
            axis_widths=frozendict({"agent": 3}),
            device_memory_bytes=None,
        ),
        enable_jit=True,
        agent_devices=agent_devices,
    )
    with monkeypatch.context() as guard:
        guard.setattr(jax, "device_put", _refuse_operand_copy)
        guard.setattr(
            jax._src.core.EvalTrace, "process_primitive", _refuse_operand_copy
        )
        with pytest.raises(AssertionError, match="before checking headroom"):
            jnp.zeros(3)
        materialized = _materialize_abstract(
            runtime=runtime,
            program=_program(),
            arguments=arguments,
            period=0,
            n_agents=6,
        )
    placed = materialized.arguments
    params = placed["params"]
    reference = placed["reference"]
    assert isinstance(params, frozendict)
    assert params.keys() == {"zeta", "weights", "alpha"}
    assert all(
        params[name] is value
        for name, value in (("weights", weights), ("zeta", scalar), ("alpha", scalar))
    )
    assert scalar.weak_type
    assert isinstance(reference, frozendict)
    assert reference["done"] is protected
    assert protected.sharding.device_set == {devices[0]}
    assert placed["state"] is arguments["state"]
    assert placed["action_grid"] is weights
    assert not runtime.cache


def test_replay_payload_placement_preserves_abstract_and_protected_arrays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve the replay tree, addressed arrays and strict runtime boundary."""
    devices = tuple(jax.devices())
    agent_devices = (devices[3], devices[1], devices[2])
    mesh = jax.make_mesh(
        (3,), ("X",), (jax.sharding.AxisType.Auto,), devices=agent_devices
    )
    shared = jax.NamedSharding(mesh, jax.P())
    concrete_value = jax.device_put(jnp.arange(6.0), devices[0])
    value_read = _program().requirements.value_reads[0]
    replay = ReplayPayload(
        arrays=(concrete_value, concrete_value),
        structure=jax.tree_util.tree_structure(
            {"zeta": concrete_value, "alpha": concrete_value}
        ),
    )
    abstract_replay = jax.tree.map(_describe_array, replay)
    assert isinstance(abstract_replay, ReplayPayload)
    # Planning describes stored policies, so a payload may hold descriptors.
    ReplayPayload(arrays=abstract_replay.arrays, structure=replay.structure)
    replay_read = replace(
        value_read,
        source=replace(value_read.source, argument="payload", path=("arrays", 0)),
    )
    with monkeypatch.context() as guard:
        guard.setattr(jax, "device_put", _refuse_operand_copy)
        guard.setattr(
            jax._src.core.EvalTrace, "process_primitive", _refuse_operand_copy
        )
        placed_replay = place_simulation_arguments(
            arguments=frozendict({"payload": abstract_replay}),
            agent_arg_names=(),
            value_reads=(replay_read,),
            devices=agent_devices,
        )["payload"]
    assert isinstance(placed_replay, ReplayPayload)
    assert placed_replay.structure is replay.structure
    assert all(
        a is b
        for a, b in zip(placed_replay.arrays, abstract_replay.arrays, strict=True)
    )
    concrete_replay = place_simulation_arguments(
        arguments=frozendict({"payload": replay}),
        agent_arg_names=(),
        value_reads=(replay_read,),
        devices=agent_devices,
    )["payload"]
    assert isinstance(concrete_replay, ReplayPayload)
    assert concrete_replay.structure is replay.structure
    assert concrete_replay.arrays[0] is concrete_value
    assert concrete_replay.arrays[1].sharding == shared
    np.testing.assert_array_equal(concrete_replay.arrays[1], np.arange(6.0))


# Field kinds that are neither an array, a template nor recognised metadata.
type _RefusedField = (
    int
    | float
    | bool
    | list[jax.Array]
    | dict[str, jax.Array]
    | set[int]
    | Fraction
    | tuple[jax.Array | int, ...]
    | frozendict[str, list[int]]
)


@dataclass(frozen=True, kw_only=True)
class _Holder[Value]:
    """A dataclass operand with one field of the type under test."""

    value: Value


@dataclass(frozen=True, kw_only=True)
class _PolicyWithMetadata:
    """A dataclass operand carrying arrays beside the recognised metadata kinds."""

    action: jax.Array
    template: jax.ShapeDtypeStruct
    branch: jax.Array | None
    kind: str
    state_names: tuple[StateName, ...]
    no_names: tuple[StateName, ...]
    structure: jax.tree_util.PyTreeDef


def _place_one(*, tree: _Holder[_RefusedField], budget_bytes: int | None) -> None:
    devices = tuple(jax.devices())
    place_simulation_arguments(
        arguments=frozendict({"policy": tree}),
        agent_arg_names=(),
        value_reads=(),
        devices=devices[:1],
        budget_bytes=budget_bytes,
        live_footprint=measure_buffer_footprint(tree=()),
        budget_devices=devices,
    )


@pytest.mark.parametrize("budget_bytes", [None, 1_000_000])
@pytest.mark.parametrize(
    ("value", "type_name"),
    [
        (3, "int"),
        (2.5, "float"),
        (True, "bool"),
        ([jnp.ones(2)], "list"),
        ({"a": jnp.ones(2)}, "dict"),
        ({1, 2}, "set"),
        (Fraction(1, 3), "Fraction"),
        ((jnp.ones(2), 3), "int"),
        (frozendict({"a": [1]}), "list"),
    ],
)
def test_dataclass_field_of_an_unrecognised_kind_is_refused(
    *, value: _RefusedField, type_name: str, budget_bytes: int | None
) -> None:
    """Placement and its budget walk refuse a field that is no array or metadata."""
    with pytest.raises(ExecutionPlanningError, match=rf"{type_name}.*'value'.*_Holder"):
        _place_one(tree=_Holder(value=value), budget_bytes=budget_bytes)


def _policy_with_metadata() -> _PolicyWithMetadata:
    action = jax.device_put(jnp.arange(6.0), jax.devices()[1])
    return _PolicyWithMetadata(
        action=action,
        template=jax.ShapeDtypeStruct((6,), float),
        branch=None,
        kind="normal",
        state_names=("wealth", "health"),
        no_names=(),
        structure=jax.tree_util.tree_structure({"a": action}),
    )


@pytest.mark.parametrize("budget_bytes", [None, 1_000_000])
def test_dataclass_metadata_passes_through_by_identity(
    *, budget_bytes: int | None
) -> None:
    """Recognised metadata fields keep their objects; arrays are placed."""
    devices = tuple(jax.devices())
    policy = _policy_with_metadata()
    placed = place_simulation_arguments(
        arguments=frozendict({"policy": policy}),
        agent_arg_names=(),
        value_reads=(),
        devices=devices[:1],
        budget_bytes=budget_bytes,
        live_footprint=measure_buffer_footprint(tree=policy.action),
        budget_devices=devices,
    )["policy"]

    assert isinstance(placed, _PolicyWithMetadata)
    for name in ("template", "branch", "kind", "state_names", "no_names", "structure"):
        assert getattr(placed, name) is getattr(policy, name)
    assert placed.action.sharding.device_set == {devices[0]}


def test_budget_walk_charges_exactly_the_dataclass_arrays() -> None:
    """The budget walk yields the numeric leaves placement moves, nothing else."""
    policy = _policy_with_metadata()
    leaves = tuple(
        _operand_leaves(tree=policy, protected=frozenset(), path=("policy",))
    )
    assert len(leaves) == 1
    assert leaves[0] is policy.action


@pytest.mark.parametrize("budget_bytes", [None, 1_000_000])
@pytest.mark.parametrize(
    ("tree", "path"),
    [
        ({"weights": jnp.ones(2)}, "('params',)"),
        ((jnp.ones(2), {"weights": jnp.ones(2)}), "('params', 1)"),
    ],
)
def test_argument_tree_refuses_a_mapping_other_than_a_frozendict(
    *,
    tree: dict[str, jax.Array] | tuple[jax.Array, dict[str, jax.Array]],
    path: str,
    budget_bytes: int | None,
) -> None:
    """Placement and its budget walk refuse a `dict` anywhere, naming its path."""
    devices = tuple(jax.devices())
    with pytest.raises(ExecutionPlanningError, match=rf"dict.*{re.escape(path)}"):
        place_simulation_arguments(
            # A `dict` is outside the declared tree type; the walk must refuse it.
            arguments=frozendict({"params": tree}),  # ty: ignore[invalid-argument-type]
            agent_arg_names=(),
            value_reads=(),
            devices=devices[:1],
            budget_bytes=budget_bytes,
            live_footprint=measure_buffer_footprint(tree=()),
            budget_devices=devices,
        )
