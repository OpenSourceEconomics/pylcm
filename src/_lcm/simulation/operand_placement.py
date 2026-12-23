"""Place forward operands without acquiring or retaining solved-value copies."""

import dataclasses
import math
from collections.abc import Iterator
from typing import TYPE_CHECKING, Protocol, TypeIs, runtime_checkable

import jax
import numpy as np

from _lcm.execution.core_program import ValueRead
from _lcm.execution.footprint import layout_footprint
from _lcm.params.mapping_leaf import MappingLeaf
from _lcm.params.sequence_leaf import SequenceLeaf
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    measure_buffer_footprint,
    require_transfer_headroom,
    union_buffer_footprints,
)
from _lcm.simulation.value_placement import simulation_value_sharding
from _lcm.typing import (
    ArgumentTree,
    DataclassInstance,
    DeviceTree,
    FlatParams,
    FlatRegimeParams,
    HostArray,
    PlacedTree,
)
from _lcm.utils.containers import in_message_order
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import ReferenceName, ValueND
lazy from _lcm.simulation.policy_programs import ReplayPayload, _unflatten_payload

# One process-grid parameter: a runtime or fixed numerical value, which may be a
# Python complex.
type _ProcessParameter = ValueND | HostArray | np.generic | int | float | complex

# A placement operand as callers hand it over: a core-program argument tree, or a
# process-grid parameter, alone or in its parameter mapping.
type _OperandValue = (
    ArgumentTree | _ProcessParameter | frozendict[str, _ProcessParameter]
)

# A numeric leaf that placement turns into a device array.
type _NumericOperand = jax.Array | HostArray | np.generic | bool | int | float | complex

# Metadata a dataclass operand may carry in a field beside its arrays, which passes
# through placement unchanged:
# - `str`: a kind tag, such as `CurrentIIDOverride.kind`;
# - `tuple[str, ...]`: variable names, such as `NBEGMGridPolicy.state_names`;
# - `PyTreeDef`: a reconstruction structure, such as `ReplayPayload.structure`;
# - `None`: an absent array, such as `NBEGMGridPolicy.branch_value`.
type _FieldMetadata = str | tuple[str, ...] | jax.tree_util.PyTreeDef | None

# A dataclass field after placement: a placed tree, or metadata kept as it is.
type _PlacedField = (
    PlacedTree
    | _FieldMetadata
    | tuple[_PlacedField, ...]
    | frozendict[str, _PlacedField]
)

if TYPE_CHECKING:
    # An operand tree as the placement walk descends and rebuilds it.
    type _Operand = _OperandValue | tuple[_Operand, ...] | frozendict[str, _Operand]
else:
    # beartype cannot build a check for a recursive alias over other recursive
    # pytree aliases; callers' operands are checked against `_OperandValue`.
    type _Operand = object  # noqa: PAN001 - runtime fallback, explained in the comment above


@runtime_checkable
class AgentArgumentNames(Protocol):
    """Argument-builder metadata naming the population's dynamic operands."""

    @property
    def agent_arg_names(self) -> tuple[str, ...]:
        """Exact agent operands, independently of their array sizes."""
        ...


def place_simulation_arguments(
    *,
    arguments: frozendict[str, _OperandValue],
    agent_arg_names: tuple[ReferenceName, ...],
    value_reads: tuple[ValueRead, ...],
    devices: tuple[jax.Device, ...],
    budget_bytes: int | None = None,
    live_footprint: DeviceBufferFootprint | None = None,
    argument_footprint: DeviceBufferFootprint | None = None,
    budget_devices: tuple[jax.Device, ...] = (),
) -> frozendict[str, PlacedTree]:
    """Share scalars/grids/params and shard agents on the declared device order.

    Addressed value leaves are already supplied by the period's value owner and
    pass through unchanged. Placement is call-local; this module caches no arrays.
    An already-correct array passes through by identity, including agent states.

    Each argument comes back with its own container structure; only its numeric
    leaves are replaced by device arrays, so every numeric leaf of the result is
    a `jax.Array`.

    A budgeted caller supplies the live inventory in `live_footprint`; the
    operands are charged on top of it here. A caller that already measured
    `arguments` for its own accounting may pass that measurement as
    `argument_footprint` instead of having it taken again: the charge is the
    same, and one `unsafe_buffer_pointer` barrier over the operand tree is not
    repeated in the same dispatch.
    """
    agent_sharding = agent_operand_sharding(devices=devices)
    shared_sharding = simulation_value_sharding(
        stored_sharding=agent_sharding, devices=devices
    )
    protected = frozenset(
        (read.source.argument or read.source.channel.value, *read.source.path)
        for read in value_reads
    )
    if budget_bytes is not None:
        if live_footprint is None or not budget_devices:
            raise ExecutionPlanningError(
                "Operand placement requires a live budget inventory."
            )
        _require_operand_headroom(
            arguments=arguments,
            agent_arg_names=agent_arg_names,
            agent_sharding=agent_sharding,
            shared_sharding=shared_sharding,
            protected=protected,
            budget_bytes=budget_bytes,
            # Only the budgeted devices are read below, and projection precedes
            # normalization, so retained history elsewhere costs a key lookup.
            live=union_buffer_footprints(
                footprints=(
                    live_footprint,
                    argument_footprint
                    if argument_footprint is not None
                    else measure_buffer_footprint(tree=arguments),
                ),
                devices=budget_devices,
            ),
            budget_devices=budget_devices,
        )
    placed = frozendict(
        {
            name: _place_operand_tree(
                tree=value,
                sharding=(
                    agent_sharding if name in agent_arg_names else shared_sharding
                ),
                protected=_paths_below(paths=protected, segment=name),
                path=(name,),
            )
            for name, value in arguments.items()
        }
    )
    if budget_bytes is not None:
        # The complete projected scratch reservation remains charged until all
        # placements finish. Subsequent compiler planning therefore has no
        # outstanding scratch from these operand copies.
        jax.block_until_ready(placed)
    return placed


def placed_array(tree: PlacedTree) -> jax.Array:
    """Narrow one placed numeric operand to the device array it was placed as."""
    if not isinstance(tree, jax.Array):
        raise ExecutionPlanningError(
            f"A placed numeric operand must be a device array, not a "
            f"{type(tree).__name__}."
        )
    return tree


def placed_concrete_arguments(
    *, placed: frozendict[str, PlacedTree]
) -> frozendict[str, DeviceTree]:
    """Narrow placed concrete operands, refusing an abstract template in any tree."""
    return frozendict(
        {name: _placed_concrete(tree=tree) for name, tree in placed.items()}
    )


def placed_flat_regime_params(tree: PlacedTree) -> FlatRegimeParams:
    """Narrow one placed regime's or edge source's flat parameters."""
    if not _is_flat_regime_params(tree):
        raise ExecutionPlanningError(
            "Placed parameters must keep their flat per-regime layout."
        )
    return tree


def placed_flat_params(tree: PlacedTree) -> FlatParams:
    """Narrow placed flat parameters of every regime and edge source."""
    if not _is_flat_params(tree):
        raise ExecutionPlanningError("Placed parameters must keep their flat layout.")
    return tree


def _placed_concrete(*, tree: PlacedTree) -> DeviceTree:
    if not _is_concrete(tree):
        raise ExecutionPlanningError(
            "A concrete operand tree must not hold a shape-dtype template."
        )
    return tree


def _is_concrete(tree: PlacedTree) -> TypeIs[DeviceTree]:
    if isinstance(tree, frozendict):
        return all(_is_concrete(value) for value in tree.values())
    if isinstance(tree, tuple):
        return all(_is_concrete(value) for value in tree)
    return not isinstance(tree, jax.ShapeDtypeStruct)


def _is_flat_regime_params(tree: PlacedTree) -> TypeIs[FlatRegimeParams]:
    return isinstance(tree, frozendict) and all(
        isinstance(value, jax.Array | MappingLeaf | SequenceLeaf)
        for value in tree.values()
    )


def _is_flat_params(tree: PlacedTree) -> TypeIs[FlatParams]:
    return isinstance(tree, frozendict) and all(
        _is_flat_regime_params(value)
        or (
            isinstance(value, frozendict)
            and all(_is_flat_regime_params(source) for source in value.values())
        )
        for value in tree.values()
    )


def _require_operand_headroom(
    *,
    arguments: frozendict[str, _Operand],
    agent_arg_names: tuple[ReferenceName, ...],
    agent_sharding: jax.sharding.Sharding,
    shared_sharding: jax.sharding.Sharding,
    protected: frozenset[tuple[str | int, ...]],
    budget_bytes: int,
    live: DeviceBufferFootprint,
    budget_devices: tuple[jax.Device, ...],
) -> None:
    """Reserve the whole operand tree's new destinations and overlapping scratch.

    Each nonaligned leaf contributes its required layout payload, plus that
    amount of transfer scratch on participating source/destination devices, the
    existing value-transfer cost convention. Repeated leaves are conservatively
    projected as separate copies; actual post-placement aliases are deduplicated
    before dispatch. No fabricated value address is needed for shared operands.
    """
    destination_bytes: dict[jax.Device, int] = {}
    scratch_bytes: dict[jax.Device, int] = {}
    for name, tree in arguments.items():
        sharding = agent_sharding if name in agent_arg_names else shared_sharding
        for leaf in _operand_leaves(
            tree=tree,
            protected=_paths_below(paths=protected, segment=name),
            path=(name,),
        ):
            if isinstance(leaf, jax.Array) and leaf.sharding == sharding:
                continue
            byte_count = _required_operand_bytes(leaf=leaf, sharding=sharding)
            source_devices = (
                leaf.sharding.device_set if isinstance(leaf, jax.Array) else set()
            )
            for device in sharding.device_set:
                destination_bytes[device] = (
                    destination_bytes.get(device, 0) + byte_count
                )
            for device in source_devices | sharding.device_set:
                scratch_bytes[device] = scratch_bytes.get(device, 0) + byte_count
    require_transfer_headroom(
        live=live,
        destination_bytes=frozendict(destination_bytes),
        scratch_bytes=frozendict(scratch_bytes),
        budget_bytes=budget_bytes,
        devices=budget_devices,
    )


def agent_operand_sharding(*, devices: tuple[jax.Device, ...]) -> jax.sharding.Sharding:
    """Use one ordered leading-axis placement for agent inputs and outputs."""
    if not devices:
        raise ValueError("Simulation operands require explicit agent devices.")
    if len(devices) == 1:
        return jax.sharding.make_single_device_sharding(devices[0])
    mesh = jax.make_mesh(
        (len(devices),), ("X",), (jax.sharding.AxisType.Auto,), devices=devices
    )
    return jax.NamedSharding(mesh, jax.P("X"))


def _required_operand_bytes(
    *,
    leaf: _NumericOperand,
    sharding: jax.sharding.Sharding,
) -> int:
    """Size canonical numeric payloads without materializing a device array.

    A Python scalar leaf is any of the four builtin numbers; JAX's typed literals
    subclass `float` and `int`.
    """
    if isinstance(leaf, jax.Array):
        shape = tuple(leaf.shape)
        count = math.prod(shape)
        # nbytes also sizes extended PRNG-key dtypes, which are not NumPy dtypes.
        item_bytes = leaf.nbytes // count if count else 0
    else:
        # JAX applies the current dtype rules without tracing a conversion
        # or retaining the concrete operand between calls.
        abstract = jax.typeof(leaf)
        shape = tuple(abstract.shape)
        item_bytes = abstract.dtype.itemsize
    return layout_footprint(
        sharding=sharding, shape=shape, item_bytes=item_bytes
    ).bytes_per_device


def _operand_leaves(
    *,
    tree: _Operand | _FieldMetadata,
    protected: frozenset[tuple[str | int, ...]],
    path: tuple[str | int, ...],
    owner: tuple[str, str] | None = None,
) -> Iterator[_NumericOperand]:
    """Yield the numeric leaves placement moves, refusing what placement refuses.

    The walk classifies containers and leaves exactly as `_place_operand_tree` and
    `_place_dataclass_field` do; addressed values are not walked. `path` is the
    tree's argument path, named in a refusal.
    """
    if () in protected:
        return
    if owner is not None and _is_field_metadata(tree):
        return
    if isinstance(tree, frozendict):
        for key in in_message_order(tree):
            yield from _operand_leaves(
                tree=tree[key],
                protected=_paths_below(paths=protected, segment=key),
                path=(*path, key),
                owner=owner,
            )
        return
    if isinstance(tree, tuple):
        children = tuple((index, value, owner) for index, value in enumerate(tree))
    elif dataclasses.is_dataclass(tree) and not isinstance(tree, type):
        children = tuple(
            (
                field.name,
                getattr(tree, field.name),
                (type(tree).__qualname__, field.name),
            )
            for field in dataclasses.fields(tree)
            if field.init
        )
    elif _is_array(tree) or (owner is None and _is_scalar(tree)):
        yield tree
        return
    elif _is_kept_leaf(tree):
        return
    else:
        raise _unplaceable(leaf=tree, path=path, owner=owner)
    for name, value, child_owner in children:
        yield from _operand_leaves(
            tree=value,
            protected=_paths_below(paths=protected, segment=name),
            path=(*path, name),
            owner=child_owner,
        )


def _paths_below(
    *, paths: frozenset[tuple[str | int, ...]], segment: str | int
) -> frozenset[tuple[str | int, ...]]:
    """Keep the protected value leaves below this exact argument-tree step."""
    return frozenset(path[1:] for path in paths if path and path[0] == segment)


def _place_operand_tree(
    *,
    tree: _Operand,
    sharding: jax.sharding.Sharding,
    protected: frozenset[tuple[str | int, ...]],
    path: tuple[str | int, ...],
) -> PlacedTree:
    """Rebuild only operand containers around the explicitly protected leaves.

    The containers are tuples, frozendicts and dataclasses; any other mapping is
    refused like an unknown leaf, naming the argument path.
    """
    if () in protected:
        if not _is_placed_tree(tree):
            raise ExecutionPlanningError(
                "An addressed value read must already be a device tree."
            )
        return tree
    if isinstance(tree, frozendict):
        return frozendict(
            {
                key: _place_operand_tree(
                    tree=value,
                    sharding=sharding,
                    protected=_paths_below(paths=protected, segment=key),
                    path=(*path, key),
                )
                for key, value in tree.items()
            }
        )
    if isinstance(tree, tuple):
        return tuple(
            _place_operand_tree(
                tree=value,
                sharding=sharding,
                protected=_paths_below(paths=protected, segment=index),
                path=(*path, index),
            )
            for index, value in enumerate(tree)
        )
    if dataclasses.is_dataclass(tree) and not isinstance(tree, type):
        return _place_dataclass(
            tree=tree, sharding=sharding, protected=protected, path=path
        )
    if _is_array(tree) or _is_scalar(tree):
        return _place_operand_leaf(leaf=tree, sharding=sharding)
    if _is_kept_leaf(tree):
        return tree
    raise _unplaceable(leaf=tree, path=path, owner=None)


def _place_dataclass(
    *,
    tree: DataclassInstance,
    sharding: jax.sharding.Sharding,
    protected: frozenset[tuple[str | int, ...]],
    path: tuple[str | int, ...],
) -> DataclassInstance:
    """Rebuild a dataclass operand around its placed fields.

    A replay payload is rebuilt from its placed arrays through its own structure.
    """
    if isinstance(tree, ReplayPayload):
        arrays = _place_operand_tree(
            tree=tree.arrays,
            sharding=sharding,
            protected=_paths_below(paths=protected, segment="arrays"),
            path=(*path, "arrays"),
        )
        if not _is_payload_arrays(arrays):
            raise ExecutionPlanningError(
                "Placing a replay payload must keep its tuple of arrays."
            )
        return _unflatten_payload(structure=tree.structure, arrays=arrays)
    return dataclasses.replace(
        tree,
        **{
            field.name: _place_dataclass_field(
                value=getattr(tree, field.name),
                sharding=sharding,
                protected=_paths_below(paths=protected, segment=field.name),
                path=(*path, field.name),
                owner=(type(tree).__qualname__, field.name),
            )
            for field in dataclasses.fields(tree)
            if field.init
        },
    )


def _place_dataclass_field(
    *,
    value: _Operand | _FieldMetadata,
    sharding: jax.sharding.Sharding,
    protected: frozenset[tuple[str | int, ...]],
    path: tuple[str | int, ...],
    owner: tuple[str, str],
) -> _PlacedField:
    """Place one dataclass field's arrays; its recognised metadata passes through.

    A dataclass node is opaque to `PlacedTree`, so a field may also carry
    `_FieldMetadata`. A field places only arrays and descends only into tuples,
    frozendicts and nested dataclasses: a Python or NumPy scalar, a list, a dict,
    a set or any other value is refused, naming the dataclass and field.
    """
    if () in protected:
        if not _is_placed_tree(value):
            raise ExecutionPlanningError(
                "An addressed value read must already be a device tree."
            )
        return value
    if _is_field_metadata(value) or _is_kept_leaf(value):
        return value
    if isinstance(value, frozendict):
        return frozendict(
            {
                key: _place_dataclass_field(
                    value=item,
                    sharding=sharding,
                    protected=_paths_below(paths=protected, segment=key),
                    path=(*path, key),
                    owner=owner,
                )
                for key, item in value.items()
            }
        )
    if isinstance(value, tuple):
        return tuple(
            _place_dataclass_field(
                value=item,
                sharding=sharding,
                protected=_paths_below(paths=protected, segment=index),
                path=(*path, index),
                owner=owner,
            )
            for index, item in enumerate(value)
        )
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _place_operand_tree(
            tree=value, sharding=sharding, protected=protected, path=path
        )
    if _is_array(value):
        return _place_operand_leaf(leaf=value, sharding=sharding)
    raise _unplaceable(leaf=value, path=path, owner=owner)


def _is_payload_arrays(
    value: PlacedTree,
) -> TypeIs[tuple[jax.Array | jax.ShapeDtypeStruct, ...]]:
    return isinstance(value, tuple) and all(
        isinstance(item, jax.Array | jax.ShapeDtypeStruct) for item in value
    )


def _is_array(leaf: _Operand | _FieldMetadata) -> TypeIs[jax.Array | HostArray]:
    return isinstance(leaf, jax.Array | np.ndarray)


def _is_scalar(
    leaf: _Operand | _FieldMetadata,
) -> TypeIs[np.generic | bool | int | float | complex]:
    """Whether a leaf is a numeric scalar, placed only outside a dataclass."""
    return isinstance(leaf, np.generic | bool | int | float | complex)


def _is_kept_leaf(
    leaf: _Operand | _FieldMetadata,
) -> TypeIs[jax.ShapeDtypeStruct | MappingLeaf | SequenceLeaf | None]:
    return leaf is None or isinstance(
        leaf, jax.ShapeDtypeStruct | MappingLeaf | SequenceLeaf
    )


def _is_field_metadata(value: _Operand | _FieldMetadata) -> TypeIs[_FieldMetadata]:
    return (
        value is None
        or isinstance(value, str | jax.tree_util.PyTreeDef)
        or (isinstance(value, tuple) and all(isinstance(item, str) for item in value))
    )


def _unplaceable(
    *,
    leaf: _Operand | _FieldMetadata,
    path: tuple[str | int, ...],
    owner: tuple[str, str] | None,
) -> ExecutionPlanningError:
    if owner is None:
        return ExecutionPlanningError(
            f"Simulation operand placement cannot place a {type(leaf).__name__} "
            f"at argument path {path!r}: an argument tree holds arrays, scalars, "
            "shape-dtype templates, params leaves and None in tuples, frozendicts "
            "and dataclasses."
        )
    class_name, field_name = owner
    return ExecutionPlanningError(
        f"Simulation operand placement cannot place a {type(leaf).__name__} in "
        f"field {field_name!r} of the dataclass {class_name} at argument path "
        f"{path!r}: a dataclass operand "
        "field holds arrays, shape-dtype templates, params leaves, nested "
        "tuples, frozendicts or dataclasses of these, or metadata (a str, a tuple "
        "of str, a PyTreeDef or None)."
    )


def _place_operand_leaf(
    *, leaf: _NumericOperand, sharding: jax.sharding.Sharding
) -> jax.Array:
    """Move a numeric leaf, preserving an already-correct buffer by identity."""
    if isinstance(leaf, jax.Array) and leaf.sharding == sharding:
        return leaf
    return jax.device_put(leaf, sharding)


def _is_placed_tree(tree: _Operand | _FieldMetadata) -> TypeIs[PlacedTree]:
    """Whether a tree's leaves are all device arrays or pass-through leaves."""
    if isinstance(tree, frozendict):
        return all(_is_placed_tree(value) for value in tree.values())
    if isinstance(tree, tuple):
        return all(_is_placed_tree(value) for value in tree)
    return (
        isinstance(tree, jax.Array)
        or _is_kept_leaf(tree)
        or (dataclasses.is_dataclass(tree) and not isinstance(tree, type))
    )
