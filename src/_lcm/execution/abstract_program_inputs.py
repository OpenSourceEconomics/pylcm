"""Describe a solve core's required operands without materializing its transfers."""

from dataclasses import dataclass, replace

import jax

from _lcm.execution.core_program import (
    CoreExecutionDisposition,
    MaterializedCoreProgram,
    ValueRead,
    _validate_transfer_argument_metadata,
    _value_read_argument_leaf,
)
from _lcm.execution.value_transfer import ResolvedValueTransfer, ValueTransferKind
from _lcm.typing import PytreeValue, RegimeName, ShapeDtypePytree
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import ReferenceName


def planned_for_moving_reads(
    *,
    program: MaterializedCoreProgram,
    transfers: tuple[ResolvedValueTransfer, ...],
    consumer: tuple[RegimeName, int, str],
) -> MaterializedCoreProgram:
    """Return the program planned when a declared read has to move its value.

    The engine plans the transfers of a planned program's reads. A dense program
    whose body streams nothing is the same program run at its one full width, so a
    dense program one of whose reads moves its value is planned, with no reason,
    and its reads get their transfers. `transfers` are the program's reads
    resolved as a planned program takes them: a read moves its value unless its
    operator is `ALIGNED_LOCAL`, whether the value sits on other devices or the
    read needs a full replica of a line split across the program's own. A dense
    program left dense moves nothing, so no collective arises inside it that the
    plan does not name and admission does not charge. A host-driven program's
    loop dispatches it repeatedly and cannot take a planned transfer: such a
    read is refused, naming the regime, core, period, read, its operator and
    both device lists.

    Raises:
        ExecutionPlanningError: A host-driven program has a read that moves its
            value.

    """
    if program.disposition is CoreExecutionDisposition.PLANNED:
        return program
    moving = tuple(
        transfer
        for transfer in transfers
        if transfer.kind is not ValueTransferKind.ALIGNED_LOCAL
    )
    if not moving:
        return program
    if program.disposition is CoreExecutionDisposition.HOST_DRIVEN:
        regime_name, period, core_name = consumer
        transfer = moving[0]
        execution_ids = sorted(
            device.id for device in transfer.source_sharding.device_set
        )
        stored_ids = sorted(device.id for device in transfer.stored_sharding.device_set)
        msg = (
            f"Regime {regime_name!r}, core {core_name!r}, period {period} runs on "
            f"devices {execution_ids} and has disposition 'host_driven', but it "
            f"reads {transfer.target!r} on devices {stored_ids} through a "
            f"{transfer.kind.value}. A host loop dispatches the program "
            "repeatedly, and the engine plans a transfer for a single dispatch only."
        )
        raise ExecutionPlanningError(msg)
    return replace(
        program,
        disposition=CoreExecutionDisposition.PLANNED,
        disposition_reason=None,
    )


def abstract_program_inputs(
    *,
    program: MaterializedCoreProgram,
    transfers: tuple[ResolvedValueTransfer, ...],
    execution_sharding: jax.sharding.Sharding,
    consumer: tuple[RegimeName, int, str],
) -> MaterializedCoreProgram:
    """Replace every occurrence with exact shape, weak type and required layout.

    Committed ordinary operands retain their layout. Uncommitted inputs may
    reside incidentally on another device; like concrete lowering, they use the
    source execution mesh, replicated until an actual input layout says otherwise.
    Declared reads always use their resolved transfer destination.

    Only a declared read moves a value between devices. A committed operand
    that is not on the execution devices, such as an undeclared read of a
    continuation another regime published on its own devices, is refused,
    naming the reading regime, period and core in `consumer`.

    Each occurrence gets its own descriptor, even when original leaves alias.
    Resolving the existing declared locator on that tree identifies the exact
    occurrence without inventing a second mapping/tuple/dataclass path grammar.
    """
    shared = (
        jax.NamedSharding(execution_sharding.mesh, jax.P())
        if isinstance(execution_sharding, jax.NamedSharding)
        else execution_sharding
    )

    arguments = jax.tree.map(
        _OperandDescriptor(default_sharding=shared), program.arguments
    )
    described = replace(program, arguments=arguments)
    replacements: dict[int, jax.ShapeDtypeStruct] = {}
    for transfer in transfers:
        read = ValueRead(
            target=transfer.target, source=transfer.source, view=transfer.view
        )
        _validate_transfer_argument_metadata(
            program=program, read=read, transfer=transfer
        )
        occurrence = _value_read_argument_leaf(program=described, read=read)
        if id(occurrence) in replacements:
            raise ValueError(
                f"Duplicate abstract transfer locator: {transfer.source!r}."
            )
        replacements[id(occurrence)] = jax.ShapeDtypeStruct(
            transfer.consumer_shape,
            occurrence.dtype,
            weak_type=(
                getattr(occurrence, "weak_type", False)
                if transfer.view is None
                else transfer.view.weak_type
            ),
            sharding=transfer.source_sharding,
        )
    required: frozendict[ReferenceName, ShapeDtypePytree] = jax.tree.map(
        lambda leaf: replacements.get(id(leaf), leaf), arguments
    )
    _fail_if_operand_is_off_the_execution_devices(
        arguments=required,
        execution_sharding=execution_sharding,
        consumer=consumer,
    )
    return replace(program, arguments=required)


def _fail_if_operand_is_off_the_execution_devices(
    *,
    arguments: frozendict[ReferenceName, ShapeDtypePytree],
    execution_sharding: jax.sharding.Sharding,
    consumer: tuple[RegimeName, int, str],
) -> None:
    """Refuse an operand that no planned transfer brings to the execution devices."""
    execution_ids = sorted(device.id for device in execution_sharding.device_set)
    for path, leaf in jax.tree_util.tree_leaves_with_path(arguments):
        leaf_ids = sorted(device.id for device in leaf.sharding.device_set)
        if leaf_ids != execution_ids:
            regime_name, period, core_name = consumer
            msg = (
                f"Regime {regime_name!r}, core {core_name!r}, period {period} runs "
                f"on devices {execution_ids}, but its argument "
                f"{jax.tree_util.keystr(path)} is on devices {leaf_ids} and no "
                "declared value read plans its transfer."
            )
            raise ExecutionPlanningError(msg)


@dataclass(frozen=True, kw_only=True)
class _OperandDescriptor:
    """Describe leaves without creating a nested callback for every program."""

    default_sharding: jax.sharding.Sharding
    """Execution layout used only when an operand declares no committed layout."""

    def __call__(self, value: PytreeValue | ShapeDtypePytree) -> jax.ShapeDtypeStruct:
        """Preserve one operand's numerical metadata and authoritative placement."""
        abstract = (
            value
            if isinstance(value, (jax.Array, jax.ShapeDtypeStruct))
            else jax.eval_shape(_identity, value)
        )
        if not isinstance(abstract, (jax.Array, jax.ShapeDtypeStruct)):
            raise TypeError("A numerical operand must describe one array leaf.")
        sharding = (
            value.sharding
            if isinstance(value, jax.Array) and value.committed
            else self.default_sharding
        )
        if isinstance(value, jax.ShapeDtypeStruct) and value.sharding is not None:
            sharding = value.sharding
        return jax.ShapeDtypeStruct(
            abstract.shape,
            abstract.dtype,
            weak_type=abstract.weak_type,
            sharding=sharding,
        )


def _identity(value: PytreeValue) -> PytreeValue:
    """Canonicalize host scalar/NumPy metadata through one stable JAX trace."""
    return value
