"""Period-local ownership of the solved values read by simulation dispatches.

A period's reads are one value. Every read and every commit returns the next
value, which the simulate loop alone rebinds; nothing else holds it. NumPy
replay originals are uploaded directly to the ordered agent layout and kept
unchanged. Their independent device copies share the normal output-alias guards
and last-unit release barrier. Host uploads are explicitly unsupported when the
reads have only a device-transfer budget callback.
"""

import dataclasses
import logging
from collections.abc import Hashable
from dataclasses import replace
from typing import Protocol, runtime_checkable

import jax
import numpy as np

from _lcm.execution.core_program import ValueRead
from _lcm.execution.scheduler import (
    BufferRegistry,
    release_closed_artifacts,
    shares_a_buffer,
)
from _lcm.execution.value_transfer import (
    ResolvedValueTransfer,
    ValueArtifactAddress,
    ValueArtifactKind,
    _validate_edge_identity,
    apply_value_transfer,
    transfer_result_key,
)
from _lcm.simulation.agent_groups import AgentGroupingRoute, type_local_transfer
from _lcm.simulation.value_placement import simulation_value_sharding
from _lcm.typing import FootprintTree, ReadOnlyHostArray, RegimeName
from _lcm.utils.containers import in_message_order
from _lcm.utils.error_messages import format_messages
from lcm.exceptions import ExecutionPlanningError

type _CopyKey = tuple[Hashable, Hashable]

_logger = logging.getLogger(__name__)
# A shared device copy's release is logged under the scheduler's name, as every
# other shared transfer copy's release is.
_transfer_logger = logging.getLogger(release_closed_artifacts.__module__)


@runtime_checkable
class BeforeValueTransfer(Protocol):
    """Check copy residency before a nonaligned transfer can allocate."""

    def __call__(
        self,
        *,
        transfer: ResolvedValueTransfer,
        live_values: tuple[jax.Array, ...],
    ) -> None:
        """Inspect exact transfer metadata and transient owner-held arrays."""
        ...


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ClosedCopy:
    """The release ledger of one copy whose every declared consumer committed.

    It knows only `key`, so a buffer that another key also holds is never
    freed through this key's release.
    """

    key: _CopyKey

    def is_known(self, *, artifact: Hashable) -> bool:
        """Report whether `artifact` is this closed copy's key."""
        return artifact == self.key

    def is_release_eligible(self, *, artifact: Hashable) -> bool:
        """Report whether `artifact` is this closed copy's key."""
        return artifact == self.key


@dataclasses.dataclass(frozen=True, kw_only=True)
class PeriodSimulationReads:
    """One period's value reads: acquire arguments, close one active regime at a time.

    Build it with `open`. `read` returns the placed array with the next value,
    `commit` returns the next value, `finish` checks the last one; an earlier
    value is never changed.
    """

    devices: tuple[jax.Device, ...]
    """The ordered agent devices every read is placed on."""

    reads_by_unit: frozendict[RegimeName, tuple[ValueRead, ...]]
    """Every declared read occurrence of every active regime unit."""

    release_enabled: bool
    """Whether a copy is deleted once its last consumer committed."""

    grouping: AgentGroupingRoute | None
    """The agent-grouping route a stored value is read through, if any."""

    code: int | None
    """The grouping code every agent of the period holds, with `grouping`."""

    stored_codes: tuple[int, ...] | None
    """The codes a stored value holds along the grouping axis; `None` is all."""

    pending_units: frozenset[RegimeName]
    """The units that have not committed yet."""

    registry: BufferRegistry
    """The buffer registry of the period's copies and declarations."""

    consumers_by_key: frozendict[_CopyKey, frozenset[RegimeName]]
    """The units declared to read each device copy, fixed when it is first read."""

    committed_by_key: frozendict[_CopyKey, int]
    """How many of each device copy's consumers have committed."""

    registered_keys: frozenset[_CopyKey]
    """The device copies the engine made into buffers of their own."""

    host_consumers: frozendict[_CopyKey, frozenset[RegimeName]]
    """The units still to commit for each host upload."""

    source_values: frozendict[ValueArtifactAddress, jax.Array | ReadOnlyHostArray]
    """The stored original read for each artifact."""

    copied_values: frozendict[_CopyKey, jax.Array]
    """The placed array of each device copy and host upload."""

    inputs_by_unit: frozendict[RegimeName, tuple[jax.Array, ...]]
    """The placed arrays each open unit received."""

    pending_outputs: tuple[jax.Array, ...]
    """The period's committed output leaves so far."""

    generation: int
    """Advances with every change of the live set, so that a call-local residency
    ledger can reuse its measurement of an unchanged one."""

    @classmethod
    def open(
        cls,
        *,
        period: int,
        devices: tuple[jax.Device, ...],
        reads_by_unit: frozendict[RegimeName, tuple[ValueRead, ...]],
        release_enabled: bool,
        grouping: AgentGroupingRoute | None = None,
        code: int | None = None,
        stored_codes: tuple[int, ...] | None = None,
    ) -> PeriodSimulationReads:
        """Keep exact reader occurrences and count distinct pending regime units.

        With a `grouping` route, every agent of the period holds `code`, and a
        stored regime value carrying the grouping state is read through that
        code's block: the block is selected on the stored layout and only it is
        copied onto the agent devices. `stored_codes` are the codes a stored
        value holds along the state's axis; `None` means every code.
        """
        frozen_reads = frozendict(
            {unit: tuple(reads) for unit, reads in reads_by_unit.items()}
        )
        errors = tuple(
            f"Declared reader {read.source!r} does not belong to "
            f"period {period} and unit {unit!r}."
            for unit in in_message_order(frozen_reads)
            for read in frozen_reads[unit]
            if read.source.source_period != period or read.source.source_regime != unit
        )
        if errors:
            raise ExecutionPlanningError(format_messages(errors))
        return cls(
            devices=devices,
            reads_by_unit=frozen_reads,
            release_enabled=release_enabled,
            grouping=grouping,
            code=code,
            stored_codes=stored_codes,
            pending_units=frozenset(frozen_reads),
            registry=BufferRegistry(),
            consumers_by_key=frozendict(),
            committed_by_key=frozendict(),
            registered_keys=frozenset(),
            host_consumers=frozendict(),
            source_values=frozendict(),
            copied_values=frozendict(),
            inputs_by_unit=frozendict(),
            pending_outputs=(),
            generation=0,
        )

    def read(
        self,
        *,
        unit: RegimeName,
        read: ValueRead,
        value: jax.Array | ReadOnlyHostArray,
        before_transfer: BeforeValueTransfer | None = None,
    ) -> tuple[jax.Array, PeriodSimulationReads]:
        """Place a declared JAX value or read-only NumPy replay leaf on the devices.

        Returns the placed array and the reads holding it. A budgeted call passes
        `before_transfer`, its budget check run before a copy allocates; a NumPy
        replay leaf is then refused. A NumPy original is
        read-only, so it stays unchanged while its period is open. Its identity
        is retained without first materializing a default-device array.
        """
        self._check_open_unit(unit=unit)
        if read not in self.reads_by_unit[unit]:
            msg = f"Unit {unit!r} requested an undeclared value read: {read!r}."
            raise ExecutionPlanningError(msg)
        previous = self.source_values.get(read.target)
        if previous is not None and previous is not value:
            msg = f"The source array changed for value artifact {read.target!r}."
            raise ExecutionPlanningError(msg)
        if isinstance(value, np.ndarray):
            return self._read_host(
                unit=unit, read=read, value=value, budgeted=before_transfer is not None
            )
        required = simulation_value_sharding(
            stored_sharding=value.sharding, devices=self.devices
        )
        transfer = type_local_transfer(
            route=self.grouping,
            code=self.code,
            read=read,
            stored=value,
            required_sharding=required,
            stored_codes=self.stored_codes,
        )
        key = transfer_result_key(transfer=transfer)
        consumers_by_key = self.consumers_by_key
        if key not in consumers_by_key:
            consumers_by_key = consumers_by_key | {
                key: self._units_reading(target=read.target)
            }
        transfer = replace(
            transfer,
            reused_by_several_consumers=len(consumers_by_key[key]) > 1,
        )
        state = replace(
            self,
            consumers_by_key=consumers_by_key,
            source_values=self.source_values | {read.target: value},
            registry=self.registry.with_not_produced(tree=value),
            generation=self.generation + 1,
        )
        copied = state.copied_values.get(key)
        if copied is None:
            if not transfer.delivers_stored_buffer and before_transfer is not None:
                before_transfer(transfer=transfer, live_values=state.live_values)
            copied = apply_value_transfer(value=value, transfer=transfer)
            # A copy that occupies a buffer of the stored artifact's names no
            # buffer of its own to release; asking takes both arrays' buffer
            # identities, so this is where the read waits for its copy.
            owns_its_buffer = not shares_a_buffer(first=copied, second=value)
            state = replace(
                state,
                copied_values=state.copied_values | {key: copied},
                registered_keys=state.registered_keys | {key}
                if owns_its_buffer
                else state.registered_keys,
                registry=state.registry.with_registered(array=copied, artifact=key)
                if owns_its_buffer and not copied.is_deleted()
                else state.registry,
                generation=state.generation + 1,
            )
        return copied, state.with_input(unit=unit, copied=copied)

    def commit(
        self, *, unit: RegimeName, outputs: FootprintTree
    ) -> PeriodSimulationReads:
        """Retain the whole result/carry tree, then close this regime's reads.

        A device copy whose every declared consumer has now committed, and a
        host upload whose every reader has, is released — once every pending
        output is ready, never while any of its shards is declared a buffer no
        dispatch produced.
        """
        self._check_open_unit(unit=unit)
        registry = self.registry.with_passed_through(
            inputs=self.inputs_by_unit.get(unit, ()), outputs=outputs
        ).with_not_produced(tree=outputs)
        pending_outputs = (
            *self.pending_outputs,
            *(leaf for leaf in jax.tree.leaves(outputs) if isinstance(leaf, jax.Array)),
        )
        jax.block_until_ready(outputs)
        committed_by_key = self.committed_by_key
        for key, consumers in self.consumers_by_key.items():
            if unit not in consumers:
                continue
            index = committed_by_key.get(key, 0)
            committed_by_key = committed_by_key | {key: index + 1}
            if (
                index + 1 == len(consumers)
                and key in self.registered_keys
                and self.release_enabled
            ):
                registry = release_closed_artifacts(
                    ledger=_ClosedCopy(key=key),
                    registry=registry,
                    artifacts=(key,),
                    arrays_by_artifact=frozendict({key: self.copied_values[key]}),
                    pending_outputs=pending_outputs,
                    closing_dispatch=(key, index),
                    logger=_transfer_logger,
                ).registry
        host_consumers = self.host_consumers
        for key, remaining in self.host_consumers.items():
            if unit not in remaining:
                continue
            host_consumers = host_consumers | {key: remaining - {unit}}
            if remaining == {unit} and self.release_enabled:
                registry = release_closed_artifacts(
                    ledger=_ClosedCopy(key=key),
                    registry=registry,
                    artifacts=(key,),
                    arrays_by_artifact=frozendict({key: self.copied_values[key]}),
                    pending_outputs=pending_outputs,
                    closing_dispatch=unit,
                    logger=_logger,
                ).registry
        return replace(
            self,
            registry=registry,
            pending_outputs=pending_outputs,
            committed_by_key=committed_by_key,
            host_consumers=host_consumers,
            pending_units=self.pending_units - {unit},
            inputs_by_unit=frozendict(
                {
                    name: held
                    for name, held in self.inputs_by_unit.items()
                    if name != unit
                }
            ),
            generation=self.generation + 1,
        )

    @property
    def live_values(self) -> tuple[jax.Array, ...]:
        """Return the undeleted sources, copies and pending outputs.

        `generation` advances on every materialized read, completed transfer,
        publication and release, so a residency accountant can tell that the
        live set of a value with an unchanged generation is unchanged without
        walking it again.

        Identity deduplication removes repeated wrappers, leaving physical shard
        overlap to the residency accountant.
        """
        values = (
            *self.source_values.values(),  # noqa: MOR002 - identity-deduplicated live arrays for accounting
            *self.copied_values.values(),  # noqa: MOR002 - identity-deduplicated live arrays for accounting
            *self.pending_outputs,
        )
        return tuple(
            {  # noqa: MOR002 - identity-deduplicated live arrays for accounting
                id(value): value
                for value in values
                if isinstance(value, jax.Array) and not value.is_deleted()
            }.values()
        )

    def finish(self) -> None:
        """Wait for every committed output and require every unit to have committed.

        The caller drops this value afterwards, and with it every array
        reference the period held. Explicit deletion remains solely the
        successful unit's job; finishing never deletes an uncommitted input or
        an eager alias.
        """
        jax.block_until_ready(self.pending_outputs)
        if self.pending_units:
            msg = (
                "Simulation value reads have uncommitted units: "
                f"{tuple(sorted(self.pending_units))!r}."
            )
            raise ExecutionPlanningError(msg)

    def _read_host(
        self,
        *,
        unit: RegimeName,
        read: ValueRead,
        value: ReadOnlyHostArray,
        budgeted: bool,
    ) -> tuple[jax.Array, PeriodSimulationReads]:
        """Upload one replay leaf without inventing a stored device transfer."""
        if read.target.kind is not ValueArtifactKind.REPLAY_ARTIFACT_LEAF:
            raise ExecutionPlanningError("Host value reads require a replay artifact.")
        _validate_edge_identity(target=read.target, source=read.source)
        if budgeted:
            raise ExecutionPlanningError(
                "Host replay placement is not supported by the device-transfer "
                "budget callback; a host-allocation budget is required."
            )
        required = _host_replay_sharding(devices=self.devices)
        key = (read.target, required)
        copied = self.copied_values.get(key)
        state = self
        if copied is None:
            uploaded = jax.device_put(value, required, may_alias=False)
            # Aligned NumPy storage can alias a CPU upload despite may_alias=False.
            # Give each artifact its own ready device buffer before registration.
            copied = uploaded.copy()
            copied.block_until_ready()
            state = replace(
                self,
                registry=self.registry.with_registered(array=copied, artifact=key),
                host_consumers=self.host_consumers
                | {key: self._units_reading(target=read.target)},
                copied_values=self.copied_values | {key: copied},
            )
        state = replace(
            state,
            source_values=state.source_values | {read.target: value},
            generation=state.generation + 1,
        )
        return copied, state.with_input(unit=unit, copied=copied)

    def _units_reading(self, *, target: ValueArtifactAddress) -> frozenset[RegimeName]:
        """Return the pending units that declare a read of `target`."""
        return frozenset(
            candidate
            for candidate in self.pending_units
            if any(
                occurrence.target == target
                for occurrence in self.reads_by_unit[candidate]
            )
        )

    def with_input(
        self, *, unit: RegimeName, copied: jax.Array
    ) -> PeriodSimulationReads:
        """Keep `copied` among the unit's inputs until the unit commits."""
        return replace(
            self,
            inputs_by_unit=self.inputs_by_unit
            | {unit: (*self.inputs_by_unit.get(unit, ()), copied)},
        )

    def _check_open_unit(self, *, unit: RegimeName) -> None:
        """Require a declared unit whose single commit has not closed its reads."""
        if unit not in self.reads_by_unit:
            msg = f"Unknown simulation value-read unit {unit!r}."
            raise ExecutionPlanningError(msg)
        if unit not in self.pending_units:
            msg = f"Simulation value-read unit {unit!r} is already committed."
            raise ExecutionPlanningError(msg)


def _host_replay_sharding(*, devices: tuple[jax.Device, ...]) -> jax.sharding.Sharding:
    """Replicate a host artifact directly on the ordered agent destination."""
    if not devices:
        raise ValueError("Simulation value placement requires at least one device.")
    if len(devices) == 1:
        return jax.sharding.make_single_device_sharding(devices[0])
    mesh = jax.make_mesh(
        (len(devices),), ("X",), (jax.sharding.AxisType.Auto,), devices=devices
    )
    return jax.NamedSharding(mesh, jax.P())
