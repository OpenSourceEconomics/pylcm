"""Period-local ownership of the solved values read by simulation dispatches.

NumPy replay originals are uploaded directly to the ordered agent layout and
kept unchanged. Their independent device copies share the normal output-alias
guards and last-unit release barrier. Host uploads are explicitly unsupported
when the owner has only a device-transfer budget callback.
"""

import logging
from collections.abc import Hashable
from dataclasses import replace
from typing import Protocol, runtime_checkable

import jax
import numpy as np

from _lcm.execution.core_program import ValueRead
from _lcm.execution.liveness import PlannedInputLiveness
from _lcm.execution.scheduler import (
    BufferRegistry,
    PeriodTransferCache,
    release_closed_artifacts,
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
from lcm.exceptions import ExecutionPlanningError

type _CopyKey = tuple[Hashable, Hashable]

_logger = logging.getLogger(__name__)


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


class PeriodSimulationReads:
    """Acquire value arguments and close one entire active regime at a time."""

    def __init__(
        self,
        *,
        period: int,
        devices: tuple[jax.Device, ...],
        reads_by_unit: frozendict[RegimeName, tuple[ValueRead, ...]],
        release_enabled: bool,
        before_transfer: BeforeValueTransfer | None = None,
        grouping: AgentGroupingRoute | None = None,
        code: int | None = None,
        stored_codes: tuple[int, ...] | None = None,
    ) -> None:
        """Keep exact reader occurrences and count distinct pending regime units.

        With a `grouping` route, every agent of the period holds `code`, and a
        stored regime value carrying the grouping state is read through that
        code's block: the block is selected on the stored layout and only it is
        copied onto the agent devices. `stored_codes` are the codes a stored
        value holds along the state's axis; `None` means every code.
        """
        self._devices = devices
        self._grouping = grouping
        self._code = code
        self._stored_codes = stored_codes
        self._reads_by_unit = frozendict(
            {unit: tuple(reads) for unit, reads in reads_by_unit.items()}
        )
        for unit, reads in self._reads_by_unit.items():
            for read in reads:
                if (
                    read.source.source_period != period
                    or read.source.source_regime != unit
                ):
                    msg = (
                        f"Declared reader {read.source!r} does not belong to "
                        f"period {period} and unit {unit!r}."
                    )
                    raise ExecutionPlanningError(msg)
        self._finished = False
        self._pending_units = frozenset(reads_by_unit)
        self._release_enabled = release_enabled
        self._before_transfer = before_transfer
        # A registry value this owner alone holds, rebound to what each change
        # returns; no cache or release keeps a reference to it.
        self._registry = BufferRegistry()
        self._caches: frozendict[_CopyKey, PeriodTransferCache] = frozendict()
        self._units_by_key: frozendict[_CopyKey, frozenset[RegimeName]] = frozendict()
        self._source_values: frozendict[
            ValueArtifactAddress, jax.Array | ReadOnlyHostArray
        ] = frozendict()
        self._copied_values: frozendict[_CopyKey, jax.Array] = frozendict()
        self._host_ledgers: frozendict[
            _CopyKey, PlannedInputLiveness[RegimeName, _CopyKey]
        ] = frozendict()
        self._inputs_by_unit: frozendict[RegimeName, tuple[jax.Array, ...]] = (
            frozendict()
        )
        # Advances on every ownership mutation below so that a call-local
        # residency ledger can reuse this owner's measured spans.
        self.generation = 0
        # The period's committed outputs; one unit's leaves are added per commit.
        self._pending_outputs: tuple[jax.Array, ...] = ()

    def read(
        self,
        *,
        unit: RegimeName,
        read: ValueRead,
        value: jax.Array | ReadOnlyHostArray,
    ) -> jax.Array:
        """Place a declared JAX value or read-only NumPy replay leaf on the devices.

        A NumPy original is read-only, so it stays unchanged while its period is
        open. Its identity is retained without first materializing a
        default-device array.
        """
        self._check_open_unit(unit=unit)
        if read not in self._reads_by_unit[unit]:
            msg = f"Unit {unit!r} requested an undeclared value read: {read!r}."
            raise ExecutionPlanningError(msg)
        previous = self._source_values.get(read.target)
        if previous is not None and previous is not value:
            msg = f"The source array changed for value artifact {read.target!r}."
            raise ExecutionPlanningError(msg)
        if isinstance(value, np.ndarray):
            return self._read_host(unit=unit, read=read, value=value)
        required = simulation_value_sharding(
            stored_sharding=value.sharding, devices=self._devices
        )
        transfer = type_local_transfer(
            route=self._grouping,
            code=self._code,
            read=read,
            stored=value,
            required_sharding=required,
            stored_codes=self._stored_codes,
        )
        key = transfer_result_key(transfer=transfer)
        cache = self._caches.get(key)
        if cache is None:
            units = frozenset(
                candidate
                for candidate in self._pending_units
                if any(
                    occurrence.target == read.target
                    for occurrence in self._reads_by_unit[candidate]
                )
            )
            self._units_by_key = self._units_by_key | {key: units}
            cache = PeriodTransferCache(
                consumer_counts=frozendict({key: len(units)}),
                release_enabled=self._release_enabled,
            )
            self._caches = self._caches | {key: cache}
        transfer = replace(
            transfer,
            reused_by_several_consumers=len(self._units_by_key[key]) > 1,
        )
        self._source_values = self._source_values | {read.target: value}
        self.generation += 1
        self._registry = self._registry.with_not_produced(tree=value)
        copied = cache.get(transfer=transfer)
        if copied is None:
            if (
                not transfer.delivers_stored_buffer
                and self._before_transfer is not None
            ):
                self._before_transfer(transfer=transfer, live_values=self.live_values)
            copied = apply_value_transfer(value=value, transfer=transfer)
            cache.put(transfer=transfer, array=copied, stored=value)
            self._registry = cache.registered_into(registry=self._registry)
            self._copied_values = self._copied_values | {key: copied}
            self.generation += 1
        self._add_input(unit=unit, copied=copied)
        return copied

    def commit(self, *, unit: RegimeName, outputs: FootprintTree) -> None:
        """Retain the whole result/carry tree before closing this regime's reads."""
        self._check_open_unit(unit=unit)
        self._registry = self._registry.with_passed_through(
            inputs=self._inputs_by_unit.get(unit, ()), outputs=outputs
        ).with_not_produced(tree=outputs)
        self._pending_outputs = (
            *self._pending_outputs,
            *(leaf for leaf in jax.tree.leaves(outputs) if isinstance(leaf, jax.Array)),
        )
        jax.block_until_ready(outputs)
        for key, cache in self._caches.items():
            if unit in self._units_by_key[key]:
                self._registry = cache.commit_consumer(
                    key=key,
                    pending_outputs=self._pending_outputs,
                    registry=self._registry,
                ).registry
        for key, ledger in self._host_ledgers.items():
            if unit in ledger.pending_dispatches:
                closed = ledger.commit_successful_dispatch(dispatch=unit)
                if self._release_enabled:
                    self._registry = release_closed_artifacts(
                        ledger=ledger,
                        registry=self._registry,
                        artifacts=closed,
                        arrays_by_artifact=frozendict({key: self._copied_values[key]}),
                        pending_outputs=self._pending_outputs,
                        closing_dispatch=unit,
                        logger=_logger,
                    ).registry
        self._pending_units = self._pending_units - {unit}
        self._inputs_by_unit = frozendict(
            {name: held for name, held in self._inputs_by_unit.items() if name != unit}
        )
        self.generation += 1

    @property
    def live_values(self) -> tuple[jax.Array, ...]:
        """Return a transient view of undeleted sources, copies and pending outputs.

        `generation` advances on every materialized read, completed transfer,
        publication, donation and release below, so a residency accountant can tell
        that this owner's live set is unchanged without walking it again.

        Identity deduplication removes repeated wrappers, leaving physical shard
        overlap to the residency accountant. No snapshot is cached here; callers
        must not retain it beyond their immediate accounting or readiness check.
        """
        values = (
            *self._source_values.values(),
            *self._copied_values.values(),
            *self._pending_outputs,
        )
        return tuple(
            {  # noqa: MOR002 - identity-deduplicated live arrays for accounting
                id(value): value
                for value in values
                if isinstance(value, jax.Array) and not value.is_deleted()
            }.values()
        )

    def finish(self) -> None:
        """Verify every commit and discard concrete references, including on error.

        An incomplete scope reports its missing units after dropping its local
        wrappers. Explicit deletion remains solely the successful unit's job;
        cleanup never manually deletes an uncommitted input or eager alias.
        """
        self._finished = True
        self.generation += 1
        try:
            jax.block_until_ready(self._pending_outputs)
            if self._pending_units:
                msg = (
                    "Simulation value reads have uncommitted units: "
                    f"{tuple(sorted(self._pending_units))!r}."
                )
                raise ExecutionPlanningError(msg)
        finally:
            self._caches = frozendict()
            self._source_values = frozendict()
            self._copied_values = frozendict()
            self._host_ledgers = frozendict()
            self._inputs_by_unit = frozendict()
            self._pending_outputs = ()
            self._before_transfer = None

    def _read_host(
        self, *, unit: RegimeName, read: ValueRead, value: ReadOnlyHostArray
    ) -> jax.Array:
        """Upload one replay leaf without inventing a stored device transfer."""
        if read.target.kind is not ValueArtifactKind.REPLAY_ARTIFACT_LEAF:
            raise ExecutionPlanningError("Host value reads require a replay artifact.")
        _validate_edge_identity(target=read.target, source=read.source)
        if self._before_transfer is not None:
            raise ExecutionPlanningError(
                "Host replay placement is not supported by the device-transfer "
                "budget callback; a host-allocation budget is required."
            )
        required = _host_replay_sharding(devices=self._devices)
        key = (read.target, required)
        copied = self._copied_values.get(key)
        if copied is None:
            units = tuple(
                candidate
                for candidate in self._pending_units
                if any(
                    occurrence.target == read.target
                    for occurrence in self._reads_by_unit[candidate]
                )
            )
            ledger: PlannedInputLiveness[RegimeName, _CopyKey] = PlannedInputLiveness(
                dispatch_accesses=frozendict(dict.fromkeys(units, (key,)))
            )
            uploaded = jax.device_put(value, required, may_alias=False)
            # Aligned NumPy storage can alias a CPU upload despite may_alias=False.
            # Give each artifact its own ready device buffer before registration.
            copied = uploaded.copy()
            copied.block_until_ready()
            self._registry = self._registry.with_registered(array=copied, artifact=key)
            self._host_ledgers = self._host_ledgers | {key: ledger}
            self._copied_values = self._copied_values | {key: copied}
        self._source_values = self._source_values | {read.target: value}
        self.generation += 1
        self._add_input(unit=unit, copied=copied)
        return copied

    def _add_input(self, *, unit: RegimeName, copied: jax.Array) -> None:
        """Keep `copied` among the unit's inputs until the unit commits."""
        self._inputs_by_unit = self._inputs_by_unit | {
            unit: (*self._inputs_by_unit.get(unit, ()), copied)
        }

    def _check_open_unit(self, *, unit: RegimeName) -> None:
        """Require a declared unit whose single commit has not closed its reads."""
        if self._finished:
            msg = "The simulation value-read period is already finished."
            raise ExecutionPlanningError(msg)
        if unit not in self._reads_by_unit:
            msg = f"Unknown simulation value-read unit {unit!r}."
            raise ExecutionPlanningError(msg)
        if unit not in self._pending_units:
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
