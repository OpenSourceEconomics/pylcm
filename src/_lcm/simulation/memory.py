"""Call-scoped known-buffer residency for forward execution.

The simulation loop owns the arrays. This scope retains only the current unit's
explicit transient roots; permanent inputs and published outputs are represented
by address metadata while their actual owners remain alive in the loop.

The memory is a value: every change of ownership returns the next memory, which
its caller rebinds. Each owner is measured once, when it is bound, and its spans
are kept in the memory's `OwnerLedger`, which carries their merged union. The
period's value reads are measured each time they change, and a caller's
transient tree on every snapshot.
"""

import weakref
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import cast

import jax

from _lcm.execution.core_program import CoreArguments, ValueRead
from _lcm.execution.value_transfer import ResolvedValueTransfer
from _lcm.simulation.host_operations import (
    ProfiledSimulationOperations,
    StaticArgument,
)
from _lcm.simulation.operand_placement import (
    place_simulation_arguments,
    placed_concrete_arguments,
)
from _lcm.simulation.program_types import SimulationPrograms
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    OwnerLedger,
    declared_bytes_by_device,
    measure_buffer_footprint,
    require_transfer_headroom,
    resident_bytes_by_device,
    union_buffer_footprints,
)
from _lcm.simulation.runtime import (
    SimulationDispatchContext,
    SimulationRuntime,
    execute_simulation_program,
    simulation_family_program,
)
from _lcm.simulation.value_reads import PeriodSimulationReads
from _lcm.solution.host_values import _RecentDeviceCopies
from _lcm.typing import (
    ArrayTree,
    FootprintTree,
    PytreeByPeriod,
    PytreeValue,
    ReadOnlyHostArray,
    RegimeName,
)
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import ReferenceName

# Owner-name family of the current unit's transient owners, released together.
_HELD_PREFIX = "held:"

# Shared immutable metadata for an owner set holding no device payload.
_EMPTY_FOOTPRINT = DeviceBufferFootprint(spans=frozendict({}))


def _is_empty(*, tree: PytreeValue) -> bool:
    """Recognize the empty transient tree without touching a numeric leaf."""
    return type(tree) is tuple and len(tree) == 0


@dataclass(frozen=True, kw_only=True)
class SimulationMemory:
    """Account for retained originals, growing outputs and the current period.

    A value: build it with `open`; every change of ownership returns the next
    memory, which the caller rebinds. The fields holding trees keep their arrays
    alive for as long as the memory value that holds them; the ledger holds
    only their measured spans.
    """

    budget_bytes: int
    devices: tuple[jax.Device, ...]
    agent_devices: tuple[jax.Device, ...]
    operations: ProfiledSimulationOperations
    producers: ProfiledSimulationOperations = field(repr=False)
    """Executables of user-law producers; a Model passes its own owner."""
    axis_widths: frozendict[str, int]
    budget_note: str
    """Clause a transfer refusal appends: where the budget came from and remedies."""
    inputs: DeviceBufferFootprint
    outputs: DeviceBufferFootprint
    chunk_inputs: DeviceBufferFootprint
    unit_inputs: ArrayTree
    derived: PytreeValue
    parked: ArrayTree
    """Carries of the chunks waiting for their turn in the current period."""
    held: tuple[PytreeByPeriod, ...]
    """Host intermediates kept alive and counted through the unit's commit."""
    reads: PeriodSimulationReads | None
    """The current period's value reads, as they stand."""
    period: DeviceBufferFootprint
    """The measured live values of `reads`."""
    ledger: OwnerLedger = field(repr=False)
    """Call-local span metadata for every owner this memory binds."""
    view_copies: tuple[_RecentDeviceCopies, ...] = ()
    """Device copies the read-through views of stored values and policies keep.

    They change with every read, so each snapshot measures them anew."""

    @classmethod
    def open(
        cls,
        *,
        budget_bytes: int,
        devices: tuple[jax.Device, ...],
        agent_devices: tuple[jax.Device, ...],
        operations: ProfiledSimulationOperations,
        inputs: DeviceBufferFootprint,
        producers: ProfiledSimulationOperations | None = None,
        axis_widths: frozendict[str, int] = frozendict({}),
        budget_note: str = "",
        view_copies: tuple[_RecentDeviceCopies, ...] = (),
    ) -> SimulationMemory:
        """Start a call's accounting with only its entry inputs bound.

        Without `producers`, user-law producers get an executable owner of
        their own.
        """
        return cls(
            budget_bytes=budget_bytes,
            devices=devices,
            agent_devices=agent_devices,
            operations=operations,
            producers=ProfiledSimulationOperations()
            if producers is None
            else producers,
            axis_widths=axis_widths,
            budget_note=budget_note,
            inputs=inputs,
            outputs=_EMPTY_FOOTPRINT,
            chunk_inputs=_EMPTY_FOOTPRINT,
            unit_inputs=(),
            derived=(),
            parked=(),
            held=(),
            reads=None,
            period=_EMPTY_FOOTPRINT,
            ledger=OwnerLedger.open(projections=(devices,)).with_bound(
                owner="inputs", footprint=inputs
            ),
            view_copies=view_copies,
        )

    def snapshot(
        self,
        *,
        additional: PytreeValue = (),
        devices: tuple[jax.Device, ...] | None = None,
    ) -> DeviceBufferFootprint:
        """Inventory the current explicit live roots, and `additional` afresh."""
        base = self.ledger.union(devices=devices)
        moving = tuple(
            footprint
            for footprint in (
                self.period,
                *(
                    measure_buffer_footprint(tree=copies.device_arrays())
                    for copies in self.view_copies
                ),
            )
            if footprint.spans
        )
        combined = (
            base
            if not moving
            else union_buffer_footprints(footprints=(base, *moving), devices=devices)
        )
        if _is_empty(tree=additional):
            return combined
        jax.block_until_ready(additional)
        return union_buffer_footprints(
            footprints=(combined, measure_buffer_footprint(tree=additional)),
            devices=devices,
        )

    def budget_snapshot(self, *, additional: PytreeValue = ()) -> DeviceBufferFootprint:
        """Read current live roots while projecting retained admission metadata."""
        return self.snapshot(additional=additional, devices=self.devices)

    def with_inputs(self, *, footprint: DeviceBufferFootprint) -> SimulationMemory:
        """Return the memory charging `footprint` as the call's entry inputs."""
        return replace(
            self,
            inputs=footprint,
            ledger=self.ledger.with_bound(owner="inputs", footprint=footprint),
        )

    def with_chunk_inputs(self, *, tree: PytreeValue) -> SimulationMemory:
        """Replace a chunk's grids/params while their actual owners remain alive."""
        footprint = measure_buffer_footprint(tree=tree)
        return replace(
            self,
            chunk_inputs=footprint,
            ledger=self.ledger.with_bound(owner="chunk_inputs", footprint=footprint),
        )

    def with_published(self, *, tree: PytreeValue) -> SimulationMemory:
        """Record results whose actual owners survive the period."""
        footprint = union_buffer_footprints(
            footprints=(self.outputs, measure_buffer_footprint(tree=tree))
        )
        return replace(
            self,
            outputs=footprint,
            ledger=self.ledger.with_bound(owner="outputs", footprint=footprint),
        )

    def with_outputs(self, *, tree: FootprintTree) -> SimulationMemory:
        """Reset publication metadata after offload and release of the old owners."""
        footprint = measure_buffer_footprint(tree=tree)
        return replace(
            self,
            outputs=footprint,
            ledger=self.ledger.with_bound(owner="outputs", footprint=footprint),
        )

    def with_unit_inputs(self, *, tree: ArrayTree) -> SimulationMemory:
        """Return the memory owning `tree` as the unit's roots.

        New unit roots discard the temporaries held since the previous roots.
        """
        return replace(
            self,
            unit_inputs=tree,
            held=(),
            ledger=_with_tree(
                ledger=self.ledger,
                owner="unit_inputs",
                tree=tree,
                without_prefix=_HELD_PREFIX,
            ),
        )

    def with_derived(self, *, tree: PytreeValue) -> SimulationMemory:
        """Replace the current host adapter's live derived-input snapshot."""
        return replace(
            self,
            derived=tree,
            ledger=_with_tree(ledger=self.ledger, owner="derived", tree=tree),
        )

    def with_parked(self, *, tree: ArrayTree) -> SimulationMemory:
        """Return the memory owning the carries of the waiting chunks."""
        return replace(
            self,
            parked=tree,
            ledger=_with_tree(ledger=self.ledger, owner="parked", tree=tree),
        )

    def with_held(self, *, tree: PytreeByPeriod) -> SimulationMemory:
        """Keep host intermediates alive and counted through the unit's commit.

        The owner joins the unit's live list and its spans are measured once here,
        so an admission check later in the same unit never re-walks it.
        """
        held = (*self.held, tree)
        return replace(
            self,
            held=held,
            ledger=self.ledger.with_measured(
                owner=f"{_HELD_PREFIX}{len(held)}", tree=tree
            ),
        )

    def with_unit_closed(self) -> SimulationMemory:
        """Drop transient unit roots after whole-output readiness and publication."""
        return self.with_unit_inputs(tree=()).with_derived(tree=())

    def with_reads(self, *, reads: PeriodSimulationReads | None) -> SimulationMemory:
        """Return the memory charging the live values of the period's `reads`.

        Every value a read places is ready once the read returns, and every output
        a commit retains is ready once the commit returns, so measuring them here
        waits for nothing the reads have not already waited for.
        """
        if reads is None:
            return replace(self, reads=None, period=_EMPTY_FOOTPRINT)
        live_values = reads.live_values
        jax.block_until_ready(live_values)
        return replace(
            self, reads=reads, period=measure_buffer_footprint(tree=live_values)
        )

    def before_transfer(
        self, *, transfer: ResolvedValueTransfer, live_values: tuple[jax.Array, ...]
    ) -> None:
        """Check new copy and scratch storage before the physical transfer starts."""
        cost = transfer.cost
        required_devices = transfer.source_sharding.device_set
        participating_devices = required_devices | transfer.stored_sharding.device_set
        require_transfer_headroom(
            live=self.budget_snapshot(additional=live_values),
            destination_bytes=frozendict.fromkeys(
                required_devices, cost.per_device_bytes
            ),
            scratch_bytes=frozendict.fromkeys(
                participating_devices, cost.temporary_bytes
            ),
            budget_bytes=self.budget_bytes,
            devices=self.devices,
            budget_note=self.budget_note,
        )

    def before_placement(self, *, arrays: tuple[jax.ShapeDtypeStruct, ...]) -> None:
        """Check that `arrays` fit beside the live roots before any is allocated.

        They are placed one after the other, so all of them and the transfer
        scratch of the largest one are live at once.
        """
        singles = tuple(
            declared_bytes_by_device(arrays=(array,), devices=self.devices)
            for array in arrays
        )
        require_transfer_headroom(
            live=self.budget_snapshot(),
            destination_bytes=declared_bytes_by_device(
                arrays=arrays, devices=self.devices
            ),
            scratch_bytes=frozendict(
                {
                    device: max((single[device] for single in singles), default=0)
                    for device in self.devices
                }
            ),
            budget_bytes=self.budget_bytes,
            devices=self.devices,
            budget_note=self.budget_note,
        )

    def check_resident(self) -> None:
        """Refuse an already-infeasible known-buffer inventory."""
        require_transfer_headroom(
            live=self.budget_snapshot(),
            destination_bytes=frozendict({}),
            scratch_bytes=frozendict({}),
            budget_bytes=self.budget_bytes,
            devices=self.devices,
            budget_note=self.budget_note,
        )

    def run[T: PytreeValue](
        self,
        *,
        function: Callable[..., T],
        arguments: frozendict[ReferenceName, PytreeValue],
        agent_arg_names: tuple[ReferenceName, ...] = (),
        static_arguments: frozendict[str, StaticArgument] = frozendict({}),
        agent_outputs: bool = False,
    ) -> tuple[T, SimulationMemory]:
        """Profile one pure host operation; return it with the memory holding it."""
        result = cast(
            "T",
            self.operations.dispatch(
                function=function,
                arguments=arguments,
                agent_arg_names=agent_arg_names,
                static_arguments=static_arguments,
                agent_outputs=agent_outputs,
                devices=self.agent_devices,
                live_footprint=self.budget_snapshot,
                budget_devices=self.devices,
                budget_bytes=self.budget_bytes,
            ),
        )
        return result, self.with_held(tree=result)


def _with_tree(
    *,
    ledger: OwnerLedger,
    owner: str,
    tree: PytreeValue,
    without_prefix: str | None = None,
) -> OwnerLedger:
    """Bind one owner tree, measuring it unless it is the empty tree."""
    if _is_empty(tree=tree):
        # Releasing an owner set needs no measurement.
        return ledger.with_bound(
            owner=owner, footprint=_EMPTY_FOOTPRINT, without_prefix=without_prefix
        )
    return ledger.with_measured(owner=owner, tree=tree, without_prefix=without_prefix)


def read_value(
    *,
    reads: PeriodSimulationReads,
    memory: SimulationMemory | None,
    unit: RegimeName,
    read: ValueRead,
    value: jax.Array | ReadOnlyHostArray,
) -> tuple[jax.Array, PeriodSimulationReads, SimulationMemory | None]:
    """Place one declared value read; return it with the next reads and memory.

    A budgeted read checks its copy against the memory as it stands, and the
    returned memory charges the reads that now hold the copy.
    """
    array, reads = reads.read(
        unit=unit,
        read=read,
        value=value,
        before_transfer=None if memory is None else memory.before_transfer,
    )
    return array, reads, None if memory is None else memory.with_reads(reads=reads)


def commit_reads(
    *,
    reads: PeriodSimulationReads,
    memory: SimulationMemory | None,
    unit: RegimeName,
    outputs: FootprintTree,
) -> tuple[PeriodSimulationReads, SimulationMemory | None]:
    """Close one unit's reads; return the next reads and the memory charging them."""
    reads = reads.commit(unit=unit, outputs=outputs)
    return reads, None if memory is None else memory.with_reads(reads=reads)


def execute_unit_program(
    *,
    programs: SimulationPrograms,
    family: str,
    period: int,
    arguments: CoreArguments,
    n_agents: int,
    memory: SimulationMemory | None,
) -> tuple[PytreeValue, SimulationMemory | None]:
    """Dispatch one family's program; return its output and the memory holding it.

    A budgeted dispatch is admitted against the memory as it stands, finished
    before the next one, and its output is held until the unit closes.
    """
    if memory is None:
        return (
            execute_simulation_program(
                programs=programs,
                family=family,
                period=period,
                arguments=arguments,
                n_agents=n_agents,
            ),
            None,
        )
    runtime = programs.executor
    if not isinstance(runtime, SimulationRuntime):
        msg = "A budgeted simulation unit dispatches through its runtime."
        raise ExecutionPlanningError(msg)
    budgeted = runtime.execution.device_memory_bytes is not None
    result = runtime.dispatch(
        program=simulation_family_program(
            programs=programs, family=family, period=period
        ),
        arguments=arguments,
        period=period,
        n_agents=n_agents,
        residency=SimulationDispatchContext(
            live_footprint=memory.budget_snapshot,
            budget_devices=memory.devices,
            axis_widths=memory.axis_widths,
        )
        if budgeted
        else None,
    )
    if not budgeted:
        return result, memory
    return result, memory.with_held(tree=result)


def run_simulation_operation[T: PytreeValue](
    *,
    memory: SimulationMemory | None,
    function: Callable[..., T],
    arguments: frozendict[ReferenceName, PytreeValue],
    agent_arg_names: tuple[ReferenceName, ...] = (),
    static_arguments: frozendict[str, StaticArgument] = frozendict({}),
    agent_outputs: bool = False,
) -> tuple[T, SimulationMemory | None]:
    """Execute a pure operation; return it with the memory holding it.

    Unbudgeted operations run eagerly, so an operand committed to one device,
    such as a grid's points, is first replicated onto the mesh of the agent
    rows it meets; JAX refuses to combine operands committed to different
    device sets.
    """
    if memory is None:
        return (
            function(
                **_replicate_onto_agent_mesh(arguments=arguments), **static_arguments
            ),
            None,
        )
    return memory.run(
        function=function,
        arguments=arguments,
        agent_arg_names=agent_arg_names,
        static_arguments=static_arguments,
        agent_outputs=agent_outputs,
    )


def run_simulation_producer[T: PytreeValue](
    *,
    memory: SimulationMemory | None,
    function: Callable[..., T],
    arguments: frozendict[ReferenceName, PytreeValue],
    owner: ProfiledSimulationOperations | None = None,
) -> tuple[T, SimulationMemory | None]:
    """Admit a model-owned producer; return it with the memory holding it.

    `owner` caches the executable, by default `memory.producers`; a producer that
    chunk admission profiles passes the runtime's operations, which hold it.
    Unbudgeted producers run eagerly and place their operands as unbudgeted
    operations do, see `run_simulation_operation`.
    """
    if memory is None:
        return function(**_replicate_onto_agent_mesh(arguments=arguments)), None
    placed = placed_concrete_arguments(
        placed=place_simulation_arguments(
            arguments=arguments,
            # Validation cohorts may have any size, including fewer rows than
            # devices. Replicate them like the preflight gather, whose output is
            # unpadded.
            agent_arg_names=(),
            value_reads=(),
            devices=memory.agent_devices,
            budget_bytes=memory.budget_bytes,
            live_footprint=memory.snapshot(),
            budget_devices=memory.devices,
        )
    )
    argument_buffers = measure_buffer_footprint(tree=placed)
    live = memory.snapshot(additional=(arguments, placed))
    external = resident_bytes_by_device(
        live=live, arguments=argument_buffers, devices=memory.agent_devices
    )
    executable = (memory.producers if owner is None else owner).admit_producer(
        function=function,
        arguments=jax.tree.map(
            lambda value: jax.ShapeDtypeStruct(
                value.shape,
                value.dtype,
                sharding=value.sharding,
                weak_type=getattr(value, "weak_type", False),
            ),
            placed,
        ),
        devices=memory.agent_devices,
        output_sharding=None,
        budget_bytes=memory.budget_bytes,
        resident_bytes=max(external.values()),
    )
    result = executable(**placed)
    jax.block_until_ready(result)
    return cast("T", result), memory.with_held(tree=result)


def _replicate_onto_agent_mesh(
    *, arguments: frozendict[ReferenceName, PytreeValue]
) -> frozendict[ReferenceName, PytreeValue]:
    """Replicate single-device operands onto the one mesh sharding the others.

    Arguments are returned unchanged unless exactly one multi-device mesh
    places some of them; operands already on that mesh's devices keep their
    placement, and so do uncommitted operands, which JAX places itself. Each
    operand is replicated once per mesh while it lives, see `_replica_on_mesh`.
    """
    leaves = [
        leaf for leaf in jax.tree.leaves(arguments) if isinstance(leaf, jax.Array)
    ]
    meshes = {
        leaf.sharding.mesh
        for leaf in leaves
        if isinstance(leaf.sharding, jax.NamedSharding)
        and len(leaf.sharding.device_set) > 1
    }
    if len(meshes) != 1:
        return arguments
    (mesh,) = meshes
    devices = set(mesh.devices.flat)
    replicated = jax.NamedSharding(mesh, jax.P())

    def place(leaf: PytreeValue) -> PytreeValue:
        if (
            isinstance(leaf, jax.Array)
            and leaf.committed
            and leaf.sharding.device_set != devices
        ):
            return _replica_on_mesh(leaf=leaf, sharding=replicated)
        return leaf

    return jax.tree.map(place, arguments)


# Goes when jax#42433 is fixed, or when the model places its own long-lived
# operands once, so no call copies them again.
_REPLICAS: dict[  # noqa: IMM001 - cache: process-wide replicas keyed by source buffer, dropped with it by a weakref callback; no lock
    tuple[int, jax.NamedSharding], tuple[weakref.ref[jax.Array], jax.Array]
] = {}


def _replica_on_mesh(*, leaf: jax.Array, sharding: jax.NamedSharding) -> jax.Array:
    """Return the replica of `leaf` under `sharding`, copying it only once.

    On GPU every copy of a buffer to other devices leaves a usage event on the
    source that is freed only with the source
    (https://github.com/jax-ml/jax/issues/42433), so repeatedly copying a
    long-lived operand such as a grid's points grows host memory without bound.
    The replica is kept for as long as `leaf` lives and dropped with it; the cache
    never keeps `leaf` alive.
    """
    key = (id(leaf), sharding)
    cached = _REPLICAS.get(key)
    if cached is not None and cached[0]() is leaf and not cached[1].is_deleted():
        return cached[1]
    replica = jax.device_put(leaf, sharding)
    _REPLICAS[key] = (  # noqa: IMM008 - cache: process-wide replicas keyed by source buffer
        weakref.ref(leaf, lambda _: _REPLICAS.pop(key, None)),
        replica,
    )
    return replica
