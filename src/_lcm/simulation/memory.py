"""Call-scoped known-buffer residency for forward execution.

The simulation loop owns the arrays. This scope retains only the current unit's
explicit transient roots; permanent inputs and published outputs are represented
by address metadata while their actual owners remain alive in the loop.

Each owner is measured once, when it is bound, and its spans are kept in a
call-local `OwnerLedger`. Every field assignment and every owner method advances the
ledger's epoch, so a merged union is reused only while the recorded ownership is
unchanged and admission always runs on the latest snapshot. Owners this scope does
not control — a period owner's materialized reads, a caller's transient tree — are
re-measured conservatively on every snapshot.
"""

import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

import jax

from _lcm.execution.value_transfer import ResolvedValueTransfer
from _lcm.simulation.host_operations import (
    ProfiledSimulationOperations,
    StaticArgument,
)
from _lcm.simulation.operand_placement import (
    place_simulation_arguments,
    placed_concrete_arguments,
)
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    OwnerLedger,
    measure_buffer_footprint,
    require_transfer_headroom,
    resident_bytes_by_device,
    union_buffer_footprints,
)
from _lcm.simulation.value_reads import PeriodSimulationReads
from _lcm.typing import (
    ArrayTree,
    FootprintTree,
    PytreeByPeriod,
    PytreeValue,
)
from lcm.typing import ReferenceName

# Fields already holding measured spans; the ledger binds them without a walk.
_LEDGER_FOOTPRINT_FIELDS = ("inputs", "outputs", "chunk_inputs")

# Fields holding live owner trees; assigning one measures it exactly once.
_LEDGER_TREE_FIELDS = ("unit_inputs", "derived", "parked")

# Owner-name family of the current unit's transient owners, released together.
_HELD_PREFIX = "held:"

type _Footprint = DeviceBufferFootprint

# Shared immutable metadata for an owner set holding no device payload.
_EMPTY_FOOTPRINT = DeviceBufferFootprint(spans=frozendict({}))


def _is_empty(*, tree: PytreeValue) -> bool:
    """Recognize the empty transient tree without touching a numeric leaf."""
    return type(tree) is tuple and len(tree) == 0


@dataclass(kw_only=True)
class SimulationMemory:
    """Account for retained originals, growing outputs and the current period."""

    budget_bytes: int
    devices: tuple[jax.Device, ...]
    agent_devices: tuple[jax.Device, ...]
    operations: ProfiledSimulationOperations
    inputs: DeviceBufferFootprint
    producers: ProfiledSimulationOperations = field(
        default_factory=ProfiledSimulationOperations, repr=False
    )
    """Executables of user-law producers; a Model passes its own owner."""
    axis_widths: frozendict[str, int] = field(default_factory=lambda: frozendict({}))
    outputs: DeviceBufferFootprint = field(
        default_factory=lambda: DeviceBufferFootprint(spans=frozendict({}))
    )
    chunk_inputs: DeviceBufferFootprint = field(
        default_factory=lambda: DeviceBufferFootprint(spans=frozendict({}))
    )
    unit_inputs: ArrayTree = ()
    derived: PytreeValue = ()
    parked: ArrayTree = ()
    """Carries of the chunks waiting for their turn in the current period."""
    period_owner: PeriodSimulationReads | None = None
    ledger: OwnerLedger = field(default_factory=OwnerLedger, repr=False)
    """Call-local span metadata for every owner this scope binds."""
    budget_note: str = ""
    """Clause a transfer refusal appends: where the budget came from and remedies."""

    def __post_init__(self) -> None:
        """Start the call's held, period and snapshot bookkeeping empty."""
        self._held: tuple[PytreeByPeriod, ...] = ()
        self._period_generation: int | None = None
        self._period_footprint = _EMPTY_FOOTPRINT
        self._period_stable = True
        self._snapshots: frozendict[
            tuple[jax.Device, ...] | None, tuple[tuple[int, int | None], _Footprint]
        ] = frozendict()
        # The dataclass assigned the owner fields before `ledger` existed, so bind
        # their initial values now; every later assignment goes through the hook.
        for name in (*_LEDGER_FOOTPRINT_FIELDS, *_LEDGER_TREE_FIELDS):
            setattr(self, name, getattr(self, name))

    # keyword-only-exempt: library-callback=object.__setattr__
    def __setattr__(self, name: str, value: object) -> None:
        """Advance the ownership epoch on every mutation of a tracked owner field.

        Direct field assignment is the established way several call sites rebind
        unit roots and entry inputs. Routing every one of them through the ledger
        keeps a future call site from silently reusing a stale union.
        """
        object.__setattr__(self, name, value)
        if "ledger" not in self.__dict__:
            return
        if name in _LEDGER_FOOTPRINT_FIELDS:
            self.ledger.bind(owner=name, footprint=cast("DeviceBufferFootprint", value))
        elif name in _LEDGER_TREE_FIELDS:
            tree = cast("PytreeValue", value)
            if name == "unit_inputs":
                # Rebinding the unit roots has always discarded the temporaries
                # held since the previous rebinding; release their owners too.
                self._held = ()
                self.ledger.release_prefix(prefix=_HELD_PREFIX)
            if _is_empty(tree=tree):
                # Releasing an owner set needs no measurement, only an epoch.
                self.ledger.bind(owner=name, footprint=_EMPTY_FOOTPRINT)
            else:
                self.ledger.measure(owner=name, tree=tree)
        elif name == "period_owner":
            self._period_generation = None
            self._period_footprint = _EMPTY_FOOTPRINT
            self._period_stable = True
            self.ledger.bump()

    @property
    def residency_epoch(self) -> tuple[int, int | None]:
        """Identify the current ownership epoch, including the period owner's."""
        return (self.ledger.epoch, self._period_generation)

    def snapshot(
        self,
        *,
        additional: PytreeValue = (),
        devices: tuple[jax.Device, ...] | None = None,
    ) -> DeviceBufferFootprint:
        """Drain known transfers and inventory the current explicit live roots."""
        period = self._period_snapshot()
        key = self.residency_epoch
        cached = self._snapshots.get(devices)
        if self._period_stable and cached is not None and cached[0] == key:
            combined = cached[1]
        else:
            base = self.ledger.union(devices=devices)
            combined = (
                base
                if not period.spans
                else union_buffer_footprints(footprints=(base, period), devices=devices)
            )
            if self._period_stable:
                self._snapshots = self._snapshots | {devices: (key, combined)}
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

    def set_chunk_inputs(self, *, tree: PytreeValue) -> None:
        """Replace a chunk's grids/params while its actual owners remain alive."""
        self.chunk_inputs = measure_buffer_footprint(tree=tree)

    def publish(self, *, tree: PytreeValue) -> None:
        """Record results whose actual owners survive the period."""
        self.outputs = union_buffer_footprints(
            footprints=(self.outputs, measure_buffer_footprint(tree=tree))
        )

    def replace_outputs(self, *, tree: FootprintTree) -> None:
        """Reset publication metadata after offload and release of the old owners."""
        self.outputs = measure_buffer_footprint(tree=tree)

    def set_derived(self, tree: PytreeValue) -> None:
        """Replace the current host adapter's live derived-input snapshot."""
        self.derived = tree

    def hold(self, tree: PytreeByPeriod) -> None:
        """Keep host intermediates alive and counted through the unit's commit.

        The owner joins the unit's live list and its spans are measured once here,
        so an admission check later in the same unit never re-walks it.
        """
        self._held = (*self._held, tree)
        self.ledger.measure(owner=f"{_HELD_PREFIX}{len(self._held)}", tree=tree)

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
    ) -> T:
        """Profile one pure host operation and own its ready result for this unit."""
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
        self.hold(tree=result)
        return result

    def close_unit(self) -> None:
        """Drop transient unit roots after whole-output readiness and publication."""
        self.unit_inputs = ()
        self.derived = ()

    def _period_snapshot(self) -> DeviceBufferFootprint:
        """Charge the period owner's live values, reusing only a proved generation.

        A period owner materializes reads, completes transfers and releases donated
        artifacts behind this scope. It is reused only while it publishes a
        `generation` that has not advanced; any other owner is re-measured.
        """
        owner = self.period_owner
        if owner is None:
            self._period_stable = True
            return _EMPTY_FOOTPRINT
        generation = getattr(owner, "generation", None)
        self._period_stable = generation is not None
        if self._period_stable and generation == self._period_generation:
            return self._period_footprint
        live_values = owner.live_values
        jax.block_until_ready(live_values)
        footprint = measure_buffer_footprint(tree=live_values)
        self._period_generation = generation
        self._period_footprint = footprint
        return footprint


def run_simulation_operation[T: PytreeValue](
    *,
    memory: SimulationMemory | None,
    function: Callable[..., T],
    arguments: frozendict[ReferenceName, PytreeValue],
    agent_arg_names: tuple[ReferenceName, ...] = (),
    static_arguments: frozendict[str, StaticArgument] = frozendict({}),
    agent_outputs: bool = False,
) -> T:
    """Execute a pure operation under the current optional workspace budget.

    Unbudgeted operations run eagerly, so an operand committed to one device,
    such as a grid's points, is first replicated onto the mesh of the agent
    rows it meets; JAX refuses to combine operands committed to different
    device sets.
    """
    if memory is None:
        return function(
            **_replicate_onto_agent_mesh(arguments=arguments), **static_arguments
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
) -> T:
    """Admit a model-owned producer with explicit dynamic operands and owners.

    `owner` caches the executable, by default `memory.producers`; a producer that
    chunk admission profiles passes the runtime's operations, which hold it.
    Unbudgeted producers run eagerly and place their operands as unbudgeted
    operations do, see `run_simulation_operation`.
    """
    if memory is None:
        return function(**_replicate_onto_agent_mesh(arguments=arguments))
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
    memory.hold(tree=result)
    return cast("T", result)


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
_REPLICAS: dict[  # noqa: IMM001, IMM004 - cache: process-wide replicas keyed by source buffer, dropped with it by a weakref callback; no lock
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
    _REPLICAS[key] = (
        weakref.ref(leaf, lambda _: _REPLICAS.pop(key, None)),
        replica,
    )
    return replica
