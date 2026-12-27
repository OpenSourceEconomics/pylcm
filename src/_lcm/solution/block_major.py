"""Block-major lifetime execution: one invariant component at a time.

Under `InvariantBlockSchedule.BLOCK_MAJOR`, a model whose every non-terminal
regime carries the blocked state is solved one *component* — one code of that
state — at a time. A component runs through the ordinary backward-induction
engine on a view of the canonical regimes in which the state's grid holds only
that code, so every period of the component is solved before the next code
starts:

- `component_regimes` narrows each regime's grid of the state to the
  component's code, and each bound program to the one evaluating that code, at
  position zero of the component's values. Nothing else of a regime changes:
  functions, parameters, transitions, grids, labels and fingerprints are the
  model's own, and the code keeps its value. A terminal regime without the
  state is not narrowed: every component solves it whole, to the same value.
- `ComponentSchedule` runs one component through `backward_induction.solve`,
  sharing the model's `ExecutableCache` across components and solves. Each
  component reuses the programs already compiled for its lowering keys.
- `RetainedComponentValues` copies a finished component's values to the host
  and deletes its device buffers. Its `ComponentCoverage` publishes a complete
  result only once every code is covered exactly once over the whole solved
  domain, and its value store assembles one value, on the layout the
  period-major solve publishes, only when that value is read.

Forward simulation reads a component's values through a `ComponentValueSource`:
`SolvingComponentValues` solves each component as its agents are simulated,
and `UploadedComponentValues` places a retained component back on the device.

A component job solves a selection of the codes: the solve or simulation it
starts passes those codes to the one schedule it builds. A selected schedule
retains its codes on the host and never publishes a result; its simulation
holds the rows of its codes' agents alone.
"""

import copy
import dataclasses
import json
import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.engine import Regime
from _lcm.execution.core_program import InvariantBinding, core_program_graph
from _lcm.execution.footprint import layout_footprint
from _lcm.execution.invariant_blocks import block_state_action_space
from _lcm.persistence.solution import (
    BlockedSolutionArchive,
    _ArchiveFile,
    place_stored_leaf,
)
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.simulation.agent_groups import AcquiredComponent, ComponentProgress
from _lcm.solution import backward_induction
from _lcm.solution.backward_induction import ExecutableCache
from _lcm.solution.contract import (
    BackwardInductionResult,
    PeriodKernel,
    SolvedPolicies,
    values_not_on_disk,
)
from _lcm.solution.diagnostics import (
    add_feasibility_counts,
    emit_component_feasibility_warnings,
)
from _lcm.solution.grid_search import _GridSearchPeriodKernel
from _lcm.solution.host_values import (
    DeclaredValues,
    StoredValues,
    is_host_value,
    value_storage_error,
    wait_for_host_copies,
)
from _lcm.solution.solver_diagnostics import SolverDiagnostics
from _lcm.solution.v_topology import (
    _get_regime_V_shapes_and_shardings,
    _RegimeVTopology,
)
from _lcm.typing import (
    ArtifactPayload,
    FlatParams,
    FootprintTree,
    ReadOnlyHostArray,
    RegimeName,
    StateName,
)
from _lcm.utils.containers import unique_in_order
from lcm._solver_api.entries import _LazyEntry
from lcm._solver_api.identity import LoadState
from lcm._solver_api.stores import ArtifactStoreBoundary, ValueStore, ValueStoreBoundary
from lcm.exceptions import ExecutionPlanningError


@dataclass(frozen=True, kw_only=True, eq=False)
class _ArchivedBlock:
    """One code's block of one value, held in the solve's archive, not in memory."""

    archive: BlockedSolutionArchive
    """The archive the block was written to."""

    code: int
    """The code the block belongs to."""

    coordinate: tuple[int, RegimeName]
    """The value the block is part of."""

    shape: tuple[int, ...]
    """Shape of the block."""

    dtype: np.dtype
    """Dtype of the block."""

    @property
    def nbytes(self) -> int:
        """Bytes the block takes when read."""
        return math.prod(self.shape) * self.dtype.itemsize

    def read(self) -> np.ndarray:
        """Read the block back from the archive."""
        return self.archive.read_block(code=self.code, coordinate=self.coordinate)


# One retained block of one code: a host NumPy array, the pinned host array a
# solve with host storage made, or a block written to the solve's archive.
type _HostBlock = np.ndarray | jax.Array | _ArchivedBlock
# A block the retention holds: a read-only copy of a NumPy block, or as above.
type _RetainedBlock = ReadOnlyHostArray | jax.Array | _ArchivedBlock


def _block_array(block: _HostBlock) -> np.ndarray | jax.Array:
    """Return a retained block's data, reading an archived block from its file."""
    return block.read() if isinstance(block, _ArchivedBlock) else block


_REMEDY = (
    "Keep the default InvariantBlockSchedule.PERIOD_MAJOR, or remove the state "
    "from ExecutionConfig.invariant_block_widths."
)

type _Coordinate = tuple[int, RegimeName]

# One payload channel a solve result publishes: per-period, per-regime payloads
# or an addressed artifact store.
type _PublishedChannel = (
    SolvedPolicies
    | frozendict[int, frozendict[RegimeName, SolverDiagnostics]]
    | ArtifactStoreBoundary
)


@dataclass(frozen=True, kw_only=True)
class InvariantComponent:
    """One code of the blocked state, solved as an independent problem."""

    state_name: StateName
    """Name of the blocked state."""

    start: int
    """Position of the code on the state's grid."""

    code: int
    """Canonical code at that position; it keeps its value inside the component."""


def invariant_components(
    *, regimes: frozendict[RegimeName, Regime], state_name: StateName
) -> tuple[InvariantComponent, ...]:
    """Return one component per code of the blocked state, in grid order.

    The codes are those of the regimes that carry the state.

    Raises:
        ExecutionPlanningError: Two regimes hold different codes for the state.

    """
    grids = {
        name: tuple(
            int(code)
            for code in regime.solution._base_state_action_space.states[  # noqa: SLF001
                state_name
            ].tolist()
        )
        for name, regime in regimes.items()
        if state_name in regime.solution.state_names
    }
    layouts = frozenset(grids.values())
    if len(layouts) != 1:
        msg = (
            f"The block-major schedule takes one component per code of "
            f"{state_name!r}, but the regimes hold different codes: {grids!r}. "
            f"{_REMEDY}"
        )
        raise ExecutionPlanningError(msg)
    (codes,) = layouts
    return tuple(
        InvariantComponent(state_name=state_name, start=start, code=code)
        for start, code in enumerate(codes)
    )


@runtime_checkable
class _ComponentKernel(Protocol):
    """A kernel whose program is made for the number of codes it solves."""

    def for_component(self, *, state_name: StateName) -> PeriodKernel:
        """Return the kernel that solves one code of `state_name` at a time."""
        ...


def component_regimes(
    *, regimes: frozendict[RegimeName, Regime], component: InvariantComponent
) -> frozendict[RegimeName, Regime]:
    """Return the regimes as one component solves them.

    Each regime's grid of the state holds the component's code alone, built on
    the host in the grid's dtype and placed like the grid, so binding a code
    compiles no program. Each kernel bound to the state keeps only the program
    evaluating that code, rebound to position zero: inside the component every
    value carrying the state holds that one code there. A regime without the
    state is returned as it is.

    Raises:
        ExecutionPlanningError: A kernel binds the state but is not a GridSearch
            kernel, or holds no program for the code.

    """
    return frozendict(
        {
            name: dataclasses.replace(
                regime,
                solution=dataclasses.replace(
                    regime.solution,
                    _base_state_action_space=block_state_action_space(
                        space=regime.solution._base_state_action_space,  # noqa: SLF001
                        binding=_component_binding(component=component),
                    ),
                    period_kernels=frozendict(
                        {
                            period: _component_kernel(
                                kernel=kernel, component=component, regime_name=name
                            )
                            for period, kernel in regime.solution.period_kernels.items()
                        }
                    ),
                ),
            )
            if component.state_name in regime.solution.state_names
            else regime
            for name, regime in regimes.items()
        }
    )


def _component_binding(*, component: InvariantComponent) -> InvariantBinding:
    """Return the binding that narrows a grid to the component's code."""
    return InvariantBinding(
        state_name=component.state_name,
        start=component.start,
        code=component.code,
        family="component",
    )


def _component_kernel(
    *, kernel: PeriodKernel, component: InvariantComponent, regime_name: RegimeName
) -> PeriodKernel:
    """Keep the kernel's program for the component's code, at position zero."""
    graph = core_program_graph(kernel=kernel)
    if all(program.invariant_binding is None for program in graph.values()):
        if isinstance(kernel, _ComponentKernel):
            return kernel.for_component(state_name=component.state_name)
        return kernel
    if not isinstance(kernel, _GridSearchPeriodKernel):
        msg = (
            f"Regime {regime_name!r} binds {component.state_name!r} in a kernel the "
            f"block-major schedule cannot narrow to one code. {_REMEDY}"
        )
        raise ExecutionPlanningError(msg)
    selected = {
        name: dataclasses.replace(
            program,
            invariant_binding=dataclasses.replace(binding, start=0),
        )
        for name, program in graph.items()
        if (binding := program.invariant_binding) is not None
        and binding.state_name == component.state_name
        and binding.code == component.code
    }
    if len(selected) != 1:
        msg = (
            f"Regime {regime_name!r} holds {len(selected)} programs for code "
            f"{component.code} of {component.state_name!r}; a component needs "
            f"exactly one. {_REMEDY}"
        )
        raise ExecutionPlanningError(msg)
    return dataclasses.replace(kernel, _core_programs=frozendict(selected))


@dataclass(frozen=True, kw_only=True)
class ComponentCoverage:
    """Which codes a block-major result holds, and over which solved domain.

    A result is published only from a complete coverage: every code of the
    state, each exactly once, each over exactly `entries`.
    """

    state_name: StateName
    """Name of the blocked state."""

    codes: tuple[int, ...]
    """Every code of the state, in grid order."""

    entries: frozenset[_Coordinate]
    """The solved `(period, regime)` coordinates every code must cover."""

    covered: tuple[int, ...] = ()
    """Codes covered so far, in the order they were retained."""

    def with_code(
        self, *, code: int, entries: frozenset[_Coordinate]
    ) -> ComponentCoverage:
        """Return the coverage with `code` added.

        Raises:
            ExecutionPlanningError: The code is not one of the state's, is already
                covered, or covers other coordinates than the solved domain.

        """
        if code not in self.codes:
            msg = (
                f"Code {code} is not a code of {self.state_name!r}, whose codes are "
                f"{self.codes!r}."
            )
            raise ExecutionPlanningError(msg)
        if code in self.covered:
            msg = f"Code {code} of {self.state_name!r} is covered twice."
            raise ExecutionPlanningError(msg)
        if entries != self.entries:
            msg = (
                f"Code {code} of {self.state_name!r} covers "
                f"{sorted(entries)!r}, not the solved domain "
                f"{sorted(self.entries)!r}; missing {sorted(self.entries - entries)!r},"
                f" extra {sorted(entries - self.entries)!r}."
            )
            raise ExecutionPlanningError(msg)
        return dataclasses.replace(self, covered=(*self.covered, code))

    def fail_if_incomplete(self) -> None:
        """Refuse to publish a result missing a code.

        Raises:
            ExecutionPlanningError: Naming the codes not yet covered.

        """
        missing = tuple(code for code in self.codes if code not in self.covered)
        if missing:
            msg = (
                f"The block-major result of {self.state_name!r} is missing codes "
                f"{missing!r}; a partial result is never published."
            )
            raise ExecutionPlanningError(msg)


@dataclass(frozen=True, kw_only=True)
class ValueLayout:
    """Where and how one complete value is published."""

    shape: tuple[int, ...]
    """Shape of the complete value."""

    axis: int | None
    """Position of the blocked state's axis; `None` for a value without the state."""

    sharding: jax.sharding.Sharding
    """Layout the period-major solve publishes the value on."""

    @property
    def component_shape(self) -> tuple[int, ...]:
        """Shape of one code's block: the whole value when it lacks the state."""
        if self.axis is None:
            return self.shape
        return (*self.shape[: self.axis], 1, *self.shape[self.axis + 1 :])


@dataclass(frozen=True, kw_only=True)
class ComponentRetentionRecord:
    """What one block-major result retained and moved, in bytes."""

    state_name: StateName
    """Name of the blocked state."""

    codes: tuple[int, ...]
    """Codes retained, in grid order."""

    host_bytes_by_code: frozendict[int, int]
    """Host bytes each code's retained values occupy."""

    device_to_host_bytes: int
    """Bytes copied from devices to the host when components were retained."""

    host_to_device_bytes: int
    """Bytes placed back on devices for simulation, summed over every upload."""

    full_value_bytes_by_device: frozendict[int, int]
    """Bytes every complete value would occupy on each device at once."""

    def to_json(self) -> str:
        """Return the record as one JSON line."""
        return json.dumps(
            {
                "state_name": self.state_name,
                "codes": list(self.codes),
                "host_bytes_by_code": {
                    str(code): count for code, count in self.host_bytes_by_code.items()
                },
                "device_to_host_bytes": self.device_to_host_bytes,
                "host_to_device_bytes": self.host_to_device_bytes,
                "full_value_bytes_by_device": {
                    str(device): count
                    for device, count in self.full_value_bytes_by_device.items()
                },
            },
            sort_keys=True,
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class _RetainedCode:
    """One code's retained host blocks, written once."""

    blocks: frozendict[_Coordinate, _RetainedBlock]
    """The code's block of every solved value."""

    device_to_host_bytes: int
    """Bytes copied from devices to the host to retain the code."""


class RetainedComponentValues:
    """The host-retained values of one block-major solve, and their owner.

    Blocks are exact host copies of each component's device values. Nothing
    here is cached on a device: an assembled value or an uploaded component is
    a fresh array owned by its reader. The owner is referenced only by the
    result it backs, so dropping that result frees every block.

    A retention is a value: retaining a code returns the retention that holds
    it and leaves this one as it was. The loop that solves the codes carries
    the latest one.
    """

    def __init__(
        self,
        *,
        state_name: StateName,
        codes: tuple[int, ...],
        layouts: frozendict[_Coordinate, ValueLayout],
        regime_names: tuple[RegimeName, ...],
        n_steps: int,
        budget_bytes: int | None,
        archive: BlockedSolutionArchive | None = None,
    ) -> None:
        """Hold an empty retention for `codes` over the solved `layouts`.

        With an `archive`, each retained code's blocks are written to it and only
        their description is held.
        """
        self._empty_coverage = ComponentCoverage(
            state_name=state_name, codes=codes, entries=frozenset(layouts)
        )
        self._layouts = layouts
        self._coordinates = tuple(
            (step, name)
            for step in range(n_steps)
            for name in regime_names
            if (step, name) in layouts
        )
        if len(self._coordinates) != len(layouts):
            raise ExecutionPlanningError("The model must cover every value layout.")
        self._budget_bytes = budget_bytes
        # The coverage and the byte totals are derived from these records.
        self._codes: frozendict[int, _RetainedCode] = frozendict()
        self._archive = archive
        if archive is not None:
            archive.prepare(codes=codes, coordinates=self._coordinates)

    @property
    def archive_file(self) -> _ArchiveFile | None:
        """The file this retention's blocks are read from; `None` when in memory."""
        return None if self._archive is None else self._archive.archive_file

    @property
    def coverage(self) -> ComponentCoverage:
        """Return the codes retained so far, in grid order, and their domain."""
        return dataclasses.replace(
            self._empty_coverage,
            covered=tuple(
                code for code in self._empty_coverage.codes if code in self._codes
            ),
        )

    @property
    def retained_codes(self) -> frozendict[int, _RetainedCode]:
        """Return the record of every code retained so far."""
        return self._codes

    def with_retained(
        self, *, retained: frozendict[int, _RetainedCode]
    ) -> RetainedComponentValues:
        """Return this retention holding the records `retained` instead of its own."""
        other = copy.copy(self)
        other._codes = retained  # noqa: SLF001 - the copy made on the line above
        return other

    @property
    def layouts(self) -> frozendict[_Coordinate, ValueLayout]:
        """Return the published layout of every solved value."""
        return self._layouts

    @property
    def coordinates(self) -> tuple[_Coordinate, ...]:
        """Return solved coordinates by time step, then regime id."""
        return self._coordinates

    def retain(self, *, code: int, blocks: StoredValues) -> RetainedComponentValues:
        """Copy one component's values to the host, then delete them on the device.

        The host copy completes before any buffer is deleted, so a reader still
        in flight on the device finishes first.

        Returns:
            The retention that also holds the code.

        """
        flat = {
            (period, regime): block
            for period, regimes in blocks.items()
            for regime, block in regimes.items()
        }
        self.coverage.with_code(code=code, entries=frozenset(flat))
        # Under host storage the solve already copied each period to pinned host
        # memory; those copies are the blocks. Device values are copied here.
        wait_for_host_copies(
            copies=tuple(
                (period, regime, flat[period, regime])
                for period, regime in self._coordinates
                if is_host_value(flat[period, regime])
            )
        )
        copied: dict[_Coordinate, np.ndarray | jax.Array] = {
            coordinate: flat[coordinate]
            if is_host_value(flat[coordinate])
            else jax.device_get(flat[coordinate])
            for coordinate in self._coordinates
        }
        host: frozendict[_Coordinate, _HostBlock] = (
            frozendict(copied)
            if self._archive is None
            else frozendict(
                {
                    coordinate: self._write_block(
                        archive=self._archive,
                        code=code,
                        coordinate=coordinate,
                        block=copied[coordinate],
                    )
                    for coordinate in self._coordinates
                }
            )
        )
        kept = self._keep(
            code=code,
            host=host,
            device_to_host_bytes=sum(int(array.nbytes) for array in copied.values()),
        )
        if self._archive is not None:
            self._archive.mark_code_written(code=code)
        delete_blocks(blocks=blocks)
        return kept

    def retain_host(
        self,
        *,
        code: int,
        blocks: frozendict[_Coordinate, np.ndarray],
        coordinates: tuple[_Coordinate, ...],
    ) -> RetainedComponentValues:
        """Retain one component's host blocks, listed in the solve's publication order.

        The blocks come from where a component job wrote them; they are held as
        given, never placed on a device.

        Returns:
            The retention that also holds the code.

        Raises:
            ExecutionPlanningError: The code is not one of the state's or is
                already covered, the blocks cover other coordinates than the
                solved domain or list them outside publication order, or a block
                does not have the component shape.

        """
        self.coverage.with_code(code=code, entries=frozenset(blocks))
        if coordinates != self._coordinates:
            msg = (
                f"Component {code} lists its values in the order "
                f"{coordinates!r}, expected {self._coordinates!r}."
            )
            raise ExecutionPlanningError(msg)
        return self._keep(code=code, host=blocks, device_to_host_bytes=0)

    def _write_block(
        self,
        *,
        archive: BlockedSolutionArchive,
        code: int,
        coordinate: _Coordinate,
        block: np.ndarray | jax.Array,
    ) -> _ArchivedBlock:
        """Write one block into its value's slice of the archive.

        Raises:
            ValueStorageError: The block could not be written, naming its code,
                period, regime and file.

        """
        layout = self._layouts[coordinate]
        array = np.asarray(block)
        try:
            archive.write_block(
                code=code,
                coordinate=coordinate,
                block=array,
                axis=layout.axis,
                full_shape=layout.shape,
            )
        except (OSError, RuntimeError, ValueError) as error:
            period, regime = coordinate
            raise value_storage_error(
                action="write",
                period=period,
                regime=regime,
                destination=str(archive.path),
                code=code,
            ) from error
        return _ArchivedBlock(
            archive=archive,
            code=code,
            coordinate=coordinate,
            shape=array.shape,
            dtype=array.dtype,
        )

    def host_blocks(
        self, *, code: int
    ) -> frozendict[_Coordinate, np.ndarray | jax.Array]:
        """Return one retained component's host blocks by coordinate."""
        blocks = self._retained_code(code=code).blocks
        return frozendict(
            {
                coordinate: _block_array(blocks[coordinate])
                for coordinate in self._coordinates
            }
        )

    def _retained_code(self, *, code: int) -> _RetainedCode:
        """Return the record of one retained code.

        Raises:
            ExecutionPlanningError: The code is not retained.

        """
        if code not in self._codes:
            msg = f"Code {code} of {self._empty_coverage.state_name!r} is not retained."
            raise ExecutionPlanningError(msg)
        return self._codes[code]

    def _keep(
        self,
        *,
        code: int,
        host: frozendict[_Coordinate, _HostBlock],
        device_to_host_bytes: int,
    ) -> RetainedComponentValues:
        """Return the retention that also holds one component's host blocks.

        Raises:
            ExecutionPlanningError: A block does not have the component shape, or
                the code is already retained.

        """
        if code in self._codes:
            msg = (
                f"Code {code} of {self._empty_coverage.state_name!r} is covered twice."
            )
            raise ExecutionPlanningError(msg)
        for coordinate, array in host.items():
            layout = self._layouts[coordinate]
            expected = layout.component_shape
            if array.shape != expected:
                msg = (
                    f"Component {code} published {coordinate!r} with shape "
                    f"{array.shape}, not the component shape {expected}."
                )
                raise ExecutionPlanningError(msg)
        kept: dict[_Coordinate, _RetainedBlock] = {}
        for coordinate, array in host.items():
            if isinstance(array, _ArchivedBlock) or (
                isinstance(array, jax.Array) and is_host_value(array)
            ):
                kept[coordinate] = array
                continue
            block = np.asarray(array)
            # Every reader of the retention shares the block.
            block.flags.writeable = False
            kept[coordinate] = block
        record = _RetainedCode(
            blocks=frozendict(kept), device_to_host_bytes=device_to_host_bytes
        )
        return self.with_retained(retained=self._codes | {code: record})

    def assemble_host_value(self, *, period: int, regime: RegimeName) -> np.ndarray:
        """Return one complete value on the host, codes in grid order.

        Every code holds the same value of a regime without the state, so the
        first code's is copied.
        """
        coverage = self.coverage
        coverage.fail_if_incomplete()
        layout = self._layouts[(period, regime)]
        if layout.axis is None:
            block = self._retained_code(code=coverage.codes[0]).blocks[(period, regime)]
            return np.array(_block_array(block))
        return np.concatenate(
            [
                np.asarray(
                    _block_array(
                        self._retained_code(code=code).blocks[(period, regime)]
                    )
                )
                for code in coverage.codes
            ],
            axis=layout.axis,
        )

    def assemble_value(self, *, period: int, regime: RegimeName) -> jax.Array:
        """Return one complete value on the layout the period-major solve publishes.

        The read is admitted against the budget before anything is assembled. The
        returned array is uploaded from a host array assembled for this read
        alone, so it shares no buffer with the retention or with another reader.

        Raises:
            ExecutionPlanningError: If the value does not fit the budget on a
                device it is placed on, or the upload leaves the published layout.
            IncompatibleSolutionError: The active JAX configuration would narrow
                the value.

        """
        coordinate = (period, regime)
        self.admit_full_materialization(coordinates=(coordinate,))
        layout = self._layouts[coordinate]
        host = self.assemble_host_value(period=period, regime=regime)
        # A block-major value follows the canonical value topology, which is
        # strongly typed, as the period-major solve publishes it.
        value = place_stored_leaf(
            array=host,
            sharding=layout.sharding,
            weak_type=False,
            label=f"value of period {period}, regime {regime!r}",
        )
        if (
            tuple(value.shape) != layout.shape
            or np.dtype(value.dtype) != host.dtype
            or value.sharding != layout.sharding
        ):
            msg = (
                f"Value {coordinate!r} was assembled with shape {value.shape}, "
                f"dtype {value.dtype} and sharding {value.sharding}, not the "
                f"published shape {layout.shape}, dtype {host.dtype} and sharding "
                f"{layout.sharding}."
            )
            raise ExecutionPlanningError(msg)
        return value

    def declared_component(self) -> DeclaredValues:
        """Describe one component's values as they are placed on the devices.

        Every code's values have the same shapes, dtype and placement, so the
        description serves a code that is not solved yet.
        """
        dtype = next(
            (
                self._codes[code].blocks[coordinate].dtype
                for code in self.coverage.covered
                for coordinate in self._coordinates
            ),
            jax.dtypes.canonicalize_dtype(jnp.float64),
        )
        return frozendict(
            {
                step: frozendict(
                    {
                        name: jax.ShapeDtypeStruct(
                            self._layouts[step, name].component_shape,
                            dtype,
                            sharding=self._layouts[step, name].sharding,
                        )
                        for period, name in self._coordinates
                        if period == step
                    }
                )
                for step in unique_in_order(
                    tuple(period for period, _ in self._coordinates)
                )
            }
        )

    def upload(self, *, code: int) -> tuple[StoredValues, int]:
        """Place one retained component back on the devices it was solved on.

        Each block's transfer completes before the next one starts, so the
        transfer scratch of one block is live at a time.

        Returns:
            The placed values, by period and regime, and the bytes placed.

        Raises:
            IncompatibleSolutionError: The active JAX configuration would narrow
                a block.

        """
        blocks = self._retained_code(code=code).blocks
        placed: dict[int, dict[RegimeName, jax.Array]] = {}
        for period, regime in self._coordinates:
            coordinate = (period, regime)
            placed.setdefault(period, {})[regime] = jax.block_until_ready(
                place_stored_leaf(
                    array=_block_array(blocks[coordinate]),
                    sharding=self._layouts[coordinate].sharding,
                    weak_type=False,
                    label=f"block of code {code} of value {coordinate!r}",
                )
            )
        return frozendict(
            {period: frozendict(placed[period]) for period in sorted(placed)}
        ), sum(array.nbytes for array in blocks.values())

    def value_store(self) -> ValueStoreBoundary:
        """Return the complete logical store, one lazy entry per solved value."""
        self.coverage.fail_if_incomplete()
        entries: dict[_Coordinate, _ComponentValueEntry] = {
            coordinate: _ComponentValueEntry(
                owner=self, period=coordinate[0], regime=coordinate[1]
            )
            for coordinate in self._coordinates
        }
        return ValueStore(frozendict(entries))

    def admit_full_materialization(
        self, *, coordinates: tuple[_Coordinate, ...]
    ) -> None:
        """Refuse to place `coordinates` on the devices at once above the budget.

        Raises:
            ExecutionPlanningError: Naming each device whose need exceeds the
                budget, with the remedies.

        """
        if self._budget_bytes is None:
            return
        over = self._over_budget(coordinates=coordinates)
        if not over:
            return
        if any(self._over_budget(coordinates=(each,)) for each in coordinates):
            reads = (
                f"Reading {coordinates[0]!r}"
                if len(coordinates) == 1
                else f"Materializing {len(coordinates)} block-major values at once"
            )
            remedy = (
                "At least one of these values alone exceeds the budget, so it "
                "cannot be read on the devices. Save the result with "
                "SolutionResult.save, which writes every value from the host, or "
                "raise ExecutionConfig.device_memory_bytes."
            )
        else:
            reads = f"Materializing {len(coordinates)} block-major values at once"
            remedy = (
                "Read the values one at a time with "
                "SolutionResult.value(step=..., regime=...), save the result "
                "with SolutionResult.save, or raise "
                "ExecutionConfig.device_memory_bytes."
            )
        msg = (
            f"{reads} needs {dict(sorted(over.items()))!r} bytes on devices whose "
            f"budget is {self._budget_bytes} bytes. {remedy}"
        )
        raise ExecutionPlanningError(msg)

    def _over_budget(
        self, *, coordinates: tuple[_Coordinate, ...]
    ) -> frozendict[int, int]:
        """Return each device whose bytes for `coordinates` exceed the budget."""
        need = _bytes_by_device(
            layouts=tuple(self._layouts[coordinate] for coordinate in coordinates),
            item_bytes=self._item_bytes(),
        )
        return frozendict(
            {
                device: count
                for device, count in need.items()
                if self._budget_bytes is not None and count > self._budget_bytes
            }
        )

    def retention_record(
        self, *, host_to_device_bytes: int
    ) -> ComponentRetentionRecord:
        """Return what this retention holds on the host and has moved.

        Args:
            host_to_device_bytes: Bytes its readers placed back on the devices,
                as the uploads returned them.

        """
        codes = self.coverage.covered
        records = tuple(self._retained_code(code=code) for code in codes)
        return ComponentRetentionRecord(
            state_name=self._empty_coverage.state_name,
            codes=codes,
            host_bytes_by_code=frozendict(
                {
                    code: sum(array.nbytes for array in record.blocks.values())
                    for code, record in zip(codes, records, strict=True)
                }
            ),
            device_to_host_bytes=sum(record.device_to_host_bytes for record in records),
            host_to_device_bytes=host_to_device_bytes,
            full_value_bytes_by_device=_bytes_by_device(
                layouts=tuple(self._layouts.values()),  # noqa: MOR002 - summed per device
                item_bytes=self._item_bytes(),
            ),
        )

    def _item_bytes(self) -> int:
        """Return the bytes of one value element, from the first retained block."""
        for code in self._empty_coverage.codes:
            if code in self._codes:
                for coordinate in self._coordinates:
                    return self._codes[code].blocks[coordinate].dtype.itemsize
        return 0


def _bytes_by_device(
    *, layouts: tuple[ValueLayout, ...], item_bytes: int
) -> frozendict[int, int]:
    """Sum the per-device bytes of complete values on their layouts."""
    totals: dict[int, int] = {}
    for layout in layouts:
        footprint = layout_footprint(
            sharding=layout.sharding, shape=layout.shape, item_bytes=item_bytes
        )
        for device in footprint.device_ids:
            totals[device] = totals.get(device, 0) + footprint.bytes_per_device
    return frozendict(totals)


@dataclass(frozen=True, kw_only=True, eq=False)
class _ComponentValueEntry(_LazyEntry):
    """One complete value of a block-major result, assembled when read."""

    owner: RetainedComponentValues
    """The retention holding every code's block of the value."""

    period: int
    """Period of the value."""

    regime: RegimeName
    """Regime of the value."""

    @property
    def load_state(self) -> LoadState:
        """Nothing of a block-major value is resident until it is read."""
        return LoadState.UNLOADED

    def materialize(self, *, template: ArtifactPayload | None = None) -> jax.Array:
        """Assemble the value on the layout the period-major solve publishes."""
        del template
        return self.owner.assemble_value(period=self.period, regime=self.regime)

    def fresh_value(self) -> jax.Array:
        """Assemble the value into a buffer owned by this reader alone."""
        return self.owner.assemble_value(period=self.period, regime=self.regime)

    def host_value(self) -> np.ndarray:
        """Assemble the value on the host, without placing it on a device."""
        return self.owner.assemble_host_value(period=self.period, regime=self.regime)

    @classmethod
    def _admit_joint_materialization(cls, *, entries: tuple[_LazyEntry, ...]) -> None:
        """Refuse to materialize the entries of one owner together above its budget."""
        by_owner: dict[int, tuple[RetainedComponentValues, list[_Coordinate]]] = {}
        for entry in entries:
            if not isinstance(entry, _ComponentValueEntry):
                continue
            owner, coordinates = by_owner.setdefault(id(entry.owner), (entry.owner, []))
            coordinates.append((entry.period, entry.regime))
        for owner, coordinates in by_owner.values():
            owner.admit_full_materialization(coordinates=tuple(coordinates))


def delete_blocks(*, blocks: StoredValues) -> None:
    """Delete every device buffer of one component's values that is still alive.

    A block in host memory is the retention's own copy under host storage, so it
    is left to its owner.
    """
    for regimes in blocks.values():
        for block in regimes.values():
            if (
                isinstance(block, jax.Array)
                and not block.is_deleted()
                and not is_host_value(block)
            ):
                block.delete()


class ComponentSchedule:
    """Solve one invariant component at a time and retain each on the host.

    Every component calls the ordinary backward-induction engine with the same
    arguments except the component view of the regimes, and shares the model's
    executable cache. The component code is a runtime operand. The schedule
    owns each component's device values until retention and deletes them
    before propagating an error.
    The schedule holds no retained value: the loop that solves the codes
    carries them in its `ComponentProgress`.
    """

    def __init__(
        self,
        *,
        regime_names: tuple[RegimeName, ...],
        n_steps: int,
        regimes: frozendict[RegimeName, Regime],
        state_name: StateName,
        flat_params: FlatParams,
        device_ids: tuple[int, ...],
        process_grid_resolver: ProcessGridResolver | None,
        budget_bytes: int | None,
        solve: Callable[..., BackwardInductionResult],
        executable_cache: ExecutableCache,
        logger: logging.Logger,
        codes: tuple[int, ...] | None = None,
        archive: BlockedSolutionArchive | None = None,
    ) -> None:
        """Prepare the schedule; no component is solved yet.

        Args:
            regimes: The canonical regimes.
            regime_names: The regimes in order of their ids.
            n_steps: Number of steps on the model's time axis.
            state_name: The blocked state.
            flat_params: The solve's parameters, which complete runtime grids.
            device_ids: The model's device ids, ascending.
            process_grid_resolver: The solve's process-grid resolver, or `None`.
            budget_bytes: The model's device budget, for full materialization.
            solve: `backward_induction.solve` bound to every argument but the
                regimes and the executable cache.
            executable_cache: The model's compiled solve programs. Components
                reuse matching entries and add missing ones. Changing grid
                support in the parameters can change every lowering key.
            logger: Logger receiving the retention record at debug level.
            codes: The codes to solve, or `None` for every code. A selection
                solves its codes in grid order; its retention holds those codes
                alone and so never publishes a result.
            archive: The archive each code's blocks are written to under disk
                value storage, or `None` to hold them in memory.

        Raises:
            ExecutionPlanningError: A selected code is not a code of the state.

        """
        self._regimes = regimes
        every_component = invariant_components(regimes=regimes, state_name=state_name)
        unknown = (
            ()
            if codes is None
            else tuple(
                code
                for code in codes
                if code not in {component.code for component in every_component}
            )
        )
        if unknown:
            msg = (
                f"Codes {unknown!r} are not codes of {state_name!r}, whose codes "
                f"are {tuple(component.code for component in every_component)!r}."
            )
            raise ExecutionPlanningError(msg)
        self._agent_codes = codes
        self._components = tuple(
            component
            for component in every_component
            if codes is None or component.code in codes
        )
        self._solve = solve
        self._cache = executable_cache
        self._logger = logger
        self._empty_retention = RetainedComponentValues(
            regime_names=regime_names,
            n_steps=n_steps,
            state_name=state_name,
            codes=tuple(component.code for component in every_component),
            layouts=value_layouts(
                regimes=regimes,
                state_name=state_name,
                topology=_get_regime_V_shapes_and_shardings(
                    regimes=regimes,
                    flat_params=flat_params,
                    device_ids=device_ids,
                    process_grid_resolver=process_grid_resolver,
                ),
            ),
            budget_bytes=budget_bytes,
            archive=archive,
        )

    @property
    def components(self) -> tuple[InvariantComponent, ...]:
        """Return the components in the order they are solved."""
        return self._components

    @property
    def agent_codes(self) -> tuple[int, ...] | None:
        """Return the selected codes, or `None` when every code is solved."""
        return self._agent_codes

    def retention(
        self, *, progress: ComponentProgress[_RetainedCode]
    ) -> RetainedComponentValues:
        """Return the host retention of the codes `progress` has retained."""
        return self._empty_retention.with_retained(retained=progress.retained)

    def solve_component(
        self,
        *,
        code: int,
        progress: ComponentProgress[_RetainedCode],
        retained_input_arrays: tuple[tuple[FootprintTree, ...], ...] = (),
    ) -> tuple[StoredValues, ComponentProgress[_RetainedCode]]:
        """Run one component through every period; its values stay on the device.

        Args:
            code: The component's code.
            progress: What the codes solved so far added up to.
            retained_input_arrays: Arrays the caller keeps alive beside the
                solve, which a device budget charges.

        Returns:
            The component's values, and `progress` with the code and its
            feasibility counts added.

        Raises:
            ExecutionPlanningError: The component published anything but values,
                which this schedule does not retain.

        """
        (component,) = (
            component for component in self._components if component.code == code
        )
        result = self._solve(
            regimes=component_regimes(regimes=self._regimes, component=component),
            executable_cache=self._cache,
            defer_feasibility_warnings=True,
            retained_input_arrays=retained_input_arrays,
        )
        # Every code solves the same cells of a regime without the state, so only
        # the first code counts them.
        counts = frozendict(
            {
                row: count
                for row, count in result.feasibility_warnings.items()
                if not progress.codes
                or component.state_name
                in self._regimes[row.regime_name].solution.state_names
            }
        )
        progress = dataclasses.replace(
            progress,
            codes=(*progress.codes, code),
            feasibility=add_feasibility_counts(left=progress.feasibility, right=counts),
        )
        values = result.value_functions
        # A component solves under device or host value storage, never disk.
        assert values_not_on_disk(values)  # noqa: S101
        published = (
            ("simulation policies", result.simulation_policies),
            ("replay artifacts", result.replay_artifacts),
            ("retained continuations", result.retained_continuations),
            ("auxiliary artifacts", result.auxiliary_artifacts),
            ("solver diagnostics", result.diagnostics),
        )
        extra = [name for name, store in published if _has_payload(store)]

        if extra:
            delete_blocks(blocks=values)
            msg = (
                f"Component {code} of {component.state_name!r} published "
                f"{extra!r}; the block-major schedule retains values only. "
                f"{_REMEDY}"
            )
            raise ExecutionPlanningError(msg)
        return values, progress

    def retain_component(
        self,
        *,
        code: int,
        blocks: StoredValues,
        progress: ComponentProgress[_RetainedCode],
    ) -> ComponentProgress[_RetainedCode]:
        """Retain one solved component on the host; its device buffers are deleted.

        The buffers are deleted whether or not the retention succeeds.

        Returns:
            `progress` with the code's host blocks added.

        """
        try:
            retained = self.retention(progress=progress).retain(
                code=code, blocks=blocks
            )
        finally:
            delete_blocks(blocks=blocks)
        return dataclasses.replace(progress, retained=retained.retained_codes)

    def run(self) -> RetainedComponentValues:
        """Solve and retain every component in grid order, then log the record."""
        progress: ComponentProgress[_RetainedCode] = ComponentProgress()
        for component in self._components:
            blocks, progress = self.solve_component(
                code=component.code, progress=progress
            )
            progress = self.retain_component(
                code=component.code, blocks=blocks, progress=progress
            )
        return self.finish(progress=progress)

    def flush_feasibility_warnings(
        self, *, progress: ComponentProgress[_RetainedCode]
    ) -> None:
        """Log the empty-set and other-Inf counts of the components in `progress`.

        Each caller reports a progress once, so each count is logged exactly
        once. Counts that cover fewer than all components — a selection of the
        codes, or a run refused before it solved every component — label each
        message with the blocked-state codes they cover.
        """
        codes = progress.codes
        counts = progress.feasibility
        every_code = tuple(component.code for component in self._components)
        emit_component_feasibility_warnings(
            logger=self._logger,
            counts=counts,
            scope=""
            if not codes or (self._agent_codes is None and codes == every_code)
            else f", {self._components[0].state_name} codes {codes} only",
        )

    def finish(
        self, *, progress: ComponentProgress[_RetainedCode]
    ) -> RetainedComponentValues:
        """Return the complete retention after logging `progress` and its record.

        Raises:
            ExecutionPlanningError: A code was never retained.

        """
        retained = self.retention(progress=progress)
        retained.coverage.fail_if_incomplete()
        self.flush_feasibility_warnings(progress=progress)
        if self._logger.isEnabledFor(logging.DEBUG):
            record = retained.retention_record(
                host_to_device_bytes=progress.host_to_device_bytes
            )
            self._logger.debug(
                "component retention record %s",
                record.to_json(),
                extra={"component_retention_record": record},
            )
        return retained


def _has_payload(store: _PublishedChannel) -> bool:
    """Return whether a published artifact mapping holds any payload."""
    return any(
        bool(inner) if isinstance(inner, Mapping) else True for inner in store.values()
    )


class SolvingComponentValues:
    """Solve each component as forward simulation reaches its code.

    `acquire` solves the code's component and hands its device values to the
    simulation; `release` retains them on the host once the code's agents
    are simulated. Every code is acquired and released, including codes no
    agent holds, so the retained result is complete. The simulation loop
    holds each acquired component and the progress between calls.
    """

    def __init__(
        self,
        *,
        schedule: ComponentSchedule,
        retained_input_arrays: tuple[tuple[FootprintTree, ...], ...] = (),
    ) -> None:
        """Wrap a schedule whose components have not been solved.

        `retained_input_arrays` are the call's own arrays, alive beside every
        solve; a device budget charges them.
        """
        self._schedule = schedule
        self._retained_input_arrays = retained_input_arrays

    def with_retained_input_arrays(
        self, arrays: tuple[tuple[FootprintTree, ...], ...]
    ) -> SolvingComponentValues:
        """Return this source with `arrays` alive beside every solve."""
        return SolvingComponentValues(
            schedule=self._schedule, retained_input_arrays=arrays
        )

    @property
    def codes(self) -> tuple[int, ...]:
        """Return the codes in the order they are solved."""
        return tuple(component.code for component in self._schedule.components)

    def retention(
        self, *, progress: ComponentProgress[_RetainedCode]
    ) -> RetainedComponentValues:
        """Return the host retention of the codes `progress` has released."""
        return self._schedule.retention(progress=progress)

    @property
    def agent_codes(self) -> tuple[int, ...] | None:
        """Return the selected codes, or `None` when every code is solved."""
        return self._schedule.agent_codes

    @property
    def declared_values(self) -> DeclaredValues:
        """Describe one code's values without solving it."""
        return self._schedule.retention(
            progress=ComponentProgress()
        ).declared_component()

    def acquire(
        self,
        *,
        code: int,
        progress: ComponentProgress[_RetainedCode],
        retained_input_arrays: tuple[tuple[FootprintTree, ...], ...] = (),
    ) -> AcquiredComponent:
        """Solve the code's component and return its values on the device.

        Under host storage the solve has already moved the values to the host,
        so they are retained at once and read back for the code's agents.
        """
        values, progress = self._schedule.solve_component(
            code=code,
            progress=progress,
            retained_input_arrays=(
                *self._retained_input_arrays,
                *retained_input_arrays,
            ),
        )
        if not any(
            is_host_value(block)
            for regimes in values.values()
            for block in regimes.values()
        ):
            return AcquiredComponent(
                code=code, stored_values=values, read_back=False, progress=progress
            )
        progress = self._schedule.retain_component(
            code=code, blocks=values, progress=progress
        )
        uploaded, uploaded_bytes = self._schedule.retention(progress=progress).upload(
            code=code
        )
        return AcquiredComponent(
            code=code,
            stored_values=uploaded,
            read_back=True,
            progress=dataclasses.replace(
                progress,
                host_to_device_bytes=progress.host_to_device_bytes + uploaded_bytes,
            ),
        )

    def release(
        self, *, acquired: AcquiredComponent
    ) -> ComponentProgress[_RetainedCode]:
        """Retain the code's values on the host and delete them on the device."""
        if acquired.read_back:
            delete_blocks(blocks=acquired.stored_values)
            return acquired.progress
        return self._schedule.retain_component(
            code=acquired.code,
            blocks=acquired.stored_values,
            progress=acquired.progress,
        )

    def abandon(self, *, acquired: AcquiredComponent) -> None:
        """Delete the code's device values without retaining them.

        The simulation abandons a code when it fails, so the counts of the
        components solved so far are logged here: they explain a refused empty
        action set.
        """
        delete_blocks(blocks=acquired.stored_values)
        self.flush_feasibility_warnings(progress=acquired.progress)

    def flush_feasibility_warnings(self, *, progress: ComponentProgress) -> None:
        """Log the counts of the components in `progress`."""
        self._schedule.flush_feasibility_warnings(progress=progress)

    def values(self, *, progress: ComponentProgress) -> ValueStoreBoundary:
        """Return the complete logical value store once every code is retained."""
        return self._schedule.finish(progress=progress).value_store()


class UploadedComponentValues:
    """Place each retained component back on the device for its agents."""

    def __init__(
        self, *, retained: RetainedComponentValues, store: ValueStoreBoundary
    ) -> None:
        """Wrap a complete retention and the value store the result exposes."""
        retained.coverage.fail_if_incomplete()
        self._retained = retained
        self._store = store

    @property
    def codes(self) -> tuple[int, ...]:
        """Return the codes in grid order."""
        return self._retained.coverage.codes

    @property
    def agent_codes(self) -> None:
        """Every code's agents are simulated from a complete retention."""
        return

    @property
    def declared_values(self) -> DeclaredValues:
        """Describe one code's values without uploading them."""
        return self._retained.declared_component()

    def acquire(
        self,
        *,
        code: int,
        progress: ComponentProgress,
        retained_input_arrays: tuple[tuple[FootprintTree, ...], ...] = (),
    ) -> AcquiredComponent:
        """Upload the code's retained values onto their solve layout.

        Nothing is solved, so nothing is admitted beside `retained_input_arrays`.
        """
        del retained_input_arrays
        values, uploaded_bytes = self._retained.upload(code=code)
        return AcquiredComponent(
            code=code,
            stored_values=values,
            read_back=True,
            progress=dataclasses.replace(
                progress,
                host_to_device_bytes=progress.host_to_device_bytes + uploaded_bytes,
            ),
        )

    def release(self, *, acquired: AcquiredComponent) -> ComponentProgress:
        """Delete the uploaded values; the host blocks stay retained."""
        self.abandon(acquired=acquired)
        return acquired.progress

    def abandon(self, *, acquired: AcquiredComponent) -> None:
        """Delete the uploaded values."""
        delete_blocks(blocks=acquired.stored_values)

    def flush_feasibility_warnings(self, *, progress: ComponentProgress) -> None:
        """Nothing is solved, so there are no counts to log."""
        del progress

    def values(self, *, progress: ComponentProgress) -> ValueStoreBoundary:
        """Return the value store of the result being simulated."""
        del progress
        return self._store


def value_layouts(
    *,
    regimes: frozendict[RegimeName, Regime],
    state_name: StateName,
    topology: frozendict[RegimeName, _RegimeVTopology],
) -> frozendict[_Coordinate, ValueLayout]:
    """Return the published layout of every value the solve publishes.

    A regime publishes a value in every period it is active, as the
    period-major loop does.

    Args:
        regimes: The canonical regimes.
        state_name: The blocked state.
        topology: Each regime's complete value shape and layout, from the
            canonical regimes.

    """
    axes = backward_induction._value_axis_names(regimes=regimes)  # noqa: SLF001
    return frozendict(
        {
            (period, name): ValueLayout(
                shape=tuple(topology[name].shape),
                axis=axes[name].index(state_name) if state_name in axes[name] else None,
                sharding=topology[name].sharding,
            )
            for name, regime in regimes.items()
            for period in sorted(regime.active_periods)
        }
    )
