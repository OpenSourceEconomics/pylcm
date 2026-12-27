"""Admit complete simulation chunks from compiled stages and owned payloads.

Profiles retain executable code and immutable size/layout metadata, never caller
arrays. Future output slots are reservations, not allocations by abstract inputs.
They may conservatively overlap a stage's reported input/output storage. Consequently
selection means widest fitting this bound, not a measured allocator optimum.
"""

from dataclasses import dataclass, field

import jax

from _lcm.execution.workspace_planning import CompilerMemoryReservation
from lcm.exceptions import ExecutionPlanningError


@dataclass(frozen=True, kw_only=True)
class SimulationStageProfile:
    """One actual compiled allocation stage on its ordered execution devices.

    `memory` is the caller's already-computed complete compiler report for
    this exact `executable` — read once per compiled executable identity by
    the caller (a `CompiledSimulationProgram` or `_ProfiledOperation` cache
    entry), never recomputed here. This is a narrow pass-through, not a new
    cache: the stage profile still validates the report it is handed.
    """

    name: str
    executable: jax.stages.Compiled
    devices: tuple[jax.Device, ...]
    memory: CompilerMemoryReservation
    peak_bytes: int = field(init=False)
    reservation_bytes: int = field(init=False)
    """Represented compiler requirement, calculated before external residency."""

    def __post_init__(self) -> None:
        """Validate placement and adopt the caller's complete compiler report."""
        _validate_devices(devices=self.devices)
        compiled_devices = set().union(
            *(
                leaf.device_set
                for leaf in jax.tree.leaves(
                    (self.executable.input_shardings, self.executable.output_shardings)
                )
                if isinstance(leaf, jax.sharding.Sharding)
            )
        )
        if set(self.devices) != compiled_devices:
            raise ExecutionPlanningError(
                "A simulation chunk stage's devices differ from its compiled placement."
            )
        if not self.name:
            raise ExecutionPlanningError("A simulation chunk stage needs a name.")
        if not isinstance(self.memory, CompilerMemoryReservation):
            raise ExecutionPlanningError(
                f"Simulation chunk stage {self.name!r} needs a complete compiler "
                "memory reservation, not a recomputed or missing report."
            )
        object.__setattr__(self, "peak_bytes", self.memory.peak_bytes)
        object.__setattr__(self, "reservation_bytes", self.memory.reservation_bytes)


@dataclass(frozen=True, kw_only=True)
class OverBudgetStage:
    """A compiled stage that alone does not fit beside the resident storage."""

    name: str
    reservation_bytes: int
    devices: tuple[jax.Device, ...]


class StageOverBudgetError(ExecutionPlanningError):
    """A chunk candidate was given up at the first stage that cannot fit."""

    def __init__(self, stage: OverBudgetStage) -> None:
        super().__init__(
            f"Simulation program {stage.name!r} reserves {stage.reservation_bytes} "
            "bytes, more than the device budget leaves."
        )
        self.stage = stage


@dataclass(frozen=True, kw_only=True)
class StageBudget:
    """Device bytes left for one stage once the resident storage is counted.

    `_required_bytes` adds nonnegative reservations to the largest stage, so a
    stage above these bytes proves that the complete profile is refused too.
    """

    available_bytes: frozendict[jax.Device, int]

    @classmethod
    def beside(
        cls, *, budget_bytes: int, resident: frozendict[jax.Device, int]
    ) -> StageBudget:
        """Subtract each device's resident bytes from the budget."""
        return cls(
            available_bytes=frozendict(
                {device: budget_bytes - held for device, held in resident.items()}
            )
        )

    def refuses(self, stage: OverBudgetStage) -> bool:
        """Tell whether a stage exceeds the bytes left on a device it runs on."""
        return any(
            stage.reservation_bytes > self.available_bytes[device]
            for device in stage.devices
            if device in self.available_bytes
        )

    def require(
        self,
        *,
        name: str,
        memory: CompilerMemoryReservation,
        devices: tuple[jax.Device, ...],
    ) -> None:
        """Raise `StageOverBudgetError` for a stage that cannot fit."""
        stage = OverBudgetStage(
            name=name, reservation_bytes=memory.reservation_bytes, devices=devices
        )
        if self.refuses(stage):
            raise StageOverBudgetError(stage)


@dataclass(frozen=True, kw_only=True)
class SimulationChunkProfile:
    """Compiled stages plus conservative future storage for one chunk extent."""

    n_agents: int
    padded_population: int
    stages: tuple[SimulationStageProfile, ...]
    fixed_reservation: frozendict[jax.Device, int]
    output_reservation: frozendict[jax.Device, int]
    axis_widths: frozendict[str, int] = field(default_factory=lambda: frozendict({}))
    """Common inner specialization, clamped to each declared program's extent."""
    setup_reservation: frozendict[jax.Device, int] = field(
        default_factory=lambda: frozendict({})
    )
    """Part of fixed storage fulfilled by additional padding and population metadata."""
    host_stages: tuple[SimulationStageProfile, ...] = ()
    """CPU assembly profiles reported separately from a GPU memory ceiling."""

    def __post_init__(self) -> None:
        """Validate the chunk extent, its reservations and its specialization."""
        if (
            type(self.n_agents) is not int
            or self.n_agents <= 0
            or type(self.padded_population) is not int
            or self.padded_population < self.n_agents
            or self.padded_population % self.n_agents
        ):
            raise ExecutionPlanningError(
                "A simulation chunk must divide its positive padded population."
            )
        if not self.stages:
            raise ExecutionPlanningError("A simulation chunk needs compiled stages.")
        for name in ("fixed_reservation", "output_reservation", "setup_reservation"):
            costs = getattr(self, name)
            if any(type(value) is not int or value < 0 for value in costs.values()):
                raise ExecutionPlanningError(
                    "Simulation chunk reservations need nonnegative integer bytes."
                )
        if any(
            value > self.fixed_reservation.get(device, 0)
            for device, value in self.setup_reservation.items()
        ):
            raise ExecutionPlanningError(
                "Chunk setup storage must be included in fixed reservations."
            )
        if any(
            type(name) is not str or not name or type(width) is not int or width <= 0
            for name, width in self.axis_widths.items()
        ):
            raise ExecutionPlanningError(
                "A chunk specialization requires named positive widths."
            )


@dataclass(frozen=True, kw_only=True)
class ChunkDeviceReceipt:
    """Scalar decomposition of one candidate's represented device requirement."""

    platform: str
    device_id: int
    resident_bytes: int
    fixed_bytes: int
    output_bytes: int
    max_stage_bytes: int
    limiting_stage: str | None
    required_bytes: int


@dataclass(frozen=True, kw_only=True)
class ChunkCandidateReceipt:
    """One bounded profile attempt, containing no executable or caller owner.

    A candidate given up at its first over-budget stage is not `complete`. Its
    receipt counts the resident bytes and that stage alone, so its required bytes
    are a lower bound.
    """

    n_agents: int
    axis_widths: frozendict[str, int]
    admitted: bool
    complete: bool
    devices: tuple[ChunkDeviceReceipt, ...]
    profile_seconds: float
    stage_entries: int

    @property
    def limiting_device(self) -> ChunkDeviceReceipt:
        """The device that needs the most bytes."""
        return max(self.devices, key=_device_required_bytes)


@dataclass(frozen=True, kw_only=True)
class IndependentChunkReceipt:
    """Call-local bounded search evidence, not persistent admission permission.

    Stage entries count returned profile records, not preparation or compilation
    requests. Lowering/backend counters and times are unavailable at this boundary;
    None explicitly prevents mistaking profile wall time for backend compile time.
    """

    original_population: int
    entry_population: int
    alignment: int
    attempts: tuple[ChunkCandidateReceipt, ...]
    selected_agents: int
    axis_widths: frozendict[str, int]
    stopping_reason: str
    planning_seconds: float
    """Bounded search wall time, excluding the preceding call-input preparation."""
    mode: str = "independent"
    frontier_version: int = 1
    stage_preparation_requests: int | None = None
    unique_backend_compile_requests: int | None = None
    lowering_seconds: float | None = None
    backend_seconds: float | None = None


@dataclass(frozen=True, kw_only=True)
class SimulationChunkPlan:
    """Selected code and per-device required bytes; feasibility is call-local."""

    profile: SimulationChunkProfile
    required_bytes: frozendict[jax.Device, int]
    receipt: IndependentChunkReceipt | None = None


def _required_bytes(
    *,
    profile: SimulationChunkProfile,
    resident: frozendict[jax.Device, int],
    devices: tuple[jax.Device, ...],
) -> frozendict[jax.Device, int]:
    """Sum device owners before comparing each stage's compiler reservation."""
    selected = set(devices)
    if profile.host_stages and (
        any(device.platform != "gpu" for device in devices)
        or any(
            device.platform != "cpu"
            for stage in profile.host_stages
            for device in stage.devices
        )
    ):
        raise ExecutionPlanningError(
            "Only GPU chunk offload may exclude separately profiled CPU assembly."
        )
    if any(not set(stage.devices) <= selected for stage in profile.stages):
        raise ExecutionPlanningError(
            "A simulation chunk stage executes outside its budgeted devices."
        )
    if any(
        not set(costs) <= selected
        for costs in (profile.fixed_reservation, profile.output_reservation)
    ):
        raise ExecutionPlanningError(
            "A simulation chunk reservation names an unbudgeted device."
        )
    return frozendict(
        {
            device: resident[device]
            + profile.fixed_reservation.get(device, 0)
            + profile.output_reservation.get(device, 0)
            + max(
                (
                    stage.reservation_bytes
                    for stage in profile.stages
                    if device in stage.devices
                ),
                default=0,
            )
            for device in devices
        }
    )


def _device_required_bytes(device: ChunkDeviceReceipt) -> int:
    """Order devices by the bytes they need."""
    return device.required_bytes


def _validate_devices(*, devices: tuple[jax.Device, ...]) -> None:
    """Keep backend identities distinct and require a nonempty execution inventory."""
    if not devices or len(set(devices)) != len(devices):
        raise ExecutionPlanningError(
            "Simulation chunk admission needs distinct actual devices."
        )
