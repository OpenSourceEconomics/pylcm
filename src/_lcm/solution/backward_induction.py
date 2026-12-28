"""The backward-induction loop that drives whichever solver each regime declares.

`solve` walks periods from the last to the first and, for every active regime,
dispatches the core programs that regime's solver declares, rolls their
published values and continuation artifacts into the next period up, and
releases each buffer whose last declared consumer has returned. Under a
device-memory budget it also selects the period's workspace widths and admits
the resulting residency before anything is compiled.
"""

import contextlib
import contextvars
import dataclasses
import functools
import gc
import inspect
import logging
import math
import os
import time
import uuid
from collections.abc import (
    Callable,
    Container,
    Hashable,
    Iterator,
    Mapping,
)
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from types import TracebackType
from typing import Literal, Self, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import config as jax_config
from jax._src import core as jax_core
from jax._src.dtypes import ExtendedDType
from jax._src.lib import xla_client
from jaxtyping import Float, Int, Scalar

from _lcm.continuation import ContinuationSpec
from _lcm.engine import (
    Regime,
    StateActionSpace,
    _build_regime_sharding,
    placed_devices_for_ids,
)
from _lcm.execution import value_transfer
from _lcm.execution.abstract_program_inputs import (
    abstract_program_inputs,
    planned_for_moving_reads,
)
from _lcm.execution.compiler_inputs import compiler_input_paths
from _lcm.execution.compiler_memory import (
    compiler_memory_bytes,
    is_device_out_of_memory,
)
from _lcm.execution.core_program import (
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    InternalDispatch,
    InvariantBinding,
    MaterializedCoreProgram,
    ProgramScope,
    ReducedAxis,
    ResolvedCoreProgram,
    SolveBuildContext,
    TiledOutputAxis,
    ValueRead,
    _value_read_argument_leaf,
    core_program_graph,
    core_program_order,
    materialize_core_program,
    resolve_core_program,
    resolve_core_program_candidates,
    select_programs,
)
from _lcm.execution.donation import (
    ResolvedDonation,
    resolve_donations,
    unit_input_readers,
    withhold_shared_donations,
)
from _lcm.execution.eager_core import make_eager_core
from _lcm.execution.execution_plan import (
    ResolvedExecution,
    build_core_plan_record,
    execution_over_visible_devices,
    host_cpu_device,
)
from _lcm.execution.footprint import (
    ArtifactFootprint,
    ResidentBreakdown,
    ResidentInventory,
    ScheduledUnit,
    concrete_device_bytes,
    layout_footprint,
    per_device_footprint,
    plan_resident_inventory,
)
from _lcm.execution.hlo_fusions import (
    ReduceFusionVerdict,
    UnrecognisedHloError,
    classify_reduce_fusions,
)
from _lcm.execution.internal_outputs import (
    ResolvedProducer,
    assert_width_invariant_internal_outputs,
    consumed_producer_names,
    internal_input_templates,
    resolve_producer,
    topological_program_order,
)
from _lcm.execution.invariant_blocks import (
    block_layout,
    block_state_action_space,
    block_value_template,
    selected_block_view,
    write_block,
)
from _lcm.execution.liveness import PlannedInputLiveness
from _lcm.execution.output_layout import (
    ExpectedOutputLeaf,
    OutputRoleLeaf,
    OutputRoleTree,
    PlannedCore,
    ResolvedOutputLayout,
    assert_value_leaf_layout,
    resolve_output_layout,
)
from _lcm.execution.pending_work import (
    BeforeArrayDelete,
    PendingSolveWork,
    apply_transfer_with_pending_work,
)
from _lcm.execution.runtime_sharding import runtime_shardings_match
from _lcm.execution.scheduler import (
    BufferIdentity,
    BufferRegistry,
    DispatchUnit,
    PeriodTransferCache,
    ScheduledNode,
    buffer_identity,
    plan_period_waves,
    release_closed_artifacts,
)
from _lcm.execution.value_transfer import (
    ResolvedValueTransfer,
    SharedTransferCopies,
    SharedTransferCopy,
    StoredValueTemplate,
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueConsumerAddress,
    ValueInputChannel,
    ValueTransferKind,
    ValueViewDescriptor,
    classify_value_transfer,
    resolve_value_transfer,
    transfer_result_key,
)
from _lcm.execution.workspace_planning import (
    BoundedWidthSelector,
    CompilerMemoryReservation,
    WorkspaceBudgetError,
    WorkspacePlan,
    compiler_memory_reservation,
    plan_workspace,
    proposed_width,
    workspace_width_candidates,
)
from _lcm.identity_transition import _IdentityTransition
from _lcm.params.edges import (
    edge_params,
    is_gated_cell_slot,
    regime_kernel_params,
)
from _lcm.persistence.solution import (
    DiskPolicyEntry,
    DiskValueEntry,
    PeriodValueWriter,
    StreamedSolutionArchive,
    WrittenPeriod,
)
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.regime_building.gated_edges import (
    EDGE_PERIOD_CONTEXT_ARGS,
    CompiledEdgeFold,
    bind_edge_period_context,
    build_reference_params_mapping_for_fold,
    build_same_period_mapping_for_fold,
    edge_may_fold_at_period,
    source_reads_folded_wbar,
)
from _lcm.regime_building.Q_and_F import (
    EDGE_REF_PARAMS_ARG,
    EDGE_REF_V_ARG,
    SAME_PERIOD_PARAMS_ARG,
    SAME_PERIOD_V_ARG,
)
from _lcm.solution.continuation_reads import published_continuation_template
from _lcm.solution.contract import (
    BackwardInductionResult,
    ContinuationPayload,
    GeneratedReplayAuthority,
)
from _lcm.solution.diagnostics import (
    _DiagnosticRow,
    _emit_post_loop_diagnostics,
    _fold_period_diagnostics,
    _materialize_period_feasibility_counts,
    _states_for_period,
    period_nan_error,
)
from _lcm.solution.feasibility import (
    BoundedResult,
    BoundInputStatus,
    ChildStatusKernelOutput,
    ContinuationCountedKernelOutput,
    ContinuationReadCounts,
    FeasibilityCounts,
    FeasibilityKernelOutput,
    QueryInputStatus,
    add_feasibility_counts,
    get_feasibility_count_dtype,
    merge_bound_input_status,
    merge_continuation_read_counts,
    merge_query_input_status,
    validate_query_input_status,
    validate_runtime_bound_status,
)
from _lcm.solution.grid_search import _GridSearchArgumentBuilder
from _lcm.solution.host_values import copy_values_to_host, wait_for_host_copies
from _lcm.solution.kernel_attribution import (
    log_executed_kernel,
    log_module_fanout,
)
from _lcm.solution.kernel_output import (
    ConsumedKernelOutput,
    consume_kernel_output,
)
from _lcm.solution.period_capture import (
    CompiledShardingTree,
    PeriodCaptureTarget,
    PeriodKernelKwargs,
    capture_kernel_inputs,
    computed_next_values,
    resolve_capture_target,
)
from _lcm.solution.public_period_capture import (
    CaptureContext,
    capture_public_entry,
    complete_public_capture,
)
from _lcm.solution.solve_inputs import (
    SolveInputMappings,
    locate_artifact,
    register_rolled_inputs,
    substitute_artifact,
)
from _lcm.solution.solve_phase_records import CallId, nested_phase, solve_phase
from _lcm.solution.solver_diagnostics import SolverDiagnostics
from _lcm.solution.structural_blueprints import (
    StructuralBlueprintCache,
    UncacheableSchemaError,
    abstract_schema,
    frozen_policy,
)
from _lcm.solution.undeclared_reads import undeclared_read_pins
from _lcm.solution.v_topology import (
    _build_V_arr_template,
    _get_regime_V_shapes_and_shardings,
    _RegimeVTopology,
    placed_V_sharding,
)
from _lcm.time import (
    TimeAxis,
    coordinate_at,
    coordinate_kind,
    display_age_at,
    period_of_step,
    stage_position,
    stages_per_period,
    step_count,
)
from _lcm.typing import (
    AgeValue,
    ArgumentTree,
    ArtifactPayload,
    FlatParams,
    FootprintTree,
    HostArray,
    LandingCheck,
    ParamsLeaf,
    PRNGKeyND,
    PytreeValue,
    QAndFArg,
    QualifiedName,
    ReferenceName,
    RegimeName,
    RegimeNamesToIds,
    ShapeDtypePytree,
    SimulationPolicy,
    StateName,
    ValueND,
    ValueTemplate,
)
from _lcm.utils.containers import (
    by_position,
    in_message_order,
    unique_in_order,
    values_in_order,
)
from _lcm.utils.counts import add_counts
from _lcm.utils.error_messages import format_messages
from _lcm.utils.logging import (
    format_duration,
    log_period_header,
    log_period_timing,
    raise_or_warn,
    validation_enabled,
    validation_raises,
)
from lcm._solver_api.shared_cache import SharedCache
from lcm.exceptions import (
    ExecutionPlanningError,
    InvalidParamsError,
    InvalidValueFunctionError,
    ModelInitializationError,
    ShockDeclarationError,
)
from lcm.execution import WidthSearch
from lcm.processes import RouwenhorstAR1Process
from lcm.solver_api import (
    SIMULATION_POLICY,
    ArtifactKey,
    ArtifactRef,
    ArtifactStore,
    KernelOutput,
)
from lcm.typing import (
    ActionName,
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
    IntND,
)
lazy from _lcm.solution.landing_counts import fail_on_reached_landings


@dataclasses.dataclass(frozen=True, kw_only=True)
class _GatherCheck:
    """One executable's fusion verdict, small enough to keep as long as its model."""

    materialised: str | None
    """A reduce fusion reading a gather table another fusion wrote, if any."""
    unknown: bool
    """Whether the classifier could not read the program completely."""


# Fusion verdicts by runtime-executable identity, filled as executables compile.
# Each verdict is held with its executable, the backend's loaded executable or the
# compiled stage where JAX exposes none, so its id is not reused while cached.
type GatherChecks = SharedCache[
    int, tuple[xla_client.LoadedExecutable | jax.stages.Compiled, _GatherCheck]
]


# The age of a gated edge's fold period: a Python time coordinate, a concrete or
# traced scalar array of any integer or float width, or `None` where no age is known.
type FoldAge = AgeValue | Int[Scalar, ""] | Float[Scalar, ""] | None

# A regime's base state, discrete-action and continuous-action arrays.
type _SpaceArrays = tuple[
    frozendict[StateName, ContinuousState | DiscreteState],
    frozendict[ActionName, DiscreteAction],
    frozendict[ActionName, ContinuousAction],
]

# One leaf of a program's concrete or abstract arguments.
type _ArgumentLeaf = (
    ValueND
    | PRNGKeyND
    | jax.ShapeDtypeStruct
    | HostArray
    | np.generic
    | bool
    | int
    | float
)

# One dispatch's outputs, as the period loop collects them before a donation is
# retired: the value array, the continuation, the continuation, replay and auxiliary
# artifacts, the simulation policy, the dissolution flags and the diagnostic arrays.
type _DispatchOutputs = tuple[
    FloatND,
    ContinuationPayload | None,
    frozendict[ArtifactKey, ArtifactPayload],
    frozendict[ArtifactKey, ArtifactPayload],
    frozendict[ArtifactKey, ArtifactPayload],
    SimulationPolicy | None,
    FeasibilityCounts | None,
    tuple[FloatND | IntND | BoolND | None, ...],
]

# Metadata spelled into a lowering or admission key: a tree structure, a leaf's
# dtype or sharding, an output role, or a regime-code table.
type _KeyMetadata = (
    jax.tree_util.PyTreeDef
    | np.dtype
    | ExtendedDType
    | jax.sharding.Sharding
    | OutputRoleLeaf
    | str
    | RegimeNamesToIds
    | None
)


# Plans whose admitted widths one `ExecutableCache` keeps. Calls that retain or
# check different things plan beside different resident bytes, so one model needs
# a few; a plan beyond them is searched again.
_MAX_KEPT_WIDTH_PLANS = 8


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class ExecutableCache:
    """Compiled programs that several solves of one model share, by lowering key.

    A lowering key names everything an executable is specialized to — the
    program's durable identity, its abstract arguments, output layout and
    donations — and nothing it reads as an operand. Solves whose programs
    lower to the same keys can therefore run each other's executables: the
    components of a block-major solve differ only in the code their grids
    hold, which every program reads as an operand.

    It also keeps the widths the most recent budgeted plans admitted, by the
    inputs that decide them (`_width_selection_key`). A solve that repeats those
    inputs starts at the kept widths instead of refusing the wider ones again.
    """

    _compiled: SharedCache[Hashable, jax.stages.Compiled] = dataclasses.field(
        default_factory=SharedCache, init=False, repr=False, compare=False
    )
    _labels: SharedCache[Hashable, str] = dataclasses.field(
        default_factory=SharedCache, init=False, repr=False, compare=False
    )
    _memory: SharedCache[Hashable, CompilerMemoryReservation] = dataclasses.field(
        default_factory=SharedCache, init=False, repr=False, compare=False
    )
    _kept_widths: SharedCache[Hashable, frozendict[_CoreTriple, _WidthKey]] = (
        dataclasses.field(
            default_factory=functools.partial(
                SharedCache, max_entries=_MAX_KEPT_WIDTH_PLANS
            ),
            init=False,
            repr=False,
            compare=False,
        )
    )

    @property
    def compiled(self) -> frozendict[Hashable, jax.stages.Compiled]:
        """Executable of every lowering key compiled so far."""
        return self._compiled.entries

    @property
    def labels(self) -> frozendict[Hashable, str]:
        """Readable name of every compiled lowering key."""
        return self._labels.entries

    @property
    def memory(self) -> frozendict[Hashable, CompilerMemoryReservation]:
        """Compiler memory reservation of every lowering key admitted under a budget."""
        return self._memory.entries

    def kept_widths(
        self, *, key: Hashable
    ) -> frozendict[_CoreTriple, _WidthKey] | None:
        """Return the widths a plan of the same inputs admitted, or `None`.

        `key` is that plan's `_width_selection_key`.
        """
        return self._kept_widths.get(key)

    def keep_widths(
        self, *, key: Hashable, widths: frozendict[_CoreTriple, _WidthKey]
    ) -> None:
        """Keep one plan's admitted widths as the most recently used plan."""
        self._kept_widths.get_or_build(
            key=key, build=functools.partial(_published, value=widths)
        )

    def add(
        self,
        *,
        compiled: frozendict[Hashable, jax.stages.Compiled] = frozendict(),
        labels: frozendict[Hashable, str] = frozendict(),
        memory: frozendict[Hashable, CompilerMemoryReservation] = frozendict(),
    ) -> None:
        """Publish entries; an entry another solve published first is kept.

        Each table is a `SharedCache`: readers take its snapshot without a lock.
        """
        for key, executable in compiled.items():
            self._compiled.get_or_build(
                key=key, build=functools.partial(_published, value=executable)
            )
        for key, label in labels.items():
            self._labels.get_or_build(
                key=key, build=functools.partial(_published, value=label)
            )
        for key, reservation in memory.items():
            self._memory.get_or_build(
                key=key, build=functools.partial(_published, value=reservation)
            )


def _published[V](*, value: V) -> V:
    return value


def solve(  # noqa: C901, PLR0912, PLR0915
    *,
    flat_params: FlatParams,
    solve_parameter_views: frozendict[RegimeName, FlatParams] = frozendict({}),
    ages: TimeAxis,
    regimes: frozendict[RegimeName, Regime],
    program_fingerprint: str,
    logger: logging.Logger,
    enable_jit: bool,
    execution: ResolvedExecution | None = None,
    collect_solver_diagnostics: bool = False,
    max_compilation_workers: int | None = None,
    retain_replay: bool = True,
    retain_all_artifacts: bool = False,
    persistable_artifact_refs: frozenset[ArtifactRef] = frozenset(),
    retained_input_arrays: tuple[tuple[FootprintTree, ...], ...] = (),
    process_grid_resolver: ProcessGridResolver | None = None,
    call_id: CallId | None = None,
    gather_checks: GatherChecks | None = None,
    executable_cache: ExecutableCache | None = None,
    period_capture: CaptureContext | None = None,
    structural_blueprints: StructuralBlueprintCache | None = None,
    value_archive: StreamedSolutionArchive | None = None,
    defer_feasibility_warnings: bool = False,
) -> BackwardInductionResult:
    """Solve a model by backward induction, whatever solver each regime declares.

    Args:
        flat_params: Immutable mapping of regime names to flat parameter mappings.
        ages: Age grid for the model.
        regimes: The internal regimes, that contain all necessary functions
            to solve the model.
        program_fingerprint: Digest of the model facts every lowered program
            depends on — structure, fixed parameters, declared grids, shape and
            dtype of run-time grids, no solve-time parameter values; enters every
            executable's compilation key, so equivalent programs of equivalent
            models share one executable and two models never do.
        logger: Logger carrying independent output and runtime-check policies.
            Enabled runtime checks stop at the first NaN period and raise.
        enable_jit: Whether to JIT-compile the functions of the internal regimes.
        execution: The hardware-local facts the model resolved — its devices,
            the optional per-device workspace budget, and fixed planner axis
            widths. `None` resolves the inert configuration against every
            visible device.
        collect_solver_diagnostics: Whether to retain a kernel's numerical
            self-report. Public ``Model.solve()`` and automatic simulation request
            it; runtime checks decide whether diagnostics are calculated and
            retained. Internal callers may disable collection.
        max_compilation_workers: Maximum number of threads for parallel XLA compilation.
            Defaults to `os.cpu_count()`.
        retain_replay: Whether replay artifacts are retained. Selects, per
            period kernel, the scoped programs that are dispatched (a kernel may
            publish a values-only and a replay variant of one body) and whether
            a published simulation policy is copied to the host and kept. A
            policy is kept only for a regime whose declared simulation route
            reads it; a values-only solve drops every policy at the period
            boundary instead of retaining one device-sized artifact per period.
        retain_all_artifacts: Whether independently persistable continuation and
            auxiliary outputs may be retained.
        persistable_artifact_refs: Exact model-authoritative durable addresses
            selected by retention and actual forward continuation demands. Only
            these addresses are dispatched and copied; ordinary replay retention
            keeps its separate in-memory ``NOT_PERSISTED`` routes.
        retained_input_arrays: Caller's already materialized inputs kept alive
            beside this solve, including automatic simulation's original and
            normalized initial conditions. These enter fixed residency by actual
            physical storage; they are not solve operands or cache entries.
        call_id: Identifier of the public call this solve serves, stamped on
            the host-phase records. `None` emits no phase records.
        gather_checks: Fusion verdicts that outlive this solve, keyed by the
            identity of the runtime executable they were read from. `None`
            keeps them for this solve only.
        executable_cache: Executables compiled by earlier solves whose programs
            lower to the same keys, extended by this solve's. `None` compiles
            for this solve only.
        structural_blueprints: The model's store of immutable structural
            blueprints, which a warm solve of the same abstract schema binds
            instead of resolving every program again. `None` resolves afresh.
        value_archive: The archive disk value storage writes this solve's values
            to; required with, and only with, a directory as value storage. The
            returned values then read from it.
        defer_feasibility_warnings: Return the empty-set and other-Inf counts
            in the result instead of logging them, for a block-major schedule
            that logs them once over its components.

    Returns:
        The named backward-induction outputs: the immutable mapping of periods
        to regime value-function arrays, the immutable mapping of periods to each
        regime's published simulation policy (the off-grid policy artifact
        simulation can interpolate; regimes whose kernels publish none, or whose
        simulation route does not read one, have no entry, and the whole
        mapping is empty when `retain_replay` is false).

    """
    resolved_execution = (
        execution_over_visible_devices() if execution is None else execution
    )
    if resolved_execution.device_memory_bytes is not None and not enable_jit:
        msg = (
            "ExecutionConfig.device_memory_bytes requires JIT compilation so the "
            "compiler can report peak workspace."
            f"{resolved_execution.device_memory_cap_note()}"
        )
        raise ExecutionPlanningError(msg)

    capture_target = resolve_capture_target()

    # The state-action spaces and the fence that reads them depend only on
    # `regimes` and `flat_params`, so a colliding model is rejected before a
    # single kernel is compiled rather than after every regime-period has been
    # AOT-compiled.
    with solve_phase(name="state_action_spaces", logger=logger, call_id=call_id):
        base_state_action_spaces = _build_base_state_action_spaces(
            regimes=regimes,
            flat_params=flat_params,
            process_grid_resolver=process_grid_resolver,
        )
        _reject_edge_fold_state_param_collisions(
            regimes=regimes,
            base_state_action_spaces=base_state_action_spaces,
            flat_params=flat_params,
        )

    with solve_phase(name="continuation_templates", logger=logger, call_id=call_id):
        V_templates, next_regime_to_continuation, edge_templates = (
            _build_continuation_templates(
                regimes=regimes,
                flat_params=flat_params,
                device_ids=resolved_execution.device_ids,
                process_grid_resolver=process_grid_resolver,
            )
        )

    # Resolve every solve program, then compile unique lowerings when enabled.
    diagnostics_enabled = validation_enabled(logger)
    # A published simulation policy is a solve output; no backward step reads
    # it. Its buffers can alias the period's continuation buffer, so retaining
    # one per period pins a continuation-sized device buffer per period for the
    # whole induction. Value-only solves therefore discard it at the period
    # boundary; a requesting consumer receives host copies, which simulation
    # re-materializes on device. Resolved before compilation, so a process
    # without a CPU backend is refused at once.
    host_device = (
        host_cpu_device()
        if retain_replay
        or retain_all_artifacts
        or persistable_artifact_refs
        or (collect_solver_diagnostics and diagnostics_enabled)
        else None
    )

    narrowings = 0
    planning_start = time.monotonic()
    # Each refused core's reservations by width and the chunk they were
    # compiled with, so its next refusal shows whether narrowing pays off.
    narrowed: dict[_CoreTriple, tuple[frozendict[_WidthKey, int], int]] = {}
    # A narrowing retry reuses every executable an earlier attempt compiled.
    if executable_cache is None:
        executable_cache = ExecutableCache()
    while True:
        try:
            compiled_programs = _compile_all_functions(
                regimes=regimes,
                program_fingerprint=program_fingerprint,
                flat_params=flat_params,
                solve_parameter_views=solve_parameter_views,
                ages=ages,
                next_regime_to_V_arr=V_templates,
                next_regime_to_continuation=next_regime_to_continuation,
                next_edge_to_V_arr=edge_templates,
                enable_jit=enable_jit,
                execution=resolved_execution,
                capture_periods=()
                if period_capture is None
                else period_capture.request.steps,
                retain_replay=retain_replay,
                persistable_artifact_refs=persistable_artifact_refs,
                max_compilation_workers=max_compilation_workers,
                logger=logger,
                fixed_input_arrays=(
                    retained_input_arrays,
                    _base_space_arrays(spaces=base_state_action_spaces),
                ),
                process_grid_resolver=process_grid_resolver,
                call_id=call_id,
                gather_checks=SharedCache() if gather_checks is None else gather_checks,
                executable_cache=executable_cache,
                structural_blueprints=structural_blueprints,
                base_state_action_spaces=base_state_action_spaces,
                collect_continuation_read_counts=diagnostics_enabled,
            )
            break
        except _CellBudgetRefusalsError as refusals:
            # One kernel serves every core of its cell, so a cell is narrowed once
            # per planning pass however many of its cores were refused. Narrowing
            # one cell can move another's resident position, so the loop re-plans
            # until a pass is free of refusals.
            # A cell that fits under host storage is refused at once: its
            # message says to switch storage, which no narrowing replaces.
            spent = format_duration(seconds=time.monotonic() - planning_start)
            for error in refusals.errors:
                error.add_note(
                    f"Planning and compilation had taken {spent} at this refusal."
                )
                if error.host_fits:
                    raise error from refusals
            # Every refused core keeps its own readings: two readings of
            # different cores say nothing about either at a narrower chunk.
            for error in refusals.errors:
                readings = error.reservation_readings
                chunk = _workspace_chunk(
                    regime=regimes[error.triple[0]], period=error.triple[1]
                )
                if not readings or chunk is None:
                    continue
                if error.triple in narrowed:
                    _fail_if_narrowing_cannot_fit(
                        error=error, previous=narrowed[error.triple], chunk=chunk
                    )
                narrowed[error.triple] = (readings, chunk)
            first_by_cell: dict[tuple[RegimeName, int], _CellBudgetError] = {}
            for error in refusals.errors:
                first_by_cell.setdefault(error.triple[:2], error)
            for error in first_by_cell.values():
                narrowings += 1
                regime_name, step, core_key = error.triple
                logger.info(
                    "Workspace narrowing %d: %r at %r period %d refused; smallest "
                    "compiled workspace: %s bytes, resident: %d, budget: %d",
                    narrowings,
                    core_key,
                    regime_name,
                    step,
                    "unknown"
                    if error.reservation_bytes is None
                    else error.reservation_bytes,
                    error.resident_bytes,
                    error.budget_bytes,
                )
                regimes = _narrow_native_closure(regimes=regimes, error=error)
    regime_order = _by_regime_id(regimes=regimes)
    compiled_functions = compiled_programs.executables
    program_keys_by_cell = _program_keys_by_cell(triples=compiled_programs.order)
    replay_dispatches = {
        (regime_name, step)
        for (regime_name, step, _core_name), metadata in (
            compiled_programs.metadata.items()
        )
        if metadata.scope is ProgramScope.REPLAY
    }
    # The executables were lowered against this ledger — a donation set is part
    # of a compilation key — so the loop commits to the one they were keyed by
    # rather than building a second.
    input_liveness = compiled_programs.input_liveness
    input_templates: SolveInputMappings[ValueTemplate] = SolveInputMappings(
        next_regime_to_V_arr=V_templates,
        next_regime_to_continuation=next_regime_to_continuation,
        next_edge_to_V_arr=edge_templates,
        continuation_templates_by_period=_dated_continuation_templates(regimes=regimes),
    )
    # The rolling V and gated-edge mappings hold only values the solve has
    # computed; before the last period there are none.
    next_regime_to_V_arr: frozendict[RegimeName, FloatND] = frozendict({})
    next_edge_to_V_arr: frozendict[_EdgeKey, FloatND] = frozendict({})
    # The registry is a value this loop alone holds: every call that changes it
    # returns the next one, which the loop rebinds here.
    # The continuation templates live for the whole solve and stand in the carry
    # mapping wherever a key's buffer has gone — a period that rolls one forward
    # unchanged, a released key, a donated one. Declaring them here makes that a
    # property of the buffer rather than of each release decision.
    buffer_registry = BufferRegistry().with_not_produced(
        tree=(
            flat_params,
            _base_space_arrays(spaces=base_state_action_spaces),
            frozendict(
                {
                    regime_name: regime.solution.period_state_axes
                    for regime_name, regime in regimes.items()
                    if regime.solution.period_state_axes is not None
                }
            ),
            _current_iid_node_arrays(regimes=regimes),
            input_templates.next_regime_to_V_arr,
            input_templates.next_regime_to_continuation,
            input_templates.continuation_templates_by_period,
            input_templates.next_edge_to_V_arr,
        )
    )
    # An eager solve's dispatches are ordinary Python calls, so any object an
    # input contained can come back out as an output; nothing is released.
    if not enable_jit:
        logger.debug(
            "release skipped: eager dispatch",
            extra={"release_skipped": "eager dispatch"},
        )

    # A value disk storage has written is a lazy entry that reads it back.
    solution: dict[int, frozendict[RegimeName, FloatND | DiskValueEntry]] = {}
    simulation_policies: dict[
        int, frozendict[RegimeName, SimulationPolicy | DiskPolicyEntry]
    ] = {}
    generated_replay_authorities: dict[
        int, frozendict[RegimeName, GeneratedReplayAuthority]
    ] = {}
    solver_diagnostics: dict[int, frozendict[RegimeName, SolverDiagnostics]] = {}
    retained_continuations: dict[ArtifactRef, ArtifactPayload] = {}
    replay_artifacts: dict[ArtifactRef, ArtifactPayload] = {}
    auxiliary_artifacts: dict[ArtifactRef, ArtifactPayload] = {}

    # Async diagnostics accumulators: per-period NaN/Inf flags (and the
    # debug min/max/mean trio) live here as device-side scalars during
    # the hot loop. The two NaN/Inf flags are folded into single running
    # scalars via `v_array_has_nan` / `v_array_has_inf` — both jit-wrapped,
    # so XLA partitions each reduction across the V-array's devices instead
    # of gathering V onto the default device. The per-period min/max/mean
    # trio is appended to a list (only emitted at debug, where we genuinely
    # want every number on host).
    #
    # Per-period `block_until_ready()` after the running update forces
    # the device kernel to finish before the next period dispatches.
    # This frees the per-period `isnan(V_arr)` / `isinf(V_arr)`
    # intermediate buffers (V_arr-shaped, so model-dependent) so they
    # don't stack up across the loop. `block_until_ready` is a
    # *device-only* sync — no host transfer, no PCIe round-trip — so
    # it doesn't introduce a host stall: if `max_Q_over_a` (the
    # dominant per-period kernel) is in flight, the call returns
    # immediately when the small reduction is done.
    #
    # One host transfer per stat at end of solve (`.item()` on the
    # running scalars) decides whether to enter the failure-path
    # localisation. On a healthy solve no per-row materialisation
    # happens.
    #
    # Runtime checks gate NaN/Inf tracking; debug output independently gates stats.
    stats_enabled = logger.isEnabledFor(logging.DEBUG)
    # The NaN and Inf flags start as one immutable zero scalar and are folded into
    # independently; the rows and debug stats accumulate over the whole solve.
    running_any_nan = running_any_inf = jnp.zeros((), dtype=bool)
    diagnostic_rows: list[_DiagnosticRow] = []
    diagnostic_stats: list[tuple[FloatND, FloatND, FloatND]] = []
    # The enriched error of the first period with a NaN, built at its barrier.
    nan_error: InvalidValueFunctionError | None = None

    logger.info("Starting solution")
    total_start = time.monotonic()

    # Every regime's node set runs on the devices the planner assigned it,
    # which is a fact of the model rather than of a period, so the device sets
    # the wave plan reads are resolved once for the whole solve.
    device_ids_by_regime = frozendict(
        {
            regime_name: _regime_device_ids(
                regime=regime, visible_device_ids=resolved_execution.device_ids
            )
            for regime_name, regime in regimes.items()
        }
    )

    pending_work = (
        PendingSolveWork()
        if resolved_execution.device_memory_bytes is not None
        else None
    )
    # Every copy a period's transfer cache holds belongs to this solve alone.
    transfer_generation = uuid.uuid4().hex
    store_on_host = resolved_execution.value_storage_kind != "device"
    in_flight_host_copies: tuple[tuple[int, RegimeName, jax.Array], ...] = ()
    if (resolved_execution.value_storage_kind == "disk") != (value_archive is not None):
        msg = "A value archive is required with, and only with, disk value storage."
        raise ValueError(msg)
    value_writer = (
        None if value_archive is None else PeriodValueWriter(archive=value_archive)
    )
    with solve_phase(name="backward_induction", logger=logger, call_id=call_id):
        # Only declared continuation publishers can reach per-period collection.
        # Freeze the long-lived planning graph for those collections; rolled
        # payloads are created after the freeze and remain collectible.
        has_continuation_publishers = any(
            regime.solution.continuation_spec is not None for regime in regimes.values()
        )
        if has_continuation_publishers:
            gc.collect()
            gc.freeze()
        try:
            for step in reversed(range(step_count(ages))):
                period_start = time.monotonic()
                period_solution: dict[RegimeName, FloatND] = {}
                period_rows: list[_DiagnosticRow] = []
                period_continuations: dict[RegimeName, ContinuationPayload] = {}
                period_simulation_policies: dict[RegimeName, SimulationPolicy] = {}
                period_generated_replay_authorities: dict[
                    RegimeName, GeneratedReplayAuthority
                ] = {}
                period_solver_diagnostics: dict[RegimeName, SolverDiagnostics] = {}
                period_retained_continuations: dict[
                    tuple[RegimeName, ArtifactKey], ArtifactPayload
                ] = {}
                period_replay_artifacts: dict[
                    tuple[RegimeName, ArtifactKey], ArtifactPayload
                ] = {}
                period_auxiliary_artifacts: dict[
                    tuple[RegimeName, ArtifactKey], ArtifactPayload
                ] = {}

                buffer_registry = register_rolled_inputs(
                    inputs=SolveInputMappings(
                        next_regime_to_V_arr=next_regime_to_V_arr,
                        next_regime_to_continuation=next_regime_to_continuation,
                        next_edge_to_V_arr=next_edge_to_V_arr,
                    ),
                    next_period=step + 1,
                    ledger=input_liveness,
                    registry=buffer_registry,
                )
                period_pending_outputs: list[ValueND] = []
                period_release_candidates: tuple[
                    tuple[ValueArtifactAddress, _InputDispatch], ...
                ] = ()

                active_regimes = {
                    regime_name: regime
                    for regime_name, regime in regimes.items()
                    if step in regime.active_periods
                }

                log_period_header(
                    logger=logger,
                    age_label=display_age_at(ages=ages, step=step),
                    n_active_regimes=len(active_regimes),
                    time_kind=coordinate_kind(ages),
                )

                shared_transfer_counts, regime_shared_transfer_keys = (
                    _period_shared_transfer_plan(
                        compiled_cores_by_regime=frozendict(
                            {
                                regime_name: compiled_functions[(regime_name, step)]
                                for regime_name in active_regimes
                            }
                        ),
                        program_order_by_regime=frozendict(
                            {
                                regime_name: program_keys_by_cell[(regime_name, step)]
                                for regime_name in regime_order
                                if regime_name in active_regimes
                            }
                        ),
                        generation=transfer_generation,
                    )
                )
                period_transfer_cache = PeriodTransferCache(
                    consumer_counts=shared_transfer_counts,
                    release_enabled=enable_jit,
                    logger=logger,
                    before_delete=None
                    if pending_work is None
                    else pending_work.before_delete,
                    generation=transfer_generation,
                )

                # Regimes whose device sets are disjoint share a wave and dispatch
                # back to back, which is what a submesh placement buys; regimes
                # sharing a device keep one unit per wave, in regime id order.
                waves = plan_period_waves(
                    nodes=tuple(
                        ScheduledNode(period=step, regime=regime_name, program=core_key)
                        for regime_name in regime_order
                        if regime_name in active_regimes
                        for core_key in program_keys_by_cell[(regime_name, step)]
                    ),
                    device_sets=frozendict(
                        {
                            regime_name: device_ids_by_regime[regime_name]
                            for regime_name in active_regimes
                        }
                    ),
                )
                for wave in waves:
                    for unit in wave:
                        regime_name = unit.regime
                        regime = active_regimes[regime_name]
                        regime_retains_replay = (
                            regime_name,
                            step,
                        ) in replay_dispatches
                        selected_artifact_keys = _selected_artifact_keys_for_cell(
                            persistable_artifact_refs=persistable_artifact_refs,
                            regime_name=regime_name,
                            period=step,
                        )
                        selected_cores, selected_donations, buffer_registry = (
                            _select_runtime_donation_cores(
                                compiled_programs=compiled_programs,
                                unit=unit,
                                inputs=SolveInputMappings(
                                    next_regime_to_V_arr=next_regime_to_V_arr,
                                    next_regime_to_continuation=next_regime_to_continuation,
                                    next_edge_to_V_arr=next_edge_to_V_arr,
                                ),
                                templates=input_templates,
                                registry=buffer_registry,
                                logger=logger,
                            )
                        )
                        donated_inputs = _donated_input_arrays(
                            donations=selected_donations,
                            unit=unit,
                            inputs=SolveInputMappings(
                                next_regime_to_V_arr=next_regime_to_V_arr,
                                next_regime_to_continuation=next_regime_to_continuation,
                                next_edge_to_V_arr=next_edge_to_V_arr,
                            ),
                            templates=input_templates,
                            registry=buffer_registry,
                        )
                        # The shared transfer copies this unit's cores read are made
                        # now, just before the unit dispatches, so no copy is made
                        # earlier than the first core reading it would have made it.
                        unit_copies = _prepare_shared_transfer_copies(
                            cores=selected_cores,
                            program_order=unit.programs,
                            cache=period_transfer_cache,
                            inputs=SolveInputMappings(
                                next_regime_to_V_arr=next_regime_to_V_arr,
                                next_regime_to_continuation=next_regime_to_continuation,
                                next_edge_to_V_arr=next_edge_to_V_arr,
                            ),
                            pending_work=pending_work,
                        )
                        period_transfer_cache = unit_copies.cache
                        output, _blocked = _run_dispatch_unit(
                            program_order=unit.programs,
                            value_template=input_templates.next_regime_to_V_arr[
                                regime_name
                            ],
                            regime=regime,
                            regime_name=regime_name,
                            period=step,
                            compiled_cores=_cores_with_shared_copies(
                                cores=selected_cores,
                                shared_copies=unit_copies.shared_copies,
                                pending_work=pending_work,
                            ),
                            capture_target=capture_target,
                            run_kernel=functools.partial(
                                _run_period_kernel,
                                V_templates=input_templates.next_regime_to_V_arr,
                                period_capture=period_capture,
                                captured_admission=compiled_programs.capture_admission.get(
                                    (regime_name, step), frozendict({})
                                ),
                                regime=regime,
                                regime_name=regime_name,
                                period=step,
                                state_action_space=base_state_action_spaces[
                                    regime_name
                                ],
                                flat_params=solve_parameter_views.get(
                                    regime_name, flat_params
                                ),
                                ages=ages,
                                next_regime_to_V_arr=next_regime_to_V_arr,
                                next_regime_to_continuation=next_regime_to_continuation,
                                logger=logger,
                                next_edge_to_V_arr=next_edge_to_V_arr,
                                period_solution=frozendict(period_solution),
                                retain_replay=_regime_retains_replay(
                                    regime=regime,
                                    retain_replay=retain_replay,
                                ),
                                selected_artifact_keys=selected_artifact_keys,
                            ),
                        )
                        # The unit has returned: the stored arrays its shared copies
                        # were checked against are held no longer than before.
                        del unit_copies
                        if (
                            type(output) is FeasibilityKernelOutput
                            and output.current_iid_invalid is not None
                            and bool(output.current_iid_invalid)
                        ):
                            raise ShockDeclarationError(
                                "Current-IID law is invalid or unresolved "
                                f"in {regime_name!r}, period "
                                f"{period_of_step(ages=ages, step=step)}."
                            )
                        runtime_bounds = tuple(
                            bound
                            for bound in regime.solution.post_decision_bounds
                            if bound.kind == "dag"
                        )
                        if runtime_bounds:
                            validate_runtime_bound_status(
                                statuses=(
                                    output.bound_status
                                    if type(output) is FeasibilityKernelOutput
                                    else ()
                                ),
                                bound_specs=runtime_bounds,
                                regime_name=regime_name,
                                period=step,
                            )
                        query_authorities = (
                            regime.solution.query_input_authorities or {}
                        ).get(step, ())
                        query_status = _published_query_status(output=output)
                        if query_authorities or query_status is not None:
                            validate_query_input_status(
                                statuses=query_status, authorities=query_authorities
                            )
                        if (
                            type(output) is FeasibilityKernelOutput
                            and output.landing_totals is not None
                        ):
                            fail_on_reached_landings(
                                totals=output.landing_totals,
                                checks=output.landing_checks,
                                regime_name=regime_name,
                                period=step,
                            )
                        continuation_spec = regime.solution.continuation_spec
                        result = consume_kernel_output(
                            output=output,
                            continuation_key=(
                                None
                                if continuation_spec is None
                                or (
                                    continuation_spec.templates_by_period
                                    and step
                                    not in continuation_spec.templates_by_period
                                )
                                else continuation_spec.artifact_key
                            ),
                            regime_name=regime_name,
                            period=step,
                            artifact_authorities=regime.solution.artifact_authorities,
                        )
                        V_arr = result.value
                        # The published V mapping is the calling convention for every
                        # downstream consumer — the parents' cores and the AOT-lowered
                        # simulate programs are both compiled against the per-regime V
                        # topology — so a kernel value must leave its compiled
                        # program on the template's placement; it is asserted
                        # here, never re-placed.
                        V_arr = _publish_kernel_value(
                            program_order=unit.programs,
                            value=V_arr,
                            compiled_cores=compiled_functions[(regime_name, step)],
                            assembled_template=input_templates.next_regime_to_V_arr[
                                regime_name
                            ],
                        )
                        _fail_if_continuation_publisher_returned_none(
                            result=result,
                            regime_name=regime_name,
                            period=step,
                            continuation_publishers=next_regime_to_continuation,
                            continuation_spec=continuation_spec,
                        )
                        if result.continuation is not None:
                            period_continuations[regime_name] = result.continuation
                        period_retained_continuations.update(
                            {
                                (regime_name, key): payload
                                for key, payload in (
                                    result.continuation_artifacts.items()
                                )
                                if ArtifactRef(
                                    step=step,
                                    regime=regime_name,
                                    key=key,
                                )
                                in persistable_artifact_refs
                            }
                        )
                        # A policy is kept only where the regime's declared
                        # simulation route reads it; replay authority travels
                        # with its policy.
                        if (
                            result.simulation_policy is not None
                            and regime_retains_replay
                        ):
                            period_simulation_policies[regime_name] = (
                                result.simulation_policy
                            )
                            if result.generated_replay_authority is not None:
                                period_generated_replay_authorities[regime_name] = (
                                    result.generated_replay_authority
                                )
                        period_replay_artifacts.update(
                            {
                                (regime_name, key): payload
                                for key, payload in result.replay_artifacts.items()
                                if key != SIMULATION_POLICY
                                and (
                                    retain_replay
                                    or ArtifactRef(
                                        step=step,
                                        regime=regime_name,
                                        key=key,
                                    )
                                    in persistable_artifact_refs
                                )
                            }
                        )
                        if retain_all_artifacts:
                            period_auxiliary_artifacts.update(
                                {
                                    (regime_name, key): payload
                                    for key, payload in (
                                        result.auxiliary_artifacts.items()
                                    )
                                    if ArtifactRef(
                                        step=step,
                                        regime=regime_name,
                                        key=key,
                                    )
                                    in persistable_artifact_refs
                                }
                            )
                        if (
                            collect_solver_diagnostics
                            and diagnostics_enabled
                            and result.diagnostics is not None
                        ):
                            period_solver_diagnostics[regime_name] = result.diagnostics
                        fold = _fold_period_diagnostics(
                            V_arr=V_arr,
                            regime_name=regime_name,
                            period=step,
                            ages=ages,
                            diagnostics_enabled=diagnostics_enabled,
                            stats_enabled=stats_enabled,
                            running_any_nan=running_any_nan,
                            running_any_inf=running_any_inf,
                            feasibility_counts=result.feasibility_counts,
                            continuation_read_counts=result.continuation_read_counts,
                        )
                        running_any_nan = fold.running_any_nan
                        running_any_inf = fold.running_any_inf
                        if fold.row is not None:
                            period_rows.append(fold.row)
                        if fold.stats is not None:
                            diagnostic_stats.append(fold.stats)

                        period_solution[regime_name] = V_arr
                        period_pending_outputs.append(V_arr)
                        if result.continuation is not None:
                            period_pending_outputs.extend(
                                jax.tree.leaves(result.continuation)
                            )
                        dispatch_outputs = (
                            V_arr,
                            result.continuation,
                            result.continuation_artifacts,
                            result.replay_artifacts,
                            result.auxiliary_artifacts,
                            result.simulation_policy,
                            result.feasibility_counts,
                            _diagnostic_arrays(
                                diagnostics=()
                                if result.diagnostics is None
                                else (result.diagnostics,)
                            ),
                        )
                        # Whatever this dispatch handed straight back out, it did not
                        # produce. The inputs are read the way the dispatch reads them —
                        # through the same period-axis overlay — so an age-specialized
                        # axis is compared as the dispatch actually saw it, and
                        # including this period's own values, which a
                        # same-period-ref regime reads.
                        buffer_registry = buffer_registry.with_passed_through(
                            inputs=(
                                _states_for_period(
                                    regime=regime,
                                    state_action_space=base_state_action_spaces[
                                        regime_name
                                    ],
                                    period=step,
                                ),
                                next_regime_to_V_arr,
                                next_regime_to_continuation,
                                next_edge_to_V_arr,
                                period_solution,
                            ),
                            outputs=dispatch_outputs,
                        )
                        # The shared transfer copies made for this unit are
                        # registered now that the unit has returned;
                        # `with_copy` already waited for each of them.
                        buffer_registry = period_transfer_cache.registered_into(
                            registry=buffer_registry
                        )
                        # The result keeps these payloads, and what would make them
                        # independent runs only once the period is finished — after the
                        # releases below. Two
                        # channels carrying one array is enough for a release
                        # addressed at one of them to reach the other, so every
                        # retained channel is declared before this period's first
                        # release.
                        buffer_registry = buffer_registry.with_not_produced(
                            tree=(
                                frozendict(period_retained_continuations),
                                frozendict(period_replay_artifacts),
                                frozendict(period_auxiliary_artifacts),
                                frozendict(period_simulation_policies),
                                result.feasibility_counts,
                                result.continuation_read_counts,
                                _diagnostic_arrays(
                                    diagnostics=tuple(
                                        period_solver_diagnostics.values()  # noqa: MOR002 - retained buffers for the release invariant
                                    )
                                ),
                            )
                        )
                        (
                            next_regime_to_V_arr,
                            next_regime_to_continuation,
                            next_edge_to_V_arr,
                            buffer_registry,
                        ) = _retire_donated_inputs(
                            donated_inputs=donated_inputs,
                            dispatch=(step, regime_name),
                            inputs=SolveInputMappings(
                                next_regime_to_V_arr=next_regime_to_V_arr,
                                next_regime_to_continuation=next_regime_to_continuation,
                                next_edge_to_V_arr=next_edge_to_V_arr,
                            ),
                            templates=input_templates,
                            pending_outputs=(
                                tuple(period_pending_outputs),
                                dispatch_outputs,
                            ),
                            registry=buffer_registry,
                            logger=logger,
                            before_delete=None
                            if pending_work is None
                            else pending_work.before_delete,
                        )
                        # The unit's outputs live on in the period mappings and the
                        # registry; these names must not carry them into the next
                        # unit, or past an empty step into the next period.
                        del output, result, V_arr, fold, dispatch_outputs
                        del donated_inputs, query_status
                    (
                        period_transfer_cache,
                        buffer_registry,
                        input_liveness,
                        period_release_candidates,
                    ) = _commit_wave(
                        wave=wave,
                        step=step,
                        keys_by_regime=regime_shared_transfer_keys,
                        cache=period_transfer_cache,
                        # Every unit of the wave has appended its outputs by now.
                        pending_outputs=tuple(period_pending_outputs),
                        registry=buffer_registry,
                        liveness=input_liveness,
                        candidates=period_release_candidates,
                    )
                    (
                        next_regime_to_V_arr,
                        next_regime_to_continuation,
                        next_edge_to_V_arr,
                        buffer_registry,
                    ) = _release_closed_period_inputs(
                        ledger=input_liveness,
                        registry=buffer_registry,
                        candidates=period_release_candidates,
                        inputs=SolveInputMappings(
                            next_regime_to_V_arr=next_regime_to_V_arr,
                            next_regime_to_continuation=next_regime_to_continuation,
                            next_edge_to_V_arr=next_edge_to_V_arr,
                        ),
                        templates=input_templates,
                        pending_outputs=tuple(period_pending_outputs),
                        logger=logger,
                        release_enabled=enable_jit,
                        before_delete=None
                        if pending_work is None
                        else pending_work.before_delete,
                    )
                    period_release_candidates = ()

                # Force the device-side reduction kernels to finish before the
                # next period dispatches, so each period's `isnan` / `isinf`
                # (and min/max/mean) intermediate buffers can be freed instead
                # of stacking up. `block_until_ready` does NOT transfer to host
                # — it is a device-side wait, cheap when the dominant
                # per-period kernel (`max_Q_over_a`) is the actual bottleneck.
                if diagnostics_enabled:
                    running_any_nan.block_until_ready()
                    running_any_inf.block_until_ready()
                    if stats_enabled and diagnostic_stats:
                        # Blocking on the last-appended stat suffices: XLA
                        # serialises dispatch order, so a finished `mean`
                        # implies a finished `min`/`max` too.
                        diagnostic_stats[-1][2].block_until_ready()
                materialized_rows = _materialize_period_feasibility_counts(
                    period_rows=tuple(period_rows),
                    enabled=logger.isEnabledFor(logging.WARNING),
                )
                # The host rows replace the native ones, which go with the list.
                del period_rows
                diagnostic_rows.extend(materialized_rows)
                # Every active regime is solved: the period's values are final.
                period_values = frozendict(period_solution)
                # The first NaN is diagnosed now, while this period's values and
                # the next-period values its programs read are on the device.
                if (
                    diagnostics_enabled
                    and nan_error is None
                    and any(row.has_nan for row in materialized_rows)
                ):
                    nan_error = period_nan_error(
                        logger=logger,
                        period_rows=materialized_rows,
                        period=step,
                        period_values=period_values,
                        next_values=next_regime_to_V_arr,
                        stored_values=frozendict(solution),
                        store_on_host=store_on_host,
                        regimes=regimes,
                        flat_params=flat_params,
                        process_grid_resolver=process_grid_resolver,
                    )

                # Fold each declared gated edge whose target
                # was solved this period onto the target grid, and roll the resulting
                # Wbar into the edge continuation the source reads next period. Reads
                # only the still-live period-t arrays (`period_values`). The node
                # fold is streamed to cap peak memory; parents then read Wbar in
                # place of the raw target V via the existing next_regime_to_V_arr
                # threading.
                folded_edge_to_V_arr = _roll_gated_edges(
                    regimes=regimes,
                    ages=ages,
                    period=step,
                    period_solution=period_values,
                    base_state_action_spaces=base_state_action_spaces,
                    flat_params=flat_params,
                    edge_templates=input_templates.next_edge_to_V_arr,
                )
                # The fold is a dispatch unit in its own right, and it passes a great
                # deal through: the sharding match a folded edge ends in returns its
                # argument whenever the shardings already agree. Its grids and params
                # need no mention — those are declared for the whole solve before the
                # first dispatch.
                buffer_registry = buffer_registry.with_passed_through(
                    inputs=(
                        next_edge_to_V_arr,
                        period_values,
                    ),
                    outputs=folded_edge_to_V_arr,
                )
                next_edge_to_V_arr = folded_edge_to_V_arr
                del folded_edge_to_V_arr
                # A fold is a consumer of the period's raw values in its own right, so
                # each edge folded above commits the dispatch declared for it. An edge
                # the same enumeration left unfolded declared none and commits nothing.
                for folded_edge in _folded_edge_keys_at_period(
                    regimes=regimes,
                    period=step,
                    solved_regimes=period_values,
                ):
                    input_liveness, newly_closed = input_liveness.with_committed(
                        dispatch=(step, *folded_edge)
                    )
                    period_release_candidates = _with_newly_closed(
                        candidates=period_release_candidates,
                        newly_closed=newly_closed,
                        dispatch=(step, *folded_edge),
                    )
                (
                    next_regime_to_V_arr,
                    next_regime_to_continuation,
                    next_edge_to_V_arr,
                    buffer_registry,
                ) = _release_closed_period_inputs(
                    ledger=input_liveness,
                    registry=buffer_registry,
                    candidates=period_release_candidates,
                    inputs=SolveInputMappings(
                        next_regime_to_V_arr=next_regime_to_V_arr,
                        next_regime_to_continuation=next_regime_to_continuation,
                        next_edge_to_V_arr=next_edge_to_V_arr,
                    ),
                    templates=input_templates,
                    pending_outputs=tuple(period_pending_outputs),
                    logger=logger,
                    release_enabled=enable_jit,
                    before_delete=None
                    if pending_work is None
                    else pending_work.before_delete,
                )
                period_release_candidates = ()
                next_regime_to_V_arr, next_regime_to_continuation = (
                    _roll_continuation_inputs(
                        regimes=regimes,
                        ages=ages,
                        period=step,
                        next_regime_to_V_arr=next_regime_to_V_arr,
                        period_solution=period_values,
                        period_continuations=frozendict(period_continuations),
                        V_templates=input_templates.next_regime_to_V_arr,
                        next_regime_to_continuation=next_regime_to_continuation,
                    )
                )
                # A period with no demanded node publishes no key in any of the
                # period mappings below, so readers see exactly the periods of the
                # root-derived domain, as persisted archives do.
                # Host storage dispatches the copy here, after this period's
                # kernels and before the next period's, so it runs while the
                # next period computes. The device copy stays reachable only
                # through the rolled inputs, which release it once read.
                stored_values = (
                    copy_values_to_host(period=step, values=period_values)
                    if store_on_host and period_values
                    else period_values
                )
                del period_values
                if stored_values:
                    solution[step] = stored_values
                stored_policies: frozendict[RegimeName, SimulationPolicy] = frozendict(
                    {}
                )
                if stored_values and (retain_replay or period_simulation_policies):
                    # Under host storage policies travel as values do; device
                    # storage moves them to the CPU device before going on.
                    if store_on_host:
                        stored_policies = copy_values_to_host(
                            period=step, values=frozendict(period_simulation_policies)
                        )
                    else:
                        assert host_device is not None  # noqa: S101
                        stored_policies = frozendict(
                            {
                                regime_name: jax.block_until_ready(
                                    jax.device_put(simulation_policy, host_device)
                                )
                                for regime_name, simulation_policy in (
                                    period_simulation_policies.items()
                                )
                            }
                        )
                    simulation_policies[step] = stored_policies
                # Disk storage writes the period's host copies, values and
                # policies, from a background thread and swaps each written
                # period's copies for disk entries.
                # Until written, the period holds its host copies, not entries.
                if value_writer is not None and stored_values:
                    written_values, written_policies = _written_period_entries(
                        written=value_writer.submit(
                            period=step,
                            values=stored_values,
                            policies=stored_policies,
                        )
                    )
                    solution.update(written_values)
                    simulation_policies.update(written_policies)
                # The period's mappings now own its host copies, or a written
                # period's disk entries replaced them: no local outlives the write.
                del stored_values, stored_policies
                if period_generated_replay_authorities:
                    generated_replay_authorities[step] = frozendict(
                        period_generated_replay_authorities
                    )
                if period_solver_diagnostics:
                    assert host_device is not None  # noqa: S101
                    solver_diagnostics[step] = frozendict(
                        {
                            regime_name: _copy_solver_diagnostics_to_host(
                                diagnostics=diagnostics,
                                host_device=host_device,
                            )
                            for regime_name, diagnostics in (
                                period_solver_diagnostics.items()
                            )
                        }
                    )
                if period_retained_continuations:
                    assert host_device is not None  # noqa: S101
                    for (
                        regime_name,
                        key,
                    ), payload in period_retained_continuations.items():
                        retained_continuations[
                            ArtifactRef(step=step, regime=regime_name, key=key)
                        ] = jax.block_until_ready(jax.device_put(payload, host_device))
                if retain_all_artifacts:
                    assert host_device is not None  # noqa: S101
                    for (
                        regime_name,
                        key,
                    ), payload in period_auxiliary_artifacts.items():
                        auxiliary_artifacts[
                            ArtifactRef(step=step, regime=regime_name, key=key)
                        ] = jax.block_until_ready(jax.device_put(payload, host_device))
                if retain_replay or period_replay_artifacts:
                    assert host_device is not None  # noqa: S101
                    for (regime_name, key), payload in period_replay_artifacts.items():
                        replay_artifacts[
                            ArtifactRef(step=step, regime=regime_name, key=key)
                        ] = jax.block_until_ready(jax.device_put(payload, host_device))

                elapsed = time.monotonic() - period_start
                log_period_timing(logger=logger, elapsed=elapsed)

                # Fail-fast on NaN: surface the offending period immediately
                # instead of finishing the whole backward induction. Costs one
                # host transfer of a scalar bool per period — negligible next
                # to the per-period `max_Q_over_a` kernel. Inf is non-fatal so
                # we don't break on it; the post-loop emitter still raises a
                # warning if any period flagged Inf.
                #
                # Runtime checks fail fast independently of output verbosity.
                if validation_raises(logger) and running_any_nan.item():
                    break

                _release_rolled_continuations(
                    period_continuations=frozendict(period_continuations)
                )

                # The bound on the device is strict: before the next period is
                # dispatched, the copy started one period earlier has finished, so
                # its device values can go once the period reading them is done.
                if store_on_host:
                    wait_for_host_copies(copies=in_flight_host_copies)
                    in_flight_host_copies = tuple(
                        (step, regime_name, array)
                        for period_mapping in (solution, simulation_policies)
                        for regime_name, stored in period_mapping.get(  # noqa: MOR002 - wait for every outstanding host copy
                            step, frozendict({})
                        ).items()
                        for array in jax.tree.leaves(stored)
                        if isinstance(array, jax.Array)
                    )

            if value_writer is not None:
                written_values, written_policies = _written_period_entries(
                    written=value_writer.drain()
                )
                solution.update(written_values)
                simulation_policies.update(written_policies)

            feasibility_warnings: frozendict[_DiagnosticRow, tuple[int, int]] = (
                frozendict()
            )
            if diagnostics_enabled or stats_enabled:
                try:
                    feasibility_warnings = _emit_post_loop_diagnostics(
                        logger=logger,
                        diagnostic_rows=tuple(diagnostic_rows),
                        nan_error=nan_error,
                        running_any_inf=running_any_inf,
                        diagnostic_stats=(
                            tuple(diagnostic_stats) if stats_enabled else None
                        ),
                        defer_feasibility_warnings=defer_feasibility_warnings,
                    )
                except InvalidValueFunctionError as error:
                    raise_or_warn(logger=logger, error=error)

            _drain_V_arr_shards(solution=frozendict(solution))
            input_liveness.assert_solve_complete()

        finally:
            if has_continuation_publishers:
                gc.unfreeze()
            if pending_work is not None:
                pending_work.close()
            if value_writer is not None:
                value_writer.close()

    total_elapsed = time.monotonic() - total_start
    logger.info("Solution complete  (%s)", format_duration(seconds=total_elapsed))

    return BackwardInductionResult(
        value_functions=frozendict(solution),
        simulation_policies=frozendict(simulation_policies),
        generated_replay_authorities=frozendict(generated_replay_authorities),
        diagnostics=frozendict(solver_diagnostics),
        retained_continuations=ArtifactStore(frozendict(retained_continuations)),
        replay_artifacts=ArtifactStore(frozendict(replay_artifacts)),
        auxiliary_artifacts=ArtifactStore(frozendict(auxiliary_artifacts)),
        feasibility_warnings=feasibility_warnings,
    )


def _diagnostic_arrays(
    *, diagnostics: tuple[SolverDiagnostics, ...]
) -> tuple[FloatND | IntND | BoolND | None, ...]:
    """Return the field values of each diagnostic payload, flattened.

    `SolverDiagnostics` is a registered pytree, so walking one reaches exactly
    the arrays this returns. The enumeration is the solve loop's route because
    it makes the release invariant it feeds — every retained diagnostics buffer
    declared before the period's first release — a property of the payload's
    own fields rather than of a registration made for persistence.
    """
    return tuple(
        getattr(payload, field.name)
        for payload in diagnostics
        for field in dataclasses.fields(payload)
    )


def _copy_solver_diagnostics_to_host(
    *, diagnostics: SolverDiagnostics, host_device: jax.Device
) -> SolverDiagnostics:
    """Copy one retained diagnostic payload off the accelerator."""
    return dataclasses.replace(
        diagnostics,
        **{
            field.name: (
                None
                if (value := getattr(diagnostics, field.name)) is None
                else jax.block_until_ready(jax.device_put(value, host_device))
            )
            for field in dataclasses.fields(diagnostics)
        },
    )


def _release_rolled_continuations(
    *, period_continuations: frozendict[RegimeName, ContinuationPayload]
) -> None:
    """Free the device buffers rolled off the period just solved that no key
    still names.

    The superseded continuation inputs and the period's transient working set
    are unreferenced once the period rolls, but a rolled continuation payload
    sits in a registered pytree that CPython's cyclic collector frees only when
    it next runs — forcing a collection here frees the device pool promptly,
    capping peak resident across the loop (mirrors the forward-sim memory
    rework in `result.py`).

    Gated on whether this period actually produced a continuation (the generic
    per-period kernel output the loop already tracks), not on the solver type:
    a period whose kernels publish none rolls no such buffer, so the collection
    — which otherwise dominates small warm solves with no memory gain — is
    skipped for it.
    """
    if period_continuations:
        gc.collect()


def _run_period_kernel(
    *,
    regime: Regime,
    regime_name: RegimeName,
    period: int,
    compiled_cores: frozendict[str, PlannedCore],
    capture_target: PeriodCaptureTarget | None,
    state_action_space: StateActionSpace,
    flat_params: FlatParams,
    ages: TimeAxis,
    next_regime_to_V_arr: frozendict[RegimeName, ValueTemplate],
    next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload],
    logger: logging.Logger,
    next_edge_to_V_arr: frozendict[_EdgeKey, FloatND],
    period_solution: frozendict[RegimeName, FloatND],
    retain_replay: bool,
    selected_artifact_keys: frozenset[ArtifactKey],
    period_capture: CaptureContext | None = None,
    captured_admission: frozendict[str, frozendict[str, int | None]] = frozendict({}),
    V_templates: frozendict[RegimeName, ValueTemplate] = frozendict({}),
) -> KernelOutput:
    """Invoke one regime's period adapter for one period.

    Every regime exposes the same kind of adapter; the loop never branches on
    solver type. The adapter wraps the regime's compiled programs (passed in
    AOT-compiled as `compiled_cores`), calls them with the solver's own argument
    layout, and returns the public `KernelOutput`: the value-function array plus
    the artifacts it publishes on its keyed channels, which the loop reads through
    `consume_kernel_output` and accumulates where something consumes them.

    A source with gated edges receives its own rolled Wbar arrays, keyed by target
    regime name, which the grid-search kernel substitutes for the raw target V in
    `next_regime_to_V_arr`. Every other regime's adapter is called with the
    unchanged uniform signature.

    A capture records the next-period values of every regime in `V_templates`'s
    order. A regime the rolling mapping does not hold is recorded from its
    template and never placed on the device; no program reads it. A replay
    hands such a regime's template in its place, and the adapter is dispatched
    without it.

    `period`/`age` are passed as JAX arrays (not Python scalars) so a shared
    `jax.jit` function is traced once with abstract shapes, not recompiled
    for every distinct (period, age) pair.

    The adapter is handed its full per-key compiled-core map (`compiled_cores`):
    a single-core kernel reads `["main"]`, a multi-core kernel reads each of its
    own core keys.

    Returns:
        The kernel's output for this regime-period, exactly as returned.

    """
    period_kernel = regime.solution.period_kernels[period]

    # Captured before the period-specific state axes are substituted below. Replay
    # re-enters this funnel with capture explicitly disabled.
    kernel_kwargs = PeriodKernelKwargs(
        regime_name=regime_name,
        period=period,
        state_action_space=state_action_space,
        flat_params=flat_params,
        ages=ages,
        next_regime_to_V_arr=next_regime_to_V_arr,
        next_regime_to_continuation=next_regime_to_continuation,
        logger=logger,
        next_edge_to_V_arr=next_edge_to_V_arr,
        period_solution=period_solution,
        retain_replay=retain_replay,
        selected_artifact_keys=selected_artifact_keys,
    )
    entry = capture_public_entry(
        context=period_capture,
        regime=regime,
        period=period,
        kernel_kwargs=kernel_kwargs,
        compiled_cores=compiled_cores,
        admission=captured_admission,
        next_value_templates=V_templates,
    )
    capture_kernel_inputs(
        capture_target=capture_target,
        regime=regime,
        regime_name=regime_name,
        period=period,
        compiled_cores=compiled_cores,
        kernel_kwargs=kernel_kwargs,
        next_value_templates=V_templates,
    )

    # AGE-SPECIALIZED STATES: tabulate period-t's value function on period-t's grid
    # nodes, not on the representative base axis. This is what keeps the tabulation
    # on the same grid as the continuation, which reads V_{t+1} on period-(t+1)'s
    # grid; the two halves disagreeing makes the solved value function wrong at
    # every node, not merely imprecise. Same shape as the base, so the shared
    # compiled core is not retraced.
    #
    # This consumer was DROPPED by cascade merge 80f5e79 ("Cascade
    # feat/age-specialized into feat/dcegm"). The age-specialized side called
    # `_states_for_period` in exactly two places -- the solve hot loop and the
    # failure-path reconstruction -- and the merge kept only the second, which moved
    # into `diagnostics.py`. `_build_period_state_axes` kept computing the axes and
    # `SolutionPhase.period_state_axes` kept carrying them, so nothing looked broken:
    # the data was still built and stored, just never read by the solver. Every
    # period then solved on the base axis, which is wrong exactly where the
    # age-specific grid diverges from it -- the last pre-retirement ages -- and
    # showed up as `-inf` in the worker value function at ages 57-59 in
    # blundellFemaleLaborSupply2016.
    state_action_space = dataclasses.replace(
        state_action_space,
        states=_states_for_period(
            regime=regime,
            state_action_space=state_action_space,
            period=period,
        ),
    )

    log_executed_kernel(
        regime_name=regime_name,
        period=period,
        ages=ages,
        state_action_space=state_action_space,
        core_keys=frozenset(compiled_cores),
        logger=logger,
    )

    edge_kwargs = _edge_kwargs(
        regime=regime,
        regime_name=regime_name,
        next_edge_to_V_arr=next_edge_to_V_arr,
    )
    started = time.perf_counter() if entry is not None else None
    output = period_kernel(
        compiled_cores=compiled_cores,
        state_action_space=state_action_space,
        next_regime_to_V_arr=computed_next_values(
            next_regime_to_V_arr=next_regime_to_V_arr
        ),
        next_regime_to_continuation=next_regime_to_continuation,
        flat_params=flat_params,
        period=period,
        ages=ages,
        logger=logger,
        **edge_kwargs,
    )
    if entry is not None and started is not None:
        jax.block_until_ready(output.value)
        seconds = time.perf_counter() - started
        complete_public_capture(entry=entry, value=output.value, seconds=seconds)
    return output


def _accumulate_landing_totals(
    *,
    landing_totals: IntND | None,
    landing_checks: tuple[LandingCheck, ...],
    output: FeasibilityKernelOutput,
) -> tuple[IntND, tuple[LandingCheck, ...]]:
    """Retain the first landing bank, then add identically qualified blocks."""
    if landing_totals is None:
        landing_totals = cast("IntND", output.landing_totals)
        landing_checks = output.landing_checks
    else:
        if landing_checks != output.landing_checks:
            raise TypeError(
                "Invariant blocks must retain the same qualified landing checks."
            )
        landing_totals = add_counts(
            left=landing_totals,
            right=jax.device_put(
                cast("IntND", output.landing_totals), landing_totals.sharding
            ),
        )
    return landing_totals, landing_checks


def _published_query_status(
    *, output: KernelOutput
) -> tuple[QueryInputStatus, ...] | None:
    """Read the declared child slots from either typed status publication."""
    if (
        type(output) is FeasibilityKernelOutput
        or type(output) is ChildStatusKernelOutput
    ):
        return output.query_status
    return None


def _query_block_status(
    *, output: KernelOutput, n_query_slots: int
) -> tuple[QueryInputStatus, ...] | None:
    """Require every reached block to supply its canonical query slots."""
    statuses = _published_query_status(output=output)
    if len(statuses or ()) != n_query_slots:
        raise TypeError(
            "Every invariant block must supply its model-owned query declaration slots."
        )
    return statuses


def _run_dispatch_unit(
    *,
    value_template: ValueTemplate,
    regime: Regime,
    regime_name: RegimeName,
    period: int,
    compiled_cores: frozendict[str, PlannedCore],
    program_order: tuple[str, ...],
    capture_target: PeriodCaptureTarget | None,
    run_kernel: Callable[..., KernelOutput],
) -> tuple[KernelOutput, bool]:
    """Run one regime's dispatch unit, one invariant block after another.

    `run_kernel` is `_run_period_kernel` bound to everything but the compiled
    cores and the capture target. A regime whose programs are bound to the
    codes of an invariant state runs each bound program on its own, in code
    order, and writes each block into the regime's complete value, born on
    `value_template`'s layout. Every other regime runs its adapter once.

    Returns:
        Tuple of the unit's kernel output and whether it was assembled from blocks.

    Raises:
        ExecutionPlanningError: A blocked regime-period is the capture target,
            or its bound programs do not cover every code of its value.

    """
    graph = core_program_graph(kernel=regime.solution.period_kernels[period])
    bound = tuple(
        name for name in program_order if graph[name].invariant_binding is not None
    )
    if not bound:
        return (
            run_kernel(compiled_cores=compiled_cores, capture_target=capture_target),
            False,
        )
    if capture_target == (regime_name, period):
        msg = (
            f"Regime {regime_name!r} is solved one invariant code at a time in "
            f"period {period}; its period inputs cannot be captured for replay. "
            "Remove the state from ExecutionConfig.invariant_block_widths to "
            "capture it."
        )
        raise ExecutionPlanningError(msg)
    axis_names = _value_axis_names(regimes=frozendict({regime_name: regime}))[
        regime_name
    ]
    first = cast("InvariantBinding", graph[bound[0]].invariant_binding)
    n_codes = value_template.shape[axis_names.index(first.state_name)]
    if len(bound) != n_codes:
        msg = (
            f"Regime {regime_name!r} dispatches {len(bound)} programs bound to "
            f"{first.state_name!r} in period {period}, but its value holds "
            f"{n_codes} codes; every code must be written."
        )
        raise ExecutionPlanningError(msg)
    if n_codes == 1:
        # One block covering a one-code value is that value: a whole-array
        # write would only copy it.
        return (
            run_kernel(compiled_cores=compiled_cores, capture_target=None),
            True,
        )
    value: FloatND | None = None
    feasibility_counts: FeasibilityCounts | None = None
    continuation_read_counts: ContinuationReadCounts | None = None
    bound_status: tuple[BoundInputStatus, ...] | None = None
    query_status: tuple[QueryInputStatus, ...] | None = None
    query_status_initialized = False
    n_query_slots = len((regime.solution.query_input_authorities or {}).get(period, ()))
    landing_totals: IntND | None = None
    landing_checks: tuple[LandingCheck, ...] = ()
    for name in bound:
        binding = cast("InvariantBinding", graph[name].invariant_binding)
        output = run_kernel(
            compiled_cores=frozendict({name: compiled_cores[name]}),
            capture_target=None,
        )
        block_query = _query_block_status(output=output, n_query_slots=n_query_slots)
        continuation_read_counts = _accumulate_continuation_read_counts(
            total=continuation_read_counts,
            output=output,
        )
        query_status, query_status_initialized = _accumulate_query_status(
            total=query_status,
            initialized=query_status_initialized,
            output=output,
            block_query=block_query,
        )
        if type(output) is FeasibilityKernelOutput:
            if output.landing_totals is not None:
                landing_totals, landing_checks = _accumulate_landing_totals(
                    landing_totals=landing_totals,
                    landing_checks=landing_checks,
                    output=output,
                )
            if bound_status is None:
                bound_status = output.bound_status
            else:
                bound_status = tuple(
                    merge_bound_input_status(
                        left=left,
                        right=BoundInputStatus(
                            nonfinite_floor=jax.device_put(
                                right.nonfinite_floor, left.nonfinite_floor.sharding
                            ),
                            invalid_shifted_grid=jax.device_put(
                                right.invalid_shifted_grid,
                                left.invalid_shifted_grid.sharding,
                            ),
                        ),
                    )
                    for left, right in zip(
                        bound_status, output.bound_status, strict=True
                    )
                )
            feasibility_counts = (
                output.feasibility_counts
                if feasibility_counts is None
                else add_feasibility_counts(
                    total=feasibility_counts,
                    block=(
                        jax.device_put(
                            output.feasibility_counts[0],
                            feasibility_counts[0].sharding,
                        ),
                        jax.device_put(
                            output.feasibility_counts[1],
                            feasibility_counts[1].sharding,
                        ),
                    ),
                )
            )
        value = write_block(
            value=value,
            block=output.value,
            binding=binding,
            axis=axis_names.index(binding.state_name),
            template=value_template,
        )
        # The block is written: its output must not live through the next block.
        del output, block_query
    return (
        _literal_dispatch_unit_output(
            value=cast("FloatND", value),
            query_status=query_status,
            continuation_read_counts=continuation_read_counts,
        )
        if feasibility_counts is None
        else FeasibilityKernelOutput(
            value=cast("FloatND", value),
            feasibility_counts=feasibility_counts,
            bound_status=bound_status or (),
            query_status=query_status,
            landing_totals=landing_totals,
            landing_checks=landing_checks,
            continuation_read_counts=continuation_read_counts,
        )
    ), True


def _accumulate_query_status(
    *,
    total: tuple[QueryInputStatus, ...] | None,
    initialized: bool,
    output: KernelOutput,
    block_query: tuple[QueryInputStatus, ...] | None,
) -> tuple[tuple[QueryInputStatus, ...] | None, bool]:
    """Merge one typed block's child slots on the standing summary's placement."""
    if (
        type(output) is not FeasibilityKernelOutput
        and type(output) is not ChildStatusKernelOutput
    ):
        return total, initialized
    if total is not None and block_query is not None:
        block_query = tuple(
            QueryInputStatus(
                *(
                    jax.device_put(right, left.sharding)
                    for left, right in zip(lhs, rhs, strict=True)
                )
            )
            for lhs, rhs in zip(total, block_query, strict=True)
        )
    if not initialized:
        return block_query, True
    return merge_query_input_status(left=total, right=block_query), True


def _literal_dispatch_unit_output(
    *,
    value: FloatND,
    query_status: tuple[QueryInputStatus, ...] | None,
    continuation_read_counts: ContinuationReadCounts | None,
) -> KernelOutput:
    """Assemble blocks without feasibility counts under their own typed summaries."""
    if query_status is not None:
        return ChildStatusKernelOutput(
            value=value,
            query_status=query_status,
            continuation_read_counts=continuation_read_counts,
        )
    if continuation_read_counts is not None:
        return ContinuationCountedKernelOutput(
            value=value, continuation_read_counts=continuation_read_counts
        )
    return KernelOutput(value=value)


def _accumulate_continuation_read_counts(
    *,
    total: ContinuationReadCounts | None,
    output: KernelOutput,
) -> ContinuationReadCounts | None:
    """Merge a declared block pair on the standing summary's placement."""
    if (
        type(output) is not FeasibilityKernelOutput
        and type(output) is not ChildStatusKernelOutput
        and type(output) is not ContinuationCountedKernelOutput
    ):
        return total
    read_counts = output.continuation_read_counts
    if read_counts is not None and total is not None:
        read_counts = ContinuationReadCounts(
            *(
                jax.device_put(right, left.sharding)
                for left, right in zip(total, read_counts, strict=True)
            )
        )
    return merge_continuation_read_counts(left=total, right=read_counts)


def _cores_with_shared_copies(
    *,
    cores: frozendict[str, PlannedCore],
    shared_copies: SharedTransferCopies,
    pending_work: PendingSolveWork | None = None,
) -> frozendict[str, PlannedCore]:
    """Hand one dispatch unit's shared transfer copies to every core it runs."""
    return frozendict(
        {
            core_key: dataclasses.replace(
                core, shared_copies=shared_copies, _pending_work=pending_work
            )
            for core_key, core in cores.items()
        }
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _UnitTransferCopies:
    """The shared transfer copies one dispatch unit reads, made before it runs."""

    cache: PeriodTransferCache
    """The period's transfer cache, holding every copy made so far."""

    shared_copies: SharedTransferCopies
    """Per shared transfer of the unit's cores, its copy and the stored source."""


def _prepare_shared_transfer_copies(
    *,
    cores: frozendict[str, PlannedCore],
    program_order: tuple[str, ...],
    cache: PeriodTransferCache,
    inputs: SolveInputMappings[FloatND],
    pending_work: PendingSolveWork | None,
) -> _UnitTransferCopies:
    """Make every shared transfer copy the unit's cores read that is not yet made.

    A copy is made from the stored artifact the period's rolling inputs hold
    under the transfer's target, the array the core receives there; the core
    checks that identity before it reads the copy. A copy an earlier unit of the
    period made is served again; one deleted while the period still reads it is
    an `ExecutionPlanningError`. Under a device-memory budget each copy first
    completes the earlier work on its two endpoint devices and is then handed
    to the solve's completion owner, as a core's own transfer is.
    Copies are made in the unit's declared program order, never in the order
    of the `cores` mapping.
    """
    transfers = frozenset(
        transfer
        for core in cores.values()
        for transfer in core.input_transfer_plan
        if transfer.reused_by_several_consumers and not transfer.delivers_stored_buffer
    )
    # A pure check pass names every refused transfer before any copy is made.
    stored_arrays = frozendict(
        {
            transfer: stored
            for transfer in transfers
            if isinstance(
                stored := locate_artifact(inputs=inputs, artifact=transfer.target),
                jax.Array,
            )
        }
    )
    errors = []
    for transfer in in_message_order(transfers):
        if transfer not in stored_arrays:
            errors.append(
                f"The shared transfer of {transfer.target!r} finds no stored "
                "array in the period's inputs."
            )
        elif (cached := cache.get(transfer=transfer)) is not None and (
            cached.is_deleted()
        ):
            errors.append(
                f"The shared copy of {transfer.target!r} was deleted while "
                "the period still reads it."
            )
    if errors:
        raise ExecutionPlanningError(format_messages(tuple(errors)))
    shared: dict[ResolvedValueTransfer, SharedTransferCopy] = {}
    for core in values_in_order(mapping=cores, names=program_order):
        for transfer in core.input_transfer_plan:
            if transfer not in transfers:
                continue
            stored = stored_arrays[transfer]
            copy = cache.get(transfer=transfer)
            if copy is None:
                copy = _shared_transfer_copy(
                    stored=stored, transfer=transfer, pending_work=pending_work
                )
                cache = cache.with_copy(transfer=transfer, array=copy, stored=stored)
            shared[transfer] = SharedTransferCopy(stored=stored, copy=copy)
    return _UnitTransferCopies(cache=cache, shared_copies=frozendict(shared))


def _shared_transfer_copy(
    *,
    stored: jax.Array,
    transfer: ResolvedValueTransfer,
    pending_work: PendingSolveWork | None,
) -> jax.Array:
    """Apply one shared transfer, owned by the budgeted solve's completion owner."""
    if pending_work is None:
        return value_transfer.apply_value_transfer(value=stored, transfer=transfer)
    return apply_transfer_with_pending_work(
        owner=pending_work, value=stored, transfer=transfer
    )


def _regime_device_ids(
    *, regime: Regime, visible_device_ids: tuple[int, ...]
) -> frozenset[int]:
    """Return the ids of the devices one regime's nodes are dispatched on.

    An empty placement names no submesh, so the regime runs on every device the
    model uses.

    Args:
        regime: The canonical regime whose nodes are being placed.
        visible_device_ids: The model's device ids, ascending.

    Returns:
        Frozenset of the device ids the regime's dispatches occupy.

    """
    return frozenset(regime.solution.submesh_device_ids) or frozenset(
        visible_device_ids
    )


def _period_shared_transfer_plan(
    *,
    compiled_cores_by_regime: frozendict[RegimeName, frozendict[str, PlannedCore]],
    program_order_by_regime: frozendict[RegimeName, tuple[str, ...]],
    generation: Hashable = None,
) -> tuple[
    frozendict[tuple[Hashable, Hashable], int],
    frozendict[RegimeName, tuple[tuple[Hashable, Hashable], ...]],
]:
    """Count, per shared transfer, how many of this period's regimes read it.

    A regime dispatch commits once for every core it runs, so the count that
    matters for release is per regime, not per core: two cores of one regime
    reading a shared transfer still leave it needing only that regime's own
    commit. A transfer that delivers the stored artifact's own buffer names no
    copy for the cache to hold and is excluded, whatever its
    `reused_by_several_consumers` mark; a selected view is a fresh block even
    when its layout is aligned, so it is counted. Keys are
    `transfer_result_key`s under `generation`, the key the period's cache uses.

    Returns:
        Tuple of the declared consumer count per shared-transfer key, and the
        keys each regime's dispatch commits, in the order of their first read:
        the regime's declared program order, then each program's transfer plan.
        That order is the order of the releases the commits make; neither a
        mapping's order nor a key's hash or generation decides it.

    """
    read_keys = frozendict(
        {
            regime_name: unique_in_order(
                tuple(
                    transfer_result_key(transfer=transfer, generation=generation)
                    for core in values_in_order(
                        mapping=cores, names=program_order_by_regime[regime_name]
                    )
                    for transfer in core.input_transfer_plan
                    if transfer.reused_by_several_consumers
                    and not transfer.delivers_stored_buffer
                )
            )
            for regime_name, cores in compiled_cores_by_regime.items()
        }
    )
    keys_by_regime = frozendict(
        {regime_name: keys for regime_name, keys in read_keys.items() if keys}
    )
    return (
        frozendict(
            {
                key: sum(key in keys for keys in keys_by_regime.values())
                for keys in keys_by_regime.values()
                for key in keys
            }
        ),
        keys_by_regime,
    )


def _roll_continuation_inputs(
    *,
    regimes: frozendict[RegimeName, Regime],
    ages: TimeAxis,
    period: int,
    next_regime_to_V_arr: frozendict[RegimeName, FloatND],
    period_solution: frozendict[RegimeName, FloatND],
    period_continuations: frozendict[RegimeName, ContinuationPayload],
    V_templates: frozendict[RegimeName, ValueTemplate],
    next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload],
) -> tuple[
    frozendict[RegimeName, FloatND],
    frozendict[RegimeName, ContinuationPayload],
]:
    """Roll the per-period continuation mappings forward by one period.

    The V mapping holds the regimes solved this period and carries the value of
    each regime whose stage is not this period's: a program reads each target
    at its next occurrence, where it is active and so solved. A regime inactive
    in its own stage drops out, and nothing keeps its earlier value alive.

    Constant-schema carries keep their template key set and update the entries solved
    this period. Date-specific carries keep only this period's actual publications, so
    an undemanded reader cannot retain another period's operands.

    Returns:
        Tuple of the rolled V mapping and the rolled carry mapping.

    """
    rolled_V_arr = frozendict(
        {
            regime_name: _match_leaf_template_sharding(
                leaf=period_solution[regime_name],
                template_leaf=V_templates[regime_name],
            )
            for regime_name in regimes
            if regime_name in period_solution
        }
        | {
            regime_name: value
            for regime_name, value in next_regime_to_V_arr.items()
            if stage_position(ages=ages, regime=regime_name)
            != period % stages_per_period(ages)
        }
    )
    rolled_continuation = {}
    for regime_name, regime in regimes.items():
        spec = regime.solution.continuation_spec
        if spec is None:
            continue
        if regime_name in period_continuations:
            rolled_continuation[regime_name] = _match_continuation_template_sharding(
                continuation=period_continuations[regime_name],
                template=spec.template_at(period=period),
            )
        elif not spec.templates_by_period:
            rolled_continuation[regime_name] = next_regime_to_continuation[regime_name]
    return rolled_V_arr, frozendict(rolled_continuation)


# A gated edge's continuation slot is keyed by the
# (source regime, target regime) pair — a source has at most one edge per target,
# and the same target is read raw by other regimes, so the edge cannot share the
# plain regime-keyed V slot.
type _EdgeKey = tuple[RegimeName, RegimeName]


def _roll_gated_edges(
    *,
    regimes: frozendict[RegimeName, Regime],
    ages: TimeAxis,
    period: int,
    period_solution: frozendict[RegimeName, FloatND],
    base_state_action_spaces: frozendict[RegimeName, StateActionSpace],
    flat_params: FlatParams,
    edge_templates: frozendict[_EdgeKey, ValueTemplate],
) -> frozendict[_EdgeKey, FloatND]:
    """Fold every gated edge whose target was solved this period.

    For each declared edge whose target regime (and
    every reference regime it reads) was solved in the period just completed,
    evaluate its `Wbar` producer on the still-live period-`t` arrays and
    store it. The returned mapping holds exactly those edges: a source at
    `t - 1` reads the `Wbar` of its period targets only, and each of those is
    folded here, so an edge this period does not fold drops out.

    Which of the two an edge gets is `edge_may_fold_at_period`'s answer, the
    same one forward simulation consults. The fold at period `t` is read by
    the source at `t - 1`, so whether a source exists there decides what an
    unsolved reference regime means: at an unread period it is the legitimate
    boundary no-op of a self-loop edge at its target's earliest active period,
    and the previous `Wbar` stands; at a read period it is a misconfigured
    edge, and the fold refuses rather than feed the source a stale value.

    The gate and the projections are evaluated on the target's grid nodes at
    `period` — the same nodes the target's value function being folded was
    tabulated on. An `AgeSpecializedGrid` keeps `n_points` fixed while its
    bounds move with age, so reading the representative axis instead passes
    every shape check and folds the value at the wrong coordinates.
    """
    rolled: dict[_EdgeKey, FloatND] = {}
    for source_name, target_name in _folded_edge_keys_at_period(
        regimes=regimes,
        period=period,
        solved_regimes=period_solution,
    ):
        edge = regimes[source_name].gated_edges[target_name]
        # The fold compiled for THIS period: the leg fallbacks are interpolated
        # on their own regimes' grids as of the period being folded, which an
        # `AgeSpecializedGrid` moves without changing their shape.
        fold = edge.fold_at(period=period)
        same_period_mapping = build_same_period_mapping_for_fold(
            edge=edge,
            period_solution=period_solution,
        )
        wbar = _evaluate_edge_fold(
            fold=fold,
            fold_period=period,
            fold_age=coordinate_at(ages=ages, step=period),
            target_states=_states_for_period(
                regime=regimes[target_name],
                state_action_space=base_state_action_spaces[target_name],
                period=period,
            ),
            same_period_mapping=same_period_mapping,
            source_flat_params=edge_params(flat_params=flat_params, source=source_name),
            reference_flat_params=build_reference_params_mapping_for_fold(
                edge=edge, flat_params=flat_params
            ),
        )
        rolled[(source_name, target_name)] = _match_leaf_template_sharding(
            leaf=wbar,
            template_leaf=edge_templates[(source_name, target_name)],
        )
    return frozendict(rolled)


def _reject_edge_fold_state_param_collisions(
    *,
    regimes: frozendict[RegimeName, Regime],
    base_state_action_spaces: frozendict[RegimeName, StateActionSpace],
    flat_params: FlatParams,
) -> None:
    """Reject a gated edge whose source params or target states shadow an engine name.

    A gate or route projection is folded on the target's grid,
    where the engine binds its own value and params mappings and the period
    context under reserved argument names. A source edge parameter or target state
    spelled like one of them would be bound as the engine object on one side of
    the solve/simulate seam and as the user's value on the other.

    A gate's own parameters cannot collide with a target state: every gated edge
    slot is qualified as `<target>__<entry>__<param>`, which contains the path
    delimiter, and no state name may contain it.
    """
    errors = []
    for source_name in in_message_order(regimes):
        source = regimes[source_name]
        if not source.gated_edges:
            continue
        source_param_names = {
            key
            for key in edge_params(flat_params=flat_params, source=source_name)
            if is_gated_cell_slot(key)
        }
        for target_name in in_message_order(source.gated_edges):
            edge = source.gated_edges[target_name]
            if not edge.folds_by_period:
                # The target regime is active in no period, so it holds no
                # value to fold and no fold was compiled, so there is no `Wbar`
                # this edge could ever feed.
                continue
            target_state_names = set(base_state_action_spaces[target_name].states)
            # A source flat-param key (or target state) that shadows one of the
            # internal ENGINE argument names is a second solve/simulate divergence
            # of the same class: on the solve side
            # `_evaluate_edge_fold` binds `SAME_PERIOD_V_ARG` to the value mapping
            # and `SAME_PERIOD_PARAMS_ARG` to the reference params, then overwrites
            # those slots with any same-named source flat-param; on the simulate
            # side `_expose` classifies the identical spelling as the engine arg
            # BEFORE it can be recorded as a source param. So a source scalar named
            # `same_period_regime_to_params` opens the gate on solve (scalar) but
            # closes it on simulate (mapping), and a source
            # `same_period_regime_to_V_arr` overwrites the value mapping outright.
            # Reserve the engine names against both source params and target
            # states, whether or not THIS edge binds them. Which of the two
            # params mappings an edge names depends on its topology — a gate
            # reference reads one, a leg fallback the other — so keying the
            # reservation on the signature would let the same spelling be a
            # source param under one topology and engine vocabulary under a
            # neighbouring one. The absence of the name from a fold is what
            # makes it dangerous, not its presence: it is then qualified into
            # the target namespace and fails much later, inside solve.
            engine_args = {
                SAME_PERIOD_V_ARG,
                SAME_PERIOD_PARAMS_ARG,
                EDGE_REF_V_ARG,
                EDGE_REF_PARAMS_ARG,
                *EDGE_PERIOD_CONTEXT_ARGS,
            }
            engine_collisions = sorted(
                engine_args & (source_param_names | target_state_names)
            )
            if engine_collisions:
                errors.append(
                    f"The gated edge '{source_name}' -> '{target_name}' has a gate "
                    f"or projection argument {engine_collisions} that shadows a "
                    "reserved internal engine argument name "
                    f"({sorted(engine_args)}). Such a name is bound as the source "
                    "parameter / target state on one side of the solve/simulate seam "
                    "but as the engine's value/params mapping on the other, so the "
                    "solved `Wbar` and the simulate router would evaluate different "
                    "gates (or crash when a source value overwrites the value "
                    "mapping). Rename the source parameter (or the target state) so "
                    "it does not collide with a reserved engine argument."
                )
    if errors:
        raise ModelInitializationError(format_messages(tuple(errors)))


def _evaluate_edge_fold(
    *,
    fold: CompiledEdgeFold,
    fold_period: int,
    fold_age: FoldAge,
    target_states: frozendict[str, ContinuousState | DiscreteState],
    same_period_mapping: frozendict[RegimeName, FloatND],
    source_flat_params: frozendict[QualifiedName, ParamsLeaf],
    reference_flat_params: frozendict[
        RegimeName, frozendict[QualifiedName, ParamsLeaf]
    ],
    shared_sharding: jax.sharding.Sharding | None = None,
) -> FloatND:
    """Call one edge's fold with exactly the arguments its signature declares.

    Every parameter the fold needs is bound from the SOURCE regime — the fold is
    the source's own continuation object, and its gate / projections are declared
    on the source, so this is the namespace they are written against. (It is also
    the contract the simulate-side gate evaluator and leg projectors must match
    argument for argument; see `_lcm.regime_building.gated_edges
    .EdgeArgProvenance`.) The one exception is a REFERENCE regime's own
    interpolation grid, which belongs to neither the source nor the target:
    those params ride in `reference_flat_params` under
    `Q_and_F.SAME_PERIOD_PARAMS_ARG`, keyed by regime, and the reference readers
    resolve them internally.

    The target regime's grid may carry DISCRETE state axes (an encoded
    categorical, or any other `DiscreteGrid` state) alongside continuous ones,
    so `target_states` is typed as `base_state_action_spaces[target_name].
    states` is at the source — `ContinuousState | DiscreteState`
    (`_lcm.engine.StateActionSpace.states`), not float-only. Narrowing it to
    `FloatND` makes a discrete state raise `BeartypeCallHintParamViolation` at
    the `int32`-vs-float check inside `fold`, even though `get_edge_fold`'s
    `jnp.meshgrid` state broadcast tolerates either dtype.
    """
    surfaces = fold.surfaces
    sig_params = set(inspect.signature(surfaces).parameters)
    kwargs: dict[ReferenceName, QAndFArg] = {
        name: arr for name, arr in target_states.items() if name in sig_params
    }
    kwargs.update(
        {
            name: value
            for name, value in source_flat_params.items()
            if name in sig_params
        }
    )
    kwargs.update(
        bind_edge_period_context(
            func=surfaces,
            fold_period=fold_period,
            fold_age=fold_age,
        )
    )
    kwargs[SAME_PERIOD_V_ARG] = same_period_mapping
    if SAME_PERIOD_PARAMS_ARG in sig_params:
        kwargs[SAME_PERIOD_PARAMS_ARG] = reference_flat_params
    if shared_sharding is not None:
        # The caller owns value-copy lifetimes. Only ordinary fold operands
        # (including the period and age just bound above) are placed here.
        kwargs = {
            name: value
            if name == SAME_PERIOD_V_ARG
            else jax.device_put(value, shared_sharding)
            for name, value in kwargs.items()
        }
    return surfaces(**kwargs)


def _match_continuation_template_sharding(
    *, continuation: ContinuationPayload, template: ContinuationPayload
) -> ContinuationPayload:
    """Place a solved period's continuation on its template's device sharding.

    The parent's cores are AOT-compiled against the continuation template, so
    the template's per-leaf sharding is the calling convention. A producer can
    emit mixed-sharding leaves (value rows derived from the sharded value
    array, endogenous-grid rows broadcast replicated from the asset grid);
    every leaf is placed onto its template counterpart's sharding, a no-op
    where they already agree. Assumes the template of a distributed regime is
    itself sharded — an unsharded template under a distributed state would
    pull the continuation onto one device.
    """
    return jax.tree.map(_match_leaf_pair_sharding, continuation, template)


# keyword-only-exempt: library-callback=jax.tree.map
def _match_leaf_pair_sharding(leaf: ValueND, template_leaf: ValueND) -> ValueND:
    """Place one continuation leaf on its template leaf's sharding."""
    return _match_leaf_template_sharding(leaf=leaf, template_leaf=template_leaf)


def _publish_kernel_value(
    *,
    value: FloatND,
    compiled_cores: frozendict[str, PlannedCore],
    program_order: tuple[str, ...],
    assembled_template: ValueTemplate | None = None,
) -> FloatND:
    """Publish a period value after asserting its planned placement.

    The solve loop supplies the canonical regime value template independently
    of transient program outputs. A query closure may begin with a target tuple
    on a mapped chunk; that first producer cannot define durable publication.

    Every compiled core has already asserted its complete runtime output tree
    against the layout used to lower it at the compiled-core seam; here only the
    value leaf the loop publishes is checked again, since the kernel may have
    unpacked the rest of its tree into channels. The check reads the first
    compiled core the period dispatched, whatever its name, since a
    retention-scoped graph compiles one program under one name and another under
    another. A direct caller without an assembled template checks that layout.
    A core without a resolved layout cannot publish a value: nothing is
    re-placed here. Continuation rolling keeps its independent placement repair,
    which is a different producer/consumer boundary.
    """
    if compiled_cores.keys() != set(program_order):
        raise ValueError("The program order must cover the compiled cores.")
    if not all(isinstance(core, PlannedCore) for core in compiled_cores.values()):
        unplanned = tuple(
            name
            for name in program_order
            if not isinstance(compiled_cores[name], PlannedCore)
        )
        msg = (
            "A period value can be published only through a PlannedCore; "
            f"{unplanned!r} carry no resolved layout."
        )
        raise TypeError(msg)
    if not program_order:
        msg = "A period dispatched no compiled core, so it publishes no value."
        raise ValueError(msg)
    if assembled_template is not None:
        _assert_assembled_value_layout(value=value, template=assembled_template)
        return value
    assert_value_leaf_layout(
        value=value, layout=compiled_cores[program_order[0]].layout
    )
    return value


def _assert_assembled_value_layout(*, value: FloatND, template: ValueTemplate) -> None:
    """Assert that a value assembled from blocks has its template's layout."""
    if (value.shape, value.dtype) != (
        template.shape,
        template.dtype,
    ) or not runtime_shardings_match(
        actual=value.sharding, expected=template.sharding, ndim=value.ndim
    ):
        msg = (
            f"An assembled period value of shape {value.shape}, dtype {value.dtype} "
            f"on {value.sharding} is not its template's: shape {template.shape}, "
            f"dtype {template.dtype} on {template.sharding}."
        )
        raise AssertionError(msg)


def _match_leaf_template_sharding(
    *, leaf: ValueND, template_leaf: ValueND | jax.ShapeDtypeStruct
) -> ValueND:
    """Place one solved array on its template's device sharding (no-op on match).

    Applied where a solved value array is published and where the continuation
    mappings roll forward, for the same reason as the continuations: a compiled
    kernel's output sharding is the backend's choice, so a value array can
    arrive replicated while the templates every consumer (parent cores and the
    AOT-lowered simulate programs) was lowered against are sharded.
    """
    if leaf.sharding == template_leaf.sharding:
        return leaf
    return jax.device_put(leaf, template_leaf.sharding)


def _fail_if_continuation_publisher_returned_none(
    *,
    result: ConsumedKernelOutput,
    regime_name: RegimeName,
    period: int,
    continuation_publishers: frozendict[RegimeName, ContinuationPayload],
    continuation_spec: ContinuationSpec | None = None,
) -> None:
    """Fail loud if a continuation-publishing regime published nothing.

    A regime with a continuation template MUST publish a continuation on every
    active period. If its kernel returns None, `_roll_continuation_inputs` would
    silently roll the stale prior period's carry forward — wrong numbers, not a
    crash — so surface the offending (regime, period) instead.
    """
    expected = (
        regime_name in continuation_publishers
        if continuation_spec is None or not continuation_spec.templates_by_period
        else period in continuation_spec.templates_by_period
    )
    if result.continuation is None and expected:
        msg = (
            f"Regime '{regime_name}' declares a continuation template but its "
            f"kernel returned no continuation in solved period {period}. A "
            f"continuation-based solver must publish a continuation on every "
            f"period it solves."
        )
        raise RuntimeError(msg)


def _dated_continuation_templates(
    *, regimes: frozendict[RegimeName, Regime]
) -> frozendict[RegimeName, frozendict[int, ContinuationPayload]]:
    """Inventory every concrete producer schema under its actual date."""
    return frozendict(
        {
            name: frozendict(spec.templates_by_period)
            for name, regime in regimes.items()
            if (spec := regime.solution.continuation_spec) is not None
            and spec.templates_by_period
        }
    )


def _build_continuation_templates(
    *,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    device_ids: tuple[int, ...] = (),
    process_grid_resolver: ProcessGridResolver | None = None,
) -> tuple[
    frozendict[RegimeName, jax.ShapeDtypeStruct],
    frozendict[RegimeName, ContinuationPayload],
    frozendict[_EdgeKey, jax.ShapeDtypeStruct],
]:
    """Build value templates and representative continuation-input templates.

    Dated continuation schemas are inventoried separately and selected by actual
    producer date when lowering a reader. Constant schemas preserve their
    original pytree structure across periods. The V and
    gated-edge templates occupy no device memory: programs are lowered against
    them but never called with them.

    - the V template holds an abstract array per regime, shaped (and sharded)
      like the regime's V array;
    - the continuation template holds entries only for continuation-publishing
      regimes, in the key order reused every period;
    - the gated-edge template holds an abstract `Wbar` per declared edge,
      shaped like the target regime's V state grid plus the source regime's
      member axis (a singleton source: the target grid alone). Empty for
      models without gated edges, so the default path only gains an empty third
      mapping.
    """
    regime_V_topology = _get_regime_V_shapes_and_shardings(
        regimes=regimes,
        flat_params=flat_params,
        device_ids=device_ids,
        process_grid_resolver=process_grid_resolver,
    )
    next_regime_to_V_arr = frozendict(
        {
            regime_name: _build_V_arr_template(topology=topology)
            for regime_name, topology in regime_V_topology.items()
        }
    )
    next_regime_to_continuation = frozendict(
        {
            regime_name: regime.solution.continuation_template
            for regime_name, regime in regimes.items()
            if regime.solution.continuation_template is not None
        }
    )
    next_edge_to_V_arr = frozendict(
        {
            (source_name, target_name): _build_V_arr_template(topology=topology)
            for source_name, target_name, topology in _iter_edge_topologies(
                regimes=regimes,
                flat_params=flat_params,
                device_ids=device_ids,
                process_grid_resolver=process_grid_resolver,
            )
        }
    )
    return next_regime_to_V_arr, next_regime_to_continuation, next_edge_to_V_arr


def _continuation_templates_for_period(
    *,
    regimes: frozendict[RegimeName, Regime],
    templates: frozendict[RegimeName, ContinuationPayload],
    period: int,
) -> frozendict[RegimeName, ContinuationPayload]:
    """Select actual producer-date schemas before constructing native inputs."""
    selected = {}
    for name, regime in regimes.items():
        spec = regime.solution.continuation_spec
        if spec is None:
            continue
        if spec.templates_by_period:
            if period in spec.templates_by_period:
                selected[name] = spec.template_at(period=period)
        elif name in templates:
            selected[name] = templates[name]
    return frozendict(selected)


def _edge_kwargs(
    *,
    regime: Regime,
    regime_name: RegimeName,
    next_edge_to_V_arr: frozendict[_EdgeKey, ValueTemplate],
) -> frozendict[ReferenceName, frozendict[RegimeName, ValueTemplate]]:
    """Build a source kernel's gated-edge `Wbar` argument, keyed by target.

    The kernel substitutes each entry for the raw target V in
    `next_regime_to_V_arr`. Lowering passes the solve-lifetime templates, so
    every declared edge is present there; execution passes the rolling mapping,
    which holds only the edges folded in the period just completed. A program
    reads the entries of its period targets alone, and each of those is folded,
    so both see the same entries for those targets. Empty for a regime
    declaring no gated edge.
    """
    if not regime.gated_edges:
        return frozendict({})
    return frozendict(
        {
            "edge_regime_to_V_arr": frozendict(
                {
                    target_name: next_edge_to_V_arr[(regime_name, target_name)]
                    for target_name in regime.gated_edges
                    if (regime_name, target_name) in next_edge_to_V_arr
                }
            )
        }
    )


def _iter_edge_topologies(
    *,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    device_ids: tuple[int, ...] = (),
    process_grid_resolver: ProcessGridResolver | None = None,
) -> Iterator[tuple[RegimeName, RegimeName, _RegimeVTopology]]:
    """Yield `(source, target, Wbar topology)` for every declared gated edge.

    An edge's continuation lands on the target regime's state grid, so its axes
    — and the device sharding a `distributed=True` target state asks for — are
    the target's, built by the same sharding plan the target's own V template
    goes through. On top of them sits one replicated channel axis carrying the
    operands the gate and the branches are built from: the channels differ in
    which surface they hold, not in which slice of the target grid they read.

    Both the state-action space and the sharding plan are the target's alone,
    so they are built once per target however many sources reach it. The space
    completes runtime grids from params, which is the expensive half.

    `device_ids` names the model's devices, ascending; empty names every device
    JAX reports.
    """
    target_shapes: dict[RegimeName, tuple[int, ...]] = {}
    target_shardings: dict[RegimeName, jax.sharding.Sharding] = {}
    regime_names = by_position(
        items=regimes, position=lambda name: regimes[name].regime_id
    )
    for source_name in regime_names:
        source = regimes[source_name]
        for target_name in regime_names:
            if target_name not in source.gated_edges:
                continue
            if target_name not in target_shapes:
                target = regimes[target_name]
                target_states = target.solution.state_action_space(
                    regime_params=regime_kernel_params(
                        flat_params=flat_params, regime_name=target_name
                    ),
                    process_grid_resolver=process_grid_resolver,
                ).states
                target_shapes[target_name] = tuple(
                    len(target_states[name]) for name in target.solution.state_names
                )
                devices = placed_devices_for_ids(
                    submesh_device_ids=target.solution.submesh_device_ids,
                    visible_device_ids=device_ids,
                )
                target_shardings[target_name] = placed_V_sharding(
                    sharding_plan=_build_regime_sharding(
                        state_order=target.solution.state_names,
                        grids=target.solution.grids,
                        sharded_state_names=target.solution.sharded_state_names,
                        devices=devices,
                        action_partitions=target.solution.action_partitions,
                    ),
                    state_order=target.solution.state_names,
                    devices=devices,
                )
            shape = target_shapes[target_name]
            sharding = target_shardings[target_name]
            n_channels = source.gated_edges[target_name].channels.count
            if n_channels:
                shape = (*shape, n_channels)
                if isinstance(sharding, jax.NamedSharding):
                    sharding = jax.NamedSharding(
                        mesh=sharding.mesh, spec=jax.P(*sharding.spec, None)
                    )
            yield (
                source_name,
                target_name,
                _RegimeVTopology(shape=shape, sharding=sharding),
            )


def _build_base_state_action_spaces(
    *,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    process_grid_resolver: ProcessGridResolver | None = None,
) -> frozendict[RegimeName, StateActionSpace]:
    """Build each regime's params-completed state-action space once.

    The space is period-invariant within one solve (params are fixed), so
    runtime-grid completion (e.g. process gridpoint computation) runs once
    per regime instead of once per period-regime iteration.
    """
    spaces = frozendict(
        {
            regime_name: regime.solution.state_action_space(
                regime_params=regime_kernel_params(
                    flat_params=flat_params, regime_name=regime_name
                ),
                process_grid_resolver=process_grid_resolver,
            )
            for regime_name, regime in regimes.items()
        }
    )
    _fail_if_carried_rouwenhorst_nodes_differ(regimes=regimes, spaces=spaces)
    return spaces


def _fail_if_carried_rouwenhorst_nodes_differ(
    *,
    regimes: frozendict[RegimeName, Regime],
    spaces: frozendict[RegimeName, StateActionSpace],
) -> None:
    """Check carried Rouwenhorst nodes if either law needs resolution."""
    errors: tuple[str, ...] = ()
    for source_name in in_message_order(regimes):
        source = regimes[source_name]
        carried = tuple(
            (state_name, grid.is_fully_specified)
            for state_name in source.solution.state_names
            if isinstance(
                grid := source.solution.grids.get(state_name), RouwenhorstAR1Process
            )
        )
        if not carried:
            continue
        for target_name in source.solution.reachability.union_targets(
            source=source_name
        ):
            if target_name == source_name:
                continue
            for state_name, source_fixed in carried:
                target_grid = regimes[target_name].solution.grids.get(state_name)
                if not isinstance(target_grid, RouwenhorstAR1Process) or (
                    source_fixed and target_grid.is_fully_specified
                ):
                    continue
                source_nodes = spaces[source_name].states.get(state_name)
                target_nodes = spaces[target_name].states.get(state_name)
                if source_nodes is None or target_nodes is None:
                    continue
                left, right = jax.device_get((source_nodes, target_nodes))
                if not np.array_equal(left, right):
                    errors = (
                        *errors,
                        (
                            f"Rouwenhorst process '{state_name}' carried from "
                            f"'{source_name}' to '{target_name}' requires identical "
                            f"solve nodes. Got {left.tolist()} and {right.tolist()}."
                        ),
                    )
    if errors:
        raise InvalidParamsError(format_messages(errors))


def _drain_V_arr_shards(
    *,
    solution: frozendict[int, frozendict[RegimeName, FloatND | DiskValueEntry]],
) -> None:
    """Block until every V_arr shard is materialised.

    Solve → simulate barrier: backward induction returns sharded V_arrs,
    but the simulate phase must consume materialised arrays rather than
    in-flight kernels. Explicitly traverse the period → regime return schema
    before handing its array leaves to JAX: the immutable inner mappings are a
    public return boundary, not a synchronization mechanism whose correctness
    should depend on global pytree registration. The batched barrier blocks
    per-shard (no host transfer, no cross-device collective); free when kernels
    are already done, the minimum necessary sync when they are not. V stays
    sharded across devices.
    """
    array_leaves = tuple(
        array
        for regime_mapping in solution.values()  # noqa: MOR002 - drain every period independently
        for array in regime_mapping.values()  # noqa: MOR002 - each array is awaited independently
        # A value written to disk is no longer an array in flight.
        if isinstance(array, jax.Array)
    )
    jax.block_until_ready(array_leaves)


type _FoldDispatch = tuple[int, RegimeName, RegimeName]
type _InputDispatch = tuple[int, RegimeName] | _FoldDispatch
type _CoreTriple = tuple[RegimeName, int, str]
type _WidthKey = frozendict[str, int]
type _CoreCandidate = tuple[_CoreTriple, _WidthKey]
type _ConsumerKey = tuple[int, Hashable, Hashable]
# The first candidate bound under a lowering key, and its callable's identity.
type _CallablesByKey = frozendict[Hashable, tuple[_CoreCandidate, Hashable]]


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ProgramExecutionMetadata:
    """Resolved declaration facts retained without pinning argument templates."""

    requirements: CoreExecutionRequirements
    disposition: CoreExecutionDisposition
    scope: ProgramScope
    input_transfer_plan: tuple[ResolvedValueTransfer, ...]
    collects_continuation_read_counts: bool = False
    """Presence derived from the selected numerical output declaration."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CompiledPrograms:
    """Executable graph plus the metadata liveness reads through the same seam."""

    order: tuple[_CoreTriple, ...]
    executables: frozendict[tuple[RegimeName, int], frozendict[str, PlannedCore]]
    metadata: frozendict[_CoreTriple, _ProgramExecutionMetadata]

    input_liveness: PlannedInputLiveness[_InputDispatch, ValueArtifactAddress]
    """The ledger the executables were lowered against; the loop commits to it."""

    donations: frozendict[_CoreTriple, tuple[ResolvedDonation, ...]]
    """Per selected program, the donation decisions its executable carries."""

    donation_fallbacks: frozendict[_CoreTriple, PlannedCore] = dataclasses.field(
        default_factory=lambda: frozendict({})
    )
    """Admitted ordinary alternatives at exactly the selected donating widths."""

    capture_admission: frozendict[
        tuple[str, int], frozendict[str, frozendict[str, int | None]]
    ] = dataclasses.field(default_factory=lambda: frozendict({}))
    """Selected non-donating reservation and residency for requested captures."""


def _select_runtime_donation_cores(
    *,
    compiled_programs: _CompiledPrograms,
    unit: DispatchUnit,
    inputs: SolveInputMappings[FloatND],
    templates: SolveInputMappings[ValueTemplate],
    registry: BufferRegistry,
    logger: logging.Logger,
) -> tuple[
    frozendict[str, PlannedCore],
    frozendict[_CoreTriple, tuple[ResolvedDonation, ...]],
    BufferRegistry,
]:
    """Use an already-admitted ordinary core when actual ownership bars donation.

    Also returns the registry with every input kept for a buffer no executable
    produced held as an owner of that declaration.
    """
    cores = dict(compiled_programs.executables[(unit.regime, unit.period)])
    decisions: dict[_CoreTriple, tuple[ResolvedDonation, ...]] = {}
    for name in unit.programs:
        triple = (unit.regime, unit.period, name)
        donations = compiled_programs.donations.get(triple, ())
        reasons: list[str] = []
        for donation in donations:
            if not donation.donated:
                continue
            for artifact in donation.artifacts:
                reason, registry = _donation_ownership_refusal(
                    artifact=artifact,
                    inputs=inputs,
                    templates=templates,
                    registry=registry,
                )
                if reason is not None:
                    reasons.append(reason)
        if reasons:
            cores[name] = compiled_programs.donation_fallbacks[triple]
            decisions[triple] = ()
            logger.debug("donation withheld at %r: %s", triple, "; ".join(reasons))
        else:
            decisions[triple] = donations
    return frozendict(cores), frozendict(decisions), registry


def _donation_ownership_refusal(
    *,
    artifact: ValueArtifactAddress,
    inputs: SolveInputMappings[FloatND],
    templates: SolveInputMappings[ValueTemplate],
    registry: BufferRegistry,
) -> tuple[str | None, BufferRegistry]:
    """Explain an actual input's ownership conflict without consuming the input.

    The registry comes back unchanged except for an input kept because no
    executable produced its buffer, which becomes a holder of that declaration.
    """
    array = locate_artifact(inputs=inputs, artifact=artifact)
    if not isinstance(array, jax.Array) or array is locate_artifact(
        inputs=templates, artifact=artifact
    ):
        return f"{artifact!r} is not a solve input of its own", registry
    if registry.is_not_produced(array=array):
        return (
            f"{artifact!r} has a buffer no compiled executable produced",
            registry.with_holder(array=array),
        )
    partners = registry.artifacts_sharing(array=array) - {artifact}
    if partners:
        return (
            f"{artifact!r} has a buffer {sorted(partners, key=repr)!r} still name",  # noqa: MOR006 - message; repr order
            registry,
        )
    return None, registry


def _build_planned_input_liveness(
    *,
    regimes: frozendict[RegimeName, Regime],
    program_metadata: frozendict[_CoreTriple, _ProgramExecutionMetadata],
    persistable_artifact_refs: frozenset[ArtifactRef],
    value_storage: Literal["device", "host"] = "device",
) -> PlannedInputLiveness[_InputDispatch, ValueArtifactAddress]:
    """Build one exact-dispatch ledger without authorizing physical release.

    Every declared read of every program is a counted consumer, whatever the
    program's disposition. What the ledger retains is what the selected
    retention keeps in the solve result: every regime value, and every leaf of
    every continuation payload the persistence-oriented retention holds. What
    stays pinned is what no declaration covers: the host-read continuation
    leaves of the EGM family and every reachable input of a program that
    declares no reads. A rolled entry whose producer does not run at its period
    aliases the same address one period later.

    Under host value storage the result keeps no regime value on the device. A
    value then stays there through its own period, while its peers run, and
    through the next one, while the period reading it runs and its copy to the
    host finishes. Every dispatch of those two periods counts as a reader of
    it, so a residency walk drops it exactly when the solve does. A read no
    declaration covers happens while its own dispatch runs, so here it counts
    as a read by that dispatch instead of a pin: pinned, a value or a
    continuation leaf aliasing one would count as resident for the rest of the
    solve, though the solve frees it once the reading period is done. Only the
    residency walk reads such a ledger: release and donation keep the device
    ledger, whose pins never let a release run ahead of an undeclared read, and
    which never hands a value whose copy is in flight to another owner.
    """
    dispatch_accesses: dict[_InputDispatch, tuple[ValueArtifactAddress, ...]] = dict(
        _gated_edge_fold_dispatches(regimes=regimes)
    )
    pinned_artifacts: set[ValueArtifactAddress] = set()

    metadata_by_dispatch: dict[
        tuple[RegimeName, int], dict[str, _ProgramExecutionMetadata]
    ] = {}
    for (regime_name, period, core_name), metadata in program_metadata.items():
        metadata_by_dispatch.setdefault((regime_name, period), {})[core_name] = metadata

    for (regime_name, period), programs in metadata_by_dispatch.items():
        if len(programs) == 1:
            (only,) = programs
            order = (only,)
        else:
            order = core_program_order(
                kernel=regimes[regime_name].solution.period_kernels[period]
            )
        ordered = tuple((name, programs[name]) for name in order if name in programs)
        if len(ordered) != len(programs):
            raise ExecutionPlanningError("Undeclared programs in dispatch metadata.")
        declared, declares_no_reads = _classify_dispatch_value_artifacts(
            programs=ordered,
        )
        undeclared = undeclared_read_pins(
            regimes=regimes,
            regime_name=regime_name,
            period=period,
            declares_no_reads=declares_no_reads,
        )
        if value_storage == "host":
            dispatch_accesses[(period, regime_name)] = unique_in_order(
                (*declared, *undeclared)
            )
        else:
            dispatch_accesses[(period, regime_name)] = declared
            pinned_artifacts.update(undeclared)

    retained = _retained_solution_artifacts(
        regimes=regimes,
        persistable_artifact_refs=persistable_artifact_refs,
    )
    if value_storage == "host":
        values_by_period: dict[int, list[ValueArtifactAddress]] = {}
        for artifact in retained:
            if artifact.kind is ValueArtifactKind.REGIME_VALUE:
                values_by_period.setdefault(artifact.period, []).append(artifact)
        retained = tuple(
            artifact
            for artifact in retained
            if artifact.kind is not ValueArtifactKind.REGIME_VALUE
        )
        for dispatch, reads in tuple(dispatch_accesses.items()):  # noqa: MOR002 - snapshot so entries can be rebound; each key is handled alone
            period = dispatch[0]
            dispatch_accesses[dispatch] = unique_in_order(
                (
                    *reads,
                    *values_by_period.get(period, ()),
                    *values_by_period.get(period + 1, ()),
                )
            )
    known = frozenset(
        {
            *retained,
            *pinned_artifacts,
            *(artifact for reads in dispatch_accesses.values() for artifact in reads),
        }
    )
    return PlannedInputLiveness.declared(
        dispatch_accesses=frozendict(dispatch_accesses),
        pinned_artifacts=tuple(pinned_artifacts),  # noqa: MOR006 - PlannedInputLiveness makes a frozenset of it
        retained_artifacts=retained,
        aliases=_rolled_aliases(regimes=regimes, artifacts=known),
    )


def _commit_wave(
    *,
    wave: tuple[DispatchUnit, ...],
    step: int,
    keys_by_regime: frozendict[RegimeName, tuple[tuple[Hashable, Hashable], ...]],
    cache: PeriodTransferCache,
    pending_outputs: tuple[ValueND, ...],
    registry: BufferRegistry,
    liveness: PlannedInputLiveness[_InputDispatch, ValueArtifactAddress],
    candidates: tuple[tuple[ValueArtifactAddress, _InputDispatch], ...],
) -> tuple[
    PeriodTransferCache,
    BufferRegistry,
    PlannedInputLiveness[_InputDispatch, ValueArtifactAddress],
    tuple[tuple[ValueArtifactAddress, _InputDispatch], ...],
]:
    """Commit every unit of a dispatched wave, in unit order.

    Each unit commits its shared transfer keys in their declared order, then
    its planned inputs. A commit returns the cache it leaves behind next to the
    one it was made on; both, and the snapshot of the period's outputs a
    release waits for, end with this frame, so no earlier cache keeps a copy
    alive past the wave that closed it.

    Returns:
        Tuple of the cache, the registry, the input ledger and the period's
        release candidates after the wave's commits.

    """
    for unit in wave:
        for key in keys_by_regime.get(unit.regime, ()):
            commit = cache.with_committed_consumer(
                key=key, pending_outputs=pending_outputs, registry=registry
            )
            cache = commit.cache
            registry = commit.outcome.registry
        liveness, newly_closed = liveness.with_committed(dispatch=(step, unit.regime))
        candidates = _with_newly_closed(
            candidates=candidates,
            newly_closed=newly_closed,
            dispatch=(step, unit.regime),
        )
    return cache, registry, liveness, candidates


def _with_newly_closed(
    *,
    candidates: tuple[tuple[ValueArtifactAddress, _InputDispatch], ...],
    newly_closed: tuple[ValueArtifactAddress, ...],
    dispatch: _InputDispatch,
) -> tuple[tuple[ValueArtifactAddress, _InputDispatch], ...]:
    """Append the keys one commit closed, in its order, each with its closer.

    A key an earlier commit already listed keeps that commit as its closer.
    """
    listed = frozenset(artifact for artifact, _ in candidates)
    return (
        *candidates,
        *((artifact, dispatch) for artifact in newly_closed if artifact not in listed),
    )


def _release_closed_period_inputs(
    *,
    ledger: PlannedInputLiveness[_InputDispatch, ValueArtifactAddress],
    registry: BufferRegistry,
    candidates: tuple[tuple[ValueArtifactAddress, _InputDispatch], ...],
    inputs: SolveInputMappings[FloatND],
    templates: SolveInputMappings[ValueTemplate],
    pending_outputs: tuple[ValueND, ...],
    logger: logging.Logger,
    release_enabled: bool,
    before_delete: BeforeArrayDelete | None = None,
) -> tuple[
    frozendict[RegimeName, FloatND],
    frozendict[RegimeName, ContinuationPayload],
    frozendict[_EdgeKey, FloatND],
    BufferRegistry,
]:
    """Release every candidate the period's inputs still hold and substitute it.

    Returns the three mappings and the registry the releases leave behind.

    Candidates are the keys the period's commits closed since the last call, each
    with the dispatch that closed it; the caller passes each once, so a key is
    released once. They come commit after commit, each commit's keys in the
    order `PlannedInputLiveness.with_committed` lists them (the dispatch's
    declared accesses), and are released in that order. A key the
    mappings do not address (its buffer left them at an earlier roll), and one
    whose array is the solve-lifetime template leaf, need no physical action and
    are dropped.

    With `release_enabled` false nothing is freed and the mappings come back
    unchanged: an eager dispatch is an ordinary Python call whose outputs may be
    any object its inputs contained, so no buffer it touched is known to be one
    the engine produced. The ledger is unaffected either way — it counts
    consumers, and releasing is a separate decision — but its eligibility is
    never consulted on that path, so an `ExecutionPlanningError` from a release
    of a still-read key cannot fire under `enable_jit=False`.
    """
    if not release_enabled:
        return (
            inputs.next_regime_to_V_arr,
            inputs.next_regime_to_continuation,
            inputs.next_edge_to_V_arr,
            registry,
        )
    located: dict[Hashable, jax.Array] = {}
    by_dispatch: dict[_InputDispatch, list[ValueArtifactAddress]] = {}
    for artifact, dispatch in candidates:
        array = locate_artifact(inputs=inputs, artifact=artifact)
        if not isinstance(array, jax.Array):
            # Abstract schema descriptors never identify a retireable buffer.
            continue
        if array is locate_artifact(inputs=templates, artifact=artifact):
            # The mappings hold the solve-lifetime template here: either the
            # last period read it, or a donated key closed at a later commit
            # and its leaf has already been substituted. Neither is a buffer
            # this solve may free.
            continue
        located[artifact] = array
        by_dispatch.setdefault(dispatch, []).append(artifact)
    for dispatch, artifacts in by_dispatch.items():
        outcome = release_closed_artifacts(
            ledger=ledger,
            registry=registry,
            artifacts=tuple(artifacts),
            arrays_by_artifact=frozendict(located),
            pending_outputs=pending_outputs,
            closing_dispatch=dispatch,
            logger=logger,
            before_delete=before_delete,
        )
        registry = outcome.registry
        for record in outcome.records:
            released_artifact = cast("ValueArtifactAddress", record.artifact)
            if locate_artifact(inputs=inputs, artifact=released_artifact) is not None:
                inputs = substitute_artifact(
                    inputs=inputs, templates=templates, artifact=released_artifact
                )
    return (
        inputs.next_regime_to_V_arr,
        inputs.next_regime_to_continuation,
        inputs.next_edge_to_V_arr,
        registry,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _DonatedInput:
    """One array a dispatch donates, with the buffer identity it had beforehand.

    The identity is taken before the dispatch because a donated array cannot
    report it afterwards; the registry is told to forget the buffer by it.
    """

    artifact: ValueArtifactAddress
    """The artifact key the donated array carries."""

    array: jax.Array
    """The array handed to the executable."""

    identity: BufferIdentity
    """The buffer identity of `array` before the dispatch."""


def _donated_input_arrays(
    *,
    donations: frozendict[_CoreTriple, tuple[ResolvedDonation, ...]],
    unit: DispatchUnit,
    inputs: SolveInputMappings[FloatND],
    templates: SolveInputMappings[ValueTemplate],
    registry: BufferRegistry,
) -> tuple[_DonatedInput, ...]:
    """Locate every array this unit's executables donate and check its aliases.

    The executable was lowered to donate the argument, so a buffer that another
    key still names, or one no dispatch produced, would be freed under its
    owner's feet; the plan is refused here rather than executed. The template
    leaf is never a donated input, and no two programs of one unit may donate
    one buffer: the second would receive what the first handed away.
    """
    located: list[_DonatedInput] = []
    seen: set[ValueArtifactAddress] = set()
    for program in unit.programs:
        for donation in donations.get((unit.regime, unit.period, program), ()):
            if not donation.donated:
                continue
            for artifact in donation.artifacts:
                if artifact in seen:
                    msg = (
                        f"Dispatch {(unit.period, unit.regime)!r} lowered two "
                        f"programs to donate {artifact!r}; one buffer is handed "
                        "over once."
                    )
                    raise ExecutionPlanningError(msg)
                seen.add(artifact)
                located.append(
                    _locate_donated_input(
                        artifact=artifact,
                        argument=donation.argument,
                        unit=unit,
                        inputs=inputs,
                        templates=templates,
                        registry=registry,
                    )
                )
    return tuple(located)


def _locate_donated_input(
    *,
    artifact: ValueArtifactAddress,
    argument: str,
    unit: DispatchUnit,
    inputs: SolveInputMappings[FloatND],
    templates: SolveInputMappings[ValueTemplate],
    registry: BufferRegistry,
) -> _DonatedInput:
    """Find one donated array and refuse a buffer the solve does not own."""
    array = locate_artifact(inputs=inputs, artifact=artifact)
    if not isinstance(array, jax.Array) or array is locate_artifact(
        inputs=templates, artifact=artifact
    ):
        msg = (
            f"Dispatch {(unit.period, unit.regime)!r} was lowered to donate "
            f"{argument!r}, but {artifact!r} is not a solve input of its own."
        )
        raise ExecutionPlanningError(msg)
    if registry.is_not_produced(array=array):
        msg = (
            f"Dispatch {(unit.period, unit.regime)!r} would donate {artifact!r}, "
            "whose buffer no compiled executable produced."
        )
        raise ExecutionPlanningError(msg)
    partners = registry.artifacts_sharing(array=array) - {artifact}
    if partners:
        msg = (
            f"Dispatch {(unit.period, unit.regime)!r} would donate {artifact!r}, "
            f"whose buffer {sorted(partners, key=repr)!r} still name."  # noqa: MOR006 - message; repr order
        )
        raise ExecutionPlanningError(msg)
    return _DonatedInput(
        artifact=artifact, array=array, identity=buffer_identity(array=array)
    )


def _retire_donated_inputs(
    *,
    donated_inputs: tuple[_DonatedInput, ...],
    dispatch: _InputDispatch,
    inputs: SolveInputMappings[FloatND],
    templates: SolveInputMappings[ValueTemplate],
    pending_outputs: tuple[tuple[ValueND, ...], _DispatchOutputs],
    registry: BufferRegistry,
    logger: logging.Logger,
    before_delete: BeforeArrayDelete | None = None,
) -> tuple[
    frozendict[RegimeName, FloatND],
    frozendict[RegimeName, ContinuationPayload],
    frozendict[_EdgeKey, FloatND],
    BufferRegistry,
]:
    """Forget every donated buffer and put its template leaf in the mappings.

    Nothing is decided before one `block_until_ready` over the outputs of every
    dispatch of the period so far, this one included: a donated buffer may
    reappear as an output shard, and a backend that accepted the annotation
    without reusing the buffer leaves an array a computation still in flight
    reads. Such an array is deleted here, since the ledger has no consumer left
    for it, and the fallback is logged. The registry forgets the buffer by the
    identity recorded before the dispatch, which is the only form a deleted
    array still admits.
    """
    if not donated_inputs:
        return (
            inputs.next_regime_to_V_arr,
            inputs.next_regime_to_continuation,
            inputs.next_edge_to_V_arr,
            registry,
        )
    jax.block_until_ready(tuple(pending_outputs))
    for donated in donated_inputs:
        registry = registry.without_identity(identity=donated.identity)
        if not donated.array.is_deleted():
            if before_delete is not None:
                before_delete(arrays=(donated.array,))
            donated.array.delete()
            logger.debug(
                "donation of %r by dispatch %r fell back to release",
                donated.artifact,
                dispatch,
                extra={
                    "artifact_key": donated.artifact,
                    "donating_dispatch": dispatch,
                },
            )
        else:
            logger.debug(
                "donated %r of dispatch %r",
                donated.artifact,
                dispatch,
                extra={
                    "artifact_key": donated.artifact,
                    "donating_dispatch": dispatch,
                },
            )
        inputs = substitute_artifact(
            inputs=inputs, templates=templates, artifact=donated.artifact
        )
    return (
        inputs.next_regime_to_V_arr,
        inputs.next_regime_to_continuation,
        inputs.next_edge_to_V_arr,
        registry,
    )


def _classify_dispatch_value_artifacts(
    *,
    programs: tuple[tuple[str, _ProgramExecutionMetadata], ...],
) -> tuple[tuple[ValueArtifactAddress, ...], bool]:
    """Collect one dispatch's declared reads and whether any program declares none.

    A planned program's resolved transfer plan must name exactly its declared
    targets; a dense or host-driven program has no plan and contributes its
    declarations directly. A program that declares nothing may still read any
    reachable value through its builder, which the caller pins conservatively.
    """
    declared: list[ValueArtifactAddress] = []
    declares_no_reads = False

    for core_name, metadata in programs:
        declared_targets = tuple(
            read.target for read in metadata.requirements.value_reads
        )
        if not declared_targets:
            declares_no_reads = True
            continue
        if metadata.disposition is CoreExecutionDisposition.PLANNED:
            planned_targets = tuple(
                transfer.target for transfer in metadata.input_transfer_plan
            )
            if planned_targets != declared_targets:
                msg = (
                    "A resolved input plan disagrees with its CoreProgram "
                    f"declaration for core {core_name!r}: planned="
                    f"{planned_targets!r}, declared={declared_targets!r}."
                )
                raise RuntimeError(msg)
        declared.extend(declared_targets)

    return _unique_value_artifacts(tuple(declared)), declares_no_reads


def _rolled_aliases(
    *,
    regimes: frozendict[RegimeName, Regime],
    artifacts: frozenset[ValueArtifactAddress],
) -> frozendict[ValueArtifactAddress, ValueArtifactAddress]:
    """Map each rolled key to the key of the same buffer one period later.

    A regime value or continuation leaf of a regime inactive at its period, and
    a gated continuation with no fold dispatch at its period, are entries the
    period roll carries forward unchanged; each is the buffer the same address
    names one period later.
    """
    n_steps = _model_n_steps(regimes=regimes)
    fold_dispatches = frozenset(_gated_edge_fold_dispatches(regimes=regimes))
    aliases: dict[ValueArtifactAddress, ValueArtifactAddress] = {
        alias: origin
        for regime in regimes.values()
        if (spec := regime.solution.continuation_spec) is not None
        for alias, origin in spec.stored_value_aliases().items()
    }
    pending = list(artifacts)  # noqa: MOR006 - worklist of a closure; the result is a set
    while pending:
        artifact = pending.pop()
        if artifact in aliases or artifact.period >= n_steps - 1:
            continue
        if artifact.kind is ValueArtifactKind.GATED_CONTINUATION:
            produced = (
                artifact.period,
                artifact.regime,
                artifact.target_regime,
            ) in fold_dispatches
        else:
            produced = artifact.period in regimes[artifact.regime].active_periods
        if produced:
            continue
        later = dataclasses.replace(artifact, period=artifact.period + 1)
        aliases[artifact] = later
        pending.append(later)
    return frozendict(aliases)


def _unique_value_artifacts(
    artifacts: tuple[ValueArtifactAddress, ...],
) -> tuple[ValueArtifactAddress, ...]:
    """Deduplicate one dispatch in declaration order."""
    return unique_in_order(artifacts)


def _by_regime_id(*, regimes: frozendict[RegimeName, Regime]) -> tuple[RegimeName, ...]:
    """Order a solve or its active subset by model id."""
    return tuple(
        by_position(items=regimes, position=lambda name: regimes[name].regime_id)
    )


def _retained_solution_artifacts(
    *,
    regimes: frozendict[RegimeName, Regime],
    persistable_artifact_refs: frozenset[ArtifactRef],
) -> tuple[ValueArtifactAddress, ...]:
    """Pin every artifact the selected retention keeps in the public result.

    Every regime value is kept under every retention. A continuation payload is
    kept only where persistence-oriented retention selected its exact address,
    and then every leaf of it is retained: the result hands the whole payload
    back, so freeing one leaf leaves an unreadable artifact behind.

    The ledger speaks only in releasable input addresses, and the continuation
    payload is the one retained channel that has them — a replay or auxiliary
    key names a payload that appears in no rolling input mapping, so there is no
    address for the ledger to retain on its behalf. That those payloads can
    still *share a buffer* with a releasable leaf is a physical question, and
    `BufferRegistry.with_passed_through` answers it at each dispatch.
    """
    values = tuple(
        ValueArtifactAddress(
            kind=ValueArtifactKind.REGIME_VALUE,
            period=period,
            regime=regime_name,
        )
        for regime_name in _by_regime_id(regimes=regimes)
        for period in regimes[regime_name].active_periods
    )
    return values + _retained_continuation_leaves(
        regimes=regimes, persistable_artifact_refs=persistable_artifact_refs
    )


def _retained_continuation_leaves(
    *,
    regimes: frozendict[RegimeName, Regime],
    persistable_artifact_refs: frozenset[ArtifactRef],
) -> tuple[ValueArtifactAddress, ...]:
    """Address every leaf of every continuation payload persistence keeps."""
    continuation_specs = frozendict(
        {
            regime_name: regime.solution.continuation_spec
            for regime_name, regime in regimes.items()
            if regime.solution.continuation_spec is not None
        }
    )
    leaves: list[ValueArtifactAddress] = []
    for ref in sorted(persistable_artifact_refs):
        spec = continuation_specs.get(ref.regime)
        template = published_continuation_template(
            continuation_specs=continuation_specs, target=ref.regime, period=ref.step
        )
        if spec is None or template is None or spec.artifact_key != ref.key:
            continue
        leaves.extend(
            ValueArtifactAddress(
                kind=ValueArtifactKind.CONTINUATION_LEAF,
                period=ref.step,
                regime=ref.regime,
                artifact_key=ref.key,
                leaf_path=leaf_path,
            )
            for leaf_path in template.leaves()
        )
    return unique_in_order(tuple(leaves))


def gated_edge_fold_value_reads(
    *, regimes: frozendict[RegimeName, Regime], period: int
) -> tuple[ValueRead, ...]:
    """Declare every same-period value the gated-edge folds of one period read.

    The fold of an edge evaluates the target's value and each reference regime's
    value on the target's own grid nodes at the folded period, so each is one
    counted consumer of that period's value.
    """
    reads: list[ValueRead] = []
    for source_name in _by_regime_id(regimes=regimes):
        source = regimes[source_name]
        for target_name in by_position(
            items=source.gated_edges, position=lambda name: regimes[name].regime_id
        ):
            edge = source.gated_edges[target_name]
            readers = (edge.target, *edge.reference_regimes)
            if not all(period in regimes[name].active_periods for name in readers):
                continue
            reads.extend(
                ValueRead(
                    target=ValueArtifactAddress(
                        kind=ValueArtifactKind.REGIME_VALUE,
                        period=period,
                        regime=name,
                    ),
                    source=ValueConsumerAddress(
                        source_period=period,
                        source_regime=source_name,
                        core_key=_fold_core_key(target_name=target_name),
                        channel=ValueInputChannel.SAME_PERIOD_VALUE,
                        path=(name,),
                    ),
                )
                for name in readers
            )
    return tuple(reads)


def _fold_core_key(*, target_name: RegimeName) -> str:
    """Name the engine-owned fold of the edge into one target regime."""
    return f"gated_edge_fold:{target_name}"


def _folded_edge_keys_at_period(
    *,
    regimes: frozendict[RegimeName, Regime],
    period: int,
    solved_regimes: Container[RegimeName],
) -> tuple[_EdgeKey, ...]:
    """Name every gated edge whose `Wbar` is folded on one period's values.

    The single enumeration the liveness declaration, the fold itself, and the
    fold's commit all read, so a declared fold dispatch and a committed one name
    the same edges. `solved_regimes` is the set of regimes holding a value at
    `period`: the regimes active there while the ledger is declared, the
    period's published values while the solve loop runs.
    """
    return tuple(
        (source_name, target_name)
        for source_name in _by_regime_id(regimes=regimes)
        for target_name in by_position(
            items=regimes[source_name].gated_edges,
            position=lambda name: regimes[name].regime_id,
        )
        if edge_may_fold_at_period(
            edge=regimes[source_name].gated_edges[target_name],
            source_name=source_name,
            fold_period=period,
            solved_regimes=solved_regimes,
            source_reads_wbar=source_reads_folded_wbar(
                source_active_periods=regimes[source_name].active_periods,
                fold_period=period,
            ),
        )
    )


def _gated_edge_fold_dispatches(
    *,
    regimes: frozendict[RegimeName, Regime],
) -> frozendict[_FoldDispatch, tuple[ValueArtifactAddress, ...]]:
    """Plan one dispatch per gated-edge fold the induction will evaluate.

    A fold's dispatch id is `(period, source, target)`, so it is identified
    apart from the `(period, regime)` core dispatches of the same period and
    from every other edge folded there.
    """
    dispatches: dict[_FoldDispatch, tuple[ValueArtifactAddress, ...]] = {}
    for period in range(_model_n_steps(regimes=regimes)):
        reads_by_consumer: dict[tuple[RegimeName, str], list[ValueArtifactAddress]] = {}
        for read in gated_edge_fold_value_reads(regimes=regimes, period=period):
            reads_by_consumer.setdefault(
                (read.source.source_regime, read.source.core_key), []
            ).append(read.target)
        for source_name, target_name in _folded_edge_keys_at_period(
            regimes=regimes,
            period=period,
            solved_regimes=_regimes_active_at_period(regimes=regimes, period=period),
        ):
            reads = reads_by_consumer.get(
                (source_name, _fold_core_key(target_name=target_name)), []
            )
            if reads:
                dispatches[(period, source_name, target_name)] = (
                    _unique_value_artifacts(tuple(reads))
                )
    return frozendict(dispatches)


def _regimes_active_at_period(
    *,
    regimes: frozendict[RegimeName, Regime],
    period: int,
) -> frozenset[RegimeName]:
    """Name the regimes holding a solved value at one period."""
    return frozenset(
        regime_name
        for regime_name, regime in regimes.items()
        if period in regime.active_periods
    )


def _model_n_steps(*, regimes: frozendict[RegimeName, Regime]) -> int:
    """Return the number of periods the model spans, as its regimes record it."""
    return max(
        (regime.solution.reachability.n_steps for regime in regimes.values()),
        default=0,
    )


def _regime_retains_replay(*, regime: Regime, retain_replay: bool) -> bool:
    """Whether one regime's normal retention dispatches every replay program.

    A simulation policy is consumed only through the regime's declared replay
    route. A regime without one (a standalone case-piece NB-EGM regime, whose
    simulation reads the grid argmax) dispatches its values-only programs under
    every retention, so a replay output is never assembled only to be discarded.
    Persistence-oriented retention is resolved separately through exact artifact
    identities rather than widening this boolean.
    """
    return retain_replay and (
        regime.simulation.egm_policy_read is not None
        or regime.simulation.external_replay_route is not None
    )


def _resident_inventory_by_triple(
    *,
    order: tuple[_CoreTriple, ...],
    regimes: frozendict[RegimeName, Regime],
    ledger: PlannedInputLiveness,
    templates: SolveInputMappings[ValueTemplate],
    program_metadata: frozendict[_CoreTriple, _ProgramExecutionMetadata],
    device_ids: tuple[int, ...],
    fixed_bytes: frozendict[int, int] = frozendict({}),
) -> frozendict[_CoreTriple, ResidentInventory]:
    """Predict, per core triple, the live inventory at its scheduled position.

    The schedule walked is the one the loop will run: `plan_period_waves` over
    each period's active regimes at their placement's device sets, periods
    descending, a period's gated-edge folds after its last wave. Every core of
    a regime-period cell shares the cell's number, because a kernel dispatches
    its cores together as one unit.

    The snapshot retains every live alias group. Only a candidate's own aligned
    reads surviving compiler pruning may later be excluded from its resident
    bytes. Stored sources of copies remain charged. Concrete fixed owners,
    whole-period shared-copy reservations and the declared transfer-operator
    scratch add conservative per-device burdens; they may overlap compiler
    storage and do not predict exact allocator peaks.

    Every route charges that scratch, on every endpoint device of every planned
    transfer operator, so a cell whose reads cross a mesh boundary is admitted on
    the complete footprint of the copy and not only on what it delivers.

    Sizes come from the solve-lifetime templates, which are period-invariant,
    so an artifact of any period finds the template of what it names.
    """
    program_keys_by_cell = _program_keys_by_cell(triples=order)
    footprints = _artifact_footprints(ledger=ledger, templates=templates)
    device_ids_by_regime = frozendict(
        {
            regime_name: _regime_device_ids(
                regime=regime, visible_device_ids=device_ids
            )
            for regime_name, regime in regimes.items()
        }
    )
    resident = plan_resident_inventory(
        waves_by_period=frozendict(
            {
                period: _scheduled_waves(
                    regimes=regimes,
                    period=period,
                    program_keys_by_cell=program_keys_by_cell,
                    program_metadata=program_metadata,
                    footprints=footprints,
                    device_ids_by_regime=device_ids_by_regime,
                )
                for period in range(_model_n_steps(regimes=regimes))
            }
        ),
        fold_dispatches=_fold_output_artifacts(regimes=regimes),
        ledger=ledger,
        # The planner keys footprints by any hashable artifact, the ledger's keys.
        footprints=frozendict[Hashable, ArtifactFootprint](footprints.items()),
    )
    copies_by_period = {
        period: _period_copy_reservations(period=period, metadata=program_metadata)
        for period in range(_model_n_steps(regimes=regimes))
    }
    scratch_by_period = {
        period: _period_transfer_scratch_reservations(
            period=period, metadata=program_metadata, device_ids=device_ids
        )
        for period in range(_model_n_steps(regimes=regimes))
    }
    counters_by_period = {
        period: _period_feasibility_counter_reservations(
            active=_regimes_active_at_period(regimes=regimes, period=period),
            device_ids_by_regime=device_ids_by_regime,
        )
        for period in range(_model_n_steps(regimes=regimes))
    }
    read_counters_by_period = {
        period: _period_continuation_counter_reservations(
            active=frozenset(
                name
                for (name, entry_period, _), metadata in program_metadata.items()
                if entry_period == period and metadata.collects_continuation_read_counts
            ),
            device_ids_by_regime=device_ids_by_regime,
        )
        for period in range(_model_n_steps(regimes=regimes))
    }
    return frozendict(
        {
            (regime_name, period, core_key): dataclasses.replace(
                resident[(period, regime_name)],
                fixed_bytes=frozendict(
                    {
                        **fixed_bytes,
                        **{
                            device: fixed_bytes.get(device, 0)
                            + counters_by_period[period].get(device, 0)
                            + read_counters_by_period[period].get(device, 0)
                            for device in counters_by_period[period].keys()
                            | read_counters_by_period[period].keys()
                        },
                    }
                ),
                shared_copies=copies_by_period[period],
                transfer_scratch_bytes=scratch_by_period[period],
            )
            for (regime_name, period), core_keys in program_keys_by_cell.items()
            for core_key in core_keys
        }
    )


def _period_continuation_counter_reservations(
    *,
    active: frozenset[RegimeName],
    device_ids_by_regime: frozendict[RegimeName, frozenset[int]],
) -> frozendict[int, int]:
    """Reserve one pair per enabled period cell and one invariant merge pair."""
    if not active:
        return frozendict({})
    size = 2 * np.dtype(np.int32).itemsize * (len(active) + 1)
    devices = frozenset().union(*(device_ids_by_regime[name] for name in active))
    return frozendict(dict.fromkeys(sorted(devices), size))


def _period_feasibility_counter_reservations(
    *,
    active: frozenset[RegimeName],
    device_ids_by_regime: frozendict[RegimeName, frozenset[int]],
) -> frozendict[int, int]:
    """Reserve the period's native feasibility counters until its barrier.

    Every active regime can publish a native count pair, and merging invariant
    blocks holds one more. The configured count dtype covers GridSearch's exact
    summaries and conservatively covers narrower counters from other solvers.
    Each pair is charged on every device an active regime runs on, which
    conservatively covers wherever a replicated counter is placed;
    a device no active regime runs on holds none.
    """
    size = 2 * get_feasibility_count_dtype().itemsize * (len(active) + 1)
    return frozendict(
        dict.fromkeys(
            sorted(frozenset().union(*(device_ids_by_regime[name] for name in active))),
            size,
        )
    )


def _period_copy_reservations(
    *,
    period: int,
    metadata: frozendict[_CoreTriple, _ProgramExecutionMetadata],
) -> frozendict[Hashable, ArtifactFootprint]:
    """Reserve each shared destination throughout its period, including aliases.

    Runtime caches a destination by artifact and required layout, or by the
    selected block of it a value view reads, whose aligned selection is a fresh
    buffer as well. Its release can
    be delayed when a copy shares a source shard, so whole-period retention is a
    conservative bound instead of a prediction of the allocator's release instant.
    """
    return frozendict(
        {
            transfer_result_key(transfer=transfer): ArtifactFootprint(
                bytes_per_device=transfer.cost.per_device_bytes,
                device_ids=tuple(
                    sorted(device.id for device in transfer.source_sharding.device_set)
                ),
            )
            for triple, program in metadata.items()
            if triple[1] == period
            for transfer in program.input_transfer_plan
            if transfer.reused_by_several_consumers
            and not transfer.delivers_stored_buffer
        }
    )


def _period_transfer_scratch_reservations(
    *,
    period: int,
    metadata: frozendict[_CoreTriple, _ProgramExecutionMetadata],
    device_ids: tuple[int, ...],
) -> frozendict[int, int]:
    """Bound all pending copy scratch on every endpoint device of one period.

    An operator's declared temporary bytes are what it holds beyond its result,
    on each device it touches — for a copy onto another mesh, a second whole
    value, charged on the stored value's devices as well as the reader's. The
    charge lands on every endpoint, so a device that only sources a copy is
    admitted on the stored shards plus that scratch rather than escaping the
    comparison because no kernel of the cell runs there.

    This deliberately overlaps every copy miss with every core's compiler peak;
    it is a declared conservative envelope, not measured allocator scratch.
    Shared artifact/layout copies count once, while unshared occurrences can all
    be pending simultaneously. An endpoint outside the admission devices has no
    planned ceiling to be compared against, so it is refused rather than charged.
    """
    scratch: dict[int, int] = {}
    shared: set[Hashable] = set()
    for triple, program in metadata.items():
        if triple[1] != period:
            continue
        for transfer in program.input_transfer_plan:
            if transfer.delivers_stored_buffer:
                continue
            cost = transfer.cost
            unplanned = sorted(frozenset(cost.devices) - frozenset(device_ids))
            if unplanned:
                msg = (
                    f"A planned transfer of {transfer.target} has endpoints "
                    f"{unplanned} outside the admission devices."
                )
                raise ExecutionPlanningError(msg)
            if transfer.reused_by_several_consumers:
                key = transfer_result_key(transfer=transfer)
                if key in shared:
                    continue
                shared.add(key)
            for device in cost.devices:
                scratch[device] = scratch.get(device, 0) + cost.temporary_bytes
    return frozendict(scratch)


def _internal_reservations_by_cell(
    *,
    programs: frozendict[_CoreCandidate, ResolvedCoreProgram],
    templates: frozendict[_CoreCandidate, frozendict[ReferenceName, ShapeDtypePytree]],
    value_templates: frozendict[RegimeName, ValueTemplate],
    value_axis_names: frozendict[RegimeName, tuple[StateName, ...]],
) -> frozendict[tuple[RegimeName, int], int]:
    """Reserve runtime-owned arrays across all cores of their cell.

    These are not allocations owned by abstract templates. The existing producer
    validator establishes width-invariant subtrees; taking the maximum across
    candidate templates also keeps this reservation conservative if that contract
    is extended. A known abstract output sharding supplies its per-device payload;
    otherwise the full logical payload is reserved on every cell device. Neither
    fallback placement nor alias overlap is claimed to be exact allocator storage.

    A value assembled from two or more invariant blocks also holds its complete
    destination while later block cores run. Those cores report only one block's
    output, so charge that destination once per cell, independent of code count
    and width candidates. A one-code value is returned directly and needs none.
    """
    by_cell: dict[tuple[RegimeName, int], dict[tuple[Hashable, ...], int]] = {}
    assembly_bytes: dict[tuple[RegimeName, int], int] = {}
    host_templates: dict[tuple[RegimeName, int, str], ShapeDtypePytree] = {}
    native_by_cell: dict[tuple[RegimeName, int], dict[str, ResolvedCoreProgram]] = {}
    for candidate, program in programs.items():
        cell = candidate[0][:2]
        sizes = by_cell.setdefault(cell, {})
        representative = native_by_cell.setdefault(cell, {}).setdefault(
            candidate[0][2], program
        )
        if (
            representative.requirements.internal_schedule
            != program.requirements.internal_schedule
        ):
            raise ExecutionPlanningError(
                "Native candidates disagree on their internal schedule."
            )
        if (binding := program.invariant_binding) is not None and (
            value_templates[cell[0]].shape[
                value_axis_names[cell[0]].index(binding.state_name)
            ]
            > 1
        ):
            size = per_device_footprint(array=value_templates[cell[0]]).bytes_per_device
            assembly_bytes[cell] = max(assembly_bytes.get(cell, 0), size)
        for name, reference in program.requirements.internal_inputs.items():
            size = sum(
                _internal_leaf_bytes(leaf=leaf)
                for leaf in jax.tree.leaves(templates[candidate][name])
                if isinstance(leaf, jax.ShapeDtypeStruct)
            )
            key = (reference.producer, reference.label)
            sizes[key] = max(sizes.get(key, 0), size)
        for label, tree in program.requirements.host_buffers.items():
            owner = (*cell, label)
            if owner in host_templates and (
                jax.tree.structure(host_templates[owner]) != jax.tree.structure(tree)
                or tuple(jax.tree.leaves(host_templates[owner]))
                != tuple(jax.tree.leaves(tree))
            ):
                raise ExecutionPlanningError(
                    f"Host buffer {owner!r} has conflicting templates."
                )
            host_templates[owner] = tree
            sizes[("host", label, "template")] = sum(
                _internal_leaf_bytes(leaf=leaf) for leaf in jax.tree.leaves(tree)
            )
    for cell, members in native_by_cell.items():
        # The cores of a cell must agree on one schedule, so the distinct
        # schedules form a set and none is singled out by its position.
        schedules = frozenset(
            program.requirements.internal_schedule for program in members.values()
        )
        if not any(schedules):
            continue
        if len(schedules) != 1:
            raise ExecutionPlanningError(
                "Every cell core must declare the same closed internal schedule."
            )
        (schedule,) = schedules
        sizes = by_cell[cell]
        peak = _scheduled_internal_peak(
            programs=frozendict(members), sizes=frozendict(sizes), schedule=schedule
        )
        host_sizes = {
            key: value
            for key, value in sizes.items()
            if len(key) == _HOST_OWNER_KEY_LENGTH
        }
        by_cell[cell] = {**host_sizes, ("closed_schedule_peak",): peak}
    return frozendict(
        {
            cell: sum(sizes.values()) + assembly_bytes.get(cell, 0)
            for cell, sizes in by_cell.items()
        }
    )


_HOST_OWNER_KEY_LENGTH = 3


def _scheduled_internal_peak(
    *,
    programs: frozendict[str, ResolvedCoreProgram],
    sizes: frozendict[tuple[Hashable, ...], int],
    schedule: tuple[InternalDispatch, ...],
) -> int:
    """Validate actual graph bindings, then charge output-before-input-release peaks."""
    required = {
        name
        for name, program in programs.items()
        if program.internal_outputs or program.requirements.internal_inputs
    }
    if {step.name for step in schedule} != required:
        raise ExecutionPlanningError(
            "Closed internal schedule omits or adds a graph program."
        )
    for name in required:
        program = programs[name]
        if program.internal_outputs:
            _require_complete_internal_output_roles(program=program)
    accesses = _internal_schedule_accesses(
        programs=programs, sizes=sizes, schedule=schedule
    )
    ledger = PlannedInputLiveness.declared(dispatch_accesses=accesses)
    live: dict[tuple[str, int, str], int] = {}
    peak = 0
    for step in schedule:
        for spec in programs[step.name].internal_outputs:
            key = step.name, spec.label
            if key not in sizes:
                raise ExecutionPlanningError(
                    "Closed internal output has no inventoried consumer template."
                )
            live[(*step.identity, spec.label)] = sizes[key]
        # A returned output exists while all inputs of its reader still exist.
        peak = max(peak, sum(live.values()))
        ledger, _closed = ledger.with_committed(dispatch=step.identity)
        for artifact in tuple(live):
            if ledger.is_release_eligible(artifact=artifact):
                del live[artifact]
    ledger.assert_solve_complete()
    return peak


def _require_complete_internal_output_roles(*, program: ResolvedCoreProgram) -> None:
    """Every held producer leaf must belong to an inventoried internal subtree."""
    for path, _role in jax.tree.flatten_with_path(program.output_roles)[0]:
        steps = tuple(
            key.idx
            if isinstance(key, jax.tree_util.SequenceKey)
            else key.key
            if isinstance(key, jax.tree_util.DictKey)
            else key.name
            for key in path
        )
        if not any(
            steps[: len(spec.path)] == spec.path for spec in program.internal_outputs
        ):
            raise ExecutionPlanningError(
                "Closed internal schedule has an unowned producer output leaf."
            )


def _internal_schedule_accesses(
    *,
    programs: frozendict[str, ResolvedCoreProgram],
    sizes: frozendict[tuple[Hashable, ...], int],
    schedule: tuple[InternalDispatch, ...],
) -> frozendict[tuple[str, int], tuple[tuple[str, int, str], ...]]:
    """Require every binding to name an actual, preceding output generation."""
    seen: set[tuple[str, int]] = set()
    generations: dict[str, set[int]] = {}
    accesses: dict[tuple[str, int], tuple[tuple[str, int, str], ...]] = {}
    for step in schedule:
        if step.identity in seen:
            raise ExecutionPlanningError(
                "Closed internal schedule repeats a generation."
            )
        program = programs[step.name]
        refs = program.requirements.internal_inputs
        if step.inputs.keys() != refs.keys():
            raise ExecutionPlanningError(
                "Closed internal schedule has missing or extra reader bindings."
            )
        reads = []
        for operand in sorted(step.inputs):
            producer = step.inputs[operand]
            ref = refs[operand]
            if producer[0] != ref.producer or producer not in seen:
                raise ExecutionPlanningError(
                    "Closed internal schedule has an unresolved producer generation."
                )
            labels = {spec.label for spec in programs[ref.producer].internal_outputs}
            if ref.label not in labels or (ref.producer, ref.label) not in sizes:
                raise ExecutionPlanningError(
                    "Closed internal schedule lacks a complete output template."
                )
            reads.append((*producer, ref.label))
        accesses[step.identity] = tuple(reads)
        seen.add(step.identity)
        generations.setdefault(step.name, set()).add(step.generation)
    if any(values != set(range(len(values))) for values in generations.values()):
        raise ExecutionPlanningError(
            "Closed internal schedule has missing generation identities."
        )
    consumed = {artifact for reads in accesses.values() for artifact in reads}
    produced = {
        (*step.identity, spec.label)
        for step in schedule
        for spec in programs[step.name].internal_outputs
    }
    if produced != consumed:
        raise ExecutionPlanningError(
            "Closed internal schedule has an unconsumed output generation."
        )
    return frozendict(accesses)


def _internal_leaf_bytes(*, leaf: jax.ShapeDtypeStruct) -> int:
    """Use declared abstract output placement, or a full-device upper bound."""
    if isinstance(leaf.sharding, jax.sharding.Sharding):
        return layout_footprint(
            sharding=leaf.sharding,
            shape=leaf.shape,
            item_bytes=leaf.dtype.itemsize,
        ).bytes_per_device
    return leaf.size * leaf.dtype.itemsize


def _program_keys_by_cell(
    *, triples: tuple[_CoreTriple, ...]
) -> frozendict[tuple[RegimeName, int], tuple[str, ...]]:
    """Group core keys by regime-period cell, in producer order."""
    cells: dict[tuple[RegimeName, int], list[str]] = {}
    for regime_name, period, core_key in triples:
        cells.setdefault((regime_name, period), []).append(core_key)
    return frozendict({cell: tuple(keys) for cell, keys in cells.items()})


def _fold_output_artifacts(
    *, regimes: frozendict[RegimeName, Regime]
) -> frozendict[tuple[int, RegimeName, RegimeName], ValueArtifactAddress]:
    """Address the gated continuation every edge fold of the solve produces."""
    folds: dict[tuple[int, RegimeName, RegimeName], ValueArtifactAddress] = {}
    for dispatch in _gated_edge_fold_dispatches(regimes=regimes):
        period, source_name, target_name = dispatch
        folds[(period, source_name, target_name)] = ValueArtifactAddress(
            kind=ValueArtifactKind.GATED_CONTINUATION,
            period=period,
            regime=source_name,
            target_regime=target_name,
        )
    return frozendict(folds)


def _artifact_footprints(
    *, ledger: PlannedInputLiveness, templates: SolveInputMappings[ValueTemplate]
) -> frozendict[ValueArtifactAddress, ArtifactFootprint]:
    """Size every planned artifact the solve-lifetime templates address."""
    footprints: dict[ValueArtifactAddress, ArtifactFootprint] = {}
    for artifact in ledger.remaining_counts:
        template = locate_artifact(inputs=templates, artifact=artifact)
        if template is not None:
            footprints[artifact] = per_device_footprint(array=template)
    return frozendict(footprints)


def _scheduled_waves(
    *,
    regimes: frozendict[RegimeName, Regime],
    period: int,
    program_keys_by_cell: frozendict[tuple[RegimeName, int], tuple[str, ...]],
    program_metadata: frozendict[_CoreTriple, _ProgramExecutionMetadata],
    footprints: frozendict[ValueArtifactAddress, ArtifactFootprint],
    device_ids_by_regime: frozendict[RegimeName, frozenset[int]],
) -> tuple[tuple[ScheduledUnit, ...], ...]:
    """Describe one period's dispatch waves the way the loop plans them."""
    active = {
        regime_name: regime
        for regime_name, regime in regimes.items()
        if period in regime.active_periods
        and program_keys_by_cell.get((regime_name, period))
    }
    waves = plan_period_waves(
        nodes=tuple(
            ScheduledNode(period=period, regime=regime_name, program=core_key)
            for regime_name in _by_regime_id(regimes=regimes)
            if regime_name in active
            for core_key in program_keys_by_cell[(regime_name, period)]
        ),
        device_sets=frozendict(
            {regime_name: device_ids_by_regime[regime_name] for regime_name in active}
        ),
    )
    return tuple(
        tuple(
            _scheduled_unit(
                unit=unit,
                program_metadata=program_metadata,
                footprints=footprints,
                device_ids=tuple(sorted(device_ids_by_regime[unit.regime])),
            )
            for unit in wave
        )
        for wave in waves
    )


def _scheduled_unit(
    *,
    unit: DispatchUnit,
    program_metadata: frozendict[_CoreTriple, _ProgramExecutionMetadata],
    footprints: frozendict[ValueArtifactAddress, ArtifactFootprint],
    device_ids: tuple[int, ...],
) -> ScheduledUnit:
    """Describe one dispatch unit's outputs and its pass-through inputs.

    The unit produces the sized artifacts addressed at its own cell; a gated
    continuation is produced by an edge fold instead, which the walk registers
    at the end of the period.
    """
    produced = tuple(
        artifact
        for artifact in footprints  # noqa: MOR002 - all outputs enter the live set together
        if artifact.kind is not ValueArtifactKind.GATED_CONTINUATION
        and artifact.period == unit.period
        and artifact.regime == unit.regime
    )
    return ScheduledUnit(
        period=unit.period,
        regime=unit.regime,
        device_ids=device_ids,
        produces=produced,
        consumes=_unique_value_artifacts(
            tuple(
                artifact
                for core_key in unit.programs
                for artifact in _aligned_input_artifacts(
                    metadata=program_metadata[(unit.regime, unit.period, core_key)]
                )
            )
        ),
        output_bytes_per_device=sum(
            footprints[artifact].bytes_per_device for artifact in produced
        ),
    )


def _aligned_input_artifacts(
    *, metadata: _ProgramExecutionMetadata
) -> tuple[ValueArtifactAddress, ...]:
    """Name the values one program's executable is handed without a copy.

    A planned program's transfer says whether the executable receives the stored
    buffer itself. An aligned transport of a selected view still receives a
    fresh block, so its stored owner remains live. A program with no plan
    reads its declared values directly.
    """
    if metadata.input_transfer_plan:
        return tuple(
            transfer.target
            for transfer in metadata.input_transfer_plan
            if transfer.delivers_stored_buffer
        )
    return tuple(read.target for read in metadata.requirements.value_reads)


def _candidate_resident_bytes(
    *,
    compiled: jax.stages.Compiled,
    program: ResolvedCoreProgram,
    internal_arguments: frozendict[ReferenceName, ShapeDtypePytree],
    inventory: ResidentInventory,
) -> int:
    """Measure one admission candidate's residency at its position.

    Admission measures every candidate through this name. A refusal comparing
    storages reads the same bytes through `_resident_bytes_excluding_reads`,
    which is not an admission measurement.
    """
    return _resident_bytes_excluding_reads(
        compiled=compiled,
        program=program,
        internal_arguments=internal_arguments,
        inventory=inventory,
    )


def _resident_bytes_excluding_reads(
    *,
    compiled: jax.stages.Compiled,
    program: ResolvedCoreProgram,
    internal_arguments: frozendict[ReferenceName, ShapeDtypePytree],
    inventory: ResidentInventory,
) -> int:
    """Exclude only this specialization's aligned, compiler-live read buffers.

    Logical read occurrences identify scheduled storage. Template pointer aliases
    are deliberately irrelevant: representatives need not share the identities of
    the future runtime artifacts they size. Pruning changes neither declared reads
    nor their release times; it changes which inputs compiler accounting covers.
    """
    arguments = program.arguments | internal_arguments
    compiler_input_paths(compiled=compiled, arguments=arguments)
    _, input_shardings = compiled.input_shardings
    aligned_sources = (
        frozenset(
            transfer.source
            for transfer in program.input_transfer_plan
            if transfer.delivers_stored_buffer
        )
        if program.input_transfer_plan
        else frozenset(read.source for read in program.requirements.value_reads)
    )
    consumes = _unique_value_artifacts(
        tuple(
            read.target
            for read in program.requirements.value_reads
            if read.source in aligned_sources
            and _compiler_reads_source(shardings=input_shardings, source=read.source)
        )
    )
    copied_inputs: set[Hashable] = set()
    temporary_bytes: dict[int, int] = {}
    for transfer in program.input_transfer_plan:
        if transfer.delivers_stored_buffer:
            continue
        kept = _compiler_reads_source(shardings=input_shardings, source=transfer.source)
        if transfer.reused_by_several_consumers:
            if kept:
                copied_inputs.add(transfer_result_key(transfer=transfer))
        elif not kept:
            # Unshared occurrences are allocated separately, even if they name
            # the same artifact. A pruned occurrence still reaches device_put.
            size = transfer.cost.per_device_bytes
            for device in transfer.source_sharding.device_set:
                temporary_bytes[device.id] = temporary_bytes.get(device.id, 0) + size
    return inventory.resident_bytes(
        consumes=consumes,
        consumed_copies=frozenset(copied_inputs),
        temporary_bytes=frozendict(temporary_bytes),
    )


def _compiler_reads_source(
    *,
    shardings: dict[str, CompiledShardingTree],  # noqa: IMM001 - jax: a compiled executable's input shardings, a dict
    source: ValueConsumerAddress,
) -> bool:
    """Read one exact declared locator from the validated public input tree.

    JAX reconstructs original mapping keys and container structure even when a
    custom registration's flattened keys are positional. No pointer matching or
    assumptions about registration order enter the logical read occurrence.
    """
    node = shardings[source.argument or source.channel.value]
    for segment in source.path:
        if isinstance(node, Mapping):
            node = node[cast("str", segment)]
        elif isinstance(node, tuple):
            node = node[cast("int", segment)]
        else:
            node = getattr(node, str(segment))
    return isinstance(node, jax.sharding.Sharding)


def _triples_within_budget(
    *,
    triples: tuple[_CoreTriple, ...],
    resident_bytes_by_triple: frozendict[_CoreTriple, int],
    budget_bytes: int | None,
) -> tuple[_CoreTriple, ...]:
    """Name the cores whose position still leaves room for a workspace.

    A core whose resident bytes already reach the budget is served by no width,
    so lowering its frontier would compile, on the very device that cannot host
    them, candidates that are refused either way. It is left out of the
    compilation waves entirely and refused by name when selection reaches it,
    with no compiled candidate of its own.
    """
    if budget_bytes is None:
        return triples
    return tuple(
        triple for triple in triples if resident_bytes_by_triple[triple] < budget_bytes
    )


class _CellBudgetError(WorkspaceBudgetError):
    """A budget-only refusal tied to one actual regime-period core.

    With the smallest refused reservation, the resident bytes and the budget,
    `halvings` is how often a reservation proportional to the workspace width
    must halve before it fits beside the resident bytes; one otherwise.
    `floor_bytes` are the resident bytes no narrower workspace changes, and
    `host_fits` is whether a compiled candidate fits under host value storage.
    `reservations_by_width` holds each compiled width's reservation, of which
    `reservation_bytes` is the smallest.
    """

    def __init__(
        self,
        *,
        message: str,
        triple: _CoreTriple,
        reservation_bytes: int | None = None,
        reservations_by_width: frozendict[_WidthKey, int] | None = None,
        resident_bytes: int = 0,
        budget_bytes: int = 0,
        floor_bytes: int = 0,
        host_fits: bool = False,
    ) -> None:
        super().__init__(message)
        self.triple = triple
        self.reservation_bytes = reservation_bytes
        self.reservations_by_width = frozendict(reservations_by_width or {})
        self.resident_bytes = resident_bytes
        self.budget_bytes = budget_bytes
        self.floor_bytes = floor_bytes
        self.host_fits = host_fits
        room = budget_bytes - resident_bytes
        halvings = 1
        if reservation_bytes is not None and room > 0:
            while reservation_bytes > room << halvings:
                halvings += 1
        self.halvings = halvings

    @property
    def reservation_readings(self) -> frozendict[_WidthKey, int]:
        """Each compiled width's reservation, or the smallest under one key."""
        if self.reservations_by_width:
            return self.reservations_by_width
        if self.reservation_bytes is None:
            return frozendict({})
        return frozendict({frozendict({}): self.reservation_bytes})


class _CellBudgetRefusalsError(WorkspaceBudgetError):
    """Every budget-only refusal of one planning pass, in selection order."""

    def __init__(self, errors: tuple[_CellBudgetError, ...]) -> None:
        super().__init__(" ".join(str(error) for error in errors))
        self.errors = errors


def _workspace_chunk(*, regime: Regime, period: int) -> int | None:
    """Return the cells per chunk of a period's kernel, through any wrapper.

    `None` for a kernel that has no chunk to narrow.
    """
    kernel = regime.solution.period_kernels[period]
    # A wrapping kernel keeps the chunked kernel it wraps as its base.
    while not hasattr(kernel, "chunk_size") and hasattr(kernel, "base"):
        kernel = getattr(kernel, "base")  # noqa: B009
    chunk = getattr(kernel, "chunk_size", None)
    return chunk if isinstance(chunk, int) else None


def _fail_if_narrowing_cannot_fit(
    *,
    error: _CellBudgetError,
    previous: tuple[frozendict[_WidthKey, int], int],
    chunk: int,
) -> None:
    """Refuse a core once narrowing shows no narrower workspace would fit it.

    Each compiled width's reservation is taken as a part fixed by the core plus
    a part proportional to its chunk, and the core's refusals before and after
    one narrowing give both parts. Widths are read separately because the
    smallest reservation across widths is not of that form when the smallest
    width changes between chunks. Only when every width was refused at both
    chunks and none of their fixed parts fits beside the bytes no narrowing
    changes is the core refused, since every narrower chunk is then refused
    too. The fixed parts are extrapolated from two chunks, not measured.

    Raises:
        WorkspaceBudgetError: No width's fixed part fits beside the floor.

    """
    previous_readings, previous_chunk = previous
    readings = error.reservation_readings
    if chunk >= previous_chunk or not readings.keys() <= previous_readings.keys():
        return
    room = error.budget_bytes - error.floor_bytes
    fixed_parts = frozenset(
        max(
            0,
            round(
                reservation
                - max(0, previous_readings[width] - reservation)
                / (previous_chunk - chunk)
                * chunk
            ),
        )
        for width, reservation in readings.items()
    )
    if any(fixed <= room for fixed in fixed_parts):
        return
    previous_reservation = min(previous_readings[width] for width in readings)
    msg = (
        f"{error} Narrowing the workspace from {previous_chunk} to {chunk} cells "
        f"per chunk lowered the smallest compiler reservation only from "
        f"{previous_reservation} to {min(readings.values())} bytes. Extrapolated "
        f"from these two chunks, at least {min(fixed_parts)} bytes of it do not "
        "shrink with the chunk at any compiled width, and beside the "
        f"{error.floor_bytes} resident bytes no narrowing lowers they exceed "
        f"the {error.budget_bytes}-byte budget, so no narrower workspace fits. "
        "To try a narrower chunk anyway, set it directly with "
        "`ExecutionConfig(axis_widths={'query_cell': ...})`."
    )
    refusal = WorkspaceBudgetError(msg)
    for note in getattr(error, "__notes__", ()):
        refusal.add_note(note)
    raise refusal from error


def _narrow_native_closure(
    *, regimes: frozendict[RegimeName, Regime], error: _CellBudgetError
) -> frozendict[RegimeName, Regime]:
    """Rebuild an entire native closure before lowering its smaller candidate.

    Only a measured budget refusal enters this path. Malformed reports, layouts,
    statuses and other planning errors remain fatal. No candidate has dispatched.
    """
    name, period, _core = error.triple
    regime = regimes[name]
    kernel = regime.solution.period_kernels[period]
    narrow = getattr(kernel, "narrow_workspace", None)
    replacement = None if narrow is None else narrow(halvings=error.halvings)
    if replacement is None:
        raise error
    kernels = dict(regime.solution.period_kernels)
    kernels[period] = replacement
    updated = dataclasses.replace(
        regime,
        solution=dataclasses.replace(
            regime.solution, period_kernels=frozendict(kernels)
        ),
    )
    return frozendict({**regimes, name: updated})


def _written_period_entries(
    *, written: tuple[WrittenPeriod, ...]
) -> tuple[
    frozendict[int, frozendict[RegimeName, DiskValueEntry]],
    frozendict[int, frozendict[RegimeName, DiskPolicyEntry]],
]:
    """Return the entries reading written periods from disk, values then policies.

    They replace the periods' host copies; a period without policies has none.
    """
    return (
        frozendict({period.period: frozendict(period.values) for period in written}),
        frozendict(
            {
                period.period: frozendict(period.policies)
                for period in written
                if period.policies
            }
        ),
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _HostStorageFit:
    """What a cell refused under device storage would need under host storage."""

    what: str
    """What the bytes are, as the refusal names them."""

    needed_bytes: int
    """Those bytes in the plan host storage makes."""

    fits: bool
    """Whether they fit the budget."""


def _stored_values_note(
    *, execution: ResolvedExecution, host: _HostStorageFit | None = None
) -> str:
    """Return the clause naming host storage when solved values count as resident.

    Empty under host storage, which already keeps them off the device. With
    `host`, the clause says what the cell would need under host storage and
    whether that fits. Leading space included, so a caller appends it to a
    sentence.
    """
    if execution.value_storage_kind != "device":
        return ""
    if host is None:
        return (
            " The resident bytes include the values of every period solved so far; "
            "ExecutionConfig(value_storage='host') keeps those in host memory and "
            "leaves only the periods still being read on the device."
        )
    outcome = (
        "which fits the budget: switch to host storage instead of narrowing the "
        "workspace."
        if host.fits
        else "which still exceeds the budget, so host storage alone does not "
        "make this cell fit."
    )
    return (
        " The resident bytes include the values of every period solved so far. "
        "Under ExecutionConfig(value_storage='host'), which keeps only the periods "
        f"still being read on the device, {host.what} would be "
        f"{host.needed_bytes} bytes, {outcome}"
    )


def _host_storage_inventory(
    *,
    order: tuple[_CoreTriple, ...],
    regimes: frozendict[RegimeName, Regime],
    program_metadata: frozendict[_CoreTriple, _ProgramExecutionMetadata],
    persistable_artifact_refs: frozenset[ArtifactRef],
    templates: SolveInputMappings[ValueTemplate],
    device_ids: tuple[int, ...],
    fixed_bytes: frozendict[int, int],
    internal_bytes: frozendict[tuple[RegimeName, int], int],
) -> frozendict[_CoreTriple, ResidentInventory]:
    """Place every cell in the plan host value storage makes.

    A device-storage solve builds this only to say whether a cell it refuses
    would fit under host storage; its own plan keeps every solved value.
    """
    inventory = _resident_inventory_by_triple(
        order=order,
        regimes=regimes,
        ledger=_build_planned_input_liveness(
            regimes=regimes,
            program_metadata=program_metadata,
            persistable_artifact_refs=persistable_artifact_refs,
            value_storage="host",
        ),
        templates=templates,
        program_metadata=program_metadata,
        device_ids=device_ids,
        fixed_bytes=fixed_bytes,
    )
    return frozendict(
        {
            triple: dataclasses.replace(
                position, internal_bytes=internal_bytes[triple[:2]]
            )
            for triple, position in inventory.items()
        }
    )


def _narrowing_floor_bytes(*, inventory: ResidentInventory) -> int:
    """Return the resident bytes no narrower workspace of the cell changes.

    That is everything the cell competes with on its busiest device except its
    own internal-output reservation, the one part a narrower kernel shrinks:
    stored values, its peers' outputs, solve-lifetime owners and transfer
    scratch.
    """
    return dataclasses.replace(inventory, internal_bytes=0).resident_bytes()


def _fail_if_a_floor_fills_the_budget(
    *,
    triples: tuple[_CoreTriple, ...],
    resident_inventory: frozendict[_CoreTriple, ResidentInventory],
    host_storage_inventory: Callable[[], frozendict[_CoreTriple, ResidentInventory]]
    | None,
    budget_bytes: int,
    execution: ResolvedExecution,
    logger: logging.Logger,
) -> None:
    """Refuse before compiling a cell whose floor alone reaches the budget.

    No workspace width fits such a cell, and narrowing never lowers its floor,
    so compiling the solve's programs and narrowing would only end in the same
    refusal, after every compilation wave. The refusal is raised at once,
    never narrowed.

    Raises:
        WorkspaceBudgetError: A cell's floor reaches the budget.

    """
    for triple in triples:
        inventory = resident_inventory[triple]
        floor = _narrowing_floor_bytes(inventory=inventory)
        if floor < budget_bytes:
            continue
        _log_resident_split(
            logger=logger, triple=triple, breakdown=inventory.resident_breakdown()
        )
        host = None
        if host_storage_inventory is not None:
            host_floor = _narrowing_floor_bytes(
                inventory=host_storage_inventory()[triple]
            )
            host = _HostStorageFit(
                what="those bytes",
                needed_bytes=host_floor,
                fits=host_floor < budget_bytes,
            )
        raise _width_selection_failure(
            triple=triple,
            resident_bytes=inventory.resident_bytes(),
            transfer_scratch_bytes=inventory.transfer_scratch_bytes,
            budget_bytes=budget_bytes,
            execution=execution,
            error=WorkspaceBudgetError(
                f"Of the bytes resident at the node's position, {floor} are ones no "
                "narrower workspace lowers; they reach the budget, so nothing was "
                "compiled."
            ),
            floor_bytes=floor,
            host=host,
        )


def _host_storage_fit(
    *,
    candidates: tuple[_CoreCandidate, ...],
    lowering_keys: frozendict[_CoreCandidate, Hashable],
    fallback_keys: frozendict[_CoreCandidate, Hashable],
    compiled: frozendict[Hashable, jax.stages.Compiled],
    memory_by_lowering_key: frozendict[Hashable, CompilerMemoryReservation],
    resolved_programs: frozendict[_CoreCandidate, ResolvedCoreProgram],
    internal_templates: frozendict[
        _CoreCandidate, frozendict[ReferenceName, ShapeDtypePytree]
    ],
    device_inventory: ResidentInventory,
    host_inventory: ResidentInventory,
    budget_bytes: int,
) -> _HostStorageFit | None:
    """Return what a refused cell's compiled candidates need under host storage.

    A candidate needs what admission charges it: the larger, over its compiled
    variants, of a variant's compiler reservation plus the bytes it leaves
    resident in the plan. The cell needs its cheapest candidate's total. A
    fallback not compiled yet is not counted.

    `None` when no candidate was compiled, or when the cell's total fits the
    budget under device storage too: the refusal then has another cause, which
    switching storage does not touch.
    """

    def _needed(inventory: ResidentInventory) -> int | None:
        totals: list[int] = []
        for candidate in candidates:
            primary = lowering_keys.get(candidate)
            if primary is None:
                continue
            keys = tuple(
                key
                for key in unique_in_order(
                    (primary, fallback_keys.get(candidate, primary))
                )
                if key in compiled and key in memory_by_lowering_key
            )
            if keys:
                totals.append(
                    max(
                        memory_by_lowering_key[key].reservation_bytes
                        + _resident_bytes_excluding_reads(
                            compiled=compiled[key],
                            program=resolved_programs[candidate],
                            internal_arguments=internal_templates[candidate],
                            inventory=inventory,
                        )
                        for key in keys
                    )
                )
        return min(totals, default=None)

    on_device = _needed(device_inventory)
    if on_device is None or on_device <= budget_bytes:
        return None
    needed = cast("int", _needed(host_inventory))
    return _HostStorageFit(
        what="the smallest total of its compiled candidates, compiler reservation "
        "plus resident bytes,",
        needed_bytes=needed,
        fits=needed <= budget_bytes,
    )


_RESIDENT_SPLIT_OWNERS = 8


def _log_resident_split(
    *, logger: logging.Logger, triple: _CoreTriple, breakdown: ResidentBreakdown
) -> None:
    """Warn with what a refused cell's busiest device holds, summing to its total.

    Live alias groups are aggregated by the kind and owning regime of the stored
    value they name; groups naming no stored value count as `other`. The largest
    owners are listed and the rest summed into one remainder.
    """
    owners: dict[str, int] = {}
    for group, size in breakdown.live.items():
        address = min(
            (key for key in group if isinstance(key, ValueArtifactAddress)),
            key=repr,
            default=None,
        )
        owner = "other" if address is None else f"{address.kind}:{address.regime}"
        owners[owner] = owners.get(owner, 0) + size
    ranked = [
        (owner, owners[owner])
        for _, owner in sorted((-size, owner) for owner, size in owners.items())
    ]
    shown = ranked[:_RESIDENT_SPLIT_OWNERS]
    rest = ranked[_RESIDENT_SPLIT_OWNERS:]
    live = [f"live[{owner}]={size}" for owner, size in shown]
    if rest:
        live.append(
            f"live[remainder of {len(rest)} owners]={sum(size for _, size in rest)}"
        )
    regime_name, period, core_key = triple
    logger.warning(
        "Resident split for regime %r period %d core %r on device %d: total=%d = "
        "%s + internal=%d + peer_outputs=%d + fixed_owners=%d + transfer_scratch=%d",
        regime_name,
        period,
        core_key,
        breakdown.device_id,
        breakdown.total,
        " + ".join(live) if live else "live=0",
        breakdown.internal_bytes,
        breakdown.peer_bytes,
        breakdown.fixed_bytes,
        breakdown.transfer_scratch_bytes,
    )


def _width_selection_failure(
    *,
    triple: _CoreTriple,
    resident_bytes: int,
    transfer_scratch_bytes: frozendict[int, int],
    budget_bytes: int,
    execution: ResolvedExecution,
    error: ExecutionPlanningError,
    skipped_fallback_evaluations: int = 0,
    reservations_by_width: frozendict[_WidthKey, int] | None = None,
    floor_bytes: int = 0,
    host: _HostStorageFit | None = None,
) -> ExecutionPlanningError:
    """Name the cell a workspace refusal belongs to and what it competed with.

    The budget named here is the effective one, so the message also states the
    request it came from whenever the devices capped it. The resident bytes
    already contain the transfer charge; it is named separately because a cell
    refused over a copy it only reads is otherwise indistinguishable from one
    refused over its own stored values.
    """
    regime_name, period, core_key = triple
    scratch = max(transfer_scratch_bytes.values(), default=0)
    msg = (
        f"Regime {regime_name!r} at period {period} cannot select a workspace "
        f"width for core {core_key!r}: the plan keeps {resident_bytes} bytes "
        f"resident on its busiest device against a {budget_bytes}-byte budget, "
        f"of which the period's transfer operators reserve up to {scratch} bytes "
        f"on a single device."
        f"{_stored_values_note(execution=execution, host=host)}"
        f"{execution.device_memory_cap_note()} {error}"
    )
    if skipped_fallback_evaluations:
        msg += (
            f" Fallback evaluation skipped for {skipped_fallback_evaluations} "
            "rejected candidate(s) whose donating variant already exceeded the "
            "budget."
        )
    return (
        _CellBudgetError(
            message=msg,
            triple=triple,
            reservation_bytes=min((reservations_by_width or {}).values(), default=None),
            reservations_by_width=reservations_by_width,
            resident_bytes=resident_bytes,
            budget_bytes=budget_bytes,
            floor_bytes=floor_bytes,
            host_fits=host is not None and host.fits,
        )
        if isinstance(error, WorkspaceBudgetError)
        else ExecutionPlanningError(msg)
    )


def _select_period_programs(
    *,
    regime: Regime,
    regime_name: RegimeName,
    period: int,
    retain_replay: bool,
    persistable_artifact_refs: frozenset[ArtifactRef],
    collect_continuation_read_counts: bool = False,
) -> frozendict[str, CoreProgram]:
    """Select one cell's programs from exact model-authoritative artifact keys."""
    selected_artifact_keys = _selected_artifact_keys_for_cell(
        persistable_artifact_refs=persistable_artifact_refs,
        regime_name=regime_name,
        period=period,
    )
    native_graph = core_program_graph(kernel=regime.solution.period_kernels[period])
    return select_programs(
        graph=native_graph,
        retain_replay=_regime_retains_replay(
            regime=regime, retain_replay=retain_replay
        ),
        selected_artifact_keys=selected_artifact_keys,
        collect_continuation_read_counts=collect_continuation_read_counts,
    )


def _selected_artifact_keys_for_cell(
    *,
    persistable_artifact_refs: frozenset[ArtifactRef],
    regime_name: RegimeName,
    period: int,
) -> frozenset[ArtifactKey]:
    """Project exact persistence retention onto one period/regime cell."""
    return frozenset(
        ref.key
        for ref in persistable_artifact_refs
        if ref.step == period and ref.regime == regime_name
    )


def _retained_base_space_arrays(*, regime: Regime) -> _SpaceArrays:
    """Read owned base arrays without constructing another completed state space."""
    # The canonical phase retains this original even when runtime params replace
    # its placeholders. Accounting intentionally observes that owning field.
    space = regime.solution._base_state_action_space  # noqa: SLF001
    return space.states, space.discrete_actions, space.continuous_actions


def _base_space_arrays(
    *, spaces: frozendict[RegimeName, StateActionSpace]
) -> frozendict[RegimeName, _SpaceArrays]:
    """Name each regime's base space arrays for an accounting leaf walk."""
    return frozendict(
        {
            regime_name: (
                space.states,
                space.discrete_actions,
                space.continuous_actions,
            )
            for regime_name, space in spaces.items()
        }
    )


def _current_iid_node_arrays(
    *, regimes: frozendict[RegimeName, Regime]
) -> frozendict[RegimeName, frozendict[int, tuple[PytreeValue, PytreeValue]]]:
    """Name every regime's per-period current-IID node operands and indices."""
    return frozendict(
        {
            regime_name: frozendict(
                {
                    period: (plan.node_operands, plan.indices)
                    for period, plan in regime.solution.current_iid_plans.items()
                    if plan is not None
                }
            )
            for regime_name, regime in regimes.items()
        }
    )


def _prepare_solve_programs(
    *,
    regimes: frozendict[RegimeName, Regime],
    program_fingerprint: str,
    flat_params: FlatParams,
    solve_parameter_views: frozendict[RegimeName, FlatParams] = frozendict({}),
    ages: TimeAxis,
    next_regime_to_V_arr: frozendict[RegimeName, ValueTemplate],
    next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload],
    next_edge_to_V_arr: frozendict[_EdgeKey, ValueTemplate],
    enable_jit: bool,
    execution: ResolvedExecution,
    retain_replay: bool,
    persistable_artifact_refs: frozenset[ArtifactRef],
    logger: logging.Logger,
    process_grid_resolver: ProcessGridResolver | None = None,
    call_id: CallId | None = None,
    structural_blueprints: StructuralBlueprintCache | None = None,
    base_state_action_spaces: frozendict[RegimeName, StateActionSpace] | None = None,
    collect_continuation_read_counts: bool = False,
) -> tuple[
    frozendict[_CoreTriple, ResolvedOutputLayout],
    frozendict[_CoreCandidate, Hashable],
    frozendict[_CoreCandidate, ResolvedCoreProgram],
    frozendict[_CoreCandidate, frozendict[ReferenceName, ShapeDtypePytree]],
    PlannedInputLiveness[_InputDispatch, ValueArtifactAddress],
    frozendict[_CoreCandidate, tuple[ResolvedDonation, ...]],
    frozendict[_CoreTriple, _ProgramExecutionMetadata],
    _LazyCandidateFrontier,
    frozendict[_CoreTriple, CoreProgram],
    frozendict[_CoreCandidate, ResolvedCoreProgram],
]:
    """Resolve the full production graph and bind its primary and fallback keys.

    The candidate maps returned are snapshots of the frontier's top-ranked
    candidates; candidates a later refusal binds are read from the frontier. No
    candidate is lowered or compiled here.
    """
    # Collect every kernel's native graph, narrowed to the retention's scope.
    with solve_phase(name="program_graphs", logger=logger, call_id=call_id):
        program_graphs: dict[_CoreTriple, CoreProgram] = {}
        for regime_name, regime in regimes.items():
            for period in regime.active_periods:
                graph = _select_period_programs(
                    regime=regime,
                    regime_name=regime_name,
                    period=period,
                    retain_replay=retain_replay,
                    persistable_artifact_refs=persistable_artifact_refs,
                    collect_continuation_read_counts=collect_continuation_read_counts,
                )
                for core_name, program in graph.items():
                    program_graphs[(regime_name, period, core_name)] = program
        all_programs = frozendict(program_graphs)

    # Materialize each named core's exact program before representative selection.
    # The resulting function, arguments, roles, specialization, and layout form
    # one lowering source of truth.
    with solve_phase(name="structural_resolution", logger=logger, call_id=call_id):
        (
            all_layouts,
            lowering_keys,
            resolved_programs,
            internal_templates,
            input_liveness,
            donations,
            representative_metadata,
            frontier,
        ) = _resolve_output_layouts_and_lowering_keys(
            all_programs=all_programs,
            regimes=regimes,
            program_fingerprint=program_fingerprint,
            flat_params=flat_params,
            solve_parameter_views=solve_parameter_views,
            ages=ages,
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=next_regime_to_continuation,
            next_edge_to_V_arr=next_edge_to_V_arr,
            budget_bytes=execution.device_memory_bytes,
            execution_widths=execution,
            enable_jit=enable_jit,
            continuous_sharded_state=execution.continuous_sharded_state,
            donate_buffers=execution.donate_buffers,
            persistable_artifact_refs=persistable_artifact_refs,
            process_grid_resolver=process_grid_resolver,
            structural_blueprints=structural_blueprints,
            base_state_action_spaces=base_state_action_spaces,
            logger=logger,
        )

        fallback_programs = frozendict(
            {
                candidate: resolved_programs[candidate]
                for candidate in frontier.fallback_keys()
            }
        )

    return (
        all_layouts,
        lowering_keys,
        resolved_programs,
        internal_templates,
        input_liveness,
        donations,
        representative_metadata,
        frontier,
        all_programs,
        fallback_programs,
    )


def _compile_all_functions(  # noqa: C901, PLR0912, PLR0915
    *,
    regimes: frozendict[RegimeName, Regime],
    program_fingerprint: str,
    flat_params: FlatParams,
    solve_parameter_views: frozendict[RegimeName, FlatParams] = frozendict({}),
    ages: TimeAxis,
    next_regime_to_V_arr: frozendict[RegimeName, ValueTemplate],
    next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload],
    next_edge_to_V_arr: frozendict[_EdgeKey, ValueTemplate],
    enable_jit: bool,
    execution: ResolvedExecution,
    retain_replay: bool,
    persistable_artifact_refs: frozenset[ArtifactRef],
    max_compilation_workers: int | None,
    logger: logging.Logger,
    call_id: CallId | None = None,
    fixed_input_arrays: FootprintTree = (),
    process_grid_resolver: ProcessGridResolver | None = None,
    gather_checks: GatherChecks | None = None,
    executable_cache: ExecutableCache | None = None,
    capture_periods: tuple[tuple[str, int], ...] = (),
    structural_blueprints: StructuralBlueprintCache | None = None,
    base_state_action_spaces: frozendict[RegimeName, StateActionSpace] | None = None,
    collect_continuation_read_counts: bool = False,
) -> _CompiledPrograms:
    """Resolve every solve program and optionally compile unique lowerings.

    Each regime exposes named cores through its period adapter. For every core, the
    engine first materializes the adapter's exact `CoreProgram`. The program supplies
    the planner-resolved callable, static choices, and output roles. The program's
    durable identity, abstract arguments, specialization, and
    output layout form the lowering key. Each unique program is lowered once
    (sequentially, because tracing is single-threaded), then the XLA programs compile
    in parallel via a thread pool. The loop stays free of solver-type forks.

    When JIT is disabled (`enable_jit=False`), executes the same resolved programs
    without the lowering and compilation steps.

    Args:
        regimes: The internal regimes containing the period adapters.
        program_fingerprint: Digest of the model facts every lowered program
            depends on; opens every program's identity, so two models never
            share an executable.
        flat_params: Regime parameters for constructing lowering args.
        ages: Age grid for the model.
        next_regime_to_V_arr: Template with consistent keys and V array shapes
            for constructing lowering arguments.
        next_regime_to_continuation: Template with consistent keys and carry
            shapes for constructing lowering arguments.
        next_edge_to_V_arr: Template with consistent keys and `Wbar` shapes
            for constructing a source kernel's gated-edge lowering arguments;
            empty for models without gated edges.
        enable_jit: Whether to JIT-compile the functions of the internal regimes.
        execution: The hardware-local facts the model resolved — its devices,
            the optional per-device workspace budget, and fixed planner axis
            widths.
        retain_replay: Whether the solve retains replay artifacts; with the
            regime's declared replay route it selects which scoped programs of
            each kernel's graph are dispatched.
        persistable_artifact_refs: Exact durable addresses selected by retention
            and actual forward demands; the ledger pins their continuation leaves.
        max_compilation_workers: Maximum threads for parallel compilation.
            Defaults to `os.cpu_count()`.
        logger: Logger for compilation progress.
        fixed_input_arrays: Already-built runtime space arrays retained by solve.
        gather_checks: Fusion verdicts shared with other solves of the same
            model; `None` keeps them for this solve only.
        executable_cache: Executables, labels and compiler reservations shared
            with other solves whose programs lower to the same keys; a key it
            already holds is not lowered or compiled again. `None` keeps them
            for this solve only.
        structural_blueprints: The model's store of structural blueprints;
            `None` resolves every program afresh.
        base_state_action_spaces: This solve's params-completed state-action
            spaces, whose abstract schema enters the structural key.

    Returns:
        Executable mappings by regime-period, the resolved metadata used by
        input liveness, the ledger the executables were lowered against, and the
        donation decisions each selected executable carries. Eager entries call
        the resolved functions directly; AOT entries call compiled executables
        carrying the same plans.

    """
    (
        all_layouts,
        lowering_keys,
        resolved_programs,
        internal_templates,
        input_liveness,
        donations,
        representative_metadata,
        frontier,
        _all_programs,
        _fallback_programs,
    ) = _prepare_solve_programs(
        regimes=regimes,
        program_fingerprint=program_fingerprint,
        flat_params=flat_params,
        solve_parameter_views=solve_parameter_views,
        ages=ages,
        next_regime_to_V_arr=next_regime_to_V_arr,
        next_regime_to_continuation=next_regime_to_continuation,
        next_edge_to_V_arr=next_edge_to_V_arr,
        enable_jit=enable_jit,
        execution=execution,
        retain_replay=retain_replay,
        persistable_artifact_refs=persistable_artifact_refs,
        logger=logger,
        process_grid_resolver=process_grid_resolver,
        call_id=call_id,
        structural_blueprints=structural_blueprints,
        base_state_action_spaces=base_state_action_spaces,
        collect_continuation_read_counts=collect_continuation_read_counts,
    )
    # The maps above hold each core's top-ranked candidate. The frontier binds
    # narrower candidates as refusals ask for them, so every later read takes the
    # frontier's records or a fresh snapshot; `frontier_lengths` is the full ranked
    # frontier a core still has left to offer.

    # Eager execution uses the same resolved function, arguments, requirements,
    # roles, static widths, and transfers as AOT. Only the final JAX compilation
    # step is omitted.
    if not enable_jit:
        if execution.device_memory_bytes is not None:
            msg = (
                "ExecutionConfig.device_memory_bytes requires JIT compilation so the "
                "compiler can report peak workspace."
                f"{execution.device_memory_cap_note()}"
            )
            raise ExecutionPlanningError(msg)
        # The eager route resolves no residency, compiles no wave and plans no
        # workspace; the empty brackets keep one record sequence for every solve.
        for skipped in (
            "residency_inventory",
            "compilation_waves",
            "workspace_selection",
        ):
            with solve_phase(name=skipped, logger=logger, call_id=call_id):
                pass
        selected_candidates = {
            triple: frontier.bound_candidates(triple=triple)[0]
            for triple in frontier.order
        }
        selected_programs = {
            triple: resolved_programs[candidate]
            for triple, candidate in selected_candidates.items()
        }
        eager = {
            triple: _attach_resolved_output_layout(
                compiled=make_eager_core(
                    program=program,
                    execution_sharding=all_layouts[triple].expected_leaves[0].sharding,
                    internal_input_templates=internal_templates[
                        selected_candidates[triple]
                    ],
                ),
                layout=all_layouts[triple],
                tile_widths=program.tile_widths,
                input_transfer_plan=program.input_transfer_plan,
                internal_input_templates=internal_templates[
                    selected_candidates[triple]
                ],
                name=triple[2],
            )
            for triple, program in selected_programs.items()
        }
        return _CompiledPrograms(
            order=frontier.order,
            executables=_group_cores_by_regime_period(frozendict(eager)),
            metadata=_execution_metadata(programs=frozendict(selected_programs)),
            input_liveness=input_liveness,
            donations=frozendict(dict.fromkeys(selected_programs, ())),
        )

    # Candidates are ranked widest-first within each triple. Lowering proceeds in
    # waves: wave 0 holds every triple's top-ranked candidate — the bootstrap width
    # without a budget, the full extent under one, or the requested width — so an
    # unbudgeted solve lowers exactly one candidate per core. Under a budget, only
    # the triples whose current candidate exceeds it
    # advance to their next candidate in the following wave, and only then is that
    # candidate bound at all: a core whose widest candidate is admitted resolves
    # one program, not its whole frontier. Each wave deduplicates
    # by lowering key across triples, lowers sequentially (tracing is
    # single-threaded), and compiles in parallel.
    with solve_phase(name="residency_inventory", logger=logger, call_id=call_id):
        budget_bytes = execution.device_memory_bytes
        fixed_bytes = (
            frozendict({})
            if budget_bytes is None
            else concrete_device_bytes(
                tree=(
                    fixed_input_arrays,
                    flat_params,
                    solve_parameter_views,
                    ages.values,
                    next_regime_to_V_arr,
                    next_regime_to_continuation,
                    _dated_continuation_templates(regimes=regimes),
                    next_edge_to_V_arr,
                    frozendict(
                        {
                            regime_name: (
                                regime.solution.period_state_axes,
                                regime.solution.resolved_fixed_params,
                                _retained_base_space_arrays(regime=regime),
                                regime.derived_categorical_code_arrays,
                            )
                            for regime_name, regime in regimes.items()
                        }
                    ),
                    _current_iid_node_arrays(regimes=regimes),
                ),
            )
        )
        # A candidate competes with what the plan already keeps on its device at the
        # node's scheduled position. Without a budget no peak is consulted, so the
        # position is not walked either.
        resident_inventory = (
            frozendict({})
            if budget_bytes is None
            else _resident_inventory_by_triple(
                order=frontier.order,
                regimes=regimes,
                ledger=(
                    input_liveness
                    if execution.value_storage_kind == "device"
                    else _build_planned_input_liveness(
                        regimes=regimes,
                        program_metadata=representative_metadata,
                        persistable_artifact_refs=persistable_artifact_refs,
                        value_storage="host",
                    )
                ),
                templates=SolveInputMappings(
                    next_regime_to_V_arr=next_regime_to_V_arr,
                    next_regime_to_continuation=next_regime_to_continuation,
                    continuation_templates_by_period=_dated_continuation_templates(
                        regimes=regimes
                    ),
                    next_edge_to_V_arr=next_edge_to_V_arr,
                ),
                program_metadata=representative_metadata,
                device_ids=execution.device_ids,
                fixed_bytes=fixed_bytes,
            )
        )
        # Under device storage a refused cell is also placed in the plan host
        # storage would make, to say whether switching storage makes it fit; that
        # plan is walked only once a refusal asks for it.
        host_storage_inventory: (
            Callable[[], frozendict[_CoreTriple, ResidentInventory]] | None
        ) = None
        if budget_bytes is not None:
            internal_bytes = _internal_reservations_by_cell(
                programs=resolved_programs,
                templates=internal_templates,
                value_templates=next_regime_to_V_arr,
                value_axis_names=_value_axis_names(regimes=regimes),
            )
            resident_inventory = frozendict(
                {
                    triple: dataclasses.replace(
                        inventory,
                        internal_bytes=internal_bytes[triple[:2]],
                    )
                    for triple, inventory in resident_inventory.items()
                }
            )
            if execution.value_storage_kind == "device":
                host_storage_inventory = functools.cache(
                    functools.partial(
                        _host_storage_inventory,
                        order=frontier.order,
                        regimes=regimes,
                        program_metadata=representative_metadata,
                        persistable_artifact_refs=persistable_artifact_refs,
                        templates=SolveInputMappings(
                            next_regime_to_V_arr=next_regime_to_V_arr,
                            next_regime_to_continuation=next_regime_to_continuation,
                            continuation_templates_by_period=(
                                _dated_continuation_templates(regimes=regimes)
                            ),
                            next_edge_to_V_arr=next_edge_to_V_arr,
                        ),
                        device_ids=execution.device_ids,
                        fixed_bytes=fixed_bytes,
                        internal_bytes=internal_bytes,
                    )
                )
        resident_bytes_by_triple = frozendict(
            {
                triple: 0
                if budget_bytes is None
                else resident_inventory[triple].resident_bytes()
                for triple in frontier.order
            }
        )
        if budget_bytes is not None:
            _fail_if_a_floor_fills_the_budget(
                triples=frontier.order,
                resident_inventory=resident_inventory,
                host_storage_inventory=host_storage_inventory,
                budget_bytes=budget_bytes,
                execution=execution,
                logger=logger,
            )
        selection_key = (
            None
            if budget_bytes is None
            else _width_selection_key(
                frontier=frontier,
                resident_inventory=resident_inventory,
                execution=execution,
            )
        )
    n_workers = _resolve_compilation_workers(
        max_compilation_workers=max_compilation_workers
    )
    cache = ExecutableCache() if executable_cache is None else executable_cache
    resident_bytes_by_candidate: dict[_CoreCandidate, int] = {}
    admission_keys: dict[_CoreCandidate, Hashable] = {}
    eligible = _triples_within_budget(
        triples=frontier.order,
        resident_bytes_by_triple=resident_bytes_by_triple,
        budget_bytes=budget_bytes,
    )
    # The bounded search only has a question to answer under a budget: without
    # one no candidate is ever refused, so the ranked walk lowers the one
    # bootstrap candidate per core either way.
    bounded = (
        execution.width_search.kind is WidthSearch.BOUNDED and budget_bytes is not None
    )
    kept_widths = (
        None if selection_key is None else cache.kept_widths(key=selection_key)
    )
    source: _CandidateSource
    if kept_widths is not None:
        source = _KeptCandidateSource(order=frontier.order, widths=kept_widths)
    elif bounded:
        source = _bounded_candidate_source(
            frontier=frontier,
            triples=eligible,
            execution=execution,
        )
    else:
        source = _RankedCandidateSource(
            frontier_lengths=frontier.frontier_lengths,
            order=eligible,
            positions=frozendict(dict.fromkeys(eligible, 0)),
        )
    # The ranked walk passes over a width whose compile runs out of device memory
    # when the core has another width to offer; a width the configuration fixes,
    # or the only one a core admits, keeps XLA's error.
    searched = frozenset(
        ()
        if bounded or kept_widths is not None
        else (
            triple for triple, length in frontier.frontier_lengths.items() if length > 1
        )
    )
    out_of_memory: dict[Hashable, BaseException] = {}
    with solve_phase(name="compilation_waves", logger=logger, call_id=call_id):
        wave = 0
        skipped_fallback_evaluations: dict[_CoreTriple, int] = {}
        pending = source.pending()
        while pending:
            wave_candidates: dict[_CoreTriple, _CoreCandidate] = {}
            for triple in pending:
                frontier, wave_candidates[triple] = source.candidate(
                    frontier=frontier, triple=triple
                )
            # Every candidate this wave reads is bound now.
            resolved_programs = frontier.resolved_programs()
            internal_templates = frontier.internal_templates()
            lowering_keys = frontier.lowering_keys()
            donations = frontier.donations()
            fallback_keys = frontier.fallback_keys()
            fallback_donations = frontier.fallback_donations()
            for triple in pending:
                candidate = wave_candidates[triple]
                logger.debug(
                    "candidate evaluation %r %r",
                    triple,
                    dict(resolved_programs[candidate].tile_widths),
                )
            candidate_order = tuple(wave_candidates[triple] for triple in pending)
            wave_lowering_keys = frozendict(
                {candidate: lowering_keys[candidate] for candidate in candidate_order}
            )
            compiled_before_lowerings = frozenset(cache.compiled)
            new_lowerings = _uncompiled(
                keys=wave_lowering_keys, order=candidate_order, cache=cache
            )
            logger.info(
                "AOT compilation wave %d: %d unique lowerings for %d "
                "regime-period-core triples (%d workers)",
                wave,
                len(new_lowerings),
                len(pending),
                n_workers,
            )
            refused = _lower_and_compile_wave(
                new_lowerings=new_lowerings,
                resolved_programs=resolved_programs,
                all_layouts=all_layouts,
                internal_templates=internal_templates,
                donations=donations,
                ages=ages,
                n_triples_per_lowering=_count_triples_per_lowering_key(
                    lowering_keys=wave_lowering_keys
                ),
                log_kernel_memory=budget_bytes is None,
                n_workers=n_workers,
                logger=logger,
                cache=cache,
                refusable=_refusable_keys(keys=wave_lowering_keys, searched=searched),
            )
            for lowering_key, _ in new_lowerings:
                out_of_memory.pop(lowering_key, None)
            out_of_memory.update(refused)
            admission_keys.update(wave_lowering_keys)
            for triple in pending:
                candidate = wave_candidates[triple]
                source = source.note_variants(
                    triple=triple,
                    keys=(lowering_keys[candidate],),
                    compiled_before=compiled_before_lowerings,
                )
            unique_variants_compiled = len(new_lowerings)
            wave_skipped_fallback_evaluations = 0
            # A candidate whose donating variant alone exceeds the budget is
            # refused at every variant, because the paired admission below takes
            # the larger of the two. Its fallback is therefore never asked for.
            if budget_bytes is None:
                survivors = dict(wave_candidates)
            else:
                survivors = {}
                primary_residency: dict[_CoreCandidate, int] = {}
                for triple in pending:
                    candidate = wave_candidates[triple]
                    primary_key = lowering_keys[candidate]
                    if primary_key not in cache.compiled:
                        source = _refuse_out_of_memory(source=source, triple=triple)
                        continue
                    resident = _measure_variant(
                        variant_key=primary_key,
                        resolved_program=resolved_programs[candidate],
                        internal_arguments=internal_templates[candidate],
                        triple=triple,
                        cache=cache,
                        resident_inventory=resident_inventory,
                        logger=logger,
                    )
                    resident_bytes_by_candidate[candidate] = resident
                    primary_residency[candidate] = resident
                    logger.debug(
                        "  resident at %r period %d core %r: %d bytes",
                        triple[0],
                        triple[1],
                        triple[2],
                        resident,
                    )
                    logger.debug(
                        "  conservative fixed owners: %r; "
                        "cell internal output reservation: %d bytes/device",
                        dict(resident_inventory[triple].fixed_bytes),
                        resident_inventory[triple].internal_bytes,
                    )
                    if (
                        cache.memory[primary_key].reservation_bytes + resident
                        <= budget_bytes
                    ):
                        survivors[triple] = candidate
                        continue
                    if candidate in fallback_keys:
                        skipped_fallback_evaluations[triple] = (
                            skipped_fallback_evaluations.get(triple, 0) + 1
                        )
                        wave_skipped_fallback_evaluations += 1
                    source = source.record(
                        triple=triple,
                        reservation_bytes=cache.memory[primary_key].reservation_bytes,
                        resident_bytes=resident,
                        peak_bytes=cache.memory[primary_key].peak_bytes,
                        admitted=False,
                    )
            survivor_order = tuple(triple for triple in pending if triple in survivors)
            fallback_order = tuple(
                survivors[triple]
                for triple in survivor_order
                if survivors[triple] in fallback_keys
            )
            wave_fallback_keys = frozendict(
                {candidate: fallback_keys[candidate] for candidate in fallback_order}
            )
            avoided_fallback_requests = len(
                {
                    fallback_keys[wave_candidates[triple]]
                    for triple in pending
                    if wave_candidates[triple] in fallback_keys
                    and triple not in survivors
                }
                - set(wave_fallback_keys.values())
                - set(cache.compiled)
            )
            compiled_before_fallbacks = frozenset(cache.compiled)
            new_fallbacks = _uncompiled(
                keys=wave_fallback_keys, order=fallback_order, cache=cache
            )
            refused = _lower_and_compile_wave(
                new_lowerings=new_fallbacks,
                resolved_programs=resolved_programs,
                all_layouts=all_layouts,
                internal_templates=internal_templates,
                donations=fallback_donations,
                ages=ages,
                n_triples_per_lowering=_count_triples_per_lowering_key(
                    lowering_keys=wave_fallback_keys
                ),
                log_kernel_memory=budget_bytes is None,
                n_workers=n_workers,
                logger=logger,
                cache=cache,
                refusable=_refusable_keys(keys=wave_fallback_keys, searched=searched),
            )
            for lowering_key, _ in new_fallbacks:
                out_of_memory.pop(lowering_key, None)
            out_of_memory.update(refused)
            for triple in survivor_order:
                candidate = survivors[triple]
                if candidate in fallback_keys:
                    source = source.note_variants(
                        triple=triple,
                        keys=(fallback_keys[candidate],),
                        compiled_before=compiled_before_fallbacks,
                    )
            unique_variants_compiled += len(new_fallbacks)
            logger.info(
                "AOT compilation wave %d: %d unique variants compiled, %d fallback "
                "evaluations skipped, %d fallback requests avoided",
                wave,
                unique_variants_compiled,
                wave_skipped_fallback_evaluations,
                avoided_fallback_requests,
            )
            if budget_bytes is None:
                break
            for triple in survivor_order:
                candidate = survivors[triple]
                if (
                    fallback_keys.get(candidate, lowering_keys[candidate])
                    not in cache.compiled
                ):
                    admission_keys[candidate] = fallback_keys[candidate]
                    source = _refuse_out_of_memory(source=source, triple=triple)
                    continue
                variant_keys = unique_in_order(
                    (
                        lowering_keys[candidate],
                        fallback_keys.get(candidate, lowering_keys[candidate]),
                    )
                )
                # The donating variant was measured when the candidate was
                # admitted on its own reservation; only the fallback is new.
                variant_residency = {
                    variant_key: primary_residency[candidate]
                    if variant_key == lowering_keys[candidate]
                    else _measure_variant(
                        variant_key=variant_key,
                        resolved_program=resolved_programs[candidate],
                        internal_arguments=internal_templates[candidate],
                        triple=triple,
                        cache=cache,
                        resident_inventory=resident_inventory,
                        logger=logger,
                    )
                    for variant_key in variant_keys
                }
                # Keep each variant's compiler reservation paired with its own
                # kept-input subtraction and retained owners.
                lowering_key = max(
                    variant_keys,
                    key=lambda key: (
                        cache.memory[key].reservation_bytes + variant_residency[key]
                    ),
                )
                admission_keys[candidate] = lowering_key
                resident = variant_residency[lowering_key]
                resident_bytes_by_candidate[candidate] = resident
                source = source.record(
                    triple=triple,
                    reservation_bytes=cache.memory[lowering_key].reservation_bytes,
                    resident_bytes=resident,
                    peak_bytes=cache.memory[lowering_key].peak_bytes,
                    admitted=(
                        cache.memory[lowering_key].reservation_bytes + resident
                        <= budget_bytes
                    ),
                )
            # A triple that fits at no width has its whole frontier compiled; the
            # planner below reports it with every candidate's peak in hand.
            source = source.advance()
            pending = source.pending()
            wave += 1
        if isinstance(source, _BoundedCandidateSource):
            for triple in frontier.order:
                source.report(triple=triple, logger=logger)

    with solve_phase(name="workspace_selection", logger=logger, call_id=call_id):
        memory_by_compiled_id = frozendict(
            {
                id(cache.compiled[lowering_key]): memory
                for lowering_key, memory in cache.memory.items()
            }
        )

        # Select within each triple through the planner, which walks the same ranked
        # frontier and stops at the same first feasible candidate; the waves above
        # compiled exactly the candidates it asks for, so the winner reaches dispatch
        # without a second lowering or compilation.
        selected_programs: dict[_CoreTriple, ResolvedCoreProgram] = {}
        selected_cores: dict[_CoreTriple, PlannedCore] = {}
        selected_fallbacks: dict[_CoreTriple, PlannedCore] = {}
        admitted_widths: dict[_CoreTriple, _WidthKey] = {}
        if gather_checks is None:
            gather_checks = SharedCache()
        # Budget refusals are collected across every core so the caller narrows
        # them all before one re-plan; any other planning error stays fatal.
        budget_refusals: list[_CellBudgetError] = []
        for triple in frontier.order:
            candidates = frontier.bound_candidates(triple=triple)
            compiled_by_width = frozendict(
                {
                    candidate[1]: cache.compiled[admission_keys[candidate]]
                    for candidate in candidates
                    if candidate in admission_keys
                    and admission_keys[candidate] in cache.compiled
                }
            )
            out_of_memory_by_width = frozendict(
                {
                    candidate[1]: out_of_memory[admission_keys[candidate]]
                    for candidate in candidates
                    if candidate in admission_keys
                    and admission_keys[candidate] not in cache.compiled
                }
            )
            representative = frontier.bound(candidates[0]).resolved
            try:
                plan = (
                    _admitted_plan(
                        widths=source.widths[triple],
                        compiled_by_width=compiled_by_width,
                        memory_by_compiled_id=memory_by_compiled_id,
                    )
                    if isinstance(source, _KeptCandidateSource)
                    else _bounded_plan(
                        triple=triple,
                        source=source,
                        compiled_by_width=compiled_by_width,
                        memory_by_compiled_id=memory_by_compiled_id,
                        budget_bytes=cast("int", budget_bytes),
                    )
                    if isinstance(source, _BoundedCandidateSource)
                    else plan_workspace(
                        axes=representative.requirements.axes,
                        fixed_widths=execution.widths_for(regime_name=triple[0]),
                        width_ceilings=execution.ceilings_for(regime_name=triple[0]),
                        covered_axes=execution.covered_axes,
                        compile_candidate=_CompiledCandidateLookup(
                            compiled_by_width=compiled_by_width,
                            out_of_memory_by_width=out_of_memory_by_width,
                        ),
                        budget_bytes=budget_bytes,
                        memory_for=(
                            None
                            if budget_bytes is None
                            else _CompilerMemoryLookup(
                                memory_by_compiled_id=memory_by_compiled_id
                            )
                        ),
                        resident_bytes=resident_bytes_by_triple[triple],
                        resident_bytes_for=(
                            None
                            if budget_bytes is None
                            else _CandidateResidencyLookup(
                                compiled_by_width=compiled_by_width,
                                resident_bytes_by_width=frozendict(
                                    {
                                        candidate[1]: resident_bytes_by_candidate[
                                            candidate
                                        ]
                                        for candidate in candidates
                                        if candidate in resident_bytes_by_candidate
                                    }
                                ),
                            )
                        ),
                    )
                )
            except ExecutionPlanningError as error:
                if budget_bytes is None:
                    raise
                if isinstance(error, WorkspaceBudgetError):
                    _log_resident_split(
                        logger=logger,
                        triple=triple,
                        breakdown=resident_inventory[triple].resident_breakdown(),
                    )
                failure = _width_selection_failure(
                    triple=triple,
                    resident_bytes=resident_bytes_by_triple[triple],
                    transfer_scratch_bytes=resident_inventory[
                        triple
                    ].transfer_scratch_bytes,
                    budget_bytes=budget_bytes,
                    execution=execution,
                    error=error,
                    skipped_fallback_evaluations=skipped_fallback_evaluations.get(
                        triple, 0
                    ),
                    reservations_by_width=frozendict(
                        {
                            width: memory_by_compiled_id[
                                id(executable)
                            ].reservation_bytes
                            for width, executable in compiled_by_width.items()
                            if id(executable) in memory_by_compiled_id
                        }
                    ),
                    floor_bytes=_narrowing_floor_bytes(
                        inventory=resident_inventory[triple]
                    ),
                    host=None
                    if host_storage_inventory is None
                    or not isinstance(error, WorkspaceBudgetError)
                    else _host_storage_fit(
                        candidates=candidates,
                        lowering_keys=frontier.lowering_keys(),
                        fallback_keys=frontier.fallback_keys(),
                        compiled=frozendict(cache.compiled),
                        memory_by_lowering_key=frozendict(cache.memory),
                        resolved_programs=frontier.resolved_programs(),
                        internal_templates=frontier.internal_templates(),
                        device_inventory=resident_inventory[triple],
                        host_inventory=host_storage_inventory()[triple],
                        budget_bytes=budget_bytes,
                    ),
                )
                if not isinstance(failure, _CellBudgetError):
                    raise failure from error
                failure.__cause__ = error
                budget_refusals.append(failure)
                continue
            admitted_widths[triple] = plan.widths
            if execution.halve_on_materialised_gather:
                plan, frontier = _halve_while_gather_materialises(
                    triple=triple,
                    plan=plan,
                    axes=representative.requirements.axes,
                    fixed_widths=execution.widths_for(regime_name=triple[0]),
                    width_ceilings=execution.ceilings_for(regime_name=triple[0]),
                    frontier=frontier,
                    gather_checks=gather_checks,
                    compile_candidate=functools.partial(
                        _lower_and_compile_candidate,
                        ages=ages,
                        budget_bytes=budget_bytes,
                        n_workers=n_workers,
                        logger=logger,
                        cache=cache,
                        resident_inventory=resident_inventory,
                        budget_note=execution.device_memory_cap_note(),
                    ),
                    logger=logger,
                )
            selected_candidate = (triple, plan.widths)
            bound = frontier.bound(selected_candidate)
            selected = bound.resolved
            selected_programs[triple] = selected
            selected_cores[triple] = _attach_resolved_output_layout(
                compiled=cache.compiled[bound.lowering_key],
                layout=all_layouts[triple],
                tile_widths=plan.widths,
                input_transfer_plan=selected.input_transfer_plan,
                internal_input_templates=bound.internal_template,
                donated_arguments=_donated_arguments(donations=bound.donations),
                name=triple[2],
            )
            if bound.fallback_key is not None:
                selected_fallbacks[triple] = dataclasses.replace(
                    selected_cores[triple],
                    compiled=cache.compiled[bound.fallback_key],
                    donated_arguments=(),
                )
            if logger.isEnabledFor(logging.DEBUG):
                _log_core_plan_record(
                    triple=triple,
                    regime=regimes[triple[0]],
                    program=selected,
                    layout=all_layouts[triple],
                    widths=plan.widths,
                    executable=cache.compiled[bound.lowering_key],
                    memory=cache.memory.get(bound.lowering_key),
                    inventory=resident_inventory.get(triple),
                    resident_bytes=resident_bytes_by_candidate.get(selected_candidate),
                    logger=logger,
                )

        if budget_refusals:
            raise _CellBudgetRefusalsError(tuple(budget_refusals))
        # A width passed over because its compile ran out of device memory may
        # compile the next time, so such a selection does not follow from the key.
        if selection_key is not None and not out_of_memory:
            cache.keep_widths(key=selection_key, widths=frozendict(admitted_widths))

    capture_admission: dict[
        tuple[str, int], dict[str, frozendict[str, int | None]]
    ] = {}
    for triple, core in selected_cores.items():
        if triple[:2] not in capture_periods:
            continue
        if core.donated_arguments:
            raise ValueError("Public period capture does not support donated inputs.")
        candidate = (triple, core.tile_widths)
        reservation = compiler_memory_reservation(
            compiled=core.compiled, widths=core.tile_widths
        )
        resident = (
            None
            if budget_bytes is None
            else _candidate_resident_bytes(
                compiled=cache.compiled[frontier.bound(candidate).lowering_key],
                program=selected_programs[triple],
                internal_arguments=frontier.bound(candidate).internal_template,
                inventory=resident_inventory[triple],
            )
        )
        capture_admission.setdefault(triple[:2], {})[triple[2]] = frozendict(
            {
                "budget_bytes": budget_bytes,
                "resident_bytes": resident,
                "reservation_bytes": reservation.reservation_bytes,
                "peak_bytes": reservation.peak_bytes,
            }
        )

    return _CompiledPrograms(
        order=frontier.order,
        executables=_group_cores_by_regime_period(frozendict(selected_cores)),
        capture_admission=frozendict(
            {cell: frozendict(records) for cell, records in capture_admission.items()}
        ),
        metadata=_execution_metadata(programs=frozendict(selected_programs)),
        input_liveness=input_liveness,
        donations=frozendict(
            {
                triple: frontier.bound(
                    (triple, selected_cores[triple].tile_widths)
                ).donations
                for triple in selected_cores
            }
        ),
        donation_fallbacks=frozendict(selected_fallbacks),
    )


def _halve_while_gather_materialises(
    *,
    triple: _CoreTriple,
    plan: WorkspacePlan[jax.stages.Compiled],
    axes: tuple[ReducedAxis | TiledOutputAxis, ...],
    fixed_widths: frozendict[str, int],
    width_ceilings: frozendict[str, int],
    frontier: _LazyCandidateFrontier,
    gather_checks: GatherChecks,
    compile_candidate: Callable[..., tuple[jax.stages.Compiled, bool]],
    logger: logging.Logger,
) -> tuple[WorkspacePlan[jax.stages.Compiled], _LazyCandidateFrontier]:
    """Halve the cell width while the compiled program materialises a gather table.

    Whether XLA recomputes a gathered table inside the reduction or writes it to
    device memory and reads it back depends on the device, the whole program and
    the cell count, so it is read off the compiled program rather than predicted.
    Halving is a bounded heuristic over that compiled executable, not a guarantee
    that a fused program is faster. Each halving is rounded onto the widths the
    axis admits and never exceeds its ceiling. The walk ends at:

    - the first width whose program is proved fused, which is kept;
    - a width whose program the classifier does not read completely;
    - the narrowest width the axis admits.

    A narrower width is kept only when its program is proved fused. In the other
    two cases the walk returns the memory-admitted plan it started from, with that
    plan's executable, so a narrowing that bought no fusion never costs smaller
    tiles.

    Args:
        triple: The core being planned.
        plan: The width the admission search selected, with its executable.
        axes: The core's reduced and tiled axes.
        fixed_widths: Widths the user pinned; a pinned cell axis is never halved.
        width_ceilings: Upper bounds on each axis's width.
        frontier: Binds a width mapping to a compilable candidate; the frontier
            holding every width the walk bound is returned with the plan.
        gather_checks: Verdicts already read, by runtime-executable identity, so
            an executable shared by several cores or solves is read once.
        compile_candidate: Compiles a candidate the frontier it is given holds and
            reports whether that reached the compiler (`True`) or reused a
            program compiled earlier (`False`).
        logger: Receives each trial, its compile-or-reuse outcome, and the width
            the walk ends at.

    """
    axis = _halvable_axis(axes=axes, fixed_widths=fixed_widths)
    if axis is None:
        return plan, frontier
    check = _checked_gather_fusion(
        compiled=plan.compiled,
        widths=plan.widths,
        gather_checks=gather_checks,
        triple=triple,
        logger=logger,
    )
    if check.materialised is None:
        return plan, frontier
    widths = plan.widths
    executable = plan.compiled
    trials = 0
    misses = 0
    while check.materialised is not None:
        fusion = check.materialised
        width = widths[axis.name]
        narrower = proposed_width(
            axis=axis, width=width // 2, ceiling=width_ceilings.get(axis.name)
        )
        if narrower >= width:
            break
        widths = frozendict({**widths, axis.name: narrower})
        frontier, candidate = frontier.bind_widths(triple=triple, widths=widths)
        executable, missed = compile_candidate(candidate=candidate, frontier=frontier)
        trials += 1
        misses += missed
        logger.info(
            "  %r at %r period %d: reduce fusion %r materialises a gather table at "
            "%r width %d; %s %d",
            triple[2],
            triple[0],
            triple[1],
            fusion,
            axis.name,
            width,
            "recompiling at" if missed else "reusing the program compiled at",
            narrower,
        )
        check = _checked_gather_fusion(
            compiled=executable,
            widths=widths,
            gather_checks=gather_checks,
            triple=triple,
            logger=logger,
        )
    if check.materialised is None and not check.unknown:
        logger.info(
            "  %r at %r period %d: fusion check selected %r width %d after %d "
            "halving trials (%d compiled, %d reused)",
            triple[2],
            triple[0],
            triple[1],
            axis.name,
            widths[axis.name],
            trials,
            misses,
            trials - misses,
        )
        return (
            WorkspacePlan(widths=widths, peak_bytes=None, compiled=executable),
            frontier,
        )
    logger.info(
        "  %r at %r period %d: no halving proved fused (the program at %r width %d "
        "%s); reverting to the admitted width %d after %d halving trials "
        "(%d compiled, %d reused), with its gather table materialised",
        triple[2],
        triple[0],
        triple[1],
        axis.name,
        widths[axis.name],
        "could not be read" if check.unknown else "still materialises",
        plan.widths[axis.name],
        trials,
        misses,
        trials - misses,
    )
    return plan, frontier


def _checked_gather_fusion(
    *,
    compiled: jax.stages.Compiled,
    widths: frozendict[str, int],
    gather_checks: GatherChecks,
    triple: _CoreTriple,
    logger: logging.Logger,
) -> _GatherCheck:
    """Read whether a program materialises a gather table, each executable once.

    An executable the classifier cannot read completely is diagnosed once, when
    it is first read, and is reported unknown, never fused.
    """
    executable = compiled.runtime_executable() or compiled
    cached = gather_checks.get(id(executable))
    if cached is not None:
        return cached[1]
    try:
        check = _GatherCheck(
            materialised=_materialised_gather_fusion(compiled=compiled, widths=widths),
            unknown=False,
        )
    except UnrecognisedHloError as error:
        logger.warning(
            "  %r at %r period %d: the fusion check could not read the compiled "
            "program at width %r (%s); not assumed fused",
            triple[2],
            triple[0],
            triple[1],
            dict(widths),
            error,
        )
        check = _GatherCheck(materialised=None, unknown=True)
    # A verdict another thread published first wins; both read the same program.
    return gather_checks.get_or_build(
        key=id(executable),
        build=functools.partial(_gather_entry, executable=executable, check=check),
    )[1]


def _gather_entry(
    *,
    executable: xla_client.LoadedExecutable | jax.stages.Compiled,
    check: _GatherCheck,
) -> tuple[xla_client.LoadedExecutable | jax.stages.Compiled, _GatherCheck]:
    return executable, check


def _halvable_axis(
    *,
    axes: tuple[ReducedAxis | TiledOutputAxis, ...],
    fixed_widths: frozendict[str, int],
) -> TiledOutputAxis | None:
    """Return the axis halved while a gather materialises, unless its width is fixed."""
    for axis in axes:
        if (
            isinstance(axis, TiledOutputAxis)
            and axis.halve_on_materialised_gather
            and axis.name not in fixed_widths
        ):
            return axis
    return None


def _materialised_gather_fusion(
    *, compiled: jax.stages.Compiled, widths: frozendict[str, int]
) -> str | None:
    """Name one reduce fusion reading a gather table another fusion wrote, if any.

    Raises:
        UnrecognisedHloError: No fusion materialises, and the program has no
            HLO text or a reduce fusion the classifier could not read completely.

    """
    del widths
    text = compiled.as_text()
    if text is None:
        msg = "The compiled program has no HLO text to classify."
        raise UnrecognisedHloError(msg)
    verdicts = classify_reduce_fusions(text)
    # Only the diagnostic needs a name. Report the first witness in the HLO.
    witnesses = (
        (text.index(name), name)
        for name, verdict in verdicts.items()
        if verdict is ReduceFusionVerdict.MATERIALISED_GATHER
    )
    first_witness = min(witnesses, default=None)
    materialised = None if first_witness is None else first_witness[1]
    unknown = {
        name
        for name, verdict in verdicts.items()
        if verdict is ReduceFusionVerdict.UNKNOWN
    }
    if materialised is None and unknown:
        msg = f"reduce fusions {sorted(unknown)!r} were not read completely"
        raise UnrecognisedHloError(msg)
    return materialised


def _lower_and_compile_candidate(
    *,
    candidate: _CoreCandidate,
    frontier: _LazyCandidateFrontier,
    ages: TimeAxis,
    budget_bytes: int | None,
    n_workers: int,
    logger: logging.Logger,
    cache: ExecutableCache,
    resident_inventory: frozendict[_CoreTriple, ResidentInventory],
    budget_note: str,
) -> tuple[jax.stages.Compiled, bool]:
    """Compile one bound candidate and its donation-free variant outside the waves.

    Under a budget every variant is admitted as a wave admits it, on its compiler
    reservation plus the bytes it leaves resident at the core's position, even
    when an earlier core already compiled it. The candidate is read from the
    frontier, which binds it before the call.

    Returns:
        The candidate's executable, and whether its primary variant reached the
        compiler rather than reusing a program compiled earlier in the solve.

    Raises:
        ExecutionPlanningError: A variant of the candidate exceeds the budget.

    """
    triple = candidate[0]
    bound = frontier.bound(candidate)
    resolved = bound.resolved
    internal_arguments = bound.internal_template
    missed = bound.lowering_key not in cache.compiled
    variants = (
        (bound.lowering_key, bound.donations),
        *(() if bound.fallback_key is None else ((bound.fallback_key, ()),)),
    )
    for variant_key, variant_donations in variants:
        new = _uncompiled(
            keys=frozendict({candidate: variant_key}),
            order=(candidate,),
            cache=cache,
        )
        _lower_and_compile_wave(
            new_lowerings=new,
            resolved_programs=frozendict({candidate: resolved}),
            all_layouts=frozendict({triple: frontier.layouts[triple]}),
            internal_templates=frozendict({candidate: internal_arguments}),
            donations=frozendict({candidate: variant_donations}),
            ages=ages,
            n_triples_per_lowering=frozendict({key: 1 for key, _ in new}),
            log_kernel_memory=budget_bytes is None,
            n_workers=n_workers,
            logger=logger,
            cache=cache,
        )
        if budget_bytes is None:
            continue
        resident = _measure_variant(
            variant_key=variant_key,
            resolved_program=resolved,
            internal_arguments=internal_arguments,
            triple=triple,
            cache=cache,
            resident_inventory=resident_inventory,
            logger=logger,
        )
        reservation = cache.memory[variant_key].reservation_bytes
        if reservation + resident > budget_bytes:
            msg = (
                f"The narrower width {dict(resolved.tile_widths)!r}"
                f" of {_describe_triple(triple=candidate[0])} needs {reservation} "
                f"reservation bytes beside {resident} resident bytes, exceeding the "
                f"{budget_bytes}-byte budget."
                f"{budget_note}"
            )
            raise ExecutionPlanningError(msg)
    return cache.compiled[bound.lowering_key], missed


# The planner's lookups are instances of module-level classes rather than functions
# defined per solve. The package's beartype claw decorates every `def` it imports,
# including one executed inside a call, and keeps each decorated function in a
# process-wide registry; a nested function would therefore pin its closure — here
# every compiled executable of a core — for the life of the process.
@dataclasses.dataclass(frozen=True, kw_only=True)
class _CompiledCandidateLookup:
    """Serve the planner's width requests from one triple's compiled candidates.

    A width whose compile ran out of device memory raises XLA's error again, so
    the planner refuses it as it would a compile it ran itself.
    """

    compiled_by_width: frozendict[_WidthKey, jax.stages.Compiled]
    out_of_memory_by_width: frozendict[_WidthKey, BaseException]

    def __call__(self, widths: frozendict[str, int]) -> jax.stages.Compiled:
        if widths in self.out_of_memory_by_width:
            raise self.out_of_memory_by_width[widths]
        try:
            return self.compiled_by_width[widths]
        except KeyError:
            msg = (
                "The workspace planner asked for a width candidate that no "
                f"compilation wave lowered: {dict(widths)!r}."
            )
            raise RuntimeError(msg) from None


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CompilerMemoryLookup:
    """Serve complete memory accounting from the compilation waves' reports."""

    memory_by_compiled_id: frozendict[int, CompilerMemoryReservation]

    def __call__(self, executable: jax.stages.Compiled) -> CompilerMemoryReservation:
        return self.memory_by_compiled_id[id(executable)]


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CandidateResidencyLookup:
    """Use this triple's width-specific residency, never a shared executable cache."""

    compiled_by_width: frozendict[_WidthKey, jax.stages.Compiled]
    resident_bytes_by_width: frozendict[_WidthKey, int]

    def __call__(self, executable: jax.stages.Compiled) -> int:
        return max(
            self.resident_bytes_by_width[width]
            for width, candidate in self.compiled_by_width.items()
            if candidate is executable and width in self.resident_bytes_by_width
        )


def _bounded_candidate_source(
    *,
    frontier: _LazyCandidateFrontier,
    triples: tuple[_CoreTriple, ...],
    execution: ResolvedExecution,
) -> _BoundedCandidateSource:
    """Open one bounded width search per core, seeded and ready to be compiled.

    The axes come from the core's top-ranked candidate, whose declarations no
    width changes, and the hint from the policy's entry for the core's regime; a
    hint the declarations refuse is logged by the search and skipped. A core
    whose declarations admit a single width runs no search and is offered that
    width.
    """
    policy = execution.width_search
    selectors: dict[_CoreTriple, BoundedWidthSelector | None] = {}
    proposals: dict[_CoreTriple, frozendict[str, int]] = {}
    for triple in triples:
        representative = frontier.bound(
            frontier.bound_candidates(triple=triple)[0]
        ).resolved
        if triple not in frontier.frontiers:
            selectors[triple] = None
            proposals[triple] = representative.tile_widths
            continue
        selector = BoundedWidthSelector(
            axes=representative.requirements.axes,
            fixed_widths=execution.widths_for(regime_name=triple[0]),
            width_ceilings=execution.ceilings_for(regime_name=triple[0]),
            covered_axes=execution.covered_axes,
            policy=policy,
            hint=frozendict(policy.hints[triple[0]])
            if triple[0] in policy.hints
            else None,
            label=_describe_triple(triple=triple),
        )
        selectors[triple] = selector
        seed = selector.propose()
        if seed is None:
            msg = f"A fresh width search proposed no seed widths for {triple!r}."
            raise ExecutionPlanningError(msg)
        proposals[triple] = seed
    return _BoundedCandidateSource(
        order=triples,
        selectors=frozendict(selectors),
        proposals=frozendict(proposals),
    )


def _bounded_plan(
    *,
    triple: _CoreTriple,
    source: _BoundedCandidateSource,
    compiled_by_width: frozendict[_WidthKey, jax.stages.Compiled],
    memory_by_compiled_id: frozendict[int, CompilerMemoryReservation],
    budget_bytes: int,
) -> WorkspacePlan[jax.stages.Compiled]:
    """Return the plan one core's bounded search kept, or say what it spent.

    Raises:
        ExecutionPlanningError: The search spent its evaluations without an
            admission, or the core's single admissible width was refused.

    """
    if triple not in source.selectors:
        msg = (
            "No width was searched for "
            f"{_describe_triple(triple=triple)}: the bytes the plan "
            "already keeps resident at its position reach the budget, so no "
            "workspace fits beside them."
        )
        raise WorkspaceBudgetError(msg)
    widths = source.selected(triple=triple)
    if widths is None:
        selector = source.selectors[triple]
        if selector is None:
            msg = (
                "The only width "
                f"{_describe_triple(triple=triple)} admits was refused, "
                "so its bounded width search had nothing narrower to propose."
            )
            raise WorkspaceBudgetError(msg)
        raise WorkspaceBudgetError(selector.exhaustion_message(budget=budget_bytes))
    return _admitted_plan(
        widths=widths,
        compiled_by_width=compiled_by_width,
        memory_by_compiled_id=memory_by_compiled_id,
    )


def _admitted_plan(
    *,
    widths: _WidthKey,
    compiled_by_width: frozendict[_WidthKey, jax.stages.Compiled],
    memory_by_compiled_id: frozendict[int, CompilerMemoryReservation],
) -> WorkspacePlan[jax.stages.Compiled]:
    """Return the plan that runs one core at widths a wave admitted."""
    executable = compiled_by_width[widths]
    memory = memory_by_compiled_id[id(executable)]
    return WorkspacePlan(
        widths=frozendict(widths),
        peak_bytes=memory.peak_bytes,
        reservation_bytes=memory.reservation_bytes,
        compiled=executable,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _RankedCandidateSource:
    """Offer every core its next ranked width candidate, widest first.

    One position per core walks the ranked frontier. A refusal advances the
    position by one, so the next wave asks the frontier for the next candidate
    and binds it on the way; a core whose frontier is spent is simply left out
    of the next wave and reported by name when selection reaches it. An
    immutable value: every verdict and every new wave return a new source.
    """

    frontier_lengths: frozendict[_CoreTriple, int]
    """How many ranked candidates each core's frontier holds."""
    order: tuple[_CoreTriple, ...]
    positions: frozendict[_CoreTriple, int]
    """The rank each still-pending core is being offered."""
    queued: frozendict[_CoreTriple, int] = frozendict()
    """The next wave's ranks, one per refusal of this wave."""

    def pending(self) -> tuple[_CoreTriple, ...]:
        """Name the cores this wave evaluates, in their established order."""
        return tuple(triple for triple in self.order if triple in self.positions)

    def candidate(
        self, *, frontier: _LazyCandidateFrontier, triple: _CoreTriple
    ) -> tuple[_LazyCandidateFrontier, _CoreCandidate]:
        """Bind the candidate this core is being offered; return it and the frontier."""
        return frontier.candidate(triple=triple, position=self.positions[triple])

    def record(
        self,
        *,
        triple: _CoreTriple,
        reservation_bytes: int,
        resident_bytes: int,
        peak_bytes: int,
        admitted: bool,
    ) -> _RankedCandidateSource:
        """Advance a refused core to its next rank and leave an admitted one."""
        del reservation_bytes, resident_bytes, peak_bytes
        if admitted:
            return self
        position = _queue_next_candidate(
            triple=triple,
            position=self.positions[triple],
            frontier_lengths=self.frontier_lengths,
        )
        if position is None:
            return self
        return dataclasses.replace(self, queued=self.queued | {triple: position})

    def note_variants(
        self,
        *,
        triple: _CoreTriple,
        keys: tuple[Hashable, ...],
        compiled_before: Container[Hashable],
    ) -> _RankedCandidateSource:
        """Ignore the variants a wave lowered; the ranked walk reports none."""
        del triple, keys, compiled_before
        return self

    def advance(self) -> _RankedCandidateSource:
        """Open the next wave over the cores a refusal queued for it."""
        return dataclasses.replace(self, positions=self.queued, queued=frozendict())


@dataclasses.dataclass(frozen=True, kw_only=True)
class _BoundedCandidateSource:
    """Offer every core the width its bounded search proposes next.

    Each core carries its own `BoundedWidthSelector`, which owns the seed,
    shrink and refine walk and nothing else: the waves compile what it proposes,
    admission decides, and the verdict goes back to the selector. A core whose
    declarations admit a single width has no search to run — it is offered that
    width once, and a refusal exhausts it. Every verdict and every new wave
    return a new source.
    """

    selectors: frozendict[_CoreTriple, BoundedWidthSelector | None]
    """The search of each core, or `None` for a core with one admissible width."""
    order: tuple[_CoreTriple, ...]
    proposals: frozendict[_CoreTriple, frozendict[str, int]]
    """The width mapping each still-pending core is being offered."""
    queued: frozendict[_CoreTriple, frozendict[str, int]] = frozendict()
    """The next wave's proposals, one per verdict of this wave."""
    single_admitted: frozendict[_CoreTriple, frozendict[str, int]] = frozendict()
    """The single-width cores admitted so far."""
    variants: frozendict[_CoreTriple, frozendict[Hashable, bool]] = frozendict()
    """Per core, each key's first verdict over the waves."""

    def pending(self) -> tuple[_CoreTriple, ...]:
        """Name the cores this wave evaluates, in their established order."""
        return tuple(triple for triple in self.order if triple in self.proposals)

    def candidate(
        self, *, frontier: _LazyCandidateFrontier, triple: _CoreTriple
    ) -> tuple[_LazyCandidateFrontier, _CoreCandidate]:
        """Bind the candidate for the offered width; return it and the frontier."""
        return frontier.bind_widths(triple=triple, widths=self.proposals[triple])

    def record(
        self,
        *,
        triple: _CoreTriple,
        reservation_bytes: int,
        resident_bytes: int,
        peak_bytes: int,
        admitted: bool,
    ) -> _BoundedCandidateSource:
        """Hand one verdict to the core's search and queue what it proposes next."""
        selector = self.selectors[triple]
        if selector is None:
            if not admitted:
                return self
            return dataclasses.replace(
                self,
                single_admitted=self.single_admitted | {triple: self.proposals[triple]},
            )
        selector = selector.record(
            widths=self.proposals[triple],
            reservation_bytes=reservation_bytes,
            resident_bytes=resident_bytes,
            peak_bytes=peak_bytes,
            admitted=admitted,
        )
        proposal = selector.propose()
        source = dataclasses.replace(
            self, selectors=self.selectors | {triple: selector}
        )
        if proposal is None:
            return source
        return dataclasses.replace(source, queued=source.queued | {triple: proposal})

    def note_variants(
        self,
        *,
        triple: _CoreTriple,
        keys: tuple[Hashable, ...],
        compiled_before: Container[Hashable],
    ) -> _BoundedCandidateSource:
        """Attribute the lowering keys one wave's evaluation of a core asked for.

        A key is a compiler request when no wave had compiled it by the time
        this wave opened, and a cache hit otherwise; `compiled_before` is the
        set of compiled keys as the wave began. Two cores evaluated in the same
        wave that share a key therefore each count it as a request, because
        neither waited on the other. A key reached again by a later evaluation
        of the same core keeps the verdict of its first appearance.
        """
        seen = self.variants.get(triple, frozendict())
        first = frozendict(
            {key: key not in compiled_before for key in keys if key not in seen}
        )
        return dataclasses.replace(
            self, variants=self.variants | {triple: first | seen}
        )

    def advance(self) -> _BoundedCandidateSource:
        """Open the next wave over the cores whose search proposed another width."""
        return dataclasses.replace(self, proposals=self.queued, queued=frozendict())

    def selected(self, *, triple: _CoreTriple) -> frozendict[str, int] | None:
        """Return the widths this core's search kept, or `None` when it found none."""
        selector = self.selectors[triple]
        if selector is None:
            return self.single_admitted.get(triple)
        decision = selector.selected
        return None if decision is None else decision.widths

    def report(self, *, triple: _CoreTriple, logger: logging.Logger) -> None:
        """Log what one core's search spent and what it kept.

        The counts are the ones the waves measured: the evaluations the search
        spent, the distinct lowering keys those evaluations asked for — the
        donating variant and, where one exists, its fallback — and the split of
        those keys into the requests that reached the compiler and the hits an
        earlier wave had already served.

        A core the waves never opened a search for — one with a single
        admissible width, or one whose residency already reaches the budget —
        has nothing to report.
        """
        selector = self.selectors.get(triple)
        if selector is None:
            return
        variants = self.variants.get(triple, frozendict())
        requests = sum(variants.values())
        logger.info(
            "bounded width search %s: %d admission evaluations, %d unique variants "
            "compiled, %d compiler requests, %d cache hits; selected %r before the "
            "fusion check",
            _describe_triple(triple=triple),
            len(selector.decisions),
            len(variants),
            requests,
            len(variants) - requests,
            None if selector.selected is None else dict(selector.selected.widths),
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _KeptCandidateSource:
    """Offer every core the width an earlier plan of the same inputs admitted.

    One wave evaluates every core at its kept width. The wave admits it against
    the budget as it admits a searched width; the inputs that decided the earlier
    plan are the same, so a refusal here means the plan's key misses an input and
    is an error rather than a reason to search on.
    """

    order: tuple[_CoreTriple, ...]
    widths: frozendict[_CoreTriple, _WidthKey]
    """The admitted width mapping of each core."""
    evaluated: bool = False
    """Whether the one wave has been evaluated."""

    def pending(self) -> tuple[_CoreTriple, ...]:
        """Name every core in the first wave, and none afterwards."""
        return () if self.evaluated else self.order

    def candidate(
        self, *, frontier: _LazyCandidateFrontier, triple: _CoreTriple
    ) -> tuple[_LazyCandidateFrontier, _CoreCandidate]:
        """Bind the candidate at the kept width; return it and the frontier."""
        return frontier.bind_widths(triple=triple, widths=self.widths[triple])

    def record(
        self,
        *,
        triple: _CoreTriple,
        reservation_bytes: int,
        resident_bytes: int,
        peak_bytes: int,
        admitted: bool,
    ) -> _KeptCandidateSource:
        """Accept an admission and raise on a refusal.

        Raises:
            ExecutionPlanningError: The kept width does not fit the budget.

        """
        del peak_bytes
        if admitted:
            return self
        msg = (
            f"The width {dict(self.widths[triple])!r} of "
            f"{_describe_triple(triple=triple)}, kept from an earlier plan of the "
            f"same inputs, needs {reservation_bytes} reservation bytes beside "
            f"{resident_bytes} resident bytes, which exceeds the budget that "
            "admitted it. This is an error in pylcm, please report it."
        )
        raise ExecutionPlanningError(msg)

    def note_variants(
        self,
        *,
        triple: _CoreTriple,
        keys: tuple[Hashable, ...],
        compiled_before: Container[Hashable],
    ) -> _KeptCandidateSource:
        """Ignore the variants a wave lowered; a kept plan reports no search."""
        del triple, keys, compiled_before
        return self

    def advance(self) -> _KeptCandidateSource:
        """Close the source after its one wave."""
        return dataclasses.replace(self, evaluated=True)


type _CandidateSource = (
    _RankedCandidateSource | _BoundedCandidateSource | _KeptCandidateSource
)


def _width_selection_key(
    *,
    frontier: _LazyCandidateFrontier,
    resident_inventory: frozendict[_CoreTriple, ResidentInventory],
    execution: ResolvedExecution,
) -> Hashable:
    """Name every input a budgeted plan's widths follow from.

    - The execution policy with the budget: which widths a search offers, in
      which order, and what they are admitted against.
    - Per core, its top-ranked candidate's lowering keys and axes. Every other
      candidate of the core differs from it in the widths alone, so these fix each
      candidate's program and with it the compiler reservation.
    - Per core, its transfer plan and what its position keeps resident
      (`ResidentInventory.admission_key`), which fix each candidate's resident
      bytes.
    """
    return (
        _execution_policy_key(execution=execution),
        tuple(
            (
                triple,
                top.lowering_key,
                top.fallback_key,
                top.resolved.requirements.axes,
                top.resolved.input_transfer_plan,
                resident_inventory[triple].admission_key(),
            )
            for triple in frontier.order
            for top in (frontier.bound_records[triple][0],)
        ),
    )


type _LoweringWave = tuple[tuple[Hashable, _CoreCandidate], ...]


def _uncompiled(
    *,
    keys: frozendict[_CoreCandidate, Hashable],
    order: tuple[_CoreCandidate, ...],
    cache: ExecutableCache,
) -> _LoweringWave:
    """Take the first planned representative of each uncompiled key."""
    seen: set[Hashable] = set()
    new: list[tuple[Hashable, _CoreCandidate]] = []
    for candidate in order:
        key = keys[candidate]
        if key not in cache.compiled and key not in seen:
            seen.add(key)
            new.append((key, candidate))
    return tuple(new)


def _refusable_keys(
    *,
    keys: frozendict[_CoreCandidate, Hashable],
    searched: Container[_CoreTriple],
) -> frozenset[Hashable]:
    """Name the keys whose compile may run out of device memory without an error.

    A key qualifies when every core asking for it searches its width; a key a
    core with a fixed width shares keeps that core's error.
    """
    return frozenset(keys.values()) - {
        key for candidate, key in keys.items() if candidate[0] not in searched
    }


def _refuse_out_of_memory(
    *, source: _CandidateSource, triple: _CoreTriple
) -> _CandidateSource:
    """Refuse a core's candidate whose compile ran out of device memory.

    Only the ranked walk refuses on a compile that ran out of memory, and it
    reads nothing but the verdict, so no compiler report stands behind the zeros.
    """
    return source.record(
        triple=triple,
        reservation_bytes=0,
        resident_bytes=0,
        peak_bytes=0,
        admitted=False,
    )


def _measure_variant(
    *,
    variant_key: Hashable,
    resolved_program: ResolvedCoreProgram,
    internal_arguments: frozendict[ReferenceName, ShapeDtypePytree],
    triple: _CoreTriple,
    cache: ExecutableCache,
    resident_inventory: frozendict[_CoreTriple, ResidentInventory],
    logger: logging.Logger,
) -> int:
    """Report one variant's residency, reserving its compiler memory once.

    The reservation is cached under the variant's own key, so two triples
    sharing a key read one report; the residency is taken per candidate,
    because the bytes a variant leaves resident depend on the triple's
    position in the plan.
    """
    if variant_key not in cache.memory:
        memory = compiler_memory_reservation(
            compiled=cache.compiled[variant_key],
            widths=resolved_program.tile_widths,
        )
        cache.add(memory=frozendict({variant_key: memory}))
        _log_kernel_memory(
            compiled=cache.compiled[variant_key],
            label=cache.labels[variant_key],
            logger=logger,
            precomputed_peak_bytes=memory.peak_bytes,
        )
    return _candidate_resident_bytes(
        compiled=cache.compiled[variant_key],
        program=resolved_program,
        internal_arguments=internal_arguments,
        inventory=resident_inventory[triple],
    )


def _queue_next_candidate(
    *,
    triple: _CoreTriple,
    position: int,
    frontier_lengths: frozendict[_CoreTriple, int],
) -> int | None:
    """Return the triple's next rank when its frontier offers one, else `None`.

    A triple whose frontier is spent is simply left out of the next wave; the
    planner reports it by name when selection reaches it.
    """
    return position + 1 if position + 1 < frontier_lengths[triple] else None


def _lower_and_compile_wave(
    *,
    new_lowerings: _LoweringWave,
    resolved_programs: frozendict[_CoreCandidate, ResolvedCoreProgram],
    all_layouts: frozendict[_CoreTriple, ResolvedOutputLayout],
    internal_templates: frozendict[
        _CoreCandidate, frozendict[ReferenceName, ShapeDtypePytree]
    ],
    donations: frozendict[_CoreCandidate, tuple[ResolvedDonation, ...]],
    ages: TimeAxis,
    n_triples_per_lowering: frozendict[Hashable, int],
    log_kernel_memory: bool,
    n_workers: int,
    logger: logging.Logger,
    cache: ExecutableCache,
    refusable: frozenset[Hashable] = frozenset(),
) -> frozendict[Hashable, BaseException]:
    """Lower one wave's new candidates in order and compile them on the pool.

    Executables and their log labels land in the cache's `compiled` and `labels`,
    keyed by lowering key; `CompilationWave` owns the threading and error
    contract.

    A key in `refusable` whose compile runs out of device memory gets no
    executable. XLA's autotuner places a fusion's operands on the device while
    compiling, so whether it runs out can depend on the wave's other compiles;
    such a key is compiled once more on its own before it is given up.

    Returns:
        XLA's error for each key of the wave that was given up, by key.

    """
    refused: dict[Hashable, BaseException] = {}
    batches = [new_lowerings]
    for batch in batches:
        with CompilationWave.open(
            n_workers=n_workers,
            logger=logger,
            log_kernel_memory=log_kernel_memory,
            cache=cache,
            refusable=refusable,
        ) as opened:
            wave = opened
            for i, (lowering_key, candidate) in enumerate(batch, 1):
                triple, _ = candidate
                regime_name, period, core_key = triple
                resolved = resolved_programs[candidate]
                label = (
                    f"{regime_name} {core_key} "
                    f"({coordinate_kind(ages)} {ages.values[period].item()}, "
                    f"widths={dict(resolved.tile_widths)!r})"
                )
                cache.add(labels=frozendict({lowering_key: label}))
                log_module_fanout(
                    label=label,
                    n_triples=n_triples_per_lowering[lowering_key],
                    logger=logger,
                )
                logger.info("%d/%d  %s", i, len(batch), label)
                wave, _ = wave.lower(
                    lowering_key=lowering_key,
                    label=label,
                    lower=functools.partial(
                        _lower_resolved_candidate,
                        resolved=resolved,
                        layout=all_layouts[triple],
                        donated=_donated_arguments(donations=donations[candidate]),
                        internal_templates=internal_templates[candidate],
                        label=label,
                    ),
                )
            out_of_memory = wave.close()
        for lowering_key, _ in batch:
            refused.pop(lowering_key, None)
        refused.update(out_of_memory)
        if len(batch) > 1:
            for lowering_key, candidate in batch:
                if lowering_key not in out_of_memory:
                    continue
                logger.info(
                    "  compiling %s ran out of device memory; compiling it alone",
                    cache.labels[lowering_key],
                )
                batches.append(((lowering_key, candidate),))
    return frozendict(refused)


def _lower_resolved_candidate(
    *,
    resolved: ResolvedCoreProgram,
    layout: ResolvedOutputLayout,
    donated: tuple[str, ...],
    internal_templates: frozendict[ReferenceName, ShapeDtypePytree],
    label: str,
) -> jax.stages.Lowered:
    """Trace and lower one resolved solve candidate at its output layout."""
    static_kwargs = resolved.static_kwargs
    static_names = tuple(axis.width_keyword for axis in resolved.requirements.axes)
    jitted = jax.jit(
        resolved.function,
        static_argnames=static_names,
        out_shardings=layout.out_shardings,
        donate_argnames=donated or None,
    )
    low = jitted.lower(**resolved.arguments, **internal_templates, **static_kwargs)
    _assert_lowered_output_roles(
        lowered=low,
        output_roles=resolved.output_roles,
        layout=layout,
        label=label,
    )
    return low


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _SubmittedCompile:
    """One program a wave lowered, with the compile it handed to the pool."""

    future: Future[
        tuple[Hashable, jax.stages.Compiled, CompilerMemoryReservation | None]
    ]
    """The pool's compile of the lowered program, with its memory report if read."""

    label: str
    """Names the program in logs and error notes."""

    out_info: ShapeDtypePytree
    """The lowered program's output descriptors."""

    publish: Callable[..., None] | None
    """Receives the executable when the wave closes, if given."""

    refusable: bool
    """Whether running out of device memory leaves the key without an error."""


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class CompilationWave:
    """Lower programs on the calling thread and compile each on a thread pool.

    Tracing is single-threaded and reads the calling thread's JAX trace settings,
    so every program is lowered on the thread that opened the wave. XLA releases
    the GIL, so each lowered program goes to the pool at once and compiles while
    the next one is being lowered. Pool tasks run in a copy of the caller's
    contextvars.

    A wave is a value: `lower` returns the wave with the program added, and the
    caller carries it to the next `lower`. The owner closes the last wave with
    `close`, which waits for every compile, puts each executable into the cache's
    `compiled` under its lowering key, and hands it to the publisher its `lower`
    call named. Entering the first wave as a context manager shuts the pool down
    when the owner leaves, and on an error cancels compiles not yet started.

    A lowered program's output descriptors carry the shardings its lowering
    declares; outputs whose placement the compiler chooses carry none. A caller
    whose next program needs those shardings asks `lower` to wait for the compile.

    The first error is raised on the caller as soon as the caller sees it, with a
    note naming the program:
    - a lowering error at once, noted `while lowering <label>`;
    - a compile error before the next lowering starts, on `lower(wait=True)`, or
      on `close`, noted `while compiling <label>`.

    Either way no further program is lowered, compiles not yet started are
    cancelled, running ones finish in the background with their results
    discarded, and nothing from the wave is published.

    With `admit`, a program too large for its caller ends the wave the same way:
    the compile thread calls `admit` with the program's memory report, and an
    error `admit` raises counts as that program's compile error.

    A compile of a key in `refusable` that runs out of device memory is no
    error: `close` returns XLA's error for that key, and the key gets no
    executable.
    """

    pool: ThreadPoolExecutor
    """The compile threads; a resource the owner shuts down by leaving the wave."""

    logger: logging.Logger
    """Receives the lowering and compile timings."""

    log_kernel_memory: bool
    """Whether to log each executable's memory analysis."""

    cache: ExecutableCache
    """Receives each executable in `compiled` under its lowering key."""

    compile_phase: str | None = None
    """Phase record bracketing each compile, if any."""

    refusable: frozenset[Hashable] = frozenset()
    """Lowering keys whose compile may run out of device memory."""

    admit: Callable[..., None] | None = None
    """Called with `name=` and `memory=` of each program whose report is read."""

    submitted: frozendict[Hashable, _SubmittedCompile] = frozendict()
    """The programs lowered so far, by lowering key."""

    order: tuple[Hashable, ...] = ()
    """The lowering keys in the order their programs were lowered."""

    @classmethod
    def open(
        cls,
        *,
        n_workers: int,
        logger: logging.Logger,
        log_kernel_memory: bool,
        cache: ExecutableCache,
        compile_phase: str | None = None,
        refusable: frozenset[Hashable] = frozenset(),
        admit: Callable[..., None] | None = None,
    ) -> CompilationWave:
        """Open an empty wave on a pool of `n_workers` compile threads.

        Args:
            n_workers: Number of compile threads.
            logger: Receives the lowering and compile timings.
            log_kernel_memory: Whether to log each executable's memory analysis.
            cache: Receives each executable in `compiled` under its lowering key.
            compile_phase: Phase record bracketing each compile, if any.
            refusable: Lowering keys whose compile may run out of device memory
                without failing the wave.
            admit: Called on the compile thread as `admit(name=label, memory=...)`
                for each program whose `lower` call names a `read_memory`.

        """
        return cls(
            pool=ThreadPoolExecutor(max_workers=n_workers),
            logger=logger,
            log_kernel_memory=log_kernel_memory,
            cache=cache,
            compile_phase=compile_phase,
            refusable=refusable,
            admit=admit,
        )

    def __enter__(self) -> Self:
        return self

    def lower(
        self,
        *,
        lowering_key: Hashable,
        label: str,
        lower: Callable[[], jax.stages.Lowered],
        read_memory: Callable[..., CompilerMemoryReservation] | None = None,
        publish: Callable[..., None] | None = None,
        wait: bool = False,
    ) -> tuple[CompilationWave, ShapeDtypePytree]:
        """Lower one program here, submit its compile, and return its outputs.

        A key this wave already lowered is not lowered again.

        Args:
            lowering_key: The program's compiler identity.
            label: Names the program in logs and error notes.
            lower: Traces and lowers the program.
            read_memory: Reads the executable's memory report, passed as
                `compiled=`, on the compile thread.
            publish: Receives the executable as `executable=` and its report, or
                `None`, as `memory=` on the caller when the wave closes.
            wait: Whether to wait for the compile and return the executable's
                output descriptors, whose shardings are the compiler's.

        Returns:
            The wave with the program added, and the program's output tree of
            shape descriptors.

        """
        wave = (
            self
            if lowering_key in self.submitted
            else self._submit(
                lowering_key=lowering_key,
                label=label,
                lower=lower,
                read_memory=read_memory,
                publish=publish,
            )
        )
        submitted = wave.submitted[lowering_key]
        if not wait:
            return wave, submitted.out_info
        try:
            _, executable, _ = submitted.future.result()
        except BaseException as error:
            error.add_note(f"while compiling {submitted.label}")
            raise
        return wave, executable.out_info

    def _submit(
        self,
        *,
        lowering_key: Hashable,
        label: str,
        lower: Callable[[], jax.stages.Lowered],
        read_memory: Callable[..., CompilerMemoryReservation] | None,
        publish: Callable[..., None] | None,
    ) -> CompilationWave:
        """Lower one program on the calling thread and hand its compile to the pool."""
        self._raise_first_compile_error()
        self.logger.info("  lowering %s ...", label)
        start = time.monotonic()
        try:
            low = lower()
        except BaseException as exc:
            exc.add_note(f"while lowering {label}")
            raise
        self.logger.info(
            "  lowered in %s", format_duration(seconds=time.monotonic() - start)
        )
        compile_one = functools.partial(
            _compile_and_admit,
            compile_program=functools.partial(
                _compile_and_log,
                lowering_key=lowering_key,
                low=low,
                label=label,
                log_kernel_memory=self.log_kernel_memory,
                logger=self.logger,
                phase=self.compile_phase,
            ),
            label=label,
            read_memory=read_memory,
            admit=self.admit,
        )
        context = contextvars.copy_context()
        future = self.pool.submit(lambda: context.run(compile_one))
        return dataclasses.replace(
            self,
            submitted=self.submitted
            | {
                lowering_key: _SubmittedCompile(
                    future=future,
                    label=label,
                    out_info=low.out_info,
                    publish=publish,
                    refusable=lowering_key in self.refusable,
                )
            },
            order=(*self.order, lowering_key),
        )

    # keyword-only-exempt: library-callback=contextlib.AbstractContextManager
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
            return
        self.pool.shutdown()

    def close(self) -> frozendict[Hashable, BaseException]:
        """Wait for every compile, then cache and publish each executable.

        Returns:
            XLA's error for each refusable key whose compile ran out of device
            memory, by key; those keys get no executable.

        """
        labels = {
            self.submitted[key].future: (key, self.submitted[key].label)
            for key in self.order
        }
        executables: dict[Hashable, jax.stages.Compiled] = {}
        reports: dict[Hashable, CompilerMemoryReservation | None] = {}
        out_of_memory: dict[Hashable, BaseException] = {}
        for future in as_completed(labels):
            key, label = labels[future]
            try:
                lowering_key, executable, memory = future.result()
            except BaseException as error:
                if self._refused(key=key, error=error):
                    out_of_memory[key] = error
                    continue
                error.add_note(f"while compiling {label}")
                self.pool.shutdown(wait=False, cancel_futures=True)
                raise
            executables[lowering_key] = executable
            reports[lowering_key] = memory
        self.pool.shutdown()
        self.cache.add(compiled=frozendict(executables))
        for lowering_key in self.order:
            publish = self.submitted[lowering_key].publish
            if publish is not None and lowering_key not in out_of_memory:
                publish(
                    executable=self.cache.compiled[lowering_key],
                    memory=reports[lowering_key],
                )
        return frozendict(out_of_memory)

    def _raise_first_compile_error(self) -> None:
        """Raise the error of a compile that has already failed, if any."""
        for key in self.order:
            submitted = self.submitted[key]
            future = submitted.future
            if future.done() and not future.cancelled():
                error = future.exception()
                if error is not None and not self._refused(key=key, error=error):
                    error.add_note(f"while compiling {submitted.label}")
                    raise error

    def _refused(self, *, key: Hashable, error: BaseException) -> bool:
        """Return whether a compile's error is a refusable key running out of memory."""
        return self.submitted[key].refusable and is_device_out_of_memory(error=error)


def close_lowered_wave(*, wave: CompilationWave | None) -> None:
    """Close the wave a dual-mode lowering returned; it returns `None` only unlowered.

    Simulation compiles each program at one width and has none narrower to yield
    to, so its wave refuses no compile: `close` raises every compile error,
    running out of device memory included, noted with the program.

    Raises:
        ExecutionPlanningError: The lowering returned no wave, or the wave would
            refuse a compile.

    """
    if wave is None:
        raise ExecutionPlanningError("Lowering into a wave lost the wave.")
    if wave.refusable:
        raise ExecutionPlanningError(
            "A simulation wave refuses no compile; a compile that runs out of "
            "device memory is raised."
        )
    wave.close()


def _compile_and_admit(
    *,
    compile_program: Callable[[], tuple[Hashable, jax.stages.Compiled]],
    label: str,
    read_memory: Callable[..., CompilerMemoryReservation] | None,
    admit: Callable[..., None] | None,
) -> tuple[Hashable, jax.stages.Compiled, CompilerMemoryReservation | None]:
    """Compile a program, read its memory report once and hand it to `admit`."""
    lowering_key, executable = compile_program()
    memory = None if read_memory is None else read_memory(compiled=executable)
    if admit is not None and memory is not None:
        admit(name=label, memory=memory)
    return lowering_key, executable, memory


def _compile_and_log(
    *,
    lowering_key: Hashable,
    low: jax.stages.Lowered,
    label: str,
    log_kernel_memory: bool,
    logger: logging.Logger,
    phase: str | None,
) -> tuple[Hashable, jax.stages.Compiled]:
    """Compile one lowered program on a pool thread and log its timing."""
    logger.info("  compiling %s ...", label)
    start = time.monotonic()
    with contextlib.nullcontext() if phase is None else nested_phase(name=phase):
        result = low.compile()
    elapsed = time.monotonic() - start
    # The record carries the compiled program, so a handler can read its HLO.
    logger.info(
        "  compiled  %s  %s",
        label,
        format_duration(seconds=elapsed),
        extra={"lcm_compiled": result},
    )
    if log_kernel_memory:
        _log_kernel_memory(compiled=result, label=label, logger=logger)
    return lowering_key, result


def _execution_metadata(
    *, programs: frozendict[_CoreTriple, ResolvedCoreProgram]
) -> frozendict[_CoreTriple, _ProgramExecutionMetadata]:
    """Retain selected declaration facts without pinning argument templates."""
    return frozendict(
        {
            triple: _ProgramExecutionMetadata(
                requirements=program.requirements,
                disposition=program.disposition,
                scope=program.scope,
                input_transfer_plan=program.input_transfer_plan,
                collects_continuation_read_counts=isinstance(
                    program.output_roles, BoundedResult
                )
                and isinstance(
                    program.output_roles.continuation_read_counts,
                    ContinuationReadCounts,
                ),
            )
            for triple, program in programs.items()
        }
    )


def _count_triples_per_lowering_key(
    *,
    lowering_keys: frozendict[_CoreCandidate, Hashable],
) -> frozendict[Hashable, int]:
    """Count the candidate addresses each compiled module will serve.

    A shared callable with distinct output layouts is deliberately counted as
    distinct lowered modules.
    """
    counts: dict[Hashable, int] = {}
    for key in lowering_keys.values():
        counts[key] = counts.get(key, 0) + 1
    return frozendict(counts)


def _callables_by_key(
    *,
    lowering_keys: frozendict[_CoreCandidate, Hashable],
    resolved_programs: frozendict[_CoreCandidate, ResolvedCoreProgram],
    known: _CallablesByKey = frozendict(),
) -> _CallablesByKey:
    """Add each candidate's callable under its key, one callable per key.

    A key is an assertion about what a program computes, and the callables are
    the oracle for it: two candidates that agree on the key while carrying
    different callables mean the key promises a sharing the callables do not
    support, and compiling one of them once would run one period's closure in
    another period's place. Two declarations reach that state:

    - the published identity is coarser than what the solver specialized;
    - the solver builds an equivalent but distinct callable per period it groups
      under one key, where the key promises one callable object.

    Both colliding addresses are named, so a reader can see which two programs
    the identity failed to tell apart.

    Args:
        lowering_keys: The compilation key of every resolved candidate.
        resolved_programs: The candidates' resolved programs.
        known: The callables of the candidates checked so far.

    Returns:
        `known` with, for each new key, the first candidate under it and the
        identity of its callable.

    Raises:
        ExecutionPlanningError: If two candidates share a key over different
            callables.

    """
    seen_by_key = dict(known)
    for candidate, lowering_key in lowering_keys.items():
        callable_key = _func_dedup_key(func=resolved_programs[candidate].function)
        known_candidate, known_callable = seen_by_key.setdefault(
            lowering_key, (candidate, callable_key)
        )
        if known_callable != callable_key:
            msg = (
                "Two core programs share one compilation key but are different "
                f"callables: {_describe_triple(triple=known_candidate[0])} and "
                f"{_describe_triple(triple=candidate[0])}. Either the program "
                "identity is too coarse for this solver's specialization, or the "
                "solver builds an equivalent but distinct callable for each period "
                "it groups under one key; periods grouped under one key must reach "
                "one callable object."
            )
            raise ExecutionPlanningError(msg)
    return frozendict(seen_by_key)


def _describe_triple(*, triple: _CoreTriple) -> str:
    """Name one core's address in the words a model author uses."""
    regime_name, period, core_name = triple
    return f"regime {regime_name!r}, core {core_name!r}, period {period}"


def _resolve_candidate_donations(
    *,
    resolved_programs: frozendict[_CoreCandidate, ResolvedCoreProgram],
    representatives: frozendict[_CoreTriple, ResolvedCoreProgram],
    input_liveness: PlannedInputLiveness[_InputDispatch, ValueArtifactAddress],
    n_steps: int,
    enable_jit: bool,
    donate_buffers: bool,
) -> tuple[
    frozendict[_CoreCandidate, tuple[ResolvedDonation, ...]],
    frozendict[
        tuple[int, RegimeName],
        frozendict[ValueArtifactAddress, frozenset[ValueConsumerAddress]],
    ],
    frozendict[_CoreCandidate, tuple[ResolvedDonation, ...]],
]:
    """Decide what each bound candidate donates, and against which read census.

    Returns:
        The ledger's nominations, the unit read census every dispatch is judged
        against, and the nominations that survived that census.

    """
    nominations = {
        candidate: (
            resolve_donations(
                program=resolved,
                dispatch=(candidate[0][1], candidate[0][0]),
                ledger=input_liveness,
                n_steps=n_steps,
            )
            if enable_jit and donate_buffers
            else ()
        )
        for candidate, resolved in resolved_programs.items()
    }
    # Two cores nominating one artifact is a declaration defect, so it is
    # refused here, over the nominations: withholding one of them afterwards
    # would resolve the competition instead of reporting it.
    _fail_if_a_unit_donates_one_artifact_twice(donations=frozendict(nominations))
    # Donation consumes one executable input, so the surviving nominations need
    # the unit's read census next to the ledger's per-dispatch count. The
    # representatives carry it: every core of the unit appears once, and the
    # declared reads a census counts do not vary with the width.
    unit_programs: dict[tuple[int, RegimeName], list[ResolvedCoreProgram]] = {}
    for triple in sorted(representatives):
        regime_name, step, _core_key = triple
        unit_programs.setdefault((step, regime_name), []).append(
            representatives[triple]
        )
    readers_by_dispatch = frozendict(
        {
            dispatch: unit_input_readers(programs=tuple(programs))
            for dispatch, programs in unit_programs.items()
        }
    )
    donations = {
        candidate: withhold_shared_donations(
            program=resolved_programs[candidate],
            donations=decisions,
            unit_readers=readers_by_dispatch[(candidate[0][1], candidate[0][0])],
        )
        for candidate, decisions in nominations.items()
    }
    return frozendict(nominations), readers_by_dispatch, frozendict(donations)


def _checked_producer_records(
    *,
    top: ResolvedProducer,
    candidate: ResolvedCoreProgram,
    templates: frozendict[ReferenceName, ShapeDtypePytree],
) -> None:
    """Hold one newly bound producer candidate against its top-ranked record.

    A consumer is lowered against the record of the producer's top-ranked
    candidate, before the budget selects which width runs, so every candidate
    that is bound has to publish the same subtree per label — the same shape,
    the same dtype and the same weak typing. The candidate is traced here, when
    a refusal or a width search binds it, so invariance is proven for every
    candidate that can run rather than traced over the whole ranked frontier.

    Args:
        top: The record of the top-ranked candidate the consumers were lowered
            against.
        candidate: The newly bound width candidate.
        templates: The internal-input templates the core was resolved with.

    Raises:
        ExecutionPlanningError: The candidate publishes a different subtree.

    """
    assert_width_invariant_internal_outputs(
        candidates=(top, resolve_producer(program=candidate, templates=templates))
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CoreFrontier:
    """What one core's not-yet-bound width candidates are bound from.

    Everything here is decided before any width is: the abstract program, the
    resolved transfer plan it shares with every width, the internal-input
    templates its cell published, and the ranked width frontier. Binding a later
    candidate therefore asks nothing of the cell it was materialized in, and the
    trees retained are abstract.
    """

    program: MaterializedCoreProgram
    transfer_plan: tuple[ResolvedValueTransfer, ...]
    templates: frozendict[ReferenceName, ShapeDtypePytree]
    widths: tuple[frozendict[str, int], ...]
    top_record: ResolvedProducer | None
    """The top-ranked candidate's producer record, for a consumed producer.

    Consumers are lowered against it, so a later candidate is held against it
    when bound. `None` for a core no consumer reads.
    """


def _check_against_top_record(
    *, frontier: _CoreFrontier, resolved: ResolvedCoreProgram
) -> None:
    """Hold a consumed producer's newly bound candidate against its top record."""
    if frontier.top_record is not None:
        _checked_producer_records(
            top=frontier.top_record,
            candidate=resolved,
            templates=frontier.templates,
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _BoundCandidate:
    """One bound width candidate and every planning fact the solve reads of it."""

    candidate: _CoreCandidate
    resolved: ResolvedCoreProgram
    internal_template: frozendict[ReferenceName, ShapeDtypePytree]
    nominations: tuple[ResolvedDonation, ...]
    """Donations the liveness ledger allows, before shared readers withhold any."""
    donations: tuple[ResolvedDonation, ...]
    lowering_key: Hashable
    fallback_key: Hashable | None
    """Lowering key of the donation-free variant, for a candidate that donates."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class _LazyCandidateFrontier:
    """Bind a core's ranked width candidates one refusal at a time.

    `plan_workspace` walks the ranked frontier widest first and keeps the first
    candidate admission admits, so a core whose widest candidate fits never needs
    a narrower one resolved, lowered or compiled. This holds the state the
    whole-frontier binding built once — the marks census, the liveness ledger, the
    unit read census and the per-core argument descriptions — and extends it by
    exactly one candidate whenever a compilation wave reports a refusal.

    The candidate order is the width frontier's, unchanged, and every derived
    fact a later candidate needs is width-invariant and already complete, so the
    plan admission sees is the plan it saw when the whole frontier was bound
    ahead of it.

    An immutable value: binding a candidate returns a new frontier holding it,
    and the compilation that drives the binding rebinds its local frontier to
    what each binding returns. The bound candidates are held by core, in the
    order they were bound.
    """

    order: tuple[_CoreTriple, ...]
    frontiers: frozendict[_CoreTriple, _CoreFrontier]
    frontier_lengths: frozendict[_CoreTriple, int]
    layouts: frozendict[_CoreTriple, ResolvedOutputLayout]
    argument_keys: frozendict[_CoreTriple, Hashable]
    """The width-invariant description of each core's dynamic arguments."""
    transfer_consumers: frozendict[_ConsumerKey, frozenset[_CoreTriple]]
    readers_by_dispatch: frozendict[
        tuple[int, RegimeName],
        frozendict[ValueArtifactAddress, frozenset[ValueConsumerAddress]],
    ]
    input_liveness: PlannedInputLiveness[_InputDispatch, ValueArtifactAddress]
    regimes: frozendict[RegimeName, Regime]
    program_fingerprint: str
    n_steps: int
    enable_jit: bool
    donate_buffers: bool
    bound_records: frozendict[_CoreTriple, tuple[_BoundCandidate, ...]] = (
        dataclasses.field(repr=False)
    )
    """Per core, every candidate bound so far, in the order it was bound."""
    callables_by_key: _CallablesByKey = dataclasses.field(repr=False)
    """The callable behind every lowering key bound so far."""

    def __post_init__(self) -> None:
        """Require bound candidates for exactly the cores in order."""
        if frozenset(self.bound_records) != frozenset(self.order):
            msg = "The frontier must start with one bound candidate per core in order."
            raise ExecutionPlanningError(msg)

    def bound(self, candidate: _CoreCandidate) -> _BoundCandidate:
        """Return the record of one bound candidate.

        Raises:
            KeyError: The candidate has not been bound.

        """
        for record in self.bound_records.get(candidate[0], ()):
            if record.candidate == candidate:
                return record
        raise KeyError(candidate)

    def bound_candidates(self, *, triple: _CoreTriple) -> tuple[_CoreCandidate, ...]:
        """Return one core's bound candidates in the order they were bound."""
        return tuple(record.candidate for record in self.bound_records.get(triple, ()))

    def _records(self) -> tuple[_BoundCandidate, ...]:
        return tuple(
            record
            for triple in self.order
            for record in self.bound_records.get(triple, ())
        )

    def resolved_programs(self) -> frozendict[_CoreCandidate, ResolvedCoreProgram]:
        """Snapshot every bound candidate's resolved program."""
        return frozendict({r.candidate: r.resolved for r in self._records()})

    def internal_templates(
        self,
    ) -> frozendict[_CoreCandidate, frozendict[ReferenceName, ShapeDtypePytree]]:
        """Snapshot every bound candidate's internal-input templates."""
        return frozendict({r.candidate: r.internal_template for r in self._records()})

    def _nominations_at(
        self, *, step: int, regime_name: RegimeName
    ) -> frozendict[_CoreCandidate, tuple[ResolvedDonation, ...]]:
        """Snapshot the nominated donations of one regime and period's candidates."""
        return frozendict(
            {
                record.candidate: record.nominations
                for triple in self.order
                if triple[:2] == (regime_name, step)
                for record in self.bound_records[triple]
            }
        )

    def donations(self) -> frozendict[_CoreCandidate, tuple[ResolvedDonation, ...]]:
        """Snapshot every bound candidate's donations."""
        return frozendict({r.candidate: r.donations for r in self._records()})

    def lowering_keys(self) -> frozendict[_CoreCandidate, Hashable]:
        """Snapshot every bound candidate's lowering key."""
        return frozendict({r.candidate: r.lowering_key for r in self._records()})

    def fallback_keys(self) -> frozendict[_CoreCandidate, Hashable]:
        """Snapshot the donation-free variant's key of every donating candidate."""
        return frozendict(
            {
                r.candidate: r.fallback_key
                for r in self._records()
                if r.fallback_key is not None
            }
        )

    def fallback_donations(
        self,
    ) -> frozendict[_CoreCandidate, tuple[ResolvedDonation, ...]]:
        """Snapshot the (empty) donations of every donation-free variant."""
        return frozendict(dict.fromkeys(self.fallback_keys(), ()))

    def candidate(
        self, *, triple: _CoreTriple, position: int
    ) -> tuple[_LazyCandidateFrontier, _CoreCandidate]:
        """Return the candidate at one rank, binding the ranks up to it on the way.

        Returns:
            Tuple of the frontier holding every rank up to `position`, and the
            candidate at it.

        """
        frontier = self
        while len(frontier.bound_records[triple]) <= position:
            frontier = frontier._with_next_bound(triple=triple)
        return frontier, frontier.bound_records[triple][position].candidate

    def _with_next_bound(self, *, triple: _CoreTriple) -> _LazyCandidateFrontier:
        """Bind one core's next-ranked candidate and everything derived from it."""
        frontier = self.frontiers[triple]
        position = len(self.bound_records[triple])
        resolved = resolve_core_program_candidates(
            program=frontier.program,
            tile_widths=frontier.widths[position : position + 1],
            input_transfer_plan=frontier.transfer_plan,
            abstract_inputs=True,
        )[0]
        _check_against_top_record(frontier=frontier, resolved=resolved)
        bound, _candidate = self._bind_resolved(triple=triple, resolved=resolved)
        return bound

    def bind_widths(
        self, *, triple: _CoreTriple, widths: frozendict[str, int]
    ) -> tuple[_LazyCandidateFrontier, _CoreCandidate]:
        """Bind one core at a width mapping the ranked frontier never offered.

        A bounded width search proposes widths between the ranked candidates, so
        the mapping handed here is resolved through the same
        `resolve_core_program_candidates` call a ranked candidate is resolved
        through, with the same abstract inputs and the same transfer plan. A
        consumed producer's new candidate is then held against the top-ranked
        record its consumers were lowered against, so the width-invariance of
        the subtrees it publishes is established for the proposed width too.

        Args:
            triple: The regime, period and core the width belongs to.
            widths: One width per declared execution axis.

        Returns:
            Tuple of the frontier holding the candidate, and the bound candidate,
            which is the one already bound when this width was evaluated before.

        Raises:
            ValueError: An axis declaration refuses the width.
            ExecutionPlanningError: The core retains no frontier to bind from,
                or a candidate publishes a width-dependent internal output.

        """
        for record in self.bound_records[triple]:
            if record.candidate[1] == widths:
                return self, record.candidate
        frontier = self.frontiers.get(triple)
        if frontier is None:
            msg = (
                "A width search asked for widths "
                f"{dict(widths)!r} at {_describe_triple(triple=triple)}, "
                "whose single admissible width was bound before the search began."
            )
            raise ExecutionPlanningError(msg)
        resolved = resolve_core_program_candidates(
            program=frontier.program,
            tile_widths=(frozendict(widths),),
            input_transfer_plan=frontier.transfer_plan,
            abstract_inputs=True,
        )[0]
        _check_against_top_record(frontier=frontier, resolved=resolved)
        return self._bind_resolved(triple=triple, resolved=resolved)

    def _lowering_key(
        self,
        *,
        candidate: _CoreCandidate,
        resolved: ResolvedCoreProgram,
        templates: frozendict[ReferenceName, ShapeDtypePytree],
        donations: tuple[ResolvedDonation, ...],
    ) -> Hashable:
        return _lowering_keys(
            resolved_programs=frozendict({candidate: resolved}),
            internal_templates=frozendict({candidate: templates}),
            layouts=self.layouts,
            donations=frozendict({candidate: donations}),
            regimes=self.regimes,
            program_fingerprint=self.program_fingerprint,
            argument_keys=self.argument_keys,
        )[candidate]

    def _bind_resolved(
        self, *, triple: _CoreTriple, resolved: ResolvedCoreProgram
    ) -> tuple[_LazyCandidateFrontier, _CoreCandidate]:
        """Derive everything one resolved candidate needs, on a frontier holding it."""
        templates = self.frontiers[triple].templates
        candidate = (triple, resolved.tile_widths)
        resolved = _apply_transfer_marks(
            programs=frozendict({candidate: resolved}),
            consumers=self.transfer_consumers,
        )[candidate]
        regime_name, step, _core_key = triple
        nominations = (
            resolve_donations(
                program=resolved,
                dispatch=(step, regime_name),
                ledger=self.input_liveness,
                n_steps=self.n_steps,
            )
            if self.enable_jit and self.donate_buffers
            else ()
        )
        if nominations:
            _fail_if_a_unit_donates_one_artifact_twice(
                donations=self._nominations_at(step=step, regime_name=regime_name)
                | {candidate: nominations}
            )
        donations = withhold_shared_donations(
            program=resolved,
            donations=nominations,
            unit_readers=self.readers_by_dispatch[(step, regime_name)],
        )
        lowering_key = self._lowering_key(
            candidate=candidate,
            resolved=resolved,
            templates=templates,
            donations=donations,
        )
        callables_by_key = _callables_by_key(
            lowering_keys=frozendict({candidate: lowering_key}),
            resolved_programs=frozendict({candidate: resolved}),
            known=self.callables_by_key,
        )
        record = _BoundCandidate(
            candidate=candidate,
            resolved=resolved,
            internal_template=templates,
            nominations=nominations,
            donations=donations,
            lowering_key=lowering_key,
            fallback_key=(
                self._lowering_key(
                    candidate=candidate,
                    resolved=resolved,
                    templates=templates,
                    donations=(),
                )
                if _donated_arguments(donations=donations)
                else None
            ),
        )
        return (
            dataclasses.replace(
                self,
                bound_records=self.bound_records
                | {triple: (*self.bound_records[triple], record)},
                callables_by_key=callables_by_key,
            ),
            candidate,
        )


def _resolve_output_layouts_and_lowering_keys(
    *,
    all_programs: frozendict[_CoreTriple, CoreProgram],
    regimes: frozendict[RegimeName, Regime],
    program_fingerprint: str,
    flat_params: FlatParams,
    solve_parameter_views: frozendict[RegimeName, FlatParams] = frozendict({}),
    ages: TimeAxis,
    next_regime_to_V_arr: frozendict[RegimeName, ValueTemplate],
    next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload],
    next_edge_to_V_arr: frozendict[_EdgeKey, ValueTemplate],
    budget_bytes: int | None,
    execution_widths: ResolvedExecution,
    enable_jit: bool,
    continuous_sharded_state: StateName | None = None,
    donate_buffers: bool = True,
    persistable_artifact_refs: frozenset[ArtifactRef],
    process_grid_resolver: ProcessGridResolver | None = None,
    structural_blueprints: StructuralBlueprintCache[_StructuralBlueprint] | None = None,
    base_state_action_spaces: frozendict[RegimeName, StateActionSpace] | None = None,
    logger: logging.Logger | None = None,
) -> tuple[
    frozendict[_CoreTriple, ResolvedOutputLayout],
    frozendict[_CoreCandidate, Hashable],
    frozendict[_CoreCandidate, ResolvedCoreProgram],
    frozendict[_CoreCandidate, frozendict[ReferenceName, ShapeDtypePytree]],
    PlannedInputLiveness[_InputDispatch, ValueArtifactAddress],
    frozendict[_CoreCandidate, tuple[ResolvedDonation, ...]],
    frozendict[_CoreTriple, _ProgramExecutionMetadata],
    _LazyCandidateFrontier,
]:
    """Materialize once, then bind the top-ranked width candidate of every core.

    Programs are visited so every producer of an internal output is materialized
    before the consumers that read it, and each consumer is lowered against the
    producer's abstract output rather than a stand-in.

    Only the top-ranked candidate of each core is *bound* here. The planner
    accepts the first candidate of the ranked frontier that admission lets it
    keep, so every narrower candidate is waste on a core whose widest one fits.
    The returned `_LazyCandidateFrontier` binds candidate `k + 1` of a core once
    the compilation waves have seen candidate `k` refused, from the same
    materialized program, the same declaration order and the same width
    frontier, so both the candidates offered to admission and the order they are
    offered in are the ones the whole-frontier binding produced.

    A core some consumer reads is traced here at its top-ranked candidate only,
    with everything it is lowered with — its dynamic arguments, the templates of
    the internal inputs it reads itself, and its planner-owned static widths —
    and its consumers are lowered against that record. Every later candidate is
    traced when a refusal or a width search binds it and must publish the same
    subtree per label, so invariance is proven for every candidate that is bound
    rather than traced over the whole ranked frontier: a frontier is a Cartesian
    product of per-axis ladders, and tracing all of it in every period dominated
    a budgeted solve.

    Each candidate's lowering key opens with the program's durable identity —
    the model, the regime, the core, and both groupings of its period — so a
    key says what the program computes rather than which object computes it.

    Reuse marks are applied once every core has published its plan, because a
    transfer shared by two source cores is only visible across the whole set. The
    census ranges over cores, not over widths, so it is complete here and every
    later candidate is marked against it. The keys are computed over the marked
    programs, and the mark is outside every specialization key, so it moves none
    of them.

    The ledger is built from one representative per triple — the top-ranked
    candidate, whose declared reads and transfer plan no width changes — the
    donation set of every candidate is decided against it, and only then are the
    keys computed, so a key names everything the executable is lowered with.

    The structural part — materialized abstract programs, read plans, layouts,
    ranked frontiers and the top-ranked candidates — is an immutable
    `_StructuralBlueprint`. With `structural_blueprints`, a blueprint resolved
    for the same structural key (see `_structural_key`) is bound instead of
    resolving every program again. The liveness ledger, the donation decisions,
    the lowering keys and the candidate frontier are built from the blueprint
    for every call, and admission runs afterwards on the current inventory.
    """
    key = (
        None
        if structural_blueprints is None
        or base_state_action_spaces is None
        or solve_parameter_views
        else _structural_key(
            all_programs=all_programs,
            program_fingerprint=program_fingerprint,
            flat_params=flat_params,
            ages=ages,
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=next_regime_to_continuation,
            next_edge_to_V_arr=next_edge_to_V_arr,
            base_state_action_spaces=base_state_action_spaces,
            execution=execution_widths,
            budgeted=budget_bytes is not None,
            enable_jit=enable_jit,
        )
    )
    build = functools.partial(
        _build_structural_blueprint,
        all_programs=all_programs,
        regimes=regimes,
        flat_params=flat_params,
        solve_parameter_views=solve_parameter_views,
        ages=ages,
        next_regime_to_V_arr=next_regime_to_V_arr,
        next_regime_to_continuation=next_regime_to_continuation,
        next_edge_to_V_arr=next_edge_to_V_arr,
        budget_bytes=budget_bytes,
        execution_widths=execution_widths,
        continuous_sharded_state=continuous_sharded_state,
        process_grid_resolver=process_grid_resolver,
    )
    if key is None or structural_blueprints is None:
        outcome, blueprint = "uncached", build()
    else:
        accept = functools.partial(_holds_programs, all_programs=all_programs)
        stored = structural_blueprints.get(key)
        outcome = "hit" if stored is not None and accept(blueprint=stored) else "miss"
        blueprint = structural_blueprints.get_or_build(
            key=key, build=build, accept=lambda stored: accept(blueprint=stored)
        )
    if logger is not None and structural_blueprints is not None:
        logger.debug(
            "structural blueprint: %s (entries=%d)",
            outcome,
            len(structural_blueprints),
        )
    return _bind_structural_blueprint(
        blueprint=blueprint,
        regimes=regimes,
        program_fingerprint=program_fingerprint,
        enable_jit=enable_jit,
        donate_buffers=donate_buffers,
        persistable_artifact_refs=persistable_artifact_refs,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _StructuralBlueprint:
    """The immutable, abstract recipe every program of one solve schema resolves to.

    Every tree it holds is abstract: argument and template leaves are shape
    descriptors carrying their required layout. It holds no concrete array, no
    liveness ledger, no donation decision and no frontier cursor, so binding it
    to a later solve of the same structural key reads nothing that solve has to
    supply afresh.
    """

    order: tuple[_CoreTriple, ...]
    programs: frozendict[_CoreTriple, CoreProgram]
    """The declarations the recipe was resolved from, by their address.

    Holding them keeps their ids valid for `_structural_key`, which names
    programs by id; every hit checks that each is the very object at its key.
    """
    layouts: frozendict[_CoreTriple, ResolvedOutputLayout]
    resolved_programs: frozendict[_CoreCandidate, ResolvedCoreProgram]
    """The marked top-ranked candidate of every core, in producer order."""
    internal_templates: frozendict[
        _CoreCandidate, frozendict[ReferenceName, ShapeDtypePytree]
    ]
    frontiers: frozendict[_CoreTriple, _CoreFrontier]
    frontier_lengths: frozendict[_CoreTriple, int]
    transfer_consumers: frozendict[_ConsumerKey, frozenset[_CoreTriple]]
    representative_metadata: frozendict[_CoreTriple, _ProgramExecutionMetadata]


def _build_structural_blueprint(
    *,
    all_programs: frozendict[_CoreTriple, CoreProgram],
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    solve_parameter_views: frozendict[RegimeName, FlatParams] = frozendict({}),
    ages: TimeAxis,
    next_regime_to_V_arr: frozendict[RegimeName, ValueTemplate],
    next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload],
    next_edge_to_V_arr: frozendict[_EdgeKey, ValueTemplate],
    budget_bytes: int | None,
    execution_widths: ResolvedExecution,
    continuous_sharded_state: StateName | None,
    process_grid_resolver: ProcessGridResolver | None,
) -> _StructuralBlueprint:
    """Materialize every program once and bind its top-ranked width candidate.

    Programs are visited so every producer of an internal output is materialized
    before the consumers that read it. Each program is materialized against the
    current inputs and immediately replaced by its abstract form, so the
    blueprint retains shapes, dtypes, weak typing and layouts, never values.
    """
    layouts: dict[_CoreTriple, ResolvedOutputLayout] = {}
    resolved_programs: dict[_CoreCandidate, ResolvedCoreProgram] = {}
    internal_templates: dict[
        _CoreCandidate, frozendict[ReferenceName, ShapeDtypePytree]
    ] = {}
    # The frontier of a core with one candidate is exhausted by the binding
    # below, so nothing is kept for it; only a budgeted frontier retains what a
    # later candidate is bound from.
    frontiers: dict[_CoreTriple, _CoreFrontier] = {}
    frontier_lengths: dict[_CoreTriple, int] = {}
    # A producer's records are kept only while its own graph is being resolved,
    # and only when some consumer of that graph names it, so no argument tree is
    # held across the whole solve. Each record adds one abstract-shape tree.
    producers: dict[str, ResolvedProducer] = {}
    consumed_names: frozenset[str] = frozenset()
    current_cell: tuple[RegimeName, int] | None = None
    value_axis_names = _value_axis_names(regimes=regimes)
    ordered_programs = _programs_in_producer_order(
        all_programs=all_programs, regimes=regimes
    )
    # The programs of one invariant family differ only by their code, so a
    # regime-period builds its state space once and a family ranks its widths
    # once, for this solve's parameters.
    family_width_candidates: dict[
        tuple[RegimeName, int, str], tuple[frozendict[str, int], ...]
    ] = {}
    for triple in ordered_programs:
        regime_name, period, core_key = triple
        declaration = all_programs[triple]
        regime = regimes[regime_name]
        if (regime_name, period) != current_cell:
            current_cell = (regime_name, period)
            producers = {}
            consumed_names = _consumed_producer_names(
                all_programs=all_programs, regime_name=regime_name, period=period
            )
            state_action_space = regime.solution.state_action_space(
                regime_params=regime_kernel_params(
                    flat_params=flat_params, regime_name=regime_name
                ),
                process_grid_resolver=process_grid_resolver,
            )
        binding = declaration.invariant_binding
        edge_kwargs = _edge_kwargs(
            regime=regime,
            regime_name=regime_name,
            next_edge_to_V_arr=next_edge_to_V_arr,
        )
        context = SolveBuildContext(
            state_action_space=(
                state_action_space
                if binding is None
                else block_state_action_space(space=state_action_space, binding=binding)
            ),
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=_continuation_templates_for_period(
                regimes=regimes,
                templates=next_regime_to_continuation,
                period=period + 1,
            ),
            flat_params=solve_parameter_views.get(regime_name, flat_params),
            period=period,
            ages=ages,
            edge_regime_to_V_arr=edge_kwargs.get("edge_regime_to_V_arr"),
        )
        materialized = materialize_core_program(program=declaration, context=context)
        templates = internal_input_templates(
            program=materialized, producers=frozendict(producers)
        )
        materialized, transfer_plan = _prepare_abstract_program(
            program=materialized,
            source_value_template=next_regime_to_V_arr[regime_name],
            source=triple,
            require_full_next_value=_continuous_value_replica_required(
                regime=regime, state_name=continuous_sharded_state
            ),
            moving_axes=_moving_sharded_axes(regime=regime),
            value_axis_names=value_axis_names,
        )
        family = None if binding is None else (regime_name, period, binding.family)
        width_candidates = (
            None if family is None else family_width_candidates.get(family)
        )
        if width_candidates is None:
            width_candidates = workspace_width_candidates(
                axes=materialized.requirements.axes,
                fixed_widths=execution_widths.widths_for(regime_name=regime_name),
                width_ceilings=execution_widths.ceilings_for(regime_name=regime_name),
                covered_axes=execution_widths.covered_axes,
                budget_bytes=budget_bytes,
            )
            if family is not None:
                family_width_candidates[family] = width_candidates
        state_order = state_action_space.state_names
        consumed = core_key in consumed_names
        # A consumer is lowered against the producer's top-ranked subtree, so a
        # later candidate whose published shape, dtype or weak typing follows the
        # width is refused when it is bound (`_check_against_top_record`).
        eager = resolve_core_program_candidates(
            program=materialized,
            tile_widths=width_candidates[:1],
            input_transfer_plan=transfer_plan,
            abstract_inputs=True,
        )
        resolved = eager[0]
        top_record = (
            resolve_producer(program=resolved, templates=templates)
            if consumed
            else None
        )
        # A core whose cell axis may be halved after compilation keeps its
        # frontier even at one ranked width, so the narrower width can be bound.
        if len(width_candidates) > 1 or (
            execution_widths.halve_on_materialised_gather
            and _halvable_axis(
                axes=materialized.requirements.axes,
                fixed_widths=execution_widths.widths_for(regime_name=regime_name),
            )
            is not None
        ):
            frontiers[triple] = _CoreFrontier(
                program=materialized,
                transfer_plan=transfer_plan,
                templates=templates,
                widths=width_candidates,
                top_record=top_record,
            )
        layouts[triple] = resolve_output_layout(
            core_key=core_key,
            value_template=(
                next_regime_to_V_arr[regime_name]
                if binding is None
                else block_value_template(
                    template=next_regime_to_V_arr[regime_name],
                    axis=state_order.index(binding.state_name),
                )
            ),
            state_order=state_order,
            output_roles=resolved.output_roles,
        )
        candidate = (triple, resolved.tile_widths)
        resolved_programs[candidate] = resolved
        internal_templates[candidate] = templates
        frontier_lengths[triple] = len(width_candidates)
        if top_record is not None:
            producers[core_key] = top_record
    transfer_consumers = _transfer_consumer_counts(
        resolved_programs=frozendict(resolved_programs)
    )
    resolved_programs.update(
        _apply_transfer_marks(
            programs=frozendict(resolved_programs), consumers=transfer_consumers
        )
    )
    # Only the widest candidate has been bound for each core at this point.
    representatives = frozendict(
        {candidate[0]: resolved for candidate, resolved in resolved_programs.items()}
    )
    # One derivation per program group, handed to both the liveness ledger and
    # the resident-bytes walk, so the two read the same declaration facts.
    return _StructuralBlueprint(
        order=ordered_programs,
        programs=all_programs,
        layouts=frozendict(layouts),
        resolved_programs=frozendict(resolved_programs),
        internal_templates=frozendict(internal_templates),
        frontiers=frozendict(frontiers),
        frontier_lengths=frozendict(frontier_lengths),
        transfer_consumers=transfer_consumers,
        representative_metadata=_execution_metadata(programs=representatives),
    )


def _holds_programs(
    *,
    blueprint: _StructuralBlueprint,
    all_programs: frozendict[_CoreTriple, CoreProgram],
) -> bool:
    """Return whether `blueprint` was resolved from exactly these program objects."""
    return blueprint.programs.keys() == all_programs.keys() and all(
        blueprint.programs[triple] is program
        for triple, program in all_programs.items()
    )


def _bind_structural_blueprint(
    *,
    blueprint: _StructuralBlueprint,
    regimes: frozendict[RegimeName, Regime],
    program_fingerprint: str,
    enable_jit: bool,
    donate_buffers: bool,
    persistable_artifact_refs: frozenset[ArtifactRef],
) -> tuple[
    frozendict[_CoreTriple, ResolvedOutputLayout],
    frozendict[_CoreCandidate, Hashable],
    frozendict[_CoreCandidate, ResolvedCoreProgram],
    frozendict[_CoreCandidate, frozendict[ReferenceName, ShapeDtypePytree]],
    PlannedInputLiveness[_InputDispatch, ValueArtifactAddress],
    frozendict[_CoreCandidate, tuple[ResolvedDonation, ...]],
    frozendict[_CoreTriple, _ProgramExecutionMetadata],
    _LazyCandidateFrontier,
]:
    """Build one call's ledger, donations, lowering keys and frontier.

    The frontier starts from the blueprint's top-ranked candidate of every core,
    with its donation-free variant's key where it donates, and binds narrower
    candidates as refusals ask for them; the blueprint is left untouched for the
    next call.
    """
    layouts = blueprint.layouts
    resolved_programs = blueprint.resolved_programs
    internal_templates = blueprint.internal_templates
    representatives = frozendict(
        {candidate[0]: resolved for candidate, resolved in resolved_programs.items()}
    )
    representative_metadata = blueprint.representative_metadata
    input_liveness = _build_planned_input_liveness(
        regimes=regimes,
        program_metadata=representative_metadata,
        persistable_artifact_refs=persistable_artifact_refs,
    )
    n_steps = _model_n_steps(regimes=regimes)
    nominations, readers_by_dispatch, donations = _resolve_candidate_donations(
        resolved_programs=resolved_programs,
        representatives=representatives,
        input_liveness=input_liveness,
        n_steps=n_steps,
        enable_jit=enable_jit,
        donate_buffers=donate_buffers,
    )
    argument_keys = frozendict(
        {
            candidate[0]: _abstract_arguments_key(
                arguments=frozendict(
                    {**resolved.arguments, **internal_templates[candidate]}
                )
            )
            for candidate, resolved in resolved_programs.items()
        }
    )
    lowering_keys = _lowering_keys(
        resolved_programs=resolved_programs,
        internal_templates=internal_templates,
        layouts=layouts,
        donations=donations,
        regimes=regimes,
        program_fingerprint=program_fingerprint,
        argument_keys=argument_keys,
    )
    fallback_programs = frozendict(
        {
            candidate: resolved_programs[candidate]
            for candidate, decisions in donations.items()
            if _donated_arguments(donations=decisions)
        }
    )
    fallback_keys = _lowering_keys(
        resolved_programs=fallback_programs,
        internal_templates=internal_templates,
        layouts=layouts,
        donations=frozendict(dict.fromkeys(fallback_programs, ())),
        regimes=regimes,
        program_fingerprint=program_fingerprint,
        argument_keys=argument_keys,
    )
    frontier = _LazyCandidateFrontier(
        order=blueprint.order,
        frontiers=blueprint.frontiers,
        frontier_lengths=blueprint.frontier_lengths,
        layouts=layouts,
        argument_keys=argument_keys,
        transfer_consumers=blueprint.transfer_consumers,
        readers_by_dispatch=readers_by_dispatch,
        input_liveness=input_liveness,
        regimes=regimes,
        program_fingerprint=program_fingerprint,
        n_steps=n_steps,
        enable_jit=enable_jit,
        donate_buffers=donate_buffers,
        bound_records=frozendict(
            {
                candidate[0]: (
                    _BoundCandidate(
                        candidate=candidate,
                        resolved=resolved,
                        internal_template=internal_templates[candidate],
                        nominations=nominations[candidate],
                        donations=donations[candidate],
                        lowering_key=lowering_keys[candidate],
                        fallback_key=fallback_keys.get(candidate),
                    ),
                )
                for candidate, resolved in resolved_programs.items()
            }
        ),
        callables_by_key=_callables_by_key(
            lowering_keys=lowering_keys, resolved_programs=resolved_programs
        ),
    )
    return (
        layouts,
        lowering_keys,
        resolved_programs,
        internal_templates,
        input_liveness,
        donations,
        representative_metadata,
        frontier,
    )


# Budget facts admission reads; the recipe reads only whether a budget applies.
_ADMISSION_ONLY_EXECUTION_FIELDS = frozenset(
    {"device_memory_bytes", "requested_device_memory_bytes", "device_pool_limit_bytes"}
)


def _structural_key(
    *,
    all_programs: frozendict[_CoreTriple, CoreProgram],
    program_fingerprint: str,
    flat_params: FlatParams,
    ages: TimeAxis,
    next_regime_to_V_arr: frozendict[RegimeName, ValueTemplate],
    next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload],
    next_edge_to_V_arr: frozendict[_EdgeKey, ValueTemplate],
    base_state_action_spaces: frozendict[RegimeName, StateActionSpace],
    execution: ResolvedExecution,
    budgeted: bool,
    enable_jit: bool,
) -> Hashable | None:
    """Return the key a solve's structural blueprint is stored under, if certified.

    Only built-in GridSearch programs are certified: their argument builder
    reads the state-action space, the value templates, the parameters, the
    period and the age grid, and nothing else, so its abstract output follows
    from the abstract schema of those inputs. A graph holding any other builder
    returns `None` and is resolved afresh on every call.

    The key opens with the sealed model identity and the exact declarations of
    the selected programs, then the abstract schema of every input the builder
    reads — tree structure, shape, canonical dtype, weak typing, commitment and
    sharding — the execution policy except the budget value, whether a budget
    applies, JIT and the precision mode. Parameter values never enter: a value
    that fixes a support, a shape or a compile-closed grid is already part of
    the sealed identity or of the state-action space schema.
    """
    if not all(
        type(program.argument_builder) is _GridSearchArgumentBuilder
        for program in all_programs.values()
    ):
        return None
    try:
        return (
            ("pylcm-structural-blueprint", 1),
            program_fingerprint,
            frozendict(
                {triple: id(program) for triple, program in all_programs.items()}
            ),
            abstract_schema(flat_params),
            abstract_schema(ages.values),
            abstract_schema(next_regime_to_V_arr),
            abstract_schema(next_regime_to_continuation),
            abstract_schema(next_edge_to_V_arr),
            abstract_schema(
                frozendict(
                    {
                        name: (
                            space.states,
                            space.discrete_actions,
                            space.continuous_actions,
                        )
                        for name, space in base_state_action_spaces.items()
                    }
                )
            ),
            _execution_policy_key(
                execution=execution, omitted=_ADMISSION_ONLY_EXECUTION_FIELDS
            ),
            budgeted,
            enable_jit,
            bool(jax.config.jax_enable_x64),
        )
    except UncacheableSchemaError:
        return None


def _execution_policy_key(
    *, execution: ResolvedExecution, omitted: frozenset[str] = frozenset()
) -> Hashable:
    """Render the execution facts a plan reads, without the `omitted` fields.

    Where values are kept shapes the plan; which directory holds them does not.
    """
    return frozen_policy(
        frozendict(
            {
                field.name: (
                    execution.value_storage_kind
                    if field.name == "value_storage"
                    else getattr(execution, field.name)
                )
                for field in dataclasses.fields(execution)
                if field.name not in omitted
            }
        )
    )


def _value_axis_names(
    *, regimes: frozendict[RegimeName, Regime]
) -> frozendict[RegimeName, tuple[StateName, ...]]:
    """Name the axes of every regime's stored value, in stored order.

    The last axis holds the members. Its name starts with an underscore, which no
    state name may, so a state named `member` stays distinct from it.
    """
    return frozendict(
        {
            name: (*regime.solution.state_names, "_member")
            for name, regime in regimes.items()
        }
    )


def _lowering_keys(
    *,
    resolved_programs: frozendict[_CoreCandidate, ResolvedCoreProgram],
    internal_templates: frozendict[
        _CoreCandidate, frozendict[ReferenceName, ShapeDtypePytree]
    ],
    layouts: frozendict[_CoreTriple, ResolvedOutputLayout],
    donations: frozendict[_CoreCandidate, tuple[ResolvedDonation, ...]],
    regimes: frozendict[RegimeName, Regime],
    program_fingerprint: str,
    argument_keys: frozendict[_CoreTriple, Hashable] = frozendict(),
) -> frozendict[_CoreCandidate, Hashable]:
    """Compute every candidate's lowering key, donation set included.

    Width candidates of one core share the exact dynamic arguments assembled before
    their static widths are resolved. Describe that argument tree once per frontier;
    specialization, donation, placement, layout, and compiler choices remain in each
    candidate's key.

    The frontier is bound one candidate at a time, so the caller may hand over the
    descriptions its cores already published. A width candidate bound after a
    refusal then reuses its core's description instead of assembling a second one.
    """
    keys: dict[_CoreCandidate, Hashable] = {}
    described = dict(argument_keys)
    for candidate, resolved in resolved_programs.items():
        triple = candidate[0]
        regime_name, period, core_key = triple
        regime = regimes[regime_name]
        if triple not in described:
            described[triple] = _abstract_arguments_key(
                arguments=frozendict(
                    {**resolved.arguments, **internal_templates[candidate]}
                )
            )
        keys[candidate] = (
            _program_identity(
                program_fingerprint=program_fingerprint,
                regime_name=regime_name,
                # Programs of one family differ only by the code they are bound
                # to, which is an operand, so they share one executable.
                core_name=(
                    core_key
                    if resolved.invariant_binding is None
                    else resolved.invariant_binding.family
                ),
                period_signature=regime.solution.period_signatures[period],
                solver_group_key=regime.solution.solver_period_group_keys.get(period),
            ),
            described[triple],
            resolved.specialization_key,
            _output_roles_key(output_roles=resolved.output_roles),
            layouts[triple].compilation_key,
            _donated_arguments(donations=donations[candidate]),
            regime.solution.submesh_device_ids,
            resolved.compiler_options,
            _trace_settings_key(),
        )
    return frozendict(keys)


def _fail_if_a_unit_donates_one_artifact_twice(
    *, donations: frozendict[_CoreCandidate, tuple[ResolvedDonation, ...]]
) -> None:
    """Refuse a plan in which two programs of one unit donate one artifact.

    A donated buffer is handed to its executable once, so the second program
    naming it would receive what the first gave away. The donation set is
    plan-time data, so the refusal names the artifact before any candidate is
    lowered; the dispatch loop asks the same question again over the programs
    it is about to call.

    Width candidates of one core are alternatives, not two donors, so the
    programs of a unit are counted by core name.

    Args:
        donations: Mapping of width candidate to that candidate's resolved
            donations.

    Raises:
        ExecutionPlanningError: Two cores of one regime and period donate one
            artifact.

    """
    donors: dict[tuple[RegimeName, int, ValueArtifactAddress], set[str]] = {}
    for (triple, _widths), resolved in donations.items():
        regime_name, period, core_key = triple
        for donation in resolved:
            if not donation.donated:
                continue
            for artifact in donation.artifacts:
                donors.setdefault((regime_name, period, artifact), set()).add(core_key)
    for (regime_name, period, artifact), cores in donors.items():
        if len(cores) > 1:
            msg = (
                f"Dispatch {(period, regime_name)!r} lowers programs "
                f"{sorted(cores)!r} to donate {artifact!r}; one buffer is "
                "handed over once."
            )
            raise ExecutionPlanningError(msg)


def _donated_arguments(*, donations: tuple[ResolvedDonation, ...]) -> tuple[str, ...]:
    """Return the argument names one candidate's executable donates."""
    return tuple(donation.argument for donation in donations if donation.donated)


def _transfer_consumer_counts(
    *, resolved_programs: frozendict[_CoreCandidate, ResolvedCoreProgram]
) -> frozendict[_ConsumerKey, frozenset[_CoreTriple]]:
    """Count, per shareable transfer result, the source cores of a period that read it.

    A core's resolved input transfer plan is the same at every width — the plan is
    resolved once for the materialized program, before any width is bound — and the
    count ranges over triples, so one candidate per triple names the whole census.
    """
    consumers: dict[_ConsumerKey, set[_CoreTriple]] = {}
    for (triple, _widths), resolved in resolved_programs.items():
        for transfer in resolved.input_transfer_plan:
            key = _consumer_key(triple=triple, transfer=transfer)
            consumers.setdefault(key, set()).add(triple)
    return frozendict({key: frozenset(triples) for key, triples in consumers.items()})


def _apply_transfer_marks(
    *,
    programs: frozendict[_CoreCandidate, ResolvedCoreProgram],
    consumers: frozendict[_ConsumerKey, frozenset[_CoreTriple]],
) -> frozendict[_CoreCandidate, ResolvedCoreProgram]:
    """Write a census of shared transfer results onto each candidate's plan.

    A transfer is marked when more than one source core of a period reads its
    result: two source cores that read one stored artifact into one required layout
    need one copy between them, so the plan says so and the scheduler makes it once.
    Consumers are counted by core triple, not by width candidate
    (`_transfer_consumer_counts`): two widths of one core are alternatives, not two
    readers. The mark is a scheduling fact and stays out of the specialization key,
    so every lowering key is the key the unmarked program had. A program whose
    transfers already carry the marks the count implies is returned unchanged, so
    the single-source case rebuilds nothing.
    """
    return frozendict(
        {
            candidate: _with_transfer_marks(
                triple=candidate[0], resolved=resolved, consumers=consumers
            )
            for candidate, resolved in programs.items()
        }
    )


def _with_transfer_marks(
    *,
    triple: _CoreTriple,
    resolved: ResolvedCoreProgram,
    consumers: frozendict[_ConsumerKey, frozenset[_CoreTriple]],
) -> ResolvedCoreProgram:
    """Return one program with its transfers marked, itself if none changes."""
    plan = tuple(
        transfer
        if reused == transfer.reused_by_several_consumers
        else dataclasses.replace(transfer, reused_by_several_consumers=reused)
        for transfer in resolved.input_transfer_plan
        for reused in (
            len(consumers[_consumer_key(triple=triple, transfer=transfer)]) > 1,
        )
    )
    if all(
        new is old for new, old in zip(plan, resolved.input_transfer_plan, strict=True)
    ):
        return resolved
    return dataclasses.replace(resolved, input_transfer_plan=plan)


def _consumer_key(
    *, triple: _CoreTriple, transfer: ResolvedValueTransfer
) -> _ConsumerKey:
    """Name the one transfer result a period's source cores can share.

    A stored artifact read into one required layout is one copy, whichever core
    of the period asks for it. The source regime and core are deliberately absent:
    they are what the count ranges over.
    """
    return (triple[1], *transfer_result_key(transfer=transfer))


def _consumed_producer_names(
    *,
    all_programs: frozendict[_CoreTriple, CoreProgram],
    regime_name: RegimeName,
    period: int,
) -> frozenset[str]:
    """Return the programs of one regime-period graph whose outputs are consumed."""
    return consumed_producer_names(
        graph=frozendict(
            {
                core_key: program
                for (
                    other_regime,
                    other_period,
                    core_key,
                ), program in all_programs.items()
                if (other_regime, other_period) == (regime_name, period)
            }
        )
    )


def _programs_in_producer_order(
    *,
    all_programs: frozendict[_CoreTriple, CoreProgram],
    regimes: frozendict[RegimeName, Regime],
) -> tuple[_CoreTriple, ...]:
    """Order the program keys so producers precede their consumers.

    Ordering is per regime-period graph, since internal outputs never cross one.
    The kernel's declared program order breaks ties, so a graph without internal
    edges keeps that order.
    """
    cells: dict[tuple[RegimeName, int], dict[str, CoreProgram]] = {}
    for (regime_name, period, core_key), program in all_programs.items():
        cells.setdefault((regime_name, period), {})[core_key] = program
    ordered: list[_CoreTriple] = []
    for regime_name, period in by_position(
        items=frozenset(cells),
        position=lambda cell: (regimes[cell[0]].regime_id, cell[1]),
    ):
        graph = cells[regime_name, period]
        declared = core_program_order(
            kernel=regimes[regime_name].solution.period_kernels[period]
        )
        keys = topological_program_order(
            graph=frozendict(graph),
            order=tuple(name for name in declared if name in graph),
        )
        ordered.extend((regime_name, period, key) for key in keys)
    return tuple(ordered)


def _continuous_value_replica_required(
    *, regime: Regime, state_name: StateName | None
) -> bool:
    """Read the construction-validated capability, never infer it from a grid."""
    if state_name is None:
        return False
    if state_name not in regime.solution.sharded_state_names:
        raise ExecutionPlanningError(
            "The validated continuous sharded state is missing from a source regime."
        )
    return True


def _moving_sharded_axes(
    *, regime: Regime
) -> frozendict[RegimeName, frozenset[StateName]]:
    """Per target regime, the sharded states whose law toward it is not fixed.

    A state whose solve-phase law toward the target is the identity keeps its
    code, so the read stays on the reading device's shard. Any other law can
    send a code to another shard's code, so the read needs that axis whole.
    """
    return frozendict(
        {
            target: frozenset(
                name
                for name in regime.solution.sharded_state_names
                if name in plan.outputs
                and not isinstance(
                    plan.outputs[name].physical_resolver, _IdentityTransition
                )
            )
            for target, plan in regime.solution.transition_plans.items()
        }
    )


def _resolve_program_for_execution(
    *,
    program: MaterializedCoreProgram,
    tile_widths: frozendict[str, int],
    source_value_template: ValueTemplate,
    source: _CoreTriple,
    require_full_next_value: bool = False,
    input_transfer_plan: tuple[ResolvedValueTransfer, ...] | None = None,
    abstract_inputs: bool = False,
) -> ResolvedCoreProgram:
    """Resolve the one program contract shared by eager, AOT, and replay."""
    if input_transfer_plan is None:
        input_transfer_plan = (
            _resolve_value_input_transfer_plan(
                program=program,
                source_value_template=source_value_template,
                source=source,
                require_full_next_value=require_full_next_value,
            )
            if program.disposition is CoreExecutionDisposition.PLANNED
            else ()
        )
    return resolve_core_program(
        program=program,
        tile_widths=tile_widths,
        input_transfer_plan=input_transfer_plan,
        abstract_inputs=abstract_inputs,
    )


def _prepare_abstract_program(
    *,
    program: MaterializedCoreProgram,
    source_value_template: ValueTemplate,
    source: _CoreTriple,
    require_full_next_value: bool = False,
    moving_axes: frozendict[RegimeName, frozenset[StateName]] = frozendict({}),
    value_axis_names: frozendict[RegimeName, tuple[StateName, ...]] = frozendict({}),
) -> tuple[MaterializedCoreProgram, tuple[ResolvedValueTransfer, ...]]:
    """Resolve one core's exact read destinations before enumerating widths.

    The reads are resolved as a planned program takes them, so a dense program
    one of whose reads moves its value is planned with them; one that stays
    dense reads every value where it is stored.
    """
    transfers = _resolve_value_input_transfer_plan(
        program=program,
        source_value_template=source_value_template,
        source=source,
        require_full_next_value=require_full_next_value,
        moving_axes=moving_axes,
        value_axis_names=value_axis_names,
    )
    program = planned_for_moving_reads(
        program=program, transfers=transfers, consumer=source
    )
    if program.disposition is not CoreExecutionDisposition.PLANNED:
        transfers = ()
    views = {
        transfer.source: transfer.view
        for transfer in transfers
        if transfer.view is not None
    }
    if views:
        # A read through a selected view declares the view it is planned with.
        program = dataclasses.replace(
            program,
            requirements=dataclasses.replace(
                program.requirements,
                value_reads=tuple(
                    dataclasses.replace(read, view=views.get(read.source))
                    for read in program.requirements.value_reads
                ),
            ),
        )
    return (
        abstract_program_inputs(
            program=program,
            transfers=transfers,
            execution_sharding=source_value_template.sharding,
            consumer=source,
        ),
        transfers,
    )


def _resolve_value_input_transfer_plan(
    *,
    program: MaterializedCoreProgram,
    source_value_template: ValueTemplate,
    source: _CoreTriple,
    require_full_next_value: bool = False,
    moving_axes: frozendict[RegimeName, frozenset[StateName]] = frozendict({}),
    value_axis_names: frozendict[RegimeName, tuple[StateName, ...]] = frozendict({}),
) -> tuple[ResolvedValueTransfer, ...]:
    """Resolve every declared value read against its source core's placement.

    Absolute artifact and consumer addresses remain on each transfer for dispatch and
    liveness. The specialization key omits absolute periods and source-node
    coordinates, while retaining the argument-tree path, so equivalent period nodes
    can still share a compiled executable without conflating different tree roles.

    A program bound to one code of an invariant state reads every stored regime
    value carrying that state through the selected block of its code, named by
    `value_axis_names`; a value without the state is read whole.

    A read is gathered along the sharded axes `_gathered_axes` names.
    """
    source_execution_sharding = getattr(source_value_template, "sharding", None)
    if not isinstance(source_execution_sharding, jax.sharding.Sharding):
        msg = "A source core's value template must expose a concrete JAX sharding."
        raise TypeError(msg)

    result: list[ResolvedValueTransfer] = []
    for read in program.requirements.value_reads:
        declared_source = (
            read.source.source_regime,
            read.source.source_period,
            read.source.core_key,
        )
        if declared_source != source:
            msg = (
                "A value read's source must match the actual compiled core: "
                f"declared={declared_source!r}, actual={source!r}."
            )
            raise ValueError(msg)
        stored_template = _value_read_argument_leaf(program=program, read=read)
        stored_sharding = getattr(stored_template, "sharding", None)
        kind, source_sharding = _resolve_value_transfer_layout(
            stored_sharding=stored_sharding,
            source_execution_sharding=source_execution_sharding,
            require_full_replica=read.requires_full_replica
            or (
                require_full_next_value
                and read.source.channel is ValueInputChannel.NEXT_REGIME_VALUE
            ),
            gathered_axes=_gathered_axes(
                read=read, stored_sharding=stored_sharding, moving_axes=moving_axes
            ),
            target_regime=read.target.regime,
            source_regime=read.source.source_regime,
        )
        block = _bound_block_view(
            program=program,
            read=read,
            stored_template=stored_template,
            source_sharding=source_sharding,
            value_axis_names=value_axis_names,
        )
        view = None if block is None else block[0]
        if block is not None:
            view, selected_sharding = block
            source_sharding = view.required_sharding
            kind = classify_value_transfer(
                stored_sharding=selected_sharding, required_sharding=source_sharding
            )
        result.append(
            resolve_value_transfer(
                target=read.target,
                source=read.source,
                kind=kind,
                stored_template=stored_template,
                source_sharding=source_sharding,
                view=view,
            )
        )
    return tuple(result)


def _bound_block_view(
    *,
    program: MaterializedCoreProgram,
    read: ValueRead,
    stored_template: StoredValueTemplate,
    source_sharding: jax.sharding.Sharding,
    value_axis_names: frozendict[RegimeName, tuple[StateName, ...]],
) -> tuple[ValueViewDescriptor, jax.sharding.Sharding] | None:
    """Return the selected view a bound program reads one stored value through.

    The view comes with the layout its selected block is born on. `None` when
    the program is unbound or the value does not carry the bound state. A value
    stored on the reading mesh keeps its stored partitioning of the remaining
    axes; one moved onto that mesh arrives on `source_sharding`.
    """
    binding = program.invariant_binding
    if binding is None or read.target.kind is not ValueArtifactKind.REGIME_VALUE:
        return None
    axis_names = value_axis_names.get(read.target.regime, ())
    if binding.state_name not in axis_names:
        return None
    stored_sharding = stored_template.sharding
    selected_sharding = block_layout(
        layout=stored_sharding,
        axis=axis_names.index(binding.state_name),
        ndim=len(axis_names),
    )
    view = selected_block_view(
        artifact=read.target,
        binding=binding,
        stored_axis_names=axis_names,
        stored_template=stored_template,
        required_sharding=(
            selected_sharding if source_sharding == stored_sharding else source_sharding
        ),
    )
    return view, selected_sharding


def _resolve_value_transfer_layout(
    *,
    stored_sharding: jax.sharding.Sharding | None,
    source_execution_sharding: jax.sharding.Sharding,
    require_full_replica: bool = False,
    gathered_axes: frozenset[StateName] = frozenset(),
    target_regime: RegimeName | None = None,
    source_regime: RegimeName | None = None,
) -> tuple[ValueTransferKind, jax.sharding.Sharding]:
    """Choose the required value layout and name the operator that reaches it.

    Args:
        stored_sharding: Concrete layout the target regime's value is stored on.
        source_execution_sharding: Concrete layout the reading core runs on.
        require_full_replica: Whether each device on the source mesh consumes
            the complete requested value.
        gathered_axes: Mesh axes, named after sharded states, a read on the
            stored mesh needs whole because the state's law can change its code.
        target_regime: Regime owning the stored value, named in a refusal.
        source_regime: Regime whose core reads it, named in a refusal.

    Returns:
        Tuple of the operator and the layout the read is delivered on.

    Raises:
        ExecutionPlanningError: No single operator serves the two layouts.

    """
    if not isinstance(stored_sharding, jax.sharding.Sharding):
        msg = "A stored target value must expose a concrete JAX sharding."
        raise TypeError(msg)

    if require_full_replica:
        # Interpolation and replicated queries can read remote shards. Declare
        # the replica before lowering so admission charges it outside the core.
        source_sharding = (
            jax.NamedSharding(
                mesh=source_execution_sharding.mesh,
                spec=jax.P(),
                memory_kind=source_execution_sharding.memory_kind,
            )
            if isinstance(source_execution_sharding, jax.NamedSharding)
            else source_execution_sharding
        )
    elif stored_sharding == source_execution_sharding or (
        isinstance(stored_sharding, jax.NamedSharding)
        and isinstance(source_execution_sharding, jax.NamedSharding)
        and stored_sharding.mesh == source_execution_sharding.mesh
    ):
        # A value already resident on the source mesh remains in its stored
        # representation, except along an axis whose state can change its code:
        # that axis is gathered, so the plan names the collective and admission
        # charges it. Its rank-specific partition spec need not equal the source
        # core's own output spec.
        source_sharding = (
            jax.NamedSharding(
                mesh=stored_sharding.mesh,
                spec=jax.P(
                    *(
                        _without_axes(entry=entry, axes=gathered_axes)
                        for entry in stored_sharding.spec
                    )
                ),
                memory_kind=stored_sharding.memory_kind,
            )
            if isinstance(stored_sharding, jax.NamedSharding)
            and gathered_axes & frozenset(stored_sharding.mesh.axis_names)
            else stored_sharding
        )
    elif isinstance(source_execution_sharding, jax.NamedSharding):
        # A value stored anywhere but the source core's own mesh — on one device,
        # or on the mesh of a regime that retains a different sharded state — is
        # moved onto that mesh as a replicated input. The source core's output
        # spec names that core's own axes and rank, neither of which a value read
        # from elsewhere shares, so reusing it would give the value the wrong axis
        # interpretation or no representable one at all.
        #
        # A partitioned delivery would be cheaper, and is refused rather than
        # chosen, even where the reading mesh happens to carry an axis of the
        # stored value's own name and extent. Splitting the value over that axis
        # is valid only for a read each device can answer from its own slice, and
        # a value read is not such a read: a state transition puts probability on
        # every category of the axis and interpolation spans the whole continuous
        # line, so each device consumes the complete value. Partitioning it would
        # move the missing pieces inside compiled work, as a collective the plan
        # does not name and admission never charged.
        source_sharding = jax.NamedSharding(
            mesh=source_execution_sharding.mesh,
            spec=jax.P(),
            memory_kind=source_execution_sharding.memory_kind,
        )
    else:
        # A source core running on one device collects the whole value there.
        source_sharding = source_execution_sharding

    try:
        kind = classify_value_transfer(
            stored_sharding=stored_sharding,
            required_sharding=source_sharding,
        )
    except ExecutionPlanningError as refusal:
        raise _unsupported_value_route(
            target_regime=target_regime,
            source_regime=source_regime,
            stored_sharding=stored_sharding,
            source_sharding=source_sharding,
            reason=str(refusal),
        ) from refusal
    return kind, source_sharding


def _gathered_axes(
    *,
    read: ValueRead,
    stored_sharding: jax.sharding.Sharding | None,
    moving_axes: frozendict[RegimeName, frozenset[StateName]],
) -> frozenset[StateName]:
    """Name the sharded axes a read needs whole on the stored mesh.

    A next-period value or continuation leaf is read through the law toward
    the regime it belongs to, and a gated continuation through the law toward
    its edge target: an axis whose law there is not fixed is gathered. An edge
    reference is read at coordinates a user projection computes, which no
    declaration proves local, so every axis of its mesh is gathered. A
    same-period value and a replay artifact are read where they are stored.
    """
    channel = read.source.channel
    if channel is ValueInputChannel.EDGE_REFERENCE_VALUE:
        return (
            frozenset(stored_sharding.mesh.axis_names)
            if isinstance(stored_sharding, jax.NamedSharding)
            else frozenset()
        )
    if channel not in (
        ValueInputChannel.NEXT_REGIME_VALUE,
        ValueInputChannel.CONTINUATION_LEAF,
    ):
        return frozenset()
    target = (
        read.target.target_regime
        if read.target.kind is ValueArtifactKind.GATED_CONTINUATION
        else read.target.regime
    )
    if target is None:
        msg = f"The gated continuation {read.target!r} names no edge target."
        raise ExecutionPlanningError(msg)
    return moving_axes.get(target, frozenset())


def _without_axes(
    *, entry: str | tuple[str, ...] | None, axes: frozenset[StateName]
) -> str | tuple[str, ...] | None:
    """Drop `axes` from one partition-spec entry; an emptied entry replicates."""
    if entry is None:
        return None
    if isinstance(entry, str):
        return None if entry in axes else entry
    kept = tuple(axis for axis in entry if axis not in axes)
    return kept or None


def _unsupported_value_route(
    *,
    target_regime: RegimeName | None,
    source_regime: RegimeName | None,
    stored_sharding: jax.sharding.Sharding,
    source_sharding: jax.sharding.Sharding,
    reason: str,
) -> ExecutionPlanningError:
    """Name both regimes and their device axes on a route no operator serves."""
    target = (
        "the stored value" if target_regime is None else f"regime {target_regime!r}"
    )
    source = (
        "the reading core" if source_regime is None else f"regime {source_regime!r}"
    )
    return ExecutionPlanningError(
        f"{source} cannot read the value of {target}: "
        f"{target} is {_device_axis_description(sharding=stored_sharding)}, "
        f"{source} is {_device_axis_description(sharding=source_sharding)}, and "
        f"no planned transfer serves that pair. {reason}"
    )


def _device_axis_description(*, sharding: jax.sharding.Sharding) -> str:
    """Describe one endpoint by the device axes it holds and the devices it spans."""
    device_ids = sorted(device.id for device in sharding.device_set)
    if isinstance(sharding, jax.NamedSharding):
        axes = ", ".join(
            f"{name}={size}"
            for name, size in zip(
                sharding.mesh.axis_names, sharding.mesh.devices.shape, strict=True
            )
        )
        return f"sharded over ({axes}) on devices {device_ids}"
    return f"held on devices {device_ids} with no named axis"


def _program_identity(
    *,
    program_fingerprint: str,
    regime_name: RegimeName,
    core_name: str,
    period_signature: Hashable,
    solver_group_key: Hashable,
) -> Hashable:
    """Return what a program computes, independent of which object computes it.

    Five components, each durable across model constructions:

    - `program_fingerprint` — the model the program belongs to, digested
      without solve-time parameter values, since those are traced inputs;
    - `regime_name` and `core_name` — which named core of which regime it is;
    - `period_signature` — the engine's groupings of the period it serves
      (`SolutionPhase.period_signatures`);
    - `solver_group_key` — the solver's own grouping of that period
      (`SolutionPhase.solver_period_group_keys`), `None` where the solver does
      not group.

    The engine's groupings and the solver's are independent: neither implies
    the other, so both belong here.

    Args:
        program_fingerprint: Parameter-free digest of the model being solved.
        regime_name: Name of the regime whose core this is.
        core_name: The core's name within that regime's period graph.
        period_signature: The engine's signature for the core's period.
        solver_group_key: The solver's group key for the core's period.

    Returns:
        The hashable identity.

    """
    return (
        "program",
        program_fingerprint,
        regime_name,
        core_name,
        period_signature,
        solver_group_key,
    )


def _lowering_key(
    *,
    program_identity: Hashable,
    layout_key: Hashable,
    arguments: frozendict[ReferenceName, ArgumentTree] | None = None,
    specialization_key: Hashable | None = None,
    output_roles: OutputRoleTree = None,
    donated_arguments: tuple[str, ...] = (),
    placement_key: Hashable | None = None,
    compiler_options: tuple[tuple[str, int], ...] = (),
) -> Hashable:
    """Identify a program's tree, specialization, layout, donations and devices.

    The trace settings that change what a traced program computes are part of the
    identity, so a program traced under different settings is a different
    executable.
    """
    return (
        program_identity,
        (None if arguments is None else _abstract_arguments_key(arguments=arguments)),
        specialization_key,
        _output_roles_key(output_roles=output_roles),
        layout_key,
        donated_arguments,
        placement_key,
        compiler_options,
        _trace_settings_key(),
    )


def _trace_settings_key() -> Hashable:
    """Return JAX's effective trace context, which a traced program depends on.

    It is the context JAX keys its own trace caches on. It changes with, among
    others:
    - `jax_enable_x64`, the default integer and float widths;
    - `jax_numpy_dtype_promotion`, which decides whether a mixed-type operation
      traces at all;
    - `jax_default_matmul_precision`, the contraction precision;
    - the ambient mesh set by `jax.set_mesh`.

    The context holds JAX's interned axis environment as an object whose repr
    is its address, so it is spelled by its contents: a key then reads the same
    in every process that traces under the same context.
    """
    return (
        "trace_context",
        tuple(_spelled_trace_value(value) for value in jax_config.trace_context()),
    )


def _spelled_trace_value(value: Hashable) -> Hashable:
    """Replace an axis environment by the axis names and sizes it binds."""
    if not isinstance(value, jax_core.AxisEnv):
        return value
    return (
        "axis_env",
        tuple(sorted(value.axis_sizes.items(), key=repr)),  # noqa: MOR002 - serialized mesh identity includes each named axis
        tuple(sorted(value.spmd_axis_names, key=repr)),
        tuple(sorted(value.explicit_mesh_axis_names, key=repr)),
    )


def _abstract_arguments_key(
    *,
    arguments: frozendict[str, ArgumentTree],
) -> Hashable:
    """Describe dynamic kwargs by pytree and abstract leaf metadata, by name."""
    return frozendict(
        {name: _abstract_value_key(value=value) for name, value in arguments.items()}
    )


def _abstract_value_key(*, value: FootprintTree) -> Hashable:
    """Describe one dynamic argument without retaining its concrete value."""
    tree = jax.tree.structure(value)
    leaves = jax.tree.leaves(value)
    return (
        _hashable_metadata(tree),
        tuple(_abstract_leaf_key(leaf=leaf) for leaf in leaves),
    )


def _abstract_leaf_key(*, leaf: _ArgumentLeaf) -> Hashable:
    """Return the tracing-relevant metadata for one dynamic leaf."""
    raw_shape = getattr(leaf, "shape", None)
    shape = (
        None if raw_shape is None else tuple(int(dimension) for dimension in raw_shape)
    )
    return (
        jax.Array
        if isinstance(leaf, (jax.Array, jax.ShapeDtypeStruct))
        else type(leaf),
        shape,
        _hashable_metadata(getattr(leaf, "dtype", None)),
        getattr(leaf, "weak_type", None),
        _hashable_metadata(getattr(leaf, "sharding", None)),
    )


def _hashable_metadata(value: _KeyMetadata) -> Hashable:
    """Return metadata directly when hashable and a stable spelling otherwise."""
    try:
        hash(value)
    except TypeError:
        return (type(value), repr(value))
    return cast("Hashable", value)


def _output_roles_key(*, output_roles: OutputRoleTree) -> Hashable:
    """Encode a declared logical output tree in the lowering identity."""
    if output_roles is None:
        return None
    return (
        _hashable_metadata(jax.tree.structure(output_roles)),
        tuple(_hashable_metadata(leaf) for leaf in jax.tree.leaves(output_roles)),
    )


def _assert_lowered_output_roles(
    *,
    lowered: jax.stages.Lowered,
    output_roles: OutputRoleTree,
    layout: ResolvedOutputLayout,
    label: str,
) -> None:
    """Reject lowered output that violates the declared role contract."""
    _assert_lowered_output_tree(
        output_roles=output_roles,
        output_info=lowered.out_info,
        label=label,
    )
    output_leaves = jax.tree.leaves(lowered.out_info)
    for output_info, expected in zip(
        output_leaves, layout.expected_leaves, strict=True
    ):
        _assert_lowered_output_leaf(
            output_info=output_info,
            label=label,
            expected=expected,
        )


def _assert_lowered_output_tree(
    *, output_roles: OutputRoleTree, output_info: ShapeDtypePytree, label: str
) -> None:
    """Require the lowered pytree to match the solver's declared role tree."""
    expected = jax.tree.structure(output_roles)
    actual = jax.tree.structure(output_info)
    if actual != expected:
        msg = (
            f"{label} lowered output tree {actual} does not match declared "
            f"output roles {expected}."
        )
        raise TypeError(msg)


def _assert_lowered_output_leaf(
    *,
    output_info: jax.ShapeDtypeStruct,
    label: str,
    expected: ExpectedOutputLeaf,
) -> None:
    """Check one lowered leaf's declared shape and dtype, and its placement."""
    if expected.shape is not None:
        actual_shape = getattr(output_info, "shape", None)
        if actual_shape != expected.shape:
            msg = (
                f"{label} {expected.label} output shape mismatch: "
                f"expected {expected.shape}, got {actual_shape}."
            )
            raise TypeError(msg)
    if expected.dtype is not None:
        actual_dtype = getattr(output_info, "dtype", None)
        if actual_dtype != expected.dtype:
            msg = (
                f"{label} {expected.label} output dtype mismatch: "
                f"expected {expected.dtype}, got {actual_dtype}."
            )
            raise TypeError(msg)
    actual_sharding = getattr(output_info, "sharding", None)
    if actual_sharding != expected.sharding:
        msg = (
            f"{label} {expected.label} output sharding mismatch: "
            f"expected {expected.sharding}, got {actual_sharding}."
        )
        raise TypeError(msg)


def _attach_resolved_output_layout(
    *,
    compiled: Callable[..., PytreeValue],
    layout: ResolvedOutputLayout,
    tile_widths: frozendict[str, int],
    input_transfer_plan: tuple[ResolvedValueTransfer, ...] = (),
    internal_input_templates: frozendict[ReferenceName, ShapeDtypePytree] = (
        frozendict({})
    ),
    donated_arguments: tuple[str, ...] = (),
    name: str,
) -> PlannedCore:
    """Carry one node's resolved output and input plans to runtime dispatch."""
    tile_widths = frozendict(tile_widths)
    internal_input_templates = frozendict(internal_input_templates)
    return PlannedCore(
        compiled=compiled,
        layout=layout,
        tile_widths=tile_widths,
        input_transfer_plan=input_transfer_plan,
        internal_input_templates=internal_input_templates,
        donated_arguments=donated_arguments,
        name=name,
    )


def _group_cores_by_regime_period(
    cores_by_triple: frozendict[_CoreTriple, PlannedCore],
) -> frozendict[tuple[RegimeName, int], frozendict[str, PlannedCore]]:
    """Group (regime, period, core_key) -> core into (regime, period) -> {key: core}.

    The solve loop dispatches each period adapter with its full per-key core map,
    so a multi-core kernel receives all its compiled cores while a single-core
    kernel receives `{"main": ...}`.
    """
    grouped: dict[tuple[RegimeName, int], dict[str, PlannedCore]] = {}
    for (regime_name, period, core_key), core in cores_by_triple.items():
        grouped.setdefault((regime_name, period), {})[core_key] = core
    return frozendict({key: frozendict(cores) for key, cores in grouped.items()})


def _log_kernel_memory(
    *,
    compiled: jax.stages.Compiled,
    label: str,
    logger: logging.Logger,
    precomputed_peak_bytes: int | None = None,
) -> None:
    """Log XLA's compile-time memory analysis for one compiled kernel.

    Gated on the `LCM_LOG_KERNEL_MEMORY` env var (off by default, zero cost),
    independently of the solve `log_level`: the env var is the opt-in, so the
    `[mem]` lines are emitted at a level that always clears the logger's
    threshold — even at `log_level="off"`, where debug statistics
    (its own per-period full-V transient) would otherwise have to be enabled to
    see them, masking the real kernel peak.

    The temporary, argument, output, and raw peak counters describe compiler
    buffer accounting and are available without executing the kernel. Admission
    separately reserves the larger of the raw peak and argument + output - alias
    + temporary bytes. Neither diagnostic establishes a complete runtime memory
    bound. Pair with `XLA_FLAGS=--xla_dump_to=DIR` to inspect the compiler buffers.
    """
    if os.environ.get("LCM_LOG_KERNEL_MEMORY", "0") == "0":
        return
    level = max(logger.getEffectiveLevel(), logging.INFO)
    if precomputed_peak_bytes is not None:
        logger.log(
            level,
            "  [mem] %s: compiler peak=%.3f GiB (planner cache)",
            label,
            precomputed_peak_bytes / 1024**3,
        )
        return
    try:
        stats = compiled.memory_analysis()
    except (NotImplementedError, jax.errors.JaxRuntimeError) as exc:
        # The backend offers no analysis, or its runtime refused the query.
        logger.log(level, "  [mem] %s: memory_analysis unavailable (%s)", label, exc)
        return
    if stats is None:
        logger.log(level, "  [mem] %s: memory_analysis returned None", label)
        return
    gib = 1024**3
    logger.log(
        level,
        "  [mem] %s: temp=%.3f GiB  args=%.3f GiB  output=%.3f GiB  peak=%.3f GiB",
        label,
        stats.temp_size_in_bytes / gib,
        stats.argument_size_in_bytes / gib,
        stats.output_size_in_bytes / gib,
        stats.peak_memory_in_bytes / gib,
    )


def _log_core_plan_record(
    *,
    triple: _CoreTriple,
    regime: Regime,
    program: ResolvedCoreProgram,
    layout: ResolvedOutputLayout,
    widths: frozendict[str, int],
    executable: jax.stages.Compiled,
    memory: CompilerMemoryReservation | None,
    inventory: ResidentInventory | None,
    resident_bytes: int | None,
    logger: logging.Logger,
) -> None:
    """Log one selected core's plan record at debug level.

    Reads only planning metadata and the executable's compile-time reports, so
    it synchronizes no device and leaves the selected plan untouched.
    """
    if memory is None:
        report = compiler_memory_bytes(compiled=executable)
        peak_bytes = None if report is None else report.peak_memory_in_bytes
    else:
        peak_bytes = memory.peak_bytes
    try:
        hlo_text = executable.as_text()
    except jax.errors.JaxRuntimeError:
        # The runtime refused the optional text report; `as_text` itself returns
        # `None` where the backend offers none.
        hlo_text = None
    record = build_core_plan_record(
        triple=triple,
        state_names=tuple(regime.solution.state_names),
        value_shape=layout.expected_value_shape,
        value_sharding=layout.expected_leaves[0].sharding,
        axis_extents=frozendict(
            {
                axis.name: (
                    math.prod(axis.coordinate_extents)
                    if isinstance(axis, ReducedAxis)
                    else axis.extent
                )
                for axis in program.requirements.axes
            }
        ),
        widths=widths,
        transfer_costs=tuple(transfer.cost for transfer in program.input_transfer_plan),
        stored_owner_bytes=frozendict() if inventory is None else inventory.fixed_bytes,
        resident_bytes=resident_bytes,
        period_transfer_scratch_bytes=(
            frozendict() if inventory is None else inventory.transfer_scratch_bytes
        ),
        compiler_peak_bytes=peak_bytes,
        compiler_reservation_bytes=None if memory is None else memory.reservation_bytes,
        hlo_text=hlo_text,
        selected_block=(
            None
            if (binding := program.invariant_binding) is None
            else frozendict({binding.state_name: (binding.start, binding.start + 1)})
        ),
    )
    logger.debug(
        "core plan record %s", record.to_json(), extra={"core_plan_record": record}
    )


def _resolve_compilation_workers(*, max_compilation_workers: int | None) -> int:
    """Return the number of threads to use for parallel XLA compilation."""
    if max_compilation_workers is None:
        return os.cpu_count() or 1
    if max_compilation_workers < 1:
        msg = f"max_compilation_workers must be >= 1, got {max_compilation_workers}."
        raise ValueError(msg)
    return max_compilation_workers


def _func_dedup_key(*, func: Callable[..., PytreeValue]) -> Hashable:
    """Return a hashable deduplication key for a callable.

    For `functools.partial` objects wrapping shared JIT functions, deduplicate
    by the underlying function's identity together with the `id()` of every
    positional- and keyword-argument value. This is correct even when different
    partials bind different value objects — two partials share a compiled
    program only when every bound value is the same object and the keyword
    order agrees. A variadic keyword parameter exposes that order to the callee.

    For plain callables, use object identity.

    """
    # A subclass may override __call__ while binding the same values.
    if type(func) is functools.partial:
        return (
            id(func.func),
            tuple((k, id(v)) for k, v in func.keywords.items()),  # noqa: MOR002 - kwargs order
            tuple(id(value) for value in func.args),
        )
    return id(func)
