"""Collection of classes that are used by the user to define the model and grids."""

import dataclasses
import functools
import hashlib
import inspect
import logging
import os
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping
from difflib import SequenceMatcher
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Protocol,
    TypedDict,
    cast,
    runtime_checkable,
)

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pandas as pd
from beartype import beartype
from beartype.roar import BeartypeCallHintViolation
from dags.tree import qname_from_tree_path
lazy from networkx import DiGraph

from _lcm.beartype_conf import MODEL_CONF, PARAMS_CONF, SIMULATION_INPUT_CONF
from _lcm.current_iid_node_adapter import NodeAxisAdapter, adapt_declaration
from _lcm.egm.nested_published_policy import NestedEGMSimPolicy
from _lcm.egm.published_policy import EGMSimPolicy, NBEGMGridPolicy, NNBEGMSimPolicy
from _lcm.engine import (
    EGMPolicyRead,
    NBEGMPolicyRead,
    NNBEGMPolicyRead,
    UnsupportedReplayRoute,
    placed_devices_for_ids,
)
from _lcm.entry_validation import (
    checked_first,
    fail_if_arguments_mistyped,
    fail_if_mistyped,
    mistyped_entries,
)
from _lcm.execution.core_program import (
    CoreArguments,
    CoreProgram,
    core_program_graph,
)
from _lcm.execution.execution_plan import (
    ResolvedExecution,
    fail_if_axis_widths_name_undeclared_axes,
    fail_if_per_regime_widths_name_non_solve_axes,
    resolve_execution_config,
    visible_device_ids,
    visible_device_pool_limits,
)
from _lcm.execution.footprint import layout_footprint
from _lcm.grids import Grid
from _lcm.grids.categorical import get_category_codes, validate_category_class
from _lcm.grids.continuous import fail_if_invalid_supplied_points
from _lcm.model_graph import (
    DroppedCells,
    ModelGraph,
    bind_edge_laws,
    collect_declared_transitions,
    complete_role_fallbacks,
    demanded_composition_action_function_paths,
    naming_cells_without_edges,
    prepare_graph,
)
from _lcm.model_processing import (
    _validate_param_types,
    build_regimes_and_template,
    fail_if_nonpositive_taste_shock_scale,
    validate_model_inputs,
)
from _lcm.off_grid import fail_if_endogenous_grid_reads_a_clipped_grid
from _lcm.pandas_utils import (
    convert_series_in_params_with_writer,
    initial_conditions_from_dataframe,
    initial_conditions_from_dataframe_with_writer,
)
from _lcm.params.edges import EDGES, FALLBACK, ROUTES, regime_kernel_params
from _lcm.params.numeric_roles import NumericRole, template_roles
from _lcm.params.processing import (
    broadcast_to_template,
    cast_params_to_canonical_dtypes,
    fail_if_params_are_traced,
    materialize_granular_transition_params,
)
from _lcm.params.regime_template import EdgeVocabulary, create_edge_vocabulary
from _lcm.persistence.solution import (
    BlockedSolutionArchive,
    StreamedSolutionArchive,
    pylcm_commit,
)
from _lcm.post_decision_shocks import lower_post_decision_shocks
from _lcm.processes.ar1 import _AR1Process
from _lcm.processes.ar1_on_nodes import _TauchenOnNodesProcess
from _lcm.processes.base import _ContinuousStochasticProcess
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.processes.iid import _IIDProcess
from _lcm.processes.joint_normal_lowering import (
    coordinate_names,
    joint_normal_declarations,
    lower_joint_normal_initial_conditions,
    validate_joint_normal_params,
)
from _lcm.reachability import ModelReachability
from _lcm.regime_building.action_partitioning import (
    action_partition_width_ceilings,
    fail_if_action_partition_route_is_unsupported,
)
from _lcm.regime_building.broadcast import (
    ModelSlotOrder,
    ModelSlots,
    merge_model_slots,
    prune_broadcast_variables,
    split_post_decision_states,
    validate_model_slots,
)
from _lcm.regime_building.finalize import (
    FinalizedUserRegime,
    finalize_regimes,
)
from _lcm.regime_building.fixed_components import (
    FixedComponentSplit,
    factor_fixed_components,
    rename_split_params,
    split_initial_conditions,
)
from _lcm.regime_building.fixed_process_laws import bind_fixed_process_laws
from _lcm.regime_building.invariant_blocking import (
    admit_invariant_blocking,
    fail_if_invariant_blocking_route_is_unsupported,
)
from _lcm.regime_building.phases import project_onto_solve_phase
from _lcm.regime_building.processing import (
    PreparedModelStructure,
    Regime,
    prepare_model_structure,
)
from _lcm.regime_building.schedules import (
    demanded_declared_laws,
    gated_source_periods,
    lower_demanded_transitions,
    resolve_initial_nodes,
)
from _lcm.regime_building.value_adapter import (
    AdapterMemo,
    StageClock,
    adapt_regime_laws,
    bind_reading_regimes,
    collect_adapter_grids,
    declared_discrete_names,
    fail_if_a_fixed_entry_is_off_a_read_node,
    process_code_reads,
)
from _lcm.regime_law import RegimeLaws, bind_regime_law
from _lcm.shock_registry import (
    ShockRegistry,
    bind_fixed_shock_params,
    create_shock_registry,
)
from _lcm.simulation.agent_groups import group_sizes, grouped_extent
from _lcm.simulation.chunk_admission import prepare_simulation_chunks
from _lcm.simulation.compile import bind_simulation_runtime
from _lcm.simulation.current_iid_entry import SeededEntryFrames, SuppliedEntryFrames
from _lcm.simulation.current_iid_overrides import (
    resolve_current_iid_overrides,
    split_current_iid_inputs,
)
from _lcm.simulation.entry_allocations import SimulationEntryAllocations
from _lcm.simulation.entry_inputs import (
    EntryCallerInputs,
    capture_simulation_entry_inputs,
)
from _lcm.simulation.host_operations import ProfiledSimulationOperations
from _lcm.simulation.initial_conditions import (
    canonicalize_initial_conditions,
    initial_conditions_feasibility_mask,
    pad_initial_conditions_to_multiple,
    physical_state_at_row,
    resolve_initial_periods,
    transition_preflight_memory,
    validate_simulation_inputs,
)
from _lcm.simulation.initial_conditions import (
    validate_initial_conditions as validate_canonical_initial_conditions,
)
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.program_arguments import decision_arguments
from _lcm.simulation.program_types import (
    ACTION_FEASIBILITY,
    ACTION_INDEX,
    ACTION_VALUES,
    CHOICE_PROBABILITIES,
    CONDITIONAL_ACTION_INDEX,
    CONDITIONAL_VALUE,
    CONTINUATION_CE,
    DECISION_VALUE,
    FLOW_UTILITY,
    OBJECTIVE_PROFILE,
    REFINED_ACTION_PREFIX,
    SimulationProgramExecutor,
    split_refined_actions,
)
from _lcm.simulation.programs import (
    KeptPartsPrograms,
    fail_if_gated_fallbacks_form_a_cycle,
    with_kept_action_parts,
)
from _lcm.simulation.random import canonicalize_simulation_seed, draw_random_seed
from _lcm.simulation.replay_inputs import PreparedReplayReader
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    measure_buffer_footprint,
    require_transfer_headroom,
    resolve_budget_devices,
    union_buffer_footprints,
)
from _lcm.simulation.result_metadata import _get_output_dtypes
from _lcm.simulation.runtime import SimulationDispatchContext, SimulationRuntime
from _lcm.simulation.shock_paths import (
    bind_shock_path_programs,
    fail_if_an_initial_process_code_is_off_node,
    kernel_param_names,
    resolve_shock_paths,
)
from _lcm.simulation.simulate import (
    _lookup_values_from_indices,
    _read_egm_policy_first,
    _reads_egm_policy_first,
    _referenced_value_kwargs,
    _require_next_period_values,
    simulate_with_progress,
)
from _lcm.simulation.time_inputs import lower_initial_time
from _lcm.simulation.transitions import create_regime_state_action_space
from _lcm.simulation.value_placement import simulation_value_sharding
from _lcm.solution.artifacts import (
    OwnedSolutionView,
    build_solution_result,
    fingerprint_flat_params,
    selected_persistable_artifact_refs,
)
from _lcm.solution.backward_induction import (
    ExecutableCache,
    GatherChecks,
    _build_base_state_action_spaces,
    _reject_edge_fold_state_param_collisions,
    solve,
)
from _lcm.solution.block_major import (
    ComponentSchedule,
    RetainedComponentValues,
    SolvingComponentValues,
    UploadedComponentValues,
)
from _lcm.solution.contract import BackwardInductionResult
from _lcm.solution.feasibility import consume_runtime_bound_outputs
from _lcm.solution.fingerprint import (
    SolutionParamProjection,
    _semantic_fingerprint,
    fingerprint_model,
    fingerprint_model_declarations,
    fingerprint_model_programs,
    fingerprint_model_structure,
    fingerprint_solution_support,
    project_solution_params,
    solution_param_projection,
)
from _lcm.solution.generation import (
    CanonicalGenerationCache,
    CanonicalModelGeneration,
    canonical_generation_roots,
    canonical_parameter_schema,
)
from _lcm.solution.host_values import (
    StoredPolicyForm,
    planning_stand_in,
    stored_form,
)
from _lcm.solution.lower_candidate import lower_period_candidate
from _lcm.solution.lowering_descriptors import describe_lowering_value
from _lcm.solution.model_authority import (
    ReplayCellDescriptor,
    SolutionAuthority,
    _replay_model_context_from_state_action_space,
    _state_action_space_for_period,
    bind_declared_solution_authority,
    bind_generated_solution_authority,
    snapshot_solution_authority,
)
from _lcm.solution.model_seal import SealedBindings
from _lcm.solution.native_values import native_read_view
from _lcm.solution.preconditions import (
    check_pareto_weights,
    check_solver_params,
)
from _lcm.solution.public_period_capture import (
    CaptureContext,
    prepare_period_capture,
)
from _lcm.solution.public_period_replay import replay_public_period
from _lcm.solution.replay_validation import (
    validate_egm_sim_policy,
    validate_nbegm_grid_policy,
    validate_nested_egm_sim_policy,
    validate_nnbegm_sim_policy,
)
from _lcm.solution.result_snapshot import (
    snapshot_artifact_store,
    snapshot_artifact_template_declaration,
    snapshot_omissions,
    snapshot_solution_metadata,
    snapshot_value_store,
)
from _lcm.solution.solve_phase_records import CallId, new_call_id, solve_phase
from _lcm.solution.structural_blueprints import (
    StructuralBlueprintCache,
    empty_structural_blueprints,
)
from _lcm.state_action_space import with_simulated_actions
from _lcm.time import (
    ModelTime,
    Stages,
    coordinate_kind,
    describe_step,
    period_of_step,
    specialization_coordinate_at,
    stage_of_step,
    stage_position,
)
from _lcm.time_validation import validate_stages, validate_time_declarations
from _lcm.transition_checks import validate_regime_selection, validate_transitions
from _lcm.typing import (
    ActionName,
    ArtifactPayload,
    DataclassInstance,
    FlatParams,
    FootprintTree,
    FunctionName,
    InitialConditions,
    ParamsLeaf,
    ParamsTemplate,
    PeriodToRegimeToSimulationPolicy,
    PeriodToRegimeToVArr,
    PytreeValue,
    QualifiedName,
    ReadOnlyHostArray,
    RegimeName,
    RegimeNamesToIds,
    RegimeParamsTemplateNode,
    SolutionResultBoundary,
    StateName,
    frozen_host_array,
    read_only_host_array,
)
from _lcm.user_regime_validation import (
    fail_if_an_age_specialized_function_is_misplaced,
    validate_composition_action_targets,
    validate_regimes,
)
from _lcm.utils.containers import (
    by_position,
    ensure_containers_are_immutable,
    in_message_order,
    key_by_names,
    unique_in_order,
)
from _lcm.utils.error_messages import format_messages
from _lcm.utils.logging import (
    LogLevel,
    get_call_logger,
    get_logger,
)
from _lcm.value_grid_inputs import (
    encode_grid_values,
    encode_initial_values,
    value_grids_by_regime,
)
from _lcm.variables import carried_state_grids, from_regime, get_grids
from lcm._role_annotations import (
    RegimeRoles,
    declared_roles,
    fail_if_role_annotations_are_missing,
)
from lcm._solver_api.authority import _ArrayCopier
from lcm._solver_api.contract import ArtifactContractValue
from lcm._solver_api.shared_cache import SharedCache
from lcm.ages import AgeGrid
from lcm.certainty_equivalent import CertaintyEquivalent, LinearExpectation
from lcm.composite_state import CompositeState
from lcm.declarations import ModelDeclarations, _get_model_declarations
from lcm.decoupled import Decoupled
from lcm.exceptions import (
    ExecutionPlanningError,
    InvalidInitialConditionsError,
    InvalidParamsError,
    InvalidSimulationInputError,
    InvalidValueFunctionError,
    ModelInitializationError,
    NoFeasibleActionError,
    RegimeInitializationError,
    UnsupportedOperationError,
)
from lcm.execution import ExecutionConfig, InvariantBlockSchedule
from lcm.grids import (
    DiscreteGrid,
    IrregSpacedGrid,
    LinSpacedGrid,
    LogSpacedGrid,
    PiecewiseLinSpacedGrid,
    PiecewiseLogSpacedGrid,
)
from lcm.initial_nodes import (
    InitialNodes,
    UserInitialNodes,
    fail_if_initial_nodes_not_a_declaration,
    initial_node_entries,
)
from lcm.koopmans_aggregation import LinearAggregator
from lcm.lowering import LoweredPeriodCandidate, PeriodCandidate
from lcm.params import UserMappingLeaf, UserSequenceLeaf, _snapshot_parameter_values
from lcm.period_capture import CapturedPeriodReplay, PeriodCapture
from lcm.phased import Phased
from lcm.processes import (
    LogNormalIIDProcess,
    NormalIIDProcess,
    RouwenhorstAR1Process,
    TauchenAR1Process,
)
from lcm.regime import (
    ActionEntry,
    ConstraintEntry,
    FunctionEntry,
    StateEntry,
    StateTransitionEntry,
)
from lcm.regime import Regime as UserRegime
from lcm.result import PolicyLookup, SimulationResult
from lcm.shocks import (
    BaseInnovations,
    PhysicalValues,
    ShockGroup,
    ShockGroupName,
    ShockName,
    ShockOverride,
    ShockPathsInput,
    SimulationInitialConditionsInput,
)
from lcm.solver_api import (
    EGM_CONTINUATION,
    PYLCM_VERSION,
    SIMULATION_POLICY,
    SOLUTION_SCHEMA_VERSION,
    SOLVER_API_VERSION,
    SOLVER_DIAGNOSTICS,
    ArtifactAuthority,
    ArtifactChannel,
    ArtifactKey,
    ArtifactRef,
    ArtifactStore,
    OmissionReason,
    PersistencePolicy,
    ReplayMode,
    ReplayRouteRequirements,
    ReplayRouteSnapshot,
    ResultRetention,
    SimulationBuildContext,
    SolutionMetadata,
    SolutionResult,
    SolutionSource,
    ValueArraySchema,
    ValueStore,
    _canonicalize_artifact_payload,
    _replay_route_identity,
    _same_exact_artifact_contract,
)
from lcm.solvers import (
    DCEGM,
    NEGM,
    ExactEnvelope,
    FactoredGridSearch,
    GridSearch,
    SegmentEnvelope,
    Solver,
)
from lcm.transition import (
    DeclaredModelEdges,
    ModelEdges,
    Periods,
    PhaseEdges,
    Transition,
    _period_by_age,
    snapshot_transition_containers,
)
from lcm.typing import (
    Bool1D,
    Float2D,
    FloatND,
    Intermediate,
    IntND,
    ParameterName,
    Phase,
    PolicyActionGrids,
    PolicyStates,
    PRNGKey,
    ReferenceName,
    StageName,
    UserFacingParamsTemplate,
    UserFacingRegimeParamsTemplate,
    UserFunction,
    UserInitialConditions,
    UserInitialConditionsInput,
    UserParams,
    UserParamsNode,
    UserSeed,
    ValueND,
    _UserFacingTemplateNode,
)
lazy from _lcm.current_iid import CORRELATION_SUPPORT_ARGUMENT, resolve_group_params
lazy from _lcm.persistence.snapshots import (
    _save_simulate_snapshot,
    _save_solve_snapshot,
)
lazy from _lcm.regime_building.composite_states import (
    CompositeLowering,
    lower_composite_initial_conditions,
    lower_composite_states,
)
lazy from lcm.graphs import digraph

_PARAM_NAME_SIMILARITY_THRESHOLD = 0.8


if TYPE_CHECKING:
    type _TemporalGraphBoundary = DiGraph
    type _ArtifactStoreBoundary = ArtifactStore
else:
    # NetworkX is loaded only by explicit graph conversion, not Model imports.
    type _TemporalGraphBoundary = object  # noqa: PAN001 - runtime fallback, explained in the comment above
    # Caller-visible result containers are validated and snapshotted explicitly;
    # runtime annotation traversal must not inspect hostile or lazy contents first.
    type _ArtifactStoreBoundary = object  # noqa: PAN001 - runtime fallback, explained in the comment above


def _same_exactly_typed(
    *, actual: ArtifactContractValue, expected: ArtifactContractValue
) -> bool:
    """Compare trusted metadata without admitting equal values of another type."""
    return _same_exact_artifact_contract(
        actual=actual,
        expected=expected,
    )


# The caller's array owners a solve keeps charged while it runs, in groups; a group
# resolved from a consumed solution holds per-period trees.
type _RetainedInputArrays = tuple[tuple[FootprintTree, ...], ...]

type _PeriodToRegimeToReplayReader = frozendict[
    int, frozendict[RegimeName, PreparedReplayReader]
]

# Engine replay inputs resolved from one consumed solution.
type _ResolvedSolution = tuple[
    PeriodToRegimeToVArr,
    PeriodToRegimeToSimulationPolicy,
    _PeriodToRegimeToReplayReader,
]


@runtime_checkable
class _ReplayPayloadSource(Protocol):
    """How a plugin replay payload is obtained from a consumed solution."""

    def __call__(
        self, *, ref: ArtifactRef, authority: ArtifactAuthority
    ) -> ArtifactPayload:
        """Return the payload stored at `ref` in the form `authority` declares."""


class _PickledModel(TypedDict):  # noqa: IMM001 - the state dict of the pickle protocol (`__getstate__` and `__setstate__`)
    """The attributes a pickled `Model` carries.

    `__setstate__` rebuilds everything else: the per-process state, the published
    initial nodes and the binding seal. Only a pickle of this version restores.
    """

    _constructor_inputs: _ModelConstructorInputs
    _declaration_preparation: _ModelDeclarationPreparation
    description: str | None
    durable_identity: bool
    ages: AgeGrid | None
    _time: ModelTime
    fixed_params: UserParams
    _edges: ModelEdges
    _declared_transitions: frozendict[RegimeName, tuple[Transition, ...]]
    _fixed_component_splits: frozendict[StateName, FixedComponentSplit]
    _composite_states: frozendict[StateName, CompositeLowering]
    _solution_model_instance_id: str
    _declared_edge_vocabulary: frozendict[RegimeName, EdgeVocabulary]
    _cells_without_edges: frozendict[tuple[RegimeName, int], DroppedCells]
    _post_decision_state_names: frozenset[str]
    _shock_timing: frozendict[RegimeName, ShockTiming]
    _post_decision_shocks: frozendict[RegimeName, frozendict[StateName, _IIDProcess]]
    _process_code_reads: frozendict[
        RegimeName, frozendict[StateName, _ContinuousStochasticProcess]
    ]
    pruned_variables: frozendict[RegimeName, frozenset[str]]
    _user_regimes: frozendict[RegimeName, FinalizedUserRegime]
    regime_names_to_ids: RegimeNamesToIds
    _execution: ResolvedExecution
    reachability: ModelReachability
    _graph: ModelGraph
    _query_periods_by_phase: frozendict[str, frozendict[RegimeName, tuple[int, ...]]]
    _shock_registry: ShockRegistry
    _node_axis_adapter: NodeAxisAdapter | None
    _params_template: ParamsTemplate
    _param_name_candidates: frozendict[RegimeName, frozendict[ReferenceName, str]]
    _regimes: frozendict[RegimeName, Regime]
    member_names_to_ids: frozendict[str, int]
    enable_jit: bool
    simulation_output_dtypes: frozendict[str, pd.CategoricalDtype]
    _model_structure_fingerprint: str


# Distinct grid supports whose declared solution authority a model keeps.
_DECLARED_AUTHORITY_CACHE_SIZE = 4
# Distinct parameter vectors whose validated regime selection a model remembers.
_VALIDATED_SELECTIONS = 64


def _solve_programs(
    *, regimes: frozendict[RegimeName, Regime]
) -> Iterator[CoreProgram]:
    """Yield every core program the solve phase of every regime declares."""
    for regime_name in by_position(
        items=regimes, position=lambda name: regimes[name].regime_id
    ):
        period_kernels = regimes[regime_name].solution.period_kernels
        for period in sorted(period_kernels):
            yield from core_program_graph(kernel=period_kernels[period]).values()


def _simulation_programs(
    *, regimes: frozendict[RegimeName, Regime]
) -> Iterator[CoreProgram]:
    """Yield every core program the simulation phase of every regime declares."""
    for regime_name in by_position(
        items=regimes, position=lambda name: regimes[name].regime_id
    ):
        programs = regimes[regime_name].simulation.programs
        for family in (
            programs.decision,
            programs.transition,
            programs.route,
            programs.policy_prepare,
            programs.exit_full,
            programs.exit_participating,
        ):
            yield from family.values()


def _built_in_policy_payload_defect(  # noqa: PLR0911
    *,
    supplied: ArtifactPayload,
    descriptor: ReplayCellDescriptor,
    period: int,
) -> str | None:
    """Return a model-authority defect for one built-in simulation policy."""
    policy_read = descriptor.route
    if not isinstance(policy_read, EGMPolicyRead | NBEGMPolicyRead | NNBEGMPolicyRead):
        return None
    if descriptor.payload_type is None or type(supplied) is not descriptor.payload_type:
        expected_name = getattr(
            descriptor.payload_type,
            "__name__",
            repr(descriptor.payload_type),
        )
        return (
            f"expected exact payload type {expected_name}, got "
            f"{type(supplied).__name__}"
        )
    if isinstance(policy_read, EGMPolicyRead):
        if not isinstance(supplied, EGMSimPolicy) or descriptor.egm_node_count is None:
            return "model authority lacks the EGM node count"
        return validate_egm_sim_policy(
            policy=supplied,
            policy_read=policy_read,
            period=period,
            expected_node_count=descriptor.egm_node_count,
        )
    if isinstance(policy_read, NBEGMPolicyRead):
        if not isinstance(supplied, NBEGMGridPolicy):
            return "model authority expects an NB-EGM state-grid policy"
        return validate_nbegm_grid_policy(
            policy=supplied, policy_read=policy_read, period=period
        )
    if policy_read.replay_policy_is_nested:
        if (
            not isinstance(supplied, NestedEGMSimPolicy)
            or descriptor.egm_node_count is None
            or descriptor.adaptive_outer_nodes is None
            or descriptor.expected_replay_capability is None
        ):
            return "model authority lacks a nested replay descriptor"
        return validate_nested_egm_sim_policy(
            policy=supplied,
            policy_read=policy_read,
            period=period,
            expected_node_count=descriptor.egm_node_count,
            expected_outer_nodes=descriptor.adaptive_outer_nodes,
            expected_replay_capability=descriptor.expected_replay_capability,
        )
    if (
        not isinstance(supplied, NNBEGMSimPolicy)
        or descriptor.expected_replay_capability is None
    ):
        return "model authority lacks a finite replay descriptor"
    return validate_nnbegm_sim_policy(
        policy=supplied,
        policy_read=policy_read,
        period=period,
        expected_replay_capability=descriptor.expected_replay_capability,
    )


def _materialize_artifact_projection[C: _ArrayCopier | None](
    *,
    store: _ArtifactStoreBoundary,
    key: ArtifactKey,
    authority: SolutionAuthority,
    required_only: bool = False,
    array_copier: C,
    host_uploads: bool = False,
) -> tuple[frozendict[int, frozendict[RegimeName, ArtifactPayload]], C]:
    """Materialize one consumed replay projection into an immutable snapshot.

    With `host_uploads` the owner of the copies also admits the upload of a host
    leaf. The snapshot comes with the owner that holds its leaves.
    """
    projected: dict[int, dict[RegimeName, ArtifactPayload]] = {}
    for ref in store:
        if ref.key != key:
            continue
        artifact_authority = authority.artifacts.get(ref)
        if artifact_authority is None:
            raise InvalidSimulationInputError(
                f"Artifact {ref!r} has no model-built materialization authority."
            )
        if required_only and not artifact_authority.required:
            continue
        try:
            template_snapshot, array_copier = snapshot_artifact_template_declaration(
                authority=artifact_authority, array_copier=array_copier
            )
            materialized, array_copier = store._materialize_from_template_snapshot(  # noqa: SLF001
                ref=ref,
                template_snapshot=template_snapshot,
                array_copier=array_copier,
                host_uploads=host_uploads,
            )
            if key == SIMULATION_POLICY:
                payload_defect = _built_in_policy_payload_defect(
                    supplied=materialized,
                    descriptor=authority.replay[ref],
                    period=ref.step,
                )
                if payload_defect is not None:
                    raise InvalidSimulationInputError(
                        f"Artifact {ref!r} mismatched_payload: {payload_defect}"
                    )
            canonical, array_copier = _canonicalize_artifact_payload(
                payload=materialized,
                authority=artifact_authority,
                array_copier=array_copier,
                host_uploads=host_uploads,
            )
        except (TypeError, ValueError) as error:
            raise InvalidSimulationInputError(
                f"Artifact {ref!r} mismatched_payload: cannot be canonicalized: {error}"
            ) from error
        projected.setdefault(ref.step, {})[ref.regime] = canonical
    return (
        frozendict(
            {
                period: frozendict(regime_to_payload)
                for period, regime_to_payload in sorted(projected.items())
            }
        ),
        array_copier,
    )


def _constructor_container_children(value: object) -> tuple[object, ...]:  # noqa: PAN001 - actual heterogeneous constructor declarations
    """Observe retained bindings without evaluating callbacks or copying arrays."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return tuple(getattr(value, item.name) for item in dataclasses.fields(value))
    if isinstance(value, UserMappingLeaf | UserSequenceLeaf):
        return (value.data,)
    if isinstance(value, Mapping):
        # Compare bindings by key identity while retaining both original objects.
        return tuple(
            item
            for key in by_position(items=frozenset(value), position=id)
            for item in (key, value[key])
        )
    if isinstance(value, set | frozenset):
        return tuple(sorted(value, key=id))
    if isinstance(value, tuple | list):
        return tuple(value)
    return ()


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _ConstructorContainerBinding:
    """Retain one exact declaration container and the bindings captured from it."""

    owner: object  # noqa: PAN001 - actual heterogeneous declaration container
    children: tuple[object, ...]  # noqa: PAN001 - original heterogeneous field/entry references


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _ConstructorNumericBinding:
    """Original supported mutable host leaf and its captured semantic bytes."""

    owner: np.ndarray  # noqa: IMM002 - the user's own array, kept to detect a later write to it (binding seal)
    digest: str


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _ConstructorSeriesBinding:
    """Retained temporal/labelled source requiring a separate private contract."""

    owner: pd.Series  # noqa: IMM003 - the user's own Series, kept to detect a later write to it (binding seal)


def _capture_constructor_bindings(
    *,
    values: tuple[object, ...],  # noqa: PAN001 - actual heterogeneous constructor surface
) -> tuple[
    _ConstructorContainerBinding
    | _ConstructorNumericBinding
    | _ConstructorSeriesBinding,
    ...,
]:
    """Retain original children so identity reuse cannot conceal rebinding."""
    seen: set[int] = set()
    result = []
    pending = list(values)
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, pd.Series):
            result.append(_ConstructorSeriesBinding(owner=value))
            continue
        if isinstance(value, np.ndarray) and not value.dtype.hasobject:
            result.append(
                _ConstructorNumericBinding(
                    owner=value, digest=_semantic_fingerprint(np.asarray(value))
                )
            )
            continue
        children = _constructor_container_children(value)
        if children or isinstance(value, Mapping | tuple | list | set | frozenset):
            result.append(_ConstructorContainerBinding(owner=value, children=children))
            pending.extend(children)
    return tuple(result)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ModelConstructorInputs:
    """Immutable real declarations shared by initial and call-owned generations."""

    description: str = ""
    ages: AgeGrid | None = None
    n_periods: int | None = None
    stages: Stages | None = None
    regimes: frozendict[RegimeName, UserRegime]
    regime_id_class: type[DataclassInstance]
    shocks: frozendict[ShockGroupName, ShockGroup] = frozendict({})
    enable_jit: bool = True
    durable_identity: bool = True
    fixed_params: UserParams = frozendict({})  # noqa: IMM002, IMM003 - the constructor's own copy of the caller's values
    derived_categoricals: frozendict[FunctionName, DiscreteGrid] = frozendict({})
    functions: frozendict[FunctionName, FunctionEntry] = frozendict({})
    constraints: frozendict[FunctionName, ConstraintEntry] = frozendict({})
    output_only_functions: tuple[FunctionName, ...] = ()
    states: frozendict[StateName, StateEntry] = frozendict({})
    state_transitions: frozendict[StateName, StateTransitionEntry] = frozendict({})
    actions: frozendict[ActionName, ActionEntry] = frozendict({})
    koopmans_aggregator: UserFunction = LinearAggregator()
    certainty_equivalent: CertaintyEquivalent = LinearExpectation()
    execution_config: ExecutionConfig = dataclasses.field(
        default_factory=ExecutionConfig
    )
    initial_nodes: UserInitialNodes
    edges: DeclaredModelEdges
    composite_states: frozendict[StateName, CompositeState] = frozendict({})

    _slot_order: ModelSlotOrder
    """The authored order of `states`, `actions` and `constraints`, read before
    the caller freezes them."""
    _container_bindings: tuple[
        _ConstructorContainerBinding
        | _ConstructorNumericBinding
        | _ConstructorSeriesBinding,
        ...,
    ] = dataclasses.field(init=False, repr=False, compare=False)
    _input_bindings: tuple[object, ...] = dataclasses.field(  # noqa: PAN001 - actual heterogeneous constructor surface
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Retain and seal declaration bindings without copying numerical operands.

        The caller freezes every mapping slot and records the authored slot order;
        the edges are snapshotted here.
        """
        object.__setattr__(self, "edges", snapshot_transition_containers(self.edges))
        inputs = tuple(
            getattr(self, item.name)
            for item in dataclasses.fields(self)
            if item.init or item.name == "_slot_order"
        )
        object.__setattr__(self, "_input_bindings", inputs)
        object.__setattr__(
            self, "_container_bindings", _capture_constructor_bindings(values=inputs)
        )

    def check_retained(self) -> None:
        """Check raw retained bindings and contents before any declaration effects."""
        current_inputs = tuple(
            getattr(self, item.name)
            for item in dataclasses.fields(self)
            if item.init or item.name == "_slot_order"
        )
        if any(
            left is not right
            for left, right in zip(current_inputs, self._input_bindings, strict=True)
        ):
            raise RuntimeError(
                "Retained Model constructor field bindings changed before "
                "canonical declaration preparation."
            )
        for binding in self._container_bindings:
            if isinstance(binding, _ConstructorSeriesBinding):
                continue
            if isinstance(binding, _ConstructorNumericBinding):
                if _semantic_fingerprint(np.asarray(binding.owner)) != binding.digest:
                    raise RuntimeError(
                        "Retained Model constructor numeric contents changed before "
                        "canonical declaration preparation."
                    )
                continue
            current = _constructor_container_children(binding.owner)
            if len(current) != len(binding.children) or any(
                left is not right
                for left, right in zip(current, binding.children, strict=True)
            ):
                raise RuntimeError(
                    "Retained Model constructor container bindings changed before "
                    "canonical declaration preparation."
                )


def _regimes_in_declared_order(
    *,
    regimes: frozendict[RegimeName, UserRegime],
    regime_id_class: type[DataclassInstance],
) -> frozendict[RegimeName, UserRegime]:
    """Return `regimes` in the field order of `regime_id_class`.

    The order a mapping is written in declares nothing; the regime ids do. A
    declaration the model refuses, an invalid id class or one whose fields are
    not the regime names, comes back as written for the validation to report.
    """
    if validate_category_class(regime_id_class):
        return regimes
    ids = get_category_codes(regime_id_class)
    if frozenset(ids) != frozenset(regimes):
        return regimes
    return frozendict(
        {
            name: regimes[name]
            for name in by_position(items=ids, position=ids.__getitem__)
        }
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ModelDeclarationPreparation:
    """One normalized declaration's genuine program-build inputs."""

    prepared_structure: PreparedModelStructure
    fixed_params: UserParams  # noqa: IMM002, IMM003 - the constructor's own copy of the caller's values
    params_already_consumed: frozenset[str]
    targets_by_regime: frozendict[RegimeName, frozenset[RegimeName]]
    execution_config: ExecutionConfig
    enable_jit: bool


@dataclasses.dataclass(frozen=True, kw_only=True)
class _SolutionPreparation:
    """The authority and identities one solve's result is bound to."""

    retention: ResultRetention
    """Post-solve artifacts the result keeps."""
    declared_authority: SolutionAuthority
    """The model's declared solution authority for the solve's grid support."""
    generation: CanonicalModelGeneration
    """The exact canonical programs retained independently of the cache."""
    retain_all_persistable: bool
    """Whether every independently persistable artifact is kept."""
    persistable_artifact_refs: frozenset[ArtifactRef]
    """Durable addresses selected by retention and actual forward demands."""
    model_fingerprint: str
    """Durable identity of the model and its solution parameters."""
    program_fingerprint: str
    """Identity of the model's programs, without solve-time parameter values."""


# A block-major solve publishes no value array through the engine outputs: its
# values are retained on the host, and no other artifact is published.
_VALUES_RETAINED_ON_THE_HOST = BackwardInductionResult(
    value_functions=frozendict({}),
    simulation_policies=frozendict({}),
)


def _fail_if_lookup_entries_mistyped(
    *,
    arguments: frozendict[str, object],  # noqa: PAN001 - any supplied values
    signature: inspect.Signature,
) -> None:
    """Refuse a wrong state or action-grid entry of a lookup, before beartype samples.

    A Python list is refused, not converted: a grid must be an array.
    """
    del signature  # the hints are the public input types
    if messages := tuple(
        message
        for name, hint in (
            ("states", PolicyStates),
            ("action_grids", PolicyActionGrids),
        )
        if arguments.get(name) is not None
        for message in mistyped_entries(label=name, value=arguments[name], hint=hint)
    ):
        raise InvalidSimulationInputError(format_messages(messages))


def _fail_if_model_entries_mistyped(
    *,
    arguments: frozendict[str, object],  # noqa: PAN001 - any supplied values
    signature: inspect.Signature,
) -> None:
    """Refuse a wrong entry of a `Model` argument, before beartype samples one."""
    if "initial_nodes" in arguments:
        fail_if_initial_nodes_not_a_declaration(arguments["initial_nodes"])
    if "fixed_params" in arguments:
        # Validate keys before JAX orders them to snapshot the parameter leaves.
        fail_if_mistyped(
            label="params",
            value=arguments["fixed_params"],
            hint=UserParams,
            error=InvalidParamsError,
        )
    for names, error in (
        (
            ("stages", "regimes", "shocks", "edges", "composite_states"),
            ModelInitializationError,
        ),
        # The regime slots broadcast into every regime and keep its error type.
        (
            (
                "derived_categoricals",
                "functions",
                "constraints",
                "output_only_functions",
                "states",
                "state_transitions",
                "actions",
            ),
            RegimeInitializationError,
        ),
    ):
        fail_if_arguments_mistyped(
            signature=signature,
            label="Model",
            error=error,
            arguments=frozendict(
                {name: arguments[name] for name in names if name in arguments}
            ),
        )


class Model:
    """A model which is created from a regime.

    Parameter-independent programs are installed at construction. Supported scalar
    current-IID declarations retain real metadata until solve or simulation supplies
    the parameters needed to acquire an installed execution.

    """

    description: str | None = None
    """Description of the model."""

    ages: AgeGrid | None
    """Age grid, or None when the horizon is declared with n_periods."""

    regime_names_to_ids: RegimeNamesToIds
    """Immutable mapping from each declared regime's name to its integer code."""

    member_names_to_ids: frozendict[str, int]
    """Immutable mapping from member names to integer role codes.

    One vocabulary for the whole model, covering every collective regime's
    members, so a role means the same thing wherever it is read. Empty for
    a model with no collective regime. This is the vocabulary
    `initial_conditions["own_member"]` is written in, and the one the
    published `own_member` column is labelled from."""

    @property
    def _regime_names_by_id(self) -> tuple[RegimeName, ...]:
        """The regime names in the order of their ids, not of `regimes`."""
        ids = self.regime_names_to_ids
        return tuple(by_position(items=ids, position=ids.__getitem__))

    @property
    def n_periods(self) -> int:
        """Number of periods, as declared by `n_periods` or the age grid."""
        return self._time.n_steps // self._time.n_stages

    @property
    def n_steps(self) -> int:
        """Number of steps, one per pair of a period and a stage.

        The solution counts steps: `values` and `raw_results` are keyed by step.
        Without `stages` a step is a period.
        """
        return self._time.n_steps

    def step_of(self, *, period: int, regime_name: RegimeName) -> int:
        """Return the step at which `regime_name` decides in `period`.

        `step = period * n_stages + position of the regime's stage`, so without
        `stages` the step is the period. Use it to read `solution.values`.
        """
        return period * self._time.n_stages + stage_position(
            ages=self._time, regime=regime_name
        )

    def period_of_step(self, *, step: int) -> int:
        """Return the period of `step`, a key of `solution.values`."""
        return period_of_step(ages=self._time, step=step)

    def stage_of_step(self, *, step: int) -> StageName | None:
        """Return the name of the stage of `step`; `None` without `stages`."""
        return stage_of_step(ages=self._time, step=step)

    @property
    def user_regimes(self) -> frozendict[RegimeName, FinalizedUserRegime]:
        """Return the finalized regimes, in user vocabulary.

        Plain `lcm.regime.Regime` instances, complete (Koopmans aggregator
        injected, completeness validated), with model-level slots merged in and
        broadcast variables pruned. A regime reading a shock group lists the group
        in `shocks`, as declared, and has no state for its shocks. The regimes are
        in the field order of `regime_id_class`, whatever order `regimes` was
        written in.
        """
        if self._node_axis_adapter is None:
            return self._user_regimes
        return self._node_axis_adapter.present_regimes(regimes=self._user_regimes)

    _user_regimes: frozendict[RegimeName, FinalizedUserRegime]
    """The finalized regimes as the model runs them, node states of adapted
    shock groups included."""

    @property
    def _node_state_names(self) -> frozenset[StateName]:
        """Name the internal node states of adapted shocks; empty without them."""
        if self._node_axis_adapter is None:
            return frozenset()
        return frozenset(self._node_axis_adapter.processes)

    pruned_variables: frozendict[RegimeName, frozenset[str]]
    """Per regime, the broadcast states and actions pruned because no root
    computation of either phase reads them (directly or through a law of
    motion toward a reachable target that keeps them)."""

    reachability: ModelReachability
    """Static solution and simulation regime graphs."""

    initial_nodes: InitialNodes
    """Immutable admissible starts, keyed by the model's exact time coordinate."""

    @property
    def shocks(self) -> frozendict[ShockGroupName, ShockGroup]:
        """Return immutable model-level IID shock-group declarations."""
        if self._node_axis_adapter is not None:
            return self._node_axis_adapter.declared_groups
        return self._shock_registry.groups

    @property
    def _current_shock_names(self) -> frozenset[ShockName]:
        """Name the shocks realised before a choice; post-decision draws are not."""
        return frozenset(self._shock_registry.innovations).difference(
            name for names in self._post_decision_shocks.values() for name in names
        )

    _shock_registry: ShockRegistry
    """Named innovation identities and unpruned consumer/legacy declarations."""

    _node_axis_adapter: NodeAxisAdapter | None = None
    """Groups read by endogenous-grid regimes, solved on the node-state axis."""

    @property
    def graph(self) -> ModelGraph:
        """Return the immutable declared and effective model graph."""
        return self._graph

    _regimes: frozendict[RegimeName, Regime]
    """Canonical, processed regimes used by solve and simulate.

    Private: the canonical form is engine-internal. User code should read
    `user_regimes` (the boundary form supplied to the constructor).
    """

    enable_jit: bool = True
    """Whether to JIT-compile the functions of the internal regimes."""

    fixed_params: UserParams  # noqa: IMM002, IMM003 - the constructor's own copy of the caller's values
    """Parameters fixed at model initialization."""

    _params_template: ParamsTemplate
    """Template for the model parameters."""

    _query_periods_by_phase: frozendict[str, frozendict[RegimeName, tuple[int, ...]]]
    """Exact phase query dates retained independently of stored Full and actors."""

    _param_name_candidates: frozendict[RegimeName, frozendict[ReferenceName, str]]
    """Declared names and their categories, retained before variable pruning."""

    _post_decision_state_names: frozenset[str]
    """IID process states some regime reads only as their draw `next_<state>`.

    They are no states of that regime; an initial value given for one is dropped
    unless another regime keeps the state.
    """
    _shock_timing: frozendict[RegimeName, ShockTiming]
    """Per regime, which shocks carry an axis and which are integrated out."""
    _post_decision_shocks: frozendict[RegimeName, frozendict[StateName, _IIDProcess]]
    """Each regime's post-decision shocks, retained for path validation."""
    _process_code_reads: frozendict[
        RegimeName, frozendict[StateName, _ContinuousStochasticProcess]
    ]
    """Per regime, the processes whose node position `<name>_code` its readers take."""

    _execution: ResolvedExecution
    """Hardware-local facts both phases run under, resolved once at model build.

    Private: `execution_devices` is the public view of the device selection.
    """

    _constructor_inputs: _ModelConstructorInputs
    _declaration_preparation: _ModelDeclarationPreparation
    _generation_cache: CanonicalGenerationCache
    _declaration_fingerprint: str
    _sealed_numeric_roots: tuple[jax.Array, ...]
    """Actual device arrays consumed by the existing durable semantic walk."""

    """Runtime-only declaration custody before a genuine execution is installed."""

    _simulate_runtime_regimes: SharedCache[int, frozendict[RegimeName, Regime]]
    """Program executors shared by calls with the same outer agent shape."""

    _shock_path_runtime_regimes: SharedCache[
        tuple[
            int,
            frozenset[StateName],
            frozenset[StateName],
            str,
            frozenset[tuple[RegimeName, frozenset[QualifiedName]]],
        ],
        frozendict[RegimeName, Regime],
    ]
    """Runtime regimes reading supplied shocks, by shape and supplied names."""

    _simulate_entry_operations: ProfiledSimulationOperations
    """Entry and validation executable profiles; no call owners or admissions.

    Holds this model's user-law validation executables, so they are reused across
    its simulate calls and freed with it.
    """

    _simulate_compile_lock: threading.Lock
    """Serialize creation of runtime executors for each agent shape, and of the
    programs policy lookup derives from them."""

    _kept_parts_programs: KeptPartsPrograms
    """Lookup decisions publishing only some parts, derived once per source program
    and kept subset; released with the model."""

    _action_extent_programs: _ActionExtentPrograms
    """Lookup decisions streaming restricted action grids, derived once per source
    program and extents; released with the model."""

    @checked_first(_fail_if_model_entries_mistyped)
    @beartype(conf=MODEL_CONF)
    def __init__(
        self,
        *,
        description: str = "",
        ages: AgeGrid | None = None,
        n_periods: int | None = None,
        stages: Stages | None = None,
        regimes: Mapping[RegimeName, UserRegime],
        regime_id_class: type[DataclassInstance],
        shocks: Mapping[ShockGroupName, ShockGroup] = frozendict({}),
        enable_jit: bool = True,
        durable_identity: bool = True,
        fixed_params: UserParams = frozendict({}),
        derived_categoricals: Mapping[FunctionName, DiscreteGrid] = frozendict({}),
        functions: Mapping[FunctionName, FunctionEntry] = frozendict({}),
        constraints: Mapping[FunctionName, ConstraintEntry] = frozendict({}),
        output_only_functions: tuple[FunctionName, ...] = (),
        states: Mapping[StateName, StateEntry] = frozendict({}),
        state_transitions: Mapping[StateName, StateTransitionEntry] = frozendict({}),
        actions: Mapping[ActionName, ActionEntry] = frozendict({}),
        koopmans_aggregator: UserFunction = LinearAggregator(),
        certainty_equivalent: CertaintyEquivalent = LinearExpectation(),
        execution_config: ExecutionConfig = ExecutionConfig(),  # noqa: B008
        initial_nodes: UserInitialNodes,
        edges: DeclaredModelEdges,
        composite_states: Mapping[StateName, CompositeState] = frozendict({}),
    ) -> None:
        """Initialize the Model.

        Args:
            regimes: Mapping of regime names to user-provided `Regime`
                instances. Exposed as `self.user_regimes` after merging in
                any model-level `derived_categoricals`; the canonical processed
                form is exposed as `self._regimes`. The order in which the
                mapping is written carries no meaning: the model keeps the
                regimes in the field order of `regime_id_class`.
            ages: Age grid for the model. Supply exactly one of `ages` and
                `n_periods`.
            n_periods: Positive number of periods, indexed from zero. This mode
                has no age grid.
            stages: The decisions taken one after another within every period,
                as a tuple of (stage name, regime names) pairs in decision
                order. Each stage name must be unique.
                Every regime is in exactly one stage; agents start in
                their regime's stage, and an edge lands at its target's next
                occurrence, the first step of the target's stage after it.
                Stages of one period are linked without discounting. `period`
                and `age` are economic time in user functions and results, and
                the simulated frame gains a `stage` column. `None` means one
                stage per period. `self.n_periods` counts periods; `self.n_steps`
                and the solution count steps, the pairs of a period and a stage.
            description: Description of the model.
            regime_id_class: Dataclass mapping regime names to integer indices.
            shocks: Named IID shock groups, referenced by `Regime.shocks`. A
                regime that reads a group only as its draw `next_<shock>`
                integrates it out of the continuation and stores no axis for it.
                Runtime law slots use `params[group][slot]`, independently of
                ordinary regime parameters. Singleton GridSearch integrates the
                nodewise decision and replays fresh physical realizations.
            enable_jit: Whether to JIT-compile the functions of the internal
                regimes.
            durable_identity: Whether to require a persistable semantic identity.
                Set to `False` for local solve and simulate with this model instance.
            initial_nodes: Admissible starts as `InitialNodes(by_age=...)` or
                `InitialNodes(by_period=...)`, matching the model's clock. In a
                model with an age clock, a bare mapping from age selectors to
                regime names is the short form of `InitialNodes(by_age=...)`,
                e.g. `{25: ("single", "couple")}`. Published as normalized
                `self.initial_nodes`, which this argument accepts back; expanded pairs
                are in `self.graph.initial_nodes`. Required, with no default.
            edges: Mapping from source regime to destination regime to a source-time
                selector. Period models require explicit `Periods` or `PeriodRange`
                selectors. A bare mapping broadcasts to both phases; `Phased`
                declares perceived solve and realized simulation topology separately.
                The edge lands at the next period. A source with several
                destinations at some time maps to `Transition(targets=..., law=...)`,
                whose law chooses among them; a regime with no outgoing edges is
                terminal. Kept as declared, laws included, in `self.edges`, which
                this argument accepts back; stored as an immutable, validated
                graph in `self.graph`.
            fixed_params: Parameters that can be fixed at model initialization.
            derived_categoricals: Categorical grids for DAG function outputs
                not in states/actions. Broadcast to all regimes (merged with
                each regime's own `derived_categoricals`). Raises if a regime
                already has a conflicting entry.
            functions: Model-level functions, merged into every regime under
                the exactly-one-level rule (a name is defined at model level
                or regime level, never both; a regime-level `None` masks the
                model entry).
            constraints: Model-level constraints; same merge rule.
            output_only_functions: Functions retained solely for simulation
                reporting, in every regime that defines the name. Declare a
                name on the model or on its regime, never both.
            states: Model-level states; same merge rule. Broadcast states are
                pruned per regime by DAG reachability (see
                `pruned_variables`). Only states declared here may be named in
                `ExecutionConfig.sharded_states`.
            state_transitions: Model-level laws of motion; same merge rule.
            actions: Model-level actions; same merge rule and pruning.
            koopmans_aggregator: How every non-terminal regime combines current
                utility with the certainty equivalent into `Q`. Same
                all-or-nothing rule as `certainty_equivalent` below; terminal
                regimes never receive it.
            certainty_equivalent: How every non-terminal regime aggregates its
                continuation lottery. Unlike the mapping slots above this is a
                single value, so the rule is all-or-nothing rather than
                per-name: declare it here, or in every regime that has a
                continuation, never some of each. Terminal regimes never
                receive it.
            execution_config: Hardware-local controls every phase of this model
                runs under — the devices it may use, the states that carry a
                device axis, the per-device workspace budget, and fixed planner
                axis widths. Resolved once here and read by both `solve()` and
                `simulate()`; none of it enters the durable fingerprint.
            composite_states: Mapping of generated state names to
                `CompositeState` declarations. Each replaces the axes of its member
                states by one axis over the member tuples reachable from its start
                codes; user functions keep reading the members, and initial
                conditions name the members. At most one composite state.

        """
        ordered_regimes = _regimes_in_declared_order(
            regimes=frozendict(regimes), regime_id_class=regime_id_class
        )
        # Roles come from the declarations as written, before the engine turns
        # shocks into node states or factors and combines declared states.
        roles = declared_roles(
            regimes=ordered_regimes,
            states=frozendict(states),
            actions=frozendict(actions),
        )
        regimes, shocks, self._node_axis_adapter = adapt_declaration(
            regimes=ordered_regimes, shocks=frozendict(shocks)
        )
        self._constructor_inputs = _ModelConstructorInputs(
            description=description,
            ages=ages,
            n_periods=n_periods,
            stages=stages,
            regimes=ensure_containers_are_immutable(regimes),
            regime_id_class=regime_id_class,
            shocks=ensure_containers_are_immutable(shocks),
            enable_jit=enable_jit,
            durable_identity=durable_identity,
            fixed_params=_snapshot_parameter_values(
                ensure_containers_are_immutable(fixed_params)
            ),
            derived_categoricals=ensure_containers_are_immutable(derived_categoricals),
            functions=ensure_containers_are_immutable(functions),
            constraints=ensure_containers_are_immutable(constraints),
            output_only_functions=output_only_functions,
            states=ensure_containers_are_immutable(states),
            state_transitions=ensure_containers_are_immutable(state_transitions),
            actions=ensure_containers_are_immutable(actions),
            koopmans_aggregator=koopmans_aggregator,
            certainty_equivalent=certainty_equivalent,
            execution_config=execution_config,
            initial_nodes=initial_nodes,
            edges=edges,
            composite_states=ensure_containers_are_immutable(composite_states),
            _slot_order=ModelSlotOrder(
                states=tuple(states),  # noqa: MOR002 - public declaration boundary
                actions=tuple(actions),  # noqa: MOR002 - public declaration boundary
                constraints=tuple(constraints),  # noqa: MOR002 - public declaration boundary
            ),
        )
        inputs = self._constructor_inputs
        # Check the retained inputs before the declaration factory reads them.
        inputs.check_retained()
        prepared = self._init_declarations(
            model_order=inputs._slot_order,  # noqa: SLF001 - the model reads its own constructor record
            roles=roles,
            description=inputs.description,
            ages=inputs.ages,
            n_periods=inputs.n_periods,
            stages=inputs.stages,
            regimes=inputs.regimes,
            regime_id_class=inputs.regime_id_class,
            shocks=inputs.shocks,
            enable_jit=inputs.enable_jit,
            durable_identity=inputs.durable_identity,
            fixed_params=inputs.fixed_params,
            derived_categoricals=inputs.derived_categoricals,
            functions=inputs.functions,
            constraints=inputs.constraints,
            output_only_functions=inputs.output_only_functions,
            states=inputs.states,
            state_transitions=inputs.state_transitions,
            actions=inputs.actions,
            koopmans_aggregator=inputs.koopmans_aggregator,
            certainty_equivalent=inputs.certainty_equivalent,
            execution_config=inputs.execution_config,
            initial_nodes=inputs.initial_nodes,
            edges=inputs.edges,
            composite_states=inputs.composite_states,
        )
        self._declaration_preparation = prepared
        built_regimes, template = build_regimes_and_template(
            ages=self._time,
            user_regimes=self._user_regimes,
            regime_names_to_ids=self.regime_names_to_ids,
            enable_jit=prepared.enable_jit,
            fixed_params=prepared.fixed_params,
            params_already_consumed=prepared.params_already_consumed,
            prepared_structure=prepared.prepared_structure,
            phase_transitions=self.declared_transitions,
            execution=self._execution,
        )
        self._init_programs(regimes=built_regimes, template=template, prepared=prepared)
        self._init_seal()
        self._declaration_fingerprint = self._fingerprint_declarations()

    def _init_declarations(  # noqa: PLR0915
        self,
        *,
        model_order: ModelSlotOrder,
        roles: frozendict[RegimeName, RegimeRoles],
        description: str = "",
        ages: AgeGrid | None = None,
        n_periods: int | None = None,
        stages: Stages | None = None,
        regimes: frozendict[RegimeName, UserRegime],
        regime_id_class: type[DataclassInstance],
        shocks: frozendict[ShockGroupName, ShockGroup] = frozendict({}),
        enable_jit: bool = True,
        durable_identity: bool = True,
        fixed_params: UserParams = frozendict({}),
        derived_categoricals: frozendict[FunctionName, DiscreteGrid] = frozendict({}),
        functions: frozendict[FunctionName, FunctionEntry] = frozendict({}),
        constraints: frozendict[FunctionName, ConstraintEntry] = frozendict({}),
        output_only_functions: tuple[FunctionName, ...] = (),
        states: frozendict[StateName, StateEntry] = frozendict({}),
        state_transitions: frozendict[StateName, StateTransitionEntry] = frozendict({}),
        actions: frozendict[ActionName, ActionEntry] = frozendict({}),
        koopmans_aggregator: UserFunction = LinearAggregator(),
        certainty_equivalent: CertaintyEquivalent = LinearExpectation(),
        execution_config: ExecutionConfig = ExecutionConfig(),  # noqa: B008
        initial_nodes: UserInitialNodes,
        edges: DeclaredModelEdges,
        composite_states: frozendict[StateName, CompositeState] = frozendict({}),
    ) -> _ModelDeclarationPreparation:
        """Normalize real declarations; this boundary publishes no Model programs."""
        derived_categoricals = frozendict(derived_categoricals)
        # A composite state replaces its members by one generated state before
        # anything reads the regimes; a dense build supplies the member laws.
        regimes, self._composite_states, composite_consumed_params = (
            lower_composite_states(
                composite_states=frozendict(composite_states),
                regimes=frozendict(regimes),
                fixed_params=fixed_params,
                derived_categoricals=derived_categoricals,
                build_dense_model=lambda: Model(
                    description=description,
                    ages=ages,
                    n_periods=n_periods,
                    stages=stages,
                    regimes=regimes,
                    regime_id_class=regime_id_class,
                    shocks=shocks,
                    enable_jit=False,
                    durable_identity=False,
                    fixed_params=fixed_params,
                    derived_categoricals=derived_categoricals,
                    functions=functions,
                    constraints={
                        name: constraints[name] for name in model_order.constraints
                    },
                    output_only_functions=output_only_functions,
                    states={name: states[name] for name in model_order.states},
                    state_transitions=state_transitions,
                    actions={name: actions[name] for name in model_order.actions},
                    koopmans_aggregator=koopmans_aggregator,
                    certainty_equivalent=certainty_equivalent,
                    execution_config=execution_config,
                    initial_nodes=initial_nodes,
                    edges=edges,
                ),
            )
        )
        self.description = description
        self.durable_identity = durable_identity
        self._identity_process_id = os.getpid()
        self.ages = ages
        self._time = ModelTime.from_inputs(
            ages=ages,
            n_periods=n_periods,
            stages=stages,
            regime_names=frozenset(regimes),
        )
        self.fixed_params = ensure_containers_are_immutable(fixed_params)
        # The graph declares every regime transition: bind each source's law
        # from its edges before anything reads the regimes.
        self._edges = cast("ModelEdges", snapshot_transition_containers(edges))
        # The engine reads each joint normal declaration in its lowered form;
        # the caller's regimes keep the declarations as written.
        declared_shock_regimes = regimes
        regimes = frozendict(
            {
                name: regime.lower_joint_normal_processes()
                for name, regime in regimes.items()
            }
        )
        laws, graph_edges = bind_edge_laws(
            edges=self._edges, regimes=regimes, ages=self._time
        )
        # The transitions as declared, before any age selects among them: the
        # `edges` parameter template and its Series conversion read these.
        self._declared_transitions = collect_declared_transitions(self._edges)
        # A Markov state that declares a fixed component is carried as two states
        # (group and position within it) before anything else reads the regimes.
        (
            regimes,
            fixed_params,
            factored_states,
            state_transitions,
            factored_functions,
            self._fixed_component_splits,
        ) = factor_fixed_components(
            model_order=model_order,
            regimes=regimes,
            laws=laws,
            fixed_params={
                name: value
                for name, value in self.fixed_params.items()
                if name not in shocks
            },
            states=frozendict(states),
            state_transitions=frozendict(state_transitions),
            functions=frozendict(functions),
            constraints=frozendict(constraints),
            actions=frozendict(actions),
            derived_categoricals=derived_categoricals,
        )
        self.fixed_params = ensure_containers_are_immutable(
            {
                **fixed_params,
                **{
                    name: value
                    for name, value in self.fixed_params.items()
                    if name in shocks
                },
            }
        )
        self._simulate_runtime_regimes = SharedCache()
        self._shock_path_runtime_regimes = SharedCache()
        self._simulate_entry_operations = ProfiledSimulationOperations()
        self._simulate_compile_lock = threading.Lock()
        self._kept_parts_programs = SharedCache()
        self._action_extent_programs = SharedCache()
        # In-memory result provenance. Kept in pickle state so a model and a
        # result round-tripped together remain compatible, but deliberately not
        # presented as a durable model-content fingerprint.
        self._solution_model_instance_id = uuid.uuid4().hex
        self._generation_cache = CanonicalGenerationCache(
            capacity=_DECLARED_AUTHORITY_CACHE_SIZE
        )
        # Digests of full canonical params whose regime selection validated.
        # Validation is a pure function of the sealed model and these params,
        # so a repeat with identical params cannot raise; failures are never
        # recorded, so every invalid call raises afresh. An evicted digest is
        # validated again.
        self._validated_selection_params: SharedCache[str, bool] = SharedCache(
            max_entries=_VALIDATED_SELECTIONS
        )
        # Fusion verdicts read off compiled solve programs; warm solves reuse the
        # executables, so they reuse the verdicts instead of re-reading the HLO.
        self._gather_checks: GatherChecks = SharedCache()
        # Lowering keys contain specialization and layouts, never call operands.
        self._solve_executable_cache = ExecutableCache()
        # Immutable structural blueprints of earlier solves, keyed by abstract
        # schema; a warm solve binds one instead of resolving every program.
        self._structural_blueprints: StructuralBlueprintCache = (
            empty_structural_blueprints()
        )

        # The declared starts and Model.edges provide roots, support and laws.
        # One canonical coverage schedule carries the resulting solve demand
        # through pruning, validation and model-structure preparation; only
        # demanded laws are lowered to the engine's period-independent form.
        resolved_initial_nodes = resolve_initial_nodes(
            entries=initial_node_entries(
                initial_nodes=initial_nodes, kind=coordinate_kind(self._time)
            ),
            regime_names=frozenset(regimes),
            ages=self._time,
        )
        regime_id_errors = validate_category_class(regime_id_class)
        if regime_id_errors:
            msg = (
                "regime_id_class is not a valid category class. "
                f"{format_messages(regime_id_errors)}"
            )
            raise ModelInitializationError(msg)
        regime_names_to_ids = frozendict(
            {
                name: int(code)
                for name, code in get_category_codes(regime_id_class).items()
            }
        )
        if splits := self._fixed_component_splits:
            # The residual stays in place. Fixed components become broadcast
            # states in first declaration order across the regime ID axis.
            fixed_names = unique_in_order(
                tuple(
                    name
                    for regime_name in by_position(
                        items=regimes, position=regime_names_to_ids.__getitem__
                    )
                    for name in (
                        *model_order.states,
                        *declared_shock_regimes[regime_name].state_order,
                    )
                    if name in splits
                )
            )
            model_order = dataclasses.replace(
                model_order,
                states=(
                    *(
                        f"{name}_rest" if name in splits else name
                        for name in model_order.states
                    ),
                    *(f"{name}_fixed" for name in fixed_names),
                ),
            )
        model_slots = ModelSlots(
            functions=frozendict(factored_functions),
            constraints=frozendict(constraints),
            states=frozendict(factored_states),
            state_transitions=frozendict(state_transitions),
            actions=frozendict(actions),
        )
        validate_model_slots(model_slots=model_slots)
        merged_regimes, broadcast_variables = merge_model_slots(
            model_order=model_order,
            user_regimes=regimes,
            laws=laws,
            model_slots=model_slots,
            output_only_functions=output_only_functions,
        )
        merged_regimes, post_decision_shocks, shock_order = lower_post_decision_shocks(
            regimes=merged_regimes, laws=laws, groups=frozendict(shocks)
        )
        # A user function reads the period of the step the engine runs.
        clock_grids = (
            frozendict({"period": StageClock(n_stages=self._time.n_stages)})
            if self._time.n_stages > 1
            else frozendict()
        )
        self._shock_registry = create_shock_registry(
            shocks=frozendict(shocks),
            regimes=merged_regimes,
            legacy_regimes=declared_shock_regimes,
            model_states=frozendict(states),
            laws=laws,
            clock_grids=clock_grids,
            has_stages=bool(self._time.stages),
        )
        fixed_params, shock_consumed_params = bind_fixed_shock_params(
            registry=self._shock_registry, fixed_params=self.fixed_params
        )
        self.fixed_params = ensure_containers_are_immutable(fixed_params)
        declared_function_regimes = merged_regimes
        self._param_name_candidates = _get_param_name_candidates(merged_regimes)
        fail_if_an_age_specialized_function_is_misplaced(
            regimes=merged_regimes,
            edges=self._edges,
            koopmans_aggregator=koopmans_aggregator,
        )
        validate_time_declarations(regimes=merged_regimes, laws=laws, ages=self._time)
        validate_regimes(regimes=merged_regimes, laws=laws)
        validate_composition_action_targets(regimes=merged_regimes, laws=laws)
        linked, without_utility = validate_stages(
            regimes=merged_regimes,
            laws=laws,
            edges=graph_edges,
            time=self._time,
            shocks=frozendict(shocks),
            koopmans_aggregator=koopmans_aggregator,
        )
        # What each regime declares before demand prunes any: a declared law
        # reads these as variables at every horizon, never as parameters, and a
        # Series indexed by one keeps its labels.
        declared_edge_vocabulary = create_edge_vocabulary(
            user_regimes=merged_regimes, shocks=self._shock_registry.groups
        )
        self._declared_edge_vocabulary = declared_edge_vocabulary
        prepared_graph = prepare_graph(
            regimes=merged_regimes,
            laws=laws,
            edges=graph_edges,
            ages=self._time,
            initial_nodes=resolved_initial_nodes,
            fixed_params=frozendict(
                {
                    name: value
                    for name, value in self.fixed_params.items()
                    if name not in self.shocks
                }
            ),
            regime_order=tuple(
                by_position(
                    items=regime_names_to_ids, position=regime_names_to_ids.__getitem__
                )
            ),
        )
        merged_regimes, schedules = prepared_graph.regimes, prepared_graph.schedules
        self._cells_without_edges = prepared_graph.cells_without_edges
        # Lowering reads only the demanded periods, so a case no required
        # problem selects contributes no runtime argument or kernel. Its free
        # parameters keep their slots: the `edges` template reads the
        # declarations.
        demanded_transitions = lower_demanded_transitions(
            schedules=schedules,
            declared_transitions=prepared_graph.declarations,
            code_by_name=regime_names_to_ids,
            # The role check names the alias a state or action must carry.
            role_names=frozendict(
                {
                    name: frozenset(
                        variable for phase in by_phase.values() for variable in phase
                    )
                    for name, by_phase in roles.items()
                }
            ),
            n_stages=self._time.n_stages,
        )
        laws = frozendict(
            {
                name: bind_regime_law(
                    transition=transition,
                    gated_edges=prepared_graph.laws[name].gated_edges,
                )
                for name, transition in demanded_transitions.items()
            }
        )
        # A regime no agent visits owes its backward problem only, so none of
        # its simulate-side declarations is required.
        merged_regimes = frozendict(
            {
                name: (
                    regime
                    if schedules.simulation_context_periods_by_regime[name]
                    else project_onto_solve_phase(regime)
                )
                for name, regime in merged_regimes.items()
            }
        )
        discrete_names = declared_discrete_names(
            regimes=merged_regimes, derived_categoricals=derived_categoricals
        ) | frozenset(self._shock_registry.discrete_grids)
        pruned_regimes, self.pruned_variables = prune_broadcast_variables(
            current_iid_state_inputs=self._shock_registry.state_inputs_by_regime,
            user_regimes=merged_regimes,
            laws=laws,
            broadcast_variables=broadcast_variables,
            koopmans_aggregator=koopmans_aggregator,
            ages=self._time,
            active_periods_by_regime=schedules.context_periods_by_regime,
            visited_periods_by_regime=schedules.simulation_context_periods_by_regime,
            discrete_names=discrete_names,
        )
        # Every state left after pruning has its law, so each function of each
        # phase can be collected.
        fail_if_role_annotations_are_missing(
            koopmans_aggregator=koopmans_aggregator,
            composition_demand=demanded_composition_action_function_paths(
                regimes=pruned_regimes, schedules=schedules, ages=self._time
            ),
            shock_registry=self._shock_registry,
            roles=roles,
            regime_names=tuple(
                by_position(
                    items=regime_names_to_ids, position=regime_names_to_ids.__getitem__
                )
            ),
            regimes=pruned_regimes,
            laws=laws,
            # A function built per age or period is read where each phase first
            # evaluates it: simulation at the first period agents are there.
            coordinates=frozendict(
                {
                    name: frozendict(
                        {
                            "solve": specialization_coordinate_at(
                                ages=self._time, step=periods[0]
                            ),
                            "simulate": specialization_coordinate_at(
                                ages=self._time,
                                step=(
                                    schedules.simulation_context_periods_by_regime.get(
                                        name, ()
                                    )
                                    or periods
                                )[0],
                            ),
                        }
                    )
                    for name, periods in schedules.context_periods_by_regime.items()
                    if periods
                }
            ),
        )
        state_orders = frozendict(
            {name: regime.state_order for name, regime in pruned_regimes.items()}
        )
        pruned_regimes, post_decision_states = split_post_decision_states(
            user_regimes=pruned_regimes,
            discrete_names=discrete_names,
            laws=laws,
            koopmans_aggregator=koopmans_aggregator,
            ages=self._time,
            active_periods_by_regime=schedules.context_periods_by_regime,
            visited_periods_by_regime=schedules.simulation_context_periods_by_regime,
        )
        # A `Transition.roles` gate falls back to its target at the identity, over
        # the states pruning and the post-decision split leave the target.
        laws = complete_role_fallbacks(laws=laws, regimes=pruned_regimes)
        # Removal is regime-local; initialization preserves names another regime keeps.
        self._post_decision_state_names = frozenset(
            name for unread in post_decision_states.values() for name in unread
        )
        post_decision_shock_processes: frozendict[
            RegimeName, frozendict[StateName, _IIDProcess]
        ] = frozendict(
            {
                name: frozendict(
                    {
                        **post_decision_shocks.get(name, {}),
                        **post_decision_states.get(name, {}),
                    }
                )
                for name in post_decision_shocks.keys() | post_decision_states.keys()
            }
        )
        self._post_decision_shocks = post_decision_shock_processes
        post_decision_order = frozendict(
            {
                name: (
                    *(
                        state
                        for state in state_orders[name]
                        if state in post_decision_states.get(name, {})
                    ),
                    *shock_order.get(name, ()),
                )
                for name in post_decision_shock_processes
            }
        )
        self._shock_timing = _shock_timing(
            post_decision_order=post_decision_order,
            regimes=pruned_regimes,
            groups=shocks,
            post_decision_shocks=post_decision_shocks,
        )
        # A regime law reads the values of value grids as every user function
        # does; it still returns regime codes or probabilities.
        # A process law named in `fixed_params` means exactly what the same
        # value passed to the process constructor means, so it is bound into
        # the grid here — before any function is adapted to read a process's
        # node position, and before validation, structure preparation, and
        # entry-law synthesis, all of which ask whether a process's law is
        # known. What no process could take stays a runtime parameter and
        # reaches `build_regimes_and_template` unchanged.
        (
            pruned_regimes,
            residual_fixed_params,
            params_consumed_by_binder,
        ) = bind_fixed_process_laws(
            user_regimes=pruned_regimes,
            fixed_params={
                name: value
                for name, value in self.fixed_params.items()
                if name not in self.shocks
            },
        )
        value_grids_by_regime = bind_reading_regimes(
            value_grids=frozendict(
                {
                    **collect_adapter_grids(
                        regimes=pruned_regimes,
                        derived_categoricals=derived_categoricals,
                    ),
                    **self._shock_registry.discrete_grids,
                    **clock_grids,
                }
            ),
            regimes=pruned_regimes,
        )
        adapters: AdapterMemo = SharedCache()
        laws = adapt_regime_laws(
            laws=laws, value_grids_by_regime=value_grids_by_regime, adapters=adapters
        )
        finalized_regimes = finalize_regimes(
            user_regimes=pruned_regimes,
            laws=laws,
            derived_categoricals=derived_categoricals,
            koopmans_aggregator=koopmans_aggregator,
            certainty_equivalent=certainty_equivalent,
            value_grids_by_regime=value_grids_by_regime,
            adapters=adapters,
            linked=linked,
            without_utility=without_utility,
            has_stages=bool(self._time.stages),
            has_ages=coordinate_kind(self._time) == "age",
        )
        # The process states whose node position each regime's readers take,
        # so a supplied value off those nodes is refused before it is read.
        self._process_code_reads = process_code_reads(
            value_grids_by_regime=value_grids_by_regime, adapters=adapters
        )
        fail_if_a_fixed_entry_is_off_a_read_node(
            regimes=finalized_regimes,
            process_code_reads=self._process_code_reads,
        )
        self._user_regimes = finalized_regimes
        validate_regimes(regimes=self._user_regimes, laws=laws)
        validate_model_inputs(
            current_iid_helpers=self._shock_registry.helper_inputs_by_regime,
            current_iid_state_inputs=self._shock_registry.state_inputs_by_regime,
            user_regimes=self._user_regimes,
            laws=laws,
            regime_id_class=regime_id_class,
            broadcast_variables=broadcast_variables,
            ages=self._time,
            active_periods_by_regime=schedules.context_periods_by_regime,
            targets_by_phase=schedules.targets_by_phase,
            visited_periods_by_regime=schedules.simulation_context_periods_by_regime,
            removed_edge_reads=prepared_graph.removed_edge_reads,
            declared_function_regimes=declared_function_regimes,
            generated_function_names=frozendict(
                {
                    regime_name: frozenset(
                        name
                        for name, split in self._fixed_component_splits.items()
                        if regime_name in split.grids
                    )
                    for regime_name in self._user_regimes
                }
            ),
            declared_transitions=self._declared_transitions,
            shock_node_states=self._node_state_names,
        )
        # A validated category class lists its codes 0, 1, ... in field order.
        self.regime_names_to_ids = get_category_codes(regime_id_class)
        self._execution = resolve_execution_config(
            config=execution_config,
            visible_device_ids=visible_device_ids(),
            device_pool_limit_bytes=visible_device_pool_limits(),
            state_names=frozenset(factored_states)
            | frozenset(
                name for regime in self._user_regimes.values() for name in regime.states
            ),
            regime_names=frozenset(self._user_regimes),
        )
        _fail_if_a_sharded_state_is_pruned(
            user_regimes=self._user_regimes,
            pruned_variables=self.pruned_variables,
            sharded_states=self._execution.sharded_states,
        )
        continuous_sharded_state = _validate_sharded_state_capability(
            user_regimes=self._user_regimes,
            laws=laws,
            model_states=factored_states,
            sharded_states=self._execution.sharded_states,
        )
        self._execution = dataclasses.replace(
            self._execution, continuous_sharded_state=continuous_sharded_state
        )
        fail_if_invariant_blocking_route_is_unsupported(
            user_regimes=self._user_regimes,
            laws=laws,
            block_widths=self._execution.invariant_block_widths,
            sharded_states=self._execution.sharded_states,
            schedule=self._execution.invariant_block_schedule,
        )
        self._execution = _with_action_partition_ceilings(
            execution=self._execution, user_regimes=self._user_regimes, laws=laws
        )
        prepared_structure = prepare_model_structure(
            regime_names_by_id=self._regime_names_by_id,
            original_periods_by_regime=schedules.visited_periods_by_regime,
            composition_action_function_demand=demanded_composition_action_function_paths(
                regimes=self._user_regimes,
                schedules=schedules,
                ages=self._time,
            ),
            value_periods_by_regime=schedules.coverage_by_regime,
            query_periods_by_phase=schedules.query_periods_by_phase,
            user_regimes=self._user_regimes,
            laws=laws,
            ages=self._time,
            active_periods_by_regime=schedules.context_periods_by_regime,
            support_by_phase=schedules.support_by_phase,
            gated_source_periods=gated_source_periods(schedules=schedules),
            visited_periods_by_regime=schedules.acting_periods_by_regime,
            declared_transitions=self._declared_transitions,
            demanded_edge_laws=demanded_declared_laws(
                schedules=schedules,
                declared_transitions=prepared_graph.declarations,
            ),
            declared_edge_vocabulary=declared_edge_vocabulary,
            post_decision_order=post_decision_order,
            post_decision_shocks=post_decision_shock_processes,
            # The pruning candidates combine state and action names. Only the
            # model state slot establishes a state's diagnostic provenance.
            broadcast_variables=frozendict(
                {
                    regime_name: names.intersection(factored_states)
                    for regime_name, names in broadcast_variables.items()
                }
            ),
        )
        self._query_periods_by_phase = prepared_structure.query_periods_by_phase
        self.reachability = dataclasses.replace(
            prepared_structure.reachability,
            nodes=frozenset(
                (self._time.exact_values[period], name)
                for period, name in schedules.valued_nodes
            ),
            visited_nodes=frozenset(
                (self._time.exact_values[period], name)
                for period, name in schedules.visited_nodes
            ),
        )
        self._graph = ModelGraph(
            edges=graph_edges,
            initial_nodes=resolved_initial_nodes,
            reachability=self.reachability,
            pruned_edges=prepared_graph.pruned_edges,
            laws=laws,
            coordinate_kind=self._time.kind,
        )
        self._resolved_initial_nodes = resolved_initial_nodes
        self.initial_nodes = InitialNodes._from_pairs(  # noqa: SLF001
            pairs=resolved_initial_nodes,
            kind=self._time.kind,
        )
        prepared_structure = dataclasses.replace(
            prepared_structure, current_iid_bindings=self._shock_registry.bindings
        )
        return _ModelDeclarationPreparation(
            prepared_structure=prepared_structure,
            fixed_params=frozendict(
                {
                    name: value
                    for name, value in residual_fixed_params.items()
                    if name not in self.shocks
                }
            ),
            params_already_consumed=(
                params_consumed_by_binder
                | prepared_graph.consumed_param_keys
                | composite_consumed_params
                | shock_consumed_params
            ),
            targets_by_regime=schedules.targets_by_regime,
            execution_config=execution_config,
            enable_jit=enable_jit,
        )

    def _init_programs(
        self,
        *,
        regimes: frozendict[RegimeName, Regime],
        template: ParamsTemplate,
        prepared: _ModelDeclarationPreparation,
    ) -> None:
        """Install and seal real programs after the shared declaration preparation."""
        self._regimes = regimes
        self._params_template = template
        self._regimes = admit_invariant_blocking(
            user_regimes=self._user_regimes,
            regimes=self._regimes,
            laws=self._graph.laws,
            reachability=self.reachability,
            initial_nodes=self._resolved_initial_nodes,
            ages=self._time,
            fixed_component_splits=self._fixed_component_splits,
            block_widths=self._execution.invariant_block_widths,
            schedule=self._execution.invariant_block_schedule,
        )
        fail_if_gated_fallbacks_form_a_cycle(regimes=self._regimes, ages=self._time)
        fail_if_endogenous_grid_reads_a_clipped_grid(
            solvers=frozendict(
                (name, regime.solver) for name, regime in self._user_regimes.items()
            ),
            grids=frozendict(
                (
                    name,
                    (
                        *sorted(regime.solution.grids.items()),
                        *sorted(regime.simulation.grids.items()),
                    ),
                )
                for name, regime in self._regimes.items()
            ),
            targets_by_regime=frozendict(prepared.targets_by_regime),
        )
        # The axis names a width may fix are what the core programs declare, so
        # this is the first point at which the declaration can be checked at all.
        # Each phase contributes one collection of programs.
        fail_if_axis_widths_name_undeclared_axes(
            axis_widths=tuple(prepared.execution_config.axis_widths),
            program_collections=(
                _solve_programs(regimes=self._regimes),
                _simulation_programs(regimes=self._regimes),
            ),
        )
        fail_if_axis_widths_name_undeclared_axes(
            axis_widths=tuple(prepared.execution_config.axis_width_ceilings),
            program_collections=(
                _solve_programs(regimes=self._regimes),
                _simulation_programs(regimes=self._regimes),
            ),
            label="axis_width_ceilings",
        )
        fail_if_axis_widths_name_undeclared_axes(
            axis_widths=prepared.execution_config.covered_axes,
            program_collections=(
                _solve_programs(regimes=self._regimes),
                _simulation_programs(regimes=self._regimes),
            ),
            label="covered_axes",
        )
        fail_if_per_regime_widths_name_non_solve_axes(
            axis_widths_by_regime=self._execution.axis_widths_by_regime,
            solve_programs=_solve_programs(regimes=self._regimes),
        )
        self.member_names_to_ids = next(
            (regime.member_names_to_ids for regime in self._regimes.values()),
            frozendict({}),
        )
        self.enable_jit = prepared.enable_jit
        self.simulation_output_dtypes = _get_output_dtypes(
            user_regimes=self._user_regimes,
            shocks=self.shocks,
            regime_names_to_ids=self.regime_names_to_ids,
        )
        self._solution_param_projection: SolutionParamProjection = (
            solution_param_projection(self._regimes)
        )

    def _fingerprint_declarations(self) -> str:
        """Hash declared economics independently of call-owned program schemas."""
        if not self.durable_identity:
            return hashlib.sha256(
                (
                    "pylcm-ephemeral-declarations:" + self._solution_model_instance_id
                ).encode()
            ).hexdigest()
        return fingerprint_model_declarations(
            ages=self._time,
            user_regimes=self._user_regimes,
            laws=self._graph.laws,
            regime_names_to_ids=self.regime_names_to_ids,
            fixed_params=frozendict(
                {
                    name: regime.resolved_fixed_params
                    for name, regime in self._regimes.items()
                }
            ),
        )

    @staticmethod
    def _retain_prepared_generation_roots[A: SimulationEntryAllocations | None](
        *,
        array_writer: A,
        trees: tuple[PytreeValue, ...],
    ) -> A:
        """Keep completed preparation and solve outputs beside later producers."""
        if array_writer is not None:
            return array_writer.with_model_roots(
                roots=canonical_generation_roots(declarations=trees)
            )
        return array_writer

    def _generation_roots(self) -> tuple[PytreeValue, ...]:
        """Retain the actual static roots of both phases."""
        return canonical_generation_roots(
            declarations=(
                self._time.values,  # noqa: PD011 - TimeAxis numeric values
                self.regime_names_to_ids,
                self.fixed_params,
                self._regimes,
                self._sealed_numeric_roots,
            )
        )

    def _acquire_generation(
        self,
        *,
        flat_params: FlatParams,
        process_grid_resolver: ProcessGridResolver | None = None,
    ) -> CanonicalModelGeneration:
        """Acquire programs, authority and seal together under one cold-build lock."""
        self._check_identity_runtime()
        schema = canonical_parameter_schema(flat_params=flat_params)
        support = fingerprint_solution_support(
            regimes=self._regimes,
            flat_params=flat_params,
            process_grid_resolver=process_grid_resolver,
        )
        key = _semantic_fingerprint(
            (
                "pylcm-canonical-generation-v1",
                self._declaration_fingerprint,
                schema,
                support,
            )
        )

        def build() -> CanonicalModelGeneration:
            # Check the execution again after single-flight acquisition, before
            # any support factory can read callbacks.
            self._check_identity_runtime()
            return CanonicalModelGeneration(
                declaration_fingerprint=self._declaration_fingerprint,
                key=key,
                execution=self,
                roots=self._generation_roots(),
            )

        generation = self._generation_cache.acquire(key=key, factory=build)
        self._check_identity_runtime()
        return generation

    def _prepare_call[A: SimulationEntryAllocations | None](
        self,
        *,
        params: UserParams,
        array_writer: A,
        runtime_checks: bool = True,
        use_categorical_codes: bool = False,
    ) -> tuple[FlatParams, CanonicalModelGeneration, A]:
        """Canonicalize once, acquire once, then validate the same real programs."""
        self._check_identity_runtime()
        flat_params, array_writer = self._canonicalize_params(
            params=params,
            array_writer=array_writer,
            use_categorical_codes=use_categorical_codes,
        )
        array_writer = self._validate_canonical_params(
            flat_params=flat_params,
            array_writer=array_writer,
            runtime_checks=runtime_checks,
        )
        if array_writer is not None:
            # Admitted here, in the order the support fingerprint reads them, so
            # every later consumer reads sealed supports.
            array_writer = array_writer.with_process_supports(
                regimes=self._regimes, flat_params=flat_params
            )
        generation = self._acquire_generation(
            flat_params=flat_params,
            process_grid_resolver=(
                None if array_writer is None else array_writer.process_grid_resolver
            ),
        )
        return flat_params, generation, array_writer

    @property
    def edges(self) -> ModelEdges:
        """The edges exactly as declared in `Model(edges=...)`, laws included."""
        return self._edges

    def to_networkx(self, *, phase: Phase | None = None) -> _TemporalGraphBoundary:
        """Return an independent temporal regime graph as a NetworkX DiGraph.

        Nodes use exact age/regime or period/regime keys. Select solve or
        simulate when their temporal graphs differ. This view is distinct from
        the immutable model.graph declaration and contains no same-period edges.
        Conversion does not solve the model or prepare execution.
        """
        return digraph(model=self, phase=phase)

    def get_declarations(self) -> ModelDeclarations:
        """Return resolved graph declarations and their declared function inputs.

        Read the model's construction metadata without evaluating callbacks,
        rebuilding factories, compiling programs, solving or simulating. This
        view needs no runtime parameters. Each phase retains its own full domains.

        Returns:
            A read-only declaration view with schema version 1.
        """
        return _get_model_declarations(
            structure=self._declaration_preparation.prepared_structure,
            graph=self.graph,
            n_steps=self.n_steps,
            declared_regimes=self.user_regimes,
        )

    @property
    def declared_transitions(
        self,
    ) -> frozendict[Phase, frozendict[RegimeName, Transition]]:
        """Each source declared as a `Transition`, by phase and source.

        - Edges declared for both phases give both phases the same `Transition`.
        - `Phased` edges give each phase the `Transition` that phase declares.

        A `Transition` declared with `targets` is returned as declared. One whose
        law names its targets is returned with the targets derived from that law
        and its gates in that phase, each at its exact source ages; its law and
        gates are the declared objects. A source without a `Transition` in a
        phase is absent from that phase. `model.graph.laws` holds each law as
        bound to the graph.
        """
        edges = self._edges
        phase_edges: dict[Phase, PhaseEdges] = (
            {"solve": edges.solve, "simulate": edges.simulate}
            if isinstance(edges, Phased)
            else {"solve": edges, "simulate": edges}
        )
        graph_edges = {
            "solve": self._graph.edges.solve,
            "simulate": self._graph.edges.simulate,
        }
        return frozendict(
            {
                phase: frozendict(
                    {
                        source: (
                            declaration
                            if declaration.targets is not None
                            else dataclasses.replace(
                                declaration,
                                targets={
                                    target: (
                                        Periods(
                                            values=tuple(
                                                int(age) for age in sorted(source_ages)
                                            )
                                        )
                                        if self.ages is None
                                        else tuple(sorted(source_ages))
                                    )
                                    for target, source_ages in graph_edges[phase][
                                        source
                                    ].items()
                                },
                            )
                        )
                        for source, declaration in declared.items()
                        if isinstance(declaration, Transition)
                    }
                )
                for phase, declared in phase_edges.items()
            }
        )

    @property
    def execution_devices(self) -> tuple[int, ...]:
        """Return the ids of the devices this model runs on, ascending."""
        return self._execution.device_ids

    def _init_seal(self) -> None:
        """Fix the model's identity and record its callable bindings.

        Durable identity walks the declared callables and records their bindings.
        Local identity uses the model instance token and an empty binding seal.
        """
        if not self.durable_identity:
            identity = f"pylcm-ephemeral:{self._solution_model_instance_id}"
            self._model_structure_fingerprint = hashlib.sha256(
                identity.encode()
            ).hexdigest()
            self._sealed_bindings = SealedBindings(bindings=())
            self._sealed_numeric_roots = ()
            return
        numeric_roots: list[jax.Array] = []
        try:
            structure = fingerprint_model_structure(
                ages=self._time,
                regimes=self._regimes,
                user_regimes=self._user_regimes,
                laws=self._graph.laws,
                regime_names_to_ids=self.regime_names_to_ids,
                array_recorder=numeric_roots.append,
                shock_groups=self.shocks,
                shock_fixed_params=_float_role_identity(
                    fixed_params=frozendict(
                        {
                            name: value
                            for name, value in self.fixed_params.items()
                            if name in self.shocks
                        }
                    ),
                    roles=self._shock_registry.param_roles,
                ),
            )
        except (TypeError, ValueError) as error:
            msg = (
                "The model has no durable identity, so it cannot be built: a "
                "solution it produced could not be told apart from one of a model "
                f"with different semantics. {error}"
            )
            raise ModelInitializationError(msg) from error
        self._model_structure_fingerprint: str = structure.digest
        self._sealed_bindings: SealedBindings = SealedBindings(
            bindings=structure.bindings
        )
        self._sealed_numeric_roots = tuple(numeric_roots)

    def _check_identity_runtime(self) -> None:
        """Check the binding seal or the ephemeral model's originating process."""
        if not self.durable_identity and self._identity_process_id != os.getpid():
            raise UnsupportedOperationError(
                "An ephemeral model cannot be used in another process. "
                "Build a new model and solve it there."
            )
        self._sealed_bindings.fail_if_moved()

    def _fail_if_ephemeral_operation(self, *, operation: str) -> None:
        """Require durable identity for public period archives."""
        if not self.durable_identity:
            msg = (
                f"Public {operation} cannot use an ephemeral model. Build the model "
                "with durable_identity=True, or use ordinary local solve()/simulate()."
            )
            raise UnsupportedOperationError(msg)

    def __repr__(self) -> str:
        """Summarize the model; mention pruning when any regime was pruned.

        Per regime with shocks, name those carrying an axis because something
        reads their current value, and those read only as their draw
        `next_<shock>` and integrated out of the continuation.
        """
        n_pruned = sum(1 for names in self.pruned_variables.values() if names)
        pruned_part = (
            f", {n_pruned} regimes with pruned variables (see `.pruned_variables`)"
            if n_pruned
            else ""
        )
        timing = "; ".join(
            f"{regime_name}: "
            + ", ".join(
                f"{kind}=[{', '.join(names)}]"
                for kind, names in (("axis", axis), ("integrated", integrated))
                if names
            )
            for regime_name, (axis, integrated) in self._shock_timing.items()
            if axis or integrated
        )
        shock_part = f", shocks={{{timing}}}" if timing else ""
        return (
            f"Model(n_regimes={len(self._user_regimes)}, "
            f"n_periods={self.n_periods}{pruned_part}{shock_part})"
        )

    def __getstate__(self) -> _PickledModel:
        """Return the attributes a restored model needs.

        Leaves out runtime executors, the lookup programs derived from them and
        their lock, declared-authority state, the parameter projection, the
        creating process, the published initial nodes, and sealed bindings that
        name this process's namespaces and closure cells. `__setstate__` rebuilds
        them.
        """
        return _PickledModel(
            description=self.description,
            durable_identity=self.durable_identity,
            _time=self._time,
            _solution_model_instance_id=self._solution_model_instance_id,
            _model_structure_fingerprint=self._model_structure_fingerprint,
            _regimes=self._regimes,
            _constructor_inputs=self._constructor_inputs,
            _declaration_preparation=self._declaration_preparation,
            ages=self.ages,
            fixed_params=self.fixed_params,
            _edges=self._edges,
            _declared_transitions=self._declared_transitions,
            _fixed_component_splits=self._fixed_component_splits,
            _composite_states=self._composite_states,
            _declared_edge_vocabulary=self._declared_edge_vocabulary,
            _cells_without_edges=self._cells_without_edges,
            _post_decision_state_names=self._post_decision_state_names,
            _shock_timing=self._shock_timing,
            _post_decision_shocks=self._post_decision_shocks,
            _process_code_reads=self._process_code_reads,
            pruned_variables=self.pruned_variables,
            _user_regimes=self._user_regimes,
            regime_names_to_ids=self.regime_names_to_ids,
            _execution=self._execution,
            reachability=self.reachability,
            _query_periods_by_phase=self._query_periods_by_phase,
            _graph=self._graph,
            _shock_registry=self._shock_registry,
            _params_template=self._params_template,
            _param_name_candidates=self._param_name_candidates,
            member_names_to_ids=self.member_names_to_ids,
            enable_jit=self.enable_jit,
            simulation_output_dtypes=self.simulation_output_dtypes,
            _node_axis_adapter=self._node_axis_adapter,
        )

    def __setstate__(self, state: _PickledModel) -> None:
        """Restore transient state and reseal the model in this process.

        Durable models retain their saved structure digest and result compatibility.
        Ephemeral models receive a fresh identity for results made in this process.
        Resealing records the bindings read by this process's copies of the callables.
        """
        self.__dict__.update(state)
        self._resolved_initial_nodes = self.graph.initial_nodes
        self.initial_nodes = InitialNodes._from_pairs(  # noqa: SLF001
            pairs=self._resolved_initial_nodes,
            kind=self._time.kind,
        )
        if not self.durable_identity:
            self._solution_model_instance_id = uuid.uuid4().hex
        self._identity_process_id = os.getpid()
        self._simulate_runtime_regimes = SharedCache()
        self._shock_path_runtime_regimes = SharedCache()
        self._simulate_entry_operations = ProfiledSimulationOperations()
        self._simulate_compile_lock = threading.Lock()
        self._kept_parts_programs = SharedCache()
        self._action_extent_programs = SharedCache()
        self._generation_cache = CanonicalGenerationCache(
            capacity=_DECLARED_AUTHORITY_CACHE_SIZE
        )
        self._gather_checks = SharedCache()
        self._solve_executable_cache = ExecutableCache()
        self._structural_blueprints = empty_structural_blueprints()
        self._validated_selection_params = SharedCache(
            max_entries=_VALIDATED_SELECTIONS
        )
        self._solution_param_projection = solution_param_projection(self._regimes)
        self._init_seal()
        self._declaration_fingerprint = self._fingerprint_declarations()
        if self.durable_identity:
            self._model_structure_fingerprint = state["_model_structure_fingerprint"]

    def _declared_solution_authority[A: SimulationEntryAllocations | None](
        self,
        *,
        flat_params: FlatParams,
        process_grid_resolver: ProcessGridResolver | None = None,
        validation_materializer: A,
    ) -> tuple[SolutionAuthority, A]:
        """Return the model-owned solution authority for these parameters.

        Declared authority depends on parameters only through the grid support
        and the shape of every parameter leaf, so it is built once per distinct
        support and shared by every solve and every consumed result with that
        support. The few most recently used supports stay cached. The entry
        owner comes back holding what a first build placed.
        """
        return self._acquire_generation(
            flat_params=flat_params,
            process_grid_resolver=process_grid_resolver,
        ).declared_authority(
            flat_params=flat_params,
            process_grid_resolver=process_grid_resolver,
            materializer=validation_materializer,
        )

    def _params_fingerprint(self, *, flat_params: FlatParams) -> str:
        """Digest the canonical parameters a solution depends on."""
        return fingerprint_flat_params(
            project_solution_params(
                flat_params=flat_params,
                regimes=self._regimes,
                projection=self._solution_param_projection,
            )
        )

    def _model_fingerprint(
        self,
        *,
        flat_params: FlatParams,
        process_grid_resolver: ProcessGridResolver | None = None,
    ) -> str:
        """Digest the model identity under these parameters."""
        return fingerprint_model(
            ages=self._time,
            regimes=self._regimes,
            user_regimes=self._user_regimes,
            laws=self._graph.laws,
            regime_names_to_ids=self.regime_names_to_ids,
            flat_params=flat_params,
            structure=self._model_structure_fingerprint,
            projection=self._solution_param_projection,
            process_grid_resolver=process_grid_resolver,
        )

    def _program_fingerprint(
        self,
        *,
        flat_params: FlatParams,
        process_grid_resolver: ProcessGridResolver | None = None,
    ) -> str:
        """Digest the model facts every lowered solve program depends on."""
        return _semantic_fingerprint(
            (
                fingerprint_model_programs(
                    ages=self._time,
                    regimes=self._regimes,
                    user_regimes=self._user_regimes,
                    laws=self._graph.laws,
                    regime_names_to_ids=self.regime_names_to_ids,
                    flat_params=flat_params,
                    structure=self._model_structure_fingerprint,
                    process_grid_resolver=process_grid_resolver,
                ),
                # The model's fingerprint leaves it out: a stored solution can be
                # read under either arithmetic.
                self._execution.arithmetic,
            )
        )

    def get_params_template(self) -> UserFacingParamsTemplate:
        """Get a human-readable params template.

        Return a nested dict showing which parameters each function in each
        regime expects. The `edges` branch lists each edge parameter at its
        declaration path, the most specific level, in declared order: sources and
        targets in regime-id order, a gate's routes in its source's member order,
        and a fallback's states in its reference regime's `state_order`. Any single
        level may supply a slot instead: the declaration path,
        `params["edges"][source][arg]`, or the model level. Each call returns a
        fresh copy of plain dicts that the caller may fill in.

        Referenced current-IID groups add direct `template[group][slot]`
        annotations. Fixed group slots are omitted.

        """
        template: dict[str, UserFacingRegimeParamsTemplate] = {
            regime_name: {
                name: {arg: _readable_template(node) for arg, node in branch.items()}
                for name, branch in regime_template.items()
            }
            for regime_name, regime_template in self._params_template.items()
        }
        if EDGES in template:
            template[EDGES] = _edges_in_declared_order(
                edges=template[EDGES],
                regimes=self._user_regimes,
                regime_order=by_position(
                    items=frozenset(self.regime_names_to_ids),
                    position=self.regime_names_to_ids.__getitem__,
                ),
                transitions=self._declared_transitions,
            )
        finalized_candidates = _get_param_name_candidates(self._user_regimes)
        for regime_name, regime in self._user_regimes.items():
            for name, branch in template[regime_name].items():
                state = regime.states.get(name)
                is_imputation = isinstance(state, Phased) and callable(state.solve)
                if is_imputation or name not in {
                    *regime.states,
                    *regime.actions,
                    "taste_shocks",
                }:
                    _note_near_miss_params(
                        template=branch,
                        candidates=(
                            self._param_name_candidates[regime_name]
                            | finalized_candidates[regime_name]
                        ),
                    )
        group_templates = {
            name: {
                slot: value
                for slot, value in slots.items()
                if slot not in cast("UserParams", self.fixed_params.get(name, {}))
            }
            for name, slots in self._shock_registry.params_template.items()
        }
        return {**template, **group_templates}

    @beartype(conf=PARAMS_CONF)
    def validate_transitions(
        self, *, params: UserParams, use_categorical_codes: bool = False
    ) -> None:
        """Run the solve's transition preflight without backward induction.

        Process parameters and check regime probabilities, stochastic state laws,
        transition-local joint supports and probabilities, and that deterministic
        laws of discrete states stay on their grids at feasible cells, over their
        active periods and phase grids. The first failure raises with the same
        diagnostic as ``solve(runtime_checks=True)``; valid laws return ``None``.
        Checks are always enabled. A law that cannot be numerically validated is
        reported as a warning. Exterior next states on every continuous state
        grid are counted and logged as in a ``log_level="debug"`` solve. This does
        not validate utilities, solver outputs or continuous next-state finiteness.

        Args:
            params: Model parameters compatible with ``get_params_template()``.
            use_categorical_codes: Whether a `pd.Series` level named by a discrete
                variable in `params` holds integer codes. By default it holds the
                labels of a category class or the numbers of a grid declared with
                `values`.
        """
        self._check_identity_runtime()
        flat_params, generation, _ = self._prepare_call(
            params=params,
            array_writer=None,
            use_categorical_codes=use_categorical_codes,
        )
        self = generation.execution  # noqa: PLW0642 - bind the remaining call to its acquired real programs
        with naming_cells_without_edges(self._cells_without_edges):
            validate_transitions(
                regimes=self._regimes,
                flat_params=flat_params,
                ages=self._time,
                logger=get_call_logger(log_level="debug", runtime_checks=True),
                process_grid_resolver=None,
                memory=self._transition_memory(flat_params=flat_params),
                producers=self._simulate_entry_operations,
            )

    def _transition_memory(
        self,
        *,
        flat_params: FlatParams,
    ) -> SimulationMemory | None:
        """Return the budgeted owner admitting this call's transition checks."""
        return transition_preflight_memory(
            execution=self._execution,
            producers=self._simulate_entry_operations,
            flat_params=flat_params,
            regimes=self._regimes,
            regime_names_to_ids=self.regime_names_to_ids,
            ages=self._time,
        )

    @beartype(conf=PARAMS_CONF)
    def solve(
        self,
        *,
        params: UserParams,
        log_level: LogLevel,
        runtime_checks: bool = True,
        retention: ResultRetention = ResultRetention.VALUES_AND_REPLAY,
        max_compilation_workers: int | None = None,
        log_path: str | Path | None = None,
        log_keep_n_latest: int = 3,
        period_capture: PeriodCapture | None = None,
        use_categorical_codes: bool = False,
    ) -> SolutionResult:
        """Solve the model into a labelled, model-authoritative result.

        The default keeps replay artifacts so every built-in solver decision can be
        replayed by ``simulate(solution=result)``. ``retention`` affects only
        artifacts kept after the solve; continuations required during backward
        induction are always produced and consumed. Numerical validation is controlled
        by ``runtime_checks`` independently of output verbosity.

        An in-memory result is bound to this model instance and the exact canonical
        parameter values used here. Metadata also carries a durable model fingerprint;
        after save/load, an equivalent fresh model validates that fingerprint instead
        of the producing instance token.

        The returned result's value arrays are complete on return: the call blocks
        until every period's value leaf has finished computing, so a wall-clock
        measurement around ``solve`` covers the whole value computation. No other
        artefact is waited on — retained replay artifacts, diagnostic snapshots and
        anything written to ``log_path`` may still be in flight when ``solve``
        returns, and are only guaranteed complete once they are themselves read.

        Args:
            params: Model parameters compatible with ``get_params_template()``.
            log_level: Console verbosity.
            runtime_checks: Validate computed numbers and raise on failure. Model
                construction and parameter schema validation always run.
            retention: Post-solve artifacts to retain.
            max_compilation_workers: Maximum threads for parallel XLA compilation.
            log_path: Optional directory for diagnostic snapshots.
            log_keep_n_latest: Maximum snapshots to retain on disk.
            period_capture: Optional atomic selected-period inputs and references.
                Requires actual GPU buffer-assignment metadata before publishing
                the selected entry; unsupported runtime metadata is refused.
            use_categorical_codes: Whether a `pd.Series` level named by a discrete
                variable in `params` holds integer codes. By default it holds the
                labels of a category class or the numbers of a grid declared with
                `values`.

        Returns:
            An immutable labelled result containing values, metadata, retained replay
            and diagnostic artifacts, plus explicit artifact-omission reasons.
        """
        if period_capture is not None:
            self._fail_if_ephemeral_operation(operation="period_capture")
        self._check_identity_runtime()
        if self._solves_block_major and log_path is not None:
            msg = (
                "log_path snapshots of a block-major solve would hold every value "
                "at once. Omit log_path, or keep the default "
                "InvariantBlockSchedule.PERIOD_MAJOR."
            )
            raise ExecutionPlanningError(msg)
        log = get_logger(log_level=log_level, runtime_checks=runtime_checks)
        call_id = new_call_id()
        with solve_phase(name="public_solve", logger=log, call_id=call_id):
            with solve_phase(name="params_validation", logger=log, call_id=call_id):
                flat_params, generation, _ = self._prepare_call(
                    params=params,
                    array_writer=None,
                    runtime_checks=runtime_checks,
                    use_categorical_codes=use_categorical_codes,
                )
                self = generation.execution  # noqa: PLW0642 - bind the remaining call to its acquired real programs
                with naming_cells_without_edges(self._cells_without_edges):
                    validate_transitions(
                        regimes=self._regimes,
                        flat_params=flat_params,
                        ages=self._time,
                        logger=log,
                        memory=self._transition_memory(flat_params=flat_params),
                        producers=self._simulate_entry_operations,
                    )
            result, _ = self._solve_from_flat_params(
                flat_params=flat_params,
                solve_parameter_views=frozendict({}),
                retained_input_arrays=(),
                validation_materializer=None,
                generation=generation,
                params=params,
                log=log,
                retention=retention,
                max_compilation_workers=max_compilation_workers,
                log_path=log_path,
                log_keep_n_latest=log_keep_n_latest,
                call_id=call_id,
                period_capture=None
                if period_capture is None
                else prepare_period_capture(
                    request=period_capture,
                    regimes=self._regimes,
                    execution=self._execution,
                    enable_jit=self.enable_jit,
                    model_fingerprint=self._model_fingerprint(flat_params=flat_params),
                    params_fingerprint=self._params_fingerprint(
                        flat_params=flat_params
                    ),
                ),
            )
            # Device work dispatched by backward induction can still be in flight
            # here; its completion belongs to a named phase, not the residual.
            with solve_phase(name="result_readiness", logger=log, call_id=call_id):
                solved = result.values  # noqa: PD011
                if isinstance(solved, ValueStore):
                    solved._block_until_ready()  # noqa: SLF001
        if self._node_axis_adapter is not None:
            return self._node_axis_adapter.present_solution(result=result)
        return result

    def replay_period(
        self,
        *,
        directory: Path,
        params: UserParams,
        source_identity: Mapping[str, str],
        require_reference: bool = True,
    ) -> CapturedPeriodReplay:
        """Replay one captured period after binding it to this fresh public model.

        Model, grids, parameters, source, runtime and execution identities must
        agree before compilation. Recorded layouts, widths, optimized HLO and
        compiler admission must agree before dispatch. An entry-only capture
        requires `require_reference=False` and cannot establish parity.
        GPU replay requires actual serialized buffer-assignment metadata.
        Missing runtime metadata is refused before selected-period dispatch.
        Output and numerical checks follow the recorded call policy. Captures
        without that policy must be recaptured with this runtime.
        """
        self._fail_if_ephemeral_operation(operation="replay_period")
        self._check_identity_runtime()
        # Keep parameter schema validation here. Replay applies optional
        # numerical selection checks only after binding the captured policy.
        flat_params, generation, _ = self._prepare_call(
            params=params, array_writer=None, runtime_checks=False
        )
        self = generation.execution  # noqa: PLW0642 - bind the remaining call to its acquired real programs
        return replay_public_period(
            directory=Path(directory),
            flat_params=flat_params,
            regimes=self._regimes,
            ages=self._time,
            execution=self._execution,
            enable_jit=self.enable_jit,
            source_identity=frozendict(source_identity),
            model_fingerprint=self._model_fingerprint(flat_params=flat_params),
            params_fingerprint=self._params_fingerprint(flat_params=flat_params),
            require_reference=require_reference,
            validate_selection=functools.partial(
                self._validate_regime_selection, flat_params=flat_params
            ),
        )

    @beartype(conf=PARAMS_CONF)
    def lower_period_candidate(
        self,
        *,
        params: UserParams,
        log_level: LogLevel,
        candidate: PeriodCandidate,
        retention: ResultRetention = ResultRetention.VALUES_AND_REPLAY,
    ) -> LoweredPeriodCandidate:
        """Lower an exact primary production candidate without compiling it.

        Use the same sealed bindings, canonical parameters, transition policy,
        solution authority and solver checks as `solve`, then resolve its full
        retained graph and lower just the requested ranked primary. No fallback
        variant is substituted. Block-major and eager schedules are unsupported.

        The initial diagnostic identity profile requires a CPU source checkout
        with its matching installed native payload. Source/runtime byte hashing
        runs only on this diagnostic route. The returned raw unoptimized IR and
        immutable manifest retain no executable or live arrays. Preparation may
        initialize a backend and allocate zero templates; this is not a memory
        admission or backend-free operation.

        Args:
            params: Parameters accepted by `solve`.
            log_level: Console verbosity; runtime checks remain enabled.
            candidate: Exact regime, period, core and ranked axis widths.
            retention: The ordinary solve's artifact retention policy.

        Returns:
            Owned StableHLO bytes and immutable diagnostic descriptors.
        """
        self._check_identity_runtime()
        if self._solves_block_major or not self.enable_jit:
            raise ExecutionPlanningError(
                "Candidate lowering requires the period-major JIT solve schedule."
            )
        log = get_logger(log_level=log_level)
        flat_params, generation, _ = self._prepare_call(
            params=params, array_writer=None
        )
        self = generation.execution  # noqa: PLW0642 - bind the remaining call to its acquired real programs
        validate_transitions(
            regimes=self._regimes,
            flat_params=flat_params,
            ages=self._time,
            logger=log,
            process_grid_resolver=None,
            memory=self._transition_memory(flat_params=flat_params),
            producers=self._simulate_entry_operations,
        )
        preparation, _ = self._prepare_solution(
            flat_params=flat_params,
            generation=generation,
            log=log,
            retention=retention,
            process_grid_resolver=None,
            call_id=None,
            validation_materializer=None,
        )
        check_solver_params(
            regimes=self._regimes, flat_params=flat_params, materializer=None
        )
        check_pareto_weights(
            regimes=self._regimes,
            flat_params=flat_params,
            ages=self._time,
            process_grid_resolver=None,
        )
        return lower_period_candidate(
            candidate=candidate,
            regimes=self._regimes,
            flat_params=flat_params,
            ages=self._time,
            execution=self._execution,
            retention=retention,
            persistable_artifact_refs=preparation.persistable_artifact_refs,
            program_fingerprint=preparation.program_fingerprint,
            authority=frozendict(
                {
                    "model_identity": preparation.model_fingerprint,
                    "program_identity": preparation.program_fingerprint,
                    "parameter_identity": self._params_fingerprint(
                        flat_params=flat_params
                    ),
                    "artifact_refs": describe_lowering_value(
                        preparation.persistable_artifact_refs
                    ),
                }
            ),
            logger=log,
        )

    def _solve_from_flat_params[A: SimulationEntryAllocations | None](
        self,
        *,
        flat_params: FlatParams,
        generation: CanonicalModelGeneration | None = None,
        solve_parameter_views: frozendict[RegimeName, FlatParams] = frozendict({}),
        params: UserParams,
        log: logging.Logger,
        retention: ResultRetention,
        max_compilation_workers: int | None,
        log_path: str | Path | None,
        log_keep_n_latest: int,
        retained_input_arrays: _RetainedInputArrays = (),
        validation_materializer: A,
        process_grid_resolver: ProcessGridResolver | None = None,
        call_id: CallId | None = None,
        period_capture: CaptureContext | None = None,
    ) -> tuple[SolutionResult, A]:
        """Build the canonical public result from processed parameters.

        Under disk value storage the solve writes its values to an archive of
        its own in the storage directory, which records how far the solve got
        as it goes. The archive is completed once the result is built. The
        entry owner comes back holding what the solve's checks placed.
        """
        value_archive = self._open_value_archive(
            flat_params=flat_params, blocked=self._solves_block_major
        )
        result, validation_materializer = self._solve_into(
            flat_params=flat_params,
            generation=generation,
            solve_parameter_views=solve_parameter_views,
            params=params,
            log=log,
            retention=retention,
            max_compilation_workers=max_compilation_workers,
            log_path=log_path,
            log_keep_n_latest=log_keep_n_latest,
            retained_input_arrays=retained_input_arrays,
            validation_materializer=validation_materializer,
            process_grid_resolver=process_grid_resolver,
            call_id=call_id,
            period_capture=period_capture,
            value_archive=value_archive,
        )
        if value_archive is not None:
            value_archive.complete(solution=result)
        return result, validation_materializer

    def _open_value_archive(
        self, *, flat_params: FlatParams, blocked: bool
    ) -> StreamedSolutionArchive | BlockedSolutionArchive | None:
        """Open the archive a solve writes its values to under disk value storage.

        The archive holds, from its creation, the facts about the solve that an
        incomplete archive records. `None` under any other value storage.
        """
        if self._execution.value_storage_kind != "disk":
            return None
        dtype = "float64" if jax.config.read("jax_enable_x64") else "float32"
        fingerprint = self._params_fingerprint(flat_params=flat_params)
        return (BlockedSolutionArchive if blocked else StreamedSolutionArchive)(
            directory=cast("Path", self._execution.value_storage),
            name=f"solution-{uuid.uuid4().hex}",
            record=frozendict(
                {
                    "dtype": dtype,
                    "params_fingerprint": fingerprint,
                    "pylcm_version": PYLCM_VERSION,
                    "pylcm_commit": pylcm_commit(),
                }
            ),
            budget_bytes=self._execution.device_memory_bytes,
        )

    def _solve_into[A: SimulationEntryAllocations | None](
        self,
        *,
        flat_params: FlatParams,
        generation: CanonicalModelGeneration | None = None,
        solve_parameter_views: frozendict[RegimeName, FlatParams] = frozendict({}),
        params: UserParams,
        log: logging.Logger,
        retention: ResultRetention,
        max_compilation_workers: int | None,
        log_path: str | Path | None,
        log_keep_n_latest: int,
        retained_input_arrays: _RetainedInputArrays = (),
        validation_materializer: A,
        process_grid_resolver: ProcessGridResolver | None = None,
        call_id: CallId | None = None,
        period_capture: CaptureContext | None = None,
        value_archive: StreamedSolutionArchive | BlockedSolutionArchive | None = None,
    ) -> tuple[SolutionResult, A]:
        """Solve and assemble the result, writing values to `value_archive` if given.

        The declared solution authority is the model's, shared across solves
        with the same grid support; the solve's generated replay facts are
        bound into a copy that belongs to this result alone. Under the
        block-major schedule every component is solved and retained on the
        host before the result is assembled. The entry owner comes back
        holding what the authority and the solve's checks placed.
        """
        preparation, validation_materializer = self._prepare_solution(
            flat_params=flat_params,
            generation=generation,
            log=log,
            retention=retention,
            process_grid_resolver=process_grid_resolver,
            call_id=call_id,
            validation_materializer=validation_materializer,
        )
        if value_archive is not None:
            value_archive.describe(model_fingerprint=preparation.model_fingerprint)
        if self._solves_block_major:
            schedule, validation_materializer = self._component_schedule(
                preparation=preparation,
                codes=None,
                flat_params=flat_params,
                solve_parameter_views=solve_parameter_views,
                log=log,
                max_compilation_workers=max_compilation_workers,
                process_grid_resolver=process_grid_resolver,
                call_id=call_id,
                value_archive=cast("BlockedSolutionArchive | None", value_archive),
                validation_materializer=validation_materializer,
            )
            retained = schedule.run()
            return self._finish_solution(
                validation_materializer=validation_materializer,
                preparation=preparation,
                internal_result=_VALUES_RETAINED_ON_THE_HOST,
                flat_params=flat_params,
                log=log,
                call_id=call_id,
                component_values=retained,
                process_grid_resolver=process_grid_resolver,
            )
        internal_result, validation_materializer = self._solve_compiled(
            flat_params=flat_params,
            solve_parameter_views=solve_parameter_views,
            program_fingerprint=preparation.program_fingerprint,
            params=params,
            log=log,
            log_path=log_path,
            log_keep_n_latest=log_keep_n_latest,
            max_compilation_workers=max_compilation_workers,
            retain_replay=preparation.retention is ResultRetention.VALUES_AND_REPLAY,
            retain_all_artifacts=preparation.retain_all_persistable,
            persistable_artifact_refs=preparation.persistable_artifact_refs,
            collect_solver_diagnostics=True,
            retained_input_arrays=retained_input_arrays,
            validation_materializer=validation_materializer,
            process_grid_resolver=process_grid_resolver,
            call_id=call_id,
            period_capture=period_capture,
            value_archive=cast("StreamedSolutionArchive | None", value_archive),
        )
        return self._finish_solution(
            validation_materializer=validation_materializer,
            preparation=preparation,
            internal_result=internal_result,
            flat_params=flat_params,
            log=log,
            call_id=call_id,
            process_grid_resolver=process_grid_resolver,
        )

    @property
    def _solves_block_major(self) -> bool:
        """Whether this model solves one invariant component at a time."""
        return (
            self._execution.invariant_block_schedule
            is InvariantBlockSchedule.BLOCK_MAJOR
        )

    def _prepare_solution[A: SimulationEntryAllocations | None](
        self,
        *,
        flat_params: FlatParams,
        generation: CanonicalModelGeneration | None = None,
        log: logging.Logger,
        retention: ResultRetention,
        process_grid_resolver: ProcessGridResolver | None,
        call_id: CallId | None,
        validation_materializer: A,
    ) -> tuple[_SolutionPreparation, A]:
        """Resolve the authority and identities one solve's result is bound to.

        The entry owner comes back holding what a first authority build placed.
        """
        with solve_phase(name="authority_fingerprint", logger=log, call_id=call_id):
            if generation is None:
                generation = self._acquire_generation(
                    flat_params=flat_params,
                    process_grid_resolver=process_grid_resolver,
                )
            if generation.execution is not self:
                raise RuntimeError("Solution preparation received different programs.")
            generation.execution._check_identity_runtime()  # noqa: SLF001 - canonical generation owns this private lifecycle handoff
            declared_authority, validation_materializer = generation.declared_authority(
                flat_params=flat_params,
                process_grid_resolver=process_grid_resolver,
                materializer=validation_materializer,
            )
            retain_all_persistable = (
                retention is ResultRetention.ALL_PERSISTABLE_ARTIFACTS
            )
            persistable_artifact_refs = selected_persistable_artifact_refs(
                regimes=self._regimes,
                authority=declared_authority,
                retention=retention,
            )
            model_fingerprint = self._model_fingerprint(
                flat_params=flat_params, process_grid_resolver=process_grid_resolver
            )
        return (
            _SolutionPreparation(
                generation=generation,
                retention=retention,
                declared_authority=declared_authority,
                retain_all_persistable=retain_all_persistable,
                persistable_artifact_refs=persistable_artifact_refs,
                model_fingerprint=model_fingerprint,
                program_fingerprint=self._program_fingerprint(
                    flat_params=flat_params,
                    process_grid_resolver=process_grid_resolver,
                ),
            ),
            validation_materializer,
        )

    def _finish_solution[A: SimulationEntryAllocations | None](
        self,
        *,
        preparation: _SolutionPreparation,
        internal_result: BackwardInductionResult,
        flat_params: FlatParams,
        log: logging.Logger,
        call_id: CallId | None,
        process_grid_resolver: ProcessGridResolver | None = None,
        component_values: RetainedComponentValues | None = None,
        validation_materializer: A,
    ) -> tuple[SolutionResult, A]:
        """Assemble the public result of one solve's engine outputs.

        The entry owner comes back holding the result's roots and what the
        assembly placed.
        """
        with solve_phase(name="result_assembly", logger=log, call_id=call_id):
            validation_materializer = self._retain_prepared_generation_roots(
                array_writer=validation_materializer, trees=(internal_result,)
            )
            authority, validation_materializer = bind_generated_solution_authority(
                authority=preparation.declared_authority,
                array_copier=validation_materializer,
                internal_result=internal_result,
                regimes=self._regimes,
                flat_params=flat_params,
            )
            return build_solution_result(
                internal_result=internal_result,
                retention=preparation.retention,
                regimes=self._regimes,
                regime_names=self._regime_names_by_id,
                user_regimes=self._user_regimes,
                n_steps=self.n_steps,
                model_instance_id=self._solution_model_instance_id,
                params_fingerprint=self._params_fingerprint(flat_params=flat_params),
                model_fingerprint=preparation.model_fingerprint,
                durable_identity=self.durable_identity,
                authority=authority,
                array_copier=validation_materializer,
                generation=preparation.generation,
                component_values=component_values,
                flat_params=flat_params,
                process_grid_resolver=process_grid_resolver,
                device_memory_bytes=self._execution.device_memory_bytes,
            )

    def _component_schedule[A: SimulationEntryAllocations | None](
        self,
        *,
        preparation: _SolutionPreparation,
        codes: tuple[int, ...] | None,
        flat_params: FlatParams,
        solve_parameter_views: frozendict[RegimeName, FlatParams] = frozendict({}),
        log: logging.Logger,
        max_compilation_workers: int | None,
        process_grid_resolver: ProcessGridResolver | None,
        call_id: CallId | None,
        value_archive: BlockedSolutionArchive | None = None,
        validation_materializer: A,
    ) -> tuple[ComponentSchedule, A]:
        """Prepare the block-major schedule of one solve; nothing is solved yet.

        The schedule comes with the entry owner, which holds what the solver's
        parameter checks placed.

        Under disk value storage each code is solved with host storage and the
        retention writes its blocks to `value_archive`.

        Each component runs the solve engine with the arguments the
        period-major solve passes, on the component view of the regimes. The
        arrays a budgeted simulation keeps alive beside it are given to each
        component's solve, since they grow with the simulated codes. With `codes` the
        schedule solves those codes alone and publishes no result; `None`
        solves every code.
        """
        with solve_phase(name="solver_param_checks", logger=log, call_id=call_id):
            validation_materializer = check_solver_params(
                regimes=self._regimes,
                flat_params=flat_params,
                materializer=validation_materializer,
            )
            check_pareto_weights(
                regimes=self._regimes,
                flat_params=flat_params,
                ages=self._time,
                process_grid_resolver=process_grid_resolver,
            )
        (state_name,) = self._execution.invariant_block_widths
        schedule = ComponentSchedule(
            regimes=self._regimes,
            regime_names=self._regime_names_by_id,
            n_steps=self.n_steps,
            state_name=state_name,
            flat_params=flat_params,
            device_ids=self._execution.device_ids,
            process_grid_resolver=process_grid_resolver,
            budget_bytes=self._execution.device_memory_bytes,
            solve=functools.partial(
                solve,
                flat_params=flat_params,
                solve_parameter_views=solve_parameter_views,
                ages=self._time,
                program_fingerprint=preparation.program_fingerprint,
                logger=log,
                enable_jit=self.enable_jit,
                execution=(
                    dataclasses.replace(self._execution, value_storage="host")
                    if self._execution.value_storage_kind == "disk"
                    else self._execution
                ),
                collect_solver_diagnostics=True,
                max_compilation_workers=max_compilation_workers,
                retain_replay=preparation.retention
                is ResultRetention.VALUES_AND_REPLAY,
                retain_all_artifacts=preparation.retain_all_persistable,
                persistable_artifact_refs=preparation.persistable_artifact_refs,
                process_grid_resolver=process_grid_resolver,
                call_id=call_id,
                gather_checks=self._gather_checks,
            ),
            executable_cache=self._solve_executable_cache,
            logger=log,
            codes=codes,
            archive=value_archive,
        )
        return schedule, validation_materializer

    def _solve_compiled[A: SimulationEntryAllocations | None](
        self,
        *,
        flat_params: FlatParams,
        solve_parameter_views: frozendict[RegimeName, FlatParams] = frozendict({}),
        program_fingerprint: str,
        params: UserParams,
        log: logging.Logger,
        log_path: str | Path | None,
        log_keep_n_latest: int,
        max_compilation_workers: int | None,
        retain_replay: bool = True,
        retain_all_artifacts: bool = False,
        persistable_artifact_refs: frozenset[ArtifactRef] = frozenset(),
        collect_solver_diagnostics: bool = False,
        retained_input_arrays: _RetainedInputArrays = (),
        validation_materializer: A,
        process_grid_resolver: ProcessGridResolver | None = None,
        call_id: CallId | None = None,
        period_capture: CaptureContext | None = None,
        value_archive: StreamedSolutionArchive | None = None,
    ) -> tuple[BackwardInductionResult, A]:
        """Run backward induction, persisting a diagnostic snapshot when warranted.

        `program_fingerprint` is the identity of the model being solved without
        its solve-time parameter values, and enters every executable's
        compilation key.

        Returns the named backward-induction outputs: value-function arrays and
        each regime's published per-period simulation policy. Simulation
        policies are retained only when `retain_replay` is true, and only for
        regimes whose declared simulation route reads one. With `log_path` set, a
        snapshot is written at `log_level="debug"` for every completed solve.
        Checked NaN failures save a partial snapshot at any output level.
        `_enforce_retention` caps snapshots at `log_keep_n_latest`. The outputs
        come with the entry owner, which holds what the parameter checks placed.
        """
        with solve_phase(name="solver_param_checks", logger=log, call_id=call_id):
            validation_materializer = check_solver_params(
                regimes=self._regimes,
                flat_params=flat_params,
                materializer=validation_materializer,
            )
            check_pareto_weights(
                regimes=self._regimes,
                flat_params=flat_params,
                ages=self._time,
                process_grid_resolver=process_grid_resolver,
            )
        if validation_materializer is not None:
            retained_input_arrays = (
                *retained_input_arrays,
                *validation_materializer.solve_input_roots(),
            )
        try:
            internal_result = solve(
                flat_params=flat_params,
                solve_parameter_views=solve_parameter_views,
                ages=self._time,
                regimes=self._regimes,
                program_fingerprint=program_fingerprint,
                logger=log,
                enable_jit=self.enable_jit,
                execution=self._execution,
                collect_solver_diagnostics=collect_solver_diagnostics,
                max_compilation_workers=max_compilation_workers,
                retain_replay=retain_replay,
                retain_all_artifacts=retain_all_artifacts,
                persistable_artifact_refs=persistable_artifact_refs,
                retained_input_arrays=retained_input_arrays,
                process_grid_resolver=process_grid_resolver,
                call_id=call_id,
                gather_checks=self._gather_checks,
                period_capture=period_capture,
                structural_blueprints=self._structural_blueprints,
                value_archive=value_archive,
                executable_cache=self._solve_executable_cache,
            )
        except InvalidValueFunctionError as exc:
            regime = self._user_regimes.get(exc.regime_name or "")
            if regime is not None and (
                hint := _segment_envelope_capacity_hint(solver=regime.solver)
            ):
                exc.add_note(hint)
            if log_path is not None and exc.partial_solution is not None:
                snap_dir = _save_solve_snapshot(
                    model=self,
                    params=params,
                    period_to_regime_to_V_arr=exc.partial_solution,
                    log_path=Path(log_path),
                    log_keep_n_latest=log_keep_n_latest,
                )
                exc.add_note(f"Snapshot saved to {snap_dir}")
            raise
        if log_path is not None and log.isEnabledFor(logging.DEBUG):
            with solve_phase(name="solve_snapshot", logger=log, call_id=call_id):
                _save_solve_snapshot(
                    model=self,
                    params=params,
                    period_to_regime_to_V_arr=internal_result.value_functions,
                    log_path=Path(log_path),
                    log_keep_n_latest=log_keep_n_latest,
                )
        return internal_result, validation_materializer

    def _runtime_regimes_for_shape(
        self, *, compile_batch_size: int
    ) -> frozendict[RegimeName, Regime]:
        """Return the call-local regime copies sharing this shape's executor.

        The runtime binds only the model's regimes and execution, never a
        generation's grid points or other values, so every parameter set shares
        one runtime, and with it one set of compiled programs, per shape.
        """
        key = compile_batch_size
        with self._simulate_compile_lock:
            return self._simulate_runtime_regimes.get_or_build(
                key=key,
                build=lambda: bind_simulation_runtime(
                    regimes=self._regimes,
                    execution=self._execution,
                    enable_jit=self.enable_jit,
                ),
            )

    def _shock_path_regimes_for_shape(
        self,
        *,
        compile_batch_size: int,
        supplied_paths: frozenset[StateName],
        node_axis_shocks: frozenset[StateName],
        flat_params: FlatParams,
    ) -> frozendict[RegimeName, Regime]:
        """Return the runtime regimes with transitions reading the supplied shocks.

        Bound once per shape, supplied shock names and parameter names, so calls
        differing only in path values reuse one set of compiled programs.
        """
        regimes = self._runtime_regimes_for_shape(compile_batch_size=compile_batch_size)
        supplied = supplied_paths | node_axis_shocks
        if not supplied:
            return regimes
        param_names = kernel_param_names(regimes=regimes, params=flat_params)
        targeted = supplied_paths if self._time.n_stages > 1 else frozenset()
        key = (
            compile_batch_size,
            supplied,
            targeted,
            canonical_parameter_schema(flat_params=flat_params),
            frozenset(param_names.items()),
        )
        with self._simulate_compile_lock:
            return self._shock_path_runtime_regimes.get_or_build(
                key=key,
                build=lambda: bind_shock_path_programs(
                    regimes=regimes,
                    supplied=supplied,
                    targeted_supplied_states=targeted,
                    param_names=param_names,
                ),
            )

    def _open_entry_allocations(
        self,
        *,
        params: UserParams,
        inputs: EntryCallerInputs,
        solution: SolutionResultBoundary | None,
        random_roots: tuple[PRNGKey, ...] = (),
        data_roots: tuple[jax.Array, ...] = (),
    ) -> SimulationEntryAllocations | None:
        """Own a budgeted public call's original inputs, solution and model roots.

        Refuses an already-infeasible existing residency before any conversion.
        Without a budget, returns `None` and the eager path is unchanged.
        """
        entry_inputs = capture_simulation_entry_inputs(
            execution=self._execution,
            params=params,
            initial_conditions=inputs,
            solution=solution,
            random_roots=random_roots,
            data_roots=data_roots,
        )
        if entry_inputs is None:
            return None
        return SimulationEntryAllocations(
            operations=self._simulate_entry_operations,
            original_inputs=entry_inputs,
            solution=solution,
            model_roots=self._generation_roots(),
            retained_generation_roots=self._generation_cache.roots,
            devices=placed_devices_for_ids(
                submesh_device_ids=(), visible_device_ids=self._execution.device_ids
            ),
            budget_bytes=cast("int", self._execution.device_memory_bytes),
        )

    def _resolve_solution_result[A: SimulationEntryAllocations | None](
        self,
        *,
        solution: SolutionResultBoundary,
        flat_params: FlatParams,
        entry_allocations: A,
        process_grid_resolver: ProcessGridResolver | None = None,
        generation: CanonicalModelGeneration | None = None,
    ) -> tuple[_ResolvedSolution, A]:
        """Resolve one labelled result into engine replay inputs.

        The entry owner comes back holding the resolved inputs it copied.

        A call that already acquired its generation passes it, so the call's
        support is fingerprinted once.

        A result this instance built in this process is consumed by reference:
        the engine reads the buffers its solve allocated, after checking that
        the parameters agree and that every replay artifact its routes require
        is present. Any other result — restored from an archive, produced by
        another instance, or copied — is copied into private buffers and
        validated against model authority exactly once; the resolved inputs are
        remembered on the result, so a later simulation with the same model and
        parameters is a lookup.
        """
        if type(solution) is not SolutionResult:
            msg = "SolutionResult has the wrong exact container type."
            raise InvalidSimulationInputError(msg)
        if not self.durable_identity and (
            type(solution.metadata) is not SolutionMetadata
            or solution.metadata.source is not SolutionSource.IN_MEMORY
            or solution.metadata.durable_identity is not False
            or not _same_exactly_typed(
                actual=solution.metadata.model_instance_id,
                expected=self._solution_model_instance_id,
            )
        ):
            raise InvalidSimulationInputError(
                "An ephemeral solution belongs to its originating model and runtime."
            )
        expected_fingerprint = self._params_fingerprint(flat_params=flat_params)
        selected_generation = (
            self._acquire_generation(
                flat_params=flat_params,
                process_grid_resolver=process_grid_resolver,
            )
            if generation is None
            else generation
        )
        memo_key = (
            _semantic_fingerprint(
                (self._solution_model_instance_id, selected_generation.key)
            ),
            expected_fingerprint,
        )
        remembered = solution._consumed_views.get(memo_key)  # noqa: SLF001
        if remembered is not None:
            return remembered, entry_allocations
        engine_view = solution._engine_view  # noqa: SLF001
        if (
            type(engine_view) is OwnedSolutionView
            and engine_view.model_instance_id == self._solution_model_instance_id
            and solution.metadata.durable_identity is self.durable_identity
        ):
            if engine_view.params_fingerprint != expected_fingerprint:
                msg = (
                    "SolutionResult metadata is incompatible with this model: "
                    "params_fingerprint does not match the canonical simulation "
                    "params."
                )
                raise InvalidSimulationInputError(msg)
            producing = engine_view.generation
            if producing is not None:
                selected = selected_generation
                if producing.key != selected.key:
                    raise InvalidSimulationInputError(
                        "Owned solution canonical generation does not match this "
                        "call's parameter schemas and support."
                    )
                producing.execution._check_identity_runtime()  # noqa: SLF001 - canonical generation owns this private lifecycle handoff
                self = producing.execution  # noqa: PLW0642 - bind the remaining call to its acquired real programs
            resolved = self._consume_owned_solution(
                solution=solution,
                engine_view=engine_view,
                flat_params=flat_params,
                process_grid_resolver=process_grid_resolver,
            )
        elif entry_allocations is None:
            resolved, _ = self._consume_foreign_solution(
                solution=solution,
                flat_params=flat_params,
                expected_fingerprint=expected_fingerprint,
                process_grid_resolver=process_grid_resolver,
                entry_allocations=None,
            )
        else:
            # A failed copy never returns the value holding its private copies.
            resolved, entry_allocations = self._consume_foreign_solution(
                solution=solution,
                flat_params=flat_params,
                expected_fingerprint=expected_fingerprint,
                process_grid_resolver=process_grid_resolver,
                entry_allocations=entry_allocations,
            )
            entry_allocations = entry_allocations.with_solution(
                solution=solution,
                resolved_inputs=resolved,
            ).without_foreign_copies()
        return (
            solution._consumed_views.get_or_build(  # noqa: SLF001
                key=memo_key, build=functools.partial(_published, value=resolved)
            ),
            entry_allocations,
        )

    def _consume_owned_solution(
        self,
        *,
        solution: SolutionResult,
        engine_view: OwnedSolutionView,
        flat_params: FlatParams,
        process_grid_resolver: ProcessGridResolver | None = None,
    ) -> _ResolvedSolution:
        """Read a result this instance built, by reference, after the replay checks."""
        self._check_solution_result_replay_policies(
            solution=solution,
            authority=engine_view.authority,
            # The check reads the stored policies, not device copies of them.
            policies=stored_form(engine_view.simulation_policies),
            values=engine_view.values,
        )
        replay_artifacts = engine_view.replay_artifacts

        def owned_payload(
            *, ref: ArtifactRef, authority: ArtifactAuthority
        ) -> ArtifactPayload:
            del authority
            return replay_artifacts[ref]

        external_readers = self._build_external_replay_readers(
            solution=solution,
            metadata=solution.metadata,
            authority=engine_view.authority,
            flat_params=flat_params,
            replay_payload=owned_payload,
            process_grid_resolver=process_grid_resolver,
        )
        return (
            engine_view.values,  # noqa: PD011
            engine_view.simulation_policies,
            external_readers,
        )

    def _consume_foreign_solution[A: SimulationEntryAllocations | None](
        self,
        *,
        solution: SolutionResult,
        flat_params: FlatParams,
        expected_fingerprint: str,
        process_grid_resolver: ProcessGridResolver | None = None,
        entry_allocations: A,
    ) -> tuple[_ResolvedSolution, A]:
        """Copy and validate a result from elsewhere against model authority.

        An entry owner admits every upload and copy, native archive values
        included, and comes back holding them.
        """
        if entry_allocations is not None:
            _fail_if_a_budgeted_foreign_solution_needs_unprofiled_copies(
                regimes=self._regimes,
                regime_order=by_position(
                    items=frozenset(self._regimes),
                    position=self.regime_names_to_ids.__getitem__,
                ),
                note=self._execution.device_memory_cap_note(),
            )
            self._fail_if_another_instances_result(solution=solution)
        solution, entry_allocations = self._snapshot_solution_envelope(
            solution=solution, entry_allocations=entry_allocations
        )
        metadata = solution.metadata
        (
            authority,
            values,
            solution,
            entry_allocations,
        ) = self._check_solution_result_structure(
            solution=solution,
            metadata=metadata,
            flat_params=flat_params,
            expected_fingerprint=expected_fingerprint,
            process_grid_resolver=process_grid_resolver,
            entry_allocations=entry_allocations,
        )
        policies, entry_allocations = self._check_solution_result_artifacts(
            solution=solution,
            authority=authority,
            values=values,
            entry_allocations=entry_allocations,
        )

        replay_store = solution.replay_artifacts
        budgeted = entry_allocations is not None

        def validated_payload(
            *, ref: ArtifactRef, authority: ArtifactAuthority
        ) -> ArtifactPayload:
            # Only a regime with an external replay route asks for a payload, and
            # a call with an entry owner was refused above for every such regime:
            # these copies have no owner.
            if budgeted:
                raise ExecutionPlanningError(
                    "A budgeted foreign solution has no admitted external replay "
                    "payload."
                )
            materialized = replay_store._materialize_from_template_snapshot(  # noqa: SLF001
                ref=ref,
                template_snapshot=snapshot_artifact_template_declaration(
                    authority=authority, array_copier=None
                )[0],
                array_copier=None,
            )[0]
            return _canonicalize_artifact_payload(
                payload=materialized, authority=authority, array_copier=None
            )[0]

        external_readers = self._build_external_replay_readers(
            solution=solution,
            metadata=metadata,
            authority=authority,
            flat_params=flat_params,
            replay_payload=validated_payload,
            process_grid_resolver=process_grid_resolver,
        )
        return (
            (
                values,
                policies,
                external_readers,
            ),
            entry_allocations,
        )

    def _check_solution_result_structure[A: SimulationEntryAllocations | None](
        self,
        *,
        solution: SolutionResult,
        metadata: SolutionMetadata,
        flat_params: FlatParams,
        expected_fingerprint: str,
        process_grid_resolver: ProcessGridResolver | None = None,
        entry_allocations: A,
    ) -> tuple[
        SolutionAuthority,
        PeriodToRegimeToVArr,
        SolutionResult,
        A,
    ]:
        """Validate outer structure, then create the one canonical payload snapshot.

        The entry owner comes back holding every upload and copy of the snapshot.
        """
        self._check_solution_result_metadata(
            metadata=metadata,
            expected_fingerprint=expected_fingerprint,
            expected_model_fingerprint=self._model_fingerprint(
                flat_params=flat_params, process_grid_resolver=process_grid_resolver
            ),
        )
        declared_authority, entry_allocations = self._declared_solution_authority(
            flat_params=flat_params,
            process_grid_resolver=process_grid_resolver,
            validation_materializer=entry_allocations,
        )
        try:
            authority, entry_allocations = snapshot_solution_authority(
                authority=bind_declared_solution_authority(
                    authority=declared_authority,
                    artifact_descriptors=frozendict(metadata.artifact_descriptors),
                    regimes=self._regimes,
                    flat_params=flat_params,
                    budgeted=entry_allocations is not None,
                ),
                array_copier=entry_allocations,
            )
        except (BeartypeCallHintViolation, TypeError, ValueError) as error:
            raise InvalidSimulationInputError(
                f"Model solution authority cannot be bound to this result: {error}"
            ) from error
        expected_descriptors = authority.artifact_descriptors
        if not _same_exact_artifact_contract(
            actual=metadata.artifact_descriptors,
            expected=expected_descriptors,
        ):
            raise InvalidSimulationInputError(
                "SolutionResult artifact descriptors differ from model authority."
            )
        expected_coverage = frozenset(authority.values)
        value_store = solution.values  # noqa: PD011
        expected_periods = {period for period, _regime_name in expected_coverage}
        actual_periods = set(value_store)
        if actual_periods != expected_periods:
            missing = tuple(sorted(expected_periods - actual_periods))
            unexpected = tuple(sorted(actual_periods - expected_periods))
            msg = (
                "SolutionResult value period coverage is incompatible with this "
                f"model: missing={missing}, unexpected={unexpected}."
            )
            raise InvalidSimulationInputError(msg)
        actual_coverage = frozenset(cast("ValueStore", value_store)._entries)  # noqa: SLF001
        self._check_solution_result_coverage(
            actual_coverage=actual_coverage,
            expected_coverage=expected_coverage,
            label="value",
        )
        self._check_solution_result_coverage(
            actual_coverage=frozenset(metadata.value_schemas),
            expected_coverage=expected_coverage,
            label="value schema",
        )
        self._check_solution_result_artifact_coordinates(
            solution=solution,
            metadata=metadata,
            expected_coverage=expected_coverage,
            authority=authority,
        )
        persistable_artifact_refs = selected_persistable_artifact_refs(
            regimes=self._regimes, authority=authority, retention=metadata.retention
        )
        self._check_solution_result_present_artifact_semantics(
            solution=solution,
            metadata=metadata,
            authority=authority,
            persistable_artifact_refs=persistable_artifact_refs,
        )
        self._check_solution_result_omission_semantics(
            solution=solution,
            metadata=metadata,
            authority=authority,
            persistable_artifact_refs=persistable_artifact_refs,
        )
        try:
            retained_continuations, entry_allocations = snapshot_artifact_store(
                store=solution.retained_continuations,
                authorities=authority.artifacts,
                array_copier=entry_allocations,
                host_uploads=True,
            )
            replay_artifacts, entry_allocations = snapshot_artifact_store(
                store=solution.replay_artifacts,
                authorities=authority.artifacts,
                array_copier=entry_allocations,
                host_uploads=True,
            )
            auxiliary_artifacts, entry_allocations = snapshot_artifact_store(
                store=solution.auxiliary_artifacts,
                authorities=authority.artifacts,
                array_copier=entry_allocations,
                host_uploads=True,
            )
            diagnostics, entry_allocations = snapshot_artifact_store(
                store=solution.diagnostics,
                authorities=authority.artifacts,
                array_copier=entry_allocations,
                host_uploads=True,
            )
            solution = SolutionResult(
                values=solution.values,
                metadata=metadata,
                retained_continuations=retained_continuations,
                replay_artifacts=replay_artifacts,
                auxiliary_artifacts=auxiliary_artifacts,
                diagnostics=diagnostics,
                omissions=solution.omissions,
            )
        except (BeartypeCallHintViolation, TypeError, ValueError) as error:
            raise InvalidSimulationInputError(
                f"SolutionResult artifact payloads cannot be detached: {error}"
            ) from error
        try:
            value_store = cast("ValueStore", solution.values)
            values = native_read_view(
                entries=value_store._entries,  # noqa: SLF001
                device=placed_devices_for_ids(
                    submesh_device_ids=(),
                    visible_device_ids=self._execution.device_ids,
                )[0],
                read_from_archive=self._execution.value_storage_kind == "disk",
            )
            if values is None:
                values, entry_allocations = value_store._materialize_with_copy(  # noqa: SLF001
                    array_copier=entry_allocations
                )
        except (TypeError, ValueError) as error:
            raise InvalidSimulationInputError(
                f"SolutionResult values cannot be materialized: {error}"
            ) from error
        self._check_solution_value_schemas(
            metadata=metadata,
            authority=authority,
            expected_coverage=expected_coverage,
            # Shapes suffice; reading a view would copy its values to the device.
            values=planning_stand_in(values),
        )
        return authority, values, solution, entry_allocations

    @staticmethod
    def _snapshot_solution_envelope[A: SimulationEntryAllocations | None](
        *, solution: SolutionResult, entry_allocations: A
    ) -> tuple[SolutionResult, A]:
        """Own exact result stores and metadata before any lazy callback can run.

        An entry owner admits the value copies, keeps exact built-in archive
        values lazy for the native loader, and comes back holding the copies.
        """
        supplied_metadata = solution.metadata
        supplied_values = solution.values  # noqa: PD011
        supplied_retained_continuations = solution.retained_continuations
        supplied_replay_artifacts = solution.replay_artifacts
        supplied_auxiliary_artifacts = solution.auxiliary_artifacts
        supplied_diagnostics = solution.diagnostics
        supplied_omissions = solution.omissions
        if type(supplied_metadata) is not SolutionMetadata:
            msg = "SolutionResult metadata has the wrong exact container type."
            raise InvalidSimulationInputError(msg)
        try:
            values, entry_allocations = snapshot_value_store(
                store=cast("ValueStore", supplied_values),
                array_copier=entry_allocations,
                native_values=entry_allocations is not None,
            )
            snapshot = SolutionResult(
                values=values,
                metadata=snapshot_solution_metadata(supplied_metadata),
                retained_continuations=snapshot_artifact_store(
                    store=supplied_retained_continuations, array_copier=None
                )[0],
                replay_artifacts=snapshot_artifact_store(
                    store=supplied_replay_artifacts, array_copier=None
                )[0],
                auxiliary_artifacts=snapshot_artifact_store(
                    store=supplied_auxiliary_artifacts, array_copier=None
                )[0],
                omissions=snapshot_omissions(supplied_omissions),
                diagnostics=snapshot_artifact_store(
                    store=supplied_diagnostics, array_copier=None
                )[0],
            )
        except (BeartypeCallHintViolation, TypeError, ValueError) as error:
            raise InvalidSimulationInputError(
                f"SolutionResult envelope cannot be snapshotted: {error}"
            ) from error
        return snapshot, entry_allocations

    def _check_solution_result_metadata(  # noqa: C901, PLR0912
        self,
        *,
        metadata: SolutionMetadata,
        expected_fingerprint: str,
        expected_model_fingerprint: str,
    ) -> None:
        """Reject provenance, version, and regime metadata mismatches."""
        expected_solver_types = frozendict(
            {
                regime_name: (
                    f"{type(user_regime.solver).__module__}."
                    f"{type(user_regime.solver).__qualname__}"
                )
                for regime_name, user_regime in self._user_regimes.items()
            }
        )
        expected_solver_identities = frozendict(
            {
                regime_name: user_regime.solver.identity
                for regime_name, user_regime in self._user_regimes.items()
            }
        )
        expected_replay_routes = frozendict(
            {
                regime_name: _replay_route_identity(regime.simulation.replay_route)
                for regime_name, regime in self._regimes.items()
            }
        )
        metadata_defects: list[str] = []
        route_plugin_mismatches = tuple(
            regime_name
            for regime_name in self._regime_names_by_id
            for regime in (self._regimes[regime_name],)
            if regime.simulation.external_replay_route is not None
            and not _same_exact_artifact_contract(
                actual=regime.simulation.external_replay_route.plugin_identity,
                expected=expected_solver_identities[regime_name],
            )
        )
        if route_plugin_mismatches:
            metadata_defects.append(
                "replay routes are owned by a different solver plugin at "
                f"{route_plugin_mismatches}"
            )
        if type(metadata.source) is not SolutionSource:
            metadata_defects.append("source has the wrong exact type")
        elif (
            not self.durable_identity
            and metadata.source is not SolutionSource.IN_MEMORY
        ):
            metadata_defects.append("ephemeral solution cannot be restored")
        if type(metadata.durable_identity) is not bool:
            metadata_defects.append("durable_identity has the wrong exact type")
        elif metadata.durable_identity is not self.durable_identity:
            metadata_defects.append("durable_identity does not match this model")
        check_instance = (
            not self.durable_identity or metadata.source is SolutionSource.IN_MEMORY
        )
        if check_instance and not (
            _same_exactly_typed(
                actual=metadata.model_instance_id,
                expected=self._solution_model_instance_id,
            )
        ):
            metadata_defects.append("model_instance_id does not match this Model")
        elif type(metadata.model_instance_id) is not str:
            metadata_defects.append("model_instance_id has the wrong exact type")
        if not _same_exactly_typed(
            actual=metadata.model_fingerprint,
            expected=expected_model_fingerprint,
        ):
            metadata_defects.append("model_fingerprint does not match this model")
        if not _same_exactly_typed(
            actual=metadata.params_fingerprint,
            expected=expected_fingerprint,
        ):
            metadata_defects.append(
                "params_fingerprint does not match the canonical simulation params"
            )
        if not _same_exactly_typed(
            actual=metadata.pylcm_version,
            expected=PYLCM_VERSION,
        ):
            metadata_defects.append(
                f"pylcm_version={metadata.pylcm_version!r} (expected {PYLCM_VERSION!r})"
            )
        if not _same_exactly_typed(
            actual=metadata.solver_api_version, expected=SOLVER_API_VERSION
        ):
            metadata_defects.append(
                "solver_api_version="
                f"{metadata.solver_api_version} "
                f"(expected {SOLVER_API_VERSION})"
            )
        if not _same_exactly_typed(
            actual=metadata.solution_schema_version,
            expected=SOLUTION_SCHEMA_VERSION,
        ):
            metadata_defects.append(
                "solution_schema_version="
                f"{metadata.solution_schema_version} "
                f"(expected {SOLUTION_SCHEMA_VERSION})"
            )
        if not _same_exactly_typed(actual=metadata.n_steps, expected=self.n_steps):
            metadata_defects.append(
                f"n_steps={metadata.n_steps} (expected {self.n_steps})"
            )
        if not _same_exactly_typed(
            actual=metadata.regime_names,
            expected=self._regime_names_by_id,
        ):
            metadata_defects.append(
                f"regime_names={metadata.regime_names!r} "
                f"(expected {self._regime_names_by_id!r})"
            )
        if type(metadata.retention) is not ResultRetention:
            metadata_defects.append("retention has the wrong exact type")
        if not _same_exact_artifact_contract(
            actual=metadata.solver_types,
            expected=expected_solver_types,
        ):
            metadata_defects.append("solver_types do not match this model")
        if not _same_exact_artifact_contract(
            actual=metadata.solver_identities,
            expected=expected_solver_identities,
        ):
            metadata_defects.append("solver plugin identities or versions do not match")
        if not _same_exact_artifact_contract(
            actual=metadata.replay_routes,
            expected=expected_replay_routes,
        ):
            metadata_defects.append("replay route identities or versions do not match")
        if metadata_defects:
            msg = (
                "SolutionResult metadata is incompatible with this model: "
                + "; ".join(metadata_defects)
                + "."
            )
            raise InvalidSimulationInputError(msg)

    @staticmethod
    def _check_solution_result_artifact_coordinates(
        *,
        solution: SolutionResult,
        metadata: SolutionMetadata,
        expected_coverage: frozenset[tuple[int, RegimeName]],
        authority: SolutionAuthority,
    ) -> None:
        """Reject malformed coordinates, versions, and channels."""
        named_stores = (
            ("retained_continuations", solution.retained_continuations),
            ("replay_artifacts", solution.replay_artifacts),
            ("auxiliary_artifacts", solution.auxiliary_artifacts),
            ("diagnostics", solution.diagnostics),
        )
        present_stores = tuple(store for _name, store in named_stores)
        # Snapshot coordinate sets once; duplicate detection never needs payloads.
        present_ref_sets = tuple(set(store) for store in present_stores)
        present_refs = set().union(*present_ref_sets)
        omission_refs = set(solution.omissions)
        unexpected = tuple(
            sorted(
                ref
                for ref in present_refs | omission_refs
                if (ref.step, ref.regime) not in expected_coverage
            )
        )
        overlap = tuple(sorted(present_refs & omission_refs))
        duplicated = tuple(
            sorted(
                ref
                for ref in present_refs
                if sum(ref in refs for refs in present_ref_sets) > 1
            )
        )
        standard_type_ids = {
            SIMULATION_POLICY.type_id,
            EGM_CONTINUATION.type_id,
            SOLVER_DIAGNOSTICS.type_id,
        }
        exact_standard_keys = {
            SIMULATION_POLICY,
            EGM_CONTINUATION,
            SOLVER_DIAGNOSTICS,
        }
        wrong_versions = tuple(
            sorted(
                ref
                for ref in present_refs | omission_refs
                if ref.key.type_id in standard_type_ids
                and ref.key not in exact_standard_keys
            )
        )
        wrong_channels = tuple(
            sorted(
                (store_name, ref)
                for store_name, store in named_stores
                for ref in store
                if ref.key == SIMULATION_POLICY
                and authority.replay.get(ref) is not None
                and store_name != authority.replay[ref].channel
            )
        )
        channel_to_store = {
            ArtifactChannel.CONTINUATION: "retained_continuations",
            ArtifactChannel.REPLAY: "replay_artifacts",
            ArtifactChannel.AUXILIARY: "auxiliary_artifacts",
            ArtifactChannel.DIAGNOSTIC: "diagnostics",
        }
        custom_wrong_channels = tuple(
            sorted(
                (store_name, ref)
                for store_name, store in named_stores
                for ref in store
                if ref in authority.artifacts
                and store_name
                != channel_to_store[authority.artifacts[ref].descriptor.channel]
            )
        )
        described_refs = set(metadata.artifact_descriptors)
        undeclared = tuple(
            sorted(
                ref for ref in present_refs | omission_refs if ref not in described_refs
            )
        )
        missing_accounting = tuple(
            sorted(described_refs - (present_refs | omission_refs))
        )
        if (
            unexpected
            or overlap
            or duplicated
            or wrong_versions
            or wrong_channels
            or custom_wrong_channels
            or undeclared
            or missing_accounting
        ):
            msg = (
                "SolutionResult artifact coordinates are incompatible: "
                f"unexpected={unexpected}, refs both present and omitted={overlap}, "
                f"refs in multiple stores={duplicated}, "
                f"wrong schema versions={wrong_versions}, "
                f"wrong channels={wrong_channels + custom_wrong_channels}, "
                f"undeclared={undeclared}, missing accounting={missing_accounting}."
            )
            raise InvalidSimulationInputError(msg)

    @staticmethod
    def _check_solution_result_present_artifact_semantics(
        *,
        solution: SolutionResult,
        metadata: SolutionMetadata,
        authority: SolutionAuthority,
        persistable_artifact_refs: frozenset[ArtifactRef],
    ) -> None:
        """Require each present model artifact to be applicable and selected.

        Diagnostics follow the solve's log level rather than its retention, so
        a present diagnostics payload is selected under every retention.
        """
        present_refs = set(solution.retained_continuations)
        present_refs.update(solution.replay_artifacts)
        present_refs.update(solution.auxiliary_artifacts)
        present_refs.update(solution.diagnostics)
        defects: list[str] = []
        for ref in sorted(present_refs):
            artifact_authority = authority.artifacts.get(ref)
            if artifact_authority is None:
                defects.append(f"{ref!r} has no model authority")
                continue
            descriptor = artifact_authority.descriptor
            if not artifact_authority.applicable:
                defects.append(f"{ref!r} is not applicable")
                continue
            selected = (
                descriptor.channel is ArtifactChannel.DIAGNOSTIC
                or (
                    metadata.retention is ResultRetention.VALUES_AND_REPLAY
                    and (
                        descriptor.channel is ArtifactChannel.REPLAY
                        or ref in persistable_artifact_refs
                    )
                )
                or (
                    metadata.retention is ResultRetention.ALL_PERSISTABLE_ARTIFACTS
                    and descriptor.persistence is PersistencePolicy.MODEL_VERIFIABLE
                )
            )
            if not selected:
                defects.append(
                    f"{ref!r} is not selected by retention {metadata.retention.value!r}"
                )
        if defects:
            raise InvalidSimulationInputError(
                "SolutionResult present artifacts are incompatible with model "
                "authority: " + "; ".join(defects) + "."
            )

    @staticmethod
    def _check_solution_result_omission_semantics(
        *,
        solution: SolutionResult,
        metadata: SolutionMetadata,
        authority: SolutionAuthority,
        persistable_artifact_refs: frozenset[ArtifactRef],
    ) -> None:
        """Require every omission to agree with model authority and retention."""
        defects: list[str] = []
        for ref in in_message_order(frozenset(solution.omissions)):
            reason = solution.omissions[ref]
            artifact_authority = authority.artifacts.get(ref)
            if artifact_authority is None:
                defects.append(f"{ref!r} has no model authority")
                continue
            descriptor = artifact_authority.descriptor
            selected = (
                metadata.retention is ResultRetention.ALL_PERSISTABLE_ARTIFACTS
                or (
                    metadata.retention is ResultRetention.VALUES_AND_REPLAY
                    and (
                        descriptor.channel is ArtifactChannel.REPLAY
                        or ref in persistable_artifact_refs
                    )
                )
            )
            if not artifact_authority.applicable:
                expected = OmissionReason.NOT_APPLICABLE
            elif not selected:
                expected = OmissionReason.NOT_REQUESTED
            elif descriptor.persistence is PersistencePolicy.NOT_PERSISTED:
                expected = OmissionReason.NOT_PERSISTED
            elif artifact_authority.required:
                defects.append(
                    f"{ref!r} is a required selected model-verifiable artifact"
                )
                continue
            else:
                expected = OmissionReason.UNSUPPORTED
            if reason is not expected:
                defects.append(
                    f"{ref!r} has reason {reason.value!r}, expected {expected.value!r}"
                )
        if defects:
            raise InvalidSimulationInputError(
                "SolutionResult omissions are incompatible with model authority: "
                + "; ".join(defects)
                + "."
            )

    @staticmethod
    def _check_solution_result_coverage(
        *,
        actual_coverage: frozenset[tuple[int, RegimeName]],
        expected_coverage: frozenset[tuple[int, RegimeName]],
        label: str,
    ) -> None:
        """Reject missing or unexpected coordinates in one result store."""
        if actual_coverage != expected_coverage:
            missing = tuple(sorted(expected_coverage - actual_coverage))
            unexpected = tuple(sorted(actual_coverage - expected_coverage))
            msg = (
                f"SolutionResult {label} coverage is incompatible with this model: "
                f"missing={missing}, unexpected={unexpected}."
            )
            raise InvalidSimulationInputError(msg)

    def _check_solution_value_schemas(
        self,
        *,
        metadata: SolutionMetadata,
        authority: SolutionAuthority,
        expected_coverage: frozenset[tuple[int, RegimeName]],
        values: PeriodToRegimeToVArr,
    ) -> None:
        """Check the canonical value snapshot against model-owned schemas."""
        schemas = metadata.value_schemas
        schema_defects: list[str] = []
        for period, regime_name in sorted(expected_coverage):
            value = values[period][regime_name]
            schema = schemas[(period, regime_name)]
            descriptor = authority.values[(period, regime_name)]  # noqa: PD011
            if not isinstance(value, (descriptor.payload_type, jax.ShapeDtypeStruct)):
                schema_defects.append(
                    f"({period}, {regime_name!r}) payload type="
                    f"{type(value).__name__!r}, expected="
                    f"{descriptor.payload_type.__name__!r}"
                )
                continue
            if type(schema) is not ValueArraySchema:
                schema_defects.append(
                    f"({period}, {regime_name!r}) schema type="
                    f"{type(schema).__name__!r}, expected='ValueArraySchema'"
                )
                continue
            if tuple(value.shape) != descriptor.shape or not _same_exactly_typed(
                actual=schema.shape, expected=descriptor.shape
            ):
                schema_defects.append(
                    f"({period}, {regime_name!r}) shape={tuple(value.shape)!r}, "
                    f"schema={schema.shape!r}, expected={descriptor.shape!r}"
                )
            if str(value.dtype) != descriptor.dtype or not _same_exactly_typed(
                actual=schema.dtype, expected=descriptor.dtype
            ):
                schema_defects.append(
                    f"({period}, {regime_name!r}) dtype={str(value.dtype)!r}, "
                    f"schema={schema.dtype!r}, expected={descriptor.dtype!r}"
                )
            if not _same_exactly_typed(
                actual=schema.axis_names, expected=descriptor.axis_names
            ):
                schema_defects.append(
                    f"({period}, {regime_name!r}) axis_names="
                    f"{schema.axis_names!r}, expected={descriptor.axis_names!r}"
                )
        if schema_defects:
            msg = "SolutionResult value schemas are incompatible: " + "; ".join(
                schema_defects
            )
            raise InvalidSimulationInputError(msg)

    def _check_solution_result_artifacts[A: SimulationEntryAllocations | None](
        self,
        *,
        solution: SolutionResult,
        authority: SolutionAuthority,
        values: PeriodToRegimeToVArr,
        entry_allocations: A,
    ) -> tuple[PeriodToRegimeToSimulationPolicy, A]:
        """Require every replay artifact the labelled solution's routes consume.

        The entry owner comes back holding the policies' uploads and copies.
        """
        policies, entry_allocations = _materialize_artifact_projection(
            store=solution.replay_artifacts,
            key=SIMULATION_POLICY,
            authority=authority,
            array_copier=entry_allocations,
            host_uploads=True,
        )
        self._check_solution_result_replay_policies(
            solution=solution,
            authority=authority,
            policies=policies,
            values=values,
        )
        return (
            cast("PeriodToRegimeToSimulationPolicy", policies),
            entry_allocations,
        )

    def _build_external_replay_readers(  # noqa: C901, PLR0912, PLR0915
        self,
        *,
        solution: SolutionResult,
        metadata: SolutionMetadata,
        authority: SolutionAuthority,
        flat_params: FlatParams,
        replay_payload: _ReplayPayloadSource,
        process_grid_resolver: ProcessGridResolver | None = None,
    ) -> _PeriodToRegimeToReplayReader:
        """Validate each plugin replay cell once and build its immutable reader.

        `replay_payload` obtains the payload a route requires: a result this
        instance built hands over its own buffers, any other result a validated
        private copy.
        """
        readers: dict[int, dict[RegimeName, PreparedReplayReader]] = {}
        for regime_name in self._regime_names_by_id:
            regime = self._regimes[regime_name]
            route = regime.simulation.external_replay_route
            if route is None:
                continue
            base_state_action_space = regime.solution.state_action_space(
                regime_params=regime_kernel_params(
                    flat_params=flat_params, regime_name=regime_name
                ),
                process_grid_resolver=process_grid_resolver,
            )
            for period in regime.active_periods:
                state_action_space = _state_action_space_for_period(
                    regime=regime,
                    base=base_state_action_space,
                    period=period,
                )
                replay_context = _replay_model_context_from_state_action_space(
                    regime_name=regime_name,
                    period=period,
                    state_action_space=state_action_space,
                )
                build_context = SimulationBuildContext(
                    step=replay_context.step,
                    regime_name=replay_context.regime_name,
                    state_names=replay_context.state_names,
                    action_names=replay_context.action_names,
                    state_nodes=replay_context.state_nodes,
                    action_nodes=replay_context.action_nodes,
                )
                declared = {
                    ref.key: artifact_authority
                    for ref, artifact_authority in authority.artifacts.items()
                    if ref.step == period
                    and ref.regime == regime_name
                    and artifact_authority.descriptor.channel is ArtifactChannel.REPLAY
                }

                try:
                    requirements = route.requirements(context=replay_context)
                except Exception as error:
                    raise InvalidSimulationInputError(
                        "External replay route could not declare requirements at "
                        f"({period}, {regime_name!r}): {error}"
                    ) from error
                if type(requirements) is not ReplayRouteRequirements:
                    raise InvalidSimulationInputError(
                        "External replay route returned non-exact requirements at "
                        f"({period}, {regime_name!r})."
                    )
                required_keys = requirements.required_artifacts
                authority_required_keys = frozenset(
                    key
                    for key, artifact_authority in declared.items()
                    if artifact_authority.required
                    and _same_exact_artifact_contract(
                        actual=artifact_authority.consumer_route,
                        expected=route.identity,
                    )
                )
                if not _same_exact_artifact_contract(
                    actual=required_keys,
                    expected=authority_required_keys,
                ):
                    raise InvalidSimulationInputError(
                        "External replay route requirements differ from its "
                        "model-built required authorities at "
                        f"({period}, {regime_name!r})."
                    )

                snapshot_artifacts: dict[ArtifactKey, ArtifactPayload] = {}
                snapshot_authorities: dict[ArtifactKey, ArtifactAuthority] = {}
                defects: list[str] = []
                for key in in_message_order(frozenset(declared)):
                    declared_authority = declared[key]
                    ref = ArtifactRef(step=period, regime=regime_name, key=key)
                    model_authority = declared_authority
                    described = metadata.artifact_descriptors.get(ref)
                    if not _same_exact_artifact_contract(
                        actual=described,
                        expected=authority.artifact_descriptors.get(ref),
                    ):
                        defects.append(
                            f"{key.type_id!r} descriptive schema differs from model "
                            "authority"
                        )
                        continue
                    if not model_authority.applicable:
                        if ref in solution.replay_artifacts:
                            defects.append(f"{key.type_id!r} is not applicable")
                        continue
                    if ref not in solution.replay_artifacts:
                        omission = solution.omissions.get(ref)
                        reason = "unrecorded" if omission is None else omission.value
                        if model_authority.required:
                            defects.append(f"{key.type_id!r} is absent ({reason})")
                        continue
                    if key in required_keys:
                        try:
                            payload = replay_payload(ref=ref, authority=model_authority)
                        except (TypeError, ValueError) as error:
                            defects.append(
                                f"{key.type_id!r} mismatched_payload: {error}"
                            )
                            continue
                        snapshot_artifacts[key] = payload
                        snapshot_authorities[key] = model_authority

                if defects:
                    raise InvalidSimulationInputError(
                        "External replay artifacts are incompatible at "
                        f"({period}, {regime_name!r}): " + "; ".join(defects) + "."
                    )
                snapshot = ReplayRouteSnapshot(
                    artifacts=frozendict(snapshot_artifacts),
                    authorities=frozendict(snapshot_authorities),
                    metadata=metadata,
                )
                try:
                    route.validate(snapshot=snapshot, context=build_context)
                except InvalidSimulationInputError:
                    raise
                except Exception as error:
                    raise InvalidSimulationInputError(
                        "External replay route rejected artifacts at "
                        f"({period}, {regime_name!r}): {error}"
                    ) from error
                readers.setdefault(period, {})[regime_name] = PreparedReplayReader(
                    route=route, snapshot=snapshot, context=build_context
                )
        return frozendict(
            {
                period: frozendict(regime_to_reader)
                for period, regime_to_reader in readers.items()
            }
        )

    def _check_solution_result_replay_policies(
        self,
        *,
        solution: SolutionResult,
        authority: SolutionAuthority,
        policies: (
            StoredPolicyForm | frozendict[int, frozendict[RegimeName, ArtifactPayload]]
        ),
        values: PeriodToRegimeToVArr,
    ) -> None:
        """Require each solver decision that cannot be reconstructed from values."""
        policies_without_route = tuple(
            sorted(
                (period, regime_name)
                for period, regime_to_policy in policies.items()
                for regime_name in regime_to_policy
                if self._regimes[regime_name].simulation.replay_route.payload_type
                is None
            )
        )
        if policies_without_route:
            msg = (
                f"Artifact {SIMULATION_POLICY.type_id!r} has no declared replay route "
                "at (period, regime): "
                f"{policies_without_route}."
            )
            raise InvalidSimulationInputError(msg)

        missing_or_mismatched_policies: list[tuple[int, RegimeName, str]] = []
        for period in sorted(values):
            for regime_name in sorted(values[period]):
                ref = ArtifactRef(
                    step=period,
                    regime=regime_name,
                    key=SIMULATION_POLICY,
                )
                descriptor = authority.replay[ref]
                policy_read = descriptor.route
                if not isinstance(
                    policy_read, EGMPolicyRead | NBEGMPolicyRead | NNBEGMPolicyRead
                ):
                    continue
                if (
                    not descriptor.applicable
                    and not descriptor.required
                    and ref not in authority.artifacts
                ):
                    continue
                supplied = policies.get(period, {}).get(regime_name)
                omission = solution.omissions.get(ref)
                if supplied is None:
                    if (
                        not descriptor.required
                        and omission is OmissionReason.NOT_APPLICABLE
                    ):
                        continue
                    reason = omission.value if omission is not None else "unrecorded"
                    missing_or_mismatched_policies.append((period, regime_name, reason))
                    continue

                payload_defect = _built_in_policy_payload_defect(
                    supplied=supplied,
                    descriptor=descriptor,
                    period=period,
                )
                if payload_defect is not None:
                    missing_or_mismatched_policies.append(
                        (
                            period,
                            regime_name,
                            f"mismatched_payload: {payload_defect}",
                        )
                    )
        if missing_or_mismatched_policies:
            raise InvalidSimulationInputError(
                _missing_policy_message(
                    missing_or_mismatched_policies=tuple(missing_or_mismatched_policies)
                )
            )

    def _fail_if_simulation_is_unsupported(self) -> None:
        """Refuse model configurations whose solved decision cannot be replayed.

        Two declarations put a regime on the unsupported route:
        - an external solver returned `DeclaredReplay.UNSUPPORTED`;
        - NNBEGM integrates a `UniformObservedFixedCost` analytically, which
          simulation cannot draw and replay as the contingent keeper/adjuster
          policy.
        """
        reasons = []
        if any(
            period not in self._regimes[name].simulation.composition_queries
            or self._regimes[name].simulation.composition_queries[period].full is None
            for name, declaration in self._user_regimes.items()
            if declaration.composition_action is not None
            for period in self._regimes[name].simulation.programs.decision
            if (self._time.exact_values[period], name) in self._graph.visited_nodes
        ):
            raise UnsupportedOperationError(
                "Current-period composition action simulation requires bound native "
                "composition action query programs."
            )
        for regime_name in self._regime_names_by_id:
            route = self._regimes[regime_name].simulation.replay_route
            if route.replay_mode is not ReplayMode.UNSUPPORTED:
                continue
            if isinstance(route, UnsupportedReplayRoute):
                solver_name = type(self._user_regimes[regime_name].solver).__name__
                reasons.append(
                    f"'{regime_name}': its solver '{solver_name}' declares that its "
                    "solved decision cannot be reproduced in simulation"
                )
            else:
                reasons.append(
                    f"'{regime_name}': NNBEGM with UniformObservedFixedCost "
                    "integrates the observed cost analytically, and simulation "
                    "cannot yet draw it and replay the contingent keeper/adjuster "
                    "policy"
                )
        if not reasons:
            return
        msg = (
            "Simulation is not supported for the following regimes; solve-only use "
            "remains supported. " + "; ".join(reasons) + "."
        )
        raise UnsupportedOperationError(msg)

    @beartype(conf=PARAMS_CONF)
    def simulate(
        self,
        *,
        params: UserParams,
        initial_conditions: SimulationInitialConditionsInput | pd.DataFrame,
        solution: SolutionResultBoundary | None = None,
        log_level: LogLevel,
        runtime_checks: bool = True,
        seed: UserSeed | None = None,
        taste_shock_seed: UserSeed | None = None,
        shock_paths: ShockPathsInput | None = None,
        log_path: str | Path | None = None,
        log_keep_n_latest: int = 3,
        max_compilation_workers: int | None = None,
        use_categorical_codes: bool = False,
    ) -> SimulationResult:
        """Simulate the model forward, optionally solving first.

        When ``solution`` is omitted, the model is solved before simulation. Pass
        the complete result from ``solve()`` to replay a separate solve without
        splitting values from solver-specific artifacts.

        The model's execution configuration controls agent chunking through
        ``axis_widths['agent']``. Per-agent random streams use the original
        population and global row positions, independently of chunk boundaries.

        Args:
            params: Model parameters compatible with `get_params_template()`.
                Parameters can be provided at exactly one of three levels:
                - Model level: {"arg_0": 0.0} - propagates to all functions needing
                  arg_0
                - Regime level: {"regime_0": {"arg_0": 0.0}} - propagates within
                  regime_0
                - Function level: {"regime_0": {"func": {"arg_0": 0.0}}} - direct
                  specification
                Values may be `pd.Series` with labeled indices; they are
                auto-converted to JAX arrays.
            initial_conditions: Mapping of state names (plus `"regime_id"`) to arrays.
                All arrays must have the same length (number of agents). The
                `"regime_id"` entry must contain integer regime codes (from
                `model.regime_names_to_ids`). A category-class state takes its
                integer codes. A state declared with `values` takes those
                numbers: a NumPy, JAX or pandas array, or a pandas Categorical
                whose categories are exactly the grid's values in order, as
                `SimulationResult.to_dataframe` publishes it. Integers match
                exactly, floats within the grid's tolerance, and a value on no
                node raises. Rows of agents whose regime lacks the state are
                not read. May also be a `pd.DataFrame` with a `"regime_name"`
                column carrying regime label strings, labels for category-class
                states and values for value-grid states (auto-converted via
                `initial_conditions_from_dataframe`).
                A named current-IID shock may instead carry a `BaseInnovations`
                or `PhysicalValues` entry vector. Its tag applies at each row's
                actual entry period, before fresh draws in subsequent periods.
                An agent starting in a COLLECTIVE regime that can reach a
                gated transition declaring more than one route --- its
                own, or one further along --- also needs an `"own_member"`
                entry naming the role it occupies, as an integer code from the
                model's role vocabulary (`model.member_names_to_ids`):
                which partner a row is decides which regime it enters when the
                members separate. A collective start that can never arrive at
                such a transition needs no entry.
            solution: Complete labelled result returned by ``solve()``. Required
                replay artifacts are validated before forward simulation starts. Its
                canonical parameters and value schemas are checked even when
                ``log_level="off"``. In-memory results must carry this model's instance
                token; restored results instead match the durable model fingerprint.
                When omitted, ``simulate`` obtains the same complete result from an
                automatic solve.
            seed: Integer random seed or scalar typed Threefry `jax.random.key`,
                used directly; other key implementations and raw uint32 keys are
                refused. `None` draws a fresh integer seed. Draws are addressed by
                original initial-condition row, so reordering rows changes them.
            taste_shock_seed: Optional independent integer seed or scalar typed
                key for common taste-shock
                realizations across counterfactual simulations. Matching
                computational periods, destination regime names and original
                initial-condition row positions receive the same standardized
                shocks, regardless of `seed` or policy parameters. Action grids
                do not enter the key address; comparing individual draws requires
                matching ordered discrete-action domains and draw shapes. Integer
                seeds use
                Threefry; typed keys retain their implementation;
                comparisons require matching precision/backend and JAX random
                configuration. `None` preserves the ordinary seeded stream.
            shock_paths: Given realised shock values indexed by step, one per
                period without `stages`: `(steps,)` for a common path or
                `(agents, steps)` in original initial-condition row order.
                Overrides the entry value and later draws, including IID and
                persistent processes. Continuous
                values must be in the distribution's support; discrete values are
                exact category codes. This holds for a state declared with
                `values` too, whatever `use_categorical_codes` says, while every
                other boundary (initial conditions, params, `to_dataframe`,
                `lookup_policy`, `value_array`) takes or gives that state's values
                by default: a code names its node exactly, so the path is replayed
                exactly and losslessly, without a tolerance to find a float on its
                grid. A code maps to its value as `grid.values[code]`, e.g.
                `DiscreteGrid(values=jnp.array([0, 4, 10])).values[2]` is `10`, and
                values map to codes with `grid.encode`. A value is checked against
                every regime the agent may occupy when it is read; unread cells
                are ignored.
                Entry uses the starting regime's step. Transition draws use the
                landing step of the selected destination. Solve expectations
                and unnamed shocks' seeded streams are unchanged.
                Named current-IID shocks require explicit `BaseInnovations` or
                `PhysicalValues` records. A path's tag and cells supersede any
                entry-only record of that name. Base coordinates use the current
                law at each event; supplied physical values use their producing
                law's support and inverse. Supplied values do not change the
                policy's declared information.
            log_level: Console verbosity: off, warning, progress or debug.
            runtime_checks: Validate computed transition probabilities, NaN values
                and numerical feasibility/replay checks; raise on the first failure.
                Also applies to an automatic solve. Construction, parameter schema
                and solution-identity validation always run.
            log_path: Directory for persisting diagnostic snapshots. Optional at
                every level; snapshots are written only when it is set.
            log_keep_n_latest: Maximum number of snapshots to retain on disk.
            max_compilation_workers: Maximum number of threads for parallel XLA
                compilation, both in the automatic solve (when ``solution`` is
                omitted) and of the simulation's own programs, which are
                compiled together before the first period. Defaults to the
                number of CPU cores.
            use_categorical_codes: Whether every discrete state in
                `initial_conditions`, and every discrete level of a `pd.Series` in
                `params`, holds integer codes, value-grid states included.
                `shock_paths` holds codes either way.
        Returns:
            SimulationResult object. Call .to_dataframe() to get a pandas DataFrame,
            optionally with additional_targets.

        """
        result, _ = self._simulate_codes(
            params=params,
            initial_conditions=initial_conditions,
            solution=solution,
            log_level=log_level,
            runtime_checks=runtime_checks,
            seed=seed,
            taste_shock_seed=taste_shock_seed,
            shock_paths=shock_paths,
            log_path=log_path,
            log_keep_n_latest=log_keep_n_latest,
            max_compilation_workers=max_compilation_workers,
            use_categorical_codes=use_categorical_codes,
            component_codes=None,
        )
        return result

    @beartype(conf=PARAMS_CONF)
    def _simulate_codes(  # noqa: C901, PLR0912, PLR0915
        self,
        *,
        params: UserParams,
        initial_conditions: SimulationInitialConditionsInput | pd.DataFrame,
        solution: SolutionResultBoundary | None = None,
        log_level: LogLevel,
        runtime_checks: bool = True,
        seed: UserSeed | None = None,
        taste_shock_seed: UserSeed | None = None,
        shock_paths: ShockPathsInput | None = None,
        log_path: str | Path | None = None,
        log_keep_n_latest: int = 3,
        max_compilation_workers: int | None = None,
        use_categorical_codes: bool = False,
        component_codes: tuple[int, ...] | None,
    ) -> tuple[SimulationResult, RetainedComponentValues | None]:
        """Simulate as `simulate` does; with `component_codes`, those codes only.

        A selected simulation solves the codes alone, publishes no solution,
        and also returns the retention of the codes it solved; without
        codes the retention is `None`.
        """
        fail_if_mistyped(
            label="initial_conditions",
            value=initial_conditions,
            hint=SimulationInitialConditionsInput,
            error=InvalidInitialConditionsError,
        )
        self._check_identity_runtime()
        seed = canonicalize_simulation_seed(seed=seed, name="seed")
        taste_shock_seed = canonicalize_simulation_seed(
            seed=taste_shock_seed, name="taste_shock_seed"
        )
        # The caller's NumPy arrays stay the caller's: the call holds read-only
        # copies, so neither side can write the other's values.
        if not isinstance(initial_conditions, pd.DataFrame):
            initial_conditions = _read_only_host_inputs(inputs=initial_conditions)
        if shock_paths is not None:
            shock_paths = _read_only_host_inputs(inputs=shock_paths)
        published_solution = solution
        node_axis_inputs = None
        if self._node_axis_adapter is not None:
            solution = self._node_axis_solution(solution=solution)
        entry_allocations = self._open_entry_allocations(
            params=params,
            inputs=initial_conditions,
            solution=solution,
            random_roots=tuple(
                key for key in (seed, taste_shock_seed) if isinstance(key, jax.Array)
            ),
            data_roots=tuple(
                value
                for path in (shock_paths or {}).values()  # noqa: MOR002 - memory accounting retains all arrays without positional reads
                if isinstance(
                    value := path.values  # noqa: PD011 - tagged numeric record
                    if isinstance(path, BaseInnovations | PhysicalValues)
                    else path,
                    jax.Array,
                )
            ),
        )
        if self._node_axis_adapter is not None:
            node_input_memory = (
                None
                if entry_allocations is None
                else SimulationMemory.open(
                    budget_bytes=entry_allocations.budget_bytes,
                    devices=entry_allocations.devices,
                    agent_devices=entry_allocations.devices[:1],
                    operations=entry_allocations.operations,
                    producers=self._simulate_entry_operations,
                    inputs=entry_allocations.snapshot(),
                )
            )
            # The memory only charges the lowering; nothing reads it after.
            (initial_conditions, shock_paths, seed, node_axis_inputs), _ = (
                self._node_axis_adapter.lower_simulation_inputs(
                    initial_conditions=initial_conditions,
                    shock_paths=shock_paths,
                    seed=seed,
                    ages=self._time,
                    regime_names_to_ids=self.regime_names_to_ids,
                    memory=node_input_memory,
                )
            )
            if entry_allocations is not None:
                generated_paths = tuple(
                    value
                    for name, value in (shock_paths or {}).items()  # noqa: MOR002 - memory accounting retains all arrays without positional reads
                    if name in self._node_state_names and isinstance(value, jax.Array)
                )
                if generated_paths:
                    original_inputs = entry_allocations.original_inputs
                    entry_allocations = entry_allocations.with_original_inputs(
                        original_inputs=dataclasses.replace(
                            original_inputs,
                            arrays=(*original_inputs.arrays, *generated_paths),
                        )
                    )
                entry_allocations = entry_allocations.with_published(
                    stage="initial",
                    tree=tuple(
                        value
                        for value in initial_conditions.values()  # noqa: MOR002 - memory accounting retains all arrays without positional reads
                        if isinstance(value, jax.Array)
                    )
                    if isinstance(initial_conditions, Mapping)
                    else (),
                )
        initial_conditions, current_entries, current_paths, shock_paths = (
            split_current_iid_inputs(
                initial=initial_conditions,
                paths=shock_paths,
                names=self._current_shock_names,
            )
        )
        initial_conditions = lower_initial_time(
            initial_conditions=self._encode_initial_values(
                initial_conditions=initial_conditions,
                use_categorical_codes=use_categorical_codes,
            ),
            ages=self._time,
        )
        log = get_logger(log_level=log_level, runtime_checks=runtime_checks)
        call_id = new_call_id()
        with solve_phase(name="public_simulate", logger=log, call_id=call_id):
            with solve_phase(name="params_validation", logger=log, call_id=call_id):
                self._fail_if_simulation_is_unsupported()
                # A block-major result, or an automatic block-major solve, is
                # read one code at a time; every other solution is read whole.
                retained_components = self._owned_component_values(solution=solution)
                reads_components = self._solves_block_major and (
                    solution is None or retained_components is not None
                )
                if reads_components:
                    self._fail_if_component_simulation_is_unsupported(log_path=log_path)
                self._fail_if_declared_entry_is_not_permitted(
                    initial_conditions=initial_conditions
                )
                # The canonical parameters bind both the supplied result preflight
                # and an automatic solve. Process them once and keep one
                # model-authoritative seam.
                flat_params, generation, entry_allocations = self._prepare_call(
                    params=params,
                    array_writer=entry_allocations,
                    runtime_checks=runtime_checks,
                    use_categorical_codes=use_categorical_codes,
                )
                self = generation.execution  # noqa: PLW0642 - bind the remaining call to its acquired real programs
                process_grid_resolver = (
                    None
                    if entry_allocations is None
                    else entry_allocations.process_grid_resolver
                )
                if entry_allocations is not None:
                    selection_memory = SimulationMemory.open(
                        budget_bytes=entry_allocations.budget_bytes,
                        devices=entry_allocations.devices,
                        agent_devices=entry_allocations.devices[:1],
                        operations=entry_allocations.operations,
                        producers=self._simulate_entry_operations,
                        inputs=entry_allocations.snapshot(),
                    )
                    selection_memory.check_resident()
                    with naming_cells_without_edges(self._cells_without_edges):
                        if runtime_checks:
                            validate_regime_selection(
                                regimes=self._regimes,
                                flat_params=flat_params,
                                ages=self._time,
                                process_grid_resolver=process_grid_resolver,
                                memory=selection_memory,
                            )
            if solution is not None:
                with solve_phase(
                    name="solution_resolution", logger=log, call_id=call_id
                ):
                    (
                        (
                            period_to_regime_to_V_arr,
                            period_to_regime_to_sim_policy,
                            period_to_regime_to_replay_reader,
                        ),
                        entry_allocations,
                    ) = self._resolve_solution_result(
                        solution=solution,
                        flat_params=flat_params,
                        entry_allocations=entry_allocations,
                        process_grid_resolver=process_grid_resolver,
                        generation=generation,
                    )
            else:
                period_to_regime_to_V_arr = None
                period_to_regime_to_sim_policy = None
                period_to_regime_to_replay_reader = None
            with solve_phase(name="simulation_inputs", logger=log, call_id=call_id):
                if entry_allocations is not None:
                    entry_allocations = entry_allocations.with_solution(
                        solution=solution,
                        resolved_inputs=(
                            period_to_regime_to_V_arr,
                            period_to_regime_to_sim_policy,
                            period_to_regime_to_replay_reader,
                        ),
                    )
                initial_conditions = split_initial_conditions(
                    initial_conditions=initial_conditions,
                    splits=self._fixed_component_splits,
                    user_regimes=self._user_regimes,
                    regime_names_to_ids=self.regime_names_to_ids,
                )
                initial_conditions = lower_composite_initial_conditions(
                    initial_conditions=initial_conditions,
                    lowerings=self._composite_states,
                    regime_names_to_ids=self.regime_names_to_ids,
                )
                initial_conditions = self._lower_joint_initial_conditions(
                    initial_conditions=initial_conditions,
                    flat_params=flat_params,
                )
                if isinstance(initial_conditions, pd.DataFrame):
                    (
                        initial_conditions,
                        entry_allocations,
                    ) = initial_conditions_from_dataframe_with_writer(
                        df=initial_conditions,
                        user_regimes=self._user_regimes,
                        regime_names_to_ids=self.regime_names_to_ids,
                        array_writer=entry_allocations,
                        ages=self._time,
                        use_categorical_codes=use_categorical_codes,
                    )
                if not isinstance(initial_conditions, pd.DataFrame):
                    # The lowerings above build host arrays of their own; the
                    # call holds every one read-only from here on.
                    initial_conditions = _read_only_host_inputs(
                        inputs=initial_conditions
                    )
                if entry_allocations is not None:
                    entry_allocations = entry_allocations.with_published(
                        stage="initial", tree=initial_conditions
                    )
                resolved_shock_paths, initial_conditions = resolve_shock_paths(
                    paths=shock_paths,
                    initial=initial_conditions,
                    regimes=self._regimes,
                    post_decision_shocks=self._post_decision_shocks,
                    params=flat_params,
                    ages=self._time,
                    regime_names_to_ids=self.regime_names_to_ids,
                    process_code_reads=self._process_code_reads,
                )
                fail_if_an_initial_process_code_is_off_node(
                    initial=initial_conditions,
                    process_code_reads=self._process_code_reads,
                    regime_names_to_ids=self.regime_names_to_ids,
                )
                (
                    initial_conditions,
                    entry_allocations,
                ) = canonicalize_initial_conditions(
                    initial_conditions=initial_conditions,
                    regimes=self._regimes,
                    array_writer=entry_allocations,
                    ages=self._time,
                    unread_names=self._post_decision_state_names,
                )
                self._fail_if_entry_is_not_permitted(
                    initial_conditions=initial_conditions
                )
                current_iid_overrides = resolve_current_iid_overrides(
                    entries=current_entries,
                    paths=current_paths,
                    initial=initial_conditions,
                    regimes=self._regimes,
                    ages=self._time,
                    regime_names_to_ids=self.regime_names_to_ids,
                )
                if seed is None:
                    seed = draw_random_seed()
                if entry_allocations is not None:
                    entry_allocations = entry_allocations.with_published(
                        stage="initial", tree=initial_conditions
                    )
                # Validate canonical device-aligned inputs before automatic
                # solving. Additional chunk padding follows selection with actual
                # solution owners.
                agent_batch_size = self._execution.axis_widths.get("agent", 0)
                n_devices = len(self._execution.device_ids)
                distributes = self._distributes_agents() and n_devices > 1
                alignment = n_devices if distributes else 1
                if entry_allocations is None:
                    initial_conditions, original_n_agents = (
                        pad_initial_conditions_to_multiple(
                            initial_conditions=initial_conditions,
                            multiple=alignment,
                        )
                    )
                else:
                    (
                        initial_conditions,
                        original_n_agents,
                        entry_allocations,
                    ) = entry_allocations.with_padded(
                        initial_conditions=initial_conditions,
                        multiple=alignment,
                    )
                    entry_allocations = entry_allocations.with_published(
                        stage="initial", tree=initial_conditions
                    )
                # The edge-fold state/source-param collision guard runs on
                # simulation as well as solve because a supplied SolutionResult
                # skips backward induction. Running it before compilation or
                # routing covers both entry paths.
                if any(regime.gated_edges for regime in self._regimes.values()):
                    _reject_edge_fold_state_param_collisions(
                        regimes=self._regimes,
                        base_state_action_spaces=_build_base_state_action_spaces(
                            regimes=self._regimes,
                            flat_params=flat_params,
                            process_grid_resolver=process_grid_resolver,
                        ),
                        flat_params=flat_params,
                    )
                validate_simulation_inputs(
                    original_n_agents=original_n_agents,
                    supplied_frames=SeededEntryFrames(
                        entries=(
                            frozendict({})
                            if current_iid_overrides is None
                            else current_iid_overrides.entries
                        ),
                        flat_params=flat_params,
                        seed=seed,
                        overrides=current_iid_overrides,
                    ),
                    initial_conditions=initial_conditions,
                    regimes=self._regimes,
                    regime_names_to_ids=self.regime_names_to_ids,
                    flat_params=flat_params,
                    ages=self._time,
                    logger=log,
                    execution=self._execution,
                    retained_footprint=(
                        entry_allocations.snapshot()
                        if entry_allocations is not None
                        else None
                    ),
                    process_grid_resolver=process_grid_resolver,
                    producers=self._simulate_entry_operations,
                )
                padded_n_agents = len(initial_conditions["regime_id"])
            component_values: (
                SolvingComponentValues | UploadedComponentValues | None
            ) = (
                None
                if retained_components is None
                else UploadedComponentValues(
                    retained=retained_components,
                    store=cast("ValueStore", cast("SolutionResult", solution).values),
                )
            )
            solve_params = flat_params
            preparation: _SolutionPreparation | None = None
            combined_archive: BlockedSolutionArchive | None = None
            if solution is None and reads_components:
                # Each component is solved as the simulation reaches its code,
                # so no complete solution exists before the simulation runs.
                if entry_allocations is not None:
                    (
                        solve_params,
                        entry_allocations,
                    ) = entry_allocations.with_solve_parameters(
                        flat_params=flat_params, regimes=self._regimes
                    )
                preparation, entry_allocations = self._prepare_solution(
                    flat_params=solve_params,
                    generation=generation,
                    log=log,
                    retention=ResultRetention.VALUES_AND_REPLAY,
                    process_grid_resolver=process_grid_resolver,
                    call_id=call_id,
                    validation_materializer=entry_allocations,
                )
                combined_archive = cast(
                    "BlockedSolutionArchive | None",
                    self._open_value_archive(flat_params=solve_params, blocked=True),
                )
                if combined_archive is not None:
                    combined_archive.describe(
                        model_fingerprint=preparation.model_fingerprint
                    )
                schedule, entry_allocations = self._component_schedule(
                    preparation=preparation,
                    codes=component_codes,
                    flat_params=solve_params,
                    solve_parameter_views=(
                        frozendict({})
                        if entry_allocations is None
                        else entry_allocations.solve_parameter_views
                    ),
                    log=log,
                    max_compilation_workers=max_compilation_workers,
                    process_grid_resolver=process_grid_resolver,
                    call_id=call_id,
                    value_archive=combined_archive,
                    validation_materializer=entry_allocations,
                )
                component_values = SolvingComponentValues(schedule=schedule)
                period_to_regime_to_V_arr = frozendict({})
                period_to_regime_to_sim_policy = frozendict({})
                period_to_regime_to_replay_reader = frozendict({})
            elif solution is None:
                if entry_allocations is not None:
                    (
                        solve_params,
                        entry_allocations,
                    ) = entry_allocations.with_solve_parameters(
                        flat_params=flat_params, regimes=self._regimes
                    )
                solution, entry_allocations = self._solve_from_flat_params(
                    flat_params=solve_params,
                    generation=generation,
                    solve_parameter_views=(
                        frozendict({})
                        if entry_allocations is None
                        else entry_allocations.solve_parameter_views
                    ),
                    params=params,
                    log=log,
                    retention=ResultRetention.VALUES_AND_REPLAY,
                    max_compilation_workers=max_compilation_workers,
                    log_path=log_path,
                    log_keep_n_latest=log_keep_n_latest,
                    retained_input_arrays=(
                        ()
                        if entry_allocations is None
                        else entry_allocations.solve_input_roots()
                    ),
                    validation_materializer=entry_allocations,
                    process_grid_resolver=process_grid_resolver,
                    call_id=call_id,
                )
                with solve_phase(
                    name="solution_resolution", logger=log, call_id=call_id
                ):
                    (
                        (
                            period_to_regime_to_V_arr,
                            period_to_regime_to_sim_policy,
                            period_to_regime_to_replay_reader,
                        ),
                        entry_allocations,
                    ) = self._resolve_solution_result(
                        solution=solution,
                        flat_params=flat_params,
                        entry_allocations=entry_allocations,
                        process_grid_resolver=process_grid_resolver,
                        generation=generation,
                    )
            with solve_phase(name="solution_handover", logger=log, call_id=call_id):
                if (
                    period_to_regime_to_V_arr is None
                    or period_to_regime_to_sim_policy is None
                    or period_to_regime_to_replay_reader is None
                ):
                    raise AssertionError(
                        "Simulation solution inputs were not resolved."
                    )
                if entry_allocations is not None:
                    entry_allocations = entry_allocations.with_solution(
                        solution=solution,
                        resolved_inputs=(
                            period_to_regime_to_V_arr,
                            period_to_regime_to_sim_policy,
                            period_to_regime_to_replay_reader,
                        ),
                    ).with_published(stage="initial", tree=initial_conditions)
                    if isinstance(component_values, SolvingComponentValues):
                        component_values = component_values.with_retained_input_arrays(
                            entry_allocations.solve_input_roots()
                        )
            with solve_phase(name="chunk_planning", logger=log, call_id=call_id):
                # Values and replay artifacts retain their solve placement. The forward
                # period owner acquires only the copies consumed by that period's units.
                prepared_chunks = None
                # Grouped by an invariant state, each code's agents form chunks
                # of their own, so no chunk spans more than the largest group and
                # the population is not padded to a chunk multiple.
                grouping = next(
                    iter(self._regimes.values())
                ).simulation.programs.grouping
                sizes = (
                    None
                    if grouping is None
                    else group_sizes(
                        route=grouping,
                        codes=(
                            np.asarray(
                                jax.device_get(initial_conditions[grouping.state_name])
                            )
                            if grouping.state_name in initial_conditions
                            else None
                        ),
                        n_real=original_n_agents,
                    )
                )
                if entry_allocations is not None:
                    simulate_regimes = self._shock_path_regimes_for_shape(
                        compile_batch_size=padded_n_agents,
                        supplied_paths=frozenset(resolved_shock_paths),
                        node_axis_shocks=(
                            self._node_state_names
                            if node_axis_inputs is not None
                            else frozenset()
                        ),
                        flat_params=flat_params,
                    )
                    prepared_chunks = prepare_simulation_chunks(
                        regimes=simulate_regimes,
                        flat_params=flat_params,
                        values=period_to_regime_to_V_arr
                        if component_values is None
                        else component_values.declared_values,
                        policies=period_to_regime_to_sim_policy,
                        ages=self._time,
                        initial_conditions=initial_conditions,
                        regime_names_to_ids=self.regime_names_to_ids,
                        original_population=original_n_agents,
                        current_iid_override_schema=frozendict()
                        if current_iid_overrides is None
                        else current_iid_overrides.schema,
                        retained_footprint=entry_allocations.snapshot(),
                        independent_taste=taste_shock_seed is not None,
                        taste_prng_impl=(
                            str(jax.random.key_impl(taste_shock_seed))
                            if isinstance(taste_shock_seed, jax.Array)
                            else "threefry2x32"
                        ),
                        prng_impl="threefry2x32",
                        log_level=log_level,
                        runtime_checks=runtime_checks,
                        process_grid_resolver=process_grid_resolver,
                        max_compilation_workers=max_compilation_workers,
                        group_sizes=sizes,
                    )
                    compile_batch_size = prepared_chunks.plan.profile.n_agents
                    if sizes is None:
                        (
                            initial_conditions,
                            _,
                            entry_allocations,
                        ) = entry_allocations.with_padded(
                            initial_conditions=initial_conditions,
                            multiple=compile_batch_size,
                        )
                        entry_allocations = entry_allocations.with_published(
                            stage="initial", tree=initial_conditions
                        )
                else:
                    compile_batch_size = self._resolve_compile_batch_size(
                        agent_batch_size=agent_batch_size,
                        padded_n_agents=padded_n_agents
                        if sizes is None
                        else grouped_extent(sizes=sizes, alignment=alignment),
                    )
                    if sizes is None:
                        initial_conditions, _ = pad_initial_conditions_to_multiple(
                            initial_conditions=initial_conditions,
                            multiple=compile_batch_size,
                        )
                    simulate_regimes = self._shock_path_regimes_for_shape(
                        compile_batch_size=compile_batch_size,
                        supplied_paths=frozenset(resolved_shock_paths),
                        node_axis_shocks=(
                            self._node_state_names
                            if node_axis_inputs is not None
                            else frozenset()
                        ),
                        flat_params=flat_params,
                    )
            result, progress = simulate_with_progress(
                flat_params=flat_params,
                initial_conditions=initial_conditions,
                regimes=simulate_regimes,
                regime_names_to_ids=self.regime_names_to_ids,
                logger=log,
                period_to_regime_to_V_arr=period_to_regime_to_V_arr,
                period_to_regime_to_sim_policy=period_to_regime_to_sim_policy,
                period_to_regime_to_replay_reader=period_to_regime_to_replay_reader,
                ages=self._time,
                simulation_output_dtypes=self.simulation_output_dtypes,
                seed=seed,
                taste_shock_seed=taste_shock_seed,
                shock_paths=resolved_shock_paths,
                current_iid_overrides=current_iid_overrides,
                node_axis_inputs=node_axis_inputs,
                process_code_reads=self._process_code_reads,
                agent_batch_size=compile_batch_size,
                original_n_agents=original_n_agents,
                device_ids=self._execution.device_ids,
                prepared_chunks=prepared_chunks,
                retained_footprint=(
                    entry_allocations.snapshot()
                    if entry_allocations is not None
                    else None
                ),
                process_grid_resolver=process_grid_resolver,
                call_id=call_id,
                component_values=component_values,
                max_compilation_workers=max_compilation_workers,
            )
            if (
                isinstance(component_values, SolvingComponentValues)
                and component_values.agent_codes is None
            ):
                solution, entry_allocations = self._finish_solution(
                    preparation=cast("_SolutionPreparation", preparation),
                    internal_result=_VALUES_RETAINED_ON_THE_HOST,
                    flat_params=solve_params,
                    log=log,
                    call_id=call_id,
                    component_values=component_values.retention(progress=progress),
                    process_grid_resolver=process_grid_resolver,
                    validation_materializer=entry_allocations,
                )
                if combined_archive is not None:
                    combined_archive.complete(solution=solution)
            with solve_phase(name="result_finalization", logger=log, call_id=call_id):
                # The entry buffers live no longer than the last value holding them.
                entry_allocations = None
                # DataFrame materialization reads canonical DAG functions;
                # call-local executors retain compiled programs that cannot cross a
                # pickle boundary.
                result = result._with_provenance(  # noqa: SLF001
                    regimes=self._regimes,
                    solution=solution,
                    durable_identity=self.durable_identity,
                )
                if log_path is not None and log.isEnabledFor(logging.DEBUG):
                    _save_simulate_snapshot(
                        model=self,
                        params=params,
                        initial_conditions=frozendict(
                            {
                                (
                                    "period"
                                    if name == "age" and self.ages is None
                                    else name
                                ): value
                                for name, value in initial_conditions.items()
                            }
                        ),
                        period_to_regime_to_V_arr=period_to_regime_to_V_arr,
                        result=result,
                        log_path=Path(log_path),
                        log_keep_n_latest=log_keep_n_latest,
                    )
            if component_codes is None:
                retained = None
            elif isinstance(component_values, SolvingComponentValues):
                retained = component_values.retention(progress=progress)
            else:
                msg = (
                    "A selected simulation solves its codes itself; it takes no "
                    "solution and needs a block-major model."
                )
                raise ExecutionPlanningError(msg)
            if self._node_axis_adapter is not None:
                return self._node_axis_adapter.present_simulation(
                    result=result, solution=published_solution
                ), retained
            return result, retained

    def _node_axis_solution[T](self, *, solution: T) -> T:
        """Return the node-axis result a published result replays, or `solution`."""
        if self._node_axis_adapter is None or type(solution) is not SolutionResult:
            return solution
        return cast(
            "T",
            self._node_axis_adapter.node_axis_solution(
                solution=solution,
                state_names=frozendict(
                    {
                        name: self._axis_state_names(regime_name=name)
                        for name in self.regime_names_to_ids
                    }
                ),
            ),
        )

    def _owned_component_values(
        self, *, solution: SolutionResultBoundary | None
    ) -> RetainedComponentValues | None:
        """Return the host retention of a block-major result this model built.

        `None` for every other solution, which is read whole.
        """
        if type(solution) is not SolutionResult:
            return None
        engine_view = solution._engine_view  # noqa: SLF001
        if (
            type(engine_view) is not OwnedSolutionView
            or engine_view.model_instance_id != self._solution_model_instance_id
        ):
            return None
        return engine_view.component_values

    def _fail_if_another_instances_result(
        self, *, solution: SolutionResultBoundary | None
    ) -> None:
        """Refuse an in-memory result another instance built, before copying it.

        Such a result is never simulated, so a budgeted simulation refuses it
        before it copies or uploads any of its values. A malformed result
        passes through to the full structural checks.

        Raises:
            InvalidSimulationInputError: The result is held in memory and was
                built by another model instance.

        """
        if type(solution) is not SolutionResult:
            return
        metadata = solution.metadata
        if (
            type(metadata) is SolutionMetadata
            and metadata.source is SolutionSource.IN_MEMORY
            and not _same_exactly_typed(
                actual=metadata.model_instance_id,
                expected=self._solution_model_instance_id,
            )
        ):
            msg = (
                "SolutionResult metadata is incompatible with this model: "
                "model_instance_id does not match this Model."
            )
            raise InvalidSimulationInputError(msg)

    def _fail_if_component_simulation_is_unsupported(
        self, *, log_path: str | Path | None
    ) -> None:
        """Refuse a block-major simulation the code-by-code route does not serve.

        Every failed condition is named at once:

        - the forward phase does not group agents by the blocked state, so a
          agent could read another code's values;
        - diagnostic snapshots are requested, which hold every value at once.

        Raises:
            ExecutionPlanningError: The simulation is not served.

        """
        failures = []
        if (
            self._regimes[self._regime_names_by_id[0]].simulation.programs.grouping
            is None
        ):
            failures.append(
                "the simulate phase may change the blocked state, so agents "
                "cannot be grouped by its code"
            )
        if log_path is not None:
            failures.append(
                "log_path snapshots hold every value at once; omit log_path"
            )
        if failures:
            msg = (
                "A block-major solution is simulated one code at a time, which "
                "is not possible here: "
                + "; ".join(failures)
                + ". Alternatively keep the default "
                "InvariantBlockSchedule.PERIOD_MAJOR."
            )
            raise ExecutionPlanningError(msg)

    @checked_first(_fail_if_lookup_entries_mistyped)
    @beartype(conf=SIMULATION_INPUT_CONF)
    def lookup_policy(
        self,
        *,
        params: UserParams,
        solution: SolutionResultBoundary,
        period: int,
        regime_name: RegimeName,
        states: PolicyStates,
        action_grids: PolicyActionGrids | None = None,
        keep_intermediates: tuple[Intermediate, ...] = (),
        use_categorical_codes: bool = False,
    ) -> PolicyLookup:
        """Return the decision at given states of one regime-period.

        Evaluates the decision `simulate` runs: the simulate phase's current
        utility and aggregator with the solved continuation, on the requested
        action grid. Without taste shocks, an agent standing at one of `states`
        in `(period, regime_name)` chooses exactly the returned actions and
        attains the returned value. With taste shocks, the returned choice
        probabilities are the distribution of that agent's discrete choice.
        Repeated calls with the same number of rows reuse one compiled program.
        A regime that `simulate` decides from its solved DC-EGM policy is looked
        up the same way, with the grid argmax only where that read is rejected;
        with `action_grids` or `keep_intermediates`, it takes the grid argmax over
        the requested grid instead. A regime solved by
        `GridSearch(action_refinement_steps=n)` improves the continuous actions
        between the points of the requested grid; `Q`, `F`, `U` and `CE` are those at
        its points.

        Args:
            params: The parameters `solution` was solved with; checked against its
                params fingerprint exactly as `simulate` does.
            solution: Complete result returned by `solve()`.
            period: Zero-based period of the queried node; the regime's stage
                fixes its step, `step_of(period=period, regime_name=regime_name)`.
            regime_name: Regime of the queried node; it must be active in `period`.
            states: One 1-D array per state of the regime, all of equal length.
                A category-class state takes its codes, a state declared with
                `values` those numbers, matched as in `simulate`; continuous values
                off the grid are extrapolated exactly as in `simulate`. A regime
                without states takes `{}`, which is one row. A joint normal
                process is given either by its physical shocks, as
                `initial_state_names` lists them, or by its complete set of
                internal coordinates, as `state_names` lists them, whose nodes
                `state_grid` returns; one process cannot mix the two. A
                composite state is given by its generated code under the name
                `state_names` lists, not by the members `initial_state_names`
                lists.
            action_grids: Optional nonempty one-dimensional arrays of real replacement
                nodes for some actions. Supply one discrete code in an array
                to obtain the conditional argmax
                and value of that branch. Values must lie on the declared grid; a
                discrete action declared with `values` is given by those numbers.
            keep_intermediates: Which intermediates of the decision to keep over
                the (possibly restricted) action grid, in any order: the action
                values `"Q"`, their feasibility `"F"`, the flow utility `"U"` and
                the certainty-equivalent continuation `"CE"`, all from the one
                kernel evaluation the decision maximizes over, and for a regime
                with a `Decoupled` Koopmans aggregator the objective's action
                values `"Q_objective"`. They leave the
                actions and value unchanged. `Q`, `U` and `CE` are unmasked; `F`
                says which of their entries the decision admits. Any non-empty
                choice materializes the whole action product, even where the
                decision alone streams over it. `Q`, `U` and `CE` end in
                the member axis, in member order.
            use_categorical_codes: Whether value-grid states, value-grid action
                grids and the returned discrete actions are codes instead of
                values, and the discrete levels of a `pd.Series` in `params`
                codes too.

        Returns:
            The argmax action value per action name and the max of Q over the
            (possibly restricted) action grid, one entry per state row, and the
            intermediates named in `keep_intermediates`; the others are `None`. A
            GridSearch regime with taste shocks returns no actions; it returns the
            smoothed maximum as the value, and per discrete-action combination
            `Qc`, the choice probabilities and the continuous actions attaining
            `Qc`. Where every discrete alternative is worth negative infinity,
            the value and `Qc` are negative infinity and the choice probabilities
            are all zero: there is no distribution, and `simulate` refuses a
            agent there with `NoFeasibleActionError`. A discrete action declared
            with `values` is returned as a plain array of those numbers; a
            category-class action as its codes.

            In a regime with several members and taste shocks, the member with
            the positive Pareto weight decides. `Qc` is that member's own
            conditional value, the choice probabilities are a softmax of it, and
            every member shares the continuous actions attaining it. The value
            has a trailing member axis in member order: the deciding member's
            smoothed maximum, and every other member's mean action value at
            those actions under the deciding member's choice probabilities.

            With a `Decoupled` Koopmans aggregator the actions maximize the
            objective and the value is the value profile there. With taste shocks,
            the continuous actions maximize the objective within each discrete
            combination, `Qc` is the value profile at that choice, the choice
            probabilities are a softmax of the objective, and the value is the
            expected value profile at the noisy choice, shock included; it is not
            a logsum of `Qc`.

        Raises:
            NoFeasibleActionError: A queried state of a regime with actions and no
                taste shocks has no feasible action, as `simulate` refuses it. A
                regime without actions returns the value negative infinity there
                instead.
            UnsupportedOperationError: A composition action is active in `period`, so
                the decision may be to leave the regime; use `simulate` instead.

        """
        self._check_identity_runtime()
        solution = self._node_axis_solution(solution=solution)
        regime = self._regimes.get(regime_name)
        if regime is None:
            msg = f"Unknown regime {regime_name!r}; known: {self._regime_names_by_id}."
            raise InvalidSimulationInputError(msg)
        step = self.step_of(period=period, regime_name=regime_name)
        if step not in regime.simulation.programs.decision:
            msg = f"Regime {regime_name!r} makes no decision in period {period}."
            raise InvalidSimulationInputError(msg)
        _fail_if_invalid_intermediates(keep_intermediates=keep_intermediates)
        _fail_if_policy_lookup_unsupported(
            regime=regime,
            regime_name=regime_name,
            period=step,
            solver=self._user_regimes[regime_name].solver,
        )
        value_grids = (
            frozendict({})
            if use_categorical_codes
            else value_grids_by_regime(self._user_regimes)[regime_name]
        )
        if action_grids is not None:
            action_grids = frozendict(action_grids)
            _fail_if_invalid_action_grids(action_grids)
        states = _encode_lookup_values(
            given=frozendict(states), value_grids=value_grids, kind="state"
        )
        if action_grids is not None:
            action_grids = _encode_lookup_values(
                given=action_grids, value_grids=value_grids, kind="action"
            )
        allocations = self._open_entry_allocations(
            params=params, inputs=(states, action_grids), solution=solution
        )
        lookup_inputs: UserInitialConditions = states
        processed_params = None
        if joint_normal_declarations(regime.simulation.grids):
            flat_params, allocations = self._process_params_with_writer(
                params=params,
                array_writer=allocations,
                use_categorical_codes=use_categorical_codes,
            )
            processed_params = flat_params
            n_rows = _joint_policy_rows(states=states)
            lowered = self._lower_joint_initial_conditions(
                initial_conditions={
                    **states,
                    "regime_id": np.full(
                        n_rows, int(self.regime_names_to_ids[regime_name])
                    ),
                },
                flat_params=flat_params,
                accept_coordinates=True,
            )
            # The lowering preserves the supplied mapping/frame container kind.
            lookup_inputs = {
                name: value
                for name, value in cast("UserInitialConditions", lowered).items()
                if name != "regime_id"
            }
        states, allocations = canonicalize_initial_conditions(
            initial_conditions=lookup_inputs,
            regimes=frozendict({regime_name: regime}),
            array_writer=allocations,
        )
        n_rows = max((len(column) for column in states.values()), default=0)
        if states:
            # Rows split evenly over the agent devices, as simulated
            # agents do: the last row is repeated and trimmed afterwards.
            n_devices = len(self._execution.device_ids)
            alignment = n_devices if self._distributes_agents() and n_devices > 1 else 1
            if allocations is None:
                states, _ = pad_initial_conditions_to_multiple(
                    initial_conditions=states, multiple=alignment
                )
            else:
                states, _, allocations = allocations.with_padded(
                    initial_conditions=states, multiple=alignment
                )
                allocations = allocations.with_published(stage="initial", tree=states)
        lookup = self._lookup_policy(
            params=params,
            solution=solution,
            period=step,
            regime_name=regime_name,
            states=states,
            action_grids=action_grids,
            allocations=allocations,
            processed_params=processed_params,
            keep_intermediates=frozenset(keep_intermediates),
            n_query_rows=(
                n_rows
                if any(len(column) != n_rows for column in states.values())
                else None
            ),
            use_categorical_codes=use_categorical_codes,
        )
        if lookup.actions is None:
            return lookup
        return dataclasses.replace(
            lookup,
            actions=frozendict(
                {
                    name: value_grids[name].decode(codes)
                    if name in value_grids
                    else codes
                    for name, codes in lookup.actions.items()
                }
            ),
        )

    def _lookup_policy(  # noqa: C901, PLR0912, PLR0915 - preserve original replay routing and explicit projected refusal
        self,
        *,
        params: UserParams,
        solution: SolutionResultBoundary,
        period: int,
        regime_name: RegimeName,
        states: InitialConditions,
        action_grids: PolicyActionGrids | None,
        allocations: SimulationEntryAllocations | None,
        keep_intermediates: frozenset[Intermediate],
        n_query_rows: int | None,
        processed_params: FlatParams | None = None,
        use_categorical_codes: bool = False,
    ) -> PolicyLookup:
        """Run a validated lookup under the call's entry owner, if budgeted.

        A budgeted call admits parameter conversion, process grids, solution
        materialization, the decision program, action decoding and trimming the
        padded rows to `n_query_rows` against the original inputs, every retained
        owner of `solution` and the call's own arrays. `None` keeps every row.
        """
        regime = self._regimes[regime_name]
        if processed_params is not None:
            flat_params = processed_params
        else:
            flat_params, allocations = self._process_params_with_writer(
                params=params,
                array_writer=allocations,
                use_categorical_codes=use_categorical_codes,
            )
        if allocations is not None:
            allocations = allocations.with_process_supports(
                regimes=self._regimes, flat_params=flat_params
            )
        resolver = None if allocations is None else allocations.process_grid_resolver
        resolved, allocations = self._resolve_solution_result(
            solution=solution,
            flat_params=flat_params,
            entry_allocations=allocations,
            process_grid_resolver=resolver,
        )
        if allocations is not None:
            allocations = allocations.with_solution(
                solution=solution, resolved_inputs=resolved
            )
        V_arrs, sim_policies, replay_readers = resolved
        if self._owned_component_values(solution=solution) is not None:
            # A block-major result keeps its values on the host; its value
            # store assembles each value the lookup reads, when it reads it.
            V_arrs = cast("ValueStore", solution.values)
        base = with_simulated_actions(
            space=_build_base_state_action_spaces(
                regimes=self._regimes,
                flat_params=flat_params,
                process_grid_resolver=resolver,
            )[regime_name],
            solve_grids=regime.solution.grids,
            simulate_grids=regime.simulation.grids,
        )
        sim_policy = sim_policies.get(period, {}).get(regime_name)
        reads_policy_first = sim_policy is not None and _reads_egm_policy_first(
            regime=regime, sim_policy=sim_policy, action_names=base.action_names
        )
        if (sim_policy is not None and not reads_policy_first) or replay_readers.get(
            period, {}
        ).get(regime_name) is not None:
            msg = (
                f"Regime {regime_name!r} replays a published policy in "
                f"{describe_step(ages=self._time, step=period)}; policy lookup "
                "supports the grid argmax only."
            )
            raise InvalidSimulationInputError(msg)
        _fail_if_off_grid(
            kind="state",
            given=states,
            declared=frozendict(
                {name: base.states[name] for name in regime.solution.state_names}
            ),
            require_all=True,
            check_range=False,
        )
        _fail_if_off_grid(
            kind="action",
            given=frozendict(action_grids or {}),
            declared=base.actions,
            require_all=False,
            check_range=True,
        )
        # A replacement grid lies on the declared grid, so it takes its dtype: a
        # discrete action's codes stay int32 whatever integer type was supplied.
        grids = base.actions | {
            name: jnp.asarray(g, dtype=base.actions[name].dtype)
            for name, g in (action_grids or {}).items()
        }
        space = create_regime_state_action_space(
            regime=regime,
            regime_states=frozendict(
                {name: jnp.asarray(s) for name, s in states.items()}
            ),
            base=base,
        )
        n_rows = max((len(column) for column in space.states.values()), default=1)
        runtime_regime = self._runtime_regimes_for_shape(compile_batch_size=n_rows)[
            regime_name
        ]
        next_V = _require_next_period_values(
            period_to_regime_to_V_arr=V_arrs,
            ages=self._time,
            required_targets=(
                ()
                if period == self.n_steps - 1
                else regime.solution.reachability.targets(
                    step=period, source=regime_name
                )
            ),
            source_regime_name=regime_name,
            source_period=period,
        )
        references = _referenced_value_kwargs(
            regime=regime,
            period_to_regime_to_V_arr=V_arrs,
            flat_params=flat_params,
            period=period,
        )
        programs = runtime_regime.simulation.programs
        executor = cast("SimulationProgramExecutor", programs.executor)
        if isinstance(executor, SimulationRuntime):
            # The solve may leave a regime's values on any of its devices; the
            # decision reads them replicated over the agent devices, as in
            # simulation.
            next_V, references = _place_lookup_values(
                values=(next_V, references),
                runtime=executor,
                allocations=allocations,
                call_roots=(states, space.states, grids),
            )
        # A budgeted lookup dispatches its one program against the entry owner's
        # inventory and this call's own arrays, on these devices.
        dispatch = executor.dispatch
        lookup_devices: _LookupDevices | None = None
        if allocations is not None and isinstance(executor, SimulationRuntime):
            call_live = functools.partial(
                _lookup_live_footprint,
                allocations=allocations,
                call_roots=(states, space.states, grids, next_V, references),
            )
            lookup_devices = _LookupDevices(
                agent=executor.agent_devices,
                budget=resolve_budget_devices(
                    execution_devices=executor.agent_devices, live=call_live()
                ),
            )
            if executor.execution.device_memory_bytes is not None:
                dispatch = functools.partial(
                    _dispatch_budgeted_lookup,
                    runtime=executor,
                    residency=SimulationDispatchContext(
                        live_footprint=call_live,
                        budget_devices=lookup_devices.budget,
                    ),
                )
        # A regime `simulate` decides from its published EGM policy is looked up
        # the same way; the grid argmax below answers only the rows whose read
        # is rejected. Restricted action grids and kept intermediates take the
        # grid argmax over the requested grid instead.
        policy_first = None
        if reads_policy_first and not keep_intermediates and action_grids is None:
            (policy_actions, policy_value, accepted), _ = _read_egm_policy_first(
                regime=runtime_regime,
                sim_policy=cast("EGMSimPolicy | NBEGMGridPolicy", sim_policy),
                states=frozendict({name: jnp.asarray(s) for name, s in states.items()}),
                canonical_states=space.states,
                action_names=space.action_names,
                action_dtypes=frozendict(
                    {n: jnp.asarray(g).dtype for n, g in grids.items()}
                ),
                next_regime_to_V_arr=next_V,
                flat_params=regime_kernel_params(
                    flat_params=flat_params, regime_name=regime_name
                ),
                period=period,
                age=self._time.values[period],  # noqa: PD011
                in_regime=jnp.ones(n_rows, dtype=bool),
                referenced_value_kwargs=references,
            )
            # The replayed decision is the one member's; published values carry
            # the regime's member axis.
            policy_first = (policy_actions, policy_value[..., None], accepted)
            if bool(jnp.all(policy_first[2])):
                return _trim_lookup_rows(
                    lookup=PolicyLookup(
                        action_names=space.action_names,
                        actions=policy_first[0],
                        value=policy_first[1],
                        Q=None,
                        F=None,
                        U=None,
                        CE=None,
                        Qc=None,
                        choice_probabilities=None,
                        conditional_actions=None,
                        Q_objective=None,
                    ),
                    n_rows=n_query_rows,
                    allocations=allocations,
                    devices=lookup_devices,
                    call_roots=(states, space.states, grids),
                )
        # Taken after the runtime regimes above, which take the same lock, and
        # released before dispatch.
        with self._simulate_compile_lock:
            program = (
                with_kept_action_parts(
                    program=programs.action_values[period],
                    roles=frozenset(
                        _INTERMEDIATE_ROLES[name] for name in keep_intermediates
                    ),
                    cache=self._kept_parts_programs,
                )
                # A taste-shock regime draws its discrete action, so its lookup
                # always takes the decision that publishes the choice probabilities.
                if keep_intermediates or regime.has_taste_shocks
                else _with_action_extents(
                    program=programs.decision[period],
                    extents=tuple(len(grids[n]) for n in space.action_names),
                    cache=self._action_extent_programs,
                )
            )
        outputs = _array_outputs(
            consume_runtime_bound_outputs(
                outputs=_array_outputs(
                    dispatch(
                        program=program,
                        period=period,
                        n_agents=n_rows,
                        arguments=decision_arguments(
                            active_agents=frozen_host_array(
                                np.ones(n_rows, dtype=np.bool_)
                            ),
                            states=space.states,
                            discrete_actions=frozendict(
                                {n: grids[n] for n in space.discrete_actions}
                            ),
                            continuous_actions=frozendict(
                                {n: grids[n] for n in space.continuous_actions}
                            ),
                            taste_keys=frozendict({}),
                            next_values=next_V,
                            references=references,
                            params=regime_kernel_params(
                                flat_params=flat_params, regime_name=regime_name
                            ),
                            period=jnp.int32(period),
                            age=self._time.values[period],  # noqa: PD011
                        ),
                    ),
                ),
                bound_specs=regime.simulation.post_decision_bounds,
                regime_name=regime_name,
                period=period,
            ),
        )
        if not space.states:
            # Without states the decision has no per-agent argument and runs
            # once, for the one row an empty query stands for; every output gets
            # that row here.
            outputs = tuple(output[None] for output in outputs)
        outputs, refined_actions = split_refined_actions(
            outputs=outputs, program=program
        )
        # Both lookup programs publish a flat tuple, one role per output.
        flat_roles = program.output_roles
        if not isinstance(flat_roles, tuple):
            msg = "A policy lookup program must publish a flat tuple of output roles."
            raise TypeError(msg)
        roles = tuple(
            role
            for role in flat_roles
            if isinstance(role, str) and not role.startswith(REFINED_ACTION_PREFIX)
        )
        by_role = dict(zip(roles, outputs, strict=True))
        # A taste-shock regime draws its discrete action, so the lookup decodes
        # the continuous action attaining each combination's `Qc` instead.
        indices, decoded_names = (
            (by_role[CONDITIONAL_ACTION_INDEX], space.continuous_action_names)
            if regime.has_taste_shocks
            else (by_role[ACTION_INDEX], space.action_names)
        )
        if policy_first is not None:
            # A row the policy read decided is never an empty grid row.
            indices = jnp.where(policy_first[2], jnp.maximum(indices, 0), indices)
        # A taste-shock regime publishes choice probabilities, not one decision,
        # so only a regime without taste shocks refuses an empty action set here.
        _fail_if_a_queried_state_has_no_feasible_action(
            indices=indices,
            has_actions=bool(space.actions) and not regime.has_taste_shocks,
            n_query_rows=n_query_rows,
            regime=regime,
            states=space.states,
            regime_params=frozendict(
                {
                    **regime.resolved_fixed_params,
                    **regime_kernel_params(
                        flat_params=flat_params, regime_name=regime_name
                    ),
                }
            ),
            regime_name=regime_name,
            period=period,
        )
        lookup_grids = tuple(grids[name] for name in decoded_names)
        if lookup_devices is None or allocations is None:
            decoded_values = _lookup_values_from_indices(
                flat_indices=indices, grids=lookup_grids
            )
        else:
            decoded_values = _array_outputs(
                allocations.operations.dispatch(
                    function=_lookup_values_from_indices,
                    arguments=frozendict(
                        {"flat_indices": indices, "grids": lookup_grids}
                    ),
                    # The one row of a stateless query is not divisible across
                    # agent devices, so it is decoded replicated.
                    agent_arg_names=("flat_indices",) if space.states else (),
                    devices=lookup_devices.agent,
                    live_footprint=functools.partial(
                        _lookup_live_footprint,
                        allocations=allocations,
                        call_roots=(
                            states,
                            space.states,
                            grids,
                            outputs,
                            refined_actions,
                        ),
                    ),
                    budget_devices=lookup_devices.budget,
                    budget_bytes=allocations.budget_bytes,
                ),
            )
            jax.block_until_ready(decoded_values)
        value = by_role[DECISION_VALUE]
        actions = (
            key_by_names(names=decoded_names, values=decoded_values) | refined_actions
        )
        if policy_first is not None:
            policy_actions, policy_value, accepted = policy_first
            actions = frozendict(
                {
                    name: jnp.where(accepted, policy_actions[name], grid_action)
                    for name, grid_action in actions.items()
                }
            )
            value = jnp.where(accepted[..., None], policy_value, value)
        return _trim_lookup_rows(
            lookup=PolicyLookup(
                action_names=space.action_names,
                actions=None if regime.has_taste_shocks else actions,
                value=value,
                Q=by_role.get(ACTION_VALUES),
                F=by_role.get(ACTION_FEASIBILITY),
                U=by_role.get(FLOW_UTILITY),
                CE=by_role.get(CONTINUATION_CE),
                Qc=by_role.get(CONDITIONAL_VALUE),
                choice_probabilities=by_role.get(CHOICE_PROBABILITIES),
                conditional_actions=actions if regime.has_taste_shocks else None,
                Q_objective=by_role.get(OBJECTIVE_PROFILE),
            ),
            n_rows=n_query_rows,
            allocations=allocations,
            devices=lookup_devices,
            call_roots=(states, space.states, grids, outputs, refined_actions),
        )

    def initial_state_grids(
        self, *, regime_name: RegimeName
    ) -> frozendict[StateName, StateEntry]:
        """Return immutable public state declarations for initial-condition recipes.

        Composite states expose their original member grids instead of the
        generated code grid. Other declarations retain their finalized user
        form, including `Phased` and joint-normal coordinates. This is not
        a mapping of value-array axes: use `state_names` and `state_grid` for
        those, and `initial_state_names` for physical per-agent names.
        """
        regime = self.user_regimes.get(regime_name)
        if regime is None:
            raise InvalidSimulationInputError(
                f"Unknown regime {regime_name!r}; known: {self._regime_names_by_id}."
            )
        grids = dict(regime.states)
        for name, lowering in self._composite_states.items():
            if name not in grids:
                continue
            grids.pop(name)
            grids.update(lowering.member_grids[regime_name])
        return frozendict(grids)

    def initial_state_names(self, *, regime_name: RegimeName) -> tuple[StateName, ...]:
        """Return physical per-agent state names for initial observations.

        Includes folded and carried states. Joint-normal coordinates are replaced
        by their declared physical names and composite codes by their members;
        value-array axes remain `state_names`.
        """
        regime = self._regimes.get(regime_name)
        if regime is None:
            raise InvalidSimulationInputError(
                f"Unknown regime {regime_name!r}; known: {self._regime_names_by_id}."
            )
        expansions = {
            coordinate: process.states
            for group, process in joint_normal_declarations(
                regime.simulation.grids
            ).items()
            for coordinate in coordinate_names(group=group, process=process)
        }
        names = []
        for state in regime.simulation.state_names:
            composite = self._composite_states.get(state)
            physical = (
                composite.members
                if composite is not None
                else expansions.get(state, (state,))
            )
            names.extend(
                name for name in physical if name not in self._node_state_names
            )
        return unique_in_order(tuple(names))

    @beartype(conf=SIMULATION_INPUT_CONF)
    def initial_state_bounds(
        self,
        *,
        params: UserParams,
        regime_name: RegimeName,
        state_name: StateName,
        period: int | None = None,
    ) -> tuple[float, float]:
        """Return a continuous initial state's physical quadrature/grid extents.

        Runtime laws use `params`; specialized grids require a zero-based period.
        Joint intervals are marginal extents of the transformed product support,
        not Cartesian joint grids or truncation bounds for continuous draws.
        """
        names = self.initial_state_names(regime_name=regime_name)
        regime = self._regimes[regime_name]
        if state_name not in names:
            raise InvalidSimulationInputError(
                f"Regime {regime_name!r} has no physical initial state "
                f"{state_name!r}; known: {names}."
            )
        if period is not None and (
            type(period) is not int
            or self.step_of(period=period, regime_name=regime_name)
            not in regime.active_periods
        ):
            raise InvalidSimulationInputError(
                "Initial state bounds period must be valued in regime "
                f"{regime_name!r}; got {period!r}."
            )
        for group, process in joint_normal_declarations(
            regime.simulation.grids
        ).items():
            if state_name in process.states:
                flat = self._process_params(params=params)
                law_params = {
                    **regime.resolved_fixed_params,
                    **regime_kernel_params(flat_params=flat, regime_name=regime_name),
                }
                bounds = process.compute_grid_bounds(
                    mean=cast("FloatND", law_params[f"{group}__mean"])
                    if process.mean is None
                    else None,
                    cov=cast("FloatND", law_params[f"{group}__cov"])
                    if process.cov is None
                    else None,
                )
                row = np.asarray(bounds)[process.states.index(state_name)]
                return float(row[0]), float(row[1])
        # Composite members have no engine grid of their own and are discrete.
        grid = regime.simulation.grids.get(state_name)
        if grid is None or isinstance(grid, DiscreteGrid):
            raise InvalidSimulationInputError(
                f"State {state_name!r} is discrete; continuous bounds do not apply."
            )
        points = (
            self.state_grid(
                params=params,
                regime_name=regime_name,
                state_name=state_name,
                period=period,
            )
            if state_name in regime.solution.state_names
            else grid.to_jax()
        )
        values = np.asarray(points)
        return float(values.min()), float(values.max())

    def state_names(self, *, regime_name: RegimeName) -> tuple[StateName, ...]:
        """Return a regime's state names in the axis order of its value arrays.

        `solution.values[step][regime_name]` has one axis per state, in this
        order; `state_grid` gives each axis's node values.
        """
        return tuple(
            name
            for name in self._axis_state_names(regime_name=regime_name)
            if name not in self._node_state_names
        )

    def _axis_state_names(self, *, regime_name: RegimeName) -> tuple[StateName, ...]:
        """Return a regime's state names in its solve's value-array axis order."""
        regime = self._regimes.get(regime_name)
        if regime is None:
            msg = f"Unknown regime {regime_name!r}; known: {self._regime_names_by_id}."
            raise InvalidSimulationInputError(msg)
        return tuple(regime.solution.state_names)

    @beartype(conf=SIMULATION_INPUT_CONF)
    def state_grid(
        self,
        *,
        params: UserParams,
        regime_name: RegimeName,
        state_name: StateName,
        period: int | None = None,
    ) -> jax.Array:
        """Return one state's value-array coordinates under `params`.

        `period` is the zero-based model period, not an age. It is required
        for an age-specialized state: its coordinates are the period's own
        nodes, exactly as used to tabulate `solution.values[step][regime_name]`
        at `step = step_of(period=period, regime_name=regime_name)`.
        For an age-invariant state it can be omitted, including a process grid
        whose nodes depend on runtime parameters such as `sigma`.

        An explicit period must be one at which the regime is valued. A
        value-only node is valid even when it is never physically visited.
        `state_names` gives the order of the state axes.
        """
        regime = self._regimes.get(regime_name)
        if regime is None:
            msg = f"Unknown regime {regime_name!r}; known: {self._regime_names_by_id}."
            raise InvalidSimulationInputError(msg)
        if period is not None and (
            type(period) is not int
            or self.step_of(period=period, regime_name=regime_name)
            not in regime.active_periods
        ):
            valued = unique_in_order(
                tuple(step // self._time.n_stages for step in regime.active_periods)
            )
            msg = (
                f"State grid period must be an integer at which regime "
                f"{regime_name!r} is valued; got {period!r}. "
                f"Valued periods: {valued}."
            )
            raise InvalidSimulationInputError(msg)
        states = regime.solution.state_action_space(
            regime_params=regime_kernel_params(
                flat_params=self._process_params(params=params), regime_name=regime_name
            )
        ).states
        if state_name not in states:
            msg = f"Regime {regime_name!r} has no state {state_name!r}; known: "
            msg += f"{tuple(states)}."
            raise InvalidSimulationInputError(msg)
        period_axes = regime.solution.period_state_axes
        if period_axes is not None and any(
            state_name in axes for axes in period_axes.values()
        ):
            if period is None:
                msg = (
                    f"State {state_name!r} of regime {regime_name!r} is "
                    "age-specialized; specify period to identify its value-array "
                    "coordinates."
                )
                raise InvalidSimulationInputError(msg)
            return period_axes[self.step_of(period=period, regime_name=regime_name)][
                state_name
            ]
        return states[state_name]

    @beartype(conf=PARAMS_CONF)
    def validate_initial_conditions(
        self,
        *,
        initial_conditions: SimulationInitialConditionsInput | pd.DataFrame,
        params: UserParams,
        use_categorical_codes: bool = False,
    ) -> None:
        """Validate initial conditions without solving or simulating.

        Accepts the same inputs as `simulate`: a mapping of arrays with
        `"regime_id"` codes, or a DataFrame with a `"regime_name"` column, ages
        and categorical labels. It applies every initial-condition check
        `simulate` applies, including the role declaration a collective start
        needs, and always raises; there is no `log_level` that downgrades a
        failure to a warning. The verdict does not depend on how the check is
        executed: at present it runs in one eager pass on the default device,
        without device-memory admission or agent padding.

        Current-IID feasibility checks do not draw random values. When composed
        feasibility needs a current shock, supply a `PhysicalValues` or
        `BaseInnovations` entry record. Supplied records are validated against
        their producing law even when feasibility does not read that shock.
        Unsupported frame or producer combinations raise.

        Args:
            initial_conditions: Starting regime and states, one entry per
                agent.
            params: User parameters, processed exactly as for `simulate`.
            use_categorical_codes: Whether discrete states, value-grid states
                included, and the discrete levels of a `pd.Series` in `params` hold
                integer codes, as for `simulate`.

        Raises:
            InvalidInitialConditionsError: If the structure is malformed
                (unknown regime, missing or extra state, unequal lengths,
                off-grid age, inactive regime, invalid categorical code, a
                value on no node of its value grid), if
                some agent admits no jointly feasible action combination, or
                if agents start in a collective regime without declaring
                their role where routing needs one.
            ModelSealError: If a binding captured at `Model(...)` has moved.

        """
        canonical, flat_params, supplied_frames = self._canonical_feasibility_inputs(
            initial_conditions=initial_conditions,
            params=params,
            use_categorical_codes=use_categorical_codes,
        )
        validate_canonical_initial_conditions(
            initial_conditions=canonical,
            supplied_frames=supplied_frames,
            regimes=self._regimes,
            regime_names_to_ids=self.regime_names_to_ids,
            flat_params=flat_params,
            ages=self._time,
        )

    @beartype(conf=PARAMS_CONF)
    def initial_conditions_feasibility(
        self,
        *,
        initial_conditions: SimulationInitialConditionsInput | pd.DataFrame,
        params: UserParams,
        use_categorical_codes: bool = False,
    ) -> Bool1D:
        """Return the per-agent feasibility mask without solving or simulating.

        An agent is feasible when at least one combination of its regime's declared
        action-grid points satisfies every constraint jointly, or, in an action-free
        regime, when every state-only constraint holds. An agent starting where its
        regime's current-period composition action decides is feasible: only the
        solution says whether the agent leaves, and `simulate` raises if it then
        neither has a feasible action nor leaves. Malformed inputs, including a
        collective start without the role declaration `simulate` demands, raise rather
        than being reported infeasible; `validate_initial_conditions` succeeds exactly
        when this mask is all `True`. The verdict does not depend on how the check is
        executed: at present it runs in one eager pass on the default device, without
        device-memory admission or agent padding.

        Current-IID feasibility checks do not draw random values. When composed
        feasibility needs a current shock, supply a `PhysicalValues` or
        `BaseInnovations` entry record. Supplied records are validated against
        their producing law even when feasibility does not read that shock.
        Unsupported frame or producer combinations raise.

        Args:
            initial_conditions: Starting regime and states, one entry per
                agent, in the same forms `simulate` accepts.
            params: User parameters, processed exactly as for `simulate`.
            use_categorical_codes: Whether discrete states, value-grid states
                included, and the discrete levels of a `pd.Series` in `params` hold
                integer codes, as for `simulate`.

        Returns:
            Boolean array of shape `(n_agents,)`, `True` exactly for the
            feasible agents, in the order of the supplied rows.

        Raises:
            InvalidInitialConditionsError: If the structure is malformed or a
                collective start lacks its role declaration.
            ModelSealError: If a binding captured at `Model(...)` has moved.

        """
        canonical, flat_params, supplied_frames = self._canonical_feasibility_inputs(
            initial_conditions=initial_conditions,
            params=params,
            use_categorical_codes=use_categorical_codes,
        )
        return initial_conditions_feasibility_mask(
            initial_conditions=canonical,
            supplied_frames=supplied_frames,
            regimes=self._regimes,
            regime_names_to_ids=self.regime_names_to_ids,
            flat_params=flat_params,
            ages=self._time,
        )

    def _canonical_feasibility_inputs(
        self,
        *,
        initial_conditions: SimulationInitialConditionsInput | pd.DataFrame,
        params: UserParams,
        use_categorical_codes: bool = False,
    ) -> tuple[InitialConditions, FlatParams, SuppliedEntryFrames]:
        """Canonicalize public feasibility inputs without allocation accounting."""
        fail_if_mistyped(
            label="initial_conditions",
            value=initial_conditions,
            hint=SimulationInitialConditionsInput,
            error=InvalidInitialConditionsError,
        )
        self._check_identity_runtime()
        initial_conditions, current_entries, current_paths, _ = (
            split_current_iid_inputs(
                initial=initial_conditions,
                paths=None,
                names=self._current_shock_names,
            )
        )
        initial_conditions = lower_initial_time(
            initial_conditions=self._encode_initial_values(
                initial_conditions=initial_conditions,
                use_categorical_codes=use_categorical_codes,
            ),
            ages=self._time,
        )
        self._fail_if_declared_entry_is_not_permitted(
            initial_conditions=initial_conditions
        )
        flat_params = self._process_params(
            params=params, use_categorical_codes=use_categorical_codes
        )
        initial_conditions = split_initial_conditions(
            initial_conditions=initial_conditions,
            splits=self._fixed_component_splits,
            user_regimes=self._user_regimes,
            regime_names_to_ids=self.regime_names_to_ids,
        )
        initial_conditions = lower_composite_initial_conditions(
            initial_conditions=initial_conditions,
            lowerings=self._composite_states,
            regime_names_to_ids=self.regime_names_to_ids,
        )
        initial_conditions = self._lower_joint_initial_conditions(
            initial_conditions=initial_conditions,
            flat_params=flat_params,
        )
        if isinstance(initial_conditions, pd.DataFrame):
            initial_conditions = initial_conditions_from_dataframe(
                df=initial_conditions,
                user_regimes=self._user_regimes,
                regime_names_to_ids=self.regime_names_to_ids,
                ages=self._time,
                use_categorical_codes=use_categorical_codes,
            )
        canonical, _ = canonicalize_initial_conditions(
            initial_conditions=initial_conditions,
            regimes=self._regimes,
            array_writer=None,
            ages=self._time,
            unread_names=self._post_decision_state_names,
        )
        self._fail_if_entry_is_not_permitted(initial_conditions=canonical)
        overrides = resolve_current_iid_overrides(
            entries=current_entries,
            paths=current_paths,
            initial=canonical,
            regimes=self._regimes,
            ages=self._time,
            regime_names_to_ids=self.regime_names_to_ids,
        )
        return (
            canonical,
            flat_params,
            SuppliedEntryFrames(
                entries=frozendict({}) if overrides is None else overrides.entries,
                flat_params=flat_params,
            ),
        )

    def _encode_initial_values(
        self,
        *,
        initial_conditions: UserInitialConditionsInput | pd.DataFrame,
        use_categorical_codes: bool,
    ) -> UserInitialConditions | pd.DataFrame:
        """Return a mapping as arrays, the values of value-grid states as codes.

        A frame is read by `initial_conditions_from_dataframe` instead.
        """
        if isinstance(initial_conditions, pd.DataFrame):
            return initial_conditions
        return encode_initial_values(
            initial_conditions=initial_conditions,
            user_regimes=self._user_regimes,
            regime_names_to_ids=self.regime_names_to_ids,
            use_categorical_codes=use_categorical_codes,
            error_type=InvalidInitialConditionsError,
        )

    def _lower_joint_initial_conditions(
        self,
        *,
        initial_conditions: UserInitialConditions | pd.DataFrame,
        flat_params: FlatParams,
        accept_coordinates: bool = False,
    ) -> UserInitialConditions | pd.DataFrame:
        """Resolve named physical shocks before canonical entry allocation."""
        return lower_joint_normal_initial_conditions(
            initial_conditions=initial_conditions,
            grids_by_regime=frozendict(
                {
                    name: regime.simulation.grids
                    for name, regime in self._regimes.items()
                }
            ),
            params_by_regime=frozendict(
                {
                    name: frozendict(
                        {
                            **regime.resolved_fixed_params,
                            **regime_kernel_params(
                                flat_params=flat_params, regime_name=name
                            ),
                        }
                    )
                    for name, regime in self._regimes.items()
                }
            ),
            regime_names_to_ids=self.regime_names_to_ids,
            accept_coordinates=accept_coordinates,
        )

    def _fail_if_declared_entry_is_not_permitted(
        self, *, initial_conditions: UserInitialConditions | pd.DataFrame
    ) -> None:
        """Reject declared starts outside `initial_nodes` before anything else runs.

        Reads only the `age` and regime columns as the caller supplied them —
        `regime_id` codes in a mapping, `regime_name` labels in a frame — so
        admission precedes parameter processing, every user law and padding.
        Rows this cannot read are admitted again from the canonical inputs.
        """
        if isinstance(initial_conditions, pd.DataFrame):
            if not {"age", "regime_name"} <= set(initial_conditions.columns):
                return
            names = initial_conditions["regime_name"].to_numpy()
            known = np.isin(names, self._regime_names_by_id)
            self._fail_if_start_pairs_are_not_permitted(
                codes=np.asarray(
                    [self.regime_names_to_ids[name] for name in names[known]],
                    dtype=np.int64,
                ),
                ages=initial_conditions["age"].to_numpy()[known],
            )
        else:
            self._fail_if_start_pairs_are_not_permitted(
                codes=initial_conditions.get("regime_id"),
                ages=initial_conditions.get("age"),
            )

    def _fail_if_entry_is_not_permitted(
        self, *, initial_conditions: InitialConditions
    ) -> None:
        """Reject canonical starts outside `initial_nodes`."""
        self._fail_if_start_pairs_are_not_permitted(
            codes=initial_conditions.get("regime_id"),
            ages=initial_conditions.get("age"),
        )

    def _fail_if_start_pairs_are_not_permitted(
        self,
        *,
        codes: jax.Array | np.ndarray | None,
        ages: jax.Array | np.ndarray | None,
    ) -> None:
        """Reject agents starting at any pair outside `initial_nodes`.

        Each age resolves to the period the simulation would start it in, so a
        grid age is admitted or refused on its (period, regime) pair whatever its
        floating-point representation. A pair the engine solves or visits is
        still refused unless it is a declared start. Pairs with an unknown regime
        code or an off-grid age are left to the simulation input validator,
        which reports them in its own terms, as are a missing `age` or
        `regime_id` column and columns of unequal length.
        """
        if codes is None or ages is None:
            return
        code_values = np.ravel(np.asarray(codes))
        age_values = np.ravel(np.asarray(ages))
        if code_values.size != age_values.size:
            return
        ids_to_names: dict[object, RegimeName] = {  # noqa: PAN001 - looked up by raw user codes
            int(code): name for name, code in self.regime_names_to_ids.items()
        }
        periods, on_grid = resolve_initial_periods(
            ages=self._time, initial_ages=age_values
        )
        pairs = {
            (period, ids_to_names[code])
            for code, period, admissible in zip(
                code_values.tolist(), periods.tolist(), on_grid.tolist(), strict=True
            )
            if code in ids_to_names and admissible
        }
        period_by_age = _period_by_age(self._time)
        permitted = {
            (period_by_age[age], name) for age, name in self._resolved_initial_nodes
        }
        refused = sorted(pairs - permitted)
        if refused:
            details = "\n".join(
                f"  ({self._time.exact_values[period]}, '{name}') is not an "
                "admissible entry"
                for period, name in refused
            )
            raise InvalidInitialConditionsError(
                "Agents start at (age, regime) pairs that `initial_nodes` does "
                f"not admit as starts:\n{details}"
            )

    def _resolve_compile_batch_size(
        self,
        *,
        agent_batch_size: int,
        padded_n_agents: int,
    ) -> int:
        """Resolve an unbudgeted ExecutionConfig agent width to an outer chunk.

        - `0` ⇒ the whole padded population (single pass).
        - `> 0` ⇒ the configured width, clamped to the population. Under multi-device
          distribution the chunk is additionally rounded up to the next multiple
          of the device count: every chunk is placed onto the agent mesh axis
          (see `agent_array_sharding`), so its leading axis must divide evenly
          across the devices. This alignment changes only the outer extent;
          compiled agent tiles retain the configured inner width. Value arrays
          retain their original solve placement, with required reads copied only
          for the current period.

        """
        if agent_batch_size > 0:
            compile_batch_size = min(agent_batch_size, padded_n_agents)
            if self._distributes_agents():
                n_devices = len(self._execution.device_ids)
                compile_batch_size = min(
                    -(-compile_batch_size // n_devices) * n_devices,
                    padded_n_agents,
                )
        else:
            compile_batch_size = padded_n_agents
        return compile_batch_size

    def _distributes_agents(self) -> bool:
        """Resolve population alignment independently of the solve-state axes."""
        return self._execution.simulation_sharding == "agents" or any(
            regime.solution.sharded_state_names for regime in self._regimes.values()
        )

    def _validate_regime_selection(self, *, flat_params: FlatParams) -> None:
        """Validate regime selection once per distinct canonical params.

        A device-memory budget admits the law producers. Serves only the route
        without entry admission, which validates on every call, because its law
        producers are admitted against that call's memory.
        """

        def validate() -> bool:
            with naming_cells_without_edges(self._cells_without_edges):
                validate_regime_selection(
                    regimes=self._regimes,
                    flat_params=flat_params,
                    ages=self._time,
                    memory=self._transition_memory(flat_params=flat_params),
                    producers=self._simulate_entry_operations,
                )
            return True

        self._validated_selection_params.get_or_build_outside_lock(
            key=fingerprint_flat_params(flat_params), build=validate
        )

    def _process_params(
        self,
        *,
        params: UserParams,
        runtime_checks: bool = True,
        use_categorical_codes: bool = False,
    ) -> FlatParams:
        """Keep ordinary helper callers on their original canonical checks."""
        return self._process_params_with_writer(
            params=params,
            array_writer=None,
            runtime_checks=runtime_checks,
            use_categorical_codes=use_categorical_codes,
        )[0]

    def _process_params_with_writer[A: SimulationEntryAllocations | None](
        self,
        *,
        params: UserParams,
        array_writer: A,
        runtime_checks: bool = True,
        use_categorical_codes: bool = False,
    ) -> tuple[FlatParams, A]:
        """Canonicalize and check; the owner comes back holding the uploads."""
        flat_params, array_writer = self._canonicalize_params(
            params=params,
            array_writer=array_writer,
            use_categorical_codes=use_categorical_codes,
        )
        array_writer = self._validate_canonical_params(
            flat_params=flat_params,
            array_writer=array_writer,
            runtime_checks=runtime_checks,
        )
        return flat_params, array_writer

    def _canonicalize_params[A: SimulationEntryAllocations | None](
        self,
        *,
        params: UserParams,
        array_writer: A,
        use_categorical_codes: bool = False,
    ) -> tuple[FlatParams, A]:
        """Broadcast, convert Series, dtype-cast, and validate user params.

        Step order matters: `convert_series_in_params` runs *between*
        `broadcast_to_template` and `cast_params_to_canonical_dtypes` so
        the dtype cast walks a uniform tree (no `pd.Series` to special-
        case).
        """
        group_params = {
            name: value for name, value in params.items() if name in self.shocks
        }
        params = {
            name: value for name, value in params.items() if name not in self.shocks
        }
        flat_params = broadcast_to_template(
            params=rename_split_params(
                params=params,
                splits=self._fixed_component_splits,
            ),
            template=self._params_template,
            required=True,
        )
        fail_if_params_are_traced(flat_params)
        # The caller's NumPy leaves stay the caller's: the call holds read-only
        # copies from here on.
        flat_params = _read_only_host_leaves(flat_params)
        flat_params, array_writer = convert_series_in_params_with_writer(
            flat_params=flat_params,
            ages=self._time,
            user_regimes=self._user_regimes,
            laws=self._graph.laws,
            regime_names_to_ids=self.regime_names_to_ids,
            array_writer=array_writer,
            declared_transitions=self._declared_transitions,
            phase_transitions=self.declared_transitions,
            declared_vocabulary=self._declared_edge_vocabulary,
            reachability=self.reachability,
            use_categorical_codes=use_categorical_codes,
            query_periods_by_phase=self._query_periods_by_phase,
            required_periods_by_regime=frozendict(
                {
                    name: tuple(
                        sorted(
                            set(regime.active_periods)
                            | {
                                period
                                for period, active in enumerate(
                                    regime.simulation.reachability.active_regimes_by_period
                                )
                                if name in active
                            }
                        )
                    )
                    for name, regime in self._regimes.items()
                }
            ),
        )
        if array_writer is not None:
            # The completed mapping takes ownership of any admitted Series leaves
            # before canonicalization can allocate another numeric payload.
            array_writer = array_writer.with_published(stage="params", tree=flat_params)
        flat_params, array_writer = cast_params_to_canonical_dtypes(
            flat_params=flat_params,
            array_writer=array_writer,
            roles=template_roles(self._params_template),
        )
        flat_params = materialize_granular_transition_params(
            flat_params=flat_params,
            expansions=frozendict(
                {
                    regime_name: regime.granular_param_expansions
                    for regime_name, regime in self._regimes.items()
                }
            ),
            target_grid_params=frozendict(
                {
                    name: regime.target_grid_params
                    for name, regime in self._regimes.items()
                }
            ),
        )
        ordinary_flat_params = flat_params
        if self.shocks:
            group_flat_params = cast(
                "FlatParams",
                resolve_group_params(
                    registry=self._shock_registry,
                    params=group_params,
                    fixed_params=frozendict(
                        {
                            name: value
                            for name, value in self.fixed_params.items()
                            if name in self.shocks
                        }
                    ),
                ),
            )
            fail_if_params_are_traced(group_flat_params)
            correlation_support = {
                name: self.shocks[name].validate_runtime_correlation(
                    correlation=cast("Float2D | np.ndarray", slots["corr"])
                )
                for name, slots in group_flat_params.items()
                if self.shocks[name].correlation is None
            }
            group_flat_params = cast(
                "FlatParams",
                frozendict(
                    {
                        name: frozendict(
                            {
                                **slots,
                                **(
                                    {
                                        CORRELATION_SUPPORT_ARGUMENT: np.asarray(
                                            correlation_support[name], dtype=np.bool_
                                        )
                                    }
                                    if name in correlation_support
                                    else {}
                                ),
                            }
                        )
                        for name, slots in group_flat_params.items()
                    }
                ),
            )
            group_flat_params, array_writer = cast_params_to_canonical_dtypes(
                flat_params=group_flat_params,
                array_writer=array_writer,
                roles=frozendict(
                    {
                        qname_from_tree_path((name, slot)): role
                        for name, slots in self._shock_registry.param_roles.items()
                        for slot, role in slots.items()
                    }
                ),
            )
            flat_params = frozendict({**flat_params, **group_flat_params})
        _validate_param_types(flat_params)
        fail_if_nonpositive_taste_shock_scale(ordinary_flat_params)
        return flat_params, array_writer

    def _validate_canonical_params[A: SimulationEntryAllocations | None](
        self,
        *,
        flat_params: FlatParams,
        array_writer: A,
        runtime_checks: bool,
    ) -> A:
        """Run the original numeric phase checks against genuine selected programs."""
        for regime_name, regime in self._regimes.items():
            if not regime.active_periods:
                continue
            for phase in (regime.solution, regime.simulation):
                params = frozendict(
                    {
                        **regime.resolved_fixed_params,
                        **regime_kernel_params(
                            flat_params=flat_params, regime_name=regime_name
                        ),
                    }
                )
                validate_joint_normal_params(
                    grids=phase.grids, params=params, regime_name=regime_name
                )
                for state_name, grid in phase.grids.items():
                    points = params.get(f"{state_name}__points")
                    if (
                        isinstance(grid, IrregSpacedGrid)
                        and grid.pass_points_at_runtime
                        and points is not None
                    ):
                        fail_if_invalid_supplied_points(
                            points=cast("FloatND", points),
                            n_points=grid.n_points,
                            path=f"params.{regime_name}.{state_name}.points",
                        )
                    if (
                        isinstance(grid, _AR1Process)
                        and "rho" in grid.params_to_pass_at_runtime
                    ):
                        grid.fail_if_nonstationary_rho(
                            rho=cast(
                                "FloatND | IntND",
                                flat_params[regime_name][f"{state_name}__rho"],
                            )
                        )
                    if isinstance(grid, _ContinuousStochasticProcess):
                        grid.fail_if_invalid_law(
                            label=(
                                f"{grid.constructor_name} '{state_name}' of regime "
                                f"'{regime_name}'"
                            ),
                            runtime_params=frozendict(
                                {
                                    name: cast(
                                        "FloatND | IntND",
                                        flat_params[regime_name][
                                            f"{state_name}__{name}"
                                        ],
                                    )
                                    for name in grid.params_to_pass_at_runtime
                                }
                            ),
                        )
        if array_writer is None:
            # Under entry admission the caller validates after the process
            # grids are admitted; see `simulate`.
            if runtime_checks:
                self._validate_regime_selection(flat_params=flat_params)
            return array_writer
        return array_writer.with_published(stage="params", tree=flat_params)


# The output role each intermediate a policy lookup can keep is published under.
_INTERMEDIATE_ROLES: frozendict[Intermediate, str] = frozendict(
    {
        "Q": ACTION_VALUES,
        "F": ACTION_FEASIBILITY,
        "U": FLOW_UTILITY,
        "CE": CONTINUATION_CE,
        "Q_objective": OBJECTIVE_PROFILE,
    }
)


def _joint_policy_rows(*, states: PolicyStates) -> int:
    """Require one common agent extent before expanding physical inputs."""
    if any(np.ndim(column) != 1 for column in states.values()):
        raise InvalidInitialConditionsError(
            "Joint normal policy inputs must be one-dimensional arrays."
        )
    lengths = {len(column) for column in states.values()}
    if len(lengths) > 1:
        raise InvalidInitialConditionsError(
            "Joint normal policy inputs must have matching lengths."
        )
    return max(lengths, default=1)


def _fail_if_invalid_action_grids(
    grids: frozendict[ActionName, ValueND],
) -> None:
    """Require one nonempty axis per replacement grid before encoding values."""
    messages = tuple(
        f"action_grids[{name!r}] must be a nonempty one-dimensional array, "
        f"got shape {grids[name].shape}."
        for name in in_message_order(grids)
        if grids[name].ndim != 1 or grids[name].size == 0
    )
    messages += tuple(
        f"action_grids[{name!r}] must contain real values, got {grids[name].dtype}."
        for name in in_message_order(grids)
        if np.issubdtype(grids[name].dtype, np.complexfloating)
    )
    if messages:
        raise InvalidSimulationInputError(format_messages(messages))


def _fail_if_invalid_intermediates(
    *,
    keep_intermediates: tuple[object, ...],  # noqa: PAN001 - checked entry by entry
) -> None:
    """Raise if `keep_intermediates` names an unknown intermediate or one twice.

    The public type check samples a single entry of the tuple, so every entry is
    checked here. Entries are typed `object`, so that this check, not the internal
    type check, reports an entry that is not a string.
    """
    unknown = tuple(
        name
        for name in keep_intermediates
        if not (isinstance(name, str) and name in _INTERMEDIATE_ROLES)
    )
    if unknown:
        msg = (
            f"keep_intermediates names unknown intermediates {unknown}; choose "
            f"from {tuple(sorted(_INTERMEDIATE_ROLES))}."
        )
        raise InvalidSimulationInputError(msg)
    repeated = sorted(
        {str(name) for name in keep_intermediates if keep_intermediates.count(name) > 1}
    )
    if repeated:
        msg = f"Policy lookup keeps each intermediate at most once; got {repeated}."
        raise InvalidSimulationInputError(msg)


# Derived programs keyed by the source program's identity and extents. The source
# is held alongside so its identity cannot be reused while the entry lives.
type _ActionExtentPrograms = SharedCache[
    tuple[int, tuple[int, ...]], tuple[CoreProgram, CoreProgram]
]


def _with_action_extents(
    *,
    program: CoreProgram,
    extents: tuple[int, ...],
    cache: _ActionExtentPrograms,
) -> CoreProgram:
    """Return `program` with its streamed action axis declared at `extents`.

    A dense decision program declares no action axis and is returned unchanged.
    One object per extents keeps the executor's compiled-route cache warm.
    `cache` belongs to the owner of `program`, so the derived programs live exactly
    as long as it does; the owner serializes calls.
    """
    reduced = program.requirements.reduced_axes
    if not reduced or reduced[0].coordinate_extents == extents:
        return program
    key = (id(program), extents)

    def derive() -> tuple[CoreProgram, CoreProgram]:
        axis = dataclasses.replace(reduced[0], coordinate_extents=extents)
        return (
            program,
            dataclasses.replace(
                program,
                requirements=dataclasses.replace(
                    program.requirements, reduced_axes=(axis, *reduced[1:])
                ),
            ),
        )

    return cache.get_or_build(key=key, build=derive)[1]


def _fail_if_policy_lookup_unsupported(
    *,
    regime: Regime,
    regime_name: RegimeName,
    period: int,
    solver: Solver,
) -> None:
    """Raise when policy lookup cannot reproduce the regime's simulated decision."""
    composition_plan = regime.simulation.composition_queries.get(period)
    if composition_plan is not None and composition_plan.full is not None:
        raise UnsupportedOperationError(
            f"The composition action of regime {regime_name!r} is active in period "
            f"{period}. Policy lookup evaluates the regime's own actions only, so it "
            "cannot say when an agent leaves. Use `simulate` for the decision."
        )
    if regime.simulation.current_iid_draw_plan is not None:
        raise UnsupportedOperationError(
            "Current IID policy queries require an explicit observation or "
            "conditional query operator."
        )
    if regime.gated_edges:
        msg = (
            "Policy lookup supports regimes without gated edges; "
            f"{regime_name!r} declares one."
        )
        raise InvalidSimulationInputError(msg)
    # FactoredGridSearch simulates as GridSearch does: from the stored values
    if regime.has_taste_shocks and type(solver) not in (GridSearch, FactoredGridSearch):
        msg = (
            "Policy lookup supports taste shocks in regimes solved by "
            f"GridSearch or FactoredGridSearch only; {regime_name!r} is solved by "
            f"{type(solver).__name__}, whose simulation need not reproduce "
            "the choice probabilities of its solve."
        )
        raise InvalidSimulationInputError(msg)


def _array_outputs(value: PytreeValue) -> tuple[jax.Array, ...]:
    """Return a program's outputs, which must be a flat tuple of arrays."""
    arrays = (
        tuple(item for item in value if isinstance(item, jax.Array))
        if isinstance(value, tuple)
        else ()
    )
    if not isinstance(value, tuple) or len(arrays) != len(value):
        msg = "A policy lookup program must return a flat tuple of arrays."
        raise TypeError(msg)
    return arrays


def _encode_lookup_values(
    *,
    given: frozendict[str, jax.Array],
    value_grids: frozendict[str, DiscreteGrid],
    kind: str,
) -> frozendict[str, jax.Array]:
    """Replace the values of value-grid variables in a policy lookup by codes."""
    return frozendict(
        {
            name: jnp.asarray(
                encode_grid_values(
                    grid=value_grids[name],
                    values=values,
                    name=f"Policy lookup {kind} {name!r}",
                    error_type=InvalidSimulationInputError,
                )
            )
            if name in value_grids
            else values
            for name, values in given.items()
        }
    )


def _fail_if_a_budgeted_foreign_solution_needs_unprofiled_copies(
    *,
    regimes: frozendict[RegimeName, Regime],
    regime_order: tuple[RegimeName, ...],
    note: str,
) -> None:
    """Refuse every regime whose foreign solution an entry owner cannot admit.

    Built-in EGM and NB-EGM policies admit their templates and copies. The authority
    of an NNBEGM policy from another solution has no admitted producer.
    """
    errors = tuple(
        f"Budgeted foreign solution for regime {regime_name!r} "
        "requires unprofiled artifact authority or payload copies; "
        "only canonical eager values, admitted native values and "
        "built-in EGM and NB-EGM policies are supported."
        for regime_name in regime_order
        if isinstance(regimes[regime_name].simulation.egm_policy_read, NNBEGMPolicyRead)
        or regimes[regime_name].simulation.external_replay_route is not None
        or bool(regimes[regime_name].solution.artifact_authorities)
    )
    if errors:
        raise ExecutionPlanningError(format_messages(errors) + note)


def _fail_if_off_grid(
    *,
    kind: str,
    given: frozendict[str, ValueND],
    declared: frozendict[str, jax.Array],
    require_all: bool,
    check_range: bool,
) -> None:
    """Raise if names are unknown or missing, or values leave the declared grid.

    Integer grids require membership. Float grids require the closed range only
    when `check_range` is set; otherwise they are extrapolated as in simulation.
    """
    unknown = sorted(set(given) - set(declared))
    missing = sorted(set(declared) - set(given)) if require_all else []
    if unknown or missing:
        msg = (
            f"Policy lookup {kind}s must match the declared {kind}s "
            f"{sorted(declared)}; unknown: {unknown}, missing: {missing}."
        )
        raise InvalidSimulationInputError(msg)
    # Sorted at the message boundary: the refusal reads the same in any order.
    if messages := tuple(
        f"Policy lookup {kind} {name!r} has values off the declared grid: "
        f"{values[off].tolist()}."
        for name in sorted(given)
        for values in (np.asarray(given[name]),)
        if (
            off := _off_grid_mask(
                grid=declared[name], values=values, check_range=check_range
            )
        )
        is not None
        and off.any()
    ):
        raise InvalidSimulationInputError(format_messages(messages))


def _off_grid_mask(
    *,
    grid: jax.Array,
    values: npt.NDArray[np.generic],
    check_range: bool,
) -> npt.NDArray[np.bool_] | None:
    """Mark the values off `grid`; `None` where a float grid extrapolates.

    An integer grid requires membership. A float grid with `check_range` requires
    a finite value in its closed range: a NaN compares false to both bounds.
    """
    nodes = np.asarray(grid)
    if np.issubdtype(nodes.dtype, np.integer):
        return ~np.isin(values, nodes)
    if not check_range:
        return None
    if np.issubdtype(values.dtype, np.integer):
        # Python compares integers exactly against the represented float. NumPy
        # can round 2**53 + 1 down to an upper bound of 2**53 before comparing.
        lower, upper = float(nodes.min()), float(nodes.max())
        return np.fromiter(
            (not lower <= int(value) <= upper for value in values),
            dtype=np.bool_,
            count=values.size,
        )
    return ~np.isfinite(values) | (values < nodes.min()) | (values > nodes.max())


def _missing_policy_message(
    *, missing_or_mismatched_policies: tuple[tuple[int, RegimeName, str], ...]
) -> str:
    """Explain which replay policies are absent or invalid and how to obtain them."""
    return (
        f"Required artifact {SIMULATION_POLICY.type_id!r} is absent or "
        "invalid at (period, regime, reason): "
        f"{missing_or_mismatched_policies}. Re-solve with "
        "retention=ResultRetention.VALUES_AND_REPLAY."
    )


def _float_role_identity(
    *,
    fixed_params: frozendict[ShockGroupName, UserParamsNode],
    roles: frozendict[ShockGroupName, frozendict[ParameterName, NumericRole]],
) -> frozendict[ShockGroupName, UserParamsNode]:
    """Write each fixed float-role group leaf as the float its value denotes.

    The boundary cast turns an integer in a float-role slot into a float, so the
    semantic identity reads that slot as a float too: `mu=1` and `mu=1.0` fix one
    law. Every other leaf, an integer callback input included, is unchanged.
    """
    return frozendict(
        {
            name: (
                {
                    slot: _as_float_denotation(value)
                    if roles.get(name, {}).get(slot, NumericRole.AS_GIVEN)
                    is NumericRole.FLOAT
                    else value
                    for slot, value in slots.items()
                }
                if isinstance(slots, Mapping)
                else slots
            )
            for name, slots in fixed_params.items()
        }
    )


def _as_float_denotation(value: UserParamsNode) -> UserParamsNode:
    """Return a real scalar or array as the float its value denotes.

    An integer or float array of any width, NumPy or JAX, becomes a float64
    array, so equal values written in different dtypes fix one law.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return float(value)
    if isinstance(value, np.ndarray | jax.Array) and value.dtype.kind in "iuf":
        return np.asarray(value, dtype=np.float64)
    return value


def _edges_in_declared_order(
    *,
    edges: UserFacingRegimeParamsTemplate,
    regimes: frozendict[RegimeName, FinalizedUserRegime],
    regime_order: tuple[RegimeName, ...],
    transitions: frozendict[RegimeName, tuple[Transition, ...]],
) -> UserFacingRegimeParamsTemplate:
    """Return the template's `edges` branch with its keys in declared order.

    The keys a declaration orders (regimes, members, states) take its order in the
    slots they hold; every other key keeps its place.
    """
    return {
        source: {
            key: _edge_node_in_declared_order(
                node=edges[source][key],
                path=(source, key),
                regimes=regimes,
                regime_order=regime_order,
                transitions=transitions,
            )
            for key in _in_order(keys=tuple(edges[source]), order=regime_order)
        }
        for source in _in_order(keys=tuple(edges), order=regime_order)
    }


def _edge_node_in_declared_order(
    *,
    node: _UserFacingTemplateNode,
    path: tuple[str, ...],
    regimes: frozendict[RegimeName, FinalizedUserRegime],
    regime_order: tuple[RegimeName, ...],
    transitions: frozendict[RegimeName, tuple[Transition, ...]],
) -> _UserFacingTemplateNode:
    """Return a node below a source's `edges` branch, keys in declared order."""
    if isinstance(node, str):
        return node
    order = _edge_key_order(
        path=path, regimes=regimes, regime_order=regime_order, transitions=transitions
    )
    return {
        key: _edge_node_in_declared_order(
            node=node[key],
            path=(*path, key),
            regimes=regimes,
            regime_order=regime_order,
            transitions=transitions,
        )
        for key in _in_order(keys=tuple(node), order=order)
    }


def _in_order(*, keys: tuple[str, ...], order: tuple[str, ...]) -> tuple[str, ...]:
    """`keys` with those named in `order` in that order, in the slots they hold."""
    ranked = iter(sorted((key for key in keys if key in order), key=order.index))
    return tuple(next(ranked) if key in order else key for key in keys)


def _edge_key_order(
    *,
    path: tuple[str, ...],
    regimes: frozendict[RegimeName, FinalizedUserRegime],
    regime_order: tuple[RegimeName, ...],
    transitions: frozendict[RegimeName, tuple[Transition, ...]],
) -> tuple[str, ...]:
    """The declared order of the keys below `path` in the `edges` branch.

    Below `[source][target]["routes"]` the source's members; below a route's
    `"fallback"` (and its phase, when declared per phase) the reference regime's
    `state_order`; everywhere else the regime ids.
    """
    match path:
        case (source, _, segment) if segment == ROUTES:
            return regimes[source].members
        case (source, target, segment, route_name, last, *phase) if (
            segment == ROUTES and last == FALLBACK and len(phase) <= 1
        ):
            route = next(
                transition.gates[target]
                for transition in transitions[source]
                if target in transition.gates
            ).routes[route_name]
            if route.fallback_is_phased != bool(phase):
                return ()
            reference = (
                route.simulate_fallback
                if phase == ["simulate"]
                else route.solve_fallback
            )
            return regimes[reference.regime].state_order
    return regime_order


def _readable_template(node: RegimeParamsTemplateNode) -> _UserFacingTemplateNode:
    """Copy a params-template node into plain dicts, keeping its annotation leaves."""
    if isinstance(node, str):
        return str(node)
    return {key: _readable_template(inner) for key, inner in node.items()}


def _note_near_miss_params(
    *,
    template: dict[str, _UserFacingTemplateNode],  # noqa: IMM001 - owner decision: fills the plain-dict template `get_params_template` returns for the user to fill in
    candidates: frozendict[ReferenceName, str],
) -> None:
    """Note arguments close to a regime's vocabulary in the display template."""
    for arg_name, node in template.items():
        if isinstance(node, dict):
            _note_near_miss_params(template=node, candidates=candidates)
            continue
        # Break equal similarity scores by name in the displayed suggestion.
        score, closest = max(
            (
                (SequenceMatcher(None, arg_name, name).ratio(), name)
                for name in candidates
            ),
            default=(0.0, ""),
        )
        if score >= _PARAM_NAME_SIMILARITY_THRESHOLD:
            template[arg_name] = (  # noqa: IMM008 - owner decision: fills the plain-dict template `get_params_template` returns
                f"{node}  [close to {candidates[closest]} {closest!r}; typo?]"
            )


# Shock groups and IID process states with an axis, then those integrated out.
type ShockTiming = tuple[tuple[str, ...], tuple[str, ...]]


def _shock_timing(
    *,
    regimes: frozendict[RegimeName, UserRegime],
    groups: frozendict[ShockGroupName, ShockGroup],
    post_decision_shocks: frozendict[RegimeName, frozendict[ShockName, _IIDProcess]],
    post_decision_order: frozendict[RegimeName, tuple[StateName, ...]],
) -> frozendict[RegimeName, ShockTiming]:
    """Name, per regime, the shocks carrying an axis and those integrated out."""
    group_of = {shock: name for name, group in groups.items() for shock in group.shocks}
    timing: dict[RegimeName, ShockTiming] = {}
    for name, regime in regimes.items():
        listed = (
            (*regime.shocks.solve, *regime.shocks.simulate)
            if isinstance(regime.shocks, Phased)
            else regime.shocks
        )
        axis = unique_in_order(listed) + tuple(
            state
            for state in regime.state_order
            if isinstance(regime.states[state], _IIDProcess)
        )
        local = post_decision_order.get(name, ())
        shocks = post_decision_shocks.get(name, {})
        integrated = unique_in_order(
            tuple(group_of[shock] for shock in local if shock in shocks)
        ) + tuple(state for state in local if state not in shocks)
        timing[name] = (axis, integrated)
    return frozendict(timing)


def _get_param_name_candidates(
    regimes: frozendict[RegimeName, UserRegime],
) -> frozendict[RegimeName, frozendict[ReferenceName, str]]:
    """Keep each regime's declared state, action and callable names for typo notes."""
    return frozendict(
        {
            regime_name: frozendict(
                {
                    **{
                        name: "state"
                        for name, state in regime.states.items()
                        if state is not None
                    },
                    **{
                        name: "action"
                        for name, action in regime.actions.items()
                        if action is not None
                    },
                    **{
                        name: "function"
                        for name, func in {
                            **regime.decomposed_functions,
                            **regime.decomposed_constraints,
                        }.items()
                        if func is not None
                    },
                }
            )
            for regime_name, regime in regimes.items()
        }
    )


def _validate_sharded_state_capability(
    *,
    user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    laws: RegimeLaws,
    model_states: frozendict[StateName, StateEntry],
    sharded_states: frozenset[StateName],
) -> StateName | None:
    """Keep discrete sharding and validate the bounded continuous GridSearch route.

    The returned name is an internal capability: only this construction gate may
    enable full ordinary continuation replicas for a continuous sharded state.
    """
    non_model_states = sorted(sharded_states - model_states.keys())
    if non_model_states:
        raise ExecutionPlanningError(
            "ExecutionConfig.sharded_states must name model-level states declared "
            f"in Model(states=...). Found regime-only states: {non_model_states}."
        )
    non_discrete = {
        name
        for regime in user_regimes.values()
        for name in sharded_states & regime.states.keys()
        if not isinstance(regime.states[name], DiscreteGrid)
    }
    if not non_discrete:
        return None
    message = (
        f"ExecutionConfig.sharded_states {sorted(sharded_states)!r}: "
        "Continuous sharding requires one model-level continuous grid with fixed "
        "nodes (linear, log, piecewise or fixed-point irregular) as "
        "the sole sharded state, retained in every regime, with hard-max "
        "GridSearch. Unsharded states may include one static piecewise-linear "
        "coordinate, concrete discrete grids, fixed Gauss-Hermite "
        "normal/log-normal processes, fixed Rouwenhorst/Tauchen processes and "
        "carried linear grids. Runtime state grids, "
        "mixed solvers, gated/same-period routes, taste shocks and "
        "`Decoupled` Koopmans aggregators are unsupported."
    )
    if len(sharded_states) != 1:
        raise ExecutionPlanningError(message)
    (name,) = sharded_states
    grid = model_states[name]
    if not _is_concrete_sharded_grid(grid):
        raise ExecutionPlanningError(message)
    unsupported = tuple(
        regime_name
        for regime_name in in_message_order(user_regimes)
        if (
            (regime := user_regimes[regime_name]).states.get(name) is not grid
            or not _supports_continuous_sharding_vocabulary(
                regime=regime, sharded_state=name
            )
            or type(regime.solver) is not GridSearch
            or laws[regime_name].gated_edges
            or regime.taste_shocks is not None
            or isinstance(regime.koopmans_aggregator, Decoupled)
        )
    )
    if unsupported:
        raise ExecutionPlanningError(
            f"{message} Unsupported regimes: "
            f"{', '.join(repr(regime_name) for regime_name in unsupported)}."
        )
    return name


_FIXED_NODE_GRID_TYPES = (
    LinSpacedGrid,
    LogSpacedGrid,
    PiecewiseLinSpacedGrid,
    PiecewiseLogSpacedGrid,
)


def _is_concrete_sharded_grid(grid: StateEntry) -> bool:
    """Whether a continuous grid's nodes are fixed when the model is built.

    Every device reads the next-period values through the full grid, so the
    spacing of the nodes does not matter. Only an irregular grid whose points
    are supplied at runtime is refused.
    """
    if type(grid) is IrregSpacedGrid:
        return not grid.pass_points_at_runtime
    return type(grid) in _FIXED_NODE_GRID_TYPES


def _supports_continuous_sharding_vocabulary(
    *, regime: FinalizedUserRegime, sharded_state: StateName
) -> bool:
    """Check unsharded grids using the canonical solve and carried-state roles.

    Process nodes remain discrete solve axes. A carried state contributes no
    solve axis. Only one additional piecewise-linear interpolation axis is
    supported; neither its name nor its position determines eligibility.
    """
    variables = from_regime(user_regime=regime)
    grids = get_grids(user_regime=regime)
    carried = carried_state_grids(regime)
    extra_continuous = tuple(
        name for name in variables.continuous_state_names if name != sharded_state
    )
    if (
        set(regime.states) != set(variables.state_names) | set(carried)
        or any(type(grid) is not LinSpacedGrid for grid in carried.values())
        or len(extra_continuous) > 1
    ):
        return False
    for name in variables.state_names:
        if name == sharded_state:
            continue
        grid = grids[name]
        if name in extra_continuous:
            if type(grid) is not PiecewiseLinSpacedGrid:
                return False
        elif variables.info[name].is_process:
            if not _supports_unsharded_continuous_process(grid):
                return False
        elif not isinstance(grid, DiscreteGrid):
            return False
    return True


def _supports_unsharded_continuous_process(grid: Grid) -> bool:
    """Accept fixed node laws that stay replicated discrete solve axes.

    - `NormalIIDProcess` / `LogNormalIIDProcess`: Gauss-Hermite nodes
    - `RouwenhorstAR1Process` / `TauchenAR1Process`: any fixed node law

    Every accepted process is fully specified and not state-conditioned, so its
    nodes and transition matrix are constants of the model.
    """
    if type(grid) in (NormalIIDProcess, LogNormalIIDProcess):
        iid = cast("NormalIIDProcess | LogNormalIIDProcess", grid)
        if not iid.gauss_hermite:
            return False
    elif type(grid) not in (
        RouwenhorstAR1Process,
        TauchenAR1Process,
        _TauchenOnNodesProcess,
    ):
        return False
    process = cast("_ContinuousStochasticProcess", grid)
    return process.is_fully_specified and process.state_conditioned is None


def _with_action_partition_ceilings(
    *,
    execution: ResolvedExecution,
    user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    laws: RegimeLaws,
) -> ResolvedExecution:
    """Admit an `action_partitions` request and record its width ceilings.

    Refuses, before anything is built, a request the action-partitioned
    GridSearch route does not serve. An admitted request plans each
    partitioned regime's action blocks narrow enough that every device of its
    action group owns at least one.
    """
    if not execution.action_partitions:
        return execution
    fixed_widths_by_regime = frozendict(
        {
            regime_name: execution.widths_for(regime_name=regime_name)
            for regime_name in execution.action_partitions
        }
    )
    fail_if_action_partition_route_is_unsupported(
        user_regimes=user_regimes,
        laws=laws,
        action_partitions=execution.action_partitions,
        sharded_states=execution.sharded_states,
        continuous_sharded_state=execution.continuous_sharded_state,
        n_devices=len(execution.device_ids),
        fixed_widths_by_regime=fixed_widths_by_regime,
    )
    return dataclasses.replace(
        execution,
        axis_width_ceilings_by_regime=action_partition_width_ceilings(
            user_regimes=user_regimes,
            action_partitions=execution.action_partitions,
            fixed_widths_by_regime=fixed_widths_by_regime,
        ),
    )


def _fail_if_a_sharded_state_is_pruned(
    *,
    user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    pruned_variables: frozendict[RegimeName, frozenset[str]],
    sharded_states: frozenset[StateName],
) -> None:
    """Refuse a sharded state that no regime at all carries.

    Sharding is per regime. A regime whose DAG reads the state carries its grid
    axis and takes the submesh that axis defines; a regime that never reads it
    publishes a value without the axis and is placed on a single device, and the
    values crossing between the two placements move through the planner's
    transfer catalogue. So a state being dropped from a regime — terminal or
    not — is an ordinary plan, and only a state every regime drops is refused:
    it defines no device axis anywhere, so nothing would be spread over devices.

    The continuous sharding route is narrower and checks its own requirement
    that the state be retained in every regime; see
    `_validate_sharded_state_capability`.

    Args:
        user_regimes: Immutable mapping of regime names to finalized regimes.
        pruned_variables: Mapping of regime names to the broadcast variables
            reachability dropped there.
        sharded_states: State names the configuration spreads over devices.

    Raises:
        ExecutionPlanningError: A named state is pruned from every regime.

    """
    unread = sorted(
        name
        for name in sharded_states
        if all(
            name in pruned_variables.get(regime_name, ())
            for regime_name in user_regimes
        )
    )
    if unread:
        msg = (
            f"ExecutionConfig.sharded_states names {unread!r}, but no regime "
            "retains them: reachability pruned each one everywhere, because no "
            "regime's DAG reads them. There is no grid axis left to spread over "
            "devices. Drop the name, or make some regime use the state."
        )
        raise ExecutionPlanningError(msg)


def _place_lookup_values[T: PytreeValue](
    *,
    values: T,
    runtime: SimulationRuntime,
    allocations: SimulationEntryAllocations | None,
    call_roots: PytreeValue,
) -> T:
    """Copy a lookup's values to their agent-device layout, admitted if budgeted.

    A budgeted call admits the copies against its entry owner's inventory and
    its own arrays before the first copy is made.
    """
    budget = runtime.execution.device_memory_bytes
    if allocations is not None and budget is not None:
        live = _lookup_live_footprint(
            allocations=allocations, call_roots=(call_roots, values)
        )
        _require_value_placement_headroom(
            values=values,
            devices=runtime.agent_devices,
            live=live,
            budget_bytes=budget,
            budget_note=runtime.execution.device_memory_cap_note(),
        )
    return _place_values_on_agent_devices(values=values, devices=runtime.agent_devices)


def _place_values_on_agent_devices[T](
    *, values: T, devices: tuple[jax.Device, ...]
) -> T:
    """Copy every value array to the replicated layout its agent devices read.

    A value already in that layout is returned as is, without a copy.
    """

    def place[L](leaf: L) -> L | ValueND:
        if not isinstance(leaf, jax.Array):
            return leaf
        required = simulation_value_sharding(
            stored_sharding=leaf.sharding, devices=devices
        )
        if leaf.sharding == required:
            return leaf
        return jax.device_put(leaf, required)

    placed = jax.tree.map(place, values)
    jax.block_until_ready(placed)
    return placed


def _require_value_placement_headroom(
    *,
    values: PytreeValue,
    devices: tuple[jax.Device, ...],
    live: DeviceBufferFootprint,
    budget_bytes: int,
    budget_note: str,
) -> None:
    """Refuse value copies whose payload and transfer scratch exceed the budget.

    Each value not yet in its replicated read layout costs that layout's payload
    on every agent device, plus the same amount of transfer scratch on its
    source and destination devices. `live` holds the inputs, the solution and
    the call's own arrays, which all stay owned while the copies are made.
    """
    destination_bytes: dict[jax.Device, int] = {}
    scratch_bytes: dict[jax.Device, int] = {}
    for leaf in jax.tree.leaves(values):
        if not isinstance(leaf, jax.Array):
            continue
        required = simulation_value_sharding(
            stored_sharding=leaf.sharding, devices=devices
        )
        if leaf.sharding == required:
            continue
        byte_count = layout_footprint(
            sharding=required, shape=tuple(leaf.shape), item_bytes=leaf.dtype.itemsize
        ).bytes_per_device
        for device in required.device_set:
            destination_bytes[device] = destination_bytes.get(device, 0) + byte_count
        for device in leaf.sharding.device_set | required.device_set:
            scratch_bytes[device] = scratch_bytes.get(device, 0) + byte_count
    require_transfer_headroom(
        live=live,
        destination_bytes=frozendict(destination_bytes),
        scratch_bytes=frozendict(scratch_bytes),
        budget_bytes=budget_bytes,
        devices=resolve_budget_devices(execution_devices=devices, live=live),
        budget_note=budget_note,
    )


def _lookup_live_footprint(
    *, allocations: SimulationEntryAllocations, call_roots: PytreeValue
) -> DeviceBufferFootprint:
    """Union the entry owner's current inventory with a lookup's call-local arrays."""
    return union_buffer_footprints(
        footprints=(allocations.snapshot(), measure_buffer_footprint(tree=call_roots))
    )


def _fail_if_a_queried_state_has_no_feasible_action(
    *,
    indices: IntND,
    has_actions: bool,
    n_query_rows: int | None,
    regime: Regime,
    states: frozendict[StateName, FloatND | IntND],
    regime_params: frozendict[QualifiedName, ParamsLeaf],
    regime_name: RegimeName,
    period: int,
) -> None:
    """Refuse a lookup whose queried state has no feasible action.

    The decision publishes flat index -1 for an empty action set, which no
    action grid can decode. A regime without actions has nothing to decode; its
    infeasible state keeps the value negative infinity. Padding rows beyond
    `n_query_rows` are not queried and never count.

    Raises:
        NoFeasibleActionError: At the first queried row with an empty action set,
            naming the regime, period and state.

    """
    if not has_actions:
        return
    queried = np.asarray(indices)[:n_query_rows]
    empty_rows = np.flatnonzero(queried < 0)
    if empty_rows.size == 0:
        return
    state, _ = physical_state_at_row(
        regime=regime,
        states=states,
        row=int(empty_rows[0]),
        regime_params=regime_params,
        memory=None,
    )
    msg = (
        f"Regime '{regime_name}', period {period}, state {state} "
        "has no feasible action."
    )
    raise NoFeasibleActionError(msg)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _LookupDevices:
    """The devices one budgeted policy lookup runs on and is charged on."""

    agent: tuple[jax.Device, ...]
    """Devices the queried rows are split over."""
    budget: tuple[jax.Device, ...]
    """Devices whose live bytes count against the budget."""


def _dispatch_budgeted_lookup(
    *,
    runtime: SimulationRuntime,
    residency: SimulationDispatchContext,
    program: CoreProgram,
    arguments: CoreArguments,
    period: int,
    n_agents: int,
) -> PytreeValue:
    """Dispatch a lookup's program within the budget and finish it.

    The output is complete on return, so the admissions that follow measure it
    among the call's arrays.
    """
    result = runtime.dispatch(
        program=program,
        arguments=arguments,
        period=period,
        n_agents=n_agents,
        residency=residency,
    )
    jax.block_until_ready(result)
    return result


def _trim_lookup_rows(
    *,
    lookup: PolicyLookup,
    n_rows: int | None,
    allocations: SimulationEntryAllocations | None,
    devices: _LookupDevices | None,
    call_roots: PytreeValue,
) -> PolicyLookup:
    """Keep the leading `n_rows` rows of every lookup output; `None` keeps all.

    A budgeted lookup admits each trimmed output before allocating it.
    """
    if n_rows is None:
        return lookup
    if allocations is None or devices is None:
        return _map_lookup_arrays(lookup=lookup, func=lambda array: array[:n_rows])
    return _admit_trimmed_lookup_rows(
        lookup=lookup,
        n_rows=n_rows,
        allocations=allocations,
        devices=devices,
        call_roots=call_roots,
    )


def _admit_trimmed_lookup_rows(
    *,
    lookup: PolicyLookup,
    n_rows: int,
    allocations: SimulationEntryAllocations,
    devices: _LookupDevices,
    call_roots: PytreeValue,
) -> PolicyLookup:
    """Trim a budgeted lookup's padded rows, admitting each trimmed output first.

    The trimmed rows no longer split evenly over the agent devices, so a trimmed
    output may be held whole on every device. Each trim is admitted in that
    resulting layout against the entry owner's inventory, the call's arrays, the
    still-live padded outputs and the outputs trimmed before it, and refused
    before allocation when it does not fit the budget.
    """
    kept: list[PytreeValue] = []

    def trim(array: jax.Array) -> jax.Array:
        result = cast(
            "jax.Array",
            allocations.operations.dispatch(
                function=_leading_rows,
                arguments=frozendict({"array": array}),
                static_arguments=frozendict({"n_rows": n_rows}),
                agent_arg_names=("array",),
                devices=devices.agent,
                live_footprint=functools.partial(
                    _lookup_live_footprint,
                    allocations=allocations,
                    call_roots=(
                        call_roots,
                        tuple(
                            getattr(lookup, field.name)
                            for field in dataclasses.fields(lookup)
                            if field.name != "action_names"
                        ),
                        tuple(kept),
                    ),
                ),
                budget_devices=devices.budget,
                budget_bytes=allocations.budget_bytes,
            ),
        )
        kept.append(result)
        return result

    return _map_lookup_arrays(lookup=lookup, func=trim)


def _map_lookup_arrays(
    *, lookup: PolicyLookup, func: Callable[[jax.Array], jax.Array]
) -> PolicyLookup:
    """Apply `func` to every array a lookup holds."""

    def apply(
        each: jax.Array | PolicyActionGrids | None,
    ) -> jax.Array | frozendict[ActionName, jax.Array] | None:
        if each is None:
            return None
        if isinstance(each, Mapping):
            return frozendict({name: func(a) for name, a in each.items()})
        return func(each)

    return dataclasses.replace(
        lookup,
        **{
            field.name: apply(getattr(lookup, field.name))
            for field in dataclasses.fields(lookup)
            if field.name != "action_names"
        },
    )


def _leading_rows(*, array: jax.Array, n_rows: int) -> jax.Array:
    """Return the leading `n_rows` rows of `array`."""
    return array[:n_rows]


def _segment_envelope_capacity_hint(*, solver: Solver | None) -> str:
    """Name the segment envelope's run capacity as a NaN cause, where it solves.

    `SegmentEnvelope` and `ExactEnvelope` NaN-poison a row whose candidate chain
    stacks more runs over one resource cell than `max_runs` holds, rather than
    publish a guess. The kernel does not report which cause poisoned a row, so the
    hint names the capacity for every DC-EGM or NEGM regime that uses one of these
    envelopes.
    """
    dcegm = solver.inner if isinstance(solver, NEGM) else solver
    if not isinstance(dcegm, DCEGM) or not isinstance(
        dcegm.envelope, SegmentEnvelope | ExactEnvelope
    ):
        return ""
    name = type(dcegm.envelope).__name__
    return (
        f"This regime's upper envelope is `{name}(max_runs="
        f"{dcegm.envelope.max_runs})`. It NaN-poisons a row whose candidate chain "
        f"covers one resource cell with more than {dcegm.envelope.max_runs} runs, so "
        "NaN values (often all of them) can mean that capacity was exceeded. If the "
        f"causes above do not apply, raise `{name}(max_runs=...)`."
    )


def _read_only_host_leaves[Tree](tree: Tree) -> Tree:
    """`tree` with each caller NumPy leaf replaced by a read-only copy.

    One array object in several slots becomes one copy in all of them, so the
    engine still sees the slots share a leaf. Any other leaf is unchanged.
    """
    copies: dict[int, ReadOnlyHostArray] = {}

    def read_only[Leaf](leaf: Leaf) -> Leaf | ReadOnlyHostArray:
        if not isinstance(leaf, np.ndarray):
            return leaf
        if id(leaf) not in copies:
            copies[id(leaf)] = read_only_host_array(value=leaf)  # noqa: IMM008 - memo of this call; `jax.tree.map` fixes the signature
        return copies[id(leaf)]

    return jax.tree.map(read_only, tree)


def _read_only_host_inputs[
    Value: (
        jax.Array | np.ndarray | pd.Series | pd.Categorical | ShockOverride,
        jax.Array | np.ndarray | ShockOverride,
        jax.Array | np.ndarray,
    )
](
    *,
    inputs: Mapping[StateName, Value],  # noqa: IMM001 - entry freezer: takes the caller's raw inputs and returns them frozen
) -> frozendict[StateName, Value]:
    """Replace each caller NumPy array in `inputs` by a read-only copy.

    A tagged shock value carries its array as a pytree leaf, so it is copied
    the same way; device arrays and pandas objects pass unchanged.
    """
    return frozendict(
        {name: _read_only_host_leaves(value) for name, value in inputs.items()}
    )


def _published[V](*, value: V) -> V:
    """Return `value`, built before the cache that publishes it was asked."""
    return value
