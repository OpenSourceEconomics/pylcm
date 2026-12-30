"""Per-regime canonicalisation: user regimes become engine `Regime` objects.

`prepare_model_structure` resolves the model-level structure every regime is
built against. `process_regimes` then compiles each regime's two phase
namespaces — grids, transition plans, constraint routes, and the `Q_and_F`,
`max_Q_over_a` and next-state closures each period needs.
Coverage — when each regime is solved — comes from
`_lcm.regime_building.schedules`, which both reachability and this build read.
"""

import functools
import inspect
import logging
from collections import defaultdict
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from itertools import product
from math import prod as math_prod
from typing import (
    Literal,
    Protocol,
    cast,
    no_type_check,
    runtime_checkable,
)

import jax
import numpy as np
from dags import concatenate_functions, get_annotations, with_signature
from dags.annotations import ensure_annotations_are_strings
from dags.signature import rename_arguments
from dags.tree import qname_from_tree_path, tree_path_from_qname
from jax import numpy as jnp
lazy from dags import get_ancestors

from _lcm.argument_annotations import (
    agreed_annotation,
    role_alias,
    variable_roles,
)
from _lcm.certainty_equivalent import (
    CertaintyEquivalent,
    LinearExpectation,
    MemberCertaintyEquivalents,
    aggregates_nonlinearly,
)
from _lcm.coarse_transition import _CoarseTransitionCell
from _lcm.composition_actions import CompositionActionFunctionDemand
from _lcm.constraints.dispositions import (
    CompileBoundary,
    ConstraintContext,
    Evaluate,
    Reject,
)
from _lcm.constraints.dynamic_bound import validate_declared_bounds
from _lcm.constraints.materialize import as_constraint_function
from _lcm.constraints.processed import (
    ProcessedConstraintsMapping,
    normalize_constraints,
)
from _lcm.constraints.routes import (
    BoundConstraint,
    ConstraintPlan,
    ConstraintSite,
    plan_constraints,
)
from _lcm.continuation import (
    ContinuationSpec,
    EGMContinuationSpec,
    FiniteOuterQuerySpec,
)
from _lcm.current_iid import CurrentIIDDrawPlan, CurrentIIDPlan
from _lcm.dtypes import canonical_float_dtype
from _lcm.egm.budget import (
    DCEGM_BUDGET_CONSTRAINT_NAME,
    INTRINSIC_BUDGET_SOLVERS,
    get_intrinsic_budget_constraint,
)
from _lcm.egm.carry import EGMCarry, build_template_egm_carry, shard_carry_template
from _lcm.egm.dcegm_query_model import DCEGMQueryModel
from _lcm.egm.nbegm import NBEGMRegistry
from _lcm.egm.nbegm_query_model import NBEGMQueryModel
from _lcm.egm.regime_introspection import (
    _get_discrete_state_names,
    _get_passive_state_names,
    _get_source_euler_state_name,
)
from _lcm.egm.scalar_query import ScalarEGMQueryModel

# Load the solver before model construction so import frames cannot retain a model.
from _lcm.egm.step import compute_egm_carry_length
from _lcm.egm.terminal import (
    N_STATELESS_CARRY_ROWS,
    get_brute_child_carry_producer,
    get_stateless_terminal_carry_producer,
    get_terminal_wealth_carry_producer,
)
from _lcm.egm.validation import (
    constraints_besides_the_borrowing_limit,
    processes_read_outside_resources,
    savings_stage_reads_euler_state,
)
from _lcm.engine import (
    EGMPolicyRead,
    FeasibilityPoolsByPeriod,
    NBEGMPolicyRead,
    NNBEGMPolicyRead,
    Regime,
    SimulationPhase,
    SolutionPhase,
    StateActionSpace,
    Variables,
    _fail_if_template_is_misplaced,
    placed_devices_for_ids,
)
from _lcm.execution.core_program import (
    CoreProgramGraphAware,
    CorePrograms,
    core_program_order,
)
from _lcm.execution.execution_plan import (
    ResolvedExecution,
    execution_over_visible_devices,
)
from _lcm.execution.placement import (
    PlacementRequest,
    SubmeshPlacement,
    plan_submesh_placement,
)
from _lcm.gated_edge import GatedEdge
from _lcm.grids import ContinuousGrid, Grid
from _lcm.grids.coordinates import get_irreg_coordinate, get_process_coordinate
from _lcm.identity_transition import _IdentityTransition
from _lcm.output_roles import OutputRole, in_role, target_role
from _lcm.params.edges import (
    is_gated_cell_slot,
    process_param_names,
    regime_kernel_params,
    target_grid_param_name,
)
from _lcm.params.processing import get_flat_param_names
from _lcm.params.regime_template import (
    EdgeVocabulary,
    _collect_all_functions_for_template,
    _fail_if_an_argument_names_another_regimes_variable,
    _undemanded_composition_action_helpers,
    create_edge_params_template,
    create_edge_vocabulary,
    create_regime_params_template,
    create_variable_owners,
)
from _lcm.post_decision_bound import PostDecisionBoundSpec
from _lcm.processes import _ContinuousStochasticProcess, _IIDProcess
from _lcm.processes.ar1_on_nodes import _TauchenOnNodesProcess
from _lcm.processes.state_conditioned import (
    Family,
    conditioned_row,
    gather_sigma,
    sigma_array_by_code,
    tauchen_mixture_row,
)
from _lcm.reachability import (
    ModelReachability,
    PhaseName,
    PhaseReachability,
    build_model_reachability,
    candidate_targets_from_transition,
)
from _lcm.regime_building.age_normalization import (
    AgeGridSchedule,
    PeriodizedEconFunction,
    PeriodizedUserFunction,
    PeriodRegimes,
    assert_continuation_grids_agree,
    continuation_group_key,
    continuation_info_lookup,
    expand_groups_to_periods,
    group_periods_by_key,
    normalize_age_specialization,
    periodized_tree_signature,
    resolve_periodized_nodes,
    resolve_periodized_pools_by_period,
    resolve_periodized_user_functions,
)
from _lcm.regime_building.canonicalize import canonicalize_phased_regimes
from _lcm.regime_building.collective import (
    ParetoWeights,
    build_pareto_weights,
    build_role_vocabulary,
    landing_member_index,
    member_name,
)
from _lcm.regime_building.decoupled import get_decoupled_Q_over_a
from _lcm.regime_building.diagnostics import _build_compute_intermediates_per_period
from _lcm.regime_building.finalize import FinalizedUserRegime
from _lcm.regime_building.fixed_components import FixedComponentLaw
from _lcm.regime_building.gated_edges import (
    EDGE_PERIOD_CONTEXT_ARGS,
    CompiledEdgeFold,
    ResolvedGatedEdge,
    ResolvedMemberRoute,
    build_fallback_state_projector,
    get_edge_fold,
    get_edge_simulate_gate_evaluator,
    source_reads_folded_wbar,
)
from _lcm.regime_building.invariant_blocking import bound_state_names
from _lcm.regime_building.lottery_contraction import LotteryContractionSource
from _lcm.regime_building.max_Q_over_a import (
    BoundedArgmaxOutput,
    get_argmax_and_max_Q_over_a,
)
from _lcm.regime_building.ndimage import map_coordinates
from _lcm.regime_building.next_state import get_next_state_function_for_simulation
from _lcm.regime_building.phases import (
    PhasedRegimeSpec,
    RegimePhaseSpec,
    _PhaseRegimeTransition,
    _PhaseStateTransition,
    normalize_all_regime_phases,
    phase_variation_paths,
)
from _lcm.regime_building.Q_and_F import (
    EDGE_REF_V_ARG,
    EdgeRows,
    GatedContinuationSchedule,
    GatedContinuationSpec,
    ResolvedProjectedRegimeValue,
    get_member_aggregator,
    get_Q_and_F_collective,
    get_Q_and_F_terminal_collective,
    has_objective_profile,
    partition_continuation_targets,
)
from _lcm.regime_building.schedules import PhaseLaw
from _lcm.regime_building.stochastic_state_transitions import (
    collect_stochastic_state_transitions,
)
from _lcm.regime_building.transition_invariants import (
    fail_if_transition_namespaces_are_mixed,
)
from _lcm.regime_building.V import VInterpolationInfo, create_v_interpolation_info
from _lcm.regime_law import RegimeLaw, RegimeLaws
from _lcm.shock_registry import ShockBinding
from _lcm.simulation.program_types import (
    _PerAgentFunction,
    route_output_roles,
    transition_output_roles,
)
from _lcm.simulation.programs import (
    attach_gated_simulation_programs,
    build_simulation_programs,
)
from _lcm.solution.contract import (
    ConstraintRouteContext,
    ContinuationPayload,
    PeriodKernel,
    SolutionKernels,
    SolverBuildContext,
    SolverModelContext,
    one_member_utility_name,
)
from _lcm.solution.shipped_solvers import (
    fail_if_replay_is_undeclared,
    fail_if_solver_is_not_shipped,
)
from _lcm.state_action_space import (
    create_state_action_space,
    with_simulated_actions,
)
from _lcm.time import (
    TimeAxis,
    coordinate_at,
    coordinate_kind,
    period_of_step,
    step_count,
)
from _lcm.transition_plans import (
    InterpolationBasisInfo,
    LotteryIndexCoordinate,
    LotteryLifetime,
    OriginalLotteryLayout,
    OutputProducerRef,
    ParameterBinding,
    PhysicalCoordinate,
    SupportOrigin,
    SupportSignature,
    TargetTransitionPlan,
    TargetTransitionPlans,
    TransitionLotteryInfo,
    TransitionOutputInfo,
    draws_transition_local_lottery,
)
from _lcm.typing import (
    AnnotationForm,
    ArgmaxQOverAFunction,
    ConstraintFunctionsMapping,
    EconFunction,
    EconFunctionArg,
    EconFunctionsMapping,
    EdgeParamsTemplate,
    EGMCarryProducer,
    FlatParams,
    FunctionName,
    NextStateSimulationFunction,
    ProcessName,
    PytreeValue,
    QAndFFunction,
    QualifiedName,
    RegimeName,
    RegimeNamesToIds,
    RegimeParamsTemplate,
    RegimeParamsTemplateNode,
    RegimeTransitionFunction,
    StateName,
    StateOrActionName,
    TransitionFunction,
    TransitionFunctionName,
    TransitionFunctionsMapping,
    VmappedRegimeTransitionFunction,
)
from _lcm.utils.containers import (
    by_position,
    ensure_containers_are_immutable,
    in_message_order,
    unique_in_order,
    values_in_order,
)
from _lcm.utils.dispatchers import simulation_spacemap, vmap_1d
from _lcm.utils.error_messages import format_messages
from _lcm.utils.functools import (
    _WrappedCallable,
    get_union_of_args,
    is_user_function,
    publish_signature,
)
from _lcm.utils.namespace import flatten_regime_namespace, unflatten_regime_namespace
from _lcm.variables import (
    from_regime,
    get_grids,
    simulate_action_grids,
    simulate_variables_from_regime,
)
from _lcm.zero_safe import Arithmetic
from lcm.additive_shock_transition import AdditiveShockTransition
from lcm.collective import ProjectedRegimeValue
from lcm.exceptions import (
    ExecutionPlanningError,
    InvalidRegimeTransitionProbabilitiesError,
    ModelInitializationError,
    RegimeInitializationError,
    UnsupportedOperationError,
)
from lcm.grids import DiscreteGrid, IrregSpacedGrid
from lcm.phased import Phased
from lcm.processes import (
    NormalIIDProcess,
    RouwenhorstAR1Process,
    TauchenAR1Process,
    TauchenNormalMixtureAR1Process,
)
from lcm.regime import Regime as UserRegime
from lcm.regime import StateEntry, StateTransitionEntry
from lcm.shocks import ShockGroupName
from lcm.solver_api import (
    EGM_CONTINUATION,
    ArtifactKey,
    ContinuationCapabilities,
    ContinuationReader,
    DeclaredReplay,
    ExecutableReplayRoute,
    KernelOutput,
)
from lcm.solvers import (
    DCEGM,
    EGM,
    NBEGM,
    NNBEGM,
    AdaptiveOuterMesh,
    FiniteOuterGrid,
    GridSearch,
    Solver,
    UniformObservedFixedCost,
)
from lcm.state_conditioned import StateConditioned
from lcm.transition import (
    AgeSpecializedGrid,
    JointTransition,
    StochasticTransition,
    Transition,
    freeze_joint_support,
)
from lcm.typing import (
    ActionName,
    BoolND,
    Float1D,
    FloatND,
    Int1D,
    IntND,
    ParameterName,
    Phase,
    ReferenceName,
    UserFunction,
)
lazy from _lcm.composition_queries import install_composition_policy_queries
lazy from _lcm.continuation import (
    EGMRowTopologySpec,
    _query_evaluator_contract,
    build_query_model_authority,
)
lazy from _lcm.egm.nbegm import collect_nbegm_metadata
lazy from _lcm.egm.nbegm_constraint_boundaries import (
    build_nbegm_feasibility_boundary_compiler,
)
lazy from _lcm.egm.nbegm_query_model import derive_finite_inner_models
lazy from _lcm.regime_building.broadcast import root_functions
lazy from _lcm.regime_building.Q_and_F import BoundedQAndF, has_action_integrity
lazy from _lcm.simulation.composition_actions import (
    install_composition_simulation_queries,
)
lazy from _lcm.simulation.program_arguments import ACTIVE_AGENTS_ARGUMENT
lazy from _lcm.solution.dcegm import ExactEnvelope, SegmentEnvelope, _BoundDCEGM
lazy from _lcm.solution.egm import _BoundEGM
lazy from _lcm.solution.feasibility import (
    BoundedResult,
    reduce_bound_input_status,
    reduce_continuation_read_counts,
    reduce_query_input_status,
)
lazy from _lcm.solution.nbegm import (
    _BoundNBEGM,
    _normalize_case_boundary,
    build_nbegm_interval_recipe,
)
lazy from _lcm.solution.negm import _BoundNEGM
lazy from _lcm.solution.nnbegm import _BoundNNBEGM, _fail_if_nnbegm_phase_variation
lazy from lcm.condition import Ref

type _TransitionBundles = frozendict[
    RegimeName,
    frozendict[TransitionFunctionName, UserFunction | _CoarseTransitionCell],
]


@dataclass(frozen=True, kw_only=True)
class PreparedModelStructure:
    """Construction-time declarations shared by validation and compilation."""

    representative_user_regimes: frozendict[RegimeName, FinalizedUserRegime]
    """Age-normalized user regimes used for phase compilation."""

    value_periods_by_regime: frozendict[RegimeName, tuple[int, ...]] | None = None
    """Actual stored Full periods; query-only contexts publish no value bank."""
    original_periods_by_regime: frozendict[RegimeName, tuple[int, ...]] = frozendict({})
    """Physical entry cohorts, before any same-period composition action routes them."""

    query_periods_by_phase: frozendict[str, frozendict[RegimeName, tuple[int, ...]]] = (
        frozendict({})
    )
    """Canonical query Q/F periods, independent of physical source occupancy."""

    composition_action_function_demand: CompositionActionFunctionDemand | None = None
    """Exact phase callback paths demanded by Full/Participating policy contexts."""

    current_iid_bindings: frozendict[
        tuple[RegimeName, Phase, ShockGroupName], ShockBinding
    ] = frozendict({})
    """Current-phase innovation bindings supplied by model authority."""

    laws: RegimeLaws
    """Each regime's law, bound from `Model(edges=...)`, by regime name."""

    phased_specs: frozendict[RegimeName, PhasedRegimeSpec]
    """Age-normalized phase declarations."""

    grid_schedule: AgeGridSchedule | None
    """Concrete period grids for age-specialized states."""

    period_regimes: PeriodRegimes | None
    """Every regime's declaration resolved at each period, or `None`."""

    reachability: ModelReachability
    """Static solution and simulation regime graphs."""

    active_periods_by_regime: frozendict[RegimeName, tuple[int, ...]]
    """Periods in which each regime is locally active."""

    gated_source_periods: frozendict[tuple[RegimeName, RegimeName], tuple[int, ...]]
    """Per `(source, target)` gated edge, the source periods whose selected law
    declares the gate."""

    declared_transitions: frozendict[RegimeName, tuple[Transition, ...]]
    """Per source regime, its `Transition` declarations in `Model(edges=...)`,
    which the `edges` parameter template is read off."""

    demanded_edge_laws: frozendict[RegimeName, tuple[PhaseLaw, ...]]
    """Per nonterminal source regime, its declared laws at the demanded periods,
    which decide each `edges` parameter's numeric role."""

    declared_edge_vocabulary: frozendict[RegimeName, EdgeVocabulary]
    """Per regime, the names it declares before demand prunes any, which the
    declared laws read as variables rather than parameters."""

    post_decision_order: frozendict[RegimeName, tuple[StateName, ...]] = frozendict()
    """Removed state names followed by post-decision shocks in group order."""

    post_decision_shocks: frozendict[RegimeName, frozendict[StateName, _IIDProcess]] = (
        frozendict({})
    )
    """Per regime, the post-decision shocks its transitions read.

    They are no states of the regime; a law toward any target that reads one's
    draw takes it from these nodes as a transition-local lottery. Simulation draws
    it from the shock's law unless its process asks for its nodes.
    """

    broadcast_variables: frozendict[RegimeName, frozenset[StateOrActionName]] = (
        frozendict({})
    )
    """Per regime, state names merged from the model-level state slot.

    Action names are excluded: a masked model action can share its name with a
    regime-local state. Error messages read this state provenance to say whether
    a regime carries a state from its own `Regime(states=...)` or from
    `Model(states=...)`.
    """


def prepare_model_structure(
    *,
    regime_names_by_id: tuple[RegimeName, ...],
    user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    laws: RegimeLaws,
    ages: TimeAxis,
    active_periods_by_regime: frozendict[RegimeName, tuple[int, ...]],
    support_by_phase: frozendict[
        str, frozendict[RegimeName, frozendict[int, tuple[RegimeName, ...]]]
    ],
    gated_source_periods: frozendict[tuple[RegimeName, RegimeName], tuple[int, ...]],
    declared_transitions: frozendict[RegimeName, tuple[Transition, ...]],
    demanded_edge_laws: frozendict[RegimeName, tuple[PhaseLaw, ...]],
    declared_edge_vocabulary: frozendict[RegimeName, EdgeVocabulary],
    visited_periods_by_regime: frozendict[RegimeName, tuple[int, ...]] | None = None,
    value_periods_by_regime: frozendict[RegimeName, tuple[int, ...]] | None = None,
    original_periods_by_regime: frozendict[RegimeName, tuple[int, ...]] = frozendict(
        {}
    ),
    query_periods_by_phase: frozendict[
        str, frozendict[RegimeName, tuple[int, ...]]
    ] = frozendict({}),
    composition_action_function_demand: CompositionActionFunctionDemand | None = None,
    post_decision_order: frozendict[RegimeName, tuple[StateName, ...]] = frozendict(),
    post_decision_shocks: frozendict[RegimeName, frozendict[StateName, _IIDProcess]]
    | None = None,
    broadcast_variables: frozendict[RegimeName, frozenset[StateOrActionName]]
    | None = None,
) -> PreparedModelStructure:
    """Prepare normalized declarations and static phase graphs once.

    `active_periods_by_regime`, `support_by_phase` and `gated_source_periods`
    are the coverage, the per-period targets and the per-edge gated source
    periods resolved once from the declarations by the caller;
    `visited_periods_by_regime` are the periods an agent can occupy, where the
    simulate graph is active. `declared_transitions` are the `Transition`s as
    `Model(edges=...)` declares them and `declared_edge_vocabulary` the names
    each regime declares before demand prunes any. `broadcast_variables` are,
    per regime, the state names merged in from `Model(states=...)`.
    """
    raw_phase_specs = normalize_all_regime_phases(user_regimes=user_regimes, laws=laws)
    simulation_context_periods = frozendict(
        {
            name: tuple(
                sorted(
                    set(
                        (visited_periods_by_regime or active_periods_by_regime).get(
                            name, ()
                        )
                    )
                    | set(query_periods_by_phase.get("simulation", {}).get(name, ()))
                )
            )
            for name in user_regimes
        }
    )
    age_normalization = normalize_age_specialization(
        user_regimes=user_regimes,
        phased_specs=raw_phase_specs,
        ages=ages,
        active_periods_by_regime=active_periods_by_regime,
        visited_periods_by_regime=simulation_context_periods,
    )
    phased_specs = age_normalization.phased_specs
    try:
        reachability = build_model_reachability(
            regime_names_by_id=regime_names_by_id,
            n_steps=step_count(ages),
            active_periods_by_regime=active_periods_by_regime,
            support_by_phase=support_by_phase,
            terminal_regimes=frozenset(
                name for name, law in laws.items() if law.terminal
            ),
            visited_periods_by_regime=visited_periods_by_regime,
            ages=ages,
        )
    except ValueError as error:
        raise ModelInitializationError(str(error)) from error
    return PreparedModelStructure(
        original_periods_by_regime=frozendict(original_periods_by_regime),
        composition_action_function_demand=composition_action_function_demand,
        value_periods_by_regime=None
        if value_periods_by_regime is None
        else frozendict(value_periods_by_regime),
        query_periods_by_phase=frozendict(
            {
                phase: frozendict(steps)
                for phase, steps in query_periods_by_phase.items()
            }
        ),
        representative_user_regimes=age_normalization.representative_user_regimes,
        laws=laws,
        phased_specs=phased_specs,
        grid_schedule=age_normalization.grid_schedule,
        period_regimes=age_normalization.period_regimes,
        reachability=reachability,
        active_periods_by_regime=active_periods_by_regime,
        gated_source_periods=gated_source_periods,
        declared_transitions=frozendict(declared_transitions),
        demanded_edge_laws=frozendict(demanded_edge_laws),
        declared_edge_vocabulary=frozendict(declared_edge_vocabulary),
        post_decision_order=post_decision_order,
        post_decision_shocks=frozendict(
            {
                name: frozendict(processes)
                for name, processes in (post_decision_shocks or {}).items()
            }
        ),
        broadcast_variables=frozendict(broadcast_variables or {}),
    )


def process_regimes(
    *,
    user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    ages: TimeAxis,
    regime_names_to_ids: RegimeNamesToIds,
    enable_jit: bool,
    prepared_structure: PreparedModelStructure,
    execution: ResolvedExecution | None = None,
) -> frozendict[RegimeName, Regime]:
    """Preserve the ordinary preparation/finalization schedule."""
    builder = prepare_regime_builder(
        ages=ages,
        user_regimes=user_regimes,
        regime_names_to_ids=regime_names_to_ids,
        enable_jit=enable_jit,
        prepared_structure=prepared_structure,
        execution=execution,
    )
    return finish_regime_builder(
        builder=builder,
        ages=ages,
        user_regimes=user_regimes,
        prepared_structure=prepared_structure,
        enable_jit=enable_jit,
        regime_names_to_ids=regime_names_to_ids,
    )


def prepare_regime_builder(
    *,
    user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    ages: TimeAxis,
    regime_names_to_ids: RegimeNamesToIds,
    enable_jit: bool,
    prepared_structure: PreparedModelStructure,
    execution: ResolvedExecution | None = None,
) -> _CanonicalRegimeBuilder:
    """Process finalized regimes into canonical regimes.

    Normalizes phases, then age specialization (the single model-level boundary
    that resolves every `AgeSpecializedFunction` / `AgeSpecializedGrid` into
    concrete build-time objects), then canonicalizes every regime's laws into
    target-granular form, then compiles the per-phase function sets. Stochastic
    process transitions are generated from the grid's intrinsic transition logic.

    Args:
        user_regimes: Mapping of regime names to finalized regimes.
        ages: The AgeGrid for the model.
        regime_names_to_ids: Immutable mapping of regime names to integer indices.
        enable_jit: Whether to jit the functions of the canonical regime.
        prepared_structure: Normalized declarations and static phase graphs,
            from `prepare_model_structure`. The caller builds this once and
            shares it with every other consumer that needs the same
            reachability graph, instead of each recomputing its own copy.
        execution: The hardware-local facts the model resolved — the devices
            every regime is placed on. `None` resolves the inert configuration
            against every visible device.

    Returns:
        The processed canonical regimes.

    """
    resolved_execution = (
        execution_over_visible_devices() if execution is None else execution
    )
    representative_user_regimes = prepared_structure.representative_user_regimes
    laws = prepared_structure.laws
    phased_specs = prepared_structure.phased_specs
    grid_schedule = prepared_structure.grid_schedule
    reachability = prepared_structure.reachability
    regimes_to_active_periods = prepared_structure.active_periods_by_regime
    all_regime_names = frozenset(user_regimes)
    state_handoff_errors = _state_handoff_errors(
        phase_name="solution",
        phase_reachability=reachability.solution,
        specs=phased_specs,
        ages=ages,
        broadcast_variables=prepared_structure.broadcast_variables,
    )
    state_handoff_errors += _state_handoff_errors(
        phase_name="simulation",
        phase_reachability=reachability.simulation,
        specs=phased_specs,
        ages=ages,
        broadcast_variables=prepared_structure.broadcast_variables,
    )
    if state_handoff_errors:
        raise ModelInitializationError(format_messages(state_handoff_errors))
    _fail_if_certainty_equivalent_reads_averaged_shocks(
        user_regimes=representative_user_regimes,
        reachability=reachability,
        current_iid_bindings=prepared_structure.current_iid_bindings,
    )

    # DC-EGM regimes must satisfy the EGM model contract before any kernel is built.
    # `Model.__init__` validates earlier (so contract violations beat the generic
    # unused-variable check); this call covers direct `process_regimes` callers.
    # Validation reads the representative regimes: the contract is about a state's
    # kind and shape, both invariant across ages, and a raw `AgeSpecializedGrid`
    # marker is not a `Grid`, so a type-filtered collection of continuous states
    # would drop it. Phase variation is read off the declarations instead: two
    # variants may agree at the representative age and differ at a later one.
    phase_variations = frozendict(
        {
            name: phase_variation_paths(user_regime=regime, law=laws[name])
            for name, regime in user_regimes.items()
        }
    )
    for regime_name, user_regime in representative_user_regimes.items():
        fail_if_solver_is_not_shipped(
            solver=user_regime.solver, regime_name=regime_name
        )
        user_regime.solver.validate_model(
            context=SolverModelContext(
                regime_name=regime_name,
                user_regimes=representative_user_regimes,
                laws=laws,
                solve_functions=phased_specs[regime_name].solution.functions,
                phase_variation_paths=phase_variations[regime_name],
                solution_reachability=reachability.solution,
            )
        )

    # Per-period continuation interpolation info, built from the schedule's cached
    # concrete grids (never an age factory). `None` for an age-invariant model.
    period_to_regime_v_interp = _build_period_v_interpolation_info(
        representative_user_regimes=representative_user_regimes,
        grid_schedule=grid_schedule,
        sharded_state_names=resolved_execution.sharded_states,
    )

    # The canonical specs hold every law in target-granular form, resolved per
    # phase: the simulate slice additionally holds every carried-only state
    # and its law of motion, so the canonical mapping carries the law toward
    # each retained target that carries the state — including targets reached
    # through nothing but the carried state.
    specs = canonicalize_phased_regimes(
        raw_specs=phased_specs,
        all_regime_names=all_regime_names,
        solution_reachability=reachability.solution,
        simulation_reachability=reachability.simulation,
    )
    solve_nested_transitions = frozendict(
        {
            regime_name: _extract_phase_transitions(phase_slice=spec.solution)
            for regime_name, spec in specs.items()
        }
    )
    simulate_nested_transitions = frozendict(
        {
            regime_name: _extract_phase_transitions(phase_slice=spec.simulation)
            for regime_name, spec in specs.items()
        }
    )
    _fail_if_collective_regime_targets_unsupported(
        user_regimes=user_regimes,
        laws=laws,
        nested_transitions_by_regime=solve_nested_transitions,
    )
    _validate_categoricals(
        user_regimes=representative_user_regimes, reachability=reachability
    )

    regime_to_variables = frozendict(
        {
            regime_name: from_regime(
                user_regime=user_regime,
                sharded_state_names=resolved_execution.sharded_states,
            )
            for regime_name, user_regime in representative_user_regimes.items()
        }
    )
    all_grids = frozendict(
        {
            regime_name: get_grids(
                user_regime=user_regime,
                sharded_state_names=resolved_execution.sharded_states,
            )
            for regime_name, user_regime in representative_user_regimes.items()
        }
    )
    _validate_all_conditioned_processes(all_grids=all_grids, specs=specs)
    # Only a state can be entered: entry places a next-period value on the
    # target's support, and an action is chosen inside the target's own period,
    # so it has no axis in that regime's value function to place anything on.
    # Every consumer that asks what a target offers a source therefore reads
    # this, never `all_grids`.
    state_grids = frozendict(
        {
            regime_name: frozendict(
                {
                    name: grid
                    for name, grid in grids.items()
                    if name in regime_to_variables[regime_name].state_names
                }
            )
            for regime_name, grids in all_grids.items()
        }
    )

    sharded_state_names_by_regime = frozendict(
        {
            regime_name: resolved_execution.sharded_states.intersection(
                regime_to_variables[regime_name].state_names
            )
            for regime_name in user_regimes
        }
    )
    # The planner numbers its blocks from zero, so its ids are positions in the
    # model's device list; the model's own ids are read back out of it here.
    placement = _placement_on_model_devices(
        placement=plan_submesh_placement(
            requests=tuple(
                PlacementRequest(
                    regime_name=regime_name,
                    distributed_extents=tuple(
                        _declared_extent(
                            grid=all_grids[regime_name][name],
                        )
                        for name in regime_to_variables[regime_name].state_names
                        if name in sharded_state_names_by_regime[regime_name]
                    ),
                    active_periods=tuple(regimes_to_active_periods[regime_name]),
                    template_bytes=_value_template_bytes(
                        state_grids=state_grids[regime_name],
                    ),
                    action_partitions=resolved_execution.action_partitions_for(
                        regime_name=regime_name
                    ),
                )
                for regime_name in reachability.solution.regime_names_by_id
            ),
            n_devices=len(resolved_execution.device_ids),
        ),
        device_ids=resolved_execution.device_ids,
    )

    regime_to_v_interpolation_info = frozendict(
        {
            regime_name: create_v_interpolation_info(
                user_regime=user_regime,
                sharded_state_names=sharded_state_names_by_regime[regime_name],
            )
            for regime_name, user_regime in representative_user_regimes.items()
        }
    )
    state_action_spaces = frozendict(
        {
            regime_name: create_state_action_space(
                variables=regime_to_variables[regime_name],
                grids=all_grids[regime_name],
            )
            for regime_name in user_regimes
        }
    )

    # Gated-edge declarations are a cross-regime
    # contract — validate endpoints, member layout, and projection coverage
    # before any kernel is built.
    _fail_if_gated_edges_invalid(
        user_regimes=user_regimes,
        laws=laws,
        representative_user_regimes=representative_user_regimes,
        regime_to_v_interpolation_info=regime_to_v_interpolation_info,
        regimes_to_active_periods=regimes_to_active_periods,
        gated_source_periods=prepared_structure.gated_source_periods,
    )

    # The regimes a continuation-based solver can transition into. Only these
    # owe a continuation carry, so only these get the engine-side carry producer
    # composed around their period kernels. A regime no such solver reaches
    # keeps whatever kernel its own solver built, however its states are
    # shaped — a `GridSearch` regime whose first declared state happens to be
    # continuous is not thereby anyone's continuation target.
    continuation_demands = _continuation_demands(
        user_regimes=user_regimes,
        phase_reachability=reachability.solution,
    )
    # Only the EGM continuation has an engine-side producer; a target owing
    # any other key must publish it from its own solver.
    egm_continuation_targets = frozenset(
        target
        for _source, target, key in continuation_demands
        if key == EGM_CONTINUATION
    )

    # Each regime's flat param names in the engine's binding vocabulary, keyed
    # by regime. A DC-EGM source regime that carries into a *different* target
    # regime evaluates that target's resources / transition functions in its
    # per-asset-node solve, so it must know the target's param leaves (e.g. a
    # pension factor the source itself never reads); the kernel binds them from
    # the union of the source and its reachable carry targets' fixed params.
    # A gated edge's callables are discovered against the ONE regime they run on,
    # so the edge template reads a per-regime vocabulary. It joins the
    # representative regime's names with those the regime declares before demand
    # prunes any: a declared law, and a regime function nothing demands, keeps
    # every variable it reads as a variable.
    runtime_edge_vocabulary = create_edge_vocabulary(
        user_regimes=representative_user_regimes
    )
    edge_vocabulary = frozendict(
        {
            name: vocabulary | prepared_structure.declared_edge_vocabulary[name]
            for name, vocabulary in runtime_edge_vocabulary.items()
        }
    )
    current_iid_helpers = {
        regime_name: frozenset(
            name
            for (
                owner,
                _,
                _,
            ), binding in prepared_structure.current_iid_bindings.items()
            if owner == regime_name
            for name in binding.functions
        )
        for regime_name in representative_user_regimes
    }
    # A regime's callables read its own states and actions, a gate and a route
    # projection those of the target; a state or action of another regime is refused.
    variable_owners = create_variable_owners(
        user_regimes=representative_user_regimes,
        regime_names=tuple(
            by_position(
                items=representative_user_regimes,
                position=regime_names_to_ids.__getitem__,
            )
        ),
    )
    for (
        regime_name,
        phase,
        group_name,
    ) in in_message_order(prepared_structure.current_iid_bindings):
        binding = prepared_structure.current_iid_bindings[
            regime_name, phase, group_name
        ]
        _fail_if_an_argument_names_another_regimes_variable(
            regime_name=regime_name,
            # Generated slots (including corr) are owned by the group.
            branches=frozendict(
                {
                    name: binding.params_template[name]
                    for name in in_message_order(binding.callable_parameters)
                }
            ),
            variable_owners=variable_owners,
            reader=f"The law of shock group '{group_name}' in regime '{regime_name}'",
        )
    regime_to_params_template = frozendict(
        {
            # The representative regime already carries first-active concrete
            # functions and representative-age grids, so the template is built
            # from it and needs no age argument of its own. The other regimes'
            # state names are what let a `next_<state>` argument be classified by
            # the role that reads it rather than mistaken for a parameter. A
            # post-decision shock is no state of any regime, but its draw is a
            # transition value all the same.
            regime_name: create_regime_params_template(
                composition_action_helper_roots=_ordinary_query_helper_roots(
                    regime_name=regime_name,
                    user_regime=user_regime,
                    laws=laws,
                ),
                composition_action_function_paths=None
                if prepared_structure.composition_action_function_demand is None
                else prepared_structure.composition_action_function_demand[regime_name],
                current_iid_helpers=current_iid_helpers[regime_name],
                user_regime=user_regime,
                law=laws[regime_name],
                regime_name=regime_name,
                variable_owners=variable_owners,
                other_regime_state_names=frozenset(
                    state_name
                    for other_name, other in representative_user_regimes.items()
                    if other_name != regime_name
                    for state_name in other.states
                )
                | frozenset(
                    state_name
                    for shocks in prepared_structure.post_decision_shocks.values()
                    for state_name in shocks
                ),
                declared_variables=edge_vocabulary[regime_name].variables
                | frozenset(
                    name
                    for (
                        owner,
                        _,
                        _,
                    ), binding in prepared_structure.current_iid_bindings.items()
                    if owner == regime_name
                    for name in binding.group.shocks
                ),
            )
            for regime_name, user_regime in representative_user_regimes.items()
        }
    )
    # Read off the declared laws rather than the bound ones, so the slots do not
    # depend on the horizon or on the cells a fixed zero prunes.
    regime_to_edge_params_template = frozendict(
        {
            regime_name: create_edge_params_template(
                source=regime_name,
                declared_transitions=prepared_structure.declared_transitions.get(
                    regime_name, ()
                ),
                demanded_laws=prepared_structure.demanded_edge_laws.get(
                    regime_name, ()
                ),
                vocabulary_by_regime=edge_vocabulary,
                variable_owners=variable_owners,
            )
            for regime_name in representative_user_regimes
        }
    )
    regime_to_granular_param_expansions = frozendict(
        {
            regime_name: _granular_param_expansions(
                nested_transitions_by_phase=(
                    solve_nested_transitions[regime_name],
                    simulate_nested_transitions[regime_name],
                ),
                regime_params_template=regime_to_params_template[regime_name],
                declaration_param_expansions=_declaration_param_expansions(
                    source_regime_name=regime_name,
                    specs=phased_specs,
                    all_regime_names=all_regime_names,
                    regime_params_template=regime_to_params_template[regime_name],
                ),
            )
            for regime_name in user_regimes
        }
    )
    # A continuation interpolates on its target's grids and draws from its target's
    # processes; a gated edge also interpolates on a projected landing's grids. The
    # template lists what the parameters supply for each of them.
    regime_to_target_grid_params = frozendict(
        {
            regime_name: frozenset(
                target_grid_param_name(target=target, state=state, param=param)
                for target in frozenset(solve_nested_transitions[regime_name])
                | frozenset(simulate_nested_transitions[regime_name])
                | _edge_reference_regimes(law=laws[regime_name])
                for state, grid in representative_user_regimes[target].states.items()
                if _is_grid_with_params(grid)
                for param in regime_to_params_template[target].get(state, {})
            )
            for regime_name in user_regimes
        }
    )
    regime_to_flat_param_names = frozendict(
        {
            regime_name: _engine_flat_param_names(
                regime_params_template=regime_to_params_template[regime_name],
                granular_param_expansions=regime_to_granular_param_expansions[
                    regime_name
                ],
                edge_params_template=regime_to_edge_params_template[regime_name],
            )
            | regime_to_target_grid_params[regime_name]
            for regime_name in user_regimes
        }
    )

    specs = frozendict(
        {
            name: _without_undemanded_composition_action_helpers(
                spec=specs[name],
                excluded=_undemanded_composition_action_helpers(
                    user_regime=user_regime,
                    template_functions=_collect_all_functions_for_template(
                        user_regime=user_regime, law=laws[name]
                    ),
                    composition_action_function_paths=None
                    if prepared_structure.composition_action_function_demand is None
                    else prepared_structure.composition_action_function_demand[name],
                    current_iid_helpers=current_iid_helpers[name],
                    ordinary_roots=_ordinary_query_helper_roots(
                        regime_name=name, user_regime=user_regime, laws=laws
                    ),
                ),
            )
            for name, user_regime in representative_user_regimes.items()
        }
    )

    return _CanonicalRegimeBuilder(
        current_iid_bindings=prepared_structure.current_iid_bindings,
        ages=ages,
        post_decision_bounds=frozendict(
            {
                name: validate_declared_bounds(
                    user_regime=user_regime,
                    regime_name=name,
                    law=laws[name],
                    ages=ages,
                    periods=regimes_to_active_periods.get(name, ()),
                )
                for name, user_regime in user_regimes.items()
            }
        ),
        all_grids=all_grids,
        axis_widths=resolved_execution.axis_widths,
        axis_widths_by_regime=resolved_execution.axis_widths_by_regime,
        device_memory_bytes=resolved_execution.device_memory_bytes,
        arithmetic=resolved_execution.arithmetic,
        egm_continuation_targets=egm_continuation_targets,
        continuation_demands=continuation_demands,
        enable_jit=enable_jit,
        post_decision_order=prepared_structure.post_decision_order,
        post_decision_shocks=prepared_structure.post_decision_shocks,
        grid_schedule=grid_schedule,
        period_regimes=prepared_structure.period_regimes,
        period_to_regime_v_interp=period_to_regime_v_interp,
        phased_specs=phased_specs,
        placement=placement,
        sharded_state_names_by_regime=sharded_state_names_by_regime,
        invariant_block_widths=resolved_execution.invariant_block_widths,
        action_partitions=resolved_execution.action_partitions,
        reachability=reachability,
        regime_names_to_ids=regime_names_to_ids,
        regime_to_flat_param_names=regime_to_flat_param_names,
        regime_to_granular_param_expansions=regime_to_granular_param_expansions,
        regime_to_target_grid_params=regime_to_target_grid_params,
        regime_to_params_template=regime_to_params_template,
        regime_to_edge_params_template=regime_to_edge_params_template,
        regime_to_v_interpolation_info=regime_to_v_interpolation_info,
        regime_to_variables=regime_to_variables,
        regimes_to_active_periods=regimes_to_active_periods,
        value_periods_by_regime=prepared_structure.value_periods_by_regime,
        original_periods_by_regime=prepared_structure.original_periods_by_regime,
        query_periods_by_phase=prepared_structure.query_periods_by_phase,
        representative_user_regimes=representative_user_regimes,
        phase_variations=phase_variations,
        laws=laws,
        simulate_nested_transitions=frozendict(simulate_nested_transitions),
        solve_nested_transitions=frozendict(solve_nested_transitions),
        specs=specs,
        state_action_spaces=state_action_spaces,
        state_grids=state_grids,
    )


def finish_regime_builder(
    *,
    builder: _CanonicalRegimeBuilder,
    ages: TimeAxis,
    user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    prepared_structure: PreparedModelStructure,
    enable_jit: bool,
    regime_names_to_ids: RegimeNamesToIds,
) -> frozendict[RegimeName, Regime]:
    """Finish genuine prepared metadata through the original canonical builder."""
    laws = builder.laws
    regime_to_v_interpolation_info = builder.regime_to_v_interpolation_info
    period_to_regime_v_interp = builder.period_to_regime_v_interp
    grid_schedule = builder.grid_schedule
    continuation_demands = builder.continuation_demands
    canonical_regimes = builder(gated_continuations_by_source=frozendict({}))

    # Build the gated-edge folds in a second pass, now
    # that every regime's grid and processed functions are known. Each edge's
    # fold lands on its TARGET regime's grid and reads the target's functions, so
    # it can only be built after all regimes exist.
    canonical_regimes = _attach_gated_edge_folds(
        canonical_regimes=canonical_regimes,
        gated_source_periods=prepared_structure.gated_source_periods,
        user_regimes=user_regimes,
        laws=laws,
        regime_to_v_interpolation_info=regime_to_v_interpolation_info,
        period_to_regime_v_interp=period_to_regime_v_interp,
        grid_schedule=grid_schedule,
        enable_jit=enable_jit,
    )

    # A gated source's continuation reads its target's operand channels and
    # gates them at the point it lands on, so its kernels need a combiner that
    # exists only once the folds are compiled. Rebuild those regimes with it;
    # the folds read no source kernel, so re-attaching them to the fresh regimes
    # reproduces the same compiled objects.
    gated_continuations_by_source = _gated_continuation_specs(
        canonical_regimes=canonical_regimes, ages=ages
    )
    if gated_continuations_by_source:
        canonical_regimes = _attach_gated_edge_folds(
            canonical_regimes=builder(
                gated_continuations_by_source=gated_continuations_by_source
            ),
            gated_source_periods=prepared_structure.gated_source_periods,
            user_regimes=user_regimes,
            laws=laws,
            regime_to_v_interpolation_info=regime_to_v_interpolation_info,
            period_to_regime_v_interp=period_to_regime_v_interp,
            grid_schedule=grid_schedule,
            enable_jit=enable_jit,
        )

    canonical_regimes = attach_gated_simulation_programs(
        regimes=canonical_regimes, regime_names_to_ids=regime_names_to_ids
    )

    _fail_if_a_continuation_demand_is_unmet(
        demands=continuation_demands,
        canonical_regimes=canonical_regimes,
        user_regimes=user_regimes,
    )

    if prepared_structure.value_periods_by_regime is not None:
        canonical_regimes = frozendict(
            {
                name: dataclass_replace(
                    regime,
                    active_periods=prepared_structure.value_periods_by_regime.get(
                        name, ()
                    ),
                )
                for name, regime in canonical_regimes.items()
            }
        )
    return ensure_containers_are_immutable(canonical_regimes)


def _without_undemanded_composition_action_helpers(
    *, spec: PhasedRegimeSpec, excluded: frozenset[FunctionName]
) -> PhasedRegimeSpec:
    """Prune the same exclusive callback closure from canonical runtime pools."""
    return dataclass_replace(
        spec,
        **{
            phase: dataclass_replace(
                getattr(spec, phase),
                functions=frozendict(
                    {
                        name: function
                        for name, function in getattr(spec, phase).functions.items()
                        if name not in excluded
                    }
                ),
            )
            for phase in ("solution", "simulation")
        },
    )


def _ordinary_query_helper_roots(
    *, regime_name: RegimeName, user_regime: FinalizedUserRegime, laws: RegimeLaws
) -> frozendict[Phase, tuple[UserFunction, ...]]:
    """Protect helpers read by valuation, reports, laws and incoming edge callbacks."""
    return frozendict(
        {
            phase: tuple(
                function
                for name, function in root_functions(  # noqa: MOR002 - seed a transitive set of reads
                    regime_name=regime_name, regime=user_regime, laws=laws, phase=phase
                ).items()
                if not name.startswith("composition_action__")
            )
            for phase in ("solve", "simulate")
        }
    )


def _value_template_bytes(
    *,
    state_grids: frozendict[StateName, Grid],
) -> int:
    """Return the bytes of a regime's value template, the planner's footprint weight.

    Every state grid contributes its declared extent.

    Args:
        state_grids: Mapping of the regime's state names to their grids.

    Returns:
        The number of bytes one value template of the regime occupies.

    """
    item_bytes = jnp.zeros(()).dtype.itemsize
    return item_bytes * math_prod(
        _declared_extent(grid=grid) for grid in state_grids.values()
    )


def _placement_on_model_devices(
    *, placement: SubmeshPlacement, device_ids: tuple[int, ...]
) -> SubmeshPlacement:
    """Translate a placement's block positions into the model's device ids.

    The planner assigns positions `0 .. n_devices - 1`; a model running on a
    subset of the visible devices reads those positions as offsets into its own
    ascending id list.

    Args:
        placement: The planner's assignment, in block positions.
        device_ids: The model's device ids, ascending.

    Returns:
        The same assignment, addressed by device id.

    """
    return SubmeshPlacement(
        device_ids_by_regime=frozendict(
            {
                regime_name: tuple(device_ids[position] for position in positions)
                for regime_name, positions in placement.device_ids_by_regime.items()
            }
        ),
        n_devices=placement.n_devices,
    )


def _declared_extent(*, grid: Grid) -> int:
    """Return a grid's axis length as declared, without materialising its points.

    A grid whose points arrive with the parameters holds no array at model
    build, so the count it declares is the only extent there is; every other
    grid declares the same length it materialises.

    Args:
        grid: The state or action grid whose axis length is wanted.

    Returns:
        The number of points on the grid's axis.

    """
    if isinstance(grid, DiscreteGrid):
        return len(grid.categories)
    declared = getattr(grid, "n_points", None)
    if declared is None:
        return int(grid.to_jax().shape[0])
    return int(declared)


@dataclass(frozen=True, kw_only=True)
class _PreparedCanonicalSolution:
    """Source metadata shared by genuine solve and simulation phase assembly."""

    solution: _PreparedSolutionPhase
    invariant_bindings: tuple[StateName, ...]
    gated_continuations: frozendict[RegimeName, GatedContinuationSchedule]


@dataclass(frozen=True, kw_only=True)
class RegimeParameterMetadata:
    """Actual normalized namespaces and demand clocks, before solver programs."""

    regime_params_template: RegimeParamsTemplate
    edge_params_template: EdgeParamsTemplate
    granular_param_expansions: frozendict[FunctionName, tuple[str, ...]]
    target_grid_params: frozenset[QualifiedName]
    active_periods: tuple[int, ...]
    required_periods: tuple[int, ...]


@dataclass(frozen=True, kw_only=True, eq=False)
class _CanonicalRegimeBuilder:
    """Build every regime's canonical form from one model's resolved declarations.

    Every model-wide object the build reads is an explicit field, so the builder
    and the declarations it stands on stay reachable only through the
    `process_regimes` call that constructed it.
    """

    ages: TimeAxis
    """The AgeGrid for the model."""

    current_iid_bindings: frozendict[
        tuple[RegimeName, Phase, ShockGroupName], ShockBinding
    ] = frozendict({})
    """Model-owned innovation declarations by consumer and phase."""

    post_decision_bounds: frozendict[RegimeName, tuple[PostDecisionBoundSpec, ...]]
    """Validated identities from the original model declarations and temporal law."""

    all_grids: frozendict[RegimeName, frozendict[StateOrActionName, Grid]]
    """Immutable mapping of regime names to their state and action grids."""

    axis_widths: frozendict[str, int]
    """Model-resolved widths, including host loops built by a solver."""

    axis_widths_by_regime: frozendict[RegimeName, frozendict[str, int]]
    """Widths overriding the model-resolved ones, by regime name then axis name."""

    device_memory_bytes: int | None
    """Effective per-device workspace budget, or `None` when nothing is budgeted."""

    continuation_demands: tuple[tuple[RegimeName, RegimeName, ArtifactKey], ...]
    """The original single demand enumeration shared by producer and final audit."""

    egm_continuation_targets: frozenset[RegimeName]
    """Regimes an EGM source carries into, which owe an engine-produced carry."""

    enable_jit: bool
    """Whether to jit the functions of the canonical regimes."""

    arithmetic: Arithmetic
    """How expectations over next period's values are computed."""

    post_decision_order: frozendict[RegimeName, tuple[StateName, ...]]
    """Source-state and shock group order for transition-local draws."""

    post_decision_shocks: frozendict[RegimeName, frozendict[StateName, _IIDProcess]]
    """Per regime, the post-decision shocks its transitions read."""

    grid_schedule: AgeGridSchedule | None
    """Concrete period grids for age-specialized states, or `None`."""

    period_regimes: PeriodRegimes | None
    """Every regime's declaration resolved at each period, or `None`."""

    period_to_regime_v_interp: (
        frozendict[int, frozendict[RegimeName, VInterpolationInfo]] | None
    )
    """Per-period continuation interpolation info, `None` if no state varies by age."""

    phased_specs: frozendict[RegimeName, PhasedRegimeSpec]
    """Immutable mapping of regime names to their age-normalized phase declarations."""

    placement: SubmeshPlacement
    """The devices each regime's nodes run on, assigned once for the model."""

    sharded_state_names_by_regime: frozendict[RegimeName, frozenset[StateName]]
    """Immutable mapping of regime names to their states carrying a device axis."""

    invariant_block_widths: frozendict[StateName, int]
    """States the solve evaluates one code at a time, with their block widths."""

    action_partitions: frozendict[RegimeName, int]
    """Regimes whose action product several devices share, with the count."""

    reachability: ModelReachability
    """The model's static solution and simulation regime graphs."""

    regime_names_to_ids: RegimeNamesToIds
    """Immutable mapping of regime names to integer indices."""

    regime_to_flat_param_names: frozendict[RegimeName, frozenset[str]]
    """Immutable mapping of regime names to their engine-vocabulary param names."""

    regime_to_granular_param_expansions: frozendict[
        RegimeName, frozendict[FunctionName, tuple[str, ...]]
    ]
    """Immutable mapping of regime names to their coarse-key granular qname prefixes."""

    regime_to_target_grid_params: frozendict[RegimeName, frozenset[QualifiedName]]
    """Immutable mapping of regime names to their targets' supplied grid parameters."""

    regime_to_params_template: frozendict[RegimeName, RegimeParamsTemplate]
    """Immutable mapping of regime names to their parameter templates."""

    regime_to_edge_params_template: frozendict[RegimeName, EdgeParamsTemplate]
    """Immutable mapping of source regime names to their `edges` templates."""

    regime_to_v_interpolation_info: frozendict[RegimeName, VInterpolationInfo]
    """Immutable mapping of regime names to their value-function state space info."""

    regime_to_variables: frozendict[RegimeName, Variables]
    """Immutable mapping of regime names to their states and actions."""

    regimes_to_active_periods: frozendict[RegimeName, tuple[int, ...]]
    """Immutable mapping of regime names to the periods in which they are active."""

    value_periods_by_regime: frozendict[RegimeName, tuple[int, ...]] | None
    original_periods_by_regime: frozendict[RegimeName, tuple[int, ...]]
    """Actual original occupants, distinct from stored Full and final actors."""
    """Actual Full roots; query-only contexts are retained without publication."""

    query_periods_by_phase: frozendict[str, frozendict[RegimeName, tuple[int, ...]]]
    """Additional actual Q/F periods for each query phase."""

    representative_user_regimes: frozendict[RegimeName, FinalizedUserRegime]
    """Immutable mapping of regime names to their age-normalized user regimes."""

    phase_variations: frozendict[RegimeName, tuple[str, ...]]
    """Per regime, the declared slots whose solve and simulate variants differ."""

    laws: RegimeLaws
    """Each regime's law, bound from `Model(edges=...)`, by regime name."""

    simulate_nested_transitions: frozendict[RegimeName, _TransitionBundles]
    """Mapping of regime names to their simulate-phase per-target transition bundles."""

    solve_nested_transitions: frozendict[RegimeName, _TransitionBundles]
    """Mapping of regime names to their solve-phase per-target transition bundles."""

    specs: frozendict[RegimeName, PhasedRegimeSpec]
    """Immutable mapping of regime names to their canonical phase specs."""

    state_action_spaces: frozendict[RegimeName, StateActionSpace]
    """Immutable mapping of regime names to their state-action spaces."""

    state_grids: frozendict[RegimeName, frozendict[StateName, Grid]]
    """Immutable mapping of regime names to the grids of their states only."""

    def _widths_for(self, *, regime_name: RegimeName) -> frozendict[str, int]:
        """Return the fixed axis widths one regime's solver build is planned at.

        Args:
            regime_name: The regime whose canonical form is being built.

        Returns:
            The model-resolved widths, with this regime's overrides applied.

        """
        override = self.axis_widths_by_regime.get(regime_name)
        if not override:
            return self.axis_widths
        return frozendict({**self.axis_widths, **override})

    def _prepare_regime_solution(
        self,
        *,
        regime_name: RegimeName,
        gated_continuations_by_source: frozendict[
            RegimeName, frozendict[RegimeName, GatedContinuationSchedule]
        ],
        scalar_query_models: frozendict[RegimeName, ScalarEGMQueryModel] | None,
        dcegm_query_models: frozendict[RegimeName, DCEGMQueryModel] | None,
        nbegm_query_models: frozendict[RegimeName, NBEGMQueryModel] | None,
        prepare_solution: Callable[..., _PreparedSolutionPhase],
    ) -> _PreparedCanonicalSolution:
        """Prepare actual source economics once, retaining shared phase objects."""
        user_regime = self.representative_user_regimes[regime_name]
        spec = self.specs[regime_name]
        regime_params_template = self.regime_to_params_template[regime_name]
        edge_params_template = self.regime_to_edge_params_template[regime_name]

        # Resolve the regime's Pareto weights once (equal weights when
        # undeclared) and thread the member names / weights into both
        # phase builds.
        members = user_regime.members
        pareto_weights = _resolve_pareto_weights(user_regime=user_regime, spec=spec)
        # A gated edge's leg fallbacks are read where
        # the SOURCE lands, inside the source's own kernel — but the value
        # they name belongs to the period the source lands IN. Backward
        # induction has already solved that period, so these regimes need
        # no ordering constraint, only their own grid params threaded to
        # the kernel beside the rolled V arrays.
        references = _edge_reference_regimes(law=self.laws[regime_name])
        edge_reference_regimes = tuple(
            name
            for name in self.reachability.solution.regime_names_by_id
            if name in references
        )
        invariant_bindings = bound_state_names(
            user_regime=user_regime,
            law=self.laws[regime_name],
            block_widths=self.invariant_block_widths,
            state_names=self.state_action_spaces[regime_name].state_names,
        )
        _fail_if_blocked_regime_reads_unsupported_inputs(
            regime_name=regime_name,
            invariant_bindings=invariant_bindings,
            edge_reference_regimes=edge_reference_regimes,
        )
        # Empty on the first build, and for every regime declaring no
        # gated edge.
        gated_continuations = frozendict(
            dict(gated_continuations_by_source.get(regime_name, {}))
        )

        solution = prepare_solution(
            query_periods=self.query_periods_by_phase.get("solution", {}).get(
                regime_name, ()
            ),
            current_iid_bindings=frozendict(
                {
                    group: binding
                    for (
                        owner,
                        phase,
                        group,
                    ), binding in self.current_iid_bindings.items()
                    if owner == regime_name and phase == "solve"
                }
            ),
            spec=spec,
            scalar_query_models=scalar_query_models,
            dcegm_query_models=dcegm_query_models,
            nbegm_query_models=nbegm_query_models,
            post_decision_bounds=self.post_decision_bounds[regime_name],
            regime_name=regime_name,
            # Representative, not raw: these reach `SolverBuildContext`, and
            # a solver reading a state grid off them wants a concrete
            # `Grid`. Every such read is of a shape trait (extent or
            # the `ContinuousGrid` kind), which is invariant across ages,
            # so the representative grid answers it exactly. Node *values*,
            # which do vary by age, come from the period's own axes.
            user_regimes=self.representative_user_regimes,
            phase_variations=self.phase_variations[regime_name],
            laws=self.laws,
            declared_regime_transition=self.phased_specs[
                regime_name
            ].solution.regime_transition,
            phase_reachability=self.reachability.solution,
            nested_transitions=self.solve_nested_transitions[regime_name],
            all_grids=self.all_grids,
            state_grids=self.state_grids,
            regime_params_template=regime_params_template,
            edge_params_template=edge_params_template,
            regime_to_flat_param_names=self.regime_to_flat_param_names,
            regime_names_to_ids=self.regime_names_to_ids,
            variables=self.regime_to_variables[regime_name],
            regimes_to_active_periods=self.regimes_to_active_periods,
            regime_to_v_interpolation_info=self.regime_to_v_interpolation_info,
            period_to_regime_v_interp=self.period_to_regime_v_interp,
            grid_schedule=self.grid_schedule,
            period_regimes=self.period_regimes,
            state_action_space=self.state_action_spaces[regime_name],
            submesh_device_ids=self.placement.devices_for(regime_name=regime_name),
            axis_widths=self._widths_for(regime_name=regime_name),
            device_memory_bytes=self.device_memory_bytes,
            sharded_state_names=self.sharded_state_names_by_regime[regime_name],
            ages=self.ages,
            enable_jit=self.enable_jit,
            arithmetic=self.arithmetic,
            certainty_equivalent=user_regime._certainty_equivalent,  # noqa: SLF001 - frozen engine view
            solver=user_regime.solver,
            continuation_demanded=regime_name in self.egm_continuation_targets,
            has_taste_shocks=user_regime.taste_shocks is not None,
            members=members,
            pareto_weights=pareto_weights,
            edge_reference_regimes=edge_reference_regimes,
            edge_target_regimes=tuple(
                name
                for name in self.reachability.solution.regime_names_by_id
                if name in self.laws[regime_name].gated_edges
            ),
            invariant_bindings=invariant_bindings,
            action_partitions=self.action_partitions.get(regime_name, 1),
            post_decision_order=self.post_decision_order.get(regime_name, ()),
            post_decision_shocks=self.post_decision_shocks.get(
                regime_name, frozendict({})
            ),
            gated_continuations=gated_continuations,
        )
        return _PreparedCanonicalSolution(
            solution=solution,
            invariant_bindings=invariant_bindings,
            gated_continuations=gated_continuations,
        )

    def _finish_regime(
        self,
        *,
        regime_name: RegimeName,
        prepared: _PreparedCanonicalSolution,
        solution_build: _SolutionBuild,
        member_names_to_ids: frozendict[str, int],
    ) -> tuple[Regime, _SimulationBuild]:
        """Reuse original simulation/context assembly with the real solve phase."""
        user_regime = self.representative_user_regimes[regime_name]
        solution = solution_build.phase
        spec = self.specs[regime_name]
        regime_params_template = self.regime_to_params_template[regime_name]
        edge_params_template = self.regime_to_edge_params_template[regime_name]
        granular_param_expansions = self.regime_to_granular_param_expansions[
            regime_name
        ]
        members = user_regime.members
        pareto_weights = prepared.solution.pareto_weights
        edge_reference_regimes = prepared.solution.context.edge_reference_regimes
        invariant_bindings = prepared.invariant_bindings
        gated_continuations = prepared.gated_continuations
        solution = solution_build.phase

        simulation_build = _build_simulation_phase(
            query_periods=self.query_periods_by_phase.get("simulation", {}).get(
                regime_name, ()
            ),
            current_iid_bindings=frozendict(
                {
                    name: binding
                    for (
                        owner,
                        phase,
                        name,
                    ), binding in self.current_iid_bindings.items()
                    if owner == regime_name and phase == "simulate"
                }
            ),
            spec=spec,
            post_decision_bounds=solution.post_decision_bounds,
            user_regime=user_regime,
            law=self.laws[regime_name],
            regime_name=regime_name,
            solution_reachability=self.reachability.solution,
            simulation_reachability=self.reachability.simulation,
            carried_order=frozendict(
                {
                    name: tuple(
                        state
                        for state in regime.state_order
                        if state in self.specs[name].carried_only_state_names
                    )
                    for name, regime in self.representative_user_regimes.items()
                }
            ),
            nested_transitions=self.simulate_nested_transitions[regime_name],
            all_grids=frozendict(
                {
                    name: frozendict(
                        {
                            **grids,
                            **{
                                state: grid
                                for state, grid in self.phased_specs[
                                    name
                                ].simulation.grid_states.items()
                                if isinstance(grid, Grid)
                            },
                        }
                    )
                    for name, grids in self.all_grids.items()
                }
            ),
            state_grids=self.state_grids,
            regime_params_template=regime_params_template,
            edge_params_template=edge_params_template,
            flat_param_names=self.regime_to_flat_param_names[regime_name],
            regime_names_to_ids=self.regime_names_to_ids,
            variables=self.regime_to_variables[regime_name],
            simulation_variables=simulate_variables_from_regime(
                user_regime=user_regime,
                sharded_state_names=self.sharded_state_names_by_regime[regime_name],
            ),
            regimes_to_active_periods=self.regimes_to_active_periods,
            regime_to_v_interpolation_info=self.regime_to_v_interpolation_info,
            period_to_regime_v_interp=self.period_to_regime_v_interp,
            grid_schedule=self.grid_schedule,
            state_action_space=self.state_action_spaces[regime_name],
            ages=self.ages,
            enable_jit=self.enable_jit,
            arithmetic=self.arithmetic,
            # The perceived law a simulated agent prices its continuation with.
            # Age-specialized functions are still unresolved in this pool, so each
            # period resolves them at its own age rather than inheriting the one
            # age frozen into `solution.functions`.
            solve_functions=solution.continuation_functions,
            solve_transitions=solution.transitions,
            solve_transition_plans=solution.transition_plans,
            solve_compute_regime_transition_probs=solution.compute_regime_transition_probs,
            solve_has_compiled_constraint_boundaries=(
                solution.has_compiled_constraint_boundaries
            ),
            solver_context=solution_build.context,
            external_replay_route=solution.external_replay_route,
            replay_unsupported=solution.replay_unsupported,
            has_taste_shocks=user_regime.taste_shocks is not None,
            solver=solution_build.solver,
            certainty_equivalent=user_regime._certainty_equivalent,  # noqa: SLF001 - frozen engine view
            members=members,
            pareto_weights=pareto_weights,
            post_decision_order=self.post_decision_order.get(regime_name, ()),
            post_decision_shocks=self.post_decision_shocks.get(
                regime_name, frozendict({})
            ),
            gated_continuations=gated_continuations,
            invariant_bindings=invariant_bindings,
            n_published_jumps=_n_published_jumps(
                template=solution.continuation_template
            ),
        )
        simulation = simulation_build.phase

        stochastic_state_transitions = collect_stochastic_state_transitions(
            user_regime=user_regime,
            user_regimes=self.representative_user_regimes,
        )

        regime = Regime(
            name=regime_name,
            regime_id=int(self.regime_names_to_ids[regime_name]),
            terminal=self.laws[regime_name].terminal,
            active_periods=tuple(self.regimes_to_active_periods[regime_name]),
            regime_params_template=regime_params_template,
            edge_params_template=edge_params_template,
            solution=solution,
            simulation=simulation,
            stochastic_state_transitions=stochastic_state_transitions,
            granular_param_expansions=granular_param_expansions,
            target_grid_params=self.regime_to_target_grid_params[regime_name],
            has_taste_shocks=user_regime.taste_shocks is not None,
            certainty_equivalent=user_regime._certainty_equivalent,  # noqa: SLF001 - frozen engine view
            declared_state_order=user_regime.state_order,
            declared_action_order=user_regime.action_order,
            members=members,
            member_names_to_ids=member_names_to_ids,
            edge_reference_regimes=edge_reference_regimes,
        )
        return regime, simulation_build

    def __call__(
        self,
        *,
        gated_continuations_by_source: frozendict[
            RegimeName, frozendict[RegimeName, GatedContinuationSchedule]
        ],
    ) -> frozendict[RegimeName, Regime]:
        """Build every regime's canonical form, gated continuations included.

        Called once with no gated continuations, which is all a model without
        `gated_edges` ever needs. A gated source's kernels read their target's
        continuation through a combiner that only exists once every regime's
        grid and processed functions do, so such a model is built a second time
        with the combiners in hand.

        Args:
            gated_continuations_by_source: Mapping of source regime names to
                their per-target gated continuation specs. Empty on the first
                build.

        Returns:
            Dict mapping regime names to their canonical form.
        """
        # One role vocabulary for the whole model, carried on every regime so
        # a simulated row's role means the same thing wherever it goes.
        member_names_to_ids = build_role_vocabulary(
            members_by_regime=frozendict(
                {
                    name: regime.members
                    for name, regime in self.representative_user_regimes.items()
                }
            ),
            regime_names_to_ids=self.regime_names_to_ids,
        )
        canonical_regimes: dict[RegimeName, Regime] = {}
        solution_builds: dict[RegimeName, _SolutionBuild] = {}
        simulation_builds: dict[RegimeName, _SimulationBuild] = {}
        scalar_query_models = _prepare_scalar_egm_query_models(processor=self)
        dcegm_query_models = _prepare_dcegm_query_models(processor=self)
        nbegm_query_models = _prepare_nbegm_query_models(processor=self)
        # Iterate the representative-resolved regimes: identical to the user regimes
        # except that any `AgeSpecializedGrid` state is a concrete representative-age
        # grid, so every grid-derived call below is age-invariant.
        for regime_name in self.representative_user_regimes:
            prepared = self._prepare_regime_solution(
                regime_name=regime_name,
                gated_continuations_by_source=gated_continuations_by_source,
                scalar_query_models=scalar_query_models,
                dcegm_query_models=dcegm_query_models,
                nbegm_query_models=nbegm_query_models,
                prepare_solution=_prepare_solution_phase,
            )
            solution_build = _finish_solution_phase(prepared=prepared.solution)
            solution_builds[regime_name] = solution_build
            regime, simulation_build = self._finish_regime(
                regime_name=regime_name,
                prepared=prepared,
                solution_build=solution_build,
                member_names_to_ids=member_names_to_ids,
            )
            canonical_regimes[regime_name] = regime
            simulation_builds[regime_name] = simulation_build
        # Policy reads need the gated combiners built from this first pass.
        if not gated_continuations_by_source and any(
            law.gated_edges for law in self.laws.values()
        ):
            return _with_declared_continuation_reads(
                canonical_regimes=frozendict(canonical_regimes),
                solution_builds=frozendict(solution_builds),
            )
        return self._finish_model_reads(
            canonical_regimes=frozendict(canonical_regimes),
            solution_builds=frozendict(solution_builds),
            simulation_builds=frozendict(simulation_builds),
        )

    def _finish_model_reads(
        self,
        *,
        canonical_regimes: frozendict[RegimeName, Regime],
        solution_builds: frozendict[RegimeName, _SolutionBuild],
        simulation_builds: frozendict[RegimeName, _SimulationBuild],
    ) -> frozendict[RegimeName, Regime]:
        """Install the original identity/read/composition_action declarations."""
        declared = _with_declared_continuation_reads(
            canonical_regimes=canonical_regimes, solution_builds=solution_builds
        )
        solution_contexts = frozendict(
            {name: build.context for name, build in solution_builds.items()}
        )
        if not any(
            regime.composition_action is not None
            for regime in self.representative_user_regimes.values()
        ):
            return declared
        declared = install_composition_policy_queries(
            canonical_regimes=declared,
            contexts=solution_contexts,
            value_periods_by_regime=self.value_periods_by_regime,
        )
        simulation_contexts = frozendict(
            {name: build.context for name, build in simulation_builds.items()}
        )
        return install_composition_simulation_queries(
            canonical_regimes=declared,
            contexts=simulation_contexts,
            original_periods_by_regime=self.original_periods_by_regime,
        )


def _prepare_scalar_egm_query_models(
    *,
    processor: _CanonicalRegimeBuilder,
) -> frozendict[RegimeName, ScalarEGMQueryModel] | None:
    """Prepare trusted scalar pools once, independently of produced carry metadata."""
    models = {}
    for name, user_regime in processor.representative_user_regimes.items():
        solver = user_regime.solver
        bounds = processor.post_decision_bounds[name]
        if not isinstance(solver, _BoundEGM) or not any(
            bound.kind == "dag" for bound in bounds
        ):
            continue
        bound = dataclass_replace(bounds[0], resources_target=solver.resources)
        phase = processor.specs[name].solution
        template = processor.regime_to_params_template[name]
        functions = frozendict(
            {
                target: _process_one_function(
                    func=func, regime_params_template=template, param_key=target
                )
                for target, func in phase.functions.items()
            }
        )
        aggregator = _process_one_function(
            func=cast("UserFunction", phase.koopmans_aggregator),
            regime_params_template=template,
            param_key="koopmans_aggregator",
        )
        functions = frozendict({**functions, "koopmans_aggregator": aggregator})
        periods = processor.regimes_to_active_periods[name]
        representative = cast(
            "EconFunctionsMapping",
            resolve_periodized_nodes(mapping=functions, period=periods[0]),
        )
        authority = build_query_model_authority(
            bound=bound,
            state_names=(),
            action_names=(),
            coordinate_kind="liquid",
            marginal_convention="ordinary_linear",
            corner_coordinate_kind="compact_interval",
            row_capacity=processor.all_grids[name][solver.continuous_state]
            .to_jax()
            .size,
            interval_ids=(0,),
            interval_side_ids=(0,),
            evaluator_targets=(
                ("resources", bound.resources_target),
                ("utility", one_member_utility_name(members=user_regime.members)),
                ("koopmans_aggregator", "koopmans_aggregator"),
            ),
            functions=representative,
            functions_by_period=frozendict(
                {
                    period: cast(
                        "EconFunctionsMapping",
                        resolve_periodized_nodes(mapping=functions, period=period),
                    )
                    for period in periods
                }
            ),
            target_periods=periods,
        )
        nodes = solver.savings_grid.to_jax()
        models[name] = ScalarEGMQueryModel(
            authority=authority,
            functions=functions,
            utility_name=one_member_utility_name(members=user_regime.members),
            koopmans_aggregator=aggregator,
            offsets=nodes - nodes[0],
        )
    return frozendict(models) if models else None


def _prepare_dcegm_query_models(
    *,
    processor: _CanonicalRegimeBuilder,
) -> frozendict[RegimeName, DCEGMQueryModel] | None:
    """Prepare canonical DC pools from declarations before numerical builders."""
    models = {}
    for name, user_regime in processor.representative_user_regimes.items():
        outer_solver = user_regime.solver
        solver = (
            outer_solver.inner if isinstance(outer_solver, _BoundNEGM) else outer_solver
        )
        bounds = processor.post_decision_bounds[name]
        if not isinstance(solver, _BoundDCEGM):
            continue
        phase = processor.specs[name].solution
        bound_names = {target for bound in bounds for target in bound.declaration_names}
        has_predicates = any(target not in bound_names for target in phase.constraints)
        dynamic_floor = any(bound.kind == "dag" for bound in bounds)
        if not dynamic_floor and not (
            has_predicates
            and isinstance(solver.envelope, SegmentEnvelope | ExactEnvelope)
        ):
            continue
        if not isinstance(solver.envelope, SegmentEnvelope | ExactEnvelope):
            raise RegimeInitializationError(
                "A borrowing limit computed by a function requires "
                "`SegmentEnvelope` or `ExactEnvelope`, but regime "
                f"{name!r} uses `{type(solver.envelope).__name__}`."
            )
        installed_bound = bounds[0] if bounds else solver.post_decision_bound
        if installed_bound is None:
            raise RegimeInitializationError(
                "DC conditional predicates require a model-bound savings-grid origin."
            )
        bound = dataclass_replace(installed_bound, resources_target=solver.resources)
        template = processor.regime_to_params_template[name]
        declarations = {
            **phase.functions,
            **{
                target: as_constraint_function(
                    constraint=constraint,
                    pool=phase.functions,
                    roles=variable_roles(processor.regime_to_variables[name]),
                )
                for target, constraint in phase.constraints.items()
            },
        }
        functions = frozendict(
            {
                target: _process_one_function(
                    func=func,
                    regime_params_template=template,
                    param_key=target,
                )
                for target, func in declarations.items()
            }
        )
        aggregator = _process_one_function(
            func=cast("UserFunction", phase.koopmans_aggregator),
            regime_params_template=template,
            param_key="koopmans_aggregator",
        )
        functions = frozendict({**functions, "koopmans_aggregator": aggregator})
        periods = processor.regimes_to_active_periods[name]
        by_period = frozendict(
            {
                period: cast(
                    "EconFunctionsMapping",
                    resolve_periodized_nodes(mapping=functions, period=period),
                )
                for period in periods
            }
        )
        info = processor.regime_to_v_interpolation_info[name]
        asset_row = savings_stage_reads_euler_state(
            user_regime=user_regime,
            law=processor.laws[name],
            solver=solver,
        )
        capacity = (
            int(info.continuous_states[solver.continuous_state].to_jax().size)
            if asset_row
            else compute_egm_carry_length(solver=solver)
        )
        authority = build_query_model_authority(
            bound=bound,
            state_names=_get_discrete_state_names(v_interpolation_info=info)
            + _get_passive_state_names(
                v_interpolation_info=info, euler_state_name=solver.continuous_state
            ),
            action_names=processor.state_action_spaces[name].discrete_action_names,
            coordinate_kind=(
                "nested_common_resources"
                if isinstance(outer_solver, _BoundNEGM)
                else "resources"
            ),
            marginal_convention="ordinary_linear",
            corner_coordinate_kind="liquid_row" if asset_row else "compact_interval",
            row_capacity=capacity,
            interval_ids=(0,),
            interval_side_ids=(0,),
            evaluator_targets=(
                ("resources", bound.resources_target),
                ("utility", one_member_utility_name(members=user_regime.members)),
                ("koopmans_aggregator", "koopmans_aggregator"),
                *(
                    (f"predicate:{target}", target)
                    for target in user_regime.constraint_order
                    if target in phase.constraints
                ),
                *(
                    (
                        ("outer_post_decision", outer_solver.outer_post_decision),
                        *(
                            (
                                (
                                    "outer_keeper",
                                    outer_solver.outer_no_adjustment_candidate,
                                ),
                            )
                            if outer_solver.outer_no_adjustment_candidate is not None
                            else ()
                        ),
                        *(
                            (("outer_cost", outer_solver.outer_cost),)
                            if outer_solver.outer_cost is not None
                            else ()
                        ),
                    )
                    if isinstance(outer_solver, _BoundNEGM)
                    else ()
                ),
            ),
            functions=by_period[periods[0]],
            functions_by_period=by_period,
            target_periods=periods,
            row_topology=EGMRowTopologySpec(
                kind="exact_monotone_run", owner_capacity=solver.envelope.max_runs
            ),
            outer_mode=(
                "finite_max" if isinstance(outer_solver, _BoundNEGM) else "none"
            ),
            outer_capacity=(
                int(outer_solver.outer_grid.to_jax().size) + 1
                if isinstance(outer_solver, _BoundNEGM)
                else 0
            ),
            finite_outer=(
                FiniteOuterQuerySpec(
                    outer_state=outer_solver.outer_state,
                    outer_action=outer_solver.outer_action,
                    outer_post_decision=outer_solver.outer_post_decision,
                    keeper_target=outer_solver.outer_no_adjustment_candidate,
                    cost_target=outer_solver.outer_cost,
                    outer_nodes=tuple(
                        float(node) for node in outer_solver.outer_grid.to_jax()
                    ),
                )
                if isinstance(outer_solver, _BoundNEGM)
                else None
            ),
        )
        predicate_inputs = dict(authority.evaluator_inputs)
        if not dynamic_floor and not any(
            set(predicate_inputs[f"predicate:{target}"]) & info.continuous_states.keys()
            for target in phase.constraints
            if target not in bound_names
        ):
            continue
        nodes = solver.savings_grid.to_jax()
        models[name] = DCEGMQueryModel(
            authority=authority,
            functions=functions,
            utility_name=one_member_utility_name(members=user_regime.members),
            koopmans_aggregator=aggregator,
            offsets=nodes - nodes[0],
            literal_nodes=nodes if bound.kind == "literal" else None,
        )
    return frozendict(models) if models else None


def _prepare_nbegm_query_models(
    *,
    processor: _CanonicalRegimeBuilder,
) -> frozendict[RegimeName, NBEGMQueryModel] | None:
    """Prepare independent NB liquid authority before any numerical core exists."""

    models = {}
    for name, user_regime in processor.representative_user_regimes.items():
        outer_solver = user_regime.solver
        # An adaptive outer search admits only literal floors, so it never
        # needs a query model: its regime falls through the NB check below.
        nested_solver = (
            outer_solver
            if isinstance(outer_solver, _BoundNNBEGM)
            and isinstance(outer_solver.outer_search, FiniteOuterGrid)
            else None
        )
        solver = nested_solver.inner if nested_solver is not None else outer_solver
        bounds = processor.post_decision_bounds[name]
        if not isinstance(solver, _BoundNBEGM):
            continue
        phase = processor.specs[name].solution
        dynamic_floor = any(bound.kind == "dag" for bound in bounds)
        declaration_names = {
            target for bound in bounds for target in bound.declaration_names
        }
        predicate_names = tuple(
            target
            for target in user_regime.constraint_order
            if target in phase.constraints and target not in declaration_names
        )
        if not dynamic_floor and not predicate_names:
            continue
        installed_bound = bounds[0] if bounds else solver.post_decision_bound
        if installed_bound is None:
            raise RegimeInitializationError(
                "NB predicates require their canonical savings-grid origin."
            )
        bound = dataclass_replace(
            installed_bound, resources_target=solver.budget_target
        )
        functions, aggregator, periods, by_period, declarations_by_period = (
            _nbegm_query_function_pools(processor=processor, name=name, phase=phase)
        )
        info = processor.regime_to_v_interpolation_info[name]
        passive_states, state_names = _nbegm_query_row_state_names(
            info=info, liquid_name=solver.continuous_state
        )
        action_names = processor.state_action_spaces[name].discrete_action_names
        recipes = frozendict(
            {
                period: build_nbegm_interval_recipe(
                    budget_target=solver.budget_target,
                    declarations=declarations_by_period[period],
                    functions=by_period[period],
                    liquid_name=solver.continuous_state,
                    state_names=(*state_names, solver.continuous_state),
                    action_names=action_names,
                )
                for period in periods
            }
        )
        recipe = recipes[periods[0]]
        registries_by_period = {
            period: collect_nbegm_metadata(functions=declarations_by_period[period])
            for period in periods
        }
        registry = registries_by_period[periods[0]]
        source_variables, case_targets, case_threshold_targets, n_jumps = (
            _nbegm_query_evaluator_targets(
                budget_target=solver.budget_target,
                registry=registry,
                liquid_name=solver.continuous_state,
                state_names=state_names,
                action_names=action_names,
                functions=by_period[periods[0]],
                # With liquid as the only state the rows hold both sides of each jump,
                # whatever `jump_read` says.
                publishes_jumps=solver.jump_read == "one_sided"
                or not (
                    state_names
                    or _solve_reads_a_post_decision_shock(
                        processor=processor, name=name, functions=phase.functions
                    )
                ),
            )
        )
        interval_ids = tuple(range(len(recipe.source_identity) + 1))
        # Resolve actual transitive leaves over every period pool BEFORE
        # activating an authority; ordinary compiled literals stay absent.
        evaluated_predicates: tuple[FunctionName, ...] = ()
        ordinary_topology = (
            nested_solver is None
            and solver.jump_read == "one_sided"
            and all(
                not period_registry.piece_sets
                and not any(
                    point.kind == "jump"
                    for schedule in period_registry.piecewise_affine_schedules.values()
                    for point in schedule.breakpoints
                )
                for period_registry in registries_by_period.values()
            )
        )
        if ordinary_topology:
            evaluated_predicates = _nbegm_evaluated_query_predicates(
                processor=processor,
                name=name,
                phase=phase,
                info=info,
                action_names=action_names,
                functions=functions,
                by_period=by_period,
                periods=periods,
                predicate_names=predicate_names,
                liquid_name=solver.continuous_state,
            )
        if not dynamic_floor and not evaluated_predicates:
            continue
        n_feasibility_boundaries = sum(
            len(constraint.boundary_surfaces or ())
            for target, constraint in phase.constraints.items()
            if target not in bound.declaration_names
            and target not in evaluated_predicates
        )
        finite_spec = _nbegm_finite_query_spec(
            finite_solver=nested_solver, cost_target=solver.budget_target
        )
        authority = build_query_model_authority(
            bound=bound,
            state_names=state_names,
            action_names=action_names,
            coordinate_kind="liquid",
            marginal_convention="ordinary_linear",
            corner_coordinate_kind="compact_interval",
            row_capacity=int(
                info.continuous_states[solver.continuous_state].to_jax().size
            )
            + 2 * (n_jumps + n_feasibility_boundaries),
            interval_ids=interval_ids,
            interval_side_ids=(0,) * len(interval_ids),
            evaluator_targets=(
                ("resources", bound.resources_target),
                ("utility", one_member_utility_name(members=user_regime.members)),
                ("koopmans_aggregator", "koopmans_aggregator"),
                *(
                    (f"predicate:{target}", target)
                    for target in user_regime.constraint_order
                    if target in phase.constraints
                ),
                *(
                    (f"interval_variable:{target}", target)
                    for target in source_variables
                ),
                *((f"case_boundary:{target}", target) for target in case_targets),
                *(
                    (f"case_threshold:{target}", target)
                    for target in unique_in_order(case_threshold_targets)
                ),
            ),
            functions=by_period[periods[0]],
            functions_by_period=by_period,
            target_periods=periods,
            outer_mode="finite_max" if finite_spec is not None else "none",
            outer_capacity=(
                len(finite_spec.outer_nodes) + 1 if finite_spec is not None else 0
            ),
            finite_outer=finite_spec,
            row_topology=EGMRowTopologySpec(
                kind="nb_budget_interval_run", owner_capacity=len(interval_ids)
            ),
            interval_source_identity=recipe.source_identity,
        )
        nodes = solver.savings_grid.to_jax()
        models[name] = NBEGMQueryModel(
            authority=authority,
            functions=functions,
            utility_name=one_member_utility_name(members=user_regime.members),
            koopmans_aggregator=aggregator,
            offsets=nodes - nodes[0],
            literal_nodes=nodes if bound.kind == "literal" else None,
            evaluated_predicate_names=tuple(evaluated_predicates),
            intervals=recipe,
            intervals_by_period=recipes,
            passive_state_names=passive_states,
            inverse_eis_name=(
                "koopmans_aggregator__intertemporal_elasticity_of_substitution"
                if user_regime.certainty_equivalent is not None
                and not isinstance(user_regime.certainty_equivalent, LinearExpectation)
                else None
            ),
        )
        models[name] = _with_nbegm_nested_role_models(
            model=models[name],
            functions_by_period=by_period,
            declarations_by_period=declarations_by_period,
        )
    return frozendict(models) if models else None


def _nbegm_finite_query_spec(
    *,
    finite_solver: _BoundNNBEGM | None,
    cost_target: FunctionName,
) -> FiniteOuterQuerySpec | None:
    """Bind a declared finite nested search to its canonical query descriptor."""

    if finite_solver is None:
        return None
    search = finite_solver.outer_search
    if not isinstance(search, FiniteOuterGrid):
        raise TypeError("Finite NB authority requires its declared finite grid.")
    return FiniteOuterQuerySpec(
        outer_state=finite_solver.outer_state,
        outer_action=finite_solver.outer_action,
        outer_post_decision=finite_solver.outer_post_decision,
        keeper_target=finite_solver.outer_no_adjustment_candidate,
        cost_target=cost_target,
        outer_nodes=tuple(float(node) for node in search.grid.to_jax()),
    )


def _with_nbegm_nested_role_models(
    *,
    model: NBEGMQueryModel,
    functions_by_period: frozendict[int, EconFunctionsMapping],
    declarations_by_period: frozendict[int, frozendict[FunctionName, UserFunction]],
) -> NBEGMQueryModel:
    """Attach only the actual nested role models selected by canonical authority."""
    if model.authority.finite_outer is not None:
        return dataclass_replace(
            model,
            finite_inner_models=derive_finite_inner_models(
                model=model,
                functions_by_period=functions_by_period,
                declarations_by_period=declarations_by_period,
            ),
            functions_by_period=functions_by_period,
        )
    return model


def _solve_reads_a_post_decision_shock(
    *,
    processor: _CanonicalRegimeBuilder,
    name: RegimeName,
    functions: frozendict[FunctionName, UserFunction],
) -> bool:
    """Whether a law of the solve, not only of the simulation, reads such a shock."""
    transitions = processor.solve_nested_transitions[name]
    laws = tuple(
        cast("UserFunction", transitions[target][law_name])
        for target in in_message_order(transitions)
        for law_name in in_message_order(transitions[target])
        if law_name != "next_regime"
    )
    reads = _names_read_by(roots=laws, functions=functions)
    return any(
        f"next_{shock}" in reads
        for shock in processor.post_decision_shocks.get(name, frozendict())
    )


def _nbegm_query_row_state_names(
    *, info: VInterpolationInfo, liquid_name: StateName
) -> tuple[tuple[StateName, ...], tuple[StateName, ...]]:
    """Return passive axes and their canonical discrete-first query row order."""
    discrete_states = _get_discrete_state_names(v_interpolation_info=info)
    passive_states = _get_passive_state_names(
        v_interpolation_info=info, euler_state_name=liquid_name
    )
    state_names = discrete_states + passive_states
    return passive_states, state_names


def _nbegm_query_function_pools(
    *, processor: _CanonicalRegimeBuilder, name: RegimeName, phase: RegimePhaseSpec
) -> tuple[
    EconFunctionsMapping,
    EconFunction,
    tuple[int, ...],
    frozendict[int, EconFunctionsMapping],
    frozendict[int, frozendict[FunctionName, UserFunction]],
]:
    """Process each declaration once and resolve its canonical active-period pools."""
    template = processor.regime_to_params_template[name]
    declarations = {
        **phase.functions,
        **{
            target: as_constraint_function(
                constraint=constraint,
                pool=phase.functions,
                roles=variable_roles(processor.regime_to_variables[name]),
            )
            for target, constraint in phase.constraints.items()
        },
    }
    functions = frozendict(
        {
            target: _process_one_function(
                func=function, regime_params_template=template, param_key=target
            )
            for target, function in declarations.items()
        }
    )
    aggregator = _process_one_function(
        func=cast("UserFunction", phase.koopmans_aggregator),
        regime_params_template=template,
        param_key="koopmans_aggregator",
    )
    functions = frozendict({**functions, "koopmans_aggregator": aggregator})
    periods = processor.regimes_to_active_periods[name]
    by_period = frozendict(
        {
            period: cast(
                "EconFunctionsMapping",
                resolve_periodized_nodes(mapping=functions, period=period),
            )
            for period in periods
        }
    )
    declarations_by_period = frozendict(
        {
            period: resolve_periodized_user_functions(
                functions=phase.functions, period=period
            )
            for period in periods
        }
    )
    return functions, aggregator, periods, by_period, declarations_by_period


def _nbegm_query_evaluator_targets(
    *,
    budget_target: FunctionName,
    registry: NBEGMRegistry,
    liquid_name: StateName,
    state_names: tuple[StateName, ...],
    action_names: tuple[ActionName, ...],
    functions: EconFunctionsMapping,
    publishes_jumps: bool,
) -> tuple[
    tuple[FunctionName, ...], tuple[FunctionName, ...], tuple[FunctionName, ...], int
]:
    """Resolve source, case and threshold targets from the original declarations."""
    schedules = registry.ordered_schedules(
        functions=functions, budget_target=budget_target
    )
    source_variables = unique_in_order(
        tuple(
            schedule.variable
            for schedule in schedules
            if schedule.variable != liquid_name
        )
    )
    case_targets = unique_in_order(
        tuple(piece.predicate_name for piece in registry.piece_sets)
    )
    case_threshold_targets = []
    for piece in registry.piece_sets:
        threshold, _when_below, _owner = _normalize_case_boundary(
            boundary=registry.boundaries[piece.predicate_name],
            predicate_name=piece.predicate_name,
            liquid_state_name=liquid_name,
            reserved_names=frozenset((*state_names, liquid_name, *action_names)),
        )
        if isinstance(threshold, Ref) and threshold.name in functions:
            case_threshold_targets.append(threshold.name)
    n_jumps = (
        sum(
            schedule_breakpoint.kind == "jump"
            for schedule in schedules
            for schedule_breakpoint in schedule.breakpoints
        )
        + bool(case_targets)
        if publishes_jumps
        else 0
    )
    return source_variables, case_targets, tuple(case_threshold_targets), n_jumps


def _nbegm_evaluated_query_predicates(
    *,
    processor: _CanonicalRegimeBuilder,
    name: RegimeName,
    phase: RegimePhaseSpec,
    info: VInterpolationInfo,
    action_names: tuple[ActionName, ...],
    functions: EconFunctionsMapping,
    by_period: frozendict[int, EconFunctionsMapping],
    periods: tuple[int, ...],
    predicate_names: tuple[FunctionName, ...],
    liquid_name: StateName,
) -> tuple[FunctionName, ...]:
    """Separate current-query predicates from supported compiled boundaries."""
    evaluated_predicates = []
    allowed = (
        frozenset(info.state_names)
        | frozenset(action_names)
        | processor.regime_to_flat_param_names[name]
        | {"age", "period"}
    )
    compiler = build_nbegm_feasibility_boundary_compiler(liquid_state=liquid_name)
    compiler_context = ConstraintContext(
        regime_name=name,
        phase="solve",
        grids=processor.all_grids[name],
        function_names=frozenset(functions),
        param_names=processor.regime_to_flat_param_names[name],
    )
    site = ConstraintSite(
        stage="savings_stage",
        function_pool=by_period[periods[0]],
        available_names=frozenset(),
    )
    inputs, _identities = _query_evaluator_contract(
        functions=by_period[periods[0]],
        functions_by_period=by_period,
        targets=tuple((f"predicate:{target}", target) for target in predicate_names),
    )
    input_names = dict(inputs)
    for target in predicate_names:
        leaves = frozenset(input_names[f"predicate:{target}"])
        if not leaves <= allowed:
            continue
        verdict = compiler(
            bound=BoundConstraint(
                constraint=phase.constraints[target],
                site=site,
                transitive_inputs=leaves,
            ),
            context=compiler_context,
        )
        # Preserve supported compiled boundaries; only independent
        # current-node evaluation avoids a discrete boundary topology.
        if isinstance(verdict, CompileBoundary) and not action_names:
            continue
        evaluated_predicates.append(target)
    return tuple(evaluated_predicates)


def _with_declared_continuation_reads(
    *,
    canonical_regimes: frozendict[RegimeName, Regime],
    solution_builds: frozendict[RegimeName, _SolutionBuild],
) -> frozendict[RegimeName, Regime]:
    """Let every continuation source declare the leaves it reads.

    A solver builds its kernels before any regime has published a carry, so it
    cannot then name the rows its targets publish. Once every regime is built,
    each demanding solver is handed the published templates and only the
    `period_kernels` of the container it returns are written back. The hook
    attaches declarations, so no kernel is built a second time and no build-time
    consumer runs twice.

    Args:
        canonical_regimes: Mapping of regime names to the regimes just built.
        solution_builds: Mapping of regime names to the solver, kernels and
            build context each regime's solve phase was built from.

    Returns:
        Dict mapping regime names to their canonical form, every continuation
        source carrying the leaf reads its solver declared.

    """
    demanding = {
        regime_name: build
        for regime_name, build in solution_builds.items()
        if build.solver.required_continuation_keys
    }
    if not demanding:
        return canonical_regimes
    published_specs = _published_continuation_specs(canonical_regimes=canonical_regimes)
    declared_regimes = dict(canonical_regimes)
    for regime_name, build in demanding.items():
        declared = build.solver.declare_continuation_reads(
            kernels=build.kernels,
            context=dataclass_replace(
                build.context, continuation_specs=published_specs
            ),
        )
        if declared is build.kernels:
            continue
        _fail_if_a_declaration_moved_more_than_the_kernels(
            regime_name=regime_name,
            solver=build.solver,
            handed_over=build.kernels,
            declared=declared,
        )
        _fail_if_declaring_kernels_carry_an_engine_produced_continuation(
            regime_name=regime_name, solver=build.solver, kernels=build.kernels
        )
        regime = canonical_regimes[regime_name]
        declared_regimes[regime_name] = dataclass_replace(
            regime,
            solution=dataclass_replace(
                regime.solution, period_kernels=declared.period_kernels
            ),
        )
    return frozendict(declared_regimes)


def _fail_if_a_declaration_moved_more_than_the_kernels(
    *,
    regime_name: RegimeName,
    solver: Solver,
    handed_over: SolutionKernels,
    declared: SolutionKernels,
) -> None:
    """Refuse a declaration that changed anything but the period kernels.

    Only `period_kernels` of the returned container is written back, so a solver
    that moves a sibling field is silently ignored rather than obeyed. Naming
    the field at build turns that into a visible refusal.

    The two immutable mappings are compared key-by-key and by value identity,
    and the remaining fields by identity alone: a continuation spec holds JAX
    arrays, whose `==` is elementwise and has no truth value.

    Args:
        regime_name: Name of the regime whose reads were declared.
        solver: Solver whose `declare_continuation_reads` returned `declared`.
        handed_over: Kernels the engine passed to the hook.
        declared: Kernels the hook returned.

    Raises:
        RegimeInitializationError: If any field but `period_kernels` differs.

    """
    for field_name in ("period_group_keys", "artifact_authorities"):
        before = getattr(handed_over, field_name)
        after = getattr(declared, field_name)
        if tuple(before) != tuple(after) or any(
            before[key] is not after[key] for key in before
        ):
            _fail_declaration_field(
                regime_name=regime_name, solver=solver, field_name=field_name
            )
    for field_name in ("continuation_spec", "replay_route", "param_checks"):
        if getattr(handed_over, field_name) is not getattr(declared, field_name):
            _fail_declaration_field(
                regime_name=regime_name, solver=solver, field_name=field_name
            )
    before_readers = handed_over.continuation_reader_capabilities
    after_readers = declared.continuation_reader_capabilities
    changed_readers = (
        before_readers is not after_readers
        if before_readers is None or after_readers is None
        else before_readers.keys() != after_readers.keys()
        or any(
            before_readers[period].keys() != after_readers[period].keys()
            or any(
                before_readers[period][target] is not after_readers[period][target]
                for target in before_readers[period]
            )
            for period in before_readers
        )
    )
    if changed_readers:
        _fail_declaration_field(
            regime_name=regime_name,
            solver=solver,
            field_name="continuation_reader_capabilities",
        )
    before_slots = handed_over.query_input_authorities
    after_slots = declared.query_input_authorities
    if (
        before_slots is not after_slots
        if before_slots is None or after_slots is None
        else before_slots.keys() != after_slots.keys()
        or any(
            before_slots[period] is not after_slots[period] for period in before_slots
        )
    ):
        _fail_declaration_field(
            regime_name=regime_name,
            solver=solver,
            field_name="query_input_authorities",
        )


def _fail_declaration_field(
    *, regime_name: RegimeName, solver: Solver, field_name: str
) -> None:
    """Report one field a declaration moved that the engine does not honour.

    Args:
        regime_name: Name of the regime whose reads were declared.
        solver: Solver whose `declare_continuation_reads` moved the field.
        field_name: Name of the offending `SolutionKernels` field.

    Raises:
        RegimeInitializationError: Always.

    """
    msg = (
        f"Solver {type(solver).__name__!r} declared continuation reads for "
        f"regime {regime_name!r} in kernels whose {field_name!r} differs from "
        f"the ones it was handed. The engine honours only the `period_kernels` "
        f"of the returned `SolutionKernels`; every other field must come back "
        f"unchanged."
    )
    raise RegimeInitializationError(msg)


def _fail_if_declaring_kernels_carry_an_engine_produced_continuation(
    *, regime_name: RegimeName, solver: Solver, kernels: SolutionKernels
) -> None:
    """Refuse declarations on kernels wrapped in an engine-produced carry.

    A regime that publishes no continuation of its own but is one an
    endogenous-grid parent reads gets its adapters wrapped, engine-side, in the
    decorator that publishes the carry. A solver declaring reads on such a
    regime would attach them to the base programs while the wrapper is what the
    engine executes, so the combination is named here instead of going quiet.

    Args:
        regime_name: Name of the regime whose reads were declared.
        solver: Solver whose `declare_continuation_reads` returned kernels.
        kernels: Kernels the engine passed to the hook.

    Raises:
        RegimeInitializationError: If any period kernel is engine-decorated.

    """
    if not any(
        isinstance(kernel, _TerminalCarryPeriodKernel)
        for kernel in kernels.period_kernels.values()
    ):
        return
    msg = (
        f"Solver {type(solver).__name__!r} declares continuation reads for "
        f"regime {regime_name!r}, whose period kernels the engine wrapped in "
        f"an engine-produced carry adapter because the solver publishes no "
        f"continuation of its own. A solver that declares the leaves it reads "
        f"must publish its own continuation."
    )
    raise RegimeInitializationError(msg)


def _gated_continuation_specs(
    *, canonical_regimes: frozendict[RegimeName, Regime], ages: TimeAxis
) -> frozendict[RegimeName, frozendict[RegimeName, GatedContinuationSchedule]]:
    """Read each gated source's per-target continuation spec off its edges.

    What the source's kernels need from an edge is not the edge: it is how many
    operand channels its continuation array carries, how to gate them, and which
    target coordinates the gate wants. Handing those over as plain values keeps
    the continuation reader below the gated-edge machinery that builds them.

    Args:
        canonical_regimes: Mapping of regime names to canonical regimes whose
            gated edges carry compiled folds.
        ages: The model's age grid, read for the age of each fold period.

    Each target's specs are keyed by the FOLD period, for the reason
    `folds_by_period` is: the combiner carries this edge's projected readers,
    and a leg fallback on an `AgeSpecializedGrid` is read on its own regime's
    nodes, which move with age. A source period must therefore take the
    combiner compiled for the period it LANDS in.

    Returns:
        Immutable mapping of source regime names to their per-target
        continuation schedules, holding only the regimes that declare a gated
        edge.
    """
    target_ages = jnp.asarray(
        [coordinate_at(ages=ages, step=step) for step in range(step_count(ages))],
        dtype=float,
    )
    return frozendict(
        {
            regime_name: frozendict(
                {
                    target: GatedContinuationSchedule(
                        by_period=frozendict(
                            {
                                fold_period: GatedContinuationSpec(
                                    n_channels=edge.channels.count,
                                    combine=compiled.combine.combine,
                                    gate_state_names=(
                                        compiled.combine.gate_state_names
                                    ),
                                    projected_readers=(
                                        compiled.combine.projected_readers
                                    ),
                                    target_ages=target_ages,
                                )
                                for fold_period, compiled in (
                                    edge.folds_by_period.items()
                                )
                            }
                        ),
                        reference_regimes=edge.interpolated_regimes,
                    )
                    for target, edge in regime.gated_edges.items()
                }
            )
            for regime_name, regime in canonical_regimes.items()
            if regime.gated_edges
        }
    )


def _attach_gated_edge_folds(
    *,
    canonical_regimes: frozendict[RegimeName, Regime],
    gated_source_periods: frozendict[tuple[RegimeName, RegimeName], tuple[int, ...]],
    user_regimes: frozendict[RegimeName, UserRegime],
    laws: RegimeLaws,
    regime_to_v_interpolation_info: frozendict[RegimeName, VInterpolationInfo],
    period_to_regime_v_interp: (
        frozendict[int, frozendict[RegimeName, VInterpolationInfo]] | None
    ),
    grid_schedule: AgeGridSchedule | None,
    enable_jit: bool,
) -> frozendict[RegimeName, Regime]:
    """Resolve and compile each source regime's gated-edge folds.

    For every source regime with gated edges, resolve each user
    `GatedEdge` to its engine form and build the `Wbar` producer on the target
    regime's grid (reading the target's processed functions), plus one per-leg
    FALLBACK state projector and a gate evaluator for simulate routing (see
    `build_fallback_state_projector`). Each compiled callable is stored on the
    edge (or, for a projector, on the leg) it belongs to, so the source's
    canonical regime carries one mapping of gated edges rather than several
    that a consumer would have to re-pair.

    The fold and the gate evaluator are keyed by FOLD PERIOD — the period whose
    value arrays they read — because both close over the grids they interpolate
    on, and an `AgeSpecializedGrid` moves a grid's nodes with age while holding
    its shape fixed. One compiled object would then read every other period's
    value at coordinates measured against one period's nodes, flipping the gate
    with no shape error to report it.

    Which grids each closes over differs, so they group separately
    (`_edge_grid_group_key`):

    - the fold interpolates the leg fallbacks' own grids, and takes the
      target's value array as a runtime argument;
    - the gate evaluator interpolates those AND the target's own grid, because
      it re-evaluates the predicate at a realized target-state point.

    Periods whose read grids resolve to identical nodes share one compiled
    object, so an edge reading no age-specialized grid compiles exactly once,
    as it does with no age specialization in the model at all.

    The per-leg fallback state PROJECTOR stays period-invariant: it composes
    projection functions with the target's DAG and interpolates nothing, so no
    grid's nodes enter it.
    """
    regimes = dict(canonical_regimes)
    regime_order = tuple(
        by_position(
            items=canonical_regimes,
            position=lambda name: canonical_regimes[name].regime_id,
        )
    )
    for source_name in regime_order:
        gated_edges = laws[source_name].gated_edges
        if not gated_edges:
            continue
        resolved: dict[RegimeName, ResolvedGatedEdge] = {}
        for target_name in by_position(
            items=gated_edges, position=lambda name: canonical_regimes[name].regime_id
        ):
            edge = gated_edges[target_name]
            resolved_edge = _resolve_gated_edge(
                source_name=source_name,
                target_name=target_name,
                edge=edge,
                user_regimes=user_regimes,
            )
            target_solution = regimes[target_name].solution
            target_deterministic_transitions = _merge_deterministic_transitions(
                transitions=target_solution.transitions,
                transition_plans=target_solution.transition_plans,
                target_order=regime_order,
            )
            # The periods the edge can ever fold at: those after a source
            # period whose selected law declares this gate, where the target
            # holds a value. Backward induction folds at the target's own
            # period and forward simulation at the source's `period + 1`,
            # which is the same period seen from the consumer's side. A target
            # solved at other periods for other sources, or after a source
            # period whose case declares no gate, owes this edge no fold there.
            source_periods = frozenset(
                gated_source_periods.get((source_name, target_name), ())
            )
            fold_periods = tuple(
                period
                for period in regimes[target_name].active_periods
                if period - 1 in source_periods
            )
            # The fold takes the target's value array as a RUNTIME argument and
            # needs only its state names, so it groups on the grids its own
            # readers interpolate -- `interpolated_regimes`, which names the
            # target when a fallback names it and omits it otherwise. The gate
            # evaluator is grouped over the target's grid as well.
            fold_read_regimes = resolved_edge.interpolated_regimes
            grouped_fold_periods = group_periods_by_key(
                active_periods=fold_periods,
                key=functools.partial(
                    _edge_grid_group_key,
                    grid_schedule=grid_schedule,
                    read_regimes=frozenset(fold_read_regimes),
                ),
            )
            grouped_evaluator_periods = group_periods_by_key(
                active_periods=fold_periods,
                key=functools.partial(
                    _edge_grid_group_key,
                    grid_schedule=grid_schedule,
                    read_regimes=frozenset((target_name, *fold_read_regimes)),
                ),
            )
            folds_by_group: dict[Hashable, CompiledEdgeFold] = {}
            for group_key, periods in grouped_fold_periods.items():
                v_info = _v_interpolation_info_at_period(
                    period=periods[0],
                    period_to_regime_v_interp=period_to_regime_v_interp,
                    regime_to_v_interpolation_info=regime_to_v_interpolation_info,
                )
                fold = get_edge_fold(
                    edge=resolved_edge,
                    target_v_info=v_info[target_name],
                    target_functions=target_solution.functions,
                    target_deterministic_transitions=target_deterministic_transitions,
                    reference_v_info=v_info,
                    target_members=user_regimes[target_name].members,
                )
                # Only the grid-level half is jitted here. The combiner runs
                # inside the source's own decision kernel, which is jitted as a
                # whole, and jitting it separately would stage it out twice.
                folds_by_group[group_key] = (
                    dataclass_replace(fold, surfaces=jax.jit(fold.surfaces))
                    if enable_jit
                    else fold
                )
            evaluators_by_group: dict[Hashable, Callable[..., BoolND]] = {}
            for group_key, periods in grouped_evaluator_periods.items():
                v_info = _v_interpolation_info_at_period(
                    period=periods[0],
                    period_to_regime_v_interp=period_to_regime_v_interp,
                    regime_to_v_interpolation_info=regime_to_v_interpolation_info,
                )
                # Never wrapped in `jax.jit` here: it is consumed only inside
                # `route_gated_edges`'s own `jax.vmap` over agents, which
                # stages it out anyway.
                evaluators_by_group[group_key] = get_edge_simulate_gate_evaluator(
                    edge=resolved_edge,
                    target_v_info=v_info[target_name],
                    target_functions=target_solution.functions,
                    target_deterministic_transitions=target_deterministic_transitions,
                    target_members=user_regimes[target_name].members,
                )
            folds_by_period = expand_groups_to_periods(
                grouped_periods=grouped_fold_periods,
                built_by_group=frozendict(folds_by_group),
            )
            simulate_gate_evaluators_by_period = expand_groups_to_periods(
                grouped_periods=grouped_evaluator_periods,
                built_by_group=frozendict(evaluators_by_group),
            )
            legs_with_projectors = tuple(
                dataclass_replace(
                    leg,
                    fallback_state_projector=build_fallback_state_projector(
                        ref=leg.realized_fallback,
                        route=leg.route,
                        phase=None if leg.simulate_fallback is None else "simulate",
                        # A routed row lands in the fallback regime as a
                        # SIMULATED agent, so it owes a coordinate on every
                        # state that regime carries in simulation — the states
                        # it carries only there (no solve axis) included.
                        fallback_simulate_state_names=regimes[
                            leg.realized_fallback.regime
                        ].simulation.state_names,
                        target_regime_name=target_name,
                        # The router binds the realized candidate landing, so a
                        # state the target carries only in simulation is a state.
                        target_state_names=regimes[target_name].simulation.state_names,
                        target_functions=target_solution.functions,
                        target_deterministic_transitions=(
                            target_deterministic_transitions
                        ),
                    ),
                )
                for leg in resolved_edge.legs
            )
            resolved[target_name] = dataclass_replace(
                resolved_edge,
                legs=legs_with_projectors,
                folds_by_period=folds_by_period,
                simulate_gate_evaluators_by_period=simulate_gate_evaluators_by_period,
            )
        regimes[source_name] = dataclass_replace(
            regimes[source_name],
            gated_edges=frozendict(resolved),
        )
    return frozendict(regimes)


def _v_interpolation_info_at_period(
    *,
    period: int,
    period_to_regime_v_interp: (
        frozendict[int, frozendict[RegimeName, VInterpolationInfo]] | None
    ),
    regime_to_v_interpolation_info: frozendict[RegimeName, VInterpolationInfo],
) -> frozendict[RegimeName, VInterpolationInfo]:
    """Every regime's V-interpolation info as of `period`.

    Uses a regime's grid at `period` where it is age-specialized (from the
    schedule-built per-period map), and its representative grid otherwise. With
    no age-specialized state anywhere the representative mapping is returned
    unchanged — the very object the age-invariant build passes — so nothing
    downstream can distinguish the two.

    The sibling `continuation_info_lookup` answers the same question one period
    ahead, because a continuation reads `V_{t+1}`; a gated edge folds the value
    of the period it is standing in, so this one does not shift.
    """
    if period_to_regime_v_interp is None:
        return regime_to_v_interpolation_info
    per_period = period_to_regime_v_interp.get(period, frozendict())
    return frozendict(
        {
            regime_name: per_period.get(regime_name, info)
            for regime_name, info in regime_to_v_interpolation_info.items()
        }
    )


def _edge_grid_group_key(
    *,
    period: int,
    grid_schedule: AgeGridSchedule | None,
    read_regimes: frozenset[RegimeName],
) -> Hashable:
    """Fingerprint the grids of `read_regimes` at `period`.

    Two fold periods may share one compiled object exactly when every grid it
    closes over resolves to the same NODES, so the caller passes the regimes
    that object actually interpolates — which differs between the fold and the
    gate evaluator (see `_attach_gated_edge_folds`). The key is built from the
    resolved nodes rather than from the user's `AgeSpecializedGrid.signature(age)`,
    so an under-specified signature splits the periods instead of merging two
    genuinely different grids onto one compiled object; the signature rides
    along so an over-specified one still splits, matching how `Q_and_F` periods
    group.

    Returns a constant when the model declares no age-specialized grid, so the
    edge compiles once.
    """
    if grid_schedule is None:
        return ()
    at_period = grid_schedule.by_period.get(period, {})
    return frozenset(
        (
            regime_name,
            state_name,
            resolved.signature,
            np.asarray(resolved.nodes).tobytes(),
        )
        for regime_name in read_regimes
        for state_name, resolved in at_period.get(regime_name, {}).items()
    )


def _merge_deterministic_transitions(
    *,
    target_order: tuple[RegimeName, ...],
    transitions: TransitionFunctionsMapping,
    transition_plans: TargetTransitionPlans,
) -> frozendict[TransitionFunctionName, TransitionFunction]:
    """Merge a target's deterministic `next_<state>` laws across its bundles.

    A gated-edge fold projects the source's cell INTO the target's state space,
    so it is evaluated where next-period values exist -- a transition role, not a
    within-period read. That is why it may read a `next_<state>` at all: the ban
    is on `utility` and constraints, which run at this period's states.

    Own-regime laws are target-independent, so the lowest regime ID declaring
    each name supplies its law. An unrealised draw has no value to project, so
    stochastic transitions are excluded.

    The merge needs no cross-target conflict check. The merged law is bound
    only into transition-role reads, never into the WITHIN-PERIOD decision, so
    a name whose law differs across target bundles cannot silently disagree
    with the per-target simulate update — that update reads its own target's
    bundle.
    """
    merged: dict[TransitionFunctionName, TransitionFunction] = {}
    for target_regime_name in target_order:
        if target_regime_name not in transitions:
            continue
        for name, func in transitions[target_regime_name].items():
            if transition_plans[target_regime_name].is_lottery(name):
                continue
            merged.setdefault(name, func)
    return frozendict(merged)


def _resolve_gated_edge(
    *,
    source_name: RegimeName,
    target_name: RegimeName,
    edge: GatedEdge,
    user_regimes: frozendict[RegimeName, UserRegime],
) -> ResolvedGatedEdge:
    """Resolve one user `GatedEdge` to its engine form.

    Validated already by `_fail_if_gated_edges_invalid`, so every named regime
    and member exists. Legs are ordered by the source's members; each leg's
    OPEN-branch target component and its fallback member become trailing-
    axis indices on the engine regime's member axis.
    """
    target_members = user_regimes[target_name].members

    def _resolve_ref(ref: ProjectedRegimeValue) -> ResolvedProjectedRegimeValue:
        return ResolvedProjectedRegimeValue(
            regime=ref.regime,
            projection=frozendict(ref.projection),
            member_index=landing_member_index(
                members=user_regimes[ref.regime].members,
                role=ref.member,
            ),
            member=ref.member,
        )

    # The source's legs are iterated in its member order so `Wbar`'s trailing
    # axis matches the source's member axis. The member `"self"` follows the
    # one leg under whatever key it was declared.
    source_members = user_regimes[source_name].members
    if "self" in source_members:
        (key,) = edge.legs
        leg_order = ((key, "self"),)
    else:
        leg_order = tuple((member, member) for member in source_members)

    legs: list[ResolvedMemberRoute] = []
    for leg_key, source_member in leg_order:
        leg = edge.legs[leg_key]
        legs.append(
            ResolvedMemberRoute(
                route=leg_key,
                source_member=source_member,
                target_component_index=landing_member_index(
                    members=target_members, role=leg.target_member
                ),
                target_member=leg.target_member,
                fallback=_resolve_ref(leg.solve_fallback),
                simulate_fallback=(
                    _resolve_ref(leg.simulate_fallback)
                    if leg.fallback_is_phased
                    else None
                ),
            )
        )
    # The target is excluded even when a fallback names it (a
    # self-referencing edge): every consumer already carries the target's own
    # same-period V and params under the target's key
    # (`build_same_period_mapping_for_fold` seeds it, and both the solve-side
    # roll and the simulate-side router gate on the target being solved before
    # they look at the references at all), so listing it here would only
    # re-derive what those consumers hold.
    reference_regimes = tuple(
        regime_name
        for regime_name in unique_in_order(tuple(leg.fallback.regime for leg in legs))
        if regime_name != target_name
    )
    return ResolvedGatedEdge(
        target=target_name,
        gate=edge.gate,
        legs=tuple(legs),
        reference_regimes=reference_regimes,
    )


def _edge_reference_regimes(
    *, law: RegimeLaw, targets: tuple[RegimeName, ...] | None = None
) -> frozenset[RegimeName]:
    """Collect all current-value reads of the selected gates in either phase."""
    return frozenset(
        name
        for target, edge in law.gated_edges.items()
        if targets is None or target in targets
        for name in edge.reference_regimes(phases=("solve", "simulate"))
    )


def _resolve_pareto_weights(
    *, user_regime: UserRegime, spec: PhasedRegimeSpec
) -> ParetoWeights:
    """Resolve a regime's Pareto weight evaluator.

    Every regime gets the evaluator its kernels call at every cell — built
    from the declared `pareto_objective`, or from equal weights when it
    declares none.

    Raises:
        ModelInitializationError: If a weight reads one of the regime's
            actions.
    """
    _fail_if_a_pareto_weight_reads_an_action(user_regime)
    return build_pareto_weights(
        objective=user_regime.pareto_objective,
        members=user_regime.members,
        state_names=frozenset(user_regime.states),
        carried_imputations=frozendict(
            {
                name: spec.solution.functions[name]
                for name in spec.carried_only_state_names
            }
        ),
        solve_functions=spec.solution.functions,
    )


def _fail_if_a_pareto_weight_reads_an_action(user_regime: UserRegime) -> None:
    """Reject a Pareto weight that depends on the choice it helps make.

    The members' argmax runs against one Pareto weighting. A weight that varies
    with the action states a different objective per candidate, and the
    maximizer of that is a Pareto optimum of no fixed weighting — so it is
    refused where it is declared rather than silently maximized.

    Raises:
        ModelInitializationError: Naming every weight that reads an action, in
            member-name order.
    """
    objective = user_regime.pareto_objective
    if objective is None:
        return
    actions = set(user_regime.actions)
    errors: list[str] = []
    for name in in_message_order(frozenset(objective.weights)):
        weight = objective.weights[name]
        if not is_user_function(weight):
            continue
        read = sorted(actions & set(get_union_of_args(weight)))
        if read:
            errors.append(
                f"The Pareto weight of member {name!r} reads the "
                f"action(s) {read}. A weight that varies with the choice it "
                "helps make states a different Pareto-weighted objective per "
                "candidate, whose maximizer is a Pareto optimum of no fixed "
                "weighting. Read a state instead, or move the dependence into "
                "the members' own utilities."
            )
    if errors:
        raise ModelInitializationError(format_messages(tuple(errors)))


def _fail_if_collective_regime_targets_unsupported(
    *,
    user_regimes: frozendict[RegimeName, UserRegime],
    laws: RegimeLaws,
    nested_transitions_by_regime: frozendict[RegimeName, _TransitionBundles],
) -> None:
    """Reject regime transitions mixing collective and mismatched members.

    The continuation reads each target's
    `next_V_arr` with the SOURCE regime's member layout: the source expects
    every target leaf to carry its own members on the trailing member axis.
    Per-member
    routing across member layouts (dissolution into `single_f`/`single_m`,
    marriage formation) requires a declared gated edge.
    Each returns a continuation in the original source's member layout.
    An ordinary non-terminal transition whose reachable target declares
    different `members` is rejected here. Two regimes whose one member is
    `"self"` have the same members.

    Args:
        user_regimes: Mapping of regime names to finalized user regimes.
        laws: Each regime's law, bound from `Model(edges=...)`, by regime name.
        nested_transitions_by_regime: Per-regime solve-phase transition
            bundles; their keys are the regime's reachable targets.

    Raises:
        NotImplementedError: If a non-terminal regime's reachable target
            declares a different `members` tuple; one error names every such
            pair, in name order.

    """
    errors: list[str] = []
    for regime_name in in_message_order(user_regimes):
        user_regime = user_regimes[regime_name]
        if laws[regime_name].terminal:
            continue
        for target_regime_name in in_message_order(
            nested_transitions_by_regime.get(regime_name, frozendict())
        ):
            target_regime = user_regimes.get(target_regime_name)
            if target_regime is None:
                continue
            # Declared gates return source-owned continuation values through
            # explicit member routes. Ordinary transitions still require
            # identical layouts; declaration of another target grants no
            # exemption to this one.
            if target_regime_name in laws[regime_name].gated_edges:
                continue
            if user_regime.members != target_regime.members:
                msg = (
                    f"Regime '{regime_name}' (members="
                    f"{user_regime.members}) can reach regime "
                    f"'{target_regime_name}' (members="
                    f"{target_regime.members}), but every transition "
                    "target of a collective regime must be a collective regime "
                    "with the identical `members` tuple (and a regime with one "
                    "member cannot target a collective one). A source with one "
                    "member names the role it enters this target in with "
                    "`Transition(roles=...)`; other per-member routing "
                    "across these layouts requires a `Gate` with explicit "
                    "member routes for this target."
                )
                errors.append(msg)
    if errors:
        raise NotImplementedError(format_messages(tuple(errors)))


def _fail_if_gated_edges_invalid(
    *,
    user_regimes: frozendict[RegimeName, UserRegime],
    laws: RegimeLaws,
    representative_user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    regime_to_v_interpolation_info: frozendict[RegimeName, VInterpolationInfo],
    regimes_to_active_periods: frozendict[RegimeName, tuple[int, ...]],
    gated_source_periods: frozendict[tuple[RegimeName, RegimeName], tuple[int, ...]],
) -> None:
    """Validate every `gated_edges` declaration against the other regimes.

    Checks, per edge: the target regime exists; each
    leg's OPEN-branch target component names a target member (or is `None`
    for a singleton target); each fallback names an existing
    regime, with a member iff that regime is collective, and a projection
    covering exactly the states that reference's own consumer needs
    (`_fail_if_ref_invalid`); and every regime the edge reads
    (its fallbacks) is active in every period its target is active
    (co-activity: the edge's Wbar reads those same-period Vs whenever the
    target is solved, so a reference that was never solved cannot be read).

    Raises:
        ModelInitializationError: Naming every invalid edge, in (source, target)
            name order. Within one edge the checks run in the order above and
            stop at its first violation, since each later check reads what an
            earlier one validated.
    """
    errors: list[str] = []
    for regime_name in in_message_order(user_regimes):
        gated_edges = laws[regime_name].gated_edges
        for target_name in in_message_order(gated_edges):
            try:
                _fail_if_gated_edge_invalid(
                    regime_name=regime_name,
                    target_name=target_name,
                    edge=gated_edges[target_name],
                    user_regimes=user_regimes,
                    representative_user_regimes=representative_user_regimes,
                    regime_to_v_interpolation_info=regime_to_v_interpolation_info,
                    regimes_to_active_periods=regimes_to_active_periods,
                    gated_source_periods=gated_source_periods,
                )
            except ModelInitializationError as error:
                # A narrower error type stays its own refusal and is raised as is.
                if type(error) is not ModelInitializationError:
                    raise
                errors.append(str(error))
    if errors:
        raise ModelInitializationError(format_messages(tuple(errors)))


def _fail_if_gated_edge_invalid(
    *,
    regime_name: RegimeName,
    target_name: RegimeName,
    edge: GatedEdge,
    user_regimes: frozendict[RegimeName, UserRegime],
    representative_user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    regime_to_v_interpolation_info: frozendict[RegimeName, VInterpolationInfo],
    regimes_to_active_periods: frozendict[RegimeName, tuple[int, ...]],
    gated_source_periods: frozendict[tuple[RegimeName, RegimeName], tuple[int, ...]],
) -> None:
    """Validate one `gated_edges` declaration; see `_fail_if_gated_edges_invalid`.

    Raises:
        ModelInitializationError: On the edge's first violated check, its legs
            in name order.
    """
    prefix = (
        f"Regime {regime_name!r}, value-dependent transition into {target_name!r}: "
    )
    target = user_regimes.get(target_name)
    if target is None:
        msg = (
            f"{prefix}the target regime is not part of the model. "
            f"Known regimes: {sorted(user_regimes)}."
        )
        raise ModelInitializationError(msg)
    for leg_key in in_message_order(edge.legs):
        leg = edge.legs[leg_key]
        leg_prefix = f"{prefix}route '{leg_key}': "
        _fail_if_target_member_invalid(
            leg_prefix=leg_prefix,
            target=target,
            target_name=target_name,
            target_member=leg.target_member,
        )
        # A single reference serves both phases and so owes the wider
        # (simulate) projection; a `Phased` one is checked against the
        # phase that actually reads it.
        if leg.fallback_is_phased:
            _fail_if_ref_invalid(
                prefix=f"{leg_prefix}fallback (solve) ",
                ref=leg.solve_fallback,
                user_regimes=user_regimes,
                representative_user_regimes=representative_user_regimes,
                regime_to_v_interpolation_info=regime_to_v_interpolation_info,
                projection_phase="solve",
            )
            _fail_if_ref_invalid(
                prefix=f"{leg_prefix}fallback (simulate) ",
                ref=leg.simulate_fallback,
                user_regimes=user_regimes,
                representative_user_regimes=representative_user_regimes,
                regime_to_v_interpolation_info=regime_to_v_interpolation_info,
                projection_phase="simulate",
            )
        else:
            _fail_if_ref_invalid(
                prefix=f"{leg_prefix}fallback ",
                ref=leg.solve_fallback,
                user_regimes=user_regimes,
                representative_user_regimes=representative_user_regimes,
                regime_to_v_interpolation_info=regime_to_v_interpolation_info,
                projection_phase="simulate",
            )
    _fail_if_duplicate_fallback_regimes(
        members=user_regimes[regime_name].members if len(edge.legs) > 1 else (),
        prefix=prefix,
        edge=edge,
        target_state_names=simulate_variables_from_regime(
            user_regime=representative_user_regimes[target_name]
        ).state_names,
    )
    _fail_if_gated_edge_references_inactive(
        prefix=prefix,
        source_name=regime_name,
        target_name=target_name,
        edge=edge,
        regimes_to_active_periods=regimes_to_active_periods,
        gated_periods=gated_source_periods.get((regime_name, target_name), ()),
    )
    _fail_if_off_grid_landing_is_possible(
        prefix=prefix,
        edge=edge,
        target=representative_user_regimes[target_name],
    )


def _fail_if_off_grid_landing_is_possible(
    *,
    prefix: str,
    edge: GatedEdge,
    target: FinalizedUserRegime,
) -> None:
    """Reject `off_grid="reject"` on a target a source can land between.

    The promise the setting buys is that the gate is never asked about a point
    the target's grid does not hold: then reading the operands at the landing
    point and reading the gate-baked surface there are the same read, and the
    approximation the default carries does not arise. A continuous target state
    breaks it — a law of motion lands wherever it lands.

    Raises:
        ModelInitializationError: If the target carries a continuous state.
    """
    if edge.off_grid != "reject":
        return
    continuous_states = sorted(
        name for name, grid in target.states.items() if isinstance(grid, ContinuousGrid)
    )
    if not continuous_states:
        return
    msg = (
        f'{prefix}`off_grid="reject"` promises that the source never lands '
        f"between the target's grid nodes, but the target carries the "
        f"continuous state(s) {continuous_states}, whose law of motion lands "
        'wherever it lands. Use the default `off_grid="pointwise"`, which '
        "reads each operand at the landing point and gates it there, or "
        "discretize the state."
    )
    raise ModelInitializationError(msg)


def _fail_if_gated_edge_references_inactive(
    *,
    prefix: str,
    source_name: RegimeName,
    target_name: RegimeName,
    edge: GatedEdge,
    regimes_to_active_periods: frozendict[RegimeName, tuple[int, ...]],
    gated_periods: tuple[int, ...],
) -> None:
    """Reject a gated edge whose fallback is not co-active with its target on
    every period whose `Wbar` is actually consumed.

    `_roll_gated_edges` folds the edge's `Wbar`
    in each period $t$ the TARGET regime is solved, reading each fallback's
    SAME-PERIOD V, and that `Wbar` is consumed by the SOURCE
    one period earlier (at $t-1$). If a referenced regime is inactive in a
    period whose `Wbar` is consumed, its V does not exist and silently rolling
    the previous period's `Wbar` would feed the source a STALE later-period value.

    Which target-active periods are consumed is `source_reads_folded_wbar`'s
    question, asked of `gated_periods` — the source periods whose selected law
    declares this gate. A period whose `Wbar` no source reads may legitimately
    reference an unsolved regime, and rejecting those would rule out an
    ordinary self-loop edge at the target's earliest active period, or a
    source case that declares no gate. Require every referenced regime to be
    active on every consumed period, so the roll is well defined wherever its
    result is used.
    """
    reference_regime_names = {
        leg.solve_fallback.regime for leg in edge.legs.values()
    } | {leg.simulate_fallback.regime for leg in edge.legs.values()}
    source_active_periods = set(gated_periods)
    consumed_periods = {
        period
        for period in regimes_to_active_periods[target_name]
        if source_reads_folded_wbar(
            source_active_periods=source_active_periods, fold_period=period
        )
    }
    for ref_regime_name in sorted(reference_regime_names):
        missing_periods = sorted(
            consumed_periods - set(regimes_to_active_periods[ref_regime_name])
        )
        if missing_periods:
            msg = (
                f"{prefix}the fallback regime '{ref_regime_name}' must be solved "
                f"in every period in which '{source_name}' can enter "
                f"'{target_name}', but it is not solved in period(s) "
                f"{missing_periods}. Change `Model(edges=...)` so that it is, or "
                "name another fallback regime."
            )
            raise ModelInitializationError(msg)


def _fail_if_duplicate_fallback_regimes(
    *,
    prefix: str,
    edge: GatedEdge,
    target_state_names: tuple[StateName, ...],
    members: tuple[str, ...],
) -> None:
    """Reject an edge whose legs share a fallback regime they may write apart.

    `route_gated_edges`
    (`_lcm.simulation.gated_routing`) writes EVERY leg's own projected
    fallback state into `leg.fallback.regime`'s per-agent state slot, one
    leg at a time, masked by `agents_in_regime` — never keyed by leg. If
    two legs of the SAME edge name the same fallback regime with different
    projections, the second leg's write silently overwrites the
    first's for every agent in the source regime, regardless of which leg
    `_select_own_leg` would actually select for a given row — a genuine data
    corruption, not merely an unused branch. A singleton source (exactly one
    leg) can never trigger this; only a multi-leg (collective) source can.

    Two legs write the same value exactly when their references name the same
    member and the same projection function per state, and no such
    function reads a parameter: a parameter is qualified by the leg's route
    (`_route_fallback_with_qualified_params`), so each leg may bind its own
    value, while every other argument is the target's realized state or the
    period context, the same for both legs. Such legs may share the regime.
    """
    # The check is per phase: the fold reads the solve references and the
    # router writes into the simulate ones, so each phase's references are
    # compared with the same phase's only.
    duplicates: set[RegimeName] = set()
    params_read: dict[StateName, list[str]] = {}
    declarations_differ = False
    for phase_refs in (
        (edge.legs[key].solve_fallback for key in members),
        (edge.legs[key].simulate_fallback for key in members),
    ):
        first_by_regime: dict[RegimeName, ProjectedRegimeValue] = {}
        for ref in phase_refs:
            if ref.regime not in first_by_regime:
                first_by_regime[ref.regime] = ref
                continue
            first = first_by_regime[ref.regime]
            same = (
                first.member == ref.member
                and first.projection.keys() == ref.projection.keys()
                and all(first.projection[s] is f for s, f in ref.projection.items())
            )
            reads = {
                state_name: params
                for state_name, projection in ref.projection.items()
                if (
                    # Named in a refusal only: sorted at the message boundary.
                    params := sorted(
                        arg
                        for arg in get_union_of_args(projection)
                        if arg not in target_state_names
                        and arg not in EDGE_PERIOD_CONTEXT_ARGS
                    )
                )
            }
            if same and not reads:
                continue
            duplicates.add(ref.regime)
            declarations_differ |= not same
            params_read.update(reads)
    if duplicates:
        msg = (
            f"{prefix}two or more routes share the same fallback regime "
            f"{sorted(duplicates)}. The simulation stores the states that each "
            "route's projection gives in that regime, so one route would overwrite "
            "the states of the other. Give "
            "each route its own fallback regime. Routes may share one only where "
            "their fallbacks name the same member and the same "
            "projection function for every state, and none of those "
            "functions reads a parameter (any argument other than the "
            "target's states, `period` and `age`)"
        )
        if not declarations_differ:
            reads_text = "; ".join(
                f"the projection for {state_name!r} reads the parameter "
                f"{', '.join(map(repr, params))}"
                for state_name, params in params_read.items()
            )
            msg += f"; here {reads_text}, which can differ between the routes"
        raise ModelInitializationError(f"{msg}.")


def _fail_if_target_member_invalid(
    *,
    leg_prefix: str,
    target: UserRegime,
    target_name: RegimeName,
    target_member: str | None,
) -> None:
    """Reject an edge leg whose OPEN-branch target component is inconsistent.

    A leg names the member `"self"` by naming no target member.
    """
    if "self" in target.members:
        if target_member is not None:
            msg = (
                f"{leg_prefix}names target_member "
                f"'{target_member}', but the target regime "
                f"'{target_name}' has only one member. Drop `target_member`."
            )
            raise ModelInitializationError(msg)
    elif target_member is None:
        msg = (
            f"{leg_prefix}the target regime '{target_name}' is collective "
            f"(members={target.members}). Name the member that the agent becomes "
            "when the gate is open with `target_member=...`."
        )
        raise ModelInitializationError(msg)
    elif target_member not in target.members:
        msg = (
            f"{leg_prefix}names target_member '{target_member}', "
            f"which is not one of the target's members {target.members}."
        )
        raise ModelInitializationError(msg)


def _fail_if_ref_invalid(
    *,
    prefix: str,
    ref: ProjectedRegimeValue,
    user_regimes: frozendict[RegimeName, UserRegime],
    representative_user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    regime_to_v_interpolation_info: frozendict[RegimeName, VInterpolationInfo],
    projection_phase: Literal["solve", "simulate"],
) -> None:
    """Reject an edge fallback with an invalid endpoint.

    `projection_phase` says which of the reference regime's state sets the
    projection owes a coordinate function for, and the two consumers of a
    `ProjectedRegimeValue` answer that differently:

    - `"solve"` — the solve side of a `Phased` fallback only reads the reference
      regime's value function, whose axes are that regime's solve states. A
      coordinate on a state the solve grid has no axis for would have nothing to
      index.
    - `"simulate"` — a LEG FALLBACK additionally writes the dissolved
      member's next-period row into the fallback regime, and forward
      simulation carries every one of that regime's simulate states per
      agent. A state left unprojected keeps whatever the row held before
      the edge routed it there. The solve states are a subset, so the same
      projection still serves the fold's V read, which picks the axes it
      interpolates over by name.
    """
    reference = user_regimes.get(ref.regime)
    if reference is None:
        msg = (
            f"{prefix}reference regime '{ref.regime}' is not part of the model. "
            f"Known regimes: {sorted(user_regimes)}."
        )
        raise ModelInitializationError(msg)
    # A reference names the member `"self"` by naming no member.
    if "self" in reference.members:
        if ref.member is not None:
            msg = (
                f"{prefix}names member '{ref.member}', but the "
                f"reference regime '{ref.regime}' has only one member. Drop "
                "`member`."
            )
            raise ModelInitializationError(msg)
    elif ref.member is None:
        msg = (
            f"{prefix}the reference regime '{ref.regime}' is collective "
            f"(members={reference.members}); name whose value to read "
            "via `member=...`."
        )
        raise ModelInitializationError(msg)
    elif ref.member not in reference.members:
        msg = (
            f"{prefix}names member '{ref.member}', not one of the "
            f"reference regime's members {reference.members}."
        )
        raise ModelInitializationError(msg)
    if projection_phase == "simulate":
        # Read off the reference's own declaration rather than its solved grid:
        # a carried state is a `Phased` entry in `states` and never an axis of
        # the V-interpolation info. The REPRESENTATIVE form is the declaration to
        # read: it resolves an `AgeSpecializedGrid` to that regime's
        # representative-age grid, so such a state is classified as the grid
        # state it is, while `Phased` entries are preserved verbatim, so a
        # carried state is still visible as one.
        expected_states = set(
            simulate_variables_from_regime(
                user_regime=representative_user_regimes[ref.regime]
            ).state_names
        )
        coverage = "state the reference regime carries in simulation"
    else:
        expected_states = set(regime_to_v_interpolation_info[ref.regime].state_names)
        coverage = "state of the reference regime's value function"
    if set(ref.projection) != expected_states:
        msg = (
            f"{prefix}the projection must supply exactly one coordinate function "
            f"per {coverage} ({sorted(expected_states)}); got "
            f"{sorted(ref.projection)}."
        )
        raise ModelInitializationError(msg)


def _period_to_state_nodes(
    *,
    regime_name: RegimeName,
    grid_schedule: AgeGridSchedule | None,
    active_periods: tuple[int, ...],
) -> frozendict[int, frozendict[StateName, Float1D]] | None:
    """Return this regime's age-specialized state nodes, per active period.

    `None` when the model has no age-specialized grid, or when this regime declares
    none, so an age-invariant regime hands its solver exactly what it handed before.
    """
    if grid_schedule is None:
        return None
    specialized = grid_schedule.specialized_states_by_regime.get(
        regime_name, frozenset()
    )
    if not specialized:
        return None
    return frozendict(
        {
            period: frozendict(
                {
                    state_name: by_regime[regime_name][state_name].nodes
                    for state_name in sorted(specialized)
                }
            )
            for period, by_regime in grid_schedule.by_period.items()
            if regime_name in by_regime and period in active_periods
        }
    )


def _period_to_regime_grid_signature(
    *, grid_schedule: AgeGridSchedule | None, period_regimes: PeriodRegimes | None
) -> frozendict[int, frozendict[RegimeName, Hashable]] | None:
    """Return every regime's user-declared age-specialization signature, per period.

    A regime's entry is its grid signature; a regime declaring an
    `AgeSpecializedFunction` pairs it with its function signatures, so a kernel
    reading that regime's DAG at the period never shares a program across
    periods whose functions differ. `None` for an age-invariant model, so its
    solvers group periods exactly as they did before.
    """
    if grid_schedule is None and period_regimes is None:
        return None
    grids = {} if grid_schedule is None else grid_schedule.by_period
    functions = {} if period_regimes is None else period_regimes.function_signatures
    by_period: dict[int, dict[RegimeName, Hashable]] = {}
    for period, regimes in grids.items():
        for regime_name in regimes:
            by_period.setdefault(period, {})[regime_name] = cast(
                "AgeGridSchedule", grid_schedule
            ).grid_signature(period=period, regime_name=regime_name)
    for period, signatures in functions.items():
        for regime_name, signature in signatures.items():
            at_period = by_period.setdefault(period, {})
            at_period[regime_name] = (at_period.get(regime_name, ()), signature)
    return frozendict(
        {period: frozendict(signatures) for period, signatures in by_period.items()}
    )


def _build_period_v_interpolation_info(
    *,
    representative_user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    grid_schedule: AgeGridSchedule | None,
    sharded_state_names: frozenset[StateName],
) -> frozendict[int, frozendict[RegimeName, VInterpolationInfo]] | None:
    """Per-period continuation interpolation info, from cached concrete grids.

    For every active period holding an age-specialized grid, overlay that period's
    concrete grids on the representative regime and build its `VInterpolationInfo`,
    so period `t`'s continuation `V_{t+1}` is tabulated on the target regime's
    grid **at period `t+1`**. Never calls an age factory — it only transforms
    already-built concrete grids. `None` when no state is age-specialized.
    """
    if grid_schedule is None:
        return None
    result: dict[int, frozendict[RegimeName, VInterpolationInfo]] = {}
    for period, regimes_at_period in grid_schedule.by_period.items():
        result[period] = frozendict(
            {
                regime_name: create_v_interpolation_info(
                    user_regime=representative_user_regimes[regime_name].rebuild(
                        states={
                            **representative_user_regimes[regime_name].states,
                            **{
                                state_name: resolved.grid
                                for state_name, resolved in states.items()
                            },
                        }
                    ),
                    sharded_state_names=sharded_state_names,
                )
                for regime_name, states in regimes_at_period.items()
            }
        )
    return frozendict(result)


def _state_handoff_errors(
    *,
    phase_name: PhaseName,
    phase_reachability: PhaseReachability,
    specs: frozendict[RegimeName, PhasedRegimeSpec],
    ages: TimeAxis,
    broadcast_variables: frozendict[RegimeName, frozenset[StateOrActionName]],
) -> tuple[str, ...]:
    """Return errors for target states without a valid retained-edge handoff.

    Each error names the declaration the target carries the state from: its own
    `Regime(states=...)`, or `Model(states=...)` when `broadcast_variables`
    lists the state for the target.
    """
    phase_slices: dict[RegimeName, RegimePhaseSpec] = {
        regime_name: getattr(spec, phase_name) for regime_name, spec in specs.items()
    }
    error_messages: list[str] = []
    for step in range(phase_reachability.n_steps - 1):
        for source in sorted(phase_reachability.active_regimes_by_period[step]):
            source_slice = phase_slices[source]
            for target in phase_reachability.targets(step=step, source=source):
                target_slice = phase_slices[target]
                for state_name, target_grid in sorted(target_slice.grid_states.items()):
                    # A value reaching a process the source does not hold
                    # has to be placed on the target's support from inside the
                    # source's Bellman equation -- as the process's own
                    # unconditional weights without an entry law, and as a
                    # coordinate on its nodes with one. The model build does so
                    # for a law fixed at construction only. A source holding the
                    # same process places nothing: the process transitions under
                    # the target's law, with the target's parameters.
                    #
                    # A different fixed coefficient does not remove a carried
                    # solve axis. Keep the node check even for that case.
                    if isinstance(
                        target_grid, _ContinuousStochasticProcess
                    ) and not _solve_laws_agree(
                        specs=specs, source=source, target=target, state_name=state_name
                    ):
                        entry_error = _runtime_param_entry_error(
                            source_grid=specs[source].solution.grid_states.get(
                                state_name
                            ),
                            target_solve_grid=specs[target].solution.grid_states.get(
                                state_name
                            ),
                            phase_name=phase_name,
                            ages=ages,
                            period=step,
                            source=source,
                            target=target,
                            state_name=state_name,
                            target_grid=target_grid,
                        ) or _rouwenhorst_node_mismatch_error(
                            phase_name=phase_name,
                            source=source,
                            target=target,
                            state_name=state_name,
                            source_grid=specs[source].solution.grid_states.get(
                                state_name
                            ),
                            target_grid=target_grid,
                        )
                        if entry_error is not None:
                            error_messages.append(entry_error)
                            continue
                    if _has_valid_state_handoff(
                        source_slice=source_slice,
                        target=target,
                        state_name=state_name,
                    ):
                        continue
                    # With no handoff, an IID process is still supplied: an IID
                    # draw does not depend on its previous value, so the
                    # target's entry distribution is the process's own
                    # unconditional law and there is nothing for the source to
                    # hand over. Every other state -- including an AR(1)
                    # process, whose next draw does depend on a previous value
                    # the source would have to supply -- has no next-period
                    # value here.
                    #
                    # A state-conditioned process is in the second group despite
                    # being IID: its row depends on the time-t conditioning
                    # state, so it has no unconditional law to be entered at.
                    # The test is what the row reads, not which family it
                    # belongs to.
                    if (
                        isinstance(target_grid, _IIDProcess)
                        and target_grid.state_conditioned is None
                    ):
                        continue
                    state_kind = (
                        "stochastic process"
                        if isinstance(target_grid, _ContinuousStochasticProcess)
                        else "state"
                    )
                    # A model-level state redeclared on the source is refused as
                    # ambiguous, so only the entry law fixes that case.
                    if state_name in broadcast_variables.get(target, ()):
                        declaration = (
                            "the model-level `Model(states=...)` declaration, "
                            f"kept on '{target}' because '{target}' uses it"
                        )
                        fixes = (
                            "Define a target-specific entry law for "
                            f"'{state_name}' on '{source}', or remove the edge "
                            f"'{source}' -> '{target}' at this age from "
                            "`Model(edges=...)`."
                        )
                    else:
                        declaration = "its own `Regime(states=...)` declaration"
                        fixes = (
                            f"Declare '{state_name}' on '{source}', define a "
                            "target-specific entry law, or remove the edge "
                            f"'{source}' -> '{target}' at this age from "
                            "`Model(edges=...)`."
                        )
                    error_messages.append(
                        f"{phase_name} phase, "
                        f"period {period_of_step(ages=ages, step=step)} "
                        f"(age {_display_age(ages=ages, period=step)}), "
                        f"source '{source}' -> "
                        f"period {period_of_step(ages=ages, step=step + 1)} "
                        f"(age {_display_age(ages=ages, period=step + 1)}), "
                        f"target '{target}': "
                        f"'{target}' carries {state_kind} '{state_name}' from "
                        f"{declaration}, but the "
                        f"source does not carry '{state_name}' and defines no "
                        f"entry law, so no next-period value exists. {fixes}"
                    )
    return tuple(error_messages)


def _fail_if_a_law_reads_a_draw_the_edge_lacks(
    *,
    source_regime_name: RegimeName,
    reads_by_law: frozendict[str, frozenset[str]],
    state_grids: frozendict[RegimeName, frozendict[StateName, Grid]],
    source_draws: frozenset[tuple[RegimeName, StateName]],
) -> None:
    """Refuse a state law that reads `next_<state>` where the edge has none.

    A law toward a target may read the next-period value of a state the target
    carries, or a draw of a random state the source takes on that edge. Any other
    `next_<state>` has no value on the edge.

    Raises:
        ModelInitializationError: Naming every transition cell, the `next_`
            argument it reads and the target that does not carry the state.

    """
    state_names = sorted({name for grids in state_grids.values() for name in grids})
    errors = []
    for qname, reads in reads_by_law.items():
        target, *_, law_name = tree_path_from_qname(qname)
        errors += [
            f"The state law '{law_name}' from '{source_regime_name}' to '{target}' "
            f"reads 'next_{state}', but '{target}' does not carry '{state}' and no "
            f"draw of '{state}' is taken on that edge. Declare '{state}' on "
            f"'{target}', or make '{state}' a random state of '{source_regime_name}' "
            "whose law is declared once for every target."
            for state in state_names
            if f"next_{state}" in reads
            and state not in state_grids.get(target, {})
            and (target, state) not in source_draws
        ]
    if errors:
        raise ModelInitializationError(format_messages(tuple(errors)))


def _rouwenhorst_node_mismatch_error(
    *,
    phase_name: PhaseName,
    source: RegimeName,
    target: RegimeName,
    state_name: StateName,
    source_grid: Grid | AgeSpecializedGrid | None,
    target_grid: _ContinuousStochasticProcess,
) -> str | None:
    """Return an error if a carried Rouwenhorst state changes its nodes.

    This check uses the fixed solve supports. The solve checks the completed
    supports when either carried Rouwenhorst law needs runtime parameters.
    """
    if not (
        phase_name == "solution"
        and isinstance(target_grid, RouwenhorstAR1Process)
        and isinstance(source_grid, _ContinuousStochasticProcess)
        and target_grid.is_fully_specified
        and source_grid.is_fully_specified
    ):
        return None
    source_nodes = np.asarray(source_grid.get_gridpoints())
    target_nodes = np.asarray(target_grid.get_gridpoints())
    if source_nodes.shape == target_nodes.shape and np.array_equal(
        source_nodes, target_nodes
    ):
        return None
    return (
        f"{phase_name} phase: the Rouwenhorst process '{state_name}' is carried "
        f"from '{source}' to '{target}', but the two regimes place its nodes "
        f"differently ({source_nodes.tolist()} vs {target_nodes.tolist()}). A "
        "carried Rouwenhorst process requires identical solve nodes. Declare the same "
        "process in both regimes, or use a Tauchen-family process if the law changes."
    )


def _solve_laws_agree(
    *,
    specs: frozendict[RegimeName, PhasedRegimeSpec],
    source: RegimeName,
    target: RegimeName,
    state_name: StateName,
) -> bool:
    """Return whether source and target declare one solve law for a process."""
    target_law = specs[target].solution.grid_states.get(state_name)
    source_law = specs[source].solution.grid_states.get(state_name)
    return (
        isinstance(target_law, _ContinuousStochasticProcess)
        and isinstance(source_law, _ContinuousStochasticProcess)
        and target_law.has_same_law_as(source_law)
    )


def _runtime_param_entry_error(
    *,
    source_grid: Grid | AgeSpecializedGrid | None,
    target_solve_grid: Grid | AgeSpecializedGrid | None,
    phase_name: PhaseName,
    ages: TimeAxis,
    period: int,
    source: RegimeName,
    target: RegimeName,
    state_name: StateName,
    target_grid: _ContinuousStochasticProcess,
) -> str | None:
    """Return an error if an entered process needs runtime parameters.

    Entering a process means placing the next value on the target's support
    from inside the *source's* Bellman equation — as the process's unconditional
    weights without an entry law, and as a coordinate on its nodes with one.
    Entry is available for a law fixed at construction, whether through the
    process constructor or `fixed_params`.

    Args:
        source_grid: Source solve declaration on this axis, if present.
        target_solve_grid: Target solve declaration on this axis, if present.
        phase_name: Phase whose slices are being checked.
        ages: The AgeGrid for the model.
        period: Period of the source regime.
        source: Regime being left.
        target: Regime being entered.
        state_name: Name of the target's process state.
        target_grid: The target's grid for `state_name`.

    Returns:
        The error message, or `None` for a carried or fully fixed process.

    """
    if (
        isinstance(source_grid, _ContinuousStochasticProcess)
        and isinstance(target_solve_grid, _ContinuousStochasticProcess)
        and type(source_grid) is type(target_solve_grid)
        and source_grid.state_conditioned is None
        and target_solve_grid.state_conditioned is None
    ):
        return None
    runtime_params = target_grid.params_to_pass_at_runtime
    if not runtime_params:
        return None
    named = ", ".join(f"'{param}'" for param in sorted(runtime_params))
    return (
        f"{phase_name} phase, period {period} "
        f"(age {_display_age(ages=ages, period=period)}), source '{source}' -> "
        f"period {period + 1} (age {_display_age(ages=ages, period=period + 1)}), "
        f"target '{target}': the target declares "
        f"stochastic process '{state_name}', which the source does not carry, "
        f"so entering it means placing the next value on that process's own "
        f"support. That support has to be known when the model is built, but "
        f"'{state_name}' passes {named} at runtime. Fix "
        f"'{state_name}' at construction — in the process itself or through "
        f"`Model(fixed_params=...)` — declare it on '{source}', or remove the "
        f"edge '{source}' -> '{target}' at this age from `Model(edges=...)`."
    )


def _display_age(*, ages: TimeAxis, period: int) -> float:
    """Return period's age as a decimal float, never a raw `Fraction`."""
    return float(ages.exact_values[period])


def _has_valid_state_handoff(
    *,
    source_slice: RegimePhaseSpec,
    target: RegimeName,
    state_name: StateName,
) -> bool:
    """Return whether one target state obtains a valid next-period value.

    Every target state on a retained edge must be supplied by one of: a
    carried/shared state, a deterministic law, a stochastic law, or an explicit
    entry/reset law. A target-only state has no implicit initialization value.
    """
    if state_name in source_slice.grid_states:
        return True

    if any(
        state_name in kernel.outputs
        for kernel in source_slice.joint_transitions.get(
            target, frozendict({})
        ).values()
    ):
        return True

    law = source_slice.state_transitions.get(state_name)
    return law is not None and (not isinstance(law, Mapping) or target in law)


def _published_continuation_specs(
    *, canonical_regimes: frozendict[RegimeName, Regime]
) -> frozendict[RegimeName, ContinuationSpec]:
    """Return the continuation each regime publishes, keyed by regime name."""
    return frozendict(
        {
            name: regime.solution.continuation_spec
            for name, regime in canonical_regimes.items()
            if regime.solution.continuation_spec is not None
        }
    )


def _continuation_demands(
    *,
    user_regimes: frozendict[RegimeName, UserRegime],
    phase_reachability: PhaseReachability,
) -> tuple[tuple[RegimeName, RegimeName, ArtifactKey], ...]:
    """Return every `(source, target, key)` continuation demand in the model.

    One entry per key a continuation-based source's solver declares and per
    target that source can reach, so both the engine-side producer decision and
    the published-key check read the same enumeration.
    """
    return tuple(
        (source, target, key)
        for source in phase_reachability.regime_names_by_id
        for key in sorted(
            user_regimes[source].solver.required_continuation_keys,  # noqa: MOR006 - the sort key is the artifact key's identity
            key=lambda key: (key.type_id, key.schema_version),
        )
        for target in phase_reachability.union_targets(source=source)
    )


def _fail_if_a_continuation_demand_is_unmet(
    *,
    demands: tuple[tuple[RegimeName, RegimeName, ArtifactKey], ...],
    canonical_regimes: frozendict[RegimeName, Regime],
    user_regimes: frozendict[RegimeName, UserRegime],
) -> None:
    """Refuse a model whose continuation target cannot serve its parent.

    A parent reads its targets' continuations by versioned key, and a parent
    that declares what it asks of a payload also queries it, so three failures
    would otherwise surface inside the solve loop at the first rolled period:

    - the target publishes a different schema version, or none at all;
    - the target publishes a payload the querying parent cannot ask anything;
    - the target's reader answers less than the parent demands — a value-only
      payload where the parent inverts an Euler equation against a marginal.

    Both regimes and what is missing are named here instead, before anything
    compiles. A source demanding no capability reads the rolled artifact's own
    fields, so the engine keeps rolling any keyed payload for it.

    Every unmet demand is reported at once, so a model with several
    non-publishing targets is repaired in one pass rather than one error each.

    Raises:
        RegimeInitializationError: If a reachable target of a continuation-based
            regime publishes no continuation under the demanded key, publishes
            one that is not a continuation reader, or publishes one whose
            reader answers less than the source demands.

    """
    unmet: dict[tuple[RegimeName, ArtifactKey], list[str]] = {}
    for source, target, declared_key in demands:
        spec = canonical_regimes[target].solution.continuation_spec
        key = declared_key
        demanded = user_regimes[source].solver.required_continuation_capabilities
        if spec is None or spec.artifact_key != key:
            publishes = (
                "publishes no continuation"
                if spec is None
                else (
                    f"publishes '{spec.artifact_key.type_id}' version "
                    f"{spec.artifact_key.schema_version}"
                )
            )
            unmet.setdefault((source, key), []).append(f"'{target}' {publishes}")
            continue
        if demanded == ContinuationCapabilities():
            # A source that asks its target's payload nothing reads the rolled
            # artifact's own fields, so any keyed payload serves it.
            continue
        template = spec.template
        if not isinstance(template, ContinuationReader):
            unmet.setdefault((source, key), []).append(
                f"'{target}' publishes a continuation that is not a continuation reader"
            )
            continue
        missing = _missing_capabilities(
            demanded=demanded, offered=template.capabilities
        )
        source_regime = canonical_regimes[source]
        readers = source_regime.solution.continuation_reader_capabilities
        if readers is not None:
            reached_periods = tuple(
                step
                for step in source_regime.active_periods
                if step < source_regime.solution.reachability.n_steps - 1
                and target
                in source_regime.solution.reachability.targets(step=step, source=source)
            )
            installed_missing = tuple(
                sorted(
                    {
                        capability
                        for step in reached_periods
                        for capability in _missing_capabilities(
                            demanded=demanded,
                            offered=readers.get(step, {}).get(
                                target, template.capabilities
                            ),
                        )
                    }
                )
            )
            if reached_periods:
                missing = installed_missing
        if missing:
            unmet.setdefault((source, key), []).append(
                f"'{target}' publishes a continuation whose reader answers no "
                f"{', '.join(missing)}"
            )
    if not unmet:
        return
    complaints = "; ".join(
        f"Regime '{source}' requires continuation artifact '{key.type_id}' "
        f"version {key.schema_version} from every regime it transitions into, "
        f"but {', '.join(offenders)}"
        for (source, key), offenders in unmet.items()
    )
    msg = f"{complaints}."
    raise RegimeInitializationError(msg)


def _missing_capabilities(
    *,
    demanded: ContinuationCapabilities,
    offered: ContinuationCapabilities,
) -> tuple[str, ...]:
    """Name every capability a source demands and a reader does not answer."""
    missing: list[str] = []
    if demanded.value and not offered.value:
        missing.append("value")
    missing.extend(
        f"marginal in '{state}'"
        for state in sorted(demanded.marginal_states - offered.marginal_states)
    )
    if demanded.exact_candidate_identity and not offered.exact_candidate_identity:
        missing.append("candidate identity")
    if demanded.discontinuities and not offered.discontinuities:
        missing.append("discontinuity information")
    return tuple(missing)


@dataclass(frozen=True, kw_only=True)
class _SimulationBuild:
    """Actual forward phase beside the context its policy queries consume."""

    phase: SimulationPhase
    """Canonical forward programs and realized state laws."""

    context: SolverBuildContext
    """Actual simulate Q/F and helper closures, rather than solve surrogates."""


@dataclass(frozen=True)
class _ConstraintRoutingResult:
    """The retained route ledger and the constraints evaluated numerically."""

    plan: ConstraintPlan | None
    """Complete route ledger, or `None` when the solver declares no routes."""

    evaluated_names: tuple[FunctionName, ...]
    """Constraint names every applicable route evaluates."""


@dataclass(frozen=True)
class _CoreResult:
    """Result of core regime function processing for one phase."""

    functions: EconFunctionsMapping
    """User functions (utility, helpers) with params renamed to qnames."""

    constraints: ConstraintFunctionsMapping
    """Constraint callables retained in the numerical feasibility kernel."""

    constraint_functions: ConstraintFunctionsMapping
    """Every declared constraint callable, including compiled and proved ones."""

    processed_constraints: ProcessedConstraintsMapping
    """Every declared constraint in normalized form, for solver reasoning.

    Not a second source of truth: `constraint_functions` is built from this
    mapping at one site, so compiled structure and executable predicates cannot
    disagree about what was declared."""

    transitions: TransitionFunctionsMapping
    """Nested mapping of transition names to transition functions."""

    transition_plans: TargetTransitionPlans
    """Immutable mapping of target regime names to their transition laws."""

    next_regime_func: TransitionFunction | None
    """The coarse regime transition function; `None` for terminal regimes and
    for per-target regime transitions."""

    next_regime_cells: frozendict[RegimeName, EconFunction] | None
    """Per-target regime transition probability functions (params renamed),
    or `None` when the regime transition is coarse or absent."""

    koopmans_aggregator: EconFunction | None
    """The Bellman aggregator with params renamed to qnames; `None` in a
    terminal regime."""

    objective_aggregator: EconFunction | None
    """The aggregator the actions are chosen with, params renamed to qnames;
    `None` when the Bellman aggregator also chooses."""


@runtime_checkable
class _PeriodGroupKey(Protocol):
    """Callable mapping a period to the key its group was built under."""

    def __call__(self, *, period: int) -> Hashable:
        """Return the grouping key `period` was assigned."""


@dataclass(frozen=True, kw_only=True)
class _PreparedSolutionPhase:
    """Actual processed economics and typed inputs before any solver program."""

    action_partitions: int
    all_grids: frozendict[RegimeName, frozendict[StateOrActionName, Grid]]
    compute_intermediates: frozendict[
        int, Callable[..., frozendict[str, FloatND | frozendict[RegimeName, FloatND]]]
    ]
    compute_regime_transition_probs: RegimeTransitionFunction | None
    context: SolverBuildContext
    continuation_demanded: bool
    core: _CoreResult
    counts_raise_landings: bool
    decision_group_key: _PeriodGroupKey | None
    enable_jit: bool
    grid_schedule: AgeGridSchedule | None
    laws: RegimeLaws
    pareto_weights: ParetoWeights
    period_to_state_nodes: frozendict[int, frozendict[StateName, Float1D]] | None
    phase_reachability: PhaseReachability
    post_decision_bounds: tuple[PostDecisionBoundSpec, ...]
    query_model: ScalarEGMQueryModel | DCEGMQueryModel | NBEGMQueryModel | None
    query_Q_and_F_functions: frozendict[int, QAndFFunction]
    regime_name: RegimeName
    regimes_to_active_periods: frozendict[RegimeName, tuple[int, ...]]
    routing: _ConstraintRoutingResult
    sharded_state_names: frozenset[StateName]
    solver: Solver
    state_action_space: StateActionSpace
    submesh_device_ids: tuple[int, ...]
    user_regimes: frozendict[RegimeName, UserRegime]
    validation_regime_transition_probs: RegimeTransitionFunction | None
    variables: Variables
    zero_node: bool


@dataclass(frozen=True, kw_only=True)
class _SolutionBuild:
    """One regime's built solve phase beside what a later pass re-reads.

    The declaration pass needs the solver, the kernels it published and the
    context it built them under, all of which the phase itself flattens away.
    """

    phase: SolutionPhase
    """The regime's canonical solve phase."""

    solver: Solver
    """The regime's solver, which owns the continuation-read declaration hook."""

    kernels: SolutionKernels
    """The kernels the phase publishes, in the solver's own container."""

    context: SolverBuildContext
    """The context the kernels were built under; its continuation specs are empty."""


def _solver_with_query_authority(
    *,
    solver: Solver,
    query_model: ScalarEGMQueryModel | DCEGMQueryModel | NBEGMQueryModel,
) -> Solver:
    """Install the same canonical bound and private flags on the owning solver."""
    if isinstance(solver, _BoundNEGM):
        solver = dataclass_replace(
            solver,
            inner=dataclass_replace(
                solver.inner,
                post_decision_bound=query_model.authority.bound,
                _retain_nested_feasibility=True,
            ),
        )
    elif isinstance(solver, _BoundNNBEGM):
        solver = dataclass_replace(
            solver,
            inner=dataclass_replace(
                solver.inner, post_decision_bound=query_model.authority.bound
            ),
        )
    elif isinstance(solver, _BoundNBEGM):
        if not isinstance(query_model, NBEGMQueryModel):
            raise TypeError(
                "NB predicate capability requires its independent canonical model."
            )
        solver = dataclass_replace(
            solver,
            post_decision_bound=query_model.authority.bound,
            _evaluated_predicate_names=query_model.evaluated_predicate_names,
        )
    else:
        solver = dataclass_replace(
            cast("_BoundEGM | _BoundDCEGM | _BoundNBEGM", solver),
            post_decision_bound=query_model.authority.bound,
        )
    return solver


def _prepare_solution_phase(
    *,
    query_periods: tuple[int, ...] = (),
    current_iid_bindings: frozendict[ShockGroupName, ShockBinding] = frozendict({}),
    spec: PhasedRegimeSpec,
    regime_name: RegimeName,
    user_regimes: frozendict[RegimeName, UserRegime],
    phase_variations: tuple[str, ...],
    laws: RegimeLaws,
    declared_regime_transition: _PhaseRegimeTransition,
    phase_reachability: PhaseReachability,
    nested_transitions: _TransitionBundles,
    all_grids: frozendict[RegimeName, frozendict[StateOrActionName, Grid]],
    state_grids: frozendict[RegimeName, frozendict[StateName, Grid]],
    regime_params_template: RegimeParamsTemplate,
    edge_params_template: EdgeParamsTemplate,
    regime_to_flat_param_names: frozendict[RegimeName, frozenset[str]],
    regime_names_to_ids: RegimeNamesToIds,
    variables: Variables,
    regimes_to_active_periods: frozendict[RegimeName, tuple[int, ...]],
    regime_to_v_interpolation_info: frozendict[RegimeName, VInterpolationInfo],
    period_to_regime_v_interp: (
        frozendict[int, frozendict[RegimeName, VInterpolationInfo]] | None
    ) = None,
    grid_schedule: AgeGridSchedule | None = None,
    period_regimes: PeriodRegimes | None = None,
    state_action_space: StateActionSpace,
    submesh_device_ids: tuple[int, ...],
    axis_widths: frozendict[str, int],
    device_memory_bytes: int | None,
    sharded_state_names: frozenset[StateName],
    ages: TimeAxis,
    enable_jit: bool,
    arithmetic: Arithmetic,
    certainty_equivalent: CertaintyEquivalent | MemberCertaintyEquivalents | None,
    solver: Solver,
    continuation_demanded: bool,
    has_taste_shocks: bool,
    members: tuple[str, ...],
    pareto_weights: ParetoWeights,
    edge_reference_regimes: tuple[RegimeName, ...] = (),
    edge_target_regimes: tuple[RegimeName, ...] = (),
    invariant_bindings: tuple[StateName, ...] = (),
    action_partitions: int = 1,
    post_decision_order: tuple[StateName, ...] = (),
    post_decision_shocks: frozendict[StateName, _IIDProcess] = frozendict({}),
    gated_continuations: frozendict[RegimeName, GatedContinuationSchedule] = (
        frozendict({})
    ),
    post_decision_bounds: tuple[PostDecisionBoundSpec, ...] = (),
    scalar_query_models: frozendict[RegimeName, ScalarEGMQueryModel] | None = None,
    dcegm_query_models: frozendict[RegimeName, DCEGMQueryModel] | None = None,
    nbegm_query_models: frozendict[RegimeName, NBEGMQueryModel] | None = None,
) -> _PreparedSolutionPhase:
    """Prepare canonical economics and context without building CorePrograms."""
    query_model = (
        (scalar_query_models or {}).get(regime_name)
        or (dcegm_query_models or {}).get(regime_name)
        or (nbegm_query_models or {}).get(regime_name)
    )
    if current_iid_bindings:
        unsupported = [
            label
            for active, label in (
                (not isinstance(solver, GridSearch), "non-GridSearch solver"),
                (action_partitions > 1, "action partitions"),
                (
                    spec.solution.objective_aggregator is not None
                    or spec.simulation.objective_aggregator is not None,
                    "Decoupled decision",
                ),
                (bool(invariant_bindings), "invariant blocks"),
                (query_model is not None, "query reconstruction"),
                (
                    bool(gated_continuations)
                    or bool(laws[regime_name].gated_edges)
                    or any(
                        regime_name
                        in law.gated_edges.keys() | _edge_reference_regimes(law=law)
                        for law in laws.values()
                    ),
                    "gated value channel",
                ),
            )
            if active
        ]
        if unsupported:
            raise UnsupportedOperationError(
                f"Current IID in regime {regime_name!r} is not yet composed "
                f"with {', '.join(unsupported)}."
            )
    return _prepare_numerical_solution_phase(
        query_periods=query_periods,
        current_iid_bindings=current_iid_bindings,
        spec=spec,
        regime_name=regime_name,
        user_regimes=user_regimes,
        phase_variations=phase_variations,
        laws=laws,
        declared_regime_transition=declared_regime_transition,
        phase_reachability=phase_reachability,
        nested_transitions=nested_transitions,
        all_grids=all_grids,
        state_grids=state_grids,
        regime_params_template=regime_params_template,
        edge_params_template=edge_params_template,
        regime_to_flat_param_names=regime_to_flat_param_names,
        regime_names_to_ids=regime_names_to_ids,
        variables=variables,
        regimes_to_active_periods=regimes_to_active_periods,
        regime_to_v_interpolation_info=regime_to_v_interpolation_info,
        period_to_regime_v_interp=period_to_regime_v_interp,
        grid_schedule=grid_schedule,
        period_regimes=period_regimes,
        state_action_space=state_action_space,
        submesh_device_ids=submesh_device_ids,
        axis_widths=axis_widths,
        device_memory_bytes=device_memory_bytes,
        sharded_state_names=sharded_state_names,
        ages=ages,
        enable_jit=enable_jit,
        arithmetic=arithmetic,
        certainty_equivalent=certainty_equivalent,
        solver=solver,
        continuation_demanded=continuation_demanded,
        has_taste_shocks=has_taste_shocks,
        members=members,
        pareto_weights=pareto_weights,
        edge_reference_regimes=edge_reference_regimes,
        edge_target_regimes=edge_target_regimes,
        invariant_bindings=invariant_bindings,
        action_partitions=action_partitions,
        post_decision_order=post_decision_order,
        post_decision_shocks=post_decision_shocks,
        gated_continuations=gated_continuations,
        post_decision_bounds=post_decision_bounds,
        scalar_query_models=scalar_query_models,
        dcegm_query_models=dcegm_query_models,
        nbegm_query_models=nbegm_query_models,
    )


def _prepare_numerical_solution_phase(
    *,
    query_periods: tuple[int, ...] = (),
    current_iid_bindings: frozendict[ShockGroupName, ShockBinding] = frozendict({}),
    spec: PhasedRegimeSpec,
    regime_name: RegimeName,
    user_regimes: frozendict[RegimeName, UserRegime],
    phase_variations: tuple[str, ...],
    laws: RegimeLaws,
    declared_regime_transition: _PhaseRegimeTransition,
    phase_reachability: PhaseReachability,
    nested_transitions: _TransitionBundles,
    all_grids: frozendict[RegimeName, frozendict[StateOrActionName, Grid]],
    state_grids: frozendict[RegimeName, frozendict[StateName, Grid]],
    regime_params_template: RegimeParamsTemplate,
    edge_params_template: EdgeParamsTemplate,
    regime_to_flat_param_names: frozendict[RegimeName, frozenset[str]],
    regime_names_to_ids: RegimeNamesToIds,
    variables: Variables,
    regimes_to_active_periods: frozendict[RegimeName, tuple[int, ...]],
    regime_to_v_interpolation_info: frozendict[RegimeName, VInterpolationInfo],
    period_to_regime_v_interp: (
        frozendict[int, frozendict[RegimeName, VInterpolationInfo]] | None
    ) = None,
    grid_schedule: AgeGridSchedule | None = None,
    period_regimes: PeriodRegimes | None = None,
    state_action_space: StateActionSpace,
    submesh_device_ids: tuple[int, ...],
    axis_widths: frozendict[str, int],
    device_memory_bytes: int | None,
    sharded_state_names: frozenset[StateName],
    ages: TimeAxis,
    enable_jit: bool,
    arithmetic: Arithmetic,
    certainty_equivalent: CertaintyEquivalent | MemberCertaintyEquivalents | None,
    solver: Solver,
    continuation_demanded: bool,
    has_taste_shocks: bool,
    members: tuple[str, ...],
    pareto_weights: ParetoWeights,
    edge_reference_regimes: tuple[RegimeName, ...] = (),
    edge_target_regimes: tuple[RegimeName, ...] = (),
    invariant_bindings: tuple[StateName, ...] = (),
    action_partitions: int = 1,
    post_decision_order: tuple[StateName, ...] = (),
    post_decision_shocks: frozendict[StateName, _IIDProcess] = frozendict({}),
    gated_continuations: frozendict[RegimeName, GatedContinuationSchedule] = (
        frozendict({})
    ),
    post_decision_bounds: tuple[PostDecisionBoundSpec, ...] = (),
    scalar_query_models: frozendict[RegimeName, ScalarEGMQueryModel] | None = None,
    dcegm_query_models: frozendict[RegimeName, DCEGMQueryModel] | None = None,
    nbegm_query_models: frozendict[RegimeName, NBEGMQueryModel] | None = None,
) -> _PreparedSolutionPhase:
    """Prepare canonical economics and context without building CorePrograms."""
    query_model = (
        (scalar_query_models or {}).get(regime_name)
        or (dcegm_query_models or {}).get(regime_name)
        or (nbegm_query_models or {}).get(regime_name)
    )
    if current_iid_bindings:
        unsupported = [
            label
            for active, label in (
                (action_partitions > 1, "action partitions"),
                (
                    spec.solution.objective_aggregator is not None
                    or spec.simulation.objective_aggregator is not None,
                    "Decoupled decision",
                ),
                (bool(invariant_bindings), "invariant blocks"),
                (
                    (
                        any(bound.kind == "dag" for bound in post_decision_bounds)
                        and not isinstance(solver, GridSearch)
                    )
                    or query_model is not None,
                    "callable bound or query reconstruction",
                ),
                (
                    bool(gated_continuations)
                    or bool(laws[regime_name].gated_edges)
                    or any(
                        regime_name
                        in law.gated_edges.keys() | _edge_reference_regimes(law=law)
                        for law in laws.values()
                    ),
                    "gated value channel",
                ),
            )
            if active
        ]
        if unsupported:
            raise UnsupportedOperationError(
                f"Current IID in regime {regime_name!r} is not yet composed "
                f"with {', '.join(unsupported)}."
            )
    if query_model is not None:
        solver = _solver_with_query_authority(solver=solver, query_model=query_model)
        post_decision_bounds = (query_model.authority.bound,)
    flat_param_names = regime_to_flat_param_names[regime_name]

    routing_functions, routing_constraints = _canonical_constraint_routing_inputs(
        query_model=query_model,
        functions=spec.solution.functions,
        constraints=spec.solution.constraints,
        active_periods=regimes_to_active_periods[regime_name],
    )

    routing = _route_constraints(
        constraint_order=user_regimes[regime_name].constraint_order,
        constraints=routing_constraints,
        solver=solver,
        regime_name=regime_name,
        phase="solve",
        functions=routing_functions,
        variables=variables,
        flat_param_names=flat_param_names,
        active_periods=regimes_to_active_periods[regime_name],
        grids=all_grids[regime_name],
    )

    core = _process_regime_core(
        members=user_regimes[regime_name].members,
        # The solve phase carries no simulation-only state.
        carried_order=frozendict(),
        source_regime_name=regime_name,
        scalar_query_model=query_model,
        koopmans_aggregator=spec.solution.koopmans_aggregator,
        objective_aggregator=spec.solution.objective_aggregator,
        functions=spec.solution.functions,
        constraints=spec.solution.constraints,
        evaluated_constraint_names=routing.evaluated_names,
        state_transitions=spec.solution.state_transitions,
        markov_draw_laws=spec.solution.markov_draw_laws,
        joint_transitions=spec.solution.joint_transitions,
        nested_transitions=nested_transitions,
        all_grids=all_grids,
        state_grids=state_grids,
        state_order_by_regime=frozendict(
            {
                name: info.state_names
                for name, info in regime_to_v_interpolation_info.items()
            }
        ),
        regime_params_template=regime_params_template,
        edge_params_template=edge_params_template,
        variables=variables,
        post_decision_order=post_decision_order,
        post_decision_shocks=post_decision_shocks,
        phase_reachability=phase_reachability,
        # `source_regime_name` is already passed above; only `phase_name` is new.
        phase_name="solution",
    )

    # Fixed, distributed states are co-mapped with the continuation V so the solve
    # kernel reads only its device-local slice (no all-gather). Terminal regimes have
    # no continuation, so the set is empty there.
    co_map_state_names: tuple[StateName, ...] = ()
    counts_raise_landings = _counts_raise_landings(
        gated_continuations=gated_continuations
    )

    period_to_state_nodes = _period_to_state_nodes(
        regime_name=regime_name,
        grid_schedule=grid_schedule,
        active_periods=regimes_to_active_periods[regime_name],
    )
    # Set by whichever branch below builds the decision kernels, to the key
    # their periods were grouped by; `None` where one closure serves every period.
    decision_group_key: _PeriodGroupKey | None = None
    query_Q_and_F_functions: frozendict[int, QAndFFunction] = frozendict({})
    zero_node = _is_zero_node_regime(
        law=laws[regime_name],
        regime_name=regime_name,
        regimes_to_active_periods=regimes_to_active_periods,
    )
    if zero_node:
        # A nonterminal regime no required problem solves runs nothing, so it
        # gets no transition program, kernel or diagnostic.
        compute_regime_transition_probs = None
        validation_regime_transition_probs = None
        Q_and_F_functions = frozendict({})
        compute_intermediates = frozendict({})
    elif laws[regime_name].terminal:
        compute_regime_transition_probs = None
        validation_regime_transition_probs = None
        # The terminal kernel builds one `U^κ`-and-`F` per member and stacks
        # the utilities on a trailing member axis.
        Q_and_F_functions = frozendict(
            dict.fromkeys(
                range(step_count(ages)),
                get_Q_and_F_terminal_collective(
                    bound_specs=tuple(
                        bound for bound in post_decision_bounds if bound.kind == "dag"
                    ),
                    flat_param_names=flat_param_names,
                    action_names=state_action_space.action_names,
                    functions=core.functions,
                    constraints=core.constraints,
                    constraint_order=routing.evaluated_names,
                    members=members,
                ),
            )
        )
        compute_intermediates = frozendict({})
    else:
        compute_regime_transition_probs = build_regime_transition_probs_functions(
            functions=core.functions,
            compute_regime_transition_probs=core.next_regime_func,
            grid_order=(),
            regime_names_to_ids=regime_names_to_ids,
            flat_param_names=flat_param_names,
            is_stochastic=spec.solution.stochastic_regime_transition,
            enable_jit=enable_jit,
            shape="grid",
            next_regime_cells=(
                core.next_regime_cells
                if core.next_regime_func is not None
                or core.next_regime_cells is not None
                else frozendict({})
            ),
        )
        validation_regime_transition_probs = _build_validation_regime_transition_probs(
            declared_regime_transition=declared_regime_transition,
            compute_regime_transition_probs=compute_regime_transition_probs,
            functions=core.functions,
            edge_params_template=edge_params_template,
            regime_names_to_ids=regime_names_to_ids,
            flat_param_names=flat_param_names,
            enable_jit=enable_jit,
        )
        co_map_state_names = _co_map_state_names(
            state_names=state_action_space.state_names,
            sharded_state_names=sharded_state_names,
            transitions=core.transitions,
            grids=all_grids[regime_name],
        )
        if current_iid_bindings and co_map_state_names:
            raise UnsupportedOperationError(
                f"Current IID in regime {regime_name!r} is not yet composed "
                "with co-map."
            )
        decision_Q_and_F = functools.partial(
            _build_Q_and_F_per_period,
            constraint_order=routing.evaluated_names,
            phase_name="solution",
            bound_specs=tuple(
                bound for bound in post_decision_bounds if bound.kind == "dag"
            ),
            active_periods=regimes_to_active_periods[regime_name],
            phase_reachability=phase_reachability,
            source_regime_name=regime_name,
            functions=core.functions,
            constraints=core.constraints,
            transitions=core.transitions,
            transition_plans=core.transition_plans,
            compute_regime_transition_probs=compute_regime_transition_probs,
            regime_to_v_interpolation_info=regime_to_v_interpolation_info,
            flat_param_names=flat_param_names,
            action_names=state_action_space.action_names,
            period_to_regime_v_interp=period_to_regime_v_interp,
            # A blocked program reads every continuation carrying a bound state
            # through that code's block, which has the state's axis removed.
            co_map_state_names=(*co_map_state_names, *invariant_bindings),
            koopmans_aggregator=cast("EconFunction", core.koopmans_aggregator),
            objective_aggregator=core.objective_aggregator,
            certainty_equivalent=certainty_equivalent,
            arithmetic=arithmetic,
            members=members,
            grid_schedule=grid_schedule,
            gated_continuations=gated_continuations,
            count_raise_landings=counts_raise_landings,
            lottery_contraction_source=_lottery_contraction_source(
                solver=solver,
                state_grids=state_grids[regime_name],
                action_names=state_action_space.action_names,
                counts_raise_landings=counts_raise_landings,
                current_values_on_nodes=True,
                current_shock_names=_current_shock_names(
                    current_iid_bindings=current_iid_bindings,
                    has_composition_action=any(
                        (
                            user_regimes
                            if period_regimes is None
                            else period_regimes.by_period.get(step, user_regimes)
                        )[regime_name].composition_action
                        is not None
                        for step in regimes_to_active_periods[regime_name]
                    ),
                ),
            ),
        )
        grouped_Q_and_F = decision_Q_and_F()
        Q_and_F_functions = grouped_Q_and_F.by_period
        # Queries receive parent coordinates outside the source's own preflight.
        # Their counters must not change the ordinary solver's Q/F contract.
        # A query evaluates the regime at projected states, which for a process
        # may lie off its nodes, so a process draw reading its own current value
        # stays enumerated there.
        solve_source = decision_Q_and_F.keywords["lottery_contraction_source"]
        # A query evaluates the whole grid and reads every continuation whole, so
        # it takes no co-mapped state; publication keeps each device's slice.
        query_periods = _query_periods_without_co_map(
            query_periods=query_periods,
            co_map_state_names=co_map_state_names,
            regime_name=regime_name,
            active_periods=regimes_to_active_periods[regime_name],
            user_regimes=user_regimes,
            period_regimes=period_regimes,
        )
        query_Q_and_F_functions = (
            decision_Q_and_F(
                active_periods=query_periods,
                count_raise_landings=True,
                lottery_contraction_source=(
                    dataclass_replace(
                        solve_source,
                        current_values_on_nodes=False,
                        prepared_by_caller=True,
                        current_shock_names=_current_shock_names(
                            current_iid_bindings=current_iid_bindings
                        ),
                    )
                    if solve_source is not None
                    else solve_source
                ),
                co_map_state_names=invariant_bindings,
            ).by_period
            if query_periods
            else frozendict({})
        )
        decision_group_key = grouped_Q_and_F.group_key
        # The diagnostics recompute the solve's kernels on the same period
        # grids, handed the full value arrays: nothing is co-mapped, contracted
        # ahead of the call or counted.
        compute_intermediates = _build_compute_intermediates_per_period(
            Q_and_F_functions=decision_Q_and_F(
                co_map_state_names=(),
                count_raise_landings=False,
                lottery_contraction_source=None,
            ).by_period,
            state_action_space=state_action_space,
            enable_jit=enable_jit,
        )

    # Dispatch the per-period kernel build polymorphically on the regime's
    # solver: `validate` rejects out-of-scope configurations at build time,
    # then `build_period_kernels` returns one uniform period adapter per period
    # plus the regime's continuation template. `GridSearch` wraps the
    # max-Q-over-a grid search; `DCEGM` wraps the EGM step.
    context = SolverBuildContext(
        regime_names_by_id=tuple(
            by_position(
                items=regime_names_to_ids, position=regime_names_to_ids.__getitem__
            )
        ),
        current_iid_plans=frozendict(
            {
                step: CurrentIIDPlan.create(
                    group_order=user_regimes[regime_name].shocks,
                    bindings=current_iid_bindings,
                    age=ages.exact_values[step],
                    coordinate_kind=coordinate_kind(ages),
                )
                for step in Q_and_F_functions
            }
        )
        if current_iid_bindings
        else frozendict({}),
        regime_name=regime_name,
        scalar_query_models=scalar_query_models,
        dcegm_query_models=dcegm_query_models,
        nbegm_query_models=nbegm_query_models,
        ages=ages,
        user_regimes=user_regimes,
        laws=laws,
        solve_functions=spec.solution.functions,
        phase_variation_paths=phase_variations,
        state_action_space=state_action_space,
        solution_reachability=phase_reachability,
        Q_and_F_functions=Q_and_F_functions,
        grids=all_grids[regime_name],
        submesh_device_ids=submesh_device_ids,
        sharded_state_names=sharded_state_names,
        action_partitions=action_partitions,
        axis_widths=axis_widths,
        device_memory_bytes=device_memory_bytes,
        period_to_state_nodes=period_to_state_nodes,
        functions=core.functions,
        koopmans_aggregator=core.koopmans_aggregator,
        constraints=core.constraints,
        constraint_functions=core.constraint_functions,
        processed_constraints=core.processed_constraints,
        constraint_plan=routing.plan,
        transitions=core.transitions,
        transition_plans=core.transition_plans,
        compute_regime_transition_probs=compute_regime_transition_probs,
        regime_to_v_interpolation_info=regime_to_v_interpolation_info,
        period_to_regime_v_interp=period_to_regime_v_interp,
        period_to_regime_grid_signature=_period_to_regime_grid_signature(
            grid_schedule=grid_schedule, period_regimes=period_regimes
        ),
        period_to_user_regimes=(
            None if period_regimes is None else period_regimes.by_period
        ),
        regimes_to_active_periods=regimes_to_active_periods,
        flat_param_names=flat_param_names,
        regime_to_flat_param_names=regime_to_flat_param_names,
        enable_jit=enable_jit,
        has_taste_shocks=has_taste_shocks,
        certainty_equivalent=certainty_equivalent,
        co_map_state_names=co_map_state_names,
        invariant_bindings=invariant_bindings,
        members=members,
        pareto_weights=pareto_weights,
        edge_reference_regimes=edge_reference_regimes,
        edge_target_regimes=edge_target_regimes,
    )
    _fail_if_solver_cannot_consume_transition_local_lotteries(
        target_order=phase_reachability.regime_names_by_id,
        solver=solver,
        regime_name=regime_name,
        transition_plans=core.transition_plans,
    )
    return _PreparedSolutionPhase(
        action_partitions=action_partitions,
        all_grids=all_grids,
        compute_intermediates=compute_intermediates,
        compute_regime_transition_probs=compute_regime_transition_probs,
        context=context,
        continuation_demanded=continuation_demanded,
        core=core,
        counts_raise_landings=counts_raise_landings,
        decision_group_key=decision_group_key,
        enable_jit=enable_jit,
        grid_schedule=grid_schedule,
        laws=laws,
        pareto_weights=pareto_weights,
        period_to_state_nodes=period_to_state_nodes,
        phase_reachability=phase_reachability,
        post_decision_bounds=post_decision_bounds,
        query_model=query_model,
        query_Q_and_F_functions=query_Q_and_F_functions,
        regime_name=regime_name,
        regimes_to_active_periods=regimes_to_active_periods,
        routing=routing,
        sharded_state_names=sharded_state_names,
        solver=solver,
        state_action_space=state_action_space,
        submesh_device_ids=submesh_device_ids,
        user_regimes=user_regimes,
        validation_regime_transition_probs=validation_regime_transition_probs,
        variables=variables,
        zero_node=zero_node,
    )


def _prepare_child_carry_publication(
    *,
    prepared: _PreparedSolutionPhase,
    solver_produces_carry: bool,
) -> tuple[EGMCarryProducer | None, EGMCarry | None, tuple[StateName, ...]]:
    """Prepare the genuine existing terminal publisher from canonical economics."""
    # The carry's Euler axis is the state its EGM sources solve over, by name.
    source_euler_state_names = {
        _get_source_euler_state_name(user_regime=prepared.user_regimes[source])
        for source, target, key in _continuation_demands(
            user_regimes=prepared.user_regimes,
            phase_reachability=prepared.phase_reachability,
        )
        if target == prepared.regime_name and key == EGM_CONTINUATION
    } - {None}
    (euler_state_name,) = (
        source_euler_state_names if len(source_euler_state_names) == 1 else (None,)
    )
    return _build_egm_child_carry_producer(
        user_regime=prepared.user_regimes[prepared.regime_name],
        euler_state_name=euler_state_name,
        law=prepared.laws[prepared.regime_name],
        functions=prepared.core.functions,
        variables=prepared.variables,
        grids=prepared.all_grids[prepared.regime_name],
        sharded_state_names=prepared.sharded_state_names,
        continuation_demanded=prepared.continuation_demanded,
        solver_produces_carry=solver_produces_carry,
        enable_jit=prepared.enable_jit,
        devices=placed_devices_for_ids(submesh_device_ids=prepared.submesh_device_ids),
    )


def _finish_solution_phase(
    *,
    prepared: _PreparedSolutionPhase,
) -> _SolutionBuild:
    """Assemble the actual prepared economics and one genuine solver result."""
    action_partitions = prepared.action_partitions
    all_grids = prepared.all_grids
    compute_intermediates = prepared.compute_intermediates
    compute_regime_transition_probs = prepared.compute_regime_transition_probs
    context = prepared.context
    core = prepared.core
    counts_raise_landings = prepared.counts_raise_landings
    decision_group_key = prepared.decision_group_key
    grid_schedule = prepared.grid_schedule
    laws = prepared.laws
    pareto_weights = prepared.pareto_weights
    period_to_state_nodes = prepared.period_to_state_nodes
    phase_reachability = prepared.phase_reachability
    post_decision_bounds = prepared.post_decision_bounds
    query_model = prepared.query_model
    regime_name = prepared.regime_name
    regimes_to_active_periods = prepared.regimes_to_active_periods
    routing = prepared.routing
    sharded_state_names = prepared.sharded_state_names
    solver = prepared.solver
    state_action_space = prepared.state_action_space
    submesh_device_ids = prepared.submesh_device_ids
    validation_regime_transition_probs = prepared.validation_regime_transition_probs
    variables = prepared.variables
    zero_node = prepared.zero_node
    if zero_node:
        # No required problem solves this regime, so its solver builds nothing
        # and simulation never enters it.
        solver_kernels = SolutionKernels(
            period_kernels=frozendict({}),
            replay_route=DeclaredReplay.GRID_RECOMPUTATION,
        )
    else:
        solver.validate_build(context=context)
        solver_kernels = solver.build_period_kernels(context=context)
    fail_if_replay_is_undeclared(
        solver=solver,
        replay_route=solver_kernels.replay_route,
        regime_name=regime_name,
    )
    # A declared recomputation or refusal is an engine route, not a plugin one.
    external_replay_route = (
        None
        if isinstance(solver_kernels.replay_route, DeclaredReplay)
        else solver_kernels.replay_route
    )

    # The terminal continuation publisher is a cross-solver concern, not the
    # grid search's: a terminal regime a DC-EGM regime transitions into must
    # publish a closed-form carry so that parent can interpolate its value
    # and marginal utility. Build the producer engine-side and compose it as an
    # output decorator around each period adapter, so the solver stays unaware
    # of the continuation it is being asked to emit.
    egm_carry_producer, egm_carry_template, carry_row_state_names = (
        _prepare_child_carry_publication(
            prepared=prepared,
            solver_produces_carry=solver_kernels.continuation_spec is not None,
        )
    )
    period_kernels = frozendict(solver_kernels.period_kernels)
    continuation_spec = solver_kernels.continuation_spec
    if egm_carry_producer is not None:
        # The parent shares the target's one member and reads that member's value.
        user_regime = prepared.user_regimes[prepared.regime_name]
        member_index = landing_member_index(
            members=user_regime.members, role=user_regime.members[0]
        )
        period_kernels = frozendict(
            {
                period: _TerminalCarryPeriodKernel(
                    base=kernel,
                    carry_producer=egm_carry_producer,
                    regime_name=regime_name,
                    member_index=member_index,
                    row_state_names=carry_row_state_names,
                )
                for period, kernel in period_kernels.items()
            }
        )
        assert egm_carry_template is not None  # noqa: S101
        continuation_spec = EGMContinuationSpec(
            template=egm_carry_template,
            layout=solver.egm_continuation_layout,
        ).without_data()

    _fail_if_template_is_misplaced(
        regime_name=regime_name,
        template=None if continuation_spec is None else continuation_spec.template,
        expected_device_ids=submesh_device_ids,
    )

    # The published function set is consumed unresolved by feasibility checks and
    # additional-target computation, so resolve any `PeriodizedEconFunction` to its
    # representative-period concrete function here (the per-period Q_and_F build
    # keeps resolving `core.functions` per period).
    solution_active_periods = regimes_to_active_periods[regime_name]
    published_solution_functions = (
        cast(
            "EconFunctionsMapping",
            resolve_periodized_nodes(
                mapping=core.functions, period=solution_active_periods[0]
            ),
        )
        if solution_active_periods
        else core.functions
    )

    period_state_axes = _build_period_state_axes(
        regime_name=regime_name,
        grid_schedule=grid_schedule,
        active_periods=regimes_to_active_periods[regime_name],
    )
    _fail_if_phase_state_nodes_disagree(
        regime_name=regime_name,
        solve_nodes=period_to_state_nodes,
        simulate_axes=period_state_axes,
    )

    capabilities = solver_kernels.continuation_reader_capabilities
    phase = SolutionPhase(
        constraint_order=routing.evaluated_names,
        current_iid_plans=context.current_iid_plans,
        continuation_reader_capabilities=(
            None
            if capabilities is None
            else frozendict(
                {step: frozendict(targets) for step, targets in capabilities.items()}
            )
        ),
        _variables=variables,
        query_authority=None if query_model is None else query_model.authority,
        query_constraint_functions=(
            core.constraint_functions
            if isinstance(query_model, DCEGMQueryModel | NBEGMQueryModel)
            else None
        ),
        query_input_authorities=(
            None
            if solver_kernels.query_input_authorities is None
            else frozendict(solver_kernels.query_input_authorities)
        ),
        grids=all_grids[regime_name],
        functions=published_solution_functions,
        # Age-specialized functions are left unresolved here, so the simulation
        # continuation can resolve each at the age of the period it prices.
        _continuation_functions=core.functions,
        constraints=core.constraints,
        post_decision_bounds=post_decision_bounds,
        feasibility_pools_by_period=cast(
            "FeasibilityPoolsByPeriod",
            resolve_periodized_pools_by_period(
                functions=core.functions,
                constraints=core.constraints,
                periods=tuple(solution_active_periods),
            ),
        ),
        has_compiled_constraint_boundaries=(
            routing.plan is not None and bool(routing.plan.compiled_boundaries)
        ),
        transitions=core.transitions,
        transition_plans=core.transition_plans,
        reachability=phase_reachability,
        compute_regime_transition_probs=compute_regime_transition_probs,
        period_kernels=period_kernels,
        period_signatures=_build_period_signatures(
            active_periods=solution_active_periods,
            decision_group_key=decision_group_key,
            law=laws[regime_name],
            grid_schedule=grid_schedule,
        ),
        solver_period_group_keys=frozendict(solver_kernels.period_group_keys),
        validation_regime_transition_probs=validation_regime_transition_probs,
        compute_intermediates=compute_intermediates,
        continuation_spec=continuation_spec,
        external_replay_route=external_replay_route,
        replay_unsupported=solver_kernels.replay_route is DeclaredReplay.UNSUPPORTED,
        artifact_authorities=frozendict(solver_kernels.artifact_authorities),
        param_checks=solver_kernels.param_checks,
        pareto_weights=pareto_weights,
        submesh_device_ids=submesh_device_ids,
        sharded_state_names=sharded_state_names,
        action_partitions=action_partitions,
        _base_state_action_space=state_action_space,
        period_state_axes=period_state_axes,
        counts_raise_landings=counts_raise_landings,
    )
    return _SolutionBuild(
        phase=phase,
        solver=solver,
        # The kernels as the phase publishes them, so a declaration written back
        # from the hook is the mapping backward induction actually calls — the
        # engine-produced terminal carry decoration included.
        kernels=dataclass_replace(
            solver_kernels,
            period_kernels=period_kernels,
            continuation_spec=continuation_spec,
        ),
        context=(
            dataclass_replace(
                context,
                Q_and_F_functions=frozendict(
                    {**context.Q_and_F_functions, **prepared.query_Q_and_F_functions}
                ),
            )
            if prepared.query_Q_and_F_functions
            else context
        ),
    )


def _simulated_periods(
    *,
    phase_reachability: PhaseReachability,
    regimes_to_active_periods: frozendict[RegimeName, tuple[int, ...]],
) -> frozendict[RegimeName, tuple[int, ...]]:
    """Per regime, the active periods at which the simulate graph holds it."""
    return frozendict(
        {
            name: tuple(
                period
                for period in periods
                if name in phase_reachability.active_regimes_by_period[period]
            )
            for name, periods in regimes_to_active_periods.items()
        }
    )


def _is_zero_node_regime(
    *,
    law: RegimeLaw,
    regime_name: RegimeName,
    regimes_to_active_periods: frozendict[RegimeName, tuple[int, ...]],
) -> bool:
    """Whether `regime_name` is nonterminal and no required problem solves it."""
    return not law.terminal and not regimes_to_active_periods[regime_name]


def _build_period_signatures(
    *,
    active_periods: tuple[int, ...],
    decision_group_key: _PeriodGroupKey | None,
    law: RegimeLaw,
    grid_schedule: AgeGridSchedule | None,
) -> frozendict[int, Hashable]:
    """Record the signature the engine's per-period groupings assigned each period.

    One `(name, value)` component per engine-side grouping:

    - `"decision"` — the `Q_and_F` grouping, or `None` where a terminal regime's
      kernel is one period-invariant closure;
    - `"gated-edges"` — the gated-edge grouping the decision kernel's fold comes
      from, or `None` for a regime declaring no gated edge.

    Neither component is coarser than the grouping it stands for, so two periods
    carrying equal signatures were put in one group by both of them. A solver's
    own per-period grouping inside `build_period_kernels`
    (`_lcm.solution.periodization.solver_period_group_key`) is a separate
    component of a compiled program's identity and is not represented here: a
    consumer keying an executable on this signature carries that one alongside.

    A gated component says nothing about which regimes are active. Where a
    declared target is active at one period's landing period and not at
    another's, the two gated components can coincide, and the split is then
    carried by the target tuple inside the decision component.

    Args:
        active_periods: The regime's active periods.
        decision_group_key: The per-period key the regime's Q-and-F closures were
            grouped by, or `None` where they are period-invariant.
        law: The regime's law, read for its gated edges.
        grid_schedule: Age-specialized grid schedule, or `None`.

    Returns:
        Immutable mapping of period to its hashable signature.

    """
    signatures: dict[int, Hashable] = {}
    for period in active_periods:
        signature = (
            "period-signature",
            1,
            (
                "decision",
                None
                if decision_group_key is None
                else decision_group_key(period=period),
            ),
            (
                "gated-edges",
                _gated_edge_group_components(
                    law=law, grid_schedule=grid_schedule, period=period
                ),
            ),
        )
        # Every component is hashable by construction; raise here rather than at
        # the first compilation keyed on the signature if a new one is not.
        hash(signature)
        signatures[period] = signature
    return frozendict(signatures)


def _gated_edge_group_components(
    *, law: RegimeLaw, grid_schedule: AgeGridSchedule | None, period: int
) -> Hashable:
    """Fingerprint both objects the gated-edge grouping compiles for one period.

    Each is keyed by the period the edge folds at, which for a source period is
    the period it LANDS in, `period + 1`:

    - the fold, which the source's own decision kernel reads;
    - the gate evaluator, which `route_gated_edges` re-evaluates the predicate
      with during simulation.

    The evaluator half is fingerprinted here because one grouping produces both,
    so a period pair this component merges is a pair that shares each object.
    The read set passed for either is the edge's declared leg fallbacks, a
    superset of the regimes the compiled objects interpolate, which
    keeps the component at least as fine as the grouping it stands for.

    Args:
        law: The regime's law, read for its gated edges.
        grid_schedule: Age-specialized grid schedule, or `None`.
        period: The source regime's period.

    Returns:
        Set of per-target fold and gate-evaluator fingerprints, or `None` for a
        regime declaring no gated edge.

    """
    if not law.gated_edges:
        return None
    landing_period = period + 1
    components: list[Hashable] = []
    for target in law.gated_edges:
        read_regimes = _edge_reference_regimes(law=law, targets=(target,))
        components.append(
            (
                target,
                _edge_grid_group_key(
                    period=landing_period,
                    grid_schedule=grid_schedule,
                    read_regimes=read_regimes,
                ),
                _edge_grid_group_key(
                    period=landing_period,
                    grid_schedule=grid_schedule,
                    read_regimes=read_regimes | {target},
                ),
            )
        )
    return frozenset(components)


def _filter_kwargs_for_func[T](
    *, func: EGMCarryProducer, kwargs: frozendict[ReferenceName, T]
) -> frozendict[ReferenceName, T]:
    """Filter kwargs to only those accepted by func's signature."""
    try:
        sig = inspect.signature(func)
    except ValueError, TypeError:
        return kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return frozendict({k: v for k, v in kwargs.items() if k in params})


@dataclass(frozen=True, kw_only=True)
class _TerminalCarryPeriodKernel:
    """Engine-owned output decorator publishing a terminal regime's carry.

    Wraps a grid-search period adapter so that, after the base kernel computes
    the value-function array, the regime's closed-form carry producer turns that
    array into the continuation a DC-EGM parent interpolates. Publishing a carry
    is a cross-solver concern, so the wrapped solver stays unaware of it.

    `core_programs` delegates the base adapter's sole native graph: the carry
    producer is a separately built (and jitted) closure invoked inline, not part
    of the AOT-compiled core, so every execution mode resolves exactly the base
    GridSearch program.
    """

    base: PeriodKernel
    """The wrapped grid-search period adapter."""

    carry_producer: EGMCarryProducer
    """Closed-form producer mapping the value array to the regime's carry."""

    regime_name: RegimeName
    """Name of the terminal regime whose flat params the producer reads."""

    member_index: int
    """Index of the regime's one member on its value's trailing member axis."""

    row_state_names: tuple[StateName, ...]
    """State names of the carry's leading axes, in order; the Euler state trails."""

    def core_programs(self) -> CorePrograms:
        """Delegate the wrapped GridSearch kernel's exact native program graph."""
        if not isinstance(self.base, CoreProgramGraphAware):
            msg = "A terminal-carry decorator requires a native core-program graph."
            raise TypeError(msg)
        return self.base.core_programs()

    def core_program_order(self) -> tuple[str, ...]:
        """Delegate the wrapped GridSearch kernel's program order."""
        return core_program_order(kernel=self.base)

    def with_fixed_params(
        self, *, fixed_flat_params: FlatParams
    ) -> _TerminalCarryPeriodKernel:
        """Bind fixed params into both the base core and the carry producer.

        A terminal regime's carry producer evaluates the regime's own bequest
        utility on the wealth grid; that utility may reach a model-level fixed
        param (e.g. a consumption-equivalence scale) through a helper. The solve
        loop invokes the producer with only the live (free) params, so bind the
        regime's fixed params here — matching the base adapter's core binding.
        """
        regime_fixed = regime_kernel_params(
            flat_params=fixed_flat_params, regime_name=self.regime_name
        )
        base = self.base.with_fixed_params(fixed_flat_params=fixed_flat_params)
        carry_producer = self.carry_producer
        if regime_fixed:
            carry_producer = functools.partial(
                carry_producer,
                **_filter_kwargs_for_func(func=carry_producer, kwargs=regime_fixed),
            )
        return dataclass_replace(self, base=base, carry_producer=carry_producer)

    def __call__(
        self,
        *,
        compiled_cores: frozendict[str, Callable[..., PytreeValue]],
        state_action_space: StateActionSpace,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload],
        flat_params: FlatParams,
        period: int,
        ages: TimeAxis,
        logger: logging.Logger,
        edge_regime_to_V_arr: frozendict[RegimeName, FloatND] | None = None,
    ) -> KernelOutput:
        """Run the base kernel, then add the regime's carry to its continuations.

        Every artifact the base publishes stays on its channel; the carry joins
        the continuation channel under the EGM continuation key. A base that
        already publishes that key is refused rather than overwritten.
        """
        output = self.base(
            compiled_cores=compiled_cores,
            state_action_space=state_action_space,
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=next_regime_to_continuation,
            flat_params=flat_params,
            period=period,
            ages=ages,
            logger=logger,
            **_supplied_edge_kwargs(edge_regime_to_V_arr=edge_regime_to_V_arr),
        )
        if not isinstance(output, KernelOutput):
            msg = (
                f"The terminal-carry decorator around regime '{self.regime_name}' "
                f"received {type(output).__name__} from its base kernel; a period "
                "kernel returns KernelOutput."
            )
            raise TypeError(msg)
        if EGM_CONTINUATION in output.continuations:
            msg = (
                f"Regime '{self.regime_name}' already publishes "
                f"'{EGM_CONTINUATION.type_id}'; the terminal-carry decorator adds "
                "that continuation and cannot overwrite it."
            )
            raise RuntimeError(msg)
        value = output.value
        carry = self.carry_producer(
            V_arr=value[..., self.member_index],
            **state_action_space.states,
            **regime_kernel_params(
                flat_params=flat_params, regime_name=self.regime_name
            ),
            period=jnp.int32(period),
            age=ages.values[period],
        )
        return dataclass_replace(
            output,
            continuations=output.continuations | frozendict({EGM_CONTINUATION: carry}),
        )


def _supplied_edge_kwargs(
    *,
    edge_regime_to_V_arr: frozendict[RegimeName, FloatND] | None,
) -> frozendict[ReferenceName, frozendict[RegimeName, FloatND]]:
    """Relay the optional edge argument only when the caller supplied it.

    The solve loop passes `edge_regime_to_V_arr` to a source with gated edges
    and to no other regime. A decorator around a period kernel forwards what it
    was handed rather than always naming it, so a base kernel whose signature
    does not declare it is called exactly as the solve loop would have called
    it directly.
    """
    kwargs: dict[ReferenceName, frozendict[RegimeName, FloatND]] = {}
    if edge_regime_to_V_arr is not None:
        kwargs["edge_regime_to_V_arr"] = edge_regime_to_V_arr
    return frozendict(kwargs)


def _build_egm_child_carry_producer(
    *,
    user_regime: UserRegime,
    euler_state_name: StateName | None,
    law: RegimeLaw,
    functions: EconFunctionsMapping,
    variables: Variables,
    grids: frozendict[StateOrActionName, Grid],
    sharded_state_names: frozenset[StateName],
    continuation_demanded: bool,
    solver_produces_carry: bool,
    enable_jit: bool,
    devices: tuple[jax.Device, ...],
) -> tuple[EGMCarryProducer | None, EGMCarry | None, tuple[StateName, ...]]:
    """Build the carry producer and template for an EGM regime's carry target.

    A regime an endogenous-grid regime transitions into must publish its value
    and marginal value of resources so the parent can interpolate them. The
    regime's own solver already builds its carry when it is endogenous-grid
    (`solver_produces_carry`); this engine-side producer covers the brute
    (`GridSearch`) targets that do not. Cases:

    - no states (terminal) ⇒ constant-value, zero-marginal-utility broadcast rows
    - terminal with ≥1 continuous state, no actions, and discrete states only of
      the fixed (non-process) kind ⇒ terminal utility and its wealth gradient on
      the regime's own state grid, the discrete states leading
    - living brute regime with a continuous Euler state ⇒ its solved value array
      and the array's Euler-state gradient, discrete states (process states
      included) and passive continuous states leading
    - anything else ⇒ no producer (an EGM regime targeting an unsupported shape
      is rejected by the EGM kernel builder)

    Returns:
        Tuple of the producer, the regime's carry template, and the state names
        of the carry's leading axes in order. Producer and template are `None`
        for regimes without incoming continuation demand, for regimes whose own
        solver already produces a carry, and for unsupported shapes.

    """
    if not continuation_demanded or solver_produces_carry:
        return None, None, ()
    producer: EGMCarryProducer
    discrete_state_names = tuple(
        name
        for name in variables.state_names
        if name in set(variables.discrete_state_names)
    )
    continuous_state_names = tuple(variables.continuous_state_names)
    if euler_state_name not in continuous_state_names and (
        len(continuous_state_names) == 1
    ):
        # One continuous state under another name is the Euler state, renamed.
        (euler_state_name,) = continuous_state_names
    passive_state_names: tuple[StateName, ...] = ()
    if law.terminal:
        has_only_fixed_discrete_states = all(
            not isinstance(grids[name], _ContinuousStochasticProcess)
            for name in discrete_state_names
        )
        if not variables.state_names:
            producer = get_stateless_terminal_carry_producer()
            template = shard_carry_template(
                state_order=(),
                template=build_template_egm_carry(n_rows=N_STATELESS_CARRY_ROWS),
                grids=grids,
                sharded_state_names=sharded_state_names,
                leading_axis_names=(),
                devices=devices,
            )
        elif (
            len(continuous_state_names) >= 1
            and has_only_fixed_discrete_states
            and not user_regime.actions
            and euler_state_name in continuous_state_names
        ):
            # The parent's child read takes the state its sources solve over as
            # the Euler axis (`_get_child_state_name`); the remaining continuous
            # states are the passive (durable / outer) margins it interpolates as
            # leading carry axes — the NEGM housing-bequest shape.
            passive_state_names = tuple(
                name for name in continuous_state_names if name != euler_state_name
            )
            producer = get_terminal_wealth_carry_producer(
                functions=functions,
                utility_name=one_member_utility_name(members=user_regime.members),
                state_name=euler_state_name,
                discrete_state_names=discrete_state_names,
                passive_state_names=passive_state_names,
                continuous_state_order=continuous_state_names,
            )
            leading_shape = tuple(
                int((grids[name].to_jax()).shape[0])
                for name in discrete_state_names + passive_state_names
            )
            template = shard_carry_template(
                state_order=variables.state_names,
                template=(
                    build_template_egm_carry(
                        n_rows=int(grids[euler_state_name].to_jax().shape[0]),
                        leading_shape=leading_shape,
                    )
                ),
                grids=grids,
                sharded_state_names=sharded_state_names,
                leading_axis_names=discrete_state_names + passive_state_names,
                devices=devices,
            )
        else:
            return None, None, ()
    elif (
        len(continuous_state_names) >= 1 and euler_state_name in continuous_state_names
    ):
        # A living brute target: its solved value array is the carry value and the
        # array's Euler-state gradient is the marginal value of resources. The
        # parent reads it in M-space ($R \\equiv M$) via the same child read it
        # uses for an endogenous-grid target.
        passive_state_names = tuple(
            name for name in continuous_state_names if name != euler_state_name
        )
        producer = get_brute_child_carry_producer(
            state_name=euler_state_name,
            discrete_state_names=discrete_state_names,
            passive_state_names=passive_state_names,
            continuous_state_order=continuous_state_names,
        )
        leading_shape = tuple(
            int((grids[name].to_jax()).shape[0])
            for name in discrete_state_names + passive_state_names
        )
        template = shard_carry_template(
            state_order=variables.state_names,
            template=build_template_egm_carry(
                n_rows=int((grids[euler_state_name].to_jax()).shape[0]),
                leading_shape=leading_shape,
            ),
            grids=grids,
            sharded_state_names=sharded_state_names,
            leading_axis_names=discrete_state_names + passive_state_names,
            devices=devices,
        )
    else:
        return None, None, ()
    if enable_jit:
        producer = jax.jit(producer)
    return producer, template, discrete_state_names + passive_state_names


def _validated_bound_nnbegm(
    *,
    solver: Solver,
    regime_name: RegimeName,
    phase_variations: tuple[str, ...],
) -> _BoundNNBEGM | None:
    """Return a bound NNBEGM after validating replay-phase invariance."""
    if not isinstance(solver, NNBEGM):
        return None

    _fail_if_nnbegm_phase_variation(
        regime_name=regime_name,
        variations=phase_variations,
    )
    return cast("_BoundNNBEGM", solver)


def _n_published_jumps(*, template: ContinuationPayload | None) -> int:
    """Number of liquid-state jumps a regime's continuation publishes per row."""
    if not isinstance(template, EGMCarry) or template.breakpoints is None:
        return 0
    return int(template.breakpoints.shape[-1])


def _replay_axis_lengths_by_period(
    *,
    axis_names: tuple[StateOrActionName, ...],
    regime_name: RegimeName,
    active_periods: tuple[int, ...],
    grids: frozendict[StateOrActionName, Grid],
    grid_schedule: AgeGridSchedule | None,
) -> frozendict[int, tuple[int, ...]]:
    """Return exact model-owned lengths for one published axis tuple."""
    return frozendict(
        {
            period: tuple(
                _replay_axis_length(
                    name=name,
                    regime_name=regime_name,
                    period=period,
                    grids=grids,
                    grid_schedule=grid_schedule,
                )
                for name in axis_names
            )
            for period in active_periods
        }
    )


def _replay_axis_length(
    *,
    name: StateOrActionName,
    regime_name: RegimeName,
    period: int,
    grids: frozendict[StateOrActionName, Grid],
    grid_schedule: AgeGridSchedule | None,
) -> int:
    """Return one period's exact axis length without reading a result payload."""
    if grid_schedule is not None:
        resolved = grid_schedule.by_period.get(period, {}).get(regime_name, {})
        if name in resolved:
            return int(resolved[name].nodes.shape[0])
    grid = grids[name]
    if isinstance(grid, IrregSpacedGrid) and grid.pass_points_at_runtime:
        return grid.n_points
    return int(grid.to_jax().shape[0])


def _outer_state_domain_by_period(
    *,
    state_name: StateName,
    regime_name: RegimeName,
    active_periods: tuple[int, ...],
    grids: frozendict[StateOrActionName, Grid],
    grid_schedule: AgeGridSchedule | None,
) -> frozendict[int, tuple[float, float]]:
    """Return exact model-owned outer-state endpoints for every active period."""
    representative = grids[state_name].to_jax()
    domains: dict[int, tuple[float, float]] = {}
    for period in active_periods:
        period_grids = (
            {}
            if grid_schedule is None
            else grid_schedule.by_period.get(period, {}).get(regime_name, {})
        )
        nodes = (
            period_grids[state_name].nodes
            if state_name in period_grids
            else representative
        )
        domains[period] = (float(nodes[0]), float(nodes[-1]))
    return frozendict(domains)


def _share_finite_nbegm_policy_floor(
    *,
    model: NBEGMQueryModel,
    functions: EconFunctionsMapping,
    periods: tuple[int, ...],
    phase_variations: tuple[str, ...],
) -> EconFunctionsMapping:
    """Share only the verified invariant floor DAG's qualified canonical nodes."""
    bound = model.authority.bound
    pools = model.functions_by_period
    if (
        phase_variations
        or model.authority.finite_outer is None
        or bound.kind != "dag"
        or bound.lower_target is None
        or pools is None
        or not set(periods) <= set(model.authority.target_periods)
        or not set(periods) <= pools.keys()
    ):
        raise TypeError("Finite policy floors require invariant canonical period DAGs.")
    shared_names = set()
    for period in periods:
        canonical = pools[period]
        actual = resolve_periodized_nodes(mapping=functions, period=period)
        ancestors = get_ancestors(
            canonical, targets=bound.lower_target, include_targets=True
        )
        names = ancestors & canonical.keys()
        if not names <= actual.keys() or not names <= model.functions.keys():
            raise TypeError(
                "Finite policy floor nodes are absent from their phase pool."
            )
        # Which node is refused first: sorted at the message boundary.
        for name in sorted(names):
            left = inspect.signature(canonical[name]).parameters
            actual_node = actual[name]
            if not callable(actual_node):
                raise TypeError("Finite policy floor nodes must be callable.")
            right = inspect.signature(actual_node).parameters
            if tuple((key, value.kind) for key, value in left.items()) != tuple(  # noqa: MOR002 - inspect signature order
                (key, value.kind)
                for key, value in right.items()  # noqa: MOR002 - inspect signature order
            ):
                raise TypeError("Finite policy floor qualified argument roles differ.")
        shared_names.update(names)
    return frozendict(
        {
            name: model.functions[name] if name in shared_names else function
            for name, function in functions.items()
        }
    )


def _node_only_process_values(
    *,
    regime_name: RegimeName,
    user_regime: UserRegime,
    resources: FunctionName,
    state_action_space: StateActionSpace,
    grids: frozendict[StateOrActionName, Grid],
) -> frozendict[StateName, tuple[tuple[float, ...], ...]]:
    """List the values that count as a node, for processes read at their nodes alone.

    See `SimulationPhase.node_only_process_values`.
    """
    dtype = canonical_float_dtype()
    values: frozendict[StateName, tuple[tuple[float, ...], ...]] = frozendict({})
    for name in processes_read_outside_resources(
        user_regime=user_regime,
        resources=resources,
        simulated_draws="nodes",
        targets=(
            one_member_utility_name(members=user_regime.members),
            *constraints_besides_the_borrowing_limit(
                regime_name=regime_name, user_regime=user_regime
            ),
        ),
    ):
        with jax.enable_x64(new_val=True):
            in_64_bit = np.asarray(grids[name].to_jax())
        values |= {
            name: tuple(
                tuple(np.asarray(nodes, dtype=dtype).tolist())
                for nodes in (state_action_space.states[name], in_64_bit)
            )
        }
    return values


def _build_simulation_phase(  # noqa: C901, PLR0912, PLR0915
    *,
    carried_order: frozendict[RegimeName, tuple[StateName, ...]],
    current_iid_bindings: frozendict[ShockGroupName, ShockBinding] = frozendict({}),
    query_periods: tuple[int, ...] = (),
    acting_periods: tuple[int, ...] = (),
    spec: PhasedRegimeSpec,
    user_regime: UserRegime,
    law: RegimeLaw,
    regime_name: RegimeName,
    solution_reachability: PhaseReachability,
    simulation_reachability: PhaseReachability,
    nested_transitions: _TransitionBundles,
    all_grids: frozendict[RegimeName, frozendict[StateOrActionName, Grid]],
    state_grids: frozendict[RegimeName, frozendict[StateName, Grid]],
    regime_params_template: RegimeParamsTemplate,
    edge_params_template: EdgeParamsTemplate,
    flat_param_names: frozenset[QualifiedName],
    regime_names_to_ids: RegimeNamesToIds,
    variables: Variables,
    simulation_variables: Variables,
    regimes_to_active_periods: frozendict[RegimeName, tuple[int, ...]],
    regime_to_v_interpolation_info: frozendict[RegimeName, VInterpolationInfo],
    period_to_regime_v_interp: (
        frozendict[int, frozendict[RegimeName, VInterpolationInfo]] | None
    ) = None,
    grid_schedule: AgeGridSchedule | None = None,
    state_action_space: StateActionSpace,
    ages: TimeAxis,
    enable_jit: bool,
    arithmetic: Arithmetic,
    solve_functions: EconFunctionsMapping,
    solve_transitions: TransitionFunctionsMapping,
    solve_transition_plans: TargetTransitionPlans,
    solve_compute_regime_transition_probs: RegimeTransitionFunction | None,
    solve_has_compiled_constraint_boundaries: bool,
    solver_context: SolverBuildContext,
    external_replay_route: ExecutableReplayRoute | None,
    replay_unsupported: bool,
    has_taste_shocks: bool,
    solver: Solver,
    certainty_equivalent: CertaintyEquivalent | MemberCertaintyEquivalents | None,
    members: tuple[str, ...],
    pareto_weights: ParetoWeights,
    post_decision_order: tuple[StateName, ...] = (),
    post_decision_shocks: frozendict[StateName, _IIDProcess] = frozendict({}),
    gated_continuations: frozendict[RegimeName, GatedContinuationSchedule] = (
        frozendict({})
    ),
    invariant_bindings: tuple[StateName, ...] = (),
    post_decision_bounds: tuple[PostDecisionBoundSpec, ...] = (),
    n_published_jumps: int = 0,
) -> _SimulationBuild:
    """Build all compiled functions for the forward-simulation phase.

    The decision functions (Q_and_F, argmax, regime-transition probs) are
    built from the simulation slice's functions plus each carried state's
    solve-phase imputation — the agent decides on the value the solved policy
    was computed for. The published function pool strips the imputations so
    every other simulate consumer reads the carried value.

    Q_and_F always uses the solve (non-vmapped) regime transition probs because
    it evaluates on the Cartesian grid, not per-agent.

    For an endogenous-grid regime, the budget constraint the solve enforces
    intrinsically is synthesized and injected into the constraint set: the
    simulate-phase grid argmax needs it as a feasibility mask exactly like a
    user-declared borrowing constraint of a brute-force regime. A nested
    solver's mask comes from its inner 1-D config. The solve phase is
    unaffected — the EGM kernels never see it.

    Args:
        spec: The regime's per-phase specification.
        user_regime: The finalized user regime, scanned for `Phased`
            declarations by the policy-replay gate.
        law: The regime's law, bound from `Model(edges=...)`.
        regime_name: The name of the regime.
        nested_transitions: Per-target transition bundles for internal
            processing.
        all_grids: Immutable mapping of regime names to Grid spec objects.
        state_grids: Immutable mapping of regime names to the Grid spec objects
            of their states only, which is what a target offers a source to enter.
        regime_params_template: The regime's parameter template.
        flat_param_names: The names the regime's kernels bind parameters under.
        regime_names_to_ids: Immutable mapping of regime names to integer indices.
        variables: States and actions of the regime with kind/topology/process tags.
        simulation_variables: Simulate-phase variables (solve variables plus
            carried-only states, appended).
        regimes_to_active_periods: Mapping of regime names to active period tuples.
            The phase is built at the periods where the simulate graph holds each
            regime, a subset of these.
        regime_to_v_interpolation_info: Mapping of regime names to state space info.
        state_action_space: The state-action space for this regime.
        ages: The AgeGrid for the model.
        enable_jit: Whether to jit the internal functions.
        arithmetic: How expectations over next period's values are computed.
        solve_functions: The solve phase's function pool — the agent's perceived
            law. Q prices its continuation against this pool: the state laws, the
            stochastic weights, and every helper those read. It also supplies the
            weight laws the decision functions need but the simulation phase does
            not build, since a declared entry law into a process is split into
            node indices plus weights only where a value function is indexed.
        solve_transitions: Transitions from the solve phase (reused).
        solve_transition_plans: Immutable mapping of target regime names to their
            transition laws, built in the solve phase and reused here.
        solve_compute_regime_transition_probs: Solve-phase regime transition prob
            function, used for Q_and_F in both phases.
        has_taste_shocks: Whether the regime declares EV1 taste shocks on its
            discrete actions.
        solver: The regime's solver configuration; a DC-EGM or NEGM regime
            gets the synthesized intrinsic budget constraint.
        certainty_equivalent: Certainty equivalent declared by the regime, or
            `None`. In a regime with several members it can be keyed by member.
        members: Ordered member names of the regime.
        pareto_weights: The regime's Pareto weight evaluator. It feeds the
            Pareto-weighted sum over the members in the simulate-side argmax.
        gated_continuations: Mapping of target regime names to the gated-edge
            continuation schedule that target's leaf is read under, keyed by the
            period the edge folds at. Empty for a
            regime without gated edges.
        invariant_bindings: Blocked states the regime carries. When non-empty,
            the regime also declares a type-local decision whose continuation
            reads drop each such state's axis, for forward simulation grouped
            by one code at a time.

    Returns:
        Complete simulate functions container.

    """
    # Occupied/acting periods own forward agent programs. Demanded query-only
    # periods additionally need evaluator contexts, without gaining agent routes.
    simulated_periods = _simulated_periods(
        phase_reachability=simulation_reachability,
        regimes_to_active_periods=regimes_to_active_periods,
    )
    simulated_periods = frozendict(
        {
            **simulated_periods,
            regime_name: tuple(
                sorted(set(simulated_periods[regime_name]) | set(acting_periods))
            ),
        }
    )
    context_periods = tuple(
        sorted(set(simulated_periods[regime_name]) | set(query_periods))
    )
    carried_only = spec.carried_only_state_names
    decision_functions = frozendict(
        dict(spec.simulation.functions)
        | {name: spec.solution.functions[name] for name in carried_only}
    )
    routing = _route_constraints(
        constraint_order=user_regime.constraint_order,
        constraints=spec.simulation.constraints,
        solver=solver,
        regime_name=regime_name,
        phase="simulate",
        functions=frozendict(decision_functions),
        variables=variables,
        flat_param_names=flat_param_names,
        active_periods=context_periods,
        grids=all_grids[regime_name],
    )

    core = _process_regime_core(
        members=user_regime.members,
        carried_order=carried_order,
        source_regime_name=regime_name,
        koopmans_aggregator=spec.simulation.koopmans_aggregator,
        objective_aggregator=spec.simulation.objective_aggregator,
        functions=decision_functions,
        constraints=spec.simulation.constraints,
        evaluated_constraint_names=routing.evaluated_names,
        state_transitions=spec.simulation.state_transitions,
        markov_draw_laws=spec.simulation.markov_draw_laws,
        joint_transitions=spec.simulation.joint_transitions,
        nested_transitions=nested_transitions,
        all_grids=all_grids,
        state_grids=state_grids,
        state_order_by_regime=frozendict(
            {
                name: info.state_names
                for name, info in regime_to_v_interpolation_info.items()
            }
        ),
        regime_params_template=regime_params_template,
        edge_params_template=edge_params_template,
        variables=variables,
        post_decision_order=post_decision_order,
        post_decision_shocks=post_decision_shocks,
        phase_reachability=simulation_reachability,
        # `source_regime_name` is already passed above; only `phase_name` is new.
        phase_name="simulation",
    )
    finite_policy_model = (solver_context.nbegm_query_models or {}).get(regime_name)
    if finite_policy_model is not None and (
        finite_policy_model.authority.finite_outer is None
        or finite_policy_model.authority.bound.kind != "dag"
    ):
        finite_policy_model = None
    if finite_policy_model is not None:
        core = dataclass_replace(
            core,
            functions=_share_finite_nbegm_policy_floor(
                model=finite_policy_model,
                functions=core.functions,
                periods=simulated_periods[regime_name],
                phase_variations=solver_context.phase_variation_paths,
            ),
        )
    functions = core.functions
    constraints = core.constraints
    constraint_order = routing.evaluated_names
    if isinstance(solver, INTRINSIC_BUDGET_SOLVERS):
        if (
            DCEGM_BUDGET_CONSTRAINT_NAME in core.functions
            or DCEGM_BUDGET_CONSTRAINT_NAME in core.constraints
        ):
            msg = (
                f"Regime '{regime_name}' declares a function or constraint "
                f"named '{DCEGM_BUDGET_CONSTRAINT_NAME}'. That name is "
                "reserved for the budget constraint the simulate phase "
                "synthesizes for endogenous-grid regimes; rename it."
            )
            raise ModelInitializationError(msg)
        budget_constraint = get_intrinsic_budget_constraint(
            solver=solver, functions=core.functions
        )
        _fail_if_a_synthesized_constraint_is_unmet(
            constraint_name=DCEGM_BUDGET_CONSTRAINT_NAME,
            constraint_func=budget_constraint,
            solver=solver,
            regime_name=regime_name,
            functions=core.functions,
            variables=variables,
            flat_param_names=flat_param_names,
            active_periods=simulated_periods[regime_name],
            grids=all_grids[regime_name],
        )
        constraint_order = (*constraint_order, DCEGM_BUDGET_CONSTRAINT_NAME)
        constraints = frozendict(
            {
                **core.constraints,
                DCEGM_BUDGET_CONSTRAINT_NAME: budget_constraint,
            }
        )

    # Every published simulate-phase consumer (next_state, the realized
    # regime draw, the feasibility check, additional targets) reads each
    # carried state as its carried true value, not the solve-phase
    # imputation. Dropping the imputation turns the name into a leaf supplied
    # by the simulator, and `core.transitions` (built from the simulation
    # slice) carries every simulate-phase law — including each carried
    # state's `next_<name>` and any `Phased` law's simulate variant. Only the
    # decision functions (Q_and_F / argmax) keep the imputation — the agent
    # decides on the value the solved policy was computed for. To make the
    # realized regime draw decide on the imputation instead, declare the
    # imputation under a second name in `functions` and read that.
    if carried_only:
        simulate_functions: EconFunctionsMapping = frozendict(
            {k: v for k, v in core.functions.items() if k not in carried_only}
        )
    else:
        simulate_functions = core.functions
    # Carried states are `Phased(simulate=Grid)` by the phase grammar, so the
    # isinstance check is a no-op at runtime; it narrows the type (an
    # `AgeSpecializedGrid` can never be carried-only).
    carried_grids = {
        name: grid
        for name, grid in spec.simulation.grid_states.items()
        if name in carried_only and isinstance(grid, Grid)
    }
    simulate_grids = frozendict(
        {
            **all_grids[regime_name],
            **carried_grids,
            **simulate_action_grids(user_regime),
        }
    )
    state_action_space = with_simulated_actions(
        space=state_action_space,
        solve_grids=all_grids[regime_name],
        simulate_grids=simulate_grids,
    )

    # Forward simulation reuses the SAME Q_and_F builders the solve phase uses
    # (`get_Q_and_F_terminal_collective` / `get_Q_and_F_collective`,
    # value-masked exactly like solve), so the simulated argmax never picks
    # an action the solved value function excluded;
    # `get_argmax_and_max_Q_over_a` (below) recomputes the argmax of the
    # Pareto-weighted objective and gathers each member's own value at it.
    type_local_Q_and_F_functions: frozendict[int, QAndFFunction] = frozendict({})
    query_Q_and_F_functions: frozendict[int, QAndFFunction] = frozendict({})
    if not law.terminal and not context_periods:
        # Neither an occupied/acting period nor a query demands this nonterminal.
        # Agent programs remain restricted to simulated_periods below.
        compute_regime_transition_probs = None
        per_agent_route = None
        realized_validation_probs = None
        Q_and_F_functions = frozendict({})
    elif law.terminal:
        compute_regime_transition_probs = None
        per_agent_route = None
        realized_validation_probs = None
        Q_and_F_functions = frozendict(
            dict.fromkeys(
                range(step_count(ages)),
                get_Q_and_F_terminal_collective(
                    bound_specs=tuple(
                        bound for bound in post_decision_bounds if bound.kind == "dag"
                    ),
                    flat_param_names=flat_param_names,
                    action_names=state_action_space.action_names,
                    functions=functions,
                    constraints=constraints,
                    constraint_order=constraint_order,
                    members=members,
                ),
            )
        )
    else:
        compute_regime_transition_probs = build_regime_transition_probs_functions(
            functions=simulate_functions,
            compute_regime_transition_probs=core.next_regime_func,
            grid_order=simulation_variables.order,
            regime_names_to_ids=regime_names_to_ids,
            flat_param_names=flat_param_names,
            is_stochastic=spec.simulation.stochastic_regime_transition,
            enable_jit=enable_jit,
            shape="per_agent",
            next_regime_cells=(
                core.next_regime_cells
                if core.next_regime_func is not None
                or core.next_regime_cells is not None
                else frozendict({})
            ),
        )
        realized_validation_probs = (
            None
            # Equal routing declarations can read different phase-specific DAG
            # helpers. Reuse validation only when their function pool is shared.
            if (
                spec.simulation.regime_transition == spec.solution.regime_transition
                and spec.simulation.functions.keys() == spec.solution.functions.keys()
                and all(
                    spec.simulation.functions[name] is function
                    for name, function in spec.solution.functions.items()
                )
            )
            else build_regime_transition_probs_functions(
                functions=simulate_functions,
                compute_regime_transition_probs=core.next_regime_func,
                grid_order=simulation_variables.order,
                regime_names_to_ids=regime_names_to_ids,
                flat_param_names=flat_param_names,
                is_stochastic=spec.simulation.stochastic_regime_transition,
                enable_jit=enable_jit,
                shape="grid",
                next_regime_cells=(
                    core.next_regime_cells
                    if core.next_regime_func is not None
                    or core.next_regime_cells is not None
                    else frozendict({})
                ),
            )
        )
        per_agent_route = build_per_agent_regime_transition_probs(
            functions=simulate_functions,
            compute_regime_transition_probs=core.next_regime_func,
            grid_order=simulation_variables.order,
            regime_names_to_ids=regime_names_to_ids,
            flat_param_names=flat_param_names,
            is_stochastic=spec.simulation.stochastic_regime_transition,
            next_regime_cells=(
                core.next_regime_cells
                if core.next_regime_func is not None
                or core.next_regime_cells is not None
                else frozendict({})
            ),
        )
        # Q_and_F uses the solve (non-vmapped) regime transition probs since
        # it evaluates on the Cartesian grid, not per-agent. The solve
        # phase built that function unconditionally for non-terminal regimes.
        assert solve_compute_regime_transition_probs is not None  # noqa: S101
        # Q is built from two phase-closed halves — the agent acts on its beliefs
        # about the future and lives in the truth now:
        #   flow         = simulate transitions + simulate pool (`functions`)
        #   continuation = solve transitions    + solve pool (`solve_functions`)
        # Each half takes its own function pool as well as its own transitions,
        # because `dags` resolves a law's arguments against the pool it is handed,
        # transitively. The contract, and its one exception for carried states, is
        # documented on `lcm.phased.Phased`.
        # The decision functions evaluate the solve representation, so any
        # weight law the solve phase built and this phase did not — the split
        # of a declared entry law into a process — is supplied from there.
        decision_functions_pool = frozendict(
            {
                name: func
                for name, func in solve_functions.items()
                if name.startswith("weight_") and name not in functions
            }
            | dict(functions)
        )
        decision_Q_and_F = functools.partial(
            _build_Q_and_F_per_period,
            constraint_order=constraint_order,
            phase_name="simulation",
            bound_specs=tuple(
                bound for bound in post_decision_bounds if bound.kind == "dag"
            ),
            active_periods=context_periods,
            phase_reachability=solution_reachability,
            source_regime_name=regime_name,
            functions=decision_functions_pool,
            constraints=constraints,
            transitions=solve_transitions,
            transition_plans=solve_transition_plans,
            compute_regime_transition_probs=solve_compute_regime_transition_probs,
            regime_to_v_interpolation_info=regime_to_v_interpolation_info,
            flat_param_names=flat_param_names,
            action_names=state_action_space.action_names,
            period_to_regime_v_interp=period_to_regime_v_interp,
            koopmans_aggregator=cast("EconFunction", core.koopmans_aggregator),
            objective_aggregator=core.objective_aggregator,
            certainty_equivalent=certainty_equivalent,
            arithmetic=arithmetic,
            members=members,
            continuation_functions=solve_functions,
            grid_schedule=grid_schedule,
            gated_continuations=gated_continuations,
            # The simulation reads the solve's continuation, so it contracts the
            # same draws; an agent's process value may lie off its nodes.
            lottery_contraction_source=_lottery_contraction_source(
                solver=solver,
                state_grids=state_grids[regime_name],
                action_names=state_action_space.action_names,
                counts_raise_landings=_counts_raise_landings(
                    gated_continuations=gated_continuations
                ),
                current_values_on_nodes=False,
                current_shock_names=_current_shock_names(
                    current_iid_bindings=current_iid_bindings,
                    has_composition_action=any(
                        solver_context.user_regimes_at(period=step)[
                            regime_name
                        ].composition_action
                        is not None
                        for step in regimes_to_active_periods[regime_name]
                    ),
                ),
            ),
        )
        Q_and_F_functions = decision_Q_and_F().by_period
        # Typed queries may receive parent coordinates outside this source's
        # stored grid. Keep their original landing counters separate from the
        # ordinary simulation reducers, whose Q/F output remains a pair.
        simulation_source = decision_Q_and_F.keywords["lottery_contraction_source"]
        query_Q_and_F_functions = (
            decision_Q_and_F(
                active_periods=query_periods,
                count_raise_landings=True,
                lottery_contraction_source=(
                    dataclass_replace(
                        simulation_source,
                        prepared_by_caller=True,
                        current_shock_names=_current_shock_names(
                            current_iid_bindings=current_iid_bindings
                        ),
                    )
                    if simulation_source is not None
                    else simulation_source
                ),
            ).by_period
            if query_periods
            else frozendict({})
        )
        # Grouped forward simulation reads each continuation carrying a blocked
        # state through the dispatched code's block, which has that axis removed.
        if invariant_bindings:
            type_local_Q_and_F_functions = decision_Q_and_F(
                co_map_state_names=invariant_bindings
            ).by_period

    # Terminal builders span the horizon; query contexts retain only actual demand.
    Q_and_F_functions = frozendict(
        {
            step: function
            for step, function in Q_and_F_functions.items()
            if step in context_periods
        }
    )
    draw_plan = (
        CurrentIIDDrawPlan(
            group_order=tuple(
                name
                for name in solver_context.user_regimes[regime_name].shocks
                if name in current_iid_bindings
            ),
            bindings=current_iid_bindings,
        )
        if current_iid_bindings
        else None
    )
    per_agent_decisions = _build_per_agent_decisions_per_period(
        current_iid_draw_plan=draw_plan,
        state_action_space=state_action_space,
        Q_and_F_functions=Q_and_F_functions,
        has_taste_shocks=has_taste_shocks,
        members=members,
        pareto_weights=pareto_weights,
    )
    type_local_per_agent_decisions = _build_per_agent_decisions_per_period(
        state_action_space=state_action_space,
        Q_and_F_functions=type_local_Q_and_F_functions,
        has_taste_shocks=has_taste_shocks,
        members=members,
        pareto_weights=pareto_weights,
    )

    pointwise_Q_and_F = _build_pointwise_Q_and_F_per_period(
        state_action_space=state_action_space,
        Q_and_F_functions=Q_and_F_functions,
        enable_jit=enable_jit,
    )

    next_state_build = _build_next_state_vmapped(
        active_periods=simulated_periods[regime_name],
        phase_reachability=simulation_reachability,
        source_regime_name=regime_name,
        functions=simulate_functions,
        transitions=core.transitions,
        transition_plans=core.transition_plans,
        all_grids=all_grids,
        flat_param_names=flat_param_names,
        enable_jit=enable_jit,
    )
    next_state = next_state_build.by_period

    # Simulation reads the solve-phase EGM policy (policy-first) wherever the
    # published rows sit on the coordinates the agent is read at: plain EGM, or
    # standalone DC-EGM with its default `replay="candidate"`; phase-invariant
    # declarations, no taste shocks, no passive continuous-state row axes,
    # process row axes only with fixed, unconditioned nodes, a scalar savings
    # floor, and the single-post-state kernel. Every upper-envelope backend
    # qualifies; a read that leaves its row support falls back to the grid
    # argmax per agent. A ride-along NB-EGM regime reads its state-grid policy
    # under the same conditions.
    phase_invariant = (
        not solver_context.phase_variation_paths and not spec.carried_only_state_names
    )
    own_v_info = regime_to_v_interpolation_info[regime_name]
    egm_policy_read = None
    bound_solver = (
        cast("_BoundDCEGM | _BoundEGM", solver)
        if isinstance(solver, DCEGM | EGM)
        else None
    )
    bound_nnbegm = _validated_bound_nnbegm(
        solver=solver,
        regime_name=regime_name,
        phase_variations=solver_context.phase_variation_paths,
    )
    if bound_nnbegm is not None and phase_invariant and not has_taste_shocks:
        replay_actions = frozenset(
            (bound_nnbegm.inner.continuous_action, bound_nnbegm.outer_action)
        )
        declared_continuous_actions = frozenset(
            simulation_variables.continuous_action_names
        )
        if declared_continuous_actions != replay_actions:
            raise ModelInitializationError(
                f"NNBEGM simulation replay for regime {regime_name!r} requires "
                "exactly the bound inner and outer actions as its continuous "
                "actions; additional declared actions must be discrete. Got "
                f"continuous actions "
                f"{tuple(simulation_variables.continuous_action_names)!r}."
            )

        active_periods = simulated_periods[regime_name]
        grids = all_grids[regime_name]
        state_names = state_action_space.state_names
        row_discrete_state_names = _get_discrete_state_names(
            v_interpolation_info=own_v_info
        )
        row_passive_state_names = _get_passive_state_names(
            v_interpolation_info=own_v_info,
            euler_state_name=bound_nnbegm.inner.continuous_state,
        )
        discrete_action_names = state_action_space.discrete_action_names
        discrete_action_code_domains = frozendict(
            {
                name: cast("DiscreteGrid", grids[name]).codes
                for name in discrete_action_names
            }
        )
        branch_code_rows = (
            tuple(
                product(
                    *values_in_order(
                        mapping=discrete_action_code_domains,
                        names=discrete_action_names,
                    )
                )
            )
            if discrete_action_names
            else ((),)
        )
        n_keeper_candidates = math_prod(
            len(codes) for codes in discrete_action_code_domains.values()
        )
        outer_search = bound_nnbegm.outer_search
        replay_policy_is_nested = isinstance(outer_search, AdaptiveOuterMesh)
        if isinstance(outer_search, AdaptiveOuterMesh):
            outer_grid_values = None
            candidate_discrete_action_codes: tuple[tuple[int, ...], ...] = ()
            candidate_count = None
            golden_iterations = outer_search.golden_iterations
            value_atol = outer_search.value_atol
            value_rtol = outer_search.value_rtol
        else:
            finite_outer_nodes = cast("FiniteOuterGrid", outer_search).grid.to_jax()
            n_outer_candidates = int(finite_outer_nodes.shape[0]) + 1
            outer_grid_values = tuple(float(value) for value in finite_outer_nodes)
            candidate_discrete_action_codes = (
                branch_code_rows * n_outer_candidates if discrete_action_names else ()
            )
            candidate_count = n_keeper_candidates * n_outer_candidates
            golden_iterations = None
            value_atol = None
            value_rtol = None

        fixed_cost_unsupported = isinstance(
            bound_nnbegm.branch_aggregator,
            UniformObservedFixedCost,
        )
        nested_policy_is_structurally_published = (
            replay_policy_is_nested
            and not fixed_cost_unsupported
            and not discrete_action_names
            and not solve_has_compiled_constraint_boundaries
        )
        policy_applicable = (
            nested_policy_is_structurally_published if replay_policy_is_nested else True
        )
        egm_policy_read = NNBEGMPolicyRead(
            outer_target_function_by_period=_build_nnbegm_outer_target_functions(
                active_periods=active_periods,
                functions=simulate_functions,
                outer_post_decision=bound_nnbegm.outer_post_decision,
                outer_no_adjustment_target=(bound_nnbegm.outer_no_adjustment_candidate),
            ),
            outer_post_decision=bound_nnbegm.outer_post_decision,
            outer_no_adjustment_target=bound_nnbegm.outer_no_adjustment_candidate,
            outer_state_name=bound_nnbegm.outer_state,
            inner_action_name=bound_nnbegm.inner.continuous_action,
            outer_action_name=bound_nnbegm.outer_action,
            state_names=state_names,
            state_axis_lengths_by_period=_replay_axis_lengths_by_period(
                axis_names=state_names,
                regime_name=regime_name,
                active_periods=(
                    active_periods
                    if replay_policy_is_nested
                    else regimes_to_active_periods[regime_name]
                ),
                grids=grids,
                grid_schedule=grid_schedule,
            ),
            row_discrete_state_names=row_discrete_state_names,
            row_passive_state_names=row_passive_state_names,
            row_axis_lengths_by_period=_replay_axis_lengths_by_period(
                axis_names=row_discrete_state_names + row_passive_state_names,
                regime_name=regime_name,
                active_periods=active_periods,
                grids=grids,
                grid_schedule=grid_schedule,
            ),
            discrete_action_names=discrete_action_names,
            discrete_action_code_domains=discrete_action_code_domains,
            candidate_discrete_action_codes=candidate_discrete_action_codes,
            candidate_count=candidate_count,
            float_dtype=str(np.dtype(canonical_float_dtype())),
            integer_dtype=str(np.dtype(jnp.int32)),
            outer_grid_values=outer_grid_values,
            n_keeper_candidates=(
                None if replay_policy_is_nested else n_keeper_candidates
            ),
            liquid_state_name=bound_nnbegm.inner.continuous_state,
            resources_target=bound_nnbegm.inner.budget_target,
            savings_lower_bound=float(bound_nnbegm.inner.savings_grid.to_jax()[0]),
            finite_query_authority=(
                finite_policy_model.authority
                if finite_policy_model is not None and not replay_policy_is_nested
                else None
            ),
            golden_iterations=golden_iterations,
            value_atol=value_atol,
            value_rtol=value_rtol,
            outer_state_domain_by_period=_outer_state_domain_by_period(
                state_name=bound_nnbegm.outer_state,
                regime_name=regime_name,
                active_periods=active_periods,
                grids=grids,
                grid_schedule=grid_schedule,
            ),
            policy_applicable=policy_applicable,
            policy_required=policy_applicable,
            fixed_cost_simulation_unsupported=fixed_cost_unsupported,
            replay_policy_is_nested=replay_policy_is_nested,
        )
    elif (
        bound_solver is not None
        and (
            not isinstance(bound_solver, _BoundDCEGM)
            or (
                bound_solver.replay == "candidate"
                and not savings_stage_reads_euler_state(
                    user_regime=user_regime, law=law, solver=bound_solver
                )
            )
        )
        and external_replay_route is None
        and not replay_unsupported
        # The read checks one scalar savings floor; a state-dependent (DAG)
        # borrowing limit keeps the grid argmax.
        and not any(bound.kind == "dag" for bound in post_decision_bounds)
        and phase_invariant
        and not has_taste_shocks
        and not _regime_has_unread_process_state(own_v_info)
        and not _regime_has_passive_state(
            v_interpolation_info=own_v_info,
            euler_state_name=bound_solver.continuous_state,
        )
    ):
        row_discrete_state_names = _get_discrete_state_names(
            v_interpolation_info=own_v_info
        )
        row_passive_state_names = _get_passive_state_names(
            v_interpolation_info=own_v_info,
            euler_state_name=bound_solver.continuous_state,
        )
        row_discrete_action_names = state_action_space.discrete_action_names
        row_names = (
            row_discrete_state_names
            + row_passive_state_names
            + row_discrete_action_names
        )
        egm_policy_read = EGMPolicyRead(
            action_name=bound_solver.continuous_action,
            resources_target=bound_solver.resources,
            savings_lower_bound=float(bound_solver.savings_grid.to_jax()[0]),
            row_discrete_state_names=row_discrete_state_names,
            row_passive_state_names=row_passive_state_names,
            row_discrete_action_names=row_discrete_action_names,
            row_axis_lengths_by_period=_replay_axis_lengths_by_period(
                axis_names=row_names,
                regime_name=regime_name,
                active_periods=simulated_periods[regime_name],
                grids=all_grids[regime_name],
                grid_schedule=grid_schedule,
            ),
            float_dtype=str(np.dtype(canonical_float_dtype())),
            # `EGM` publishes its row at the savings nodes, `DCEGM` its carry's rows.
            n_nodes=int(bound_solver.savings_grid.to_jax().size)
            if isinstance(bound_solver, _BoundEGM)
            else None,
        )
    elif (
        isinstance(solver, NBEGM)
        and external_replay_route is None
        and not replay_unsupported
        and not any(bound.kind == "dag" for bound in post_decision_bounds)
        and phase_invariant
        and not has_taste_shocks
        and not _regime_has_unread_process_state(own_v_info)
        and not _regime_has_passive_state(
            v_interpolation_info=own_v_info,
            euler_state_name=cast("_BoundNBEGM", solver).continuous_state,
        )
        # Only the ride-along kernel, built for a state besides the liquid one
        # or for a draw local to the transition, publishes the policy on the
        # state grid.
        and (
            any(
                name != cast("_BoundNBEGM", solver).continuous_state
                for name in state_action_space.state_names
            )
            or draws_transition_local_lottery(plans=solver_context.transition_plans)
        )
    ):
        bound_nbegm = cast("_BoundNBEGM", solver)
        state_names = state_action_space.state_names
        discrete_action_names = state_action_space.discrete_action_names
        egm_policy_read = NBEGMPolicyRead(
            action_name=bound_nbegm.continuous_action,
            resources_target=bound_nbegm.budget_target,
            savings_lower_bound=float(bound_nbegm.savings_grid.to_jax()[0]),
            liquid_state_name=bound_nbegm.continuous_state,
            state_names=state_names,
            state_axis_lengths_by_period=_replay_axis_lengths_by_period(
                axis_names=state_names,
                regime_name=regime_name,
                active_periods=simulated_periods[regime_name],
                grids=all_grids[regime_name],
                grid_schedule=grid_schedule,
            ),
            discrete_action_names=discrete_action_names,
            branch_discrete_action_codes=tuple(
                product(
                    *(
                        cast("DiscreteGrid", all_grids[regime_name][name]).codes
                        for name in discrete_action_names
                    )
                )
            )
            if discrete_action_names
            else (),
            float_dtype=str(np.dtype(canonical_float_dtype())),
            integer_dtype=str(np.dtype(jnp.int32)),
            n_jumps=n_published_jumps,
        )

    # Inventory the periodized nodes the additional-target guard must reject —
    # built from the (pre-publication) `functions` AND `constraints`.
    # `_process_regime_core` excludes constraint names from `functions`, but the
    # additional-target pool re-merges constraints (`_build_functions_pool`) and
    # advertises them as targets; without the constraint namespace here a
    # periodized constraint would escape the guard. Both mappings are
    # core-processed and still carry `PeriodizedEconFunction` markers.
    age_specialized_function_names = frozenset(
        name
        for name, func in (*simulate_functions.items(), *constraints.items())
        if isinstance(func, PeriodizedEconFunction)
    )

    # Publish representative-period-resolved functions AND constraints as plain
    # callables, so an unresolved `PeriodizedEconFunction` never reaches a
    # consumer. Additional-target computation reads them, and so does the
    # initial-conditions feasibility check while no constraint reads an
    # age-specialized function; otherwise that check judges each agent by
    # `feasibility_pools_by_period` at the agent's start period. `next_state`
    # above resolves `simulate_functions` per period; per-period *target* reads of
    # a periodized node are rejected by the guard via
    # `age_specialized_function_names` (a rep-period closure would be wrong).
    simulation_active_periods = simulated_periods[regime_name]
    published_simulate_functions = (
        cast(
            "EconFunctionsMapping",
            resolve_periodized_nodes(
                mapping=simulate_functions, period=simulation_active_periods[0]
            ),
        )
        if simulation_active_periods
        else simulate_functions
    )
    published_simulate_constraints = (
        cast(
            "ConstraintFunctionsMapping",
            resolve_periodized_nodes(
                mapping=constraints, period=simulation_active_periods[0]
            ),
        )
        if simulation_active_periods
        else constraints
    )

    simulation_context = dataclass_replace(
        solver_context,
        Q_and_F_functions=Q_and_F_functions,
        functions=simulate_functions,
        constraints=constraints,
        constraint_functions=core.constraint_functions,
        processed_constraints=core.processed_constraints,
        constraint_plan=routing.plan,
        grids=simulate_grids,
        state_action_space=create_state_action_space(
            variables=simulation_variables, grids=simulate_grids
        ),
        # Only demanded composition action queries need integration banks in the forward
        # phase.
        current_iid_plans=frozendict({}),
        current_iid_draw_plan=draw_plan,
    )
    programs = build_simulation_programs(
        # Ordinary replay supplies the solve-state roster plus actual carried law
        # inputs. Composition action queries retain the complete simulate-state context
        # above, so a carried callback reads its actual mapped coordinates.
        context=dataclass_replace(
            simulation_context, state_action_space=state_action_space
        ),
        Q_and_F_functions=Q_and_F_functions,
        per_agent_decisions=per_agent_decisions,
        per_agent_transitions=next_state_build.per_agent_by_period,
        per_agent_route=per_agent_route,
        simulation_state_names=simulation_variables.state_names,
        active_periods=tuple(simulated_periods[regime_name]),
        has_gated_edges=bool(law.gated_edges),
        type_local_Q_and_F_functions=type_local_Q_and_F_functions,
        type_local_per_agent_decisions=type_local_per_agent_decisions,
    )

    phase = SimulationPhase(
        constraint_order=constraint_order,
        current_iid_draw_plan=draw_plan,
        _variables=simulation_variables,
        grids=simulate_grids,
        grids_by_period=_grids_by_period(
            regime_name=regime_name,
            grids=simulate_grids,
            grid_schedule=grid_schedule,
            periods=tuple(simulation_active_periods),
        ),
        node_only_process_values=_node_only_process_values(
            regime_name=regime_name,
            user_regime=user_regime,
            resources=egm_policy_read.resources_target,
            state_action_space=state_action_space,
            grids=simulate_grids,
        )
        if isinstance(egm_policy_read, EGMPolicyRead | NBEGMPolicyRead)
        else frozendict({}),
        carried_only_state_names=frozenset(carried_grids),
        functions=published_simulate_functions,
        constraints=published_simulate_constraints,
        post_decision_bounds=post_decision_bounds,
        feasibility_pools_by_period=cast(
            "FeasibilityPoolsByPeriod",
            resolve_periodized_pools_by_period(
                functions=simulate_functions,
                constraints=constraints,
                periods=tuple(simulation_active_periods),
            ),
        ),
        age_specialized_function_names=age_specialized_function_names,
        transitions=core.transitions,
        reachability=simulation_reachability,
        transition_plans=core.transition_plans,
        compute_regime_transition_probs=compute_regime_transition_probs,
        validation_regime_transition_probs=realized_validation_probs,
        # A source standing at `period` reads the edges folding at `period + 1`,
        # the same selection the period's Q_and_F was built from, so the channel
        # names exactly the regimes that period's readers interpolate.
        edge_reference_regimes_by_period=frozendict(
            {
                step: tuple(
                    by_position(
                        items=_edge_reference_regimes(
                            law=law,
                            targets=tuple(
                                target
                                for target in simulation_reachability.regime_names_by_id
                                if target in gated_continuations
                                and step + 1 in gated_continuations[target].by_period
                            ),
                        ),
                        position=regime_names_to_ids.__getitem__,
                    )
                )
                for step, func in per_agent_decisions.items()
                if EDGE_REF_V_ARG in get_union_of_args(func)
            }
        ),
        Q_and_F=pointwise_Q_and_F,
        next_state=next_state,
        programs=programs,
        egm_policy_read=egm_policy_read,
        external_replay_route=external_replay_route,
        replay_unsupported=replay_unsupported,
    )
    return _SimulationBuild(
        phase=phase,
        context=(
            dataclass_replace(
                simulation_context,
                Q_and_F_functions=frozendict(
                    {**Q_and_F_functions, **query_Q_and_F_functions}
                ),
            )
            if query_Q_and_F_functions
            else simulation_context
        ),
    )


def _regime_has_unread_process_state(v_interpolation_info: VInterpolationInfo) -> bool:
    """Whether a process state's rows cannot be blended at a simulated value.

    A process is stored among the node-valued discrete states, so its policy
    row is a discrete axis, and its simulation transition may draw a value
    between nodes. The policy read blends the two bracketing node rows linearly
    in the node coordinate, the rule the process's transition weights follow
    off node. That needs nodes fixed at build time, and an unconditioned law:
    a state-conditioned process computes its weights directly at the value.
    """
    return any(
        isinstance(grid, _ContinuousStochasticProcess)
        and (not grid.is_fully_specified or grid.state_conditioned is not None)
        for grid in v_interpolation_info.discrete_states.values()
    )


def _regime_has_passive_state(
    *, v_interpolation_info: VInterpolationInfo, euler_state_name: StateName
) -> bool:
    """Whether the regime carries a passive continuous state.

    Every continuous state other than the Euler state is passive; the DC-EGM
    policy row is conditional on each passive node, so blending rows across the
    passive axis is only branch-faithful where no envelope switch lies between.
    """
    return any(
        name != euler_state_name for name in v_interpolation_info.continuous_states
    )


def _fail_if_solver_cannot_consume_transition_local_lotteries(
    *,
    target_order: tuple[RegimeName, ...],
    solver: Solver,
    regime_name: RegimeName,
    transition_plans: TargetTransitionPlans,
) -> None:
    """Reject a solver that would ignore transition-local lottery axes."""
    lotteries = tuple(
        (target, name)
        for target in target_order
        if (plan := transition_plans.get(target)) is not None
        for name in plan.lottery_order
        if plan.lotteries[name].lifetime is LotteryLifetime.TRANSITION_LOCAL
        and plan.lotteries[name].support_origin
        not in solver.transition_local_lottery_origins
    )
    if not lotteries:
        return
    rendered = ", ".join(
        f"{regime_name} -> {target}: {name!r}" for target, name in lotteries
    )
    raise ModelInitializationError(
        f"{type(solver).__name__.removeprefix('_Bound')} cannot solve regime "
        f"'{regime_name}' with transition-local JointTransition lotteries "
        f"({rendered}). This solver does not enumerate those post-action lottery "
        "nodes in its continuation kernel; use GridSearch until that solver "
        "declares and implements this capability."
    )


@dataclass(frozen=True, kw_only=True)
class _PhaseFunctionPartition:
    """One phase's user functions split by what `_process_regime_core` does next."""

    next_regime_cells_by_target: frozendict[
        RegimeName, UserFunction | _CoarseTransitionCell
    ]
    """Per-target `next_regime` cells, lifted out of the transition bundles."""

    flat_nested_transitions: frozendict[QualifiedName, UserFunction]
    """State laws only (no `next_regime`), flattened to qualified names."""

    stochastic_transition_functions: frozendict[str, UserFunction]
    """State laws whose target state is stochastic."""

    deterministic_transition_functions: frozendict[str, UserFunction]
    """State laws whose target state is deterministic."""

    deterministic_functions: frozendict[str, UserFunction]
    """Everything else: ordinary functions and constraints."""


def _partition_phase_functions(
    *,
    nested_transitions: _TransitionBundles,
    functions: frozendict[FunctionName, UserFunction],
    constraints: ProcessedConstraintsMapping,
    state_transitions: frozendict[StateName, _PhaseStateTransition],
    variables: Variables,
) -> _PhaseFunctionPartition:
    """Split a phase's functions into the four groups processed differently.

    Extracted from `_process_regime_core` purely to keep that function under the
    statement ceiling; the grouping is unchanged. `all_functions` and the
    stochastic-name set stay local because nothing downstream reads them.

    Args:
        nested_transitions: Per-target transition bundles.
        functions: The phase's auxiliary functions.
        constraints: The phase's normalized constraints.
        state_transitions: The regime's declared state transitions.
        variables: The regime's variables, used to decide stochasticity.

    Returns:
        The four function groups plus the per-target `next_regime` cells.

    """
    # A constraint cannot annotate itself: the DAG requires every consumer of a
    # value to annotate it as its producer returns it, and only the regime's own
    # functions know whether a name is continuous or an integer-coded state.
    # Everything below this point sees ordinary annotated callables.
    constraint_functions = {
        name: as_constraint_function(
            constraint=constraint, pool=functions, roles=variable_roles(variables)
        )
        for name, constraint in constraints.items()
    }

    # The canonical regime transition rides in the bundles as each target's
    # `"next_regime"` cell. Cells are not state laws: split them off before
    # the flat-namespace processing, dropping bundles that held nothing else
    # so the per-target `transitions` mapping keys exactly the targets with
    # at least one state law (the period-target enumeration reads those
    # keys).
    next_regime_cells_by_target: dict[
        RegimeName, UserFunction | _CoarseTransitionCell
    ] = {}
    state_law_bundles: dict[
        RegimeName, frozendict[TransitionFunctionName, UserFunction]
    ] = {}
    for target_regime_name, bundle in nested_transitions.items():
        if "next_regime" in bundle:
            next_regime_cells_by_target[target_regime_name] = bundle["next_regime"]
        laws = frozendict(
            {
                law_name: cast("UserFunction", law)
                for law_name, law in bundle.items()
                if law_name != "next_regime"
            }
        )
        if laws:
            state_law_bundles[target_regime_name] = laws

    flat_nested_transitions = flatten_regime_namespace(frozendict(state_law_bundles))

    all_functions: dict[str, UserFunction] = {
        **functions,
        **constraint_functions,
        **flat_nested_transitions,
    }

    stochastic_transition_names = _get_stochastic_transition_names(
        state_transitions=state_transitions, variables=variables
    )

    stochastic_transition_functions = {
        func_name: func
        for func_name, func in flat_nested_transitions.items()
        if tree_path_from_qname(func_name)[-1] in stochastic_transition_names
    }

    deterministic_transition_functions = {
        func_name: func
        for func_name, func in all_functions.items()
        if func_name in flat_nested_transitions
        and func_name not in stochastic_transition_functions
    }

    deterministic_functions = {
        func_name: func
        for func_name, func in all_functions.items()
        if func_name not in stochastic_transition_functions
        and func_name not in deterministic_transition_functions
    }

    return _PhaseFunctionPartition(
        next_regime_cells_by_target=frozendict(next_regime_cells_by_target),
        flat_nested_transitions=flat_nested_transitions,
        stochastic_transition_functions=frozendict(stochastic_transition_functions),
        deterministic_transition_functions=frozendict(
            deterministic_transition_functions
        ),
        deterministic_functions=frozendict(deterministic_functions),
    )


def _process_regime_core(
    *,
    carried_order: frozendict[RegimeName, tuple[StateName, ...]],
    members: tuple[str, ...],
    source_regime_name: RegimeName,
    functions: frozendict[FunctionName, UserFunction],
    constraints: ProcessedConstraintsMapping,
    evaluated_constraint_names: tuple[FunctionName, ...],
    koopmans_aggregator: UserFunction | frozendict[str, UserFunction] | None,
    objective_aggregator: UserFunction | None,
    state_transitions: frozendict[StateName, _PhaseStateTransition],
    markov_draw_laws: frozendict[StateName, StochasticTransition],
    joint_transitions: frozendict[RegimeName, frozendict[str, JointTransition]],
    nested_transitions: _TransitionBundles,
    all_grids: frozendict[RegimeName, frozendict[StateOrActionName, Grid]],
    state_grids: frozendict[RegimeName, frozendict[StateName, Grid]],
    state_order_by_regime: frozendict[RegimeName, tuple[StateName, ...]],
    regime_params_template: RegimeParamsTemplate,
    edge_params_template: EdgeParamsTemplate,
    variables: Variables,
    post_decision_order: tuple[StateName, ...] = (),
    post_decision_shocks: frozendict[StateName, _IIDProcess] = frozendict({}),
    phase_reachability: PhaseReachability,
    phase_name: PhaseName,
    scalar_query_model: ScalarEGMQueryModel
    | DCEGMQueryModel
    | NBEGMQueryModel
    | None = None,
) -> _CoreResult:
    """Process one phase's regime functions and transitions.

    The caller supplies phase-resolved inputs (a slice of the regime's
    `PhasedRegimeSpec`, possibly augmented): rename params to qualified names,
    classify and process transitions.

    Args:
        source_regime_name: The name of the regime being processed (the
            transition SOURCE).
        functions: Phase-resolved regime functions for this build.
        constraints: Phase-resolved normalized constraints.
        evaluated_constraint_names: Names whose callables remain in the numerical
            feasibility kernel after routing.
        koopmans_aggregator: The regime's Bellman aggregator, each member's in
            member order when it is keyed by member, or `None` in a terminal
            regime.
        objective_aggregator: The aggregator the actions are chosen with, or
            `None` when the Bellman aggregator also chooses.
        state_transitions: This phase's `state_transitions` slice, used to
            detect per-target dicts and stochastic transitions.
        markov_draw_laws: Markov laws declared once for every target, by state;
            the source of a Markov draw toward a target that does not carry the
            state.
        nested_transitions: Per-target transition bundles for internal
            processing.
        all_grids: Immutable mapping of regime names to Grid spec objects.
        state_grids: Immutable mapping of regime names to their state grids.
        state_order_by_regime: Each regime's states in the order of its value
            array's axes.
        regime_params_template: The regime's parameter template.
        variables: States and actions of the regime with kind/topology/process tags.
        post_decision_shocks: The post-decision shocks of this regime. They are no
            states of the regime; a law that reads one's draw takes it from its
            nodes as a transition-local lottery, which simulation draws from the
            shock's law unless its process asks for its nodes.
        phase_reachability: This phase's static regime graph, the sole source
            of which targets need a continuation built.
        phase_name: Phase being built. Only the solution phase reads a target's
            value function, so only there does a declared entry law into a
            process have to be split into node indices plus weights; simulation
            stores the process's physical value and takes the declared one
            directly.

    Returns:
        Core processing result with functions, constraints, transitions, stochastic
        transition names, and the next_regime function.

    """
    flat_grids = flatten_regime_namespace(all_grids)
    normalized_constraints = frozendict(constraints)

    # The canonical regime transition rides in the bundles as each target's
    # `"next_regime"` cell. Cells are not state laws: split them off before
    # the flat-namespace processing, dropping bundles that held nothing else
    # so the per-target `transitions` mapping keys exactly the targets with
    # at least one state law (the period-target enumeration reads those
    # keys).
    partition = _partition_phase_functions(
        nested_transitions=nested_transitions,
        functions=functions,
        constraints=normalized_constraints,
        state_transitions=state_transitions,
        variables=variables,
    )
    next_regime_cells_by_target = partition.next_regime_cells_by_target
    flat_nested_transitions = partition.flat_nested_transitions
    stochastic_transition_functions = partition.stochastic_transition_functions
    deterministic_transition_functions = partition.deterministic_transition_functions
    deterministic_functions = partition.deterministic_functions

    processed_functions: dict[str, EconFunction] = {}

    for func_name, func in deterministic_functions.items():
        # `_process_one_function` (not a bare `_rename_params_to_qnames`) so an
        # `AgeSpecializedFunction` is wrapped into the `_SpecializedEconFunction`
        # marker the per-period builders (and `resolve_periodized_nodes`)
        # resolve; a plain function is renamed identically. A cascade merge onto
        # the collective-port function loop had dropped this call site, leaving
        # age-specialized deterministic functions unwrapped (they then reached
        # `jax.jit(...).lower()` as a bare `(*args, **kwargs)` marker).
        processed_functions[func_name] = (
            scalar_query_model.functions[func_name]
            if scalar_query_model is not None
            and func_name in scalar_query_model.functions
            else _process_one_function(
                func=func,
                regime_params_template=regime_params_template,
                param_key=func_name,
            )
        )

    for func_name, func in deterministic_transition_functions.items():
        names_key = _extract_template_names_key(
            func_name=func_name, regime_params_template=regime_params_template
        )
        processed_functions[func_name] = _as_next_state_role(
            func=_rename_params_to_qnames(
                func=func,
                regime_params_template=regime_params_template,
                param_key=func_name,
                names_key=names_key,
            ),
            grid=flat_grids.get(_target_state_qname(func_name)),
        )

    original_lottery_layouts: dict[str, OriginalLotteryLayout] = {}
    for func_name, func in stochastic_transition_functions.items():
        _fail_if_a_markov_law_names_a_continuous_state(
            func_name=func_name,
            grid=flat_grids[_target_state_qname(func_name)],
            state_transitions=state_transitions,
            source_regime_name=source_regime_name,
        )
        processed_functions[f"weight_{func_name}"] = _rename_params_to_qnames(
            func=func,
            regime_params_template=regime_params_template,
            param_key=func_name,
            names_key=_extract_template_names_key(
                func_name=func_name, regime_params_template=regime_params_template
            ),
        )
        wrapped = (
            getattr(func.func, "__wrapped__", None)
            if isinstance(func, StochasticTransition)
            else None
        )
        if inspect.ismethod(wrapped) and isinstance(
            wrapped.__self__, FixedComponentLaw
        ):
            original = wrapped.__self__.original_layout
            original_lottery_layouts[func_name] = dataclass_replace(
                original,
                probabilities=_rename_params_to_qnames(
                    func=original.probabilities,
                    regime_params_template=regime_params_template,
                    param_key=func_name,
                    names_key=_extract_template_names_key(
                        func_name=func_name,
                        regime_params_template=regime_params_template,
                    ),
                ),
            )
        processed_functions[func_name] = _get_discrete_markov_next_function(
            func=func,
            grid=flat_grids[_target_state_qname(func_name)].to_jax(),
        )

    # Transitions of continuous stochastic processes bypass the stub pipeline
    # entirely. Build weight and next functions for every graph-retained
    # continuation target's state grid. Scope to the phase reachability graph's
    # retained targets for this source — not to whichever targets happen to
    # have a non-process law bundle — so a target reached solely by carrying
    # a shared process state (no other law) still gets its intrinsic
    # process transition synthesized. Read the process names off the target's
    # own states rather than the source's variables: an IID process the source
    # does not carry is entered at its unconditional law, so it needs its
    # intrinsic transition built here too. Read *states* rather than every grid:
    # a process declared as an action is chosen inside the target's own period
    # and has no axis in that regime's value function, so there is nothing for
    # a source to place a next-period value on.
    continuation_targets = phase_reachability.union_targets(source=source_regime_name)
    target_process_grids: dict[
        tuple[RegimeName, ProcessName], _ContinuousStochasticProcess
    ] = {
        (user_regime, process): grid
        for user_regime, grids in state_grids.items()
        if user_regime in continuation_targets
        for process, grid in grids.items()
        if isinstance(grid, _ContinuousStochasticProcess)
    }
    # A process the source carries is transitioned from its current value. One
    # it does not carry is entered at its own law -- unless the source declared
    # an explicit entry law for it, which is the more specific statement and
    # wins.
    carried_processes = set(variables.process_names)
    # Compiled before the entry laws are synthesized, because a joint output is
    # a declared entry law for its target state: it names a physical value the
    # source hands over, and the process's value function is stored on nodes, so
    # that value needs the same split into node-basis weights a hand-written
    # entry law gets. Its DAG node has to exist before the split reads it.
    joint_functions, joint_transition_keys = _process_joint_transitions(
        joint_transitions=joint_transitions,
        processed_functions=frozendict(processed_functions),
        regime_params_template=regime_params_template,
        flat_grids=flat_grids,
    )
    processed_functions |= joint_functions
    # A joint output is a declared law whether or not the source carries the
    # process: it names the physical value the correlated draw lands on, which
    # is the more specific statement and displaces the process's own intrinsic
    # law. A hand-written entry law only applies where there is no handoff.
    explicit_entry_process_grids = {
        (user_regime, process): grid
        for (user_regime, process), grid in target_process_grids.items()
        if f"{user_regime}__next_{process}" in joint_transition_keys
        or (
            process not in carried_processes
            and f"{user_regime}__next_{process}" in flat_nested_transitions
        )
    }
    # Only the solution phase indexes the target's value function, so only there
    # is the declared physical value split into node indices plus weights.
    # Simulation stores the process's physical value, so the declared law is
    # exactly what the state should take and passes through untouched.
    split_entry_process_grids = (
        explicit_entry_process_grids if phase_name == "solution" else {}
    )
    target_process_grids = {
        key: grid
        for key, grid in target_process_grids.items()
        if key not in explicit_entry_process_grids
    }
    # Only a process whose row depends on no current value can be entered
    # without a handoff, which `_state_handoff_errors` has already enforced --
    # an unconditioned IID process and nothing else. An AR(1) reads the previous
    # value and a state-conditioned process reads the time-t conditioner, so
    # both are refused there and never reach this point.
    #
    # One condition still bounds this and must be added as it becomes
    # expressible, because entry builds a next-state and a weight function and
    # so commits to both an axis and a distribution:
    #
    # - **storage.** A process integrated out of the value function rather than
    #   stored on one must be excluded, or entry reintroduces exactly the axis
    #   its treatment removes -- it needs no entry law for the same reason it
    #   needs no handoff.
    entered_process_grids = {
        key: grid
        for key, grid in target_process_grids.items()
        if key[1] not in carried_processes and isinstance(grid, _IIDProcess)
    }
    carried_process_grids = {
        key: grid
        for key, grid in target_process_grids.items()
        if key[1] in carried_processes
    }
    processed_functions |= (
        {
            f"weight_{user_regime}__next_{process}": _get_weights_func_for_process(
                # A state-conditioned process resolves `state_conditioned.on`
                # against the regime's own grids; without them the lookup finds
                # nothing and the build fails with a misleading "must name a
                # DiscreteGrid" error.
                name=process,
                grid=grid,
                grids=all_grids[user_regime],
                clip_coordinate=phase_name == "simulation"
                and grid.simulated_draws == "nodes",
                source_grid=all_grids[source_regime_name].get(process),
                params_regime=user_regime,
            )
            for (user_regime, process), grid in carried_process_grids.items()
        }
        | {
            f"{user_regime}__next_{process}": _get_next_for_process(grid=grid.to_jax())
            for (user_regime, process), grid in (
                carried_process_grids | entered_process_grids
            ).items()
        }
        | {
            f"weight_{user_regime}__next_{process}": _get_entry_weights_for_process(
                name=process, grid=grid, params_regime=user_regime
            )
            for (user_regime, process), grid in entered_process_grids.items()
        }
        # A declared entry law names a physical value, and it keeps naming it:
        # the public `next_<state>` stays the user's law, so any other law may
        # consume it exactly as it consumes any deterministic transition. What
        # the target's discrete value function additionally needs -- the node
        # axis to interpolate over -- is a *separate* object under a private
        # name, and the weights placing the declared value on that axis name the
        # public producer rather than closing over the law themselves.
        | {
            f"weight_{user_regime}__next_{process}": (
                _get_explicit_entry_weights_for_process(
                    grid=grid,
                    entry_law=processed_functions[f"{user_regime}__next_{process}"],
                    physical_name=f"next_{process}",
                    target=user_regime,
                    state_name=process,
                )
            )
            for (user_regime, process), grid in split_entry_process_grids.items()
        }
    )

    # A law toward a target may read the draw of a random state the source
    # carries but the target does not: a process, or a Markov state. The draw
    # then exists only inside the transition: it is taken from the source's law
    # at the source's current value, consumed by the target's laws, and not
    # persisted, because the target has no axis to store it on.
    reads_by_law = _reads_by_target_law(
        flat_nested_transitions=flat_nested_transitions,
        functions=frozendict(processed_functions),
        continuation_targets=continuation_targets,
    )
    source_draw_grids = _source_draws_read_by_target_laws(
        flat_nested_transitions=flat_nested_transitions,
        reads_by_law=reads_by_law,
        # `state_grids` only enumerates the source's states; the law comes from
        # `all_grids`, which carries the active phase's declaration of each one.
        source_random_grids=frozendict(
            {
                state: all_grids[source_regime_name][state]
                for state, grid in state_grids[source_regime_name].items()
                if (
                    state in carried_processes
                    and isinstance(grid, _ContinuousStochasticProcess)
                )
                or state in markov_draw_laws
            }
            | dict(post_decision_shocks)
        ),
        state_grids=state_grids,
    )
    _fail_if_a_law_reads_a_draw_the_edge_lacks(
        source_regime_name=source_regime_name,
        reads_by_law=reads_by_law,
        state_grids=state_grids,
        source_draws=frozenset(source_draw_grids),
    )
    source_draw_functions, source_draw_keys = _source_draw_functions(
        source_draw_grids=source_draw_grids,
        source_grids=all_grids[source_regime_name],
        post_decision_shocks=post_decision_shocks,
        markov_draw_laws=markov_draw_laws,
        regime_params_template=regime_params_template,
    )
    processed_functions |= source_draw_functions

    # This pool is only for lookup. Each transition plan owns its lottery axes.
    process_transition_keys = {
        f"{user_regime}__next_{process}"
        for user_regime, process in target_process_grids.keys()
        | split_entry_process_grids.keys()
    }
    internal_transition = {
        func_name: processed_functions[func_name]
        for func_name in flat_nested_transitions
    } | {
        key: processed_functions[key]
        for key in (*process_transition_keys, *joint_transition_keys, *source_draw_keys)
    }

    all_constraint_functions: ConstraintFunctionsMapping = frozendict(
        {func_name: processed_functions[func_name] for func_name in constraints}
    )
    evaluated_constraints: ConstraintFunctionsMapping = frozendict(
        {name: all_constraint_functions[name] for name in evaluated_constraint_names}
    )
    excluded_from_functions = (
        set(flat_nested_transitions)
        | set(constraints)
        | set(process_transition_keys)
        | set(joint_transition_keys)
        | set(source_draw_keys)
    )
    phase_functions = frozendict(
        {
            **{
                func_name: processed_functions[func_name]
                for func_name in processed_functions
                if func_name not in excluded_from_functions
            },
            **(
                {}
                if scalar_query_model is None
                else {"koopmans_aggregator": scalar_query_model.koopmans_aggregator}
            ),
        }
    )

    transitions = unflatten_regime_namespace(frozendict(internal_transition))

    transition_plans = _build_transition_plans(
        carried_order=carried_order,
        source_regime_name=source_regime_name,
        transitions=transitions,
        processed_functions=frozendict(processed_functions),
        all_grids=all_grids,
        entered_processes=frozenset(entered_process_grids),
        explicit_entry_processes=frozenset(split_entry_process_grids),
        support_index_processes=frozenset(
            (*carried_process_grids, *entered_process_grids)
        ),
        joint_transitions=joint_transitions,
        state_order_by_regime=state_order_by_regime,
        phase_name=phase_name,
        original_lottery_layouts=frozendict(original_lottery_layouts),
        source_order=(*variables.state_names, *post_decision_order),
        source_draws=frozenset(source_draw_grids),
        post_decision_shocks=post_decision_shocks,
    )

    fail_if_transition_namespaces_are_mixed(
        source_regime_name=source_regime_name,
        transitions=transitions,
        transition_plans=transition_plans,
        processed_functions=frozendict(processed_functions),
        all_grids=all_grids,
    )

    next_regime_func, next_regime_cells = _process_next_regime_cells(
        next_regime_cells_by_target=next_regime_cells_by_target,
        edge_params_template=edge_params_template,
    )

    processed_koopmans_aggregator = (
        scalar_query_model.koopmans_aggregator
        if scalar_query_model is not None
        else None
        if koopmans_aggregator is None
        else get_member_aggregator(
            aggregators=tuple(
                _process_one_function(
                    func=koopmans_aggregator[member],
                    regime_params_template=regime_params_template,
                    param_key=member_name(base="koopmans_aggregator", member=member),
                )
                for member in members
            )
        )
        if isinstance(koopmans_aggregator, Mapping)
        else _process_one_function(
            func=koopmans_aggregator,
            regime_params_template=regime_params_template,
            param_key="koopmans_aggregator",
        )
    )
    # An objective aggregator reads its params from the Koopmans namespace too.
    processed_objective_aggregator = (
        None
        if objective_aggregator is None
        else _process_one_function(
            func=objective_aggregator,
            regime_params_template=regime_params_template,
            param_key="koopmans_aggregator",
        )
    )

    return _CoreResult(
        functions=phase_functions,
        constraints=evaluated_constraints,
        constraint_functions=all_constraint_functions,
        processed_constraints=normalized_constraints,
        transitions=transitions,
        transition_plans=transition_plans,
        next_regime_func=next_regime_func,
        next_regime_cells=next_regime_cells,
        koopmans_aggregator=processed_koopmans_aggregator,
        objective_aggregator=processed_objective_aggregator,
    )


def _process_joint_transitions(
    *,
    joint_transitions: frozendict[RegimeName, frozendict[str, JointTransition]],
    processed_functions: frozendict[str, EconFunction],
    regime_params_template: RegimeParamsTemplate,
    flat_grids: frozendict[str, Grid],
) -> tuple[frozendict[str, EconFunction], frozenset[str]]:
    """Compile joint kernels into target-local DAG nodes and output laws.

    The probabilities and each output take their role's kind where the engine
    receives them, so a kernel may return integer weights or a constant `1`.

    Returns the compiled functions to add to `processed_functions`, and the keys
    of those that belong to the target's transition bundle.
    """
    added: dict[str, EconFunction] = {}
    transition_keys: set[str] = set()
    for target, kernels in joint_transitions.items():
        for kernel_name, kernel in kernels.items():
            axis_name = qname_from_tree_path((target, kernel_name))
            support_name = qname_from_tree_path((target, f"support_{kernel_name}"))
            added[axis_name] = _joint_support_indices(kernel.support_size)
            node_annotation = _joint_node_annotation(
                kernel_name=kernel_name,
                kernel=kernel,
                functions=processed_functions | added,
            )

            support_provider = (
                cast("UserFunction", kernel.support)
                if callable(kernel.support)
                else _literal_joint_support(
                    # Already frozen on construction; freezing again types it.
                    support=freeze_joint_support(kernel.support),
                    node_annotation=node_annotation,
                )
            )
            added[support_name] = _process_one_function(
                func=support_provider,
                regime_params_template=regime_params_template,
                param_key=qname_from_tree_path((target, kernel_name, "support")),
            )
            added[f"weight_{axis_name}"] = in_role(
                func=_rename_params_to_qnames(
                    func=kernel.probabilities,
                    regime_params_template=regime_params_template,
                    param_key=qname_from_tree_path(
                        (target, kernel_name, "probabilities")
                    ),
                ),
                role=OutputRole.FLOAT,
                kind="Law",
            )
            transition_keys.update((axis_name, support_name))

            for state_name in kernel.output_order:
                output = kernel.outputs[state_name]
                output_name = qname_from_tree_path((target, f"next_{state_name}"))
                added[output_name] = _as_next_state_role(
                    func=_rename_params_to_qnames(
                        func=output,
                        regime_params_template=regime_params_template,
                        param_key=output_name,
                    ),
                    grid=flat_grids.get(qname_from_tree_path((target, state_name))),
                )
                transition_keys.add(output_name)
    return frozendict(added), frozenset(transition_keys)


def _source_draws_read_by_target_laws(
    *,
    flat_nested_transitions: frozendict[str, UserFunction],
    reads_by_law: frozendict[str, frozenset[str]],
    source_random_grids: frozendict[StateName, Grid],
    state_grids: frozendict[RegimeName, frozendict[StateName, Grid]],
) -> frozendict[tuple[RegimeName, StateName], Grid]:
    """Find the source's random states whose draw a law toward a non-carrier reads.

    A random state is a process or a Markov state. A target that carries the
    state receives its draw as a persisted lottery, and a target with its own law
    for `next_<state>` names the value itself; neither needs a draw here. Every
    other target whose laws read `next_<state>`, directly or through regime
    functions, needs the draw taken from the source's law inside the transition.

    Returns:
        The source state's grid, keyed by `(target, state)`.

    """
    reads_by_target: dict[RegimeName, set[str]] = {}
    for qname, reads in reads_by_law.items():
        reads_by_target.setdefault(tree_path_from_qname(qname)[0], set()).update(reads)
    draws: dict[tuple[RegimeName, StateName], Grid] = {}
    for target, reads in sorted(reads_by_target.items()):
        for state, grid in source_random_grids.items():
            if (
                state not in state_grids.get(target, {})
                and f"{target}__next_{state}" not in flat_nested_transitions
                and f"next_{state}" in reads
            ):
                draws[(target, state)] = grid
    return frozendict(draws)


def _source_draw_functions(
    *,
    source_draw_grids: frozendict[tuple[RegimeName, StateName], Grid],
    source_grids: frozendict[StateOrActionName, Grid],
    markov_draw_laws: frozendict[StateName, StochasticTransition],
    regime_params_template: RegimeParamsTemplate,
    post_decision_shocks: frozendict[StateName, _IIDProcess] = frozendict({}),
) -> tuple[frozendict[str, EconFunction], tuple[str, ...]]:
    """Add each transition-local draw's node axis, support and weights.

    The axis enumerates the draw's support, the support provider gives the node
    values, and the weights are the source's law at the source's current value:

    - a process: its nodes, and its transition row;
    - a post-decision shock: its nodes, and its unconditional weights, since
      the source holds no current value of it;
    - a Markov state: its codes, and the probabilities of its law declared once
      for every target, with that law's parameters.

    Returns the functions to add to the processed functions, and the keys of the
    axis and support functions, which belong to the target's transition bundle.
    """
    added: tuple[tuple[str, EconFunction], ...] = ()
    keys: tuple[str, ...] = ()
    for (target, state), grid in source_draw_grids.items():
        axis_name = f"{target}__next_{state}"
        support_name = f"{target}__support_next_{state}"
        if isinstance(grid, _ContinuousStochasticProcess):
            axis = _joint_support_indices(grid.n_points)
            support = _get_source_process_nodes(name=state, grid=grid)
            weights = (
                _get_entry_weights_for_process(
                    name=state, grid=post_decision_shocks[state]
                )
                if state in post_decision_shocks
                else _get_weights_func_for_process(
                    name=state, grid=grid, grids=source_grids
                )
            )
        else:
            codes = cast("DiscreteGrid", grid).to_jax()
            axis = _joint_support_indices(codes.shape[0])
            support = _literal_joint_support(
                support=codes, node_annotation="DiscreteState"
            )
            weights = _rename_params_to_qnames(
                func=markov_draw_laws[state],
                regime_params_template=regime_params_template,
                param_key=axis_name,
                names_key=_extract_template_names_key(
                    func_name=axis_name, regime_params_template=regime_params_template
                ),
            )
        added = (
            *added,
            (axis_name, axis),
            (support_name, support),
            (f"weight_{axis_name}", weights),
        )
        keys = (*keys, axis_name, support_name)
    return frozendict(added), keys


def _reads_by_target_law(
    *,
    flat_nested_transitions: frozendict[str, UserFunction],
    functions: frozendict[str, UserFunction],
    continuation_targets: tuple[RegimeName, ...],
) -> frozendict[str, frozenset[str]]:
    """Collect the names each law toward a continuation target reads.

    Keyed by the law's qualified name; reads go through `functions`.
    """
    return frozendict(
        {
            qname: _names_read_by(roots=(law,), functions=functions)
            for qname, law in flat_nested_transitions.items()
            if tree_path_from_qname(qname)[0] in continuation_targets
        }
    )


def _names_read_by(
    *, roots: tuple[UserFunction, ...], functions: frozendict[str, UserFunction]
) -> frozenset[str]:
    """Collect every argument name `roots` read, through `functions`."""
    reads: set[str] = set()
    frontier = list(roots)
    while frontier:
        for arg in get_annotations(frontier.pop()):
            if arg == "return" or arg in reads:
                continue
            reads.add(arg)
            if arg in functions:
                frontier.append(functions[arg])
    return frozenset(reads)


def _get_source_process_nodes(
    *, name: ProcessName, grid: _ContinuousStochasticProcess
) -> Callable[..., FloatND]:
    """Get the provider of a source process's nodes, the support of its draw."""
    if grid.params_to_pass_at_runtime:
        fixed_params = dict(grid.params)
        runtime_param_names = {
            qname_from_tree_path((name, p)): p for p in grid.params_to_pass_at_runtime
        }

        @with_signature(
            args=dict.fromkeys(runtime_param_names, "FloatND"),
            return_annotation="ContinuousState",
            enforce=False,
        )
        def nodes_runtime(*a: FloatND, **kwargs: FloatND) -> Float1D:  # noqa: ARG001
            process_kw: dict[str, FloatND | IntND] = {
                **fixed_params,
                **{raw: kwargs[qn] for qn, raw in runtime_param_names.items()},
            }
            return grid.compute_gridpoints(**process_kw)

        return nodes_runtime

    gridpoints = grid.get_gridpoints()

    @with_signature(args={}, return_annotation="ContinuousState", enforce=False)
    def nodes(*args: FloatND, **kwargs: FloatND) -> Float1D:  # noqa: ARG001
        return gridpoints

    return nodes


def _joint_support_indices(support_size: int) -> EconFunction:
    """Return the internal node-index axis of one finite joint support."""

    @with_signature(args={}, return_annotation="Int1D")
    def indices() -> Int1D:
        return jnp.arange(support_size, dtype=jnp.int32)

    return cast("EconFunction", indices)


def _joint_node_annotation(
    *,
    kernel_name: str,
    kernel: JointTransition,
    functions: frozendict[str, UserFunction],
) -> str:
    """Return the common annotation under which the output DAG reads a node.

    A joint output may read its node through ordinary helpers.  The sampled
    node's synthetic DAG function must therefore carry the annotation used by
    the entire reachable output closure, not only by the public output wrapper.

    A node that no function of the closure reads takes `Any`: nothing in the
    graph compares its annotation.

    Raises:
        ModelInitializationError: If the closure's functions annotate the node
            differently, or read it and none annotates it.
    """
    closure: frozendict[str, UserFunction] = frozendict(
        {f"outputs['{name}']": kernel.outputs[name] for name in kernel.outputs}
    )
    while added := frozendict(
        {
            arg_name: functions[arg_name]
            for func in closure.values()
            for arg_name in _argument_names(func)
            if arg_name in functions and arg_name not in closure
        }
    ):
        closure = frozendict({**closure, **added})
    readers = frozendict(
        {
            name: func
            for name, func in closure.items()
            if kernel_name in _argument_names(func)
        }
    )
    if not readers:
        return "Any"
    annotation = agreed_annotation(name=kernel_name, functions=readers)
    if annotation is None:
        msg = (
            f"Joint transition node '{kernel_name}' is read by "
            f"{', '.join(map(repr, readers))} and annotated by none; annotate it "
            "where it is read."
        )
        raise ModelInitializationError(msg)
    return annotation


def _argument_names(func: UserFunction) -> tuple[str, ...]:
    """Return the names a function reads, as the function graph sees them."""
    return tuple(
        name
        for name in ensure_annotations_are_strings(get_annotations(func))
        if name != "return"
    )


def _literal_joint_support(
    *, support: PytreeValue, node_annotation: str
) -> EconFunction:
    """Lift an immutable literal support pytree into the target-local DAG."""

    @with_signature(args={}, return_annotation=node_annotation)
    def provide() -> PytreeValue:
        return support

    return cast("EconFunction", provide)


def _continuous_post_decision_draw(
    *, process: _IIDProcess | None, phase_name: PhaseName
) -> _IIDProcess | None:
    """Return the post-decision shock a simulation draws from its law, else `None`.

    The nodes are the solve's integration rule. The draw enters only next period's
    state law, so simulation takes it from the continuous law unless the process
    asks for its nodes.
    """
    if (
        process is None
        or phase_name != "simulation"
        or process.simulated_draws == "nodes"
    ):
        return None
    return process


def _process_laws_without_node_coordinates(
    *,
    transitions: TransitionFunctionsMapping,
    all_grids: frozendict[RegimeName, frozendict[StateOrActionName, Grid]],
    joint_transitions: frozendict[RegimeName, frozendict[str, JointTransition]],
    source_draws: frozenset[tuple[RegimeName, ProcessName]],
    node_coordinate_processes: frozenset[tuple[RegimeName, ProcessName]],
) -> tuple[str, ...]:
    """Name each law into a continuous process that reads no node coordinate.

    The value function of such a target is stored on process nodes, so the
    solve-phase law must emit node indices or interpolation-basis weights. Joint
    kernels, their supports and draws from the source's process are lotteries,
    not laws into the target's process, and are skipped as
    `_build_transition_plans` skips them.
    """
    errors: list[str] = []
    for target in in_message_order(transitions):
        joint_kernels = joint_transitions.get(target, frozendict({}))
        grids = all_grids.get(target, frozendict({}))
        for next_state_name in in_message_order(transitions[target]):
            if next_state_name in joint_kernels or (
                next_state_name.startswith("support_")
                and next_state_name.removeprefix("support_") in joint_kernels
            ):
                continue
            if (target, next_state_name.removeprefix("next_")) in source_draws or (
                next_state_name.startswith("support_next_")
                and (target, next_state_name.removeprefix("support_next_"))
                in source_draws
            ):
                continue
            state_name = next_state_name.removeprefix("next_")
            if not isinstance(grids.get(state_name), _ContinuousStochasticProcess):
                continue
            if (target, state_name) in node_coordinate_processes:
                continue
            qualified_name = qname_from_tree_path((target, next_state_name))
            errors.append(
                f"The law {qualified_name} leads into stochastic process "
                f"{state_name} of regime {target}, whose value function is "
                "stored on process nodes, but it was not synthesized to emit "
                "node indices or interpolation-basis weights."
            )
    return tuple(errors)


def _build_transition_plans(
    *,
    carried_order: frozendict[RegimeName, tuple[StateName, ...]],
    source_regime_name: RegimeName,
    transitions: TransitionFunctionsMapping,
    processed_functions: frozendict[str, UserFunction],
    all_grids: frozendict[RegimeName, frozendict[StateOrActionName, Grid]],
    entered_processes: frozenset[tuple[RegimeName, ProcessName]],
    explicit_entry_processes: frozenset[tuple[RegimeName, ProcessName]],
    support_index_processes: frozenset[tuple[RegimeName, ProcessName]],
    joint_transitions: frozendict[RegimeName, frozendict[str, JointTransition]],
    state_order_by_regime: frozendict[RegimeName, tuple[StateName, ...]],
    phase_name: PhaseName,
    original_lottery_layouts: frozendict[str, OriginalLotteryLayout] = frozendict({}),
    source_order: tuple[StateName, ...] = (),
    source_draws: frozenset[tuple[RegimeName, ProcessName]] = frozenset(),
    post_decision_shocks: frozendict[StateName, _IIDProcess] = frozendict({}),
) -> TargetTransitionPlans:
    """Lower ordinary and joint declarations into complete target-edge plans.

    `state_order_by_regime` holds each regime's states in the order of its value
    array's axes; it orders the lotteries toward a target, see `_lottery_order`.

    `source_draws` names the `(target, process)` pairs whose draw is taken from
    the source's process inside the transition: a law toward `target` reads it,
    and `target` does not carry the process. Each is a transition-local lottery
    on the source's process nodes; a process in `post_decision_shocks` is no
    state of the source and supplies its nodes from there.

    Raises:
        ModelInitializationError: If a solve-phase law into a continuous process
            emits neither node indices nor interpolation-basis weights; one error
            names every such law, in name order.
    """
    if phase_name == "solution":
        unread = _process_laws_without_node_coordinates(
            transitions=transitions,
            all_grids=all_grids,
            joint_transitions=joint_transitions,
            source_draws=source_draws,
            node_coordinate_processes=support_index_processes
            | explicit_entry_processes,
        )
        if unread:
            raise ModelInitializationError(format_messages(unread))
    plans: dict[RegimeName, TargetTransitionPlan] = {}
    for target, bundle in transitions.items():
        lotteries: dict[str, TransitionLotteryInfo] = {}
        outputs: dict[StateName, TransitionOutputInfo] = {}
        joint_kernels = joint_transitions.get(target, frozendict({}))

        for next_state_name in bundle:
            joint_kernel = joint_kernels.get(next_state_name)
            if joint_kernel is not None:
                qualified_name = qname_from_tree_path((target, next_state_name))
                support_provider_name = f"support_{next_state_name}"
                weight_name = f"weight_{qualified_name}"
                lotteries[next_state_name] = TransitionLotteryInfo(
                    name=next_state_name,
                    qualified_name=qualified_name,
                    support_provider=bundle[support_provider_name],
                    support_signature=SupportSignature(size=joint_kernel.support_size),
                    probabilities=processed_functions[weight_name],
                    support_origin=SupportOrigin.DECLARED,
                    lifetime=LotteryLifetime.TRANSITION_LOCAL,
                    persisted_state=None,
                    support_params=ParameterBinding(
                        public_path=(
                            source_regime_name,
                            target,
                            next_state_name,
                            "support",
                        )
                    ),
                    probability_params=ParameterBinding(
                        public_path=(
                            source_regime_name,
                            target,
                            next_state_name,
                            "probabilities",
                        )
                    ),
                    weight_name=weight_name,
                    support_provider_name=support_provider_name,
                    node_annotation=_joint_node_annotation(
                        kernel_name=next_state_name,
                        kernel=joint_kernel,
                        functions=processed_functions,
                    ),
                )
                continue
            if (
                next_state_name.startswith("support_")
                and next_state_name.removeprefix("support_") in joint_kernels
            ):
                continue
            source_draw = (target, next_state_name.removeprefix("next_"))
            if source_draw in source_draws:
                qualified_name = qname_from_tree_path((target, next_state_name))
                support_provider_name = f"support_{next_state_name}"
                weight_name = f"weight_{qualified_name}"
                source_grid = (
                    post_decision_shocks[source_draw[1]]
                    if source_draw[1] in post_decision_shocks
                    else all_grids[source_regime_name][source_draw[1]]
                )
                is_process = isinstance(source_grid, _ContinuousStochasticProcess)
                lotteries[next_state_name] = TransitionLotteryInfo(
                    name=next_state_name,
                    qualified_name=qualified_name,
                    support_provider=bundle[support_provider_name],
                    support_signature=SupportSignature(
                        size=source_grid.n_points
                        if is_process
                        else cast("DiscreteGrid", source_grid).to_jax().shape[0]
                    ),
                    probabilities=processed_functions[weight_name],
                    support_origin=SupportOrigin.SOURCE_PROCESS,
                    lifetime=LotteryLifetime.TRANSITION_LOCAL,
                    persisted_state=None,
                    support_params=ParameterBinding(),
                    probability_params=ParameterBinding(
                        public_path=(source_regime_name, target, next_state_name)
                    ),
                    weight_name=weight_name,
                    support_provider_name=support_provider_name,
                    # The declared kind of the source's grid; a target that
                    # holds no grid for the state reads it from here.
                    node_annotation=role_alias(state=True, discrete=not is_process),
                    continuous_draw=_continuous_post_decision_draw(
                        process=post_decision_shocks.get(source_draw[1]),
                        phase_name=phase_name,
                    ),
                )
                continue
            if next_state_name.startswith("support_next_") and (
                (target, next_state_name.removeprefix("support_next_")) in source_draws
            ):
                continue

            state_name = next_state_name.removeprefix("next_")
            qualified_name = qname_from_tree_path((target, next_state_name))
            weight_name = f"weight_{qualified_name}"
            continuous_process = isinstance(
                all_grids.get(target, frozendict({})).get(state_name),
                _ContinuousStochasticProcess,
            )
            emits_support_index = (target, state_name) in support_index_processes
            interpolation_basis = (target, state_name) in explicit_entry_processes

            has_weights = weight_name in processed_functions
            joint_owner = next(
                (
                    kernel_name
                    for kernel_name, kernel in joint_kernels.items()
                    if state_name in kernel.outputs
                ),
                None,
            )
            lottery_dependencies = (
                frozenset({joint_owner})
                if joint_owner is not None
                else frozenset({next_state_name})
                if has_weights and not interpolation_basis
                else frozenset()
            )
            if has_weights and not interpolation_basis and joint_owner is None:
                lotteries[next_state_name] = TransitionLotteryInfo(
                    name=next_state_name,
                    qualified_name=qualified_name,
                    support_provider=None,
                    support_signature=SupportSignature(size=0),
                    probabilities=processed_functions[weight_name],
                    support_origin=SupportOrigin.TARGET_GRID,
                    lifetime=LotteryLifetime.PERSISTED_STATE,
                    persisted_state=state_name,
                    support_params=ParameterBinding(),
                    probability_params=ParameterBinding(
                        public_path=(source_regime_name, target, next_state_name)
                    ),
                    weight_name=weight_name,
                    original_layout=original_lottery_layouts.get(qualified_name),
                )

            continuation_coordinate = (
                InterpolationBasisInfo(
                    axis_name=f"support_{qualified_name}",
                    support_provider=None,
                    support_signature=SupportSignature(size=0),
                    weight_function=processed_functions[weight_name],
                    params=ParameterBinding(
                        public_path=(source_regime_name, target, next_state_name)
                    ),
                    weight_name=weight_name,
                )
                if interpolation_basis
                else LotteryIndexCoordinate(lottery_name=next_state_name)
                if has_weights and joint_owner is None
                else PhysicalCoordinate()
            )
            resolver = bundle[next_state_name]
            outputs[state_name] = TransitionOutputInfo(
                state=state_name,
                next_state_name=next_state_name,
                qualified_name=qualified_name,
                producer=OutputProducerRef(
                    kind=(
                        "joint"
                        if joint_owner is not None
                        else "intrinsic"
                        if (target, state_name) in entered_processes
                        else "entry"
                        if interpolation_basis
                        else "ordinary"
                    ),
                    public_name=joint_owner or next_state_name,
                ),
                physical_resolver=resolver,
                continuation_coordinate=continuation_coordinate,
                lottery_dependencies=lottery_dependencies,
                output_dependencies=frozenset(
                    arg.removeprefix("next_")
                    for arg in get_annotations(resolver)
                    if arg.startswith("next_")
                ),
                params=ParameterBinding(
                    public_path=(source_regime_name, target, next_state_name)
                ),
                continuous_process=continuous_process,
                intrinsic_entry=(target, state_name) in entered_processes,
                emits_support_index=emits_support_index,
            )

        state_order = state_order_by_regime.get(target, ())
        frozen_lotteries = frozendict(lotteries)
        lottery_order = _lottery_order(
            target=target,
            source_order=source_order,
            lotteries=frozen_lotteries,
            joint_kernels=joint_kernels,
            state_order=state_order,
            carried_order=carried_order.get(target, ()),
            grids=all_grids.get(target, frozendict({})),
        )
        output_order = _transition_output_order(
            target=target,
            lottery_order=lottery_order,
            joint_kernels=joint_kernels,
            state_order=state_order,
            carried_order=carried_order.get(target, ()),
            outputs=frozenset(outputs),
        )
        plans[target] = TargetTransitionPlan(
            source=source_regime_name,
            target=target,
            phase="solve" if phase_name == "solution" else "simulate",
            lotteries=frozen_lotteries,
            outputs=frozendict(outputs),
            output_order=output_order,
            lottery_order=lottery_order,
        )
    return frozendict(plans)


def _transition_output_order(
    *,
    target: RegimeName,
    lottery_order: tuple[str, ...],
    joint_kernels: frozendict[str, JointTransition],
    state_order: tuple[StateName, ...],
    carried_order: tuple[StateName, ...],
    outputs: frozenset[StateName],
) -> tuple[StateName, ...]:
    """Place joint outputs first, then value axes and simulation-only states."""
    joint = tuple(
        state
        for name in lottery_order
        if name in joint_kernels
        for state in joint_kernels[name].output_order
    )
    order = (
        *joint,
        *(
            state
            for state in (*state_order, *carried_order)
            if state in outputs and state not in joint
        ),
    )
    if len(order) != len(outputs) or frozenset(order) != outputs:
        raise ModelInitializationError(
            f"Missing declared state layout for transitions to {target!r}."
        )
    return order


def _lottery_order(
    *,
    target: RegimeName,
    source_order: tuple[StateName, ...],
    lotteries: frozendict[str, TransitionLotteryInfo],
    joint_kernels: frozendict[str, JointTransition],
    state_order: tuple[StateName, ...],
    carried_order: tuple[StateName, ...],
    grids: frozendict[StateOrActionName, Grid],
) -> tuple[str, ...]:
    """Name the lotteries toward `target` in the order of their continuation axes.

    1. The draws of the source's Markov laws, in the target's state order and
       then in the order of its simulation-only states, so the written order of
       `state_transitions` does not matter. A draw into a simulation-only state
       exists in the simulation phase only and has no solve axis.
    2. The draws of the target's processes, in the target's state order.
    3. The joint kernels, each at the place of its earliest output in the
       target's state order, so the written order of `joint_transitions` does
       not matter.
    4. The draws local to the transition, in source-state and shock group order.

    Raises:
        ModelInitializationError: If two joint kernels toward `target` set no
            state of the target's value array, so nothing orders them.

    """
    markov = tuple(
        f"next_{state}"
        for state in (*state_order, *carried_order)
        if f"next_{state}" in lotteries
        and lotteries[f"next_{state}"].support_origin is SupportOrigin.TARGET_GRID
        and not isinstance(grids.get(state), _ContinuousStochasticProcess)
    )
    processes = tuple(
        f"next_{state}"
        for state in state_order
        if f"next_{state}" in lotteries
        and isinstance(grids.get(state), _ContinuousStochasticProcess)
    )
    positions = {
        kernel_name: min(
            (
                state_order.index(state)
                for state in kernel.outputs
                if state in state_order
            ),
            default=len(state_order),
        )
        for kernel_name, kernel in joint_kernels.items()
    }
    unplaced = {
        name for name, position in positions.items() if position == len(state_order)
    }
    if len(unplaced) > 1:
        msg = (
            f"The joint kernels {sorted(unplaced)} toward regime '{target}' set no "
            "state of its value array, so their draws have no order; merge them "
            "into one kernel."
        )
        raise ModelInitializationError(msg)
    joint = tuple(by_position(items=joint_kernels, position=positions.__getitem__))
    local = tuple(
        f"next_{state}"
        for state in source_order
        if f"next_{state}" in lotteries
        and lotteries[f"next_{state}"].support_origin is SupportOrigin.SOURCE_PROCESS
    )
    order = (*markov, *processes, *joint, *local)
    if len(order) != len(lotteries) or frozenset(order) != frozenset(lotteries):
        msg = (
            f"The lottery axes {order} toward regime '{target}' do not name its "
            f"lotteries {sorted(lotteries)} once each."
        )
        raise ModelInitializationError(msg)
    return order


def _process_next_regime_cells(
    *,
    next_regime_cells_by_target: frozendict[
        RegimeName, UserFunction | _CoarseTransitionCell
    ],
    edge_params_template: EdgeParamsTemplate,
) -> tuple[TransitionFunction | None, frozendict[RegimeName, EconFunction] | None]:
    """Process the canonical regime-transition cells of one phase.

    Dispatch on the cell type of the canonical per-target mapping:

    - empty mapping (terminal regime) ⇒ `(None, None)`
    - `_CoarseTransitionCell` cells ⇒ the shared underlying transition is
      returned once, so the engine evaluates it once and indexes per target
    - `StochasticTransition` cells (user per-target dict) ⇒ each cell is
      returned with its parameters renamed to their edge slots

    A law's parameters bind from `flat_params["edges"][source]` by key. A law
    over all targets reads them under their own names, which are their keys; a
    per-target cell reads them under `<target>__<param>`, unless the parameter
    is declared by a law over all targets.

    Args:
        next_regime_cells_by_target: The canonical regime-transition cells,
            keyed by target regime name.
        edge_params_template: The source's branch of the `edges` template.

    Returns:
        Tuple of the processed coarse transition (`None` unless coarse) and
        the processed per-target cells (`None` unless per-target).

    """
    if not next_regime_cells_by_target:
        return None, None
    coarse = {
        id(cell.underlying): cell.underlying
        for cell in next_regime_cells_by_target.values()
        if isinstance(cell, _CoarseTransitionCell)
    }
    if coarse:
        if len(coarse) != 1 or not all(
            isinstance(cell, _CoarseTransitionCell)
            for cell in next_regime_cells_by_target.values()
        ):
            raise ModelInitializationError(
                "Coarse regime-transition cells must share one underlying object."
            )
        (underlying,) = coarse.values()
        return cast("TransitionFunction", underlying), None
    next_regime_cells = frozendict(
        {
            target_regime_name: _with_cell_param_keys(
                func=cast("UserFunction", cell),
                target_regime_name=target_regime_name,
                edge_params_template=edge_params_template,
            )
            for target_regime_name, cell in next_regime_cells_by_target.items()
        }
    )
    return None, next_regime_cells


def _with_cell_param_keys(
    *,
    func: UserFunction,
    target_regime_name: RegimeName,
    edge_params_template: EdgeParamsTemplate,
) -> EconFunction:
    """Rename a per-target cell's parameters to their edge-slot keys.

    Args:
        func: The cell's callable.
        target_regime_name: The target the cell selects.
        edge_params_template: The source's branch of the `edges` template.

    Returns:
        The cell with its parameters renamed, or `func` when it reads none.

    """
    if getattr(func, "_lcm_internal_no_params", False):
        return cast("EconFunction", func)
    target_branch = edge_params_template.get(target_regime_name)
    target_branch = target_branch if isinstance(target_branch, Mapping) else {}
    mapper: dict[ParameterName, str] = {}
    for arg in inspect.signature(func).parameters:
        if isinstance(target_branch.get(arg), str):
            mapper[arg] = qname_from_tree_path((target_regime_name, arg))
    if not mapper:
        return cast("EconFunction", func)
    return cast("EconFunction", rename_arguments(func, mapper=mapper))


def _build_validation_regime_transition_probs(
    *,
    declared_regime_transition: _PhaseRegimeTransition,
    compute_regime_transition_probs: RegimeTransitionFunction,
    functions: EconFunctionsMapping,
    edge_params_template: EdgeParamsTemplate,
    regime_names_to_ids: RegimeNamesToIds,
    flat_param_names: frozenset[QualifiedName],
    enable_jit: bool,
) -> RegimeTransitionFunction:
    """Build a validation function that retains every declared target cell."""
    if not isinstance(declared_regime_transition, frozendict):
        return compute_regime_transition_probs

    _, declared_cells = _process_next_regime_cells(
        next_regime_cells_by_target=declared_regime_transition,
        edge_params_template=edge_params_template,
    )
    assert declared_cells is not None  # noqa: S101
    return build_regime_transition_probs_functions(
        functions=functions,
        compute_regime_transition_probs=None,
        grid_order=(),
        regime_names_to_ids=regime_names_to_ids,
        flat_param_names=flat_param_names,
        is_stochastic=True,
        enable_jit=enable_jit,
        shape="grid",
        next_regime_cells=declared_cells,
    )


def _is_grid_with_params(declaration: StateEntry) -> bool:
    """Whether a state's grid can take points or process parameters at run time.

    A carried state's solve-phase function has parameters under the state's name too,
    but they are not a grid's.
    """
    solve = declaration.solve if isinstance(declaration, Phased) else declaration
    return isinstance(solve, IrregSpacedGrid | _ContinuousStochasticProcess)


def _extract_phase_transitions(*, phase_slice: RegimePhaseSpec) -> _TransitionBundles:
    """Transpose one canonical phase slice into per-target transition bundles.

    The slice's `state_transitions` values and its regime transition are
    canonical per-target mappings (`canonicalize_phased_regimes` resolved
    reachability and desugared identities), so the extraction is a pure
    transpose: bundle each target regime's `next_<state>` laws plus its
    regime-transition cell under `"next_regime"`. A target reachable through
    the regime transition alone contributes a bundle holding only its cell.
    Stochastic process transitions are handled separately during internal
    function processing.

    Args:
        phase_slice: One canonical phase slice of the regime specification.

    Returns:
        Per-target transition bundles for internal processing.

    """
    if phase_slice.regime_transition is None:
        return frozendict({})

    not_per_target = tuple(
        f"The canonical law of state '{state_name}' is not per target."
        for state_name in in_message_order(phase_slice.state_transitions)
        if not isinstance(phase_slice.state_transitions[state_name], frozendict)
    )
    if not_per_target:
        raise TypeError(format_messages(not_per_target))
    per_target: dict[
        RegimeName, dict[TransitionFunctionName, UserFunction | _CoarseTransitionCell]
    ] = {}
    # Every law is per target here, so the filter only narrows the type.
    for state_name, canonical in phase_slice.state_transitions.items():
        if not isinstance(canonical, frozendict):
            continue
        for target_regime_name, law in canonical.items():
            per_target.setdefault(target_regime_name, {})[f"next_{state_name}"] = law
    if not isinstance(phase_slice.regime_transition, frozendict):
        msg = "The canonical regime transition is not per target."
        raise TypeError(msg)
    for target_regime_name, cell in phase_slice.regime_transition.items():
        per_target.setdefault(target_regime_name, {})["next_regime"] = cell

    return frozendict(
        {target: frozendict(bundle) for target, bundle in per_target.items()}
    )


def _get_stochastic_transition_names(
    *,
    state_transitions: frozendict[StateName, _PhaseStateTransition],
    variables: Variables,
) -> frozenset[TransitionFunctionName]:
    """Compute stochastic transition names from one phase's state transitions.

    Args:
        state_transitions: One phase's `state_transitions` slice.
        variables: States and actions of the regime with kind/topology/process tags.

    Returns:
        Frozenset of stochastic transition function names (e.g., "next_health").

    """
    markov_state_names: set[StateName] = set()
    for name, raw in state_transitions.items():
        if isinstance(raw, StochasticTransition) or (
            isinstance(raw, Mapping)
            and any(isinstance(v, StochasticTransition) for v in raw.values())
        ):
            markov_state_names.add(name)
    return frozenset(
        f"next_{name}" for name in markov_state_names | set(variables.process_names)
    )


@dataclass(frozen=True, eq=False, kw_only=True)
class _ModelCallback(_WrappedCallable[PytreeValue]):
    """Enforce frozen mapping results while preserving the authored DAG signature."""

    name: str

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "__annotations__", get_annotations(self.func))

    @no_type_check
    def __call__(self, *args: PytreeValue, **kwargs: PytreeValue) -> PytreeValue:
        # Keep scalar and array results on the ordinary path. Validate every
        # nested mapping before JAX flattens the tree or a downstream node reads it.
        result = self.func(*args, **kwargs)
        if isinstance(result, jax.Array | int | float):
            return result
        pending = [result]
        while pending:
            node = pending.pop()
            if isinstance(node, Mapping):
                if type(node) is not frozendict:
                    raise TypeError(
                        f"Model callback {self.name!r} must return a frozendict "
                        f"for every mapping, got {type(node).__name__}."
                    )
                pending.extend(node.values())
            elif isinstance(node, tuple | list):
                pending.extend(node)
        return result


def _process_callback(
    *,
    func: UserFunction,
    regime_params_template: RegimeParamsTemplate,
    param_key: str,
    names_key: str | None,
) -> EconFunction:
    """Bind the callback's parameter names and check its result at evaluation."""
    bound = _rename_params_to_qnames(
        func=func,
        regime_params_template=regime_params_template,
        param_key=param_key,
        names_key=names_key,
    )
    # dags recognizes bound keyword arguments on the partial itself. Keep it
    # outside the adapter so those arguments stay out of the model graph.
    callback = bound.func if isinstance(bound, functools.partial) else bound
    checked = _ModelCallback(
        func=callback, name=param_key, signature=inspect.signature(callback)
    )
    if isinstance(bound, functools.partial):
        return cast(
            "EconFunction", functools.partial(checked, *bound.args, **bound.keywords)
        )
    return cast("EconFunction", checked)


def _process_one_function(
    *,
    func: UserFunction | PeriodizedUserFunction,
    regime_params_template: RegimeParamsTemplate,
    param_key: str,
    names_key: str | None = None,
) -> EconFunction:
    """Rename a function's params to qnames, periodizing an age-specialized node.

    A plain function is renamed once. A `PeriodizedUserFunction` (the normalized
    form of an `AgeSpecializedFunction`, already resolved to concrete per-period
    callables) becomes a `PeriodizedEconFunction`: each distinct signature's
    concrete function is renamed once under the **same** `param_key` / `names_key`,
    so every period carries identical qnames — sound because the call signature is
    age-invariant by contract. No user factory is retained or called here.
    """
    if isinstance(func, PeriodizedUserFunction):
        processed_by_signature: dict[Hashable, EconFunction] = {}
        for period, concrete in func.concrete_by_period.items():
            signature = func.signature_by_period[period]
            if signature not in processed_by_signature:
                processed_by_signature[signature] = _process_callback(
                    func=concrete,
                    regime_params_template=regime_params_template,
                    param_key=param_key,
                    names_key=names_key,
                )
        representative_signature = func.signature_by_period[
            min(func.signature_by_period)
        ]
        return PeriodizedEconFunction(
            representative=processed_by_signature[representative_signature],
            function_by_signature=frozendict(processed_by_signature),
            signature_by_period=func.signature_by_period,
        )
    return _process_callback(
        func=func,
        regime_params_template=regime_params_template,
        param_key=param_key,
        names_key=names_key,
    )


def _rename_params_to_qnames(
    *,
    func: UserFunction,
    regime_params_template: RegimeParamsTemplate,
    param_key: str,
    names_key: str | None = None,
) -> EconFunction:
    """Rename function params to qualified names using dags.signature.rename_arguments.

    E.g., risk_aversion -> utility__risk_aversion.

    Args:
        func: The user function.
        regime_params_template: The parameter template for the regime.
        param_key: The qname prefix the renamed params carry (e.g., "utility",
            "retired__next_wealth").
        names_key: The template key under which the param names live, when it
            differs from `param_key` — a coarse law's names sit at the bare
            law name while its params bind per target. Defaults to
            `param_key`.

    Returns:
        The function with renamed parameters.

    """
    if getattr(func, "_lcm_internal_no_params", False):
        return cast("EconFunction", func)

    # Per-target keys are qnames (`<target>__<func>`) addressing a nested
    # template branch; walk the tree path instead of subscripting directly.
    branch: frozendict[str, RegimeParamsTemplateNode] = regime_params_template
    for part in tree_path_from_qname(names_key if names_key is not None else param_key):
        node = branch[part]
        if not isinstance(node, frozendict):
            msg = (
                f"The params template path of {param_key!r} ends in a leaf at {part!r}."
            )
            raise ModelInitializationError(msg)
        branch = node
    # Rename only the parameters this law actually reads. The template branch of a
    # `Phased` state transition holds the union of both phases' parameters, so a law
    # that takes none of its own must not be stamped with one the other phase
    # contributed.
    own_args = inspect.signature(func).parameters
    # A generated function may bind a public field to a private argument.
    arguments = getattr(func, "_lcm_law_arguments", {})
    fields_by_arg = {arguments.get(p, p): p for p in branch}
    if len(fields_by_arg) != len(branch):
        raise ModelInitializationError(f"Duplicate argument binding for {param_key!r}.")
    mapper = {
        arg: qname_from_tree_path((param_key, fields_by_arg[arg]))
        for arg in own_args
        if arg in fields_by_arg
    }
    if not mapper:
        return cast("EconFunction", func)
    return cast("EconFunction", rename_arguments(func, mapper=mapper))


def _engine_flat_param_names(
    *,
    regime_params_template: RegimeParamsTemplate,
    granular_param_expansions: frozendict[FunctionName, tuple[str, ...]],
    edge_params_template: EdgeParamsTemplate,
) -> frozenset[str]:
    """Return the regime's flat param names in the engine's binding vocabulary.

    Template names whose function key has a granular expansion are replaced
    by their per-target spellings (`<target>__<law>__<param>`); everything
    else passes through unchanged. A source's kernels evaluate its
    regime-transition law, so its law's edge slots join the vocabulary under
    their `flat_params["edges"][source]` keys. Gate slots stay excluded because
    their fold binds them separately on the target's grid.
    """
    names: set[str] = set()
    for name in get_flat_param_names(regime_params_template):
        path = tree_path_from_qname(name)
        prefixes = granular_param_expansions.get(path[0]) if len(path) > 1 else None
        if prefixes:
            names.update(
                qname_from_tree_path((prefix, path[-1])) for prefix in prefixes
            )
        else:
            names.add(name)
    return frozenset(names) | _law_param_names(
        edge_params_template=edge_params_template
    )


def _law_param_names(*, edge_params_template: EdgeParamsTemplate) -> frozenset[str]:
    """Return the flat names of a source's regime-transition law parameters.

    These are the edge slots outside a gate's predicate and routes:
    a law over all targets and a per-target cell.

    Args:
        edge_params_template: The source's branch of the `edges` template.

    Returns:
        Frozenset of the slots' keys in `flat_params["edges"][source]`.

    """
    return frozenset(
        name
        for name in get_flat_param_names(edge_params_template)
        if not is_gated_cell_slot(name)
    )


def _granular_param_expansions(
    *,
    nested_transitions_by_phase: tuple[_TransitionBundles, ...],
    regime_params_template: RegimeParamsTemplate,
    declaration_param_expansions: frozendict[FunctionName, tuple[str, ...]],
) -> frozendict[FunctionName, tuple[str, ...]]:
    """Map each coarse-template law key to its granular qname prefixes.

    A state law whose params the template keys coarsely binds them per target
    in the engine; this collects, across the given phase bundles, every
    `<target>__<law>` prefix for laws whose names live at the bare law name
    (mirroring `_extract_template_names_key`) and that carry params at all.
    Canonical flat params materialize one shared leaf per prefix.
    """
    expansions = {
        law_name: set(prefixes)
        for law_name, prefixes in declaration_param_expansions.items()
    }
    for bundles in nested_transitions_by_phase:
        for target_regime_name, bundle in bundles.items():
            for law_name in bundle:
                if law_name == "next_regime":
                    continue
                qname = qname_from_tree_path((target_regime_name, law_name))
                names_key = _extract_template_names_key(
                    func_name=qname, regime_params_template=regime_params_template
                )
                if names_key != qname and regime_params_template.get(names_key):
                    expansions.setdefault(names_key, set()).add(qname)
    return frozendict(
        {law_name: tuple(sorted(v)) for law_name, v in expansions.items()}
    )


def _declaration_param_expansions(
    *,
    source_regime_name: RegimeName,
    specs: frozendict[RegimeName, PhasedRegimeSpec],
    all_regime_names: frozenset[RegimeName],
    regime_params_template: RegimeParamsTemplate,
) -> frozendict[FunctionName, tuple[str, ...]]:
    """Retain granular parameter names as declaration provenance.

    A Markov law declared once for every target binds its parameters toward
    every candidate target: a target carrying the state receives the law, and a
    target that does not may read the state's draw on that edge.
    """
    expansions: dict[FunctionName, set[str]] = {}
    for phase_name in ("solution", "simulation"):
        source_slice: RegimePhaseSpec = getattr(specs[source_regime_name], phase_name)
        candidate_targets = candidate_targets_from_transition(
            transition=source_slice.regime_transition,
            all_regime_names=all_regime_names,
        )
        for state_name, law in source_slice.state_transitions.items():
            if law is None or isinstance(law, Mapping):
                continue
            law_name = f"next_{state_name}"
            if not regime_params_template.get(law_name):
                continue
            for target in candidate_targets:
                target_slice: RegimePhaseSpec = getattr(specs[target], phase_name)
                if state_name in target_slice.grid_states or isinstance(
                    law, StochasticTransition
                ):
                    expansions.setdefault(law_name, set()).add(
                        qname_from_tree_path((target, law_name))
                    )
    return frozendict(
        {law_name: tuple(sorted(prefixes)) for law_name, prefixes in expansions.items()}
    )


def _extract_template_names_key(
    *, func_name: FunctionName, regime_params_template: RegimeParamsTemplate
) -> str:
    """Extract the template key under which a function's param names live.

    The template mirrors the user's coarseness — a per-target dict yields
    params nested under the target (`template[target_regime][func]`), a broadcast
    law a single coarse `next_<state>` key — while the engine-side function
    names are always target-prefixed (canonical form). The template therefore
    decides where the names live:

    - "work__next_health" with `template["work"]["next_health"]` present
      (user wrote a per-target dict) ⇒ "work__next_health"
    - "work__next_wealth" without such a branch (broadcast law) ⇒
      "next_wealth"
    - unprefixed names ⇒ unchanged

    Either way the params *bind* under the engine function's qname; for
    broadcast laws the canonical flat params materialize one shared leaf
    per target (`Regime.granular_param_expansions`).
    """
    path = tree_path_from_qname(func_name)
    if len(path) > 1:
        suffix = qname_from_tree_path(path[1:])
        target_branch = regime_params_template.get(path[0])
        if isinstance(target_branch, Mapping) and isinstance(
            target_branch.get(suffix), Mapping
        ):
            return func_name
        return suffix
    return func_name


def _fail_if_a_markov_law_names_a_continuous_state(
    *,
    func_name: TransitionFunctionName,
    grid: Grid,
    state_transitions: frozendict[StateName, _PhaseStateTransition],
    source_regime_name: RegimeName,
) -> None:
    """Reject a `StochasticTransition` law written for a state with a continuous grid.

    `StochasticTransition` declares a probability vector over a discrete outcome space,
    which only exists for a `DiscreteGrid`. A continuous stochastic process carries
    its own transition mechanism and needs no law at all; an entry into one is a
    deterministic function of the source's variables. Both mistakes reach the same
    place, so both are named here.

    Intrinsic process transitions are synthesized rather than written by the user
    and never carry a law in `state_transitions`, so they do not reach this check.

    Args:
        func_name: The transition function name, e.g. `"next_shock"`.
        grid: Grid spec of the state the law names.
        state_transitions: This phase's `state_transitions` slice, read to
            distinguish a user-written law from a synthesized process transition
            and to name the targets a per-target law was written for.
        source_regime_name: Regime whose law is being checked, named in the message.

    Raises:
        ModelInitializationError: If the law is a `StochasticTransition` and the state's
            grid is not a `DiscreteGrid`.

    """
    if isinstance(grid, DiscreteGrid):
        return

    tree_path = tree_path_from_qname(func_name)
    target = tree_path[0] if len(tree_path) > 1 else None
    state_name = tree_path[-1].removeprefix("next_")
    raw = state_transitions.get(state_name)
    if isinstance(raw, StochasticTransition):
        written_for = "every target it reaches"
    elif (
        target is not None
        and isinstance(raw, frozendict)
        and isinstance(raw.get(target), StochasticTransition)
    ):
        written_for = f"target '{target}'"
    else:
        return

    msg = (
        f"The law for state '{state_name}' of regime '{source_regime_name}' toward "
        f"{written_for} is wrapped in `StochasticTransition`, but '{state_name}' has a "
        f"{type(grid).__name__}, not a DiscreteGrid. `StochasticTransition` declares a "
        f"probability vector over a discrete outcome space, which a continuous grid "
        f"does not have. A continuous stochastic process already carries its own "
        f"transition mechanism and needs no law; write the law as a plain function "
        f"returning the state's value, or drop it and let the process transition "
        f"itself."
    )
    raise ModelInitializationError(msg)


def _get_discrete_markov_next_function(
    *, func: UserFunction, grid: Int1D
) -> Callable[..., IntND]:
    @with_signature(args=None, return_annotation="Int1D")
    @functools.wraps(func)
    def next_func(**kwargs: EconFunctionArg) -> Int1D:  # noqa: ARG001
        return grid

    return next_func


def _process_family(grid: _ContinuousStochasticProcess) -> Family:
    """Map a supported process to its state-conditioned family.

    Only families whose row is a CDF binned on nodes any law can use admit a
    state-conditioned parameter: CDF-binned `NormalIIDProcess`, `TauchenAR1Process`
    and `TauchenNormalMixtureAR1Process`. Gauss-Hermite nodes and a Rouwenhorst
    transition belong to one law and are rejected at construction.
    """
    if isinstance(grid, NormalIIDProcess | TauchenAR1Process) and grid.gauss_hermite:
        # Gauss-Hermite nodes are a quadrature rule for one law, so a
        # state-conditioned parameter would bin a different law on a rule chosen for
        # another one.
        msg = (
            "a state-conditioned parameter is not supported for Gauss-Hermite node "
            "placement (the nodes are a quadrature rule for one law); use "
            "gauss_hermite=False (CDF binning)."
        )
        raise ModelInitializationError(msg)
    if isinstance(grid, NormalIIDProcess):
        return "iid_normal"
    if isinstance(grid, TauchenAR1Process):
        return "tauchen"
    if isinstance(grid, TauchenNormalMixtureAR1Process):
        return "tauchen_mixture"
    msg = (
        "a state-conditioned parameter is only supported for CDF-binned "
        "NormalIIDProcess, TauchenAR1Process and TauchenNormalMixtureAR1Process; "
        f"got {type(grid).__name__}."
    )
    raise ModelInitializationError(msg)


def _validate_conditioning_codes_agree_across_regimes(
    *,
    on: StateName,
    all_grids: frozendict[RegimeName, frozendict[StateOrActionName, Grid]],
) -> None:
    """Require one category-to-code map for the conditioning state, model-wide.

    The sigma array is ordered by the *target* regime's grid, but the code gathering
    it is the time-$t$ (source) state's. Those agree only if the category-to-code maps
    do; a regime that relabels `{low: 0, high: 1}` as `{high: 0, low: 1}` would silently
    swap the two volatilities.

    The rule is deliberately global rather than per edge. It over-rejects — disconnected
    components reusing a category name — and reports the clash at model build rather
    than at the offending handoff. The per-edge alternative needs source-reachability
    plumbing that could itself introduce the swap this prevents.
    """
    maps = {
        regime: frozendict(zip(grid.categories, grid.codes, strict=True))
        for regime, grids in all_grids.items()
        if isinstance(grid := grids.get(on), DiscreteGrid)
    }
    distinct = set(maps.values())
    if len(distinct) > 1:
        msg = (
            f"The conditioning state '{on}' must map categories to the same integer "
            f"codes in every regime that carries it, because the per-category sigma is "
            f"indexed by that code; got {maps}."
        )
        raise ModelInitializationError(msg)


def _validate_conditioned_grid_is_fixed(
    *, name: ProcessName, grid: _ContinuousStochasticProcess
) -> None:
    """A state-conditioned process must have every grid parameter fixed at build time.

    The conditioned branch is chosen *before* the runtime-parameter mechanism, so a
    parameter left for runtime is never bound: `get_gridpoints()` returns all-NaN and
    the closure captures those nodes permanently. Reject instead.
    """
    if not grid.is_fully_specified:
        missing = ", ".join(sorted(grid.params_to_pass_at_runtime))
        msg = (
            f"state-conditioned process '{name}' requires every grid parameter fixed "
            f"at construction; {missing} would be passed at runtime. Pass them to "
            f"{grid.constructor_name}(...), or give it a scalar `sigma`."
        )
        raise ModelInitializationError(msg)
    nodes = grid.get_gridpoints()
    if not bool(jnp.all(jnp.isfinite(nodes))):
        msg = (
            f"state-conditioned process '{name}' resolved to non-finite nodes: {nodes}"
        )
        raise ModelInitializationError(msg)
    # Finiteness is not enough. The direct-CDF row bins on the MIDPOINTS of these nodes,
    # so a strictly increasing axis is what makes the CDF differences probabilities
    # at all; the process itself refuses a single node. Other axes are reachable from
    # the public API: `n_std=-3.0` yields a DESCENDING axis, and a large `mu` in float32
    # rounds the nodes together. The descending case is the dangerous one — the row
    # still sums to 1.0, so a row-sum check passes while masses go negative and a
    # continuation decision flips sign.
    if not bool(jnp.all(jnp.diff(nodes) > 0)):
        msg = (
            f"state-conditioned process '{name}' resolved to a node axis that is not "
            f"strictly increasing: {nodes}. Midpoint-CDF binning would return negative "
            f"transition masses (which still sum to 1.0, so this fails silently). "
            f"Check for a negative or zero n_std, or nodes collapsed by "
            f"float32 precision at a large mu."
        )
        raise ModelInitializationError(msg)


def _validate_all_conditioned_processes(
    *,
    all_grids: frozendict[RegimeName, frozendict[StateOrActionName, Grid]],
    specs: frozendict[RegimeName, PhasedRegimeSpec],
) -> None:
    """Check every state-conditioned declaration in the model.

    The domain is EVERY regime, deliberately not the continuation targets the
    transitions are built over. That construction scope is the phase-reachability
    graph's retained target set -- correct for deciding which transitions to
    synthesize, wrong as a validation domain: a regime whose only edge the temporal
    activity intersection drops would never be checked, and an invalid declaration
    would then solve silently. Every check is a property of the declaration alone, so
    reachability cannot turn an invalid one valid. A simulation law, read from
    `specs`, is held to the code agreement as well.
    """
    for regime_grids in all_grids.values():
        for process_name, process_grid in regime_grids.items():
            if not isinstance(process_grid, _ContinuousStochasticProcess):
                continue
            state_conditioned = process_grid.state_conditioned
            if state_conditioned is None:
                continue
            _validate_conditioned_process(
                name=process_name,
                grid=process_grid,
                sc=state_conditioned,
                grids=regime_grids,
            )
            _validate_conditioning_codes_agree_across_regimes(
                on=state_conditioned.on, all_grids=all_grids
            )
    _validate_simulation_conditioning_codes(specs=specs, all_grids=all_grids)


def _validate_simulation_conditioning_codes(
    *,
    specs: frozendict[RegimeName, PhasedRegimeSpec],
    all_grids: frozendict[RegimeName, frozendict[StateOrActionName, Grid]],
) -> None:
    """Require model-wide conditioning codes for state-conditioned simulation laws.

    A simulation law gathers its per-category sigma by the conditioning state's
    codes exactly as a solve law does, so the same agreement rule applies to it.
    """
    for on in sorted(
        {
            grid.state_conditioned.on
            for spec in specs.values()
            for grid in spec.simulation.grid_states.values()
            if isinstance(grid, _ContinuousStochasticProcess)
            and grid.state_conditioned is not None
        }
    ):
        _validate_conditioning_codes_agree_across_regimes(on=on, all_grids=all_grids)


def _validate_conditioned_process(
    *,
    name: ProcessName,
    grid: _ContinuousStochasticProcess,
    sc: StateConditioned,
    grids: frozendict[StateOrActionName, Grid],
) -> tuple[DiscreteGrid, Family]:
    """Structural checks on one state-conditioned declaration.

    Separated from `_get_conditioned_weights_func` so that validity is not a side
    effect of *building* the weights function. Every check here is a property of the
    declaration alone -- which grid `on` names, whether the sigmas are usable, whether
    the process family admits conditioning, whether the node grid is fixed -- so none
    of them depends on the process ever being reached.

    Returns the conditioning grid and the process family, both of which the builder
    needs, so the checks are not repeated.
    """
    conditioning_grid = grids.get(sc.on)
    if not isinstance(conditioning_grid, DiscreteGrid):
        msg = (
            f"The conditioning state '{sc.on}' must name a DiscreteGrid state in the "
            f"same regime as the process."
        )
        raise ModelInitializationError(msg)
    family = _process_family(grid)
    _validate_conditioned_grid_is_fixed(name=name, grid=grid)
    return conditioning_grid, family


def _get_conditioned_weights_func(
    *,
    name: ProcessName,
    grid: _ContinuousStochasticProcess,
    sc: StateConditioned,
    grids: frozendict[StateOrActionName, Grid],
) -> Callable[..., FloatND]:
    """Build the direct-CDF weights function for a state-conditioned process.

    The transition row is computed directly at the time-$t$ value on the fixed common
    nodes, with every conditioned parameter's per-category value gathered by the
    conditioning state's integer code. No precomputed row is interpolated. Under
    `off_grid="clip_lookup"` or `"clip_state"` a value beyond the nodes reads the row
    of its nearest edge node.
    """
    conditioning_grid, family = _validate_conditioned_process(
        name=name, grid=grid, sc=sc, grids=grids
    )
    nodes = grid.get_gridpoints()
    by_code = {
        param: sigma_array_by_code(
            cond_grid=conditioning_grid, by=frozendict(declaration.by)
        )
        for param, declaration in grid.conditioned_params
    }
    fixed = {param: value for param, value in grid.params.items() if param != "n_std"}

    args = {name: "ContinuousState", sc.on: "DiscreteState"}

    clip = grid.off_grid in ("clip_lookup", "clip_state")

    @with_signature(args=args, return_annotation="FloatND", enforce=False)
    def weights_func_conditioned(*a: FloatND, **kwargs: FloatND) -> Float1D:  # noqa: ARG001
        law = fixed | {
            param: gather_sigma(sigma_by_code=values, code=kwargs[sc.on])
            for param, values in by_code.items()
        }
        from_value = (
            jnp.clip(kwargs[name], nodes[0], nodes[-1]) if clip else kwargs[name]
        )
        if isinstance(grid, _TauchenOnNodesProcess):
            return grid.compute_transition_row(
                from_value, rho=law["rho"], sigma=law["sigma"], mu=law["mu"]
            )
        if family == "tauchen_mixture":
            return tauchen_mixture_row(nodes=nodes, from_value=from_value, **law)
        return conditioned_row(
            family=family,
            nodes=nodes,
            sigma=law["sigma"],
            from_value=from_value,
            mu=law["mu"],
            rho=law.get("rho"),
        )

    return weights_func_conditioned


def _get_weights_func_for_process(
    *,
    name: str,
    grid: _ContinuousStochasticProcess,
    grids: frozendict[StateOrActionName, Grid] = frozendict({}),
    clip_coordinate: bool = False,
    source_grid: Grid | None = None,
    params_regime: RegimeName | None = None,
) -> Callable[..., FloatND]:
    """Get the function returning a process's transition row at its current value.

    For processes whose params are supplied at runtime, the grid points and
    transition probabilities are computed inside JIT from those runtime params. For a
    state-conditioned process the row is instead computed directly at the from-value
    (`_get_conditioned_weights_func`), and `grids` is that regime's grid mapping, from
    which the conditioning state is resolved.

    The row is a probability distribution at every current value:

    - **Tauchen family.** The law's own row at the current value, on the target's
      nodes; at a node, exactly that node's tabulated row.
    - **Rouwenhorst.** Its rows exist at its nodes only. Between nodes the row is
      the convex blend of the two neighbouring rows; beyond the outer nodes, the
      edge node's row. Under `off_grid="extrapolate"` the function carries
      `EdgeRows`, from which the continuation extends linearly beyond the nodes.
      A solve needs that only where the source declares a different law, whose
      nodes can lie beyond the target's.

    A value beyond the nodes is first clipped to them when the process declares
    `off_grid="clip_lookup"` or `"clip_state"`, or with `clip_coordinate`, which a
    node draw needs whatever the process declares.

    An unconditioned IID process has one row repeated, so its weights are that row
    and read no current value: the continuation is then constant along the process's
    axis rather than recomputed at each of its nodes.

    Args:
        name: The process state's name.
        grid: The target's process declaration, whose nodes the row is on.
        grids: The target regime's grids, resolving a conditioning state.
        clip_coordinate: Whether to clip the current value to the outer nodes.
        source_grid: The source regime's declaration of the state, whose nodes the
            current value takes in a solve.
        params_regime: The target, whose parameters give the process's law at run
            time, or `None` for a draw from the source's own process.

    """
    sc = grid.state_conditioned
    if sc is not None:
        # `sc.on` may be absent from `grids`; the callee raises a clear message naming
        # the offending state.
        return _get_conditioned_weights_func(name=name, grid=grid, sc=sc, grids=grids)
    if isinstance(grid, _IIDProcess):
        return _get_entry_weights_for_process(
            name=name, grid=grid, params_regime=params_regime
        )

    clip = clip_coordinate or grid.off_grid in ("clip_lookup", "clip_state")
    if not isinstance(grid, RouwenhorstAR1Process):
        return _get_process_row_func(
            name=name, grid=grid, read="law", clip=clip, params_regime=params_regime
        )
    extends = not clip and grid.off_grid == "extrapolate" and grid.n_points > 1
    return _get_process_row_func(
        name=name,
        grid=grid,
        read="edge",
        clip=clip,
        params_regime=params_regime,
        edge_rows=EdgeRows(
            neighbour=_get_process_row_func(
                name=name,
                grid=grid,
                read="neighbour",
                clip=clip,
                params_regime=params_regime,
            ),
            distance=_get_process_row_func(
                name=name,
                grid=grid,
                read="distance",
                clip=clip,
                params_regime=params_regime,
            ),
            in_solve=not (
                isinstance(source_grid, _ContinuousStochasticProcess)
                and grid.has_same_law_as(source_grid)
            ),
        )
        if extends
        else None,
    )


def _get_process_row_func(
    *,
    name: str,
    grid: _ContinuousStochasticProcess,
    read: Literal["law", "edge", "neighbour", "distance"],
    clip: bool,
    edge_rows: EdgeRows | None = None,
    params_regime: RegimeName | None = None,
) -> Callable[..., FloatND]:
    """Get one read of a process's transition rows at a current value.

    - `"law"`: the law's row at the value (`transition_row_at`), or the node's
      tabulated row where the value is a node.
    - `"edge"`: the tabulated rows blended linearly in the value's coordinate,
      clipped to the nodes, so beyond them the nearest edge node's row.
    - `"neighbour"`: beyond the outer nodes, the row of the node next to the
      nearest edge node; elsewhere the `"edge"` row.
    - `"distance"`: how many edge segments the value lies beyond the outer nodes,
      zero between them.

    With `clip`, the value is clipped to the outer nodes before it is read. With
    `edge_rows`, the function carries them as its `edge_rows` attribute, from which
    the continuation extends linearly beyond the nodes. Parameters supplied at run
    time are read as those of `params_regime` (`process_param_names`).
    """
    n_points = grid.n_points
    fixed_params = dict(grid.params)
    runtime_param_names = process_param_names(
        state=name, params=grid.params_to_pass_at_runtime, params_regime=params_regime
    )
    fixed_law = (
        None
        if runtime_param_names
        else (grid.get_gridpoints(), grid.get_transition_probs())
    )
    args = {
        name: "ContinuousState",
        **{qname: "FloatND" for qname, _ in runtime_param_names},
    }

    @with_signature(args=args, return_annotation="FloatND", enforce=False)
    def row_func(*a: FloatND, **kwargs: FloatND) -> Float1D:  # noqa: ARG001
        # `grid.params` is canonical (0-d JAX scalars) from its own
        # boundary cast; `kwargs` arrive as JAX tracers from JIT.
        process_kw: dict[str, FloatND | IntND] = {
            **fixed_params,
            **{raw: kwargs[qn] for qn, raw in runtime_param_names},
        }
        if fixed_law is None:
            gridpoints = grid.compute_gridpoints(**process_kw)
            transition_probs = grid.compute_transition_probs(**process_kw)
        else:
            gridpoints, transition_probs = fixed_law
        value = kwargs[name]
        if clip:
            value = jnp.clip(value, gridpoints[0], gridpoints[-1])
        if read == "law":
            node = jnp.clip(
                jnp.searchsorted(gridpoints, value, side="left"), 0, n_points - 1
            )
            return jnp.where(
                gridpoints[node] == value,
                transition_probs[node],
                cast("TauchenAR1Process", grid).transition_row_at(
                    from_value=value, **process_kw
                ),
            )
        coordinate = get_irreg_coordinate(value=value, points=gridpoints)
        if read == "distance":
            return jnp.maximum(
                jnp.maximum(coordinate - (n_points - 1), -coordinate), 0.0
            )
        clipped = jnp.clip(coordinate, 0, n_points - 1)
        if read == "neighbour":
            clipped = jnp.where(
                coordinate > n_points - 1,
                n_points - 2,
                jnp.where(coordinate < 0, 1, clipped),
            )
        return map_coordinates(
            input=transition_probs,
            coordinates=(
                jnp.full(n_points, fill_value=clipped),
                jnp.arange(n_points, dtype=jnp.int32),
            ),
        )

    if edge_rows is not None:
        row_func.edge_rows = edge_rows  # ty: ignore[missing-attribute]
    return row_func


def _get_next_for_process(*, grid: Float1D) -> Callable[..., IntND]:
    """Get the next-index function of a process: every node of the target's axis.

    The next-period value of a process lands on the process's own nodes whatever
    its current value, which only selects the weights, so the signature is empty.
    """

    @with_signature(args={}, return_annotation="Int1D")
    def next_func(**kwargs: EconFunctionArg) -> Int1D:  # noqa: ARG001
        return jnp.arange(grid.shape[0], dtype=jnp.int32)

    return next_func


def _get_entry_weights_for_process(
    *, name: str, grid: _IIDProcess, params_regime: RegimeName | None = None
) -> Callable[..., FloatND]:
    """Get the weights of an unconditioned IID process.

    Every row of an IID transition matrix is the same unconditional
    distribution, so the weights are row zero and no current value is needed to
    choose the row. This serves a source that carries the process as much as
    one that enters it. Parameters supplied at run time are read as those of
    `params_regime` (`process_param_names`).
    """
    if grid.params_to_pass_at_runtime:
        fixed_params = dict(grid.params)
        runtime_param_names = process_param_names(
            state=name,
            params=grid.params_to_pass_at_runtime,
            params_regime=params_regime,
        )

        @with_signature(
            args={qname: "FloatND" for qname, _ in runtime_param_names},
            return_annotation="FloatND",
            enforce=False,
        )
        def entry_weights_runtime(*a: FloatND, **kwargs: FloatND) -> Float1D:  # noqa: ARG001
            process_kw: dict[str, FloatND | IntND] = {
                **fixed_params,
                **{raw: kwargs[qn] for qn, raw in runtime_param_names},
            }
            return grid.compute_transition_probs(**process_kw)[0]

        return entry_weights_runtime

    transition_probs = grid.get_transition_probs()

    @with_signature(args={}, return_annotation="FloatND", enforce=False)
    def entry_weights(*args: FloatND, **kwargs: FloatND) -> Float1D:  # noqa: ARG001
        return transition_probs[0]

    return entry_weights


def _get_explicit_entry_weights_for_process(
    *,
    grid: _ContinuousStochasticProcess,
    entry_law: UserFunction,
    physical_name: TransitionFunctionName,
    target: RegimeName,
    state_name: ProcessName,
) -> Callable[..., FloatND]:
    """Get the weights that place a declared entry value on a process's nodes.

    A declared entry law names a physical value, but a discretized process holds
    its value function only at its nodes, so that value additionally reaches the
    engine as the coefficients expressing it in that node basis — the hat weights
    of linear interpolation. On a node the weights are one-hot, so naming a
    support point reads that point alone; between nodes the continuation is the
    linear interpolation of the target's value function, which is the only
    reading its nodes support.

    The weights name the physical value by its public `next_<state>` name and
    take whatever that producer yields, instead of closing over the law and
    calling it themselves. That is what keeps one law with one value: the weights,
    any dependent transition, the diagnostics, and simulation all resolve the same
    producer, so none of them can be handed a different number. The next-state and
    basis-weight DAGs are separate closures, so a state-dependent producer may be
    evaluated once in each; both evaluate the same deterministic function on the
    same inputs, so the duplication costs work, never agreement.

    The support is the contract. A value outside it has no representation on the
    target's nodes, so it is an error rather than something to approximate:

    - A constant landing on a fixed support is checked at construction.
    - A live support or landing cannot be checked until it runs, so an
      out-of-support value yields `NaN` weights. That reaches the caller's
      value function, where the existing solve-time check reports it under the
      caller's `log_level` rather than publishing a continuation the support
      cannot justify.

    Args:
        grid: The target's process grid. A joint output may replace a carried
            runtime process with a physical landing.
        entry_law: The source's declared law for this state. Read only while the
            model builds, to reject a state-independent out-of-support value.
        physical_name: Unqualified `next_<state>` name under which the target's
            bundle publishes the physical value these weights place.
        target: Regime the law leads into, named in the rejection message.
        state_name: Process the law enters, named in the rejection message.

    Returns:
        Callable taking the physical next-state value, returning one weight per
        node.

    Raises:
        ModelInitializationError: If a state-independent law names a value
            outside the process's support.

    """
    names = process_param_names(
        state=state_name, params=grid.params_to_pass_at_runtime, params_regime=target
    )
    fixed_points = None if names else grid.to_jax()
    n_points = grid.n_points
    law_annotations = get_annotations(entry_law)
    law_reads_nothing = not [name for name in law_annotations if name != "return"]
    # The DAG requires a consumer to annotate a producer's output the way the
    # producer declares it, so the physical value's annotation is read off the law
    # that produces it rather than assumed.
    physical_annotation = law_annotations.get("return", "FloatND")

    if law_reads_nothing:
        declared_arr = jnp.asarray(entry_law())
        if declared_arr.ndim != 0:
            msg = (
                f"The entry law for stochastic process '{state_name}' of regime "
                f"'{target}' returns an array of shape {declared_arr.shape}, but "
                f"an entry law names one value: the point on the target's "
                f"support the source hands over. A law naming several values is "
                f"a distribution, which the process already carries — drop the "
                f"law to enter at the process's own law, or return the single "
                f"value to enter at."
            )
            raise ModelInitializationError(msg)
        if fixed_points is not None:
            lower = float(fixed_points[0])
            upper = float(fixed_points[-1])
            declared = float(declared_arr)
            if not lower <= declared <= upper:
                msg = (
                    f"The entry law for stochastic process '{state_name}' of regime "
                    f"'{target}' names {declared}, which is outside that process's "
                    f"support [{lower}, {upper}]. The target holds its value "
                    f"function on that process's nodes and has no representation "
                    f"beyond them, so an entry law must name a value the process "
                    f"can represent. Widen the process — a larger 'n_std' or "
                    f"'sigma' — or enter at a value inside its range."
                )
                raise ModelInitializationError(msg)

    @with_signature(
        args={
            physical_name: physical_annotation,
            **{name: "FloatND" for name, _ in names},
        },
        return_annotation="FloatND",
        enforce=False,
    )
    def explicit_entry_weights(*args: FloatND, **kwargs: FloatND) -> Float1D:  # noqa: ARG001
        value = kwargs[physical_name]
        gridpoints = (
            grid.compute_gridpoints(
                **grid.params, **{field: kwargs[name] for name, field in names}
            )
            if fixed_points is None
            else fixed_points
        )
        coordinate = get_process_coordinate(value=value, nodes=gridpoints)
        distance = jnp.abs(jnp.arange(n_points, dtype=gridpoints.dtype) - coordinate)
        weights = jnp.clip(1.0 - distance, 0.0, 1.0)
        # Outside the support every hat is zero, which would read as a silent
        # zero continuation. Poison it instead, so the solve-time check names
        # the regime and period rather than publishing an unjustified value.
        #
        # The test is on the physical value, not its coordinate. A coordinate
        # only stands in for the value where the map is invertible, which it is
        # not on a support of one node: there every value shares the sole index,
        # so a coordinate test would accept the whole real line.
        on_support = (value >= gridpoints[0]) & (value <= gridpoints[-1])
        return jnp.where(on_support, weights, jnp.nan)

    return explicit_entry_weights


def _validate_categoricals(
    *,
    user_regimes: frozendict[RegimeName, UserRegime],
    reachability: ModelReachability,
) -> None:
    """Validate that simple transitions don't span mismatched discrete grids.

    When a non-per-target-dict transition is used for a `DiscreteGrid` state, the same
    function is applied to the targets retained by its phase graph. If a target has
    different categories for that state, JAX silently clips indices producing wrong
    results.

    Also validates that the `ordered` flag is consistent across regimes for the same
    discrete state variable. Mixed ordered flags (one True, one False) are not allowed.

    When both regimes are ordered with different categories, the per-regime orderings
    are merged via topological sort. If the merge is ambiguous or contradictory, an
    error is raised.

    Raises:
        ModelInitializationError: If a category count mismatch or ordered flag
            inconsistency is found.

    """
    error_messages: list[str] = []

    for source_name, source_regime in sorted(user_regimes.items()):
        for state_name in sorted(source_regime.state_transitions):
            raw = source_regime.state_transitions[state_name]
            source_grid = None
            target_names: set[RegimeName] = set()
            for phase in ("solution", "simulation"):
                variant = (
                    (raw.solve if phase == "solution" else raw.simulate)
                    if isinstance(raw, Phased)
                    else raw
                )
                phase_grid = _get_simple_transition_discrete_grid(
                    user_regime=source_regime, state_name=state_name, raw=variant
                )
                if phase_grid is not None:
                    source_grid = phase_grid
                    target_names.update(
                        reachability.for_phase(phase).union_targets(source=source_name)
                    )
            if source_grid is None:
                continue

            for target_regime_name in sorted(target_names):
                target_grid = user_regimes[target_regime_name].states.get(state_name)
                if not isinstance(target_grid, DiscreteGrid):
                    continue

                if source_grid.categories != target_grid.categories:
                    error_messages.append(
                        f"Discrete state '{state_name}' in regime '{source_name}' "
                        f"has categories {source_grid.categories}, but regime "
                        f"'{target_regime_name}' has categories "
                        f"{target_grid.categories}. A single transition function "
                        f"cannot map between different category sets — use a "
                        f"per-target dict in state_transitions to specify the "
                        f"mapping for each target regime.",
                    )

    # Validate ordered flag consistency across regimes
    error_messages.extend(_ordered_flag_errors(user_regimes=user_regimes))

    if error_messages:
        raise ModelInitializationError(format_messages(tuple(error_messages)))


def compute_merged_discrete_categories(
    user_regimes: frozendict[RegimeName, UserRegime],
) -> tuple[frozendict[str, tuple[str, ...]], frozendict[str, bool]]:
    """Compute merged categories and ordered flags for all discrete variables.

    Returns:
        Tuple of (categories dict, ordered_flags dict).

    """
    categories: dict[str, tuple[str, ...]] = {}
    ordered_flags: dict[str, bool] = {}
    for var_name, entries in _discrete_grids_by_variable(user_regimes).items():
        first_grid = entries[0][1]
        ordered_flags[var_name] = first_grid.ordered

        all_cats = [grid.categories for _, grid in entries]
        if len(set(all_cats)) <= 1:
            categories[var_name] = first_grid.categories
            continue

        if not first_grid.ordered:
            # This is the output-label vocabulary, not a local code layout.
            # Every regime keeps its own code-to-label decoder; publish the
            # union so pandas does not turn another regime's labels into NA.
            categories[var_name] = tuple(
                sorted({category for cats in all_cats for category in cats})
            )
            continue

        merged = _merge_ordered_categories(
            tuple((rn, grid.categories) for rn, grid in entries)
        )
        # Validation already passed, so merge must succeed
        assert merged is not None  # noqa: S101
        categories[var_name] = merged

    return frozendict(categories), frozendict(ordered_flags)


def _discrete_grids_by_variable(
    user_regimes: frozendict[RegimeName, UserRegime],
) -> frozendict[str, tuple[tuple[RegimeName, DiscreteGrid], ...]]:
    """Return each discrete state or action with its declarations by regime name.

    A variable's declarations are in the order of the regime names, so the first
    one does not depend on the order `user_regimes` is in.
    """
    declared = tuple(
        (var_name, regime_name, grid)
        for regime_name in sorted(user_regimes)
        for user_regime in (user_regimes[regime_name],)
        for var_name, grid in sorted(
            {**user_regime.states, **user_regime.actions}.items()
        )
        if isinstance(grid, DiscreteGrid)
    )
    return frozendict(
        {
            var_name: tuple(
                (regime_name, grid)
                for name, regime_name, grid in declared
                if name == var_name
            )
            for var_name, _, _ in declared
        }
    )


def _ordered_flag_errors(
    *, user_regimes: frozendict[RegimeName, UserRegime]
) -> tuple[str, ...]:
    """Return the errors of inconsistent ordered flags across discrete variables.

    For each discrete state/action variable that appears in multiple regimes:
    - Mixed ordered flags (True in one, False in another) -> error.
    - Both ordered with different categories -> merge via topological sort; ambiguous
      or contradictory merges -> error.
    """
    error_messages: list[str] = []
    for var_name, entries in sorted(_discrete_grids_by_variable(user_regimes).items()):
        if len(entries) < 2:  # noqa: PLR2004
            continue

        ordered_flags = {grid.ordered for _, grid in entries}
        if len(ordered_flags) > 1:
            regime_details = ", ".join(
                f"'{rn}' (ordered={g.ordered})" for rn, g in entries
            )
            error_messages.append(
                f"Discrete variable '{var_name}' has inconsistent ordered flags "
                f"across regimes: {regime_details}. All regimes must agree on "
                f"whether the variable is ordered or unordered.",
            )
            continue

        (is_ordered,) = ordered_flags
        if not is_ordered:
            continue

        # Both ordered — check if categories differ and need merging
        all_categories = [grid.categories for _, grid in entries]
        if len(set(all_categories)) <= 1:
            continue

        # Attempt topological sort merge
        merged = _merge_ordered_categories(
            tuple((rn, grid.categories) for rn, grid in entries)
        )
        if merged is None:
            regime_details = ", ".join(
                f"'{rn}': {list(g.categories)}" for rn, g in entries
            )
            error_messages.append(
                f"Discrete variable '{var_name}' is ordered in multiple regimes "
                f"with different categories that cannot be merged into a unique "
                f"total order. Regime orderings: {regime_details}.",
            )
    return tuple(error_messages)


def _merge_ordered_categories(
    regime_categories: tuple[tuple[str, tuple[str, ...]], ...],
) -> tuple[str, ...] | None:
    """Merge per-regime category orderings into a total order via topological sort.

    Each regime contributes a chain of ordering constraints from its field declaration
    order. Returns the unique total order if one exists, or None if ambiguous or
    contradictory.
    """
    edges, all_nodes, in_degree = _build_ordering_graph(regime_categories)
    return _unique_topological_sort(
        edges=edges, all_nodes=all_nodes, in_degree=in_degree
    )


def _build_ordering_graph(
    regime_categories: tuple[tuple[str, tuple[str, ...]], ...],
) -> tuple[frozendict[str, frozenset[str]], frozenset[str], frozendict[str, int]]:
    """Build a directed graph of ordering constraints from regime categories."""
    edges: dict[str, set[str]] = defaultdict(set)
    all_nodes: set[str] = set()
    in_degree: dict[str, int] = defaultdict(int)

    for _regime_name, categories in regime_categories:
        for cat in categories:
            all_nodes.add(cat)
            if cat not in in_degree:
                in_degree[cat] = 0
        for i in range(len(categories) - 1):
            a, b = categories[i], categories[i + 1]
            if b not in edges[a]:
                edges[a].add(b)
                in_degree[b] += 1

    return (
        frozendict({node: frozenset(targets) for node, targets in edges.items()}),
        frozenset(all_nodes),
        frozendict(in_degree),
    )


def _unique_topological_sort(
    *,
    edges: frozendict[str, frozenset[str]],
    all_nodes: frozenset[str],
    in_degree: frozendict[str, int],
) -> tuple[str, ...] | None:
    """Return the unique topological order, or None if ambiguous or cyclic."""
    remaining = dict(in_degree)
    queue = [n for n in all_nodes if remaining[n] == 0]  # noqa: MOR006 - a second ready node returns None, so this order is never used
    result: list[str] = []

    while queue:
        if len(queue) > 1:
            return None
        node = queue[0]
        queue = []
        result.append(node)
        for neighbor in sorted(edges.get(node, frozenset())):
            remaining[neighbor] -= 1
            if remaining[neighbor] == 0:
                queue.append(neighbor)

    if len(result) != len(all_nodes):
        return None

    return tuple(result)


def _get_simple_transition_discrete_grid(
    *, user_regime: UserRegime, state_name: StateName, raw: StateTransitionEntry
) -> DiscreteGrid | None:
    """Return the source DiscreteGrid for a simple transition.

    Returns None if the transition is a per-target dict, an identity law
    (fixed state), not a DiscreteGrid, or the state is not present in the
    source regime.

    `raw` is one phase's variant: the caller unwraps a `Phased` entry, which is not
    itself a Mapping and would otherwise read a pair of per-target dicts as one
    broadcast law.

    """
    # Per-target dicts handle category differences explicitly
    if isinstance(raw, Mapping) and not isinstance(raw, StochasticTransition):
        return None
    # An identity law (fixed state) only maps within its own regime
    if isinstance(raw, _IdentityTransition):
        return None
    # Target-only state — no source grid to compare
    if state_name not in user_regime.states:
        return None
    source_grid = user_regime.states[state_name]
    return source_grid if isinstance(source_grid, DiscreteGrid) else None


def build_regime_transition_probs_functions(
    *,
    functions: EconFunctionsMapping,
    compute_regime_transition_probs: TransitionFunction | None,
    grid_order: tuple[StateOrActionName, ...],
    regime_names_to_ids: RegimeNamesToIds,
    flat_param_names: frozenset[QualifiedName],
    is_stochastic: bool,
    enable_jit: bool,
    shape: Literal["grid", "per_agent"],
    next_regime_cells: frozendict[RegimeName, EconFunction] | None = None,
) -> RegimeTransitionFunction | VmappedRegimeTransitionFunction:
    """Build a regime transition probability function in the given shape.

    Args:
        functions: Immutable mapping of function names to internal user functions.
        compute_regime_transition_probs: The user's coarse next_regime
            function; `None` for per-target regime transitions.
        grid_order: State and action names in the phase layout.
        regime_names_to_ids: Immutable mapping of regime names to integer indices.
        flat_param_names: Frozenset of flat parameter names in the engine's
            binding vocabulary.
        is_stochastic: Whether the regime transition is stochastic.
        enable_jit: Whether to JIT-compile the functions.
        shape: How the function is evaluated, whichever phase's law it holds:
            - `"grid"` ⇒ on grid arguments, as the solve step and validation do;
            - `"per_agent"` ⇒ vmapped over agents, as simulation does.
        next_regime_cells: Per-target regime transition probability functions;
            `None` for coarse regime transitions.

    """
    next_regime = _concatenated_regime_transition_probs(
        functions=functions,
        compute_regime_transition_probs=compute_regime_transition_probs,
        regime_names_to_ids=regime_names_to_ids,
        is_stochastic=is_stochastic,
        next_regime_cells=next_regime_cells,
    )
    if shape == "grid":
        return jax.jit(next_regime) if enable_jit else next_regime

    per_agent = per_agent_regime_transition_probs(
        next_regime=next_regime,
        grid_order=grid_order,
        flat_param_names=flat_param_names,
        target_regime_names=_route_target_regime_names(
            regime_names_to_ids=regime_names_to_ids,
            next_regime_cells=next_regime_cells,
        ),
    )
    next_regime_vmapped = vmap_1d(
        func=cast("RegimeTransitionFunction", per_agent.function),
        variables=per_agent.agent_arg_names,
    )

    return jax.jit(next_regime_vmapped) if enable_jit else next_regime_vmapped


def _concatenated_regime_transition_probs(
    *,
    functions: EconFunctionsMapping,
    compute_regime_transition_probs: TransitionFunction | None,
    regime_names_to_ids: RegimeNamesToIds,
    is_stochastic: bool,
    next_regime_cells: frozendict[RegimeName, EconFunction] | None,
) -> RegimeTransitionFunction:
    """Compose one regime's transition probabilities out of the model DAG."""
    if next_regime_cells is not None:
        wrapped_regime_transition_probs = _assemble_granular_regime_transition_probs(
            target_order=_route_target_regime_names(
                regime_names_to_ids=regime_names_to_ids,
                next_regime_cells=next_regime_cells,
            ),
            next_regime_cells=next_regime_cells,
        )
    else:
        if compute_regime_transition_probs is None:
            msg = "Either a coarse regime transition or per-target cells is required."
            raise ModelInitializationError(msg)
        # Wrap deterministic next_regime to return one-hot probability array
        if is_stochastic:
            probs_func = compute_regime_transition_probs
        else:
            probs_func = _wrap_deterministic_regime_transition(
                func=compute_regime_transition_probs,
                regime_names_to_ids=regime_names_to_ids,
            )

        # Wrap to convert array output to dict format
        wrapped_regime_transition_probs = _wrap_regime_transition_probs(
            func=probs_func, regime_names_to_ids=regime_names_to_ids
        )

    functions_pool = dict(functions) | {
        "regime_transition_probs": wrapped_regime_transition_probs
    }
    return concatenate_functions(
        functions=functions_pool,
        targets="regime_transition_probs",
        enforce_signature=False,
        set_annotations=True,
    )


def build_per_agent_regime_transition_probs(
    *,
    functions: EconFunctionsMapping,
    compute_regime_transition_probs: TransitionFunction | None,
    grid_order: tuple[StateOrActionName, ...],
    regime_names_to_ids: RegimeNamesToIds,
    flat_param_names: frozenset[QualifiedName],
    is_stochastic: bool,
    next_regime_cells: frozendict[RegimeName, EconFunction] | None = None,
) -> _PerAgentFunction:
    """Build the regime-transition probabilities at one agent's state cell."""
    return per_agent_regime_transition_probs(
        next_regime=_concatenated_regime_transition_probs(
            functions=functions,
            compute_regime_transition_probs=compute_regime_transition_probs,
            regime_names_to_ids=regime_names_to_ids,
            is_stochastic=is_stochastic,
            next_regime_cells=next_regime_cells,
        ),
        grid_order=grid_order,
        flat_param_names=flat_param_names,
        target_regime_names=_route_target_regime_names(
            regime_names_to_ids=regime_names_to_ids,
            next_regime_cells=next_regime_cells,
        ),
    )


def _route_target_regime_names(
    *,
    regime_names_to_ids: RegimeNamesToIds,
    next_regime_cells: frozendict[RegimeName, EconFunction] | None,
) -> tuple[RegimeName, ...]:
    """Return the regimes a transition body publishes a probability for, in order.

    Both forms follow regime IDs. A granular transition omits undeclared cells.
    """
    return tuple(
        name
        for name in by_position(
            items=regime_names_to_ids, position=regime_names_to_ids.__getitem__
        )
        if next_regime_cells is None or name in next_regime_cells
    )


def per_agent_regime_transition_probs(
    *,
    next_regime: RegimeTransitionFunction,
    grid_order: tuple[StateOrActionName, ...],
    flat_param_names: frozenset[QualifiedName],
    target_regime_names: tuple[RegimeName, ...],
) -> _PerAgentFunction:
    """Return the regime-transition probabilities at one agent's state cell.

    The body accepts every state the regime declares, whether or not the
    transition reads it, because a transition function with no argument at all
    cannot be mapped over the agent axis. `target_regime_names` is the key
    order the body's own probability mapping carries.
    """
    sig_args = list(inspect.signature(next_regime).parameters)
    next_regime_accepting_all = with_signature(
        next_regime,
        args=sig_args + [state for state in grid_order if state not in sig_args],
    )
    return _PerAgentFunction(
        function=next_regime_accepting_all,
        agent_arg_names=_get_vmap_params(
            all_args=tuple(inspect.signature(next_regime_accepting_all).parameters),
            flat_param_names=flat_param_names,
        ),
        output_roles=route_output_roles(target_regime_names=target_regime_names),
    )


def _assemble_granular_regime_transition_probs(
    *,
    target_order: tuple[RegimeName, ...],
    next_regime_cells: frozendict[RegimeName, EconFunction],
) -> Callable[..., frozendict[RegimeName, FloatND]]:
    """Assemble per-target probability cells into the probs-dict contract.

    Produces the same regime-name → probability mapping that
    `_wrap_regime_transition_probs` builds from a coarse probability vector,
    restricted to the declared targets: omitted regimes are structurally
    unreachable.

    Args:
        target_order: Declared cells in regime ID order.
        next_regime_cells: Per-target probability functions with qname params.

    Returns:
        A function over the union of the cells' arguments returning an
        immutable mapping of declared regime names to probability scalars.

    """
    cell_arg_names = {
        target: tuple(inspect.signature(next_regime_cells[target]).parameters)
        for target in target_order
    }
    merged_annotations: dict[str, str] = {}
    for target in target_order:
        annotations = get_annotations(next_regime_cells[target])
        for name in cell_arg_names[target]:
            merged_annotations[name] = annotations[name]
    return_annotation = frozendict[RegimeName, FloatND]

    @with_signature(args=merged_annotations, return_annotation=return_annotation)
    def regime_transition_probs(
        **kwargs: FloatND | IntND | int,
    ) -> frozendict[RegimeName, FloatND]:
        return frozendict(
            {
                target_regime_name: jnp.asarray(
                    next_regime_cells[target_regime_name](
                        **{
                            name: kwargs[name]
                            for name in cell_arg_names[target_regime_name]
                        }
                    )
                )
                for target_regime_name in target_order
            }
        )

    # Pin `__annotations__` on the final wrapper: `concatenate_functions`
    # reads `__annotations__` (not `__signature__`) to reconcile the DAG.
    regime_transition_probs.__annotations__ = {
        **merged_annotations,
        "return": return_annotation,
    }
    return regime_transition_probs


def _wrap_regime_transition_probs(
    *,
    func: TransitionFunction,
    regime_names_to_ids: RegimeNamesToIds,
) -> Callable[..., frozendict[RegimeName, FloatND]]:
    """Wrap next_regime function to convert array output to dict format.

    The next_regime function returns a JAX array of probabilities indexed by
    the regime's id. This wrapper converts the array to dict format for internal
    processing.

    Args:
        func: The user's next_regime function (with qname parameters).
        regime_names_to_ids: Immutable mapping of regime names to integer indices.

    Returns:
        A wrapped function that returns an immutable mapping of regime
        names to probability scalars.

    """
    regime_names = by_position(
        items=regime_names_to_ids, position=regime_names_to_ids.__getitem__
    )

    # The return annotation describes the regime-name → probability mapping;
    # `func`'s own return annotation (a bare probability array) does not
    # survive the conversion and must not be carried through.
    annotations = get_annotations(func)
    annotations.pop("return", None)
    return _RegimeTransitionProbsByName(
        func=func,
        regime_names=tuple(regime_names),
        annotations=frozendict(annotations),
    )


@dataclass(frozen=True, eq=False, kw_only=True)
class _RegimeTransitionProbsByName:
    """A regime-probability vector as a regime-name → probability mapping.

    A frozen callable instance rather than a nested function: the beartype claw
    memoizes every function it decorates, so a function defined per model build
    would pin that build's transition after the model is dropped.
    """

    func: TransitionFunction
    """The transition, returning one probability per regime id."""
    regime_names: tuple[RegimeName, ...]
    """The regime names in regime-id order."""
    # Annotation objects: classes, aliases or strings, whatever the callable declares.
    annotations: frozendict[ParameterName, AnnotationForm]
    """The transition's argument annotations, without its return."""

    def __post_init__(self) -> None:
        return_annotation = frozendict[RegimeName, FloatND]
        for name in ("__module__", "__name__", "__qualname__", "__doc__"):
            value = getattr(self.func, name, None)
            if value is not None:
                object.__setattr__(self, name, value)
        object.__setattr__(self, "__wrapped__", self.func)
        object.__setattr__(
            self,
            "__signature__",
            inspect.Signature(
                [
                    inspect.Parameter(
                        name,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        annotation=self.annotations[name],
                    )
                    for name in inspect.signature(self.func).parameters
                    if name in self.annotations
                ],
                return_annotation=return_annotation,
            ),
        )
        object.__setattr__(
            self,
            "__annotations__",
            {**self.annotations, "return": return_annotation},
        )

    @no_type_check
    def __call__(
        self, *args: EconFunctionArg, **kwargs: EconFunctionArg
    ) -> frozendict[RegimeName, FloatND]:
        result = self.func(*args, **kwargs)
        _fail_if_not_one_entry_per_regime(
            result=result, n_regimes=len(self.regime_names)
        )
        return frozendict(
            {name: result[idx] for idx, name in enumerate(self.regime_names)}
        )


def _fail_if_not_one_entry_per_regime(*, result: FloatND, n_regimes: int) -> None:
    """Refuse a regime-probability vector that is not indexed by every regime id.

    The vector's length is static under tracing, so the check costs nothing at
    runtime. Without it, indexing past a short vector clamps to its last entry
    and silently assigns that entry's mass to every missing regime.
    """
    n_entries = jnp.shape(result)[-1] if jnp.ndim(result) else 1
    if n_entries != n_regimes:
        raise InvalidRegimeTransitionProbabilitiesError(
            f"A vector regime transition returned {n_entries} entries, but the "
            f"model has {n_regimes} regime ids. Return one probability per "
            "regime id, in `regime_id_class` order; `targets` names the "
            "support, not the vector's layout."
        )


def _target_state_qname(law_qname: QualifiedName) -> QualifiedName:
    """Name the target's state that the law `<target>__next_<state>` moves."""
    *target, law_name = tree_path_from_qname(law_qname)
    return qname_from_tree_path((*target, law_name.removeprefix("next_")))


def _as_next_state_role(*, func: EconFunction, grid: Grid | None) -> EconFunction:
    """Convert a deterministic law's output to its target state's kind.

    This is where the engine receives a user's next state: a continuous target
    reads the canonical float dtype and a discrete target an integer code, so a
    law may return `1`, `True` or an integer array. An identity law already
    returns the state's own kind, and an additive shock law converts its own sum:
    the shock average recognizes it by its type.
    """
    if grid is None or isinstance(func, _IdentityTransition | AdditiveShockTransition):
        return func
    return in_role(func=func, role=target_role(grid), kind="Law")


@dataclass(frozen=True, eq=False, kw_only=True)
class _OneHotRegimeTransition:
    """A deterministic regime selector's code as a one-hot probability vector.

    A frozen callable instance rather than a nested function: the beartype claw
    memoizes every function it decorates, so a function defined per model build
    would pin that build's selector after the model is dropped.
    """

    func: TransitionFunction
    """The deterministic selector, returning a regime code."""
    n_regimes: int
    """The number of regimes, the length of the one-hot vector."""

    def __post_init__(self) -> None:
        for name in ("__module__", "__name__", "__qualname__", "__doc__"):
            value = getattr(self.func, name, None)
            if value is not None:
                object.__setattr__(self, name, value)
        object.__setattr__(self, "__wrapped__", self.func)

    @no_type_check
    def __call__(self, *args: EconFunctionArg, **kwargs: EconFunctionArg) -> FloatND:
        return jax.nn.one_hot(self.func(*args, **kwargs), self.n_regimes)


def _wrap_deterministic_regime_transition(
    *,
    func: TransitionFunction,
    regime_names_to_ids: RegimeNamesToIds,
) -> TransitionFunction:
    """Wrap deterministic next_regime to return one-hot probability array.

    Converts a deterministic regime transition function that returns an integer
    regime ID to a function that returns a one-hot probability array, matching
    the interface of stochastic regime transitions.

    Args:
        func: The user's deterministic next_regime function (returns int).
        regime_names_to_ids: Immutable mapping of regime names to integer indices.

    Returns:
        A wrapped function that returns a one-hot probability array.

    """
    # Preserve original annotations but update return type
    annotations = {k: v for k, v in get_annotations(func).items() if k != "return"}

    wrapped = with_signature(args=annotations, return_annotation="FloatND")(
        _OneHotRegimeTransition(
            func=in_role(func=func, role=OutputRole.CODE, kind="Regime selector"),
            n_regimes=len(regime_names_to_ids),
        )
    )

    # Pin `__annotations__` on the final wrapper: `concatenate_functions`
    # reads `__annotations__` (not `__signature__`) to reconcile the DAG, and
    # the decorator stack can drop them when `func` carries deferred (PEP 649)
    # annotations through `functools.wraps`.
    wrapped.__annotations__ = {**annotations, "return": "FloatND"}
    return wrapped


def _get_vmap_params(
    *,
    all_args: tuple[ReferenceName, ...],
    flat_param_names: frozenset[QualifiedName],
) -> tuple[str, ...]:
    """Get parameter names that should be vmapped (states and actions)."""
    non_vmap = {"period", "age"} | flat_param_names
    return tuple(arg for arg in all_args if arg not in non_vmap)


def _query_periods_without_co_map(
    *,
    query_periods: tuple[int, ...],
    co_map_state_names: tuple[StateName, ...],
    regime_name: RegimeName,
    active_periods: tuple[int, ...],
    user_regimes: frozendict[RegimeName, UserRegime],
    period_regimes: PeriodRegimes | None,
) -> tuple[int, ...]:
    """Return the periods whose Q/F a query evaluates.

    A regime that co-maps a state adds the periods in which it has a composition action,
    as `SolverBuildContext.user_regimes_at` resolves it: a composition action's root is
    a query too, so it reads the state's whole axis there.
    """
    if not co_map_state_names:
        return query_periods
    composition_periods = (
        period
        for period in active_periods
        if (
            user_regimes
            if period_regimes is None
            else period_regimes.by_period.get(period, user_regimes)
        )[regime_name].composition_action
        is not None
    )
    return tuple(sorted({*query_periods, *composition_periods}))


def _co_map_state_names(
    *,
    state_names: tuple[StateName, ...],
    sharded_state_names: frozenset[StateName],
    transitions: TransitionFunctionsMapping,
    grids: frozendict[StateOrActionName, Grid],
) -> tuple[StateName, ...]:
    """Return distributed, identity discrete states in state-axis order.

    A state qualifies when it is explicitly sharded and its law of motion is the
    identity in every target bundle that carries it — so its next value equals its
    current value, and the continuation V can be read from the device-local slice
    rather than all-gathered. Sharded discrete states sort first within the leading
    discrete group. Continuous identity states still require the full interpolation
    line and must never enter this leading discrete-axis slice optimization.
    """
    co_map: list[StateName] = []
    for name in state_names:
        if name not in sharded_state_names or not isinstance(grids[name], DiscreteGrid):
            continue
        next_key = f"next_{name}"
        if any(next_key in bundle for bundle in transitions.values()) and all(
            getattr(bundle[next_key], "_is_auto_identity", False)
            for bundle in transitions.values()
            if next_key in bundle
        ):
            co_map.append(name)
    return tuple(co_map)


def _counts_raise_landings(
    *,
    gated_continuations: frozendict[RegimeName, GatedContinuationSchedule],
) -> bool:
    """Return whether the source counts its raise-rule landings inside the kernel.

    A gated edge decides which branch a landing is reached through only once the
    values are known, so such a source counts its landings inside the solve
    kernel, where they are, rather than in the preflight, where they are not.
    """
    return bool(gated_continuations)


def _lottery_contraction_source(
    *,
    solver: Solver,
    state_grids: frozendict[StateName, Grid],
    action_names: tuple[ActionName, ...],
    counts_raise_landings: bool,
    current_values_on_nodes: bool,
    current_shock_names: frozenset[ReferenceName],
) -> LotteryContractionSource | None:
    """Return what the source contributes to contracting its draws, or `None`.

    Contraction is a `GridSearch` option. A source that counts its raise-rule
    landings reads every continuation's nodes as nodes, so its solve contracts
    nothing; its simulation then contracts nothing either, to read the solve's Q.
    """
    if (
        not isinstance(solver, GridSearch)
        or not solver.lottery_contraction
        or counts_raise_landings
    ):
        return None
    return LotteryContractionSource(
        state_grids=state_grids,
        action_names=frozenset(action_names),
        current_values_on_nodes=current_values_on_nodes,
        current_shock_names=current_shock_names,
    )


def _fail_if_certainty_equivalent_reads_averaged_shocks(
    *,
    user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    reachability: ModelReachability,
    current_iid_bindings: frozendict[
        tuple[RegimeName, Phase, ShockGroupName], ShockBinding
    ],
) -> None:
    """Refuse a nonlinear certainty equivalent into a regime with current shocks.

    Such a regime publishes its value averaged over the group's nodes, so the
    certainty equivalent of the regime before it would act on a plain average. A
    group solved on the node-state axis has no binding here: its nodes are states.

    Raises:
        UnsupportedOperationError: Some regime with a nonlinear certainty equivalent
            leads into a regime that reads a shock group.

    """
    groups_read = {
        name: sorted(
            {group for owner, _, group in current_iid_bindings if owner == name}
        )
        for name in user_regimes
    }
    pairs = sorted(
        {
            (source, target)
            for phase in (reachability.solution, reachability.simulation)
            for targets_by_source in phase.targets_by_period
            for source, targets in targets_by_source.items()
            if aggregates_nonlinearly(
                user_regimes[source]._certainty_equivalent  # noqa: SLF001 - frozen engine view
            )
            for target in targets
            if groups_read[target]
        }
    )
    if pairs:
        cases = "; ".join(
            f"{source!r} leads into {target!r}, which reads "
            f"{', '.join(map(repr, groups_read[target]))}"
            for source, target in pairs
        )
        msg = (
            "A nonlinear certainty equivalent cannot be combined with a shock group "
            "that the next regime reads in its own period: the value of that regime "
            "is already averaged over the shock, so this risk would be treated as if "
            f"the agent were risk neutral. Affected: {cases}. Declare the shock as an "
            "IID process state in `Regime(states=...)` instead, for example "
            "`NormalIIDProcess`; the certainty equivalent then reads the value at "
            "each of its nodes."
        )
        raise UnsupportedOperationError(msg)


def _current_shock_names(
    *,
    current_iid_bindings: frozendict[ShockGroupName, ShockBinding],
    has_composition_action: bool = True,
) -> frozenset[ReferenceName]:
    """Return the regime's current shocks a query binds after building its tables.

    A query binds them per information row inside its loops. A composition action's root
    query reads the regime's own Q, so with `has_composition_action` false its ordinary
    Q, read by no query, gets none.
    """
    if not has_composition_action:
        return frozenset()
    return frozenset(
        name
        for binding in current_iid_bindings.values()
        for name in binding.group.shocks
    )


def _fail_if_blocked_regime_reads_unsupported_inputs(
    *,
    regime_name: RegimeName,
    invariant_bindings: tuple[StateName, ...],
    edge_reference_regimes: tuple[RegimeName, ...],
) -> None:
    """Refuse blocking a regime that reads an edge reference.

    Raises:
        ExecutionPlanningError: The regime binds an invariant state and reads a
            gated-edge reference value.

    """
    if not invariant_bindings:
        return
    failures = [
        *(
            f"reads the edge-reference value of {name!r}"
            for name in edge_reference_regimes
        ),
    ]
    if failures:
        msg = (
            f"ExecutionConfig.invariant_block_widths cannot block regime "
            f"{regime_name!r}: it " + "; ".join(failures) + ". Remove "
            f"{invariant_bindings[0]!r} from ExecutionConfig.invariant_block_widths "
            "to solve it unblocked."
        )
        raise ExecutionPlanningError(msg)


def _build_period_state_axes(
    *,
    regime_name: RegimeName,
    grid_schedule: AgeGridSchedule | None,
    active_periods: tuple[int, ...],
) -> frozendict[int, frozendict[StateOrActionName, Float1D]] | None:
    """Per-period node arrays for this regime's age-specialized continuous states.

    Read straight from the schedule: every state declared via `AgeSpecializedGrid`
    gets an explicit per-period axis table (the period's concrete grid nodes, so V
    is tabulated on the current grid), regardless of whether some resolved values
    happen to be equal. Returns `{period: {state: nodes}}`, or `None` when the
    regime has no age-specialized state (age-invariant regimes are unchanged).
    """
    if grid_schedule is None or not active_periods:
        return None
    specialized = grid_schedule.specialized_states_by_regime.get(
        regime_name, frozenset()
    )
    if not specialized:
        return None
    return frozendict(
        {
            period: frozendict(
                {
                    state_name: grid_schedule.by_period[period][regime_name][
                        state_name
                    ].nodes
                    for state_name in sorted(specialized)
                }
            )
            for period in active_periods
        }
    )


def _grids_by_period(
    *,
    regime_name: RegimeName,
    grids: frozendict[StateOrActionName, Grid],
    grid_schedule: AgeGridSchedule | None,
    periods: tuple[int, ...],
) -> frozendict[int, frozendict[StateOrActionName, Grid]]:
    """Return `grids` with the age-specialized states' grids built at each period.

    Empty for a regime without such a state. Periods with the same signatures and
    nodes share one mapping, so the programs that read it are shared as well.
    """
    if grid_schedule is None or not grid_schedule.specialized_states_by_regime.get(
        regime_name
    ):
        return frozendict({})
    resolved = {
        period: grid_schedule.by_period[period][regime_name] for period in periods
    }
    keys = {
        period: frozenset(
            (name, entry.signature, np.asarray(entry.nodes).tobytes())
            for name, entry in at_period.items()
        )
        for period, at_period in resolved.items()
    }
    by_key = {
        keys[period]: frozendict(
            {**grids, **{name: entry.grid for name, entry in at_period.items()}}
        )
        for period, at_period in resolved.items()
    }
    return frozendict({period: by_key[keys[period]] for period in periods})


@dataclass(frozen=True, kw_only=True)
class _GroupedQAndF:
    """A regime's per-period Q-and-F closures beside the key that grouped them."""

    by_period: frozendict[int, QAndFFunction]
    """Immutable mapping of period to the closure built for that period's group."""

    group_key: _PeriodGroupKey
    """The per-period grouping key the closures were built under."""


def _build_Q_and_F_per_period(
    *,
    constraint_order: tuple[str, ...],
    phase_name: PhaseName,
    active_periods: tuple[int, ...],
    bound_specs: tuple[PostDecisionBoundSpec, ...] = (),
    phase_reachability: PhaseReachability,
    source_regime_name: RegimeName,
    functions: EconFunctionsMapping,
    constraints: ConstraintFunctionsMapping,
    transitions: TransitionFunctionsMapping,
    transition_plans: TargetTransitionPlans,
    compute_regime_transition_probs: RegimeTransitionFunction,
    regime_to_v_interpolation_info: frozendict[RegimeName, VInterpolationInfo],
    flat_param_names: frozenset[QualifiedName],
    action_names: tuple[ActionName, ...],
    koopmans_aggregator: EconFunction,
    objective_aggregator: EconFunction | None = None,
    certainty_equivalent: CertaintyEquivalent | MemberCertaintyEquivalents | None,
    arithmetic: Arithmetic,
    period_to_regime_v_interp: (
        frozendict[int, frozendict[RegimeName, VInterpolationInfo]] | None
    ) = None,
    co_map_state_names: tuple[StateName, ...] = (),
    members: tuple[str, ...],
    continuation_functions: EconFunctionsMapping | None = None,
    grid_schedule: AgeGridSchedule | None = None,
    gated_continuations: frozendict[RegimeName, GatedContinuationSchedule] = (
        frozendict({})
    ),
    count_raise_landings: bool = False,
    lottery_contraction_source: LotteryContractionSource | None = None,
) -> _GroupedQAndF:
    """Build Q-and-F closures for each active period of a non-terminal regime.

    Periods sharing the same target-regime configuration and static signature
    reuse a single closure, reducing distinct JIT compilations. The caller is
    responsible for handling terminal regimes. Only the source regime's active
    periods are built — the solve/simulate loops only ever index those.

    When the model has `AgeSpecializedGrid` states, period `t`'s continuation
    `V_{t+1}` is interpolated on the target regimes' grids **at period `t+1`**
    (`period_to_regime_v_interp`), and `continuation_group_key` folds in those
    grids' explicit user signatures (`grid_schedule`) so periods with different
    continuation grids do not false-share a compiled `Q_and_F`. With no
    age-specialized objects the grouping collapses to the target configuration
    exactly as an age-invariant model.

    Args:
        constraint_order: Active constraints in declaration order.
        active_periods: The source regime's active periods (the periods built).
        phase_reachability: Static graph for this phase.
        source_regime_name: Regime whose continuation targets are requested.
        functions: Immutable mapping of internal (possibly periodized) functions.
        constraints: Immutable mapping of constraint functions.
        transitions: Immutable mapping of regime-to-regime transition functions.
        transition_plans: Immutable mapping of target regime names to their
            transition laws.
        compute_regime_transition_probs: Regime transition probability function.
        regime_to_v_interpolation_info: Mapping of regime names to representative
            V-interpolation info (the age-invariant fallback).
        flat_param_names: Frozenset of flat parameter names for the regime.
        action_names: The regime's actions, each of which every closure takes.
        koopmans_aggregator: The regime's Bellman aggregator, with params
            renamed to qnames.
        objective_aggregator: The aggregator the actions are chosen with, params
            renamed, or `None` when the Bellman aggregator also chooses.
        certainty_equivalent: Certainty equivalent declared by the regime, or
            `None`. In a regime with several members it can be keyed by member.
        arithmetic: How expectations over next period's values are computed.
        members: Ordered member names of the regime. The per-period closures
            come from `get_Q_and_F_collective` (per-member continuation,
            trailing member axis on Q).
        continuation_functions: Solve-phase pool the continuation sub-DAG resolves
            against; `None` in the solve phase, where it coincides with `functions`.
        grid_schedule: Concrete age-specialized grid schedule, or `None`.
        period_to_regime_v_interp: Per-period continuation interpolation info
            built from the schedule, or `None`.
        gated_continuations: Mapping of target regime names to the gated-edge
            continuation schedule that target's leaf is read under, keyed by the
            period the edge folds at. Empty for a
            regime without gated edges.
        count_raise_landings: Whether each closure also returns its raw landing
            counts on the raise-rule grids it reads. Only the solve site sets it.
        lottery_contraction_source: The source regime's state grids and action
            names, under which a singleton closure sums each eligible draw into
            its target's value array once per call; `None` enumerates every draw.
            Only the solve site of a `GridSearch` regime sets it.

    Returns:
        Immutable mapping of period index to the per-period Q-and-F closure.

    """

    # `continuation_info`: all-regime interpolation info for period `t`'s
    # continuation V_{t+1}. The last period's continuation is the zero template.
    # `group_key` folds in the continuation targets' explicit user grid signatures
    # at t+1 (`grid_schedule`), so periods with different continuation grids do
    # not false-share a compiled kernel, and their stateless-target partition, so
    # periods differing only in which stateless regimes they can reach never
    # share a closure either.
    continuation_info = continuation_info_lookup(
        period_to_regime_v_interp=period_to_regime_v_interp,
        regime_to_v_interpolation_info=regime_to_v_interpolation_info,
    )
    # The perceived continuation pool enters the grouping key: it is resolved once
    # per group below, so two periods may share a compiled kernel only if their
    # pools resolve alike. `None` contributes a constant and leaves the grouping
    # unchanged.
    group_key = continuation_group_key(
        phase_reachability=phase_reachability,
        source_regime_name=source_regime_name,
        functions=functions,
        constraints=constraints,
        grid_schedule=grid_schedule,
        continuation_info=continuation_info,
        continuation_functions=continuation_functions,
        gated_reference_regimes=frozendict(
            {
                target: schedule.reference_regimes
                for target, schedule in gated_continuations.items()
            }
        ),
    )

    configs = group_periods_by_key(active_periods=active_periods, key=group_key)

    # Build one Q_and_F per distinct group, resolving periodized functions and
    # constraints at the group's representative period. Equal signature ⇒ identical
    # closures, so any period in the group is a valid representative.
    built: dict[tuple[tuple[RegimeName, ...], Hashable], QAndFFunction] = {}
    for key, periods in configs.items():
        targets = key[0]
        representative_period = periods[0]
        # Every period in a group shares one compiled Q_and_F, so the group's
        # continuation grids must agree across its periods — a property of the
        # group alone, independent of member cardinality.
        stateful_targets, scalar_targets = partition_continuation_targets(
            targets=targets,
            regime_to_v_interpolation_info=continuation_info(representative_period),
        )
        assert_continuation_grids_agree(
            grid_schedule=grid_schedule,
            target_regimes=targets,
            periods=tuple(periods),
        )
        # A gated edge folds the period the source LANDS in, so the source's
        # kernel takes the combiner and projected readers compiled for
        # `representative_period + 1`. Every period in this group resolves the
        # same entry: the edge's reference grids at `t + 1` are part of the
        # group key above. A target absent at that period contributes nothing —
        # its continuation is not read there at all.
        landing_period = representative_period + 1
        period_gated_continuations = frozendict(
            {
                target: schedule.by_period[landing_period]
                for target, schedule in gated_continuations.items()
                if landing_period in schedule.by_period
            }
        )
        built[key] = get_Q_and_F_collective(
            constraint_order=constraint_order,
            phase_name=phase_name,
            bound_specs=bound_specs,
            flat_param_names=flat_param_names,
            action_names=action_names,
            koopmans_aggregator=koopmans_aggregator,
            objective_aggregator=objective_aggregator,
            certainty_equivalent=certainty_equivalent,
            arithmetic=arithmetic,
            functions=cast(
                "EconFunctionsMapping",
                resolve_periodized_nodes(
                    mapping=functions, period=representative_period
                ),
            ),
            constraints=cast(
                "ConstraintFunctionsMapping",
                resolve_periodized_nodes(
                    mapping=constraints, period=representative_period
                ),
            ),
            # `period_targets` means the stateful targets: the ones whose
            # continuation is actually interpolated this period.
            # `partition_continuation_targets` splits the graph targets into
            # exactly that set and the stateless one, whose rank-zero value
            # enters `E[V^κ]` weighted by the regime transition alone.
            period_targets=stateful_targets,
            scalar_targets=scalar_targets,
            transitions=transitions,
            transition_plans=transition_plans,
            compute_regime_transition_probs=compute_regime_transition_probs,
            regime_to_v_interpolation_info=continuation_info(representative_period),
            members=members,
            co_map_state_names=co_map_state_names,
            # Thread the flow/continuation phase split, so the simulator builds
            # current flow and
            # continuation from the SAME pool. Mixing them — current flow from
            # the SOLVE transitions, continuation from the SIMULATE/decision
            # pool — is a hybrid sub-DAG that can reverse the argmax of the
            # Pareto-weighted objective.
            # A solve build passes `None` here, where the continuation pool
            # coincides with `functions`.
            continuation_functions=(
                cast(
                    "EconFunctionsMapping",
                    resolve_periodized_nodes(
                        mapping=continuation_functions, period=representative_period
                    ),
                )
                if continuation_functions is not None
                else None
            ),
            gated_continuations=period_gated_continuations,
            count_raise_landings=count_raise_landings,
            lottery_contraction_source=lottery_contraction_source,
        )

    return _GroupedQAndF(
        by_period=expand_groups_to_periods(
            grouped_periods=configs, built_by_group=frozendict(built)
        ),
        group_key=group_key,
    )


def _build_per_agent_decisions_per_period(
    *,
    current_iid_draw_plan: CurrentIIDDrawPlan | None = None,
    state_action_space: StateActionSpace,
    Q_and_F_functions: frozendict[int, QAndFFunction],
    has_taste_shocks: bool = False,
    members: tuple[str, ...],
    pareto_weights: ParetoWeights,
) -> frozendict[int, ArgmaxQOverAFunction[BoundedArgmaxOutput]]:
    """Build the canonical argmax reducer at one agent's state cell, per period.

    The execution planner owns the agent width. Periods sharing a
    `Q_and_F` object share one reducer.
    """
    built: dict[int, ArgmaxQOverAFunction[BoundedArgmaxOutput]] = {}
    result: dict[int, ArgmaxQOverAFunction[BoundedArgmaxOutput]] = {}
    for period, Q_and_F in Q_and_F_functions.items():
        q_id = id(Q_and_F)
        if q_id not in built and has_objective_profile(Q_and_F=Q_and_F):
            built[q_id] = cast(
                "ArgmaxQOverAFunction",
                get_decoupled_Q_over_a(
                    Q_and_F=Q_and_F,
                    action_names=state_action_space.action_names,
                    state_names=state_action_space.state_names,
                    publishes_index=True,
                    n_discrete_action_axes=len(state_action_space.discrete_actions)
                    if has_taste_shocks
                    else 0,
                    has_taste_shocks=has_taste_shocks,
                    members=members,
                    pareto_weights=pareto_weights,
                ),
            )
        elif q_id not in built:
            cell = get_argmax_and_max_Q_over_a(
                Q_and_F=Q_and_F,
                action_names=state_action_space.action_names,
                state_names=state_action_space.state_names,
                n_discrete_action_axes=len(state_action_space.discrete_actions),
                has_taste_shocks=has_taste_shocks,
                members=members,
                pareto_weights=pareto_weights,
            )
            built[q_id] = (
                cell
                if current_iid_draw_plan is None
                else current_iid_draw_plan.wrap(cell)
            )
        result[period] = built[q_id]
    return frozendict(result)


def _build_pointwise_Q_and_F_per_period(
    *,
    state_action_space: StateActionSpace,
    Q_and_F_functions: frozendict[int, QAndFFunction],
    enable_jit: bool,
) -> frozendict[int, QAndFFunction[PytreeValue]]:
    """Build per-agent pointwise Q-and-feasibility closures for each period.

    Unlike `argmax_and_max_Q_over_a`, which maximizes over the Cartesian product
    of the action grids, this maps every action alongside the states over the
    agent axis: each agent supplies its own action value and receives that
    one state-action pair's value and feasibility. Off-grid candidate actions are
    scored through here, so their values share the grid maximization's objective.

    Periods sharing the same Q_and_F object reuse a single compiled function.
    """
    agent_mapped_names = (
        *state_action_space.state_names,
        *state_action_space.action_names,
    )

    built: dict[int, QAndFFunction[PytreeValue]] = {}
    result: dict[int, QAndFFunction[PytreeValue]] = {}
    for period, Q_and_F in Q_and_F_functions.items():
        q_id = id(Q_and_F)
        if q_id not in built:
            # A Q_and_F takes every action but only the states it reads, so only the
            # names it declares can be mapped over the agent axis.
            declared = frozenset(inspect.signature(Q_and_F).parameters)
            bounded = has_action_integrity(function=Q_and_F)
            actual = BoundedQAndF(function=Q_and_F) if bounded else Q_and_F
            func = jax.jit(actual) if enable_jit else actual
            mapped = simulation_spacemap(
                func=func,
                action_names=(),
                bound_summary=False,
                state_names=tuple(
                    name for name in agent_mapped_names if name in declared
                ),
            )
            built[q_id] = cast(
                "QAndFFunction[PytreeValue]",
                _AgentPointwiseQAndF(function=mapped) if bounded else mapped,
            )
        result[period] = built[q_id]
    return frozendict(result)


@dataclass(frozen=True, kw_only=True, eq=False)
class _AgentPointwiseQAndF:
    """Summarize actual-action integrity over its source agent holders."""

    function: Callable[..., PytreeValue]

    def __post_init__(self) -> None:
        signature = inspect.signature(self.function)
        publish_signature(
            target=self,
            signature=signature.replace(
                parameters=(
                    *signature.parameters.values(),  # noqa: MOR002 - explicit signature order
                    inspect.Parameter(
                        ACTIVE_AGENTS_ARGUMENT,
                        inspect.Parameter.KEYWORD_ONLY,
                        default=None,
                    ),
                )
            ),
        )

    def __call__(self, **kwargs: PytreeValue) -> PytreeValue:
        active = cast("BoolND | None", kwargs.pop(ACTIVE_AGENTS_ARGUMENT, None))
        result = self.function(**kwargs)
        if type(result) is not BoundedResult:
            raise TypeError("Pointwise integrity requires its original bounded result.")
        records = (*result.bound_status, *(result.query_status or ()))
        if not records:
            raise TypeError("Pointwise integrity requires declared status records.")
        shape = records[0].nonfinite_floor.shape
        if active is None:
            active = jnp.ones(shape, dtype=jnp.bool_)
        else:
            if active.ndim != 1 or active.dtype != jnp.bool_:
                raise TypeError("Pointwise activity must be a Boolean row mask.")
            if not shape:
                active = jnp.any(active)
        return dataclass_replace(
            result,
            bound_status=reduce_bound_input_status(
                statuses=result.bound_status, active=active
            ),
            query_status=reduce_query_input_status(
                statuses=result.query_status, active=active
            ),
            continuation_read_counts=reduce_continuation_read_counts(
                counts=result.continuation_read_counts, active=active
            ),
        )


def _build_nnbegm_outer_target_functions(
    *,
    active_periods: tuple[int, ...],
    functions: EconFunctionsMapping,
    outer_post_decision: FunctionName,
    outer_no_adjustment_target: FunctionName | None,
) -> frozendict[int, Callable[..., frozendict[str, FloatND]]]:
    """Build the smallest period-resolved DAG needed for replay inversion."""
    configs = group_periods_by_key(
        active_periods=active_periods,
        key=lambda period: periodized_tree_signature(tree=functions, period=period),
    )
    targets = [outer_post_decision]
    if outer_no_adjustment_target is not None:
        targets.append(outer_no_adjustment_target)

    built: dict[Hashable, Callable[..., frozendict[str, FloatND]]] = {}
    for key, periods in configs.items():
        representative_period = periods[0]
        built[key] = concatenate_functions(
            functions=cast(
                "EconFunctionsMapping",
                resolve_periodized_nodes(
                    mapping=functions, period=representative_period
                ),
            ),
            targets=targets,
            return_type="dict",
            return_immutables=True,
            set_annotations=True,
        )

    return expand_groups_to_periods(
        grouped_periods=configs, built_by_group=frozendict(built)
    )


@dataclass(frozen=True, kw_only=True)
class _NextStateBuild:
    """One regime's next-state bodies, per period, in both mapped forms."""

    by_period: frozendict[int, NextStateSimulationFunction]
    """Period to the body already mapped over the agent axis."""

    per_agent_by_period: frozendict[int, _PerAgentFunction]
    """Period to the same body at one agent's state cell."""


def _build_next_state_vmapped(
    *,
    active_periods: tuple[int, ...],
    phase_reachability: PhaseReachability,
    source_regime_name: RegimeName,
    functions: EconFunctionsMapping,
    transitions: TransitionFunctionsMapping,
    transition_plans: TargetTransitionPlans,
    all_grids: frozendict[RegimeName, frozendict[StateOrActionName, Grid]],
    flat_param_names: frozenset[QualifiedName],
    enable_jit: bool,
    supplied_states: frozenset[StateName] = frozenset(),
    targeted_supplied_states: frozenset[StateName] = frozenset(),
) -> _NextStateBuild:
    """Build a per-period vmapped next-state function for simulation.

    A law of motion can read a periodized function (e.g. `next_wealth` reading
    `net_income`), so next-state is resolved per period just like `Q_and_F`. Only
    the regime's active periods are built. Periods whose functions resolve to the
    same closures share one compiled function; with no age-specialized node every
    period shares a single function, exactly as an age-invariant model.
    """
    configs = group_periods_by_key(
        active_periods=active_periods,
        key=lambda period: (
            (
                ()
                if period == phase_reachability.n_steps - 1
                else phase_reachability.targets(step=period, source=source_regime_name)
            ),
            periodized_tree_signature(tree=functions, period=period),
        ),
    )

    built: dict[
        tuple[tuple[RegimeName, ...], Hashable], NextStateSimulationFunction
    ] = {}
    per_agent: dict[tuple[tuple[RegimeName, ...], Hashable], _PerAgentFunction] = {}
    for key, periods in configs.items():
        period_targets, _ = key
        representative_period = periods[0]
        period_transitions = frozendict(
            {
                target: transitions[target]
                for target in period_targets
                if target in transitions
            }
        )
        next_state = get_next_state_function_for_simulation(
            functions=cast(
                "EconFunctionsMapping",
                resolve_periodized_nodes(
                    mapping=functions, period=representative_period
                ),
            ),
            transitions=period_transitions,
            transition_plans=transition_plans,
            all_grids=all_grids,
            supplied_states=supplied_states,
            targeted_supplied_states=targeted_supplied_states,
        )
        sig_args = tuple(inspect.signature(next_state).parameters)
        non_vmap = (
            {"period", "age"}
            | flat_param_names
            | {
                f"nodes_{target}__next_{state}"
                for target, grids in all_grids.items()
                for state, grid in grids.items()
                if isinstance(grid, _ContinuousStochasticProcess)
                and grid.simulated_draws == "nodes"
            }
        )
        vmap_variables = tuple(arg for arg in sig_args if arg not in non_vmap)
        next_state_vmapped = vmap_1d(func=next_state, variables=vmap_variables)
        next_state_vmapped = with_signature(
            next_state_vmapped, kwargs=sig_args, enforce=False
        )
        built[key] = jax.jit(next_state_vmapped) if enable_jit else next_state_vmapped
        per_agent[key] = _PerAgentFunction(
            function=next_state,
            agent_arg_names=vmap_variables,
            output_roles=transition_output_roles(
                target_next_state_names=frozendict(
                    {
                        target: tuple(
                            transition_plans[target].outputs[name].next_state_name
                            for name in transition_plans[target].output_order
                        )
                        for target in period_transitions
                    }
                )
            ),
        )

    return _NextStateBuild(
        by_period=expand_groups_to_periods(
            grouped_periods=configs, built_by_group=frozendict(built)
        ),
        per_agent_by_period=expand_groups_to_periods(
            grouped_periods=configs, built_by_group=frozendict(per_agent)
        ),
    )


def _fail_if_phase_state_nodes_disagree(
    *,
    regime_name: RegimeName,
    solve_nodes: frozendict[int, frozendict[StateName, Float1D]] | None,
    simulate_axes: (frozendict[int, frozendict[StateOrActionName, Float1D]] | None),
) -> None:
    """Raise if a regime's two phases would resolve different per-period nodes.

    Solve reads a period's age-specialized node arrays from one table and
    simulation from another. The two are built by different functions from
    different inputs, and both fall back to the published grid for a period they
    do not carry -- so a disagreement between them would not surface as an
    error. It would surface as the solve certifying candidates against one set
    of domain endpoints while simulation replays against another, which is the
    divergence the outer-target inversion exists to prevent. Refuse it where the
    tables are built rather than let a plausible domain be substituted.

    Args:
        regime_name: Named in the refusal so the modeller knows where to look.
        solve_nodes: The solve phase's per-period node table, or `None` when the
            regime declares no age-specialized state.
        simulate_axes: The simulation phase's per-period axis table, or `None`
            under the same condition.

    Raises:
        RegimeInitializationError: If exactly one phase carries a table, if the
            two carry different periods or states, or if any shared entry
            resolves to different nodes.
    """
    if solve_nodes is None and simulate_axes is None:
        return
    if solve_nodes is None or simulate_axes is None:
        present, absent = (
            ("solve", "simulation")
            if simulate_axes is None
            else ("simulation", "solve")
        )
        msg = (
            f"Regime {regime_name!r} resolves per-period state nodes in its "
            f"{present} phase but not in its {absent} phase. The two phases "
            "would then admit candidates against different domain endpoints. "
            "This is an internal inconsistency in how the regime's age-"
            "specialized grids were normalized; please report it."
        )
        raise RegimeInitializationError(msg)

    if solve_nodes.keys() != simulate_axes.keys():
        only_solve = sorted(set(solve_nodes) - set(simulate_axes))
        only_simulate = sorted(set(simulate_axes) - set(solve_nodes))
        msg = (
            f"Regime {regime_name!r} resolves per-period state nodes for "
            f"different periods in its two phases: {only_solve} only in solve, "
            f"{only_simulate} only in simulation. Both phases must carry every "
            "period the regime is solved in. This is an internal inconsistency "
            "in how the regime's age-specialized grids were normalized; please "
            "report it."
        )
        raise RegimeInitializationError(msg)

    for period in sorted(solve_nodes):
        solve_period, simulate_period = solve_nodes[period], simulate_axes[period]
        if solve_period.keys() != simulate_period.keys():
            only_solve = sorted(set(solve_period) - set(simulate_period))
            only_simulate = sorted(set(simulate_period) - set(solve_period))
            msg = (
                f"Regime {regime_name!r} resolves different age-specialized "
                f"states in period {period}: {only_solve} only in solve, "
                f"{only_simulate} only in simulation. This is an internal "
                "inconsistency in how the regime's age-specialized grids were "
                "normalized; please report it."
            )
            raise RegimeInitializationError(msg)
        for state_name in sorted(solve_period):
            solve_axis = jnp.asarray(solve_period[state_name])
            simulate_axis = jnp.asarray(simulate_period[state_name])
            agrees = solve_axis.shape == simulate_axis.shape and bool(
                jnp.array_equal(solve_axis, simulate_axis)
            )
            if not agrees:
                msg = (
                    f"Regime {regime_name!r} resolves state {state_name!r} in "
                    f"period {period} to different nodes in its two phases: "
                    f"{_describe_node_disagreement(solve_axis=solve_axis, simulate_axis=simulate_axis)}. "  # noqa: E501
                    "A solve that certifies candidates against one grid and a "
                    "simulation that replays them against another disagree "
                    "about which values are representable. This is an internal "
                    "inconsistency in how the regime's age-specialized grids "
                    "were normalized; please report it."
                )
                raise RegimeInitializationError(msg)


def _describe_node_disagreement(*, solve_axis: Float1D, simulate_axis: Float1D) -> str:
    """Return the offending values, not merely the shapes they came in.

    Two axes of equal length differ somewhere in their values, and naming the
    shapes twice says nothing about where. Report the first index at which they
    part and both node values there.
    """
    if solve_axis.shape != simulate_axis.shape:
        return (
            f"solve has shape {solve_axis.shape}, simulation has shape "
            f"{simulate_axis.shape}"
        )
    differing = jnp.flatnonzero(solve_axis != simulate_axis)
    if differing.size == 0:
        return "the two axes differ in dtype or in a non-finite entry"
    first = int(differing[0])
    return (
        f"they first differ at index {first}, where solve has "
        f"{float(solve_axis[first])!r} and simulation has "
        f"{float(simulate_axis[first])!r} ({int(differing.size)} of "
        f"{int(solve_axis.size)} nodes differ)"
    )


def _canonical_constraint_routing_inputs(
    *,
    query_model: ScalarEGMQueryModel | DCEGMQueryModel | NBEGMQueryModel | None,
    functions: frozendict[FunctionName, UserFunction],
    constraints: ProcessedConstraintsMapping,
    active_periods: tuple[int, ...],
) -> tuple[frozendict[FunctionName, UserFunction], ProcessedConstraintsMapping]:
    """Qualify evaluated predicates while retaining structured compiler inputs."""
    if not isinstance(query_model, (DCEGMQueryModel, NBEGMQueryModel)):
        return functions, constraints
    functions = query_model.functions
    pool = _routing_pool(functions=functions, active_periods=active_periods)
    return functions, frozendict(
        {
            **constraints,
            **normalize_constraints(
                constraints=frozendict(
                    {
                        name: cast("UserFunction", pool[name])
                        for name, constraint in constraints.items()
                        if (
                            constraint.is_opaque
                            or (
                                isinstance(query_model, NBEGMQueryModel)
                                and name in query_model.evaluated_predicate_names
                            )
                        )
                        and name not in query_model.authority.bound.declaration_names
                    }
                )
            ),
        }
    )


def _route_constraints(
    *,
    constraint_order: tuple[FunctionName, ...],
    constraints: ProcessedConstraintsMapping,
    solver: Solver,
    regime_name: RegimeName,
    phase: Literal["solve", "simulate"],
    functions: frozendict[FunctionName, UserFunction],
    variables: Variables,
    flat_param_names: frozenset[QualifiedName],
    active_periods: tuple[int, ...],
    grids: frozendict[StateOrActionName, Grid],
) -> _ConstraintRoutingResult:
    """Retain a route plan and identify constraints every route evaluates.

    Every constraint reaches a terminal disposition on every route the solver
    walks in this phase, and only those a route evaluates are handed to the
    kernel. One a route proves by construction is discharged rather than
    dropped: the difference is that the ledger holds a reason for it, so a
    constraint can no longer leave the set without one.

    A solver that declares no routes keeps its constraint set unchanged. `None`
    says nobody has written its pipeline down, not that its pipeline is
    unrestricted, so no constraint is discharged on its behalf.

    Args:
        constraint_order: Constraint names in declaration order.
        constraints: The phase's normalized constraints, before any narrowing.
        solver: The regime's bound solver.
        regime_name: Name of the regime being built.
        phase: Phase whose constraints these are.
        functions: The phase's declared function pool, through which a
            constraint's leaves are resolved.
        variables: The phase's states and actions.
        flat_param_names: Names supplied as parameters rather than computed.
        active_periods: The regime's active periods, ascending.
        grids: Immutable mapping of the regime's state and action grids.

    Returns:
        The complete plan and the names retained in the numerical kernel.

    Raises:
        ModelInitializationError: If a route can meet a constraint at none of
            its sites, or if two routes of one phase disagree about whether a
            constraint is evaluated.

    """
    routes = solver.build_constraint_routes(
        context=ConstraintRouteContext(
            regime_name=regime_name,
            phase=phase,
            functions=_routing_pool(functions=functions, active_periods=active_periods),
            variables=variables,
            flat_param_names=flat_param_names,
            active_periods=active_periods,
        )
    )
    active = tuple(name for name in constraint_order if name in constraints)
    if len(active) != len(constraints) or set(active) != constraints.keys():
        raise ValueError("The declaration must name each active constraint once.")
    if routes is None:
        return _ConstraintRoutingResult(plan=None, evaluated_names=active)
    plan = plan_constraints(
        constraint_order=active,
        constraints=constraints,
        routes=routes,
        context=ConstraintContext(
            regime_name=regime_name,
            phase=phase,
            grids=grids,
            function_names=frozenset(functions),
            param_names=flat_param_names,
        ),
    )
    _fail_if_a_constraint_cannot_be_met(plan=plan)
    evaluated = _names_every_route_evaluates(plan=plan, regime_name=regime_name)
    return _ConstraintRoutingResult(
        plan=plan, evaluated_names=tuple(name for name in active if name in evaluated)
    )


def _routing_pool(
    *,
    functions: frozendict[FunctionName, UserFunction],
    active_periods: tuple[int, ...],
) -> EconFunctionsMapping:
    """The pool constraint routing resolves leaves through.

    Routing reads argument names only. An age-specialized function exposes the
    same parameters at every age, so its first active period's callable stands
    for all of them.
    """
    pool = (
        resolve_periodized_nodes(mapping=functions, period=active_periods[0])
        if active_periods
        else functions
    )
    # The route context names the pool by the engine protocol; routing never
    # calls a function in it.
    return cast("EconFunctionsMapping", pool)


def _fail_if_a_constraint_cannot_be_met(*, plan: ConstraintPlan) -> None:
    """Refuse a model whose solver can neither evaluate nor discharge a constraint.

    The refusal is the planner's own sentence, which names the route and what
    the constraint still needed there. Where several are unmet the first by
    name is raised, so the message is the same on every run.
    """
    unmet = sorted(
        (entry.constraint_name, entry.disposition.reason)
        for entry in plan.entries
        if isinstance(entry.disposition, Reject)
    )
    if not unmet:
        return
    raise ModelInitializationError(unmet[0][1])


def _names_every_route_evaluates(
    *, plan: ConstraintPlan, regime_name: RegimeName
) -> frozenset[FunctionName]:
    """The constraints handed to the kernel, checked to be one set for the phase.

    A phase builds one constraint set, so two routes that disagree about a
    constraint have no single answer to hand it. Today every solver declaring
    routes declares one per phase, which cannot disagree; a nesting solver
    whose branches evaluate different sets needs the kernel to take one set per
    branch, and is refused here until it does rather than being served
    whichever route was asked last.
    """
    per_route: dict[FunctionName, dict[bool, str]] = {}
    for entry in plan.entries:
        evaluated = isinstance(entry.disposition, Evaluate)
        label = "/".join(entry.route.solver_path)
        per_route.setdefault(entry.constraint_name, {}).setdefault(evaluated, label)
    disputed = sorted(name for name, seen in per_route.items() if len(seen) > 1)
    if disputed:
        name = disputed[0]
        evaluating = per_route[name][True]
        discharging = per_route[name][False]
        msg = (
            f"The constraint '{name}' of regime '{regime_name}' is evaluated "
            f"on the '{evaluating}' route and discharged on the "
            f"'{discharging}' route. A phase builds one constraint set, so "
            "there is no single set to hand the kernel; the branches need one "
            "set each before this can be expressed."
        )
        raise ModelInitializationError(msg)
    return frozenset(name for name, seen in per_route.items() if True in seen)


def _fail_if_a_synthesized_constraint_is_unmet(
    *,
    constraint_name: FunctionName,
    constraint_func: UserFunction,
    solver: Solver,
    regime_name: RegimeName,
    functions: EconFunctionsMapping,
    variables: Variables,
    flat_param_names: frozenset[QualifiedName],
    active_periods: tuple[int, ...],
    grids: frozendict[StateOrActionName, Grid],
) -> None:
    """Put a synthesized constraint through the same ledger as a declared one.

    The simulate phase builds the endogenous-grid family's budget mask itself,
    after the declared constraints have been narrowed. Injecting it downstream
    of the plan would let one constraint reach the kernel with no disposition —
    the single state the ledger exists to exclude — so it is planned here,
    against the pool it will actually be evaluated over.

    Args:
        constraint_name: The reserved name the constraint is injected under.
        constraint_func: The synthesized predicate.
        solver: The regime's bound solver.
        regime_name: Name of the regime being built.
        functions: The processed pool the constraint is evaluated over.
        variables: The phase's states and actions.
        flat_param_names: Names supplied as parameters rather than computed.
        active_periods: The regime's active periods, ascending.
        grids: Immutable mapping of the regime's state and action grids.

    Raises:
        ModelInitializationError: If the simulate route cannot meet it.

    """
    routes = solver.build_constraint_routes(
        context=ConstraintRouteContext(
            regime_name=regime_name,
            phase="simulate",
            functions=_routing_pool(functions=functions, active_periods=active_periods),
            variables=variables,
            flat_param_names=flat_param_names,
            active_periods=active_periods,
        )
    )
    if routes is None:
        return
    plan = plan_constraints(
        constraint_order=(constraint_name,),
        constraints=normalize_constraints(
            constraints=frozendict({constraint_name: constraint_func})
        ),
        routes=routes,
        context=ConstraintContext(
            regime_name=regime_name,
            phase="simulate",
            grids=grids,
            function_names=frozenset(functions),
            param_names=flat_param_names,
        ),
    )
    _fail_if_a_constraint_cannot_be_met(plan=plan)
