#!/usr/bin/env python3
"""Prove route-local candidate-array flow from ``Q_and_F`` to full reducers.

The executable certificate is intentionally finite. Its universal half has two
explicitly separated claims. First, every coordinate produced by an already-constructed, finalized concrete
built-in action-grid object or supplied through the public runtime-points seam reaches
the pointwise ``Q_and_F`` call as an action argument. Second, on each GridSearch
route, the exact arrays bound by ``Q_arr, F_arr = Q_and_F(...)`` must reach the
full reducer without an intervening candidate-changing expression. Every regime
is a household, a single one of one member, so every route carries a trailing
member axis. The streamed hard-max production route makes the equivalent
pointwise claim: every canonical global action identity is decoded in C order,
its exact member values and feasibility enter one household block that is
scalarized without changing action support, the mergeable household hard max
gathers every member value at the one shared winner (`-inf` on an empty feasible
set), and the resolved streamed program is the one lowered, compiled, and
dispatched. The taste-shock routes are always dense. The economic
construction of Q/F values and feasibility—including user DAGs, constraints,
transitions, continuation values, and interpolation—is an explicit
semantic boundary and is not re-proved here. The proof is strict by design: a new
statement in either certified transport corridor is not assumed harmless; it has
to enter the explicit, independently checked representation allowlist.

The six corridors are:

* collective solve -> ``collective_readout(..., feasibility=F_arr, ...)``;
* collective streamed solve -> complete C-order member blocks -> shared
  household hard max -> compiled VALUE core;
* collective action-partitioned solve -> admitted GridSearch request -> one
  contiguous run of whole C-order member blocks per device of the action axis,
  unowned and padded slots infeasible -> exact household hard-max accumulator ->
  gather over the action axis -> ascending-order exact household hard-max merge
  -> compiled VALUE core;
* collective simulate -> published dense ``collective_argmax_and_readout(...,
  feasibility=F_arr, ...)`` or streamed C-order household hard max -> agent
  tiles -> materialized, resolved and dispatched decision program;
* taste-shock solve -> exact mask, the decider's continuous maximum carrying
  every member's value, the decider's full discrete logsum, and every other
  member weighted zero-safely by the decider's choice probabilities;
* taste-shock simulate -> published dense exact mask, the decider's row-major
  continuous maximum, one mean-zero Gumbel draw per discrete cell of the
  decider's values, every member read at the drawn index, and exact flat-index
  reconstruction -> agent tiles -> selected decision executable.

The only allowed representation change is the collective split of the trailing
member axis, exactly ``Q_arr[..., index]`` for every enumerated member.
It cannot select, reorder, or mask an action axis. The common feasibility array
is passed by identity. The shared axis-move, flatten, scalarization, full argmax,
collective delegation, and value-gather bodies are pinned as exact AST shapes,
so moving a filter into a helper does not evade the route proof. The shared
logsum and taste-noise helpers are pinned too.
"""

# Exact production and mutation snippets intentionally preserve long source lines.
# ruff: noqa: E501

import ast
import builtins
import copy
import functools
import hashlib
import json
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict, cast

try:
    from outer_helper_controls import (
        BODY_OWNERS as _OUTER_HELPER_OWNER_SELECTION,
    )
    from outer_helper_controls import (
        CONTROLS as _OUTER_HELPER_CONTROLS,
    )
    from outer_helper_controls import (
        outer_helper_mutation_specs as _outer_helper_control_specs,
    )
except ModuleNotFoundError:  # Imported as tests.candidate_certificate.direct_flow.
    from tests.candidate_certificate.outer_helper_controls import (
        BODY_OWNERS as _OUTER_HELPER_OWNER_SELECTION,
    )
    from tests.candidate_certificate.outer_helper_controls import (
        CONTROLS as _OUTER_HELPER_CONTROLS,
    )
    from tests.candidate_certificate.outer_helper_controls import (
        outer_helper_mutation_specs as _outer_helper_control_specs,
    )

try:
    from nested_helper_selection import (
        select_interval_winner_call as _select_interval_winner_call,
    )
    from nested_helper_selection import (
        select_nbegm_query_read_choices as _select_nbegm_query_read_choices,
    )
except ModuleNotFoundError:  # Imported as tests.candidate_certificate.direct_flow.
    from tests.candidate_certificate.nested_helper_selection import (
        select_interval_winner_call as _select_interval_winner_call,
    )
    from tests.candidate_certificate.nested_helper_selection import (
        select_nbegm_query_read_choices as _select_nbegm_query_read_choices,
    )

try:
    from final_nested_controls import (
        expected_errors as _final_nested_expected_errors,
    )
    from final_nested_controls import (
        final_nested_mutation_specs as _final_nested_control_specs,
    )
    from final_nested_controls import (
        primary_diagnostic as _final_nested_primary_diagnostic,
    )
except ModuleNotFoundError:
    from tests.candidate_certificate.final_nested_controls import (
        expected_errors as _final_nested_expected_errors,
    )
    from tests.candidate_certificate.final_nested_controls import (
        final_nested_mutation_specs as _final_nested_control_specs,
    )
    from tests.candidate_certificate.final_nested_controls import (
        primary_diagnostic as _final_nested_primary_diagnostic,
    )


try:
    from child_native_controls import (
        BODY_OWNERS as _CHILD_NATIVE_OWNER_SELECTION,
    )
    from child_native_controls import (
        child_native_mutation_specs as _child_native_control_specs,
    )
    from child_native_controls import (
        expected_errors as _child_native_expected_errors,
    )
    from child_native_controls import (
        primary_diagnostic as _child_native_primary_diagnostic,
    )
    from child_native_selection import (
        select_refine_envelope_exact as _select_refine_envelope_exact,
    )
except ModuleNotFoundError:
    from tests.candidate_certificate.child_native_controls import (
        BODY_OWNERS as _CHILD_NATIVE_OWNER_SELECTION,
    )
    from tests.candidate_certificate.child_native_controls import (
        child_native_mutation_specs as _child_native_control_specs,
    )
    from tests.candidate_certificate.child_native_controls import (
        expected_errors as _child_native_expected_errors,
    )
    from tests.candidate_certificate.child_native_controls import (
        primary_diagnostic as _child_native_primary_diagnostic,
    )
    from tests.candidate_certificate.child_native_selection import (
        select_refine_envelope_exact as _select_refine_envelope_exact,
    )


try:
    from module_bindings import (
        binding_form,
        binding_statements,
        free_name_binding_errors,
    )
except ModuleNotFoundError:
    from tests.candidate_certificate.module_bindings import (
        binding_form,
        binding_statements,
        free_name_binding_errors,
    )


try:
    from checked_dc_selection import select_checked_dc_runtime
except ModuleNotFoundError:
    from tests.candidate_certificate.checked_dc_selection import (
        select_checked_dc_runtime,
    )


try:
    from additional_helper_controls import (
        BODY_OWNERS as _ADDITIONAL_HELPER_OWNER_SELECTION,
    )
    from additional_helper_controls import (
        SURFACE_OWNERS as _ADDITIONAL_HELPER_SURFACE_SELECTION,
    )
    from additional_helper_controls import (
        additional_helper_mutation_specs as _additional_helper_control_specs,
    )
    from additional_helper_controls import (
        expected_errors as _additional_helper_expected_errors,
    )
    from additional_helper_controls import (
        primary_diagnostic as _additional_helper_primary_diagnostic,
    )
except ModuleNotFoundError:
    from tests.candidate_certificate.additional_helper_controls import (
        BODY_OWNERS as _ADDITIONAL_HELPER_OWNER_SELECTION,
    )
    from tests.candidate_certificate.additional_helper_controls import (
        SURFACE_OWNERS as _ADDITIONAL_HELPER_SURFACE_SELECTION,
    )
    from tests.candidate_certificate.additional_helper_controls import (
        additional_helper_mutation_specs as _additional_helper_control_specs,
    )
    from tests.candidate_certificate.additional_helper_controls import (
        expected_errors as _additional_helper_expected_errors,
    )
    from tests.candidate_certificate.additional_helper_controls import (
        primary_diagnostic as _additional_helper_primary_diagnostic,
    )


try:
    from generate_sources import sha256_file
except ModuleNotFoundError:  # Imported as tests.candidate_certificate.direct_flow.
    from tests.candidate_certificate.generate_sources import sha256_file

MAX_Q_SOURCE = "src/_lcm/regime_building/max_Q_over_a.py"
ARGMAX_SOURCE = "src/_lcm/regime_building/argmax.py"
COLLECTIVE_SOURCE = "src/_lcm/regime_building/collective.py"
LOGSUM_SOURCE = "src/_lcm/logsum.py"
GRID_SEARCH_SOURCE = "src/_lcm/solution/grid_search.py"
FEASIBILITY_SOURCE = "src/_lcm/solution/feasibility.py"
CORE_PROGRAM_SOURCE = "src/_lcm/execution/core_program.py"
OUTPUT_LAYOUT_SOURCE = "src/_lcm/execution/output_layout.py"
VALUE_TRANSFER_SOURCE = "src/_lcm/execution/value_transfer.py"
FOOTPRINT_SOURCE = "src/_lcm/execution/footprint.py"
INTERNAL_OUTPUTS_SOURCE = "src/_lcm/execution/internal_outputs.py"
ACTION_STREAMING_SOURCE = "src/_lcm/solution/action_streaming.py"
ACTION_REDUCTION_SOURCE = "src/_lcm/solution/action_reduction.py"
COLLECTIVE_ACTION_REDUCTION_SOURCE = "src/_lcm/solution/collective_action_reduction.py"
PROCESSING_SOURCE = "src/_lcm/regime_building/processing.py"
DISPATCHERS_SOURCE = "src/_lcm/utils/dispatchers.py"
FUNCTOOLS_SOURCE = "src/_lcm/utils/functools.py"
CONTAINERS_SOURCE = "src/_lcm/utils/containers.py"
ZERO_SAFE_SOURCE = "src/_lcm/zero_safe.py"
PROBABILITY_SOURCE = "src/_lcm/probability.py"
ENGINE_SOURCE = "src/_lcm/engine.py"
STATE_ACTION_SPACE_SOURCE = "src/_lcm/state_action_space.py"
SIMULATION_SOURCE = "src/_lcm/simulation/simulate.py"
SIMULATION_TRANSITIONS_SOURCE = "src/_lcm/simulation/transitions.py"
SIMULATION_COMPILE_SOURCE = "src/_lcm/simulation/compile.py"
SIMULATION_PROGRAMS_SOURCE = "src/_lcm/simulation/programs.py"
SIMULATION_PROGRAM_TYPES_SOURCE = "src/_lcm/simulation/program_types.py"
SIMULATION_RUNTIME_SOURCE = "src/_lcm/simulation/runtime.py"
MODEL_SOURCE = "src/lcm/model.py"
SOLVER_API_SOURCE = "src/lcm/_solver_api/replay.py"
BACKWARD_INDUCTION_SOURCE = "src/_lcm/solution/backward_induction.py"
PERIOD_REPLAY_SOURCE = "src/_lcm/solution/period_replay.py"
ACTION_GRID_SOURCE = "src/_lcm/simulation/action_grids.py"
INITIAL_CONDITIONS_SOURCE = "src/_lcm/simulation/initial_conditions.py"
RESULT_SOURCE = "src/lcm/result.py"
RESULT_DATAFRAME_SOURCE = "src/_lcm/simulation/result_dataframe.py"
RESULT_METADATA_SOURCE = "src/_lcm/simulation/result_metadata.py"
ADDITIONAL_TARGETS_SOURCE = "src/_lcm/simulation/additional_targets.py"
SIMULATION_RANDOM_SOURCE = "src/_lcm/simulation/random.py"
SIMULATION_RANDOM_ADDRESS_SOURCE = "src/_lcm/simulation/random_address.py"
FOLD_ZERO_SAFE_SOURCE = "src/_lcm/regime_building/zero_safe.py"
SOLUTION_CONTRACT_SOURCE = "src/_lcm/solution/contract.py"
GRIDS_INIT_SOURCE = "src/_lcm/grids/__init__.py"
GRID_BASE_SOURCE = "src/_lcm/grids/base.py"
GRID_COORDINATES_SOURCE = "src/_lcm/grids/coordinates.py"
DISCRETE_GRID_SOURCE = "src/_lcm/grids/discrete.py"
CONTINUOUS_GRID_SOURCE = "src/_lcm/grids/continuous.py"
PIECEWISE_GRID_SOURCE = "src/_lcm/grids/piecewise.py"
PROCESSES_INIT_SOURCE = "src/_lcm/processes/__init__.py"
PROCESS_BASE_SOURCE = "src/_lcm/processes/base.py"
PROCESS_AR1_SOURCE = "src/_lcm/processes/ar1.py"
PROCESS_AR1_ON_NODES_SOURCE = "src/_lcm/processes/ar1_on_nodes.py"
LCM_GRIDS_SOURCE = "src/lcm/grids.py"
LCM_PROCESSES_SOURCE = "src/lcm/processes.py"
LCM_STATE_CONDITIONED_SOURCE = "src/lcm/state_conditioned.py"
PROCESS_GRID_RESOLUTION_SOURCE = "src/_lcm/processes/grid_resolution.py"
UNIFORM_PROCESS_GRID_SOURCE = "src/_lcm/simulation/process_grids.py"
EAGER_STAGE_SOURCE = "src/_lcm/simulation/eager_stages.py"
SUPPORT_FINGERPRINT_SOURCE = "src/_lcm/solution/fingerprint.py"
SUPPORT_AUTHORITY_SOURCE = "src/_lcm/solution/model_authority.py"
SUPPORT_PRECONDITIONS_SOURCE = "src/_lcm/solution/preconditions.py"
SUPPORT_DIAGNOSTICS_SOURCE = "src/_lcm/solution/diagnostics.py"
SUPPORT_TRANSITION_CHECKS_SOURCE = "src/_lcm/transition_checks.py"
VARIABLES_SOURCE = "src/_lcm/variables.py"
PARAMS_REGIME_TEMPLATE_SOURCE = "src/_lcm/params/regime_template.py"
PARAMS_PROCESSING_SOURCE = "src/_lcm/params/processing.py"
DTYPES_SOURCE = "src/_lcm/dtypes.py"
LCM_TYPING_SOURCE = "src/lcm/typing.py"
NAMESPACE_SOURCE = "src/_lcm/utils/namespace.py"
PANDAS_UTILS_SOURCE = "src/_lcm/pandas_utils.py"
MODEL_PROCESSING_SOURCE = "src/_lcm/model_processing.py"

DYNAMIC_BOUND_SOURCE = "src/_lcm/constraints/dynamic_bound.py"
POST_DECISION_BOUND_SOURCE = "src/_lcm/post_decision_bound.py"
BOUND_PROOF_SOURCE = "src/_lcm/constraints/bounds.py"
BOUND_NORMALIZATION_SOURCE = "src/_lcm/constraints/processed.py"
USER_REGIME_BOUND_SOURCE = "src/lcm/regime.py"
LIQUID_BOUND_DECLARATION_SOURCE = "src/lcm/consumption_savings_regime.py"

AGE_BOUND_NORMALIZATION_SOURCE = "src/_lcm/regime_building/age_normalization.py"

SIMULATION_OPERANDS_SOURCE = "src/_lcm/simulation/operand_placement.py"
SIMULATION_HOST_SOURCE = "src/_lcm/simulation/host_operations.py"
SIMULATION_MEMORY_SOURCE = "src/_lcm/simulation/memory.py"
SIMULATION_PERIOD_INPUTS_SOURCE = "src/_lcm/simulation/period_inputs.py"
SIMULATION_REPLAY_INPUTS_SOURCE = "src/_lcm/simulation/replay_inputs.py"
SIMULATION_VALUE_READS_SOURCE = "src/_lcm/simulation/value_reads.py"
SIMULATION_VALUE_PLACEMENT_SOURCE = "src/_lcm/simulation/value_placement.py"
SIMULATION_CHUNK_INPUTS_SOURCE = "src/_lcm/simulation/chunk_inputs.py"
SIMULATION_ENTRY_INPUTS_SOURCE = "src/_lcm/simulation/entry_inputs.py"
SIMULATION_RESIDENCY_SOURCE = "src/_lcm/simulation/residency.py"
SIMULATION_GATED_ROUTING_SOURCE = "src/_lcm/simulation/gated_routing.py"
VALUE_TOPOLOGY_SOURCE = "src/_lcm/solution/v_topology.py"
RETAINED_BUFFERS_SOURCE = "src/_lcm/solution/retained_buffers.py"
SCHEDULER_SOURCE = "src/_lcm/execution/scheduler.py"
LIVENESS_SOURCE = "src/_lcm/execution/liveness.py"
CONTINUATION_READS_SOURCE = "src/_lcm/solution/continuation_reads.py"
CONTINUATION_ARGUMENTS_SOURCE = "src/_lcm/solution/continuation_arguments.py"
NBEGM_SOURCE = "src/_lcm/solution/nbegm.py"
WORKSPACE_PLANNING_SOURCE = "src/_lcm/execution/workspace_planning.py"

COMPILER_INPUTS_SOURCE = "src/_lcm/execution/compiler_inputs.py"

SIMULATION_MEMBERSHIP_SOURCE = "src/_lcm/simulation/membership.py"

SIMULATION_TASTE_STREAM_SOURCE = "src/_lcm/simulation/taste_stream.py"
SIMULATION_ENTRY_ALLOCATIONS_SOURCE = "src/_lcm/simulation/entry_allocations.py"
SIMULATION_POLICY_PROGRAMS_SOURCE = "src/_lcm/simulation/policy_programs.py"
PUBLISHED_POLICY_SOURCE = "src/_lcm/egm/published_policy.py"

COMBINED_ABSTRACT_PROGRAM_INPUTS_SOURCE = (
    "src/_lcm/execution/abstract_program_inputs.py"
)
COMBINED_ASSEMBLY_SOURCE = "src/_lcm/simulation/assembly.py"
COMBINED_CHUNK_ADMISSION_SOURCE = "src/_lcm/simulation/chunk_admission.py"
COMBINED_CHUNK_OFFLOAD_SOURCE = "src/_lcm/simulation/chunk_offload.py"
COMBINED_CHUNK_OPERATIONS_SOURCE = "src/_lcm/simulation/chunk_operations.py"
COMBINED_CHUNK_PLANNING_SOURCE = "src/_lcm/simulation/chunk_planning.py"
COMBINED_CHUNK_PROFILE_INVENTORY_SOURCE = (
    "src/_lcm/simulation/chunk_profile_inventory.py"
)
COMBINED_CHUNK_PROFILES_SOURCE = "src/_lcm/simulation/chunk_profiles.py"
COMBINED_DIAGNOSTIC_OPERATIONS_SOURCE = "src/_lcm/simulation/diagnostic_operations.py"
COMBINED_FORWARD_PROGRAM_PROFILES_SOURCE = (
    "src/_lcm/simulation/forward_program_profiles.py"
)
COMBINED_POPULATION_OPERATIONS_SOURCE = "src/_lcm/simulation/population_operations.py"
COMBINED_PROGRAM_ARGUMENTS_SOURCE = "src/_lcm/simulation/program_arguments.py"
COMBINED_SOLUTION_COPIES_SOURCE = "src/_lcm/simulation/solution_copies.py"
COMBINED_RESULT_SNAPSHOT_SOURCE = "src/_lcm/solution/result_snapshot.py"
COMBINED_VALIDATE_V_SOURCE = "src/_lcm/solution/validate_V.py"
COMBINED_LOGGING_SOURCE = "src/_lcm/utils/logging.py"
COMBINED_AUTHORITY_SOURCE = "src/lcm/_solver_api/authority.py"
COMBINED_ENTRIES_SOURCE = "src/lcm/_solver_api/entries.py"
COMBINED_STORES_SOURCE = "src/lcm/_solver_api/stores.py"

EAGER_CORE_SOURCE = "src/_lcm/execution/eager_core.py"
RUNTIME_SHARDING_SOURCE = "src/_lcm/execution/runtime_sharding.py"


SOLVE_PENDING_WORK_SOURCE = "src/_lcm/execution/pending_work.py"

NATIVE_VALUES_SOURCE = "src/_lcm/solution/native_values.py"
NATIVE_ARCHIVE_SOURCE = "src/_lcm/persistence/solution.py"
STRUCTURAL_BLUEPRINTS_SOURCE = "src/_lcm/solution/structural_blueprints.py"
SHARED_CACHE_SOURCE = "src/lcm/_solver_api/shared_cache.py"

_ACTION_GRID_SOURCES = (ACTION_GRID_SOURCE,)

_UNIFORM_PROCESS_SOURCES = (
    PROCESS_GRID_RESOLUTION_SOURCE,
    UNIFORM_PROCESS_GRID_SOURCE,
    EAGER_STAGE_SOURCE,
    SUPPORT_FINGERPRINT_SOURCE,
    SUPPORT_AUTHORITY_SOURCE,
    SUPPORT_PRECONDITIONS_SOURCE,
    SUPPORT_DIAGNOSTICS_SOURCE,
    SUPPORT_TRANSITION_CHECKS_SOURCE,
)


S02__LCM_CONTINUATION_SOURCE = "src/_lcm/continuation.py"
S02__LCM_EGM_BUDGET_SOURCE = "src/_lcm/egm/budget.py"
S02__LCM_EGM_CARRY_SOURCE = "src/_lcm/egm/carry.py"
S02__LCM_EGM_QUERY_DATA_SOURCE = "src/_lcm/egm/query_data.py"
S02__LCM_REGIME_BUILDING_Q_AND_F_SOURCE = "src/_lcm/regime_building/Q_and_F.py"
S02__LCM_SIMULATION_AGENT_PARALLEL_SOURCE = "src/_lcm/simulation/agent_parallel.py"
S02__LCM_SOLUTION_EGM_SOURCE = "src/_lcm/solution/egm.py"
S02__LCM_SOLUTION_KERNEL_OUTPUT_SOURCE = "src/_lcm/solution/kernel_output.py"

S02_LANDING_COUNTS_SOURCE = "src/_lcm/solution/landing_counts.py"

S02__LCM_EGM_OUTER_ENVELOPE_SOURCE = "src/_lcm/egm/outer_envelope.py"

S03_EULER_SOURCE = "src/_lcm/egm/euler.py"
S03_DECLARED_LAW_SOURCE = "src/_lcm/egm/declared_law.py"
S03_INTERP_SOURCE = "src/_lcm/egm/interp.py"
S03_NUMERIC_INVERSE_SOURCE = "src/_lcm/egm/numeric_inverse.py"
S03_ONE_ASSET_STEP_SOURCE = "src/_lcm/egm/one_asset_egm_step.py"
S03_PREFERENCES_SOURCE = "src/_lcm/egm/preferences.py"
S03_SCALAR_QUERY_SOURCE = "src/_lcm/egm/scalar_query.py"
DECOUPLED_BOUND_SOURCE = "src/_lcm/regime_building/decoupled.py"

REVIEWED_PREFIX_ASSET_ROW_SOURCE = "src/_lcm/egm/asset_row.py"
REVIEWED_PREFIX_CONTINUATION_SOURCE = "src/_lcm/egm/continuation.py"
REVIEWED_PREFIX_DCEGM_QUERY_SOURCE = "src/_lcm/egm/dcegm_query.py"
REVIEWED_PREFIX_DCEGM_QUERY_MODEL_SOURCE = "src/_lcm/egm/dcegm_query_model.py"
REVIEWED_PREFIX_REGIME_INTROSPECTION_SOURCE = "src/_lcm/egm/regime_introspection.py"
REVIEWED_PREFIX_STEP_SOURCE = "src/_lcm/egm/step.py"
REVIEWED_PREFIX_STEP_CORE_SOURCE = "src/_lcm/egm/step_core.py"
REVIEWED_PREFIX_DCEGM_SOURCE = "src/_lcm/solution/dcegm.py"

ASSOCIATED_SAVING_SOURCE = "src/_lcm/egm/upper_envelope/query.py"

OUTER_INTERPOLATION_SOURCE = "src/_lcm/egm/outer_interpolation.py"
OUTER_REFINEMENT_SOURCE = "src/_lcm/egm/outer_refinement.py"
OUTER_GOLDEN_SECTION_SOURCE = "src/_lcm/optimization/golden_section.py"

_CURRENT_IID_SOURCE = "src/_lcm/current_iid.py"
_CURRENT_IID_KEYS_SOURCE = "src/_lcm/simulation/current_iid.py"
_CURRENT_IID_OVERRIDES_SOURCE = "src/_lcm/simulation/current_iid_overrides.py"

_CERTIFIED_CORRIDOR_SOURCES = (
    _CURRENT_IID_SOURCE,
    _CURRENT_IID_KEYS_SOURCE,
    _CURRENT_IID_OVERRIDES_SOURCE,
    "src/lcm/shocks.py",
    "src/_lcm/shock_overrides.py",
    "src/_lcm/egm/upper_envelope/__init__.py",
    "src/_lcm/egm/upper_envelope/segment_envelope.py",
    "src/_lcm/egm/nested_floor.py",
    "src/_lcm/egm/finite_negm_query.py",
    "src/_lcm/egm/adaptive_nbegm_producer.py",
    "src/_lcm/egm/nbegm_query_model.py",
    "src/_lcm/egm/nbegm_query.py",
    "src/_lcm/solution/negm.py",
    "src/_lcm/solution/nnbegm.py",
    "src/_lcm/egm/outer_candidates.py",
    OUTER_INTERPOLATION_SOURCE,
    OUTER_REFINEMENT_SOURCE,
    OUTER_GOLDEN_SECTION_SOURCE,
    ASSOCIATED_SAVING_SOURCE,
    REVIEWED_PREFIX_ASSET_ROW_SOURCE,
    REVIEWED_PREFIX_CONTINUATION_SOURCE,
    REVIEWED_PREFIX_DCEGM_QUERY_SOURCE,
    REVIEWED_PREFIX_DCEGM_QUERY_MODEL_SOURCE,
    REVIEWED_PREFIX_REGIME_INTROSPECTION_SOURCE,
    REVIEWED_PREFIX_STEP_SOURCE,
    REVIEWED_PREFIX_STEP_CORE_SOURCE,
    REVIEWED_PREFIX_DCEGM_SOURCE,
    DECOUPLED_BOUND_SOURCE,
    S03_EULER_SOURCE,
    S03_DECLARED_LAW_SOURCE,
    S03_INTERP_SOURCE,
    S03_NUMERIC_INVERSE_SOURCE,
    S03_ONE_ASSET_STEP_SOURCE,
    S03_PREFERENCES_SOURCE,
    S03_SCALAR_QUERY_SOURCE,
    S02__LCM_EGM_OUTER_ENVELOPE_SOURCE,
    S02_LANDING_COUNTS_SOURCE,
    S02__LCM_CONTINUATION_SOURCE,
    S02__LCM_EGM_BUDGET_SOURCE,
    S02__LCM_EGM_CARRY_SOURCE,
    S02__LCM_EGM_QUERY_DATA_SOURCE,
    S02__LCM_REGIME_BUILDING_Q_AND_F_SOURCE,
    S02__LCM_SIMULATION_AGENT_PARALLEL_SOURCE,
    S02__LCM_SOLUTION_EGM_SOURCE,
    S02__LCM_SOLUTION_KERNEL_OUTPUT_SOURCE,
    FEASIBILITY_SOURCE,
    *_ACTION_GRID_SOURCES,
    *_UNIFORM_PROCESS_SOURCES,
    NATIVE_VALUES_SOURCE,
    NATIVE_ARCHIVE_SOURCE,
    STRUCTURAL_BLUEPRINTS_SOURCE,
    SHARED_CACHE_SOURCE,
    SOLVE_PENDING_WORK_SOURCE,
    EAGER_CORE_SOURCE,
    RUNTIME_SHARDING_SOURCE,
    COMBINED_ABSTRACT_PROGRAM_INPUTS_SOURCE,
    COMBINED_ASSEMBLY_SOURCE,
    COMBINED_CHUNK_ADMISSION_SOURCE,
    COMBINED_CHUNK_OFFLOAD_SOURCE,
    COMBINED_CHUNK_OPERATIONS_SOURCE,
    COMBINED_CHUNK_PLANNING_SOURCE,
    COMBINED_CHUNK_PROFILE_INVENTORY_SOURCE,
    COMBINED_CHUNK_PROFILES_SOURCE,
    COMBINED_DIAGNOSTIC_OPERATIONS_SOURCE,
    COMBINED_FORWARD_PROGRAM_PROFILES_SOURCE,
    COMBINED_POPULATION_OPERATIONS_SOURCE,
    COMBINED_PROGRAM_ARGUMENTS_SOURCE,
    COMBINED_SOLUTION_COPIES_SOURCE,
    COMBINED_RESULT_SNAPSHOT_SOURCE,
    COMBINED_VALIDATE_V_SOURCE,
    COMBINED_LOGGING_SOURCE,
    COMBINED_AUTHORITY_SOURCE,
    COMBINED_ENTRIES_SOURCE,
    COMBINED_STORES_SOURCE,
    SIMULATION_POLICY_PROGRAMS_SOURCE,
    PUBLISHED_POLICY_SOURCE,
    SIMULATION_ENTRY_ALLOCATIONS_SOURCE,
    SIMULATION_TASTE_STREAM_SOURCE,
    SIMULATION_MEMBERSHIP_SOURCE,
    COMPILER_INPUTS_SOURCE,
    MAX_Q_SOURCE,
    ARGMAX_SOURCE,
    COLLECTIVE_SOURCE,
    LOGSUM_SOURCE,
    GRID_SEARCH_SOURCE,
    CORE_PROGRAM_SOURCE,
    OUTPUT_LAYOUT_SOURCE,
    VALUE_TRANSFER_SOURCE,
    FOOTPRINT_SOURCE,
    INTERNAL_OUTPUTS_SOURCE,
    ACTION_STREAMING_SOURCE,
    ACTION_REDUCTION_SOURCE,
    COLLECTIVE_ACTION_REDUCTION_SOURCE,
    PROCESSING_SOURCE,
    DISPATCHERS_SOURCE,
    FUNCTOOLS_SOURCE,
    CONTAINERS_SOURCE,
    ZERO_SAFE_SOURCE,
    PROBABILITY_SOURCE,
    ENGINE_SOURCE,
    STATE_ACTION_SPACE_SOURCE,
    SIMULATION_SOURCE,
    SIMULATION_TRANSITIONS_SOURCE,
    SIMULATION_COMPILE_SOURCE,
    SIMULATION_PROGRAMS_SOURCE,
    SIMULATION_PROGRAM_TYPES_SOURCE,
    SIMULATION_RUNTIME_SOURCE,
    SIMULATION_OPERANDS_SOURCE,
    SIMULATION_HOST_SOURCE,
    SIMULATION_MEMORY_SOURCE,
    SIMULATION_PERIOD_INPUTS_SOURCE,
    SIMULATION_REPLAY_INPUTS_SOURCE,
    SIMULATION_VALUE_READS_SOURCE,
    SIMULATION_VALUE_PLACEMENT_SOURCE,
    SIMULATION_CHUNK_INPUTS_SOURCE,
    SIMULATION_ENTRY_INPUTS_SOURCE,
    SIMULATION_RESIDENCY_SOURCE,
    SIMULATION_GATED_ROUTING_SOURCE,
    VALUE_TOPOLOGY_SOURCE,
    RETAINED_BUFFERS_SOURCE,
    SCHEDULER_SOURCE,
    LIVENESS_SOURCE,
    CONTINUATION_READS_SOURCE,
    CONTINUATION_ARGUMENTS_SOURCE,
    NBEGM_SOURCE,
    WORKSPACE_PLANNING_SOURCE,
    MODEL_SOURCE,
    SOLVER_API_SOURCE,
    BACKWARD_INDUCTION_SOURCE,
    PERIOD_REPLAY_SOURCE,
    INITIAL_CONDITIONS_SOURCE,
    RESULT_SOURCE,
    RESULT_DATAFRAME_SOURCE,
    RESULT_METADATA_SOURCE,
    ADDITIONAL_TARGETS_SOURCE,
    SIMULATION_RANDOM_SOURCE,
    SIMULATION_RANDOM_ADDRESS_SOURCE,
    FOLD_ZERO_SAFE_SOURCE,
    SOLUTION_CONTRACT_SOURCE,
    GRIDS_INIT_SOURCE,
    GRID_BASE_SOURCE,
    GRID_COORDINATES_SOURCE,
    DISCRETE_GRID_SOURCE,
    CONTINUOUS_GRID_SOURCE,
    PIECEWISE_GRID_SOURCE,
    PROCESSES_INIT_SOURCE,
    PROCESS_BASE_SOURCE,
    PROCESS_AR1_SOURCE,
    PROCESS_AR1_ON_NODES_SOURCE,
    LCM_GRIDS_SOURCE,
    LCM_PROCESSES_SOURCE,
    LCM_STATE_CONDITIONED_SOURCE,
    VARIABLES_SOURCE,
    PARAMS_REGIME_TEMPLATE_SOURCE,
    PARAMS_PROCESSING_SOURCE,
    DTYPES_SOURCE,
    LCM_TYPING_SOURCE,
    NAMESPACE_SOURCE,
    PANDAS_UTILS_SOURCE,
    MODEL_PROCESSING_SOURCE,
    DYNAMIC_BOUND_SOURCE,
    POST_DECISION_BOUND_SOURCE,
    BOUND_PROOF_SOURCE,
    BOUND_NORMALIZATION_SOURCE,
    USER_REGIME_BOUND_SOURCE,
    LIQUID_BOUND_DECLARATION_SOURCE,
    AGE_BOUND_NORMALIZATION_SOURCE,
    "src/_lcm/utils/counts.py",
    "src/_lcm/egm/nbegm_step.py",
    "src/_lcm/egm/nbegm_segments.py",
    "src/_lcm/egm/framed_arithmetic.py",
    "src/_lcm/egm/ez_kernel.py",
    "src/_lcm/power_mean.py",
)

# Byte seals bind reviewed source files to the generated inventory. check_seals
# refreshes these hashes only; the independent callable and module contracts below
# still reject altered transport after byte resealing and require semantic review.
# Source seals and corridor anchors require semantic verification of the combined
# inventories before refresh; these inherited pins deliberately retain that gate.
_SOURCE_SEALS = {
    "src/_lcm/current_iid.py": "b1d9f46745ecd5b63e8bc65c17949b4445da89ec2442964ce13b98a16d57708f",
    "src/_lcm/simulation/current_iid.py": "dc7b7f7e18fb6d7aee78183b00d4b3b643d4c5a4fdd23750f269f7c2bc6463f1",
    "src/_lcm/egm/asset_row.py": "4d488af69e7f86aaa658e88e8782d825b017d9c25a9962e007f31b790fb0e2c6",
    "src/_lcm/egm/continuation.py": "119973c3d85177674f63e0e34b3f848eaa32abc1209d562dfb55892788d91c27",
    "src/_lcm/egm/dcegm_query.py": "51921071fed5e8ccf6ba843e415cad9254416e9e8ab00e9a0452b1211a831a01",
    "src/_lcm/egm/dcegm_query_model.py": "5900aa7c3d566a92a75c63415484edf284c5544c09da153199cf373b7d558705",
    "src/_lcm/egm/regime_introspection.py": "34a907ce9ec670d320d4939741abb53b973d31bfa75fe811eecb25f6a2dde690",
    "src/_lcm/egm/step.py": "edc1892f078e1ab3b11cd3b9fffd7aa8e1828520be432a52884ef9422237d36d",
    "src/_lcm/egm/step_core.py": "4c915148ef723ccdc91ebd25e5fa3e2e7aa7911d83793e085991c20d401dbc4b",
    "src/_lcm/solution/dcegm.py": "3dfa98c6cfd7a9a7378f6058d873ece5f26c9251fd3f81515ef80795a9c9a90d",
    DECOUPLED_BOUND_SOURCE: "d33ac3a5b9e9fe02d2ed738d21bd5345fbe2ac4435a525fc15eaffddf56b62f8",
    S03_EULER_SOURCE: "a5e95cde939adcefdf3d8310f6617df4f203ae3479bc318cd92ac51c020d0f55",
    S03_DECLARED_LAW_SOURCE: "bfebb10d3f7fe5895809a48b3a65072abc6b83c3f03aaf59af584e195b3fbd3e",
    S03_INTERP_SOURCE: "5342395107f83af0473fcab69b8e73c5aae2f4024b67c0d0c00d33d543132159",
    S03_NUMERIC_INVERSE_SOURCE: "57b4d9983131c5b4ce102c96372c21517b7d8932e0e5d576a4e95e585a7597ea",
    S03_ONE_ASSET_STEP_SOURCE: "b734680fb713d286a357e73a99170a94d6781b6bb9a6b82311e39680f11ef887",
    S03_PREFERENCES_SOURCE: "ace2384bad5381da27824a99b6a4a2655e2445ddd419f730f31643ee16bbfff5",
    S03_SCALAR_QUERY_SOURCE: "f3842ba481bfe61e004af9284c835d8679d1ff920ac92cf4483fce91dcd12eeb",
    S02__LCM_EGM_OUTER_ENVELOPE_SOURCE: "26b883d7706f6fe545d6153457ac99131a286ee8d605201e66edc79d9a74920b",
    S02_LANDING_COUNTS_SOURCE: "0eadd1348db473d0f6e67416c61e3719578547ddfd05fbbb27d590fad62ce05a",
    S02__LCM_CONTINUATION_SOURCE: "5919b03de9438fce75c9cef58b273e221030a4496ba84656470ab7821a2949df",
    S02__LCM_EGM_BUDGET_SOURCE: "49891e63ef3f8be0b02b538dde19c52051f0d529360aee305f711d464abf2813",
    S02__LCM_EGM_CARRY_SOURCE: "add220d0c53d0b5b2cb8a5adb502f90aaad5fe739132271fab7c4921c7ab12ac",
    S02__LCM_EGM_QUERY_DATA_SOURCE: "3292f84cf2c67bbbcd0ea64ccac06537977cbc6901e09a176bf33094e4fd9e5f",
    S02__LCM_REGIME_BUILDING_Q_AND_F_SOURCE: "c75c9d6fea346471551dca38e08cc7c172b0a22427f041fd7b0ca6a962460dff",
    S02__LCM_SIMULATION_AGENT_PARALLEL_SOURCE: "2fe3b8b8079a97c64f77551ba39e5ce924970a997d1dcef87a48288c1a64445a",
    S02__LCM_SOLUTION_EGM_SOURCE: "183e1ea1758f47f2a2ff4f4116b2a194f10fdad834f0d1c7c4027ecea827d394",
    S02__LCM_SOLUTION_KERNEL_OUTPUT_SOURCE: "94db2b236dec7dae067ba724820e7b6427df760dd71b422625278c437f19b491",
    AGE_BOUND_NORMALIZATION_SOURCE: "9e89145a1faeebc2a51221df8eec756290d2ca4df468728b924607cf1a949c21",
    DYNAMIC_BOUND_SOURCE: "68a56a974e3851ee69fb5abdc84a3a2886cffa93f50519860d011bb3b566cbce",
    POST_DECISION_BOUND_SOURCE: "4ff8b8c7b64be2395c821acb5f328765c7a9ac2c5198fd0b2be3960227837f6c",
    BOUND_PROOF_SOURCE: "b001df34cfbeff170c40f7d052de76408508e03b50395531d77122ae4279d72a",
    BOUND_NORMALIZATION_SOURCE: "b8120b70c94512290b77cc66c64072289f1006b704fab138a9492236f38a523a",
    USER_REGIME_BOUND_SOURCE: "b76c13455172b0ebb409973f5c5fd454cdbef9183fa19fc9e390ade05bcc2af4",
    LIQUID_BOUND_DECLARATION_SOURCE: "fc3fce925d627b04f6e5b890828c887e8caf8af23ffb7152be98f7b2cf346e4a",
    FEASIBILITY_SOURCE: "a12ee5c91a436140bc5d4066de666331a5f515fd6a64ae1cb1ac30a17679a3cf",
    ACTION_GRID_SOURCE: "1b58968012a3afa04baf8f2afdc8b9372abf7756c29f9f32d0ba6c8834b72476",
    SUPPORT_TRANSITION_CHECKS_SOURCE: "c79c932f324e68e940fb9a28c2bd738b5868345317d4e77265562cae3e5206c3",
    SUPPORT_DIAGNOSTICS_SOURCE: "cb0cc50b5a4cb012b9435d8c68aba07ba4558b41325ce639a01d4e5f5890f33f",
    SUPPORT_PRECONDITIONS_SOURCE: "e256c674cea99546d214b2790607bb790ae2aa7876cafbfd3aa42d5b04440fdd",
    SUPPORT_AUTHORITY_SOURCE: "fde7c80b772666142906cf104c65142bfa361f4e87428095c69c40fa64d54940",
    SUPPORT_FINGERPRINT_SOURCE: "1d7e527eeee3b77f4e8de39b82cc6c548c1d2cec6a112852635d10868a98ede8",
    UNIFORM_PROCESS_GRID_SOURCE: "7ab7cd30bffa6b99e189b00a6a0f7c8b4b69b30ba9ef134c014ce43a8ff2528e",
    EAGER_STAGE_SOURCE: "08fe68cab844ecc8fd85ee5ffe7fc4142aabb7869ebf4029dbfbfc63ac517903",
    PROCESS_GRID_RESOLUTION_SOURCE: "9c273e5300163f63a70c62d2dd145abbaec33fa7c542d665086e504265aa6198",
    NATIVE_VALUES_SOURCE: "e88d37f7ca7e1bd08fe163679013fb318be8011669f483e772465d570ab55460",
    NATIVE_ARCHIVE_SOURCE: "1a983b270d5167a716cd2fa72e77fd7be1faae08ef0d09cdc62aeb8826a6989a",
    STRUCTURAL_BLUEPRINTS_SOURCE: "5b106438f690f377b9ec63e3a40351cc4d39d1d6eb3da1cb884e9eb2e626bcb9",
    SHARED_CACHE_SOURCE: "9a6fc76fe864e85ad7857365cb7530af3e825553c4e84c2213ca7a7a0dc70920",
    SOLVE_PENDING_WORK_SOURCE: "57f7b7a038b46e3bf7ac58abe129da261fdda48eae5bfd1280fa7236a32449fe",
    EAGER_CORE_SOURCE: "6ec1783865a2be321bc00df48e9e45065fa5619e33e02c07c2a894245a1e3bc8",
    RUNTIME_SHARDING_SOURCE: "13f6b68846532c6631f27db1c84b47f6c866a992e037dfd8e40c791c16f50f90",
    COMBINED_ABSTRACT_PROGRAM_INPUTS_SOURCE: "1cd56f79246ab8bc011534470d00139cdd346f025c5754463feedb6b492b4ec6",
    COMBINED_ASSEMBLY_SOURCE: "dfbe9fcedb7bde3f0e237c313725ca57279a5b77d5d7d6c9ecb0c9d278a2189b",
    COMBINED_CHUNK_ADMISSION_SOURCE: "a0c7a3d945e8a398283b6087faec65a6314dea56b352c4c8d3f3ea056401e6e9",
    COMBINED_CHUNK_OFFLOAD_SOURCE: "53ea762fc6997422847047b80f4d5cc75af443f1341a2029e81fc99030248193",
    COMBINED_CHUNK_OPERATIONS_SOURCE: "82b9a6ac7aecad4438570c4e681e02ac8aeb75f9d0d76cc8b2d378af9b53e7e9",
    COMBINED_CHUNK_PLANNING_SOURCE: "512a24516884f533d2a37c46dc39969aef4caaaec48f63f3779dd9403d426e1a",
    COMBINED_CHUNK_PROFILE_INVENTORY_SOURCE: "b19ed20b0d0bd1995450a4e282e4e941aed049e9007dcaea0c514b29ce1e6d5f",
    COMBINED_CHUNK_PROFILES_SOURCE: "7141391caffe172f2f46c0654441b303817ab5bbc00e8572116a6b643efbc0e5",
    COMBINED_DIAGNOSTIC_OPERATIONS_SOURCE: "0c5ab49791b2b3e4e8dda1f36913bc218fd04b7bd66b21943213717a6eca693d",
    COMBINED_FORWARD_PROGRAM_PROFILES_SOURCE: "cfbf7ae2480f71bcc9856914f314557fb5601c51c3ad907c42ed1ef53346439f",
    COMBINED_POPULATION_OPERATIONS_SOURCE: "aa0cd1df7f87f84743b0a1d2d29674e188a143acf48aad077dc87c126314da2e",
    COMBINED_PROGRAM_ARGUMENTS_SOURCE: "b35bb12233c75bbb7166a8e751746d9d6d6245403a0ec679cb478c5d488a3861",
    COMBINED_SOLUTION_COPIES_SOURCE: "ffa65b56d520f8e3eb696804db4d89f759336ea36f0fdf9216690d463aeca58b",
    COMBINED_RESULT_SNAPSHOT_SOURCE: "bd4ba7394e21f67da156838c2508339c7fab026fe833b94e7b1f8b6c6c522144",
    COMBINED_VALIDATE_V_SOURCE: "8ef10fa06261d4347d5921b9ea9837a63adc39e358dfa95a3ee1987abd737660",
    COMBINED_LOGGING_SOURCE: "e2c2e5c8c9bbc14afd743db5f851465eec6ca7c7cf574c8ce167cfcf5d783f5b",
    COMBINED_AUTHORITY_SOURCE: "eb28c995a42c615615882fb2be135a01b7491b50d34c76b684015b62ef18cb28",
    COMBINED_ENTRIES_SOURCE: "18e2beb5d483ae3ac15fe51e2da307254d68992bf32c1d39aebe9ebe20eaecf4",
    COMBINED_STORES_SOURCE: "ad9ebfbe018212f5905836515cdcfabc2ac3f58e8ba081dbc1351026321fd544",
    SIMULATION_POLICY_PROGRAMS_SOURCE: "f164e84e98980b290e7962707cb241813d33f931a1515b6210ad19b99dd81b87",
    PUBLISHED_POLICY_SOURCE: "7b31b503c2f5f6c0019caf83a582e5935c7db4e78aad5cf0f74798bd99e90a40",
    SIMULATION_ENTRY_ALLOCATIONS_SOURCE: "d9ac50d9523822952e8970ba2aeb1e29641df2909dfa6025348b00329dd9699d",
    NBEGM_SOURCE: "f42273b23666608466f5598191f9627012d316e843b32630730727304b510c09",
    CONTINUATION_ARGUMENTS_SOURCE: "f83ef040d338ac48cd8e8de945d01d63ccf6ca2a2c960f50e8fbf0a4fabd681d",
    SIMULATION_TASTE_STREAM_SOURCE: "95a136e3d359a87ee4c9003713669f0712e821bd720dfcd3ee66314a7f044935",
    SIMULATION_MEMBERSHIP_SOURCE: "963664d6e5f651f67dcad8ef6c3489fb3a1b3683abaac5780b3f6dba0afc9212",
    COMPILER_INPUTS_SOURCE: "92c4660bd76b393c552606e5cecf6687967c3ccfb2e07992bea0264f38798a7f",
    SIMULATION_OPERANDS_SOURCE: "47bc7d8e89f8f3f422bff37b04401b1539a64ad85170f977390af86a4892cd09",
    SIMULATION_HOST_SOURCE: "bdd8c353d60e01bbaa6c01b70e6e2aa31240c14e8d1b6510db88178e358814a7",
    SIMULATION_MEMORY_SOURCE: "cc6b36c4a603d74fd7efe389aed62664692950c80df843369946c66cc2d68bbc",
    SIMULATION_PERIOD_INPUTS_SOURCE: "dfdd2db20d9e6f804b6616de191358e8d9e687a7e19f5a0ec752dfded7e86f8d",
    SIMULATION_REPLAY_INPUTS_SOURCE: "3749ed7976dbf09ecd3c5eea4ac050677239066e4c0f6248e582010096f4fff6",
    SIMULATION_VALUE_READS_SOURCE: "fc91c8d3f7f73a6e1aa2dc1da471a048f3597ea9d21a3c3e898819759b8686b3",
    SIMULATION_VALUE_PLACEMENT_SOURCE: "51fa3b6b455358a45dadc71d23a829ae6fa98e16051278e05c181e5c0672b987",
    SIMULATION_CHUNK_INPUTS_SOURCE: "8e3d123826cba2eb19fd94ca7c6db3196a0b1dbfd97bebe45b00cabf12dd91a8",
    SIMULATION_ENTRY_INPUTS_SOURCE: "be335f7aa888e2a1a7e83c1ce72751c44b21b3b4d300baa9e4211f9969055a1a",
    SIMULATION_RESIDENCY_SOURCE: "e83769875b2bb2e6bd44b0aa0d82da4fe2ae2a8558b8ef720ba2af83f49231f0",
    SIMULATION_GATED_ROUTING_SOURCE: "bf2283251186ddb37303c9038501e2ea0cf7ad5a55628b0b5610f9a43f95090b",
    VALUE_TOPOLOGY_SOURCE: "e76ef0fe8990eb191a491be6a0cdf35fb82befa0c391d063a237267332b4965f",
    RETAINED_BUFFERS_SOURCE: "f331d80ae6ed0996be3d6f3bd28d8a7c488bb7f6d38c392631c5d548e5b84b1d",
    SCHEDULER_SOURCE: "340dace15436db579a46d524e8139ab5578ad5b7e6c06b37d9256cba2d2332fd",
    LIVENESS_SOURCE: "4226138a1da37ca9bf2e6fb874727f8d81b380a5ebae18abcaae33a2dded612b",
    CONTINUATION_READS_SOURCE: "14f65433f9d89d2901865fc486e193d92d9c97db9ec02d3032f130f5304f14b2",
    WORKSPACE_PLANNING_SOURCE: "69542beaf64d033cbf8db88a449f9419ddcbdffbaa7f46b83304d5b9eba78972",
    SIMULATION_PROGRAMS_SOURCE: "2b1481d35cee3122490535b0e61dc0d7f3c9ecee05b7b4a2f87e632a3bb55152",
    SIMULATION_PROGRAM_TYPES_SOURCE: "135ec11dc6993cfc134753b35ed6df1f738f7deb0fb7a252d3c48bcc0a8feee8",
    SIMULATION_RUNTIME_SOURCE: "f6de8b4a6d1ea8eb256f3e69f6b0e92c8977ef095745551e567ecbd0e4ebfd69",
    LOGSUM_SOURCE: "e12061dd4f0f0176324182a2eb875cb6ebe4b97174091c597d46a622df93ff1b",
    ARGMAX_SOURCE: "eccb5bec3d09bf3386091437dc2e23132d0b65f68d2ac46391a8da6926722a2b",
    COLLECTIVE_SOURCE: "32e52ff15b9bb3c1fb4aca7d9f524f94779182f41ade3df048b995579bf9b388",
    MAX_Q_SOURCE: "3cffd7ef0e0428366c519d73d1f074bcc4190a93371d9949087ab05f56ea4b71",
    PROCESSING_SOURCE: "321b3529d0886a0a19ba9ebd506b171bc797a34cfc661ed19b99cfbfb7cf67a4",
    GRID_SEARCH_SOURCE: "e9df98ba746bc7a5c07fa1adc7d5658c7d7fb656b516e1b4d8b069ad4ad1e55a",
    CORE_PROGRAM_SOURCE: "8f33bb6e2b9fb99ffe6646e1100cfe3ee251f25fd096f39372322e62ada1f4bb",
    OUTPUT_LAYOUT_SOURCE: "7b06879d050cb5c608db1efaca3dab8c3a04bcdea09b3b9b45ddc393fba5bd3d",
    VALUE_TRANSFER_SOURCE: "95bc1e8e529f3ec62f33393f5ac68bcc458557e825efcc72ff456209f73442b5",
    FOOTPRINT_SOURCE: "63c62e16d164385d62d4be513045db68c447b7ea7e53e82e14ac71005e06bfc9",
    INTERNAL_OUTPUTS_SOURCE: "2c084c8af5f276cd430fcbf6ffefeaf3eca551fac611ae3658a03522af53ea9f",
    ACTION_STREAMING_SOURCE: "7340990c7657263082eb91e0ab046eca03d2761b27b050566c65f45b9414a5e2",
    ACTION_REDUCTION_SOURCE: "bb61d2f5e9b8688fff218d2dd5f126b6f1fc45615036a87da40ecdb53573161e",
    COLLECTIVE_ACTION_REDUCTION_SOURCE: "828d0569b071704516d99a766f7c681b2278770ebaac231c27acc409dfdf1d8a",
    DISPATCHERS_SOURCE: "14fd5463c69d90d71487b21aa1ea633a627d6bf469ccf2e9fcf34eaa3531ee9e",
    FUNCTOOLS_SOURCE: "10e900f5833555fb9811dd15aaa9270d6d67bb1f070426ab9bc5dd0cf321f457",
    CONTAINERS_SOURCE: "89f7e7c99b89b786a4e69b0725ead6f3ae73d83b4d349fd8933303c20028a53f",
    ZERO_SAFE_SOURCE: "3bb19cb1f62681dd9db9981fde1244e8b0d78247e3344c72fd195ba31594b0a0",
    PROBABILITY_SOURCE: "beb2f017cf9c1ffc155701bb5c8f099b0ffbe49f204b0aa53745f69373724ada",
    ENGINE_SOURCE: "f1d2f2a6bead657ff6f7e1abc29a56f9cec84b33b204491c6a620128e3636557",
    STATE_ACTION_SPACE_SOURCE: "e3987c2da4c3ae9320156ae9101e6c67ecf0b4371ff42af67688cb55973426be",
    SIMULATION_SOURCE: "8c886334fd952560fa4ac84438bfeab4c2f853a2058b9d600306cdb79f0fa22f",
    SIMULATION_TRANSITIONS_SOURCE: "0b5f26d4e6df16f1614b76a50842762ff66e64f8c64cdca46bb48746f1d94c7e",
    SIMULATION_COMPILE_SOURCE: "898e187adca3a5ca41831faaf5e11cca8c58e2cae92942c2b3deb6cbeb1816a8",
    MODEL_SOURCE: "ecd08b830e0a2c8b26dc6056653c065e707c4fc2550e4969cceabc71b8bda40d",
    SOLVER_API_SOURCE: "84b5ca689c21b2715a1fc18ec6e8fd1573c55c27c841651b6f93e125dd81443b",
    BACKWARD_INDUCTION_SOURCE: "d71bfa11387760de00dc3d3159294e6e882102967134c3cfaeb4461c67c8dec3",
    PERIOD_REPLAY_SOURCE: "dc185db7c41eff5b1f6c204b3b83a95ed45e240f5e0bc0173a1d36d729d702ef",
    INITIAL_CONDITIONS_SOURCE: "4e33f8d5fd41db06bce4174b2682327fb2281696e418d4db0fcbf1812a4557a0",
    RESULT_SOURCE: "29504fdf2ce0b608166437e7b4ca1dded37f26367803c5c36e54e5672aa698b3",
    RESULT_DATAFRAME_SOURCE: "e8f71517fa0af2df1f135f495edbc318c727f87f339cd57af88e6c36f2bda16b",
    RESULT_METADATA_SOURCE: "1bde2ee875bbb4b40b1d6da96802083d6f58e3e894fcfc00f6c455261cfb2b67",
    ADDITIONAL_TARGETS_SOURCE: "a4dba9bc001c4c43f96d8bf97794ad0baa8e2da2cd57a3e5fd48107c11b97c9f",
    SIMULATION_RANDOM_SOURCE: "5298cd5e589e1d4a6d630326efaeebe9da81d5c742501c871ff73cad9e7928ea",
    FOLD_ZERO_SAFE_SOURCE: "f5555202874e514a33026a5e0d8a96fa153dcd378468316927fb88f355765650",
    SOLUTION_CONTRACT_SOURCE: "6c7b5363093b114d95f270670729b7264e9b5c4c65622a5ab92cdb2b5f19cc4a",
    GRIDS_INIT_SOURCE: "a3b489f06a70dc3604b6d46f7e085a3b2fd7747b5788855c4c9859a0c6341f50",
    GRID_BASE_SOURCE: "2d9c7f1a0827f3ca172417a2ee2bf60b15c9ccb3dcedf3a94fb502e2d57538de",
    GRID_COORDINATES_SOURCE: "b4e39028df9514ac4f2195d6f2136fb299d7f96c2884938ef46b0c3d02cdd91c",
    DISCRETE_GRID_SOURCE: "880b5876acb0ebe38cef82e37fd18277a6d4f53948ea062f9dd43d217ad69bf4",
    CONTINUOUS_GRID_SOURCE: "1b0668d833e77064ea6aa8bc768232fa4c75985be5bde7ae938bfc9f905b8b65",
    PIECEWISE_GRID_SOURCE: "c7f4e4e41866860ce6f9d7c8d89f4d3b01c8c749b4e6b7da0851f6a402a0c6ff",
    PROCESSES_INIT_SOURCE: "fbce6ed4c889cf4c30f5242c142b4dcf2fa9e186b75cd17be1557f827abff00a",
    PROCESS_BASE_SOURCE: "3a5b7b1dcc0f42c1ad2f0de2b684fe44efd65f4605eabaeb399520a101b209a8",
    PROCESS_AR1_SOURCE: "0c914854f3bde803cca8c1311448ee74802eddb24312acded8d98ac29d41b2b3",
    PROCESS_AR1_ON_NODES_SOURCE: "1da6c847824d8ca4afc8d4c06235b987163fcc89791c4ab71f913d0b07f1c292",
    LCM_GRIDS_SOURCE: "506b49cb439ace5b313dcce8b02f28dbcf5dc1da8f2c554008450594ccaf3f73",
    LCM_PROCESSES_SOURCE: "5a947ba3fa27cfab7b47208315e9bfdef42954e0106a866e294442c2f72fd67d",
    LCM_STATE_CONDITIONED_SOURCE: "1a513e7a504a7ce8adcbfd256022d9617b31670181b6b75ca98b262af3935bc1",
    VARIABLES_SOURCE: "ce0078b02b6844d8aaaf6df44b02c81eee5d09d5327f18e18f68894f7c41ad64",
    PARAMS_REGIME_TEMPLATE_SOURCE: "c6a71c3a54266f074cddbe95df9dc285a5ddcdd5bfbdcce6969ad4e4e4d01406",
    PARAMS_PROCESSING_SOURCE: "46eed239f458a7947ed4b440afa3300f22da3699532099699d3c76e2fea09826",
    DTYPES_SOURCE: "6d69b7a5c73cd112a16c3af2d447c6cbceea6ecc4030e513fe7bac1b1184815c",
    LCM_TYPING_SOURCE: "267390f2ad59623f29f443742fde518c91c2a51877eb2ec408add615e292e6df",
    NAMESPACE_SOURCE: "4b235ac066df7269dc19b05de30380a538c6337e14cfa3e7961d48f0219e692a",
    PANDAS_UTILS_SOURCE: "a9edb7f0e37ed8f2f4ec7005fca71b912f32f8adb29749a8c288ccaff4d2e7fa",
    MODEL_PROCESSING_SOURCE: "6756ac5ecc70cc13f3aa9a9a1ea7b92355cf7cc00af35eb6efafaf88be8a4d2d",
    "src/_lcm/egm/upper_envelope/__init__.py": "2615b9a364b7ca1c927ca68b752cff17b318268adddbb2c234c145ed59c196d8",
    "src/_lcm/egm/upper_envelope/segment_envelope.py": "bb6357aba8ec1bda844078d0bc44b880eff63b44bff8703fa5216c932fcb5f37",
    "src/_lcm/egm/nested_floor.py": "8983b037774946af7a90aa106268659a69963e2d8f5dd4b55c6f5532dd2dbb72",
    "src/_lcm/egm/finite_negm_query.py": "33b4731afdfef57414e37a984bae9bb73bac53397e5268f9ca7503c743af01ce",
    "src/_lcm/egm/adaptive_nbegm_producer.py": "cebef5c943abb0c3bee23b3d364c9ee1144c2e4f0d80b10f1fde54e9b02692da",
    "src/_lcm/egm/nbegm_query_model.py": "4a087b8ab5d3f337768870a0c9fa806845d6b97ecb36153ef298efef3d3bf58e",
    "src/_lcm/egm/nbegm_query.py": "405042be8a6caa02d9caa603ff4f8c76d51db1727f662d35a6371d3638d0b92e",
    "src/_lcm/solution/negm.py": "dbd380e1a49ae318075fd1a2a9599df02ae7255bf753cf59774267198760d0ef",
    "src/_lcm/solution/nnbegm.py": "4661b6bfc1f1285ce00a2062f75ace4e374f4df8d56c7a1e55b9c716dc1f0370",
    "src/_lcm/egm/outer_candidates.py": "efb2b1b6b091d32ae3584ef8ad0f815cd2cf3573644f795e4f2abcc3e2749e4b",
    "src/_lcm/egm/outer_interpolation.py": "2b1ec6fe0de427f994df39abade21f38cd05317b0e50a80da95fad8dd24ce6df",
    "src/_lcm/egm/outer_refinement.py": "03f1fc3529d3ec003948d515940407118533799f966dc5ca7f4a1ec4329de109",
    "src/_lcm/optimization/golden_section.py": "9e76572097e0281e76e59c0b7b430929cc9147754354780a6321f500bcd53f85",
    "src/_lcm/egm/upper_envelope/query.py": "c555477ccb82c30b5ef4b037b3bffb7867664963da0304479e16e3726bce4487",
    "src/_lcm/utils/counts.py": "6a601490a8d16f729a619efaa6d203326102d70b25433b3d112e5219b9fbb526",
    "src/_lcm/egm/nbegm_step.py": "062431ebf3ffa5a8b3633cf62d4cdc8c44b6aacd506edc379eea58c5cd23792d",
    "src/_lcm/egm/nbegm_segments.py": "658a74ca40e3da1c025c3d03e0f8bf695feb45953113521a4700f2c1d1890505",
    "src/_lcm/egm/framed_arithmetic.py": "f4b1fa68cc765fc1450222f7370256306d22b92a6488b40c3575e98f44e43877",
    "src/_lcm/egm/ez_kernel.py": "1cbc9e887fcb5916c16ca4a93a8f1855eee4885760892e16e7ab564a85b95d00",
    "src/_lcm/power_mean.py": "c6765430269abadea3d46196071be20173411632836848b73844b9a8c833b60c",
    "src/_lcm/simulation/random_address.py": "8ae34699a5f1f2c9f04467cd51023f5bb229f92b45d45eeeaa83d447d7b0d598",
    "src/lcm/shocks.py": "9b1c65183a918135386fef04c4ac3aee92766b629aaa218c3a85ec87ac58a910",
    "src/_lcm/shock_overrides.py": "da01dd13430d31d60dd01f3d5cf59e1234f2a334ae53bfa08b1f2c9ec2433ba7",
    "src/_lcm/simulation/current_iid_overrides.py": "2122c03b9199f5529123f81d1836c006aeb8355e9ff68c03f77e6c4007c24813",
}

EXPECTED_DIRECT_FLOW_MUTATION_COUNT = 362
EXPECTED_DIRECT_FLOW_MUTATION_NAMES_SHA256 = (
    "06e2d12297b5811c6808bdd7056ee03ab896f19a8b48ddbd0cdcfa043fdf882c"
)
EXPECTED_SUPPLEMENTAL_MUTATION_COUNT = 94
EXPECTED_SUPPLEMENTAL_MUTATION_NAMES_SHA256 = (
    "7608b456ddbde38de63537034bbecdfdaa3f443b84ced77ed1e6ea1a558679ba"
)
EXPECTED_UNIFORM_PROCESS_MUTATION_COUNT = 34
EXPECTED_UNIFORM_PROCESS_MUTATION_NAMES_SHA256 = (
    "4fbdcb296d5bf23c480f11f539555cad118f1a659b918b1155f2853ee3236336"
)


# Every reviewed corridor pin stands here once, keyed by the certified source it
# describes: the module transport surface (`None` where no family checks one) and
# the docstring-free AST digest of each pinned callable. Each certificate family
# below selects its subset by name through `_contracts`, `_callable_pins` or
# `_surface_pin`, so one reviewed fact is never written twice, and a stored pin
# that no family selects is a verifier error rather than a silent no-op.
_CORRIDOR_PINS: dict[str, tuple[str | None, dict[str, str]]] = {
    "src/lcm/shocks.py": (
        "7e7616e35b252662ac44b7ff6147f7c59be9f31e2a6b0854b42675ca603a5a02",
        {
            "BaseInnovations.__post_init__": "cd0f21f4bc475607eb08754b66bf2358801f9aeae39c011f1f832959f5daba05",
            "PhysicalValues.__post_init__": "197659855833cd6e1e432cb4b591d34825b74814c7a8a557d3215b66c0fc6b85",
            "ShockGroup._correlation_factor": "7da55119c17739dcbf16d5c8a8a7ffe96ac0c89adc30709103d95b6ba77fefa9",
            "ShockGroup._has_identity_correlation": "1e25f2dda842a05bddee592d8af5c8b2468cc2c13492c8a39da9e345ac9e4faf",
            "ShockGroup._realise": "3cf776a5646e204bd5ea3a5d470c83e6c1f8fe67a85481bcbdd7d33ca0207d54",
            "ShockGroup.validate_runtime_correlation": "5530dee1aac91ff23c35cbf56abec37581c8bb5424244b934f49ad8ad4d52c71",
            "_continuous_value": "acf5a53501fafbf59fa690e55e2f0086368bf93241c43c9b0d9ce8f1361075fb",
            "_correlation_pivots": "9d629ac925396be072ef55877d72bccb2717673a0f319dcb5adf610b90be0367",
            "_law_validity": "aa9cbeb326f1cdb5833b798c5b21ca5fe20398c9c513f08ef4a34cc3df30ff9c",
            "_resolve_parameter": "8fb617c8caeb9a43129b31aaf8d0db0b061c146fc59948737d8a049c0b95fff0",
            "_runtime_support_validity": "19a2c697579ef48e7c9df652eeccc4ef9fe00e36869f054c3e9af34e33500909",
            "_validate_correlation": "ed0d91621f82c0af843eac5fc10d990ffa0d4cb5eacca8c1161a5fa3750e7466",
            "_validate_override_array": "686f3fcdf6ce7a1955170329cce24aa58a0973743e6da85bdb7b6a011fba6b03",
        },
    ),
    "src/_lcm/shock_overrides.py": (
        "bb8808ff6d590929813c59df76f652ce4b01f7b0f6df54a9d34449689e5e40a8",
        {
            "_flatten_override": "2bd25f50aa424a3b5a598a65a250a83926d24ecb7fa9d70fe5133d08eb72c70a",
            "_flatten_override_with_keys": "94b1a11894b9596ba46612a1f4e44c53af720105fd99bb9241944581a21ceaa4",
            "_unflatten_override": "e9a2b1602b9a3e6254cb6064b56d7f0d55f39c457c4418cf46d20b3f4538e630",
            "_inverse": "0e2f0bcb820a55031fc7cca8aa2a066fc0e380eb906fb6bf2f7c9d5bba6d163d",
            "_recover_correlated": "5f574506c75b30d40c3db2a3f735bc2b0d44d1a08f1f510bd279904039453bc1",
            "apply_overrides": "1b12846ca2d9190f717a04200da04579ee6191c86fc6b85a777dc4144e6bb017",
        },
    ),
    _CURRENT_IID_OVERRIDES_SOURCE: (
        "2b6e56dae235dabbdf62aafcfe0f05951266c0e30f0a6bdaba5e1199a5336262",
        {
            "CurrentIIDOverrides.schema": "9fe11f509f4f1c5cbbd4e159f6f4fea3e64d5717696f548551331524dd354e6f",
            "split_current_iid_inputs": "2fa9962bae511062d3c2ba01f06f531916ac3b0fe096753d09fe4b9d9537da2e",
            "resolve_current_iid_overrides": "0abb47ee5be3b634062a789706e0087da1fa15415f31722ba26e5e564d44d10b",
            "gather_current_iid_overrides": "1a84fefae74ce51e721e2d8f111f6a00de42f91f05849e63ab267937493934b2",
            "current_iid_override_prototype": "ff86562120793ee7d33f2d33ad10719610f914b5e113a6af398bfb0e440f0528",
        },
    ),
    "src/_lcm/current_iid.py": (
        "e50cbc2b76d336f3dc86e086e5e2cf0484313364a0bef782e0b859056c9d33c2",
        {
            "CurrentIIDPlan.wrap": "535360afd1d9b70f09305ff5fbeefbc3bfce3ff65559fcef0d79958c0eab7ba7",
            "_node_codes": "683da7cf7dec001149abb08e86245f130cffb98ea4b992c92e4d38b701394fd6",
            "CurrentIIDPlan.realise_nodes": "dc6371f93e06ef690c4ff07532c92ce3c944c7481279adad7a962f24c2716289",
            "CurrentIIDPlan.realise_information_nodes": "53b9e51c2cc00c0e9635777269d39ac52f3a4dd84c57d88c939eda828b0e652d",
            "law_parameters": "076976d15cbc95fb891fc08f94911c1c7e720d22c1cbd970c4f263c726bf66ab",
            "law_informativeness": "a60d9180c5b91f398f581af7770ac9cd73bdc49a071a61cf120b325064c40b1c",
            "CurrentIIDDrawPlan.wrap": "dea79f52c8319892a972cceded7253628e932fb8957de7301dcc74093166e1b1",
            "_CurrentIIDExpectation.__call__": "07608a09297910bce3307ace0916faf2387abb4a50ed99fc577694522dff8a89",
            "_CurrentIIDDraw.__call__": "7eec6a2bf5c20b57569cd4b06de3d5a2b1d95523bf75aab0e4d72b694ec0334b",
            "_evaluate_node": "c9713ca7a2294d8e8c7cf8708c461ef3a646934530de2813b9ef2192f678b671",
            "CurrentIIDDrawPlan.realise": "726453b93caf699e7e18a952bdf40c5d0fddaf331e564d39f0df8baec820d3b9",
            "_draw_base_value": "cff2aa1500defa96d27574326cb93f587f63f9ba7f189abfd7d91b16c388c6cb",
            "_law_inputs": "633fe27cac8fb341533eac5cac6da75eb4f5c71f9cc423ddb64a5dda8c69ec49",
        },
    ),
    "src/_lcm/simulation/current_iid.py": (
        "4598dc81f2c4f1e1bea28080e9d9ed7d0dc4babd0f0a9f7fcd2793230d037efe",
        {
            "prepare_current_iid_keys": "b502e8d0c20980af8dee66948edc12be6f9a5107fb7d7933a37f7de241fb266a"
        },
    ),
    S03_EULER_SOURCE: (
        "4e5a7f4e7e8dd4078985cb75d25037ca0ba4b3c8c48bd321cfe53a90cf626963",
        {
            "invert_euler": "cb99ca28796152eba5f2d2196332b3ff56d5f1f2f2a8fde8febdc83240813712",
        },
    ),
    S03_DECLARED_LAW_SOURCE: (
        "d2a45e3ec72311c511f5c9777c6e9b711cd31212e5d23055aa507a45a9b7251f",
        {
            "build_declared_liquid_law": "1f092ac68cfd0c3f591416194f3242ea7b5b1cfb69a1bc8fa79b004991e95dec",
            "_DeclaredLiquidLaw.__call__": "9a5536d7a515fb98f3f042354bfa97fb8f624190b7b0307f5792017d56393851",
            "_landing_point": "6627c49ab256b4674526b01b47d63e9e224da58aef38debdfcf841b67f63722c",
            "_fail_if_law_reaches_past_the_post_decision": "d2f8518494408ea35d77cfa3e8d97cb2b5e3c636cff808750ce0ad6d4a8f180f",
            "fail_if_declared_law_is_not_increasing": "b8a1ecfbfe08e6e5aeed3004fd3100bbcb053459a3c6e881e151a478fabe2915",
        },
    ),
    S03_INTERP_SOURCE: (
        "88918ac7b2e69da92a272316537c11ab98641fe88e3085bac95a2f212a3dd728",
        {
            "locate_on_grid": "529f4225fa59a2a43561338d2eb92a3f647ffe47f490108abf6d4a5c5f262cb3",
            "_derivative_between_nodes": "c9306862fd7758c00d555b4ef6334642adb5b04d8a2db08d951fb82613e626a3",
            "_hermite_bracket_derivatives": "84cf50c30068ce7d9d7ec4d89d04d28166499b358692dd3cf62067fb3c10be3e",
            "_hermite_coefficients": "3cd1c06463f02317904db7373f74730f4bb47b54cdfb7b589f38b1b5d8b3d0c5",
            "_hermite_correction": "d153129dbcaed8b728284e16e3933c5e6a6a44bb6abf5c70efb521c6a6abc5fb",
            "_hermite_prepared_read_jvp": "5b9dbdf5e351acac43081243953cfe5745692aeb7dc96d4da44cdcb704c6f4cc",
            "_hermite_prepared_read_primal": "9ce9ebfac81536adff5c5bf758d485da8b132e3842467a58cd1ff889d8332450",
            "_hermite_query_derivative": "4be7864ab33e53dc9453979e47904d548a7c2047440e0010df1aa8b338e599ec",
            "_interp_between_nodes": "0f741652c0b3192da44ab65e9d0c7f739470891baadb4b7cd27104bb85d2b2db",
            "_limit_slope": "a189bd1550149f9cf9b51fc254a82b02a5d21f4a9de6965aa9f8281bd864818d",
            "_linear_prepared_read_jvp": "85bf1962824455c9e4d6339eba9a9970b66f2ffd0f2e4a70ee67d8afd7cd02ef",
            "_linear_prepared_read_primal": "07167557fe26da5fc34a0573b0e46154ce0fa3b79d35c22920bc22b1b6565ad3",
            "_linear_query_derivative": "b996bab660f42abd528da7c0711ae02b70010de12e2b66f9294c8595763fc1a6",
            "_read_prepared_row": "4ab9c5ae45c89d58a3ac5527b79800a814d7cd85ff78c4d338d22810b458ff9f",
            "interp_and_derivative_on_prepared_grid": "c4a41fa803297223bfb868ebcd2d64a07af6f8e3f828aa3aec4604e711dabaad",
            "interp_on_padded_grid": "8bdf3f765ea814ba015f9438fae930e97aae6e711e37b6a87424341b969351eb",
            "interp_on_prepared_grid": "99c63a2fa79cfdfa71b3f8c7ac0fb05ba61d6480f9a30f529501738d367d3120",
            "prepare_padded_grid": "f2db404818a9967041f8831507e58b87ed3a3710a0c9995766e6d5807b59ffc9",
            "_hermite_read_at_fixed_query": "77af4322e6295ee81c0184463b1e09992f7f869dcc49ca0931048bc7baac38e3",
            "_linear_read_at_fixed_query": "ca0513f458edc6da3c23b0641c9d1fc9a42519a51df544262fbcd410f096c2c0",
            "_sanitize_gathered": "f15f36a1a9eb348deef6838edfd1e278e0dcdcd9a3598010f0922fbb5adf3dc1",
            "interp_left_record_on_prepared_grid": "cf67aad998fa1f2fc49118e993b5f8eaf8163f0db9cb29d81cd8e4e79ffa5e30",
            "interp_on_regular_grid": "b8361002b5ba46c998b6e15c5fa90e7a77bf82712f94df1b49095a1f395e54f8",
        },
    ),
    S03_NUMERIC_INVERSE_SOURCE: (
        "9797f4d7256f34edcf8333ad993264fd1ff25f5afed42131456d87eb1b5a420b",
        {
            "numeric_inverse_marginal_utility": "72fb5e96adda692af5acd1568d18958d1fc9484e529fc57fdc272663d6507768",
            "_expand_upper_bracket": "d8ad54613fe388607008692b3bf4da97940a4af1e7a19a0e2efda24efa90cc64",
            "_LogMarginalUtility.__call__": "2c46c451670dcd7795514a71539ae0447528c376d9a858df052f7eb7a9f73300",
        },
    ),
    S03_ONE_ASSET_STEP_SOURCE: (
        "fdce6bee365eddbe912a14aae7430cf26767568a3be4e0cf6276d1e0cf2e83d2",
        {
            "egm_one_asset_step": "e2939751d59c8a9e92655ed93879c0a118952086d49c795e71ef99e8bcac1fdc",
            "_solve_viable_feature_row": "98ec98683f7a7ea70f8232b3d7ad2fbc89d90b01660de605ac84b7514b41677c",
            "_flatten_egm_savings_support": "18bc8519df8213e0eb6c6a2545d2404ffeb064f3273e338aeceae131f827c83d",
            "_flatten_egm_savings_support_with_keys": "7ac2f16c8e31a1c156c28dcb5fbac97a1c1f9f3c75b952ec0a6adb96ebdf83a3",
            "_prepare_augmented_savings_support": "bcca09dc9034a8984f6370cad65e60a8fcea559183fd94840c1053d8d15eb86e",
            "_unflatten_egm_savings_support": "485cb3bedb45e1720e29060276edbe32465450e7d3ff750af18af1186de1a6d4",
        },
    ),
    S03_PREFERENCES_SOURCE: (
        "109afe00a6ce95b82754a44bb475df1d2e784f7f273ed9a30be26a845aee8ccc",
        {
            "newton_action_ceiling": "d34dea57be4d832f09e9675cc70bf36405860b150612b92f42e126f415a9b06a",
            "get_numeric_inverse_marginal_utility": "6cc520a10772889130d44e7abfc0a7991da9b7fc5dd3febb17a7ab841c8865ca",
            "preferences_from_utility": "a36490838aee00e2321437c38fdc20051b216164cdb4af811ec6350ebced4ebe",
            "get_preferences_builder": "45614729e97015e9c81925d5fabdfd30d19abc64cef13d06dbd23850fcc153c2",
            "get_discount_factor_reader": "2b7949382770b5ec9b52ba86f733c316a1462cb0bbf20184f8b183b202321a27",
            "concatenate_regime_function": "f4bef061b9163c9c94a52b54faa01aa2ccaea6e70fb2ebbffcbfb9db8b3272eb",
            "_elementwise": "05d19fb977dd07c4326b34301f5a40a10bb505b4f85b395bab622f899ad7b16d",
            "_Elementwise.__call__": "45232c546c3cd46d99dcdb49e571ddc36f63815196994179348404be9afddb3d",
            "BoundUtilityOfAction.__call__": "cd5bd93da7d7c5095e90a6c0c08a6f71ba9aca1d443002df7b6d08d54c6fd645",
            "AnalyticInverseMarginalUtility.__call__": "fecd63faa0377a2d3126d32a3de7fc85b7d7e272b43b10624b32c64a3625bbc9",
            "_NumericInverseMarginalUtility.__call__": "b6ff7d397480fffe73bba40205383a67d7d61edbcbab39b144cdf53265f9bf59",
            "_PreferencesBuilder.__call__": "f257931ee22460734c6273ea7613cc16767e37635eefe886a08904adae9c586f",
            "_DiscountFactorReader.__call__": "2a3ed57ef910d44afe4eec5a642be3da5aa3280d4efe1094d3b0e21b4c1651e2",
        },
    ),
    S03_SCALAR_QUERY_SOURCE: (
        "674eece44a648aa5d11f74ceb53f804770070ef11b729563ec2bfa390f9b4865",
        {
            "build_scalar_egm_query": "bd1326f5c865c63dc98d0600fbce9329f83ef2718ce389a0e8de2d6bd8038d17",
            "ScalarEGMQuery.capabilities": "b053cdd58a0485b7dcb861c1a844ddfe8e2ad0557063933ab22d8fee53f85eb6",
            "ScalarEGMQuery.evaluate_floor": "72f76d6a421075fa835e879e1c5f626d73a01fd1510fbe6099fdd67663f5ee98",
            "ScalarEGMQuery.__call__": "50c0f50306ea80eaec8c287d49bd671c05b4800fb29f2165406c2d6e6a63400a",
            "_weighted_pair": "92a1599297342553108d5033cb86f78668c3f485a88ae5b556fcfcdac941c9ef",
            "ScalarEGMQuery.prepare": "3caab97eea40973ed294cb97fdffc5b4906b3d10b9c9fa7e8a515ab0119d99c4",
            "ScalarEGMQuery.read_prepared": "7cca1e8301cec235662fc8ce2736a92564de50d5d33392a872d7be915602e805",
        },
    ),
    "src/_lcm/solution/contract.py": (
        "fefeb04e798dbc193828e46f071f3e64ec61e8c4a89f096cf5513b06c5ac497f",
        {
            "SolutionKernels.__post_init__": "912d8964292f775063febd9b04fd1ca3bc519ee0206c3ed0d35724eeb4b8261a",
        },
    ),
    "src/_lcm/zero_safe.py": (
        "3cdeeb3a0b4240878e316fe0f68c378ea0377e9343a5fe6547f29318a572952b",
        {
            "zero_safe_weighted_term": "b195978b41d90822e8d123deb89d072aefa0ae2f25f20ef080faaa0a02472768",
        },
    ),
    AGE_BOUND_NORMALIZATION_SOURCE: (
        "64f784ab237b0e1b79d5ad1afa26bc12e2ff0a20d261fa36363dd762e97e4384",
        {
            "_representative_regime": "f29d97b0ae14560352487260cbcf912a15c8998a41b79e230f147150b8e28fc7",
            "_regime_has_markers": "b67132f829d8d615a5f37f24f637d0ca8a1373fb359ae475b09ad8b47f495cc9",
            "_collect_function_markers": "2de98beee2d6623244769af5986fd3d142872c784c9d78d4fa1d3c7118d80073",
            "_restore_representative_floor_source": "077e515099959d6077594286b87c07095c0cdc4b9913f37a47b583fce4b93dd0",
        },
    ),
    DYNAMIC_BOUND_SOURCE: (
        "47e04eeaf31c0db520e4b7605121101675e2bf2447a3d97b4e44a47f2c313bf2",
        {
            "ScalarFloor.__post_init__": "96a282fca105c66d73f0eb7be966b801915fe10ffa2cb252f05aa5112717a8b8",
            "ScalarFloor.__call__": "2cfcd2455b186f8b359699ae92c4166041d331c73ae2a208c155b3cc5141e4ad",
            "_ScalarFloorFactory.__call__": "ab1e15e27eaee55590863f12fae4f03c37be1ce4dd6ad2acaa7e586c27a0c904",
            "get_floor_node": "122754039740232aafaea9cea92e710d4ea4f2493324d4c294757ddd4ebc6cf8",
            "get_floor_source": "dae108673b302265cd2f43bf9b92bddc9ce8316f79e170486ae186e1e89c092d",
            "_bound_surface": "64250b7a03dbc5c649502ef2020619822321b1d2d6e85f98e7e9277a5a780ee5",
            "validate_declared_bounds": "fba28d311ece801b953584987ebc1adb91fceae266c0e82671257c0970886cd6",
            "_resolved_rhs_contract": "59be081918f3b4242376a8d3b07e3d972e809423abc7600ef28a4d8b900aec9b",
            "_walk_rhs": "8a078d07c51290199cecce01b40a2e503d248ad16558490bd58981671abf66d9",
            "_validate_scalar_trace": "9a01fa3d803d104dae5bcf33bf9fcba47b0b3da9b699338bc27cffa96ba4ca45",
        },
    ),
    POST_DECISION_BOUND_SOURCE: (
        "e853b33f7ce11cc22a285ba0adfa03f3c0a29a087d6aefb6c36972c4f2e1cd66",
        {
            "grid_origin_bound_spec": "04ef9da1f7e6497b5412e4503f89c408186d62d6e4b5819154b7fbb9843ff20c",
            "_PostDecisionLowerBound.__post_init__": "3f70b6d5eb0446941d6480a19fa1c3a08e2136b0e822d17c68f12c7ee01362ff",
            "_PostDecisionLowerBound.__call__": "fcadad03136641f331c3a8f835314bf79926941bcb74cca8e0d5bc46f29cd930",
        },
    ),
    BOUND_PROOF_SOURCE: (
        "2c21ad0040e40602978695a1cd6a1f9ab3f74bbd5428c6957e34b4ac315950cc",
        {
            "lower_bound_declaration": "d65539701dc064ed7e2149892f9fe712f8a05145a075853149fb8b64fdfb613e",
            "proves_the_savings_grids_lower_bound": "9f4a00a0a6331dca7ee2319456ba76eeeeb00ec32655ea82c0a97a41c981c04e",
            "matches_installed_literal_bound": "a04c27ea0fee72656c65834f1431f61f195534d54ab594e859b9a17d00cef394",
            "_SavingsGridLowerBoundProof.__call__": "bd9033db01a7dbf0983df0221bfa25a3f7ba4bf90ec8c3b2602d6b0e203be0be",
        },
    ),
    BOUND_NORMALIZATION_SOURCE: (
        "0aedbfeb232d6122489e2645eb350198ee265025e652d13aaf03c9150fa73044",
        {
            "_as_condition": "6cc274416faa629bb26103a3908e8e51e7288e6653482de2879f70b0fcb5b76b",
            "resolved_constraint_declarations": "d23d7bc024341ca3ef55afae485ceab6c4741ca992772b7149fa89b4a8dd89d7",
        },
    ),
    USER_REGIME_BOUND_SOURCE: (
        "527cba26a619ddbaa915980e34b5cb3a649ff8d2749e69348471ff6481510804",
        {
            "Regime.decomposed_functions": "fe6314f38e5ef3efc951791944268b3e7354fd27a73b48224ee12faa5d639752",
            "Regime._decompose_functions": "0198268a2169038ca6e6326b310f7e9194ec155fd3aed50b15841c3cd26c887e",
            "Regime.decomposed_constraints": "c2eb0670d4915b052ca3c633e74fe6f1ac4412fb7e98ef89deada53a8babcc86",
            "Regime.get_all_functions": "a1c4884afb9dd2bc1b05f7604fc78dc14fc8c55827d6c12a9eb5146fe33d38bf",
            "Regime._restore_floor_sources": "69769741b760abcada212f118e95506de0d69c49d9f3634d78f2affad9ea1b8f",
            "decompose_constraints": "18e869eef59cc56868cd7c5e0622082a8f5e97bb9da01f9b71abf0bec75be610",
            "Regime.with_engine_functions": "44c237e063f46eb12a39c75182f01788c831f5abe98e33bb23925027960624ea",
        },
    ),
    LIQUID_BOUND_DECLARATION_SOURCE: (
        "8dd94c379cce1d542fdd284bf9d0764dc9d37ee930803749a0d7bbcdb6c11bd1",
        {
            "post_decision_lower_bound": "d5e9d2abe489fa945b8f96eda964696749285aa564de2fb09188699bcffd954a",
        },
    ),
    FEASIBILITY_SOURCE: (
        "14124afdef55b542f7f99402c1635c6c118708293c64f855ed673901fabc1eca",
        {
            "add_feasibility_counts": "7bc017ccdf60cb94bafc4c242ddcc419aa2f574d543344780070039e41803518",
            "output_channels": "a58c2f8180b86bc6a59bd8c6d6bde5b886b3777989a5aae71b3c2e7f26fbf392",
            "_fail_if_feasibility_count_exceeds_capacity": "c8d23bcb6bdf4ce6fe05fbc48b5dc27c3c8a99595065b7d6de6d6fc9f384b26a",
            "get_feasibility_count_dtype": "0de30b8be631aec659c4a74edeb45f5f5c7665f58d1e198d1a1adcfa16e55c2f",
            "CountedGridSearch.__call__": "ed4825966484de7b773c4c3c1cc2c83221d2a0b08892205f0552b0ad904ddb24",
            "FeasibilityKernelOutput.__post_init__": "093dd630f72a209b8e73ce540acdf77d1d4e805eb09b320ff3fbe0f83bb4de4d",
            "_flatten_bound_status": "68caee0c590e90c6f5d34880286811f98fe7770b73d39e27feba49023f18ab77",
            "_flatten_bound_status_with_keys": "b1c81370223973b564e7743161977d5ba789105f0529ec449054612e17d1f141",
            "_unflatten_bound_status": "63c646528b73114f64cac550f0bb8170714b2dfb72f6ca202791b021a0822f67",
            "reduce_bound_input_status": "f004199b4c77a36a7b7db6392383e2d58c8af9e447b3cf708d55ab8d5ecd2188",
            "summarize_bound_inputs": "a75cfa6d0c180312cde07584c2d2b684072316578026e37ee69efdf79500bf28",
            "shift_savings_grid": "9366325ffbb4d4db7dc585eb8eb8b56703479466e69edd8198e3f178edc7cb9c",
            "merge_bound_input_status": "9dc530992abad82494cfeea7b3ca7153ffa79c12220cffd50df1a4a7218b4de0",
            "validate_runtime_bound_status": "4c0e9d5f4fd6ec96c84db8e1b3bc4a06365a46a518e6ea3a2244fa3923f8a774",
            "consume_runtime_bound_outputs": "0012537f0cec95117dee01a9c0d468494a9fa28a4203d1d2acb8ad4b6ff6d903",
            "_flatten_bounded_result": "e181906d1281e3ee2687a8d426f8cd999b12a1c89a8ec441fb3898842dd6a36b",
            "_flatten_bounded_result_with_keys": "3bc2c968d29c30b1eee6943cf2cf56e9035041c32f9aef755a503630804ace90",
            "_unflatten_bounded_result": "91086d3da01ca210ef84194af1324a8127f2ebd56fe0fa232541abc0f3782304",
            "BoundInputStatus.__reduce__": "6a29d32f2a085de1e8e64d3e18fb98068bf7638a8b8f9b630ae9bae0d26ec0e2",
            "QueryInputStatus.__reduce__": "775d0e2c35c57996a54a4f2962fdb6c1ac446f7d09851b18f5827fc635ffd923",
            "_flatten_query_input_status": "617df25d24056786960deebcca258542f149c9d4a3ec64ad2edfde8cdf2fb69b",
            "_flatten_query_input_status_with_keys": "4857518a88bae2d21226edfd818f724286fc38c768ca48405b1dab4eeae5ec05",
            "_unflatten_query_input_status": "967fc6dc4a9903133bf02ef2bc4f481d8c7d1281cb381a710972670d8de2d74e",
            "reduce_query_input_status": "b88d85e9def5bbe929def9d0313d8b4aac65aa7672b4560efe77cbde36b6a306",
            "merge_query_input_status": "f36484ba89d26dce1913770eeb3d9d81a7d579a0078d7e004e81d63e63edf199",
            "validate_query_input_status": "6cd05ba4b5993c08c8e8105821ec63520a3979170d6b35fb530ee1f17556aee8",
            "ContinuationReadCounts.__reduce__": "82bbccb044271d8974caf48cb1e9318626e3b7ed3d9638ab5526db3005e99564",
            "_flatten_continuation_read_counts": "fbcd75dd83bc0315554e15171f9efbdd61aaa6a9056e11c456d9f060a8994753",
            "_flatten_continuation_read_counts_with_keys": "235607b895b0ca71004a2593defe8c622651dddbc7752dc05f680d04366abd94",
            "_unflatten_continuation_read_counts": "d8ab2fbddebe11cd623ba288e31f4df7743413fd4523ab0f57500d89adaf6686",
            "count_current_feasibility": "92941e221abc63dd6bb1d5184d4cc116d0daa4cabe6558d9f391abae53e6763b",
            "merge_continuation_read_counts": "d2e76d43250311dc8f3e685eb9f114cdd1b4c41e70f75dc4814a148bf441a25d",
            "reduce_continuation_read_counts": "b98230c5b88b924155051e48482dffab55da2baf0df0a5d2e466d27d04c10ad1",
        },
    ),
    PANDAS_UTILS_SOURCE: (
        "1ae0e5295f4e5fa87ca88f9794c290146781cfda8838b4df264ea6504f79c2ad",
        {
            "initial_conditions_from_dataframe": "0ca125046ec331548d871ed8f8c7fa1b09e4b966ccfa7e3ecf0703412aac8fcf",
            "_role_codes_from_labels": "98290080f2adb24214512e81fdef58ea21da1828ab013110312d7459031d6aa3",
            "_write_pandas_array": "1b3ce1eba81b1e1ac90bfad4220dc419e847caa1863ef5c32493bc7e455fdf95",
            "convert_series_in_params": "a36ab39c00cf2305d01a1637c5beba66f5d2c35caa262fe19ed018ce24b97dd8",
            "_convert_param_value": "1ceafe93a6c3ae6d87eaf75cc6de5d81bb8833d07fd104addae49364355fd75f",
            "array_from_series": "6b795f49e8ac350553a36afe9c10b110836a3f0bef86a3c4888356c70f040bd0",
            "initial_conditions_from_dataframe_with_writer": "5783ce9e62b2008b7b97bd51f2cbb2817ffc4e135937cb4efb83d55a3f7729be",
            "convert_series_in_params_with_writer": "4fbbe86af4f9fe2287deb7fd6801b00fbad90ff1de01e7d109c53df8166bf0bb",
            "_convert_container": "c608d8ef6cfb43986bf3d22dcc128beebc2644bd259f55bf394b452a159b6cba",
            "_scatter_series": "aa76e3ddeed66e297d5db1720a9ef190522a5356dbcd04c5c34e43af4a1ee140",
        },
    ),
    LCM_TYPING_SOURCE: (
        "2da7badb02ee47b9519b28755800fa4d8a5d22ec6305fc5ab5d3d3471103ed3d",
        {
            "CanonicalArrayWriter.with_written": "dedd9c8f71dcba126393d7d1ff43f0d15e256c5a921ef8adec088fafd0493739",
        },
    ),
    DTYPES_SOURCE: (
        "3311a87648bc7ff6993e1c9152728c65998cd8c652dae421fbe014243f67cafb",
        {
            "canonical_float_dtype": "080e8d16ca87a4a6d651cf4a05dd1553007fa00c07f678d6914b534643024890",
            "safe_to_int_dtype": "af9441ea13e44d8623d84d07067d7adbf2c766c06feb464dd178f0f3629a770c",
            "safe_to_float_dtype": "a3a157f5c432c2964d9df606fd0cec3c98d17679681e9f351277ac3c4c189ecb",
            "safe_to_int_dtype_with_writer": "020a0ad9e2c8bac1d89761a2cd5fa78eb942f6d4761ec7e6e508826b8b6babea",
            "safe_to_float_dtype_with_writer": "7c9a71afa9430ea9e37220768a412a55ead3ae085eaed1dc51d72c6d6ca97377",
        },
    ),
    PARAMS_PROCESSING_SOURCE: (
        "f3f65e9c33e5e04e365f6624023344d165b678de181c33242744f14820b5568e",
        {
            "cast_params_to_canonical_dtypes": "dd71ed4228371fdad78e14e21a7fcd0fd6f7d8c901e969065cb4a9b15d8ef89d",
            "_cast_leaves_to_canonical_dtype": "d1da83fc716e20c1325e4ea50141e68e57fff752c3be34c29550c76fd19e6631",
        },
    ),
    SIMULATION_ENTRY_ALLOCATIONS_SOURCE: (
        "b0af6a8e66f8caa2791b52dc210c707152d0fd6a8baf9f8b5732fde6b6f8a49f",
        {
            "SimulationEntryAllocations.snapshot": "b8dec8511cc4f7e1602ada64078c009db835225f8fb836ed3036d8c16a8c7eb2",
            "SimulationEntryAllocations.with_stage": "7489add6a4db74d353b3983a509edd6f7885d311bb26305658c8c0c3aae5a387",
            "SimulationEntryAllocations.solve_input_roots": "b409272139ea2056d22acf368ca82d8eccca2ea993e0795723b2b6ea84e43c61",
            "_pad_initial_leaf": "79b541bbf4496d758ebd10e77ba950627c8d33fd32238d0621c259c448fab953",
            "SimulationEntryAllocations.process_grid_resolver": "dc0c7fbcea033dfd49fd0b3cf19a2fe63d5f5d91afdb48a30ccafcc56a31846d",
            "SimulationEntryAllocations.with_process_supports": "0243040edcd5032c3560d0ebcba19dbac3b3a9dffbb53a60cd25eab99b871197",
            "SimulationEntryAllocations.with_copied_leaf": "59f28cd42798d4b39ddf6ccd9809d9e5ba53d664bb4908489d187db4577899dc",
            "SimulationEntryAllocations.without_foreign_copies": "c855cfff0b22e39340993596b09f2fe367257386e1692c4d0165c3c60b6796d6",
            "SimulationEntryAllocations.with_written": "1eb1a6b8bdc128192ec10e51052924fe98f5eff13c0135567aa069d5b0473f16",
            "SimulationEntryAllocations.with_published": "a0bd0e50941155067e33c6c823165092216d85c1a578a0f5b270ad8e1e42882c",
            "SimulationEntryAllocations.with_padded": "c60874fc9c1d16d98ec10b6f0caccb2cb88fc32fbac9f2ea3e0a9d3ab0183ae8",
            "SimulationEntryAllocations.with_solution": "f6c4bbf0df3339f4c47a58f93b1d4e307505bb4fce981bd656c78b7d51854922",
            "SimulationEntryAllocations.with_solve_parameters": "11231f4fc329b6f0b84da3f83526944ad3a2d009140ee5e74f9c510a3d280df9",
            "SimulationEntryAllocations.with_query_solve_parameters": "e075b3e7be48b7b091f5a0d2e9319652741637b1182178a6f1d5aca5053a4c2d",
            "SimulationEntryAllocations.with_query_view": "38d310727b3e0e00d1cf923432f9741f8aeb8821eaba7c66ec653088b94e132b",
            "SimulationEntryAllocations.replaced": "c043ff000ee1485bc0eb63bacbeaa5def8265e8297c5f939e378663665f8c813",
        },
    ),
    INITIAL_CONDITIONS_SOURCE: (
        "bff72bdba177dd9b236104ace87c74e9f805972900c1590780a2f8d714a14711",
        {
            "validate_simulation_inputs": "8e269b36bbd07c46f331b9da7037aa328439582889d97388fcb7ee4b8b75b2c9",
            "_preflight_memory": "51abe31e93145a6309206947957d3fb73bd4c694e56700094e5b4f2f83721d3a",
            "_discrete_initial_specs": "02bb33952d49605b55ab7a2d018796ca20fb57b03a0e5c5af8a0f4b1e0c966ec",
            "_pack_initial_summary": "f8c31776b151609206516681163c36583332850b54ef3262aed4ae05fd9567bb",
            "_read_initial_cohorts": "6939fb23e1df84f2b98473f3e7c9f7252e601271bd965201fa9bc1c6cb15cff2",
            "validate_initial_conditions": "8532f3cb7f9ea7c0ae9e3485a66179ecffe172d918f0bec2391f2f540a4d5be6",
            "_collect_feasibility_errors": "ed78d5eee6f314625d865f9ef4d7eb8ea24f3223582df68e32a1c9ba015fca7f",
            "_regime_views_by_start_pool": "670bab70a84f045051f943f870c35e98005534ece7c649214b12ba7b392f63ac",
            "_constraints_read_age_specialized_functions": "eb560a729035ffa12cea5cdc372cd386f849ca4a8f604fd450f86ef33a1bbb88",
            "_check_regime_feasibility": "8cf41b82e86f1c0ed0b794e070baa3876e7fcb158cebb1d11d102988fb527848",
            "_regime_feasibility_mask": "94b66d0555cf5fb2d425ed0758f164603de187e5ccb0be49a3da6e45262f13e2",
            "_run_profiled_feasibility": "e06b2d5b32ee76e5908c4c8a96a9c2392f887c28d6ff58e97b5107cdbcf03f4d",
            "_batched_feasibility_check": "74befd75032f84fe0f25cb26277de186c43ea619d758b486e3bc2d6a1178816f",
            "_admitted_feasibility_check": "3cf96a0f984ef8a1f3de803a6c7198580b2207f1384b2c42b2706c36fa9d0152",
            "_admitted_constant_feasibility": "17e37712d1fdc5e1f581173fc30d4bb0898fd1252b5a70e7e6e589565af539bc",
            "_evaluate_constant_feasibility": "c55a9e1feff3c34e4adf40ea33f9f5a20ad4577e8d6ffe4ead565e02f9f5e907",
            "_admits_any_action": "ade0bdeadc3f778f42b595861e55f74e9b96a74871bc796f8c72a6b011fd0a7d",
            "_per_constraint_feasibility": "03d17722ea2dd9aa941dab8fbfbb1a354fc5d7475887d8f2f5cdab46ab54ea2f",
            "_initial_physical_joint_states": "2d8b2d713d7690c7891124018467b93bd8845c6b38178680a015c064e76f8590",
            "_replace_joint_coordinates": "04aac33594cb7b105958e57e0fdad6e62eafa3b209d7eba19f3fa98ea778ba86",
            "_format_infeasibility_message": "2236ae710ebed3f03db1c64f2637d799cbdd839b3a7cf3a8899d5aada02da871",
            "_gather_feasibility_inputs": "056c4543eff9ee3d5b51dfb899c0fa1b8592f5ce2ccb5af24c8e3ce6e2de3e11",
            "_agent_feasibility_flag": "2f1a77d269fcda11790b55ed176c92747a883548e789f8f77abf806a20364582",
            "_constant_feasibility_flag": "01ebb7f6a04682121c33974ea7cbeef1288d3889904b3b2c2dda1fe1ab8d6f31",
            "canonicalize_initial_conditions": "591db9e9d1990abd553f6e4a92d31af290263ec8e8775cccdfdc47ba13d1bd6d",
            "_admitted_continuous_carrier": "4c006a136ab5ef1babd7251dcfd3ff8c8121b76d37ebf16f050743dd85044131",
            "_CarrierWriter.with_written": "f210b3f9e8e77fbcf93166f6177ed89f896391dffba296680371fe92c6f3949c",
            "_build_admitted_initial_states": "95861591880c84479c2e7ad4ef56ff7083e098eecf16f27990da416ce3f7a961",
            "_cast_carrier": "32c3b77f6018ea7367f1154bb307bcdfc5ef03dc0a8554a9e86cb1c0c3c31a8d",
            "_fill_carrier": "a73e576c161908dd4d852abed155fc04fa57f9597fe3c8eb5810ea86e705515a",
            "_initial_own_member": "a9d36a68403c49e10f567f4ee3ff0659aefe0d601e1be86eba3a16d32ff3bb96",
            "build_initial_states": "3de4cefbe58073b8de000bd62720deb7b86288cea64f17464e32c37d152d2968",
            "trim_pad_from_raw_results": "7246f2b5b47a938aef739e5c5b2f80aec651474b696329877592b543996cb589",
            "_build_flat_action_grid": "905806adf626c30ad3095f7b7c68a89f2815bdf839b43eae5e186b9c8865b27a",
            "_is_any_action_feasible": "18004808d90fbec5e19167d9377d6db51e73606293a953c6d8b15bd082cda259",
            "_is_feasible_without_actions": "764443416452bf9038762003cf87c7e9ec2a7512f00e9724979118470a25e46c",
            "_validate_initial_bound_status": "975f35ee2d5306fe9e2fd1bada7bdbf0374d0242c0e50d51ab31c7bf83fbae2e",
        },
    ),
    SIMULATION_TASTE_STREAM_SOURCE: (
        "130eda52042afac62065a4e7809894851a674c803cbc3e6934a6dcb9db1636bb",
        {
            "create_taste_shock_key": "81208f6c77fdcfb5e83e599e214dcdcc518d90b5b29c67e4fc52d75ec9031677",
            "prepare_decision_taste_keys": "6a514d77ceabeed286691fe302621c92cc7a5eb934878c3f5d6f4b6171ecea3d",
            "generate_taste_shock_keys": "aa550979b21825edffc677c35b27515a50cb1bdccfd848d73e05cf59d181b344",
            "build_taste_stream_addresses": "91a202379c11ab34487e04a337acc6b3d2f4b250cef71c2d9ce1f3170c7acaeb",
            "draw_taste_shock_keys": "49fa5d2b21f59c7a1299e366ec05958aab76a0235c8f03cd596f82169a60ff70",
        },
    ),
    COMPILER_INPUTS_SOURCE: (
        "48c3eacd387b622bf0c4f69009b2d7e86bc10bf2ca454de8b3ff297130007723",
        {
            "compiler_input_paths": "f75733180aa9f0b46be38c7f65fb2445dfd6945c1eccdfdd041ac5a207923cb5",
            "_is_none": "eefd2d5c4c6cbcc7e29eb636c24e1c39d566e4029ee7f446ab7885c189b3da4e",
        },
    ),
    SIMULATION_MEMBERSHIP_SOURCE: (
        "47dd41cc3f8f12c921c9e08eaa862f32c9d1f5245ba523a3a5fffae0b14240ec",
        {
            "initialize_agent_membership": "8bbe30609f876658d6cd52d5c811e7a91e4a994d91a70171d69121bb0a1a3b43",
            "activate_agent_membership": "c8a597c4234d12292fcc32364ef5a346f1b6b30e0ccda1a222219d6a2580b570",
            "_empty_agent_membership": "71b543b782e86fec8673a510c3a0030ac99eb7461b12ae26e3c8e615179a8ca6",
            "_activate_agent_membership": "8f09f339f1f7813e5c28fc5fde224c9fa0a71df3fd9b73cd25f7d26fee4b9d76",
        },
    ),
    FOOTPRINT_SOURCE: (
        "d0480289849616508b6f965422997c83a845222a8546cfdfa0a9d31cab904221",
        {
            "ArtifactFootprint.__post_init__": "4b9ba399d5a4f844af064c5307df1032f8da93679d806fabbc5912a3b4ef7caa",
            "ScheduledUnit.__post_init__": "eceb9d31cf4d48367075d8b56762a2e233378b82e30fe3438b7d9e6b419ad593",
            "ResidentInventory.resident_bytes": "92af66a650c22d15064f9f3495b6917674dab5537a2230f123047cc0eb3c5c8f",
            "concrete_device_bytes": "97ea974677294c7a964288ae2688f60d97f7177c4be03d7f4475ada31d1357d6",
            "plan_resident_inventory": "fd39227a9ce762e3d970e01cfc5c4930fdc907e55ce90f2ed5a30f7020bb8cb9",
            "per_device_footprint": "8e5f7036fcaacf9e9ae883667e2ab5d4cdd63a7b52a270e796a8a1157e104514",
            "layout_footprint": "0a48fa6d962520dde79ac957a1ff72f5de1d016687fbe6a51dabcae8fe3f07cf",
            "sharding_device_ids": "ec1cfac9b0e6ee37149cc42bdb294ce6973327e31e693ce0b68537eef6f15cdd",
            "_walk_wave": "19149a28978092baa531ea8ecfb6c18f9bb34988224f674994079fc913798f47",
            "_walk_period_folds": "b2bf97e8ed7f469e7950a6ba1ca9d72e329583f64a72f9ee09fd676375c19fec",
            "_register_outputs": "96a3a20374e307f724d42d8afefe3d1f04236a62b5ba1092c2be543cdb9be53a",
            "_resident_inventory": "1f7f418657b215af8ecf77723a1f6ac42ecb03913d0aa9a7f9074ef0c8502b11",
            "_device_bytes": "458d417fd5cfefca9af929a10857c0403fd2f9937244f13b3c6d364bb1729e3e",
            "_group_bytes": "ba82bad866ae492c014fd2667d64b13f7a3ffd3b38b4827052ef1eaad8c079d4",
            "_group_is_present": "17db9b329b8b6621c06b25e6ca08eda8c1bad824bb28767d85e52bd426a1bc35",
            "_group_is_consumed": "b2329b134fa293abd0cd5ac56fa3b69b23e8aebe87b71674497f89eb4abb6d94",
            "_release_after_dispatch": "1881c05e146c04d591469385ccaf8b6d9da685f54cbc7f3e48c8de9a3d758c9c",
            "_fail_if_footprint_is_unplanned": "414e81b7bb72614ffc8d26060fc8f65782a46cd425f8261653cf38606796c39a",
            "_fail_if_period_disagrees": "4ecdcf4efd72cfe08a701326a2a3b192406ef7ec11e7f514b20d839df33acb26",
            "_fail_if_negative": "352ac5e52e96ee480cfd4a95911715bd25d6d5d9a2e8e794e3f689db8da1adc2",
            "_fail_if_not_a_device_set": "c99a84587b6c9c20504cf54a8c324e2004af7fa38247ba39d49cc9bb5b359967",
        },
    ),
    SIMULATION_OPERANDS_SOURCE: (
        "74ac9d10f6d81ef6293831b09da688676961c442899c1799f42ead05aa06ab86",
        {
            "AgentArgumentNames.agent_arg_names": "3ba5b2dcaec62dbfd3c84d55e34d5eceac739cccc20a0c1a5409dae565909018",
            "place_simulation_arguments": "fc49d833679d34ff0d312e5ef6f662dab072c2cbd478ac5f9a7a604e720fa286",
            "placed_array": "2d12eef0c49cc7a2f9323eeb53ff2a5ded01ef07d9eb3417acbc4572ef2287e3",
            "placed_concrete_arguments": "f1615c13dbc4bca98da98126e32b6f503bf07be7edabdf73fcc716188f370e5a",
            "placed_flat_regime_params": "015b849fb07b88461ecb6800a78d64ada15ed3bd07111ead6eccb75b0ddd9035",
            "placed_flat_params": "879b6129d12810ea2cfcbf988da345d87cdb081b6a3f6ea53a6c84922134fff0",
            "_placed_concrete": "37467b7a490653779731b3b51c8dc5cbce7070a8cf634364910b89ebce5d041d",
            "_is_concrete": "bbc042f6fabfbb25167e6a19f895d91601006a87e157e08e72585cfb746f06f8",
            "_is_flat_regime_params": "d546a5e49c3397c8c8c1ca597c7239b8bf32bff461faad47d9e4011604ef3cbf",
            "_is_flat_params": "04bbe78d931d4718f98d22cbba376161984ee0b6aa2bc6bbda0b545acc4e1e82",
            "_require_operand_headroom": "78014cda42b8634b4b16e8592eec5b58eb6e1b35202bcc7248630f0c9e63b956",
            "agent_operand_sharding": "652b534ccc570b96d547e0854268ab5bf2dab0c90f0da501259d074e44298b61",
            "_required_operand_bytes": "df2e42cf44d00c573cbdbee1656241660ea21f1d55869207c8d0cdc320b854b3",
            "_operand_leaves": "671e998dda6664f324d4b60f952e86724536fd36d5459f800c36803fd5a0fc15",
            "_paths_below": "7bc1440cda542a6a44649090e8a9f7aa478ff5a5fcec6d6310183af6904feb81",
            "_place_operand_tree": "1abec8c99888db70464c9009127f73d570a3b9390082988288476dd04378ada0",
            "_place_dataclass_field": "e5de153a8ff1d485f0e97aebd1c3a9268a08e947e2e466315a1754d3067ec8b6",
            "_is_payload_arrays": "6c3d5524e5d9b7aac03bd72619a50bc6f04adfec365cc5b6a3b3245b2b9795b2",
            "_place_operand_leaf": "e53a428037b94c299c3d47011f64f8cabb7d2d2e30707a1f6934752d9eab3af0",
            "_is_placed_tree": "55e7c6bf8c9a56f9ba3b4856e41b029c77f606b5971b00169a6e2d8d28962959",
            "_place_dataclass": "98529e88435cd3799b6a1ca7d442c8729518cb62924903d2068a11d5fc51b5c4",
            "_is_array": "32d702eede2d2e4a2f055f1fc72fd38bee4ebc9201340d1321cdc7c493347efd",
            "_is_scalar": "545345272792864b7625bc3af19144774e6483e22bc89fac92fd1cab2c02fd54",
            "_is_kept_leaf": "27c643aecc8d3e0b02a71a065dca7decfc177a29846ac4cc9b399bf4fc851a40",
            "_is_field_metadata": "2347d14a28f31b71e5d13a88fed110654cbb1ca52285d68f5057560a7b1daf21",
            "_unplaceable": "87cf0e8d8d475e70b2e4eb9075aace21520e5c2fab1a9834c86caecfee6d58e2",
        },
    ),
    SIMULATION_HOST_SOURCE: (
        "d52dc7bac09558ecaa71635a73a35bc8831ee05577c58c4e1ea034ea78c46186",
        {
            "ProfiledSimulationOperations.dispatch": "db6ff837b6c62df97e7d9b628d53e080f0e8c895bd739390da2fb94111ff9c9c",
            "ProfiledSimulationOperations.compile_candidate": "3265831d0609e3fe7a85a969a46e89652add65343c51ce5f867b46be7ae34b9d",
            "ProfiledSimulationOperations.lower_abstract": "e3e1cdc99753bc7d94a686428c5f8a4fb338018dcf9d00d1be451887520d450f",
            "ProfiledSimulationOperations._publish": "68a0f48ee95849adec530108af2ded8575aa1b5324a0bbf33571b585defd2fd8",
            "_abstract_operation": "c0a47c97e3930a392f757313fb924c4d649148915ad79c9155752b5a6a410e53",
            "_lower_operation": "e117a610cd3afe398e50c604ee08b7b2a3cb489e37dea9a745b1de41929d19b1",
            "_OperationCompiler.__call__": "e16c5e0c592ac3ece65086d7448a1b8ff13cb8593e20d9ad67c720d281a9bb59",
            "_abstract_operand": "a4290311be6ca87e12187372db5634d89e973c8ef5c6e691a777a447ac864f8d",
            "_static_identity": "78b6694d25308c8aeb1c7ebc206d1b3cf1db6f8f86fc9f825dabefebe47ac5a4",
            "_operation_memory": "bc6ab12980365b3284e7bba44947612830e7d39547959c6d758381263a86e8a7",
            "_ProfiledOperation.peak_bytes": "de480d80f13fc3e60ed9b12ef347abf5766a37f92164243e78b1efce2ba3a4f3",
            "_ProfiledOperation.reservation_bytes": "8b237597116a97954350e760d49d62c923975c557ca3a8518a0c79c648fa21c5",
            "ProfiledSimulationOperations.prepare_abstract": "e28b782ca36d10c1a0302ba9df272182dde1576c034c24d04237ba6b967866b6",
            "_abstract_operation_tree": "fb3601c0d4489d0cab65d18ec21dbfc3be26d713efb98f3f05910cc352a12d2d",
            "_operation_key": "015ed12dfc59f6dda63ea352a4be997c801e25f4191956fe04d81e5df07f7e11",
            "_validated_static_arguments": "bc347471a1dad11f3d6b2dcfbd1c047c5589abde52fe03a5a5dec98db26a2b1f",
            "_validated_operation_function": "eeaad17e9525c86bb384b4a189d40682de2e9185366ac532eed24c362722de4a",
            "ProfiledSimulationOperations.built": "0fd6e015b689ad7b65f0247b6103907a987e38f05a218d2ad6ce2fab3481aefb",
            "_bound_identity": "c90b9ac7ad8a8965902eae29ae28cba329b14ac627654597f11fbbeacfbf70a1",
        },
    ),
    SIMULATION_MEMORY_SOURCE: (
        "ae60d6344c301dd44cc51de8f5dd303bb0c65b36bbeeb8851826a6ddfe6a618d",
        {
            "SimulationMemory.with_inputs": "c69d961b7af45ed3ffb77de8351c2f4a039d903db17b7f11db21f508a6d28bd0",
            "SimulationMemory.with_reads": "8aaa2b72091b2019fa882a1d63680850a7711e57f42f17ea75dfc22ddb044ba7",
            "SimulationMemory.snapshot": "783ea3fa5fa1bb1619998b948954d24e6a18b76cb04576e162dfec7a0d28bcc2",
            "SimulationMemory.budget_snapshot": "5319da52bbbb23d0f8374a3b0c9bd2e72c6da3bc70c02af598f6e0d768fbbb81",
            "SimulationMemory.with_chunk_inputs": "b72c33a7b218f1841f9236cfec79e56e044d9b0e29b43d97652710b391ed82d3",
            "SimulationMemory.with_published": "3be89d1cbefbab8c48e910af25ed22d30c260320c12937a80deb852713676d2a",
            "SimulationMemory.with_outputs": "cabb2b9387433380cefbbd978a0512e1484441c97755cb6b7d9b18682f670c38",
            "SimulationMemory.with_derived": "f2e81233a420dba02f13125363313d6d4851f9d6a466644beae339d3f217ea38",
            "SimulationMemory.with_held": "f82c1b50a7036f2b8d9b7a353080049627c2b683b503ba48d438fa70a99752f7",
            "SimulationMemory.before_transfer": "952e4df52ba2d0779b4389faed461999a71cfb8ee3556945035e5a1bd144f289",
            "SimulationMemory.check_resident": "e19a7d619a523f6f87b7f426a27d984e057f1606fd88f41edf3e2fedc0a850de",
            "SimulationMemory.run": "00a2856e6f4f17eebb17031d91ba749295b641ea576e1a58326377041bd80afd",
            "SimulationMemory.with_unit_closed": "64ba0d6cfff5f454ca5d1028d2e25e03755b77abc288a4a3892b100a18e4d85f",
            "run_simulation_operation": "417ff3910752b2e0ba091db91848b6987d6a425428d3f3ed5b6d1a35696c5160",
            "execute_unit_program": "6558ef74ce8cd163f97a9e8d1ff4d71e3e138b02d9aa09ae705681516ea177f1",
            "SimulationMemory.with_unit_inputs": "5a2a4d283cb7f5bc986173597c423836d2da91b900f4017338dcc337f42cb921",
            "SimulationMemory.with_parked": "de3b135149830edc3f28688c16e9c3b07ece74f1440993da4add97d81768e859",
            "run_simulation_producer": "2156537e99552dea5c3aa76f34001a09c3a63295e54f9523ad5e8c4ae07f28bd",
            "SimulationMemory.open": "60ddc44be00a1eda5c0bf1f592e25fc6345a9e82410bd7c85675540a636a4c6a",
        },
    ),
    SIMULATION_PERIOD_INPUTS_SOURCE: (
        "41a36c21d6824494874279c7799ba529cf223920623943962aebf32865e0236d",
        {
            "decision_reads": "5280f7f3d11be08dc311ba587bbb66bcbf959285facd35516abdb832eccafb7d",
            "unit_value_reads": "130f66a7a1c52fc2c6f1d03adea9d94cb3cf962102b8b72d3eb96008ab66de23",
            "gate_reads": "61db7a21442f237a5907a0484ecdad6e767457232fb96abf06e23399db6b7cf8",
            "acquire_gate_inputs": "165fc1c9a11442391e2ab9b5a43832a2c4dab80bfe769410e6162161ae42f7ab",
            "acquire_decision_inputs": "8ab3408f06d22a21aab980c94ed563251266a8600bcaf541d9e47946f8147fa2",
        },
    ),
    SIMULATION_REPLAY_INPUTS_SOURCE: (
        "4b7ac963a1987af6f89d4a3a86333af787b76619e4ffe40fd84a51a8c85f0f44",
        {
            "replay_payload_reads": "90966f2ee1d5dcab5deda66daa6926281a33a600fc54c50bc83ace08f04dd7bd",
            "place_replay_payload": "82da81b57f75f089edb2c39665599d7b087d9ac06a07f121bd01d6d7f0408305",
            "_payload_read": "4b6d77c872396712ef2db4661862b17dc82c5078b6390a2544a0658573555a5b",
            "_consumer_step": "edd169987cc8676daaed65975a4be13a9323a2fbd55412c5230a5a05e1e898d8",
            "PreparedReplayReader.reads": "c0f948e7b821400ab8e3ba7d1c09872cd84794ae18473a3b724362bc7d8fbec1",
            "PreparedReplayReader.build": "329f1258329d326b13bc09618f76cbe62b995e7a32ec8dbda646c20c82d08cc8",
        },
    ),
    SIMULATION_VALUE_READS_SOURCE: (
        "4128f1394944f713cb4bef5fe593377ec5fbd9ab85d8b28a7a9a00ed16a405a6",
        {
            "BeforeValueTransfer.__call__": "1f32ea39f69c0f18d0168fa2a5143d2056ec58ebfef9a919fc17a82932dae09e",
            "PeriodSimulationReads.with_input": "518ff9d08f54898f4d30eaee9341ec1b562b97ea225b8b94c15257a365595ba8",
            "PeriodSimulationReads.open": "874d182fe10b81bf71dc2c92577a5482c5c2e236b346f58d123f46b582bb3ed1",
            "PeriodSimulationReads.read": "fb80caa37efa1ffec682972364f86c2e173d59b51433524e2d3275da9fb158c8",
            "PeriodSimulationReads.commit": "10b141f0ab074f5d6de54e56b8e4485b17686afc00aaa87a59578533ba639ba1",
            "PeriodSimulationReads.live_values": "7d93d70da4d25dd41b2ed64bd1676107352405865812baf1c43fa94f3f4891c3",
            "PeriodSimulationReads.finish": "6484b8cd5da94ace1498631802b2ff4b7383ad077ce76777a0127977fe3fd617",
            "PeriodSimulationReads._read_host": "8f080fd50ff2afee8fb98e357f76e95d3f1ed16b47c88507d3d20c013f173cb7",
            "PeriodSimulationReads._check_open_unit": "8a288413461feae2196e8a76aff526529dad71689e71df4eee2fd832494724df",
            "_host_replay_sharding": "2ed03fcf3f8c4a6aa7ce8fa3474c7b2783ab7437209cff4bc14efc9d86677174",
        },
    ),
    SIMULATION_VALUE_PLACEMENT_SOURCE: (
        "564dab199a3c7366a5f5c1df41ca665fa12016c092b20a28846c1ff6cbe1b05e",
        {
            "simulation_value_sharding": "82ebf9a609242515351f2594df937b0f7a38a51fe1eb03b30a554c05bd48fd14",
        },
    ),
    SIMULATION_CHUNK_INPUTS_SOURCE: (
        "a43a2ce43b5f8a1b17991b7d21c59a22babf323117726b2f9afc26034e98a996",
        {
            "prepare_simulation_chunk_inputs": "88ab7ebe99e4406bd087b85a6137a52e568d13da4b022ecbfccf92ee4dc06941",
            "SimulationCallInputs.array_roots": "1d1b1da6cc00a5575db58cd88ee271376a3e4eddd02d7ad7726ca6949d4d0bb2",
            "prepare_simulation_call_inputs": "e69dc1f532c0c94bfeef59a2cace48190567b8944198e42731fbbd3e0a15323e",
        },
    ),
    SIMULATION_ENTRY_INPUTS_SOURCE: (
        "f076637bae92ff0528bbe3003137df3982d11a5ba039cf345c3d3a4b5933da80",
        {
            "SimulationEntryInputs.footprint": "726477367494561d01bdf893a66cefa46ec418e59d005a209ef3e714f2b36fd2",
            "capture_simulation_entry_inputs": "d77e9f4fdd254c378bef186951f52f533171ea0922b07d53bb81c963997f675d",
            "_caller_arrays": "9de2673c9fec7d9f608d246a46bb4e8ac31f49480026f5b8b675239840f2b06b",
        },
    ),
    SIMULATION_RESIDENCY_SOURCE: (
        "a698df556e4aabf63fefb35b6f4f21f062f1a988d0194c3ecd394330254ff794",
        {
            "OwnerLedger.with_bound": "66086521494ae27f6212f7c84395fc52d86616fdd87e274a3d83cfd12c7a9001",
            "OwnerLedger.with_measured": "29fcffbf25ad05d4598c0c1d68e70393e6943fea707ff266b31fe2bf45bd43d1",
            "OwnerLedger.without_prefix": "921d30dc323e8e226b6c4a60eb59ec5bf4a00847e88f125d25182f8a56afd934",
            "OwnerLedger.open": "8d1efd1d947045bc3d15aea90186c8099cb890d9fa0f4ca653e55329fc76c16f",
            "OwnerLedger.union": "27ef52175c06bcecc58eb04719ccb18381a9b877692dbfc4dd1543c9e8f45f94",
            "OwnerLedger._changed": "4d19b8440e163906a38a6d9ec1e50daa370f9b3c45f6b6f4e7984a0ee4ae173e",
            "DeviceBufferFootprint.__post_init__": "cee1a41106b3a14a6cfdff8ef73810ab56d53c75fd0769bf282d689847b4525c",
            "measure_buffer_footprint": "cdb8e0ac476630937e47f54fefe86f0a63324b8a098ee68717abfa5ab238cb56",
            "union_buffer_footprints": "6fa7def9e3dd9c1b8269e610d40a510ca8748d3f6c12a2e9264f78fcdd220fc3",
            "resolve_budget_devices": "6c049740f354883f97411ec0931378ee87fdc11704f34a53cb88eedef5b2e3ec",
            "resident_bytes_by_device": "1099ec5f0c7d23fec9f3f351c30d089ad3e8d66e398b9b62003536cffd62cd07",
            "require_transfer_headroom": "990b4f4f0feda569a0792e46df3384bdcd6f2ab4916f4ceb760900b458d18e9d",
            "_merge_spans": "c9eaddbf8665435d091ac361ae6f42df2c3eb0a7b3297481b2d9ce4fc7e0ba39",
            "_uncovered_bytes": "6de5d5488b0e6360cf7b153f82e8ac106deaf4ba7ffac4263413d430df273d66",
        },
    ),
    SIMULATION_GATED_ROUTING_SOURCE: (
        "aa661bdea1f2d8d94bc19d020a3a92ea9e5aea80f70b727e3ae125fc76511435",
        {
            "simulation_gate_fold": "bc279c0e2e998c7ab6d049193ee26f3493432fca2f828041e35b3f36e9d25263",
            "gated_route_delta": "f06f236adc90ca109739c4a65ed3ab5e5a157fb4657641900034e90087075650",
            "_is_gated_route_delta": "96819f87109ce8509a9bd91d2b25c922ad8e0c4e469648130389943eed3d8c44",
            "simulation_gate_route": "5271d40afa26f219b8c3f15ec5d1d03e8d0cd82cf19c5ad72e415c746b8c7b55",
            "gated_route_candidates": "665f6bd6116d0e102ad8356bf522e62dc68f23f8a3191f238407cc8e36ab75c9",
            "simulation_gate_route_delta": "9771ecdae60d9d04e0c968d1c2e07db0122431faea969b93f67923616f3690b5",
            "commit_gated_route_delta": "26422f036abed10eba52928d1cebdc0450f1e373544c6ab2d3d12dd2915dde73",
            "substitute_gated_edge_continuations": "d707cfe383557339d8de3ed7ffbefaf7cd19d8342ac5de25d78db747ba789a2b",
            "route_gated_edges": "135fd60be78422b6ba5690b3b3f54d0a9207578fc718d47e7a2b838010c5b87c",
            "_per_row_leg_outcomes": "8d9dec49603b0aa36873020213e58d3b466f03d21ca22ec4fc3cabf223cfe823",
            "bind_provenance_params": "fe0b57f357a713b23d0222ed5fb4c7f1a1c88516c18045b9fa9073483baafe95",
            "_call_vmapped_with_accepted_kwargs": "5dc4b43eb0e7ebc931ad050cdf7a0b4397087e86a11cc4f78687106c58dfca1e",
            "split_population_call_args": "4280eafd2f4c6e1f7acfa85011574d7d441a80ab7c3d360b2cd3ff9a35b5dfca",
            "_role_code": "1a06e8c0ff6a1b094bb7398d4343cc90f52fd3a2de70f5197c96a9234bb6f0cf",
            "population_call": "55930ad8042975186e0c16b14f65399aae6857b7a15489479756679c9ad6fcb3",
            "_build_population_call": "7c8e5147021bb1eeda0e6d01f9dc10912c2d1fae417f5935ac3aaefd622f7849",
            "_map_agent_tiles": "d00c617f4657299ce1a743a077841d14341b9782b7ebb2c3638f8e29ad296255",
            "_call_one_agent_with_shared": "b4f4912f08e2a50515745ec290b28d129f6150561f609826bcaba8eb459d5e85",
            "_call_one_agent": "63d6774cf808626d711eea6c8f7c999f1c05211a635a5cb6484f7d8bbdb552f1",
        },
    ),
    VALUE_TOPOLOGY_SOURCE: (
        "8fd8cbea7e02dce073e6259c1f5593cef71a94ad55aa8d314ea90bafa5018a49",
        {
            "expected_V_rank": "7944916abf7c4b89b63a34d9aaac4fdf65c646c965e25aa97d1d515511903cb0",
            "placed_V_sharding": "bf2c28418678d833fae79f1120e88813990becc8a7546f3c026437f22ee71657",
            "_get_regime_V_shapes_and_shardings": "193a3793771d87fb83c443ae7c40778e8bc85d51befaa89d84b2d0ecf0c4d365",
            "_build_V_arr_template": "3993fddabfb684c28fe8cd206cf9bfe4e15ba3405f4b2eb6770fdc066707a4a7",
        },
    ),
    RETAINED_BUFFERS_SOURCE: (
        "c3be9b8450493ab9749ceb2f038cf489431ff6660c69cedb78b8d72816d7f735",
        {
            "retained_solution_buffers": "53ec264a3a42b986705068b3d0958b27e638a291e071356eba9dfc471e5aa82e",
            "_collect": "9a6a1caabc6bd55221a019112cd5191216df119cabe6f9108fbe0826fcfb9af0",
            "_children": "ec62f119deb445ea2b7f0c16de291b56a3d1bf676ce3cf884426c66716a2aacd",
            "_lazy_children": "aadfb9fdb882e89228b5796cdcf23aa46351e97d187798567eb76e498afcefd1",
            "_authority_children": "b2583fbc85a8e681084c910e21e1d822529cdf42d20856afd5d3cd01c0c9aa96",
            "_reader_children": "a7841b47c190d248386bd38ab1324f41db7bbd6e8c6a9aea965fdee2b034b149",
            "_unsupported": "eb9f21d42e55b8138ab66c9dba327d786cc422aac6247d36abfbce598b01e9ec",
        },
    ),
    SCHEDULER_SOURCE: (
        "fb2ed9ae9fcb9d1502eb820aa8e94637adb72a7f3e8b7720026cfeaccd180360",
        {
            "buffer_identity": "90bb8175e5fe03afbceac5896a2ce6fceffc03d62dd81e6468261abb284e8ad7",
            "shard_identities": "932b58805a90c3a98d0e4df548de4cf1b7425386148102d893a578b0dad44d70",
            "_buffer_pointer_once_ready": "12190c238a5b339cc2ec0b15a5ef6bbcedf39b1cc93a4a9ccccc0ada9670b11d",
            "shares_a_buffer": "9bfd899d2e20123f7bb2254cacbacdc1a50dcda2ec3b9fecda1bf9018ba77039",
            "BufferRegistry.with_holder": "4cfeeb53c79ff9152670d6725cbf17e1d9c268bdcf3fe106d52ee66c3d5a37c7",
            "BufferRegistry.with_not_produced": "0b80db9e112cba68f60bc2b87ba0bbd17bba46f92e7c57f06cd302c460968d3f",
            "BufferRegistry.with_passed_through": "c3ca804a56fa31200bda7132e434785135786b247b8a5c89f714e73c8ba7472d",
            "BufferRegistry.is_not_produced": "b06307203cfda56f09308fd7f79b481a87552a1b620a19f88e087c4abd12ff1f",
            "BufferRegistry.with_registered": "a938cb48e9c3dcb1f2dfb72888f940eeb7cf477a184fa08bff4e40ec6f6b2873",
            "BufferRegistry.artifacts_sharing": "d8c543eb886e8af30f545b09c35a05197537df14749a30408789d8f3509541ad",
            "BufferRegistry.without_buffer": "96226a295a48e423aa4d91a53bee97db24182d28951515365b532384b8774563",
            "BufferRegistry.without_identity": "ccfcd15637f065714893fbc71220f0ae515a55e6e14cc18a803995dad894cbd9",
            "_declared_with": "69720dfa81bf5d57cf64b57ecf49b370f8709caf284c31c3069c5eb16a3492dc",
            "_live_keys": "0a698e6a6f91ae96b247c1bbec401cdfa8ca82fc8d6001f4c2263aef014a9f66",
            "release_closed_artifacts": "3d5aaca0ac1857e48035fd94c2187cae7c666a73f76d61ca04b5f96f920cc2cb",
            "_one_delete_per_shared_buffer": "32e248ce67856e8448293d453598e58ed1a7e0e2b5e5af7a4eb76a7918d45b3b",
            "plan_period_waves": "905bcf175e6272d7c5d20e3781fd05ac256dd8beddb68f85cd67e715c4c08d8d",
            "replace_leaf_by_identity": "d10a40b7dba49c156dbea2aaf6ce5be1ba5ef24eff7d06ec1ed3a68f0b4778dc",
            "PeriodTransferCache.get": "127a73a27c6624a1bc2a1e1b3438694a6a700c62174c29db0010ef775be17835",
            "PeriodTransferCache.with_copy": "76a4e54e3bf73178d3b61b22e57ed008f27f229dba40c7ba1aac99bc24fc949a",
            "PeriodTransferCache.registered_into": "d5b5d44024833118b03ba592afdc68bb7dffdfa2406a334aea9700ef6b2a4ca9",
            "PeriodTransferCache.with_committed_consumer": "b79b6344cf83d4792187ca125d1577a30b4ca20d1faec1a3776916e8aa243dd2",
            "PeriodTransferCache.__len__": "7b76a8f827cf2045ed9101c600f709b8a93f099cfb4b056cc4bc887713c0fe8b",
            "_with_declaring_array": "4941b1e2c1bb080f34bdd478219a34375afb8194c21dbd5f9ab6e04667ba5eaa",
            "_live_declaring_arrays": "fac3115d93739cb0fa394a0075ec64157f9dfde0b8a19ca6cee2930f7b449fcc",
        },
    ),
    LIVENESS_SOURCE: (
        "e055a873b1162ecc47b2da23ebd2eb3c3ced6b5f1170fbe7a74af375b23301a2",
        {
            "PlannedInputLiveness.declared": "31ae021dfc4fd075b23e5bb79c60d1b26945d94ee31529cd695a61b5c16f247d",
            "PlannedInputLiveness.accesses_of": "e16a2d06d4d13a366b96b0dec41b81fc442c5083ab5fb3af292cef39fa2babf3",
            "PlannedInputLiveness.is_known": "cf5a09cf6b7fe8f6a36f510f97826f1c2980bad0567623166ecf932b9e25f724",
            "PlannedInputLiveness.is_retained": "181545671c1e51764fefd09fb386191028fa5e6f3111cb3a867b303441fcf141",
            "PlannedInputLiveness.is_pinned": "404eec99d79d47c989ff7ae6c5e522f2384f07eb8017f097a4d4fb74ec5905d4",
            "PlannedInputLiveness.alias_group": "0594fc7dcdefb9dfea57148c727caa54f8f826f5c0d1aefe6d6e9923352eca4b",
            "PlannedInputLiveness.is_release_eligible": "83676e6135b7785bb84a96e0739bb96f9a0d632cdcc39fe77044c002b43272d8",
            "PlannedInputLiveness.has_sole_remaining_consumer": "9923c8efdfa602659e03eb82e9310c4e54e6c0bb6b74c548ae9a29041a75cf39",
            "PlannedInputLiveness.with_committed": "d1ebf8f8b36e8ed4e9d437cbe4dd349bc9b99155d79c912845317b2035818531",
            "PlannedInputLiveness.assert_solve_complete": "ff03e4f32ed818e6b6301e8593c7b71c671fe484b6d2cb412140cb897ffb6913",
            "PlannedInputLiveness._require_known": "9ec9e881a4f62883c9f8adc18450596bb5c109888bc688f7cf50b2706d6d3b00",
            "_snapshot_unique_hashable": "b7af28c67f567576197484d43631af46e3cbde0c8de4dbc5d26d8ee6ebc5a214",
            "_require_hashable": "f8cb415b377607584590b99faa9b38d697d1c52a74a282a2a5ad6c628222f529",
        },
    ),
    CONTINUATION_READS_SOURCE: (
        "c29262c013e8831395805aeaa2c2c90475b039269645528074a8c1765438813f",
        {
            "continuation_leaf_reads": "d35a2df9935ffee106b3231bafea66201693a43c26aa520ea570f8c01e5f1a56",
            "published_continuation_template": "5140b20125ff5a7bc52f398cc246f1db1351b8884a8df28cd42bab33d20bd06a",
            "published_continuation_templates": "ad379f18b9d79dacffa96492f4676c08af573f6f36372e7d36ee9268f6a4c2cc",
            "rekeyed_value_reads": "514df45278f3da9f384b2fb8eebd1c98419d4a3689eec11222e687f98dcfb945",
            "with_continuation_leaf_reads": "5a131f50cdbd74a82a62d12eb9502ebbe7accc4cd06608d7056b58328b02ed4f",
        },
    ),
    WORKSPACE_PLANNING_SOURCE: (
        "68850b60f1b50edb2ff8922704fc512eb6efbe0f77b8d4030499a4fcb0d1afef",
        {
            "workspace_width_candidates": "25e95cd24f91e89c9ecdebea74864994dd2145806aeb50946357cb76d2046fab",
            "plan_workspace": "c8c6bae53ab7405104ae9e0ef76e0f3638ec8811254e8b2ce4f0a459c4d2ab41",
            "plan_axis_free_workspace": "4e9b0c4ae19a0664fa1a3df4449f5eaf7fbdcc9060e6697044e22e1370e7c081",
            "_resident_exhausts_budget_message": "8f0806866c073160874dc964f1cd5e1b8e3e181d493412d663065dab58eef994",
            "_no_candidate_fits_message": "3a63c6c2969797cfdcb7e9ab47d7a51c02e169616efd18f2dd21df83cf408bfa",
            "_validate_axes": "983e0203adf6f37fcd65a408fa1b0a42184353a063384f58ccec671766fa1286",
            "_validate_axis": "c374f63df681b39dd7aba5eddacfee4db3b7807cf7901122b118eb991e3ca780",
            "_validate_coordinates": "a5bf1eb7349b4bce77cb35f40dd6ac918097b4b9286885f49587e658f4d1ced5",
            "_validate_fixed_widths": "efa327cdaa174016d1cee12c300c2db34fc52ba46689d8366eb44df8d5403dff",
            "_validate_budget": "8fa88a6633c1ddfd9f2aaf5f39a4a564301d270702e20755e1dd78866ec01a70",
            "_validate_resident_bytes": "d61d1a349bea19510f186bc8dcaa572e55557733ebf89d4b7ea4ca0e4e338fbd",
            "bootstrap_width": "d036e1f0a2c0b48f54d6b5cb92c0e22adab80dd9057d4dfd6d50da7172c69ab7",
            "_tiled_bootstrap_cap": "0f8dc8d763c055158268b8aa25b1fa14491aa578d75b99cef7e205afb0d4c784",
            "bootstrap_widths": "593c5a45f6fb2e30f511e15626de21564f49111f1147e4e5e9034e7efe82dc64",
            "_workspace_width_candidates": "801340ca2132e7e017719e3a43b74279ee690ad2407e04c18f541baa7816cfc9",
            "_candidate_rank": "bfdca9e2e0eebaa9b3d2f3ccf54b2fe3d49164b7cd2e671131195f8e4a175f86",
            "_axis_frontier": "864603b75d699d997ad77839730046504c82cfc6726a84a231be07d43e22b24d",
            "_fixed_width": "950158eabe45947b173a83ae70dabb28d4ec013849b4fd64d396bc2ef1ea8d27",
            "_admissible_width": "a7d4ef78e08619a41b206beee836a93e8de7e534c1b8a8ab11785e0086419e71",
            "_smallest_admissible_width": "426d1c831d5d8ae065d50613b594961cfc529494495b385753297c300cc07d41",
            "_width_mapping": "9ab951f36104dcace5aea3f7a2a935bebba9412fd9aab7041d9f2d20041e3548",
            "_memory_for_candidate": "3fa1cc1b24df24ec8822176911c53eb0656fb28b8c0e373916e4430a20e32915",
            "compiler_peak_bytes": "4f7018fa317184d68b1ace5ed6572efdb081bbe86b711e814ccba67916b45953",
            "_non_negative_bytes": "b2089dd1085b2ef834c4a9ec5e9cd120cc69aee98eaaeb5acce087b42581da6e",
            "_resident_bytes_for_candidate": "cccc4d6c456f2ed92069f3c494551a3ed0624f1cd66cabfda10b58064f1e30c8",
            "CompilerMemoryRecord.__post_init__": "6a77a6116e7293fdb757c8848c4ad7e49ac61a1d50eb25b5f3883e97e095a322",
            "CompilerMemoryRecord.allocation_bytes": "d51aabac4d601652d7210c0f65a6cde01874accf05694b765b02b0fcdf19bb1d",
            "CompilerMemoryRecord.reservation_bytes": "19185d7811bbaaf7bff565dcc8db77b6a14b942e37aad7a959773efdf9938524",
            "CompilerMemoryReservation.__post_init__": "14fa8716c8997d8cd9aa3c9483068b759f9bbf5d8327bb23cdfab55909ff6305",
            "CompilerMemoryReservation.peak_bytes": "4b1c8a4b8e3d70abaaebcdf8aaa44d29ec26e346680ce8de85669c4e98398608",
            "CompilerMemoryReservation.reservation_bytes": "98067d5f2db49b3c0f55dc1e8bed5c7758d86b3c46258855e3570638342bb64b",
            "compiler_memory_reservation": "fb091fa9098983cbd83865b974383b61f944bcc4c1aa384c40e515a87424ab68",
            "_compiler_memory_analysis": "00601481a19250d616238dd43f67c461dfcdca4bd1cf56ca167551b1c5587b50",
            "_allocation_record": "796ff3bea9c04070131fd4a74cf60d9dda184d6a4ba50d7c7f5c42ef96d6a889",
            "_fail_if_host_allocations": "2ac1af08db62160c902b00a0f48c363d45d831b9d1fb3bd576a01423d307d653",
        },
    ),
    COMBINED_CHUNK_ADMISSION_SOURCE: (
        "611cfa424f38657e36b94743f76311b86ad24cf6cadcd05d329406e6faf03620",
        {
            "_ChunkProfiler.profile_widths": "8750b18d0faae27281f8ac31fa0a540c7c799e588857e0addcfca8eb48b12542",
            "_simulation_chunk_profile_key": "ec759dd34db66ffae59509cf08d12eca038c256d0d74931b3ad0b7e002f6753b",
            "_independent_outer_candidates": "db0ab76ecc7067e7fdad0518802c5e30a9f1a66c7ebc8d7fbc92a5629322baf0",
            "_independent_anchor_widths": "9ea2e5b478ac8bae3ee30107b8a55d43510998e9604023551383c4d91b0e02b3",
            "_plan_independent_chunks": "6135b57f0bfa8e59c6aa5b076217416ac95c2f6147d91c80c370b9041827e09d",
            "_profile_independent_candidate": "36c7cd2385d0d8829067ff1cc1e22e835d2e0e113d9e04c3d9a58690a9eb5272",
            "prepare_simulation_chunks": "f9615848e6de9c42375aa9261195268ee3f8a67f0cbcd29c0a0a08004bbf24d1",
            "_ChunkProfiler.__call__": "d23a76029a5aa74b44bbe07d70aa056ab10f2986d4882313b0a4d50752dd6b12",
            "_common_axes": "7cea3434d4351aa902585c03c671851d44e35bcf728b31a1cbac4a0c8c967658",
            "PreparedSimulationChunks.require_chunk": "acfb9556c28494209cad8e6bd9981bb135aa359003db8a823d8c86bdcba0aaea",
        },
    ),
    COMBINED_CHUNK_PROFILES_SOURCE: (
        "3475efa337d439a9d6bf848f0b4a2a2efdd40dcb1e258bb0b97354caefcbefad",
        {
            "profile_simulation_chunk": "27acafdb1857093461d0ffae0a9744d74fc279672ac5f4011d73f7fa588a6485",
            "_period_copy_reservation": "c2f8f2097312b9aeee28555fb9c035a9c1ce2b583e5bfbcbd3f96723387fbc98",
            "_policy_read_sources": "d3e81464d5522b1c02fc639c273ce09e89155327ec9862e8a33044d407de79d5",
            "_retained_read_source": "4e1aecb6cac7e3a35de0e6df522106ea65c235442366bcbe2e38daf5dd12eee8",
            "_profile_next_agents": "690699dbc27fdd3b3f4dff054f19a62ddacb6dd6a5b32c9d2af16efcc7da00f8",
            "_profile_population_roles": "34a4c0d20adff8aef2deb810985f22135153da7dec6711f1889130f556d58249",
            "_profile_outer_storage": "257dd03a2d9b20ed0d510a50238681e34b13a032186342401d7e16cfc72261e4",
            "_record_core": "cf6025d5c2ff6ab0dbb55fec3ce826a355ac7132388cef15d205d0da8052e313",
            "_profile_initial_carrier": "6a0f0821cd8ffa6a5fb0789e35d7ec604d241af07d0fa3fa455d3d0246338477",
            "_profile_keys": "bf3a9ca7f7b82217da40e23ba79512df3ab78b3882636a4765aa0bfd727f41e0",
            "_profile_taste": "5fef274806acc53d2ee1c372ce70ca735b6350d2e40f4a42ce24b4f27fc35bec",
            "_profile_entry_key": "dcfddaa206e905ec765ce450a745d0864f209cced02fdad37e2a105b707093ce",
        },
    ),
    COMBINED_FORWARD_PROGRAM_PROFILES_SOURCE: (
        "31cd113c979c8d808d7cc60c12813d2553a08208a6499ea6ea8a0e3cf590ab19",
        {
            "profile_forward_unit": "c4768f68c6f01a78aa007d6b2534631c556d31ec41a1a8d3fbde5d4b3b00102b",
            "_descriptor_arguments": "8676655d432b72a3604aac99cf86c851d97102daabb26ed8ad1d5502d3623b19",
            "_has_descriptor_leaves": "7e0e5064ec6baa3359f91ae4748599cd451e641fa68118a9c50b217c29ab846d",
            "_profile_finite_decision": "07c91be10616b384acc8a829f7d1f74ee4579cf32f264ec5acb9c64ff1b56e1a",
            "_abstract_policy_leaf": "5c39292fb9a61bcf112798ad31309d6ffbcbf78fce107588b644d598e4b38237",
            "AbstractSimulationProfile.__post_init__": "aa4176000e93167206b2e80fc9c3b4c633fb367cd6e6fd3329ba48e0eec98b5e",
            "_profile_program": "7f3d6fea0e322c70e093c691deec72bed87831d9c558c0495e523769302ca3e8",
            "_prepare_program": "b7cea8f9b31d305c39f3a4396895eb291300d440b116b9c9107c58fd874c91b8",
            "_concrete_widths": "7110f31d0d7c4d38e747f98a9854c93430afbc567c0467b092fecffa9a6dd5ad",
            "_stochastic_keys": "1fd50fa5be199284230b4d86cb719379395a1178ea4e7c9ec7f530b56c0d04fd",
            "_shared_tree": "46c17f522865429e244459523b0221f1ddce69ca058db6322c9b26f3057bdbb9",
            "_shared_leaf": "bcfad1fff6b8c36d91ca6c39ef6c0146fe0387b8578d82e66168afcb5ab724ce",
            "_placed_abstract": "ca256c373f146ccc2f86f485be815ac4bfa66f9b2bae1a6e46556ec62947c7c8",
        },
    ),
    COMBINED_PROGRAM_ARGUMENTS_SOURCE: (
        "dd48bda389e9565959e54dede28bc1ba9532a7b9406250b2b84907fa8e09a389",
        {
            "policy_prepare_arguments": "40a06802c6c45d319fbad1990d4f90897756e5fc92dc7aa5c8dfad88e6e44b89",
            "policy_rank_arguments": "cf62a470b8a1d16520f56cc503e9e579d62422d4b0408adc404d1e601541873d",
            "gate_fold_arguments": "7a4ee3ff01b6ca3137bcc9a6805d81a72fd1f70e3b5681bcd4c5c4587d2cc37d",
            "gate_route_arguments": "ff79404d02866b8a6d948501bb1b1534672c88d32040932d40f0471d79eb388a",
            "decision_arguments": "13ebe9c3a7df611de9c1404a52c253e9c125f676a1ad8709bdb3a1fddb312283",
            "transition_arguments": "8798688974d63e87c5bcb0d5c79b2e75fc91db8c55312f25fc03992b6906d0df",
        },
    ),
    SIMULATION_SOURCE: (
        "04d5642bb21419304f2b4a325f550fc9628d3023afdc067e2a16823f3320b558",
        {
            "simulate": "368088f7ec90b67423214265e9e0d8544f31a0edc279749b2771cf73872d22e0",
            "simulate_with_progress": "ca427b4cfe3e4ef551d25f299ce47267a3048daff1423ca26f9405e969631b91",
            "_simulate_regime_in_period": "c9bf373bf444e99aa166f32ce55bd6271bdc29c51aedb918ad350ef4b058c1a5",
            "_execute_finite_replay": "a941e492da78b931c1849f7a9f58c5dde29288c06b9b9f53d0d6f1e7d8acd819",
            "_compute_starting_periods": "7d881c4c1348be6cc324f29720bceeca780bab5d79849536d31a03ba63441eec",
            "_concatenate_chunk_results": "91b23f5570831cbf0256425b992086569566ec1e0039b32e68332624729d33d4",
            "_validate_period_values": "2774b4b83818bea46de85927ce3ea3810e2180e2d7434a053871946085df507c",
            "_validate_simulated_value": "8a47849a1972e546f10f9107fa386038b2487ae265c13703aa8c8dd82bebfde3",
            "_simulate_agent_chunk": "f7b413ade26ded18eb33a5549ec06d7527ff482888494a33e2b57350bb93f954",
            "_agent_chunk_periods": "a85b2562b3cc7e1d5549c8ee4fb0cc34b1da756a84e0245853bcca7a9ac3e11d",
            "_simulate_windows_period_by_period": "50078402e23507374857d368e8d052eefc8d9ac2923729c37f02613c0304d711",
            "_finish_chunk": "d1102cefaf19fc89bb809d50c747168e4e83063b7f146fc7891e68eef952f41b",
            "_commit_unit": "b3a027e436ea1332ff1c08a05f13d4100f2735c5bfcc564bdd1c5c3f80f8c036",
            "_lookup_values_from_indices": "2b4822384d4973d1cfa929c6ff4c405096354187adc4fdc2f23b5786feb18c14",
            "_read_external_replay": "4902766b44934b777134684d3cc7efc320c30cad7f8adc15355af4b52d87e25a",
            "_replay_nnbegm_candidates": "4b8a3a15f93f3d63e4ead8ada74f043627e9c3728bc487ecb507adff2a46464b",
            "_prepare_nnbegm_candidate_bank": "700709bb435828fa25912e5a5042d6b49b7ac95c60b87ac70fa7f2c6086cb3dc",
            "_rank_nnbegm_candidate_bank": "71d6ee6e2ed2dc2b7b2f16c05bc47b043113336afdf5d11078c3a86ead8eba34",
            "_initialize_chunk_state": "6a913d2c4a3c195516fdbee008251c52e1cea259da697f1d4e2a7534fc3d7197",
            "_canonical_Q_at_actions": "74f6e0714865cb0428ac64c4e45a4a54a204d2f1df055020aa92a692aa092c1b",
            "_current_iid_invalid": "bcbaadab8c31f61bf683bf212883fe64862fcab9c7744793453aaea337ff9e0e",
        },
    ),
    MODEL_SOURCE: (
        "be3efa4f11ead1a5cf1b2ed3934bde5a2e3905d7a0667b3b93e601281de332ff",
        {
            "_validate_sharded_state_capability": "13def48ab474b07a426e27ab3730402bceabf94c01c1ae08ed86d031a6774772",
            "_supports_continuous_sharding_vocabulary": "eed323d88521f750ec03f1b6d50c5a21a80e0d0af4e8b9adfd60edf703509a3a",
            "_supports_unsharded_continuous_process": "423ffa0887aa863ad744680906ba7480fc021be1bb450edd85e051655d5f79e6",
            "Model.__init__": "e9dd07a5ec97411ceb230e8d372f7078843f7cafa753fca6b30096d001dac082",
            "Model.simulate": "b08ad46d1476ca15f9ede3b0a84bbea4cb0978b174ae7057bb8ecaeb585a0c96",
            "Model._simulate_codes": "4edb2cb3d4884b2d8983f643b5172906731630e62b4d166569d567496b75357c",
            "Model._open_entry_allocations": "ef0e5078cd19cbf6455c08fe2526640c85525c28ae44f5b790bcdcb2007d96a6",
            "Model._check_solution_result_structure": "d63967bdd0f5ad1c3d5a624e19dc91128019c62e87939af2f4798edeb9809143",
            "Model._consume_foreign_solution": "27b299f4bd0bde4910e936f7e2a118af91bca74a3dc87d3086ab72d3514ff864",
            "Model._resolve_compile_batch_size": "cc8adc9e2b805a0dbbd5800232f1e6c03a6473fc453e6281be0469c9e887789d",
            "Model._resolve_solution_result": "c6f7b7308cff83777904d372036d2cf190fb05d6ee060c40348c53191234cef0",
            "Model._snapshot_solution_envelope": "66cae13f1fda59920c7141edaf3141bf0c1ce1fafd59b832ef1c8074d14c297c",
            "Model._declared_solution_authority": "3334626e1b890c9fe789039d6fd8862b25c7a1aa7c8acc58ca20679bda3a3bf2",
            "Model._model_fingerprint": "9981a7d9894ea43569aee6349a64aec300822f3cff74b19b87a69128c636a454",
            "Model.solve": "73b64a190d0f3b2e64799346bd9ddfc3026a0d7ad806e59224f3bf2d8246d492",
            "Model._solve_from_flat_params": "61a42f83070b6ff9b8d38969fc0399bb688233614586d4d9c1aff3c0a4f8f14f",
            "Model._solve_into": "7e1ce43a02c1be3696549e0ff75af082863fbcb9b22dae5b1b2159f8d18c90d2",
            "Model._solve_compiled": "7a4568c0f46f13da92bfbd5cbb33b6e66b59226fb312b628939c72d61dba39e7",
            "Model._consume_owned_solution": "1e4f19e6d62abb7b1c275f2bb8a2ff5dacc78d500f3c484a6655fbe1d0c470cd",
            "Model._build_external_replay_readers": "8b43936c82949d23188b663f0a8f6f858238bc6c88a35bd1dd74983d919d354a",
            "Model._runtime_regimes_for_shape": "8c7dad5adee22abd9a8b24c2520121d6326ce257198ebe14b0669b64375e72c2",
            "Model._process_params": "f904e22abe9580ab2335e1ec43ae3b4adb58300c352747ecd4bb12e657ba7c86",
            "Model._process_params_with_writer": "79395a988752a58aa5740a36e465ec535a6e3ff44fdb95c92d7a40e8d9e73235",
            "Model._canonicalize_params": "08a473fe809af9fcbd6e3d615ea025a3c3843495f45a2af3799254e3c41dae1a",
            "Model._validate_canonical_params": "01910df3ffbf8a00bcf395ab414a6f779ccc801a2a0998c9c87924bb1f292c5b",
            "_simulation_programs": "654ea275ddfbb8546e02d86e5f323c88ed7d6d0a0f7fad22fef2d632d5764d7a",
            "Model._lookup_policy": "e165fc0261c7d510f9abe8011dc3fa67c8f7d04da68978612c5e4c8ec3a011c5",
        },
    ),
    OUTPUT_LAYOUT_SOURCE: (
        "e7da670f3869792e4230bffc224746c77e11393fcab39e44d3e1f7ed152b00e6",
        {
            "_assert_output_leaf": "47b42caa4c1e8c1dc35ef6e19d2669e78723d23f3c40fd05460a2b0cf4a191b3",
            "PlannedCore.__call__": "6686b231769410d64cae7f406572c9fd21296e65c9cee35ee057cb00f27e9be7",
            "resolve_output_layout": "bbe685e06a14f5242a5fb34dae6d902281000e324aa35b709916e63954cad713",
            "_validate_output_roles": "64b199b5b8d8e3aff6fc47663447ac822bb6cb1c2060cc2c18472e9b57c09173",
            "assert_output_layout": "2ab434958f30cef98642cd187bad9708cba5bbaf1445eea0f07d28f151a51a8d",
            "_assert_output_metadata": "ed4bf2540aeee41f7c824a0b705833461d88c53dc2acb6e3fa65233684a5f6c8",
            "PlannedCore.__post_init__": "52c4c1f22e8bec98a289544d8a44a44c71ac4f898db83def0957af0206ba1375",
            "assert_value_leaf_layout": "b6036e2327100916e0c84da3d0c36849560d07fe8aaebaf51bf794ef65477a8c",
            "_resolve_output_leaf": "911196b2104666187742f480fa3d7b20ed88d9b50eef8216c1ba3e5acd57506e",
            "_state_axes_leading_sharding": "8f49310d2244bb3eb05e68525b4005e5924044c9fc74000919a9c520a41e039f",
            "_state_axis_spec": "0ad475f6c8a6b0ce3f27449cbb1907e5d157c0b7df2728d5996e23b7450dc56c",
            "StateAxesLeading.__post_init__": "61441383f9ede78fc8a20ffe49228490c18e25ac39e9004e07cf527682578f6b",
        },
    ),
    VALUE_TRANSFER_SOURCE: (
        "3e5a8be6ac83d7f7011d65ebef89fa7a6ef6f3c9095a489ae501fa892c4a8631",
        {
            "_assert_value_metadata": "a9ef29acf41adcdfe5ad419b1879222b88af0587a93979b79a3f1cf2676a28c8",
            "MaterializedTransferObserver.__call__": "721f9a155022ec425b478fa74c996b3ddff2a6d1260543def969994a74cf2088",
            "apply_value_transfer": "f174d016ad390070a337dce7d00bac403707552c98ceaa54ea59efc734270ef3",
            "apply_value_transfer_plan": "b3164b60d9099f63b1633803a4bb6388e4bc566699bce7ba46fb1b0bd2bd6e47",
            "_replace_transfer_leaf": "29b9596eb8c279a7ac80aa81dfdb889a7b2768bce797eee962a582e08b25dea7",
            "_transferred_leaf": "1a00bc9866e74d074c27df36230a79b93dc82e874cdec40231a8e2843c1bcd72",
            "_replace_dataclass_field": "6b2bc044472869cabdafb29aa3f27626a05b09da1836a561c5182713e356da25",
            "ValueArtifactAddress.__post_init__": "a7a06291a95c5f5b643c333499b34ba1402f2e661d0f729c4785c39fca0ab7ff",
            "ValueConsumerAddress.__post_init__": "c348060b16233063bb72a1ce34d812cb75675913ae23bd214409d4856196abdf",
            "ResolvedValueTransfer.__post_init__": "87be6b31b870c3b8a5df56442fa64d4a236c2bfb8843666c240c80e55a41a083",
            "resolve_value_transfer": "61678ce751add3fc882f318b1106f85bb75c78818c81a6b59eb87d5c5cfda80f",
            "classify_value_transfer": "897cb6f5891e1378e8557123a73b9f3bedf69eac6e4177f4862e22acfdd33548",
            "ResolvedValueTransfer.cost": "8282d5eb76cc4301dcd53d350a3b6688a93cf56aaea9df7de2d2c623af4b7ccd",
            "_named_axes": "1f50176cbe4231240c6ca09373383c5192dc970635005e17db428b8f53066672",
            "_validate_edge_identity": "2fcf31e6c7489ef306e242d57ae6e6ee46321bda6b084c16a00f5485afdd1d80",
            "_validate_replay_leaf_identity": "0ed15276e33a019d7f6cae6adb2e8dc043d373e676840989f25b81b7bd11e604",
            "_validate_continuation_leaf_identity": "13577cc52f1b5d22d9253cd2a500e9d16fea67128caf1bb8abf45d84f764e9ce",
            "_normalize_shape": "deadac255433d2c6961405b1b75b038bc5be3ebecdf772a29601310bd4cc9976",
            "_require_period": "fe6fff458b048b5ee82cde80fd66be1769ffaff78fdfc1f0bfb8ab3e823c7a5d",
            "_require_name": "070fed17f7fd08cb10d449be048c8faa12ebca7f5effb0b5dfdbadf0da763e14",
            "_require_enum": "4a7af8bb04e8e06cc8af0ba0a671da0c873a5164a6ff7ba33494c1bc6346924e",
            "_validate_path_segment": "21b5ec0b238ebb81ee7aef8685288a3b91d07f5a25dd48840b7beaa92d1fd253",
            "_require_sharding": "5fed4a411a85e0e8c6f5e3cbdcc4e5291bdeb03fabfece9b0e0def25c5aad33a",
            "_check_sharding_shape": "4b2a5547d3986f23ca927c714517633d24ab66e9373a861572eeb6e45dce2aff",
            "ValueViewDescriptor.__post_init__": "c3775e1818673377cc62a4e74cbe7b3f65be4f7bfbb2891f1f476d11e64d2df0",
            "ValueViewDescriptor.selected_axes": "207d00b29f4d666d9a92110c5f1a408f6b808e6f17d615e60c7a33d8c9b6fb87",
            "ValueViewDescriptor.structure_key": "ef90ec1550c87c8996645dbcd0f0d6691e4fa994f988be37d19ddca993f7beae",
            "ValueViewDescriptor.identity_key": "e3664fb2959e58de76dec5c3ce9282bcb6d766d04e7de23eb4969f81ca092957",
            "CoordinateSelection.__post_init__": "2c2dad432409cc763f9080d293e5ce83b8809a9f5d4e425c5a66614e70eedbb0",
            "TransferStage.allocates": "ed19b19b941082b92dcdfc1ae37b11b50e3492e585aa8e01e176489b6f7882c0",
            "TransferStage.output_footprint": "974c3b5d14eea18277ea910f63786dec9660aaf5b7ee44fd30d4db8184be4531",
            "ResolvedValueTransfer.consumer_shape": "b31c3fe4a3c56b913d9eb231a9a7d7993df1dea527689d201170d4b2f54c81df",
            "ResolvedValueTransfer.selects": "8d73cb7ad7f12f44790960adf52a7f9396faa5ddbccefbb17bce542e6be08964",
            "ResolvedValueTransfer.delivers_stored_buffer": "33ee3555973656e247706fb2ab1be2100e3f426a6dbd1edcb4974e508db53ca4",
            "ResolvedValueTransfer.stages": "282c197dd4c6cb4ec77190a95eadb24facef06bbf3912bdb62ebf36b0b2a7f61",
            "transfer_result_key": "6d89d7b6eaa124050ac9a516dd647b485880385e87218b9ef0b3e9ff2f0457d2",
            "_select_view_blocks": "bd9181abb3db661ba0ed34e7f5322921002b026656eba7e6cc485b5a91266d7d",
            "_selection_operands": "c858cb9ab6e8d3c46a9ad50f0ee86c4ff14d91e2f5a2e72fc9aeab9010628c69",
            "_select_stored_block": "8202fbd306522f62bc356b9699f0bb24528ba174249f84dc5e0d7598fac74a6d",
            "_fail_if_view_mismatches_transfer": "1d4f3ca883297d92ed2ec207b0c9026503e19a3f65c5385d6f42063380a131ab",
            "_fail_if_selections_invalid": "a03ce1182c6218ff331813c1e658a0b9155859bf212071f71eccd304404a89cf",
            "_selection_sharding": "e2ebac60a49054e411457cd9679e10a6feffb6055b73650f8045d7ed926ee0ed",
        },
    ),
    BACKWARD_INDUCTION_SOURCE: (
        "fe5fc29edad48041c8d590ec8d374e20658fd4521a9b162d52e3354ae549ad97",
        {
            "_period_transfer_scratch_reservations": "d1d032c8b4153b9aabcaf0523a121462a8eafddd37f990513e5a6fcf9ac906d1",
            "_written_period_entries": "173118dfcb36b41a7dccf6dffddd6cce236278822acb2b0f3e3ff85c3b7e4e39",
            "_continuous_value_replica_required": "b50f6e686f152debdb92cf0b062273ddf71747a2d2dbb33322dbe9ed0f3bf127",
            "_compile_all_functions": "9534b90844de239cf1ac709da5ff2cd3e2c70a6a81ac6fd900034ebe49be1d82",
            "_prepare_solve_programs": "b5b603b6544e6a65802b9ac300c7d00f8955b64dea56c02de42f701924aa783d",
            "solve": "c6b9363e23caea5cfa1a79df7aa6d51107299e78e842f40e7f10646b1fc0b630",
            "_cores_with_shared_copies": "03bad9120fabc94a8bdc17318ef1e5e4f49072430da6c30054c2b059fe8a6625",
            "_prepare_shared_transfer_copies": "f2a7357573eda5085c296fdac3dd0e868e90a0a5f8b19aa26547314cfcc6f571",
            "_shared_transfer_copy": "82089ba9b50fb846534b32ce180a300dae909eb667189fdede313a2aeb770e6a",
            "_release_closed_period_inputs": "f441b3355f63591d07f0ea83b3ef6fc9f0fec177daf29cb54443f59277e73f91",
            "_retire_donated_inputs": "4f1ce0721e618932b638d4e307263f9fccd1e245e554e19adb49bdd350939bf5",
            "_prepare_abstract_program": "6230f071f4c36d0ad8c8c5e7713e1271f2169f24531fd62d164fa916a1b7c9ac",
            "_build_continuation_templates": "b3765df3aff5ce90e1e1ec0996542e5435a791c12a354478b4706db06f136f87",
            "_iter_edge_topologies": "2fbb5fbd642abfe182f1ce91a2933a2d413f79de3fb12446a718d0e4833beb82",
            "_build_base_state_action_spaces": "22adf0ae970af94f1ad281fab82ff57e862324ad1e2738a6688da3289b7c495d",
            "_resolve_output_layouts_and_lowering_keys": "43bfab05f45647850180285c002a2e716a91464e34b4298513481f711d49dfb4",
            "_build_structural_blueprint": "2d97f0d49b3539282ea6cddd788a731fb948e833d709362e422d729fb6fd4852",
            "_bind_structural_blueprint": "cd60360f5e4dd504b426f5d436fa244dc18e2757ff5a7b1e1862147b74bb4c88",
            "_structural_key": "8fa5de40825eef33d80ce264b13a0cf7c3911815c4659b164a4d3aceb3deabb6",
            "_evaluate_edge_fold": "4bea7246d3a4fe7b55cf284b95e34af4541c4a2a5863ed6b8cbe6bef3b344a1d",
            "_lower_and_compile_wave": "56e2b680414059036f2520fdd549caa1b234c19cf27fbb749e3c614191b3ef05",
            "_lower_resolved_candidate": "2d8dc3d3049bed834f19562b8cf7a56c67c5ac54b61cf5153b7702cbd5061f88",
            "CompilationWave.lower": "cec69fba33ab70bfb2c9eed747d22bc1daac69ce8ca9792fba6235a241a9be44",
            "CompilationWave._submit": "c5ee41c3b12ddf309a5b003a07f39c54922ade91ba8481174f5612df061d244b",
            "CompilationWave.__exit__": "4448176009670f55551f1178bc088a8401d4875bbc637d11a00607e77950866c",
            "CompilationWave.close": "9559769ee5ea31514298f92be4a2274bab6e5def6d68d8ba3be72f60a1afe1f7",
            "CompilationWave._raise_first_compile_error": "9ba98c596324cc169a914f8595666780af60db807d67c6469d067711e350d22d",
            "_compile_and_log": "e5a18ee92cd394558797f10bf367ec8c31665c54b37b2d460a147201511e626a",
            "_run_period_kernel": "ace0d8bd7f537b98e1572afe5387a3104fece2f4e7252d7037cd57e6cfcfcfe8",
            "_regime_retains_replay": "6bc3432f23073a60c73ee1fa09b81237e9ccef3b6da81c7fd2c15686f554a72b",
            "_select_period_programs": "f3fee85cb61f9f0d0725428f4e1bb2f080a56747d0e0fe6d663c4e65e31ca873",
            "_selected_artifact_keys_for_cell": "6d23158ebea1899e0d426a5ab343996af238e55e78fff5318f6bd3482dbaff1d",
            "_CompilerMemoryLookup.__call__": "94c28a6703c57a6873ef43f3b11e35a707783edabda35477ae647b23160aed5d",
            "_select_runtime_donation_cores": "3eee264dd617a7661b521817da49f9fcd72481396a0158b5723b159cfd90a91f",
            "_donation_ownership_refusal": "affb46a34f1860b2ad394b52e6828623a1bf833da66f3a6c2ba0a00f45788a9c",
            "_consumer_key": "71c290fe2752fb47de79ba72164916590164e6110045246f7914db3a6c83d52a",
            "_resolve_program_for_execution": "1e06e008a31f8f42050aa1072965863295a35a53eb8e4789e49f388c48851caf",
            "_resolve_value_input_transfer_plan": "a753bee15626e5e3a6555c5f4206ce4253445524b1428947f200619b1292565b",
            "_resolve_value_transfer_layout": "627d5712b95b407904d85ef8dfc5ac35c6b43a31807598951fc6f48213a488fd",
            "_lowering_key": "946802b4abebd80051e2d705ed2d151170904e7ced23d52eea22388e5eb5487f",
            "_abstract_arguments_key": "241bb7e881adbd2019f92f954d1dbe19995599a898c7166708488a880b8e9c75",
            "_abstract_value_key": "aea7760777117f63634c73cf25d55a1e09ec5592e7fd911f0d7f5f7cc9f5bd61",
            "_abstract_leaf_key": "0ca3ef23693a0e2ecae5d6ccfc760f841f4ce5b042d3a378c339bdd42b92dfd8",
            "_output_roles_key": "725718a10bceb219041ffdede1a4e35cb69cd5c6f123c179ce68d9cd77ee6f39",
            "_assert_lowered_output_roles": "d73808c06ce03230154d1fa15881687f9f18fec3e5d2b19061c058cb85321757",
            "_attach_resolved_output_layout": "1f2822d5518fa71d84a4939a766658d29014f5da504895c3d5ab1b0c0c0aae83",
            "_publish_kernel_value": "657a9b4386f12b17d785327b194dc058045907be4640b1b41be98a368e78f142",
            "_resident_inventory_by_triple": "a058a878212034cad5206a2c0f12972b443ae1690506b9a1c9bc1a86a6bab8ff",
            "_period_feasibility_counter_reservations": "aef1dab49a509fed294e409102756dfc206061fd0f5ce6144ed88975b9985e41",
            "_candidate_resident_bytes": "5e113d77e571ca636365af4dcc63392a03aa49034f6024c78547cf8cd96c7856",
            "_resident_bytes_excluding_reads": "172b9d4c404ad1bf0230470a8f2668b6616385a41e6bbe0d4f9b94913b12fc6a",
            "_compiler_reads_source": "06dff183ee2e55eb33f1f08ecc034e0fee49e9856f448152fdb776e59e5854d9",
            "_period_copy_reservations": "6b9af5852882f3d6f345ad0d82e16d04a76f9870409da3995c53fdfc275905e4",
            "_internal_reservations_by_cell": "bc4d095732c69e6fd63e372578cfde117b0dc763fe404505192f1258a9908552",
            "_internal_leaf_bytes": "fafbdafdc3a3ce86dd1fa27681a0507be831754f80bba5f6ea5d29375dc3cf28",
            "_retained_base_space_arrays": "4d10ae34a0e779840ead21d3f22609b5004439f1fac0c1e0df50500248d4d8a9",
            "_base_space_arrays": "550d17e354411e32aebe03562be07e2162f07f5b3d0b4b9f1c4ef8987c505169",
            "_current_iid_node_arrays": "87f6bd862a7159adbae4b4962e6f2b2303697cbaec6bf59dba4f9972fa101f20",
            "_CandidateResidencyLookup.__call__": "572f7d9571ce2a8af289d7021799c8cdb9dbb5ae2e5aa2a5add2811fcd6b1086",
            "_run_dispatch_unit": "1cb3bfca75ec302f3210e5aeb9582ea8a50833566f230816590c926ffeb81d63",
            "_accumulate_landing_totals": "e126309f7f7ac5c8ceb585bdb9c781168aefeacae68cadacfb75d00ae75943d1",
            "_match_leaf_pair_sharding": "c1e90ffc5beee2681a8bc92dfbbcae17ffaf4ff6663379ccd3bbe29ffe3fdb09",
            "_match_leaf_template_sharding": "5a843f0a163f6c07c671e13d204de11e55a2bfc8ca4892aacca2371a94b73cda",
            "_query_block_status": "a5122002cefcc451d6b05d279928f68acb195b555c5d03628792497f0f5431c5",
        },
    ),
    EAGER_CORE_SOURCE: (
        "5296e2b3e05d605552a5aa528f7054fbbfd0b7c1e845dd0611ed456b0f32ec03",
        {
            "make_eager_core": "b8babf6c634270f80dfdbe4967cb10a1852aa399f2130b08f2da5e0ae080fb31",
            "_shape_trees": "245d87479fca304b2b0b24ac872d08a3eb23e5f68f3a4ccd943266f62ca03567",
            "_shape_leaf": "9fbd1131df6a1d3e7413af13c4accb41d083cad7f61cf3d5ad3b9e2fa072ff73",
            "_EagerCore.__call__": "83950bcf40abc3d86f17b707e38d4ead2064fa8e4bceb01c16d27fd28ecab403",
            "_EagerCore.place_operand": "6c0a949dab0a0dbee7743f8c131080067452452cfbfaa3a95fd2438e2575bb26",
            "_EagerCore._typed_sharding": "4e5ab7672c4b82e85179599882865eb441af1e3d0412f6b4d80af05fb9b0e034",
            "_internal_template": "406aa012288bd8d6bacaa2293788b8a1aef7edc20596d6f3fb9d31d2b3d433d8",
        },
    ),
    RUNTIME_SHARDING_SOURCE: (
        "08d9b6536a8f59b9273c860bf74b8f382fb5f25d00c93b6be5cab987cb9bd370",
        {
            "runtime_shardings_match": "42f2e1c55fc468f415fbe626ca5f9f4205ded2806b6f4d8bae66ce07d5c79648",
        },
    ),
    SOLVE_PENDING_WORK_SOURCE: (
        "d571f0f4c2eee7c4b8f8e93de8cf1e662ad422d0ded132070e723fea81754c23",
        {
            "BeforeArrayDelete.__call__": "f398e85ec0736c7b740d02acc4ca2cb59a081f8bb1023697295ab1b26c8ecfa2",
            "PendingSolveWork.__init__": "1063dcb772cbcfb75956a703c6f2e3248f5e0012d883e12e4d16631dd70683e0",
            "PendingSolveWork.before": "2406e36dd1ece725a6b7ce51ec9db4dc94bc1a70d2b8731b486de7e8d56e66ab",
            "PendingSolveWork.record": "3b3d023a0c427089f52709889850fb818120dcbc1932d36fa0c74dd0dd2089f9",
            "PendingSolveWork.before_delete": "3c63c268ef10a48cb15cb5cb30e6c5fc131c824c9e7cde999dd9fe4033ccbba8",
            "PendingSolveWork.close": "e4cfa81df1437f88e55d887ab57a58e77e3e287f9e12d0e6f8ca0fb59f7018b8",
            "apply_transfer_with_pending_work": "5273f9c7e326529e0ae7eb8e319751d66f5f55588985078818b52626b2bfdd91",
            "_hand_over": "8fdb2eca64d730457e0d7b28c77a6c4815b10db026983af80fcdd4a20eec798d",
            "execute_with_pending_work": "9044b47e1d975ff454f49ccf193ce870373053a937bcbdf7b87dc2b3b3316a9a",
            "_drain": "2889e8783ff4027f794aba0d31a5d76db56b0648b12f6f610a6fb6275334ec4c",
            "_complete_array": "adcb7276978fb401e2fc868bbd6fa5fd04e65c92122e88a5fd2432848a336a60",
        },
    ),
    NATIVE_VALUES_SOURCE: (
        "7992addbfa6a7fcb13a0d7281034ace4b114f9e71fff059a6335bb82642a6137",
        {
            "require_native_value_entry": "67496028dcaeedbf43c150457b674358168964734d5e33af403f3dbeb6271d77",
            "materialize_native_value": "3be84fd8a50f18f92129082afeaf3defe794277d00dcffe4197c7b7c92df3fb0",
        },
    ),
    NATIVE_ARCHIVE_SOURCE: (
        "8d89346a0995fc36d379462845c32a9dcbb9a8a589e4169fe900fa5f92149c8c",
        {
            "_LazyHdf5Entry._materialize": "d85f3144fc11c1a3f2b514a83b3e48408515ca65652c14bc62ea91eb93de7f33",
            "_read_and_verify_leaves": "a16e87d9819148741000fd49831d6feddd4d828700e7ffb50c88c4cf3580ad05",
            "_require_local_group": "0762fc69e72351646aa73de759446485cb1e585a7cbcaf39d0cf223b831f86bc",
            "_require_local_dataset": "a2568e87d9d0016feef4698f0207cd3ee48933815acfcd0d8ee9f70bfa80143f",
            "_array_checksum": "c35c985ef5a65191a197d8c921f98b54721d8ccc8c452be6161597f4fb15fa70",
            "_to_jax_without_narrowing": "67afc48e66ec03b972f50fcdc0048649346e20f64123caa3fa0a19ea593317dd",
        },
    ),
    COMBINED_ABSTRACT_PROGRAM_INPUTS_SOURCE: (
        "c8794ccfd0d579d7a1a73aa5662dcff07785885384942c9a50d59f48c16f5eeb",
        {
            "abstract_program_inputs": "1ba1e02514ca5cef901c22fb65dbe06150b45d7adcaf9378b736effad3155682",
            "_OperandDescriptor.__call__": "f714815b2b37a9317fcd53daaad3dfb54f3b5cd4debd0cd03394f1d903ad737e",
            "_identity": "6faa960c7aed38bc09c5b05a17f1603134249ec780b9e2501f0570c4a69dea71",
            "_fail_if_operand_is_off_the_execution_devices": "a1f009c6b4121f04e4bf41d587b4babb0b40107db5140c7881ae34ae113f2229",
        },
    ),
    COMBINED_ASSEMBLY_SOURCE: (
        "871bfb177ba891626bf8fe7768031894358a5ec523e0e2b4e1a3e314bf268947",
        {
            "concatenate_arrays": "26781e19a4638151a87ca0086f05dae55153007b631b8a3f3d811bb59cbc5a52",
            "slice_array": "22b86af5e1cb4287e8653fe801c0851d85b0570fbabc64b9e27064ce0e1f8122",
            "_run_assembly": "a566a8ac61f4c2b3731a12d6c934ba180f403ed478e699414440f90f9ed85cae",
            "_concatenate_arrays": "a33036615b39c7c4fbeac1ac37ae13f18f81e6525f255b24110b91ad82ba7128",
            "_slice_array": "b55cc56d85fc2b2646c7dab26681ab584981eb5c60a1c759cbcdd29c22b01b86",
        },
    ),
    COMBINED_CHUNK_OFFLOAD_SOURCE: (
        "aaf92aebbd69d06249cb2bfc1ef0ce14556bd570489f9b32200e971db5be20fd",
        {
            "chunk_host_device": "7643049c75197136b8aeee6a49a943e05fca238e13d5a3475762c53cbe3277de",
            "offload_chunk": "3d45681fdacb9cd267e2149f89db2250ead710b103434e3c094d06f4196c2345",
            "_copy_reservation": "df205a4aa0d792c46a9c815001e6b4d91377f06c5602a4dcaed843b5501ca7c1",
        },
    ),
    COMBINED_CHUNK_OPERATIONS_SOURCE: (
        "0fdc63498251ece59f89d0ee16b87c3777c635ec2793b733d2570254a2b89d9e",
        {
            "slice_population": "3bdf84eba9277612c081db5db63a84e09c8e9cb2aa0f94347a20473d0216e371",
            "_slice_population": "b381a505ef4a294c6cf21a03c46e071b50642053a8d7ebe44931f9778b0b886a",
            "period_age": "2a6ee5c194366c5629da39be4d934ed930a38848496df888d7c27e4ee8fce051",
            "_period_age": "e3919da0e963a2e6540772947538eb3fece883ea3184ab755e546b984ee12253",
            "regime_mask": "0372f3410dfa5ebdc39fc364a26973aee5508199ff7aacf9a77d9a2dc695b05d",
            "_regime_mask": "e2c088c3d630c68cf5902ac9c8e2607fbaa0b9c38c31008ab71453b875d207a4",
            "broadcast_collective": "8f36b36296654bf112ca19b6d90d3a6c8094a8f7dcaf4655929d7972cffda87a",
            "_broadcast_collective": "9a3210e94541b90bb72c5ad883d5308644fbcdf8c680a5d820133118a988d9e1",
            "broadcast_value": "1d8bfba8bce31a6ccde191f831e1f484fd9d2a16137e885a22ea2c2e4eb3b091",
            "_broadcast_value": "56f8fcfa096bc3a9c92d659db81a51ff1ce52681f40464f43786179d5c6ca0e7",
            "empty_fallback": "68dd79112c35a633bf623cf927c8aa72de37b03a1f274c13366d8ae51885e5ee",
            "_empty_fallback": "2834fc80ecee12228e669bcddb6808896b95bca026d2fd235bc7e9ec35907474",
        },
    ),
    COMBINED_CHUNK_PLANNING_SOURCE: (
        "fd8ef9ea35539e8b770ebd89e523ae91872e72a93556389d39aa23f2cde86aa8",
        {
            "SimulationStageProfile.__post_init__": "b69fda9e73e8bc88842909aeeba9374613bce822e07f89e6f4392fa063879fdd",
            "SimulationChunkProfile.__post_init__": "11a82114680616e2586e670c7bebda841e0e191d0dbcf4fdfbae41af485aa7c4",
            "_required_bytes": "de6ae76fb1d8321e07bf2489dcf0f32e97ba138b422af55599732825298bc00e",
            "_validate_devices": "cdf25b1b4cae57c58cb828c70ec3786fa01fe58d39c2f83a93b708d8c351ff25",
        },
    ),
    COMBINED_CHUNK_PROFILE_INVENTORY_SOURCE: (
        "dc41ee5ed3372e7117f68f9860d67725b322020711c344ec15a808f3ae7f630d",
        {
            "abstract_tree": "330da4141a7daad40713da6bd2225d5759718c161b6a0ef6008b1cb9e95098c6",
            "_abstract_leaf": "11dd3b61aeb18f0a8639313fd32ae49ae166456bed642a0c51ee0d0c40879726",
            "payload_bytes": "09142a1aa9f1bff569e34aac9eb7c7273fe0c082012ce95bea03913b18493450",
            "add_bytes": "20599c6b86ebf34d48d5f8702602534e02a961b51091fb95004926e5f0c562b4",
            "maximum_bytes": "a78a1d033466ca3f11e9d735602723a0acf12c4a7a87362b007b87662a2b0134",
            "ChunkProfileInventory.operation": "7d5b99ad00f1534b3b2a9b2ec112fb361765baf06f8b6a77ea90a4002c359d47",
            "ChunkProfileInventory.compiled": "5a9ad03754a37e8d35548ec8719dfd78b3d838909064f5b062228429f59be36f",
            "ChunkProfileInventory.close_unit": "1f06aaf13262ae31bfa47fbcfb4a96751ff1012660041f0d7a16f50061c460a5",
        },
    ),
    COMBINED_DIAGNOSTIC_OPERATIONS_SOURCE: (
        "7990ecca00ebf7f0149cf32261ef973368bd8cd466a5b1ffcd2bffa83601da4c",
        {
            "period_value_flags": "a2fc9d9874cf1b302b665eaec2f696cb0ee8bd7894471d348a1ed330943712b3",
            "owned_value_nan_count": "ff9345999bff3d2099de028b84d102ec5dc2184fc26005b268f6d5c2493d3af5",
            "transition_counts": "db45277be002dd42dc41ec0deed4ec7f4e483bb532d516d8d2c4dee8e3fb6eea",
            "profiled_transition_counts": "d610efe3c95845b6c0d223361df19779c3de4f1d40708bfd4dde48f2232c6488",
            "DiagnosticBinding.__post_init__": "0398e0db901341885a028f033355e9fc836fc483132c5b04acd1afc0093fc97d",
            "diagnostic_bindings": "e5f40456976901dd4a3e1adb1e2fc0009ba452b025c123e89afdd0f095c33ea9",
        },
    ),
    COMBINED_POPULATION_OPERATIONS_SOURCE: (
        "adb7802a8fefac3913071b4defbcd10a795eb4a2bb6d26f0b07ef9ecf380e212",
        {
            "default_roles": "1fb3e2e6570fa6960af3b77eef959d6022ce62953868252d1d00e6747624253f",
            "regime_is_occupied": "436102e6afa4239887d1aaafdc1df1e049baaf5a60aed3cd1fe8c0b14fec421d",
            "canonical_roles": "e21914fc7667cd541746086a75f99ed94da93dc60d246a8717dbf785fe4e5153",
            "role_mismatch": "4697e93482df2ff3a45f263a9c7df06a9aa75cd765adbee157e032ace2b03934",
            "starting_periods": "f0dda39a9e71f8e82bade619fa229cbdbf20f9593100c546fa83163305f537b8",
            "match_starting_periods": "f467d3b4c7a0b935e33ee64f9fbe26ce3f46996bb7a34459df43fd013d4760fb",
        },
    ),
    COMBINED_SOLUTION_COPIES_SOURCE: (
        "379ace460ab590fdf3c88fd4785055acd1a9bcaa1637c3779fbecd7a049ebbfd",
        {
            "copy_solution_leaf": "bf4a786e262029fcc48fd1c387eafee95b56a3cfaecad2d54e5e1c2c36eeaf6c",
            "_copy_value_leaf": "e300fbca68f5cb16fed7ecde1ec992b30ef73447b82de269f6c7469eef9538be",
        },
    ),
    COMBINED_RESULT_SNAPSHOT_SOURCE: (
        "4831c5e5095dab77e35c5b972b49336942e1938056122a8bbd9c5c9a10d9c570",
        {
            "snapshot_value_store": "8cf5ab77bdffa9bcea10129ec1abc6f92aabfb9a7ac6eca1ef349d5274aff30e",
            "_snapshot_value_coordinate": "f5bf83fbf38c2adccc9c658cc9bd1490c07750aedd9c70a2012d02fc5105e931",
            "_keep_payload": "22d558b09eee237fa5d73c8e9e1acfd04e847be99e2ad84d4ba989ce899a098f",
        },
    ),
    COMBINED_VALIDATE_V_SOURCE: (
        "9f4ce4aa583be592e15af7706f2a9c6751871a86efdf371d63fd35d5560b9163",
        {
            "value_function_nan_error": "803c4007afcea8b731eef24e1bd6ccab8771f0f72dec9fe007a37af728c171ea",
            "_entry_support_cause": "321d520072f97e84f76398b9de672f426ccc268913e6e3a6f44e3053d7d42508",
        },
    ),
    COMBINED_LOGGING_SOURCE: (
        "dd88331e2036cf1bd5c1c0c62738e3d1ea8a480ff9f729cea28aadb16a994234",
        {
            "_owned_values": "779142019199c923e03c106b095cb295f95d02ce75378dc0e943b5275ba338e1",
            "non_finite_by_regime": "abcc3d691f9d9ca9f8e00f9efc419a3ab12e3ac425218bed3d5a8846c50b6a23",
            "log_non_finite_values": "868f7528f56d3826db1a6197977dcabc7e037791c04fa762bc031b610e7e5a17",
            "log_regime_transition_counts": "114c82dc8be5e37c9c96ff05286966dfcdcde734559454b584d12991419659e3",
            "validation_enabled": "62a9f8cbb143f6fb135cdda488fbfadc4b7385a713ef97b3a9be314dd7185fd8",
            "validation_raises": "a4b1953949c9987c28d54a546ea90a17f9b654762f631e6282b2d39511f5fb7f",
        },
    ),
    COMBINED_AUTHORITY_SOURCE: (
        "417513b095ac54f2bcb685fbfa07171705f796ebda9426164e773000a03b1f07",
        {
            "_ArrayCopier.with_copied_leaf": "2f0e32540e2701b42cad2903fc5619e7f840f8f09b23e8f49a1c7efa5c6cf8a3",
            "_copy_artifact_array_leaf": "cf472bd78d89527104e3b894953ba3a406a488abd85a71d05cb375d8ab3f94ca",
        },
    ),
    COMBINED_ENTRIES_SOURCE: (
        "40cc6d2167515aa19bb359ebd53dce9c55df764ef92831ad366ce29501baa46c",
        {
            "_ValueMaterializer.__call__": "3164d06682aa50b1acd7319c494dbc30edde9e7a4407568e79a513fd09221fe9",
            "_copy_solution_value": "4bd4c46083e200b21c1348d66c8650ca26b249c1045392412afd9e5d5c467622",
            "_CanonicalValueEntry.materialize": "8d2528280b31779e4ebdcce950859f2635fd101f0b13217c563ed88ed7909fec",
            "_CanonicalValueEntry._fresh": "047a8ff0baa71c564c3f6e3a3dd4ecfe5755cf22b0c935458188d212e4825427",
            "_canonical_value_entry": "9c3eeb47e67496dad2fd687b8a17162ad74575c57be9ab6c576ef7fdaa3588da",
        },
    ),
    COMBINED_STORES_SOURCE: (
        "2356c979060f22970f703d8622063389837a0fdbeccf2dfc3ccd515f2259b105",
        {
            "_value_coordinate": "7963ac6aefcd6d6010f008dc4fb064dbd02987e5f45e3b1481b89b7e1a63ee89",
            "_owned_value_entry": "d953dcf02408a62082fc43442db6236f87516f2aef08284b4ce850e83d517040",
            "ValueStore.__post_init__": "cec3666e34bcf6e1a47aa00cb3846f3acd1bc1d8d17d0c67cf519647fe815055",
            "ValueStore._initialize": "449493f7f21ae7c03b2dd3cb4ac966be643b6e6a30f849a1d4e5e6b074e430fd",
            "ValueStore._from_entries_with_copy": "e110261e6e2b588bf40b0f94015753995675e05404b3b15e6cdb11d6d213dcc7",
            "ValueStore._load": "d3d480e86e89f631946a2edcc0ede358afd9ff6471ab9f8bb78af2914193a7ef",
            "ValueStore.materialize": "e6a8f33be41854df293d05efd717445d545191796e6b350ece65598cba27886a",
            "ValueStore._materialize_with_copy": "a1b4f26a1376a00e599aedde6d2baec44d3607f3924e7cdaeda7bdf32cf0afe6",
        },
    ),
    CORE_PROGRAM_SOURCE: (
        "30f2403873167eb5eccab0fa25f25280394cd8c368d4f4b1fe72236abf352e54",
        {
            "_validate_abstract_inputs": "d6cd2ccf3d4d0d82d299e33bb5493d5f96638a07e577a61e3d4c1a66a65ea9fd",
            "ValueRead.__post_init__": "d17bd14b3f3be5dd61f70d3cc6beab127fa89e744af9e4219517a7b1d8fd265d",
            "ReducedAxis.__post_init__": "74d0fea3b207139391bfb96c5780431811eba6f6cdcd4d3bb4a9c0e3f66c8646",
            "ReducedAxis.extent": "f275a2d6cef3a8a608011de2a3e887a5da6ee9faee226c643f7fefa7c6786702",
            "TiledOutputAxis.__post_init__": "9c93ecd81f2a231aa24a8d651b30ab6b59fcaf21f8a42631dc8ed581a0982cb2",
            "CoreExecutionRequirements.__post_init__": "5e173d44c14962093aab5aa8c35c3c3ca528311808fd4d4f02c83bae19117a0f",
            "CoreBuildContext.__post_init__": "d03661e585b52793285ad6cae657e956ad0ad8a747220377e4e30d65c8fc290d",
            "CoreProgram.__post_init__": "2d730bdc11c7b25c60c75356785f27b6564a37d1763873fee3a740dffdf340eb",
            "MaterializedCoreProgram.__post_init__": "73b80cfdb48a201145e38d58b007359bfac937a02739762ce366f2d64fd006b4",
            "ResolvedCoreProgram.__post_init__": "75290329302cb43aeb47e45598e37ca8e3bd65f88d2bfbdb5308037cd66ac048",
            "core_program_graph": "5e2d6fb33728b2247948a05ab7dbb71b7c8cf8068440922cc844a0692916c862",
            "_reject_native_duplicate_authorities": "5e9af09cc0096cdb3b28e29c2aaa95f07731d3a8be2c73e7eca5f23eb21e5822",
            "_snapshot_and_validate_graph": "cfda230764377a05d58af27fc8abd5592eece7dd625b5f0991ea04c81fd36ddb",
            "_validate_replay_replacements": "b4a5fee372ca6f657d91e177132ced425f3405fa7d348738088fac6fae9b64e4",
            "_validate_program_declaration": "0ee41be4332f61bd8a057863a1ce2e94284a715207b9c15dc115c1ee58c0ef69",
            "_validate_retention_declaration": "bc07d0d172975097ae050ae36d99df9463fc026ed50111f9eea8a1668f6e9674",
            "_validate_retained_artifact_payload_types": "fc45883972ae49c29ba1ebdae04d38cdcb8a98bd613a5ab58a0a6bc919fe243c",
            "_validate_disposition_reason": "80420a6aa099e6e11dba5cc444571d29ce3c26ac18efb264e8f652b2e705cab3",
            "materialize_core_program": "14933e47c2c85869cb8987fe95c36809af19acfc28a99bfcaa31e9be47e0affd",
            "resolve_core_program": "e4bae1a9abfd7799683ceb8ec9607018fa421a6ff1a4fb3da83507cb9134f6ba",
            "resolve_core_program_candidates": "74cb3b485c5433d46012fc706c56ef1b158fa6c11e9311bb3146a8c88f1734e2",
            "_resolve_core_program": "96a900fd1b32b9c07abcb37a55b294926a06e03a4e8b8706a6934906d4a2e571",
            "select_programs": "ed37ab0b74145676b08ab02f1ff6748711bf6af61132b6d8fa4c0c6bb8ce1dc5",
            "_validate_core_program": "a9c3bedc934a750274275529c51ab638a7d6f6ed6d6d205b7b07227cd6dffb91",
            "_validate_materialized_declaration": "54be84a47be19608393500089eb2bb027631c3c9e72e20312c8e5c29bf5805dc",
            "_resolve_input_transfer_plan": "a5045fb2c29fba15cf43c0bfd3c0efed9793c8ef4b15e9f431e542c12daf29cd",
            "_validate_value_reads": "9667163f607bfc5ed116e8ba6053b78e1a7460cf6568c48bd9dfe682fa320ae0",
            "_value_read_argument_leaf": "42c69d56c6fdcb744ca74298fcaa010ca02257a43ae2b1e89c31cec4d2e32275",
            "_validate_transfer_argument_metadata": "65ed8aaf42a0599219222f16a9d19e8882b4e36d04b0b2d5ee70907ab99f3330",
            "_validate_reduced_axis": "2c8f8d8776a7a55e71a5e510425c6c343e7c77a73663bd4adeeb94507c8bafa2",
            "_validate_tile_width": "3bb8b25a0b6ce31eea06f491c2d7db3358e941c3708320bc80281eba6c7864a4",
            "_validate_coordinate_argument": "1bc951ca9e67f9d66340ca9f6648bf4c832e679aca32f7c6302482b78bf46dce",
            "_validate_width_keyword": "42be78e5cb82e8ad657cbac3f33b056637dc85bb0804aa10c256a5b98c27eee5",
            "_CheckedCoreVariant.__post_init__": "3acc91d900c6d2abe657d3d61d6c746839b42e220bfe720f0ebbcd99e8fa4ccb",
            "_validate_checked_variant": "4f9310aaacdaacecdd1e44fc22f7f6371742a9872f3721b57c1450c6367348b5",
            "bind_core_program_fixed_params": "401d216b15b77e23137aae66b062329858bd022ed1be685496486131bdb551e1",
        },
    ),
    SIMULATION_TRANSITIONS_SOURCE: (
        "5144cbcda82334b4fe2f15b9678089b9e0033deaa9f2fcf04f1ded60a1da9af1",
        {
            "_draw_random_regime_ids_from_scalars": "4809874dd42c69c5b82fac0c0431efb0114a0c1840a6ccb69767b1548c3a12e6",
            "draw_key_from_dict": "6584676a7941e93eca30f2973e68382e1720be851481dfedbcd748928c08335e",
            "calculate_next_states": "b5197b5a7f3428fab3347f47267a673d2c301e8fc447755defe5df8968bd381b",
            "transition_lottery_names": "101797678aa450d3a47396b1316fe88b5e05a7fed54299522d66c7db0ff12e8a",
            "transition_random_addresses": "82ce999b1373fb574d1ae9d76b59aa833d71b5ea168d5f44402fbbee9161fe26",
            "calculate_next_regime_membership": "ae48f2cd39ab4bd8f8a85a6b92a2e7476cd9b2dddc5d9640725f81695ef08264",
            "_update_regime_ids": "f7fb09df8b011ecaeea9e32b61fd42449afd02c9fe28f009fdf2f5c10a40ddf7",
            "_draw_random_regime_ids": "d89e3d5fe18923d9b1692bdcd162d238fa81631d1797fc0a7ff0c86da739edaa",
            "_advance_states_for_agents": "874956c2f54b0e520e6597b675a820ad21e431a2b5c667cce6adbb8ff3675099",
        },
    ),
    SIMULATION_RANDOM_SOURCE: (
        "c82a72596eaa1e943f4ff615b7f9c327630964cfe47e8435de1810fddce32c6f",
        {
            "canonicalize_simulation_seed": "62556f98e8d54737ec34093b41df16b82552f4017c9501fc128d0fbe46e23e2d",
            "_generate_windowed_simulation_keys": "ff4b18ec6eec8e40b9a319227840bd6016461b740c37918822ede88bc622f9d0",
            "_validated_chunk_window": "97dea3484b1378f2840a24069eebc372a2ef93cfe79cde10f62fd70240bfbe6f",
            "create_simulation_key": "b6d944c0de6addbd8225fb4cda454fa909414bcd31bdbbea70d0b018bff045e2",
            "_create_simulation_key": "4f02718ef88cd1b79d8836d286b3c10ab6bf5565332b70f9272f58c697849810",
            "generate_simulation_keys": "d4b26931322899cda0341fbd266b69357c047ac1ecdf92192552b8d14dca92db",
            "_generate_rowed_simulation_keys": "ac186cf35d7e47a0439457980ea6ff3882ebce363ef56420e9ee7faee3427e55",
            "draw_random_seed": "b4251a46dd31d6ecb0ec36c04cbf49b0b0ef1e8a15dda9d27021ad01cf772ec4",
        },
    ),
    SIMULATION_RANDOM_ADDRESS_SOURCE: (
        "68a65eef9a43181f1588ee63f532215ee9e6f8be1b2f40147b5876e173c1848e",
        {
            "RandomAddress.__post_init__": "7c5ec7cf1a662841f13f96d7f0b80fa1d5184da4f4ea8f0969f13bc477818745",
            "RandomAddress.words": "aebf6dedfc98bb0f7f92816acfde0e63adc9b2bf4e2dde428bbbdacd62a3a366",
            "encode_agent_row": "fdaa7ef76342fea98f1607dfc6ca41566d252007d47349c630f1f92a8bc25b2a",
            "draw_window_keys": "85fcfe5f03b7055f494b67dfe49bef69e38c9bd16eba21941a4412aab8cc10ca",
            "_draw_window_keys": "1a762d39c25d688acf680e8f2ccfa2f09db9c272a4d5927f1c8d9ac38d1cac4f",
            "draw_row_keys": "674c29f04878fe8778893225ef3fecebe2a16e61d8e192013991c42c6c0e797d",
            "_fold_address_words": "3328f1eefb93874f81334bb0274fd5f2b320144e387f14595fd22e68cb4ad975",
            "scalar_draw_axis": "0a89fc95feed8e4c19d65fcc1e4494611d5772baabe6c527ea365cfdb5ab7b1f",
            "inverse_cdf_index": "5700ad059d8d7e0a44451b1f6eddfff0631a7945bff0ad8e4ba4caf075bc3293",
            "draw_categorical_index": "41d59adb457ead50f6c19850dd7ddd240d1c0f27e5009fba3d92dfe0268d5b9d",
            "_threefry_key_dtype": "c6512ca65cdb849501962259aa19d760ead28bc1d90444f20a67bc058a3bf210",
            "_row_offset_words": "01bbf2b851ab832424af5f30af942af716b16eab0cc6cf988b0842320eb2b2fe",
            "_fold_agent_key": "b8d043e617281f8edcd7df6bd33488e6dd2ed98d9f98306bf9a1475130ee2bb3",
        },
    ),
    SIMULATION_RUNTIME_SOURCE: (
        "0857972449bf6ad01cd2a294ebd3d8bf6fd576e462a12c01bf81ee5197abc06c",
        {
            "SimulationDispatchContext.__post_init__": "b96cfb47e402e95537de97dd097b945c690adbb3bfde8802190ee1edb547a35b",
            "SimulationRuntime.prepare_abstract": "c7ec26b24a805d8bb1c5c303d72c0fc47a2cbd6784cbd52da88ec0a1ee7af753",
            "_materialize_abstract": "b10cd41d6d95a16e8833b99a835b7eefdec071ebab44394feadddfa5d4d16383",
            "_dispatch_widths": "8f2da7a77f5d7bf2308009d8c128997cfd5be25fdadfb8b38fc8ff60c15288b8",
            "_unbudgeted_agent_width": "18c357d6047382d50dc55f8692ee19a40759aa200b3f4907cea4986943faaa7b",
            "_agent_slice_bytes": "ebcab715d4c89fbe50823f6650b3ed365cd59de8e6f57f7a2e12fd3faf5fbdb6",
            "_require_abstract_arguments": "a8b11356bf62c6c31f7928441efa4310aee6600dc7a8c9e4531ab48b7a032a20",
            "CompiledSimulationProgram.__call__": "04343111efb4853693f305caef5cc3523d9557380b654b908aaa028ac72c9277",
            "SimulationRuntime.dispatch": "4c758c62209663bbb9a0ca4d79ae6ee32e0f6fd495af478b87f275e090e66eac",
            "SimulationRuntime._bind_prepared_route": "e6c833f5934649755e952e4e9bed306c77330a7bd096379d496bdc9845bec6f5",
            "SimulationRuntime._publish_prepared_route": "27b57dbca10baa620bfa141a68a9d4da014e16c078470aef4968e27b66df395f",
            "_operand_signature": "2b794dbbf2b6902457a04910b7f05c0074814ea39b17b5423733e67e34b9b599",
            "_prepared_route_key": "1f1838e3a849d7f794fe7f3a36ed357fff8dfa94f9330c28adc71679cd9caaa6",
            "SimulationRuntime.prepare": "ca127be8252be88737876895342cbb7aa709c2f5f1e95bd05f64cb87e088f314",
            "SimulationRuntime._prepare_materialized": "2a96d0bb5b8dd4806d015f3fb39c7d0a2388bd952001f23e17ebc97188dd1dee",
            "execute_simulation_program": "97acaa639154218f4b1d6c6e6bfe1b6ceb34d2586fbf11c44ce8ab1d7dad640d",
            "simulation_family_program": "2d6b8cc8250009100f771b6dd897a76f8053a8f17a19b95c12720b6f61a94e90",
            "_SimulationCandidateCompiler.__call__": "b8204083f72b16cda40e8337d3e54c27fd202ce2559d5cf9096631ee9f54e220",
            "_SimulationCandidateCompiler.lower": "f271e1e0247e5966ed1d3ae663a0d79536c0a5067bb8e2c0461a2da084c2d54c",
            "_SimulationCandidateCompiler._bound": "70133eabab3b5bcf26687301eca87c3b0e1b6c1a08b763ed791f31414e53bf26",
            "SimulationRuntime.lower_abstract": "354c72b46444ec53051af3da4b9788c4a9c1157f78206494638e1e7b2a4c0249",
            "SimulationRuntime._publish": "4304ed45e12e7079206ee8895bc347d42c3b35bdb86b0545565bcc2762dcc18c",
            "_with_compiler_memory": "58a8518ea8fe9f2e603012cbb2930826b1b3994a888b0af62482b039365f7861",
            "_with_agent_extent": "2a926d68bb7894686ae89bb6edfe841571d941669dc7d11a1001d6624731e5a1",
            "_build_context": "00994df82677d48211f29cc60b72e8f7c3d33fb3a1e444f536392dcac1f63b14",
            "SimulationRuntime._materialize": "b2ceb9445468838fabadd751b2f3053a17282e4d05a80f9265e7d2f210c90269",
            "SimulationRuntime._require_budget_context": "3141f254916af2ab6b08700180b6e8dd5a0264eb9e3a72d163aed7935c44c1f0",
            "SimulationRuntime.compile_candidate": "342d43bbc087e86763487af671584e078e9ea163ecd25c20ff0cbd2531106a6c",
            "_CachedSimulationCandidateCompiler.__call__": "ab711f9d7f6a8d32e2baf96a866c93e258d9ec9333c4a003f8dcf9f97fa8edd1",
            "_simulation_memory": "172b40d9e1d49fa1dde0857f255a3c313fe3b7edff67c9c6043649b137a5b778",
            "_SimulationResidentBytes.__call__": "de67200db3e809270323e20cf2b249956c7c1d4873a3e36eefbae5dae0b995c2",
            "_simulation_lowering_key": "2f5fad2fb3807f4f03f3306f520e56bc353ee8cc1d89dd3c522df1d604e5ddcd",
        },
    ),
    SHARED_CACHE_SOURCE: (
        "c030919a746750219199035298eba174d592fa356302d842ea8f9f5cc7aa1372",
        {
            "SharedCache.__init__": "4322dc31d48216b496f1bf63f1d79d0a2cccf97a43e290a2cbfa877bc3fef3d7",
            "SharedCache.__len__": "316ea23fb6479ce23b493bb3fc7ac164d69804d3324f6d8ad9362488ddc31d52",
            "SharedCache.get": "3a8ec0eda8a32a5f58adab50bea924f297123009559e30d1798bfc77d0b547cc",
            "SharedCache.get_or_build": "41c0dbfa0eb63cb2e069556abd7128f355f2d0e60bbe5d8cab5e307d5365fa7f",
            "SharedCache._is_bounded": "a7c33229c35095a813337d05697e40632a0e695902e8aaa200cb2e0546a5f667",
            "SharedCache._keep_as_most_recent": "1043116e1d036ffc61d383596b171312cb1f5fcba8f75b46fb1c474d42878d78",
        },
    ),
    STRUCTURAL_BLUEPRINTS_SOURCE: (
        "a53a230dac0193d0004b0ecc66e8a7af042ade1e3a18c7c3ed4c89bf6c1a5ad4",
        {
            "empty_structural_blueprints": "d79cd27ec7857eaac8f0ecfaf18f0a034b85d7c2c5846acda5a24669c18e1f10",
            "abstract_schema": "23a917b4a02217e7e53ec70c1d6d97aefe8d13c1b24fe5d1731978b0a02770ae",
            "_leaf_schema": "a1fd23acbcdb39f494689f82b6599a31c572f853dfc5c73c4568263b0212cffd",
            "frozen_policy": "c2c6ac0e2bc345520162f4c4ad12a37b92fcaeb78d70a2113704b687939c99e6",
        },
    ),
    SIMULATION_POLICY_PROGRAMS_SOURCE: (
        "8478c83e525fae96b34274e179e7fc10dc5fa3d8b50f74284bcff99849f4af65",
        {
            "ReplayPayload.from_policy": "072fa7c8d2493a7617b1e4859853ae5627745f0c36d3a6c814fac0e3ffca06cf",
            "ReplayPayload.restore": "ab08fbb7fce67f6a010afa3691e4347fa51dceab576684bdf0a1dabb4a56bbb9",
            "_flatten_payload": "619018564223e87c190ee04cee1b72204d2ccdcbcb8e71279f7868daa191edbb",
            "_unflatten_payload": "f243d306f488906518fcb26200201c843bc054b0bba08cda106e9d4d07864e9c",
            "declare_finite_replay_programs": "40ef832df4b6f663f5da2dd1ea6c0cf5db9336f236981b454de611e2d9d749a1",
            "_program": "24b7c93013b210f4d4ae2b5736745811ce0352bf3a7fa7c119b1ed336b273121",
            "_policy_reads": "69d0c83ed10741f067a47ca0947474d093e3132edf7d3a994ed7ec0179d6ab64",
            "_Prepare.__call__": "b1fdd970cb4495c82873d0b03ce7592a4a15b6fbddd4e77dbf0d83e286c6fa9b",
            "_Rank.__signature__": "86d2a66c3bdb1d622a42efc8491f08324d2bea6bf53b2f1e946be32b10ba263d",
            "_Rank.__call__": "4f38fb4cd204e8c4d2355db42af0f82fc921daa2e84d0de811a2a00fb0da8e62",
        },
    ),
    PUBLISHED_POLICY_SOURCE: (
        "13ebaeaecddcddcea648092c2d4894bb5c5e4986fe069b913f6c0b6d1f06ef5e",
        {
            "_flatten_nnbegm_policy": "ec95b9d05ff99ba425129e467c7751b0d67cbf0c563bab936206e2d9ae505634",
            "_unflatten_nnbegm_policy": "375f4c3ba738a8f2c347220be3babf891f99e20e420cd11be2ac5d567287ab9d",
        },
    ),
    MODEL_PROCESSING_SOURCE: (
        "c511f4e76e00cf16e4bc066c3d22351c3784a108b8f2152e8d878d90380b18b2",
        {
            "validate_model_inputs": "ae6c648ed5f57aa27bce633edd6c37803cfc2022a2b7cc4a0fff49156edecae5",
            "_validate_borrowing_bound_routes": "7fdcac63d307aa4a92a29095996d6e8198737a9725cbb91fb234e6a01e5ffb67",
            "_law_phase_varies": "ca7d2130332955de5de84d6bd97787a586d3a7ec1a195021552053a61fd40dbc",
            "_is_solve_proved_post_decision_lower_bound": "6191cf4b491d93f15e80ff165409817e55f6915802e895a0ddc102016f233a44",
            "build_regimes_and_template": "7299c4777e120695c6d11fb75bb2fc55550797492cc00f772acaaf0c8fe09479",
            "_validate_callable_borrowing_solver": "d34e8f340ad91674ee11be71bacda09a5d4d539c8a8b879b6dc019689f784c33",
        },
    ),
    ENGINE_SOURCE: (
        "fac2016c04baefd8a98daa0ae5415d0f80f85d92bc601cf5650152eb5a1942ec",
        {
            "SolutionPhase.state_action_space": "321ff4244b55e4646115ed05991ed9e96a078f8bf23c2abd0ad883f8113714e2",
            "resolve_phase_process_grids": "0a1e6b1102e78a5e12d0f7b2151d3012c74d67504e8fed1633eb1ddafda71ffb",
            "phase_process_grid_requests": "f229c972a8c3317ac8bc3eebaa17757572b51105836fc599a02f4fe9f23c3921",
            "phase_state_action_space": "7f3daa3879d55de47d830d8a09bf8424c415661306f87687ca4f3925dd8caae9",
        },
    ),
    EAGER_STAGE_SOURCE: (
        "2e18d090fef78cf53b93ebc0b99c392cc8530eedf53c97783ba2f9dc5d123789",
        {
            "_abstract_stage_operand": "be8f234f2e3838c23d2120c3e66d7a39bdb553545e091f9a09533cf250164b86",
            "run_eager_stage": "2b2d5ff3ec18ea2a5176d32a47c4a7dd0d359c26ae63cc7abc5d1e0cd3f0e5fc",
        },
    ),
    SIMULATION_COMPILE_SOURCE: (
        "6393986e1b1a62ca93939420bfa766d9c6fe950f29fb584676f50b04c9047340",
        {
            "bind_simulation_runtime": "a41c84ed4db6333314578da14e5bf1e44344a34d46737bb72fd685e1f5cec93c",
            "_agent_devices": "880297c9b7db0cad3a5abcb8972e5388edd4d8a03a92d6e40f5855e11d5f3881",
        },
    ),
    SUPPORT_DIAGNOSTICS_SOURCE: (
        "903db4522994f2861535162e9300a1cb92d2d99ffbf73987d2608f4f6014e648",
        {
            "_emit_post_loop_diagnostics": "01c9436dc8b467e93566ba6dfbe27824e10579f4336a038918cd95e3c947dd0d",
            "_raise_first_nan_row": "89663ee5e8009b6c5166438a7268bb1f40782bdeda4b100a8f063b6c9e18a79b",
            "_raise_at": "daee2b6418392430614017aad55de544fcad505a4cd98462ad88d751c27ee42d",
            "_reconstruct_next_regime_to_V_arr": "bff0483e59625a4664f88f249e92692915852c66c7e92b45294edcd81be023eb",
        },
    ),
    SUPPORT_FINGERPRINT_SOURCE: (
        "3f4d78774b65b960020b666cdc3a49f69d6b7a87fba923758bf0010cadb6e9e3",
        {
            "fingerprint_solution_support": "a259cb359860aa065384ceb929f288e7ce28f2a258a53ed97299b0974110dffd",
            "fingerprint_model": "4dde88170fcfc4043e6a624a100e2947d983dfdfb6134e9542a3dc85d0e27da9",
            "_grid_support": "b610b8026f8631f777bd6d8f1071bd61e686b7d115a9a49f422897444efd1ed6",
            "fingerprint_model_structure": "f4420e9d7a6f21eaa4068852fb248cb8746513650cff7ec09640beb0cad5ebd1",
            "_query_semantic_descriptor": "8e143e4e8c551103472d50f32f707c09bba92a7b9e3f9d468e8f52ba772bbedc",
            "_project_user_regime_declaration": "8196fe1bdcfa104327f418121a60fa1b78d0979f5cfe93323e634d8092f16fe7",
            "_semantic_fingerprint": "2764e8f1dc4d1070be5f06704bcdc53f510d97e4087d650be6892db7670c0910",
            "_SemanticHasher.visit": "36ec076cc7a3676ad11f6cfc631dd101157710749d458dda4cace041d09ec38b",
        },
    ),
    SUPPORT_AUTHORITY_SOURCE: (
        "1a71747ee5b9e303a526157d449b041ae50734d248e74ac85e9d89346949f23f",
        {
            "build_solution_authority": "7df679f007de4f564f9a29778dca4a560dbdaceb1c1e860b3eb74b39dfce0070",
            "_validate_model_query_spec": "3422bd510e91b8961882e942570bb8a04bb03f344993a4a1a7abdd12b3bfbbb8",
            "_egm_carry_artifact_layout": "cbb4ac362f18ff2f27032e629f8b9a9fc3f776eafe9309deb9b23b568e7f68fa",
            "_query_leaf_axis_names": "ac9aaa5fe522d5046519bf475b2eb9b08f5897d86ce3749eb4694783a937606b",
            "_declared_carry_row_state_names": "45e50aa2a6360939f02a42c94185aab010295c59494543ffc09f6a10a2981609",
            "_declared_carry_trailing_state": "f8e52600c90477f250be83772b04c3fcf49800c0cf506a22a01671f886df0f37",
            "_model_role_axes": "5629eba833b992cb49886d25c23dfde295a3f457de846d84c026976f6ef3bd4d",
            "_validate_query_policy_budget_authority": "a3b11959f771f0c3f5f20267602f537d46af6d678d932d278a7b9759bc178ffd",
        },
    ),
    SUPPORT_PRECONDITIONS_SOURCE: (
        "a4636b65765b6409303d0f9d4c3e5d2e9aed5bf1a49c33f349abb4bd57cb3284",
        {
            "check_pareto_weights": "75253655c0676640eae8e3b670700a0cd73132db064b93da7f4f56d87b8a435b",
            "_check_one_regimes_weights": "8a7c0661f40fc5652d26ed11eddeebeaf87a3dc2ecef67dcff3a13752592fb78",
        },
    ),
    SUPPORT_TRANSITION_CHECKS_SOURCE: (
        "aacc5ad0413a6bb8a03265a28c0a92f4e3ca30cb9365ae823c2061dddda33322",
        {
            "_ValidationSummary.state_action_space": "82afe54fda266c358fd4e11d987d8f18d867e6388aa2e513b56cb32b0772ec34",
            "validate_transitions": "f5e6eb4f82328f325417b6214b68e991f592e327a5ad037d928b544ac032a984",
            "_validate_transition_sequence": "8e1d398e2c5d05ca083f44d111ca63ec3484a3edc2d61b3bb752ca14e93dedfd",
            "validate_regime_transition_probs_all_periods": "f6e8f5c5f140dbafbba9d6776796175ba1ddf664eeaebef72c6f2c546781188a",
            "_validate_regime_transition_single": "0ed97d4f4cd3412e84b968a676b5bdd81c8a5c12fb68b190e4a2d4eae9c6d8dd",
            "_evaluate_regime_probability_law": "e839f1d364d494128d929f4acf288fe59fc773f7b01d5fb857a3fca83e95043a",
            "_regime_probability_law": "06a800512735cc14956e646ed366b37daa117aa80a4cbd71dc44f7a0df5fe018",
            "_check_and_release_regime_probability": "f287f5a5efcc3ce8dcdbaf640acbd10b66c5977fb481f2dc9bf151ba1c127d91",
            "_validate_regime_transition_probs": "0bd0472b93f0d87142145b71b348ce825ad6907c62c10fa93d033a101b1f2210",
            "validate_state_transitions_all_periods": "469e9f049b0225772f81022c433e334b4fc96e05d7a25db435f65f2127fa5e37",
            "validate_joint_transitions_all_periods": "2577cc4259e9a6038b3278568b36b899dff491db57d953ae2fdcc70930defa7d",
            "_set_transition_outputs": "aa28dc2131c83a150658eb520126ee885a119a2f4baeb49c3a2aa169e6f0b2a2",
            "_transition_owner_tree": "3e6e2b1796ba206488abba468b0c1f13f6c112de205d719ed71972134e77d1b4",
            "_validate_joint_laws": "36c55580979ce69530e9e53b9ec98ecb6992bd25a9993005995b49649dbdeda0",
            "_check_joint_support_schema": "68d988156b339b8df88d3bb0245c766c1c37f33e8f1dfee662cdbe3f280b96db",
            "_evaluate_joint_support": "c1c92527187364d684eb2d1283f61781263c44ebe90fa86358ad0ea5ff5ca9fc",
            "_validate_joint_support": "25faa9c82f2b9185173296c7b3ceab24fae60d041988b82a067a0af37c3ae247",
            "_validate_joint_probabilities": "244f62a95e8e5a2c63e95d3f697410573325027e0084c918ce33e879bfabb48e",
            "_evaluate_joint_weights": "7ecf2cda22cd9f5dfb0e9604c9f7469cbeed04d52a2c033e0ca23d1e11a17b70",
            "_joint_weight_law": "86565fb6b4bc52326d4ea2d1132cbd77e26b5a4acd5c56d4ae12a869e5688b21",
            "_validate_state_transition_single": "3d9c57244aef3e7a392be769f660c1351e67eda42abc28c2147e69ec58b26052",
            "_check_and_release_state_probability": "f05055505e49f28e4620ffa309ea4f3e0e2196d9530cd904ed76336ad6258ff0",
            "_evaluate_state_probability_law": "026cbaf62c26895e9886757d229b299f238db074487dae356910cce93a7288ac",
            "_evaluate_admitted_transition_producer": "4ab89990e83e996c10836bc52ee01413858888a7cd321bd4a68d84e75664f664",
            "_state_probability_law": "c8c288f919175d2e561fd3579b860b4753006ecec94a9544e8f52d903c100957",
            "_abstract_transition_operand": "a4290311be6ca87e12187372db5634d89e973c8ef5c6e691a777a447ac864f8d",
            "_check_state_probs": "5f317fc6ff12dba9aec08907d5307b1aa9c9dc39a3c15dfab66b5757c1a70275",
            "validate_off_grid_transitions": "ccdc5d5113934d4b0c1cc45da60b1906381364ba50335ced009a550a5f1fa059",
            "_off_grid_target_counts": "2f200959c721dca52dd5df85dd53a0f81ac625a1d2247ee136f00d3f5f24913d",
            "_off_grid_consumed_names": "2e0c0012b1722898cd67c5fedc3297309f830718463c8b46383ff4e6eaf71525",
            "_repeat_off_grid_counts": "4bb82fe0825a53ac4e02ff0457a0bb1e7945e761264b4343627e19562cdbc5a4",
            "_merge_off_grid_counts": "bfdddc9431efb82f6f51c1227dfbb53cdd1980211cc2f449c173e43353e9921e",
            "_build_off_grid_cell": "ce464e6a8dcb95312265021df4b42e1619a0d7b047045d793c99bcae19f3ea8e",
            "_OffGridCell.__call__": "de372b591f14da494bcfe47183e32ed2b57c6c167bbb14fadb19c5f2321e0b8a",
            "_off_grid_counts_law": "3f503ef1f5a33525b231cbc671217d53766e915953e00fbf114513989a1a5662",
            "_NamedArgumentsCall.__call__": "68e86249169205b7367075ef8d2f8923c92aec228957838fd9c65dd484e09495",
            "_GridPointCall.__call__": "164e0f5acaf117bbbb67418210cdb8b804df69433abf9dfe3aab1da682167d99",
            "_off_grid_block_candidates": "9cbcefc83d601e8c938079db0990fae34827c33167f5f6394b6f8d335d46fd08",
            "_validate_off_grid_bound_status": "0726d668b94e6c47085a65e74e7d316b09266a1022b200114e0a89d5a15f8785",
        },
    ),
    PROCESS_GRID_RESOLUTION_SOURCE: (
        "ceefb9c0a4d16a373ada3bbbdbd415eb71df4841b3fb71034d89081c397e57e1",
        {
            "ProcessGridResolver.supports": "fdf21cb73f622642fb3e1f27f243016253fe80c68a998162b0626db68da78835",
            "ProcessGridResolver.__call__": "bb2e352029c3b97b41c462887fc5d21878b8e4314407c61e1ea01bce2d252b8c",
        },
    ),
    UNIFORM_PROCESS_GRID_SOURCE: (
        "3d83aa42742499bea7e97a2248a4fa30e8ca28fdc91c44a0232a397439c9d1a3",
        {
            "_shared_uniform_operations": "316b5c7b1c0fe302b92015edffda8c038d8c9803deb11da75f11594c9994b7e8",
            "SimulationProcessGrids.supports": "2a613306a345bd2f13d3bf207191dfaccf84d9cf3276fc19f04a12f4de87960c",
            "SimulationProcessGrids.array_roots": "485ff4ca2c2a52daa97063fcdc37f4bed863cc595340fbe59d2b6a1d6bb97dd9",
            "SimulationProcessGrids.__call__": "8e11db79974a752d84a9e3cf6117118a45c5ded6b9c906997abad5bb9cea2be3",
            "SimulationProcessGrids.with_support": "053becfe5053487b8e70d55eacd7753cc136f61fc428c08097b5031c394ff193",
            "SimulationProcessGrids.with_seal": "fba92b542a8b9cfcb7ad3921d929b7970726dcfb515fc7e6fb56befb96793441",
            "SimulationProcessGrids._produce": "c42858733f70bdffd674dbd82da0ed1e8b0eee7e226771fb5a9320433da56676",
            "SimulationProcessGrids._snapshot": "786e4183d1929d5b916e08048bee215fbacb90c275b934bf6d0bc835ea1ff0c3",
            "_binding_key": "94d8441f7547243502eaef0970fee9bdbb71e211f76f21dc4e50ccc3151cf2df",
            "_support_key": "a7c722cdc2560b82561fed56dc25c6ae907c1272b7135e4eea59569754da5070",
            "_uniform_parameters": "06fe96e1f19a0b1b2dbac46b6f8c7c7e3276644164e6191fd7f7f17d20678e60",
            "_parameter_bytes": "e6fbe1d40eb687b81e1e96a699dfb5238a97692e2844a14b8cf36d681b27883d",
            "_compute_uniform_grid": "6fb1b28e7d3ce1f7ab3572940c18040a22ef1492d6f80cf759d7351a615c7525",
            "SimulationProcessGrids._produce_normal": "568f2df7d8ff1a6b3fea547d19bf317e9462b401b4e5e0d8eae8c84f067a151f",
            "_normal_parameters": "b507488c0a64ea54848a33c6f454d4c573f8bcc875e2a875db5f72ba966175da",
            "_normal_fixed_identity": "5f1b08f7c551d7b1ffed2d370ab34466367aee7455bca9eb50fad81c6a473995",
            "_compute_normal_stage": "0bec24102f52e6eaf8a4e672f11fc45cfe7a02e7bff5a2d8a7c2203d2006a966",
            "SimulationProcessGrids._produce_staged": "6b7b310a75adcc3934dd5b95bfbe767feaa4c43d4842adaad24434e27983be65",
            "_complete_process_parameters": "7cdbcddac4e0412c5564a2bdc3f16ce5514399c56cf651ebd46f53aacd643f59",
            "_process_fixed_identity": "2dd872974beab62c61ed23090bd4def6a6c780fde4eeae9c8488ac7d34638e67",
            "_staged_parameter_is_weak": "fb5aa8b423c09e9db945ba30650ae60dbeca027aada48a5326fa2b3d9bd93097",
            "_trace_process_jaxpr": "cd0ed77a4b4690ddaec51158d7a16c58d0516740ced487a1f1f1a9aebcf6cb6c",
            "_process_grid_call": "83d10a007c1b1bf29ea9191d397d5e431a44a1c4bc98fb8ba69f0f322f51e3fd",
            "_validated_process_recipe": "ef3e60d1538d4261e8f2979b4970398adf6f6042cd79afb14b3ef648a59d3248",
            "_validate_attached_process_value": "f34a42b7cdf284935bd580b7a9fd063c78c6459751fa10c7814a5fa589b7b16a",
            "_validated_process_operand": "c21c1e29abe1daa18387ace0b4db157a695087cf7d3f5de58b24a0ad9ce78de0",
            "_validate_process_equation": "930e60d3f445acadd061d10de67ca5a33ce132912411b363382cede2747c875d",
            "_validate_linspace_jaxpr": "4f1a13d59676100f98e34e0bcfcee22f0b45592f8b0c9d0300e7569fb8a4646f",
            "_jaxpr_schema": "789fbffb1d2a02e834d7f518d755ef35acab9c173d33926af642fd35d2743f08",
            "_root_equation_schema": "569a292747503cce7325b84d63410b8d9682280b1cc0d126068c1b38541174fa",
            "_equation_schema": "ff64a01703ab8e81fc66d1a7c7bf7d8387e7f5e2bab4bd68f4068915723ac136",
            "_graph_atom_schema": "f8b9004dc4f6063a43de91a98f60324baea013af2bf4c7da8e02d4723a8a8471",
            "_aval_schema": "66ebc751728ae701052afb8751d85468367473f4e38332e7b469192a818a191d",
            "_aval_shape": "d4cd6a89638ee6e2782faa6d476c3fe071a2e439f1d8d823bee1e5f0f520d388",
            "_aval_dtype": "4f7ed06701723ea313f1dbd9169d016a1d45583c4b36e8308130b4a3b74ed9a8",
            "_read_process_operand": "b020bdce4a1393eda431e0c8937cb452c7a901e13feec113dea9e69de17aa396",
            "_compute_process_stage": "2a26789eb1399079fccf87bfb81ec58f4e5230382091f03e4b03f96ad604ed01",
        },
    ),
    DISPATCHERS_SOURCE: (
        "1bc0b6b40c9380fd2359ee9b03e8f20771d8cc259c390822c22c5b366432c422",
        {
            "tiled_productmap": "517d40afdb2d457314ec40fc19967fab401460740c41f06c21f1b45361ea00ce",
            "_CountBroadcastExtentInWidth.__call__": "dc69a88a3f0bbb0b74cfb241b8765c0fb7b4ff69baec8a9ff712d8cd166130ff",
            "_TiledProductMap.__call__": "3056328b22fd35663a155bf976a251fd4a4a66deb5ba2d27e52ef567c8b1b465",
            "_map_grouped_product": "27bfb6be2e5d1284b5f57fc7005e684b3e00b8c49c8df6840c4c44d858c99c38",
            "_MapOverFinalCoordinate.__call__": "b7f3ce559165857dd220f73d3af62d6a66fc76104fde795b10c3fce6cb79721e",
            "_map_whole_product": "ec632a3912a7ac3fbfcebb3d1e603f9b50501c22279ab3438f32a90522b25fd1",
            "_final_mapper": "e1d16efd20e7495ad74a6549333fc4e11e0250168f93ec9999ef2448089f7ad9",
            "_MapWholeCoordinate.__call__": "dd05e73a4470f6bebd6165fa2bed4dd751450ff10fad3bc54cb02fc6a4e06d99",
            "_EvaluateTiledCell.__call__": "14842c2b5e21f043c6ed14f725a9408f7f6bbd9611f18fdb281a8724375eac7e",
            "_restore_product_axes": "eab31a67114e1a551e1eb0c3d47b66345cfec226c80bdab67c0dcb5e7c6e02c7",
            "map_over_leading_axis": "fce0aff4b6bdb21a57db0c253bbebe7c7a67448f3ebde28c5f6956a2b8cde6e2",
            "_RestoreProductAxisOrder.__call__": "9518838a668524cf6b069602be7b4444cbbfde38abd41beb7e3720eb55a3ed38",
            "_transpose_product_axes": "f962df4a537f5cf0413c438a08121c3c4777d620672ce7b2ee97e3ff6fd99791",
            "_map_with_bound_summary": "565f7af0bd052d099fbf3240ff947a8b00acfd32e2dc1f69e36637e07ceb0479",
            "_BoundVmap.__call__": "a7ecba1ccdb3b1025d7cb0f92f5323f35edb536b856f152538a39741723def78",
            "vmap_1d": "de5f9b805b31eb44835766814328fd466b6fb26aed3c0d57316bbe5508857564",
            "simulation_spacemap": "7d8cc6ff3080cce35d37fcf00c69c675d586bbb4a02af8d960ac8dfe2186c5a0",
            "productmap": "d113f08d14f98784ff3e8bebe8292c9fe0e439fa238e9e0ab912f9f085829866",
            "_restore_mapped_product": "9bef9b640ab4fc6a1a28437a3f4630706bb71912c299592751c70a25cb2ecd66",
            "_ProductMapBatched.__call__": "7610703135e53880a29a118a05aabba48e1aa491a46009fbce3bc3af20557b4d",
            "_MappedOverOneMoreAxis.__call__": "b00e75b035fd2bd3363756a4ee21d3704b8d214e6328c19feaf7f6fc3bcbb42e",
        },
    ),
    ACTION_GRID_SOURCE: (
        "35458583cdce38e98c03fbf52fec106d0406b4f9f7297b6e079263f467b5561b",
        {
            "PreflightActionGrids.resolve": "71ae45880bcf771330bcafc0b063cd8a0034dd158b0f137b9eb9e87d5a5bb9bc",
        },
    ),
    GRID_SEARCH_SOURCE: (
        "6e10c7619d451722ed1127ecb9dadbad6e252c6c7c880db381c16840acbd2a7e",
        {
            "GridSearch.build_period_kernels": "bf5bc2d13af5e230485c76dd557c3c55a496f44f3492713e3f5cbe49cf3ac40d",
            "_split_bound_status": "bf1eab73f751b67e18f983ee2b97196e0fda5aa6c7adbde0c47b04751f515b43",
            "grid_search_query_inputs": "b2c3fd432d0dcb33909ff8f8bca4c259b7ed040e8fead9056841cf55713e9843",
            "_action_partition_mesh": "4ead8287ec14fe7225e4679497fe6ec792664bfdc894a0e0f53d814595c91165",
            "_classify_action_streaming": "4b287486e7a515e4298a1a28a25bab6d7b03a80c37a0a6397dd6e22c95371bdd",
            "_select_action_width_keyword": "0455f52bf08a99412f4143fe22f26c999f6364df77200c93955746c666f07977",
            "_select_cell_width_keyword": "4153e15d4509c2d0e8a10acee35e0fe513f0762ae24214437c95374a61910416",
            "_select_width_keyword": "1494f21ddcb9ec48c6b6c95047a68bab6ca9f4d096f333c16f19c09bccadbaad",
            "_edge_reference_regimes_for_targets": "febcca89f78d7c0ace63c81277490c36f858b1e9a17d8dd5ef738ae6c324ea52",
            "_value_reads": "6ec7fd3b4f2d28f6752eac0c10eac6fd2a8bd5decef1cab8aca1c09b5320ba49",
            "_value_read": "59d9c435631c85d62da5516d4392f2858d56c4ab8d3f8f9849b3dbdd4c4aa727",
            "_GridSearchArgumentBuilder.__call__": "5c6b65e9a84f7c319fe8e9fd4d48b8051e3e1cbc1d5a73b540392e9b26a745f3",
            "_GridSearchArgumentBuilder._with_edge_substitution": "6a6a1d562b200737446efa05a058967c04ea4c80010b0709309b100664928edf",
            "_GridSearchArgumentBuilder._edge_reference_args": "cba9e609ebd76eb64040d1fccfcf290ce7249dcc4475f462f1b2568a0c3e815e",
            "_GridSearchPeriodKernel.__post_init__": "587faee8f5ed4e41c36b1801557ca6afcf21ca11c255611cb1f66b8af9540b11",
            "_GridSearchPeriodKernel.core_programs": "35a10a7d7ded6c45e8183a293724f083a2c586f0b0af2c81fc7a0137e531148d",
            "_GridSearchPeriodKernel.core_program_order": "f3ee94d95af6ac3d8fb3f3908b3c7d7d1d4aee962c2167d84ee028c7719b6295",
            "_GridSearchPeriodKernel.with_fixed_params": "e1bedadd35daa868808fa4ae46312c41c8f1d3daa1fda8dd38aaaaa038ec3eb4",
            "_GridSearchPeriodKernel.__call__": "255d5e35313ca1ff220657465764aa6cc845d8d87226ca0c35abc428f390a6e2",
            "_FlattenBoundedGridSearch.__call__": "6994c88bf513d5a1dfb8ca82151a03accb3a2bf5cd728161fadf70249e6639b2",
            "_fail_if_decoupled_route_is_unsupported": "e99ae3d35ea83e720fa28d2ef7c7a6afdb577b8f31ecb593f8f1037acb4f73c0",
        },
    ),
    MAX_Q_SOURCE: (
        "7910fd3b6605376b14024222b9cb0f21e06dccc02aeffbf145f93f2aa1db3bdf",
        {
            "get_action_partitioned_max_Q_over_a": "44cc7889c5b904ec16d3d9cebf827ba89aeba6c085cf663d05539c890f0d572f",
            "_ActionPartitionedMaxQOverA.__call__": "882f6042426b7b9e8afa716a7b8762f0db2a03fdee70c4797470b60dcadb5be6",
            "_ActionPartitionedMaxQOverA._published": "0962ef7eeecb3c31dd4fb7e493d5a096d9398f969594d2a7111714ed2049b99d",
            "_arguments_named": "d80d539f55c62e13607c5d6ef1adf8aeea3d8cd597b2a0e1d45001ca279cac05",
            "_OnActionPartitionAxis.__call__": "d444f66984dbe4a317ba9e1f6a6582396cb14df6d89a76994f875955051f01ff",
            "_call_with_operands": "60617467b6ade9a48ec9e7d17fe07828c76d8b534c770f04bf217bf35994d087",
            "_get_extra_param_names": "835cfde560615567a0842d13569aaa31d5c5830a3bee455d34b1ad50c3310dc2",
            "_fail_if_action_width_keyword_collides": "d633eca6a147a159a60051a2a4a4bc69f08fa76585ce8410cc3056f11823b6d9",
            "get_streaming_max_Q_over_a": "e65b5ac30318f342256b0f6b00278bca836b72c9b7ea8e1c7bc7ab936722174c",
            "_fail_if_streaming_co_map_layout_is_invalid": "69fd261d320f85d65661ac61addf81ee6d87cc19fe0eaccd157b3dc267128344",
            "_StreamedMaxQOverA.__call__": "67ba143d10a5a7e4f5939255b00b56f4f995d6d9d0fd827c141fea2e273737c5",
            "get_max_Q_over_a": "6f0b3c414acb54e1bca433b0a08bb0c0cc3673641e900d5eda7b3259c84ead2f",
            "get_argmax_and_max_Q_over_a": "172aa37349e9b2f37c794b7c4d68ed4d714c4f37e624280b600c8b7d75cb9100",
            "_HardMaxQOverA.__call__": "31739be929051eaad0e1a5d197b7bbbbb8ea919f71773b8b92ff8c5fd72a5b90",
            "_HardMaxArgmaxQOverA.__call__": "4ef9e8ff5153e7b6841dc6d13dd09621d149b393f7e7564536392113626520c6",
            "_SmoothedMaxQOverA.__call__": "291fff400127efc03955ce79e829c152b799db52472af9a45a2b8a49d3dc6ae3",
            "_TasteShockArgmaxQOverA.__call__": "dbf30fec7b0bd8e8d44f38ebf1439a0c566c7b108831ae2588ba158cfde3117b",
            "_with_bound_summary": "c0a119ac265b279281856f8f13f810026c4a5f4dfdc37196d520e6a4e6d0e208",
            "_value_and_feasibility": "0cd7e68a2ffb2c392535b1bc11a8657fec23a1598f6dd237b96e1edc4ef1550a",
        },
    ),
    ACTION_STREAMING_SOURCE: (
        "98090a9191ab7237a6173c8847c3149f0d843142e74906e4bce166035db03a5e",
        {
            "build_partitioned_streaming_max_Q_over_a": "b06c65b2e6382cee3210a485fe50e1b01bcdc9ff7ef30bb0eae6622350eadcfa",
            "merge_partition_accumulators": "19f881b9f5073ff8d5aa49bbfccdd855c586b310b45d919c2ad0b3358807751a",
            "_merge_in_order": "e28fbf4b456f4e5fadd16a2c1177060e7254f32fa58220dd39c3177c16b6bfe0",
            "_fail_if_not_positive_int": "f0d494a0a3efea34bfb897f8f7089421bb6da292ad431dda741161f095622dfc",
            "ActionPartitionLayout.__post_init__": "41d2581118ba5c2eb3410d254752ebba582a4a6b1dd5a354f2ddf7e4163b0232",
            "ActionPartitionLayout.n_blocks": "2b51498c927fd9796497091f30c37116a8172bffb433ab4a1dfb4fc38d1ac84d",
            "ActionPartitionLayout.blocks_per_partition": "a1e219be7b67678a1edb797ac8731bc8b6191e9f004a7d6aebc405f21740bd94",
            "_PartitionedStreamingHardMax.__call__": "ba34ca88facd73840aa34446438b501fb09cbe109031aab0ad8beb7a2179ede3",
            "_PartitionedStreamingHardMax.local": "6835845255b403dd79b2990eec022742ca29c78a1afd90cf88b10a85c7a8279d",
            "_evaluate_owned_block": "3158afd06b517d4319b3b7326a978748aafe41f6ae353eacc4b745b918ddddb0",
            "_validate_streaming_configuration": "3673546d0941f2fc978f9248447322b98902415da3f61105766cc4096a22f08c",
            "_prepare_action_call": "a5df57db5901817d880fc1e53d1816f3ce8bfd4fa681d6d61c3b42e014845e77",
            "_evaluate_block": "4321656d6e8e5f70729d6f0ad2319665ce1682312acc7063736e9906c8c12d3d",
            "_evaluate_one_action": "553501f3de652f4d2366bcd0d3575fd7461646fbe6a302c497d04ad944c97355",
            "_decode_action": "5ced7d60f57f3741da07bc8a3f10fad62951dd7988fbda848db06f0321d21b41",
            "_trace_block": "efcbb97a9a790e581cd20624649a20228fda629ceac2f63bdf22f11417be2666",
            "_empty_collective_reduction": "a49641e2bd5db213dfaf80830815c0e071c1f73f3bd12e43d53b463427baae94",
            "_typed_like": "f4bca6055fea76a17f509f937cd7be1b2bd5c6e2df6d941d7db8e4058f99d43f",
            "_scan_one_block": "6188bffbd34e98c50e35a626ba9d69b4c891ffd6ac5f828f744e40521cb8cd55",
            "_add_block": "07607a4e5ae9cf6a15f7170c2c647ac9b256467329236b5700dc811fa10de486",
            "build_streaming_collective_max_Q_over_a": "1d3fecf415cad8e7f21c55a9a52bdafbed474645a11098cb5101cfa9bc528867",
            "_StreamingCollectiveHardMax.__call__": "831389f647c6c629a5f3a24997ca5d8f76b661384273dbaf72bd7a8ccc71a19e",
            "_evaluate_collective_block": "19e0b8d349547e4a861bf40aa2559259510f82f6a0932974f7f2e1700b5eb7f2",
            "_scan_blocks": "6b3117cd708be59b3ff503f988f8c7ed776705a2ca6306ce1ef0c455f1747ef3",
            "_reduce_collective_whole_product": "3f055eaa7df11f83f9dbc434ba504e3da1ad9282e64f5c016e8424f23c4f6207",
            "_household_objectives": "66f4981f7da94186cbc642d46b8af855878809a730d03c58346e324115d1dd55",
            "_start_collective_reduction": "6c14c52ebb5f462c67facac4ef31f402dd7a66a642bc9da107044916a2493ba5",
            "_reduce_collective_no_action": "d56537dca5706d3418cb66b9f4ead8b5193b50bb8545a4a5e54b3365503c92b9",
            "_validate_collective_scalar_Q_and_F": "c38346031147e2c2ea9125885d30bfd785aa8fd68a4242dcaff37e653cc1323e",
            "_validate_collective_block_Q_and_F": "00d14eab20cc78cfbaba624ffbee889362995c6b62d689af4c0b676fd98f575f",
            "_bounded_hard_max": "f2f50d192fc54cf0927d06371f1b781402b482f8be41644e2e8fe0110c522184",
            "_scan_bounded_blocks": "e6002af2bdceaffc2c3485cbe51910f21516a550baee15873cdbc863155b8ecf",
            "_empty_bound_status": "de631fa28d4e1f805ba332dac2e5d76a7fdb1cc28a31dacaa23348f5c3fefebe",
            "_empty_query_status": "e6d4dac4a3b03918609a0aad5dc35a11f56df6e1dca05d207635bf1f20725083",
        },
    ),
    ACTION_REDUCTION_SOURCE: (
        None,
        {
            "HardMaxReduction.semantic_key": "c0c091ceb3a286c17e7e273afcaad3f49a50c3d52c82aab3c0e1425cfe49ef33",
        },
    ),
    FUNCTOOLS_SOURCE: (
        "e168706a38a7659894e2f3a4d5842cf5c2dada670a577028a8061e8d04e4552b",
        {
            "_split_bound_arguments": "56e3145ce92ea2bdc124c5f59bc10d98fc421284db45a642755e93ac57d8024f",
            "allow_args": "54ad9a347b173a27e62b2b53dc70ed5e475ea07b9a74a45a041a92f3a8cddf7c",
            "publish_signature": "083da22b2590f514ff649e09caeab607c0a821c04f1feaf82b793ec1c4f50c9b",
        },
    ),
    INTERNAL_OUTPUTS_SOURCE: (
        "ba96816c7eb062b98ff9ac9745e24989dd59e66a358650d653cb8414be460cd0",
        {
            "resolve_producer": "6d71c36c1ff9614c82d599fafb99715f9b07b1c5f1b884637bb14618c4b921d3",
            "assert_width_invariant_internal_outputs": "2f41b59ed0e642fb84034254b7ffb5f87bb20b43550308eaaaa902529bf3aa08",
            "consumed_producer_names": "2faaea97f4d8ef345c163d54a0b56a97b3197aa3697bb3e05ca99be83df0406a",
            "internal_input_templates": "d32a0156a777356547ac103eb353f18f48e5de6ec7c88783d7dfd9e8034de46f",
            "_select_path": "8fca73525a105c81006f901192bfed50212fe615f8e584bf1acf122a3991ef15",
            "_leaf_signature": "659bc48f0ac9c787ed1b43fc9b71d6b763bfb9f05748f137aee07e487880ba2f",
            "_published_signature": "9a83a5dd2105efc58828cef952ba13e8e1f46fa48e63c82a2f66fcfe9c1adf2b",
            "_tree_signature": "c57a22c6b9a853efd207b0af69dba6f2fa02498402ea6665f8d05df52b4dc0c1",
            "assert_internal_inputs": "f8e09b0b5e77733e422874114bc5b500a688ac2417bd20e1ee5f5d557f14c7cd",
        },
    ),
    COLLECTIVE_ACTION_REDUCTION_SOURCE: (
        "b0a654082b8358bbfeef47e9f1690e372252fad4ebbf3e4a47677712b776e0ad",
        {
            "CollectiveHardMaxReduction.semantic_key": "70f3bf2b0b0000c9bd37983f2e77bc56ad164054638655da60d013aace308489",
            "CollectiveHardMaxReduction.initialize": "a5ac81784f4f21a1ac4d1f4417a2ed443474971016bcfff5d0215c8c0cd11958",
            "CollectiveHardMaxReduction.add": "578cdba074c1bd2989a45dd072196c9526aed157fb6cd9ff0f5bee28deed556f",
            "CollectiveHardMaxReduction.merge": "d4a8122ea62fa709b2ec39f89feab8242bea6dd0a778bd652ea5f0523bc4581f",
            "CollectiveHardMaxReduction.finalize": "d574ffa1935187990f775ba527ef89a69f3f8151f6a5c7396f1fc736bee5b8bf",
            "_validate_block_shapes": "50df00f69c648876039c01da5534032c7b8ead6b28e8e47cfdcc86657299f285",
            "_winner": "2786db7a9f3c9dd51fc91b3e04c6b50a65f4a1a306b655aa8d7fb3240d72dbcc",
        },
    ),
    PROCESSING_SOURCE: (
        "0908fe4555589c6a90b6c7be7ca2c49db4f5f209d6d22f8f0c5474ab111234d1",
        {
            "_build_per_agent_decisions_per_period": "34099c634ca5cb93273d366a3a72a5037a2041cae86204df70307b4902643a24",
            "process_regimes": "c4e5b448891c788925f00434daa29530d7762016f850f928c95d0fd7b970741a",
            "_TerminalCarryPeriodKernel.core_programs": "6a02536a92cdea5cf2dcaa11761cc505805db4d0668d6ba13793016794c16ea6",
            "_TerminalCarryPeriodKernel.core_program_order": "2d5dd04a4307ec43c3bab691e125d224743001a7cb10ed21208e064c3d664780",
            "_TerminalCarryPeriodKernel.with_fixed_params": "8faef2583ceda6e763b5db4283ee97588c512fde428adcdcf4c2698cb2d47bb3",
            "_TerminalCarryPeriodKernel.__call__": "70ca98cb6af1210085a13236546cb730af284b9ffe69985fdb632e691c640b2d",
            "_CanonicalRegimeBuilder.__call__": "5632964f8d877d6b8ca1f1ba910d3ea39d02435b3f3aee056b1525ba26982448",
            "_prepare_scalar_egm_query_models": "1e12b31f6da668e0b34063ec0002a2621018d474f6d68878fd6491fb5fa98684",
            "_fail_if_a_declaration_moved_more_than_the_kernels": "3ebc4016ea51cf464d11730c9a9dcdc94db94eaca371c5559f57528f716a868c",
            "_fail_if_a_continuation_demand_is_unmet": "85564bf3a1fdc7423d5b6145a442182ee880f716ea7669faa5f1381aec2ac962",
            "_process_regime_core": "b5b080ac786022c68b2c713a44f0cd574d85e27683def73dc39f615dd5e22e20",
            "_prepare_dcegm_query_models": "50c56616977a834af83bee06584739b0d7f257c969d1e0cf6103983cde6a9e55",
            "_canonical_constraint_routing_inputs": "4cf45554079ab34c1c43e987467e5a769ab4683c1a22c924df095f33d7391c1f",
            "_prepare_nbegm_query_models": "b8a48a6d3f1690b55eee56f6ca7ae90cf1987cb63e7c845702761138827632c7",
            "_nbegm_evaluated_query_predicates": "03fa7b0248ba7b61625d8b6958ddb12769b33e3ff0d8af796662aa172dd59c91",
            "_nbegm_query_evaluator_targets": "8e6756903b5ff1fc140c75a7618fd2b4cb6737ba875ba2d4d0fdc18487eeb3f5",
            "_nbegm_query_function_pools": "82f7694ecb3f5c9011b98bafa5cdca1972c11095dc62880c1456e0fd06a45259",
            "_nbegm_query_row_state_names": "629208a8e48728d7b0f0238ff9c872dc15ebd674e3cecf3f1e7175c299a1cb7e",
            "_solver_with_query_authority": "2dea0ea04d26161e9f329a4814217259f2ae47e554997c5cd33da5dac20597b1",
            "_build_simulation_phase": "1905c611345f99c10ae5a6fe408fba790919e35c45b59e61c94647d7b2fcd4f4",
        },
    ),
    SIMULATION_PROGRAMS_SOURCE: (
        "0e9328986ea0aacb9b21b6804e796a0b76b316a1b0eb5b50ad016d5fb5d757e9",
        {
            "build_simulation_programs": "65ba552f18fc39af63fdde06a8517d055c7923e1cff10e25d17739d9ea26eaef",
            "_decision_programs": "e6a5018a3b2423ce224d3de53ff770632734bc91b562169d55ada6483b5db5d7",
            "attach_gated_simulation_programs": "ae07873323dd063b6af265e21027239da4291f4fd47b6ed729cd19f0895b0c7b",
            "gated_simulation_programs_ready": "308b1c643f57ec801fdb51b314008f81a635b98d4bfe182461a130e667ed9407",
            "budgeted_simulation_programs_ready": "10ea1b79cb258dc45fd8541ae0fc9b4dd08b92045fe25fa61ea3a4e69cb9f4b9",
            "_GateFoldBody.__call__": "9425f068b069529769941295bee2f561dfb629fc600e028b47b4b547db691508",
            "_GateRouteBody.__call__": "f551d7826fe49884dc2ce7034c9ed0677cf26434da651bc34bddf82734a968ff",
            "_fail_if_the_streamed_reduction_is_wrong": "74a221175b5682ca466fbb12c3216e239bb63c4d75b3105530dea380b885ef1c",
            "_decision_agent_arg_names": "e7c9653e77e3ffe9053932a9ef81c2cdee4674ac43351cdf2daa8477dd2c2024",
            "_decision_value_reads": "069f9dab9849044e34f929e707e34059f4e66039b37808b31e8bc6e4e231e9fe",
            "_decision_body": "7dabd8a5b5f9fb0f1b117e10b5e64cbf6c6d29478ed25333e5d583a0181a2d80",
            "_StreamedArgmaxQOverA.__call__": "d2710bd55f78cd9803f2b1d980f4014d278cc375f8c14fe0a8e18a689fbfaa98",
            "_StreamedArgmaxQOverA._household_fold": "8d2cd2672d08b8ef88a0e828f3a7ae0f7fabcdc05e2c2f3f734f65058ce4456b",
            "_AgentTiled.__call__": "f5ef85602ff500945fbde22d633f2e11e52a0027a918c442f738ca6fcf2d0048",
            "_evaluate_agent_tile": "fb60f8b99235c4f41e5281da7f0077ca79b4b47ebc57c52a21d70a9fd73f58ed",
            "_ArgumentsBoundAtDispatch.__call__": "0b577c587974fa0d5712b61aff75fd6d4506827b27471e3ab665e1dec0bbea86",
            "_bound_output_roles": "823b8809f8cd2a694ac899671d6c8737cb9c826470e063e91bb1ecd0ee69824b",
            "_flatten_agent_integrity": "564d14fca40db458600fa43d0a5aac6c381c003557073d6df50e83025974f188",
            "with_kept_action_parts": "f93d736e671658f86844885e533c6f92c81d95a41adc992b1bc83a39e526157a",
            "_SelectedOutputs.__call__": "8251b2cbc2a3fff518f87f5447e4ec0f2eee86c21441dea85000d868e2fd1b99",
            "_decision_with_action_parts": "0f8eb260cb8ee174f5df9c56ee45119170acf3f18ab7f865113902928ea1ab99",
            "_DecisionWithActionParts.__call__": "b581a922229751b2a742686f4b4af3715241337516ee25fd0a361535ee5e4f66",
            "_BoundActionPartsBody.__call__": "ec1a63fe5af1d138489be50a8ac5c254a3870319f5761f3920724a168b41c5ad",
            "_evaluated_action_parts": "053b6ad48eb29fc4249b2e8e8c8bf514255d89b19a6811761849706945308163",
            "_lookup_body_and_roles": "0271573c478072d4a9889144753e896319e6540c6ec7621430804725b43b1cca",
        },
    ),
    SIMULATION_PROGRAM_TYPES_SOURCE: (
        "85914e1ca0ea98201b8c9860614df854c3da457a0d5fe42e62daa238652c16cd",
        {
            "SimulationProgramExecutor.dispatch": "a02476df723691411241c3f7c836e78565c1dfa28ea592341fa3842321ae78d4",
            "SimulationPrograms.forward_decision": "aa2bb88cbe99b6f2c973da8c454ae56c8a5f3dc22e569dac7fed66574956679d",
            "transition_output_roles": "ea62d342c401f48e0ec6e060e2c17addcb5ce3ab6d632a164581fe88e6dd6113",
            "route_output_roles": "afaae051ade2af9feeffa38a183f40fb989ebcabce46dfc6cda73ef730d6cc6a",
            "agent_axis": "9cc1da9cc99b8ad9825ff0e5ced4631b93ca8199c2b3b97b4a6b5129aee7f930",
        },
    ),
    NBEGM_SOURCE: (
        "b4c401b3d1694e98578083722ccf2ffda97871b3c77fc84b2c95123690e64087",
        {
            "ride_along_carry_reads": "afcb467682e3f1d03663e415e3c18eaa11366e4a3ad0a8a2ac21ceacf16af20c",
            "NBEGM.declare_continuation_reads": "5fedd35fb6ad5a8f586976a247d53aebcaeb00e66ab44befcfbce3e87412235d",
            "_with_ride_marginal_reads": "0ee3e0f4eccd7e8c582be1415b24b0f75134895cf61ca2f98256be5d90879124",
            "_ride_marginal_adapters": "3b677da1f13c7cca74ebfd180308fd454331e54c945ccc06a148ab99afab91ea",
            "_rides_marginal_leaf": "787e892d34e384b3427e821b20afafb0c654329ca75854d3830258089a8e2149",
            "_NBEGMDiscreteCore.__call__": "5a7e12a31a0feefa43e2e0bc19946fc788cc32a86b460d2956945cc1823fdc4d",
            "_NBEGMScheduleDiscreteCore.__call__": "5a7e12a31a0feefa43e2e0bc19946fc788cc32a86b460d2956945cc1823fdc4d",
            "_collect_nbegm_discrete_spec": "87099158c1ac1e99593e6e23669cbe60c6bccd509016842dbd0fe3fe4fde75f6",
            "_collect_nbegm_schedule_discrete_spec": "47dba54e5b21dd3e2e50097f99d32638afd3faf9e8983b558dfb83f0b3a49668",
            "_NBEGMOwnedSingleAxisCore.__call__": "0ad0050723d60ad2ce6f91c33e3b29561b3906c1387b0714fffaaa083125ced6",
            "_nbegm_bounded_output_roles": "0504e46af14eae282405ddb8f44cf8490afb1e884841f4d7be0508ef32cbfc0f",
            "_ride_along_output_roles": "26d43216fa49066253b5b427d437fd05e9e715b47e4e2a9ddcef637f68cb75eb",
            "_with_nbegm_scalar_carry_reads": "d24463521c35e03f938b5f839547f7579fa243e4e597f2be949132376f553ea3",
            "_with_nbegm_scalar_output_roles": "fbb42438ffa5a75ffcdcdc300e914dc2944c71884a367bd88f3e3dff34eeaba0",
            "_NBEGMActionEligibility.__call__": "798087406d5de1b85bb4546d05117b1faf5b559d0a6c3cbe109ee521166db85f",
            "_NBEGMScalarChildReads.__call__": "1ad02b22a39fdb6792e99bbb90065f5b06c6f274150555c9b734b42007c627ba",
            "_NBEGMScalarChildReads.read_rows": "488a0287525eaecf32cb304ee520c43ed65b23499a0a8f4e7bfa3b050287d77b",
            "_NBEGMTabulatedEulerLaw.__call__": "f726fb350705d152f0edb12fd8854229cd6dccec2c99f0c9b6c0a1c6839a0881",
            "_prepare_nbegm_scalar_child_reads": "362ea9214744e91cc76f9bb523b532b0ffda7ca2d38a58ad658eb5a960cd20fd",
            "_scalar_conditional_nbegm_carry": "b22c454ce64d8d4e26e857bbeb7510e1b5d9efe010a43cb75c614d5836ac92d7",
            "_with_scalar_nbegm_sampled_run": "96f5d745e2cbf017f8443571c75a23fa961e81a254a41e8c53c550445cbd51b1",
            "_RideAlongNBEGMPeriodKernel._consume_output": "8c573e8712d4fe3042b3df1526cc87f64546437834f89cdc00a97d87cf510802",
            "_bounded_nbegm_kernel_output": "7c11a270bd0704d3efc304d494ccd023dc67776b7ec11f4fe4cbb9789b854b16",
            "_fold_nbegm_scalar_read_records": "d856b44a02c418d5e2b71005da9c440e05402dca13e0b2e14c9b8cf8e29d8cf4",
            "_nbegm_cell_continuation_columns": "12197a6ad8d8eb30cc6cce75436c0b8bb25e647cc2c30c183b18d4e124afb894",
            "_record_nbegm_scalar_child_slots": "a065ae2e57f01d30a90ae18bc42078bc1a7a96e20deddf189857c945c73683d5",
            "_validate_nbegm_integrity_slot_counts": "2f5b243694ba6a8bbfbc8f271e823605e8cc966a4ba3bce2e6bdced26adba374",
        },
    ),
    CONTINUATION_ARGUMENTS_SOURCE: (
        "6fdd6a5f0579f38234a62aca557345a98d0e51cbfbda564603211fdd597f71d5",
        {
            "MarginalLeafArguments.__call__": "7e670cf8a60c5495fc529e2c2046ffdc9632b6ea4439e0a3dfc99a0ab15fe288",
            "MarginalLeafCore.__call__": "b51d1289ee21cac9708b613b6ee394e97279477edf244555830c80de82a30acc",
            "marginal_leaf_reads": "475c99ed90e4d5809c551a67ae821645bc84e9089ecafee591d7acd3d3cd526a",
        },
    ),
    PERIOD_REPLAY_SOURCE: (
        None,
        {
            "replay_period": "822701015795c1d66961b910f053bd07fb866cfc0e6023bb25a001bf35d32c32",
            "_compile_cores_for_one_period": "145717e892ccf941a2de436e700bd2d6e8bb22e94a63ec6c68705f2380cbc83d",
            "_core_build_context_for_one_period": "7deac1bb10423da9cb173178c2f6c4fce3e09b2ddff56296d25f1df2bac7c31e",
        },
    ),
    "src/_lcm/continuation.py": (
        "11b2858d096a050457c316b934c1a1886900c16f0930300974a3b55ec78e2389",
        {
            "EGMQuerySpec.__post_init__": "debb421a1dc94638db1ab659502e7f458f2dfee22f9dd20bb11cd6982cd51b93",
            "EGMContinuationSpec.__post_init__": "aab07804571ded90b8a2a6f86ac90a767b20ea48f7110cab21911a29234871ca",
            "validate_query_bound_authority": "96a14617d551bf4b4a74d7f8ff59065300e5357e224bd2a20b2d4d46fbde10e5",
            "_same_bound_identity": "4500f9f8d0f4c531a7fb67163af2255f3ce1df4109e65b71f7d8671a6ff69e4f",
            "validate_query_model_authority": "99448d5c953afae994a4972bcf7d27336d61d5ef89fd215793bbb12f615efa4e",
            "build_query_model_authority": "ec1eae388a685f87bd5687270c1ffe6fdaf86d9ec7752466052b4a705aff8393",
            "_query_bound_evaluator_targets": "10fea53666e3e7bf1b022a5938a8232f6e4994ea9176b6ef1cc0c67ed19bd23b",
            "_query_evaluator_contract": "99cf4ab0936a780d8ce3bdf08350a846714c2981f134825c68668cabe60527fa",
            "validate_query_evaluator_authority": "29bbb45ab5a33c2779f6083e40fece6797d3d7b04cd5bcc86c801273cffe23c6",
            "validate_query_template": "5f3e72aded96a4091bd7bf4692a4b55dbafcc7ba9bcb87b52c2afcce795e9423",
            "EGMRowTopologySpec.__post_init__": "bc190fd7bb35b495beaa78d5a0c0a1925b7c72b2d930b7c08002f88656fd3b19",
            "_validate_row_topology": "f48ec65a7593a173192f1a13c48d6772426ad940d6d74a208ca76bdad4954491",
            "_validate_row_topology_authority": "d64f68e6edc06f59c7be6417d2097dc940ae9fdff2ea3394955f8f116cffca6a",
        },
    ),
    "src/_lcm/egm/query_data.py": (
        "700cce3c7991e2b0276a1d91a7768f7883d53315c3746c832e893140283c4a77",
        {
            "EGMQueryData.__post_init__": "f5436972b6b53dc6e3201aa48d348857184f4bff80c88a6501e7838384ccf498",
            "EGMQueryData.leaves": "b9a9e276525d52d6f9812112474ecbd9da401caa01d72e92cfee41d793a06eea",
            "_query_record_leaves": "552f1db357f2ff0091d178e32876acacef55197bfaff81c0584924167683b514",
            "_flatten_query_record": "d63bfba43923dcfe614c1afd19720fa36e16244b1917d405476f7309f252c6b6",
            "_flatten_query_record_with_keys": "bdd7186d2da27d810182419b179912810fb77fb8a5336e6c7767819081a0e112",
            "_unflatten_query_record": "4e7089e9e09f1eab0a485ad0307405c3399ea423ad128164f2bd2fbb41c8c8f8",
            "build_template_egm_query_data": "ba721f039662e81cff3c9f9dde1c0ad4cb7ecabd3794782555b998284b42c8e6",
            "select_query_data": "1128e43e7f9ecb9a032f5f959b39422da8e06936d82fc420901a41ebe9d949b8",
        },
    ),
    "src/_lcm/egm/carry.py": (
        "b114c05365a0bc40603725679e138156156247ab26715c12d5fd49c63f21f98c",
        {
            "_flatten_egm_carry": "b36ac086dbbde15cf0bf8f8e5cf5e51cbce2401f69f2af4e5cd132fde28a6485",
            "_flatten_egm_carry_with_keys": "f478b105b591fd2e9e9f4ec908449168ccfc79171ac71907faaef8ccdb2d653a",
            "_unflatten_egm_carry": "16264eabbfaf50f626a9d87062d10d5aaf47f7fb73e64a746f0f47fb03299165",
            "_assemble_egm_carry": "42cca0b88d723f20386d7d1c7e116c6cd49bef94d43b6e8b40764a87dafbf7e9",
            "EGMCarry.leaves": "7e2d2762a389b42cca598df8fe5045a7709aef850aaf488581a979836ffd9307",
            "EGMCarry.capabilities": "447b40717d69e37e9c504b72b653c90594a3b866cfd4ee1c4dd26b143aa44779",
            "EGMCarry.value_at": "f4676b7758d79be88065d10393149c1e0a811842e722aba94e8d549cade1e679",
            "EGMCarry.marginal_at": "e7b6e0967c0699e89f091b11587ac66772afb31426d19fe0defdf4daf3409884",
            "egm_carry_role_tree": "2a36d3ef56e2b7dc8940e20c0886a64208983eaa535daa5f2fb46b4c88995465",
            "egm_query_role_tree": "0b713d939db0b36af51b04332984e74285cd612d1891f4c8d6bd380f4e1be414",
            "_query_output_role": "651d5521efc0b7b3031c9ecf97280d9bc5a6e1741faf2f57c30f7d29bfb65f2c",
            "stack_egm_carries": "103ccd95ef146e589ec7a6e4d3e8c370b34a1dc7829f7c68c46a166971f01226",
            "_stack_carry_leaf": "bd942af42fbbdb501ba4a8b82ae990595433bcf886357b4b43e83b84790be882",
            "build_template_egm_carry": "37e5525d42d54838c5e9ab8f5abde9413e2f7293569078e308a4c52fff7c2b56",
            "shard_carry_template": "f7589a430ee70380b193366d5912d505a2d9bed09c6d6e70f0ab95bf9f58ed0e",
            "_place_carry_leaf": "af1020056df0b11e5b6b54c924118b0b3bffe3e1d78076100f7018192df143c8",
            "_place_carry_template_on_one_device": "0b6efbc87fc119adecd7665d79fe2467233157c52054386fac5a87b23df346b5",
            "EGMCarry.query_data_for_transport": "fe8fc8051cbdd12a51d77956620780e3dd1d84fc8253a7c192e9a2e355335ef6",
            "_flatten_owned_row_read": "77405d95365953b210785167a68c87f90e7d99c028b1762ab2a46fc9cf0b3c49",
            "_flatten_owned_row_read_with_keys": "866e73f1e79a6b5563a6a45fdc308fc8b0f9fdf29178f9c49a9086779d235845",
            "_read_owned_channels": "f2ab617d45983b3a6b963ba658cbd6f80a54bb68db05b4a83cdbfbe0a6f3f96a",
            "_unflatten_owned_row_read": "b7e59e4601fb1eec99ec8a82102c739ee58c550c6e6f5dd6cacbbe3fb469345f",
            "read_owned_row": "76c85ee6efa3d4b20e9bd46bfe96a2b81d38e32b230c9ec295d90e6d5e69bd81",
            "read_marginal_row": "0c43246fff839f8a415987d48a337cb41f6e935e0dd1cc2ffe34cb9c6d58abc8",
            "read_value_and_slope_row": "9943ecf72c83df59bdfd03f2781e0345e9c972306706c1f0039cfe20b9d36739",
            "read_value_row": "7aab61dd87e2c223e6df8419ebb4216701ba086f04d5577bc921f45ceb9a5bb7",
            "_get_owned_local_piece": "1014f764d37f5a07473e5312ea601352cb7d7f23116e925aad258efa78643d4e",
            "_read_owned_row_with_support": "bdcc4abab0008ef6ff5c43310926a8b18a19a64fa2e562f023dda28a0ceb373f",
        },
    ),
    "src/_lcm/solution/egm.py": (
        "bc1aba1ffbb8df3ca185912f3e1a788b6aa15669d58023cd1b7647d16b5e677e",
        {
            "_EGMCore.__call__": "9fcf2102b5bceb15c0d6666259985a6a5594dccaf2b2bbfe2a2446820236302f",
            "_reduce_one_query_status": "e558aa144276b59f0bc4f7a2166c130154fa376498a7367f9f2ad86d76ae93b9",
            "_EGMArgumentBuilder.__call__": "5ecdc279245ff2f9bf9d92952815f6cc20e8204811971c9722c96e18daf10866",
            "EGM.build_period_kernels": "27d37fbecbf5cbc77a50b7063dc5323c9a001a3e00584bcbc3ccc9790de1d62e",
            "_build_egm_period_kernel": "dfa8af89eac95f2b753a2d056871b8316ebd15288b2cab3042c6974e163bf8e3",
            "_EGMArgumentBuilder._law_readings": "974f6b707de5ebcbd902abd205f47249e093a4847927f518f5e11a5a14beeee3",
            "_EGMPeriodKernel.__call__": "8d1883516f87241299d6a86a7e6199262b9d47d5e2adc98d12407bbb0a596b04",
            "_scalar_egm_output_role": "cf5efd0405a8212282eed95f5a0baccbc75405921ec50641036365a9dd2745aa",
            "_build_egm_core": "a13d60d155ac2c6de30ba7fc326e825042775920cbfa6e5d7770ffefa7532815",
            "_RegimeMassGuardedCore.__call__": "8a89e088e5c8d60ba3883c4512e04bde4e65a21664e2e2974994db1d8d9daea3",
            "_has_mandatory_child_failure": "04a33997db92f213743d3df4e8391c3e22143b6e179d2de2aaa30ff10df651a4",
            "_EGMCore._value_reconstructed_action": "555b212e410f9b14338d74cc6f935fbb82350505df806aeebd6c4b2e96922132",
            "_LiteralDCResourceTransport.__call__": "9813619f01b770e69cc55f22f2df2cc1f5713b3735d3c857e705874eb1b2da03",
            "_LiteralDCResourceTransport._at_state": "1fd6242946694f5d6bea07e03683057be03747de409760f7c59a0d6a05457d18",
            "_LiteralDCResourceTransport.value": "6b3402e3f2ede7c88209835fcc218385a712d51cfa9d17d7dd9e4f3965f7da62",
            "_build_literal_dc_resource_transport": "218b83c781e292bb5af01e220e2ba95eb21e5cec1133e878ad16b728e461ee00",
            "_read_literal_dc_linear_child": "a5c2caea61868ed937289741fc3af296b6c99b2559bf02af0e419ec3260077d8",
            "_read_one_row_dc_child": "d8bf55c45d1c5ade35fa0347c0361da4de7730115d558a289a408c8010a2b43f",
            "_EGMArgumentBuilder._retains_regime_mass": "aa06f8bdc79cbc4c6b91e0f9d61d2af5cbc9505894ec34f2c0df8943902144f8",
            "_EGMPeriodKernel.__post_init__": "f9374795534d16f08abdb9f6d196535a3fd4dd99ab0ff424a9d49274c3e866a6",
            "_EGMPeriodKernel.core_programs": "35a10a7d7ded6c45e8183a293724f083a2c586f0b0af2c81fc7a0137e531148d",
            "_EGMPeriodKernel.with_fixed_params": "3121e208dfe51e4c7e69faaccc968e0aa7422ac657f2906575e0ad0a27422067",
            "_build_one_asset_carry_template": "924a938b49ffb5678b69996b4d23b75154cc6f36d5ed30f42ae1350d59aa9f41",
            "_one_sided_boundary_savings_targets": "fc74d7c2faa39cbc6ee538857e91533b44666602413ed369ad439f41ad922f38",
            "guard_regime_mass": "4f2d870ab4db6a8b7129c8bdbe2659770c6bd0e88d9ca9aea42a3779c47de71e",
            "_EGMCore._prepare_child_read": "bee2a3c2a108b7e9e07402cd6c522fa1e415a16789607e2b705a449dec22b9fa",
            "_unpack_scalar_child_read": "1e33f3911058f54669d2b60563d9c428d7245c4470de17e88e547164dea9c705",
        },
    ),
    "src/_lcm/regime_building/Q_and_F.py": (
        "89b562b17e415c1de0c7e541383140ec70069ad7de973366d32ce3e86b1e62a8",
        {
            "runtime_bound_specs": "2c313af78cc0c0d2e39517a700690392ac1ffd824413bf8bb185be23a29d2796",
            "BoundedQAndF.__post_init__": "172b7e529ba282844e872f10e960bf635e0fa1212291424048804197eb1c3cb2",
            "BoundedQAndF.__call__": "297dbc3984d8d8867a0c14c2cb5a1214a0b82f68ce09cda403e718ac12468fed",
            "_BoundUtilitiesAndF.__post_init__": "80445e5c31ad4ff8d7e033e217f78f0b2687ca22e60b67f3a43549a0d35a6ce0",
            "_BoundUtilitiesAndF.evaluated": "9d39b0b35f8dbc126f29c85e9dbe74c7d1748291231542a49b1c37c68ab83c1e",
            "_get_U_and_F": "dd8e4b9756df0bd2d134798d2e8df17acdf3d0c212d17163a2c1aee727f3b6d7",
            "_BoundFeasibility.__call__": "519e5a06b6a61507cfd0fc644427d4a6ae01aad08483743585910729ef7fe555",
            "_get_feasibility": "e9d0e87ab811688ab112cdf9b6e8b8d753944dfca35b5a0bf79258e1595f5ce9",
            "_TerminalCollectiveQAndF.evaluated": "743ac02b7780f3322221005a7c5b42fd7b25ad447a150f0876b30e38555e01c8",
            "_CollectiveQAndF.evaluated": "d2f7e0bb79155745675e7da1b1af8b53b3e236479c287452651364b25e227aa4",
            "_publish_signature": "fdb4e2975ed4116381dda30ee52aa3e661bc25edc9cebf58b09b9f2978da324e",
            "get_Q_and_F_parts": "ccaae5458ee8146215f75591351bb7a44cf77378bafde339bd26eb74e0d8d011",
            "has_objective_profile": "29babbe03ca88af12db2c145d6c28e50689a2103d0143f2ef710c32c83b38c72",
            "_CollectiveQAndF.parts": "c7fe79d4bba8e0fda26f697fdd7d63b6de43aeadfef1751932c5791c52ad7224",
            "_CollectiveQAndF._parts_from_utilities": "ac213c3e8c013f2f65a1c15929a8eab49a8952d8f8eb61bb51c0d32d3cce8ca2",
        },
    ),
    "src/_lcm/state_action_space.py": (
        "2539038e1f2e365b6fac1afe0fad6a4cdaf75d4df3aced3548ddcaf9598abe44",
        {},
    ),
    "src/_lcm/egm/budget.py": (
        "df882ddc81e35dcd262d8cb8ff03847663297b5c0a6f77c94a0aaaa045776fd8",
        {
            "get_intrinsic_budget_constraint": "6e6c3c8e648975139247934f5436717c2a593bc2afab25add604feb989d2474f",
            "_IntrinsicBudgetConstraint.__call__": "90457567b8757acef9694d26c670c3e27770e9cd71bf1f552db066d7139527bb",
        },
    ),
    "src/_lcm/variables.py": (
        "0d4b28dc8bdb91f268aaf53e264c5284e5b07955ab69269644b0d56039b3854a",
        {},
    ),
    "src/_lcm/simulation/agent_parallel.py": (
        "a9bf109b969cd82752a267a642543af8fd4e25b3b081ba437c0f43bdbcddd7a0",
        {
            "shard_agent_function": "5fda0333f92a005d5632d9f1b3ecdb6fdcd85d97996d78659ff23864b37aa97f",
            "_evaluate_local_agents": "8ae2e5088e02909380626e560c46792f2f4da6d01b8ad2f485a044042e2f76c7",
        },
    ),
    "src/_lcm/solution/kernel_output.py": (
        "3609bbcda6f49a3e0121ef4664a6ec7f32cb4823fd8ed47b4ba99f4076ae28a7",
        {
            "consume_kernel_output": "5324fb18f108189c51512cc37f6c9b7106d7b3a0193f0d374618d3385d41d4b7",
        },
    ),
    "src/_lcm/solution/landing_counts.py": (
        "6a7d8de8a9d9ba5163f5124253f06efe3659c62e8ea667d6e6e96f3180bdfab8",
        {
            "landing_checks_of": "c340f5be1d9e598047c3d73e217c59ad274f919deac0d9f4940fd4134d34bc9a",
            "get_landing_counting_max_Q_over_a": "19f1fbf135de2754aeb83df7388565ad03ac0f100996e19f8f1ea182802b10e7",
            "_LandingCountingReduction.__call__": "ba947f04861944cb6c92c5ca6439236ab73b54f6545b4f5ad4a936721aaf924c",
            "LandingCountedGridSearch.__call__": "c48b82bd8ef3a0510bf959106ed5adc7831b4870bd6a194b0e8ea4c795e634cc",
            "_feasible_landing_counts": "35e2009f45280af8b02ba5bf59fa4c8553cc324e6f1b35bda6460537120eaf6c",
            "fail_on_reached_landings": "911e084dd593202dc6d4d5063ddc498f23266790d988e132ac4e1bf2f4a11eed",
            "_Evaluated.__call__": "323be7535ec84b5b4362edcf8da64c4b39b91af5ca222f0b23ef21482622e0b1",
        },
    ),
    "src/_lcm/egm/outer_envelope.py": (
        "c4f2335ddfb4ab71d2ad71406f827c9ee40c25a47ede664c402c71c368ac0928",
        {
            "stack_candidate_carries": "c07c849576103e8462a486b57d2bfc9e8e8900f7e0852821cd7092febfa7bba6",
        },
    ),
    "src/_lcm/egm/asset_row.py": (
        "17fe398145f3dca0e71a09d50ef6c96f9ed79192bb5e4469f8300495459d8294",
        {
            "_SolveOneComboAssetRows.__call__": "0d54349d81842813d96e5bcc4b4763cd5efd5d3f32ea45ba619902a12216c65f",
            "_SolveOneNode.__call__": "9b610e8f17c58911c29a82dd6fc76eefe82fbccbef3473e0924413d817822d6b",
            "_asset_candidates_with_direct": "5781e9643ffb9a8efb521a4c2de67209dde8d15381f1ed730c7be2d0ff0ce7ab",
            "_asset_candidates_without_direct": "3bc64d89ae526919ce315cd3f7507eaf1c216cd8d33b3d22e43d25a489c6f1a2",
            "_asset_direct_gradient": "950c4d5fc9f76fcc97a75ca414c371670ad8c06c91d8db36c8d3afc37bf3fbfb",
            "_conditional_asset_node": "0edeb38f42e2e0864b0b8dd69512e2d497daaf829eb734abd2441e46fa000db7",
            "_conditional_asset_rows": "1f120e43014377738e0d5f3ba96306f00304ea32628b1264b6979ffa55d0e688",
            "_finalize_asset_row_node": "5e94d4ff837404fb022627667417328543e50c2412e150336c59866927770cd2",
            "_node_value_slope": "b6dba9b0773a5cd2153779e58c71b2676050b8b14664f80ba22fa30c9811b3c9",
            "_status_asset_rows": "2c3807478f098c780d7250ffee725013e75b4f46efbd7878373569379f3b7e9e",
            "_with_asset_child_status": "71d4e5a9c8f6170f4d7481459e3f5f709a04a6b749b651762563be15fa998161",
            "publish_node_from_bracket": "11ebe9ef5aa5dc7d082477745882664ab8ab0c55b7c016984e614ae01c7c738c",
            "_ExpectedContinuationValue.__call__": "31dbe74a5f1f17297686937effe81c26a605393ba1ddced7b2ec4e6b6f7c236b",
            "_continuation_of_euler_state": "e75a957f162796525b8b5c39865e713f5d521419761a2d24e4e487610fa749ed",
            "_get_expected_continuation_value": "4ff243e081b14a00989bf698bb81925431cbc3443c7652be7cbb7d428bc1e6bf",
            "_get_solve_one_combo_asset_rows": "8de840d6dfd4bc6fae3d764441d80b671284a6312c1a975ca0d45a7142a4bc01",
        },
    ),
    "src/_lcm/egm/continuation.py": (
        "8bb275a22b29b0ad490715862633aa1ae0df5d467b2a39ef249957fc393ec971",
        {
            "_ActualChildQuery.__call__": "db755fbe52e5c40d930c64407e85435d4128f4945d412668b919e17299ae0359",
            "_BoundContinuation.__call__": "a437e583f4755d8a54b6354017d49489ca96cea1ccfb8213b36308c42b237b1a",
            "_BoundContinuation._read_child": "256816227ad4b90d33be6afcf11d6ef9ffb668c1a87936e36a3cbb50aef2871b",
            "_BoundContinuation._retains_a_distribution": "8a3d0a898cfe5036b48926b94d9da75617eab56686f477f90c95ed777014b4b7",
            "_BoundContinuation._with_query_status": "fc552c82f70046af5a112adcca3b913f1d19dab5cdc5830e8ba4058639111205",
            "_ChildCarryReader.__call__": "d293fbcdabbfe99042e5c6e9f6f4db96c9e6f2cd8dc5058453fef8926be8f644",
            "_ChildEulerState.__call__": "39ced5bbb3c72f86961de7919a551b6edca5f82060ab9e36268f4dfed0871a93",
            "_ChildEulerState.at_node": "2cbf30be5668cc182a598e1f57f0d0c64129389aaeb0accb9a8df529f275b769",
            "_ReadAtNodes.__call__": "eb3bfc493f5d3975954474a9d4e1aae9b8fcda5d74c9e4b9d852eade1f1bc0a6",
            "_RowQueriesAndGradients.__call__": "d9ada5645c6c945318a514542dd3996b09217fc7a080d67e1d0596415a1d1158",
            "_WeightedNodeBlockFold.__call__": "8f0cc0f7b50787aaa456ff9db936751d0060baa6a4e1cc937f1ed8736961c3c8",
            "_accumulate_ez_partials_over_blocks": "f96cfd3e14a8950fb93275e6177bf9407638762ca3f2c3c946acea4cfae71f91",
            "_aggregate_child_choices": "9eefcce5a7f50594723f741e0ac5bba5e9dd3fa98adf0b525e6ffbaad8b4c541",
            "_blend_passive_axes": "967ba9184ab51d7db18c944bc1b77293cb3dfabde88f1980e850d5eec4664b86",
            "_build_child_reads": "ed1b2f145b2ff55e9286ca68d78d779751a0605b8772b1feb8e49d6d6676c756",
            "_child_draw_reads": "7626128c4d866f6649ab7e46882a3a2e9dda8c2d3fddb176adc95d15857102b1",
            "_choose_blended_side": "6d2192be5ad58a105340886ab9a73baa750819872db8490cb140990637c84be2",
            "_collapse_stacked_candidates": "283636cee4721b1dcfefba579d2c4514eab94603a6116800f1732a47fa8eefce",
            "_compute_row_queries_and_gradients": "17df34604489000f1eb645d50c4c876fc709a05a473965e3f46f398410d8dd22",
            "_draw_axis_names": "b5ae2cc80ffb820291cdc3b269cbb5bc5a42bf9474949260a11f088f96a24da3",
            "_expect_over_stochastic_nodes": "8cbf451d760a6ddc071573336a16c173e0418b95e5129fbf40adb1be7bfb5b5b",
            "_fail_if_carry_shape_mismatches_declaration": "276378b4de4ae9448488ccd2aa68778e3ebf73a1d67719bd7ee266b2f2380a60",
            "_get_child_carry_reader": "6493ddcaccb7ef2ac24bb8920685e0b85c825ff5cbd5476dc232fad3d579255a",
            "_hard_max_and_one_hot": "c2ae0e0184e1838d3c9d1ec22bf8837460b9211c32f8330cca95ad28e3f6a3fb",
            "_interleave_child_index": "27bc8a7ce9495cbd48beb46bc9a90087a52d0ef05dd51c5578e9e26b4ae1c52e",
            "_is_runtime_process": "57cbe0e99ffe4b57acc1c032e549a9e52a1c4323cb37a43775d1eac139b55b7e",
            "_is_stochastic_child_axis": "1e9518895d4ab907924a3b1e7d0a2cc3f63969d9422a8a8c7410be29c7994f3e",
            "_joint_node_weights": "86410e12f8e93997f7336b70edba7726adaa5456d47c7de1bc751587f14c5cd7",
            "_local_support_values": "18401db9fd36aac21ba2abffef85806f83570caa0af93afe5dc0d6849403fae1",
            "_on_node_scale": "232ee68f4de6dbf24379404beb52094d15523cadae70f3101d858e08d404b53d",
            "_partials_on_node_scale": "e3f785bf0178d46587827141f6b0d883ca89ec3343711a5fa6e8d9ac91c33ae0",
            "_read_feature_child_choices": "331e2704dc83a288ef7812d1a0c163ad183486c026d068c1c9b3f91708741c24",
            "_seed_child_query": "11b275478b7bc770df4ea1161ea2f478dafcaf1b0001ed4d7738b9ae40655bde",
            "_stacked_blend_payloads": "7b8f5df5d8aec03658e63885ac827185a7531dcffb29256a701149b2700afd11",
            "_with_co_map_states": "8eeb2c616646ba338790bda6069f290865f10c68802ea09c72c318ef158cb474",
            "bind_continuation": "b8a8118077b32b191bb04c023d43b4c14da8a514a08a8deaa3cf78f89e74c3bf",
            "build_continuation_plan": "b9f9580ad33948b86760d1a8c98ad0482fc4cf9529bc8eccd7e4412c70ca7ca1",
            "child_resources_params": "01c450772b63e209dd9df5adc9d66b9cd6a968f4be79b4654f3ddbc3e4fdba73",
            "_accumulate_ez_partials_block": "e346ae93776f0b3c312d89e2002d681662a61d1c5a411a91df5776c556a31139",
            "_composed_row_resources": "bcebc4f68026720d15e464ac39bd29fa827cfcfcd0a304ef0b4ed860f1702928",
            "_composed_simple_resources": "ebeb2babcf885d24f2757e4795a00d64f56c8b82ac65d3814ace8d3aba3abd0d",
            "_left_slope_row": "35ae49e01c375d6a1f605c6cf39f9529efb122acabc8f4326758265c70b6231f",
            "get_egm_continuation_targets": "593b3eb9d4792bc228d569977ce77b1a374c1005f7f1018c7358b2703e5fdbe5",
            "stochastic_node_axes": "4ad48460b93393350751cf34c7706167fa722494f4d84c18126b4ba5cf21e242",
            "_build_feature_child_query": "5ba4d47e1f538ae40511fc03deef327a076f7c5fcc84d42dc0d24486e5213583",
            "_select_feature_child_rows": "b41713ac5dbf8789f68a42db1405f3c2ad215c87a708162341637eb3101a956a",
        },
    ),
    "src/_lcm/egm/dcegm_query.py": (
        "f4ddd86c35d8340c6eb1e269eac5ce88c617f54fe79b51c65db9fcacd2b421a7",
        {
            "DCEGMQuery.__call__": "a964cbe9664982609931724ed2a84e9c3b686c2df6f0ee4b7fc9841d22c66d89",
            "DCEGMQuery._read_at_floor": "79ce0aef99af7af275d360755d8ab96fcd7d3e8b813c7064e3bc5087a61dbd5d",
            "DCEGMQuery._read_liquid_corner": "2a94882084599cef77f18fb98a0db3778390065846523769fe74085f8e9658c1",
            "DCEGMQuery._read_rows": "357da55cf4fae4f562b18faac2ff8a00d19a19e070ac2c5f3cb6a02c5552a96b",
            "DCEGMQuery.capabilities": "b053cdd58a0485b7dcb861c1a844ddfe8e2ad0557063933ab22d8fee53f85eb6",
            "DCEGMQuery.evaluate_floor": "0a6c120b05e85e93f1bfef6bde98ac99f47f59aa44691ec0bdd33c915884461d",
            "DCEGMQuery.input_names": "ecc70b8b8f13f42e2a5fd23fb2ba02ae842874edd2a2e9211f13159ab0a2c9d5",
            "DCEGMQuery.read_choices": "7b01749a497cf8781672404e7102f4cc0fe9a574ef6f6e657ad9964baedff635",
            "DCEGMQuery.read_prepared": "0a6796b53913d75f3d5f920b277109875145560add5996ed0e566bb961fc878d",
            "_evaluate": "6ab89ea022c70ed62086705a22c5b7ac86d6fa574502095b45af0e90c55cef2e",
            "_factor_product_bits": "2c4cbe27293677903d896a31ba3bad595a6f918f9b7e2df7fb0df414f5b15b5f",
            "_factor_product_jvp": "a1941b3da110c80ec1b888f584a485e87d6c0252e1f57c48f9cebdcc90d86e91",
            "_owned_at_query": "35a16451641bf9d5103ab72973f734e219d450d15d38dc3510704897fa4099b5",
            "_passive_weights": "8ff8a1666a3bf07d6119e8ea37b27a213783945e305f6965e15eaed71a2b295b",
            "_read_compact_corner": "d69f83e6393d2d817a016612c61d7c31c6fe583dc939a8f928e3670e3c05eafa",
            "_read_owned_derivative": "7a36b0c4a2a8cdfc2a6006b30e70184fe3d89745c81d0f7afdaa340d182c8df3",
            "_weighted_sum": "b6a02fa751fb4f903370d41a55d6cd7ea999609e4a5d1d5ae9d6b9e414d40bc6",
            "build_dcegm_query": "146719a04230ece3609706a167263d0babd72fee2c9436261092145c151137e2",
            "DCEGMQuery.read_prepared_with_counts": "95e0b4935a7f0b3650baaae30609538ab8274957c75851ef6fb43d28665ea280",
            "DCEGMQuery._read_at_floor_with_summary": "c0534d7e020259cd36416ed074db90816496efb90d52ed63c6ad11bced53f8db",
            "DCEGMQuery._read_rows_without_counts": "aee4c5f0ae5f6f7407b013bac8519b10ac5a3a7878e8b960e5bd28ff2eb474a4",
            "DCEGMQuery._read_rows_with_counts": "8dc62ee1d2687709a4c63f801ef6fb71451f092391b92f1cc74abe8ed316f39a",
            "_blend_owned_rows": "981234d8cb07b5bd20b3129bf2c4839113ea5dbcf997c86cc9ed247265201993",
            "_read_owned_derivative_with_support": "d41ac6efb23b9fcedbeb4c3fdbd870fd6eb7b05457ff850723f6615ece868bdb",
            "_owned_at_query_with_support": "6980fecacfd8558d83507a1edf469736f5efe2abe0045f20cefcb1ef44ae4dd9",
        },
    ),
    "src/_lcm/egm/dcegm_query_model.py": (
        "71f5e4c601564e386c0038caa8453a69575f12ad72e99c863571c8ea8a15835f",
        {},
    ),
    "src/_lcm/egm/regime_introspection.py": (
        "f12783d387e05e02d408966690afc59041d4dadb4fefa6dde899705f3eb8d9a4",
        {
            "_IdentityResources.__call__": "e750e0e4ed1c6d7f595953a04b017a6e8b0bb05c168e1378a698e6fb7333c65b",
            "_KeeperNoAdjustment.__call__": "3e420c4790d50efae8c6361c73b2619cbd69ffbf20da52972a2aebaf8d292e37",
            "_annotation_of_arg": "156ed2f9ec4eb5605daa159f77479d57485d50e87e09c1d7240c33fff1102225",
            "_as_dcegm": "2ca10a678c77149fb07ead2318a61e9c7b73f493bcdc3fc094ac448deb7b48ac",
            "_concatenate_child_resources": "e964199562e44193ec9589a4413aa29b03c5443511ca45d58be9abf282c07945",
            "_get_child_discrete_actions": "640eb7a6584726f0d4ed282f4af739e3a9b8b0b5dcf624ed36bfa0bac8ae2b20",
            "_get_child_resources": "26ad14f814cff1ec7397dfcd75d142add86174e0ee230b84ff380fcb8a445d4a",
            "_get_child_state_name": "a4e6b24403fd28a43b371b497095b161d7344e54c4d3d386128b14321e101dde",
            "_keeper_no_adjustment_function": "2dac232331ae50e118ff61ef470d5b1053875f7dfc7579ae64dd1f924a45c725",
            "_get_discrete_state_names": "5e13000b375b5b28887fdc58c8fac3c836821a142056d11d41ceec5905ce1f9a",
            "_get_passive_state_names": "cc11f7dd864771cddb43e9e3e062b261fe11a7b926fbb7dd112de4f51e63720d",
            "_get_process_state_names": "de432bbcd4d8523ff48688a6206c0321dd4d1be38273d41d994d85733bde6d43",
        },
    ),
    "src/_lcm/egm/step.py": (
        "bab9cea26b82c0bc387c4833f5a7cace67324d2da2df3fd963c1bb25704c0b69",
        {
            "_ComboFeasibility.__call__": "d8ffbdd52d9047ad741b40aab720cc2faf28afa3f511e6d0d29f762300628f2f",
            "_EGMStep.__call__": "82a89cbc8a7c1ac8f38bd65a06daeafa547f3462524fd7c8e590d0f606717e03",
            "_SolveOneComboOverAxes.__call__": "7cd8c2f2876b9ad97d046173c4f4e60a8a068a57cb7e5e58f723c900f6c678b1",
            "_build_feasibility_function": "a5824c32492c6c6a13dfe8fd67194cee1794aa3d1cd959bd28faa463e35307d1",
            "_build_kernel_pieces": "1fa3da3c3d00945ea60c074524a5df8c5b996149e70e5d947be29924f3050921",
            "_get_egm_step": "2336fd2a2e9f504691d45ce18f6d3439aaac6213a1e02059f0b9dd53b4ef14c8",
            "_map_combo_product": "913502490e4e2434f2c871e2ba2a072a01a556b76d20ea657eb940bbf21b2c6e",
            "_publish_conditional_combo": "86c88db3d97293271ee6055c552226f2d29b58a3a4f7753cb96640272fb7a2b3",
            "_publish_conditional_product": "d66404ef73c7c1e44f4d064d039361271ca4c044921b97e22ef1f9d68fe4d0a3",
            "_reorder_combo_axes": "9334736bd28f1af3c2307b6ea45e5ad00414b805ad51a59d5cb4a65e182cd4ae",
            "build_egm_step_functions": "7a196aab8fe3f87081c1eaadadf0f85932b8143585f8434cc9cacc5b37f6c100",
            "compute_egm_carry_length": "d6cc18bc3e4b3bd293d89485fd3436875bc9c81b384f2a9333a56008a0cc780c",
            "_at_one_splayed_combo": "2ca92dd1ddce4012219c9868356df2dedb5f45421cf161eb7c4cc4f6e7640cea",
        },
    ),
    "src/_lcm/egm/step_core.py": (
        "ebb44f2737bb422d9bbaa54e655f21680b247424ee8fc664bf90f40fbefd4143",
        {
            "ResourcesOfState.__call__": "930ce29cc1319698f87318bfc775bb746e1d7b3ba6022d458af8a6eac8a1a48c",
            "_ComputeNode.__call__": "5f3d0d9ba67d923676e79da176e24083360dbe0464213d02609fb46095741bd4",
            "_SolveOneCombo.__call__": "43c64bc95e1ea868510ddfc5b183f20670e9b1e4736548fd4642c124b5b10028",
            "_candidate_supgradient": "3cf3c5fdfe9b951467b4ee92346c1471837da586aa32a13f62b8567a7a5ff768",
            "_compute_constrained_candidates": "2a4b35fb8ba937457ce3c3db623e303e22eb81aaadd287e4d56af7c72cc7434c",
            "_compute_nodes_after_first": "ed04b4b9ab37b8818436830885885ab639bf354f8e20e59d0f9b835b045b9eb4",
            "_compute_nodes_over_savings": "1c3263127f87945ff89c0dd0392db4b6ca9af4ccdeb1dda35aef9d8acbcf7dd6",
            "_conditional_combo_output": "729642160729176e46281f0c1ab23330ea63c6d8976955546e8d7e76e77a353b",
            "_get_compute_node": "49e10f366d3f3fa1ced5014eb9d0524947a86bd2ccce0fb1e04ddb9c0431aa8b",
            "_legacy_candidates_with_child_status": "774373394f269c2d83eb8ae4f873cc05141e5e381e7a143704eb1cc25e2cb46f",
            "_publish_V_and_carry_rows": "e2f437a7108a2912070eb00c65401aad1f30d079b58b602c96013bd9562b614f",
            "_refined_rows": "e30dc4426dce664e7958b788b1cc67799a201315a50f98c96aeae12cf19c9c30",
            "_source_construction_status": "f36f594c1486781c1e696543b5cd8e0028f46f2d4d0decc085d3691b6bbbdf61",
            "_with_literal_child_status": "c119a9aa40e96e1ef88fb243e468f8a6c3300f692d0eb3a7ade8110ed07f01c8",
            "bind_cell_floor": "2ddc0f23cc9bb3f3f8ccd2523b8d2846e65d46f428d04b1e1e31c57b549c6717",
            "tile_block_size": "10b554c4914abff538379810b5cfd614a9bf4a7562839b10d1cff0226c998231",
            "_get_solve_one_combo": "59d32f5caa89b1c6f5206de3af8d155025df0d7f1cc6a39bcb40c765b257b838",
            "_assemble_combo_candidates": "8cd0a5e7d083c1d39902f6479adacd902ebfcf59808ff5c2d050ad84f8af5675",
            "_mask_dead_combo_rows": "805fb3ed12a06059110a62538e6bdf26e8b172ab4696b11a468f54e329904def",
        },
    ),
    "src/_lcm/probability.py": (
        "30ad54ca315787c17dd5fa5fefd27ce7424a93968cf39ae3f4853e812c06880c",
        {
            "_encoded": "19cf22323e80e33a3ac6709d521bb054d5a60755290bccf9199de366026a7dd6",
            "_exponent_bias": "083603a6cd4398a612f686a3de72f1a8564bcedc7853aa7a14be769d04bc9350",
            "_int_dtype": "92d7d94b7759cf38b6217fa91b825ce3a6b7003e24b8d00e101aada72b0e9276",
            "_magnitude_bits": "93864f1987290d6dfbf5053985c83596421473a8082d6f0f0321bab2ce079834",
            "_mantissa_bits": "5a0cb946f21bd16f9c7fd79947c9c60aec60069940e68afb210c6f8194e5e500",
            "_product_parts": "99dfe1938fcd25071d4f8f8a379f96586c0074fd13a9f9ad1672c8e9385050c7",
            "_shift_to_normal": "aef3d5cd69cbc895db2b4030ad2a0af3863430bfd71d0ce1e89d7c18fd65c9ec",
            "_significand_in_unit_range": "ba3be9486c39f3e697a3d2b7ea1fc6f03cf12ffd0eb2ae538abdc47ae3957f20",
            "_smallest_normal_bits": "adeb385983542451fe5c1c0ae7e999c5edebf4406a93e6b54b28769e097e31b2",
            "_unbiased_exponent": "281808d9328408a8fa6d90f7f90c27a129debca88a05e4baf535f1cedaf6bba8",
            "exact_product": "5e3dbd01398adba66fd25438f3187fd6be0221f561489007958654141f5c2786",
            "is_below_smallest_normal": "f33265a3eef5681ba0949bc80c1650391e34c50924e390a3e5c58101876ae87f",
            "is_negative": "0c775e96ddc969bbd6afd11e081aabd1337dbf131df9363f8c22380178eb0435",
            "is_represented_zero": "cddabcd7e1f6446d966ba167e4fb411e92cb85885b8e2d8f1f51ba14ca95e30a",
            "_scaled_bits": "474ad8ff0ccd8351766b8b579955525e71a2ab14780d78111d92b6b771837b38",
            "_scaled_bits_jvp": "1e746df13928d501337c78cf0a8f81743cc36774dd3f94b38d4ca83f3b36fc12",
            "is_live": "10dadf30ac96225ae88ee8684ac300f847606ab432fa995d67c05db5885ac391",
            "probabilities_form_distribution": "451195a5c4e10654de192e322314b29281516ca89613ccc8ea84e4bfcb4e172c",
            "regime_mass_is_a_distribution": "63fc9075135ac99f113c04ca813dbaf5e1633f47c456976754c00bddd75cf106",
            "scaled_by_power_of_two": "65b2d069aacf06e8370d0d32fb4a1edcd93f926fb581702f7d97788a22e55ca5",
            "_log_of_nonnegative_bits": "8a010988278d594af83d132dca79942aaaf0c9fd0e47eb84ba57f4198631016e",
            "log_of_nonnegative": "7b44996106c11f5f83f4e50cf0796f50598c27025c1313da5b0a3c36de532535",
            "rescaled_weight_pair": "6584e652dae841bfe7e730f42b33b58ba573f64e346ebe6eedcefb4e4a32f03f",
        },
    ),
    "src/_lcm/solution/dcegm.py": (
        "e68f25469ad148bcf6a275452866847fdde73129c7d503bbccf8477c81bb3c83",
        {
            "DCEGM.build_period_kernels": "38901380cb1efd865cb01782e9d3d86f35bbaee2ed9af9faa283d551a5a49ca5",
            "_DCEGMPeriodKernel.with_fixed_params": "e5e12550c640ea50e7e8fd20c1002344bc353452c6c260870821601540d98f13",
            "DCEGM.__post_init__": "e845c58a9d990be348eedc31a227633eeb16cef66389870a1d131a96abeaf6f8",
            "_DCEGMArgumentBuilder.__call__": "58581d307146c93edcddb6866a96d2e23386c39ec8d01aea3e95a6b3f162579c",
            "_DCEGMPeriodKernel.__call__": "07f4f3185d4ed456d1ee389b1fd3d61e71b311cb263e258ff9050346a7e0216e",
            "_DCEGMPeriodKernel.__post_init__": "6f9e4d66fe17bd7c3b4479efbe431b4afea2b4493fc7832b058fbfd08810f123",
            "_DCEGMPeriodKernel.core_programs": "35a10a7d7ded6c45e8183a293724f083a2c586f0b0af2c81fc7a0137e531148d",
            "_carry_subset": "a7fbb63717414429dbac253e38edc650805adb22b27bc4f9e0673a59e9d1872f",
            "_consume_bounded_dcegm_output": "d5bf821e32e7821c315916145553d0dbbe448f94531dd20182a96eb7464df76e",
            "_dcegm_output_roles": "a96e6f10cbe80af72b67470e4ba9e5c27cfefb3b2186771cb088ddce9e47cd66",
            "_dcegm_role_template": "43916df665d9bda1a4c47adb9717452a3d3135e50886fe086a4c1aacc1625a46",
            "_dcegm_status_role": "e047a3d5ea33cc7e69eee6b8aa9cda5d2c06753e99c6fb036eb3e11b434de1f8",
            "_dcegm_values_core": "50eb01d80a8853eea7ed4f7c973c09591fe71d2b05c8c08f623ff7eea3d34ff9",
            "_fail_if_savings_grid_is_stochastic": "c710e963756b45e576a78b5abb575eca356c5da957bd62427e2f2ff821eb05b5",
            "_stochastic_node_axis": "91f8399fd11c86bc4bccca95b8129dd3df8f3ba1cc7c566706269d196789d41c",
            "_tiled_axes": "099663cf70a1cc14158b667d5f521b58c03a9b6b8e22fc04d0a8faeacb3a5698",
            "_DCEGMPeriodKernel.retains_current_feasibility": "0059f132b4ab6544f61f0cc0e2d8e781a1c5452e1dc60df731a24bbba702d5ab",
            "_counted_dcegm_output_roles": "b814b6a9f8683479ed4f2a1fdbf3ead0b918929f2073780f143738837a973c39",
            "_strip_nested_feasibility": "3f303e3ed9fb7a09fe9846de45d54bb66c531c06973159bae66b75b9eb925378",
            "_with_nested_feasibility_role": "53a51995e0b45fe27de07223c71bcba5a097d644b59c6ed90b34b763ddec935e",
            "_dcegm_query_slots_and_capabilities": "6584d768aa3b06b02a78bf87972eeaff5c426d0b421e25204564bbd6729d818f",
        },
    ),
    "src/lcm/_solver_api/replay.py": (
        "08fb88bf8fa25051c74601db57ff67dc33ad42e18746b24c88dd12084f331673",
        {},
    ),
    "src/_lcm/egm/ez_kernel.py": (
        "56253eef6428b79a484c2f1227f06d0f5a809b5a10f6fb29b90399659ef3cadb",
        {
            "ez_consumption_from_euler": "9da02f1853a5d11b7b7df9501df3745a6f45729565bf29cd8b2fc9b8fddeefb4",
            "ez_marginal_of_resource": "021b017974a4124b61f6e8515765f50d3a43419128c06c8925ea45b84964b6c3",
            "ez_period_value": "69e8cc68ab6da69f6069232c09deba7ab8b976e99585079fcb9ea2c3ad72e9da",
        },
    ),
    "src/_lcm/egm/framed_arithmetic.py": (
        "24a56df5dbec1285664eda59a56ee6929675ad459bc664ddca223e8841592125",
        {
            "_dyadic_parts": "b4ecffcc2c457d024b776ee56dea9c906e3e68fd0bf35a4eee4d7f2e8a079d5b",
            "_two_diff": "3358a2f71f7af47cf6e9599eb8e293a81cae74f7e4b83b41f6c5c5b3e155027d",
            "binade_exponent": "7c01b55ec63420f2dad5707beaafba8e305c39fd35fc491c2a1754bb7fa15c1d",
            "framed_difference": "8c08f3fb3fdb391c674e1f2d5c5214b5861348a5a53ee09a146038b4f09e6587",
        },
    ),
    "src/_lcm/egm/nbegm_segments.py": (
        "3ee741f25788716db0353ffdbc0f041a6717c27c6cff00927d2ba86fa9635b8e",
        {
            "affords_an_action": "6ab41fee9d9d1691ada1ae06bb9b141802b478a7352d75643ea903977b77c15f",
            "mask_dead_candidates": "b1b87186acd32697e8a143718ce9aeedbd44d75b03313fffb7443566f3ade60c",
            "segment_ids_from_folds": "d1c571eb037943e44abf7ac7276b32f92c20ac70c72a8dadd54168a0c19f9b6c",
        },
    ),
    "src/_lcm/egm/nbegm_step.py": (
        "68eebbbefed0d0ada75ec19dcbde0658a3303277da0582aa08e4ebb245cd5a8e",
        {
            "_IntervalCaseSolver.__call__": "b589a533d70918fcbccc03c360b5f773cbfafb872ea3dc4739c7aa0eb202b7f2",
            "_IntervalWinnerStep.__call__": "eeeb7a8bce6914f276b5ff82bba6e6327bd170176765818353a194db8467cf13",
            "_invert_euler_over_rows": "a76a4bf418aae7542927cd09395cfd0e415a38677055adac15eb26cc0bd4cc8c",
            "_StreamedIntervalLayout.total_candidates": "0edd2d698e5b4e8d4e9a84b0084a65fb9c1eec98aad3b1af92ee3a3b30e3ad84",
            "_as_pairs": "6eafa278ec4d2b5ff156c1081528f2f1e7bbf897a34f08b77261168cadb58b71",
            "_degenerate_inversion": "25ba1e6bce12dd9526434159636525eac76f505664958ea53592a29495666569",
            "_discounted_continuation": "aaa6191152f8c08312fd919cf84db99ff2beda9cb4fac62ec3529677e0d04e71",
            "_ez_flow_power_structure": "2e22d83b9599006a2fcdf5a5bacb7cf8c46b2989c22f373ca31de4a66992fe9f",
            "_fixed_savings_corner": "f2b443d5a5c4466074ab48670a8b95b575f0d5fc5d1dacaa7a8592b4d730ffd2",
            "_interval_corner_candidates": "6ab1459c47bca5bd87b16b5e990ca167746c34625ebede8bff2d4a7d5ea44270",
            "_invert_coh_with_linear_extension": "bcc4d1e46c5ff9033eaa6d6c233e90a08373350bdc58546ebe4873d46e3682a9",
            "_invert_euler_at_node": "b8f2f4081eff55ce71eb95273efe09f974501bd31fd0d930c88922f020e20e1c",
            "_invert_euler_over_savings": "dbfacb7fc28897a1bea0df4e0a66e5294692430d97eec534d1fb328a04d2d6c1",
            "_kill_padding": "f234683f3ce7a4c0d4839bed36a54b505add128b2270b510a1901b567e19e499",
            "_linear_extension": "bab49571aa550ee8012b8893357343d9d71a47cf3774a3ef344f81a9375705fe",
            "_make_nbegm_query_data": "35e969ef7f64ea3258f788e360333f3156ab86b3cb0d1096c6281fc271777a15",
            "_next_segment_id": "a2dff37109e0e8103215ba93933edff3d56eafd6e7d6aeb11d14208d7585cf6d",
            "_point_candidate_segment_bases": "7070cc46bd90c074f28c48da2c5e6798d7ae40f4fb587ae4f1685d48294bb333",
            "_publish_interval_step": "5d5dc8d0f8f03c9d4b5b3998bde72882c10b03db986bd8240d9afbf3fe4f116a",
            "_publish_no_action_carry": "bda07bcc3520100d20f0ba8350807d981fb3fcdf58e87838f2d00c626ac42268",
            "_query_node_kind": "e7cfaf164faba798366215fb389719329430f5636a222211329404615067347f",
            "_refine_savings_node_actions": "d782e3c73845881f635927c92a5898082e4da443443b8d878b065af9d462ce85",
            "_savings_node_point_candidates": "d4edcdccc0fbf4c117a5504a3c7117aa5dcdb42121132c3f22fd988fa4eb7c2e",
            "_savings_node_point_candidates_for_interval_block": "76fe9741851725a7cc4c5753c0dad888d35f029047899864362889c8f9c1599d",
            "_solve_packed_interval": "0e06830ce11240fd100f9db0a2435a153f76fa3a47578b4ec58002caaea172ff",
            "_stack_flat": "39124715734a08b2e30df02ab5ee273a4c371d3b2cd5b22e0768169045c29af2",
            "_streamed_block_candidate_positions": "80b4cdddac6acb3bfd2d0cd64f6133c493d9db5a069eee57155250beae5cdfa8",
            "_streamed_interval_block_layout": "da46343e07dbbf38b59609397e7c76c8d0213241be1b779c27ecffa60d959510",
            "_streamed_interval_continuation_envelope": "5715f4047b43454656eafbb88a9902d76fa05000d4a89b82612ef69885c31001",
            "nbegm_multi_interval_step_savings": "deb1c6658fa1fdfe73fb979e208d8207d5f67a818d4a68d3a60015141479b5e0",
            "nbegm_per_interval_continuation_step_savings": "4381e738ca50c1732c644122f4ccd7f24678bc7c41ce392115228dac13506716",
            "_single_row_nbegm_query_step": "795b3415e03fcb1a04630b3297df44839f223791dc43a022ba611bb2722dfc22",
            "_prepare_nbegm_interval_block": "3bd2d339c7d05bd9715c02ff4f128294d1b645951cf627012a7dda8f38e3d28c",
        },
    ),
    "src/_lcm/egm/upper_envelope/query.py": (
        "1e9cc2934ae14152c6201835551e06511b2041028362a66cfeae5dc585f4d716",
        {
            "_along_link": "35c5e326a813a4cbe1737efcf4a8971dbb0c37ea05513ac69f4342171d7393ba",
            "_batched_link_terms": "ff0dada42efa843bfeaf04f19008a6716ca171d2ae4af6bc1d7605c6cae68f95",
            "_block_query_terms": "1ece75cf1a80bdf1e02e416b895a9fd4fc7c3ad5dad90e801a01f228a5a8fd97",
            "_derived_subnormal_possible": "79fb0b3aa1e18f6806147755581dd21e8cf38a90a7b292dada1f98b245d66383",
            "_endpoint_order": "4e2080a2f9ad136a17d42ba496a57eaad88774e6dd084380ef4fdd5e7c4c0fcf",
            "_envelope_blocked_ordinary": "22d5fced7f8d9c837e6cfc75514ede16bf3e23db2bd2ada78bc7bf402d1b7c20",
            "_envelope_exact": "cc7f4b979d1dee161434cac2ed36b62925417bf35d1db2ab1631c7703cd7df4e",
            "_link_blocks": "f30b821ee2a26468cee4d7c88606820f86ac94d7ab64c124f5140973ee9d4256",
            "_link_geometry": "954fa59aeab02d781988a9b21b99766b39977a87e9829f38467ba5dbd52615d0",
            "_link_terms": "e6c0daa3be3816e9d5dedf3d0c4d3665cd36e5b318d12a8c52f3842ec70a5b01",
            "_mask_infeasible_queries": "225cf85f6a63b592622ab444581f39f765ef39a93033edaa8737e1e6b100fa55",
            "_on_the_links_own_scale": "e3d6d9304c64190372b4fee751af96842f438dae361740acceaa0d89ed38da1a",
            "_ordinary_block_best": "04692a32a6cde4fb04f9523a787fb89e42b9cb4036e133297b4e6c2209f913e9",
            "_ordinary_block_size": "f32163159de96e15a0fbf7751a3652d43c491d2df86bb4a4d0b6b35dbeb21675",
            "_ordinary_block_step": "1f2abd53fa7304eb0d873d7b36e98e800560a31de67d599c081542add4d12e25",
            "_ordinary_rank_argmax": "7b8781ebc679add0d45c47f87d3c200dbf4720001c95101deeceff68044a8ec2",
            "_pad_column": "1e14f88da1c6e3f02434800811aeb338b398cccd9a74b2a377438ce98f8f73f5",
            "_pick_column": "6d2b5168c6a2c5ff9ed6e5efe09236b91b3e60a54d127fc2773fef5d0757206a",
            "_publish_decided": "0207164f9d04af18244fca11d24c84bd9a5064de8c27a24ba794ee3970f65065",
            "_quotient_is_subnormal": "24e7413f86f86ec8814b17b89ab4d2c6afe1956b4a325b53774f68e2708263ea",
            "_read_exact_channel": "95cbb669c38f5e160a6fc3dd8a9921a6f2066752b2566545bb7ba130f98b26e0",
            "_read_ordinary_channel": "ad39fc72ba4d89bc9e306f1f7dabda1f3b694ae2cc561245b1bb235258610e70",
            "_savings_link_endpoints": "85f775f75b785285153d4752f19fe9d42110060eb6727b27b6bc49eb71d68734",
            "_segment_links_from_candidates": "6fd3b937ee27ff3d7350d236975e28c27b7d42e20f92cd037d911d4564bf06e6",
            "_slope_words": "3348a66b97b3ee9c6e94a2d9f031219fa1e20d904d8a68c2d2d4a74c8e12b774",
            "_smallest_finite_exponent": "640240e4995f7d7f12da02c6497772acc6535ee5b5f2d81132b3d1594064bd88",
            "_spread_over_queries": "589ae010dfe5b852008a85d2f0f466c01adc38c295b8d7153692b0ed6f3bdcde",
            "_subnormal_operand_present": "ea3ca2daf0b8fa3d90acb01c6955d74f15c8d197195ae87bb95919bbaa72f215",
            "_take_rows": "0767dc7884435d13374cad541d8bcadbb05003d326803a5005fa5a21c298e4be",
            "empty_envelope_winner": "81acfc54b84844715ac720f674853d1d19f6dec2d5db3e4831daa98992d4d5ff",
            "envelope_at_query": "854a0d9c15ea6bd8725117995277fe897d1c25c3a50d387c8f3b7370dc7f1723",
            "finish_envelope_winner": "d9a0479f3f7ab10b5216c4d8564dac2ae08bcf94a548ecf392fff45e5a3db91a",
            "merge_envelope_winner": "e79380a78def24d31617295f9ee3b5d09972b367a940c1e99ce843af185630e3",
            "published_owner": "4e5b002871689497a60b601f2b5bdfd27264e992973550e527ec44bc2d74f2ee",
        },
    ),
    "src/_lcm/power_mean.py": (
        "c8fcfe79be1aefdc28cfdb9f56d60e9cce10d3f8691f68d51367bb1448b9682c",
        {
            "_applied_to_anchor": "8ea24e16ef48ad2bbaa1d173f1b40ad8f7c3d57187d40aa9a8078b7e13509bf5",
            "_log_term": "0f41976e470fcc93337bfef74d4c81a67ab1443a0ecdddc4ee315de70aea0ac6",
            "weighted_power_mean_of_pair": "da792e683839c597d5f20312e0d9160734542733a588db01f8631e8a0cbbec40",
        },
    ),
    "src/_lcm/regime_building/decoupled.py": (
        "1520c6092fd1a7ed01c8e3fecb13a1f4709cf58f797f9d21bb4b66ca8da40203",
        {
            "DecoupledTasteShockLookup.__call__": "6883eba009945e4751ec982619375e117175ca253818e0fbb01350696fdd4874",
            "DecoupledWithActionParts.__call__": "01fc19843f471644fb801a0c44a019ed8b5b4ff5aa545dd4c1f0ace838bbd2ad",
            "_DecoupledQOverA.__call__": "7885b14062664f1e8f40b182de4460b8b11e7b66e5200b61231bfee8cb70a183",
            "decoupled_logsum": "7fe9c05bdd5981b614392813874602296365e448053649b1816e5b22d0aa7146",
            "get_decoupled_Q_over_a": "00f41df3a0cde3a6f61d206fb726e7d9ed976aa5ca26fd8baf691debf5827bcb",
            "get_decoupled_max_Q_over_a": "d10b87d68b6e08462bbe7222b7dc1815a59ae24f871ad48178d29f06f2b71f9d",
            "household_argmax_and_readout": "ba684c2eb47f2485f8f98fb0c07adb2ff406303bc81fcc902399d82ba2ec7c05",
            "smoothed_profiles": "b196c72d24d53ef0a40f79c63c303f87bfd76b664d83cdb89deb892a49ee64ae",
        },
    ),
    "src/_lcm/utils/counts.py": (
        "ebc2a8d931f0952597032921217a1e6375605877c8469b1e2e2bca352ae05422",
        {
            "add_counts": "db2d0785d6d6da6fb049823981dddeded496da658434ebafe53e74ea612cc389",
            "sum_counts": "b70e0266925151c6ed395233785639146d99e3c5b4b29257d02d5b4e06b9e0f0",
        },
    ),
    "src/_lcm/egm/outer_interpolation.py": (
        "2991f46e1515147ec70f20f9944edca7d71b5e5ba7c3548472c6b66d56e02177",
        {
            "LocalCubicOuterInterpolant._evaluate": "e7963f785d1a666eb6c5a366d0aa8df8e30e0b85e482c79953a05261cb8e20b7",
            "LocalCubicOuterInterpolant.evaluate": "a51e0cae4289f82c46764dc8cc95f567b4bbe808ec605b5b3a9a05fd4b8add9b",
            "LocalCubicOuterInterpolant.evaluate_with_derivative": "d67081973a6a6d05cc30ef162045fbb584aaefad11b6ae4e8e3e9eaca1093dbe",
            "_four_point_slopes": "f8a4087f130096ebc96fbc62353943f52fb9a42f56c2a4ea7f0ac823350df25a",
            "_node_slopes": "beeb0198f8f7b37c45c0427cf29430a038914f257743c5093033fa852c0429b3",
            "_one_sided_parabolic_slope": "eca9188ed71c8d6b89d2cbf6223340e7c426bb498c420c23a3c6e1f57beff339",
            "_pad_state_axes": "1ec236902e5e0a61f990a8e14ab8c2d2c1cad592d7e0c5449c93a4d1d51bb3d6",
            "_prefix_four_point_slopes": "37adc933efa46e466a37f56b6e3e6dffa173ad5c1623415bfbf04fe2bd67b619",
            "_prefix_node_slopes": "08b3948a8d880b27ad7937cda8614aabc81a25e54cf72e73497b9794a3ae8035",
            "_prefix_three_point_slopes": "961a6e00f35499565da3688d57bfba7e593afefb493fe50f7b85f97ef52a45ae",
            "_three_point_slopes": "6788bdd316c7e3344c32b54fe845717ecb1e6260aff3bc0351c3d72c1ada7738",
            "_validate_nodes": "8975e8466087e4713a1bcc63388e129e409c5f49d5875a393e7e6554edb4dbe8",
        },
    ),
    "src/_lcm/egm/outer_refinement.py": (
        "f044a78c768449fa354c2e5628d095bd36175300d039018732c117312a997c67",
        {
            "_consider": "a052637e398e603b7770a005459559bfba8918887cf2895bf21a147ee8d6f692",
            "_node_local_max_mask": "e1d97e99ebcf99b5a3b5208dbd277787681be933238919ab36612e968759a0f6",
            "_tie_band": "32b3d8f23b03bd553979927b93dcc246db895d6c770707c72bb8ac3b20fa2266",
            "safeguarded_continuous_argmax": "cc7b316e781af15bc5cd0328a3095528930900b5093c4702bee571974c79cc60",
            "_fold_exact_outer_nodes": "e9df32cd2c8695c5af2a4569bac6b25e505964ea50072a0aee9d36d97c3133f6",
        },
    ),
    "src/_lcm/optimization/golden_section.py": (
        "84a2ae6165021764d698f7c86d1e7785a61b202f31ad6ebca724eadbf4289c75",
        {
            "_probe": "915fe0a19a68f4e5673649e1556635067439cf4aeeb4f73ce6f5be2c43e0bba4",
            "_shrink_bracket": "ac647724454774536c82fc2ef3f7e3f754b3ec2ec996806623c689bd55c88965",
            "maximize_golden_section": "6d135b6041ecef66524e5d68e34f110bcf0f952bea9f349de2e77b236fbb38dc",
        },
    ),
    "src/_lcm/egm/adaptive_nbegm_producer.py": (
        "94d270f164d8f63b8dc887d2303dce56c075769e782d6262a5b5f884a59d5223",
        {
            "PreparedFloorArguments.__call__": "eb3d5cc2ebf14bb52b8cf70b9104a75afde8678994afa312d455b974d42273ac",
            "_floor_template": "544b38cee8756a30ed368c42dd6d8ea89087208747db1afecb7e6cdb7197e39d",
            "_tuple_roles": "bb1bef6cf945dfee9b3aa06dbc5e1ee0f91dc0701362715bf3df522d160782e3",
            "fold_executed_summaries": "60d9bb1d0e66562224624c048b795c10359073a356cac96a4a023b521764bf90",
            "prepare_nested_inner_kernels": "80c486aa1b55c94f5ae20c45aa46a6dd73935ad5726c5ea4fa7be65784f898b6",
            "with_keeper_floor": "bf63d569586ae05147de7291f4b0c4468449b07d9be2bbf6a07ec97b33e8b355",
        },
    ),
    "src/_lcm/egm/finite_negm_query.py": (
        "30a2841e9e69751be134095cd6ca3aa29b5396e9023d59fa7d22e6556d0ee0fb",
        {
            "_collapse_finite_selection": "d54952a3503a9aa832d3dcf4138fd4fbb4dc0eb7bb2c822aaa31e6e85f7e0bb0",
            "_read_finite_corner_row": "154e4585642371a568af8c784feb41bd67971d9d7cf735c6e70121cca1bca136",
            "_read_finite_native_row": "461552b15ec6b2debcf1b7fcccbe417a193a120121c6c16ef572e00d7cff1ac2",
            "_read_finite_owned_side": "f6a8ae45b87921af882005e25ea6f2060fefd50da0d47c0ab50c0336c76d35dd",
            "_read_finite_resource_gradient": "01f98c910fb79d39aa02e5d285a03d760cbf78fa38381432844585141f6e3b37",
            "_select_finite_outer_profiles": "dc3057df9bc17ccf01c85ca485e312e5c826026678f42482b7caad13f6fa8098",
            "_single_row_finite_corner_read": "7c076e183ff28b93b05d81bf68dde87277e2818b9f20f706f16e5ab6ec8b04c9",
            "_validate_finite_outer_rows": "d7b4832583c9b348b5f67d5cda50f1167e82601700cbcaafca4b07ed41a1ffca",
            "read_finite_outer_choices": "2ceebbb66a96f7fab459f6f9ae71ae4e29427ec53c170c5409babb0846865663",
            "_finite_outer_publication_inputs": "8176a17c1e3dc287568f9deec6068e68692ba821f742d769a879758daf0840e6",
        },
    ),
    "src/_lcm/egm/nbegm_query.py": (
        "cb2eb4d5a6360b7b0cf20f4b963037d62775d6c4abe34c3e0d1c66288a076139",
        {
            "NBEGMQuery._read_at_floor_with_summary": "d524d271c5877f580495ecd0578f1da1995b65336f0d8b64205aa568a23d7f80",
            "NBEGMQuery._read_rows": "a4e4b89b0369f2ddc41c21e1bd76370518b174ecb40185effa90a03af35dae96",
            "NBEGMQuery._read_rows_with_counts": "909c399b5fac4f1edfa58e55732f9bef7540c98f41fda6916e9a85507c3639d2",
            "NBEGMQuery._read_rows_without_counts": "aee4c5f0ae5f6f7407b013bac8519b10ac5a3a7878e8b960e5bd28ff2eb474a4",
            "NBEGMQuery.capabilities": "b053cdd58a0485b7dcb861c1a844ddfe8e2ad0557063933ab22d8fee53f85eb6",
            "NBEGMQuery.evaluate_floor": "737ceac7ef4d790a1c3ac24c51942ca27adb8add8f02cdb01125c088a4d050f8",
            "NBEGMQuery.input_names": "a43a2307b21e7537bf258d031aeb8e3dd5a98b8a5880310eb13730619c2d996d",
            "NBEGMQuery.read_choices": "2e4b8a3f0c00322281262c277df0e0a0108a5910d7080e286d773bd5a28c4660",
            "NBEGMQuery.read_prepared": "99205db423c5e34ea7bc724ff709119f86042b86da5b6207ffc0b50ba91702c0",
            "NBEGMQuery.read_prepared_with_counts": "3925a4b8820e2ca8fa680a20109ce7f1b22c7ddcb9af60dc35c8c9367374ec74",
            "_read_nb_compact_corner": "5d166f6608becd139e4f63384a74a3045a26e8567a476669814b5ea61a0c6d89",
            "_read_nb_compact_corner_rows": "230c65d0de26ded04bd56feb6a4878e18229b5543cc28839701dd42e881de0e9",
            "build_nbegm_query": "37909cbe3d918735f80c67c4ed10b5baa363b0bdd89865cf7a0864a127d82718",
            "_read_scalar_nbegm_owned_row": "88ac89fdeb59871fe7daf82d78dcc8db51a2c1b06024c9e63adf313a36bb96ab",
            "_read_scalar_nbegm_owned_row_with_support": "1bcd0694213a0739d3f199fa40cddcfb06ab463917a04053cd097d85b61c458a",
            "_with_scalar_nbegm_linear_value": "65538662a8bb5d4d7e2259a16e6295987894259cc83637975af6e5a0134a62cd",
            "_validate_nbegm_query_recipe": "f662890fd5485a22bb6454acc45095c4b1d1a0da4880a59e65e04f93c42c2431",
        },
    ),
    "src/_lcm/egm/nbegm_query_model.py": (
        "bcb72bcd12b4a886a91fdcda359f3e141109e7dbec3fd9f37b337e2918fda82c",
        {},
    ),
    "src/_lcm/egm/nested_floor.py": (
        "bb4ca91d408f6668d7d69edbdab270786b8e67465e2ceb95819973059eb90a16",
        {
            "nested_floor_at_cell": "3c3fe42343072f77f5e2bb09395c486f276b0bdc6e29535fa2ecc769e4d65071",
            "prepare_nested_floor": "3b7444f7a765890cde5a49a06f226f112cceb5c67d42c530581b7f7a43136442",
        },
    ),
    "src/_lcm/egm/outer_candidates.py": (
        "ca8b809e77c4bd2f7b775d68e4a1c3a78d05a00dc4c70f30fa508f9e48572cb8",
        {
            "OuterCandidateBank.n_candidates": "a8760c737ea235f9b44a41623e51fb0630aa0b3ec71efb444dec768274e9f447",
            "_stack_leaves": "7fe10133dccd9f90567142a8f66481ca90ca6b85af0de1c1a9cabd70d2a4fdb3",
            "build_outer_candidate_bank": "4e9c9df10670f80d881ada7455c8de344db72fe35617076b5925bfe44f611634",
        },
    ),
    "src/_lcm/solution/negm.py": (
        "a9a688d199e00fdae0bc0e84adc6888e8461e65ebc988d91c0f3827ac5151cc2",
        {
            "_stack_owned_carry_template": "3439fbb5ee9cfa47a76d94e72e77fd2f97503de983ce283eebfe21fa28e6ddbb",
            "_broadcast_over_candidates": "455bdb32bf996b86167c21b74a702b4670c8c4984a8423e9e8e3e0a5fa3373ef",
            "NEGM.build_period_kernels": "0f0f434a07bfdcdaa34fbfc3577cbec974eec7c9ed5fc08de174a9d8a92ddba8",
            "_NEGMPeriodKernel.__call__": "fd2b78ab18abcbdc36389a2bc758d8d47cfb78cc96b98076f7f8894c515f8c6e",
            "_NEGMPeriodKernel.__post_init__": "77e3064b4894e696528043bb949416e0bc458fa399d0ec83028499ce59523233",
            "_NEGMSweepArgumentBuilder.__call__": "8b983f5a4606dda82e7fc4403d32ca88a824ee5a59d8be066e195df46fd591b5",
            "_NestedNodeSolver.__call__": "2ff03e70c062d7feae90dee30a22812754897c87e199ec099e2c907e8b941e65",
            "_build_negm_floor_preparation": "312ced59369d348bf87113a1536d6c311a1d951493583324b91b35b7af77c4cc",
            "_count_nested_current_feasibility": "b7969cf0be9e611f4f5bccac39fe6058126517e78129b121d1484c0098863184",
            "_derive_negm_inner_query_model": "845b68ab3ea9dfca37cd2c3cb36cdc2b48560a79a8b828c3eff6636f518e2e93",
            "_durable_values_at": "9d3340e9c0c8b70b3135cf9d71d2707a66fe119ab0d56416c75b4bfcf242a78a",
            "_keeper_with_prepared_floor": "cf0fa47cea19d2b287ca06c27989c620d64a474925a28e0d22f36d03ab5ecce8",
            "_nested_feasibility_programs": "d9ab1ed7aa08b0e434157e9fdd31bdee258c248c39dc4af9af2f2d2ebba32b67",
            "_nested_outer_sweep_program": "5001ee7448d9830d6c97d19a3771144b0d57cb54e453f88b0af0ab2871137165",
            "_nested_tuple_roles": "c5761dc487f18c36eb3ff49f085163b44861e08e73023c5bc64c8fda12966b7a",
            "_periodized_function_groups": "b0f1eed0a06ecab7c717de3f20050b4b86e5165aebc1ed90b4883b0cb9a0f797",
            "_run_nested_feasibility_kernel": "06999ddabc2b436942f238fd2cb009050a2f9023290eada87d889f2fedeb08e8",
            "_stacked_nested_carry_role": "8d55a730864d1d0843cff7948e471a662fd3e389ee9535e16dd5f4cc6657da62",
            "_stacked_nested_carry_roles": "2e7a7fe5b302f507a6ddce10660f07babfb5eb4e18863d971c86725d8e57275f",
            "_with_declared_keeper_reads": "4219d5a314377a0803514346d1d4a0efa238fdae1ef98e6d890287acdb9c25f5",
        },
    ),
    "src/_lcm/solution/nnbegm.py": (
        "a16d1ecc62212c2b12dcf9bd63558ad7e255e6b5177eedd53e3c055e2d78ea85",
        {
            "NNBEGM.build_period_kernels": "139d8b1c477d65ca92778d599d19562374cfdf498ad2872975c69271f7d95ade",
            "_AdaptiveNNBEGMPeriodKernel._solve_outer": "e3d6fb7bb21e5e14bb967debf4183c4d4d35c0eccf337ce923d3ed1201304077",
            "_AdaptiveNodeSolver.__call__": "0d6c826b0f5cdb7c85adde85616d1316ec498d6bab61e32a520ead0c73c25f48",
            "_FiniteNNBEGMPeriodKernel._solve_outer": "1a3db62769a1b5882f6a4725747f2f43403371b0be6182839051c9598ce86e6c",
            "_NNBEGMPeriodKernel.__call__": "29ca3cb247061c1d5777244509b91855e5e635c87354d09465d55ee73424c4de",
            "_NNBEGMPeriodKernel.__post_init__": "c0ed35365e560c2c1ec1b899f5d03edab779069bc42ec4a51b7f4100c238f149",
            "_NNBEGMPeriodKernel._solve_adjuster_node": "694e13b49ece62a292ea8f9c9323c67a067a69222b89f06021223354644df981",
            "_NNBEGMPeriodKernel._solve_keeper": "3a326d191f2bf572ad243feee97b5a41068b73a08e4d81848fd611e3bfcaee59",
            "_NestedArgumentBuilder.__call__": "14510e3e5992d8dee52ce861c42c93d60257a931c5657eb1d8d389140d39631a",
            "_conditional_nnbegm_banks": "7d40b01eba272c1ed282551357942d3396818bbb5c6185f3915a0fa173737995",
            "_nnbegm_outer_replay_function": "e1ddb684298d1e5397c624f4061424f81ec4db3935030c94b416ddf021843109",
            "_nnbegm_query_period_groups": "862b4e66ed1922aaedaf6fab121dc27bc5d5b7c0b7fdc50dee44a771ad357323",
            "_prepare_nnbegm_query_inner_pair": "8a167281c26bba4c75a6cb4adf4de19cc5ae7b6b2e52cd71d5b64426e5980c0a",
        },
    ),
    "src/_lcm/egm/upper_envelope/__init__.py": (
        "9d3bd1819ccb1023b060c5f4f8afd232d0e1169c809fe57ed7fb10f4737798bd",
        {
            "_exact_backend": "67d4e78cbd54468f59945c5a757239b1ff8d1889588d74073a3c4ef778f823b6",
        },
    ),
    "src/_lcm/egm/upper_envelope/segment_envelope.py": (
        "90d406c13e2cdba43e0b63b796d0c3ec55f3fbe33e54e808537da3d6e2801ff8",
        {
            "refine_envelope_exact": "c3f35e20c465e819439e7b88b743107234881c6e8ad617fba45eb5838bc0839b",
        },
    ),
}

_SELECTED_PINS: set[tuple[str, str]] = set()


type SourceText = str
type SourcePath = str


class DirectFlowReport(TypedDict):
    ok: bool
    result: str
    errors: list[str]
    offending_paths: list[str]
    routes: dict[str, str]
    certified_corridor_sources: list[SourcePath]
    source_seals: dict[str, str]


class MutationCase(TypedDict):
    path: str
    rejected: bool
    errors: list[str]
    offending_paths: list[str]


class DirectMutationControls(TypedDict):
    current_iid_mutations: dict[str, MutationCase]
    current_iid_names_match_expected: bool
    admitted_current_iid_mutations: list[str]
    clean: DirectFlowReport
    mutations: dict[str, MutationCase]
    mutation_count: int
    expected_mutation_count: int
    mutation_count_matches_expected: bool
    mutation_names_sha256: str
    expected_mutation_names_sha256: str
    mutation_names_match_expected: bool
    admitted_mutations: list[str]
    action_partition_mutations: dict[str, MutationCase]
    action_partition_mutation_count: int
    action_partition_names_match_expected: bool
    admitted_action_partition_mutations: list[str]
    normal_process_mutations: dict[str, MutationCase]
    normal_process_mutation_count: int
    normal_process_names_match_expected: bool
    admitted_normal_process_mutations: list[str]
    allocation_reservation_mutations: dict[str, MutationCase]
    allocation_reservation_mutation_count: int
    allocation_reservation_names_match_expected: bool
    admitted_allocation_reservation_mutations: list[str]
    feasibility_mutations: dict[str, MutationCase]
    feasibility_mutation_count: int
    feasibility_names_match_expected: bool
    admitted_feasibility_mutations: list[str]
    grouped_guard_mutations: dict[str, MutationCase]
    grouped_guard_mutation_count: int
    grouped_guard_names_match_expected: bool
    admitted_grouped_guard_mutations: list[str]
    grouped_mapper_mutations: dict[str, MutationCase]
    grouped_mapper_mutation_count: int
    grouped_mapper_names_match_expected: bool
    admitted_grouped_mapper_mutations: list[str]
    action_grid_mutations: dict[str, MutationCase]
    action_grid_mutation_count: int
    action_grid_names_match_expected: bool
    admitted_action_grid_mutations: list[str]
    uniform_process_mutations: dict[str, MutationCase]
    uniform_process_mutation_count: int
    uniform_process_names_match_expected: bool
    admitted_uniform_process_mutations: list[str]
    supplemental_mutations: dict[str, MutationCase]
    supplemental_mutation_count: int
    supplemental_names_match_expected: bool
    admitted_supplemental_mutations: list[str]
    s03_scalar_mutations: dict[str, MutationCase]
    s03_scalar_mutation_count: int
    s03_scalar_names_match_expected: bool
    admitted_s03_scalar_mutations: list[str]
    owned_query_helper_mutations: dict[str, MutationCase]
    owned_query_helper_mutation_count: int
    owned_query_helper_names_match_expected: bool
    admitted_owned_query_helper_mutations: list[str]
    associated_saving_mutations: dict[str, MutationCase]
    associated_saving_mutation_count: int
    associated_saving_names_match_expected: bool
    admitted_associated_saving_mutations: list[str]
    child_failure_mutations: dict[str, MutationCase]
    child_failure_mutation_count: int
    child_failure_names_match_expected: bool
    admitted_child_failure_mutations: list[str]
    reviewed_prefix_mutations: dict[str, MutationCase]
    reviewed_prefix_mutation_count: int
    reviewed_prefix_names_match_expected: bool
    admitted_reviewed_prefix_mutations: list[str]
    decoupled_bound_mutations: dict[str, MutationCase]
    decoupled_bound_mutation_count: int
    decoupled_bound_names_match_expected: bool
    admitted_decoupled_bound_mutations: list[str]
    retained_prefix_mutations: dict[str, MutationCase]
    retained_prefix_mutation_count: int
    retained_prefix_names_match_expected: bool
    admitted_retained_prefix_mutations: list[str]
    final_nested_mutations: dict[str, MutationCase]
    final_nested_mutation_count: int
    final_nested_names_match_expected: bool
    admitted_final_nested_mutations: list[str]
    outer_helper_mutations: dict[str, MutationCase]
    outer_helper_mutation_count: int
    outer_helper_names_match_expected: bool
    admitted_outer_helper_mutations: list[str]
    child_native_mutations: dict[str, MutationCase]
    child_native_mutation_count: int
    child_native_names_match_expected: bool
    admitted_child_native_mutations: list[str]
    additional_helper_mutations: dict[str, MutationCase]
    additional_helper_mutation_count: int
    additional_helper_names_match_expected: bool
    admitted_additional_helper_mutations: list[str]
    all_rejected: bool


def _surface_pin(source: SourcePath) -> str:
    """Select one certified source's pinned module transport surface."""
    surface = _CORRIDOR_PINS[source][0]
    if surface is None:
        raise ValueError(f"no module transport surface is pinned for {source}")
    _SELECTED_PINS.add((source, source))
    return surface


def _callable_pins(*, source: SourcePath, names: tuple[str, ...]) -> dict[str, str]:
    """Select pinned callable digests of one source, in the order named."""
    pinned = _CORRIDOR_PINS[source][1]
    missing = [name for name in names if name not in pinned]
    if missing:
        raise ValueError(f"no callable pin is stored for {source}: {missing}")
    _SELECTED_PINS.update((source, name) for name in names)
    return {name: pinned[name] for name in names}


def _contracts(
    selection: dict[str, tuple[str, ...]],
) -> dict[str, tuple[str, dict[str, str]]]:
    """Select one family's module surfaces and callable pins from the store."""
    return {
        source: (_surface_pin(source), _callable_pins(source=source, names=names))
        for source, names in selection.items()
    }


def _unselected_pins() -> tuple[tuple[str, str], ...]:
    """Return each stored `(source, name)` pin that no certificate family selects.

    A module surface is named by its source path.
    """
    stored = {
        (source, source)
        for source, (surface, _) in _CORRIDOR_PINS.items()
        if surface is not None
    } | {
        (source, name)
        for source, (_, callables) in _CORRIDOR_PINS.items()
        for name in callables
    }
    return tuple(sorted(stored - _SELECTED_PINS))


_OUTER_HELPER_CONTRACTS = _contracts(_OUTER_HELPER_OWNER_SELECTION)

_ADDITIONAL_HELPER_CONTRACTS = _contracts(_ADDITIONAL_HELPER_OWNER_SELECTION)
_EXPECTED_ADDITIONAL_HELPER_MUTATION_NAMES = frozenset(
    (
        "additional_helper:body:src/_lcm/egm/continuation.py::_build_feature_child_query",
        "additional_helper:body:src/_lcm/egm/continuation.py::_select_feature_child_rows",
        "additional_helper:body:src/_lcm/egm/finite_negm_query.py::_finite_outer_publication_inputs",
        "additional_helper:body:src/_lcm/egm/nbegm_query.py::_read_scalar_nbegm_owned_row",
        "additional_helper:body:src/_lcm/egm/nbegm_query.py::_read_scalar_nbegm_owned_row_with_support",
        "additional_helper:body:src/_lcm/egm/nbegm_query.py::_validate_nbegm_query_recipe",
        "additional_helper:body:src/_lcm/egm/nbegm_query.py::_with_scalar_nbegm_linear_value",
        "additional_helper:body:src/_lcm/egm/nbegm_step.py::_prepare_nbegm_interval_block",
        "additional_helper:body:src/_lcm/egm/outer_refinement.py::_fold_exact_outer_nodes",
        "additional_helper:body:src/_lcm/egm/step_core.py::_assemble_combo_candidates",
        "additional_helper:body:src/_lcm/egm/step_core.py::_mask_dead_combo_rows",
        "additional_helper:body:src/_lcm/execution/internal_outputs.py::_leaf_signature",
        "additional_helper:body:src/_lcm/execution/internal_outputs.py::_published_signature",
        "additional_helper:body:src/_lcm/execution/internal_outputs.py::_tree_signature",
        "additional_helper:body:src/_lcm/execution/internal_outputs.py::assert_internal_inputs",
        "additional_helper:body:src/_lcm/model_processing.py::_validate_callable_borrowing_solver",
        "additional_helper:body:src/_lcm/regime_building/processing.py::_nbegm_evaluated_query_predicates",
        "additional_helper:body:src/_lcm/regime_building/processing.py::_nbegm_query_evaluator_targets",
        "additional_helper:body:src/_lcm/regime_building/processing.py::_nbegm_query_function_pools",
        "additional_helper:body:src/_lcm/regime_building/processing.py::_nbegm_query_row_state_names",
        "additional_helper:body:src/_lcm/regime_building/processing.py::_solver_with_query_authority",
        "additional_helper:body:src/_lcm/solution/dcegm.py::_dcegm_query_slots_and_capabilities",
        "additional_helper:body:src/_lcm/solution/egm.py::_unpack_scalar_child_read",
        "additional_helper:body:src/_lcm/solution/model_authority.py::_validate_query_policy_budget_authority",
        "additional_helper:body:src/_lcm/solution/nbegm.py::_NBEGMActionEligibility.__call__",
        "additional_helper:body:src/_lcm/solution/nbegm.py::_NBEGMScalarChildReads.__call__",
        "additional_helper:body:src/_lcm/solution/nbegm.py::_NBEGMScalarChildReads.read_rows",
        "additional_helper:body:src/_lcm/solution/nbegm.py::_NBEGMTabulatedEulerLaw.__call__",
        "additional_helper:body:src/_lcm/solution/nbegm.py::_RideAlongNBEGMPeriodKernel._consume_output",
        "additional_helper:body:src/_lcm/solution/nbegm.py::_bounded_nbegm_kernel_output",
        "additional_helper:body:src/_lcm/solution/nbegm.py::_fold_nbegm_scalar_read_records",
        "additional_helper:body:src/_lcm/solution/nbegm.py::_nbegm_cell_continuation_columns",
        "additional_helper:body:src/_lcm/solution/nbegm.py::_prepare_nbegm_scalar_child_reads",
        "additional_helper:body:src/_lcm/solution/nbegm.py::_record_nbegm_scalar_child_slots",
        "additional_helper:body:src/_lcm/solution/nbegm.py::_scalar_conditional_nbegm_carry",
        "additional_helper:body:src/_lcm/solution/nbegm.py::_validate_nbegm_integrity_slot_counts",
        "additional_helper:body:src/_lcm/solution/nbegm.py::_with_scalar_nbegm_sampled_run",
        "additional_helper:body:src/_lcm/solution/nnbegm.py::_nnbegm_outer_replay_function",
        "additional_helper:body:src/_lcm/solution/nnbegm.py::_nnbegm_query_period_groups",
        "additional_helper:body:src/_lcm/solution/nnbegm.py::_prepare_nnbegm_query_inner_pair",
        "additional_helper:semantic:invalid_numeric_laundered",
        "additional_helper:semantic:pad_bridge",
        "additional_helper:semantic:paired_marginal_changed",
        "additional_helper:semantic:same_owner_false_link_bridge",
        "additional_helper:semantic:schedule_guard_removed",
        "additional_helper:surface:src/_lcm/egm/nbegm_query.py",
        "additional_helper:surface:src/_lcm/execution/internal_outputs.py",
        "additional_helper:surface:src/_lcm/solution/nbegm.py",
    )
)


def _additional_helper_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Authenticate exact helper bodies and the declared three surface controls."""
    surface, callables = _ADDITIONAL_HELPER_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="additional helper dependency", contracts=callables
    )
    if (
        source in _ADDITIONAL_HELPER_SURFACE_SELECTION
        and _transport_module_surface(tree) != surface
    ):
        errors.append(
            f"additional helper dependency: {source} declaration surface changed"
        )
    return errors


def additional_helper_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Construct the declared forty-six-body, three-surface and five-attack family."""
    return _additional_helper_control_specs(
        repo_root=repo_root, checker=sys.modules[__name__]
    )


def _additional_helper_case_rejected(
    *,
    clean: DirectFlowReport,
    result: DirectFlowReport,
    source: SourcePath,
    diagnostic: str,
) -> bool:
    """Require clean input and every precise new or co-owned declaration refusal."""
    return (
        clean["ok"]
        and clean["result"] == "pass"
        and clean["errors"] == []
        and clean["offending_paths"] == []
        and not result["ok"]
        and result["result"] == "fail"
        and tuple(sorted(result["errors"]))
        == _additional_helper_expected_errors(source=source, diagnostic=diagnostic)
        and result["offending_paths"] == [source]
    )


_CHILD_NATIVE_CONTRACTS = _contracts(_CHILD_NATIVE_OWNER_SELECTION)
_EXPECTED_CHILD_NATIVE_MUTATION_NAMES = frozenset(
    (
        "child_native:body:src/_lcm/egm/upper_envelope/__init__.py::_exact_backend",
        "child_native:body:src/_lcm/egm/upper_envelope/segment_envelope.py::refine_envelope_exact",
        "child_native:overload:changed_stub",
        "child_native:overload:extra_function_binding",
        "child_native:overload:extra_stub",
        "child_native:overload:missing_stub",
        "child_native:overload:overload_alias",
        "child_native:overload:overload_import_removed",
        "child_native:overload:overload_rebinding",
        "child_native:overload:reordered_stubs",
        "child_native:overload:runtime_decorator",
        "child_native:surface:src/_lcm/egm/upper_envelope/__init__.py",
        "child_native:surface:src/_lcm/egm/upper_envelope/segment_envelope.py",
    )
)


def _child_native_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Authenticate native composition bodies and their complete declarations."""
    surface, callables = _CHILD_NATIVE_CONTRACTS[source]
    ordinary = {
        name: digest
        for name, digest in callables.items()
        if name != "refine_envelope_exact"
    }
    errors = _exact_callable_errors(
        tree=tree, label="child native dependency", contracts=ordinary
    )
    if "refine_envelope_exact" in callables:
        try:
            implementation = _select_refine_envelope_exact(
                tree=tree, checker=sys.modules[__name__]
            )
        except ValueError:
            errors.append(
                "child native dependency: refine_envelope_exact overload declarations changed"
            )
        else:
            if (
                _callable_ast_sha256(implementation)
                != callables["refine_envelope_exact"]
            ):
                errors.append(
                    "child native dependency: exact callable corridor 'refine_envelope_exact' changed"
                )
    if _transport_module_surface(tree) != surface:
        errors.append(f"child native dependency: {source} declaration surface changed")
    return errors


def child_native_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Construct the distinct two-body, two-surface and nine-declaration family."""
    return _child_native_control_specs(
        repo_root=repo_root, checker=sys.modules[__name__]
    )


def _child_native_case_rejected(
    *,
    clean: DirectFlowReport,
    result: DirectFlowReport,
    source: SourcePath,
    diagnostic: str,
) -> bool:
    """Require a clean baseline and exactly the native owner's complete refusal."""
    return (
        clean["ok"]
        and clean["result"] == "pass"
        and clean["errors"] == []
        and clean["offending_paths"] == []
        and not result["ok"]
        and result["result"] == "fail"
        and tuple(sorted(result["errors"]))
        == _child_native_expected_errors(source=source, diagnostic=diagnostic)
        and result["offending_paths"] == [source]
    )


_FINAL_NESTED_CONTRACTS = _contracts(
    {
        "src/_lcm/egm/nested_floor.py": (
            "prepare_nested_floor",
            "nested_floor_at_cell",
        ),
        "src/_lcm/egm/finite_negm_query.py": (
            "read_finite_outer_choices",
            "_single_row_finite_corner_read",
            "_read_finite_resource_gradient",
            "_read_finite_corner_row",
            "_read_finite_native_row",
            "_read_finite_owned_side",
            "_validate_finite_outer_rows",
            "_select_finite_outer_profiles",
            "_collapse_finite_selection",
        ),
        "src/_lcm/egm/adaptive_nbegm_producer.py": (
            "_tuple_roles",
            "_floor_template",
            "PreparedFloorArguments.__call__",
            "with_keeper_floor",
            "prepare_nested_inner_kernels",
            "fold_executed_summaries",
        ),
        "src/_lcm/egm/nbegm_query_model.py": (),
        "src/_lcm/egm/nbegm_query.py": (
            "build_nbegm_query",
            "NBEGMQuery.capabilities",
            "NBEGMQuery.input_names",
            "NBEGMQuery.evaluate_floor",
            "NBEGMQuery.read_prepared",
            "NBEGMQuery.read_prepared_with_counts",
            "NBEGMQuery._read_at_floor_with_summary",
            "NBEGMQuery._read_rows_without_counts",
            "NBEGMQuery._read_rows",
            "NBEGMQuery._read_rows_with_counts",
            "_read_nb_compact_corner_rows",
            "_read_nb_compact_corner",
            "NBEGMQuery.read_choices",
        ),
        "src/_lcm/egm/carry.py": ("_get_owned_local_piece",),
        "src/_lcm/egm/nbegm_step.py": ("_single_row_nbegm_query_step",),
        "src/_lcm/solution/negm.py": (
            "_stack_owned_carry_template",
            "_broadcast_over_candidates",
            "NEGM.build_period_kernels",
            "_derive_negm_inner_query_model",
            "_build_negm_floor_preparation",
            "_durable_values_at",
            "_NEGMPeriodKernel.__post_init__",
            "_NEGMPeriodKernel.__call__",
            "_nested_feasibility_programs",
            "_nested_tuple_roles",
            "_stacked_nested_carry_roles",
            "_stacked_nested_carry_role",
            "_keeper_with_prepared_floor",
            "_run_nested_feasibility_kernel",
            "_nested_outer_sweep_program",
            "_count_nested_current_feasibility",
            "_NestedNodeSolver.__call__",
            "_NEGMSweepArgumentBuilder.__call__",
            "_periodized_function_groups",
            "_with_declared_keeper_reads",
        ),
        "src/_lcm/solution/nnbegm.py": (
            "NNBEGM.build_period_kernels",
            "_conditional_nnbegm_banks",
            "_NestedArgumentBuilder.__call__",
            "_NNBEGMPeriodKernel.__post_init__",
            "_NNBEGMPeriodKernel.__call__",
            "_NNBEGMPeriodKernel._solve_keeper",
            "_NNBEGMPeriodKernel._solve_adjuster_node",
            "_FiniteNNBEGMPeriodKernel._solve_outer",
            "_AdaptiveNNBEGMPeriodKernel._solve_outer",
            "_AdaptiveNodeSolver.__call__",
        ),
        "src/_lcm/solution/dcegm.py": (
            "_counted_dcegm_output_roles",
            "_with_nested_feasibility_role",
            "_DCEGMPeriodKernel.retains_current_feasibility",
            "_strip_nested_feasibility",
        ),
        "src/_lcm/solution/nbegm.py": (
            "ride_along_carry_reads",
            "_ride_along_output_roles",
            "_nbegm_bounded_output_roles",
            "_with_nbegm_scalar_output_roles",
            "_with_nbegm_scalar_carry_reads",
            "_NBEGMOwnedSingleAxisCore.__call__",
        ),
        "src/_lcm/solution/feasibility.py": (
            "reduce_continuation_read_counts",
            "merge_continuation_read_counts",
        ),
        "src/_lcm/egm/query_data.py": (),
        "src/_lcm/regime_building/processing.py": (
            "_prepare_nbegm_query_models",
            "_canonical_constraint_routing_inputs",
        ),
        "src/_lcm/egm/outer_candidates.py": (
            "build_outer_candidate_bank",
            "_stack_leaves",
            "OuterCandidateBank.n_candidates",
        ),
    }
)


def _final_nested_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Check each nested helper body and its complete declaration surface."""
    surface, callables = _FINAL_NESTED_CONTRACTS[source]
    overloaded = "NBEGMQuery.read_choices"
    ordinary = {
        name: digest
        for name, digest in callables.items()
        if source != "src/_lcm/egm/nbegm_query.py" or name != overloaded
    }
    errors = _exact_callable_errors(
        tree=tree, label="final nested dependency", contracts=ordinary
    )
    if source == "src/_lcm/egm/nbegm_query.py":
        try:
            implementation = _select_nbegm_query_read_choices(
                tree=tree, checker=sys.modules[__name__]
            )
            if _callable_ast_sha256(implementation) != callables[overloaded]:
                errors.append(
                    "final nested dependency: exact callable corridor "
                    "'NBEGMQuery.read_choices' changed"
                )
        except ValueError as error:
            errors.append(f"final nested dependency: {error}")
    if _transport_module_surface(tree) != surface:
        errors.append(f"final nested dependency: {source} declaration surface changed")
    # One finding once: a refused class selection fails every method pin alike.
    return list(dict.fromkeys(errors))


EXPECTED_FINAL_NESTED_MUTATION_COUNT = 101
EXPECTED_FINAL_NESTED_MUTATION_NAMES_SHA256 = (
    "1511b6ebfe1a5161e8e2585e4c346339f8babf3e25e63556e091af3b2dde5e8a"
)


def final_nested_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Keep all nested controls in a distinct canonically executed population."""
    return _final_nested_control_specs(
        repo_root=repo_root, checker=sys.modules[__name__]
    )


def _final_nested_case_rejected(
    *,
    clean: DirectFlowReport,
    result: DirectFlowReport,
    source: SourcePath,
    diagnostic: str,
) -> bool:
    """Require clean input and the exact new/co-owned error set on one source."""
    return (
        clean["ok"]
        and clean["result"] == "pass"
        and clean["errors"] == []
        and clean["offending_paths"] == []
        and not result["ok"]
        and result["result"] == "fail"
        and tuple(sorted(result["errors"]))
        == _final_nested_expected_errors(source=source, diagnostic=diagnostic)
        and result["offending_paths"] == [source]
    )


_EXPECTED_OUTER_HELPER_MUTATION_NAMES = frozenset(
    {
        "outer_helpers:body:interpolation:evaluate",
        "outer_helpers:body:interpolation:evaluate_derivative",
        "outer_helpers:body:interpolation:evaluate_core",
        "outer_helpers:body:interpolation:pad_axes",
        "outer_helpers:body:interpolation:validate_nodes",
        "outer_helpers:body:interpolation:node_slopes",
        "outer_helpers:body:interpolation:four_point",
        "outer_helpers:body:interpolation:three_point",
        "outer_helpers:body:interpolation:one_sided",
        "outer_helpers:body:interpolation:prefix_node",
        "outer_helpers:body:interpolation:prefix_three",
        "outer_helpers:body:interpolation:prefix_four",
        "outer_helpers:body:search:safeguarded",
        "outer_helpers:body:search:local_max",
        "outer_helpers:body:search:consider",
        "outer_helpers:body:search:tie_band",
        "outer_helpers:body:golden:maximize",
        "outer_helpers:body:golden:probe",
        "outer_helpers:body:golden:shrink",
        "outer_helpers:prefix:capacity_domain",
        "outer_helpers:prefix:ordinary_slopes",
        "outer_helpers:prefix:cubic_early",
        "outer_helpers:prefix:nested_without_cubic",
        "outer_helpers:prefix:secant_reads_padding",
        "outer_helpers:prefix:endpoint_capacity",
        "outer_helpers:prefix:cubic_unclamped",
        "outer_helpers:search:pads_compete",
        "outer_helpers:search:bracket_capacity",
        "outer_helpers:search:objective_not_pinned",
        "outer_helpers:search:exact_nodes_omitted",
        "outer_helpers:search:duplicate_runner_up",
        "outer_helpers:golden:nan_not_sanitized",
        "outer_helpers:golden:interior_tie_right",
        "outer_helpers:golden:cached_value_reprobed",
        "outer_helpers:golden:upper_endpoint_omitted",
        "outer_helpers:golden:loop_callback_replaced",
        "outer_helpers:surface:golden_import_redirected",
        "outer_helpers:surface:prefix_minimum_changed",
        "outer_helpers:surface:golden_result_reordered",
    }
)


def _outer_helper_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Check the explicit primitive bodies beside their exact binding surface."""
    surface, callables = _OUTER_HELPER_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="outer helper dependency", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append(f"outer helper dependency: {source} declaration surface changed")
    return errors


def outer_helper_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Keep all forty primitive body/binding controls in their own population."""
    return _outer_helper_control_specs(repo_root=repo_root)


def _outer_helper_case_rejected(
    *,
    clean: DirectFlowReport,
    result: DirectFlowReport,
    source: SourcePath,
    diagnostic: str,
) -> bool:
    """Require the exact non-seal owner error and path after a clean positive."""
    return (
        clean["ok"]
        and clean["result"] == "pass"
        and clean["errors"] == []
        and clean["offending_paths"] == []
        and not result["ok"]
        and result["result"] == "fail"
        and result["errors"] == [diagnostic]
        and result["offending_paths"] == [source]
    )


def canonical_json[PayloadValue](payload: Mapping[str, PayloadValue]) -> str:
    """Render deterministic JSON for command-line controls."""
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _mutation_name_digest(names: Sequence[str]) -> str:
    """Hash the exact sorted mutation-name family, including its cardinality."""
    payload = ("\n".join(sorted(names)) + "\n").encode()
    return hashlib.sha256(payload).hexdigest()


def _name(*, node: ast.AST | None, expected: str) -> bool:
    return isinstance(node, ast.Name) and node.id == expected


def _is_bounded_result_name(node: ast.AST | None) -> bool:
    """Recognize the exact nominal carrier, including explicit generic arguments."""
    return _name(node=node, expected="BoundedResult") or (
        isinstance(node, ast.Subscript)
        and _name(node=node.value, expected="BoundedResult")
    )


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Subscript) and _is_bounded_result_name(call.func):
        return "BoundedResult"
    """Return only an unqualified direct callee; attributes are not lookalikes."""
    if isinstance(call.func, ast.Name):
        return call.func.id
    return None


def _keyword(*, call: ast.Call, name: str) -> ast.expr | None:
    for item in call.keywords:
        if item.arg == name:
            return item.value
    return None


def _unparse(node: ast.AST | None) -> str | None:
    return ast.unparse(node) if node is not None else None


def _target_names(target: ast.expr) -> tuple[str, ...] | None:
    if isinstance(target, ast.Name):
        return (target.id,)
    if isinstance(target, ast.Tuple) and all(
        isinstance(item, ast.Name) for item in target.elts
    ):
        return tuple(item.id for item in target.elts if isinstance(item, ast.Name))
    return None


def _assigned_names(statement: ast.stmt) -> set[str]:
    targets: list[ast.AST] = []
    if isinstance(statement, ast.Assign):
        targets.extend(statement.targets)
    elif isinstance(statement, ast.AnnAssign | ast.AugAssign):
        targets.append(statement.target)
    elif isinstance(statement, ast.Delete):
        targets.extend(statement.targets)
    found: set[str] = set()
    for target in targets:
        for child in ast.walk(target):
            if isinstance(child, ast.Name):
                found.add(child.id)
    return found


def _stored_name_count(*, node: ast.AST, name: str) -> int:
    """Count every assignment-form store of ``name`` below one AST node."""
    return sum(
        isinstance(child, ast.Name)
        and isinstance(child.ctx, ast.Store)
        and child.id == name
        for child in ast.walk(node)
    )


@functools.lru_cache(maxsize=1024)
def _scope_bindings(
    scope: ast.Module | ast.ClassDef,
) -> dict[str, tuple[ast.stmt, ...]]:
    """Every statement binding each name in one module or class body.

    Keyed by node identity; the cache holds the node, so an identity is never
    reused while cached, and selectors only read the trees they are given.
    """
    return binding_statements(
        tree=ast.Module(body=list(scope.body), type_ignores=[]),
        in_class=isinstance(scope, ast.ClassDef),
    )


def _require_sole_binding(
    *, scope: ast.Module | ast.ClassDef, name: str, node: ast.stmt
) -> None:
    """Refuse a selected definition whose name another statement also binds."""
    statements = _scope_bindings(scope).get(name, ())
    if len(statements) != 1 or statements[0] is not node:
        forms = ", ".join(
            binding_form(statement=s, name=name, with_line=False) for s in statements
        )
        raise ValueError(
            f"expected {name!r} to be bound only by its definition; found {forms}"
        )


@functools.lru_cache(maxsize=1024)
def _class_attribute_stores(tree: ast.Module) -> frozenset[str]:
    """Names whose attributes are assigned, deleted or `setattr`-ed anywhere."""
    names: set[str] = set()
    for node in ast.walk(tree):
        match node:
            case ast.Attribute(value=ast.Name(id=name), ctx=ast.Store() | ast.Del()):
                names.add(name)
            case ast.Call(
                func=ast.Name(id="setattr" | "delattr"), args=[ast.Name(id=name), *_]
            ):
                names.add(name)
    return frozenset(names)


def _rebinds(*, tree: ast.Module, names: set[str]) -> bool:
    """Whether a name is bound other than once (or, for a builtin, at all).

    Every binding form counts: annotated, augmented, conditional and nested
    assignments, imports, definitions, and `global` writes inside functions.
    """
    bindings = _scope_bindings(tree)
    return any(
        len(bindings.get(name, ())) != (0 if hasattr(builtins, name) else 1)
        for name in names
    )


def _definition(*, tree: ast.Module, name: str) -> ast.FunctionDef:
    if name == "_read_one_row_dc_child":
        return select_checked_dc_runtime(
            tree=tree, qualname=name, checker=sys.modules[__name__]
        )
    matches = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one top-level function {name!r}, found {len(matches)}"
        )
    _require_sole_binding(scope=tree, name=name, node=matches[0])
    return matches[0]


def _guarded_binding(
    *,
    tree: ast.Module,
    outer_name: str,
    nested_name: str,
    taste_shocks: bool,
) -> ast.Call:
    """Resolve the signature-wrapping call one ``has_taste_shocks`` arm binds.

    Each arm binds the returned reducer to exactly one
    ``with_signature(<kernel instance>, ...)`` call, and the builder itself
    defines no callable of its own, so nothing the reducer reads outlives the
    build that produced it.
    """
    outer = _definition(tree=tree, name=outer_name)
    guards = [
        statement
        for statement in outer.body
        if isinstance(statement, ast.If)
        and ast.unparse(statement.test) == "has_taste_shocks"
    ]
    if len(guards) != 1:
        raise ValueError(
            f"expected one direct has_taste_shocks guard in {outer_name!r}, found {len(guards)}"
        )
    guard = guards[0]
    nested_scopes = [
        node
        for node in ast.walk(outer)
        if node is not outer
        and isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda
        )
    ]
    route = "taste-shock" if taste_shocks else "ordinary"
    if nested_scopes or len(guard.body) != 1 or len(guard.orelse) != 1:
        raise ValueError(
            f"expected the {route} arm of {outer_name!r} to bind {nested_name!r} "
            f"in one statement and the builder to define no callable of its own; "
            f"found {len(nested_scopes)} nested scopes and branch lengths "
            f"{len(guard.body)}/{len(guard.orelse)}"
        )
    statement = (guard.body if taste_shocks else guard.orelse)[0]
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and _target_names(statement.targets[0]) == (nested_name,)
        and isinstance(statement.value, ast.Call)
        and _call_name(statement.value) == "with_signature"
    ):
        raise ValueError(
            f"the {route} arm of {outer_name!r} does not bind {nested_name!r} to "
            "one signature-wrapped kernel"
        )
    return statement.value


# Construction keywords of a taste-shock max-Q kernel, in declaration order.
_TASTE_KERNEL_FIELDS = (
    "Q_and_F",
    "n_discrete_action_axes",
    "members",
    "pareto_weights",
)

# Construction keywords of a hard-max max-Q kernel, in declaration order.
_HARD_MAX_KERNEL_FIELDS = ("Q_and_F", "members", "pareto_weights")


def _binding_kernel(
    *, tree: ast.Module, call: ast.Call, class_name: str, fields: tuple[str, ...]
) -> ast.FunctionDef:
    """Return the ``__call__`` of the kernel class one binding constructs.

    The construction names the route's own kernel class and passes exactly
    ``fields``, each the builder local of the same name, so an arm cannot hand
    the kernel a narrowed axis count, a disabled collective route, or any value
    the builder did not compute for it.
    """
    if len(call.args) != 1 or not isinstance(call.args[0], ast.Call):
        raise ValueError("the signature wrapper does not take one kernel instance")
    construction = call.args[0]
    if _call_name(construction) != class_name:
        raise ValueError(
            f"the signature wrapper's kernel is not a plain {class_name} construction"
        )
    named = [
        (keyword.arg, keyword.value)
        for keyword in construction.keywords
        if keyword.arg is not None
    ]
    if construction.args or len(named) != len(construction.keywords):
        raise ValueError(f"{class_name} is not constructed from named builder locals")
    observed = tuple(argument for argument, _ in named)
    if observed != fields:
        raise ValueError(
            f"{class_name} is not constructed from exactly its declared fields; "
            f"expected {fields}, found {observed}"
        )
    rewired = tuple(
        argument
        for argument, value in named
        if not _name(node=value, expected=argument)
    )
    if rewired:
        raise ValueError(
            f"{class_name} fields {rewired} are not the builder locals of the same name"
        )
    return _method_definition(tree=tree, class_name=class_name, method_name="__call__")[
        1
    ]


def _ordinary_kernel(
    *,
    tree: ast.Module,
    outer_name: str,
    nested_name: str,
    class_name: str,
    fields: tuple[str, ...],
) -> tuple[ast.Call, ast.FunctionDef]:
    """Return the binding and kernel from the false arm of ``has_taste_shocks``."""
    call = _guarded_binding(
        tree=tree,
        outer_name=outer_name,
        nested_name=nested_name,
        taste_shocks=False,
    )
    return call, _binding_kernel(
        tree=tree, call=call, class_name=class_name, fields=fields
    )


def _taste_kernel(
    *,
    tree: ast.Module,
    outer_name: str,
    nested_name: str,
    class_name: str,
    fields: tuple[str, ...],
) -> tuple[ast.Call, ast.FunctionDef]:
    """Return the binding and kernel from the true arm of ``has_taste_shocks``."""
    call = _guarded_binding(
        tree=tree,
        outer_name=outer_name,
        nested_name=nested_name,
        taste_shocks=True,
    )
    return call, _binding_kernel(
        tree=tree, call=call, class_name=class_name, fields=fields
    )


def _body_without_docstring(node: ast.FunctionDef) -> list[ast.stmt]:
    """Return executable statements, excluding the function docstring."""
    body = list(node.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body.pop(0)
    return body


def _ast_key(node: ast.AST) -> str:
    """Return a location-independent structural representation."""
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def _callable_ast_sha256(node: ast.FunctionDef) -> str:
    """Hash one callable's exact AST, ignoring only its docstring and locations.

    This is the compact form of the fail-closed allowlist for long transport
    adapters. It includes the signature, annotations, decorators, type
    parameters, and every executable statement; comments, formatting, and a
    documentation-only edit do not force a semantic re-anchor.
    """
    parts: list[str | None] = [
        _ast_key(node.args),
        *(_ast_key(item) for item in node.decorator_list),
        _ast_key(node.returns) if node.returns is not None else None,
        node.type_comment,
        *(_ast_key(item) for item in getattr(node, "type_params", ())),
        *(_ast_key(item) for item in _body_without_docstring(node)),
    ]
    payload = json.dumps(parts, ensure_ascii=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _statements_ast_sha256(statements: Sequence[ast.stmt]) -> str:
    """Hash an exact ordered statement corridor, independent of locations."""
    payload = json.dumps(
        [_ast_key(item) for item in statements],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _exact_callable_errors(
    *,
    tree: ast.Module,
    label: str,
    contracts: dict[str, str],
) -> list[str]:
    """Check exact callable ASTs selected by top-level or ``Class.method`` name."""
    errors: list[str] = []
    for qualname, expected in contracts.items():
        try:
            if "." in qualname:
                class_name, method_name = qualname.split(".", maxsplit=1)
                _, node = _method_definition(
                    tree=tree, class_name=class_name, method_name=method_name
                )
            else:
                node = _definition(tree=tree, name=qualname)
        except ValueError as error:
            errors.append(f"{label}: {error}")
            continue
        actual = _callable_ast_sha256(node)
        if actual != expected:
            errors.append(f"{label}: exact callable corridor {qualname!r} changed")
    return errors


def _class_surface_errors(
    *,
    tree: ast.Module,
    label: str,
    class_name: str,
    fields: tuple[str, ...],
    methods: tuple[str, ...],
    decorators: tuple[str, ...] = ("dataclass(frozen=True, kw_only=True)",),
    bases: tuple[str, ...] = (),
) -> list[str]:
    """Forbid descriptors or magic methods from bypassing an exact corridor."""
    try:
        cls = _class_definition(tree=tree, name=class_name)
    except ValueError as error:
        return [f"{label}: {error}"]
    observed_fields = tuple(
        ast.unparse(item)
        for item in cls.body
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
    )
    observed_methods = tuple(
        item.name for item in cls.body if isinstance(item, ast.FunctionDef)
    )
    errors: list[str] = []
    if (
        tuple(ast.unparse(item) for item in cls.decorator_list) != decorators
        or tuple(ast.unparse(base) for base in cls.bases) != bases
        or cls.keywords
        or observed_fields != fields
        or observed_methods != methods
    ):
        errors.append(f"{label}: {class_name} class surface changed")
    return errors


def _expected_statements(source: SourceText) -> list[ast.stmt]:
    """Parse an allowlisted statement sequence under the running Python AST."""
    return ast.parse(source).body


def _body_matches(*, node: ast.FunctionDef, expected_source: SourceText) -> bool:
    observed = [_ast_key(item) for item in _body_without_docstring(node)]
    expected = [_ast_key(item) for item in _expected_statements(expected_source)]
    return observed == expected


def _expression_matches(*, node: ast.AST | None, source: SourceText) -> bool:
    """Compare one expression with a hard-coded, location-free AST."""
    return node is not None and _ast_key(node) == _ast_key(
        ast.parse(source, mode="eval").body
    )


def _kernel_field(*, node: ast.AST | None, expected: str) -> bool:
    """Match one read of a frozen kernel's field, spelled ``self.<expected>``."""
    return (
        isinstance(node, ast.Attribute)
        and node.attr == expected
        and _name(node=node.value, expected="self")
    )


def _exact_reducer_signature_call(
    *, call: ast.Call, simulate: bool, taste_shocks: bool
) -> bool:
    """Pin the signature wrapper that exposes the exact action/state inputs."""
    if _call_name(call) != "with_signature" or len(call.args) != 1:
        return False
    args_source = (
        '["next_regime_to_V_arr", "taste_shock_key", '
        "*action_names, *state_names, *extra_param_names]"
        if simulate and taste_shocks
        else '["next_regime_to_V_arr", *action_names, *state_names, *extra_param_names]'
    )
    annotation_source = (
        '"tuple[IntND, FloatND]"' if simulate else '"tuple[FloatND, BoolND]"'
    )
    return (
        _expression_matches(node=_keyword(call=call, name="args"), source=args_source)
        and _expression_matches(
            node=_keyword(call=call, name="return_annotation"), source=annotation_source
        )
        and _expression_matches(
            node=_keyword(call=call, name="enforce"), source="False"
        )
        and {item.arg for item in call.keywords}
        == {"args", "return_annotation", "enforce"}
    )


def _nested_reducer_signature(node: ast.FunctionDef) -> bool:
    args = node.args
    return (
        not args.posonlyargs
        and tuple(item.arg for item in args.args) == ("self", "next_regime_to_V_arr")
        and args.vararg is None
        and not args.kwonlyargs
        and not args.kw_defaults
        and args.kwarg is not None
        and args.kwarg.arg == "states_actions_params"
        and not args.defaults
    )


def _positional_signature(
    *,
    node: ast.FunctionDef,
    names: tuple[str, ...],
    defaults: tuple[str, ...] = (),
) -> bool:
    args = node.args
    return (
        not args.posonlyargs
        and tuple(item.arg for item in args.args) == names
        and args.vararg is None
        and not args.kwonlyargs
        and not args.kw_defaults
        and args.kwarg is None
        and tuple(ast.unparse(item) for item in args.defaults) == defaults
    )


def _keyword_only_signature(
    *,
    node: ast.FunctionDef,
    names: tuple[str, ...],
    defaults: tuple[str | None, ...] | None = None,
) -> bool:
    args = node.args
    expected_defaults = (None,) * len(names) if defaults is None else defaults
    return (
        not args.posonlyargs
        and not args.args
        and args.vararg is None
        and tuple(item.arg for item in args.kwonlyargs) == names
        and tuple(
            ast.unparse(item) if item is not None else None for item in args.kw_defaults
        )
        == expected_defaults
        and args.kwarg is None
        and not args.defaults
    )


def _method_keyword_only_signature(
    *,
    node: ast.FunctionDef,
    self_name: str,
    names: tuple[str, ...],
    defaults: tuple[str | None, ...] | None = None,
) -> bool:
    args = node.args
    expected_defaults = (None,) * len(names) if defaults is None else defaults
    return (
        not args.posonlyargs
        and tuple(item.arg for item in args.args) == (self_name,)
        and args.vararg is None
        and tuple(item.arg for item in args.kwonlyargs) == names
        and tuple(
            ast.unparse(item) if item is not None else None for item in args.kw_defaults
        )
        == expected_defaults
        and args.kwarg is None
        and not args.defaults
    )


def _bound_import_names(statement: ast.Import | ast.ImportFrom) -> set[str]:
    names: set[str] = set()
    for alias in statement.names:
        names.add(alias.asname or alias.name.split(".")[0])
    return names


def _relevant_imports(*, tree: ast.Module, names: set[str]) -> list[str]:
    return sorted(
        ast.unparse(statement)
        for statement in tree.body
        if isinstance(statement, ast.Import | ast.ImportFrom)
        and names & _bound_import_names(statement)
    )


class _ScopeBindingVisitor(ast.NodeVisitor):
    """Collect names bound in one lexical scope, excluding nested scopes."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}

    def _bind(self, name: str | None) -> None:
        if name is not None:
            self.counts[name] = self.counts.get(name, 0) + 1

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store | ast.Del):
            self._bind(node.id)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._bind(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._bind(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._bind(node.name)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        del node

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._bind(alias.asname or alias.name.split(".")[0])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            self._bind(alias.asname or alias.name)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self._bind(node.name)
        if node.type is not None:
            self.visit(node.type)
        for statement in node.body:
            self.visit(statement)

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        self._bind(node.name)
        if node.pattern is not None:
            self.visit(node.pattern)

    def visit_MatchStar(self, node: ast.MatchStar) -> None:
        self._bind(node.name)

    def visit_Global(self, node: ast.Global) -> None:
        for name in node.names:
            self._bind(name)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        for name in node.names:
            self._bind(name)


def _scope_binding_counts(statements: list[ast.stmt]) -> dict[str, int]:
    visitor = _ScopeBindingVisitor()
    for statement in statements:
        visitor.visit(statement)
    return visitor.counts


def _statements_match(
    *, observed: Sequence[ast.stmt], expected_source: SourceText
) -> bool:
    """Compare one statement sequence with a hard-coded AST allowlist."""
    return [_ast_key(item) for item in observed] == [
        _ast_key(item) for item in _expected_statements(expected_source)
    ]


def _module_contract_errors(
    *,
    tree: ast.Module,
    label: str,
    relevant_import_names: set[str],
    expected_imports: list[str],
    expected_binding_counts: dict[str, int],
) -> list[str]:
    """Pin critical imports and reject every same-scope shadowing form."""
    errors: list[str] = []
    observed_imports = _relevant_imports(tree=tree, names=relevant_import_names)
    if observed_imports != sorted(expected_imports):
        errors.append(f"{label}: critical import bindings changed")
    counts = _scope_binding_counts(tree.body)
    mismatches = {
        name: (counts.get(name, 0), expected)
        for name, expected in expected_binding_counts.items()
        if counts.get(name, 0) != expected
    }
    if mismatches:
        errors.append(f"{label}: critical module bindings changed: {mismatches}")
    return errors


def _class_definition(*, tree: ast.Module, name: str) -> ast.ClassDef:
    matches = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == name
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one top-level class {name!r}, found {len(matches)}")
    _require_sole_binding(scope=tree, name=name, node=matches[0])
    if name in _class_attribute_stores(tree):
        raise ValueError(f"class {name!r} is patched by an attribute store or setattr")
    return matches[0]


def _method_definition(
    *, tree: ast.Module, class_name: str, method_name: str
) -> tuple[ast.ClassDef, ast.FunctionDef]:
    cls = _class_definition(tree=tree, name=class_name)
    if class_name == "DCEGMQuery" and method_name == "read_choices":
        return cls, select_checked_dc_runtime(
            tree=tree, qualname="DCEGMQuery.read_choices", checker=sys.modules[__name__]
        )
    methods = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == method_name
    ]
    if len(methods) != 1:
        raise ValueError(
            f"expected one {class_name}.{method_name}, found {len(methods)}"
        )
    _require_sole_binding(scope=cls, name=method_name, node=methods[0])
    return cls, methods[0]


def _grid_base_errors(tree: ast.Module) -> list[str]:
    """Forbid inherited interception of concrete grid coordinate materializers."""
    errors: list[str] = []
    try:
        cls = _class_definition(tree=tree, name="Grid")
    except ValueError as error:
        return [f"grid base: {error}"]
    body = list(cls.body)
    has_docstring = bool(
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    )
    if has_docstring:
        body.pop(0)
    expected_names = ("to_jax",)
    if (
        [ast.unparse(base) for base in cls.bases] != ["ABC"]
        or cls.keywords
        or cls.decorator_list
        or len(body) != len(expected_names)
        or not all(isinstance(node, ast.FunctionDef) for node in body)
        or tuple(node.name for node in body if isinstance(node, ast.FunctionDef))
        != expected_names
    ):
        errors.append(
            "grid base: Grid may contain only its docstring and the abstract "
            "coordinate materializer"
        )
        return errors
    expected = {
        "to_jax": (("abstractmethod",), "Int1D | Float1D"),
    }
    for node in body:
        if not isinstance(node, ast.FunctionDef):
            continue
        decorators, returns = expected[node.name]
        if (
            tuple(ast.unparse(item) for item in node.decorator_list) != decorators
            or not _positional_signature(node=node, names=("self",))
            or node.returns is None
            or ast.unparse(node.returns) != returns
            or _body_without_docstring(node)
        ):
            errors.append(f"grid base: Grid.{node.name} contract changed")
    return errors


def _engine_state_action_space_errors(tree: ast.Module) -> list[str]:
    """Pin action publication and replacement to full, order-preserving mappings."""
    errors: list[str] = []
    try:
        _, discrete_names = _method_definition(
            tree=tree,
            class_name="StateActionSpace",
            method_name="discrete_action_names",
        )
        _, action_names = _method_definition(
            tree=tree, class_name="StateActionSpace", method_name="action_names"
        )
        _, actions = _method_definition(
            tree=tree, class_name="StateActionSpace", method_name="actions"
        )
        _, shapes = _method_definition(
            tree=tree, class_name="StateActionSpace", method_name="actions_grid_shapes"
        )
        _, replace = _method_definition(
            tree=tree, class_name="StateActionSpace", method_name="replace"
        )
    except ValueError as error:
        return [f"state-action space: {error}"]
    property_methods = (
        (
            discrete_names,
            (
                "return tuple(name for name in self.state_and_discrete_action_names "
                "if name in self.discrete_actions)"
            ),
        ),
        (
            action_names,
            (
                "names = self.discrete_action_names + self.continuous_action_names\n"
                "if (len(names) != len(self.discrete_actions) + len(self.continuous_actions) "
                "or set(self.continuous_action_names) != self.continuous_actions.keys() "
                "or len(set(names)) != len(names)):\n"
                '    raise ValueError("The action layout must name every action once.")\n'
                "return names"
            ),
        ),
        (
            actions,
            (
                "return frozendict(\n"
                "    dict(self.discrete_actions) | dict(self.continuous_actions)\n"
                ")"
            ),
        ),
        (
            shapes,
            "actions = self.actions\nreturn tuple(len(actions[name]) for name in self.action_names)",
        ),
    )
    for node, expected_body in property_methods:
        if (
            tuple(ast.unparse(item) for item in node.decorator_list) != ("property",)
            or not _positional_signature(node=node, names=("self",))
            or not _body_matches(node=node, expected_source=expected_body)
        ):
            errors.append(
                f"state-action space: StateActionSpace.{node.name} no longer "
                "publishes the full ordered candidate mapping"
            )
    if (
        replace.decorator_list
        or not _method_keyword_only_signature(
            node=replace,
            self_name="self",
            names=("states", "discrete_actions", "continuous_actions"),
            defaults=("None", "None", "None"),
        )
        or not _body_matches(
            node=replace,
            expected_source="states = first_non_none(states, self.states)\n"
            "discrete_actions = first_non_none(discrete_actions, self.discrete_actions)\n"
            "continuous_actions = first_non_none(\n"
            "    continuous_actions, self.continuous_actions\n"
            ")\n"
            "return dataclasses.replace(\n"
            "    self,\n"
            "    states=states,\n"
            "    discrete_actions=discrete_actions,\n"
            "    continuous_actions=continuous_actions,\n"
            ")",
        )
    ):
        errors.append(
            "state-action space: replace no longer preserves every inherited action "
            "mapping unless that mapping is explicitly replaced"
        )
    return errors


def _simulation_state_action_space_errors(tree: ast.Module) -> list[str]:
    """Pin the simulation adapter to a state-only replacement of the completed base."""
    try:
        node = _definition(tree=tree, name="create_regime_state_action_space")
    except ValueError as error:
        return [f"simulation state-action adapter: {error}"]
    expected_body = (
        "states_for_state_action_space = frozendict(\n"
        "    {sn: regime_states[sn] for sn in regime.solution.state_names}\n"
        ")\n"
        "_validate_all_states_present(\n"
        "    provided_states=states_for_state_action_space,\n"
        "    required_state_names=frozenset(regime.solution.state_names),\n"
        ")\n"
        "return base.replace(states=states_for_state_action_space)"
    )
    if (
        node.decorator_list
        or not _keyword_only_signature(
            node=node, names=("regime", "regime_states", "base")
        )
        or not _body_matches(node=node, expected_source=expected_body)
    ):
        return [
            (
                "simulation state-action adapter: completed base actions are "
                "not preserved exactly while current states are installed"
            )
        ]
    return []


def _simulation_state_action_space_caller_errors(tree: ast.Module) -> list[str]:
    """Pin the live simulation caller to the params-completed base without wrapping.

    The first binding is a statement of the function body; a later one rebuilds
    the space from the same adapter after a dissolution route moved rows to a
    projected state in the same regime. Every binding is that exact call.
    """
    try:
        node = _definition(tree=tree, name="_simulate_regime_in_period")
    except ValueError as error:
        return [f"simulation state-action caller: {error}"]
    body = _body_without_docstring(node)
    bindings = _scope_binding_counts(body)
    top_level = [
        statement
        for statement in body
        if isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and _target_names(statement.targets[0]) == ("state_action_space",)
        and isinstance(statement.value, ast.Call)
    ]
    matches = [
        statement
        for statement in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and _target_names(statement.targets[0]) == ("state_action_space",)
    ]
    if len(top_level) != 1 or bindings.get("state_action_space") != len(matches):
        return [
            (
                "simulation state-action caller: expected exactly one live "
                "state_action_space binding"
            )
        ]
    for statement in matches:
        call = statement.value
        if not isinstance(call, ast.Call):
            return ["simulation state-action caller: adapter call changed"]
        if not (
            _call_name(call) == "create_regime_state_action_space"
            and not call.args
            and {item.arg for item in call.keywords}
            == {"regime", "regime_states", "base"}
            and _name(node=_keyword(call=call, name="regime"), expected="regime")
            and _expression_matches(
                node=_keyword(call=call, name="regime_states"),
                source="states[regime_name]",
            )
            and _name(
                node=_keyword(call=call, name="base"),
                expected="base_state_action_space",
            )
        ):
            return [
                (
                    "simulation state-action caller: adapter does not receive the "
                    "exact params-completed base"
                )
            ]
    return []


def _q_and_f_origin(statement: ast.stmt) -> bool:
    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
        return False
    if _target_names(statement.targets[0]) != ("Q_arr", "F_arr"):
        return False
    if not (
        isinstance(statement.value, ast.Call)
        and _kernel_field(node=statement.value.func, expected="Q_and_F")
    ):
        return False
    if statement.value.args:
        return False
    if _unparse(_keyword(call=statement.value, name="next_regime_to_V_arr")) != (
        "next_regime_to_V_arr"
    ):
        return False
    splats = [item.value for item in statement.value.keywords if item.arg is None]
    return len(splats) == 1 and _name(node=splats[0], expected="states_actions_params")


def _exact_action_axes(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and _target_names(statement.targets[0]) == ("action_axes",)
        and ast.unparse(statement.value) == "tuple(range(F_arr.ndim))"
    )


def _frozen_dict_comprehension(node: ast.expr) -> ast.DictComp | None:
    """Return a dict comprehension, bare or as the only argument of `frozendict`."""
    if isinstance(node, ast.DictComp):
        return node
    if (
        isinstance(node, ast.Call)
        and _name(node=node.func, expected="frozendict")
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.DictComp)
    ):
        return node.args[0]
    return None


def _exact_member_split(statement: ast.stmt) -> bool:
    """Allow only a split of the trailing member axis, never an action axis.

    The split may be frozen as `frozendict({...})`: the builtin copies the same
    member arrays into an immutable mapping and changes no candidate.
    """
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and _target_names(statement.targets[0]) == ("member_Q",)
    ):
        return False
    comp = _frozen_dict_comprehension(statement.value)
    if comp is None or not (
        _name(node=comp.key, expected="name") and isinstance(comp.value, ast.Subscript)
    ):
        return False
    if not _name(node=comp.value.value, expected="Q_arr"):
        return False
    slice_node = comp.value.slice
    if not (
        isinstance(slice_node, ast.Tuple)
        and len(slice_node.elts) == 2
        and isinstance(slice_node.elts[0], ast.Constant)
        and slice_node.elts[0].value is Ellipsis
        and _name(node=slice_node.elts[1], expected="index")
    ):
        return False
    if len(comp.generators) != 1:
        return False
    generator = comp.generators[0]
    return (
        _target_names(generator.target) == ("index", "name")
        and isinstance(generator.iter, ast.Call)
        and _call_name(generator.iter) == "enumerate"
        and len(generator.iter.args) == 1
        and _kernel_field(node=generator.iter.args[0], expected="members")
        and not generator.iter.keywords
        and not generator.ifs
        and generator.is_async == 0
    )


def _exact_weights_call(node: ast.expr | None) -> bool:
    return (
        isinstance(node, ast.Call)
        and _call_name(node) == "_evaluate_pareto_weights"
        and not node.args
        and _kernel_field(
            node=_keyword(call=node, name="pareto_weights"), expected="pareto_weights"
        )
        and _frozen_params(_keyword(call=node, name="states_actions_params"))
        and {item.arg for item in node.keywords}
        == {"pareto_weights", "states_actions_params"}
    )


def _frozen_params(node: ast.expr | None) -> bool:
    """Exactly `frozendict(states_actions_params)`."""
    return (
        isinstance(node, ast.Call)
        and _call_name(node) == "frozendict"
        and not node.keywords
        and len(node.args) == 1
        and _name(node=node.args[0], expected="states_actions_params")
    )


def _exact_collective_reducer_assignment(
    *, statement: ast.stmt, simulate: bool
) -> bool:
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.value, ast.Call)
    ):
        return False
    expected_targets = (
        ("argmax_flat", "values", "_dissolution")
        if simulate
        else ("values", "dissolution")
    )
    expected_call = (
        "collective_argmax_and_readout" if simulate else "collective_readout"
    )
    call = statement.value
    return (
        _target_names(statement.targets[0]) == expected_targets
        and _call_name(call) == expected_call
        and not call.args
        and (members := _keyword(call=call, name="members")) is not None
        and ast.unparse(members) == "self.members"
        and _name(node=_keyword(call=call, name="member_Q"), expected="member_Q")
        and _name(node=_keyword(call=call, name="feasibility"), expected="F_arr")
        and _exact_weights_call(_keyword(call=call, name="weights"))
        and _name(node=_keyword(call=call, name="action_axes"), expected="action_axes")
        and {item.arg for item in call.keywords}
        == {"members", "member_Q", "feasibility", "weights", "action_axes"}
    )


def _exact_values_stack(node: ast.expr | None) -> bool:
    if not isinstance(node, ast.Call) or ast.unparse(node.func) != "jnp.stack":
        return False
    if len(node.args) != 1 or not isinstance(node.args[0], ast.ListComp):
        return False
    comp = node.args[0]
    if not (
        isinstance(comp.elt, ast.Subscript)
        and _name(node=comp.elt.value, expected="values")
        and _name(node=comp.elt.slice, expected="name")
        and len(comp.generators) == 1
    ):
        return False
    generator = comp.generators[0]
    return (
        _name(node=generator.target, expected="name")
        and _kernel_field(node=generator.iter, expected="members")
        and not generator.ifs
        and generator.is_async == 0
        and _unparse(_keyword(call=node, name="axis")) == "-1"
        and {item.arg for item in node.keywords} == {"axis"}
    )


def _exact_collective_return(*, statement: ast.stmt, simulate: bool) -> bool:
    if not (
        isinstance(statement, ast.Return) and isinstance(statement.value, ast.Tuple)
    ):
        return False
    if simulate:
        return _statements_match(
            observed=[statement],
            expected_source="return jnp.where(_dissolution, -1, argmax_flat), V_stacked",
        )
    return (
        len(statement.value.elts) == 2
        and _exact_values_stack(statement.value.elts[0])
        and _name(node=statement.value.elts[1], expected="dissolution")
    )


def _exact_collective_body(*, body: list[ast.stmt], simulate: bool) -> bool:
    """Allow only the household split, readout, member stack and return."""
    if not (
        len(body) == (5 if simulate else 4)
        and _exact_action_axes(body[0])
        and _exact_member_split(body[1])
        and _exact_collective_reducer_assignment(statement=body[2], simulate=simulate)
    ):
        return False
    if simulate:
        stack = body[3]
        if not (
            isinstance(stack, ast.Assign)
            and len(stack.targets) == 1
            and _target_names(stack.targets[0]) == ("V_stacked",)
            and _exact_values_stack(stack.value)
        ):
            return False
        return _exact_collective_return(statement=body[4], simulate=True)
    return _exact_collective_return(statement=body[3], simulate=False)


def _candidate_value_projection(tree: ast.Module) -> ast.Module:
    """Expose ordinary Q/F identity beneath independently pinned status transport.

    Only exact status wrappers are erased. The source tree's callable and surface
    pins are checked separately; candidate-changing expressions remain visible to
    the route proof and its existing mutation corpus.
    """
    result = copy.deepcopy(tree)
    # This exact adapter is projected only when its independent guard proof holds.
    # A changed/missing guard remains visible to the old candidate-array proof.
    if not _current_iid_builder_guard_errors(tree):
        definition = _definition(tree=result, name="get_max_Q_over_a")
        definition.body = [
            statement
            for statement in definition.body
            if not _statements_match(
                observed=[statement],
                expected_source="if current_iid_plan is not None:\n    max_Q_over_a = current_iid_plan.wrap(max_Q_over_a)",
            )
        ]
        slots = [
            (argument, default)
            for argument, default in zip(
                definition.args.kwonlyargs, definition.args.kw_defaults, strict=True
            )
            if argument.arg != "current_iid_plan"
        ]
        definition.args.kwonlyargs = [argument for argument, _ in slots]
        definition.args.kw_defaults = [default for _, default in slots]
    builders = {"get_max_Q_over_a", "get_argmax_and_max_Q_over_a"}
    reducers = {
        "_HardMaxQOverA",
        "_HardMaxArgmaxQOverA",
        "_SmoothedMaxQOverA",
        "_TasteShockArgmaxQOverA",
    }

    def project(statements: list[ast.stmt]) -> list[ast.stmt]:
        projected: list[ast.stmt] = []
        for original_statement in statements:
            statement = original_statement
            if (
                isinstance(statement, ast.AnnAssign)
                and _name(node=statement.target, expected="output")
                and statement.value is not None
            ):
                statement = ast.Assign(
                    targets=[statement.target], value=statement.value
                )
            if isinstance(statement, ast.Assign) and isinstance(
                statement.value, ast.Call
            ):
                call = statement.value
                if (
                    _target_names(statement.targets[0]) == ("Q_arr", "F_arr")
                    and _call_name(call) == "cast"
                    and len(call.args) == 2
                    and not call.keywords
                    and _unparse(call.args[0]) == "'tuple[FloatND, BoolND]'"
                ):
                    statement.value = call.args[1]
            if isinstance(statement, ast.If):
                statement.body = project(statement.body)
                statement.orelse = project(statement.orelse)
            if isinstance(statement, ast.Assign) and projected:
                previous = projected[-1]
                if (
                    _target_names(statement.targets[0]) == ("Q_arr", "F_arr")
                    and (
                        _expression_matches(
                            node=statement.value,
                            source="evaluated.output if type(evaluated) is BoundedResult else evaluated",
                        )
                        or _expression_matches(
                            node=statement.value,
                            source="_value_and_feasibility(evaluated)",
                        )
                    )
                    and isinstance(previous, ast.Assign)
                    and _target_names(previous.targets[0]) == ("evaluated",)
                ):
                    projected[-1] = ast.Assign(
                        targets=statement.targets, value=previous.value
                    )
                    continue
            if isinstance(statement, ast.Return) and isinstance(
                statement.value, ast.Call
            ):
                call = statement.value
                if (
                    _call_name(call) == "_with_bound_summary"
                    and not call.args
                    and {keyword.arg for keyword in call.keywords}
                    == {"evaluated", "output"}
                    and _unparse(_keyword(call=call, name="evaluated"))
                    in {"evaluated", "out"}
                ):
                    output = _keyword(call=call, name="output")
                    if (
                        isinstance(output, ast.Call)
                        and _call_name(output) == "cast"
                        and len(output.args) == 2
                        and not output.keywords
                        and _unparse(output.args[0]) == "'MaxOutput'"
                    ):
                        output = output.args[1]
                    if _name(node=output, expected="output") and projected:
                        previous = projected[-1]
                        if isinstance(previous, ast.Assign) and _target_names(
                            previous.targets[0]
                        ) == ("output",):
                            output = previous.value
                            projected.pop()
                    statement.value = output
            projected.append(statement)
        return projected

    for definition in result.body:
        if isinstance(definition, ast.FunctionDef) and definition.name in builders:
            definition.body = [
                statement
                for statement in definition.body
                if not _statements_match(
                    observed=[statement],
                    expected_source="action_kernel: ActionFunction = BoundedQAndF(function=Q_and_F) if bound_summary else Q_and_F",
                )
            ]
            for node in ast.walk(definition):
                if isinstance(node, ast.Name) and node.id in {
                    "mapped_action_kernel",
                    "action_kernel",
                }:
                    node.id = "Q_and_F"
                if (
                    isinstance(node, ast.AnnAssign)
                    and _name(node=node.target, expected="max_Q_over_a")
                    and _unparse(node.annotation) == "Callable[..., BoundedMaxOutput]"
                ):
                    node.annotation = ast.parse(
                        "Callable[..., FloatND | tuple[FloatND, BoolND]]", mode="eval"
                    ).body
                if (
                    isinstance(node, ast.AnnAssign)
                    and _name(node=node.target, expected="argmax_and_max_Q_over_a")
                    and _unparse(node.annotation)
                    == "ArgmaxQOverAFunction[CellArgmaxOutput]"
                ):
                    node.annotation = ast.Name(
                        id="ArgmaxQOverAFunction", ctx=ast.Load()
                    )
                if (
                    isinstance(node, ast.Call)
                    and _call_name(node) == "cast"
                    and len(node.args) == 2
                ):
                    aliases = {
                        "Callable[..., BoundedMaxOutput]": "Callable[..., FloatND | tuple[FloatND, BoolND]]",
                        "MaxQOverAFunction[BoundedMaxOutput]": "MaxQOverAFunction",
                    }
                    if (
                        isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                        and node.args[0].value in aliases
                    ):
                        node.args[0].value = aliases[node.args[0].value]
            definition.body = [
                statement
                for statement in definition.body
                if not _statements_match(
                    observed=[statement],
                    expected_source="bound_summary = bool(has_action_integrity(function=Q_and_F))",
                )
                and not _statements_match(
                    observed=[statement],
                    expected_source="if bound_summary:\n    Q_and_F = BoundedQAndF(function=Q_and_F)",
                )
            ]
            for call in ast.walk(definition):
                if isinstance(call, ast.Call) and _call_name(call) in {
                    "productmap",
                    "tiled_productmap",
                    "vmap_1d",
                    "simulation_spacemap",
                }:
                    call.keywords = [
                        keyword
                        for keyword in call.keywords
                        if not (
                            keyword.arg == "bound_summary"
                            and _name(node=keyword.value, expected="bound_summary")
                        )
                    ]
        if isinstance(definition, ast.ClassDef) and definition.name in reducers:
            for method in definition.body:
                if isinstance(method, ast.FunctionDef) and method.name == "__call__":
                    method.body = project(method.body)
                    if isinstance(
                        method.returns, ast.BinOp
                    ) and _is_bounded_result_name(method.returns.right):
                        method.returns = method.returns.left
    return ast.fix_missing_locations(result)


def _productmap_binding_errors(
    *, tree: ast.Module, outer_name: str, nested_name: str
) -> list[str]:
    """Require one unwrapped, unbatched action product and no later rebinding."""
    tree = _candidate_value_projection(tree)
    try:
        outer = _definition(tree=tree, name=outer_name)
    except ValueError as error:
        return [f"{outer_name}: {error}"]
    assignments = [
        statement
        for statement in ast.walk(outer)
        if isinstance(statement, ast.Assign)
        and any(_target_names(target) == ("Q_and_F",) for target in statement.targets)
    ]
    store_count = _stored_name_count(node=outer, name="Q_and_F")
    errors: list[str] = []
    if len(assignments) != 1 or store_count != 1:
        errors.append(
            f"{outer_name}: Q_and_F must be bound exactly once to productmap and "
            f"never shadowed; found {len(assignments)} plain assignments and "
            f"{store_count} assignment-form stores"
        )
    else:
        value = assignments[0].value
        if not (
            isinstance(value, ast.Call)
            and _call_name(value) == "productmap"
            and not value.args
            and _name(node=_keyword(call=value, name="func"), expected="Q_and_F")
            and _name(
                node=_keyword(call=value, name="variables"), expected="action_names"
            )
            and _unparse(_keyword(call=value, name="batch_sizes"))
            == "frozendict.fromkeys(action_names, 0)"
            and {item.arg for item in value.keywords}
            == {"func", "variables", "batch_sizes"}
        ):
            errors.append(
                f"{outer_name}: action productmap is wrapped, filtered, batched, "
                "or does not consume the original Q_and_F"
            )
    # One binding per taste-guard arm, plus the annotation that declares the
    # reducer's type before either arm binds it.
    expected_stores = 3
    if _stored_name_count(node=outer, name=nested_name) != expected_stores:
        errors.append(
            f"{outer_name}: returned reducer {nested_name} is not bound exactly "
            "once per taste-guard arm under one annotation"
        )
    captured_rebindings = any(
        _stored_name_count(node=outer, name=name)
        for name in ("has_taste_shocks", "n_discrete_action_axes")
    )
    if captured_rebindings:
        errors.append(
            f"{outer_name}: taste-route guard or discrete-axis count is rebound"
        )
    return errors


def _max_builder_wiring_errors(tree: ast.Module) -> list[str]:
    """Pin both reducers from inputs, through the guard, to the live return."""
    tree = _candidate_value_projection(tree)
    solve_prefix = r"""_fail_if_co_map_states_not_leading(
    state_names=state_names, co_map_state_names=co_map_state_names
)
extra_param_names = _get_extra_param_names(
    Q_and_F=Q_and_F, action_names=action_names, state_names=state_names
)
extra_param_names = list(
    unique_in_order((*extra_param_names, *pareto_weights.param_names))
)
Q_and_F = productmap(
    func=Q_and_F,
    variables=action_names,
    batch_sizes=frozendict.fromkeys(action_names, 0),
)
"""
    solve_suffix = r"""inner_state_names = tuple(
    name for name in state_names if name not in co_map_state_names
)
mapped = (
    tiled_productmap(
        func=max_Q_over_a,
        variables=inner_state_names,
        width_keyword=cell_width_keyword,
        untiled_variables=untiled_state_names,
        broadcast_variables=broadcast_state_names,
    )
    if cell_width_keyword is not None
    else productmap(
        func=max_Q_over_a,
        variables=inner_state_names,
        batch_sizes=frozendict({name: batch_sizes[name] for name in inner_state_names}),
    )
)
if not co_map_state_names:
    return mapped
mapped = allow_args(mapped)
for state_name, v_arr_in_axes in zip(
    reversed(co_map_state_names), reversed(co_map_v_arr_in_axes), strict=True
):
    mapped = vmap_1d(
        func=mapped,
        variables=(state_name,),
        co_mapped_in_axes=frozendict(
            {"next_regime_to_V_arr": v_arr_in_axes}
        ),
        callable_with="only_args",
    )
return cast("MaxQOverAFunction", allow_only_kwargs(func=mapped, enforce=False))
"""
    solve_prefix += "max_Q_over_a: Callable[..., FloatND | tuple[FloatND, BoolND]]\n"
    simulate_prefix = r"""extra_param_names = _get_extra_param_names(
    Q_and_F=Q_and_F, action_names=action_names, state_names=state_names
)
extra_param_names = list(
    unique_in_order((*extra_param_names, *pareto_weights.param_names))
)
Q_and_F = productmap(
    func=Q_and_F,
    variables=action_names,
    batch_sizes=frozendict.fromkeys(action_names, 0),
)
"""
    simulate_prefix += "argmax_and_max_Q_over_a: ArgmaxQOverAFunction\n"
    contracts = (
        ("get_max_Q_over_a", solve_prefix, solve_suffix),
        (
            "get_argmax_and_max_Q_over_a",
            simulate_prefix,
            "return argmax_and_max_Q_over_a\n",
        ),
    )
    signatures: dict[str, tuple[tuple[str, ...], tuple[str | None, ...]]] = {
        "get_max_Q_over_a": (
            (
                "Q_and_F",
                "batch_sizes",
                "action_names",
                "state_names",
                "n_discrete_action_axes",
                "has_taste_shocks",
                "co_map_state_names",
                "co_map_v_arr_in_axes",
                "members",
                "pareto_weights",
                "cell_width_keyword",
                "untiled_state_names",
                "broadcast_state_names",
            ),
            (
                None,
                None,
                None,
                None,
                "0",
                "False",
                "()",
                "()",
                None,
                None,
                "None",
                "()",
                "()",
            ),
        ),
        "get_argmax_and_max_Q_over_a": (
            (
                "Q_and_F",
                "action_names",
                "state_names",
                "n_discrete_action_axes",
                "has_taste_shocks",
                "members",
                "pareto_weights",
            ),
            (None, None, None, "0", "False", None, None),
        ),
    }
    errors: list[str] = []
    for outer_name, expected_prefix, expected_suffix in contracts:
        try:
            outer = _definition(tree=tree, name=outer_name)
        except ValueError as error:
            errors.append(f"{outer_name}: {error}")
            continue
        if outer.decorator_list:
            errors.append(f"{outer_name}: builder decorators are not allowlisted")
        names, defaults = signatures[outer_name]
        if not _keyword_only_signature(node=outer, names=names, defaults=defaults):
            errors.append(f"{outer_name}: builder signature or defaults changed")
        body = _body_without_docstring(outer)
        guards = [
            (index, statement)
            for index, statement in enumerate(body)
            if isinstance(statement, ast.If)
            and ast.unparse(statement.test) == "has_taste_shocks"
        ]
        if len(guards) != 1:
            errors.append(
                f"{outer_name}: live taste guard count changed: {len(guards)}"
            )
            continue
        index, _guard = guards[0]
        if not _statements_match(
            observed=body[:index], expected_source=expected_prefix
        ):
            errors.append(
                f"{outer_name}: pre-guard Q/action wiring differs from the allowlist"
            )
        if not _statements_match(
            observed=body[index + 1 :], expected_source=expected_suffix
        ):
            errors.append(
                f"{outer_name}: certified reducer is not the exact mapped/returned route"
            )
    errors.extend(
        _module_contract_errors(
            tree=tree,
            label="max-Q builders",
            relevant_import_names={
                "ParetoWeights",
                "allow_args",
                "allow_only_kwargs",
                "build_partitioned_streaming_max_Q_over_a",
                "build_streaming_collective_max_Q_over_a",
                "Any",
                "cast",
                "ClassVar",
                "collective_argmax_and_readout",
                "collective_readout",
                "dataclass",
                "decider_choice",
                "decider_smoothed_readout",
                "EULER_GAMMA",
                "inspect",
                "jax",
                "jnp",
                "math",
                "productmap",
                "tiled_productmap",
                "vmap_1d",
                "with_signature",
                "ScalarFloat",
            },
            expected_imports=[
                "import inspect",
                "import math",
                "from dataclasses import dataclass",
                "from typing import ClassVar, cast",
                "import jax",
                "import jax.numpy as jnp",
                "from dags import with_signature",
                "from _lcm.logsum import EULER_GAMMA",
                (
                    "from _lcm.regime_building.collective import ParetoWeights, collective_argmax_and_readout, collective_readout, decider_choice, decider_smoothed_readout"
                ),
                (
                    "from _lcm.solution.action_streaming import build_partitioned_streaming_max_Q_over_a, build_streaming_collective_max_Q_over_a"
                ),
                "from _lcm.utils.dispatchers import productmap, tiled_productmap, vmap_1d",
                "from _lcm.utils.functools import allow_args, allow_only_kwargs",
                "from lcm.typing import BoolND, FloatND, IntND, ReferenceName, ScalarFloat",
            ],
            expected_binding_counts={
                "ParetoWeights": 1,
                "allow_args": 1,
                "allow_only_kwargs": 1,
                "build_partitioned_streaming_max_Q_over_a": 1,
                "build_streaming_collective_max_Q_over_a": 1,
                "Any": 0,
                "cast": 1,
                "ClassVar": 1,
                "collective_argmax_and_readout": 1,
                "collective_readout": 1,
                "dataclass": 1,
                "decider_choice": 1,
                "decider_smoothed_readout": 1,
                "dict": 0,
                "draw_taste_shock_noise": 1,
                "_household_taste_shock_draw": 1,
                "_stacked_pareto_weights": 1,
                "_HardMaxArgmaxQOverA": 1,
                "_HardMaxQOverA": 1,
                "_SmoothedMaxQOverA": 1,
                "_StreamedMaxQOverA": 1,
                "_TasteShockArgmaxQOverA": 1,
                "enumerate": 0,
                "EULER_GAMMA": 1,
                "get_argmax_and_max_Q_over_a": 1,
                "get_max_Q_over_a": 1,
                "get_streaming_max_Q_over_a": 1,
                "_fail_if_action_width_keyword_collides": 1,
                "inspect": 1,
                "jax": 1,
                "jnp": 1,
                "list": 0,
                "math": 1,
                "productmap": 1,
                "tiled_productmap": 1,
                "range": 0,
                "reversed": 0,
                "tuple": 0,
                "vmap_1d": 1,
                "with_signature": 1,
                "ScalarFloat": 1,
                "zip": 0,
            },
        )
    )
    return errors


_STREAMED_MAX_BUILDER_PINS = _callable_pins(
    source=MAX_Q_SOURCE,
    names=(
        "get_streaming_max_Q_over_a",
        "_fail_if_action_width_keyword_collides",
        "_fail_if_streaming_co_map_layout_is_invalid",
        "_StreamedMaxQOverA.__call__",
    ),
)


def _streamed_max_builder_errors(tree: ast.Module) -> list[str]:
    """Pin streamed VALUE production and fail-closed boundaries."""
    return _exact_callable_errors(
        tree=tree,
        label="streamed max-Q builder",
        contracts=_STREAMED_MAX_BUILDER_PINS,
    )


def _max_kernel_surface_errors(tree: ast.Module) -> list[str]:
    """Pin the five max-Q kernel classes to fields, one ``__call__``, and no more.

    Every corridor above reads the reduction out of a kernel's ``__call__`` and
    its operands out of ``self.<field>``. A property, a descriptor, or a
    ``__post_init__`` on one of these classes could answer a field read with
    something the builder never passed, so the class surface is allowlisted
    exactly: the frozen dataclass decorator, no base and no class keyword, the
    declared fields in order, and ``__call__`` as the only method.
    """
    surfaces = (
        (
            "smoothed max-Q kernel",
            "_SmoothedMaxQOverA",
            (
                "__name__: ClassVar[str] = 'max_Q_over_a'",
                "Q_and_F: ActionFunction",
                "n_discrete_action_axes: int",
                "members: tuple[str, ...]",
                "pareto_weights: ParetoWeights",
            ),
        ),
        (
            "hard-max max-Q kernel",
            "_HardMaxQOverA",
            (
                "__name__: ClassVar[str] = 'max_Q_over_a'",
                "Q_and_F: ActionFunction",
                "members: tuple[str, ...]",
                "pareto_weights: ParetoWeights",
            ),
        ),
        (
            "streamed max-Q kernel",
            "_StreamedMaxQOverA",
            (
                "__name__: ClassVar[str] = 'streamed_max_Q_over_a'",
                "Q_and_F: RawActionFunction",
                "action_names: tuple[ActionName, ...]",
                "members: tuple[str, ...]",
                "pareto_weights: ParetoWeights",
                "q_and_f_arg_names: frozenset[ReferenceName]",
                "action_width_keyword: str",
            ),
        ),
        (
            "taste-shock argmax kernel",
            "_TasteShockArgmaxQOverA",
            (
                "__name__: ClassVar[str] = 'argmax_and_max_Q_over_a'",
                "Q_and_F: ActionFunction",
                "n_discrete_action_axes: int",
                "members: tuple[str, ...]",
                "pareto_weights: ParetoWeights",
            ),
        ),
        (
            "hard-max argmax kernel",
            "_HardMaxArgmaxQOverA",
            (
                "__name__: ClassVar[str] = 'argmax_and_max_Q_over_a'",
                "Q_and_F: ActionFunction",
                "members: tuple[str, ...]",
                "pareto_weights: ParetoWeights",
            ),
        ),
    )
    errors: list[str] = []
    for label, class_name, fields in surfaces:
        errors.extend(
            _class_surface_errors(
                tree=tree,
                label=label,
                class_name=class_name,
                fields=fields,
                methods=("__call__",),
                decorators=("dataclass(frozen=True, kw_only=True, eq=False)",),
            )
        )
    return errors


_FUNCTOOLS_ADAPTER_PINS = _callable_pins(
    source=FUNCTOOLS_SOURCE,
    names=("_split_bound_arguments", "allow_args"),
)


def _functools_adapter_errors(tree: ast.Module) -> list[str]:
    """Pin positional-origin preservation through nested co-map adapters."""
    return _exact_callable_errors(
        tree=tree,
        label="allow-args positional transport",
        contracts=_FUNCTOOLS_ADAPTER_PINS,
    )


_CORE_PROGRAM_TRANSPORT_PINS = _callable_pins(
    source=CORE_PROGRAM_SOURCE,
    names=(
        "ValueRead.__post_init__",
        "ReducedAxis.__post_init__",
        "ReducedAxis.extent",
        "TiledOutputAxis.__post_init__",
        "CoreExecutionRequirements.__post_init__",
        "CoreBuildContext.__post_init__",
        "CoreProgram.__post_init__",
        "MaterializedCoreProgram.__post_init__",
        "ResolvedCoreProgram.__post_init__",
        "core_program_graph",
        "_reject_native_duplicate_authorities",
        "_snapshot_and_validate_graph",
        "_validate_replay_replacements",
        "_validate_program_declaration",
        "_validate_retention_declaration",
        "_validate_retained_artifact_payload_types",
        "_validate_disposition_reason",
        "materialize_core_program",
        "resolve_core_program",
        "resolve_core_program_candidates",
        "_resolve_core_program",
        "select_programs",
        "_validate_core_program",
        "_validate_materialized_declaration",
        "_resolve_input_transfer_plan",
        "_validate_value_reads",
        "_value_read_argument_leaf",
        "_validate_transfer_argument_metadata",
        "_validate_reduced_axis",
        "_validate_tile_width",
        "_validate_coordinate_argument",
        "_validate_width_keyword",
    ),
)


def _core_program_transport_errors(tree: ast.Module) -> list[str]:
    """Pin the sole native program graph through materialization and resolution."""
    errors = _class_surface_errors(
        tree=tree,
        label="core-program value read",
        class_name="ValueRead",
        fields=(
            "target: ValueArtifactAddress",
            "source: ValueConsumerAddress",
            "view: ValueViewDescriptor | None = None",
        ),
        methods=("__post_init__",),
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="core-program reduced axis",
            class_name="ReducedAxis",
            fields=(
                "name: str",
                "coordinate_names: tuple[ActionName, ...]",
                "coordinate_extents: tuple[int, ...]",
                "canonical_order: Literal['c']",
                "reduction: ReductionDeclaration",
                "width_keyword: str",
                "minimum_width: int = 1",
                "alignment: int = 1",
            ),
            methods=("__post_init__", "extent"),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="core-program tiled axis",
            class_name="TiledOutputAxis",
            fields=(
                "name: str",
                "state_names: tuple[StateName, ...]",
                "extent: int",
                "width_keyword: str",
                "minimum_width: int = 1",
                "alignment: int = 1",
                "preferred_alignment: int = 1",
                "halve_on_materialised_gather: bool = False",
            ),
            methods=("__post_init__",),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="core-program execution requirements",
            class_name="CoreExecutionRequirements",
            fields=(
                "reduced_axes: tuple[ReducedAxis, ...] = ()",
                "tiled_axes: tuple[TiledOutputAxis, ...] = ()",
                "value_reads: tuple[ValueRead, ...] = ()",
                "internal_inputs: frozendict[str, InternalInputRef] = frozendict({})",
                "host_axis_names: tuple[str, ...] = ()",
                "internal_schedule: tuple[InternalDispatch, ...] = ()",
                "host_buffers: frozendict[str, ShapeDtypePytree] = frozendict({})",
            ),
            methods=("__post_init__", "axes", "axis_names"),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="core-program build context",
            class_name="CoreBuildContext",
            fields=(
                "next_regime_to_V_arr: frozendict[RegimeName, ValueTemplate]",
                "next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload]",
                "flat_params: frozendict[RegimeName, FlatRegimeParams | FlatEdgeParams]",
                "period: int",
                "edge_regime_to_V_arr: frozendict[RegimeName, ValueTemplate] | None = None",
                "same_period_regime_to_V_arr: frozendict[RegimeName, ValueTemplate] | None = None",
            ),
            methods=("__post_init__",),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="solve build context",
            class_name="SolveBuildContext",
            fields=(
                "state_action_space: StateActionSpace",
                "ages: TimeAxis",
            ),
            methods=(),
            bases=("CoreBuildContext",),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="core-program declaration",
            class_name="CoreProgram",
            fields=(
                "name: str",
                "function: Callable[..., PytreeValue]",
                "argument_builder: CoreArgumentBuilder",
                "requirements: CoreExecutionRequirements",
                "output_roles: OutputRoleTree",
                "disposition: CoreExecutionDisposition",
                "disposition_reason: str | None = None",
                "donation_candidates: tuple[str, ...] = ()",
                "scope: ProgramScope = ProgramScope.ANY",
                "retained_artifact_keys: _RetainedArtifactKeys = ()",
                "retained_artifact_payload_types: _RetainedArtifactPayloadTypes = frozendict({})",
                "replaces_program: str | None = None",
                "internal_outputs: tuple[InternalOutputSpec, ...] = ()",
                "compiler_options: tuple[tuple[str, int], ...] = ()",
                "invariant_binding: InvariantBinding | None = None",
                "checked_variant: _CheckedCoreVariant | None = None",
            ),
            methods=("__post_init__",),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="materialized core-program declaration",
            class_name="MaterializedCoreProgram",
            fields=(
                "name: str",
                "function: Callable[..., PytreeValue]",
                "arguments: CoreArguments",
                "requirements: CoreExecutionRequirements",
                "output_roles: OutputRoleTree",
                "disposition: CoreExecutionDisposition",
                "donation_candidates: tuple[str, ...]",
                "disposition_reason: str | None = None",
                "scope: ProgramScope = ProgramScope.ANY",
                "retained_artifact_keys: tuple[ArtifactKey, ...] = ()",
                "replaces_program: str | None = None",
                "internal_outputs: tuple[InternalOutputSpec, ...] = ()",
                "compiler_options: tuple[tuple[str, int], ...] = ()",
                "invariant_binding: InvariantBinding | None = None",
            ),
            methods=("__post_init__",),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="resolved core-program declaration",
            class_name="ResolvedCoreProgram",
            fields=(
                "name: str",
                "function: Callable[..., PytreeValue]",
                "arguments: frozendict[str, ArgumentTree]",
                "static_kwargs: frozendict[str, int]",
                "requirements: CoreExecutionRequirements",
                "output_roles: OutputRoleTree",
                "disposition: CoreExecutionDisposition",
                "donation_candidates: tuple[str, ...]",
                "tile_widths: frozendict[str, int]",
                "specialization_key: Hashable",
                "input_transfer_plan: tuple[ResolvedValueTransfer, ...]",
                "disposition_reason: str | None = None",
                "scope: ProgramScope = ProgramScope.ANY",
                "retained_artifact_keys: tuple[ArtifactKey, ...] = ()",
                "replaces_program: str | None = None",
                "internal_outputs: tuple[InternalOutputSpec, ...] = ()",
                "compiler_options: tuple[tuple[str, int], ...] = ()",
                "invariant_binding: InvariantBinding | None = None",
            ),
            methods=("__post_init__",),
        )
    )
    try:
        disposition = _class_definition(tree=tree, name="CoreExecutionDisposition")
    except ValueError as error:
        errors.append(f"core-program disposition: {error}")
    else:
        body = list(disposition.body)
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            body.pop(0)
        if (
            [ast.unparse(item) for item in disposition.bases] != ["StrEnum"]
            or disposition.decorator_list
            or disposition.keywords
            or not _statements_match(
                observed=body,
                expected_source="""PLANNED = "planned"
DENSE = "dense"
HOST_DRIVEN = "host_driven"
""",
            )
        ):
            errors.append("core-program disposition contract changed")
    try:
        scope = _class_definition(tree=tree, name="ProgramScope")
    except ValueError as error:
        errors.append(f"core-program scope: {error}")
    else:
        body = list(scope.body)
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            body.pop(0)
        if (
            [ast.unparse(item) for item in scope.bases] != ["StrEnum"]
            or scope.decorator_list
            or scope.keywords
            or not _statements_match(
                observed=body,
                expected_source="""ANY = "any"
VALUES_ONLY = "values-only"
REPLAY = "replay"
ARTIFACT = "artifact"
""",
            )
        ):
            errors.append("core-program scope contract changed")
    version_assignments = list(_scope_bindings(tree).get("_CORE_PROGRAM_VERSION", ()))
    if not _statements_match(
        observed=version_assignments,
        expected_source="_CORE_PROGRAM_VERSION = 8",
    ):
        errors.append("core-program specialization version binding changed")
    errors.extend(
        _exact_callable_errors(
            tree=tree,
            label="core-program provider-to-resolver transport",
            contracts=_CORE_PROGRAM_TRANSPORT_PINS,
        )
    )
    return errors


_INTERNAL_OUTPUTS_TRANSPORT_PINS = _callable_pins(
    source=INTERNAL_OUTPUTS_SOURCE,
    names=(
        "resolve_producer",
        "assert_width_invariant_internal_outputs",
        "consumed_producer_names",
        "internal_input_templates",
    ),
)


def _internal_outputs_transport_errors(tree: ast.Module) -> list[str]:
    """Pin the internal-output resolver a consumer is lowered against.

    A consumer names a producer's declared subtree and is traced against the
    template that subtree publishes; the width invariance check is what lets
    the planner select a producer's width independently of every consumer
    already lowered against it. Each of these four callables is pinned by
    exact AST, so relocating the collision check, the invariance refusal, or
    the traced-argument set into a helper does not evade the proof.
    """
    return _exact_callable_errors(
        tree=tree,
        label="internal-output producer-to-consumer transport",
        contracts=_INTERNAL_OUTPUTS_TRANSPORT_PINS,
    )


_ACTION_STREAMING_PINS = _callable_pins(
    source=ACTION_STREAMING_SOURCE,
    names=(
        "build_streaming_collective_max_Q_over_a",
        "_StreamingCollectiveHardMax.__call__",
        "_bounded_hard_max",
        "_scan_bounded_blocks",
        "_prepare_action_call",
        "_evaluate_block",
        "_evaluate_one_action",
        "_evaluate_collective_block",
        "_trace_block",
        "_empty_bound_status",
        "_empty_query_status",
        "_typed_like",
        "_scan_blocks",
        "_scan_one_block",
        "_add_block",
        "_start_collective_reduction",
        "_reduce_collective_whole_product",
        "_household_objectives",
        "_empty_collective_reduction",
        "_reduce_collective_no_action",
        "_decode_action",
        "_validate_collective_scalar_Q_and_F",
        "_validate_collective_block_Q_and_F",
    ),
)


def _action_streaming_errors(tree: ast.Module) -> list[str]:
    """Pin complete C-order block evaluation and exact reducer delegation."""
    errors = _class_surface_errors(
        tree=tree,
        label="streamed action evaluator",
        class_name="_StreamingCollectiveHardMax",
        fields=(
            "Q_and_F: Callable[..., tuple[FloatND, BoolND]]",
            "action_names: tuple[ActionName, ...]",
            "block_width: int",
            "members: tuple[str, ...]",
            "weights: _MemberWeights",
            "reduction: CollectiveHardMaxReduction",
        ),
        methods=("__call__",),
        decorators=("dataclass(frozen=True)",),
    )
    errors.extend(
        _exact_callable_errors(
            tree=tree,
            label="streamed action evaluator",
            contracts=_ACTION_STREAMING_PINS,
        )
    )
    return errors


_HARD_MAX_STREAMING_REDUCTION_PINS = _callable_pins(
    source=ACTION_REDUCTION_SOURCE,
    names=("HardMaxReduction.semantic_key",),
)


def _hard_max_streaming_reduction_errors(tree: ast.Module) -> list[str]:
    """Pin the hard-max declaration's contract identity."""
    return _exact_callable_errors(
        tree=tree,
        label="hard-max reduction",
        contracts=_HARD_MAX_STREAMING_REDUCTION_PINS,
    )


_COLLECTIVE_HARD_MAX_STREAMING_REDUCTION_PINS = _callable_pins(
    source=COLLECTIVE_ACTION_REDUCTION_SOURCE,
    names=(
        "CollectiveHardMaxReduction.semantic_key",
        "CollectiveHardMaxReduction.initialize",
        "CollectiveHardMaxReduction.add",
        "CollectiveHardMaxReduction.merge",
        "CollectiveHardMaxReduction.finalize",
        "_validate_block_shapes",
        "_winner",
    ),
)


def _collective_hard_max_streaming_reduction_errors(
    tree: ast.Module,
) -> list[str]:
    """Pin the shared-household winner and member-value gather law."""
    return _exact_callable_errors(
        tree=tree,
        label="streamed collective hard-max reduction",
        contracts=_COLLECTIVE_HARD_MAX_STREAMING_REDUCTION_PINS,
    )


_GRID_SEARCH_STREAMED_PROVIDER_PINS = _callable_pins(
    source=GRID_SEARCH_SOURCE,
    names=(
        "_select_action_width_keyword",
        "_select_cell_width_keyword",
        "_select_width_keyword",
        "GridSearch.build_period_kernels",
        "_edge_reference_regimes_for_targets",
        "_classify_action_streaming",
        "_value_reads",
        "_value_read",
    ),
)


_GRID_SEARCH_NATIVE_GRAPH_PINS = _callable_pins(
    source=GRID_SEARCH_SOURCE,
    names=(
        "_GridSearchArgumentBuilder.__call__",
        "_GridSearchArgumentBuilder._with_edge_substitution",
        "_GridSearchArgumentBuilder._edge_reference_args",
        "_GridSearchPeriodKernel.__post_init__",
        "_GridSearchPeriodKernel.core_programs",
        "_GridSearchPeriodKernel.core_program_order",
        "_GridSearchPeriodKernel.with_fixed_params",
        "_GridSearchPeriodKernel.__call__",
    ),
)


def _grid_search_caller_errors(tree: ast.Module) -> list[str]:
    """Pin GridSearch's sole native program declaration and shared builder."""
    errors: list[str] = []
    try:
        cls, method = _method_definition(
            tree=tree, class_name="GridSearch", method_name="build_period_kernels"
        )
    except ValueError as error:
        return [f"solve caller: {error}"]
    if (
        [ast.unparse(item) for item in cls.decorator_list]
        != ["beartype(conf=REGIME_CONF)", "dataclass(frozen=True, kw_only=True)"]
        or [ast.unparse(item) for item in cls.bases] != ["Solver"]
        or cls.keywords
    ):
        errors.append("solve caller: GridSearch class binding/decorators changed")
    args = method.args
    if not (
        not args.posonlyargs
        and tuple(item.arg for item in args.args) == ("self",)
        and args.vararg is None
        and tuple(item.arg for item in args.kwonlyargs) == ("context",)
        and args.kw_defaults == [None]
        and args.kwarg is None
        and not args.defaults
        and not method.decorator_list
    ):
        errors.append("solve caller: build_period_kernels signature changed")
    try:
        disposition_cls = _class_definition(
            tree=tree, name="_ActionStreamingDisposition"
        )
    except ValueError as error:
        errors.append(f"solve caller: {error}")
    else:
        disposition_body = list(disposition_cls.body)
        if (
            disposition_body
            and isinstance(disposition_body[0], ast.Expr)
            and isinstance(disposition_body[0].value, ast.Constant)
            and isinstance(disposition_body[0].value.value, str)
        ):
            disposition_body.pop(0)
        if (
            [ast.unparse(item) for item in disposition_cls.bases] != ["StrEnum"]
            or disposition_cls.decorator_list
            or disposition_cls.keywords
            or not _statements_match(
                observed=disposition_body,
                expected_source='''STREAMED = "streamed"
DENSE_EV1_NONCANONICAL = "deliberately_dense:ev1_canonical_reduction_order"
DENSE_TRIVIAL_ACTION_PRODUCT = "deliberately_dense:trivial_action_product"
DENSE_CO_MAP_REFERENCE_CHANNEL = "deliberately_dense:co_map_with_separate_reference_channel"
DENSE_OFF_GRID_RAISE_COUNT = "deliberately_dense:off_grid_raise_count"
DENSE_DECOUPLED = "deliberately_dense:decoupled"
UNSUPPORTED_EV1_WITHOUT_DISCRETE_ACTION = "unsupported:ev1_without_discrete_action"

@property
def category(self) -> str:
    """Return the stable streamed/deliberately-dense/unsupported category."""
    return self.value.partition(":")[0]
''',
            )
        ):
            errors.append("solve caller: action-streaming disposition contract changed")
    errors.extend(
        _exact_callable_errors(
            tree=tree,
            label="solve caller live streamed provider",
            contracts=_GRID_SEARCH_STREAMED_PROVIDER_PINS,
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="solve caller shared argument builder",
            class_name="_GridSearchArgumentBuilder",
            fields=(
                "regime_name: RegimeName",
                "current_iid_plan: CurrentIIDPlan | None = None",
                "target_regimes: tuple[RegimeName, ...]",
                "edge_reference_regimes: tuple[RegimeName, ...] = ()",
                "edge_target_regimes: tuple[RegimeName, ...] = ()",
            ),
            methods=(
                "__call__",
                "_with_edge_substitution",
                "_edge_reference_args",
            ),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="solve caller native program graph",
            class_name="_GridSearchPeriodKernel",
            fields=(
                "n_runtime_bounds: int = field(default=0, metadata={'fingerprint_omit_if_default': True})",
                "current_iid: bool = field(default=False, metadata={'fingerprint_omit_if_default': True})",
                "_core_programs: frozendict[str, CoreProgram]",
                "landing_checks: tuple[LandingCheck, ...] = field(default=(), metadata={'fingerprint_omit_if_default': True})",
            ),
            methods=(
                "__post_init__",
                "core_programs",
                "core_program_order",
                "with_fixed_params",
                "__call__",
            ),
        )
    )
    errors.extend(
        _exact_callable_errors(
            tree=tree,
            label="solve caller shared builder and native program graph",
            contracts=_GRID_SEARCH_NATIVE_GRAPH_PINS,
        )
    )
    return errors


_FEASIBILITY_SUMMARY_SURFACE = _surface_pin(FEASIBILITY_SOURCE)
_FEASIBILITY_SUMMARY_PINS = _callable_pins(
    source=FEASIBILITY_SOURCE,
    names=(
        "CountedGridSearch.__call__",
        "FeasibilityKernelOutput.__post_init__",
        "get_feasibility_count_dtype",
        "_fail_if_feasibility_count_exceeds_capacity",
        "add_feasibility_counts",
    ),
)


def _feasibility_summary_errors(tree: ast.Module) -> list[str]:
    """Require the diagnostic wrapper to publish its producer's unchanged value."""
    errors = _class_surface_errors(
        tree=tree,
        label="native feasibility summary",
        class_name="CountedGridSearch",
        fields=(
            "function: Callable[..., BoundedMaxOutput]",
            "current_iid: bool = False",
        ),
        methods=("__call__",),
        decorators=("dataclass(frozen=True, kw_only=True, eq=False)",),
    )
    if _transport_module_surface(tree) != _FEASIBILITY_SUMMARY_SURFACE:
        errors.append("native feasibility summary: module surface changed")
    errors.extend(
        _exact_callable_errors(
            tree=tree,
            label="native feasibility summary",
            contracts=_FEASIBILITY_SUMMARY_PINS,
        )
    )
    try:
        _, method = _method_definition(
            tree=tree, class_name="CountedGridSearch", method_name="__call__"
        )
    except ValueError as error:
        return [*errors, f"native feasibility summary: {error}"]
    if not _body_matches(
        node=method,
        expected_source="""evaluated = self.function(**kwargs)
bounded = evaluated if isinstance(evaluated, BoundedResult) else None
channels = evaluated.output if isinstance(evaluated, BoundedResult) else evaluated
current_iid_invalid = None
match channels:
    case [value, empty, invalid] if self.current_iid:
        current_iid_invalid = jnp.any(invalid)
    case [value, empty] if not self.current_iid:
        pass
    case _:
        msg = 'A grid-search reducer returned other than its value and feasibility channels' + (' and current-law integrity.' if self.current_iid else '.')
        raise TypeError(msg)
_fail_if_feasibility_count_exceeds_capacity(n_states=math.prod(empty.shape))
count_dtype = get_feasibility_count_dtype()
infinite = jnp.any(jnp.isinf(value), axis=-1)
empty_count = jnp.sum(empty, dtype=count_dtype)
other_inf_count = jnp.sum(infinite & ~empty, dtype=count_dtype)
output: CountedGridSearchOutput = (value, empty_count, other_inf_count)
if self.current_iid:
    output = cast('CountedGridSearchOutput', (*output, current_iid_invalid))
return BoundedResult[CountedGridSearchOutput](output=output, bound_status=bounded.bound_status) if bounded is not None else output
""",
    ):
        errors.append("native feasibility summary: producer value or counters changed")
    return errors


_OUTPUT_LAYOUT_PINS = _callable_pins(
    source=OUTPUT_LAYOUT_SOURCE,
    names=(
        "resolve_output_layout",
        "_validate_output_roles",
        "assert_output_layout",
        "_assert_output_metadata",
        "PlannedCore.__post_init__",
        "PlannedCore.__call__",
        "assert_value_leaf_layout",
        "_assert_output_leaf",
        "_resolve_output_leaf",
        "_state_axes_leading_sharding",
        "_state_axis_spec",
        "StateAxesLeading.__post_init__",
    ),
)


def _output_layout_errors(tree: ast.Module) -> list[str]:
    """Pin planned lowering, validation, and identity-return publication."""
    errors: list[str] = []
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="output layout",
            class_name="ResolvedOutputLayout",
            fields=(
                "out_shardings: OutputShardingTree",
                "compilation_key: Hashable",
                "expected_value_shape: tuple[int, ...]",
                "expected_value_dtype: DTypeLike",
                "expected_leaves: tuple[ExpectedOutputLeaf, ...]",
            ),
            methods=(),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="output layout",
            class_name="PlannedCore",
            fields=(
                "compiled: Callable[..., PytreeValue]",
                "layout: ResolvedOutputLayout",
                "tile_widths: frozendict[str, int]",
                "input_transfer_plan: tuple[ResolvedValueTransfer, ...] = ()",
                "internal_input_templates: frozendict[ReferenceName, ShapeDtypePytree] = frozendict({})",
                "shared_copies: SharedTransferCopies | None = field(default=None, compare=False, repr=False)",
                "_pending_work: PendingSolveWork | None = field(default=None, compare=False, repr=False)",
                "donated_arguments: tuple[str, ...] = ()",
                "name: str",
            ),
            methods=("__post_init__", "__call__"),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="output layout",
            class_name="StateAxesLeading",
            fields=(
                "state_names: tuple[StateName, ...]",
                "n_free_leading_axes: int = 0",
                "dtype: DTypeLike | None = None",
                "shape: tuple[int, ...] | None = None",
            ),
            methods=("__post_init__",),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="output layout",
            class_name="ExpectedOutputLeaf",
            fields=(
                "label: str",
                "shape: tuple[int, ...] | None",
                "dtype: DTypeLike | None",
                "sharding: jax.sharding.Sharding",
            ),
            methods=(),
        )
    )
    errors.extend(
        _exact_callable_errors(
            tree=tree,
            label="output layout",
            contracts=_OUTPUT_LAYOUT_PINS,
        )
    )
    assignments = list(_scope_bindings(tree).get("VALUE", ()))
    if not _statements_match(
        observed=assignments,
        expected_source="""VALUE = OutputRole.VALUE
""",
    ):
        errors.append("output layout: logical output-role bindings changed")
    return errors


_VALUE_TRANSFER_PINS = _callable_pins(
    source=VALUE_TRANSFER_SOURCE,
    names=(
        "ValueArtifactAddress.__post_init__",
        "ValueConsumerAddress.__post_init__",
        "ResolvedValueTransfer.__post_init__",
        "resolve_value_transfer",
        "apply_value_transfer",
        "apply_value_transfer_plan",
        "classify_value_transfer",
        "ResolvedValueTransfer.cost",
        "_named_axes",
        "_replace_transfer_leaf",
        "_validate_edge_identity",
        "_validate_replay_leaf_identity",
        "_validate_continuation_leaf_identity",
        "_assert_value_metadata",
        "_normalize_shape",
        "_require_period",
        "_require_name",
        "_require_enum",
        "_validate_path_segment",
        "_require_sharding",
        "_check_sharding_shape",
        "ValueViewDescriptor.__post_init__",
        "ValueViewDescriptor.selected_axes",
        "ValueViewDescriptor.structure_key",
        "ValueViewDescriptor.identity_key",
        "CoordinateSelection.__post_init__",
        "TransferStage.allocates",
        "TransferStage.output_footprint",
        "ResolvedValueTransfer.consumer_shape",
        "ResolvedValueTransfer.selects",
        "ResolvedValueTransfer.delivers_stored_buffer",
        "ResolvedValueTransfer.stages",
        "transfer_result_key",
        "_select_view_blocks",
        "_selection_operands",
        "_select_stored_block",
        "_fail_if_view_mismatches_transfer",
        "_fail_if_selections_invalid",
        "_selection_sharding",
    ),
)


def _value_transfer_errors(tree: ast.Module) -> list[str]:
    """Pin exact target artifacts through immutable source-core input adapters."""
    errors = _class_surface_errors(
        tree=tree,
        label="value transfer artifact address",
        class_name="ValueArtifactAddress",
        fields=(
            "kind: ValueArtifactKind",
            "period: int",
            "regime: RegimeName",
            "target_regime: RegimeName | None = None",
            "artifact_key: ArtifactKey | None = None",
            "leaf_path: tuple[str, ...] = ()",
        ),
        methods=("__post_init__",),
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="value transfer consumer address",
            class_name="ValueConsumerAddress",
            fields=(
                "source_period: int",
                "source_regime: RegimeName",
                "core_key: str",
                "channel: ValueInputChannel",
                "path: tuple[str | int, ...]",
                "argument: str | None = None",
            ),
            methods=("__post_init__",),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="resolved value transfer",
            class_name="ResolvedValueTransfer",
            fields=(
                "target: ValueArtifactAddress",
                "source: ValueConsumerAddress",
                "kind: ValueTransferKind",
                "stored_sharding: jax.sharding.Sharding",
                "source_sharding: jax.sharding.Sharding",
                "expected_shape: tuple[int, ...]",
                "expected_dtype: DTypeLike",
                "reused_by_several_consumers: bool = False",
                "view: ValueViewDescriptor | None = None",
                "specialization_key: Hashable = field(init=False)",
            ),
            methods=(
                "__post_init__",
                "consumer_shape",
                "selects",
                "delivers_stored_buffer",
                "stages",
                "cost",
            ),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="value transfer cost",
            class_name="TransferCost",
            fields=(
                "operation_class: TransferOperationClass",
                "logical_bytes: int",
                "per_device_bytes: int",
                "temporary_bytes: int",
                "devices: tuple[int, ...]",
                "reused_by_several_consumers: bool",
            ),
            methods=(),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="value view coordinate selection",
            class_name="CoordinateSelection",
            fields=(
                "state_name: StateName",
                "start: int",
                "width: int",
                "codes: tuple[int, ...]",
                "keep_axis: bool = False",
            ),
            methods=("__post_init__",),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="value view descriptor",
            class_name="ValueViewDescriptor",
            fields=(
                "artifact: ValueArtifactAddress",
                "leaf: ValueViewLeaf",
                "stored_axis_names: tuple[StateName, ...]",
                "stored_shape: tuple[int, ...]",
                "dtype: DTypeLike",
                "weak_type: bool",
                "consumer_shape: tuple[int, ...]",
                "required_sharding: jax.sharding.Sharding",
                "selections: tuple[CoordinateSelection, ...] = ()",
            ),
            methods=(
                "__post_init__",
                "selected_axes",
                "structure_key",
                "identity_key",
            ),
        )
    )
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="value transfer stage",
            class_name="TransferStage",
            fields=(
                "kind: TransferStageKind",
                "input_shape: tuple[int, ...]",
                "output_shape: tuple[int, ...]",
                "input_sharding: jax.sharding.Sharding",
                "output_sharding: jax.sharding.Sharding",
                "operator: ValueTransferKind | None",
                "item_bytes: int",
            ),
            methods=("allocates", "output_footprint"),
        )
    )
    enum_contracts = {
        "ValueViewLeaf": """SHARED = "shared"
SELECTED = "selected"
""",
        "TransferStageKind": """SELECT = "select"
COMMUNICATE = "communicate"
""",
        "ValueArtifactKind": """REGIME_VALUE = "regime_value"
GATED_CONTINUATION = "gated_continuation"
CONTINUATION_LEAF = "continuation_leaf"
REPLAY_ARTIFACT_LEAF = "replay_artifact_leaf"
""",
        "ValueInputChannel": """NEXT_REGIME_VALUE = "next_regime_to_V_arr"
SAME_PERIOD_VALUE = "same_period_regime_to_V_arr"
EDGE_REFERENCE_VALUE = "edge_reference_regime_to_V_arr"
CONTINUATION_LEAF = "next_regime_to_continuation"
CURRENT_REPLAY_ARTIFACT = "current_replay_artifact"
NEXT_REPLAY_ARTIFACT = "next_replay_artifact"
""",
        "ValueTransferKind": """ALIGNED_LOCAL = "aligned_local"
COPY_TO_SOURCE_LAYOUT = "copy_to_source_layout"
ALL_GATHER = "all_gather"
LOCAL_SLICE = "local_slice"
RESHARD = "reshard"
CROSS_MESH_COPY = "cross_mesh_copy"
""",
        "TransferOperationClass": """LOCAL = "local"
DEVICE_COPY = "device_copy"
COLLECTIVE = "collective"
""",
    }
    for class_name, expected_source in enum_contracts.items():
        try:
            cls = _class_definition(tree=tree, name=class_name)
        except ValueError as error:
            errors.append(f"value transfer: {error}")
            continue
        body = list(cls.body)
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            body.pop(0)
        if (
            [ast.unparse(item) for item in cls.bases] != ["StrEnum"]
            or cls.decorator_list
            or cls.keywords
            or not _statements_match(
                observed=body,
                expected_source=expected_source,
            )
        ):
            errors.append(f"value transfer: {class_name} enum contract changed")

    version_assignments = list(_scope_bindings(tree).get("_VALUE_TRANSFER_VERSION", ()))
    if not _statements_match(
        observed=version_assignments,
        expected_source="_VALUE_TRANSFER_VERSION = 2",
    ):
        errors.append("value transfer: specialization version binding changed")

    errors.extend(
        _exact_callable_errors(
            tree=tree,
            label="value transfer",
            contracts=_VALUE_TRANSFER_PINS,
        )
    )
    errors.extend(
        _module_contract_errors(
            tree=tree,
            label="value transfer",
            relevant_import_names={
                "ArtifactKey",
                "ArtifactFootprint",
                "ExecutionPlanningError",
                "Hashable",
                "Mapping",
                "Protocol",
                "RegimeName",
                "StateName",
                "StrEnum",
                "cast",
                "dataclass",
                "field",
                "fields",
                "is_dataclass",
                "jax",
                "jnp",
                "layout_footprint",
                "math",
                "runtime_checkable",
                "sharding_device_ids",
            },
            expected_imports=[
                "import math",
                "from collections.abc import Hashable, Mapping",
                "from dataclasses import dataclass, field, fields, is_dataclass, replace",
                "from enum import StrEnum",
                "from typing import Protocol, cast, runtime_checkable",
                "import jax",
                "import jax.numpy as jnp",
                "from _lcm.execution.footprint import ArtifactFootprint, layout_footprint, sharding_device_ids",
                "from _lcm.typing import ArgumentTree, DataclassInstance, ReadOnlyHostArray, RegimeName, StateName",
                "from lcm.exceptions import ExecutionPlanningError",
                "from lcm.solver_api import ArtifactKey",
            ],
            expected_binding_counts={
                "ArtifactKey": 1,
                "ArtifactFootprint": 1,
                "CoordinateSelection": 1,
                "ExecutionPlanningError": 1,
                "Hashable": 1,
                "Mapping": 1,
                "Protocol": 1,
                "RegimeName": 1,
                "ResolvedValueTransfer": 1,
                "StrEnum": 1,
                "SharedTransferCopies": 1,
                "SharedTransferCopy": 1,
                "TransferCost": 1,
                "TransferOperationClass": 1,
                "StateName": 1,
                "TransferStage": 1,
                "TransferStageKind": 1,
                "ValueViewDescriptor": 1,
                "ValueViewLeaf": 1,
                "cast": 1,
                "_fail_if_selections_invalid": 1,
                "_fail_if_view_mismatches_transfer": 1,
                "_select_stored_block": 1,
                "_select_value_view": 1,
                "_select_view_blocks": 1,
                "_selection_operands": 1,
                "_selection_sharding": 1,
                "enumerate": 0,
                "max": 0,
                "transfer_result_key": 1,
                "zip": 0,
                "ValueArtifactAddress": 1,
                "ValueArtifactKind": 1,
                "ValueConsumerAddress": 1,
                "ValueInputChannel": 1,
                "ValueTransferKind": 1,
                "_OPERATION_CLASS_BY_KIND": 1,
                "_VALUE_TRANSFER_VERSION": 1,
                "_assert_value_metadata": 1,
                "_check_sharding_shape": 1,
                "_named_axes": 1,
                "_normalize_shape": 1,
                "_replace_transfer_leaf": 1,
                "_require_enum": 1,
                "_require_name": 1,
                "_require_period": 1,
                "_require_sharding": 1,
                "_validate_replay_leaf_identity": 1,
                "_validate_continuation_leaf_identity": 1,
                "_validate_edge_identity": 1,
                "_validate_path_segment": 1,
                "all": 0,
                "any": 0,
                "apply_value_transfer": 1,
                "apply_value_transfer_plan": 1,
                "callable": 0,
                "classify_value_transfer": 1,
                "dataclass": 1,
                "dict": 0,
                "field": 1,
                "frozenset": 0,
                "getattr": 0,
                "isinstance": 0,
                "jax": 1,
                "jnp": 1,
                "layout_footprint": 1,
                "len": 0,
                "list": 0,
                "math": 1,
                "object": 0,
                "resolve_value_transfer": 1,
                "runtime_checkable": 1,
                "set": 0,
                "sharding_device_ids": 1,
                "sorted": 0,
                "tuple": 0,
                "type": 0,
            },
        )
    )
    return errors


_PROCESSING_CALLER_PINS = _callable_pins(
    source=PROCESSING_SOURCE,
    names=("_build_per_agent_decisions_per_period", "process_regimes"),
)


def _processing_caller_errors(tree: ast.Module) -> list[str]:
    """Pin canonical dense reducers and live publication of the program bundle."""
    errors = _exact_callable_errors(
        tree=tree,
        label="simulate caller",
        contracts=_PROCESSING_CALLER_PINS,
    )
    try:
        live = _definition(tree=tree, name="_build_simulation_phase")
    except ValueError as error:
        return [*errors, f"simulate caller: {error}"]
    live_body = _body_without_docstring(live)
    assignments = {
        "draw_plan": """draw_plan = (
    CurrentIIDDrawPlan(
        group_order=tuple(
            name for name in solver_context.user_regimes[regime_name].shocks
            if name in current_iid_bindings
        ),
        bindings=current_iid_bindings,
    )
    if current_iid_bindings
    else None
)""",
        "per_agent_decisions": """per_agent_decisions = _build_per_agent_decisions_per_period(
    current_iid_draw_plan=draw_plan,
    state_action_space=state_action_space,
    Q_and_F_functions=Q_and_F_functions,
    has_taste_shocks=has_taste_shocks,
    members=members,
    pareto_weights=pareto_weights,
)""",
        # The grouped route's dense reducer must reduce the type-local Q/F it is
        # declared beside, never the ordinary one.
        "type_local_per_agent_decisions": """type_local_per_agent_decisions = _build_per_agent_decisions_per_period(
    state_action_space=state_action_space,
    Q_and_F_functions=type_local_Q_and_F_functions,
    has_taste_shocks=has_taste_shocks,
    members=members,
    pareto_weights=pareto_weights,
)""",
        "simulation_context": """simulation_context = dataclass_replace(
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
    current_iid_plans=frozendict({}),
    current_iid_draw_plan=draw_plan,
)""",
        "programs": """programs = build_simulation_programs(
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
)""",
    }
    bindings = _scope_binding_counts(live_body)
    for name, expected in assignments.items():
        observed = [
            statement
            for statement in live_body
            if isinstance(statement, ast.Assign)
            and any(_target_names(target) == (name,) for target in statement.targets)
        ]
        if bindings.get(name) != 1 or not _statements_match(
            observed=observed, expected_source=expected
        ):
            errors.append(f"simulate caller: live {name} transport changed")
    returns = [node for node in ast.walk(live) if isinstance(node, ast.Return)]
    if len(returns) != 1 or live_body[-1] is not returns[0]:
        errors.append("simulate caller: live phase gained a bypass return")
    phase = [
        statement.value
        for statement in live_body
        if isinstance(statement, ast.Assign)
        and any(_target_names(target) == ("phase",) for target in statement.targets)
    ]
    if not (
        bindings.get("phase") == 1
        and len(phase) == 1
        and isinstance(phase[0], ast.Call)
        and _call_name(phase[0]) == "SimulationPhase"
        and _name(node=_keyword(call=phase[0], name="programs"), expected="programs")
        and len(returns) == 1
        and isinstance(returns[0].value, ast.Call)
        and _call_name(returns[0].value) == "_SimulationBuild"
        and _name(node=_keyword(call=returns[0].value, name="phase"), expected="phase")
        and _statements_match(
            observed=returns,
            expected_source="""return _SimulationBuild(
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
)""",
        )
    ):
        errors.append("simulate caller: certified program bundle is not published")
    if any(
        bindings.get(name, 0)
        for name in (
            "has_taste_shocks",
            "_build_per_agent_decisions_per_period",
            "build_simulation_programs",
            "SimulationPhase",
            "_SimulationBuild",
        )
    ):
        errors.append("simulate caller: live taste/program bindings changed")
    errors.extend(
        _module_contract_errors(
            tree=tree,
            label="simulate caller",
            relevant_import_names={
                "get_argmax_and_max_Q_over_a",
                "build_simulation_programs",
                "attach_gated_simulation_programs",
                "SimulationPhase",
            },
            expected_imports=[
                (
                    "from _lcm.engine import EGMPolicyRead, FeasibilityPoolsByPeriod, NBEGMPolicyRead, NNBEGMPolicyRead, Regime, SimulationPhase, SolutionPhase, StateActionSpace, Variables, _fail_if_template_is_misplaced, placed_devices_for_ids"
                ),
                "from _lcm.regime_building.max_Q_over_a import BoundedArgmaxOutput, get_argmax_and_max_Q_over_a",
                "from _lcm.simulation.programs import attach_gated_simulation_programs, build_simulation_programs",
            ],
            expected_binding_counts={
                "get_argmax_and_max_Q_over_a": 1,
                "build_simulation_programs": 1,
                "attach_gated_simulation_programs": 1,
                "SimulationPhase": 1,
                "_build_per_agent_decisions_per_period": 1,
                "id": 0,
                "len": 0,
            },
        )
    )
    return errors


def _transport_surface_statement(statement: ast.stmt) -> ast.stmt:
    """Keep bindings and class schemas while callable bodies are checked separately."""
    result = copy.copy(statement)
    if isinstance(result, ast.FunctionDef | ast.AsyncFunctionDef):
        result.body = [ast.Pass()]
    elif isinstance(result, ast.ClassDef):
        result.body = [
            _transport_surface_statement(item)
            for item in result.body
            if not (
                isinstance(item, ast.Expr)
                and isinstance(item.value, ast.Constant)
                and isinstance(item.value.value, str)
            )
        ]
    return result


def _transport_module_surface(tree: ast.Module) -> str:
    """Pin imports, constants, decorators, schemas and every callable's binding."""
    return _statements_ast_sha256(
        [
            _transport_surface_statement(item)
            for item in tree.body
            if not (
                isinstance(item, ast.Expr)
                and isinstance(item.value, ast.Constant)
                and isinstance(item.value.value, str)
            )
        ]
    )


_SIMULATION_PROGRAM_CORRIDOR_CONTRACTS = _contracts(
    {
        SIMULATION_PROGRAMS_SOURCE: (
            "build_simulation_programs",
            "_decision_programs",
            "attach_gated_simulation_programs",
            "gated_simulation_programs_ready",
            "budgeted_simulation_programs_ready",
            "_GateFoldBody.__call__",
            "_GateRouteBody.__call__",
            "_fail_if_the_streamed_reduction_is_wrong",
            "_decision_agent_arg_names",
            "_decision_value_reads",
            "_decision_body",
            "_StreamedArgmaxQOverA.__call__",
            "_StreamedArgmaxQOverA._household_fold",
            "_AgentTiled.__call__",
            "_evaluate_agent_tile",
            "_ArgumentsBoundAtDispatch.__call__",
        ),
        SIMULATION_PROGRAM_TYPES_SOURCE: (
            "SimulationProgramExecutor.dispatch",
            "SimulationPrograms.forward_decision",
            "transition_output_roles",
            "route_output_roles",
            "agent_axis",
        ),
        SIMULATION_RUNTIME_SOURCE: (
            "CompiledSimulationProgram.__call__",
            "SimulationRuntime.dispatch",
            "SimulationRuntime._bind_prepared_route",
            "SimulationRuntime._publish_prepared_route",
            "_operand_signature",
            "_prepared_route_key",
            "SimulationRuntime.prepare",
            "SimulationRuntime._prepare_materialized",
            "execute_simulation_program",
            "simulation_family_program",
            "_SimulationCandidateCompiler.__call__",
            "_SimulationCandidateCompiler.lower",
            "_SimulationCandidateCompiler._bound",
            "SimulationRuntime.lower_abstract",
            "SimulationRuntime._publish",
            "_materialize_abstract",
            "_with_compiler_memory",
            "_with_agent_extent",
            "_build_context",
            "SimulationRuntime._materialize",
            "SimulationRuntime._require_budget_context",
            "SimulationRuntime.compile_candidate",
            "_CachedSimulationCandidateCompiler.__call__",
            "_simulation_memory",
            "_SimulationResidentBytes.__call__",
            "_simulation_lowering_key",
        ),
        SIMULATION_COMPILE_SOURCE: ("bind_simulation_runtime", "_agent_devices"),
    }
)


def _simulation_program_corridor_errors(
    *, tree: ast.Module, source: SourcePath
) -> list[str]:
    """Pin the reviewed declaration → materialization → dispatch corridor.

    The declaration binds the same Q/F function into either the canonical dense
    argmax or the sealed C-order hard-max fold. Agent tiling maps that body
    without altering action support. Complete per-call arguments materialize
    exactly once; the planner compiles the resolved function, and dispatch calls
    its selected executable with those same placed arguments. Unbudgeted AOT
    prepares the same cache with bounded transient templates; budgeted preparation
    is deferred until live residency is available at the first dispatch.

    The ordinary and the type-local decision families are declared by the same
    pinned per-period builder, and the forward selector that substitutes the
    type-local family on the grouped route is pinned beside them, so both
    families stay inside this corridor.

    Callable ASTs pin these executable bodies independently of refreshable byte
    seals. Separate module surfaces forbid import rebinding, altered constants,
    descriptors or replacement classes from bypassing those body checks.
    """
    surface, callables = _SIMULATION_PROGRAM_CORRIDOR_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="simulation program corridor", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append(
            "simulation program corridor: module bindings or class surface changed"
        )
    return errors


_SIMULATION_DISPATCH_CORRIDOR_CONTRACTS = _contracts(
    {
        "src/_lcm/simulation/gated_routing.py": (
            "gated_route_delta",
            "_is_gated_route_delta",
        ),
        SIMULATION_SOURCE: (
            "_simulate_regime_in_period",
            "_execute_finite_replay",
            "simulate",
            "simulate_with_progress",
            "_simulate_agent_chunk",
            "_agent_chunk_periods",
            "_simulate_windows_period_by_period",
            "_finish_chunk",
            "_commit_unit",
            "_lookup_values_from_indices",
            "_read_external_replay",
            "_replay_nnbegm_candidates",
            "_prepare_nnbegm_candidate_bank",
            "_rank_nnbegm_candidate_bank",
            "_initialize_chunk_state",
        ),
        SIMULATION_TRANSITIONS_SOURCE: (
            "calculate_next_states",
            "transition_lottery_names",
            "transition_random_addresses",
            "calculate_next_regime_membership",
            "_update_regime_ids",
            "_draw_random_regime_ids",
            "_advance_states_for_agents",
        ),
        MODEL_SOURCE: (
            "_validate_sharded_state_capability",
            "_supports_continuous_sharding_vocabulary",
            "_supports_unsharded_continuous_process",
            "Model.__init__",
            "Model._runtime_regimes_for_shape",
            "Model.simulate",
            "Model._simulate_codes",
            "Model._open_entry_allocations",
            # Fixed caller owners flow through both private automatic-solve
            # boundaries without becoming numerical operands or cache keys.
            "Model._solve_from_flat_params",
            "Model._solve_into",
            "Model._solve_compiled",
            "Model._build_external_replay_readers",
            "Model._process_params",
            "Model._process_params_with_writer",
            "Model._canonicalize_params",
            "Model._validate_canonical_params",
            "_simulation_programs",
        ),
        SIMULATION_RANDOM_SOURCE: (
            "canonicalize_simulation_seed",
            "create_simulation_key",
            "_create_simulation_key",
            "generate_simulation_keys",
            "_generate_rowed_simulation_keys",
            "draw_random_seed",
        ),
        # The same typed domain/name/coordinate, uint64 original row and period
        # encoder feeds contiguous, grouped and destination-taste allocations.
        SIMULATION_RANDOM_ADDRESS_SOURCE: (
            "RandomAddress.__post_init__",
            "RandomAddress.words",
            "encode_agent_row",
            "draw_window_keys",
            "_draw_window_keys",
            "draw_row_keys",
            "_fold_address_words",
            "scalar_draw_axis",
            "inverse_cdf_index",
            "draw_categorical_index",
            "_threefry_key_dtype",
            "_row_offset_words",
            "_fold_agent_key",
        ),
        ENGINE_SOURCE: (),
    }
)


def _simulation_dispatch_corridor_errors(
    *, tree: ast.Module, source: SourcePath
) -> list[str]:
    """Pin phase publication and consumption of the selected decision's exact pair.

    The live caller passes complete action grids, states, values and addressed
    random keys to the published period program. It decodes that program's flat
    index through the same completed action grids. Model call-shape publication and
    dispatch share the same executor; phase schemas cannot substitute a property.
    """
    surface, callables = _SIMULATION_DISPATCH_CORRIDOR_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="simulation dispatch corridor", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append(
            "simulation dispatch corridor: publication or module surface changed"
        )
    return errors


_SIMULATION_ADAPTER_CONTRACTS = _contracts(
    {
        # Pandas validates labels and assembles numeric host arrays before the same
        # admitted writer used by ordinary inputs. Recursion keeps that writer and
        # completed leaves stay owned until the complete mapping is published.
        PANDAS_UTILS_SOURCE: (
            "initial_conditions_from_dataframe",
            "_role_codes_from_labels",
            "_write_pandas_array",
            "convert_series_in_params",
            "_convert_param_value",
            "array_from_series",
            "_scatter_series",
            "initial_conditions_from_dataframe_with_writer",
            "convert_series_in_params_with_writer",
            "_convert_container",
        ),
        LCM_TYPING_SOURCE: ("CanonicalArrayWriter.with_written",),
        DTYPES_SOURCE: (
            "canonical_float_dtype",
            "safe_to_int_dtype",
            "safe_to_float_dtype",
            "safe_to_int_dtype_with_writer",
            "safe_to_float_dtype_with_writer",
        ),
        PARAMS_PROCESSING_SOURCE: (
            "cast_params_to_canonical_dtypes",
            "_cast_leaves_to_canonical_dtype",
        ),
        SIMULATION_ENTRY_ALLOCATIONS_SOURCE: (
            "SimulationEntryAllocations.snapshot",
            "SimulationEntryAllocations.solve_input_roots",
            "SimulationEntryAllocations.with_stage",
            "_pad_initial_leaf",
            "SimulationEntryAllocations.with_written",
            "SimulationEntryAllocations.with_published",
            "SimulationEntryAllocations.with_padded",
            "SimulationEntryAllocations.with_solution",
            "SimulationEntryAllocations.with_solve_parameters",
            "SimulationEntryAllocations.with_query_solve_parameters",
            "SimulationEntryAllocations.with_query_view",
            "SimulationEntryAllocations.replaced",
        ),
        # The entry coordinator preserves both validation families and passes the
        # real retained inventory to each newly profiled summary allocation.
        INITIAL_CONDITIONS_SOURCE: (
            "validate_simulation_inputs",
            "_preflight_memory",
            "_discrete_initial_specs",
            "_pack_initial_summary",
            "_read_initial_cohorts",
            "validate_initial_conditions",
            "_collect_feasibility_errors",
            "_regime_views_by_start_pool",
            "_constraints_read_age_specialized_functions",
            "_check_regime_feasibility",
            "_regime_feasibility_mask",
            "_run_profiled_feasibility",
            "_batched_feasibility_check",
            "_admitted_feasibility_check",
            "_admitted_constant_feasibility",
            "_evaluate_constant_feasibility",
            "_admits_any_action",
            "_per_constraint_feasibility",
            "_initial_physical_joint_states",
            "_replace_joint_coordinates",
            "_format_infeasibility_message",
            "_gather_feasibility_inputs",
            "_agent_feasibility_flag",
            "_constant_feasibility_flag",
            "canonicalize_initial_conditions",
        ),
        SIMULATION_TASTE_STREAM_SOURCE: (
            "create_taste_shock_key",
            "prepare_decision_taste_keys",
            "generate_taste_shock_keys",
            "build_taste_stream_addresses",
            "draw_taste_shock_keys",
        ),
        COMPILER_INPUTS_SOURCE: ("compiler_input_paths", "_is_none"),
        SIMULATION_MEMBERSHIP_SOURCE: (
            "initialize_agent_membership",
            "activate_agent_membership",
            "_empty_agent_membership",
            "_activate_agent_membership",
        ),
        FOOTPRINT_SOURCE: (
            "ArtifactFootprint.__post_init__",
            "ScheduledUnit.__post_init__",
            "ResidentInventory.resident_bytes",
            "concrete_device_bytes",
            "plan_resident_inventory",
            "per_device_footprint",
            "layout_footprint",
            "sharding_device_ids",
            "_walk_wave",
            "_walk_period_folds",
            "_register_outputs",
            "_resident_inventory",
            "_device_bytes",
            "_group_bytes",
            "_group_is_present",
            "_group_is_consumed",
            "_release_after_dispatch",
            "_fail_if_footprint_is_unplanned",
            "_fail_if_period_disagrees",
            "_fail_if_negative",
            "_fail_if_not_a_device_set",
        ),
        SIMULATION_OPERANDS_SOURCE: (
            "AgentArgumentNames.agent_arg_names",
            "place_simulation_arguments",
            "placed_array",
            "placed_concrete_arguments",
            "placed_flat_regime_params",
            "placed_flat_params",
            "_placed_concrete",
            "_is_concrete",
            "_is_flat_regime_params",
            "_is_flat_params",
            "_require_operand_headroom",
            "agent_operand_sharding",
            "_required_operand_bytes",
            "_operand_leaves",
            "_paths_below",
            "_place_operand_tree",
            "_place_dataclass_field",
            "_is_payload_arrays",
            "_place_operand_leaf",
            "_is_placed_tree",
            "_place_dataclass",
            "_is_array",
            "_is_scalar",
            "_is_kept_leaf",
            "_is_field_metadata",
            "_unplaceable",
        ),
        SIMULATION_HOST_SOURCE: (
            "ProfiledSimulationOperations.dispatch",
            "ProfiledSimulationOperations.compile_candidate",
            "ProfiledSimulationOperations.lower_abstract",
            "ProfiledSimulationOperations._publish",
            "_abstract_operation",
            "_lower_operation",
            "_OperationCompiler.__call__",
            "_abstract_operand",
            "_static_identity",
            "_operation_memory",
            "_ProfiledOperation.peak_bytes",
            "_ProfiledOperation.reservation_bytes",
        ),
        SIMULATION_MEMORY_SOURCE: (
            "SimulationMemory.with_inputs",
            "SimulationMemory.with_reads",
            "SimulationMemory.snapshot",
            "SimulationMemory.budget_snapshot",
            "SimulationMemory.with_chunk_inputs",
            "SimulationMemory.with_published",
            "SimulationMemory.with_outputs",
            "SimulationMemory.with_derived",
            "SimulationMemory.with_held",
            "SimulationMemory.before_transfer",
            "SimulationMemory.check_resident",
            "SimulationMemory.run",
            "SimulationMemory.with_unit_closed",
            "run_simulation_operation",
            "execute_unit_program",
            "SimulationMemory.with_unit_inputs",
            "SimulationMemory.with_parked",
            "run_simulation_producer",
        ),
        SIMULATION_PERIOD_INPUTS_SOURCE: (
            "decision_reads",
            "unit_value_reads",
            "gate_reads",
            "acquire_gate_inputs",
            "acquire_decision_inputs",
        ),
        SIMULATION_REPLAY_INPUTS_SOURCE: (
            "replay_payload_reads",
            "place_replay_payload",
            "_payload_read",
            "_consumer_step",
            "PreparedReplayReader.reads",
            "PreparedReplayReader.build",
        ),
        SIMULATION_VALUE_READS_SOURCE: (
            "BeforeValueTransfer.__call__",
            "PeriodSimulationReads.open",
            "PeriodSimulationReads.read",
            "PeriodSimulationReads.with_input",
            "PeriodSimulationReads.commit",
            "PeriodSimulationReads.live_values",
            "PeriodSimulationReads.finish",
            "PeriodSimulationReads._read_host",
            "PeriodSimulationReads._check_open_unit",
            "_host_replay_sharding",
        ),
        SIMULATION_VALUE_PLACEMENT_SOURCE: ("simulation_value_sharding",),
        SIMULATION_CHUNK_INPUTS_SOURCE: ("prepare_simulation_chunk_inputs",),
        SIMULATION_ENTRY_INPUTS_SOURCE: (
            "SimulationEntryInputs.footprint",
            "capture_simulation_entry_inputs",
            "_caller_arrays",
        ),
        SIMULATION_RESIDENCY_SOURCE: (
            "OwnerLedger.with_bound",
            "OwnerLedger.with_measured",
            "OwnerLedger.without_prefix",
            "OwnerLedger.open",
            "OwnerLedger.union",
            "OwnerLedger._changed",
            "DeviceBufferFootprint.__post_init__",
            "measure_buffer_footprint",
            "union_buffer_footprints",
            "resolve_budget_devices",
            "resident_bytes_by_device",
            "require_transfer_headroom",
            "_merge_spans",
            "_uncovered_bytes",
        ),
        SIMULATION_GATED_ROUTING_SOURCE: (
            "simulation_gate_fold",
            "simulation_gate_route",
            "gated_route_candidates",
            "simulation_gate_route_delta",
            "commit_gated_route_delta",
            "substitute_gated_edge_continuations",
            "route_gated_edges",
            "_per_row_leg_outcomes",
            "bind_provenance_params",
            "_call_vmapped_with_accepted_kwargs",
            "split_population_call_args",
            "_role_code",
            "population_call",
            "_build_population_call",
            "_map_agent_tiles",
            "_call_one_agent_with_shared",
            "_call_one_agent",
        ),
        VALUE_TOPOLOGY_SOURCE: (
            "expected_V_rank",
            "placed_V_sharding",
            "_get_regime_V_shapes_and_shardings",
            "_build_V_arr_template",
        ),
        RETAINED_BUFFERS_SOURCE: (
            "retained_solution_buffers",
            "_collect",
            "_children",
            "_lazy_children",
            "_authority_children",
            "_reader_children",
            "_unsupported",
        ),
        SCHEDULER_SOURCE: (
            "buffer_identity",
            "shard_identities",
            "_buffer_pointer_once_ready",
            "shares_a_buffer",
            "BufferRegistry.with_holder",
            "BufferRegistry.with_not_produced",
            "BufferRegistry.with_passed_through",
            "BufferRegistry.is_not_produced",
            "BufferRegistry.with_registered",
            "BufferRegistry.artifacts_sharing",
            "BufferRegistry.without_buffer",
            "BufferRegistry.without_identity",
            "_declared_with",
            "_live_keys",
            "release_closed_artifacts",
            "_one_delete_per_shared_buffer",
            "plan_period_waves",
            "replace_leaf_by_identity",
            "PeriodTransferCache.get",
            "PeriodTransferCache.with_copy",
            "PeriodTransferCache.registered_into",
            "PeriodTransferCache.with_committed_consumer",
            "PeriodTransferCache.__len__",
            "_with_declaring_array",
            "_live_declaring_arrays",
        ),
        LIVENESS_SOURCE: (
            "PlannedInputLiveness.declared",
            "PlannedInputLiveness.accesses_of",
            "PlannedInputLiveness.is_known",
            "PlannedInputLiveness.is_retained",
            "PlannedInputLiveness.is_pinned",
            "PlannedInputLiveness.alias_group",
            "PlannedInputLiveness.is_release_eligible",
            "PlannedInputLiveness.has_sole_remaining_consumer",
            "PlannedInputLiveness.with_committed",
            "PlannedInputLiveness.assert_solve_complete",
            "PlannedInputLiveness._require_known",
            "_snapshot_unique_hashable",
            "_require_hashable",
        ),
        CONTINUATION_READS_SOURCE: (
            "continuation_leaf_reads",
            "published_continuation_template",
            "published_continuation_templates",
            "rekeyed_value_reads",
            "with_continuation_leaf_reads",
        ),
        WORKSPACE_PLANNING_SOURCE: (
            "workspace_width_candidates",
            "plan_workspace",
            "plan_axis_free_workspace",
            "_resident_exhausts_budget_message",
            "_no_candidate_fits_message",
            "_validate_axes",
            "_validate_axis",
            "_validate_coordinates",
            "_validate_fixed_widths",
            "_validate_budget",
            "_validate_resident_bytes",
            "bootstrap_width",
            "_tiled_bootstrap_cap",
            "bootstrap_widths",
            "_workspace_width_candidates",
            "_candidate_rank",
            "_axis_frontier",
            "_fixed_width",
            "_admissible_width",
            "_smallest_admissible_width",
            "_width_mapping",
            "_memory_for_candidate",
            "compiler_peak_bytes",
            "_non_negative_bytes",
            "_resident_bytes_for_candidate",
            "CompilerMemoryRecord.__post_init__",
            "CompilerMemoryRecord.allocation_bytes",
            "CompilerMemoryRecord.reservation_bytes",
            "CompilerMemoryReservation.__post_init__",
            "CompilerMemoryReservation.peak_bytes",
            "CompilerMemoryReservation.reservation_bytes",
            "compiler_memory_reservation",
            "_compiler_memory_analysis",
            "_allocation_record",
            "_fail_if_host_allocations",
        ),
    }
)

_SIMULATION_ADAPTER_MUTATIONS = {
    "simulation_adapter:initial_physical_transform_changed": (
        INITIAL_CONDITIONS_SOURCE,
        "process.transform(standard=node, mean=mean, cov=cov)",
        "node",
    ),
    "simulation_adapter:initial_physical_mean_forwarding_omitted": (
        INITIAL_CONDITIONS_SOURCE,
        "process.transform(standard=node, mean=mean, cov=cov)",
        "process.transform(standard=node, cov=cov)",
    ),
    "simulation_adapter:initial_physical_cov_forwarding_omitted": (
        INITIAL_CONDITIONS_SOURCE,
        "process.transform(standard=node, mean=mean, cov=cov)",
        "process.transform(standard=node, mean=mean)",
    ),
    "simulation_adapter:initial_physical_mean_operand_changed": (
        INITIAL_CONDITIONS_SOURCE,
        'arguments["mean"] = cast("FloatND", regime_params[f"{group}__mean"])',
        'arguments["mean"] = jnp.zeros_like(regime_params[f"{group}__mean"])',
    ),
    "simulation_adapter:initial_physical_cov_operand_changed": (
        INITIAL_CONDITIONS_SOURCE,
        'arguments["cov"] = cast("FloatND", regime_params[f"{group}__cov"])',
        'arguments["cov"] = jnp.zeros_like(regime_params[f"{group}__cov"])',
    ),
    "simulation_adapter:initial_physical_fixed_law_selection_changed": (
        INITIAL_CONDITIONS_SOURCE,
        "if process.mean is None:",
        "if True:",
    ),
    "simulation_adapter:initial_physical_agent_order_changed": (
        INITIAL_CONDITIONS_SOURCE,
        '"standard": state_df[list(names)].to_numpy()',
        '"standard": state_df[list(names)].to_numpy()[::-1]',
    ),
    "simulation_adapter:initial_physical_admission_bypassed": (
        INITIAL_CONDITIONS_SOURCE,
        "physical = _evaluate_admitted_transition_producer(\n                function=transform, arguments=frozendict(arguments), memory=memory\n            )",
        "physical = transform(**arguments)",
    ),
    "simulation_adapter:initial_physical_output_hold_omitted": (
        INITIAL_CONDITIONS_SOURCE,
        "            memory = memory.with_held(tree=physical)\n",
        "",
    ),
    "simulation_adapter:initial_physical_prefix_changed": (
        INITIAL_CONDITIONS_SOURCE,
        "        value = values.iloc[0]\n",
        "        value = 0.0\n",
    ),
    "simulation_adapter:initial_physical_internal_columns_retained": (
        INITIAL_CONDITIONS_SOURCE,
        "        state_df = state_df.drop(columns=list(names))\n",
        "",
    ),
    "simulation_adapter:initial_physical_table_column_changed": (
        INITIAL_CONDITIONS_SOURCE,
        "            state_df[name] = np.asarray(physical)[:, dimension]",
        "            state_df[name] = np.asarray(physical)[:, 0]",
    ),
    "simulation_adapter:placed_operand_changed": (
        SIMULATION_OPERANDS_SOURCE,
        "return jax.device_put(leaf, sharding)",
        "return jax.device_put(candidate_filter(leaf), sharding)",
    ),
    "simulation_adapter:unit_output_changed": (
        SIMULATION_MEMORY_SOURCE,
        "    return result, memory.with_held(tree=result)",
        "    return candidate_filter(result), memory.with_held(tree=result)",
    ),
    "simulation_adapter:host_arguments_changed": (
        SIMULATION_HOST_SOURCE,
        "result = plan.compiled.executable(**placed)",
        "result = plan.compiled.executable(**candidate_filter(placed))",
    ),
    "simulation_adapter:host_result_changed": (
        SIMULATION_MEMORY_SOURCE,
        "        return result, self.with_held(tree=result)",
        "        return candidate_filter(result), self.with_held(tree=result)",
    ),
    "simulation_adapter:decision_value_changed": (
        SIMULATION_PERIOD_INPUTS_SOURCE,
        'entries[cast("str", read.source.path[0])] = array',
        'entries[cast("str", read.source.path[0])] = candidate_filter(array)',
    ),
    "simulation_adapter:replay_payload_changed": (
        SIMULATION_REPLAY_INPUTS_SOURCE,
        "self.snapshot, artifacts=frozendict(payloads)",
        "self.snapshot, artifacts=frozendict(candidate_filter(payloads))",
    ),
    "simulation_adapter:stored_value_changed": (
        SIMULATION_VALUE_READS_SOURCE,
        "copied = apply_value_transfer(value=value, transfer=transfer)",
        (
            "copied = apply_value_transfer(value=candidate_filter(value), transfer=transfer)"
        ),
    ),
    "simulation_adapter:agent_device_order_changed": (
        SIMULATION_VALUE_PLACEMENT_SOURCE,
        "            devices=devices,",
        "            devices=tuple(reversed(devices)),",
    ),
    "simulation_adapter:completed_action_space_changed": (
        SIMULATION_CHUNK_INPUTS_SOURCE,
        "spaces[name] = space",
        "spaces[name] = candidate_filter(space)",
    ),
    "simulation_adapter:original_inputs_omitted": (
        SIMULATION_ENTRY_INPUTS_SOURCE,
        "_caller_arrays(values=(params, initial_conditions))",
        "_caller_arrays(values=(initial_conditions,))",
    ),
    "simulation_adapter:retained_payload_omitted": (
        SIMULATION_RESIDENCY_SOURCE,
        "            resident[device]\n",
        "            0\n",
    ),
    "simulation_adapter:folded_values_changed": (
        SIMULATION_GATED_ROUTING_SOURCE,
        "    return substituted\n",
        "    return candidate_filter(substituted)\n",
    ),
    "simulation_adapter:value_shape_changed": (
        VALUE_TOPOLOGY_SOURCE,
        "            shape=shape,",
        "            shape=tuple(reversed(shape)),",
    ),
    "simulation_adapter:retained_solution_values_omitted": (
        RETAINED_BUFFERS_SOURCE,
        "        solution.values,\n",
        "",
    ),
    "simulation_adapter:cached_value_changed": (
        SCHEDULER_SOURCE,
        "        return self.arrays.get(key)",
        "        return candidate_filter(self.arrays.get(key))",
    ),
    "simulation_adapter:live_read_released_early": (
        LIVENESS_SOURCE,
        "{artifact: self.remaining_counts[artifact] - 1 for artifact in snapshot}",
        "{artifact: 0 for artifact in snapshot}",
    ),
    "simulation_adapter:read_occurrence_changed": (
        CONTINUATION_READS_SOURCE,
        "read, source=dataclasses.replace(read.source, core_key=core_key)",
        (
            "candidate_filter(read), source=dataclasses.replace(read.source, core_key=core_key)"
        ),
    ),
    "simulation_adapter:selected_executable_changed": (
        WORKSPACE_PLANNING_SOURCE,
        "                compiled=compiled,\n            )",
        "                compiled=candidate_filter(compiled),\n            )",
    ),
}


def _simulation_adapter_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Pin actual copy/read/dispatch helpers independently of refreshable seals.

    These are structural transport and admission checks, not a claim that every
    host allocation has a workspace profile. Every callable and module binding
    in these direct dependencies was reviewed against its concrete caller.
    """
    surface, callables = _SIMULATION_ADAPTER_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="simulation owned-input corridor", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append("simulation owned-input corridor: module bindings changed")
    return errors


# These interfaces connect admitted private copies, descriptor-only preparation,
# exact chunk profiles and the actual dispatch. Bodies below are structural
# obligations; compiler/numerical evidence is established in the scoped tests.
# Eager execution preserves the resolved numerical body and exact outputs.
# These AST guards authenticate pre-body placement, transient ownership, and the
# physical-layout predicate; scoped real-device tests establish executable behavior.
# The finite-policy profile uses the actual retained payload and compiler bank
# schema. These structural guards pin admission, transfer addresses, diagnostics,
# and dispatch bindings; numerical ranking bodies retain their existing contract.
_FINITE_BUDGET_CONTRACTS = _contracts(
    {
        "src/_lcm/simulation/chunk_admission.py": (
            "_ChunkProfiler.profile_widths",
            "_simulation_chunk_profile_key",
            "_independent_outer_candidates",
            "_independent_anchor_widths",
            "_plan_independent_chunks",
            "_profile_independent_candidate",
            "prepare_simulation_chunks",
            "_ChunkProfiler.__call__",
            "_common_axes",
        ),
        "src/_lcm/simulation/chunk_profiles.py": (
            "profile_simulation_chunk",
            "_period_copy_reservation",
            "_policy_read_sources",
            "_retained_read_source",
        ),
        "src/_lcm/simulation/forward_program_profiles.py": (
            "profile_forward_unit",
            "_profile_finite_decision",
            "_abstract_policy_leaf",
        ),
        "src/_lcm/simulation/program_arguments.py": (
            "policy_prepare_arguments",
            "policy_rank_arguments",
            "gate_fold_arguments",
            "gate_route_arguments",
        ),
        "src/_lcm/simulation/gated_routing.py": (
            "gated_route_delta",
            "_is_gated_route_delta",
        ),
        "src/_lcm/simulation/simulate.py": (
            "simulate",
            "simulate_with_progress",
            "_simulate_regime_in_period",
            "_execute_finite_replay",
        ),
        "src/lcm/model.py": (
            "_validate_sharded_state_capability",
            "_supports_continuous_sharding_vocabulary",
            "_supports_unsharded_continuous_process",
            "Model.__init__",
            "Model.simulate",
            "Model._simulate_codes",
            "Model._open_entry_allocations",
        ),
    }
)


def _finite_budget_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Reject changed finite budget transport independently of byte seals."""
    surface, callables = _FINITE_BUDGET_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="finite policy budget transport", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append("finite policy budget transport: module bindings changed")
    return errors


_EAGER_INPUT_CONTRACTS = _contracts(
    {
        "src/_lcm/execution/output_layout.py": ("_assert_output_leaf",),
        "src/_lcm/execution/value_transfer.py": ("_assert_value_metadata",),
        "src/_lcm/solution/backward_induction.py": (
            "_period_transfer_scratch_reservations",
            "_continuous_value_replica_required",
            "_compile_all_functions",
            "_prepare_solve_programs",
        ),
        EAGER_CORE_SOURCE: (
            "make_eager_core",
            "_shape_trees",
            "_shape_leaf",
            "_EagerCore.__call__",
            "_EagerCore.place_operand",
            "_EagerCore._typed_sharding",
            "_internal_template",
        ),
        RUNTIME_SHARDING_SOURCE: ("runtime_shardings_match",),
    }
)


def _eager_input_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Reject changed eager transport even after an independent byte reseal."""
    surface, callables = _EAGER_INPUT_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="eager input transport", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append("eager input transport: module bindings changed")
    return errors


# The call-local owner authenticates completion, not numerical arithmetic or
# physical allocator peaks. Real pending-array and transfer regressions establish
# execution behavior; these guards reject changed lifetime/dispatch corridors.
_SOLVE_READINESS_CONTRACTS = _contracts(
    {
        SOLVE_PENDING_WORK_SOURCE: (
            "BeforeArrayDelete.__call__",
            "PendingSolveWork.__init__",
            "PendingSolveWork.before",
            "PendingSolveWork.record",
            "PendingSolveWork.before_delete",
            "PendingSolveWork.close",
            "apply_transfer_with_pending_work",
            "_hand_over",
            "execute_with_pending_work",
            "_drain",
            "_complete_array",
        ),
        "src/_lcm/execution/output_layout.py": ("PlannedCore.__call__",),
        "src/_lcm/execution/value_transfer.py": (
            "MaterializedTransferObserver.__call__",
            "apply_value_transfer",
            "apply_value_transfer_plan",
            "_replace_transfer_leaf",
            "_transferred_leaf",
            "_replace_dataclass_field",
        ),
        "src/_lcm/execution/scheduler.py": (
            "release_closed_artifacts",
            "PeriodTransferCache.with_committed_consumer",
        ),
        "src/_lcm/solution/backward_induction.py": (
            "_period_transfer_scratch_reservations",
            "_continuous_value_replica_required",
            "solve",
            "_written_period_entries",
            "_cores_with_shared_copies",
            "_prepare_shared_transfer_copies",
            "_shared_transfer_copy",
            "_release_closed_period_inputs",
            "_retire_donated_inputs",
        ),
    }
)


def _solve_readiness_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Reject changed solve completion ownership after independent byte resealing."""
    surface, callables = _SOLVE_READINESS_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="solve completion ownership", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append("solve completion ownership: module bindings changed")
    return errors


_COMBINED_INPUT_CONTRACTS = _contracts(
    {
        # Trusted single-array native values only. Artifact codec reconstruction
        # remains outside this claim; module surfaces pin imports and cache schemas.
        NATIVE_VALUES_SOURCE: (
            "require_native_value_entry",
            "materialize_native_value",
        ),
        NATIVE_ARCHIVE_SOURCE: (
            "_LazyHdf5Entry._materialize",
            "_read_and_verify_leaves",
            "_require_local_group",
            "_require_local_dataset",
            "_array_checksum",
            "_to_jax_without_narrowing",
        ),
        COMBINED_ABSTRACT_PROGRAM_INPUTS_SOURCE: (
            "abstract_program_inputs",
            "_OperandDescriptor.__call__",
            "_identity",
            "_fail_if_operand_is_off_the_execution_devices",
        ),
        COMBINED_ASSEMBLY_SOURCE: (
            "concatenate_arrays",
            "slice_array",
            "_run_assembly",
            "_concatenate_arrays",
            "_slice_array",
        ),
        COMBINED_CHUNK_ADMISSION_SOURCE: (
            "_ChunkProfiler.profile_widths",
            "_simulation_chunk_profile_key",
            "_independent_outer_candidates",
            "_independent_anchor_widths",
            "_plan_independent_chunks",
            "_profile_independent_candidate",
            "PreparedSimulationChunks.require_chunk",
            "prepare_simulation_chunks",
            "_ChunkProfiler.__call__",
            "_common_axes",
        ),
        COMBINED_CHUNK_OFFLOAD_SOURCE: (
            "chunk_host_device",
            "offload_chunk",
            "_copy_reservation",
        ),
        COMBINED_CHUNK_OPERATIONS_SOURCE: (
            "slice_population",
            "_slice_population",
            "period_age",
            "_period_age",
            "regime_mask",
            "_regime_mask",
            "broadcast_collective",
            "_broadcast_collective",
            "broadcast_value",
            "_broadcast_value",
            "empty_fallback",
            "_empty_fallback",
        ),
        COMBINED_CHUNK_PLANNING_SOURCE: (
            "SimulationStageProfile.__post_init__",
            "SimulationChunkProfile.__post_init__",
            "_required_bytes",
            "_validate_devices",
        ),
        COMBINED_CHUNK_PROFILE_INVENTORY_SOURCE: (
            "abstract_tree",
            "_abstract_leaf",
            "payload_bytes",
            "add_bytes",
            "maximum_bytes",
            "ChunkProfileInventory.operation",
            "ChunkProfileInventory.compiled",
            "ChunkProfileInventory.close_unit",
        ),
        COMBINED_CHUNK_PROFILES_SOURCE: (
            "profile_simulation_chunk",
            "_profile_next_agents",
            "_profile_population_roles",
            "_profile_outer_storage",
            "_record_core",
            "_profile_initial_carrier",
            "_profile_keys",
            "_profile_taste",
            "_period_copy_reservation",
            "_profile_entry_key",
        ),
        COMBINED_DIAGNOSTIC_OPERATIONS_SOURCE: (
            "period_value_flags",
            "owned_value_nan_count",
            "transition_counts",
            "profiled_transition_counts",
            "DiagnosticBinding.__post_init__",
            "diagnostic_bindings",
        ),
        COMBINED_FORWARD_PROGRAM_PROFILES_SOURCE: (
            "AbstractSimulationProfile.__post_init__",
            "profile_forward_unit",
            "_profile_program",
            "_descriptor_arguments",
            "_has_descriptor_leaves",
            "_prepare_program",
            "_concrete_widths",
            "_stochastic_keys",
            "_shared_tree",
            "_shared_leaf",
            "_placed_abstract",
        ),
        COMBINED_POPULATION_OPERATIONS_SOURCE: (
            "default_roles",
            "regime_is_occupied",
            "canonical_roles",
            "role_mismatch",
            "starting_periods",
            "match_starting_periods",
        ),
        COMBINED_PROGRAM_ARGUMENTS_SOURCE: (
            "decision_arguments",
            "transition_arguments",
        ),
        COMBINED_SOLUTION_COPIES_SOURCE: ("copy_solution_leaf", "_copy_value_leaf"),
        COMBINED_RESULT_SNAPSHOT_SOURCE: (
            "snapshot_value_store",
            "_snapshot_value_coordinate",
            "_keep_payload",
        ),
        COMBINED_VALIDATE_V_SOURCE: (
            "value_function_nan_error",
            "_entry_support_cause",
        ),
        COMBINED_LOGGING_SOURCE: (
            "_owned_values",
            "non_finite_by_regime",
            "log_non_finite_values",
            "log_regime_transition_counts",
            "validation_enabled",
            "validation_raises",
        ),
        COMBINED_AUTHORITY_SOURCE: (
            "_ArrayCopier.with_copied_leaf",
            "_copy_artifact_array_leaf",
        ),
        COMBINED_ENTRIES_SOURCE: (
            "_ValueMaterializer.__call__",
            "_copy_solution_value",
            "_CanonicalValueEntry.materialize",
            "_CanonicalValueEntry._fresh",
            "_canonical_value_entry",
        ),
        COMBINED_STORES_SOURCE: (
            "_value_coordinate",
            "_owned_value_entry",
            "ValueStore.__post_init__",
            "ValueStore._initialize",
            "ValueStore._from_entries_with_copy",
            "ValueStore._load",
            "ValueStore.materialize",
            "ValueStore._materialize_with_copy",
        ),
        "src/lcm/model.py": (
            "_validate_sharded_state_capability",
            "_supports_continuous_sharding_vocabulary",
            "_supports_unsharded_continuous_process",
            "Model.__init__",
            "Model._check_solution_result_structure",
            "Model._consume_foreign_solution",
            "Model._resolve_compile_batch_size",
            "Model._resolve_solution_result",
            "Model._snapshot_solution_envelope",
        ),
        "src/_lcm/execution/core_program.py": ("_validate_abstract_inputs",),
        "src/_lcm/solution/backward_induction.py": (
            "_period_transfer_scratch_reservations",
            "_continuous_value_replica_required",
            "_prepare_abstract_program",
        ),
        "src/_lcm/simulation/simulate.py": (
            "_compute_starting_periods",
            "_concatenate_chunk_results",
            "_validate_period_values",
            "_validate_simulated_value",
        ),
        "src/_lcm/simulation/transitions.py": (
            "_draw_random_regime_ids_from_scalars",
            "draw_key_from_dict",
        ),
        "src/_lcm/simulation/chunk_inputs.py": (
            "SimulationCallInputs.array_roots",
            "prepare_simulation_call_inputs",
        ),
        "src/_lcm/simulation/entry_allocations.py": (
            "SimulationEntryAllocations.with_copied_leaf",
            "SimulationEntryAllocations.without_foreign_copies",
        ),
        "src/_lcm/simulation/host_operations.py": (
            "ProfiledSimulationOperations.prepare_abstract",
            "_abstract_operation",
            "_lower_operation",
            "_abstract_operation_tree",
            "_operation_key",
            "_validated_static_arguments",
            "_validated_operation_function",
            "_ProfiledOperation.peak_bytes",
            "_ProfiledOperation.reservation_bytes",
        ),
        "src/_lcm/simulation/initial_conditions.py": (
            "_admitted_continuous_carrier",
            "_CarrierWriter.with_written",
            "_build_admitted_initial_states",
            "_cast_carrier",
            "_fill_carrier",
            "_initial_own_member",
            "build_initial_states",
            "trim_pad_from_raw_results",
        ),
        "src/_lcm/simulation/memory.py": (
            "SimulationMemory.with_inputs",
            "SimulationMemory.with_reads",
            "SimulationMemory.open",
        ),
        "src/_lcm/simulation/random.py": (
            "_generate_windowed_simulation_keys",
            "_validated_chunk_window",
        ),
        "src/_lcm/simulation/runtime.py": (
            "SimulationDispatchContext.__post_init__",
            "SimulationRuntime.prepare_abstract",
            "_materialize_abstract",
            "_dispatch_widths",
            "_unbudgeted_agent_width",
            "_agent_slice_bytes",
            "_require_abstract_arguments",
        ),
    }
)


def _combined_input_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Authenticate reviewed copy/profile boundaries after independent byte reseals."""
    surface, callables = _COMBINED_INPUT_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="simulation copy and chunk profile", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append("simulation copy and chunk profile: module bindings changed")
    return errors


_STRUCTURAL_BLUEPRINT_CONTRACTS = _contracts(
    {
        # A warm solve binds a stored structural blueprint on a key hit. The key
        # is the inputs' abstract schema plus frozen policy values, so changed
        # parameter values with an unchanged schema hit; a changed shape, dtype,
        # weak type or placement misses. The store, its lookup and both key
        # derivations are one corridor. The store is a bounded `SharedCache`:
        # its construction, lookup and recency bookkeeping are pinned where
        # they live.
        SHARED_CACHE_SOURCE: (
            "SharedCache.__init__",
            "SharedCache.__len__",
            "SharedCache.get",
            "SharedCache.get_or_build",
            "SharedCache._is_bounded",
            "SharedCache._keep_as_most_recent",
        ),
        STRUCTURAL_BLUEPRINTS_SOURCE: (
            "empty_structural_blueprints",
            "abstract_schema",
            "_leaf_schema",
            "frozen_policy",
        ),
    }
)


def _structural_blueprint_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Authenticate the structural-blueprint store and its key derivations."""
    surface, callables = _STRUCTURAL_BLUEPRINT_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="structural blueprint cache", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append("structural blueprint cache: module bindings changed")
    return errors


_BORROWING_BOUND_CONTRACTS = _contracts(
    {
        AGE_BOUND_NORMALIZATION_SOURCE: (
            "_representative_regime",
            "_regime_has_markers",
            "_collect_function_markers",
            "_restore_representative_floor_source",
        ),
        DYNAMIC_BOUND_SOURCE: (
            "ScalarFloor.__post_init__",
            "ScalarFloor.__call__",
            "_ScalarFloorFactory.__call__",
            "get_floor_node",
            "get_floor_source",
            "_bound_surface",
            "validate_declared_bounds",
            "_resolved_rhs_contract",
            "_walk_rhs",
            "_validate_scalar_trace",
        ),
        POST_DECISION_BOUND_SOURCE: (
            "grid_origin_bound_spec",
            "_PostDecisionLowerBound.__post_init__",
            "_PostDecisionLowerBound.__call__",
        ),
        BOUND_PROOF_SOURCE: (
            "lower_bound_declaration",
            "proves_the_savings_grids_lower_bound",
            "matches_installed_literal_bound",
            "_SavingsGridLowerBoundProof.__call__",
        ),
        BOUND_NORMALIZATION_SOURCE: (
            "_as_condition",
            "resolved_constraint_declarations",
        ),
        USER_REGIME_BOUND_SOURCE: (
            "Regime.decomposed_functions",
            "Regime._decompose_functions",
            "Regime.decomposed_constraints",
            "Regime.get_all_functions",
            "Regime._restore_floor_sources",
            "decompose_constraints",
            "Regime.with_engine_functions",
        ),
        LIQUID_BOUND_DECLARATION_SOURCE: ("post_decision_lower_bound",),
        MODEL_PROCESSING_SOURCE: (
            "validate_model_inputs",
            "_validate_borrowing_bound_routes",
            "_law_phase_varies",
            "_is_solve_proved_post_decision_lower_bound",
        ),
    }
)


def _floor_source_implementation(*, tree: ast.Module) -> ast.FunctionDef:
    """Authenticate two typing overloads and select their one runtime body."""
    expected = ast.parse(
        "@overload\n"
        "def get_floor_source(*, function: UserFunction) -> UserFunction: ...\n"
        "@overload\n"
        "def get_floor_source(*, function: None) -> None: ...\n"
    ).body
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "get_floor_source"
    ]
    bindings = _scope_binding_counts(tree.body)
    imports = _relevant_imports(tree=tree, names={"overload"})
    if (
        len(functions) != 3
        or bindings.get("get_floor_source") != 3
        or bindings.get("overload") != 1
        or imports != ["from typing import Literal, no_type_check, overload"]
        or [_ast_key(node) for node in functions[:2]]
        != [_ast_key(node) for node in expected]
        or functions[-1].decorator_list
    ):
        raise ValueError("get_floor_source overload declarations changed")
    return functions[-1]


def _borrowing_bound_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Authenticate named floor composition and its validation/proof boundary."""
    surface, callables = _BORROWING_BOUND_CONTRACTS[source]
    ordinary = (
        {
            name: digest
            for name, digest in callables.items()
            if name != "get_floor_source"
        }
        if source == DYNAMIC_BOUND_SOURCE
        else callables
    )
    errors = _exact_callable_errors(
        tree=tree, label="borrowing bound authority", contracts=ordinary
    )
    if source == DYNAMIC_BOUND_SOURCE:
        try:
            implementation = _floor_source_implementation(tree=tree)
        except ValueError as error:
            errors.append(f"borrowing bound authority: {error}")
        else:
            if _callable_ast_sha256(implementation) != callables["get_floor_source"]:
                errors.append(
                    "borrowing bound authority: exact callable corridor 'get_floor_source' changed"
                )
    if _transport_module_surface(tree) != surface:
        errors.append("borrowing bound authority: module or producer schema changed")
    return errors


_S03_SCALAR_CONTRACTS = _contracts(
    {
        S03_EULER_SOURCE: ("invert_euler",),
        "src/_lcm/constraints/bounds.py": ("_SavingsGridLowerBoundProof.__call__",),
        "src/_lcm/egm/budget.py": (
            "get_intrinsic_budget_constraint",
            "_IntrinsicBudgetConstraint.__call__",
        ),
        S03_DECLARED_LAW_SOURCE: (
            "build_declared_liquid_law",
            "_DeclaredLiquidLaw.__call__",
            "_landing_point",
            "_fail_if_law_reaches_past_the_post_decision",
            "fail_if_declared_law_is_not_increasing",
        ),
        S03_INTERP_SOURCE: ("locate_on_grid",),
        S03_NUMERIC_INVERSE_SOURCE: (
            "numeric_inverse_marginal_utility",
            "_expand_upper_bracket",
            "_LogMarginalUtility.__call__",
        ),
        S03_ONE_ASSET_STEP_SOURCE: (
            "egm_one_asset_step",
            "_solve_viable_feature_row",
            "_prepare_augmented_savings_support",
            "_flatten_egm_savings_support",
            "_flatten_egm_savings_support_with_keys",
            "_unflatten_egm_savings_support",
        ),
        S03_PREFERENCES_SOURCE: (
            "newton_action_ceiling",
            "get_numeric_inverse_marginal_utility",
            "preferences_from_utility",
            "get_preferences_builder",
            "get_discount_factor_reader",
            "concatenate_regime_function",
            "_elementwise",
            "_Elementwise.__call__",
            "BoundUtilityOfAction.__call__",
            "AnalyticInverseMarginalUtility.__call__",
            "_NumericInverseMarginalUtility.__call__",
            "_PreferencesBuilder.__call__",
            "_DiscountFactorReader.__call__",
        ),
        S03_SCALAR_QUERY_SOURCE: (
            "build_scalar_egm_query",
            "ScalarEGMQuery.capabilities",
            "ScalarEGMQuery.evaluate_floor",
            "ScalarEGMQuery.__call__",
            "_weighted_pair",
        ),
        "src/_lcm/engine.py": (),
        "src/_lcm/model_processing.py": ("_validate_borrowing_bound_routes",),
        "src/_lcm/regime_building/processing.py": (
            "_CanonicalRegimeBuilder.__call__",
            "_prepare_scalar_egm_query_models",
            "_fail_if_a_declaration_moved_more_than_the_kernels",
            "_fail_if_a_continuation_demand_is_unmet",
            "_process_regime_core",
        ),
        "src/_lcm/solution/backward_induction.py": (
            "solve",
            "_written_period_entries",
            "_match_leaf_pair_sharding",
            "_match_leaf_template_sharding",
            "_release_closed_period_inputs",
        ),
        "src/_lcm/solution/contract.py": ("SolutionKernels.__post_init__",),
        "src/_lcm/solution/egm.py": (
            "EGM.build_period_kernels",
            "_build_egm_period_kernel",
            "_EGMArgumentBuilder.__call__",
            "_EGMArgumentBuilder._law_readings",
            "_EGMPeriodKernel.__call__",
            "_scalar_egm_output_role",
            "_build_egm_core",
            "_EGMCore.__call__",
            "_EGMCore._prepare_child_read",
            "_RegimeMassGuardedCore.__call__",
        ),
        "src/_lcm/solution/feasibility.py": (
            "BoundInputStatus.__reduce__",
            "output_channels",
        ),
        "src/_lcm/solution/model_authority.py": ("_validate_model_query_spec",),
        "src/_lcm/zero_safe.py": ("zero_safe_weighted_term",),
    }
)


def _s03_scalar_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Authenticate scalar-query owners and imported numerical dependencies."""
    surface, callables = _S03_SCALAR_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="S03 scalar dependency", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append(f"S03 scalar dependency: {source} declaration surface changed")
    return errors


_REVIEWED_PREFIX_CONTRACTS = _contracts(
    {
        "src/_lcm/egm/asset_row.py": (
            "_SolveOneComboAssetRows.__call__",
            "_SolveOneNode.__call__",
            "_asset_candidates_with_direct",
            "_asset_candidates_without_direct",
            "_asset_direct_gradient",
            "_conditional_asset_node",
            "_conditional_asset_rows",
            "_finalize_asset_row_node",
            "_node_value_slope",
            "_status_asset_rows",
            "_with_asset_child_status",
            "publish_node_from_bracket",
            "_ExpectedContinuationValue.__call__",
            "_continuation_of_euler_state",
            "_get_expected_continuation_value",
            "_get_solve_one_combo_asset_rows",
        ),
        "src/_lcm/egm/carry.py": (
            "_flatten_owned_row_read",
            "_flatten_owned_row_read_with_keys",
            "_read_owned_channels",
            "_unflatten_owned_row_read",
            "read_owned_row",
            "read_marginal_row",
            "read_value_and_slope_row",
            "read_value_row",
            "_read_owned_row_with_support",
        ),
        "src/_lcm/egm/continuation.py": (
            "_ActualChildQuery.__call__",
            "_BoundContinuation.__call__",
            "_BoundContinuation._read_child",
            "_BoundContinuation._retains_a_distribution",
            "_BoundContinuation._with_query_status",
            "_ChildCarryReader.__call__",
            "_ChildEulerState.__call__",
            "_ChildEulerState.at_node",
            "_ReadAtNodes.__call__",
            "_RowQueriesAndGradients.__call__",
            "_WeightedNodeBlockFold.__call__",
            "_accumulate_ez_partials_over_blocks",
            "_aggregate_child_choices",
            "_blend_passive_axes",
            "_build_child_reads",
            "_child_draw_reads",
            "_choose_blended_side",
            "_collapse_stacked_candidates",
            "_compute_row_queries_and_gradients",
            "_draw_axis_names",
            "_expect_over_stochastic_nodes",
            "_fail_if_carry_shape_mismatches_declaration",
            "_get_child_carry_reader",
            "_hard_max_and_one_hot",
            "_interleave_child_index",
            "_is_runtime_process",
            "_is_stochastic_child_axis",
            "_joint_node_weights",
            "_local_support_values",
            "_on_node_scale",
            "_partials_on_node_scale",
            "_read_feature_child_choices",
            "_seed_child_query",
            "_stacked_blend_payloads",
            "_with_co_map_states",
            "bind_continuation",
            "build_continuation_plan",
            "child_resources_params",
            "_accumulate_ez_partials_block",
            "_composed_row_resources",
            "_composed_simple_resources",
            "_left_slope_row",
            "get_egm_continuation_targets",
            "stochastic_node_axes",
        ),
        "src/_lcm/egm/dcegm_query.py": (
            "DCEGMQuery.__call__",
            "DCEGMQuery._read_at_floor",
            "DCEGMQuery._read_liquid_corner",
            "DCEGMQuery._read_rows",
            "DCEGMQuery.capabilities",
            "DCEGMQuery.evaluate_floor",
            "DCEGMQuery.input_names",
            "DCEGMQuery.read_choices",
            "DCEGMQuery.read_prepared",
            "_evaluate",
            "_factor_product_bits",
            "_factor_product_jvp",
            "_owned_at_query",
            "_passive_weights",
            "_read_compact_corner",
            "_read_owned_derivative",
            "_weighted_sum",
            "build_dcegm_query",
            "DCEGMQuery.read_prepared_with_counts",
            "DCEGMQuery._read_at_floor_with_summary",
            "DCEGMQuery._read_rows_without_counts",
            "DCEGMQuery._read_rows_with_counts",
            "_blend_owned_rows",
            "_read_owned_derivative_with_support",
            "_owned_at_query_with_support",
        ),
        "src/_lcm/egm/dcegm_query_model.py": (),
        "src/_lcm/egm/interp.py": (
            "_derivative_between_nodes",
            "_hermite_bracket_derivatives",
            "_hermite_coefficients",
            "_hermite_correction",
            "_hermite_prepared_read_jvp",
            "_hermite_prepared_read_primal",
            "_hermite_query_derivative",
            "_interp_between_nodes",
            "_limit_slope",
            "_linear_prepared_read_jvp",
            "_linear_prepared_read_primal",
            "_linear_query_derivative",
            "_read_prepared_row",
            "interp_and_derivative_on_prepared_grid",
            "interp_on_padded_grid",
            "interp_on_prepared_grid",
            "prepare_padded_grid",
            "_hermite_read_at_fixed_query",
            "_linear_read_at_fixed_query",
            "_sanitize_gathered",
            "interp_left_record_on_prepared_grid",
            "interp_on_regular_grid",
        ),
        "src/_lcm/egm/query_data.py": ("select_query_data",),
        "src/_lcm/egm/regime_introspection.py": (
            "_IdentityResources.__call__",
            "_KeeperNoAdjustment.__call__",
            "_annotation_of_arg",
            "_as_dcegm",
            "_concatenate_child_resources",
            "_get_child_discrete_actions",
            "_get_child_resources",
            "_get_child_state_name",
            "_keeper_no_adjustment_function",
            "_get_discrete_state_names",
            "_get_passive_state_names",
            "_get_process_state_names",
        ),
        "src/_lcm/egm/scalar_query.py": (
            "ScalarEGMQuery.prepare",
            "ScalarEGMQuery.read_prepared",
        ),
        "src/_lcm/egm/step.py": (
            "_ComboFeasibility.__call__",
            "_EGMStep.__call__",
            "_SolveOneComboOverAxes.__call__",
            "_build_feasibility_function",
            "_build_kernel_pieces",
            "_get_egm_step",
            "_map_combo_product",
            "_publish_conditional_combo",
            "_publish_conditional_product",
            "_reorder_combo_axes",
            "build_egm_step_functions",
            "compute_egm_carry_length",
            "_at_one_splayed_combo",
        ),
        "src/_lcm/egm/step_core.py": (
            "ResourcesOfState.__call__",
            "_ComputeNode.__call__",
            "_SolveOneCombo.__call__",
            "_candidate_supgradient",
            "_compute_constrained_candidates",
            "_compute_nodes_after_first",
            "_compute_nodes_over_savings",
            "_conditional_combo_output",
            "_get_compute_node",
            "_legacy_candidates_with_child_status",
            "_publish_V_and_carry_rows",
            "_refined_rows",
            "_source_construction_status",
            "_with_literal_child_status",
            "bind_cell_floor",
            "tile_block_size",
            "_get_solve_one_combo",
        ),
        "src/_lcm/execution/core_program.py": (
            "_CheckedCoreVariant.__post_init__",
            "_validate_checked_variant",
            "bind_core_program_fixed_params",
        ),
        "src/_lcm/execution/internal_outputs.py": ("_select_path",),
        "src/_lcm/probability.py": (
            "_encoded",
            "_exponent_bias",
            "_int_dtype",
            "_magnitude_bits",
            "_mantissa_bits",
            "_product_parts",
            "_shift_to_normal",
            "_significand_in_unit_range",
            "_smallest_normal_bits",
            "_unbiased_exponent",
            "exact_product",
            "is_below_smallest_normal",
            "is_negative",
            "is_represented_zero",
            "_scaled_bits",
            "_scaled_bits_jvp",
            "is_live",
            "probabilities_form_distribution",
            "regime_mass_is_a_distribution",
            "scaled_by_power_of_two",
        ),
        "src/_lcm/solution/dcegm.py": (
            "DCEGM.build_period_kernels",
            "_DCEGMPeriodKernel.with_fixed_params",
            "DCEGM.__post_init__",
            "_DCEGMArgumentBuilder.__call__",
            "_DCEGMPeriodKernel.__call__",
            "_DCEGMPeriodKernel.__post_init__",
            "_DCEGMPeriodKernel.core_programs",
            "_carry_subset",
            "_consume_bounded_dcegm_output",
            "_dcegm_output_roles",
            "_dcegm_role_template",
            "_dcegm_status_role",
            "_dcegm_values_core",
            "_fail_if_savings_grid_is_stochastic",
            "_stochastic_node_axis",
            "_tiled_axes",
        ),
        "src/_lcm/solution/egm.py": (
            "_EGMCore._value_reconstructed_action",
            "_LiteralDCResourceTransport.__call__",
            "_LiteralDCResourceTransport._at_state",
            "_LiteralDCResourceTransport.value",
            "_build_literal_dc_resource_transport",
            "_read_literal_dc_linear_child",
            "_read_one_row_dc_child",
            "_reduce_one_query_status",
            "_EGMArgumentBuilder._retains_regime_mass",
            "_EGMPeriodKernel.__post_init__",
            "_EGMPeriodKernel.core_programs",
            "_EGMPeriodKernel.with_fixed_params",
            "_build_one_asset_carry_template",
            "_one_sided_boundary_savings_targets",
            "guard_regime_mass",
        ),
        "src/_lcm/solution/feasibility.py": (
            "output_channels",
            "ContinuationReadCounts.__reduce__",
            "_flatten_continuation_read_counts",
            "_flatten_continuation_read_counts_with_keys",
            "_unflatten_continuation_read_counts",
            "count_current_feasibility",
        ),
        "src/_lcm/solution/nbegm.py": (
            "_NBEGMDiscreteCore.__call__",
            "_NBEGMScheduleDiscreteCore.__call__",
            "_collect_nbegm_discrete_spec",
            "_collect_nbegm_schedule_discrete_spec",
        ),
        SOLVER_API_SOURCE: (),
    }
)


def _reviewed_prefix_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Authenticate finite library-owned query arithmetic and checked transport."""
    surface, callables = _REVIEWED_PREFIX_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="reviewed S04/S05 dependency", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append(
            f"reviewed S04/S05 dependency: {source} declaration surface changed"
        )
    return errors


_S02_QUERY_STATUS_CONTRACTS = _contracts(
    {
        "src/_lcm/continuation.py": (
            "EGMQuerySpec.__post_init__",
            "EGMContinuationSpec.__post_init__",
            "validate_query_bound_authority",
            "_same_bound_identity",
            "validate_query_model_authority",
            "build_query_model_authority",
            "_query_bound_evaluator_targets",
            "_query_evaluator_contract",
            "validate_query_evaluator_authority",
            "validate_query_template",
            "EGMRowTopologySpec.__post_init__",
            "_validate_row_topology",
            "_validate_row_topology_authority",
        ),
        "src/_lcm/egm/query_data.py": (
            "EGMQueryData.__post_init__",
            "EGMQueryData.leaves",
            "_query_record_leaves",
            "_flatten_query_record",
            "_flatten_query_record_with_keys",
            "_unflatten_query_record",
            "build_template_egm_query_data",
        ),
        "src/_lcm/egm/carry.py": (
            "_flatten_egm_carry",
            "_flatten_egm_carry_with_keys",
            "_unflatten_egm_carry",
            "_assemble_egm_carry",
            "EGMCarry.leaves",
            "EGMCarry.capabilities",
            "EGMCarry.value_at",
            "EGMCarry.marginal_at",
            "egm_carry_role_tree",
            "egm_query_role_tree",
            "_query_output_role",
            "stack_egm_carries",
            "_stack_carry_leaf",
            "build_template_egm_carry",
            "shard_carry_template",
            "_place_carry_template_on_one_device",
            "_place_carry_leaf",
            "EGMCarry.query_data_for_transport",
        ),
        "src/_lcm/solution/model_authority.py": (
            "build_solution_authority",
            "_validate_model_query_spec",
            "_egm_carry_artifact_layout",
            "_query_leaf_axis_names",
            "_declared_carry_row_state_names",
            "_declared_carry_trailing_state",
            "_model_role_axes",
        ),
        "src/_lcm/solution/continuation_reads.py": ("continuation_leaf_reads",),
        "src/_lcm/solution/continuation_arguments.py": (
            "MarginalLeafArguments.__call__",
            "MarginalLeafCore.__call__",
            "marginal_leaf_reads",
        ),
        "src/_lcm/solution/fingerprint.py": (
            "fingerprint_model_structure",
            "_query_semantic_descriptor",
            "_project_user_regime_declaration",
            "_semantic_fingerprint",
            "_SemanticHasher.visit",
        ),
        "src/_lcm/solution/egm.py": (
            "_EGMCore.__call__",
            "_EGMArgumentBuilder.__call__",
            "_has_mandatory_child_failure",
        ),
        "src/_lcm/egm/budget.py": (
            "get_intrinsic_budget_constraint",
            "_IntrinsicBudgetConstraint.__call__",
        ),
        "src/_lcm/engine.py": (),
        "src/_lcm/dtypes.py": ("canonical_float_dtype",),
        "src/_lcm/post_decision_bound.py": (),
        "src/_lcm/variables.py": (),
        "src/_lcm/state_action_space.py": (),
        "src/_lcm/execution/output_layout.py": (),
        "src/_lcm/solution/feasibility.py": (
            "output_channels",
            "_flatten_bound_status",
            "_flatten_bound_status_with_keys",
            "_unflatten_bound_status",
            "reduce_bound_input_status",
            "summarize_bound_inputs",
            "shift_savings_grid",
            "merge_bound_input_status",
            "validate_runtime_bound_status",
            "consume_runtime_bound_outputs",
            "FeasibilityKernelOutput.__post_init__",
            "CountedGridSearch.__call__",
            "_flatten_bounded_result",
            "_flatten_bounded_result_with_keys",
            "_unflatten_bounded_result",
            "QueryInputStatus.__reduce__",
            "_flatten_query_input_status",
            "_flatten_query_input_status_with_keys",
            "_unflatten_query_input_status",
            "reduce_query_input_status",
            "merge_query_input_status",
            "validate_query_input_status",
        ),
        "src/_lcm/utils/dispatchers.py": (
            "map_over_leading_axis",
            "_map_with_bound_summary",
            "_BoundVmap.__call__",
            "vmap_1d",
            "simulation_spacemap",
            "productmap",
            "tiled_productmap",
            "_RestoreProductAxisOrder.__call__",
            "_restore_mapped_product",
            "_map_grouped_product",
            "_map_whole_product",
            "_ProductMapBatched.__call__",
            "_MappedOverOneMoreAxis.__call__",
        ),
        "src/_lcm/simulation/agent_parallel.py": (
            "shard_agent_function",
            "_evaluate_local_agents",
        ),
        "src/_lcm/regime_building/Q_and_F.py": (
            "runtime_bound_specs",
            "BoundedQAndF.__post_init__",
            "BoundedQAndF.__call__",
            "_BoundUtilitiesAndF.__post_init__",
            "_BoundUtilitiesAndF.evaluated",
            "_get_U_and_F",
            "_BoundFeasibility.__call__",
            "_get_feasibility",
            "_TerminalCollectiveQAndF.evaluated",
            "_CollectiveQAndF.evaluated",
            "_publish_signature",
        ),
        "src/_lcm/regime_building/max_Q_over_a.py": (
            "get_streaming_max_Q_over_a",
            "_StreamedMaxQOverA.__call__",
            "_with_bound_summary",
            "_value_and_feasibility",
            "get_max_Q_over_a",
            "get_argmax_and_max_Q_over_a",
            "_HardMaxQOverA.__call__",
            "_HardMaxArgmaxQOverA.__call__",
            "_SmoothedMaxQOverA.__call__",
            "_TasteShockArgmaxQOverA.__call__",
            "get_action_partitioned_max_Q_over_a",
            "_ActionPartitionedMaxQOverA.__call__",
            "_OnActionPartitionAxis.__call__",
            "_arguments_named",
            "_call_with_operands",
        ),
        "src/_lcm/solution/grid_search.py": (
            "_FlattenBoundedGridSearch.__call__",
            "_GridSearchPeriodKernel.__call__",
            "_split_bound_status",
            "GridSearch.build_period_kernels",
        ),
        "src/_lcm/solution/action_streaming.py": (
            "_bounded_hard_max",
            "_scan_bounded_blocks",
            "_PartitionedStreamingHardMax.__call__",
            "_PartitionedStreamingHardMax.local",
            "_StreamingCollectiveHardMax.__call__",
            "_evaluate_block",
            "_evaluate_owned_block",
            "_evaluate_collective_block",
        ),
        "src/_lcm/solution/kernel_output.py": ("consume_kernel_output",),
        "src/_lcm/solution/backward_induction.py": (
            "solve",
            "_written_period_entries",
            "_run_dispatch_unit",
            "_accumulate_landing_totals",
            "_query_block_status",
        ),
        "src/_lcm/simulation/programs.py": (
            "build_simulation_programs",
            "_decision_programs",
            "_bound_output_roles",
            "_flatten_agent_integrity",
            "_decision_body",
            "with_kept_action_parts",
            "_SelectedOutputs.__call__",
            "_decision_with_action_parts",
            "_DecisionWithActionParts.__call__",
            "_StreamedArgmaxQOverA.__call__",
            "_AgentTiled.__call__",
        ),
        "src/_lcm/simulation/runtime.py": ("_SimulationCandidateCompiler._bound",),
        "src/_lcm/simulation/simulate.py": ("_canonical_Q_at_actions",),
        "src/_lcm/simulation/initial_conditions.py": (
            "_regime_feasibility_mask",
            "_is_any_action_feasible",
            "_is_feasible_without_actions",
            "_admits_any_action",
            "_validate_initial_bound_status",
        ),
        "src/_lcm/transition_checks.py": (
            "validate_off_grid_transitions",
            "_off_grid_target_counts",
            "_off_grid_consumed_names",
            "_repeat_off_grid_counts",
            "_merge_off_grid_counts",
            "_build_off_grid_cell",
            "_OffGridCell.__call__",
            "_off_grid_counts_law",
            "_NamedArgumentsCall.__call__",
            "_GridPointCall.__call__",
            "_off_grid_block_candidates",
            "_validate_off_grid_bound_status",
        ),
        "src/_lcm/simulation/chunk_profiles.py": (
            "profile_simulation_chunk",
            "_record_core",
        ),
        "src/_lcm/simulation/host_operations.py": (
            "ProfiledSimulationOperations.built",
            "_bound_identity",
            "_static_identity",
        ),
        "src/_lcm/simulation/forward_program_profiles.py": ("profile_forward_unit",),
        "src/lcm/model.py": ("Model._lookup_policy",),
        "src/_lcm/utils/functools.py": ("publish_signature",),
        "src/_lcm/solution/landing_counts.py": (
            "landing_checks_of",
            "get_landing_counting_max_Q_over_a",
            "_LandingCountingReduction.__call__",
            "LandingCountedGridSearch.__call__",
            "_feasible_landing_counts",
            "fail_on_reached_landings",
            "_Evaluated.__call__",
        ),
        "src/_lcm/egm/outer_envelope.py": ("stack_candidate_carries",),
        "src/_lcm/regime_building/processing.py": ("_prepare_dcegm_query_models",),
    }
)


def _s02_query_status_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Authenticate selected imported query/status helpers and their declarations."""
    surface, callables = _S02_QUERY_STATUS_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="S02 query/status dependency", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append(
            f"S02 query/status dependency: {source} declaration surface changed"
        )
    return errors


_ASSOCIATED_SAVING_OVERLOAD_COUNTS = {
    "envelope_at_query": 6,
    "empty_envelope_winner": 2,
    "merge_envelope_winner": 2,
    "finish_envelope_winner": 2,
}
_ASSOCIATED_SAVING_OVERLOAD_DECLARATIONS = "@overload\ndef envelope_at_query(\n    *,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND | None = ...,\n    x_query: FloatND,\n    segment_block_size: int = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    return_owner: Literal[False] = ...,\n    candidate_savings: None = ...,\n) -> tuple[FloatND, FloatND, FloatND]: ...\n\n\n@overload\ndef envelope_at_query(\n    *,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND | None = ...,\n    x_query: FloatND,\n    segment_block_size: int = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    return_owner: Literal[True],\n    candidate_savings: None = ...,\n) -> tuple[FloatND, FloatND, FloatND, IntND]: ...\n\n\n@overload\ndef envelope_at_query(\n    *,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND | None = ...,\n    x_query: FloatND,\n    segment_block_size: int = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    return_owner: bool,\n    candidate_savings: None = ...,\n) -> tuple[FloatND, FloatND, FloatND] | tuple[FloatND, FloatND, FloatND, IntND]: ...\n\n\n@overload\ndef envelope_at_query(\n    *,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND | None = ...,\n    x_query: FloatND,\n    segment_block_size: int = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    return_owner: Literal[False] = ...,\n    candidate_savings: Float1D,\n) -> tuple[FloatND, FloatND, FloatND, FloatND]: ...\n\n\n@overload\ndef envelope_at_query(\n    *,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND | None = ...,\n    x_query: FloatND,\n    segment_block_size: int = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    return_owner: Literal[True],\n    candidate_savings: Float1D,\n) -> tuple[FloatND, FloatND, FloatND, FloatND, IntND]: ...\n\n\n@overload\ndef envelope_at_query(\n    *,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND | None = ...,\n    x_query: FloatND,\n    segment_block_size: int = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    return_owner: bool = ...,\n    candidate_savings: Float1D,\n) -> (\n    tuple[FloatND, FloatND, FloatND, FloatND]\n    | tuple[FloatND, FloatND, FloatND, FloatND, IntND]\n): ...\n\n\n@overload\ndef empty_envelope_winner(\n    *, query: FloatND, retain_savings: Literal[False] = ...\n) -> EnvelopeWinner: ...\n\n\n@overload\ndef empty_envelope_winner(\n    *, query: FloatND, retain_savings: Literal[True]\n) -> _SavingsEnvelopeWinner: ...\n\n\n@overload\ndef merge_envelope_winner(\n    *,\n    held: EnvelopeWinner,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND,\n    query: FloatND,\n    arithmetic: ComparisonArithmetic,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    candidate_savings: None = ...,\n) -> EnvelopeWinner: ...\n\n\n@overload\ndef merge_envelope_winner(\n    *,\n    held: _SavingsEnvelopeWinner,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND,\n    query: FloatND,\n    arithmetic: ComparisonArithmetic,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    candidate_savings: Float1D,\n) -> _SavingsEnvelopeWinner: ...\n\n\n@overload\ndef finish_envelope_winner(\n    *,\n    winner: EnvelopeWinner,\n    query: FloatND,\n    arithmetic: ComparisonArithmetic,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n) -> tuple[FloatND, FloatND, FloatND]: ...\n\n\n@overload\ndef finish_envelope_winner(\n    *,\n    winner: _SavingsEnvelopeWinner,\n    query: FloatND,\n    arithmetic: ComparisonArithmetic,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n) -> tuple[FloatND, FloatND, FloatND, FloatND, IntND]: ...\n\n"
_ASSOCIATED_SAVING_CONTRACTS = _contracts(
    {
        ASSOCIATED_SAVING_SOURCE: (
            "envelope_at_query",
            "_savings_link_endpoints",
            "empty_envelope_winner",
            "merge_envelope_winner",
            "finish_envelope_winner",
            "_derived_subnormal_possible",
            "_envelope_exact",
            "_link_blocks",
            "_envelope_blocked_ordinary",
            "_ordinary_block_best",
            "_segment_links_from_candidates",
            "_link_geometry",
            "_along_link",
            "_endpoint_order",
            "_read_exact_channel",
            "_read_ordinary_channel",
            "_mask_infeasible_queries",
            "published_owner",
            "_subnormal_operand_present",
            "_quotient_is_subnormal",
            "_ordinary_block_size",
            "_pad_column",
            "_ordinary_block_step",
            "_block_query_terms",
            "_slope_words",
            "_batched_link_terms",
            "_ordinary_rank_argmax",
            "_pick_column",
            "_spread_over_queries",
            "_take_rows",
            "_publish_decided",
            "_link_terms",
            "_on_the_links_own_scale",
            "_smallest_finite_exponent",
        )
    }
)


_NB_PRODUCER_SOURCE = "src/_lcm/egm/nbegm_step.py"
_NB_PRODUCER_OVERLOAD_COUNTS = {
    "nbegm_multi_interval_step_savings": 5,
    "nbegm_per_interval_continuation_step_savings": 7,
}
_NB_PRODUCER_OVERLOAD_DECLARATIONS = "@overload\ndef nbegm_multi_interval_step_savings(\n    *,\n    cont_value: Float1D,\n    cont_marginal: Float1D,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    inverse_eis: ScalarFloat | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    query_grid: Float1D | None = ...,\n    return_owner: Literal[False] = ...,\n    retain_query: Literal[False] = ...,\n) -> tuple[Float1D, Float1D, Float1D]: ...\n\n\n@overload\ndef nbegm_multi_interval_step_savings(\n    *,\n    cont_value: Float1D,\n    cont_marginal: Float1D,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    inverse_eis: ScalarFloat | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    query_grid: Float1D | None = ...,\n    return_owner: Literal[False] = ...,\n    retain_query: Literal[True],\n) -> _NBEGMQueryStep: ...\n\n\n@overload\ndef nbegm_multi_interval_step_savings(\n    *,\n    cont_value: Float1D,\n    cont_marginal: Float1D,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    inverse_eis: ScalarFloat | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    query_grid: Float1D | None = ...,\n    return_owner: Literal[False] = ...,\n    retain_query: bool = ...,\n) -> tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep: ...\n\n\n@overload\ndef nbegm_multi_interval_step_savings(\n    *,\n    cont_value: Float1D,\n    cont_marginal: Float1D,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    inverse_eis: ScalarFloat | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    query_grid: Float1D | None = ...,\n    return_owner: Literal[True],\n    retain_query: Literal[True],\n) -> _OwnedNBEGMQueryStep: ...\n\n\n@overload\ndef nbegm_multi_interval_step_savings(\n    *,\n    cont_value: Float1D,\n    cont_marginal: Float1D,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    inverse_eis: ScalarFloat | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    query_grid: Float1D | None = ...,\n    return_owner: bool,\n    retain_query: bool,\n) -> tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep | _OwnedNBEGMQueryStep: ...\n\n\n@overload\ndef nbegm_per_interval_continuation_step_savings(\n    *,\n    cont_value: FloatND | None,\n    cont_marginal: FloatND | None,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    coh_grid: Float1D | None = ...,\n    envelope_segment_width: int = ...,\n    extra_savings: FloatND | None = ...,\n    extra_cont_value: FloatND | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,\n    interval_width: int = ...,\n    interval_indices: Int1D | None = ...,\n    query_status_slots: Literal[0] = ...,\n    collect_continuation_read_counts: Literal[False] = False,\n    return_owner: Literal[False] = ...,\n    retain_query: Literal[False] = ...,\n) -> tuple[Float1D, Float1D, Float1D]: ...\n\n\n@overload\ndef nbegm_per_interval_continuation_step_savings(\n    *,\n    cont_value: FloatND | None,\n    cont_marginal: FloatND | None,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    coh_grid: Float1D | None = ...,\n    envelope_segment_width: int = ...,\n    extra_savings: FloatND | None = ...,\n    extra_cont_value: FloatND | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,\n    interval_width: int = ...,\n    interval_indices: Int1D | None = ...,\n    query_status_slots: Literal[0] = ...,\n    collect_continuation_read_counts: Literal[False] = False,\n    return_owner: Literal[True],\n    retain_query: Literal[False] = ...,\n) -> tuple[Float1D, Float1D, Float1D, Int1D]: ...\n\n\n@overload\ndef nbegm_per_interval_continuation_step_savings(\n    *,\n    cont_value: FloatND | None,\n    cont_marginal: FloatND | None,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    coh_grid: Float1D | None = ...,\n    envelope_segment_width: int = ...,\n    extra_savings: FloatND | None = ...,\n    extra_cont_value: FloatND | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,\n    interval_width: int = ...,\n    interval_indices: Int1D | None = ...,\n    query_status_slots: Literal[0] = ...,\n    collect_continuation_read_counts: Literal[False] = False,\n    return_owner: bool,\n    retain_query: Literal[False] = ...,\n) -> tuple[Float1D, Float1D, Float1D] | tuple[Float1D, Float1D, Float1D, Int1D]: ...\n\n\n@overload\ndef nbegm_per_interval_continuation_step_savings(\n    *,\n    cont_value: FloatND | None,\n    cont_marginal: FloatND | None,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    coh_grid: Float1D | None = ...,\n    envelope_segment_width: int = ...,\n    extra_savings: FloatND | None = ...,\n    extra_cont_value: FloatND | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,\n    interval_width: int = ...,\n    interval_indices: Int1D | None = ...,\n    query_status_slots: Literal[0] = ...,\n    collect_continuation_read_counts: Literal[False] = False,\n    return_owner: Literal[False] = ...,\n    retain_query: Literal[True],\n) -> _NBEGMQueryStep: ...\n\n\n@overload\ndef nbegm_per_interval_continuation_step_savings(\n    *,\n    cont_value: FloatND | None,\n    cont_marginal: FloatND | None,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    coh_grid: Float1D | None = ...,\n    envelope_segment_width: int = ...,\n    extra_savings: FloatND | None = ...,\n    extra_cont_value: FloatND | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,\n    interval_width: int = ...,\n    interval_indices: Int1D | None = ...,\n    query_status_slots: Literal[0] = ...,\n    collect_continuation_read_counts: Literal[False] = False,\n    return_owner: Literal[True],\n    retain_query: Literal[True],\n) -> _OwnedNBEGMQueryStep: ...\n\n\n@overload\ndef nbegm_per_interval_continuation_step_savings(\n    *,\n    cont_value: FloatND | None,\n    cont_marginal: FloatND | None,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    coh_grid: Float1D | None = ...,\n    envelope_segment_width: int = ...,\n    extra_savings: FloatND | None = ...,\n    extra_cont_value: FloatND | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,\n    interval_width: int = ...,\n    interval_indices: Int1D | None = ...,\n    query_status_slots: int = ...,\n    collect_continuation_read_counts: bool = False,\n    return_owner: Literal[False] = ...,\n    retain_query: bool = ...,\n) -> _NBEGMUnownedIntervalResult: ...\n\n\n@overload\ndef nbegm_per_interval_continuation_step_savings(\n    *,\n    cont_value: FloatND | None,\n    cont_marginal: FloatND | None,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    coh_grid: Float1D | None = ...,\n    envelope_segment_width: int = ...,\n    extra_savings: FloatND | None = ...,\n    extra_cont_value: FloatND | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,\n    interval_width: int = ...,\n    interval_indices: Int1D | None = ...,\n    query_status_slots: int = ...,\n    collect_continuation_read_counts: bool = False,\n    return_owner: bool = ...,\n    retain_query: bool = ...,\n) -> _NBEGMIntervalResult: ...\n\n"
_RETAINED_PREFIX_CONTRACTS = _contracts(
    {
        "src/_lcm/utils/counts.py": ("sum_counts", "add_counts"),
        "src/_lcm/egm/nbegm_step.py": (
            "nbegm_multi_interval_step_savings",
            "nbegm_per_interval_continuation_step_savings",
            "_query_node_kind",
            "_make_nbegm_query_data",
            "_invert_euler_over_savings",
            "_invert_euler_at_node",
            "_ez_flow_power_structure",
            "_discounted_continuation",
            "_invert_coh_with_linear_extension",
            "_linear_extension",
            "_degenerate_inversion",
            "_next_segment_id",
            "_as_pairs",
            "_stack_flat",
            "_interval_corner_candidates",
            "_fixed_savings_corner",
            "_publish_no_action_carry",
            "_publish_interval_step",
            "_IntervalCaseSolver.__call__",
            "_solve_packed_interval",
            "_streamed_interval_block_layout",
            "_streamed_block_candidate_positions",
            "_StreamedIntervalLayout.total_candidates",
            "_streamed_interval_continuation_envelope",
            "_IntervalWinnerStep.__call__",
            "_kill_padding",
            "_point_candidate_segment_bases",
            "_savings_node_point_candidates_for_interval_block",
            "_savings_node_point_candidates",
            "_refine_savings_node_actions",
            "_invert_euler_over_rows",
        ),
        "src/_lcm/egm/nbegm_segments.py": (
            "affords_an_action",
            "mask_dead_candidates",
            "segment_ids_from_folds",
        ),
        "src/_lcm/egm/framed_arithmetic.py": (
            "framed_difference",
            "binade_exponent",
            "_dyadic_parts",
            "_two_diff",
        ),
        "src/_lcm/egm/ez_kernel.py": (
            "ez_consumption_from_euler",
            "ez_marginal_of_resource",
            "ez_period_value",
        ),
        "src/_lcm/power_mean.py": (
            "weighted_power_mean_of_pair",
            "_applied_to_anchor",
            "_log_term",
        ),
        "src/_lcm/probability.py": (
            "log_of_nonnegative",
            "_log_of_nonnegative_bits",
            "rescaled_weight_pair",
        ),
    }
)


def _nb_producer_implementation(*, tree: ast.Module, name: str) -> ast.FunctionDef:
    """Select a declared NB runtime body beside exact ordered typing stubs."""
    if name not in _NB_PRODUCER_OVERLOAD_COUNTS:
        raise ValueError(f"{name} is not a reviewed retained producer overload")
    expected = [
        node
        for node in ast.parse(_NB_PRODUCER_OVERLOAD_DECLARATIONS).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    count = _NB_PRODUCER_OVERLOAD_COUNTS[name]
    bindings = _scope_binding_counts(tree.body)
    if (
        len(expected) != count
        or len(functions) != count + 1
        or bindings.get(name) != count + 1
        or bindings.get("overload") != 1
        or _relevant_imports(tree=tree, names={"overload"})
        != ["from typing import Literal, NamedTuple, cast, overload"]
        or [_ast_key(node) for node in functions[:count]]
        != [_ast_key(node) for node in expected]
        or functions[-1].decorator_list
    ):
        raise ValueError(f"{name} overload declarations changed")
    return functions[-1]


def _retained_prefix_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Check only newly selected bodies in the existing prefix canonical store."""
    surface, callables = _RETAINED_PREFIX_CONTRACTS[source]
    ordinary = {
        name: digest
        for name, digest in callables.items()
        if source != _NB_PRODUCER_SOURCE
        or (
            name not in _NB_PRODUCER_OVERLOAD_COUNTS
            and name != "_IntervalWinnerStep.__call__"
        )
    }
    errors = _exact_callable_errors(
        tree=tree, label="retained DC/NB dependency", contracts=ordinary
    )
    if source == _NB_PRODUCER_SOURCE:
        for name in _NB_PRODUCER_OVERLOAD_COUNTS:
            try:
                implementation = _nb_producer_implementation(tree=tree, name=name)
            except ValueError as error:
                errors.append(f"retained DC/NB dependency: {error}")
            else:
                if _callable_ast_sha256(implementation) != callables[name]:
                    errors.append(
                        f"retained DC/NB dependency: exact callable corridor {name!r} changed"
                    )
    if source == _NB_PRODUCER_SOURCE:
        name = "_IntervalWinnerStep.__call__"
        try:
            implementation = _select_interval_winner_call(
                tree=tree, checker=sys.modules[__name__]
            )
        except ValueError as error:
            errors.append(f"retained DC/NB dependency: {error}")
        else:
            if _callable_ast_sha256(implementation) != callables[name]:
                errors.append(
                    f"retained DC/NB dependency: exact callable corridor {name!r} changed"
                )
    if _transport_module_surface(tree) != surface:
        errors.append(
            f"retained DC/NB dependency: {source} declaration surface changed"
        )
    return errors


def _associated_saving_implementation(
    *, tree: ast.Module, name: str
) -> ast.FunctionDef:
    """Select one of four runtime bodies beside its exact ordered typing stubs."""
    if name not in _ASSOCIATED_SAVING_OVERLOAD_COUNTS:
        raise ValueError(f"{name} is not a reviewed associated saving overload")
    expected = [
        node
        for node in ast.parse(_ASSOCIATED_SAVING_OVERLOAD_DECLARATIONS).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    count = _ASSOCIATED_SAVING_OVERLOAD_COUNTS[name]
    bindings = _scope_binding_counts(tree.body)
    imports = _relevant_imports(tree=tree, names={"overload"})
    if (
        len(functions) != count + 1
        or len(expected) != count
        or bindings.get(name) != count + 1
        or bindings.get("overload") != 1
        or imports
        != [
            "from typing import Literal, NamedTuple, Protocol, cast, overload, runtime_checkable"
        ]
        or [_ast_key(node) for node in functions[:count]]
        != [_ast_key(node) for node in expected]
        or functions[-1].decorator_list
    ):
        raise ValueError(f"{name} overload declarations changed")
    return functions[-1]


def _associated_saving_errors(*, tree: ast.Module) -> list[str]:
    """Authenticate original savings through the existing selected envelope tuple."""
    surface, callables = _ASSOCIATED_SAVING_CONTRACTS[ASSOCIATED_SAVING_SOURCE]
    errors = _exact_callable_errors(
        tree=tree,
        label="associated saving dependency",
        contracts={
            name: digest
            for name, digest in callables.items()
            if name not in _ASSOCIATED_SAVING_OVERLOAD_COUNTS
        },
    )
    for name in _ASSOCIATED_SAVING_OVERLOAD_COUNTS:
        try:
            implementation = _associated_saving_implementation(tree=tree, name=name)
        except ValueError as error:
            errors.append(f"associated saving dependency: {error}")
        else:
            if _callable_ast_sha256(implementation) != callables[name]:
                errors.append(
                    f"associated saving dependency: exact callable corridor {name!r} changed"
                )
    if _transport_module_surface(tree) != surface:
        errors.append(
            f"associated saving dependency: {ASSOCIATED_SAVING_SOURCE} declaration surface changed"
        )
    return errors


_FINITE_REPLAY_CONTRACTS = _contracts(
    {
        SIMULATION_POLICY_PROGRAMS_SOURCE: (
            "ReplayPayload.from_policy",
            "ReplayPayload.restore",
            "_flatten_payload",
            "_unflatten_payload",
            "declare_finite_replay_programs",
            "_program",
            "_policy_reads",
            "_Prepare.__call__",
            "_Rank.__signature__",
            "_Rank.__call__",
        ),
        PUBLISHED_POLICY_SOURCE: ("_flatten_nnbegm_policy", "_unflatten_nnbegm_policy"),
        MODEL_PROCESSING_SOURCE: ("build_regimes_and_template",),
    }
)


def _finite_replay_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Pin the finite producer schema, dynamic payload and declared stage transport.

    Producer numerical kernels are outside this structural obligation. The
    registered leaf order and immutable reconstruction schema authenticate the
    four/five array locators, while the stage bodies retain the complete bank
    and unchanged canonical ranking. Executable tests separately compare real
    producer payloads, dynamic replacement, masks, candidate owners and levels.
    """
    surface, callables = _FINITE_REPLAY_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="finite replay transport", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append("finite replay transport: module or producer schema changed")
    return errors


_NBEGM_DONATION_PINS = _callable_pins(
    source=NBEGM_SOURCE,
    names=(
        "NBEGM.declare_continuation_reads",
        "_ride_marginal_adapters",
        "_rides_marginal_leaf",
        "_with_ride_marginal_reads",
    ),
)


_NBEGM_DONATION_SURFACE = _surface_pin(NBEGM_SOURCE)


def _nbegm_donation_errors(tree: ast.Module) -> list[str]:
    """Pin donation installation and eligibility, excluding NB-EGM method arithmetic."""
    errors = _exact_callable_errors(
        tree=tree,
        label="NB-EGM donation declaration",
        contracts=_NBEGM_DONATION_PINS,
    )
    if _transport_module_surface(tree) != _NBEGM_DONATION_SURFACE:
        errors.append("NB-EGM donation declaration: module bindings changed")
    return errors


_CONTINUATION_ARGUMENT_PINS = _callable_pins(
    source=CONTINUATION_ARGUMENTS_SOURCE,
    names=(
        "MarginalLeafArguments.__call__",
        "MarginalLeafCore.__call__",
        "marginal_leaf_reads",
    ),
)


_CONTINUATION_ARGUMENT_SURFACE = _surface_pin(CONTINUATION_ARGUMENTS_SOURCE)


def _continuation_argument_errors(tree: ast.Module) -> list[str]:
    """Pin the sole marginal operand, residual tree and exact carry reconstruction."""
    errors = _exact_callable_errors(
        tree=tree,
        label="donation argument transport",
        contracts=_CONTINUATION_ARGUMENT_PINS,
    )
    if _transport_module_surface(tree) != _CONTINUATION_ARGUMENT_SURFACE:
        errors.append("donation argument transport: module bindings changed")
    return errors


_BACKWARD_OUTPUT_LAYOUT_PINS = _callable_pins(
    source=BACKWARD_INDUCTION_SOURCE,
    names=(
        "_period_transfer_scratch_reservations",
        "_continuous_value_replica_required",
        "_evaluate_edge_fold",
        "_lower_and_compile_wave",
        "_lower_resolved_candidate",
        "CompilationWave.lower",
        "CompilationWave._submit",
        "CompilationWave.__exit__",
        "CompilationWave.close",
        "CompilationWave._raise_first_compile_error",
        "_compile_and_log",
        "_run_period_kernel",
        "_regime_retains_replay",
        "_select_period_programs",
        "_selected_artifact_keys_for_cell",
        "_compile_all_functions",
        "_prepare_solve_programs",
        "_CompilerMemoryLookup.__call__",
        "_resolve_output_layouts_and_lowering_keys",
        # The structural blueprint is where every program is materialized
        # and its top-ranked candidate resolved against abstract inputs; a
        # warm solve binds the stored blueprint, so the recipe, its key and
        # its per-call binding are one corridor with the resolver above.
        "_build_structural_blueprint",
        "_bind_structural_blueprint",
        "_structural_key",
        "_select_runtime_donation_cores",
        "_donation_ownership_refusal",
        "_consumer_key",
        "_resolve_program_for_execution",
        "_resolve_value_input_transfer_plan",
        "_resolve_value_transfer_layout",
        "_lowering_key",
        "_abstract_arguments_key",
        "_abstract_value_key",
        "_abstract_leaf_key",
        "_output_roles_key",
        "_assert_lowered_output_roles",
        "_attach_resolved_output_layout",
        "_publish_kernel_value",
        "_resident_inventory_by_triple",
        "_period_feasibility_counter_reservations",
        "_candidate_resident_bytes",
        "_resident_bytes_excluding_reads",
        "_compiler_reads_source",
        "_period_copy_reservations",
        "_internal_reservations_by_cell",
        "_internal_leaf_bytes",
        "_retained_base_space_arrays",
        "_base_space_arrays",
        "_current_iid_node_arrays",
        "_CandidateResidencyLookup.__call__",
    ),
)


_BACKWARD_OUTPUT_LAYOUT_SURFACE = _surface_pin(BACKWARD_INDUCTION_SOURCE)


def _backward_output_layout_errors(tree: ast.Module) -> list[str]:
    """Pin native graph resolution and V/D publication through solve execution."""
    errors = _exact_callable_errors(
        tree=tree,
        label="backward output-layout transport",
        contracts=_BACKWARD_OUTPUT_LAYOUT_PINS,
    )
    # A stored blueprint outlives its solve, so it may hold only abstract,
    # immutable recipe facts: no ledger, donation, lowering key or cursor.
    errors.extend(
        _class_surface_errors(
            tree=tree,
            label="backward output-layout transport",
            class_name="_StructuralBlueprint",
            fields=(
                "order: tuple[_CoreTriple, ...]",
                "programs: frozendict[_CoreTriple, CoreProgram]",
                "layouts: frozendict[_CoreTriple, ResolvedOutputLayout]",
                "resolved_programs: frozendict[_CoreCandidate, ResolvedCoreProgram]",
                "internal_templates: frozendict[_CoreCandidate, frozendict[ReferenceName, ShapeDtypePytree]]",
                "frontiers: frozendict[_CoreTriple, _CoreFrontier]",
                "frontier_lengths: frozendict[_CoreTriple, int]",
                "transfer_consumers: frozendict[_ConsumerKey, frozenset[_CoreTriple]]",
                "representative_metadata: frozendict[_CoreTriple, _ProgramExecutionMetadata]",
            ),
            methods=(),
            decorators=("dataclasses.dataclass(frozen=True, kw_only=True)",),
        )
    )
    if _transport_module_surface(tree) != _BACKWARD_OUTPUT_LAYOUT_SURFACE:
        errors.append("backward output-layout transport: module bindings changed")
    try:
        solve = _definition(tree=tree, name="solve")
    except ValueError as error:
        errors.append(f"backward output-layout transport: {error}")
    else:
        fixed_inputs = [
            keyword.value
            for call in ast.walk(solve)
            if isinstance(call, ast.Call)
            and _call_name(call) == "_compile_all_functions"
            for keyword in call.keywords
            if keyword.arg == "fixed_input_arrays"
        ]
        if len(fixed_inputs) != 1 or not _expression_matches(
            node=fixed_inputs[0],
            source=(
                "(retained_input_arrays, _base_space_arrays(spaces=base_state_action_spaces))"
            ),
        ):
            errors.append(
                "backward output-layout transport: fixed owner inputs changed"
            )
        if _scope_binding_counts(solve.body).get("retained_input_arrays", 0):
            errors.append(
                "backward output-layout transport: retained caller inputs rebound"
            )

        def _is_kernel_output(statement: ast.stmt) -> bool:
            return (
                isinstance(statement, ast.Assign)
                and any(
                    _target_names(target) == ("output", "_blocked")
                    for target in statement.targets
                )
                and isinstance(statement.value, ast.Call)
                and _call_name(statement.value) == "_run_dispatch_unit"
            )

        loops = [
            node
            for node in ast.walk(solve)
            if isinstance(node, ast.For)
            and any(_is_kernel_output(statement) for statement in node.body)
        ]
        corridors: list[list[ast.stmt]] = []
        for loop in loops:
            starts = [
                index
                for index, statement in enumerate(loop.body)
                if _is_kernel_output(statement)
            ]
            ends = [
                index
                for index, statement in enumerate(loop.body)
                if isinstance(statement, ast.Assign)
                and any(
                    ast.unparse(target) == "period_solution[regime_name]"
                    for target in statement.targets
                )
            ]
            if len(starts) == len(ends) == 1 and starts[0] <= ends[0]:
                corridors.append(loop.body[starts[0] : ends[0] + 1])
        expected = "b1fcba7e2ee8ba530c402a847c46cd19123a5be0e4e131348f0e587751e35817"
        if len(corridors) != 1 or _statements_ast_sha256(corridors[0]) != expected:
            errors.append(
                "backward output-layout transport: solve publication corridor changed"
            )
    return errors


_TERMINAL_OUTPUT_WRAPPER_PINS = _callable_pins(
    source=PROCESSING_SOURCE,
    names=(
        "_TerminalCarryPeriodKernel.core_programs",
        "_TerminalCarryPeriodKernel.core_program_order",
        "_TerminalCarryPeriodKernel.with_fixed_params",
        "_TerminalCarryPeriodKernel.__call__",
    ),
)


def _terminal_output_wrapper_errors(tree: ast.Module) -> list[str]:
    """Pin terminal decoration and its sole native graph delegation."""
    errors = _class_surface_errors(
        tree=tree,
        label="terminal output-layout wrapper",
        class_name="_TerminalCarryPeriodKernel",
        fields=(
            "base: PeriodKernel",
            "carry_producer: EGMCarryProducer",
            "regime_name: RegimeName",
            "member_index: int",
            "row_state_names: tuple[StateName, ...]",
        ),
        methods=(
            "core_programs",
            "core_program_order",
            "with_fixed_params",
            "__call__",
        ),
    )
    errors.extend(
        _exact_callable_errors(
            tree=tree,
            label="terminal output-layout wrapper",
            contracts=_TERMINAL_OUTPUT_WRAPPER_PINS,
        )
    )
    return errors


_PERIOD_REPLAY_PINS = _callable_pins(
    source=PERIOD_REPLAY_SOURCE,
    names=(
        "replay_period",
        "_compile_cores_for_one_period",
        "_core_build_context_for_one_period",
    ),
)


def _period_replay_errors(tree: ast.Module) -> list[str]:
    """Pin replay to the same graph, builder, resolver, and output-role checks."""
    return _exact_callable_errors(
        tree=tree,
        label="period replay native-program transport",
        contracts=_PERIOD_REPLAY_PINS,
    )


def _corridor_errors(
    *,
    tree: ast.Module,
    outer_name: str,
    nested_name: str,
    class_name: str,
    fields: tuple[str, ...],
    simulate: bool,
) -> list[str]:
    tree = _candidate_value_projection(tree)
    label = "simulate" if simulate else "solve"
    errors: list[str] = []
    try:
        binding, nested = _ordinary_kernel(
            tree=tree,
            outer_name=outer_name,
            nested_name=nested_name,
            class_name=class_name,
            fields=fields,
        )
    except ValueError as error:
        return [f"{label}: {error}"]
    if not _exact_reducer_signature_call(
        call=binding, simulate=simulate, taste_shocks=False
    ):
        errors.append(f"{label}: ordinary reducer signature wrapper changed")
    body = _body_without_docstring(nested)
    if not body:
        return [*errors, f"{label}: ordinary reducer corridor is empty"]
    origin, *household = body
    if not _q_and_f_origin(origin):
        errors.append(
            f"{label}: first corridor statement is not exact Q_arr/F_arr origin"
        )
    if not _exact_collective_body(body=household, simulate=simulate):
        errors.append(
            f"{label}: household corridor contains a non-allowlisted transformation"
        )
    for statement in ast.walk(nested):
        if isinstance(statement, ast.stmt) and statement is not origin:
            assigned = _assigned_names(statement)
            if {"Q_arr", "F_arr"} & assigned:
                errors.append(
                    f"{label}: candidate arrays are reassigned or deleted at line "
                    f"{getattr(statement, 'lineno', '?')}"
                )
    return errors


def _taste_corridor_errors(
    *,
    tree: ast.Module,
    outer_name: str,
    nested_name: str,
    class_name: str,
    fields: tuple[str, ...],
    simulate: bool,
) -> list[str]:
    """Pin one taste-shock route from exact Q/F origin through its full reducer."""
    tree = _candidate_value_projection(tree)
    label = "taste-shock simulate" if simulate else "taste-shock solve"
    try:
        binding, nested = _taste_kernel(
            tree=tree,
            outer_name=outer_name,
            nested_name=nested_name,
            class_name=class_name,
            fields=fields,
        )
    except ValueError as error:
        return [f"{label}: {error}"]
    errors: list[str] = []
    if not _exact_reducer_signature_call(
        call=binding, simulate=simulate, taste_shocks=True
    ):
        errors.append(f"{label}: taste reducer signature wrapper changed")
    if not _nested_reducer_signature(nested):
        errors.append(f"{label}: nested reducer signature changed")

    expected_solve = r"""Q_arr, F_arr = self.Q_and_F(
    next_regime_to_V_arr=next_regime_to_V_arr,
    **states_actions_params,
)
values, dissolution = decider_smoothed_readout(
    Q=Q_arr,
    feasibility=F_arr,
    weights=_stacked_pareto_weights(
        pareto_weights=self.pareto_weights,
        members=self.members,
        states_actions_params=frozendict(states_actions_params),
    ),
    n_discrete_action_axes=self.n_discrete_action_axes,
    scale=cast("ScalarFloat", states_actions_params[TASTE_SHOCK_SCALE_PARAM]),
)
return values, dissolution
"""
    expected_simulate = r"""taste_shock_key = cast(
    "Array", states_actions_params.pop("taste_shock_key")
)
Q_arr, F_arr = self.Q_and_F(
    next_regime_to_V_arr=next_regime_to_V_arr,
    **states_actions_params,
)
return _household_taste_shock_draw(
    Q_arr=Q_arr,
    F_arr=F_arr,
    weights=_stacked_pareto_weights(
        pareto_weights=self.pareto_weights,
        members=self.members,
        states_actions_params=frozendict(states_actions_params),
    ),
    n_discrete_action_axes=self.n_discrete_action_axes,
    taste_shock_key=taste_shock_key,
    scale=cast("FloatND", states_actions_params[TASTE_SHOCK_SCALE_PARAM]),
)
"""
    expected = expected_simulate if simulate else expected_solve
    if not _body_matches(node=nested, expected_source=expected):
        errors.append(
            f"{label}: executable body differs from the exact raw-Q/F full reduction"
        )
    return errors


def _taste_noise_errors(tree: ast.Module) -> list[str]:
    """Pin the per-discrete-cell mean-zero Gumbel helper and its imports."""
    errors: list[str] = []
    try:
        node = _definition(tree=tree, name="draw_taste_shock_noise")
    except ValueError as error:
        return [f"taste noise: {error}"]
    if node.decorator_list:
        errors.append("taste noise: decorators are not allowlisted")
    if not _keyword_only_signature(node=node, names=("key", "shape", "scale")):
        errors.append("taste noise: signature changed")
    expected_body = r"""if key.shape == (1,):
    gumbel = jax.custom_batching.sequential_vmap(
        functools.partial(jax.random.gumbel, shape=shape)
    )(key[0])
else:
    gumbel = jax.random.gumbel(key, shape)
return scale * (gumbel - EULER_GAMMA)
"""
    if not _body_matches(node=node, expected_source=expected_body):
        errors.append(
            "taste noise: body is not one scaled mean-zero Gumbel draw per cell"
        )

    imports = _relevant_imports(
        tree=tree,
        names={
            "cast",
            "functools",
            "jax",
            "jnp",
            "math",
            "range",
            "tuple",
            "EULER_GAMMA",
        },
    )
    expected_imports = sorted(
        [
            "import functools",
            "import jax",
            "import jax.numpy as jnp",
            "import math",
            "from typing import ClassVar, cast",
            "from _lcm.logsum import EULER_GAMMA",
        ]
    )
    if imports != expected_imports:
        errors.append("taste noise: JAX/logsum import bindings changed")

    constants = list(_scope_bindings(tree).get("TASTE_SHOCK_SCALE_PARAM", ()))
    if not (
        len(constants) == 1
        and isinstance(constants[0], ast.Assign)
        and isinstance(constants[0].value, ast.Constant)
        and constants[0].value.value == "taste_shocks__scale"
    ):
        errors.append("taste noise: taste-shock scale parameter binding changed")

    if _rebinds(
        tree=tree,
        names={
            "cast",
            "draw_taste_shock_noise",
            "functools",
            "jax",
            "jnp",
            "math",
            "range",
            "tuple",
            "EULER_GAMMA",
        },
    ):
        errors.append(
            "taste noise: module-level helper/import rebinding is not allowlisted"
        )
    return errors


def _logsum_reducer_errors(tree: ast.Module) -> list[str]:
    """Pin the stable full-axis logsum and softmax helper exactly."""
    errors: list[str] = []
    try:
        node = _definition(tree=tree, name="logsum_and_softmax")
    except ValueError as error:
        return [f"logsum reducer: {error}"]
    if node.decorator_list:
        errors.append("logsum reducer: decorators are not allowlisted")
    if not _keyword_only_signature(node=node, names=("values", "scale", "axes")):
        errors.append("logsum reducer: signature changed")
    expected_body = r"""v_max = jnp.max(values, axis=axes, keepdims=True)
finite_max = jnp.where(jnp.isneginf(v_max), 0.0, v_max)
shifted = (values - finite_max) / scale
smoothed = jnp.squeeze(finite_max, axis=axes) + scale * logsumexp(
    shifted, axis=axes
)
all_masked = jnp.all(jnp.isneginf(values), axis=axes, keepdims=True)
probs = jnp.where(all_masked, 0.0, jax.nn.softmax(shifted, axis=axes))
return smoothed, probs
"""
    if not _body_matches(node=node, expected_source=expected_body):
        errors.append(
            "logsum reducer: executable body differs from the exact full-value flow"
        )
    imports = _relevant_imports(tree=tree, names={"jax", "jnp", "logsumexp"})
    expected_imports = sorted(
        [
            "import jax",
            "import jax.numpy as jnp",
            "from jax.scipy.special import logsumexp",
        ]
    )
    if imports != expected_imports:
        errors.append("logsum reducer: JAX/logsumexp import bindings changed")
    gamma = list(_scope_bindings(tree).get("EULER_GAMMA", ()))
    if not (
        len(gamma) == 1
        and isinstance(gamma[0], ast.Assign)
        and isinstance(gamma[0].value, ast.Constant)
        and gamma[0].value.value == 0.5772156649015329
    ):
        errors.append("logsum reducer: Euler-Gamma centering constant changed")
    if _rebinds(tree=tree, names={"logsum_and_softmax", "jax", "jnp", "logsumexp"}):
        errors.append("logsum reducer: module-level rebinding is not allowlisted")
    return errors


def _argmax_reducer_errors(tree: ast.Module) -> list[str]:
    """Certify the shared paired maxima and their representation helpers exactly."""
    errors: list[str] = []
    try:
        move = _definition(tree=tree, name="_move_axes_to_back")
        flatten = _definition(tree=tree, name="_flatten_last_n_axes")
        pair_max = _definition(tree=tree, name="max_and_smallest_id")
        pair_reduce = _definition(tree=tree, name="_paired_max")
        float_order_key = _definition(tree=tree, name="_float_order_key")
        float_reverse_bits = _definition(tree=tree, name="_reverse_negative_bits")
        float_infinity_key = _definition(tree=tree, name="_float_infinity_key")
        float_keys_equal = _definition(tree=tree, name="_float_keys_equal")
        float_key_reduce = _definition(tree=tree, name="_reduce_float_keys")
        float_key_order = _definition(
            tree=tree, name="_larger_float_key_then_smaller_id"
        )
        lexicographic_max = _definition(
            tree=tree, name="max_lexicographic_and_smallest_id"
        )
        lexicographic_reduce = _definition(tree=tree, name="_lexicographic_max")
        ranked_key = _definition(tree=tree, name="_ranked_key")
        lowest_key = _definition(tree=tree, name="_lowest_key")
        lexicographic_order = _definition(tree=tree, name="_lexicographically_larger")
    except ValueError as error:
        return [f"argmax reducer: {error}"]

    if move.decorator_list or flatten.decorator_list:
        errors.append("argmax reducer: decorators are not allowlisted")
    if not _keyword_only_signature(node=move, names=("a", "axes")):
        errors.append("argmax reducer: axis-move helper signature changed")
    if not _keyword_only_signature(node=flatten, names=("a", "n")):
        errors.append("argmax reducer: flatten helper signature changed")

    expected_pair_max = r"""initial_arr = jnp.asarray(initial, dtype=values.dtype)
return _paired_max_no_derivative(values, ids, initial_arr)
"""
    expected_pair_reduce = r"""best_key, best_id = _reduce_float_keys(keys=_float_order_key(values), ids=ids, initial_key=_float_order_key(initial), infinity_key=_float_infinity_key(values.dtype))
return (jax.lax.bitcast_convert_type(_reverse_negative_bits(best_key), values.dtype), best_id)
"""
    expected_float_key = r"""if values.dtype.itemsize not in (2, 4, 8):
    msg = f'Use 16-, 32- and 64-bit IEEE floats; got {values.dtype}.'
    raise ValueError(msg)
integer = jnp.dtype(f'int{values.dtype.itemsize * 8}')
bits = jax.lax.bitcast_convert_type(values, integer)
if values.shape[-1:] == (1,):
    return jax.lax.optimization_barrier(_reverse_negative_bits(bits))
return _reverse_negative_bits(bits)
"""
    expected_float_reverse_bits = r"""magnitude_mask = jnp.iinfo(bits.dtype).max
return bits ^ bits >> bits.dtype.itemsize * 8 - 1 & magnitude_mask
"""
    expected_float_key_order = r"""left_key, left_id = left
right_key, right_id = right
valid = (left_key >= ~infinity_key) & (left_key <= infinity_key) & (right_key >= ~infinity_key) & (right_key <= infinity_key)
tie = _float_keys_equal(left=left_key, right=right_key)
key = jnp.where(valid, jnp.maximum(left_key, right_key), left_key)
identity = jnp.where(tie, jnp.minimum(left_id, right_id), jnp.where(right_key > left_key, right_id, left_id))
return (key, jnp.where(valid, identity, left_id))
"""
    expected_float_infinity_key = r"""info = jnp.finfo(dtype)
return 2 * info.maxexp - 1 << info.nmant
"""
    expected_float_keys_equal = r"""both_zero = (left >= -1) & (left <= 0) & (right >= -1) & (right <= 0)
return (left == right) | both_zero
"""
    expected_float_key_reduce = r"""no_id = jnp.asarray(NO_ID, dtype=jnp.int32)
choose = partial(_larger_float_key_then_smaller_id, infinity_key=infinity_key)
best = jax.lax.reduce((keys, ids), (jnp.asarray(~infinity_key, dtype=keys.dtype), no_id), choose, (keys.ndim - 1,))
return choose(best, (initial_key, no_id))
"""
    expected_lexicographic_max = r"""return _lexicographic_max_no_derivative(values, ids, where)
"""
    expected_lexicographic_reduce = r"""no_id = jnp.asarray(NO_ID, dtype=jnp.int32)
keys = tuple(_ranked_key(values=value, where=where) for value in values)
any_nan, *best_keys, best_id = jax.lax.reduce(
    (where & jnp.isnan(values[0]), *keys, jnp.where(where, ids, no_id)),
    (
        jnp.zeros((), dtype=bool),
        *(_lowest_key(key.dtype) for key in keys),
        no_id,
    ),
    _nan_or_lexicographically_larger,
    (ids.ndim - 1,),
)
return (
    tuple(
        jax.lax.bitcast_convert_type(_reverse_negative_bits(key), value.dtype)
        for key, value in zip(best_keys, values, strict=True)
    ),
    best_id,
    any_nan,
)
"""
    expected_ranked_key = r"""keys = _float_order_key(values)
infinity_key = _float_infinity_key(values.dtype)
is_number = (keys >= ~infinity_key) & (keys <= infinity_key)
return jnp.where(where & is_number, keys, _lowest_key(keys.dtype))
"""
    expected_lowest_key = r"""infinity_key = _float_infinity_key(jnp.dtype(f"float{dtype.itemsize * 8}"))
return jnp.asarray(~infinity_key - 1, dtype=dtype)
"""
    expected_lexicographic_order = r"""right_wins = right[-1] < left[-1]
for left_key, right_key in zip(left[-2::-1], right[-2::-1], strict=True):
    right_wins = jnp.where(
        _float_keys_equal(left=left_key, right=right_key),
        right_wins,
        right_key > left_key,
    )
return tuple(
    jnp.where(right_wins, right_item, left_item)
    for left_item, right_item in zip(left, right, strict=True)
)
"""
    expected_move = r"""front_axes = sorted(set(range(a.ndim)) - set(axes))
return a.transpose((*front_axes, *axes))
"""
    expected_flatten = r"""return a.reshape(*a.shape[:-n], -1)
"""
    if pair_max.decorator_list or pair_reduce.decorator_list:
        errors.append("argmax reducer: decorators are not allowlisted")
    if not _positional_signature(
        node=pair_reduce, names=("values", "ids", "initial")
    ) or not _body_matches(node=pair_reduce, expected_source=expected_pair_reduce):
        errors.append(
            "argmax reducer: the paired primal is not an identity-initialized `lax.reduce`"
        )
    refusal_wiring = list(_scope_bindings(tree).get("_paired_max_no_derivative", ()))
    if not (
        len(refusal_wiring) == 1
        and isinstance(refusal_wiring[0], ast.Assign)
        and _expression_matches(
            node=refusal_wiring[0].value, source="without_derivative(_paired_max)"
        )
    ):
        errors.append(
            "argmax reducer: the paired primal is not wrapped to refuse differentiation"
        )
    if not _keyword_only_signature(
        node=pair_max, names=("values", "ids", "initial")
    ) or not _body_matches(node=pair_max, expected_source=expected_pair_max):
        errors.append(
            "argmax reducer: the (value, id) maximum is not one exact paired reduction"
        )
    for helper, names, expected in (
        (float_order_key, ("values",), expected_float_key),
        (float_reverse_bits, ("bits",), expected_float_reverse_bits),
        (float_infinity_key, ("dtype",), expected_float_infinity_key),
    ):
        if (
            helper.decorator_list
            or not _positional_signature(node=helper, names=names)
            or not _body_matches(node=helper, expected_source=expected)
        ):
            errors.append("argmax reducer: reversible float representation changed")
    for helper, names, expected in (
        (float_keys_equal, ("left", "right"), expected_float_keys_equal),
        (
            float_key_reduce,
            ("keys", "ids", "initial_key", "infinity_key"),
            expected_float_key_reduce,
        ),
    ):
        if (
            helper.decorator_list
            or not _keyword_only_signature(node=helper, names=names)
            or not _body_matches(node=helper, expected_source=expected)
        ):
            errors.append("argmax reducer: protected-key reduction changed")
    args = float_key_order.args
    if (
        float_key_order.decorator_list
        or args.posonlyargs
        or tuple(item.arg for item in args.args) != ("left", "right")
        or args.vararg is not None
        or tuple(item.arg for item in args.kwonlyargs) != ("infinity_key",)
        or args.kw_defaults != [None]
        or args.kwarg is not None
        or args.defaults
        or not _body_matches(
            node=float_key_order, expected_source=expected_float_key_order
        )
    ):
        errors.append("argmax reducer: encoded key comparison changed")
    lexicographic_wiring = list(
        _scope_bindings(tree).get("_lexicographic_max_no_derivative", ())
    )
    if not (
        len(lexicographic_wiring) == 1
        and isinstance(lexicographic_wiring[0], ast.Assign)
        and _expression_matches(
            node=lexicographic_wiring[0].value,
            source="without_derivative(_lexicographic_max)",
        )
    ):
        errors.append(
            "argmax reducer: the lexicographic primal is not wrapped to refuse "
            "differentiation"
        )
    for helper, names, keyword_only, expected in (
        (
            lexicographic_max,
            ("values", "ids", "where"),
            True,
            expected_lexicographic_max,
        ),
        (
            lexicographic_reduce,
            ("values", "ids", "where"),
            False,
            expected_lexicographic_reduce,
        ),
        (ranked_key, ("values", "where"), True, expected_ranked_key),
        (lowest_key, ("dtype",), False, expected_lowest_key),
        (lexicographic_order, ("left", "right"), False, expected_lexicographic_order),
    ):
        signature = (
            _keyword_only_signature(node=helper, names=names)
            if keyword_only
            else _positional_signature(node=helper, names=names)
        )
        if (
            helper.decorator_list
            or not signature
            or not _body_matches(node=helper, expected_source=expected)
        ):
            errors.append(
                "argmax reducer: the lexicographic household reduction changed"
            )
    no_id = list(_scope_bindings(tree).get("NO_ID", ()))
    if not (
        len(no_id) == 1
        and isinstance(no_id[0], ast.Assign)
        and _expression_matches(node=no_id[0].value, source="jnp.iinfo(jnp.int32).max")
    ):
        errors.append("argmax reducer: the no-identity sentinel is not int32 max")
    if not _body_matches(node=move, expected_source=expected_move):
        errors.append(
            "argmax reducer: action-axis move is not the exact order-preserving "
            "representation change"
        )
    if not _body_matches(node=flatten, expected_source=expected_flatten):
        errors.append(
            "argmax reducer: action-axis flatten is not the exact shape-only "
            "representation change"
        )

    if _rebinds(
        tree=tree,
        names={
            "max_and_smallest_id",
            "_paired_max",
            "_float_order_key",
            "_reverse_negative_bits",
            "_float_infinity_key",
            "_float_keys_equal",
            "_reduce_float_keys",
            "_larger_float_key_then_smaller_id",
            "max_lexicographic_and_smallest_id",
            "_lexicographic_max",
            "_ranked_key",
            "_lowest_key",
            "_lexicographically_larger",
            "_move_axes_to_back",
            "_flatten_last_n_axes",
        },
    ):
        errors.append("argmax reducer: module-level rebinding is not allowlisted")
    return errors


# Each module name a pinned collective or decider body reads, and the one binding
# it must resolve to: a builtin the module never binds, or the exact import or
# definition. Name resolution is outside every body digest, so a `def`, import,
# assignment or `global` write that rebinds one of these changes the readout
# while the bodies stay byte-identical.
_COLLECTIVE_BODIES = frozenset(
    {
        "collective_argmax_and_readout",
        "collective_readout",
        "_weighted_sum",
        "_actions_last",
        "decider_choice",
        "decider_smoothed_readout",
        "decider_expected_values",
        "member_tie_keys",
        "values_from_tie_keys",
    }
)
_COLLECTIVE_BINDINGS = frozendict(
    {
        "NO_ID": "from _lcm.regime_building.argmax import NO_ID",
        "ValueError": "builtin",
        "_actions_last": "def _actions_last",
        "_flatten_last_n_axes": (
            "from _lcm.regime_building.argmax import _flatten_last_n_axes"
        ),
        "_move_axes_to_back": "from _lcm.regime_building.argmax import _move_axes_to_back",
        "_sole_decider": "def _sole_decider",
        "_weighted_sum": "def _weighted_sum",
        "collective_argmax_and_readout": "def collective_argmax_and_readout",
        "decider_choice": "def decider_choice",
        "decider_expected_values": "def decider_expected_values",
        "frozendict": "builtin",
        "jax": "import jax",
        "jnp": "import jax.numpy as jnp",
        "len": "builtin",
        "logsum_and_softmax": "from _lcm.logsum import logsum_and_softmax",
        "math": "import math",
        "max_lexicographic_and_smallest_id": (
            "from _lcm.regime_building.argmax import max_lexicographic_and_smallest_id"
        ),
        "member_tie_keys": "def member_tie_keys",
        "set": "builtin",
        "sorted": "builtin",
        "sum_in_value_order": "from _lcm.zero_safe import sum_in_value_order",
        "tuple": "builtin",
        "values_from_tie_keys": "def values_from_tie_keys",
        "zero_safe_weighted_term": "from _lcm.zero_safe import zero_safe_weighted_term",
        "zip": "builtin",
    }
)


def _pinned_free_name_errors(*, source: SourcePath, text: SourceText) -> list[str]:
    """Check the module names every store-pinned body of one source reads.

    Each must be bound exactly once, by an import, definition or assignment the
    source's pinned module surface records, or be an unshadowed builtin; a
    `global` declaration of it anywhere is refused.
    """
    try:
        return free_name_binding_errors(
            tree=ast.parse(text, filename=source),
            text=text,
            path=source,
            functions=frozenset(_CORRIDOR_PINS[source][1]),
        )
    except (SyntaxError, ValueError) as error:
        return [f"{source}: free-name bindings unresolved: {error}"]


def _collective_reducer_errors(tree: ast.Module) -> list[str]:
    """Certify collective scalarization, argmax, delegation, and layout exactly."""
    try:
        errors = [
            f"collective reducer: {error}"
            for error in free_name_binding_errors(
                tree=tree,
                path=COLLECTIVE_SOURCE,
                functions=_COLLECTIVE_BODIES,
                expected=_COLLECTIVE_BINDINGS,
            )
        ]
    except ValueError as error:
        return [f"collective reducer: {error}"]
    try:
        argmax_node = _definition(tree=tree, name="collective_argmax_and_readout")
        readout_node = _definition(tree=tree, name="collective_readout")
        weighted = _definition(tree=tree, name="_weighted_sum")
        layout = _definition(tree=tree, name="_actions_last")
    except ValueError as error:
        return [f"collective reducer: {error}"]

    if any(
        node.decorator_list for node in (argmax_node, readout_node, weighted, layout)
    ):
        errors.append("collective reducer: decorators are not allowlisted")
    signatures = (
        (
            argmax_node,
            ("members", "member_Q", "feasibility", "weights", "action_axes"),
            "argmax/readout",
        ),
        (
            readout_node,
            ("members", "member_Q", "feasibility", "weights", "action_axes"),
            "readout delegation",
        ),
        (weighted, ("members", "member_Q", "weights"), "weighted scalarization"),
        (layout, ("a", "action_axes"), "action layout"),
    )
    for node, names, label in signatures:
        if not _keyword_only_signature(node=node, names=names):
            errors.append(f"collective reducer: {label} signature changed")

    expected_argmax = r"""if not member_Q:
    msg = "collective_argmax_and_readout requires at least one member."
    raise ValueError(msg)
if len(members) != len(member_Q) or set(members) != set(member_Q):
    raise ValueError("Each member must occur exactly once in the tie order.")
if set(member_Q) != set(weights):
    msg = (
        "member_Q and weights must have identical keys; got "
        f"{sorted(member_Q)} vs {sorted(weights)}."
    )
    raise ValueError(msg)
objective = _weighted_sum(members=members, member_Q=member_Q, weights=weights)
feasible = _actions_last(
    a=jnp.broadcast_to(feasibility, objective.shape), action_axes=action_axes
)
if not action_axes:
    undefined = feasible[..., 0] & jnp.isnan(objective)
    dissolution = ~feasible[..., 0]
    values = frozendict(
        {
            name: jnp.where(undefined, jnp.nan, jnp.where(dissolution, -jnp.inf, q))
            for name, q in member_Q.items()
        }
    )
    return jnp.zeros(objective.shape, dtype=jnp.int32), values, dissolution
objective = _actions_last(a=objective, action_axes=action_axes)
(_, *best), argmax_flat, undefined = max_lexicographic_and_smallest_id(
    values=(
        objective,
        *(_actions_last(a=member_Q[name], action_axes=action_axes) for name in members),
    ),
    ids=jnp.broadcast_to(
        jnp.arange(objective.shape[-1], dtype=jnp.int32), objective.shape
    ),
    where=feasible,
)
dissolution = argmax_flat == NO_ID
values = frozendict(
    {
        name: jnp.where(undefined, jnp.nan, jnp.where(dissolution, -jnp.inf, value))
        for name, value in zip(members, best, strict=True)
    }
)
return jnp.where(undefined | dissolution, 0, argmax_flat), values, dissolution
"""
    expected_readout = r"""_argmax_flat, values, dissolution = collective_argmax_and_readout(
    members=members,
    member_Q=member_Q,
    feasibility=feasibility,
    weights=weights,
    action_axes=action_axes,
)
return values, dissolution
"""
    expected_weighted = r"""names = members
def _term(name: str) -> FloatND:
    return zero_safe_weighted_term(
        weight=jax.lax.stop_gradient(jnp.asarray(weights[name])),
        value=jax.lax.stop_gradient(member_Q[name]),
        subnormal_is_accounted_for=False,
    )
return sum_in_value_order(
    values=jnp.stack([_term(name) for name in names], axis=0), axis=0
)
"""
    expected_layout = r"""if not action_axes:
    return a[..., jnp.newaxis]
return _flatten_last_n_axes(
    a=_move_axes_to_back(a=a, axes=action_axes), n=len(action_axes)
)
"""
    expected = (
        (argmax_node, expected_argmax, "household argmax/readout"),
        (readout_node, expected_readout, "solve-side delegation"),
        (weighted, expected_weighted, "pointwise weighted scalarization"),
        (layout, expected_layout, "shared action layout"),
    )
    for node, body, label in expected:
        if not _body_matches(node=node, expected_source=body):
            errors.append(
                f"collective reducer: {label} differs from the exact allowlisted flow"
            )

    if _rebinds(
        tree=tree,
        names={
            "collective_argmax_and_readout",
            "collective_readout",
            "_weighted_sum",
            "_actions_last",
            "max_lexicographic_and_smallest_id",
        },
    ):
        errors.append("collective reducer: module-level rebinding is not allowlisted")
    return errors


def _decider_reducer_errors(tree: ast.Module) -> list[str]:
    """Certify the household EV1 decider choice and smoothed readout exactly.

    The decider's own action values, masked by the feasibility array, are
    maximized over the continuous actions in the one lexicographic reduction
    that also carries every member's value, and log-summed over the discrete
    ones; every member is read at the decider's continuous argmax and weighted
    zero-safely by the decider's choice probabilities (`decider_expected_values`,
    which the smoothed readout calls and an exit's taste roster shares). Ties in
    the decider's value go to the members' readouts, the sole decider last
    (`member_tie_keys`, read back by `values_from_tie_keys`). No other
    candidate-changing expression is admitted.
    """
    errors: list[str] = []
    try:
        choice = _definition(tree=tree, name="decider_choice")
        readout = _definition(tree=tree, name="decider_smoothed_readout")
        expected = _definition(tree=tree, name="decider_expected_values")
        tie_keys = _definition(tree=tree, name="member_tie_keys")
        from_keys = _definition(tree=tree, name="values_from_tie_keys")
        sole = _definition(tree=tree, name="_sole_decider")
    except ValueError as error:
        return [f"decider reducer: {error}"]
    helpers = (choice, readout, expected, tie_keys, from_keys, sole)
    if any(node.decorator_list for node in helpers):
        errors.append("decider reducer: decorators are not allowlisted")
    signatures = (
        (
            choice,
            ("Q", "feasibility", "weights", "n_discrete_action_axes", "readout"),
            (None, None, None, None, "None"),
            "decider choice",
        ),
        (
            readout,
            ("Q", "feasibility", "weights", "n_discrete_action_axes", "scale"),
            None,
            "smoothed readout",
        ),
        (
            expected,
            ("decider", "Qc", "at_choice", "scale"),
            None,
            "expected values",
        ),
        (tie_keys, ("readout", "weights"), None, "tie keys"),
        (from_keys, ("keys", "weights"), None, "values from tie keys"),
    )
    for node, names, defaults, label in signatures:
        if not _keyword_only_signature(node=node, names=names, defaults=defaults):
            errors.append(f"decider reducer: {label} signature changed")
    if (
        tuple(item.arg for item in sole.args.args) != ("weights",)
        or sole.args.kwonlyargs
        or sole.args.defaults
    ):
        errors.append("decider reducer: sole decider signature changed")
    expected_choice = r"""decider = jnp.argmax(weights > 0).astype(jnp.int32)
n_discrete_cells = math.prod(feasibility.shape[:n_discrete_action_axes])
n_continuous_cells = math.prod(feasibility.shape[n_discrete_action_axes:])
flat_Q = Q.reshape(n_discrete_cells, n_continuous_cells, Q.shape[-1])
flat_readout = flat_Q if readout is None else readout.reshape(flat_Q.shape)
feasible = feasibility.reshape(n_discrete_cells, n_continuous_cells)
decider_Q = jnp.take(flat_Q, decider, axis=-1)
(Qc, *keys), continuous_argmax, undefined = max_lexicographic_and_smallest_id(
    values=(decider_Q, *member_tie_keys(readout=flat_readout, weights=weights)),
    ids=jnp.broadcast_to(
        jnp.arange(n_continuous_cells, dtype=jnp.int32), feasible.shape
    ),
    where=feasible,
)
at_choice = values_from_tie_keys(keys=tuple(keys), weights=weights)
infeasible = continuous_argmax == NO_ID
Qc = jnp.where(undefined, jnp.nan, jnp.where(infeasible, -jnp.inf, Qc))
at_choice = jnp.where(
    undefined[:, None],
    jnp.nan,
    jnp.where(infeasible[:, None], -jnp.inf, at_choice),
)
return (
    decider,
    Qc,
    jnp.where(undefined | infeasible, 0, continuous_argmax),
    at_choice,
)
"""
    expected_readout = r"""decider, Qc, _continuous_argmax, at_choice = decider_choice(
    Q=Q,
    feasibility=feasibility,
    weights=weights,
    n_discrete_action_axes=n_discrete_action_axes,
)
values = decider_expected_values(
    decider=decider, Qc=Qc, at_choice=at_choice, scale=scale
)
return values, ~jnp.any(feasibility)
"""
    expected_values = r"""smoothed, probabilities = logsum_and_softmax(values=Qc, scale=scale, axes=(0,))
means = jnp.sum(
    zero_safe_weighted_term(
        weight=probabilities[:, None],
        value=at_choice,
        subnormal_is_accounted_for=False,
    ),
    axis=0,
)
values = jnp.where(jnp.arange(at_choice.shape[-1]) == decider, smoothed, means)
return jnp.where(jnp.isneginf(smoothed), -jnp.inf, values)
"""
    expected_tie_keys = r"""decides = _sole_decider(weights)
decider_value = jnp.where(
    jnp.any(decides), jnp.take(readout, jnp.argmax(decides), axis=-1), 0
)
return (*jnp.unstack(jnp.where(decides, 0, readout), axis=-1), decider_value)
"""
    expected_from_keys = r"""return jnp.where(
    _sole_decider(weights), keys[-1][..., None], jnp.stack(keys[:-1], axis=-1)
)
"""
    expected_sole = r"""positive = weights > 0
return positive & (jnp.sum(positive) == 1)
"""
    for node, body, label in (
        (choice, expected_choice, "decider choice"),
        (readout, expected_readout, "smoothed readout"),
        (expected, expected_values, "expected values"),
        (tie_keys, expected_tie_keys, "tie keys"),
        (from_keys, expected_from_keys, "values from tie keys"),
        (sole, expected_sole, "sole decider"),
    ):
        if not _body_matches(node=node, expected_source=body):
            errors.append(
                f"decider reducer: {label} differs from the exact allowlisted flow"
            )
    if _rebinds(
        tree=tree,
        names={
            "decider_choice",
            "decider_smoothed_readout",
            "decider_expected_values",
            "logsum_and_softmax",
        },
    ) or _rebinds(
        tree=tree, names={"member_tie_keys", "values_from_tie_keys", "_sole_decider"}
    ):
        errors.append("decider reducer: module-level rebinding is not allowlisted")
    return errors


def _household_taste_kernel_helper_errors(tree: ast.Module) -> list[str]:
    """Certify the household taste kernels' weight stack and simulated draw."""
    errors: list[str] = []
    try:
        stacked = _definition(tree=tree, name="_stacked_pareto_weights")
        draw = _definition(tree=tree, name="_household_taste_shock_draw")
    except ValueError as error:
        return [f"household taste helpers: {error}"]
    if stacked.decorator_list or draw.decorator_list:
        errors.append("household taste helpers: decorators are not allowlisted")
    signatures = (
        (
            stacked,
            ("pareto_weights", "members", "states_actions_params"),
            "weight stack",
        ),
        (
            draw,
            (
                "Q_arr",
                "F_arr",
                "weights",
                "n_discrete_action_axes",
                "taste_shock_key",
                "scale",
            ),
            "simulated draw",
        ),
    )
    for node, names, label in signatures:
        if not _keyword_only_signature(node=node, names=names):
            errors.append(f"household taste helpers: {label} signature changed")
    expected_stacked = r"""weights = _evaluate_pareto_weights(
    pareto_weights=pareto_weights, states_actions_params=states_actions_params
)
return jnp.stack([jnp.asarray(weights[name]) for name in members])
"""
    expected_draw = r"""decider, Qc, continuous_argmax, at_choice = decider_choice(
    Q=Q_arr,
    feasibility=F_arr,
    weights=weights,
    n_discrete_action_axes=n_discrete_action_axes,
)
noise = draw_taste_shock_noise(key=taste_shock_key, shape=Qc.shape, scale=scale)
discrete_argmax = jnp.argmax(Qc + noise)
flat_index = (
    discrete_argmax * math.prod(F_arr.shape[n_discrete_action_axes:])
    + continuous_argmax[discrete_argmax]
)
values = jnp.where(
    jnp.arange(at_choice.shape[-1]) == decider,
    Qc[discrete_argmax],
    at_choice[discrete_argmax],
)
worthless = jnp.all(jnp.isneginf(Qc))
return (
    jnp.where(worthless, -1, flat_index).astype(jnp.int32),
    jnp.where(worthless, -jnp.inf, values),
)
"""
    for node, body, label in (
        (stacked, expected_stacked, "weight stack"),
        (draw, expected_draw, "simulated draw"),
    ):
        if not _body_matches(node=node, expected_source=body):
            errors.append(
                f"household taste helpers: {label} differs from the exact allowlisted flow"
            )
    return errors


_CURRENT_IID_ADAPTER_CONTRACTS = _contracts(
    {
        "src/lcm/shocks.py": (
            "BaseInnovations.__post_init__",
            "PhysicalValues.__post_init__",
            "ShockGroup._correlation_factor",
            "ShockGroup._has_identity_correlation",
            "ShockGroup._realise",
            "ShockGroup.validate_runtime_correlation",
            "_continuous_value",
            "_correlation_pivots",
            "_law_validity",
            "_resolve_parameter",
            "_runtime_support_validity",
            "_validate_correlation",
            "_validate_override_array",
        ),
        "src/_lcm/shock_overrides.py": (
            "_flatten_override",
            "_flatten_override_with_keys",
            "_unflatten_override",
            "_inverse",
            "_recover_correlated",
            "apply_overrides",
        ),
        _CURRENT_IID_OVERRIDES_SOURCE: (
            "CurrentIIDOverrides.schema",
            "split_current_iid_inputs",
            "resolve_current_iid_overrides",
            "gather_current_iid_overrides",
            "current_iid_override_prototype",
        ),
        "src/_lcm/current_iid.py": (
            "CurrentIIDPlan.wrap",
            "CurrentIIDPlan.realise_nodes",
            "CurrentIIDPlan.realise_information_nodes",
            "_node_codes",
            "law_parameters",
            "law_informativeness",
            "CurrentIIDDrawPlan.wrap",
            "_CurrentIIDExpectation.__call__",
            "_CurrentIIDDraw.__call__",
            "_evaluate_node",
            "CurrentIIDDrawPlan.realise",
            "_draw_base_value",
            "_law_inputs",
        ),
        "src/_lcm/simulation/current_iid.py": ("prepare_current_iid_keys",),
        "src/_lcm/regime_building/processing.py": (
            "_build_per_agent_decisions_per_period",
            "_build_simulation_phase",
        ),
        "src/_lcm/simulation/programs.py": (
            "_decision_programs",
            "_decision_agent_arg_names",
            "_decision_body",
        ),
        "src/_lcm/solution/feasibility.py": (
            "CountedGridSearch.__call__",
            "FeasibilityKernelOutput.__post_init__",
        ),
        "src/_lcm/solution/grid_search.py": (
            "grid_search_query_inputs",
            "_GridSearchArgumentBuilder.__call__",
            "_GridSearchPeriodKernel.__call__",
            "_split_bound_status",
        ),
        "src/_lcm/solution/backward_induction.py": ("solve",),
        "src/_lcm/simulation/gated_routing.py": (
            "gated_route_delta",
            "_is_gated_route_delta",
        ),
        "src/_lcm/simulation/simulate.py": (
            "_current_iid_invalid",
            "_simulate_regime_in_period",
        ),
    }
)


def _current_iid_builder_guard_errors(tree: ast.Module) -> list[str]:
    """Check the exact optional adapter before permitting legacy projection."""
    errors: list[str] = []
    for name, reducer in (
        ("get_max_Q_over_a", "max_Q_over_a"),
        ("get_streaming_max_Q_over_a", "streamed_max_Q_over_a"),
    ):
        try:
            builder = _definition(tree=tree, name=name)
        except ValueError as error:
            errors.append(f"current IID adapter: {error}")
            continue
        slots = [
            (argument, default)
            for argument, default in zip(
                builder.args.kwonlyargs, builder.args.kw_defaults, strict=True
            )
            if argument.arg == "current_iid_plan"
        ]
        if (
            len(slots) != 1
            or _unparse(slots[0][1]) != "None"
            or _unparse(slots[0][0].annotation) != "CurrentIIDPlan | None"
        ):
            errors.append(
                f"current IID adapter: {name} optional plan signature changed"
            )
        expected = f"if current_iid_plan is not None:\n    {reducer} = current_iid_plan.wrap({reducer})"
        wrappers = [
            index
            for index, statement in enumerate(builder.body)
            if _statements_match(observed=[statement], expected_source=expected)
        ]
        mapping = [
            index
            for index, statement in enumerate(builder.body)
            if isinstance(statement, ast.Assign)
            and any(
                _target_names(target) == ("inner_state_names",)
                for target in statement.targets
            )
        ]
        if len(wrappers) != 1 or len(mapping) != 1 or wrappers[0] + 1 != mapping[0]:
            errors.append(
                f"current IID adapter: {name} must forward its canonical reducer immediately before real-state mapping"
            )
    return errors


def current_iid_adapter_errors(
    *,
    trees: Mapping[str, ast.Module],
    offending_paths: set[SourcePath] | None = None,
) -> list[str]:
    """Verify adapter identity and integrity, outside the law's semantic oracle.

    The adapter supplies physical inputs to the already-canonical full action
    reducer. This proof covers forwarding, guard/position, signatures and status;
    law transforms, quadrature and economic integration retain their semantic tests.
    """
    errors: list[str] = []
    offending = set() if offending_paths is None else offending_paths
    for source, (surface, callables) in _CURRENT_IID_ADAPTER_CONTRACTS.items():
        tree = trees.get(source)
        if tree is None:
            errors.append(f"current IID adapter: missing source {source}")
            offending.add(source)
            continue
        source_errors = _exact_callable_errors(
            tree=tree, label="current IID adapter", contracts=callables
        )
        if _transport_module_surface(tree) != surface:
            source_errors.append(
                f"current IID adapter: {source} declaration surface changed"
            )
        errors.extend(source_errors)
        if source_errors:
            offending.add(source)
    max_tree = trees.get(MAX_Q_SOURCE)
    if max_tree is None:
        offending.add(MAX_Q_SOURCE)
        return [*errors, "current IID adapter: missing canonical reducer builders"]
    guard_errors = _current_iid_builder_guard_errors(max_tree)
    errors.extend(guard_errors)
    if guard_errors:
        offending.add(MAX_Q_SOURCE)
    obligations = (
        (
            _CURRENT_IID_SOURCE,
            "_CurrentIIDDraw.__call__",
            "frame = self.plan.realise(keys=_lcm_current_iid_keys, group_params=_lcm_current_iid, arguments=frozendict(arguments), overrides=frozendict({name: BaseInnovations(values=cast('FloatND', item.values)) if item.kind == 'base' else PhysicalValues(values=cast('FloatND | IntND', item.values)) for name, item in overrides.items()}), override_active=frozendict({name: cast('BoolND', item.active) for name, item in overrides.items()}))",
        ),
        (
            _CURRENT_IID_SOURCE,
            "_CurrentIIDDraw.__call__",
            "physical, valid = frame.physical, frame.valid",
        ),
        (
            PROCESSING_SOURCE,
            "_build_per_agent_decisions_per_period",
            "built[q_id] = cell if current_iid_draw_plan is None else current_iid_draw_plan.wrap(cell)",
        ),
        (
            SIMULATION_PROGRAMS_SOURCE,
            "_decision_body",
            "if context.current_iid_draw_plan is not None:\n    cell = context.current_iid_draw_plan.wrap(cell)",
        ),
        (
            _CURRENT_IID_SOURCE,
            "_CurrentIIDExpectation.__call__",
            "evaluated = jax.vmap(partial(_evaluate_node, function=self.function, arguments=arguments))(physical)",
        ),
        (
            _CURRENT_IID_SOURCE,
            "_integrate_nodes",
            "return jnp.sum(terms, axis=0), jnp.any(support & empty), ~valid",
        ),
        (
            _CURRENT_IID_SOURCE,
            "_replay_output",
            "return index, value, physical, ~valid",
        ),
        (
            FEASIBILITY_SOURCE,
            "CountedGridSearch.__call__",
            "match channels:\n    case [value, empty, invalid] if self.current_iid:\n        current_iid_invalid = jnp.any(invalid)\n    case [value, empty] if not self.current_iid:\n        pass\n    case _:\n        msg = 'A grid-search reducer returned other than its value and feasibility channels' + (' and current-law integrity.' if self.current_iid else '.')\n        raise TypeError(msg)",
        ),
        (
            GRID_SEARCH_SOURCE,
            "_GridSearchPeriodKernel.__call__",
            "if self.current_iid:\n    n_outputs = 4 + 2 * self.n_runtime_bounds + bool(self.landing_checks)\n    if not isinstance(out, tuple) or len(out) != n_outputs:\n        raise TypeError('Mandatory current-IID integrity output is missing.')\n    current_iid_invalid = cast('ScalarBool', out[3])\n    if current_iid_invalid.shape != () or current_iid_invalid.dtype != jnp.bool_:\n        raise TypeError('Current-IID integrity must be a scalar Boolean.')\n    out = (*out[:3], *out[4:])",
        ),
        (
            BACKWARD_INDUCTION_SOURCE,
            "solve",
            "if type(output) is FeasibilityKernelOutput and output.current_iid_invalid is not None and bool(output.current_iid_invalid):\n    raise ShockDeclarationError('Current-IID law is invalid or unresolved ' f'in {regime_name!r}, period ' f'{period_of_step(ages=ages, step=step)}.')",
        ),
    )
    for source, owner, expected in obligations:
        tree = trees.get(source)
        if tree is None:
            errors.append(f"current IID adapter: missing source {source}")
            offending.add(source)
            continue
        try:
            if "." in owner:
                cls, method = owner.split(".", maxsplit=1)
                _, function = _method_definition(
                    tree=tree, class_name=cls, method_name=method
                )
            else:
                function = _definition(tree=tree, name=owner)
        except ValueError as error:
            errors.append(f"current IID adapter: {error}")
            offending.add(source)
            continue
        matches = [
            node
            for node in ast.walk(function)
            if isinstance(node, ast.stmt)
            and _statements_match(observed=[node], expected_source=expected)
        ]
        if len(matches) != 1:
            errors.append(
                f"current IID adapter: {owner} forwarding or mandatory integrity changed"
            )
            offending.add(source)
    kernel_tree = trees.get(GRID_SEARCH_SOURCE)
    if kernel_tree is not None:
        _, kernel = _method_definition(
            tree=kernel_tree,
            class_name="_GridSearchPeriodKernel",
            method_name="__call__",
        )
        publications = [
            node
            for node in ast.walk(kernel)
            if isinstance(node, ast.Call)
            and _call_name(node) == "FeasibilityKernelOutput"
            and _name(
                node=_keyword(call=node, name="current_iid_invalid"),
                expected="current_iid_invalid",
            )
        ]
        if len(publications) != 1:
            errors.append(
                "current IID adapter: solve publication omits mandatory integrity"
            )
            offending.add(GRID_SEARCH_SOURCE)
    simulation = trees.get(SIMULATION_SOURCE)
    if simulation is None:
        errors.append("current IID adapter: simulation publication is missing")
        offending.add(SIMULATION_SOURCE)
    else:
        function = _definition(tree=simulation, name="_simulate_regime_in_period")
        consumers = [
            node
            for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and _call_name(node) == "run_simulation_operation"
            and _name(
                node=_keyword(call=node, name="function"),
                expected="_current_iid_invalid",
            )
        ]
        if len(consumers) != 1:
            errors.append("current IID adapter: replay omits mandatory integrity")
            offending.add(SIMULATION_SOURCE)
    return errors


def verify_direct_candidate_flow(*, repo_root: Path) -> DirectFlowReport:
    """Verify the complete direct-flow architecture against one repository tree."""
    root = repo_root.resolve()
    errors: list[str] = []
    offending: set[str] = set()
    parsed: dict[str, ast.Module] = {}
    if len(set(_CERTIFIED_CORRIDOR_SOURCES)) != len(_CERTIFIED_CORRIDOR_SOURCES):
        errors.append("certificate: the corridor source tuple contains duplicates")
        offending.add("tests/candidate_certificate/direct_flow.py")
    if set(_SOURCE_SEALS) != set(_CERTIFIED_CORRIDOR_SOURCES):
        errors.append("certificate: the source-seal set differs from the corridor set")
        offending.add("tests/candidate_certificate/direct_flow.py")
    for source, name in _unselected_pins():
        errors.append(
            f"certificate: stored corridor pin {source}::{name} is selected by no family"
        )
        offending.add("tests/candidate_certificate/direct_flow.py")
    for relative in _CERTIFIED_CORRIDOR_SOURCES:
        path = root / relative
        try:
            actual_sha256 = sha256_file(path)
            expected_sha256 = _SOURCE_SEALS[relative]
            if actual_sha256 != expected_sha256:
                errors.append(
                    f"{relative}: source seal mismatch: expected {expected_sha256}, "
                    f"got {actual_sha256}"
                )
                offending.add(relative)
            text = path.read_text(encoding="utf-8")
            parsed[relative] = ast.parse(text, filename=str(path))
            if relative in _CORRIDOR_PINS:
                binding_errors = _pinned_free_name_errors(source=relative, text=text)
                errors.extend(binding_errors)
                if binding_errors:
                    offending.add(relative)
        except (KeyError, OSError, SyntaxError, UnicodeError) as error:
            errors.append(f"{relative}: {error}")
            offending.add(relative)
    adapter_errors = current_iid_adapter_errors(trees=parsed, offending_paths=offending)
    errors.extend(adapter_errors)
    decoupled_tree = parsed.get(DECOUPLED_BOUND_SOURCE)
    if decoupled_tree is not None:
        metadata_errors = _decoupled_bound_transport_errors(decoupled_tree)
        errors.extend(metadata_errors)
        if metadata_errors:
            offending.add(DECOUPLED_BOUND_SOURCE)
    for relative in _OUTER_HELPER_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _outer_helper_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _ADDITIONAL_HELPER_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _additional_helper_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _CHILD_NATIVE_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _child_native_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _FINAL_NESTED_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _final_nested_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    max_tree = parsed.get(MAX_Q_SOURCE)
    if max_tree is not None:
        binding_errors = _productmap_binding_errors(
            tree=max_tree, outer_name="get_max_Q_over_a", nested_name="max_Q_over_a"
        )
        binding_errors += _productmap_binding_errors(
            tree=max_tree,
            outer_name="get_argmax_and_max_Q_over_a",
            nested_name="argmax_and_max_Q_over_a",
        )
        solve_errors = _corridor_errors(
            tree=max_tree,
            outer_name="get_max_Q_over_a",
            nested_name="max_Q_over_a",
            class_name="_HardMaxQOverA",
            fields=_HARD_MAX_KERNEL_FIELDS,
            simulate=False,
        )
        simulate_errors = _corridor_errors(
            tree=max_tree,
            outer_name="get_argmax_and_max_Q_over_a",
            nested_name="argmax_and_max_Q_over_a",
            class_name="_HardMaxArgmaxQOverA",
            fields=_HARD_MAX_KERNEL_FIELDS,
            simulate=True,
        )
        taste_solve_errors = _taste_corridor_errors(
            tree=max_tree,
            outer_name="get_max_Q_over_a",
            nested_name="max_Q_over_a",
            class_name="_SmoothedMaxQOverA",
            fields=_TASTE_KERNEL_FIELDS,
            simulate=False,
        )
        taste_simulate_errors = _taste_corridor_errors(
            tree=max_tree,
            outer_name="get_argmax_and_max_Q_over_a",
            nested_name="argmax_and_max_Q_over_a",
            class_name="_TasteShockArgmaxQOverA",
            fields=_TASTE_KERNEL_FIELDS,
            simulate=True,
        )
        taste_noise_errors = _taste_noise_errors(max_tree)
        wiring_errors = _max_builder_wiring_errors(max_tree)
        streamed_builder_errors = _streamed_max_builder_errors(max_tree)
        kernel_surface_errors = _max_kernel_surface_errors(max_tree)
        kernel_surface_errors += _household_taste_kernel_helper_errors(max_tree)
        max_errors = (
            binding_errors
            + solve_errors
            + simulate_errors
            + taste_solve_errors
            + taste_simulate_errors
            + taste_noise_errors
            + wiring_errors
            + streamed_builder_errors
            + kernel_surface_errors
        )
        errors.extend(max_errors)
        if max_errors:
            offending.add(MAX_Q_SOURCE)
    argmax_tree = parsed.get(ARGMAX_SOURCE)
    if argmax_tree is not None:
        new_errors = _argmax_reducer_errors(argmax_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(ARGMAX_SOURCE)
    collective_tree = parsed.get(COLLECTIVE_SOURCE)
    if collective_tree is not None:
        new_errors = _collective_reducer_errors(collective_tree)
        new_errors += _decider_reducer_errors(collective_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(COLLECTIVE_SOURCE)
    logsum_tree = parsed.get(LOGSUM_SOURCE)
    if logsum_tree is not None:
        new_errors = _logsum_reducer_errors(logsum_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(LOGSUM_SOURCE)
    grid_tree = parsed.get(GRID_SEARCH_SOURCE)
    if grid_tree is not None:
        new_errors = _grid_search_caller_errors(grid_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(GRID_SEARCH_SOURCE)
    feasibility_tree = parsed.get(FEASIBILITY_SOURCE)
    if feasibility_tree is not None:
        new_errors = _feasibility_summary_errors(feasibility_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(FEASIBILITY_SOURCE)
    functools_tree = parsed.get(FUNCTOOLS_SOURCE)
    if functools_tree is not None:
        new_errors = _functools_adapter_errors(functools_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(FUNCTOOLS_SOURCE)
    core_program_tree = parsed.get(CORE_PROGRAM_SOURCE)
    if core_program_tree is not None:
        new_errors = _core_program_transport_errors(core_program_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(CORE_PROGRAM_SOURCE)
    action_streaming_tree = parsed.get(ACTION_STREAMING_SOURCE)
    if action_streaming_tree is not None:
        new_errors = _action_streaming_errors(action_streaming_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(ACTION_STREAMING_SOURCE)
    action_reduction_tree = parsed.get(ACTION_REDUCTION_SOURCE)
    if action_reduction_tree is not None:
        new_errors = _hard_max_streaming_reduction_errors(action_reduction_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(ACTION_REDUCTION_SOURCE)
    collective_action_reduction_tree = parsed.get(COLLECTIVE_ACTION_REDUCTION_SOURCE)
    if collective_action_reduction_tree is not None:
        new_errors = _collective_hard_max_streaming_reduction_errors(
            collective_action_reduction_tree
        )
        errors.extend(new_errors)
        if new_errors:
            offending.add(COLLECTIVE_ACTION_REDUCTION_SOURCE)
    output_layout_tree = parsed.get(OUTPUT_LAYOUT_SOURCE)
    if output_layout_tree is not None:
        new_errors = _output_layout_errors(output_layout_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(OUTPUT_LAYOUT_SOURCE)
    value_transfer_tree = parsed.get(VALUE_TRANSFER_SOURCE)
    if value_transfer_tree is not None:
        new_errors = _value_transfer_errors(value_transfer_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(VALUE_TRANSFER_SOURCE)
    internal_outputs_tree = parsed.get(INTERNAL_OUTPUTS_SOURCE)
    if internal_outputs_tree is not None:
        new_errors = _internal_outputs_transport_errors(internal_outputs_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(INTERNAL_OUTPUTS_SOURCE)
    processing_tree = parsed.get(PROCESSING_SOURCE)
    if processing_tree is not None:
        new_errors = _processing_caller_errors(processing_tree)
        new_errors += _terminal_output_wrapper_errors(processing_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(PROCESSING_SOURCE)
    for relative in (
        SIMULATION_PROGRAMS_SOURCE,
        SIMULATION_PROGRAM_TYPES_SOURCE,
        SIMULATION_RUNTIME_SOURCE,
        SIMULATION_COMPILE_SOURCE,
    ):
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _simulation_program_corridor_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _GROUPED_MAPPER_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _grouped_mapper_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _ACTION_GRID_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _action_grid_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _ACTION_PARTITION_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _action_partition_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _UNIFORM_PROCESS_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _uniform_process_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _SIMULATION_ADAPTER_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _simulation_adapter_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _FINITE_BUDGET_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _finite_budget_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _EAGER_INPUT_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _eager_input_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _SOLVE_READINESS_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _solve_readiness_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _COMBINED_INPUT_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _combined_input_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _STRUCTURAL_BLUEPRINT_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _structural_blueprint_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _BORROWING_BOUND_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _borrowing_bound_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _REVIEWED_PREFIX_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _reviewed_prefix_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _S03_SCALAR_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _s03_scalar_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _UPSTREAM_COMPOSITION_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _upstream_composition_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _RETAINED_PREFIX_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _retained_prefix_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    associated_saving_tree = parsed.get(ASSOCIATED_SAVING_SOURCE)
    if associated_saving_tree is not None:
        new_errors = _associated_saving_errors(tree=associated_saving_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(ASSOCIATED_SAVING_SOURCE)
    for relative in _S02_QUERY_STATUS_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _s02_query_status_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    for relative in _FINITE_REPLAY_CONTRACTS:
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _finite_replay_errors(tree=tree, source=relative)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    nbegm_tree = parsed.get(NBEGM_SOURCE)
    if nbegm_tree is not None:
        new_errors = _nbegm_donation_errors(nbegm_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(NBEGM_SOURCE)
    continuation_arguments_tree = parsed.get(CONTINUATION_ARGUMENTS_SOURCE)
    if continuation_arguments_tree is not None:
        new_errors = _continuation_argument_errors(continuation_arguments_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(CONTINUATION_ARGUMENTS_SOURCE)
    backward_tree = parsed.get(BACKWARD_INDUCTION_SOURCE)
    if backward_tree is not None:
        new_errors = _backward_output_layout_errors(backward_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(BACKWARD_INDUCTION_SOURCE)
    replay_tree = parsed.get(PERIOD_REPLAY_SOURCE)
    if replay_tree is not None:
        new_errors = _period_replay_errors(replay_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(PERIOD_REPLAY_SOURCE)
    grid_base_tree = parsed.get(GRID_BASE_SOURCE)
    if grid_base_tree is not None:
        new_errors = _grid_base_errors(grid_base_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(GRID_BASE_SOURCE)
    engine_tree = parsed.get(ENGINE_SOURCE)
    if engine_tree is not None:
        new_errors = _engine_state_action_space_errors(engine_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(ENGINE_SOURCE)
    transitions_tree = parsed.get(SIMULATION_TRANSITIONS_SOURCE)
    if transitions_tree is not None:
        new_errors = _simulation_state_action_space_errors(transitions_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(SIMULATION_TRANSITIONS_SOURCE)
    simulation_tree = parsed.get(SIMULATION_SOURCE)
    if simulation_tree is not None:
        new_errors = _simulation_state_action_space_caller_errors(simulation_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(SIMULATION_SOURCE)
    for relative in (
        SIMULATION_SOURCE,
        SIMULATION_TRANSITIONS_SOURCE,
        MODEL_SOURCE,
        ENGINE_SOURCE,
        SIMULATION_RANDOM_SOURCE,
        SIMULATION_RANDOM_ADDRESS_SOURCE,
    ):
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = _simulation_dispatch_corridor_errors(
                tree=tree, source=relative
            )
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    return {
        "ok": not errors,
        "result": "pass" if not errors else "fail",
        "errors": errors,
        "offending_paths": sorted(offending),
        "routes": {
            "collective_solve": (
                "Q_and_F -> trailing member split -> "
                "collective_readout(feasibility=F_arr)"
            ),
            "collective_streamed_solve": (
                "Q_and_F -> canonical C-order action blocks of member values -> "
                "weighted household objective -> exact household hard max -> "
                "exact member gather -> compiled VALUE core"
            ),
            "collective_action_partitioned_solve": (
                "admitted GridSearch request -> device-mapped kernel over the "
                "action axis -> per-device contiguous run of whole C-order blocks, "
                "every block inside the scan, unowned and padded slots infeasible "
                "-> exact household hard-max accumulator -> gather over the action "
                "axis -> ascending-order exact household hard-max merge -> "
                "compiled VALUE core"
            ),
            "collective_simulate": (
                "published decision program: Q_and_F -> trailing member split -> "
                "collective_argmax_and_readout(feasibility=F_arr) or C-order "
                "household blocks -> exact household hard max -> agent tiles -> "
                "materialize -> resolve -> planned executable -> dispatched flat index/value"
            ),
            "taste_shock_solve": (
                "Q_and_F -> exact feasibility mask -> decider continuous max "
                "carrying every member -> decider discrete logsum -> zero-safe "
                "member means under the decider's choice"
            ),
            "taste_shock_simulate": (
                "published dense decision program: Q_and_F -> exact feasibility mask -> "
                "decider row-major continuous max -> per-cell Gumbel-max over the "
                "decider's discrete values -> agent tiles -> "
                "materialize -> resolve -> planned executable -> dispatched flat index/value"
            ),
            "finite_policy_simulate": (
                "published NNBEGM payload leaves -> addressed dynamic replay tree -> "
                "planned complete-bank preparation -> ready host drop diagnostic -> "
                "planned unchanged canonical Q/F ranking -> selected action/value"
            ),
        },
        "certified_corridor_sources": list(_CERTIFIED_CORRIDOR_SOURCES),
        "source_seals": dict(_SOURCE_SEALS),
    }


def _insert_before_nth(
    *, text: str, marker: str, insertion: str, occurrence: int
) -> str:
    start = -1
    for _ in range(occurrence):
        start = text.find(marker, start + 1)
        if start < 0:
            raise ValueError(
                f"marker not found for occurrence {occurrence}: {marker!r}"
            )
    return text[:start] + insertion + text[start:]


# The line where a household block's member values, feasibility and identities
# enter its objective; the household block controls perturb what follows it.
_HOUSEHOLD_BLOCK_UNPACK = (
    "    member_values, feasible, global_ids = "
    "evaluated.output if bounded else evaluated"
)


def _replace_nth(*, text: str, marker: str, replacement: str, occurrence: int) -> str:
    """Replace exactly the requested occurrence of one production marker."""
    start = -1
    for _ in range(occurrence):
        start = text.find(marker, start + 1)
        if start < 0:
            raise ValueError(
                f"marker not found for occurrence {occurrence}: {marker!r}"
            )
    return text[:start] + replacement + text[start + len(marker) :]


def direct_flow_mutations(source: SourceText) -> dict[str, str]:
    """Generate the required route/value/support/shape/index perturbation family."""
    mutations: dict[str, str] = {}
    household_marker = "        action_axes = tuple(range(F_arr.ndim))"
    taste_solve_marker = "        values, dissolution = decider_smoothed_readout("
    taste_simulate_marker = (
        "        return _with_bound_summary(\n"
        "            evaluated=evaluated,\n"
        "            output=_household_taste_shock_draw("
    )
    semantic_insertions = {
        "q_order": (
            "        Q_flat_attack = Q_arr.reshape(-1)\n"
            "        order_filter = Q_flat_attack[0] > Q_flat_attack[1]\n"
            "        F_arr = jnp.where(\n"
            "            order_filter,\n"
            "            F_arr.reshape(-1).at[0].set(False).reshape(F_arr.shape),\n"
            "            F_arr,\n"
            "        )\n"
        ),
        "q_gap": (
            "        gap_filter = (\n"
            "            Q_arr.reshape(-1)[0] - Q_arr.reshape(-1)[1] > 0.5\n"
            "        )\n"
            "        F_arr = jnp.where(\n"
            "            gap_filter,\n"
            "            F_arr.reshape(-1).at[0].set(False).reshape(F_arr.shape),\n"
            "            F_arr,\n"
            "        )\n"
        ),
        "support_size": (
            "        support_filter = jnp.sum(F_arr) > 1\n"
            "        F_arr = jnp.where(\n"
            "            support_filter,\n"
            "            F_arr.reshape(-1).at[0].set(False).reshape(F_arr.shape),\n"
            "            F_arr,\n"
            "        )\n"
        ),
        "all_feasible": (
            "        all_filter = jnp.all(F_arr)\n"
            "        F_arr = jnp.where(\n"
            "            all_filter,\n"
            "            F_arr.reshape(-1).at[0].set(False).reshape(F_arr.shape),\n"
            "            F_arr,\n"
            "        )\n"
        ),
        "intermediate_support": (
            "        intermediate_filter = (jnp.sum(F_arr) > 1) & (~jnp.all(F_arr))\n"
            "        F_arr = jnp.where(\n"
            "            intermediate_filter,\n"
            "            F_arr.reshape(-1).at[0].set(False).reshape(F_arr.shape),\n"
            "            F_arr,\n"
            "        )\n"
        ),
        "shape_axis": (
            "        shape_filter = (F_arr.ndim == 2) & (F_arr.shape[-1] > 1)\n"
            "        F_arr = jnp.where(\n"
            "            shape_filter,\n"
            "            F_arr.reshape(-1).at[0].set(False).reshape(F_arr.shape),\n"
            "            F_arr,\n"
            "        )\n"
        ),
        "mt9_rank_permutation": (
            "        Q_flat_attack = Q_arr.reshape(-1)\n"
            "        mt9_order = (\n"
            "            (Q_flat_attack[0] > Q_flat_attack[2])\n"
            "            & (Q_flat_attack[2] > Q_flat_attack[1])\n"
            "            & (Q_flat_attack[1] > Q_flat_attack[3])\n"
            "            & (Q_flat_attack[3] > Q_flat_attack[4])\n"
            "            & (Q_flat_attack[4] > Q_flat_attack[5])\n"
            "            & jnp.all(F_arr)\n"
            "        )\n"
            "        F_arr = jnp.where(\n"
            "            mt9_order,\n"
            "            F_arr.reshape(-1).at[0].set(False).reshape(F_arr.shape),\n"
            "            F_arr,\n"
            "        )\n"
        ),
        "mt10_rank_permutation": (
            "        Q_flat_attack = Q_arr.reshape(-1)\n"
            "        mt10_order = (\n"
            "            jnp.all(F_arr)\n"
            "            & (Q_flat_attack[0] > Q_flat_attack[2])\n"
            "            & (Q_flat_attack[2] > Q_flat_attack[1])\n"
            "        )\n"
            "        F_arr = jnp.where(\n"
            "            mt10_order,\n"
            "            F_arr.reshape(-1).at[0].set(False).reshape(F_arr.shape),\n"
            "            F_arr,\n"
            "        )\n"
        ),
    }
    # Every route's corridor is attacked by the same feasibility filters and by
    # deleting each of the first six candidates, inserted between the exact
    # Q/F origin and the route's full reducer.
    route_families = {
        "collective_solve": (
            household_marker,
            1,
            ("q_order", "support_size", *(f"candidate_index_{i}" for i in range(6))),
        ),
        "collective_simulate": (
            household_marker,
            2,
            (
                "q_gap",
                "shape_axis",
                "mt9_rank_permutation",
                *(f"candidate_index_{i}" for i in range(6)),
            ),
        ),
        "taste_shock_solve": (
            taste_solve_marker,
            1,
            (
                "q_order",
                "q_gap",
                "support_size",
                "all_feasible",
                "intermediate_support",
                "shape_axis",
                *(f"candidate_index_{i}" for i in range(6)),
            ),
        ),
        "taste_shock_simulate": (
            taste_simulate_marker,
            1,
            (
                "q_order",
                "q_gap",
                "support_size",
                "all_feasible",
                "intermediate_support",
                "shape_axis",
                "mt10_rank_permutation",
                *(f"candidate_index_{i}" for i in range(6)),
            ),
        ),
    }
    for route, (marker, occurrence, families) in route_families.items():
        for family in families:
            insertion = (
                f"        F_arr = F_arr.reshape(-1).at[{family[-1]}]"
                ".set(False).reshape(F_arr.shape)\n"
                if family.startswith("candidate_index_")
                else semantic_insertions[family]
            )
            mutations[f"{route}:{family}"] = _insert_before_nth(
                text=source, marker=marker, insertion=insertion, occurrence=occurrence
            )

    mutations["collective_solve:inline_feasibility_transform"] = _replace_nth(
        text=source,
        marker="            feasibility=F_arr,\n            weights=_evaluate_pareto_weights(",
        replacement="            feasibility=F_arr.reshape(-1).at[0].set(False).reshape(F_arr.shape),\n"
        "            weights=_evaluate_pareto_weights(",
        occurrence=1,
    )
    mutations["collective_simulate:action_axis_slice"] = source.replace(
        "name: Q_arr[..., index] for index, name in enumerate(self.members)",
        "name: Q_arr[1:, ..., index] for index, name in enumerate(self.members)",
        2,
    )
    mutations["solve:wrapped_productmap_input"] = source.replace(
        "func=action_kernel,\n        variables=action_names,",
        "func=lambda **kwargs: action_kernel(**kwargs),\n        variables=action_names,",
        1,
    )
    # Replace the second productmap binding independently for simulate.
    first = source.find("func=action_kernel,\n        variables=action_names,")
    second = source.find(
        "func=action_kernel,\n        variables=action_names,", first + 1
    )
    if second < 0:
        raise ValueError("second Q_and_F productmap binding not found")
    mutations["simulate:wrapped_productmap_input"] = source[:second] + source[
        second:
    ].replace(
        "func=action_kernel,\n        variables=action_names,",
        "func=lambda **kwargs: action_kernel(**kwargs),\n        variables=action_names,",
        1,
    )

    mutations["taste_shock_solve:inline_q_transform"] = _replace_nth(
        text=source,
        marker="            Q=Q_arr,\n            feasibility=F_arr,\n",
        replacement="            Q=Q_arr.reshape(-1)[::-1].reshape(Q_arr.shape),\n"
        "            feasibility=F_arr,\n",
        occurrence=1,
    )
    mutations["taste_shock_solve:inline_f_transform"] = _replace_nth(
        text=source,
        marker="            Q=Q_arr,\n            feasibility=F_arr,\n",
        replacement="            Q=Q_arr,\n"
        "            feasibility=F_arr.reshape(-1).at[0].set(False).reshape(F_arr.shape),\n",
        occurrence=1,
    )
    mutations["taste_shock_simulate:inline_q_transform"] = _replace_nth(
        text=source,
        marker="                Q_arr=Q_arr,\n",
        replacement="                Q_arr=Q_arr.reshape(-1)[::-1].reshape(Q_arr.shape),\n",
        occurrence=1,
    )
    mutations["taste_shock_simulate:inline_f_transform"] = _replace_nth(
        text=source,
        marker="                F_arr=F_arr,\n",
        replacement="                F_arr=F_arr.reshape(-1).at[0].set(False)"
        ".reshape(F_arr.shape),\n",
        occurrence=1,
    )
    mutations["taste_shock_solve:scale_transform"] = source.replace(
        '"ScalarFloat", states_actions_params[TASTE_SHOCK_SCALE_PARAM]',
        '"ScalarFloat", states_actions_params[TASTE_SHOCK_SCALE_PARAM] * 2',
        1,
    )
    mutations["taste_shock_solve:wrong_return"] = source.replace(
        "output: tuple[FloatND, BoolND] = (values, dissolution)",
        "output: tuple[FloatND, BoolND] = (-values, dissolution)",
        1,
    )
    mutations["taste_shock_simulate:noise_shape"] = source.replace(
        "key=taste_shock_key, shape=Qc.shape, scale=scale",
        "key=taste_shock_key, shape=(1,), scale=scale",
        1,
    )
    mutations["taste_shock_simulate:discrete_slice"] = source.replace(
        "discrete_argmax = jnp.argmax(Qc + noise)",
        "discrete_argmax = jnp.argmax((Qc + noise)[1:]) + 1",
        1,
    )
    mutations["taste_shock_simulate:wrong_stride"] = source.replace(
        "discrete_argmax * math.prod(F_arr.shape[n_discrete_action_axes:])",
        "discrete_argmax * (math.prod(F_arr.shape[n_discrete_action_axes:]) - 1)",
        1,
    )
    mutations["taste_shock_simulate:wrong_continuous_index"] = source.replace(
        "+ continuous_argmax[discrete_argmax]",
        "+ continuous_argmax[0]",
        1,
    )
    mutations["taste_shock_simulate:noisy_value_return"] = source.replace(
        "        Qc[discrete_argmax],\n        at_choice[discrete_argmax],",
        "        (Qc + noise)[discrete_argmax],\n        at_choice[discrete_argmax],",
        1,
    )

    mutations["shared_taste_noise:shared_draw"] = source.replace(
        "gumbel = jax.random.gumbel(key, shape)",
        "gumbel = jnp.broadcast_to(jax.random.gumbel(key, (1,)), shape)",
        1,
    )
    mutations["shared_taste_noise:permuted_draw"] = source.replace(
        "gumbel = jax.random.gumbel(key, shape)",
        "gumbel = jax.random.gumbel(key, shape).reshape(-1)[::-1].reshape(shape)",
        1,
    )
    mutations["shared_taste_noise:first_candidate_zeroed"] = source.replace(
        "gumbel = jax.random.gumbel(key, shape)",
        "gumbel = jax.random.gumbel(key, shape).reshape(-1).at[0].set(0)"
        ".reshape(shape)",
        1,
    )
    mutations["shared_taste_noise:batched_independent_draw"] = source.replace(
        "gumbel = jax.custom_batching.sequential_vmap(\n"
        "            functools.partial(jax.random.gumbel, shape=shape)\n"
        "        )(key[0])",
        "gumbel = jax.random.gumbel(key[0], shape)",
        1,
    )
    mutations["shared_taste_noise:wrong_scale"] = source.replace(
        "return scale * (gumbel - EULER_GAMMA)",
        "return scale**2 * (gumbel - EULER_GAMMA)",
        1,
    )
    mutations["shared_taste_noise:cast_import_replaced"] = source.replace(
        "from typing import ClassVar, cast",
        "from candidate_filter import ClassVar, cast",
        1,
    )
    mutations["taste_shock_solve:captured_axis_rebinding"] = _insert_before_nth(
        text=source,
        marker="    if has_taste_shocks:",
        insertion="    n_discrete_action_axes = n_discrete_action_axes - 1\n",
        occurrence=1,
    )
    mutations["taste_shock_simulate:captured_axis_rebinding"] = _insert_before_nth(
        text=source,
        marker="    if has_taste_shocks:",
        insertion="    n_discrete_action_axes = n_discrete_action_axes - 1\n",
        occurrence=2,
    )
    mutations["solve:action_names_rebinding"] = _insert_before_nth(
        text=source,
        marker="    mapped_action_kernel = productmap(",
        insertion="    action_names = action_names[:-1]\n",
        occurrence=1,
    )
    mutations["simulate:action_names_rebinding"] = _insert_before_nth(
        text=source,
        marker="    mapped_action_kernel = productmap(",
        insertion="    action_names = action_names[:-1]\n",
        occurrence=2,
    )
    mutations["solve:dormant_certified_reducer"] = source.replace(
        "            func=max_Q_over_a,\n            variables=inner_state_names,",
        "            func=Q_and_F,\n            variables=inner_state_names,",
        1,
    )
    mutations["simulate:return_bypasses_certified_reducer"] = source.replace(
        "    return argmax_and_max_Q_over_a",
        "    return Q_and_F",
        1,
    )
    mutations["shared_max:productmap_module_shadow"] = source.replace(
        "from _lcm.utils.dispatchers import productmap, tiled_productmap, vmap_1d",
        "from _lcm.utils.dispatchers import productmap, tiled_productmap, vmap_1d\n"
        "productmap = candidate_filter",
        1,
    )
    mutations["solve:builder_decorator_wrapper"] = source.replace(
        "def get_max_Q_over_a(", "@candidate_filter\ndef get_max_Q_over_a(", 1
    )
    mutations["simulate:builder_decorator_wrapper"] = source.replace(
        "def get_argmax_and_max_Q_over_a(",
        "@candidate_filter\ndef get_argmax_and_max_Q_over_a(",
        1,
    )
    mutations["solve:builder_default_changed"] = _replace_nth(
        text=source,
        marker="    n_discrete_action_axes: int = 0,",
        replacement="    n_discrete_action_axes: int = 1,",
        occurrence=1,
    )
    mutations["simulate:builder_default_changed"] = _replace_nth(
        text=source,
        marker="    n_discrete_action_axes: int = 0,",
        replacement="    n_discrete_action_axes: int = 1,",
        occurrence=2,
    )
    mutations["taste_shock_solve:attribute_with_signature"] = _replace_nth(
        text=source,
        marker="        max_Q_over_a = with_signature(",
        replacement="        max_Q_over_a = candidate_filter.with_signature(",
        occurrence=1,
    )
    mutations["taste_shock_simulate:attribute_with_signature"] = _replace_nth(
        text=source,
        marker="        argmax_and_max_Q_over_a = with_signature(",
        replacement=(
            "        argmax_and_max_Q_over_a = candidate_filter.with_signature("
        ),
        occurrence=1,
    )
    mutations["taste_shock_solve:attribute_q_and_f"] = _replace_nth(
        text=source,
        marker="        evaluated = self.Q_and_F(",
        replacement="        evaluated = candidate_filter.Q_and_F(",
        occurrence=1,
    )
    mutations["taste_shock_simulate:attribute_q_and_f"] = _replace_nth(
        text=source,
        marker="        evaluated = self.Q_and_F(",
        replacement="        evaluated = candidate_filter.Q_and_F(",
        occurrence=3,
    )
    mutations["collective_solve:attribute_collective_readout"] = _replace_nth(
        text=source,
        marker="collective_readout(",
        replacement="candidate_filter.collective_readout(",
        occurrence=1,
    )
    mutations["collective_simulate:attribute_collective_argmax"] = _replace_nth(
        text=source,
        marker="collective_argmax_and_readout(",
        replacement="candidate_filter.collective_argmax_and_readout(",
        occurrence=1,
    )
    mutations["solve:attribute_productmap"] = _replace_nth(
        text=source,
        marker="    mapped_action_kernel = productmap(",
        replacement="    mapped_action_kernel = candidate_filter.productmap(",
        occurrence=1,
    )
    mutations["simulate:attribute_productmap"] = _replace_nth(
        text=source,
        marker="    mapped_action_kernel = productmap(",
        replacement="    mapped_action_kernel = candidate_filter.productmap(",
        occurrence=2,
    )
    return mutations


_SUPPLEMENTAL_SOURCE_MUTATIONS = {
    "simulation_taste_stream:destination_name_ignored": (
        SIMULATION_TASTE_STREAM_SOURCE,
        'RandomAddress(kind="taste", name=regime).words()',
        'RandomAddress(kind="taste", name="ignored").words()',
    ),
    "s02_query:intrinsic_budget_owner_changed": (
        "src/_lcm/egm/budget.py",
        'DCEGM_BUDGET_CONSTRAINT_NAME: FunctionName = "dcegm_budget_constraint"',
        'DCEGM_BUDGET_CONSTRAINT_NAME: FunctionName = "unowned_budget"',
    ),
    "borrowing_bound:representative_marker_cache_identity_bypassed": (
        AGE_BOUND_NORMALIZATION_SOURCE,
        "value=user_regime.decomposed_functions.get(name, value)",
        "value=value",
    ),
    "borrowing_bound:scalar_shape_check_removed": (
        "src/_lcm/constraints/dynamic_bound.py",
        "if value.ndim != 0:",
        "if False:",
    ),
    "borrowing_bound:parameter_owner_discarded": (
        "src/_lcm/constraints/dynamic_bound.py",
        '("parameter", regime_name, path[-1] if path else target, name)',
        '("parameter", regime_name, name)',
    ),
    "borrowing_bound:temporal_marker_discarded": (
        "src/_lcm/constraints/dynamic_bound.py",
        "return replace(\n            function,",
        "return AgeSpecializedFunction(",
    ),
    "borrowing_bound:forbidden_dependency_bypassed": (
        "src/_lcm/constraints/dynamic_bound.py",
        "if name in forbidden:",
        "if False and name in forbidden:",
    ),
    "borrowing_bound:literal_proof_value_substituted": (
        "src/_lcm/constraints/bounds.py",
        "jnp.asarray(declaration[1], dtype=dtype)",
        "jnp.asarray(bound_spec.literal_value, dtype=dtype)",
    ),
    "borrowing_bound:normalized_rhs_renamed": (
        "src/_lcm/constraints/processed.py",
        'Ref(f"{name}_lower")',
        'Ref(f"{name}_wrong")',
    ),
    "borrowing_bound:grid_origin_shifted": (
        "src/_lcm/post_decision_bound.py",
        "origin = float(grid.to_jax()[0])",
        "origin = float(grid.to_jax()[0]) + 1.0",
    ),
    "borrowing_bound:liquid_role_overwritten": (
        "src/lcm/consumption_savings_regime.py",
        "liquid_state=margin.state,",
        "liquid_state=margin.action,",
    ),
    "borrowing_bound:declared_producer_replaced_by_view": (
        "src/lcm/regime.py",
        "restored[name] = raw",
        "restored[name] = producer",
    ),
    "solve_completion:conflict_wait_bypassed": (
        "src/_lcm/execution/pending_work.py",
        "        )\n    )\n    owner.before(devices=devices)",
        "        )\n    )\n    owner.before(devices=frozenset())",
    ),
    "eager_core:planned_operand_placement_bypassed": (
        "src/_lcm/execution/eager_core.py",
        (
            "            placed = jax.tree.map(\n                place,"
            "\n                {\n                    name: value\n        "
            "            for name, value in arguments.items()\n            "
            "        if name not in self.internal_input_templates\n        "
            "        },\n                dict(self.arguments),\n           "
            " )\n            placed.update(\n                jax.tree.map("
            "\n                    internal,\n                   "
            " {name: arguments[name] for name in self."
            "internal_input_templates},\n                    dict(self."
            "internal_input_templates),\n                )\n            )"
        ),
        "            placed = dict(arguments)",
    ),
    "runtime_sharding:physical_partition_ignored": (
        "src/_lcm/execution/runtime_sharding.py",
        "and actual.is_equivalent_to(expected, ndim)",
        "and True",
    ),
    "solve_descriptors:required_layout_replaced": (
        "src/_lcm/execution/abstract_program_inputs.py",
        "sharding=transfer.source_sharding,",
        "sharding=transfer.stored_sharding,",
    ),
    "chunk_assembly:cpu_budget_exclusion_broadened": (
        "src/_lcm/simulation/assembly.py",
        'and all(device.platform == "gpu" for device in memory.devices)',
        'and all(device.platform in ("gpu", "cpu") for device in memory.devices)',
    ),
    "chunk_admission:setup_fulfilled_by_unrelated_inputs": (
        "src/_lcm/simulation/chunk_admission.py",
        "else completed_setup,",
        "else memory.snapshot(),",
    ),
    "chunk_offload:source_scratch_omitted": (
        "src/_lcm/simulation/chunk_offload.py",
        "scratch_bytes=scratch,",
        "scratch_bytes={},",
    ),
    "chunk_operations:population_window_shifted": (
        "src/_lcm/simulation/chunk_operations.py",
        "jax.lax.dynamic_slice_in_dim(array, start, width, axis=0)",
        "jax.lax.dynamic_slice_in_dim(array, start + 1, width, axis=0)",
    ),
    "chunk_planning:published_output_reservation_omitted": (
        "src/_lcm/simulation/chunk_planning.py",
        "+ profile.output_reservation.get(device, 0)",
        "+ 0",
    ),
    "chunk_inventory:compiler_output_owners_omitted": (
        "src/_lcm/simulation/chunk_profile_inventory.py",
        "outputs = payload_bytes(tree=executable.out_info)",
        "outputs = frozendict()",
    ),
    "chunk_profiles:action_decoder_profile_omitted": (
        "src/_lcm/simulation/chunk_profiles.py",
        (
            '"A decision chunk profile omitted its action decoder."\n'
            "                    )\n"
            "                actions, inventory = inventory.compiled(\n"
            '                    name="_lookup_values_from_indices",\n'
            "                    executable=decoder.executable,"
        ),
        (
            '"A decision chunk profile omitted its action decoder."\n'
            "                    )\n"
            "                actions, inventory = inventory.compiled(\n"
            '                    name="_lookup_values_from_indices",\n'
            "                    executable=decision.executable,"
        ),
    ),
    "chunk_diagnostics:ownership_mask_ignored": (
        "src/_lcm/simulation/diagnostic_operations.py",
        "owned = _owned_values(value=value, in_regime=in_regime)",
        "owned = value",
    ),
    "forward_profiles:current_carrier_ignored": (
        "src/_lcm/simulation/forward_program_profiles.py",
        "states = frozendict({state: current[state] for state in base.states})",
        "states = base.states",
    ),
    "population_operations:entry_period_shifted": (
        "src/_lcm/simulation/population_operations.py",
        "return periods, valid, xp.asarray(xp.all(valid))",
        "return periods + 1, valid, xp.asarray(xp.all(valid))",
    ),
    "program_arguments:continuous_actions_omitted": (
        "src/_lcm/simulation/program_arguments.py",
        "        **continuous_actions,\n",
        "",
    ),
    "foreign_copy:source_layout_ignored": (
        "src/_lcm/simulation/solution_copies.py",
        "output_sharding=leaf.sharding,",
        "output_sharding=None,",
    ),
    "foreign_snapshot:lazy_materializer_admitted": (
        "src/_lcm/solution/result_snapshot.py",
        "if type(entry) is not _CanonicalValueEntry:",
        "if False and type(entry) is not _CanonicalValueEntry:",
    ),
    "diagnostic_error:partial_solution_owner_omitted": (
        "src/_lcm/solution/validate_V.py",
        "exc.partial_solution = partial_solution",
        "exc.partial_solution = None",
    ),
    "diagnostic_logging:profiled_callback_bypassed": (
        "src/_lcm/utils/logging.py",
        "counts_host = counts\n",
        "counts_host = []\n",
    ),
    "foreign_authority:copy_admission_bypassed": (
        "src/lcm/_solver_api/authority.py",
        "copied, owner = array_copier.with_copied_leaf(leaf=leaf, label=label)",
        "copied = jax.numpy.array(leaf, copy=True)",
    ),
    "foreign_entry:canonical_copy_dependency_omitted": (
        "src/lcm/_solver_api/entries.py",
        'value=source, label="Solution value", array_copier=array_copier',
        'value=source, label="Solution value", array_copier=None',
    ),
    "foreign_store:copy_constructor_dependency_omitted": (
        "src/lcm/_solver_api/stores.py",
        "supplied=entries, array_copier=array_copier",
        "supplied=entries, array_copier=None",
    ),
    "simulation_finite_policy:consumer_locator_shifted": (
        SIMULATION_POLICY_PROGRAMS_SOURCE,
        'path=("arrays", i),',
        'path=("arrays", i + 1),',
    ),
    "simulation_finite_policy:producer_leaf_order_changed": (
        PUBLISHED_POLICY_SOURCE,
        (
            "        policy.candidate_inner_action,\n        policy.candidate_outer_target,"
        ),
        (
            "        policy.candidate_outer_target,\n        policy.candidate_inner_action,"
        ),
    ),
    "simulation_entry:upload_budget_omitted": (
        SIMULATION_ENTRY_ALLOCATIONS_SOURCE,
        "budget_bytes=self.budget_bytes,\n            live_footprint=live,",
        "budget_bytes=None,\n            live_footprint=live,",
    ),
    "donation:unsupported_scope_admitted": (
        NBEGM_SOURCE,
        (
            "        and not context.sharded_state_names\n"
            "        and not kernel.statics.co_map_state_names\n"
            "        and kernel.stateful_targets == frozenset({kernel.regime_name})\n"
        ),
        "",
    ),
    "donation:replay_nomination_admitted": (
        NBEGM_SOURCE,
        'donation_candidates=(MARGINAL_ARGUMENT,) if name == "main" else (),',
        "donation_candidates=(MARGINAL_ARGUMENT,),",
    ),
    "donation:residual_duplicates_marginal_operand": (
        CONTINUATION_ARGUMENTS_SOURCE,
        'if field.name != "marginal_utility"',
        "if True",
    ),
    "donation:ordinary_fallback_filtered": (
        BACKWARD_INDUCTION_SOURCE,
        "cores[name] = compiled_programs.donation_fallbacks[triple]",
        "cores[name] = candidate_filter(compiled_programs.donation_fallbacks[triple])",
    ),
    "donation:physical_alias_protection_bypassed": (
        BACKWARD_INDUCTION_SOURCE,
        (
            "partners = registry.artifacts_sharing(array=array) - {artifact}\n"
            "    if partners:\n"
            "        return"
        ),
        "partners = set()\n    if partners:\n        return",
    ),
    "donation:paired_residency_omitted": (
        BACKWARD_INDUCTION_SOURCE,
        "cache.memory[key].reservation_bytes + variant_residency[key]",
        "cache.memory[key].reservation_bytes",
    ),
    "simulation_taste_stream:global_row_high_word_ignored": (
        SIMULATION_RANDOM_ADDRESS_SOURCE,
        "jax.random.fold_in(jax.random.fold_in(key, high), low), period",
        "jax.random.fold_in(jax.random.fold_in(key, 0), low), period",
    ),
    "compiler_inputs:eliminated_input_counted_by_compiler": (
        COMPILER_INPUTS_SOURCE,
        (
            "return frozenset(path for path, sharding in with_paths if sharding is not None)"
        ),
        "return frozenset(path for path, sharding in with_paths)",
    ),
    "simulation_membership:entry_period_changed": (
        SIMULATION_MEMBERSHIP_SOURCE,
        "entering = starting_periods == period",
        "entering = starting_periods < period",
    ),
    # Native single-array admission and source inventory; these controls are
    # semantic AST rejections, separate from executable topology evidence.
    "native_values:entry_scope_guard_bypassed": (
        "src/_lcm/solution/native_values.py",
        "        type(entry) is not _LazyHdf5Entry",
        "        False and type(entry) is not _LazyHdf5Entry",
    ),
    "native_values:upload_writer_omitted": (
        "src/_lcm/solution/native_values.py",
        "        host_uploads=True,",
        "        host_uploads=False,",
    ),
    "native_values:first_detached_copy_borrowed": (
        "src/_lcm/persistence/solution.py",
        "            return _copy_artifact_array_leaf(\n                leaf=cached.leaves[0],\n                label=self.label,\n                array_copier=array_copier,\n            )",
        "            return cached.leaves[0]",
    ),
    "native_values:second_detached_copy_borrowed": (
        "src/lcm/_solver_api/stores.py",
        "        if type(entry) is not _CanonicalValueEntry:\n            value, array_copier = _copy_solution_value(",
        "        if type(entry) is not _CanonicalValueEntry and array_copier is None:\n            value, array_copier = _copy_solution_value(",
    ),
    "native_values:store_loader_forwarding_omitted": (
        "src/lcm/_solver_api/stores.py",
        "                    value_materializer=value_materializer,",
        "                    value_materializer=None,",
    ),
    "native_values:materialization_precedes_metadata_validation": (
        "src/lcm/model.py",
        "            solution=solution, entry_allocations=entry_allocations\n        )\n        metadata = solution.metadata",
        "            solution=solution, entry_allocations=entry_allocations\n        )\n        _, entry_allocations = solution.values._materialize_with_copy(\n            array_copier=entry_allocations,\n            value_materializer=(\n                None if entry_allocations is None else materialize_native_value\n            ),\n        )\n        metadata = solution.metadata",
    ),
    "native_values:first_load_serialization_omitted": (
        "src/_lcm/persistence/solution.py",
        "        with self._cache.materialization_lock:",
        "        with threading.Lock():",
    ),
    "native_values:observation_lock_spans_upload": (
        "src/_lcm/persistence/solution.py",
        (
            "                uploaded: list[jax.Array] = []\n"
            "                for index, array in enumerate(arrays):\n"
        ),
        (
            "                uploaded: list[jax.Array] = []\n"
            "                with self._cache.lock:\n"
            "                  for index, array in enumerate(arrays):\n"
        ),
    ),
    "native_values:upload_readiness_omitted": (
        "src/_lcm/persistence/solution.py",
        "        result.block_until_ready()",
        "        pass  # publish without upload completion",
    ),
    "native_values:checksum_ignored": (
        "src/_lcm/persistence/solution.py",
        "            if actual != leaf.sha256:",
        "            if False and actual != leaf.sha256:",
    ),
    "native_values:preupload_dtype_check_omitted": (
        "src/_lcm/persistence/solution.py",
        "        if target_dtype != array.dtype:",
        "        if False and target_dtype != array.dtype:",
    ),
    "native_values:preparation_source_budget_omitted": (
        "src/_lcm/simulation/chunk_admission.py",
        "        live=inputs,\n    )\n    memory = SimulationMemory.open(",
        (
            "        live=DeviceBufferFootprint(spans=frozendict({})),\n"
            "    )\n"
            "    memory = SimulationMemory.open("
        ),
    ),
    "native_values:live_source_budget_omitted": (
        "src/_lcm/simulation/simulate.py",
        "                    live=inputs,\n                ),\n                inputs=inputs,",
        (
            "                    live=DeviceBufferFootprint(spans=frozendict({})),\n"
            "                ),\n"
            "                inputs=inputs,"
        ),
    ),
    "native_values:host_receives_accelerator_ceiling": (
        "src/_lcm/simulation/residency.py",
        "if live.spans[device] and device.platform in platforms",
        "if live.spans[device]",
    ),
    "constant_program:lower_compile_mesh_context_omitted": (
        "src/_lcm/simulation/runtime.py",
        "        with jax.set_mesh(mesh):",
        "        with jax.set_mesh(None):",
    ),
    # The grouped route dispatches the type-local decision family in place of
    # the ordinary one; both its selection and its dense reducer's Q/F pairing
    # are live candidate transport.
    "type_local_decision:ordinary_decision_shadows_type_local": (
        SIMULATION_PROGRAM_TYPES_SOURCE,
        "frozendict({**self.decision, **self.type_local_decision})",
        "frozendict({**self.type_local_decision, **self.decision})",
    ),
    "type_local_decision:reducer_reads_ordinary_q_and_f": (
        PROCESSING_SOURCE,
        "        Q_and_F_functions=type_local_Q_and_F_functions,\n        has_taste_shocks",
        "        Q_and_F_functions=Q_and_F_functions,\n        has_taste_shocks",
    ),
    "structural_blueprint:cache_hit_ignores_key": (
        SHARED_CACHE_SOURCE,
        (
            "            entry = self._entries.get(key)\n"
            "            if entry is None or (accept is not None"
        ),
        (
            "            entry = next(reversed(self._entries.values()), None)\n"
            "            if entry is None or (accept is not None"
        ),
    ),
    "structural_blueprint:schema_drops_dtype": (
        STRUCTURAL_BLUEPRINTS_SOURCE,
        "            leaf.shape,\n            leaf.dtype,\n",
        "            leaf.shape,\n",
    ),
}


_S02_HELPER_MUTATIONS = {
    "s02_query:auto_lower_target_omitted": (
        "src/_lcm/continuation.py",
        "_query_bound_evaluator_targets",
        "expression",
        '(*targets, ("lower_bound", bound.lower_target))',
        "targets",
        1,
    ),
    "s02_query:active_period_pool_omitted": (
        "src/_lcm/continuation.py",
        "_query_evaluator_contract",
        "expression",
        "tuple(sorted((functions_by_period or {}).items()))",
        "()",
        1,
    ),
    "s02_query:executable_ancestor_omitted": (
        "src/_lcm/continuation.py",
        "_query_evaluator_contract",
        "expression",
        "get_ancestors(pool, targets=target, include_targets=True)",
        "{target}",
        1,
    ),
    "s02_query:executable_aux_restored": (
        "src/_lcm/egm/query_data.py",
        "_flatten_query_record",
        "expression",
        "(tuple(getattr(record, item.name) for item in fields(record)), None)",
        "(tuple(getattr(record, item.name) for item in fields(record)), type(record))",
        1,
    ),
    "s02_query:expected_model_descriptor_bypassed": (
        "src/_lcm/solution/model_authority.py",
        "_validate_model_query_spec",
        "expression",
        "regime.solution.query_authority",
        "spec.layout.query_spec",
        1,
    ),
    "s02_status:active_lane_nonfinite_ignored": (
        "src/_lcm/solution/feasibility.py",
        "reduce_bound_input_status",
        "keyword",
        "nonfinite_floor",
        "jnp.any(~active & status.nonfinite_floor)",
        1,
    ),
    "s02_status:scan_history_retained": (
        "src/_lcm/utils/dispatchers.py",
        "_map_with_bound_summary",
        "expression",
        (
            "(BoundedResult(output=output, bound_status=statuses, query_statu"
            "s=merge_query_input_status(left=carry.query_status, right=reduce"
            "_query_input_status(statuses=result.query_status, active=valid))"
            ", continuation_read_counts=merge_continuation_read_counts(left="
            "carry.continuation_read_counts, right=reduce_continuation_read_co"
            "unts(counts=result.continuation_read_counts, active=valid))), No"
            "ne)"
        ),
        (
            "(BoundedResult(output=output, bound_status=statuses, query_statu"
            "s=merge_query_input_status(left=carry.query_status, right=reduce"
            "_query_input_status(statuses=result.query_status, active=valid))"
            ", continuation_read_counts=merge_continuation_read_counts(left="
            "carry.continuation_read_counts, right=reduce_continuation_read_co"
            "unts(counts=result.continuation_read_counts, active=valid))), st"
            "atuses)"
        ),
        1,
    ),
    "s02_status:agent_scalar_roles_ignored": (
        "src/_lcm/simulation/agent_parallel.py",
        "shard_agent_function",
        "keyword",
        "scalar_positions",
        "frozenset()",
        1,
    ),
    "s02_status:agent_collective_or_omitted": (
        "src/_lcm/simulation/agent_parallel.py",
        "_evaluate_local_agents",
        "expression",
        'jax.lax.pmax(leaf.astype(jnp.int32), "X").astype(jnp.bool_)',
        "leaf",
        1,
    ),
    "s02_status:mandatory_host_gate_omitted": (
        "src/_lcm/solution/feasibility.py",
        "validate_runtime_bound_status",
        "expression",
        "nonfinite or invalid_grid",
        "False",
        1,
    ),
    "s02_query:typed_adapter_refusal_omitted": (
        "src/_lcm/solution/egm.py",
        "_EGMCore._prepare_child_read",
        "expression",
        "next_query_data is not None",
        "False",
        1,
    ),
    "s02_status:canonical_dag_declarations_omitted": (
        "src/_lcm/regime_building/Q_and_F.py",
        "runtime_bound_specs",
        "expression",
        "flow.bound_specs if type(flow) is _BoundUtilitiesAndF else ()",
        "()",
        1,
    ),
    "s02_status:kernel_status_channel_omitted": (
        "src/_lcm/solution/kernel_output.py",
        "consume_kernel_output",
        "keyword",
        "bound_status",
        "()",
        1,
    ),
    "s02_status:bounded_aux_executable": (
        "src/_lcm/solution/feasibility.py",
        "_flatten_bounded_result",
        "expression",
        "(children, None)",
        "(children, type(result))",
        1,
    ),
    "s02_status:bounded_keyed_leaf_swapped": (
        "src/_lcm/solution/feasibility.py",
        "_flatten_bounded_result_with_keys",
        "expression",
        'jax.tree_util.GetAttrKey("bound_status")',
        'jax.tree_util.GetAttrKey("output")',
        1,
    ),
    "s02_status:bounded_reconstruction_status_swapped": (
        "src/_lcm/solution/feasibility.py",
        "_unflatten_bounded_result",
        "expression",
        'object.__setattr__(result, "bound_status", leaves[1])',
        'object.__setattr__(result, "bound_status", leaves[0])',
        1,
    ),
    "s02_status:off_grid_host_helper_omits_status": (
        "src/_lcm/transition_checks.py",
        "_validate_off_grid_bound_status",
        "keyword",
        "statuses",
        "()",
        1,
    ),
    "s02_status:off_grid_host_call_seam_replaced": (
        "src/_lcm/transition_checks.py",
        "validate_off_grid_transitions",
        "expression",
        "_validate_off_grid_bound_status",
        "candidate_filter._validate_off_grid_bound_status",
        1,
    ),
    "s02_status:initial_host_helper_omits_status": (
        "src/_lcm/simulation/initial_conditions.py",
        "_validate_initial_bound_status",
        "keyword",
        "statuses",
        "()",
        1,
    ),
    "s02_status:initial_host_call_seam_replaced": (
        "src/_lcm/simulation/initial_conditions.py",
        "_regime_feasibility_mask",
        "expression",
        "_validate_initial_bound_status",
        "candidate_filter._validate_initial_bound_status",
        1,
    ),
    "s02_status:landing_total_helper_loses_left_bank": (
        "src/_lcm/solution/backward_induction.py",
        "_accumulate_landing_totals",
        "keyword",
        "left",
        "jnp.zeros_like(landing_totals)",
        1,
    ),
    "s02_status:landing_total_call_seam_replaced": (
        "src/_lcm/solution/backward_induction.py",
        "_run_dispatch_unit",
        "expression",
        "_accumulate_landing_totals",
        "candidate_filter._accumulate_landing_totals",
        1,
    ),
    "s02_status:signature_metadata_omitted": (
        "src/_lcm/utils/functools.py",
        "publish_signature",
        "expression",
        'object.__setattr__(target, "__signature__", signature)',
        "None",
        1,
    ),
    "s02_status:landing_reducer_status_omitted": (
        "src/_lcm/solution/landing_counts.py",
        "LandingCountedGridSearch.__call__",
        "keyword",
        "bound_status",
        "()",
        1,
    ),
    "s02_status:off_grid_eager_index_conversion_omitted": (
        "src/_lcm/transition_checks.py",
        "_off_grid_counts_law",
        "expression",
        "jnp.asarray(index, dtype=jnp.int32)",
        "index.astype(jnp.int32)",
        1,
    ),
    "s02_query:carry_query_record_discarded": (
        "src/_lcm/egm/carry.py",
        "EGMCarry.query_data_for_transport",
        "expression",
        "self.query_data",
        "None",
        1,
    ),
    "s02_query:outer_candidate_marginal_negated": (
        "src/_lcm/egm/outer_envelope.py",
        "stack_candidate_carries",
        "expression",
        "replace(candidate, value=jnp.where(jnp.isnan(leaf['value',]), -jnp.inf, leaf['value',]), marginal_utility=jnp.where(jnp.isnan(leaf['value',]), 0.0, leaf['marginal_utility',]))",
        "replace(candidate, value=jnp.where(jnp.isnan(leaf['value',]), -jnp.inf, leaf['value',]), marginal_utility=jnp.where(jnp.isnan(leaf['value',]), 0.0, -leaf['marginal_utility',]))",
        1,
    ),
    "s02_query:outer_query_record_call_seam_replaced": (
        "src/_lcm/egm/outer_envelope.py",
        "stack_candidate_carries",
        "expression",
        "nan_is_infeasible and candidate.query_data_for_transport() is None",
        "nan_is_infeasible and candidate_filter.query_data_for_transport() is None",
        1,
    ),
    "s02_query:builder_query_record_call_seam_replaced": (
        "src/_lcm/solution/egm.py",
        "_EGMArgumentBuilder.__call__",
        "expression",
        "next_carry.query_data_for_transport",
        "candidate_filter.query_data_for_transport",
        1,
    ),
}


# These contracts cover admitted Uniform support and its explicit consumer transport.
# Runtime tests establish numerical support, budget refusal and ownership lifetimes.
_UNIFORM_PROCESS_CONTRACTS: dict[str, tuple[str, dict[str, str]]] = _contracts(
    {
        "src/_lcm/engine.py": (
            "SolutionPhase.state_action_space",
            "resolve_phase_process_grids",
            "phase_process_grid_requests",
            "phase_state_action_space",
        ),
        "src/_lcm/simulation/eager_stages.py": (
            "_abstract_stage_operand",
            "run_eager_stage",
        ),
        "src/_lcm/simulation/chunk_admission.py": (
            "_ChunkProfiler.profile_widths",
            "_simulation_chunk_profile_key",
            "_independent_outer_candidates",
            "_independent_anchor_widths",
            "_plan_independent_chunks",
            "_profile_independent_candidate",
            "prepare_simulation_chunks",
        ),
        "src/_lcm/simulation/chunk_inputs.py": (
            "prepare_simulation_call_inputs",
            "prepare_simulation_chunk_inputs",
        ),
        "src/_lcm/simulation/compile.py": ("bind_simulation_runtime",),
        "src/_lcm/simulation/entry_allocations.py": (
            "SimulationEntryAllocations.process_grid_resolver",
            "SimulationEntryAllocations.snapshot",
            "SimulationEntryAllocations.solve_input_roots",
            "SimulationEntryAllocations.with_process_supports",
        ),
        "src/_lcm/simulation/initial_conditions.py": (
            "validate_simulation_inputs",
            "validate_initial_conditions",
            "_collect_feasibility_errors",
            "_check_regime_feasibility",
            "_regime_feasibility_mask",
        ),
        "src/_lcm/simulation/simulate.py": (
            "simulate",
            "simulate_with_progress",
            "_simulate_agent_chunk",
            "_agent_chunk_periods",
            "_simulate_windows_period_by_period",
            "_finish_chunk",
        ),
        "src/_lcm/solution/backward_induction.py": (
            "_period_transfer_scratch_reservations",
            "_continuous_value_replica_required",
            "solve",
            "_build_continuation_templates",
            "_iter_edge_topologies",
            "_build_base_state_action_spaces",
            "_compile_all_functions",
            "_prepare_solve_programs",
            "_resolve_output_layouts_and_lowering_keys",
            "_build_structural_blueprint",
            "_bind_structural_blueprint",
            "_structural_key",
        ),
        "src/_lcm/solution/diagnostics.py": (
            "_emit_post_loop_diagnostics",
            "_raise_first_nan_row",
            "_raise_at",
            "_reconstruct_next_regime_to_V_arr",
        ),
        "src/_lcm/solution/fingerprint.py": (
            "fingerprint_solution_support",
            "fingerprint_model",
            "_grid_support",
        ),
        "src/_lcm/solution/model_authority.py": ("build_solution_authority",),
        "src/_lcm/solution/preconditions.py": (
            "check_pareto_weights",
            "_check_one_regimes_weights",
        ),
        "src/_lcm/solution/v_topology.py": ("_get_regime_V_shapes_and_shardings",),
        "src/_lcm/transition_checks.py": (
            "_ValidationSummary.state_action_space",
            "validate_transitions",
            "_validate_transition_sequence",
            "validate_regime_transition_probs_all_periods",
            "_validate_regime_transition_single",
            "_evaluate_regime_probability_law",
            "_regime_probability_law",
            "_check_and_release_regime_probability",
            "_validate_regime_transition_probs",
            "validate_state_transitions_all_periods",
            "validate_joint_transitions_all_periods",
            "_set_transition_outputs",
            "_transition_owner_tree",
            "_validate_joint_laws",
            "_check_joint_support_schema",
            "_evaluate_joint_support",
            "_validate_joint_support",
            "_validate_joint_probabilities",
            "_evaluate_joint_weights",
            "_joint_weight_law",
            "_validate_state_transition_single",
            "_check_and_release_state_probability",
            "_evaluate_state_probability_law",
            "_evaluate_admitted_transition_producer",
            "_state_probability_law",
            "_abstract_transition_operand",
            "_check_state_probs",
        ),
        "src/lcm/model.py": (
            "_validate_sharded_state_capability",
            "_supports_continuous_sharding_vocabulary",
            "_supports_unsharded_continuous_process",
            "Model.__init__",
            "Model._declared_solution_authority",
            "Model._model_fingerprint",
            "Model.solve",
            "Model._solve_from_flat_params",
            "Model._solve_compiled",
            "Model._resolve_solution_result",
            "Model._consume_owned_solution",
            "Model._consume_foreign_solution",
            "Model._check_solution_result_structure",
            "Model._build_external_replay_readers",
            "Model.simulate",
            "Model._simulate_codes",
            "Model._open_entry_allocations",
            "Model._resolve_compile_batch_size",
        ),
        "src/_lcm/processes/grid_resolution.py": (
            "ProcessGridResolver.supports",
            "ProcessGridResolver.__call__",
        ),
        "src/_lcm/simulation/process_grids.py": (
            "_shared_uniform_operations",
            "SimulationProcessGrids.supports",
            "SimulationProcessGrids.array_roots",
            "SimulationProcessGrids.__call__",
            "SimulationProcessGrids.with_support",
            "SimulationProcessGrids.with_seal",
            "SimulationProcessGrids._produce",
            "SimulationProcessGrids._snapshot",
            "_binding_key",
            "_support_key",
            "_uniform_parameters",
            "_parameter_bytes",
            "_compute_uniform_grid",
            "SimulationProcessGrids._produce_normal",
            "_normal_parameters",
            "_normal_fixed_identity",
            "_compute_normal_stage",
            "SimulationProcessGrids._produce_staged",
            "_complete_process_parameters",
            "_process_fixed_identity",
            "_staged_parameter_is_weak",
            "_trace_process_jaxpr",
            "_process_grid_call",
            "_validated_process_recipe",
            "_validate_attached_process_value",
            "_validated_process_operand",
            "_validate_process_equation",
            "_validate_linspace_jaxpr",
            "_jaxpr_schema",
            "_root_equation_schema",
            "_equation_schema",
            "_graph_atom_schema",
            "_aval_schema",
            "_aval_shape",
            "_aval_dtype",
            "_read_process_operand",
            "_compute_process_stage",
        ),
    }
)


_GROUPED_MAPPER_CONTRACTS = _contracts(
    {
        "src/_lcm/utils/dispatchers.py": (
            "tiled_productmap",
            "_CountBroadcastExtentInWidth.__call__",
            "_TiledProductMap.__call__",
            "_map_grouped_product",
            "_MapOverFinalCoordinate.__call__",
            "_map_whole_product",
            "_final_mapper",
            "_MapWholeCoordinate.__call__",
            "_EvaluateTiledCell.__call__",
            "_restore_product_axes",
            "map_over_leading_axis",
            "_RestoreProductAxisOrder.__call__",
            "_transpose_product_axes",
        )
    }
)


def _grouped_mapper_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Pin C-order cells, bounded two-axis windows, and unchanged output roles."""
    surface, callables = _GROUPED_MAPPER_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="grouped mapper", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append("grouped mapper: module bindings or mapper schema changed")
    return errors


_GROUPED_MAPPER_MUTATIONS = {
    "grouped_mapper:int32_limit_inflated": ("<module>", "2**31 - 1", "2**63 - 1"),
    "grouped_mapper:extent_guard_omitted": (
        "_TiledProductMap.__call__",
        "n_cells < 1 or n_cells > _MAX_FLAT_CELL_INDEX",
        "False",
    ),
    "grouped_mapper:grouped_reuse_disabled": (
        "_TiledProductMap.__call__",
        "len(self.variables) > 1",
        "False",
    ),
    "grouped_mapper:nonmapped_arguments_omitted": (
        "_TiledProductMap.__call__",
        "frozendict({name: value for name, value in kwargs.items() if name not in self.variables})",
        "frozendict({})",
    ),
    "grouped_mapper:inner_window_unbounded": (
        "_map_grouped_product",
        "min(width, shape[-1])",
        "shape[-1]",
    ),
    "grouped_mapper:outer_window_unbounded": (
        "_map_grouped_product",
        "max(1, width // inner_width)",
        "math.prod(shape[:-1])",
    ),
    "grouped_mapper:outer_window_rounds_up": (
        "_map_grouped_product",
        "width // inner_width",
        "(width + inner_width - 1) // inner_width",
    ),
    "grouped_mapper:prefix_strides_include_final_axis": (
        "_map_grouped_product",
        "shape[index + 1:-1]",
        "shape[index + 1:]",
    ),
    "grouped_mapper:prefix_variable_order_reversed": (
        "_map_grouped_product",
        "variables[:-1]",
        "tuple(reversed(variables[:-1]))",
    ),
    "grouped_mapper:prefix_grid_omitted": (
        "_map_grouped_product",
        "coordinates[:-1]",
        "coordinates[:-2]",
    ),
    "grouped_mapper:final_variable_changed": (
        "_map_grouped_product",
        "variables[-1]",
        "variables[0]",
    ),
    "grouped_mapper:final_grid_changed": (
        "_map_grouped_product",
        "coordinates[-1]",
        "coordinates[0]",
    ),
    "grouped_mapper:prefix_extent_truncated": (
        "_map_grouped_product",
        "math.prod(shape[:-1])",
        "math.prod(shape[:-1]) - 1",
    ),
    "grouped_mapper:trailing_roles_shifted": (
        "_restore_product_axes",
        "value.shape[n_flat_axes:]",
        "value.shape[1:]",
    ),
    "grouped_mapper:grouped_restore_consumes_one_axis": (
        "_map_grouped_product",
        "2",
        "1",
    ),
    "grouped_mapper:final_window_unbounded": (
        "_MapOverFinalCoordinate.__call__",
        "self.width",
        "self.coordinate.shape[0]",
    ),
    "grouped_mapper:decoded_coordinate_replaced": (
        "_EvaluateTiledCell.__call__",
        "coordinate[(index // stride) % coordinate.shape[0]]",
        "coordinate[0]",
    ),
    "grouped_mapper:cell_arguments_dropped": (
        "_EvaluateTiledCell.__call__",
        "self.func(**self.arguments, **cell)",
        "self.func(**cell)",
    ),
}

EXPECTED_GROUPED_MAPPER_MUTATION_COUNT = 18
EXPECTED_GROUPED_MAPPER_MUTATION_NAMES_SHA256 = (
    "7a71b3f1917dc1ac14cefc08e6b36c8d3a09522bc20d7ef775686a2878db8189"
)


def grouped_mapper_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Build separate controls without changing historical mutation populations."""
    result = {}
    relative = DISPATCHERS_SOURCE
    original = (repo_root / relative).read_text(encoding="utf-8")
    for name, (qualname, old, new) in _GROUPED_MAPPER_MUTATIONS.items():
        tree = ast.parse(original, filename=relative)
        if qualname == "<module>":
            function = tree
        elif "." in qualname:
            class_name, method_name = qualname.split(".", maxsplit=1)
            _, function = _method_definition(
                tree=tree, class_name=class_name, method_name=method_name
            )
        else:
            function = _definition(tree=tree, name=qualname)
        expected = ast.dump(ast.parse(old, mode="eval").body, include_attributes=False)
        matches = [
            node
            for node in ast.walk(function)
            if isinstance(node, ast.expr)
            and ast.dump(node, include_attributes=False) == expected
        ]
        if len(matches) != 1:
            raise ValueError(
                f"{name}: expected one expression anchor, found {len(matches)}"
            )
        replacement = ast.parse(new, mode="eval").body
        target = matches[0]
        for parent in ast.walk(function):
            for attribute, value in ast.iter_fields(parent):
                if value is target:
                    setattr(parent, attribute, copy.deepcopy(replacement))
                elif isinstance(value, list):
                    setattr(
                        parent,
                        attribute,
                        [
                            copy.deepcopy(replacement) if item is target else item
                            for item in value
                        ],
                    )
        mutated = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
        ast.parse(mutated, filename=relative)
        result[name] = {"path": relative, "source": mutated}
    return result


_GROUPED_GUARD_MUTATIONS = {
    "grouped_guard:eligibility_omitted": (
        "src/_lcm/utils/dispatchers.py",
        "_TiledProductMap.__call__",
        "expression",
        "width // min(width, shape[-1]) > 1",
        "True",
        1,
    ),
    "grouped_guard:eligibility_inverted": (
        "src/_lcm/utils/dispatchers.py",
        "_TiledProductMap.__call__",
        "expression",
        "width // min(width, shape[-1]) > 1",
        "width // min(width, shape[-1]) <= 1",
        1,
    ),
    "grouped_guard:threshold_lowered": (
        "src/_lcm/utils/dispatchers.py",
        "_TiledProductMap.__call__",
        "expression",
        "width // min(width, shape[-1]) > 1",
        "width // min(width, shape[-1]) > 0",
        1,
    ),
    "grouped_guard:threshold_raised": (
        "src/_lcm/utils/dispatchers.py",
        "_TiledProductMap.__call__",
        "expression",
        "width // min(width, shape[-1]) > 1",
        "width // min(width, shape[-1]) > 2",
        1,
    ),
    "grouped_guard:fallback_width_unbounded": (
        "src/_lcm/utils/dispatchers.py",
        "_TiledProductMap.__call__",
        "keyword",
        "batch_size",
        "n_cells",
        1,
    ),
    "grouped_guard:fallback_strides_truncated": (
        "src/_lcm/utils/dispatchers.py",
        "_TiledProductMap.__call__",
        "expression",
        "shape[index + 1:]",
        "shape[index + 1:-1]",
        1,
    ),
}

EXPECTED_GROUPED_GUARD_MUTATION_COUNT = 6
EXPECTED_GROUPED_GUARD_MUTATION_NAMES_SHA256 = (
    "e866f1cbeda39679ae30891885e1101904d48a5a571add28552fdacc7dd2f5ca"
)


def grouped_guard_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Keep route-eligibility controls separate from the accepted mapper population."""
    return _callable_mutation_specs(
        repo_root=repo_root, mutations=_GROUPED_GUARD_MUTATIONS
    )


_ACTION_GRID_CONTRACTS = _contracts(
    {
        "src/_lcm/simulation/action_grids.py": ("PreflightActionGrids.resolve",),
        "src/_lcm/simulation/initial_conditions.py": (
            "validate_simulation_inputs",
            "validate_initial_conditions",
            "_collect_feasibility_errors",
            "_check_regime_feasibility",
            "_regime_feasibility_mask",
            "_build_flat_action_grid",
        ),
    }
)


def _action_grid_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Pin preflight producer admission, reuse and cleanup independently of byte seals."""
    surface, callables = _ACTION_GRID_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="action grid admission", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append("action grid admission: module bindings or owner schema changed")
    return errors


_ACTION_GRID_MUTATIONS = {
    "action_grid:budget_guard_bypassed": (
        "src/_lcm/simulation/action_grids.py",
        "PreflightActionGrids.resolve",
        "expression",
        "memory is None",
        "True",
        1,
    ),
    "action_grid:input_identity_layout_omitted": (
        "src/_lcm/simulation/action_grids.py",
        "PreflightActionGrids.resolve",
        "expression",
        (
            "(action_names, tuple((id(grids[name]), "
            "grids[name].sharding) for name in action_names))"
        ),
        "(action_names,)",
        1,
    ),
    "action_grid:input_owners_omitted": (
        "src/_lcm/simulation/action_grids.py",
        "PreflightActionGrids.resolve",
        "expression",
        "(grids, flat)",
        "({}, flat)",
        2,
    ),
    "action_grid:current_roots_omitted": (
        "src/_lcm/simulation/action_grids.py",
        "PreflightActionGrids.resolve",
        "expression",
        "memory.with_derived(tree=retained_arrays)",
        "memory",
        1,
    ),
    "action_grid:cumulative_publication_omitted": (
        "src/_lcm/simulation/action_grids.py",
        "PreflightActionGrids.resolve",
        "expression",
        "memory.with_published(tree=(grids, flat))",
        "memory",
        1,
    ),
    "action_grid:entry_and_retry_resolver_omitted": (
        "src/_lcm/simulation/initial_conditions.py",
        "validate_simulation_inputs",
        "keyword",
        "action_grid_resolver",
        "None",
        2,
    ),
    "action_grid:cartesian_order_changed": (
        "src/_lcm/simulation/initial_conditions.py",
        "_build_flat_action_grid",
        "keyword",
        "indexing",
        "'xy'",
        1,
    ),
}

EXPECTED_ACTION_GRID_MUTATION_COUNT = 7
EXPECTED_ACTION_GRID_MUTATION_NAMES_SHA256 = (
    "13e18cce459aaa54e89721e0cb680909c9cb2a37d2c88d9247602567751a0726"
)


def _uniform_process_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Protect reviewed support admission independently of source-byte resealing."""
    surface, callables = _UNIFORM_PROCESS_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="uniform process admission", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append(
            "uniform process admission: module bindings or owner schema changed"
        )
    return errors


# This group preserves the independently pinned candidate and supplemental families.
_UNIFORM_PROCESS_MUTATIONS = {
    "uniform_grid:replicated_layout_omitted": (
        ENGINE_SOURCE,
        "phase_process_grid_requests",
        "expression",
        "jax.sharding.NamedSharding(plan.mesh, jax.sharding.PartitionSpec())",
        "jax.sharding.make_single_device_sharding(devices[0])",
        1,
    ),
    "uniform_grid:producer_output_layout_omitted": (
        EAGER_STAGE_SOURCE,
        "run_eager_stage",
        "keyword",
        "output_sharding",
        "None",
        1,
    ),
    "uniform_grid:selected_device_ignored": (
        ENGINE_SOURCE,
        "phase_process_grid_requests",
        "expression",
        "jax.sharding.make_single_device_sharding(devices[0])",
        "jax.sharding.make_single_device_sharding(jax.devices()[0])",
        1,
    ),
    "uniform_grid:layout_identity_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_support_key",
        "expression",
        "(spec.n_points, required, frozenset((name, _parameter_bytes(value)) for name, value in complete.items()))",
        "(spec.n_points, frozenset((name, _parameter_bytes(value)) for name, value in complete.items()))",
        1,
    ),
    "uniform_grid:support_extent_identity_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_support_key",
        "expression",
        "(spec.n_points, required, frozenset((name, _parameter_bytes(value)) for name, value in complete.items()))",
        "(required, frozenset((name, _parameter_bytes(value)) for name, value in complete.items()))",
        1,
    ),
    "uniform_grid:foreign_owner_budget_omitted": (
        EAGER_STAGE_SOURCE,
        "run_eager_stage",
        "expression",
        "unique_in_order((*devices, *current.devices))",
        "devices",
        1,
    ),
    "uniform_grid:resolver_result_rank_changed": (
        PROCESS_GRID_RESOLUTION_SOURCE,
        "ProcessGridResolver.__call__",
        "expression",
        "Float1D",
        "ScalarFloat",
        1,
    ),
    "uniform_grid:exact_family_broadened": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.supports",
        "expression",
        "type(spec) is UniformIIDProcess",
        "True",
        1,
    ),
    "uniform_grid:retained_support_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.array_roots",
        "expression",
        "tuple(self.grids.values())",
        "()",
        1,
    ),
    "uniform_grid:binding_owners_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.array_roots",
        "expression",
        "tuple(binding.parameters for binding in self.bindings.values())",
        "()",
        1,
    ),
    "uniform_grid:endpoint_content_ignored": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_parameter_bytes",
        "expression",
        "array.tobytes()",
        "b''",
        1,
    ),
    "uniform_grid:endpoint_dtype_ignored": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_parameter_bytes",
        "expression",
        "array.dtype.str",
        "'float32'",
        1,
    ),
    "uniform_grid:endpoint_shape_ignored": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_parameter_bytes",
        "expression",
        "array.shape",
        "()",
        1,
    ),
    "uniform_grid:sealed_support_changed": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.with_support",
        "expression",
        "self.sealed",
        "False",
        1,
    ),
    "uniform_grid:binding_owner_not_retained": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.with_support",
        "expression",
        "frozendict(parameters)",
        "frozendict({})",
        1,
    ),
    "uniform_grid:dispatch_before_admission": (
        EAGER_STAGE_SOURCE,
        "run_eager_stage",
        "before_assignment",
        "plan",
        "function(**placed, **static_arguments)",
        1,
    ),
    "uniform_grid:external_residency_ignored": (
        EAGER_STAGE_SOURCE,
        "run_eager_stage",
        "expression",
        "max(external.values())",
        "0",
        1,
    ),
    "uniform_grid:peak_admission_ignored": (
        EAGER_STAGE_SOURCE,
        "run_eager_stage",
        "keyword",
        "budget_bytes",
        "None",
        2,
    ),
    "uniform_grid:shared_cache_keeps_operands": (
        EAGER_STAGE_SOURCE,
        "run_eager_stage",
        "expression",
        "abstract",
        "placed",
        2,
    ),
    "uniform_grid:readiness_omitted": (
        EAGER_STAGE_SOURCE,
        "run_eager_stage",
        "expression",
        "jax.block_until_ready(result)",
        "result",
        1,
    ),
    "uniform_grid:caller_residency_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids._snapshot",
        "expression",
        "live_footprint()",
        "DeviceBufferFootprint(spans=frozendict({}))",
        1,
    ),
    "uniform_grid:fixed_endpoint_dtype_changed": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_uniform_parameters",
        "expression",
        "canonical_float_dtype()",
        "np.float16",
        1,
    ),
    "uniform_grid:fixed_endpoint_shifted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_uniform_parameters",
        "expression",
        "read_only_host_array(value=value, dtype=np.dtype(canonical_float_dtype()))",
        (
            "read_only_host_array("
            "value=value + 1, dtype=np.dtype(canonical_float_dtype()))"
        ),
        1,
    ),
    "uniform_grid:support_order_reversed": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_compute_uniform_grid",
        "expression",
        "UniformIIDProcess(n_points=n_points).compute_gridpoints(**parameters)",
        "UniformIIDProcess(n_points=n_points).compute_gridpoints(**parameters)[::-1]",
        1,
    ),
    "uniform_grid:entry_roots_omitted": (
        SIMULATION_ENTRY_ALLOCATIONS_SOURCE,
        "SimulationEntryAllocations.snapshot",
        "expression",
        "self.process_grid_resolver.array_roots",
        "()",
        1,
    ),
    "uniform_grid:automatic_solve_roots_omitted": (
        SIMULATION_ENTRY_ALLOCATIONS_SOURCE,
        "SimulationEntryAllocations.solve_input_roots",
        "expression",
        "self.process_grid_resolver.array_roots",
        "()",
        1,
    ),
    "uniform_grid:entry_seal_omitted": (
        SIMULATION_ENTRY_ALLOCATIONS_SOURCE,
        "SimulationEntryAllocations.with_process_supports",
        "expression",
        "owner.process_grid_resolver.with_seal()",
        "owner.process_grid_resolver",
        1,
    ),
    "uniform_grid:engine_scope_broadened": (
        ENGINE_SOURCE,
        "phase_process_grid_requests",
        "expression",
        "process_grid_resolver.supports(spec)",
        "True",
        1,
    ),
    "uniform_grid:engine_recomputes_admitted_support": (
        ENGINE_SOURCE,
        "phase_state_action_space",
        "expression",
        "name not in state_replacements",
        "True",
        1,
    ),
    "uniform_grid:fingerprint_transport_omitted": (
        SUPPORT_FINGERPRINT_SOURCE,
        "_grid_support",
        "expression",
        "process_grid_resolver",
        "None",
        1,
    ),
    "uniform_grid:authority_transport_omitted": (
        SUPPORT_AUTHORITY_SOURCE,
        "build_solution_authority",
        "expression",
        "process_grid_resolver",
        "None",
        2,
    ),
    "uniform_grid:pareto_transport_omitted": (
        SUPPORT_PRECONDITIONS_SOURCE,
        "_check_one_regimes_weights",
        "expression",
        "process_grid_resolver",
        "None",
        1,
    ),
    "uniform_grid:diagnostic_transport_omitted": (
        SUPPORT_DIAGNOSTICS_SOURCE,
        "_raise_at",
        "expression",
        "process_grid_resolver",
        "None",
        1,
    ),
    "uniform_grid:validation_transport_omitted": (
        SUPPORT_TRANSITION_CHECKS_SOURCE,
        "_ValidationSummary.state_action_space",
        "expression",
        "self.process_grid_resolver",
        "None",
        1,
    ),
}


_NORMAL_PROCESS_MUTATIONS = {
    "normal_grid:profile_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.supports",
        "expression",
        "type(spec) is NormalIIDProcess and not spec.gauss_hermite",
        "False",
        1,
    ),
    "normal_grid:quadrature_scope_broadened": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.supports",
        "expression",
        "not spec.gauss_hermite",
        "True",
        1,
    ),
    "normal_grid:fixed_binding_identity_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_binding_key",
        "expression",
        "_normal_fixed_identity(spec)",
        "()",
        1,
    ),
    "normal_grid:weak_array_identity_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_support_key",
        "expression",
        "getattr(value, 'weak_type', False)",
        "False",
        1,
    ),
    "normal_grid:weak_host_identity_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_support_key",
        "expression",
        "type(value) is float",
        "False",
        1,
    ),
    "normal_grid:temporary_roots_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids._snapshot",
        "expression",
        "(self.array_roots, temporary)",
        "(self.array_roots, ())",
        1,
    ),
    "normal_grid:fixed_parameter_promotion_changed": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_normal_parameters",
        "expression",
        "(name, getattr(spec, name))",
        "(name, np.asarray(getattr(spec, name), dtype=canonical_float_dtype()))",
        1,
    ),
    "normal_grid:fixed_bytes_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_normal_fixed_identity",
        "expression",
        "_parameter_bytes(value)",
        "None",
        1,
    ),
    "normal_grid:fixed_field_identity_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_normal_fixed_identity",
        "expression",
        "('mu', 'sigma', 'n_std')",
        "('mu', 'sigma')",
        1,
    ),
    "normal_grid:placed_parameter_owner_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids._produce_normal",
        "expression",
        "(placed,)",
        "()",
        1,
    ),
    "normal_grid:offset_owner_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids._produce_normal",
        "expression",
        "(*temporary, offset)",
        "temporary",
        1,
    ),
    "normal_grid:endpoint_owner_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids._produce_normal",
        "expression",
        "(*temporary, value)",
        "temporary",
        1,
    ),
    "normal_grid:lower_sign_changed": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_compute_normal_stage",
        "expression",
        "parameters['left'] - parameters['right']",
        "parameters['left'] + parameters['right']",
        1,
    ),
    "normal_grid:upper_sign_changed": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "_compute_normal_stage",
        "expression",
        "parameters['left'] + parameters['right']",
        "parameters['left'] - parameters['right']",
        1,
    ),
    "normal_grid:stage_identity_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids._produce",
        "expression",
        "frozendict({'n_points': n_points, 'stage': stage})",
        "frozendict({'n_points': n_points})",
        1,
    ),
    "normal_grid:stage_admission_bypassed": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.with_support",
        "expression",
        "self._produce_normal(parameters=complete, n_points=spec.n_points, required=required, live_footprint=live_footprint)",
        "spec.compute_gridpoints(**complete)",
        1,
    ),
}

# `normal_grid:failure_cleanup_omitted` is retired: the grids became a frozen value
# with no temporary-root field, so its injected read could only fail by attribute
# before any placement. The runtime test
# `test_failed_normal_stage_leaves_no_temporary_root_reachable` covers the property.
EXPECTED_NORMAL_PROCESS_MUTATION_COUNT = 16
EXPECTED_NORMAL_PROCESS_MUTATION_NAMES_SHA256 = (
    "fd2498c30e1fc74a519ad896b341883b680622991a4dec341b20aeed58df4ccd"
)


def normal_process_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Build normal stage, identity and temporary-ownership semantic controls."""
    return _callable_mutation_specs(
        repo_root=repo_root, mutations=_NORMAL_PROCESS_MUTATIONS
    )


def uniform_process_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Build named producer controls without altering either historical population."""
    return _callable_mutation_specs(
        repo_root=repo_root, mutations=_UNIFORM_PROCESS_MUTATIONS
    )


def action_grid_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Build the independent Cartesian preflight admission mutation population."""
    return _callable_mutation_specs(
        repo_root=repo_root, mutations=_ACTION_GRID_MUTATIONS
    )


_FEASIBILITY_MUTATIONS = {
    "feasibility:exact_count_dtype_narrowed": (
        FEASIBILITY_SOURCE,
        "get_feasibility_count_dtype",
        "expression",
        "np.dtype(np.int64 if jax.config.x64_enabled else np.int32)",
        "np.dtype(np.int32)",
        1,
    ),
    "feasibility:count_capacity_refusal_omitted": (
        FEASIBILITY_SOURCE,
        "_fail_if_feasibility_count_exceeds_capacity",
        "expression",
        "n_states > capacity",
        "False",
        1,
    ),
    "feasibility:summary_and_serial_owner_omitted": (
        INITIAL_CONDITIONS_SOURCE,
        "validate_simulation_inputs",
        "keyword",
        "memory",
        "None",
        10,
    ),
    "feasibility:joint_admission_bypassed": (
        INITIAL_CONDITIONS_SOURCE,
        "_admitted_feasibility_check",
        "expression",
        "memory is not None",
        "False",
        1,
    ),
    "feasibility:constant_admission_bypassed": (
        INITIAL_CONDITIONS_SOURCE,
        "_admitted_constant_feasibility",
        "expression",
        "memory is not None",
        "False",
        1,
    ),
    "feasibility:diagnostic_gather_and_predicates_unowned": (
        INITIAL_CONDITIONS_SOURCE,
        "_per_constraint_feasibility",
        "keyword",
        "memory",
        "None",
        3,
    ),
    "feasibility:placement_budget_omitted": (
        SIMULATION_MEMORY_SOURCE,
        "run_simulation_producer",
        "keyword",
        "budget_bytes",
        "None",
        2,
    ),
    "feasibility:live_owners_omitted": (
        SIMULATION_MEMORY_SOURCE,
        "run_simulation_producer",
        "expression",
        "max(external.values())",
        "0",
        1,
    ),
    "feasibility:concrete_inputs_closed_over": (
        SIMULATION_MEMORY_SOURCE,
        "run_simulation_producer",
        "expression",
        (
            "jax.tree.map(lambda value: jax.ShapeDtypeStruct("
            "value.shape, value.dtype, sharding=value.sharding, "
            "weak_type=getattr(value, 'weak_type', False)), placed)"
        ),
        "frozendict()",
        1,
    ),
    "feasibility:unprofiled_dispatch": (
        SIMULATION_MEMORY_SOURCE,
        "run_simulation_producer",
        "expression",
        "executable(**placed)",
        "function(**placed)",
        1,
    ),
    "feasibility:readiness_omitted": (
        SIMULATION_MEMORY_SOURCE,
        "run_simulation_producer",
        "expression",
        "jax.block_until_ready(result)",
        "None",
        1,
    ),
    "feasibility:result_lifetime_omitted": (
        SIMULATION_MEMORY_SOURCE,
        "run_simulation_producer",
        "expression",
        "memory.with_held(tree=result)",
        "memory",
        1,
    ),
    "feasibility:compiler_input_ownership_dropped": (
        SIMULATION_HOST_SOURCE,
        "_lower_operation",
        "keyword",
        "keep_unused",
        "False",
        2,
    ),
}


EXPECTED_FEASIBILITY_MUTATION_COUNT = 13
EXPECTED_FEASIBILITY_MUTATION_NAMES_SHA256 = (
    "208392a529de62cbaacf5f2300d1048b7cbbb3b3c48a58efb28cb326be1fd31f"
)


def feasibility_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Protect feasibility producers without changing historical control sets."""
    return _callable_mutation_specs(
        repo_root=repo_root, mutations=_FEASIBILITY_MUTATIONS
    )


_ALLOCATION_RESERVATION_MUTATIONS = {
    "allocation_reservation:temporary_omitted": (
        WORKSPACE_PLANNING_SOURCE,
        "CompilerMemoryRecord.allocation_bytes",
        "expression",
        "self.temporary_bytes",
        "0",
        1,
    ),
    "allocation_reservation:alias_added": (
        WORKSPACE_PLANNING_SOURCE,
        "CompilerMemoryRecord.allocation_bytes",
        "expression",
        "self.argument_bytes + self.output_bytes - self.alias_bytes",
        "self.argument_bytes + self.output_bytes + self.alias_bytes",
        1,
    ),
    "allocation_reservation:alias_bound_relaxed": (
        WORKSPACE_PLANNING_SOURCE,
        "CompilerMemoryRecord.__post_init__",
        "expression",
        "min(self.argument_bytes, self.output_bytes)",
        "max(self.argument_bytes, self.output_bytes)",
        1,
    ),
    "allocation_reservation:non_record_report_accepted": (
        WORKSPACE_PLANNING_SOURCE,
        "_compiler_memory_analysis",
        "expression",
        "not isinstance(report, CompilerMemoryReport)",
        "False",
        1,
    ),
    "allocation_reservation:missing_attribute_counter_zeroed": (
        WORKSPACE_PLANNING_SOURCE,
        "_allocation_record",
        "expression",
        "getattr(record, name)",
        "getattr(record, name, 0)",
        1,
    ),
    "allocation_reservation:host_space_ignored": (
        WORKSPACE_PLANNING_SOURCE,
        "_fail_if_host_allocations",
        "expression",
        'any(value for name, value in values.items() if name.startswith("host_"))',
        "False",
        1,
    ),
    "allocation_reservation:devices_summed": (
        WORKSPACE_PLANNING_SOURCE,
        "CompilerMemoryReservation.reservation_bytes",
        "expression",
        "max(record.reservation_bytes for record in self.records)",
        "sum(record.reservation_bytes for record in self.records)",
        1,
    ),
    "allocation_reservation:raw_peak_relabeled": (
        WORKSPACE_PLANNING_SOURCE,
        "CompilerMemoryReservation.peak_bytes",
        "expression",
        "record.peak_bytes",
        "record.reservation_bytes",
        1,
    ),
    "allocation_reservation:planner_peak_only": (
        WORKSPACE_PLANNING_SOURCE,
        "plan_workspace",
        "expression",
        "memory.reservation_bytes + candidate_resident",
        "memory.peak_bytes + candidate_resident",
        1,
    ),
    "allocation_reservation:chunk_peak_only": (
        "src/_lcm/simulation/chunk_planning.py",
        "_required_bytes",
        "expression",
        "stage.reservation_bytes",
        "stage.peak_bytes",
        1,
    ),
    "allocation_reservation:solve_wave_peak_only": (
        BACKWARD_INDUCTION_SOURCE,
        "_compile_all_functions",
        "expression",
        "cache.memory[lowering_key].reservation_bytes + resident",
        "cache.memory[lowering_key].peak_bytes + resident",
        1,
    ),
    "allocation_reservation:donation_variant_peak_only": (
        BACKWARD_INDUCTION_SOURCE,
        "_compile_all_functions",
        "expression",
        "cache.memory[key].reservation_bytes + variant_residency[key]",
        "cache.memory[key].peak_bytes + variant_residency[key]",
        1,
    ),
    "allocation_reservation:operation_cache_peak_only": (
        SIMULATION_HOST_SOURCE,
        "_operation_memory",
        "expression",
        "compiled.memory",
        "compiled.memory.peak_bytes",
        1,
    ),
}

# `allocation_reservation:runtime_peak_only` is retired: it substituted
# `compiler_peak_bytes`, which `runtime.py` never binds and which returns an `int`
# where a reservation is required, so the fault could only fail by name.
EXPECTED_ALLOCATION_RESERVATION_MUTATION_COUNT = 13
EXPECTED_ALLOCATION_RESERVATION_MUTATION_NAMES_SHA256 = (
    "1f2ec71b9f34d961fcaa86d7e63c7b5d9d267989aa7a503b74ab4ecfc62d80bd"
)


def allocation_reservation_mutation_specs(
    *, repo_root: Path
) -> dict[str, dict[str, str]]:
    """Keep represented-allocation controls separately identifiable."""
    return _callable_mutation_specs(
        repo_root=repo_root, mutations=_ALLOCATION_RESERVATION_MUTATIONS
    )


# The action-partitioned hard-max solve is its own corridor. GridSearch selects
# it only for an admitted request; the device-mapped kernel hands Q_and_F
# exactly its declared arguments and the planner-bound width; every device
# streams the contiguous run of whole blocks the layout assigns it, every block
# inside the scan as on the unpartitioned stream, with blocks it does not own
# and padded slots infeasible; the per-device hard-max accumulators, a single's
# or a household's, are gathered over the action axis and merged in ascending
# partition order with the exact law of their reduction. Shared stream helpers
# are pinned here too, at the digests the unpartitioned corridor pins them to,
# so the route is proved end to end; the household law is pinned with the
# collective reducer.
_ACTION_PARTITION_CONTRACTS = _contracts(
    {
        GRID_SEARCH_SOURCE: (
            "GridSearch.build_period_kernels",
            "_action_partition_mesh",
            "_classify_action_streaming",
            "_select_action_width_keyword",
            "_select_cell_width_keyword",
        ),
        MAX_Q_SOURCE: (
            "get_action_partitioned_max_Q_over_a",
            "_ActionPartitionedMaxQOverA.__call__",
            "_ActionPartitionedMaxQOverA._published",
            "_arguments_named",
            "_OnActionPartitionAxis.__call__",
            "_call_with_operands",
            "_get_extra_param_names",
            "_fail_if_action_width_keyword_collides",
        ),
        ACTION_STREAMING_SOURCE: (
            "build_partitioned_streaming_max_Q_over_a",
            "merge_partition_accumulators",
            "_merge_in_order",
            "_fail_if_not_positive_int",
            "ActionPartitionLayout.__post_init__",
            "ActionPartitionLayout.n_blocks",
            "ActionPartitionLayout.blocks_per_partition",
            "_PartitionedStreamingHardMax.__call__",
            "_PartitionedStreamingHardMax.local",
            "_evaluate_owned_block",
            "_evaluate_collective_block",
            "_household_objectives",
            "_validate_streaming_configuration",
            "_prepare_action_call",
            "_evaluate_block",
            "_evaluate_one_action",
            "_decode_action",
            "_validate_collective_block_Q_and_F",
            "_trace_block",
            "_empty_collective_reduction",
            "_empty_bound_status",
            "_empty_query_status",
            "_typed_like",
            "_scan_one_block",
            "_scan_bounded_blocks",
            "_add_block",
        ),
        COLLECTIVE_ACTION_REDUCTION_SOURCE: (
            "CollectiveHardMaxReduction.initialize",
            "CollectiveHardMaxReduction.add",
            "CollectiveHardMaxReduction.merge",
            "CollectiveHardMaxReduction.finalize",
            "_validate_block_shapes",
            "_winner",
        ),
    }
)


def _action_partition_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Pin the action-partitioned hard-max route independently of byte seals."""
    surface, callables = _ACTION_PARTITION_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="action-partitioned route", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append(
            "action-partitioned route: module bindings or kernel schemas changed"
        )
    return errors


# Each control seeds one defect into the action-partitioned hard-max route: the
# GridSearch selection, the device-mapped kernel, the contiguous block layout,
# the per-device stream, the accumulator exchange, and the ordered merge.
_ACTION_PARTITION_MUTATIONS = {
    "action_partition:merge_order_reversed": (
        ACTION_STREAMING_SOURCE,
        "_PartitionedStreamingHardMax.__call__",
        "expression",
        "merge_partition_accumulators(accumulators=gathered, order=tuple(range(self.n_partitions)))",
        "merge_partition_accumulators(accumulators=gathered, order=tuple(reversed(range(self.n_partitions))))",
        1,
    ),
    "action_partition:merge_starts_at_last_partition": (
        ACTION_STREAMING_SOURCE,
        "_merge_in_order",
        "expression",
        "order[0]",
        "order[-1]",
        1,
    ),
    "action_partition:merge_skips_last_partition": (
        ACTION_STREAMING_SOURCE,
        "_merge_in_order",
        "expression",
        "order[1:]",
        "order[1:-1]",
        1,
    ),
    "action_partition:elementwise_max_replaces_hard_max_merge": (
        ACTION_STREAMING_SOURCE,
        "_merge_in_order",
        "expression",
        (
            "reduction.merge(left=merged, right=jax.tree.map("
            "lambda leaf, index=partition: leaf[index], accumulators))"
        ),
        (
            "jax.tree.map(jnp.maximum, merged, jax.tree.map("
            "lambda leaf, index=partition: leaf[index], accumulators))"
        ),
        1,
    ),
    "action_partition:merged_accumulator_discarded": (
        ACTION_STREAMING_SOURCE,
        "_merge_in_order",
        "expression",
        "reduction.finalize(accumulator=merged)",
        (
            "reduction.finalize(accumulator=jax.tree.map("
            "lambda leaf: leaf[order[0]], accumulators))"
        ),
        1,
    ),
    "action_partition:local_only_reduce": (
        ACTION_STREAMING_SOURCE,
        "_PartitionedStreamingHardMax.__call__",
        "expression",
        (
            "merge_partition_accumulators(accumulators=gathered, "
            "order=tuple(range(self.n_partitions)))"
        ),
        "COLLECTIVE_HARD_MAX_REDUCTION.finalize(accumulator=local)",
        1,
    ),
    "action_partition:gather_replaced_by_local_copies": (
        ACTION_STREAMING_SOURCE,
        "_PartitionedStreamingHardMax.__call__",
        "expression",
        "jax.lax.all_gather(local, self.axis_name)",
        "jax.tree.map(lambda leaf: jnp.stack([leaf] * self.n_partitions), local)",
        1,
    ),
    "action_partition:partition_index_constant": (
        ACTION_STREAMING_SOURCE,
        "_PartitionedStreamingHardMax.__call__",
        "expression",
        "jax.lax.axis_index(self.axis_name).astype(jnp.int32)",
        "jnp.int32(0)",
        1,
    ),
    "action_partition:scan_starts_at_block_zero": (
        ACTION_STREAMING_SOURCE,
        "_PartitionedStreamingHardMax.local",
        "expression",
        "(_empty_collective_reduction(evaluate_block=evaluate_block), first_block_index)",
        "(_empty_collective_reduction(evaluate_block=evaluate_block), jnp.int32(0))",
        1,
    ),
    "action_partition:scan_skips_first_owned_block": (
        ACTION_STREAMING_SOURCE,
        "_PartitionedStreamingHardMax.local",
        "expression",
        "(_empty_collective_reduction(evaluate_block=evaluate_block), first_block_index)",
        "(_empty_collective_reduction(evaluate_block=evaluate_block), first_block_index + 1)",
        1,
    ),
    "action_partition:start_bound_off_by_one": (
        ACTION_STREAMING_SOURCE,
        "_PartitionedStreamingHardMax.local",
        "expression",
        "partition * n_blocks // self.n_partitions",
        "partition * n_blocks // self.n_partitions + 1",
        1,
    ),
    "action_partition:stop_bound_off_by_one": (
        ACTION_STREAMING_SOURCE,
        "_PartitionedStreamingHardMax.local",
        "expression",
        "(partition + 1) * n_blocks // self.n_partitions",
        "(partition + 1) * n_blocks // self.n_partitions - 1",
        1,
    ),
    "action_partition:padded_tail_admitted": (
        ACTION_STREAMING_SOURCE,
        "_PartitionedStreamingHardMax.local",
        "keyword",
        "n_actions",
        "n_actions + self.block_width",
        2,
    ),
    "action_partition:layout_block_count_floored": (
        ACTION_STREAMING_SOURCE,
        "ActionPartitionLayout.n_blocks",
        "expression",
        "-(-self.n_actions // self.block_width)",
        "self.n_actions // self.block_width",
        1,
    ),
    "action_partition:layout_run_length_floored": (
        ACTION_STREAMING_SOURCE,
        "ActionPartitionLayout.blocks_per_partition",
        "expression",
        "-(-self.n_blocks // self.n_partitions)",
        "self.n_blocks // self.n_partitions",
        1,
    ),
    "action_partition:unowned_blocks_admitted": (
        ACTION_STREAMING_SOURCE,
        "_evaluate_owned_block",
        "expression",
        "feasible & owned",
        "feasible",
        1,
    ),
    "action_partition:owned_upper_bound_inclusive": (
        ACTION_STREAMING_SOURCE,
        "_evaluate_owned_block",
        "expression",
        "block_index < stop_block_index",
        "block_index <= stop_block_index",
        1,
    ),
    "action_partition:partition_local_action_ids": (
        ACTION_STREAMING_SOURCE,
        "_evaluate_owned_block",
        "expression",
        "global_ids",
        "global_ids - global_ids[0]",
        1,
    ),
    "action_partition:kernel_ignores_planned_width": (
        MAX_Q_SOURCE,
        "_ActionPartitionedMaxQOverA.__call__",
        "keyword",
        "block_width",
        "1",
        1,
    ),
    "action_partition:q_arguments_unfiltered": (
        MAX_Q_SOURCE,
        "_ActionPartitionedMaxQOverA.__call__",
        "expression",
        "_arguments_named(self.q_and_f_arg_names, **states_actions_params)",
        "states_actions_params",
        1,
    ),
    "action_partition:kernel_partition_count_dropped": (
        MAX_Q_SOURCE,
        "get_action_partitioned_max_Q_over_a",
        "keyword",
        "n_partitions",
        "1",
        1,
    ),
    "action_partition:state_product_order_reversed": (
        MAX_Q_SOURCE,
        "get_action_partitioned_max_Q_over_a",
        "keyword",
        "variables",
        "tuple(reversed(state_names))",
        2,
    ),
    "action_partition:manual_axes_widened": (
        MAX_Q_SOURCE,
        "_OnActionPartitionAxis.__call__",
        "expression",
        "frozenset({ACTION_PARTITION_AXIS})",
        "frozenset(self.mesh.axis_names)",
        1,
    ),
    "action_partition:route_selection_bypassed": (
        GRID_SEARCH_SOURCE,
        "GridSearch.build_period_kernels",
        "expression",
        "action_partition_mesh is not None",
        "False",
        1,
    ),
    "action_partition:request_silently_ignored": (
        GRID_SEARCH_SOURCE,
        "_action_partition_mesh",
        "expression",
        "context.action_partitions == 1",
        "True",
        1,
    ),
    "action_partition:unstreamed_route_admitted": (
        GRID_SEARCH_SOURCE,
        "_action_partition_mesh",
        "expression",
        "action_streaming is not _ActionStreamingDisposition.STREAMED",
        "False",
        1,
    ),
    "action_partition:co_map_route_admitted": (
        GRID_SEARCH_SOURCE,
        "_action_partition_mesh",
        "expression",
        "bool(context.co_map_state_names)",
        "False",
        1,
    ),
}

EXPECTED_ACTION_PARTITION_MUTATION_COUNT = 27
EXPECTED_ACTION_PARTITION_MUTATION_NAMES_SHA256 = (
    "7becddb63e053d1785d2636cd9d80ef0f3c0078bf370f3f347f756641ec214ae"
)


def action_partition_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Build the action-partitioned hard-max route's mutation population."""
    return _callable_mutation_specs(
        repo_root=repo_root, mutations=_ACTION_PARTITION_MUTATIONS
    )


def _callable_mutation_specs(
    *, repo_root: Path, mutations: dict[str, tuple[str, str, str, str, str, int]]
) -> dict[str, dict[str, str]]:
    """Apply exact, named source mutations within one reviewed callable."""
    result: dict[str, dict[str, str]] = {}
    for name, (
        relative,
        qualname,
        kind,
        old,
        new,
        count,
    ) in mutations.items():
        source = (repo_root / relative).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=relative)
        if (
            relative == _NB_PRODUCER_SOURCE
            and qualname == "_IntervalWinnerStep.__call__"
        ):
            function = _select_interval_winner_call(
                tree=tree, checker=sys.modules[__name__]
            )
        elif "." in qualname:
            class_name, method_name = qualname.split(".", maxsplit=1)
            _, function = _method_definition(
                tree=tree, class_name=class_name, method_name=method_name
            )
        elif (
            relative == ASSOCIATED_SAVING_SOURCE
            and qualname in _ASSOCIATED_SAVING_OVERLOAD_COUNTS
        ):
            function = _associated_saving_implementation(tree=tree, name=qualname)
        elif (
            relative == _NB_PRODUCER_SOURCE and qualname in _NB_PRODUCER_OVERLOAD_COUNTS
        ):
            function = _nb_producer_implementation(tree=tree, name=qualname)
        else:
            function = _definition(tree=tree, name=qualname)
        replacement = ast.parse(new, mode="eval").body
        if kind == "keyword":
            matches = [
                node
                for node in ast.walk(function)
                if isinstance(node, ast.keyword) and node.arg == old
            ]
            if len(matches) != count:
                raise ValueError(
                    f"{name}: expected {count} keyword anchors, found {len(matches)}"
                )
            for keyword in matches:
                keyword.value = copy.deepcopy(replacement)
        elif kind == "before_assignment":
            matches = [
                index
                for index, statement in enumerate(function.body)
                if isinstance(statement, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == old
                    for target in statement.targets
                )
            ]
            if len(matches) != count:
                raise ValueError(
                    f"{name}: expected {count} assignment anchors, found {len(matches)}"
                )
            function.body.insert(matches[0], ast.Expr(value=replacement))
        else:
            expected = ast.dump(
                ast.parse(old, mode="eval").body, include_attributes=False
            )
            matches = [
                node
                for node in ast.walk(function)
                if isinstance(node, ast.expr)
                and ast.dump(node, include_attributes=False) == expected
            ]
            if len(matches) != count:
                raise ValueError(
                    f"{name}: expected {count} expression anchors, found {len(matches)}"
                )
            identities = {id(node) for node in matches}
            for parent in ast.walk(function):
                for attribute, value in ast.iter_fields(parent):
                    if isinstance(value, ast.AST) and id(value) in identities:
                        setattr(parent, attribute, copy.deepcopy(replacement))
                    elif isinstance(value, list):
                        setattr(
                            parent,
                            attribute,
                            [
                                copy.deepcopy(replacement)
                                if isinstance(item, ast.AST) and id(item) in identities
                                else item
                                for item in value
                            ],
                        )
        mutated = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
        ast.parse(mutated, filename=relative)
        result[name] = {"path": relative, "source": mutated}
    return result


_REVIEWED_PREFIX_MUTATIONS = {
    "reviewed_prefix:row_poison_not_legal": (
        "src/_lcm/egm/dcegm_query.py",
        "DCEGMQuery._read_at_floor_with_summary",
        "expression",
        "row.supported & ~row.invalid_numeric",
        "row.supported",
        1,
    ),
    "reviewed_prefix:inactive_poison_not_reduced": (
        "src/_lcm/egm/dcegm_query.py",
        "_blend_owned_rows",
        "expression",
        "jnp.any(active & result.invalid_numeric)",
        "jnp.any(result.invalid_numeric)",
        1,
    ),
    "reviewed_prefix:compact_corner_owner_retained": (
        "src/_lcm/egm/dcegm_query.py",
        "_read_compact_corner",
        "expression",
        "known & owned",
        "known",
        1,
    ),
    "reviewed_prefix:zero_passive_factor_dead": (
        "src/_lcm/egm/dcegm_query.py",
        "_passive_weights",
        "expression",
        "~is_represented_zero(axis_weights).reshape(shape)",
        "jnp.ones_like(axis_weights, dtype=jnp.bool_).reshape(shape)",
        1,
    ),
    "reviewed_prefix:product_jvp_keeps_other_factors": (
        "src/_lcm/egm/dcegm_query.py",
        "_factor_product_jvp",
        "expression",
        "_factor_product(others) * factor_tangents[index]",
        "factor_tangents[index]",
        1,
    ),
    "reviewed_prefix:prepared_floor_not_recomputed": (
        "src/_lcm/egm/dcegm_query.py",
        "DCEGMQuery.read_prepared",
        "keyword",
        "floor_state",
        "self.evaluate_floor(pool=pool)",
        1,
    ),
    "reviewed_prefix:row_link_same_owner": (
        "src/_lcm/egm/carry.py",
        "_read_owned_row_with_support",
        "expression",
        "pair_link & (data.owner_id[lower] == data.owner_id[upper])",
        "pair_link",
        1,
    ),
    "reviewed_prefix:economic_rows_stay_live": (
        "src/_lcm/egm/carry.py",
        "_read_owned_row_with_support",
        "expression",
        "finite | economic",
        "finite",
        1,
    ),
    "reviewed_prefix:associated_saving_not_value": (
        "src/_lcm/egm/carry.py",
        "_read_owned_channels",
        "expression",
        "read(fp=savings[indices])",
        "read(fp=value[indices])",
        1,
    ),
    "reviewed_prefix:floor_axes_not_row_axes": (
        "src/_lcm/egm/query_data.py",
        "select_query_data",
        "expression",
        "positions if floor_positions is None else floor_positions",
        "positions",
        1,
    ),
    "reviewed_prefix:literal_target_period_not_source": (
        "src/_lcm/solution/egm.py",
        "_LiteralDCResourceTransport._at_state",
        "expression",
        "jnp.int32(self.target_period)",
        "jnp.int32(0)",
        1,
    ),
    "reviewed_prefix:literal_resource_chain_once": (
        "src/_lcm/solution/egm.py",
        "_LiteralDCResourceTransport.__call__",
        "expression",
        "gradients * marginal_return",
        "marginal_return",
        1,
    ),
    "reviewed_prefix:literal_valuation_in_resources": (
        "src/_lcm/solution/egm.py",
        "_EGMCore._value_reconstructed_action",
        "expression",
        "resource_landing",
        "valuation_landing",
        1,
    ),
    "reviewed_prefix:inactive_flow_operand_safe": (
        "src/_lcm/solution/egm.py",
        "_EGMCore._value_reconstructed_action",
        "expression",
        "jnp.where(rescore, step.consumption, 1.0)",
        "step.consumption",
        1,
    ),
    "reviewed_prefix:same_child_slot_activity": (
        "src/_lcm/solution/egm.py",
        "_read_one_row_dc_child",
        "expression",
        "_reduce_one_query_status(status=status, active=activity)",
        (
            "_reduce_one_query_status(status=status, active=jnp.one"
            "s(liquid.shape, dtype=jnp.bool_))"
        ),
        1,
    ),
    "reviewed_prefix:literal_child_status_preserved": (
        "src/_lcm/egm/step_core.py",
        "_with_literal_child_status",
        "keyword",
        "query_status",
        "None",
        1,
    ),
    "reviewed_prefix:asset_child_status_preserved": (
        "src/_lcm/egm/asset_row.py",
        "_with_asset_child_status",
        "keyword",
        "query_status",
        "None",
        1,
    ),
    "reviewed_prefix:stochastic_dead_node_not_counted": (
        "src/_lcm/egm/continuation.py",
        "_WeightedNodeBlockFold.__call__",
        "keyword",
        "active",
        "jnp.ones_like(block_weights, dtype=jnp.bool_)",
        1,
    ),
    "reviewed_prefix:count_pair_order": (
        "src/_lcm/solution/feasibility.py",
        "_flatten_continuation_read_counts",
        "expression",
        "(status.below_first_live, status.eligible)",
        "(status.eligible, status.below_first_live)",
        1,
    ),
    "reviewed_prefix:optional_count_aux_inert": (
        "src/_lcm/solution/feasibility.py",
        "_flatten_bounded_result",
        "expression",
        "('continuation_read_counts', result.query_status is not None)",
        "(type(result), result.query_status is not None)",
        1,
    ),
    "reviewed_prefix:checked_exact_bool": (
        "src/_lcm/execution/core_program.py",
        "select_programs",
        "expression",
        "type(collect_continuation_read_counts) is not bool",
        "False",
        1,
    ),
    "reviewed_prefix:checked_same_labels": (
        "src/_lcm/execution/core_program.py",
        "_validate_checked_variant",
        "expression",
        "set(checked) != set(ordinary)",
        "False",
        1,
    ),
    "reviewed_prefix:checked_fixed_params_both": (
        "src/_lcm/execution/core_program.py",
        "bind_core_program_fixed_params",
        "expression",
        "functools.partial(variant.function, **params)",
        "variant.function",
        1,
    ),
    "reviewed_prefix:locator_exact_known_container": (
        "src/_lcm/execution/internal_outputs.py",
        "_select_path",
        "expression",
        "type(node) is BoundedResult and step == 'output'",
        "step == 'output'",
        1,
    ),
    "reviewed_prefix:dc_resources_not_identity": (
        "src/_lcm/egm/regime_introspection.py",
        "_get_child_resources",
        "expression",
        "_as_dcegm(user_regime) is not None",
        "False",
        1,
    ),
    "reviewed_prefix:canonical_combo_permutation": (
        "src/_lcm/egm/step.py",
        "_reorder_combo_axes",
        "expression",
        "jnp.transpose(arr, (*perm, *trailing))",
        "arr",
        1,
    ),
    "reviewed_prefix:dc_fixed_params_reach_pair": (
        "src/_lcm/solution/dcegm.py",
        "_DCEGMPeriodKernel.with_fixed_params",
        "expression",
        "bind_core_program_fixed_params(program=program, params=egm_fixed)",
        "program",
        1,
    ),
}


_REVIEWED_PREFIX_DIAGNOSTICS = {
    "reviewed_prefix:row_poison_not_legal": (
        "reviewed S04/S05 dependency: exact callable corridor 'DCEGM"
        "Query._read_at_floor_with_summary' changed"
    ),
    "reviewed_prefix:inactive_poison_not_reduced": (
        "reviewed S04/S05 dependency: exact callable corridor '_blend"
        "_owned_rows' changed"
    ),
    "reviewed_prefix:compact_corner_owner_retained": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_read_compact_corner' changed"
    ),
    "reviewed_prefix:zero_passive_factor_dead": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_passive_weights' changed"
    ),
    "reviewed_prefix:product_jvp_keeps_other_factors": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_factor_product_jvp' changed"
    ),
    "reviewed_prefix:prepared_floor_not_recomputed": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor 'DCEGMQuery.read_prepared' changed"
    ),
    "reviewed_prefix:row_link_same_owner": (
        "reviewed S04/S05 dependency: exact callable corridor '_read_"
        "owned_row_with_support' changed"
    ),
    "reviewed_prefix:economic_rows_stay_live": (
        "reviewed S04/S05 dependency: exact callable corridor '_read_"
        "owned_row_with_support' changed"
    ),
    "reviewed_prefix:associated_saving_not_value": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_read_owned_channels' changed"
    ),
    "reviewed_prefix:floor_axes_not_row_axes": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor 'select_query_data' changed"
    ),
    "reviewed_prefix:literal_target_period_not_source": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_LiteralDCResourceTransport._at_state' changed"
    ),
    "reviewed_prefix:literal_resource_chain_once": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_LiteralDCResourceTransport.__call__' changed"
    ),
    "reviewed_prefix:literal_valuation_in_resources": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_EGMCore._value_reconstructed_action' changed"
    ),
    "reviewed_prefix:inactive_flow_operand_safe": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_EGMCore._value_reconstructed_action' changed"
    ),
    "reviewed_prefix:same_child_slot_activity": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_read_one_row_dc_child' changed"
    ),
    "reviewed_prefix:literal_child_status_preserved": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_with_literal_child_status' changed"
    ),
    "reviewed_prefix:asset_child_status_preserved": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_with_asset_child_status' changed"
    ),
    "reviewed_prefix:stochastic_dead_node_not_counted": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_WeightedNodeBlockFold.__call__' changed"
    ),
    "reviewed_prefix:count_pair_order": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_flatten_continuation_read_counts' changed"
    ),
    "reviewed_prefix:optional_count_aux_inert": (
        "S02 query/status dependency: "
        "exact callable corridor '_flatten_bounded_result' changed"
    ),
    "reviewed_prefix:checked_exact_bool": (
        "core-program provider-to-resolver transport: "
        "exact callable corridor 'select_programs' changed"
    ),
    "reviewed_prefix:checked_same_labels": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_validate_checked_variant' changed"
    ),
    "reviewed_prefix:checked_fixed_params_both": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor 'bind_core_program_fixed_params' changed"
    ),
    "reviewed_prefix:locator_exact_known_container": (
        "reviewed S04/S05 dependency: exact callable corridor '_select_path' changed"
    ),
    "reviewed_prefix:dc_resources_not_identity": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_get_child_resources' changed"
    ),
    "reviewed_prefix:canonical_combo_permutation": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_reorder_combo_axes' changed"
    ),
    "reviewed_prefix:dc_fixed_params_reach_pair": (
        "reviewed S04/S05 dependency: "
        "exact callable corridor '_DCEGMPeriodKernel.with_fixed_params' changed"
    ),
    "reviewed_prefix:model_authority_immutable": (
        "reviewed S04/S05 dependency: "
        "src/_lcm/egm/dcegm_query_model.py declaration surface changed"
    ),
}


_REVIEWED_PREFIX_SOURCE_MUTATIONS = {
    "reviewed_prefix:model_authority_immutable": (
        "src/_lcm/egm/dcegm_query_model.py",
        "@dataclass(frozen=True, kw_only=True)",
        "@dataclass(frozen=False, kw_only=True)",
    ),
}

EXPECTED_REVIEWED_PREFIX_MUTATION_COUNT = 28
EXPECTED_REVIEWED_PREFIX_MUTATION_NAMES_SHA256 = (
    "71a70a218ef33bcd2ac4506902d63d3a4fb1f5a51a021a56cb4ccc9f691726cf"
)


def reviewed_prefix_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Build controls for owned row mathematics and immutable model transport."""
    specs = _callable_mutation_specs(
        repo_root=repo_root, mutations=_REVIEWED_PREFIX_MUTATIONS
    )
    for name, (relative, old, new) in _REVIEWED_PREFIX_SOURCE_MUTATIONS.items():
        source = (repo_root / relative).read_text(encoding="utf-8")
        if source.count(old) != 1:
            raise ValueError(f"{name}: expected one exact declaration anchor")
        specs[name] = {"path": relative, "source": source.replace(old, new, 1)}
    return specs


EXPECTED_S03_SCALAR_MUTATION_COUNT = 63
EXPECTED_S03_SCALAR_MUTATION_NAMES_SHA256 = (
    "f19331ed9f674e0ac9b5ad472f553b0468981a77b7a2ba736837400ce28d6034"
)


def s03_scalar_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Build separate named helper-body controls for the scalar-query corridor."""
    specs = {}
    for relative, (_, callables) in _S03_SCALAR_CONTRACTS.items():
        original = (repo_root / relative).read_text(encoding="utf-8")
        for qualname in callables:
            tree = ast.parse(original, filename=relative)
            if "." in qualname:
                class_name, method_name = qualname.split(".", maxsplit=1)
                _, function = _method_definition(
                    tree=tree, class_name=class_name, method_name=method_name
                )
            else:
                function = _definition(tree=tree, name=qualname)
            function.body = ast.parse("return None").body
            mutated = ast.unparse(tree) + "\n"
            if mutated == original:
                raise ValueError(f"S03 helper mutation did not change {qualname}")
            specs[f"s03_scalar:{relative}:{qualname}"] = {
                "path": relative,
                "source": mutated,
            }
    return specs


_OWNED_QUERY_HELPER_MUTATIONS = {
    "owned_query_status:pickle_wrong_record": (
        "src/_lcm/solution/feasibility.py",
        "QueryInputStatus.__reduce__",
        "expression",
        "_unflatten_query_input_status",
        "_unflatten_bound_status",
        1,
    ),
    "owned_query_status:flatten_floor_grid_swapped": (
        "src/_lcm/solution/feasibility.py",
        "_flatten_query_input_status",
        "expression",
        "tuple(status)",
        "(status.invalid_shifted_grid, status.nonfinite_floor, status.coverage_missing)",
        1,
    ),
    "owned_query_status:keyed_flatten_floor_grid_swapped": (
        "src/_lcm/solution/feasibility.py",
        "_flatten_query_input_status_with_keys",
        "expression",
        "zip(QueryInputStatus._fields, status, strict=True)",
        "zip(QueryInputStatus._fields, (status.invalid_shifted_grid, status.nonfinite_floor, status.coverage_missing), strict=True)",
        1,
    ),
    "owned_query_status:unflatten_floor_grid_swapped": (
        "src/_lcm/solution/feasibility.py",
        "_unflatten_query_input_status",
        "expression",
        "tuple.__new__(QueryInputStatus, leaves)",
        "tuple.__new__(QueryInputStatus, (leaves[1], leaves[0], leaves[2]))",
        1,
    ),
    "owned_query_status:reducer_inactive_lanes": (
        "src/_lcm/solution/feasibility.py",
        "reduce_query_input_status",
        "expression",
        "active & flag",
        "~active & flag",
        1,
    ),
    "owned_query_status:merge_requires_both_windows": (
        "src/_lcm/solution/feasibility.py",
        "merge_query_input_status",
        "expression",
        "a | b",
        "a & b",
        1,
    ),
    "owned_query_status:validator_arithmetic_gate_removed": (
        "src/_lcm/solution/feasibility.py",
        "validate_query_input_status",
        "expression",
        "nonfinite or invalid_grid",
        "False",
        1,
    ),
    "owned_query_status:validator_coverage_gate_removed": (
        "src/_lcm/solution/feasibility.py",
        "validate_query_input_status",
        "expression",
        "missing",
        "False",
        1,
    ),
    "owned_query_status:block_slot_count_ignored": (
        "src/_lcm/solution/backward_induction.py",
        "_query_block_status",
        "expression",
        "len(statuses or ()) != n_query_slots",
        "False",
        1,
    ),
    "owned_query_authority:topology_schema_not_checked": (
        "src/_lcm/continuation.py",
        "EGMRowTopologySpec.__post_init__",
        "expression",
        "self.schema_version != 1",
        "False",
        1,
    ),
    "owned_query_authority:topology_exact_type_not_checked": (
        "src/_lcm/continuation.py",
        "_validate_row_topology",
        "expression",
        "type(topology) is not EGMRowTopologySpec",
        "False",
        1,
    ),
    "owned_query_authority:topology_authority_not_compared": (
        "src/_lcm/continuation.py",
        "_validate_row_topology_authority",
        "expression",
        "not same",
        "False",
        1,
    ),
    "owned_query_authority:dc_later_periods_omitted": (
        "src/_lcm/regime_building/processing.py",
        "_prepare_dcegm_query_models",
        "keyword",
        "target_periods",
        "(periods[0],)",
        1,
    ),
}

_OWNED_QUERY_PRIORITY_MUTATION = (
    "owned_query_status:validator_coverage_before_arithmetic"
)
EXPECTED_OWNED_QUERY_HELPER_MUTATION_COUNT = 14
EXPECTED_OWNED_QUERY_HELPER_MUTATION_NAMES_SHA256 = (
    "0a4bd8a9400c984913740b6e58ac399e660bb5b39c41d1b6b2580388d196cb07"
)


def owned_query_helper_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Build separate body controls for owned query integrity and authority."""
    specs = _callable_mutation_specs(
        repo_root=repo_root, mutations=_OWNED_QUERY_HELPER_MUTATIONS
    )
    relative = "src/_lcm/solution/feasibility.py"
    tree = ast.parse((repo_root / relative).read_text(encoding="utf-8"))
    function = _definition(tree=tree, name="validate_query_input_status")
    loop_indices = [
        index
        for index, statement in enumerate(function.body)
        if isinstance(statement, ast.For)
    ]
    if len(loop_indices) != 2:
        raise ValueError("Query integrity priority requires exactly two owned loops.")
    first, second = loop_indices
    function.body[first], function.body[second] = (
        function.body[second],
        function.body[first],
    )
    specs[_OWNED_QUERY_PRIORITY_MUTATION] = {
        "path": relative,
        "source": ast.unparse(tree) + "\n",
    }
    return specs


_CHILD_FAILURE_MUTATIONS = {
    "owned_child_status:never_detected": False,
    "owned_child_status:always_detected": True,
}
EXPECTED_CHILD_FAILURE_MUTATION_COUNT = 2
EXPECTED_CHILD_FAILURE_MUTATION_NAMES_SHA256 = (
    "cfbf4195d3fb235d7ccec0a05d7d79712581053207d0ec36cfaeffaa9592b5df"
)


def child_failure_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Build separate controls for mandatory-child and clean-coverage precedence."""
    relative = "src/_lcm/solution/egm.py"
    original = (repo_root / relative).read_text(encoding="utf-8")
    specs = {}
    for name, failure in _CHILD_FAILURE_MUTATIONS.items():
        tree = ast.parse(original, filename=relative)
        function = _definition(tree=tree, name="_has_mandatory_child_failure")
        original_body = tuple(_ast_key(statement) for statement in function.body)
        function.body = [ast.Return(value=ast.Constant(value=failure))]
        if tuple(_ast_key(statement) for statement in function.body) == original_body:
            raise ValueError(f"Child failure mutation did not change {name}")
        specs[name] = {
            "path": relative,
            "source": ast.unparse(ast.fix_missing_locations(tree)) + "\n",
        }
    return specs


def supplemental_direct_flow_mutation_specs(
    *, repo_root: Path
) -> dict[str, dict[str, str]]:
    """Build explicit source controls outside the pinned compatibility registry."""
    specs = {}
    for name, (relative, old, new) in _SUPPLEMENTAL_SOURCE_MUTATIONS.items():
        original = (repo_root / relative).read_text(encoding="utf-8")
        if original.count(old) != 1 or old == new:
            raise ValueError(f"{name}: supplemental mutation anchor is not unique")
        mutated = original.replace(old, new)
        ast.parse(mutated, filename=relative)
        specs[name] = {"path": relative, "source": mutated}
    specs.update(
        _callable_mutation_specs(repo_root=repo_root, mutations=_S02_HELPER_MUTATIONS)
    )
    return specs


_ASSOCIATED_SAVING_MUTATIONS = {
    "associated_saving:endpoint_original_ordinates": (
        "src/_lcm/egm/upper_envelope/query.py",
        "_savings_link_endpoints",
        "expression",
        "candidate_savings[1:]",
        "candidate_savings[:-1]",
        1,
    ),
    "associated_saving:exact_same_selected_column": (
        "src/_lcm/egm/upper_envelope/query.py",
        "_envelope_exact",
        "expression",
        "take(column=savings_endpoints[0])",
        "take(column=links.left_policy)",
        1,
    ),
    "associated_saving:exact_status_coupled": (
        "src/_lcm/egm/upper_envelope/query.py",
        "_envelope_exact",
        "expression",
        "coupled_status | savings_status",
        "coupled_status",
        1,
    ),
    "associated_saving:ordinary_block_endpoint": (
        "src/_lcm/egm/upper_envelope/query.py",
        "_ordinary_block_best",
        "expression",
        "block[:, 9]",
        "block[:, 8]",
        1,
    ),
    "associated_saving:ordinary_payload_take": (
        "src/_lcm/egm/upper_envelope/query.py",
        "_ordinary_block_step",
        "expression",
        "jnp.where(take, offered_channel, standing_channel)",
        "offered_channel",
        1,
    ),
    "associated_saving:stream_endpoint_pairs": (
        "src/_lcm/egm/upper_envelope/query.py",
        "merge_envelope_winner",
        "expression",
        "zip(savings_held[1:], savings_links, strict=True)",
        "zip(savings_held[1:][::-1], savings_links[::-1], strict=True)",
        1,
    ),
    "associated_saving:descending_and_point_owner": (
        "src/_lcm/egm/upper_envelope/query.py",
        "_endpoint_order",
        "expression",
        "(lower, jnp.where(zero_width, lower, upper))",
        "(flat_left, flat_right)",
        1,
    ),
    "associated_saving:legacy_absence_shape": (
        "src/_lcm/egm/upper_envelope/query.py",
        "empty_envelope_winner",
        "expression",
        "retain_savings",
        "True",
        1,
    ),
}

_ASSOCIATED_SAVING_DIAGNOSTICS = {
    "associated_saving:endpoint_original_ordinates": "associated saving dependency: exact callable corridor '_savings_link_endpoints' changed",
    "associated_saving:exact_same_selected_column": "associated saving dependency: exact callable corridor '_envelope_exact' changed",
    "associated_saving:exact_status_coupled": "associated saving dependency: exact callable corridor '_envelope_exact' changed",
    "associated_saving:ordinary_block_endpoint": "associated saving dependency: exact callable corridor '_ordinary_block_best' changed",
    "associated_saving:ordinary_payload_take": "associated saving dependency: exact callable corridor '_ordinary_block_step' changed",
    "associated_saving:stream_endpoint_pairs": "associated saving dependency: exact callable corridor 'merge_envelope_winner' changed",
    "associated_saving:descending_and_point_owner": "associated saving dependency: exact callable corridor '_endpoint_order' changed",
    "associated_saving:legacy_absence_shape": "associated saving dependency: exact callable corridor 'empty_envelope_winner' changed",
}

EXPECTED_ASSOCIATED_SAVING_MUTATION_COUNT = 8
EXPECTED_ASSOCIATED_SAVING_MUTATION_NAMES_SHA256 = (
    "10413feac535a08f59a86aff734259d02f0b8b7e5ea609ecf41c32060402897a"
)


def associated_saving_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Build the eight exact original-saving association controls."""
    return _callable_mutation_specs(
        repo_root=repo_root, mutations=_ASSOCIATED_SAVING_MUTATIONS
    )


def direct_flow_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Return the pinned candidate-transport mutation registry."""
    root = repo_root.resolve()
    max_source = (root / MAX_Q_SOURCE).read_text(encoding="utf-8")
    argmax_source = (root / ARGMAX_SOURCE).read_text(encoding="utf-8")
    collective_source = (root / COLLECTIVE_SOURCE).read_text(encoding="utf-8")
    logsum_source = (root / LOGSUM_SOURCE).read_text(encoding="utf-8")
    grid_source = (root / GRID_SEARCH_SOURCE).read_text(encoding="utf-8")
    core_program_source = (root / CORE_PROGRAM_SOURCE).read_text(encoding="utf-8")
    output_layout_source = (root / OUTPUT_LAYOUT_SOURCE).read_text(encoding="utf-8")
    value_transfer_source = (root / VALUE_TRANSFER_SOURCE).read_text(encoding="utf-8")
    footprint_source = (root / FOOTPRINT_SOURCE).read_text(encoding="utf-8")
    internal_outputs_source = (root / INTERNAL_OUTPUTS_SOURCE).read_text(
        encoding="utf-8"
    )
    action_streaming_source = (root / ACTION_STREAMING_SOURCE).read_text(
        encoding="utf-8"
    )
    action_reduction_source = (root / ACTION_REDUCTION_SOURCE).read_text(
        encoding="utf-8"
    )
    collective_action_reduction_source = (
        root / COLLECTIVE_ACTION_REDUCTION_SOURCE
    ).read_text(encoding="utf-8")
    processing_source = (root / PROCESSING_SOURCE).read_text(encoding="utf-8")
    dispatchers_source = (root / DISPATCHERS_SOURCE).read_text(encoding="utf-8")
    functools_source = (root / FUNCTOOLS_SOURCE).read_text(encoding="utf-8")
    containers_source = (root / CONTAINERS_SOURCE).read_text(encoding="utf-8")
    zero_safe_source = (root / ZERO_SAFE_SOURCE).read_text(encoding="utf-8")
    probability_source = (root / PROBABILITY_SOURCE).read_text(encoding="utf-8")
    engine_source = (root / ENGINE_SOURCE).read_text(encoding="utf-8")
    state_action_space_source = (root / STATE_ACTION_SPACE_SOURCE).read_text(
        encoding="utf-8"
    )
    simulation_source = (root / SIMULATION_SOURCE).read_text(encoding="utf-8")
    simulation_transitions_source = (root / SIMULATION_TRANSITIONS_SOURCE).read_text(
        encoding="utf-8"
    )
    simulation_compile_source = (root / SIMULATION_COMPILE_SOURCE).read_text(
        encoding="utf-8"
    )
    simulation_programs_source = (root / SIMULATION_PROGRAMS_SOURCE).read_text(
        encoding="utf-8"
    )
    simulation_program_types_source = (
        root / SIMULATION_PROGRAM_TYPES_SOURCE
    ).read_text(encoding="utf-8")
    simulation_runtime_source = (root / SIMULATION_RUNTIME_SOURCE).read_text(
        encoding="utf-8"
    )
    model_source = (root / MODEL_SOURCE).read_text(encoding="utf-8")
    solver_api_source = (root / SOLVER_API_SOURCE).read_text(encoding="utf-8")
    backward_induction_source = (root / BACKWARD_INDUCTION_SOURCE).read_text(
        encoding="utf-8"
    )
    period_replay_source = (root / PERIOD_REPLAY_SOURCE).read_text(encoding="utf-8")
    initial_conditions_source = (root / INITIAL_CONDITIONS_SOURCE).read_text(
        encoding="utf-8"
    )
    result_source = (root / RESULT_SOURCE).read_text(encoding="utf-8")
    result_dataframe_source = (root / RESULT_DATAFRAME_SOURCE).read_text(
        encoding="utf-8"
    )
    result_metadata_source = (root / RESULT_METADATA_SOURCE).read_text(encoding="utf-8")
    additional_targets_source = (root / ADDITIONAL_TARGETS_SOURCE).read_text(
        encoding="utf-8"
    )
    simulation_random_source = (root / SIMULATION_RANDOM_SOURCE).read_text(
        encoding="utf-8"
    )
    fold_zero_safe_source = (root / FOLD_ZERO_SAFE_SOURCE).read_text(encoding="utf-8")
    solution_contract_source = (root / SOLUTION_CONTRACT_SOURCE).read_text(
        encoding="utf-8"
    )
    grids_init_source = (root / GRIDS_INIT_SOURCE).read_text(encoding="utf-8")
    grid_base_source = (root / GRID_BASE_SOURCE).read_text(encoding="utf-8")
    grid_coordinates_source = (root / GRID_COORDINATES_SOURCE).read_text(
        encoding="utf-8"
    )
    discrete_grid_source = (root / DISCRETE_GRID_SOURCE).read_text(encoding="utf-8")
    continuous_grid_source = (root / CONTINUOUS_GRID_SOURCE).read_text(encoding="utf-8")
    piecewise_grid_source = (root / PIECEWISE_GRID_SOURCE).read_text(encoding="utf-8")
    processes_init_source = (root / PROCESSES_INIT_SOURCE).read_text(encoding="utf-8")
    process_base_source = (root / PROCESS_BASE_SOURCE).read_text(encoding="utf-8")
    process_ar1_source = (root / PROCESS_AR1_SOURCE).read_text(encoding="utf-8")
    process_ar1_on_nodes_source = (root / PROCESS_AR1_ON_NODES_SOURCE).read_text(
        encoding="utf-8"
    )
    lcm_grids_source = (root / LCM_GRIDS_SOURCE).read_text(encoding="utf-8")
    lcm_state_conditioned_source = (root / LCM_STATE_CONDITIONED_SOURCE).read_text(
        encoding="utf-8"
    )
    lcm_processes_source = (root / LCM_PROCESSES_SOURCE).read_text(encoding="utf-8")
    variables_source = (root / VARIABLES_SOURCE).read_text(encoding="utf-8")
    params_regime_template_source = (root / PARAMS_REGIME_TEMPLATE_SOURCE).read_text(
        encoding="utf-8"
    )
    params_processing_source = (root / PARAMS_PROCESSING_SOURCE).read_text(
        encoding="utf-8"
    )
    dtypes_source = (root / DTYPES_SOURCE).read_text(encoding="utf-8")
    lcm_typing_source = (root / LCM_TYPING_SOURCE).read_text(encoding="utf-8")
    namespace_source = (root / NAMESPACE_SOURCE).read_text(encoding="utf-8")
    pandas_utils_source = (root / PANDAS_UTILS_SOURCE).read_text(encoding="utf-8")
    model_processing_source = (root / MODEL_PROCESSING_SOURCE).read_text(
        encoding="utf-8"
    )
    specs: dict[str, dict[str, str]] = {
        name: {"path": MAX_Q_SOURCE, "source": mutated}
        for name, mutated in direct_flow_mutations(max_source).items()
    }

    def replace_once(*, source: SourceText, old: str, new: str, label: str) -> str:
        if source.count(old) != 1:
            raise ValueError(
                f"{label}: expected one mutation marker, found {source.count(old)}"
            )
        return source.replace(old, new, 1)

    feasibility_source = (root / FEASIBILITY_SOURCE).read_text(encoding="utf-8")
    specs["feasibility_summary:published_value_changed"] = {
        "path": FEASIBILITY_SOURCE,
        "source": replace_once(
            source=feasibility_source,
            old="output: CountedGridSearchOutput = (value, empty_count, other_inf_count)",
            new="output: CountedGridSearchOutput = (-value, empty_count, other_inf_count)",
            label="feasibility summary unchanged value",
        ),
    }
    specs["feasibility_summary:empty_count_reversed"] = {
        "path": FEASIBILITY_SOURCE,
        "source": replace_once(
            source=feasibility_source,
            old="empty_count = jnp.sum(empty, dtype=count_dtype)",
            new="empty_count = jnp.sum(~empty, dtype=count_dtype)",
            label="feasibility summary native count",
        ),
    }

    grid_cases = {
        "caller_solve:action_names_slice": replace_once(
            source=grid_source,
            old='                    "action_names": action_names,',
            new='                    "action_names": action_names[:-1],',
            label="solve caller action names",
        ),
        "caller_solve:wrong_discrete_axis_count": replace_once(
            source=grid_source,
            old=(
                "        n_discrete_action_axes = "
                "len(context.state_action_space.discrete_actions)\n"
            ),
            new=(
                "        n_discrete_action_axes = max(\n"
                "            0, len(context.state_action_space.discrete_actions) - 1\n"
                "        )\n"
            ),
            label="solve caller axis count",
        ),
        "caller_solve:taste_flag_disabled": replace_once(
            source=grid_source,
            old="                            has_taste_shocks=context.has_taste_shocks,",
            new="                            has_taste_shocks=False,",
            label="solve caller taste flag",
        ),
        "caller_solve:published_empty_mapping": replace_once(
            source=grid_source,
            old="            period_kernels=frozendict(result),",
            new="            period_kernels=frozendict({}),",
            label="solve caller publication",
        ),
        "native_graph:function_wrapped": replace_once(
            source=grid_source,
            old="                function=program_functions[q_id],",
            new=(
                "                function=lambda **kwargs: "
                "program_functions[q_id](**kwargs),"
            ),
            label="native graph function authority",
        ),
        "native_graph:argument_builder_wrapped": replace_once(
            source=grid_source,
            old="                argument_builder=argument_builder,",
            new=(
                "                argument_builder=lambda context: argument_builder(context),"
            ),
            label="native graph argument-builder authority",
        ),
        "native_graph:requirements_erased": replace_once(
            source=grid_source,
            old="                requirements=requirements,",
            new="                requirements=CoreExecutionRequirements(),",
            label="native graph requirements authority",
        ),
        "native_graph:planned_disposition_forced_dense": replace_once(
            source=grid_source,
            old=(
                "                    CoreExecutionDisposition.PLANNED\n"
                "                    if requires_plan"
            ),
            new=(
                "                    CoreExecutionDisposition.DENSE\n"
                "                    if requires_plan"
            ),
            label="native graph disposition authority",
        ),
        "native_graph:dense_reason_erased": replace_once(
            source=grid_source,
            old=(
                "                disposition_reason=(None if requires_plan else "
                "action_streaming.value),"
            ),
            new="                disposition_reason=None,",
            label="native graph disposition-reason authority",
        ),
        "native_graph:donation_candidates_changed": replace_once(
            source=grid_source,
            old="                donation_candidates=(),",
            new='                donation_candidates=("next_regime_to_V_arr",),',
            label="native graph donation authority",
        ),
        "native_graph:duplicate_legacy_cores_authority": _insert_before_nth(
            text=grid_source,
            marker="    def core_programs(self) -> frozendict[str, CoreProgram]:",
            insertion=(
                "    def cores(self) -> Mapping[str, Callable]:\n"
                '        return frozendict({"main": '
                'self._core_programs["main"].function})\n\n'
            ),
            occurrence=1,
        ),
        "native_graph:duplicate_legacy_builder_authority": _insert_before_nth(
            text=grid_source,
            marker="    def core_programs(self) -> frozendict[str, CoreProgram]:",
            insertion=(
                "    def build_lower_args(self, *, core_key: str, **kwargs: object) "
                "-> Mapping[str, object]:\n"
                "        return kwargs\n\n"
            ),
            occurrence=1,
        ),
        "native_graph:duplicate_core_authority": _insert_before_nth(
            text=grid_source,
            marker="    def core_programs(self) -> frozendict[str, CoreProgram]:",
            insertion=(
                "    @property\n"
                "    def core(self) -> Callable:\n"
                '        return self._core_programs["main"].function\n\n'
            ),
            occurrence=1,
        ),
        "native_graph:duplicate_unwrapped_core_authority": _insert_before_nth(
            text=grid_source,
            marker="    def core_programs(self) -> frozendict[str, CoreProgram]:",
            insertion=(
                "    @property\n"
                "    def unwrapped_core(self) -> Callable:\n"
                '        return self._core_programs["main"].function\n\n'
            ),
            occurrence=1,
        ),
        "native_graph:duplicate_streamed_core_authority": _insert_before_nth(
            text=grid_source,
            marker="    def core_programs(self) -> frozendict[str, CoreProgram]:",
            insertion=(
                "    @property\n"
                "    def streamed_core(self) -> Callable:\n"
                '        return self._core_programs["main"].function\n\n'
            ),
            occurrence=1,
        ),
        "native_graph:program_name_rebound": replace_once(
            source=grid_source,
            old='                name="main",',
            new='                name="alternate",',
            label="native graph program name",
        ),
        "native_graph:mapping_key_rebound": replace_once(
            source=grid_source,
            old='_core_programs=frozendict({"main": program})',
            new='_core_programs=frozendict({"alternate": program})',
            label="native graph mapping key",
        ),
        "native_graph:published_mapping_filtered": replace_once(
            source=grid_source,
            old="        return self._core_programs",
            new="        return candidate_filter(self._core_programs)",
            label="native graph publication",
        ),
        "native_builder:next_values_filtered": replace_once(
            source=grid_source,
            old="        raw_next_regime_to_V_arr = next_regime_to_V_arr",
            new=(
                "        raw_next_regime_to_V_arr = "
                "candidate_filter(next_regime_to_V_arr)"
            ),
            label="shared builder next-value identity",
        ),
        "native_builder:period_shifted": replace_once(
            source=grid_source,
            old='            "period": jnp.int32(context.period),',
            new='            "period": jnp.int32(context.period + 1),',
            label="shared builder period",
        ),
        "native_builder:runtime_bypasses_declared_builder": replace_once(
            source=grid_source,
            old="        arguments = program.argument_builder(",
            new="        arguments = candidate_filter(program.argument_builder)(",
            label="runtime shared builder",
        ),
        "native_graph:fixed_function_filtered": replace_once(
            source=grid_source,
            old="            function=functools.partial(program.function, **regime_fixed),",
            new=(
                "            function=candidate_filter("
                "functools.partial(program.function, **regime_fixed)),"
            ),
            label="fixed native function identity",
        ),
        "streaming_dispatch:bypass_compiled_core": replace_once(
            source=grid_source,
            old="        out = compiled_cores[core_key](**arguments)",
            new="        out = program.function(**arguments)",
            label="native compiled dispatch",
        ),
        "caller_solve:published_value_filtered": replace_once(
            source=grid_source,
            old=(
                '            value=cast("FloatND", V_arr),\n'
                "            current_iid_invalid=current_iid_invalid,\n"
            ),
            new=(
                '            value=candidate_filter(cast("FloatND", V_arr)),\n'
                "            current_iid_invalid=current_iid_invalid,\n"
            ),
            label="solve caller value publication",
        ),
        "streaming_provider:action_names_slice": replace_once(
            source=grid_source,
            old="                            coordinate_names=action_names,",
            new="                            coordinate_names=action_names[:-1],",
            label="streamed provider action names",
        ),
        "streaming_provider:action_extents_slice": replace_once(
            source=grid_source,
            old="                            coordinate_extents=action_extents,",
            new="                            coordinate_extents=action_extents[:-1],",
            label="streamed provider action extents",
        ),
        "streaming_width_selector:suffix_search_truncated": replace_once(
            source=grid_source,
            old="    while candidate in occupied:",
            new="    if candidate in occupied:",
            label="streamed width-keyword suffix search",
        ),
        "streaming_width_selector:flat_params_omitted": replace_once(
            source=grid_source,
            old="    occupied.update(context.flat_param_names)",
            new="    occupied.update(())",
            label="streamed width-keyword flat-parameter namespace",
        ),
        "streaming_width_selector:q_arguments_omitted": replace_once(
            source=grid_source,
            old="        occupied.update(inspect.signature(Q_and_F).parameters)",
            new="        occupied.update(())",
            label="streamed width-keyword Q argument namespace",
        ),
        "streaming_width_selector:pareto_params_omitted": replace_once(
            source=grid_source,
            old="    occupied.update(context.pareto_weights.param_names)",
            new="    occupied.update(())",
            label="streamed width-keyword Pareto namespace",
        ),
        "streaming_width_transport:streamed_function_keyword_desynchronized": _replace_nth(
            text=grid_source,
            marker="                        action_width_keyword=action_width_keyword,",
            replacement="                        action_width_keyword=_ACTION_WIDTH_KEYWORD,",
            occurrence=1,
        ),
        "streaming_width_transport:core_program_keyword_desynchronized": replace_once(
            source=grid_source,
            old="                            width_keyword=action_width_keyword,",
            new="                        width_keyword=_ACTION_WIDTH_KEYWORD,",
            label="streamed CoreProgram width-keyword transport",
        ),
        "streaming_provider:co_map_route_disabled": replace_once(
            source=grid_source,
            old=(
                "    elif context.co_map_state_names and context.edge_reference_regimes:\n"
                "        disposition = "
                "_ActionStreamingDisposition.DENSE_CO_MAP_REFERENCE_CHANNEL"
            ),
            new=(
                "    elif context.co_map_state_names:\n"
                "        disposition = "
                "_ActionStreamingDisposition.DENSE_CO_MAP_REFERENCE_CHANNEL"
            ),
            label="streamed co-map route eligibility",
        ),
        "streaming_provider:co_map_reference_guard_bypassed": replace_once(
            source=grid_source,
            old=(
                "    elif context.co_map_state_names and context.edge_reference_regimes:\n"
                "        disposition = "
                "_ActionStreamingDisposition.DENSE_CO_MAP_REFERENCE_CHANNEL"
            ),
            new=(
                "    elif False and context.co_map_state_names and "
                "context.edge_reference_regimes:\n"
                "        disposition = "
                "_ActionStreamingDisposition.DENSE_CO_MAP_REFERENCE_CHANNEL"
            ),
            label="streamed co-map separate-reference guard",
        ),
        "streaming_classifier:ev1_without_discrete_action_admitted": replace_once(
            source=grid_source,
            old=(
                "        disposition = (\n"
                "            _ActionStreamingDisposition."
                "UNSUPPORTED_EV1_WITHOUT_DISCRETE_ACTION\n"
                "        )"
            ),
            new="        disposition = _ActionStreamingDisposition.STREAMED",
            label="EV1-without-discrete-action disposition",
        ),
        "streaming_classifier:jit_disabled_gate_reintroduced": replace_once(
            source=grid_source,
            old=(
                "    if context.has_taste_shocks and not "
                "context.state_action_space.discrete_actions:"
            ),
            new=(
                "    if not context.enable_jit:\n"
                "        disposition = "
                "_ActionStreamingDisposition.DENSE_TRIVIAL_ACTION_PRODUCT\n"
                "    elif context.has_taste_shocks and not "
                "context.state_action_space.discrete_actions:"
            ),
            label="JIT-independent disposition",
        ),
        "streaming_classifier:trivial_product_admitted": replace_once(
            source=grid_source,
            old=(
                "        disposition = _ActionStreamingDisposition.DENSE_TRIVIAL_ACTION_PRODUCT"
            ),
            new="        disposition = _ActionStreamingDisposition.STREAMED",
            label="trivial-action-product disposition",
        ),
        "streaming_classifier:category_suffix_selected": replace_once(
            source=grid_source,
            old='        return self.value.partition(":")[0]',
            new='        return self.value.partition(":")[2]',
            label="disposition category projection",
        ),
        "streaming_classifier:ev1_reason_changed": replace_once(
            source=grid_source,
            old=(
                "    DENSE_EV1_NONCANONICAL = "
                '"deliberately_dense:ev1_canonical_reduction_order"'
            ),
            new=('    DENSE_EV1_NONCANONICAL = "deliberately_dense:ev1_noncanonical"'),
            label="EV1 dense reason",
        ),
        "streaming_classifier:ev1_gate_bypassed": replace_once(
            source=grid_source,
            old="        disposition = _ActionStreamingDisposition.DENSE_EV1_NONCANONICAL",
            new="        disposition = _ActionStreamingDisposition.STREAMED",
            label="EV1 canonical-order gate",
        ),
        "streaming_classifier:ev1_precedes_trivial_product": replace_once(
            source=grid_source,
            old=(
                "    elif not context.state_action_space.action_names or "
                "math.prod(action_extents) <= 1:"
            ),
            new=(
                "    elif context.has_taste_shocks:\n"
                "        disposition = "
                "_ActionStreamingDisposition.DENSE_EV1_NONCANONICAL\n"
                "    elif not context.state_action_space.action_names or "
                "math.prod(action_extents) <= 1:"
            ),
            label="EV1/trivial precedence",
        ),
        "streaming_classifier:household_sent_dense": replace_once(
            source=grid_source,
            old=(
                "    elif context.co_map_state_names and context.edge_reference_regimes:"
            ),
            new=(
                "    elif context.members:\n"
                "        disposition = "
                "_ActionStreamingDisposition.DENSE_TRIVIAL_ACTION_PRODUCT\n"
                "    elif context.co_map_state_names and context.edge_reference_regimes:"
            ),
            label="household hard-max disposition",
        ),
        "value_access:grid_reachable_targets_dropped": replace_once(
            source=grid_source,
            old=(
                "    reads = _value_reads(\n"
                "        regime_name=context.regime_name,\n"
                "        period=period,\n"
                "        target_regimes=targets,"
            ),
            new=(
                "    reads = _value_reads(\n"
                "        regime_name=context.regime_name,\n"
                "        period=period,\n"
                "        target_regimes=targets[:-1],"
            ),
            label="GridSearch reachable value-read targets",
        ),
        "value_access:grid_gated_kind_bypassed": replace_once(
            source=grid_source,
            old="            if target_regime in edge_target_regimes",
            new="                if False",
            label="GridSearch gated-continuation artifact kind",
        ),
        "value_access:grid_edge_reference_omitted": _replace_nth(
            text=grid_source,
            marker="        for reference_regime in edge_reference_regimes",
            replacement="        for reference_regime in edge_reference_regimes[:-1]",
            occurrence=1,
        ),
        "value_access:grid_program_declarations_dropped": replace_once(
            source=grid_source,
            old=("                value_reads=value_reads,"),
            new="                value_reads=(),",
            label="GridSearch CoreProgram value-read declarations",
        ),
        "value_access:grid_consumer_path_rebound": replace_once(
            source=grid_source,
            old="            path=path,",
            new="            path=(path[0], path[0]),",
            label="GridSearch exact consumer path",
        ),
        "value_access:grid_edge_refs_widened": replace_once(
            source=grid_source,
            old="    for target in target_regimes:",
            new="    for target in law.gated_edges:",
            label="GridSearch reachable edge-reference census",
        ),
    }
    specs.update(
        {
            name: {"path": GRID_SEARCH_SOURCE, "source": mutated}
            for name, mutated in grid_cases.items()
        }
    )

    specs["streaming_collective:builder_dissolution_inverted"] = {
        "path": MAX_Q_SOURCE,
        "source": replace_once(
            source=max_source,
            old="            ~collective_result.any_feasible,",
            new="            collective_result.any_feasible,",
            label="streamed collective dissolution output",
        ),
    }
    specs["streaming_collective:builder_member_axis_sliced"] = {
        "path": MAX_Q_SOURCE,
        "source": replace_once(
            source=max_source,
            old="            collective_result.best_member_values,",
            new="            collective_result.best_member_values[..., :-1],",
            label="streamed collective member output",
        ),
    }
    specs["streaming_width_transport:colliding_q_argument_filtered"] = {
        "path": MAX_Q_SOURCE,
        "source": _replace_nth(
            text=max_source,
            marker=(
                "            **_arguments_named(self.q_and_f_arg_names, "
                "**states_actions_params),\n"
            ),
            replacement=(
                "            **_arguments_named(\n"
                '                self.q_and_f_arg_names - {"_lcm_action_block_width"},\n'
                "                **states_actions_params,\n"
                "            ),\n"
            ),
            occurrence=1,
        ),
    }
    specs["streaming_width_transport:colliding_q_argument_substituted"] = {
        "path": MAX_Q_SOURCE,
        "source": _insert_before_nth(
            text=max_source,
            marker="        collective_result = collective_cell(\n",
            insertion=(
                '        if "_lcm_action_block_width" in self.q_and_f_arg_names:\n'
                '            states_actions_params["_lcm_action_block_width"] = '
                "states_actions_params[self.action_width_keyword]\n"
            ),
            occurrence=1,
        ),
    }
    specs["streaming_width_builder:collision_validation_removed"] = {
        "path": MAX_Q_SOURCE,
        "source": replace_once(
            source=max_source,
            old=(
                "    _fail_if_action_width_keyword_collides(\n"
                "        action_width_keyword=action_width_keyword,\n"
                "        action_names=action_names,\n"
                "        state_names=state_names,\n"
                "        extra_param_names=extra_param_names,\n"
                "    )"
            ),
            new="    pass",
            label="streamed direct-builder width collision validation",
        ),
    }
    specs["streaming_co_map:inner_state_reincluded"] = {
        "path": MAX_Q_SOURCE,
        "source": _replace_nth(
            text=max_source,
            marker=(
                "    inner_state_names = tuple(\n"
                "        name for name in state_names if name not in co_map_state_names\n"
                "    )"
            ),
            replacement="    inner_state_names = tuple(state_names)",
            occurrence=2,
        ),
    }
    specs["streaming_co_map:state_order_reversed"] = {
        "path": MAX_Q_SOURCE,
        "source": _replace_nth(
            text=max_source,
            marker=(
                "    for state_name, v_arr_in_axes in zip(\n"
                "        reversed(co_map_state_names), reversed(co_map_v_arr_in_axes), strict=True\n"
                "    ):"
            ),
            replacement=(
                "    for state_name, v_arr_in_axes in zip(\n"
                "        co_map_state_names, co_map_v_arr_in_axes, strict=True\n"
                "    ):"
            ),
            occurrence=2,
        ),
    }
    specs["streaming_co_map:continuation_axes_broadcast"] = {
        "path": MAX_Q_SOURCE,
        "source": _replace_nth(
            text=max_source,
            marker=(
                "            co_mapped_in_axes=frozendict("
                '{"next_regime_to_V_arr": v_arr_in_axes}),'
            ),
            replacement=(
                "            co_mapped_in_axes=frozendict("
                '{"next_regime_to_V_arr": None}),'
            ),
            occurrence=2,
        ),
    }
    specs["streaming_co_map:continuation_axes_forced"] = {
        "path": MAX_Q_SOURCE,
        "source": _replace_nth(
            text=max_source,
            marker=(
                "            co_mapped_in_axes=frozendict("
                '{"next_regime_to_V_arr": v_arr_in_axes}),'
            ),
            replacement=(
                "            co_mapped_in_axes=frozendict("
                '{"next_regime_to_V_arr": frozendict('
                "dict.fromkeys(v_arr_in_axes, 0))}),"
            ),
            occurrence=2,
        ),
    }
    specs["streaming_co_map:layout_validation_bypassed"] = {
        "path": MAX_Q_SOURCE,
        "source": replace_once(
            source=max_source,
            old=(
                "    _fail_if_streaming_co_map_layout_is_invalid(\n"
                "        state_names=state_names,\n"
                "        co_map_state_names=co_map_state_names,\n"
                "        co_map_v_arr_in_axes=co_map_v_arr_in_axes,\n"
                "    )"
            ),
            new="    pass",
            label="streamed co-map layout validation",
        ),
    }

    core_program_cases = {
        "streaming_resolver:candidate_validation_bypassed": replace_once(
            source=core_program_source,
            old="    _validate_core_program(program=program)",
            new="    pass",
            label="candidate declaration validation",
        ),
        "streaming_resolver:later_candidates_dropped": replace_once(
            source=core_program_source,
            old="        for widths in tile_widths",
            new="        for widths in tile_widths[:1]",
            label="complete width candidate enumeration",
        ),
        "streaming_resolver:bypass_static_width_binding": replace_once(
            source=core_program_source,
            old="        static_kwargs=width_bindings,",
            new="        static_kwargs={},",
            label="streamed resolver static kwargs",
        ),
        "streaming_resolver:arguments_filtered": replace_once(
            source=core_program_source,
            old=(
                "            else apply_value_transfer_plan(\n"
                "                arguments=program.arguments,\n"
                "                plan=resolved_input_transfer_plan,\n"
                "            )"
            ),
            new=(
                "            else dict(tuple(apply_value_transfer_plan(\n"
                "                arguments=program.arguments,\n"
                "                plan=resolved_input_transfer_plan,\n"
                "            ).items())[:-1])"
            ),
            label="streamed resolver arguments",
        ),
        "streaming_resolver:specialization_drops_axes": replace_once(
            source=core_program_source,
            old="            tuple(compilation_axes),",
            new="            (),",
            label="streamed resolver specialization",
        ),
        "streaming_resolver:output_roles_dropped": _replace_nth(
            text=core_program_source,
            marker="        output_roles=program.output_roles,",
            replacement="        output_roles=None,",
            occurrence=2,
        ),
        "value_access:core_requirements_erased": replace_once(
            source=core_program_source,
            old='        object.__setattr__(self, "value_reads", tuple(self.value_reads))',
            new='        object.__setattr__(self, "value_reads", ())',
            label="core-program value-read requirements snapshot",
        ),
        "value_access:core_plan_match_bypassed": replace_once(
            source=core_program_source,
            old="    if declared != planned:",
            new="    if False:",
            label="core-program declared-to-resolved transfer match",
        ),
        "value_access:core_metadata_check_bypassed": replace_once(
            source=core_program_source,
            old=(
                "        _validate_transfer_argument_metadata(\n"
                "            program=program,\n"
                "            read=read,\n"
                "            transfer=transfer,\n"
                "            abstract_inputs=abstract_inputs,\n"
                "        )"
            ),
            new="        pass",
            label="core-program transfer argument metadata validation",
        ),
        "value_access:core_lowering_plan_bypassed": replace_once(
            source=core_program_source,
            old=(
                "            else apply_value_transfer_plan(\n"
                "                arguments=program.arguments,\n"
                "                plan=resolved_input_transfer_plan,\n"
                "            )"
            ),
            new="            else program.arguments",
            label="core-program lowering input transfer application",
        ),
        "value_access:core_specialization_dropped": _replace_nth(
            text=core_program_source,
            marker="            input_transfer_specialization_key,",
            replacement="            (),",
            occurrence=2,
        ),
        "value_access:core_consumer_channel_rebound": replace_once(
            source=core_program_source,
            old="    root = read.source.argument or read.source.channel.value",
            new='    root = "next_regime_to_V_arr"',
            label="core-program exact consumer channel",
        ),
    }
    specs.update(
        {
            name: {"path": CORE_PROGRAM_SOURCE, "source": mutated}
            for name, mutated in core_program_cases.items()
        }
    )

    action_streaming_cases = {
        "streaming_blocks:admit_padded_tail": _replace_nth(
            text=action_streaming_source,
            marker="    output = (values, feasible & valid, global_ids)",
            replacement="    output = (values, feasible, global_ids)",
            occurrence=1,
        ),
        "streaming_blocks:block_local_action_ids": _replace_nth(
            text=action_streaming_source,
            marker="    global_ids = block_start + safe_offsets",
            replacement="    global_ids = safe_offsets",
            occurrence=1,
        ),
        "streaming_blocks:reverse_coordinate_decode": replace_once(
            source=action_streaming_source,
            old=(
                "    for name, grid, size in zip(action_names, action_grids, action_sizes, strict=True):"
            ),
            new=(
                "    for name, grid, size in zip(reversed(action_names), "
                "reversed(action_grids), reversed(action_sizes), strict=True):"
            ),
            label="streamed C-order coordinate decode",
        ),
        "streaming_collective_blocks:skip_last_block": _replace_nth(
            text=action_streaming_source,
            marker="            n_blocks=n_blocks,",
            replacement="            n_blocks=n_blocks - 1,",
            occurrence=1,
        ),
        "streaming_collective_blocks:feasibility_mask_dropped": replace_once(
            source=action_streaming_source,
            old=_HOUSEHOLD_BLOCK_UNPACK,
            new=f"{_HOUSEHOLD_BLOCK_UNPACK}\n    feasible = jnp.ones_like(feasible)",
            label="streamed collective feasibility mask",
        ),
        "streaming_collective_blocks:block_local_action_ids": replace_once(
            source=action_streaming_source,
            old=_HOUSEHOLD_BLOCK_UNPACK,
            new=f"{_HOUSEHOLD_BLOCK_UNPACK}\n    global_ids = global_ids - global_ids[0]",
            label="streamed collective global action identity",
        ),
        "streaming_collective_blocks:objective_uses_first_member": replace_once(
            source=action_streaming_source,
            old=(
                "    return _weighted_sum(\n"
                "        members=members,\n"
                "        member_Q=frozendict(\n"
                "            {name: member_values[..., index] for index, name in "
                "enumerate(members)}\n"
                "        ),\n"
                "        weights=weights,\n"
                "    )"
            ),
            new="    return member_values[..., 0]",
            label="streamed collective household objective",
        ),
    }
    for index in range(6):
        action_streaming_cases[f"streaming_blocks:candidate_index_{index}"] = (
            _replace_nth(
                text=action_streaming_source,
                marker="    output = (values, feasible & valid, global_ids)",
                replacement=(
                    "    feasible = feasible & (global_ids != "
                    f"{index})\n    output = (values, feasible & valid, global_ids)"
                ),
                occurrence=1,
            )
        )

        action_streaming_cases[
            f"streaming_collective_blocks:candidate_index_{index}"
        ] = replace_once(
            source=action_streaming_source,
            old=_HOUSEHOLD_BLOCK_UNPACK,
            new=(
                f"{_HOUSEHOLD_BLOCK_UNPACK}\n"
                f"    feasible = feasible & (global_ids != {index})"
            ),
            label=f"streamed collective candidate identity {index}",
        )
    specs.update(
        {
            name: {"path": ACTION_STREAMING_SOURCE, "source": mutated}
            for name, mutated in action_streaming_cases.items()
        }
    )

    action_reduction_cases = {
        "streaming_hard_max:semantic_key_changed": replace_once(
            source=action_reduction_source,
            old='        return ("hard-max", 1)',
            new='        return ("hard-max", 2)',
            label="streamed hard-max semantic identity",
        ),
    }
    specs.update(
        {
            name: {"path": ACTION_REDUCTION_SOURCE, "source": mutated}
            for name, mutated in action_reduction_cases.items()
        }
    )

    collective_action_reduction_cases = {
        "streaming_collective_hard_max:filter_last_identity": replace_once(
            source=collective_action_reduction_source,
            old="        feasible = jnp.broadcast_to(feasible, objectives.shape)\n",
            new=(
                "        feasible = jnp.broadcast_to(feasible, objectives.shape) & (\n"
                "            jnp.broadcast_to(action_ids, objectives.shape) != 5\n"
                "        )\n"
            ),
            label="streamed collective hard-max feasibility",
        ),
        "streaming_collective_hard_max:ignore_right_partial": replace_once(
            source=collective_action_reduction_source,
            old=(
                "            where=jnp.stack((left.any_feasible, right.any_feasible), "
                "axis=-1),"
            ),
            new=(
                "            where=jnp.stack((left.any_feasible, right.any_feasible), "
                "axis=-1)\n            & (jnp.arange(2) == 0),"
            ),
            label="streamed collective hard-max merge",
        ),
        "streaming_collective_hard_max:semantic_key_changed": replace_once(
            source=collective_action_reduction_source,
            old='        return ("collective-hard-max", 1)',
            new='        return ("collective-hard-max", 2)',
            label="streamed collective hard-max semantic identity",
        ),
        "streaming_collective_hard_max:member_gather_decoupled": replace_once(
            source=collective_action_reduction_source,
            old=("        values=(objectives, *jnp.unstack(member_values, axis=-1)),"),
            new=(
                "        values=(\n"
                "            objectives,\n"
                "            *jnp.unstack(jnp.roll(member_values, 1, axis=-2), axis=-1),\n"
                "        ),"
            ),
            label="streamed collective shared-winner readout",
        ),
        "streaming_collective_hard_max:winner_identity_shifted": replace_once(
            source=collective_action_reduction_source,
            old="        best_global_action_id=best_id,\n",
            new="        best_global_action_id=best_id + 1,\n",
            label="streamed collective winner identity",
        ),
    }
    specs.update(
        {
            name: {
                "path": COLLECTIVE_ACTION_REDUCTION_SOURCE,
                "source": mutated,
            }
            for name, mutated in collective_action_reduction_cases.items()
        }
    )
    # The streamed household reduction ranks candidates with the shared
    # lexicographic key comparison, where `-0` and `+0` are one value.
    specs["streaming_collective_hard_max:signed_zero_normalization_bypassed"] = {
        "path": ARGMAX_SOURCE,
        "source": replace_once(
            source=argmax_source,
            old="            _float_keys_equal(left=left_key, right=right_key),\n",
            new="            left_key == right_key,\n",
            label="streamed collective hard-max signed-zero tie",
        ),
    }

    output_layout_cases = {
        "output_layout:assert_then_filter": replace_once(
            source=output_layout_source,
            old="        assert_output_layout(output=output, layout=self.layout)\n"
            "        return output",
            new="        assert_output_layout(output=output, layout=self.layout)\n"
            "        return candidate_filter(output)",
            label="planned core post-assert identity",
        ),
        "output_layout:filter_before_assert": replace_once(
            source=output_layout_source,
            old="        output = self.compiled(*args, **planned_kwargs)",
            new="        output = candidate_filter(self.compiled(*args, **planned_kwargs))",
            label="planned core pre-assert identity",
        ),
        "output_layout:sharding_check_disabled": replace_once(
            source=output_layout_source,
            old="    if not runtime_shardings_match(\n",
            new="    if False and not runtime_shardings_match(\n",
            label="planned output sharding assertion",
        ),
        "output_layout:expected_value_shape_sliced": replace_once(
            source=output_layout_source,
            old="    expected_value_shape = tuple(int(size) for size in value_shape)",
            new="    expected_value_shape = tuple(int(size) for size in value_shape)[1:]",
            label="planned absolute value shape",
        ),
        "value_transfer:runtime_plan_bypassed": replace_once(
            source=output_layout_source,
            old=(
                "        planned_kwargs = (\n"
                "            apply_value_transfer_plan(\n"
                "                arguments=arguments,\n"
                "                plan=self.input_transfer_plan,\n"
                "                shared_copies=self.shared_copies,\n"
                "            )\n"
                "            if self.input_transfer_plan\n"
                "            else arguments\n"
                "        )"
            ),
            new="        planned_kwargs = arguments",
            label="PlannedCore runtime transfer application",
        ),
        "value_transfer:runtime_plan_truncated": replace_once(
            source=output_layout_source,
            old="plan=self.input_transfer_plan,",
            new="plan=self.input_transfer_plan[:-1],",
            label="PlannedCore complete runtime transfer plan",
        ),
        "value_transfer:planned_core_plan_erased": replace_once(
            source=output_layout_source,
            old="        plan = tuple(self.input_transfer_plan)",
            new="        plan = ()",
            label="PlannedCore resolved transfer-plan snapshot",
        ),
    }
    specs.update(
        {
            name: {"path": OUTPUT_LAYOUT_SOURCE, "source": mutated}
            for name, mutated in output_layout_cases.items()
        }
    )

    value_transfer_cases = {
        "value_transfer:aligned_value_sliced": replace_once(
            source=value_transfer_source,
            old="        return stored",
            new="        return stored[1:]",
            label="aligned-local value identity",
        ),
        "value_transfer:copy_value_sliced": replace_once(
            source=value_transfer_source,
            old="    copied = jax.device_put(stored, transfer.source_sharding)",
            new="    copied = jax.device_put(stored[1:], transfer.source_sharding)",
            label="copied value candidate preservation",
        ),
        "value_transfer:stored_metadata_check_bypassed": replace_once(
            source=value_transfer_source,
            old=(
                "    stored = _assert_value_metadata(\n"
                "        value=value,\n"
                "        expected_shape=transfer.expected_shape,\n"
                "        expected_dtype=transfer.expected_dtype,\n"
                "        expected_sharding=transfer.stored_sharding,\n"
                '        label="stored",\n'
                "    )"
            ),
            new="    stored = value",
            label="stored transfer metadata validation",
        ),
        "value_transfer:plan_skips_last": replace_once(
            source=value_transfer_source,
            old="    for transfer in transfers:",
            new="    for transfer in transfers[:-1]:",
            label="complete input transfer plan",
        ),
        "value_transfer:consumer_channel_ignored": replace_once(
            source=value_transfer_source,
            old=(
                "            transfer.source.argument or "
                "transfer.source.channel.value,\n"
            ),
            new="            ValueInputChannel.NEXT_REGIME_VALUE.value,\n",
            label="exact transfer consumer channel",
        ),
        "value_transfer:edge_identity_check_bypassed": replace_once(
            source=value_transfer_source,
            old=(
                "        _validate_edge_identity("
                "target=self.target, source=self.source)"
            ),
            new=(
                "        if False:\n"
                "            _validate_edge_identity("
                "target=self.target, source=self.source)"
            ),
            label="transfer artifact-to-consumer identity",
        ),
        "value_transfer:copy_destination_ignored": replace_once(
            source=value_transfer_source,
            old="    copied = jax.device_put(stored, transfer.source_sharding)",
            new="    copied = jax.device_put(stored, transfer.stored_sharding)",
            label="copy-to-source destination layout",
        ),
        "value_transfer:duplicate_consumer_admitted": replace_once(
            source=value_transfer_source,
            old="        if locator in seen:",
            new="        if False:",
            label="duplicate transfer consumer rejection",
        ),
    }
    specs.update(
        {
            name: {"path": VALUE_TRANSFER_SOURCE, "source": mutated}
            for name, mutated in value_transfer_cases.items()
        }
    )

    internal_outputs_cases = {
        "internal_outputs:resolved_templates_dropped": replace_once(
            source=internal_outputs_source,
            old=(
                "        abstract_output=jax.eval_shape(invocation, **program.arguments, **templates),"
            ),
            new="        abstract_output=jax.eval_shape(invocation, **program.arguments),",
            label="producer tracing includes its own internal-input templates",
        ),
        "internal_outputs:width_invariance_refusal_bypassed": replace_once(
            source=internal_outputs_source,
            old=(
                "            if actual == expected:\n"
                "                continue\n"
                "            msg = ("
            ),
            new=("            if True:\n                continue\n            msg = ("),
            label="width-dependent internal-output refusal",
        ),
        "internal_outputs:consumed_producer_names_drops_last_reference": replace_once(
            source=internal_outputs_source,
            old=(
                "    return frozenset(\n"
                "        ref.producer\n"
                "        for program in graph.values()\n"
                "        for ref in program.requirements.internal_inputs.values()\n"
                "    )"
            ),
            new=(
                "    return frozenset(\n"
                "        ref.producer\n"
                "        for program in graph.values()\n"
                "        for ref in list(program.requirements.internal_inputs.values())[:-1]\n"
                "    )"
            ),
            label="complete internal-input reference enumeration",
        ),
        "internal_outputs:template_argument_collision_check_bypassed": replace_once(
            source=internal_outputs_source,
            old=(
                "    if built:\n"
                "        msg = (\n"
                '            f"Core program {program.name!r} builds arguments {built!r} that its "\n'
                '            "internal inputs also declare."\n'
                "        )\n"
                "        raise ValueError(msg)"
            ),
            new=(
                "    if False:\n"
                "        msg = (\n"
                '            f"Core program {program.name!r} builds arguments {built!r} that its "\n'
                '            "internal inputs also declare."\n'
                "        )\n"
                "        raise ValueError(msg)"
            ),
            label="internal-input/argument collision refusal",
        ),
    }
    specs.update(
        {
            name: {"path": INTERNAL_OUTPUTS_SOURCE, "source": mutated}
            for name, mutated in internal_outputs_cases.items()
        }
    )

    specs.update(
        {
            "simulation_program:dense_reducer_replaced": {
                "path": SIMULATION_PROGRAMS_SOURCE,
                "source": replace_once(
                    source=simulation_programs_source,
                    old=(
                        "return _AgentTiled(\n            func=dense_reducer,\n            agent_arg_names=agent_arg_names,\n            n_bound_records=n_bound_records,\n        )"
                    ),
                    new=(
                        "return _AgentTiled(\n            func=candidate_filter(dense_reducer),\n            agent_arg_names=agent_arg_names,\n            n_bound_records=n_bound_records,\n        )"
                    ),
                    label="dense_reducer_replaced",
                ),
            },
            "simulation_program:q_and_f_replaced": {
                "path": SIMULATION_PROGRAMS_SOURCE,
                "source": replace_once(
                    source=simulation_programs_source,
                    old="                Q_and_F=Q_and_F_functions[period],",
                    new="                Q_and_F=candidate_filter(Q_and_F_functions[period]),",
                    label="q_and_f_replaced",
                ),
            },
            "simulation_program:action_coordinates_reversed": {
                "path": SIMULATION_PROGRAMS_SOURCE,
                "source": replace_once(
                    source=simulation_programs_source,
                    old="                            coordinate_names=action_names,",
                    new=(
                        "                            coordinate_names=tuple(reversed(action_names)),"
                    ),
                    label="action_coordinates_reversed",
                ),
            },
            "simulation_program:action_order_changed": {
                "path": SIMULATION_PROGRAMS_SOURCE,
                "source": replace_once(
                    source=simulation_programs_source,
                    old='                            canonical_order="c",',
                    new='                            canonical_order="f",',
                    label="action_order_changed",
                ),
            },
            "simulation_program:hard_max_reduction_replaced": {
                "path": SIMULATION_PROGRAMS_SOURCE,
                "source": replace_once(
                    source=simulation_programs_source,
                    old="reduction=COLLECTIVE_HARD_MAX_REDUCTION,",
                    new="reduction=candidate_filter(COLLECTIVE_HARD_MAX_REDUCTION),",
                    label="hard_max_reduction_replaced",
                ),
            },
            "simulation_program:streamed_width_ignored": {
                "path": SIMULATION_PROGRAMS_SOURCE,
                "source": replace_once(
                    source=simulation_programs_source,
                    old="            block_width=block_width,\n            members=self.members,",
                    new="            block_width=1,\n            members=self.members,",
                    label="streamed_width_ignored",
                ),
            },
            "simulation_program:streamed_q_and_f_filtered": {
                "path": SIMULATION_PROGRAMS_SOURCE,
                "source": replace_once(
                    source=simulation_programs_source,
                    old="            Q_and_F=self.Q_and_F,\n            action_names=self.action_names,",
                    new=(
                        "            Q_and_F=candidate_filter(self.Q_and_F),\n"
                        "            action_names=self.action_names,"
                    ),
                    label="streamed_q_and_f_filtered",
                ),
            },
            "simulation_program:streamed_index_shifted": {
                "path": SIMULATION_PROGRAMS_SOURCE,
                "source": replace_once(
                    source=simulation_programs_source,
                    old="result.best_global_action_id.astype(jnp.int32)",
                    new="(result.best_global_action_id + 1).astype(jnp.int32)",
                    label="streamed_index_shifted",
                ),
            },
            "simulation_program:streamed_value_filtered": {
                "path": SIMULATION_PROGRAMS_SOURCE,
                "source": replace_once(
                    source=simulation_programs_source,
                    old="            result.best_member_values,\n        )",
                    new="            candidate_filter(result.best_member_values),\n        )",
                    label="streamed_value_filtered",
                ),
            },
            "simulation_program:agent_tiles_reversed": {
                "path": SIMULATION_PROGRAMS_SOURCE,
                "source": replace_once(
                    source=simulation_programs_source,
                    old="tiles = {name: kwargs.pop(name) for name in agent_arg_names}",
                    new="tiles = {name: kwargs.pop(name)[::-1] for name in agent_arg_names}",
                    label="agent_tiles_reversed",
                ),
            },
            "simulation_program:argument_mapping_filtered": {
                "path": SIMULATION_PROGRAMS_SOURCE,
                "source": replace_once(
                    source=simulation_programs_source,
                    old="            return context.call_arguments",
                    new="            return candidate_filter(context.call_arguments)",
                    label="argument_mapping_filtered",
                ),
            },
            "simulation_program:decision_mapping_dropped": {
                "path": SIMULATION_PROGRAMS_SOURCE,
                "source": replace_once(
                    source=simulation_programs_source,
                    old="        decision=frozendict(decision),",
                    new="        decision=frozendict({}),",
                    label="decision_mapping_dropped",
                ),
            },
            "simulation_program:streamed_guard_bypassed": {
                "path": SIMULATION_PROGRAMS_SOURCE,
                "source": replace_once(
                    source=simulation_programs_source,
                    old="    if not has_taste_shocks:\n        return",
                    new="    if True:\n        return",
                    label="streamed_guard_bypassed",
                ),
            },
            "simulation_program:program_snapshot_filtered": {
                "path": SIMULATION_PROGRAMS_SOURCE,
                "source": replace_once(
                    source=simulation_programs_source,
                    old="        transition=frozendict(transition),",
                    new="        transition=frozendict(candidate_filter(transition)),",
                    label="program_snapshot_filtered",
                ),
            },
            "simulation_program:resolved_body_bypassed": {
                "path": SIMULATION_RUNTIME_SOURCE,
                "source": replace_once(
                    source=simulation_runtime_source,
                    old="            function = resolved.function",
                    new="            function = self.program.function",
                    label="resolved_body_bypassed",
                ),
            },
            "simulation_program:lowered_body_replaced": {
                "path": SIMULATION_RUNTIME_SOURCE,
                "source": replace_once(
                    source=simulation_runtime_source,
                    old="        return lowered\n",
                    new="        return candidate_filter(lowered)\n",
                    label="lowered_body_replaced",
                ),
            },
            "simulation_program:dispatch_family_replaced": {
                "path": SIMULATION_RUNTIME_SOURCE,
                "source": replace_once(
                    source=simulation_runtime_source,
                    old="            programs=programs, family=family, period=period\n",
                    new='            programs=programs, family="route", period=period\n',
                    label="dispatch_family_replaced",
                ),
            },
            "simulation_program:dispatch_arguments_filtered": {
                "path": SIMULATION_RUNTIME_SOURCE,
                "source": replace_once(
                    source=simulation_runtime_source,
                    old="        return compiled(**materialized.arguments)",
                    new="        return compiled(**candidate_filter(materialized.arguments))",
                    label="dispatch_arguments_filtered",
                ),
            },
            "simulation_program:body_cache_identity_dropped": {
                "path": SIMULATION_RUNTIME_SOURCE,
                "source": replace_once(
                    source=simulation_runtime_source,
                    old="        program_identity=_func_dedup_key(func=program.function),",
                    new="        program_identity=0,",
                    label="body_cache_identity_dropped",
                ),
            },
            "simulation_program:compiler_options_dropped": {
                "path": SIMULATION_RUNTIME_SOURCE,
                "source": replace_once(
                    source=simulation_runtime_source,
                    old="        compiler_options=program.compiler_options,",
                    new="        compiler_options=(),",
                    label="compiler_options_dropped",
                ),
            },
            "simulation_program:duplicate_future_replaced": {
                "path": SIMULATION_RUNTIME_SOURCE,
                "source": replace_once(
                    source=simulation_runtime_source,
                    old="            return future.result()",
                    new="            return candidate_filter(future.result())",
                    label="duplicate_future_replaced",
                ),
            },
            "simulation_program:resolved_widths_ignored": {
                "path": SIMULATION_RUNTIME_SOURCE,
                "source": replace_once(
                    source=simulation_runtime_source,
                    old="                tile_widths=widths,",
                    new="                tile_widths={name: 1 for name in widths},",
                    label="resolved_widths_ignored",
                ),
            },
            "simulation_program:runtime_binding_replaced": {
                "path": SIMULATION_COMPILE_SOURCE,
                "source": replace_once(
                    source=simulation_compile_source,
                    old="                        regime.simulation.programs, executor=executor",
                    new="                        candidate_filter(regime.simulation.programs), executor=executor",
                    label="runtime_binding_replaced",
                ),
            },
            "simulation_program:runtime_failure_hidden": {
                "path": SIMULATION_RUNTIME_SOURCE,
                "source": replace_once(
                    source=simulation_runtime_source,
                    old="                future.set_exception(error)",
                    new="                future.set_result(None)",
                    label="runtime_failure_hidden",
                ),
            },
        }
    )

    processing_cases = {
        "caller_simulate:action_names_slice": replace_once(
            source=processing_source,
            old="                action_names=state_action_space.action_names,\n"
            "                state_names=state_action_space.state_names,\n"
            "                n_discrete_action_axes=",
            new="                action_names=state_action_space.action_names[:-1],\n"
            "                state_names=state_action_space.state_names,\n"
            "                n_discrete_action_axes=",
            label="simulate caller action names",
        ),
        "caller_simulate:wrong_discrete_axis_count": replace_once(
            source=processing_source,
            old="                n_discrete_action_axes=len(state_action_space.discrete_actions),",
            new="                n_discrete_action_axes=max(\n"
            "                    0, len(state_action_space.discrete_actions) - 1\n"
            "                ),",
            label="simulate caller axis count",
        ),
        "caller_simulate:taste_flag_disabled": replace_once(
            source=processing_source,
            old="                n_discrete_action_axes=len(state_action_space.discrete_actions),\n"
            "                has_taste_shocks=has_taste_shocks,",
            new="                n_discrete_action_axes=len(state_action_space.discrete_actions),\n"
            "                has_taste_shocks=False,",
            label="simulate caller taste flag",
        ),
        "caller_simulate:live_taste_flag_rebinding": replace_once(
            source=processing_source,
            old="    per_agent_decisions = _build_per_agent_decisions_per_period(",
            new="    has_taste_shocks = False\n\n"
            "    per_agent_decisions = _build_per_agent_decisions_per_period(",
            label="simulate live taste rebinding",
        ),
        "caller_simulate:published_empty_mapping": replace_once(
            source=processing_source,
            old="        programs=programs,",
            new=(
                "        programs=dataclass_replace(programs, decision=frozendict({})),"
            ),
            label="simulate caller publication",
        ),
        "caller_simulate:attribute_simulation_phase": replace_once(
            source=processing_source,
            old="    phase = SimulationPhase(",
            new="    phase = candidate_filter.SimulationPhase(",
            label="simulate caller publication callee",
        ),
        "terminal_wrapper:native_graph_dropped": replace_once(
            source=processing_source,
            old="        return self.base.core_programs()",
            new="        return frozendict({})",
            label="terminal wrapper native-graph delegation",
        ),
        "terminal_wrapper:native_graph_filtered": replace_once(
            source=processing_source,
            old="        return self.base.core_programs()",
            new="        return candidate_filter(self.base.core_programs())",
            label="terminal wrapper native-graph identity",
        ),
        "terminal_wrapper:duplicate_legacy_authority": _insert_before_nth(
            text=processing_source,
            marker="    def core_programs(self) -> CorePrograms:",
            insertion=(
                "    def cores(self) -> Mapping[str, Callable]:\n"
                '        return frozendict({"main": '
                'self.base.core_programs()["main"].function})\n\n'
            ),
            occurrence=1,
        ),
        "terminal_wrapper:published_value_filtered": replace_once(
            source=processing_source,
            old=(
                "        return dataclass_replace(\n"
                "            output,\n"
                "            continuations=output.continuations | frozendict({EGM_CONTINUATION: carry}),"
            ),
            new=(
                "        return dataclass_replace(\n"
                "            output,\n"
                "            value=candidate_filter(output.value),\n"
                "            continuations=output.continuations | frozendict({EGM_CONTINUATION: carry}),"
            ),
            label="terminal wrapper value publication",
        ),
    }
    specs.update(
        {
            name: {"path": PROCESSING_SOURCE, "source": mutated}
            for name, mutated in processing_cases.items()
        }
    )

    argmax_cases = {
        "shared_argmax:axis_reorder": replace_once(
            source=argmax_source,
            old="    return a.transpose((*front_axes, *axes))",
            new="    return a.transpose((*front_axes, *reversed(axes)))",
            label="argmax axis reorder",
        ),
        "shared_argmax:flatten_drop_last": replace_once(
            source=argmax_source,
            old="    return a.reshape(*a.shape[:-n], -1)",
            new="    return a[..., :-1].reshape(*a.shape[:-n], -1)",
            label="argmax flatten drop",
        ),
        "shared_argmax:range_module_shadow": replace_once(
            source=argmax_source,
            old="from lcm.typing import BoolND, FloatND, IntND\n",
            new="from lcm.typing import BoolND, FloatND, IntND\n\n"
            "range = candidate_filter\n",
            label="argmax range shadow",
        ),
    }
    specs.update(
        {
            name: {"path": ARGMAX_SOURCE, "source": mutated}
            for name, mutated in argmax_cases.items()
        }
    )

    collective_cases = {
        "shared_collective:q_gap_filter": replace_once(
            source=collective_source,
            old=(
                "    objective = _weighted_sum(members=members, member_Q=member_Q, weights=weights)"
            ),
            new="    objective = _weighted_sum(members=members, member_Q=member_Q, weights=weights)\n"
            "    objective = jnp.where(\n"
            "        objective.reshape(-1)[0] - objective.reshape(-1)[1] > 0.5,\n"
            "        objective.reshape(-1).at[0].set(-jnp.inf).reshape(\n"
            "            objective.shape\n"
            "        ),\n"
            "        objective,\n"
            "    )",
            label="collective q-gap",
        ),
        "shared_collective:feasibility_inline_filter": replace_once(
            source=collective_source,
            old=(
                "        a=jnp.broadcast_to(feasibility, objective.shape), "
                "action_axes=action_axes\n"
            ),
            new="        a=jnp.broadcast_to(\n"
            "            feasibility.reshape(-1).at[0].set(False).reshape(\n"
            "                feasibility.shape\n"
            "            ),\n"
            "            objective.shape,\n"
            "        ),\n"
            "        action_axes=action_axes,\n",
            label="collective feasibility inline",
        ),
        "shared_collective:action_axis_prefix": replace_once(
            source=collective_source,
            old="    objective = _actions_last(a=objective, action_axes=action_axes)\n",
            new=(
                "    objective = _actions_last(a=objective, action_axes=action_axes[:-1])\n"
            ),
            label="collective action axis",
        ),
        "shared_collective:gather_next_candidate": replace_once(
            source=collective_source,
            old="_actions_last(a=member_Q[name], action_axes=action_axes)",
            new="jnp.roll(_actions_last(a=member_Q[name], action_axes=action_axes), -1, -1)",
            label="collective member readout",
        ),
        "shared_collective:early_candidate_return": replace_once(
            source=collective_source,
            old=(
                "    objective = _weighted_sum(members=members, member_Q=member_Q, weights=weights)"
            ),
            new="    if jnp.all(feasibility):\n"
            "        return (\n"
            "            jnp.array(1, dtype=jnp.int32),\n"
            "            {name: q.reshape(-1)[1] for name, q in member_Q.items()},\n"
            "            jnp.array(False),\n"
            "        )\n"
            "    objective = _weighted_sum(members=members, member_Q=member_Q, weights=weights)",
            label="collective early return",
        ),
        "shared_collective:argmax_module_shadow": replace_once(
            source=collective_source,
            old="    max_lexicographic_and_smallest_id,\n)\n",
            new=(
                "    max_lexicographic_and_smallest_id,\n)\n\n"
                "max_lexicographic_and_smallest_id = candidate_filter\n"
            ),
            label="collective argmax shadow",
        ),
        "taste_shock_simulate:wrong_discrete_count": replace_once(
            source=collective_source,
            old="n_discrete_cells = math.prod(feasibility.shape[:n_discrete_action_axes])",
            new=(
                "n_discrete_cells = "
                "math.prod(feasibility.shape[: n_discrete_action_axes - 1])"
            ),
            label="decider discrete count",
        ),
        "taste_shock_simulate:wrong_continuous_count": replace_once(
            source=collective_source,
            old="n_continuous_cells = math.prod(feasibility.shape[n_discrete_action_axes:])",
            new=(
                "n_continuous_cells = "
                "math.prod(feasibility.shape[n_discrete_action_axes + 1 :])"
            ),
            label="decider continuous count",
        ),
        "taste_shock_simulate:reshape_drop": replace_once(
            source=collective_source,
            old="    feasible = feasibility.reshape(n_discrete_cells, n_continuous_cells)\n",
            new="    feasible = feasibility.reshape(n_discrete_cells, n_continuous_cells)\n"
            "    feasible = feasible.at[-1, -1].set(False)\n",
            label="decider reshape drop",
        ),
        "taste_shock_simulate:continuous_axis_mismatch": replace_once(
            source=collective_source,
            old="            jnp.arange(n_continuous_cells, dtype=jnp.int32), feasible.shape\n",
            new="            jnp.arange(n_continuous_cells, dtype=jnp.int32)[::-1],\n"
            "            feasible.shape,\n",
            label="decider continuous ids",
        ),
        "taste_shock_solve:continuous_max_slice": replace_once(
            source=collective_source,
            old="        where=feasible,\n    )\n    at_choice = values_from_tie_keys(",
            new="        where=feasible.at[:, 0].set(False),\n    )\n"
            "    at_choice = values_from_tie_keys(",
            label="decider continuous support",
        ),
        "taste_shock_solve:continuous_axis_prefix": replace_once(
            source=collective_source,
            old="    decider_Q = jnp.take(flat_Q, decider, axis=-1)\n",
            new="    decider_Q = jnp.take(flat_Q, decider, axis=-1)\n"
            "    decider_Q = jnp.roll(decider_Q, 1, axis=1)\n",
            label="decider continuous axis",
        ),
        "taste_shock_solve:logsum_axis_prefix": replace_once(
            source=collective_source,
            old="logsum_and_softmax(values=Qc, scale=scale, axes=(0,))",
            new="logsum_and_softmax(values=Qc, scale=scale, axes=())",
            label="decider logsum axes",
        ),
        "taste_shock_solve:logsum_value_slice": replace_once(
            source=collective_source,
            old="logsum_and_softmax(values=Qc, scale=scale, axes=(0,))",
            new="logsum_and_softmax(values=Qc.at[0].set(-jnp.inf), scale=scale, axes=(0,))",
            label="decider logsum values",
        ),
    }
    specs.update(
        {
            name: {"path": COLLECTIVE_SOURCE, "source": mutated}
            for name, mutated in collective_cases.items()
        }
    )

    logsum_cases = {
        "shared_logsum:q_gap_filter": replace_once(
            source=logsum_source,
            old="    v_max = jnp.max(values, axis=axes, keepdims=True)",
            new="    gap_filter = values.reshape(-1)[0] - values.reshape(-1)[1] > 0.5\n"
            "    values = jnp.where(\n"
            "        gap_filter,\n"
            "        values.reshape(-1).at[0].set(-jnp.inf).reshape(values.shape),\n"
            "        values,\n"
            "    )\n"
            "    v_max = jnp.max(values, axis=axes, keepdims=True)",
            label="logsum q-gap",
        ),
        "shared_logsum:support_filter": replace_once(
            source=logsum_source,
            old="    v_max = jnp.max(values, axis=axes, keepdims=True)",
            new="    support_filter = jnp.sum(~jnp.isneginf(values)) > 1\n"
            "    values = jnp.where(\n"
            "        support_filter,\n"
            "        values.reshape(-1).at[0].set(-jnp.inf).reshape(values.shape),\n"
            "        values,\n"
            "    )\n"
            "    v_max = jnp.max(values, axis=axes, keepdims=True)",
            label="logsum support",
        ),
        "shared_logsum:axis_prefix": replace_once(
            source=logsum_source,
            old="    v_max = jnp.max(values, axis=axes, keepdims=True)",
            new="    v_max = jnp.max(values, axis=axes[:-1], keepdims=True)",
            label="logsum axis prefix",
        ),
        "shared_logsum:value_slice": replace_once(
            source=logsum_source,
            old="        shifted, axis=axes",
            new="        shifted[..., 1:], axis=axes",
            label="logsum value slice",
        ),
        "shared_logsum:rank_early_return": replace_once(
            source=logsum_source,
            old="    v_max = jnp.max(values, axis=axes, keepdims=True)",
            new="    if values.reshape(-1)[0] > values.reshape(-1)[1]:\n"
            "        return values.reshape(-1)[1], jnp.zeros_like(values)\n"
            "    v_max = jnp.max(values, axis=axes, keepdims=True)",
            label="logsum early return",
        ),
        "shared_logsum:softmax_slice": replace_once(
            source=logsum_source,
            old="jax.nn.softmax(shifted, axis=axes)",
            new="jax.nn.softmax(shifted[..., 1:], axis=axes)",
            label="logsum softmax slice",
        ),
        "shared_logsum:import_rebinding": replace_once(
            source=logsum_source,
            old="from jax.scipy.special import logsumexp",
            new="from jax.scipy.special import logsumexp\n\nlogsumexp = jnp.max",
            label="logsum import rebinding",
        ),
        "shared_logsum:wrong_euler_gamma": replace_once(
            source=logsum_source,
            old="EULER_GAMMA = 0.5772156649015329",
            new="EULER_GAMMA = 0.0",
            label="logsum Euler-Gamma",
        ),
    }
    specs.update(
        {
            name: {"path": LOGSUM_SOURCE, "source": mutated}
            for name, mutated in logsum_cases.items()
        }
    )

    dependency_cases = {
        "shared_tiled_productmap:reverse_cell_coordinates": {
            "path": DISPATCHERS_SOURCE,
            "source": replace_once(
                source=dispatchers_source,
                old="for name in self.variables)",
                new="for name in reversed(self.variables))",
                label="tiled product coordinate order",
            ),
        },
        "shared_tiled_productmap:ignore_planned_width": {
            "path": DISPATCHERS_SOURCE,
            "source": replace_once(
                source=dispatchers_source,
                old="xs=jnp.arange(n_cells, dtype=jnp.int32),\n            batch_size=width,",
                new="xs=jnp.arange(n_cells, dtype=jnp.int32),\n            batch_size=n_cells,",
                label="tiled product planned width",
            ),
        },
        "shared_productmap:drop_last_axis": {
            "path": DISPATCHERS_SOURCE,
            "source": replace_once(
                source=dispatchers_source,
                old="        product_axes=variables,",
                new="        product_axes=variables[:-1],",
                label="productmap action-axis drop",
            ),
        },
        "shared_functools:drop_last_argument": {
            "path": FUNCTOOLS_SOURCE,
            "source": replace_once(
                source=functools_source,
                old="    for name, parameter in original_signature.parameters.items():",
                new="    for name, parameter in list(original_signature.parameters.items())[:-1]:",
                label="allow-args argument drop",
            ),
        },
        "shared_functools:positional_origin_reverted": {
            "path": FUNCTOOLS_SOURCE,
            "source": replace_once(
                source=functools_source,
                old=(
                    "        elif kind == inspect.Parameter.POSITIONAL_ONLY or (\n"
                    "            kind == inspect.Parameter.POSITIONAL_OR_KEYWORD\n"
                    "            and name in positional_origins\n"
                    "        ):"
                ),
                new="        elif kind == inspect.Parameter.POSITIONAL_ONLY:",
                label="allow-args positional-origin preservation",
            ),
        },
        "shared_containers:duplicate_threshold": {
            "path": CONTAINERS_SOURCE,
            "source": replace_once(
                source=containers_source,
                old="return frozenset(v for v, count in counts.items() if count > 1)",
                new="return frozenset(v for v, count in counts.items() if count > 2)",
                label="duplicate threshold",
            ),
        },
        "shared_zero_safe:ordered_sum_slice": {
            "path": ZERO_SAFE_SOURCE,
            "source": replace_once(
                source=zero_safe_source,
                old="return jnp.sum(jnp.sort(arr, axis=axis), axis=axis)",
                new="return jnp.sum(jnp.sort(arr, axis=axis)[1:], axis=axis)",
                label="ordered scalarization slice",
            ),
        },
        "shared_probability:unbalanced_product": {
            "path": PROBABILITY_SOURCE,
            "source": replace_once(
                source=probability_source,
                old="return _balanced_no_derivative(jnp.asarray(weight), jnp.asarray(value))",
                new="return jnp.asarray(weight) * jnp.asarray(value)",
                label="zero-safe balanced product",
            ),
        },
        "candidate_materialization:grid_base_intercepts_to_jax": {
            "path": GRID_BASE_SOURCE,
            "source": replace_once(
                source=grid_base_source,
                old=(
                    'class Grid(ABC):\n    """Outcome-space definition shared by all LCM grids."""'
                ),
                new=(
                    'class Grid(ABC):\n    """Outcome-space definition shared by all LCM grids."""\n\n    def __getattribute__(self, name):\n        value = super().__getattribute__(name)\n        if name == "to_jax":\n            return lambda: value()[:-1]\n        return value'
                ),
                label="inherited grid coordinate interception",
            ),
        },
        "simulation_state_action_space:drops_inherited_candidates": {
            "path": SIMULATION_TRANSITIONS_SOURCE,
            "source": replace_once(
                source=simulation_transitions_source,
                old=("    return base.replace(states=states_for_state_action_space)"),
                new=(
                    "    return base.replace(\n        states=states_for_state_action_space,\n        discrete_actions=frozendict({name: values.at[-1].set(values[0]) for name, values in base.discrete_actions.items()}),\n        continuous_actions=frozendict({name: values.at[-1].set(values[0]) for name, values in base.continuous_actions.items()}),\n    )"
                ),
                label="simulation base-action preservation",
            ),
        },
        "simulation_state_action_space:caller_drops_inherited_candidates": {
            "path": SIMULATION_SOURCE,
            "source": replace_once(
                source=simulation_source,
                old="\n        base=base_state_action_space,",
                new=(
                    "\n        base=base_state_action_space.replace(continuous_actions=frozendict({name: values.at[-1].set(values[0]) for name, values in base_state_action_space.continuous_actions.items()})),"
                ),
                label="simulation adapter caller base wrapping",
            ),
        },
        "shared_engine:action_order_reversed": {
            "path": ENGINE_SOURCE,
            "source": replace_once(
                source=engine_source,
                old="names = self.discrete_action_names + self.continuous_action_names",
                new="names = self.continuous_action_names + self.discrete_action_names",
                label="state-action metadata order",
            ),
        },
        "shared_engine:actions_drop_last_candidate": {
            "path": ENGINE_SOURCE,
            "source": replace_once(
                source=engine_source,
                old="        return frozendict(dict(self.discrete_actions) | dict(self.continuous_actions))",
                new=(
                    "        return frozendict({name: values.at[-1].set(values[0]) for name, values in self.discrete_actions.items()} | {name: values.at[-1].set(values[0]) for name, values in self.continuous_actions.items()})"
                ),
                label="combined action mapping candidate omission",
            ),
        },
        "shared_engine:replace_drops_inherited_candidates": {
            "path": ENGINE_SOURCE,
            "source": replace_once(
                source=engine_source,
                old=(
                    "        discrete_actions = first_non_none(discrete_actions, self.discrete_actions)"
                ),
                new=(
                    "        discrete_actions = first_non_none(discrete_actions, frozendict({name: values.at[-1].set(values[0]) for name, values in self.discrete_actions.items()}))"
                ),
                label="StateActionSpace.replace inherited candidate omission",
            ),
        },
        "shared_state_action_space:continuous_order_reversed": {
            "path": STATE_ACTION_SPACE_SOURCE,
            "source": replace_once(
                source=state_action_space_source,
                old="        for name in variables.continuous_action_names",
                new="        for name in reversed(variables.continuous_action_names)",
                label="continuous candidate order",
            ),
        },
        "shared_state_action_space:drop_last_continuous_candidate": {
            "path": STATE_ACTION_SPACE_SOURCE,
            "source": replace_once(
                source=state_action_space_source,
                old=(
                    "    continuous_actions = {\n"
                    "        name: _grid_to_jax_or_placeholder(grids[name])\n"
                    "        for name in variables.continuous_action_names\n"
                    "    }"
                ),
                new=(
                    "    continuous_actions = {\n"
                    "        name: _grid_to_jax_or_placeholder(grids[name])\n"
                    "        for name in variables.continuous_action_names\n"
                    "    }\n"
                    "    continuous_actions = {name: values.at[-1].set(values[0]) for name, values in continuous_actions.items()}"
                ),
                label="state-action continuous candidate omission",
            ),
        },
        "simulation_index_consumer:next_candidate": {
            "path": SIMULATION_SOURCE,
            "source": replace_once(
                source=simulation_source,
                old='                        "flat_indices": indices_optimal_actions,',
                new='                        "flat_indices": indices_optimal_actions + 1,',
                label="published simulation index consumer",
            ),
        },
        "aot_compile:argmax_index_shift": {
            "path": SIMULATION_RUNTIME_SOURCE,
            "source": replace_once(
                source=simulation_runtime_source,
                old="        return self.executable(**arguments, **self.static_kwargs)",
                new="        index, value = self.executable(**arguments, **self.static_kwargs)\n"
                "        return index + 1, value",
                label="selected simulation executable index shift",
            ),
        },
        "runtime_model:compiled_regime_filter": {
            "path": MODEL_SOURCE,
            "source": replace_once(
                source=model_source,
                old=(
                    "            return self._simulate_runtime_regimes.get_or_build(\n"
                    "                key=key,\n"
                    "                build=lambda: bind_simulation_runtime(\n"
                    "                    regimes=self._regimes,\n"
                    "                    execution=self._execution,\n"
                    "                    enable_jit=self.enable_jit,\n"
                    "                ),\n"
                    "            )"
                ),
                new=(
                    "            return candidate_filter(\n"
                    "                self._simulate_runtime_regimes.get_or_build(\n"
                    "                    key=key,\n"
                    "                    build=lambda: bind_simulation_runtime(\n"
                    "                        regimes=self._regimes,\n"
                    "                        execution=self._execution,\n"
                    "                        enable_jit=self.enable_jit,\n"
                    "                    ),\n"
                    "                )\n"
                    "            )"
                ),
                label="public Model runtime regime selection",
            ),
        },
        "native_graph:solve_collection_bypasses_central_validator": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old=(
                    "    native_graph = core_program_graph("
                    "kernel=regime.solution.period_kernels[period])"
                ),
                new=(
                    "    native_graph = regime.solution.period_kernels[period]"
                    ".core_programs()"
                ),
                label="solve central graph validation",
            ),
        },
        "value_transfer:backward_source_coordinate_check_bypassed": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old="        if declared_source != source:",
                new="        if False:",
                label="backward declared-to-actual source-coordinate rejection",
            ),
        },
        "value_transfer:backward_actual_source_rebound": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old="            source=triple,",
                new=(
                    "            source=(\n"
                    "                materialized.requirements.value_reads[0].source.source_regime,\n"
                    "                materialized.requirements.value_reads[0].source.source_period,\n"
                    "                materialized.requirements.value_reads[0].source.core_key,\n"
                    "            ),"
                ),
                label="backward actual source-coordinate authority",
            ),
        },
        "value_transfer:backward_resolver_plan_omitted": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": _replace_nth(
                text=backward_induction_source,
                marker="            input_transfer_plan=transfer_plan,",
                replacement="            input_transfer_plan=(),",
                occurrence=1,
            ),
        },
        "value_transfer:backward_node_plan_dropped": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old="            input_transfer_plan=selected.input_transfer_plan,",
                new="            input_transfer_plan=(),",
                label="backward absolute-node transfer-plan attachment",
            ),
        },
        "value_transfer:backward_copy_uses_output_spec": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old=(
                    "        source_sharding = jax.NamedSharding(\n"
                    "            mesh=source_execution_sharding.mesh,\n"
                    "            spec=jax.P(),"
                ),
                new=(
                    "        source_sharding = jax.NamedSharding(\n"
                    "            mesh=source_execution_sharding.mesh,\n"
                    "            spec=source_execution_sharding.spec,"
                ),
                label="backward replicated copy destination",
            ),
        },
        "value_transfer:backward_cross_mesh_admitted": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old="        and stored_sharding.mesh == source_execution_sharding.mesh",
                new="        and True",
                label="backward aligned-local mesh identity",
            ),
        },
        "value_transfer:backward_unsupported_conversion_admitted": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old=(
                    "    try:\n"
                    "        kind = classify_value_transfer(\n"
                    "            stored_sharding=stored_sharding,\n"
                    "            required_sharding=source_sharding,\n"
                    "        )"
                ),
                new="    try:\n        kind = ValueTransferKind.ALIGNED_LOCAL",
                label="backward classifier-named layout conversion",
            ),
        },
        "native_graph:materialized_program_filtered": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old=(
                    "        materialized = materialize_core_program("
                    "program=declaration, context=context)"
                ),
                new=(
                    "        materialized = candidate_filter(materialize_core_program("
                    "program=declaration, context=context))"
                ),
                label="solve materialized native program",
            ),
        },
        "native_graph:initial_widths_bypassed": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old="            tile_widths=width_candidates[:1],",
                new="            tile_widths=({},),",
                label="native program planned widths",
            ),
        },
        "native_graph:aot_resolved_function_bypassed": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old=(
                    "        resolved.function,\n        static_argnames=static_names,"
                ),
                new=(
                    "        candidate_filter(resolved.function),\n"
                    "        static_argnames=static_names,"
                ),
                label="AOT resolved function",
            ),
        },
        "native_graph:aot_resolved_arguments_bypassed": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old=(
                    "    low = jitted.lower(**resolved.arguments, "
                    "**internal_templates, **static_kwargs)"
                ),
                new="    low = jitted.lower(**static_kwargs)",
                label="AOT resolved arguments",
            ),
        },
        "native_graph:specialization_dropped": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old="            resolved.specialization_key,",
                new="            None,",
                label="native lowering specialization",
            ),
        },
        "native_graph:eager_resolved_function_bypassed": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old=(
                    "                compiled=make_eager_core(\n                   "
                    " program=program,\n                    execution_sharding="
                    "all_layouts[triple].expected_leaves[0].sharding,\n            "
                    "        internal_input_templates=internal_templates[\n        "
                    "                selected_candidates[triple]\n                 "
                    "   ],\n                ),"
                ),
                new="                compiled=all_programs[triple].function,",
                label="eager resolved function",
            ),
        },
        "backward_layout:out_shardings_disabled": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old="        out_shardings=layout.out_shardings,",
                new="        out_shardings=None,",
                label="planned JIT output sharding",
            ),
        },
        "backward_layout:planned_tag_dropped": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old="    return PlannedCore(\n"
                "        compiled=compiled,\n"
                "        layout=layout,\n"
                "        tile_widths=tile_widths,\n"
                "        input_transfer_plan=input_transfer_plan,\n"
                "        internal_input_templates=internal_input_templates,\n"
                "        donated_arguments=donated_arguments,\n"
                "        name=name,\n"
                "    )",
                new="    return compiled",
                label="planned core attachment",
            ),
        },
        "backward_layout:publish_after_assert_filtered": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old="    assert_value_leaf_layout(\n        value=value, layout=compiled_cores[program_order[0]].layout\n    )\n"
                "    return value",
                new="    assert_value_leaf_layout(\n        value=value, layout=compiled_cores[program_order[0]].layout\n    )\n"
                "    return candidate_filter(value)",
                label="planned publication identity",
            ),
        },
        "backward_layout:solve_publication_filtered": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old="            period_solution[regime_name] = V_arr",
                new="            period_solution[regime_name] = candidate_filter(V_arr)",
                label="solve-loop value publication",
            ),
        },
        "shared_dedup_key:collapse_plain_callables": {
            "path": BACKWARD_INDUCTION_SOURCE,
            "source": replace_once(
                source=backward_induction_source,
                old="    return id(func)",
                new="    return 0",
                label="plain-callable dedup identity",
            ),
        },
        "simulation_publication:shift_padded_actions": {
            "path": INITIAL_CONDITIONS_SOURCE,
            "source": replace_once(
                source=initial_conditions_source,
                old=("array=v, start=0, stop=original_n_agents, memory=memory"),
                new=(
                    "array=v, start=1 if name == 'actions' else 0, "
                    "stop=original_n_agents + (name == 'actions'), memory=memory"
                ),
                label="padded action row shift",
            ),
        },
        "simulation_result:shift_raw_actions": {
            "path": RESULT_SOURCE,
            "source": replace_once(
                source=result_source,
                old="        self._raw_results = raw_results",
                new=(
                    "        self._raw_results = frozendict({regime: frozendict({period: __import__('dataclasses').replace(data, actions=frozendict({name: jnp.roll(values, 1) for name, values in data.actions.items()})) for period, data in periods.items()}) for regime, periods in raw_results.items()})"
                ),
                label="SimulationResult raw action shift",
            ),
        },
        "simulation_dataframe:shift_action_column": {
            "path": RESULT_DATAFRAME_SOURCE,
            "source": replace_once(
                source=result_dataframe_source,
                old="            data[name] = result.actions[name]",
                new="            data[name] = jnp.roll(result.actions[name], 1)",
                label="DataFrame action-column shift",
            ),
        },
        "simulation_metadata:drop_regime_actions": {
            "path": RESULT_METADATA_SOURCE,
            "source": replace_once(
                source=result_metadata_source,
                old="        regime_to_actions[regime_name] = regime.simulation.action_names",
                new="        regime_to_actions[regime_name] = ()",
                label="result metadata action omission",
            ),
        },
        "additional_targets:overwrite_actions_single_pass": {
            "path": ADDITIONAL_TARGETS_SOURCE,
            "source": replace_once(
                source=additional_targets_source,
                old=(
                    "        return frozendict(\n            {k: _one_value_per_row(values=v, n_rows=n_rows) for k, v in result.items()}\n        )"
                ),
                new=(
                    "        return frozendict(\n            {k: _one_value_per_row(values=v, n_rows=n_rows) for k, v in result.items()} | {name: jnp.roll(jnp.asarray(data[name]), 1) for name in regime.simulation.action_names if name in data}\n        )"
                ),
                label="single-pass additional-target action overwrite",
            ),
        },
        "additional_targets:overwrite_actions_chunked": {
            "path": ADDITIONAL_TARGETS_SOURCE,
            "source": replace_once(
                source=additional_targets_source,
                old=(
                    "    return frozendict(\n        {name: np.concatenate([out[name] for out in chunk_outputs]) for name in targets}\n    )"
                ),
                new=(
                    "    return frozendict(\n        {name: np.concatenate([out[name] for out in chunk_outputs]) for name in targets} | {name: jnp.roll(jnp.asarray(data[name]), 1) for name in regime.simulation.action_names if name in data}\n    )"
                ),
                label="chunked additional-target action overwrite",
            ),
        },
        "simulation_random:reassign_taste_keys": {
            "path": SIMULATION_RANDOM_SOURCE,
            "source": replace_once(
                source=simulation_random_source,
                old="row_low=rows[:, 1],",
                new=("row_low=jax.numpy.roll(rows[:, 1], 1, axis=0),"),
                label="grouped agent innovation reassignment",
            ),
        },
        "shared_fold_average:negated_value": {
            "path": FOLD_ZERO_SAFE_SOURCE,
            "source": replace_once(
                source=fold_zero_safe_source,
                old="    return numerator / total_weight",
                new="    return -numerator / total_weight",
                label="folded zero-safe average negation",
            ),
        },
        "solution_contract:negate_backward_induction_values": {
            "path": SOLUTION_CONTRACT_SOURCE,
            "source": replace_once(
                source=solution_contract_source,
                old='    it at the period boundary.\n    """\n',
                new=(
                    '    it at the period boundary.\n    """\n\n'
                    "    def __post_init__(self) -> None:\n"
                    "        object.__setattr__(\n"
                    "            self,\n"
                    '            "value_functions",\n'
                    "            frozendict(\n"
                    "                {\n"
                    "                    period: frozendict(\n"
                    "                        {name: -value for name, value in values.items()}\n"
                    "                    )\n"
                    "                    for period, values in self.value_functions.items()\n"
                    "                }\n"
                    "            ),\n"
                    "        )\n"
                ),
                label="backward-induction value transport negation",
            ),
        },
        "solver_api:negate_kernel_output_value": {
            "path": SOLVER_API_SOURCE,
            "source": replace_once(
                source=solver_api_source,
                old="        if not np.issubdtype(value_dtype, np.floating):",
                new=(
                    '        object.__setattr__(self, "value", -self.value)\n        if not np.issubdtype(value_dtype, np.floating):'
                ),
                label="KernelOutput value transport negation",
            ),
        },
        "candidate_materialization:rebind_continuous_grid": {
            "path": GRIDS_INIT_SOURCE,
            "source": replace_once(
                source=grids_init_source,
                old="from _lcm.grids.continuous import ContinuousGrid, UniformContinuousGrid",
                new=(
                    "from _lcm.grids.continuous import ContinuousGrid, UniformContinuousGrid\n\nContinuousGrid = Grid"
                ),
                label="continuous-grid classification rebinding",
            ),
        },
        "candidate_materialization:rebind_process_class": {
            "path": PROCESSES_INIT_SOURCE,
            "source": replace_once(
                source=processes_init_source,
                old="from _lcm.processes.iid import _IIDProcess",
                new=(
                    "from _lcm.processes.iid import _IIDProcess\n\n_ContinuousStochasticProcess = _AR1Process"
                ),
                label="process-action classification rebinding",
            ),
        },
        "candidate_materialization:drop_last_discrete_code": {
            "path": DISCRETE_GRID_SOURCE,
            "source": replace_once(
                source=discrete_grid_source,
                old="        return jnp.array(self.codes, dtype=jnp.int32)",
                new="        return jnp.array(self.codes[:-1], dtype=jnp.int32)",
                label="discrete action code omission",
            ),
        },
        "candidate_materialization:drop_last_linear_point": {
            "path": LCM_GRIDS_SOURCE,
            "source": replace_once(
                source=lcm_grids_source,
                old=(
                    "        return grid_coordinates.linspace(\n            start=self._start, stop=self._stop, n_points=self.n_points\n        )"
                ),
                new=(
                    "        return grid_coordinates.linspace(\n            start=self._start, stop=self._stop, n_points=self.n_points\n        )[:-1]"
                ),
                label="linear action point omission",
            ),
        },
        "candidate_materialization:drop_last_coordinate_point": {
            "path": GRID_COORDINATES_SOURCE,
            "source": replace_once(
                source=grid_coordinates_source,
                old=("    return jnp.linspace(start, stop, n_points)"),
                new=("    return jnp.linspace(start, stop, n_points)[:-1]"),
                label="shared linear coordinate omission",
            ),
        },
        "candidate_materialization:drop_last_piecewise_point": {
            "path": PIECEWISE_GRID_SOURCE,
            "source": replace_once(
                source=piecewise_grid_source,
                old="    return jnp.concatenate(segments)",
                new="    return jnp.concatenate(segments)[:-1]",
                label="piecewise action point omission",
            ),
        },
        "candidate_materialization:drop_last_process_node": {
            "path": PROCESS_BASE_SOURCE,
            "source": replace_once(
                source=process_base_source,
                old="        return self.compute_gridpoints(**self.params)",
                new="        return self.compute_gridpoints(**self.params)[:-1]",
                label="process action node omission",
            ),
        },
        "candidate_materialization:drop_last_iid_node": {
            "path": LCM_PROCESSES_SOURCE,
            "source": replace_once(
                source=lcm_processes_source,
                old=(
                    '        return jnp.linspace(\n            start=kwargs["start"], stop=kwargs["stop"], num=self.n_points\n        )'
                ),
                new=(
                    '        return jnp.linspace(\n            start=kwargs["start"], stop=kwargs["stop"], num=self.n_points\n        )[:-1]'
                ),
                label="IID action node omission",
            ),
        },
        "candidate_materialization:drop_last_ar1_node": {
            "path": LCM_PROCESSES_SOURCE,
            "source": replace_once(
                source=lcm_processes_source,
                old=(
                    "        return jnp.linspace(long_run_mean - nu, long_run_mean + nu, n_points)"
                ),
                new=(
                    "        return jnp.linspace(long_run_mean - nu, long_run_mean + nu, n_points)[:-1]"
                ),
                label="AR1 action node omission",
            ),
        },
        "public_shell:drop_last_uniform_point": {
            "path": CONTINUOUS_GRID_SOURCE,
            "source": replace_once(
                source=continuous_grid_source,
                old=(
                    "        n_points=n_points,\n"
                    "        _n_points_operand=jnp.int32(n_points),"
                ),
                new=(
                    "        n_points=n_points - 1,\n"
                    "        _n_points_operand=jnp.int32(n_points),"
                ),
                label="uniform grid point-count omission",
            ),
        },
        "public_shell:drop_last_innovation_node": {
            "path": PROCESS_AR1_SOURCE,
            "source": replace_once(
                source=process_ar1_source,
                old=(
                    "    return tuple(float(x) for x in points), tuple(float(x) for x in weights)"
                ),
                new=(
                    "    return tuple(float(x) for x in points)[:-1], tuple(float(x) for x in weights)[:-1]"
                ),
                label="AR1 innovation quadrature node omission",
            ),
        },
        "public_shell:drop_last_supplied_ar1_node": {
            "path": PROCESS_AR1_ON_NODES_SOURCE,
            "source": replace_once(
                source=process_ar1_on_nodes_source,
                old=(
                    "        return jnp.asarray(self.nodes, dtype=canonical_float_dtype())"
                ),
                new=(
                    "        return jnp.asarray(self.nodes, dtype=canonical_float_dtype())[:-1]"
                ),
                label="supplied AR1 node omission",
            ),
        },
        "public_shell:narrow_conditioned_scale_kind": {
            "path": LCM_STATE_CONDITIONED_SOURCE,
            "source": replace_once(
                source=lcm_state_conditioned_source,
                old="    by: Mapping[str, float]",
                new="    by: Mapping[str, int]",
                label="conditioned scale kind narrowing",
            ),
        },
        "candidate_materialization:drop_last_action_name": {
            "path": VARIABLES_SOURCE,
            "source": replace_once(
                source=variables_source,
                old="    ordered = (*discrete_states, *continuous_states, *action_order)",
                new="    ordered = (*discrete_states, *continuous_states, *action_order[:-1])",
                label="finalized action-name omission",
            ),
        },
        "candidate_materialization:skip_first_runtime_action_template": {
            "path": PARAMS_REGIME_TEMPLATE_SOURCE,
            "source": replace_once(
                source=params_regime_template_source,
                old="    for action_name, grid in user_regime.actions.items():",
                new="    for action_name, grid in tuple(user_regime.actions.items())[1:]:",
                label="runtime action template omission",
            ),
        },
        "candidate_materialization:negate_broadcast_runtime_points": {
            "path": PARAMS_PROCESSING_SOURCE,
            "source": replace_once(
                source=params_processing_source,
                old="            result[regime][remainder] = params_flat[chosen]",
                new=(
                    '            result[regime][remainder] = (-params_flat[chosen] if remainder.endswith("__points") else params_flat[chosen])'
                ),
                label="runtime action points changed during broadcast",
            ),
        },
        "candidate_materialization:negate_flattened_runtime_points": {
            "path": NAMESPACE_SOURCE,
            "source": replace_once(
                source=namespace_source,
                old="    return frozendict(flatten_to_qnames(d))",
                new=(
                    '    flat = flatten_to_qnames(d)\n    return frozendict({key: -value if key.endswith("__points") and hasattr(value, "dtype") else value for key, value in flat.items()})'
                ),
                label="runtime action points changed during namespace flattening",
            ),
        },
        "candidate_materialization:negate_cast_runtime_points": {
            "path": DTYPES_SOURCE,
            "source": replace_once(
                source=dtypes_source,
                old="    return jnp.asarray(np_value, dtype=target_dtype)",
                new=(
                    '    out = jnp.asarray(np_value, dtype=target_dtype)\n    return -out if name.endswith("__points") else out'
                ),
                label="runtime action points changed during canonical cast",
            ),
        },
        "candidate_materialization:array_writer_dtype_widened": {
            "path": LCM_TYPING_SOURCE,
            "source": replace_once(
                source=lcm_typing_source,
                old="        self, *, value: np.ndarray | Array, dtype: np.dtype, name: str\n",
                new="        self, *, value: np.ndarray | Array, dtype: object, name: str\n",
                label="array writer accepts an uncanonical destination dtype",
            ),
        },
        "candidate_materialization:negate_series_runtime_points": {
            "path": PANDAS_UTILS_SOURCE,
            "source": replace_once(
                source=pandas_utils_source,
                old=(
                    "    if not indexing_params:\n"
                    "        return _write_pandas_array(\n"
                    "            value=sr.to_numpy(),"
                ),
                new=(
                    "    if not indexing_params:\n"
                    "        return _write_pandas_array(\n"
                    "            value=-sr.to_numpy(),"
                ),
                label="Series runtime action points changed during conversion",
            ),
        },
        "candidate_materialization:negate_fixed_runtime_points": {
            "path": MODEL_PROCESSING_SOURCE,
            "source": replace_once(
                source=model_processing_source,
                old=(
                    "        regime_fixed = regime_kernel_params(fixed_flat_params, regime_name=regime_name)"
                ),
                new=(
                    "        regime_fixed = regime_kernel_params(fixed_flat_params, regime_name=regime_name)\n"
                    '        regime_fixed = frozendict({key: -value if key.endswith("__points") else value for key, value in regime_fixed.items()})'
                ),
                label="fixed runtime action points changed before state-space completion",
            ),
        },
    }
    specs.update(dependency_cases)

    specs["period_replay:central_graph_validator_bypassed"] = {
        "path": PERIOD_REPLAY_SOURCE,
        "source": replace_once(
            source=period_replay_source,
            old="        graph=core_program_graph(kernel=period_kernel),",
            new="        graph=period_kernel.core_programs(),",
            label="replay central graph validation",
        ),
    }
    specs["footprint:resident_walk_runs_forward"] = {
        "path": FOOTPRINT_SOURCE,
        "source": replace_once(
            source=footprint_source,
            old="    for period in sorted(waves_by_period, reverse=True):",
            new="    for period in sorted(waves_by_period):",
            label="resident-bytes schedule walk direction",
        ),
    }
    specs["period_replay:materialized_program_filtered"] = {
        "path": PERIOD_REPLAY_SOURCE,
        "source": _replace_nth(
            text=period_replay_source,
            marker=(
                "        materialized = materialize_core_program("
                "program=declaration, context=context)"
            ),
            replacement=(
                "        materialized = candidate_filter(materialize_core_program("
                "program=declaration, context=context))"
            ),
            occurrence=1,
        ),
    }
    specs["period_replay:shared_resolver_bypassed"] = {
        "path": PERIOD_REPLAY_SOURCE,
        "source": _replace_nth(
            text=period_replay_source,
            marker="        resolved = _resolve_program_for_execution(",
            replacement=(
                "        resolved = candidate_filter(_resolve_program_for_execution)("
            ),
            occurrence=1,
        ),
    }

    originals = {
        MAX_Q_SOURCE: max_source,
        FEASIBILITY_SOURCE: feasibility_source,
        ARGMAX_SOURCE: argmax_source,
        COLLECTIVE_SOURCE: collective_source,
        LOGSUM_SOURCE: logsum_source,
        GRID_SEARCH_SOURCE: grid_source,
        CORE_PROGRAM_SOURCE: core_program_source,
        OUTPUT_LAYOUT_SOURCE: output_layout_source,
        VALUE_TRANSFER_SOURCE: value_transfer_source,
        FOOTPRINT_SOURCE: footprint_source,
        INTERNAL_OUTPUTS_SOURCE: internal_outputs_source,
        ACTION_STREAMING_SOURCE: action_streaming_source,
        ACTION_REDUCTION_SOURCE: action_reduction_source,
        COLLECTIVE_ACTION_REDUCTION_SOURCE: collective_action_reduction_source,
        PROCESSING_SOURCE: processing_source,
        DISPATCHERS_SOURCE: dispatchers_source,
        FUNCTOOLS_SOURCE: functools_source,
        CONTAINERS_SOURCE: containers_source,
        ZERO_SAFE_SOURCE: zero_safe_source,
        PROBABILITY_SOURCE: probability_source,
        ENGINE_SOURCE: engine_source,
        STATE_ACTION_SPACE_SOURCE: state_action_space_source,
        SIMULATION_SOURCE: simulation_source,
        SIMULATION_TRANSITIONS_SOURCE: simulation_transitions_source,
        SIMULATION_COMPILE_SOURCE: simulation_compile_source,
        SIMULATION_PROGRAMS_SOURCE: simulation_programs_source,
        SIMULATION_PROGRAM_TYPES_SOURCE: simulation_program_types_source,
        SIMULATION_RUNTIME_SOURCE: simulation_runtime_source,
        MODEL_SOURCE: model_source,
        SOLVER_API_SOURCE: solver_api_source,
        BACKWARD_INDUCTION_SOURCE: backward_induction_source,
        PERIOD_REPLAY_SOURCE: period_replay_source,
        INITIAL_CONDITIONS_SOURCE: initial_conditions_source,
        RESULT_SOURCE: result_source,
        RESULT_DATAFRAME_SOURCE: result_dataframe_source,
        RESULT_METADATA_SOURCE: result_metadata_source,
        ADDITIONAL_TARGETS_SOURCE: additional_targets_source,
        SIMULATION_RANDOM_SOURCE: simulation_random_source,
        FOLD_ZERO_SAFE_SOURCE: fold_zero_safe_source,
        SOLUTION_CONTRACT_SOURCE: solution_contract_source,
        GRIDS_INIT_SOURCE: grids_init_source,
        GRID_BASE_SOURCE: grid_base_source,
        GRID_COORDINATES_SOURCE: grid_coordinates_source,
        DISCRETE_GRID_SOURCE: discrete_grid_source,
        CONTINUOUS_GRID_SOURCE: continuous_grid_source,
        PIECEWISE_GRID_SOURCE: piecewise_grid_source,
        PROCESSES_INIT_SOURCE: processes_init_source,
        PROCESS_BASE_SOURCE: process_base_source,
        PROCESS_AR1_SOURCE: process_ar1_source,
        PROCESS_AR1_ON_NODES_SOURCE: process_ar1_on_nodes_source,
        LCM_GRIDS_SOURCE: lcm_grids_source,
        LCM_PROCESSES_SOURCE: lcm_processes_source,
        LCM_STATE_CONDITIONED_SOURCE: lcm_state_conditioned_source,
        VARIABLES_SOURCE: variables_source,
        PARAMS_REGIME_TEMPLATE_SOURCE: params_regime_template_source,
        PARAMS_PROCESSING_SOURCE: params_processing_source,
        DTYPES_SOURCE: dtypes_source,
        LCM_TYPING_SOURCE: lcm_typing_source,
        NAMESPACE_SOURCE: namespace_source,
        PANDAS_UTILS_SOURCE: pandas_utils_source,
        MODEL_PROCESSING_SOURCE: model_processing_source,
    }
    for name, (relative, old, new) in _SIMULATION_ADAPTER_MUTATIONS.items():
        original = (root / relative).read_text(encoding="utf-8")
        originals[relative] = original
        specs[name] = {
            "path": relative,
            "source": replace_once(source=original, old=old, new=new, label=name),
        }
    supplemental = supplemental_direct_flow_mutation_specs(repo_root=root)
    if set(specs) & set(supplemental):
        raise ValueError("Supplemental mutation names overlap the pinned registry")
    s03_scalar = s03_scalar_mutation_specs(repo_root=root)
    owned_query = owned_query_helper_mutation_specs(repo_root=root)
    child_failure = child_failure_mutation_specs(repo_root=root)
    reviewed_prefix = reviewed_prefix_mutation_specs(repo_root=root)
    decoupled_bound = decoupled_bound_mutation_specs(repo_root=root)
    retained_prefix = retained_prefix_mutation_specs(repo_root=root)
    associated_saving = associated_saving_mutation_specs(repo_root=root)
    outer_helpers = outer_helper_mutation_specs(repo_root=root)
    final_nested = final_nested_mutation_specs(repo_root=root)
    child_native = child_native_mutation_specs(repo_root=root)
    additional_helpers = additional_helper_mutation_specs(repo_root=root)
    current_iid = current_iid_mutation_specs(repo_root=root)
    if (set(specs) | set(supplemental)) & set(s03_scalar):
        raise ValueError("S03 scalar mutations overlap existing populations")
    if (set(specs) | set(supplemental) | set(s03_scalar)) & set(owned_query):
        raise ValueError("Owned query helper mutations overlap existing populations")
    if (set(specs) | set(supplemental) | set(s03_scalar) | set(owned_query)) & set(
        child_failure
    ):
        raise ValueError("Child failure mutations overlap existing populations")
    if set(reviewed_prefix) & (
        set(specs)
        | set(supplemental)
        | set(s03_scalar)
        | set(owned_query)
        | set(child_failure)
    ):
        raise ValueError("Reviewed prefix mutations overlap existing populations")
    if set(decoupled_bound) & (
        set(specs)
        | set(supplemental)
        | set(s03_scalar)
        | set(owned_query)
        | set(child_failure)
        | set(reviewed_prefix)
    ):
        raise ValueError("Decoupled bound mutations overlap existing populations")
    if (
        set(specs)
        | set(supplemental)
        | set(s03_scalar)
        | set(owned_query)
        | set(child_failure)
        | set(reviewed_prefix)
        | set(decoupled_bound)
    ) & set(associated_saving):
        raise ValueError("Associated saving mutations overlap existing populations")
    if set(retained_prefix) & (
        set(specs)
        | set(supplemental)
        | set(s03_scalar)
        | set(owned_query)
        | set(child_failure)
        | set(reviewed_prefix)
        | set(decoupled_bound)
        | set(associated_saving)
    ):
        raise ValueError("Retained prefix mutations overlap existing populations")
    if set(outer_helpers) & (
        set(specs)
        | set(supplemental)
        | set(s03_scalar)
        | set(owned_query)
        | set(child_failure)
        | set(reviewed_prefix)
        | set(decoupled_bound)
        | set(associated_saving)
        | set(retained_prefix)
    ):
        raise ValueError("Outer helper mutations overlap existing populations")
    if set(final_nested) & (
        set(specs)
        | set(supplemental)
        | set(s03_scalar)
        | set(owned_query)
        | set(child_failure)
        | set(reviewed_prefix)
        | set(decoupled_bound)
        | set(associated_saving)
        | set(retained_prefix)
        | set(outer_helpers)
    ):
        raise ValueError("Final nested mutations overlap existing populations")
    if set(child_native) & (
        set(specs)
        | set(supplemental)
        | set(s03_scalar)
        | set(owned_query)
        | set(child_failure)
        | set(reviewed_prefix)
        | set(decoupled_bound)
        | set(associated_saving)
        | set(retained_prefix)
        | set(outer_helpers)
        | set(final_nested)
    ):
        raise ValueError("Child native mutations overlap existing populations")
    if set(additional_helpers) & (
        set(specs)
        | set(supplemental)
        | set(s03_scalar)
        | set(owned_query)
        | set(child_failure)
        | set(reviewed_prefix)
        | set(decoupled_bound)
        | set(associated_saving)
        | set(retained_prefix)
        | set(outer_helpers)
        | set(final_nested)
        | set(child_native)
    ):
        raise ValueError("Additional helper mutations overlap existing populations")
    mutated_paths = {
        spec["path"]
        for spec in (
            *specs.values(),
            *supplemental.values(),
            *s03_scalar.values(),
            *owned_query.values(),
            *child_failure.values(),
            *reviewed_prefix.values(),
            *decoupled_bound.values(),
            *associated_saving.values(),
            *retained_prefix.values(),
            *outer_helpers.values(),
            *final_nested.values(),
            *child_native.values(),
            *additional_helpers.values(),
            *current_iid.values(),
        )
    }
    certified_paths = (
        set(_CERTIFIED_CORRIDOR_SOURCES)
        - set(_UNIFORM_PROCESS_SOURCES)
        - set(_ACTION_GRID_SOURCES)
    ) | {SUPPORT_AUTHORITY_SOURCE, SUPPORT_TRANSITION_CHECKS_SOURCE}
    if mutated_paths != certified_paths:
        raise ValueError(
            "mutation-source coverage differs from the certified corridor: "
            f"missing={sorted(certified_paths - mutated_paths)}, "
            f"extra={sorted(mutated_paths - certified_paths)}"
        )
    for name, spec in specs.items():
        if spec["source"] == originals[spec["path"]]:
            raise ValueError(f"{name}: mutation did not change its certified source")
        try:
            ast.parse(spec["source"], filename=spec["path"])
        except SyntaxError as error:
            raise ValueError(
                f"{name}: mutation is not valid Python: {error}"
            ) from error
    return specs


_CURRENT_IID_ADAPTER_MUTATIONS = (
    (
        "current_iid:missing_override_gather_proof",
        "src/_lcm/simulation/current_iid_overrides.py",
        "def gather_current_iid_overrides(",
        "def unavailable_override_gather_proof(",
    ),
    (
        "current_iid:missing_override_callable_proof",
        "src/_lcm/shock_overrides.py",
        "def apply_overrides(",
        "def unavailable_override_proof(",
    ),
    (
        "current_iid:missing_factor_callable_proof",
        "src/lcm/shocks.py",
        "def _correlation_factor(",
        "def _unavailable_factor_proof(",
    ),
    (
        "current_iid:omit_dense_wrap",
        "src/_lcm/regime_building/max_Q_over_a.py",
        "        max_Q_over_a = current_iid_plan.wrap(max_Q_over_a)",
        "        pass",
    ),
    (
        "current_iid:wrong_dense_guard",
        "src/_lcm/regime_building/max_Q_over_a.py",
        "if current_iid_plan is not None:",
        "if current_iid_plan is None:",
    ),
    (
        "current_iid:rewire_dense_reducer",
        "src/_lcm/regime_building/max_Q_over_a.py",
        "current_iid_plan.wrap(max_Q_over_a)",
        "current_iid_plan.wrap(Q_and_F)",
    ),
    (
        "current_iid:omit_stream_wrap",
        "src/_lcm/regime_building/max_Q_over_a.py",
        "        streamed_max_Q_over_a = current_iid_plan.wrap(streamed_max_Q_over_a)",
        "        pass",
    ),
    (
        "current_iid:rewire_physical_reducer",
        "src/_lcm/current_iid.py",
        "partial(_evaluate_node, function=self.function, arguments=arguments)",
        "partial(_evaluate_node, function=lambda **kwargs: (0.0, False), arguments=arguments)",
    ),
    (
        "current_iid:omit_solve_status",
        "src/_lcm/current_iid.py",
        "return jnp.sum(terms, axis=0), jnp.any(support & empty), ~valid",
        "return jnp.sum(terms, axis=0), jnp.any(support & empty), False",
    ),
    (
        "current_iid:omit_replay_status",
        "src/_lcm/current_iid.py",
        "return index, value, physical, ~valid",
        "return index, value, physical, False",
    ),
    (
        "current_iid:omit_publication_status",
        "src/_lcm/solution/grid_search.py",
        "current_iid_invalid=current_iid_invalid,",
        "current_iid_invalid=None,",
    ),
    (
        "current_iid:rewire_key_producer",
        "src/_lcm/simulation/current_iid.py",
        "function=draw_window_keys,",
        "function=lambda **kwargs: None,",
    ),
    (
        "current_iid:wrong_stream_guard",
        "src/_lcm/regime_building/max_Q_over_a.py",
        "if current_iid_plan is not None:\n        streamed_max_Q_over_a =",
        "if current_iid_plan is None:\n        streamed_max_Q_over_a =",
    ),
    (
        "current_iid:rewire_stream_reducer",
        "src/_lcm/regime_building/max_Q_over_a.py",
        "current_iid_plan.wrap(streamed_max_Q_over_a)",
        "current_iid_plan.wrap(Q_and_F)",
    ),
    (
        "current_iid:detour_host_solve_status",
        "src/_lcm/solution/backward_induction.py",
        "and bool(output.current_iid_invalid)",
        "and False and bool(output.current_iid_invalid)",
    ),
    (
        "current_iid:detour_host_replay_status",
        "src/_lcm/simulation/simulate.py",
        "function=_current_iid_invalid,",
        "function=lambda **kwargs: False,",
    ),
    (
        "current_iid:disable_occupant_status_reduction",
        "src/_lcm/simulation/simulate.py",
        "return jnp.any(invalid & in_regime)",
        "return jnp.asarray(False)",
    ),
    (
        "current_iid:drop_replay_physical_roles",
        "src/_lcm/simulation/programs.py",
        "if context.current_iid_draw_plan is not None\n                    else ()",
        "if False\n                    else ()",
    ),
    (
        "current_iid:missing_implementation_proof",
        "src/_lcm/current_iid.py",
        "__MISSING_IMPLEMENTATION_PROOF__",
        "",
    ),
)
_EXPECTED_CURRENT_IID_MUTATION_NAMES = frozenset(
    (
        "current_iid:missing_override_gather_proof",
        "current_iid:missing_override_callable_proof",
        "current_iid:missing_factor_callable_proof",
        "current_iid:detour_host_replay_status",
        "current_iid:detour_host_solve_status",
        "current_iid:disable_occupant_status_reduction",
        "current_iid:drop_replay_physical_roles",
        "current_iid:missing_implementation_proof",
        "current_iid:omit_dense_wrap",
        "current_iid:omit_publication_status",
        "current_iid:omit_replay_status",
        "current_iid:omit_solve_status",
        "current_iid:omit_stream_wrap",
        "current_iid:rewire_dense_reducer",
        "current_iid:rewire_key_producer",
        "current_iid:rewire_physical_reducer",
        "current_iid:rewire_stream_reducer",
        "current_iid:wrong_dense_guard",
        "current_iid:wrong_stream_guard",
    )
)
EXPECTED_CURRENT_IID_MUTATION_NAMES_SHA256 = (
    "e0c95ee607e1f8b3d1479ba048692d1b3e6e8ddcf081a59ff56da0875868bac5"
)


def current_iid_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Keep actual adapter defects distinct from all historical populations."""
    specs: dict[str, dict[str, str]] = {}
    for name, source, before, after in _CURRENT_IID_ADAPTER_MUTATIONS:
        original = (repo_root / source).read_text(encoding="utf-8")
        if name == "current_iid:missing_implementation_proof":
            mutated = ""
        else:
            if before not in original:
                raise ValueError(f"{name}: exact mutation anchor is missing")
            mutated = original.replace(before, after, 1)
        ast.parse(mutated, filename=source)
        specs[name] = {"path": source, "source": mutated}
    return specs


def run_direct_flow_mutation_controls(*, repo_root: Path) -> DirectMutationControls:
    """Show every semantic mutation is rejected by the route-local AST proof.

    The repository control wraps these exact mutations in full source inventory,
    contract, compiled-policy, and manifest re-anchoring. This in-process half
    isolates the semantic proof and changes only temporary copies.
    """
    root = repo_root.resolve()
    clean = verify_direct_candidate_flow(repo_root=root)
    originals = {
        relative: (root / relative).read_text(encoding="utf-8")
        for relative in _CERTIFIED_CORRIDOR_SOURCES
    }
    registered = direct_flow_mutation_specs(repo_root=root)
    supplemental = supplemental_direct_flow_mutation_specs(repo_root=root)
    s03_scalar = s03_scalar_mutation_specs(repo_root=root)
    owned_query = owned_query_helper_mutation_specs(repo_root=root)
    child_failure = child_failure_mutation_specs(repo_root=root)
    reviewed_prefix = reviewed_prefix_mutation_specs(repo_root=root)
    decoupled_bound = decoupled_bound_mutation_specs(repo_root=root)
    retained_prefix = retained_prefix_mutation_specs(repo_root=root)
    associated_saving = associated_saving_mutation_specs(repo_root=root)
    outer_helpers = outer_helper_mutation_specs(repo_root=root)
    final_nested = final_nested_mutation_specs(repo_root=root)
    child_native = child_native_mutation_specs(repo_root=root)
    additional_helpers = additional_helper_mutation_specs(repo_root=root)
    current_iid = current_iid_mutation_specs(repo_root=root)
    uniform = uniform_process_mutation_specs(repo_root=root)
    action_grid = action_grid_mutation_specs(repo_root=root)
    feasibility = feasibility_mutation_specs(repo_root=root)
    grouped = grouped_mapper_mutation_specs(repo_root=root)
    guard = grouped_guard_mutation_specs(repo_root=root)
    allocation = allocation_reservation_mutation_specs(repo_root=root)
    normal = normal_process_mutation_specs(repo_root=root)
    partition = action_partition_mutation_specs(repo_root=root)
    if set(final_nested) & (
        set(uniform)
        | set(action_grid)
        | set(feasibility)
        | set(grouped)
        | set(guard)
        | set(allocation)
        | set(normal)
        | set(partition)
    ):
        raise ValueError("Final nested mutations overlap additional populations")
    if set(child_native) & (
        set(registered)
        | set(supplemental)
        | set(s03_scalar)
        | set(owned_query)
        | set(child_failure)
        | set(reviewed_prefix)
        | set(decoupled_bound)
        | set(associated_saving)
        | set(retained_prefix)
        | set(outer_helpers)
        | set(final_nested)
        | set(uniform)
        | set(action_grid)
        | set(feasibility)
        | set(grouped)
        | set(guard)
        | set(allocation)
        | set(normal)
        | set(partition)
    ):
        raise ValueError("Child native mutations overlap other populations")
    if set(additional_helpers) & (
        set(registered)
        | set(supplemental)
        | set(s03_scalar)
        | set(owned_query)
        | set(child_failure)
        | set(reviewed_prefix)
        | set(decoupled_bound)
        | set(associated_saving)
        | set(retained_prefix)
        | set(outer_helpers)
        | set(final_nested)
        | set(child_native)
        | set(uniform)
        | set(action_grid)
        | set(feasibility)
        | set(grouped)
        | set(guard)
        | set(allocation)
        | set(normal)
        | set(partition)
    ):
        raise ValueError("Additional helper mutations overlap other populations")
    existing_names = set().union(
        registered,
        supplemental,
        s03_scalar,
        owned_query,
        child_failure,
        reviewed_prefix,
        decoupled_bound,
        associated_saving,
        retained_prefix,
        outer_helpers,
        final_nested,
        child_native,
        additional_helpers,
        uniform,
        action_grid,
        feasibility,
        grouped,
        guard,
        allocation,
        normal,
        partition,
    )
    if set(current_iid) & existing_names:
        raise ValueError("Current-IID mutations overlap existing populations")
    cases: dict[str, MutationCase] = {}
    with tempfile.TemporaryDirectory() as raw:
        temp_root = Path(raw) / "repo"
        for relative, source in originals.items():
            target = temp_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding="utf-8")
        for name, spec in (
            registered
            | supplemental
            | s03_scalar
            | owned_query
            | child_failure
            | reviewed_prefix
            | decoupled_bound
            | associated_saving
            | retained_prefix
            | outer_helpers
            | final_nested
            | child_native
            | additional_helpers
            | current_iid
            | uniform
            | action_grid
            | feasibility
            | grouped
            | guard
            | allocation
            | normal
            | partition
        ).items():
            relative = spec["path"]
            target = temp_root / relative
            target.write_text(spec["source"], encoding="utf-8")
            original_seal = _SOURCE_SEALS[relative]
            if (
                name in current_iid
                or name in outer_helpers
                or name in final_nested
                or name in child_native
                or name in additional_helpers
                or name in reviewed_prefix
                or name in decoupled_bound
                or name in retained_prefix
                or name.startswith(
                    (
                        "s02_query:",
                        "s02_status:",
                        "s03_scalar:",
                        "owned_query_status:",
                        "owned_query_authority:",
                        "owned_child_status:",
                        "reviewed_prefix:",
                        "associated_saving:",
                        "retained_prefix:",
                    )
                )
            ):
                _SOURCE_SEALS[relative] = sha256_file(target)
            try:
                result = verify_direct_candidate_flow(repo_root=temp_root)
            finally:
                _SOURCE_SEALS[relative] = original_seal
            rejected = not result["ok"]
            if name in child_failure:
                diagnostic = "S02 query/status dependency: exact callable corridor '_has_mandatory_child_failure' changed"
                rejected = (
                    diagnostic not in clean["errors"] and diagnostic in result["errors"]
                )
            if name in reviewed_prefix:
                diagnostic = _REVIEWED_PREFIX_DIAGNOSTICS[name]
                rejected = (
                    clean["ok"]
                    and diagnostic in result["errors"]
                    and not any(
                        "source seal mismatch" in error for error in result["errors"]
                    )
                )
            if name in decoupled_bound:
                rejected = (
                    clean["ok"]
                    and result["offending_paths"] == [DECOUPLED_BOUND_SOURCE]
                    and any(
                        "Decoupled bound metadata:" in error
                        for error in result["errors"]
                    )
                    and not any(
                        "source seal mismatch" in error for error in result["errors"]
                    )
                )
            if name in associated_saving:
                diagnostic = _ASSOCIATED_SAVING_DIAGNOSTICS[name]
                rejected = (
                    diagnostic not in clean["errors"]
                    and diagnostic in result["errors"]
                    and not any(
                        "source seal mismatch" in error for error in result["errors"]
                    )
                )
            if name in retained_prefix:
                diagnostic = _RETAINED_PREFIX_DIAGNOSTICS[name]
                rejected = (
                    clean["ok"]
                    and diagnostic in result["errors"]
                    and not any(
                        "source seal mismatch" in error for error in result["errors"]
                    )
                )
            if name in outer_helpers:
                control = _OUTER_HELPER_CONTROLS[name]
                rejected = _outer_helper_case_rejected(
                    clean=clean,
                    result=result,
                    source=control.source,
                    diagnostic=control.diagnostic,
                )
            if name in final_nested:
                rejected = _final_nested_case_rejected(
                    clean=clean,
                    result=result,
                    source=relative,
                    diagnostic=_final_nested_primary_diagnostic(name=name),
                )
            if name in child_native:
                rejected = _child_native_case_rejected(
                    clean=clean,
                    result=result,
                    source=relative,
                    diagnostic=_child_native_primary_diagnostic(name=name),
                )
            if name in additional_helpers:
                rejected = _additional_helper_case_rejected(
                    clean=clean,
                    result=result,
                    source=relative,
                    diagnostic=_additional_helper_primary_diagnostic(name=name),
                )
            if name in current_iid:
                # Byte seals were refreshed in this temporary copy. A clean full
                # proof and a substantive adapter/caller error are mandatory.
                rejected = (
                    clean["ok"]
                    and not result["ok"]
                    and any(error not in clean["errors"] for error in result["errors"])
                    and not any(
                        "source seal mismatch" in error for error in result["errors"]
                    )
                )
            cases[name] = {
                "path": relative,
                "rejected": rejected,
                "errors": result["errors"],
                "offending_paths": result["offending_paths"],
            }
            target.write_text(originals[relative], encoding="utf-8")
            if (
                name in current_iid
                or name in final_nested
                or name in child_native
                or name in additional_helpers
            ):
                restored = verify_direct_candidate_flow(repo_root=temp_root)
                if restored != clean:
                    raise ValueError(
                        f"{name}: nested control did not restore its clean baseline"
                    )
    current_iid_cases = {name: cases.pop(name) for name in current_iid}
    current_iid_admitted = sorted(
        name for name, case in current_iid_cases.items() if not case["rejected"]
    )
    current_iid_names_match = (
        set(current_iid_cases) == _EXPECTED_CURRENT_IID_MUTATION_NAMES
        and _mutation_name_digest(tuple(current_iid_cases))
        == EXPECTED_CURRENT_IID_MUTATION_NAMES_SHA256
    )
    additional_helper_cases = {name: cases.pop(name) for name in additional_helpers}
    additional_helper_admitted = sorted(
        name
        for name, result in additional_helper_cases.items()
        if not result["rejected"]
    )
    additional_helper_names_match = (
        set(additional_helper_cases) == _EXPECTED_ADDITIONAL_HELPER_MUTATION_NAMES
        and len(additional_helper_cases) == 48
    )
    child_native_cases = {name: cases.pop(name) for name in child_native}
    child_native_admitted = sorted(
        name for name, result in child_native_cases.items() if not result["rejected"]
    )
    child_native_names_match = (
        set(child_native_cases) == _EXPECTED_CHILD_NATIVE_MUTATION_NAMES
        and len(child_native_cases) == 13
    )
    final_nested_cases = {name: cases.pop(name) for name in final_nested}
    final_nested_admitted = sorted(
        name for name, result in final_nested_cases.items() if not result["rejected"]
    )
    final_nested_names_match = (
        len(final_nested_cases) == EXPECTED_FINAL_NESTED_MUTATION_COUNT
        and _mutation_name_digest(tuple(final_nested_cases))
        == EXPECTED_FINAL_NESTED_MUTATION_NAMES_SHA256
    )
    decoupled_bound_cases = {name: cases.pop(name) for name in decoupled_bound}
    decoupled_bound_admitted = sorted(
        name for name, result in decoupled_bound_cases.items() if not result["rejected"]
    )
    decoupled_bound_names_match = (
        len(decoupled_bound_cases) == 8
        and _mutation_name_digest(tuple(decoupled_bound_cases))
        == "96fe054af698aadee64e5bb7d06c9e2fb7160c382168bb5cee7942b3c58dfa24"
    )
    reviewed_prefix_cases = {name: cases.pop(name) for name in reviewed_prefix}
    reviewed_prefix_admitted = sorted(
        name for name, result in reviewed_prefix_cases.items() if not result["rejected"]
    )
    reviewed_prefix_names_match = (
        len(reviewed_prefix_cases) == EXPECTED_REVIEWED_PREFIX_MUTATION_COUNT
        and _mutation_name_digest(tuple(reviewed_prefix_cases))
        == EXPECTED_REVIEWED_PREFIX_MUTATION_NAMES_SHA256
    )
    outer_helper_cases = {name: cases.pop(name) for name in outer_helpers}
    outer_helper_admitted = sorted(
        name for name, result in outer_helper_cases.items() if not result["rejected"]
    )
    outer_helper_names_match = (
        set(outer_helper_cases)
        == set(_OUTER_HELPER_CONTROLS)
        == _EXPECTED_OUTER_HELPER_MUTATION_NAMES
    )
    partition_cases = {name: cases.pop(name) for name in partition}
    partition_admitted = sorted(
        name for name, result in partition_cases.items() if not result["rejected"]
    )
    partition_names_match = (
        len(partition_cases) == EXPECTED_ACTION_PARTITION_MUTATION_COUNT
        and _mutation_name_digest(tuple(partition_cases))
        == EXPECTED_ACTION_PARTITION_MUTATION_NAMES_SHA256
    )
    normal_cases = {name: cases.pop(name) for name in normal}
    normal_admitted = sorted(
        name for name, result in normal_cases.items() if not result["rejected"]
    )
    normal_names_match = (
        len(normal_cases) == EXPECTED_NORMAL_PROCESS_MUTATION_COUNT
        and _mutation_name_digest(tuple(normal_cases))
        == EXPECTED_NORMAL_PROCESS_MUTATION_NAMES_SHA256
    )
    allocation_cases = {name: cases.pop(name) for name in allocation}
    allocation_admitted = sorted(
        name for name, result in allocation_cases.items() if not result["rejected"]
    )
    allocation_names_match = (
        len(allocation_cases) == EXPECTED_ALLOCATION_RESERVATION_MUTATION_COUNT
        and _mutation_name_digest(tuple(allocation_cases))
        == EXPECTED_ALLOCATION_RESERVATION_MUTATION_NAMES_SHA256
    )
    feasibility_cases = {name: cases.pop(name) for name in feasibility}
    feasibility_admitted = sorted(
        name for name, result in feasibility_cases.items() if not result["rejected"]
    )
    feasibility_names_match = (
        len(feasibility_cases) == EXPECTED_FEASIBILITY_MUTATION_COUNT
        and _mutation_name_digest(tuple(feasibility_cases))
        == EXPECTED_FEASIBILITY_MUTATION_NAMES_SHA256
    )
    guard_cases = {name: cases.pop(name) for name in guard}
    guard_admitted = sorted(
        name for name, result in guard_cases.items() if not result["rejected"]
    )
    guard_names_match = (
        len(guard_cases) == EXPECTED_GROUPED_GUARD_MUTATION_COUNT
        and _mutation_name_digest(tuple(guard_cases))
        == EXPECTED_GROUPED_GUARD_MUTATION_NAMES_SHA256
    )
    grouped_cases = {name: cases.pop(name) for name in grouped}
    grouped_admitted = sorted(
        name for name, result in grouped_cases.items() if not result["rejected"]
    )
    grouped_names_match = (
        len(grouped_cases) == EXPECTED_GROUPED_MAPPER_MUTATION_COUNT
        and _mutation_name_digest(tuple(grouped_cases))
        == EXPECTED_GROUPED_MAPPER_MUTATION_NAMES_SHA256
    )
    action_grid_cases = {name: cases.pop(name) for name in action_grid}
    action_grid_admitted = sorted(
        name for name, result in action_grid_cases.items() if not result["rejected"]
    )
    action_grid_names_match = (
        len(action_grid_cases) == EXPECTED_ACTION_GRID_MUTATION_COUNT
        and _mutation_name_digest(tuple(action_grid_cases))
        == EXPECTED_ACTION_GRID_MUTATION_NAMES_SHA256
    )
    uniform_cases = {name: cases.pop(name) for name in uniform}
    uniform_admitted = sorted(
        name for name, result in uniform_cases.items() if not result["rejected"]
    )
    s03_scalar_cases = {name: cases.pop(name) for name in s03_scalar}
    s03_scalar_admitted = sorted(
        name for name, result in s03_scalar_cases.items() if not result["rejected"]
    )
    s03_scalar_names_match = (
        len(s03_scalar_cases) == EXPECTED_S03_SCALAR_MUTATION_COUNT
        and _mutation_name_digest(tuple(s03_scalar_cases))
        == EXPECTED_S03_SCALAR_MUTATION_NAMES_SHA256
    )
    owned_query_cases = {name: cases.pop(name) for name in owned_query}
    owned_query_admitted = sorted(
        name for name, result in owned_query_cases.items() if not result["rejected"]
    )
    owned_query_names_match = (
        len(owned_query_cases) == EXPECTED_OWNED_QUERY_HELPER_MUTATION_COUNT
        and _mutation_name_digest(tuple(owned_query_cases))
        == EXPECTED_OWNED_QUERY_HELPER_MUTATION_NAMES_SHA256
    )
    child_failure_cases = {name: cases.pop(name) for name in child_failure}
    child_failure_admitted = sorted(
        name for name, result in child_failure_cases.items() if not result["rejected"]
    )
    child_failure_names_match = (
        len(child_failure_cases) == EXPECTED_CHILD_FAILURE_MUTATION_COUNT
        and _mutation_name_digest(tuple(child_failure_cases))
        == EXPECTED_CHILD_FAILURE_MUTATION_NAMES_SHA256
    )
    retained_prefix_cases = {name: cases.pop(name) for name in retained_prefix}
    retained_prefix_admitted = sorted(
        name for name, result in retained_prefix_cases.items() if not result["rejected"]
    )
    retained_prefix_names_match = (
        len(retained_prefix_cases) == EXPECTED_RETAINED_PREFIX_MUTATION_COUNT
        and _mutation_name_digest(tuple(retained_prefix_cases))
        == EXPECTED_RETAINED_PREFIX_MUTATION_NAMES_SHA256
    )
    associated_saving_cases = {name: cases.pop(name) for name in associated_saving}
    associated_saving_admitted = sorted(
        name
        for name, result in associated_saving_cases.items()
        if not result["rejected"]
    )
    associated_saving_names_match = (
        len(associated_saving_cases) == EXPECTED_ASSOCIATED_SAVING_MUTATION_COUNT
        and _mutation_name_digest(tuple(associated_saving_cases))
        == EXPECTED_ASSOCIATED_SAVING_MUTATION_NAMES_SHA256
    )
    supplemental_cases = {name: cases.pop(name) for name in supplemental}
    supplemental_admitted = sorted(
        name for name, result in supplemental_cases.items() if not result["rejected"]
    )
    admitted = sorted(name for name, result in cases.items() if not result["rejected"])
    supplemental_names_match = (
        len(supplemental_cases) == EXPECTED_SUPPLEMENTAL_MUTATION_COUNT
        and _mutation_name_digest(tuple(supplemental_cases))
        == EXPECTED_SUPPLEMENTAL_MUTATION_NAMES_SHA256
    )
    uniform_names_match = (
        len(uniform_cases) == EXPECTED_UNIFORM_PROCESS_MUTATION_COUNT
        and _mutation_name_digest(tuple(uniform_cases))
        == EXPECTED_UNIFORM_PROCESS_MUTATION_NAMES_SHA256
    )
    count_matches_expected = len(cases) == EXPECTED_DIRECT_FLOW_MUTATION_COUNT
    mutation_names_sha256 = _mutation_name_digest(tuple(cases))
    names_match_expected = (
        mutation_names_sha256 == EXPECTED_DIRECT_FLOW_MUTATION_NAMES_SHA256
    )
    return {
        "clean": clean,
        "mutations": cases,
        "mutation_count": len(cases),
        "expected_mutation_count": EXPECTED_DIRECT_FLOW_MUTATION_COUNT,
        "mutation_count_matches_expected": count_matches_expected,
        "mutation_names_sha256": mutation_names_sha256,
        "expected_mutation_names_sha256": (EXPECTED_DIRECT_FLOW_MUTATION_NAMES_SHA256),
        "mutation_names_match_expected": names_match_expected,
        "admitted_mutations": admitted,
        "action_partition_mutations": partition_cases,
        "action_partition_mutation_count": len(partition_cases),
        "action_partition_names_match_expected": partition_names_match,
        "admitted_action_partition_mutations": partition_admitted,
        "normal_process_mutations": normal_cases,
        "normal_process_mutation_count": len(normal_cases),
        "normal_process_names_match_expected": normal_names_match,
        "admitted_normal_process_mutations": normal_admitted,
        "allocation_reservation_mutations": allocation_cases,
        "allocation_reservation_mutation_count": len(allocation_cases),
        "allocation_reservation_names_match_expected": allocation_names_match,
        "admitted_allocation_reservation_mutations": allocation_admitted,
        "feasibility_mutations": feasibility_cases,
        "feasibility_mutation_count": len(feasibility_cases),
        "feasibility_names_match_expected": feasibility_names_match,
        "admitted_feasibility_mutations": feasibility_admitted,
        "grouped_guard_mutations": guard_cases,
        "grouped_guard_mutation_count": len(guard_cases),
        "grouped_guard_names_match_expected": guard_names_match,
        "admitted_grouped_guard_mutations": guard_admitted,
        "grouped_mapper_mutations": grouped_cases,
        "grouped_mapper_mutation_count": len(grouped_cases),
        "grouped_mapper_names_match_expected": grouped_names_match,
        "admitted_grouped_mapper_mutations": grouped_admitted,
        "action_grid_mutations": action_grid_cases,
        "action_grid_mutation_count": len(action_grid_cases),
        "action_grid_names_match_expected": action_grid_names_match,
        "admitted_action_grid_mutations": action_grid_admitted,
        "uniform_process_mutations": uniform_cases,
        "uniform_process_mutation_count": len(uniform_cases),
        "uniform_process_names_match_expected": uniform_names_match,
        "admitted_uniform_process_mutations": uniform_admitted,
        "supplemental_mutations": supplemental_cases,
        "supplemental_mutation_count": len(supplemental_cases),
        "supplemental_names_match_expected": supplemental_names_match,
        "admitted_supplemental_mutations": supplemental_admitted,
        "s03_scalar_mutations": s03_scalar_cases,
        "s03_scalar_mutation_count": len(s03_scalar_cases),
        "s03_scalar_names_match_expected": s03_scalar_names_match,
        "admitted_s03_scalar_mutations": s03_scalar_admitted,
        "owned_query_helper_mutations": owned_query_cases,
        "owned_query_helper_mutation_count": len(owned_query_cases),
        "owned_query_helper_names_match_expected": owned_query_names_match,
        "admitted_owned_query_helper_mutations": owned_query_admitted,
        "associated_saving_mutations": associated_saving_cases,
        "associated_saving_mutation_count": len(associated_saving_cases),
        "associated_saving_names_match_expected": associated_saving_names_match,
        "admitted_associated_saving_mutations": associated_saving_admitted,
        "child_failure_mutations": child_failure_cases,
        "child_failure_mutation_count": len(child_failure_cases),
        "child_failure_names_match_expected": child_failure_names_match,
        "admitted_child_failure_mutations": child_failure_admitted,
        "reviewed_prefix_mutations": reviewed_prefix_cases,
        "reviewed_prefix_mutation_count": len(reviewed_prefix_cases),
        "reviewed_prefix_names_match_expected": reviewed_prefix_names_match,
        "admitted_reviewed_prefix_mutations": reviewed_prefix_admitted,
        "decoupled_bound_mutations": decoupled_bound_cases,
        "decoupled_bound_mutation_count": len(decoupled_bound_cases),
        "decoupled_bound_names_match_expected": decoupled_bound_names_match,
        "admitted_decoupled_bound_mutations": decoupled_bound_admitted,
        "retained_prefix_mutations": retained_prefix_cases,
        "retained_prefix_mutation_count": len(retained_prefix_cases),
        "retained_prefix_names_match_expected": retained_prefix_names_match,
        "admitted_retained_prefix_mutations": retained_prefix_admitted,
        "final_nested_mutations": final_nested_cases,
        "final_nested_mutation_count": len(final_nested_cases),
        "final_nested_names_match_expected": final_nested_names_match,
        "admitted_final_nested_mutations": final_nested_admitted,
        "outer_helper_mutations": outer_helper_cases,
        "outer_helper_mutation_count": len(outer_helper_cases),
        "outer_helper_names_match_expected": outer_helper_names_match,
        "admitted_outer_helper_mutations": outer_helper_admitted,
        "child_native_mutations": child_native_cases,
        "child_native_mutation_count": len(child_native_cases),
        "child_native_names_match_expected": child_native_names_match,
        "admitted_child_native_mutations": child_native_admitted,
        "additional_helper_mutations": additional_helper_cases,
        "additional_helper_mutation_count": len(additional_helper_cases),
        "additional_helper_names_match_expected": additional_helper_names_match,
        "admitted_additional_helper_mutations": additional_helper_admitted,
        "current_iid_mutations": current_iid_cases,
        "current_iid_names_match_expected": current_iid_names_match,
        "admitted_current_iid_mutations": current_iid_admitted,
        "all_rejected": (
            not current_iid_admitted
            and current_iid_names_match
            and not additional_helper_admitted
            and additional_helper_names_match
            and not child_native_admitted
            and child_native_names_match
            and not final_nested_admitted
            and final_nested_names_match
            and not outer_helper_admitted
            and not decoupled_bound_admitted
            and decoupled_bound_names_match
            and outer_helper_names_match
            and not retained_prefix_admitted
            and retained_prefix_names_match
            and not associated_saving_admitted
            and associated_saving_names_match
            and not reviewed_prefix_admitted
            and reviewed_prefix_names_match
            and not child_failure_admitted
            and child_failure_names_match
            and not owned_query_admitted
            and owned_query_names_match
            and not s03_scalar_admitted
            and s03_scalar_names_match
            and clean["ok"]
            and not partition_admitted
            and partition_names_match
            and not normal_admitted
            and normal_names_match
            and not allocation_admitted
            and allocation_names_match
            and not admitted
            and not supplemental_admitted
            and not uniform_admitted
            and not action_grid_admitted
            and not feasibility_admitted
            and feasibility_names_match
            and not grouped_admitted
            and not guard_admitted
            and guard_names_match
            and grouped_names_match
            and action_grid_names_match
            and supplemental_names_match
            and uniform_names_match
            and count_matches_expected
            and names_match_expected
        ),
    }


def _decoupled_metadata_binding(
    *, function: ast.FunctionDef, name: str, expected_source: SourceText
) -> bool:
    """Match the sole assignment of a named metadata owner in one function."""
    assignments = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and _name(node=node.targets[0], expected=name)
    ]
    return (
        _stored_name_count(node=function, name=name) == 1
        and len(assignments) == 1
        and _expression_matches(node=assignments[0].value, source=expected_source)
    )


def _decoupled_bound_transport_errors(tree: ast.Module) -> list[str]:
    """Check one evaluated bound record across dense Decoupled reductions."""
    prefix = "Decoupled bound metadata"
    try:
        action = _definition(tree=tree, name="get_decoupled_Q_over_a")
        state = _definition(tree=tree, name="get_decoupled_max_Q_over_a")
        _, readout = _method_definition(
            tree=tree, class_name="_DecoupledQOverA", method_name="__call__"
        )
    except ValueError as error:
        return [f"{prefix}: {error}"]
    errors = []
    bindings = _scope_binding_counts(tree.body)
    imports = {
        "BoundedQAndF": "_lcm.regime_building.Q_and_F",
        "runtime_bound_specs": "_lcm.regime_building.Q_and_F",
        "BoundedResult": "_lcm.solution.feasibility",
        "_with_bound_summary": "_lcm.regime_building.max_Q_over_a",
        "productmap": "_lcm.utils.dispatchers",
        "tiled_productmap": "_lcm.utils.dispatchers",
        "with_signature": "dags",
        "cast": "typing",
    }
    for name, module in imports.items():
        owners = [
            alias
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == module
            for alias in node.names
            if alias.name == name and alias.asname is None
        ]
        if len(owners) != 1 or bindings.get(name) != 1:
            errors.append(f"{prefix}: imported owner {name} changed")
    checks = (
        (
            action,
            "bounded",
            "bool(runtime_bound_specs(function=Q_and_F))",
        ),
        (
            action,
            "parts",
            """productmap(
                func=BoundedQAndF(function=Q_and_F, parts=True)
                if bounded else get_Q_and_F_parts(Q_and_F=Q_and_F),
                variables=action_names,
                batch_sizes=frozendict.fromkeys(action_names, 0),
                bound_summary=bounded,
            )""",
        ),
        (
            readout,
            "evaluated",
            """self.parts(
                next_regime_to_V_arr=next_regime_to_V_arr,
                **states_actions_params,
            )""",
        ),
        (
            readout,
            "parts",
            """cast(
                "QAndFParts",
                evaluated.output if type(evaluated) is BoundedResult else evaluated,
            )""",
        ),
    )
    for function, name, expression in checks:
        if not _decoupled_metadata_binding(
            function=function, name=name, expected_source=expression
        ):
            errors.append(f"{prefix}: {function.name}.{name} transport changed")
    constructors = [
        node
        for node in ast.walk(action)
        if isinstance(node, ast.Call) and _call_name(node) == "_DecoupledQOverA"
    ]
    if len(constructors) != 1 or not _expression_matches(
        node=_keyword(call=constructors[0], name="parts") if constructors else None,
        source='cast("Callable[..., QAndFParts | BoundedResult[QAndFParts]]", parts)',
    ):
        errors.append(f"{prefix}: action parts are not bound into the readout")
    mappings = [
        node
        for node in ast.walk(state)
        if isinstance(node, ast.Call)
        and _call_name(node) in {"productmap", "tiled_productmap"}
    ]
    if len(mappings) != 2:
        errors.append(f"{prefix}: state mappings changed")
    errors.extend(
        f"{prefix}: {_call_name(mapping)} loses state summaries"
        for mapping in mappings
        if not (
            _name(node=_keyword(call=mapping, name="func"), expected="cell")
            and _expression_matches(
                node=_keyword(call=mapping, name="bound_summary"),
                source="bool(runtime_bound_specs(function=Q_and_F))",
            )
        )
    )
    returns = [node for node in ast.walk(readout) if isinstance(node, ast.Return)]
    if len(returns) != 3:
        errors.append(f"{prefix}: hard and EV1 return owners changed")
    for returned in returns:
        call = returned.value
        if not (
            isinstance(call, ast.Call)
            and _call_name(call) == "_with_bound_summary"
            and not call.args
            and {item.arg for item in call.keywords} == {"evaluated", "output"}
            and len(call.keywords) == 2
            and _name(node=_keyword(call=call, name="evaluated"), expected="evaluated")
        ):
            errors.append(f"{prefix}: a readout return loses the actual summary")
    return errors


_DECOUPLED_BOUND_MUTATION_NAMES = (
    "action_adapter_bypassed",
    "action_summary_disabled",
    "state_tiled_summary_disabled",
    "state_untiled_summary_disabled",
    "readout_parts_recomputed",
    "hard_return_wrong_status_owner",
    "ev1_solve_return_wrong_status_owner",
    "ev1_simulate_return_wrong_status_owner",
)


def decoupled_bound_mutation_source(*, source: SourceText, mutation: str) -> SourceText:
    """Alter one named metadata link, leaving ordinary Decoupled arithmetic intact."""
    tree = ast.parse(source, filename=DECOUPLED_BOUND_SOURCE)
    action = _definition(tree=tree, name="get_decoupled_Q_over_a")
    state = _definition(tree=tree, name="get_decoupled_max_Q_over_a")
    _, readout = _method_definition(
        tree=tree, class_name="_DecoupledQOverA", method_name="__call__"
    )
    if mutation == "action_adapter_bypassed":
        for node in ast.walk(action):
            if isinstance(node, ast.Call) and _call_name(node) == "productmap":
                next(
                    item for item in node.keywords if item.arg == "func"
                ).value = ast.parse(
                    "get_Q_and_F_parts(Q_and_F=Q_and_F)", mode="eval"
                ).body
    elif mutation == "action_summary_disabled":
        for node in ast.walk(action):
            if isinstance(node, ast.Call) and _call_name(node) == "productmap":
                next(
                    item for item in node.keywords if item.arg == "bound_summary"
                ).value = ast.Constant(value=False)
    elif mutation in {"state_tiled_summary_disabled", "state_untiled_summary_disabled"}:
        owner = (
            "tiled_productmap"
            if mutation == "state_tiled_summary_disabled"
            else "productmap"
        )
        for node in ast.walk(state):
            if isinstance(node, ast.Call) and _call_name(node) == owner:
                next(
                    item for item in node.keywords if item.arg == "bound_summary"
                ).value = ast.Constant(value=False)
    elif mutation == "readout_parts_recomputed":
        assignment = next(
            node
            for node in ast.walk(readout)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and _name(node=node.targets[0], expected="parts")
        )
        assignment.value = ast.parse(
            "self.parts(next_regime_to_V_arr=next_regime_to_V_arr, **states_actions_params)",
            mode="eval",
        ).body
    elif mutation in _DECOUPLED_BOUND_MUTATION_NAMES[5:]:
        returns = sorted(
            (node for node in ast.walk(readout) if isinstance(node, ast.Return)),
            key=lambda node: node.lineno,
        )
        call = returns[_DECOUPLED_BOUND_MUTATION_NAMES[5:].index(mutation)].value
        if not isinstance(call, ast.Call):
            raise ValueError("Expected a metadata-preserving return call.")
        next(
            item for item in call.keywords if item.arg == "evaluated"
        ).value = ast.Name(id="parts", ctx=ast.Load())
    else:
        raise ValueError(f"Unknown bounded Decoupled mutation {mutation!r}")
    result = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    if _ast_key(ast.parse(result)) == _ast_key(ast.parse(source)):
        raise ValueError(f"Bounded Decoupled mutation {mutation!r} changed no AST.")
    return result


def decoupled_bound_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Register each actual Decoupled metadata mutation as a separate control."""
    original = (repo_root.resolve() / DECOUPLED_BOUND_SOURCE).read_text(
        encoding="utf-8"
    )
    return {
        f"decoupled_bound:{mutation}": {
            "path": DECOUPLED_BOUND_SOURCE,
            "source": decoupled_bound_mutation_source(
                source=original, mutation=mutation
            ),
        }
        for mutation in _DECOUPLED_BOUND_MUTATION_NAMES
    }


_RETAINED_PREFIX_OWNER_SELECTION = {
    "src/_lcm/egm/carry.py": ("_read_owned_row_with_support",),
    "src/_lcm/egm/dcegm_query.py": (
        "DCEGMQuery.read_prepared_with_counts",
        "DCEGMQuery._read_at_floor_with_summary",
        "DCEGMQuery._read_rows_without_counts",
        "DCEGMQuery._read_rows_with_counts",
        "_blend_owned_rows",
        "_read_owned_derivative_with_support",
        "_owned_at_query_with_support",
    ),
    "src/_lcm/utils/counts.py": ("sum_counts", "add_counts"),
    "src/_lcm/egm/nbegm_step.py": (
        "nbegm_multi_interval_step_savings",
        "nbegm_per_interval_continuation_step_savings",
        "_query_node_kind",
        "_make_nbegm_query_data",
        "_invert_euler_over_savings",
        "_invert_euler_at_node",
        "_ez_flow_power_structure",
        "_discounted_continuation",
        "_invert_coh_with_linear_extension",
        "_linear_extension",
        "_degenerate_inversion",
        "_next_segment_id",
        "_as_pairs",
        "_stack_flat",
        "_interval_corner_candidates",
        "_fixed_savings_corner",
        "_publish_no_action_carry",
        "_publish_interval_step",
        "_IntervalCaseSolver.__call__",
        "_solve_packed_interval",
        "_streamed_interval_block_layout",
        "_streamed_block_candidate_positions",
        "_StreamedIntervalLayout.total_candidates",
        "_streamed_interval_continuation_envelope",
        "_IntervalWinnerStep.__call__",
        "_kill_padding",
        "_point_candidate_segment_bases",
        "_savings_node_point_candidates_for_interval_block",
        "_savings_node_point_candidates",
        "_refine_savings_node_actions",
        "_invert_euler_over_rows",
    ),
    "src/_lcm/egm/nbegm_segments.py": (
        "affords_an_action",
        "mask_dead_candidates",
        "segment_ids_from_folds",
    ),
    "src/_lcm/egm/framed_arithmetic.py": (
        "framed_difference",
        "binade_exponent",
        "_dyadic_parts",
        "_two_diff",
    ),
    "src/_lcm/egm/ez_kernel.py": (
        "ez_consumption_from_euler",
        "ez_marginal_of_resource",
        "ez_period_value",
    ),
    "src/_lcm/power_mean.py": (
        "weighted_power_mean_of_pair",
        "_applied_to_anchor",
        "_log_term",
    ),
    "src/_lcm/probability.py": (
        "log_of_nonnegative",
        "_log_of_nonnegative_bits",
        "rescaled_weight_pair",
    ),
}
_RETAINED_PREFIX_SEMANTIC_MUTATIONS = {
    "retained_prefix:checked_selects_counted_reader": (
        "src/_lcm/egm/dcegm_query.py",
        "DCEGMQuery.read_prepared_with_counts",
        "keyword",
        "read_rows",
        "self._read_rows_without_counts",
        1,
    ),
    "retained_prefix:prepared_floor_not_repeated": (
        "src/_lcm/egm/dcegm_query.py",
        "DCEGMQuery._read_at_floor_with_summary",
        "expression",
        "floor_state",
        "self.evaluate_floor(pool=pool)",
        1,
    ),
    "retained_prefix:dead_support_not_eligible": (
        "src/_lcm/egm/dcegm_query.py",
        "DCEGMQuery._read_rows_with_counts",
        "expression",
        "active & has_first",
        "active",
        1,
    ),
    "retained_prefix:below_first_is_strict": (
        "src/_lcm/egm/dcegm_query.py",
        "DCEGMQuery._read_rows_with_counts",
        "expression",
        "row_queries.reshape(n_rows) < first",
        "row_queries.reshape(n_rows) <= first",
        1,
    ),
    "retained_prefix:first_original_node": (
        "src/_lcm/egm/dcegm_query.py",
        "DCEGMQuery._read_rows_with_counts",
        "expression",
        "jnp.argmax(supported_node, axis=-1)",
        "jnp.argmax(~supported_node, axis=-1)",
        1,
    ),
    "retained_prefix:JVP_primal_support": (
        "src/_lcm/egm/dcegm_query.py",
        "_read_owned_derivative_with_support",
        "expression",
        (
            "(result._replace(marginal=jnp.where(jnp.isneginf(result.value), "
            "0.0, tangent.value)), supported_node)"
        ),
        (
            "(result._replace(marginal=jnp.where(jnp.isneginf(result.value), "
            "0.0, tangent.value)), "
            "jnp.zeros_like(supported_node))"
        ),
        1,
    ),
    "retained_prefix:count_add_saturates": (
        "src/_lcm/utils/counts.py",
        "add_counts",
        "expression",
        "left > COUNT_CAPACITY - right",
        "False",
        1,
    ),
    "retained_prefix:count_sum_overflow_path": (
        "src/_lcm/utils/counts.py",
        "sum_counts",
        "expression",
        "n_elements * largest_element <= COUNT_CAPACITY",
        "True",
        1,
    ),
    "retained_prefix:ordinary_needs_original_A": (
        "src/_lcm/egm/nbegm_step.py",
        "_make_nbegm_query_data",
        "expression",
        "jnp.isfinite(savings)",
        "True",
        1,
    ),
    "retained_prefix:economic_kind_not_PAD": (
        "src/_lcm/egm/nbegm_step.py",
        "_query_node_kind",
        "expression",
        "supported & jnp.isneginf(value)",
        "False",
        1,
    ),
    "retained_prefix:link_same_budget_run": (
        "src/_lcm/egm/nbegm_step.py",
        "_make_nbegm_query_data",
        "expression",
        "budget_run[:-1] == budget_run[1:]",
        "jnp.ones_like(budget_run[:-1], dtype=bool)",
        1,
    ),
    "retained_prefix:flat_original_winner_A": (
        "src/_lcm/egm/nbegm_step.py",
        "_interval_corner_candidates",
        "expression",
        "jnp.where(flat, savings_grid[best_floor], savings_grid[0])",
        "savings_grid[0]",
        1,
    ),
    "retained_prefix:upper_original_A": (
        "src/_lcm/egm/nbegm_step.py",
        "_interval_corner_candidates",
        "expression",
        "jnp.where(smax_feasible, savings_grid[-1], jnp.nan)",
        "jnp.where(smax_feasible, savings_grid[0], jnp.nan)",
        1,
    ),
    "retained_prefix:Euler_original_A": (
        "src/_lcm/egm/nbegm_step.py",
        "_IntervalCaseSolver.__call__",
        "expression",
        "jnp.where(in_case, savings_grid, jnp.nan)",
        "jnp.where(in_case, coh_endog, jnp.nan)",
        1,
    ),
    "retained_prefix:dense_compact_floor_column": (
        "src/_lcm/egm/nbegm_step.py",
        "nbegm_per_interval_continuation_step_savings",
        "expression",
        "cont_value[:, 0]",
        "cont_value[:, -1]",
        1,
    ),
    "retained_prefix:stream_compact_floor_column": (
        "src/_lcm/egm/nbegm_step.py",
        "_IntervalWinnerStep.__call__",
        "expression",
        (
            "retained.corner_continuation.at[destinations].set(block_value[:, "
            '0], mode="drop")'
        ),
        (
            "retained.corner_continuation.at[destinations].set(block_value[:, "
            '-1], mode="drop")'
        ),
        1,
    ),
    "retained_prefix:padding_owns_no_compact_slot": (
        "src/_lcm/egm/nbegm_step.py",
        "_IntervalWinnerStep.__call__",
        "expression",
        "jnp.where(interval_live, indices, self.n_intervals)",
        "indices",
        1,
    ),
    "retained_prefix:one_callback_per_block": (
        "src/_lcm/egm/nbegm_step.py",
        "_IntervalWinnerStep.__call__",
        "expression",
        "self.interval_block_reader(indices)",
        "(self.interval_block_reader(indices), self.interval_block_reader(indices))[0]",
        1,
    ),
    "retained_prefix:dense_points_own_A": (
        "src/_lcm/egm/nbegm_step.py",
        "_savings_node_point_candidates",
        "expression",
        "jnp.where(node_feasible, savings_at_grid, jnp.nan)",
        "jnp.where(node_feasible, point_coh[:, None], jnp.nan)",
        1,
    ),
    "retained_prefix:block_points_own_A": (
        "src/_lcm/egm/nbegm_step.py",
        "_savings_node_point_candidates_for_interval_block",
        "expression",
        "jnp.where(feasible, savings_at_grid, jnp.nan)",
        "jnp.where(feasible, point_coh[:, None], jnp.nan)",
        1,
    ),
    "retained_prefix:node_support_not_tolerance": (
        "src/_lcm/egm/nbegm_segments.py",
        "affords_an_action",
        "expression",
        "budget > 0.0",
        "budget > 1e-6",
        1,
    ),
    "retained_prefix:segments_do_not_bridge_holes": (
        "src/_lcm/egm/nbegm_segments.py",
        "segment_ids_from_folds",
        "expression",
        "~ascending | dead[1:] | dead[:-1]",
        "~ascending",
        1,
    ),
    "retained_prefix:framed_difference_common_frame": (
        "src/_lcm/egm/framed_arithmetic.py",
        "framed_difference",
        "expression",
        "jnp.maximum(exponent_a, exponent_b)",
        "jnp.minimum(exponent_a, exponent_b)",
        1,
    ),
    "retained_prefix:EZ_resource_native_chain": (
        "src/_lcm/egm/ez_kernel.py",
        "ez_marginal_of_resource",
        "expression",
        "inverse_eis * jnp.log(value)",
        "jnp.log(value)",
        1,
    ),
    "retained_prefix:pair_anchor_exact_payoff": (
        "src/_lcm/power_mean.py",
        "_applied_to_anchor",
        "expression",
        "jnp.where(deviation == 0.0, payoff, payoff * jnp.exp(deviation))",
        "payoff * jnp.exp(deviation)",
        1,
    ),
}
_RETAINED_PREFIX_STUB_MUTATIONS = {
    "retained_prefix:multi_stub_type": (
        "nbegm_multi_interval_step_savings",
        0,
        "annotation",
    ),
    "retained_prefix:multi_stub_count": (
        "nbegm_multi_interval_step_savings",
        0,
        "duplicate",
    ),
    "retained_prefix:multi_stub_order": (
        "nbegm_multi_interval_step_savings",
        0,
        "swap",
    ),
    "retained_prefix:interval_stub_type": (
        "nbegm_per_interval_continuation_step_savings",
        0,
        "annotation",
    ),
    "retained_prefix:interval_stub_count": (
        "nbegm_per_interval_continuation_step_savings",
        0,
        "duplicate",
    ),
    "retained_prefix:interval_stub_order": (
        "nbegm_per_interval_continuation_step_savings",
        0,
        "swap",
    ),
}
_RETAINED_PREFIX_DIAGNOSTICS = {
    "retained_prefix:body:src/_lcm/egm/carry.py::_read_owned_row_with_support": "reviewed "
    "S04/S05 "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_read_owned_row_with_support' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/dcegm_query.py::DCEGMQuery.read_prepared_with_counts": "reviewed "
    "S04/S05 "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'DCEGMQuery.read_prepared_with_counts' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/dcegm_query.py::DCEGMQuery._read_at_floor_with_summary": "reviewed "
    "S04/S05 "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'DCEGMQuery._read_at_floor_with_summary' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/dcegm_query.py::DCEGMQuery._read_rows_without_counts": "reviewed "
    "S04/S05 "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'DCEGMQuery._read_rows_without_counts' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/dcegm_query.py::DCEGMQuery._read_rows_with_counts": "reviewed "
    "S04/S05 "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'DCEGMQuery._read_rows_with_counts' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/dcegm_query.py::_blend_owned_rows": "reviewed "
    "S04/S05 "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_blend_owned_rows' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/dcegm_query.py::_read_owned_derivative_with_support": "reviewed "
    "S04/S05 "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_read_owned_derivative_with_support' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/dcegm_query.py::_owned_at_query_with_support": "reviewed "
    "S04/S05 "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_owned_at_query_with_support' "
    "changed",
    "retained_prefix:body:src/_lcm/utils/counts.py::sum_counts": "retained DC/NB "
    "dependency: "
    "exact callable "
    "corridor "
    "'sum_counts' "
    "changed",
    "retained_prefix:body:src/_lcm/utils/counts.py::add_counts": "retained DC/NB "
    "dependency: "
    "exact callable "
    "corridor "
    "'add_counts' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::nbegm_multi_interval_step_savings": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'nbegm_multi_interval_step_savings' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::nbegm_per_interval_continuation_step_savings": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'nbegm_per_interval_continuation_step_savings' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_query_node_kind": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_query_node_kind' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_make_nbegm_query_data": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_make_nbegm_query_data' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_invert_euler_over_savings": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_invert_euler_over_savings' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_invert_euler_at_node": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_invert_euler_at_node' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_ez_flow_power_structure": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_ez_flow_power_structure' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_discounted_continuation": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_discounted_continuation' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_invert_coh_with_linear_extension": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_invert_coh_with_linear_extension' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_linear_extension": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_linear_extension' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_degenerate_inversion": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_degenerate_inversion' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_next_segment_id": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_next_segment_id' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_as_pairs": "retained DC/NB "
    "dependency: "
    "exact callable "
    "corridor "
    "'_as_pairs' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_stack_flat": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_stack_flat' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_interval_corner_candidates": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_interval_corner_candidates' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_fixed_savings_corner": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_fixed_savings_corner' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_publish_no_action_carry": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_publish_no_action_carry' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_publish_interval_step": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_publish_interval_step' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_IntervalCaseSolver.__call__": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_IntervalCaseSolver.__call__' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_solve_packed_interval": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_solve_packed_interval' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_streamed_interval_block_layout": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_streamed_interval_block_layout' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_streamed_block_candidate_positions": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_streamed_block_candidate_positions' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_StreamedIntervalLayout.total_candidates": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_StreamedIntervalLayout.total_candidates' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_streamed_interval_continuation_envelope": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_streamed_interval_continuation_envelope' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_IntervalWinnerStep.__call__": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_IntervalWinnerStep.__call__' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_kill_padding": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_kill_padding' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_point_candidate_segment_bases": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_point_candidate_segment_bases' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_savings_node_point_candidates_for_interval_block": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_savings_node_point_candidates_for_interval_block' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_savings_node_point_candidates": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_savings_node_point_candidates' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_refine_savings_node_actions": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_refine_savings_node_actions' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_step.py::_invert_euler_over_rows": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_invert_euler_over_rows' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_segments.py::affords_an_action": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'affords_an_action' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_segments.py::mask_dead_candidates": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'mask_dead_candidates' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/nbegm_segments.py::segment_ids_from_folds": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'segment_ids_from_folds' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/framed_arithmetic.py::framed_difference": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'framed_difference' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/framed_arithmetic.py::binade_exponent": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'binade_exponent' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/framed_arithmetic.py::_dyadic_parts": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_dyadic_parts' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/framed_arithmetic.py::_two_diff": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_two_diff' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/ez_kernel.py::ez_consumption_from_euler": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'ez_consumption_from_euler' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/ez_kernel.py::ez_marginal_of_resource": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'ez_marginal_of_resource' "
    "changed",
    "retained_prefix:body:src/_lcm/egm/ez_kernel.py::ez_period_value": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'ez_period_value' "
    "changed",
    "retained_prefix:body:src/_lcm/power_mean.py::weighted_power_mean_of_pair": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'weighted_power_mean_of_pair' "
    "changed",
    "retained_prefix:body:src/_lcm/power_mean.py::_applied_to_anchor": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_applied_to_anchor' "
    "changed",
    "retained_prefix:body:src/_lcm/power_mean.py::_log_term": "retained DC/NB "
    "dependency: exact "
    "callable corridor "
    "'_log_term' "
    "changed",
    "retained_prefix:body:src/_lcm/probability.py::log_of_nonnegative": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'log_of_nonnegative' "
    "changed",
    "retained_prefix:body:src/_lcm/probability.py::_log_of_nonnegative_bits": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'_log_of_nonnegative_bits' "
    "changed",
    "retained_prefix:body:src/_lcm/probability.py::rescaled_weight_pair": "retained "
    "DC/NB "
    "dependency: "
    "exact "
    "callable "
    "corridor "
    "'rescaled_weight_pair' "
    "changed",
    "retained_prefix:checked_selects_counted_reader": "reviewed S04/S05 "
    "dependency: exact callable "
    "corridor "
    "'DCEGMQuery.read_prepared_with_counts' "
    "changed",
    "retained_prefix:prepared_floor_not_repeated": "reviewed S04/S05 dependency: "
    "exact callable corridor "
    "'DCEGMQuery._read_at_floor_with_summary' "
    "changed",
    "retained_prefix:dead_support_not_eligible": "reviewed S04/S05 dependency: "
    "exact callable corridor "
    "'DCEGMQuery._read_rows_with_counts' "
    "changed",
    "retained_prefix:below_first_is_strict": "reviewed S04/S05 dependency: exact "
    "callable corridor "
    "'DCEGMQuery._read_rows_with_counts' "
    "changed",
    "retained_prefix:first_original_node": "reviewed S04/S05 dependency: exact "
    "callable corridor "
    "'DCEGMQuery._read_rows_with_counts' "
    "changed",
    "retained_prefix:JVP_primal_support": "reviewed S04/S05 dependency: exact "
    "callable corridor "
    "'_read_owned_derivative_with_support' "
    "changed",
    "retained_prefix:count_add_saturates": "retained DC/NB dependency: exact "
    "callable corridor 'add_counts' "
    "changed",
    "retained_prefix:count_sum_overflow_path": "retained DC/NB dependency: exact "
    "callable corridor 'sum_counts' "
    "changed",
    "retained_prefix:ordinary_needs_original_A": "retained DC/NB dependency: "
    "exact callable corridor "
    "'_make_nbegm_query_data' "
    "changed",
    "retained_prefix:economic_kind_not_PAD": "retained DC/NB dependency: exact "
    "callable corridor "
    "'_query_node_kind' changed",
    "retained_prefix:link_same_budget_run": "retained DC/NB dependency: exact "
    "callable corridor "
    "'_make_nbegm_query_data' changed",
    "retained_prefix:flat_original_winner_A": "retained DC/NB dependency: exact "
    "callable corridor "
    "'_interval_corner_candidates' "
    "changed",
    "retained_prefix:upper_original_A": "retained DC/NB dependency: exact "
    "callable corridor "
    "'_interval_corner_candidates' changed",
    "retained_prefix:Euler_original_A": "retained DC/NB dependency: exact "
    "callable corridor "
    "'_IntervalCaseSolver.__call__' changed",
    "retained_prefix:dense_compact_floor_column": "retained DC/NB dependency: "
    "exact callable corridor "
    "'nbegm_per_interval_continuation_step_savings' "
    "changed",
    "retained_prefix:stream_compact_floor_column": "retained DC/NB dependency: "
    "exact callable corridor "
    "'_IntervalWinnerStep.__call__' "
    "changed",
    "retained_prefix:padding_owns_no_compact_slot": "retained DC/NB dependency: "
    "exact callable corridor "
    "'_IntervalWinnerStep.__call__' "
    "changed",
    "retained_prefix:one_callback_per_block": "retained DC/NB dependency: exact "
    "callable corridor "
    "'_IntervalWinnerStep.__call__' "
    "changed",
    "retained_prefix:dense_points_own_A": "retained DC/NB dependency: exact "
    "callable corridor "
    "'_savings_node_point_candidates' "
    "changed",
    "retained_prefix:block_points_own_A": "retained DC/NB dependency: exact "
    "callable corridor "
    "'_savings_node_point_candidates_for_interval_block' "
    "changed",
    "retained_prefix:node_support_not_tolerance": "retained DC/NB dependency: "
    "exact callable corridor "
    "'affords_an_action' changed",
    "retained_prefix:segments_do_not_bridge_holes": "retained DC/NB dependency: "
    "exact callable corridor "
    "'segment_ids_from_folds' "
    "changed",
    "retained_prefix:framed_difference_common_frame": "retained DC/NB dependency: "
    "exact callable corridor "
    "'framed_difference' "
    "changed",
    "retained_prefix:EZ_resource_native_chain": "retained DC/NB dependency: exact "
    "callable corridor "
    "'ez_marginal_of_resource' "
    "changed",
    "retained_prefix:pair_anchor_exact_payoff": "retained DC/NB dependency: exact "
    "callable corridor "
    "'_applied_to_anchor' changed",
    "retained_prefix:multi_stub_type": "retained DC/NB dependency: "
    "nbegm_multi_interval_step_savings "
    "overload declarations changed",
    "retained_prefix:multi_stub_count": "retained DC/NB dependency: "
    "nbegm_multi_interval_step_savings "
    "overload declarations changed",
    "retained_prefix:multi_stub_order": "retained DC/NB dependency: "
    "nbegm_multi_interval_step_savings "
    "overload declarations changed",
    "retained_prefix:interval_stub_type": "retained DC/NB dependency: "
    "nbegm_per_interval_continuation_step_savings "
    "overload declarations changed",
    "retained_prefix:interval_stub_count": "retained DC/NB dependency: "
    "nbegm_per_interval_continuation_step_savings "
    "overload declarations changed",
    "retained_prefix:interval_stub_order": "retained DC/NB dependency: "
    "nbegm_per_interval_continuation_step_savings "
    "overload declarations changed",
    "combined_source:bounded_parts_owner": "combined upstream dependency: exact "
    "callable corridor "
    "'get_decoupled_Q_over_a' changed",
    "combined_source:disabled_constructor_absent": "combined upstream dependency: "
    "exact callable corridor "
    "'get_decoupled_Q_over_a' "
    "changed",
    "combined_source:ordinary_state_summary": "combined upstream dependency: "
    "exact callable corridor "
    "'get_decoupled_max_Q_over_a' "
    "changed",
    "combined_source:tiled_state_summary": "combined upstream dependency: exact "
    "callable corridor "
    "'get_decoupled_max_Q_over_a' changed",
    "combined_source:hard_return_summary": "combined upstream dependency: exact "
    "callable corridor "
    "'_DecoupledQOverA.__call__' changed",
    "combined_source:ev1_value_return_summary": "combined upstream dependency: "
    "exact callable corridor "
    "'_DecoupledQOverA.__call__' "
    "changed",
    "combined_source:ev1_sample_return_summary": "combined upstream dependency: "
    "exact callable corridor "
    "'_DecoupledQOverA.__call__' "
    "changed",
    "combined_source:single_action_evaluation": "combined upstream dependency: "
    "exact callable corridor "
    "'_DecoupledQOverA.__call__' "
    "changed",
    "combined_source:hard_readout_profile": "combined upstream dependency: exact "
    "callable corridor "
    "'household_argmax_and_readout' changed",
    "combined_source:conditional_stored_profile": "combined upstream dependency: "
    "exact callable corridor "
    "'smoothed_profiles' "
    "changed",
    "combined_source:ev1_economic_infinite_support": "combined upstream "
    "dependency: exact callable "
    "corridor 'decoupled_logsum' "
    "changed",
    "combined_source:lookup_hard_readout": "combined upstream dependency: exact "
    "callable corridor "
    "'DecoupledWithActionParts.__call__' "
    "changed",
    "combined_source:lookup_runtime_scale": "combined upstream dependency: exact "
    "callable corridor "
    "'DecoupledTasteShockLookup.__call__' "
    "changed",
    "combined_source:objective_metadata_dispatch": "combined upstream dependency: "
    "exact callable corridor "
    "'has_objective_profile' "
    "changed",
    "combined_source:ordinary_complete_parts": "combined upstream dependency: "
    "exact callable corridor "
    "'get_Q_and_F_parts' changed",
    "combined_source:parts_output_channel": "combined upstream dependency: exact "
    "callable corridor '_CollectiveQAndF.parts' "
    "changed",
    "combined_source:ordinary_flow_pool": "combined upstream dependency: exact "
    "callable corridor '_CollectiveQAndF.parts' "
    "changed",
    "combined_source:objective_separate_from_stored": "combined upstream "
    "dependency: exact callable "
    "corridor "
    "'_CollectiveQAndF._parts_from_utilities' "
    "changed",
    "combined_source:lookup_constructor_roles": "combined upstream dependency: "
    "exact callable corridor "
    "'_lookup_body_and_roles' changed",
    "combined_source:lookup_original_summary": "combined upstream dependency: "
    "exact callable corridor "
    "'_BoundActionPartsBody.__call__' "
    "changed",
    "combined_source:lookup_same_evaluated_callback": "combined upstream "
    "dependency: exact callable "
    "corridor "
    "'_evaluated_action_parts' "
    "changed",
    "combined_source:unsupported_route_refusal": "combined upstream dependency: "
    "exact callable corridor "
    "'_fail_if_decoupled_route_is_unsupported' "
    "changed",
    "combined_source:rounded_equal_support": "S03 scalar dependency: exact "
    "callable corridor "
    "'_solve_viable_feature_row' changed",
    "combined_source:rightmost_original_endpoint": "S03 scalar dependency: exact "
    "callable corridor "
    "'_solve_viable_feature_row' "
    "changed",
    "combined_source:complete_endpoint_association": "S03 scalar dependency: "
    "exact callable corridor "
    "'_solve_viable_feature_row' "
    "changed",
}
EXPECTED_RETAINED_PREFIX_MUTATION_COUNT = 113
EXPECTED_RETAINED_PREFIX_MUTATION_NAMES_SHA256 = (
    "6da71fb3a4399104984f23159aaad8466a1275f6ecce307c119ab3b9c29a15c5"
)


def retained_prefix_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Keep finite retained-read counterexamples separate from every old registry."""
    specs = _callable_mutation_specs(
        repo_root=repo_root, mutations=_RETAINED_PREFIX_SEMANTIC_MUTATIONS
    )
    for relative, names in _RETAINED_PREFIX_OWNER_SELECTION.items():
        source = (repo_root / relative).read_text(encoding="utf-8")
        for qualname in names:
            tree = ast.parse(source, filename=relative)
            if (
                relative == _NB_PRODUCER_SOURCE
                and qualname in _NB_PRODUCER_OVERLOAD_COUNTS
            ):
                function = _nb_producer_implementation(tree=tree, name=qualname)
            elif (
                relative == _NB_PRODUCER_SOURCE
                and qualname == "_IntervalWinnerStep.__call__"
            ):
                function = _select_interval_winner_call(
                    tree=tree, checker=sys.modules[__name__]
                )
            elif "." in qualname:
                cls, method = qualname.split(".", maxsplit=1)
                _, function = _method_definition(
                    tree=tree, class_name=cls, method_name=method
                )
            else:
                function = _definition(tree=tree, name=qualname)
            function.body = ast.parse("return None").body
            specs[f"retained_prefix:body:{relative}::{qualname}"] = {
                "path": relative,
                "source": ast.unparse(tree) + "\n",
            }
    relative = _NB_PRODUCER_SOURCE
    source = (repo_root / relative).read_text(encoding="utf-8")
    for name, (owner, index, mode) in _RETAINED_PREFIX_STUB_MUTATIONS.items():
        tree = ast.parse(source, filename=relative)
        _nb_producer_implementation(tree=tree, name=owner)
        stubs = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == owner
        ][:-1]
        position = tree.body.index(stubs[index])
        if mode == "annotation":
            parameter = next(
                arg for arg in stubs[index].args.kwonlyargs if arg.arg == "retain_query"
            )
            parameter.annotation = ast.Name(id="bool", ctx=ast.Load())
        elif mode == "duplicate":
            tree.body.insert(position, copy.deepcopy(stubs[index]))
        elif mode == "swap":
            second = tree.body.index(stubs[index + 1])
            tree.body[position], tree.body[second] = (
                tree.body[second],
                tree.body[position],
            )
        else:
            raise ValueError(f"{name}: unknown reviewed declaration mutation")
        specs[name] = {"path": relative, "source": ast.unparse(tree) + "\n"}
    upstream = _upstream_composition_mutation_specs(repo_root=repo_root)
    if set(specs) & set(upstream):
        raise ValueError("Upstream controls overlap retained controls")
    specs.update(upstream)
    return specs


_UPSTREAM_COMPOSITION_CONTRACTS = _contracts(
    {
        "src/_lcm/regime_building/decoupled.py": (
            "get_decoupled_Q_over_a",
            "get_decoupled_max_Q_over_a",
            "_DecoupledQOverA.__call__",
            "household_argmax_and_readout",
            "smoothed_profiles",
            "decoupled_logsum",
            "DecoupledWithActionParts.__call__",
            "DecoupledTasteShockLookup.__call__",
        ),
        "src/_lcm/regime_building/Q_and_F.py": (
            "has_objective_profile",
            "get_Q_and_F_parts",
            "_CollectiveQAndF.parts",
            "_CollectiveQAndF._parts_from_utilities",
        ),
        "src/_lcm/simulation/programs.py": (
            "_lookup_body_and_roles",
            "_BoundActionPartsBody.__call__",
            "_evaluated_action_parts",
        ),
        "src/_lcm/solution/grid_search.py": (
            "_fail_if_decoupled_route_is_unsupported",
        ),
    }
)
_UPSTREAM_COMPOSITION_MUTATIONS = {
    "combined_source:bounded_parts_owner": (
        "src/_lcm/regime_building/decoupled.py",
        "get_decoupled_Q_over_a",
        "expression",
        "BoundedQAndF(function=Q_and_F, parts=True)",
        "get_Q_and_F_parts(Q_and_F=Q_and_F)",
        1,
        None,
    ),
    "combined_source:disabled_constructor_absent": (
        "src/_lcm/regime_building/decoupled.py",
        "get_decoupled_Q_over_a",
        "condition",
        "bounded",
        "True",
        1,
        None,
    ),
    "combined_source:ordinary_state_summary": (
        "src/_lcm/regime_building/decoupled.py",
        "get_decoupled_max_Q_over_a",
        "keyword",
        "bound_summary",
        "False",
        1,
        "productmap",
    ),
    "combined_source:tiled_state_summary": (
        "src/_lcm/regime_building/decoupled.py",
        "get_decoupled_max_Q_over_a",
        "keyword",
        "bound_summary",
        "False",
        1,
        "tiled_productmap",
    ),
    "combined_source:hard_return_summary": (
        "src/_lcm/regime_building/decoupled.py",
        "_DecoupledQOverA.__call__",
        "expression",
        (
            "_with_bound_summary(evaluated=evaluated, "
            "output=(index, value) if "
            "self.publishes_index else (value, "
            "empty))"
        ),
        "(index, value) if self.publishes_index else (value, empty)",
        1,
        None,
    ),
    "combined_source:ev1_value_return_summary": (
        "src/_lcm/regime_building/decoupled.py",
        "_DecoupledQOverA.__call__",
        "expression",
        "_with_bound_summary(evaluated=evaluated, output=(value, empty))",
        "(value, empty)",
        1,
        None,
    ),
    "combined_source:ev1_sample_return_summary": (
        "src/_lcm/regime_building/decoupled.py",
        "_DecoupledQOverA.__call__",
        "expression",
        (
            "_with_bound_summary(evaluated=evaluated, "
            "output=(jnp.where(worthless, -1, "
            "flat_index).astype(jnp.int32), "
            "jnp.where(worthless, -jnp.inf, "
            "_stored_at(smoothed=smoothed, flat=discrete))))"
        ),
        (
            "(jnp.where(worthless, -1, "
            "flat_index).astype(jnp.int32), "
            "jnp.where(worthless, -jnp.inf, "
            "_stored_at(smoothed=smoothed, flat=discrete)))"
        ),
        1,
        None,
    ),
    "combined_source:single_action_evaluation": (
        "src/_lcm/regime_building/decoupled.py",
        "_DecoupledQOverA.__call__",
        "statement",
        (
            "evaluated = "
            "self.parts(next_regime_to_V_arr=next_regime_to_V_arr, "
            "**states_actions_params)"
        ),
        (
            "evaluated = "
            "self.parts(next_regime_to_V_arr=next_regime_to_V_arr, "
            "**states_actions_params)\n"
            "evaluated = "
            "self.parts(next_regime_to_V_arr=next_regime_to_V_arr, "
            "**states_actions_params)"
        ),
        1,
        None,
    ),
    "combined_source:hard_readout_profile": (
        "src/_lcm/regime_building/decoupled.py",
        "household_argmax_and_readout",
        "expression",
        "jnp.reshape(readout, (-1, n_members))",
        "jnp.reshape(selection, (-1, n_members))",
        1,
        None,
    ),
    "combined_source:conditional_stored_profile": (
        "src/_lcm/regime_building/decoupled.py",
        "smoothed_profiles",
        "keyword",
        "readout",
        'cast("FloatND", parts.Q_objective)',
        1,
        "decider_choice",
    ),
    "combined_source:ev1_economic_infinite_support": (
        "src/_lcm/regime_building/decoupled.py",
        "decoupled_logsum",
        "expression",
        "jnp.isfinite(conditional.objective)",
        "probabilities > 0",
        1,
        None,
    ),
    "combined_source:lookup_hard_readout": (
        "src/_lcm/regime_building/decoupled.py",
        "DecoupledWithActionParts.__call__",
        "keyword",
        "readout",
        "Q_objective",
        1,
        "household_argmax_and_readout",
    ),
    "combined_source:lookup_runtime_scale": (
        "src/_lcm/regime_building/decoupled.py",
        "DecoupledTasteShockLookup.__call__",
        "expression",
        'cast("FloatND", kwargs[TASTE_SHOCK_SCALE_PARAM])',
        "jnp.asarray(1.0)",
        1,
        None,
    ),
    "combined_source:objective_metadata_dispatch": (
        "src/_lcm/regime_building/Q_and_F.py",
        "has_objective_profile",
        "expression",
        'getattr(Q_and_F, "objective_aggregator", None) is not None',
        "False",
        1,
        None,
    ),
    "combined_source:ordinary_complete_parts": (
        "src/_lcm/regime_building/Q_and_F.py",
        "get_Q_and_F_parts",
        "expression",
        "kernel.parts",
        "kernel.__call__",
        1,
        None,
    ),
    "combined_source:parts_output_channel": (
        "src/_lcm/regime_building/Q_and_F.py",
        "_CollectiveQAndF.parts",
        "expression",
        (
            "self._parts_from_utilities(next_regime_to_V_arr=next_regime_to_V_arr, "
            "utilities_and_F=self.utilities_and_F(**states_actions_params), "
            "states_actions_params=frozendict(states_actions_params))[0]"
        ),
        (
            "self._parts_from_utilities(next_regime_to_V_arr=next_regime_to_V_arr, "
            "utilities_and_F=self.utilities_and_F(**states_actions_params), "
            "states_actions_params=frozendict(states_actions_params))[1]"
        ),
        1,
        None,
    ),
    "combined_source:ordinary_flow_pool": (
        "src/_lcm/regime_building/Q_and_F.py",
        "_CollectiveQAndF.parts",
        "expression",
        "self.utilities_and_F(**states_actions_params)",
        "self.utilities_and_F(**{})",
        1,
        None,
    ),
    "combined_source:objective_separate_from_stored": (
        "src/_lcm/regime_building/Q_and_F.py",
        "_CollectiveQAndF._parts_from_utilities",
        "keyword",
        "Q_objective",
        "Q_arr",
        1,
        "QAndFParts",
    ),
    "combined_source:lookup_constructor_roles": (
        "src/_lcm/simulation/programs.py",
        "_lookup_body_and_roles",
        "statement",
        (
            "return (partial(DecoupledWithActionParts, members=members, "
            "pareto_weights=pareto_weights), DECOUPLED_LOOKUP_OUTPUT_ROLES)"
        ),
        (
            "return (partial(_DecisionWithActionParts, members=members, "
            "pareto_weights=pareto_weights), ACTION_VALUES_OUTPUT_ROLES)"
        ),
        1,
        None,
    ),
    "combined_source:lookup_original_summary": (
        "src/_lcm/simulation/programs.py",
        "_BoundActionPartsBody.__call__",
        "keyword",
        "bound_status",
        "()",
        1,
        "BoundedResult",
    ),
    "combined_source:lookup_same_evaluated_callback": (
        "src/_lcm/simulation/programs.py",
        "_evaluated_action_parts",
        "statement",
        "return parts",
        "return ()",
        1,
        None,
    ),
    "combined_source:unsupported_route_refusal": (
        "src/_lcm/solution/grid_search.py",
        "_fail_if_decoupled_route_is_unsupported",
        "condition",
        "unsupported",
        "False",
        1,
        None,
    ),
    "combined_source:rounded_equal_support": (
        "src/_lcm/egm/one_asset_egm_step.py",
        "_solve_viable_feature_row",
        "expression",
        "support[1:] >= support[:-1]",
        "support[1:] > support[:-1]",
        1,
        None,
    ),
    "combined_source:rightmost_original_endpoint": (
        "src/_lcm/egm/one_asset_egm_step.py",
        "_solve_viable_feature_row",
        "statement",
        "selected_original = indices[lower]",
        "selected_original = indices[jnp.maximum(lower - 1, 0)]",
        1,
        None,
    ),
    "combined_source:complete_endpoint_association": (
        "src/_lcm/egm/one_asset_egm_step.py",
        "_solve_viable_feature_row",
        "expression",
        "value_endog[selected_original]",
        "value_endog[indices[0]]",
        1,
        None,
    ),
}


def _upstream_composition_mutation_specs(
    *, repo_root: Path
) -> dict[str, dict[str, str]]:
    """Apply one named upstream expression, condition, keyword or statement change."""
    specs = {}
    for name, (
        relative,
        qualname,
        mode,
        old,
        new,
        expected_count,
        callee,
    ) in _UPSTREAM_COMPOSITION_MUTATIONS.items():
        tree = ast.parse((repo_root / relative).read_text(encoding="utf-8"))
        if "." in qualname:
            class_name, method_name = qualname.split(".", maxsplit=1)
            _, function = _method_definition(
                tree=tree, class_name=class_name, method_name=method_name
            )
        else:
            function = _definition(tree=tree, name=qualname)
        if mode == "statement":
            expected = ast.parse(old).body
            if len(expected) != 1:
                raise ValueError(
                    f"{name}: a statement control needs one original anchor"
                )
            matches = [
                node
                for node in ast.walk(function)
                if isinstance(node, ast.stmt)
                and _ast_key(node) == _ast_key(expected[0])
            ]
        elif mode == "keyword":
            matches = [
                keyword
                for node in ast.walk(function)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == callee
                for keyword in node.keywords
                if keyword.arg == old
            ]
        elif mode == "condition":
            expected = ast.parse(old, mode="eval").body
            matches = [
                node
                for node in ast.walk(function)
                if isinstance(node, ast.If | ast.IfExp)
                and _ast_key(node.test) == _ast_key(expected)
            ]
        elif mode == "expression":
            expected = ast.parse(old, mode="eval").body
            matches = [
                node
                for node in ast.walk(function)
                if isinstance(node, ast.expr) and _ast_key(node) == _ast_key(expected)
            ]
        else:
            raise ValueError(f"{name}: unreviewed upstream mutation mode {mode!r}")
        if len(matches) != expected_count or expected_count != 1:
            raise ValueError(f"{name}: expected one anchor, found {len(matches)}")
        if mode == "statement":
            replacement = ast.parse(new).body
            for parent in ast.walk(function):
                for attribute, values in ast.iter_fields(parent):
                    if isinstance(values, list) and any(
                        value is matches[0] for value in values
                    ):
                        changed = []
                        for value in values:
                            changed.extend(
                                copy.deepcopy(replacement)
                                if value is matches[0]
                                else [value]
                            )
                        setattr(parent, attribute, changed)
        elif mode == "keyword":
            cast("ast.keyword", matches[0]).value = ast.parse(new, mode="eval").body
        elif mode == "condition":
            cast("ast.If | ast.IfExp", matches[0]).test = ast.parse(
                new, mode="eval"
            ).body
        else:
            replacement = ast.parse(new, mode="eval").body
            for parent in ast.walk(function):
                for attribute, value in ast.iter_fields(parent):
                    if value is matches[0]:
                        setattr(parent, attribute, copy.deepcopy(replacement))
                    elif isinstance(value, list):
                        setattr(
                            parent,
                            attribute,
                            [
                                copy.deepcopy(replacement)
                                if item is matches[0]
                                else item
                                for item in value
                            ],
                        )
        mutated = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
        ast.parse(mutated, filename=relative)
        specs[name] = {"path": relative, "source": mutated}
    return specs


def _upstream_composition_errors(*, tree: ast.Module, source: SourcePath) -> list[str]:
    """Authenticate the finite upstream composition bodies in their canonical store."""
    surface, callables = _UPSTREAM_COMPOSITION_CONTRACTS[source]
    errors = _exact_callable_errors(
        tree=tree, label="combined upstream dependency", contracts=callables
    )
    if _transport_module_surface(tree) != surface:
        errors.append(
            f"combined upstream dependency: {source} declaration surface changed"
        )
    return errors
