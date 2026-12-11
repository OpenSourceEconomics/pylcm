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
import copy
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
PROCESS_IID_SOURCE = "src/_lcm/processes/iid.py"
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
SIMULATION_UNIT_SOURCE = "src/_lcm/simulation/unit_executor.py"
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
    SIMULATION_UNIT_SOURCE,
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
    PROCESS_IID_SOURCE,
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
    "src/_lcm/current_iid.py": "873402ba06d298dde32adb17a57998177a211d9f38185e769f7ed57a6e0fa943",
    "src/_lcm/simulation/current_iid.py": "b8f97791df24c820e93eb4b77041a6b89e06dee9579d421005a89c532bc40e7a",
    "src/_lcm/egm/asset_row.py": "a1754248507153a646157269741645c745b956c916821d592d009e429d97c8fe",
    "src/_lcm/egm/continuation.py": "ecea4e3e177c92abd735e9365edf0578b2dd4795fadfdca5286147123595d5f0",
    "src/_lcm/egm/dcegm_query.py": "5d4eed35b944d3398dfbb671997f70fcb365468f4b05b3b463791cc9494c749f",
    "src/_lcm/egm/dcegm_query_model.py": "5900aa7c3d566a92a75c63415484edf284c5544c09da153199cf373b7d558705",
    "src/_lcm/egm/regime_introspection.py": "735d68b0c0cb726c3eee8ccb9f851da59d167a59804ddba10ec6c051bc836ee1",
    "src/_lcm/egm/step.py": "e5957373812fd8781778e1bba423c26671465fddac64187fa514c4b2b443f92f",
    "src/_lcm/egm/step_core.py": "7938a9c1f8d2cf600bd06f6091732306415f333d7498ad69c23fe5a6f7d91377",
    "src/_lcm/solution/dcegm.py": "6f84783accc8969c2e268fcc911ec042519c1db61a4f61ee0ad77a4c99d864e4",
    DECOUPLED_BOUND_SOURCE: "d7262c0b277515ddccab0e295fa8fc330c2e1186cf07b8a8d0621761540d1891",
    S03_EULER_SOURCE: "a5e95cde939adcefdf3d8310f6617df4f203ae3479bc318cd92ac51c020d0f55",
    S03_DECLARED_LAW_SOURCE: "635329b1a16ebe7b80ae57acfcc3fa3fd2c1b65a7b6778d1f72dc985f47e0e69",
    S03_INTERP_SOURCE: "5342395107f83af0473fcab69b8e73c5aae2f4024b67c0d0c00d33d543132159",
    S03_NUMERIC_INVERSE_SOURCE: "57b4d9983131c5b4ce102c96372c21517b7d8932e0e5d576a4e95e585a7597ea",
    S03_ONE_ASSET_STEP_SOURCE: "6eae6742eea09737355bbcb672d74cacc0487ec4bbfe2c458c0071c3099ef250",
    S03_PREFERENCES_SOURCE: "c93e96e0cee0768270613cd2387e0e90a6874f03ada6c7f8055432007d84bbe6",
    S03_SCALAR_QUERY_SOURCE: "f3842ba481bfe61e004af9284c835d8679d1ff920ac92cf4483fce91dcd12eeb",
    S02__LCM_EGM_OUTER_ENVELOPE_SOURCE: "26b883d7706f6fe545d6153457ac99131a286ee8d605201e66edc79d9a74920b",
    S02_LANDING_COUNTS_SOURCE: "ceaab9b3b8a3d4e138d54f584d7f64e1c1233795ddd047e16652c845b36f0181",
    S02__LCM_CONTINUATION_SOURCE: "2397d3b9855695555b07e7a3dbf1aeed97ec52b7b733027d8a6a94f6b9c839c1",
    S02__LCM_EGM_BUDGET_SOURCE: "1c8fb0cbc8f9156950bea34c71c9ccce2c58ac17ec6b9f1221f8c8966f1031d2",
    S02__LCM_EGM_CARRY_SOURCE: "970a13d53ca0fd9e8200504d4f915815ed566afc666d3f22449ecf0370d79b4d",
    S02__LCM_EGM_QUERY_DATA_SOURCE: "5ca53117248f9009d4d9b696fdb46a361fa47c5b082757ccc9beb6ccd967bde3",
    S02__LCM_REGIME_BUILDING_Q_AND_F_SOURCE: "f4a0d6ba2072653ed2099713fa91398ec1885f1bf51b6a0f904bd6815545a654",
    S02__LCM_SIMULATION_AGENT_PARALLEL_SOURCE: "e7f764cf8dd0b7f2b0ef6a889b5e5b95dd366df9f485b416dfff9d40cb818644",
    S02__LCM_SOLUTION_EGM_SOURCE: "bd63bb9b98de83014d306228e60485e697884ab9cb92f236ecf086da89b9c5a6",
    S02__LCM_SOLUTION_KERNEL_OUTPUT_SOURCE: "4b814b0aecacb22cc1f5b47d6bb9006f3f0f5eb08dc0eb18f1345fcd4becb770",
    AGE_BOUND_NORMALIZATION_SOURCE: "9ddfc2bb8a7e8dabc2fb8b53b120fdd7579c8502ee409b93fb804f45ff2132ae",
    DYNAMIC_BOUND_SOURCE: "870175e7d17825b3ff943377b2c521137f6d4898d377ad6abc3e8fd68249fad2",
    POST_DECISION_BOUND_SOURCE: "4ff8b8c7b64be2395c821acb5f328765c7a9ac2c5198fd0b2be3960227837f6c",
    BOUND_PROOF_SOURCE: "b001df34cfbeff170c40f7d052de76408508e03b50395531d77122ae4279d72a",
    BOUND_NORMALIZATION_SOURCE: "7850582e96a52661443c1d5b08a5d3dde0845af2c8598094affaab2ee1fc0c88",
    USER_REGIME_BOUND_SOURCE: "54bd4c809a0e46e2b63ac5532eb76e6cb52e8e7217f104cb06ef12913568c517",
    LIQUID_BOUND_DECLARATION_SOURCE: "751e18767bccd13540094eb5e518503c0d029faed30bf05a818c1f8c1cc01e21",
    FEASIBILITY_SOURCE: "60b0ebff7fecc07083f9e7850692844870fb9ef13d0ea0262fa64cd5fdc4069c",
    ACTION_GRID_SOURCE: "76a059f7cc7d7e7d2a99e0ffd626ddbd76b89724d5e24f3bb10ad86501268309",
    SUPPORT_TRANSITION_CHECKS_SOURCE: "5ef07e941d165494d3c0d1bf1859f196755ba458278a017c204e3723d8ca8bb7",
    SUPPORT_DIAGNOSTICS_SOURCE: "15aab27db77f3f9f9699697bc32f201a018f43b1a4653f9c3b2caee0e7ae16db",
    SUPPORT_PRECONDITIONS_SOURCE: "da5f1e11c0c8c86970e629aa4d3286ecaab9e0c030d6bd53adbf3ef985a7f414",
    SUPPORT_AUTHORITY_SOURCE: "faa4706344863c0d115197115606bebc69bc3cf585fdcb3d31ad301b20696b63",
    SUPPORT_FINGERPRINT_SOURCE: "dcd123b1589eb2abad627be8bed680eb65289cd38787bd82f9da860bb68b7219",
    UNIFORM_PROCESS_GRID_SOURCE: "eb247bb4f64619866e36c1f4b6fd77903a4f975f1402a719e037d0a072f1494e",
    EAGER_STAGE_SOURCE: "028ad01f35bb25465e26b2ffed69187b4359ea8764450c7acb34b7c72a48c1ca",
    PROCESS_GRID_RESOLUTION_SOURCE: "2d00bbc058e022abc9150a60782b9689b8446d894029b30d99f916e5a7d128bf",
    NATIVE_VALUES_SOURCE: "4e7302d6cacb53a20f6a0a08e7f57d6e074dedddd8f6a95944a9ed1ed4df7bda",
    NATIVE_ARCHIVE_SOURCE: "3a15074224e4ab41621a3647162a53c545733c7947772330f8699358ea00615c",
    STRUCTURAL_BLUEPRINTS_SOURCE: "28bbe1b8f6301458e86ad7ee8bcf3bfb02184b163c3f3b038d88b0a261cf8af9",
    SOLVE_PENDING_WORK_SOURCE: "5629a30a65f402a6c4a542dc3287b045e6b823c7f005f4b92cf0ffaac0930ad6",
    EAGER_CORE_SOURCE: "d0049c2a38d3b77abc1c4cff1300f20ca034dff37b77edf7183537471d1cdb90",
    RUNTIME_SHARDING_SOURCE: "13f6b68846532c6631f27db1c84b47f6c866a992e037dfd8e40c791c16f50f90",
    COMBINED_ABSTRACT_PROGRAM_INPUTS_SOURCE: "1ade513e829c0bd8e053b90ab312e53f7b51a5a4da6ae1000079c5684a8017e4",
    COMBINED_ASSEMBLY_SOURCE: "512fe6f164d4f728434c0c6cc88c9d58185ecae58147587573f591ff09b640d0",
    COMBINED_CHUNK_ADMISSION_SOURCE: "6fd8fa8fa8992043142af6495506b4154a2b35d5cee054c1c8cbbfcff1f4cb3d",
    COMBINED_CHUNK_OFFLOAD_SOURCE: "4b7501fe6b0db219389779c5f4113d670ced4a771933828a4c7ce1c19a50cb67",
    COMBINED_CHUNK_OPERATIONS_SOURCE: "6f42c7bc33eaf92584adcb5f9f297e0f6d3b04cdb87ee6f0c99404fadf7da671",
    COMBINED_CHUNK_PLANNING_SOURCE: "ff981a239b1e8a2d528d0fd6214a4207794df4dca1fccb7542805d5831c8c88e",
    COMBINED_CHUNK_PROFILE_INVENTORY_SOURCE: "232a98a1c121b89b5e72b87f5b5b8cf0e7e8743b64e8e7d7c4a32128dd71c07a",
    COMBINED_CHUNK_PROFILES_SOURCE: "54b0b3229ac5d579f903ae5ca1e7ccd2d60e86344c40efccfc457525f79526ca",
    COMBINED_DIAGNOSTIC_OPERATIONS_SOURCE: "e0811986c29a2af405ddf2568a4085f6cbc5bb6b7425333ca8e92047208150ec",
    COMBINED_FORWARD_PROGRAM_PROFILES_SOURCE: "b41871b647cad570368cf9ac19dbeca55a9c744ff6f13f7fd7fa8d3b580903e3",
    COMBINED_POPULATION_OPERATIONS_SOURCE: "aa0cd1df7f87f84743b0a1d2d29674e188a143acf48aad077dc87c126314da2e",
    COMBINED_PROGRAM_ARGUMENTS_SOURCE: "ca564da573edcd846b10a2db057dd0bd7e85804df1ee6f4014821a789045c07c",
    COMBINED_SOLUTION_COPIES_SOURCE: "fbe188d3954a523522624823c769fda4c5831e138d2cb8421fc0f1453946886d",
    COMBINED_RESULT_SNAPSHOT_SOURCE: "4f0f791e5811cd4afcf1a53b10202d85fa6aff2f05f3f49d8de910cedd617398",
    COMBINED_VALIDATE_V_SOURCE: "3bfdd8cbbd7aeaa9d075f32d04709a9e50a24f803b85f83d8a96a9cc8360ae5b",
    COMBINED_LOGGING_SOURCE: "c2a7abd2cdbfb4f12f2f700a0cf1cf4be84f93291f68c25cf3c3034137511e28",
    COMBINED_AUTHORITY_SOURCE: "7de23fa0421409d62ddfa45d7528596e7166107c2f1e580a7ac72c962b117785",
    COMBINED_ENTRIES_SOURCE: "0c27d42858dde4a34b5e82a3622dee9c7b240c0c9c3284a2ba4a898bbf9a6510",
    COMBINED_STORES_SOURCE: "1089f32eab9e79abf1dc990b3bbf99def73b93621a9558a892b32fbcd75e5e11",
    SIMULATION_POLICY_PROGRAMS_SOURCE: "db0f053c7141b7889e1d96d99593f0b48c27f3d85a2a0ecc05898a9643e08fea",
    PUBLISHED_POLICY_SOURCE: "945b7561e8742d9a76fb744e16d816244a31d94c4c42329fb69ebdf873f9ed12",
    SIMULATION_ENTRY_ALLOCATIONS_SOURCE: "c45e2686feaf2d69e620dc14e89c863b6b5d589666d86cce29e0b86c29eb8abb",
    NBEGM_SOURCE: "f2dbde3229b7d3f16a09be9aefc0091efcf3de5153a613cb26285b95bce41dc3",
    CONTINUATION_ARGUMENTS_SOURCE: "2bfffbd49e5a2e267fcfdefadd21cf4249dcc6979a6ff4889098c37a06dcc0e1",
    SIMULATION_TASTE_STREAM_SOURCE: "5c1e34d8d085a94edc2f01ec683f8f20238e4b9f415e3c32625c0e91f93a99f0",
    SIMULATION_MEMBERSHIP_SOURCE: "1457571cf1fdd9b4fc25b8740c6f0af5e1c4970a95a609651e705e61468fb339",
    COMPILER_INPUTS_SOURCE: "c2df405f63a61f7d5201d754c95bcca9fdc213c97c1533025080da80814cda70",
    SIMULATION_OPERANDS_SOURCE: "c166ea6990fa5b88d5366eccbd1dc77170dd0668fe0ed205b259b2f090115b21",
    SIMULATION_UNIT_SOURCE: "a715908a87b34f8031353c053290e4f0a8bdaa999b605f2a841796347c4ccddd",
    SIMULATION_HOST_SOURCE: "81fbcf3e999c09034f75e206b4a5069346271717f6e9e6fefb2ae609f003d772",
    SIMULATION_MEMORY_SOURCE: "d733336c7377c496c2834c0cb3fa989cf046940aa9264373beafc4873e71a48a",
    SIMULATION_PERIOD_INPUTS_SOURCE: "b8b74fdd9ae1c514aea431d528fb8146c85f6ff16aaec2088cde3399eaf71fb0",
    SIMULATION_REPLAY_INPUTS_SOURCE: "430546efd2a25ad92a9e7474ba8c7df4e0a1cb218c9750ade1ba6479baa42c1c",
    SIMULATION_VALUE_READS_SOURCE: "01cb07e75f1546688851b795b473648c0549cb473f26d6e181b027b0c433d96a",
    SIMULATION_VALUE_PLACEMENT_SOURCE: "51fa3b6b455358a45dadc71d23a829ae6fa98e16051278e05c181e5c0672b987",
    SIMULATION_CHUNK_INPUTS_SOURCE: "f1c802529b41f71e4805aa21a2ed7cfbbfecb046a58cbcb6a2c8e5300d3e3a79",
    SIMULATION_ENTRY_INPUTS_SOURCE: "4cc1968398b169fe94d7ebde349b58192dabfca4bee93f1d5e98a0d3da0839e7",
    SIMULATION_RESIDENCY_SOURCE: "6e976a72274c36253b015be76a2a42c457886f9b2c21fae2a897f12ad2e052e1",
    SIMULATION_GATED_ROUTING_SOURCE: "c41bdba0fd1e5847d5bbe4649d742959cbcbc725be8a3202156fd0a34568f9b5",
    VALUE_TOPOLOGY_SOURCE: "90d242826f8e7f0c060b3d1d2225538b504072dba77ee3f9850802bb6aa4b29b",
    RETAINED_BUFFERS_SOURCE: "bd8a0c05f900e3f2a2781ec0b8734f65e081d85e8f86d1dd4803ac09b8487aa9",
    SCHEDULER_SOURCE: "9ab38b798dd77b9508d72c08adf8b9dd7994753c7050e6de055a7a170e08a210",
    LIVENESS_SOURCE: "ee283c14ad41b8e9bc36b40ba7c6812269e14e92e0afc2b71e48d841271613af",
    CONTINUATION_READS_SOURCE: "35dfa6999f53742aa6b824578c5105a22c472884daeed0d33d4aaf195200e8e5",
    WORKSPACE_PLANNING_SOURCE: "496ffb297a535cbf6b13229eecdc1fbf52b87c63a64989cadb56f858b19c71bb",
    SIMULATION_PROGRAMS_SOURCE: "df1170bde9b9065a3e2c46722b502f784d59d82dfa9b15ba9009a034354ffe4d",
    SIMULATION_PROGRAM_TYPES_SOURCE: "0c78891953a0c912cfe84f49b4f2739de4490c3a525ab25593f8d6b6e6372285",
    SIMULATION_RUNTIME_SOURCE: "5cdcd981fcef2eefcf3ad4d63387f9b7e7a157d7331884a641fe01574e9db8f3",
    LOGSUM_SOURCE: "e12061dd4f0f0176324182a2eb875cb6ebe4b97174091c597d46a622df93ff1b",
    ARGMAX_SOURCE: "eccb5bec3d09bf3386091437dc2e23132d0b65f68d2ac46391a8da6926722a2b",
    COLLECTIVE_SOURCE: "3cab5668d6e58e85c8c69b3ad0406da1d3e141d3a1fb6d01e66c43e529bf2539",
    MAX_Q_SOURCE: "792b0205f76b67c8df940f7b2395d0a03ddd47d85f72d02cd5bde91f6fd814c2",
    PROCESSING_SOURCE: "98d572d4fae07051f55b2b422a7a858961a20e4294fef4ef66b30a889a967d3e",
    GRID_SEARCH_SOURCE: "757d18e45f4324ed9007e08698b90334b2e0e0b6b9786cf6a4f348c3abc005ff",
    CORE_PROGRAM_SOURCE: "7d8197a3d2607a3380be63408ae4cf2b8d8ebbe68b043cc3aff76bf1f5c6b78a",
    OUTPUT_LAYOUT_SOURCE: "8c1c2da98d43d3a5b8155d01418899ecc3b99730aef73c274b3f959b8dced07b",
    VALUE_TRANSFER_SOURCE: "166ce65369b495ebf8c55f38c8418b15ea19a8365ef1a6d0a9aced14f6470283",
    FOOTPRINT_SOURCE: "e87cd4319089bbdcc17c02d437da5b2db7173f2e871462a5c61f9214641940fa",
    INTERNAL_OUTPUTS_SOURCE: "e41e5581295b427e22ecb3f533281c030fec77c01cf224d1a844ae6f54fe28e1",
    ACTION_STREAMING_SOURCE: "76ccaed4ffbd6e8b967767456536a7d90cf6d5dfe580cd27a72751142ab686d7",
    ACTION_REDUCTION_SOURCE: "bb61d2f5e9b8688fff218d2dd5f126b6f1fc45615036a87da40ecdb53573161e",
    COLLECTIVE_ACTION_REDUCTION_SOURCE: "e587a4083ced7536fe8fad480e002ba72e308512dcb97ec42457f4618c99e2f7",
    DISPATCHERS_SOURCE: "56f74436ecb2853f7f11aa6e78f0cedbc8b69b3b60d85b7d7370255fdfff2c45",
    FUNCTOOLS_SOURCE: "f0bac3bd822f157e43b08b2f677aca8142fa0e60e101cfd6af5a2e69327132dd",
    CONTAINERS_SOURCE: "f6b3f4590d382b2a501daebc615da5937340edcc2b390ee13c705570c57ebf9a",
    ZERO_SAFE_SOURCE: "3bb19cb1f62681dd9db9981fde1244e8b0d78247e3344c72fd195ba31594b0a0",
    PROBABILITY_SOURCE: "520eb5eaf1349a1eb40d927834168429c6830e61e17f5d2308cfe6a089f893d7",
    ENGINE_SOURCE: "16dc1508b71939dc515c1eee8f571801b04e072f3b2aa355b46bcfbc0c68788b",
    STATE_ACTION_SPACE_SOURCE: "fbde26f323f91ace90251be29911bbccdd4560e0768fa3422d23cfa5bea4418d",
    SIMULATION_SOURCE: "c38e1a5e881b1d2745248b86dec934dceabfba77b39bbef0a2f0341661b7b9ab",
    SIMULATION_TRANSITIONS_SOURCE: "cc34862a8c9e09db3941ff5bbce196fc598bcef8888b154edad1a8c16d7565bb",
    SIMULATION_COMPILE_SOURCE: "738e162d5118d6fa2f97ad3da0c1794875e553483cb597920d252fff10a7c1d5",
    MODEL_SOURCE: "51f9a09a050f434b5742e21dc9dbef56d4fccf8f412df28c850e025ad4361078",
    SOLVER_API_SOURCE: "14205b48f265454dce4472f3913fb732a95930eafe5819c4d9f4149ae7ad231c",
    BACKWARD_INDUCTION_SOURCE: "e591ab9d953af87b604f465bc762654f55c5c6fc0d2d2e48387da2891776e266",
    PERIOD_REPLAY_SOURCE: "cd04c85f0f5cad0ababe4e9b9e3c0b6be48d873592e60262f896bfa47733dc4c",
    INITIAL_CONDITIONS_SOURCE: "d467abda02d106c3c384e68ffc755c21c3869fc75a427cdc267e51eb6727aac9",
    RESULT_SOURCE: "7c3bb25af76553c931d4f6723f70492d0b3a4197e2bb1acf99f4429c008ec28d",
    RESULT_DATAFRAME_SOURCE: "ee6e3eb508af05b18c8e707b115d8f8e0e80540c3271c67481a2191012711d32",
    RESULT_METADATA_SOURCE: "f76c274e73fe74919c929395ec8fcb2add49093182c376ffa62a95bdf54eec57",
    ADDITIONAL_TARGETS_SOURCE: "a452e9b42748ef460d9069eacfdf56c0e2c096fd18add3e1f57bb6c3cedaa868",
    SIMULATION_RANDOM_SOURCE: "69892746c3c8c006c03f4674466a7f293f9fea843eefeb15fca6f8e2d6e828ef",
    FOLD_ZERO_SAFE_SOURCE: "f5555202874e514a33026a5e0d8a96fa153dcd378468316927fb88f355765650",
    SOLUTION_CONTRACT_SOURCE: "9e325649b3df4fafa805ff73b8c7abf5539afedb45ad96c436d3b7dee3822156",
    GRIDS_INIT_SOURCE: "a3b489f06a70dc3604b6d46f7e085a3b2fd7747b5788855c4c9859a0c6341f50",
    GRID_BASE_SOURCE: "2d9c7f1a0827f3ca172417a2ee2bf60b15c9ccb3dcedf3a94fb502e2d57538de",
    GRID_COORDINATES_SOURCE: "b4e39028df9514ac4f2195d6f2136fb299d7f96c2884938ef46b0c3d02cdd91c",
    DISCRETE_GRID_SOURCE: "9f861df13f814a69f3a535634f8e2ad14b1e7128f39dd0cf3baa5a9bd9e04c51",
    CONTINUOUS_GRID_SOURCE: "742d85685b280ff7ed9530f4945a8fdb00d0a10be0a0658ead86547af7a9f9bf",
    PIECEWISE_GRID_SOURCE: "4563eb46d8626539f01b98a375449322110f20ec5d155b18f6977f28b012a891",
    PROCESSES_INIT_SOURCE: "fbce6ed4c889cf4c30f5242c142b4dcf2fa9e186b75cd17be1557f827abff00a",
    PROCESS_BASE_SOURCE: "afc84249c8dd1d902cacb6b8404b1ca042fc8e2a9cfe0145f96a1d6407279285",
    PROCESS_IID_SOURCE: "3833704ce1e2cac4a12391d08602b34fbf4518309976b8c884528f2697b78b40",
    PROCESS_AR1_SOURCE: "e093a9bd7b9948289623c13bb9a250bd1c99854cd4c178c4c4095bbe3b61985f",
    PROCESS_AR1_ON_NODES_SOURCE: "1da6c847824d8ca4afc8d4c06235b987163fcc89791c4ab71f913d0b07f1c292",
    LCM_GRIDS_SOURCE: "8db8618ce4f281827dca9614fda7f7a3899d428d7982c02be3b96d8f41437693",
    LCM_PROCESSES_SOURCE: "4a6f94ce965d6ad8afb80542cbf87d24129a54457e3516d3ebdf55e5255d7b05",
    LCM_STATE_CONDITIONED_SOURCE: "4d9329a3e7360ed93f02554210a13cb6f6d0df6a99162608030833c100f59446",
    VARIABLES_SOURCE: "8445fd5d92144d013955027460ee204debfdcedf8bb5ef5d10092538cd18de8c",
    PARAMS_REGIME_TEMPLATE_SOURCE: "ceb6388676de80d9b2a3fb7d86c0161b94081e41548ea95bb43946d76614698f",
    PARAMS_PROCESSING_SOURCE: "71119e425cea4b974662711b693bc9d62d5bf2ffcf1aafa050f2f0c65f8c7526",
    DTYPES_SOURCE: "ad663c3461f511b64bdbad3fc9741d1ee54e18c2c3df52555cbb6c1a2cace29e",
    LCM_TYPING_SOURCE: "ce6c96e1640806276d8f6d9ef9f5a3c7887b1a7b1b551df25f0ea01e6501669e",
    NAMESPACE_SOURCE: "8485eba9945003dcc7c53287447f02f71c8c5d799a3c703518b40b769428b6e7",
    PANDAS_UTILS_SOURCE: "d60345f870f89663e992381c79bfaee9bd891261d4f89943d84f63bdc50ae3af",
    MODEL_PROCESSING_SOURCE: "22cd68bb05efc43d7b29ef7a08ba3cf7c5857252b403db495bdc0c5e6c2b5ceb",
    "src/_lcm/egm/upper_envelope/__init__.py": "2615b9a364b7ca1c927ca68b752cff17b318268adddbb2c234c145ed59c196d8",
    "src/_lcm/egm/upper_envelope/segment_envelope.py": "0003699e0cfd164eed4ac9076e6c5db9fd237c8cf5c678a45af4494aabd6e1f6",
    "src/_lcm/egm/nested_floor.py": "8983b037774946af7a90aa106268659a69963e2d8f5dd4b55c6f5532dd2dbb72",
    "src/_lcm/egm/finite_negm_query.py": "7ce90cf75e272da35fbe28608c88b2cbd1a93201e5c1b785b480b75f1e311289",
    "src/_lcm/egm/adaptive_nbegm_producer.py": "6e981492ef9f803816a1b6e579818e02c9754395b0dac2a19355c0361b115574",
    "src/_lcm/egm/nbegm_query_model.py": "584b35825151c5a84195f425841c44ba3737c1adf21290f49b240ce4876f60c4",
    "src/_lcm/egm/nbegm_query.py": "d1ce8febb03a05f0b02364967560eed371d4fd317a83b8464741c31fd948fbdd",
    "src/_lcm/solution/negm.py": "c5d6b02a042a163b245263c23d89c8573e8693fc45ba0e7c79559486633bdfa2",
    "src/_lcm/solution/nnbegm.py": "cb6958fbbc97e230058fd519a5d3c683299c357bf7b1704dacdfbbf47bc30617",
    "src/_lcm/egm/outer_candidates.py": "80e71a6fee493044cae0bb0af7da63c312788149f1488f4502dd7ffe9c2f2ed5",
    "src/_lcm/egm/outer_interpolation.py": "2b1ec6fe0de427f994df39abade21f38cd05317b0e50a80da95fad8dd24ce6df",
    "src/_lcm/egm/outer_refinement.py": "03f1fc3529d3ec003948d515940407118533799f966dc5ca7f4a1ec4329de109",
    "src/_lcm/optimization/golden_section.py": "9e76572097e0281e76e59c0b7b430929cc9147754354780a6321f500bcd53f85",
    "src/_lcm/egm/upper_envelope/query.py": "c555477ccb82c30b5ef4b037b3bffb7867664963da0304479e16e3726bce4487",
    "src/_lcm/utils/counts.py": "a9087a3c42d32ff0ca82cf24fda2b59ed57cb77efef94714a37a6ca7cf7a3f82",
    "src/_lcm/egm/nbegm_step.py": "a2006cd5d302b55b973da06ae596ec345248848fea5e825cd5e47dcca2568599",
    "src/_lcm/egm/nbegm_segments.py": "658a74ca40e3da1c025c3d03e0f8bf695feb45953113521a4700f2c1d1890505",
    "src/_lcm/egm/framed_arithmetic.py": "f4b1fa68cc765fc1450222f7370256306d22b92a6488b40c3575e98f44e43877",
    "src/_lcm/egm/ez_kernel.py": "1cbc9e887fcb5916c16ca4a93a8f1855eee4885760892e16e7ab564a85b95d00",
    "src/_lcm/power_mean.py": "c6765430269abadea3d46196071be20173411632836848b73844b9a8c833b60c",
    "src/_lcm/simulation/random_address.py": "d8c04604441bc6cd05131dc664b85b4fe71052eeffa017d98b06fbef6f8564c0",
    "src/lcm/shocks.py": "8327be16e3a3982b283ff466d60440a0aa93fc8d5407b110aeb6c9d3389086f3",
    "src/_lcm/shock_overrides.py": "c112ef6dd96782cb354197623a43a861c65305cc362f8ca8b91360462762123a",
    "src/_lcm/simulation/current_iid_overrides.py": "fd999d36e87c4e92c3df0b14b3cd0bc73086b9fda0f7aaafb0fc66a05d129b8b",
}

EXPECTED_DIRECT_FLOW_MUTATION_COUNT = 362
EXPECTED_DIRECT_FLOW_MUTATION_NAMES_SHA256 = (
    "06e2d12297b5811c6808bdd7056ee03ab896f19a8b48ddbd0cdcfa043fdf882c"
)
EXPECTED_SUPPLEMENTAL_MUTATION_COUNT = 94
EXPECTED_SUPPLEMENTAL_MUTATION_NAMES_SHA256 = (
    "7608b456ddbde38de63537034bbecdfdaa3f443b84ced77ed1e6ea1a558679ba"
)
EXPECTED_UNIFORM_PROCESS_MUTATION_COUNT = 37
EXPECTED_UNIFORM_PROCESS_MUTATION_NAMES_SHA256 = (
    "63206e56f35b0b5d4581354c33f127416231b365384a78f2adee314ca93566b5"
)


# Every reviewed corridor pin stands here once, keyed by the certified source it
# describes: the module transport surface (`None` where no family checks one) and
# the docstring-free AST digest of each pinned callable. Each certificate family
# below selects its subset by name through `_contracts`, `_callable_pins` or
# `_surface_pin`, so one reviewed fact is never written twice, and a stored pin
# that no family selects is a verifier error rather than a silent no-op.
_CORRIDOR_PINS: dict[str, tuple[str | None, dict[str, str]]] = {
    "src/lcm/shocks.py": (
        "16943f9bf12f0d0bb1f73f2be1bd872c5466b8e59ed00cafd8d3f0e0baf77538",
        {
            "BaseInnovations.__post_init__": "5ed2cb6c366304b6c3997aa4d96ecbc7061708c8553875aa9c6d81c78ce27ab2",
            "PhysicalValues.__post_init__": "2b1fa01cffea577e1a326c2a33d4dd00cef5026168c44cf9184947f57662672e",
            "ShockGroup._correlation_factor": "2348c10d5d9b2dc7e9497bba7ecaf938f75ca2c2db2c1c86f53816cd6ed19c12",
            "ShockGroup._has_identity_correlation": "2f9c611ccc821fa82e470f84ef0316a7b443d110b047cb1844773be44a078f4e",
            "ShockGroup._realise": "b37f4ae87d06b192fb239f3f761c44e053dd57453016510413d1f4188469c7bb",
            "ShockGroup.validate_runtime_correlation": "5530dee1aac91ff23c35cbf56abec37581c8bb5424244b934f49ad8ad4d52c71",
            "_continuous_value": "6f4434d0c0a42796816f9a38b2ec86f430fd6ec526ae0c13d16a393f1e2debc2",
            "_correlation_pivots": "9d629ac925396be072ef55877d72bccb2717673a0f319dcb5adf610b90be0367",
            "_law_validity": "4d03da849c7c3804fccc2612d703f087943cf39ece918a38c0d4d08a2bdb9811",
            "_resolve_parameter": "9efd1a94461987da1d0298675e4336a8713e9503e3373b44d62df386c9e8bb17",
            "_runtime_support_validity": "19a2c697579ef48e7c9df652eeccc4ef9fe00e36869f054c3e9af34e33500909",
            "_validate_correlation": "ed0d91621f82c0af843eac5fc10d990ffa0d4cb5eacca8c1161a5fa3750e7466",
            "_validate_override_array": "686f3fcdf6ce7a1955170329cce24aa58a0973743e6da85bdb7b6a011fba6b03",
        },
    ),
    "src/_lcm/shock_overrides.py": (
        "05d9a69f99455e413e6a61014e28fc8439508df3c1cda6286ce691caa9b6fac1",
        {
            "_flatten_override": "2bd25f50aa424a3b5a598a65a250a83926d24ecb7fa9d70fe5133d08eb72c70a",
            "_flatten_override_with_keys": "94b1a11894b9596ba46612a1f4e44c53af720105fd99bb9241944581a21ceaa4",
            "_unflatten_override": "e9a2b1602b9a3e6254cb6064b56d7f0d55f39c457c4418cf46d20b3f4538e630",
            "_inverse": "98b9bc8233b96ad563c84a167fa78c72e15f3989489140080c3a6bba1d405425",
            "_recover_correlated": "dee4c34401cd6dc1f603b5df846707ffd4c77117b4813e6a49350639fbf09b1b",
            "apply_overrides": "3a795835423e3e2cccb0b479dda34943d9923d0e327855103c43bca0639692ca",
        },
    ),
    _CURRENT_IID_OVERRIDES_SOURCE: (
        "002abd69e703ae644934effb86f0361a156cbd3907b3f355073e3aa36e7a1d6a",
        {
            "CurrentIIDOverrides.schema": "5268ef054dfe7e188e30770a818bcf5f1f588f510a221b9cc43c689496b4a149",
            "split_current_iid_inputs": "ba792dc2752a050358f7e4584b6c63dd528b672161b1732308afa3e47a497b10",
            "resolve_current_iid_overrides": "95af76bfc333d969166e5b43204f9167aabd6479b6f2e9fee64350ba2a82e19e",
            "gather_current_iid_overrides": "06d48c07f64493db90fb3a5b7bb4e6419c9d3eaa369bd3eda27e6cfdb128eec6",
            "current_iid_override_prototype": "5d047c901f77247cfa83cadcdbb172d009c679ad1fdcdca8bcf03073a2b5b269",
        },
    ),
    "src/_lcm/current_iid.py": (
        "c47d3cb7069cc3509eb285120ae98e4a3b8331aae51a6b0174dadc988a036e89",
        {
            "CurrentIIDPlan.wrap": "87f93717c68e349b8935241ccac7c3699b29ea1ee436b5fdef2f66b1ef926b41",
            "CurrentIIDPlan.realise_nodes": "1eb7dcd6f40cf472d1e7805862cb27ab573ec58087bc01fd7c94b7f0fcfe2c81",
            "CurrentIIDPlan.realise_information_nodes": "71c62b9d5ef3b9811002a93f41154b5ae51422f53da1d96e58330321df454b3c",
            "law_parameters": "c3f04c4d73b54912d5c9e0001dc82ca01ac2c2fdab4fe1f50f6cbf81b15f5e5b",
            "law_informativeness": "68ea534c7eddb672ce30221baf7e41cf60f81fd34918e6b416e5f6f23d24a29a",
            "CurrentIIDDrawPlan.wrap": "b1337046922f5ddc72513d3c9df222b27b90e72183db8c224145660629fc4db2",
            "_CurrentIIDExpectation.__call__": "2b28b731bf028e0c2306e9cf3c2ed09966df501e1e9dd1a33fba4f740f9545d1",
            "_CurrentIIDDraw.__call__": "7ce39001b0ed20783c07d11cd154f8c0cbef19a2b36f7be1b6145a20830b8b0b",
            "_evaluate_node": "ac1440ffe2adb9a429bbd8106513dc2837b831da70c043cad710f48c023ec645",
            "CurrentIIDDrawPlan.realise": "8af0fc209a62437a203c1f316891b1c05ecef8a5a20e0b08fd633f9a6a17f40a",
            "_draw_base_value": "cff2aa1500defa96d27574326cb93f587f63f9ba7f189abfd7d91b16c388c6cb",
            "_law_inputs": "a0d02085d60b1b972d540fa85cc62972971c61fdb8968c2ce19bd26d6b0f31bb",
        },
    ),
    "src/_lcm/simulation/current_iid.py": (
        "2b696eb0d8d56a398faa5920fd8c37c3abb49162383e227769a1fb14e602f913",
        {
            "prepare_current_iid_keys": "d4f30dc7a700f3e71f0c15842b6b507c2b6f7b4be798e9dbb5b9589b815a6609"
        },
    ),
    S03_EULER_SOURCE: (
        "4e5a7f4e7e8dd4078985cb75d25037ca0ba4b3c8c48bd321cfe53a90cf626963",
        {
            "invert_euler": "cb99ca28796152eba5f2d2196332b3ff56d5f1f2f2a8fde8febdc83240813712",
        },
    ),
    S03_DECLARED_LAW_SOURCE: (
        "ec66ef68e6e5bc13d0c9c7e2cb7538d6f1fc0901d2e87abd4d7e872d15d61098",
        {
            "build_declared_liquid_law": "d6de4bda808c21f67ec82b62f07b42ca04b0a4392fad525a37dce43ed9f7660c",
            "_DeclaredLiquidLaw.__call__": "f62fb6db18700ab0f71a30b6ea289e66f1d67e615f7689462eb5f657f828912e",
            "_landing_point": "b185be84127ee78084c86e1f6143d3bddba779d79ecd71d1fea92a7400b0f4a9",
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
        "83e1776348bac1c53c8658a1146dec552640227c6d371c3b5412ac24a57a2f31",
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
        "e68a7e3d198c97354155db9da3c2f8a44af74453fa7313454fa7190f3137dcde",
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
            "_PreferencesBuilder.__call__": "7879b064534b7b89aca39b1cb5f0d4851c0a6297f3b741813547e6f41ad4de57",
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
        "d7d7ece61c30be37856c0211cb1066b1095efc81adb1bff9821e0e13091eaaaf",
        {
            "SolutionKernels.__post_init__": "e396aa4e5c8e10489010558b8c4bf33f9f2e45aa54544d6e2e89fa37d084fd12",
        },
    ),
    "src/_lcm/zero_safe.py": (
        "3cdeeb3a0b4240878e316fe0f68c378ea0377e9343a5fe6547f29318a572952b",
        {
            "zero_safe_weighted_term": "b195978b41d90822e8d123deb89d072aefa0ae2f25f20ef080faaa0a02472768",
        },
    ),
    AGE_BOUND_NORMALIZATION_SOURCE: (
        "b8190ed1c594a5f329c874c97429b181c28fe7abf2619174f1758cbad38f0525",
        {
            "_representative_regime": "12c878d85325fd6b5806ddec74a307ea14054677a79ebdf00026fab125a0bf6e",
            "_regime_has_markers": "b67132f829d8d615a5f37f24f637d0ca8a1373fb359ae475b09ad8b47f495cc9",
            "_collect_function_markers": "d3b5cae8a991a3e9f10aea01bc3900889fe460dee97e1f587193745dd083f380",
            "_restore_representative_floor_source": "077e515099959d6077594286b87c07095c0cdc4b9913f37a47b583fce4b93dd0",
        },
    ),
    DYNAMIC_BOUND_SOURCE: (
        "c3c0b44cbf2648d8850715bb8d00c9391d3c6097844e604744ece8a9d112be6b",
        {
            "ScalarFloor.__post_init__": "96a282fca105c66d73f0eb7be966b801915fe10ffa2cb252f05aa5112717a8b8",
            "ScalarFloor.__call__": "2cfcd2455b186f8b359699ae92c4166041d331c73ae2a208c155b3cc5141e4ad",
            "_ScalarFloorFactory.__call__": "ab1e15e27eaee55590863f12fae4f03c37be1ce4dd6ad2acaa7e586c27a0c904",
            "get_floor_node": "122754039740232aafaea9cea92e710d4ea4f2493324d4c294757ddd4ebc6cf8",
            "get_floor_source": "dae108673b302265cd2f43bf9b92bddc9ce8316f79e170486ae186e1e89c092d",
            "_bound_surface": "64250b7a03dbc5c649502ef2020619822321b1d2d6e85f98e7e9277a5a780ee5",
            "validate_declared_bounds": "8abcac6970c26305284558adcc0956cd46d87a65d09b54ca8af578add3280e3f",
            "_resolved_rhs_contract": "c3a4400eab94c6c8d3ea7f7fd799f4e1d91ccc6aa3fe690f5fb92c34a4d8a4e4",
            "_walk_rhs": "c356d7602c4519f00cd88bdb71fdacd8020a2fa714ad15a8d63ff26693a3315e",
            "_validate_scalar_trace": "eb843ac20c18f1a5fd8bde294f29212572d59cb8a17d62cefd81479bcc9fa7c1",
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
        "854745295eabc4488b5dd059ebe7d31c8193ee051ff80b78ec5ccad604a60a58",
        {
            "_as_condition": "6cc274416faa629bb26103a3908e8e51e7288e6653482de2879f70b0fcb5b76b",
        },
    ),
    USER_REGIME_BOUND_SOURCE: (
        "f8c8ee5468194a7b5015235f44d3ff554c79aea79f95474dddcea923e6f643cc",
        {
            "Regime.decomposed_functions": "3195f11eceffc39557f097351cd86701b4728bfceb3beae4efb7c451ce7529b2",
            "Regime.decomposed_constraints": "85f9bbdf66930bd69ec2a839c04f78f1440f53869d1e8d7607ea8f240e23beb9",
            "Regime.get_all_functions": "cb724360f877242629f39e57a331f30e0c54beba3562e9c2bd64e2d3508447f3",
            "Regime._restore_floor_sources": "324f110b758cdcfa8e4237b148638b5862c9a6f5266ecf970d0b91222c13f782",
            "decompose_constraints": "45cd21294319a2b89519a0267b2e09052ed579a97367a9488bb70d5aaf4f7c32",
            "Regime.with_engine_functions": "225e52268a1e6d3bfea4012e6a4b4604f1ab7021f37ebb4f423f08ad8bd55b9f",
        },
    ),
    LIQUID_BOUND_DECLARATION_SOURCE: (
        "9b48dcbd51f3ef8c070559dd2493d7e3f0fd9f2c49a03d3c8ab89b4d32a790a4",
        {
            "post_decision_lower_bound": "d5e9d2abe489fa945b8f96eda964696749285aa564de2fb09188699bcffd954a",
        },
    ),
    FEASIBILITY_SOURCE: (
        "c72fb47bc4259800abb3c151db2cae5f7c3e1b90629f5c7635d5bc1950c11d7c",
        {
            "add_feasibility_counts": "7bc017ccdf60cb94bafc4c242ddcc419aa2f574d543344780070039e41803518",
            "_fail_if_feasibility_count_exceeds_capacity": "c8d23bcb6bdf4ce6fe05fbc48b5dc27c3c8a99595065b7d6de6d6fc9f384b26a",
            "get_feasibility_count_dtype": "0de30b8be631aec659c4a74edeb45f5f5c7665f58d1e198d1a1adcfa16e55c2f",
            "CountedGridSearch.__call__": "40f0caf2b9c2b7d7006fd74c0920fed0984aed45934294ab02936e8811137827",
            "FeasibilityKernelOutput.__post_init__": "093dd630f72a209b8e73ce540acdf77d1d4e805eb09b320ff3fbe0f83bb4de4d",
            "_flatten_bound_status": "68caee0c590e90c6f5d34880286811f98fe7770b73d39e27feba49023f18ab77",
            "_flatten_bound_status_with_keys": "b1c81370223973b564e7743161977d5ba789105f0529ec449054612e17d1f141",
            "_unflatten_bound_status": "63c646528b73114f64cac550f0bb8170714b2dfb72f6ca202791b021a0822f67",
            "reduce_bound_input_status": "f004199b4c77a36a7b7db6392383e2d58c8af9e447b3cf708d55ab8d5ecd2188",
            "summarize_bound_inputs": "a75cfa6d0c180312cde07584c2d2b684072316578026e37ee69efdf79500bf28",
            "shift_savings_grid": "9366325ffbb4d4db7dc585eb8eb8b56703479466e69edd8198e3f178edc7cb9c",
            "merge_bound_input_status": "9dc530992abad82494cfeea7b3ca7153ffa79c12220cffd50df1a4a7218b4de0",
            "validate_runtime_bound_status": "4c0e9d5f4fd6ec96c84db8e1b3bc4a06365a46a518e6ea3a2244fa3923f8a774",
            "consume_runtime_bound_outputs": "18311142a5779412aa55b3cbb8e451338051c8335f7edafabe8e729c11a1f64c",
            "_flatten_bounded_result": "e181906d1281e3ee2687a8d426f8cd999b12a1c89a8ec441fb3898842dd6a36b",
            "_flatten_bounded_result_with_keys": "3bc2c968d29c30b1eee6943cf2cf56e9035041c32f9aef755a503630804ace90",
            "_unflatten_bounded_result": "91086d3da01ca210ef84194af1324a8127f2ebd56fe0fa232541abc0f3782304",
            "BoundInputStatus.__reduce__": "a1022fb4d73d1d64ec49839fa077fdd027c1a23fb3a2abc4411df51c1179985f",
            "QueryInputStatus.__reduce__": "e0f8bbf59324a76371f3f461c1b1b2e4c7f9ee260b22a06f6d757d65321c7f88",
            "_flatten_query_input_status": "617df25d24056786960deebcca258542f149c9d4a3ec64ad2edfde8cdf2fb69b",
            "_flatten_query_input_status_with_keys": "4857518a88bae2d21226edfd818f724286fc38c768ca48405b1dab4eeae5ec05",
            "_unflatten_query_input_status": "967fc6dc4a9903133bf02ef2bc4f481d8c7d1281cb381a710972670d8de2d74e",
            "reduce_query_input_status": "b88d85e9def5bbe929def9d0313d8b4aac65aa7672b4560efe77cbde36b6a306",
            "merge_query_input_status": "f36484ba89d26dce1913770eeb3d9d81a7d579a0078d7e004e81d63e63edf199",
            "validate_query_input_status": "6cd05ba4b5993c08c8e8105821ec63520a3979170d6b35fb530ee1f17556aee8",
            "ContinuationReadCounts.__reduce__": "67aa2a51f8b0a4aab3d27a8ac500a72d2ee564cf7f568d975e2801149b13c8a5",
            "_flatten_continuation_read_counts": "fbcd75dd83bc0315554e15171f9efbdd61aaa6a9056e11c456d9f060a8994753",
            "_flatten_continuation_read_counts_with_keys": "235607b895b0ca71004a2593defe8c622651dddbc7752dc05f680d04366abd94",
            "_unflatten_continuation_read_counts": "d8ab2fbddebe11cd623ba288e31f4df7743413fd4523ab0f57500d89adaf6686",
            "count_current_feasibility": "92941e221abc63dd6bb1d5184d4cc116d0daa4cabe6558d9f391abae53e6763b",
            "merge_continuation_read_counts": "d2e76d43250311dc8f3e685eb9f114cdd1b4c41e70f75dc4814a148bf441a25d",
            "reduce_continuation_read_counts": "b98230c5b88b924155051e48482dffab55da2baf0df0a5d2e466d27d04c10ad1",
        },
    ),
    PANDAS_UTILS_SOURCE: (
        "682845239fcc642634b2894911e9edfade72d88250f389c9ab71a3808e049dc3",
        {
            "initial_conditions_from_dataframe": "5912ab67dd7b48b5181072ef09e7e774390cb0e579e356f1eaa887c63cc7e165",
            "_role_codes_from_labels": "252e26d1c26f54bdcb0d86dcfeb4f248f32c189216472f38a82a5f677f6a93a0",
            "_write_pandas_array": "46cce9bf117f45d4100565ae0259d1ce7f0a2911eb7fa276f5e1809209b81ff0",
            "convert_series_in_params": "0cf6f8842a6947fa55769262f850e53e0a787ba9c65d14bd904335d814f525a0",
            "_convert_param_value": "23ba57ea5ddbfd2de8ff37b827f9e0d3228d1b07a7573464458974779ffa91fd",
            "array_from_series": "37035d0451308ca27ad2091f028fd3e8064dc9c6263dc88d0581a624e8f8e968",
            "_scatter_series": "4fa2e1399979e0b3e705bbe1307fec172ed026f0d1c8e887aa517c994a49bdf3",
        },
    ),
    LCM_TYPING_SOURCE: (
        "277b29823dcef97ee7bc2faca92d22e051ceffb67ad2b53008fef08dd308e80d",
        {
            "CanonicalArrayWriter.__call__": "ab4060b11291a3531a1f286123881ab93d931dcb62c5c5f61948efee21298059",
        },
    ),
    DTYPES_SOURCE: (
        "297ed4ebbf78d33c9e1bdbd44caf047fbcfb2b3fb8221ee7d89d3ceb71749b86",
        {
            "canonical_float_dtype": "080e8d16ca87a4a6d651cf4a05dd1553007fa00c07f678d6914b534643024890",
            "safe_to_int_dtype": "1b64f2c7b4b3a0a57241849573ef53316890fcc55a024f2ed47ddd9a0e323d36",
            "safe_to_float_dtype": "f001c12e4d9dae92670fb3fcfdecab2be859a4d2dea45b893510e8c629ef5ad8",
        },
    ),
    PARAMS_PROCESSING_SOURCE: (
        "2027c6eed1877f6ca4f1307f8404beec21f981f9b4c3e39087b250fad349b220",
        {
            "cast_params_to_canonical_dtypes": "ae26193ff45c8957070399e07ee9673ff61b25d265a582a71997755e75e6e49f",
            "_cast_shared": "c3fc08c168229d0bb1b4c4ac737aa51787cbb7fc5ead11162945aae6b43f0ddf",
            "_cast_leaves_to_canonical_dtype": "b63704245e6f984e16fa7e9e7875e66f892aa417434e3d15b06632311a79261c",
        },
    ),
    SIMULATION_ENTRY_ALLOCATIONS_SOURCE: (
        "7573552223f609169a66f98cfcb07e40da21de48ebdc97034292389fe5bbeb59",
        {
            "SimulationEntryAllocations.snapshot": "b46816c0dad5aeec902fa79fd889ad5360ac2bb431d94574cc1342ae0ae54eee",
            "SimulationEntryAllocations.solve_input_roots": "468fab2a04b133206c6bd4534ff122dd127e7c338b843c7f5eeefc9223dd5009",
            "SimulationEntryAllocations.__call__": "d73375e11e636539d92d3062d1d9937354a0b4919e53d9825323870ac625cc6c",
            "SimulationEntryAllocations.publish": "e972ae7c75d5ab7bd8cf1bda719a3b7d3beeb0b5638cf69fc1417e5ceb4ed4b6",
            "SimulationEntryAllocations.pad": "472d0fba5cd21fde63d84d9b61a63e9303c484b3bfb431f5f6f834891948aaae",
            "SimulationEntryAllocations.update_solution": "d7e920deb5c9cddadc6a1709ec543dae87232e41d76c527d0d3ce6557e4258d4",
            "SimulationEntryAllocations.close": "3e5a5829517f745af74f7a7057a363b5e02cc0b63cd3afb4d26daa283c242799",
            "_pad_initial_leaf": "79b541bbf4496d758ebd10e77ba950627c8d33fd32238d0621c259c448fab953",
            "SimulationEntryAllocations.place_solve_parameters": "9a0d1052342ae4abdec701e4e920debb10b4977f75bf044db4d76e1c7a209917",
            "SimulationEntryAllocations.copy_solution_leaf": "6c7cd4cd47b8260f221695b7c7aa5200235eb00bb59a0ce3666c47e3d48dc5c4",
            "SimulationEntryAllocations.release_foreign_copies": "aac7f602ebe60f75a9ed112a1162650917d9840a17ea298e5bcb55aefee838e0",
            "SimulationEntryAllocations.__post_init__": "c863071318e2785bb04ac9204c2a76242beca65ff4a1e55d5c6e4fa56a1b12f4",
            "_EntryFootprint.__call__": "dbb24cdbd1cd7aa6ca6b68fbf6934d81c78d61f33af13b6987630c602f2ade74",
        },
    ),
    INITIAL_CONDITIONS_SOURCE: (
        "c79f2b89f09e657b91304d137b7557f8da506494e48c9c05f2ae4e834f43a0ed",
        {
            "validate_simulation_inputs": "c097c8926ba8fc8240d114d37079a39ee8f579f603b61431bd19671e7953c76b",
            "_preflight_memory": "458cba88d7ed903aa7e9ebbcc482c4166d0c5a95db8f41e97837dccc6d663bdd",
            "_discrete_initial_specs": "aea448bf96da5ff49c2a4fd17016dd7bfec99f0e2529f31c220d68ca84a68396",
            "_pack_initial_summary": "f8c31776b151609206516681163c36583332850b54ef3262aed4ae05fd9567bb",
            "_read_initial_cohorts": "40d0dee36106729f9d57b729c49937f3177a2e9e486231123f90e086f7fcb9b8",
            "validate_initial_conditions": "b64f6eedfd9791f14ed417c3c7c8e4bfbaa417adebc358e5432262b817072b20",
            "_collect_feasibility_errors": "4fe6fa4cc066fc6d38d1428a03a7320f74b57554bd132dfdb3605de90f06ae30",
            "_regime_views_by_start_pool": "67af5113f2230bf2ec02159e659d2345a506c62fee573b192ab217a6aeb484f7",
            "_constraints_read_age_specialized_functions": "a1f7dc7bfd9c27a3dd5ecf3efa3a174a3df620beda477c1a02ccf045b8f23668",
            "_check_regime_feasibility": "96217ada264aa61bb416a9a1794029ed7d626fb15c7f8741b6c59caa26b77e8c",
            "_regime_feasibility_mask": "95d7a71f7c8f8f7e44ba73840373b39ec44cc6966d628850fe2f0405d34dda65",
            "_run_profiled_feasibility": "53876fa547d40fed59bd7a8ec1b0d7b97b99eef1e047362e6a66aae9fe28640c",
            "_batched_feasibility_check": "5ee7e477e1a95e48e854ab3b7e0e570fbf9394653a50b1e7c3ce6525fe396bca",
            "_evaluate_constant_feasibility": "9881ac5ce2bdb4bbf62978efc6eec0483cbd4b4b893b91039ef5dd49a6a4c8df",
            "_admits_any_action": "8bb82a758c077277d680c5c0befcc7fef3721b0a33c2d3a9a7f7208a77c838af",
            "_per_constraint_feasibility": "0fcf09e52aa32b24adf61a2a6180b830f208b53e431d8cd5febe28a7a6ef895b",
            "_initial_physical_joint_states": "2d8b2d713d7690c7891124018467b93bd8845c6b38178680a015c064e76f8590",
            "_replace_joint_coordinates": "343c5c357b9836ab926f7020561769c2223f228802f0bdb3d90494f65948e669",
            "_format_infeasibility_message": "7791ea5554626d63f31cdae94c47266d4bdf013d03f6c1e53561d81e39431659",
            "_gather_feasibility_inputs": "827d713b0d46d60ceb3f4a4a2806fa4d235b503795869520b52f32dd90a8d967",
            "_agent_feasibility_flag": "2f1a77d269fcda11790b55ed176c92747a883548e789f8f77abf806a20364582",
            "_constant_feasibility_flag": "01ebb7f6a04682121c33974ea7cbeef1288d3889904b3b2c2dda1fe1ab8d6f31",
            "canonicalize_initial_conditions": "7b381574de66508359be8056a1ebcfc92541aa85212ccbfc2f9b7174152627bb",
            "_CarrierWriter.__call__": "dcadfb52268618df3317a037ece2673c938221a8a7eab9e2540c398db322b526",
            "_build_admitted_initial_states": "707373dacf9973fd98b3afbaf78d5c85dbd29e11ea39e92e9bc34ff232bf27d1",
            "_cast_carrier": "32c3b77f6018ea7367f1154bb307bcdfc5ef03dc0a8554a9e86cb1c0c3c31a8d",
            "_fill_carrier": "a73e576c161908dd4d852abed155fc04fa57f9597fe3c8eb5810ea86e705515a",
            "_initial_own_member": "83d8ed6c2e7aa72935e21054352b10d4fd97f907b2d432e7aca62b31c7323b7d",
            "build_initial_states": "b65f2485f17f03428301dd6c441ea6d488387c12bc847be893a0e420be4fb606",
            "trim_pad_from_raw_results": "5efd1bec6fbe8752895333e9611d13369ced168084081141b381d4f994a1347a",
            "_build_flat_action_grid": "01916de09b94cc22de53d4214dc12ae450d43a2a184999e897828a3d75bedd8e",
            "_is_any_action_feasible": "60ca73095f0da2c82d3eb4690bc578b8f04a8bfb5650b3ffc195287d766d140d",
            "_is_feasible_without_actions": "076d742caa63648ee93170954caa95c70ba89c46e5752f5c03c09dc35b2fbdac",
            "_validate_initial_bound_status": "a3f53dc1912e74c525f49860d544142c2bf4a1c7bd0440cddab2a3b25e539a27",
        },
    ),
    SIMULATION_TASTE_STREAM_SOURCE: (
        "40cb337e0567063f4be3eaf06b88c38b06c749d0b75d081291a149624a0ba654",
        {
            "create_taste_shock_key": "c453d7da6a3ff137891dec27a896dd974b6c65a3060f755c6c34da0cf7d32472",
            "prepare_decision_taste_keys": "e623deeb23a7c3e3bbfd59e30f44240942bee811c3f28c32c8e6bbeb6888d66e",
            "generate_taste_shock_keys": "efb83dd4348d8d1d81f92ef3072088bade51968d4895e6b83233334bcfffbd32",
            "build_taste_stream_addresses": "20fa8e7c9f6dece6848297380429d5b71ea3331158214a255fd1ad1187163291",
            "draw_taste_shock_keys": "49fa5d2b21f59c7a1299e366ec05958aab76a0235c8f03cd596f82169a60ff70",
        },
    ),
    COMPILER_INPUTS_SOURCE: (
        "549b9016d08af14eaa9eb4f540e95d92b18ad06740dc32a758cdbff6f6903f7b",
        {
            "compiler_input_paths": "aa78088d55346696b3c7e945534af4950efcc19ca996231fb122449f329d77ce",
            "_is_none": "eefd2d5c4c6cbcc7e29eb636c24e1c39d566e4029ee7f446ab7885c189b3da4e",
        },
    ),
    SIMULATION_MEMBERSHIP_SOURCE: (
        "7e2dad616afa30592ab836193bbe83ab88ede5ed7be4feae1626699c845184ab",
        {
            "initialize_agent_membership": "9f07abcd837a2995cbb7078e3c0a6648e4d731e1da233524e3e39f0cb40ac41f",
            "activate_agent_membership": "1c2308897f0c1b10ea408ed77b07c831e2212c8b7cfb9fac37e0561669759706",
            "_empty_agent_membership": "71b543b782e86fec8673a510c3a0030ac99eb7461b12ae26e3c8e615179a8ca6",
            "_activate_agent_membership": "8f09f339f1f7813e5c28fc5fde224c9fa0a71df3fd9b73cd25f7d26fee4b9d76",
        },
    ),
    FOOTPRINT_SOURCE: (
        "cb9119d809c9ee10cae9eebbd04b97962de7f49a0481c0d4244608a728cb091e",
        {
            "ArtifactFootprint.__post_init__": "4b9ba399d5a4f844af064c5307df1032f8da93679d806fabbc5912a3b4ef7caa",
            "ScheduledUnit.__post_init__": "eceb9d31cf4d48367075d8b56762a2e233378b82e30fe3438b7d9e6b419ad593",
            "ResidentInventory.resident_bytes": "a1c8bd160fe5e928a12e1cbebcca3f367162c1c388398064f75967d36ee62007",
            "concrete_device_bytes": "d11d930b52b5f85fa38f93ddafa71d915a98abd7ab99c500c2807aa97a470b25",
            "plan_resident_inventory": "f434e21805a514948b12572e273de15db773678db7ab215d38c9ddeb28ae87b2",
            "per_device_footprint": "8e5f7036fcaacf9e9ae883667e2ab5d4cdd63a7b52a270e796a8a1157e104514",
            "layout_footprint": "0a48fa6d962520dde79ac957a1ff72f5de1d016687fbe6a51dabcae8fe3f07cf",
            "sharding_device_ids": "ec1cfac9b0e6ee37149cc42bdb294ce6973327e31e693ce0b68537eef6f15cdd",
            "_walk_wave": "2bea51d20edabc036b569bb79bc1480ba107a444a8238010213fceff948d4712",
            "_walk_period_folds": "72ddb457274dc05770fc09e8b3da983263bc4b41fa73677da1269d33c3ac479d",
            "_register_outputs": "cade61b44cd20b5b34a303e6ac4335ed210aa3d52e264aada34463223231a838",
            "_resident_inventory": "c3560ddef9f20c2206e189360b0115619e6defbcd1578a4d1ea576fb07529494",
            "_device_bytes": "815943123d73acb71a9412beb483b906caf6078dead86461aa5eaeee6f844828",
            "_group_bytes": "bc361014365232445c5287cfa7f13042fbc5b4563f847664f9ed697bb47a13c9",
            "_group_is_present": "88ed36e5774aa14b60ffb4b6492a8199e764a34678ac6b7ff367d81cb80da4d2",
            "_group_is_consumed": "e2422e3bd2d1a48a67cf276209f44819e20ce057bd1f1ee3c02358a05bf3b939",
            "_release_after_dispatch": "f9cf244c44e9e66145f636392e9d84551c26b7ba8846f32dad38ea929d755974",
            "_fail_if_footprint_is_unplanned": "773bdc98e35f1d4b40103598b3ddf3bcb77d7d94480a0fdb4269cf3425b04539",
            "_fail_if_period_disagrees": "4ecdcf4efd72cfe08a701326a2a3b192406ef7ec11e7f514b20d839df33acb26",
            "_fail_if_negative": "352ac5e52e96ee480cfd4a95911715bd25d6d5d9a2e8e794e3f689db8da1adc2",
            "_fail_if_not_a_device_set": "c99a84587b6c9c20504cf54a8c324e2004af7fa38247ba39d49cc9bb5b359967",
        },
    ),
    SIMULATION_OPERANDS_SOURCE: (
        "a8d0788ffc0e1bb477e044d57450afb28b945b901b55795094e9456c5b7a8552",
        {
            "AgentArgumentNames.agent_arg_names": "3ba5b2dcaec62dbfd3c84d55e34d5eceac739cccc20a0c1a5409dae565909018",
            "place_simulation_arguments": "bd7d70af5f312b5a5c758801c6d60fae9334fe69cc284129f7a7a971727d1312",
            "_require_operand_headroom": "71722abf2467f963cdff1697f7c491f409f37888f5b1ec60b52b0bec2c29ad44",
            "_required_operand_bytes": "557ba5dfd800a9904a360979de74ec9c7eafe1e62ab53211d72c01eda2bfa546",
            "_operand_leaves": "5b821aeef3ef9046650aa3d9b717d7f4af6027076368f9d671c80c6ce4b3b035",
            "_paths_below": "7bc1440cda542a6a44649090e8a9f7aa478ff5a5fcec6d6310183af6904feb81",
            "_place_operand_tree": "2b1613163fcb691e446427376bfd2c0111f2c11c9ca3a845ab948fd45e0d686e",
            "_place_operand_leaf": "fdd5fc6f5a9c23259e115f015b1bd94769445d7033bd5d26d0459fca42fc51f9",
            "agent_operand_sharding": "652b534ccc570b96d547e0854268ab5bf2dab0c90f0da501259d074e44298b61",
        },
    ),
    SIMULATION_UNIT_SOURCE: (
        "9173883ccb213da6d6b280a666d1ffe83b1e44457b86745dde66b9f751cf1f6f",
        {
            "SimulationUnitExecutor._live": "1cfedd528c97343c3b4fdac98a084ce406d6ac56b87ae6919b0794f7484139f5",
            "SimulationUnitExecutor.dispatch": "d5dc574075c225576d5bb87c7402efb5517845aae2933c3bff83b635f7ac367b",
            "SimulationUnitExecutor.close": "b569e026d4276bcfec58cd8b9b3ec6cf5fb708f5b561bbc72a6ff66e5b842e17",
        },
    ),
    SIMULATION_HOST_SOURCE: (
        "58c0d3b6206b7d81fb516993895fa5c5d6388cac84cba66afb655ac3c3013866",
        {
            "ProfiledSimulationOperations.dispatch": "d6770ac07aae70e3988ed0733bf37542cf9d3fb7ee13a88761c2a14e42d7a03b",
            "ProfiledSimulationOperations.compile_candidate": "bbaf9c53d021eb9e897fb8e6e2ea81b30606c333093ea6738a842b0b3aa1bf30",
            "ProfiledSimulationOperations.lower_abstract": "4351ca34eeebab0e5a4aa36ac9e3648d0ca10d66e9a37fc7befc4fc5ffb11e0f",
            "ProfiledSimulationOperations._publish": "0bb9168c2830a0ab6ba02c095b3407f90c40c1ebee595759b96ad6ae0954fd09",
            "_abstract_operation": "fa764d58457c3b870323d98fef9cdc5cbe7ec4119f7b19786d480af68dafe6fc",
            "_lower_operation": "2836ceb4596ac54ae4d55e62f983d613997a6a5a207984f62a5c356742fef657",
            "_OperationCompiler.__call__": "34bcf3160845b7d39a9ee6eb02749c48e06c3231a2946016193963eab0efbb36",
            "_abstract_operand": "a4290311be6ca87e12187372db5634d89e973c8ef5c6e691a777a447ac864f8d",
            "_static_identity": "78b6694d25308c8aeb1c7ebc206d1b3cf1db6f8f86fc9f825dabefebe47ac5a4",
            "_operation_memory": "bc6ab12980365b3284e7bba44947612830e7d39547959c6d758381263a86e8a7",
            "_ProfiledOperation.peak_bytes": "de480d80f13fc3e60ed9b12ef347abf5766a37f92164243e78b1efce2ba3a4f3",
            "_ProfiledOperation.reservation_bytes": "8b237597116a97954350e760d49d62c923975c557ca3a8518a0c79c648fa21c5",
            "ProfiledSimulationOperations.prepare_abstract": "12da0ac2d3ba3bce448a7e2b58b4ca70d572e894f1c578aafa21eac2ce79f06f",
            "_abstract_operation_tree": "4a4d97627c3c42903d822edc4261ba006650d2962eb7bbe963849ad5d3d67609",
            "_operation_key": "e8944c16b9953d1256d455965a2cd94ef0b66b3400cd454b68940f25b1f86650",
            "_validated_static_arguments": "a11e2453518e842b84fc265238d9db3422f82e117e5492c180e0b2396f7b409d",
            "_validated_operation_function": "7a666c3aad4de9ee1505e0a69c79e5be56b23882074fd62f318a377f7ccb04c0",
            "ProfiledSimulationOperations.built": "06cd8531a4aa26c76ade83f5d7bbc9d93d29554a878eace7809ae892c9c97e4d",
            "_bound_identity": "c90b9ac7ad8a8965902eae29ae28cba329b14ac627654597f11fbbeacfbf70a1",
        },
    ),
    SIMULATION_MEMORY_SOURCE: (
        "13c0a8cc225418b403aaa653efa9bda55b76e7d4c57776d028963c9321a6ec4a",
        {
            "SimulationMemory.__setattr__": "db2abfd58e79b14f7b8f87d1f2bdd3ea1dc326e7cc774456cc6c12358f7fc564",
            "SimulationMemory._period_snapshot": "66a02ef081d178e1aeb4edf3ec89458048a98764a1f15f8b8396e61dd0684186",
            "SimulationMemory.snapshot": "3ffe019bf5100ecea7fe9adbb6af87e44b646e6560ea5ed730af0eea98801a32",
            "SimulationMemory.budget_snapshot": "5319da52bbbb23d0f8374a3b0c9bd2e72c6da3bc70c02af598f6e0d768fbbb81",
            "SimulationMemory.set_chunk_inputs": "74130c9ea13f1ddbb40d403ecd9c4a493111467262522c5faee52d7cf724e892",
            "SimulationMemory.publish": "045fae6157c2f910b54a422f7102f56ce10d423e4adfbcc8df605dd55783e0c1",
            "SimulationMemory.replace_outputs": "18a9e9587494b82296501c5c9df0a1bd3e14fdb3455b04e76e4f630f927e70ab",
            "SimulationMemory.set_derived": "edaae06e107d5b83a7fcf359e559611fcdbf2ef6b5445aa4783aab3202280b15",
            "SimulationMemory.hold": "5bf1b0f432baab67ceb03f670036ae92224d2e59474cffab4f268155a105261c",
            "SimulationMemory.before_transfer": "19956c2da499434e3a26ec0b23c5c48f287fdfd44ecc845e9a70375c5a8d3be6",
            "SimulationMemory.check_resident": "397212821d834c89d5028fb78927cac38fed9e5476015f84dcc1d821fa4d8322",
            "SimulationMemory.run": "15f71afdfef01ab6b41cb5a970ae454aff3d8ea4d1156dee03ed7938d40f7285",
            "SimulationMemory.close_unit": "dc920c2481c735db7aa840708964679aa5ff5cf3a586180a2019cdb9cf730dca",
            "run_simulation_operation": "ceb48e3ef48e1be8a91bedc5ac115969376a9524c1428a5a9584b6a372ba5f75",
            "run_simulation_producer": "ab89d7bff2d0c5bcf36ffd4f91e8b200d1c15a8dd00179f5c5fcdc0851dbd0ad",
            "SimulationMemory.__post_init__": "6df68920c20a7f7d566457e85a17b6b8233d4da1ddcea3fc27f00e42ae54fec6",
        },
    ),
    SIMULATION_PERIOD_INPUTS_SOURCE: (
        "b6325efe9dcf992e14108584fbf38a06cfcc56b5c215a21ddafc8dbc25e9989c",
        {
            "decision_reads": "5280f7f3d11be08dc311ba587bbb66bcbf959285facd35516abdb832eccafb7d",
            "unit_value_reads": "130f66a7a1c52fc2c6f1d03adea9d94cb3cf962102b8b72d3eb96008ab66de23",
            "gate_reads": "0def13c36e0ca2a18b890a621aa03c2f3e315600d2bbd41232ba60c1cee23ab5",
            "acquire_gate_inputs": "7e22980a535e66da26d05066dc3c33fc2ec2ae03bdd3568e2986339a379f7a84",
            "acquire_decision_inputs": "72f50c5bc6b868d7a29aa6db57ff1078ce5d616709bc9fd4a50310728131777d",
        },
    ),
    SIMULATION_REPLAY_INPUTS_SOURCE: (
        "99cdcb7503a789c86ddd1692402702e364909fbf869a373f60ef6523d2697457",
        {
            "replay_payload_reads": "f828fbe0b41bc9e4dfe963f91c30bae8e923b02be0b0ed3db93904c3232629e3",
            "place_replay_payload": "481809f55437b01afa79b5d23b07064fbc284a92e6718a416485f8f09c145254",
            "_payload_read": "4b6d77c872396712ef2db4661862b17dc82c5078b6390a2544a0658573555a5b",
            "_consumer_step": "edd169987cc8676daaed65975a4be13a9323a2fbd55412c5230a5a05e1e898d8",
            "PreparedReplayReader.reads": "a0083fa1b1b0c075992c98fb1b69b05a653df9be50057c955926eda19aa70aa8",
            "PreparedReplayReader.build": "224d6f8609c105bb68affb9a477cceed9073753c664a799852993757303b748b",
        },
    ),
    SIMULATION_VALUE_READS_SOURCE: (
        "bf50c3fb5757e5e7b6c3843c6b58233859c81238adb22b4ad1933a41ba7bd78f",
        {
            "BeforeValueTransfer.__call__": "1f32ea39f69c0f18d0168fa2a5143d2056ec58ebfef9a919fc17a82932dae09e",
            "PeriodSimulationReads.__init__": "af47ebb5ac89876d69e23e18dd050c27d2ec3eef0d49e3c5c9b76a030402808a",
            "PeriodSimulationReads.read": "6e114322d5f617389af266eaadb7c6396dcaa935e388ff870b11d80f3e1adda0",
            "PeriodSimulationReads.commit": "79d21a1ab19436748b924caca99c7dd6beecf14d674fb4d6441061d485feb6db",
            "PeriodSimulationReads.live_values": "86031e16678b535f6aa2bee8568c75cda800e035b564ffb519cf2f042b71f17a",
            "PeriodSimulationReads.finish": "7aa1ec2085ff0c61e6c754d8f9096bc4d52952c5aa1e63edea5faacdd18573de",
            "PeriodSimulationReads._read_host": "94e59c5f0c74ae90c9fe9ce9ec64110b63ac05286f823ae384eb1e34bed8c38a",
            "PeriodSimulationReads._check_open_unit": "30e517c33edae158d31a953fc791bc3ccd903835a51cf29526424ed5fb59a52f",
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
        "538bc002afa3a257708d9c8d2f4488d13f68bb4aaed61ebef334a4e7ae9e0de3",
        {
            "prepare_simulation_chunk_inputs": "f8f432461b4066c979fb5101670448be1279fd651ac894ab6754eed8c6923c3c",
            "SimulationCallInputs.array_roots": "2fb281ae796a9da86f2eb6229b2669d0db8524bec619e99baad51249ef80b0f6",
            "prepare_simulation_call_inputs": "9051606311528352ec784267198760a28a482cb39e7b63564aea682b569488cc",
        },
    ),
    SIMULATION_ENTRY_INPUTS_SOURCE: (
        "64ebcd65eae738cfc2fc080c2c9fbdc5740e558c4bd058281504742df8db7482",
        {
            "SimulationEntryInputs.footprint": "726477367494561d01bdf893a66cefa46ec418e59d005a209ef3e714f2b36fd2",
            "capture_simulation_entry_inputs": "70249a906a928aba1a042efb04e83fb2ee0dd4937c77ce367fb96b02aeafc7f6",
            "_caller_arrays": "ba11e10604623d213750f62866e0724d3b6b621d7c243793a40142b83db035a8",
        },
    ),
    SIMULATION_RESIDENCY_SOURCE: (
        "74871e2918dcd6a9d40265679889165912d3de64fc9a8cb981ce9ba5905f3282",
        {
            "OwnerLedger.bind": "8dc9a16d612a30fbe30d3460f41d5ccfeec9d80f360ac90e247ed2a61e5b00c1",
            "OwnerLedger.measure": "ca6fc88795874ce8c25f3e5ad278cbedfa6473f80deb59981506ca33034bbee9",
            "OwnerLedger.release": "deb015f3687923b48ecc2a271a6ddcba5152b3434c2aa1fc05c03c3c20112cad",
            "OwnerLedger.release_prefix": "b1cd74aef64aa9dec9bf8097b2659ee2d417411b90fd501ca65257c3948ceb98",
            "OwnerLedger.clear": "5562cf22499385e986662e972d4e402e5a612630092b4abf0f1ba881744a7c94",
            "OwnerLedger.bump": "4060d97e3a2efbd8c2212f374d55a40e61855fb004f138869bc9babf875ceb4c",
            "OwnerLedger.union": "a5cee139c62bb73e59e57ab12ab15550674babc25eac68d68be43800bb589278",
            "OwnerLedger._extend": "318a2261281e8217b00ad6911d28959cd11fad779c9638565a4cee3616b6ce42",
            "OwnerLedger._invalidate": "ec792904b7c52f8d816c74ea6ca932280975aa49908da56551271ae9041f60f4",
            "DeviceBufferFootprint.__post_init__": "00658f4ff1699294cc721bb026f96749e72b006ff56a32ddd9652862f16b5d48",
            "measure_buffer_footprint": "df525890502e3b0928c25c429c776fed315d68886458a50ead365137f3632548",
            "union_buffer_footprints": "c30a0c7237ee62950fb7a117664e0a849658ae97443bdc6675b445982aa68df3",
            "resolve_budget_devices": "12b3e5527421aeb8327c73f1205c47c7939d6c0d706dcb695fcfc4b61106ca89",
            "resident_bytes_by_device": "7ed2dd69e142e7391cc7f996c6041c8f4655abd17b7b351099c0d883b1239206",
            "require_transfer_headroom": "5671defb526647210f6b38258789ee4f100197ea4d421ed7c4f2a357bf2a9337",
            "_merge_spans": "c9eaddbf8665435d091ac361ae6f42df2c3eb0a7b3297481b2d9ce4fc7e0ba39",
            "_uncovered_bytes": "6de5d5488b0e6360cf7b153f82e8ac106deaf4ba7ffac4263413d430df273d66",
        },
    ),
    SIMULATION_GATED_ROUTING_SOURCE: (
        "1723745735a1a8330dc0db587b9737259504f03f98b1366053f033745b35113f",
        {
            "simulation_gate_fold": "97135d8b5f7730cf22e333ddb092528e7c6ebf9b7ea64ef458cdcb038640d5f8",
            "simulation_gate_route": "3e6fed409d5e7a785fc743f735df10d75c33abef39765d7eb7c1e887e16b5fd0",
            "gated_route_candidates": "9cea838ae0051dd9274931f930f2ddd38d6e6bf1e9c4589f72d2fbec508e5544",
            "simulation_gate_route_delta": "8085840096e15d11c37c9dd379fc9d8bee342cf1469cade49865889818698cce",
            "commit_gated_route_delta": "7a2065852f23729cc5e02715d758049ec2a4968045718a27ca91e7931fe79ba7",
            "substitute_gated_edge_continuations": "a120874138b5d42b1b89a94b31f880ee5bbc7ec48a357e50bff7be8204e6c1b4",
            "route_gated_edges": "c9eebfdc49736da5ed019ed9213b33b23c72d6822083ed2385137519e75a2f1c",
            "_per_row_leg_outcomes": "f1c322a8d7732dea70d03f3b6daba29ae8875ac8cf8ea244a541a2478732c4fd",
            "bind_provenance_params": "9f555bf3fd3e59e5bd5c1d8fd5608794a0cb0438ea905ac129cf75146c7ac86b",
            "_call_vmapped_with_accepted_kwargs": "4c0c72d56020ae25c56f0f19d11fe48b27050e099f239bfae4f4c2bf586b6af6",
            "split_population_call_args": "700e16cd90e972b3bbeb1709cdbcb7c554055cbf5d99c1d45d715bbbaa264a3c",
            "_accepted_arg_names": "130e8323ab514c47cc3c6cabf52c79bea217f25a783f96363659626d16f4e9b0",
            "_role_code": "edeece97f52e46d3d61d32e7e322a09e976a56641c6df151307c2266d781d9b1",
            "population_call": "17b5e21ea8b0aabeac344f94f97ce3c2a8fb3f2636eb7be1d398e37459c57098",
            "_map_agent_tiles": "dd8fa579011bb022795033572746a30629ee449365e09bd3fcec559b275e9fb1",
            "_call_one_agent_with_shared": "ccc1b138193f49096038533a76615ad18a98fc97694df4d6c1598d5e86a41a4e",
            "_call_one_agent": "7463efacd4bfb2bd73cf0b5f20ce2801e90a28f4ef99054aaba0fd3f6948d182",
        },
    ),
    VALUE_TOPOLOGY_SOURCE: (
        "c880d13fa08026186565fe6d834e0ec7dacbeae6fa1204a9cb82497235750d8d",
        {
            "expected_V_rank": "7944916abf7c4b89b63a34d9aaac4fdf65c646c965e25aa97d1d515511903cb0",
            "placed_V_sharding": "bf2c28418678d833fae79f1120e88813990becc8a7546f3c026437f22ee71657",
            "_get_regime_V_shapes_and_shardings": "a50fb88f5e8096b8fc8bc2ab7edda5dc82ac3881cc19f2f4d7643c2ec00d99c3",
            "_build_V_arr_template": "3993fddabfb684c28fe8cd206cf9bfe4e15ba3405f4b2eb6770fdc066707a4a7",
        },
    ),
    RETAINED_BUFFERS_SOURCE: (
        "ea5d4708290d7fc545733ac45a5a8e3e7fca4ed6b4fb08aef63cdf166cf76021",
        {
            "retained_solution_buffers": "38aa5a971128c5a2a0f828321aa23b563e5573df4639eb4fa4bae8b612fc03bc",
            "_RetainedBuffers.collect": "e2cacf6bfd10ae9237f200d82a2de99d18898cf88f39006b86d93d65f3a1ddca",
            "_RetainedBuffers.collect_lazy": "7ee01135b6052549ad0527bd1d8d6821b0177ea3c76e2f3aa494af7dcb97847c",
            "_RetainedBuffers.collect_authority": "72b8fbdf74e134d0ed0b487c8fd337e07cc6019fb4786ab2576d0600d3bb1a8d",
            "_RetainedBuffers.collect_reader": "e7ab48468c5db7ee09c6bc1937035b8b39d2835dc4a8c45f5adf231fae26a95b",
            "_unsupported": "eb9f21d42e55b8138ab66c9dba327d786cc422aac6247d36abfbce598b01e9ec",
        },
    ),
    SCHEDULER_SOURCE: (
        "d0ee7c3462953ce1d56e32e2a64c7d87b7cbfa1bcda3c07b9d889d899597d956",
        {
            "buffer_identity": "7338bb39653eef7f6c2bd0dfd7b2195aeaf6da794fd43964a77cd2e9f7ea7ada",
            "shard_identities": "932b58805a90c3a98d0e4df548de4cf1b7425386148102d893a578b0dad44d70",
            "shares_a_buffer": "9bfd899d2e20123f7bb2254cacbacdc1a50dcda2ec3b9fecda1bf9018ba77039",
            "BufferRegistry.__init__": "3c3d61826ff9d2e5c6e82a11c9423f374cbaf03b17627fd502512979bd966107",
            "BufferRegistry.declare_not_produced": "d4ab74e0aa22c8921e5d862e11123ee007fdc029f0a5990627cac694e76ef817",
            "BufferRegistry.declare_passed_through": "6a8e2e477a1714baa2dc23fd5fcb637d1911089062e1e6c5603e120007de97da",
            "BufferRegistry.is_not_produced": "3fdca8e7a23edfe5d6100fe8374477a61992194d27bdf6414c28a4f5de710700",
            "BufferRegistry.register": "a88ae0a1651872f341f910020990c4e32ac457313b0f7d53800ec611bb7f7810",
            "BufferRegistry.artifacts_sharing": "c3ff2eaeb11b7fccf7daf2d7cacb153af62bf6e9c81c44150b530b1d7c62930d",
            "BufferRegistry.forget": "4ec0a1e2e59bc345b00e7a005bde8e8d2b2a63517d9d2db694b4c43faf1db71b",
            "BufferRegistry.forget_identity": "141dfd13aaa5db2a299ad52734fbbec50280f81f559fd83a6db9187be7625c4e",
            "BufferRegistry._prune_dead_declarations": "9a6d40025ee564ea2c58e9a20b7e54fdc29b882f6edc8caf888567a08efef48c",
            "release_closed_artifacts": "1c82f95f75c642bf8bd48e3a5c5a774c08c58cec3b888b34730529c34a4fa8f7",
            "_one_delete_per_shared_buffer": "915a34322bf8c51084e7ec7c7e01607620a181b8323a51f6515a30ef33587411",
            "plan_period_waves": "9273646c27e9dd6ee6679833944581fdfa40df7b1311b4f15f5f93bd76499bf8",
            "replace_leaf_by_identity": "d10a40b7dba49c156dbea2aaf6ce5be1ba5ef24eff7d06ec1ed3a68f0b4778dc",
            "PeriodTransferCache.__init__": "2a60fb910db3ceb9b868f33f51c3259eafc623200c4467e9a86936ed484ab1b0",
            "PeriodTransferCache.get": "12379ce7a614fa28024b40ef26797dea48fc275aa32af252ff6d6f2baebf2a9a",
            "PeriodTransferCache.put": "71cbf86aaa2067623ce177a352bb9d3150b599460fbd01c67e82f218b8adaae3",
            "PeriodTransferCache.commit_consumer": "5ae4f2264a85374ab5daef040261fd1aa4017312a62c16f95b07c4fe9a999b73",
            "PeriodTransferCache.__len__": "58c55fe0409949f26b668f871b3ccd78f2a9ed3ee064e3c5eeec4327b2aa0fc4",
            "_add_declaring_array": "28b7559a20d485c458bfd3b7f0b56ce9a0e263bca13c283333ce41f886e0b85a",
            "_keep_live_declaring_arrays": "976e0700e4cbcd3e104d8436d05005497d1f301a449a78e7b7e25a5bd80e712a",
        },
    ),
    LIVENESS_SOURCE: (
        "9289b926fcc4c0578d5e77050099b47fce7b899d504c8dffe69491bb5f9afdd4",
        {
            "PlannedInputLiveness.__init__": "462eada1dd1af1322fac3fcf985e67d906120c2b15137077111de39c9d4b6c3c",
            "PlannedInputLiveness.pending_dispatches": "7d2e572f5c3e8be7aa47bb00587714141ea993e3cc5a55d1dda9ba921129a434",
            "PlannedInputLiveness.remaining_counts": "af897480e667c1a5dd67d2312e1da0a6b4c8a7d3381f8fdbd177a935bc2e1fee",
            "PlannedInputLiveness.retained_artifacts": "234255ce9af291d86065582a577513ff81fae65ab5ab03918ed49a15744d4dd1",
            "PlannedInputLiveness.aliases": "8d7ef033da42b8f98902c54b64c8f52d9598151816c48c31ee8dfc1532b2795e",
            "PlannedInputLiveness.accesses_of": "05068e4fed4689cf0a411d77a7d179ea660d7a60c203d83b13d6d5e3c3792590",
            "PlannedInputLiveness.is_known": "d6bf2454062a3bad85dda76508af7dd23c5a2e9152d5e865251fff4ecf0670af",
            "PlannedInputLiveness.is_retained": "b52bcd14448d53b9d2a71654f0be84f1c547c951d877042a356dc09432c48199",
            "PlannedInputLiveness.is_pinned": "3bde30db9330bfa2bf69efc9bf8e3243806973e303864c73440996997655ff78",
            "PlannedInputLiveness.alias_group": "20bde709e8bfd48f64899c806d99b2430e1322fdacbc788b44033fb95d441212",
            "PlannedInputLiveness.is_release_eligible": "8eb229eb484bb090cdc26b50ef2943f8ab30ba7e050012c421aae459b090efd9",
            "PlannedInputLiveness.has_sole_remaining_consumer": "6a75571146dda8383d5c71f768588d1461e263986b72a6c77e5786f75cdcbd2c",
            "PlannedInputLiveness.commit_successful_dispatch": "992337aab983c0973a9f7bad13b2024e47e28499b70a6a6654d9b19f5965e77e",
            "PlannedInputLiveness.assert_solve_complete": "30419cfe18f14e6b27e6f31211c0fe6cb0f04b1d5a366677c9e50cad37abf1be",
            "PlannedInputLiveness._require_known": "30a0d8498dc9a317aff68d2473011c361d2c2347b85688df39f1bcaeb5fb8b75",
            "_snapshot_unique_hashable": "53543c47276e245e01748af81a5b8f23bfc6929a8865b6dd3aea5997ff9bea26",
            "_require_hashable": "f8cb415b377607584590b99faa9b38d697d1c52a74a282a2a5ad6c628222f529",
        },
    ),
    CONTINUATION_READS_SOURCE: (
        "c758d38fc1da965d2bdf5e47b1382358dec6c705c0899a164adbe605ee5476d3",
        {
            "continuation_leaf_reads": "c34386737aabfebca79eeeda2fa8d13d59861c3f2e03904f7553cf19c5329f4f",
            "published_continuation_template": "16dbdf00ddb1d8a36ea27ba2efceaa8452998c92cb33f31e8333886bcf7bb4a1",
            "published_continuation_templates": "d72ba8ad7e8f94f92e43d83ce7130449c3d5ca136b1f0b3ab3b12d6e8ed50576",
            "rekeyed_value_reads": "514df45278f3da9f384b2fb8eebd1c98419d4a3689eec11222e687f98dcfb945",
            "with_continuation_leaf_reads": "2a378f77bcb8a552fc88e2531bc46316c88979c1d85d5ea5fe5881655dacd488",
        },
    ),
    WORKSPACE_PLANNING_SOURCE: (
        "0f8012d2190dbfce769a9f501a959ca9c9102a31ebee62655934122836a458e8",
        {
            "workspace_width_candidates": "83dbe0d2737db6ffb5d09f28db35ec871f30aece347e944d6cde0143e0c5b032",
            "plan_workspace": "c9df498ac96255dd4d6ded87dae084d7de1208ca8a5fd15d520df566e4555768",
            "plan_axis_free_workspace": "4e9b0c4ae19a0664fa1a3df4449f5eaf7fbdcc9060e6697044e22e1370e7c081",
            "_resident_exhausts_budget_message": "8f0806866c073160874dc964f1cd5e1b8e3e181d493412d663065dab58eef994",
            "_no_candidate_fits_message": "3a63c6c2969797cfdcb7e9ab47d7a51c02e169616efd18f2dd21df83cf408bfa",
            "_validate_axes": "983e0203adf6f37fcd65a408fa1b0a42184353a063384f58ccec671766fa1286",
            "_validate_axis": "c374f63df681b39dd7aba5eddacfee4db3b7807cf7901122b118eb991e3ca780",
            "_validate_coordinates": "a5bf1eb7349b4bce77cb35f40dd6ac918097b4b9286885f49587e658f4d1ced5",
            "_validate_fixed_widths": "1bdebfaab9e93df10a117374d129e1310dea4337b79dc447dc59f060096f7246",
            "_validate_budget": "8fa88a6633c1ddfd9f2aaf5f39a4a564301d270702e20755e1dd78866ec01a70",
            "_validate_resident_bytes": "d61d1a349bea19510f186bc8dcaa572e55557733ebf89d4b7ea4ca0e4e338fbd",
            "bootstrap_width": "d036e1f0a2c0b48f54d6b5cb92c0e22adab80dd9057d4dfd6d50da7172c69ab7",
            "_tiled_bootstrap_cap": "0f8dc8d763c055158268b8aa25b1fa14491aa578d75b99cef7e205afb0d4c784",
            "bootstrap_widths": "59d3a1aae643972c3d72568384e0b9ca861cedebc994fb6af5cfd44a13c0dad8",
            "_workspace_width_candidates": "9c5dc921b851f3bc0a0cd9065459a92001d98e6efe875493e9fea1684e968ff7",
            "_candidate_rank": "c1746070abe3e946d292116ad8a4bfafa15b988fb936ad6f70b654532b6b8339",
            "_axis_frontier": "fc0a3e934f81541ddc19fa3d2cf5b2106079219eb89b0e9d37d2aa62662a7d86",
            "_fixed_width": "7a2cd1ec00efb77f98b4f63213964e08c6cd41512413be7b688234bd508d14da",
            "_admissible_width": "a7d4ef78e08619a41b206beee836a93e8de7e534c1b8a8ab11785e0086419e71",
            "_smallest_admissible_width": "426d1c831d5d8ae065d50613b594961cfc529494495b385753297c300cc07d41",
            "_width_mapping": "749bbf825d3371d464d156390589bdc5db04ceaeaa1720c73ce0f78ec48b9523",
            "_memory_for_candidate": "0304d053d0fd79d5d86fdba8070416d9241325c1c3b13f60e7425a0ccb0036ec",
            "compiler_peak_bytes": "c1b2d30f0efe6289514436d79335922a976f9e58a71d7b710dface9c4c00f00a",
            "_non_negative_bytes": "b2089dd1085b2ef834c4a9ec5e9cd120cc69aee98eaaeb5acce087b42581da6e",
            "_resident_bytes_for_candidate": "a3598cb437eff2e87facb96d91e456f56bed2d7f71c30a7ba5719245373c31d0",
            "CompilerMemoryRecord.__post_init__": "6a77a6116e7293fdb757c8848c4ad7e49ac61a1d50eb25b5f3883e97e095a322",
            "CompilerMemoryRecord.allocation_bytes": "d51aabac4d601652d7210c0f65a6cde01874accf05694b765b02b0fcdf19bb1d",
            "CompilerMemoryRecord.reservation_bytes": "19185d7811bbaaf7bff565dcc8db77b6a14b942e37aad7a959773efdf9938524",
            "CompilerMemoryReservation.__post_init__": "14fa8716c8997d8cd9aa3c9483068b759f9bbf5d8327bb23cdfab55909ff6305",
            "CompilerMemoryReservation.peak_bytes": "4b1c8a4b8e3d70abaaebcdf8aaa44d29ec26e346680ce8de85669c4e98398608",
            "CompilerMemoryReservation.reservation_bytes": "98067d5f2db49b3c0f55dc1e8bed5c7758d86b3c46258855e3570638342bb64b",
            "compiler_memory_reservation": "cd83e4eb1fee896aaa5cfe0b11da6ee0c5eb610e7c767ccc211b00dcb6caf5f0",
            "_compiler_memory_analysis": "78af012ce5fb607697e400476e62859a4892e90ed0bc0f15367f60e5c68f1957",
            "_allocation_record": "4ad99df4454452350cb4b59cf84c7cef10e711eb09e34ef1066ce3795d48ba7a",
            "_fail_if_host_allocations": "098a90fcdc014e56cbf7439a1950a7c0c0d8eb7166870abf503689e4fbf561d5",
        },
    ),
    COMBINED_CHUNK_ADMISSION_SOURCE: (
        "d69d23b24913d400bca9fce92875c668191aabed864b232c3bbf4890fbd79010",
        {
            "_ChunkProfiler.profile_widths": "ef7ebdbb394154596ac6516292cb2022b2b4afb84207a0275a0e0da949ad82dc",
            "_simulation_chunk_profile_key": "23935d86dcb32746ecbff49a680a98977a486fa8e8fe851487d87026c33fe7fb",
            "_independent_outer_candidates": "bc31c7b631efbff4a854e9bf237bfa3cbc1ecf4866c67627174d8db3fd75f417",
            "_independent_anchor_widths": "7fbad5fcfee576633cd743d40c18ff04309883b94b0555c30542c8b106f4c151",
            "_plan_independent_chunks": "c77088539cde5788bfd7ccf1912c80ee1cbbcfbfb7e3b2ffc8a97bb8c3763a87",
            "_profile_independent_candidate": "c13bc32597b347d65844091da008494ff8e47b587df600675be4d340172a3286",
            "prepare_simulation_chunks": "a6c32a6757d1f6418e3760b61579bf064a3f3093203d444b0bd0f8a1de7624bc",
            "_ChunkProfiler.__call__": "d23a76029a5aa74b44bbe07d70aa056ab10f2986d4882313b0a4d50752dd6b12",
            "_common_axes": "5f731133637aa3749ae12b267b83774436b4cd6f917583f0cbaa019a084da6eb",
            "PreparedSimulationChunks.require_chunk": "18b45cfc4348fddca4be1dd5079b49333daa7cc14550797d1ff4e52f128dbd20",
        },
    ),
    COMBINED_CHUNK_PROFILES_SOURCE: (
        "1f474f052fc8e970bf2f42a19a7fe86f0e350ec4f2935efda92b5b5fd2b8cba9",
        {
            "profile_simulation_chunk": "5dbb1255af94938eee0126365e068968135d3a52d1a2032af8e50afe0ce23d68",
            "_period_copy_reservation": "d7e71077b5c1797f11954cb8538b568c98647aa1b0b9f45fc5f79869e278eb96",
            "_policy_read_sources": "c3b2115aa480b1d68fd87e6ee97c2b941aecdf87928f525abf3eef2702156509",
            "_retained_read_source": "f811369ed4b61139f7b181f6e0a8a953af5f73752d5457e0dd1465c7d1694fe7",
            "_profile_next_agents": "5f70e77e75aee8417b126b09678411b66baaf099c2199a1de137445ebe132a90",
            "_profile_population_roles": "44aa347eddd343e434b9ded9470e33ba451564b54c0201a615d9f53ebfb9e1db",
            "_profile_outer_storage": "d5c5fb765be622ae0702adfa3e6cccb76575eb6af182d88d5b3da62b80037352",
            "_record_core": "fcbfee6b5ac36e79f8580c0da19dba564bb036e3e3394f37995e4d8dcb29a49c",
            "_profile_initial_carrier": "fe4f7df238a17d09c7634bc32f7be8ca005a74ed4fee72d31bc07d1c7a0d461f",
            "_profile_keys": "f3937e816dddf5d54a384b3a32ca0b21b396747fef4acad9407ae13df7cdcac9",
            "_profile_taste": "7e34a1561694b0e96dfd8bc0a89d8743bb501eb2418fbdeadff2ce2498a169ff",
            "_profile_entry_key": "a2d79a07b48d2dee38829453aa5834bed9b48317c2d29805e4326be5c655217f",
        },
    ),
    COMBINED_FORWARD_PROGRAM_PROFILES_SOURCE: (
        "34c3ae5767adb91f867186d9c5ff75782ffb66e7b741dce72664320e49f34fdb",
        {
            "profile_forward_unit": "278c14d010a71dc86fd87176b7f9e455872095faefe988be099c87a2bcabc1d1",
            "_profile_finite_decision": "edb6305d3968863aad64be57e9c6d02c6013add529629e3fc7d9ffeb18d594cd",
            "_abstract_policy_leaf": "5c39292fb9a61bcf112798ad31309d6ffbcbf78fce107588b644d598e4b38237",
            "AbstractSimulationProfile.__post_init__": "aa4176000e93167206b2e80fc9c3b4c633fb367cd6e6fd3329ba48e0eec98b5e",
            "_profile_program": "2e6d4419239dbec09997e13f24ec737907f96399dc2b4c4e9db31057e9c0885d",
            "_prepare_program": "3181f1c0e9a8d96898bb8349dab019d5271c64688549f64e670f16c5d14e3a7c",
            "_concrete_widths": "6fe3100c2a0fb7b5f946231ee58e5fedf560903797f4e5110fc88202625d95a1",
            "_stochastic_keys": "486cafa6f3decea28c1948c7da6afac08dd0bb7945ca80bb7817ed1d3033271d",
            "_shared_tree": "980f83048660647eb1ee284f51ed7c52fd4f3374b29df71d83bd74cb081e8af6",
            "_shared_leaf": "bcfad1fff6b8c36d91ca6c39ef6c0146fe0387b8578d82e66168afcb5ab724ce",
            "_placed_abstract": "ca256c373f146ccc2f86f485be815ac4bfa66f9b2bae1a6e46556ec62947c7c8",
        },
    ),
    COMBINED_PROGRAM_ARGUMENTS_SOURCE: (
        "6bd1d28cc40563ed949baa5bd6b8200755d8ecd66c29569c05b237b91d4f1871",
        {
            "policy_prepare_arguments": "4956b4c0819955787d081105bc835eb4967214953e625da9bdcdc1a8cc6fee53",
            "policy_rank_arguments": "ed0fa5426f17156fe54c4791018239cc40fbd240d232afdd33ce8105d3fcded8",
            "gate_fold_arguments": "be8d3f2d97b92102fb0c8b750ca56116e61459bd4ada285ba9f0b8875d9dbb0f",
            "gate_route_arguments": "e9a84b200202721f98dd06b5cdcb75de1282d8639e96aae5962212c08240a833",
            "decision_arguments": "2c0546b52654355afc2cc43ac6dca8c44d4ead3395a31f723c94dacbd9646bc9",
            "transition_arguments": "f9210ae783b69822c6a4ab64804d34ceceb122bc395d9ae129d407fcfd7435e1",
        },
    ),
    SIMULATION_SOURCE: (
        "971727f74bb6fd8529c80353e10f3d3153b30890a03f8ec670b9bc45901a02fb",
        {
            "simulate": "290875bbb81ac7cb75038c13559deb4eb50072768bca51524deb82d192b12110",
            "_simulate_regime_in_period": "228defdff9f999b537c9da96973f0c0e088cbc57e3e7aee6907f5593d32dcdf3",
            "_execute_finite_replay": "a90bb6aadb39f503341aad904da3094010e9d3f79043a11439fce9cfa5692565",
            "_compute_starting_periods": "068f8843b14cd33e57d3670cefc220c10bbf4c56d4418b05b0ea8c5ca3fdf0eb",
            "_concatenate_chunk_results": "5004ba07f8a89e45fa9e63b5b318f511eaf1b5bbf678c8080ecb4091f4297165",
            "_validate_period_values": "d8fae4254be31c665b1954c8b89250cfa122eb6197a3c6bd58478130efac619f",
            "_validate_simulated_value": "ff4ee1be7ab229c7fcd6664df48fc4f8503b967a1896728cb94f06e14df620dc",
            "_simulate_agent_chunk": "aa432cd5d334a29e33d28268b75f6eb065391d0a7f903284999db81fca389028",
            "_agent_chunk_periods": "a37e17e42145ad5e4cd69216008f92a6e021794596e260bcca609119ace3d951",
            "_simulate_windows_period_by_period": "f9c4cb122c0e2152b0ad5b12e8b3251a46d898cef813359e46d924821be30024",
            "_finish_chunk": "f657a5c6ddf9e9d6171f801bef4ae1860e155824a32f95d7e26d5d9ebb965ebd",
            "_bind_unit_executor": "457f04b72e33d73e00cffae860458c9bfbf1463c839b670271f533f184f95f26",
            "_lookup_values_from_indices": "1a12049af703e3ed716888c2593b649889bda524dbf49c8fb86357035931c371",
            "_read_external_replay": "b2a904bf5be1ae27ac20760652bb2fc44e0404c0743b002c1d6df15682dee373",
            "_replay_nnbegm_candidates": "e251370c6fdd36cbc3be2ea65983bca52169f5e610c916b6e40b490a294b83a2",
            "_prepare_nnbegm_candidate_bank": "74d97e09804e1483318223bf91eb7a42af65a46622b79ea6b98fec20d1becba5",
            "_rank_nnbegm_candidate_bank": "b6a7da8f303ce14c2568900afb2ef0b72de8818862e5c045b880168705f05520",
            "_initialize_chunk_state": "14e2abf1dfed7110d4e293394187b8b3adabd028d9e0f714949fbc5fb2563ab7",
            "_canonical_Q_at_actions": "572a4e5ec124ac347c60b6d1e09e378ab1f5bc3170de3a5dba06be2f48213df0",
            "_current_iid_invalid": "bcbaadab8c31f61bf683bf212883fe64862fcab9c7744793453aaea337ff9e0e",
        },
    ),
    MODEL_SOURCE: (
        "e924b1f7b936e8dcfed008f8450b9a16f843ea204b27d4576ffc963d548b6792",
        {
            "_validate_sharded_state_capability": "2552b99ce30ce09429813abca0ea85b9d0395030e4a5f3a325c7465541c01128",
            "_supports_continuous_sharding_vocabulary": "eed323d88521f750ec03f1b6d50c5a21a80e0d0af4e8b9adfd60edf703509a3a",
            "_supports_unsharded_continuous_process": "423ffa0887aa863ad744680906ba7480fc021be1bb450edd85e051655d5f79e6",
            "Model.__init__": "6b86c2bd823e242c8011a1e2d9ed0905e026214e847e17b718002807f83e1557",
            "Model.simulate": "50f69e48eb728ab50bb3ea64614e2d401027d918424cb36daad6be4361edee81",
            "Model._open_entry_allocations": "6fee4db2515a101dad653498628640bc01a3f5831d2ea3686eb65401039126ff",
            "Model._check_solution_result_structure": "9bb011909d490e1eeb76ee175281201ab7167ac893343dfa3480670ac729aa02",
            "Model._consume_foreign_solution": "247339ca99b4365ac095705a4dbb3c759f4818cd0d63f39982a0c415b9b72b60",
            "Model._resolve_compile_batch_size": "cc8adc9e2b805a0dbbd5800232f1e6c03a6473fc453e6281be0469c9e887789d",
            "Model._resolve_solution_result": "01042bf6e58c3c32047621e137796fe755f36726cee383db2667bab5f22da527",
            "Model._snapshot_solution_envelope": "759c35fec28394476e528ac9e604f3c763940a71b4f2e6b0a3c9a570729d474a",
            "Model._declared_solution_authority": "c488aac5a8ff962fdb7a92f9a852c96fbdacd0900920240eb2daf1d5a3087e60",
            "Model._model_fingerprint": "9981a7d9894ea43569aee6349a64aec300822f3cff74b19b87a69128c636a454",
            "Model.solve": "df2292dcd9f51afdef2a8442880323a0067a28e41b8aafebd903462c50121ec6",
            "Model._solve_from_flat_params": "b6a672652c33c4a4c9daa05918fbc251cdc2f0da503fbbfa0322fc8023240f92",
            "Model._solve_into": "7cb0000b15ccf1b2aa2c1a56015a88c17e546a757e503f5bae1d582a31103f3d",
            "Model._solve_compiled": "7ced6abd6265b3cd3adec40af73150438c40ff66c1489421f9ad2809f1e01158",
            "Model._consume_owned_solution": "cad49a33ccc4d17c5824c23ca3e67d5a99791f7a7e89548959d699709d2849cf",
            "Model._build_external_replay_readers": "31cc14c9e05702547dfcd5d5eeb47e707bcb03df7443ef47be9494171a1f075a",
            "Model._runtime_regimes_for_shape": "72887dbfa6449012ce2188c96b6c70141cfcbcdee07fe53ac7ea2c6d494a2f51",
            "Model._process_params": "8a9e9c77d62728735ec13f0d1212c0ccc6afa417754d769f05bdced009ac719d",
            "Model._canonicalize_params": "41b8d44ade72e6be5e4d0e370302568b214631f0e3c3de5de03f28b93b4e870e",
            "Model._validate_canonical_params": "7db439804d93993c5877cbde95820386587df917c7a2bab49e5063d19acaf3a1",
            "_simulation_programs": "be98d97ad2bb734933fd85228abad9a86716359e756e3485a459e89d7f3a961b",
            "Model._lookup_policy": "7ba95ff3b6ad0c0811b5108a0e6a38571f684254c7545e35d615a6dc828f4974",
        },
    ),
    OUTPUT_LAYOUT_SOURCE: (
        "cddcc2ee13624e3c39d20f47c05c3da44adabcb9a0c84dc2210707cb860e2d42",
        {
            "_assert_output_leaf": "47b42caa4c1e8c1dc35ef6e19d2669e78723d23f3c40fd05460a2b0cf4a191b3",
            "PlannedCore.__call__": "0f31cdb2eb1120856e523a8cff40b3fb714efcbd80ba8f0c96f68b93f7e55d8d",
            "resolve_output_layout": "bbe685e06a14f5242a5fb34dae6d902281000e324aa35b709916e63954cad713",
            "_validate_output_roles": "64b199b5b8d8e3aff6fc47663447ac822bb6cb1c2060cc2c18472e9b57c09173",
            "assert_output_layout": "2ab434958f30cef98642cd187bad9708cba5bbaf1445eea0f07d28f151a51a8d",
            "_assert_output_metadata": "ed4bf2540aeee41f7c824a0b705833461d88c53dc2acb6e3fa65233684a5f6c8",
            "PlannedCore.__post_init__": "5da7aee656e7989e4a200e2ad7309a9132c5d90b675018df48044c08b1473902",
            "assert_value_leaf_layout": "b6036e2327100916e0c84da3d0c36849560d07fe8aaebaf51bf794ef65477a8c",
            "_resolve_output_leaf": "911196b2104666187742f480fa3d7b20ed88d9b50eef8216c1ba3e5acd57506e",
            "_state_axes_leading_sharding": "8f49310d2244bb3eb05e68525b4005e5924044c9fc74000919a9c520a41e039f",
            "_state_axis_spec": "0ad475f6c8a6b0ce3f27449cbb1907e5d157c0b7df2728d5996e23b7450dc56c",
            "StateAxesLeading.__post_init__": "61441383f9ede78fc8a20ffe49228490c18e25ac39e9004e07cf527682578f6b",
        },
    ),
    VALUE_TRANSFER_SOURCE: (
        "b5667d32d558d10e9d3c034e5261fc4e609b7f85887c94946a96ae4ea2caacb4",
        {
            "_assert_value_metadata": "a9ef29acf41adcdfe5ad419b1879222b88af0587a93979b79a3f1cf2676a28c8",
            "MaterializedTransferObserver.__call__": "721f9a155022ec425b478fa74c996b3ddff2a6d1260543def969994a74cf2088",
            "apply_value_transfer": "f174d016ad390070a337dce7d00bac403707552c98ceaa54ea59efc734270ef3",
            "apply_value_transfer_plan": "821ec615328b8fef285834a65dc45c6364e17f283b07e096c9155699b14c8a2e",
            "_replace_transfer_leaf": "f1db0bd64561c957ff38e794d48a75a61d35a831af900c4f259439293b8ca394",
            "_transferred_leaf": "a26fc661dec81d3f51c009848f2e23212ec0075a0a0e9a675319f467a50dcec5",
            "_replace_dataclass_field": "85cccc3ad7dda8e9050e98a7459db4b3b24ac00abd63b29e55417cbd60e4ae2b",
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
            "_selection_operands": "c79a38be6a95f27b5d53f85a8124573142c88cfc1f4f5eae8a7b2e79a38e5f9b",
            "_select_stored_block": "9376a1196bb39e8bdb6b9a0648a98351ae8add320765db72677b4af4e3bac137",
            "_fail_if_view_mismatches_transfer": "1d4f3ca883297d92ed2ec207b0c9026503e19a3f65c5385d6f42063380a131ab",
            "_fail_if_selections_invalid": "a03ce1182c6218ff331813c1e658a0b9155859bf212071f71eccd304404a89cf",
            "_selection_sharding": "e2ebac60a49054e411457cd9679e10a6feffb6055b73650f8045d7ed926ee0ed",
        },
    ),
    BACKWARD_INDUCTION_SOURCE: (
        "bce5ec9499191747fafa44fffbe38832c47ca67943b973ba21c264558d5d7e0d",
        {
            "_period_transfer_scratch_reservations": "73bec23e4ace867ee15b63a46cd57159323385b719ecf38ee706a5a0d73a7863",
            "_continuous_value_replica_required": "b50f6e686f152debdb92cf0b062273ddf71747a2d2dbb33322dbe9ed0f3bf127",
            "_compile_all_functions": "022327c2332eea2c9b1ba06e6ebb0bff8b38bbaaa893a0b7553ca6869828feee",
            "_prepare_solve_programs": "cca05b96f2329e37ae90f2a07836556aad5de52ccd93115e1f674f9f66e49b23",
            "solve": "2ac7fa11d8fc02b95f4c5f29e3c14cf13d4e8d36ba214d4449ecc779ff536ac3",
            "_cores_with_transfer_cache": "e0d19c0e45366c6d56a171096f5e1e71c69fba5e66acf5d89f6ab565a922e7c2",
            "_release_closed_period_inputs": "36add1374ad59adb442d53303c374bc729cebc2ebca31707ab4844b42357491c",
            "_retire_donated_inputs": "050d9656fc88c8f72fd89e9a33d7ee49fd2188c16b6ab9eaac00d4c9f0389ff8",
            "_prepare_abstract_program": "5dd9984044b5f6fbb84ce8debd8a96d15466cc465bebbd2f3b4409470351552f",
            "_build_continuation_templates": "b76fe78b8b037f11c9cf4946bb271f5fb2ba0144b1538bc11fd140b2969951d4",
            "_iter_edge_topologies": "03a786763dcb5ce5eace2317e11180ff2ff57aa8df278f894fe483f7829d438d",
            "_build_base_state_action_spaces": "dc54a9dc517ed029ed8f96d81b0b0a48d85e9efebe597b6042efde01059984f5",
            "_resolve_output_layouts_and_lowering_keys": "fdd6a356738f248bda6c66a646029146ad3e52675a53f578f2c392cd613f3507",
            "_build_structural_blueprint": "92ab5a2d27b2b70ac413baba7639c1a22f7cb628cbc8580e91e77e9529eb5a23",
            "_bind_structural_blueprint": "762e913ea27cc544f71f3b03c1fe1b8c4017568a643c04b23cd8ab917c1312fa",
            "_structural_key": "23bd1b9bcf53bf8efe4d3c11419318d45a1f1526496d8c91253df692c174747e",
            "_evaluate_edge_fold": "c60cffd3253db0258242acbb3709339a374f1d41c72b361af6ee286f8338878c",
            "_lower_and_compile_wave": "aae51f7f569565c67ac7063694bb9125596b65150d93a8a13d20ab82499c43db",
            "_lower_resolved_candidate": "97e9b8efbb2e2c0efdeb40ab7bf0114aadcc569a278d4ee89088738f82a5032a",
            "CompilationWave.lower": "2740b4d8f15ea6fee636343bafa38f633741f848881e7bba30cf30334f209370",
            "CompilationWave._submit": "f88b790f4ae312e7e778663560801fa9a9a229859a9eec32229038b1198bea27",
            "CompilationWave.__exit__": "0658ce6a4b5a40e961e34ad752b5c852a4bbfe74fc9bbdc3a770ab83a9ee44fa",
            "CompilationWave._raise_first_compile_error": "116ad899951cd5d1e8f4b74beab87272e9ac446a2844b42f4f2c6b0721c4d758",
            "_compile_and_log": "e5a18ee92cd394558797f10bf367ec8c31665c54b37b2d460a147201511e626a",
            "_run_period_kernel": "031f8cba5945772f2db4e7e0aff33a8742de91e27cf98594af6810f8eef630fc",
            "_regime_retains_replay": "6bc3432f23073a60c73ee1fa09b81237e9ccef3b6da81c7fd2c15686f554a72b",
            "_select_period_programs": "081316bc9a718aa7db8770d299677ce00a1900004e8bf045d9acd0b47df0fcc6",
            "_selected_artifact_keys_for_cell": "6d23158ebea1899e0d426a5ab343996af238e55e78fff5318f6bd3482dbaff1d",
            "_CompilerMemoryLookup.__call__": "94c28a6703c57a6873ef43f3b11e35a707783edabda35477ae647b23160aed5d",
            "_select_runtime_donation_cores": "1e122f58bbbc12b6f7a8f6fcdeab6c932b82943dda1bfacffe67533af344f8dc",
            "_donation_ownership_refusal": "0581bf0fe487254538987e9f569d0443285016826c0c862d3e77fbf734b84649",
            "_consumer_key": "71c290fe2752fb47de79ba72164916590164e6110045246f7914db3a6c83d52a",
            "_resolve_program_for_execution": "8dc024661861d6fee8d2d889f4fb3c454f8641f42e08c64fc3c60d8adac254c2",
            "_resolve_value_input_transfer_plan": "eaa49098e4b45506ea0d35810e6bb80637f45f0310a3a5c64defd2076f1ee61e",
            "_resolve_value_transfer_layout": "627d5712b95b407904d85ef8dfc5ac35c6b43a31807598951fc6f48213a488fd",
            "_lowering_key": "3a0738cfa19babfe5b95e5fb3cf1468ff8e407680502e544014c5d9039d91086",
            "_abstract_arguments_key": "3d2defe38f8f7de935fea73d0f93bad480202f04491212a0de1939e64479b97b",
            "_abstract_value_key": "aea7760777117f63634c73cf25d55a1e09ec5592e7fd911f0d7f5f7cc9f5bd61",
            "_abstract_leaf_key": "0ca3ef23693a0e2ecae5d6ccfc760f841f4ce5b042d3a378c339bdd42b92dfd8",
            "_output_roles_key": "725718a10bceb219041ffdede1a4e35cb69cd5c6f123c179ce68d9cd77ee6f39",
            "_assert_lowered_output_roles": "d73808c06ce03230154d1fa15881687f9f18fec3e5d2b19061c058cb85321757",
            "_attach_resolved_output_layout": "98cfde0db1ddbab7f4093b38bff4faae261026875f4e5af3b94252b495e39a6a",
            "_publish_kernel_value": "0c6f7f2f46b2a4c69d8b38c74c6deb03f7636cf9b3f8112445fc562d388374e3",
            "_resident_inventory_by_triple": "c403a80f1438e189b4fdc890fdc70667dfcccc823bf7ea8b49cb08a51a41f3a2",
            "_period_feasibility_counter_reservations": "666b39fa245b2e7431a6df4365119f303077e50a4b3b04093fabc5d450ecc66b",
            "_candidate_resident_bytes": "c0cb3a599d2967cd8c146900ad274d84cf36bbe2eb2593dbf6730c69061edb36",
            "_resident_bytes_excluding_reads": "11c7483386b83f513a7c6318910cd316c7fee4826d6a9c96b13bdf9121f1409f",
            "_compiler_reads_source": "401363b4117e8cbddeda1886b70dd4ffefd15751108683c88881fe6122cc86e9",
            "_period_copy_reservations": "14e62a42a4f99344cedee383eefef7b6e2b5f67d802609c8b3636d5cc7fa9a2b",
            "_internal_reservations_by_cell": "9957e073bf5f40f5346f6a8096e68d7eea4eb55a3ca57c331a57bdcb58b335e7",
            "_internal_leaf_bytes": "fafbdafdc3a3ce86dd1fa27681a0507be831754f80bba5f6ea5d29375dc3cf28",
            "_retained_base_space_arrays": "4d10ae34a0e779840ead21d3f22609b5004439f1fac0c1e0df50500248d4d8a9",
            "_CandidateResidencyLookup.__call__": "572f7d9571ce2a8af289d7021799c8cdb9dbb5ae2e5aa2a5add2811fcd6b1086",
            "_run_dispatch_unit": "70f7e5280118e10869837d61c38e622b6299159926de1b2caf7c9461d443fafb",
            "_accumulate_landing_totals": "e126309f7f7ac5c8ceb585bdb9c781168aefeacae68cadacfb75d00ae75943d1",
            "_match_leaf_pair_sharding": "c1e90ffc5beee2681a8bc92dfbbcae17ffaf4ff6663379ccd3bbe29ffe3fdb09",
            "_match_leaf_template_sharding": "5a843f0a163f6c07c671e13d204de11e55a2bfc8ca4892aacca2371a94b73cda",
            "_query_block_status": "a5122002cefcc451d6b05d279928f68acb195b555c5d03628792497f0f5431c5",
        },
    ),
    EAGER_CORE_SOURCE: (
        "5d0015649b010afe3387aac143a0c8f141b83d0bd47ff1350bdbd8659f23e2d5",
        {
            "make_eager_core": "286c82ec182778eca8b02b2864317cc7ddf8082b5f8ec041216bab20f456f448",
            "_EagerCore.__call__": "68dbb26203ad6c5b9588fda721c094583c8b94df45a3a10f46ffe64e0ca53253",
            "_EagerCore.place_operand": "6c0a949dab0a0dbee7743f8c131080067452452cfbfaa3a95fd2438e2575bb26",
            "_EagerCore._typed_sharding": "4e5ab7672c4b82e85179599882865eb441af1e3d0412f6b4d80af05fb9b0e034",
            "_EagerPlacement.internal": "9ed0d80e0978ebbfa472d6787fd9e8102ec9bb86202c257161f563dc218a6d31",
            "_EagerPlacement.__call__": "5ea6ea5eb6a3588f7468b0197d2f2fe0265cf359426712ea5308b7cb4ac46d64",
        },
    ),
    RUNTIME_SHARDING_SOURCE: (
        "08d9b6536a8f59b9273c860bf74b8f382fb5f25d00c93b6be5cab987cb9bd370",
        {
            "runtime_shardings_match": "42f2e1c55fc468f415fbe626ca5f9f4205ded2806b6f4d8bae66ce07d5c79648",
        },
    ),
    SOLVE_PENDING_WORK_SOURCE: (
        "0ce3b3c60b3cb5eaaa3f6bc7bc1fbae8a9b1677a3cfd79d1d5c2551c3a3d58c6",
        {
            "BeforeArrayDelete.__call__": "f398e85ec0736c7b740d02acc4ca2cb59a081f8bb1023697295ab1b26c8ecfa2",
            "PendingSolveWork.__init__": "94baf11de75adc9ad943ef934ac8c17697de085579080c3b722a11fe87bdd9df",
            "PendingSolveWork.before": "146bb0232edb39c00f20541c9d28bc9a8086348424cccb1f010f986fed115a68",
            "PendingSolveWork.record": "ee9f4c877be270b61b431e911a5046d38dac774a0b6d1a6224d913de6755e206",
            "PendingSolveWork.before_delete": "3c63c268ef10a48cb15cb5cb30e6c5fc131c824c9e7cde999dd9fe4033ccbba8",
            "PendingSolveWork.close": "7e2abd66f78eb8d66f6f09270b12c114f31688861e6585bddf929fcc64f04353",
            "_MaterializedCopies.__call__": "b09912a122c07bb9e9d39979a250e79d5b3760f2658d7b804a0cf8e280277929",
            "_MaterializedCopies.close": "3e7e8df15e418d8e8514764660d3bb7cfb45daca21753a9eeaa0a291a4c12a9b",
            "execute_with_pending_work": "6e3b3efe0f6aada8e80c2dd17b5dde0d6e43f17d1c375b0adcf5075bff9bb15b",
            "_drain": "2889e8783ff4027f794aba0d31a5d76db56b0648b12f6f610a6fb6275334ec4c",
            "_complete_array": "adcb7276978fb401e2fc868bbd6fa5fd04e65c92122e88a5fd2432848a336a60",
        },
    ),
    NATIVE_VALUES_SOURCE: (
        "51dd7f99133e9d229cc6dea1bf34c9b8447ed0abde5d69d73ea85b07646d7d40",
        {
            "NativeValueMaterializer.require_entry": "6d6fe1280d21960179e212b5f1ec42caed1c1e21b2c59895ad33a49ea0be4529",
            "NativeValueMaterializer.__call__": "29c2c422a25dd6176d9c2282949ec73f3d97c4b4be52b3f5c5c1ee21145c70c5",
        },
    ),
    NATIVE_ARCHIVE_SOURCE: (
        "41fbcd6fb6d3e80d800acc82ebed9127f189ab225e6178affb7c5057c82c8edf",
        {
            "_LazyHdf5Entry._materialize": "23d4b147d6157ef12bb01089198a955180d8cf2e50b95bc8525dab32627564ca",
            "_read_and_verify_leaves": "8a96ba4fc1458f9b574aaba42b49c2b491982af48f7da31358081127a6b287f2",
            "_require_local_group": "0762fc69e72351646aa73de759446485cb1e585a7cbcaf39d0cf223b831f86bc",
            "_require_local_dataset": "a2568e87d9d0016feef4698f0207cd3ee48933815acfcd0d8ee9f70bfa80143f",
            "_array_checksum": "bbe4936229c0c6f0c336465c4ff36953a56f98af78bdb4febdc7e625a3b48a8f",
            "_array_checksum_from_leaf_metadata": "590cf375a6808ae6857998798a324337945951599015921447a6c23d5cecf194",
            "_to_jax_without_narrowing": "351c59937222ef98b450d8065083f7cdd9cb5faf1e5da621fdc583efffc6e939",
        },
    ),
    COMBINED_ABSTRACT_PROGRAM_INPUTS_SOURCE: (
        "ed8d8f5e9e4462e482ef293e58af9d38e05d91d10b29ff528d51ed2a1c4e7485",
        {
            "abstract_program_inputs": "0d5eddcc1adf6759cdfba882e8d04aa9afd06e3c33226b1db5f9db17f35b34e8",
            "_OperandDescriptor.__call__": "f714815b2b37a9317fcd53daaad3dfb54f3b5cd4debd0cd03394f1d903ad737e",
            "_identity": "6faa960c7aed38bc09c5b05a17f1603134249ec780b9e2501f0570c4a69dea71",
        },
    ),
    COMBINED_ASSEMBLY_SOURCE: (
        "a3ad328da12bb0bf1054e427afe887a435aac242bd51a3e278586019e2c4fc53",
        {
            "concatenate_arrays": "ff86ac78af5a5a3dcb58902528664110a58ece397df51da68d909c897539c88d",
            "slice_array": "38525e30226126da6b8eb2907765c6d18f68e446242314f0dc07d0510e21ec75",
            "_run_assembly": "7e6e42cf8b9e9eea0903b64a9430d5ea6f2276cccfa70c2d299fa66cef130ef6",
            "_concatenate_arrays": "a33036615b39c7c4fbeac1ac37ae13f18f81e6525f255b24110b91ad82ba7128",
            "_slice_array": "b55cc56d85fc2b2646c7dab26681ab584981eb5c60a1c759cbcdd29c22b01b86",
        },
    ),
    COMBINED_CHUNK_OFFLOAD_SOURCE: (
        "9c60a0e2dc7cc9180a0eac2159d37fac6f30f99638a8ecb38be056b2f2b21e91",
        {
            "chunk_host_device": "7643049c75197136b8aeee6a49a943e05fca238e13d5a3475762c53cbe3277de",
            "offload_chunk": "27edc9c826a42c355e51dfb76890f5b43e33390a9741b22e1cc982cef308a5a9",
            "_copy_reservation": "7288fe6d38f295f5617afec586afab585fa29a7beadb7afc7b45b36afced037e",
        },
    ),
    COMBINED_CHUNK_OPERATIONS_SOURCE: (
        "7853687de5bf22f65c113b5229406035c10f0f751234e4208e43214d81cb24fd",
        {
            "slice_population": "25f41927fb9a313f89cd6e07c8ccd6b71a26e800341fe50b5f85e728c2270ee6",
            "_slice_population": "b381a505ef4a294c6cf21a03c46e071b50642053a8d7ebe44931f9778b0b886a",
            "period_age": "9b7c5871bc8c4935ba471e77328c7379e12b5dde03fc8cd4f85cf0f038f9c028",
            "_period_age": "e3919da0e963a2e6540772947538eb3fece883ea3184ab755e546b984ee12253",
            "regime_mask": "de95704556341f4d19630f70a592bb8d195db99ccf3d4c25511883388230f696",
            "_regime_mask": "e2c088c3d630c68cf5902ac9c8e2607fbaa0b9c38c31008ab71453b875d207a4",
            "broadcast_collective": "38cb546bcac295bec751687aea22bcb88b1b9866790a7938b664e4e21b2e8c4d",
            "_broadcast_collective": "9a3210e94541b90bb72c5ad883d5308644fbcdf8c680a5d820133118a988d9e1",
            "broadcast_value": "5b991e4e4d1e4edc3d2b77647535f649f266e64d163039cd544dbdaa3eb8883f",
            "_broadcast_value": "56f8fcfa096bc3a9c92d659db81a51ff1ce52681f40464f43786179d5c6ca0e7",
            "empty_fallback": "90ebe0ee27ef90ecea4f987dbd906298b23d8c74454cb6ee49e94cd447313bb9",
            "_empty_fallback": "2834fc80ecee12228e669bcddb6808896b95bca026d2fd235bc7e9ec35907474",
        },
    ),
    COMBINED_CHUNK_PLANNING_SOURCE: (
        "0430b7f1a2b511ef7963897a54b3ba66742a7242b26732be5dc60d64e6c87b8e",
        {
            "SimulationStageProfile.__post_init__": "b69fda9e73e8bc88842909aeeba9374613bce822e07f89e6f4392fa063879fdd",
            "SimulationChunkProfile.__post_init__": "11a82114680616e2586e670c7bebda841e0e191d0dbcf4fdfbae41af485aa7c4",
            "_required_bytes": "d76bd3970356b62ac569b8a70143375abf35a7dc22d4e1a4a4a3675c70aaf31a",
            "_validate_devices": "cdf25b1b4cae57c58cb828c70ec3786fa01fe58d39c2f83a93b708d8c351ff25",
        },
    ),
    COMBINED_CHUNK_PROFILE_INVENTORY_SOURCE: (
        "71bd04c1ea118b674330a8984d188dff948666d4df6da74f277d1d05c33755d7",
        {
            "abstract_tree": "c28a4036bcd2e3c6e5185f686be9b9c7f2573db0c47c198df87a9f0f2fa698e7",
            "_abstract_leaf": "11dd3b61aeb18f0a8639313fd32ae49ae166456bed642a0c51ee0d0c40879726",
            "payload_bytes": "86738718d2ec955daa67eeb3af0881f1969b5d0c484a1d53ed8555132306b951",
            "add_bytes": "c9fd822911bc85808c76ce0f86a80e9c8e90d27b7638a3dfa06d0cc5f1f39444",
            "maximum_bytes": "bad0d1abed6c238cb637ee10acf04a53961e8a45d00f414a5b151a17189d041b",
            "ChunkProfileInventory.operation": "b26e3ae7f3d9b209cfb38b84c469d651dfac8e32b7afb5dabc1a8bc99e397429",
            "ChunkProfileInventory.compiled": "681d6f0e4ae7f22ed637bd1c8f8002881c72e6f4476dbe32987ec86a0cadffd5",
            "ChunkProfileInventory.close_unit": "7373f9d6875a76263d02acc36abb0985bb55cbcb31b0c13690b7fca9f7397ed7",
        },
    ),
    COMBINED_DIAGNOSTIC_OPERATIONS_SOURCE: (
        "5604931c20c1c4342c34c0c4f8cae2a31d107f290ba30937efd75610e86a38e9",
        {
            "period_value_flags": "a2fc9d9874cf1b302b665eaec2f696cb0ee8bd7894471d348a1ed330943712b3",
            "owned_value_nan_count": "ff9345999bff3d2099de028b84d102ec5dc2184fc26005b268f6d5c2493d3af5",
            "transition_counts": "db45277be002dd42dc41ec0deed4ec7f4e483bb532d516d8d2c4dee8e3fb6eea",
            "profiled_transition_counts": "c3c93f40e55bb6462d21ea7ba77707cce550926e7286085a7537727f3f0e68f7",
            "DiagnosticBinding.__post_init__": "0398e0db901341885a028f033355e9fc836fc483132c5b04acd1afc0093fc97d",
            "diagnostic_bindings": "b37117f4046461e023db4bbb492b7bccbb21e8895b014894f2948fda8ff21cc2",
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
        "ff2def8933dce2d5088bfb2d2d20490ec99fc9bb8e40babb31def1a5303132e3",
        {
            "copy_solution_leaf": "df8072e72d06e07e448ff6d7606ccaba71b344d4ee72290045c4b957e707d949",
            "_copy_value_leaf": "e300fbca68f5cb16fed7ecde1ec992b30ef73447b82de269f6c7469eef9538be",
        },
    ),
    COMBINED_RESULT_SNAPSHOT_SOURCE: (
        "b9577447ffafce764160879489e25f6f1a81b83447640aa91016970be1013d63",
        {
            "snapshot_value_store": "c5abb4bd419eee86067adb105ac64b6c59aabe345078154d5154f4e12c3457c7",
            "_snapshot_value_coordinate": "f5bf83fbf38c2adccc9c658cc9bd1490c07750aedd9c70a2012d02fc5105e931",
            "_keep_payload": "22d558b09eee237fa5d73c8e9e1acfd04e847be99e2ad84d4ba989ce899a098f",
        },
    ),
    COMBINED_VALIDATE_V_SOURCE: (
        "978e4764376a14cc0294208e84ad503a654454f12396f6d236d2480f751beca3",
        {
            "value_function_nan_error": "02417b38d7eb25799326956eb769fe8815d8e5e29e9142f33b56a96220edf3c3",
            "_entry_support_cause": "fc87fb31e44b68ed315e635e8f6ae569c209a193f1387294514184384b61564d",
        },
    ),
    COMBINED_LOGGING_SOURCE: (
        "35590eba6214f8244fe8a032da426e7e023cf03603f909dd4635a99fae9fdfd6",
        {
            "_owned_values": "779142019199c923e03c106b095cb295f95d02ce75378dc0e943b5275ba338e1",
            "non_finite_by_regime": "abcc3d691f9d9ca9f8e00f9efc419a3ab12e3ac425218bed3d5a8846c50b6a23",
            "log_non_finite_values": "868f7528f56d3826db1a6197977dcabc7e037791c04fa762bc031b610e7e5a17",
            "log_regime_transition_counts": "a95a101d1da295baf4d76e5a6e59a6e33f857a7473f9c22a1cf24bcca5cf4575",
            "validation_enabled": "62a9f8cbb143f6fb135cdda488fbfadc4b7385a713ef97b3a9be314dd7185fd8",
            "validation_raises": "a4b1953949c9987c28d54a546ea90a17f9b654762f631e6282b2d39511f5fb7f",
        },
    ),
    COMBINED_AUTHORITY_SOURCE: (
        "ee224331813cd4d81e8c4c0e02d5d63a8511a65f15e4578bc6ed3012db97d54d",
        {
            "_ArrayCopier.__call__": "41e61f9b421451d22398c2377eecc4d5eb8caac60ae10d48722dbf92ca7312d2",
            "_copy_artifact_array_leaf": "a241448bd537335a0bca15bb47cc08beed794122bdff57907dd753cead38c15e",
        },
    ),
    COMBINED_ENTRIES_SOURCE: (
        "fcf17dcaaa1ea5ea5757d92dd126b1564fb16c61595c59f83474deeda8219212",
        {
            "_ValueMaterializer.__call__": "377138bbadf9f35a1404b479c2334fb0ff025dfffe42a7549678a5f73318d4f4",
            "_copy_solution_value": "a792f6f5bf48f9389b9008bc060bc5de3d47576e5787a5da9dcba2a61d1a76d3",
            "_CanonicalValueEntry.materialize": "615ad73d07888baf4b7f3c0b9f31dabb5d472311aaf24f2b579c3002de179ade",
            "_CanonicalValueEntry._fresh": "93b6d9040d18c5ec14497fdd1a13195f733b840514551bf1f55b3ceab89ed44d",
            "_canonical_value_entry": "bb76088eed231adf99ad0f83da798a00b28c5f9f59db453f24fe2d895be93ea1",
        },
    ),
    COMBINED_STORES_SOURCE: (
        "6cadf9f9052744ac409f2f67a0f53732019cbbad5333f85e5dcbe7902b85f00d",
        {
            "_admit_value_entry": "4c4735b3c2fd4a1dc42bc562ee75b456327059880eb17c118a1b368c6994b020",
            "ValueStore.__post_init__": "02d62a2abc303107f490bc1ba2d10348eb24eeae8a5d4dfc7b287d7a118eaa38",
            "ValueStore._initialize": "bfa9c7ee4717e8e6f931d3ab0c2401ecda84f5e49e742764aba9744b90bf32a0",
            "ValueStore._from_entries_with_copy": "8ad5d4acf37e259ab7f01b842eac85e989f222eb39c5cbb233efe215d66e9bb1",
            "ValueStore._load": "42d8f63663f3f2d4d8a87bc01e21f099ca550a5178361ffccf4159e1cf4066f4",
            "ValueStore.materialize": "4bed39975167a8351aafb6e635848bec134c4eb4a06cae2c60c9b3c921a542d5",
            "ValueStore._materialize_with_copy": "96aa45d1787eb28120d7b873b8b462de572c912828266530d2cfb84add526866",
        },
    ),
    CORE_PROGRAM_SOURCE: (
        "bee1369750d14762570ab82e5484d225dfbdf7c8520c29b1ab5d4fe019e01210",
        {
            "_validate_abstract_inputs": "d6cd2ccf3d4d0d82d299e33bb5493d5f96638a07e577a61e3d4c1a66a65ea9fd",
            "ValueRead.__post_init__": "d17bd14b3f3be5dd61f70d3cc6beab127fa89e744af9e4219517a7b1d8fd265d",
            "ReducedAxis.__post_init__": "74d0fea3b207139391bfb96c5780431811eba6f6cdcd4d3bb4a9c0e3f66c8646",
            "ReducedAxis.extent": "f275a2d6cef3a8a608011de2a3e887a5da6ee9faee226c643f7fefa7c6786702",
            "TiledOutputAxis.__post_init__": "9c93ecd81f2a231aa24a8d651b30ab6b59fcaf21f8a42631dc8ed581a0982cb2",
            "CoreExecutionRequirements.__post_init__": "bb8ac4d8d4eb377e6ce945df8f7f754633e0ae6c237f3fc2f3d4ed2b80a6857e",
            "CoreBuildContext.__post_init__": "0d23055e9c3c6f621ee5bd7852962f29e3531da91fd1107c831d98612882f8a4",
            "CoreProgram.__post_init__": "dd82107d4f29c25a95377cbb30192fa3234511c379b1ade0561c51450638dbdd",
            "MaterializedCoreProgram.__post_init__": "73b80cfdb48a201145e38d58b007359bfac937a02739762ce366f2d64fd006b4",
            "ResolvedCoreProgram.__post_init__": "75290329302cb43aeb47e45598e37ca8e3bd65f88d2bfbdb5308037cd66ac048",
            "core_program_graph": "0698d91fc23b69eec0abe77c9b920889d9e5923572c42af12e8a1932af13cd74",
            "_reject_native_duplicate_authorities": "5e9af09cc0096cdb3b28e29c2aaa95f07731d3a8be2c73e7eca5f23eb21e5822",
            "_snapshot_and_validate_graph": "917fbef1aadc87c7d6bf1865ecd52f242b69b80e2e62c0cad10766ced8a43303",
            "_validate_replay_replacements": "fed018a7e26619b5f42e9ec3d896e5397fe14dba49743e9ff467a7e3f8d450be",
            "_validate_program_declaration": "0ee41be4332f61bd8a057863a1ce2e94284a715207b9c15dc115c1ee58c0ef69",
            "_validate_retention_declaration": "bc07d0d172975097ae050ae36d99df9463fc026ed50111f9eea8a1668f6e9674",
            "_validate_retained_artifact_payload_types": "fc45883972ae49c29ba1ebdae04d38cdcb8a98bd613a5ab58a0a6bc919fe243c",
            "_validate_disposition_reason": "80420a6aa099e6e11dba5cc444571d29ce3c26ac18efb264e8f652b2e705cab3",
            "materialize_core_program": "54f0cb2b888333c518a10de68bdee58531b16e0ef7ea19971577b8b4bcefe78a",
            "resolve_core_program": "036f472b794ca6191d1b31b03bfa71f1b1ef1c6ad914560b76fb5e5cc7134387",
            "resolve_core_program_candidates": "4fd3299d2a7b700b9be3e11d04500ad0cbf4599935b78b921409a0f9560e8ea4",
            "_resolve_core_program": "43ca397798f73b920f1c7a3861973ec093b785993b00c92b4dee79fc458b3b3e",
            "select_programs": "e76559be12c00d9b2fee60815da2a25389ebad6d0168b45fbce78ef8fce604b3",
            "_validate_core_program": "a9c3bedc934a750274275529c51ab638a7d6f6ed6d6d205b7b07227cd6dffb91",
            "_validate_materialized_declaration": "54be84a47be19608393500089eb2bb027631c3c9e72e20312c8e5c29bf5805dc",
            "_resolve_input_transfer_plan": "11d55d99ee3cf69d1f97831367f111891f2fbc306e9988033b2afa1186f35d02",
            "_validate_value_reads": "9667163f607bfc5ed116e8ba6053b78e1a7460cf6568c48bd9dfe682fa320ae0",
            "_value_read_argument_leaf": "8d025755aed6cd2713a5d01630fa0306c7aa6dab21aca219ab75bc5881c16d06",
            "_validate_transfer_argument_metadata": "65ed8aaf42a0599219222f16a9d19e8882b4e36d04b0b2d5ee70907ab99f3330",
            "_validate_reduced_axis": "fdb5b8068b3d62c808ae5aecf52c36e0ddbcfff9848ae88f099b83c6c89fdf48",
            "_validate_tile_width": "3bb8b25a0b6ce31eea06f491c2d7db3358e941c3708320bc80281eba6c7864a4",
            "_validate_coordinate_argument": "78e9f71ab6b4a86487f62cbfb962ed1ec63306f69e07e2ab84cbef5b1f0fbe78",
            "_validate_width_keyword": "42be78e5cb82e8ad657cbac3f33b056637dc85bb0804aa10c256a5b98c27eee5",
            "_CheckedCoreVariant.__post_init__": "f1bed6c032c726bfa17cf5f12a1f82351236b19efe96b4f4b9b287e45186e7da",
            "_validate_checked_variant": "4f9310aaacdaacecdd1e44fc22f7f6371742a9872f3721b57c1450c6367348b5",
            "bind_core_program_fixed_params": "5ae6f44bca79b3ea63b7106f7c04902d23a6f19fc9a0ebe515d0a6d843c5e462",
        },
    ),
    SIMULATION_TRANSITIONS_SOURCE: (
        "701b752170215304fc8257f8c31a455e71852fee3f98a2e2495e5d00958d0f56",
        {
            "_draw_random_regime_ids_from_scalars": "4809874dd42c69c5b82fac0c0431efb0114a0c1840a6ccb69767b1548c3a12e6",
            "draw_key_from_dict": "91c641988bac7beb1b83e962b5dfae927f3fa764f5acaba452b7d5a32dd9330c",
            "calculate_next_states": "1170f49628aa912df6b40b2cec6351f06fec48f15f208a21ed79223eaa20cd74",
            "transition_random_addresses": "23946b2ac4b0c330e6c5c021a685791b9f62df40f4f738b114057f88ae0ca9c2",
            "calculate_next_regime_membership": "329762a9888a0bdfbec3db7608b82381886391f979c3ca7bc22ea503791707c3",
            "_update_regime_ids": "f7fb09df8b011ecaeea9e32b61fd42449afd02c9fe28f009fdf2f5c10a40ddf7",
            "_draw_random_regime_ids": "d89e3d5fe18923d9b1692bdcd162d238fa81631d1797fc0a7ff0c86da739edaa",
            "_advance_states_for_agents": "73205c54230d519090d24227cba318e087af10b197b0ea0652d0eba58dc6a6a0",
        },
    ),
    SIMULATION_RANDOM_SOURCE: (
        "f497d0aa651a81662d9ae90e3dc6a75f9dfeb87443aa0968d1f1c8c46aee5919",
        {
            "canonicalize_simulation_seed": "62556f98e8d54737ec34093b41df16b82552f4017c9501fc128d0fbe46e23e2d",
            "_generate_windowed_simulation_keys": "b147c04f1d899a0706cdb095b1f83b094463f4d1489257fc446c83478c8a52a5",
            "_validated_chunk_window": "97dea3484b1378f2840a24069eebc372a2ef93cfe79cde10f62fd70240bfbe6f",
            "create_simulation_key": "d2ff5912a7ef66b657de755ad89e587c415bac5c3493df908a110ba6dd43511d",
            "_create_simulation_key": "4f02718ef88cd1b79d8836d286b3c10ab6bf5565332b70f9272f58c697849810",
            "generate_simulation_keys": "7bfe4ca3e3574632ecf678f3ce1816c011adbe2ceaab66b15b5c7e944e25110e",
            "_generate_rowed_simulation_keys": "6ee4cf155a5ee4dee8d0a699ee86c503c467fa00a7a5637282b92033a7b3de6b",
            "draw_random_seed": "b4251a46dd31d6ecb0ec36c04cbf49b0b0ef1e8a15dda9d27021ad01cf772ec4",
        },
    ),
    SIMULATION_RANDOM_ADDRESS_SOURCE: (
        "cf93abded07d24153cd851ceb2278b883d8339961da00cbe3eca76a1ce0fbb20",
        {
            "RandomAddress.__post_init__": "7c5ec7cf1a662841f13f96d7f0b80fa1d5184da4f4ea8f0969f13bc477818745",
            "RandomAddress.words": "aebf6dedfc98bb0f7f92816acfde0e63adc9b2bf4e2dde428bbbdacd62a3a366",
            "encode_agent_row": "f1e99dde59673b086d7c07a62bb3b6c9115ac94572f631bc8486128d069f4c54",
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
        "88bb82cf2f36bf3f30b897c4959bfbe1cc2fbb59aec34eb0b3581756129c8b60",
        {
            "SimulationDispatchContext.__post_init__": "b96cfb47e402e95537de97dd097b945c690adbb3bfde8802190ee1edb547a35b",
            "SimulationRuntime.prepare_abstract": "eaa27fffd50aec77e8a580b5a4d8562d488552a52cea007777fbb1015c935a94",
            "_materialize_abstract": "bf40ea6543e15bcf11c81ac7ae52f70d551b06ec87c31b3769c33122a53f646e",
            "_dispatch_widths": "bd64ab0955fb4ce9db3af0c59cc59eced032653c17401b189d219c9e51440b7f",
            "_unbudgeted_agent_width": "18c357d6047382d50dc55f8692ee19a40759aa200b3f4907cea4986943faaa7b",
            "_agent_slice_bytes": "ebcab715d4c89fbe50823f6650b3ed365cd59de8e6f57f7a2e12fd3faf5fbdb6",
            "_require_abstract_arguments": "5e1d2c476e011127f09c1ed96a0ebe05dafe32342b45a71237f8109a7ce7996b",
            "CompiledSimulationProgram.__call__": "08aadb086b9b574bdaf16c58045aaa5787f20ca218796b1fbffa0426d201e009",
            "SimulationRuntime.dispatch": "5dffdaa48be51fb11bc8bb839ceb29da6146b67a9ecc1d1e446272efa3ab0ff6",
            "SimulationRuntime._bind_prepared_route": "5716fb332eccb506707d20fca48f32d87d07e9401c118ff64ead7183a40b3c7f",
            "SimulationRuntime._publish_prepared_route": "0ac597baeb628b5ccb576f116451182811ceca93454feba4e4e7991b416de6ce",
            "_operand_signature": "a6aa1dd6785b77c678cb4296d0c56724007771716da80b694c4d9b13426d158e",
            "_prepared_route_key": "7f14c850d941aa14ed5fd0e9ac3b8469129658ef8c390d3961a1fc0ac232f00a",
            "SimulationRuntime.prepare": "8056516e715bbd2b7852692057bac70aeb6f72f1f82bc50068d9e208cad87a91",
            "SimulationRuntime._prepare_materialized": "344a60caf4c5fe34036643b855da81e3b519642ff593aaf672111ee166233789",
            "execute_simulation_program": "7cf0785fd36e3b7eabb6dd5aae6a1ae56b8c9795684a0a8c82db79a34aa206ba",
            "_SimulationCandidateCompiler.__call__": "7457b913a6ad33bc1263d9837f32c967f3cbdcf00c98c719789b63b81b3671e9",
            "_SimulationCandidateCompiler.lower": "9231ba779fe67cdb682ff90d68088a75fa233ad699a65053e1e205f5cc73b71a",
            "_SimulationCandidateCompiler._bound": "0ea72e414b9fdd74c40abb3882e4775557966935cea94633517297f5e042c298",
            "SimulationRuntime.lower_abstract": "ec2750818660fabaf9249af85026b054c96c5ba795bb330610e38e9b94d369ca",
            "SimulationRuntime._publish": "6f08f6c6b775a736132bccba92e66dddbc311ba7a7052cb529c90ed4597accae",
            "_with_compiler_memory": "58a8518ea8fe9f2e603012cbb2930826b1b3994a888b0af62482b039365f7861",
            "_with_agent_extent": "2a926d68bb7894686ae89bb6edfe841571d941669dc7d11a1001d6624731e5a1",
            "_build_context": "bca43ed597f0c405b2f8ac0e46ae92f05033dfdaa3d316b8c06597de284490a9",
            "SimulationRuntime._materialize": "5ed63512d3467dc44f63455c2756445c2623741d31e200fdc8acd81d07e0a205",
            "SimulationRuntime._require_budget_context": "3141f254916af2ab6b08700180b6e8dd5a0264eb9e3a72d163aed7935c44c1f0",
            "SimulationRuntime.compile_candidate": "2ba59c7dbe056fa096f330219171d3c27a57d41e9efa3006d79a8fdd805eb824",
            "_CachedSimulationCandidateCompiler.__call__": "21b711f9b589738973b247c18a0e659f825916229c67f95df4fc446f8c2fc785",
            "_simulation_memory": "172b40d9e1d49fa1dde0857f255a3c313fe3b7edff67c9c6043649b137a5b778",
            "_SimulationResidentBytes.__call__": "de67200db3e809270323e20cf2b249956c7c1d4873a3e36eefbae5dae0b995c2",
            "_simulation_lowering_key": "6b999d436b45e2874e25a974b49ce499caa17aa8b4b7bcaeba6763adef16819a",
        },
    ),
    STRUCTURAL_BLUEPRINTS_SOURCE: (
        "421637a54949a4ad069b35792f32ce7bd0fd461334ac96518ccfb2692e1174f9",
        {
            "StructuralBlueprintCache.__init__": "8a0d91b3e02156dc653cc48978d01966bce8a59f147067071507e01e90d6e45a",
            "StructuralBlueprintCache.get": "6e79eb2fb4eefbc9f6f7d17369afe2a92f1ffcb5882fcb45e34bf9fe0e9669b4",
            "StructuralBlueprintCache.put": "3a59292a6fc4dbe2579201ea670a45e1a97a66de8d0476084ee8da7c79374d2c",
            "StructuralBlueprintCache.values": "e49ac9817702036ba5dbf67a0c8c5ab797de86f49815ef00c0bec7fcc1859f47",
            "StructuralBlueprintCache.__len__": "316ea23fb6479ce23b493bb3fc7ac164d69804d3324f6d8ad9362488ddc31d52",
            "abstract_schema": "23a917b4a02217e7e53ec70c1d6d97aefe8d13c1b24fe5d1731978b0a02770ae",
            "_leaf_schema": "a1fd23acbcdb39f494689f82b6599a31c572f853dfc5c73c4568263b0212cffd",
            "frozen_policy": "11f0da53e284b4c7525d7a5c61b7561eca15078a30aed0b1b10a74a57b46cd27",
        },
    ),
    SIMULATION_POLICY_PROGRAMS_SOURCE: (
        "aab0707a1a2719c84da6dcfc4a7ec0f991b0d85b9879efe1e6fdd87a1564ff38",
        {
            "ReplayPayload.from_policy": "072fa7c8d2493a7617b1e4859853ae5627745f0c36d3a6c814fac0e3ffca06cf",
            "ReplayPayload.restore": "ab08fbb7fce67f6a010afa3691e4347fa51dceab576684bdf0a1dabb4a56bbb9",
            "_flatten_payload": "619018564223e87c190ee04cee1b72204d2ccdcbcb8e71279f7868daa191edbb",
            "_unflatten_payload": "7ad974d5a8351b42ffe89a3cca798cf19bf389351d8c29be85d0aac33494329b",
            "declare_finite_replay_programs": "7143cda98cac48dd8795df6b38f201a5316f59710031aec9761927fd38a11b9d",
            "_program": "24b7c93013b210f4d4ae2b5736745811ce0352bf3a7fa7c119b1ed336b273121",
            "_policy_reads": "69d0c83ed10741f067a47ca0947474d093e3132edf7d3a994ed7ec0179d6ab64",
            "_Prepare.__call__": "0848ab206635d03c44414067bcf83309ed5c3ad36cb5012e5595011647dd1d9d",
            "_Rank.__signature__": "86d2a66c3bdb1d622a42efc8491f08324d2bea6bf53b2f1e946be32b10ba263d",
            "_Rank.__call__": "98ce5b216eca9dd8f6cde06757cd747ed414d466ca08a5b257d6071da2cf25b0",
        },
    ),
    PUBLISHED_POLICY_SOURCE: (
        "5e7dbf2c037ca1a9d95fb48218e65cce671b65131efdfd69119b2112e1b564ca",
        {
            "_flatten_nnbegm_policy": "ec95b9d05ff99ba425129e467c7751b0d67cbf0c563bab936206e2d9ae505634",
            "_unflatten_nnbegm_policy": "1b34048b34c414f6a45d0c4df382c6bf259f2cb419381818434e0a16d0bdaca7",
        },
    ),
    MODEL_PROCESSING_SOURCE: (
        "941b82269fbcbca5d9b75b8038e640dc10931dca51c47c38c4011bc39788da19",
        {
            "validate_model_inputs": "8f511a237e56a3daa2dc1a863f12a466a998648ef7f9355b85b5b9145088cbec",
            "_validate_borrowing_bound_routes": "17ad17c823fc29bc2b36b1f58f7d105711a42dd32ac46d1e072de69a1b486dd4",
            "_law_phase_varies": "4428673dd2bbf623e0d7e9c66037849b0199654370ab7cdce4be06a334847359",
            "_is_solve_proved_post_decision_lower_bound": "5be46a7eb85258bb9cf0b0524d4672b1b58ae324d6ef73316d3a97c979df1146",
            "build_regimes_and_template": "1d60a518e60cd8100812850e43a24c2cdeae36f8b54d1fcd9ece0577404b6592",
            "_validate_callable_borrowing_solver": "8f8bfbc67cc31d253160e2b2ae62a3c07819c5ef80c315ec25d4fd40bda716ea",
        },
    ),
    ENGINE_SOURCE: (
        "825a6ba70638fc30e58cc4b59a778d4fef2601e938885f71e611aac79927e08f",
        {
            "SolutionPhase.resolve_process_grids": "de534eca96e60602ff4d9b91790574e60481525558536c81f34994d6420a6f1b",
            "SolutionPhase.state_action_space": "321ff4244b55e4646115ed05991ed9e96a078f8bf23c2abd0ad883f8113714e2",
            "resolve_phase_process_grids": "3437e2c5ab641ef135a880686872a56144e7bbb49954ef14c1704406979d1864",
            "phase_state_action_space": "fbf2531cf9172ebe6be7dd06337650c11f7e39e3fd42a445122659aa05f52318",
        },
    ),
    EAGER_STAGE_SOURCE: (
        "20400212bda2272f0daac86dc9b2e5ee04f3d6459c457116852c7ea232e57a27",
        {
            "_abstract_stage_operand": "be8f234f2e3838c23d2120c3e66d7a39bdb553545e091f9a09533cf250164b86",
            "run_eager_stage": "597832047638a632d03bbeddd577374811f7b406959246897dcc38feaad72510",
        },
    ),
    SIMULATION_COMPILE_SOURCE: (
        "db5bee1a6a6df616d29d5d7eb1ddf9ad2cfd5a3c62ebacf543fe393a15143d28",
        {
            "bind_simulation_runtime": "984e5bc75e790b13566e8e7661991c721f0627ddde4119469d9367d45d9a321f",
            "_agent_devices": "8b76850269bee6e4f09f94bef6638873229eea51c69e1106a130a2de479e5c5f",
        },
    ),
    SUPPORT_DIAGNOSTICS_SOURCE: (
        "fbe0cc6de6ea159ef9dee2cd8de579db401b0e87947f40f75369112e47778a2e",
        {
            "_emit_post_loop_diagnostics": "8220f0ddc831c9e3216562cfd27aa03b5d3266da3230aa538ff90e9dfb83dc3f",
            "_raise_first_nan_row": "3b172885736047d668f85c24eb83a988f95275d35c9c252d122700731f3625ec",
            "_raise_at": "134610ac29b7b3d26639294d314e4fec95ac7f4aaee00bee9f84818a3dc9a531",
            "_reconstruct_next_regime_to_V_arr": "fad32f8004c0225a5e5a9fe79b384bad23d048dc0a3904d10027208a83c3f6e3",
        },
    ),
    SUPPORT_FINGERPRINT_SOURCE: (
        "e5e09d5852126f43080fb5143857b8f77dd7fb16a9b18a8afd780726ded2dae7",
        {
            "fingerprint_solution_support": "1b3a0bcc4019a02b51bfe061870dc93e4d2d32033839f74c43a0283b22aa2251",
            "fingerprint_model": "7ff5181d07869dba9fafea943407da513d4e3f5d694fd5592133e2f10cc5cc8b",
            "_grid_support": "b7a4ecfebc3cd4f28bae53cf52ac1a1bc10521507ba0a48ccc9e3f4618fd33fc",
            "fingerprint_model_structure": "5d3a0a74e181d90cb02441cbd92c7b9bea0c8c82eca000bdc8e3cb309869d4e9",
            "_query_semantic_descriptor": "8e143e4e8c551103472d50f32f707c09bba92a7b9e3f9d468e8f52ba772bbedc",
            "_project_user_regime_declaration": "dd92ccf666f32bd4b9918054e57dbddb9b6723a4d4f66e25ce5a7d5ba864e988",
            "_semantic_fingerprint": "2764e8f1dc4d1070be5f06704bcdc53f510d97e4087d650be6892db7670c0910",
            "_SemanticHasher.visit": "2475c9e87abc7456a34239810030027894e8fd92e9bd867fe413e78418292148",
        },
    ),
    SUPPORT_AUTHORITY_SOURCE: (
        "e2d17c8ed060ab936a433382f350f1ec36eb6248e3e929ff9a04fec1b37c06d6",
        {
            "build_solution_authority": "e8f98f23c2b6f397f9eec1b240f9833aa60965def082d11dfba82daff9a07977",
            "_validate_model_query_spec": "d6d2be0a6c8480ed3c8bfa1da4ed79272becc9197261547e6f37ea954c1cfa24",
            "_egm_carry_artifact_layout": "51d2523925671a664a67172d22030e635e9634f3b34f3ff18f8008f69a9a0dde",
            "_query_leaf_axis_names": "ac9aaa5fe522d5046519bf475b2eb9b08f5897d86ce3749eb4694783a937606b",
            "_declared_carry_row_state_names": "53b61cf1a43f409f7b091aaf3c1e99ec13496519d496ac7c3313f36e7ed87669",
            "_declared_carry_trailing_state": "b28b838c956c3de4329b95c203dbf37aadd6651711add20b7a833e18b0e07957",
            "_model_role_axes": "5629eba833b992cb49886d25c23dfde295a3f457de846d84c026976f6ef3bd4d",
            "_validate_query_policy_budget_authority": "c4353fdf8993f214d158057f5f67d83f44d09f5142d32d860d24d4458db9a7e6",
        },
    ),
    SUPPORT_PRECONDITIONS_SOURCE: (
        "9b01b0c3067f9062ece6102533fe6e302ef54ec5e432f6d5099f6fe0a9ffc85e",
        {
            "check_pareto_weights": "2b6cdd00213fd17495c04d907d99c5a41e3b9e0e87cfc590f4f884a4c49b5d46",
            "_check_one_regimes_weights": "8a7c0661f40fc5652d26ed11eddeebeaf87a3dc2ecef67dcff3a13752592fb78",
        },
    ),
    SUPPORT_TRANSITION_CHECKS_SOURCE: (
        "7dd3fb7d243969a73f766ca70a7016a41d59f4b621dd20b6dd83deef8d931f34",
        {
            "_ValidationSummary.state_action_space": "acd1b82cc605c841e7f847cc748cddbe9272193d0adce62383940a7f771fb66a",
            "validate_transitions": "e0f1aacdcfd305201e894f13a8434dc5ec0f7e334c89ddaf6bbbf58fd0b309ea",
            "_validate_transition_sequence": "d149f181d3aef14712cfeb68f8930dd99b80085f9d0e8fdefe6986100660bdc7",
            "validate_regime_transition_probs_all_periods": "ba4f8c817494618c5272b1feefff2af4940511cdcd6435991af963e9d394af82",
            "_validate_regime_transition_single": "ddd4f710257ea7c0f6eaf997921d07ccf5ff0cbe51513a4510983cac8d61a1f3",
            "_evaluate_regime_probability_law": "55e3617b54aaf4b328bfd53ac6a7024be603a3ae318cbd3d36d4c96b1bbe5254",
            "_regime_probability_law": "fb0d2caed84009e3461d60ff9301a839dc07a382b9a92f5a05a9450bb53e6861",
            "_check_and_release_regime_probability": "3e1f4b97249da933561ba93bdda0c81e225642520ef17b40740a3f3afa7c51b4",
            "_validate_regime_transition_probs": "2750d2f6870c9f905c6639a4df02c5fbf4d47e856dd3dac58186bd71e2bdcfb1",
            "validate_state_transitions_all_periods": "b3c782289e9797b6bfd869799320b1571ceb17804a901f35cf9e9142687306f7",
            "validate_joint_transitions_all_periods": "f09752956dabe74fd8109e55170568c790d58992bfafbcde515e7992c1dc1e6b",
            "_own_transition_outputs": "25c9fef198cac3ac94067a294892bfa5433e53d53dded09e2f7004cf61925497",
            "_set_transition_outputs": "3f2a21b621ffcb2573330d8deacacea004b511ef21f8509d885062378e7df2f2",
            "_transition_owner_tree": "399e8786a8f0aea6ad8288e5e7963ce876e34b01c8086e3242a526eea89d7e79",
            "_validate_joint_laws": "6dea663f660e8eb0c554bb6c4d989d3f1c8644dbaf6176c3c0d8bfac3d12686c",
            "_check_joint_support_schema": "7af2d7117c665ae665c6ad857a780248b14b5fad28ce961f0c9e212385165b97",
            "_evaluate_joint_support": "3b1be219814b7069a5308c3f6dfbe8dcf3b469c994a354aedd7fbdce6bfb4b1a",
            "_validate_joint_support": "378fdcb3e832d569c4c18d3d0b53aee58738f82857e0255f4d0dd7d409f0848c",
            "_validate_joint_probabilities": "8ed39dc49f64866d26181b9016bbebf7c0c66100b6bd235a579f33f3ac86be73",
            "_evaluate_joint_weights": "015508d523b1720502235d0439fb84e22ea1bef259e59dcccc04b3830c4f2269",
            "_joint_weight_law": "c1dcbb41d0272b144d6d8a111072e43b1b8943e82710f598da39fb8d34fcf6be",
            "_validate_state_transition_single": "b6461def16858a380d26997a057e4e51d5c21103d4f887886f7eee56340b9de8",
            "_check_and_release_state_probability": "75f471fb91105911fe2ed657ec1579fbe19f83d7f2dc1fbc4ccd786756b153eb",
            "_evaluate_state_probability_law": "5b0a79a278d29a08e33c039fc9bc591370393b17e875ddf39ec1772d5a23a0d6",
            "_evaluate_admitted_transition_producer": "afc27c1e7b2c629d0d44b3868d5ad71fab8fa89eb536f015e7a35ad0af013538",
            "_state_probability_law": "a6e8bd0eda131d354fc07c70a1bd5c2583e96bef1c12a2614fa87c71184aa02b",
            "_abstract_transition_operand": "a4290311be6ca87e12187372db5634d89e973c8ef5c6e691a777a447ac864f8d",
            "_check_state_probs": "51b5113236ad485d480075179f2cabb5caa1aca5c03c3f2d258095664d4284fa",
            "validate_off_grid_transitions": "40660e21433dfedaedfce8a7c5a0e477db56b87cc1fd97fb39df35e6409da089",
            "_off_grid_target_counts": "c19b456a7b2645e5330134fb93ff54c6fc01c97ecfd0db43242e7ba1e264f682",
            "_off_grid_consumed_names": "2e0c0012b1722898cd67c5fedc3297309f830718463c8b46383ff4e6eaf71525",
            "_repeat_off_grid_counts": "4bb82fe0825a53ac4e02ff0457a0bb1e7945e761264b4343627e19562cdbc5a4",
            "_merge_off_grid_counts": "bfdddc9431efb82f6f51c1227dfbb53cdd1980211cc2f449c173e43353e9921e",
            "_build_off_grid_cell": "ec608d0daa3006c0849058a50801ef62b36b2a37f54aab44adaf203bb1a7fb93",
            "_OffGridCell.__call__": "de372b591f14da494bcfe47183e32ed2b57c6c167bbb14fadb19c5f2321e0b8a",
            "_off_grid_counts_law": "3f503ef1f5a33525b231cbc671217d53766e915953e00fbf114513989a1a5662",
            "_NamedArgumentsCall.__call__": "68e86249169205b7367075ef8d2f8923c92aec228957838fd9c65dd484e09495",
            "_GridPointCall.__call__": "164e0f5acaf117bbbb67418210cdb8b804df69433abf9dfe3aab1da682167d99",
            "_off_grid_block_candidates": "9cbcefc83d601e8c938079db0990fae34827c33167f5f6394b6f8d335d46fd08",
            "_validate_off_grid_bound_status": "0726d668b94e6c47085a65e74e7d316b09266a1022b200114e0a89d5a15f8785",
        },
    ),
    PROCESS_GRID_RESOLUTION_SOURCE: (
        "9422f3804787a079b671a5b5b2870962bcf11ac6e95e2b15a3c0ad6b15bdcfb5",
        {
            "ProcessGridResolver.supports": "fdf21cb73f622642fb3e1f27f243016253fe80c68a998162b0626db68da78835",
            "ProcessGridResolver.__call__": "c459ea00228c5976b328218339485c061e688bdd9f6fd21f695d19eca854ee78",
        },
    ),
    UNIFORM_PROCESS_GRID_SOURCE: (
        "97878b46eba27c2f27be06dcade0f71c1984281d114b990dff36396578b1ea2c",
        {
            "_shared_uniform_operations": "316b5c7b1c0fe302b92015edffda8c038d8c9803deb11da75f11594c9994b7e8",
            "SimulationProcessGrids.supports": "2a613306a345bd2f13d3bf207191dfaccf84d9cf3276fc19f04a12f4de87960c",
            "SimulationProcessGrids.array_roots": "840b06d1f609034c13858913f375e8ab9a9e15f4b1312848a42989f6bc6cc87b",
            "SimulationProcessGrids.__call__": "eb747831c36c0d4d6f0d81d56da57631e5da7239b9347103585e27758c0d3340",
            "SimulationProcessGrids.seal": "6f959ed5ffd804c00d582bb1a93df4a35d0e62b86bfe5e9053dab98a56361dff",
            "SimulationProcessGrids.close": "3b391d8fd65b0cdc8fda04e28c39ee109082865f561d97e1d951d72ec45c94dd",
            "SimulationProcessGrids._produce": "0588c2f05e136ed69723d4bde4bd4f5dbcd7b3b520fb856ee07afadeae48156c",
            "SimulationProcessGrids.snapshot": "ecfccd4ab3c02cee76dcd17d4312a3f39e14108fefd2330d6d824952bc2b9226",
            "_uniform_parameters": "56e5e8ea8fcbf3a9c85e3eac55ad7b3f4edd13c14770b98f9f9f8b2ec09e1126",
            "_parameter_bytes": "e6fbe1d40eb687b81e1e96a699dfb5238a97692e2844a14b8cf36d681b27883d",
            "_compute_uniform_grid": "0f315879233952845dcd2d7d2270a94a24f0ae74e9b32bfd9388d4a2408f2b48",
            "SimulationProcessGrids._produce_normal": "7bc2e82ca94e1bc91b427126942081761b0756b9a4080f7a5fed7aac4a8830b3",
            "_normal_parameters": "473c1d591ee72fda1953de2569ca7ead5dab3597a56d8e0579f3d941aa59e76c",
            "_normal_fixed_identity": "5f1b08f7c551d7b1ffed2d370ab34466367aee7455bca9eb50fad81c6a473995",
            "_compute_normal_stage": "0d8f7370a34f1f830ba35a7a54c67553dac6813901bbb427ee5c03281bb24726",
            "SimulationProcessGrids._produce_staged": "956a0f91d50e23570b749895fdaed30da7fc5e4022255d2560c82351e3690134",
            "_complete_process_parameters": "6041e026679fc61794a785ca8090beab9351fda64d1543751eb7edf5bacc5f1c",
            "_process_fixed_identity": "2dd872974beab62c61ed23090bd4def6a6c780fde4eeae9c8488ac7d34638e67",
            "_staged_parameter_is_weak": "fb5aa8b423c09e9db945ba30650ae60dbeca027aada48a5326fa2b3d9bd93097",
            "_trace_process_jaxpr": "cd0ed77a4b4690ddaec51158d7a16c58d0516740ced487a1f1f1a9aebcf6cb6c",
            "_process_grid_call": "83d10a007c1b1bf29ea9191d397d5e431a44a1c4bc98fb8ba69f0f322f51e3fd",
            "_validated_process_recipe": "f2824aed15049eebfa2a19e79e9050acef9148af4b84712be0e320a231465441",
            "_validate_attached_process_value": "f34a42b7cdf284935bd580b7a9fd063c78c6459751fa10c7814a5fa589b7b16a",
            "_validated_process_operand": "e31058378eba0897202848f84b27f0dee49a74f510348639790fc50e470d7d99",
            "_validate_process_equation": "7180553f821cc31de6ea53e2dd8f178dac781dd19e832a4790959f8c330fb8ca",
            "_validate_linspace_jaxpr": "4f1a13d59676100f98e34e0bcfcee22f0b45592f8b0c9d0300e7569fb8a4646f",
            "_jaxpr_schema": "8403730998027473f64b9640391a675f99ebba285ea5b782132c8320ba0c4fa8",
            "_root_equation_schema": "2c738dfe1fa6d6d35bf02af63285e79c71e8d4fcd58aca4861adab5e24a026bb",
            "_equation_schema": "ab4274708ab0a689bc23d804796ad90eae34e041b45423dc6fb89251402b73c0",
            "_graph_atom_schema": "0b15f93c0ee891ddf3c1589c853775ded681bb4939e346d9b0a1bcad088576dd",
            "_aval_schema": "66ebc751728ae701052afb8751d85468367473f4e38332e7b469192a818a191d",
            "_aval_shape": "d4cd6a89638ee6e2782faa6d476c3fe071a2e439f1d8d823bee1e5f0f520d388",
            "_aval_dtype": "4f7ed06701723ea313f1dbd9169d016a1d45583c4b36e8308130b4a3b74ed9a8",
            "_read_process_operand": "b829489e17ef8578d2549fcd6355d045535bdeb5cbba84f43ecf3ec80f2f5896",
            "_compute_process_stage": "78d0982d6281a34113aab5de3e751ca9c28892dd08b30073ff88bbe7f0e2b3e9",
        },
    ),
    DISPATCHERS_SOURCE: (
        "332e0c7dd052b75741304b26afa251acc321186d38bcac1cacc6529d9afbd880",
        {
            "tiled_productmap": "511642ec53eeaaf10436950a898aced65f9e612ae6455dd22b89423b24f58286",
            "_CountBroadcastExtentInWidth.__call__": "dc69a88a3f0bbb0b74cfb241b8765c0fb7b4ff69baec8a9ff712d8cd166130ff",
            "_TiledProductMap.__call__": "8e9411838b214b65b23e414ec114b55e77ac38a2c3bdb5b3944d6dd62f41f676",
            "_map_grouped_product": "1846f4b036331d4dec1944ee0507723155c2443f898689582d044c9ddafb1846",
            "_MapOverFinalCoordinate.__call__": "dbce566451393df089add676756ad6f6e0c51bf7ed93ef269a0f2cd1b9288d29",
            "_map_whole_product": "8bbbc331973ae6f53ca46586cbf812b427e47ecfd0e224e15ef78cd7b1398ee9",
            "_final_mapper": "e1d16efd20e7495ad74a6549333fc4e11e0250168f93ec9999ef2448089f7ad9",
            "_MapWholeCoordinate.__call__": "744eb9e91af8602c67b3e742a76a0fd0490ffe94d63af7842334c1c6222a6df8",
            "_EvaluateTiledCell.__call__": "14842c2b5e21f043c6ed14f725a9408f7f6bbd9611f18fdb281a8724375eac7e",
            "_restore_product_axes": "eab31a67114e1a551e1eb0c3d47b66345cfec226c80bdab67c0dcb5e7c6e02c7",
            "map_over_leading_axis": "fce0aff4b6bdb21a57db0c253bbebe7c7a67448f3ebde28c5f6956a2b8cde6e2",
            "_RestoreProductAxisOrder.__call__": "9518838a668524cf6b069602be7b4444cbbfde38abd41beb7e3720eb55a3ed38",
            "_transpose_product_axes": "f962df4a537f5cf0413c438a08121c3c4777d620672ce7b2ee97e3ff6fd99791",
            "_map_with_bound_summary": "0e384e400df6b1ef34fc9ee61da74b4b5a3e4eaa1e2a59f78b73819e2477f9cf",
            "_BoundVmap.__call__": "a7ecba1ccdb3b1025d7cb0f92f5323f35edb536b856f152538a39741723def78",
            "vmap_1d": "75b164735f1f6df28b9b1ce87e749bf037bafc1ed75d1d11b99badf85962c32c",
            "simulation_spacemap": "d5841c8aaed8104c03ba4f01988ecb811f7613e0af46d1a3edf0681d67971524",
            "productmap": "2c43ae6c4a247f5bab63846476cab64bcc8206e37cff6068f03da84072e00f43",
            "_restore_mapped_product": "9bef9b640ab4fc6a1a28437a3f4630706bb71912c299592751c70a25cb2ecd66",
            "_ProductMapBatched.__call__": "7610703135e53880a29a118a05aabba48e1aa491a46009fbce3bc3af20557b4d",
            "_MappedOverOneMoreAxis.__call__": "96f749d7d629fdd41109ed5fb9dea7c268b3a9c605f4e5aabee462972528e9d7",
        },
    ),
    ACTION_GRID_SOURCE: (
        "e3f64b17b61dc9086a74bb30a98b8083c7eacbf36f833908273aa469f29f25f5",
        {
            "PreflightActionGrids.resolve": "98fd59833c4de4b42e701ce5e3b59852a1591c61348b1dad7f01042cba90be97",
            "PreflightActionGrids.close": "126d3d7e0b98a7d855d3e2fe46e1d528df7737ac7c8d14db99ce0e6e7ab7e5c2",
        },
    ),
    GRID_SEARCH_SOURCE: (
        "55853c663ec5897c9d08feeff4c2e7a37f57099071ee24c71e2812f507085161",
        {
            "GridSearch.build_period_kernels": "52d6064f897e46868fd62b2e3d5138f6d61d64ff14aa5cf121b1941f2c346e7f",
            "grid_search_query_inputs": "b2c3fd432d0dcb33909ff8f8bca4c259b7ed040e8fead9056841cf55713e9843",
            "_action_partition_mesh": "b4eaa38eea6defef2c03da749722113987f3ddb4c9784d06f7326c609c7ad2a6",
            "_classify_action_streaming": "b80d1a76aba835c6d761f276a9f194175dab34920aab6a94bcee067a4b58785d",
            "_select_action_width_keyword": "0455f52bf08a99412f4143fe22f26c999f6364df77200c93955746c666f07977",
            "_select_cell_width_keyword": "4153e15d4509c2d0e8a10acee35e0fe513f0762ae24214437c95374a61910416",
            "_select_width_keyword": "1494f21ddcb9ec48c6b6c95047a68bab6ca9f4d096f333c16f19c09bccadbaad",
            "_edge_reference_regimes_for_targets": "ff8d777ff2baf30131eeb8c2c3fcd599ab9cf8d27c71123060dcb7e0edd2dcc3",
            "_value_reads": "6ec7fd3b4f2d28f6752eac0c10eac6fd2a8bd5decef1cab8aca1c09b5320ba49",
            "_value_read": "59d9c435631c85d62da5516d4392f2858d56c4ab8d3f8f9849b3dbdd4c4aa727",
            "_GridSearchArgumentBuilder.__call__": "dd9e1f7fb64e1f35fbdc8969f373e4468cb04d019c22139d8ffaac5729c84c93",
            "_GridSearchArgumentBuilder._with_edge_substitution": "ecc7860568af68a2d7d06f5b47f04e64f6c6a44fa496f12a3084101ae2b1fe74",
            "_GridSearchArgumentBuilder._edge_reference_args": "9097accc76a2a27ce9883583641c88f0c16b2de7065c527934e290b2e248d2c3",
            "_GridSearchPeriodKernel.__post_init__": "a3baec50ee5037f7a32ad9288b6754307a14077fd5881009fdb80b2ff79a902e",
            "_GridSearchPeriodKernel.core_programs": "29cef6b898854a969fbd93d7f5aab7bb4c8529a1bf005826aee4023eb9044f21",
            "_GridSearchPeriodKernel.with_fixed_params": "aad59d984e9380dcd073a19f229e00eba958affdc5b96f9eb5e39e318c535476",
            "_GridSearchPeriodKernel.__call__": "b810ebdc223c99f559c3d426d5dc1fe6bf68cc6c528221231b5192ee7757f1cb",
            "_FlattenBoundedGridSearch.__call__": "21ab50ef6ca3b2dd25de23aa086ca9fbfdb6c07923ba48caab3e3ab2bb827d17",
            "_fail_if_decoupled_route_is_unsupported": "2e35560d85c100f1b693ef4341c5c372a91ba072560b88f7be4ecf39dd8d0ecb",
        },
    ),
    MAX_Q_SOURCE: (
        "10b89898e2ce655564b1513be1ad127fd3f5004174c824dd0c486ab2b0f7a8fa",
        {
            "get_action_partitioned_max_Q_over_a": "24bb5f28df7a12bd55ceb4e322a5d6bf5a38ff8b532267951b0737764499fcc3",
            "_ActionPartitionedMaxQOverA.__call__": "3d623181e92f588f47fa5267f7eeb066cb7ad2f6145d245be5ca284ef45a8453",
            "_ActionPartitionedMaxQOverA._published": "0962ef7eeecb3c31dd4fb7e493d5a096d9398f969594d2a7111714ed2049b99d",
            "_arguments_named": "a5879a85d5851ac877a58c7d59d982ab5271229aae0f45a668a907d0dd8ccc96",
            "_OnActionPartitionAxis.__call__": "6f7320b344fd73e17fe49968f9006b689c6550445b1fe032378e693f14e89674",
            "_call_with_operands": "60617467b6ade9a48ec9e7d17fe07828c76d8b534c770f04bf217bf35994d087",
            "_get_extra_param_names": "4eb1b55b5fdd6e0c8dbbd8761a28a5471ea2aa592224f5c71fb03e1a8302a372",
            "_fail_if_action_width_keyword_collides": "36aea1ba670bd5dcf88f748b4c5638b3b39af157b649072fba9fa59555441d8d",
            "get_streaming_max_Q_over_a": "8de7cecf1ea5da7b5b03d7425f79a4e48af2b40ce301d6976982d3c0bf12b0e6",
            "_fail_if_streaming_co_map_layout_is_invalid": "5c5b7b4586005ef1c74fb2d539b402f9784ca3903f1fcfa191681b0f3e9b7e8c",
            "_StreamedMaxQOverA.__call__": "a48a6f07e2fdfd43af07d3a339a273cd73cf674ad88d750b505b1844ee191ec8",
            "get_max_Q_over_a": "09879b2555bd83a123159eabbd49946c566570fb7d8f6c83f49841d61edaa21b",
            "get_argmax_and_max_Q_over_a": "1f3347467867cd1c53f43787543525002b33a59eaf61ed6309ef1eaa7f12cac3",
            "_HardMaxQOverA.__call__": "f1bee446395a28d2efd5ecf6aaf08f8652c3be84ac2dfd9766f2ef7060842770",
            "_HardMaxArgmaxQOverA.__call__": "f4e80e2eb321c5f1f9a82b9da450a77c416d129c07ebad6bd9d041b532e9a445",
            "_SmoothedMaxQOverA.__call__": "d45dc50d83e86a0b522587083b47736025c072299c7c199d9878cbcfa99e61ef",
            "_TasteShockArgmaxQOverA.__call__": "955f643b848c3b4ce3be3dd53e99461963b14e652c44211284d94e38ea87132e",
            "_with_bound_summary": "c0a119ac265b279281856f8f13f810026c4a5f4dfdc37196d520e6a4e6d0e208",
        },
    ),
    ACTION_STREAMING_SOURCE: (
        "0f9b73d509029612cd70b94b6a061dc74a9cac2fae6bfc67254c4b0fddac1436",
        {
            "build_partitioned_streaming_max_Q_over_a": "11ad14cf28949dce4c0198bbe019659e16393788bcaf3cbda93f988a9d81d7eb",
            "merge_partition_accumulators": "19f881b9f5073ff8d5aa49bbfccdd855c586b310b45d919c2ad0b3358807751a",
            "_merge_in_order": "e28fbf4b456f4e5fadd16a2c1177060e7254f32fa58220dd39c3177c16b6bfe0",
            "_fail_if_not_positive_int": "f0d494a0a3efea34bfb897f8f7089421bb6da292ad431dda741161f095622dfc",
            "ActionPartitionLayout.__post_init__": "41d2581118ba5c2eb3410d254752ebba582a4a6b1dd5a354f2ddf7e4163b0232",
            "ActionPartitionLayout.n_blocks": "2b51498c927fd9796497091f30c37116a8172bffb433ab4a1dfb4fc38d1ac84d",
            "ActionPartitionLayout.blocks_per_partition": "a1e219be7b67678a1edb797ac8731bc8b6191e9f004a7d6aebc405f21740bd94",
            "_PartitionedStreamingHardMax.__call__": "ba34ca88facd73840aa34446438b501fb09cbe109031aab0ad8beb7a2179ede3",
            "_PartitionedStreamingHardMax.local": "4597c530b27bb0d7fddc82d4149901fb9f0a988479aeee299d30bce638d2f1b2",
            "_evaluate_owned_block": "3158afd06b517d4319b3b7326a978748aafe41f6ae353eacc4b745b918ddddb0",
            "_validate_streaming_configuration": "3673546d0941f2fc978f9248447322b98902415da3f61105766cc4096a22f08c",
            "_prepare_action_call": "b0a68bfad7c58cde86930e523eb505498068541719ac2ecd7a12044739c9fcf4",
            "_evaluate_block": "0414784df10522109772e94efc2abe6566d173ea384c7a03420971649ab8c764",
            "_evaluate_one_action": "5482ad5de21d8cf0d22cc154689500c8a73738fd169896d172290c896c1252eb",
            "_decode_action": "332099a8489fdd8c13e72f9cc4d69078de3da86884a4d874412452651cb5b353",
            "_trace_block": "7d26140833acc949d4ebd718af28f6f337de5a1155b3c91ae9be667507f8e7fe",
            "_empty_collective_reduction": "a49641e2bd5db213dfaf80830815c0e071c1f73f3bd12e43d53b463427baae94",
            "_typed_like": "7a888ac1e52b71c054c2713c11535cc88dfb96f55cd5b02fce9aab23a821e55b",
            "_scan_one_block": "6188bffbd34e98c50e35a626ba9d69b4c891ffd6ac5f828f744e40521cb8cd55",
            "_add_block": "07607a4e5ae9cf6a15f7170c2c647ac9b256467329236b5700dc811fa10de486",
            "build_streaming_collective_max_Q_over_a": "afc61f615e5511276249ce9652853290074c3ed0c59346db4a3c60d33175ed43",
            "_StreamingCollectiveHardMax.__call__": "5081b650b12f30609055718e0a6ed441f25399ca7ed6f2b5b39b5ba65b55a57c",
            "_evaluate_collective_block": "31d5e4ef9c47b1130c048cf21a658abe2501ac07d625a2e836c6b73ae8e81046",
            "_scan_blocks": "6b3117cd708be59b3ff503f988f8c7ed776705a2ca6306ce1ef0c455f1747ef3",
            "_reduce_collective_whole_product": "56d660abe7d05e2bc8bf94aa159fd331ce4c4abaa4be3d8866772adf770406e9",
            "_household_objectives": "6671ffe1a7f18865b33a5dfcf065fada6c1115a24e2985003b3cce61591ae868",
            "_start_collective_reduction": "6c14c52ebb5f462c67facac4ef31f402dd7a66a642bc9da107044916a2493ba5",
            "_reduce_collective_no_action": "594be4efab29f30f78856c6d83c6b284272e7cf17f34d5cf2eec439418a48ced",
            "_validate_collective_scalar_Q_and_F": "c38346031147e2c2ea9125885d30bfd785aa8fd68a4242dcaff37e653cc1323e",
            "_validate_collective_block_Q_and_F": "00d14eab20cc78cfbaba624ffbee889362995c6b62d689af4c0b676fd98f575f",
            "_bounded_hard_max": "a2dd124a3e8c3104e644133458099833408745303c914907341c79b2429842b7",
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
        "1c988f0a6a161ab9d1726cddce027a316300512661684da1b1135dea6e119224",
        {
            "_split_bound_arguments": "d60ed5ef87b03452ca793edfe40a833cbd1916476ecc165265d6e8a1be61512b",
            "allow_args": "54ad9a347b173a27e62b2b53dc70ed5e475ea07b9a74a45a041a92f3a8cddf7c",
            "publish_signature": "083da22b2590f514ff649e09caeab607c0a821c04f1feaf82b793ec1c4f50c9b",
        },
    ),
    INTERNAL_OUTPUTS_SOURCE: (
        "7dfe617a7a25f1cf64169531a6a5001c5707908c634ad0085b0d901e266bac32",
        {
            "resolve_producer": "b3c514ae6360a4961e8cc8874a383a4792721f06fc38baf1e555d70daadd3bac",
            "assert_width_invariant_internal_outputs": "4edf761e11ed125c1269e97bb5528691e1c1ad6593b753f9e07c4c98815ae9d6",
            "consumed_producer_names": "ec4600e7421212dff5e82bbe865834e98b2630eff3ad0a2ef76574900e9c917d",
            "internal_input_templates": "fcc2829f3feaaae038c861e3d98498b2443e2ab5b07096fa0e0b30e28950aa13",
            "_select_path": "671332f0d4f45812b7cc4165f406f4d81d861bf23f0b2568e2c853725b393341",
            "_leaf_signature": "659bc48f0ac9c787ed1b43fc9b71d6b763bfb9f05748f137aee07e487880ba2f",
            "_published_signature": "9a83a5dd2105efc58828cef952ba13e8e1f46fa48e63c82a2f66fcfe9c1adf2b",
            "_tree_signature": "c57a22c6b9a853efd207b0af69dba6f2fa02498402ea6665f8d05df52b4dc0c1",
            "assert_internal_inputs": "ff2b40348c9f769e87938e2c4f5e4c12f3cdaf0775b95985dc3a9c18ca878a78",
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
        "18075ba30ddf1042765cbf1dafeb4c535a6f2e1c2dcaac75dca9bce2f067677f",
        {
            "_build_per_agent_decisions_per_period": "36fa0d06a0383a7350349a32e0afd8933fa1f788baee334d568a6cc8816e5844",
            "process_regimes": "094d6e893f39858632e69bc811bfc88c190c29c079ad1eb3adb9e9e27d2a9d2b",
            "_TerminalCarryPeriodKernel.core_programs": "071832f98d59dafd8a7c3724fcb69547fe931aab4c5606fa09db8e1650fb6b29",
            "_TerminalCarryPeriodKernel.with_fixed_params": "8a9aee514daf86d6a0499ef75beee51e3f1e4fa4329de7727fe71a2ba45b48bd",
            "_TerminalCarryPeriodKernel.__call__": "ae7c2780e18eda6c8ee70b515fc94550d2fc62f7aa13d300a2f5f1b07d4939c3",
            "_CanonicalRegimeBuilder.__call__": "223f0b3e92976a86c3f14be991c5494e6055e3a7bfc77132cb5c86fc41276e77",
            "_prepare_scalar_egm_query_models": "15da7bf3888b36e34b4b0a43640c923202aefd975c96ea0311fc2521e1c3a1fa",
            "_fail_if_a_declaration_moved_more_than_the_kernels": "8f9e6f646a1b97d6f59578fb39227f6ec70b4bb3f65b85a103aad3108e461a69",
            "_fail_if_a_continuation_demand_is_unmet": "09ca0f7503e2b1e0e7a332bb4ea5bb8d99dc174bebb73455618eb870445fa42b",
            "_process_regime_core": "c49f8f230b645b8828d0a31b71388197595c493e2da0a5c0f916439e530e4b1e",
            "_prepare_dcegm_query_models": "a6526987914e8fd884e849e8aa5f26dd716d0023334fb8a960e40041aa9e3cd0",
            "_canonical_constraint_routing_inputs": "c44aedfc7e2b373b31bfb5029c0369faa769ffef620292f38882b4d1fabc7e1d",
            "_prepare_nbegm_query_models": "cbc94d3fde005c31aaed05243504ce3853454c811b3491c3d1f884d78ee117e6",
            "_nbegm_evaluated_query_predicates": "cc12fb1a1b269eed827efb8b7ee37fef3903466fba75c5c8aa269b82db044f73",
            "_nbegm_query_evaluator_targets": "a5bb3be8403b454cb12f064b0df67737d0bf646d8fcb948a4fb16e40fb85afcf",
            "_nbegm_query_function_pools": "d8d3fdef16463460a593b6d6502e8c013ca8cd1a2eaf39f371d5334fd2c08679",
            "_nbegm_query_row_state_names": "629208a8e48728d7b0f0238ff9c872dc15ebd674e3cecf3f1e7175c299a1cb7e",
            "_solver_with_query_authority": "b92ba54d0c73bb25fa903ec77108b9e6351eaa718d920577d9bd5186ced5dc35",
            "_build_simulation_phase": "95bc65bea59bf2ff59c8a5933cddfad6aa1187ef1540730657856b671dda443c",
        },
    ),
    SIMULATION_PROGRAMS_SOURCE: (
        "f8464f8ddf9f0b5229ef4fb6be9f3d85f5bdf45af861f9a81318af47c07f1143",
        {
            "build_simulation_programs": "5aeabea35fa9e721d657e5097afe986d16cd2978b3d77a68f6c591d00ecc0b8f",
            "_decision_programs": "0ead4d6d8478a815dcc5744a8ff7f817ed85784774919163d36cba39c2ea465d",
            "attach_gated_simulation_programs": "b92d2d944186e28a6174eb629655f83c1f31da07d8d6c8b4aef0b3822c1673f9",
            "gated_simulation_programs_ready": "308b1c643f57ec801fdb51b314008f81a635b98d4bfe182461a130e667ed9407",
            "budgeted_simulation_programs_ready": "79e39b35e5375e842ac24a616a061606f64e8939995e499b8bdf4843e10aa89a",
            "_GateFoldBody.__call__": "5d6a0f11f3e60f53361c7284ef26aeff28916560c4fd2f48d538ddc8373cff46",
            "_GateRouteBody.__call__": "476808900cfa0eec510c67928071c502dc9a63da62a48ceab02fc4c21bd5eca4",
            "_fail_if_the_streamed_reduction_is_wrong": "74a221175b5682ca466fbb12c3216e239bb63c4d75b3105530dea380b885ef1c",
            "_decision_agent_arg_names": "07364e57ca1037c613801d1d0e0be7938462dacf32b449e39718a092a78dd3fb",
            "_decision_value_reads": "069f9dab9849044e34f929e707e34059f4e66039b37808b31e8bc6e4e231e9fe",
            "_decision_body": "2289d2576465494e08d2f926d12347601bdf25e0d03f73e6fac3b24486b35054",
            "_StreamedArgmaxQOverA.__call__": "98a849978ab68a0e4d4ecbf60fed3619aa22826f8bc2ecaae8938fef8c8b99ae",
            "_StreamedArgmaxQOverA._household_fold": "6a52aeaf6890d36a4913d29985a17c4ce02ab412c523ceff81a2e9cf9d6dea1a",
            "_AgentTiled.__call__": "6f93015de3d07fd77ab63654a130f0e1490ced71200fdae0d3b30dcbf48f8a02",
            "_evaluate_agent_tile": "ce7ea9df3197d9d40ec1b3125e1b889ba97c8b4bbd9bc0f627d1ab29e692c3d1",
            "_ArgumentsBoundAtDispatch.__call__": "48e406537b61f71d3034c8ab5726e6de36091b869519b7b5ffe7e573609c5d8e",
            "_bound_output_roles": "823b8809f8cd2a694ac899671d6c8737cb9c826470e063e91bb1ecd0ee69824b",
            "_flatten_agent_integrity": "b27d8407f062747dc627a83bd1b452907bc160c28e2b3f6b93b136b0eec11b66",
            "with_kept_action_parts": "b5b5ed9d7ab7d83a59cf2c5f07bd57243a88afae2cfba5ec3d2abb4fa0a62e7c",
            "_SelectedOutputs.__call__": "d965a842f84e5633d81e2e5f0464d8434129d5c8e7c9180550c54dd3ca405b48",
            "_decision_with_action_parts": "273d208599633de310b0b0307ecb042917036357e201ca7d2d6d3ce88b58d59a",
            "_DecisionWithActionParts.__call__": "ffa55237a7f82a4dda80a9bc163e6a6e5c30fca9ab400e3eaffa7057dc8e025b",
            "_BoundActionPartsBody.__call__": "ec1a63fe5af1d138489be50a8ac5c254a3870319f5761f3920724a168b41c5ad",
            "_evaluated_action_parts": "053b6ad48eb29fc4249b2e8e8c8bf514255d89b19a6811761849706945308163",
            "_lookup_body_and_roles": "0271573c478072d4a9889144753e896319e6540c6ec7621430804725b43b1cca",
        },
    ),
    SIMULATION_PROGRAM_TYPES_SOURCE: (
        "9b232d20b2f9faa54a0f50023369d14c23d99e6260f71d3e1f60ae4aa684289f",
        {
            "SimulationProgramExecutor.dispatch": "e18d93c79951e425ec140f4cf657b04c2d8639ba8c4ed27713e0433c814ae32b",
            "SimulationPrograms.forward_decision": "a53372dfc194c368f58380fa09d1fd0ff1fece8d2b4e90d0d71013f7f8441d68",
            "transition_output_roles": "b50ca0a24aa7ee47928ed0b9b61bd9f41dcfcc867c1e81501686f475b2d894ca",
            "route_output_roles": "6cf56fa95b7bb3c8b7baaddaca131eefc1d8e9cf45ebae45b02e04e3b98b8a37",
            "agent_axis": "9cc1da9cc99b8ad9825ff0e5ced4631b93ca8199c2b3b97b4a6b5129aee7f930",
        },
    ),
    NBEGM_SOURCE: (
        "a2749a571a3d1568a0fdfee1263df220605ae9fce1ff27890f33d08acfc8f9b8",
        {
            "NBEGM.declare_continuation_reads": "1a0ae82297f98ef618f939cc7db1013854e983c46de32a024709560aeec8e2a4",
            "_with_ride_marginal_reads": "0ce5ff51424cfd3d35a229c0e8e19b1ee7e84c4bbc252017a8a31f0bbe64505d",
            "_NBEGMDiscreteCore.__call__": "24dd6f6c2f3278efbbcec8502327a57c46388da992b3cfdef1cdf3520f00b300",
            "_NBEGMScheduleDiscreteCore.__call__": "34a1b6cf2f09de1ddcbecb9003863c31dd118603bc6feaf3ffb622ecc8b67818",
            "_collect_nbegm_discrete_spec": "5b4bc6f688be24ae64e311cff4feaa36a9669cd55dfa8032dcd4c23cdfcab2ed",
            "_collect_nbegm_schedule_discrete_spec": "41e3be1ce952933e33beba7d4ccf8f53e8f48128f2d26af66dcfbeb0a1884431",
            "_NBEGMOwnedSingleAxisCore.__call__": "d842c1512b78470ed25ca0aac21618b207e8538d27dd42ca59b2b78254dd057c",
            "_nbegm_bounded_output_roles": "0504e46af14eae282405ddb8f44cf8490afb1e884841f4d7be0508ef32cbfc0f",
            "_ride_along_output_roles": "26d43216fa49066253b5b427d437fd05e9e715b47e4e2a9ddcef637f68cb75eb",
            "_with_nbegm_scalar_carry_reads": "aeded352f2d7d08ddd0eaafb96b995d7ed4ccb7f04d564a6efaab80c2f2bbbba",
            "_with_nbegm_scalar_output_roles": "89543fff2a5b7b25b6a6a0233927f1f2b32325e162a99dc881b5f887b4347645",
            "_NBEGMActionEligibility.__call__": "798087406d5de1b85bb4546d05117b1faf5b559d0a6c3cbe109ee521166db85f",
            "_NBEGMScalarChildReads.__call__": "e231e3380af9dcecc577a04379c3044d03786a589a80e9e9e60b44e1d1dedf97",
            "_NBEGMScalarChildReads.read_rows": "e79d642a884bc2992b14982cb00b42341f950d4b126b15083368eba13f750400",
            "_NBEGMTabulatedEulerLaw.__call__": "08ab804e9a6653df485953ce2d84fc9085c4a23a7d4e31007752b1f610ca52df",
            "_prepare_nbegm_scalar_child_reads": "68a76601cbf91e940cb44a9699ac42dc591de219c830622e3b4fcb64ac106781",
            "_scalar_conditional_nbegm_carry": "b22c454ce64d8d4e26e857bbeb7510e1b5d9efe010a43cb75c614d5836ac92d7",
            "_with_scalar_nbegm_sampled_run": "e9ece4e0614d49f76aa1df8c99183c78f2b89b50d9d0f57968be2dc385b9298b",
            "_RideAlongNBEGMPeriodKernel._consume_output": "867b1854d9186db139e261e7e807fb87bcf3c030c6d21d0f4771413bad6199ec",
            "_bounded_nbegm_kernel_output": "040d01bac9c37978f68455b3659dea1a5a72da86f9c687fb0e226a0869c405e2",
            "_fold_nbegm_scalar_read_records": "8f5464f6868463cd179866663597758b1d34acb2421ba2322b054c2ff464ce48",
            "_nbegm_cell_continuation_columns": "12197a6ad8d8eb30cc6cce75436c0b8bb25e647cc2c30c183b18d4e124afb894",
            "_record_nbegm_scalar_child_slots": "704e3562a8a784e5a9fd91bf89e11d62c677c9760d3fd5b9124b30525fa69319",
            "_validate_nbegm_integrity_slot_counts": "2f5b243694ba6a8bbfbc8f271e823605e8cc966a4ba3bce2e6bdced26adba374",
        },
    ),
    CONTINUATION_ARGUMENTS_SOURCE: (
        "f0d77132fa42f88319d0c83b4a5bd3a2d692349cac2666c19f94d95409e1b10c",
        {
            "MarginalLeafArguments.__call__": "d64f008605d6346692a0b3950ad3bc5a404aacf1fc21b90d6e09845b45d0ad65",
            "MarginalLeafCore.__call__": "aec6b2d32f0b1dca2fb2a66c2995c1e0f49c0228f689e97e616b4c08aa3ab654",
            "marginal_leaf_reads": "475c99ed90e4d5809c551a67ae821645bc84e9089ecafee591d7acd3d3cd526a",
        },
    ),
    PERIOD_REPLAY_SOURCE: (
        None,
        {
            "replay_period": "1ebe0f4d240bcd8843e1f9f3ecd21095c625e767be42c92616d153b7d2aaacaa",
            "_compile_cores_for_one_period": "fbf2e5f9a5c95ffcb1ed2c8c8285ac8214bc915137e99b1d30aa902b9717fe6a",
            "_core_build_context_for_one_period": "fd60478339c042c0f8a10aed5c77eb3f73cdbbaf54d67907547a1eb560c6db92",
        },
    ),
    "src/_lcm/continuation.py": (
        "2e8248cfc9722fd7799f2a4138ded40890143867aee0c3f5356bfdbfc6c1d939",
        {
            "EGMQuerySpec.__post_init__": "debb421a1dc94638db1ab659502e7f458f2dfee22f9dd20bb11cd6982cd51b93",
            "EGMContinuationSpec.__post_init__": "aab07804571ded90b8a2a6f86ac90a767b20ea48f7110cab21911a29234871ca",
            "validate_query_bound_authority": "96a14617d551bf4b4a74d7f8ff59065300e5357e224bd2a20b2d4d46fbde10e5",
            "_same_bound_identity": "b9826d68d58b618600b0dcc6655e08ff9a69ed21f882dea881a69c6080a1a20b",
            "validate_query_model_authority": "99448d5c953afae994a4972bcf7d27336d61d5ef89fd215793bbb12f615efa4e",
            "build_query_model_authority": "67d500c7d1ffb69cd783886bf0e6409e66d3de21d9d898733d1132cacf75abeb",
            "_query_bound_evaluator_targets": "10fea53666e3e7bf1b022a5938a8232f6e4994ea9176b6ef1cc0c67ed19bd23b",
            "_query_evaluator_contract": "ccc8efce73689246639334e2bfd594f530dc3306116c723edc9ce17518b0125b",
            "validate_query_evaluator_authority": "58ed50217f59f65212cca00df8777b931aadbfdb67d9837188efbd23fd7767cb",
            "validate_query_template": "26abfae33419010bf60e63e6167f783ae8dbeee0a76bf30b9e2514f19f344f54",
            "EGMRowTopologySpec.__post_init__": "bc190fd7bb35b495beaa78d5a0c0a1925b7c72b2d930b7c08002f88656fd3b19",
            "_validate_row_topology": "f48ec65a7593a173192f1a13c48d6772426ad940d6d74a208ca76bdad4954491",
            "_validate_row_topology_authority": "d64f68e6edc06f59c7be6417d2097dc940ae9fdff2ea3394955f8f116cffca6a",
        },
    ),
    "src/_lcm/egm/query_data.py": (
        "5e599ed3111169234933075404ec315e3906426a4af8e18e5fb77dcd45658212",
        {
            "EGMQueryData.__post_init__": "f5436972b6b53dc6e3201aa48d348857184f4bff80c88a6501e7838384ccf498",
            "EGMQueryData.leaves": "1f6ebae6f46d4b803b37944b95bee8682432b3fe861ac8cc565ef26ccad940a7",
            "_query_record_leaves": "552f1db357f2ff0091d178e32876acacef55197bfaff81c0584924167683b514",
            "_flatten_query_record": "d63bfba43923dcfe614c1afd19720fa36e16244b1917d405476f7309f252c6b6",
            "_flatten_query_record_with_keys": "bdd7186d2da27d810182419b179912810fb77fb8a5336e6c7767819081a0e112",
            "_unflatten_query_record": "4e7089e9e09f1eab0a485ad0307405c3399ea423ad128164f2bd2fbb41c8c8f8",
            "build_template_egm_query_data": "ba721f039662e81cff3c9f9dde1c0ad4cb7ecabd3794782555b998284b42c8e6",
            "select_query_data": "1128e43e7f9ecb9a032f5f959b39422da8e06936d82fc420901a41ebe9d949b8",
        },
    ),
    "src/_lcm/egm/carry.py": (
        "5f286e4f91b3ddeecfc7715c51f9dc2d90a10ad9cd2d5c0fd0006b9ca31a85a6",
        {
            "_flatten_egm_carry": "b36ac086dbbde15cf0bf8f8e5cf5e51cbce2401f69f2af4e5cd132fde28a6485",
            "_flatten_egm_carry_with_keys": "f478b105b591fd2e9e9f4ec908449168ccfc79171ac71907faaef8ccdb2d653a",
            "_unflatten_egm_carry": "1a3c801695d27ced8e00583324c4093a58e3b685afbf3362bcd652ff95bbc6f6",
            "_assemble_egm_carry": "1170399e6cec07514b656ca53d30e15be63958474f797b1852dc243d6310a40c",
            "EGMCarry.leaves": "25cf0a164f7732047d643b5017b415fb5efc578e0603af9c4f16fb3b83424df3",
            "EGMCarry.capabilities": "447b40717d69e37e9c504b72b653c90594a3b866cfd4ee1c4dd26b143aa44779",
            "EGMCarry.value_at": "f4676b7758d79be88065d10393149c1e0a811842e722aba94e8d549cade1e679",
            "EGMCarry.marginal_at": "e7b6e0967c0699e89f091b11587ac66772afb31426d19fe0defdf4daf3409884",
            "egm_carry_role_tree": "2a36d3ef56e2b7dc8940e20c0886a64208983eaa535daa5f2fb46b4c88995465",
            "egm_query_role_tree": "0b713d939db0b36af51b04332984e74285cd612d1891f4c8d6bd380f4e1be414",
            "_query_output_role": "9d92d1bb61c3723663f7d9a922023d8f5209c2aeac51e8358ae755de7f2758ca",
            "stack_egm_carries": "103ccd95ef146e589ec7a6e4d3e8c370b34a1dc7829f7c68c46a166971f01226",
            "_stack_carry_leaf": "bd942af42fbbdb501ba4a8b82ae990595433bcf886357b4b43e83b84790be882",
            "build_template_egm_carry": "37e5525d42d54838c5e9ab8f5abde9413e2f7293569078e308a4c52fff7c2b56",
            "shard_carry_template": "36a8dea7edcb4d23f24e4bf018a9ffc5c845561e56f727a4307705e49f6dfecf",
            "_place_carry_leaf": "af1020056df0b11e5b6b54c924118b0b3bffe3e1d78076100f7018192df143c8",
            "_place_carry_template_on_one_device": "51712485e16f6a66695258cc3522132cdccd042df40e61d466672fe4ce51599b",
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
        "fcac6059726fcc865c2f9a4c2425b95f64d295da074b0662a4ee44a3003831aa",
        {
            "_EGMCore.__call__": "23bbb3c8ce12c18e6e2ecb7ed7935702ad0b4248a5bf7cba9b67acd6104372a8",
            "_EGMArgumentBuilder.__call__": "ac074394175639f0a65f12ec52a8d18c1f75197464e787a4a127fbfb0a17c741",
            "EGM.build_period_kernels": "15e070bdd8690e1bc22610a038dd256cc43001d11c45fb35efbb2fbb4fb5a00b",
            "_build_egm_period_kernel": "e46dcce7ec5e4fa5e2399502bf286567909626bc134d66c1976d5f7fba3b2fb5",
            "_EGMArgumentBuilder._law_readings": "38ae237fb5d2b25177bbc45cff579b06bbf09b9dbd4639e9bfbd80396eee8558",
            "_EGMPeriodKernel.__call__": "a30f6c5c29bdd2611bbabb5dd17053030d6cc922e4f3f429ae970c03cb98b041",
            "_scalar_egm_output_role": "cf5efd0405a8212282eed95f5a0baccbc75405921ec50641036365a9dd2745aa",
            "_build_egm_core": "9abaa26ac0f3511b6a74d17f01bb27e49592f9228bb9ac687506a8a35ea522f6",
            "_RegimeMassGuardedCore.__call__": "399b183a07c3240ead001d477ccbbf1482c03f428ef527625ca1a2a4684c5c3b",
            "_has_mandatory_child_failure": "04a33997db92f213743d3df4e8391c3e22143b6e179d2de2aaa30ff10df651a4",
            "_EGMCore._value_reconstructed_action": "de4be2147061bdd77d4a2ee3d3dc9fc44f6db33ccd903812675f281e616f542e",
            "_LiteralDCResourceTransport.__call__": "9813619f01b770e69cc55f22f2df2cc1f5713b3735d3c857e705874eb1b2da03",
            "_LiteralDCResourceTransport._at_state": "1fd6242946694f5d6bea07e03683057be03747de409760f7c59a0d6a05457d18",
            "_LiteralDCResourceTransport.value": "6b3402e3f2ede7c88209835fcc218385a712d51cfa9d17d7dd9e4f3965f7da62",
            "_build_literal_dc_resource_transport": "24488b3d5062ce102edddea96b300236a3238916c836784987fb7d497e4178aa",
            "_read_literal_dc_linear_child": "a8957f4ba7aaa18d8121088456dbe5a66a21226734d601a0f58852e90fcf28ba",
            "_read_one_row_dc_child": "778bd7845c01bdd827d2fbda09fdfc61f017ef6682c5c49a7bbad9ae376f9560",
            "_EGMArgumentBuilder._retains_regime_mass": "1247149bd39722939aaaac2c2f5082ad43903944ed7890e374f4a25702c8ba7e",
            "_EGMPeriodKernel.__post_init__": "cfe429f419ca8597c9a98de6b216c09f50f2338115252debba95205c18ab32bb",
            "_EGMPeriodKernel.core_programs": "29cef6b898854a969fbd93d7f5aab7bb4c8529a1bf005826aee4023eb9044f21",
            "_EGMPeriodKernel.with_fixed_params": "0e8adfdb2905960d46792c9c8246c75ecd5267ea037d23c96709919451b3fda8",
            "_build_one_asset_carry_template": "924a938b49ffb5678b69996b4d23b75154cc6f36d5ed30f42ae1350d59aa9f41",
            "_one_sided_boundary_savings_targets": "fc74d7c2faa39cbc6ee538857e91533b44666602413ed369ad439f41ad922f38",
            "guard_regime_mass": "4f2d870ab4db6a8b7129c8bdbe2659770c6bd0e88d9ca9aea42a3779c47de71e",
            "_EGMCore._prepare_child_read": "bb563300d33ef2bc4b88ef961a6996d16bdab074d2476afecf8b99695f591204",
            "_unpack_scalar_child_read": "1e33f3911058f54669d2b60563d9c428d7245c4470de17e88e547164dea9c705",
        },
    ),
    "src/_lcm/regime_building/Q_and_F.py": (
        "125721240e3c42f4a498cc34c718a3ebe6049cf39395b0be3193dd17040552a9",
        {
            "runtime_bound_specs": "2c313af78cc0c0d2e39517a700690392ac1ffd824413bf8bb185be23a29d2796",
            "BoundedQAndF.__post_init__": "172b7e529ba282844e872f10e960bf635e0fa1212291424048804197eb1c3cb2",
            "BoundedQAndF.__call__": "297dbc3984d8d8867a0c14c2cb5a1214a0b82f68ce09cda403e718ac12468fed",
            "_BoundUtilitiesAndF.__post_init__": "80445e5c31ad4ff8d7e033e217f78f0b2687ca22e60b67f3a43549a0d35a6ce0",
            "_BoundUtilitiesAndF.evaluated": "9d39b0b35f8dbc126f29c85e9dbe74c7d1748291231542a49b1c37c68ab83c1e",
            "_get_U_and_F": "883e16bd4628f8c753f864b81f511aed92306c7113ef86853b54670954cc4dee",
            "_BoundFeasibility.__call__": "519e5a06b6a61507cfd0fc644427d4a6ae01aad08483743585910729ef7fe555",
            "_get_feasibility": "d0846581ea12147e016046bd33f3b3c997153fa31b33b082360904e217676fa1",
            "_TerminalCollectiveQAndF.evaluated": "cfbf0399c719c3261b843ee3ea5a9db6ea31a7fb9c1f06b95f243d20e65d3401",
            "_CollectiveQAndF.evaluated": "36c6436c5fda2fbe0b0825800f50cbf18cd8f1815e053074a6e6ac0f72e89a61",
            "_publish_signature": "fdb4e2975ed4116381dda30ee52aa3e661bc25edc9cebf58b09b9f2978da324e",
            "get_Q_and_F_parts": "ccaae5458ee8146215f75591351bb7a44cf77378bafde339bd26eb74e0d8d011",
            "has_objective_profile": "29babbe03ca88af12db2c145d6c28e50689a2103d0143f2ef710c32c83b38c72",
            "_CollectiveQAndF.parts": "98b361ced741ed6b635cf552f7ee45bd3d3e25595dc5ba955dc3b25c0f0d59b3",
            "_CollectiveQAndF._parts_from_utilities": "3c70a2e5e9d7e0c124f56498d74ad1a2ce7d34574aa0d3b42bc540f83a5988f4",
        },
    ),
    "src/_lcm/state_action_space.py": (
        "c6ffab769a6b7dd93e9c23994aeb8d49bcf342058895cf6f8245a84596c175d9",
        {},
    ),
    "src/_lcm/egm/budget.py": (
        "83cb573ffc58ab4e12463917077f6a96d825e3c728fc3f63388c3f33e7af66ce",
        {
            "get_intrinsic_budget_constraint": "6e6c3c8e648975139247934f5436717c2a593bc2afab25add604feb989d2474f",
            "_IntrinsicBudgetConstraint.__call__": "90457567b8757acef9694d26c670c3e27770e9cd71bf1f552db066d7139527bb",
        },
    ),
    "src/_lcm/variables.py": (
        "c83ae902faac59d903abcbec0ae87abf3de4b95921190f16d70798a0bc9481d6",
        {},
    ),
    "src/_lcm/simulation/agent_parallel.py": (
        "4180b07b1e0d838765de92204808d625889081d5de3662c41278f694e83b2f9e",
        {
            "shard_agent_function": "0695eb82e03aeab8c43d87104b624b4377ddb40c11b45c7b398bd523c73368ee",
            "_evaluate_local_agents": "7e7cf03fc07e9a7c9fcfaebd25ce09c9ec42544cd84793e4b3118962b75018ef",
        },
    ),
    "src/_lcm/solution/kernel_output.py": (
        "40167531a667faac4d1c3fcc5fd2cd6e84c33abbad3cbda40511c44b4f66c41a",
        {
            "consume_kernel_output": "81e63c7a52a1e004c0c13b35573809ebc4f0804aab75e96fd9061f991b502d6b",
        },
    ),
    "src/_lcm/solution/landing_counts.py": (
        "632a9c2f41ff7ed46b58250003a3b18ef36124476b897a459c7409b97961a5c6",
        {
            "landing_checks_of": "c340f5be1d9e598047c3d73e217c59ad274f919deac0d9f4940fd4134d34bc9a",
            "get_landing_counting_max_Q_over_a": "f74bd9a2f95b42556f2c632f312ed1f384c46f326387f4ecc1a0d1ee65f9fd15",
            "_LandingCountingReduction.__call__": "ecde0000c3b034b4ed81e830f175f27d61f00c71abe858c58d70ed57e22cccf8",
            "LandingCountedGridSearch.__call__": "667c5b9fa1b8feaaedb33eb8ec3726731027cd248dcb374f790e8b889e23807c",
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
        "5875ecafb0bccf8fc1423c0263546ca85dfb927c5bf41f03204e39274d0dad95",
        {
            "_SolveOneComboAssetRows.__call__": "c0348b41c098c3c8a9beb58678a5c683e03a5ea124fdd4c522e43d1cc65e14cf",
            "_SolveOneNode.__call__": "9b610e8f17c58911c29a82dd6fc76eefe82fbccbef3473e0924413d817822d6b",
            "_asset_candidates_with_direct": "46ed6dc8a14cedc316cdfa14214f02c41f28ad83b52c883ec2d7f2c898bf6c6b",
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
            "_continuation_of_euler_state": "72f07fea8f72be8b1556943a243bf93bc26a9f7ed51506d8ea7677e2ec1d87ae",
            "_get_expected_continuation_value": "1c8200d139fa03265226b6f487d5a9c4e2bc4285bb47d37c13c1632ec3b033b6",
            "_get_solve_one_combo_asset_rows": "38754c26c4b65e9f38ecbec8e6517e2fbfa79400e16fe7b38af3c017ab9bef96",
        },
    ),
    "src/_lcm/egm/continuation.py": (
        "425b43afae120d31a0c67cb0a7b7aa6cd63c7dae2134c1d57470a6222f9391af",
        {
            "_ActualChildQuery.__call__": "630db518e0f98adf0d7d1cc2463529cecb28ddf380d94bd649446415b29417e7",
            "_BoundContinuation.__call__": "fd4d4d15d6df7fd75083531c9279c93f83964060e8d0d366d91679c57d2e9bfa",
            "_BoundContinuation._read_child": "9e4bac73ec7a86947f3ca7a9d73ff37a0bc8b2a00feba7fc5a4d00bbe51b13b9",
            "_BoundContinuation._retains_a_distribution": "8a3d0a898cfe5036b48926b94d9da75617eab56686f477f90c95ed777014b4b7",
            "_BoundContinuation._with_query_status": "d1ee85ae93e49d139b9c398d98e299be814452eb9db774d171a6ed5b6c4fd18a",
            "_ChildCarryReader.__call__": "088a695869586c2760bc0ced43d46c73b56e6fc50874487f662c702f1e08fe5c",
            "_ChildEulerState.__call__": "39ced5bbb3c72f86961de7919a551b6edca5f82060ab9e36268f4dfed0871a93",
            "_ChildEulerState.at_node": "d5b5df29f925d0db5cf2c1c17947c737cac59e50eaec87d1624218d742e1ae10",
            "_ReadAtNodes.__call__": "eb3bfc493f5d3975954474a9d4e1aae9b8fcda5d74c9e4b9d852eade1f1bc0a6",
            "_RowQueriesAndGradients.__call__": "d9ada5645c6c945318a514542dd3996b09217fc7a080d67e1d0596415a1d1158",
            "_WeightedNodeBlockFold.__call__": "8f0cc0f7b50787aaa456ff9db936751d0060baa6a4e1cc937f1ed8736961c3c8",
            "_accumulate_ez_partials_over_blocks": "f96cfd3e14a8950fb93275e6177bf9407638762ca3f2c3c946acea4cfae71f91",
            "_aggregate_child_choices": "9eefcce5a7f50594723f741e0ac5bba5e9dd3fa98adf0b525e6ffbaad8b4c541",
            "_blend_passive_axes": "967ba9184ab51d7db18c944bc1b77293cb3dfabde88f1980e850d5eec4664b86",
            "_build_child_reads": "0b04bd24ae91e1c90abd15e46ba048dd8a885ec3e8d29ae4fe20ac45df990617",
            "_child_draw_reads": "df4f913e5531024a01cddbfd4bd22e8a4bf2890d3d525c0c077f675be95a0885",
            "_choose_blended_side": "6d2192be5ad58a105340886ab9a73baa750819872db8490cb140990637c84be2",
            "_collapse_stacked_candidates": "283636cee4721b1dcfefba579d2c4514eab94603a6116800f1732a47fa8eefce",
            "_compute_row_queries_and_gradients": "df76e81c72d80f7e83521ec9940be1f36624b116543935253956345a35de105a",
            "_draw_axis_names": "b5ae2cc80ffb820291cdc3b269cbb5bc5a42bf9474949260a11f088f96a24da3",
            "_expect_over_stochastic_nodes": "8cbf451d760a6ddc071573336a16c173e0418b95e5129fbf40adb1be7bfb5b5b",
            "_fail_if_carry_shape_mismatches_declaration": "276378b4de4ae9448488ccd2aa68778e3ebf73a1d67719bd7ee266b2f2380a60",
            "_get_child_carry_reader": "eec011dc8731606f8f0c0a973006c377b038a28d6fb8a5056923a9f9ecc3e789",
            "_hard_max_and_one_hot": "c2ae0e0184e1838d3c9d1ec22bf8837460b9211c32f8330cca95ad28e3f6a3fb",
            "_interleave_child_index": "27bc8a7ce9495cbd48beb46bc9a90087a52d0ef05dd51c5578e9e26b4ae1c52e",
            "_is_runtime_process": "57cbe0e99ffe4b57acc1c032e549a9e52a1c4323cb37a43775d1eac139b55b7e",
            "_is_stochastic_child_axis": "1e9518895d4ab907924a3b1e7d0a2cc3f63969d9422a8a8c7410be29c7994f3e",
            "_joint_node_weights": "5f6a1bf068facc639e0900ea6350eb83688703f8acf4ca38bc3b92cf0ef8c56c",
            "_local_support_values": "18401db9fd36aac21ba2abffef85806f83570caa0af93afe5dc0d6849403fae1",
            "_on_node_scale": "232ee68f4de6dbf24379404beb52094d15523cadae70f3101d858e08d404b53d",
            "_partials_on_node_scale": "e3f785bf0178d46587827141f6b0d883ca89ec3343711a5fa6e8d9ac91c33ae0",
            "_read_feature_child_choices": "331e2704dc83a288ef7812d1a0c163ad183486c026d068c1c9b3f91708741c24",
            "_seed_child_query": "11b275478b7bc770df4ea1161ea2f478dafcaf1b0001ed4d7738b9ae40655bde",
            "_stacked_blend_payloads": "7b8f5df5d8aec03658e63885ac827185a7531dcffb29256a701149b2700afd11",
            "_with_co_map_states": "8eeb2c616646ba338790bda6069f290865f10c68802ea09c72c318ef158cb474",
            "bind_continuation": "0f7aa7b7b1f053f7b379f558b9356c2427a32ca7435596663dc4bef66ab37683",
            "build_continuation_plan": "0d5c6db8fa0f512cd7130c14b4d138f3d211be3d427a94ae0fdec2a7c4b8c22d",
            "child_resources_params": "1a6c61695474a5413100dcbf21919a84b77f69976a56be2be517374e619cdb21",
            "_accumulate_ez_partials_block": "e346ae93776f0b3c312d89e2002d681662a61d1c5a411a91df5776c556a31139",
            "_composed_row_resources": "bcebc4f68026720d15e464ac39bd29fa827cfcfcd0a304ef0b4ed860f1702928",
            "_composed_simple_resources": "ebeb2babcf885d24f2757e4795a00d64f56c8b82ac65d3814ace8d3aba3abd0d",
            "_left_slope_row": "35ae49e01c375d6a1f605c6cf39f9529efb122acabc8f4326758265c70b6231f",
            "get_egm_continuation_targets": "f2c46b6f982c368f49e00b69d0d2c1c50783535a5f641b60ce9702032c91ee96",
            "stochastic_node_axes": "f508976ea803cb882794b1be7da10a5afc9a0f57b8a00166dd6fa11e42fe5998",
            "_build_feature_child_query": "5ba4d47e1f538ae40511fc03deef327a076f7c5fcc84d42dc0d24486e5213583",
            "_select_feature_child_rows": "b41713ac5dbf8789f68a42db1405f3c2ad215c87a708162341637eb3101a956a",
        },
    ),
    "src/_lcm/egm/dcegm_query.py": (
        "625d389346ec9647fe85be0989ea22bdd82355e714fe4c6d1b9c62a9a7bc3e72",
        {
            "DCEGMQuery.__call__": "a964cbe9664982609931724ed2a84e9c3b686c2df6f0ee4b7fc9841d22c66d89",
            "DCEGMQuery._read_at_floor": "79ce0aef99af7af275d360755d8ab96fcd7d3e8b813c7064e3bc5087a61dbd5d",
            "DCEGMQuery._read_liquid_corner": "2a94882084599cef77f18fb98a0db3778390065846523769fe74085f8e9658c1",
            "DCEGMQuery._read_rows": "357da55cf4fae4f562b18faac2ff8a00d19a19e070ac2c5f3cb6a02c5552a96b",
            "DCEGMQuery.capabilities": "b053cdd58a0485b7dcb861c1a844ddfe8e2ad0557063933ab22d8fee53f85eb6",
            "DCEGMQuery.evaluate_floor": "0a6c120b05e85e93f1bfef6bde98ac99f47f59aa44691ec0bdd33c915884461d",
            "DCEGMQuery.input_names": "ecc70b8b8f13f42e2a5fd23fb2ba02ae842874edd2a2e9211f13159ab0a2c9d5",
            "DCEGMQuery.read_choices": "59e3a7ee9940812aa8baeb657b5c86974d15bc9ac3d079b64afa82158db4e0b1",
            "DCEGMQuery.read_prepared": "0a6796b53913d75f3d5f920b277109875145560add5996ed0e566bb961fc878d",
            "_evaluate": "6ab89ea022c70ed62086705a22c5b7ac86d6fa574502095b45af0e90c55cef2e",
            "_factor_product_bits": "2c4cbe27293677903d896a31ba3bad595a6f918f9b7e2df7fb0df414f5b15b5f",
            "_factor_product_jvp": "a1941b3da110c80ec1b888f584a485e87d6c0252e1f57c48f9cebdcc90d86e91",
            "_owned_at_query": "35a16451641bf9d5103ab72973f734e219d450d15d38dc3510704897fa4099b5",
            "_passive_weights": "8ff8a1666a3bf07d6119e8ea37b27a213783945e305f6965e15eaed71a2b295b",
            "_read_compact_corner": "d69f83e6393d2d817a016612c61d7c31c6fe583dc939a8f928e3670e3c05eafa",
            "_read_owned_derivative": "7a36b0c4a2a8cdfc2a6006b30e70184fe3d89745c81d0f7afdaa340d182c8df3",
            "_weighted_sum": "b6a02fa751fb4f903370d41a55d6cd7ea999609e4a5d1d5ae9d6b9e414d40bc6",
            "build_dcegm_query": "4eceb71d225e9ccd8d68fb7a6e82c0fdb072ce8eb71a65504617551f0aeb4fea",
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
        "c9a02384593dc6a58a1d8441ddd8d639280d4b81392f62571fda8306432fed97",
        {
            "_IdentityResources.__call__": "e750e0e4ed1c6d7f595953a04b017a6e8b0bb05c168e1378a698e6fb7333c65b",
            "_KeeperNoAdjustment.__call__": "3e420c4790d50efae8c6361c73b2619cbd69ffbf20da52972a2aebaf8d292e37",
            "_annotation_of_arg": "24e69b72cb000029d9a6b7e5cd267374b39f4edc50124d5351b31b205cb8e005",
            "_as_dcegm": "2ca10a678c77149fb07ead2318a61e9c7b73f493bcdc3fc094ac448deb7b48ac",
            "_concatenate_child_resources": "638a9e58733188e3a34c9dd4e008ee5e362062bd5f8056399d9c65eb5102ba1f",
            "_get_child_discrete_actions": "640eb7a6584726f0d4ed282f4af739e3a9b8b0b5dcf624ed36bfa0bac8ae2b20",
            "_get_child_resources": "c861ece713daaf7efdbe02891572557cbca65ee31d572af07ad1d2bc40bb4d96",
            "_get_child_state_name": "cb9222163366917633329c0a33995792076661f5a977b1c8710bef54ffeaa22e",
            "_keeper_no_adjustment_function": "945c759f36a773213f1ec9e4bc8b6d37e97708080fb5bd9d40dc819f4f489bc3",
            "_get_discrete_state_names": "5e13000b375b5b28887fdc58c8fac3c836821a142056d11d41ceec5905ce1f9a",
            "_get_passive_state_names": "917a64af6082e742fa9d5b09b6549adfa5012def4a081d41fb0665bcf39b246d",
            "_get_process_state_names": "9a6bebfbdc09460f33861254bd7a4743c18a0ac4f46766747b4955db0f06552c",
        },
    ),
    "src/_lcm/egm/step.py": (
        "f97dddfd8ce8ab20e63007eff58483d0878154b3cc3deacf9d79069b8fb3a81d",
        {
            "_ComboFeasibility.__call__": "d8ffbdd52d9047ad741b40aab720cc2faf28afa3f511e6d0d29f762300628f2f",
            "_EGMStep.__call__": "c04fd5eb1cee43b4e2bbe185366c124d4de833a92c96ee944f8c4d2f3147a96b",
            "_SolveOneComboOverAxes.__call__": "7cd8c2f2876b9ad97d046173c4f4e60a8a068a57cb7e5e58f723c900f6c678b1",
            "_build_feasibility_function": "2621108c657fc3ee12c69982943c2c5c04686b6ed5ac7e542d669b8269dacfc0",
            "_build_kernel_pieces": "447a51625c3a66c3da3fbef009a8a35fb76e9a236149562c9e4ef377571d0170",
            "_get_egm_step": "2423c20bae890cbca420178d0ad83fada44bcb1079d398fb439b2d6d9aa2a891",
            "_map_combo_product": "db73dc1648073ff752e4c590a3918d84df7293421a425defc2e5f0ea4df23f44",
            "_publish_conditional_combo": "86c88db3d97293271ee6055c552226f2d29b58a3a4f7753cb96640272fb7a2b3",
            "_publish_conditional_product": "d66404ef73c7c1e44f4d064d039361271ca4c044921b97e22ef1f9d68fe4d0a3",
            "_reorder_combo_axes": "9334736bd28f1af3c2307b6ea45e5ad00414b805ad51a59d5cb4a65e182cd4ae",
            "build_egm_step_functions": "7b9dc3ac5d5206ee8e863e0fa08bef36622d9256027a3875953571794aedeea9",
            "compute_egm_carry_length": "d6cc18bc3e4b3bd293d89485fd3436875bc9c81b384f2a9333a56008a0cc780c",
            "_at_one_splayed_combo": "daa4d90049688f1f34585188c45155ab6629774de4141a50b89f5b6d0bd06ddf",
        },
    ),
    "src/_lcm/egm/step_core.py": (
        "7620872b3b56660407c0446a38acbebcd47a7cd0b20c1b8965359defbce8bea9",
        {
            "ResourcesOfState.__call__": "930ce29cc1319698f87318bfc775bb746e1d7b3ba6022d458af8a6eac8a1a48c",
            "_ComputeNode.__call__": "f0b4616f5da7111dcdb309f313b02c5760e51b79b181528f46606ce9f25ace7f",
            "_SolveOneCombo.__call__": "43c64bc95e1ea868510ddfc5b183f20670e9b1e4736548fd4642c124b5b10028",
            "_candidate_supgradient": "3cf3c5fdfe9b951467b4ee92346c1471837da586aa32a13f62b8567a7a5ff768",
            "_compute_constrained_candidates": "2a4b35fb8ba937457ce3c3db623e303e22eb81aaadd287e4d56af7c72cc7434c",
            "_compute_nodes_after_first": "ed04b4b9ab37b8818436830885885ab639bf354f8e20e59d0f9b835b045b9eb4",
            "_compute_nodes_over_savings": "1c3263127f87945ff89c0dd0392db4b6ca9af4ccdeb1dda35aef9d8acbcf7dd6",
            "_conditional_combo_output": "729642160729176e46281f0c1ab23330ea63c6d8976955546e8d7e76e77a353b",
            "_get_compute_node": "fa70b5f870e81da0d4de413c9fd3397a5568c957043ba69577586ce852ea4ecb",
            "_legacy_candidates_with_child_status": "774373394f269c2d83eb8ae4f873cc05141e5e381e7a143704eb1cc25e2cb46f",
            "_publish_V_and_carry_rows": "e2f437a7108a2912070eb00c65401aad1f30d079b58b602c96013bd9562b614f",
            "_refined_rows": "e30dc4426dce664e7958b788b1cc67799a201315a50f98c96aeae12cf19c9c30",
            "_source_construction_status": "f36f594c1486781c1e696543b5cd8e0028f46f2d4d0decc085d3691b6bbbdf61",
            "_with_literal_child_status": "c119a9aa40e96e1ef88fb243e468f8a6c3300f692d0eb3a7ade8110ed07f01c8",
            "bind_cell_floor": "2ddc0f23cc9bb3f3f8ccd2523b8d2846e65d46f428d04b1e1e31c57b549c6717",
            "tile_block_size": "10b554c4914abff538379810b5cfd614a9bf4a7562839b10d1cff0226c998231",
            "_get_solve_one_combo": "5a85e5fa98d4fd065ed085a8fff1a25bdd52495df5333d0d16e27b33972b6739",
            "_assemble_combo_candidates": "8cd0a5e7d083c1d39902f6479adacd902ebfcf59808ff5c2d050ad84f8af5675",
            "_mask_dead_combo_rows": "805fb3ed12a06059110a62538e6bdf26e8b172ab4696b11a468f54e329904def",
        },
    ),
    "src/_lcm/probability.py": (
        "06ed9550031427ff7d40eef5dbba1cdcea166c2ca4ad78f388153c73ef6acc6c",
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
            "probabilities_form_distribution": "2ae7b216e6d9d090ae07f4e51158712dd1864866690028d8e62b207326cb2c0e",
            "regime_mass_is_a_distribution": "63fc9075135ac99f113c04ca813dbaf5e1633f47c456976754c00bddd75cf106",
            "scaled_by_power_of_two": "65b2d069aacf06e8370d0d32fb4a1edcd93f926fb581702f7d97788a22e55ca5",
            "_log_of_nonnegative_bits": "8a010988278d594af83d132dca79942aaaf0c9fd0e47eb84ba57f4198631016e",
            "log_of_nonnegative": "7b44996106c11f5f83f4e50cf0796f50598c27025c1313da5b0a3c36de532535",
            "rescaled_weight_pair": "6584e652dae841bfe7e730f42b33b58ba573f64e346ebe6eedcefb4e4a32f03f",
        },
    ),
    "src/_lcm/solution/dcegm.py": (
        "5aae04bdb9224cb8a367f30bb4f30df47675c3261c58ff91311cb66951f18516",
        {
            "DCEGM.build_period_kernels": "38901380cb1efd865cb01782e9d3d86f35bbaee2ed9af9faa283d551a5a49ca5",
            "_DCEGMPeriodKernel.with_fixed_params": "518076ff33a97fdd8e3bade9524a155bb27d2d7164fbf170b5dc5643fd34fd93",
            "DCEGM.__post_init__": "e845c58a9d990be348eedc31a227633eeb16cef66389870a1d131a96abeaf6f8",
            "_DCEGMArgumentBuilder.__call__": "e659ff9a113ff0525f6a748b07a716111544b0d6565715507f2144acacddec67",
            "_DCEGMPeriodKernel.__call__": "804bbee941fb6b75020a89ab6ca684ad384d7bf4177617bba9465c24d0618199",
            "_DCEGMPeriodKernel.__post_init__": "f4f08bf86418aac3d976d148dbbb7ef2fdfa8bfe9d25f3f05e5ee7fc3eb0688d",
            "_DCEGMPeriodKernel.core_programs": "29cef6b898854a969fbd93d7f5aab7bb4c8529a1bf005826aee4023eb9044f21",
            "_carry_subset": "d12b840b2f7aa463d6102e66d2f74c8b1d2ccba378c76cbffa9990bd787e88c9",
            "_consume_bounded_dcegm_output": "f4e4d3eaeeeefe3856dc98472d2afa045c689dc7982b12faaa4310deaef6378e",
            "_dcegm_output_roles": "a96e6f10cbe80af72b67470e4ba9e5c27cfefb3b2186771cb088ddce9e47cd66",
            "_dcegm_role_template": "43916df665d9bda1a4c47adb9717452a3d3135e50886fe086a4c1aacc1625a46",
            "_dcegm_status_role": "e047a3d5ea33cc7e69eee6b8aa9cda5d2c06753e99c6fb036eb3e11b434de1f8",
            "_dcegm_values_core": "e66e1ebb67beb93eba604e425e9a82d34c7667b7ae8e24d477aa25621aa993de",
            "_fail_if_savings_grid_is_stochastic": "c710e963756b45e576a78b5abb575eca356c5da957bd62427e2f2ff821eb05b5",
            "_stochastic_node_axis": "91f8399fd11c86bc4bccca95b8129dd3df8f3ba1cc7c566706269d196789d41c",
            "_tiled_axes": "91f4fcb04f2ab4d19d96f10c88fbcaef76660669f22ae047cd45fea1366c9ad7",
            "_DCEGMPeriodKernel.retains_current_feasibility": "0059f132b4ab6544f61f0cc0e2d8e781a1c5452e1dc60df731a24bbba702d5ab",
            "_counted_dcegm_output_roles": "b814b6a9f8683479ed4f2a1fdbf3ead0b918929f2073780f143738837a973c39",
            "_strip_nested_feasibility": "3f303e3ed9fb7a09fe9846de45d54bb66c531c06973159bae66b75b9eb925378",
            "_with_nested_feasibility_role": "6c9e79a74bd92d3a360e9a604e85d6cdf6323718020aa30570071532e106bed1",
            "_dcegm_query_slots_and_capabilities": "a2361a2a7ac5618078d4f0ef3a81f61fa173ca783b23634852e7bd11a698cecc",
        },
    ),
    "src/lcm/_solver_api/replay.py": (
        "8542552425f496d5f9f981f903f784bf8ef0aadabcd8a8d2ab535099b0544d8a",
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
        "9aa90421d373093f526fd34707a996611b85d41a4efc6053863dc9fd49d81132",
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
            "nbegm_per_interval_continuation_step_savings": "b71a392e2ce86cd7dd468355b76c92dbe7b488f9d2c9eef24be061203b9bf9c8",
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
        "b27c1af79554b0b33554dc61a563a9e10f323f6cf7479aecc4c5f6ddc8f38fd5",
        {
            "DecoupledTasteShockLookup.__call__": "6f2821b27f4ada679a3ca25ad277bdf565dbad3573e3819cec17f5d8c8e3fb35",
            "DecoupledWithActionParts.__call__": "3e19b6b3598eb3b84e3d260b89a5b73a28400c81ec6c79cc106cf149e945b587",
            "_DecoupledQOverA.__call__": "a50933b410f1067d0b41a99248d64dbbaf5cb7b0091cdc01356f71032aa2ee7f",
            "decoupled_logsum": "7fe9c05bdd5981b614392813874602296365e448053649b1816e5b22d0aa7146",
            "get_decoupled_Q_over_a": "5945c2594a3dd4361b9cfd8e8e94679ac39e06dde0a9ea65398743da41b858e3",
            "get_decoupled_max_Q_over_a": "e42b516470534989416b583430e449553fed4a49e074da52b170212db617e420",
            "household_argmax_and_readout": "76c7dad4b56660cc1e52ba0885d1e78975af23c5a1f33b1166a930d0fc6b50e3",
            "smoothed_profiles": "b196c72d24d53ef0a40f79c63c303f87bfd76b664d83cdb89deb892a49ee64ae",
        },
    ),
    "src/_lcm/utils/counts.py": (
        "17a4e9ebc6d8284ebeb07278c4fce8b374f43eca4902eac7c230eb07355cba9f",
        {
            "add_counts": "db2d0785d6d6da6fb049823981dddeded496da658434ebafe53e74ea612cc389",
            "sum_counts": "8e873a40293d622c4c9ee50d3014a428a0305d2711a9676a5cc9280efe0c498c",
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
        "21d147fe05a322efb69523f77b2801aea394f8fc22a47d5fa6b6fdf7efcbf7d4",
        {
            "PreparedFloorArguments.__call__": "3781c4ce523f3944b5d4880c700bbf3cc0e7e12c545e9644d75bf9cae2d82204",
            "_floor_template": "544b38cee8756a30ed368c42dd6d8ea89087208747db1afecb7e6cdb7197e39d",
            "_tuple_roles": "c2c5c3af5152ee712279109fb217949655b5a596387755841762d6681279f245",
            "fold_executed_summaries": "3bea992c6e24a95a4eaa8266bc17ac8c30f6f8218f6dddcbd5524549c6c38ae1",
            "prepare_nested_inner_kernels": "773a9b55ec83a9c5745faa609d4dab9366e96d8cc7082fdacaab78d0897b7d99",
            "with_keeper_floor": "18376cebc05025eebfd1cdac83a80acc9d1d97dba8d5729cc69a6c8555013bd4",
        },
    ),
    "src/_lcm/egm/finite_negm_query.py": (
        "ce95c2c7c1a2e50c3b7338af2a09648cb5d5d286b46ecf2873b37bd4b28d85eb",
        {
            "_collapse_finite_selection": "d54952a3503a9aa832d3dcf4138fd4fbb4dc0eb7bb2c822aaa31e6e85f7e0bb0",
            "_read_finite_corner_row": "154e4585642371a568af8c784feb41bd67971d9d7cf735c6e70121cca1bca136",
            "_read_finite_native_row": "461552b15ec6b2debcf1b7fcccbe417a193a120121c6c16ef572e00d7cff1ac2",
            "_read_finite_owned_side": "f6a8ae45b87921af882005e25ea6f2060fefd50da0d47c0ab50c0336c76d35dd",
            "_read_finite_resource_gradient": "f7c9953dfbce72e718f73bb826e7051aab38a99227428976dd8aeeff7610abf3",
            "_select_finite_outer_profiles": "dc3057df9bc17ccf01c85ca485e312e5c826026678f42482b7caad13f6fa8098",
            "_single_row_finite_corner_read": "7c076e183ff28b93b05d81bf68dde87277e2818b9f20f706f16e5ab6ec8b04c9",
            "_validate_finite_outer_rows": "d7b4832583c9b348b5f67d5cda50f1167e82601700cbcaafca4b07ed41a1ffca",
            "read_finite_outer_choices": "31696f87620167b1876c2ca7f46ced9b7546834d86016edcd36ffe77797921ff",
            "_finite_outer_publication_inputs": "8176a17c1e3dc287568f9deec6068e68692ba821f742d769a879758daf0840e6",
        },
    ),
    "src/_lcm/egm/nbegm_query.py": (
        "0503c3811af84f40dfcc88c056cda2480cc8f1ed050abfbb74ecc77c7037b89c",
        {
            "NBEGMQuery._read_at_floor_with_summary": "0b36c4af2406fa600d0665663815d62a0546834f07ac0b28d97e96129a033c8a",
            "NBEGMQuery._read_rows": "a4e4b89b0369f2ddc41c21e1bd76370518b174ecb40185effa90a03af35dae96",
            "NBEGMQuery._read_rows_with_counts": "909c399b5fac4f1edfa58e55732f9bef7540c98f41fda6916e9a85507c3639d2",
            "NBEGMQuery._read_rows_without_counts": "aee4c5f0ae5f6f7407b013bac8519b10ac5a3a7878e8b960e5bd28ff2eb474a4",
            "NBEGMQuery.capabilities": "b053cdd58a0485b7dcb861c1a844ddfe8e2ad0557063933ab22d8fee53f85eb6",
            "NBEGMQuery.evaluate_floor": "737ceac7ef4d790a1c3ac24c51942ca27adb8add8f02cdb01125c088a4d050f8",
            "NBEGMQuery.input_names": "a43a2307b21e7537bf258d031aeb8e3dd5a98b8a5880310eb13730619c2d996d",
            "NBEGMQuery.read_choices": "1740c172585279c22c39fe7114db4cb2a84cd1d14c803ef14288d30b94b73a47",
            "NBEGMQuery.read_prepared": "99205db423c5e34ea7bc724ff709119f86042b86da5b6207ffc0b50ba91702c0",
            "NBEGMQuery.read_prepared_with_counts": "3925a4b8820e2ca8fa680a20109ce7f1b22c7ddcb9af60dc35c8c9367374ec74",
            "_read_nb_compact_corner": "5d166f6608becd139e4f63384a74a3045a26e8567a476669814b5ea61a0c6d89",
            "_read_nb_compact_corner_rows": "fe9052be21dff3646b42d48ef41004932de19557dd4b3b1522947f5ea0e262c4",
            "build_nbegm_query": "37909cbe3d918735f80c67c4ed10b5baa363b0bdd89865cf7a0864a127d82718",
            "_read_scalar_nbegm_owned_row": "88ac89fdeb59871fe7daf82d78dcc8db51a2c1b06024c9e63adf313a36bb96ab",
            "_read_scalar_nbegm_owned_row_with_support": "1bcd0694213a0739d3f199fa40cddcfb06ab463917a04053cd097d85b61c458a",
            "_with_scalar_nbegm_linear_value": "65538662a8bb5d4d7e2259a16e6295987894259cc83637975af6e5a0134a62cd",
            "_validate_nbegm_query_recipe": "f662890fd5485a22bb6454acc45095c4b1d1a0da4880a59e65e04f93c42c2431",
        },
    ),
    "src/_lcm/egm/nbegm_query_model.py": (
        "b5e4095cdaa23150fd7aeb3aead35ca91f337c7ad52b0cdc716a9732ef3170b5",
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
        "8a638da1932a1e243282715806bd1d2262905fce0d4e5209f487e891a15107cd",
        {
            "OuterCandidateBank.n_candidates": "a8760c737ea235f9b44a41623e51fb0630aa0b3ec71efb444dec768274e9f447",
            "_stack_leaves": "7fe10133dccd9f90567142a8f66481ca90ca6b85af0de1c1a9cabd70d2a4fdb3",
            "build_outer_candidate_bank": "76403581df8e9b50089362776678aefb38fc7bbde455b03c52cb3922f19bae14",
        },
    ),
    "src/_lcm/solution/negm.py": (
        "79294f8d8894470210050acec402315c41bcace0709d9f546d93a2bcd3c66601",
        {
            "_stack_owned_carry_template": "ff6937da9643a434d593f1c6b922bcd7b7a6e61b64b08fc4f34dad4c8a954efd",
            "_broadcast_over_candidates": "455bdb32bf996b86167c21b74a702b4670c8c4984a8423e9e8e3e0a5fa3373ef",
            "NEGM.build_period_kernels": "9660e0c6f08dbef23edf74348db148057719b4a7c6b34efb196b61878df4764f",
            "_NEGMPeriodKernel.__call__": "7f1cb9f4021eee1b69fddca3833e6b58da94208295897b187ae4cc4d5f6a8b0d",
            "_NEGMPeriodKernel.__post_init__": "77cbbae8ce2950c6dba62ac53cdaa19ba29344310b58c7d787ad7c008ff085f5",
            "_NEGMSweepArgumentBuilder.__call__": "5031765e49dd63ac1c398f497188352a70c37bed3e763c8454384485a877f628",
            "_NestedNodeSolver.__call__": "2ff03e70c062d7feae90dee30a22812754897c87e199ec099e2c907e8b941e65",
            "_build_negm_floor_preparation": "c21c0aca72b76be31914216758693b268431da9cb73625f5cc454bbc8f549457",
            "_count_nested_current_feasibility": "b7969cf0be9e611f4f5bccac39fe6058126517e78129b121d1484c0098863184",
            "_derive_negm_inner_query_model": "9d2db59a57d2f97be8e2a0be3e6d0838ebe32bc0600d92b41d00d09af3564dc3",
            "_durable_values_at": "5f732a155a7e566bfebc0dc445359b95bd33ac80a09237f08d31500b21e739c0",
            "_keeper_with_prepared_floor": "cf0fa47cea19d2b287ca06c27989c620d64a474925a28e0d22f36d03ab5ecce8",
            "_nested_feasibility_programs": "6a747621f7c5912fc884df23e160e8eb514a1636dab14024e48dc43a1d55def2",
            "_nested_outer_sweep_program": "e9840bab64f36910e2e0fea836e77136ba36cb6ae1d0782b91f9744fc8d6ed7a",
            "_nested_tuple_roles": "67d8b94c6f5a98e9558fd731a7b990e673c4b9998637c2d0c8d9c6dac24bcb77",
            "_periodized_function_groups": "41947c985748470afda1a061427ff212cb2c168c2226cc532314365b70ea5953",
            "_run_nested_feasibility_kernel": "4612bad6559dc8bdd0ee7eb8ea14354cdedd1b7777d403b46168cf40a6f4dc83",
            "_stacked_nested_carry_role": "8d55a730864d1d0843cff7948e471a662fd3e389ee9535e16dd5f4cc6657da62",
            "_stacked_nested_carry_roles": "2e7a7fe5b302f507a6ddce10660f07babfb5eb4e18863d971c86725d8e57275f",
            "_with_declared_keeper_reads": "4219d5a314377a0803514346d1d4a0efa238fdae1ef98e6d890287acdb9c25f5",
        },
    ),
    "src/_lcm/solution/nnbegm.py": (
        "59a9a1b288915a2575f539238399c92a67e2be8eaf2bc51c0b636b8ebf661532",
        {
            "NNBEGM.build_period_kernels": "1538fd1573aca0510cc3f69f003133fc88f4e7769ee43533c80d59f96197d93e",
            "_AdaptiveNNBEGMPeriodKernel._solve_outer": "44324c5f52520a039b33f70e4b18da45f4c47e80f37dede2ab99086ee6d76a58",
            "_AdaptiveNodeSolver.__call__": "4e4608bdbfcaa9fcda55624849dbd256c96cc2cd892de361d6fe352dbf071c31",
            "_FiniteNNBEGMPeriodKernel._solve_outer": "ec9ccabda1e49832b70dc787ed34aba30b31fb877a53f7401542429729319372",
            "_NNBEGMPeriodKernel.__call__": "6a48f1a575e11342682adae74bbabbd9f9c6c5c750d224ef35cc4fa0ddb32f5d",
            "_NNBEGMPeriodKernel.__post_init__": "849b84daf6edccf40824230433b594db7e1ca8b3c5e7b7b07033ba1911888c52",
            "_NNBEGMPeriodKernel._solve_adjuster_node": "4de68981d979c3a80c7231ed65df22f59ffb107e48b33a94ab47015452623b51",
            "_NNBEGMPeriodKernel._solve_keeper": "5f73edb7e8090cfdb9e209a904e5e16b85c52363c7086240996137e7e4b10fe1",
            "_NestedArgumentBuilder.__call__": "2ded520888026af7cf37b03af3fd1e495d60bf89425bd056167f46e426a0c6b5",
            "_conditional_nnbegm_banks": "7d40b01eba272c1ed282551357942d3396818bbb5c6185f3915a0fa173737995",
            "_role_carry_reads": "2ae42623939414ffc9ca16a2cedb2363266710e72c3104988e2eb5375216a417",
            "_nnbegm_outer_replay_function": "d14dc58d72da37da4cfba50a078d833062e0fb8474dd05c16e82aa9cadd372f2",
            "_nnbegm_query_period_groups": "755b980a1936aa819d0c4558899e4e7fdfa962605d828bf400de5b010a43b62d",
            "_prepare_nnbegm_query_inner_pair": "a7cfdc4b12dac0ce7999cf61e6098b95ab38ddf55a8b1138eee8c56837816c22",
        },
    ),
    "src/_lcm/egm/upper_envelope/__init__.py": (
        "9d3bd1819ccb1023b060c5f4f8afd232d0e1169c809fe57ed7fb10f4737798bd",
        {
            "_exact_backend": "67d4e78cbd54468f59945c5a757239b1ff8d1889588d74073a3c4ef778f823b6",
        },
    ),
    "src/_lcm/egm/upper_envelope/segment_envelope.py": (
        "c3eb5b8979ff4266687dbb9c718f11f724d22a086ae463a52842f25d491f0039",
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
            "_role_carry_reads",
            "_AdaptiveNodeSolver.__call__",
        ),
        "src/_lcm/solution/dcegm.py": (
            "_counted_dcegm_output_roles",
            "_with_nested_feasibility_role",
            "_DCEGMPeriodKernel.retains_current_feasibility",
            "_strip_nested_feasibility",
        ),
        "src/_lcm/solution/nbegm.py": (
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
    return errors


EXPECTED_FINAL_NESTED_MUTATION_COUNT = 101
EXPECTED_FINAL_NESTED_MUTATION_NAMES_SHA256 = (
    "3f95057c7a07f99e20219ed3bbfe99fc8adf371bc96393056b15c70bff3038b4"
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
        or cls.bases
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
            action_names,
            "return tuple(self.discrete_actions) + tuple(self.continuous_actions)",
        ),
        (
            actions,
            (
                "return MappingProxyType(\n"
                "    dict(self.discrete_actions) | dict(self.continuous_actions)\n"
                ")"
            ),
        ),
        (shapes, "return tuple(len(grid) for grid in self.actions.values())"),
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
        "states_for_state_action_space = {\n"
        "    sn: regime_states[sn] for sn in regime.solution.state_names\n"
        "}\n"
        "_validate_all_states_present(\n"
        "    provided_states=states_for_state_action_space,\n"
        "    required_state_names=set(regime.solution.state_names),\n"
        ")\n"
        "return base.replace(states=MappingProxyType(states_for_state_action_space))"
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


def _exact_member_split(statement: ast.stmt) -> bool:
    """Allow only a split of the trailing member axis, never an action axis."""
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and _target_names(statement.targets[0]) == ("member_Q",)
        and isinstance(statement.value, ast.DictComp)
    ):
        return False
    comp = statement.value
    if not (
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
        and _name(
            node=_keyword(call=node, name="states_actions_params"),
            expected="states_actions_params",
        )
        and {item.arg for item in node.keywords}
        == {"pareto_weights", "states_actions_params"}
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
        and _name(node=_keyword(call=call, name="member_Q"), expected="member_Q")
        and _name(node=_keyword(call=call, name="feasibility"), expected="F_arr")
        and _exact_weights_call(_keyword(call=call, name="weights"))
        and _name(node=_keyword(call=call, name="action_axes"), expected="action_axes")
        and {item.arg for item in call.keywords}
        == {"member_Q", "feasibility", "weights", "action_axes"}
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
                    and _expression_matches(
                        node=statement.value,
                        source="evaluated.output if type(evaluated) is BoundedResult else evaluated",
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
                    == "ArgmaxQOverAFunction[BoundedArgmaxOutput]"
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
            == "dict.fromkeys(action_names, 0)"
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
    dict.fromkeys((*extra_param_names, *pareto_weights.param_names))
)
Q_and_F = productmap(
    func=Q_and_F,
    variables=action_names,
    batch_sizes=dict.fromkeys(action_names, 0),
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
        batch_sizes={name: batch_sizes[name] for name in inner_state_names},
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
        co_mapped_in_axes=MappingProxyType(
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
    dict.fromkeys((*extra_param_names, *pareto_weights.param_names))
)
Q_and_F = productmap(
    func=Q_and_F,
    variables=action_names,
    batch_sizes=dict.fromkeys(action_names, 0),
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
                "MappingProxyType",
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
                "from types import MappingProxyType",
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
                "MappingProxyType": 1,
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
                "internal_inputs: Mapping[str, InternalInputRef] = MappingProxyType({})",
                "host_axis_names: tuple[str, ...] = ()",
                "internal_schedule: tuple[InternalDispatch, ...] = ()",
                "host_buffers: Mapping[str, ShapeDtypePytree] = MappingProxyType({})",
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
                "state_action_space: StateActionSpace | None",
                "next_regime_to_V_arr: Mapping[RegimeName, ValueTemplate]",
                "next_regime_to_continuation: Mapping[RegimeName, ContinuationPayload]",
                "flat_params: Mapping[RegimeName, FlatRegimeParams | FlatEdgeParams]",
                "period: int",
                "ages: TimeAxis | None",
                "edge_regime_to_V_arr: Mapping[RegimeName, ValueTemplate] | None = None",
                "same_period_regime_to_V_arr: Mapping[RegimeName, ValueTemplate] | None = None",
            ),
            methods=("__post_init__",),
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
                "retained_artifact_payload_types: _RetainedArtifactPayloadTypes = MappingProxyType({})",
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
                "arguments: MappingProxyType[ReferenceName, PytreeValue | ShapeDtypePytree]",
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
                "arguments: MappingProxyType[str, ArgumentTree]",
                "static_kwargs: MappingProxyType[str, int]",
                "requirements: CoreExecutionRequirements",
                "output_roles: OutputRoleTree",
                "disposition: CoreExecutionDisposition",
                "donation_candidates: tuple[str, ...]",
                "tile_widths: MappingProxyType[str, int]",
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
    version_assignments = [
        statement
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        and any(
            _target_names(target) == ("_CORE_PROGRAM_VERSION",)
            for target in statement.targets
        )
    ]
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
            "weights: Mapping[str, FloatND | float]",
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
                "_core_programs: Mapping[str, CoreProgram]",
                "landing_checks: tuple[LandingCheck, ...] = field(default=(), metadata={'fingerprint_omit_if_default': True})",
            ),
            methods=(
                "__post_init__",
                "core_programs",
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
            "function: Callable[..., tuple[FloatND, BoolND] | tuple[FloatND, BoolND, ScalarBool] | BoundedResult[tuple[FloatND, BoolND]]]",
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
bounded = evaluated if type(evaluated) is BoundedResult else None
if bounded is not None:
    evaluated = bounded.output
current_iid_invalid = None
if self.current_iid:
    value, empty, invalid = cast('tuple[FloatND, BoolND, ScalarBool]', evaluated)
    current_iid_invalid = jnp.any(invalid)
    evaluated = (value, empty)
value, empty = cast('tuple[FloatND, BoolND]', evaluated)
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
                "tile_widths: MappingProxyType[str, int]",
                "input_transfer_plan: tuple[ResolvedValueTransfer, ...] = ()",
                "internal_input_templates: MappingProxyType[ReferenceName, ShapeDtypePytree] = MappingProxyType({})",
                "transfer_cache: TransferCache | None = None",
                "pending_work: PendingSolveWork | None = field(default=None, compare=False, repr=False)",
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
    assignments = [
        statement
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        and any(_target_names(target) == ("VALUE",) for target in statement.targets)
    ]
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

    version_assignments = [
        statement
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        and any(
            _target_names(target) == ("_VALUE_TRANSFER_VERSION",)
            for target in statement.targets
        )
    ]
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
                "Iterable",
                "Mapping",
                "MappingProxyType",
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
                "from collections.abc import Hashable, Iterable, Mapping",
                "from dataclasses import dataclass, field, fields, is_dataclass, replace",
                "from enum import StrEnum",
                "from types import MappingProxyType",
                "from typing import Protocol, TypedDict, cast, runtime_checkable",
                "import jax",
                "import jax.numpy as jnp",
                "from _lcm.execution.footprint import ArtifactFootprint, layout_footprint, sharding_device_ids",
                "from _lcm.typing import ArgumentTree, DataclassInstance, HostArray, RegimeName, StateName",
                "from lcm.exceptions import ExecutionPlanningError",
                "from lcm.solver_api import ArtifactKey",
            ],
            expected_binding_counts={
                "ArtifactKey": 1,
                "ArtifactFootprint": 1,
                "CoordinateSelection": 1,
                "ExecutionPlanningError": 1,
                "Hashable": 1,
                "Iterable": 1,
                "Mapping": 1,
                "MappingProxyType": 1,
                "Protocol": 1,
                "RegimeName": 1,
                "ResolvedValueTransfer": 1,
                "StrEnum": 1,
                "TransferCache": 1,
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
        "per_agent_decisions": """per_agent_decisions = _build_per_agent_decisions_per_period(
    current_iid_draw_plan=CurrentIIDDrawPlan(bindings=current_iid_bindings)
    if current_iid_bindings
    else None,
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
    current_iid_plans=MappingProxyType({}),
    current_iid_draw_plan=CurrentIIDDrawPlan(bindings=current_iid_bindings)
    if current_iid_bindings
    else None,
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
            Q_and_F_functions=MappingProxyType(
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
                "MappingProxyType",
                "get_argmax_and_max_Q_over_a",
                "build_simulation_programs",
                "attach_gated_simulation_programs",
                "SimulationPhase",
            },
            expected_imports=[
                "from types import MappingProxyType",
                (
                    "from _lcm.engine import EGMPolicyRead, FeasibilityPoolsByPeriod, NBEGMPolicyRead, NNBEGMPolicyRead, Regime, SimulationPhase, SolutionPhase, StateActionSpace, Variables, _fail_if_template_is_misplaced, placed_devices_for_ids"
                ),
                "from _lcm.regime_building.max_Q_over_a import BoundedArgmaxOutput, get_argmax_and_max_Q_over_a",
                "from _lcm.simulation.programs import attach_gated_simulation_programs, build_simulation_programs",
            ],
            expected_binding_counts={
                "MappingProxyType": 1,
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
        SIMULATION_SOURCE: (
            "_simulate_regime_in_period",
            "_execute_finite_replay",
            "simulate",
            "_simulate_agent_chunk",
            "_agent_chunk_periods",
            "_simulate_windows_period_by_period",
            "_finish_chunk",
            "_bind_unit_executor",
            "_lookup_values_from_indices",
            "_read_external_replay",
            "_replay_nnbegm_candidates",
            "_prepare_nnbegm_candidate_bank",
            "_rank_nnbegm_candidate_bank",
            "_initialize_chunk_state",
        ),
        SIMULATION_TRANSITIONS_SOURCE: (
            "calculate_next_states",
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
            "Model._open_entry_allocations",
            # Fixed caller owners flow through both private automatic-solve
            # boundaries without becoming numerical operands or cache keys.
            "Model._solve_from_flat_params",
            "Model._solve_into",
            "Model._solve_compiled",
            "Model._build_external_replay_readers",
            "Model._process_params",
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
        ),
        LCM_TYPING_SOURCE: ("CanonicalArrayWriter.__call__",),
        DTYPES_SOURCE: (
            "canonical_float_dtype",
            "safe_to_int_dtype",
            "safe_to_float_dtype",
        ),
        PARAMS_PROCESSING_SOURCE: (
            "cast_params_to_canonical_dtypes",
            "_cast_shared",
            "_cast_leaves_to_canonical_dtype",
        ),
        SIMULATION_ENTRY_ALLOCATIONS_SOURCE: (
            "SimulationEntryAllocations.snapshot",
            "SimulationEntryAllocations.solve_input_roots",
            "SimulationEntryAllocations.__call__",
            "SimulationEntryAllocations.publish",
            "SimulationEntryAllocations.pad",
            "SimulationEntryAllocations.update_solution",
            "SimulationEntryAllocations.close",
            "_pad_initial_leaf",
            "SimulationEntryAllocations.place_solve_parameters",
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
            "_require_operand_headroom",
            "_required_operand_bytes",
            "_operand_leaves",
            "_paths_below",
            "_place_operand_tree",
            "_place_operand_leaf",
            "agent_operand_sharding",
        ),
        SIMULATION_UNIT_SOURCE: (
            "SimulationUnitExecutor._live",
            "SimulationUnitExecutor.dispatch",
            "SimulationUnitExecutor.close",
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
            "SimulationMemory.__setattr__",
            "SimulationMemory._period_snapshot",
            "SimulationMemory.snapshot",
            "SimulationMemory.budget_snapshot",
            "SimulationMemory.set_chunk_inputs",
            "SimulationMemory.publish",
            "SimulationMemory.replace_outputs",
            "SimulationMemory.set_derived",
            "SimulationMemory.hold",
            "SimulationMemory.before_transfer",
            "SimulationMemory.check_resident",
            "SimulationMemory.run",
            "SimulationMemory.close_unit",
            "run_simulation_operation",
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
            "PeriodSimulationReads.__init__",
            "PeriodSimulationReads.read",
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
            "OwnerLedger.bind",
            "OwnerLedger.measure",
            "OwnerLedger.release",
            "OwnerLedger.release_prefix",
            "OwnerLedger.clear",
            "OwnerLedger.bump",
            "OwnerLedger.union",
            "OwnerLedger._extend",
            "OwnerLedger._invalidate",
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
            "_accepted_arg_names",
            "_role_code",
            "population_call",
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
            "_RetainedBuffers.collect",
            "_RetainedBuffers.collect_lazy",
            "_RetainedBuffers.collect_authority",
            "_RetainedBuffers.collect_reader",
            "_unsupported",
        ),
        SCHEDULER_SOURCE: (
            "buffer_identity",
            "shard_identities",
            "shares_a_buffer",
            "BufferRegistry.__init__",
            "BufferRegistry.declare_not_produced",
            "BufferRegistry.declare_passed_through",
            "BufferRegistry.is_not_produced",
            "BufferRegistry.register",
            "BufferRegistry.artifacts_sharing",
            "BufferRegistry.forget",
            "BufferRegistry.forget_identity",
            "BufferRegistry._prune_dead_declarations",
            "release_closed_artifacts",
            "_one_delete_per_shared_buffer",
            "plan_period_waves",
            "replace_leaf_by_identity",
            "PeriodTransferCache.__init__",
            "PeriodTransferCache.get",
            "PeriodTransferCache.put",
            "PeriodTransferCache.commit_consumer",
            "PeriodTransferCache.__len__",
            "_add_declaring_array",
            "_keep_live_declaring_arrays",
        ),
        LIVENESS_SOURCE: (
            "PlannedInputLiveness.__init__",
            "PlannedInputLiveness.pending_dispatches",
            "PlannedInputLiveness.remaining_counts",
            "PlannedInputLiveness.retained_artifacts",
            "PlannedInputLiveness.aliases",
            "PlannedInputLiveness.accesses_of",
            "PlannedInputLiveness.is_known",
            "PlannedInputLiveness.is_retained",
            "PlannedInputLiveness.is_pinned",
            "PlannedInputLiveness.alias_group",
            "PlannedInputLiveness.is_release_eligible",
            "PlannedInputLiveness.has_sole_remaining_consumer",
            "PlannedInputLiveness.commit_successful_dispatch",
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
        "physical = _evaluate_admitted_transition_producer(\n                function=transform, arguments=arguments, memory=memory\n            )",
        "physical = transform(**arguments)",
    ),
    "simulation_adapter:initial_physical_output_hold_omitted": (
        INITIAL_CONDITIONS_SOURCE,
        "            memory.hold(tree=physical)\n",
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
        SIMULATION_UNIT_SOURCE,
        "        return result",
        "        return candidate_filter(result)",
    ),
    "simulation_adapter:host_arguments_changed": (
        SIMULATION_HOST_SOURCE,
        "result = plan.compiled.executable(**placed)",
        "result = plan.compiled.executable(**candidate_filter(placed))",
    ),
    "simulation_adapter:host_result_changed": (
        SIMULATION_MEMORY_SOURCE,
        "        return result",
        "        return candidate_filter(result)",
    ),
    "simulation_adapter:decision_value_changed": (
        SIMULATION_PERIOD_INPUTS_SOURCE,
        'entries[cast("str", read.source.path[0])] = array',
        'entries[cast("str", read.source.path[0])] = candidate_filter(array)',
    ),
    "simulation_adapter:replay_payload_changed": (
        SIMULATION_REPLAY_INPUTS_SOURCE,
        "self.snapshot, artifacts=MappingProxyType(payloads)",
        "self.snapshot, artifacts=MappingProxyType(candidate_filter(payloads))",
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
        "        return self._arrays.get(key)",
        "        return candidate_filter(self._arrays.get(key))",
    ),
    "simulation_adapter:live_read_released_early": (
        LIVENESS_SOURCE,
        "            self._remaining_by_artifact[artifact] -= 1",
        "            self._remaining_by_artifact[artifact] = 0",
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
        "src/_lcm/simulation/simulate.py": (
            "simulate",
            "_simulate_regime_in_period",
            "_execute_finite_replay",
        ),
        "src/lcm/model.py": (
            "_validate_sharded_state_capability",
            "_supports_continuous_sharding_vocabulary",
            "_supports_unsharded_continuous_process",
            "Model.__init__",
            "Model.simulate",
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
            "_EagerCore.__call__",
            "_EagerCore.place_operand",
            "_EagerCore._typed_sharding",
            "_EagerPlacement.internal",
            "_EagerPlacement.__call__",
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
            "_MaterializedCopies.__call__",
            "_MaterializedCopies.close",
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
            "PeriodTransferCache.__init__",
            "PeriodTransferCache.commit_consumer",
        ),
        "src/_lcm/solution/backward_induction.py": (
            "_period_transfer_scratch_reservations",
            "_continuous_value_replica_required",
            "solve",
            "_cores_with_transfer_cache",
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
            "NativeValueMaterializer.require_entry",
            "NativeValueMaterializer.__call__",
        ),
        NATIVE_ARCHIVE_SOURCE: (
            "_LazyHdf5Entry._materialize",
            "_read_and_verify_leaves",
            "_require_local_group",
            "_require_local_dataset",
            "_array_checksum",
            "_array_checksum_from_leaf_metadata",
            "_to_jax_without_narrowing",
        ),
        COMBINED_ABSTRACT_PROGRAM_INPUTS_SOURCE: (
            "abstract_program_inputs",
            "_OperandDescriptor.__call__",
            "_identity",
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
            "_ArrayCopier.__call__",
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
            "_admit_value_entry",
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
            "SimulationEntryAllocations.copy_solution_leaf",
            "SimulationEntryAllocations.release_foreign_copies",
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
            "_CarrierWriter.__call__",
            "_build_admitted_initial_states",
            "_cast_carrier",
            "_fill_carrier",
            "_initial_own_member",
            "build_initial_states",
            "trim_pad_from_raw_results",
        ),
        "src/_lcm/simulation/memory.py": (
            "SimulationMemory.__setattr__",
            "SimulationMemory._period_snapshot",
            "SimulationMemory.__post_init__",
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
        # derivations are one corridor.
        STRUCTURAL_BLUEPRINTS_SOURCE: (
            "StructuralBlueprintCache.__init__",
            "StructuralBlueprintCache.get",
            "StructuralBlueprintCache.put",
            "StructuralBlueprintCache.values",
            "StructuralBlueprintCache.__len__",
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
        BOUND_NORMALIZATION_SOURCE: ("_as_condition",),
        USER_REGIME_BOUND_SOURCE: (
            "Regime.decomposed_functions",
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
        or imports
        != ["from typing import TYPE_CHECKING, Literal, cast, no_type_check, overload"]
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
        "src/_lcm/solution/feasibility.py": ("BoundInputStatus.__reduce__",),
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
            "_EGMArgumentBuilder._retains_regime_mass",
            "_EGMPeriodKernel.__post_init__",
            "_EGMPeriodKernel.core_programs",
            "_EGMPeriodKernel.with_fixed_params",
            "_build_one_asset_carry_template",
            "_one_sided_boundary_savings_targets",
            "guard_regime_mass",
        ),
        "src/_lcm/solution/feasibility.py": (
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
    names=("NBEGM.declare_continuation_reads", "_with_ride_marginal_reads"),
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
                "programs: tuple[CoreProgram, ...]",
                "layouts: MappingProxyType[_CoreTriple, ResolvedOutputLayout]",
                "resolved_programs: MappingProxyType[_CoreCandidate, ResolvedCoreProgram]",
                "internal_templates: MappingProxyType[_CoreCandidate, Mapping[ReferenceName, ShapeDtypePytree]]",
                "frontiers: MappingProxyType[_CoreTriple, _CoreFrontier]",
                "frontier_lengths: MappingProxyType[_CoreTriple, int]",
                "transfer_consumers: MappingProxyType[_ConsumerKey, frozenset[_CoreTriple]]",
                "representative_metadata: MappingProxyType[_CoreTriple, _ProgramExecutionMetadata]",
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
                "(retained_input_arrays, tuple((space.states, space.discrete_actions, space.continuous_actions) for space in base_state_action_spaces.values()))"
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
        expected = "d91fb23281cc4ad3b480e8df699103e481a8d28238775b008d63d1244fd6e037"
        if len(corridors) != 1 or _statements_ast_sha256(corridors[0]) != expected:
            errors.append(
                "backward output-layout transport: solve publication corridor changed"
            )
    return errors


_TERMINAL_OUTPUT_WRAPPER_PINS = _callable_pins(
    source=PROCESSING_SOURCE,
    names=(
        "_TerminalCarryPeriodKernel.core_programs",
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
        ),
        methods=(
            "core_programs",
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
        states_actions_params=states_actions_params,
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
        states_actions_params=cast("QAndFKwargs", states_actions_params),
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

    constants = [
        statement
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        and any(
            _target_names(target) == ("TASTE_SHOCK_SCALE_PARAM",)
            for target in statement.targets
        )
    ]
    if not (
        len(constants) == 1
        and isinstance(constants[0].value, ast.Constant)
        and constants[0].value.value == "taste_shocks__scale"
    ):
        errors.append("taste noise: taste-shock scale parameter binding changed")

    if any(
        isinstance(statement, ast.Assign | ast.AnnAssign | ast.AugAssign)
        and {
            "cast",
            "draw_taste_shock_noise",
            "functools",
            "jax",
            "jnp",
            "math",
            "range",
            "tuple",
            "EULER_GAMMA",
        }
        & _assigned_names(statement)
        for statement in tree.body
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
    gamma = [
        statement
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        and any(
            _target_names(target) == ("EULER_GAMMA",) for target in statement.targets
        )
    ]
    if not (
        len(gamma) == 1
        and isinstance(gamma[0].value, ast.Constant)
        and gamma[0].value.value == 0.5772156649015329
    ):
        errors.append("logsum reducer: Euler-Gamma centering constant changed")
    if any(
        isinstance(statement, ast.Assign | ast.AnnAssign | ast.AugAssign)
        and {"logsum_and_softmax", "jax", "jnp", "logsumexp"}
        & _assigned_names(statement)
        for statement in tree.body
    ):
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
    refusal_wiring = [
        statement
        for statement in tree.body
        if isinstance(statement, ast.Assign | ast.AnnAssign | ast.AugAssign)
        and "_paired_max_no_derivative" in _assigned_names(statement)
    ]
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
    lexicographic_wiring = [
        statement
        for statement in tree.body
        if isinstance(statement, ast.Assign | ast.AnnAssign | ast.AugAssign)
        and "_lexicographic_max_no_derivative" in _assigned_names(statement)
    ]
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
    no_id = [
        statement
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        and any(_target_names(target) == ("NO_ID",) for target in statement.targets)
    ]
    if not (
        len(no_id) == 1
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

    if any(
        isinstance(statement, ast.Assign | ast.AnnAssign | ast.AugAssign)
        and {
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
        }
        & _assigned_names(statement)
        for statement in tree.body
    ):
        errors.append("argmax reducer: module-level rebinding is not allowlisted")
    return errors


def _collective_reducer_errors(tree: ast.Module) -> list[str]:
    """Certify collective scalarization, argmax, delegation, and layout exactly."""
    errors: list[str] = []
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
            ("member_Q", "feasibility", "weights", "action_axes"),
            "argmax/readout",
        ),
        (
            readout_node,
            ("member_Q", "feasibility", "weights", "action_axes"),
            "readout delegation",
        ),
        (weighted, ("member_Q", "weights"), "weighted scalarization"),
        (layout, ("a", "action_axes"), "action layout"),
    )
    for node, names, label in signatures:
        if not _keyword_only_signature(node=node, names=names):
            errors.append(f"collective reducer: {label} signature changed")

    expected_argmax = r"""if not member_Q:
    msg = "collective_argmax_and_readout requires at least one member."
    raise ValueError(msg)
if set(member_Q) != set(weights):
    msg = (
        "member_Q and weights must have identical keys; got "
        f"{sorted(member_Q)} vs {sorted(weights)}."
    )
    raise ValueError(msg)
objective = _weighted_sum(member_Q=member_Q, weights=weights)
feasible = _actions_last(
    a=jnp.broadcast_to(feasibility, objective.shape), action_axes=action_axes
)
if not action_axes:
    undefined = feasible[..., 0] & jnp.isnan(objective)
    dissolution = ~feasible[..., 0]
    values = {
        name: jnp.where(undefined, jnp.nan, jnp.where(dissolution, -jnp.inf, q))
        for name, q in member_Q.items()
    }
    return jnp.zeros(objective.shape, dtype=jnp.int32), values, dissolution
objective = _actions_last(a=objective, action_axes=action_axes)
(_, *best), argmax_flat, undefined = max_lexicographic_and_smallest_id(
    values=(
        objective,
        *(_actions_last(a=q, action_axes=action_axes) for q in member_Q.values()),
    ),
    ids=jnp.broadcast_to(
        jnp.arange(objective.shape[-1], dtype=jnp.int32), objective.shape
    ),
    where=feasible,
)
dissolution = argmax_flat == NO_ID
values = {
    name: jnp.where(undefined, jnp.nan, jnp.where(dissolution, -jnp.inf, value))
    for name, value in zip(member_Q, best, strict=True)
}
return jnp.where(undefined | dissolution, 0, argmax_flat), values, dissolution
"""
    expected_readout = r"""_argmax_flat, values, dissolution = collective_argmax_and_readout(
    member_Q=member_Q,
    feasibility=feasibility,
    weights=weights,
    action_axes=action_axes,
)
return values, dissolution
"""
    expected_weighted = r"""names = list(member_Q)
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

    if any(
        isinstance(statement, ast.Assign | ast.AnnAssign | ast.AugAssign)
        and {
            "collective_argmax_and_readout",
            "collective_readout",
            "_weighted_sum",
            "_actions_last",
            "max_lexicographic_and_smallest_id",
        }
        & _assigned_names(statement)
        for statement in tree.body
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
at_choice = values_from_tie_keys(keys=keys, weights=weights)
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
    if any(
        isinstance(statement, ast.Assign | ast.AnnAssign | ast.AugAssign)
        and {
            "decider_choice",
            "decider_smoothed_readout",
            "decider_expected_values",
            "logsum_and_softmax",
        }
        & _assigned_names(statement)
        for statement in tree.body
    ) or any(
        isinstance(statement, ast.Assign | ast.AnnAssign | ast.AugAssign)
        and {"member_tie_keys", "values_from_tie_keys", "_sole_decider"}
        & _assigned_names(statement)
        for statement in tree.body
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
        ),
        "src/_lcm/solution/backward_induction.py": ("solve",),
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
            "frame = self.plan.realise(keys=keys, group_params=group_params, arguments=arguments, overrides={name: BaseInnovations(values=cast('FloatND', item.values)) if item.kind == 'base' else PhysicalValues(values=cast('FloatND | IntND', item.values)) for name, item in overrides.items()}, override_active={name: cast('BoolND', item.active) for name, item in overrides.items()})",
        ),
        (
            _CURRENT_IID_SOURCE,
            "_CurrentIIDDraw.__call__",
            "physical, valid = frame.physical, frame.valid",
        ),
        (
            PROCESSING_SOURCE,
            "_build_per_agent_decisions_per_period",
            "if current_iid_draw_plan is not None:\n    built[q_id] = current_iid_draw_plan.wrap(built[q_id])",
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
            "return index, value, dict(physical), ~valid",
        ),
        (
            FEASIBILITY_SOURCE,
            "CountedGridSearch.__call__",
            "if self.current_iid:\n    value, empty, invalid = cast('tuple[FloatND, BoolND, ScalarBool]', evaluated)\n    current_iid_invalid = jnp.any(invalid)\n    evaluated = (value, empty)",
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
            parsed[relative] = ast.parse(
                path.read_text(encoding="utf-8"), filename=str(path)
            )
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
        'evaluated=evaluated, output=cast("MaxOutput", (values, dissolution))',
        'evaluated=evaluated, output=cast("MaxOutput", (-values, dissolution))',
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
        "    owner.before(devices=devices)",
        "    owner.before(devices=frozenset())",
    ),
    "eager_core:planned_operand_placement_bypassed": (
        "src/_lcm/execution/eager_core.py",
        (
            "            placed = jax.tree.map(\n                placement,"
            "\n                {\n                    name: value\n        "
            "            for name, value in arguments.items()\n            "
            "        if name not in self.internal_input_templates\n        "
            "        },\n                dict(self.arguments),\n           "
            " )\n            placed.update(\n                jax.tree.map("
            "\n                    placement.internal,\n                   "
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
        "add_bytes(target=self.unit, source=payload_bytes(tree=executable.out_info))",
        "add_bytes(target=self.unit, source={})",
    ),
    "chunk_profiles:action_decoder_profile_omitted": (
        "src/_lcm/simulation/chunk_profiles.py",
        (
            '"A decision chunk profile omitted its action decoder."\n'
            "                    )\n"
            "                actions = inventory.compiled(\n"
            '                    name="_lookup_values_from_indices",\n'
            "                    executable=decoder.executable,"
        ),
        (
            '"A decision chunk profile omitted its action decoder."\n'
            "                    )\n"
            "                actions = inventory.compiled(\n"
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
        "states = {state: current[state] for state in base.states}",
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
        "counts_host = counts_factory()",
        "counts_host = []",
    ),
    "foreign_authority:copy_admission_bypassed": (
        "src/lcm/_solver_api/authority.py",
        "else array_copier(leaf=leaf, label=label)",
        "else jax.numpy.array(leaf, copy=True)",
    ),
    "foreign_entry:canonical_copy_dependency_omitted": (
        "src/lcm/_solver_api/entries.py",
        'value=source, label="Solution value", array_copier=array_copier',
        'value=source, label="Solution value", array_copier=None',
    ),
    "foreign_store:copy_constructor_dependency_omitted": (
        "src/lcm/_solver_api/stores.py",
        "store._initialize(array_copier=array_copier)",
        "store._initialize(array_copier=None)",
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
            "context.sharded_state_names\n"
            "        or kernel.statics.co_map_state_names\n"
            "        or kernel.stateful_targets != frozenset({kernel.regime_name})"
        ),
        "False",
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
        (
            "memory_by_lowering_key[key].reservation_bytes\n"
            "                        + variant_residency[key]"
        ),
        "memory_by_lowering_key[key].reservation_bytes",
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
        "            type(entry) is not _LazyHdf5Entry",
        "            False and type(entry) is not _LazyHdf5Entry",
    ),
    "native_values:upload_writer_omitted": (
        "src/_lcm/solution/native_values.py",
        "            array_writer=self.array_writer,",
        "            array_writer=None,",
    ),
    "native_values:first_detached_copy_borrowed": (
        "src/_lcm/persistence/solution.py",
        "            return _copy_artifact_array_leaf(\n                leaf=cached.leaves[0],\n                label=self.label,\n                array_copier=array_copier,\n            )",
        "            return cached.leaves[0]",
    ),
    "native_values:second_detached_copy_borrowed": (
        "src/lcm/_solver_api/stores.py",
        "                else _copy_solution_value(\n                    value=value, label=label, array_copier=array_copier\n                )",
        "                else value",
    ),
    "native_values:store_loader_forwarding_omitted": (
        "src/lcm/_solver_api/stores.py",
        "                            value_materializer=value_materializer,",
        "                            value_materializer=None,",
    ),
    "native_values:materialization_precedes_metadata_validation": (
        "src/lcm/model.py",
        "            solution=solution, array_copier=array_copier, native_values=native_values\n        )\n        metadata = solution.metadata",
        "            solution=solution, array_copier=array_copier, native_values=native_values\n        )\n        solution.values._materialize_with_copy(\n            array_copier=array_copier, value_materializer=native_values\n        )\n        metadata = solution.metadata",
    ),
    "native_values:first_load_serialization_omitted": (
        "src/_lcm/persistence/solution.py",
        "        with self._cache.materialization_lock:",
        "        with threading.Lock():",
    ),
    "native_values:observation_lock_spans_upload": (
        "src/_lcm/persistence/solution.py",
        (
            "                private_leaves = tuple(\n"
            "                    _to_jax_without_narrowing(\n"
            "                        array=array,\n"
            '                        label=f"{self.label} leaf {index}",\n'
            "                        array_writer=array_writer,\n"
            "                    )\n"
            "                    for index, array in enumerate(arrays)\n"
            "                )"
        ),
        (
            "                with self._cache.lock:\n"
            "                    private_leaves = tuple(\n"
            "                        _to_jax_without_narrowing(\n"
            "                            array=array,\n"
            '                            label=f"{self.label} leaf {index}",\n'
            "                            array_writer=array_writer,\n"
            "                        )\n"
            "                        for index, array in enumerate(arrays)\n"
            "                    )"
        ),
    ),
    "native_values:upload_readiness_omitted": (
        "src/_lcm/persistence/solution.py",
        "        result.block_until_ready()",
        "        pass  # publish without upload completion",
    ),
    "native_values:checksum_ignored": (
        "src/_lcm/persistence/solution.py",
        '            if actual != str(leaf["sha256"]):',
        '            if False and actual != str(leaf["sha256"]):',
    ),
    "native_values:preupload_dtype_check_omitted": (
        "src/_lcm/persistence/solution.py",
        "        if target_dtype != array.dtype:",
        "        if False and target_dtype != array.dtype:",
    ),
    "native_values:preparation_source_budget_omitted": (
        "src/_lcm/simulation/chunk_admission.py",
        "        live=inputs,\n    )\n    memory = SimulationMemory(",
        (
            "        live=DeviceBufferFootprint(spans=MappingProxyType({})),\n"
            "    )\n"
            "    memory = SimulationMemory("
        ),
    ),
    "native_values:live_source_budget_omitted": (
        "src/_lcm/simulation/simulate.py",
        "                    live=inputs,\n                ),\n                inputs=inputs,",
        (
            "                    live=DeviceBufferFootprint(spans=MappingProxyType({})),\n"
            "                ),\n"
            "                inputs=inputs,"
        ),
    ),
    "native_values:host_receives_accelerator_ceiling": (
        "src/_lcm/simulation/residency.py",
        "if spans and device.platform in platforms",
        "if spans",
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
        "MappingProxyType({**self.decision, **self.type_local_decision})",
        "MappingProxyType({**self.type_local_decision, **self.decision})",
    ),
    "type_local_decision:reducer_reads_ordinary_q_and_f": (
        PROCESSING_SOURCE,
        "        Q_and_F_functions=type_local_Q_and_F_functions,\n        has_taste_shocks",
        "        Q_and_F_functions=Q_and_F_functions,\n        has_taste_shocks",
    ),
    "structural_blueprint:cache_hit_ignores_key": (
        STRUCTURAL_BLUEPRINTS_SOURCE,
        "            blueprint = self._entries.get(key)\n",
        "            blueprint = next(reversed(self._entries.values()), None)\n",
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
            "SolutionPhase.resolve_process_grids",
            "SolutionPhase.state_action_space",
            "resolve_phase_process_grids",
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
            "SimulationEntryAllocations.__post_init__",
            "SimulationEntryAllocations.snapshot",
            "SimulationEntryAllocations.solve_input_roots",
            "SimulationEntryAllocations.close",
            "_EntryFootprint.__call__",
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
            "_own_transition_outputs",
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
            "SimulationProcessGrids.seal",
            "SimulationProcessGrids.close",
            "SimulationProcessGrids._produce",
            "SimulationProcessGrids.snapshot",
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
        "MappingProxyType({name: value for name, value in kwargs.items() if name not in self.variables})",
        "MappingProxyType({})",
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
        "src/_lcm/simulation/action_grids.py": (
            "PreflightActionGrids.resolve",
            "PreflightActionGrids.close",
        ),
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
        "self.memory is None",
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
        "self.memory.set_derived(retained_arrays)",
        "None",
        1,
    ),
    "action_grid:cumulative_publication_omitted": (
        "src/_lcm/simulation/action_grids.py",
        "PreflightActionGrids.resolve",
        "expression",
        "self.memory.publish(tree=(grids, flat))",
        "None",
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
    "action_grid:exit_cleanup_omitted": (
        "src/_lcm/simulation/initial_conditions.py",
        "validate_simulation_inputs",
        "expression",
        (
            "contextlib.closing("
            "PreflightActionGrids(memory=memory, build=_build_flat_action_grid))"
        ),
        (
            "contextlib.nullcontext("
            "PreflightActionGrids(memory=memory, build=_build_flat_action_grid))"
        ),
        1,
    ),
    "action_grid:binding_release_omitted": (
        "src/_lcm/simulation/action_grids.py",
        "PreflightActionGrids.close",
        "expression",
        "self.bindings.clear()",
        "None",
        1,
    ),
    "action_grid:publication_release_omitted": (
        "src/_lcm/simulation/action_grids.py",
        "PreflightActionGrids.close",
        "expression",
        "self.memory.replace_outputs(tree=())",
        "None",
        1,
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

EXPECTED_ACTION_GRID_MUTATION_COUNT = 10
EXPECTED_ACTION_GRID_MUTATION_NAMES_SHA256 = (
    "7e488a937dac3679ca20bb050837c968cd491e53f431ddea0ffab388a2d19d50"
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
        "resolve_phase_process_grids",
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
        "resolve_phase_process_grids",
        "expression",
        "jax.sharding.make_single_device_sharding(devices[0])",
        "jax.sharding.make_single_device_sharding(jax.devices()[0])",
        1,
    ),
    "uniform_grid:layout_identity_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.__call__",
        "expression",
        "(spec.n_points, required, tuple((name, _parameter_bytes(value)) for name, value in sorted(complete.items())))",
        "(spec.n_points, tuple((name, _parameter_bytes(value)) for name, value in sorted(complete.items())))",
        1,
    ),
    "uniform_grid:support_extent_identity_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.__call__",
        "expression",
        "(spec.n_points, required, tuple((name, _parameter_bytes(value)) for name, value in sorted(complete.items())))",
        "(required, tuple((name, _parameter_bytes(value)) for name, value in sorted(complete.items())))",
        1,
    ),
    "uniform_grid:foreign_owner_budget_omitted": (
        EAGER_STAGE_SOURCE,
        "run_eager_stage",
        "expression",
        "tuple(dict.fromkeys((*devices, *current.spans)))",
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
        "SimulationProcessGrids.__call__",
        "expression",
        "self.sealed",
        "False",
        1,
    ),
    "uniform_grid:binding_owner_not_retained": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.__call__",
        "expression",
        "MappingProxyType(dict(parameters))",
        "MappingProxyType({})",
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
        "SimulationProcessGrids.snapshot",
        "expression",
        "self.live_footprint()",
        "DeviceBufferFootprint(spans=MappingProxyType({}))",
        1,
    ),
    "uniform_grid:grid_cleanup_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.close",
        "expression",
        "self.grids.clear()",
        "None",
        1,
    ),
    "uniform_grid:binding_cleanup_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.close",
        "expression",
        "self.bindings.clear()",
        "None",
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
        "np.asarray(value, dtype=canonical_float_dtype())",
        "np.asarray(value + 1, dtype=canonical_float_dtype())",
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
    "uniform_grid:failure_lifetime_cycle": (
        SIMULATION_ENTRY_ALLOCATIONS_SOURCE,
        "SimulationEntryAllocations.__post_init__",
        "expression",
        "_EntryFootprint(owner=weakref.ref(self))",
        "self.snapshot",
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
        MODEL_SOURCE,
        "Model.simulate",
        "expression",
        "process_grid_resolver.seal()",
        "None",
        1,
    ),
    "uniform_grid:engine_scope_broadened": (
        ENGINE_SOURCE,
        "resolve_phase_process_grids",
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
        "SimulationProcessGrids.__call__",
        "expression",
        "_normal_fixed_identity(spec)",
        "()",
        1,
    ),
    "normal_grid:weak_array_identity_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.__call__",
        "expression",
        "getattr(value, 'weak_type', False)",
        "False",
        1,
    ),
    "normal_grid:weak_host_identity_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.__call__",
        "expression",
        "type(value) is float",
        "False",
        1,
    ),
    "normal_grid:temporary_roots_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.array_roots",
        "expression",
        "tuple(self.temporary_roots)",
        "()",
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
        "self.temporary_roots.append(placed)",
        "None",
        1,
    ),
    "normal_grid:offset_owner_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids._produce_normal",
        "expression",
        "self.temporary_roots.append(offset)",
        "None",
        1,
    ),
    "normal_grid:endpoint_owner_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids._produce_normal",
        "expression",
        "self.temporary_roots.append(value)",
        "None",
        1,
    ),
    "normal_grid:failure_cleanup_omitted": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids._produce_normal",
        "expression",
        "self.temporary_roots.clear()",
        "None",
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
        "MappingProxyType({'n_points': n_points, 'stage': stage})",
        "MappingProxyType({'n_points': n_points})",
        1,
    ),
    "normal_grid:stage_admission_bypassed": (
        UNIFORM_PROCESS_GRID_SOURCE,
        "SimulationProcessGrids.__call__",
        "expression",
        "self._produce_normal(parameters=complete, n_points=spec.n_points, required=required)",
        "spec.compute_gridpoints(**complete)",
        1,
    ),
}

EXPECTED_NORMAL_PROCESS_MUTATION_COUNT = 17
EXPECTED_NORMAL_PROCESS_MUTATION_NAMES_SHA256 = (
    "98d86363f29e07e87e17d9a38e3460dab4aaac4bf75d9ff9dfb7d86c55ae1dfe"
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
        9,
    ),
    "feasibility:joint_admission_bypassed": (
        INITIAL_CONDITIONS_SOURCE,
        "_batched_feasibility_check",
        "expression",
        "memory is not None",
        "False",
        1,
    ),
    "feasibility:constant_admission_bypassed": (
        INITIAL_CONDITIONS_SOURCE,
        "_evaluate_constant_feasibility",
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
        "dict(placed)",
        "{}",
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
        "memory.hold(tree=result)",
        "None",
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
        "memory_by_lowering_key[lowering_key].reservation_bytes + resident",
        "memory_by_lowering_key[lowering_key].peak_bytes + resident",
        1,
    ),
    "allocation_reservation:donation_variant_peak_only": (
        BACKWARD_INDUCTION_SOURCE,
        "_compile_all_functions",
        "expression",
        "memory_by_lowering_key[key].reservation_bytes + variant_residency[key]",
        "memory_by_lowering_key[key].peak_bytes + variant_residency[key]",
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
    "allocation_reservation:runtime_peak_only": (
        SIMULATION_RUNTIME_SOURCE,
        "_with_compiler_memory",
        "expression",
        (
            "compiler_memory_reservation("
            "compiled=cast('jax.stages.Compiled', compiled.executable), "
            "widths=compiled.widths)"
        ),
        (
            "compiler_peak_bytes("
            "compiled=cast('jax.stages.Compiled', compiled.executable), "
            "widths=compiled.widths)"
        ),
        1,
    ),
}

EXPECTED_ALLOCATION_RESERVATION_MUTATION_COUNT = 14
EXPECTED_ALLOCATION_RESERVATION_MUTATION_NAMES_SHA256 = (
    "e2c9b6ce3ec5e2abd7e258aa9fcbe24deff0f3dfa1c46ce940f2c7f25f0ded03"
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
        (
            "_arguments_named(arguments=states_actions_params, "
            "names=self.q_and_f_arg_names)"
        ),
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
        "reduce_query_input_status(statuses=(status,), active=activity)",
        (
            "reduce_query_input_status(statuses=(status,), active=jnp.one"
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


EXPECTED_S03_SCALAR_MUTATION_COUNT = 61
EXPECTED_S03_SCALAR_MUTATION_NAMES_SHA256 = (
    "e9939b3fb85a491354719d090d0bc35479c698660f18da1552c176e49736afd2"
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
    process_iid_source = (root / PROCESS_IID_SOURCE).read_text(encoding="utf-8")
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
            old="            period_kernels=MappingProxyType(result),",
            new="            period_kernels=MappingProxyType({}),",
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
            marker="    def core_programs(self) -> Mapping[str, CoreProgram]:",
            insertion=(
                "    def cores(self) -> Mapping[str, Callable]:\n"
                '        return MappingProxyType({"main": '
                'self._core_programs["main"].function})\n\n'
            ),
            occurrence=1,
        ),
        "native_graph:duplicate_legacy_builder_authority": _insert_before_nth(
            text=grid_source,
            marker="    def core_programs(self) -> Mapping[str, CoreProgram]:",
            insertion=(
                "    def build_lower_args(self, *, core_key: str, **kwargs: object) "
                "-> Mapping[str, object]:\n"
                "        return kwargs\n\n"
            ),
            occurrence=1,
        ),
        "native_graph:duplicate_core_authority": _insert_before_nth(
            text=grid_source,
            marker="    def core_programs(self) -> Mapping[str, CoreProgram]:",
            insertion=(
                "    @property\n"
                "    def core(self) -> Callable:\n"
                '        return self._core_programs["main"].function\n\n'
            ),
            occurrence=1,
        ),
        "native_graph:duplicate_unwrapped_core_authority": _insert_before_nth(
            text=grid_source,
            marker="    def core_programs(self) -> Mapping[str, CoreProgram]:",
            insertion=(
                "    @property\n"
                "    def unwrapped_core(self) -> Callable:\n"
                '        return self._core_programs["main"].function\n\n'
            ),
            occurrence=1,
        ),
        "native_graph:duplicate_streamed_core_authority": _insert_before_nth(
            text=grid_source,
            marker="    def core_programs(self) -> Mapping[str, CoreProgram]:",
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
            old='_core_programs=MappingProxyType({"main": program})',
            new='_core_programs=MappingProxyType({"alternate": program})',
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
                "            value=V_arr,\n"
                "            current_iid_invalid=current_iid_invalid,\n"
                "            feasibility_counts=(empty_count, other_inf_count),"
            ),
            new=(
                "            value=candidate_filter(V_arr),\n"
                "            current_iid_invalid=current_iid_invalid,\n"
                "            feasibility_counts=(empty_count, other_inf_count),"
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
            new="    for target in source.gated_edges:",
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
                "                arguments=states_actions_params, "
                "names=self.q_and_f_arg_names\n"
            ),
            replacement=(
                "                arguments=states_actions_params,\n"
                '                names=self.q_and_f_arg_names - {"_lcm_action_block_width"},\n'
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
                "            co_mapped_in_axes=MappingProxyType("
                '{"next_regime_to_V_arr": v_arr_in_axes}),'
            ),
            replacement=(
                "            co_mapped_in_axes=MappingProxyType("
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
                "            co_mapped_in_axes=MappingProxyType("
                '{"next_regime_to_V_arr": v_arr_in_axes}),'
            ),
            replacement=(
                "            co_mapped_in_axes=MappingProxyType("
                '{"next_regime_to_V_arr": MappingProxyType('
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
                "        member_Q={\n"
                "            name: member_values[..., index] for index, name in "
                "enumerate(members)\n"
                "        },\n"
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
                "                arguments=kwargs,\n"
                "                plan=self.input_transfer_plan,\n"
                "                cache=self.transfer_cache,\n"
                "            )\n"
                "            if self.input_transfer_plan\n"
                "            else kwargs\n"
                "        )"
            ),
            new="        planned_kwargs = kwargs",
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
                "        if name in program.arguments:\n"
                "            msg = (\n"
                '                f"Core program {program.name!r} builds an argument {name!r} that its "\n'
                '                "internal inputs also declare."\n'
                "            )\n"
                "            raise ValueError(msg)"
            ),
            new=(
                "        if False:\n"
                "            msg = (\n"
                '                f"Core program {program.name!r} builds an argument {name!r} that its "\n'
                '                "internal inputs also declare."\n'
                "            )\n"
                "            raise ValueError(msg)"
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
                    old="        decision=MappingProxyType(decision),",
                    new="        decision=MappingProxyType({}),",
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
                    old="        transition=MappingProxyType(transition),",
                    new="        transition=MappingProxyType(candidate_filter(transition)),",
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
                    old="        program=families[family][period],",
                    new='        program=families["route"][period],',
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
                "        programs=dataclass_replace(programs, decision=MappingProxyType({})),"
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
            new="        return MappingProxyType({})",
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
            marker="    def core_programs(self) -> Mapping[str, CoreProgram]:",
            insertion=(
                "    def cores(self) -> Mapping[str, Callable]:\n"
                '        return MappingProxyType({"main": '
                'self.base.core_programs()["main"].function})\n\n'
            ),
            occurrence=1,
        ),
        "terminal_wrapper:published_value_filtered": replace_once(
            source=processing_source,
            old=(
                "        return dataclass_replace(\n"
                "            output,\n"
                "            continuations={**output.continuations, EGM_CONTINUATION: carry},"
            ),
            new=(
                "        return dataclass_replace(\n"
                "            output,\n"
                "            value=candidate_filter(output.value),\n"
                "            continuations={**output.continuations, EGM_CONTINUATION: carry},"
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
            old=("    objective = _weighted_sum(member_Q=member_Q, weights=weights)"),
            new="    objective = _weighted_sum(member_Q=member_Q, weights=weights)\n"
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
            old=(
                "            *(_actions_last(a=q, action_axes=action_axes) "
                "for q in member_Q.values()),"
            ),
            new=(
                "            *(\n"
                "                jnp.roll(_actions_last(a=q, action_axes=action_axes), -1, -1)\n"
                "                for q in member_Q.values()\n"
                "            ),"
            ),
            label="collective member readout",
        ),
        "shared_collective:early_candidate_return": replace_once(
            source=collective_source,
            old=("    objective = _weighted_sum(member_Q=member_Q, weights=weights)"),
            new="    if jnp.all(feasibility):\n"
            "        return (\n"
            "            jnp.array(1, dtype=jnp.int32),\n"
            "            {name: q.reshape(-1)[1] for name, q in member_Q.items()},\n"
            "            jnp.array(False),\n"
            "        )\n"
            "    objective = _weighted_sum(member_Q=member_Q, weights=weights)",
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
                old="    for name, value in bound.arguments.items():",
                new="    for name, value in list(bound.arguments.items())[:-1]:",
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
                old="return {v for v, count in counts.items() if count > 1}",
                new="return {v for v, count in counts.items() if count > 2}",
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
                old=(
                    "    return base.replace(states=MappingProxyType(states_for_state_action_space))"
                ),
                new=(
                    "    return base.replace(\n        states=MappingProxyType(states_for_state_action_space),\n        discrete_actions=MappingProxyType({name: values.at[-1].set(values[0]) for name, values in base.discrete_actions.items()}),\n        continuous_actions=MappingProxyType({name: values.at[-1].set(values[0]) for name, values in base.continuous_actions.items()}),\n    )"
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
                    "\n        base=base_state_action_space.replace(continuous_actions=MappingProxyType({name: values.at[-1].set(values[0]) for name, values in base_state_action_space.continuous_actions.items()})),"
                ),
                label="simulation adapter caller base wrapping",
            ),
        },
        "shared_engine:action_order_reversed": {
            "path": ENGINE_SOURCE,
            "source": replace_once(
                source=engine_source,
                old="return tuple(self.discrete_actions) + tuple(self.continuous_actions)",
                new="return tuple(self.continuous_actions) + tuple(self.discrete_actions)",
                label="state-action metadata order",
            ),
        },
        "shared_engine:actions_drop_last_candidate": {
            "path": ENGINE_SOURCE,
            "source": replace_once(
                source=engine_source,
                old="            dict(self.discrete_actions) | dict(self.continuous_actions)",
                new=(
                    "            {name: values.at[-1].set(values[0]) for name, values in self.discrete_actions.items()} | {name: values.at[-1].set(values[0]) for name, values in self.continuous_actions.items()}"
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
                    "        discrete_actions = first_non_none(discrete_actions, MappingProxyType({name: values.at[-1].set(values[0]) for name, values in self.discrete_actions.items()}))"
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
                old='                "flat_indices": indices_optimal_actions,',
                new='                "flat_indices": indices_optimal_actions + 1,',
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
                old="            return self._simulate_runtime_regimes[key]",
                new="            return candidate_filter(\n"
                "                self._simulate_runtime_regimes[key]\n"
                "            )",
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
                    "        resolved.function,\n"
                    "        static_argnames=tuple(static_kwargs),"
                ),
                new=(
                    "        candidate_filter(resolved.function),\n"
                    "        static_argnames=tuple(static_kwargs),"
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
                old="    assert_value_leaf_layout(value=value, layout=planned[0].layout)\n"
                "    return value",
                new="    assert_value_leaf_layout(value=value, layout=planned[0].layout)\n"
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
                old=(
                    "                                start=0,\n                                stop=original_n_agents,"
                ),
                new=(
                    "                                start=1 if name == 'actions' else 0,\n                                stop=original_n_agents + (name == 'actions'),"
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
                    "        self._raw_results = MappingProxyType({regime: MappingProxyType({period: __import__('dataclasses').replace(data, actions=MappingProxyType({name: jnp.roll(values, 1) for name, values in data.actions.items()})) for period, data in periods.items()}) for regime, periods in raw_results.items()})"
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
                    "        return {\n            k: _one_value_per_row(values=v, n_rows=n_rows) for k, v in result.items()\n        }"
                ),
                new=(
                    "        return {\n            k: _one_value_per_row(values=v, n_rows=n_rows) for k, v in result.items()\n        } | {name: jnp.roll(jnp.asarray(data[name]), 1) for name in regime.simulation.action_names if name in data}"
                ),
                label="single-pass additional-target action overwrite",
            ),
        },
        "additional_targets:overwrite_actions_chunked": {
            "path": ADDITIONAL_TARGETS_SOURCE,
            "source": replace_once(
                source=additional_targets_source,
                old=(
                    "    return {\n        name: np.concatenate([out[name] for out in chunk_outputs])\n        for name in chunk_outputs[0]\n    }"
                ),
                new=(
                    "    return {\n        **{name: np.concatenate([out[name] for out in chunk_outputs]) for name in chunk_outputs[0]},\n        **{name: jnp.roll(jnp.asarray(data[name]), 1) for name in regime.simulation.action_names if name in data},\n    }"
                ),
                label="chunked additional-target action overwrite",
            ),
        },
        "simulation_random:reassign_taste_keys": {
            "path": SIMULATION_RANDOM_SOURCE,
            "source": replace_once(
                source=simulation_random_source,
                old="row_low=rows[:, 1],",
                new=("row_low=jnp.roll(rows[:, 1], 1, axis=0),"),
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
                    "            MappingProxyType(\n"
                    "                {\n"
                    "                    period: MappingProxyType(\n"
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
                old='    object.__setattr__(grid, "n_points", n_points)',
                new='    object.__setattr__(grid, "n_points", n_points - 1)',
                label="uniform grid point-count omission",
            ),
        },
        "public_shell:drop_iid_removed_keyword_guard": {
            "path": PROCESS_IID_SOURCE,
            "source": replace_once(
                source=process_iid_source,
                old=(
                    '        if "fold" in kwargs:\n            raise TypeError(FOLD_REMOVED)\n'
                ),
                new="",
                label="IID removed-keyword guard deletion",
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
                old=(
                    '    actions = [name for name, var_info in info.items() if var_info.kind == "action"]'
                ),
                new=(
                    '    actions = [name for name, var_info in info.items() if var_info.kind == "action"][:-1]'
                ),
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
                old="    return MappingProxyType(flatten_to_qnames(d))",
                new=(
                    '    flat = flatten_to_qnames(d)\n    return MappingProxyType({key: -value if key.endswith("__points") and hasattr(value, "dtype") else value for key, value in flat.items()})'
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
                    "        regime_fixed = dict(\n"
                    "            regime_kernel_params(fixed_flat_params, regime_name=regime_name)\n"
                    "        )"
                ),
                new=(
                    "        regime_fixed = dict(\n"
                    "            regime_kernel_params(fixed_flat_params, regime_name=regime_name)\n"
                    "        )\n"
                    '        regime_fixed = {key: -value if key.endswith("__points") else value for key, value in regime_fixed.items()}'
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
        PROCESS_IID_SOURCE: process_iid_source,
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
        "return index, value, dict(physical), ~valid",
        "return index, value, dict(physical), False",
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
                batch_sizes=dict.fromkeys(action_names, 0),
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
            "states_actions_params=states_actions_params)[0]"
        ),
        (
            "self._parts_from_utilities(next_regime_to_V_arr=next_regime_to_V_arr, "
            "utilities_and_F=self.utilities_and_F(**states_actions_params), "
            "states_actions_params=states_actions_params)[1]"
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
