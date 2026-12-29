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
set). The taste-shock routes are always dense. The economic
construction of Q/F values and feasibility—including user DAGs, constraints,
transitions, continuation values, and interpolation—is an explicit
semantic boundary and is not re-proved here. The proof is strict by design: a new
statement in either certified transport corridor is not assumed harmless; it has
to enter the explicit, independently checked representation allowlist.

The five corridors are:

* collective solve -> ``collective_readout(..., feasibility=F_arr, ...)``;
* collective streamed solve -> complete C-order member blocks -> shared
  household hard max -> compiled VALUE core;
* collective simulate -> published dense ``collective_argmax_and_readout(...,
  feasibility=F_arr, ...)`` or streamed C-order household hard max;
* taste-shock solve -> exact mask, the decider's continuous maximum carrying
  every member's value, the decider's full discrete logsum, and every other
  member weighted zero-safely by the decider's choice probabilities;
* taste-shock simulate -> published dense exact mask, the decider's row-major
  continuous maximum, one mean-zero Gumbel draw per discrete cell of the
  decider's values, every member read at the drawn index, and exact flat-index
  reconstruction.

The only allowed representation change is the collective split of the trailing
member axis, exactly ``Q_arr[..., index]`` for every enumerated member.
It cannot select, reorder, or mask an action axis. The common feasibility array
is passed by identity. The shared axis-move, flatten, scalarization, full argmax,
collective delegation, and value-gather bodies are checked as exact AST shapes,
so moving a filter into a helper does not evade the route proof. The shared
logsum and taste-noise helpers are checked too.
"""

# Exact production and mutation snippets intentionally preserve long source lines.
# ruff: noqa: E501

import ast
import builtins
import copy
import functools
import json
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TypedDict, cast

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
        final_nested_mutation_specs as _final_nested_control_specs,
    )
    from final_nested_controls import (
        primary_diagnostic as _final_nested_primary_diagnostic,
    )
except ModuleNotFoundError:
    from tests.candidate_certificate.final_nested_controls import (
        final_nested_mutation_specs as _final_nested_control_specs,
    )
    from tests.candidate_certificate.final_nested_controls import (
        primary_diagnostic as _final_nested_primary_diagnostic,
    )


try:
    from child_native_controls import DIAGNOSTIC as _CHILD_NATIVE_DIAGNOSTIC
    from child_native_controls import (
        child_native_mutation_specs as _child_native_control_specs,
    )
    from child_native_selection import (
        select_refine_segment_envelope as _select_refine_segment_envelope,
    )
except ModuleNotFoundError:
    from tests.candidate_certificate.child_native_controls import (
        DIAGNOSTIC as _CHILD_NATIVE_DIAGNOSTIC,
    )
    from tests.candidate_certificate.child_native_controls import (
        child_native_mutation_specs as _child_native_control_specs,
    )
    from tests.candidate_certificate.child_native_selection import (
        select_refine_segment_envelope as _select_refine_segment_envelope,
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
    from generate_sources import ast_key as _ast_key
    from generate_sources import body_without_docstring as _body_without_docstring
    from generate_sources import code_seal, sha256_code
except ModuleNotFoundError:  # Imported as tests.candidate_certificate.direct_flow.
    from tests.candidate_certificate.generate_sources import ast_key as _ast_key
    from tests.candidate_certificate.generate_sources import (
        body_without_docstring as _body_without_docstring,
    )
    from tests.candidate_certificate.generate_sources import code_seal, sha256_code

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
_NB_PRODUCER_SOURCE = "src/_lcm/egm/nbegm_step.py"
_NBEGM_QUERY_SOURCE = "src/_lcm/egm/nbegm_query.py"
_REFINE_ENVELOPE_SOURCE = "src/_lcm/egm/upper_envelope/segment_envelope.py"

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

# Code seals bind each certified source to the generated inventory: the digest of
# the file's code without comments, docstrings or layout. A changed seal means
# "code in this file changed, look at the diff"; check_seals refreshes them. The
# statement and declaration checks below are what reject an altered route.
_SOURCE_SEALS = {
    "src/_lcm/current_iid.py": "a14ebea70a718098adafcb13ddd6c5c79493561edc85645b2c77eca0c9a3f29b",
    "src/_lcm/simulation/current_iid.py": "9496bf99a7611c1ca478b906936e184a9c032a936a17676e10846a4ddb137fa2",
    "src/_lcm/egm/asset_row.py": "edf0568aad0a372b1d3b77c85ab092471fa4416e681b6d6ef2e504dfe2bb0479",
    "src/_lcm/egm/continuation.py": "c066beb3af7164d7cbf7c8533030a3b57d5cbab2655dca3a2f40c9b29eb8a0cf",
    "src/_lcm/egm/dcegm_query.py": "7c7748a0b7b86918baf8f86050e804b66ccb12ea9891ff4448a3f82d48195ee6",
    "src/_lcm/egm/dcegm_query_model.py": "8349c9dee2885bec27960966d51a444625c161634289d1535b5989f2ba011dea",
    "src/_lcm/egm/regime_introspection.py": "57c992195a5bebffa5400fefafc60477777975c7aace6f95c6e4918ea3632b4a",
    "src/_lcm/egm/step.py": "db689919c31703d418b8b04c2bb4297cbe299a7ecedf251f8c15159886541ce2",
    "src/_lcm/egm/step_core.py": "db4d6848a5e5b2ad1bbee21b01b0e76f074e86ba23c7c76a5ce5a4c07b7d393f",
    "src/_lcm/solution/dcegm.py": "67a604add0ec974250761acffc04d85398b42f9dc9f6126dcb391df2c0434222",
    DECOUPLED_BOUND_SOURCE: "f9927d628b935c996d7f30cb42a4b53872f962f70a22fb579866c2fe3b999598",
    S03_EULER_SOURCE: "0f614b606622bc84b2d3c4ffe9efcb7d8283da7a46eab9404bbfe2397a20aead",
    S03_DECLARED_LAW_SOURCE: "acbb09dfb7a8a660a31c8bd42e68951fc71767557ab2ffc6e9015a2b6d5f9c05",
    S03_INTERP_SOURCE: "72026843e75082b4b47617d61d002196936d5ba685288e8e39d80d869e059d90",
    S03_NUMERIC_INVERSE_SOURCE: "18372c249ded7198a8e88a4c265849164b1e2143fe0c52517ebf2d1352cd6c83",
    S03_ONE_ASSET_STEP_SOURCE: "1614a0d314df523668cdfed12c7f459694f1096e50aec5e5a3e26d60f09dbb8e",
    S03_PREFERENCES_SOURCE: "26f836c3244bcb5fb627c73f5434645b6be759b6cbee125adfb09cfcf657bb10",
    S03_SCALAR_QUERY_SOURCE: "360778786a4db00a828fb13120df3478b1f8063e5905a45fd8d65f947b914194",
    S02__LCM_EGM_OUTER_ENVELOPE_SOURCE: "9de07a718b7284d7ab05eabcb846eb2e59771785e1152ffdeaacf8e158a825e1",
    S02_LANDING_COUNTS_SOURCE: "19c2aaab90f3dc7108c1bc029f67b5c4871d7c3508ecec498c1dce5fe7e5a297",
    S02__LCM_CONTINUATION_SOURCE: "fcfbdcac864374beef621893590d2cb1902f8c84fe732c6eab67c8029246e012",
    S02__LCM_EGM_BUDGET_SOURCE: "6cbd9e6fa8134cc9c467559ec4fc710e9e7ddf3f0021e242ccf0ba4a2431f1d1",
    S02__LCM_EGM_CARRY_SOURCE: "a4cd6d40048a78f74612d2b6a725f7bba6dacd837be6d646b94c2b1ff5751c57",
    S02__LCM_EGM_QUERY_DATA_SOURCE: "8ca3a4efe222ed7d8f99717fb808cd14b31731d53639dd9a5f737e2817273f9f",
    S02__LCM_REGIME_BUILDING_Q_AND_F_SOURCE: "72832864d7628c1ab3e4c8f5bc6afb5c4b91c3daf3637e322b4b35780dff76cf",
    S02__LCM_SIMULATION_AGENT_PARALLEL_SOURCE: "3745f27b4327e6c5e97c20012dd1b2ee8edf28da41fe7cf376c2a6268afbea23",
    S02__LCM_SOLUTION_EGM_SOURCE: "8f202dd1140e829b03d03f9cd825bad9925a7a5cbe0757deac23f96ab61f0e58",
    S02__LCM_SOLUTION_KERNEL_OUTPUT_SOURCE: "6a7c39dd81db454075084d09236ad76c5a15e3ac839fa5277420aabc52449631",
    AGE_BOUND_NORMALIZATION_SOURCE: "1d8a5fb2870db9c121b4c4b8df3f0a7b3258097c9e52fb9c5a3624fff9617980",
    DYNAMIC_BOUND_SOURCE: "22f9cbbc33491b44c71552d5ea4a2dd7fd558788e6ec3376980f5056d6298787",
    POST_DECISION_BOUND_SOURCE: "54c45e01ea8b4e18d9a9826d8672356ced22752dff49a934c3be17bf6fbc24ca",
    BOUND_PROOF_SOURCE: "4e90661ef9c325fd0edaaf8b1575df6e604300cf0e4efd7bf8c106d9349f9e50",
    BOUND_NORMALIZATION_SOURCE: "d3df0298dc459364998e23587d0f52688083a29dc12b469e32052b25dafa3b63",
    USER_REGIME_BOUND_SOURCE: "a59453220da221efea23e85b1fc65da96759697c829e5bcfc9093baf37c4f09d",
    LIQUID_BOUND_DECLARATION_SOURCE: "0bf10c71c0f2385999715b586a2e0aa078bc64342a2ae14e258b1758848689e8",
    FEASIBILITY_SOURCE: "ad4ae90646f3ab7c957a67d94c78d2bf50e751b7739e2bcb506432cf441cb80c",
    ACTION_GRID_SOURCE: "c8173746fb07d653b35ab6b908ac352b0b8cb1e6dff589f597f852200a0b08ec",
    SUPPORT_TRANSITION_CHECKS_SOURCE: "c6a1ecc627396d79506a9cd88d0a609bf66b266aac4978dec6d7164b7276fb20",
    SUPPORT_DIAGNOSTICS_SOURCE: "482f22e8d79d34d8aa9d5282ac9b41c81c2c2c88ab68513566f61f0bf705e816",
    SUPPORT_PRECONDITIONS_SOURCE: "d429325747db8877e7faca78e9863d9e5a30af7a4c38a17f43b6f0ba690471d1",
    SUPPORT_AUTHORITY_SOURCE: "e606bfbb57939548061733f682b82b7b90ec8516dc5b6e97cdd02d22502013b6",
    SUPPORT_FINGERPRINT_SOURCE: "43fa5f625b500ddc709b4d5f14ddb381a4949f825703983a46e4098e2e071ae4",
    UNIFORM_PROCESS_GRID_SOURCE: "1b91eede0a0c907320e6ae6c533d1783fc8217b0e7b386000d2ab2c249ce69bb",
    EAGER_STAGE_SOURCE: "0cbf16757c55d5022a11a58241b9f820df5be0032c5c1a2f5856c1bfd5c782bf",
    PROCESS_GRID_RESOLUTION_SOURCE: "33edd7fbfdf1996bc84ca1d78131eaf6bcd076e3c5da6384880357610f8e7e27",
    NATIVE_VALUES_SOURCE: "aedd09008b6858838cfb9f0a9eae717f2a9692539ae66d734bbd1e6537a5dcd2",
    NATIVE_ARCHIVE_SOURCE: "57439837a8f3da668205959c79ae8e4bb81d6285b763d6fb51c83dc4671df85a",
    STRUCTURAL_BLUEPRINTS_SOURCE: "74e380df45c114e96bbab0743b733905d86a14dd886815bf20dd8e2942340113",
    SHARED_CACHE_SOURCE: "5eae90440dc30f88f05676dd0a924d56e991e05ca01b260b3685cb8429b729ae",
    SOLVE_PENDING_WORK_SOURCE: "de18a5a1ffc633443edcb2268ee4df96b1a2b58dedb172cbc3f05076fff6319a",
    EAGER_CORE_SOURCE: "f812fa693f1a177033d86430e47b26760d59b5bcd6da5720d116a02fbea7d403",
    RUNTIME_SHARDING_SOURCE: "7b1eb573bca361fb3c09d9e3dca94c40812c78006738f3bdfc0e52d65d37a0e4",
    COMBINED_ABSTRACT_PROGRAM_INPUTS_SOURCE: "27d3344326435ac07a13a2788aeae7cb419f2c5b3fb5f9ac3a68ef453bb3cd79",
    COMBINED_ASSEMBLY_SOURCE: "b57b1fcbd62d94fd0fadc018a0d2b5f6acb5ea4794f320e6c53f35795b471770",
    COMBINED_CHUNK_ADMISSION_SOURCE: "d58e38d4b834b8bbe9375c0e5cfd185e8f48a2c6e765de5bdacc8126dec771f7",
    COMBINED_CHUNK_OFFLOAD_SOURCE: "53749f5b177f8a08aba84ff73e5dc5af8d189b75728c64dacbefd4734f732ed9",
    COMBINED_CHUNK_OPERATIONS_SOURCE: "52e666f1cf7850f3f7e795e9811994e01082e4fd22e0ad8a52bb9bcd7cf5f515",
    COMBINED_CHUNK_PLANNING_SOURCE: "260e94713e23267b6b4bbd703e56bbc1e231763e4d7742524ba6ca9b31e29987",
    COMBINED_CHUNK_PROFILE_INVENTORY_SOURCE: "434f6602be521f39aaa3e8b0b073318b2e339f4129b9533c5f5b430fd21a0307",
    COMBINED_CHUNK_PROFILES_SOURCE: "94b89591fd2d162ce76fe5f958adaff07b41062e8e321c4935f63774e68f6fd9",
    COMBINED_DIAGNOSTIC_OPERATIONS_SOURCE: "2495d2cbea57125f20f2b682b5def90425b004ff35cf602c1e942d4efb93ef24",
    COMBINED_FORWARD_PROGRAM_PROFILES_SOURCE: "61357c70fb1fbdce8373dceb21c990ee6beff6236ed60078484c625e4f16afa2",
    COMBINED_POPULATION_OPERATIONS_SOURCE: "070a0274b195c26205ed9fdc901378faf1c52a6a24fbe3ddd846b0ac335d15c0",
    COMBINED_PROGRAM_ARGUMENTS_SOURCE: "49eab6b197927a1a210d9e1777e48dd2c7daf0177bbe9c23a8cc1790f54ae0d3",
    COMBINED_SOLUTION_COPIES_SOURCE: "bab6e1902f507c30a351cb0c72e7fc1e30fd570bf5b0801c8fef4179672cd8f4",
    COMBINED_RESULT_SNAPSHOT_SOURCE: "d5690fb419c8092716d1f1fc2b76ff291b56a42e26f6984d0d6d7f104a987ca7",
    COMBINED_VALIDATE_V_SOURCE: "909f971868d7f222d0aaeedd66d2a64b1a13b75ec330918806a1999b35f8810a",
    COMBINED_LOGGING_SOURCE: "60fd81632f9070448d8f2ea232375b63091772cc4961548f02fd846648847a79",
    COMBINED_AUTHORITY_SOURCE: "0089e1fd61a1bcfa0fb7aa70bfdebba71b625210458d55745b7f5a47104712cc",
    COMBINED_ENTRIES_SOURCE: "a1adcaa1629adc0c5e3ebc360defdd2d49f3b1422281b1532b8bedc5e08a3c48",
    COMBINED_STORES_SOURCE: "434dfdd8a6cdef847fcb1f236b8079ca6d557985f9f26024fdd71956704ee260",
    SIMULATION_POLICY_PROGRAMS_SOURCE: "fb130abf38416cc7f47375a58d2b2d4df6730f2275830e7b9cc2109008c59764",
    PUBLISHED_POLICY_SOURCE: "6de1cf0aced00cf3d8824a38bc103ffff8d253f4a04915799d4e484d078c853f",
    SIMULATION_ENTRY_ALLOCATIONS_SOURCE: "2cb307bb55c4000c5f0863e9d07fd648a2897db52229a4e04b902193cf311d07",
    NBEGM_SOURCE: "855c5202f9b3a1b05216892495813bbace09e54f078e1218f98bf3ffe424c5d9",
    CONTINUATION_ARGUMENTS_SOURCE: "28bf415ec87fe5a629d91792958e99d3f145f770bd011ca8b8d4b787596d00cb",
    SIMULATION_TASTE_STREAM_SOURCE: "32b0aa5b54bec57826dae640a04e55771bb8eeee96b1d31fdd52651bdcfa3889",
    SIMULATION_MEMBERSHIP_SOURCE: "9954bbbfb05c0770e029a96b7b22170f132826dd83a7e588531cec45fce42c6b",
    COMPILER_INPUTS_SOURCE: "aa35aa6e45a8dbf2f2e9f0f5d0608241c2cff3d898151daa32ef52481ce0f1ab",
    SIMULATION_OPERANDS_SOURCE: "67270dd398307a7bf5049129d178576bf39410c2983bdf81a9de49dd8012a340",
    SIMULATION_HOST_SOURCE: "e6035eb6090058181607912de468527ee6729e66d961cd7130286abf203160cc",
    SIMULATION_MEMORY_SOURCE: "cdbfe367a2c21563114c57e1329002240804ad328c8630acc991b7b5c87ae640",
    SIMULATION_PERIOD_INPUTS_SOURCE: "766e26a577a29d58319b50962d651987276e162bd69bf113a06d96a516f94e7c",
    SIMULATION_REPLAY_INPUTS_SOURCE: "04255eb0ec05dbaf7359bf5ecab1e42b3bdac3a8d3a3f3fbc94592849157b9e0",
    SIMULATION_VALUE_READS_SOURCE: "12cbcceaf37a4434bc99c01c89c72ac89eb5bdf2881800e3a1b55633255c775f",
    SIMULATION_VALUE_PLACEMENT_SOURCE: "d50a40a72888fe500363f7f555c845079f452b78b62d16df9b80184dc098fa1b",
    SIMULATION_CHUNK_INPUTS_SOURCE: "1ba1b648d997987d00bb3775600eb32f3333d12e1582e8b4dad8d12567fdc6f0",
    SIMULATION_ENTRY_INPUTS_SOURCE: "1a347f63a7a1e6b219679a29a0a97db9848d5bc24da8af319e81b6c0edcf2cda",
    SIMULATION_RESIDENCY_SOURCE: "a1e8c90212ca81cfa161047e1d3a4d2d25655254a16024b4b846811b6188786b",
    SIMULATION_GATED_ROUTING_SOURCE: "8f21c436ff94434da309c1384a5704c7205533407890d7b5c885ef2a9aebdc8b",
    VALUE_TOPOLOGY_SOURCE: "69b45933da54fbe1a2dc44ad7d2b0f471ecfdcf16ca77243292520fbf574a7f0",
    RETAINED_BUFFERS_SOURCE: "6a0fc142f69ba9c88fa909afb63a17169ceab299370c90dda2e00fb9ea4b9aa5",
    SCHEDULER_SOURCE: "200728651cd5950a18e65e0f1d4b9ba822e1b44c18239477f136c8c15c1b4aa6",
    LIVENESS_SOURCE: "114e64f09b9278e257fed858cc392a993defef2ec606fa17ae484710a581a516",
    CONTINUATION_READS_SOURCE: "fc7a8bb07c37839a8556fa337742ffe55145977ee82f641d9007dc73dcdc4134",
    WORKSPACE_PLANNING_SOURCE: "326c593c8de58004946a8564efaeb783a0dce30b713f472f6963517a68a4fbc4",
    SIMULATION_PROGRAMS_SOURCE: "6f194934bc016c92e5dedd3ef221dd891e17eccf9ff2fbc3533e941b21be2aeb",
    SIMULATION_PROGRAM_TYPES_SOURCE: "4330297e345b05e99da165b3b1415645486b9e35d0755643266ea16782e218ac",
    SIMULATION_RUNTIME_SOURCE: "c7f9d7e463201aa76b019b18f839639461c2b5ea82b7036e5693b8d141a012be",
    LOGSUM_SOURCE: "396ccddfc82648f46e95ec582c8421be8a396688b0ac3b54a7919cf01a9fce96",
    ARGMAX_SOURCE: "d110623adba4f8971c670b3f5bdd707f0f7971593cf2838698aab1b3afdef639",
    COLLECTIVE_SOURCE: "d8609a22ee44ed526e351ee4d51d0ca0e8f7252d0347c4a0009e5e97a988d965",
    MAX_Q_SOURCE: "c05ef6a5507ea63cd1a6e150c85baed0b08adeea66c17c1b6a81807538702066",
    PROCESSING_SOURCE: "7a79904c3fabb8f20a16ec75a7b1e2595dceda8d13e8d32554fd6d4f48814e22",
    GRID_SEARCH_SOURCE: "c3baaad2e9045e6bc9261b3c1b189bf429c231b06651616eb2e131498936b299",
    CORE_PROGRAM_SOURCE: "4a40303ebf8c6c0cf40ffebc71ed9b95640474bfe0592e71b9cebe7104885fce",
    OUTPUT_LAYOUT_SOURCE: "5dd4059ba1cf83c61318707ff041c13b92e0e1461ff3e38a64e83b53c786e422",
    VALUE_TRANSFER_SOURCE: "71a3bcd47847bb3b74f6d4a84f1f7780ce280ee8d8bcda2a25079279d295c796",
    FOOTPRINT_SOURCE: "0aa0b348c3df372743aabe382c69b49ea78b4d012089ac1d31ea5c4b5c894722",
    INTERNAL_OUTPUTS_SOURCE: "5bf2ba215b765778912421a119bf942aad3def96ce7bd434af7a4dcb187932f9",
    ACTION_STREAMING_SOURCE: "d2a23b5fe373fa663d0fba230477529720352a8f77a70bf667b3c02a433decbf",
    ACTION_REDUCTION_SOURCE: "2143873195bf25574a01479f08e5ce0a34d4d4bd4e943678f40b4f5ce2fa157e",
    COLLECTIVE_ACTION_REDUCTION_SOURCE: "72fd11199268b27c0a498abcda91027cf68c0307eef086883f46fe8eecf35f3e",
    DISPATCHERS_SOURCE: "0bae23df0620cd4ce7a7fad948de13aa62ab0bebb74b340d02e0c0b1d55234af",
    FUNCTOOLS_SOURCE: "65fb71f88a64d48e9e1c8623c002493f08532d71bc1baf03119a2f111e2879ee",
    CONTAINERS_SOURCE: "3e7063eb534bf135a679c1369e062c7027b0389b022fd6655f4c2eff06c92687",
    ZERO_SAFE_SOURCE: "1ea784f68d12a98c9bf1d16b3e9d661e22ac92e90a92e6547ea76395ce67f4f4",
    PROBABILITY_SOURCE: "11eb20a05fa1128f342d89b3abb08ea040698142c92d6f08bc98a6f79533bd2c",
    ENGINE_SOURCE: "a70d6a7b2cc1815dfffb0e700caa611c9f71c9b80eed04c8749075b77dd9c546",
    STATE_ACTION_SPACE_SOURCE: "5248d8815260af9982f4f42a8a9f02bea01a8318ae19f9f9458cee0f0c35c7e6",
    SIMULATION_SOURCE: "b7c7c32538a8b11f74c0c8acee20715027c62bf04e70b3202547b792ab7fbba6",
    SIMULATION_TRANSITIONS_SOURCE: "b929b7e392b835cce75a45734bd3efe4232b52d812f409342544772f42297e0d",
    SIMULATION_COMPILE_SOURCE: "06cca5a2d43937a2599422d37ef2de036df412586d05d63fa1d214686f44014a",
    MODEL_SOURCE: "3ff4daf8df8590aff7e733e3e715b0ca1d87bd10c92b6136f41beee8eb947979",
    SOLVER_API_SOURCE: "85b8053939dbfbd2f8967c13c082992051fc77fdc87e92a09a3a2ba8985e795c",
    BACKWARD_INDUCTION_SOURCE: "240425cbf1af8a320d9a058d9da19eac04dd5c4720bf0b9af1d768030c8c5e65",
    PERIOD_REPLAY_SOURCE: "087f1ea4371cdce7c20881dfd1d947db2be6d16b29026a6bd6414721f33d7d01",
    INITIAL_CONDITIONS_SOURCE: "56e9abccec0d8d5cf6d9f287f7355d59cfa9d4edcaf9c4d01bcae2470236aa7e",
    RESULT_SOURCE: "973644485b3d5f09e8f05bb9297fbd1a826663ea17f15a6a5fa5ab10093fa241",
    RESULT_DATAFRAME_SOURCE: "0ba60bddee96f04ef27f29bc419408add7646831cb63fea417697bbd362b0cb1",
    RESULT_METADATA_SOURCE: "5e94ce14e6902a6cd032f1bbe6cf7ad92e487afd4983a23c55288be54a4bb643",
    ADDITIONAL_TARGETS_SOURCE: "99dc639fdb6cb6debf3d9a2efe731ac44f671f225f2e6aca4b992cbc1076e69f",
    SIMULATION_RANDOM_SOURCE: "ca07c9118f277d3fd69e6bad007778858b7070db96786a58bc217b73e4ae7a48",
    FOLD_ZERO_SAFE_SOURCE: "01d2a4518212d572f6ef6eb7edbbff23a258cc31e2a27ea43133c4a19c33cf9e",
    SOLUTION_CONTRACT_SOURCE: "edec71e755cc4bd3fb1c3a846810c0054db2c07259df8cf33a03ab73ae2c3c98",
    GRIDS_INIT_SOURCE: "956011ba3073d3ddfe09124acd4e2973e7ca3c8839f7d6fd5bd059402061da7c",
    GRID_BASE_SOURCE: "b4534bb32bebc0c04754892e3c40620893cb7903518231dd0dd6f2459578ea8e",
    GRID_COORDINATES_SOURCE: "5a87198aee1827357d05bc9caf859c49b49c7687fbfac64dea0f326fc719f8fd",
    DISCRETE_GRID_SOURCE: "2b49f1f4769f53ebd397960accd61ceebed3da3c11ea83a9d8f39a42b922eb2e",
    CONTINUOUS_GRID_SOURCE: "4bc5ef34c49df3a5b3b9a2f24471b07a7cf04ddab6e9051a0336a0bafbd22e15",
    PIECEWISE_GRID_SOURCE: "112cc2d82a0f8531cc57729343409c0cb62c50cf336bc4379bd6c62396eff499",
    PROCESSES_INIT_SOURCE: "d84ca1eafb678cf635ba80b5b34980ad3c1cc14c2789820cd92cb86a170e5716",
    PROCESS_BASE_SOURCE: "d6c130273c5200fa88bb7050db941dfc6f01510cbcfec5070f071465804a786f",
    PROCESS_AR1_SOURCE: "4433532f6807e2c13fe6dd5f0cd919dbedbb9ec0eb7cccc98d964e015093f624",
    PROCESS_AR1_ON_NODES_SOURCE: "b0db3150c842176d4207b76515985fe05649bd823741b1661a1e2f6aa9100e54",
    LCM_GRIDS_SOURCE: "fa75c719b472ec693c55b7a295aba84e49680277e86405ebdb7c43a9c2998fff",
    LCM_PROCESSES_SOURCE: "3c47d24fe829d5b66324c0d95c1f6611fc0c4dd885296f0b2454d3ab9f6b5e15",
    LCM_STATE_CONDITIONED_SOURCE: "5cc187d5cbf88f37cc7767fc8307135d454d1259b151a4b02efc8e211266d65a",
    VARIABLES_SOURCE: "a97243680aae72375f6165d528e5a27353448ca726ce7225c50d4ce6dc74f6aa",
    PARAMS_REGIME_TEMPLATE_SOURCE: "7737f4ce9e023aeb72db7f153b6e6e462f6e4d829ec6f20893102c15c881b0c2",
    PARAMS_PROCESSING_SOURCE: "fee3bcd13e6db80dbd379f991dbeb482fd402ba79d708bc792ce97daa949707b",
    DTYPES_SOURCE: "6e7e3328ce8ff2a1c9e89e821b52e71b2cdd06bdb976bb91417ae55206aa02a3",
    LCM_TYPING_SOURCE: "4064345f8c9a9e4768535ccd87527e266dc0fec61f27883af013c3a8498cbe46",
    NAMESPACE_SOURCE: "a2827add5fb22c8bbee45126cd0de2159b141ca4b0b032d2f112a7902112cc38",
    PANDAS_UTILS_SOURCE: "63113ab6f7b1a452653585106acb65e9f3c7896781ce927ad859156c094c4938",
    MODEL_PROCESSING_SOURCE: "afb3b46a946665e63fea972d14bbfbcd4b8dee3c747374d108208de0f4e8bb9b",
    "src/_lcm/egm/upper_envelope/__init__.py": "12486bc501c8bb9ff6d9d4646388746d24f57672efc05687514cf3c9936512f7",
    "src/_lcm/egm/upper_envelope/segment_envelope.py": "3849e776b136c7371eb713d93cdae6f4213f0c1f481d5dabd9c01fdf9e03b3fd",
    "src/_lcm/egm/nested_floor.py": "b690f333c14883c7eabd04ad5b40de56ac2ff9d00cea9549dbf24f43e3b5ce78",
    "src/_lcm/egm/finite_negm_query.py": "08fd980149451b37fffb3eedff37a1976e18f295d9a7d134562752d1583361ba",
    "src/_lcm/egm/adaptive_nbegm_producer.py": "5f4c7e82bcdce186014dc413f6c32a7b931a58694641ecdbed56f3c1dad69c46",
    "src/_lcm/egm/nbegm_query_model.py": "dd99f550221ba97e2f4aa0984a0337a006ad78ab10e8f15a7669f33ddb2e741c",
    "src/_lcm/egm/nbegm_query.py": "4f1ff13c4b89580e265e1cbabacc00175fc774b04ebc7860dfc002a7e33a55b3",
    "src/_lcm/solution/negm.py": "63276f42b748e535e50959179cbe0a8862bce4c042aa3964b55437c73e3ec2ab",
    "src/_lcm/solution/nnbegm.py": "7884449bde87a9fed2966d8b9273743feea024081ea465ecca317120f598ebbb",
    "src/_lcm/egm/outer_candidates.py": "b16f96f9018721c4a4cba2e831fb9f6e75693f5adfde3957e8abfe64e1214e6f",
    "src/_lcm/egm/outer_interpolation.py": "2822a63c4778e59b352f4d847b904530153f2aa02d5e79ae1e39eb50a9234140",
    "src/_lcm/egm/outer_refinement.py": "102116986b6664bcfbae7e2ea9b4c4af0919cb9971e9798f2f8e9adbbb14c3c9",
    "src/_lcm/optimization/golden_section.py": "d4cc856e09d9d406bf6673c42f0a44d1f6d0d740df86918f4d0ab348bd38ae74",
    "src/_lcm/egm/upper_envelope/query.py": "d42303d89b745b9217b94e9791aa2fe6f4b263f0a1f6a77a6c97aeebbf3f8890",
    "src/_lcm/utils/counts.py": "9b93dbc56c02245277a7a95dab311f4a9aa7f75a01dde4ca626377ada61541aa",
    "src/_lcm/egm/nbegm_step.py": "f0555fbfb5fd0ec94840aacda46d6e32962ef2c80a8a1669aff294601adba89c",
    "src/_lcm/egm/nbegm_segments.py": "a4b6e0f38a1afdfcb42881914edee006dd636c3424290119d246b47a87310603",
    "src/_lcm/egm/framed_arithmetic.py": "ba9d209813a796468489430b772346a939d303cdfeb1cebc9503378d076671f0",
    "src/_lcm/egm/ez_kernel.py": "0a9e78144155e9a89488a6f1f02771a59854001818a9309a6611027cfa8e8748",
    "src/_lcm/power_mean.py": "19cfff166027b2ef98411b4169ecf3202c63256a170a08354e39f4884731c971",
    "src/_lcm/simulation/random_address.py": "0bd2da33145fb3fc2cf65f77f7727212003b294b4e9f0d51566864e8037c364e",
    "src/lcm/shocks.py": "638ecaa927334fe559232bbe54df386633fec1844297172146d8002483bbc4fd",
    "src/_lcm/shock_overrides.py": "ad85208e43a3a6fbdcbf7808be960d3900a0d934cbb8de51326a1df683bcd195",
    "src/_lcm/simulation/current_iid_overrides.py": "188041d9e173adc0ce38dcb82c327bfc345297276f958d89913e5c9a0fb8fb06",
}


type SourceText = str
type SourcePath = str
type MutationBuilder = Callable[..., dict[str, dict[str, str]]]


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
    clean: DirectFlowReport
    populations: dict[str, list[str]]
    mutations: dict[str, MutationCase]
    mutation_count: int
    admitted_mutations: list[str]
    all_rejected: bool


def _child_native_errors(tree: ast.Module) -> list[str]:
    """Check the overload declarations of `refine_segment_envelope`."""
    try:
        _select_refine_segment_envelope(tree=tree, checker=sys.modules[__name__])
    except ValueError:
        return [
            "child native dependency: refine_segment_envelope overload declarations changed"
        ]
    return []


def child_native_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Construct the distinct two-body, two-surface and nine-declaration family."""
    return _child_native_control_specs(
        repo_root=repo_root, checker=sys.modules[__name__]
    )


def _final_nested_errors(tree: ast.Module) -> list[str]:
    """Check the overload declarations of `NBEGMQuery.read_choices`."""
    try:
        _select_nbegm_query_read_choices(tree=tree, checker=sys.modules[__name__])
    except ValueError as error:
        return [f"final nested dependency: {error}"]
    return []


def final_nested_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Keep all nested controls in a distinct canonically executed population."""
    return _final_nested_control_specs(
        repo_root=repo_root, checker=sys.modules[__name__]
    )


def canonical_json[PayloadValue](payload: Mapping[str, PayloadValue]) -> str:
    """Render deterministic JSON for command-line controls."""
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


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
    """Expose ordinary Q/F identity beneath independently checked status transport.

    Only exact status wrappers are erased; candidate-changing expressions remain
    visible to the route proof and its mutation corpus.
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
                "from dataclasses import dataclass, field",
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
                "refinement: ActionRefinement | None = field(default=None, metadata={'fingerprint_omit_if_default': True})",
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
            "requires_full_replica: bool = False",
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
    return errors


def _action_streaming_errors(tree: ast.Module) -> list[str]:
    """Pin complete C-order block evaluation and exact reducer delegation."""
    return _class_surface_errors(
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


# The edge update runs after the action splat. Both helpers and the final
# argument dictionary must retain their reviewed statements.
_GRID_SEARCH_ARGUMENT_METHODS = """
def __call__(self, context: CoreBuildContext) -> CoreArguments:
    context = solve_context(context)
    state_action_space = context.state_action_space
    next_regime_to_V_arr = context.next_regime_to_V_arr
    flat_params = context.flat_params
    ages = context.ages
    raw_next_regime_to_V_arr = next_regime_to_V_arr
    next_regime_to_V_arr = self._with_edge_substitution(
        next_regime_to_V_arr=frozendict(
            {name: raw_next_regime_to_V_arr[name] for name in self.target_regimes}
        ),
        edge_regime_to_V_arr=context.edge_regime_to_V_arr,
    )
    arguments: dict[ReferenceName, ArgumentTree] = {
        **state_action_space.states,
        **state_action_space.actions,
        "next_regime_to_V_arr": next_regime_to_V_arr,
        **regime_kernel_params(
            flat_params=flat_params, regime_name=self.regime_name
        ),
        "period": jnp.int32(context.period),
        "age": ages.values[context.period],
    }
    if self.current_iid_plan is not None:
        arguments[CURRENT_IID_ARGUMENT] = frozendict(
            {
                name: flat_params.get(name, frozendict())
                for name, _, _ in self.current_iid_plan.bindings
            }
        )
        arguments[CURRENT_IID_NODES_ARGUMENT] = self.current_iid_plan.node_operands
        arguments[CURRENT_IID_ROWS_ARGUMENT] = self.current_iid_plan.indices
    arguments.update(
        self._edge_reference_args(
            next_regime_to_V_arr=raw_next_regime_to_V_arr,
            flat_params=flat_params,
        )
    )
    return frozendict(arguments)

def _with_edge_substitution(
    self,
    *,
    next_regime_to_V_arr: frozendict[RegimeName, ValueTemplate],
    edge_regime_to_V_arr: frozendict[RegimeName, ValueTemplate] | None,
) -> frozendict[RegimeName, ValueTemplate]:
    if not self.edge_target_regimes:
        return next_regime_to_V_arr
    if edge_regime_to_V_arr is None:
        msg = (
            f"Regime '{self.regime_name}' declares gated edges into "
            f"{self.edge_target_regimes} but the solve loop passed no edge "
            "continuation arrays."
        )
        raise RuntimeError(msg)
    return frozendict(
        {
            name: (
                edge_regime_to_V_arr[name]
                if name in self.edge_target_regimes
                else arr
            )
            for name, arr in next_regime_to_V_arr.items()
        }
    )

def _edge_reference_args(
    self,
    *,
    next_regime_to_V_arr: frozendict[RegimeName, ValueTemplate],
    flat_params: FlatParams,
) -> CoreArguments:
    if not self.edge_reference_regimes:
        return frozendict()
    return frozendict(
        {
            "edge_reference_regime_to_V_arr": frozendict(
                {
                    name: next_regime_to_V_arr[name]
                    for name in self.edge_reference_regimes
                }
            ),
            "edge_reference_regime_to_params": frozendict(
                {
                    name: regime_kernel_params(
                        flat_params=flat_params, regime_name=name
                    )
                    for name in self.edge_reference_regimes
                }
            ),
        }
    )
"""


def _grid_search_argument_errors(tree: ast.Module) -> list[str]:
    """Reject changes to the arguments shared by lowering and execution."""
    errors: list[str] = []
    label = "solve caller shared argument builder"
    for expected in _expected_statements(_GRID_SEARCH_ARGUMENT_METHODS):
        if not isinstance(expected, ast.FunctionDef):
            raise ValueError(f"{label}: expected a method declaration")
        try:
            _, method = _method_definition(
                tree=tree,
                class_name="_GridSearchArgumentBuilder",
                method_name=expected.name,
            )
        except ValueError as error:
            errors.append(f"{label}: {error}")
            continue
        observed = copy.replace(method, body=_body_without_docstring(method))
        if _ast_key(observed) != _ast_key(expected):
            errors.append(
                f"{label}: _GridSearchArgumentBuilder.{expected.name} transport changed"
            )
    return errors


_GRID_SEARCH_DISPATCH = """
(core_key,) = (name for name in compiled_cores if name in self._core_programs)
program = self._core_programs[core_key]
if program.invariant_binding is not None:
    state_action_space = block_state_action_space(
        space=state_action_space, binding=program.invariant_binding
    )
argument_builder = cast("_GridSearchArgumentBuilder", program.argument_builder)
arguments = program.argument_builder(
    SolveBuildContext(
        state_action_space=state_action_space,
        next_regime_to_V_arr=next_regime_to_V_arr,
        next_regime_to_continuation=next_regime_to_continuation,
        flat_params=flat_params,
        period=period,
        ages=ages,
        edge_regime_to_V_arr=edge_regime_to_V_arr,
    )
)
out = compiled_cores[core_key](**arguments)
"""


def _grid_search_dispatch_errors(tree: ast.Module) -> list[str]:
    """Require one direct delivery from the selected program to its compiled core."""
    label = "solve caller: _GridSearchPeriodKernel.__call__"
    try:
        _, method = _method_definition(
            tree=tree, class_name="_GridSearchPeriodKernel", method_name="__call__"
        )
    except ValueError as error:
        return [f"{label}: {error}"]
    body = _body_without_docstring(method)
    expected = _expected_statements(_GRID_SEARCH_DISPATCH)
    # The output checks have their own contracts. They cannot dispatch again.
    if (
        method.decorator_list
        or [_ast_key(item) for item in body[: len(expected)]]
        != [_ast_key(item) for item in expected]
        or any(
            _name(node=node, expected="compiled_cores")
            for statement in body[len(expected) :]
            for node in ast.walk(statement)
        )
    ):
        return [f"{label} argument delivery changed"]
    return []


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
    errors.extend(_grid_search_argument_errors(tree))
    errors.extend(_grid_search_dispatch_errors(tree))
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
    return errors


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
    assignments = list(_scope_bindings(tree).get("VALUE", ()))
    if not _statements_match(
        observed=assignments,
        expected_source="""VALUE = OutputRole.VALUE
""",
    ):
        errors.append("output layout: logical output-role bindings changed")
    return errors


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


def _processing_caller_errors(tree: ast.Module) -> list[str]:
    """Pin canonical dense reducers and live publication of the program bundle."""
    errors: list[str] = []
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


def _borrowing_bound_errors(tree: ast.Module) -> list[str]:
    """Check the overload declarations of `get_floor_source`."""
    try:
        _floor_source_implementation(tree=tree)
    except ValueError as error:
        return [f"borrowing bound authority: {error}"]
    return []


_ASSOCIATED_SAVING_OVERLOAD_COUNTS = {
    "envelope_at_query": 6,
    "empty_envelope_winner": 2,
    "merge_envelope_winner": 2,
    "finish_envelope_winner": 2,
}
_ASSOCIATED_SAVING_OVERLOAD_DECLARATIONS = "@overload\ndef envelope_at_query(\n    *,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND | None = ...,\n    x_query: FloatND,\n    segment_block_size: int = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    return_owner: Literal[False] = ...,\n    candidate_savings: None = ...,\n) -> tuple[FloatND, FloatND, FloatND]: ...\n\n\n@overload\ndef envelope_at_query(\n    *,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND | None = ...,\n    x_query: FloatND,\n    segment_block_size: int = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    return_owner: Literal[True],\n    candidate_savings: None = ...,\n) -> tuple[FloatND, FloatND, FloatND, IntND]: ...\n\n\n@overload\ndef envelope_at_query(\n    *,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND | None = ...,\n    x_query: FloatND,\n    segment_block_size: int = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    return_owner: bool,\n    candidate_savings: None = ...,\n) -> tuple[FloatND, FloatND, FloatND] | tuple[FloatND, FloatND, FloatND, IntND]: ...\n\n\n@overload\ndef envelope_at_query(\n    *,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND | None = ...,\n    x_query: FloatND,\n    segment_block_size: int = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    return_owner: Literal[False] = ...,\n    candidate_savings: Float1D,\n) -> tuple[FloatND, FloatND, FloatND, FloatND]: ...\n\n\n@overload\ndef envelope_at_query(\n    *,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND | None = ...,\n    x_query: FloatND,\n    segment_block_size: int = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    return_owner: Literal[True],\n    candidate_savings: Float1D,\n) -> tuple[FloatND, FloatND, FloatND, FloatND, IntND]: ...\n\n\n@overload\ndef envelope_at_query(\n    *,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND | None = ...,\n    x_query: FloatND,\n    segment_block_size: int = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    return_owner: bool = ...,\n    candidate_savings: Float1D,\n) -> (\n    tuple[FloatND, FloatND, FloatND, FloatND]\n    | tuple[FloatND, FloatND, FloatND, FloatND, IntND]\n): ...\n\n\n@overload\ndef empty_envelope_winner(\n    *, query: FloatND, retain_savings: Literal[False] = ...\n) -> EnvelopeWinner: ...\n\n\n@overload\ndef empty_envelope_winner(\n    *, query: FloatND, retain_savings: Literal[True]\n) -> _SavingsEnvelopeWinner: ...\n\n\n@overload\ndef merge_envelope_winner(\n    *,\n    held: EnvelopeWinner,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND,\n    query: FloatND,\n    arithmetic: ComparisonArithmetic,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    candidate_savings: None = ...,\n) -> EnvelopeWinner: ...\n\n\n@overload\ndef merge_envelope_winner(\n    *,\n    held: _SavingsEnvelopeWinner,\n    endog_grid: Float1D,\n    policy: Float1D,\n    value: Float1D,\n    marginal: Float1D,\n    segment_id: Float1D,\n    stable_index: IntND,\n    query: FloatND,\n    arithmetic: ComparisonArithmetic,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    candidate_savings: Float1D,\n) -> _SavingsEnvelopeWinner: ...\n\n\n@overload\ndef finish_envelope_winner(\n    *,\n    winner: EnvelopeWinner,\n    query: FloatND,\n    arithmetic: ComparisonArithmetic,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n) -> tuple[FloatND, FloatND, FloatND]: ...\n\n\n@overload\ndef finish_envelope_winner(\n    *,\n    winner: _SavingsEnvelopeWinner,\n    query: FloatND,\n    arithmetic: ComparisonArithmetic,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n) -> tuple[FloatND, FloatND, FloatND, FloatND, IntND]: ...\n\n"


_NB_PRODUCER_OVERLOAD_COUNTS = {
    "nbegm_multi_interval_step_savings": 5,
    "nbegm_per_interval_continuation_step_savings": 7,
}
_NB_PRODUCER_OVERLOAD_DECLARATIONS = "@overload\ndef nbegm_multi_interval_step_savings(\n    *,\n    cont_value: Float1D,\n    cont_marginal: Float1D,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    inverse_eis: ScalarFloat | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    query_grid: Float1D | None = ...,\n    return_owner: Literal[False] = ...,\n    retain_query: Literal[False] = ...,\n) -> tuple[Float1D, Float1D, Float1D]: ...\n\n\n@overload\ndef nbegm_multi_interval_step_savings(\n    *,\n    cont_value: Float1D,\n    cont_marginal: Float1D,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    inverse_eis: ScalarFloat | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    query_grid: Float1D | None = ...,\n    return_owner: Literal[False] = ...,\n    retain_query: Literal[True],\n) -> _NBEGMQueryStep: ...\n\n\n@overload\ndef nbegm_multi_interval_step_savings(\n    *,\n    cont_value: Float1D,\n    cont_marginal: Float1D,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    inverse_eis: ScalarFloat | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    query_grid: Float1D | None = ...,\n    return_owner: Literal[False] = ...,\n    retain_query: bool = ...,\n) -> tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep: ...\n\n\n@overload\ndef nbegm_multi_interval_step_savings(\n    *,\n    cont_value: Float1D,\n    cont_marginal: Float1D,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    inverse_eis: ScalarFloat | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    query_grid: Float1D | None = ...,\n    return_owner: Literal[True],\n    retain_query: Literal[True],\n) -> _OwnedNBEGMQueryStep: ...\n\n\n@overload\ndef nbegm_multi_interval_step_savings(\n    *,\n    cont_value: Float1D,\n    cont_marginal: Float1D,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    inverse_eis: ScalarFloat | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    query_grid: Float1D | None = ...,\n    return_owner: bool,\n    retain_query: bool,\n) -> tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep | _OwnedNBEGMQueryStep: ...\n\n\n@overload\ndef nbegm_per_interval_continuation_step_savings(\n    *,\n    cont_value: FloatND | None,\n    cont_marginal: FloatND | None,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    coh_grid: Float1D | None = ...,\n    envelope_segment_width: int = ...,\n    extra_savings: FloatND | None = ...,\n    extra_cont_value: FloatND | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,\n    interval_width: int = ...,\n    interval_indices: Int1D | None = ...,\n    query_status_slots: Literal[0] = ...,\n    collect_continuation_read_counts: Literal[False] = False,\n    return_owner: Literal[False] = ...,\n    retain_query: Literal[False] = ...,\n) -> tuple[Float1D, Float1D, Float1D]: ...\n\n\n@overload\ndef nbegm_per_interval_continuation_step_savings(\n    *,\n    cont_value: FloatND | None,\n    cont_marginal: FloatND | None,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    coh_grid: Float1D | None = ...,\n    envelope_segment_width: int = ...,\n    extra_savings: FloatND | None = ...,\n    extra_cont_value: FloatND | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,\n    interval_width: int = ...,\n    interval_indices: Int1D | None = ...,\n    query_status_slots: Literal[0] = ...,\n    collect_continuation_read_counts: Literal[False] = False,\n    return_owner: Literal[True],\n    retain_query: Literal[False] = ...,\n) -> tuple[Float1D, Float1D, Float1D, Int1D]: ...\n\n\n@overload\ndef nbegm_per_interval_continuation_step_savings(\n    *,\n    cont_value: FloatND | None,\n    cont_marginal: FloatND | None,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    coh_grid: Float1D | None = ...,\n    envelope_segment_width: int = ...,\n    extra_savings: FloatND | None = ...,\n    extra_cont_value: FloatND | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,\n    interval_width: int = ...,\n    interval_indices: Int1D | None = ...,\n    query_status_slots: Literal[0] = ...,\n    collect_continuation_read_counts: Literal[False] = False,\n    return_owner: bool,\n    retain_query: Literal[False] = ...,\n) -> tuple[Float1D, Float1D, Float1D] | tuple[Float1D, Float1D, Float1D, Int1D]: ...\n\n\n@overload\ndef nbegm_per_interval_continuation_step_savings(\n    *,\n    cont_value: FloatND | None,\n    cont_marginal: FloatND | None,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    coh_grid: Float1D | None = ...,\n    envelope_segment_width: int = ...,\n    extra_savings: FloatND | None = ...,\n    extra_cont_value: FloatND | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,\n    interval_width: int = ...,\n    interval_indices: Int1D | None = ...,\n    query_status_slots: Literal[0] = ...,\n    collect_continuation_read_counts: Literal[False] = False,\n    return_owner: Literal[False] = ...,\n    retain_query: Literal[True],\n) -> _NBEGMQueryStep: ...\n\n\n@overload\ndef nbegm_per_interval_continuation_step_savings(\n    *,\n    cont_value: FloatND | None,\n    cont_marginal: FloatND | None,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    coh_grid: Float1D | None = ...,\n    envelope_segment_width: int = ...,\n    extra_savings: FloatND | None = ...,\n    extra_cont_value: FloatND | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,\n    interval_width: int = ...,\n    interval_indices: Int1D | None = ...,\n    query_status_slots: Literal[0] = ...,\n    collect_continuation_read_counts: Literal[False] = False,\n    return_owner: Literal[True],\n    retain_query: Literal[True],\n) -> _OwnedNBEGMQueryStep: ...\n\n\n@overload\ndef nbegm_per_interval_continuation_step_savings(\n    *,\n    cont_value: FloatND | None,\n    cont_marginal: FloatND | None,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    coh_grid: Float1D | None = ...,\n    envelope_segment_width: int = ...,\n    extra_savings: FloatND | None = ...,\n    extra_cont_value: FloatND | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,\n    interval_width: int = ...,\n    interval_indices: Int1D | None = ...,\n    query_status_slots: int = ...,\n    collect_continuation_read_counts: bool = False,\n    return_owner: Literal[False] = ...,\n    retain_query: bool = ...,\n) -> _NBEGMUnownedIntervalResult: ...\n\n\n@overload\ndef nbegm_per_interval_continuation_step_savings(\n    *,\n    cont_value: FloatND | None,\n    cont_marginal: FloatND | None,\n    liquid_grid: Float1D,\n    savings_grid: Float1D,\n    discount_factor: ScalarFloat,\n    preferences: Preferences,\n    coh_slopes: Float1D,\n    coh_intercepts: Float1D,\n    breakpoints: Float1D,\n    coh_grid: Float1D | None = ...,\n    envelope_segment_width: int = ...,\n    extra_savings: FloatND | None = ...,\n    extra_cont_value: FloatND | None = ...,\n    arithmetic: ComparisonArithmetic = ...,\n    feasibility_partition: ResolvedAxisPartition | None = ...,\n    feasible_interval_mask: BoolND | None = ...,\n    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,\n    interval_width: int = ...,\n    interval_indices: Int1D | None = ...,\n    query_status_slots: int = ...,\n    collect_continuation_read_counts: bool = False,\n    return_owner: bool = ...,\n    retain_query: bool = ...,\n) -> _NBEGMIntervalResult: ...\n\n"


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


def _retained_prefix_errors(tree: ast.Module) -> list[str]:
    """Check the overload declarations of the retained NB-EGM producer step."""
    errors: list[str] = []
    for name in _NB_PRODUCER_OVERLOAD_COUNTS:
        try:
            _nb_producer_implementation(tree=tree, name=name)
        except ValueError as error:
            errors.append(f"retained DC/NB dependency: {error}")
    try:
        _select_interval_winner_call(tree=tree, checker=sys.modules[__name__])
    except ValueError as error:
        errors.append(f"retained DC/NB dependency: {error}")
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


def _checked_dc_errors(*, tree: ast.Module, qualname: str) -> list[str]:
    """Check the overload declarations of one checked DC-EGM read."""
    try:
        select_checked_dc_runtime(
            tree=tree, qualname=qualname, checker=sys.modules[__name__]
        )
    except ValueError as error:
        return [f"checked DC: {error}"]
    return []


def _associated_saving_errors(tree: ast.Module) -> list[str]:
    """Check the overload declarations of the associated-saving queries."""
    errors: list[str] = []
    for name in _ASSOCIATED_SAVING_OVERLOAD_COUNTS:
        try:
            _associated_saving_implementation(tree=tree, name=name)
        except ValueError as error:
            errors.append(f"associated saving dependency: {error}")
    return errors


def _backward_output_layout_errors(tree: ast.Module) -> list[str]:
    """Pin native graph resolution and V/D publication through solve execution."""
    errors: list[str] = []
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
        if len(corridors) != 1:
            errors.append(
                "backward output-layout transport: solve publication corridor changed"
            )
    return errors


def _terminal_output_wrapper_errors(tree: ast.Module) -> list[str]:
    """Pin terminal decoration and its sole native graph delegation."""
    return _class_surface_errors(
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


def _corridor_errors(
    *,
    tree: ast.Module,
    outer_name: str,
    nested_name: str,
    class_name: str,
    fields: tuple[str, ...],
    simulate: bool,
) -> list[str]:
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
    if simulate and len(household) == 5 and _exact_action_axes(household[0]):
        if not _exact_member_split(household[1]):
            errors.append("simulate: member_Q split changed")
        if not _exact_collective_reducer_assignment(
            statement=household[2], simulate=True
        ):
            errors.append("simulate: collective argmax assignment changed")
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


# Each module name a checked collective or decider body reads, and the one binding
# it must resolve to: a builtin the module never binds, or the exact import or
# definition. The statement checks read the bodies, not name resolution, so a
# `def`, import, assignment or `global` write that rebinds one of these changes the
# readout while the bodies stay unchanged.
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
            "return *decision, physical, ~valid",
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
    for relative in _CERTIFIED_CORRIDOR_SOURCES:
        path = root / relative
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            actual_sha256 = code_seal(tree)
            expected_sha256 = _SOURCE_SEALS[relative]
            if actual_sha256 != expected_sha256:
                errors.append(
                    f"{relative}: source seal mismatch: expected {expected_sha256}, "
                    f"got {actual_sha256}"
                )
                offending.add(relative)
            parsed[relative] = tree
        except (KeyError, OSError, SyntaxError, UnicodeError, ValueError) as error:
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
    for relative, check in (
        (_REFINE_ENVELOPE_SOURCE, _child_native_errors),
        (_NBEGM_QUERY_SOURCE, _final_nested_errors),
        (DYNAMIC_BOUND_SOURCE, _borrowing_bound_errors),
        (_NB_PRODUCER_SOURCE, _retained_prefix_errors),
        (ASSOCIATED_SAVING_SOURCE, _associated_saving_errors),
        (
            "src/_lcm/solution/egm.py",
            functools.partial(_checked_dc_errors, qualname="_read_one_row_dc_child"),
        ),
        (
            "src/_lcm/egm/dcegm_query.py",
            functools.partial(_checked_dc_errors, qualname="DCEGMQuery.read_choices"),
        ),
    ):
        tree = parsed.get(relative)
        if tree is not None:
            new_errors = check(tree=tree)
            errors.extend(new_errors)
            if new_errors:
                offending.add(relative)
    max_tree = parsed.get(MAX_Q_SOURCE)
    if max_tree is not None:
        # The route checks read the tree with exact status wrappers erased.
        projected = _candidate_value_projection(max_tree)
        binding_errors = _productmap_binding_errors(
            tree=projected, outer_name="get_max_Q_over_a", nested_name="max_Q_over_a"
        )
        binding_errors += _productmap_binding_errors(
            tree=projected,
            outer_name="get_argmax_and_max_Q_over_a",
            nested_name="argmax_and_max_Q_over_a",
        )
        solve_errors = _corridor_errors(
            tree=projected,
            outer_name="get_max_Q_over_a",
            nested_name="max_Q_over_a",
            class_name="_HardMaxQOverA",
            fields=_HARD_MAX_KERNEL_FIELDS,
            simulate=False,
        )
        simulate_errors = _corridor_errors(
            tree=projected,
            outer_name="get_argmax_and_max_Q_over_a",
            nested_name="argmax_and_max_Q_over_a",
            class_name="_HardMaxArgmaxQOverA",
            fields=_HARD_MAX_KERNEL_FIELDS,
            simulate=True,
        )
        taste_solve_errors = _taste_corridor_errors(
            tree=projected,
            outer_name="get_max_Q_over_a",
            nested_name="max_Q_over_a",
            class_name="_SmoothedMaxQOverA",
            fields=_TASTE_KERNEL_FIELDS,
            simulate=False,
        )
        taste_simulate_errors = _taste_corridor_errors(
            tree=projected,
            outer_name="get_argmax_and_max_Q_over_a",
            nested_name="argmax_and_max_Q_over_a",
            class_name="_TasteShockArgmaxQOverA",
            fields=_TASTE_KERNEL_FIELDS,
            simulate=True,
        )
        taste_noise_errors = _taste_noise_errors(max_tree)
        wiring_errors = _max_builder_wiring_errors(projected)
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
    processing_tree = parsed.get(PROCESSING_SOURCE)
    if processing_tree is not None:
        new_errors = _processing_caller_errors(processing_tree)
        new_errors += _terminal_output_wrapper_errors(processing_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(PROCESSING_SOURCE)
    associated_saving_tree = parsed.get(ASSOCIATED_SAVING_SOURCE)
    if associated_saving_tree is not None:
        new_errors = _associated_saving_errors(tree=associated_saving_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(ASSOCIATED_SAVING_SOURCE)
    backward_tree = parsed.get(BACKWARD_INDUCTION_SOURCE)
    if backward_tree is not None:
        new_errors = _backward_output_layout_errors(backward_tree)
        errors.extend(new_errors)
        if new_errors:
            offending.add(BACKWARD_INDUCTION_SOURCE)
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


def _simulate_collective_edit(
    *, source: SourceText, original: str, replacement: str
) -> SourceText:
    """Replace one expression in the simulation method, preserving surrounding prose."""
    _, method = _method_definition(
        tree=ast.parse(source),
        class_name="_HardMaxArgmaxQOverA",
        method_name="__call__",
    )
    expected = _ast_key(ast.parse(original, mode="eval").body)
    matches = [
        item
        for item in ast.walk(method)
        if isinstance(item, ast.expr) and _ast_key(item) == expected
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one simulation expression {original!r}")
    node = matches[0]
    if node.end_lineno is None or node.end_col_offset is None:
        raise ValueError("Missing simulation expression span")
    # Python AST column offsets count UTF-8 bytes.
    encoded = source.encode()
    lines = encoded.splitlines(keepends=True)
    start = sum(map(len, lines[: node.lineno - 1])) + node.col_offset
    end = sum(map(len, lines[: node.end_lineno - 1])) + node.end_col_offset
    return (encoded[:start] + replacement.encode() + encoded[end:]).decode()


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
    mutations["collective_simulate:action_axis_slice"] = _simulate_collective_edit(
        source=source, original="Q_arr[..., index]", replacement="Q_arr[1:, ..., index]"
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
    mutations["collective_simulate:attribute_collective_argmax"] = (
        _simulate_collective_edit(
            source=source,
            original="collective_argmax_and_readout",
            replacement="candidate_filter.collective_argmax_and_readout",
        )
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
    "native_dispatch:late_action_overwrite": (
        GRID_SEARCH_SOURCE,
        "        out = compiled_cores[core_key](**arguments)",
        (
            '        if "choice" in arguments:\n'
            '            arguments = frozendict({**arguments, "choice": arguments["choice"] + 1})\n'
            "        out = compiled_cores[core_key](**arguments)"
        ),
    ),
    "native_builder:overwritten_action_menu": (
        GRID_SEARCH_SOURCE,
        "        arguments.update(\n",
        (
            '        if "choice" in state_action_space.actions:\n'
            '            arguments["choice"] = arguments["choice"][1:]\n'
            "        arguments.update(\n"
        ),
    ),
    "native_builder:edge_substitution_bypassed": (
        GRID_SEARCH_SOURCE,
        "if not self.edge_target_regimes:",
        "if self.edge_target_regimes:",
    ),
    "native_builder:edge_reference_overwrites_action": (
        GRID_SEARCH_SOURCE,
        '            "edge_reference_regime_to_V_arr": frozendict(',
        '            "choice": frozendict(',
    ),
    # Native single-array admission and source inventory; these controls are
    # semantic AST rejections, separate from executable topology evidence.
    # The grouped route dispatches the type-local decision family in place of
    # the ordinary one; both its selection and its dense reducer's Q/F pairing
    # are live candidate transport.
    "type_local_decision:reducer_reads_ordinary_q_and_f": (
        PROCESSING_SOURCE,
        "        Q_and_F_functions=type_local_Q_and_F_functions,\n        has_taste_shocks",
        "        Q_and_F_functions=Q_and_F_functions,\n        has_taste_shocks",
    ),
}


def supplemental_direct_flow_mutation_specs(
    *, repo_root: Path
) -> dict[str, dict[str, str]]:
    """Build explicit source controls outside the main registry."""
    specs = {}
    for name, (relative, old, new) in _SUPPLEMENTAL_SOURCE_MUTATIONS.items():
        original = (repo_root / relative).read_text(encoding="utf-8")
        if original.count(old) != 1 or old == new:
            raise ValueError(f"{name}: supplemental mutation anchor is not unique")
        mutated = original.replace(old, new)
        ast.parse(mutated, filename=relative)
        specs[name] = {"path": relative, "source": mutated}
    return specs


def direct_flow_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Return the candidate-transport mutation registry."""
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
    }
    specs.update(
        {
            name: {"path": GRID_SEARCH_SOURCE, "source": mutated}
            for name, mutated in grid_cases.items()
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

    specs.update({})

    processing_cases = {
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
    }
    specs.update(dependency_cases)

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
        "return *decision, physical, ~valid",
        "return *decision, physical, False",
    ),
    (
        "current_iid:omit_publication_status",
        "src/_lcm/solution/grid_search.py",
        "current_iid_invalid=current_iid_invalid,",
        "current_iid_invalid=None,",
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
        "current_iid:missing_implementation_proof",
        "src/_lcm/current_iid.py",
        "__MISSING_IMPLEMENTATION_PROOF__",
        "",
    ),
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


# These statements share a route diagnostic. Each must also fail its own check.
_STATEMENT_ERRORS = {
    "collective_simulate:action_axis_slice": "simulate: member_Q split changed",
    "collective_simulate:attribute_collective_argmax": "simulate: collective argmax assignment changed",
}


def run_direct_flow_mutation_controls(*, repo_root: Path) -> DirectMutationControls:
    """Show every fault-injection case is rejected by the statement analysis.

    Each case is written into a temporary copy of the certified sources with the
    code seal of its file renewed, so the seal cannot be what rejects it. A case
    counts as rejected when the clean tree verifies, the changed tree does not, no
    error is a seal error, and the error the case is named for is among them.
    The simulation split and reducer also require their own statement errors.
    """
    root = repo_root.resolve()
    clean = verify_direct_candidate_flow(repo_root=root)
    originals = {
        relative: (root / relative).read_text(encoding="utf-8")
        for relative in _CERTIFIED_CORRIDOR_SOURCES
    }
    populations = {
        name: build(repo_root=root) for name, build in _MUTATION_POPULATIONS.items()
    }
    specs: dict[str, dict[str, str]] = {}
    for population in populations.values():
        overlap = set(specs) & set(population)
        if overlap:
            raise ValueError(f"mutation names in two populations: {sorted(overlap)}")
        specs |= population
    diagnostics = {name: _mutation_diagnostic(name) for name in specs}
    cases: dict[str, MutationCase] = {}
    with tempfile.TemporaryDirectory() as raw:
        temp_root = Path(raw) / "repo"
        for relative, source in originals.items():
            target = temp_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding="utf-8")
        for name, spec in specs.items():
            relative = spec["path"]
            target = temp_root / relative
            target.write_text(spec["source"], encoding="utf-8")
            original_seal = _SOURCE_SEALS[relative]
            _SOURCE_SEALS[relative] = sha256_code(target)
            try:
                result = verify_direct_candidate_flow(repo_root=temp_root)
            finally:
                _SOURCE_SEALS[relative] = original_seal
                target.write_text(originals[relative], encoding="utf-8")
            cases[name] = {
                "path": relative,
                "rejected": (
                    clean["ok"]
                    and not result["ok"]
                    and not any(
                        "source seal mismatch" in error for error in result["errors"]
                    )
                    and any(
                        error.startswith(diagnostics[name])
                        for error in result["errors"]
                    )
                    and (
                        name not in _STATEMENT_ERRORS
                        or _STATEMENT_ERRORS[name] in result["errors"]
                    )
                ),
                "errors": result["errors"],
                "offending_paths": result["offending_paths"],
            }
    admitted = sorted(name for name, case in cases.items() if not case["rejected"])
    return {
        "clean": clean,
        "populations": {
            name: sorted(population) for name, population in populations.items()
        },
        "mutations": cases,
        "mutation_count": len(cases),
        "admitted_mutations": admitted,
        "all_rejected": clean["ok"] and not admitted,
    }


def _mutation_diagnostic(name: str) -> str:
    """Return the start of the error a case is named for."""
    if name.startswith("final_nested:"):
        return _final_nested_primary_diagnostic(name=name)
    if name.startswith("child_native:"):
        return _CHILD_NATIVE_DIAGNOSTIC
    if name not in _CASE_DIAGNOSTICS:
        raise ValueError(f"{name}: no declared error; add it to _CASE_DIAGNOSTICS")
    return _CASE_DIAGNOSTICS[name]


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
# The start of the error each kept case is named for. A case passes only when this
# error is among the verifier's errors; another check firing is not enough.
_CASE_DIAGNOSTICS = {
    "caller_simulate:attribute_simulation_phase": "simulate caller: certified program bundle is not published",
    "caller_simulate:live_taste_flag_rebinding": "simulate caller: live taste/program bindings changed",
    "caller_simulate:published_empty_mapping": "simulate caller: certified program bundle is not published",
    "candidate_materialization:grid_base_intercepts_to_jax": "grid base: Grid may contain only its docstring and the abstract coordinate materializer",
    "collective_simulate:action_axis_slice": "simulate: household corridor contains a non-allowlisted transformation",
    "collective_simulate:attribute_collective_argmax": "simulate: household corridor contains a non-allowlisted transformation",
    "collective_simulate:candidate_index_0": "simulate: household corridor contains a non-allowlisted transformation",
    "collective_simulate:candidate_index_1": "simulate: household corridor contains a non-allowlisted transformation",
    "collective_simulate:candidate_index_2": "simulate: household corridor contains a non-allowlisted transformation",
    "collective_simulate:candidate_index_3": "simulate: household corridor contains a non-allowlisted transformation",
    "collective_simulate:candidate_index_4": "simulate: household corridor contains a non-allowlisted transformation",
    "collective_simulate:candidate_index_5": "simulate: household corridor contains a non-allowlisted transformation",
    "collective_simulate:mt9_rank_permutation": "simulate: household corridor contains a non-allowlisted transformation",
    "collective_simulate:q_gap": "simulate: household corridor contains a non-allowlisted transformation",
    "collective_simulate:shape_axis": "simulate: household corridor contains a non-allowlisted transformation",
    "collective_solve:attribute_collective_readout": "solve: household corridor contains a non-allowlisted transformation",
    "collective_solve:candidate_index_0": "solve: household corridor contains a non-allowlisted transformation",
    "collective_solve:candidate_index_1": "solve: household corridor contains a non-allowlisted transformation",
    "collective_solve:candidate_index_2": "solve: household corridor contains a non-allowlisted transformation",
    "collective_solve:candidate_index_3": "solve: household corridor contains a non-allowlisted transformation",
    "collective_solve:candidate_index_4": "solve: household corridor contains a non-allowlisted transformation",
    "collective_solve:candidate_index_5": "solve: household corridor contains a non-allowlisted transformation",
    "collective_solve:inline_feasibility_transform": "solve: household corridor contains a non-allowlisted transformation",
    "collective_solve:q_order": "solve: household corridor contains a non-allowlisted transformation",
    "collective_solve:support_size": "solve: household corridor contains a non-allowlisted transformation",
    "decoupled_bound:action_adapter_bypassed": "Decoupled bound metadata: get_decoupled_Q_over_a.parts transport changed",
    "decoupled_bound:action_summary_disabled": "Decoupled bound metadata: get_decoupled_Q_over_a.parts transport changed",
    "decoupled_bound:ev1_simulate_return_wrong_status_owner": "Decoupled bound metadata: a readout return loses the actual summary",
    "decoupled_bound:ev1_solve_return_wrong_status_owner": "Decoupled bound metadata: a readout return loses the actual summary",
    "decoupled_bound:hard_return_wrong_status_owner": "Decoupled bound metadata: a readout return loses the actual summary",
    "decoupled_bound:readout_parts_recomputed": "Decoupled bound metadata: __call__.parts transport changed",
    "decoupled_bound:state_tiled_summary_disabled": "Decoupled bound metadata: tiled_productmap loses state summaries",
    "decoupled_bound:state_untiled_summary_disabled": "Decoupled bound metadata: productmap loses state summaries",
    "feasibility_summary:empty_count_reversed": "native feasibility summary: producer value or counters changed",
    "feasibility_summary:published_value_changed": "native feasibility summary: producer value or counters changed",
    "native_graph:duplicate_core_authority": "solve caller native program graph: _GridSearchPeriodKernel class surface changed",
    "native_graph:duplicate_legacy_builder_authority": "solve caller native program graph: _GridSearchPeriodKernel class surface changed",
    "native_graph:duplicate_legacy_cores_authority": "solve caller native program graph: _GridSearchPeriodKernel class surface changed",
    "native_graph:duplicate_streamed_core_authority": "solve caller native program graph: _GridSearchPeriodKernel class surface changed",
    "native_graph:duplicate_unwrapped_core_authority": "solve caller native program graph: _GridSearchPeriodKernel class surface changed",
    "shared_argmax:axis_reorder": "argmax reducer: action-axis move is not the exact order-preserving representation change",
    "shared_argmax:flatten_drop_last": "argmax reducer: action-axis flatten is not the exact shape-only representation change",
    "shared_collective:action_axis_prefix": "collective reducer: household argmax/readout differs from the exact allowlisted flow",
    "shared_collective:argmax_module_shadow": "collective reducer: module-level rebinding is not allowlisted",
    "shared_collective:early_candidate_return": "collective reducer: household argmax/readout differs from the exact allowlisted flow",
    "shared_collective:feasibility_inline_filter": "collective reducer: household argmax/readout differs from the exact allowlisted flow",
    "shared_collective:gather_next_candidate": "collective reducer: household argmax/readout differs from the exact allowlisted flow",
    "shared_collective:q_gap_filter": "collective reducer: household argmax/readout differs from the exact allowlisted flow",
    "shared_engine:action_order_reversed": "state-action space: StateActionSpace.action_names no longer publishes the full ordered candidate mapping",
    "shared_engine:actions_drop_last_candidate": "state-action space: StateActionSpace.actions no longer publishes the full ordered candidate mapping",
    "shared_engine:replace_drops_inherited_candidates": "state-action space: replace no longer preserves every inherited action mapping unless that mapping is explicitly replaced",
    "shared_logsum:axis_prefix": "logsum reducer: executable body differs from the exact full-value flow",
    "shared_logsum:import_rebinding": "logsum reducer: module-level rebinding is not allowlisted",
    "shared_logsum:q_gap_filter": "logsum reducer: executable body differs from the exact full-value flow",
    "shared_logsum:rank_early_return": "logsum reducer: executable body differs from the exact full-value flow",
    "shared_logsum:softmax_slice": "logsum reducer: executable body differs from the exact full-value flow",
    "shared_logsum:support_filter": "logsum reducer: executable body differs from the exact full-value flow",
    "shared_logsum:value_slice": "logsum reducer: executable body differs from the exact full-value flow",
    "shared_logsum:wrong_euler_gamma": "logsum reducer: Euler-Gamma centering constant changed",
    "shared_max:productmap_module_shadow": "max-Q builders: critical module bindings changed: {'productmap': (2, 1)}",
    "shared_taste_noise:batched_independent_draw": "taste noise: body is not one scaled mean-zero Gumbel draw per cell",
    "shared_taste_noise:cast_import_replaced": "taste noise: JAX/logsum import bindings changed",
    "shared_taste_noise:first_candidate_zeroed": "taste noise: body is not one scaled mean-zero Gumbel draw per cell",
    "shared_taste_noise:permuted_draw": "taste noise: body is not one scaled mean-zero Gumbel draw per cell",
    "shared_taste_noise:shared_draw": "taste noise: body is not one scaled mean-zero Gumbel draw per cell",
    "shared_taste_noise:wrong_scale": "taste noise: body is not one scaled mean-zero Gumbel draw per cell",
    "simulate:action_names_rebinding": "get_argmax_and_max_Q_over_a: pre-guard Q/action wiring differs from the allowlist",
    "simulate:attribute_productmap": "get_argmax_and_max_Q_over_a: action productmap is wrapped, filtered, batched, or does not consume the original Q_and_F",
    "simulate:builder_decorator_wrapper": "get_argmax_and_max_Q_over_a: builder decorators are not allowlisted",
    "simulate:builder_default_changed": "get_argmax_and_max_Q_over_a: builder signature or defaults changed",
    "simulate:return_bypasses_certified_reducer": "get_argmax_and_max_Q_over_a: certified reducer is not the exact mapped/returned route",
    "simulate:wrapped_productmap_input": "get_argmax_and_max_Q_over_a: action productmap is wrapped, filtered, batched, or does not consume the original Q_and_F",
    "simulation_state_action_space:caller_drops_inherited_candidates": "simulation state-action caller: adapter does not receive the exact params-completed base",
    "simulation_state_action_space:drops_inherited_candidates": "simulation state-action adapter: completed base actions are not preserved exactly while current states are installed",
    "solve:action_names_rebinding": "get_max_Q_over_a: pre-guard Q/action wiring differs from the allowlist",
    "solve:attribute_productmap": "get_max_Q_over_a: action productmap is wrapped, filtered, batched, or does not consume the original Q_and_F",
    "solve:builder_decorator_wrapper": "get_max_Q_over_a: builder decorators are not allowlisted",
    "solve:builder_default_changed": "get_max_Q_over_a: builder signature or defaults changed",
    "solve:dormant_certified_reducer": "get_max_Q_over_a: certified reducer is not the exact mapped/returned route",
    "solve:wrapped_productmap_input": "get_max_Q_over_a: action productmap is wrapped, filtered, batched, or does not consume the original Q_and_F",
    "streaming_classifier:category_suffix_selected": "solve caller: action-streaming disposition contract changed",
    "streaming_classifier:ev1_reason_changed": "solve caller: action-streaming disposition contract changed",
    "streaming_collective_hard_max:signed_zero_normalization_bypassed": "argmax reducer: the lexicographic household reduction changed",
    "taste_shock_simulate:all_feasible": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:attribute_q_and_f": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:attribute_with_signature": "taste-shock simulate: the taste-shock arm of 'get_argmax_and_max_Q_over_a' does not bind 'argmax_and_max_Q_over_a' to one signature-wrapped kernel",
    "taste_shock_simulate:candidate_index_0": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:candidate_index_1": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:candidate_index_2": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:candidate_index_3": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:candidate_index_4": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:candidate_index_5": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:captured_axis_rebinding": "get_argmax_and_max_Q_over_a: taste-route guard or discrete-axis count is rebound",
    "taste_shock_simulate:continuous_axis_mismatch": "decider reducer: decider choice differs from the exact allowlisted flow",
    "taste_shock_simulate:discrete_slice": "household taste helpers: simulated draw differs from the exact allowlisted flow",
    "taste_shock_simulate:inline_f_transform": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:inline_q_transform": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:intermediate_support": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:mt10_rank_permutation": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:noise_shape": "household taste helpers: simulated draw differs from the exact allowlisted flow",
    "taste_shock_simulate:noisy_value_return": "household taste helpers: simulated draw differs from the exact allowlisted flow",
    "taste_shock_simulate:q_gap": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:q_order": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:reshape_drop": "decider reducer: decider choice differs from the exact allowlisted flow",
    "taste_shock_simulate:shape_axis": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:support_size": "taste-shock simulate: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_simulate:wrong_continuous_count": "decider reducer: decider choice differs from the exact allowlisted flow",
    "taste_shock_simulate:wrong_continuous_index": "household taste helpers: simulated draw differs from the exact allowlisted flow",
    "taste_shock_simulate:wrong_discrete_count": "decider reducer: decider choice differs from the exact allowlisted flow",
    "taste_shock_simulate:wrong_stride": "household taste helpers: simulated draw differs from the exact allowlisted flow",
    "taste_shock_solve:all_feasible": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:attribute_q_and_f": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:attribute_with_signature": "taste-shock solve: the taste-shock arm of 'get_max_Q_over_a' does not bind 'max_Q_over_a' to one signature-wrapped kernel",
    "taste_shock_solve:candidate_index_0": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:candidate_index_1": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:candidate_index_2": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:candidate_index_3": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:candidate_index_4": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:candidate_index_5": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:captured_axis_rebinding": "get_max_Q_over_a: taste-route guard or discrete-axis count is rebound",
    "taste_shock_solve:continuous_axis_prefix": "decider reducer: decider choice differs from the exact allowlisted flow",
    "taste_shock_solve:continuous_max_slice": "decider reducer: decider choice differs from the exact allowlisted flow",
    "taste_shock_solve:inline_f_transform": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:inline_q_transform": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:intermediate_support": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:logsum_axis_prefix": "decider reducer: expected values differs from the exact allowlisted flow",
    "taste_shock_solve:logsum_value_slice": "decider reducer: expected values differs from the exact allowlisted flow",
    "taste_shock_solve:q_gap": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:q_order": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:scale_transform": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:shape_axis": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:support_size": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "taste_shock_solve:wrong_return": "taste-shock solve: executable body differs from the exact raw-Q/F full reduction",
    "terminal_wrapper:duplicate_legacy_authority": "terminal output-layout wrapper: _TerminalCarryPeriodKernel class surface changed",
    "current_iid:detour_host_replay_status": "current IID adapter: replay omits mandatory integrity",
    "current_iid:detour_host_solve_status": "current IID adapter: solve forwarding or mandatory integrity changed",
    "current_iid:missing_implementation_proof": "current IID adapter: expected one top-level class '_CurrentIIDDraw', found 0",
    "current_iid:omit_dense_wrap": "current IID adapter: get_max_Q_over_a must forward its canonical reducer immediately before real-state mapping",
    "current_iid:omit_publication_status": "current IID adapter: solve publication omits mandatory integrity",
    "current_iid:omit_replay_status": "current IID adapter: _replay_output forwarding or mandatory integrity changed",
    "current_iid:omit_solve_status": "current IID adapter: _integrate_nodes forwarding or mandatory integrity changed",
    "current_iid:omit_stream_wrap": "current IID adapter: get_streaming_max_Q_over_a must forward its canonical reducer immediately before real-state mapping",
    "current_iid:rewire_dense_reducer": "current IID adapter: get_max_Q_over_a must forward its canonical reducer immediately before real-state mapping",
    "current_iid:rewire_physical_reducer": "current IID adapter: _CurrentIIDExpectation.__call__ forwarding or mandatory integrity changed",
    "current_iid:rewire_stream_reducer": "current IID adapter: get_streaming_max_Q_over_a must forward its canonical reducer immediately before real-state mapping",
    "current_iid:wrong_dense_guard": "current IID adapter: get_max_Q_over_a must forward its canonical reducer immediately before real-state mapping",
    "current_iid:wrong_stream_guard": "current IID adapter: get_streaming_max_Q_over_a must forward its canonical reducer immediately before real-state mapping",
    "native_dispatch:late_action_overwrite": "solve caller: _GridSearchPeriodKernel.__call__ argument delivery changed",
    "native_builder:overwritten_action_menu": "solve caller shared argument builder: _GridSearchArgumentBuilder.__call__ transport changed",
    "native_builder:edge_substitution_bypassed": "solve caller shared argument builder: _GridSearchArgumentBuilder._with_edge_substitution transport changed",
    "native_builder:edge_reference_overwrites_action": "solve caller shared argument builder: _GridSearchArgumentBuilder._edge_reference_args transport changed",
    "type_local_decision:reducer_reads_ordinary_q_and_f": "simulate caller: live type_local_per_agent_decisions transport changed",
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
    "combined_source:bounded_parts_owner": "Decoupled bound metadata: get_decoupled_Q_over_a.parts transport changed",
    "combined_source:disabled_constructor_absent": "Decoupled bound metadata: get_decoupled_Q_over_a.parts transport changed",
    "combined_source:ordinary_state_summary": (
        "Decoupled bound metadata: productmap loses state summaries"
    ),
    "combined_source:tiled_state_summary": (
        "Decoupled bound metadata: tiled_productmap loses state summaries"
    ),
    "combined_source:hard_return_summary": "Decoupled bound metadata: a readout return loses the actual summary",
    "combined_source:ev1_value_return_summary": "Decoupled bound metadata: a readout return loses the actual summary",
    "combined_source:ev1_sample_return_summary": "Decoupled bound metadata: a readout return loses the actual summary",
    "combined_source:single_action_evaluation": (
        "Decoupled bound metadata: __call__.evaluated transport changed"
    ),
}


def retained_prefix_mutation_specs(*, repo_root: Path) -> dict[str, dict[str, str]]:
    """Keep finite retained-read counterexamples separate from every old registry."""
    specs = {}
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


# Every fault-injection population the self-test runs, by builder name.
_MUTATION_POPULATIONS: dict[str, MutationBuilder] = {
    "direct_flow": direct_flow_mutation_specs,
    "supplemental": supplemental_direct_flow_mutation_specs,
    "current_iid": current_iid_mutation_specs,
    "decoupled_bound": decoupled_bound_mutation_specs,
    "retained_prefix": retained_prefix_mutation_specs,
    "final_nested": final_nested_mutation_specs,
    "child_native": child_native_mutation_specs,
}
