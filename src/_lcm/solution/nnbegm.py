"""The N-NB-EGM solver: nested outer search around an NB-EGM inner solve.

`NNBEGM` runs the NEGM-style outer keeper/adjuster search over a durable
margin with an inner `NBEGM` consumption-saving solve, so declared liquid
kinks, jumps, and hard constraints keep their exact NB-EGM treatment inside
every outer candidate. The regime owns both margins' DAG role names; the
public solver contains numerical configuration only, and a private bound
companion carries the resolved names into the kernels.

The kernel-building imports are function-local so the public `lcm.solvers`
façade stays a thin re-export that pulls in no numerical engine modules.
"""

import functools
import inspect
import logging
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field, fields, replace
from typing import ClassVar, cast

import jax
import jax.numpy as jnp
import numpy as np
from beartype import beartype
from dags import concatenate_functions

from _lcm.beartype_conf import REGIME_CONF
from _lcm.constraints.routes import ConstraintRoute
from _lcm.continuation import EGMContinuationLayout, EGMContinuationSpec
from _lcm.egm.adaptive_nbegm_producer import (
    fold_executed_summaries,
    prepare_nested_inner_kernels,
)
from _lcm.egm.branch_aggregation import (
    DeterministicOuterMaximum,
    OuterBranchAggregator,
    UniformObservedFixedCost,
)
from _lcm.egm.carry import EGMCarry
from _lcm.egm.nbegm_query_model import NBEGMQueryModel
from _lcm.egm.nested_floor import PreparedNestedFloor
from _lcm.egm.nested_published_policy import (
    NestedEGMSimPolicy,
    OuterPolicyBank,
    derive_inner_sim_policy,
)
from _lcm.egm.numeric_inverse import numeric_inverse_marginal_utility
from _lcm.egm.outer_candidates import (
    OuterCandidateResult,
    build_outer_candidate_bank,
)
from _lcm.egm.outer_carry import collapse_continuous_candidate_bank
from _lcm.egm.outer_inversion import (
    DeclaredOuterInverse,
    abstract_like,
    certify_declared_outer_inverse,
    invert_declared_outer_target,
)
from _lcm.egm.outer_refinement import refine_outer_mesh
from _lcm.egm.outer_replay_capability import (
    OuterReplayCapability,
    fail_if_continuous_outer_replay_is_unsupported,
    resolve_outer_replay_capability,
)
from _lcm.egm.outer_search import AdaptiveOuterMesh, FiniteOuterGrid, OuterSearch
from _lcm.egm.published_policy import (
    EGMSimPolicy,
    NBEGMGridPolicy,
    NNBEGMSimPolicy,
)
from _lcm.egm.query_data import EGMQueryData
from _lcm.engine import ParamCheck, StateActionSpace
from _lcm.execution.core_program import (
    CoreArgumentBuilder,
    CoreArguments,
    CoreBuildContext,
    CoreProgram,
    ValueRead,
    core_program_graph,
    core_program_order,
)
from _lcm.grids import ContinuousGrid, Grid
from _lcm.grids.materialization import admitted_grid_extent
from _lcm.materialization import DatedGenerationMaterializer
from _lcm.params.edges import regime_kernel_params
from _lcm.post_decision_bound import PostDecisionBoundSpec
from _lcm.solution.continuation_reads import (
    rekeyed_value_reads,
)
from _lcm.solution.contract import (
    GENERATED_REPLAY_AUTHORITY,
    ConstraintRouteContext,
    ContinuationPayload,
    GeneratedReplayAuthority,
    PeriodKernel,
    SolutionKernels,
    Solver,
    SolverBuildContext,
    SolverModelContext,
    TargetReaderCapabilities,
    TwoMarginSolver,
    _BoundLiquidMargin,
    _BoundOuterContinuousMargin,
    one_member_utility_name,
)
from _lcm.solution.feasibility import (
    ChildStatusKernelOutput,
    ContinuationReadCounts,
    FeasibilityKernelOutput,
    QueryInputStatus,
    count_current_feasibility,
    merge_continuation_read_counts,
    merge_query_input_status,
)
from _lcm.solution.member_axis import (
    drop_member_axis,
    publishes_value,
    with_member_axis,
)
from _lcm.solution.nbegm import (
    NBEGM,
    _BoundNBEGM,
    _NBEGMNestedKernelOutput,
    _RideAlongNBEGMPeriodKernel,
    _validate_nbegm_case_piece_declarations,
    proved_post_decision_of,
    ride_along_carry_reads,
)
from _lcm.solution.negm import (
    OUTER_CANDIDATE_AXIS,
    _fail_if_outer_grid_is_stochastic,
    _stack_carry_template,
    _with_no_adjustment_outer_function,
    _with_outer_post_decision,
    _without_outer_post_decision,
)
from _lcm.solution.periodization import (
    resolve_solver_build_context,
    restrict_solver_build_context_to_period_group,
    solver_period_group_key,
)
from _lcm.solution.solver_diagnostics import SolverDiagnostics
from _lcm.time import TimeAxis
from _lcm.transition_plans import SupportOrigin
from _lcm.typing import (
    EconFunction,
    EconFunctionArg,
    EconFunctionsMapping,
    FlatParams,
    FlatRegimeParams,
    PytreeValue,
    ReferenceName,
    RegimeName,
    SimulationPolicy,
)
from _lcm.utils.containers import unique_in_order, values_in_order
from lcm._solver_api.capabilities import SolverExecutionCapabilities
from lcm._solver_api.shared_cache import SharedCache
from lcm.exceptions import (
    ModelInitializationError,
    RegimeInitializationError,
    UnrepresentableOuterCandidateError,
)
from lcm.grids import DiscreteGrid
from lcm.solver_api import (
    EGM_CONTINUATION,
    EGM_ENDOGENOUS_COORDINATE,
    SIMULATION_POLICY,
    SOLVER_DIAGNOSTICS,
    ArtifactKey,
    ContinuationCapabilities,
    KernelOutput,
)
from lcm.typing import (
    ActionName,
    BoolND,
    Float1D,
    FloatND,
    FunctionName,
    IntND,
    ScalarFloat,
    StateName,
)
lazy from _lcm.egm.nbegm_constraint_boundaries import (
    build_nbegm_feasibility_boundary_compiler,
)
lazy from _lcm.egm.nbegm_routes import case_piece_routes
lazy from _lcm.egm.nnbegm_validation import validate_nnbegm_regime
lazy from _lcm.egm.outer_envelope import stack_candidate_carries
lazy from _lcm.egm.validation import (
    fail_if_declared_lower_bound_disagrees_with_the_grid,
    fail_if_kernel_grids_withhold_their_points,
)
lazy from _lcm.solution.negm import _stack_owned_carry_template
lazy from lcm.exceptions import ExecutionPlanningError


@beartype(conf=REGIME_CONF)
@dataclass(frozen=True, kw_only=True)
class NNBEGM(TwoMarginSolver):
    """N-NB-EGM — an outer durable grid search over inner 1-D NB-EGM solves.

    The regime carries two continuous margins. The outer post-decision margin
    (a durable/illiquid stock) is selected by a finite search: a *keeper* holds
    it unchanged for free, and an *adjuster* sweep binds it to each exogenous
    outer-grid node. Conditional on the outer node, the remaining problem is a
    one-dimensional consumption-saving solve on the liquid state, handled by
    the inner `NBEGM` config — so declared liquid kinks, jumps, and hard
    constraints keep their exact NB-EGM treatment inside every outer candidate.

    The outer axis is collapsed by `V = max(V_keeper, max_j W_j)`; the solution
    is exact relative to the finite outer candidate set (grid plus keeper). The
    published continuation is the pointwise upper envelope of the candidates'
    carry rows on the shared liquid state grid — a finite-grid (bridged) outer
    envelope, so the inner config must not publish jump-topology rows.

    No outer Euler condition is assumed: adjustment frictions and caps make a
    second Euler inversion unreliable, which is the reason to nest rather than
    to solve two coupled first-order conditions (that case belongs to
    the two-continuous-state solver published with its own paper).
    """

    @property
    def capabilities(self) -> SolverExecutionCapabilities:
        """Describe this configured solver without building numerical kernels."""
        return SolverExecutionCapabilities(
            required_declaration=(
                "NestedConsumptionSavingsRegime with liquid and outer margins"
            ),
            problem_shape="NBEGM inner solve inside a finite or adaptive outer search",
            prerequisites=(
                "Inner NBEGM contract plus compatible outer search and branch "
                "aggregation; no EV1 taste shocks"
            ),
            main_tradeoff=(
                "Declared budget topology inside each outer candidate adds structural "
                "and computational cost"
            ),
            reduced_axes=self.inner.capabilities.reduced_axes,
            tiled_axes=self.inner.capabilities.tiled_axes,
            host_axes=("outer_candidate",),
            host_driven_programs=("adjuster:main", "adjuster:replay"),
            supports_ev1_taste_shocks=False,
            supports_nonlinear_certainty_equivalent=self.inner.capabilities.supports_nonlinear_certainty_equivalent,
        )

    inner: NBEGM
    """Numerical configuration of the inner 1-D NB-EGM solve."""

    outer_search: OuterSearch
    """How the outer margin's candidates are generated and refined.

    `FiniteOuterGrid` reproduces the historical finite-candidate behavior;
    `AdaptiveOuterMesh` is the canonical continuous-outer approximation. The
    strategy carries its own numerics, including any batch size."""

    def __post_init__(self) -> None:
        _fail_if_inner_is_not_nbegm(self.inner)
        search = self.outer_search
        match search:
            case FiniteOuterGrid():
                _fail_if_outer_grid_is_stochastic(search.grid)
            case AdaptiveOuterMesh():
                _fail_if_outer_grid_is_stochastic(search.initial_grid)
            case _:
                pass

    @property
    def transition_local_lottery_origins(self) -> frozenset[SupportOrigin]:
        """Both nested roles are inner ride-along NB-EGM solves; they read its draws."""
        return self.inner.transition_local_lottery_origins

    def _fail_if_aggregation_is_unsupported(
        self, aggregator: OuterBranchAggregator
    ) -> None:
        """State which declared aggregations this configuration can execute.

        The declaration itself belongs to the regime's outer margin; the solver
        answers only whether its kernels can aggregate it here, under the
        configured outer search.
        """
        _fail_if_aggregator_unsupported(aggregator)
        if isinstance(aggregator, UniformObservedFixedCost) and not isinstance(
            self.outer_search, AdaptiveOuterMesh
        ):
            msg = (
                "UniformObservedFixedCost aggregates the keeper/adjuster "
                "branches through the continuous collapse, so a regime "
                "declaring `adjustment_cost=UniformObservedFixedCost(...)` "
                "needs `outer_search=AdaptiveOuterMesh(...)` on its NNBEGM."
            )
            raise RegimeInitializationError(msg)

    def _with_margins(
        self,
        *,
        liquid: _BoundLiquidMargin,
        outer: _BoundOuterContinuousMargin,
    ) -> _BoundNNBEGM:
        """Bind both regime-owned margins into a private runtime config."""
        aggregator = outer.adjustment_cost or DeterministicOuterMaximum()
        self._fail_if_aggregation_is_unsupported(aggregator)
        kwargs = {
            field.name: getattr(self, field.name)
            for field in fields(NNBEGM)
            if field.name != "inner"
        }
        inner = self.inner._with_liquid_margin(liquid)  # noqa: SLF001
        return _BoundNNBEGM(
            **kwargs,
            inner=inner,
            outer_action=outer.action,
            outer_state=outer.state,
            outer_post_decision=outer.post_decision_state,
            outer_no_adjustment_candidate=outer.no_adjustment,
            branch_aggregator=aggregator,
        )

    @property
    def required_continuation_keys(self) -> frozenset[ArtifactKey]:
        """NNBEGM runs an inner NB-EGM solve that inverts the Euler equation."""
        return frozenset({EGM_CONTINUATION})

    @property
    def required_continuation_capabilities(self) -> ContinuationCapabilities:
        """The EGM step reads the target's value and its marginal in resources."""
        return ContinuationCapabilities(
            value=True, marginal_states=frozenset({EGM_ENDOGENOUS_COORDINATE})
        )

    def declare_continuation_reads(
        self, *, kernels: SolutionKernels, context: SolverBuildContext
    ) -> SolutionKernels:
        """Declare the carry leaves both nested roles read.

        The keeper and the adjuster each receive the whole rolling continuation
        mapping, so each names one read per published leaf of the targets its
        period reaches. Both roles declaring is what leaves the nested dispatch
        node without an undeclared reader, so the liveness ledger pins the
        declared leaves rather than every reachable one. Each planned inner
        read resolves into a transfer that replaces one leaf inside the target's
        carry, including when an adaptive host loop schedules the outer nodes.
        """
        return replace(
            kernels,
            period_kernels=frozendict(
                {
                    period: _with_declared_nested_reads(
                        kernel=kernel, context=context, period=period
                    )
                    for period, kernel in kernels.period_kernels.items()
                }
            ),
        )

    @property
    def supports_nonlinear_certainty_equivalent(self) -> bool:
        """The inner NB-EGM solve inverts the recursive Euler equation."""
        return self.inner.supports_nonlinear_certainty_equivalent

    @property
    def egm_continuation_layout(self) -> EGMContinuationLayout:
        """Describe the carry published by the configured outer search."""
        if isinstance(self.outer_search, FiniteOuterGrid):
            try:
                extent = admitted_grid_extent(spec=self.outer_search.grid)
            except ExecutionPlanningError:
                extent = int(self.outer_search.grid.to_jax().shape[0])
            return replace(
                self.inner.egm_continuation_layout, n_stacked_candidates=extent + 1
            )
        return self.inner.egm_continuation_layout

    @property
    def publishes_simulation_policy(self) -> bool:
        """Request collection of the self-describing nested replay payload.

        Canonical processing also installs `NNBEGMPolicyRead` as the consuming-route
        marker used by labelled-result preflight. This solver-side declaration keeps
        policy collection explicit for legacy automatic solve/simulate paths; the
        payload itself still names the actions, state, and search settings its reader
        needs.
        """
        return True

    def build_constraint_routes(
        self, *, context: ConstraintRouteContext
    ) -> tuple[ConstraintRoute, ...]:
        """Declare the two routes the nested solve walks in the solve phase.

        The outer margin is selected by a finite search whose two branches reach
        the inner solve through *different* function pools: the adjuster's has
        the outer post-decision function removed and its name promoted to a
        bound parameter, the keeper's has that function replaced by the
        no-adjustment law. A site carries the pool it is entered with, so the
        two branches are two routes rather than one described twice.

        Both inherit the inner kernel's declaration of what can happen along
        them, since the inner case-piece solve is the only place a liquid
        constraint could be met and it evaluates none.
        """
        if context.phase == "simulate":
            return case_piece_routes(
                context=context,
                post_decision_function=proved_post_decision_of(solver=self.inner),
                bound_spec=getattr(self.inner, "post_decision_bound", None),
                solver_path=("nnbegm",),
            )
        bound = cast("_BoundNNBEGM", self)
        boundary_compilers = (
            build_nbegm_feasibility_boundary_compiler(
                liquid_state=bound.inner.continuous_state
            ),
        )
        return tuple(
            route
            for branch, pool in (
                (
                    "adjuster",
                    _without_outer_post_decision(
                        functions=context.functions,
                        outer_post_decision=bound.outer_post_decision,
                    ),
                ),
                (
                    "keeper",
                    _with_no_adjustment_outer_function(
                        functions=context.functions,
                        durable_state=bound.outer_state,
                        outer_post_decision=bound.outer_post_decision,
                        no_adjustment_func=(
                            context.functions[bound.outer_no_adjustment_candidate]
                            if bound.outer_no_adjustment_candidate is not None
                            else None
                        ),
                    ),
                ),
            )
            for route in case_piece_routes(
                context=context,
                post_decision_function=proved_post_decision_of(solver=bound.inner),
                bound_spec=bound.inner.post_decision_bound,
                solver_path=("nnbegm", branch),
                function_pool=pool,
                boundary_compilers=boundary_compilers,
            )
        )

    def validate_model(self, *, context: SolverModelContext) -> None:
        """Validate the nested contract, kernel grids, and borrowing limit."""
        user_regime = context.user_regimes[context.regime_name]
        _fail_if_nnbegm_phase_variation(
            regime_name=context.regime_name,
            variations=context.phase_variation_paths,
        )
        validate_nnbegm_regime(
            regime_name=context.regime_name,
            user_regime=user_regime,
            shock_node_states=context.shock_node_states,
        )
        bound = cast("_BoundNNBEGM", self)
        outer_state = bound.outer_state
        liquid = bound.inner.continuous_state
        kernel_grids: dict[str, Grid] = {
            "inner savings grid": bound.inner.savings_grid,
            f"grid of the outer state '{outer_state}'": cast(
                "Grid", user_regime.states[outer_state]
            ),
            f"grid of the liquid state '{liquid}'": cast(
                "Grid", user_regime.states[liquid]
            ),
        }
        match bound.outer_search:
            case FiniteOuterGrid():
                kernel_grids["outer grid"] = bound.outer_search.grid
            case AdaptiveOuterMesh():
                kernel_grids["outer grid"] = bound.outer_search.initial_grid
        fail_if_kernel_grids_withhold_their_points(
            grids=frozendict(kernel_grids),
            regime_name=context.regime_name,
            solver_name="NNBEGM",
        )
        _fail_if_the_outer_search_leaves_the_outer_state_domain(
            regime_name=context.regime_name,
            outer_state=outer_state,
            outer_state_grid=cast("Grid", user_regime.states[outer_state]),
            outer_search=bound.outer_search,
        )
        fail_if_declared_lower_bound_disagrees_with_the_grid(
            regime_name=context.regime_name,
            user_regime=user_regime,
            solver=bound.inner,
            solver_name="NNBEGM",
        )
        _validate_nbegm_case_piece_declarations(context=context, solver=bound.inner)

    def validate_build(self, *, context: SolverBuildContext) -> None:
        """Apply the inner solver's build-time gates to the liquid margin.

        The inner NB-EGM kernels run unchanged inside every outer candidate, so
        a piece that hides branching breaks the inner Euler inversion here
        exactly as it would under a bare `NBEGM`, and declared taste shocks are
        ignored by the inner envelopes here exactly as they would be there. The
        smoothness gate is pointed at the inner spec's Euler state rather than
        the regime's first state, because the regime also carries the outer
        margin the pieces never see.
        """
        bound = cast("_BoundNNBEGM", self)
        bound.inner.validate_build(context=context)

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        """Build one nested period adapter per period, wrapping inner kernels."""
        return self._build_owned_period_kernels(context=context, materializer=None)[0]

    def _build_owned_period_kernels[M: DatedGenerationMaterializer | None](  # noqa: C901, PLR0912, PLR0915
        self,
        *,
        context: SolverBuildContext,
        materializer: M,
    ) -> tuple[SolutionKernels, M]:
        r"""Build one nested period adapter per period, wrapping inner kernels.

        The kernels come with the owner, which holds the grids and templates the
        build placed.

        Mirrors the NEGM keeper/adjuster split with an NB-EGM inner:

        - the *adjuster* strips the outer post-decision transition and admits
          the outer value as a flat param bound per outer-grid node;
        - the *keeper* injects $s_t^\textit{post-dec} = keep(\textit{durable}_t)$
          into the econ functions, so the durable becomes a genuine passive
          ride-along state.
        """
        bound = cast("_BoundNNBEGM", self)
        query_model = (context.nbegm_query_models or {}).get(context.regime_name)
        inner_models, grouped_periods = _nnbegm_query_period_groups(
            context=context, query_model=query_model, outer_search=bound.outer_search
        )

        adjuster_by_period: dict[int, _RideAlongNBEGMPeriodKernel] = {}
        keeper_by_period: dict[int, _RideAlongNBEGMPeriodKernel] = {}
        period_group_keys: dict[int, Hashable] = {}
        resolved_by_period: dict[int, SolverBuildContext] = {}
        outer_target_function_by_period: dict[
            int, Callable[..., frozendict[str, FloatND]]
        ] = {}
        grouped_param_checks = []
        reader_capabilities: frozendict[int, TargetReaderCapabilities] = frozendict()
        query_input_authorities: frozendict[
            int,
            tuple[
                tuple[RegimeName, int, PostDecisionBoundSpec],
                ...,
            ],
        ] = frozendict()
        reader_periods: frozenset[int] = frozenset()
        keeper_continuation_spec = None
        for group_key, periods in grouped_periods:
            # The complete key above has already established that every period in
            # this group may share one concrete inner build. Resolve that pool once,
            # then narrow only the source regime's active-period tuple before handing
            # it to NBEGM. Otherwise the inner builder pairs this representative pool
            # with foreign periods and retains checks for combinations the model never
            # evaluates. The target regimes' lifecycle metadata remains intact.
            group_periods = periods
            representative_period = group_periods[0]
            keeper_role_model = _bind_nnbegm_keeper_query_model(
                inner_models=inner_models, representative_period=representative_period
            )
            resolved = resolve_solver_build_context(
                context=context, period=representative_period
            )
            group_context = restrict_solver_build_context_to_period_group(
                context=resolved,
                periods=group_periods,
            )
            adjuster_context = replace(
                group_context,
                functions=_without_outer_post_decision(
                    functions=group_context.functions,
                    outer_post_decision=bound.outer_post_decision,
                ),
                flat_param_names=context.flat_param_names | {bound.outer_post_decision},
                constraint_plan=(
                    None
                    if context.constraint_plan is None
                    else context.constraint_plan.for_solver_path(
                        solver_path=("nnbegm", "adjuster")
                    )
                ),
            )
            if inner_models is not None:
                adjuster_context = replace(
                    adjuster_context,
                    nbegm_source_query_model=inner_models["adjuster"],
                )
            # The inner kernels publish values without the member axis; the
            # republished programs append it.
            adjuster_group, materializer = (
                bound.inner._build_owned_inner_period_kernels(  # noqa: SLF001
                    context=adjuster_context, materializer=materializer
                )
            )
            no_adjustment_func = (
                group_context.functions[bound.outer_no_adjustment_candidate]
                if bound.outer_no_adjustment_candidate is not None
                else None
            )
            # The keeper computes the post-decision from the durable leaf instead
            # of taking it as a bound param, so the declared law again stands.
            keeper_context = replace(
                group_context,
                functions=_with_no_adjustment_outer_function(
                    functions=group_context.functions,
                    durable_state=bound.outer_state,
                    outer_post_decision=bound.outer_post_decision,
                    no_adjustment_func=no_adjustment_func,
                ),
                constraint_plan=(
                    None
                    if context.constraint_plan is None
                    else context.constraint_plan.for_solver_path(
                        solver_path=("nnbegm", "keeper")
                    )
                ),
            )
            if inner_models is not None:
                keeper_context = replace(
                    keeper_context,
                    nbegm_source_query_model=inner_models["keeper"],
                )
            keeper_group, materializer = bound.inner._build_owned_inner_period_kernels(  # noqa: SLF001
                context=keeper_context, materializer=materializer
            )
            group_capabilities, group_authorities = _nnbegm_reader_contracts(
                keeper=keeper_group,
                adjuster=adjuster_group,
                periods=group_periods,
                seen_periods=reader_periods,
            )
            reader_periods |= frozenset(group_periods)
            reader_capabilities |= group_capabilities
            query_input_authorities |= group_authorities
            outer_target_function = _nnbegm_outer_replay_function(
                functions=group_context.functions,
                outer_post_decision=bound.outer_post_decision,
                outer_no_adjustment_candidate=bound.outer_no_adjustment_candidate,
            )
            for period in group_periods:
                resolved_by_period[period] = group_context
                adjuster_by_period[period] = _ride_along_inner_kernel(
                    kernel=adjuster_group.period_kernels[period], role="adjuster"
                )
                keeper_by_period[period] = _ride_along_inner_kernel(
                    kernel=keeper_group.period_kernels[period], role="keeper"
                )
                if keeper_role_model is not None:
                    keeper_by_period[period], adjuster_by_period[period] = (
                        _prepare_nnbegm_query_inner_pair(
                            keeper=keeper_by_period[period],
                            adjuster=adjuster_by_period[period],
                            role_model=keeper_role_model,
                            group_context=group_context,
                        )
                    )
                # The outer key selected this build; the two inner builds may
                # split it further, so both of their keys ride along.
                period_group_keys[period] = (
                    "nnbegm",
                    group_key,
                    adjuster_group.period_group_keys.get(period),
                    keeper_group.period_group_keys.get(period),
                )
                outer_target_function_by_period[period] = outer_target_function
            grouped_param_checks.extend(adjuster_group.param_checks)
            grouped_param_checks.extend(keeper_group.param_checks)
            if keeper_continuation_spec is None:
                keeper_continuation_spec = keeper_group.continuation_spec
        keeper_egm_spec = cast("EGMContinuationSpec | None", keeper_continuation_spec)
        inner_template = None if keeper_egm_spec is None else keeper_egm_spec.template
        _fail_if_inner_carry_rows_not_grid_aligned(inner=bound.inner)
        if not (
            context.constraint_plan and context.constraint_plan.compiled_boundaries
        ):
            _fail_if_nnbegm_carry_publishes_topology_rows(template=inner_template)
        search = self.outer_search
        build_kernel: Callable[..., _NNBEGMPeriodKernel]
        match search:
            case FiniteOuterGrid():
                build_kernel = functools.partial(
                    _FiniteNNBEGMPeriodKernel, outer_search=search
                )
                if materializer is None:
                    outer_grid_values = search.grid.to_jax()
                    template = _stack_carry_template(
                        template=cast("EGMCarry", inner_template),
                        n_candidates=int(outer_grid_values.shape[0]) + 1,
                    )
                else:
                    outer_grid_values, materializer = (
                        materializer.with_materialized_grid(spec=search.grid)
                    )
                    template, materializer = _stack_owned_carry_template(
                        template=cast("EGMCarry", inner_template),
                        n_candidates=int(outer_grid_values.shape[0]) + 1,
                        materializer=materializer,
                    )
            case AdaptiveOuterMesh():
                build_kernel = functools.partial(
                    _AdaptiveNNBEGMPeriodKernel, outer_search=search
                )
                outer_grid_values = search.initial_grid.to_jax()
                # The continuous collapse republishes a policy-free carry. Its
                # nested simulation payload reads the raw keeper/adjuster rows
                # instead, so the standalone inner policy leaf must not leak into
                # the cross-period continuation template.
                template = (
                    replace(inner_template, policy=None)
                    if isinstance(inner_template, EGMCarry)
                    else inner_template
                )
            case _:
                msg = (
                    f"NNBEGM outer search strategy {type(search).__name__} "
                    "is not wired into the period kernels; use "
                    "FiniteOuterGrid or AdaptiveOuterMesh."
                )
                raise RegimeInitializationError(msg)
        # The inner Euler-state slots the outer kernel needs come from the bound
        # inner config: the regime's liquid margin already resolved them, so no
        # normalization over inner solver types is left to do.
        spec = bound.inner
        inner_action = _nnbegm_inner_action(
            context=context, outer_action=bound.outer_action
        )
        # Carry-row axis names, in the carry contract's order: discrete states
        # first (V state order), then passive continuous states (every
        # continuous state except the inner Euler axis). Used to derive the
        # published inner policies for the nested simulation reader.
        row_discrete_state_names = tuple(
            name
            for name in context.state_action_space.state_names
            if isinstance(context.grids[name], DiscreteGrid)
        )
        row_passive_state_names = tuple(
            name
            for name in context.state_action_space.state_names
            if isinstance(context.grids[name], ContinuousGrid)
            and name != spec.continuous_state
        )
        # The representative age's outer nodes. Each period's own endpoints are
        # read off that period's nodes wherever it declares them, so this is
        # only the fallback for an age-invariant outer grid.
        owned_savings = None
        owned_liquid = None
        if materializer is None:
            representative_outer_values = context.grids[bound.outer_state].to_jax()
        else:
            representative_outer_values, materializer = (
                materializer.with_materialized_grid(
                    spec=context.grids[bound.outer_state]
                )
            )
            owned_savings, materializer = materializer.with_materialized_grid(
                spec=spec.savings_grid
            )
            owned_liquid, materializer = materializer.with_materialized_grid(
                spec=context.grids[spec.continuous_state]
            )
        layout = (
            self.egm_continuation_layout
            if materializer is None
            else replace(
                spec.egm_continuation_layout,
                n_stacked_candidates=int(outer_grid_values.shape[0]) + 1,
            )
        )

        branch_aggregation_by_period = frozendict(
            {
                period: _resolve_branch_fixed_cost(
                    aggregator=bound.branch_aggregator,
                    context=resolved_by_period[period],
                )
                for period in adjuster_by_period
            }
        )

        built_kernels: dict[int, _NNBEGMPeriodKernel] = {}
        for period, adjuster_kernel in adjuster_by_period.items():
            # The owner's reads keep the original argument order: domain, then
            # the savings grid's first and last node.
            outer_state_domain, materializer = _outer_state_domain_at(
                period=period,
                period_to_state_nodes=context.period_to_state_nodes,
                outer_state=bound.outer_state,
                representative_outer_values=representative_outer_values,
                materializer=materializer,
            )
            if materializer is None:
                savings_lower_bound = float(spec.savings_grid.to_jax()[0])
                savings_top = float(spec.savings_grid.to_jax()[-1])
                liquid_grid_values = context.grids[spec.continuous_state].to_jax()
            else:
                savings_first, materializer = materializer.with_validation(
                    function=_nnbegm_grid_first,
                    arguments=frozendict({"points": owned_savings}),
                )
                savings_lower_bound = float(savings_first)
                liquid_grid_values = cast("Float1D", owned_liquid)
                savings_last, materializer = materializer.with_validation(
                    function=_nnbegm_grid_last,
                    arguments=frozendict({"points": owned_savings}),
                )
                savings_top = float(savings_last)
            built_kernels[period] = build_kernel(
                keeper_kernel=keeper_by_period[period],
                adjuster_kernel=adjuster_kernel,
                regime_name=context.regime_name,
                outer_grid_values=outer_grid_values,
                outer_state_name=bound.outer_state,
                outer_state_domain=outer_state_domain,
                outer_post_decision=bound.outer_post_decision,
                outer_target_function=outer_target_function_by_period[period],
                outer_dispatch_width=context.axis_widths.get(OUTER_CANDIDATE_AXIS),
                outer_action=bound.outer_action,
                inner_action=inner_action,
                resources_target=spec.budget_target,
                savings_lower_bound=savings_lower_bound,
                liquid_grid_values=liquid_grid_values,
                liquid_state_name=spec.continuous_state,
                outer_no_adjustment_name=bound.outer_no_adjustment_candidate,
                inverse_marginal=_nested_inverse_marginal(
                    context=resolved_by_period[period],
                    rows_on_state_grid=layout.rows_share_state_grid,
                    inner_action=inner_action,
                    savings_top=savings_top,
                ),
                row_discrete_state_names=row_discrete_state_names,
                row_passive_state_names=row_passive_state_names,
                inner_discrete_action_names=context.state_action_space.discrete_action_names,
                replay_functions=resolved_by_period[period].functions,
                replay_bindable_names=(
                    context.flat_param_names
                    | {"period", "age"}
                    | set(context.state_action_space.state_names)
                ),
                replay_state_names=frozenset(context.state_action_space.state_names),
                branch_fixed_cost=branch_aggregation_by_period[period][0],
                branch_scale_function=branch_aggregation_by_period[period][1],
                query_model=query_model,
                members=context.members,
            )
        period_kernels = frozendict(built_kernels)
        # The bridged outer envelope folds candidates pointwise on shared inner
        # abscissae. Plain rows use the liquid grid; compiled feasibility augments
        # keeper and adjuster identically, and the forwarded spec retains that
        # one-sided geometry for the parent read.
        # The fixed cost's scale is a per-period scalar read off the params,
        # so its supported range can only be checked once params exist.
        scale_check = _branch_scale_check(
            regime_name=context.regime_name,
            ages=context.ages,
            branch_aggregation_by_period=branch_aggregation_by_period,
        )
        return SolutionKernels(
            period_kernels=period_kernels,
            period_group_keys=frozendict(period_group_keys),
            continuation_reader_capabilities=(reader_capabilities or None),
            query_input_authorities=(query_input_authorities or None),
            continuation_spec=(
                None
                if keeper_egm_spec is None
                else replace(
                    keeper_egm_spec,
                    template=template,
                    layout=replace(
                        keeper_egm_spec.layout,
                        n_stacked_candidates=(layout.n_stacked_candidates),
                        query_spec=None
                        if query_model is None
                        else query_model.authority,
                        retains_discrete_action_rows=query_model is not None,
                    ),
                ).without_data()
            ),
            # Both inner margins are solved by the inner solver, so both sets of
            # parameter-dependent preconditions still apply to this regime.
            param_checks=(
                tuple(grouped_param_checks)
                if scale_check is None
                else (*grouped_param_checks, scale_check)
            ),
        ), materializer


def _nnbegm_outer_replay_function(
    *,
    functions: EconFunctionsMapping,
    outer_post_decision: FunctionName,
    outer_no_adjustment_candidate: FunctionName | None,
) -> Callable[..., frozendict[str, FloatND]]:
    """Compile the declared outer transition and optional keeper replay targets."""
    replay_targets = [outer_post_decision]
    if outer_no_adjustment_candidate is not None:
        replay_targets.append(outer_no_adjustment_candidate)
    return concatenate_functions(
        functions=functions,
        targets=replay_targets,
        return_type="dict",
        return_immutables=True,
        set_annotations=True,
    )


@dataclass(frozen=True, kw_only=True)
class _BoundNNBEGM(NNBEGM):
    """Internal N-NB-EGM config with both regime margins resolved."""

    inner: _BoundNBEGM
    outer_action: ActionName
    outer_state: StateName
    outer_post_decision: FunctionName
    outer_no_adjustment_candidate: FunctionName | None
    branch_aggregator: OuterBranchAggregator
    """The fold resolved from the regime's declared `adjustment_cost`, with the
    deterministic maximum standing in where no cost was declared."""


def _fail_if_nnbegm_phase_variation(
    *,
    regime_name: RegimeName,
    variations: tuple[str, ...],
) -> None:
    """Reject phase variation before NNBEGM period kernels are constructed.

    NNBEGM publishes only the keeper-plus-outer-grid candidates solved during
    backward induction. A genuinely phase-varying declaration would require a
    separate simulate-phase policy over that same candidate set; generic
    action-grid maximization is not an equivalent fallback.
    """
    if not variations:
        return
    raise ModelInitializationError(
        f"NNBEGM replay capability for regime {regime_name!r} does not support "
        "phase variation. The solve policy ranks keeper plus NNBEGM.outer_grid "
        "candidates, so simulation cannot silently fall back to generic "
        "action-grid maximization when declarations differ between solve and "
        f"simulate. Unsupported slots: {list(variations)}. Any carried-only "
        "state is phase-varying by construction. Use identical declaration "
        "objects in both phases, remove carried-only state, or use GridSearch "
        "until phase-specific NNBEGM replay is implemented."
    )


def _conditional_nnbegm_banks(
    *,
    policy: NBEGMGridPolicy,
    collapsed_value: FloatND,
    state_names: tuple[StateName, ...],
    discrete_action_names: tuple[ActionName, ...],
    branch_codes: IntND | None,
) -> tuple[FloatND, FloatND]:
    """Validate and return one outer candidate's conditional inner banks."""
    if policy.state_names != state_names:
        raise ValueError("NNBEGM candidate policies disagree on state-axis order.")
    if policy.discrete_action_names != discrete_action_names:
        raise ValueError("NNBEGM candidate policies disagree on discrete-action order.")
    if discrete_action_names:
        if (
            policy.branch_inner_action is None
            or policy.branch_value is None
            or policy.branch_discrete_actions is None
            or branch_codes is None
        ):
            raise ValueError("NNBEGM discrete replay requires every inner branch bank.")
        codes_match = bool(
            jax.device_get(
                jnp.array_equal(policy.branch_discrete_actions, branch_codes)
            )
        )
        if not codes_match:
            raise ValueError(
                "NNBEGM candidate policies disagree on discrete branch codes."
            )
        if (
            policy.branch_inner_action.shape != policy.branch_value.shape
            or policy.branch_inner_action.shape[0]
            != policy.branch_discrete_actions.shape[0]
        ):
            raise ValueError(
                "NNBEGM inner branch action/value/code banks are misaligned."
            )
        return policy.branch_inner_action, policy.branch_value
    if any(
        field is not None
        for field in (
            policy.branch_inner_action,
            policy.branch_value,
            policy.branch_discrete_actions,
        )
    ):
        raise ValueError(
            "NNBEGM smooth replay received unexpected discrete branch banks."
        )
    return policy.action[None, ...], collapsed_value[None, ...]


@dataclass(frozen=True, kw_only=True)
class _OuterNodeBinding:
    """The outer post-decision value one republished program is lowered with."""

    regime_name: RegimeName
    """Name of the regime whose flat params receive the bound node."""

    outer_post_decision: FunctionName
    """Name of the outer post-decision function the node is bound as."""

    value: FloatND
    """The outer node value, a scalar."""


@dataclass(frozen=True, kw_only=True)
class _NestedArgumentBuilder:
    """Build one republished inner program's arguments from the nested context.

    The keeper program takes the period's context unchanged. The adjuster program
    binds the outer post-decision at the first outer node before delegating, so
    the lowered program has exactly the shape every per-node call of the outer
    search traces.
    """

    inner: CoreArgumentBuilder
    """The inner program's own argument builder."""

    outer_node: _OuterNodeBinding | None
    """The node bound into the flat params, or `None` for the keeper."""

    def __call__(self, context: CoreBuildContext) -> CoreArguments:
        """Return the inner program's arguments for the (possibly bound) context."""
        if self.outer_node is None:
            return self.inner(context)
        bound_flat_params = _with_outer_post_decision(
            flat_params=context.flat_params,
            regime_name=self.outer_node.regime_name,
            outer_post_decision=self.outer_node.outer_post_decision,
            value=self.outer_node.value,
        )
        return self.inner(replace(context, flat_params=bound_flat_params))


@dataclass(frozen=True, kw_only=True)
class _NNBEGMPeriodKernel:
    """The NNBEGM period kernel — a keeper plus an adjuster outer search.

    Holds two inner ride-along NB-EGM period kernels and the exogenous outer
    grid. The kernel's native program graph republishes each inner kernel's
    replay program under a `keeper:`/`adjuster:` prefix, with the inner output
    roles and requirements and a builder that hands the inner program its own
    context; the prefix is stripped when the inner kernel is called. Both
    republished programs are dispatched under every retention, because the
    nested collapse reads the inner policy banks whether or not a replay
    artifact is kept.

    Calling it runs the keeper once, settles the period's replay capability,
    and hands both to the outer search of the concrete subclass:

    - `_FiniteNNBEGMPeriodKernel` runs the adjuster once per outer-grid node,
      collapses the outer axis by `V = max(V_keeper, max_j W_j)`, and retains
      the complete finite candidate identities for exact replay.
    - `_AdaptiveNNBEGMPeriodKernel` refines the shared outer mesh adaptively and
      collapses continuously.

    Either publishes the pointwise (bridged) upper envelope of the candidates'
    carry rows on the shared liquid state grid. The kernel is non-jitted: it
    dispatches the shared compiled inner programs, matching `_NEGMPeriodKernel`.
    """

    keeper_kernel: _RideAlongNBEGMPeriodKernel
    """The keeper inner kernel — a passive per-durable-state NB-EGM."""

    adjuster_kernel: _RideAlongNBEGMPeriodKernel
    """The adjuster inner kernel whose compiled program is swept."""

    regime_name: RegimeName
    """Name of the regime whose flat params the outer node binds into."""

    outer_grid_values: FloatND
    r"""Exogenous grid over the outer post-decision margin $s_t^\textit{post-dec}$."""

    outer_state_name: StateName
    """Name of the state-specific keeper source."""

    outer_state_domain: tuple[float, float]
    """Endpoints of the outer state's declared grid. A recovered stock outside
    them has no value function, so the candidate that reaches one is dropped."""

    outer_post_decision: FunctionName
    """Name of the outer post-decision function bound per outer-grid node."""

    outer_target_function: Callable[..., frozendict[str, FloatND]]
    """Resolved solve-phase DAG used to recover the outer action bank."""

    outer_dispatch_width: int | None
    """Outer nodes dispatched per host loop step, or `None` for all pending.

    The outer collapse runs as a host loop over separate dispatches of the
    compiled adjuster, so the `outer_candidate` width reaches it as this field
    rather than as a static keyword the planner binds into one program.
    """

    outer_action: ActionName
    """The regime's outer continuous action (published for the nested
    simulation reader)."""

    inner_action: ActionName
    """The regime's inner continuous action (the consumption the published
    inner policies map resources to)."""

    resources_target: FunctionName
    """The inner budget node the published policy rows are read at."""

    savings_lower_bound: float
    """Lower bound of the inner savings grid (the intrinsic budget check of
    the simulation policy read)."""

    liquid_grid_values: Float1D
    """The inner Euler (liquid) state grid — the shared abscissae the inner
    NB-EGM's published carry rows are re-read on
    (`carry_rows_share_state_grid`)."""

    liquid_state_name: StateName
    """Name of the inner Euler (liquid) state (published for the nested
    simulation reader's row query)."""

    outer_no_adjustment_name: FunctionName | None
    """The keeper's no-adjustment candidate function name, or `None` when
    keeping holds the current durable unchanged (published for the nested
    simulation reader's keeper-action recovery)."""

    inverse_marginal: Callable[..., FloatND] | None
    """The regime's closed-form inverse marginal utility with
    `marginal_continuation` as its only free parameter, or `None` when
    unavailable — then no nested simulation payload is derived and simulate
    keeps the grid-argmax path."""

    row_discrete_state_names: tuple[StateName, ...]
    """Names of the carry rows' leading discrete-state axes, in axis order."""

    row_passive_state_names: tuple[StateName, ...]
    """Names of the carry rows' passive continuous-state axes (every
    continuous state except the inner Euler state), after the discrete
    states."""

    inner_discrete_action_names: tuple[ActionName, ...]
    """The regime's discrete action names. When non-empty the inner solve makes
    a discrete choice whose winning branch is collapsed out of the published
    carry rows (`derive_inner_sim_policy` cannot recover which branch won
    off-grid), so the nested payload is NOT published and simulation keeps the
    grid-argmax path. Empty for a continuous-only regime, where publication
    proceeds."""

    replay_functions: EconFunctionsMapping
    """The regime's processed functions, read for the signatures a simulation
    replay must be able to bind. NNBEGM refuses any phase variation before the
    kernels are built, so these are the declarations simulation reads too."""

    replay_bindable_names: frozenset[str]
    """Everything a replay can supply at a realized state: the regime's states,
    its flat parameter names (from the params template, so the verdict does not
    depend on one call's params), and `period`/`age`."""

    replay_state_names: frozenset[StateName]
    """The states a replay reads at each agent."""

    branch_fixed_cost: UniformObservedFixedCost | None
    """The uniform observed fixed-cost aggregator, or `None` for the
    deterministic keeper/adjuster maximum."""

    branch_scale_function: Callable[..., FloatND] | None
    """The fixed cost's scale function, arguments restricted to
    `period`/`age`/flat params (resolved per period at call time)."""

    query_model: NBEGMQueryModel | None = field(
        default=None, metadata={"fingerprint_omit_if_default": True}
    )

    keeper_value_reads: tuple[ValueRead, ...] = ()
    """Stored leaves every republished keeper program reads, or empty.

    Filled once the model's continuation templates are known, so the reads name
    leaves that exist. Each republished keeper program takes them under its own
    graph key.
    """

    adjuster_value_reads: tuple[ValueRead, ...] = ()
    """Stored leaves every republished adjuster program reads, or empty.

    Filled once the model's continuation templates are known, so the reads name
    leaves that exist. Each republished adjuster program takes them under its
    own graph key.
    """

    members: tuple[str, ...]
    """The regime's members, the axis the published value carries.

    Every republished program appends it; the inner kernels read their programs'
    values without it, and the kernel appends it to the collapsed value.
    """

    _core_programs: frozendict[str, CoreProgram] = field(
        init=False, repr=False, compare=False
    )
    """The republished graph, the keeper's programs then the adjuster's, each
    under its role prefix; derived from the inner kernels at construction."""

    def __post_init__(self) -> None:
        """Republish every inner program under the role prefixes.

        The keeper and adjuster are distinct traced programs built from
        different contexts, so each (role, program) pair keeps its own
        compilation key. Each inner program keeps its own scope: a values-only
        solve dispatches the inner `main` programs and the nested collapse
        publishes the value and the carry alone; a replay-retaining solve
        dispatches the inner `replay` programs and assembles the nested policy
        from their banks.

        Both roles retain the inner execution contract. The outer search owns
        how many times it dispatches an adjuster; each compiled inner program
        still owns its planner axes and value transfers.
        Both searches declare the surrounding host loop's configurable name
        separately from compiled axes.
        """
        programs: dict[str, CoreProgram] = {}
        for role, kernel, outer_node in (
            ("keeper", self.keeper_kernel, None),
            (
                "adjuster",
                self.adjuster_kernel,
                _OuterNodeBinding(
                    regime_name=self.regime_name,
                    outer_post_decision=self.outer_post_decision,
                    value=self.outer_grid_values[0],
                ),
            ),
        ):
            for name, program in core_program_graph(kernel=kernel).items():
                retained_artifact_payload_types = (
                    frozendict(
                        {
                            **program.retained_artifact_payload_types,
                            SIMULATION_POLICY: self._published_policy_type,
                        }
                    )
                    if SIMULATION_POLICY in program.retained_artifact_keys
                    else program.retained_artifact_payload_types
                )
                graph_key = f"{role}:{name}"
                role_reads = (
                    self.keeper_value_reads
                    if role == "keeper"
                    else self.adjuster_value_reads
                )
                requirements = (
                    replace(
                        program.requirements,
                        value_reads=rekeyed_value_reads(
                            reads=role_reads, core_key=graph_key
                        ),
                    )
                    if role_reads
                    else program.requirements
                )
                if role == "adjuster":
                    requirements = replace(
                        requirements,
                        host_axis_names=(
                            *requirements.host_axis_names,
                            OUTER_CANDIDATE_AXIS,
                        ),
                    )
                programs[graph_key] = replace(
                    program,
                    name=graph_key,
                    checked_variant=program.checked_variant,
                    requirements=requirements,
                    replaces_program=(
                        None
                        if program.replaces_program is None
                        else f"{role}:{program.replaces_program}"
                    ),
                    argument_builder=_NestedArgumentBuilder(
                        inner=program.argument_builder, outer_node=outer_node
                    ),
                    retained_artifact_payload_types=retained_artifact_payload_types,
                )
                programs[graph_key] = with_member_axis(
                    program=programs[graph_key], members=self.members
                )
        object.__setattr__(self, "_core_programs", frozendict(programs))

    @property
    def _published_policy_type(self) -> type[NNBEGMSimPolicy | NestedEGMSimPolicy]:
        """Return the final policy type assembled by this composite kernel."""
        raise NotImplementedError

    def core_programs(self) -> frozendict[str, CoreProgram]:
        """Return the native graph used by eager, JIT, AOT, and replay paths."""
        return self._core_programs

    def core_program_order(self) -> tuple[str, ...]:
        """Return the keeper's programs, then the adjuster's, each in its order."""
        return tuple(
            f"{role}:{name}"
            for role, kernel in (
                ("keeper", self.keeper_kernel),
                ("adjuster", self.adjuster_kernel),
            )
            for name in core_program_order(kernel=kernel)
        )

    def with_fixed_params(
        self, *, fixed_flat_params: FlatParams
    ) -> _NNBEGMPeriodKernel:
        """Bind the regime's fixed params into both inner kernels."""
        return replace(
            self,
            keeper_kernel=self.keeper_kernel.with_fixed_params(
                fixed_flat_params=fixed_flat_params
            ),
            adjuster_kernel=self.adjuster_kernel.with_fixed_params(
                fixed_flat_params=fixed_flat_params
            ),
        )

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
    ) -> KernelOutput:
        """Solve the keeper, settle the replay capability, run the outer search.

        The retention shows in the compiled programs: the inner `replay`
        programs are present exactly when the solve retains replay artifacts,
        and only then does the outer search assemble a nested policy. The
        finite search folds completed chunks immediately. Without replay, it
        releases their per-node value temporaries before the next chunk. Every
        finite solve retains the full continuation-carry bank, and replay also
        retains all node results, so the dispatch width does not bound those
        banks. The adaptive search keeps its exact-node bank because interpolation
        and policy publication consume every refined node.
        """
        keeper_result = self._solve_keeper(
            compiled_cores=compiled_cores,
            state_action_space=state_action_space,
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=next_regime_to_continuation,
            flat_params=flat_params,
            period=period,
            ages=ages,
            logger=logger,
        )
        # One certificate per period, resolved before either outer search runs.
        # It reads the declared map's structure, which is what both searches
        # depend on and neither owns; certifying inside one of them leaves the
        # other free to publish a replay policy for a map nothing can invert.
        replay_capability = derive_nnbegm_replay_capability(
            period_kernel=self,
            state_action_space=state_action_space,
            flat_params=flat_params,
            period=period,
            ages=ages,
        )
        result = self._solve_outer(
            replay_capability=replay_capability,
            keeper_result=keeper_result,
            retain_replay="keeper:replay" in compiled_cores,
            compiled_cores=compiled_cores,
            state_action_space=state_action_space,
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=next_regime_to_continuation,
            flat_params=flat_params,
            period=period,
            ages=ages,
            logger=logger,
        )
        return replace(result, value=jnp.expand_dims(result.value, -1))

    def _solve_outer(
        self,
        *,
        replay_capability: OuterReplayCapability,
        keeper_result: KernelOutput,
        retain_replay: bool,
        compiled_cores: frozendict[str, Callable[..., PytreeValue]],
        state_action_space: StateActionSpace,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload],
        flat_params: FlatParams,
        period: int,
        ages: TimeAxis,
        logger: logging.Logger,
    ) -> KernelOutput:
        """Run the outer search against the solved keeper; concrete per subclass."""
        raise NotImplementedError

    def _role_cores(
        self, *, compiled_cores: frozendict[str, Callable[..., PytreeValue]], role: str
    ) -> frozendict[str, Callable[..., PytreeValue]]:
        """Select one role's inner cores, each value read without the member axis."""
        cores = _subcores(compiled_cores=compiled_cores, role=role)
        return frozendict(
            {
                name: functools.partial(
                    _core_without_member_axis, core=core, members=self.members
                )
                if publishes_value(program=self._core_programs[f"{role}:{name}"])
                else core
                for name, core in cores.items()
            }
        )

    def _solve_keeper(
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
    ) -> KernelOutput:
        """Run the keeper inner solve — the state-dependent no-adjustment branch."""
        return self.keeper_kernel(
            compiled_cores=self._role_cores(
                compiled_cores=compiled_cores, role="keeper"
            ),
            state_action_space=state_action_space,
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=next_regime_to_continuation,
            flat_params=flat_params,
            period=period,
            ages=ages,
            logger=logger,
        )

    def _solve_adjuster_node(
        self,
        *,
        node: FloatND,
        adjuster_cores: frozendict[str, Callable[..., PytreeValue]],
        state_action_space: StateActionSpace,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload],
        flat_params: FlatParams,
        period: int,
        ages: TimeAxis,
        logger: logging.Logger,
        prepared_source_floor: PreparedNestedFloor | None = None,
    ) -> OuterCandidateResult:
        """Run one adjuster node's exact conditional inner solve."""
        result = self.adjuster_kernel(
            compiled_cores=adjuster_cores,
            state_action_space=state_action_space,
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=next_regime_to_continuation,
            flat_params=_with_outer_post_decision(
                flat_params=flat_params,
                regime_name=self.regime_name,
                outer_post_decision=self.outer_post_decision,
                value=node,
            ),
            period=period,
            ages=ages,
            logger=logger,
            **(
                {"prepared_source_floor": prepared_source_floor}
                if self.query_model is not None
                else {}
            ),
        )
        policy = result.replay.get(SIMULATION_POLICY)
        return (
            functools.partial(
                OuterCandidateResult,
                bound_status=result.bound_status,
                query_status=result.query_status,
                continuation_read_counts=result.continuation_read_counts,
            )
            if isinstance(result, FeasibilityKernelOutput)
            else OuterCandidateResult
        )(
            outer_node=node,
            V_arr=jnp.asarray(result.value),
            carry=cast("EGMCarry", result.continuations[EGM_CONTINUATION]),
            # An inner 1-D kernel publishes a flat policy or nothing; the
            # isinstance narrows the widened payload union for the bank.
            sim_policy=policy if isinstance(policy, EGMSimPolicy) else None,
            current_feasibility=result.current_feasibility
            if isinstance(result, _NBEGMNestedKernelOutput)
            else None,
        )

    def _certify_outer_inverse(
        self,
        *,
        state_action_space: StateActionSpace,
        flat_params: FlatParams,
        period: int,
        ages: TimeAxis,
    ) -> DeclaredOuterInverse:
        """Return the declared outer map's certified inverse for this period.

        The certificate is structural: it reads argument names and shapes and
        never values, so scalar stand-ins for the action arguments certify the
        same map the search later binds to full candidate arrays.

        Raises:
            RegimeInitializationError: If the outer action does not enter the
                declared map affinely with an exactly invertible coefficient.
        """
        params = dict(
            regime_kernel_params(flat_params=flat_params, regime_name=self.regime_name)
        )
        accepted = inspect.signature(self.outer_target_function).parameters
        scalar = jnp.zeros(())
        pool: dict[ReferenceName, EconFunctionArg] = {
            **params,
            **{
                name: jnp.asarray(values)
                for name, values in state_action_space.states.items()
            },
            **{name: jnp.int32(0) for name in self.inner_discrete_action_names},
            self.inner_action: scalar,
            self.outer_action: scalar,
            "period": jnp.int32(period),
            "age": ages.values[period],
        }
        # The map's own signature orders its arguments.
        arg_names = tuple(name for name in accepted if name in pool)
        bound = frozendict({name: pool[name] for name in arg_names})
        return certify_declared_outer_inverse(
            func=self.outer_target_function,
            arg_names=arg_names,
            abstract_args=abstract_like(
                values_in_order(mapping=bound, names=arg_names)
            ),
            outer_action_name=self.outer_action,
            outer_post_decision_name=self.outer_post_decision,
            outer_state_domain=self.outer_state_domain,
            regime_name=self.regime_name,
        )

    def _resolve_replay_capability(
        self, *, inverse: DeclaredOuterInverse
    ) -> OuterReplayCapability:
        """Settle what a replay of this period may assume, before either search runs.

        Reads the declared structure only — names, signatures, row axes — so the
        answer is the same for both outer searches and for every state a
        simulation later arrives at. NNBEGM refuses phase variation before the
        kernels are built, so the declarations read here are the ones simulation
        reads; and the bindable names come from the params template rather than
        a call's params, so a later `simulate` call cannot widen or narrow them.

        Args:
            inverse: The period's certified inverse of the declared outer map.

        Returns:
            The `OuterReplayCapability` the published policy carries.
        """
        return resolve_outer_replay_capability(
            inverse=inverse,
            functions=self.replay_functions,
            bindable_names=self.replay_bindable_names,
            outer_post_decision_name=self.outer_post_decision,
            outer_action_name=self.outer_action,
            outer_no_adjustment_name=self.outer_no_adjustment_name,
            outer_state_name=self.outer_state_name,
            state_names=self.replay_state_names,
            row_passive_state_names=self.row_passive_state_names,
            # The published rows carry a discrete-action axis exactly when the
            # inner solve makes a discrete choice.
            row_discrete_action_names=self.inner_discrete_action_names,
        )

    def _candidate_outer_targets(
        self,
        *,
        outer_inverse: DeclaredOuterInverse,
        candidate_inner_action: FloatND,
        candidate_discrete_actions: IntND | None,
        discrete_action_names: tuple[ActionName, ...],
        n_discrete_branches: int,
        state_action_space: StateActionSpace,
        flat_params: FlatParams,
        period: int,
        ages: TimeAxis,
        state_names: tuple[StateName, ...],
        logger: logging.Logger,
    ) -> FloatND:
        """Retain the candidate target identities the solve can hand simulation.

        Simulation recovers the outer action from the retained target at each
        realized state, through the same certified inverse used here. A target
        this inversion cannot reach -- because the recovered action lands off
        the outer state's declared domain, or misses a declared endpoint -- is
        dropped by writing `nan`, so simulation never inherits a candidate the
        solve could not reconstruct.
        """
        state_shape = candidate_inner_action.shape[1:]
        n_state_axes = len(state_names)
        state_inputs = frozendict(
            {
                name: jnp.asarray(state_action_space.states[name]).reshape(
                    (1,) * axis
                    + (jnp.asarray(state_action_space.states[name]).shape[0],)
                    + (1,) * (n_state_axes - axis - 1)
                )
                for axis, name in enumerate(state_names)
            }
        )
        if discrete_action_names:
            if candidate_discrete_actions is None:
                raise ValueError("NNBEGM discrete replay is missing candidate codes.")
            discrete_inputs = frozendict(
                {
                    name: candidate_discrete_actions[:, position].reshape(
                        (candidate_inner_action.shape[0],) + (1,) * n_state_axes
                    )
                    for position, name in enumerate(discrete_action_names)
                }
            )
        else:
            discrete_inputs = frozendict({})
        params = regime_kernel_params(
            flat_params=flat_params, regime_name=self.regime_name
        )
        accepted = inspect.signature(self.outer_target_function).parameters

        bind = _OuterTargetArguments(
            params=params,
            state_inputs=state_inputs,
            discrete_inputs=discrete_inputs,
            inner_action=self.inner_action,
            outer_action=self.outer_action,
            candidate_inner_action=candidate_inner_action,
            period=period,
            age=ages.values[period],
            accepted=frozenset(accepted),
        )

        # The map evaluated at a zero outer action: the offset the certified
        # inverse subtracts. The certificate itself is resolved once per period
        # before either outer search runs, and arrives as `outer_inverse`.
        bound_at_zero = bind(jnp.zeros_like(candidate_inner_action))
        at_zero_results = self.outer_target_function(**bound_at_zero)
        at_zero = jnp.broadcast_to(
            jnp.asarray(at_zero_results[self.outer_post_decision]),
            candidate_inner_action.shape,
        )
        inverse = outer_inverse

        if self.outer_no_adjustment_name is None:
            keeper_base = jnp.broadcast_to(
                state_inputs[self.outer_state_name], state_shape
            )
            keeper_targets = jnp.broadcast_to(
                keeper_base, (n_discrete_branches, *state_shape)
            )
        else:
            keeper_targets = jnp.broadcast_to(
                jnp.asarray(at_zero_results[self.outer_no_adjustment_name]),
                candidate_inner_action.shape,
            )[:n_discrete_branches]
        adjuster_nodes = jnp.repeat(self.outer_grid_values, repeats=n_discrete_branches)
        adjuster_shape = (adjuster_nodes.shape[0],) + (1,) * len(state_shape)
        adjuster_targets = jnp.broadcast_to(
            adjuster_nodes.reshape(adjuster_shape),
            (adjuster_nodes.shape[0], *state_shape),
        )
        candidate_targets = jnp.concatenate((keeper_targets, adjuster_targets), axis=0)
        if candidate_targets.shape != candidate_inner_action.shape:
            raise ValueError(
                "NNBEGM outer/discrete candidate target bank is misaligned."
            )

        inversion = invert_declared_outer_target(
            inverse=inverse,
            target=candidate_targets,
            at_zero=at_zero,
            forward=_OuterPostDecisionForward(
                outer_target_function=self.outer_target_function,
                arguments=bind,
                outer_post_decision=self.outer_post_decision,
                shape=candidate_inner_action.shape,
            ),
        )
        live = jnp.isfinite(candidate_inner_action)
        represented = live & inversion.admissible
        # Only a candidate whose target is a DECLARED node can indict the
        # declaration: the adjuster bank always, and the keeper only when
        # keeping holds the outer state at its own grid value. A custom
        # no-adjustment target is an arbitrary DAG value at a solve cell, so it
        # is the same category of thing simulation meets at a realized state --
        # it is dropped, not treated as a contradiction between law and grids.
        keeper_targets_are_nodes = self.outer_no_adjustment_name is None
        target_is_declared_node = jnp.concatenate(
            (
                jnp.full(keeper_targets.shape, keeper_targets_are_nodes, dtype=bool),
                jnp.ones(adjuster_targets.shape, dtype=bool),
            ),
            axis=0,
        )
        _fail_if_the_solve_grid_cannot_reconstruct_a_candidate(
            logger=logger,
            dropped=live & ~inversion.admissible & target_is_declared_node,
            n_live=live & target_is_declared_node,
            regime_name=self.regime_name,
            period=period,
        )
        return jnp.where(represented, candidate_targets, jnp.nan)


@dataclass(frozen=True, kw_only=True, eq=False)
class _OuterTargetArguments:
    """Bind the outer target map's arguments at one candidate outer action.

    Every value the binding reads is an explicit field, so the solved period's
    candidate bank stays reachable only through this instance rather than
    through a map defined per solve.
    """

    params: FlatRegimeParams
    """The regime's flat parameters at this period."""

    state_inputs: frozendict[StateName, EconFunctionArg]
    """The state grids, each broadcast onto its own axis of the candidate bank."""

    discrete_inputs: frozendict[ActionName, EconFunctionArg]
    """The candidate discrete-action codes, or empty for a continuous-only regime."""

    inner_action: ActionName
    """Name of the inner continuous action the candidate bank carries."""

    outer_action: ActionName
    """Name of the outer continuous action the binding varies."""

    candidate_inner_action: FloatND
    """The inner action of every candidate, at every state."""

    period: int
    """The period the candidates were solved in."""

    age: EconFunctionArg
    """The age of that period, in whatever dtype the model's age grid carries."""

    accepted: frozenset[str]
    """The argument names the outer target map declares."""

    def __call__(self, outer_action: FloatND) -> frozendict[str, EconFunctionArg]:
        """Return the arguments the outer target map takes at one outer action."""
        pool = {
            **self.params,
            **self.state_inputs,
            **self.discrete_inputs,
            self.inner_action: self.candidate_inner_action,
            self.outer_action: outer_action,
            "period": jnp.int32(self.period),
            "age": self.age,
        }
        return frozendict(
            (name, value) for name, value in pool.items() if name in self.accepted
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class _OuterPostDecisionForward:
    """Evaluate the declared outer post-decision at one candidate outer action.

    This is the forward map the certified inversion re-evaluates at the action
    it recovered, so the stock a candidate actually reaches is read off the same
    declaration the solve used.
    """

    outer_target_function: Callable[..., frozendict[str, FloatND]]
    """The regime's outer target map, returning its post-decision outputs."""

    arguments: _OuterTargetArguments
    """The binding that supplies every argument the map reads."""

    outer_post_decision: FunctionName
    """Name of the outer post-decision output the inversion compares against."""

    shape: tuple[int, ...]
    """Shape of the candidate bank the output is broadcast to."""

    def __call__(self, outer_action: FloatND) -> FloatND:
        """Return the post-decision stock the given outer action reaches."""
        results = self.outer_target_function(**self.arguments(outer_action))
        return jnp.broadcast_to(
            jnp.asarray(results[self.outer_post_decision]), self.shape
        )


@dataclass(frozen=True, kw_only=True)
class _FiniteNNBEGMPeriodKernel(_NNBEGMPeriodKernel):
    """The nested kernel of a finite outer grid: exact candidate collapse."""

    outer_search: FiniteOuterGrid
    """The finite outer-grid search whose candidate set is collapsed exactly."""

    @property
    def _published_policy_type(self) -> type[NNBEGMSimPolicy]:
        """Return the finite candidate-bank payload published after composition."""
        return NNBEGMSimPolicy

    def _solve_outer(
        self,
        *,
        replay_capability: OuterReplayCapability,
        keeper_result: KernelOutput,
        retain_replay: bool,
        compiled_cores: frozendict[str, Callable[..., PytreeValue]],
        state_action_space: StateActionSpace,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload],
        flat_params: FlatParams,
        period: int,
        ages: TimeAxis,
        logger: logging.Logger,
    ) -> KernelOutput:
        """Fold finite candidates and, retaining replay, their complete identities."""
        V_arr = keeper_result.value
        keeper_carry = cast("EGMCarry", keeper_result.continuations[EGM_CONTINUATION])
        adjuster_results: list[KernelOutput] = []
        adjuster_carries: list[EGMCarry] = []
        summary, keeper_data = _finite_nnbegm_keeper_summary(
            query_model=self.query_model,
            keeper_result=keeper_result,
            keeper_carry=keeper_carry,
        )
        inherited = _InheritedChildSummary.of(keeper_result)
        adjuster_cores = self._role_cores(
            compiled_cores=compiled_cores, role="adjuster"
        )
        nodes = list(self.outer_grid_values)
        for chunk_start, chunk_stop in _dispatch_bounds(
            n_items=len(nodes), width=self.outer_dispatch_width
        ):
            chunk_results = [
                self.adjuster_kernel(
                    compiled_cores=adjuster_cores,
                    state_action_space=state_action_space,
                    next_regime_to_V_arr=next_regime_to_V_arr,
                    next_regime_to_continuation=next_regime_to_continuation,
                    flat_params=_with_outer_post_decision(
                        flat_params=flat_params,
                        regime_name=self.regime_name,
                        outer_post_decision=self.outer_post_decision,
                        value=node,
                    ),
                    period=period,
                    ages=ages,
                    logger=logger,
                    **(
                        {"prepared_source_floor": keeper_result.prepared_source_floor}
                        if self.query_model is not None
                        and isinstance(keeper_result, _NBEGMNestedKernelOutput)
                        else {}
                    ),
                )
                for node in nodes[chunk_start:chunk_stop]
            ]
            for adjuster_result in chunk_results:
                inherited = inherited.add(adjuster_result)
                V_arr = jnp.fmax(V_arr, adjuster_result.value)
                adjuster_carries.append(
                    cast("EGMCarry", adjuster_result.continuations[EGM_CONTINUATION])
                )
                if summary is not None:
                    if not isinstance(adjuster_result, _NBEGMNestedKernelOutput):
                        raise TypeError(
                            "A finite NB candidate lost its integrity rows."
                        )
                    candidate_data = adjuster_carries[-1].query_data_for_transport()
                    if candidate_data is None or keeper_data is None:
                        raise TypeError(
                            "A finite NB candidate lost its source query data."
                        )
                    bounds, queries, counts = fold_executed_summaries(
                        keeper=summary,
                        candidates=(
                            OuterCandidateResult(
                                outer_node=nodes[len(adjuster_carries) - 1],
                                V_arr=jnp.asarray(adjuster_result.value),
                                carry=adjuster_carries[-1],
                                sim_policy=None,
                                bound_status=adjuster_result.bound_status,
                                query_status=adjuster_result.query_status,
                                continuation_read_counts=(
                                    adjuster_result.continuation_read_counts
                                ),
                                current_feasibility=adjuster_result.current_feasibility,
                            ),
                        ),
                        floor_mismatch=jnp.any(
                            candidate_data.floor_used != keeper_data.floor_used
                        ),
                    )
                    summary = replace(
                        summary,
                        bound_status=bounds,
                        query_status=queries,
                        continuation_read_counts=counts,
                        current_feasibility=(
                            summary.current_feasibility
                            | adjuster_result.current_feasibility
                        ),
                    )
                if retain_replay:
                    adjuster_results.append(adjuster_result)
            ready_value, _ = jax.block_until_ready(
                (V_arr, adjuster_carries[chunk_start:])
            )
            V_arr = jnp.asarray(ready_value)
            del chunk_results, adjuster_result

        carry = stack_candidate_carries(
            candidates=(keeper_carry, *adjuster_carries),
            nan_is_infeasible=True,
        )
        if self.query_model is not None:
            if summary is None:
                raise TypeError(
                    "Finite NB publication requires its shared floor owner."
                )
            joint = summary.current_feasibility
            physical = count_current_feasibility(
                budget_feasible=joint,
                predicate_feasible=jnp.empty((*joint.shape, 0), dtype=jnp.bool_),
                value=jnp.asarray(V_arr),
                active_states=jnp.ones(V_arr.shape, dtype=jnp.bool_),
            )
            return FeasibilityKernelOutput(
                value=V_arr,
                continuations=frozendict({EGM_CONTINUATION: carry}),
                replay=frozendict(
                    {
                        SIMULATION_POLICY: self._finite_replay_policy(
                            replay_capability=replay_capability,
                            keeper_result=keeper_result,
                            adjuster_results=tuple(adjuster_results),
                            state_action_space=state_action_space,
                            flat_params=flat_params,
                            period=period,
                            ages=ages,
                            logger=logger,
                        )
                    }
                    if retain_replay
                    else {}
                ),
                feasibility_counts=physical,
                bound_status=summary.bound_status,
                query_status=summary.query_status,
                continuation_read_counts=summary.continuation_read_counts,
            )
        if not retain_replay:
            return inherited.publish(
                KernelOutput(
                    value=V_arr, continuations=frozendict({EGM_CONTINUATION: carry})
                )
            )
        return inherited.publish(
            KernelOutput(
                value=V_arr,
                continuations=frozendict({EGM_CONTINUATION: carry}),
                replay=frozendict(
                    {
                        SIMULATION_POLICY: self._finite_replay_policy(
                            replay_capability=replay_capability,
                            keeper_result=keeper_result,
                            adjuster_results=tuple(adjuster_results),
                            state_action_space=state_action_space,
                            flat_params=flat_params,
                            period=period,
                            ages=ages,
                            logger=logger,
                        )
                    }
                ),
            )
        )

    def _finite_replay_policy(
        self,
        *,
        replay_capability: OuterReplayCapability,
        keeper_result: KernelOutput,
        adjuster_results: tuple[KernelOutput, ...],
        state_action_space: StateActionSpace,
        flat_params: FlatParams,
        period: int,
        ages: TimeAxis,
        logger: logging.Logger,
    ) -> NNBEGMSimPolicy:
        """Assemble the finite candidate banks the nested replay ranks."""
        keeper_policy = cast(
            "NBEGMGridPolicy", keeper_result.replay.get(SIMULATION_POLICY)
        )
        discrete_action_names = keeper_policy.discrete_action_names
        branch_codes = keeper_policy.branch_discrete_actions
        keeper_inner, keeper_values = _conditional_nnbegm_banks(
            policy=keeper_policy,
            collapsed_value=jnp.asarray(keeper_result.value),
            state_names=keeper_policy.state_names,
            discrete_action_names=discrete_action_names,
            branch_codes=branch_codes,
        )
        candidate_inner_by_outer = [keeper_inner]
        candidate_value_by_outer = [keeper_values]
        for adjuster_result in adjuster_results:
            adjuster_policy = cast(
                "NBEGMGridPolicy", adjuster_result.replay.get(SIMULATION_POLICY)
            )
            adjuster_inner, adjuster_values = _conditional_nnbegm_banks(
                policy=adjuster_policy,
                collapsed_value=jnp.asarray(adjuster_result.value),
                state_names=keeper_policy.state_names,
                discrete_action_names=discrete_action_names,
                branch_codes=branch_codes,
            )
            candidate_inner_by_outer.append(adjuster_inner)
            candidate_value_by_outer.append(adjuster_values)
        n_outer_candidates = len(candidate_inner_by_outer)
        n_discrete_branches = int(candidate_inner_by_outer[0].shape[0])
        state_shape = candidate_inner_by_outer[0].shape[1:]
        candidate_inner_action = jnp.stack(candidate_inner_by_outer).reshape(
            n_outer_candidates * n_discrete_branches, *state_shape
        )
        candidate_value = jnp.stack(candidate_value_by_outer).reshape(
            n_outer_candidates * n_discrete_branches, *state_shape
        )
        if discrete_action_names:
            candidate_discrete_actions = jnp.tile(
                cast("IntND", branch_codes), (n_outer_candidates, 1)
            )
        else:
            candidate_discrete_actions = None
        candidate_outer_target = self._candidate_outer_targets(
            outer_inverse=replay_capability.inverse,
            candidate_inner_action=candidate_inner_action,
            candidate_discrete_actions=candidate_discrete_actions,
            discrete_action_names=discrete_action_names,
            n_discrete_branches=n_discrete_branches,
            state_action_space=state_action_space,
            flat_params=flat_params,
            period=period,
            ages=ages,
            state_names=keeper_policy.state_names,
            logger=logger,
        )
        return NNBEGMSimPolicy(
            candidate_inner_action=candidate_inner_action,
            candidate_outer_target=candidate_outer_target,
            candidate_value=candidate_value,
            outer_grid_values=self.outer_grid_values,
            candidate_discrete_actions=candidate_discrete_actions,
            discrete_action_names=discrete_action_names,
            state_names=keeper_policy.state_names,
            inner_action_name=self.inner_action,
            outer_action_name=self.outer_action,
            n_keeper_candidates=n_discrete_branches,
            replay_capability=replay_capability,
        )


@dataclass(frozen=True, kw_only=True)
class _AdaptiveNNBEGMPeriodKernel(_NNBEGMPeriodKernel):
    """The nested kernel of an adaptive outer mesh: continuous collapse."""

    outer_search: AdaptiveOuterMesh
    """The adaptive mesh search whose refinement and collapse settings apply."""

    @property
    def _published_policy_type(self) -> type[NestedEGMSimPolicy]:
        """Return the nested policy payload published after composition."""
        return NestedEGMSimPolicy

    def _solve_outer(
        self,
        *,
        replay_capability: OuterReplayCapability,
        keeper_result: KernelOutput,
        retain_replay: bool,
        compiled_cores: frozendict[str, Callable[..., PytreeValue]],
        state_action_space: StateActionSpace,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload],
        flat_params: FlatParams,
        period: int,
        ages: TimeAxis,
        logger: logging.Logger,
    ) -> KernelOutput:
        """Adaptively refine the shared outer mesh, then collapse continuously.

        The mesh driver's exact-solve callback runs the adjuster's inner
        solve per requested node, chunked by the outer dispatch width, and
        caches every `OuterCandidateResult` by node value, so the final
        bank reuses the refinement solves instead of re-solving. The keeper
        stays a separate exact branch throughout; its `sim_policy` rides
        through unchanged until the continuous simulation reader lands.

        The search itself never inverts the declared outer map; the payload it
        publishes is replayed by a reader that does, so the settled replay
        capability gates publication rather than the search.
        """
        config = self.outer_search
        solve_nodes = _AdaptiveNodeSolver(
            kernel=self,
            adjuster_cores=self._role_cores(
                compiled_cores=compiled_cores, role="adjuster"
            ),
            dispatch_width=self.outer_dispatch_width,
            state_action_space=state_action_space,
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=next_regime_to_continuation,
            flat_params=flat_params,
            period=period,
            ages=ages,
            logger=logger,
        )
        mesh = refine_outer_mesh(
            initial_nodes=self.outer_grid_values,
            solve_at=solve_nodes,
            config=config,
            fail_closed=config.fail_closed,
        )
        mesh_nodes_host = np.asarray(mesh.nodes)
        cache = solve_nodes.solved()
        bank = build_outer_candidate_bank(
            outer_nodes=mesh.nodes,
            results=tuple(cache[float(node)] for node in mesh_nodes_host),
        )
        if self.branch_fixed_cost is None:
            fixed_cost_scale = None
            fixed_cost_support = None
        else:
            fixed_cost_scale = _resolve_branch_scale(
                scale_function=self.branch_scale_function,
                regime_params=regime_kernel_params(
                    flat_params=flat_params, regime_name=self.regime_name
                ),
                period=period,
                ages=ages,
            )
            fixed_cost_support = (
                self.branch_fixed_cost.lower,
                self.branch_fixed_cost.upper,
            )
        keeper_carry = cast("EGMCarry", keeper_result.continuations[EGM_CONTINUATION])
        collapse = collapse_continuous_candidate_bank(
            keeper_v_arr=jnp.asarray(keeper_result.value),
            keeper_carry=keeper_carry,
            bank=bank,
            config=config,
            fixed_cost_scale=fixed_cost_scale,
            fixed_cost_support=fixed_cost_support,
        )
        # Derive both branches' inner simulation policies, only when the solve
        # retains replay artifacts. An NB-EGM inner publishes no `EGMSimPolicy`
        # of its own; on the smooth v1 scope its unrefined carry rows determine
        # the policy exactly (`consumption = resources - savings` node by node),
        # so derive both sides from the carries and fail closed (no nested
        # payload, grid simulation unchanged) whenever the rows are not
        # derivation-safe.
        keeper_policy = None
        adjuster_policies = None
        if retain_replay:
            keeper_published = keeper_result.replay.get(SIMULATION_POLICY)
            keeper_policy = (
                keeper_published
                if isinstance(keeper_published, EGMSimPolicy)
                else derive_inner_sim_policy(
                    carry=keeper_carry,
                    state_grid_values=self.liquid_grid_values,
                    row_discrete_state_names=self.row_discrete_state_names,
                    row_passive_state_names=self.row_passive_state_names,
                )
            )
            adjuster_policies = (
                bank.sim_policy
                if bank.sim_policy is not None
                else derive_inner_sim_policy(
                    carry=bank.carry,
                    state_grid_values=self.liquid_grid_values,
                    row_discrete_state_names=self.row_discrete_state_names,
                    row_passive_state_names=self.row_passive_state_names,
                    extra_leading_axes=1,
                )
            )
        # Publish the nested payload only when both inner policies are
        # derivation-safe AND the branch is a deterministic hard maximum AND the
        # inner solve makes no discrete choice: the continuous reader replays
        # keeper vs adjuster off-grid from exactly these conditional ingredients.
        # Under a fixed-cost aggregation the realized branch depends on the drawn
        # cost, and an inner DISCRETE action's winning branch is collapsed out of
        # the published carry rows — the reader cannot replay
        # either, so simulation falls back to the grid argmax, which is precisely
        # what `policy_fallback_mask` reports (so the mask is set from this same
        # condition rather than hard-coded). A values-only solve publishes no
        # payload either, and the mask reports that fallback the same way.
        nested_published = (
            keeper_policy is not None
            and adjuster_policies is not None
            and self.branch_fixed_cost is None
            and not self.inner_discrete_action_names
        )
        diagnostics = SolverDiagnostics(
            max_outer_interpolation_error=jnp.asarray(mesh.max_validation_error),
            max_outer_bracket_width=jnp.max(collapse.value_search.bracket_width),
            outer_nodes_used=jnp.asarray(bank.n_candidates, dtype=jnp.int32),
            outer_at_lower_bound=collapse.value_search.at_lower_bound,
            outer_at_upper_bound=collapse.value_search.at_upper_bound,
            keeper_adjuster_margin=collapse.keeper_adjuster_margin,
            best_second_best_margin=collapse.best_second_best_margin,
            policy_fallback_mask=jnp.asarray(not nested_published),
            unresolved_mask=jnp.asarray(mesh.unresolved),
            n_outer_all_invalid_cells=jnp.asarray(
                mesh.n_cells_all_invalid, dtype=jnp.int32
            ),
            adjustment_probability=collapse.adjustment_probability,
        )
        sim_policy: SimulationPolicy | None = None
        if nested_published:
            # Only a regime that actually publishes reaches the refusal. A
            # regime whose inner solve makes a discrete choice never gets here:
            # `nested_published` is already false for it, so the capability's
            # discrete-action verdict has nothing to stop.
            fail_if_continuous_outer_replay_is_unsupported(
                capability=replay_capability,
                regime_name=self.regime_name,
                outer_action_name=self.outer_action,
            )
            sim_policy = NestedEGMSimPolicy(
                keeper=keeper_policy,
                adjuster=OuterPolicyBank(
                    outer_nodes=mesh.nodes,
                    policies=adjuster_policies,
                ),
                outer_action_name=self.outer_action,
                outer_state_name=self.outer_state_name,
                outer_post_decision_name=self.outer_post_decision,
                inner_action_name=self.inner_action,
                liquid_state_name=self.liquid_state_name,
                outer_no_adjustment_name=self.outer_no_adjustment_name,
                resources_target_name=self.resources_target,
                savings_lower_bound=self.savings_lower_bound,
                golden_iterations=config.golden_iterations,
                replay_capability=replay_capability,
                value_atol=config.value_atol,
                value_rtol=config.value_rtol,
            )
        auxiliary: dict[ArtifactKey, SolverDiagnostics | GeneratedReplayAuthority] = {
            SOLVER_DIAGNOSTICS: diagnostics
        }
        replay: dict[ArtifactKey, NestedEGMSimPolicy] = {}
        if sim_policy is not None:
            replay[SIMULATION_POLICY] = sim_policy
            auxiliary[GENERATED_REPLAY_AUTHORITY] = GeneratedReplayAuthority(
                adaptive_outer_nodes=tuple(float(node) for node in mesh_nodes_host)
            )
        inherited = _InheritedChildSummary.of(keeper_result)
        for executed in cache.values():
            inherited = inherited.add(executed)
        return inherited.publish(
            KernelOutput(
                value=collapse.V_arr,
                continuations=frozendict({EGM_CONTINUATION: collapse.carry}),
                replay=frozendict(replay),
                auxiliary=frozendict(auxiliary),
            )
        )


@dataclass(frozen=True, kw_only=True)
class _InheritedChildSummary:
    """The child-query summaries of every executed inner solve of one period.

    A parent without its own query floor still reads callable-floor children
    through their queries in the keeper and in every evaluated adjuster. Each
    executed solve contributes once, whether it wins, loses or is economically
    excluded. Its declared slots are OR-ed in their model-owned order and its
    requested paired-read counts are added.
    """

    query_status: tuple[QueryInputStatus, ...] | None
    """The ordered child slots, or `None` when the inner solves declare none."""
    continuation_read_counts: ContinuationReadCounts | None
    """The summed paired-read counts, or `None` when none were requested."""

    @classmethod
    def of(cls, row: KernelOutput | OuterCandidateResult) -> _InheritedChildSummary:
        """Read one executed solve's child summaries."""
        if isinstance(row, FeasibilityKernelOutput | OuterCandidateResult):
            return cls(
                query_status=row.query_status,
                continuation_read_counts=row.continuation_read_counts,
            )
        return cls(query_status=None, continuation_read_counts=None)

    def add(self, row: KernelOutput | OuterCandidateResult) -> _InheritedChildSummary:
        """Fold one further executed solve into the summary."""
        other = _InheritedChildSummary.of(row)
        if (self.continuation_read_counts is None) != (
            other.continuation_read_counts is None
        ):
            raise TypeError("Executed inner solves disagree on the read-count schema.")
        return _InheritedChildSummary(
            query_status=merge_query_input_status(
                left=self.query_status, right=other.query_status
            ),
            continuation_read_counts=merge_continuation_read_counts(
                left=self.continuation_read_counts,
                right=other.continuation_read_counts,
            ),
        )

    def publish(self, output: KernelOutput) -> KernelOutput:
        """Attach the declared slots to a parent result without its own floor."""
        if self.query_status is None:
            if self.continuation_read_counts is not None:
                raise TypeError("Read counts require their declared child slots.")
            return output
        if type(output) is not KernelOutput:
            raise TypeError("Only a plain parent result inherits child slots.")
        return ChildStatusKernelOutput(
            **{
                channel.name: getattr(output, channel.name)
                for channel in fields(output)
            },
            query_status=self.query_status,
            continuation_read_counts=self.continuation_read_counts,
        )


def _finite_nnbegm_keeper_summary(
    *,
    query_model: NBEGMQueryModel | None,
    keeper_result: KernelOutput,
    keeper_carry: EGMCarry,
) -> tuple[_NBEGMNestedKernelOutput | None, EGMQueryData | None]:
    """Validate the executed finite keeper and its single prepared floor owner."""
    if query_model is None:
        return None, None
    if (
        not isinstance(keeper_result, _NBEGMNestedKernelOutput)
        or keeper_result.prepared_source_floor is None
    ):
        raise TypeError("A finite NB keeper must prepare its shared floor.")
    keeper_data = keeper_carry.query_data_for_transport()
    if keeper_data is None:
        raise TypeError("A finite NB keeper must retain its source query data.")
    return keeper_result, keeper_data


def _nnbegm_query_period_groups(
    *,
    context: SolverBuildContext,
    query_model: NBEGMQueryModel | None,
    outer_search: OuterSearch,
) -> tuple[
    frozendict[str, NBEGMQueryModel] | None,
    tuple[tuple[Hashable, tuple[int, ...]], ...],
]:
    """Validate canonical inner authorities and group periods by their real targets.

    The groups come in the order of their first active period, each with its
    periods in the order of the regime's active periods.
    """
    inner_models = None
    if query_model is not None:
        if (
            not isinstance(outer_search, FiniteOuterGrid)
            or query_model.authority.finite_outer is None
        ):
            raise TypeError("Nested NB publication requires finite authority.")
        inner_models = query_model.finite_inner_models
        if inner_models is None:
            raise TypeError("Nested NB publication requires canonical role models.")
    # The adjuster's outer post-decision arrives per outer-grid node as a
    # bound param, so the function declaring the chosen stock leaves the
    # inner DAG — leaving it in would let the inner scope check walk through
    # it to the outer action, which is exactly what binding the node
    # removes.
    #
    # The durable's own law of motion stays exactly as the regime declares
    # it. It reads the post-decision, which is that bound leaf here, so it
    # is decision-independent without being replaced — and a declared
    # `next_<durable>` $= (1 - \delta)\, s_t^\textit{post-dec}$ is therefore
    # the stock the continuation is read at, not the raw node the outer
    # search picked.
    steps = context.regimes_to_active_periods[context.regime_name]
    keys: list[Hashable] = []
    for step in steps:
        targets = (
            ()
            if step == context.solution_reachability.n_steps - 1
            else context.solution_reachability.targets(
                step=step, source=context.regime_name
            )
        )
        key = solver_period_group_key(
            context=context,
            period=step,
            continuation_targets=targets,
            solver_path=("nnbegm",),
        )
        if query_model is not None:
            key = (key, query_model.authority)
        keys.append(key)

    return inner_models, tuple(
        (
            group_key,
            tuple(
                step for step, key in zip(steps, keys, strict=True) if key == group_key
            ),
        )
        for group_key in unique_in_order(tuple(keys))
    )


def _nnbegm_reader_contracts(
    *,
    keeper: SolutionKernels,
    adjuster: SolutionKernels,
    periods: tuple[int, ...],
    seen_periods: frozenset[int],
) -> tuple[
    frozendict[int, TargetReaderCapabilities],
    frozendict[int, tuple[tuple[RegimeName, int, PostDecisionBoundSpec], ...]],
]:
    """Return one source-period group's matching inner readers to forward.

    Groups must be disjoint: `seen_periods` holds the earlier groups' periods.
    """
    if (
        keeper.continuation_reader_capabilities
        != adjuster.continuation_reader_capabilities
    ):
        raise TypeError("Nested roles disagree on installed child reader capabilities.")
    if keeper.query_input_authorities != adjuster.query_input_authorities:
        raise TypeError(
            "Nested roles disagree on ordered child diagnostic authorities."
        )
    group_periods = set(periods)
    if group_periods & seen_periods:
        raise TypeError("Nested child reader source-period groups overlap.")
    group_capabilities = adjuster.continuation_reader_capabilities or frozendict()
    group_authorities = adjuster.query_input_authorities or frozendict()
    if (
        set(group_capabilities) - group_periods
        or set(group_authorities) - group_periods
    ):
        raise TypeError("Nested child readers exceed their source-period group.")
    return group_capabilities, group_authorities


def _bind_nnbegm_keeper_query_model(
    *,
    inner_models: frozendict[str, NBEGMQueryModel] | None,
    representative_period: int,
) -> NBEGMQueryModel | None:
    """Bind the canonical keeper once to its proved group's period pool."""
    if inner_models is None:
        return None
    keeper_role_model = inner_models["keeper"]
    keeper_pools = keeper_role_model.functions_by_period
    if keeper_pools is None:
        raise TypeError("A nested keeper lacks its resolved period pool.")
    return replace(
        keeper_role_model,
        functions=keeper_pools[representative_period],
    )


def _prepare_nnbegm_query_inner_pair(
    *,
    keeper: _RideAlongNBEGMPeriodKernel,
    adjuster: _RideAlongNBEGMPeriodKernel,
    role_model: NBEGMQueryModel,
    group_context: SolverBuildContext,
) -> tuple[_RideAlongNBEGMPeriodKernel, _RideAlongNBEGMPeriodKernel]:
    """Bind actual inner kernels to one canonical keeper group model."""
    return prepare_nested_inner_kernels(
        keeper=keeper,
        adjuster=adjuster,
        model=role_model,
        state_grids=frozendict(
            {
                name: group_context.grids[name].to_jax()
                for name in role_model.authority.state_names
            }
        ),
    )


def _dispatch_bounds(*, n_items: int, width: int | None) -> tuple[tuple[int, int], ...]:
    """Return one `(start, stop)` pair per host-loop step of an outer dispatch.

    The `outer_candidate` width is what cuts a host loop over outer nodes into
    steps: `None`, or a width at or above the count, gives one step over every
    item, and a smaller width gives consecutive steps of that many items with a
    short last one when the width does not divide the count. No item is visited
    twice and none is skipped, so the width reschedules the loop and nothing
    else. An empty loop takes no step.
    """
    step = width or max(n_items, 1)
    return tuple(
        (start, min(start + step, n_items)) for start in range(0, n_items, step)
    )


def _with_declared_nested_reads(
    *, kernel: PeriodKernel, context: SolverBuildContext, period: int
) -> PeriodKernel:
    """Return one nested period's kernel with both inner roles' reads declared.

    Each role's argument builder hands its program the whole rolling
    continuation mapping, so the leaves it reads are those the period's
    reachable targets publish, one read per published leaf named from the
    target's own template. Declaring both roles is what keeps the dispatch node
    free of an undeclared reader, so its ledger pins the declared leaves rather
    than every reachable one. A period reaching no target that publishes a
    readable payload declares nothing for that role.
    """
    if not isinstance(kernel, _NNBEGMPeriodKernel):
        return kernel
    reachable = frozenset(
        ()
        if period == context.solution_reachability.n_steps - 1
        else context.solution_reachability.targets(
            step=period, source=context.regime_name
        )
    )
    return replace(
        kernel,
        keeper_value_reads=ride_along_carry_reads(
            inner=kernel.keeper_kernel,
            context=context,
            period=period,
            regime_name=kernel.regime_name,
            core_key="keeper",
            reachable=reachable,
        ),
        adjuster_value_reads=ride_along_carry_reads(
            inner=kernel.adjuster_kernel,
            context=context,
            period=period,
            regime_name=kernel.regime_name,
            core_key="adjuster",
            reachable=reachable,
        ),
    )


@dataclass(frozen=True, kw_only=True)
class _AdaptiveNodeSolver:
    """The adaptive mesh driver's exact-solve callback for one period.

    Solves every requested outer node through the adjuster kernel, chunked by
    the outer dispatch width, and caches each `OuterCandidateResult` by node
    value so a node the driver revisits is solved once. Every input the callback
    reads is an explicit field, so the compiled adjuster cores stay reachable
    only through this instance, which the period's solve drops on return.
    """

    kernel: _AdaptiveNNBEGMPeriodKernel
    """The period kernel whose adjuster branch each node is solved through."""

    adjuster_cores: frozendict[str, Callable[..., PytreeValue]]
    """Immutable mapping of the adjuster's compiled core programs."""

    dispatch_width: int | None
    """Mesh nodes dispatched per host loop step, or `None` for all pending."""

    state_action_space: StateActionSpace
    """The period's state-action space."""

    next_regime_to_V_arr: frozendict[RegimeName, FloatND]
    """Immutable mapping of next-period regime name to its value array."""

    next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload]
    """Immutable mapping of next-period regime name to its continuation payload."""

    flat_params: FlatParams
    """The solve's flat parameters."""

    period: int
    """The period being solved."""

    ages: TimeAxis
    """The model's lifecycle age grid."""

    logger: logging.Logger
    """Logger the adjuster kernel reports through."""

    _cache: SharedCache[float, OuterCandidateResult] = field(
        default_factory=SharedCache, init=False, repr=False, compare=False
    )
    """Node value to its solved candidate, published as each chunk is solved."""

    def solved(self) -> frozendict[float, OuterCandidateResult]:
        """Return the candidates solved so far, by node value."""
        return self._cache.entries

    def __call__(self, nodes_arr: Float1D) -> FloatND:
        """Return the candidate values on `nodes_arr`, stacked in request order.

        `refine_outer_mesh` calls its `solve_at` with the requested nodes as the
        sole positional argument.
        """
        requested = [float(node) for node in np.asarray(nodes_arr)]
        pending = [node for node in requested if node not in self._cache.entries]
        for chunk_start, chunk_stop in _dispatch_bounds(
            n_items=len(pending), width=self.dispatch_width
        ):
            chunk = pending[chunk_start:chunk_stop]
            chunk_results = [
                self.kernel._solve_adjuster_node(  # noqa: SLF001
                    node=jnp.asarray(node),
                    adjuster_cores=self.adjuster_cores,
                    state_action_space=self.state_action_space,
                    next_regime_to_V_arr=self.next_regime_to_V_arr,
                    next_regime_to_continuation=self.next_regime_to_continuation,
                    flat_params=self.flat_params,
                    period=self.period,
                    ages=self.ages,
                    logger=self.logger,
                )
                for node in chunk
            ]
            jax.block_until_ready(
                [(result.V_arr, result.carry) for result in chunk_results]
            )
            for node, result in zip(chunk, chunk_results, strict=True):
                self._cache.get_or_build(
                    key=node, build=functools.partial(_solved_node, result=result)
                )
        solved = self._cache.entries
        return jnp.stack([solved[node].V_arr for node in requested])


def _solved_node(*, result: OuterCandidateResult) -> OuterCandidateResult:
    return result


def derive_nnbegm_replay_capability(
    *,
    period_kernel: PeriodKernel,
    state_action_space: StateActionSpace,
    flat_params: FlatParams,
    period: int,
    ages: TimeAxis,
) -> OuterReplayCapability:
    """Derive one period's replay capability from canonical model inputs.

    The solve calls this before publishing a policy, and labelled-result preflight
    calls it again without consulting that policy. Keeping the structural
    certificate behind one model-owned seam prevents a returned capability from
    authenticating its own inverse coefficient or route diagnostics.
    """
    if not isinstance(period_kernel, _NNBEGMPeriodKernel):
        msg = (
            "NNBEGM replay authority requires the canonical NNBEGM period kernel, "
            f"got {type(period_kernel).__name__}."
        )
        raise TypeError(msg)
    inverse = period_kernel._certify_outer_inverse(  # noqa: SLF001
        state_action_space=state_action_space,
        flat_params=flat_params,
        period=period,
        ages=ages,
    )
    return period_kernel._resolve_replay_capability(  # noqa: SLF001
        inverse=inverse
    )


def _fail_if_the_solve_grid_cannot_reconstruct_a_candidate(
    *,
    logger: logging.Logger,
    dropped: BoolND,
    n_live: BoolND,
    regime_name: RegimeName,
    period: int,
) -> None:
    """Stop any solve that cannot reconstruct a candidate it retained.

    Applies only to candidates whose target is a declared node -- the adjuster
    search grid, and the keeper when keeping holds the outer state at its own
    grid value. For those, an inverse reaching outside the outer state's domain
    means the declaration and the grids disagree, which is a defect in the model
    rather than one realized state landing awkwardly, so the solve is the loud
    phase. A custom no-adjustment target is a computed DAG value and is excluded
    by the caller; it drops like a realized state instead.

    This refuses at **every** log level, `"off"` included. The log level governs
    diagnostics, and this is not one: the failure is known before anything is
    published, and dropping it quietly leaves a policy bank whose contents depend
    on the diagnostic setting -- the same model would publish different policies
    at `"off"` and at `"debug"`. Reading the count back costs a host transfer per
    period, which is the price of not letting a published policy depend on how
    loudly the run was asked to talk.

    A failure first met at a realized off-grid agent is a different case and
    keeps its drop-and-announce behaviour: there the state landed awkwardly,
    which the model author cannot be expected to have precluded.
    """
    n_dropped = int(jnp.sum(dropped))
    if n_dropped == 0:
        return
    total = int(jnp.sum(n_live))
    msg = (
        f"Regime {regime_name!r} at period {period}: the solve retained "
        f"{total} outer candidates at declared nodes but could not reconstruct "
        f"{n_dropped} of them. The outer action recovered from those targets "
        "reaches a stock outside the outer state's declared domain, where "
        "there is no value function. The solve stops rather than publish a "
        "candidate bank missing them. Widen the outer state's grid so every "
        "declared node is reachable, or narrow the outer search to nodes it "
        "can reach."
    )
    # Logged as well as raised: the exception may be caught by a caller running
    # a sweep, and the log is then the only surviving record of which regime and
    # period failed.
    logger.error(msg)
    raise UnrepresentableOuterCandidateError(msg)


def _fail_if_the_outer_search_leaves_the_outer_state_domain(
    *,
    regime_name: RegimeName,
    outer_state: StateName,
    outer_state_grid: Grid,
    outer_search: OuterSearch,
) -> None:
    """Refuse an outer search that names a stock the outer state cannot hold.

    The outer search's nodes are post-decision targets for the outer state, so
    a node outside that state's own grid asks the solve to retain a value the
    state does not represent. Nothing downstream rejects it: the value function
    read extrapolates linearly past the edge, so the excursion surfaces a period
    later as an out-of-support state rather than at the declaration that caused
    it.

    Both grids are declared, so this compares them directly and probes no
    floating-point value.
    """
    match outer_search:
        case FiniteOuterGrid():
            nodes = outer_search.grid.to_jax()
            label = "outer grid"
        case AdaptiveOuterMesh():
            nodes = outer_search.initial_grid.to_jax()
            label = "initial outer mesh"
        case _:
            return

    domain = outer_state_grid.to_jax()
    low, high = domain[0], domain[-1]
    below = jnp.min(nodes) < low
    above = jnp.max(nodes) > high
    outside = below | above
    if not bool(outside):
        return

    side = "below" if bool(below) else "above"
    offending = float(jnp.min(nodes)) if bool(below) else float(jnp.max(nodes))
    msg = (
        f"Regime {regime_name!r}: the NNBEGM {label} reaches outside the "
        f"declared domain of the outer state {outer_state!r}. Its node "
        f"{offending} lies {side} that state's grid, which spans "
        f"[{float(low)}, {float(high)}]. Every outer node is a post-decision "
        f"target the outer state must be able to hold, so narrow the outer "
        f"search to that domain or widen the grid of {outer_state!r}."
    )
    raise ModelInitializationError(msg)


def _core_without_member_axis(
    *,
    core: Callable[..., PytreeValue],
    members: tuple[str, ...],
    **arguments: PytreeValue,
) -> PytreeValue:
    """Run one compiled inner core and read its value without the member axis."""
    return drop_member_axis(output=core(**arguments), members=members)


def _subcores(
    *, compiled_cores: frozendict[str, Callable[..., PytreeValue]], role: str
) -> frozendict[str, Callable[..., PytreeValue]]:
    """Select one role's inner cores, stripping the `role:` prefix."""
    token = f"{role}:"
    return frozendict(
        {
            key.removeprefix(token): core
            for key, core in compiled_cores.items()
            if key.startswith(token)
        }
    )


def _nnbegm_inner_action(
    *, context: SolverBuildContext, outer_action: ActionName
) -> ActionName:
    """The regime's single inner continuous action (not the outer one).

    The v1 nested scope carries exactly one inner continuous action; its
    name identifies which recorded action the published inner policy
    replaces in simulation.
    """
    names = [
        name
        for name in context.state_action_space.continuous_action_names
        if name != outer_action
    ]
    if len(names) != 1:
        msg = (
            "NNBEGM supports exactly one inner continuous action besides "
            f"the outer action '{outer_action}', found {sorted(names)}."
        )
        raise RegimeInitializationError(msg)
    return names[0]


def _outer_state_domain_at[M: DatedGenerationMaterializer | None](
    *,
    period: int,
    period_to_state_nodes: (frozendict[int, frozendict[StateName, Float1D]] | None),
    outer_state: StateName,
    representative_outer_values: Float1D,
    materializer: M,
) -> tuple[tuple[float, float], M]:
    """Return the outer state's declared endpoints in one period.

    A domain endpoint is a node value, so it is the solved period's own. With an
    age-specialized outer grid the representative age's endpoints are the wrong
    ones everywhere else: a stock only the later ages hold would be judged out of
    domain and dropped, and a stock past a narrower age's edge would be admitted
    with no value function to read it on.

    Args:
        period: The period whose endpoints are read.
        period_to_state_nodes: Immutable mapping of period to that period's
            age-specialized state nodes, or `None` for an age-invariant regime.
        outer_state: Name of the outer state whose domain is read.
        representative_outer_values: The representative age's outer nodes, used
            wherever the period declares none of its own.

    Returns:
        Tuple of the outer state's lowest and highest node in that period, and
        the owner that holds what reading them placed.
    """
    nodes = (
        representative_outer_values
        if period_to_state_nodes is None
        else period_to_state_nodes.get(period, {}).get(
            outer_state, representative_outer_values
        )
    )
    if materializer is None:
        return (float(nodes[0]), float(nodes[-1])), materializer
    first, materializer = materializer.with_validation(
        function=_nnbegm_grid_first, arguments=frozendict({"points": nodes})
    )
    last, materializer = materializer.with_validation(
        function=_nnbegm_grid_last, arguments=frozendict({"points": nodes})
    )
    return (float(first), float(last)), materializer


def _nested_inverse_marginal(
    *,
    context: SolverBuildContext,
    rows_on_state_grid: bool,
    inner_action: ActionName,
    savings_top: float,
) -> Callable[..., FloatND] | None:
    """The regime's inverse marginal utility, if payload-derivation-safe.

    The nested simulation payload derives the inner consumption rows from the
    carry's marginal via the envelope theorem, which requires (a) the inner
    carry rows to live on the shared liquid state grid and (b) an inverse of
    `u'` free of state/param bindings (a state-dependent utility would need
    per-row bindings the kernel-level derivation does not perform). Mirrors
    the inner solve's own choice: the model's closed-form
    `inverse_marginal_utility` when its only parameter is
    `marginal_continuation`, else the iEGM numeric inversion of the utility's
    action-derivative under the same bracket convention as the solve
    (`step_core`), provided utility is a function of the inner action alone.
    Anything else returns `None`: the solve is unaffected and simulation
    keeps the grid-argmax path.
    """
    if not rows_on_state_grid:
        return None
    closed_form = context.functions.get("inverse_marginal_utility")
    if closed_form is not None and tuple(inspect.signature(closed_form).parameters) == (
        "marginal_continuation",
    ):
        return closed_form
    utility = context.functions.get(one_member_utility_name(members=context.members))
    if utility is None or tuple(inspect.signature(utility).parameters) != (
        inner_action,
    ):
        return None
    marginal_utility = jax.grad(
        _UtilityOfInnerAction(utility=utility, inner_action=inner_action)
    )
    action_upper = jnp.asarray(savings_top * 1000.0 + 1000.0)
    action_lower = jnp.asarray(1e-8, dtype=action_upper.dtype)
    return _NumericInverseMarginal(
        at_node=_NumericInverseMarginalAtNode(
            marginal_utility=marginal_utility,
            action_lower=action_lower,
            action_upper=action_upper,
        )
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class _UtilityOfInnerAction:
    """The regime's utility as a function of the inner action alone.

    The utility and the action's name are explicit fields, so the regime's
    function pool stays reachable only through this instance rather than
    through a map defined per model build.
    """

    __name__: ClassVar[str] = "utility_of_inner_action"
    """Name reported for the differentiated map."""

    utility: EconFunction
    """The regime's utility, which reads the inner action and nothing else."""

    inner_action: ActionName
    """Name of the inner continuous action the utility is a function of."""

    def __call__(self, action: FloatND) -> FloatND:
        """Return utility at one inner-action level."""
        return self.utility(**{self.inner_action: action})


@dataclass(frozen=True, kw_only=True, eq=False)
class _NumericInverseMarginalAtNode:
    """Invert the inner marginal utility at one marginal-continuation node."""

    marginal_utility: Callable[[FloatND], FloatND]
    """The action-derivative of the regime's utility."""

    action_lower: FloatND
    """Lower end of the bracket the root is searched in."""

    action_upper: FloatND
    """Upper end of the bracket the root is searched in."""

    def __call__(self, marginal_continuation: FloatND) -> FloatND:
        """Return the inner action whose marginal utility is the argument."""
        return numeric_inverse_marginal_utility(
            marginal_continuation=marginal_continuation,
            marginal_utility=self.marginal_utility,
            c_lower=self.action_lower,
            c_upper=self.action_upper,
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class _NumericInverseMarginal:
    """Invert the inner marginal utility over a whole array of nodes."""

    at_node: _NumericInverseMarginalAtNode
    """The per-node inversion, mapped over the flattened argument."""

    def __call__(self, marginal_continuation: FloatND) -> FloatND:
        """Return the inner actions the given marginal continuations imply."""
        flat = jnp.ravel(jnp.asarray(marginal_continuation))
        roots = jax.vmap(self.at_node)(flat)
        return roots.reshape(jnp.shape(marginal_continuation))


def _resolve_branch_fixed_cost(
    *,
    aggregator: OuterBranchAggregator,
    context: SolverBuildContext,
) -> tuple[UniformObservedFixedCost | None, Callable[..., FloatND] | None]:
    """Validate and resolve a fixed-cost branch aggregator at build time.

    Returns `(None, None)` for the deterministic maximum. For
    `UniformObservedFixedCost`, checks the analytic-integration contract:

    - the shock must *not* be a solve state (the closed form replaces its
      grid; a leftover state would integrate the cost twice);
    - the scale function must exist and read only `period`, `age`, and flat
      params — the collapse applies one scalar scale per period, so a state-
      dependent scale is out of the supported scope.

    An aggregator outside the supported set is rejected rather than run as
    the deterministic maximum, which would publish a value function for an
    aggregation the caller did not ask for.
    """
    _fail_if_aggregator_unsupported(aggregator)
    if not isinstance(aggregator, UniformObservedFixedCost):
        return None, None
    if aggregator.shock_name in context.state_action_space.states:
        msg = (
            f"UniformObservedFixedCost integrates the shock "
            f"'{aggregator.shock_name}' analytically; remove its solve-state "
            f"grid from regime '{context.regime_name}' (keeping it would "
            "integrate the cost twice)."
        )
        raise RegimeInitializationError(msg)
    scale_function = context.functions.get(aggregator.scale_function)
    if scale_function is None:
        msg = (
            f"UniformObservedFixedCost.scale_function "
            f"'{aggregator.scale_function}' is not a function of regime "
            f"'{context.regime_name}'."
        )
        raise RegimeInitializationError(msg)
    unresolvable = [
        name
        for name in inspect.signature(scale_function).parameters
        if name not in ("period", "age") and name not in context.flat_param_names
    ]
    if unresolvable:
        msg = (
            f"UniformObservedFixedCost.scale_function "
            f"'{aggregator.scale_function}' reads {sorted(unresolvable)}; the "
            "per-period scalar scale may only read `period`, `age`, and flat "
            "params (a state-dependent scale is outside the supported scope)."
        )
        raise RegimeInitializationError(msg)
    return aggregator, scale_function


def _fail_if_aggregator_unsupported(aggregator: OuterBranchAggregator) -> None:
    """Reject a branch aggregator whose fold the kernels do not implement.

    `NNBEGM` executes exactly two folds — the deterministic hard maximum and
    the analytically integrated uniform observed fixed cost. Any other
    concrete `OuterBranchAggregator` names an aggregation with no kernel
    behind it, so it is refused here instead of silently taking the
    deterministic branch.
    """
    if isinstance(aggregator, DeterministicOuterMaximum | UniformObservedFixedCost):
        return
    msg = (
        f"NNBEGM does not implement the branch aggregation "
        f"{type(aggregator).__name__}; use DeterministicOuterMaximum() or "
        "UniformObservedFixedCost(...)."
    )
    raise RegimeInitializationError(msg)


def _branch_scale_check(
    *,
    regime_name: RegimeName,
    ages: TimeAxis,
    branch_aggregation_by_period: frozendict[
        int, tuple[UniformObservedFixedCost | None, Callable[..., FloatND] | None]
    ],
) -> ParamCheck | None:
    """Build the preflight over the fixed cost's per-period scale, if any.

    The ages are closed over here rather than taken through the check's own
    call, which stays `(*, flat_params)` — the signature every solver author
    writes a `ParamCheck` against.

    Returns `None` when no period aggregates a fixed cost, so a deterministic
    regime carries no check at all.
    """
    # Ascending, so a failing check names the earliest period out of support.
    periods = tuple(
        sorted(
            period
            for period, (fixed_cost, _) in branch_aggregation_by_period.items()
            if fixed_cost is not None
        )
    )

    if not periods:
        return None

    def _check(*, flat_params: FlatParams) -> None:
        _fail_if_branch_scale_outside_support(
            regime_name=regime_name,
            periods=periods,
            branch_aggregation_by_period=branch_aggregation_by_period,
            regime_params=regime_kernel_params(
                flat_params=flat_params, regime_name=regime_name
            ),
            ages=ages,
        )

    return _check


def _fail_if_branch_scale_outside_support(
    *,
    regime_name: RegimeName,
    periods: tuple[int, ...],
    branch_aggregation_by_period: frozendict[
        int, tuple[UniformObservedFixedCost | None, Callable[..., FloatND] | None]
    ],
    regime_params: FlatRegimeParams,
    ages: TimeAxis,
) -> None:
    """Reject a fixed-cost scale outside the closed form's support.

    The analytic fold is defined for finite `B >= 0`. Negative values are
    adjustment subsidies rather than costs; NaN and infinity poison or
    degenerate the cutoff calculation. Every period carrying a fixed cost is
    checked because an age-varying schedule can leave the range only once.
    """
    for period in periods:
        _, scale_function = branch_aggregation_by_period[period]
        scale = _resolve_branch_scale(
            scale_function=scale_function,
            regime_params=regime_params,
            period=period,
            ages=ages,
        )
        values = np.asarray(scale, dtype=float).reshape(-1)
        supported = np.isfinite(values) & (values >= 0.0)
        if np.all(supported):
            continue
        msg = (
            f"UniformObservedFixedCost in regime '{regime_name}' needs a "
            f"finite scale `B >= 0`; the scale function evaluates to "
            f"{values[~supported][0]} at period {period}. The closed form "
            "reads every nonpositive scale as `B = 0` (the deterministic "
            "maximum), so a negative or nonfinite draw would publish an "
            "aggregation that was never requested."
        )
        raise RegimeInitializationError(msg)


def _resolve_branch_scale(
    *,
    scale_function: Callable[..., FloatND] | None,
    regime_params: FlatRegimeParams,
    period: int,
    ages: TimeAxis,
) -> FloatND:
    """Evaluate the fixed cost's per-period scalar scale at kernel-call time."""
    if scale_function is None:  # pragma: no cover - guarded at build time
        msg = "branch_fixed_cost set without a resolved scale function"
        raise RegimeInitializationError(msg)
    kwargs: dict[ReferenceName, EconFunctionArg] = {}
    for name in inspect.signature(scale_function).parameters:
        if name == "period":
            kwargs[name] = jnp.asarray(period)
        elif name == "age":
            kwargs[name] = jnp.asarray(ages.values[period])
        else:
            kwargs[name] = regime_params[name]
    return jnp.asarray(scale_function(**kwargs))


def _ride_along_inner_kernel(
    *, kernel: PeriodKernel, role: str
) -> _RideAlongNBEGMPeriodKernel:
    """Return the inner kernel as the ride-along NB-EGM kernel it must be.

    The nested composite calls its inner kernels directly and republishes their
    program graphs, so it requires the concrete ride-along kernel rather than
    the abstract period-kernel protocol. The outer state is a ride-along state
    of every inner solve, so any other kernel is a wiring defect.
    """
    if not isinstance(kernel, _RideAlongNBEGMPeriodKernel):
        msg = (
            f"NNBEGM's {role} inner kernel must be a ride-along NB-EGM period "
            f"kernel; got {type(kernel).__name__}."
        )
        raise TypeError(msg)
    return kernel


@beartype(conf=REGIME_CONF)
def _fail_if_inner_is_not_nbegm(inner: NBEGM) -> None:
    """Enforce the public NNBEGM composition despite inert type stubs.

    The planned DCEGM-or-NBEGM inner unification belongs to the follow-on NEGM
    fold.  The current public NNBEGM solver is the NBEGM-specific composition,
    so accepting another object here would defer a structural error until
    private margin binding or kernel construction.
    """
    if not isinstance(inner, NBEGM):
        cls = type(inner)
        raise RegimeInitializationError(
            "NNBEGM.inner must be an NBEGM numerical configuration, got "
            f"{cls.__module__}.{cls.__qualname__}."
        )


def _fail_if_inner_carry_rows_not_grid_aligned(*, inner: Solver) -> None:
    """Refuse an inner solver whose carry rows do not sit on the state grid.

    The bridged outer envelope replaces `value` and `marginal_utility` per
    candidate and rides the keeper's `endog_grid` through unchanged, which is
    only correct when every candidate publishes rows at the same abscissae.
    """
    if not inner.egm_continuation_layout.rows_share_state_grid:
        msg = (
            f"NNBEGM's inner solver {type(inner).__name__} publishes carry rows "
            "off the shared state grid, but the bridged outer envelope folds "
            "candidates pointwise and reuses the keeper's `endog_grid`, so the "
            "folded rows would pair one candidate's values with another's "
            "abscissae. Use an inner solver whose "
            "`egm_continuation_layout.rows_share_state_grid` is True."
        )
        raise RegimeInitializationError(msg)


def _fail_if_nnbegm_carry_publishes_topology_rows(
    *, template: ContinuationPayload | None
) -> None:
    if isinstance(template, EGMCarry) and ("breakpoints",) in template.leaves():
        msg = (
            "NNBEGM publishes a bridged (pointwise, finite-grid) outer "
            "envelope, which cannot represent the inner config's jump-topology "
            "rows. Use `jump_read='bridged'` on the inner NBEGM or remove the "
            "declared jump breakpoints."
        )
        raise RegimeInitializationError(msg)


def _nnbegm_grid_first(*, points: Float1D) -> ScalarFloat:
    """Read the original first grid node as an admitted stage."""
    return points[0]


def _nnbegm_grid_last(*, points: Float1D) -> ScalarFloat:
    """Read the original last grid node as an admitted stage."""
    return points[-1]
