"""Model-level normalization of age specialization.

`normalize_age_specialization` is to `AgeSpecializedFunction` / `AgeSpecializedGrid`
what `normalize_regime_phases` is to `Phased`: the single, early boundary that
resolves the public markers into concrete, build-time objects. It runs immediately
after phase normalization, because — unlike phase, which is known from one regime —
age specialization needs the model `AgeGrid` and each regime's active periods.

After this step:

- every age-specialized **function** factory has been called once per active period,
  and each marker is replaced by a `PeriodizedUserFunction` holding the concrete
  per-period callables (never the factory);
- every age-specialized **grid** factory has been called once per active period, its
  shape-invariance contract validated, and the concrete grids/nodes recorded in an
  `AgeGridSchedule`; the phase specs and the representative regime carry the concrete
  representative-age grid;
- no downstream object retains a `build(age)` factory, so backward induction,
  simulation, AOT compilation, diagnostics, and output only *select* prebuilt objects.

Grid sharing across periods is keyed on `AgeSpecializedGrid.signature(age)`, or,
when none is declared, on the built grid's class, node dtype and node bytes
(recorded in the schedule);
`assert_continuation_grids_agree` cross-checks a shared group's resolved nodes at
build time, so an under-specified signature raises instead of silently merging
periods with genuinely different grids.
"""

import dataclasses
import inspect
from collections.abc import Callable, Hashable, KeysView
from dataclasses import dataclass
from typing import NoReturn, TypeVar, cast, overload

import numpy as np
from jax import numpy as jnp

from _lcm.constraints.dynamic_bound import ScalarFloor
from _lcm.constraints.processed import (
    ConstraintLike,
    ProcessedConstraintsMapping,
    normalize_constraints,
)
from _lcm.grids.continuous import ContinuousGrid
from _lcm.post_decision_bound import _PostDecisionLowerBound
from _lcm.processes.base import _ContinuousStochasticProcess
from _lcm.reachability import PhaseReachability
from _lcm.regime_building.age_specialization import (
    INVARIANT,
    NodeTree,
    _describe_trait_mismatch,
    _grid_traits,
    _GridTraits,
    _GridTraitsError,
    _tree_signature,
)
from _lcm.regime_building.finalize import FinalizedUserRegime
from _lcm.regime_building.phases import PhasedRegimeSpec, RegimePhaseSpec
from _lcm.regime_building.Q_and_F import partition_continuation_targets
from _lcm.regime_building.V import VInterpolationInfo
from _lcm.time import (
    TimeAxis,
    describe_step,
    landing_step,
    specialization_coordinate_at,
    step_count,
)
from _lcm.transition_plans import TargetTransitionPlan
from _lcm.typing import (
    ConstraintFunction,
    EconFunction,
    EconFunctionArg,
    FunctionName,
    RegimeName,
    RegimeTransitionFunction,
    StateName,
    TransitionFunction,
)
from _lcm.utils.containers import unique_in_order
from lcm.collective import CollectiveUtility
from lcm.exceptions import RegimeInitializationError
from lcm.phased import Phased
from lcm.regime import ConstraintEntry, FunctionEntry, StateEntry
from lcm.transition import AgeSpecializedFunction, AgeSpecializedGrid
from lcm.typing import Float1D, UserFunction

T = TypeVar("T")
K = TypeVar("K", bound=Hashable)

# A value of a regime's `functions`, `constraints` or `states`, where a function
# marker may stand bare or as a `Phased` side.
type _RegimeEntry = FunctionEntry | ConstraintEntry | StateEntry


@dataclass(frozen=True, kw_only=True)
class PeriodizedUserFunction:
    """Concrete age-specific user functions built during model creation.

    Replaces a public `AgeSpecializedFunction` in the normalized phase specs. It
    holds only concrete callables (one per active period) and the per-period dedup
    signatures; it must never retain the user factory. `representative` is the
    first-active-period concrete callable, used by the age-invariant machinery.
    """

    representative: UserFunction
    concrete_by_period: frozendict[int, UserFunction]
    signature_by_period: frozendict[int, Hashable]

    def resolve(self, period: int) -> UserFunction:
        """Return the concrete callable for `period`."""
        return self.concrete_by_period[period]

    def signature(self, period: int) -> Hashable:
        """Return the dedup signature for `period`."""
        return self.signature_by_period[period]

    def __call__(self, *args: EconFunctionArg, **kwargs: EconFunctionArg) -> NoReturn:  # noqa: ARG002
        msg = (
            "PeriodizedUserFunction is an internal model-build object and must be "
            "resolved by period before DAG construction."
        )
        raise TypeError(msg)


@dataclass(frozen=True, kw_only=True)
class PeriodizedEconFunction:
    """Processed concrete functions, grouped by explicit user signature.

    The processed counterpart of `PeriodizedUserFunction` (params already renamed
    to qnames), produced by `processing._process_one_function`. Distinct periods
    that share a `signature` share one processed `EconFunction`, so the per-period
    Q/F build resolves by period without ever calling a user factory.
    """

    representative: EconFunction
    function_by_signature: frozendict[Hashable, EconFunction]
    signature_by_period: frozendict[int, Hashable]

    def resolve(self, period: int) -> EconFunction:
        """Return the processed function for `period`."""
        return self.function_by_signature[self.signature_by_period[period]]

    def signature(self, period: int) -> Hashable:
        """Return the dedup signature for `period`."""
        return self.signature_by_period[period]

    def __call__(self, *args: EconFunctionArg, **kwargs: EconFunctionArg) -> NoReturn:  # noqa: ARG002
        msg = (
            "PeriodizedEconFunction is an internal model-build object and must be "
            "resolved by period before DAG tracing."
        )
        raise TypeError(msg)


# A leaf of the function, constraint and transition trees a phase holds: a
# function, a periodized family of functions, a transition plan, or an optional
# function the regime does not declare.
type PeriodizableNode = (
    EconFunction
    | ConstraintFunction
    | TransitionFunction
    | RegimeTransitionFunction
    | UserFunction
    | PeriodizedUserFunction
    | PeriodizedEconFunction
    | TargetTransitionPlan
    | None
)


@dataclass(frozen=True, kw_only=True)
class ResolvedAgeGrid:
    """One age-specialized grid resolved concretely for one period."""

    grid: ContinuousGrid
    nodes: Float1D
    signature: Hashable


@dataclass(frozen=True, kw_only=True)
class AgeGridSchedule:
    """All concrete age-dependent grid data, built during model creation.

    `by_period` holds the periods where a regime is active, and each step a regime
    sits out holds the grids of its next occurrence, where a value read at that
    step lives; an inactive period has no placeholder grid.
    `specialized_states_by_regime` records, per regime, which continuous states
    are age-specialized.
    """

    by_period: frozendict[
        int,
        frozendict[RegimeName, frozendict[StateName, ResolvedAgeGrid]],
    ]
    specialized_states_by_regime: frozendict[RegimeName, frozenset[StateName]]

    def grid_signature(
        self,
        *,
        period: int,
        regime_name: RegimeName,
    ) -> Hashable:
        """Per-state grid signatures for a regime's grids at `period`.

        Each is the user-declared `AgeSpecializedGrid.signature(age)` value, or
        the built grid's class, node dtype and node bytes when none is declared —
        the sole contract that decides whether two periods may share a compiled
        program.
        """
        entries = self.by_period.get(period, {}).get(regime_name, {})
        return tuple(
            (state_name, entries[state_name].signature)
            for state_name in sorted(entries)
        )


@dataclass(frozen=True, kw_only=True)
class PeriodRegimes:
    """Every regime declaration as it stands at each period.

    A period-`t` EGM kernel reads its targets' resources DAG at `t + 1`; an
    `AgeSpecializedFunction` is a different callable at every age, so the
    target's representative-age declaration is not the one the child solved.
    """

    by_period: frozendict[int, frozendict[RegimeName, FinalizedUserRegime]]
    """Per period, every regime with its age markers resolved at that period.

    A regime that declares no marker, or is inactive at the period, keeps its
    representative declaration; at a step it sits out it is declared as at its
    next occurrence.
    """

    function_signatures: frozendict[int, frozendict[RegimeName, Hashable]]
    """Per period, the user-declared `AgeSpecializedFunction.signature(age)`
    values of each regime declaring a function marker, active at the period."""


@dataclass(frozen=True, kw_only=True)
class AgeNormalizationResult:
    """Output of `normalize_age_specialization`."""

    representative_user_regimes: frozendict[RegimeName, FinalizedUserRegime]
    phased_specs: frozendict[RegimeName, PhasedRegimeSpec]
    grid_schedule: AgeGridSchedule | None
    period_regimes: PeriodRegimes | None


def resolve_periodized_node(*, node: PeriodizableNode, period: int) -> PeriodizableNode:
    """Return a periodized function's concrete callable for `period`; else it."""
    if isinstance(node, (PeriodizedUserFunction, PeriodizedEconFunction)):
        return node.resolve(period)
    return node


def periodized_node_signature(*, node: PeriodizableNode, period: int) -> Hashable:
    """`node`'s period signature: its explicit signature, or `INVARIANT`."""
    if isinstance(node, (PeriodizedUserFunction, PeriodizedEconFunction)):
        return node.signature(period)
    return INVARIANT


def resolve_periodized_nodes(
    *, mapping: frozendict[str, PeriodizableNode], period: int
) -> frozendict[str, PeriodizableNode]:
    """Resolve every periodized function in a flat mapping at `period`.

    Returns the input unchanged when it holds no periodized node, so an
    age-invariant model builds byte-identically to one with no per-age wiring.
    """
    if not any(
        isinstance(node, (PeriodizedUserFunction, PeriodizedEconFunction))
        for node in mapping.values()
    ):
        return mapping
    return frozendict(
        {
            name: resolve_periodized_node(node=node, period=period)
            for name, node in mapping.items()
        }
    )


def resolve_periodized_user_functions(
    *, functions: frozendict[FunctionName, UserFunction], period: int
) -> frozendict[FunctionName, UserFunction]:
    """Resolve every periodized user function of a phase at `period`.

    Returns the input unchanged when it holds no periodized function.
    """
    if not any(isinstance(func, PeriodizedUserFunction) for func in functions.values()):
        return functions
    return frozendict(
        {
            name: func.resolve(period)
            if isinstance(func, PeriodizedUserFunction)
            else func
            for name, func in functions.items()
        }
    )


def resolve_periodized_pools_by_period(
    *,
    functions: frozendict[str, PeriodizableNode],
    constraints: frozendict[str, PeriodizableNode],
    periods: tuple[int, ...],
) -> frozendict[
    int, tuple[frozendict[str, PeriodizableNode], frozendict[str, PeriodizableNode]]
]:
    """Resolve a function pool and a constraint pool at each of `periods`.

    Periods whose explicit signatures agree on both pools share one resolved
    pair, so a consumer keyed by object identity builds once per signature.
    """
    pools_by_signature: dict[
        Hashable,
        tuple[frozendict[str, PeriodizableNode], frozendict[str, PeriodizableNode]],
    ] = {}
    pools_by_period = {}
    for period in periods:
        signature = (
            periodized_tree_signature(tree=functions, period=period),
            periodized_tree_signature(tree=constraints, period=period),
        )
        if signature not in pools_by_signature:
            pools_by_signature[signature] = (
                resolve_periodized_nodes(mapping=functions, period=period),
                resolve_periodized_nodes(mapping=constraints, period=period),
            )
        pools_by_period[period] = pools_by_signature[signature]
    return frozendict(pools_by_period)


def resolve_periodized_tree(
    *, tree: NodeTree[PeriodizableNode], period: int
) -> NodeTree[PeriodizableNode]:
    """Resolve periodized leaves recursively while preserving mapping structure."""
    if not any(
        isinstance(node, (frozendict, PeriodizedUserFunction, PeriodizedEconFunction))
        for node in tree.values()
    ):
        return tree
    return frozendict(
        {
            name: (
                resolve_periodized_tree(tree=node, period=period)
                if isinstance(node, frozendict)
                else resolve_periodized_node(node=node, period=period)
            )
            for name, node in tree.items()
        }
    )


def periodized_tree_signature(
    *, tree: NodeTree[PeriodizableNode], period: int
) -> Hashable:
    """Fingerprint a (possibly nested) mapping of nodes at `period`.

    Recurse into `frozendict` values and emit sorted `(path, signature)` pairs, so a
    periodized node nested under one key cannot collide with one under another.
    Mirrors the structure of pylcm's nested transition trees.
    """
    return _tree_signature(
        tree=tree, leaf_signature=_PeriodizedNodeSignature(period=period)
    )


@dataclass(frozen=True)
class _PeriodizedNodeSignature:
    """Leaf-signature callback fingerprinting a node at one fixed period."""

    period: int
    """The period every node is fingerprinted at."""

    def __call__(self, node: PeriodizableNode) -> Hashable:
        return periodized_node_signature(node=node, period=self.period)


def continuation_grid_signature_from_schedule(
    *,
    grid_schedule: AgeGridSchedule | None,
    target_period: int,
    target_regimes: tuple[RegimeName, ...],
) -> Hashable:
    """Grid-signature key for a period's continuation targets at `t+1`.

    Contains only the `AgeSpecializedGrid` signatures (see
    `AgeGridSchedule.grid_signature`) of the actual target regimes' grids at
    `target_period`. Periods whose continuation grids share these signatures may
    share a compiled `Q_and_F`.
    """
    if grid_schedule is None:
        return ()
    return tuple(
        (
            target_regime,
            grid_schedule.grid_signature(
                period=target_period, regime_name=target_regime
            ),
        )
        for target_regime in target_regimes
        if target_regime in grid_schedule.by_period.get(target_period, {})
    )


def assert_continuation_grids_agree(
    *,
    grid_schedule: AgeGridSchedule | None,
    target_regimes: tuple[RegimeName, ...],
    periods: tuple[int, ...],
) -> None:
    """Raise if periods sharing a Q_and_F group disagree on resolved continuation nodes.

    An explicit `AgeSpecializedGrid.signature(age)` is a cheap, user-supplied
    pre-filter for program sharing, not a correctness guarantee: two periods can
    share a signature while `build(age)` resolves to genuinely different grids (an
    under-specified or constant signature). The default signature keys on the node
    bytes, so it never groups periods this check rejects. Comparing every group
    member's resolved nodes at build time turns that mistake into a loud,
    actionable error instead of a silently wrong Q_and_F.
    """
    if grid_schedule is None or not periods[1:]:
        return
    representative_period = periods[0]
    for target_regime in target_regimes:
        for state_name in grid_schedule.specialized_states_by_regime.get(
            target_regime, frozenset()
        ):
            rep_entry = (
                grid_schedule.by_period.get(representative_period + 1, {})
                .get(target_regime, {})
                .get(state_name)
            )
            if rep_entry is None:
                continue
            for period in periods[1:]:
                entry = (
                    grid_schedule.by_period.get(period + 1, {})
                    .get(target_regime, {})
                    .get(state_name)
                )
                if entry is None or entry.nodes.shape != rep_entry.nodes.shape:
                    continue
                if not bool(jnp.array_equal(entry.nodes, rep_entry.nodes)):
                    msg = (
                        f"Periods {representative_period} and {period} share an "
                        f"`AgeSpecializedGrid.signature(age)` for state "
                        f"'{state_name}' in regime '{target_regime}', but their "
                        f"resolved nodes differ. Equal signatures are a dedup "
                        f"pre-filter, not a correctness guarantee: the signature "
                        f"function must distinguish every period whose grid "
                        f"actually differs."
                    )
                    raise RegimeInitializationError(msg)


def group_periods_by_key(
    *, active_periods: tuple[int, ...], key: Callable[..., K]
) -> frozendict[K, tuple[int, ...]]:
    """Group a regime's active periods by a caller-supplied signature key.

    Periods with an equal key share one compiled program downstream; each
    group's period order is preserved, so its first entry is a valid
    representative period to resolve periodized nodes at.
    """
    configs: dict[K, list[int]] = {}
    for period in active_periods:
        configs.setdefault(key(period=period), []).append(period)
    return frozendict({group: tuple(periods) for group, periods in configs.items()})


def expand_groups_to_periods(
    *,
    grouped_periods: frozendict[K, tuple[int, ...]],
    built_by_group: frozendict[K, T],
) -> frozendict[int, T]:
    """Map each period back to the compiled object built for its group."""
    result: dict[int, T] = {}
    for group_key, periods in grouped_periods.items():
        for period in periods:
            result[period] = built_by_group[group_key]
    return frozendict(result)


def continuation_group_key(
    *,
    phase_reachability: PhaseReachability,
    source_regime_name: RegimeName,
    functions: frozendict[str, PeriodizableNode],
    constraints: frozendict[str, PeriodizableNode],
    grid_schedule: AgeGridSchedule | None,
    continuation_info: (
        Callable[[int], frozendict[RegimeName, VInterpolationInfo]] | None
    ) = None,
    continuation_functions: frozendict[str, PeriodizableNode] | None = None,
    gated_reference_regimes: frozendict[RegimeName, tuple[RegimeName, ...]] = (
        frozendict({})
    ),
) -> _ContinuationGroupKey:
    """Build the per-period grouping key shared by Q_and_F construction and diagnostics.

    Groups by (target configuration, per-period policy signature,
    continuation-grid signature): with no age-specialized node the policy
    signature is constant and the grouping collapses to the target
    configuration alone.

    Args:
        phase_reachability: Static reachability graph for the phase.
        source_regime_name: Name of the regime whose periods are grouped.
        functions: Mapping of function names to functions, for the policy signature.
        constraints: Mapping of constraint names to functions, for the policy
            signature.
        grid_schedule: Age-grid schedule, or `None` when no state is
            age-specialized.
        continuation_info: Per-period continuation interpolation info. When given,
            the stateless/carry partition of the targets enters the signature, so
            periods that read a target's continuation differently never share one
            compiled program. Omit only where the caller builds nothing that
            depends on that partition.
        continuation_functions: The perceived (solve-phase) continuation pool, when
            it differs from `functions`. Its per-period signature enters the key, so
            periods whose pool resolves to different closures never share a compiled
            kernel. `None` contributes a constant and collapses out of the grouping.
        gated_reference_regimes: Mapping of gated-edge target regime names to the
            regimes that edge's leg fallbacks read. Those are
            interpolated at `period + 1` beside the target itself, so their grids
            belong in the continuation signature: without them two periods whose
            reference grids differ would share one compiled kernel, and the
            reference would be read on one of the two periods' nodes in both.
            Empty for a regime declaring no gated edge.

    Returns:
        A callable mapping a period to its grouping key.

    """

    return _ContinuationGroupKey(
        phase_reachability=phase_reachability,
        source_regime_name=source_regime_name,
        functions=functions,
        constraints=constraints,
        grid_schedule=grid_schedule,
        continuation_info=continuation_info,
        continuation_functions=continuation_functions,
        gated_reference_regimes=gated_reference_regimes,
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class _ContinuationGroupKey:
    """Per-period grouping key over targets, policy, and continuation signatures."""

    phase_reachability: PhaseReachability
    """Static reachability graph for the phase."""
    source_regime_name: RegimeName
    """Name of the regime whose periods are grouped."""
    functions: frozendict[str, PeriodizableNode]
    """Mapping of function names to functions, for the policy signature."""
    constraints: frozendict[str, PeriodizableNode]
    """Mapping of constraint names to functions, for the policy signature."""
    grid_schedule: AgeGridSchedule | None
    """Age-grid schedule, or `None` when no state is age-specialized."""
    continuation_info: (
        Callable[[int], frozendict[RegimeName, VInterpolationInfo]] | None
    )
    """Per-period continuation interpolation info, or `None` to omit the partition."""
    continuation_functions: frozendict[str, PeriodizableNode] | None
    """The perceived continuation pool when it differs from `functions`."""
    gated_reference_regimes: frozendict[RegimeName, tuple[RegimeName, ...]]
    """Mapping of gated-edge targets to the regimes the edge's gate and legs read."""

    def __call__(self, *, period: int) -> tuple[tuple[RegimeName, ...], Hashable]:
        complete = (
            ()
            if period == self.phase_reachability.n_steps - 1
            else self.phase_reachability.targets(
                step=period, source=self.source_regime_name
            )
        )
        # Beside each continuation target, the grids a gated edge into that
        # target reads: its leg fallbacks are interpolated
        # at `period + 1` too, and a reference regime need not be a target.
        read_regimes = unique_in_order(
            (
                *complete,
                *(
                    reference
                    for target in complete
                    for reference in self.gated_reference_regimes.get(target, ())
                ),
            )
        )
        continuation_sig = continuation_grid_signature_from_schedule(
            grid_schedule=self.grid_schedule,
            target_period=period + 1,
            target_regimes=read_regimes,
        )
        scalar_targets: tuple[RegimeName, ...] = ()
        if self.continuation_info is not None:
            _, scalar_targets = partition_continuation_targets(
                targets=complete,
                regime_to_v_interpolation_info=self.continuation_info(period),
            )
        signature = (
            periodized_tree_signature(tree=self.functions, period=period),
            periodized_tree_signature(tree=self.constraints, period=period),
            continuation_sig,
            scalar_targets,
            (
                periodized_tree_signature(
                    tree=self.continuation_functions, period=period
                )
                if self.continuation_functions is not None
                else ()
            ),
        )
        return (complete, signature)


def continuation_info_lookup(
    *,
    period_to_regime_v_interp: (
        frozendict[int, frozendict[RegimeName, VInterpolationInfo]] | None
    ),
    regime_to_v_interpolation_info: frozendict[RegimeName, VInterpolationInfo],
) -> Callable[[int], frozendict[RegimeName, VInterpolationInfo]]:
    """Build the per-period continuation-info lookup shared by solve and diagnostics.

    Uses each target's grid at period `t+1` where age-specialized (from the
    schedule-built per-period map), falling back to its representative grid
    otherwise.
    """

    return _ContinuationInfoLookup(
        period_to_regime_v_interp=period_to_regime_v_interp,
        regime_to_v_interpolation_info=regime_to_v_interpolation_info,
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class _ContinuationInfoLookup:
    """Per-period continuation info, on the `t+1` grid where age-specialized."""

    period_to_regime_v_interp: (
        frozendict[int, frozendict[RegimeName, VInterpolationInfo]] | None
    )
    """Per-period interpolation info from the schedule, or `None` when age-invariant."""
    regime_to_v_interpolation_info: frozendict[RegimeName, VInterpolationInfo]
    """Representative-grid interpolation info per regime."""

    def __call__(self, period: int) -> frozendict[RegimeName, VInterpolationInfo]:
        if self.period_to_regime_v_interp is None:
            return self.regime_to_v_interpolation_info
        per_period = self.period_to_regime_v_interp.get(period + 1, frozendict())
        return frozendict(
            {
                regime_name: per_period.get(regime_name, info)
                for regime_name, info in self.regime_to_v_interpolation_info.items()
            }
        )


@dataclass(frozen=True, kw_only=True)
class _ResolvedFunctionMarker:
    representative: UserFunction
    concrete_by_period: frozendict[int, UserFunction]
    signature_by_period: frozendict[int, Hashable]


@dataclass(frozen=True, kw_only=True)
class _ResolvedGridMarker:
    representative: ContinuousGrid
    concrete_by_period: frozendict[int, ResolvedAgeGrid]


def _resolve_function_marker(
    *,
    regime_name: RegimeName,
    marker: AgeSpecializedFunction,
    active_periods: tuple[int, ...],
    ages: TimeAxis,
) -> _ResolvedFunctionMarker:
    """Build one function marker's concrete callables over its active periods.

    Every active period's `build(age)` must return a callable exposing the same
    parameter names; only the callable's behavior may vary. This mirrors the
    shape-invariance contract `_resolve_grid_marker` enforces for grids.
    """
    concrete_by_period: dict[int, UserFunction] = {}
    signature_by_period: dict[int, Hashable] = {}
    first_params: frozenset[str] | None = None
    first_period: int | None = None
    for period in active_periods:
        age = specialization_coordinate_at(ages=ages, step=period)
        concrete = marker.build(age)
        params = frozenset(inspect.signature(concrete).parameters)
        if first_params is None:
            first_params, first_period = params, period
        elif first_params != params:
            msg = (
                f"AgeSpecializedFunction in regime '{regime_name}' is not "
                f"parameter-invariant: build(age) returned parameters "
                f"{sorted(first_params)} at "
                f"{describe_step(ages=ages, step=cast('int', first_period))}, but "
                f"{sorted(params)} at {describe_step(ages=ages, step=period)}. "
                "Every concrete function "
                f"returned by build must expose the same call signature; only "
                f"its behavior may vary."
            )
            raise RegimeInitializationError(msg)
        concrete_by_period[period] = concrete
        signature_by_period[period] = marker.signature(age)
    representative_period = active_periods[0]
    return _ResolvedFunctionMarker(
        representative=concrete_by_period[representative_period],
        concrete_by_period=frozendict(concrete_by_period),
        signature_by_period=frozendict(signature_by_period),
    )


def _reject_runtime_points_grid(
    *,
    regime_name: RegimeName,
    state_name: StateName,
    grid: ContinuousGrid,
) -> None:
    """Reject an `AgeSpecializedGrid` that resolves to a runtime-points grid.

    Age specialization is resolved completely at model creation; a grid whose
    points arrive through model parameters at solve/simulation time belongs to the
    separate runtime-points `IrregSpacedGrid` path, not inside an age marker.
    """
    if bool(getattr(grid, "pass_points_at_runtime", False)):
        msg = (
            f"AgeSpecializedGrid state '{state_name}' in regime '{regime_name}' "
            f"resolves to a {type(grid).__name__} whose points are supplied at "
            f"runtime. AgeSpecializedGrid is resolved completely at model creation. "
            f"Use a plain runtime-points IrregSpacedGrid, or supply concrete points "
            f"from build(age)."
        )
        raise RegimeInitializationError(msg)


def _resolve_grid_marker(
    *,
    regime_name: RegimeName,
    state_name: StateName,
    marker: AgeSpecializedGrid,
    active_periods: tuple[int, ...],
    ages: TimeAxis,
) -> _ResolvedGridMarker:
    """Build one grid marker's concrete grids over its active periods, validated.

    Every active period's `build(age)` must return a `ContinuousGrid` of the same
    class, points mode, resolved node shape, dtype, weak_type and `off_grid`
    rule; only node values may vary. Runtime-points grids are rejected outright.
    """
    concrete_by_period: dict[int, ResolvedAgeGrid] = {}
    first_traits: _GridTraits | None = None
    first_period: int | None = None
    for period in active_periods:
        age = specialization_coordinate_at(ages=ages, step=period)
        grid = marker.build(age)
        if not isinstance(grid, ContinuousGrid) or isinstance(
            grid, _ContinuousStochasticProcess
        ):
            msg = (
                f"AgeSpecializedGrid '{state_name}' in regime '{regime_name}' "
                f"build(age) must return a plain ContinuousGrid, not a stochastic "
                f"process; got {type(grid).__name__} at "
                f"{describe_step(ages=ages, step=period)}. "
                f"Age-varying process states are not supported."
            )
            raise RegimeInitializationError(msg)
        _reject_runtime_points_grid(
            regime_name=regime_name, state_name=state_name, grid=grid
        )
        nodes = grid.to_jax()
        try:
            traits = _grid_traits(grid=grid, nodes=nodes)
        except _GridTraitsError as error:
            msg = (
                f"AgeSpecializedGrid '{state_name}' in regime '{regime_name}' at "
                f"{describe_step(ages=ages, step=period)}: {error}"
            )
            raise RegimeInitializationError(msg) from error
        if first_traits is None:
            first_traits, first_period = traits, period
        elif first_traits != traits:
            msg = (
                f"AgeSpecializedGrid '{state_name}' in regime '{regime_name}' is not "
                "shape-invariant: "
                f"{_describe_trait_mismatch(first=first_traits, other=traits)} "
                "The first active age is at "
                f"{describe_step(ages=ages, step=cast('int', first_period))}, the "
                f"offending one at {describe_step(ages=ages, step=period)}. "
                "Age-varying grids must keep the same class, "
                f"points mode, resolved node shape/dtype and off_grid rule at every "
                f"active age; only their bounds or node values may vary."
            )
            raise RegimeInitializationError(msg)
        concrete_by_period[period] = ResolvedAgeGrid(
            grid=grid,
            nodes=nodes,
            signature=(
                (type(grid), str(nodes.dtype), np.asarray(nodes).tobytes())
                if marker.signature is None
                else marker.signature(age)
            ),
        )
    representative_period = active_periods[0]
    return _ResolvedGridMarker(
        representative=concrete_by_period[representative_period].grid,
        concrete_by_period=frozendict(concrete_by_period),
    )


@overload
def _representative_function(
    *,
    value: FunctionEntry,
    function_cache: frozendict[int, _ResolvedFunctionMarker],
    period: int | None = None,
) -> FunctionEntry: ...
@overload
def _representative_function(
    *,
    value: ConstraintEntry,
    function_cache: frozendict[int, _ResolvedFunctionMarker],
    period: int | None = None,
) -> ConstraintEntry: ...
@overload
def _representative_function(
    *,
    value: StateEntry,
    function_cache: frozendict[int, _ResolvedFunctionMarker],
    period: int | None = None,
) -> StateEntry: ...
def _representative_function(
    *,
    value: _RegimeEntry,
    function_cache: frozendict[int, _ResolvedFunctionMarker],
    period: int | None = None,
) -> _RegimeEntry:
    """Replace every age-function marker in an entry by its concrete callable.

    Returns the marker's concrete callable for `period` — the first-active-period
    one when `period` is `None` — a `Phased` with its variants or a
    `CollectiveUtility` with its members' utilities likewise replaced, or the
    value unchanged. Periods that share a signature share one callable:
    the one built at the earliest period of that signature group, the same rule
    `PeriodizedEconFunction` resolves by. A marker only the simulate slice reads
    is resolved only at the periods an agent can occupy; elsewhere no solve
    reads it, and it keeps its representative.
    """
    if isinstance(value, AgeSpecializedFunction):
        resolved = function_cache[id(value)]
        if period is None:
            return resolved.representative
        if period not in resolved.signature_by_period:
            return resolved.representative
        signature = resolved.signature_by_period[period]
        group_period = min(
            other
            for other, other_signature in resolved.signature_by_period.items()
            if other_signature == signature
        )
        return resolved.concrete_by_period[group_period]
    if isinstance(value, Phased):
        return Phased(
            solve=cast(
                "UserFunction",
                _representative_function(
                    value=value.solve, function_cache=function_cache, period=period
                ),
            ),
            simulate=cast(
                "UserFunction",
                _representative_function(
                    value=value.simulate, function_cache=function_cache, period=period
                ),
            ),
        )
    if isinstance(value, CollectiveUtility):
        return dataclasses.replace(
            value,
            utilities=frozendict(
                {
                    member: _representative_function(
                        value=utility, function_cache=function_cache, period=period
                    )
                    for member, utility in value.utilities.items()
                }
            ),
        )
    return value


def _restore_representative_floor_source(*, value: FunctionEntry) -> FunctionEntry:
    """Keep concrete producer declarations behind scalar-checked marker views."""
    if isinstance(value, ScalarFloor):
        return value.function
    if isinstance(value, Phased):
        return Phased(
            solve=cast(
                "UserFunction", _restore_representative_floor_source(value=value.solve)
            ),
            simulate=cast(
                "UserFunction",
                _restore_representative_floor_source(value=value.simulate),
            ),
        )
    return value


def _representative_regime(
    *,
    user_regime: FinalizedUserRegime,
    function_cache: frozendict[int, _ResolvedFunctionMarker],
    grid_cache: frozendict[int, _ResolvedGridMarker],
    period: int | None = None,
) -> FinalizedUserRegime:
    """Rebuild one regime with every age marker replaced by its concrete object.

    The returned regime has no public age markers: functions/constraints markers
    become concrete callables, and `AgeSpecializedGrid` states become concrete
    grids, both at `period` (an active period of the regime).

    With `period=None` they are the first-active callables and the
    representative-age grids. That regime is the input to parameter-template
    creation, variable/grid discovery, the base state-action space, published
    function sets, and age-invariant validation.
    """
    functions = {
        name: _restore_representative_floor_source(
            value=_representative_function(
                value=user_regime.decomposed_functions.get(name, value),
                function_cache=function_cache,
                period=period,
            )
        )
        for name, value in user_regime.functions.items()
    }
    constraints = {
        name: (
            dataclasses.replace(
                value,
                lower_bound=_representative_function(
                    value=user_regime.decomposed_functions[f"{name}_lower"],
                    function_cache=function_cache,
                    period=period,
                ),
            )
            if isinstance(value, _PostDecisionLowerBound)
            and callable(value.lower_bound)
            else cast(
                "ConstraintEntry",
                _representative_function(
                    value=value, function_cache=function_cache, period=period
                ),
            )
        )
        for name, value in user_regime.constraints.items()
    }
    states = {
        name: (
            (
                grid_cache[id(spec)].representative
                if period is None
                else grid_cache[id(spec)].concrete_by_period[period].grid
            )
            if isinstance(spec, AgeSpecializedGrid)
            else _representative_function(
                value=spec, function_cache=function_cache, period=period
            )
        )
        for name, spec in user_regime.states.items()
    }
    return user_regime.rebuild(
        functions=functions,
        constraints=constraints,
        states=states,
    )


def _periodize_functions[V](
    *,
    mapping: frozendict[FunctionName, V],
    function_cache: frozendict[int, _ResolvedFunctionMarker],
) -> frozendict[FunctionName, V | PeriodizedUserFunction]:
    """Replace every age-function marker in a phase-slice mapping.

    Phase slices come from `normalize_regime_phases`, so `Phased` is already
    resolved: a value is either a plain callable or a bare `AgeSpecializedFunction`.
    Each marker becomes a `PeriodizedUserFunction` built from the cache.
    """
    return frozendict(
        {
            name: (
                _periodized_from_marker(function_cache[id(value)])
                if isinstance(value, AgeSpecializedFunction)
                else value
            )
            for name, value in mapping.items()
        }
    )


def _periodize_constraints(
    *,
    constraints: ProcessedConstraintsMapping,
    function_cache: frozendict[int, _ResolvedFunctionMarker],
) -> ProcessedConstraintsMapping:
    """Replace every age-function marker declared as a constraint.

    Periodizes the declarations and normalizes the result, rather than
    periodizing and patching each condition. A constraint holds two objects
    saying the same thing — what was declared and what it says — and rebuilding
    the second from the first is what keeps them in step. Patching would leave
    a periodized declaration beside a condition still closed over the marker.
    """
    periodized = _periodize_functions(
        mapping=frozendict(
            {name: constraint.declaration for name, constraint in constraints.items()}
        ),
        function_cache=function_cache,
    )
    return normalize_constraints(
        constraints=frozendict(
            {
                name: cast("ConstraintLike", declaration)
                for name, declaration in periodized.items()
            }
        )
    )


def _periodized_from_marker(
    resolved: _ResolvedFunctionMarker,
) -> PeriodizedUserFunction:
    return PeriodizedUserFunction(
        representative=resolved.representative,
        concrete_by_period=resolved.concrete_by_period,
        signature_by_period=resolved.signature_by_period,
    )


def _rewrite_phase_slice(
    *,
    phase_slice: RegimePhaseSpec,
    function_cache: frozendict[int, _ResolvedFunctionMarker],
    grid_cache: frozendict[int, _ResolvedGridMarker],
) -> RegimePhaseSpec:
    """Rewrite one phase slice: markers → periodized functions / representative grid."""
    grid_states = {
        name: (
            grid_cache[id(spec)].representative
            if isinstance(spec, AgeSpecializedGrid)
            else spec
        )
        for name, spec in phase_slice.grid_states.items()
    }
    return dataclasses.replace(
        phase_slice,
        functions=_periodize_functions(
            mapping=phase_slice.functions, function_cache=function_cache
        ),
        constraints=_periodize_constraints(
            constraints=phase_slice.constraints, function_cache=function_cache
        ),
        grid_states=frozendict(grid_states),
    )


def _regime_has_markers(user_regime: FinalizedUserRegime) -> bool:
    """Whether a regime declares any age-specialized function or grid marker.

    A carried state's `Phased.solve` side is a first-class regime function
    elsewhere in the pipeline (params template, DAG discovery), so it is checked
    alongside `functions`/`constraints`, not just the state's `AgeSpecializedGrid`
    case.
    """
    for value in (
        *user_regime.decomposed_functions.values(),
        *user_regime.constraints.values(),
        *user_regime.states.values(),
    ):
        if isinstance(value, AgeSpecializedFunction):
            return True
        if isinstance(value, Phased) and (
            isinstance(value.solve, AgeSpecializedFunction)
            or isinstance(value.simulate, AgeSpecializedFunction)
        ):
            return True
    return any(
        isinstance(spec, AgeSpecializedGrid) for spec in user_regime.states.values()
    )


def _collect_function_markers(
    user_regime: FinalizedUserRegime,
) -> frozendict[int, AgeSpecializedFunction]:
    """Every distinct age-function marker on a regime, keyed by object identity.

    Scans `functions`, `constraints`, and `states` (for a carried state's
    `Phased.solve` side), since a function marker may legally appear in any of
    the three.
    """
    markers: dict[int, AgeSpecializedFunction] = {}
    for value in (
        *user_regime.decomposed_functions.values(),
        *user_regime.constraints.values(),
        *user_regime.states.values(),
    ):
        for marker in _function_markers(value):
            markers.setdefault(id(marker), marker)
    return frozendict(markers)


def _marker_ids_in_slice(*, phase_slice: RegimePhaseSpec) -> frozenset[int]:
    """Identities of the function markers one phase slice reads."""
    return frozenset(
        id(marker)
        for value in (
            *phase_slice.functions.values(),
            *(
                constraint.declaration
                for constraint in phase_slice.constraints.values()
            ),
        )
        for marker in _function_markers(value)
    )


def _function_markers(value: _RegimeEntry) -> tuple[AgeSpecializedFunction, ...]:
    """Return `value` if it is a marker, or the markers among its `Phased` sides."""
    if isinstance(value, AgeSpecializedFunction):
        return (value,)
    if isinstance(value, Phased):
        return (*_function_markers(value.solve), *_function_markers(value.simulate))
    return ()


def _with_sat_out_steps[Entry](
    *,
    table: frozendict[int, frozendict[RegimeName, Entry]],
    ages: TimeAxis,
    names: KeysView[RegimeName],
) -> frozendict[int, frozendict[RegimeName, Entry]]:
    """Give each regime, at a step it sits out, its entry at its next occurrence.

    A value read at such a step is the value at the occurrence, so the step holds
    the occurrence's grids and functions.
    """
    filled = {step: dict(entries) for step, entries in table.items()}
    for step in range(step_count(ages)):
        for name in names:
            occurrence = landing_step(ages=ages, step=step - 1, target=name)
            if occurrence != step and name in filled.get(occurrence, {}):
                filled.setdefault(step, {})[name] = filled[occurrence][name]
    return frozendict({step: frozendict(entries) for step, entries in filled.items()})


def normalize_age_specialization(
    *,
    user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    phased_specs: frozendict[RegimeName, PhasedRegimeSpec],
    ages: TimeAxis,
    active_periods_by_regime: frozendict[RegimeName, tuple[int, ...]],
    visited_periods_by_regime: frozendict[RegimeName, tuple[int, ...]] | None = None,
) -> AgeNormalizationResult:
    """Resolve every age-specialized marker into concrete model-creation objects.

    For each regime, build every age-specialized function and grid factory once per
    period that requires it, validate the grids' shape-invariance contract, and:

    - replace public markers in the representative regime by first-active concrete
      objects (functions/constraints) and representative-age grids (states);
    - replace public markers in the phase specs by `PeriodizedUserFunction` (functions
      /constraints) and representative-age grids (grid states);
    - record all concrete period grids in an `AgeGridSchedule`.

    A marker the solve slice reads is required at every active period. A
    marker only the simulate slice reads is required where an agent can be:
    `visited_periods_by_regime`, which defaults to the active periods.

    Regimes with no markers pass through unchanged (byte-identical), so an
    age-invariant model normalizes to exactly its input. `grid_schedule` is `None`
    when no regime declares an `AgeSpecializedGrid`.

    Raises:
        RegimeInitializationError: If a grid marker violates the
            shape-invariance contract, or if a grid marker resolves to a
            runtime-points grid.
    """
    representative: dict[RegimeName, FinalizedUserRegime] = {}
    rewritten_specs: dict[RegimeName, PhasedRegimeSpec] = {}
    schedule_by_period: dict[
        int, dict[RegimeName, frozendict[StateName, ResolvedAgeGrid]]
    ] = {}
    specialized_states_by_regime: dict[RegimeName, frozenset[StateName]] = {}
    any_grid = False
    regimes_at_period: dict[int, dict[RegimeName, FinalizedUserRegime]] = {}
    signatures_at_period: dict[int, dict[RegimeName, Hashable]] = {}

    for regime_name, user_regime in user_regimes.items():
        spec = phased_specs[regime_name]
        # A regime solved at no age has no age to resolve its markers at.
        if (
            not _regime_has_markers(user_regime)
            or not active_periods_by_regime[regime_name]
        ):
            representative[regime_name] = user_regime
            rewritten_specs[regime_name] = spec
            continue

        active_periods = active_periods_by_regime[regime_name]
        solve_marker_ids = _marker_ids_in_slice(phase_slice=spec.solution)
        visited_periods = (
            active_periods
            if visited_periods_by_regime is None
            else visited_periods_by_regime[regime_name]
        )

        function_cache = frozendict(
            {
                marker_id: _resolve_function_marker(
                    regime_name=regime_name,
                    marker=marker,
                    active_periods=(
                        active_periods
                        if marker_id in solve_marker_ids
                        else visited_periods
                    ),
                    ages=ages,
                )
                for marker_id, marker in _collect_function_markers(user_regime).items()
                if marker_id in solve_marker_ids or visited_periods
            }
        )
        grid_cache = frozendict(
            {
                id(spec_grid): _resolve_grid_marker(
                    regime_name=regime_name,
                    state_name=state_name,
                    marker=spec_grid,
                    active_periods=active_periods,
                    ages=ages,
                )
                for state_name, spec_grid in user_regime.states.items()
                if isinstance(spec_grid, AgeSpecializedGrid)
            }
        )

        representative[regime_name] = _representative_regime(
            user_regime=user_regime,
            function_cache=function_cache,
            grid_cache=grid_cache,
        )
        for period in active_periods:
            regimes_at_period.setdefault(period, {})[regime_name] = (
                _representative_regime(
                    user_regime=user_regime,
                    function_cache=function_cache,
                    grid_cache=grid_cache,
                    period=period,
                )
            )
            if function_cache:
                signatures_at_period.setdefault(period, {})[regime_name] = frozendict(
                    {
                        marker_id: resolved.signature_by_period.get(period)
                        for marker_id, resolved in function_cache.items()
                    }
                )
        rewritten_specs[regime_name] = PhasedRegimeSpec(
            solution=_rewrite_phase_slice(
                phase_slice=spec.solution,
                function_cache=function_cache,
                grid_cache=grid_cache,
            ),
            simulation=_rewrite_phase_slice(
                phase_slice=spec.simulation,
                function_cache=function_cache,
                grid_cache=grid_cache,
            ),
        )

        # Record the concrete grids per active period into the schedule.
        specialized_states = frozenset(
            state_name
            for state_name, spec_grid in user_regime.states.items()
            if isinstance(spec_grid, AgeSpecializedGrid)
        )
        if specialized_states:
            any_grid = True
            specialized_states_by_regime[regime_name] = specialized_states
            state_to_marker = {
                state_name: user_regime.states[state_name]
                for state_name in specialized_states
            }
            for period in active_periods:
                schedule_by_period.setdefault(period, {})[regime_name] = frozendict(
                    {
                        state_name: grid_cache[id(marker)].concrete_by_period[period]
                        for state_name, marker in state_to_marker.items()
                    }
                )

    schedule_table = _with_sat_out_steps(
        table=frozendict(
            {step: frozendict(row) for step, row in schedule_by_period.items()}
        ),
        ages=ages,
        names=user_regimes.keys(),
    )
    regimes_table = _with_sat_out_steps(
        table=frozendict(
            {step: frozendict(row) for step, row in regimes_at_period.items()}
        ),
        ages=ages,
        names=user_regimes.keys(),
    )
    signatures_table = _with_sat_out_steps(
        table=frozendict(
            {step: frozendict(row) for step, row in signatures_at_period.items()}
        ),
        ages=ages,
        names=user_regimes.keys(),
    )

    grid_schedule = (
        AgeGridSchedule(
            by_period=schedule_table,
            specialized_states_by_regime=frozendict(specialized_states_by_regime),
        )
        if any_grid
        else None
    )

    period_regimes = (
        PeriodRegimes(
            by_period=frozendict(
                {
                    period: frozendict(representative | resolved)
                    for period, resolved in regimes_table.items()
                }
            ),
            function_signatures=signatures_table,
        )
        if regimes_table
        else None
    )

    return AgeNormalizationResult(
        representative_user_regimes=frozendict(representative),
        phased_specs=frozendict(rewritten_specs),
        grid_schedule=grid_schedule,
        period_regimes=period_regimes,
    )
