"""One-period NBEGM steps for a 1-D consumption--saving regime.

The step family, and where the solver dispatches each:

- `nbegm_one_asset_step` — a binary *jump* case boundary on the liquid state
  (`liquid < asset_limit`) shifting an additive subsidy into cash-on-hand.
  Dispatched for the direct case-piece split and for a schedule whose single
  breakpoint is a jump.
- `nbegm_multi_interval_step` — a *continuous* piecewise-affine budget (every
  breakpoint a kink or hard-constraint floor, no jump), where `coh(liquid)`
  stays continuous and monotone, so one EGM pass in `coh` space and an inversion
  of `coh(liquid)` recover the whole liquid grid with no interval seam.
- `nbegm_unified_step` — a schedule mixing kinds (jumps and kinks together):
  each continuous run of intervals solves by `coh` inversion and the cases are
  masked across the jumps.
- `nbegm_recurring_jump_step` — a schedule of multiple jump breakpoints (N
  cliffs), resolving every jump with boundary-targeting and jump-aware
  continuation reads.
- `nbegm_multi_interval_step_savings` / `nbegm_unified_step_savings` —
  savings-space variants for the ride-along path, consuming a continuation
  supplied on the exogenous savings grid instead of the next liquid grid.
- `nbegm_per_interval_continuation_step_savings` — the ride-along cell whose
  next-state law reads the liquid state, so the continuation is constant only
  within each declared interval and the step consumes one continuation row per
  interval.
- `nbegm_discrete_envelope_step` — a discrete action shifting a smooth budget:
  the continuous subproblem solves per discrete-action value and the discrete
  choice is taken by the upper envelope over the branch values.

Shared mechanics: within each case/interval the budget is smooth, so the period
solves by ordinary 1-D EGM on cash-on-hand; the recovered endogenous state is the
budget inverse. A case's value is the upper envelope over its candidate branches
(the Euler interior path, boundary-targeting saves that land on either side of a
jump, and the hard borrowing corner). Cases are NaN-dead
masked to the region where their predicate is consistent with the recovered
state and merged by the branch-aware upper envelope; the boundary's
`equality_owner` fixes which side owns the exact boundary point through the
strict/non-strict comparison split.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Literal, NamedTuple, cast, overload

import jax
import jax.numpy as jnp
from jaxtyping import Int, Scalar

from _lcm.axis_boundaries import ResolvedAxisPartition, effect_code
from _lcm.egm.euler import invert_euler
from _lcm.egm.ez_kernel import (
    ez_consumption_from_euler,
    ez_marginal_of_resource,
    ez_period_value,
)
from _lcm.egm.framed_arithmetic import binade_exponent, framed_difference
from _lcm.egm.interp import (
    interp_and_derivative_on_prepared_grid,
    interp_on_located_grid,
    prepare_padded_grid,
)
from _lcm.egm.nbegm_breakpoints import next_liquid_above
from _lcm.egm.nbegm_segments import (
    affords_an_action,
    mask_dead_candidates,
    segment_ids_from_folds,
)
from _lcm.egm.preferences import Preferences
from _lcm.egm.query_data import EGMQueryData, QueryNodeKind
from _lcm.egm.upper_envelope.certified_sign import backend_flushes_subnormals
from _lcm.egm.upper_envelope.query import (
    ComparisonArithmetic,
    EnvelopeQueryReader,
    EnvelopeWinner,
    _SavingsEnvelopeWinner,
    empty_envelope_winner,
    envelope_at_query,
    finish_envelope_winner,
    fold_ascending_runs,
    merge_envelope_winner,
    merge_query_point_columns,
    published_owner,
)
from _lcm.regime_building.argmax import max_and_smallest_id
from _lcm.solution.feasibility import (
    BoundedResult,
    ContinuationReadCounts,
    QueryInputStatus,
    merge_continuation_read_counts,
    merge_query_input_status,
    reduce_continuation_read_counts,
    reduce_query_input_status,
)
from _lcm.typing import PytreeValue
from lcm.case_piece import EqualityOwner
from lcm.typing import (
    BoolND,
    Float1D,
    FloatND,
    Int1D,
    IntND,
    ScalarBool,
    ScalarFloat,
    ScalarInt,
)

# A jump breakpoint's index into the sorted breakpoints: an int32 scalar bound with
# the kernel when the positions are static, a traced 0-d index of JAX's default
# integer width when they are recovered per cell.
type JumpPosition = Int[Scalar, ""]

# The summary of one read of a child's continuation off its nodes: the child's
# query records and, when collected, its read counts.
type NBEGMChildRead = BoundedResult[None]
# The summaries of the reads one step made, in the order it made them.
type NBEGMChildReads = tuple[NBEGMChildRead, ...]
# Reads the continuation value and its marginal at the given savings, where
# active, and returns them with the summary of that read.
type NBEGMContinuationRead = Callable[
    [FloatND, BoolND], tuple[FloatND, FloatND, NBEGMChildRead]
]

# Below this |xi| = |phi (1-rho) - 1| the Euler equation is treated as constant in
# consumption: the closed-form inversion `c = x^(1/xi)` is undefined at xi = 0, so
# the exponent is NaN-poisoned and the solve's NaN fail-fast reports it.
_DEGENERATE_EULER_EXPONENT_TOL = 1e-8

# A budget interval is flat when the consumption floor binds: cash-on-hand is constant
# in the liquid state, so the Euler inversion onto the coh-endogenous grid is degenerate
# and the interval is solved by a dense savings search at the constant budget, not EGM.
# Flatness is classified by the *relative* span of cash-on-hand across the grid — its
# range as a fraction of its magnitude — rather than an absolute slope threshold, so a
# dollar-scaled budget whose slope is tiny but non-zero (the coh grid collapses to a
# constant at working precision) is still recognised as flat.
_FLAT_SPAN_REL_TOL = 1e-6

# Intervals of the per-interval continuation step solve in chunks of this many at a
# time: parallel (vmap) within a chunk, sequential (lax.map) across chunks. Larger
# chunks run more intervals in parallel — trading peak memory (a chunk's intermediates
# materialize together) for a shallower sequential loop. A small value keeps the
# vmap memory bounded while still cutting the sequential depth to `n_intervals /
# _CHUNK_SIZE`.
_CHUNK_SIZE = 4

_RETAINED_FLOOR_ARITY = 3
_RETAINED_BOUNDARY_ARITY = 5


class _AssociatedNBEGMChannels(NamedTuple):
    """Native case channels with the original saving chosen by the same owner."""

    value: Float1D
    marginal: Float1D
    policy: Float1D
    savings: Float1D


class _NBEGMDiscreteQueryStep(NamedTuple):
    """Ordinary hard choice beside every complete conditional native tuple."""

    value: Float1D
    marginal: Float1D
    policy: Float1D
    choice: IntND
    conditional_value: FloatND
    conditional_marginal: FloatND
    conditional_policy: FloatND
    query_data: EGMQueryData


class _NBEGMQueryStep(NamedTuple):
    """Associated query channels with optional leading mapped axes."""

    value: FloatND
    """Value at each supplied liquid query."""
    marginal: FloatND
    """Native envelope marginal with respect to liquid."""
    policy: FloatND
    """Consumption associated with the same winning record."""
    query_data: EGMQueryData
    """Original saving, budget-run support and held floor continuation."""


def _single_row_nbegm_query_step(
    *,
    value: Float1D,
    marginal: Float1D,
    policy: Float1D,
    query_data: EGMQueryData,
) -> _NBEGMQueryStep:
    """Publish one checked liquid-query row before any leading-axis map."""
    return _NBEGMQueryStep(
        value=value,
        marginal=marginal,
        policy=policy,
        query_data=query_data,
    )


class _OwnedNBEGMQueryStep(NamedTuple):
    """Conditional query records and native owners with optional mapped axes."""

    value: FloatND
    """Value at each supplied liquid query."""
    marginal: FloatND
    """Native envelope marginal with respect to liquid."""
    policy: FloatND
    """Consumption associated with the same winning record."""
    query_data: EGMQueryData
    """Conditional query records independent of native winner identity."""
    owner: IntND
    """Existing stable native winner identity, or NO_OWNER."""


class _IntervalQueryWinner(NamedTuple):
    """A streamed associated winner and compact source-floor continuation."""

    winner: _SavingsEnvelopeWinner
    """The existing comparison winner with original saving endpoints."""
    corner_continuation: Float1D
    """One unmasked source-floor value per canonical interval."""
    corner_kind: Int1D
    """Independent represented support of each compact floor value."""


class _IntervalIntegrityWinner(NamedTuple):
    """A standing numeric winner beside scalar canonical child-integrity slots."""

    winner: EnvelopeWinner | _IntervalQueryWinner
    """Unchanged numeric standing tuple and optional compact corner buffers."""
    query_status: tuple[QueryInputStatus, ...] | None
    """One scalar mandatory summary per statically declared target slot."""
    continuation_read_counts: ContinuationReadCounts | None = None


type _NBEGMIntervalRows = tuple[FloatND, ...] | BoundedResult[tuple[FloatND, ...]]
type _NBEGMIntervalStep = (
    tuple[Float1D, Float1D, Float1D]
    | tuple[Float1D, Float1D, Float1D, Int1D]
    | _NBEGMQueryStep
    | _OwnedNBEGMQueryStep
)
type _NBEGMIntervalResult = (
    _NBEGMIntervalStep
    | BoundedResult[_NBEGMIntervalStep]
    | BoundedResult[_NBEGMUnownedIntervalStep]
)
type _NBEGMUnownedIntervalStep = tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep
type _NBEGMUnownedIntervalResult = (
    _NBEGMUnownedIntervalStep | BoundedResult[_NBEGMUnownedIntervalStep]
)
type _NBEGMStreamChannels = (
    tuple[Float1D, Float1D, Float1D, Int1D]
    | tuple[Float1D, Float1D, Float1D, Float1D, Int1D, Float1D, Int1D]
)
type _NBEGMStreamResult = _NBEGMStreamChannels | BoundedResult[_NBEGMStreamChannels]
type _NBEGMIntervalWinner = (
    EnvelopeWinner | _IntervalQueryWinner | _IntervalIntegrityWinner
)


def _required_nbegm_floor_saving(
    *,
    result: tuple[ScalarFloat, ScalarFloat]
    | tuple[ScalarFloat, ScalarFloat, ScalarFloat],
) -> ScalarFloat:
    """Read the retained original saving from a flat-budget optimum."""
    if len(result) != _RETAINED_FLOOR_ARITY:
        raise TypeError("A retained NB floor optimum must publish its original saving.")
    return result[2]


def _required_nbegm_boundary_savings(
    *,
    result: tuple[Float1D, Float1D, Float1D, Float1D]
    | tuple[Float1D, Float1D, Float1D, Float1D, Float1D],
) -> Float1D:
    """Read original savings from the actual retained boundary candidates."""
    if len(result) != _RETAINED_BOUNDARY_ARITY:
        raise TypeError(
            "Retained NB boundary candidates must publish original savings."
        )
    return result[4]


def _required_nbegm_case_savings(
    *, result: tuple[Float1D, Float1D, Float1D] | _AssociatedNBEGMChannels
) -> Float1D:
    """Require the actual case result that retains its selected savings."""
    if not isinstance(result, _AssociatedNBEGMChannels):
        raise TypeError("A retained NB case must publish its selected savings.")
    return result.savings


def _query_node_kind(*, value: FloatND, supported: BoolND) -> IntND:
    """Distinguish represented finite and economic values from absent nodes."""
    return jnp.where(
        supported & jnp.isfinite(value),
        QueryNodeKind.FINITE,
        jnp.where(
            supported & jnp.isneginf(value),
            QueryNodeKind.ECONOMIC_MINUS_INF,
            QueryNodeKind.PAD,
        ),
    ).astype(jnp.int32)


def _make_nbegm_query_data(
    *,
    value: Float1D,
    marginal: Float1D,
    policy: Float1D,
    savings: Float1D,
    floor_used: ScalarFloat,
    liquid_grid: Float1D,
    breakpoints: Float1D,
    corner_continuation: Float1D,
    corner_kind: Int1D | None = None,
) -> EGMQueryData:
    """Package represented original actions separately from unmasked held corners."""
    node_kind = _query_node_kind(
        value=value,
        supported=(
            jnp.isfinite(savings)
            & jnp.isfinite(policy)
            & (policy > 0.0)
            & jnp.isfinite(marginal)
        ),
    )
    supported = node_kind != QueryNodeKind.PAD
    budget_run = jnp.searchsorted(breakpoints, liquid_grid, side="right")
    return EGMQueryData(
        savings=jnp.where(supported, savings, jnp.nan),
        node_kind=node_kind,
        link_valid=(
            supported[:-1] & supported[1:] & (budget_run[:-1] == budget_run[1:])
        ),
        owner_id=jnp.where(supported, budget_run, -1).astype(jnp.int32),
        side_id=jnp.where(supported, 0, -1).astype(jnp.int32),
        floor_used=floor_used,
        corner_continuation=corner_continuation,
        corner_kind=(
            _query_node_kind(
                value=corner_continuation,
                supported=jnp.ones_like(corner_continuation, dtype=bool),
            )
            if corner_kind is None
            else corner_kind
        ),
        corner_interval_id=jnp.arange(corner_continuation.shape[0], dtype=jnp.int32),
        corner_side_id=jnp.zeros(corner_continuation.shape, dtype=jnp.int32),
    )


def _interp_continuation_value(
    *, query: FloatND, grid: Float1D, value: Float1D
) -> FloatND:
    """Read a value carry without interpolating through infeasible rows.

    Feasibility carries publish ``-inf`` outside their domain. ``jnp.interp``
    combines both bracketing ordinates even at an exact node, so a finite value
    whose neighbour is ``-inf`` becomes NaN. This reader preserves exact nodes,
    returns ``-inf`` throughout an infeasible link, and performs ordinary linear
    interpolation only when both endpoints are finite.

    Below the first node the read continues the edge segment (`_read_below_grid`);
    above the last node it holds that node's value.
    """
    upper = jnp.searchsorted(grid, query, side="right")
    lower = jnp.clip(upper - 1, 0, grid.shape[0] - 1)
    upper = jnp.clip(upper, 0, grid.shape[0] - 1)
    left_grid = grid[lower]
    right_grid = grid[upper]
    left_value = value[lower]
    right_value = value[upper]

    width = right_grid - left_grid
    safe_width = jnp.where(width != 0.0, width, 1.0)
    interpolated = (
        (right_grid - query) * left_value + (query - left_grid) * right_value
    ) / safe_width
    across_infeasible = jnp.isneginf(left_value) | jnp.isneginf(right_value)
    interior = jnp.where(across_infeasible, -jnp.inf, interpolated)
    exact = query == left_grid
    inside = jnp.where(exact, left_value, interior)
    on_grid = jnp.where(
        query <= grid[0],
        value[0],
        jnp.where(query >= grid[-1], value[-1], inside),
    )
    below, _slope = _read_below_grid(query=query, grid=grid, values=value)
    return jnp.where(query < grid[0], below, on_grid)


def _read_below_grid(
    *,
    query: FloatND,
    grid: Float1D,
    values: Float1D,
    jumps: Float1D | None = None,
    equality_owner: EqualityOwner = "otherwise",
) -> tuple[FloatND, FloatND]:
    """Read the edge segment of a value carry and its slope, for queries below it.

    A landing below the first node is worth what the edge segment's line says there,
    as in the read a ride-along state uses (`interp_on_padded_grid`). Holding the
    first node's value would credit a level of liquid the agent does not have.
    The slope is the marginal value that belongs to this read, so the Euler
    inversion and the value it is compared at describe the same continuation.

    The first node's value is held, with slope zero, where the segment has no usable
    slope: at an infeasible (`-inf`) endpoint, on a one-node grid, and where a jump
    separates the first two nodes, which then lie on different branches. A jump below
    the first node is not visible to this read, because no node samples its far side.

    Only queries below `grid[0]` may use the result. Above the last node every
    reader of this module holds the last value, the convention of `DCEGM` and of the
    ride-along read.
    """
    edge_values = values[:2]
    if jumps is not None:
        # The node on a jump belongs to the side that owns equality.
        side = "right" if equality_owner == "otherwise" else "left"
        branch = jnp.searchsorted(jumps, grid[:2], side=side)
        edge_values = jnp.where(branch == branch[0], edge_values, values[0])
    edge_grid = grid[:2]
    return interp_and_derivative_on_prepared_grid(
        x_query=query,
        search_grid=edge_grid,
        valid_length=jnp.int32(edge_grid.shape[0]),
        xp=edge_grid,
        fp=edge_values,
    )


def _marginal_with_edge_slope(
    *,
    query: Float1D,
    grid: Float1D,
    values: Float1D,
    marginal: Float1D,
    jumps: Float1D | None = None,
    equality_owner: EqualityOwner = "otherwise",
) -> Float1D:
    """Replace the marginal read below the first node by the value read's slope."""
    _below, slope = _read_below_grid(
        query=query,
        grid=grid,
        values=values,
        jumps=jumps,
        equality_owner=equality_owner,
    )
    return jnp.where(query < grid[0], slope, marginal)


@overload
def nbegm_multi_interval_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    flat_interval_mask: tuple[bool, ...] | None = None,
    arithmetic: ComparisonArithmetic = "certified",
    feasibility_partition: ResolvedAxisPartition | None = None,
    feasible_interval_mask: BoolND | None = None,
    boundary_savings_targets: Float1D | None = None,
    boundary_next_liquid: Float1D | None = None,
    retain_query: Literal[False] = False,
    query_grid: Float1D | None = None,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[Float1D, Float1D, Float1D], NBEGMChildReads]: ...


@overload
def nbegm_multi_interval_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    flat_interval_mask: tuple[bool, ...] | None = None,
    arithmetic: ComparisonArithmetic = "certified",
    feasibility_partition: ResolvedAxisPartition | None = None,
    feasible_interval_mask: BoolND | None = None,
    boundary_savings_targets: Float1D | None = None,
    boundary_next_liquid: Float1D | None = None,
    retain_query: Literal[True],
    return_owner: bool = False,
    query_grid: Float1D | None = None,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[_NBEGMQueryStep | _OwnedNBEGMQueryStep, NBEGMChildReads]: ...


@overload
def nbegm_multi_interval_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    flat_interval_mask: tuple[bool, ...] | None = None,
    arithmetic: ComparisonArithmetic = "certified",
    feasibility_partition: ResolvedAxisPartition | None = None,
    feasible_interval_mask: BoolND | None = None,
    boundary_savings_targets: Float1D | None = None,
    boundary_next_liquid: Float1D | None = None,
    retain_query: bool = False,
    return_owner: bool = False,
    query_grid: Float1D | None = None,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[
    tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep | _OwnedNBEGMQueryStep,
    NBEGMChildReads,
]: ...


def nbegm_multi_interval_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    flat_interval_mask: tuple[bool, ...] | None = None,
    arithmetic: ComparisonArithmetic = "certified",
    feasibility_partition: ResolvedAxisPartition | None = None,
    feasible_interval_mask: BoolND | None = None,
    boundary_savings_targets: Float1D | None = None,
    boundary_next_liquid: Float1D | None = None,
    retain_query: bool = False,
    return_owner: bool = False,
    query_grid: Float1D | None = None,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[
    tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep | _OwnedNBEGMQueryStep,
    NBEGMChildReads,
]:
    """Solve one period of a piecewise-affine, continuous-budget regime by EGM.

    The breakpoints partition the liquid axis into intervals on which cash-on-hand
    is affine, `coh = slope_i * liquid + intercept_i`. With a continuous budget
    (every breakpoint a kink, no jump), `coh(liquid)` is continuous and monotone, so
    its inverse is a single continuous map. EGM therefore runs once in `coh` space —
    `coh = consumption + savings` — and the endogenous liquid is recovered by
    inverting `coh(liquid)` on the grid, leaving no interval seam to under-cover. The
    marginal value of liquid scales by the active interval's slope (the envelope
    theorem through the affine budget).

    A slope-0 interval is a hard-constraint floor: cash-on-hand is pinned at the
    floor for every liquid in it, so the value is constant — the floor's own
    optimum. The coh inversion is degenerate there, so a flat interval's interior
    candidates are pulled onto its crossing breakpoint (where they link to the
    rising interior just above) and a flat corner segment carries the constant value
    across the interval below. The `s = 0` corner — consume the whole cash-on-hand,
    the hard borrowing corner — competes over the whole grid, and the interior path,
    the flat corners, and that corner merge by the branch-aware upper envelope.

    The candidate set is the Euler path plus those corners; it carries neither the
    dense per-savings-node corner family nor the `s = savings_grid[-1]` corner that
    `nbegm_multi_interval_step_savings` builds. A continuation kink strictly between
    two Euler roots has no Euler root of its own, and the finite-grid optimum at
    high cash-on-hand can be to save the grid maximum, so a regime with either shape
    belongs on the savings-space step; here the value would sit below the dense
    optimum in exactly those two regions.

    Args:
        next_value: Next period's value on `next_liquid_grid`.
        next_marginal: Next period's marginal value of liquid on
            `next_liquid_grid`.
        liquid_grid: Regular liquid-state grid (ascending). This period's value,
            marginal, and policy are published on it.
        next_liquid_grid: The same state's grid in the *next* period (ascending);
            the abscissae `next_value` and `next_marginal` are tabulated on. Equal
            to `liquid_grid` unless the liquid state is an `AgeSpecializedGrid`.
        savings_grid: Post-decision savings grid `s = coh - consumption` (>= 0).
        discount_factor: Discount factor.
        preferences: One shared preferences bundle or one bundle per branch.
        next_liquid: The regime's own law of motion evaluated at each savings
            node — where a given level of savings lands next period.
        marginal_return: That law's derivative with respect to savings, same
            shape. How the landing point moves when savings move, which is the
            factor the Euler equation discounts the continuation marginal by.
            For the conventional law this is the gross return at every node.
        coh_slopes: Per-interval cash-on-hand slope in liquid, length N+1.
        coh_intercepts: Per-interval cash-on-hand intercept, length N+1.
        breakpoints: Sorted ascending liquid breakpoints, length N.
        flat_interval_mask: Static per-interval flag, length N+1, marking the
            hard-constraint (slope-0) floor intervals. `None` means no floor.
        arithmetic: Which arithmetic decides envelope ownership; see
            `envelope_at_query`. `"certified"` delegates to the installed
            exact-affine kernel and orders stored operands by exact affine value,
            right extension, exact slope, and stable stored index; invalid or
            non-finite geometry refuses the query and publishes NaN in all channels.
            `"ordinary"` takes the largest read in the working format, at a
            fraction of the cost, and is adequate where candidate values are
            separated by much more than the format's resolution.
        feasibility_partition: Owner-aware liquid partition containing the
            compiled feasibility boundaries. Each feasible equality boundary
            receives a dense savings-node point-candidate block.
        feasible_interval_mask: Whether each interval of
            `feasibility_partition` is feasible. Must be supplied with the
            partition.
        boundary_savings_targets: Savings values that land on or immediately
            beside the child carry's feasibility boundaries. `None` adds no
            child-boundary candidates.
        boundary_next_liquid: Child liquid landing points paired with
            `boundary_savings_targets`. `None` adds no child-boundary
            candidates.

    Returns:
        Tuple of this period's value, marginal value of liquid, and consumption
        policy, each on `liquid_grid`.

    """
    return _nbegm_multi_interval_step_selected(
        next_value=next_value,
        next_marginal=next_marginal,
        liquid_grid=liquid_grid,
        next_liquid_grid=next_liquid_grid,
        savings_grid=savings_grid,
        discount_factor=discount_factor,
        preferences=preferences,
        next_liquid=next_liquid,
        marginal_return=marginal_return,
        coh_slopes=coh_slopes,
        coh_intercepts=coh_intercepts,
        breakpoints=breakpoints,
        flat_interval_mask=flat_interval_mask,
        arithmetic=arithmetic,
        feasibility_partition=feasibility_partition,
        feasible_interval_mask=feasible_interval_mask,
        boundary_savings_targets=boundary_savings_targets,
        boundary_next_liquid=boundary_next_liquid,
        retain_query=retain_query,
        return_owner=return_owner,
        query_grid=query_grid,
        continuation_read=continuation_read,
        envelope_read=envelope_at_query,
    )


def _nbegm_multi_interval_step_selected(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    flat_interval_mask: tuple[bool, ...] | None = None,
    arithmetic: ComparisonArithmetic = "certified",
    feasibility_partition: ResolvedAxisPartition | None = None,
    feasible_interval_mask: BoolND | None = None,
    boundary_savings_targets: Float1D | None = None,
    boundary_next_liquid: Float1D | None = None,
    retain_query: bool = False,
    return_owner: bool = False,
    query_grid: Float1D | None = None,
    continuation_read: NBEGMContinuationRead | None = None,
    envelope_read: EnvelopeQueryReader,
) -> tuple[
    tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep | _OwnedNBEGMQueryStep,
    NBEGMChildReads,
]:
    """Build the unchanged original bank and read it with selected arithmetic."""
    reads: NBEGMChildReads = ()
    interval_of_grid = jnp.searchsorted(breakpoints, liquid_grid, side="right")
    coh_grid = (
        coh_slopes[interval_of_grid] * liquid_grid + coh_intercepts[interval_of_grid]
    )
    query = liquid_grid if query_grid is None else query_grid
    if query_grid is None:
        coh_query = coh_grid
    else:
        query_interval = jnp.searchsorted(breakpoints, query, side="right")
        coh_query = coh_slopes[query_interval] * query + coh_intercepts[query_interval]

    euler = _nbegm_continuous_euler_candidates(
        next_value=next_value,
        next_marginal=next_marginal,
        next_liquid_grid=next_liquid_grid,
        savings_grid=savings_grid,
        discount_factor=discount_factor,
        preferences=preferences,
        next_liquid=next_liquid,
        marginal_return=marginal_return,
        continuation_read=continuation_read,
    )
    value_next, marginal_next, consumption, coh_endog = euler[:4]
    # An endogenous cash-on-hand beyond the grid's coh range inverts to a liquid
    # beyond the grid; the boundary segments' slopes continue the inversion there,
    # so the branch's last live link still brackets the boundary query points.
    liquid_endog = _invert_coh_with_linear_extension(
        coh_endog=coh_endog, coh_case_grid=coh_grid, liquid_grid=liquid_grid
    )
    # Marginal value of liquid = u'(c) * d coh / d liquid; the slope is the active
    # interval's at the recovered liquid (envelope theorem through the budget).
    endog_interval = jnp.searchsorted(breakpoints, liquid_endog, side="right")
    slope_endog = coh_slopes[endog_interval]
    value_endog = euler.value
    marginal_endog = slope_endog * euler.marginal

    upper_edges = jnp.concatenate([breakpoints, liquid_grid[-1:]])
    lower_edges = jnp.concatenate([liquid_grid[:1], breakpoints])
    flat_indices = _flat_interval_indices(
        flat_interval_mask=flat_interval_mask, n_intervals=coh_slopes.shape[0]
    )
    # Pull each flat interval's degenerate interior candidates onto its crossing
    # breakpoint at the floor's own optimum, where they link to the rising interior
    # just above; a flat corner below carries the constant value across the interval.
    # The floor's optimum is read by a dense consumption search at `coh = floor` —
    # robust to a recurring flat continuation, where the Euler inversion is degenerate.
    (
        (
            liquid_endog,
            value_endog,
            consumption,
            marginal_endog,
            saving_endog,
            flat_corners,
            flat_savings,
        ),
        more_reads,
    ) = _nbegm_flat_interval_candidates(
        flat_indices=flat_indices,
        coh_intercepts=coh_intercepts,
        endog_interval=endog_interval,
        lower_edges=lower_edges,
        upper_edges=upper_edges,
        liquid_endog=liquid_endog,
        value_endog=value_endog,
        consumption=consumption,
        marginal_endog=marginal_endog,
        next_liquid_grid=next_liquid_grid,
        next_value=next_value,
        discount_factor=discount_factor,
        preferences=preferences,
        savings_grid=savings_grid,
        next_liquid=next_liquid,
        retain_query=retain_query,
        continuation_read=continuation_read,
    )
    reads = (*reads, *more_reads)
    # Degenerate-inversion guard: where the continuation is flat (a recurring floor
    # gives zero marginal value of liquid), the Euler inversion sends consumption to
    # infinity, so those interior candidates are spurious. Drop the ones not already
    # pulled onto a floor crossing; the floor corner and the s=0 corner cover them.
    degenerate = _degenerate_inversion(marginal=marginal_next, consumption=consumption)
    in_any_flat = jnp.isin(endog_interval, jnp.asarray(flat_indices, dtype=jnp.int32))
    liquid_endog = jnp.where(degenerate & ~in_any_flat, jnp.nan, liquid_endog)
    # A non-concave (convex-kinked) budget can fold the interior path back, so keep
    # its monotone runs apart for the upper envelope.
    interior_segment = segment_ids_from_folds(endog_grid=liquid_endog)
    next_segment = _next_segment_id(segment=interior_segment)

    parts = _CandidateParts(
        endog=(liquid_endog,),
        value=(value_endog,),
        policy=(consumption,),
        marginal=(marginal_endog,),
        segment=(interior_segment,),
        saving=(
            (jnp.where(jnp.isnan(liquid_endog), jnp.nan, saving_endog),)
            if retain_query
            else ()
        ),
    )

    # Hard borrowing corner: save nothing, consume all of this point's cash-on-hand,
    # and land wherever the declared law sends the savings grid's lowest node. A
    # candidate over the whole grid, since the constraint binds wherever the no-save
    # corner beats the Euler path.
    last_node, last_node_reads = _savings_to_last_node(
        next_value=next_value,
        next_liquid_grid=next_liquid_grid,
        savings_grid=savings_grid,
        next_liquid=next_liquid,
        continuation_read=continuation_read,
    )
    reads = (*reads, *last_node_reads)
    endpoint_corners = _savings_endpoint_corners(
        endog_grid=liquid_grid,
        coh=coh_grid,
        savings_grid=savings_grid,
        continuation_at_savings=value_next,
        preferences=preferences,
        discount_factor=discount_factor,
        coh_slope=coh_slopes[interval_of_grid],
        valid=True,
        first_segment=next_segment,
        last_node=last_node,
        retain_saving=retain_query,
    )
    parts = parts + endpoint_corners
    n_endpoint_segments = len(endpoint_corners.segment)

    for offset, (edges, values, policies, marginals) in enumerate(flat_corners):
        parts = parts + _CandidateParts(
            endog=(edges,),
            value=(values,),
            policy=(policies,),
            marginal=(marginals,),
            saving=(jnp.full((2,), flat_savings[offset]),) if retain_query else (),
            segment=(
                jnp.full((2,), next_segment + float(n_endpoint_segments + offset)),
            ),
        )
    first_point_segment = (
        next_segment + float(n_endpoint_segments) + float(len(flat_corners))
    )
    current_boundary, n_current_boundary_segments = (
        _current_feasibility_boundary_candidates(
            feasibility_partition=feasibility_partition,
            liquid_grid=liquid_grid,
            savings_grid=savings_grid,
            continuation_at_savings=value_next,
            coh_slopes=coh_slopes,
            coh_intercepts=coh_intercepts,
            budget_breakpoints=breakpoints,
            preferences=preferences,
            discount_factor=discount_factor,
            first_segment=first_point_segment,
            retain_saving=retain_query,
        )
    )
    boundary_corners, more_reads = _boundary_savings_corners(
        boundary_savings_targets=boundary_savings_targets,
        boundary_next_liquid=boundary_next_liquid,
        lowest_savings=savings_grid[0],
        liquid_grid=liquid_grid,
        coh_grid=coh_grid,
        coh_slope=coh_slopes[interval_of_grid],
        next_liquid_grid=next_liquid_grid,
        next_value=next_value,
        preferences=preferences,
        discount_factor=discount_factor,
        first_segment=first_point_segment + float(n_current_boundary_segments),
        retain_saving=retain_query,
        continuation_read=continuation_read,
    )
    reads = (*reads, *more_reads)
    parts = parts + current_boundary + boundary_corners

    if retain_query:
        published = envelope_read(
            endog_grid=jnp.concatenate(parts.endog),
            policy=jnp.concatenate(parts.policy),
            value=jnp.concatenate(parts.value),
            marginal=jnp.concatenate(parts.marginal),
            segment_id=jnp.concatenate(parts.segment),
            x_query=query,
            arithmetic=arithmetic,
            feasibility_partition=feasibility_partition,
            feasible_interval_mask=feasible_interval_mask,
            candidate_savings=jnp.concatenate(parts.saving),
            return_owner=return_owner,
        )
        value, policy, marginal, saving = published[:4]
        value, marginal, policy = _publish_no_action_carry(
            value=value,
            marginal=marginal,
            policy=policy,
            coh=coh_query,
            lowest_savings=savings_grid[0],
            lowest_feasible_savings=_lowest_feasible_savings(
                savings_grid=savings_grid, continuation=value_next
            ),
        )
        data = _make_nbegm_query_data(
            value=value,
            marginal=marginal,
            policy=policy,
            savings=saving,
            floor_used=savings_grid[0],
            liquid_grid=query,
            breakpoints=breakpoints,
            corner_continuation=jnp.broadcast_to(value_next[0], coh_slopes.shape),
        )
        if return_owner:
            if len(published) != 5:  # noqa: PLR2004 - original value/policy/marginal/saving/owner ABI
                raise TypeError("Owned NB publication lost its native winner readout.")
            return _OwnedNBEGMQueryStep(
                value,
                marginal,
                policy,
                data,
                published_owner(value=value, stable_index=published[4]),
            ), reads
        return _single_row_nbegm_query_step(
            value=value,
            marginal=marginal,
            policy=policy,
            query_data=data,
        ), reads

    value, policy, marginal = envelope_read(
        endog_grid=jnp.concatenate(parts.endog),
        policy=jnp.concatenate(parts.policy),
        value=jnp.concatenate(parts.value),
        marginal=jnp.concatenate(parts.marginal),
        segment_id=jnp.concatenate(parts.segment),
        x_query=query,
        arithmetic=arithmetic,
        feasibility_partition=feasibility_partition,
        feasible_interval_mask=feasible_interval_mask,
    )
    return _publish_no_action_carry(
        value=value,
        marginal=marginal,
        policy=policy,
        coh=coh_query,
        lowest_savings=savings_grid[0],
        lowest_feasible_savings=_lowest_feasible_savings(
            savings_grid=savings_grid, continuation=value_next
        ),
    ), reads


class _NBEGMContinuousEulerCandidates(NamedTuple):
    """Keep the original Euler operands before any liquid-coordinate inversion."""

    value_next: Float1D
    marginal_next: Float1D
    consumption: Float1D
    resources: Float1D
    value: Float1D
    marginal: Float1D


def _nbegm_continuous_euler_candidates(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    continuation_read: NBEGMContinuationRead | None,
) -> _NBEGMContinuousEulerCandidates:
    """Build the original continuous NB Euler path in resource coordinates."""
    if continuation_read is None:
        value_next = _interp_continuation_value(
            query=next_liquid, grid=next_liquid_grid, value=next_value
        )
        marginal_next = _marginal_with_edge_slope(
            query=next_liquid,
            grid=next_liquid_grid,
            values=next_value,
            marginal=jnp.interp(next_liquid, next_liquid_grid, next_marginal),
        )
    else:
        value_next, marginal_next = next_value, next_marginal
    consumption = preferences.inverse_marginal_utility(
        discount_factor * marginal_return * marginal_next
    )
    coh_endog = consumption + savings_grid
    return _NBEGMContinuousEulerCandidates(
        value_next,
        marginal_next,
        consumption,
        coh_endog,
        preferences.utility(consumption) + discount_factor * value_next,
        preferences.marginal_utility(consumption),
    )


class _NBEGMFlatIntervalCandidates(NamedTuple):
    """The unchanged native rows and their flat-budget corner records."""

    liquid_endog: Float1D
    value_endog: Float1D
    consumption: Float1D
    marginal_endog: Float1D
    saving_endog: Float1D
    flat_corners: tuple[tuple[Float1D, Float1D, Float1D, Float1D], ...]
    flat_savings: tuple[ScalarFloat, ...]


def _nbegm_flat_interval_candidates(
    *,
    flat_indices: tuple[int, ...],
    coh_intercepts: Float1D,
    endog_interval: IntND,
    lower_edges: Float1D,
    upper_edges: Float1D,
    liquid_endog: Float1D,
    value_endog: Float1D,
    consumption: Float1D,
    marginal_endog: Float1D,
    next_liquid_grid: Float1D,
    next_value: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    savings_grid: Float1D,
    next_liquid: Float1D,
    retain_query: bool,
    continuation_read: NBEGMContinuationRead | None,
) -> tuple[_NBEGMFlatIntervalCandidates, NBEGMChildReads]:
    """Build actual flat-budget optimum candidates in their stored interval order."""
    reads: NBEGMChildReads = ()
    flat_corners: list[tuple[Float1D, Float1D, Float1D, Float1D]] = []
    flat_savings: list[ScalarFloat] = []
    saving_endog = savings_grid
    for i in flat_indices:
        floor_result, floor_result_reads = _floor_optimum(
            floor_coh=coh_intercepts[i],
            next_liquid_grid=next_liquid_grid,
            next_value=next_value,
            discount_factor=discount_factor,
            preferences=preferences,
            savings_grid=savings_grid,
            next_liquid=next_liquid,
            retain_savings=retain_query,
            continuation_read=continuation_read,
        )
        reads = (*reads, *floor_result_reads)
        floor_value, floor_policy = floor_result[:2]
        in_flat = endog_interval == i
        if retain_query:
            floor_saving = _required_nbegm_floor_saving(result=floor_result)
            flat_savings.append(floor_saving)
            saving_endog = jnp.where(in_flat, floor_saving, saving_endog)
        liquid_endog = jnp.where(in_flat, upper_edges[i], liquid_endog)
        value_endog = jnp.where(in_flat, floor_value, value_endog)
        consumption = jnp.where(in_flat, floor_policy, consumption)
        marginal_endog = jnp.where(in_flat, 0.0, marginal_endog)
        edges = jnp.stack([lower_edges[i], upper_edges[i]])
        if retain_query:
            floor_live = jnp.isfinite(floor_saving)
            liquid_endog = jnp.where(in_flat & ~floor_live, jnp.nan, liquid_endog)
            edges = jnp.where(floor_live, edges, jnp.nan)
        flat_corners.append(
            (
                edges,
                jnp.full((2,), floor_value),
                jnp.full((2,), floor_policy),
                jnp.zeros((2,)),
            )
        )
    return _NBEGMFlatIntervalCandidates(
        liquid_endog,
        value_endog,
        consumption,
        marginal_endog,
        saving_endog,
        tuple(flat_corners),
        tuple(flat_savings),
    ), reads


@dataclass(frozen=True, kw_only=True)
class _CandidateParts:
    """Associated candidate channels, each holding its blocks in offer order.

    Adding two records appends the second's blocks channel by channel, without
    copying numeric leaves. `saving` stays empty when savings are not retained.
    """

    endog: tuple[Float1D, ...] = ()
    value: tuple[Float1D, ...] = ()
    policy: tuple[Float1D, ...] = ()
    marginal: tuple[Float1D, ...] = ()
    segment: tuple[Float1D, ...] = ()
    saving: tuple[Float1D, ...] = ()

    def __add__(self, other: _CandidateParts) -> _CandidateParts:
        return _CandidateParts(
            endog=self.endog + other.endog,
            value=self.value + other.value,
            policy=self.policy + other.policy,
            marginal=self.marginal + other.marginal,
            segment=self.segment + other.segment,
            saving=self.saving + other.saving,
        )


def _linear_extension(
    *,
    x: Float1D,
    x_node: ScalarFloat,
    x_next: ScalarFloat,
    y_node: ScalarFloat,
    y_next: ScalarFloat,
) -> Float1D:
    """`y_node + (x - x_node) * (y_next - y_node) / (x_next - x_node)`.

    Every difference is FRAMED — divided by its own pair's `2**max(e_a, e_b)`
    before being formed — so none of them can overflow on operands the format
    holds. The three magnitudes are then recombined through integer exponents and
    applied once, at the end.

    The result may still be infinite, and legitimately so: this is an
    EXTRAPOLATION, and continuing a steep boundary slope far past the sampled
    range genuinely leaves the format. What it can no longer do is report `inf`
    or `NaN` for an extension whose true value is representable.

    A degenerate `x_next == x_node` divides by a unit width rather than by zero.
    The caller discards that lane, but the divisor is guarded here so no NaN is
    computed in a branch `jnp.where` would only later drop — which would poison
    the reverse-mode gradient through the live branch.
    """
    tx_head, _, tx_frame = framed_difference(a=x, b=x_node)
    dy_head, _, dy_frame = framed_difference(a=y_next, b=y_node)
    dx_head, _, dx_frame = framed_difference(a=x_next, b=x_node)

    degenerate = x_next == x_node
    dx_head = jnp.where(degenerate, jnp.ones_like(dx_head), dx_head)
    dx_frame = jnp.where(degenerate, jnp.zeros_like(dx_frame), dx_frame)

    tx_shift = binade_exponent(jnp.abs(tx_head))
    dx_shift = binade_exponent(jnp.abs(dx_head))
    dy_shift = binade_exponent(jnp.abs(dy_head))

    # Each factor is now a significand in `[0.5, 1)`, so the product is O(1) and
    # the whole magnitude lives in the exponent sum.
    significand = (
        jnp.ldexp(tx_head, -tx_shift)
        / jnp.ldexp(dx_head, -dx_shift)
        * jnp.ldexp(dy_head, -dy_shift)
    )
    exponent = (tx_frame + tx_shift) - (dx_frame + dx_shift) + (dy_frame + dy_shift)
    return y_node + jnp.ldexp(significand, exponent)


def _current_feasibility_boundary_candidates(
    *,
    feasibility_partition: ResolvedAxisPartition | None,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    continuation_at_savings: Float1D,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    budget_breakpoints: Float1D,
    preferences: Preferences,
    discount_factor: ScalarFloat,
    first_segment: ScalarFloat,
    retain_saving: bool = False,
) -> tuple[_CandidateParts, int]:
    """Offer every savings node at an equality-owned feasibility boundary.

    Feasibility masking separates the Euler path into distinct regions. At a
    boundary owned by the feasible side, the first feasible Euler root can lie
    strictly inside that region, so no interior link reaches the exact threshold.
    Evaluating the finite savings grid at the threshold supplies zero-width Bellman
    candidates there. A strict comparison classifies the same candidates into the
    infeasible interval and masks them normally.

    Returns:
        Tuple of the candidate block and the number of segment identifiers it
        reserves.

    """
    if feasibility_partition is None:
        return _CandidateParts(), 0

    boundaries = feasibility_partition.values
    n_boundaries = boundaries.shape[0]
    n_savings = savings_grid.shape[0]
    boundary_interval = jnp.searchsorted(budget_breakpoints, boundaries, side="right")
    boundary_coh = (
        coh_slopes[boundary_interval] * boundaries + coh_intercepts[boundary_interval]
    )
    consumption = boundary_coh[:, None] - savings_grid[None, :]
    consumption_safe = jnp.where(consumption > 0.0, consumption, 1.0)
    value = (
        preferences.utility(consumption_safe)
        + discount_factor * continuation_at_savings[None, :]
    )
    marginal = coh_slopes[boundary_interval, None] * preferences.marginal_utility(
        consumption_safe
    )
    is_feasibility = feasibility_partition.effect_codes == effect_code("feasibility")
    in_domain = (boundaries >= liquid_grid[0]) & (boundaries <= liquid_grid[-1])
    live = (
        is_feasibility[:, None]
        & in_domain[:, None]
        & (consumption > 0.0)
        & jnp.isfinite(continuation_at_savings)[None, :]
    )

    parts = _CandidateParts(
        endog=(
            jnp.where(
                live, jnp.broadcast_to(boundaries[:, None], live.shape), jnp.nan
            ).reshape(-1),
        ),
        value=(jnp.where(live, value, jnp.nan).reshape(-1),),
        policy=(jnp.where(live, consumption, jnp.nan).reshape(-1),),
        marginal=(jnp.where(live, marginal, jnp.nan).reshape(-1),),
        saving=(
            (jnp.where(live, savings_grid[None, :], jnp.nan).reshape(-1),)
            if retain_saving
            else ()
        ),
        segment=(
            first_segment
            + jnp.arange(n_boundaries * n_savings, dtype=liquid_grid.dtype),
        ),
    )
    return parts, n_boundaries * n_savings


def _boundary_savings_corners(
    *,
    boundary_savings_targets: Float1D | None,
    boundary_next_liquid: Float1D | None,
    lowest_savings: ScalarFloat,
    liquid_grid: Float1D,
    coh_grid: Float1D,
    coh_slope: Float1D,
    next_liquid_grid: Float1D,
    next_value: Float1D,
    preferences: Preferences,
    discount_factor: ScalarFloat,
    first_segment: ScalarFloat,
    retain_saving: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[_CandidateParts, NBEGMChildReads]:
    """Offer fixed-savings branches where a child feasibility boundary binds."""
    reads: NBEGMChildReads = ()
    parts = _CandidateParts()
    if boundary_savings_targets is None or boundary_next_liquid is None:
        return parts, reads

    for offset in range(boundary_savings_targets.shape[0]):
        fixed_savings = boundary_savings_targets[offset]
        if continuation_read is None:
            continuation = _interp_continuation_value(
                query=boundary_next_liquid[offset],
                grid=next_liquid_grid,
                value=next_value,
            )
        else:
            continuation, _unused_marginal, read = continuation_read(
                fixed_savings,
                jnp.isfinite(fixed_savings) & (fixed_savings >= lowest_savings),
            )
            reads = (*reads, read)
        boundary_consumption = coh_grid - fixed_savings
        live = (boundary_consumption > 0.0) & jnp.isfinite(continuation)
        boundary_value = (
            preferences.utility(boundary_consumption) + discount_factor * continuation
        )
        boundary_marginal = coh_slope * preferences.marginal_utility(
            boundary_consumption
        )
        parts = parts + _CandidateParts(
            endog=(jnp.where(live, liquid_grid, jnp.nan),),
            value=(jnp.where(live, boundary_value, jnp.nan),),
            policy=(jnp.where(live, boundary_consumption, jnp.nan),),
            marginal=(jnp.where(live, boundary_marginal, jnp.nan),),
            saving=(
                (jnp.where(live, fixed_savings, jnp.nan),) if retain_saving else ()
            ),
            segment=(jnp.full_like(liquid_grid, first_segment + float(offset)),),
        )
    return parts, reads


def _invert_coh_with_linear_extension(
    *,
    coh_endog: Float1D,
    coh_case_grid: Float1D,
    liquid_grid: Float1D,
    edge_slopes: tuple[ScalarFloat, ScalarFloat] | None = None,
) -> Float1D:
    """Invert the case's monotone coh map, extending linearly past its range.

    `jnp.interp` clips an endogenous coh beyond the sampled range onto the
    boundary grid node, which strands the branch's last live link inside the
    grid span and leaves the boundary query points unbracketed — the envelope
    then falls back to a corner there. Continuing the boundary segments'
    slopes keeps the branch extending past the first/last grid point; the
    per-case interval mask still bounds where its candidates may live.

    A grid that carries both sides of a jump can have edge nodes a few floats apart,
    whose cash-on-hand is equal or too coarsely rounded to give a slope. The caller
    then passes the slopes of the budget at the first and the last node.
    """
    inner = jnp.interp(coh_endog, coh_case_grid, liquid_grid)
    if edge_slopes is not None:
        below, above = (
            jnp.where(
                slope > 0.0,
                liquid_grid[edge]
                + (coh_endog - coh_case_grid[edge])
                / jnp.where(slope > 0.0, slope, 1.0),
                inner,
            )
            for edge, slope in zip((0, -1), edge_slopes, strict=True)
        )
        return jnp.where(
            coh_endog < coh_case_grid[0],
            below,
            jnp.where(coh_endog > coh_case_grid[-1], above, inner),
        )
    # Every difference here is framed rather than formed in the working dtype,
    # for the reason given in `framed_difference`: a raw `a - b` overflows on
    # opposite-signed top-binade operands even though both are finite normals,
    # and one `inf` in a boundary width poisons the whole inversion with NaN
    # — the same defect class as in the envelope query.
    #
    # The two guards are direct float comparisons on the stored nodes: testing a
    # materialized width against zero would need the very difference that can
    # overflow, whereas `a > b` is exact for finite floats and forms nothing.
    below = jnp.where(
        coh_case_grid[1] > coh_case_grid[0],
        _linear_extension(
            x=coh_endog,
            x_node=coh_case_grid[0],
            x_next=coh_case_grid[1],
            y_node=liquid_grid[0],
            y_next=liquid_grid[1],
        ),
        inner,
    )
    above = jnp.where(
        coh_case_grid[-1] > coh_case_grid[-2],
        _linear_extension(
            x=coh_endog,
            x_node=coh_case_grid[-1],
            x_next=coh_case_grid[-2],
            y_node=liquid_grid[-1],
            y_next=liquid_grid[-2],
        ),
        inner,
    )
    return jnp.where(
        coh_endog < coh_case_grid[0],
        below,
        jnp.where(coh_endog > coh_case_grid[-1], above, inner),
    )


def _law_at_savings(
    *, savings: FloatND, savings_grid: Float1D, next_liquid: Float1D
) -> FloatND:
    """Read the declared law of motion at savings off the tabulation's own nodes.

    The law reaches the kernels as its landing points on `savings_grid`, which is
    what the Euler inversion consumes. A corner search evaluates it at savings the
    grid does not carry, so it is read back from that tabulation by interpolation:
    exact for a law affine in savings, and accurate to the savings grid otherwise.
    """
    return jnp.interp(savings, savings_grid, next_liquid)


def _savings_reaching(
    *,
    target: FloatND,
    savings_grid: Float1D,
    next_liquid: Float1D,
    side: Literal["below", "above"],
) -> FloatND:
    """Return the savings level whose landing point is `target`.

    Boundary targeting needs the savings that lands exactly on a jump breakpoint,
    which is the law read backwards. The solver accepts only laws strictly
    increasing in savings, so the tabulation is invertible and interpolating it
    with the roles of the two axes swapped is well posed.
    """
    candidate = jnp.interp(target, next_liquid, savings_grid)
    reached = _law_at_savings(
        savings=candidate, savings_grid=savings_grid, next_liquid=next_liquid
    )
    direction = jnp.asarray(
        -jnp.inf if side == "below" else jnp.inf, dtype=candidate.dtype
    )
    nudged = jnp.nextafter(candidate, direction)
    reached_nudged = _law_at_savings(
        savings=nudged, savings_grid=savings_grid, next_liquid=next_liquid
    )
    use_candidate = _reaches_requested_side(value=reached, target=target, side=side)
    savings = jnp.where(use_candidate, candidate, nudged)
    landed = jnp.where(use_candidate, reached, reached_nudged)
    target_reachable = (target >= next_liquid[0]) & (target <= next_liquid[-1])
    savings_in_domain = (savings >= savings_grid[0]) & (savings <= savings_grid[-1])
    valid = (
        target_reachable
        & savings_in_domain
        & _reaches_requested_side(value=landed, target=target, side=side)
    )
    return jnp.where(valid, savings, jnp.nan)


def _reaches_requested_side(
    *, value: FloatND, target: FloatND, side: Literal["below", "above"]
) -> BoolND:
    """Whether a landing point lies on the requested side of the target."""
    return value <= target if side == "below" else value >= target


def _invert_euler_over_savings(
    *,
    cont_marginal: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
) -> Float1D:
    """Recover the consumption action at every savings node via the Euler equation.

    The expected marginal continuation is already in savings space (it carries the
    gross-return factor `dR/ds`), so each node inverts the regime's marginal utility
    at the discounted expected marginal continuation — `invert_euler` applies the
    degenerate-inversion clamp before calling `inverse_marginal_utility`.
    """
    return jax.vmap(
        functools.partial(
            _invert_euler_at_node,
            discount_factor=discount_factor,
            inverse_marginal_utility=preferences.inverse_marginal_utility,
        )
    )(cont_marginal)


# keyword-only-exempt: library-callback=jax.vmap
def _invert_euler_at_node(
    node_marginal: ScalarFloat,
    *,
    discount_factor: ScalarFloat,
    inverse_marginal_utility: Callable[[FloatND], FloatND],
) -> ScalarFloat:
    """Euler-invert one savings node's expected marginal continuation."""
    return invert_euler(
        expected_marginal_continuation=node_marginal,
        discount_factor=discount_factor,
        inverse_marginal_utility=inverse_marginal_utility,
    )


def _discounted_continuation(
    *, discount_factor: ScalarFloat, cont_value: FloatND
) -> FloatND:
    """Round `discount_factor * cont_value` before it enters a candidate value.

    The barrier separates this product from the subsequent felicity add. For
    identical working-format felicity, discount, and continuation operands,
    these two additive candidate sites therefore use the same multiply-then-add
    rounding rule across cell widths. This does not make upstream utility or
    continuation evaluation width-invariant, and does not cover other NB-EGM
    step variants or establish cross-backend bit identity.
    """
    return jax.lax.optimization_barrier(discount_factor * cont_value)


def _as_pairs(entries: FloatND) -> Float1D:
    """Interleave every entry with itself and flatten: zero-width candidate pairs."""
    return jnp.stack([entries, entries], axis=-1).reshape(-1)


def _stack_flat(*parts: FloatND) -> Float1D:
    """Concatenate candidate families, each flattened, into one column."""
    return jnp.concatenate([part.reshape(-1) for part in parts])


def _ez_flow_power_structure(
    *,
    preferences: Preferences,
    inverse_eis: ScalarFloat,
) -> tuple[ScalarFloat, ScalarFloat]:
    """Log-domain Euler-inversion coefficients for a single-power period flow.

    The Epstein-Zin closed-form Euler inversion needs the flow's marginal as a
    single power of consumption, `q^(-rho) q_c = kappa * c^flow_exponent`. For
    any constant-elasticity flow `q(c) = A c^phi` — the basic good `q = c`, and
    the fixed-service Cobb-Douglas `q = c^phi s^(1-phi)` with `s` the outer
    durable fixed per outer node — read `A = q(1)` and the elasticity
    `phi = q'(1) / A` from the regime's own flow, then
    `log(kappa) = (1-rho) log(A) + log(phi)` and
    `flow_exponent = phi (1-rho) - 1`. The coefficient stays in log form
    throughout: the raw `A^(1-rho)` leaves the dtype's range long before the
    inverted consumption does. Reduces to `(0, -rho)` for the basic flow
    (`A = phi = 1`). A nonpositive `A` or `phi` (excluded by the build probe,
    but runtime parameters can recreate it) reads NaN and poisons the solve.

    Valid only for a flow with a constant consumption elasticity (a single power of
    `c`); a flow whose elasticity varies with `c` (e.g. a nested CES) needs a
    numeric inverse instead.
    """
    one = jnp.asarray(1.0)
    flow_scale = preferences.utility(one)
    flow_power = preferences.marginal_utility(one) / flow_scale
    one_minus_rho = 1.0 - inverse_eis
    log_flow_coefficient = one_minus_rho * jnp.log(flow_scale) + jnp.log(flow_power)
    raw_exponent = flow_power * one_minus_rho - 1.0
    # At `xi = phi (1-rho) - 1 = 0` the Euler equation is constant in
    # consumption and the closed-form inversion `c = x^(1/xi)` is undefined.
    # Both `phi` and `rho` are runtime parameters, so the degenerate
    # combination cannot be rejected at model build; poison the exponent with
    # NaN so the solve's NaN fail-fast surfaces the (regime, period) instead
    # of the inversion computing a finite but meaningless consumption.
    flow_exponent = jnp.where(
        jnp.abs(raw_exponent) < _DEGENERATE_EULER_EXPONENT_TOL,
        jnp.nan,
        raw_exponent,
    )
    return log_flow_coefficient, flow_exponent


@overload
def nbegm_multi_interval_step_savings(
    *,
    cont_value: Float1D,
    cont_marginal: Float1D,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    inverse_eis: ScalarFloat | None = ...,
    arithmetic: ComparisonArithmetic = ...,
    feasibility_partition: ResolvedAxisPartition | None = ...,
    feasible_interval_mask: BoolND | None = ...,
    query_grid: Float1D | None = ...,
    return_owner: Literal[False] = ...,
    retain_query: Literal[False] = ...,
) -> tuple[Float1D, Float1D, Float1D]: ...


@overload
def nbegm_multi_interval_step_savings(
    *,
    cont_value: Float1D,
    cont_marginal: Float1D,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    inverse_eis: ScalarFloat | None = ...,
    arithmetic: ComparisonArithmetic = ...,
    feasibility_partition: ResolvedAxisPartition | None = ...,
    feasible_interval_mask: BoolND | None = ...,
    query_grid: Float1D | None = ...,
    return_owner: Literal[False] = ...,
    retain_query: Literal[True],
) -> _NBEGMQueryStep: ...


@overload
def nbegm_multi_interval_step_savings(
    *,
    cont_value: Float1D,
    cont_marginal: Float1D,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    inverse_eis: ScalarFloat | None = ...,
    arithmetic: ComparisonArithmetic = ...,
    feasibility_partition: ResolvedAxisPartition | None = ...,
    feasible_interval_mask: BoolND | None = ...,
    query_grid: Float1D | None = ...,
    return_owner: Literal[False] = ...,
    retain_query: bool = ...,
) -> tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep: ...


@overload
def nbegm_multi_interval_step_savings(
    *,
    cont_value: Float1D,
    cont_marginal: Float1D,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    inverse_eis: ScalarFloat | None = ...,
    arithmetic: ComparisonArithmetic = ...,
    feasibility_partition: ResolvedAxisPartition | None = ...,
    feasible_interval_mask: BoolND | None = ...,
    query_grid: Float1D | None = ...,
    return_owner: Literal[True],
    retain_query: Literal[True],
) -> _OwnedNBEGMQueryStep: ...


@overload
def nbegm_multi_interval_step_savings(
    *,
    cont_value: Float1D,
    cont_marginal: Float1D,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    inverse_eis: ScalarFloat | None = ...,
    arithmetic: ComparisonArithmetic = ...,
    feasibility_partition: ResolvedAxisPartition | None = ...,
    feasible_interval_mask: BoolND | None = ...,
    query_grid: Float1D | None = ...,
    return_owner: bool,
    retain_query: bool,
) -> tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep | _OwnedNBEGMQueryStep: ...


def nbegm_multi_interval_step_savings(  # noqa: C901, PLR0912, PLR0915 - preserve the original complete Euler and dense-corner candidate bank
    *,
    cont_value: Float1D,
    cont_marginal: Float1D,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    inverse_eis: ScalarFloat | None = None,
    arithmetic: ComparisonArithmetic = "certified",
    feasibility_partition: ResolvedAxisPartition | None = None,
    feasible_interval_mask: BoolND | None = None,
    query_grid: Float1D | None = None,
    return_owner: bool = False,
    retain_query: bool = False,
) -> tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep | _OwnedNBEGMQueryStep:
    """Solve a continuous piecewise-affine regime against savings-space continuation.

    Same EGM geometry as `nbegm_multi_interval_step`, but the continuation is
    supplied as the expected value and expected marginal continuation already
    evaluated at each post-decision savings node — the transition-aware
    continuation reader has integrated the next-period regime transition,
    stochastic shocks, and ride-along co-state transitions and returned both in
    savings space. The expected marginal therefore already carries the
    gross-return factor `dR/ds`, so the Euler inversion reads it directly with no
    explicit return term.

    The Euler inversion, the period value, and the marginal value of liquid all
    read the regime's own utility: the consumption action solving the savings-node
    Euler equation comes from `inverse_marginal_utility` (the regime's analytic
    inverse, or a numeric inversion of `u'` built from the utility), the value adds
    `preferences.utility(consumption)`, and the marginal value of liquid is the
    cash-on-hand slope times `u'(consumption)` by the envelope theorem.

    The hard-borrowing corner (save nothing) lands on the lowest savings node, so
    its continuation value is `cont_value[0]` (the expectation at `savings = 0`).
    The flat-interval (hard-constraint floor) case is not covered here; a regime
    with a ride-along co-state and a floor breakpoint is a later slice.

    Args:
        cont_value: Expected continuation value at each savings node.
        cont_marginal: Expected marginal continuation (savings space) at each
            savings node.
        liquid_grid: Regular liquid-state grid (ascending).
        savings_grid: Post-decision savings grid `s = coh - consumption` (>= 0,
            with `savings_grid[0] == 0` the no-save corner).
        discount_factor: Discount factor.
        preferences: The regime's felicity, its marginal, and its inverse
            marginal, with the ride-along cell's states and the utility params
            already bound — `invert_euler` reads the inverse marginal to recover
            the consumption action.
        coh_slopes: Per-interval cash-on-hand slope in liquid, length N+1.
        coh_intercepts: Per-interval cash-on-hand intercept, length N+1.
        breakpoints: Sorted ascending liquid breakpoints, length N.
        arithmetic: Which arithmetic decides envelope ownership; see
            `envelope_at_query`. `"certified"` delegates to the installed
            exact-affine kernel and orders stored operands by exact affine value,
            right extension, exact slope, and stable stored index; invalid or
            non-finite geometry refuses the query and publishes NaN in all channels.
            `"ordinary"` takes the largest read in the working format, at a
            fraction of the cost, and is adequate where candidate values are
            separated by much more than the format's resolution.

    Returns:
        Tuple of this period's value, marginal value of liquid, and consumption
        policy, each on `liquid_grid`.

    """
    if return_owner and not retain_query:
        raise ValueError("Native NB saving owners require retained query channels.")
    interval_of_grid = jnp.searchsorted(breakpoints, liquid_grid, side="right")
    coh_grid = (
        coh_slopes[interval_of_grid] * liquid_grid + coh_intercepts[interval_of_grid]
    )
    query = liquid_grid if query_grid is None else query_grid
    if query_grid is None:
        coh_query = coh_grid
    else:
        query_interval = jnp.searchsorted(breakpoints, query, side="right")
        coh_query = coh_slopes[query_interval] * query + coh_intercepts[query_interval]

    # The expected marginal is already in savings space (it carries `dR/ds`), so
    # the Euler inversion reads it directly — no explicit gross-return factor.
    # Under Epstein-Zin the continuation pair is `(nu, dnu/ds)` and the inversion,
    # period value, and envelope marginal read the recursive aggregator instead of
    # the additive `u + beta E[V']` form.
    if inverse_eis is not None:
        log_flow_coefficient, flow_exponent = _ez_flow_power_structure(
            preferences=preferences, inverse_eis=inverse_eis
        )
        consumption = ez_consumption_from_euler(
            nu=cont_value,
            dnu_ds=cont_marginal,
            discount_factor=discount_factor,
            inverse_eis=inverse_eis,
            log_flow_coefficient=log_flow_coefficient,
            flow_exponent=flow_exponent,
        )
    else:
        consumption = _invert_euler_over_savings(
            cont_marginal=cont_marginal,
            discount_factor=discount_factor,
            preferences=preferences,
        )
    coh_endog = consumption + savings_grid
    liquid_endog = _invert_coh_with_linear_extension(
        coh_endog=coh_endog, coh_case_grid=coh_grid, liquid_grid=liquid_grid
    )
    endog_interval = jnp.searchsorted(breakpoints, liquid_endog, side="right")
    slope_endog = coh_slopes[endog_interval]
    if inverse_eis is not None:
        value_endog = ez_period_value(
            flow=preferences.utility(consumption),
            nu=cont_value,
            discount_factor=discount_factor,
            inverse_eis=inverse_eis,
        )
        marginal_endog = slope_endog * ez_marginal_of_resource(
            log_flow_marginal=log_flow_coefficient
            + flow_exponent * jnp.log(consumption),
            value=value_endog,
            discount_factor=discount_factor,
            inverse_eis=inverse_eis,
        )
    else:
        value_endog = preferences.utility(consumption) + _discounted_continuation(
            discount_factor=discount_factor, cont_value=cont_value
        )
        marginal_endog = slope_endog * preferences.marginal_utility(consumption)

    # Where the continuation is flat (zero marginal value of liquid), the Euler
    # inversion diverges; drop those interior candidates.
    degenerate = _degenerate_inversion(marginal=cont_marginal, consumption=consumption)
    liquid_endog = jnp.where(degenerate, jnp.nan, liquid_endog)
    interior_segment = segment_ids_from_folds(endog_grid=liquid_endog)
    next_segment = _next_segment_id(segment=interior_segment)

    # Savings-node corner points: for every post-decision node `s_i`, consume
    # `coh - s_i` at each liquid grid point and earn that node's continuation. The
    # family is a dense Bellman floor on the savings grid at every query point, so
    # a continuation kink between Euler roots (a child-value interpolation node,
    # where the inversion has no root) still gets a candidate; the `s = 0` corner
    # is the hard borrowing corner. Each point is its own zero-width self-pair
    # with a distinct segment id (below), so a node feasible at a single liquid
    # point stays bracketable by the link-only envelope at its own abscissa.
    # Each node offers the Euler optimum inside the bracket it opens where that
    # beats the node itself (see `_refine_savings_node_actions`).
    n_points = liquid_grid.shape[0]

    def node_channels(
        *, saving: FloatND, continuation: FloatND
    ) -> tuple[FloatND, FloatND, FloatND, FloatND, BoolND]:
        node_consumption = coh_grid[None, :] - saving
        feasible = node_consumption > 0.0
        consumption_safe = jnp.where(feasible, node_consumption, 1.0)
        if inverse_eis is not None:
            value_safe = ez_period_value(
                flow=preferences.utility(consumption_safe),
                nu=continuation,
                discount_factor=discount_factor,
                inverse_eis=inverse_eis,
            )
            marginal_safe = ez_marginal_of_resource(
                log_flow_marginal=log_flow_coefficient
                + flow_exponent * jnp.log(consumption_safe),
                value=value_safe,
                discount_factor=discount_factor,
                inverse_eis=inverse_eis,
            )
        else:
            value_safe = preferences.utility(
                consumption_safe
            ) + _discounted_continuation(
                discount_factor=discount_factor, cont_value=continuation
            )
            marginal_safe = preferences.marginal_utility(consumption_safe)
        return (
            jnp.where(
                feasible, jnp.broadcast_to(liquid_grid, node_consumption.shape), jnp.nan
            ),
            consumption_safe,
            jnp.where(feasible, value_safe, jnp.nan),
            coh_slopes[interval_of_grid][None, :] * marginal_safe,
            feasible,
        )

    refine = functools.partial(
        _refine_savings_node_actions,
        coh=coh_grid,
        savings_grid=savings_grid,
        cont_value=cont_value,
        cont_marginal=cont_marginal,
        euler_consumption=consumption,
        discount_factor=discount_factor,
        preferences=preferences,
        inverse_eis=inverse_eis,
    )
    node_bank = None
    if query_grid is None:
        # Each point's best node is all the envelope reads of the family there.
        node_index, node_savings, node_continuation = (
            row[None, :]
            for row in _best_savings_node_per_point(
                coh=coh_grid,
                savings_grid=savings_grid,
                cont_value=cont_value,
                cont_marginal=cont_marginal,
                euler_consumption=consumption,
                discount_factor=discount_factor,
                preferences=preferences,
                inverse_eis=inverse_eis,
            )
        )
        if arithmetic == "ordinary" and backend_flushes_subnormals(liquid_grid.dtype):
            # A stored subnormal anywhere in the family refuses every query.
            dense_savings, dense_continuation = (a.T for a in refine())
            *channels, feasible = node_channels(
                saving=dense_savings, continuation=dense_continuation
            )
            node_bank = (
                *channels,
                *(
                    (jnp.where(feasible, dense_savings, jnp.nan),)
                    if retain_query
                    else ()
                ),
            )
    else:
        node_savings, node_continuation = (a.T for a in refine())
        node_index = jnp.broadcast_to(
            jnp.arange(savings_grid.shape[0], dtype=jnp.int32)[:, None],
            node_savings.shape,
        )
    node_endog, node_consumption_safe, node_value, node_marginal, node_feasible = (
        node_channels(saving=node_savings, continuation=node_continuation)
    )
    node_cell = node_index * n_points + jnp.arange(n_points, dtype=jnp.int32)[None, :]
    node_segment = next_segment + node_cell.astype(liquid_grid.dtype)
    n_bank = liquid_endog.shape[0] + 2 * savings_grid.shape[0] * n_points

    if retain_query:
        published = _read_euler_and_node_bank(
            euler=(liquid_endog, consumption, value_endog, marginal_endog),
            euler_segment=interior_segment,
            node=(node_endog, node_consumption_safe, node_value, node_marginal),
            node_segment=node_segment,
            node_cell=node_cell,
            n_bank=n_bank,
            node_bank=node_bank,
            euler_savings=jnp.where(degenerate, jnp.nan, savings_grid),
            node_savings=jnp.where(node_feasible, node_savings, jnp.nan),
            query=query,
            nodes_on_query=query_grid is None,
            arithmetic=arithmetic,
            feasibility_partition=feasibility_partition,
            feasible_interval_mask=feasible_interval_mask,
            return_owner=return_owner,
        )
        value, policy, marginal, saving = published[:4]
        value, marginal, policy = _publish_no_action_carry(
            value=value,
            marginal=marginal,
            policy=policy,
            coh=coh_query,
            lowest_savings=savings_grid[0],
            lowest_feasible_savings=_lowest_feasible_savings(
                savings_grid=savings_grid, continuation=cont_value
            ),
        )
        data = _make_nbegm_query_data(
            value=value,
            marginal=marginal,
            policy=policy,
            savings=saving,
            floor_used=savings_grid[0],
            liquid_grid=query,
            breakpoints=breakpoints,
            corner_continuation=jnp.broadcast_to(cont_value[0], coh_slopes.shape),
        )
        if return_owner:
            if len(published) != len(
                ("value", "policy", "marginal", "savings", "owner")
            ):
                raise TypeError(
                    "Owned NB saving publication lost its original native owner."
                )
            return _OwnedNBEGMQueryStep(
                value,
                marginal,
                policy,
                data,
                published_owner(value=value, stable_index=published[4]),
            )
        return _single_row_nbegm_query_step(
            value=value, marginal=marginal, policy=policy, query_data=data
        )

    value, policy, marginal = _read_euler_and_node_bank(
        euler=(liquid_endog, consumption, value_endog, marginal_endog),
        euler_segment=interior_segment,
        node=(node_endog, node_consumption_safe, node_value, node_marginal),
        node_segment=node_segment,
        node_cell=node_cell,
        n_bank=n_bank,
        node_bank=node_bank,
        query=query,
        nodes_on_query=query_grid is None,
        arithmetic=arithmetic,
        feasibility_partition=feasibility_partition,
        feasible_interval_mask=feasible_interval_mask,
    )
    return _publish_no_action_carry(
        value=value,
        marginal=marginal,
        policy=policy,
        coh=coh_query,
        lowest_savings=savings_grid[0],
        lowest_feasible_savings=_lowest_feasible_savings(
            savings_grid=savings_grid, continuation=cont_value
        ),
    )


def _read_euler_and_node_bank(
    *,
    euler: tuple[Float1D, Float1D, Float1D, Float1D],
    euler_segment: Float1D,
    node: tuple[FloatND, FloatND, FloatND, FloatND],
    node_segment: FloatND,
    node_cell: IntND,
    n_bank: int,
    query: Float1D,
    nodes_on_query: bool,
    arithmetic: ComparisonArithmetic,
    feasibility_partition: ResolvedAxisPartition | None,
    feasible_interval_mask: BoolND | None,
    euler_savings: Float1D | None = None,
    node_savings: FloatND | None = None,
    return_owner: bool = False,
    node_bank: tuple[FloatND, ...] | None = None,
) -> tuple[FloatND | IntND, ...]:
    """Read the envelope of the Euler points and the dense savings-node family.

    The bank is the Euler points followed by every `(node, liquid point)` corner
    as a zero-width pair, channels `(endog, policy, value, marginal)`. Where the
    queries are the liquid grid, each corner column sits on its own query, so the
    Euler links are folded against every query and each corner column only
    against its own (`merge_query_point_columns`), under the one-shot identities.
    Otherwise the whole bank is read at once.

    Where those identities would pass the int32 maximum, each query's candidates
    are named in a bank of the Euler points and one corner column instead: the
    winner at every query is unchanged, so are the channels, and only a published
    owner is then local to its query.
    """
    n_euler = euler[0].shape[0]
    retain = euler_savings is not None
    if not nodes_on_query:
        return (
            functools.partial(
                envelope_at_query,
                candidate_savings=jnp.concatenate(
                    [
                        euler_savings,
                        _as_pairs(cast("FloatND", node_savings).ravel()),
                    ]
                ),
                return_owner=return_owner,
            )
            if retain
            else envelope_at_query
        )(
            endog_grid=jnp.concatenate([euler[0], _as_pairs(node[0].ravel())]),
            policy=jnp.concatenate([euler[1], _as_pairs(node[1].ravel())]),
            value=jnp.concatenate([euler[2], _as_pairs(node[2].ravel())]),
            marginal=jnp.concatenate([euler[3], _as_pairs(node[3].ravel())]),
            segment_id=jnp.concatenate(
                [euler_segment, _as_pairs(node_segment.ravel())]
            ),
            x_query=query,
            arithmetic=arithmetic,
            feasibility_partition=feasibility_partition,
            feasible_interval_mask=feasible_interval_mask,
        )
    if 2 * n_bank < jnp.iinfo(jnp.int32).max:
        first_index = n_euler + 2 * node_cell
    else:
        # Column rows ascend in `node_cell` and a column meets its own query only.
        n_rows = node_cell.shape[0]
        n_bank = n_euler + 2 * n_rows
        first_index = jnp.broadcast_to(
            n_euler + 2 * jnp.arange(n_rows, dtype=jnp.int32)[:, None],
            node_cell.shape,
        )
    empty = empty_envelope_winner(query=query, retain_savings=retain)
    if arithmetic == "ordinary":
        # The Euler segments are `segment_ids_from_folds` runs, which ascend.
        held = fold_ascending_runs(
            held=empty,
            endog_grid=euler[0],
            policy=euler[1],
            value=euler[2],
            marginal=euler[3],
            segment_id=euler_segment,
            stable_index=jnp.concatenate(
                [
                    jnp.arange(n_euler - 1, dtype=jnp.int32),
                    n_bank - 1 + jnp.arange(n_euler, dtype=jnp.int32),
                ]
            ),
            query=query,
            feasibility_partition=feasibility_partition,
            feasible_interval_mask=feasible_interval_mask,
            candidate_savings=euler_savings,
        )
    else:
        held = _fold_euler_blocks(
            held=empty,
            euler=(*euler, euler_segment),
            euler_savings=euler_savings,
            first_self_index=n_bank - 1,
            query=query,
            arithmetic=arithmetic,
            feasibility_partition=feasibility_partition,
            feasible_interval_mask=feasible_interval_mask,
        )
    held = merge_query_point_columns(  # ty: ignore[no-matching-overload]
        held=held,
        endog_grid=node[0],
        policy=node[1],
        value=node[2],
        marginal=node[3],
        segment_id=node_segment,
        first_index=first_index,
        first_self_index=n_bank - 1,
        query=query,
        arithmetic=arithmetic,
        feasibility_partition=feasibility_partition,
        feasible_interval_mask=feasible_interval_mask,
        candidate_savings=node_savings,
        bank=node_bank,
    )
    published = finish_envelope_winner(
        winner=held,
        query=query,
        arithmetic=arithmetic,
        feasibility_partition=feasibility_partition,
        feasible_interval_mask=feasible_interval_mask,
    )
    return published if return_owner or not retain else published[:4]


# Euler points folded per step: one block reads `(n_query, 2 * block + 1)` links.
_EULER_FOLD_BLOCK = 512


def _fold_euler_blocks(
    *,
    held: EnvelopeWinner | _SavingsEnvelopeWinner,
    euler: tuple[Float1D, Float1D, Float1D, Float1D, Float1D],
    euler_savings: Float1D | None,
    first_self_index: int,
    query: Float1D,
    arithmetic: ComparisonArithmetic,
    feasibility_partition: ResolvedAxisPartition | None,
    feasible_interval_mask: BoolND | None,
) -> EnvelopeWinner | _SavingsEnvelopeWinner:
    """Fold the Euler points' links into the standing winner, a block at a time.

    Channels are `(endog, policy, value, marginal, segment)`. Block `k` holds
    points `k * B` through `k * B + B`, so consecutive blocks share one point and
    every consecutive link lies in exactly one block; the shared point's
    self-bracket enters twice under one identity, which a fold leaves unchanged.
    Links carry their one-shot identities (consecutive link `c` is `c`, the
    self-bracket of point `c` is `first_self_index + c`), so the winner does not
    depend on the blocking, and no array pairs every query with every link.
    """
    n_euler = euler[0].shape[0]
    block = max(1, min(_EULER_FOLD_BLOCK, n_euler - 1))
    n_blocks = max(1, -(-(n_euler - 1) // block))
    n_padded = n_blocks * block + 1
    pad = n_padded - n_euler
    columns = tuple(
        jnp.concatenate([c, jnp.full((pad,), jnp.nan, dtype=c.dtype)])
        for c in (*euler, *(() if euler_savings is None else (euler_savings,)))
    )
    last = jnp.iinfo(jnp.int32).max
    point = jnp.arange(n_padded, dtype=jnp.int32)
    link_identity = jnp.where(point < n_euler - 1, point, last)
    self_identity = jnp.where(point < n_euler, first_self_index + point, last)

    # keyword-only-exempt: library-callback=jax.lax.scan
    def step(
        standing: EnvelopeWinner | _SavingsEnvelopeWinner, start: IntND
    ) -> tuple[EnvelopeWinner | _SavingsEnvelopeWinner, None]:
        rows = [jax.lax.dynamic_slice(c, (start,), (block + 1,)) for c in columns]
        identity = jnp.concatenate(
            [
                jax.lax.dynamic_slice(link_identity, (start,), (block,)),
                jax.lax.dynamic_slice(self_identity, (start,), (block + 1,)),
            ]
        )
        return merge_envelope_winner(  # ty: ignore[no-matching-overload]
            held=standing,
            endog_grid=rows[0],
            policy=rows[1],
            value=rows[2],
            marginal=rows[3],
            segment_id=rows[4],
            stable_index=identity,
            query=query,
            arithmetic=arithmetic,
            feasibility_partition=feasibility_partition,
            feasible_interval_mask=feasible_interval_mask,
            candidate_savings=None if euler_savings is None else rows[5],
        ), None

    folded, _ = jax.lax.scan(step, held, jnp.arange(n_blocks, dtype=jnp.int32) * block)
    return folded


def _interval_corner_candidates(
    *,
    corner_coh_grid: Float1D,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    lower: ScalarFloat,
    upper: ScalarFloat,
    flat: BoolND,
    value_at_lower_bound: ScalarFloat,
    interval_value: Float1D,
    coh_slope: ScalarFloat,
    coh_intercept: ScalarFloat,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    base: ScalarFloat,
    next_segment: ScalarFloat,
    retain_query: bool = False,
) -> tuple[Float1D, ...]:
    """Build one interval lower- and upper-savings corner candidates.

    `corner_coh_grid` is the true per-grid-point cash-on-hand. Each corner
    subtracts its represented savings node, so every published corner corresponds to
    a real feasible action even where a recovered affine budget extrapolates below
    zero around a partially binding kink.

    Both corners span the interval's liquid range and are each duplicated into an
    interleaved self-segment pair, so a corner in an interval that holds a single liquid
    grid point stays visible to the link-only envelope: the zero-width pair `(p, p)` is
    a segment the envelope brackets exactly at `q == p`. Distinct segment ids keep the
    two corners from cross-linking.

    Returns the flattened `(endog, value, policy, marginal, segment)` columns of the
    lower-savings corner followed by those of the upper-savings corner.
    """
    in_interval = (liquid_grid >= lower) & (liquid_grid < upper)

    # Lower-savings corner (`s = savings_grid[0]`). A flat budget uses the dense
    # Bellman maximum across savings because its Euler inversion is degenerate. A sloped
    # budget consumes cash-on-hand net of the first declared savings node and reads the
    # continuation value at that same node.
    floor_consumption = coh_intercept - savings_grid
    floor_feasible = floor_consumption > 0.0
    floor_node_value = jnp.where(
        floor_feasible,
        preferences.utility(jnp.where(floor_feasible, floor_consumption, 1.0))
        + discount_factor * interval_value,
        -jnp.inf,
    )
    best_floor = jnp.argmax(floor_node_value)
    # `argmax` returns node 0 when every node is infeasible, so the `-jnp.inf`
    # sentinel would be published on a finite abscissa across the whole
    # interval and the envelope's own interpolation would turn it into NaN.
    # A floor with no affordable savings node has no corner at all.
    floor_affordable = jnp.any(floor_feasible)
    # Subtract the declared lower savings node before checking affordability. This
    # prevents an implicit `s = 0` action outside the represented savings grid.
    lower_consumption = corner_coh_grid - savings_grid[0]
    lower_feasible = affords_an_action(lower_consumption)
    lower_consumption_safe = jnp.where(lower_feasible, lower_consumption, 1.0)
    lower_corner = mask_dead_candidates(
        endog_grid=liquid_grid,
        value=jnp.where(
            flat,
            floor_node_value[best_floor],
            preferences.utility(lower_consumption_safe)
            + discount_factor * value_at_lower_bound,
        ),
        policy=jnp.where(flat, floor_consumption[best_floor], lower_consumption),
        marginal=coh_slope * preferences.marginal_utility(lower_consumption_safe),
        valid=in_interval & jnp.where(flat, floor_affordable, lower_feasible),
    )

    # Upper-savings corner (`s = savings_grid[-1]`). With a finite savings grid the
    # finite-domain Bellman optimum at high cash-on-hand can be to save the grid maximum
    # rather than at an interior Euler point, above where the recovered endogenous grid
    # reaches. Feasible only where residual consumption is positive; redundant on a flat
    # interval, whose dense floor search already spans the whole savings grid.
    smax_consumption = corner_coh_grid - savings_grid[-1]
    smax_feasible = (smax_consumption > 0.0) & (~flat) & in_interval
    smax_consumption_safe = jnp.where(smax_feasible, smax_consumption, 1.0)
    smax = mask_dead_candidates(
        endog_grid=liquid_grid,
        value=preferences.utility(smax_consumption_safe)
        + discount_factor * interval_value[-1],
        policy=smax_consumption,
        marginal=coh_slope * preferences.marginal_utility(smax_consumption_safe),
        valid=smax_feasible,
    )

    lower_pair = tuple(jnp.repeat(channel, 2) for channel in lower_corner)
    smax_pair = tuple(jnp.repeat(channel, 2) for channel in smax)
    lower_segment = jnp.repeat(jnp.full_like(liquid_grid, base + next_segment), 2)
    smax_segment = jnp.repeat(jnp.full_like(liquid_grid, base + next_segment + 1.0), 2)
    if retain_query:
        lower_saving = jnp.where(flat, savings_grid[best_floor], savings_grid[0])
        lower_savings = jnp.where(
            in_interval & jnp.where(flat, floor_affordable, lower_feasible),
            lower_saving,
            jnp.nan,
        )
        upper_savings = jnp.where(smax_feasible, savings_grid[-1], jnp.nan)
        return (
            *lower_pair,
            lower_segment,
            *smax_pair,
            smax_segment,
            _as_pairs(lower_savings),
            _as_pairs(upper_savings),
        )
    return (*lower_pair, lower_segment, *smax_pair, smax_segment)


@overload
def nbegm_per_interval_continuation_step_savings(
    *,
    cont_value: FloatND | None,
    cont_marginal: FloatND | None,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    coh_grid: Float1D | None = ...,
    envelope_segment_width: int = ...,
    extra_savings: FloatND | None = ...,
    extra_cont_value: FloatND | None = ...,
    arithmetic: ComparisonArithmetic = ...,
    feasibility_partition: ResolvedAxisPartition | None = ...,
    feasible_interval_mask: BoolND | None = ...,
    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,
    interval_width: int = ...,
    interval_indices: Int1D | None = ...,
    query_status_slots: Literal[0] = ...,
    collect_continuation_read_counts: Literal[False] = False,
    return_owner: Literal[False] = ...,
    retain_query: Literal[False] = ...,
) -> tuple[Float1D, Float1D, Float1D]: ...


@overload
def nbegm_per_interval_continuation_step_savings(
    *,
    cont_value: FloatND | None,
    cont_marginal: FloatND | None,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    coh_grid: Float1D | None = ...,
    envelope_segment_width: int = ...,
    extra_savings: FloatND | None = ...,
    extra_cont_value: FloatND | None = ...,
    arithmetic: ComparisonArithmetic = ...,
    feasibility_partition: ResolvedAxisPartition | None = ...,
    feasible_interval_mask: BoolND | None = ...,
    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,
    interval_width: int = ...,
    interval_indices: Int1D | None = ...,
    query_status_slots: Literal[0] = ...,
    collect_continuation_read_counts: Literal[False] = False,
    return_owner: Literal[True],
    retain_query: Literal[False] = ...,
) -> tuple[Float1D, Float1D, Float1D, Int1D]: ...


@overload
def nbegm_per_interval_continuation_step_savings(
    *,
    cont_value: FloatND | None,
    cont_marginal: FloatND | None,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    coh_grid: Float1D | None = ...,
    envelope_segment_width: int = ...,
    extra_savings: FloatND | None = ...,
    extra_cont_value: FloatND | None = ...,
    arithmetic: ComparisonArithmetic = ...,
    feasibility_partition: ResolvedAxisPartition | None = ...,
    feasible_interval_mask: BoolND | None = ...,
    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,
    interval_width: int = ...,
    interval_indices: Int1D | None = ...,
    query_status_slots: Literal[0] = ...,
    collect_continuation_read_counts: Literal[False] = False,
    return_owner: bool,
    retain_query: Literal[False] = ...,
) -> tuple[Float1D, Float1D, Float1D] | tuple[Float1D, Float1D, Float1D, Int1D]: ...


@overload
def nbegm_per_interval_continuation_step_savings(
    *,
    cont_value: FloatND | None,
    cont_marginal: FloatND | None,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    coh_grid: Float1D | None = ...,
    envelope_segment_width: int = ...,
    extra_savings: FloatND | None = ...,
    extra_cont_value: FloatND | None = ...,
    arithmetic: ComparisonArithmetic = ...,
    feasibility_partition: ResolvedAxisPartition | None = ...,
    feasible_interval_mask: BoolND | None = ...,
    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,
    interval_width: int = ...,
    interval_indices: Int1D | None = ...,
    query_status_slots: Literal[0] = ...,
    collect_continuation_read_counts: Literal[False] = False,
    return_owner: Literal[False] = ...,
    retain_query: Literal[True],
) -> _NBEGMQueryStep: ...


@overload
def nbegm_per_interval_continuation_step_savings(
    *,
    cont_value: FloatND | None,
    cont_marginal: FloatND | None,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    coh_grid: Float1D | None = ...,
    envelope_segment_width: int = ...,
    extra_savings: FloatND | None = ...,
    extra_cont_value: FloatND | None = ...,
    arithmetic: ComparisonArithmetic = ...,
    feasibility_partition: ResolvedAxisPartition | None = ...,
    feasible_interval_mask: BoolND | None = ...,
    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,
    interval_width: int = ...,
    interval_indices: Int1D | None = ...,
    query_status_slots: Literal[0] = ...,
    collect_continuation_read_counts: Literal[False] = False,
    return_owner: Literal[True],
    retain_query: Literal[True],
) -> _OwnedNBEGMQueryStep: ...


@overload
def nbegm_per_interval_continuation_step_savings(
    *,
    cont_value: FloatND | None,
    cont_marginal: FloatND | None,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    coh_grid: Float1D | None = ...,
    envelope_segment_width: int = ...,
    extra_savings: FloatND | None = ...,
    extra_cont_value: FloatND | None = ...,
    arithmetic: ComparisonArithmetic = ...,
    feasibility_partition: ResolvedAxisPartition | None = ...,
    feasible_interval_mask: BoolND | None = ...,
    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,
    interval_width: int = ...,
    interval_indices: Int1D | None = ...,
    query_status_slots: int = ...,
    collect_continuation_read_counts: bool = False,
    return_owner: Literal[False] = ...,
    retain_query: bool = ...,
) -> _NBEGMUnownedIntervalResult: ...


@overload
def nbegm_per_interval_continuation_step_savings(
    *,
    cont_value: FloatND | None,
    cont_marginal: FloatND | None,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    coh_grid: Float1D | None = ...,
    envelope_segment_width: int = ...,
    extra_savings: FloatND | None = ...,
    extra_cont_value: FloatND | None = ...,
    arithmetic: ComparisonArithmetic = ...,
    feasibility_partition: ResolvedAxisPartition | None = ...,
    feasible_interval_mask: BoolND | None = ...,
    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = ...,
    interval_width: int = ...,
    interval_indices: Int1D | None = ...,
    query_status_slots: int = ...,
    collect_continuation_read_counts: bool = False,
    return_owner: bool = ...,
    retain_query: bool = ...,
) -> _NBEGMIntervalResult: ...


def nbegm_per_interval_continuation_step_savings(
    *,
    cont_value: FloatND | None,
    cont_marginal: FloatND | None,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    coh_grid: Float1D | None = None,
    envelope_segment_width: int = 0,
    extra_savings: FloatND | None = None,
    extra_cont_value: FloatND | None = None,
    arithmetic: ComparisonArithmetic = "certified",
    feasibility_partition: ResolvedAxisPartition | None = None,
    feasible_interval_mask: BoolND | None = None,
    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows] | None = None,
    interval_width: int = 0,
    interval_indices: Int1D | None = None,
    query_status_slots: int = 0,
    collect_continuation_read_counts: bool = False,
    return_owner: bool = False,
    retain_query: bool = False,
) -> _NBEGMIntervalResult:
    """Solve a budget whose continuation differs per liquid interval.

    When the next-period state law carries a current-asset boundary — a transfer,
    eligibility scale, or tax-rate term that is piecewise-constant in the current
    liquid state through the declared cliffs — the expected continuation is itself
    piecewise-constant-shifted across intervals: within interval `k` the boundary
    term is the constant the cliff partition fixes, so `next_liquid(savings)` and
    hence the continuation `E[V'(next_liquid)]` take interval `k`'s form. The caller
    therefore supplies one continuation row per interval (the boundary term bound to
    that interval's value), and each interval is solved as its own case: the EGM
    inverts interval `k`'s continuous `coh(liquid)` against interval `k`'s
    continuation, masks to `[breakpoint_{k-1}, breakpoint_k)`, and adds its
    hard-borrowing corner. The cases plus corners merge by the branch-aware upper
    envelope.

    Args:
        cont_value: Expected continuation value per interval and savings node,
            shaped `(n_intervals, n_savings)` on the one-shot route. Pass `None`
            when `interval_block_reader` supplies the rows lazily.
        cont_marginal: Expected marginal continuation (savings space) per interval
            and savings node, shaped `(n_intervals, n_savings)` on the one-shot
            route. Pass `None` with a block reader.
        liquid_grid: Regular liquid-state grid (ascending).
        savings_grid: Post-decision savings grid `s = coh - consumption` (>= 0,
            with `savings_grid[0] == 0` the no-save corner).
        discount_factor: Discount factor.
        preferences: The regime's felicity, its marginal, and its inverse
            marginal, with the ride-along cell's states and the utility params
            already bound — `invert_euler` reads the inverse marginal to recover
            the consumption action.
        coh_slopes: Per-interval cash-on-hand slope in liquid, length N+1.
        coh_intercepts: Per-interval cash-on-hand intercept, length N+1.
        breakpoints: Sorted ascending liquid breakpoints, length N.
        coh_grid: True cash-on-hand at each liquid grid point, length equal to
            `liquid_grid`. The corners consume this instead of the recovered affine
            budget, so a corner stays a real feasible action where an undeclared kink
            (a consumption floor binding only in part of an interval) makes the affine
            cash-on-hand extrapolate below zero. When `None`, the corners fall back to
            the per-interval affine budget — exact whenever the budget is smooth across
            the whole interval.
        envelope_segment_width: Streams the merged upper envelope over
            candidate-segment blocks of this size instead of materialising the full
            `(n_query, n_segment)` bracket matrix; `0` keeps the one-shot dense
            envelope. The result is identical either way — the knob trades peak
            memory against a sequential scan.
        interval_block_reader: Optional callback receiving one fixed-width vector
            of global interval indices and returning value/marginal continuation
            rows, plus optional save-to-cliff targets. Each returned block is solved
            and folded before the callback is invoked for the next block.
        interval_width: Static width of that read-and-fold stream. It must be
            positive with `interval_block_reader`; `0` selects the full-array
            one-shot route. Padding lanes are dead and cannot seed a winner.
        interval_indices: The program's declared global interval coordinates.
            Omission uses the canonical increasing IDs for a direct step call.
        arithmetic: Which arithmetic decides envelope ownership; see
            `envelope_at_query`. `"certified"` delegates to the installed
            exact-affine kernel and orders stored operands by exact affine value,
            right extension, exact slope, and stable stored index; invalid or
            non-finite geometry refuses the query and publishes NaN in all channels.
            `"ordinary"` takes the largest read in the working format, at a
            fraction of the cost, and is adequate where candidate values are
            separated by much more than the format's resolution.
        return_owner: Also publish, per liquid node, the global stored-link
            identity of the candidate the three channels were read from —
            `NO_OWNER` where no finite value is published. The one-shot and
            streamed routes name candidates in the same layout, so their owners
            are comparable exactly; a test of a partition knob asserts them
            equal and keeps a tolerance for the levels alone.

    Returns:
        Tuple of this period's value, marginal value of liquid, and consumption
        policy, each on `liquid_grid`, followed by the owner when `return_owner`
        is set.

    """
    n_intervals = coh_slopes.shape[0]
    interval_stride = 4 * (savings_grid.shape[0] + liquid_grid.shape[0])

    # Each interval's lower/upper liquid bound, with the open ends at the extremes.
    edge = jnp.array([jnp.inf], dtype=breakpoints.dtype)
    lowers = jnp.concatenate([-edge, breakpoints])
    uppers = jnp.concatenate([breakpoints, edge])

    solve_interval = _IntervalCaseSolver(
        interval_stride=interval_stride,
        liquid_grid=liquid_grid,
        savings_grid=savings_grid,
        discount_factor=discount_factor,
        preferences=preferences,
        coh_grid=coh_grid,
        retain_query=retain_query,
    )

    if interval_block_reader is not None:
        streamed, lowest_feasible_savings = _streamed_interval_continuation_envelope(
            solve_interval=solve_interval,
            interval_block_reader=interval_block_reader,
            interval_width=interval_width,
            interval_indices=interval_indices,
            n_intervals=n_intervals,
            interval_stride=interval_stride,
            liquid_grid=liquid_grid,
            savings_grid=savings_grid,
            discount_factor=discount_factor,
            preferences=preferences,
            coh_slopes=coh_slopes,
            coh_intercepts=coh_intercepts,
            breakpoints=breakpoints,
            lowers=lowers,
            uppers=uppers,
            coh_grid=coh_grid,
            extra_savings=extra_savings,
            extra_cont_value=extra_cont_value,
            arithmetic=arithmetic,
            feasibility_partition=feasibility_partition,
            feasible_interval_mask=feasible_interval_mask,
            retain_query=retain_query,
            query_status_slots=query_status_slots,
            collect_continuation_read_counts=collect_continuation_read_counts,
        )
        summary = streamed if isinstance(streamed, BoundedResult) else None
        channels = streamed.output if isinstance(streamed, BoundedResult) else streamed
        if len(channels) != (7 if retain_query else 4):
            msg = "The interval stream returned channels of the other query layout."
            raise TypeError(msg)
        if len(channels) == 7:  # noqa: PLR2004
            value, marginal, policy, saving, owner, corner_value, corner_kind = channels
            return _with_nbegm_interval_summary(
                summary=summary,
                output=_publish_interval_step(
                    published=(value, marginal, policy, owner),
                    liquid_grid=liquid_grid,
                    savings_grid=savings_grid,
                    coh_slopes=coh_slopes,
                    coh_intercepts=coh_intercepts,
                    breakpoints=breakpoints,
                    coh_grid=coh_grid,
                    lowest_feasible_savings=lowest_feasible_savings,
                    return_owner=return_owner,
                    retained_savings=saving,
                    corner_continuation=corner_value,
                    corner_kind=corner_kind,
                ),
            )
        return _with_nbegm_interval_summary(
            summary=summary,
            output=_publish_interval_step(
                published=channels,
                liquid_grid=liquid_grid,
                savings_grid=savings_grid,
                coh_slopes=coh_slopes,
                coh_intercepts=coh_intercepts,
                breakpoints=breakpoints,
                coh_grid=coh_grid,
                lowest_feasible_savings=lowest_feasible_savings,
                return_owner=return_owner,
            ),
        )

    if cont_value is None or cont_marginal is None:
        raise ValueError(
            "cont_value and cont_marginal are required for a one-shot interval solve."
        )
    lowest_feasible_savings = _lowest_feasible_savings(
        savings_grid=savings_grid, continuation=cont_value
    )

    # Solve the intervals with `lax.map` at a batch width of `_CHUNK_SIZE`: it
    # vectorizes that many intervals into one `vmap` and runs the batches
    # sequentially, so at most one batch's intermediates materialize at once —
    # bounding peak memory — while the sequential depth is
    # `ceil(n_intervals / _CHUNK_SIZE)` rather than `n_intervals`. The body traces
    # once per batch shape, keeping the HLO small.
    #
    # `n_intervals` need not divide `_CHUNK_SIZE`; `lax.map` handles the remainder
    # itself, so no interval input is padded and no lane is a placeholder. Each item
    # carries its own global interval index, so an interval's segment block is
    # `interval_index * interval_stride` whichever batch it lands in.
    #
    # `n_padded` shapes no array. It survives only to reserve segment-id space, so
    # the point-candidate blocks below start above every interval block that a run
    # at this chunk size could have used.
    n_chunks = -(-n_intervals // _CHUNK_SIZE)
    n_padded = n_chunks * _CHUNK_SIZE

    interval_indices = jnp.arange(n_intervals, dtype=jnp.int32)
    solve_packed = functools.partial(
        _solve_packed_interval, solve_interval=solve_interval
    )

    solved = jax.lax.map(
        solve_packed,
        (
            interval_indices,
            cont_value,
            cont_marginal,
            coh_slopes,
            coh_intercepts,
            lowers,
            uppers,
        ),
        batch_size=_CHUNK_SIZE,
    )
    (
        int_endog,
        int_value,
        int_policy,
        int_marginal,
        int_segment,
        s0_endog,
        s0_value,
        s0_policy,
        s0_marginal,
        s0_segment,
        smax_endog,
        smax_value,
        smax_policy,
        smax_marginal,
        smax_segment,
    ) = solved[:15] if retain_query else solved

    node_segment_base, cliff_segment_base = _point_candidate_segment_bases(
        interval_block_end=n_padded * interval_stride,
        n_liquid=liquid_grid.shape[0],
        n_nodes=savings_grid.shape[-1],
    )

    node_parts = _savings_node_point_candidates(
        liquid_grid=liquid_grid,
        savings_grid=savings_grid,
        cont_value=cont_value,
        cont_marginal=cont_marginal,
        discount_factor=discount_factor,
        preferences=preferences,
        coh_slopes=coh_slopes,
        coh_intercepts=coh_intercepts,
        breakpoints=breakpoints,
        coh_grid=coh_grid,
        segment_base=float(node_segment_base),
        retain_query=retain_query,
    )
    node_endog, node_value, node_policy, node_marginal, node_segment = node_parts[:5]

    # Save-to-cliff point candidates: interval-dependent one-sided savings
    # targets with the continuation's exact one-sided values, offered at every
    # liquid grid point next to the dense savings-node floor.
    if extra_savings is not None and extra_cont_value is not None:
        cliff_parts = _savings_node_point_candidates(
            liquid_grid=liquid_grid,
            savings_grid=extra_savings,
            cont_value=extra_cont_value,
            cont_marginal=None,
            discount_factor=discount_factor,
            preferences=preferences,
            coh_slopes=coh_slopes,
            coh_intercepts=coh_intercepts,
            breakpoints=breakpoints,
            coh_grid=coh_grid,
            segment_base=float(cliff_segment_base),
            retain_query=retain_query,
        )
    else:
        cliff_parts = (jnp.empty(0),) * 5

    if retain_query:
        candidate_savings = _stack_flat(
            solved[15],
            solved[16],
            solved[17],
            node_parts[5],
            cliff_parts[5]
            if extra_savings is not None and extra_cont_value is not None
            else jnp.empty(0),
        )
        value, policy, marginal, saving, owner = envelope_at_query(
            endog_grid=_stack_flat(
                int_endog, s0_endog, smax_endog, node_endog, cliff_parts[0]
            ),
            policy=_stack_flat(
                int_policy, s0_policy, smax_policy, node_policy, cliff_parts[2]
            ),
            value=_stack_flat(
                int_value, s0_value, smax_value, node_value, cliff_parts[1]
            ),
            marginal=_stack_flat(
                int_marginal,
                s0_marginal,
                smax_marginal,
                node_marginal,
                cliff_parts[3],
            ),
            segment_id=_stack_flat(
                int_segment, s0_segment, smax_segment, node_segment, cliff_parts[4]
            ),
            x_query=liquid_grid,
            segment_block_size=envelope_segment_width,
            arithmetic=arithmetic,
            feasibility_partition=feasibility_partition,
            feasible_interval_mask=feasible_interval_mask,
            return_owner=True,
            candidate_savings=candidate_savings,
        )
        return _publish_interval_step(
            published=(value, marginal, policy, owner),
            liquid_grid=liquid_grid,
            savings_grid=savings_grid,
            coh_slopes=coh_slopes,
            coh_intercepts=coh_intercepts,
            breakpoints=breakpoints,
            coh_grid=coh_grid,
            lowest_feasible_savings=lowest_feasible_savings,
            return_owner=return_owner,
            retained_savings=saving,
            corner_continuation=cont_value[:, 0],
        )

    value, policy, marginal, owner = envelope_at_query(
        endog_grid=_stack_flat(
            int_endog, s0_endog, smax_endog, node_endog, cliff_parts[0]
        ),
        policy=_stack_flat(
            int_policy, s0_policy, smax_policy, node_policy, cliff_parts[2]
        ),
        value=_stack_flat(int_value, s0_value, smax_value, node_value, cliff_parts[1]),
        marginal=_stack_flat(
            int_marginal, s0_marginal, smax_marginal, node_marginal, cliff_parts[3]
        ),
        segment_id=_stack_flat(
            int_segment, s0_segment, smax_segment, node_segment, cliff_parts[4]
        ),
        x_query=liquid_grid,
        segment_block_size=envelope_segment_width,
        arithmetic=arithmetic,
        feasibility_partition=feasibility_partition,
        feasible_interval_mask=feasible_interval_mask,
        return_owner=True,
    )
    return _publish_interval_step(
        published=(value, marginal, policy, owner),
        liquid_grid=liquid_grid,
        savings_grid=savings_grid,
        coh_slopes=coh_slopes,
        coh_intercepts=coh_intercepts,
        breakpoints=breakpoints,
        coh_grid=coh_grid,
        lowest_feasible_savings=lowest_feasible_savings,
        return_owner=return_owner,
    )


def _publish_interval_step(
    *,
    published: tuple[Float1D, Float1D, Float1D, Int1D],
    liquid_grid: Float1D,
    savings_grid: Float1D,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    coh_grid: Float1D | None,
    lowest_feasible_savings: Float1D,
    return_owner: bool,
    retained_savings: Float1D | None = None,
    corner_continuation: Float1D | None = None,
    corner_kind: Int1D | None = None,
) -> (
    tuple[Float1D, Float1D, Float1D]
    | tuple[Float1D, Float1D, Float1D, Int1D]
    | _NBEGMQueryStep
    | _OwnedNBEGMQueryStep
):
    """Apply the no-action carry to a per-interval step and name its owners.

    The budget is the true cash-on-hand where supplied and otherwise each node's
    own interval's affine budget. `lowest_feasible_savings` has one entry per
    interval. A node publishing the carry has no finite value,
    so its owner is `NO_OWNER`.
    """
    interval_of_grid = jnp.searchsorted(breakpoints, liquid_grid, side="right")
    if coh_grid is None:
        coh_grid = (
            coh_slopes[interval_of_grid] * liquid_grid
            + coh_intercepts[interval_of_grid]
        )
    value, marginal, policy, owner = published
    value, marginal, policy = _publish_no_action_carry(
        value=value,
        marginal=marginal,
        policy=policy,
        coh=coh_grid,
        lowest_savings=savings_grid[0],
        lowest_feasible_savings=lowest_feasible_savings[interval_of_grid],
    )
    if retained_savings is not None:
        if corner_continuation is None:
            raise TypeError(
                "Retained query rows require their held floor continuation."
            )
        data = _make_nbegm_query_data(
            value=value,
            marginal=marginal,
            policy=policy,
            savings=retained_savings,
            floor_used=savings_grid[0],
            liquid_grid=liquid_grid,
            breakpoints=breakpoints,
            corner_continuation=corner_continuation,
            corner_kind=corner_kind,
        )
        if return_owner:
            return _OwnedNBEGMQueryStep(
                value,
                marginal,
                policy,
                data,
                published_owner(value=value, stable_index=owner),
            )
        return _single_row_nbegm_query_step(
            value=value,
            marginal=marginal,
            policy=policy,
            query_data=data,
        )
    if not return_owner:
        return value, marginal, policy
    return (
        value,
        marginal,
        policy,
        published_owner(value=value, stable_index=owner),
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class _IntervalCaseSolver:
    """Solve one interval EGM case and its savings-boundary corners.

    Returns the interior candidate (endog grid, value, policy, marginal,
    segment id) followed by the lower- and upper-savings corner candidates.
    The segment ids are offset by `interval_index * interval_stride` so the
    per-interval folds stay disjoint when the cases merge under one envelope.
    """

    interval_stride: int
    """Segment-id space reserved per interval."""

    liquid_grid: Float1D
    """Regular liquid-state grid (ascending)."""

    savings_grid: Float1D
    """Post-decision savings grid."""

    discount_factor: ScalarFloat
    """Discount factor."""

    preferences: Preferences
    """The regime's felicity, marginal, and inverse marginal, cell bound."""

    coh_grid: Float1D | None
    """True cash-on-hand at each liquid grid point, or `None` for the affine
    per-interval budget."""

    retain_query: bool = field(
        default=False, metadata={"fingerprint_omit_if_default": True}
    )
    """Retain original saving beside the fifteen ordinary candidate columns."""

    def __call__(
        self,
        *,
        interval_index: ScalarInt,
        interval_value: Float1D,
        interval_marginal: Float1D,
        coh_slope: ScalarFloat,
        coh_intercept: ScalarFloat,
        lower: ScalarFloat,
        upper: ScalarFloat,
    ) -> tuple[Float1D, ...]:
        liquid_grid = self.liquid_grid
        savings_grid = self.savings_grid
        discount_factor = self.discount_factor
        preferences = self.preferences
        base = interval_index.astype(jnp.result_type(float)) * self.interval_stride
        consumption = _invert_euler_over_savings(
            cont_marginal=interval_marginal,
            discount_factor=discount_factor,
            preferences=preferences,
        )
        coh_endog = consumption + savings_grid
        interp_value = (
            preferences.utility(consumption) + discount_factor * interval_value
        )
        value_at_lower_bound = interval_value[0]
        degenerate = _degenerate_inversion(
            marginal=interval_marginal, consumption=consumption
        )

        coh_case_grid = coh_slope * liquid_grid + coh_intercept
        coh_scale = jnp.maximum(1.0, jnp.max(jnp.abs(coh_case_grid)))
        flat = (
            jnp.max(coh_case_grid) - jnp.min(coh_case_grid)
        ) <= _FLAT_SPAN_REL_TOL * coh_scale

        # A flat interval's `coh_case_grid` is constant, and `jnp.interp` needs a
        # strictly increasing `xp`; guard the recovered liquid to a finite in-interval
        # value there so no NaN endog leaks into the envelope (interior killed below).
        liquid_endog = jnp.where(
            flat,
            jnp.full_like(coh_endog, lower),
            _invert_coh_with_linear_extension(
                coh_endog=coh_endog,
                coh_case_grid=coh_case_grid,
                liquid_grid=liquid_grid,
                edge_slopes=(coh_slope, coh_slope),
            ),
        )
        marginal_endog = coh_slope * preferences.marginal_utility(consumption)
        in_case = (
            (liquid_endog >= lower) & (liquid_endog < upper) & (~degenerate) & (~flat)
        )
        interior = mask_dead_candidates(
            endog_grid=liquid_endog,
            value=interp_value,
            policy=consumption,
            marginal=marginal_endog,
            valid=in_case,
        )
        segment = segment_ids_from_folds(endog_grid=interior[0])
        next_segment = _next_segment_id(segment=segment)

        # Corners use true cash-on-hand when supplied, so lower- and upper-savings
        # actions remain feasible where the affine interval budget extrapolates
        # below zero.
        corner_coh_grid = coh_case_grid if self.coh_grid is None else self.coh_grid
        corners = _interval_corner_candidates(
            corner_coh_grid=corner_coh_grid,
            liquid_grid=liquid_grid,
            savings_grid=savings_grid,
            lower=lower,
            upper=upper,
            flat=flat,
            value_at_lower_bound=value_at_lower_bound,
            interval_value=interval_value,
            coh_slope=coh_slope,
            coh_intercept=coh_intercept,
            discount_factor=discount_factor,
            preferences=preferences,
            base=base,
            next_segment=next_segment,
            retain_query=self.retain_query,
        )
        if self.retain_query:
            return (
                interior[0],
                interior[1],
                interior[2],
                interior[3],
                segment + base,
                *corners[:10],
                jnp.where(in_case, savings_grid, jnp.nan),
                corners[10],
                corners[11],
            )
        return (
            interior[0],
            interior[1],
            interior[2],
            interior[3],
            segment + base,
            *corners,
        )


# keyword-only-exempt: library-callback=jax.lax.map
def _solve_packed_interval(
    packed: tuple[IntND | FloatND, ...],
    *,
    solve_interval: Callable[..., tuple[Float1D, ...]],
) -> tuple[FloatND, ...]:
    """Solve the one interval carried by a mapped item."""
    return solve_interval(
        interval_index=packed[0],
        interval_value=packed[1],
        interval_marginal=packed[2],
        coh_slope=packed[3],
        coh_intercept=packed[4],
        lower=packed[5],
        upper=packed[6],
    )


# A block reader returns continuation value and marginal, and optionally the
# block's save-to-cliff savings as a third row.
_ROWS_WITHOUT_CLIFFS = 2
_ROWS_WITH_CLIFFS = 3


class _StreamedIntervalLayout(NamedTuple):
    """Fixed-shape block schedule and candidate-family offsets of one stream.

    The offsets place every block's candidates at the position the equivalent
    one-shot family layout would give them, which is what lets a standing winner
    re-enter a later block under an identity no partition can change.
    """

    safe_indices: IntND
    """Per-block global interval indices, padding lanes clamped in range."""

    live: BoolND
    """Whether each lane of each block names a real interval."""

    n_liquid: int
    """Query-grid length."""

    n_savings: int
    """Savings-grid length."""

    s0_offset: int
    """First position of the lower-savings corner family."""

    smax_offset: int
    """First position of the upper-savings corner family."""

    node_offset: int
    """First position of the dense savings-node point family."""

    node_family_size: int
    """How many positions that dense node family occupies."""

    node_segment_base: int
    """First branch label above every per-interval block."""

    cliff_segment_base: int
    """First branch label above the dense savings-node family."""

    def total_candidates(self, *, n_extra: int) -> int:
        """Positions the one-shot layout holds, given this block's cliff width."""
        return self.node_offset + self.node_family_size + 2 * self.n_liquid * n_extra


def _streamed_interval_block_layout(
    *,
    interval_width: int,
    interval_indices: Int1D | None = None,
    n_intervals: int,
    interval_stride: int,
    n_liquid: int,
    n_savings: int,
) -> _StreamedIntervalLayout:
    """Schedule the interval axis into fixed-width blocks and place the families."""
    block_size = min(interval_width, n_intervals)
    n_blocks = -(-n_intervals // block_size)
    padded_indices = jnp.arange(n_blocks * block_size, dtype=jnp.int32).reshape(
        n_blocks, block_size
    )
    coordinates = (
        jnp.arange(n_intervals, dtype=jnp.int32)
        if interval_indices is None
        else interval_indices
    )

    # The branch-label ranges are the one-shot route's, so a streamed solve labels
    # branches exactly as the mapped solve at `_CHUNK_SIZE` does. They are labels,
    # not the total-order identity, which the candidate positions below supply.
    n_padded = -(-n_intervals // _CHUNK_SIZE) * _CHUNK_SIZE
    node_segment_base, cliff_segment_base = _point_candidate_segment_bases(
        interval_block_end=n_padded * interval_stride,
        n_liquid=n_liquid,
        n_nodes=n_savings,
    )
    corner_family_size = n_intervals * 2 * n_liquid
    s0_offset = n_intervals * n_savings
    smax_offset = s0_offset + corner_family_size
    return _StreamedIntervalLayout(
        safe_indices=coordinates[jnp.minimum(padded_indices, n_intervals - 1)],
        live=padded_indices < n_intervals,
        n_liquid=n_liquid,
        n_savings=n_savings,
        s0_offset=s0_offset,
        smax_offset=smax_offset,
        node_offset=smax_offset + corner_family_size,
        node_family_size=2 * n_liquid * n_savings,
        node_segment_base=node_segment_base,
        cliff_segment_base=cliff_segment_base,
    )


def _streamed_block_candidate_positions(
    *,
    layout: _StreamedIntervalLayout,
    indices: IntND,
    n_extra: int,
) -> IntND:
    """Global stored-link position of every candidate one block contributes."""
    n_savings = layout.n_savings
    corner_width = 2 * layout.n_liquid
    int_positions = (
        indices[:, None] * n_savings + jnp.arange(n_savings, dtype=jnp.int32)[None, :]
    )
    corner_position = jnp.arange(corner_width, dtype=jnp.int32)[None, :]
    parts = [
        int_positions.reshape(-1),
        (layout.s0_offset + indices[:, None] * corner_width + corner_position).reshape(
            -1
        ),
        (
            layout.smax_offset + indices[:, None] * corner_width + corner_position
        ).reshape(-1),
        layout.node_offset + jnp.arange(layout.node_family_size, dtype=jnp.int32),
    ]
    if n_extra:
        cliff_offset = layout.node_offset + layout.node_family_size
        parts.append(cliff_offset + jnp.arange(corner_width * n_extra, dtype=jnp.int32))
    return jnp.concatenate(parts)


def _streamed_interval_continuation_envelope(
    *,
    solve_interval: Callable[..., tuple[Float1D, ...]],
    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows],
    interval_width: int,
    interval_indices: Int1D | None = None,
    n_intervals: int,
    interval_stride: int,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    lowers: Float1D,
    uppers: Float1D,
    coh_grid: Float1D | None,
    extra_savings: FloatND | None,
    extra_cont_value: FloatND | None,
    arithmetic: ComparisonArithmetic,
    feasibility_partition: ResolvedAxisPartition | None,
    feasible_interval_mask: BoolND | None,
    retain_query: bool = False,
    query_status_slots: int = 0,
    collect_continuation_read_counts: bool = False,
) -> tuple[_NBEGMStreamResult, Float1D]:
    """Read and fold the interval axis in blocks of `interval_width`.

    Each block solves its own intervals, stacks their candidate families, and
    folds them against the standing winner, which re-enters carrying the global
    stored-link index of the candidate that produced it. A query is bracketed by
    the candidates of its own interval only, and one block holds them all in the
    order of the one-shot layout. Given the candidate records, every partition
    therefore finds the same owner: the largest value, and on an exact tie the
    first candidate (`"ordinary"`) or the certified order's. The records themselves are
    produced by kernels the backend vectorizes per compiled block width, so a
    width can move a record by a few units in the last place, and by more where
    a candidate's own arithmetic cancels, as a point candidate's consumption
    does when a grid point's cash-on-hand and a savings node nearly coincide:
    the published levels
    agree with the one-shot layout to within a few units in the last place rather
    than bit for bit, and two candidates whose reads tie to within that spacing
    are ordered by the records each width produced.

    Returns:
        Pair of the stream channels (the envelope value, the marginal value of
        liquid, the consumption policy, and the owner on `liquid_grid`) and each
        interval's lowest savings node with a feasible continuation.

    """
    if interval_width <= 0:
        raise ValueError(
            "interval_width must be positive when interval_block_reader "
            "streams continuation rows."
        )
    if extra_savings is not None or extra_cont_value is not None:
        # A callback-owned stream carries its cliff columns and targets together;
        # direct arrays take the one-shot route and never reach here.
        raise ValueError(
            "streamed interval continuation supplies cliff channels through "
            "interval_block_reader, not full arrays."
        )

    layout = _streamed_interval_block_layout(
        interval_width=interval_width,
        interval_indices=interval_indices,
        n_intervals=n_intervals,
        interval_stride=interval_stride,
        n_liquid=liquid_grid.shape[0],
        n_savings=savings_grid.shape[0],
    )
    winner_step = _IntervalWinnerStep(
        layout=layout,
        solve_interval=solve_interval,
        interval_block_reader=interval_block_reader,
        liquid_grid=liquid_grid,
        savings_grid=savings_grid,
        discount_factor=discount_factor,
        preferences=preferences,
        coh_slopes=coh_slopes,
        coh_intercepts=coh_intercepts,
        breakpoints=breakpoints,
        lowers=lowers,
        uppers=uppers,
        coh_grid=coh_grid,
        arithmetic=arithmetic,
        feasibility_partition=feasibility_partition,
        feasible_interval_mask=feasible_interval_mask,
        retain_query=retain_query,
        n_intervals=n_intervals if retain_query else 0,
    )
    interval_winner_step = _FeasibleSavingsStep(winner_step=winner_step)
    # Padding repeats a safe source index but owns no compact destination.
    destinations = jnp.where(layout.live, layout.safe_indices, n_intervals)

    def per_interval(block_savings: FloatND) -> Float1D:
        return (
            jnp.full((n_intervals,), jnp.inf, dtype=liquid_grid.dtype)
            .at[destinations]
            .set(block_savings, mode="drop")
        )

    if query_status_slots or collect_continuation_read_counts:
        if query_status_slots < 0:
            raise ValueError("NB query-integrity slot count must be nonnegative.")
        winner = (
            _IntervalQueryWinner(
                empty_envelope_winner(query=liquid_grid, retain_savings=True),
                jnp.full((n_intervals,), jnp.nan, dtype=liquid_grid.dtype),
                jnp.full((n_intervals,), QueryNodeKind.PAD, dtype=jnp.int32),
            )
            if retain_query
            else empty_envelope_winner(query=liquid_grid)
        )
        zero = jnp.asarray(a=False)
        initial = _IntervalIntegrityWinner(
            winner,
            tuple(QueryInputStatus(zero, zero, zero) for _ in range(query_status_slots))
            if query_status_slots
            else None,
            ContinuationReadCounts(jnp.int32(0), jnp.int32(0))
            if collect_continuation_read_counts
            else None,
        )
        held, block_savings = jax.lax.scan(
            interval_winner_step, initial, (layout.safe_indices, layout.live)
        )
        return _finish_nbegm_integrity_stream(
            held=held,
            query=liquid_grid,
            retain_query=retain_query,
            arithmetic=arithmetic,
            feasibility_partition=feasibility_partition,
            feasible_interval_mask=feasible_interval_mask,
        ), per_interval(block_savings)
    if retain_query:
        retained, block_savings = jax.lax.scan(
            interval_winner_step,
            _IntervalQueryWinner(
                empty_envelope_winner(query=liquid_grid, retain_savings=True),
                jnp.full((n_intervals,), jnp.nan, dtype=liquid_grid.dtype),
                jnp.full((n_intervals,), QueryNodeKind.PAD, dtype=jnp.int32),
            ),
            (layout.safe_indices, layout.live),
        )
        value, policy, marginal, savings, owner = finish_envelope_winner(
            winner=retained.winner,
            query=liquid_grid,
            arithmetic=arithmetic,
            feasibility_partition=feasibility_partition,
            feasible_interval_mask=feasible_interval_mask,
        )
        return (
            value,
            marginal,
            policy,
            savings,
            published_owner(value=value, stable_index=owner),
            retained.corner_continuation,
            retained.corner_kind,
        ), per_interval(block_savings)
    winner, block_savings = jax.lax.scan(
        interval_winner_step,
        empty_envelope_winner(query=liquid_grid),
        (layout.safe_indices, layout.live),
    )
    value, policy, marginal = finish_envelope_winner(
        winner=winner,
        query=liquid_grid,
        arithmetic=arithmetic,
        feasibility_partition=feasibility_partition,
        feasible_interval_mask=feasible_interval_mask,
    )
    return (
        value,
        marginal,
        policy,
        published_owner(value=value, stable_index=winner.stable_index),
    ), per_interval(block_savings)


class _NBEGMPreparedIntervalBlock(NamedTuple):
    """Numeric standing winner and rows beside the actual reduced child slots."""

    held: EnvelopeWinner | _IntervalQueryWinner
    rows: tuple[FloatND, ...]
    query_status: tuple[QueryInputStatus, ...] | None
    continuation_read_counts: ContinuationReadCounts | None


def _prepare_nbegm_interval_block(
    *,
    held: _NBEGMIntervalWinner,
    rows: _NBEGMIntervalRows,
    interval_live: BoolND,
    indices: IntND,
    lowers: Float1D,
    uppers: Float1D,
) -> _NBEGMPreparedIntervalBlock:
    """Reduce the same declared child slots before consuming an interval block."""
    query_status = None
    read_counts = None
    if isinstance(held, _IntervalIntegrityWinner):
        if (
            not isinstance(rows, BoundedResult)
            or rows.bound_status
            or (rows.query_status is None) != (held.query_status is None)
            or (rows.continuation_read_counts is None)
            != (held.continuation_read_counts is None)
        ):
            raise TypeError(
                "A bounded NB interval reader must preserve its declared child slots."
            )
        active = interval_live & ~(lowers[indices] >= uppers[indices])
        query_status = merge_query_input_status(
            left=held.query_status,
            right=reduce_query_input_status(statuses=rows.query_status, active=active),
        )
        read_counts = merge_continuation_read_counts(
            left=held.continuation_read_counts,
            right=reduce_continuation_read_counts(
                counts=rows.continuation_read_counts, active=active
            ),
        )
        held = held.winner
        rows = rows.output
    elif isinstance(rows, BoundedResult):
        raise TypeError(
            "An NB interval summary requires declared standing child slots."
        )
    return _NBEGMPreparedIntervalBlock(held, rows, query_status, read_counts)


@dataclass(frozen=True, kw_only=True, eq=False)
class _IntervalWinnerStep:
    """One `lax.scan` step of the streamed interval envelope.

    Reads one block of intervals through the block reader, solves them,
    stacks their candidate families with the block's point candidates, and
    folds them against the standing winner.
    """

    layout: _StreamedIntervalLayout
    """The fixed-shape block schedule and candidate-family offsets."""

    solve_interval: Callable[..., tuple[Float1D, ...]]
    """The per-interval case solver."""

    interval_block_reader: Callable[[IntND], _NBEGMIntervalRows]
    """Callback yielding one block's continuation rows (and cliff targets)."""

    liquid_grid: Float1D
    """Regular liquid-state grid (ascending)."""

    savings_grid: Float1D
    """Post-decision savings grid."""

    discount_factor: ScalarFloat
    """Discount factor."""

    preferences: Preferences
    """The regime's felicity, marginal, and inverse marginal, cell bound."""

    coh_slopes: Float1D
    """Per-interval cash-on-hand slope in liquid."""

    coh_intercepts: Float1D
    """Per-interval cash-on-hand intercept."""

    breakpoints: Float1D
    """Sorted ascending liquid breakpoints."""

    lowers: Float1D
    """Each interval's lower liquid bound (`-inf` at the open end)."""

    uppers: Float1D
    """Each interval's upper liquid bound (`+inf` at the open end)."""

    coh_grid: Float1D | None
    """True cash-on-hand at each liquid grid point, or `None`."""

    arithmetic: ComparisonArithmetic
    """Which arithmetic decides envelope ownership."""

    feasibility_partition: ResolvedAxisPartition | None
    """The liquid axis's feasibility partition, if any."""

    feasible_interval_mask: BoolND | None
    """Per-interval feasibility mask, if any."""

    retain_query: bool = field(
        default=False, metadata={"fingerprint_omit_if_default": True}
    )
    """Retain original saving and compact floor continuation in the scan."""

    n_intervals: int = field(default=0, metadata={"fingerprint_omit_if_default": True})
    """Compact interval extent when query data is retained."""

    # keyword-only-exempt: library-callback=jax.lax.scan
    @overload
    def __call__(
        self,
        held: EnvelopeWinner,
        block_inputs: tuple[IntND, BoolND],
    ) -> tuple[EnvelopeWinner, None]: ...

    # keyword-only-exempt: library-callback=jax.lax.scan
    @overload
    def __call__(
        self,
        held: _IntervalQueryWinner,
        block_inputs: tuple[IntND, BoolND],
    ) -> tuple[_IntervalQueryWinner, None]: ...

    # keyword-only-exempt: library-callback=jax.lax.scan
    @overload
    def __call__(
        self,
        held: _IntervalIntegrityWinner,
        block_inputs: tuple[IntND, BoolND],
    ) -> tuple[_IntervalIntegrityWinner, None]: ...

    # keyword-only-exempt: library-callback=jax.lax.scan
    def __call__(
        self,
        held: _NBEGMIntervalWinner,
        block_inputs: tuple[IntND, BoolND],
    ) -> tuple[_NBEGMIntervalWinner, None]:
        layout = self.layout
        n_savings = layout.n_savings
        indices, interval_live = block_inputs
        rows = self.interval_block_reader(indices)
        held, rows, query_status, read_counts = _prepare_nbegm_interval_block(
            held=held,
            rows=rows,
            interval_live=interval_live,
            indices=indices,
            lowers=self.lowers,
            uppers=self.uppers,
        )
        if len(rows) == _ROWS_WITHOUT_CLIFFS:
            block_value, block_marginal = rows
            block_cliff_savings = None
            block_extra_value = None
        elif len(rows) == _ROWS_WITH_CLIFFS:
            all_value, all_marginal, block_cliff_savings = rows
            block_value = all_value[..., :n_savings]
            block_marginal = all_marginal[..., :n_savings]
            block_extra_value = all_value[..., n_savings:]
        else:
            raise ValueError(
                "interval_block_reader must return value/marginal rows and "
                "optionally cliff savings."
            )

        solved = jax.vmap(
            functools.partial(
                _solve_packed_interval, solve_interval=self.solve_interval
            )
        )(
            (
                indices,
                block_value,
                block_marginal,
                self.coh_slopes[indices],
                self.coh_intercepts[indices],
                self.lowers[indices],
                self.uppers[indices],
            )
        )
        (
            int_endog,
            int_value,
            int_policy,
            int_marginal,
            int_segment,
            s0_endog,
            s0_value,
            s0_policy,
            s0_marginal,
            s0_segment,
            smax_endog,
            smax_value,
            smax_policy,
            smax_marginal,
            smax_segment,
        ) = solved[:15] if self.retain_query else solved

        int_endog, int_value, int_policy, int_marginal = (
            _kill_padding(channel=channel, interval_live=interval_live)
            for channel in (int_endog, int_value, int_policy, int_marginal)
        )
        s0_endog, s0_value, s0_policy, s0_marginal = (
            _kill_padding(channel=channel, interval_live=interval_live)
            for channel in (s0_endog, s0_value, s0_policy, s0_marginal)
        )
        smax_endog, smax_value, smax_policy, smax_marginal = (
            _kill_padding(channel=channel, interval_live=interval_live)
            for channel in (smax_endog, smax_value, smax_policy, smax_marginal)
        )

        node_parts = _savings_node_point_candidates_for_interval_block(
            liquid_grid=self.liquid_grid,
            savings_grid=self.savings_grid,
            cont_value=block_value,
            cont_marginal=block_marginal,
            interval_indices=indices,
            interval_live=interval_live,
            discount_factor=self.discount_factor,
            preferences=self.preferences,
            coh_slopes=self.coh_slopes,
            coh_intercepts=self.coh_intercepts,
            breakpoints=self.breakpoints,
            coh_grid=self.coh_grid,
            segment_base=float(layout.node_segment_base),
            retain_query=self.retain_query,
        )
        if block_cliff_savings is not None and block_extra_value is not None:
            cliff_parts = _savings_node_point_candidates_for_interval_block(
                liquid_grid=self.liquid_grid,
                savings_grid=block_cliff_savings,
                cont_value=block_extra_value,
                cont_marginal=None,
                interval_indices=indices,
                interval_live=interval_live,
                discount_factor=self.discount_factor,
                preferences=self.preferences,
                coh_slopes=self.coh_slopes,
                coh_intercepts=self.coh_intercepts,
                breakpoints=self.breakpoints,
                coh_grid=self.coh_grid,
                segment_base=float(layout.cliff_segment_base),
                retain_query=self.retain_query,
            )
            n_extra = block_cliff_savings.shape[-1]
        else:
            cliff_parts = (jnp.empty((0,), dtype=self.liquid_grid.dtype),) * 5
            n_extra = 0

        endog = _stack_flat(
            int_endog, s0_endog, smax_endog, node_parts[0], cliff_parts[0]
        )
        values = _stack_flat(
            int_value, s0_value, smax_value, node_parts[1], cliff_parts[1]
        )
        policies = _stack_flat(
            int_policy, s0_policy, smax_policy, node_parts[2], cliff_parts[2]
        )
        marginals = _stack_flat(
            int_marginal,
            s0_marginal,
            smax_marginal,
            node_parts[3],
            cliff_parts[3],
        )
        segments = _stack_flat(
            int_segment,
            s0_segment,
            smax_segment,
            node_parts[4],
            cliff_parts[4],
        )
        positions = _streamed_block_candidate_positions(
            layout=layout, indices=indices, n_extra=n_extra
        )
        total_candidates = layout.total_candidates(n_extra=n_extra)
        if 2 * total_candidates >= jnp.iinfo(jnp.int32).max:
            msg = (
                f"The streamed interval bank of {total_candidates} candidates "
                f"({self.liquid_grid.shape[0]} liquid by "
                f"{self.savings_grid.shape[0]} savings points) has more link "
                "identities than int32 can name."
            )
            raise ValueError(msg)
        stable_links = jnp.concatenate(
            [positions[:-1], (total_candidates - 1) + positions]
        )
        if self.retain_query:
            retained = cast("_IntervalQueryWinner", held)
            savings = _stack_flat(
                *(
                    _kill_padding(channel=channel, interval_live=interval_live)
                    for channel in solved[15:18]
                ),
                node_parts[5],
                cliff_parts[5]
                if block_cliff_savings is not None and block_extra_value is not None
                else jnp.empty((0,), dtype=self.liquid_grid.dtype),
            )
            winner = merge_envelope_winner(
                held=retained.winner,
                endog_grid=endog,
                policy=policies,
                value=values,
                marginal=marginals,
                segment_id=segments,
                stable_index=stable_links,
                query=self.liquid_grid,
                arithmetic=self.arithmetic,
                feasibility_partition=self.feasibility_partition,
                feasible_interval_mask=self.feasible_interval_mask,
                candidate_savings=savings,
            )
            # Padding repeats a safe source index but owns no compact destination.
            destinations = jnp.where(interval_live, indices, self.n_intervals)
            corner_value = retained.corner_continuation.at[destinations].set(
                block_value[:, 0], mode="drop"
            )
            corner_kind = retained.corner_kind.at[destinations].set(
                _query_node_kind(value=block_value[:, 0], supported=interval_live),
                mode="drop",
            )
            numeric = _IntervalQueryWinner(winner, corner_value, corner_kind)
            return (
                numeric
                if query_status is None and read_counts is None
                else _IntervalIntegrityWinner(numeric, query_status, read_counts)
            ), None
        return (
            _with_nbegm_interval_winner_status(
                winner=merge_envelope_winner(
                    held=cast("EnvelopeWinner", held),
                    endog_grid=endog,
                    policy=policies,
                    value=values,
                    marginal=marginals,
                    segment_id=segments,
                    stable_index=stable_links,
                    query=self.liquid_grid,
                    arithmetic=self.arithmetic,
                    feasibility_partition=self.feasibility_partition,
                    feasible_interval_mask=self.feasible_interval_mask,
                ),
                query_status=query_status,
                continuation_read_counts=read_counts,
            ),
            None,
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class _FeasibleSavingsStep:
    """The scan step that also publishes where each interval's savings are feasible.

    The continuation rows live only inside the block that reads them, so this is
    where the lowest savings node with a feasible continuation can be found.
    """

    winner_step: _IntervalWinnerStep
    """The scan step that reads the rows and folds their candidates."""

    # keyword-only-exempt: library-callback=jax.lax.scan
    def __call__[Winner: _NBEGMIntervalWinner](
        self, held: Winner, block_inputs: tuple[IntND, BoolND]
    ) -> tuple[Winner, FloatND]:
        indices, _interval_live = block_inputs
        rows = self.winner_step.interval_block_reader(indices)

        def held_rows(_indices: IntND) -> _NBEGMIntervalRows:
            return rows

        folded, _ = replace(self.winner_step, interval_block_reader=held_rows)(
            held, block_inputs
        )
        values = rows.output[0] if isinstance(rows, BoundedResult) else rows[0]
        savings_grid = self.winner_step.savings_grid
        return cast("Winner", folded), _lowest_feasible_savings(
            savings_grid=savings_grid,
            continuation=values[..., : savings_grid.shape[0]],
        )


def _kill_padding(*, channel: FloatND, interval_live: BoolND) -> FloatND:
    """NaN-dead a block channel's padding lanes so they can seed no winner."""
    return jnp.where(interval_live[:, None], channel, jnp.nan)


def _point_candidate_segment_bases(
    *, interval_block_end: int, n_liquid: int, n_nodes: int
) -> tuple[int, int]:
    """Return the segment-id bases of the savings-node and save-to-cliff blocks.

    Every candidate block owns a half-open id range starting where the previous
    block's range ends, so two blocks can never share an id and be fused into
    one envelope segment. The savings-node family spans one id per `(liquid
    point, node)` pair, which outgrows any fixed per-interval stride once the
    grids are large — basing the next block on that actual count is what keeps
    the ranges disjoint at production grid sizes.

    Args:
        interval_block_end: One past the last id the per-interval blocks own.
        n_liquid: Number of liquid grid points.
        n_nodes: Number of post-decision savings nodes per liquid point.

    Returns:
        Tuple of the savings-node base and the save-to-cliff base.

    """
    return interval_block_end, interval_block_end + n_liquid * n_nodes


def _savings_node_point_candidates_for_interval_block(
    *,
    liquid_grid: Float1D,
    savings_grid: FloatND,
    cont_value: FloatND,
    cont_marginal: FloatND | None,
    interval_indices: IntND,
    interval_live: BoolND,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    coh_grid: Float1D | None,
    segment_base: float,
    retain_query: bool = False,
) -> tuple[Float1D, ...]:
    """Build only one interval block's live savings-node point candidates.

    The arrays retain the canonical full point-family shape so the scan body is
    fixed across dynamic breakpoint placements.  Points outside the current
    interval block are NaN-dead; every point is live in exactly one block.
    `cont_marginal` refines the nodes as in `_savings_node_point_candidates`.
    """
    interval_of_grid = jnp.searchsorted(breakpoints, liquid_grid, side="right")
    matches = (interval_of_grid[:, None] == interval_indices[None, :]) & interval_live[
        None, :
    ]
    belongs = jnp.any(matches, axis=1)
    local_interval = jnp.argmax(matches, axis=1)
    point_cont_value = cont_value[local_interval]
    point_coh = (
        coh_slopes[interval_of_grid] * liquid_grid + coh_intercepts[interval_of_grid]
        if coh_grid is None
        else coh_grid
    )
    savings_at_grid = (
        savings_grid[local_interval]
        if savings_grid.ndim > 1
        else jnp.broadcast_to(savings_grid[None, :], point_cont_value.shape)
    )
    if cont_marginal is not None:
        savings_at_grid, point_cont_value = _refine_savings_node_actions(
            coh=point_coh,
            savings_grid=savings_grid,
            cont_value=point_cont_value,
            cont_marginal=cont_marginal[local_interval],
            discount_factor=discount_factor,
            preferences=preferences,
        )
    consumption = point_coh[:, None] - savings_at_grid
    feasible = affords_an_action(consumption) & belongs[:, None]
    safe_consumption = jnp.where(feasible, consumption, 1.0)
    node_value = jnp.where(
        feasible,
        preferences.utility(safe_consumption) + discount_factor * point_cont_value,
        jnp.nan,
    )
    node_endog = jnp.where(
        feasible,
        jnp.broadcast_to(liquid_grid[:, None], consumption.shape),
        jnp.nan,
    )
    node_marginal = coh_slopes[interval_of_grid][
        :, None
    ] * preferences.marginal_utility(safe_consumption)
    node_marginal = jnp.where(feasible, node_marginal, jnp.nan)
    node_policy = jnp.where(feasible, safe_consumption, jnp.nan)
    node_segment = segment_base + jnp.arange(
        consumption.size, dtype=jnp.result_type(float)
    ).reshape(consumption.shape)
    if retain_query:
        return (
            _as_pairs(node_endog),
            _as_pairs(node_value),
            _as_pairs(node_policy),
            _as_pairs(node_marginal),
            _as_pairs(node_segment),
            _as_pairs(jnp.where(feasible, savings_at_grid, jnp.nan)),
        )
    return (
        _as_pairs(node_endog),
        _as_pairs(node_value),
        _as_pairs(node_policy),
        _as_pairs(node_marginal),
        _as_pairs(node_segment),
    )


def _savings_node_point_candidates(
    *,
    liquid_grid: Float1D,
    savings_grid: FloatND,
    cont_value: FloatND,
    cont_marginal: FloatND | None,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    coh_grid: Float1D | None,
    segment_base: float,
    retain_query: bool = False,
) -> tuple[Float1D, ...]:
    """Build the savings-node point candidates of the per-interval merge.

    At every liquid grid point, one zero-width candidate pair per post-decision
    node: consume that point's cash-on-hand minus the node and earn the node's
    own-interval continuation. The family is a dense Bellman floor at every
    query point — an optimum at a continuation kink between Euler roots (where
    the inversion has no root) is still carried — and each pair is a segment
    the envelope brackets exactly at its own grid point, so visibility does not
    depend on how many grid points the interval holds. Infeasible entries
    (consumption non-positive) are NaN-dead. With `cont_marginal`, a node whose
    bracket holds the point's Euler optimum offers that optimum instead where it is
    worth more (`_refine_savings_node_actions`); save-to-cliff targets pass `None`
    and stay exact.

    Returns:
        Tuple of the flattened pair-interleaved `(endog, value, policy,
        marginal, segment)` columns.

    """
    interval_of_grid = jnp.searchsorted(breakpoints, liquid_grid, side="right")
    point_coh = (
        coh_slopes[interval_of_grid] * liquid_grid + coh_intercepts[interval_of_grid]
        if coh_grid is None
        else coh_grid
    )
    # A 2-D `(n_intervals, n_nodes)` savings input holds interval-dependent
    # entries (save-to-cliff targets under an interval-bound liquid law); each
    # liquid grid point consumes its own interval's row.
    per_interval_savings = savings_grid.ndim > 1
    savings_at_grid = (
        savings_grid[interval_of_grid, :]
        if per_interval_savings
        else savings_grid[None, :]
    )
    point_cont_value = cont_value[interval_of_grid]
    if cont_marginal is not None:
        savings_at_grid, point_cont_value = _refine_savings_node_actions(
            coh=point_coh,
            savings_grid=savings_grid,
            cont_value=point_cont_value,
            cont_marginal=cont_marginal[interval_of_grid],
            discount_factor=discount_factor,
            preferences=preferences,
        )
    node_consumption = point_coh[:, None] - savings_at_grid
    node_feasible = affords_an_action(node_consumption)
    node_consumption_safe = jnp.where(node_feasible, node_consumption, 1.0)
    node_utility = preferences.utility(node_consumption_safe)
    node_value = jnp.where(
        node_feasible,
        node_utility + discount_factor * point_cont_value,
        jnp.nan,
    )
    node_endog = jnp.where(
        node_feasible,
        jnp.broadcast_to(liquid_grid[:, None], node_consumption.shape),
        jnp.nan,
    )
    node_marginal = coh_slopes[interval_of_grid][
        :, None
    ] * preferences.marginal_utility(node_consumption_safe)
    node_segment = segment_base + jnp.arange(
        node_consumption.size, dtype=jnp.result_type(float)
    ).reshape(node_consumption.shape)
    if retain_query:
        return (
            _as_pairs(node_endog),
            _as_pairs(node_value),
            _as_pairs(node_consumption_safe),
            _as_pairs(node_marginal),
            _as_pairs(node_segment),
            _as_pairs(jnp.where(node_feasible, savings_at_grid, jnp.nan)),
        )
    return (
        _as_pairs(node_endog),
        _as_pairs(node_value),
        _as_pairs(node_consumption_safe),
        _as_pairs(node_marginal),
        _as_pairs(node_segment),
    )


def _refine_savings_node_actions(
    *,
    coh: Float1D,
    savings_grid: Float1D,
    cont_value: FloatND,
    cont_marginal: FloatND,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    euler_consumption: FloatND | None = None,
    inverse_eis: ScalarFloat | None = None,
) -> tuple[FloatND, FloatND]:
    """Move each savings-node action to the Euler optimum inside the bracket it opens.

    The savings-node family offers every node as an exact action, while the Euler
    path between two endogenous points is read along a chord that sags below the
    concave value. Between two nodes the chord's sag and a node's misplacement
    loss are of the same order, so a bare node would displace the interior
    optimum. Where a point's cash-on-hand lies between the endogenous
    cash-on-hand of nodes `s_i` and `s_{i+1}`, node `i` therefore offers instead
    the saving the Euler path interpolates there, valued at the cubic Hermite read
    of the continuation and its savings marginal, capped by the tangent at either
    node — whenever that action is worth more than the node. The read is trusted
    only on a bracket whose secant lies between its two positive endpoint
    marginals, as a smooth increasing concave continuation's does, and such a
    continuation lies below both tangents; a jump or a convex kink inside the
    bracket fails the secant test and keeps the node.

    Args:
        coh: Cash-on-hand at each point, shape `(n_points,)`.
        savings_grid: Post-decision savings nodes, shape `(n_nodes,)`.
        cont_value: Continuation value at the nodes, shared `(n_nodes,)` or per
            point `(n_points, n_nodes)`.
        cont_marginal: The continuation's derivative in savings, same shape.
        discount_factor: Discount factor.
        preferences: The regime's felicity bundle.
        euler_consumption: Consumption solving each node's Euler equation, same
            shape; `None` inverts the additive Euler equation from
            `cont_marginal`.
        inverse_eis: Epstein-Zin inverse EIS; `None` selects the additive
            aggregator.

    Returns:
        Tuple of the saving and the continuation level of each point's action per
        node, each shaped `(n_points, n_nodes)`.

    """
    shape = (coh.shape[0], savings_grid.shape[0])
    value_rows = jnp.broadcast_to(cont_value, shape)
    marginal_rows = jnp.broadcast_to(cont_marginal, shape)
    if euler_consumption is None:
        euler_consumption = jax.vmap(
            functools.partial(
                _invert_euler_over_rows,
                discount_factor=discount_factor,
                preferences=preferences,
            )
        )(marginal_rows)
    endog_coh = jnp.broadcast_to(euler_consumption + savings_grid, shape)
    lower_coh, upper_coh = endog_coh[:, :-1], endog_coh[:, 1:]
    node_step = jnp.diff(savings_grid)
    secant = jnp.diff(value_rows, axis=1) / node_step
    smooth = (
        jnp.isfinite(lower_coh)
        & jnp.isfinite(upper_coh)
        & (upper_coh > lower_coh)
        & (marginal_rows[:, 1:] > 0.0)
        & (marginal_rows[:, 1:] <= secant)
        & (secant <= marginal_rows[:, :-1])
    )
    share = (coh[:, None] - lower_coh) / jnp.where(smooth, upper_coh - lower_coh, 1.0)
    inside = smooth & (share >= 0.0) & (share <= 1.0)
    left_node = jnp.broadcast_to(savings_grid[:-1], lower_coh.shape)
    link_saving = jnp.where(inside, left_node + share * node_step, left_node)
    # A link saving lies in its own bracket `[s_i, s_i + step]`, which can round
    # onto or just past `s_{i+1}`, so on a strictly increasing grid its
    # right-sided search position is `i + 1`, or `i + 2` from `s_{i+1}` up.
    located = jnp.arange(1, shape[1], dtype=jnp.int32) + (
        link_saving >= savings_grid[1:]
    ).astype(jnp.int32)
    search_grid, valid_length = prepare_padded_grid(savings_grid)
    link_continuation = jax.vmap(
        functools.partial(
            interp_on_located_grid,
            search_grid=search_grid,
            valid_length=valid_length,
            xp=savings_grid,
        )
    )(
        x_query=link_saving,
        located=located,
        fp=value_rows,
        fp_slopes=marginal_rows,
    )
    # A concave continuation lies below its tangent at either node of the bracket.
    link_continuation = jnp.minimum(
        link_continuation,
        jnp.minimum(
            value_rows[:, :-1] + marginal_rows[:, :-1] * (link_saving - left_node),
            value_rows[:, 1:] - marginal_rows[:, 1:] * (savings_grid[1:] - link_saving),
        ),
    )

    def period_value(*, consumption: FloatND, continuation: FloatND) -> FloatND:
        flow = preferences.utility(consumption)
        if inverse_eis is not None:
            return ez_period_value(
                flow=flow,
                nu=continuation,
                discount_factor=discount_factor,
                inverse_eis=inverse_eis,
            )
        return flow + _discounted_continuation(
            discount_factor=discount_factor, cont_value=continuation
        )

    link_consumption = coh[:, None] - link_saving
    node_consumption = coh[:, None] - left_node
    link_feasible = (
        inside & affords_an_action(link_consumption) & jnp.isfinite(link_continuation)
    )
    node_feasible = affords_an_action(node_consumption)
    link_value = period_value(
        consumption=jnp.where(link_feasible, link_consumption, 1.0),
        continuation=link_continuation,
    )
    node_value = period_value(
        consumption=jnp.where(node_feasible, node_consumption, 1.0),
        continuation=value_rows[:, :-1],
    )
    take_link = link_feasible & (~node_feasible | (link_value > node_value))
    saving = jnp.concatenate(
        [
            jnp.where(take_link, link_saving, left_node),
            jnp.broadcast_to(savings_grid[-1:], (shape[0], 1)),
        ],
        axis=1,
    )
    continuation = jnp.concatenate(
        [
            jnp.where(take_link, link_continuation, value_rows[:, :-1]),
            value_rows[:, -1:],
        ],
        axis=1,
    )
    return saving, continuation


def _best_savings_node_per_point(  # noqa: PLR0915 - one fused pass, then the bracket visits that read it
    *,
    coh: Float1D,
    savings_grid: Float1D,
    cont_value: Float1D,
    cont_marginal: Float1D,
    euler_consumption: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    inverse_eis: ScalarFloat | None = None,
) -> tuple[IntND, Float1D, Float1D]:
    """Return each point's best node of `_refine_savings_node_actions`' family.

    For every point, the node `i` whose action (saving and continuation) gives the
    largest period value with positive consumption, the smallest such `i` among
    equals; that is the order an envelope read gives the family's zero-width
    points at their own abscissa. Returns the node index, its saving and its
    continuation per point, or index 0 with a dead node where none affords.

    Equal to reducing the dense refined family, without forming it. A refined
    action replaces its node only where it is worth more, so the best plain node
    over all `i` and the refined actions that replace their node have the same
    maximum and the same smallest maximizer as the refined family. A node is
    refined only in a bracket whose endogenous cash-on-hand straddles the point;
    those brackets are found by one search per ascending run of that grid.
    """
    n_nodes = savings_grid.shape[0]

    def period_value(*, consumption: FloatND, continuation: FloatND) -> FloatND:
        flow = preferences.utility(consumption)
        if inverse_eis is not None:
            return ez_period_value(
                flow=flow,
                nu=continuation,
                discount_factor=discount_factor,
                inverse_eis=inverse_eis,
            )
        return flow + _discounted_continuation(
            discount_factor=discount_factor, cont_value=continuation
        )

    def published_value(*, saving: FloatND, continuation: FloatND) -> FloatND:
        consumption = coh.reshape(-1, *([1] * (saving.ndim - 1))) - saving
        affords = consumption > 0.0
        value = period_value(
            consumption=jnp.where(affords, consumption, 1.0), continuation=continuation
        )
        return jnp.where(affords & jnp.isfinite(value), value, -jnp.inf)

    plain = published_value(
        saving=savings_grid[None, :], continuation=cont_value[None, :]
    )
    node = jnp.arange(n_nodes, dtype=jnp.int32)
    best_value, best_index = max_and_smallest_id(
        values=plain,
        ids=jnp.broadcast_to(node, plain.shape),
        initial=-jnp.inf,
    )
    best_index = jnp.where(jnp.isfinite(best_value), best_index, 0)
    best_saving = savings_grid[best_index]
    best_continuation = cont_value[best_index]

    endog_coh = euler_consumption + savings_grid
    lower_coh, upper_coh = endog_coh[:-1], endog_coh[1:]
    node_step = jnp.diff(savings_grid)
    secant = jnp.diff(cont_value) / node_step
    ascends = (
        jnp.isfinite(lower_coh) & jnp.isfinite(upper_coh) & (upper_coh > lower_coh)
    )
    smooth = (
        ascends
        & (cont_marginal[1:] > 0.0)
        & (cont_marginal[1:] <= secant)
        & (secant <= cont_marginal[:-1])
    )
    width = jnp.where(smooth, upper_coh - lower_coh, 1.0)
    search_grid, valid_length = prepare_padded_grid(savings_grid)

    def offer(
        *, i: IntND, held: tuple[FloatND, IntND, Float1D, Float1D]
    ) -> tuple[FloatND, IntND, Float1D, Float1D]:
        """Merge bracket `i`'s refined action at each point that lies inside it."""
        value, index, saving, continuation = held
        share = (coh - lower_coh[i]) / width[i]
        live = smooth[i] & (share >= 0.0) & (share <= 1.0)
        left_node = savings_grid[i]
        link_saving = left_node + share * node_step[i]
        located = i + 1 + (link_saving >= savings_grid[i + 1]).astype(jnp.int32)
        link_continuation = interp_on_located_grid(
            x_query=link_saving,
            located=located,
            search_grid=search_grid,
            valid_length=valid_length,
            xp=savings_grid,
            fp=cont_value,
            fp_slopes=cont_marginal,
        )
        link_continuation = jnp.minimum(
            link_continuation,
            jnp.minimum(
                cont_value[i] + cont_marginal[i] * (link_saving - left_node),
                cont_value[i + 1]
                - cont_marginal[i + 1] * (savings_grid[i + 1] - link_saving),
            ),
        )
        link_consumption = coh - link_saving
        node_consumption = coh - left_node
        link_feasible = (
            live & affords_an_action(link_consumption) & jnp.isfinite(link_continuation)
        )
        node_feasible = affords_an_action(node_consumption)
        link_value = period_value(
            consumption=jnp.where(link_feasible, link_consumption, 1.0),
            continuation=link_continuation,
        )
        node_value = period_value(
            consumption=jnp.where(node_feasible, node_consumption, 1.0),
            continuation=cont_value[i],
        )
        take_link = link_feasible & (~node_feasible | (link_value > node_value))
        offered = jnp.where(
            take_link,
            published_value(saving=link_saving, continuation=link_continuation),
            -jnp.inf,
        )
        better = jnp.isfinite(offered) & (
            (offered > value) | ((offered == value) & (i < index))
        )
        return (
            jnp.where(better, offered, value),
            jnp.where(better, i, index),
            jnp.where(better, link_saving, saving),
            jnp.where(better, link_continuation, continuation),
        )

    # A smooth bracket ascends, so it lies in one maximal ascending run of the
    # endogenous cash-on-hand, whose brackets tile the run in order. In a run, a
    # point lies only in the bracket opened by the last node at or below it and
    # in the bracket closed there; one search per run finds both. A bracket
    # further below holds the point only where `share` rounds down to 1 across a
    # whole further bracket, so the visit takes one more below as margin.
    # ponytail: three brackets per run; widen if a grid ever needs more margin.
    n_brackets = n_nodes - 1
    previous = jnp.concatenate([jnp.zeros((1,), dtype=bool), ascends[:-1]])
    following = jnp.concatenate([ascends[1:], jnp.zeros((1,), dtype=bool)])
    run_first = jnp.nonzero(ascends & ~previous, size=n_brackets, fill_value=0)[0]
    run_last = jnp.nonzero(ascends & ~following, size=n_brackets, fill_value=0)[0]
    n_runs = jnp.sum(ascends & ~previous)

    def visit_run(
        state: tuple[IntND, FloatND, IntND, Float1D, Float1D],
    ) -> tuple[IntND, FloatND, IntND, Float1D, Float1D]:
        k, *_ = state
        first = run_first[k].astype(jnp.int32)
        last = run_last[k].astype(jnp.int32)
        key = jnp.where(
            node < first, -jnp.inf, jnp.where(node <= last + 1, endog_coh, jnp.inf)
        )
        at = jnp.searchsorted(key, coh, side="right").astype(jnp.int32) - 1
        merged = (state[1], state[2], state[3], state[4])
        for below in (2, 1, 0):
            merged = offer(i=jnp.clip(at - below, first, last), held=merged)
        return (k + 1, *merged)

    if n_nodes < 2:  # noqa: PLR2004
        return best_index, best_saving, best_continuation
    _, _, best_index, best_saving, best_continuation = jax.lax.while_loop(
        lambda state: state[0] < n_runs,
        visit_run,
        (jnp.int32(0), best_value, best_index, best_saving, best_continuation),
    )
    return best_index, best_saving, best_continuation


# keyword-only-exempt: library-callback=jax.vmap
def _invert_euler_over_rows(
    row: Float1D, *, discount_factor: ScalarFloat, preferences: Preferences
) -> Float1D:
    """Euler-invert one row of savings-node marginal continuations."""
    return _invert_euler_over_savings(
        cont_marginal=row, discount_factor=discount_factor, preferences=preferences
    )


def _case_interval_ranges(
    *,
    breakpoints: Float1D,
    jump_positions: tuple[JumpPosition | int, ...],
    last_interval: int,
) -> tuple[tuple[IntND | int, ...], tuple[IntND | int, ...]]:
    """First and last interval of each continuous case between the jumps.

    Interval `i` is `[breakpoints[i-1], breakpoints[i])`. Breakpoints that compare
    equal in the working format form one group; the intervals between them are
    empty. Every jump ends its left case at the last interval before its whole
    group and starts its right case at the first interval after it, so a case reads
    its cash-on-hand, and extends it linearly past its edge, only from intervals
    that hold liquid on its own side, wherever the jump sits in the group. Between
    two jumps of one group the case's range is reversed and its liquid mask
    `[b, b)` is empty, so it offers no candidate.

    Args:
        breakpoints: Sorted ascending liquid breakpoints, length N.
        jump_positions: Indices of the jump breakpoints, static or traced.
        last_interval: Index of the last interval, N.

    Returns:
        The cases' first intervals and their last intervals, J+1 each.

    """
    groups = tuple(
        _tie_group_edges(breakpoints=breakpoints, cut=breakpoints[position])
        for position in jump_positions
    )
    return (
        (0, *(past for _first, past in groups)),
        (*(first for first, _past in groups), last_interval),
    )


def _neighbouring_breakpoints(
    *,
    breakpoints: Float1D,
    cut: ScalarFloat,
    below: ScalarFloat,
    above: ScalarFloat,
) -> tuple[ScalarFloat, ScalarFloat]:
    """The nearest breakpoints strictly below and strictly above `cut`'s group.

    A one-sided continuation read at a cliff is bounded by its neighbouring cliffs.
    A breakpoint coincident with `cut` is not a neighbour: it would bound the read
    to an empty segment. `below` and `above` stand in where no breakpoint lies on
    that side.

    Args:
        breakpoints: Sorted ascending breakpoints, at least one.
        cut: One of the breakpoints.
        below: The bound when no breakpoint lies below `cut`.
        above: The bound when no breakpoint lies above `cut`.

    Returns:
        The lower and upper neighbour of `cut`.

    """
    n_breakpoints = breakpoints.shape[0]
    first, past = _tie_group_edges(breakpoints=breakpoints, cut=cut)
    return (
        jnp.where(first > 0, breakpoints[jnp.maximum(first - 1, 0)], below),
        jnp.where(
            past < n_breakpoints,
            breakpoints[jnp.minimum(past, n_breakpoints - 1)],
            above,
        ),
    )


def _tie_group_edges(*, breakpoints: Float1D, cut: ScalarFloat) -> tuple[IntND, IntND]:
    """Index of the first breakpoint equal to `cut` and one past the last.

    Equality is the working format's: breakpoints one ulp apart are distinct and
    the interval between them holds that ulp of liquid.
    """
    return (
        jnp.searchsorted(breakpoints, cut, side="left"),
        jnp.searchsorted(breakpoints, cut, side="right"),
    )


@overload
def nbegm_unified_step_savings(
    *,
    cont_value: Float1D,
    cont_marginal: Float1D,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    jump_positions: tuple[JumpPosition, ...],
    extra_savings: Float1D | None = None,
    extra_cont_value: Float1D | None = None,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: Literal[False] = False,
) -> tuple[Float1D, Float1D, Float1D]: ...


@overload
def nbegm_unified_step_savings(
    *,
    cont_value: Float1D,
    cont_marginal: Float1D,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    jump_positions: tuple[JumpPosition, ...],
    extra_savings: Float1D | None = None,
    extra_cont_value: Float1D | None = None,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: Literal[True],
) -> _NBEGMQueryStep: ...


@overload
def nbegm_unified_step_savings(
    *,
    cont_value: Float1D,
    cont_marginal: Float1D,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    jump_positions: tuple[JumpPosition, ...],
    extra_savings: Float1D | None = None,
    extra_cont_value: Float1D | None = None,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: bool = False,
) -> tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep: ...


def nbegm_unified_step_savings(
    *,
    cont_value: Float1D,
    cont_marginal: Float1D,
    liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    jump_positions: tuple[JumpPosition, ...],
    extra_savings: Float1D | None = None,
    extra_cont_value: Float1D | None = None,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: bool = False,
) -> tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep:
    """Solve a mixed jump-and-kink piecewise-affine budget against savings continuation.

    The savings-space analogue of `nbegm_unified_step`: the continuation is the
    expected value and expected marginal already evaluated at each post-decision
    savings node (the transition-aware reader has integrated the regime
    transition, stochastic shocks, and ride-along co-state transition), so the
    Euler inversion reads the marginal directly with no explicit gross-return
    term.

    The jumps partition the liquid axis into cases on each of which cash-on-hand
    is continuous (kinks only); within a case the EGM inverts the case's
    continuous `coh(liquid)` — recovered by clamping the interval index to the
    case's range — and the case is masked to its liquid interval. Each case adds
    the corners at the lowest and the highest savings node. The cases plus corners
    merge by the branch-aware upper envelope. The pure-kink budget (no jump) reduces
    to the same answer as `nbegm_multi_interval_step_savings`. Coincident breakpoints
    form one group (see `_case_interval_ranges`): which of them carries the jump does
    not matter.

    Args:
        cont_value: Expected continuation value at each savings node.
        cont_marginal: Expected marginal continuation (savings space) at each node.
        liquid_grid: Regular liquid-state grid (ascending).
        savings_grid: Post-decision savings grid `s = coh - consumption` (>= 0,
            with `savings_grid[0] == 0` the no-save corner).
        discount_factor: Discount factor.
        preferences: The regime's felicity, its marginal, and its inverse
            marginal, with the ride-along cell's states and the utility params
            already bound — `invert_euler` reads the inverse marginal to recover
            the consumption action.
        coh_slopes: Per-interval cash-on-hand slope in liquid, length N+1.
        coh_intercepts: Per-interval cash-on-hand intercept, length N+1.
        breakpoints: Sorted ascending liquid breakpoints, length N.
        jump_positions: Indices (into the sorted breakpoints) of the jump
            breakpoints, length J. Static for a single variable; a per-cell traced
            array when breakpoints declared on several variables reorder per cell.
        arithmetic: Which arithmetic decides envelope ownership; see
            `envelope_at_query`. `"certified"` delegates to the installed
            exact-affine kernel and orders stored operands by exact affine value,
            right extension, exact slope, and stable stored index; invalid or
            non-finite geometry refuses the query and publishes NaN in all channels.
            `"ordinary"` takes the largest read in the working format, at a
            fraction of the cost, and is adequate where candidate values are
            separated by much more than the format's resolution.

    Returns:
        Tuple of this period's value, marginal value of liquid, and consumption
        policy, each on `liquid_grid`.

    """
    n_cases = len(jump_positions) + 1
    case_starts, case_ends = _case_interval_ranges(
        breakpoints=breakpoints,
        jump_positions=jump_positions,
        last_interval=coh_slopes.shape[0] - 1,
    )

    # The expected marginal already carries `dR/ds`, so the Euler inversion reads
    # it directly. The continuation does not depend on the current-period jump, so
    # the same consumption schedule serves every subsidy case.
    consumption = _invert_euler_over_savings(
        cont_marginal=cont_marginal,
        discount_factor=discount_factor,
        preferences=preferences,
    )
    coh_endog = consumption + savings_grid
    interp_value = preferences.utility(consumption) + discount_factor * cont_value
    degenerate = _degenerate_inversion(marginal=cont_marginal, consumption=consumption)
    grid_interval = jnp.searchsorted(breakpoints, liquid_grid, side="right")

    parts = _CandidateParts()
    for case, (start, end) in enumerate(zip(case_starts, case_ends, strict=True)):
        case_grid_interval = jnp.clip(grid_interval, start, end)
        coh_case_grid = (
            coh_slopes[case_grid_interval] * liquid_grid
            + coh_intercepts[case_grid_interval]
        )
        liquid_endog = _invert_coh_with_linear_extension(
            coh_endog=coh_endog,
            coh_case_grid=coh_case_grid,
            liquid_grid=liquid_grid,
            edge_slopes=(
                coh_slopes[case_grid_interval[0]],
                coh_slopes[case_grid_interval[-1]],
            ),
        )
        endog_interval = jnp.clip(
            jnp.searchsorted(breakpoints, liquid_endog, side="right"), start, end
        )
        marginal_endog = coh_slopes[endog_interval] * preferences.marginal_utility(
            consumption
        )
        # The first case opens at the lower grid edge and the last closes at the
        # upper edge; interior case edges are the jump coordinates, gathered at the
        # (possibly per-cell traced) breakpoints `start - 1` and `end`.
        lower = -jnp.inf if case == 0 else breakpoints[start - 1]
        upper = jnp.inf if case == n_cases - 1 else breakpoints[end]
        in_case_range = (liquid_grid >= lower) & (liquid_grid < upper)
        interior = mask_dead_candidates(
            endog_grid=liquid_endog,
            value=interp_value,
            policy=consumption,
            marginal=marginal_endog,
            valid=~degenerate,
        )
        segment = segment_ids_from_folds(endog_grid=interior[0])
        next_segment = _next_segment_id(segment=segment)
        case_parts = _CandidateParts(
            endog=(interior[0],),
            value=(interior[1],),
            policy=(interior[2],),
            marginal=(interior[3],),
            segment=(segment,),
            saving=(
                (jnp.where(degenerate, jnp.nan, savings_grid),) if retain_query else ()
            ),
        )

        # Both finite savings endpoints compete over this case's liquid range.
        case_parts = case_parts + _savings_endpoint_corners(
            endog_grid=liquid_grid,
            coh=coh_case_grid,
            savings_grid=savings_grid,
            continuation_at_savings=cont_value,
            preferences=preferences,
            discount_factor=discount_factor,
            coh_slope=coh_slopes[case_grid_interval],
            valid=in_case_range,
            first_segment=next_segment,
            retain_saving=retain_query,
        )
        parts = parts + _case_envelope_on_nodes(
            candidates=case_parts,
            liquid_grid=liquid_grid,
            in_case_range=in_case_range,
            arithmetic=arithmetic,
        )
        parts = parts + _CandidateParts(
            segment=(jnp.full_like(liquid_grid, float(case)),)
        )

    # Save-to-cliff point candidates: the continuation's one-sided values at
    # the child cliffs' savings targets, offered at every liquid grid point.
    # The continuation is interval-independent here, so the extra values
    # broadcast across the intervals for the shared point-candidate builder.
    points = None
    if extra_savings is not None and extra_cont_value is not None:
        cliff = _savings_node_point_candidates(
            liquid_grid=liquid_grid,
            savings_grid=extra_savings,
            cont_value=jnp.broadcast_to(
                extra_cont_value[None, :],
                (coh_slopes.shape[0], extra_cont_value.shape[0]),
            ),
            cont_marginal=None,
            discount_factor=discount_factor,
            preferences=preferences,
            coh_slopes=coh_slopes,
            coh_intercepts=coh_intercepts,
            breakpoints=breakpoints,
            coh_grid=None,
            segment_base=float(n_cases),
            retain_query=retain_query,
        )
        points = _CandidateParts(
            endog=(cliff[0],),
            value=(cliff[1],),
            policy=(cliff[2],),
            marginal=(cliff[3],),
            segment=(cliff[4],),
            saving=(cliff[5],) if retain_query else (),
        )

    value, policy, marginal, *saving = _envelope_on_nodes(
        candidates=parts, liquid_grid=liquid_grid, arithmetic=arithmetic, points=points
    )
    if retain_query:
        value, marginal, policy = _publish_no_action_carry(
            value=value,
            marginal=marginal,
            policy=policy,
            coh=coh_slopes[grid_interval] * liquid_grid + coh_intercepts[grid_interval],
            lowest_savings=savings_grid[0],
            lowest_feasible_savings=_lowest_feasible_savings(
                savings_grid=savings_grid, continuation=cont_value
            ),
        )
        return _single_row_nbegm_query_step(
            value=value,
            marginal=marginal,
            policy=policy,
            query_data=_make_nbegm_query_data(
                value=value,
                marginal=marginal,
                policy=policy,
                savings=saving[0],
                floor_used=savings_grid[0],
                liquid_grid=liquid_grid,
                # Only a jump separates two nodes; the value has no gap at a kink.
                breakpoints=jnp.stack([breakpoints[p] for p in jump_positions]),
                corner_continuation=jnp.broadcast_to(cont_value[0], coh_slopes.shape),
            ),
        )

    return _publish_no_action_carry(
        value=value,
        marginal=marginal,
        policy=policy,
        coh=coh_slopes[grid_interval] * liquid_grid + coh_intercepts[grid_interval],
        lowest_savings=savings_grid[0],
        lowest_feasible_savings=_lowest_feasible_savings(
            savings_grid=savings_grid, continuation=cont_value
        ),
    )


def _flat_interval_indices(
    *, flat_interval_mask: tuple[bool, ...] | None, n_intervals: int
) -> tuple[int, ...]:
    """Return the indices of the hard-constraint (slope-0) floor intervals."""
    if flat_interval_mask is None:
        return ()
    return tuple(i for i in range(n_intervals) if flat_interval_mask[i])


@overload
def _floor_optimum(
    *,
    floor_coh: ScalarFloat,
    next_liquid_grid: Float1D,
    next_value: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    savings_grid: Float1D,
    next_liquid: Float1D,
    n_dense: int = 512,
    retain_savings: Literal[False] = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[ScalarFloat, ScalarFloat], NBEGMChildReads]: ...


@overload
def _floor_optimum(
    *,
    floor_coh: ScalarFloat,
    next_liquid_grid: Float1D,
    next_value: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    savings_grid: Float1D,
    next_liquid: Float1D,
    n_dense: int = 512,
    retain_savings: Literal[True],
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[ScalarFloat, ScalarFloat, ScalarFloat], NBEGMChildReads]: ...


@overload
def _floor_optimum(
    *,
    floor_coh: ScalarFloat,
    next_liquid_grid: Float1D,
    next_value: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    savings_grid: Float1D,
    next_liquid: Float1D,
    n_dense: int = 512,
    retain_savings: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[
    tuple[ScalarFloat, ScalarFloat] | tuple[ScalarFloat, ScalarFloat, ScalarFloat],
    NBEGMChildReads,
]: ...


def _floor_optimum(
    *,
    floor_coh: ScalarFloat,
    next_liquid_grid: Float1D,
    next_value: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    savings_grid: Float1D,
    next_liquid: Float1D,
    n_dense: int = 512,
    retain_savings: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[
    tuple[ScalarFloat, ScalarFloat] | tuple[ScalarFloat, ScalarFloat, ScalarFloat],
    NBEGMChildReads,
]:
    """Find the value and policy at a fixed floor cash-on-hand by a dense search.

    Where the floor binds, cash-on-hand equals `floor_coh` for every liquid, so the
    value is the single-point Bellman max over consumption. A dense consumption
    search evaluates it directly — convention-free and robust to a recurring flat
    continuation, where the Euler inversion is degenerate. The search saves what it
    does not consume, so it reads the regime's own law at those savings levels.
    """
    reads: NBEGMChildReads = ()
    if retain_savings or continuation_read is not None:
        fractions = jnp.linspace(1e-4, 1.0, n_dense)
        consumption = fractions * floor_coh
        candidate_savings = floor_coh - consumption
        live = (
            (candidate_savings >= savings_grid[0])
            & (consumption > 0.0)
            & jnp.isfinite(candidate_savings)
        )
        landing = _law_at_savings(
            savings=jnp.where(live, candidate_savings, savings_grid[0]),
            savings_grid=savings_grid,
            next_liquid=next_liquid,
        )
        if continuation_read is None:
            continuation = _interp_continuation_value(
                query=landing, grid=next_liquid_grid, value=next_value
            )
        else:
            continuation, _unused_marginal, read = continuation_read(
                candidate_savings, live
            )
            reads = (*reads, read)
        values = (
            preferences.utility(jnp.where(live, consumption, 1.0))
            + discount_factor * continuation
        )

        values = jnp.where(live, values, -jnp.inf)
        best = jnp.argmax(values)
        if not retain_savings:
            return (values[best], consumption[best]), reads
        return (
            (
                values[best],
                consumption[best],
                jnp.where(live[best], candidate_savings[best], jnp.nan),
            )
        ), reads
    fractions = jnp.linspace(1e-4, 1.0, n_dense)
    consumption = fractions * floor_coh
    landing = _law_at_savings(
        savings=floor_coh - consumption,
        savings_grid=savings_grid,
        next_liquid=next_liquid,
    )
    value = preferences.utility(
        consumption
    ) + discount_factor * _interp_continuation_value(
        query=landing,
        grid=next_liquid_grid,
        value=next_value,
    )
    best = jnp.argmax(value)
    return (value[best], consumption[best]), reads


@overload
def nbegm_discrete_envelope_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences | tuple[Preferences, ...],
    next_liquid: Float1D,
    marginal_return: Float1D,
    choices: tuple[frozendict[str, Float1D], ...],
    taste_shock_scale: float = 0.0,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: Literal[False] = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[Float1D, Float1D, Float1D, IntND], NBEGMChildReads]: ...


@overload
def nbegm_discrete_envelope_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences | tuple[Preferences, ...],
    next_liquid: Float1D,
    marginal_return: Float1D,
    choices: tuple[frozendict[str, Float1D], ...],
    taste_shock_scale: float = 0.0,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: Literal[True],
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[_NBEGMDiscreteQueryStep, NBEGMChildReads]: ...


@overload
def nbegm_discrete_envelope_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences | tuple[Preferences, ...],
    next_liquid: Float1D,
    marginal_return: Float1D,
    choices: tuple[frozendict[str, Float1D], ...],
    taste_shock_scale: float = 0.0,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[
    tuple[Float1D, Float1D, Float1D, IntND] | _NBEGMDiscreteQueryStep, NBEGMChildReads
]: ...


def nbegm_discrete_envelope_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences | tuple[Preferences, ...],
    next_liquid: Float1D,
    marginal_return: Float1D,
    choices: tuple[frozendict[str, Float1D], ...],
    taste_shock_scale: float = 0.0,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[
    tuple[Float1D, Float1D, Float1D, IntND] | _NBEGMDiscreteQueryStep, NBEGMChildReads
]:
    """Compose per-discrete-choice NBEGM solves into a discrete upper envelope.

    Each discrete choice (e.g. buy private insurance or not) shifts cash-on-hand
    differently. NBEGM solves the continuous consumption/savings subproblem inside
    each branch; the discrete choice is then taken by the upper envelope over the
    branch values — the `NBEGM ∘ DC-EGM` composition with the discrete envelope
    outside.

    - With no taste shocks (`taste_shock_scale == 0`) the envelope is the hard
      maximum, so by Danskin's theorem the winning branch's marginal value and
      policy carry through.
    - With an EV1 taste-shock scale the smoothed value is the scaled logsum and the
      smoothed marginal is the choice-probability-weighted branch marginal; the
      reported policy and choice are the modal branch's.

    Args:
        next_value: Next period's value on `next_liquid_grid`.
        next_marginal: Next period's marginal value of liquid on
            `next_liquid_grid`.
        liquid_grid: Regular liquid-state grid (ascending). This period's value,
            marginal, and policy are published on it.
        next_liquid_grid: The same state's grid in the *next* period (ascending);
            the abscissae `next_value` and `next_marginal` are tabulated on. Equal
            to `liquid_grid` unless the liquid state is an `AgeSpecializedGrid`.
        savings_grid: Post-decision savings grid `s = coh - consumption` (>= 0).
        discount_factor: Discount factor.
        preferences: The regime's felicity, its marginal, and its inverse
            marginal, each a callable of one array.
        next_liquid: The regime's own law of motion evaluated at each savings
            node — where a given level of savings lands next period.
        marginal_return: That law's derivative with respect to savings, same
            shape. How the landing point moves when savings move, which is
            the factor the Euler equation discounts the continuation marginal
            by. For the conventional law this is the gross return everywhere.
        choices: Per-discrete-choice budgets, each a mapping with `coh_slopes`,
            `coh_intercepts`, and `breakpoints` for `nbegm_multi_interval_step`.
        taste_shock_scale: EV1 taste-shock scale; `0` is the hard maximum.
        arithmetic: Which arithmetic decides envelope ownership; see
            `envelope_at_query`. `"certified"` delegates to the installed
            exact-affine kernel and orders stored operands by exact affine value,
            right extension, exact slope, and stable stored index; invalid or
            non-finite geometry refuses the query and publishes NaN in all channels.
            `"ordinary"` takes the largest read in the working format, at a
            fraction of the cost, and is adequate where candidate values are
            separated by much more than the format's resolution.

    Returns:
        Tuple of this period's value, marginal value of liquid, consumption policy,
        and the modal discrete-choice index, each on `liquid_grid`.

    """
    reads: NBEGMChildReads = ()
    values: list[Float1D] = []
    marginals: list[Float1D] = []
    policies: list[Float1D] = []
    query_rows: list[EGMQueryData] = []
    branch_preferences = (
        preferences if isinstance(preferences, tuple) else (preferences,) * len(choices)
    )
    for choice, branch_preference in zip(choices, branch_preferences, strict=True):
        branch, branch_reads = nbegm_multi_interval_step(
            next_value=next_value,
            next_marginal=next_marginal,
            liquid_grid=liquid_grid,
            next_liquid_grid=next_liquid_grid,
            savings_grid=savings_grid,
            discount_factor=discount_factor,
            preferences=branch_preference,
            next_liquid=next_liquid,
            marginal_return=marginal_return,
            coh_slopes=choice["coh_slopes"],
            coh_intercepts=choice["coh_intercepts"],
            breakpoints=choice["breakpoints"],
            arithmetic=arithmetic,
            retain_query=retain_query,
            continuation_read=continuation_read,
        )
        reads = (*reads, *branch_reads)
        value, marginal, policy = branch[:3]
        if retain_query:
            if not isinstance(branch, _NBEGMQueryStep):
                raise TypeError(
                    "A retained NB branch must publish its conditional query record."
                )
            query_rows.append(branch.query_data)
        values.append(value)
        marginals.append(marginal)
        policies.append(policy)

    value_stack = jnp.stack(values)
    marginal_stack = jnp.stack(marginals)
    policy_stack = jnp.stack(policies)
    modal = jnp.argmax(value_stack, axis=0).astype(jnp.int32)
    index = jnp.arange(liquid_grid.shape[0])
    if retain_query:
        # NB's existing family guard excludes EV1; keep conditional native rows
        # before the ordinary hard choice, rather than rebuilding them from it.
        if taste_shock_scale != 0.0:
            raise TypeError(
                "Conditional NB rows require the admitted hard-choice route."
            )
        data = jax.tree.map(lambda *leaves: jnp.stack(leaves), *query_rows)
        data = replace(data, floor_used=data.floor_used[0])
        return _NBEGMDiscreteQueryStep(
            value_stack[modal, index],
            marginal_stack[modal, index],
            policy_stack[modal, index],
            modal,
            value_stack,
            marginal_stack,
            policy_stack,
            data,
        ), reads
    if taste_shock_scale == 0.0:
        return (
            (
                value_stack[modal, index],
                marginal_stack[modal, index],
                policy_stack[modal, index],
                modal,
            )
        ), reads
    scaled = value_stack / taste_shock_scale
    probabilities = jax.nn.softmax(scaled, axis=0)
    smoothed_value = taste_shock_scale * jax.scipy.special.logsumexp(scaled, axis=0)
    smoothed_marginal = jnp.sum(probabilities * marginal_stack, axis=0)
    # Where no branch affords an action every value is `-inf` and the softmax
    # weights are undefined; such a node carries the zero marginal of the
    # infeasible carry.
    no_action = jnp.all(jnp.isneginf(value_stack), axis=0)
    return (
        (
            smoothed_value,
            jnp.where(no_action, 0.0, smoothed_marginal),
            policy_stack[modal, index],
            modal,
        )
    ), reads


@overload
def nbegm_unified_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    jump_mask: tuple[bool, ...],
    equality_owner: EqualityOwner = "otherwise",
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: Literal[False] = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[Float1D, Float1D, Float1D], NBEGMChildReads]: ...


@overload
def nbegm_unified_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    jump_mask: tuple[bool, ...],
    equality_owner: EqualityOwner = "otherwise",
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: Literal[True],
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[_NBEGMQueryStep, NBEGMChildReads]: ...


@overload
def nbegm_unified_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    jump_mask: tuple[bool, ...],
    equality_owner: EqualityOwner = "otherwise",
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep, NBEGMChildReads]: ...


def nbegm_unified_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    coh_slopes: Float1D,
    coh_intercepts: Float1D,
    breakpoints: Float1D,
    jump_mask: tuple[bool, ...],
    equality_owner: EqualityOwner = "otherwise",
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep, NBEGMChildReads]:
    """Solve one period of a mixed jump-and-kink piecewise-affine budget by EGM.

    The breakpoints split the liquid axis into intervals; `jump_mask` marks which
    breakpoints are discontinuities (jumps) versus continuous kinks. The jumps
    partition the axis into cases on each of which cash-on-hand is continuous (kinks
    only); within a case the EGM runs in `coh` space and inverts the case's
    continuous `coh(liquid)` — recovered by clamping the interval index to the
    case's interval range, which is exactly the affine extension of the case's
    segments. Each case reads the continuation jump-aware at every jump and
    competes a boundary-targeting candidate on each side of every jump plus the hard
    borrowing corner by the branch-aware upper envelope. Each liquid node takes the
    envelope of the case that owns it.
    The pure-kink (no jump) and pure-jump (slope-1) budgets are special cases.
    Coincident breakpoints form one group (see `_case_interval_ranges` and
    `_neighbouring_breakpoints`): which of them carries the jump does not matter.

    Args:
        next_value: Next period's value on `next_liquid_grid`.
        next_marginal: Next period's marginal value of liquid on
            `next_liquid_grid`.
        liquid_grid: Regular liquid-state grid (ascending). This period's value,
            marginal, and policy are published on it.
        next_liquid_grid: The same state's grid in the *next* period (ascending);
            the abscissae `next_value` and `next_marginal` are tabulated on. Equal
            to `liquid_grid` unless the liquid state is an `AgeSpecializedGrid`.
        savings_grid: Post-decision savings grid `s = coh - consumption` (>= 0).
        discount_factor: Discount factor.
        preferences: The regime's felicity, its marginal, and its inverse
            marginal, each a callable of one array.
        next_liquid: The regime's own law of motion evaluated at each savings
            node — where a given level of savings lands next period.
        marginal_return: That law's derivative with respect to savings, same
            shape. How the landing point moves when savings move, which is
            the factor the Euler equation discounts the continuation marginal
            by. For the conventional law this is the gross return everywhere.
        coh_slopes: Per-interval cash-on-hand slope in liquid, length N+1.
        coh_intercepts: Per-interval cash-on-hand intercept, length N+1.
        breakpoints: Sorted ascending liquid breakpoints, length N.
        jump_mask: Static per-breakpoint flag, length N, `True` for a jump.
        equality_owner: Side owning each exact jump point (`when` or `otherwise`).
        arithmetic: Which arithmetic decides envelope ownership; see
            `envelope_at_query`. `"certified"` delegates to the installed
            exact-affine kernel and orders stored operands by exact affine value,
            right extension, exact slope, and stable stored index; invalid or
            non-finite geometry refuses the query and publishes NaN in all channels.
            `"ordinary"` takes the largest read in the working format, at a
            fraction of the cost, and is adequate where candidate values are
            separated by much more than the format's resolution.

    Returns:
        Tuple of this period's value, marginal value of liquid, and consumption
        policy, each on `liquid_grid`.

    """
    reads: NBEGMChildReads = ()
    n_breakpoints = breakpoints.shape[0]
    jump_positions = tuple(j for j in range(n_breakpoints) if jump_mask[j])
    n_cases = len(jump_positions) + 1
    jump_breakpoints = (
        breakpoints[jnp.asarray(jump_positions)]
        if jump_positions
        else jnp.zeros((0,), dtype=breakpoints.dtype)
    )
    case_starts, case_ends = _case_interval_ranges(
        breakpoints=breakpoints,
        jump_positions=jump_positions,
        last_interval=coh_slopes.shape[0] - 1,
    )

    if continuation_read is None:
        value_next = _jump_aware_interp(
            query=next_liquid,
            grid=next_liquid_grid,
            values=next_value,
            breakpoints=jump_breakpoints,
            equality_owner=equality_owner,
        )
        marginal_next = _marginal_with_edge_slope(
            query=next_liquid,
            grid=next_liquid_grid,
            values=next_value,
            marginal=_jump_aware_interp(
                query=next_liquid,
                grid=next_liquid_grid,
                values=next_marginal,
                breakpoints=jump_breakpoints,
                equality_owner=equality_owner,
            ),
            jumps=jump_breakpoints,
            equality_owner=equality_owner,
        )
    else:
        value_next, marginal_next = next_value, next_marginal

    consumption = preferences.inverse_marginal_utility(
        discount_factor * marginal_return * marginal_next
    )
    degenerate = _degenerate_inversion(marginal=marginal_next, consumption=consumption)
    coh_endog = consumption + savings_grid
    interp_value = preferences.utility(consumption) + discount_factor * value_next

    grid_interval = jnp.searchsorted(breakpoints, liquid_grid, side="right")

    last_node, last_node_reads = _savings_to_last_node(
        next_value=next_value,
        next_liquid_grid=next_liquid_grid,
        savings_grid=savings_grid,
        next_liquid=next_liquid,
        continuation_read=continuation_read,
    )
    reads = (*reads, *last_node_reads)

    parts = _CandidateParts()
    for case, (start, end) in enumerate(zip(case_starts, case_ends, strict=True)):
        case_grid_interval = jnp.clip(grid_interval, start, end)
        coh_case_grid = (
            coh_slopes[case_grid_interval] * liquid_grid
            + coh_intercepts[case_grid_interval]
        )
        liquid_endog = _invert_coh_with_linear_extension(
            coh_endog=coh_endog,
            coh_case_grid=coh_case_grid,
            liquid_grid=liquid_grid,
            edge_slopes=(
                coh_slopes[case_grid_interval[0]],
                coh_slopes[case_grid_interval[-1]],
            ),
        )
        endog_interval = jnp.clip(
            jnp.searchsorted(breakpoints, liquid_endog, side="right"), start, end
        )
        marginal_endog = coh_slopes[endog_interval] * preferences.marginal_utility(
            consumption
        )
        lower = -jnp.inf if case == 0 else breakpoints[start - 1]
        upper = jnp.inf if case == n_cases - 1 else breakpoints[end]
        in_case_range = (liquid_grid >= lower) & (liquid_grid < upper)
        interior = mask_dead_candidates(
            endog_grid=liquid_endog,
            value=interp_value,
            policy=consumption,
            marginal=marginal_endog,
            valid=~degenerate,
        )
        segment = segment_ids_from_folds(endog_grid=interior[0])
        next_segment = _next_segment_id(segment=segment)
        case_parts = _CandidateParts(
            endog=(interior[0],),
            value=(interior[1],),
            policy=(interior[2],),
            marginal=(interior[3],),
            segment=(segment,),
            saving=(
                (jnp.where(degenerate, jnp.nan, savings_grid),) if retain_query else ()
            ),
        )

        # Both finite savings endpoints compete over this case's liquid range.
        endpoint_corners = _savings_endpoint_corners(
            endog_grid=liquid_grid,
            coh=coh_case_grid,
            savings_grid=savings_grid,
            continuation_at_savings=value_next,
            preferences=preferences,
            discount_factor=discount_factor,
            coh_slope=coh_slopes[case_grid_interval],
            valid=in_case_range,
            first_segment=next_segment,
            last_node=last_node,
            retain_saving=retain_query,
        )
        case_parts = case_parts + endpoint_corners
        n_endpoint_segments = len(endpoint_corners.segment)

        # Boundary-targeting at each jump: save to land on either side of it for
        # whichever continuation pays more, consuming this case's cash-on-hand.
        n_boundary_branches = 0
        for jump_idx in jump_positions:
            cliff = breakpoints[jump_idx]
            # Bound each one-sided continuation read to the segment between this
            # cliff and its neighbour, so close cliffs don't bridge. A kink
            # is no cliff: the value has no gap there.
            prev_limit, next_limit = _neighbouring_breakpoints(
                breakpoints=jump_breakpoints,
                cut=cliff,
                below=liquid_grid[0] - 1.0,
                above=liquid_grid[-1] + 1.0,
            )
            for side in ("below", "above"):
                kink, kink_reads = _boundary_targeting_coh(
                    liquid_grid=liquid_grid,
                    next_liquid_grid=next_liquid_grid,
                    coh_case_grid=coh_case_grid,
                    next_value=next_value,
                    discount_factor=discount_factor,
                    preferences=preferences,
                    savings_grid=savings_grid,
                    next_liquid=next_liquid,
                    asset_limit=cliff,
                    prev_limit=prev_limit,
                    next_limit=next_limit,
                    equality_owner=equality_owner,
                    side=side,
                    retain_savings=retain_query,
                    continuation_read=continuation_read,
                    coh_slope=coh_slopes[case_grid_interval],
                    valid=in_case_range,
                )
                reads = (*reads, *kink_reads)
                case_parts = case_parts + _CandidateParts(
                    endog=(kink[0],),
                    value=(kink[1],),
                    policy=(kink[2],),
                    marginal=(kink[3],),
                    saving=(
                        (_required_nbegm_boundary_savings(result=kink),)
                        if retain_query
                        else ()
                    ),
                    segment=(
                        jnp.where(
                            jnp.isnan(kink[0]),
                            jnp.nan,
                            next_segment
                            + float(n_endpoint_segments)
                            + float(n_boundary_branches),
                        ),
                    ),
                )
                n_boundary_branches += 1

        parts = parts + _case_envelope_on_nodes(
            candidates=case_parts,
            liquid_grid=liquid_grid,
            in_case_range=in_case_range,
            arithmetic=arithmetic,
        )

    # The jumps split the nodes between the cases, each owning its lower jump.
    case_of_node = jnp.searchsorted(jump_breakpoints, liquid_grid, side="right")
    value, policy, marginal = (
        _owning_case_channel(channel=channel, case_of_node=case_of_node)
        for channel in (parts.value, parts.policy, parts.marginal)
    )
    if retain_query:
        saving = _owning_case_channel(channel=parts.saving, case_of_node=case_of_node)
        value, marginal, policy = _publish_no_action_carry(
            value=value,
            marginal=marginal,
            policy=policy,
            coh=coh_slopes[grid_interval] * liquid_grid + coh_intercepts[grid_interval],
            lowest_savings=savings_grid[0],
            lowest_feasible_savings=_lowest_feasible_savings(
                savings_grid=savings_grid, continuation=value_next
            ),
        )
        return _single_row_nbegm_query_step(
            value=value,
            marginal=marginal,
            policy=policy,
            query_data=_make_nbegm_query_data(
                value=value,
                marginal=marginal,
                policy=policy,
                savings=saving,
                floor_used=savings_grid[0],
                liquid_grid=liquid_grid,
                # Only a jump separates two nodes; the value has no gap at a kink.
                breakpoints=jump_breakpoints if jump_positions else breakpoints,
                corner_continuation=jnp.broadcast_to(value_next[0], coh_slopes.shape),
            ),
        ), reads

    return _publish_no_action_carry(
        value=value,
        marginal=marginal,
        policy=policy,
        coh=coh_slopes[grid_interval] * liquid_grid + coh_intercepts[grid_interval],
        lowest_savings=savings_grid[0],
        lowest_feasible_savings=_lowest_feasible_savings(
            savings_grid=savings_grid, continuation=value_next
        ),
    ), reads


@overload
def _boundary_targeting_coh(
    *,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    coh_case_grid: Float1D,
    next_value: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    savings_grid: Float1D,
    next_liquid: Float1D,
    asset_limit: ScalarFloat,
    prev_limit: ScalarFloat,
    next_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    side: Literal["below", "above"],
    retain_savings: Literal[False] = False,
    continuation_read: NBEGMContinuationRead | None = None,
    coh_slope: Float1D,
    valid: BoolND,
) -> tuple[tuple[Float1D, Float1D, Float1D, Float1D], NBEGMChildReads]: ...


@overload
def _boundary_targeting_coh(
    *,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    coh_case_grid: Float1D,
    next_value: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    savings_grid: Float1D,
    next_liquid: Float1D,
    asset_limit: ScalarFloat,
    prev_limit: ScalarFloat,
    next_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    side: Literal["below", "above"],
    retain_savings: Literal[True],
    continuation_read: NBEGMContinuationRead | None = None,
    coh_slope: Float1D,
    valid: BoolND,
) -> tuple[tuple[Float1D, Float1D, Float1D, Float1D, Float1D], NBEGMChildReads]: ...


@overload
def _boundary_targeting_coh(
    *,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    coh_case_grid: Float1D,
    next_value: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    savings_grid: Float1D,
    next_liquid: Float1D,
    asset_limit: ScalarFloat,
    prev_limit: ScalarFloat,
    next_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    side: Literal["below", "above"],
    retain_savings: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
    coh_slope: Float1D,
    valid: BoolND,
) -> tuple[
    tuple[Float1D, Float1D, Float1D, Float1D]
    | tuple[Float1D, Float1D, Float1D, Float1D, Float1D],
    NBEGMChildReads,
]: ...


def _boundary_targeting_coh(
    *,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    coh_case_grid: Float1D,
    next_value: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    savings_grid: Float1D,
    next_liquid: Float1D,
    asset_limit: ScalarFloat,
    prev_limit: ScalarFloat,
    next_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    side: Literal["below", "above"],
    retain_savings: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
    coh_slope: Float1D,
    valid: BoolND,
) -> tuple[
    tuple[Float1D, Float1D, Float1D, Float1D]
    | tuple[Float1D, Float1D, Float1D, Float1D, Float1D],
    NBEGMChildReads,
]:
    """Save to land next-period liquid on one chosen side of a cliff.

    The case's cash-on-hand `coh_case_grid` funds consumption `coh - s_kink`, where
    `s_kink` lands next-period liquid on `side` of the cliff, paired with that
    side's continuation so policy and value stay consistent:

    - `side="below"` targets the cliff from underneath;
    - `side="above"` targets it from over the top.

    Each branch aims at the nearest liquid its side can actually hold: the exact
    cliff where that side owns equality, and one ulp past it where the other side
    does. Which side pays more depends on the direction of the continuation's jump,
    a property of the model, so both are offered and the envelope decides. Each
    one-sided continuation reads only nodes between the neighbouring breakpoints,
    so with cliffs close together it does not bridge the neighbouring jump.
    """
    reads: NBEGMChildReads = ()
    start = _start_of_upper_side(
        grid=next_liquid_grid,
        values=next_value,
        limit=asset_limit,
        equality_owner=equality_owner,
    )
    target = -next_liquid_above(-start) if side == "below" else start
    if continuation_read is None:
        if equality_owner == "when":
            prev_limit = next_liquid_above(prev_limit)
            next_limit = next_liquid_above(next_limit)
        value_at_target = (
            _bounded_limit_below(
                grid=next_liquid_grid,
                values=next_value,
                limit=start,
                prev_limit=prev_limit,
                n=next_liquid_grid.shape[0],
            )
            if side == "below"
            else _bounded_limit_above(
                grid=next_liquid_grid,
                values=next_value,
                limit=start,
                next_limit=next_limit,
                n=next_liquid_grid.shape[0],
            )
        )
        # Below the first node a side limit is only the first node's value, while the
        # Euler candidates are read off the edge segment's line. A line that falls
        # across a jump between the first two nodes would exceed that value.
        edge_value, _unused_slope = _read_below_grid(
            query=target, grid=next_liquid_grid, values=next_value
        )
        value_at_target = jnp.where(
            target < next_liquid_grid[0],
            jnp.minimum(edge_value, value_at_target),
            value_at_target,
        )
    s_kink = _savings_reaching(
        target=target, savings_grid=savings_grid, next_liquid=next_liquid, side=side
    )
    if continuation_read is not None:
        value_at_target, _unused_marginal, read = continuation_read(
            s_kink, jnp.isfinite(s_kink) & (s_kink >= savings_grid[0])
        )
        reads = (*reads, read)
    kink_consumption = coh_case_grid - s_kink
    kink_value = (
        preferences.utility(kink_consumption) + discount_factor * value_at_target
    )
    # The targeted saving is fixed to the cliff, so consumption moves with the
    # case's affine cash-on-hand: `dc/da = coh_slope`, and the marginal value of
    # liquid is `coh_slope * u'(c)`, matching the interior and corner
    # candidates.
    kink_marginal = coh_slope * preferences.marginal_utility(kink_consumption)
    kink_valid = valid & affords_an_action(kink_consumption) & (jnp.isfinite(s_kink))
    if retain_savings:
        result = mask_dead_candidates(
            endog_grid=liquid_grid,
            value=kink_value,
            policy=kink_consumption,
            marginal=kink_marginal,
            valid=kink_valid,
        )
        return ((*result, jnp.where(kink_valid, s_kink, jnp.nan))), reads

    return mask_dead_candidates(
        endog_grid=liquid_grid,
        value=kink_value,
        policy=kink_consumption,
        marginal=kink_marginal,
        valid=kink_valid,
    ), reads


@overload
def nbegm_recurring_jump_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    subsidy_levels: Float1D,
    jump_breakpoints: Float1D,
    equality_owner: EqualityOwner = "otherwise",
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: Literal[False] = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[Float1D, Float1D, Float1D], NBEGMChildReads]: ...


@overload
def nbegm_recurring_jump_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    subsidy_levels: Float1D,
    jump_breakpoints: Float1D,
    equality_owner: EqualityOwner = "otherwise",
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: Literal[True],
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[_NBEGMQueryStep, NBEGMChildReads]: ...


@overload
def nbegm_recurring_jump_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    subsidy_levels: Float1D,
    jump_breakpoints: Float1D,
    equality_owner: EqualityOwner = "otherwise",
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep, NBEGMChildReads]: ...


def nbegm_recurring_jump_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    subsidy_levels: Float1D,
    jump_breakpoints: Float1D,
    equality_owner: EqualityOwner = "otherwise",
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep, NBEGMChildReads]:
    """Solve one period of an N-cliff budget with a recurring jumped continuation.

    The N-cliff generalization of the binary `nbegm_one_asset_step`. Each of the
    N+1 subsidy levels is a case whose budget is smooth; its 1-D EGM reads the
    continuation jump-aware at every cliff (no bridging across a value jump) and
    competes, on each side of every cliff, a boundary-targeting candidate that
    saves to land next-period liquid there for that side's continuation. A case's
    candidates merge by the branch-aware upper envelope, and each liquid node takes
    the envelope of the case that owns it, so the solve is exact through every
    recurring jump, not only at a terminal-adjacent period.

    Args:
        next_value: Next period's value on `next_liquid_grid`.
        next_marginal: Next period's marginal value of liquid on
            `next_liquid_grid`.
        liquid_grid: Regular liquid-state grid (ascending). This period's value,
            marginal, and policy are published on it.
        next_liquid_grid: The same state's grid in the *next* period (ascending);
            the abscissae `next_value` and `next_marginal` are tabulated on. Equal
            to `liquid_grid` unless the liquid state is an `AgeSpecializedGrid`.
        savings_grid: Post-decision savings grid `s = coh - consumption` (>= 0).
        discount_factor: Discount factor.
        preferences: The regime's felicity, its marginal, and its inverse
            marginal, each a callable of one array.
        next_liquid: The regime's own law of motion evaluated at each savings
            node — where a given level of savings lands next period.
        marginal_return: That law's derivative with respect to savings, same
            shape. How the landing point moves when savings move, which is
            the factor the Euler equation discounts the continuation marginal
            by. For the conventional law this is the gross return everywhere.
        subsidy_levels: Additive subsidy per case, length N+1, in liquid order.
        jump_breakpoints: Sorted ascending liquid cliffs, length N.
        equality_owner: Side owning each exact cliff point (`when` or `otherwise`).
        arithmetic: Which arithmetic decides envelope ownership; see
            `envelope_at_query`. `"certified"` delegates to the installed
            exact-affine kernel and orders stored operands by exact affine value,
            right extension, exact slope, and stable stored index; invalid or
            non-finite geometry refuses the query and publishes NaN in all channels.
            `"ordinary"` takes the largest read in the working format, at a
            fraction of the cost, and is adequate where candidate values are
            separated by much more than the format's resolution.

    Returns:
        Tuple of this period's value, marginal value of liquid, and consumption
        policy, each on `liquid_grid`.

    """
    reads: NBEGMChildReads = ()
    lower_edges = jnp.concatenate(
        [jnp.asarray([-jnp.inf], dtype=liquid_grid.dtype), jump_breakpoints]
    )
    upper_edges = jnp.concatenate(
        [jump_breakpoints, jnp.asarray([jnp.inf], dtype=liquid_grid.dtype)]
    )
    n_cases = subsidy_levels.shape[0]

    parts = _CandidateParts()
    for k in range(n_cases):
        case_parts, case_reads = _recurring_jump_case(
            next_value=next_value,
            next_marginal=next_marginal,
            liquid_grid=liquid_grid,
            next_liquid_grid=next_liquid_grid,
            savings_grid=savings_grid,
            discount_factor=discount_factor,
            preferences=preferences,
            next_liquid=next_liquid,
            marginal_return=marginal_return,
            subsidy=subsidy_levels[k],
            jump_breakpoints=jump_breakpoints,
            equality_owner=equality_owner,
            retain_query=retain_query,
            continuation_read=continuation_read,
        )
        reads = (*reads, *case_reads)
        parts = parts + _case_envelope_on_nodes(
            candidates=case_parts,
            liquid_grid=liquid_grid,
            in_case_range=(liquid_grid >= lower_edges[k])
            & (liquid_grid < upper_edges[k]),
            arithmetic=arithmetic,
        )

    # The jumps split the nodes between the cases, each owning its lower jump.
    case_of_node = jnp.searchsorted(jump_breakpoints, liquid_grid, side="right")
    value, policy, marginal = (
        _owning_case_channel(channel=channel, case_of_node=case_of_node)
        for channel in (parts.value, parts.policy, parts.marginal)
    )
    value_next = (
        _jump_aware_interp(
            query=next_liquid,
            grid=next_liquid_grid,
            values=next_value,
            breakpoints=jump_breakpoints,
            equality_owner=equality_owner,
        )
        if continuation_read is None
        else next_value
    )
    lowest_feasible_savings = _lowest_feasible_savings(
        savings_grid=savings_grid, continuation=value_next
    )
    if retain_query:
        saving = _owning_case_channel(channel=parts.saving, case_of_node=case_of_node)
        value, marginal, policy = _publish_no_action_carry(
            value=value,
            marginal=marginal,
            policy=policy,
            coh=liquid_grid + subsidy_levels[case_of_node],
            lowest_savings=savings_grid[0],
            lowest_feasible_savings=lowest_feasible_savings,
        )
        return _single_row_nbegm_query_step(
            value=value,
            marginal=marginal,
            policy=policy,
            query_data=_make_nbegm_query_data(
                value=value,
                marginal=marginal,
                policy=policy,
                savings=saving,
                floor_used=savings_grid[0],
                liquid_grid=liquid_grid,
                breakpoints=jump_breakpoints,
                corner_continuation=jnp.full((n_cases,), value_next[0]),
            ),
        ), reads

    return _publish_no_action_carry(
        value=value,
        marginal=marginal,
        policy=policy,
        coh=liquid_grid + subsidy_levels[case_of_node],
        lowest_savings=savings_grid[0],
        lowest_feasible_savings=lowest_feasible_savings,
    ), reads


def _recurring_jump_case(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    subsidy: ScalarFloat | float,
    jump_breakpoints: Float1D,
    equality_owner: EqualityOwner,
    retain_query: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[_CandidateParts, NBEGMChildReads]:
    """Build one subsidy case's candidate path: Euler, per-cliff target, s=0 corner.

    `coh = liquid + subsidy`, so the endogenous liquid recovered from the Euler
    inversion is `consumption + savings - subsidy`. The continuation is read
    jump-aware at every cliff. A jumped continuation is nonconcave, so the case
    contributes, beyond the Euler path, a boundary-targeting candidate on each side
    of every cliff and the hard borrowing corner, all over the liquid grid.
    """
    reads: NBEGMChildReads = ()
    if continuation_read is None:
        value_next = _jump_aware_interp(
            query=next_liquid,
            grid=next_liquid_grid,
            values=next_value,
            breakpoints=jump_breakpoints,
            equality_owner=equality_owner,
        )
        marginal_next = _marginal_with_edge_slope(
            query=next_liquid,
            grid=next_liquid_grid,
            values=next_value,
            marginal=_jump_aware_interp(
                query=next_liquid,
                grid=next_liquid_grid,
                values=next_marginal,
                breakpoints=jump_breakpoints,
                equality_owner=equality_owner,
            ),
            jumps=jump_breakpoints,
            equality_owner=equality_owner,
        )
    else:
        value_next, marginal_next = next_value, next_marginal

    consumption = preferences.inverse_marginal_utility(
        discount_factor * marginal_return * marginal_next
    )
    liquid_endog = jnp.where(
        _degenerate_inversion(marginal=marginal_next, consumption=consumption),
        jnp.nan,
        consumption + savings_grid - subsidy,
    )
    value_endog = preferences.utility(consumption) + discount_factor * value_next
    marginal_endog = preferences.marginal_utility(consumption)
    interior_segment = segment_ids_from_folds(endog_grid=liquid_endog)
    next_segment = _next_segment_id(segment=interior_segment)

    parts = _CandidateParts(
        endog=(liquid_endog,),
        value=(value_endog,),
        policy=(consumption,),
        marginal=(marginal_endog,),
        segment=(interior_segment,),
        saving=(
            (jnp.where(jnp.isnan(liquid_endog), jnp.nan, savings_grid),)
            if retain_query
            else ()
        ),
    )

    n_cliffs = jump_breakpoints.shape[0]
    n_boundary_branches = 0
    for j in range(n_cliffs):
        cliff = jump_breakpoints[j]
        prev_cliff, next_cliff = _neighbouring_breakpoints(
            breakpoints=jump_breakpoints,
            cut=cliff,
            below=liquid_grid[0] - 1.0,
            above=liquid_grid[-1] + 1.0,
        )
        for side in ("below", "above"):
            kink, kink_reads = _boundary_targeting_branch(
                liquid_grid=liquid_grid,
                next_liquid_grid=next_liquid_grid,
                next_value=next_value,
                discount_factor=discount_factor,
                preferences=preferences,
                savings_grid=savings_grid,
                next_liquid=next_liquid,
                subsidy=subsidy,
                asset_limit=cliff,
                prev_limit=prev_cliff,
                next_limit=next_cliff,
                equality_owner=equality_owner,
                side=side,
                retain_savings=retain_query,
                continuation_read=continuation_read,
            )
            reads = (*reads, *kink_reads)
            parts = parts + _CandidateParts(
                endog=(kink[0],),
                value=(kink[1],),
                policy=(kink[2],),
                marginal=(kink[3],),
                saving=(
                    (_required_nbegm_boundary_savings(result=kink),)
                    if retain_query
                    else ()
                ),
                segment=(
                    jnp.where(
                        jnp.isnan(kink[0]),
                        jnp.nan,
                        next_segment + float(n_boundary_branches),
                    ),
                ),
            )
            n_boundary_branches += 1

    last_node, last_node_reads = _savings_to_last_node(
        next_value=next_value,
        next_liquid_grid=next_liquid_grid,
        savings_grid=savings_grid,
        next_liquid=next_liquid,
        continuation_read=continuation_read,
    )
    reads = (*reads, *last_node_reads)
    parts = parts + _savings_endpoint_corners(
        endog_grid=liquid_grid,
        coh=liquid_grid + subsidy,
        savings_grid=savings_grid,
        continuation_at_savings=value_next,
        preferences=preferences,
        discount_factor=discount_factor,
        coh_slope=None,
        valid=True,
        first_segment=next_segment + float(n_boundary_branches),
        last_node=last_node,
        retain_saving=retain_query,
    )

    return parts, reads


def _jump_aware_interp(
    *,
    query: FloatND,
    grid: Float1D,
    values: Float1D,
    breakpoints: Float1D,
    equality_owner: EqualityOwner,
) -> FloatND:
    """Interpolate `values` on `grid` without bridging the jumps at `breakpoints`.

    The continuation carries a value jump at every cliff. Two split abscissae per
    cliff carry the below-side and above-side values, each linearly extrapolated
    from the two nearest same-side nodes; the owning side's node sits exactly on the
    cliff, and a grid node on the cliff counts as one of that side's nodes. A query
    then interpolates within one side of every cliff and never bridges a
    discontinuity — the N-cliff generalization of `_kink_aware_interp`.
    Below the first node the read continues the edge segment (`_read_below_grid`).
    """
    n = grid.shape[0]
    n_bp = breakpoints.shape[0]
    below_nodes: list[Float1D] = []
    below_values: list[Float1D] = []
    above_nodes: list[Float1D] = []
    above_values: list[Float1D] = []
    for j in range(n_bp):
        limit = breakpoints[j]
        # Bound each side's stencil to the interval between adjacent cliffs, so a
        # one-sided limit never extrapolates across a neighbouring jump.
        prev_limit, next_limit = _neighbouring_breakpoints(
            breakpoints=breakpoints,
            cut=limit,
            below=grid[0] - 1.0,
            above=grid[-1] + 1.0,
        )
        if equality_owner == "when":
            prev_limit = next_liquid_above(prev_limit)
            next_limit = next_liquid_above(next_limit)
        start = _start_of_upper_side(
            grid=grid, values=values, limit=limit, equality_owner=equality_owner
        )
        left_at = _bounded_limit_below(
            grid=grid,
            values=values,
            limit=start,
            prev_limit=prev_limit,
            n=n,
        )
        right_at = _bounded_limit_above(
            grid=grid,
            values=values,
            limit=start,
            next_limit=next_limit,
            n=n,
        )
        below_nodes.append(-next_liquid_above(-start))
        below_values.append(left_at)
        above_nodes.append(start)
        above_values.append(right_at)
    aug_grid = jnp.concatenate([grid, jnp.stack(below_nodes), jnp.stack(above_nodes)])
    aug_values = jnp.concatenate(
        [values, jnp.stack(below_values), jnp.stack(above_values)]
    )
    order = jnp.argsort(aug_grid)
    below, _slope = _read_below_grid(
        query=query,
        grid=grid,
        values=values,
        jumps=breakpoints,
        equality_owner=equality_owner,
    )
    return jnp.where(
        query < grid[0],
        below,
        _interp_feasible_links(
            query=query, grid=aug_grid[order], values=aug_values[order]
        ),
    )


@overload
def nbegm_one_asset_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    subsidy_when: ScalarFloat | float,
    subsidy_otherwise: ScalarFloat | float,
    asset_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: Literal[False] = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[Float1D, Float1D, Float1D], NBEGMChildReads]: ...


@overload
def nbegm_one_asset_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    subsidy_when: ScalarFloat | float,
    subsidy_otherwise: ScalarFloat | float,
    asset_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: Literal[True],
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[_NBEGMQueryStep, NBEGMChildReads]: ...


@overload
def nbegm_one_asset_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    subsidy_when: ScalarFloat | float,
    subsidy_otherwise: ScalarFloat | float,
    asset_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep, NBEGMChildReads]: ...


def nbegm_one_asset_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    subsidy_when: ScalarFloat | float,
    subsidy_otherwise: ScalarFloat | float,
    asset_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[Float1D, Float1D, Float1D] | _NBEGMQueryStep, NBEGMChildReads]:
    """Solve one period of the Medicaid one-asset toy by case-piece EGM.

    Args:
        next_value: Next period's value on `next_liquid_grid`.
        next_marginal: Next period's marginal value of liquid on
            `next_liquid_grid`.
        liquid_grid: Regular liquid-state grid (ascending). This period's value,
            marginal, and policy are published on it.
        next_liquid_grid: The same state's grid in the *next* period (ascending);
            the abscissae `next_value` and `next_marginal` are tabulated on. Equal
            to `liquid_grid` unless the liquid state is an `AgeSpecializedGrid`.
        savings_grid: Post-decision savings grid `s = coh - consumption` (>= 0).
        discount_factor: Discount factor.
        preferences: The regime's felicity, its marginal, and its inverse
            marginal, each a callable of one array.
        next_liquid: The regime's own law of motion evaluated at each savings
            node — where a given level of savings lands next period.
        marginal_return: That law's derivative with respect to savings, same
            shape. How the landing point moves when savings move, which is
            the factor the Euler equation discounts the continuation marginal
            by. For the conventional law this is the gross return everywhere.
        subsidy_when: Subsidy into cash-on-hand where the predicate holds.
        subsidy_otherwise: Subsidy where the predicate fails.
        asset_limit: Medicaid asset limit; the predicate is `liquid < asset_limit`.
        equality_owner: Predicate side owning the exact boundary point.
        arithmetic: Which arithmetic decides envelope ownership; see
            `envelope_at_query`. `"certified"` delegates to the installed
            exact-affine kernel and orders stored operands by exact affine value,
            right extension, exact slope, and stable stored index; invalid or
            non-finite geometry refuses the query and publishes NaN in all channels.
            `"ordinary"` takes the largest read in the working format, at a
            fraction of the cost, and is adequate where candidate values are
            separated by much more than the format's resolution.

    Returns:
        Tuple of this period's value, marginal value of liquid, and consumption
        policy, each on `liquid_grid`.

    """
    reads: NBEGMChildReads = ()
    when_rows, when_rows_reads = _case_step(
        next_value=next_value,
        next_marginal=next_marginal,
        liquid_grid=liquid_grid,
        next_liquid_grid=next_liquid_grid,
        savings_grid=savings_grid,
        discount_factor=discount_factor,
        preferences=preferences,
        next_liquid=next_liquid,
        marginal_return=marginal_return,
        subsidy=subsidy_when,
        asset_limit=asset_limit,
        equality_owner=equality_owner,
        arithmetic=arithmetic,
        retain_query=retain_query,
        continuation_read=continuation_read,
    )
    reads = (*reads, *when_rows_reads)
    otherwise_rows, otherwise_rows_reads = _case_step(
        next_value=next_value,
        next_marginal=next_marginal,
        liquid_grid=liquid_grid,
        next_liquid_grid=next_liquid_grid,
        savings_grid=savings_grid,
        discount_factor=discount_factor,
        preferences=preferences,
        next_liquid=next_liquid,
        marginal_return=marginal_return,
        subsidy=subsidy_otherwise,
        asset_limit=asset_limit,
        equality_owner=equality_owner,
        arithmetic=arithmetic,
        retain_query=retain_query,
        continuation_read=continuation_read,
    )
    reads = (*reads, *otherwise_rows_reads)

    when_value, when_marginal, when_policy = when_rows[:3]
    otherwise_value, otherwise_marginal, otherwise_policy = otherwise_rows[:3]

    # The owning side keeps the exact boundary point: `equality_owner="otherwise"`
    # gives it to the otherwise case through the strict `<` / non-strict `>=`
    # split; `equality_owner="when"` mirrors the split the other way.
    if equality_owner == "otherwise":
        when_valid = liquid_grid < asset_limit
        otherwise_valid = liquid_grid >= asset_limit
    else:
        when_valid = liquid_grid <= asset_limit
        otherwise_valid = liquid_grid > asset_limit
    when = mask_dead_candidates(
        endog_grid=liquid_grid,
        value=when_value,
        policy=when_policy,
        marginal=when_marginal,
        valid=when_valid,
    )
    otherwise = mask_dead_candidates(
        endog_grid=liquid_grid,
        value=otherwise_value,
        policy=otherwise_policy,
        marginal=otherwise_marginal,
        valid=otherwise_valid,
    )

    n_grid = liquid_grid.shape[0]
    env_value, env_policy, env_marginal, *saving = _envelope_on_nodes(
        candidates=_CandidateParts(
            endog=(when[0], otherwise[0]),
            value=(when[1], otherwise[1]),
            policy=(when[2], otherwise[2]),
            marginal=(when[3], otherwise[3]),
            segment=(
                jnp.zeros(n_grid, dtype=liquid_grid.dtype),
                jnp.ones(n_grid, dtype=liquid_grid.dtype),
            ),
            saving=(
                (
                    jnp.where(
                        when_valid,
                        _required_nbegm_case_savings(result=when_rows),
                        jnp.nan,
                    ),
                    jnp.where(
                        otherwise_valid,
                        _required_nbegm_case_savings(result=otherwise_rows),
                        jnp.nan,
                    ),
                )
                if retain_query
                else ()
            ),
        ),
        liquid_grid=liquid_grid,
        arithmetic=arithmetic,
    )
    value_next = (
        _kink_aware_interp(
            query=next_liquid,
            grid=next_liquid_grid,
            values=next_value,
            limit=asset_limit,
            equality_owner=equality_owner,
        )
        if continuation_read is None
        else next_value
    )
    lowest_feasible_savings = _lowest_feasible_savings(
        savings_grid=savings_grid, continuation=value_next
    )
    if retain_query:
        env_value, env_marginal, env_policy = _publish_no_action_carry(
            value=env_value,
            marginal=env_marginal,
            policy=env_policy,
            coh=liquid_grid + jnp.where(when_valid, subsidy_when, subsidy_otherwise),
            lowest_savings=savings_grid[0],
            lowest_feasible_savings=lowest_feasible_savings,
        )
        selection = jnp.asarray(asset_limit, dtype=liquid_grid.dtype)
        if equality_owner == "when":
            selection = next_liquid_above(selection)
        return _single_row_nbegm_query_step(
            value=env_value,
            marginal=env_marginal,
            policy=env_policy,
            query_data=_make_nbegm_query_data(
                value=env_value,
                marginal=env_marginal,
                policy=env_policy,
                savings=saving[0],
                floor_used=savings_grid[0],
                liquid_grid=liquid_grid,
                breakpoints=selection[jnp.newaxis],
                corner_continuation=jnp.full((2,), value_next[0]),
            ),
        ), reads

    return _publish_no_action_carry(
        value=env_value,
        marginal=env_marginal,
        policy=env_policy,
        coh=liquid_grid + jnp.where(when_valid, subsidy_when, subsidy_otherwise),
        lowest_savings=savings_grid[0],
        lowest_feasible_savings=lowest_feasible_savings,
    ), reads


@overload
def _case_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    subsidy: ScalarFloat | float,
    asset_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: Literal[False] = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[Float1D, Float1D, Float1D], NBEGMChildReads]: ...


@overload
def _case_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    subsidy: ScalarFloat | float,
    asset_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: Literal[True],
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[_AssociatedNBEGMChannels, NBEGMChildReads]: ...


@overload
def _case_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    subsidy: ScalarFloat | float,
    asset_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[
    tuple[Float1D, Float1D, Float1D] | _AssociatedNBEGMChannels, NBEGMChildReads
]: ...


def _case_step(
    *,
    next_value: Float1D,
    next_marginal: Float1D,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    next_liquid: Float1D,
    marginal_return: Float1D,
    subsidy: ScalarFloat | float,
    asset_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    arithmetic: ComparisonArithmetic = "certified",
    retain_query: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[
    tuple[Float1D, Float1D, Float1D] | _AssociatedNBEGMChannels, NBEGMChildReads
]:
    """Solve one case's 1-D consumption--saving sub-problem as an upper envelope.

    `coh = liquid + subsidy`, so the endogenous state recovered from the Euler
    inversion is `liquid = consumption + savings - subsidy`. A jumped continuation
    is nonconcave, so the case value is the upper envelope over three candidate
    branches rather than the bare Euler path:

    - the Euler interior path;
    - two boundary-targeting branches, one saving to land on each side of the
      boundary — a corner the Euler equation never produces. Both are offered
      because which side pays more depends on the direction of the continuation's
      jump, which the solver reads rather than assumes;
    - the savings endpoints and the savings that lead to the last liquid node.

    The continuation is read kink-aware at `asset_limit`: a query landing in the
    boundary cell reads the equality-owning side rather than a bridged average.
    """
    reads: NBEGMChildReads = ()
    if continuation_read is None:
        value_next = _kink_aware_interp(
            query=next_liquid,
            grid=next_liquid_grid,
            values=next_value,
            limit=asset_limit,
            equality_owner=equality_owner,
        )
        marginal_next = _marginal_with_edge_slope(
            query=next_liquid,
            grid=next_liquid_grid,
            values=next_value,
            marginal=_kink_aware_interp(
                query=next_liquid,
                grid=next_liquid_grid,
                values=next_marginal,
                limit=asset_limit,
                equality_owner=equality_owner,
            ),
            jumps=jnp.atleast_1d(asset_limit),
            equality_owner=equality_owner,
        )

    else:
        value_next, marginal_next = next_value, next_marginal

    consumption = preferences.inverse_marginal_utility(
        discount_factor * marginal_return * marginal_next
    )
    liquid_endog = jnp.where(
        _degenerate_inversion(marginal=marginal_next, consumption=consumption),
        jnp.nan,
        consumption + savings_grid - subsidy,
    )
    value_endog = preferences.utility(consumption) + discount_factor * value_next
    marginal_endog = preferences.marginal_utility(consumption)
    # A kinked continuation folds `liquid_endog` back (the DC-EGM secondary kink),
    # so the interior path may carry several monotone segments.
    interior_segment = segment_ids_from_folds(endog_grid=liquid_endog)

    # A single jump has no neighbouring cliff on either side; the sentinels leave
    # each one-sided continuation stencil unbounded outward.
    boundary_branches_and_reads = {
        side: _boundary_targeting_branch(
            liquid_grid=liquid_grid,
            next_liquid_grid=next_liquid_grid,
            next_value=next_value,
            discount_factor=discount_factor,
            preferences=preferences,
            savings_grid=savings_grid,
            next_liquid=next_liquid,
            subsidy=subsidy,
            asset_limit=asset_limit,
            prev_limit=next_liquid_grid[0] - 1.0,
            next_limit=next_liquid_grid[-1] + 1.0,
            equality_owner=equality_owner,
            side=side,
            retain_savings=retain_query,
            continuation_read=continuation_read,
        )
        for side in ("below", "above")
    }
    reads = (
        *reads,
        *(
            read
            for side in ("below", "above")
            for read in boundary_branches_and_reads[side][1]
        ),
    )
    boundary_branches = {
        side: boundary_branches_and_reads[side][0] for side in ("below", "above")
    }
    kink_grid, kink_value, kink_consumption, kink_marginal = boundary_branches["below"][
        :4
    ]
    kink_segment = jnp.where(
        jnp.isnan(kink_grid), jnp.nan, _next_segment_id(segment=interior_segment)
    )
    (
        above_grid,
        above_value,
        above_consumption,
        above_marginal,
    ) = boundary_branches["above"][:4]
    above_segment = jnp.where(
        jnp.isnan(above_grid),
        jnp.nan,
        _next_segment_id(segment=interior_segment, offset=2.0),
    )

    last_node, last_node_reads = _savings_to_last_node(
        next_value=next_value,
        next_liquid_grid=next_liquid_grid,
        savings_grid=savings_grid,
        next_liquid=next_liquid,
        continuation_read=continuation_read,
    )
    reads = (*reads, *last_node_reads)
    parts = _CandidateParts(
        endog=(liquid_endog, kink_grid, above_grid),
        value=(value_endog, kink_value, above_value),
        policy=(consumption, kink_consumption, above_consumption),
        marginal=(marginal_endog, kink_marginal, above_marginal),
        segment=(interior_segment, kink_segment, above_segment),
        saving=(
            (
                jnp.where(jnp.isnan(liquid_endog), jnp.nan, savings_grid),
                _required_nbegm_boundary_savings(result=boundary_branches["below"]),
                _required_nbegm_boundary_savings(result=boundary_branches["above"]),
            )
            if retain_query
            else ()
        ),
    ) + _savings_endpoint_corners(
        endog_grid=liquid_grid,
        coh=liquid_grid + subsidy,
        savings_grid=savings_grid,
        continuation_at_savings=value_next,
        preferences=preferences,
        discount_factor=discount_factor,
        coh_slope=None,
        valid=True,
        first_segment=_next_segment_id(segment=interior_segment, offset=3.0),
        last_node=last_node,
        retain_saving=retain_query,
    )

    value, consumption_on_grid, marginal, *saving = _envelope_on_nodes(
        candidates=parts, liquid_grid=liquid_grid, arithmetic=arithmetic
    )
    if retain_query:
        return _AssociatedNBEGMChannels(
            value, marginal, consumption_on_grid, saving[0]
        ), reads
    return (value, marginal, consumption_on_grid), reads


@overload
def _boundary_targeting_branch(
    *,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    next_value: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    savings_grid: Float1D,
    next_liquid: Float1D,
    subsidy: ScalarFloat | float,
    asset_limit: ScalarFloat,
    prev_limit: ScalarFloat,
    next_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    side: Literal["below", "above"],
    retain_savings: Literal[False] = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[Float1D, Float1D, Float1D, Float1D], NBEGMChildReads]: ...


@overload
def _boundary_targeting_branch(
    *,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    next_value: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    savings_grid: Float1D,
    next_liquid: Float1D,
    subsidy: ScalarFloat | float,
    asset_limit: ScalarFloat,
    prev_limit: ScalarFloat,
    next_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    side: Literal["below", "above"],
    retain_savings: Literal[True],
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[tuple[Float1D, Float1D, Float1D, Float1D, Float1D], NBEGMChildReads]: ...


@overload
def _boundary_targeting_branch(
    *,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    next_value: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    savings_grid: Float1D,
    next_liquid: Float1D,
    subsidy: ScalarFloat | float,
    asset_limit: ScalarFloat,
    prev_limit: ScalarFloat,
    next_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    side: Literal["below", "above"],
    retain_savings: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[
    tuple[Float1D, Float1D, Float1D, Float1D]
    | tuple[Float1D, Float1D, Float1D, Float1D, Float1D],
    NBEGMChildReads,
]: ...


def _boundary_targeting_branch(
    *,
    liquid_grid: Float1D,
    next_liquid_grid: Float1D,
    next_value: Float1D,
    discount_factor: ScalarFloat,
    preferences: Preferences,
    savings_grid: Float1D,
    next_liquid: Float1D,
    subsidy: ScalarFloat | float,
    asset_limit: ScalarFloat,
    prev_limit: ScalarFloat,
    next_limit: ScalarFloat,
    equality_owner: EqualityOwner,
    side: Literal["below", "above"],
    retain_savings: bool = False,
    continuation_read: NBEGMContinuationRead | None = None,
) -> tuple[
    tuple[Float1D, Float1D, Float1D, Float1D]
    | tuple[Float1D, Float1D, Float1D, Float1D, Float1D],
    NBEGMChildReads,
]:
    """Build a save-to-the-boundary candidate as a masked grid-aligned branch.

    Landing on a boundary is a corner the Euler equation never produces, and which
    side of it pays more depends on the direction of the continuation's jump — a
    property of the model, not one the solver may assume. So each side gets its own
    branch and the envelope decides between them:

    - `side="below"` targets the boundary from underneath and is paired with the
      below-side continuation;
    - `side="above"` targets it from over the top and is paired with the above-side
      continuation.

    Each branch aims at the nearest liquid its side can actually hold: the exact
    boundary where that side owns equality, and one ulp past it where the other
    side does. Policy and continuation are then mutually consistent rather than a
    supremum dressed as a maximum. Saving the fixed amount maps current liquid to
    itself (`endog == liquid`), so the branch is the curve `c = coh - s_kink`. Each
    one-sided continuation reads only nodes between the neighbouring cliffs, so with
    cliffs close together it does not bridge the neighbouring jump.
    """
    reads: NBEGMChildReads = ()
    start = _start_of_upper_side(
        grid=next_liquid_grid,
        values=next_value,
        limit=asset_limit,
        equality_owner=equality_owner,
    )
    target = -next_liquid_above(-start) if side == "below" else start
    if continuation_read is None:
        if equality_owner == "when":
            prev_limit = next_liquid_above(prev_limit)
            next_limit = next_liquid_above(next_limit)
        value_at_target = (
            _bounded_limit_below(
                grid=next_liquid_grid,
                values=next_value,
                limit=start,
                prev_limit=prev_limit,
                n=next_liquid_grid.shape[0],
            )
            if side == "below"
            else _bounded_limit_above(
                grid=next_liquid_grid,
                values=next_value,
                limit=start,
                next_limit=next_limit,
                n=next_liquid_grid.shape[0],
            )
        )
        # Below the first node a side limit is only the first node's value, while the
        # Euler candidates are read off the edge segment's line. A line that falls
        # across a jump between the first two nodes would exceed that value.
        edge_value, _unused_slope = _read_below_grid(
            query=target, grid=next_liquid_grid, values=next_value
        )
        value_at_target = jnp.where(
            target < next_liquid_grid[0],
            jnp.minimum(edge_value, value_at_target),
            value_at_target,
        )
    s_kink = _savings_reaching(
        target=target, savings_grid=savings_grid, next_liquid=next_liquid, side=side
    )
    if continuation_read is not None:
        value_at_target, _unused_marginal, read = continuation_read(
            s_kink, jnp.isfinite(s_kink) & (s_kink >= savings_grid[0])
        )
        reads = (*reads, read)
    kink_consumption = liquid_grid + subsidy - s_kink
    kink_value = (
        preferences.utility(kink_consumption) + discount_factor * value_at_target
    )
    kink_marginal = preferences.marginal_utility(kink_consumption)
    kink_valid = affords_an_action(kink_consumption) & (jnp.isfinite(s_kink))
    if retain_savings:
        result = mask_dead_candidates(
            endog_grid=liquid_grid,
            value=kink_value,
            policy=kink_consumption,
            marginal=kink_marginal,
            valid=kink_valid,
        )
        return ((*result, jnp.where(kink_valid, s_kink, jnp.nan))), reads

    return mask_dead_candidates(
        endog_grid=liquid_grid,
        value=kink_value,
        policy=kink_consumption,
        marginal=kink_marginal,
        valid=kink_valid,
    ), reads


def _kink_aware_interp(
    *,
    query: FloatND,
    grid: Float1D,
    values: Float1D,
    limit: ScalarFloat,
    equality_owner: EqualityOwner,
) -> FloatND:
    """Interpolate `values` on `grid` without bridging the jump at `limit`.

    The continuation carries a value jump at the case boundary: the grid node
    just below `limit` holds the `when`-side value and the node just above holds
    the `otherwise`-side value, so a plain linear interpolation across that cell
    returns a meaningless average. Two extra abscissae split the jump at `limit`,
    each carrying its side's value linearly extrapolated from the two nearest
    same-side nodes. The owning side's node sits exactly on `limit`, so a query at
    exactly the boundary reads the owning side:

    - `equality_owner="otherwise"`: the otherwise (upper) value sits on `limit`
      and the `when` value one ulp below;
    - `equality_owner="when"`: the `when` (lower) value sits on `limit` and the
      otherwise value one ulp above.

    A query strictly below `limit` then interpolates within the `when` branch, a
    query strictly above within the `otherwise` branch, and neither bridges the
    discontinuity. A grid node landing exactly on `limit` carries the owning
    side's value, so each one-sided stencil claims it only for that side; both
    sides share the stencil rule of the N-cliff reader.
    Below the first node the read continues the edge segment (`_read_below_grid`).
    """
    n = grid.shape[0]
    start = _start_of_upper_side(
        grid=grid, values=values, limit=limit, equality_owner=equality_owner
    )
    left_at_limit = _bounded_limit_below(
        grid=grid,
        values=values,
        limit=start,
        prev_limit=None,
        n=n,
    )
    right_at_limit = _bounded_limit_above(
        grid=grid,
        values=values,
        limit=start,
        next_limit=None,
        n=n,
    )

    aug_grid = jnp.concatenate([grid, jnp.stack([-next_liquid_above(-start), start])])
    aug_values = jnp.concatenate([values, jnp.stack([left_at_limit, right_at_limit])])
    order = jnp.argsort(aug_grid)
    below, _slope = _read_below_grid(
        query=query,
        grid=grid,
        values=values,
        jumps=jnp.atleast_1d(limit),
        equality_owner=equality_owner,
    )
    return jnp.where(
        query < grid[0],
        below,
        _interp_feasible_links(
            query=query, grid=aug_grid[order], values=aug_values[order]
        ),
    )


def _interp_feasible_links(
    *, query: FloatND, grid: Float1D, values: Float1D
) -> FloatND:
    """Interpolate `values`, reading `-inf` between nodes of which one is infeasible.

    `jnp.interp` combines both ends of a link even at a node, so an infeasible
    (`-inf`) end turns the read into NaN. A query exactly on a node reads that node.
    """
    upper = jnp.searchsorted(grid, query, side="right")
    lower = jnp.clip(upper - 1, 0, grid.shape[0] - 1)
    upper = jnp.clip(upper, 0, grid.shape[0] - 1)
    is_infeasible = jnp.isneginf(values[lower]) | jnp.isneginf(values[upper])
    return jnp.where(
        is_infeasible,
        jnp.where(query == grid[lower], values[lower], -jnp.inf),
        jnp.interp(query, grid, values),
    )


def _extrapolate(
    *,
    grid: Float1D,
    values: Float1D,
    lower: IntND,
    upper: IntND,
    target: ScalarFloat,
) -> ScalarFloat:
    """Linearly extrapolate `values` to `target` through nodes `lower`, `upper`."""
    g0, g1 = grid[lower], grid[upper]
    v0, v1 = values[lower], values[upper]
    slope = (v1 - v0) / (g1 - g0)
    return v1 + slope * (target - g1)


class _StoredSides(NamedTuple):
    """The two values a row stores at one jump of the regime it belongs to."""

    exist: ScalarBool
    """Whether the row stores two different values at the jump."""
    below: ScalarFloat
    """The value just below the jump."""
    above: ScalarFloat
    """The value at the jump and just above it."""


def _stored_sides(
    *, grid: Float1D, values: Float1D, limit: ScalarFloat
) -> _StoredSides:
    """Find the two values that a row stores at `limit`.

    The row of a regime with a jump repeats the first point of the upper side: first
    with the value just below, last with the value at this point. Copies of a node that
    only fill up a row have equal values and are no jump.
    """
    n = grid.shape[0]
    first = jnp.clip(jnp.sum(grid < limit), 0, n - 1).astype(jnp.int32)
    last = jnp.clip(jnp.sum(grid <= limit) - 1, 0, n - 1).astype(jnp.int32)
    return _StoredSides(
        exist=(first < last) & (values[first] != values[last]),
        below=values[first],
        above=values[last],
    )


def _start_of_upper_side(
    *,
    grid: Float1D,
    values: Float1D,
    limit: ScalarFloat,
    equality_owner: EqualityOwner,
) -> ScalarFloat:
    """Return the first point above a jump that the continuation row knows.

    It is `limit` if equality belongs to the upper side, and the next number otherwise.
    But the regime that reads the row decides only about its own budget. If the row
    stores a jump at `limit`, `limit` is the first point above that jump.
    """
    limit = jnp.asarray(limit, dtype=grid.dtype)
    if equality_owner == "otherwise":
        return limit
    return jnp.where(
        _stored_sides(grid=grid, values=values, limit=limit).exist,
        limit,
        next_liquid_above(limit),
    )


def _bounded_limit_below(
    *,
    grid: Float1D,
    values: Float1D,
    limit: ScalarFloat,
    prev_limit: ScalarFloat | None,
    n: int,
) -> ScalarFloat:
    """One-sided limit approaching `limit` from below, using only nodes of the
    interval from `prev_limit` to `limit` so the stencil never crosses a cliff.

    `prev_limit=None` leaves the stencil unbounded below.

    Falls back to the nearest in-interval node's value when fewer than two such
    nodes exist, rather than extrapolating across the neighbouring discontinuity, and
    when one of the two is infeasible (`-inf`), because their line has no slope.
    The same holds if the nearest node is a jump that the row stores, also one that the
    reading regime does not declare: the line to the next node would cross it.
    Two cliffs inside one grid cell leave that interval with no node at all; the
    read then stays at the last node strictly below `limit`, so the result is
    always a value from below the cliff even though the grid samples the
    branch's own interval nowhere. Refine the liquid grid to resolve it.

    `limit` and `prev_limit` are the first points of their upper sides
    (`_start_of_upper_side`), so a node on `prev_limit` belongs to this interval and one
    on `limit` does not. A row that stores both values at `limit` needs no stencil.
    """
    last_below = jnp.sum(grid < limit) - 1
    floor = 0 if prev_limit is None else jnp.sum(grid < prev_limit)
    hi = jnp.clip(last_below, 0, n - 1).astype(jnp.int32)
    # The row of a regime with jumps can repeat a node; two equal nodes have no slope.
    # A node on the last number below the limit has the value itself.
    previous = jnp.sum(grid < grid[hi]) - 1
    lo = jnp.clip(jnp.maximum(previous, floor), 0, n - 1).astype(jnp.int32)
    lo = jnp.minimum(lo, hi)
    from_stencil = jnp.where(
        (grid[lo] == grid[hi])
        | (next_liquid_above(grid[hi]) == limit)
        | _stored_sides(grid=grid, values=values, limit=grid[hi]).exist
        | jnp.isneginf(values[lo])
        | jnp.isneginf(values[hi]),
        values[hi],
        _extrapolate(grid=grid, values=values, lower=lo, upper=hi, target=limit),
    )
    stored = _stored_sides(grid=grid, values=values, limit=limit)
    return jnp.where(stored.exist, stored.below, from_stencil)


def _bounded_limit_above(
    *,
    grid: Float1D,
    values: Float1D,
    limit: ScalarFloat,
    next_limit: ScalarFloat | None,
    n: int,
) -> ScalarFloat:
    """One-sided limit approaching `limit` from above, using only nodes of the
    interval from `limit` to `next_limit` so the stencil never crosses a cliff.

    `next_limit=None` leaves the stencil unbounded above.

    Falls back to the nearest in-interval node's value when fewer than two such
    nodes exist, rather than extrapolating across the neighbouring discontinuity, and
    when one of the two is infeasible (`-inf`), because their line has no slope.
    The same holds if the nearest node is a jump that the row stores, also one that the
    reading regime does not declare: the line to the next node would cross it.
    Two cliffs inside one grid cell leave that interval with no node at all; the
    read then stays at the first node strictly above `limit`, so the result is
    always a value from above the cliff even though the grid samples the
    branch's own interval nowhere. Refine the liquid grid to resolve it.

    `limit` and `next_limit` are the first points of their upper sides
    (`_start_of_upper_side`), so a node on `limit` belongs to this interval and one on
    `next_limit` does not. A row that stores both values at `limit` needs no stencil.
    """
    first_above = jnp.sum(grid < limit)
    ceil = n - 1 if next_limit is None else jnp.sum(grid < next_limit) - 1
    lo = jnp.clip(first_above, 0, n - 1).astype(jnp.int32)
    # The row of a regime with jumps can repeat a node; two equal nodes have no slope.
    following = jnp.sum(grid <= grid[lo])
    hi = jnp.clip(jnp.minimum(following, ceil), 0, n - 1).astype(jnp.int32)
    hi = jnp.maximum(hi, lo)
    from_stencil = jnp.where(
        (grid[lo] == grid[hi])
        | _stored_sides(grid=grid, values=values, limit=grid[lo]).exist
        | jnp.isneginf(values[lo])
        | jnp.isneginf(values[hi]),
        values[lo],
        _extrapolate(grid=grid, values=values, lower=lo, upper=hi, target=limit),
    )
    stored = _stored_sides(grid=grid, values=values, limit=limit)
    return jnp.where(stored.exist, stored.above, from_stencil)


def _degenerate_inversion(*, marginal: Float1D, consumption: Float1D) -> BoolND:
    """Flag savings nodes whose Euler inversion carries no candidate.

    A flat continuation has no marginal value of liquid, so the inversion sends
    consumption to infinity and the recovered point is spurious. The test is on
    what the inversion produced, not on the marginal's magnitude: marginal
    utility carries the units of `u'(c)`, so a dollar-denominated model at
    a moderate risk aversion has genuinely tiny marginals everywhere while each
    inversion stays perfectly well conditioned. A fixed absolute floor would
    discard that model's whole Euler branch and leave a corner-only policy the
    solve still reports as successful.

    Args:
        marginal: Expected marginal continuation at each savings node.
        consumption: The consumption the Euler inversion recovered there.

    Returns:
        Per-node flag, `True` where the node contributes no usable candidate.

    """
    return (marginal <= 0.0) | ~jnp.isfinite(consumption)


def _envelope_on_nodes(
    *,
    candidates: _CandidateParts,
    liquid_grid: Float1D,
    arithmetic: ComparisonArithmetic,
    points: _CandidateParts | None = None,
) -> tuple[Float1D, ...]:
    """Read the upper envelope of a jump step's candidates at each liquid node.

    Every branch of a jump step ascends in liquid. In the ordinary arithmetic a node
    therefore finds the links that bracket it by one search per ascending run
    (`fold_ascending_runs`), instead of comparing every node with every candidate.
    The largest value is the one `envelope_at_query` finds over the whole bank; an
    exact tie goes to the earliest run, and to a run before a point. The certified
    arithmetic reads the whole bank.

    Args:
        candidates: Branches that ascend in liquid, at least within each segment.
        liquid_grid: Regular liquid-state grid (ascending), the nodes to read at.
        arithmetic: Which arithmetic decides envelope ownership.
        points: Further candidates stored as `_savings_node_point_candidates` does:
            for each liquid node in turn, equally many zero-width pairs on it.

    Returns:
        Value, policy and marginal at each node, and savings if the candidates
        carry them.

    """
    bank = candidates if points is None else candidates + points
    endog, value, policy, marginal, segment = (
        jnp.concatenate(channel)
        for channel in (
            bank.endog,
            bank.value,
            bank.policy,
            bank.marginal,
            bank.segment,
        )
    )
    saving = jnp.concatenate(bank.saving) if bank.saving else None
    if arithmetic == "certified":
        return envelope_at_query(
            endog_grid=endog,
            policy=policy,
            value=value,
            marginal=marginal,
            segment_id=segment,
            x_query=liquid_grid,
            arithmetic=arithmetic,
            candidate_savings=saving,
        )

    n_bank = endog.shape[0]
    n_path = sum(part.shape[0] for part in candidates.endog)
    path = slice(None, n_path)
    # A branch can return to an earlier segment id, so each run gets its own.
    dead = jnp.isnan(endog[path]) | jnp.isnan(segment[path])
    starts_run = (segment[path][1:] != segment[path][:-1]) | dead[1:] | dead[:-1]
    run = jnp.concatenate(
        [jnp.zeros((1,), dtype=jnp.int32), jnp.cumsum(starts_run, dtype=jnp.int32)]
    )
    held = fold_ascending_runs(
        held=empty_envelope_winner(
            query=liquid_grid, retain_savings=saving is not None
        ),
        endog_grid=endog[path],
        policy=policy[path],
        value=value[path],
        marginal=marginal[path],
        segment_id=jnp.where(dead, jnp.nan, run.astype(endog.dtype)),
        stable_index=jnp.concatenate(
            [
                jnp.arange(n_path - 1, dtype=jnp.int32),
                n_bank - 1 + jnp.arange(n_path, dtype=jnp.int32),
            ]
        ),
        query=liquid_grid,
        candidate_savings=None if saving is None else saving[path],
    )
    if points is not None:

        def as_columns(channel: Float1D) -> FloatND:
            return channel[n_path::2].reshape(liquid_grid.shape[0], -1).T

        columns = as_columns(endog)
        held = merge_query_point_columns(  # ty: ignore[no-matching-overload]
            held=held,
            endog_grid=columns,
            policy=as_columns(policy),
            value=as_columns(value),
            marginal=as_columns(marginal),
            segment_id=as_columns(segment),
            first_index=n_path
            + 2
            * jnp.arange(columns.size, dtype=jnp.int32)
            .reshape(liquid_grid.shape[0], -1)
            .T,
            first_self_index=n_bank - 1,
            query=liquid_grid,
            arithmetic=arithmetic,
            candidate_savings=None if saving is None else as_columns(saving),
        )
    return finish_envelope_winner(
        winner=held, query=liquid_grid, arithmetic=arithmetic
    )[: 3 if saving is None else 4]


def _case_envelope_on_nodes(
    *,
    candidates: _CandidateParts,
    liquid_grid: Float1D,
    in_case_range: BoolND,
    arithmetic: ComparisonArithmetic,
) -> _CandidateParts:
    """Reduce one jump case's candidates to its best choice at each liquid node.

    The case's budget is defined on both sides of its jumps, so its Euler path
    extends past them and brackets a node on or next to a jump. The envelope is
    therefore read over the whole path, and only then the nodes the case does not
    own are dropped. Dropping candidates by their own liquid would end the path at
    the last candidate inside the case and leave the nodes beyond it with the
    corner choices alone.

    Args:
        candidates: The case's candidates, not restricted to its liquid range.
        liquid_grid: Regular liquid-state grid (ascending).
        in_case_range: Per node, whether the case owns it.
        arithmetic: Which arithmetic decides envelope ownership.

    Returns:
        One candidate per liquid node and no segment ids, dead where the case does
        not own the node or offers no choice there.

    """
    value, policy, marginal, *node_saving = _envelope_on_nodes(
        candidates=candidates, liquid_grid=liquid_grid, arithmetic=arithmetic
    )
    node_endog, value, policy, marginal = mask_dead_candidates(
        endog_grid=liquid_grid,
        value=value,
        policy=policy,
        marginal=marginal,
        valid=in_case_range,
    )
    return _CandidateParts(
        endog=(node_endog,),
        value=(value,),
        policy=(policy,),
        marginal=(marginal,),
        saving=tuple(
            jnp.where(in_case_range, channel, jnp.nan) for channel in node_saving
        ),
    )


def _owning_case_channel(
    *, channel: tuple[Float1D, ...], case_of_node: Int1D
) -> Float1D:
    """Read each liquid node's channel from the one case that owns the node."""
    return jnp.take_along_axis(jnp.stack(channel), case_of_node[None], axis=0)[0]


def _next_segment_id(*, segment: Float1D, offset: float = 1.0) -> ScalarFloat:
    """Return the first free segment id above a candidate block's ids.

    A block whose candidates are all dead carries an all-NaN id column, and
    `jnp.nanmax` of it is NaN. Handing that on as the next block's base id makes
    every later block's ids NaN too, and the envelope links only equal *finite*
    ids — so one dead block silently kills every corner behind it. An all-dead
    block occupies no id, so the count simply restarts at zero.

    Args:
        segment: The block's per-candidate segment ids, NaN where dead.
        offset: How far above the block's highest id to start.

    Returns:
        The next block's base segment id, always finite.

    """
    segment_max = jnp.nanmax(segment)
    return jnp.where(jnp.isnan(segment_max), 0.0, segment_max) + offset


def _lowest_feasible_node(continuation: FloatND) -> IntND:
    """Index of the lowest savings node whose continuation is not `-inf`.

    The savings axis is the last one. Without such a node the index is 0.
    """
    return jnp.argmax(~jnp.isneginf(continuation), axis=-1).astype(jnp.int32)


def _lowest_feasible_savings(
    *, savings_grid: Float1D, continuation: FloatND
) -> FloatND:
    """The lowest savings node whose continuation is not `-inf`, `inf` without one."""
    return jnp.where(
        jnp.all(jnp.isneginf(continuation), axis=-1),
        jnp.inf,
        savings_grid[_lowest_feasible_node(continuation)],
    )


class _SavingsToLastNode(NamedTuple):
    """The savings that lead to the next period's last liquid node, and their value."""

    savings: ScalarFloat
    """NaN if no savings in the savings grid's range lead there."""
    value: ScalarFloat
    """Next period's value there."""


def _savings_to_last_node(
    *,
    next_value: Float1D,
    next_liquid_grid: Float1D,
    savings_grid: Float1D,
    next_liquid: Float1D,
    continuation_read: NBEGMContinuationRead | None,
) -> tuple[_SavingsToLastNode, NBEGMChildReads]:
    """Find the savings that lead exactly to the last liquid node of the next period.

    Above that node the continuation holds its last value, so it has a kink there: more
    savings are worth nothing extra. The Euler equation does not produce this choice.
    """
    savings = _savings_reaching(
        target=next_liquid_grid[-1],
        savings_grid=savings_grid,
        next_liquid=next_liquid,
        side="below",
    )
    if continuation_read is None:
        return _SavingsToLastNode(savings, next_value[-1]), ()
    value, _unused_marginal, read = continuation_read(savings, jnp.isfinite(savings))
    return _SavingsToLastNode(savings, value), (read,)


def _savings_endpoint_corners(
    *,
    endog_grid: Float1D,
    coh: Float1D,
    savings_grid: Float1D,
    continuation_at_savings: Float1D,
    preferences: Preferences,
    discount_factor: ScalarFloat,
    coh_slope: FloatND | None,
    valid: BoolND | bool,
    first_segment: ScalarFloat,
    last_node: _SavingsToLastNode | None = None,
    retain_saving: bool = False,
) -> _CandidateParts:
    """Offer the best end of a feasible stretch of savings and the highest savings node.

    The savings choice binds where a stretch of savings nodes with a feasible
    continuation begins or ends (`_best_feasible_end`). Without infeasible nodes the
    first corner is the lowest savings node at every point. `last_node` adds the
    savings that lead to the last liquid node of the next period.

    The record reserves one segment identifier per corner, `len(segment)`. The first
    corner adds a fraction to its identifier, so that points with different savings
    are not linked.
    """
    parts = _CandidateParts()
    lowest_feasible = _lowest_feasible_node(continuation_at_savings)
    best_end = _best_feasible_end(
        coh=coh,
        savings_grid=savings_grid,
        continuation=continuation_at_savings,
        preferences=preferences,
        discount_factor=discount_factor,
    )
    segment_of_end = (best_end - lowest_feasible) / savings_grid.shape[0]
    corners = (
        (savings_grid[best_end], continuation_at_savings[best_end], segment_of_end),
        (savings_grid[-1], continuation_at_savings[-1], 1.0),
        *(() if last_node is None else ((last_node.savings, last_node.value, 2.0),)),
    )
    for savings, continuation, offset in corners:
        corner = _fixed_savings_corner(
            endog_grid=endog_grid,
            coh=coh,
            savings=savings,
            preferences=preferences,
            discount_factor=discount_factor,
            continuation=continuation,
            coh_slope=coh_slope,
            valid=valid,
        )
        parts = parts + _CandidateParts(
            endog=(corner[0],),
            value=(corner[1],),
            policy=(corner[2],),
            marginal=(corner[3],),
            saving=(
                (jnp.where(jnp.isnan(corner[0]), jnp.nan, savings),)
                if retain_saving
                else ()
            ),
            segment=(
                jnp.where(
                    jnp.isnan(corner[0]),
                    jnp.nan,
                    jnp.asarray(first_segment + offset, dtype=corner[0].dtype),
                ),
            ),
        )
    return parts


def _best_feasible_end(
    *,
    coh: Float1D,
    savings_grid: Float1D,
    continuation: Float1D,
    preferences: Preferences,
    discount_factor: ScalarFloat,
) -> Int1D:
    """Index of the best end of a feasible stretch of savings nodes, per point.

    Infeasible (`-inf`) nodes split the savings grid into stretches with a feasible
    continuation. The Euler path does not cross from one stretch to the next, so the
    choice can bind at the lowest and at the highest node of each. The highest node of
    the grid is left out, because it is a corner of its own. The loop visits only the
    ends above the lowest feasible node, so it does nothing without infeasible nodes.
    """
    n_nodes = savings_grid.shape[0]
    feasible = ~jnp.isneginf(continuation)
    edge = jnp.ones((1,), dtype=bool)
    begins = feasible & ~jnp.concatenate([~edge, feasible[:-1]])
    ends = feasible & ~jnp.concatenate([feasible[1:], edge])
    end_nodes = jnp.nonzero(begins | ends, size=n_nodes, fill_value=n_nodes)[0]
    end_nodes = end_nodes.astype(jnp.int32)
    n_ends = jnp.sum(begins | ends)

    def value_at(node: IntND) -> Float1D:
        consumption = coh - savings_grid[node]
        affords = affords_an_action(consumption)
        utility = preferences.utility(jnp.where(affords, consumption, 1.0))
        return jnp.where(
            affords, utility + discount_factor * continuation[node], -jnp.inf
        )

    def visit(state: tuple[IntND, Float1D, Int1D]) -> tuple[IntND, Float1D, Int1D]:
        k, best_value, best_node = state
        value = value_at(end_nodes[k])
        is_better = value > best_value
        return (
            k + 1,
            jnp.where(is_better, value, best_value),
            jnp.where(is_better, end_nodes[k], best_node),
        )

    lowest = _lowest_feasible_node(continuation)
    _, _, best_node = jax.lax.while_loop(
        lambda state: state[0] < n_ends,
        visit,
        (jnp.int32(1), value_at(lowest), jnp.full(coh.shape, lowest)),
    )
    return best_node


def _fixed_savings_corner(
    *,
    endog_grid: Float1D,
    coh: Float1D,
    savings: FloatND,
    preferences: Preferences,
    discount_factor: ScalarFloat,
    continuation: FloatND,
    coh_slope: FloatND | None = None,
    valid: BoolND | bool = True,
) -> tuple[Float1D, Float1D, Float1D, Float1D]:
    """Build an endpoint, dead where residual consumption is non-positive.

    Consuming the whole cash-on-hand is an action only where cash-on-hand is
    positive, and a felicity does not report the difference on its own:

    - a negative cash-on-hand can return a finite number — a CRRA felicity at an
      even-integer coefficient returns a *positive* one, larger than `u(c)` at
      every feasible `c` — so the corner wins the envelope wherever it brackets
      and publishes a negative consumption policy;
    - `coh == 0` returns `-inf` with an `+inf` marginal, and the envelope's own
      interpolation turns the pair into NaN across the bracketed cell.

    Both channels are therefore evaluated on a safe consumption and every
    channel of an infeasible point is NaN-dead, which is how the envelope reads
    "no candidate here".

    Args:
        endog_grid: Liquid points the corner is defined on.
        coh: Cash-on-hand at each of those points.
        savings: Savings at the corner, one for all points or one per point.
        preferences: The regime's felicity, its marginal, and its inverse
            marginal, each a callable of one array.
        discount_factor: Discount factor.
        continuation: Next period's value at the corner's post-decision node.
        coh_slope: `d coh / d liquid` at each point, for the marginal channel;
            `None` for a unit slope.
        valid: Further per-point validity (e.g. an interval or case mask).

    Returns:
        Tuple of the corner's endogenous grid, value, policy, and marginal
        channels, each NaN where the corner has no feasible action.

    """
    consumption = coh - savings
    feasible = affords_an_action(consumption)
    safe = jnp.where(feasible, consumption, 1.0)
    return mask_dead_candidates(
        endog_grid=endog_grid,
        value=preferences.utility(safe) + discount_factor * continuation,
        policy=consumption,
        marginal=(
            preferences.marginal_utility(safe)
            if coh_slope is None
            else coh_slope * preferences.marginal_utility(safe)
        ),
        valid=feasible & valid,
    )


def _publish_no_action_carry(
    *,
    value: Float1D,
    marginal: Float1D,
    policy: Float1D,
    coh: Float1D,
    lowest_savings: ScalarFloat,
    lowest_feasible_savings: FloatND,
) -> tuple[Float1D, Float1D, Float1D]:
    """Publish the infeasible carry wherever a node's budget affords no action.

    A liquid node whose cash-on-hand net of the lowest savings node is not positive
    has no consumption to choose, so no candidate exists there and the envelope
    leaves every channel NaN. Such a node publishes the carry contract of a node
    with no feasible action instead:

    - value `-inf`, so a discrete choice between branches never picks it over a
      branch that affords an action;
    - policy NaN;
    - marginal zero.

    A node that affords the lowest savings node, but none with a feasible
    continuation, has a consumption to choose but only savings nodes worth `-inf`. It
    publishes the same carry, unless a candidate between the savings nodes gives it
    a value.

    NaN in the value stays reserved for a node that affords a feasible action which
    no live candidate brackets. A NaN budget decides nothing, so its channels pass
    through unchanged rather than being turned into the carry.

    Args:
        value: Published value on the liquid grid.
        marginal: Published marginal value of liquid on the liquid grid.
        policy: Published consumption policy on the liquid grid.
        coh: True cash-on-hand at each liquid node.
        lowest_savings: The lowest savings node, `savings_grid[0]`.
        lowest_feasible_savings: The lowest savings node with a feasible
            continuation (`_lowest_feasible_savings`), one or one per liquid node.

    Returns:
        Tuple of the value, marginal, and policy, each carrying the contract at
        every node whose budget affords no action.

    """
    budget = coh - lowest_savings
    no_action = ~affords_an_action(budget) & ~jnp.isnan(budget)
    affords_feasible = affords_an_action(coh - lowest_feasible_savings)
    no_action = no_action | (jnp.isnan(value) & ~affords_feasible & ~jnp.isnan(budget))
    return (
        jnp.where(no_action, -jnp.inf, value),
        jnp.where(no_action, 0.0, marginal),
        jnp.where(no_action, jnp.nan, policy),
    )


def _with_nbegm_interval_winner_status(
    *,
    winner: EnvelopeWinner,
    query_status: tuple[QueryInputStatus, ...] | None,
    continuation_read_counts: ContinuationReadCounts | None = None,
) -> EnvelopeWinner | _IntervalIntegrityWinner:
    """Keep the no-feature winner unchanged or attach standing scalar slots."""
    return (
        winner
        if query_status is None and continuation_read_counts is None
        else _IntervalIntegrityWinner(winner, query_status, continuation_read_counts)
    )


def _with_nbegm_interval_summary[Source: PytreeValue, Output: PytreeValue](
    *,
    summary: BoundedResult[Source] | None,
    output: Output,
) -> Output | BoundedResult[Output]:
    """Publish ordinary numeric channels beside an existing scalar summary."""
    if summary is None:
        return output
    return BoundedResult(
        output=output,
        bound_status=(),
        query_status=summary.query_status,
        continuation_read_counts=summary.continuation_read_counts,
    )


def _finish_nbegm_integrity_stream(
    *,
    held: _IntervalIntegrityWinner,
    query: Float1D,
    retain_query: bool,
    arithmetic: ComparisonArithmetic,
    feasibility_partition: ResolvedAxisPartition | None,
    feasible_interval_mask: BoolND | None,
) -> BoundedResult[_NBEGMStreamChannels]:
    """Finish the same numeric winner with no retained interval flag history."""
    if retain_query:
        retained = cast("_IntervalQueryWinner", held.winner)
        value, policy, marginal, saving, owner = finish_envelope_winner(
            winner=retained.winner,
            query=query,
            arithmetic=arithmetic,
            feasibility_partition=feasibility_partition,
            feasible_interval_mask=feasible_interval_mask,
        )
        output = (
            value,
            marginal,
            policy,
            saving,
            published_owner(value=value, stable_index=owner),
            retained.corner_continuation,
            retained.corner_kind,
        )
    else:
        winner = cast("EnvelopeWinner", held.winner)
        value, policy, marginal = finish_envelope_winner(
            winner=winner,
            query=query,
            arithmetic=arithmetic,
            feasibility_partition=feasibility_partition,
            feasible_interval_mask=feasible_interval_mask,
        )
        output = (
            value,
            marginal,
            policy,
            published_owner(value=value, stable_index=winner.stable_index),
        )
    return BoundedResult(
        output=output,
        bound_status=(),
        query_status=held.query_status,
        continuation_read_counts=held.continuation_read_counts,
    )
