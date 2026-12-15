"""Failure-path and logging diagnostics for backward induction.

The hot loop folds two async NaN/Inf reductions (plus, at debug, a
min/max/mean trio) into running flags and returns each row with its
own pair of flags, which become host booleans at the period barrier. At the
first period with a NaN row, the enriched `validate_V` breakdown runs right
there, while that period's values and the next-period values it read are still
on the device. After the loop, `emit_post_loop_diagnostics` raises that error,
warns per Inf row from the row flags, and logs the debug stats, so it reads no
value back, wherever the solve stores them.
"""

import dataclasses
import logging
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp

from _lcm.engine import Regime, StateActionSpace
from _lcm.params.edges import regime_kernel_params
from _lcm.persistence.solution import DiskValueEntry
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.solution.contract import values_not_on_disk
from _lcm.solution.feasibility import ContinuationReadCounts, FeasibilityCounts
from _lcm.solution.host_values import device_read_view
from _lcm.solution.validate_V import validate_V
from _lcm.time import TimeAxis, coordinate_kind
from _lcm.transition_plans import InterpolationBasisInfo
from _lcm.typing import FlatParams, PeriodToRegimeToVArr, RegimeName
from _lcm.utils.logging import v_array_has_inf, v_array_has_nan
from lcm.exceptions import InvalidValueFunctionError
from lcm.typing import BoolND, FloatND, IntND, StateName


@dataclass(frozen=True)
class _DiagnosticRow:
    """Metadata captured during the backward-induction loop.

    Native scalar counters and the NaN/Inf flags become host metadata at the
    period barrier, so completed rows retain no device buffers. State-action
    space, regime params and the `compute_intermediates` closure are
    reconstructed on the failure path from `regimes` and `flat_params`, at the
    barrier of the first period with a NaN row.
    """

    regime_name: RegimeName
    """Name of the regime whose V-array this row summarises."""
    period: int
    """Period index in the backward-induction loop."""
    age: float
    """Internal time coordinate, read from exact host values."""
    time_kind: Literal["age", "period"] = "age"
    """Meaning of the coordinate in reports."""

    feasibility_counts: FeasibilityCounts | tuple[int, int] | None = None
    """Native counts, moved to host metadata at the period's existing barrier."""
    continuation_read_counts: ContinuationReadCounts | tuple[int, int] | None = None
    """One paired-read summary, copied once at the period barrier."""
    has_nan: BoolND | bool | None = None
    """Whether the row's V holds a NaN; a host bool once the barrier has passed."""
    has_inf: BoolND | bool | None = None
    """Whether the row's V holds an Inf; a host bool once the barrier has passed."""


class FeasibilityWarnings:
    """Empty-set and other-Inf counts combined across a block-major schedule.

    The counts of a regime-period add up over the components that solve it; a
    drain hands them out once and starts over.
    """

    def __init__(self) -> None:
        self._counts: dict[_DiagnosticRow, tuple[int, int]] = {}  # noqa: IMM001 - ledger: this object's own counts, handed out only as a drained snapshot

    def add(self, *, row: _DiagnosticRow, empty: int, other: int) -> None:
        """Add one row's counts to those of its regime-period."""
        known_empty, known_other = self._counts.get(row, (0, 0))
        self._counts[row] = known_empty + empty, known_other + other

    def drain(self) -> frozendict[_DiagnosticRow, tuple[int, int]]:
        """Return the counts combined so far and forget them."""
        counts = frozendict(self._counts)
        self._counts.clear()
        return counts


_component_feasibility_warnings: ContextVar[FeasibilityWarnings | None] = ContextVar(
    "component_feasibility_warnings", default=None
)


@contextmanager
def collect_component_feasibility_warnings(
    *,
    counts: FeasibilityWarnings,
) -> Generator[None]:
    """Combine host counts over a block-major schedule without retaining values."""
    token = _component_feasibility_warnings.set(counts)
    try:
        yield
    finally:
        _component_feasibility_warnings.reset(token)


def emit_component_feasibility_warnings(
    *,
    logger: logging.Logger,
    counts: frozendict[_DiagnosticRow, tuple[int, int]],
    scope: str = "",
) -> None:
    """Report each completed regime-period once.

    A non-empty `scope` is appended to every message to name the part of the
    model the counts cover.
    """
    if logger.isEnabledFor(logging.WARNING):
        _warn_inf_rows(
            logger=logger,
            # Printed, so in a canonical order: the solve's direction, then by name.
            diagnostic_rows=tuple(
                dataclasses.replace(row, feasibility_counts=value)
                for row, value in sorted(
                    counts.items(),  # noqa: MOR002 - one diagnostic per regime and period
                    key=lambda item: (-item[0].period, item[0].regime_name),
                )
            ),
            scope=scope,
        )


@dataclass(frozen=True, kw_only=True)
class _DiagnosticFold:
    """What one regime-period adds to the diagnostics of the solve."""

    row: _DiagnosticRow | None
    """The period's row; `None` when neither checks nor debug output are on."""
    stats: tuple[FloatND, FloatND, FloatND] | None
    """The V min, max and mean at debug output, else `None`."""
    running_any_nan: BoolND
    """The running NaN flag, with this regime-period folded in."""
    running_any_inf: BoolND
    """The running Inf flag, with this regime-period folded in."""


def _fold_period_diagnostics(
    *,
    V_arr: FloatND,
    regime_name: RegimeName,
    period: int,
    ages: TimeAxis,
    diagnostics_enabled: bool,
    stats_enabled: bool,
    running_any_nan: BoolND,
    running_any_inf: BoolND,
    feasibility_counts: FeasibilityCounts | None = None,
    continuation_read_counts: ContinuationReadCounts | None = None,
) -> _DiagnosticFold:
    """Fold one regime-period's V array into the running diagnostics.

    Runtime checks fold NaN/Inf reductions into the running scalars. Debug
    output independently adds the min/max/mean reductions. Each extra full-V
    read is a memory-bandwidth tax on larger models.

    The row's age is read from the grid's exact host-side values: a read off
    the device array here would be a blocking device-to-host copy queued
    behind the period's dispatch, charged to the host loop.

    Returns:
        The row, the debug stats and the updated running NaN and Inf flags.

    """
    if not diagnostics_enabled and not stats_enabled:
        return _DiagnosticFold(
            row=None,
            stats=None,
            running_any_nan=running_any_nan,
            running_any_inf=running_any_inf,
        )
    stats = (
        (
            _place_like(scalar=jnp.min(V_arr), running=running_any_nan),
            _place_like(scalar=jnp.max(V_arr), running=running_any_nan),
            _place_like(scalar=jnp.mean(V_arr), running=running_any_nan),
        )
        if stats_enabled
        else None
    )
    has_nan = has_inf = None
    if diagnostics_enabled:
        has_nan = _place_like(scalar=v_array_has_nan(V_arr), running=running_any_nan)
        has_inf = _place_like(scalar=v_array_has_inf(V_arr), running=running_any_inf)
    row = _DiagnosticRow(
        regime_name=regime_name,
        period=period,
        age=float(ages.exact_values[period]),
        time_kind=coordinate_kind(ages),
        feasibility_counts=feasibility_counts,
        continuation_read_counts=continuation_read_counts,
        has_nan=has_nan,
        has_inf=has_inf,
    )
    if has_nan is None or has_inf is None:
        return _DiagnosticFold(
            row=row,
            stats=stats,
            running_any_nan=running_any_nan,
            running_any_inf=running_any_inf,
        )
    observed_inf = has_inf
    if feasibility_counts is not None:
        # Collective dissolution can produce finite fallback values.
        observed_inf = _fold_flag(
            running=observed_inf, observed=feasibility_counts[0] > 0
        )
    return _DiagnosticFold(
        row=row,
        stats=stats,
        running_any_nan=running_any_nan | has_nan,
        running_any_inf=running_any_inf | observed_inf,
    )


def _fold_flag(*, running: BoolND, observed: BoolND) -> BoolND:
    """OR one observed flag into the running flag regardless of placement.

    A value array is born wherever its program's planned output layout puts it: a
    terminal regime's value on one committed device, a distributed regime's value
    sharded across the mesh. Two scalars committed to different device sets cannot
    be combined directly, so the observed flag is moved onto the running flag's
    placement first. That is one scalar transfer per (regime, period); the
    reduction over the value array itself stays partitioned across its devices.
    """
    return running | _place_like(scalar=observed, running=running)


def _materialize_period_feasibility_counts(
    *, period_rows: tuple[_DiagnosticRow, ...], enabled: bool
) -> tuple[_DiagnosticRow, ...]:
    """Return a period's rows with their counters and NaN/Inf flags on the host.

    Every row of the period crosses to the host in one transfer. Releases the
    native counter roots before another period starts.
    """
    on_device = [
        (
            row.feasibility_counts
            if row.feasibility_counts is not None and enabled
            else None,
            row.continuation_read_counts,
            None
            if row.has_nan is None or row.has_inf is None
            else (row.has_nan, row.has_inf),
        )
        for row in period_rows
    ]
    on_host = jax.device_get(on_device) if jax.tree.leaves(on_device) else on_device
    return tuple(
        dataclasses.replace(
            row,
            feasibility_counts=None
            if counts is None
            else (int(counts[0]), int(counts[1])),
            continuation_read_counts=None
            if reads is None
            else (int(reads[0]), int(reads[1])),
            has_nan=None if flags is None else bool(flags[0]),
            has_inf=None if flags is None else bool(flags[1]),
        )
        for row, (counts, reads, flags) in zip(period_rows, on_host, strict=True)
    )


def _place_like(*, scalar: FloatND | BoolND, running: BoolND) -> FloatND | BoolND:
    """Move one reduced scalar onto the running-flag placement.

    Every per-period scalar the diagnostics keep — the NaN/Inf flags and the
    min/max/mean stats — is later combined across regimes and periods, so all of
    them share the running flag's placement rather than the placement of the
    value array they were reduced from.
    """
    return jax.device_put(scalar, running.sharding)


def _emit_post_loop_diagnostics(
    *,
    logger: logging.Logger,
    diagnostic_rows: tuple[_DiagnosticRow, ...],
    nan_error: InvalidValueFunctionError | None,
    running_any_inf: BoolND,
    diagnostic_stats: tuple[tuple[FloatND, FloatND, FloatND], ...] | None,
) -> None:
    """Flush async diagnostics: raise on NaN, warn on Inf, log debug stats.

    The NaN error was built at the barrier of its period. Inf warnings are only
    entered when the running Inf accumulator is set, and read the row flags, so
    a healthy solve incurs no host-side scalar materialisation here.

    Raises:
        InvalidValueFunctionError: `nan_error`, when the solve found a NaN.

    """
    if nan_error is not None:
        raise nan_error
    if logger.isEnabledFor(logging.WARNING):
        for row in diagnostic_rows:
            if row.continuation_read_counts is not None:
                below, eligible = row.continuation_read_counts
                if below:
                    logger.warning(
                        "Regime '%s', period %s: %s of %s eligible continuation reads "
                        "lie below their first supported coordinate.",
                        row.regime_name,
                        row.period,
                        below,
                        eligible,
                    )
    if running_any_inf.item() and logger.isEnabledFor(logging.WARNING):
        _warn_inf_rows(logger=logger, diagnostic_rows=diagnostic_rows)
    if diagnostic_stats:
        mins, maxs, means = zip(*diagnostic_stats, strict=True)
        _log_per_period_stats(
            logger=logger,
            diagnostic_rows=diagnostic_rows,
            mins=jnp.stack(mins),
            maxs=jnp.stack(maxs),
            means=jnp.stack(means),
        )


def period_nan_error(
    *,
    logger: logging.Logger,
    period_rows: tuple[_DiagnosticRow, ...],
    period: int,
    period_values: frozendict[RegimeName, FloatND],
    next_values: frozendict[RegimeName, FloatND],
    stored_values: frozendict[int, frozendict[RegimeName, FloatND | DiskValueEntry]],
    store_on_host: bool,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    process_grid_resolver: ProcessGridResolver | None = None,
) -> InvalidValueFunctionError | None:
    """Return the enriched error of the period's first NaN row, if it has one.

    Runs at the period barrier, after the row flags became host booleans, while
    the period's values and the next-period values its programs read are still
    on the device. The error's partial solution is the values solved so far,
    read back from value storage only if someone reads it.
    """
    rows = tuple(row for row in period_rows if row.has_nan)
    if not rows:
        return None
    partial = frozendict({**stored_values, period: period_values})
    try:
        _raise_first_nan_row(
            logger=logger,
            diagnostic_rows=rows,
            solution=frozendict({period: period_values, period + 1: next_values}),
            partial_solution=(
                partial
                if not store_on_host and values_not_on_disk(partial)
                else device_read_view(values=partial)
            ),
            regimes=regimes,
            flat_params=flat_params,
            process_grid_resolver=process_grid_resolver,
        )
    except InvalidValueFunctionError as error:
        return error
    return None


def _raise_first_nan_row(
    *,
    logger: logging.Logger,
    diagnostic_rows: tuple[_DiagnosticRow, ...],
    solution: PeriodToRegimeToVArr,
    partial_solution: PeriodToRegimeToVArr,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    process_grid_resolver: ProcessGridResolver | None = None,
) -> None:
    """Find the first NaN-bearing (regime, period) and raise.

    Failure-path only — walks rows until the first NaN hit.
    """
    for row in diagnostic_rows:
        V_arr = solution[row.period][row.regime_name]
        if jnp.any(jnp.isnan(V_arr)).item():
            _raise_at(
                logger=logger,
                row=row,
                solution=solution,
                partial_solution=partial_solution,
                regimes=regimes,
                flat_params=flat_params,
                process_grid_resolver=process_grid_resolver,
            )


def _raise_at(
    *,
    logger: logging.Logger,
    row: _DiagnosticRow,
    solution: PeriodToRegimeToVArr,
    partial_solution: PeriodToRegimeToVArr,
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    process_grid_resolver: ProcessGridResolver | None = None,
) -> None:
    """Run the enriched NaN diagnostic on a single offending row and raise."""
    regime = regimes[row.regime_name]
    regime_params = regime_kernel_params(flat_params, regime_name=row.regime_name)
    # `compute_intermediates` was built from the regime's full `flat_param_names`
    # (per-iteration params + fixed params); the live solve loop merges
    # `resolved_fixed_params` into `regime_params` implicitly via the partialled
    # closures, but we have to do it by hand here to call the diagnostic
    # directly. Same merge order as `engine.state_action_space` and
    # `simulation.result`.
    effective_regime_params = frozendict(
        {**regime.resolved_fixed_params, **regime_params}
    )
    state_action_space = regime.solution.state_action_space(
        regime_params=regime_params, process_grid_resolver=process_grid_resolver
    )
    # The live solve tabulated period t on period t's grid, so the diagnostic has to as
    # well — otherwise a moving current-state grid reports U/F/E/Q fractions on state
    # values the failing solve never saw.
    state_action_space = dataclasses.replace(
        state_action_space,
        states=_states_for_period(
            regime=regime,
            state_action_space=state_action_space,
            period=row.period,
        ),
    )
    next_regime_to_V_arr = _reconstruct_next_regime_to_V_arr(
        period=row.period, solution=solution
    )
    # The intermediates closure mirrors the brute-force Q evaluation. It cannot
    # reproduce the failing computation, so the error is raised without the
    # U/F/E/Q breakdown, for a regime that:
    # - is solved from interpolated continuations;
    # - reads a gated edge's continuation or a leg fallback's reference value,
    #   which the solve derives per period and the stored values do not hold.
    compute_intermediates = (
        None
        if regime.solution.solves_from_continuation
        or regime.gated_edges
        or regime.edge_reference_regimes
        else regime.solution.compute_intermediates.get(row.period)
    )
    V_arr = solution[row.period][row.regime_name]
    validate_V(
        logger=logger,
        V_arr=V_arr,
        age=row.age,
        regime_name=row.regime_name,
        partial_solution=partial_solution,
        compute_intermediates=compute_intermediates,
        state_action_space=state_action_space,
        next_regime_to_V_arr=next_regime_to_V_arr,
        flat_params=effective_regime_params,
        period=row.period,
        time_kind=row.time_kind,
        entered_process_names=frozenset(
            law.next_state_name.removeprefix("next_")
            for plan in regime.solution.transition_plans.values()
            for law in plan.outputs.values()
            if isinstance(law.continuation_coordinate, InterpolationBasisInfo)
        ),
    )


def _states_for_period(
    *, regime: Regime, state_action_space: StateActionSpace, period: int
) -> frozendict[StateName, FloatND | IntND]:
    """Current-period state axes, overriding age-varying states with period-t nodes.

    For a regime with `AgeSpecializedGrid` states, replace the representative base
    axis with this period's grid nodes so period-t's value function is tabulated on
    period-t's grid (consistent with the continuation interpolation, which reads
    V_{t+1} on period-(t+1)'s grid). Same shape as the base, so the shared compiled
    kernel is not retraced. Age-invariant regimes return the base axis unchanged.
    """
    # getattr (not direct access) so a duck-typed mock regime without the field works.
    axes = getattr(regime.solution, "period_state_axes", None)
    if axes is not None and period in axes:
        return frozendict({**state_action_space.states, **axes[period]})
    return state_action_space.states


def _reconstruct_next_regime_to_V_arr(
    *,
    period: int,
    solution: PeriodToRegimeToVArr,
) -> frozendict[RegimeName, FloatND]:
    """Recreate the rolling `next_regime_to_V_arr` that was used at `period`.

    The solve hands a period's programs the values of the regimes solved at
    `period + 1`, which are the only ones those programs read; the last period
    reads none.
    """
    return frozendict(solution.get(period + 1, {}))


def _warn_inf_rows(
    *,
    logger: logging.Logger,
    diagnostic_rows: tuple[_DiagnosticRow, ...],
    scope: str = "",
) -> None:
    """Emit a warning per (regime, period) with Inf values.

    Only invoked on the failure path (`running_any_inf` was True). Reads the
    row flags the period barrier made host booleans.
    """
    for row in diagnostic_rows:
        if row.feasibility_counts is not None:
            empty_count, other_inf_count = (
                int(count) for count in row.feasibility_counts
            )
            collected = _component_feasibility_warnings.get()
            if collected is not None:
                key = dataclasses.replace(
                    row, feasibility_counts=None, has_nan=None, has_inf=None
                )
                collected.add(row=key, empty=empty_count, other=other_inf_count)
                continue
            if empty_count:
                logger.warning(
                    "%s state(s) with no feasible action for regime '%s', "
                    "period %s (%s %s)%s",
                    empty_count,
                    row.regime_name,
                    row.period,
                    row.time_kind,
                    row.age if row.time_kind == "age" else row.period,
                    scope,
                )
            if other_inf_count:
                logger.warning(
                    "Inf in V_arr for %s other state(s) for regime '%s', "
                    "period %s (%s %s)%s",
                    other_inf_count,
                    row.regime_name,
                    row.period,
                    row.time_kind,
                    row.age if row.time_kind == "age" else row.period,
                    scope,
                )
            continue
        if row.has_inf:
            logger.warning(
                "Inf in V_arr for regime '%s' at %s %s",
                row.regime_name,
                row.time_kind,
                row.age if row.time_kind == "age" else row.period,
            )


def _log_per_period_stats(
    *,
    logger: logging.Logger,
    diagnostic_rows: tuple[_DiagnosticRow, ...],
    mins: FloatND,
    maxs: FloatND,
    means: FloatND,
) -> None:
    """Emit one debug log line per (regime, period) with V min/max/mean."""
    for row, V_min, V_max, V_mean in zip(
        diagnostic_rows, mins.tolist(), maxs.tolist(), means.tolist(), strict=True
    ):
        logger.debug(
            "  %s  %s %s   V min=%.3g  max=%.3g  mean=%.3g",
            row.regime_name,
            row.time_kind,
            row.age if row.time_kind == "age" else row.period,
            V_min,
            V_max,
            V_mean,
        )
