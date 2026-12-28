"""Value-function NaN check fired during solve and simulate.

`validate_V` runs after each backward-induction period in `backward_induction.py`
and once on the V handed to `simulate.py`. On NaN it invokes the
diagnostic-intermediates closure (built during regime canonicalization in
`regime_building/diagnostics.py`) to pinpoint which intermediate
(`U`, `F`, `CE`, `Q`) produced the NaN, then raises an
`InvalidValueFunctionError` enriched with that breakdown.

"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp
from beartype.roar import BeartypeException

from _lcm.engine import StateActionSpace
from _lcm.execution.compiler_memory import is_device_out_of_memory
from _lcm.time import format_age
from _lcm.typing import (
    FlatRegimeParams,
    FrozenJSONValue,
    PeriodToRegimeToVArr,
    QAndFArg,
    ReferenceName,
    RegimeName,
)
from _lcm.utils.logging import v_array_has_nan
from lcm.exceptions import InvalidValueFunctionError
from lcm.typing import FloatND, IntND, ScalarFloat, ScalarInt, StateOrActionName

# The fused diagnostic closure's output: a `{metric}_overall` scalar and a
# `{metric}_by_{name}` vector per metric, plus each target regime's mean
# transition probability under `regime_probs`.
type _Reductions = frozendict[str, FloatND | frozendict[RegimeName, FloatND]]


def _entry_support_cause(entered_process_names: frozenset[str]) -> str:
    """Return the entry-support bullet, naming the processes this regime enters.

    Args:
        entered_process_names: Processes entered through a declared law.

    Returns:
        The bullet, or an empty string when the regime enters no process.

    """
    if not entered_process_names:
        return ""
    named = ", ".join(f"'{name}'" for name in sorted(entered_process_names))
    return (
        f"- An entry law named a value outside the support of {named}, which "
        f"has no representation on that process's nodes. The weights are "
        f"poisoned there so the value cannot pass silently; widen the support "
        f"or enter inside it.\n"
    )


def validate_V[PartialSolution: PeriodToRegimeToVArr](
    *,
    V_arr: FloatND,
    age: float | ScalarInt | ScalarFloat,
    regime_name: RegimeName | None = None,
    partial_solution: PartialSolution | None = None,
    compute_intermediates: Callable[..., _Reductions] | None = None,
    state_action_space: StateActionSpace | None = None,
    next_regime_to_V_arr: frozendict[RegimeName, FloatND] | None = None,
    flat_params: FlatRegimeParams | None = None,
    period: int | None = None,
    entered_process_names: frozenset[str] = frozenset(),
    time_kind: Literal["age", "period"] = "age",
    logger: logging.Logger | None = None,
) -> None:
    """Validate the value function array for NaN values.

    When `compute_intermediates` is provided, NaN detection triggers a
    diagnostic run of the (already productmapped + JIT-compiled) closure to
    pinpoint which intermediate (U, F, CE, Q) contains NaN.

    Args:
        V_arr: The value function array to validate.
        age: Current coordinate, carried under the historical internal name.
        regime_name: Name of the regime (for error messages).
        partial_solution: Value function arrays for periods completed before
            the error. Attached to the exception for debug snapshots.
        compute_intermediates: Productmap + reduction closure (already
            JIT-compiled by `_build_compute_intermediates_per_period`)
            for the regime/period whose V array is being validated.
        state_action_space: StateActionSpace for the current regime/period.
        next_regime_to_V_arr: Next-period value function arrays.
        flat_params: Flat regime parameters.
        period: The current period index (forwarded to diagnostic closure).
        entered_process_names: Processes this regime enters through a declared
            law. Named in the message, because leaving such a process's support
            is the one NaN cause the engine mints deliberately.
        time_kind: Meaning of the coordinate in diagnostics.
        logger: Call-local output policy for diagnostic enrichment failures.

    The NaN reduction stays sharded via `v_array_has_nan` (jit-wrapped so GSPMD
    partitions it across the V-array's devices instead of gathering V onto the
    default device).

    Raises:
        InvalidValueFunctionError: If the value function array contains NaN values.

    """
    if not bool(v_array_has_nan(V_arr)):
        return

    n_nan = int(jnp.sum(jnp.isnan(V_arr)))
    total = int(V_arr.size)
    exc = value_function_nan_error(
        n_nan=n_nan,
        total=total,
        age=age,
        regime_name=regime_name,
        partial_solution=partial_solution,
        entered_process_names=entered_process_names,
        time_kind=time_kind,
    )

    if compute_intermediates is not None and state_action_space is not None:
        try:
            _enrich_with_diagnostics(
                exc=exc,
                compute_intermediates=compute_intermediates,
                state_action_space=state_action_space,
                next_regime_to_V_arr=next_regime_to_V_arr,
                flat_params=flat_params,
                regime_name=regime_name or "",
                age=float(age),
                period=period,
                time_kind=time_kind,
            )
        except BeartypeException:
            raise
        except Exception as error:
            exc.add_note(_missing_breakdown_note(error=error))
            diagnostic_logger = (
                logger if logger is not None else logging.getLogger("lcm")
            )
            diagnostic_logger.warning(
                "Diagnostic enrichment failed; raising original NaN error",
                exc_info=True,
            )

    raise exc


def _missing_breakdown_note(*, error: Exception) -> str:
    """Say on the NaN error why its breakdown by intermediate is missing."""
    detail = next(iter(str(error).splitlines()), "")
    reason = (
        "it did not fit into the device memory"
        if isinstance(error, MemoryError) or is_device_out_of_memory(error=error)
        else "its computation failed"
    )
    return (
        f"\nThe breakdown of the NaN values by U, F, CE and Q is missing because "
        f"{reason} ({type(error).__name__}: {detail})."
    )


def value_function_nan_error[PartialSolution: PeriodToRegimeToVArr](
    *,
    n_nan: int,
    total: int,
    age: float | ScalarInt | ScalarFloat,
    regime_name: RegimeName | None = None,
    partial_solution: PartialSolution | None = None,
    entered_process_names: frozenset[str] = frozenset(),
    time_kind: Literal["age", "period"] = "age",
) -> InvalidValueFunctionError:
    """Build the host report after an admitted NaN count is available."""
    regime_part = f" in regime '{regime_name}'" if regime_name else ""
    all_nan = n_nan == total
    fraction_hint = "all" if all_nan else f"{n_nan} of {total}"
    exc = InvalidValueFunctionError(
        f"Value function at {time_kind} {format_age(age)}{regime_part}: "
        f"{fraction_hint} values are NaN.\n\n"
        "NaN propagates through Q = U + beta * CE. Common causes:\n"
        "- A missing feasibility constraint (e.g. negative leisure passed "
        "to a fractional exponent).\n"
        "- A regime parameter is NaN.\n"
        "- The utility function returned NaN (e.g. log of a non-positive "
        "argument).\n"
        "- The regime transition function returned NaN probabilities "
        "(e.g. from a NaN survival probability or a NaN fixed param).\n"
        "- An expectation of finite values close to the largest number of the "
        "dtype overflowed. Solve and simulate the model with "
        '`ExecutionConfig(arithmetic="exact")`, which avoids this.\n'
        f"{_entry_support_cause(entered_process_names)}\n"
        "See the [NOTE] below for the per-intermediate / per-axis "
        "breakdown produced by `compute_intermediates`. When `log_path` "
        "is configured, an additional [NOTE] points to the on-disk "
        "snapshot directory written before this exception was raised. "
        "Debugging guide:\n"
        "https://pylcm.readthedocs.io/en/latest/user_guide/debugging/"
    )
    exc.partial_solution = partial_solution
    exc.regime_name = regime_name
    return exc


def _enrich_with_diagnostics(
    *,
    exc: InvalidValueFunctionError,
    compute_intermediates: Callable[..., _Reductions],
    state_action_space: StateActionSpace,
    next_regime_to_V_arr: frozendict[RegimeName, FloatND] | None,
    flat_params: FlatRegimeParams | None,
    regime_name: RegimeName,
    age: float,
    period: int | None,
    time_kind: Literal["age", "period"] = "age",
) -> None:
    """Run diagnostic intermediates and attach summary to exception.

    `compute_intermediates` evaluates the full state-action space in blocks of
    cells and reduces each block on the device, so the full-shape U/F/E/Q arrays
    never exist. It returns a flat dict of scalars + per-dimension vectors.

    Args:
        exc: The `InvalidValueFunctionError` to enrich with a diagnostic
            note and a `diagnostics` attribute.
        compute_intermediates: Fused productmap + reduction closure for the
            regime/period whose V array contained NaN.
        state_action_space: State-action space for the regime/period; used
            to build call kwargs and label per-dimension reductions.
        next_regime_to_V_arr: Immutable mapping of next-period value
            function arrays per regime (or `None`).
        flat_params: Optional mapping of flat regime parameter values.
        regime_name: Name of the regime whose V array failed validation.
        age: Age at which the V array failed validation.

    """
    all_names = (*state_action_space.state_names, *state_action_space.action_names)
    state_action_kwargs: dict[StateOrActionName, FloatND | IntND] = {
        **state_action_space.states,
        **state_action_space.actions,
    }
    # Drop any flat regime params that collide with state/action names so
    # they don't silently overwrite the grids.
    param_kwargs = (
        {k: v for k, v in flat_params.items() if k not in state_action_kwargs}
        if flat_params
        else {}
    )
    # Wrap Python scalars as JAX arrays so the call matches the dtype used
    # at trace time in `_build_compute_intermediates_per_period`; avoids a
    # retrace for the diagnostic invocation.
    call_kwargs: dict[ReferenceName, QAndFArg | None] = {
        **state_action_kwargs,
        "next_regime_to_V_arr": next_regime_to_V_arr,
        **param_kwargs,
        "age": jnp.asarray(age),
        "period": jnp.int32(period) if period is not None else None,
    }

    reductions = compute_intermediates(**call_kwargs)
    summary = _summarize_diagnostics(
        reductions=reductions,
        variable_names=all_names,
        regime_name=regime_name,
        age=age,
        period=period,
        time_kind=time_kind,
    )
    exc.diagnostics = summary.mapping()  # noqa: IMM008 - annotates the exception before it is raised
    exc.add_note(summary.note())


@dataclass(frozen=True, kw_only=True)
class _NaNFraction:
    """One metric's fraction overall and along each state or action."""

    overall: float
    """The fraction over every state-action pair."""
    by_dim: frozendict[str, tuple[float, ...]]
    """The fraction at each point of each variable, by variable name."""


@dataclass(frozen=True, kw_only=True)
class _DiagnosticSummary:
    """The NaN diagnostics of one regime and time, attached to the exception."""

    regime_name: RegimeName
    """The regime whose value function holds the NaN."""
    time_kind: Literal["age", "period"]
    """Whether the summary is keyed by age or by period."""
    time_value: float | int | None
    """The age or period of the summary."""
    fractions: frozendict[str, _NaNFraction]
    """Each metric's fractions, by its summary key."""
    regime_probs: frozendict[str, float]
    """The mean transition probability into each target regime."""

    def mapping(self) -> frozendict[str, FrozenJSONValue]:
        """Return the summary as the immutable JSON tree the exception carries."""
        return frozendict(
            {
                "regime_name": self.regime_name,
                self.time_kind: self.time_value,
                **{
                    key: frozendict(
                        {"overall": fraction.overall, "by_dim": fraction.by_dim}
                    )
                    for key, fraction in self.fractions.items()
                },
                "regime_probs": self.regime_probs,
            }
        )

    def note(self) -> str:
        """Format the summary as a human-readable note for `Exception.add_note`."""
        lines = [
            (
                f"\nDiagnostics for regime '{self.regime_name}' "
                f"at {self.time_kind} {self.time_value}:"
            ),
        ]
        u_frac = self.fractions["U_nan_fraction"].overall
        ce_frac = self.fractions["CE_nan_fraction"].overall
        f_feas = self.fractions["F_feasible_fraction"].overall
        lines.append(f"  F: {f_feas:.4f} feasible")
        lines.append(
            f"  Among feasible state-action pairs:  "
            f"U: {u_frac:.4f} NaN  |  CE: {ce_frac:.4f} NaN"
        )
        if self.regime_probs:
            # Printed, so in a canonical order: by target name.
            prob_parts = [f"{t}: {p:.4f}" for t, p in sorted(self.regime_probs.items())]
            lines.append(f"  Regime probs: {' | '.join(prob_parts)}")
        for label, key in (("U", "U_nan_fraction"), ("CE", "CE_nan_fraction")):
            fraction = self.fractions[key]
            if fraction.overall > 0 and fraction.by_dim:
                lines.append(
                    f"  {label} NaN fraction by state "
                    "(among feasible state-action pairs):"
                )
                for dim_name in sorted(fraction.by_dim):
                    values = fraction.by_dim[dim_name]
                    formatted = ", ".join(f"{v:.2f}" for v in values)
                    lines.append(f"    {dim_name:24s} [{formatted}]")
        return "\n".join(lines)


def _summarize_diagnostics(
    *,
    reductions: _Reductions,
    variable_names: tuple[str, ...],
    regime_name: RegimeName,
    age: float,
    period: int | None = None,
    time_kind: Literal["age", "period"] = "age",
) -> _DiagnosticSummary:
    """Restructure the flat reduction pytree into the frozen summary.

    Pure host-side — no device computation. Consumes the output of the
    fused compute-and-reduce function built in
    `_build_compute_intermediates_per_period`.

    Args:
        reductions: Flat mapping of reduction keys (`{metric}_overall`,
            `{metric}_by_{name}`, and `regime_probs`) to device arrays.
        variable_names: Tuple of state + action names in the order that
            matches the productmap axes.
        regime_name: Name of the regime for the summary header.
        age: Age for the summary header.
        period: Period for the summary header when it is keyed by period.
        time_kind: Whether the summary is keyed by age or by period.

    Returns:
        Per-metric overall and per-variable fractions plus the regime
        probabilities.

    """
    # `regime_probs` is the one mapping-valued reduction; every other is an array.
    arrays = frozendict(
        {k: v for k, v in reductions.items() if not isinstance(v, frozendict)}
    )
    regime_probs = frozendict(
        {
            target: float(probability)
            for value in reductions.values()
            if isinstance(value, frozendict)
            for target, probability in value.items()
        }
    )
    fractions = frozendict(
        {
            key_out: _NaNFraction(
                overall=float(arrays[f"{key_in}_overall"]),
                by_dim=frozendict(
                    {
                        name: tuple(arrays[f"{key_in}_by_{name}"].tolist())
                        for name in variable_names
                        if f"{key_in}_by_{name}" in arrays
                    }
                ),
            )
            for key_out, key_in in (
                ("U_nan_fraction", "U_nan"),
                ("CE_nan_fraction", "CE_nan"),
                ("Q_nan_fraction", "Q_nan"),
                ("F_feasible_fraction", "F_feasible"),
            )
        }
    )
    return _DiagnosticSummary(
        regime_name=regime_name,
        time_kind=time_kind,
        time_value=age if time_kind == "age" else period,
        fractions=fractions,
        regime_probs=regime_probs,
    )
