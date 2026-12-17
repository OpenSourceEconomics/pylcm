"""Observe which of a period's buffers the solve loop still holds at a barrier.

Each observer wraps one seam of the backward-induction loop, keeps only weak
references to the buffers it sees, and collects garbage before it looks, so what
it reports alive is held by a strong reference somewhere in the solve.
"""

import dataclasses
import gc
import weakref
from collections.abc import Callable
from typing import Literal, TypedDict, Unpack

import jax
import jax.numpy as jnp
import pytest

from _lcm.execution.value_transfer import ResolvedValueTransfer
from _lcm.solution import backward_induction
from _lcm.solution.diagnostic_rows import _DiagnosticRow
from _lcm.solution.diagnostics import _DiagnosticFold
from _lcm.utils.logging import LogLevel
from lcm import (
    AgeGrid,
    DiscreteGrid,
    ExecutionConfig,
    InvariantBlockSchedule,
    LinSpacedGrid,
    Model,
    categorical,
    fixed_transition,
)
from lcm.regime import Regime
from lcm.solver_api import KernelOutput
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteState,
    FloatND,
    RegimeName,
    ScalarInt,
)


class _DispatchKwargs(TypedDict):
    compiled_cores: frozendict[str, backward_induction.PlannedCore]
    capture_target: backward_induction.PeriodCaptureTarget | None
    program_order: tuple[str, ...]
    value_template: FloatND
    regime: backward_induction.Regime
    regime_name: RegimeName
    period: int
    run_kernel: Callable[..., KernelOutput]


class _KernelRunKwargs(TypedDict):
    compiled_cores: frozendict[str, backward_induction.PlannedCore]
    capture_target: backward_induction.PeriodCaptureTarget | None


class _CopyKwargs(TypedDict):
    stored: jax.Array
    transfer: ResolvedValueTransfer
    pending_work: backward_induction.PendingSolveWork | None


class _FoldKwargs(TypedDict):
    V_arr: FloatND
    regime_name: RegimeName
    period: int
    ages: backward_induction.TimeAxis
    diagnostics_enabled: bool
    stats_enabled: bool
    running_any_nan: BoolND
    running_any_inf: BoolND
    feasibility_counts: backward_induction.FeasibilityCounts | None
    continuation_read_counts: backward_induction.ContinuationReadCounts | None


class _RollKwargs(TypedDict):
    regimes: frozendict[RegimeName, backward_induction.Regime]
    ages: backward_induction.TimeAxis
    period: int
    period_solution: frozendict[RegimeName, FloatND]
    base_state_action_spaces: frozendict[
        RegimeName, backward_induction.StateActionSpace
    ]
    flat_params: backward_induction.FlatParams
    edge_templates: frozendict[
        backward_induction._EdgeKey, backward_induction.ValueTemplate
    ]


@dataclasses.dataclass(frozen=True, kw_only=True)
class PeriodLifetimes:
    """What one observed solve still held at its period barriers."""

    copy_periods: frozenset[int]
    """The periods that made at least one shared transfer copy."""

    copies_alive_at_turnover: tuple[tuple[int, int], ...]
    """Per period, at its first dispatch: earlier periods' live, undeleted copies."""

    outputs_alive_at_turnover: tuple[
        tuple[int, tuple[tuple[int, RegimeName], ...]], ...
    ]
    """Per period, at its first dispatch: earlier dispatch outputs still on device."""

    rows_alive_after_materialization: tuple[tuple[int, int], ...]
    """Per period, after its rows reached the host: its native rows still alive."""

    rows_folded: int
    """How many native diagnostic rows the solve folded."""

    blocks_alive_at_next_block: tuple[int, ...]
    """Per block after a unit's first: earlier block outputs of the unit alive."""


def _alive(*, reference: weakref.ReferenceType[jax.Array]) -> bool:
    array = reference()
    return (
        array is not None
        and not array.is_deleted()
        and array.sharding.memory_kind != "pinned_host"
    )


def observe_period_lifetimes(  # noqa: C901
    *, model: Model, params: dict[str, float], log_level: LogLevel = "off"
) -> PeriodLifetimes:
    """Solve `model`, recording what each period still holds at its barriers."""
    copies: list[tuple[int, weakref.ReferenceType[jax.Array]]] = []
    outputs: list[tuple[int, RegimeName, weakref.ReferenceType[jax.Array]]] = []
    rows: list[tuple[int, weakref.ReferenceType[_DiagnosticRow]]] = []
    copies_alive: list[tuple[int, int]] = []
    outputs_alive: list[tuple[int, tuple[tuple[int, RegimeName], ...]]] = []
    rows_alive: list[tuple[int, int]] = []
    blocks_alive: list[int] = []
    seen_periods: set[int] = set()
    real_copy = backward_induction._shared_transfer_copy
    real_dispatch = backward_induction._run_dispatch_unit
    real_fold = backward_induction._fold_period_diagnostics
    real_roll = backward_induction._roll_gated_edges

    def copy(**kwargs: Unpack[_CopyKwargs]) -> jax.Array:
        array = real_copy(**kwargs)
        copies.append((kwargs["transfer"].source.source_period, weakref.ref(array)))
        return array

    def dispatch(**kwargs: Unpack[_DispatchKwargs]) -> tuple[KernelOutput, bool]:
        period = kwargs["period"]
        if period not in seen_periods:
            seen_periods.add(period)
            gc.collect()
            copies_alive.append(
                (
                    period,
                    sum(
                        1
                        for made_in, reference in copies
                        if made_in != period and _alive(reference=reference)
                    ),
                )
            )
            outputs_alive.append(
                (
                    period,
                    tuple(
                        (made_in, regime_name)
                        for made_in, regime_name, reference in outputs
                        if _alive(reference=reference)
                    ),
                )
            )
        run = kwargs["run_kernel"]
        blocks: list[weakref.ReferenceType[jax.Array]] = []

        def run_block(**run_kwargs: Unpack[_KernelRunKwargs]) -> KernelOutput:
            if blocks:
                gc.collect()
                blocks_alive.append(
                    sum(1 for reference in blocks if _alive(reference=reference))
                )
            block = run(**run_kwargs)
            if isinstance(block.value, jax.Array):
                blocks.append(weakref.ref(block.value))
            return block

        kwargs["run_kernel"] = run_block
        output, blocked = real_dispatch(**kwargs)
        if isinstance(output.value, jax.Array):
            outputs.append((period, kwargs["regime_name"], weakref.ref(output.value)))
        return output, blocked

    def fold(**kwargs: Unpack[_FoldKwargs]) -> _DiagnosticFold:
        result = real_fold(**kwargs)
        if result.row is not None and isinstance(result.row.has_nan, jax.Array):
            rows.append((kwargs["period"], weakref.ref(result.row)))
        return result

    def roll(
        **kwargs: Unpack[_RollKwargs],
    ) -> frozendict[backward_induction._EdgeKey, FloatND]:
        gc.collect()
        rows_alive.append(
            (
                kwargs["period"],
                sum(
                    1
                    for period, reference in rows
                    if period == kwargs["period"] and reference() is not None
                ),
            )
        )
        return real_roll(**kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(backward_induction, "_shared_transfer_copy", copy)
        patch.setattr(backward_induction, "_run_dispatch_unit", dispatch)
        patch.setattr(backward_induction, "_fold_period_diagnostics", fold)
        patch.setattr(backward_induction, "_roll_gated_edges", roll)
        model.solve(params=params, log_level=log_level)
    return PeriodLifetimes(
        copy_periods=frozenset(period for period, _ in copies),
        copies_alive_at_turnover=tuple(copies_alive),
        outputs_alive_at_turnover=tuple(outputs_alive),
        rows_alive_after_materialization=tuple(rows_alive),
        rows_folded=len(rows),
        blocks_alive_at_next_block=tuple(blocks_alive),
    )


def _view_utility(
    *, consumption: ContinuousAction, pref_type: DiscreteState
) -> FloatND:
    return jnp.log1p(consumption) + 0.01 * pref_type


def _view_terminal_utility(
    *, wealth: ContinuousState, pref_type: DiscreteState
) -> FloatND:
    return wealth + 0.01 * pref_type


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _affordable(*, wealth: ContinuousState, consumption: ContinuousAction) -> BoolND:
    return consumption <= wealth


def _view_working_regime(*, states: dict[str, LinSpacedGrid | DiscreteGrid]) -> Regime:
    return Regime(
        states=states,
        state_transitions={
            "wealth": _next_wealth,
            "pref_type": fixed_transition("pref_type"),
        },
        actions={"consumption": LinSpacedGrid(start=0.0, stop=0.5, n_points=2)},
        functions={"utility": _view_utility},
        constraints={"affordable": _affordable},
    )


def shared_view_model(*, enable_jit: bool, devices: tuple[int, ...]) -> Model:
    """Two working regimes, solved one `pref_type` code at a time, read `terminal`.

    Both read the same selected block of `terminal`'s value at the last living
    age, so the period makes one shared copy per code that both commit.
    """

    @categorical(ordered=False)
    class Kind:
        low: ScalarInt
        high: ScalarInt

    @categorical(ordered=False)
    class RegimeId:
        first: ScalarInt
        second: ScalarInt
        terminal: ScalarInt

    states = {
        "wealth": LinSpacedGrid(start=0.0, stop=1.0, n_points=4),
        "pref_type": DiscreteGrid(category_class=Kind),
    }
    return Model(
        regimes={
            "first": _view_working_regime(states=states),
            "second": _view_working_regime(states=states),
            "terminal": Regime(
                states=states, functions={"utility": _view_terminal_utility}
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes=((0, "first"), (1, "first"), (1, "second")),
        edges={"first": {"terminal": (0, 1)}, "second": {"terminal": 1}},
        execution_config=ExecutionConfig(
            devices=devices,
            device_memory_bytes=None,
            invariant_block_widths={"pref_type": 1},
            invariant_block_schedule=InvariantBlockSchedule.PERIOD_MAJOR,
        ),
        enable_jit=enable_jit,
    )


def _pair_utility(*, wealth: ContinuousState) -> FloatND:
    return wealth * wealth + 0.125


def _pair_regime(*, points: int) -> Regime:
    return Regime(
        states={"wealth": LinSpacedGrid(start=0.0, stop=1.0, n_points=points)},
        functions={"utility": _pair_utility},
    )


def unread_pair_model(
    *, storage: Literal["device", "host"], devices: tuple[int, ...]
) -> Model:
    """Two terminal regimes at the last age that no earlier period reads.

    `first` is demanded once more, at the first age, so an age with no demanded
    node lies between the last age's two stored outputs and the next dispatch;
    the roll at that empty age drops both from the rolled inputs.
    """

    @categorical(ordered=False)
    class RegimeId:
        first: ScalarInt
        second: ScalarInt

    return Model(
        regimes={"first": _pair_regime(points=8), "second": _pair_regime(points=4)},
        ages=AgeGrid(exact_values=(18, 19, 20)),
        regime_id_class=RegimeId,
        edges={},
        initial_nodes=((18, "first"), (20, "first"), (20, "second")),
        execution_config=ExecutionConfig(
            devices=devices, value_storage=storage, device_memory_bytes=None
        ),
        enable_jit=True,
    )
