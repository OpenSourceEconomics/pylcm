"""Observe what the simulation period loop still holds at each period turnover.

Each observer wraps one seam of the period loop and keeps only weak references to
what it sees, unless asked to keep strong ones as a positive control. It collects
garbage before it looks, so what it reports alive is held by a strong reference
somewhere in the simulation.
"""

import dataclasses
import gc
import logging
import weakref
from typing import Literal

import jax
import jax.numpy as jnp
import pytest

from _lcm.engine import PeriodRegimeSimulationData
from _lcm.execution.scheduler import shares_a_buffer
from _lcm.execution.value_transfer import ResolvedValueTransfer
from _lcm.simulation import chunk_operations, simulate, value_reads
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.residency import (
    measure_buffer_footprint,
    resident_bytes_by_device,
)
from _lcm.typing import ArgumentTree, RegimeIdsToNames
from lcm import (
    AgeGrid,
    DeterministicTransition,
    ExecutionConfig,
    LinSpacedGrid,
    Model,
    Transition,
    categorical,
)
from lcm.regime import Regime
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    FloatND,
    Int1D,
    RegimeName,
    ScalarFloat,
    ScalarInt,
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ReplicaAtTurnover:
    """One peer replica an earlier period's read made, seen at the next turnover."""

    next_period: int
    """The period whose age the loop is about to read."""

    alive: bool
    """Whether the replica is still alive and undeleted."""

    unaccounted_peer_bytes: tuple[tuple[int, int], ...]
    """Per peer device id, the replica's bytes the memory does not charge."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class TurnoverLifetimes:
    """What one observed simulation still held at its period turnovers."""

    owners_alive: tuple[tuple[int, int], ...]
    """Per later period, at its age read: finished read owners still alive."""

    replicas: tuple[ReplicaAtTurnover, ...]
    """Every peer replica made by a period, seen at the following period's age read."""

    period_locals_alive: tuple[tuple[int, int], ...]
    """Per later period, at its age read: earlier ages and old memberships alive."""

    owners_alive_at_diagnostics: tuple[int, ...]
    """Per period's diagnostics, after the reads charge is dropped: owners alive."""


def _alive(*, reference: weakref.ReferenceType[jax.Array]) -> bool:
    array = reference()
    return array is not None and not array.is_deleted()


def observe_turnover_lifetimes(  # noqa: C901, PLR0915 - one closure per observed seam
    *,
    model: Model,
    params: dict[str, float],
    initial_conditions: dict[str, jax.Array],
    keep: bool = False,
) -> TurnoverLifetimes:
    """Simulate `model`, recording what each period still holds at the next one.

    With `keep`, the observer itself holds every tracked object strongly, so each
    must read alive: the positive control of the weak observation.
    """
    kept: list[value_reads.PeriodSimulationReads | jax.Array] = []
    owners: list[weakref.ReferenceType[value_reads.PeriodSimulationReads]] = []
    copies: list[
        tuple[int, weakref.ReferenceType[jax.Array], tuple[jax.Device, ...]]
    ] = []
    period_locals: list[weakref.ReferenceType[jax.Array]] = []
    owners_alive: list[tuple[int, int]] = []
    replicas: list[ReplicaAtTurnover] = []
    locals_alive: list[tuple[int, int]] = []
    owners_at_diagnostics: list[int] = []
    real_finish = value_reads.PeriodSimulationReads.finish
    real_transfer = value_reads.apply_value_transfer
    real_age = chunk_operations.period_age
    real_counts = simulate._transition_counts
    real_diagnostics = simulate._validate_period_values

    def track[T: (value_reads.PeriodSimulationReads, jax.Array)](
        obj: T,
    ) -> weakref.ReferenceType[T]:
        if keep:
            kept.append(obj)
        return weakref.ref(obj)

    def finish(self: value_reads.PeriodSimulationReads) -> None:
        real_finish(self)
        owners.append(track(self))

    def transfer(*, value: ArgumentTree, transfer: ResolvedValueTransfer) -> jax.Array:
        copy = real_transfer(value=value, transfer=transfer)
        assert isinstance(value, jax.Array)
        peers = tuple(
            sorted(copy.devices() - value.devices(), key=lambda device: device.id)
        )
        if peers and shares_a_buffer(first=copy, second=value):
            copies.append((transfer.source.source_period, track(copy), peers))
        return copy

    def age(
        *, values: jax.Array, period: int, memory: SimulationMemory | None
    ) -> tuple[jax.Array, SimulationMemory | None]:
        gc.collect()
        if period > 0:
            owners_alive.append((period, sum(1 for o in owners if o() is not None)))
            locals_alive.append(
                (period, sum(1 for r in period_locals if _alive(reference=r)))
            )
        for source_period, reference, peers in copies:
            if source_period + 1 != period:
                continue
            copy = reference()
            live = copy is not None and not copy.is_deleted()
            missing = (
                resident_bytes_by_device(
                    live=measure_buffer_footprint(tree=copy),
                    arguments=memory.budget_snapshot(),
                    devices=peers,
                )
                if live and memory is not None
                else {}
            )
            replicas.append(
                ReplicaAtTurnover(
                    next_period=period,
                    alive=live,
                    unaccounted_peer_bytes=tuple(
                        (device.id, int(n)) for device, n in missing.items()
                    ),
                )
            )
            del copy
        result, memory = real_age(values=values, period=period, memory=memory)
        period_locals.append(track(result))
        return result, memory

    def counts(
        *,
        logger: logging.Logger,
        prev_regime_ids: Int1D,
        new_regime_ids: Int1D,
        regime_ids_to_names: RegimeIdsToNames,
        memory: SimulationMemory | None,
    ) -> tuple[tuple[tuple[int, ...], ...] | None, SimulationMemory | None]:
        period_locals.append(track(prev_regime_ids))
        return real_counts(
            logger=logger,
            prev_regime_ids=prev_regime_ids,
            new_regime_ids=new_regime_ids,
            regime_ids_to_names=regime_ids_to_names,
            memory=memory,
        )

    def diagnostics(
        *,
        logger: logging.Logger,
        age: ScalarInt | ScalarFloat,
        age_label: str,
        period_results: tuple[tuple[RegimeName, PeriodRegimeSimulationData], ...],
        memory: SimulationMemory | None,
        time_kind: Literal["age", "period"],
    ) -> SimulationMemory | None:
        gc.collect()
        owners_at_diagnostics.append(sum(1 for o in owners if o() is not None))
        return real_diagnostics(
            logger=logger,
            age=age,
            age_label=age_label,
            period_results=period_results,
            memory=memory,
            time_kind=time_kind,
        )

    solution = model.solve(params=params, log_level="off")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(value_reads.PeriodSimulationReads, "finish", finish)
        patch.setattr(value_reads, "apply_value_transfer", transfer)
        patch.setattr(chunk_operations, "period_age", age)
        patch.setattr(simulate, "_transition_counts", counts)
        patch.setattr(simulate, "_validate_period_values", diagnostics)
        model.simulate(
            params=params,
            initial_conditions=initial_conditions,
            solution=solution,
            seed=0,
            log_level="off",
        )
    return TurnoverLifetimes(
        owners_alive=tuple(owners_alive),
        replicas=tuple(replicas),
        period_locals_alive=tuple(locals_alive),
        owners_alive_at_diagnostics=tuple(owners_at_diagnostics),
    )


def _utility(*, wealth: ContinuousState, consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption) + wealth * 0.001


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ScalarFloat:
    return wealth - consumption


def _terminal_utility(*, wealth: ContinuousState) -> ScalarFloat:
    return wealth * 0.5


def retiring_model(*, devices: tuple[int, ...]) -> Model:
    """Work for two years, then retire: every period reads a later value."""

    @categorical(ordered=False)
    class RegimeId:
        working: ScalarInt
        retired: ScalarInt

    def next_regime(age: ScalarFloat) -> ScalarInt:
        return jnp.where(age >= 1, RegimeId.retired, RegimeId.working)

    wealth = LinSpacedGrid(start=1, stop=20, n_points=6)
    return Model(
        regimes={
            "working": Regime(
                states={"wealth": wealth},
                state_transitions={"wealth": _next_wealth},
                actions={"consumption": LinSpacedGrid(start=1, stop=5, n_points=5)},
                functions={"utility": _utility},
            ),
            "retired": Regime(
                states={"wealth": wealth}, functions={"utility": _terminal_utility}
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=RegimeId,
        execution_config=ExecutionConfig(devices=devices, device_memory_bytes=2**32),
        initial_nodes={0: "working"},
        edges={
            "working": Transition(
                targets={"working": (0, 1), "retired": (0, 1, 2)},
                law=DeterministicTransition(func=next_regime),
            )
        },
    )
