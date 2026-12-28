"""The concrete value-reading adapters executed by one forward regime unit."""

from typing import cast

import jax

from _lcm.egm.published_policy import NNBEGMSimPolicy
from _lcm.engine import Regime
from _lcm.execution.core_program import ValueRead
from _lcm.execution.value_transfer import (
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueConsumerAddress,
    ValueInputChannel,
)
from _lcm.regime_building.gated_edges import edge_may_fold_at_period
from _lcm.simulation.memory import SimulationMemory, read_value
from _lcm.simulation.output_types import mapping_of
from _lcm.simulation.replay_inputs import PreparedReplayReader, replay_payload_reads
from _lcm.simulation.value_reads import PeriodSimulationReads
from _lcm.solution.continuation_reads import rekeyed_value_reads
from _lcm.solution.host_values import DeclaredValues, StoredValues
from _lcm.typing import QAndFArg, QAndFKwargs, SimulationPolicy
from _lcm.utils.containers import unique_in_order
from lcm.solver_api import SIMULATION_POLICY, ReplayReader
from lcm.typing import FloatND, ReferenceName, RegimeName

GATE_FOLD = "simulation_gate_fold"
GATE_ROUTE = "simulation_gate_route"
POLICY_SCORE = "simulation_policy_score"


def decision_reads(
    *,
    regime: Regime,
    period: int,
    policy: SimulationPolicy | None,
    reader: PreparedReplayReader | ReplayReader | None,
) -> tuple[ValueRead, ...]:
    """Name the actual decision adapter selected for this unit."""
    reads = regime.simulation.programs.decision[period].requirements.value_reads
    if reader is not None:
        return rekeyed_value_reads(
            reads=reads, core_key="simulation_external_replay_score"
        )
    if regime.simulation.replay_route.consumer_route == "nnbegm_finite" and isinstance(
        policy, NNBEGMSimPolicy
    ):
        # Policy payloads are acquired through their separate addressed owner.
        return tuple(
            read
            for read in reads
            if read.target.kind is not ValueArtifactKind.REPLAY_ARTIFACT_LEAF
        )
    return reads


def unit_value_reads(
    *,
    regime: Regime,
    name: str,
    period: int,
    values: DeclaredValues,
    policy: SimulationPolicy | None,
    reader: PreparedReplayReader | ReplayReader | None,
) -> tuple[ValueRead, ...]:
    """Declare every occurrence, while the owner counts distinct regime units."""
    reads = list(
        decision_reads(regime=regime, period=period, policy=policy, reader=reader)
    )
    for family in (
        regime.simulation.programs.exit_full,
        regime.simulation.programs.exit_participating,
    ):
        if period in family:
            reads.extend(family[period].requirements.value_reads)
    reads.extend(gate_reads(regime=regime, name=name, period=period, values=values))
    if policy is not None and reader is None:
        for family in (
            regime.simulation.programs.policy_prepare,
            regime.simulation.programs.policy_rank,
        ):
            if period in family:
                reads.extend(
                    read
                    for read in family[period].requirements.value_reads
                    if read.target.kind is ValueArtifactKind.REPLAY_ARTIFACT_LEAF
                )
        reads.extend(
            replay_payload_reads(
                payload=policy,
                key=SIMULATION_POLICY,
                period=period,
                regime=name,
                core="simulation_policy_replay",
            )
        )
        # Legacy policy interpolation/redecision scores its emitted actions with Q.
        # A finite NNBEGM reader already replaces the ordinary decision completely.
        if not (
            regime.simulation.replay_route.consumer_route == "nnbegm_finite"
            and isinstance(policy, NNBEGMSimPolicy)
        ):
            reads.extend(
                rekeyed_value_reads(
                    reads=regime.simulation.programs.decision[
                        period
                    ].requirements.value_reads,
                    core_key=POLICY_SCORE,
                )
            )
    if isinstance(reader, PreparedReplayReader):
        reads.extend(reader.reads())
    return tuple(reads)


def period_read_targets(
    *,
    active: tuple[tuple[RegimeName, Regime], ...],
    period: int,
    values: DeclaredValues,
) -> frozenset[tuple[int, RegimeName]]:
    """Return the stored values `period` declares it reads, by `(period, regime)`.

    Every regime an agent can occupy at the period counts. Which policy or replay
    reader a regime uses does not change these targets, so none is needed;
    nothing is read to find them.
    """
    return frozenset(
        (read.target.period, read.target.regime)
        for name, regime in active
        for read in unit_value_reads(
            regime=regime,
            name=name,
            period=period,
            values=values,
            policy=None,
            reader=None,
        )
        if read.target.kind is ValueArtifactKind.REGIME_VALUE
    )


def first_period_read(
    *,
    active: tuple[tuple[RegimeName, Regime], ...],
    period: int,
    values: DeclaredValues,
) -> int:
    """Return the earliest period whose stored values `period` declares it reads.

    No later period reads an earlier one, so device copies of the values before it
    serve nobody. A period that reads no values returns itself.
    """
    return min(
        (
            target_period
            for target_period, _ in period_read_targets(
                active=active, period=period, values=values
            )
        ),
        default=period,
    )


def gate_reads(
    *,
    regime: Regime,
    name: str,
    period: int,
    values: DeclaredValues,
) -> tuple[ValueRead, ...]:
    """Declare the raw target and reference V the fold and realized gate read.

    Wbar belongs to the decision input. The realized gate consumes the raw
    target/reference values.
    """
    landing_values = values.get(period + 1, {})
    reads: list[ValueRead] = []
    if not regime.gated_edges:
        return ()
    for target in regime.simulation.reachability.regime_names_by_id:
        if target not in regime.gated_edges:
            continue
        edge = regime.gated_edges[target]
        if not edge_may_fold_at_period(
            edge=edge,
            source_name=name,
            fold_period=period + 1,
            solved_regimes=landing_values,
            source_reads_wbar=True,
        ):
            continue
        for core in (GATE_FOLD, GATE_ROUTE):
            reads.extend(
                ValueRead(
                    target=ValueArtifactAddress(
                        kind=ValueArtifactKind.REGIME_VALUE,
                        period=period + 1,
                        regime=reference,
                    ),
                    source=ValueConsumerAddress(
                        source_period=period,
                        source_regime=name,
                        core_key=core,
                        channel=ValueInputChannel.NEXT_REGIME_VALUE,
                        argument="edge_values",
                        path=(target, reference),
                    ),
                )
                for reference in unique_in_order((target, *edge.reference_regimes))
            )
    return tuple(reads)


def acquire_gate_inputs(
    *,
    reads: tuple[ValueRead, ...],
    owner: PeriodSimulationReads,
    memory: SimulationMemory | None,
    name: str,
    values: StoredValues,
) -> tuple[
    frozendict[str, frozendict[str, jax.Array]],
    PeriodSimulationReads,
    SimulationMemory | None,
]:
    """Acquire raw leaves into the exact argument paths the adapters consume.

    Every occurrence reads the original stored artifact. The reads share their
    destination copy across edge references, fold/route families, and units.
    Returns the placed leaves, the reads holding them and the memory charging
    those reads.
    """
    placed_values: dict[str, dict[str, jax.Array]] = {}
    for read in reads:
        target = read.target
        array, owner, memory = read_value(
            reads=owner,
            memory=memory,
            unit=name,
            read=read,
            value=values[target.period][target.regime],
        )
        edge_target = cast("str", read.source.path[0])
        reference = cast("str", read.source.path[1])
        placed_values.setdefault(edge_target, {})[reference] = array
    return (
        frozendict({target: frozendict(row) for target, row in placed_values.items()}),
        owner,
        memory,
    )


def acquire_decision_inputs(
    *,
    reads: tuple[ValueRead, ...],
    owner: PeriodSimulationReads,
    memory: SimulationMemory | None,
    name: str,
    next_values: frozendict[str, jax.Array],
    referenced: QAndFKwargs,
    stored_values: StoredValues,
) -> tuple[
    frozendict[RegimeName, FloatND],
    frozendict[ReferenceName, QAndFArg],
    PeriodSimulationReads,
    SimulationMemory | None,
]:
    """Acquire the selected decision's V/Wbar leaves at their exact channels.

    Returns the two channel mappings, the reads holding the placed leaves and
    the memory charging those reads.
    """
    channels: dict[ReferenceName, QAndFArg] = {
        "next_regime_to_V_arr": next_values,
        **referenced,
    }
    for read in reads:
        channel = read.source.argument or read.source.channel.value
        target = read.target
        # Stored originals are authoritative even if another adapter already read
        # this value. A derived Wbar is created once inside this regime unit.
        stored = (
            next_values[cast("str", target.target_regime)]
            if target.kind is ValueArtifactKind.GATED_CONTINUATION
            else stored_values[target.period][target.regime]
        )
        array, owner, memory = read_value(
            reads=owner, memory=memory, unit=name, read=read, value=stored
        )
        entries = dict(mapping_of(value=channels[channel], leaf=jax.Array))
        entries[cast("str", read.source.path[0])] = array
        channels[channel] = frozendict(entries)
    return (
        mapping_of(value=channels.pop("next_regime_to_V_arr"), leaf=jax.Array),
        frozendict(channels),
        owner,
        memory,
    )
