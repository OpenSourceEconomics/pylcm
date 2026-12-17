"""The solve loop's consumer of one period kernel's public output.

Every artifact a kernel publishes on a channel of its `KernelOutput` is read
here by its declared key or refused: the continuation channel carries the
`ContinuationArtifact` a parent reads, the replay channel the simulation policy, and
the auxiliary channel the solver diagnostics and the engine-private replay
authority. No built-in key rides the solve-time channel. An artifact
under any other key, or a known key with a payload of the wrong type, is an
immediate error naming the regime and period rather than a silent loss, so a
producer-side artifact without its engine reader cannot ship.
"""

from dataclasses import dataclass
from typing import cast

import jax.numpy as jnp

from _lcm.continuation import ContinuationPayload
from _lcm.egm.nested_published_policy import NestedEGMSimPolicy
from _lcm.egm.published_policy import EGMSimPolicy, NBEGMGridPolicy, NNBEGMSimPolicy
from _lcm.solution.contract import (
    GENERATED_REPLAY_AUTHORITY,
    GeneratedReplayAuthority,
)
from _lcm.solution.feasibility import (
    BoundInputStatus,
    ChildStatusKernelOutput,
    ContinuationCountedKernelOutput,
    ContinuationReadCounts,
    FeasibilityCounts,
    FeasibilityKernelOutput,
    QueryInputStatus,
)
from _lcm.solution.solver_diagnostics import SolverDiagnostics
from _lcm.typing import ArtifactPayload, RegimeName, SimulationPolicy, UncheckedArtifact
from lcm.solver_api import (
    SIMULATION_POLICY,
    SOLVER_DIAGNOSTICS,
    ArtifactAuthority,
    ArtifactChannel,
    ArtifactKey,
    ContinuationArtifact,
    KernelOutput,
    _canonicalize_artifact_payload,
)
from lcm.typing import FloatND

_SIMULATION_POLICY_TYPES = (
    EGMSimPolicy,
    NBEGMGridPolicy,
    NNBEGMSimPolicy,
    NestedEGMSimPolicy,
)


@dataclass(frozen=True, kw_only=True)
class ConsumedKernelOutput:
    """One regime-period output read by the solve loop, artifact by artifact.

    Every field is what the kernel published under the corresponding key, or
    `None` where it published nothing there. The loop stores each one where
    something reads it; nothing here is produced by a kernel.
    """

    value: FloatND
    """The regime's value-function array on its exogenous state grid."""

    continuation: ContinuationPayload | None
    """The declared continuation a continuation-based parent interpolates."""

    simulation_policy: SimulationPolicy | None
    """The replay-channel policy forward simulation can interpolate."""

    generated_replay_authority: GeneratedReplayAuthority | None
    """The engine-private replay facts emitted beside an adaptive policy."""

    diagnostics: SolverDiagnostics | None
    """The solver's numerical self-report, when it measures anything."""

    continuation_artifacts: frozendict[ArtifactKey, ArtifactPayload]
    """Declared continuation payloads retained independently after rolling."""

    replay_artifacts: frozendict[ArtifactKey, ArtifactPayload]
    """Every declared replay payload, including custom plugin artifacts."""

    auxiliary_artifacts: frozendict[ArtifactKey, ArtifactPayload]
    """Declared solver outputs retained only for inspection or persistence."""

    bound_status: tuple[BoundInputStatus, ...] = ()
    """Native mandatory integrity records retained independently of artifacts."""
    query_status: tuple[QueryInputStatus, ...] | None = None
    """Bounded child query records, independent of ordinary artifact ownership."""
    feasibility_counts: FeasibilityCounts | None = None
    """Trusted native GridSearch summaries; None denotes an unmeasured domain."""
    continuation_read_counts: ContinuationReadCounts | None = None
    """Optional native paired-read inventory, without retaining its input rows."""


def consume_kernel_output(
    *,
    output: KernelOutput,
    continuation_key: ArtifactKey | None,
    regime_name: RegimeName,
    period: int,
    artifact_authorities: frozendict[ArtifactKey, ArtifactAuthority] = frozendict({}),
) -> ConsumedKernelOutput:
    """Read one kernel's output by declared key; refuse anything without a reader.

    `continuation_key` names the continuation the regime's parents read, or
    is `None` for a regime that publishes none. A published continuation under
    that key's `type_id` with another `schema_version`, a missing required
    continuation, an artifact under a key with no reader, a known key with a
    payload of the wrong type, and a replay authority without the policy it
    describes are each refused with the cell's coordinates.
    """
    if not isinstance(output, KernelOutput):
        msg = (
            f"Regime '{regime_name}' in period {period} returned unsupported "
            f"kernel output type {type(output).__name__}; a period kernel returns "
            "KernelOutput."
        )
        raise TypeError(msg)

    continuations = output.continuations
    published_continuations: dict[ArtifactKey, ArtifactPayload] = {}
    continuation: ContinuationPayload | None = None
    if continuation_key is not None:
        _fail_on_version_mismatch(
            artifacts=continuations,
            expected=continuation_key,
            regime_name=regime_name,
            period=period,
        )
        if continuation_key not in continuations:
            _fail_on_unconsumed(
                channel="continuations",
                artifacts=continuations,
                regime_name=regime_name,
                period=period,
            )
            msg = (
                f"Regime '{regime_name}' in period {period} is missing required "
                f"continuation artifact '{continuation_key.type_id}' version "
                f"{continuation_key.schema_version}."
            )
            raise RuntimeError(msg)
        continuation = _typed_artifact(
            channel="continuations",
            artifacts=continuations,
            key=continuation_key,
            expected_types=(ContinuationArtifact,),
            regime_name=regime_name,
            period=period,
        )
        _fail_on_self_declared_key_mismatch(
            payload=continuation,
            key=continuation_key,
            regime_name=regime_name,
            period=period,
        )
        continuation_authority = artifact_authorities.get(continuation_key)
        if continuation_authority is not None:
            continuation = cast(
                "ContinuationPayload",
                _canonicalize_declared_artifact(
                    payload=continuation,
                    authority=continuation_authority,
                    channel=ArtifactChannel.CONTINUATION,
                    key=continuation_key,
                    regime_name=regime_name,
                    period=period,
                ),
            )
        published_continuations[continuation_key] = continuation
    _fail_on_unconsumed(
        channel="continuations",
        artifacts=continuations,
        consumed=frozenset(published_continuations),
        regime_name=regime_name,
        period=period,
    )

    replay = output.replay
    simulation_policy = _typed_artifact(
        channel="replay",
        artifacts=replay,
        key=SIMULATION_POLICY,
        expected_types=_SIMULATION_POLICY_TYPES,
        regime_name=regime_name,
        period=period,
    )
    auxiliary = output.auxiliary
    diagnostics = _typed_artifact(
        channel="auxiliary",
        artifacts=auxiliary,
        key=SOLVER_DIAGNOSTICS,
        expected_types=(SolverDiagnostics,),
        regime_name=regime_name,
        period=period,
    )
    generated_replay_authority = _typed_artifact(
        channel="auxiliary",
        artifacts=auxiliary,
        key=GENERATED_REPLAY_AUTHORITY,
        expected_types=(GeneratedReplayAuthority,),
        regime_name=regime_name,
        period=period,
    )
    if generated_replay_authority is not None and simulation_policy is None:
        msg = (
            f"Regime '{regime_name}' in period {period} published artifact "
            f"'{GENERATED_REPLAY_AUTHORITY.type_id}' with no matching "
            f"'{SIMULATION_POLICY.type_id}' policy on the replay channel."
        )
        raise RuntimeError(msg)
    published_replay = _consume_declared_artifacts(
        channel=ArtifactChannel.REPLAY,
        artifacts=replay,
        consumed=frozenset({SIMULATION_POLICY}),
        authorities=artifact_authorities,
        regime_name=regime_name,
        period=period,
    )
    declared_auxiliary = _consume_declared_artifacts(
        channel=ArtifactChannel.AUXILIARY,
        artifacts=auxiliary,
        consumed=frozenset({SOLVER_DIAGNOSTICS, GENERATED_REPLAY_AUTHORITY}),
        authorities=artifact_authorities,
        regime_name=regime_name,
        period=period,
    )
    _fail_on_unconsumed(
        channel="solve_time_artifacts",
        artifacts=output.solve_time_artifacts,
        regime_name=regime_name,
        period=period,
    )

    return ConsumedKernelOutput(
        value=jnp.asarray(output.value),
        continuation=continuation,
        simulation_policy=simulation_policy,
        generated_replay_authority=generated_replay_authority,
        diagnostics=diagnostics,
        continuation_artifacts=frozendict(published_continuations),
        replay_artifacts=published_replay,
        auxiliary_artifacts=declared_auxiliary,
        bound_status=(
            output.bound_status if type(output) is FeasibilityKernelOutput else ()
        ),
        query_status=(
            output.query_status
            if type(output) is FeasibilityKernelOutput
            or type(output) is ChildStatusKernelOutput
            else None
        ),
        feasibility_counts=(
            output.feasibility_counts
            if type(output) is FeasibilityKernelOutput
            else None
        ),
        continuation_read_counts=(
            output.continuation_read_counts
            if type(output) is FeasibilityKernelOutput
            or type(output) is ChildStatusKernelOutput
            or type(output) is ContinuationCountedKernelOutput
            else None
        ),
    )


def _consume_declared_artifacts(
    *,
    channel: ArtifactChannel,
    artifacts: frozendict[ArtifactKey, UncheckedArtifact],
    consumed: frozenset[ArtifactKey],
    authorities: frozendict[ArtifactKey, ArtifactAuthority],
    regime_name: RegimeName,
    period: int,
) -> frozendict[ArtifactKey, ArtifactPayload]:
    """Canonicalize extension artifacts once and return those exact snapshots.

    Keys in `consumed` were already read by the engine and are skipped.
    """
    canonical: dict[ArtifactKey, ArtifactPayload] = {}
    for key, payload in artifacts.items():
        authority = authorities.get(key)
        if (
            key in consumed
            or authority is None
            or authority.descriptor.channel is not channel
        ):
            continue
        canonical[key] = _canonicalize_declared_artifact(
            payload=payload,
            authority=authority,
            channel=channel,
            key=key,
            regime_name=regime_name,
            period=period,
        )
    _fail_on_unconsumed(
        channel=channel.value,
        artifacts=artifacts,
        consumed=consumed | frozenset(canonical),
        regime_name=regime_name,
        period=period,
    )
    return frozendict(canonical)


def _canonicalize_declared_artifact(
    *,
    payload: UncheckedArtifact,
    authority: ArtifactAuthority,
    channel: ArtifactChannel,
    key: ArtifactKey,
    regime_name: RegimeName,
    period: int,
) -> ArtifactPayload:
    """Canonicalize a producer payload and attach its cell to any defect."""
    if authority.descriptor.key != key or authority.descriptor.channel is not channel:
        raise RuntimeError(
            f"Regime '{regime_name}' in period {period} has inconsistent authority "
            f"for {channel.value} artifact '{key.type_id}'."
        )
    if not authority.applicable:
        raise RuntimeError(
            f"Regime '{regime_name}' in period {period} published {channel.value} "
            f"artifact '{key.type_id}' version {key.schema_version} although its "
            "declared authority is not applicable."
        )
    try:
        return _canonicalize_artifact_payload(
            payload=payload, authority=authority, array_copier=None
        )[0]
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            f"Regime '{regime_name}' in period {period} published {channel.value} "
            f"artifact '{key.type_id}' version {key.schema_version} outside its "
            f"declared authority: {error}."
        ) from error


def _typed_artifact[Payload](
    *,
    channel: str,
    artifacts: frozendict[ArtifactKey, UncheckedArtifact],
    key: ArtifactKey,
    expected_types: tuple[type[Payload], ...],
    regime_name: RegimeName,
    period: int,
) -> Payload | None:
    """Return the artifact under `key` in `artifacts` after checking its type.

    Returns `None` when the key is absent; a present artifact of a type the
    engine cannot consume is refused with the cell's coordinates.
    """
    if key not in artifacts:
        return None
    payload = artifacts[key]
    if not isinstance(payload, expected_types):
        expected = ", ".join(expected_type.__name__ for expected_type in expected_types)
        msg = (
            f"Regime '{regime_name}' in period {period} published {channel} "
            f"artifact '{key.type_id}' version {key.schema_version} with "
            f"unsupported payload type {type(payload).__name__}; expected "
            f"{expected}."
        )
        raise RuntimeError(msg)  # noqa: TRY004 - a contract violation, not bad input.
    return payload


def _fail_on_self_declared_key_mismatch(
    *,
    payload: ContinuationPayload | None,
    key: ArtifactKey,
    regime_name: RegimeName,
    period: int,
) -> None:
    """Require a continuation to claim the key it is published under.

    A payload carries its own versioned identity, so publishing it under a
    different key leaves two disagreeing answers to what the artifact is. The
    cell's coordinates and both keys are named here, where the producer is
    still known.
    """
    if payload is None:
        return
    declared = payload.artifact_key
    if declared == key:
        return
    msg = (
        f"Regime '{regime_name}' in period {period} published a continuation "
        f"under '{key.type_id}' version {key.schema_version}, but the payload "
        f"declares itself '{declared.type_id}' version {declared.schema_version}."
    )
    raise RuntimeError(msg)


def _fail_on_version_mismatch(
    *,
    artifacts: frozendict[ArtifactKey, UncheckedArtifact],
    expected: ArtifactKey,
    regime_name: RegimeName,
    period: int,
) -> None:
    mismatches = tuple(
        key
        for key in artifacts  # noqa: MOR002 - the versions in the order the solver published them
        if key.type_id == expected.type_id
        and key.schema_version != expected.schema_version
    )
    if mismatches:
        versions = ", ".join(str(key.schema_version) for key in mismatches)
        msg = (
            f"Regime '{regime_name}' in period {period} published artifact "
            f"'{expected.type_id}' with version {versions}; expected version "
            f"{expected.schema_version}."
        )
        raise RuntimeError(msg)


def _fail_on_unconsumed(
    *,
    channel: str,
    artifacts: frozendict[ArtifactKey, UncheckedArtifact],
    regime_name: RegimeName,
    period: int,
    consumed: frozenset[ArtifactKey] = frozenset(),
) -> None:
    unconsumed = frozenset(artifacts) - consumed
    if not unconsumed:
        return
    identities = ", ".join(
        f"'{key.type_id}' v{key.schema_version}" for key in sorted(unconsumed)
    )
    msg = (
        f"Regime '{regime_name}' in period {period} published unconsumed "
        f"{channel} artifacts: {identities}."
    )
    raise RuntimeError(msg)


__all__ = ["ConsumedKernelOutput", "consume_kernel_output"]
