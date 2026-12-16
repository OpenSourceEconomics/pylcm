"""Where each artifact key lives in the rolling input mappings of a solve.

The loop threads three mappings through every period: next-period values by
regime, next-period continuation payloads by regime, and gated-edge
continuations by `(source, target)`. A release or a donation acts on one array
inside them; this module finds that array by its artifact key and rebuilds the
mapping without it: a released value or gated continuation drops its key, and
every continuation leaf is replaced by its solve-lifetime template leaf.
"""

import dataclasses

import jax

from _lcm.execution.liveness import PlannedInputLiveness
from _lcm.execution.scheduler import BufferRegistry, replace_leaf_by_identity
from _lcm.execution.value_transfer import ValueArtifactAddress, ValueArtifactKind
from _lcm.solution.contract import ContinuationPayload
from _lcm.typing import RegimeName, ValueTemplate
from lcm._solver_api.replay import ContinuationLeaf
from lcm.solver_api import ArtifactKey, ContinuationReader
from lcm.typing import FloatND

type EdgeKey = tuple[RegimeName, RegimeName]


@dataclasses.dataclass(frozen=True, kw_only=True)
class SolveInputMappings[Value: ValueTemplate]:
    """The three input mappings the period loop threads, or their templates.

    `Value` tells the two apart: the rolling mappings hold computed arrays
    (`SolveInputMappings[FloatND]`), the solve-lifetime templates hold abstract
    value arrays (`SolveInputMappings[ValueTemplate]`).

    A release or a donation replaces all three mappings rather than editing
    them, so an instance must be built where it is used and never held across
    one.
    """

    next_regime_to_V_arr: frozendict[RegimeName, Value]
    """Next-period value per regime.

    The rolling mapping holds only computed values, keyed by the regimes solved
    in the period just completed; the template mapping holds an abstract array
    for every regime.
    """

    next_regime_to_continuation: frozendict[RegimeName, ContinuationPayload]
    """Next-period continuation payload per publishing regime."""

    next_edge_to_V_arr: frozendict[EdgeKey, Value]
    """Next-period gated continuation per `(source, target)` edge.

    The rolling mapping holds only the edges folded in the period just
    completed; the template mapping holds an abstract `Wbar` for every edge.
    """

    continuation_templates_by_period: frozendict[
        RegimeName, frozendict[int, ContinuationPayload]
    ] = dataclasses.field(default_factory=lambda: frozendict({}))
    """Date-specific solve-lifetime placeholders, with their producer identities."""


def locate_artifact[Value: ValueTemplate](
    *, inputs: SolveInputMappings[Value], artifact: ValueArtifactAddress
) -> Value | jax.Array | jax.ShapeDtypeStruct | None:
    """Return the array an artifact key names in the mappings, or `None`.

    The rolling mappings answer with whatever the current period holds. The
    solve-lifetime template mappings are period-invariant, so any period's
    address of a regime, an edge or a leaf finds that thing's template — which
    is how a shape or a layout is read before the period runs.
    """
    if artifact.kind is ValueArtifactKind.REGIME_VALUE:
        return inputs.next_regime_to_V_arr.get(artifact.regime)
    if artifact.kind is ValueArtifactKind.GATED_CONTINUATION:
        if artifact.target_regime is None:
            return None
        return inputs.next_edge_to_V_arr.get((artifact.regime, artifact.target_regime))
    dated = inputs.continuation_templates_by_period.get(artifact.regime)
    payload = (
        dated.get(artifact.period)
        if dated is not None
        else inputs.next_regime_to_continuation.get(artifact.regime)
    )
    if not isinstance(payload, ContinuationReader) or (
        getattr(payload, "artifact_key", None) != artifact.artifact_key
    ):
        return None
    return payload.leaves().get(artifact.leaf_path)


def substitute_artifact(
    *,
    inputs: SolveInputMappings[FloatND],
    templates: SolveInputMappings[ValueTemplate],
    artifact: ValueArtifactAddress,
) -> SolveInputMappings[FloatND]:
    """Return the mappings without the artifact's array.

    A regime value or a gated continuation drops its key: no later program reads
    it, so the mapping holds no placeholder for it. A continuation leaf is
    replaced by its template leaf, which lives for the whole solve, so that
    substitution allocates nothing and the mapping keeps its pytree structure.
    """
    old = locate_artifact(inputs=inputs, artifact=artifact)
    new = locate_artifact(inputs=templates, artifact=artifact)
    if old is None or new is None:
        msg = f"Artifact {artifact!r} is not addressed by the solve input mappings."
        raise KeyError(msg)
    if artifact.kind is ValueArtifactKind.REGIME_VALUE:
        return dataclasses.replace(
            inputs,
            next_regime_to_V_arr=frozendict(
                {
                    name: value
                    for name, value in inputs.next_regime_to_V_arr.items()
                    if name != artifact.regime
                }
            ),
        )
    if artifact.kind is ValueArtifactKind.GATED_CONTINUATION:
        return dataclasses.replace(
            inputs,
            next_edge_to_V_arr=frozendict(
                {
                    edge: value
                    for edge, value in inputs.next_edge_to_V_arr.items()
                    if edge != (artifact.regime, artifact.target_regime)
                }
            ),
        )
    if not isinstance(old, jax.Array):
        msg = f"Continuation leaf {artifact!r} has no concrete runtime leaf."
        raise TypeError(msg)
    if not isinstance(new, (jax.Array, jax.ShapeDtypeStruct)):
        msg = f"Continuation leaf {artifact!r} has no original template leaf."
        raise TypeError(msg)
    return dataclasses.replace(
        inputs,
        next_regime_to_continuation=replace_leaf_by_identity(
            tree=inputs.next_regime_to_continuation, old=old, new=new
        ),
    )


def register_rolled_inputs(
    *,
    inputs: SolveInputMappings[FloatND],
    next_period: int,
    ledger: PlannedInputLiveness,
    registry: BufferRegistry,
) -> BufferRegistry:
    """Return `registry` with every known artifact key of the mappings registered.

    Each key is registered on its current buffer. Called once per period, after
    the roll and before the first dispatch, so a buffer the roll carried forward
    is known under its new key before any count on its old key can close.
    """
    for regime_name, value in inputs.next_regime_to_V_arr.items():
        registry = _register_known(
            registry=registry,
            ledger=ledger,
            array=value,
            artifact=ValueArtifactAddress(
                kind=ValueArtifactKind.REGIME_VALUE,
                period=next_period,
                regime=regime_name,
            ),
        )
    for (source_name, target_name), value in inputs.next_edge_to_V_arr.items():
        registry = _register_known(
            registry=registry,
            ledger=ledger,
            array=value,
            artifact=ValueArtifactAddress(
                kind=ValueArtifactKind.GATED_CONTINUATION,
                period=next_period,
                regime=source_name,
                target_regime=target_name,
            ),
        )
    for regime_name, payload in inputs.next_regime_to_continuation.items():
        if not isinstance(payload, ContinuationReader):
            continue
        artifact_key = getattr(payload, "artifact_key", None)
        if not isinstance(artifact_key, ArtifactKey):
            continue
        for leaf_path, leaf in payload.leaves().items():
            registry = _register_known(
                registry=registry,
                ledger=ledger,
                array=leaf,
                artifact=ValueArtifactAddress(
                    kind=ValueArtifactKind.CONTINUATION_LEAF,
                    period=next_period,
                    regime=regime_name,
                    artifact_key=artifact_key,
                    leaf_path=leaf_path,
                ),
            )
    return registry


def _register_known(
    *,
    registry: BufferRegistry,
    ledger: PlannedInputLiveness,
    array: ContinuationLeaf,
    artifact: ValueArtifactAddress,
) -> BufferRegistry:
    """Register actual arrays only when the ledger plans their artifact key."""
    if not ledger.is_known(artifact=artifact):
        return registry
    if not isinstance(array, jax.Array):
        raise TypeError("Runtime continuation storage requires actual arrays.")
    if array.is_deleted():
        return registry
    return registry.with_registered(array=array, artifact=artifact)
