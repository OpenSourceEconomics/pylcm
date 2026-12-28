"""Built-in artifact identities and the adapter to public ``SolutionResult``."""

import hashlib
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Annotated,
    Protocol,
    TypeGuard,
    cast,
    runtime_checkable,
)

import jax
import numpy as np
from beartype.vale import Is

from _lcm.engine import Regime
from _lcm.execution.core_program import ProgramScope, core_program_graph
from _lcm.params.edges import flat_namespaces, regime_kernel_params
from _lcm.params.mapping_leaf import MappingLeaf
from _lcm.params.sequence_leaf import SequenceLeaf
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.regime_building.finalize import FinalizedUserRegime
from _lcm.solution.contract import (
    BackwardInductionResult,
    SolvedPolicies,
    SolvedValues,
)
from _lcm.solution.generation import CanonicalModelGeneration, SolutionAuthority
from _lcm.solution.host_values import (
    _LazyReadMapping,
    device_read_view,
    is_host_value,
    lazy_read_view,
    policy_read_view,
)
from _lcm.solution.result_snapshot import own_artifact_store, own_value_store
from _lcm.typing import (
    ArtifactPayload,
    FlatParams,
    FloatND,
    HostArray,
    ParamsLeaf,
    PeriodToRegimeToSimulationPolicy,
    PeriodToRegimeToVArr,
    RegimeName,
    SimulationPolicy,
)
from lcm._solver_api.authority import _ArrayCopier
from lcm._solver_api.entries import _LazyEntry
from lcm.grids import DiscreteGrid
from lcm.solver_api import (
    EGM_CONTINUATION,
    SIMULATION_POLICY,
    SOLVER_DIAGNOSTICS,
    ArtifactChannel,
    ArtifactKey,
    ArtifactRef,
    AxisDescriptor,
    AxisRole,
    CategoryDomain,
    OmissionReason,
    PersistencePolicy,
    ResultRetention,
    SolutionMetadata,
    SolutionResult,
    ValueArraySchema,
    _replay_route_identity,
)

if TYPE_CHECKING:
    from _lcm.solution.block_major import RetainedComponentValues
else:
    lazy from _lcm.solution import block_major

    # Block retention imports this module. Check the class after both modules load.
    type RetainedComponentValues = Annotated[
        object, Is[lambda owner: isinstance(owner, block_major.RetainedComponentValues)]
    ]


@dataclass(frozen=True, kw_only=True)
class OwnedSolutionView:
    """The engine's by-reference view of a result it built in this process.

    The producing model consumes its own result through this view: the value
    arrays and published replay policies are the objects the
    solve returned, and the authority is the one bound to that solve, generated
    adaptive facts included. Nothing is copied and nothing is re-validated; the
    consumer only checks that it is the producing instance and that the
    parameters agree.
    """

    model_instance_id: str
    """Token of the model instance that ran the solve."""
    params_fingerprint: str
    """Digest of the canonical solution parameters the solve used."""
    values: PeriodToRegimeToVArr
    """The solve's value arrays, by reference."""
    simulation_policies: PeriodToRegimeToSimulationPolicy
    """The published replay policies consumed by a declared route."""
    replay_artifacts: (
        frozendict[ArtifactRef, ArtifactPayload]
        | _LazyReadMapping[ArtifactRef, ArtifactPayload]
    )
    """Every retained replay-channel payload, by reference, for plugin routes."""
    authority: SolutionAuthority
    """The solution authority bound to this solve."""
    generation: CanonicalModelGeneration | None = None
    """Strong ownership of the actual producing programs, including after eviction."""
    component_values: RetainedComponentValues | None = None
    """The host retention behind a block-major result's values, else `None`.

    A block-major result keeps no complete value on a device: `values` is
    empty, and a consumer reads one code's values at a time from here.
    """


def selected_persistable_artifact_refs(
    *,
    regimes: frozendict[RegimeName, Regime],
    authority: SolutionAuthority,
    retention: ResultRetention,
) -> frozenset[ArtifactRef]:
    """Select durable outputs from retention and actual forward child demands."""
    if retention is ResultRetention.ALL_PERSISTABLE_ARTIFACTS:
        return frozenset(
            ref
            for ref, artifact in authority.artifacts.items()
            if artifact.applicable
            and artifact.descriptor.persistence is PersistencePolicy.MODEL_VERIFIABLE
        )
    if retention is not ResultRetention.VALUES_AND_REPLAY:
        return frozenset()
    routes = frozenset(
        _replay_route_identity(regime.simulation.replay_route)
        for regime in regimes.values()
    )
    required = {
        ref
        for ref, artifact in authority.artifacts.items()
        if artifact.applicable
        and artifact.required
        and artifact.descriptor.channel is ArtifactChannel.CONTINUATION
        and artifact.descriptor.persistence is PersistencePolicy.MODEL_VERIFIABLE
        and artifact.descriptor.required_for & routes
    }
    return frozenset(required)


def build_solution_result[C: _ArrayCopier | None](  # noqa: C901, PLR0912, PLR0915
    *,
    internal_result: BackwardInductionResult,
    retention: ResultRetention,
    regimes: frozendict[RegimeName, Regime],
    regime_names: tuple[RegimeName, ...],
    user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    n_steps: int,
    model_instance_id: str,
    params_fingerprint: str,
    model_fingerprint: str,
    durable_identity: bool = True,
    authority: SolutionAuthority,
    flat_params: FlatParams,
    generation: CanonicalModelGeneration | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
    component_values: RetainedComponentValues | None = None,
    device_memory_bytes: int | None = None,
    array_copier: C,
) -> tuple[SolutionResult, C]:
    """Label existing engine outputs without changing their numerical meaning.

    The result comes with the owner that holds the template copies its stores
    were validated against.

    A block-major solve passes its host retention as `component_values`; its
    values then come from there, one lazy entry per solved coordinate, and the
    engine outputs carry no value array. A host-storage solve's values carry
    `device_memory_bytes`, its per-device budget, so that placing all of them on
    the devices at once is admitted against it. `regime_names` lists the regimes
    in the order of their ids, which the metadata records.
    """
    value_coordinates = (
        tuple(
            (period, regime_name)
            for period in range(n_steps)
            if period in internal_result.value_functions
            for regime_name in regime_names
            if regime_name in internal_result.value_functions[period]
        )
        if component_values is None
        else component_values.coordinates
    )
    # A policy a solve wrote to disk is a lazy entry that reads it back.
    replay: dict[ArtifactRef, ArtifactPayload | _LazyEntry] = dict(
        internal_result.replay_artifacts
    )
    retained_continuations: dict[ArtifactRef, ArtifactPayload] = dict(
        internal_result.retained_continuations
    )
    auxiliary: dict[ArtifactRef, ArtifactPayload] = dict(
        internal_result.auxiliary_artifacts
    )
    omissions: dict[ArtifactRef, OmissionReason] = {}
    declared_replay_policies: SolvedPolicies = frozendict(
        {
            period: frozendict(
                {
                    regime_name: payload
                    for regime_name, payload in regime_to_payload.items()
                    if regimes[regime_name].simulation.egm_policy_read is not None
                }
            )
            for period, regime_to_payload in (
                internal_result.simulation_policies.items()
            )
        }
    )

    if retention.retains_replay:
        replay.update(
            _nested_artifacts(nested=declared_replay_policies, key=SIMULATION_POLICY)
        )

    if retention is ResultRetention.ALL_PERSISTABLE_ARTIFACTS:
        for store in (retained_continuations, replay, auxiliary):
            for ref in tuple(store):
                generic_authority = authority.artifacts.get(ref)
                if (
                    generic_authority is None
                    or generic_authority.descriptor.persistence
                    is PersistencePolicy.NOT_PERSISTED
                ):
                    del store[ref]
                    omissions[ref] = OmissionReason.NOT_PERSISTED

    diagnostics = _nested_artifacts(
        nested=internal_result.diagnostics, key=SOLVER_DIAGNOSTICS
    )

    for period, regime_name in value_coordinates:
        regime = regimes[regime_name]
        user_regime = user_regimes[regime_name]

        policy_ref = ArtifactRef(
            step=period,
            regime=regime_name,
            key=SIMULATION_POLICY,
        )
        policy_descriptor = authority.replay[policy_ref]
        policy_read = regime.simulation.egm_policy_read
        can_publish_policy = regime.simulation.external_replay_route is None and (
            policy_read is not None
            or user_regime.solver.publishes_simulation_policy
            or _graph_publishes_replay(regime=regime, period=period)
        )
        if (
            can_publish_policy
            and (policy_descriptor.applicable or policy_ref in authority.artifacts)
            and policy_ref not in replay
            and policy_ref not in omissions
        ):
            if not policy_descriptor.applicable:
                omissions[policy_ref] = OmissionReason.NOT_APPLICABLE
            elif not retention.retains_replay:
                omissions[policy_ref] = OmissionReason.NOT_REQUESTED
            elif (
                retention is ResultRetention.ALL_PERSISTABLE_ARTIFACTS
                and authority.artifacts[policy_ref].descriptor.persistence
                is PersistencePolicy.NOT_PERSISTED
            ):
                omissions[policy_ref] = OmissionReason.NOT_PERSISTED
            elif policy_descriptor.required:
                msg = (
                    "A model-authoritative replay route published no required "
                    f"artifact at ({period}, {regime_name!r}, "
                    f"{SIMULATION_POLICY.type_id!r})."
                )
                raise RuntimeError(msg)
            else:
                omissions[policy_ref] = OmissionReason.UNSUPPORTED

    persistable_artifact_refs = selected_persistable_artifact_refs(
        regimes=regimes, authority=authority, retention=retention
    )
    present_refs = (
        set(retained_continuations) | set(replay) | set(auxiliary) | set(diagnostics)
    )
    for ref, artifact_authority in authority.artifacts.items():
        if ref in present_refs or ref in omissions:
            continue
        descriptor = artifact_authority.descriptor
        selected = retention is ResultRetention.ALL_PERSISTABLE_ARTIFACTS or (
            retention is ResultRetention.VALUES_AND_REPLAY
            and (
                descriptor.channel is ArtifactChannel.REPLAY
                or ref in persistable_artifact_refs
            )
        )
        if not artifact_authority.applicable:
            omissions[ref] = OmissionReason.NOT_APPLICABLE
        elif not selected:
            omissions[ref] = OmissionReason.NOT_REQUESTED
        elif descriptor.persistence is PersistencePolicy.NOT_PERSISTED:
            omissions[ref] = OmissionReason.NOT_PERSISTED
        elif artifact_authority.required:
            raise RuntimeError(
                "A model-authoritative route published no required artifact at "
                f"({ref.step}, {ref.regime!r}, {ref.key.type_id!r})."
            )
        else:
            omissions[ref] = OmissionReason.UNSUPPORTED

    frozen_replay = frozendict(replay)
    retained_store, array_copier = own_artifact_store(
        entries=frozendict(retained_continuations),
        authorities=authority.artifacts,
        array_copier=array_copier,
    )
    replay_store, array_copier = own_artifact_store(
        entries=frozen_replay,
        authorities=authority.artifacts,
        array_copier=array_copier,
    )
    auxiliary_store, array_copier = own_artifact_store(
        entries=frozendict(auxiliary),
        authorities=authority.artifacts,
        array_copier=array_copier,
    )
    diagnostics_store, array_copier = own_artifact_store(
        entries=diagnostics,
        authorities=authority.artifacts,
        array_copier=array_copier,
    )
    result = SolutionResult._built_by_engine(  # noqa: SLF001 - the engine's constructor
        values=(
            own_value_store(
                values=internal_result.value_functions,
                coordinates=value_coordinates,
                host_budget_bytes=device_memory_bytes,
            )
            if component_values is None
            else component_values.value_store()
        ),
        retained_continuations=retained_store,
        replay_artifacts=replay_store,
        auxiliary_artifacts=auxiliary_store,
        metadata=SolutionMetadata(
            retention=retention,
            n_steps=n_steps,
            regime_names=regime_names,
            solver_types=frozendict(
                {
                    regime_name: (
                        f"{type(user_regime.solver).__module__}."
                        f"{type(user_regime.solver).__qualname__}"
                    )
                    for regime_name, user_regime in user_regimes.items()
                }
            ),
            model_instance_id=model_instance_id,
            params_fingerprint=params_fingerprint,
            model_fingerprint=model_fingerprint,
            durable_identity=durable_identity,
            solver_identities=frozendict(
                {
                    regime_name: user_regime.solver.identity
                    for regime_name, user_regime in user_regimes.items()
                }
            ),
            replay_routes=frozendict(
                {
                    regime_name: _replay_route_identity(
                        regimes[regime_name].simulation.replay_route
                    )
                    for regime_name in regimes
                }
            ),
            artifact_descriptors=frozendict(authority.artifact_descriptors),
            value_schemas=frozendict(
                {
                    (period, regime_name): ValueArraySchema(
                        shape=authority.values[(period, regime_name)].shape,
                        dtype=authority.values[(period, regime_name)].dtype,
                        axis_names=(authority.values[(period, regime_name)].axis_names),
                        named_axes=_value_axes(
                            regime=regimes[regime_name],
                            period=period,
                            axis_names=authority.values[
                                (period, regime_name)
                            ].axis_names,
                            flat_params=flat_params,
                            process_grid_resolver=process_grid_resolver,
                        ),
                        categorical_domains=frozendict(
                            {
                                name: CategoryDomain(
                                    labels=grid.categories,
                                    codes=grid.codes,
                                    ordered=grid.ordered,
                                    values=grid.values,
                                )
                                for name, grid in regimes[
                                    regime_name
                                ].solution.grids.items()
                                if isinstance(grid, DiscreteGrid)
                                and name in regimes[regime_name].solution.state_names
                                and name
                                in authority.values[(period, regime_name)].axis_names
                            }
                        ),
                    )
                    for period, regime_name in value_coordinates
                }
            ),
        ),
        omissions=frozendict(omissions),
        diagnostics=diagnostics_store,
        artifact_authority=frozendict(authority.artifacts),
        engine_view=OwnedSolutionView(
            model_instance_id=model_instance_id,
            params_fingerprint=params_fingerprint,
            values=(
                internal_result.value_functions
                if _values_on_device(internal_result.value_functions)
                else device_read_view(values=internal_result.value_functions)
            ),
            simulation_policies=(
                (
                    declared_replay_policies
                    if _policies_on_device(declared_replay_policies)
                    else policy_read_view(policies=declared_replay_policies)
                )
                if retention.retains_replay
                else frozendict({})
            ),
            replay_artifacts=(
                frozen_replay
                if _holds_no_lazy_entry(frozen_replay)
                else lazy_read_view(entries=frozen_replay)
            ),
            authority=authority,
            component_values=component_values,
            generation=generation,
        ),
    )
    return result, array_copier


def _holds_no_lazy_entry(
    entries: frozendict[ArtifactRef, ArtifactPayload | _LazyEntry],
) -> TypeGuard[frozendict[ArtifactRef, ArtifactPayload]]:
    """Whether every artifact is its payload itself, none a lazy entry."""
    return not any(isinstance(entry, _LazyEntry) for entry in entries.values())


def _policies_on_device(
    policies: SolvedPolicies,
) -> TypeGuard[frozendict[int, frozendict[RegimeName, SimulationPolicy]]]:
    """Whether a solve kept these policies on the device.

    A policy in pinned host memory or written to disk is read back through a
    device view.
    """
    return not any(
        isinstance(policy, _LazyEntry)
        or any(
            is_host_value(leaf)
            for leaf in jax.tree.leaves(policy)
            if isinstance(leaf, jax.Array)
        )
        for regime_to_policy in policies.values()
        for policy in regime_to_policy.values()
    )


def _values_on_device(
    values: SolvedValues,
) -> TypeGuard[frozendict[int, frozendict[RegimeName, FloatND]]]:
    """Whether a solve kept these per-period arrays on the device.

    A value in pinned host memory or written to disk is read back through a
    device view.
    """
    return not any(
        isinstance(array, _LazyEntry) or is_host_value(array)
        for regime_to_array in values.values()
        for array in regime_to_array.values()
    )


def fingerprint_flat_params(flat_params: FlatParams) -> str:
    """Return a deterministic SHA-256 of canonical flat parameter leaves.

    The digest records every tree path, container boundary, array shape,
    dtype, and C-order byte representation. It binds an in-memory result to the
    exact canonical parameters used by a solve; it is not a model fingerprint.
    """
    digest = hashlib.sha256()
    for path, leaves in sorted(flat_namespaces(flat_params)):
        for param_name in sorted(leaves):
            _update_digest_value(
                digest=digest,
                value=leaves[param_name],
                path=(*path, param_name),
            )
    return digest.hexdigest()


@runtime_checkable
class _Digest(Protocol):
    """A running `hashlib` digest; the module exposes no public class for one."""

    def update(self, data: bytes, /) -> None: ...


def _update_digest_token(*, digest: _Digest, chunk: str | bytes) -> None:
    """Feed one length-prefixed token into the digest."""
    payload = chunk.encode() if isinstance(chunk, str) else chunk
    digest.update(len(payload).to_bytes(8, byteorder="big"))
    digest.update(payload)


def _update_digest_value(
    *,
    digest: _Digest,
    value: ParamsLeaf | HostArray,
    path: tuple[str, ...],
) -> None:
    """Feed one parameter leaf, with its tree path and container boundaries."""
    _update_digest_token(digest=digest, chunk="path")
    _update_digest_token(digest=digest, chunk=str(len(path)))
    for component in path:
        _update_digest_token(digest=digest, chunk=component)
    if isinstance(value, MappingLeaf):
        _update_digest_token(digest=digest, chunk="mapping")
        for key in sorted(value.data):
            _update_digest_value(
                digest=digest,
                value=cast("ParamsLeaf", value.data[key]),
                path=(*path, key),
            )
        return
    if isinstance(value, SequenceLeaf):
        _update_digest_token(digest=digest, chunk="sequence")
        for index, child in enumerate(value.data):
            _update_digest_value(
                digest=digest, value=cast("ParamsLeaf", child), path=(*path, str(index))
            )
        return

    # ``asarray`` keeps the declared rank; a 0-d parameter and a length-one
    # vector are distinct leaves even when their bytes agree.
    array = np.asarray(value)
    _update_digest_token(digest=digest, chunk="array")
    _update_digest_token(
        digest=digest, chunk=",".join(str(size) for size in array.shape)
    )
    _update_digest_token(digest=digest, chunk=array.dtype.str)
    _update_digest_token(digest=digest, chunk=array.tobytes(order="C"))


def _canonical_value_axis_names(*, regime: Regime) -> tuple[str, ...]:
    """Return the public names of the axes in one canonical stored value."""
    state_axes = tuple(regime.solution.state_names)
    return (*state_axes, "member")


def _value_axes(
    *,
    regime: Regime,
    period: int,
    axis_names: tuple[str, ...],
    flat_params: FlatParams,
    process_grid_resolver: ProcessGridResolver | None,
) -> tuple[AxisDescriptor, ...]:
    """Snapshot the solve's resolved nodes without retaining device buffers."""
    states = regime.solution.state_action_space(
        regime_params=regime_kernel_params(
            flat_params=flat_params, regime_name=regime.name
        ),
        process_grid_resolver=process_grid_resolver,
    ).states
    period_axes = regime.solution.period_state_axes
    if period_axes is not None:
        states = {**states, **period_axes.get(period, {})}
    axes = []
    for index, name in enumerate(axis_names):
        member = index == len(axis_names) - 1
        if member:
            coordinates = regime.members
        else:
            coordinates = tuple(np.asarray(states[name]).tolist())
        axes.append(
            AxisDescriptor(
                name=name,
                length=len(coordinates),
                role=AxisRole.MEMBER if member else AxisRole.STATE,
                coordinates=coordinates,
            )
        )
    return tuple(axes)


def _graph_publishes_replay(*, regime: Regime, period: int) -> bool:
    """Return whether the period's kernel declares a replay-scoped program."""
    graph = core_program_graph(kernel=regime.solution.period_kernels[period])
    return any(program.scope is ProgramScope.REPLAY for program in graph.values())


def _nested_artifacts[Payload](
    *,
    nested: frozendict[int, frozendict[RegimeName, Payload]],
    key: ArtifactKey,
) -> frozendict[ArtifactRef, Payload]:
    """Flatten one existing period/regime mapping into addressed artifacts."""
    return frozendict(
        (ArtifactRef(step=period, regime=regime, key=key), payload)
        for period, regime_to_payload in nested.items()
        for regime, payload in regime_to_payload.items()
    )


__all__ = [
    "EGM_CONTINUATION",
    "SIMULATION_POLICY",
    "SOLVER_DIAGNOSTICS",
]
