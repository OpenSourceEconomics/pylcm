"""Replay routes, their snapshots and build contexts, and kernel output."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Protocol,
    runtime_checkable,
)

import jax
import numpy as np
import numpy.typing as npt
from jaxtyping import Float

from lcm._solver_api.authority import (
    ArtifactAuthority,
)
from lcm._solver_api.contract import (
    ReplayMode,
    SolutionMetadata,
)
from lcm._solver_api.identity import (
    ArtifactKey,
    ArtifactPayload,
    ArtifactRuntimeType,
    ReplayRouteIdentity,
    SolverIdentity,
)
from lcm.typing import (
    ActionName,
    BoolND,
    FloatND,
    IntND,
    RegimeName,
    StateName,
    ValueND,
)

type ContinuationLeaf = FloatND | IntND | BoolND | jax.ShapeDtypeStruct

if TYPE_CHECKING:
    from lcm.typing import FlatParams
else:
    # `lcm.typing` resolves this alias from the engine lazily, and the engine's
    # typing module imports the solver API, so the flat parameters are named for
    # the type checker only; the engine builds them, and the claw checks nothing
    # here rather than import the engine at load time.
    type FlatParams = object


@dataclass(frozen=True, kw_only=True)
class ReplayRouteSnapshot:
    """One immutable cell passed unchanged from validation to reader construction.

    Whole-result preflight validates stored-layout cells before forward execution.
    Simulation places a cell's arrays on its agent devices, then validates that
    exact placed snapshot and context again immediately before building its reader.
    """

    artifacts: MappingProxyType[ArtifactKey, ArtifactPayload]
    """Materialized payloads of the cell, keyed by artifact key."""
    authorities: MappingProxyType[ArtifactKey, ArtifactAuthority]
    """Model-built authority of each payload."""
    metadata: SolutionMetadata
    """Descriptive metadata of the consumed result."""


@dataclass(frozen=True, kw_only=True)
class ReplayModelContext:
    """Narrow solve-grid view from which a route declares its dependencies.

    The names and node mappings describe the canonical, period-specific solution
    state/action space on which replay artifacts are defined. Simulation-only carried
    states are deliberately absent because they are not solution axes.
    """

    regime_name: RegimeName
    """Name of the regime being replayed."""
    step: int
    """Step of the solution cell; see `Model.step_of`."""
    state_names: tuple[StateName, ...]
    """Solution-state names in canonical product-map order."""

    action_names: tuple[ActionName, ...]
    """Solution-action names in canonical product-map order."""

    state_nodes: MappingProxyType[str, FloatND | IntND]
    """Period-specific grid nodes keyed exactly by ``state_names``."""

    action_nodes: MappingProxyType[str, FloatND | IntND]
    """Period-specific grid nodes keyed exactly by ``action_names``."""

    def __post_init__(self) -> None:
        if type(self.regime_name) is not str or not self.regime_name:
            raise TypeError("ReplayModelContext.regime_name must be a nonempty str.")
        if type(self.step) is not int or self.step < 0:
            raise TypeError("ReplayModelContext.step must be a nonnegative int.")
        object.__setattr__(self, "state_names", tuple(self.state_names))
        object.__setattr__(self, "action_names", tuple(self.action_names))


@dataclass(frozen=True, kw_only=True)
class ReplayRouteRequirements:
    """Exact artifact keys one external route requires in every active cell."""

    required_artifacts: frozenset[ArtifactKey]
    """Artifact keys the route reads in every active cell."""

    def __post_init__(self) -> None:
        artifacts = frozenset(self.required_artifacts)
        if any(type(key) is not ArtifactKey for key in artifacts):
            raise TypeError(
                "ReplayRouteRequirements.required_artifacts must contain exact "
                "ArtifactKeys."
            )
        object.__setattr__(self, "required_artifacts", artifacts)


@dataclass(frozen=True, kw_only=True)
class SimulationBuildContext:
    """Public, model-owned solve-grid facts for constructing one replay reader.

    This carries the same state/action view used to declare route requirements.
    Simulation-only carried states are supplied later in ``ReplayReader.states`` but
    are not artifact axes and therefore do not appear here.
    """

    step: int
    """Step of the solution cell the reader is built for."""
    regime_name: RegimeName
    """Name of the regime the reader is built for."""
    state_names: tuple[StateName, ...]
    """Solution-state names in canonical product-map order."""

    action_names: tuple[ActionName, ...]
    """Solution-action names in canonical product-map order."""

    state_nodes: MappingProxyType[str, FloatND | IntND]
    """Period-specific grid nodes keyed exactly by ``state_names``."""

    action_nodes: MappingProxyType[str, FloatND | IntND]
    """Period-specific grid nodes keyed exactly by ``action_names``."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "state_names", tuple(self.state_names))
        object.__setattr__(self, "action_names", tuple(self.action_names))


@dataclass(frozen=True, kw_only=True)
class ActionOutput:
    """Named action arrays returned by an external replay reader."""

    # Callers pass any mapping; `__post_init__` stores a read-only copy.
    actions: Mapping[
        ActionName, ValueND | npt.NDArray[np.generic] | np.generic | float | int | bool
    ]
    """Immutable mapping of action names to their scalar or per-agent values."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "actions", MappingProxyType(dict(self.actions)))


@dataclass(frozen=True, kw_only=True)
class ReplayInputs:
    """What the engine decides with, handed to a reader whose route asks for it.

    A route that sets `reads_replay_inputs = True` receives these as the reader's
    `inputs` argument. Its decision can then be recomputed at each agent's state
    from the stored solution and the parameters, as grid recomputation decides,
    without retaining a copy of either: the values are the ones the engine stores
    and the parameters the ones the simulation runs under.
    """

    period: int
    """Period the decision is made in."""

    age: FloatND | IntND
    """Age of that period."""

    next_regime_to_V_arr: Mapping[RegimeName, FloatND]
    """The stored next-period values this regime's decision reads, by target regime,
    in the engine's layout (a trailing axis of each target's members)."""

    flat_params: FlatParams
    """The engine's flat parameters (regimes and edges), as solve kernels get them."""

    taste_shock_noise: FloatND | None = None
    """Per agent, the additive EV1 taste-shock noise of every discrete-action
    combination (flattened in action order), drawn from the simulation's taste
    stream exactly as grid recomputation draws it; `None` without taste shocks."""

    current_shocks: Mapping[str, FloatND | IntND] | None = None
    """Per agent, the realised physical current-period shocks the decision is made
    under, by shock name, realised from the simulation's keys exactly as grid
    recomputation realises them; `None` without current shocks."""

    def __post_init__(self) -> None:
        values = MappingProxyType(dict(self.next_regime_to_V_arr))
        object.__setattr__(self, "next_regime_to_V_arr", values)


@runtime_checkable
class ReplayReader(Protocol):
    """JAX-transformable reader built from a validated replay snapshot."""

    def __call__(
        self,
        *,
        states: Mapping[StateName, FloatND | IntND],
        fallback_actions: Mapping[ActionName, ValueND],
    ) -> ActionOutput:
        """Return each named action as a scalar or per-agent-broadcastable array.

        ``states`` contains the regime's full per-agent simulation state, including
        any carried-only states omitted from ``SimulationBuildContext``. A reader
        whose route declares ``reads_replay_inputs = True`` is also called with
        ``inputs``, a :class:`ReplayInputs`.
        """
        ...


# Built-in identities live on the public transport boundary. The engine imports
# these same singleton objects rather than defining private lookalikes, so an
# installed solver and pylcm always address the same schema.
EGM_CONTINUATION = ArtifactKey(type_id="pylcm.egm.continuation", schema_version=2)
SIMULATION_POLICY = ArtifactKey(type_id="pylcm.simulation.policy", schema_version=1)
SOLVER_DIAGNOSTICS = ArtifactKey(type_id="pylcm.solver.diagnostics", schema_version=1)

# The coordinate an EGM carry's rows are tabulated on. It is also the state such
# a carry's marginal is taken with respect to, so a solver demanding that
# marginal and a payload publishing it name one string.
EGM_ENDOGENOUS_COORDINATE: StateName = "resources"


@runtime_checkable
class ReplayRoute(Protocol):
    """How one regime's simulated decision is obtained, declared by the model.

    Forward simulation and the pre-simulation payload check both dispatch on
    this object rather than on the concrete payload class, so a regime that
    retains no replay payload and one that retains an unfamiliar payload are
    described in the same vocabulary.
    """

    @property
    def replay_mode(self) -> ReplayMode:
        """How the decision is obtained under this route."""
        ...

    @property
    def payload_type(self) -> ArtifactRuntimeType | None:
        """Exact class of the retained payload, `None` when none is kept."""
        ...

    @property
    def policy_applicable(self) -> bool:
        """Whether this route structurally publishes a replay payload."""
        ...

    @property
    def policy_required(self) -> bool:
        """Whether every successful solve must retain that payload."""
        ...

    @property
    def consumer_route(self) -> str | None:
        """Name of the reader consuming the payload, `None` without one."""
        ...


# Durable identity of each built-in route, by replay mode and consumer route.
_BUILT_IN_ROUTE_IDS: MappingProxyType[tuple[ReplayMode, str | None], str] = (
    MappingProxyType(
        {
            (ReplayMode.VALID_RECOMPUTATION, None): "pylcm.grid_recomputation",
            (ReplayMode.UNSUPPORTED, None): "pylcm.replay_unsupported",
            (ReplayMode.EXACT_REPLAY, "egm_off_grid"): "pylcm.egm_off_grid",
            (ReplayMode.EXACT_REPLAY, "nbegm_grid"): "pylcm.nbegm_grid",
            (ReplayMode.EXACT_REPLAY, "nnbegm_finite"): "pylcm.nnbegm_finite",
            (ReplayMode.EXACT_REPLAY, "nnbegm_nested"): "pylcm.nnbegm_nested",
            (ReplayMode.VALID_RECOMPUTATION, "nnbegm_finite"): "pylcm.nnbegm_finite",
            (ReplayMode.VALID_RECOMPUTATION, "nnbegm_nested"): "pylcm.nnbegm_nested",
            (ReplayMode.UNSUPPORTED, "nnbegm_finite"): "pylcm.nnbegm_finite",
            (ReplayMode.UNSUPPORTED, "nnbegm_nested"): "pylcm.nnbegm_nested",
        }
    )
)


def _replay_route_identity(route: ReplayRoute) -> ReplayRouteIdentity:
    """Return the durable identity of a trusted built-in or executable route."""
    declared_identity = getattr(route, "identity", None)
    if type(declared_identity) is ReplayRouteIdentity:
        return declared_identity
    try:
        route_id = _BUILT_IN_ROUTE_IDS[(route.replay_mode, route.consumer_route)]
    except KeyError as error:
        raise TypeError(
            "A replay route has no durable built-in or plugin identity."
        ) from error
    return ReplayRouteIdentity(route_id=route_id, route_version=1)


@runtime_checkable
class ExecutableReplayRoute(ReplayRoute, Protocol):
    """Installed plugin route that validates artifacts and builds its own reader."""

    @property
    def identity(self) -> ReplayRouteIdentity:
        """Return the route's durable identity and exact compatibility version."""
        ...

    @property
    def plugin_identity(self) -> SolverIdentity:
        """Return the installed plugin identity implementing this route."""
        ...

    def requirements(self, *, context: ReplayModelContext) -> ReplayRouteRequirements:
        """Declare the exact artifact dependencies for this model view."""
        ...

    def validate(
        self,
        *,
        snapshot: ReplayRouteSnapshot,
        context: SimulationBuildContext,
    ) -> None:
        """Check invariants during whole-result preflight and period placement.

        Validation may run more than once per cell. It must preserve the immutable
        snapshot, authority metadata and context, and not depend on invocation count.
        The period reader receives exactly the last validated snapshot and context.
        """
        ...

    def build_reader(
        self,
        *,
        snapshot: ReplayRouteSnapshot,
        context: SimulationBuildContext,
    ) -> ReplayReader:
        """Build a JAX-transformable reader from the validated snapshot."""
        ...


@runtime_checkable
class ContinuationArtifact(Protocol):
    """A payload a period kernel publishes for the previous period's kernels.

    The engine stores and rolls it opaquely under its `artifact_key`; only a
    parent solver that declares the same key reads its fields.
    """

    @property
    def artifact_key(self) -> ArtifactKey:
        """Versioned identity of the payload's schema."""
        ...


@dataclass(frozen=True, kw_only=True)
class ContinuationCapabilities:
    """What a continuation payload can answer about itself."""

    value: bool = False
    """Whether the payload can return a continuation value at a query."""

    marginal_states: frozenset[StateName] = frozenset()
    """States the payload can differentiate its value with respect to."""

    exact_candidate_identity: bool = False
    """Whether the payload names which candidate owns a query point."""

    discontinuities: bool = False
    """Whether the payload locates its own one-sided boundaries."""


@runtime_checkable
class ContinuationReader(Protocol):
    """What a parent may ask its target's published continuation.

    A reader answers at a query rather than exposing its storage, so a parent
    that needs a value or a marginal is independent of how the target tabulated
    it. `leaves()` is the addressable content of the payload: the transfer
    catalogue plans one transfer per leaf a consumer declares.
    """

    @property
    def capabilities(self) -> ContinuationCapabilities:
        """Return what this payload can answer."""
        ...

    def value_at(self, *, query: FloatND) -> FloatND:
        """Return the continuation value at `query`."""
        ...

    def marginal_at(self, *, query: FloatND, state: StateName) -> FloatND:
        """Return the marginal of the continuation in `state` at `query`."""
        ...

    def leaves(self) -> Mapping[tuple[str, ...], ContinuationLeaf]:
        """Return original arrays, or ShapeDtypeStruct leaves for abstract templates.

        Concrete payload/storage and receiving buffer registries require actual
        arrays. Abstract leaves describe build-time schemas without allocating
        or granting authority to register a runtime buffer.

        The engine addresses a payload's buffers through the objects this
        returns: it registers them with the buffer registry, locates a released
        one among them, and substitutes a template leaf for it. A payload that
        answers with a fresh view of its storage rather than the stored object
        registers a buffer that expires at once, and fails loudly at the first
        release rather than freeing anything under a live reader.
        """
        ...


@dataclass(frozen=True, kw_only=True)
class KernelOutput:
    """One solver kernel's value and explicitly typed artifact channels.

    This is the dependency-safe producer envelope for solver extensions. Artifact
    identity is carried by :class:`ArtifactKey`, while the engine decides which
    declared artifacts it understands and consumes. The mappings are copied at
    construction and exposed as immutable views so a producer cannot mutate a
    published kernel result after returning it.

    Numerical diagnostics are kept outside this producer envelope. In-tree solvers
    that publish ``SolverDiagnostics`` use the engine-private result representation
    until that payload is represented as a public artifact.
    """

    value: FloatND | Float[np.ndarray, "*shape"]
    """The regime's value-function array on its exogenous state grid."""

    continuations: Mapping[ArtifactKey, ArtifactPayload] = MappingProxyType({})
    """Cross-period artifacts required while backward induction is running."""

    solve_time_artifacts: Mapping[ArtifactKey, ArtifactPayload] = MappingProxyType({})
    """Other artifacts consumed by the solve before the period rolls."""

    replay: Mapping[ArtifactKey, ArtifactPayload] = MappingProxyType({})
    """Artifacts a later simulation or policy replay may consume."""

    auxiliary: Mapping[ArtifactKey, ArtifactPayload] = MappingProxyType({})
    """Optional, solver-defined artifacts for inspection or persistence."""

    def __post_init__(self) -> None:
        if not hasattr(self.value, "shape") or not hasattr(self.value, "dtype"):
            raise TypeError(
                "KernelOutput.value must be one floating JAX or NumPy array leaf."
            )
        try:
            value_dtype = np.dtype(self.value.dtype)
        except TypeError as error:
            raise TypeError(
                "KernelOutput.value must be one floating JAX or NumPy array leaf."
            ) from error
        if not np.issubdtype(value_dtype, np.floating):
            raise TypeError(
                "KernelOutput.value must be one floating JAX or NumPy array leaf; "
                f"got dtype {value_dtype}."
            )

        key_to_channel: dict[ArtifactKey, str] = {}
        for field_name in (
            "continuations",
            "solve_time_artifacts",
            "replay",
            "auxiliary",
        ):
            entries = dict(getattr(self, field_name))
            if not all(type(key) is ArtifactKey for key in entries):
                raise TypeError(f"KernelOutput.{field_name} keys must be ArtifactKey.")
            for key in entries:
                if previous_channel := key_to_channel.get(key):
                    raise ValueError(
                        f"Artifact '{key.type_id}' version "
                        f"{key.schema_version} appears "
                        f"in both KernelOutput.{previous_channel} and "
                        f"KernelOutput.{field_name}; one artifact identity must belong "
                        "to exactly one semantic channel."
                    )
                key_to_channel[key] = field_name
            object.__setattr__(self, field_name, MappingProxyType(entries))
