"""Small solver implemented exclusively against pylcm's public extension API."""

import dataclasses
import functools
import logging
from collections.abc import Callable
from typing import Literal, Self, cast

import jax
import jax.numpy as jnp
import numpy as np

from lcm.solver_api import (
    ActionOutput,
    ArtifactAuthority,
    ArtifactChannel,
    ArtifactDescriptor,
    ArtifactKey,
    AxisAuthority,
    AxisDescriptor,
    AxisRole,
    ContinuationArtifact,
    ExecutableReplayRoute,
    KernelOutput,
    LeafAuthority,
    LeafDescriptor,
    PersistencePolicy,
    ReplayMode,
    ReplayModelContext,
    ReplayReader,
    ReplayRouteIdentity,
    ReplayRouteRequirements,
    ReplayRouteSnapshot,
    SimulationBuildContext,
    SolverExecutionCapabilities,
    SolverIdentity,
)
from lcm.solvers import (
    ContinuationSpec,
    CoreBuildContext,
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    DeclaredReplay,
    OutputRole,
    ProgramScope,
    ReducedAxis,
    SolutionKernels,
    SolveBuildContext,
    Solver,
    SolverBuildContext,
    StateActionSpace,
    StateAxesLeading,
    TimeAxis,
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueConsumerAddress,
    ValueInputChannel,
    ValueRead,
    solve_context,
)
from lcm.typing import ActionName, FlatParams, Float1D, FloatND, RegimeName, StateName

COUNTER_KEY = ArtifactKey(
    type_id="tests.conformance_solver.counter",
    schema_version=1,
)
POLICY_KEY = ArtifactKey(
    type_id="tests.conformance_solver.middle_tie_policy",
    schema_version=1,
)
SCRATCH_KEY = ArtifactKey(
    type_id="tests.conformance_solver.scratch",
    schema_version=1,
)
OPTIONAL_REPLAY_KEY = ArtifactKey(
    type_id="tests.conformance_solver.optional_replay",
    schema_version=1,
)

_PLUGIN_IDENTITY = SolverIdentity(
    plugin_id="tests.conformance_solver",
    plugin_version="1.0.0",
)
_ROUTE_IDENTITY = ReplayRouteIdentity(
    route_id="tests.conformance_solver.middle_tie",
    route_version=1,
)


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=["count"],
    meta_fields=[],
)
@dataclasses.dataclass(frozen=True, kw_only=True)
class Counter:
    """Non-EGM continuation carrying the remaining-horizon count."""

    count: FloatND

    @property
    def artifact_key(self) -> ArtifactKey:
        """Return the continuation's versioned artifact identity."""
        return COUNTER_KEY


def _counter_authority(*, template: Counter) -> ArtifactAuthority:  # noqa: LCM002 - Counter is the concrete continuation dataclass, not collections.Counter.
    """Describe the shared scalar continuation through the public API."""
    dtype = str(template.count.dtype)
    leaf = LeafAuthority(
        path=("attribute:count",),
        runtime_type=jax.Array,
        shape=(),
        dtype=dtype,
        axis_names=(),
    )
    return ArtifactAuthority(
        descriptor=ArtifactDescriptor(
            key=COUNTER_KEY,
            channel=ArtifactChannel.CONTINUATION,
            persistence=PersistencePolicy.NOT_PERSISTED,
            payload_type_id="tests.conformance_solver.Counter",
            leaf_descriptors=(
                LeafDescriptor(
                    path=leaf.path,
                    shape=leaf.shape,
                    dtype=leaf.dtype,
                    axis_names=leaf.axis_names,
                ),
            ),
            required=True,
        ),
        payload_runtime_type=Counter,
        template=template,
        container_runtime_types=frozendict({(): Counter}),
        leaves=frozendict({leaf.path: leaf}),
        required=True,
    )


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=["values"],
    meta_fields=[],
)
@dataclasses.dataclass(frozen=True, kw_only=True)
class Policy:
    """Plugin-defined replay PyTree wrapping the selected action values."""

    values: FloatND


@dataclasses.dataclass(frozen=True)
class _MiddleTieReduction:
    """Planner identity for maximum-value reduction with a middle tie winner."""

    @property
    def semantic_key(self) -> tuple[str, int]:
        """Return the stable numerical identity of this reduction."""
        return ("middle-tie-maximum", 1)

    @property
    def exactness(self) -> Literal["exact"]:
        """Return `"exact"`: the fold is order independent."""
        return "exact"


MIDDLE_TIE_REDUCTION = _MiddleTieReduction()


def _value_and_counter(
    *,
    wealth: Float1D,
    productivity: Float1D,
    next_count: FloatND,
) -> tuple[FloatND, Counter]:  # noqa: LCM002 - Counter is the concrete continuation dataclass, not collections.Counter.
    """Return the common value and continuation without replay assembly."""
    count = next_count + 1.0
    value = count * (wealth[:, None] + 0.0 * productivity[None, :])
    return value, Counter(count=count)


def _solve_values_core(
    *,
    wealth: Float1D,
    productivity: Float1D,
    consumption: Float1D,  # noqa: ARG001
    next_count: FloatND,
    candidate_width: int,  # noqa: ARG001
) -> tuple[FloatND, Counter]:  # noqa: LCM002 - Counter is the concrete continuation dataclass, not collections.Counter.
    """Solve values while deliberately constructing no replay payload."""
    return _value_and_counter(
        wealth=wealth,
        productivity=productivity,
        next_count=next_count,
    )


def _solve_replay_core(
    *,
    wealth: Float1D,
    productivity: Float1D,
    consumption: Float1D,
    next_count: FloatND,
    candidate_width: int,  # noqa: ARG001
) -> tuple[FloatND, Counter, Policy, FloatND]:  # noqa: LCM002 - Counter is the concrete continuation dataclass, not collections.Counter.
    """Solve values and assemble the selected replay artifact."""
    value, counter = _value_and_counter(
        wealth=wealth,
        productivity=productivity,
        next_count=next_count,
    )
    middle = consumption[consumption.shape[0] // 2]
    policy = Policy(
        values=jnp.full(
            (wealth.shape[0], productivity.shape[0]),
            middle,
            dtype=wealth.dtype,
        )
    )
    return value, counter, policy, jnp.zeros_like(value)


def _build_scratch_core(
    *,
    wealth: Float1D,
    productivity: Float1D,
    consumption: Float1D,  # noqa: ARG001
    next_count: FloatND,
    candidate_width: int,  # noqa: ARG001
) -> tuple[FloatND, FloatND]:
    """Build the independently selected model-verifiable auxiliary artifact."""
    value, _counter = _value_and_counter(
        wealth=wealth,
        productivity=productivity,
        next_count=next_count,
    )
    return value, jnp.zeros_like(value)


def _publishing_member_axis[Result: tuple[FloatND | Counter | Policy, ...]](  # noqa: LCM002 - Counter is the concrete continuation dataclass, not collections.Counter.
    *, core: Callable[..., Result]
) -> Callable[..., Result]:
    """Return `core` publishing its value with the regime's member axis.

    Every regime owns value arrays with a trailing axis over its members. The
    fixture solves one member, so its value gains a trailing axis of length one.
    """
    return functools.partial(_value_with_member_axis, core=core)


def _value_with_member_axis[Result: tuple[FloatND | Counter | Policy, ...]](  # noqa: LCM002 - Counter is the concrete continuation dataclass, not collections.Counter.
    *, core: Callable[..., Result], **arguments: FloatND | int
) -> Result:
    """Run `core` and append the trailing member axis to its first output."""
    value, *rest = core(**arguments)
    return cast("Result", (cast("FloatND", value)[..., None], *rest))


def _terminal_value_and_counter() -> tuple[FloatND, Counter]:  # noqa: LCM002 - Counter is the concrete continuation dataclass, not collections.Counter.
    """Publish the terminal scalar value and the counter's zero boundary."""
    zero = jnp.asarray(0.0)
    return zero, Counter(count=zero)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _TerminalArgumentBuilder:
    """Build the empty dynamic argument map for the terminal scalar core."""

    def __call__(self, _context: CoreBuildContext) -> frozendict[str, jax.Array]:
        """Return the terminal core's public empty argument view."""
        return frozendict({})


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ArgumentBuilder:
    """Build dynamic arguments for one reference-solver core."""

    regime_name: RegimeName

    def __call__(self, context: CoreBuildContext) -> frozendict[str, jax.Array]:
        """Read only public state, action, and continuation views."""
        context = solve_context(context)
        state_action_space = context.state_action_space
        continuation = cast(
            "Counter",  # noqa: LCM002 - Counter is the concrete continuation dataclass, not collections.Counter.
            context.next_regime_to_continuation[self.regime_name],
        )
        return frozendict(
            {
                "wealth": state_action_space.states["wealth"],
                "productivity": state_action_space.states["productivity"],
                "consumption": state_action_space.actions["consumption"],
                "next_count": continuation.count,
            }
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _PeriodKernel:
    """Uniform period adapter dispatching one retention-scoped core."""

    programs: frozendict[str, CoreProgram]
    order: tuple[str, ...] = ()
    """The programs' names in the order the kernel declares; empty for one program."""

    def core_programs(self) -> frozendict[str, CoreProgram]:
        """Return the core graph consumed by the common planner."""
        return self.programs

    def core_program_order(self) -> tuple[str, ...]:
        """Return the declared order of the programs."""
        return self.order

    def with_fixed_params(
        self,
        *,
        fixed_flat_params: FlatParams,  # noqa: ARG002
    ) -> Self:
        """Return this parameter-free kernel unchanged."""
        return self

    def __call__[Ignored, CoreResult](
        self,
        *,
        compiled_cores: frozendict[str, Callable[..., CoreResult]],
        state_action_space: StateActionSpace,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        next_regime_to_continuation: frozendict[RegimeName, ContinuationArtifact],
        flat_params: FlatParams,  # noqa: ARG002
        period: int,
        ages: TimeAxis,
        logger: logging.Logger,  # noqa: ARG002
        **_unused: Ignored,
    ) -> KernelOutput:
        """Execute only the planner-selected retention-scoped core."""
        context = SolveBuildContext(
            state_action_space=state_action_space,
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=next_regime_to_continuation,
            flat_params=frozendict({}),
            period=period,
            ages=ages,
        )
        selected_name = "replay" if "replay" in compiled_cores else "values"
        arguments = self.programs[selected_name].argument_builder(context)
        raw_output = compiled_cores[selected_name](**arguments)
        if selected_name == "replay":
            value, continuation, policy, optional_replay = cast(
                "tuple[FloatND, Counter, Policy, FloatND]",  # noqa: LCM002 - Counter is the concrete continuation dataclass, not collections.Counter.
                raw_output,
            )
            scratch = (
                cast(
                    "tuple[FloatND, FloatND]",
                    compiled_cores["scratch"](**arguments),
                )[1]
                if "scratch" in compiled_cores
                else None
            )
            return KernelOutput(
                value=value,
                continuations=frozendict({COUNTER_KEY: continuation}),
                replay=frozendict(
                    {
                        POLICY_KEY: policy,
                        OPTIONAL_REPLAY_KEY: optional_replay,
                    }
                ),
                auxiliary=frozendict({} if scratch is None else {SCRATCH_KEY: scratch}),
            )
        value, continuation = cast("tuple[FloatND, Counter]", raw_output)  # noqa: LCM002 - Counter is the concrete continuation dataclass, not collections.Counter.
        return KernelOutput(
            value=value,
            continuations=frozendict({COUNTER_KEY: continuation}),
        )


class TerminalCounterSolver(Solver):
    """Publish the scalar zero boundary required by ``ReferenceSolver``."""

    @property
    def capabilities(self) -> SolverExecutionCapabilities:
        """Describe the fixture's narrowly scoped reference computation."""
        return SolverExecutionCapabilities(
            required_declaration="Regime",
            problem_shape="Reference fixture computation",
            prerequisites="Fixture-specific model contract",
            main_tradeoff="Reference implementation for contract tests",
        )

    @property
    def identity(self) -> SolverIdentity:
        """Return the shared external plugin's durable identity."""
        return _PLUGIN_IDENTITY

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        """Build one dense terminal program and its counter authority."""
        zero = jnp.asarray(0.0)
        counter_template = context.place_on_regime_devices(template=Counter(count=zero))
        counter_authority = _counter_authority(template=counter_template)
        program = CoreProgram(
            name="values",
            function=_publishing_member_axis(core=_terminal_value_and_counter),
            argument_builder=_TerminalArgumentBuilder(),
            requirements=CoreExecutionRequirements(),
            output_roles=(
                OutputRole.VALUE,
                Counter(
                    count=StateAxesLeading(  # ty: ignore[invalid-argument-type]
                        state_names=(),
                        dtype=zero.dtype,
                        shape=(),
                    )
                ),
            ),
            disposition=CoreExecutionDisposition.DENSE,
            disposition_reason="scalar_terminal_counter",
            scope=ProgramScope.VALUES_ONLY,
        )
        kernels = frozendict(
            {
                period: _PeriodKernel(programs=frozendict({"values": program}))
                for period in context.regimes_to_active_periods[context.regime_name]
            }
        )
        return SolutionKernels(
            period_kernels=kernels,
            continuation_spec=ContinuationSpec(
                template=counter_template,
                artifact_key=COUNTER_KEY,
            ),
            replay_route=DeclaredReplay.GRID_RECOMPUTATION,
            artifact_authorities=frozendict({COUNTER_KEY: counter_authority}),
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ReferenceReader:
    """JAX-transformable interpolation reader for one validated policy."""

    state_nodes: Float1D
    policy: Policy

    def __call__(
        self,
        *,
        states: frozendict[StateName, FloatND],
        fallback_actions: frozendict[ActionName, FloatND],  # noqa: ARG002
    ) -> ActionOutput:
        """Read the stored policy at each simulated wealth value."""
        wealth = jnp.asarray(states["wealth"])
        return ActionOutput(
            actions=frozendict(
                {"consumption": jnp.full_like(wealth, self.policy.values[0, 0])}
            )
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _SnapshotObservation:
    """Host-only evidence of immutable authority and exact transported values."""

    metadata_identity: int
    authority_identities: frozenset[tuple[ArtifactKey, int]]
    payload_type: type[Policy]
    values: np.ndarray
    device_ids: tuple[int, ...]


def _observe_snapshot(snapshot: ReplayRouteSnapshot) -> _SnapshotObservation:
    """Read the reference route's one policy without retaining device copies."""
    policy = cast("Policy", snapshot.artifacts[POLICY_KEY])
    return _SnapshotObservation(
        metadata_identity=id(snapshot.metadata),
        authority_identities=frozenset(
            (key, id(authority)) for key, authority in snapshot.authorities.items()
        ),
        payload_type=type(policy),
        values=np.array(policy.values, copy=True),
        device_ids=(
            tuple(device.id for device in policy.values.sharding.mesh.devices.flat)
            if isinstance(policy.values, jax.Array)
            and isinstance(policy.values.sharding, jax.NamedSharding)
            else tuple(device.id for device in policy.values.devices())
            if isinstance(policy.values, jax.Array)
            else ()
        ),
    )


@dataclasses.dataclass(kw_only=True)
class _RouteAudit:
    """Record object identities without participating in compiled execution."""

    validated_snapshots: list[int] = dataclasses.field(default_factory=list)
    reader_snapshots: list[int] = dataclasses.field(default_factory=list)
    validated_contents: list[_SnapshotObservation] = dataclasses.field(
        default_factory=list
    )
    reader_contents: list[_SnapshotObservation] = dataclasses.field(
        default_factory=list
    )
    requirement_contexts: list[ReplayModelContext] = dataclasses.field(
        default_factory=list
    )
    validation_contexts: list[SimulationBuildContext] = dataclasses.field(
        default_factory=list
    )
    reader_contexts: list[SimulationBuildContext] = dataclasses.field(
        default_factory=list
    )
    validation_artifact_keys: list[tuple[ArtifactKey, ...]] = dataclasses.field(
        default_factory=list
    )
    reader_artifact_keys: list[tuple[ArtifactKey, ...]] = dataclasses.field(
        default_factory=list
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class ReferenceReplayRoute(ExecutableReplayRoute):
    """Exact replay of the solver's middle-action tie convention."""

    selected_action: FloatND
    audit: _RouteAudit = dataclasses.field(
        default_factory=_RouteAudit, compare=False, repr=False
    )

    @property
    def identity(self) -> ReplayRouteIdentity:
        """Return the stable route identity."""
        return _ROUTE_IDENTITY

    @property
    def plugin_identity(self) -> SolverIdentity:
        """Return the installed plugin identity."""
        return _PLUGIN_IDENTITY

    @property
    def replay_mode(self) -> ReplayMode:
        """Declare exact solve-time replay."""
        return ReplayMode.EXACT_REPLAY

    @property
    def payload_type(self) -> type[Policy]:
        """Return the exact plugin-defined policy PyTree type."""
        return Policy

    @property
    def policy_applicable(self) -> bool:
        """Declare that every active period publishes a policy."""
        return True

    @property
    def policy_required(self) -> bool:
        """Declare that simulation requires every policy cell."""
        return True

    @property
    def consumer_route(self) -> str:
        """Return the stable reader route identifier."""
        return self.identity.route_id

    def requirements(self, *, context: ReplayModelContext) -> ReplayRouteRequirements:
        """Require the policy artifact for the declared two-state model."""
        if context.state_names != ("wealth", "productivity"):
            raise ValueError("The reference route requires its two declared states.")
        if context.action_names != ("consumption",):
            raise ValueError("The reference route requires the consumption action.")
        self.audit.requirement_contexts.append(context)
        return ReplayRouteRequirements(required_artifacts=frozenset({POLICY_KEY}))

    def validate(
        self,
        *,
        snapshot: ReplayRouteSnapshot,
        context: SimulationBuildContext,
    ) -> None:
        """Require the policy to obey the solver's declared tie convention."""
        if context.state_names != ("wealth", "productivity"):
            raise ValueError("The replay validation context has wrong state roles.")
        self.audit.validated_snapshots.append(id(snapshot))
        self.audit.validated_contents.append(_observe_snapshot(snapshot))
        self.audit.validation_contexts.append(context)
        self.audit.validation_artifact_keys.append(tuple(snapshot.artifacts))
        policy = cast("Policy", snapshot.artifacts[POLICY_KEY])
        values = np.asarray(policy.values)
        expected = np.full(values.shape, np.asarray(self.selected_action))
        if not np.array_equal(values, expected):
            raise ValueError(
                "The replay policy violates the middle-action tie convention."
            )

    def build_reader(
        self,
        *,
        snapshot: ReplayRouteSnapshot,
        context: SimulationBuildContext,
    ) -> ReplayReader:
        """Build the pure array reader from the validated immutable snapshot."""
        if context.state_names != ("wealth", "productivity"):
            raise ValueError("The reference route requires exactly its two states.")
        if context.action_names != ("consumption",):
            raise ValueError(
                "The reference route requires exactly the consumption action."
            )
        self.audit.reader_snapshots.append(id(snapshot))
        self.audit.reader_contents.append(_observe_snapshot(snapshot))
        self.audit.reader_contexts.append(context)
        self.audit.reader_artifact_keys.append(tuple(snapshot.artifacts))
        return _ReferenceReader(
            state_nodes=context.state_nodes["wealth"],
            policy=cast("Policy", snapshot.artifacts[POLICY_KEY]),
        )


class ReferenceSolver(Solver):
    """Value solver with a custom continuation, replay route, and artifact ledger."""

    @property
    def capabilities(self) -> SolverExecutionCapabilities:
        """Describe the fixture's narrowly scoped reference computation."""
        return SolverExecutionCapabilities(
            required_declaration="Regime",
            problem_shape="Reference fixture computation",
            prerequisites="Fixture-specific model contract",
            main_tradeoff="Reference implementation for contract tests",
        )

    @property
    def identity(self) -> SolverIdentity:
        """Return this external solver's durable plugin identity."""
        return _PLUGIN_IDENTITY

    @property
    def required_continuation_keys(self) -> frozenset[ArtifactKey]:
        """Require this solver's counter from each reachable target."""
        return frozenset({COUNTER_KEY})

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        """Build one planner-owned program and its model-derived authorities."""
        state_nodes = jnp.asarray(context.state_action_space.states["wealth"])
        productivity_nodes = jnp.asarray(
            context.state_action_space.states["productivity"]
        )
        action_nodes = jnp.asarray(context.state_action_space.actions["consumption"])
        selected_action = action_nodes[action_nodes.shape[0] // 2]
        dtype = str(state_nodes.dtype)
        state_shape = (state_nodes.shape[0], productivity_nodes.shape[0])
        wealth_axis = AxisAuthority(
            name="wealth",
            length=state_shape[0],
            role=AxisRole.STATE,
        )
        wealth_axis_descriptor = AxisDescriptor(
            name="wealth",
            length=state_shape[0],
            role=AxisRole.STATE,
        )
        productivity_axis = AxisAuthority(
            name="productivity",
            length=productivity_nodes.shape[0],
            role=AxisRole.STATE,
        )
        productivity_axis_descriptor = AxisDescriptor(
            name="productivity",
            length=productivity_nodes.shape[0],
            role=AxisRole.STATE,
        )
        policy_leaf = LeafAuthority(
            path=("attribute:values",),
            runtime_type=jax.Array,
            shape=state_shape,
            dtype=dtype,
            axis_names=("wealth", "productivity"),
        )
        policy_leaf_descriptor = LeafDescriptor(
            path=("attribute:values",),
            shape=state_shape,
            dtype=dtype,
            axis_names=("wealth", "productivity"),
        )
        scratch_leaf = LeafAuthority(
            path=(),
            runtime_type=jax.Array,
            shape=state_shape,
            dtype=dtype,
            axis_names=("wealth", "productivity"),
        )
        scratch_leaf_descriptor = LeafDescriptor(
            path=(),
            shape=state_shape,
            dtype=dtype,
            axis_names=("wealth", "productivity"),
        )

        counter_template = context.place_on_regime_devices(
            template=Counter(count=jnp.zeros((), dtype=state_nodes.dtype))
        )
        counter_authority = _counter_authority(
            template=counter_template,
        )
        policy_authority = ArtifactAuthority(
            descriptor=ArtifactDescriptor(
                key=POLICY_KEY,
                channel=ArtifactChannel.REPLAY,
                persistence=PersistencePolicy.MODEL_VERIFIABLE,
                payload_type_id="tests.conformance_solver.Policy",
                leaf_descriptors=(policy_leaf_descriptor,),
                named_axes=(wealth_axis_descriptor, productivity_axis_descriptor),
                state_roles=("wealth", "productivity"),
                action_roles=("consumption",),
                required_for=frozenset({_ROUTE_IDENTITY}),
                required=True,
            ),
            payload_runtime_type=Policy,
            template=Policy(values=jnp.zeros(state_shape, dtype=state_nodes.dtype)),
            container_runtime_types=frozendict({(): Policy}),
            leaves=frozendict({policy_leaf.path: policy_leaf}),
            axes=(wealth_axis, productivity_axis),
            state_roles=("wealth", "productivity"),
            action_roles=("consumption",),
            consumer_route=_ROUTE_IDENTITY,
            required=True,
        )
        scratch_authority = ArtifactAuthority(
            descriptor=ArtifactDescriptor(
                key=SCRATCH_KEY,
                channel=ArtifactChannel.AUXILIARY,
                persistence=PersistencePolicy.MODEL_VERIFIABLE,
                payload_type_id="jax.Array",
                leaf_descriptors=(scratch_leaf_descriptor,),
                named_axes=(wealth_axis_descriptor, productivity_axis_descriptor),
                state_roles=("wealth", "productivity"),
                required=True,
            ),
            payload_runtime_type=jax.Array,
            template=jnp.zeros(state_shape, dtype=state_nodes.dtype),
            leaves=frozendict({scratch_leaf.path: scratch_leaf}),
            axes=(wealth_axis, productivity_axis),
            state_roles=("wealth", "productivity"),
            required=True,
        )
        optional_replay_authority = ArtifactAuthority(
            descriptor=ArtifactDescriptor(
                key=OPTIONAL_REPLAY_KEY,
                channel=ArtifactChannel.REPLAY,
                persistence=PersistencePolicy.MODEL_VERIFIABLE,
                payload_type_id="jax.Array",
                leaf_descriptors=(scratch_leaf_descriptor,),
                named_axes=(wealth_axis_descriptor, productivity_axis_descriptor),
                state_roles=("wealth", "productivity"),
            ),
            payload_runtime_type=jax.Array,
            template=jnp.zeros(state_shape, dtype=state_nodes.dtype),
            leaves=frozendict({scratch_leaf.path: scratch_leaf}),
            axes=(wealth_axis, productivity_axis),
            state_roles=("wealth", "productivity"),
        )
        route = ReferenceReplayRoute(
            selected_action=selected_action,
        )

        argument_builder = _ArgumentBuilder(regime_name=context.regime_name)
        requirements = CoreExecutionRequirements(
            reduced_axes=(
                ReducedAxis(
                    name="candidate",
                    coordinate_names=("consumption",),
                    coordinate_extents=(int(action_nodes.shape[0]),),
                    canonical_order="c",
                    reduction=MIDDLE_TIE_REDUCTION,
                    width_keyword="candidate_width",
                ),
            )
        )
        values_program = CoreProgram(
            name="values",
            function=_publishing_member_axis(core=_solve_values_core),
            argument_builder=argument_builder,
            requirements=requirements,
            output_roles=(
                OutputRole.VALUE,
                Counter(
                    count=StateAxesLeading(  # ty: ignore[invalid-argument-type]
                        state_names=(),
                        dtype=state_nodes.dtype,
                        shape=(),
                    )
                ),
            ),
            disposition=CoreExecutionDisposition.PLANNED,
            scope=ProgramScope.VALUES_ONLY,
        )
        replay_program = CoreProgram(
            name="replay",
            function=_publishing_member_axis(core=_solve_replay_core),
            argument_builder=argument_builder,
            requirements=requirements,
            output_roles=(
                OutputRole.VALUE,
                Counter(
                    count=StateAxesLeading(  # ty: ignore[invalid-argument-type]
                        state_names=(),
                        dtype=state_nodes.dtype,
                        shape=(),
                    )
                ),
                Policy(
                    values=StateAxesLeading(  # ty: ignore[invalid-argument-type]
                        state_names=("wealth", "productivity"),
                        dtype=state_nodes.dtype,
                        shape=state_shape,
                    )
                ),
                StateAxesLeading(
                    state_names=("wealth", "productivity"),
                    dtype=state_nodes.dtype,
                    shape=state_shape,
                ),
            ),
            disposition=CoreExecutionDisposition.PLANNED,
            scope=ProgramScope.REPLAY,
            retained_artifact_keys=(POLICY_KEY, OPTIONAL_REPLAY_KEY),
            retained_artifact_payload_types=frozendict(
                {
                    POLICY_KEY: Policy,
                    OPTIONAL_REPLAY_KEY: jax.Array,
                }
            ),
            replaces_program="values",
        )
        scratch_program = CoreProgram(
            name="scratch",
            function=_publishing_member_axis(core=_build_scratch_core),
            argument_builder=argument_builder,
            requirements=requirements,
            output_roles=(
                OutputRole.VALUE,
                StateAxesLeading(
                    state_names=("wealth", "productivity"),
                    dtype=state_nodes.dtype,
                    shape=state_shape,
                ),
            ),
            disposition=CoreExecutionDisposition.PLANNED,
            scope=ProgramScope.ARTIFACT,
            retained_artifact_keys=(SCRATCH_KEY,),
            retained_artifact_payload_types=frozendict({SCRATCH_KEY: jax.Array}),
        )
        kernels = frozendict(
            {
                period: _PeriodKernel(
                    programs=frozendict(
                        {
                            "scratch": scratch_program,
                            "replay": replay_program,
                            "values": values_program,
                        }
                    ),
                    order=("values", "replay", "scratch"),
                )
                for period in context.regimes_to_active_periods[context.regime_name]
            }
        )
        return SolutionKernels(
            period_kernels=kernels,
            continuation_spec=ContinuationSpec(
                template=counter_template,
                artifact_key=COUNTER_KEY,
            ),
            replay_route=route,
            artifact_authorities=frozendict(
                {
                    COUNTER_KEY: counter_authority,
                    POLICY_KEY: policy_authority,
                    OPTIONAL_REPLAY_KEY: optional_replay_authority,
                    SCRATCH_KEY: scratch_authority,
                }
            ),
        )


__all__ = [
    "COUNTER_KEY",
    "MIDDLE_TIE_REDUCTION",
    "OPTIONAL_REPLAY_KEY",
    "POLICY_KEY",
    "SCRATCH_KEY",
    "Counter",
    "Policy",
    "ReferenceReplayRoute",
    "ReferenceSolver",
    "TerminalCounterSolver",
]


def _target_value_core(
    *,
    wealth: Float1D,
    productivity: Float1D,
    next_regime_to_V_arr: frozendict[RegimeName, FloatND],
    next_count: FloatND,
) -> tuple[FloatND, Counter]:  # noqa: LCM002 - Counter is the concrete continuation dataclass, not collections.Counter.
    """Add the best next-period value of every target to the wealth grid.

    `next_regime_to_V_arr` is the engine's target-value channel: one stored
    value array per reachable next-period regime, in whatever layout that regime
    publishes, so the core reduces each one before combining them.
    """
    best_continuation = sum(
        (jnp.max(value_arr) for value_arr in next_regime_to_V_arr.values()),
        start=jnp.asarray(0.0, dtype=wealth.dtype),
    )
    value = wealth[:, None] + 0.0 * productivity[None, :] + best_continuation
    return value, Counter(count=next_count + 1.0)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _TargetValueArgumentBuilder:
    """Build the target-value core's arguments, including the value channel."""

    regime_name: RegimeName
    target_regimes: tuple[RegimeName, ...]

    def __call__(
        self, context: CoreBuildContext
    ) -> frozendict[str, jax.Array | frozendict[RegimeName, FloatND]]:
        """Read public states, the counter, and the declared targets' values."""
        context = solve_context(context)
        state_action_space = context.state_action_space
        continuation = cast(
            "Counter",  # noqa: LCM002 - Counter is the concrete continuation dataclass, not collections.Counter.
            context.next_regime_to_continuation[self.regime_name],
        )
        return frozendict(
            {
                "wealth": state_action_space.states["wealth"],
                "productivity": state_action_space.states["productivity"],
                "next_count": continuation.count,
                "next_regime_to_V_arr": frozendict(
                    {
                        target: cast("FloatND", context.next_regime_to_V_arr[target])
                        for target in self.target_regimes
                    }
                ),
            }
        )


class TargetValueSolver(Solver):
    """Read every reachable target's stored value through declared accesses.

    Each period's program declares one `ValueRead` per next-period
    target, pairing the stored regime value with the exact argument leaf the
    core reads it through, so the planner can transfer the array and track its
    liveness without inspecting the core.
    """

    @property
    def capabilities(self) -> SolverExecutionCapabilities:
        """Describe the fixture's narrowly scoped reference computation."""
        return SolverExecutionCapabilities(
            required_declaration="Regime",
            problem_shape="Reference fixture computation",
            prerequisites="Fixture-specific model contract",
            main_tradeoff="Reference implementation for contract tests",
        )

    @property
    def identity(self) -> SolverIdentity:
        """Return the shared external plugin's durable identity."""
        return _PLUGIN_IDENTITY

    @property
    def required_continuation_keys(self) -> frozenset[ArtifactKey]:
        """Read the counter continuation every target publishes."""
        return frozenset({COUNTER_KEY})

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        """Build one values program per period with its target-value accesses."""
        state_nodes = context.state_action_space.states["wealth"]
        counter_template = context.place_on_regime_devices(
            template=Counter(count=jnp.zeros((), dtype=state_nodes.dtype))
        )
        counter_authority = _counter_authority(template=counter_template)
        last_period = context.solution_reachability.n_steps - 1
        target_value_core = _publishing_member_axis(core=_target_value_core)
        kernels: dict[int, _PeriodKernel] = {}
        for period in context.regimes_to_active_periods[context.regime_name]:
            target_regimes = (
                ()
                if period == last_period
                else context.solution_reachability.targets(
                    step=period, source=context.regime_name
                )
            )
            program = CoreProgram(
                name="values",
                function=target_value_core,
                argument_builder=_TargetValueArgumentBuilder(
                    regime_name=context.regime_name,
                    target_regimes=target_regimes,
                ),
                requirements=CoreExecutionRequirements(
                    value_reads=tuple(
                        ValueRead(
                            target=ValueArtifactAddress(
                                kind=ValueArtifactKind.REGIME_VALUE,
                                period=period + 1,
                                regime=target,
                            ),
                            source=ValueConsumerAddress(
                                source_period=period,
                                source_regime=context.regime_name,
                                core_key="values",
                                channel=ValueInputChannel.NEXT_REGIME_VALUE,
                                path=(target,),
                            ),
                        )
                        for target in target_regimes
                    ),
                ),
                output_roles=(
                    OutputRole.VALUE,
                    Counter(
                        count=StateAxesLeading(  # ty: ignore[invalid-argument-type]
                            state_names=(),
                            dtype=state_nodes.dtype,
                            shape=(),
                        )
                    ),
                ),
                disposition=CoreExecutionDisposition.DENSE,
                disposition_reason="one_row_per_state_node",
                scope=ProgramScope.VALUES_ONLY,
            )
            kernels[period] = _PeriodKernel(programs=frozendict({"values": program}))
        return SolutionKernels(
            period_kernels=frozendict(kernels),
            continuation_spec=ContinuationSpec(
                template=counter_template,
                artifact_key=COUNTER_KEY,
            ),
            replay_route=DeclaredReplay.GRID_RECOMPUTATION,
            artifact_authorities=frozendict({COUNTER_KEY: counter_authority}),
        )
