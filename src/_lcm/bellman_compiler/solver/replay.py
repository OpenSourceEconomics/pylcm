"""Simulation with the solve's own plan: the replay route and its decision reader.

Each period retains the plan its group admitted, as integers
(`admission.plan_record`). Simulation, of a fresh or a loaded solution, rebuilds that
plan without admission and decides with it at the agents' states.
"""

import dataclasses
from collections.abc import Mapping
from types import MappingProxyType
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from _lcm.bellman_compiler.backend import codegen
from _lcm.bellman_compiler.ir.params import FlatParamsView
from _lcm.bellman_compiler.solver.admission import (
    PLAN_RECORD_FIELDS,
    PLAN_RECORD_SIZE,
)
from _lcm.bellman_compiler.solver.program import (
    CORE,
    LazyGroupProgram,
)
from _lcm.execution.core_program import (
    ValueRead,
)
from _lcm.execution.value_transfer import (
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueConsumerAddress,
    ValueInputChannel,
)
from lcm.solver_api import (
    ActionOutput,
    ArtifactAuthority,
    ArtifactChannel,
    ArtifactDescriptor,
    ArtifactKey,
    AxisAuthority,
    AxisRole,
    LeafAuthority,
    LeafDescriptor,
    PersistencePolicy,
    ReplayInputs,
    ReplayMode,
    ReplayModelContext,
    ReplayRouteIdentity,
    ReplayRouteRequirements,
    ReplayRouteSnapshot,
    SimulationBuildContext,
    SolverIdentity,
)
from lcm.typing import (
    ActionName,
    FloatND,
    IntND,
    RegimeName,
    StateName,
    StateOrActionName,
    ValueND,
)

# Simulation decides with the solve's own plan (`FactoredReplayRoute`). Each period
# retains the plan its group admitted, as integers (`admission.plan_record`): a loaded
# solution, or one simulated under another memory budget, decides with the plan that
# produced its values, rebuilt without admission.
DECISION_KEY = ArtifactKey(
    type_id="bellman_compiler.factored_decision", schema_version=2
)
RECORD_DTYPE = jnp.int32
_RECORD_AXES = ("plan_record",)
_RECORD_AXIS = AxisAuthority(
    name=_RECORD_AXES[0],
    length=PLAN_RECORD_SIZE,
    role=AxisRole.OTHER,
    coordinates=PLAN_RECORD_FIELDS,
)
ROUTE_IDENTITY = ReplayRouteIdentity(
    route_id="bellman_compiler.factored_decision", route_version=1
)


def record_authority(record: IntND) -> ArtifactAuthority:
    """Return the plan record's authority: its layout, checkable alone."""
    dtype = str(record.dtype)
    shape = (PLAN_RECORD_SIZE,)
    return ArtifactAuthority(
        descriptor=ArtifactDescriptor(
            key=DECISION_KEY,
            channel=ArtifactChannel.REPLAY,
            persistence=PersistencePolicy.MODEL_VERIFIABLE,
            payload_type_id="jax.Array",
            named_axes=(_RECORD_AXIS.descriptor,),
            leaf_descriptors=(
                LeafDescriptor(
                    path=(), shape=shape, dtype=dtype, axis_names=_RECORD_AXES
                ),
            ),
            required_for=frozenset({ROUTE_IDENTITY}),
            required=True,
        ),
        payload_runtime_type=jax.Array,
        template=record,
        axes=(_RECORD_AXIS,),
        leaves={
            (): LeafAuthority(
                path=(),
                runtime_type=jax.Array,
                shape=shape,
                dtype=dtype,
                axis_names=_RECORD_AXES,
            )
        },
        consumer_route=ROUTE_IDENTITY,
        required=True,
    )


@dataclasses.dataclass(frozen=True, eq=False)
class FactoredReplayRoute:
    """Simulation decides with the solve's plan: the actions attaining its V.

    pylcm hands the reader the stored next-period values and the parameters
    (`ReplayInputs`); the reader runs the period's decision program
    (`codegen.decision_program`) at the agents' states. On the grid its V is the
    solve's, so the action is the solve's argmax there, ties included.
    """

    plugin: SolverIdentity
    lazies: dict[int, LazyGroupProgram]
    """Each period's group program."""

    reads_replay_inputs = True

    @property
    def identity(self) -> ReplayRouteIdentity:
        """Return the route's durable identity."""
        return ROUTE_IDENTITY

    @property
    def plugin_identity(self) -> SolverIdentity:
        """Return the solver implementing the route."""
        return self.plugin

    @property
    def replay_mode(self) -> ReplayMode:
        """Return how the decision is obtained: exactly as the solve decided."""
        return ReplayMode.EXACT_REPLAY

    @property
    def payload_type(self) -> type[jax.Array]:
        """Return the retained payload's class: the plan record."""
        return jax.Array

    @property
    def policy_applicable(self) -> bool:
        """Return whether the route publishes a replay payload: it does."""
        return True

    @property
    def policy_required(self) -> bool:
        """Return whether every solve must retain the payload: it must."""
        return True

    @property
    def consumer_route(self) -> str:
        """Return the reader consuming the payload."""
        return ROUTE_IDENTITY.route_id

    def requirements(self, *, context: ReplayModelContext) -> ReplayRouteRequirements:
        """Return the artifacts the route reads: the plan record."""
        del context
        return ReplayRouteRequirements(required_artifacts=frozenset({DECISION_KEY}))

    def validate(
        self, *, snapshot: ReplayRouteSnapshot, context: SimulationBuildContext
    ) -> None:
        """Check that the stored plan record has the record's layout."""
        record = snapshot.artifacts[DECISION_KEY]
        if not isinstance(record, jax.Array) or record.shape != (PLAN_RECORD_SIZE,):
            msg = f"plan record of {context.regime_name} has the wrong layout"
            raise ValueError(msg)

    def build_reader(
        self, *, snapshot: ReplayRouteSnapshot, context: SimulationBuildContext
    ) -> _DecisionReader:
        """Return the reader deciding with the plan of the context's period."""
        record = snapshot.artifacts[DECISION_KEY]
        if isinstance(record, Tracer):
            msg = "the factored replay reader needs the concrete plan record"
            raise TypeError(msg)
        return _DecisionReader(
            lazy=self.lazies[context.step],
            record=tuple(int(x) for x in np.asarray(record)),
            nodes=MappingProxyType(
                {**dict(context.state_nodes), **dict(context.action_nodes)}
            ),
        )


@dataclasses.dataclass(frozen=True, eq=False)
class _DecisionReader:
    """One period's decisions: the group's plan at the agents' states."""

    lazy: LazyGroupProgram
    record: tuple[int, ...]
    """The plan the solve admitted for this period (`admission.plan_record`)."""

    nodes: MappingProxyType[StateOrActionName, FloatND | IntND]

    def __call__(
        self,
        *,
        states: Mapping[StateName, FloatND | IntND],
        fallback_actions: Mapping[ActionName, ValueND],
        inputs: ReplayInputs | None = None,
    ) -> ActionOutput:
        if inputs is None:
            msg = "the factored replay reader needs pylcm's ReplayInputs"
            raise TypeError(msg)
        if not fallback_actions:
            return ActionOutput(actions={})  # no action to choose
        lazy = self.lazy
        flat_params = cast("FlatParamsView", inputs.flat_params)
        # the recorded plan: the one this solve admitted, or for a loaded solution the
        # one its solve admitted, rebuilt without admission
        decisions = lazy.decisions(record=self.record, flat_params=flat_params)
        v_next = {
            t: codegen.without_members_axis(v=v, rank=lazy.v_rank[t], target=t)
            for t, v in inputs.next_regime_to_V_arr.items()
            if t in lazy.v_rank
        }
        n = int(jnp.shape(next(iter(fallback_actions.values())))[0])
        actions, _ = decisions(
            states=states,
            nodes=self.nodes,
            next_regime_to_V_arr=v_next,
            flat_params=flat_params,
            period=inputs.period,
            n_agents=n,
            taste_shock_noise=inputs.taste_shock_noise,
            current_shocks=inputs.current_shocks,
        )
        return ActionOutput(actions=actions)


def value_reads(
    *, regime: RegimeName, period: int, targets: tuple[RegimeName, ...]
) -> tuple[ValueRead, ...]:
    return tuple(
        ValueRead(
            target=ValueArtifactAddress(
                kind=ValueArtifactKind.REGIME_VALUE, period=period + 1, regime=t
            ),
            source=ValueConsumerAddress(
                source_period=period,
                source_regime=regime,
                core_key=CORE,
                channel=ValueInputChannel.NEXT_REGIME_VALUE,
                path=(t,),
            ),
        )
        for t in targets
    )
