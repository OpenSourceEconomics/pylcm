"""An external replay route on a current-shock regime gets each agent's realised shocks.

Only a `GridSearch`-family solver keeps a group named in `Regime.shocks` on the
current-IID route (any other solver turns its shocks into node states), so the route
under test is a `GridSearch` subclass whose replay program also retains a scalar marker,
the one artifact an external route must read.
"""

import dataclasses
import logging
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.core import Tracer

from _lcm.continuation import ContinuationPayload
from _lcm.execution.core_program import CoreProgramGraphAware
from _lcm.time import TimeAxis
from _lcm.typing import FlatParams, PytreeValue
from lcm import AgeGrid, ExecutionConfig, LinSpacedGrid, Model, Regime, categorical
from lcm.shocks import GaussHermite, Normal, PhysicalValues, Product, ShockGroup
from lcm.solver_api import (
    ActionOutput,
    ArtifactAuthority,
    ArtifactChannel,
    ArtifactDescriptor,
    ArtifactKey,
    LeafAuthority,
    LeafDescriptor,
    PersistencePolicy,
    ReplayInputs,
    ReplayMode,
    ReplayRouteIdentity,
    ReplayRouteRequirements,
    ReplayRouteSnapshot,
    SimulationBuildContext,
    SolverIdentity,
)
from lcm.solvers import (
    CoreExecutionRequirements,
    CoreProgram,
    GridSearch,
    KernelOutput,
    PeriodKernel,
    ProgramScope,
    ReplayModelContext,
    SolutionKernels,
    SolverBuildContext,
    StateActionSpace,
    StateAxesLeading,
)
from lcm.typing import (
    ActionName,
    BoolND,
    ContinuousAction,
    ContinuousState,
    FloatND,
    IntND,
    RegimeName,
    ScalarInt,
    StateName,
)

_MARKER_KEY = ArtifactKey(type_id="tests.current_shock_marker", schema_version=1)
_ROUTE = ReplayRouteIdentity(route_id="tests.current_shock_route", route_version=1)
_N_PERIODS = 4
# each agent's income draw in every period (the last period is spent dead)
_DRAWS = np.asarray([[-0.4, 0.1, 0.3, 0.0], [0.2, -0.3, 0.5, 0.0]])


@categorical(ordered=False)
class _RegimeId:
    alive: ScalarInt
    dead: ScalarInt


def _utility(*, consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _dead_utility() -> FloatND:
    return jnp.asarray(0.0)


def _affordable(*, consumption: ContinuousAction, wealth: ContinuousState) -> BoolND:
    return consumption <= wealth


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction, income: ContinuousState
) -> ContinuousState:
    """Read the current shock only after the decision."""
    return 1.03 * (wealth - consumption) + jnp.exp(income)


class _WithMarker:
    """The replay program: GridSearch's outputs, then the scalar marker."""

    def __init__(self, function: Callable[..., PytreeValue]) -> None:
        self.function = function

    def __call__(self, **arguments: PytreeValue) -> tuple[PytreeValue, ...]:
        out = cast("tuple[jax.Array, ...]", self.function(**arguments))
        return (*out, jnp.zeros((), dtype=out[0].dtype))


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CapturedReplay:
    """Hand GridSearch's kernel the replay outputs without the marker."""

    replay: Callable[..., PytreeValue]
    marker: list[jax.Array]

    def __call__(self, **arguments: PytreeValue) -> tuple[PytreeValue, ...]:
        *out, marker = cast("tuple[jax.Array, ...]", self.replay(**arguments))
        self.marker.append(marker)
        return tuple(out)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _MarkerKernel:
    """GridSearch's period kernel with a replay program retaining the marker."""

    inner: PeriodKernel
    programs: Mapping[str, CoreProgram]

    def core_programs(self) -> Mapping[str, CoreProgram]:
        return self.programs

    def with_fixed_params(self, *, fixed_flat_params: FlatParams) -> _MarkerKernel:
        if self.inner.with_fixed_params(fixed_flat_params=fixed_flat_params) is not (
            self.inner
        ):
            raise NotImplementedError("The test model has no fixed parameters.")
        return self

    def __call__(
        self,
        *,
        compiled_cores: Mapping[str, Callable[..., PytreeValue]],
        state_action_space: StateActionSpace,
        next_regime_to_V_arr: Mapping[RegimeName, FloatND],
        next_regime_to_continuation: Mapping[RegimeName, ContinuationPayload],
        flat_params: FlatParams,
        period: int,
        ages: TimeAxis,
        logger: logging.Logger,
    ) -> KernelOutput:
        inputs = {
            "state_action_space": state_action_space,
            "next_regime_to_V_arr": next_regime_to_V_arr,
            "next_regime_to_continuation": next_regime_to_continuation,
            "flat_params": flat_params,
            "period": period,
            "ages": ages,
            "logger": logger,
        }
        if "replay" not in compiled_cores:
            return self.inner(compiled_cores=compiled_cores, **inputs)
        marker: list[jax.Array] = []
        output = self.inner(
            compiled_cores={
                "main": _CapturedReplay(replay=compiled_cores["replay"], marker=marker)
            },
            **inputs,
        )
        return dataclasses.replace(output, replay={_MARKER_KEY: marker[0]})


@dataclasses.dataclass(frozen=True, kw_only=True)
class _RecordingReader:
    """Record the engine's inputs and choose the lowest consumption."""

    seen: list[ReplayInputs]

    def __call__(
        self,
        *,
        states: Mapping[StateName, jax.Array],  # noqa: ARG002
        fallback_actions: Mapping[ActionName, jax.Array],
        inputs: ReplayInputs,
    ) -> ActionOutput:
        self.seen.append(inputs)
        return ActionOutput(actions=dict(fallback_actions))


@dataclasses.dataclass(frozen=True, eq=False)
class _RecordingRoute:
    """An external route reading the marker and the engine's `ReplayInputs`."""

    plugin: SolverIdentity
    seen: list[ReplayInputs] = dataclasses.field(default_factory=list)

    reads_replay_inputs = True
    identity = _ROUTE
    replay_mode = ReplayMode.EXACT_REPLAY
    payload_type = jax.Array
    policy_applicable = True
    policy_required = True
    consumer_route = _ROUTE.route_id

    @property
    def plugin_identity(self) -> SolverIdentity:
        return self.plugin

    def requirements(
        self,
        *,
        context: ReplayModelContext,  # noqa: ARG002
    ) -> ReplayRouteRequirements:
        return ReplayRouteRequirements(required_artifacts=frozenset({_MARKER_KEY}))

    def validate(
        self, *, snapshot: ReplayRouteSnapshot, context: SimulationBuildContext
    ) -> None:
        pass

    def build_reader(
        self,
        *,
        snapshot: ReplayRouteSnapshot,  # noqa: ARG002
        context: SimulationBuildContext,  # noqa: ARG002
    ) -> _RecordingReader:
        return _RecordingReader(seen=self.seen)


def _marker_authority(marker: jax.Array) -> ArtifactAuthority:
    dtype = str(marker.dtype)
    return ArtifactAuthority(
        descriptor=ArtifactDescriptor(
            key=_MARKER_KEY,
            channel=ArtifactChannel.REPLAY,
            persistence=PersistencePolicy.MODEL_VERIFIABLE,
            payload_type_id="jax.Array",
            leaf_descriptors=(
                LeafDescriptor(path=(), shape=(), dtype=dtype, axis_names=()),
            ),
            required_for=frozenset({_ROUTE}),
            required=True,
        ),
        payload_runtime_type=jax.Array,
        template=marker,
        leaves={
            (): LeafAuthority(
                path=(), runtime_type=jax.Array, shape=(), dtype=dtype, axis_names=()
            )
        },
        consumer_route=_ROUTE,
        required=True,
    )


def _read_by_replay(
    requirements: CoreExecutionRequirements,
) -> CoreExecutionRequirements:
    """The same value reads, consumed by the replay program."""
    return dataclasses.replace(
        requirements,
        value_reads=tuple(
            dataclasses.replace(
                read, source=dataclasses.replace(read.source, core_key="replay")
            )
            for read in requirements.value_reads
        ),
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _RecordingGridSearch(GridSearch):
    """GridSearch solving, an external route deciding in simulation."""

    route: list[_RecordingRoute] = dataclasses.field(
        default_factory=list, compare=False, hash=False
    )

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        kernels = super().build_period_kernels(context=context)
        marker = jnp.zeros((), dtype=jnp.zeros(()).dtype)
        replays: dict[int, _WithMarker] = {}  # one replay callable per core
        period_kernels = {}
        for period, kernel in kernels.period_kernels.items():
            assert isinstance(kernel, CoreProgramGraphAware)
            main = kernel.core_programs()["main"]
            assert isinstance(main.output_roles, tuple)
            function = replays.setdefault(id(main.function), _WithMarker(main.function))
            period_kernels[period] = _MarkerKernel(
                inner=kernel,
                programs=MappingProxyType(
                    {
                        "main": dataclasses.replace(
                            main, scope=ProgramScope.VALUES_ONLY
                        ),
                        "replay": dataclasses.replace(
                            main,
                            name="replay",
                            function=function,
                            requirements=_read_by_replay(main.requirements),
                            output_roles=(
                                *main.output_roles,
                                StateAxesLeading(
                                    state_names=(), dtype=marker.dtype, shape=()
                                ),
                            ),
                            scope=ProgramScope.REPLAY,
                            retained_artifact_keys=(_MARKER_KEY,),
                            retained_artifact_payload_types={_MARKER_KEY: jax.Array},
                            replaces_program="main",
                        ),
                    }
                ),
            )
        route = _RecordingRoute(plugin=self.identity)
        self.route.append(route)
        return dataclasses.replace(
            kernels,
            period_kernels=MappingProxyType(period_kernels),
            replay_route=route,
            artifact_authorities=MappingProxyType(
                {**kernels.artifact_authorities, _MARKER_KEY: _marker_authority(marker)}
            ),
        )


def _model(*, solver: GridSearch, device_memory_bytes: int | None) -> Model:
    ages = AgeGrid(start=0, inclusive_stop=_N_PERIODS - 1, step="Y")
    return Model(
        regimes={
            "alive": Regime(
                states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=8)},
                state_transitions={"wealth": _next_wealth},
                actions={
                    "consumption": LinSpacedGrid(start=0.5, stop=10.0, n_points=12)
                },
                functions={"utility": _utility},
                constraints={"affordable": _affordable},
                shocks=("risk",),
                solver=solver,
            ),
            "dead": Regime(functions={"utility": _dead_utility}),
        },
        shocks={
            "risk": ShockGroup(
                shocks={"income": Normal(mu=0.0, sigma=0.3)},
                nodes=Product(income=GaussHermite(3)),
            )
        },
        ages=ages,
        regime_id_class=_RegimeId,
        initial_nodes={0: "alive"},
        edges={"alive": {"alive": (0, 1), "dead": (2,)}},
        execution_config=ExecutionConfig(device_memory_bytes=device_memory_bytes),
    )


@pytest.mark.parametrize("device_memory_bytes", [None, 2**30])
def test_external_route_reads_each_agents_current_shocks(
    *, device_memory_bytes: int | None
) -> None:
    """The reader gets the realised shocks, one per agent, as the panel reports them."""
    solver = _RecordingGridSearch()
    model = _model(solver=solver, device_memory_bytes=device_memory_bytes)
    params = {"discount_factor": 0.95}
    panel = model.simulate(
        params=params,
        initial_conditions={
            "wealth": jnp.asarray([2.0, 5.0]),
            "age": jnp.zeros(2),
            "regime_id": jnp.full(2, _RegimeId.alive, dtype=jnp.int32),
        },
        solution=model.solve(params=params, log_level="off"),
        shock_paths={"income": PhysicalValues(values=jnp.asarray(_DRAWS))},
        seed=3,
        log_level="off",
    ).to_dataframe()

    (route,) = solver.route
    concrete: list[tuple[int, Mapping[str, FloatND | IntND]]] = []
    for inputs in route.seen:
        assert inputs.current_shocks is not None
        if not isinstance(inputs.current_shocks["income"], Tracer):
            concrete.append((inputs.period, inputs.current_shocks))
    assert {period for period, _ in concrete} == {0, 1, 2}
    for period, shocks in concrete:
        assert set(shocks) == {"income"}
        np.testing.assert_allclose(np.asarray(shocks["income"]), _DRAWS[:, period])
    alive = panel.query("regime_name == 'alive'").sort_values(["period", "agent_id"])
    np.testing.assert_allclose(alive["income"], _DRAWS[:, :3].T.reshape(-1))
    # the decision is the reader's, not a recomputed grid search
    np.testing.assert_array_equal(alive["consumption"], np.full(6, 0.5))
