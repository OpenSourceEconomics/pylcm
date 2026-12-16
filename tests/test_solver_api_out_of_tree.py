"""A solver written against the public contract alone runs through the engine.

The public surface is `lcm.solvers`, `lcm.solver_api`, and `lcm.typing`: a period
kernel declares its native core-program graph, returns a `KernelOutput`, and may
publish a continuation artifact of its own type under its own versioned key. The
engine rolls that artifact opaquely, checks every parent's continuation demand
against what its targets publish at build, and simulates through the route each
regime declares.
"""

import ast
import dataclasses
import functools
import logging
import re
from collections.abc import Callable, Hashable, Mapping
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from beartype.roar import BeartypeCallHintParamViolation

from lcm import (
    AgeGrid,
    AgeRange,
    DeterministicTransition,
    LinSpacedGrid,
    Model,
    Regime,
    Transition,
    categorical,
)
from lcm.exceptions import (
    ModelInitializationError,
    RegimeInitializationError,
    UnsupportedOperationError,
)
from lcm.solver_api import (
    EGM_CONTINUATION,
    EGM_ENDOGENOUS_COORDINATE,
    SIMULATION_POLICY,
    ArtifactKey,
    ArtifactRef,
    ArtifactStore,
    ContinuationArtifact,
    ContinuationCapabilities,
    KernelOutput,
    ReplayMode,
    ResultRetention,
    SolverExecutionCapabilities,
)
from lcm.solvers import (
    ContinuationSpec,
    CoreBuildContext,
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    DeclaredReplay,
    FiniteOuterGrid,
    OutputRole,
    SolutionKernels,
    SolveBuildContext,
    Solver,
    SolverBuildContext,
    StateActionSpace,
    StateAxesLeading,
    TimeAxis,
    solve_context,
)
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    FlatParams,
    Float1D,
    Float2D,
    FloatND,
    RegimeName,
    ScalarFloat,
    ScalarInt,
    StateName,
)
from tests.test_models import n_nbegm_toy


@categorical(ordered=False)
class RegimeId:
    alive: ScalarInt
    dead: ScalarInt


_WEALTH = LinSpacedGrid(start=1.0, stop=5.0, n_points=5)
_N_PERIODS = 3


def utility(wealth: ContinuousState) -> FloatND:
    return wealth


def next_wealth(wealth: ContinuousState) -> ContinuousState:
    return wealth


def dead_utility(wealth: ContinuousState) -> FloatND:
    return 0.0 * wealth


def next_regime_dead(age: ScalarFloat) -> ScalarInt:  # noqa: ARG001
    return RegimeId.dead


def _wealth_value(*, wealth: Float1D) -> Float2D:
    """One value per state node and member: the wealth itself."""
    return wealth[:, None]


def _wealth_arguments(build: CoreBuildContext) -> frozendict[str, jax.Array]:
    """Bind wealth from the public state-space contract the solver consumes."""
    build = solve_context(build)
    return frozendict({"wealth": build.state_action_space.states["wealth"]})


@dataclasses.dataclass(frozen=True, kw_only=True)
class _GraphKernel:
    """A period kernel that dispatches its single declared program."""

    programs: Mapping[str, CoreProgram]
    continuation_key: ArtifactKey | None = None

    def core_programs(self) -> Mapping[str, CoreProgram]:
        return self.programs

    def with_fixed_params(
        self,
        *,
        fixed_flat_params: FlatParams,  # noqa: ARG002
    ) -> _GraphKernel:
        return self

    def __call__[Unused](
        self,
        *,
        compiled_cores: frozendict[str, Callable[..., object]],  # noqa: PAN001 - Extension programs publish opaque continuation artifacts.
        state_action_space: StateActionSpace,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        next_regime_to_continuation: frozendict[RegimeName, ContinuationArtifact],
        flat_params: FlatParams,  # noqa: ARG002
        period: int,
        ages: TimeAxis,
        logger: logging.Logger,  # noqa: ARG002
        **_unused: Unused,
    ) -> KernelOutput:
        context = SolveBuildContext(
            state_action_space=state_action_space,
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=next_regime_to_continuation,
            flat_params=frozendict({}),
            period=period,
            ages=ages,
        )
        arguments = self.programs["main"].argument_builder(context)
        out = compiled_cores["main"](**arguments)
        if self.continuation_key is None:
            assert isinstance(out, jax.Array)
            return KernelOutput(value=out)
        assert isinstance(out, tuple)
        value, artifact = out
        return KernelOutput(
            value=value, continuations=frozendict({self.continuation_key: artifact})
        )


class WealthSolver(Solver):
    """Publishes the wealth grid as the value in every active period."""

    @property
    def capabilities(self) -> SolverExecutionCapabilities:
        """Describe the fixture's narrowly scoped reference computation."""
        return SolverExecutionCapabilities(
            required_declaration="Regime",
            problem_shape="Reference fixture computation",
            prerequisites="Fixture-specific model contract",
            main_tradeoff="Reference implementation for contract tests",
        )

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        program = CoreProgram(
            name="main",
            function=_wealth_value,
            argument_builder=_wealth_arguments,
            requirements=CoreExecutionRequirements(),
            output_roles=OutputRole.VALUE,
            disposition=CoreExecutionDisposition.DENSE,
            disposition_reason="one_row_per_state_node",
        )
        kernels = {
            period: _GraphKernel(programs=frozendict({"main": program}))
            for period in context.regimes_to_active_periods[context.regime_name]
        }
        return SolutionKernels(
            period_kernels=frozendict(kernels),
            replay_route=DeclaredReplay.GRID_RECOMPUTATION,
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class TerminalPublisher(Solver):
    """Solves a terminal regime to zero and publishes a parent's continuation.

    A parent reading its own continuation key demands it from every regime it
    transitions into, so the terminal regime it dies into publishes the parent
    solver's continuation template: the payload a period with no future reads.
    """

    parent: Solver

    @property
    def capabilities(self) -> SolverExecutionCapabilities:
        """Describe the fixture's narrowly scoped reference computation."""
        return SolverExecutionCapabilities(
            required_declaration="Regime",
            problem_shape="Reference fixture computation",
            prerequisites="Fixture-specific model contract",
            main_tradeoff="Reference implementation for contract tests",
        )

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        spec = self.parent.build_period_kernels(context=context).continuation_spec
        if spec is None:
            raise TypeError("The terminal publisher's parent publishes nothing.")
        template = spec.template

        def terminal_value(*, wealth: Float1D) -> tuple[Float2D, ContinuationArtifact]:
            return jnp.zeros_like(wealth)[:, None], template

        program = CoreProgram(
            name="main",
            function=terminal_value,
            argument_builder=_wealth_arguments,
            requirements=CoreExecutionRequirements(),
            output_roles=(
                OutputRole.VALUE,
                jax.tree.map(
                    lambda leaf: StateAxesLeading(
                        state_names=(), shape=tuple(jnp.shape(leaf))
                    ),
                    template,
                ),
            ),
            disposition=CoreExecutionDisposition.DENSE,
            disposition_reason="one_row_per_state_node",
        )
        kernels = {
            period: _GraphKernel(
                programs=frozendict({"main": program}),
                continuation_key=spec.artifact_key,
            )
            for period in context.regimes_to_active_periods[context.regime_name]
        }
        return SolutionKernels(
            period_kernels=frozendict(kernels),
            continuation_spec=spec,
            replay_route=DeclaredReplay.GRID_RECOMPUTATION,
        )


def _two_regime_model(*, solver: Solver, self_looping: bool = False) -> Model:
    # A regime that dies into the terminal one leaves the last period to it, so
    # a simulated agent always has somewhere to go. A self-looping regime is
    # its own target at every one of `_N_PERIODS` acting ages, which takes one
    # more age for it to die into the terminal regime at the end, which then
    # publishes the continuation the self-looping solver reads.
    last_age = _N_PERIODS if self_looping else _N_PERIODS - 1
    return Model(
        edges={
            "alive": {
                "dead": _N_PERIODS - 1,
                "alive": tuple(range(_N_PERIODS - 1)),
            }
        }
        if self_looping
        else {"alive": {"dead": tuple(range(last_age))}},
        regimes={
            "alive": Regime(
                states={"wealth": _WEALTH},
                state_transitions={"wealth": next_wealth},
                functions={"utility": utility},
                solver=solver,
            ),
            "dead": (
                functools.partial(Regime, solver=TerminalPublisher(parent=solver))
                if self_looping
                else Regime
            )(
                states={"wealth": _WEALTH},
                functions={"utility": dead_utility},
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=last_age, step="Y"),
        regime_id_class=RegimeId,
        # Every acting age is a start, so each one is solved even where the
        # regime dies into the terminal one after a single period.
        initial_nodes={AgeRange(exclusive_stop=last_age): "alive"},
    )


def test_a_solver_written_against_lcm_solvers_alone_solves_a_two_period_model() -> None:
    """The engine runs an out-of-tree kernel's declared program in every period."""
    solution = _two_regime_model(solver=WealthSolver()).solve(
        params={"discount_factor": 1.0}, log_level="off"
    )
    for period in range(_N_PERIODS - 1):
        np.testing.assert_array_equal(
            np.asarray(solution.values[period]["alive"]),
            np.asarray(_WEALTH.to_jax())[:, None],
        )


def test_this_module_imports_nothing_from_the_engine_package() -> None:
    """The solver above is written against the public surface only."""
    tree = ast.parse(Path(__file__).read_text())
    engine_imports = [
        node
        for node in ast.walk(tree)
        if (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("_lcm"))
        or (
            isinstance(node, ast.Import)
            and any(alias.name.startswith("_lcm") for alias in node.names)
        )
    ]
    assert engine_imports == []


_OTHER_VERSION = dataclasses.replace(
    EGM_CONTINUATION, schema_version=EGM_CONTINUATION.schema_version + 1
)


class _OtherVersionSolver(WealthSolver):
    @property
    def required_continuation_keys(self) -> frozenset[ArtifactKey]:
        return frozenset({_OTHER_VERSION})


def test_a_parent_requiring_a_version_a_child_does_not_publish_is_refused() -> None:
    """A continuation demand is matched against the target's published key at build."""
    assert _OTHER_VERSION.schema_version != EGM_CONTINUATION.schema_version
    with pytest.raises(RegimeInitializationError) as excinfo:
        _two_regime_model(solver=_OtherVersionSolver())
    message = str(excinfo.value)
    assert "'alive'" in message
    assert "'dead'" in message
    assert f"version {_OTHER_VERSION.schema_version}" in message


_COUNTER = ArtifactKey(type_id="tests.counter", schema_version=1)


@functools.partial(
    jax.tree_util.register_dataclass, data_fields=["count"], meta_fields=[]
)
@dataclasses.dataclass(frozen=True, kw_only=True)
class _Counter:
    """A continuation artifact the engine has never seen: one running count."""

    count: FloatND

    @property
    def artifact_key(self) -> ArtifactKey:
        return _COUNTER


def _counting_value(*, wealth: Float1D, count: FloatND) -> tuple[Float2D, _Counter]:
    return (wealth + count)[:, None], _Counter(count=count + 1.0)


def _counting_arguments(build: CoreBuildContext) -> frozendict[str, jax.Array]:
    """Bind the solver's own count payload through its declared runtime type."""
    continuation = build.next_regime_to_continuation["alive"]
    if not isinstance(continuation, _Counter):
        raise TypeError("The counting solver requires its declared _Counter payload.")
    return frozendict({**_wealth_arguments(build), "count": continuation.count})


class _CountingSolver(Solver):
    """Reads its own next-period artifact and republishes it incremented."""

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
    def required_continuation_keys(self) -> frozenset[ArtifactKey]:
        return frozenset({_COUNTER})

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        program = CoreProgram(
            name="main",
            function=_counting_value,
            argument_builder=_counting_arguments,
            requirements=CoreExecutionRequirements(),
            output_roles=(
                OutputRole.VALUE,
                # A role tree reuses the payload class with roles in its
                # leaves, the way the shipped carry role trees do.
                _Counter(
                    count=StateAxesLeading(state_names=(), shape=())  # ty: ignore[invalid-argument-type]
                ),
            ),
            disposition=CoreExecutionDisposition.DENSE,
            disposition_reason="one_row_per_state_node",
        )
        kernels = {
            period: _GraphKernel(
                programs=frozendict({"main": program}), continuation_key=_COUNTER
            )
            for period in context.regimes_to_active_periods[context.regime_name]
        }
        return SolutionKernels(
            period_kernels=frozendict(kernels),
            continuation_spec=ContinuationSpec(
                template=context.place_on_regime_devices(
                    template=_Counter(count=jnp.zeros(()))
                ),
                artifact_key=_COUNTER,
            ),
            replay_route=DeclaredReplay.GRID_RECOMPUTATION,
        )


def test_engine_rolls_a_non_egm_continuation_artifact_opaquely() -> None:
    """A self-declared artifact reaches the previous period unchanged in type."""
    assert isinstance(_Counter(count=jnp.zeros(())), ContinuationArtifact)
    model = _two_regime_model(solver=_CountingSolver(), self_looping=True)
    solution = model.solve(params={"discount_factor": 1.0}, log_level="off")
    wealth = np.asarray(_WEALTH.to_jax())
    for period in range(_N_PERIODS):
        periods_ahead = _N_PERIODS - 1 - period
        np.testing.assert_array_equal(
            np.asarray(solution.values[period]["alive"]),
            (wealth + periods_ahead)[:, None],
        )


def _nnbegm_model() -> Model:
    return n_nbegm_toy.build_model(
        variant="n_nbegm",
        outer_search=FiniteOuterGrid(grid=n_nbegm_toy.OUTER_GRID),
    )


@pytest.mark.parametrize(
    ("model", "expected_modes"),
    [
        (
            _two_regime_model(solver=WealthSolver()),
            {
                "alive": ReplayMode.VALID_RECOMPUTATION,
                "dead": ReplayMode.VALID_RECOMPUTATION,
            },
        ),
        (
            _nnbegm_model(),
            {"alive": ReplayMode.EXACT_REPLAY, "dead": ReplayMode.VALID_RECOMPUTATION},
        ),
    ],
    ids=["out_of_tree", "nnbegm_finite"],
)
def test_every_regime_declares_exactly_one_replay_mode(
    *, model: Model, expected_modes: Mapping[str, ReplayMode]
) -> None:
    """Every regime's declared route names one replay mode and its payload type."""
    assert {mode.name for mode in ReplayMode} == {
        "EXACT_REPLAY",
        "VALID_RECOMPUTATION",
        "UNSUPPORTED",
    }
    modes = {
        name: regime.simulation.replay_route.replay_mode
        for name, regime in model._regimes.items()
    }
    assert modes == expected_modes
    for name, regime in model._regimes.items():
        route = regime.simulation.replay_route
        assert (route.payload_type is None) == (
            route.replay_mode is ReplayMode.VALID_RECOMPUTATION
        ), name


def test_a_route_without_a_payload_simulates_on_the_grid() -> None:
    """With no payload the decision is recomputed on the regime's action grid."""
    model = _two_regime_model(solver=WealthSolver())
    result = model.simulate(
        params={"discount_factor": 1.0},
        initial_conditions={
            "wealth": jnp.asarray([1.0, 3.0]),
            "age": jnp.zeros(2),
            "regime_id": jnp.asarray([RegimeId.alive, RegimeId.alive]),
        },
        log_level="off",
    )
    panel = result.to_dataframe()
    np.testing.assert_array_equal(
        panel.query("period == 0")["wealth"].to_numpy(), np.asarray([1.0, 3.0])
    )


def test_a_payload_of_another_type_than_the_route_declares_fails_the_preflight() -> (
    None
):
    """Simulation refuses a replay artifact whose type is not the route's."""
    model = _nnbegm_model()
    solution = model.solve(params={"discount_factor": 0.95}, log_level="off")
    ref = next(ref for ref in solution.replay_artifacts if ref.key == SIMULATION_POLICY)
    route = model._regimes[ref.regime].simulation.replay_route
    declared = route.payload_type
    assert declared is not None
    assert isinstance(solution.replay_artifacts[ref], declared)
    mutated = dataclasses.replace(
        solution,
        replay_artifacts=ArtifactStore(
            frozendict(solution.replay_artifacts)
            | frozendict({ref: _Counter(count=jnp.zeros(()))})
        ),
    )
    with pytest.raises(Exception, match=declared.__name__) as excinfo:
        model.simulate(
            params={"discount_factor": 0.95},
            initial_conditions={
                "wealth": jnp.asarray([5.0, 10.0]),
                "illiquid": jnp.asarray([1.0, 2.0]),
                "age": jnp.full(2, 20.0),
                "regime_id": jnp.full(2, n_nbegm_toy.RegimeId.alive, dtype=jnp.int32),
            },
            solution=mutated,
            log_level="off",
        )
    assert "_Counter" in str(excinfo.value)


@pytest.mark.parametrize(
    "retention",
    [
        ResultRetention.VALUES,
        ResultRetention.VALUES_AND_REPLAY,
        ResultRetention.ALL_PERSISTABLE_ARTIFACTS,
    ],
)
def test_an_unkept_continuation_is_recorded_under_the_key_its_solver_declared(
    *, retention: ResultRetention
) -> None:
    """An omission names the artifact the solver publishes, at its own cell."""
    model = _two_regime_model(solver=_CountingSolver(), self_looping=True)
    solution = model.solve(
        params={"discount_factor": 1.0}, log_level="off", retention=retention
    )
    assert ArtifactRef(step=0, regime="alive", key=_COUNTER) in solution.omissions


@pytest.mark.parametrize(
    "retention",
    [
        ResultRetention.VALUES,
        ResultRetention.VALUES_AND_REPLAY,
        ResultRetention.ALL_PERSISTABLE_ARTIFACTS,
    ],
)
def test_no_omission_names_an_artifact_the_model_never_declared(
    *, retention: ResultRetention
) -> None:
    """Every omitted key belongs to the running model's own artifact authority."""
    model = _two_regime_model(solver=_CountingSolver(), self_looping=True)
    solution = model.solve(
        params={"discount_factor": 1.0}, log_level="off", retention=retention
    )
    assert {ref.key for ref in solution.omissions} == {_COUNTER}


_MISLABELLED = ArtifactKey(type_id="tests.mislabelled", schema_version=1)


@functools.partial(
    jax.tree_util.register_dataclass, data_fields=["count"], meta_fields=[]
)
@dataclasses.dataclass(frozen=True, kw_only=True)
class _MislabelledCounter:
    """A continuation payload that claims a key other than the one it sits under."""

    count: FloatND

    @property
    def artifact_key(self) -> ArtifactKey:
        return _MISLABELLED


def _mislabelled_value(
    *, wealth: Float1D, count: FloatND
) -> tuple[Float2D, _MislabelledCounter]:
    return (wealth + count)[:, None], _MislabelledCounter(count=count + 1.0)


class _MislabellingSolver(Solver):
    """Publishes a continuation the payload itself does not claim to be."""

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
    def required_continuation_keys(self) -> frozenset[ArtifactKey]:
        return frozenset({_COUNTER})

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        program = CoreProgram(
            name="main",
            function=_mislabelled_value,
            argument_builder=_counting_arguments,
            requirements=CoreExecutionRequirements(),
            output_roles=(
                OutputRole.VALUE,
                _MislabelledCounter(
                    count=StateAxesLeading(state_names=(), shape=())  # ty: ignore[invalid-argument-type]
                ),
            ),
            disposition=CoreExecutionDisposition.DENSE,
            disposition_reason="one_row_per_state_node",
        )
        kernels = {
            period: _GraphKernel(
                programs=frozendict({"main": program}), continuation_key=_COUNTER
            )
            for period in context.regimes_to_active_periods[context.regime_name]
        }
        return SolutionKernels(
            period_kernels=frozendict(kernels),
            continuation_spec=ContinuationSpec(
                template=context.place_on_regime_devices(
                    template=_Counter(count=jnp.zeros(()))
                ),
                artifact_key=_COUNTER,
            ),
            replay_route=DeclaredReplay.GRID_RECOMPUTATION,
        )


def test_a_continuation_published_under_a_key_it_does_not_claim_is_refused() -> None:
    """A payload whose own key differs from its publication key names both keys."""
    model = _two_regime_model(solver=_MislabellingSolver(), self_looping=True)
    with pytest.raises(RuntimeError, match=re.escape(_MISLABELLED.type_id)) as excinfo:
        model.solve(params={"discount_factor": 1.0}, log_level="off")
    assert _COUNTER.type_id in str(excinfo.value)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ValueOnlyPayload:
    """A continuation that answers a value and no marginal."""

    rows: Float1D
    """The value the payload reports at any query."""

    @property
    def artifact_key(self) -> ArtifactKey:
        """Publish under the key an endogenous-grid parent demands."""
        return EGM_CONTINUATION

    @property
    def capabilities(self) -> ContinuationCapabilities:
        """Report a value everywhere and no marginal anywhere."""
        return ContinuationCapabilities(value=True)

    def value_at(self, *, query: FloatND) -> FloatND:
        """Return the constant value, broadcast to the query."""
        return jnp.broadcast_to(self.rows[0], jnp.shape(query))

    def marginal_at(self, *, query: FloatND, state: StateName) -> FloatND:
        """Refuse: this payload tabulates no marginal."""
        del query
        msg = f"This continuation publishes no marginal in {state!r}."
        raise ValueError(msg)

    def leaves(self) -> frozendict[tuple[str, ...], FloatND]:
        """Return the one published row by its path."""
        return frozendict({("rows",): self.rows})


class _ValueOnlySolver(WealthSolver):
    """Publishes a value-only continuation under the EGM key."""

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        kernels = super().build_period_kernels(context=context)
        return dataclasses.replace(
            kernels,
            continuation_spec=ContinuationSpec(
                template=context.place_on_regime_devices(
                    template=_ValueOnlyPayload(rows=_WEALTH.to_jax())
                ),
                artifact_key=EGM_CONTINUATION,
            ),
        )


@functools.partial(
    jax.tree_util.register_dataclass, data_fields=["count"], meta_fields=[]
)
@dataclasses.dataclass(frozen=True, kw_only=True)
class _UnreadableCarry:
    """A payload under the EGM key that answers no question about itself."""

    count: FloatND
    """The one array this payload carries."""

    @property
    def artifact_key(self) -> ArtifactKey:
        """Publish under the key an endogenous-grid parent demands."""
        return EGM_CONTINUATION


class _OpaqueSolver(WealthSolver):
    """Publishes a payload the engine cannot query under the EGM key."""

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        kernels = super().build_period_kernels(context=context)
        return dataclasses.replace(
            kernels,
            continuation_spec=ContinuationSpec(
                template=context.place_on_regime_devices(
                    template=_UnreadableCarry(count=jnp.asarray(0.0))
                ),
                artifact_key=EGM_CONTINUATION,
            ),
        )


class _MarginalDemandingSolver(WealthSolver):
    """Demands the value and the resources marginal of its targets."""

    @property
    def required_continuation_keys(self) -> frozenset[ArtifactKey]:
        return frozenset({EGM_CONTINUATION})

    @property
    def required_continuation_capabilities(self) -> ContinuationCapabilities:
        return ContinuationCapabilities(
            value=True, marginal_states=frozenset({EGM_ENDOGENOUS_COORDINATE})
        )


def _continuation_target_model(*, target_solver: Solver) -> Model:
    """A two-regime model whose target publishes `target_solver`'s continuation."""
    return Model(
        edges={
            "alive": Transition(
                targets={
                    "alive": tuple(range(_N_PERIODS - 2)),
                    "dead": tuple(range(_N_PERIODS - 1)),
                },
                law=DeterministicTransition(func=next_regime_dead),
            )
        },
        regimes={
            "alive": Regime(
                states={"wealth": _WEALTH},
                state_transitions={"wealth": next_wealth},
                functions={"utility": utility},
                solver=_MarginalDemandingSolver(),
            ),
            "dead": Regime(
                states={"wealth": _WEALTH},
                functions={"utility": dead_utility},
                solver=target_solver,
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=_N_PERIODS - 1, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: "alive"},
    )


def test_a_source_demanding_a_marginal_refuses_a_target_that_publishes_none() -> None:
    """A parent that inverts an Euler equation needs its target's marginal, and a
    target whose reader publishes only a value is refused while the model builds."""
    with pytest.raises(RegimeInitializationError, match="marginal"):
        _continuation_target_model(target_solver=_ValueOnlySolver())


def test_a_payload_that_is_not_a_reader_is_refused_at_model_build() -> None:
    """A continuation the engine cannot query is named at build, not at solve."""
    with pytest.raises(RegimeInitializationError, match="continuation reader"):
        _continuation_target_model(target_solver=_OpaqueSolver())


class _UndeclaredReplaySolver(WealthSolver):
    """Publishes values but says nothing about how simulation reads its decision."""

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        kernels = super().build_period_kernels(context=context)
        return SolutionKernels(period_kernels=kernels.period_kernels)


def test_an_external_solver_declaring_no_replay_route_is_refused_at_build() -> None:
    """Silence about replay is a build error naming the regime and the solver."""
    with pytest.raises(ModelInitializationError) as excinfo:
        _two_regime_model(solver=_UndeclaredReplaySolver())
    message = str(excinfo.value)
    assert "'alive'" in message
    assert "_UndeclaredReplaySolver" in message
    assert "replay_route" in message


def _die_at_the_end(age: ScalarFloat) -> ScalarInt:
    """Stay alive until the last period, then die into the terminal regime."""
    return jnp.where(age < _N_PERIODS - 2, RegimeId.alive, RegimeId.dead)


def _choice_utility(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> FloatND:
    """Strictly decreasing in consumption, so the grid argmax is its lowest node."""
    return wealth - consumption


_CONSUMPTION = LinSpacedGrid(start=0.0, stop=1.0, n_points=3)


def _choice_model(*, solver: Solver) -> Model:
    return Model(
        edges={
            "alive": Transition(
                targets={
                    "alive": tuple(range(_N_PERIODS - 2)),
                    "dead": tuple(range(_N_PERIODS - 1)),
                },
                law=DeterministicTransition(func=_die_at_the_end),
            )
        },
        regimes={
            "alive": Regime(
                states={"wealth": _WEALTH},
                actions={"consumption": _CONSUMPTION},
                state_transitions={"wealth": next_wealth},
                functions={"utility": _choice_utility},
                solver=solver,
            ),
            "dead": Regime(
                states={"wealth": _WEALTH},
                functions={"utility": dead_utility},
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=_N_PERIODS - 1, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: "alive"},
    )


def test_grid_recomputation_replay_takes_the_argmax_over_the_declared_action_grid() -> (
    None
):
    """A `GRID_RECOMPUTATION` solver's simulated action is the grid argmax."""
    result = _choice_model(solver=WealthSolver()).simulate(
        params={"discount_factor": 1.0},
        initial_conditions={
            "wealth": jnp.asarray([1.0, 3.0]),
            "age": jnp.zeros(2),
            "regime_id": jnp.asarray([RegimeId.alive, RegimeId.alive]),
        },
        log_level="off",
    )
    alive_rows = result.to_dataframe().query("regime_name == 'alive'")
    assert len(alive_rows) == 2 * (_N_PERIODS - 1)
    np.testing.assert_array_equal(
        alive_rows["consumption"].to_numpy(), np.zeros(2 * (_N_PERIODS - 1))
    )


class _UnsupportedReplaySolver(WealthSolver):
    """Declares that its solved decision cannot be reproduced in simulation."""

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        kernels = super().build_period_kernels(context=context)
        return SolutionKernels(
            period_kernels=kernels.period_kernels,
            replay_route=DeclaredReplay.UNSUPPORTED,
        )


def test_a_solver_declaring_unsupported_replay_solves_but_refuses_to_simulate() -> None:
    """`UNSUPPORTED` keeps the solve and refuses simulation before any forward step."""
    model = _choice_model(solver=_UnsupportedReplaySolver())
    assert model._regimes["alive"].simulation.replay_route.replay_mode is (
        ReplayMode.UNSUPPORTED
    )
    solution = model.solve(params={"discount_factor": 1.0}, log_level="off")
    np.testing.assert_array_equal(
        np.asarray(solution.values[0]["alive"]), np.asarray(_WEALTH.to_jax())[:, None]
    )
    with pytest.raises(UnsupportedOperationError) as excinfo:
        model.simulate(
            params={"discount_factor": 1.0},
            initial_conditions={
                "wealth": jnp.asarray([1.0, 3.0]),
                "age": jnp.zeros(2),
                "regime_id": jnp.asarray([RegimeId.alive, RegimeId.alive]),
            },
            solution=solution,
            log_level="off",
        )
    message = str(excinfo.value)
    assert "'alive'" in message
    assert "_UnsupportedReplaySolver" in message


@pytest.mark.parametrize(
    "period_group_keys",
    [
        frozendict({"0": "group", "1": "group"}),
        frozendict({0: ["group"], 1: ["group"]}),
    ],
    ids=["wrong-key-type", "wrong-value-type"],
)
def test_solution_kernels_refuse_a_wrongly_typed_mapping_entry(
    period_group_keys: frozendict[int, Hashable],
) -> None:
    """Every entry of a mapping a solver hands over in `SolutionKernels` is checked."""
    with pytest.raises(BeartypeCallHintParamViolation):
        SolutionKernels(
            period_kernels=frozendict({}), period_group_keys=period_group_keys
        )
