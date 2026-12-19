"""Two regimes acting in one period: the first one's donation reaches the second.

A donation replaces the three rolling input mappings rather than editing them,
so every later use in the same period has to read the replaced mappings. With
one acting regime per period nothing observes the difference: the period's only
dispatch is also its first. Here both regimes act in every period and both
donate, so the second dispatch of a period runs after a donation has already
replaced the mappings, and the next period reads what the second dispatch left
behind.

The twin is the same model solved with the same solver class with its
`donation_candidates` emptied: same programs, same arguments, same dispatch
order, nothing handed to the compiler. Its published values are the reference.
"""

import dataclasses
import functools
import logging
from collections.abc import Callable, Mapping
from typing import NotRequired, Protocol, TypedDict, Unpack, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from _lcm.execution.scheduler import DispatchUnit
from _lcm.execution.value_transfer import ValueArtifactAddress
from _lcm.solution import backward_induction
from _lcm.solution.continuation_reads import continuation_leaf_reads
from _lcm.solution.solve_inputs import SolveInputMappings, locate_artifact
from _lcm.time import TimeAxis
from _lcm.typing import FlatParams, PytreeValue
from lcm import (
    AgeGrid,
    LinSpacedGrid,
    Model,
    Regime,
    categorical,
)
from lcm.solver_api import (
    ArtifactKey,
    ContinuationArtifact,
    ContinuationCapabilities,
    KernelOutput,
    SolverExecutionCapabilities,
)
from lcm.solvers import (
    ContinuationSpec,
    CoreBuildContext,
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    DeclaredReplay,
    OutputRole,
    SolutionKernels,
    SolveBuildContext,
    Solver,
    SolverBuildContext,
    StateActionSpace,
    StateAxesLeading,
    solve_context,
)
from lcm.typing import (
    ContinuousState,
    Float1D,
    Float2D,
    FloatND,
    ReferenceName,
    RegimeName,
    ScalarFloat,
    ScalarInt,
    StateName,
)
from tests.test_solver_api_out_of_tree import TerminalPublisher, dead_utility


class _DonatedKwargs(TypedDict):
    donations: frozendict[
        backward_induction._CoreTriple, tuple[backward_induction.ResolvedDonation, ...]
    ]
    unit: backward_induction.DispatchUnit
    inputs: backward_induction.SolveInputMappings
    templates: backward_induction.SolveInputMappings
    registry: backward_induction.BufferRegistry


class _ExtraKernelKwargs(TypedDict):
    regime_name: NotRequired[RegimeName]
    next_edge_to_V_arr: NotRequired[Mapping[backward_induction._EdgeKey, FloatND]]
    period_solution: NotRequired[dict[RegimeName, FloatND]]
    retain_replay: NotRequired[bool]
    selected_artifact_keys: NotRequired[frozenset[ArtifactKey]]


_N_PERIODS = 3
_WEALTH = LinSpacedGrid(start=1.0, stop=5.0, n_points=5)
_ACTING_REGIMES = ("early", "late")
_COUNTER = ArtifactKey(type_id="tests.two_regime_donated_counter", schema_version=1)


@categorical(ordered=False)
class RegimeId:
    """Two acting regimes that stay where they are, plus a terminal one."""

    early: ScalarInt
    late: ScalarInt
    dead: ScalarInt


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _ReadableCounter[Count: FloatND | StateAxesLeading]:
    """A one-leaf continuation that answers the reader protocol."""

    count: Count

    @property
    def artifact_key(self) -> ArtifactKey:
        """Name the versioned key this payload is published under."""
        return _COUNTER

    @property
    def capabilities(self) -> ContinuationCapabilities:
        """Report that the payload answers no query of its own."""
        return ContinuationCapabilities()

    def value_at(self, *, query: FloatND) -> FloatND:
        """Refuse a value query: this payload publishes leaves only."""
        raise NotImplementedError

    def marginal_at(self, *, query: FloatND, state: StateName) -> FloatND:
        """Refuse a marginal query: this payload publishes leaves only."""
        raise NotImplementedError

    def leaves(self) -> frozendict[tuple[str, ...], Count]:
        """Return the one addressable array of this payload."""
        return frozendict({("count",): self.count})


def _utility(wealth: ContinuousState) -> ScalarFloat:
    """Report flow utility equal to wealth, so the fixture stays arithmetic."""
    return wealth


def _next_wealth(wealth: ContinuousState) -> ScalarFloat:
    """Keep wealth where it is, so every period sees the same grid."""
    return wealth


def _counting_value(
    *, wealth: Float1D, count: FloatND
) -> tuple[Float2D, _ReadableCounter[FloatND]]:
    """Publish wealth plus the running count, and the count incremented."""
    return (wealth + count)[:, None], _ReadableCounter(count=count + 1.0)


# keyword-only-exempt: library-callback=lcm.solvers.CoreProgram.argument_builder
def _counting_arguments(
    build: CoreBuildContext, /, *, regime_name: RegimeName
) -> frozendict[ReferenceName, PytreeValue]:
    """Feed the state grid and the regime's own published count to the program."""
    build = solve_context(build)
    return frozendict(
        {
            "wealth": build.state_action_space.states["wealth"],
            "count": build.next_regime_to_continuation[regime_name].count,  # ty: ignore[missing-attribute]
        }
    )


class _CountingCore(Protocol):
    def __call__(
        self, *, wealth: Float1D, count: FloatND
    ) -> tuple[Float2D, _ReadableCounter[FloatND]]: ...


class _CountingArguments(TypedDict):
    wealth: Float1D
    count: FloatND


@dataclasses.dataclass(frozen=True, kw_only=True)
class _GraphKernel:
    """A period kernel dispatching its single declared program."""

    program: CoreProgram
    regime_name: RegimeName

    def core_programs(self) -> Mapping[str, CoreProgram]:
        """Expose the one program the engine compiles and dispatches."""
        return frozendict({"main": self.program})

    def with_fixed_params(self, *, fixed_flat_params: FlatParams) -> _GraphKernel:  # noqa: ARG002
        """Return itself: the fixture reads no fixed parameter."""
        return self

    def __call__(
        self,
        *,
        compiled_cores: frozendict[str, Callable[..., PytreeValue]],
        state_action_space: StateActionSpace,
        next_regime_to_V_arr: frozendict[RegimeName, FloatND],
        next_regime_to_continuation: frozendict[RegimeName, ContinuationArtifact],
        flat_params: FlatParams,
        period: int,
        ages: TimeAxis,
        logger: logging.Logger,  # noqa: ARG002
        **_unused: Unpack[_ExtraKernelKwargs],
    ) -> KernelOutput:
        """Build the program's arguments and dispatch its compiled core."""
        context = SolveBuildContext(
            state_action_space=state_action_space,
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=next_regime_to_continuation,
            flat_params=flat_params,
            period=period,
            ages=ages,
        )
        value, artifact = cast("_CountingCore", compiled_cores["main"])(
            **cast("_CountingArguments", self.program.argument_builder(context))
        )
        return KernelOutput(value=value, continuations=frozendict({_COUNTER: artifact}))


class _CounterSolver(Solver):
    """Reads its own next-period count and republishes it incremented."""

    donation_candidates: tuple[str, ...] = ()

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
        """Demand the counter the regime itself publishes."""
        return frozenset({_COUNTER})

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        """Declare one dense program per active period, reading the count leaf."""
        regime_name = context.regime_name
        template = context.place_on_regime_devices(
            template=_ReadableCounter(count=jnp.zeros(()))
        )
        kernels = {}
        for period in context.regimes_to_active_periods[regime_name]:
            program = CoreProgram(
                name="main",
                function=_counting_value,
                argument_builder=functools.partial(
                    _counting_arguments, regime_name=regime_name
                ),
                requirements=CoreExecutionRequirements(
                    value_reads=continuation_leaf_reads(
                        template=template,
                        artifact_key=_COUNTER,
                        target=regime_name,
                        source_regime=regime_name,
                        source_period=period,
                        core_key="main",
                        argument_by_leaf=frozendict({("count",): "count"}),
                    )
                ),
                output_roles=(
                    OutputRole.VALUE,
                    _ReadableCounter(count=StateAxesLeading(state_names=(), shape=())),
                ),
                disposition=CoreExecutionDisposition.DENSE,
                disposition_reason="one_row_per_state_node",
                donation_candidates=self.donation_candidates,
            )
            kernels[period] = _GraphKernel(program=program, regime_name=regime_name)
        return SolutionKernels(
            period_kernels=frozendict(kernels),
            continuation_spec=ContinuationSpec(
                template=template, artifact_key=_COUNTER
            ),
            replay_route=DeclaredReplay.GRID_RECOMPUTATION,
        )


class _DonatingCounterSolver(_CounterSolver):
    """The same solver, naming its count argument as a donation candidate."""

    donation_candidates = ("count",)


def _model(*, solver_class: type[_CounterSolver]) -> Model:
    """Build the two-regime model, both regimes acting at every non-final age.

    Each acting regime stays in itself until the last acting age, where it
    moves into the terminal `dead`.
    """
    return Model(
        regimes={
            name: Regime(
                states={"wealth": _WEALTH},
                state_transitions={"wealth": _next_wealth},
                functions={"utility": _utility},
                solver=solver_class(),
            )
            for name in _ACTING_REGIMES
        }
        | {
            "dead": Regime(
                states={"wealth": _WEALTH},
                functions={"utility": dead_utility},
                solver=TerminalPublisher(parent=solver_class()),
            )
        },
        ages=AgeGrid(start=0, inclusive_stop=_N_PERIODS, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: _ACTING_REGIMES},
        edges={name: {name: (0, 1), "dead": 2} for name in _ACTING_REGIMES},
    )


def _published(
    *, solver_class: type[_CounterSolver]
) -> dict[tuple[int, RegimeName], NDArray[np.float32 | np.float64]]:
    """Solve and return every published value array, keyed by period and regime."""
    solution = _model(solver_class=solver_class).solve(
        params={"discount_factor": 1.0}, log_level="off"
    )
    return {
        (period, regime): np.asarray(solution.values[period][regime])
        for period in range(_N_PERIODS)
        for regime in _ACTING_REGIMES
    }


@pytest.fixture(scope="module")
def published_values() -> tuple[
    dict[tuple[int, RegimeName], NDArray[np.float32 | np.float64]],
    dict[tuple[int, RegimeName], NDArray[np.float32 | np.float64]],
]:
    """The values the donating solve and its non-donating twin publish."""
    return (
        _published(solver_class=_DonatingCounterSolver),
        _published(solver_class=_CounterSolver),
    )


@pytest.mark.parametrize(
    ("period", "regime"),
    [(period, regime) for period in range(_N_PERIODS) for regime in _ACTING_REGIMES],
)
def test_donation_by_the_first_of_two_acting_regimes_changes_no_value(
    *,
    period: int,
    regime: RegimeName,
    published_values: tuple[
        dict[tuple[int, RegimeName], NDArray[np.float32 | np.float64]],
        dict[tuple[int, RegimeName], NDArray[np.float32 | np.float64]],
    ],
) -> None:
    """Both regimes publish bit-identical values with and without donation."""
    donating, plain = published_values

    np.testing.assert_array_equal(donating[(period, regime)], plain[(period, regime)])


@dataclasses.dataclass(frozen=True, kw_only=True)
class _UnitInputs:
    """What one dispatch unit was handed, and what it was allowed to donate."""

    unit: DispatchUnit
    inputs: SolveInputMappings
    templates: SolveInputMappings
    donated: tuple[ValueArtifactAddress, ...]


def _record_unit_inputs(*, monkeypatch: pytest.MonkeyPatch) -> list[_UnitInputs]:
    """Solve the donating model, recording the mappings every unit was handed."""
    recorded: list[_UnitInputs] = []
    donate = backward_induction._donated_input_arrays

    def _observe(
        **kwargs: Unpack[_DonatedKwargs],
    ) -> tuple[backward_induction._DonatedInput, ...]:
        donated = donate(**kwargs)
        recorded.append(
            _UnitInputs(
                unit=kwargs["unit"],
                inputs=kwargs["inputs"],
                templates=kwargs["templates"],
                donated=tuple(item.artifact for item in donated),
            )
        )
        return donated

    monkeypatch.setattr(backward_induction, "_donated_input_arrays", _observe)
    _published(solver_class=_DonatingCounterSolver)
    return recorded


def test_the_first_regime_of_a_period_donates_before_the_second_dispatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard the premise: 'early' hands a buffer over ahead of 'late' every period."""
    recorded = _record_unit_inputs(monkeypatch=monkeypatch)

    donating_periods = {record.unit.period for record in recorded if record.donated}
    assert donating_periods == {0, 1}
    for period in sorted(donating_periods):
        units = [
            record.unit.regime for record in recorded if record.unit.period == period
        ]
        assert units.index("early") < units.index("late")
        assert [
            record.donated
            for record in recorded
            if record.unit.period == period and record.unit.regime == "early"
        ] != [()]


def test_the_second_regime_of_a_period_reads_the_replaced_mappings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A buffer 'early' donated stands at its template when 'late' is planned.

    A donation replaces the three mappings, so a `SolveInputMappings` built
    before it is stale. The second unit of the period must be handed the
    replaced mappings, not the snapshot the period opened with.
    """
    recorded = _record_unit_inputs(monkeypatch=monkeypatch)
    by_dispatch = {
        (record.unit.period, record.unit.regime): record for record in recorded
    }

    for period in (0, 1):
        for artifact in by_dispatch[(period, "early")].donated:
            later = by_dispatch[(period, "late")]
            assert locate_artifact(inputs=later.inputs, artifact=artifact) is (
                locate_artifact(inputs=later.templates, artifact=artifact)
            )
