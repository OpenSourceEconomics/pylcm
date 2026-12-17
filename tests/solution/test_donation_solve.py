"""A solver that names a donation candidate has it donated by the engine.

The engine donates the leaf whose last remaining reader is the dispatch it is
lowering, keeps the solve-lifetime template, and publishes exactly the values a
non-donating twin publishes.
"""

import dataclasses
import re
from typing import Unpack

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.execution.core_program import CoreBuildContext, solve_context
from _lcm.execution.donation import DonatedBuffer, ResolvedDonation
from _lcm.execution.liveness import PlannedInputLiveness
from _lcm.execution.scheduler import BufferRegistry, DispatchUnit, shard_identities
from _lcm.execution.value_transfer import ValueArtifactAddress, ValueArtifactKind
from _lcm.solution import backward_induction
from _lcm.solution.backward_induction import _DonatedInput
from _lcm.solution.continuation_reads import continuation_leaf_reads
from _lcm.solution.kernel_output import ConsumedKernelOutput
from _lcm.solution.solve_inputs import SolveInputMappings
from _lcm.typing import FootprintTree, PytreeValue
from lcm.exceptions import ExecutionPlanningError
from lcm.solver_api import (
    ArtifactKey,
    ContinuationCapabilities,
    SolutionResult,
    SolverExecutionCapabilities,
)
from lcm.solvers import (
    ContinuationSpec,
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    DeclaredReplay,
    OutputRole,
    SolutionKernels,
    Solver,
    SolverBuildContext,
    StateAxesLeading,
)
from lcm.typing import Float1D, Float2D, FloatND, ReferenceName, StateName
from tests.execution._buffer_registry import declared_shards
from tests.solution._callback_types import ConsumeOutputKwargs
from tests.solution.test_compilation_identity import _lowering_key
from tests.test_solver_api_out_of_tree import (
    _N_PERIODS,
    _GraphKernel,
    _two_regime_model,
)

_COUNTER = ArtifactKey(type_id="tests.donated_counter", schema_version=1)
_TEMPLATES: list[_ReadableCounter] = []
_DISPATCHED: list[FloatND] = []


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _ReadableCounter:
    """A one-leaf continuation that answers the reader protocol."""

    count: FloatND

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

    def leaves(self) -> frozendict[tuple[str, ...], FloatND]:
        """Return the one addressable array of this payload."""
        return frozendict({("count",): self.count})


def _counting_value(
    *, wealth: Float1D, count: FloatND
) -> tuple[Float2D, _ReadableCounter]:
    """Publish wealth plus the running count, and the count incremented."""
    return (wealth + count)[:, None], _ReadableCounter(count=count + 1.0)


def _counting_arguments(
    build: CoreBuildContext,
) -> frozendict[ReferenceName, PytreeValue]:
    """Feed the state grid and the target's published count to the program."""
    build = solve_context(build)
    counter = build.next_regime_to_continuation["alive"]
    assert isinstance(counter, _ReadableCounter)
    arguments = frozendict(
        {
            "wealth": build.state_action_space.states["wealth"],
            "count": counter.count,
        }
    )
    _DISPATCHED.append(arguments["count"])
    return arguments


class _CounterSolver(Solver):
    """Reads its own next-period count and republishes it incremented."""

    @property
    def capabilities(self) -> SolverExecutionCapabilities:
        """Describe the fixture's narrowly scoped reference computation."""
        return SolverExecutionCapabilities(
            required_declaration="Regime",
            problem_shape="Reference fixture computation",
            prerequisites="Fixture-specific model contract",
            main_tradeoff="Reference implementation for contract tests",
        )

    donation_candidates: tuple[str, ...] = ()

    @property
    def required_continuation_keys(self) -> frozenset[ArtifactKey]:
        """Demand the counter its own regime publishes."""
        return frozenset({_COUNTER})

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        """Declare one dense program per active period, reading the count leaf."""
        template = _ReadableCounter(count=jnp.zeros(()))
        _TEMPLATES.append(template)
        kernels = {}
        for period in context.regimes_to_active_periods[context.regime_name]:
            program = CoreProgram(
                name="main",
                function=_counting_value,
                argument_builder=_counting_arguments,
                requirements=CoreExecutionRequirements(
                    value_reads=continuation_leaf_reads(
                        template=template,
                        artifact_key=_COUNTER,
                        target="alive",
                        source_regime="alive",
                        source_period=period,
                        core_key="main",
                        argument_by_leaf=frozendict({("count",): "count"}),
                    )
                ),
                output_roles=(
                    OutputRole.VALUE,
                    _ReadableCounter(
                        count=StateAxesLeading(state_names=(), shape=())  # ty: ignore[invalid-argument-type]
                    ),
                ),
                disposition=CoreExecutionDisposition.DENSE,
                disposition_reason="one_row_per_state_node",
                donation_candidates=self.donation_candidates,
            )
            kernels[period] = _GraphKernel(
                programs=frozendict({"main": program}),
                continuation_key=_COUNTER,
            )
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


def _solve(*, solver: Solver) -> SolutionResult:
    """Solve the self-looping two-regime model with the given solver."""
    _TEMPLATES.clear()
    _DISPATCHED.clear()
    return _two_regime_model(solver=solver, self_looping=True).solve(
        params={"discount_factor": 1.0}, log_level="off"
    )


def _reads_deleted_at_dispatch(
    *, solver: Solver, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[int, bool]]:
    """Report, per period, whether the count read is unreadable once it returns."""
    observed: list[tuple[int, bool]] = []
    consume = backward_induction.consume_kernel_output

    def _observe(**kwargs: Unpack[ConsumeOutputKwargs]) -> ConsumedKernelOutput:
        result = consume(**kwargs)
        if kwargs["regime_name"] == "alive":
            period = kwargs["period"]
            assert isinstance(period, int)
            observed.append((period, _DISPATCHED[-1].is_deleted()))
        return result

    monkeypatch.setattr(backward_induction, "consume_kernel_output", _observe)
    _solve(solver=solver)
    return observed


def test_a_donated_argument_is_unreadable_when_its_dispatch_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every period but the last hands its count leaf to its own executable."""
    assert _reads_deleted_at_dispatch(
        solver=_DonatingCounterSolver(), monkeypatch=monkeypatch
    ) == [(2, False), (1, True), (0, True)]


def test_a_non_donating_solver_leaves_every_read_readable_at_its_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a candidate nothing is donated, so every read survives its call."""
    assert _reads_deleted_at_dispatch(
        solver=_CounterSolver(), monkeypatch=monkeypatch
    ) == [(2, False), (1, False), (0, False)]


def test_the_solve_lifetime_template_survives_a_donating_solve() -> None:
    """The last period reads the template, which no release or donation frees."""
    _solve(solver=_DonatingCounterSolver())

    assert not _TEMPLATES[-1].count.is_deleted()


@pytest.fixture(scope="module")
def published_values() -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Per period, the values the donating and the non-donating solver publish."""
    donating = _solve(solver=_DonatingCounterSolver())
    plain = _solve(solver=_CounterSolver())
    return (
        {
            period: np.asarray(donating.values[period]["alive"])
            for period in range(_N_PERIODS)
        },
        {
            period: np.asarray(plain.values[period]["alive"])
            for period in range(_N_PERIODS)
        },
    )


@pytest.mark.parametrize("period", range(_N_PERIODS))
def test_donation_changes_no_published_value(
    *,
    period: int,
    published_values: tuple[dict[int, np.ndarray], dict[int, np.ndarray]],
) -> None:
    """The donating and the non-donating solver publish identical values."""
    donating, plain = published_values

    np.testing.assert_array_equal(donating[period], plain[period])


_VALUE = ValueArtifactAddress(
    kind=ValueArtifactKind.REGIME_VALUE, period=1, regime="alive"
)


def _donation(*, argument: str = "next_value") -> ResolvedDonation:
    """One resolved donation of the regime value the fixtures address."""
    return ResolvedDonation(
        argument=argument,
        artifacts=(_VALUE,),
        buffer=DonatedBuffer.STORED_ARTIFACT,
    )


def _mappings(*, value: FloatND) -> SolveInputMappings:
    """Rolling input mappings holding one regime value and nothing else."""
    return SolveInputMappings(
        next_regime_to_V_arr=frozendict({"alive": value}),
        next_regime_to_continuation=frozendict({}),
        next_edge_to_V_arr=frozendict({}),
    )


def _locate_donated(
    *,
    donations: frozendict[tuple[str, int, str], tuple[ResolvedDonation, ...]],
    programs: tuple[str, ...],
    value: FloatND,
    template: FloatND,
    registry: BufferRegistry,
) -> tuple[_DonatedInput, ...]:
    """Run the loop's pre-dispatch donation check over one dispatch unit."""
    return backward_induction._donated_input_arrays(
        donations=donations,
        unit=DispatchUnit(period=0, regime="alive", programs=programs),
        inputs=_mappings(value=value),
        templates=_mappings(value=template),
        registry=registry,
    )


def test_two_programs_of_one_unit_may_not_donate_one_artifact() -> None:
    """One buffer is handed over once, whichever program of the unit names it."""
    with pytest.raises(ExecutionPlanningError, match="lowered two programs to donate"):
        _locate_donated(
            donations=frozendict(
                {
                    ("alive", 0, "main"): (_donation(),),
                    ("alive", 0, "second"): (_donation(argument="also_next"),),
                }
            ),
            programs=("main", "second"),
            value=jnp.arange(3.0),
            template=jnp.zeros(3),
            registry=BufferRegistry(),
        )


def test_an_artifact_standing_at_its_template_is_not_donated() -> None:
    """A key whose leaf is the solve-lifetime template is no input of its own."""
    template = jnp.zeros(3)

    with pytest.raises(ExecutionPlanningError, match="not a solve input of its own"):
        _locate_donated(
            donations=frozendict({("alive", 0, "main"): (_donation(),)}),
            programs=("main",),
            value=template,
            template=template,
            registry=BufferRegistry(),
        )


def test_a_buffer_no_executable_produced_is_not_donated() -> None:
    """A buffer the model owns is refused however the ledger reads its key."""
    value = jnp.arange(3.0)
    registry = BufferRegistry()
    registry = registry.with_not_produced(tree=(value,))

    with pytest.raises(ExecutionPlanningError, match="no compiled executable produced"):
        _locate_donated(
            donations=frozendict({("alive", 0, "main"): (_donation(),)}),
            programs=("main",),
            value=value,
            template=jnp.zeros(3),
            registry=registry,
        )


def test_a_buffer_a_second_key_still_names_is_not_donated() -> None:
    """A key the ledger did not close keeps the buffer its partner would donate."""
    value = jnp.arange(3.0)
    registry = BufferRegistry()
    registry = registry.with_registered(array=value, artifact="another_key")

    with pytest.raises(ExecutionPlanningError, match="still name"):
        _locate_donated(
            donations=frozendict({("alive", 0, "main"): (_donation(),)}),
            programs=("main",),
            value=value,
            template=jnp.zeros(3),
            registry=registry,
        )


def test_the_input_templates_are_declared_before_the_first_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No solve-lifetime template buffer is a release candidate at any period."""
    snapshots: list[frozenset[tuple[int, int]]] = []
    with_not_produced = BufferRegistry.with_not_produced

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def snapshotting(self: BufferRegistry, *, tree: FootprintTree) -> BufferRegistry:
        declared = with_not_produced(self, tree=tree)
        snapshots.append(declared_shards(registry=declared))
        return declared

    monkeypatch.setattr(BufferRegistry, "with_not_produced", snapshotting)
    _solve(solver=_DonatingCounterSolver())

    assert shard_identities(array=_TEMPLATES[-1].count) <= snapshots[0]


def test_the_donation_set_is_part_of_the_lowering_key() -> None:
    """Two lowerings that differ only in what they donate are two executables."""
    identity = ("program", "model", "alive", "main", None, None)
    plain = _lowering_key(program_identity=identity, layout_key=("layout",))
    donating = _lowering_key(
        program_identity=identity,
        layout_key=("layout",),
        donated_arguments=("count",),
    )

    assert plain != donating


def _plan_donations(
    *,
    donations: frozendict[
        backward_induction._CoreCandidate,
        tuple[ResolvedDonation, ...],
    ],
) -> None:
    """Run the plan-time donation check over a mapping of width candidates."""
    backward_induction._fail_if_a_unit_donates_one_artifact_twice(donations=donations)


def test_a_plan_donating_one_artifact_from_two_programs_is_refused() -> None:
    """A plan handing one buffer over twice names it before anything compiles."""
    with pytest.raises(ExecutionPlanningError, match=re.escape(repr(_VALUE))):
        _plan_donations(
            donations=frozendict(
                {
                    (("alive", 0, "main"), frozendict({})): (_donation(),),
                    (("alive", 0, "second"), frozendict({})): (
                        _donation(argument="also_next"),
                    ),
                }
            )
        )


def test_a_plan_donating_one_artifact_at_two_widths_of_one_program_is_accepted() -> (
    None
):
    """Two widths of one core are alternatives, so only one of them is dispatched."""
    assert (
        _plan_donations(
            donations=frozendict(
                {
                    (("alive", 0, "main"), frozendict({})): (_donation(),),
                    (("alive", 0, "main"), frozendict({"consumption": 4})): (
                        _donation(),
                    ),
                }
            )
        )
        is None
    )


def test_two_solves_cannot_observe_each_others_registrations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each solve starts from an empty registry value and threads only its own."""
    register = backward_induction.register_rolled_inputs
    seen: list[list[BufferRegistry]] = []
    produced: list[list[BufferRegistry]] = []

    def recording(
        *,
        inputs: SolveInputMappings,
        next_period: int,
        ledger: PlannedInputLiveness,
        registry: BufferRegistry,
    ) -> BufferRegistry:
        returned = register(
            inputs=inputs, next_period=next_period, ledger=ledger, registry=registry
        )
        seen[-1].append(registry)
        produced[-1].append(returned)
        return returned

    monkeypatch.setattr(backward_induction, "register_rolled_inputs", recording)
    for _ in range(2):
        seen.append([])
        produced.append([])
        _solve(solver=_DonatingCounterSolver())

    first_solve_values = {id(registry) for registry in produced[0] + seen[0]}
    assert (
        [not solve[0].keys_by_shard for solve in seen],
        first_solve_values.isdisjoint(id(registry) for registry in seen[1]),
    ) == ([True, True], True)
