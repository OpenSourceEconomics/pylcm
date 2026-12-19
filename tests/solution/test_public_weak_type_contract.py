"""A published internal edge carries its weak typing through a public solve.

A budgeted solve resolves a planned producer at every width of its frontier and
lowers the consumer against one of them, before the planner selects which width
runs. A scalar whose weak typing follows the width would therefore hand the
consumer arithmetic it was not traced for, so the solve refuses it while the
period is planned. A producer holding one convention at every width — weakly
typed throughout or strongly typed throughout — publishes one subtree and is
admitted.
"""

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Literal, Unpack

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal as aaae

from _lcm.execution.core_program import (
    CoreBuildContext,
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    InternalInputRef,
    InternalOutputSpec,
    SolveBuildContext,
    solve_context,
)
from _lcm.execution.output_layout import VALUE, StateAxesLeading
from _lcm.solution import backward_induction
from _lcm.solution.contract import SolutionKernels, SolverBuildContext
from _lcm.time import TimeAxis
from _lcm.typing import FlatParams, FloatND, PytreeValue
from lcm import (
    AgeGrid,
    AgeRange,
    DeterministicTransition,
    DiscreteGrid,
    LinSpacedGrid,
    Model,
    Transition,
)
from lcm.exceptions import ExecutionPlanningError
from lcm.execution import ExecutionConfig
from lcm.solver_api import (
    ContinuationArtifact,
    KernelOutput,
    ResultRetention,
    SolutionResult,
    SolverIdentity,
)
from lcm.solvers import GridSearch, ReducedAxis, StateActionSpace
from lcm.typing import ReferenceName, RegimeName
from tests.conftest import DECIMAL_PRECISION
from tests.solution.test_solve_executable_readiness import _ExtraKernelKwargs
from tests.test_models.deterministic.regression import (
    START_AGE,
    LaborSupply,
    RegimeId,
    dead,
    get_params,
    next_regime,
    working_life,
)

_N_PERIODS = 3
_N_WEALTH = 3
_CANDIDATES = 5

# Frontier width at which the width-dependent producer publishes a weak scalar.
_WEAK_WIDTH = 1

# Budget generous enough to offer the candidate axis its whole width frontier.
_DEVICE_MEMORY_BYTES = 2**32


def _reduced_row(*, x: FloatND, candidate: FloatND, width: int) -> FloatND:
    """Return the state row shifted by the candidate maximum, at any legal width.

    The block count follows the planner's width and the padded tail is `-inf`,
    so the row itself is the same subtree at every width of the frontier. The
    row carries the regime's trailing member axis of length one.
    """
    pad = (-candidate.shape[0]) % width
    blocks = jnp.pad(candidate, (0, pad), constant_values=-jnp.inf).reshape((-1, width))
    best = jnp.asarray(-jnp.inf, dtype=x.dtype)
    for index in range(blocks.shape[0]):
        best = jnp.maximum(best, jnp.max(blocks[index]))
    return x[:, None] + best


def _weak_scalar_body(
    *, x: FloatND, candidate: FloatND, width: int
) -> tuple[FloatND, FloatND]:
    """Publish the reduced row and a weakly typed scalar at every width."""
    return _reduced_row(x=x, candidate=candidate, width=width), jnp.asarray(1.0)


def _strong_scalar_body(
    *, x: FloatND, candidate: FloatND, width: int
) -> tuple[FloatND, FloatND]:
    """Publish the reduced row and a strongly typed scalar at every width."""
    return (
        _reduced_row(x=x, candidate=candidate, width=width),
        jnp.asarray(1.0, dtype=x.dtype),
    )


def _width_dependent_scalar_body(
    *, x: FloatND, candidate: FloatND, width: int
) -> tuple[FloatND, FloatND]:
    """Publish a scalar that is weakly typed only at the narrowest width."""
    scalar = (
        jnp.asarray(1.0) if width == _WEAK_WIDTH else jnp.asarray(1.0, dtype=x.dtype)
    )
    return _reduced_row(x=x, candidate=candidate, width=width), scalar


_PRODUCER_BODIES = frozendict(
    {
        "weak": _weak_scalar_body,
        "strong": _strong_scalar_body,
        "width_dependent": _width_dependent_scalar_body,
    }
)


def _reader_body(*, x: FloatND, scalar: FloatND) -> FloatND:
    """Publish the state row, with its member axis, shifted by the handed scalar."""
    return (x + scalar)[:, None]


@dataclass(frozen=True, kw_only=True)
class _MaxReduction:
    """Semantics of the streamed candidate axis's reduction."""

    @property
    def semantic_key(self) -> tuple[str, int]:
        """Return the durable identity of this reduction."""
        return ("tests.public_weak_type_contract.max", 1)

    @property
    def exactness(self) -> Literal["exact"]:
        """Return `"exact"`: the fold is order independent."""
        return "exact"


@dataclass(frozen=True, kw_only=True)
class _StateAndCandidates:
    """Build the wealth row and the streamed candidate coordinate."""

    def __call__(
        self, context: CoreBuildContext
    ) -> frozendict[ReferenceName, PytreeValue]:
        """Return the wealth row and the candidate coordinate it reduces over."""
        context = solve_context(context)
        x = context.state_action_space.states["wealth"]
        return frozendict({"x": x, "candidate": jnp.arange(_CANDIDATES, dtype=x.dtype)})


@dataclass(frozen=True, kw_only=True)
class _StateOnly:
    """Build the wealth row the consumer shifts by its internal input."""

    def __call__(
        self, context: CoreBuildContext
    ) -> frozendict[ReferenceName, PytreeValue]:
        """Return the wealth row alone."""
        context = solve_context(context)
        return frozendict({"x": context.state_action_space.states["wealth"]})


def _programs(*, convention: str) -> frozendict[str, CoreProgram]:
    """Declare a planned producer publishing a scalar and the consumer reading it."""
    producer = CoreProgram(
        name="source",
        function=_PRODUCER_BODIES[convention],
        argument_builder=_StateAndCandidates(),
        requirements=CoreExecutionRequirements(
            reduced_axes=(
                ReducedAxis(
                    name="candidate",
                    coordinate_names=("candidate",),
                    coordinate_extents=(_CANDIDATES,),
                    canonical_order="c",
                    reduction=_MaxReduction(),
                    width_keyword="width",
                ),
            )
        ),
        output_roles=(VALUE, StateAxesLeading(state_names=())),
        disposition=CoreExecutionDisposition.PLANNED,
        internal_outputs=(InternalOutputSpec(label="scalar", path=(1,)),),
    )
    reader = CoreProgram(
        name="reader",
        function=_reader_body,
        argument_builder=_StateOnly(),
        requirements=CoreExecutionRequirements(
            internal_inputs=frozendict(
                {"scalar": InternalInputRef(producer="source", label="scalar")}
            )
        ),
        output_roles=VALUE,
        disposition=CoreExecutionDisposition.DENSE,
        disposition_reason="deliberately_dense:one_row_per_wealth_node",
    )
    return frozendict({"reader": reader, "source": producer})


@dataclass(frozen=True, kw_only=True)
class _ScalarEdgeKernel:
    """Dispatch the producer, then the consumer reading its published scalar."""

    programs: frozendict[str, CoreProgram]
    """The two-program graph this kernel publishes."""

    def core_programs(self) -> frozendict[str, CoreProgram]:
        """Return the graph as the sole execution authority."""
        return self.programs

    def core_program_order(self) -> tuple[str, ...]:
        """Return the producer, then its reader."""
        return ("source", "reader")

    def with_fixed_params(self, *, fixed_flat_params: FlatParams) -> _ScalarEdgeKernel:
        """Return this kernel; its programs read no fixed regime params."""
        del fixed_flat_params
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
        **unused: Unpack[_ExtraKernelKwargs],
    ) -> KernelOutput:
        """Hand the producer's published scalar to the consumer and publish its row."""
        del unused
        context = SolveBuildContext(
            state_action_space=state_action_space,
            next_regime_to_V_arr=next_regime_to_V_arr,
            next_regime_to_continuation=next_regime_to_continuation,
            flat_params=flat_params,
            period=period,
            ages=ages,
        )
        produced = compiled_cores["source"](
            **self.programs["source"].argument_builder(context)
        )
        assert isinstance(produced, tuple)
        assert len(produced) == 2
        value = compiled_cores["reader"](
            **self.programs["reader"].argument_builder(context),
            scalar=produced[1],
        )
        assert isinstance(value, jax.Array)
        return KernelOutput(value=value)


@dataclass(frozen=True, kw_only=True)
class _ScalarEdgeSolver(GridSearch):
    """Publish the scalar-edge graph at every active period of its regime.

    The producer's typing convention is named rather than held: a solver's
    declared fields enter the model's durable structure fingerprint, which
    admits plain declarative values and refuses a program body carried on one.
    """

    convention: str
    """Which of this module's producer bodies every period dispatches."""

    @property
    def identity(self) -> SolverIdentity:
        """Return this test solver's durable plugin identity."""
        return SolverIdentity(
            plugin_id="tests.public_weak_type_contract", plugin_version="1.0.0"
        )

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        """Share one kernel object across every active period of the regime."""
        kernel = _ScalarEdgeKernel(programs=_programs(convention=self.convention))
        return SolutionKernels(
            period_kernels=frozendict(
                dict.fromkeys(
                    context.regimes_to_active_periods[context.regime_name], kernel
                )
            )
        )


def _model(
    *,
    convention: str,
    execution_config: ExecutionConfig = ExecutionConfig(),  # noqa: B008
) -> Model:
    """Build the regression regime with its solver replaced by the scalar edge."""
    last_age = START_AGE + _N_PERIODS - 2
    return Model(
        edges={
            "working_life": Transition(
                targets={
                    "working_life": AgeRange(exclusive_stop=last_age),
                    "dead": AgeRange(exclusive_stop=last_age + 1),
                },
                law=DeterministicTransition(func=next_regime),
            )
        },
        regimes={
            "working_life": working_life.replace(
                states={
                    "wealth": LinSpacedGrid(
                        start=1, stop=float(_N_WEALTH), n_points=_N_WEALTH
                    )
                },
                actions={
                    "labor_supply": DiscreteGrid(category_class=LaborSupply),
                    "consumption": LinSpacedGrid(start=1, stop=3, n_points=3),
                },
                solver=_ScalarEdgeSolver(convention=convention),
            ),
            "dead": dead,
        },
        ages=AgeGrid(start=START_AGE, inclusive_stop=last_age + 1, step="Y"),
        regime_id_class=RegimeId,
        enable_jit=True,
        execution_config=execution_config,
        initial_nodes={18: "working_life"},
    )


def _solve(*, convention: str) -> SolutionResult:
    """Solve the scalar-edge model under a budget offering the whole frontier."""
    budgeted = _model(
        convention=convention,
        execution_config=ExecutionConfig(device_memory_bytes=_DEVICE_MEMORY_BYTES),
    )
    return budgeted.solve(
        params=get_params(n_periods=_N_PERIODS),
        log_level="off",
        retention=ResultRetention.VALUES,
    )


type _PlanningResult = tuple[
    frozendict[backward_induction._CoreTriple, backward_induction.ResolvedOutputLayout],
    frozendict[backward_induction._CoreCandidate, Hashable],
    frozendict[
        backward_induction._CoreCandidate, backward_induction.ResolvedCoreProgram
    ],
    frozendict[
        backward_induction._CoreCandidate,
        frozendict[ReferenceName, backward_induction.ShapeDtypePytree],
    ],
    backward_induction.PlannedInputLiveness[
        backward_induction._InputDispatch, backward_induction.ValueArtifactAddress
    ],
    frozendict[
        backward_induction._CoreCandidate,
        tuple[backward_induction.ResolvedDonation, ...],
    ],
    frozendict[
        backward_induction._CoreTriple, backward_induction._ProgramExecutionMetadata
    ],
    backward_induction._LazyCandidateFrontier,
]


def _capture_frontier[**Parameters](
    *,
    original: Callable[Parameters, _PlanningResult],
    frontiers: list[backward_induction._LazyCandidateFrontier],
) -> Callable[Parameters, _PlanningResult]:
    def observe(*args: Parameters.args, **kwargs: Parameters.kwargs) -> _PlanningResult:
        result = original(*args, **kwargs)
        frontiers.append(result[7])
        return result

    return observe


def _observe(
    *, monkeypatch: pytest.MonkeyPatch, convention: str
) -> tuple[SolutionResult, list[backward_induction._LazyCandidateFrontier]]:
    """Solve the fixture and return its result and the frontier of every plan."""
    frontiers: list[backward_induction._LazyCandidateFrontier] = []
    original_planning = backward_induction._resolve_output_layouts_and_lowering_keys

    observe_planning = _capture_frontier(
        original=original_planning, frontiers=frontiers
    )

    monkeypatch.setattr(
        backward_induction,
        "_resolve_output_layouts_and_lowering_keys",
        observe_planning,
    )
    return _solve(convention=convention), frontiers


def _consumed_producer(
    *, frontiers: list[backward_induction._LazyCandidateFrontier]
) -> tuple[
    backward_induction._LazyCandidateFrontier, backward_induction._CoreTriple, int
]:
    """Return a consumed producer with several widths, and its narrowest rank."""
    consumed = [
        (frontier, triple)
        for frontier in frontiers
        for triple, core in frontier.frontiers.items()
        if core.top_record is not None and len(core.widths) > 1
    ]
    assert consumed
    frontier, triple = consumed[0]
    return frontier, triple, len(frontier.frontiers[triple].widths) - 1


def test_a_width_dependent_published_weak_typing_is_refused_where_it_binds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A published scalar whose weak typing follows the width is refused when bound.

    Consumers are lowered against the producer's top-ranked record, and a
    narrower width is traced and held against it when a refusal or a width
    search binds it. Weak typing is only visible in that trace, so a solve whose
    budget admits the widest width publishes its consumer's row, and binding the
    narrowest width, where the fixture's scalar turns weak, raises.
    """
    result, frontiers = _observe(monkeypatch=monkeypatch, convention="width_dependent")
    frontier, triple, narrowest = _consumed_producer(frontiers=frontiers)

    aaae(
        np.asarray(result.values[0]["working_life"]),
        np.linspace(1.0, float(_N_WEALTH), _N_WEALTH)[:, None] + 1.0,
        decimal=DECIMAL_PRECISION,
    )
    assert {
        len(observed.bound_candidates(triple=triple))
        for observed in frontiers
        for triple in observed.order
    } == {1}
    with pytest.raises(ExecutionPlanningError, match="scalar"):
        frontier.candidate(triple=triple, position=narrowest)


@pytest.mark.parametrize("convention", ["weak", "strong"])
def test_a_uniformly_typed_published_scalar_binds_at_every_width(
    *, monkeypatch: pytest.MonkeyPatch, convention: str
) -> None:
    """The bind-time check admits a scalar published with one typing throughout."""
    _, frontiers = _observe(monkeypatch=monkeypatch, convention=convention)
    frontier, triple, narrowest = _consumed_producer(frontiers=frontiers)

    frontier, _ = frontier.candidate(triple=triple, position=narrowest)

    assert len(frontier.bound_candidates(triple=triple)) == narrowest + 1


@pytest.mark.parametrize("convention", ["weak", "strong"])
def test_a_uniformly_typed_published_scalar_solves_to_its_consumers_row(
    *, convention: str
) -> None:
    """Either convention, held at every width, publishes the consumer's own row."""
    result = _solve(convention=convention)

    aaae(
        np.asarray(result.values[0]["working_life"]),
        np.linspace(1.0, float(_N_WEALTH), _N_WEALTH)[:, None] + 1.0,
        decimal=DECIMAL_PRECISION,
    )
