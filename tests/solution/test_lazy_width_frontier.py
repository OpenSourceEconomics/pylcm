"""A budgeted solve binds the width candidates admission actually asks for.

`plan_workspace` walks a core's ranked width frontier widest first and keeps the
first candidate admission admits, so every narrower candidate of a core whose
widest one fits is resolved, lowered and traced for nothing. The planner binds
candidate `k + 1` only once candidate `k` has been refused.

These witnesses hold the binding against the decision: the number of candidates
bound per core, and — against an arm that binds the whole frontier ahead of
admission, the way the planner used to — the selected widths, the solved values
and the refusal a core that fits at no width reports.
"""

import dataclasses
import math
from collections.abc import Callable, Hashable, Mapping
from typing import Literal, Unpack, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.execution.core_program import ReducedAxis, TiledOutputAxis
from _lcm.execution.workspace_planning import (
    CompilerMemoryReservation,
    workspace_width_candidates,
)
from _lcm.solution import backward_induction
from _lcm.typing import FootprintTree, PytreeValue
from lcm import ExecutionConfig, Model
from lcm.exceptions import ExecutionPlanningError
from lcm.execution import WidthSearch, WidthSearchPolicy
from lcm.solver_api import ValueStore
from lcm.typing import (
    FloatND,
    RegimeName,
    UserFacingRegimeParamsTemplate,
    UserParams,
)
from tests.execution.test_compiler_allocation_reservation import synthetic_memory
from tests.solution._callback_types import (
    AbstractArgumentsKwargs,
    CompileFunctionsKwargs,
    CoreCandidatesKwargs,
    LowerWaveKwargs,
    MeasureVariantKwargs,
    PlanningKwargs,
    PlanningResult,
    filled_toy_params,
)
from tests.solution._candidate_census import _ResidencyKwargs
from tests.solution.test_footprint_width_selection import (
    _ACTION_EXTENT,
    _FULL_WIDTH_PRODUCT,
    RegimeId,
    _build_model,
    _fake_peak,
    _fixed_fixture_bytes,
    _value_bytes,
)


@dataclasses.dataclass(kw_only=True)
class _SolveObservation:
    """What one budgeted solve bound, selected and produced."""

    bound_per_triple: dict[tuple[str, int, str], int]
    frontier_lengths: Mapping[tuple[str, int, str], int]
    resolutions: int
    argument_keys: int
    selected_widths: dict[tuple[str, int], frozendict[str, int]]
    axes_by_triple: dict[
        tuple[str, int, str], tuple[ReducedAxis | TiledOutputAxis, ...]
    ]
    values: ValueStore | Mapping[int, Mapping[RegimeName, FloatND]]


# keyword-only-exempt: library-callback=Python.descriptor_binding
def _bind_whole_frontier(
    frontier: backward_induction._LazyCandidateFrontier,
    /,
    *,
    triple: backward_induction._CoreTriple,
    position: int,
) -> tuple[
    backward_induction._LazyCandidateFrontier, backward_induction._CoreCandidate
]:
    """Bind every candidate of a core before admission sees the first one.

    The replacement candidate method receives its frontier instance positionally.
    """
    while (
        len(frontier.bound_candidates(triple=triple))
        < frontier.frontier_lengths[triple]
    ):
        frontier = frontier._with_next_bound(triple=triple)
    return frontier, frontier.bound_candidates(triple=triple)[position]


def _observe_solve(
    *,
    monkeypatch: pytest.MonkeyPatch,
    budget_bytes: int,
    bind_whole_frontier: bool = False,
) -> _SolveObservation:
    """Solve the footprint fixture under a budget and report what it bound."""
    frontiers: list[backward_induction._LazyCandidateFrontier] = []
    compiled: list[backward_induction._CompiledPrograms] = []
    resolutions = 0
    argument_keys = 0
    original_planning = backward_induction._resolve_output_layouts_and_lowering_keys
    original_candidates = backward_induction.resolve_core_program_candidates
    original_argument_key = backward_induction._abstract_arguments_key
    original_compile = backward_induction._compile_all_functions
    bind = (
        _bind_whole_frontier
        if bind_whole_frontier
        else backward_induction._LazyCandidateFrontier.candidate
    )
    # The frontier is a value the waves rebind: the last one a binding returned
    # holds every candidate the solve bound.
    bound_frontiers: list[backward_induction._LazyCandidateFrontier] = []

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def recording_candidate(
        frontier: backward_induction._LazyCandidateFrontier,
        /,
        *,
        triple: backward_induction._CoreTriple,
        position: int,
    ) -> tuple[
        backward_induction._LazyCandidateFrontier, backward_induction._CoreCandidate
    ]:
        bound, candidate = bind(frontier, triple=triple, position=position)
        bound_frontiers.append(bound)
        return bound, candidate

    def capture_compiled(
        **kwargs: Unpack[CompileFunctionsKwargs],
    ) -> backward_induction._CompiledPrograms:
        result = original_compile(**kwargs)
        compiled.append(result)
        return result

    def observe_planning(**kwargs: Unpack[PlanningKwargs]) -> PlanningResult:
        result = original_planning(**kwargs)
        frontiers.append(result[7])
        return result

    def count_candidates(
        **kwargs: Unpack[CoreCandidatesKwargs],
    ) -> tuple[backward_induction.ResolvedCoreProgram, ...]:
        nonlocal resolutions
        resolutions += len(kwargs["tile_widths"])
        return original_candidates(**kwargs)

    def count_argument_keys(**kwargs: Unpack[AbstractArgumentsKwargs]) -> Hashable:
        nonlocal argument_keys
        argument_keys += 1
        return original_argument_key(**kwargs)

    monkeypatch.setattr(backward_induction, "compiler_memory_reservation", _fake_peak)
    monkeypatch.setattr(
        backward_induction,
        "_resolve_output_layouts_and_lowering_keys",
        observe_planning,
    )
    monkeypatch.setattr(
        backward_induction, "resolve_core_program_candidates", count_candidates
    )
    monkeypatch.setattr(
        backward_induction, "_abstract_arguments_key", count_argument_keys
    )
    monkeypatch.setattr(backward_induction, "_compile_all_functions", capture_compiled)
    monkeypatch.setattr(
        backward_induction._LazyCandidateFrontier, "candidate", recording_candidate
    )

    model = _build_model(
        execution_config=ExecutionConfig(device_memory_bytes=budget_bytes)
    )
    template = cast(
        "dict[str, UserFacingRegimeParamsTemplate]", model.get_params_template()
    )
    params = {
        **template,
        "acting": {
            **template["acting"],
            "koopmans_aggregator": {
                **template["acting"]["koopmans_aggregator"],
                "discount_factor": 0.5,
            },
        },
    }
    assert filled_toy_params(params)
    # Runtime checks off: their off-grid count producers are host operations whose
    # argument descriptions would be counted beside the solve cores observed here.
    solution = model.solve(params=params, log_level="off", runtime_checks=False)
    (frontier,) = frontiers
    (programs,) = compiled
    final = bound_frontiers[-1]
    return _SolveObservation(
        bound_per_triple={
            triple: len(final.bound_candidates(triple=triple))
            for triple in frontier.order
        },
        frontier_lengths=frontier.frontier_lengths,
        resolutions=resolutions,
        argument_keys=argument_keys,
        selected_widths={
            cell: cores["main"].tile_widths
            for cell, cores in programs.executables.items()
        },
        axes_by_triple={
            triple: frontier.bound(
                frontier.bound_candidates(triple=triple)[0]
            ).resolved.requirements.axes
            for triple in frontier.order
        },
        values=solution.values,
    )


_GENEROUS_BUDGET = _fixed_fixture_bytes() + (_FULL_WIDTH_PRODUCT + 3) * _value_bytes()
_NARROWING_BUDGET = _fixed_fixture_bytes() + _ACTION_EXTENT * _value_bytes()


def test_a_core_admitted_at_its_widest_binds_that_candidate_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The frontier below an admitted widest candidate is never bound."""
    observed = _observe_solve(monkeypatch=monkeypatch, budget_bytes=_GENEROUS_BUDGET)

    assert (
        set(observed.bound_per_triple.values()),
        observed.resolutions,
        max(observed.frontier_lengths.values()),
    ) == ({1}, len(observed.bound_per_triple), max(observed.frontier_lengths.values()))
    assert max(observed.frontier_lengths.values()) > 1


def test_a_refused_candidate_binds_exactly_one_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A core binds as many candidates as admission refused, plus the winner."""
    observed = _observe_solve(monkeypatch=monkeypatch, budget_bytes=_NARROWING_BUDGET)

    assert observed.resolutions == sum(observed.bound_per_triple.values())
    assert any(bound > 1 for bound in observed.bound_per_triple.values())
    assert all(
        bound <= observed.frontier_lengths[triple]
        for triple, bound in observed.bound_per_triple.items()
    )


def test_the_bound_candidate_count_is_the_selected_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A core stops at the rank it was admitted at, and binds nothing beyond it."""
    observed = _observe_solve(monkeypatch=monkeypatch, budget_bytes=_NARROWING_BUDGET)

    for (regime_name, period), widths in observed.selected_widths.items():
        triple = (regime_name, period, "main")
        if triple not in observed.bound_per_triple:
            continue
        frontier = workspace_width_candidates(
            axes=observed.axes_by_triple[triple],
            budget_bytes=_NARROWING_BUDGET,
        )
        rank = frontier.index(widths)
        assert observed.bound_per_triple[triple] == rank + 1


def test_lazy_binding_selects_what_whole_frontier_binding_selects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Binding on refusal moves neither the selected widths nor the values."""
    lazy = _observe_solve(monkeypatch=monkeypatch, budget_bytes=_NARROWING_BUDGET)
    eager = _observe_solve(
        monkeypatch=monkeypatch,
        budget_bytes=_NARROWING_BUDGET,
        bind_whole_frontier=True,
    )

    lazy_leaves = jax.tree.leaves(lazy.values)
    eager_leaves = jax.tree.leaves(eager.values)

    assert lazy.selected_widths == eager.selected_widths
    assert len(lazy_leaves) == len(eager_leaves)
    assert all(
        bool(jnp.array_equal(got, expected))
        for got, expected in zip(lazy_leaves, eager_leaves, strict=True)
    )
    assert lazy.resolutions < eager.resolutions


def test_one_argument_description_per_core_survives_the_refusals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A candidate bound after a refusal reuses its core's argument description."""
    observed = _observe_solve(monkeypatch=monkeypatch, budget_bytes=_NARROWING_BUDGET)

    assert observed.resolutions > len(observed.bound_per_triple)
    assert observed.argument_keys == len(observed.bound_per_triple)


def _refuse(*, monkeypatch: pytest.MonkeyPatch, bind_whole_frontier: bool) -> str:
    """Solve at a budget no width serves and return the refusal's message."""
    with pytest.raises(ExecutionPlanningError) as refusal:
        _observe_solve(
            monkeypatch=monkeypatch,
            budget_bytes=_fixed_fixture_bytes() + _value_bytes() // 2,
            bind_whole_frontier=bind_whole_frontier,
        )
    return str(refusal.value)


def test_a_core_that_fits_at_no_width_reports_the_same_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Total refusal still walks the whole frontier, so its diagnosis is unchanged."""
    lazy = _refuse(monkeypatch=monkeypatch, bind_whole_frontier=False)
    eager = _refuse(monkeypatch=monkeypatch, bind_whole_frontier=True)

    assert lazy == eager
    assert "budget" in lazy


def test_the_width_product_of_the_selection_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The generous budget still spends itself on the full extent."""
    observed = _observe_solve(monkeypatch=monkeypatch, budget_bytes=_GENEROUS_BUDGET)

    assert (
        math.prod(observed.selected_widths[("acting", 2)].values())
        == _FULL_WIDTH_PRODUCT
    )


@dataclasses.dataclass(kw_only=True)
class _PlanningCounts:
    """What the solves of one model evaluated, compiled and selected, per call."""

    evaluations: list[backward_induction._CoreTriple]
    """The core of every admission measurement since the counts were read last."""
    lowerings: list[Hashable]
    """Every key newly lowered since the counts were read last."""
    callable_keys: list[Hashable]
    """Every callable described for the shared-key check since the last read."""
    widths: list[Mapping[backward_induction._CoreTriple, frozendict[str, int]]]
    """The selected widths of each solve, in call order."""

    def take(self) -> tuple[int, int]:
        """Return the evaluations and lowerings counted so far and start anew."""
        counts = len(self.evaluations), len(self.lowerings)
        self.evaluations.clear()
        self.lowerings.clear()
        self.callable_keys.clear()
        return counts


# A peak this large per streamed cell leaves room for the simulation's own programs.
_PEAK_PER_CELL = 2**20
_WARM_BUDGET = _FULL_WIDTH_PRODUCT * _PEAK_PER_CELL - 1


def _large_peak(
    *, compiled: jax.stages.Compiled, widths: Mapping[str, int]
) -> CompilerMemoryReservation:
    """Report a peak whose full extent exceeds the budget in every acting period."""
    del compiled
    return synthetic_memory(_PEAK_PER_CELL * math.prod(widths.values()))


@pytest.fixture
def planning_counts(monkeypatch: pytest.MonkeyPatch) -> _PlanningCounts:
    """Count the planning work of every solve in the test, under a fake peak."""
    counts = _PlanningCounts(evaluations=[], lowerings=[], callable_keys=[], widths=[])
    measure = backward_induction._measure_variant
    lower = backward_induction._lower_and_compile_wave
    describe = backward_induction._func_dedup_key
    compile_all = backward_induction._compile_all_functions

    def count_measurement(**kwargs: Unpack[MeasureVariantKwargs]) -> int:
        counts.evaluations.append(kwargs["triple"])
        return measure(**kwargs)

    def count_lowerings(
        **kwargs: Unpack[LowerWaveKwargs],
    ) -> frozendict[Hashable, BaseException]:
        counts.lowerings.extend(key for key, _ in kwargs["new_lowerings"])
        return lower(**kwargs)

    def count_callables(*, func: Callable[..., PytreeValue]) -> Hashable:
        key = describe(func=func)
        counts.callable_keys.append(key)
        return key

    def capture_widths(
        **kwargs: Unpack[CompileFunctionsKwargs],
    ) -> backward_induction._CompiledPrograms:
        result = compile_all(**kwargs)
        counts.widths.append(
            {
                (*cell, name): core.tile_widths
                for cell, cores in result.executables.items()
                for name, core in cores.items()
            }
        )
        return result

    monkeypatch.setattr(backward_induction, "compiler_memory_reservation", _large_peak)
    monkeypatch.setattr(backward_induction, "_measure_variant", count_measurement)
    monkeypatch.setattr(backward_induction, "_lower_and_compile_wave", count_lowerings)
    monkeypatch.setattr(backward_induction, "_func_dedup_key", count_callables)
    monkeypatch.setattr(backward_induction, "_compile_all_functions", capture_widths)
    return counts


def _budgeted_model(*, kind: WidthSearch = WidthSearch.EXHAUSTIVE) -> Model:
    """Build the fixture under a budget no acting period's full extent fits."""
    return _build_model(
        execution_config=ExecutionConfig(
            device_memory_bytes=_WARM_BUDGET,
            width_search=WidthSearchPolicy(kind=kind, seed="widest"),
        )
    )


def _call(*, model: Model, entry: Literal["solve", "simulate"]) -> list[np.ndarray]:
    """Run one public call and return the numbers it published."""
    params: UserParams = {"acting": {"koopmans_aggregator": {"discount_factor": 0.5}}}
    if entry == "solve":
        # Runtime checks off: their count producers are planned as cores of their own.
        values = model.solve(params=params, log_level="off", runtime_checks=False)
        return [np.asarray(leaf) for leaf in jax.tree.leaves(values.values)]
    frame = model.simulate(
        params=params,
        initial_conditions={
            "wealth": jnp.linspace(1.0, 2.0, 5),
            "age": jnp.zeros(5),
            "regime_id": jnp.full(5, RegimeId.acting),
        },
        seed=0,
        log_level="off",
        runtime_checks=False,
    ).to_dataframe()
    return [frame[column].to_numpy() for column in ("wealth", "consumption", "value")]


_ENTRIES = pytest.mark.parametrize("entry", ["solve", "simulate"])
_SEARCHES = pytest.mark.parametrize("kind", list(WidthSearch))


@_ENTRIES
@_SEARCHES
def test_a_repeated_call_evaluates_each_core_once(
    *,
    planning_counts: _PlanningCounts,
    entry: Literal["solve", "simulate"],
    kind: WidthSearch,
) -> None:
    """The second call evaluates the width each core kept, and lowers nothing."""
    model = _budgeted_model(kind=kind)
    _call(model=model, entry=entry)
    cold, _ = planning_counts.take()
    _call(model=model, entry=entry)
    n_cores = len(planning_counts.widths[0])

    assert cold > n_cores
    assert planning_counts.take() == (n_cores, 0)


@_ENTRIES
@_SEARCHES
def test_a_repeated_call_keeps_the_first_calls_widths(
    *,
    planning_counts: _PlanningCounts,
    entry: Literal["solve", "simulate"],
    kind: WidthSearch,
) -> None:
    """A call that repeats a plan's inputs runs every core at the same width."""
    model = _budgeted_model(kind=kind)
    _call(model=model, entry=entry)
    _call(model=model, entry=entry)
    first, second = planning_counts.widths

    assert second == first


@_ENTRIES
def test_a_repeated_call_publishes_the_first_calls_numbers(
    *, planning_counts: _PlanningCounts, entry: Literal["solve", "simulate"]
) -> None:
    """A repeated call returns the first call's numbers bit for bit."""
    del planning_counts
    model = _budgeted_model()
    first = _call(model=model, entry=entry)
    second = _call(model=model, entry=entry)

    for got, expected in zip(second, first, strict=True):
        np.testing.assert_array_equal(got, expected)


def test_a_changed_budget_is_searched_again(
    *, planning_counts: _PlanningCounts
) -> None:
    """A smaller budget selects what a fresh model selects under it."""
    smaller = _WARM_BUDGET // 2
    warm, fresh = _budgeted_model(), _budgeted_model()
    _call(model=warm, entry="solve")
    for model in (warm, fresh):
        model._execution = dataclasses.replace(
            model._execution, device_memory_bytes=smaller
        )
        _call(model=model, entry="solve")
    original, searched, expected = planning_counts.widths

    assert searched == expected
    assert searched != original


def test_changed_resident_bytes_are_searched_again(
    *, planning_counts: _PlanningCounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    """More bytes kept on the device select what a fresh model selects beside them."""
    warm, fresh = _budgeted_model(), _budgeted_model()
    _call(model=warm, entry="solve")
    measure = backward_induction.concrete_device_bytes

    def measure_more(*, tree: FootprintTree) -> frozendict[int, int]:
        return frozendict(
            {
                device: size + _WARM_BUDGET // 2
                for device, size in measure(tree=tree).items()
            }
        )

    monkeypatch.setattr(backward_induction, "concrete_device_bytes", measure_more)
    for model in (warm, fresh):
        _call(model=model, entry="solve")
    original, searched, expected = planning_counts.widths

    assert searched == expected
    assert searched != original


def test_a_repeated_call_admits_the_kept_widths_against_the_budget(
    *, planning_counts: _PlanningCounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kept width whose bytes exceed the budget is refused, never dispatched."""
    del planning_counts
    model = _budgeted_model()
    _call(model=model, entry="solve")

    def fill_the_budget(**kwargs: Unpack[_ResidencyKwargs]) -> int:
        del kwargs
        return _WARM_BUDGET

    monkeypatch.setattr(
        backward_induction, "_candidate_resident_bytes", fill_the_budget
    )
    with pytest.raises(ExecutionPlanningError, match="kept from an earlier plan"):
        _call(model=model, entry="solve")


def test_a_refused_candidate_is_checked_without_revisiting_the_others(
    *, planning_counts: _PlanningCounts
) -> None:
    """Every bound candidate's callable is described once, however many are refused."""
    _call(model=_budgeted_model(), entry="solve")

    assert len(planning_counts.callable_keys) == len(planning_counts.evaluations)
