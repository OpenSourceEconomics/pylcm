"""What a solve releases, and what it leaves alone.

`log_level="debug"` logs every release with the artifact key and the closing
dispatch; a solve at any other level publishes the same values. A release only
ever frees a buffer a compiled executable produced: an eager solve releases
nothing, and an array the model declares — a plain grid or an age-specialized
per-period axis — stays readable even when a solver hands it through as a
continuation leaf.
"""

import dataclasses
import logging
from collections.abc import Hashable
from typing import TypedDict, Unpack, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.execution.liveness import PlannedInputLiveness
from _lcm.execution.scheduler import (
    BeforeArrayDelete,
    BufferRegistry,
    ReleaseLedger,
    ReleaseOutcome,
    shard_identities,
)
from _lcm.execution.value_transfer import ValueArtifactAddress, ValueArtifactKind
from _lcm.grids.base import Grid
from _lcm.solution import backward_induction
from _lcm.solution.kernel_output import ConsumedKernelOutput
from _lcm.solution.solve_inputs import SolveInputMappings
from _lcm.solution.solver_diagnostics import SolverDiagnostics
from _lcm.typing import ValueTemplate
from lcm import (
    AgeGrid,
    AgeSpecializedGrid,
    ExecutionConfig,
    LinSpacedGrid,
    Model,
    categorical,
)
from lcm.consumption_savings_regime import (
    ConsumptionSavingsRegime,
    LiquidMargin,
    post_decision_lower_bound,
)
from lcm.regime import Regime
from lcm.solver_api import ArtifactKey, SolutionResult
from lcm.solvers import EGM
from lcm.typing import ContinuousAction, ContinuousState, FloatND, ScalarInt
from tests.execution._buffer_registry import declared_shards
from tests.regime_building.test_gated_edges_collective_solve import (
    EKLRegimeId,
    _make_full_topology_regimes,
    _with_full_topology_laws,
)
from tests.solution._callback_types import ConsumeOutputKwargs


class _ReleaseKwargs(TypedDict, total=False):
    """Keyword arguments of `release_closed_artifacts`."""

    ledger: ReleaseLedger
    registry: BufferRegistry
    artifacts: tuple[Hashable, ...]
    arrays_by_artifact: frozendict[Hashable, jax.Array]
    pending_outputs: tuple[jax.Array, ...]
    closing_dispatch: Hashable
    logger: logging.Logger
    before_delete: BeforeArrayDelete | None


def _params() -> dict[str, float]:
    """Discount factor and consent-threshold parameters of the mini-EKL model."""
    return {"discount_factor": 0.95}


class _Records(logging.Handler):
    """Collect the release records the solve emits, in emission order."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        if hasattr(record, "artifact_key"):
            self.records.append(record)


def _model() -> Model:
    return Model(
        regimes=_make_full_topology_regimes(),
        edges=_with_full_topology_laws(
            {
                "single_f": {"married": 0, "single_f_p1": 0},
                "single_m": {"married": 0, "single_m_p1": 0},
                "single_f_p1": {"single_f_terminal": 1},
                "single_m_p1": {"single_m_terminal": (0, 1, 2)},
                "married": {"married_terminal": 1},
            }
        ),
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=EKLRegimeId,
        initial_nodes={0: ("single_f", "single_m")},
    )


def _solve_with_release_log() -> tuple[Model, list[logging.LogRecord], SolutionResult]:
    model = _model()
    handler = _Records()
    logger = logging.getLogger("lcm")
    logger.addHandler(handler)
    try:
        solution = model.solve(params=_params(), log_level="debug")
    finally:
        logger.removeHandler(handler)
    return model, handler.records, solution


def test_a_gated_continuation_is_released_by_the_source_that_reads_it() -> None:
    """Every released Wbar names the source's own dispatch as the closer."""
    _, records, _ = _solve_with_release_log()
    released = [
        (r.artifact_key, r.closing_dispatch)  # ty: ignore[missing-attribute]
        for r in records
        if r.artifact_key.kind  # ty: ignore[missing-attribute]
        is ValueArtifactKind.GATED_CONTINUATION
    ]

    assert released
    assert all(
        dispatch == (artifact.period - 1, artifact.regime)
        for artifact, dispatch in released
    )


def test_closed_keys_are_released_in_the_order_their_commits_list_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A release walks the candidates as given, never sorted by their own text.

    The candidates are what `PlannedInputLiveness.with_committed` listed, commit
    after commit, each commit in its dispatch's declared access order. Here one
    dispatch closed regime `b`'s value before regime `a`'s: the release receives
    them in that order.
    """
    first, second = (
        ValueArtifactAddress(
            kind=ValueArtifactKind.REGIME_VALUE, period=1, regime=regime
        )
        for regime in ("b", "a")
    )
    dispatch = (0, "source")
    release_calls: list[tuple[Hashable, ...]] = []
    registry = BufferRegistry()

    def _a_buffer_for_the_inputs_only(
        *,
        inputs: SolveInputMappings[FloatND] | SolveInputMappings[ValueTemplate],
        artifact: ValueArtifactAddress,  # noqa: ARG001
    ) -> FloatND | None:
        return jnp.zeros(1) if inputs is rolling else None

    def _recording_release(**kwargs: Unpack[_ReleaseKwargs]) -> ReleaseOutcome:
        release_calls.append(kwargs["artifacts"])
        return ReleaseOutcome(records=(), registry=kwargs["registry"])

    rolling: SolveInputMappings[FloatND] = SolveInputMappings(
        next_regime_to_V_arr=frozendict(),
        next_regime_to_continuation=frozendict(),
        next_edge_to_V_arr=frozendict(),
    )
    monkeypatch.setattr(
        backward_induction, "locate_artifact", _a_buffer_for_the_inputs_only
    )
    monkeypatch.setattr(
        backward_induction, "release_closed_artifacts", _recording_release
    )

    backward_induction._release_closed_period_inputs(
        ledger=PlannedInputLiveness.declared(
            dispatch_accesses=frozendict({dispatch: (first, second)})
        ),
        registry=registry,
        candidates=((first, dispatch), (second, dispatch)),
        inputs=rolling,
        templates=SolveInputMappings(
            next_regime_to_V_arr=frozendict(),
            next_regime_to_continuation=frozendict(),
            next_edge_to_V_arr=frozendict(),
        ),
        pending_outputs=(),
        logger=logging.getLogger("lcm"),
        release_enabled=True,
    )

    assert release_calls == [(first, second)]


def test_no_regime_value_is_ever_released() -> None:
    """Retained values stay on device for the whole solve."""
    _, records, solution = _solve_with_release_log()

    assert not any(
        r.artifact_key.kind  # ty: ignore[missing-attribute]
        is ValueArtifactKind.REGIME_VALUE
        for r in records
    )
    assert not any(
        value.is_deleted()
        for period in solution.values.values()
        for value in period.values()
    )


def test_releasing_changes_no_published_value() -> None:
    """A solve with releases publishes the values a silent solve publishes."""
    model, _, debug = _solve_with_release_log()
    silent = model.solve(params=_params(), log_level="off")

    np.testing.assert_array_equal(
        np.asarray(debug.values[1]["married"]), np.asarray(silent.values[1]["married"])
    )


_PASS_THROUGH_WEALTH_GRID = LinSpacedGrid(start=1.0, stop=5.0, n_points=6)
_PASS_THROUGH_CONSUMPTION_GRID = LinSpacedGrid(start=0.1, stop=5.0, n_points=7)
_PASS_THROUGH_SAVINGS_GRID = LinSpacedGrid(start=0.0, stop=5.0, n_points=8)


@categorical(ordered=False)
class _PassThroughRegimeId:
    working: ScalarInt
    dead: ScalarInt


def _pass_through_utility(consumption: ContinuousAction) -> FloatND:
    """Log flow utility of consumption."""
    return jnp.log(consumption)


def _pass_through_terminal_utility(wealth: ContinuousState) -> FloatND:
    """The terminal period consumes the wealth on hand."""
    return jnp.log1p(wealth)


def _pass_through_savings(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    """Post-decision liquid balance."""
    return wealth - consumption


def _pass_through_next_wealth(savings: ContinuousState) -> ContinuousState:
    """Carry the liquid balance into the terminal period."""
    return savings


def _pass_through_margin() -> LiquidMargin:
    """The single liquid margin of the pass-through model."""
    return LiquidMargin(
        state="wealth",
        action="consumption",
        resources="wealth",
        post_decision_state="savings",
    )


def _pass_through_model(
    *,
    enable_jit: bool = False,
    wealth_grid: Grid | AgeSpecializedGrid = _PASS_THROUGH_WEALTH_GRID,
) -> Model:
    """A two-period EGM model whose terminal carry reuses the declared grid.

    The terminal regime carries no other state, so its endogenous grid is the
    wealth state's own axis, unbroadcast. Solving without compilation hands that
    very array to the working regime as a continuation leaf. `wealth_grid`
    varies the one declaration that decides which array the axis comes from —
    the model's materialized grid, or an `AgeSpecializedGrid`'s per-period node
    table.
    """
    margin = _pass_through_margin()
    working = ConsumptionSavingsRegime(
        states={"wealth": wealth_grid},
        actions={"consumption": _PASS_THROUGH_CONSUMPTION_GRID},
        state_transitions={"wealth": _pass_through_next_wealth},
        functions={
            "utility": _pass_through_utility,
            "savings": _pass_through_savings,
        },
        constraints={
            "borrowing_limit": post_decision_lower_bound(margin=margin, lower=0.0)
        },
        liquid=margin,
        solver=EGM(savings_grid=_PASS_THROUGH_SAVINGS_GRID),
    )
    dead = Regime(
        states={"wealth": wealth_grid},
        functions={"utility": _pass_through_terminal_utility},
    )
    return Model(
        regimes={"working": working, "dead": dead},
        edges={"working": {"dead": 0}},
        regime_id_class=_PassThroughRegimeId,
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        enable_jit=enable_jit,
        execution_config=ExecutionConfig(device_memory_bytes=None),
        initial_nodes={0: "working"},
    )


def _age_specialized_wealth_grid() -> AgeSpecializedGrid:
    """A wealth axis whose floor rises with age, at a fixed number of points."""
    return AgeSpecializedGrid(
        build=lambda age: LinSpacedGrid(start=1.0 + 0.5 * age, stop=5.0, n_points=6),
        signature=lambda age: age,
    )


def _pass_through_params() -> dict[str, dict[str, dict[str, float]]]:
    """Discount factor of the pass-through model."""
    return {"working": {"koopmans_aggregator": {"discount_factor": 0.95}}, "dead": {}}


def test_a_model_whose_grid_is_a_continuation_leaf_solves_twice_alike() -> None:
    """A grid a solve hands through as a continuation leaf stays readable."""
    model = _pass_through_model()
    params = _pass_through_params()

    first = model.solve(params=params, log_level="debug")
    second = model.solve(params=params, log_level="debug")

    np.testing.assert_array_equal(
        np.asarray(second.values[0]["working"]),
        np.asarray(first.values[0]["working"]),
    )


def test_a_compiled_model_handing_its_grid_through_still_releases_a_leaf() -> None:
    """Handing a declared grid through leaves the engine's own leaves releasable."""
    model = _pass_through_model(enable_jit=True)
    handler = _Records()
    logger = logging.getLogger("lcm")
    logger.addHandler(handler)
    try:
        model.solve(params=_pass_through_params(), log_level="debug")
    finally:
        logger.removeHandler(handler)

    assert any(
        record.artifact_key.kind  # ty: ignore[missing-attribute]
        is ValueArtifactKind.CONTINUATION_LEAF
        for record in handler.records
    )


def test_an_eager_solve_releases_nothing() -> None:
    """An eager dispatch's outputs may be its inputs, so none of them is freed."""
    model = _pass_through_model(enable_jit=False)
    handler = _Records()
    logger = logging.getLogger("lcm")
    logger.addHandler(handler)
    try:
        model.solve(params=_pass_through_params(), log_level="debug")
    finally:
        logger.removeHandler(handler)

    assert handler.records == []


def test_an_age_specialized_axis_survives_an_eager_solve() -> None:
    """A per-period state axis stays readable, and the solve repeats its values."""
    model = _pass_through_model(wealth_grid=_age_specialized_wealth_grid())
    params = _pass_through_params()

    first = model.solve(params=params, log_level="debug")
    second = model.solve(params=params, log_level="debug")

    np.testing.assert_array_equal(
        np.asarray(second.values[0]["working"]),
        np.asarray(first.values[0]["working"]),
    )


def test_an_age_specialized_axis_is_still_on_device_after_a_solve() -> None:
    """The per-period node table the solve read is not deleted by it."""
    model = _pass_through_model(wealth_grid=_age_specialized_wealth_grid())
    model.solve(params=_pass_through_params(), log_level="debug")

    axes = model._regimes["dead"].solution.period_state_axes
    nodes = [
        cast("jax.Array", axis)
        for period_axes in (axes or {}).values()
        for axis in period_axes.values()
    ]

    assert [axis.is_deleted() for axis in nodes] == [False]


_ALIASED_REPLAY_KEY = ArtifactKey(type_id="tests.release_log.aliased", schema_version=1)


def test_a_replay_payload_sharing_a_continuation_leaf_survives_the_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One array published on two channels outlives a release of either."""
    published: list[FloatND] = []
    consume = backward_induction.consume_kernel_output

    def _also_publish_on_replay(
        **kwargs: Unpack[ConsumeOutputKwargs],
    ) -> ConsumedKernelOutput:
        result = consume(**kwargs)
        if result.continuation is None:
            return result
        leaf = jax.tree.leaves(result.continuation)[0]
        published.append(leaf)
        return dataclasses.replace(
            result,
            replay_artifacts=frozendict({_ALIASED_REPLAY_KEY: leaf}),
        )

    monkeypatch.setattr(
        backward_induction, "consume_kernel_output", _also_publish_on_replay
    )
    _pass_through_model(enable_jit=True).solve(
        params=_pass_through_params(), log_level="debug"
    )

    assert [leaf.is_deleted() for leaf in published] == [False, False]


def _diagnostics_carrying(*, leaf: FloatND) -> SolverDiagnostics:
    """A diagnostic payload whose float fields all hold `leaf`."""
    flag = jnp.zeros((), dtype=jnp.bool_)
    count = jnp.asarray(0, dtype=jnp.int32)
    return SolverDiagnostics(
        max_outer_interpolation_error=leaf,
        max_outer_bracket_width=leaf,
        outer_nodes_used=count,
        outer_at_lower_bound=flag,
        outer_at_upper_bound=flag,
        keeper_adjuster_margin=leaf,
        best_second_best_margin=leaf,
        policy_fallback_mask=flag,
        unresolved_mask=flag,
        n_outer_all_invalid_cells=count,
    )


def test_a_retained_dissolution_flag_is_declared_on_its_own_buffer() -> None:
    """The per-regime flag mapping the result publishes protects its arrays."""
    registry = BufferRegistry()
    flag = jnp.zeros((3,), dtype=jnp.bool_)

    registry = registry.with_not_produced(tree=(frozendict({"couple": flag}),))

    assert registry.is_not_produced(array=flag)


def test_a_retained_diagnostic_payload_is_declared_on_its_own_buffers() -> None:
    """A retained diagnostic payload's arrays are declared through its fields."""
    registry = BufferRegistry()
    leaf = jnp.arange(3.0)
    payload = {"working": _diagnostics_carrying(leaf=leaf)}

    registry = registry.with_not_produced(
        tree=backward_induction._diagnostic_arrays(diagnostics=tuple(payload.values()))
    )

    assert registry.is_not_produced(array=leaf)


def test_a_diagnostic_payload_sharing_a_continuation_leaf_survives_the_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retained diagnostic's array outlives the release of the leaf it shares."""
    published: list[FloatND] = []
    consume = backward_induction.consume_kernel_output

    def _also_publish_as_diagnostics(
        **kwargs: Unpack[ConsumeOutputKwargs],
    ) -> ConsumedKernelOutput:
        result = consume(**kwargs)
        if result.continuation is None:
            return result
        leaf = jax.tree.leaves(result.continuation)[0]
        published.append(leaf)
        return dataclasses.replace(result, diagnostics=_diagnostics_carrying(leaf=leaf))

    monkeypatch.setattr(
        backward_induction, "consume_kernel_output", _also_publish_as_diagnostics
    )
    _pass_through_model(enable_jit=True).solve(
        params=_pass_through_params(), log_level="debug"
    )

    assert [leaf.is_deleted() for leaf in published] == [False, False]


def test_a_replay_payload_sharing_a_continuation_leaf_keeps_its_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The array a second channel published still reads what it published."""
    published: list[tuple[FloatND, np.ndarray]] = []
    consume = backward_induction.consume_kernel_output

    def _also_publish_on_replay(
        **kwargs: Unpack[ConsumeOutputKwargs],
    ) -> ConsumedKernelOutput:
        result = consume(**kwargs)
        if result.continuation is None:
            return result
        leaf = jax.tree.leaves(result.continuation)[0]
        published.append((leaf, np.asarray(leaf).copy()))
        return dataclasses.replace(
            result,
            replay_artifacts=frozendict({_ALIASED_REPLAY_KEY: leaf}),
        )

    monkeypatch.setattr(
        backward_induction, "consume_kernel_output", _also_publish_on_replay
    )
    _pass_through_model(enable_jit=True).solve(
        params=_pass_through_params(), log_level="debug"
    )

    np.testing.assert_array_equal(
        np.stack([np.asarray(leaf) for leaf, _ in published]),
        np.stack([snapshot for _, snapshot in published]),
    )


def _diagnostics_with_distinct_leaves() -> SolverDiagnostics:
    """A diagnostic payload whose every field holds a buffer of its own."""
    return SolverDiagnostics(
        max_outer_interpolation_error=jnp.arange(1.0),
        max_outer_bracket_width=jnp.arange(2.0),
        outer_nodes_used=jnp.arange(3, dtype=jnp.int32),
        outer_at_lower_bound=jnp.zeros((4,), dtype=jnp.bool_),
        outer_at_upper_bound=jnp.zeros((5,), dtype=jnp.bool_),
        keeper_adjuster_margin=jnp.arange(6.0),
        best_second_best_margin=jnp.arange(7.0),
        policy_fallback_mask=jnp.zeros((8,), dtype=jnp.bool_),
        unresolved_mask=jnp.zeros((9,), dtype=jnp.bool_),
        n_outer_all_invalid_cells=jnp.arange(10, dtype=jnp.int32),
        adjustment_probability=jnp.arange(11.0),
    )


def test_every_diagnostics_field_is_declared_before_a_release_or_donation() -> None:
    """No field of a retained diagnostic payload is left releasable."""
    registry = BufferRegistry()
    payload = _diagnostics_with_distinct_leaves()

    registry = registry.with_not_produced(
        tree=backward_induction._diagnostic_arrays(diagnostics=(payload,))
    )

    assert all(
        registry.is_not_produced(array=getattr(payload, field.name))
        for field in dataclasses.fields(payload)
    )


def test_both_diagnostic_routes_declare_the_same_buffers() -> None:
    """A payload's fields and a walk of the payload reach one set of buffers."""
    payload = _diagnostics_with_distinct_leaves()
    walked, enumerated = BufferRegistry(), BufferRegistry()

    walked = walked.with_not_produced(tree=(frozendict({"working": payload}),))
    enumerated = enumerated.with_not_produced(
        tree=backward_induction._diagnostic_arrays(diagnostics=(payload,))
    )

    every_field = frozenset(
        shard
        for field in dataclasses.fields(payload)
        for shard in shard_identities(array=getattr(payload, field.name))
    )
    assert (
        declared_shards(registry=walked)
        == declared_shards(registry=enumerated)
        == every_field
    )


def test_both_diagnostic_routes_leave_one_declaration_per_buffer() -> None:
    """Naming one payload through both routes declares each buffer exactly once."""
    registry = BufferRegistry()
    payload = _diagnostics_with_distinct_leaves()

    registry = registry.with_not_produced(
        tree=backward_induction._diagnostic_arrays(diagnostics=(payload,))
    )
    registry = registry.with_not_produced(tree=(frozendict({"working": payload}),))

    assert [len(declaring) for declaring in registry.unproduced_shards.values()] == [
        1
    ] * len(dataclasses.fields(payload))


def test_a_key_closed_again_keeps_its_first_closer() -> None:
    """Newly closed keys are appended in order; a listed key is not listed twice."""
    first, second = (
        ValueArtifactAddress(kind=ValueArtifactKind.REGIME_VALUE, period=1, regime=name)
        for name in ("alive", "retired")
    )
    earlier, later = (0, "alive"), (0, "retired")
    candidates = backward_induction._with_newly_closed(
        candidates=((first, earlier),),
        newly_closed=(first, second),
        dispatch=later,
    )
    assert candidates == ((first, earlier), (second, later))
