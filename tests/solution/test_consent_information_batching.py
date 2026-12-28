"""Consent pricing evaluates observed couple rows once and runs its cells in lanes.

A formation composition action that observes every couple shock fixes the couple
target's rows to one physical point, so one representative row prices all of them. The
cells of a query chunk and the rows of an information support run as batched lanes; a
lane whose guard is false reads stand-in inputs and its answer is discarded.
"""

import re
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm import policy_queries, query_information
from _lcm.typing import PytreeValue
from lcm import (
    CollectiveUtility,
    CompositionAction,
    Consent,
    Counterparty,
    Destination,
    DiscreteGrid,
    ExecutionConfig,
    InitialNodes,
    Model,
    PCOnActions,
    Periods,
    Regime,
    categorical,
)
from lcm._solver_api.shared_cache import SharedCache
from lcm.shocks import Discrete, GaussHermite, Law, Normal, Product, ShockGroup
from lcm.solver_api import KernelOutput
from lcm.typing import (
    BoolND,
    DiscreteAction,
    DiscreteState,
    FloatND,
    IntND,
    ScalarInt,
)
from tests.conftest import assert_agrees_to_ulp

# Cells per query chunk; the source regime has two chunks of four cells.
_WIDTH = 4


@categorical(ordered=False)
class _Regimes:
    single_f: ScalarInt
    single_m: ScalarInt
    couple: ScalarInt
    single_f_terminal: ScalarInt
    single_m_terminal: ScalarInt
    couple_terminal: ScalarInt


def _single_f(
    *, experience: DiscreteState, work: DiscreteAction, wage_f: FloatND
) -> FloatND:
    return 1 + work * (2 + 0.2 * experience + wage_f) + 2.45 * (1 - work)


def _single_m(
    *, experience: DiscreteState, work: DiscreteAction, wage_m: FloatND
) -> FloatND:
    return 1 + work * (3 + 0.2 * experience + wage_m) + 2.45 * (1 - work)


def _consumption(
    *,
    experience_f: DiscreteState,
    experience_m: DiscreteState,
    work_f: DiscreteAction,
    work_m: DiscreteAction,
    wage_f: FloatND,
    wage_m: FloatND,
    match: FloatND,
) -> FloatND:
    return (
        1
        + work_f * (2 + 0.2 * experience_f + wage_f)
        + work_m * (3 + 0.2 * experience_m + wage_m)
        + match
    )


def _couple_f(*, consumption: FloatND, work_f: DiscreteAction) -> FloatND:
    return consumption / 2 + 2.45 * (1 - work_f) + 1


def _poisoned_couple_f(
    *, consumption: FloatND, work_f: DiscreteAction, experience_f: DiscreteState
) -> FloatND:
    """Finite on the couple grid, -inf at the unavailable sentinel -1."""
    return _couple_f(consumption=consumption, work_f=work_f) + 0.1 * jnp.log1p(
        experience_f.astype(consumption.dtype)
    )


def _divergent_couple_f(
    *, consumption: FloatND, work_f: DiscreteAction, experience_f: DiscreteState
) -> FloatND:
    """Counts up to experience; at the unavailable sentinel -1 it never stops."""
    target = experience_f.astype(consumption.dtype)

    def short(count: FloatND) -> BoolND:
        return count != target

    def step(count: FloatND) -> FloatND:
        return count + 1

    steps = jax.lax.while_loop(short, step, jnp.zeros_like(target))
    return _couple_f(consumption=consumption, work_f=work_f) + 0 * steps


def _couple_m(*, consumption: FloatND, work_m: DiscreteAction) -> FloatND:
    return consumption / 2 + 2.5 * (1 - work_m) + 1


def _experience(experience: DiscreteState) -> IntND:
    return experience


def _sentinel_experience(experience: DiscreteState) -> IntND:
    """The couple state only where the formation composition action is available."""
    return jnp.where(experience > 0, experience, -1)


def _experienced(experience: DiscreteState) -> BoolND:
    return experience > 0


def _next_experience(*, experience: DiscreteState, work: DiscreteAction) -> IntND:
    return jnp.minimum(experience + work, 5)


def _next_f(*, experience_f: DiscreteState, work_f: DiscreteAction) -> IntND:
    return jnp.minimum(experience_f + work_f, 5)


def _next_m(*, experience_m: DiscreteState, work_m: DiscreteAction) -> IntND:
    return jnp.minimum(experience_m + work_m, 5)


def _match_sigma(experience_f: DiscreteState) -> FloatND:
    return 0.3 + 0.01 * experience_f


def _group(*, name: str, n: int, law: Law) -> ShockGroup:
    if isinstance(law, Discrete):
        return ShockGroup(shocks={name: law})
    return ShockGroup(shocks={name: law}, nodes=Product(**{name: GaussHermite(n=n)}))


def _model(
    *,
    n_match: int = 2,
    match_law: Law | None = None,
    marry_available: Callable[..., BoolND] | None = None,
    couple_projection: Callable[..., IntND] = _experience,
    couple_f: Callable[..., FloatND] = _couple_f,
    width: int = _WIDTH,
    dissolution: bool = False,
) -> Model:
    """Singles may marry by consent, observing every shock of the couple.

    With `dissolution`, the couple may dissolve into lone singles: its dissolution
    queries then sit below the formation's pinned couple rows, each with its own
    wage rows.
    """
    experience = DiscreteGrid(values=jnp.arange(6))
    work = DiscreteGrid(values=jnp.arange(2))
    singles = {
        f"single_{member}": Regime(
            states={"experience": experience},
            actions={"work": work},
            functions={"utility": _single_f if member == "f" else _single_m},
            shocks=("wage_f",) if member == "f" else ("wage_m",),
            state_transitions={"experience": _next_experience},
            composition_action=CompositionAction(
                destinations={
                    "self": Destination(
                        regime="couple",
                        role=member,
                        projection={
                            "experience_f": couple_projection
                            if member == "f"
                            else _experience,
                            "experience_m": _experience,
                        },
                    )
                },
                rule=Consent(
                    counterparty=Counterparty(
                        regime="single_m" if member == "f" else "single_f",
                        role="m" if member == "f" else "f",
                        projection={"experience": _experience},
                    )
                ),
                available=marry_available if member == "f" else None,
                observes=("wage_f", "wage_m", "match"),
            ),
        )
        for member in ("f", "m")
    }
    regimes = {
        **singles,
        "couple": Regime(
            states={"experience_m": experience, "experience_f": experience},
            actions={"work_m": work, "work_f": work},
            functions={
                "utility": CollectiveUtility(
                    utilities={"m": _couple_m, "f": couple_f}, tie_order=("f", "m")
                ),
                "consumption": _consumption,
            },
            state_transitions={
                "experience_m": _next_m,
                "experience_f": _next_f,
            },
            shocks=("wage_f", "wage_m", "match"),
            composition_action=_dissolve() if dissolution else None,
        ),
        **(_alone(experience=experience, work=work) if dissolution else {}),
    }
    for name, regime in tuple(regimes.items()):
        regimes[f"{name}_terminal"] = replace(
            regime,
            state_transitions={},
            composition_action=replace(
                regime.composition_action,
                destinations={
                    member: replace(target, regime=f"{target.regime}_terminal")
                    for member, target in regime.composition_action.destinations.items()
                },
                rule=replace(
                    regime.composition_action.rule,
                    counterparty=replace(
                        regime.composition_action.rule.counterparty,
                        regime=f"{regime.composition_action.rule.counterparty.regime}_terminal",
                    ),
                ),
            )
            if regime.composition_action is not None
            and isinstance(regime.composition_action.rule, Consent)
            else None,
        )
    law = Normal(mu=0.0, sigma=0.3) if match_law is None else match_law
    return Model(
        regimes=regimes,
        shocks={
            "wage_f": _group(name="wage_f", n=2, law=Normal(mu=0.0, sigma=0.5)),
            "wage_m": _group(name="wage_m", n=2, law=Normal(mu=0.0, sigma=0.4)),
            "match": _group(name="match", n=n_match, law=law),
        },
        n_periods=2,
        regime_id_class=_DissolvingRegimes if dissolution else _Regimes,
        initial_nodes=InitialNodes(by_period={0: ("couple", "single_f", "single_m")}),
        edges={
            name: {f"{name}_terminal": Periods(values=(0,))}
            for name in ("couple", "single_f", "single_m")
            + (("alone_f", "alone_m") if dissolution else ())
        },
        execution_config=ExecutionConfig(
            device_memory_bytes=None, axis_widths={"query_cell": width}
        ),
    )


@categorical(ordered=False)
class _DissolvingRegimes:
    single_f: ScalarInt
    single_m: ScalarInt
    couple: ScalarInt
    alone_f: ScalarInt
    alone_m: ScalarInt
    single_f_terminal: ScalarInt
    single_m_terminal: ScalarInt
    couple_terminal: ScalarInt
    alone_f_terminal: ScalarInt
    alone_m_terminal: ScalarInt


def _experience_f(experience_f: DiscreteState) -> IntND:
    return experience_f


def _experience_m(experience_m: DiscreteState) -> IntND:
    return experience_m


def _dissolve() -> CompositionAction:
    return CompositionAction(
        destinations={
            member: Destination(
                regime=f"alone_{member}",
                projection={
                    "experience": _experience_f if member == "f" else _experience_m
                },
            )
            for member in ("f", "m")
        },
        rule=PCOnActions(tie="leave"),
    )


def _alone(*, experience: DiscreteGrid, work: DiscreteGrid) -> dict[str, Regime]:
    """Singles without a formation composition action, so dissolving cannot re-marry."""
    return {
        f"alone_{member}": Regime(
            states={"experience": experience},
            actions={"work": work},
            functions={"utility": _single_f if member == "f" else _single_m},
            shocks=(f"wage_{member}",),
            state_transitions={"experience": _next_experience},
        )
        for member in ("f", "m")
    }


def _chunk_loop_trips(*, model: Model, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Known trip counts of every while loop in single_f's compiled chunk program."""
    texts = {}
    original = policy_queries._PolicyQueryKernel.__call__

    def capture(
        self: policy_queries._PolicyQueryKernel, **kwargs: PytreeValue
    ) -> KernelOutput:
        cores = cast(
            "Mapping[str, Callable[..., PytreeValue]]", kwargs["compiled_cores"]
        )
        compiled = cores["_chunks"].compiled  # ty: ignore[missing-attribute]
        texts[(self.root_context.regime_name, self.period)] = compiled.as_text()
        return original(self, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(policy_queries._PolicyQueryKernel, "__call__", capture)
    model.solve(params={"discount_factor": 0.9}, log_level="off")
    return sorted(
        (int(trip.group(1)) if trip else -1)
        for line in texts[("single_f", 0)].splitlines()
        if " while(" in line
        for trip in (re.search(r'known_trip_count":\{"n":"(\d+)"', line),)
    )


def test_couple_loop_does_not_grow_with_observed_couple_shocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every observed couple row is one point: no loop scales with the match grid."""
    small = _chunk_loop_trips(model=_model(n_match=2), monkeypatch=monkeypatch)
    large = _chunk_loop_trips(model=_model(n_match=4), monkeypatch=monkeypatch)
    assert small == large


def test_cells_of_a_chunk_run_as_one_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two chunks run in sequence; no loop walks the four cells of a chunk."""
    trips = _chunk_loop_trips(model=_model(), monkeypatch=monkeypatch)
    assert _WIDTH not in trips
    assert 2 in trips


def test_a_default_chunk_steps_through_sixteen_thousand_support_rows() -> None:
    """A 64-cell chunk evaluates 16384 rows per step, 1048576 lanes.

    Steps are launch-bound, so a wide step runs fewer launches for the same lanes.
    Admission halves a chunk whose step outgrows the memory budget.
    """
    assert policy_queries._row_batch(chunk_size=64) == 16384
    assert policy_queries._row_batch(chunk_size=32768) == policy_queries._ROW_BATCH


def test_halving_the_chunk_doubles_the_support_rows_per_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step keeps its chunk-times-row lane count, so the row loop halves too."""
    monkeypatch.setattr(policy_queries, "_ROW_BATCH", 1)
    monkeypatch.setattr(policy_queries, "_STEP_LANES", _WIDTH)
    wide = _chunk_loop_trips(model=_model(width=_WIDTH), monkeypatch=monkeypatch)
    narrow = _chunk_loop_trips(model=_model(width=_WIDTH // 2), monkeypatch=monkeypatch)
    assert max(wide) > _WIDTH
    assert max(narrow) == max(wide) // 2


def _narrowed_step(
    *, halvings: int, monkeypatch: pytest.MonkeyPatch
) -> tuple[tuple[int, int, int], dict[str, np.ndarray]]:
    """Solve with every composition action kernel narrowed `halvings` times.

    Returns single_f's period-0 chunk, support rows per step and compiled step
    workspace in bytes, and every value.
    """
    sharing = policy_queries._PolicyQueryKernel.sharing
    call = policy_queries._PolicyQueryKernel.__call__
    steps = {}

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def narrowed(
        self: policy_queries._PolicyQueryKernel,
        *,
        functions: SharedCache[tuple[str, int, int, int], Callable[..., PytreeValue]],
    ) -> policy_queries._PolicyQueryKernel:
        kernel = self
        for _ in range(halvings):
            kernel = kernel.narrow_workspace()
            assert isinstance(kernel, policy_queries._PolicyQueryKernel)
        return sharing(kernel, functions=functions)

    def capture(
        self: policy_queries._PolicyQueryKernel, **kwargs: PytreeValue
    ) -> KernelOutput:
        cores = cast(
            "Mapping[str, Callable[..., PytreeValue]]", kwargs["compiled_cores"]
        )
        compiled = cores["_chunks"].compiled  # ty: ignore[missing-attribute]
        chunks = cast("policy_queries._QueryChunks", self.programs["_chunks"].function)
        steps[(self.root_context.regime_name, self.period)] = (
            self.chunk_size,
            max(core.row_batch for core in chunks.cores.values()),
            compiled.memory_analysis().temp_size_in_bytes,
        )
        return call(self, **kwargs)  # ty: ignore[invalid-argument-type]

    with monkeypatch.context() as patch:
        patch.setattr(policy_queries._PolicyQueryKernel, "sharing", narrowed)
        patch.setattr(policy_queries._PolicyQueryKernel, "__call__", capture)
        values = _values(_model(n_match=256))
    return steps[("single_f", 0)], values


def test_narrowing_halves_the_step_and_its_workspace_keeping_the_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each narrowing halves the lanes a step evaluates, first through the chunk and
    then, at one source cell, through the support rows.

    The compiled step workspace falls with the halved chunk and with every halving
    of the rows, and ends below half the planned one. Partitioning the same lanes
    differently moves values by a few ULP at most.
    """
    monkeypatch.setattr(policy_queries, "_ROW_BATCH", 16)
    monkeypatch.setattr(policy_queries, "_STEP_LANES", 1024)
    planned, expected = _narrowed_step(halvings=0, monkeypatch=monkeypatch)
    steps = {0: planned}
    for halvings in (1, 2, 3, 5):
        steps[halvings], values = _narrowed_step(
            halvings=halvings, monkeypatch=monkeypatch
        )
        _assert_same_values(got=values, expected=expected)
    assert {halvings: step[:2] for halvings, step in steps.items()} == {
        0: (4, 256),
        1: (2, 256),
        2: (1, 256),
        3: (1, 128),
        5: (1, 32),
    }
    workspace = {halvings: step[2] for halvings, step in steps.items()}
    assert workspace[1] < workspace[0]
    assert workspace[5] < workspace[3] < workspace[2]
    assert workspace[5] < workspace[0] / 2


def _scalar_lanes(
    *,
    function: Callable[[PytreeValue], PytreeValue],
    operands: PytreeValue,
    batch_size: int | None = None,
) -> PytreeValue:
    """Every lane alone, so each guard branches instead of selecting."""
    del batch_size
    return jax.lax.map(function, operands)


def _values(model: Model) -> dict[str, np.ndarray]:
    solution = model.solve(params={"discount_factor": 0.9}, log_level="off")
    return {
        f"{period}/{regime}": np.asarray(value)
        for period, values in solution.values.items()
        for regime, value in values.items()
    }


def _assert_same_values(
    *, got: dict[str, np.ndarray], expected: dict[str, np.ndarray]
) -> None:
    """Same arithmetic; XLA vectorizes a batch differently, so allow a few ULP.

    With the backend optimizer off both routes are bit-identical. A leaked -inf
    or a discarded lane's value would differ by far more than the bound.
    """
    assert got.keys() == expected.keys()
    for name, value in expected.items():
        assert np.all(np.isfinite(got[name])), name
        assert_agrees_to_ulp(got=got[name], expected=value, n_ulp=16, err_msg=name)


@pytest.mark.parametrize(
    "couple_f", [_poisoned_couple_f, _divergent_couple_f], ids=["inf", "divergent"]
)
@pytest.mark.timeout(600, method="thread")
def test_unavailable_lanes_never_reach_their_used_neighbours(
    *, couple_f: Callable[..., FloatND], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lane with no available composition action maps to -1; batched lanes finish.

    There the couple utility is -inf or never stops. The batched lanes match the
    scalar branches.
    """

    def poisoned() -> Model:
        return _model(
            marry_available=_experienced,
            couple_projection=_sentinel_experience,
            couple_f=couple_f,
        )

    batched = _values(poisoned())
    monkeypatch.setattr(policy_queries, "map_lanes", _scalar_lanes)
    monkeypatch.setattr(query_information, "map_lanes", _scalar_lanes)
    _assert_same_values(got=batched, expected=_values(poisoned()))


def test_pinned_rows_reproduce_the_full_row_reduction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batched lanes over pinned rows equal the scalar branches over every row."""
    batched = _values(_model(n_match=3, marry_available=_experienced))
    monkeypatch.setattr(policy_queries, "map_lanes", _scalar_lanes)
    monkeypatch.setattr(query_information, "map_lanes", _scalar_lanes)
    monkeypatch.setattr(query_information, "pinned_support", lambda **_: None)
    monkeypatch.setattr(policy_queries, "pinned_support", lambda **_: None)
    monkeypatch.setattr(query_information, "ancestor_classes", lambda **_: None)
    monkeypatch.setattr(query_information, "own_stay_classes", lambda **_: None)
    monkeypatch.setattr(query_information, "continuation_members", lambda **_: None)
    _assert_same_values(
        got=batched, expected=_values(_model(n_match=3, marry_available=_experienced))
    )


def _unpinned_scalar_values(
    *, model: Callable[[], Model], monkeypatch: pytest.MonkeyPatch
) -> dict[str, np.ndarray]:
    """Every support row evaluated in scalar branches: the reference computation."""
    with monkeypatch.context() as patch:
        patch.setattr(policy_queries, "map_lanes", _scalar_lanes)
        patch.setattr(query_information, "map_lanes", _scalar_lanes)
        patch.setattr(query_information, "pinned_support", lambda **_: None)
        patch.setattr(policy_queries, "pinned_support", lambda **_: None)
        patch.setattr(query_information, "ancestor_classes", lambda **_: None)
        patch.setattr(query_information, "own_stay_classes", lambda **_: None)
        patch.setattr(query_information, "continuation_members", lambda **_: None)
        return _values(model())


def test_pinned_ancestor_rows_stay_one_per_representative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dissolution query below the pinned couple keeps one couple row, not copies.

    Its answer has an axis per ancestor: the formation's rows, then the
    couple's. The couple's eight rows are copies of one representative, and
    materializing them multiplies the answer that travels to the couple query.
    Of the formation's eight rows (own wage times the observed couple wage and
    match) each spouse's dissolution reads only that spouse's wage: two classes.
    """
    shapes = {}
    original = query_information.InformationQueryCell.__call__

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def record(
        self: query_information.InformationQueryCell,
        *,
        live: BoolND,
        source: query_information.SourceStates,
        dependencies: query_information.Dependencies,
    ) -> policy_queries.PolicyAnswer:
        answer = original(self, live=live, source=source, dependencies=dependencies)
        if len(self.node.ancestors) == 2:
            shapes[self.node.read.target] = answer[0].shape
        return answer

    monkeypatch.setattr(query_information.InformationQueryCell, "__call__", record)
    _values(_model(dissolution=True))
    assert shapes["alone_f"][:2] == (2, 1)
    assert shapes["alone_m"][:2] == (2, 1)


def test_pinned_ancestor_rows_reproduce_the_full_row_reduction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Queries below a pinned ancestor equal the scalar branches over every row."""

    def model() -> Model:
        return _model(n_match=3, dissolution=True)

    _assert_same_values(
        got=_values(model()),
        expected=_unpinned_scalar_values(model=model, monkeypatch=monkeypatch),
    )


def test_representative_landings_count_once_per_present_copy() -> None:
    """A representative's landing counts stand for each present row it replaces."""
    counts = jnp.asarray([[2, 1], [3, 0], [2**30, 1]], dtype=jnp.int32)
    scaled = query_information._scaled_counts(
        counts=counts, copies=jnp.asarray([2, 0, 4], dtype=jnp.int32)
    )
    np.testing.assert_array_equal(scaled, [[4, 2], [0, 0], [2**31 - 1, 4]])


def test_state_dependent_observed_law_pins_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An observed couple law reading couple states is the producer's own law, so
    its rows are copies and pricing them once reproduces every row."""

    def model() -> Model:
        return _model(match_law=Normal(mu=0.0, sigma=_match_sigma))

    _assert_same_values(
        got=_values(model()),
        expected=_unpinned_scalar_values(model=model, monkeypatch=monkeypatch),
    )
