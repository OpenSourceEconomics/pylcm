"""Block-major lifetime execution: one invariant code at a time, same results.

`ExecutionConfig(invariant_block_schedule=InvariantBlockSchedule.BLOCK_MAJOR)`
solves every component of the blocked state — one code — through all of its
periods before the next code starts. A combined `simulate` runs that code's
agents while its values are still on the device. The component's values are
then retained on the host and its device buffers are deleted, so the device
holds one code's lifetime values at a time.

The public result keeps its contract: a complete logical `ValueStore` whose
entries assemble one value, on the layout an eager solve publishes, only when
read. Values and simulated panels equal the period-major blocked route byte for
byte. Against the unblocked route, structural outputs remain exact and published
values agree within eight ULP; the enumeration oracle is independent.
"""

import dataclasses
import gc
import logging
import weakref
from collections.abc import Callable, Hashable, Mapping
from pathlib import Path
from typing import Literal, Unpack

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

import tests.conftest as test_config
from _lcm.execution.core_program import core_program_graph
from _lcm.grids import Grid
from _lcm.simulation import residency
from _lcm.simulation import simulate as simulation
from _lcm.simulation.agent_groups import ComponentProgress
from _lcm.simulation.host_operations import ProfiledSimulationOperations
from _lcm.simulation.memory import SimulationMemory
from _lcm.solution import backward_induction, block_major
from _lcm.solution.host_values import StoredValues
from _lcm.typing import FootprintTree, HostArray, PytreeValue
from lcm import (
    AgeGrid,
    AgeRange,
    CollectiveUtility,
    CompositionAction,
    Destination,
    DiscreteGrid,
    ExecutionConfig,
    InvariantBlockSchedule,
    IrregSpacedGrid,
    LinSpacedGrid,
    Model,
    PCOnActions,
    Phased,
    Regime,
    categorical,
    fixed_transition,
    load_solution,
)
from lcm.component_jobs import (
    collect_component_jobs,
    plan_component_jobs,
    run_component_job,
)
from lcm.exceptions import ExecutionPlanningError, InvalidSimulationInputError
from lcm.result import SimulationResult
from lcm.solver_api import LoadState, SolutionResult, ValueStore
from lcm.solvers import FactoredGridSearch, GridSearch
from lcm.tuning import _array_ulp_gap
from lcm.typing import (
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteState,
    FloatND,
    RegimeName,
    ScalarInt,
    UserParams,
)
from tests.simulation import test_type_grouped_simulation as life_cycle
from tests.solution import test_invariant_blocking as stage3
from tests.solution.test_factored_grid_search import _record_admitted
from tests.solution.test_pipelined_lowering import _CompileKwargs
from tests.test_models import independent_types

_BLOCK_MAJOR = InvariantBlockSchedule.BLOCK_MAJOR
_PERIOD_MAJOR = InvariantBlockSchedule.PERIOD_MAJOR


def _config(
    *,
    schedule: InvariantBlockSchedule | None,
    budget: int | None = None,
    agent_width: int | None = None,
    axis_widths: Mapping[str, int] = frozendict({}),
) -> ExecutionConfig:
    """Return an execution config: unblocked when `schedule` is `None`."""
    return ExecutionConfig(
        invariant_block_widths={} if schedule is None else {"pref_type": 1},
        invariant_block_schedule=_PERIOD_MAJOR if schedule is None else schedule,
        device_memory_bytes=budget,
        axis_widths={
            **axis_widths,
            **({} if agent_width is None else {"agent": agent_width}),
        },
    )


# Fixed widths lower the same programs with and without a budget, which makes their
# results comparable byte for byte.
_FIXED_WIDTHS = frozendict({"cell": 2, "action_product": 2})


def _ignored_type_bequest(
    *, wealth: ContinuousState, pref_type: DiscreteState
) -> FloatND:
    """The type-free bequest of a regime that carries the type all the same."""
    del pref_type
    return life_cycle._type_free_bequest(wealth=wealth)


def _constant_death() -> FloatND:
    return jnp.asarray(-1.5)


def _bequest_infinite_at_the_bottom(*, wealth: ContinuousState) -> FloatND:
    return jnp.where(wealth == 1, -jnp.inf, jnp.log(wealth))


# What the `dead` regime carries: wealth and a payoff that reads the type, wealth and
# a type its payoff ignores, wealth alone, no state, or wealth alone with an infinite
# payoff at the lowest wealth.
type _Dead = Literal["typed", "ignoring", "wealth", "stateless", "infinite"]
_TYPE_FREE: tuple[_Dead, ...] = ("wealth", "stateless")


def _dead_regime(*, typed: Regime, dead: _Dead) -> Regime:
    """Return the `dead` regime of one kind, on the grids of the typed one."""
    wealth = {"wealth": typed.states["wealth"]}
    if dead == "typed":
        return typed
    if dead == "ignoring":
        return Regime(states=typed.states, functions={"utility": _ignored_type_bequest})
    if dead == "stateless":
        return Regime(functions={"utility": _constant_death})
    return Regime(
        states=wealth,
        functions={
            "utility": life_cycle._type_free_bequest
            if dead == "wealth"
            else _bequest_infinite_at_the_bottom
        },
    )


def _life_cycle_model(
    *,
    schedule: InvariantBlockSchedule | None,
    budget: int | None = None,
    pref_law: Phased | None = None,
    axis_widths: Mapping[str, int] = frozendict({}),
    dead: _Dead = "typed",
    starts: tuple[RegimeName, ...] = ("work",),
    value_storage: Literal["device", "host"] | Path = "device",
) -> Model:
    """The grouped-simulation life cycle with a `dead` regime of one kind."""
    model = life_cycle._model(typed_dead=True, pref_law=pref_law)
    return Model(
        edges=model.edges,
        regimes={
            "work": model.user_regimes["work"],
            "dead": _dead_regime(typed=model.user_regimes["dead"], dead=dead),
        },
        ages=model.ages,
        regime_id_class=life_cycle._RegimeId,
        initial_nodes={0: starts},
        execution_config=dataclasses.replace(
            _config(
                schedule=schedule, budget=budget, agent_width=3, axis_widths=axis_widths
            ),
            value_storage=value_storage,
        ),
    )


def _workload(
    *, name: str, schedule: InvariantBlockSchedule | None
) -> tuple[Model, UserParams]:
    if name == "life_cycle":
        return (
            _life_cycle_model(schedule=schedule),
            life_cycle._params(typed_dead=True),
        )
    return stage3._workload(name=name, execution_config=_config(schedule=schedule))


_WORKLOADS = ("independent_types", "sector_typed_terminal", "life_cycle")


def _leaf_bytes(leaf: PytreeValue) -> tuple[str, tuple[int, ...], bytes]:
    array = np.asarray(leaf)
    return array.dtype.str, array.shape, array.tobytes()


def _assert_value_bytes_equal(
    *,
    got: Mapping[int, Mapping[RegimeName, FloatND]],
    want: Mapping[int, Mapping[RegimeName, FloatND]],
    ordered: bool = True,
) -> None:
    """Require the same coordinates and, at each, the same dtype, shape and bytes.

    `ordered` also requires each period to list its regimes in the same order,
    which an archive, written in sorted order, does not keep.
    """
    if ordered:
        assert {period: tuple(regimes) for period, regimes in got.items()} == {
            period: tuple(regimes) for period, regimes in want.items()
        }
    else:
        assert {(period, regime) for period in got for regime in got[period]} == {
            (period, regime) for period in want for regime in want[period]
        }
    mismatched = [
        (period, regime)
        for period, regimes in want.items()
        for regime in regimes
        if _leaf_bytes(got[period][regime]) != _leaf_bytes(want[period][regime])
    ]
    assert mismatched == []


def _solution(*, model: Model, params: UserParams) -> SolutionResult:
    return model.solve(params=params, log_level="off")


def _store(solution: SolutionResult) -> ValueStore:
    """Return a result's values as the store they are."""
    values = solution.values
    assert isinstance(values, ValueStore)
    return values


def _retained(solution: SolutionResult) -> block_major.RetainedComponentValues:
    """Return the host owner behind a block-major result's value entries."""
    values = _store(solution)
    period = next(iter(values))
    regime = next(iter(values[period]))
    entry = values._raw(step=period, regime=regime)
    owner = getattr(entry, "owner", None)
    assert isinstance(owner, block_major.RetainedComponentValues)
    return owner


class _Assemblies:
    """Count every full value a retained owner assembles on the host."""

    def __init__(self, *, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[int, RegimeName]] = []
        assemble = block_major.RetainedComponentValues.assemble_host_value

        calls = self.calls

        # keyword-only-exempt: library-callback=pytest.MonkeyPatch.setattr
        def counted(
            self: block_major.RetainedComponentValues,
            *,
            period: int,
            regime: RegimeName,
        ) -> HostArray:
            calls.append((period, regime))
            return assemble(self, period=period, regime=regime)

        monkeypatch.setattr(
            block_major.RetainedComponentValues, "assemble_host_value", counted
        )


def test_execution_config_schedules_period_major_by_default() -> None:
    """Without a request the blocked solve keeps the period-major schedule."""
    assert ExecutionConfig().invariant_block_schedule is _PERIOD_MAJOR


def test_block_major_without_a_blocked_state_is_refused_at_construction() -> None:
    """A component schedule needs a blocked state to take components of."""
    with pytest.raises(ExecutionPlanningError, match="invariant_block_widths"):
        stage3._independent_types_model(
            execution_config=ExecutionConfig(invariant_block_schedule=_BLOCK_MAJOR)
        )


def test_block_major_refuses_a_type_free_non_terminal_regime_at_construction() -> None:
    """Every non-terminal regime must carry the blocked state; the others are named."""
    model = life_cycle._model(typed_dead=False, outside=True)
    with pytest.raises(ExecutionPlanningError, match="'outside'") as refusal:
        Model(
            edges=model.edges,
            regimes=model.user_regimes,
            ages=model.ages,
            regime_id_class=life_cycle._OutsideRegimeId,
            initial_nodes={0: ("work", "outside")},
            execution_config=_config(schedule=_BLOCK_MAJOR),
        )
    assert "'dead'" not in str(refusal.value)


@pytest.mark.parametrize("workload", _WORKLOADS)
def test_block_major_values_equal_the_period_major_values_bitwise(
    workload: str,
) -> None:
    """Every published value is the period-major blocked solve's, byte for byte."""
    model, params = _workload(name=workload, schedule=_BLOCK_MAJOR)
    reference, _ = _workload(name=workload, schedule=_PERIOD_MAJOR)

    blocked = _solution(model=model, params=params)
    standard = _solution(model=reference, params=params)
    for result in (blocked, standard):
        expected = tuple(
            (step, name)
            for step in range(model.n_steps)
            for name in result.metadata.regime_names
            if (step, name) in result.metadata.value_schemas
        )
        assert (
            tuple(
                (step, name) for step in result.values for name in result.values[step]
            )
            == expected
        )
    _assert_value_bytes_equal(got=blocked.values, want=standard.values)


@pytest.mark.parametrize("workload", ["independent_types", "sector_typed_terminal"])
def test_block_major_values_agree_with_the_unblocked_values(workload: str) -> None:
    """Published values agree with the unblocked solve within eight ULP."""
    model, params = _workload(name=workload, schedule=_BLOCK_MAJOR)
    reference, _ = _workload(name=workload, schedule=None)

    test_config.assert_general_values_agree(
        got=_solution(model=model, params=params).values,
        expected=_solution(model=reference, params=params).values,
    )


def test_life_cycle_values_agree_with_the_unblocked_values_to_the_ulp() -> None:
    """On the life cycle, blocking itself places values on adjacent floats.

    Evaluating one type at a time compiles a kernel of a different width, whose
    vectorized arithmetic can land on a representable neighbour of the
    unblocked value; the period-major blocked solve does the same, and the
    block-major values equal its values bit for bit.
    """
    model, params = _workload(name="life_cycle", schedule=_BLOCK_MAJOR)
    reference, _ = _workload(name="life_cycle", schedule=None)
    got = _solution(model=model, params=params).values
    want = _solution(model=reference, params=params).values

    test_config.assert_general_values_agree(got=got, expected=want)


def test_block_major_values_match_the_enumerated_oracle() -> None:
    """Each type's values equal the independent enumeration of its own problem."""
    model, params = _workload(name="independent_types", schedule=_BLOCK_MAJOR)
    oracle, _ = independent_types.solve_by_enumeration()
    values = _solution(model=model, params=params).values

    np.testing.assert_array_almost_equal(
        np.stack(
            [np.asarray(values[period]["working"])[..., 0] for period in (0, 1, 2)]
        ),
        np.asarray([oracle[period] for period in (0, 1, 2)]),
        decimal=test_config.DECIMAL_PRECISION,
    )


def test_block_major_values_follow_changed_params() -> None:
    """A second solve uses the new parameters for every value."""
    model, params = _workload(name="sector_typed_terminal", schedule=_BLOCK_MAJOR)
    reference, _ = _workload(name="sector_typed_terminal", schedule=None)
    changed_params = stage3._sector_params(typed_terminal=True, scale=1.3)
    base = _solution(model=model, params=params).values

    changed = _solution(model=model, params=changed_params).values

    test_config.assert_general_values_agree(
        got=changed, expected=_solution(model=reference, params=changed_params).values
    )
    assert _leaf_bytes(changed[0]["working"]) != _leaf_bytes(base[0]["working"])


def test_inspecting_a_block_major_result_assembles_no_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coordinates, load states and schemas are read without touching a block."""
    model, params = _workload(name="independent_types", schedule=_BLOCK_MAJOR)
    solution = _solution(model=model, params=params)
    assemblies = _Assemblies(monkeypatch=monkeypatch)

    coordinates = {
        (period, regime)
        for period in solution.values
        for regime in solution.values[period]
    }
    states = {
        _store(solution).load_state(step=period, regime=regime)
        for period, regime in coordinates
    }
    schemas = dict(solution.metadata.value_schemas)

    assert set(schemas) == coordinates
    assert len(solution.values) == len({period for period, _ in coordinates})
    assert 0 in solution.values
    assert "working" in solution.values[0]
    assert states == {LoadState.UNLOADED}
    assert assemblies.calls == []


def test_reading_one_value_assembles_only_that_entry_on_its_solve_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One read assembles one value, laid out like the period-major solve's value."""
    model, params = _workload(name="sector_typed_terminal", schedule=_BLOCK_MAJOR)
    reference, _ = _workload(name="sector_typed_terminal", schedule=_PERIOD_MAJOR)
    solution = _solution(model=model, params=params)
    want = _solution(model=reference, params=params).value(step=1, regime="working")
    assemblies = _Assemblies(monkeypatch=monkeypatch)

    got = solution.value(step=1, regime="working")

    assert assemblies.calls == [(1, "working")]
    assert isinstance(got, jax.Array)
    assert got.sharding == want.sharding
    assert _leaf_bytes(got) == _leaf_bytes(want)


def test_materializing_every_value_returns_the_period_major_values() -> None:
    """Without a budget, a full materialization equals the reference values."""
    model, params = _workload(name="life_cycle", schedule=_BLOCK_MAJOR)
    reference, _ = _workload(name="life_cycle", schedule=_PERIOD_MAJOR)

    got = _store(_solution(model=model, params=params)).materialize()

    _assert_value_bytes_equal(
        got=got, want=_solution(model=reference, params=params).values
    )


def _simulate(
    *,
    model: Model,
    params: UserParams,
    initial: Mapping[str, np.ndarray],
    solution: SolutionResult | None,
    seed: int = 7,
) -> SimulationResult:
    return model.simulate(
        params=params,
        initial_conditions=initial,
        solution=solution,
        seed=seed,
        log_level="off",
    )


_POPULATIONS = (
    pytest.param(life_cycle._UNBALANCED, id="unbalanced_empty"),
    pytest.param((1,) * 7, id="one_type"),
    pytest.param((0, 1, 2) * 3, id="balanced"),
)


def _reference_panels(
    *, params: UserParams, initial: Mapping[str, np.ndarray], combined: bool
) -> dict[str, SimulationResult]:
    """Simulate the period-major and the unblocked routes, split or combined."""
    panels = {}
    for label, schedule in (("period_major", _PERIOD_MAJOR), ("unblocked", None)):
        reference = _life_cycle_model(schedule=schedule)
        panels[label] = _simulate(
            model=reference,
            params=params,
            initial=initial,
            solution=None if combined else _solution(model=reference, params=params),
        )
    return panels


def _assert_panels_match_the_references(
    *, got: SimulationResult, references: Mapping[str, SimulationResult]
) -> None:
    """Require period-major bytes and exact unblocked structure with value-only ULP."""
    life_cycle._assert_panels_identical(got=got, want=references["period_major"])
    life_cycle._assert_general_panels_agree(got=got, want=references["unblocked"])


@pytest.fixture
def rounding_panel() -> tuple[Model, SimulationResult]:
    """Return a real one-agent panel for published-result rounding witnesses."""
    model = _life_cycle_model(schedule=None)
    result = _simulate(
        model=model,
        params=life_cycle._params(typed_dead=True),
        initial=life_cycle._initial(codes=(0,)),
        solution=None,
    )
    return model, result


def _create_rounding_panel(
    *,
    model: Model,
    result: SimulationResult,
    value_steps: int = 0,
    start_steps_below_one: int = 0,
    structural_field: str | None = None,
    structural_zero: bool = False,
) -> SimulationResult:
    """Publish a fixed value with an optional adjacent state or action witness."""
    data = result.raw_results["work"][0]
    one = np.ones_like(np.asarray(data.V_arr))
    value = one.copy()
    for _ in range(start_steps_below_one):
        value = np.nextafter(value, np.zeros_like(value))
    for _ in range(value_steps):
        value = np.nextafter(value, np.full_like(value, np.inf))
    wealth = np.ones_like(np.asarray(data.states["wealth"]))
    consumption = np.ones_like(np.asarray(data.actions["consumption"]))
    if structural_zero:
        wealth = np.zeros_like(wealth)
    if structural_field == "state":
        wealth = (
            -wealth
            if structural_zero
            else np.nextafter(wealth, np.full_like(wealth, np.inf))
        )
    elif structural_field == "action":
        consumption = np.nextafter(consumption, np.full_like(consumption, np.inf))
    changed = dataclasses.replace(
        data,
        V_arr=jnp.asarray(value),
        states=frozendict({**data.states, "wealth": jnp.asarray(wealth)}),
        actions=frozendict({**data.actions, "consumption": jnp.asarray(consumption)}),
    )
    raw = frozendict(
        {
            **result.raw_results,
            "work": frozendict({**result.raw_results["work"], 0: changed}),
        }
    )
    assert model.ages is not None
    return SimulationResult(
        raw_results=raw,
        regimes=model._regimes,
        flat_params=result.flat_params,
        step_to_regime_to_V_arr=result.step_to_regime_to_V_arr,
        ages=model.ages,
        simulation_output_dtypes=model.simulation_output_dtypes,
    )


@pytest.mark.parametrize("structural_field", ["state", "action"])
def test_general_panel_refuses_an_adjacent_structural_output(
    *, rounding_panel: tuple[Model, SimulationResult], structural_field: str
) -> None:
    """An allowed eight-ULP value gap never permits a one-ULP state or action gap."""
    model, result = rounding_panel
    want = _create_rounding_panel(model=model, result=result)
    got = _create_rounding_panel(
        model=model, result=result, value_steps=8, structural_field=structural_field
    )

    with pytest.raises(AssertionError):
        _assert_panels_match_the_references(
            got=got, references={"period_major": got, "unblocked": want}
        )


@pytest.mark.parametrize("start_steps_below_one", [0, 7])
def test_general_panel_accepts_an_eight_ulp_value_gap(
    *, rounding_panel: tuple[Model, SimulationResult], start_steps_below_one: int
) -> None:
    """Exactly eight value ULP are accepted while every structural bit agrees."""
    model, result = rounding_panel
    want = _create_rounding_panel(
        model=model, result=result, start_steps_below_one=start_steps_below_one
    )
    got = _create_rounding_panel(
        model=model,
        result=result,
        start_steps_below_one=start_steps_below_one,
        value_steps=8,
    )

    assert (
        _array_ulp_gap(
            got=np.asarray(got.raw_results["work"][0].V_arr),
            expected=np.asarray(want.raw_results["work"][0].V_arr),
        ),
        _assert_panels_match_the_references(
            got=got, references={"period_major": got, "unblocked": want}
        ),
    ) == (8.0, None)


def test_general_panel_refuses_a_nine_ulp_value_gap(
    *, rounding_panel: tuple[Model, SimulationResult]
) -> None:
    """A published value nine representable steps away exceeds the eight-ULP bound."""
    model, result = rounding_panel
    want = _create_rounding_panel(model=model, result=result)
    got = _create_rounding_panel(model=model, result=result, value_steps=9)

    with pytest.raises(AssertionError):
        _assert_panels_match_the_references(
            got=got, references={"period_major": got, "unblocked": want}
        )


def test_general_panel_refuses_a_state_signed_zero_change(
    *, rounding_panel: tuple[Model, SimulationResult]
) -> None:
    """An allowed value gap preserves the sign bit of a published float state."""
    model, result = rounding_panel
    want = _create_rounding_panel(model=model, result=result, structural_zero=True)
    got = _create_rounding_panel(
        model=model,
        result=result,
        value_steps=8,
        structural_field="state",
        structural_zero=True,
    )

    with pytest.raises(AssertionError):
        _assert_panels_match_the_references(
            got=got, references={"period_major": got, "unblocked": want}
        )


def test_general_panel_refuses_nine_value_steps_across_a_binade(
    *, rounding_panel: tuple[Model, SimulationResult]
) -> None:
    """A change in float spacing never admits more than eight representable steps."""
    model, result = rounding_panel
    want = _create_rounding_panel(model=model, result=result, start_steps_below_one=7)
    got = _create_rounding_panel(
        model=model, result=result, start_steps_below_one=7, value_steps=9
    )

    with pytest.raises(AssertionError):
        _assert_panels_match_the_references(
            got=got, references={"period_major": got, "unblocked": want}
        )


@pytest.mark.parametrize("codes", _POPULATIONS)
def test_solve_then_simulate_matches_the_reference_panels(
    codes: tuple[int, ...],
) -> None:
    """A block-major solve simulates to the period-major panel, byte for byte."""
    params = life_cycle._params(typed_dead=True)
    initial = life_cycle._initial(codes=codes)
    model = _life_cycle_model(schedule=_BLOCK_MAJOR)

    got = _simulate(
        model=model,
        params=params,
        initial=initial,
        solution=_solution(model=model, params=params),
    )

    _assert_panels_match_the_references(
        got=got,
        references=_reference_panels(params=params, initial=initial, combined=False),
    )


def test_simulating_a_block_major_solution_assembles_no_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulation reads each code's blocks, never a complete value."""
    params = life_cycle._params(typed_dead=True)
    model = _life_cycle_model(schedule=_BLOCK_MAJOR)
    solution = _solution(model=model, params=params)
    assemblies = _Assemblies(monkeypatch=monkeypatch)

    _simulate(
        model=model, params=params, initial=life_cycle._initial(), solution=solution
    )

    assert assemblies.calls == []


_LOOKUP_STATES = frozendict(
    {
        "wealth": jnp.array([1.0, 4.5, 10.0, 2.5, 7.0, 1.0]),
        "pref_type": jnp.array([0, 1, 2, 0, 1, 2], dtype=jnp.int32),
        "health": jnp.array([0, 1, 0, 1, 0, 1], dtype=jnp.int32),
    }
)


def _lookup_column(
    *, schedule: InvariantBlockSchedule, period: int, column: str
) -> np.ndarray:
    params = life_cycle._params(typed_dead=True)
    model = _life_cycle_model(schedule=schedule)
    got = model.lookup_policy(
        params=params,
        solution=_solution(model=model, params=params),
        period=period,
        regime_name="work",
        states=_LOOKUP_STATES,
    )
    assert got.actions is not None
    return np.asarray(got.value if column == "value" else got.actions[column])


@pytest.mark.parametrize("column", ["consumption", "value"])
@pytest.mark.parametrize("period", [0, 1, 2, 3])
def test_lookup_policy_on_a_block_major_result_equals_the_period_major_lookup(
    *, period: int, column: str
) -> None:
    """A policy lookup reads a block-major result's values like a period-major one."""
    got = _lookup_column(schedule=_BLOCK_MAJOR, period=period, column=column)
    want = _lookup_column(schedule=_PERIOD_MAJOR, period=period, column=column)
    assert _leaf_bytes(got) == _leaf_bytes(want)


@pytest.mark.parametrize("codes", _POPULATIONS)
def test_combined_simulation_matches_the_reference_routes(
    codes: tuple[int, ...],
) -> None:
    """Solving and simulating one code at a time gives the period-major panel.

    A code no agent holds is still solved, so the published solution is
    complete and holds the period-major values.
    """
    params = life_cycle._params(typed_dead=True)
    initial = life_cycle._initial(codes=codes)

    got = _simulate(
        model=_life_cycle_model(schedule=_BLOCK_MAJOR),
        params=params,
        initial=initial,
        solution=None,
    )

    references = _reference_panels(params=params, initial=initial, combined=True)
    _assert_panels_match_the_references(
        got=got,
        references=references,
    )
    assert isinstance(got.solution, SolutionResult)
    want_solution = references["period_major"].solution
    assert isinstance(want_solution, SolutionResult)
    _assert_value_bytes_equal(got=got.solution.values, want=want_solution.values)


def test_a_saved_block_major_solution_loads_and_simulates_identically(
    tmp_path: Path,
) -> None:
    """The archive round trip keeps every value and the simulated panel."""
    params = life_cycle._params(typed_dead=True)
    initial = life_cycle._initial()
    model = _life_cycle_model(schedule=_BLOCK_MAJOR)
    reference = _life_cycle_model(schedule=_PERIOD_MAJOR)
    want_solution = _solution(model=reference, params=params)

    path = _solution(model=model, params=params).save(path=tmp_path / "solution")
    loaded = load_solution(path=path)
    assert isinstance(loaded, SolutionResult)

    _assert_value_bytes_equal(
        got=loaded.values, want=want_solution.values, ordered=False
    )
    want = _simulate(
        model=reference, params=params, initial=initial, solution=want_solution
    )
    for consumer in (model, reference):
        life_cycle._assert_panels_identical(
            got=_simulate(
                model=consumer, params=params, initial=initial, solution=loaded
            ),
            want=want,
        )


def test_a_block_major_simulation_result_saves_and_loads_its_values(
    tmp_path: Path,
) -> None:
    """A combined result persists its complete values and its panel."""
    params = life_cycle._params(typed_dead=True)
    initial = life_cycle._initial()
    got = _simulate(
        model=_life_cycle_model(schedule=_BLOCK_MAJOR),
        params=params,
        initial=initial,
        solution=None,
    )
    want = _simulate(
        model=_life_cycle_model(schedule=_PERIOD_MAJOR),
        params=params,
        initial=initial,
        solution=None,
    )
    want_frame = want.to_dataframe()

    got.save(directory=tmp_path / "result")
    loaded = SimulationResult.load(directory=tmp_path / "result")

    _assert_value_bytes_equal(
        got=loaded.step_to_regime_to_V_arr,
        want=want.step_to_regime_to_V_arr,
        ordered=False,
    )
    assert loaded.to_dataframe().equals(want_frame)


def _record_component_blocks(
    *, monkeypatch: pytest.MonkeyPatch, fail_on_code: int | None = None
) -> list[tuple[int, jax.Array]]:
    """Record the device blocks of every retained component, optionally failing."""
    recorded: list[tuple[int, jax.Array]] = []
    retain = block_major.RetainedComponentValues.retain

    # keyword-only-exempt: library-callback=pytest.MonkeyPatch.setattr
    def recording(
        self: block_major.RetainedComponentValues,
        *,
        code: int,
        blocks: frozendict[int, frozendict[str, jax.Array]],
    ) -> block_major.RetainedComponentValues:
        recorded.extend(
            (code, block) for regimes in blocks.values() for block in regimes.values()
        )
        if code == fail_on_code:
            msg = "injected component failure"
            raise RuntimeError(msg)
        return retain(self, code=code, blocks=blocks)

    monkeypatch.setattr(block_major.RetainedComponentValues, "retain", recording)
    return recorded


def test_every_component_releases_its_device_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once retained on the host, each code's device buffers are deleted."""
    model, params = _workload(name="independent_types", schedule=_BLOCK_MAJOR)
    recorded = _record_component_blocks(monkeypatch=monkeypatch)

    _solution(model=model, params=params)

    assert {code for code, _ in recorded} == {0, 1, 2}
    assert all(block.is_deleted() for _, block in recorded)


def test_a_failing_component_publishes_nothing_and_releases_its_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure in the second code raises, and that code's buffers are deleted."""
    model, params = _workload(name="independent_types", schedule=_BLOCK_MAJOR)
    recorded = _record_component_blocks(monkeypatch=monkeypatch, fail_on_code=1)

    with pytest.raises(RuntimeError, match="injected component failure"):
        _solution(model=model, params=params)

    assert {code for code, _ in recorded} == {0, 1}
    assert all(block.is_deleted() for _, block in recorded)


def test_a_block_major_result_outlives_its_model_and_frees_its_blocks() -> None:
    """The result reads its values after the model is gone, and owns them alone."""
    model, params = _workload(name="independent_types", schedule=_BLOCK_MAJOR)
    reference, _ = _workload(name="independent_types", schedule=_PERIOD_MAJOR)
    want = _solution(model=reference, params=params).values
    solution = _solution(model=model, params=params)
    owner = weakref.ref(_retained(solution))
    del model
    gc.collect()

    _assert_value_bytes_equal(got=solution.values, want=want)

    del solution
    gc.collect()
    assert owner() is None


def test_the_retention_record_accounts_every_block() -> None:
    """Host bytes, device-to-host bytes and full-value bytes are explicit."""
    model, params = _workload(name="independent_types", schedule=_BLOCK_MAJOR)
    solution = _solution(model=model, params=params)
    value_bytes = sum(
        np.asarray(solution.values[period][regime]).nbytes
        for period in solution.values
        for regime in solution.values[period]
    )

    record = _retained(solution).retention_record(host_to_device_bytes=0)

    assert record.state_name == "pref_type"
    assert record.codes == (0, 1, 2)
    assert sum(record.host_bytes_by_code.values()) == value_bytes
    assert record.device_to_host_bytes == value_bytes
    assert record.host_to_device_bytes == 0


@categorical(ordered=False)
class _SixTypes:
    a: ScalarInt
    b: ScalarInt
    c: ScalarInt
    d: ScalarInt
    e: ScalarInt
    f: ScalarInt


@categorical(ordered=False)
class _LongRegimeId:
    working: ScalarInt
    terminal: ScalarInt


_LONG_AGES = AgeGrid(start=0, inclusive_stop=40, step="Y")
_LONG_WEALTH = LinSpacedGrid(start=0, stop=10, n_points=4000)


def _long_utility(
    *, consumption: ContinuousAction, pref_type: DiscreteState, weight: FloatND
) -> FloatND:
    return weight[pref_type] * jnp.log(1.0 + consumption)


def _long_bequest(*, wealth: ContinuousState, pref_type: DiscreteState) -> FloatND:
    return (1.0 + 0.1 * pref_type) * jnp.log(1.0 + wealth)


def _long_next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _long_affordable(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> BoolND:
    return consumption <= wealth


# Fixed widths lower the same programs with and without a budget, so the budget
# only decides what is admitted.
_GRID_SEARCH = GridSearch()
_LONG_WIDTHS = frozendict({"cell": int(_LONG_WEALTH.n_points), "action_product": 2})


def _long_lived_model(
    *,
    schedule: InvariantBlockSchedule,
    budget: int | None,
    axis_widths: Mapping[str, int] = _LONG_WIDTHS,
    wealth: Grid = _LONG_WEALTH,
    solver: GridSearch = _GRID_SEARCH,
) -> Model:
    """Many periods and types, few choices: retained values dominate the memory."""
    last_age = _LONG_AGES.exact_values[-1]
    pref_type = DiscreteGrid(category_class=_SixTypes)
    working = Regime(
        states={"wealth": wealth, "pref_type": pref_type},
        state_transitions={
            "wealth": _long_next_wealth,
            "pref_type": fixed_transition("pref_type"),
        },
        actions={"consumption": LinSpacedGrid(start=0, stop=1, n_points=2)},
        functions={"utility": _long_utility},
        constraints={"affordable": _long_affordable},
        solver=solver,
    )
    terminal = Regime(
        states={"wealth": wealth, "pref_type": pref_type},
        functions={"utility": _long_bequest},
    )
    return Model(
        regimes={"working": working, "terminal": terminal},
        ages=_LONG_AGES,
        regime_id_class=_LongRegimeId,
        initial_nodes={0: "working"},
        edges={
            "working": {
                "working": AgeRange(exclusive_stop=last_age - 1),
                "terminal": last_age - 1,
            }
        },
        execution_config=_config(
            schedule=schedule, budget=budget, axis_widths=axis_widths
        ),
    )


_LONG_WORKING_PARAMS = frozendict({"utility": {"weight": jnp.linspace(0.5, 1.5, 6)}})
_LONG_PARAMS = frozendict({"discount_factor": 0.95, "working": _LONG_WORKING_PARAMS})


def _long_value_bytes() -> int:
    """Return the bytes of every value of the long-lived model at this precision."""
    item = jnp.zeros((), dtype=float).dtype.itemsize
    n_periods = len(_LONG_AGES.exact_values)
    # `working` is solved in every period but the last, `terminal` in the last.
    return n_periods * 6 * int(_LONG_WEALTH.n_points) * item


def test_block_major_solves_under_a_budget_the_period_major_schedule_refuses() -> None:
    """Holding one code's lifetime at a time admits a solve whose values do not fit.

    The budget is half of all retained values: the period-major schedule keeps
    every code's values on the device and is refused, the block-major schedule
    keeps one code's at a time and publishes the unbudgeted values.
    """
    budget = _long_value_bytes() // 2
    reference = _long_lived_model(schedule=_BLOCK_MAJOR, budget=None)
    want = _solution(model=reference, params=_LONG_PARAMS).values

    with pytest.raises(ExecutionPlanningError, match="bytes resident"):
        _solution(
            model=_long_lived_model(schedule=_PERIOD_MAJOR, budget=budget),
            params=_LONG_PARAMS,
        )
    got = _solution(
        model=_long_lived_model(schedule=_BLOCK_MAJOR, budget=budget),
        params=_LONG_PARAMS,
    ).values

    _assert_value_bytes_equal(got=got, want=want)


@pytest.mark.parametrize("budget_in_24ths", [5, 6])
def test_a_factored_plan_is_made_for_the_one_code_a_component_solves(
    *, budget_in_24ths: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A factored solve of one code at a time is planned for one code's memory.

    A plan for all six codes does not fit these budgets, given as a share of all
    retained values, without a loop. A plan for one code fits and needs none.
    """
    admitted = _record_admitted(monkeypatch)
    got = _solution(
        model=_long_lived_model(
            schedule=_BLOCK_MAJOR,
            budget=budget_in_24ths * _long_value_bytes() // 24,
            axis_widths={},
            solver=FactoredGridSearch(),
        ),
        params=_LONG_PARAMS,
    ).values
    want = _solution(
        model=_long_lived_model(schedule=_BLOCK_MAJOR, budget=None),
        params=_LONG_PARAMS,
    ).values

    assert admitted
    assert {group.plan.ir.vars["pref_type"].size for group in admitted} == {1}
    assert {group.plan.schedule.loops for group in admitted} == {()}
    for period, regimes in want.items():
        for regime, value in regimes.items():
            np.testing.assert_allclose(
                got[period][regime],
                value,
                rtol=0,
                atol=64 * np.finfo(value.dtype).eps * float(jnp.max(jnp.abs(value))),
            )


def test_materializing_every_value_above_the_budget_is_refused_before_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A full materialization that cannot fit the device budget is refused.

    The refusal names the bytes and the budget, assembles nothing, and leaves
    one-at-a-time reads available.
    """
    budget = _long_value_bytes() // 2
    model = _long_lived_model(schedule=_BLOCK_MAJOR, budget=budget)
    solution = _solution(model=model, params=_LONG_PARAMS)
    assemblies = _Assemblies(monkeypatch=monkeypatch)

    with pytest.raises(ExecutionPlanningError, match=str(budget)):
        _store(solution).materialize()
    assert assemblies.calls == []

    value = solution.value(step=0, regime="working")
    assert value.shape == (6, int(_LONG_WEALTH.n_points), 1)
    assert assemblies.calls == [(0, "working")]


def _long_initial(
    *, codes: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 0)
) -> dict[str, np.ndarray]:
    """Return agents of the long-lived model holding `codes`."""
    n_agents = len(codes)
    return {
        "age": np.zeros(n_agents),
        "wealth": np.linspace(1.0, 9.0, n_agents),
        "pref_type": np.asarray(codes, dtype=np.int32),
        "regime_id": np.zeros(n_agents, dtype=np.int32),
    }


def _simulated(
    *,
    model: Model,
    params: UserParams,
    initial: Mapping[str, np.ndarray],
    combined: bool,
) -> SimulationResult:
    """Simulate while solving, or from a solution solved before."""
    return _simulate(
        model=model,
        params=params,
        initial=initial,
        solution=None if combined else _solution(model=model, params=params),
    )


def _assert_same_result(*, got: SimulationResult, want: SimulationResult) -> None:
    """Require the same panel and the same values, byte for byte."""
    life_cycle._assert_panels_identical(got=got, want=want)
    assert isinstance(got.solution, SolutionResult)
    assert isinstance(want.solution, SolutionResult)
    _assert_value_bytes_equal(got=got.solution.values, want=want.solution.values)


@pytest.mark.parametrize("combined", [True, False], ids=["combined", "split"])
@pytest.mark.parametrize("codes", _POPULATIONS)
def test_a_budgeted_block_major_simulation_equals_the_unbudgeted_one(
    *, codes: tuple[int, ...], combined: bool
) -> None:
    """A budget decides what is admitted, not a value or an agent's outcome."""
    params = life_cycle._params(typed_dead=True)
    initial = life_cycle._initial(codes=codes)
    budgeted, unbudgeted = (
        _simulated(
            model=_life_cycle_model(
                schedule=_BLOCK_MAJOR, budget=budget, axis_widths=_FIXED_WIDTHS
            ),
            params=params,
            initial=initial,
            combined=combined,
        )
        for budget in (2**30, None)
    )

    _assert_same_result(got=budgeted, want=unbudgeted)


@pytest.mark.parametrize("combined", [True, False], ids=["combined", "split"])
def test_a_budget_below_all_values_simulates_one_code_at_a_time(
    *, combined: bool
) -> None:
    """Admission charges one code's values, so all codes' need not fit together."""
    budgeted, unbudgeted = (
        _simulated(
            model=_long_lived_model(schedule=_BLOCK_MAJOR, budget=budget),
            params=_LONG_PARAMS,
            initial=_long_initial(),
            combined=combined,
        )
        for budget in (_long_value_bytes() // 2, None)
    )

    _assert_same_result(got=budgeted, want=unbudgeted)


@pytest.mark.parametrize("combined", [True, False], ids=["combined", "split"])
def test_a_budget_below_one_code_and_one_chunk_is_refused_with_remedies(
    *, combined: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One code's values fit the budget, but a chunk beside them does not.

    The refusal names the budget and what to change, before any code is solved
    or uploaded for the simulation.
    """
    # The solve of one code fits, and so does one chunk of this many agents on its
    # own, but not the chunk beside the code's values.
    n_agents = 250
    budget = _long_value_bytes() // 6 * 9 // 5
    model = _long_lived_model(
        schedule=_BLOCK_MAJOR,
        budget=budget,
        axis_widths=frozendict({**_LONG_WIDTHS, "agent": n_agents}),
    )
    solution = None if combined else _solution(model=model, params=_LONG_PARAMS)
    acquired: list[int] = []
    for source in (
        block_major.SolvingComponentValues,
        block_major.UploadedComponentValues,
    ):
        monkeypatch.setattr(source, "acquire", acquired.append)

    with pytest.raises(
        ExecutionPlanningError, match=rf"(?s){budget} bytes\..*device_memory_bytes"
    ):
        _simulate(
            model=model,
            params=_LONG_PARAMS,
            initial=_long_initial(codes=(0,) * n_agents),
            solution=solution,
        )
    assert acquired == []


def test_a_selected_code_with_one_chunk_offloads_what_admission_did_not_charge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole population needs several chunks, the selected code one.

    The chunk width was admitted for results leaving the device after each chunk,
    so the single chunk's results leave it too.
    """
    offload = simulation.offload_chunk
    offloaded: list[jax.Device] = []

    def observed(
        *,
        tree: simulation.AgentChunkResults,
        host_device: jax.Device,
        memory: SimulationMemory | None,
    ) -> tuple[simulation.AgentChunkResults, SimulationMemory | None]:
        offloaded.append(host_device)
        return offload(tree=tree, host_device=host_device, memory=memory)

    monkeypatch.setattr(simulation, "offload_chunk", observed)
    result, _ = _life_cycle_model(schedule=_BLOCK_MAJOR, budget=2**30)._simulate_codes(
        params=life_cycle._params(typed_dead=True),
        initial_conditions=life_cycle._initial(codes=(0, 0, 0, 0, 1)),
        solution=None,
        seed=7,
        log_level="off",
        component_codes=(1,),
    )

    assert result._agent_rows is not None
    assert tuple(result._agent_rows) == (4,)
    assert len(offloaded) == 1


def test_placing_a_codes_values_needs_room_for_all_and_one_transfer() -> None:
    """Three arrays of 40 bytes need 120 bytes and 40 bytes of transfer scratch."""
    device = jax.devices()[0]
    array = jax.ShapeDtypeStruct(
        (10,),
        np.dtype(np.int32),
        sharding=jax.sharding.make_single_device_sharding(device),
    )
    exact, short = (
        SimulationMemory.open(
            budget_bytes=budget,
            devices=(device,),
            agent_devices=(device,),
            operations=ProfiledSimulationOperations(),
            inputs=residency.DeviceBufferFootprint(spans=frozendict({})),
        )
        for budget in (160, 159)
    )

    exact.before_placement(arrays=(array,) * 3)
    with pytest.raises(ExecutionPlanningError, match="requires 160 bytes"):
        short.before_placement(arrays=(array,) * 3)


class _PlannedWidths(logging.Handler):
    """Collect the widths each solve program was planned at, by cell and core."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[tuple[int, RegimeName, Mapping[str, int]]] = []

    def emit(self, record: logging.LogRecord) -> None:
        plan = getattr(record, "core_plan_record", None)
        if plan is not None:
            self.records.append((plan.period, plan.regime, plan.widths))


def _planned_widths(
    *, budget: int | None, simulates: bool
) -> list[tuple[int, RegimeName, Mapping[str, int]]]:
    """Solve the long-lived model at planner-chosen widths and return them."""
    model = _long_lived_model(schedule=_BLOCK_MAJOR, budget=budget, axis_widths={})
    planned = _PlannedWidths()
    logger = logging.getLogger("lcm")
    logger.addHandler(planned)
    try:
        if simulates:
            model.simulate(
                params=_LONG_PARAMS,
                initial_conditions=_long_initial(),
                solution=None,
                seed=7,
                log_level="debug",
            )
        else:
            model.solve(params=_LONG_PARAMS, log_level="debug")
    finally:
        logger.removeHandler(planned)
    return planned.records


def test_a_budgeted_combined_simulation_plans_the_widths_of_the_budgeted_solve() -> (
    None
):
    """Simulating beside the solve leaves the budgeted solve's wide tiles in place."""
    budget = _long_value_bytes()
    solved = _planned_widths(budget=budget, simulates=False)

    assert solved
    assert _planned_widths(budget=budget, simulates=True) == solved
    assert _planned_widths(budget=None, simulates=True) != solved


def _uncharged_bytes(
    *, arrays: FootprintTree, live: residency.DeviceBufferFootprint
) -> int:
    """Return the bytes of `arrays` that `live` does not cover."""
    return sum(
        residency.resident_bytes_by_device(
            live=residency.measure_buffer_footprint(tree=arrays),
            arguments=live,
            devices=tuple(jax.devices()),
        ).values()
    )


@pytest.mark.parametrize("combined", [True, False], ids=["combined", "split"])
@pytest.mark.parametrize("value_storage", ["device", "host"])
def test_a_budgeted_chunk_is_charged_its_codes_values_alone(
    *,
    combined: bool,
    value_storage: Literal["device", "host"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The live account of every chunk covers its code's values and no other's."""
    base = _life_cycle_model(schedule=_BLOCK_MAJOR, budget=2**30)
    model = Model(
        edges=base.edges,
        regimes=base.user_regimes,
        ages=base.ages,
        regime_id_class=life_cycle._RegimeId,
        initial_nodes={0: "work"},
        execution_config=dataclasses.replace(
            _config(schedule=_BLOCK_MAJOR, budget=2**30, agent_width=3),
            value_storage=value_storage,
        ),
    )
    params = life_cycle._params(typed_dead=True)
    run_chunk = simulation._simulate_agent_chunk
    uncharged: list[int] = []
    value_bytes: list[int] = []
    input_bytes: list[int] = []

    def observed(
        *, inputs: simulation.AgentChunkInputs, memory: SimulationMemory | None
    ) -> simulation.ChunkOutcome:
        assert memory is not None
        values = inputs.period_to_regime_to_V_arr
        uncharged.append(_uncharged_bytes(arrays=values, live=memory.snapshot()))
        value_bytes.append(sum(leaf.nbytes for leaf in jax.tree.leaves(values)))
        input_bytes.append(
            sum(
                stop - start
                for spans in memory.inputs.spans.values()
                for start, stop in spans
            )
        )
        return run_chunk(inputs=inputs, memory=memory)

    monkeypatch.setattr(simulation, "_simulate_agent_chunk", observed)
    _simulated(
        model=model,
        params=params,
        initial=life_cycle._initial(codes=(0, 1, 2) * 3),
        combined=combined,
    )

    assert uncharged == [0, 0, 0]
    assert min(value_bytes) > 0
    # The first code's values left the account before the second code's entered.
    assert len(set(input_bytes)) == 1


def test_a_budgeted_combined_solve_is_charged_the_simulation_beside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each code's solve is admitted beside the call's inputs and earlier results."""
    model = _life_cycle_model(schedule=_BLOCK_MAJOR, budget=2**30)
    solve_component = block_major.ComponentSchedule.solve_component
    run_chunk = simulation._simulate_agent_chunk
    offload = simulation.offload_chunk
    results: list[simulation.AgentChunkResults] = []
    inputs_seen: list[simulation.AgentChunkInputs] = []
    charged: list[residency.DeviceBufferFootprint] = []
    uncharged: list[int] = []

    # keyword-only-exempt: library-callback=Python.descriptor_binding
    def solved(
        self: block_major.ComponentSchedule,
        *,
        code: int,
        progress: ComponentProgress,
        retained_input_arrays: tuple[tuple[FootprintTree, ...], ...] = (),
    ) -> tuple[StoredValues, ComponentProgress]:
        live = residency.measure_buffer_footprint(tree=retained_input_arrays)
        charged.append(live)
        uncharged.append(_uncharged_bytes(arrays=tuple(results), live=live))
        return solve_component(
            self,
            code=code,
            progress=progress,
            retained_input_arrays=retained_input_arrays,
        )

    def simulated(
        *, inputs: simulation.AgentChunkInputs, memory: SimulationMemory | None
    ) -> simulation.ChunkOutcome:
        inputs_seen.append(inputs)
        return run_chunk(inputs=inputs, memory=memory)

    def offloaded(
        *,
        tree: simulation.AgentChunkResults,
        host_device: jax.Device,
        memory: SimulationMemory | None,
    ) -> tuple[simulation.AgentChunkResults, SimulationMemory | None]:
        kept, memory = offload(tree=tree, host_device=host_device, memory=memory)
        results.append(kept)
        return kept, memory

    monkeypatch.setattr(block_major.ComponentSchedule, "solve_component", solved)
    monkeypatch.setattr(simulation, "_simulate_agent_chunk", simulated)
    monkeypatch.setattr(simulation, "offload_chunk", offloaded)
    _simulated(
        model=model,
        params=life_cycle._params(typed_dead=True),
        initial=life_cycle._initial(codes=(0, 1, 2) * 3),
        combined=True,
    )

    assert len(results) == 3
    assert uncharged == [0, 0, 0]
    population = tuple(array for _, array in inputs_seen[0].population_states)
    call_inputs = inputs_seen[0].call_inputs
    assert call_inputs is not None
    assert [
        _uncharged_bytes(
            arrays=(
                population,
                inputs_seen[0].population_own_member,
                inputs_seen[0].population_starting_periods,
                call_inputs.array_roots,
            ),
            live=live,
        )
        for live in charged
    ] == [0, 0, 0]


def _simulate_another_models_result() -> None:
    """Simulate a block-major result with a budgeted model that did not solve it."""
    params = life_cycle._params(typed_dead=True)
    producer = _life_cycle_model(schedule=_BLOCK_MAJOR)
    consumer = _life_cycle_model(schedule=_BLOCK_MAJOR, budget=2**30)
    _simulate(
        model=consumer,
        params=params,
        initial=life_cycle._initial(),
        solution=_solution(model=producer, params=params),
    )


def test_budgeted_simulation_of_another_models_block_major_result_names_the_model() -> (
    None
):
    """A budgeted model refuses another instance's block-major result by its id."""
    with pytest.raises(
        InvalidSimulationInputError,
        match="model_instance_id does not match this Model",
    ):
        _simulate_another_models_result()


def test_refusing_another_models_block_major_result_assembles_no_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refusal of another instance's result reads none of its values."""
    assemblies = _Assemblies(monkeypatch=monkeypatch)

    with pytest.raises(InvalidSimulationInputError):
        _simulate_another_models_result()

    assert assemblies.calls == []


def test_block_major_simulation_without_grouping_is_refused() -> None:
    """A simulate phase that may change the type cannot read one code at a time."""
    pref_law = Phased(
        solve=fixed_transition("pref_type"), simulate=life_cycle._reset_pref_type
    )
    model = _life_cycle_model(schedule=_BLOCK_MAJOR, pref_law=pref_law)
    params = life_cycle._params(typed_dead=True)
    solution = _solution(model=model, params=params)

    with pytest.raises(ExecutionPlanningError, match="group"):
        _simulate(
            model=model,
            params=params,
            initial=life_cycle._initial(),
            solution=solution,
        )


def _count_compiles(
    *, monkeypatch: pytest.MonkeyPatch, model: Model, params: UserParams
) -> int:
    calls: list[Hashable] = []
    compile_and_log = backward_induction._compile_and_log

    def counted(
        **kwargs: Unpack[_CompileKwargs],
    ) -> tuple[Hashable, jax.stages.Compiled]:
        calls.append(kwargs["lowering_key"])
        return compile_and_log(**kwargs)

    monkeypatch.setattr(backward_induction, "_compile_and_log", counted)
    _solution(model=model, params=params)
    monkeypatch.undo()
    return len(calls)


@pytest.mark.parametrize("workload", _WORKLOADS)
def test_block_major_compiles_no_program_per_code(
    *, monkeypatch: pytest.MonkeyPatch, workload: str
) -> None:
    """Every code reuses the programs the first code compiled."""
    model, params = _workload(name=workload, schedule=_BLOCK_MAJOR)
    reference, _ = _workload(name=workload, schedule=_PERIOD_MAJOR)

    assert _count_compiles(
        monkeypatch=monkeypatch, model=model, params=params
    ) == _count_compiles(monkeypatch=monkeypatch, model=reference, params=params)


@pytest.mark.parametrize("budgeted", [False, True], ids=["unbudgeted", "budgeted"])
def test_a_repeated_block_major_solve_compiles_nothing(
    *, monkeypatch: pytest.MonkeyPatch, budgeted: bool
) -> None:
    """Changing only the discount factor at fixed widths reuses all solve programs."""
    model = _long_lived_model(
        schedule=_BLOCK_MAJOR, budget=_long_value_bytes() // 2 if budgeted else None
    )
    changed_params = _LONG_PARAMS | {"discount_factor": 0.9}

    first = _count_compiles(monkeypatch=monkeypatch, model=model, params=_LONG_PARAMS)
    second = _count_compiles(
        monkeypatch=monkeypatch, model=model, params=changed_params
    )

    assert (first > 0, second) == (True, 0)


@pytest.mark.parametrize("budgeted", [False, True], ids=["unbudgeted", "budgeted"])
def test_new_grid_points_reuse_the_block_major_programs(
    *, monkeypatch: pytest.MonkeyPatch, budgeted: bool
) -> None:
    """Points supplied through `params` may change without compiling anything."""
    model = _long_lived_model(
        schedule=_BLOCK_MAJOR,
        budget=_long_value_bytes() // 2 if budgeted else None,
        wealth=IrregSpacedGrid(n_points=int(_LONG_WEALTH.n_points)),
    )
    first, second = (
        _count_compiles(
            monkeypatch=monkeypatch,
            model=model,
            params=_LONG_PARAMS
            | {
                "terminal": {"wealth": {"points": points}},
                "working": _LONG_WORKING_PARAMS | {"wealth": {"points": points}},
            },
        )
        for points in (
            jnp.linspace(0.0, 10.0, int(_LONG_WEALTH.n_points)),
            jnp.linspace(0.0, 12.0, int(_LONG_WEALTH.n_points)),
        )
    )

    assert (first > 0, second) == (True, 0)


def test_component_programs_keep_the_original_type_code() -> None:
    """A component's bound program evaluates its original code at position zero."""
    model, _ = _workload(name="independent_types", schedule=_BLOCK_MAJOR)
    component = block_major.InvariantComponent(state_name="pref_type", start=2, code=2)

    regimes = block_major.component_regimes(regimes=model._regimes, component=component)
    (program,) = core_program_graph(
        kernel=regimes["working"].solution.period_kernels[0]
    ).values()

    assert program.name == "main[pref_type=2]"
    binding = program.invariant_binding
    assert binding is not None
    assert (binding.state_name, binding.start, binding.code, binding.family) == (
        "pref_type",
        0,
        2,
        "main",
    )
    assert regimes["working"].solution._base_state_action_space.states[
        "pref_type"
    ].tolist() == [2]


def _coverage() -> block_major.ComponentCoverage:
    return block_major.ComponentCoverage(
        state_name="pref_type",
        codes=(0, 1, 2),
        entries=frozenset({(0, "working"), (1, "terminal")}),
    )


def test_coverage_is_complete_only_with_every_code() -> None:
    """A manifest missing a code refuses to publish, naming the missing code."""
    coverage = _coverage().with_code(
        code=0, entries=frozenset({(0, "working"), (1, "terminal")})
    )
    coverage = coverage.with_code(
        code=2, entries=frozenset({(0, "working"), (1, "terminal")})
    )

    with pytest.raises(ExecutionPlanningError, match=r"\(1,\)"):
        coverage.fail_if_incomplete()


def test_coverage_refuses_a_repeated_code() -> None:
    """A code is covered at most once."""
    coverage = _coverage().with_code(
        code=1, entries=frozenset({(0, "working"), (1, "terminal")})
    )

    with pytest.raises(ExecutionPlanningError, match="twice"):
        coverage.with_code(code=1, entries=frozenset({(0, "working"), (1, "terminal")}))


def test_coverage_refuses_a_component_missing_an_entry() -> None:
    """Each code must cover exactly the solved domain."""
    with pytest.raises(ExecutionPlanningError, match="terminal"):
        _coverage().with_code(code=0, entries=frozenset({(0, "working")}))


def test_a_block_major_solve_logs_its_retention_record(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """At debug level the solve reports what it retained and moved."""
    model, params = _workload(name="independent_types", schedule=_BLOCK_MAJOR)

    with caplog.at_level(logging.DEBUG, logger="lcm"):
        model.solve(params=params, log_level="debug")

    records = [
        getattr(record, "component_retention_record", None)
        for record in caplog.records
        if hasattr(record, "component_retention_record")
    ]
    assert len(records) == 1
    assert isinstance(records[0], block_major.ComponentRetentionRecord)
    assert records[0].codes == (0, 1, 2)


def _type_free_result(
    *,
    schedule: InvariantBlockSchedule,
    dead: _Dead,
    combined: bool,
    budget: int | None = None,
    axis_widths: Mapping[str, int] = frozendict({}),
    value_storage: Literal["device", "host"] | Path = "device",
) -> SimulationResult:
    """Solve and simulate the unbalanced population of a type-free `dead` model."""
    return _simulated(
        model=_life_cycle_model(
            schedule=schedule,
            budget=budget,
            axis_widths=axis_widths,
            dead=dead,
            value_storage=value_storage,
        ),
        params=life_cycle._params(typed_dead=False),
        initial=life_cycle._initial(),
        combined=combined,
    )


@pytest.mark.parametrize("combined", [True, False], ids=["combined", "split"])
@pytest.mark.parametrize("dead", _TYPE_FREE)
def test_a_type_free_terminal_regime_gives_the_period_major_result(
    *, dead: _Dead, combined: bool
) -> None:
    """Values without a type axis and the panel equal the default schedule's bytes."""
    got = _type_free_result(schedule=_BLOCK_MAJOR, dead=dead, combined=combined)

    _assert_same_result(
        got=got,
        want=_type_free_result(schedule=_PERIOD_MAJOR, dead=dead, combined=combined),
    )
    assert got.solution is not None
    value = got.solution.values[life_cycle._LAST_AGE]["dead"]
    # The trailing axis is the single member's.
    assert value.shape == ((6, 1) if dead == "wealth" else (1,))


@pytest.mark.parametrize("combined", [True, False], ids=["combined", "split"])
def test_a_type_free_terminal_regime_equals_one_that_carries_the_type(
    *, combined: bool
) -> None:
    """Dropping a type the payoff ignores changes neither a value nor an agent.

    The regime that carries the type holds the type-free value once per type, and
    its rows of the panel show the type.
    """
    got, carried = (
        _type_free_result(schedule=_BLOCK_MAJOR, dead=dead, combined=combined)
        for dead in ("wealth", "ignoring")
    )

    pd.testing.assert_frame_equal(
        got.to_dataframe().drop(columns="pref_type"),
        carried.to_dataframe().drop(columns="pref_type"),
        check_exact=True,
    )
    assert got.solution is not None
    assert carried.solution is not None
    for period, regimes in carried.solution.values.items():
        for regime, value in regimes.items():
            free = np.asarray(got.solution.values[period][regime])
            typed = np.asarray(value)
            if regime == "dead":
                assert typed.shape == (life_cycle._N_TYPES, *free.shape)
                free = np.broadcast_to(free, typed.shape)
            assert _leaf_bytes(free) == _leaf_bytes(typed), (period, regime)


def test_values_before_a_type_free_terminal_regime_match_an_enumeration() -> None:
    """Values equal a NumPy enumeration of consumption on the integer wealth grid."""
    n_wealth, last = 11, 3
    model = stage3._sector_model(
        typed_terminal=False, execution_config=_config(schedule=_BLOCK_MAJOR)
    )
    values = _solution(
        model=model, params=stage3._sector_params(typed_terminal=False)
    ).values

    terminal = 0.7 * np.sqrt(1.0 + np.arange(n_wealth))
    np.testing.assert_array_almost_equal(
        values[last]["terminal"][..., 0],
        terminal,
        decimal=test_config.DECIMAL_PRECISION,
    )
    weights = np.asarray(independent_types.TYPE_PARAMS["weight"])
    exponents = np.asarray(independent_types.TYPE_PARAMS["exponent"])
    following = np.broadcast_to(terminal, (2, len(weights), n_wealth))
    for period in reversed(range(last)):
        current = np.empty((2, len(weights), n_wealth))
        for sector, code, wealth in np.ndindex(current.shape):
            consumption = np.arange(wealth + 1)
            utility = (weights[code] + 0.25 * sector) * (
                1.0 + consumption
            ) ** exponents[code]
            current[sector, code, wealth] = np.max(
                utility + 0.9 * following[1 - sector, code, wealth - consumption]
            )
        np.testing.assert_array_almost_equal(
            values[period]["working"][..., 0],
            current,
            decimal=test_config.DECIMAL_PRECISION,
        )
        following = current


@pytest.mark.parametrize("combined", [True, False], ids=["combined", "split"])
@pytest.mark.parametrize("dead", _TYPE_FREE)
def test_a_budget_does_not_change_a_result_with_a_type_free_terminal_regime(
    *, dead: _Dead, combined: bool
) -> None:
    """A budget admits the type-free values beside one code's and changes nothing."""
    budgeted, unbudgeted = (
        _type_free_result(
            schedule=_BLOCK_MAJOR,
            dead=dead,
            combined=combined,
            budget=budget,
            axis_widths=_FIXED_WIDTHS,
        )
        for budget in (2**30, None)
    )

    _assert_same_result(got=budgeted, want=unbudgeted)


@pytest.mark.parametrize("storage", ["host", "disk"])
@pytest.mark.parametrize("dead", _TYPE_FREE)
def test_storage_does_not_change_a_result_with_a_type_free_terminal_regime(
    *, dead: _Dead, storage: Literal["host", "disk"], tmp_path: Path
) -> None:
    """Host copies and the archive hold the type-free value once, unchanged."""
    archives = tmp_path / "values"
    archives.mkdir()
    want = _type_free_result(schedule=_BLOCK_MAJOR, dead=dead, combined=True)
    got = _type_free_result(
        schedule=_BLOCK_MAJOR,
        dead=dead,
        combined=True,
        value_storage=archives if storage == "disk" else storage,
    )

    _assert_same_result(got=got, want=want)
    assert isinstance(got.solution, SolutionResult)
    assert want.solution is not None
    loaded = load_solution(path=got.solution.save(path=tmp_path / "saved"))
    _assert_value_bytes_equal(
        got=loaded.values, want=want.solution.values, ordered=False
    )


@pytest.mark.parametrize("dead", _TYPE_FREE)
def test_component_jobs_with_a_type_free_terminal_regime_give_the_whole_result(
    *, dead: _Dead, tmp_path: Path
) -> None:
    """Jobs that each solve some types collect to the single-process result."""
    model = _life_cycle_model(schedule=_BLOCK_MAJOR, dead=dead)
    params = life_cycle._params(typed_dead=False)
    initial = life_cycle._initial()
    directory = tmp_path / "jobs"
    plan = plan_component_jobs(
        model=model,
        params=params,
        directory=directory,
        n_jobs=2,
        initial_conditions=initial,
        seed=7,
    )
    for job in range(len(plan.jobs)):
        run_component_job(
            model=model,
            params=params,
            directory=directory,
            job=job,
            initial_conditions=initial,
            log_level="off",
        )

    collected = collect_component_jobs(
        model=model, params=params, directory=directory, log_level="off"
    )

    want = _type_free_result(schedule=_BLOCK_MAJOR, dead=dead, combined=True)
    assert collected.simulation is not None
    life_cycle._assert_panels_identical(got=collected.simulation, want=want)
    assert want.solution is not None
    _assert_value_bytes_equal(got=collected.solution.values, want=want.solution.values)


@pytest.mark.parametrize("combined", [True, False], ids=["combined", "split"])
def test_agents_that_start_in_a_type_free_terminal_regime_keep_their_rows(
    *, combined: bool
) -> None:
    """Agents who start dead hold no type and appear as under the default schedule."""
    initial = life_cycle._initial()
    dead_rows = [1, 4, 9]
    initial["regime_id"][dead_rows] = int(life_cycle._RegimeId.dead)
    initial["pref_type"][dead_rows] = 7
    got, want = (
        _simulated(
            model=_life_cycle_model(
                schedule=schedule, dead="wealth", starts=("work", "dead")
            ),
            params=life_cycle._params(typed_dead=False),
            initial=initial,
            combined=combined,
        )
        for schedule in (_BLOCK_MAJOR, _PERIOD_MAJOR)
    )

    _assert_same_result(got=got, want=want)


def test_a_type_free_terminal_regime_is_counted_once_in_the_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The infinite values of the shared regime are not multiplied by the types."""
    messages = {}
    for schedule in (_BLOCK_MAJOR, _PERIOD_MAJOR):
        caplog.clear()
        _life_cycle_model(schedule=schedule, dead="infinite").solve(
            params=life_cycle._params(typed_dead=False), log_level="warning"
        )
        messages[schedule] = sorted(
            message
            for record in caplog.records
            if "Inf in V_arr" in (message := record.getMessage())
        )

    dead = [message for message in messages[_BLOCK_MAJOR] if "'dead'" in message]
    assert dead
    assert all(message.startswith("Inf in V_arr for 1 other") for message in dead)
    assert messages[_BLOCK_MAJOR] == messages[_PERIOD_MAJOR]


def _type_free_bequest_f(*, wealth: ContinuousState) -> FloatND:
    return 0.7 * jnp.log(1.0 + wealth)


def _type_free_bequest_m(*, wealth: ContinuousState) -> FloatND:
    return 0.4 * jnp.sqrt(1.0 + wealth)


def test_a_household_with_type_free_terminal_values_gives_the_same_result() -> None:
    """Each member's value and the panel equal the default schedule's bytes."""
    n_types = life_cycle._N_TYPES
    results = {}
    for schedule in (_BLOCK_MAJOR, _PERIOD_MAJOR):
        carried = stage3._household_model(execution_config=ExecutionConfig())
        model = Model(
            edges=carried.edges,
            regimes={
                "working": carried.user_regimes["working"],
                "terminal": Regime(
                    states={"wealth": LinSpacedGrid(start=0, stop=10, n_points=11)},
                    functions={
                        "utility": CollectiveUtility(
                            utilities={
                                "m": _type_free_bequest_m,
                                "f": _type_free_bequest_f,
                            },
                            tie_order=("f", "m"),
                        )
                    },
                ),
            },
            ages=carried.ages,
            regime_id_class=stage3._RegimeId,
            initial_nodes={0: "working"},
            execution_config=_config(schedule=schedule),
        )
        results[schedule] = _simulate(
            model=model,
            params={"discount_factor": 0.9},
            initial={
                "regime_id": np.zeros(2 * n_types, dtype=np.int32),
                "age": np.zeros(2 * n_types),
                "wealth": np.linspace(1.0, 9.0, 2 * n_types),
                "pref_type": np.arange(2 * n_types, dtype=np.int32) % n_types,
            },
            solution=None,
        )

    _assert_same_result(got=results[_BLOCK_MAJOR], want=results[_PERIOD_MAJOR])
    solution = results[_BLOCK_MAJOR].solution
    assert solution is not None
    wealth = np.arange(11)
    np.testing.assert_array_almost_equal(
        solution.values[3]["terminal"],
        np.stack([0.7 * np.log(1.0 + wealth), 0.4 * np.sqrt(1.0 + wealth)], axis=-1),
        decimal=test_config.DECIMAL_PRECISION,
    )


@categorical(ordered=False)
class _LandingRegimeId:
    work: ScalarInt
    choice: ScalarInt
    outside: ScalarInt


@categorical(ordered=False)
class _TwoTypes:
    low: ScalarInt
    high: ScalarInt


def _type_flow(*, pref_type: DiscreteState) -> FloatND:
    return 1.0 * pref_type


def _stay_payoff() -> FloatND:
    return jnp.asarray(1.5)


def _outside_payoff(*, pref_type: DiscreteState) -> FloatND:
    return 1.0 + pref_type


def _project_low() -> ScalarInt:
    return jnp.asarray(_TwoTypes.low, dtype=jnp.int32)


def _landing_model(
    *, schedule: InvariantBlockSchedule | None, outside_stage: Literal["early", "late"]
) -> Model:
    """Two periods of work, then a type-free choice to stay or leave as a low type.

    `choice` and `outside` have no edges, so both are terminal. `choice` compares
    1.5 with the value of `outside` for the low type, whatever type the agent had.
    """
    pref_type = {"pref_type": DiscreteGrid(category_class=_TwoTypes)}
    early = ("choice", "outside") if outside_stage == "early" else ("choice",)
    late = ("work",) if outside_stage == "early" else ("work", "outside")
    return Model(
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        stages=(("early", early), ("late", late)),
        regimes={
            "work": Regime(
                states=pref_type,
                state_transitions={"pref_type": fixed_transition("pref_type")},
                functions={"utility": _type_flow},
            ),
            "choice": Regime(
                functions={"utility": _stay_payoff},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(
                            regime="outside", projection={"pref_type": _project_low}
                        )
                    },
                    rule=PCOnActions(),
                ),
            ),
            "outside": Regime(states=pref_type, functions={"utility": _outside_payoff}),
        },
        regime_id_class=_LandingRegimeId,
        initial_nodes={0: "work"},
        edges={"work": {"work": 0, "choice": 1}},
        execution_config=_config(schedule=schedule),
    )


_LANDING_INITIAL = frozendict(
    {
        "age": np.zeros(2),
        "pref_type": np.asarray([0, 1], dtype=np.int32),
        "regime_id": np.zeros(2, dtype=np.int32),
    }
)


def test_a_type_free_terminal_regime_that_reads_a_typed_value_is_refused() -> None:
    """A stored value read across types is not available while one type is solved."""
    with pytest.raises(
        ExecutionPlanningError,
        match=r"'pref_type'.*'choice' reads the value of 'outside'",
    ):
        _landing_model(schedule=_BLOCK_MAJOR, outside_stage="late")


@categorical(ordered=False)
class _OnwardRegimeId:
    work: ScalarInt
    choice: ScalarInt
    outside: ScalarInt
    end: ScalarInt


def _onward_model(schedule: InvariantBlockSchedule) -> Model:
    """`choice` leads to `outside` in its own stage, which reads the value of `end`."""
    pref_type = {"pref_type": DiscreteGrid(category_class=_TwoTypes)}
    keep = {"pref_type": fixed_transition("pref_type")}
    solver = FactoredGridSearch()
    return Model(
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        stages=(("early", ("choice", "outside")), ("late", ("work", "end"))),
        regimes={
            "work": Regime(
                states=pref_type,
                state_transitions=keep,
                functions={"utility": _type_flow},
                solver=solver,
            ),
            "choice": Regime(
                functions={"utility": _stay_payoff},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(
                            regime="outside", projection={"pref_type": _project_low}
                        )
                    },
                    rule=PCOnActions(),
                ),
                solver=solver,
            ),
            "outside": Regime(
                states=pref_type,
                state_transitions=keep,
                functions={"utility": _outside_payoff},
                solver=solver,
            ),
            "end": Regime(
                states=pref_type, functions={"utility": _outside_payoff}, solver=solver
            ),
        },
        regime_id_class=_OnwardRegimeId,
        initial_nodes={0: "work"},
        edges={"work": {"choice": 0}, "outside": {"end": 1}},
        execution_config=_config(schedule=schedule),
    )


def test_a_destination_that_reads_a_typed_value_is_refused() -> None:
    """The next regime of a destination in the same stage is read across types too."""
    with pytest.raises(
        ExecutionPlanningError, match=r"'choice' reads the value of 'end'"
    ):
        _onward_model(_BLOCK_MAJOR)


def test_a_destination_reads_the_projected_type_under_the_default_schedule() -> None:
    """Every type leaves as the low type, for 1 in each of the two stages.

    `choice` is therefore worth 2. With discount factor 0.5 between periods, `work`
    is worth `k + 1`.
    """
    got = _simulate(
        model=_onward_model(_PERIOD_MAJOR),
        params={"discount_factor": 0.5},
        initial=_LANDING_INITIAL,
        solution=None,
    )

    assert isinstance(got.solution, SolutionResult)
    values = got.solution.values
    assert float(values[2]["choice"][0]) == 2.0
    assert np.asarray(values[1]["work"])[:, 0].tolist() == [1.0, 2.0]


@pytest.mark.parametrize(
    ("schedule", "outside_stage"),
    [
        (_BLOCK_MAJOR, "early"),
        (_PERIOD_MAJOR, "early"),
        (_PERIOD_MAJOR, "late"),
        (None, "late"),
    ],
)
def test_a_type_free_terminal_regime_prices_the_projected_type(
    *,
    schedule: InvariantBlockSchedule | None,
    outside_stage: Literal["early", "late"],
) -> None:
    """Every type stays for 1.5, since leaving as the low type pays 1.

    With discount factor 0.5, type `k` has value `k + 0.75` in the second period
    of work and `k + 0.5 * (k + 0.75)` in the first.
    """
    model = _landing_model(schedule=schedule, outside_stage=outside_stage)
    got = _simulate(
        model=model,
        params={"discount_factor": 0.5},
        initial=_LANDING_INITIAL,
        solution=None,
    )

    assert isinstance(got.solution, SolutionResult)
    values = {
        (step, regime): np.asarray(value)[..., 0].tolist()
        for step, regimes in got.solution.values.items()
        for regime, value in regimes.items()
        if regime != "outside"
    }
    assert sorted(values.items()) == [
        ((1, "work"), [0.375, 1.875]),
        ((3, "work"), [0.75, 1.75]),
        ((4, "choice"), 1.5),
    ]
    frame = got.to_dataframe()
    last = frame[frame["regime_name"] == "choice"]
    assert last["value"].tolist() == [1.5, 1.5]


@categorical(ordered=False)
class _TypedLandingRegimeId:
    work: ScalarInt
    choice: ScalarInt
    outside: ScalarInt


def _typed_stay_payoff(*, pref_type: DiscreteState) -> FloatND:
    return 1.5 + 0.25 * pref_type


def _project_same(*, pref_type: DiscreteState) -> ScalarInt:
    return pref_type


def _project_other(*, pref_type: DiscreteState) -> ScalarInt:
    return 1 - pref_type


def _typed_choice_model(
    *,
    schedule: InvariantBlockSchedule,
    project: Callable[..., ScalarInt] = _project_same,
    budget: int | None = None,
) -> Model:
    """Work, then a choice that carries the type to stay or to leave.

    `choice` compares `1.5 + 0.25 k` with the value `1 + k'` of `outside`, where
    the projection sets the type `k'`. Both are terminal.
    """
    pref_type = {"pref_type": DiscreteGrid(category_class=_TwoTypes)}
    return Model(
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        stages=(("early", ("choice", "outside")), ("late", ("work",))),
        regimes={
            "work": Regime(
                states=pref_type,
                state_transitions={"pref_type": fixed_transition("pref_type")},
                functions={"utility": _type_flow},
            ),
            "choice": Regime(
                states=pref_type,
                functions={"utility": _typed_stay_payoff},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(
                            regime="outside", projection={"pref_type": project}
                        )
                    },
                    rule=PCOnActions(),
                ),
            ),
            "outside": Regime(states=pref_type, functions={"utility": _outside_payoff}),
        },
        regime_id_class=_TypedLandingRegimeId,
        initial_nodes={0: "work"},
        edges={"work": {"work": 0, "choice": 1}},
        execution_config=_config(schedule=schedule, budget=budget),
    )


@pytest.mark.parametrize("budget", [None, 10**8], ids=["unbudgeted", "budgeted"])
@pytest.mark.parametrize(
    ("project", "want"),
    [
        (_project_same, [1.5, 2.0]),
        (_project_low, [1.5, 1.75]),
        (_project_other, [2.0, 1.75]),
    ],
)
def test_a_terminal_composition_action_that_carries_the_type(
    *, project: Callable[..., ScalarInt], want: list[float], budget: int | None
) -> None:
    """The value is the larger of `1.5 + 0.25 k` and `1 + k'`, by hand.

    With discount factor 0.5, type `k` has value `k + 0.5 * choice` in the second
    period of work. Values and panel equal the default schedule's bytes.
    """
    got, default = (
        _simulate(
            model=_typed_choice_model(
                schedule=schedule, project=project, budget=budget
            ),
            params={"discount_factor": 0.5},
            initial=_LANDING_INITIAL,
            solution=None,
        )
        for schedule in (_BLOCK_MAJOR, _PERIOD_MAJOR)
    )

    assert isinstance(got.solution, SolutionResult)
    values = got.solution.values
    assert np.asarray(values[4]["choice"]).ravel().tolist() == want
    assert np.asarray(values[3]["work"]).ravel().tolist() == [
        0.5 * want[0],
        1.0 + 0.5 * want[1],
    ]
    _assert_same_result(got=got, want=default)


def test_a_terminal_composition_action_compiles_no_program_per_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every code reuses the composition programs the first code compiled."""
    block, period = (
        _count_compiles(
            monkeypatch=monkeypatch,
            model=_typed_choice_model(schedule=schedule),
            params={"discount_factor": 0.5},
        )
        for schedule in (_BLOCK_MAJOR, _PERIOD_MAJOR)
    )

    assert block == period


def _member_flow(*, consumption: ContinuousAction, member: DiscreteState) -> FloatND:
    return (1.0 + member) * jnp.log(1.0 + consumption)


def _member_model(*, schedule: InvariantBlockSchedule | None) -> Model:
    """The enumerated consumption problem with the blocked state named `member`."""
    wealth = LinSpacedGrid(start=0, stop=4, n_points=5)
    return Model(
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regimes={
            "work": Regime(
                states={
                    "wealth": wealth,
                    "member": DiscreteGrid(category_class=_TwoTypes),
                },
                state_transitions={
                    "wealth": _long_next_wealth,
                    "member": fixed_transition("member"),
                },
                actions={"consumption": wealth},
                functions={"utility": _member_flow},
                constraints={"affordable": _long_affordable},
            ),
            "dead": Regime(
                states={"wealth": wealth},
                functions={"utility": _type_free_bequest_m},
            ),
        },
        regime_id_class=life_cycle._RegimeId,
        initial_nodes={0: "work"},
        edges={"work": {"work": 0, "dead": 1}},
        execution_config=ExecutionConfig(
            invariant_block_widths={} if schedule is None else {"member": 1},
            invariant_block_schedule=_PERIOD_MAJOR if schedule is None else schedule,
        ),
    )


@pytest.mark.parametrize("schedule", [_BLOCK_MAJOR, _PERIOD_MAJOR, None])
def test_a_blocked_state_may_be_named_member(
    schedule: InvariantBlockSchedule | None,
) -> None:
    """A state named like the last axis of a value is solved and simulated as any."""
    got = _simulate(
        model=_member_model(schedule=schedule),
        params={"discount_factor": 0.9},
        initial={
            "age": np.zeros(4),
            "wealth": np.asarray([1.0, 2.0, 3.0, 4.0]),
            "member": np.asarray([0, 1, 0, 1], dtype=np.int32),
            "regime_id": np.zeros(4, dtype=np.int32),
        },
        solution=None,
    )

    following = np.broadcast_to(0.4 * np.sqrt(1.0 + np.arange(5)), (2, 5))
    expected = {(2, "dead"): following[0]}
    for period in (1, 0):
        current = np.empty((2, 5))
        for code, wealth in np.ndindex(current.shape):
            consumption = np.arange(wealth + 1)
            current[code, wealth] = np.max(
                (1.0 + code) * np.log(1.0 + consumption)
                + 0.9 * following[code, wealth - consumption]
            )
        expected[period, "work"] = following = current
    assert isinstance(got.solution, SolutionResult)
    assert {
        (step, regime)
        for step, regimes in got.solution.values.items()
        for regime in regimes
    } == set(expected)
    for (step, regime), want in expected.items():
        np.testing.assert_array_almost_equal(
            got.solution.values[step][regime][..., 0],
            want,
            decimal=test_config.DECIMAL_PRECISION,
        )
    first = got.to_dataframe().query("period == 0")
    np.testing.assert_array_almost_equal(
        first["value"],
        [
            expected[0, "work"][code, wealth]
            for code, wealth in ((0, 1), (1, 2), (0, 3), (1, 4))
        ],
        decimal=test_config.DECIMAL_PRECISION,
    )
