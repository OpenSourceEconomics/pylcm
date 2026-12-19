"""A discrete sharded state may be dropped from regimes whose DAG never reads it.

Sharding spreads a discrete state's grid axis over devices, and only the regimes
that carry the state need that axis. A regime that prunes the state runs on a
single device; the regimes that retain it keep their sharded submesh, and values
crossing between the two placements move through the ordinary transfer
catalogue. Whether a regime prunes the state is a property of that regime's own
DAG, so the state may be dropped from a non-terminal regime just as from a
terminal one.

Both directions are covered: a state read in the early regimes and dropped by
the later ones, and the mirror where only a later regime reads it while an
earlier one enters it through a target-keyed law. So are regimes with no grid of
their own to stream, which read a value placed on other devices all the same.

The placement witnesses run in a four-CPU-device child process, because the
placement under test only exists where several devices do, and a topology is
pinned before JAX initializes a backend. The refusals need no particular
topology and run in the test process itself.
"""

import json
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, Unpack

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

import tests.conftest
from _lcm.execution.output_layout import PlannedCore
from lcm import (
    AgeGrid,
    DiscreteGrid,
    LinSpacedGrid,
    Model,
    Regime,
    StochasticTransition,
    categorical,
    fixed_transition,
)
from lcm.exceptions import ExecutionPlanningError
from lcm.execution import ExecutionConfig
from lcm.regime import (
    ActionEntry,
    ConstraintEntry,
    FunctionEntry,
    StateEntry,
    StateTransitionEntry,
)
from lcm.result import SimulationResult
from lcm.solver_api import SolutionResult
from lcm.typing import (
    ActionName,
    BoolND,
    ContinuousAction,
    ContinuousState,
    DiscreteState,
    FloatND,
    FunctionName,
    RegimeName,
    ScalarInt,
    StateName,
)
from tests.conftest import AttachResolvedOutputLayoutKwargs

_REPO_ROOT = Path(__file__).parent.parent

#: Extent of the sharded `kind` grid, and so the mesh a retaining regime takes.
_KIND_EXTENT = 3

#: Devices the child process runs on: one full `kind` mesh plus one spare.
_N_DEVICES = 4


@categorical(ordered=False)
class _RegimeId:
    working: ScalarInt
    retired: ScalarInt
    dead: ScalarInt


@categorical(ordered=False)
class _Kind:
    low: ScalarInt
    middle: ScalarInt
    high: ScalarInt


_WEALTH = LinSpacedGrid(start=1.0, stop=100.0, n_points=6)
_CONSUMPTION = LinSpacedGrid(start=0.1, stop=10.0, n_points=4)
_PARAMS = {"discount_factor": 0.95}
_INITIAL_CONDITIONS = {
    "age": jnp.zeros(4),
    "wealth": jnp.asarray([20.0, 40.0, 60.0, 80.0]),
    "kind": jnp.asarray([0, 1, 2, 1], dtype=jnp.int32),
    "regime_id": jnp.full(4, _RegimeId.working),
}


def _next_wealth(*, wealth: ContinuousState, consumption: ContinuousAction) -> FloatND:
    return wealth - consumption


def _utility_of_consumption(consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _utility_by_kind(*, consumption: ContinuousAction, kind: DiscreteState) -> FloatND:
    return jnp.log(consumption) * (1.0 + 0.1 * kind)


def _bequest_utility(wealth: ContinuousState) -> FloatND:
    return jnp.log(wealth)


def _positive_bequest_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> BoolND:
    # The simulation must stay inside the logarithmic bequest's domain.
    return consumption < wealth


def _entry_kind(wealth: ContinuousState) -> FloatND:
    """Probabilities over `_Kind`, richer entrants arriving in higher categories."""
    high = jnp.clip(wealth / 100.0, 0.0, 1.0)
    return jnp.stack([1.0 - high, 0.5 * high, 0.5 * high], axis=-1)


_EDGES = {"working": {"working": 0, "retired": 1}, "retired": {"dead": 2}}


class RegimeSpec(TypedDict, total=False):
    states: Mapping[StateName, StateEntry]
    actions: Mapping[ActionName, ActionEntry]
    functions: Mapping[FunctionName, FunctionEntry]
    constraints: Mapping[FunctionName, ConstraintEntry]
    state_transitions: Mapping[StateName, StateTransitionEntry]


class ExecutionKwargs(TypedDict):
    devices: tuple[int, ...]
    simulation_sharding: NotRequired[Literal["legacy", "agents"]]
    axis_widths: NotRequired[Mapping[str, int]]


type TransferKindLabel = str


class PlacementReport(TypedDict, total=False):
    pruned_variables: dict[RegimeName, list[StateName]]
    devices: dict[RegimeName, list[int]]
    value_shapes: dict[RegimeName, list[int]]
    reference_shapes: dict[RegimeName, list[int]]
    solution_matches_reference: bool
    solution_mismatches: list[str]
    transfers: dict[RegimeName, str]
    _solution: SolutionResult
    _reference_solution: SolutionResult
    simulation_matches_reference: bool
    simulation_mismatch: str
    transfer_from_pruning_regime: TransferKindLabel
    transfer_from_retaining_regime: TransferKindLabel
    save_load_round_trips: bool


def _working(**overrides: Unpack[RegimeSpec]) -> Regime:
    spec: RegimeSpec = {
        "states": {"wealth": _WEALTH},
        "actions": {"consumption": _CONSUMPTION},
        "functions": {"utility": _utility_of_consumption},
        "constraints": {"positive_bequest_wealth": _positive_bequest_wealth},
        "state_transitions": {"wealth": _next_wealth},
    }
    spec.update(overrides)
    return Regime(**spec)


def _retired(**overrides: Unpack[RegimeSpec]) -> Regime:
    spec: RegimeSpec = {
        "states": {"wealth": _WEALTH},
        "actions": {"consumption": _CONSUMPTION},
        "functions": {"utility": _utility_of_consumption},
        "constraints": {"positive_bequest_wealth": _positive_bequest_wealth},
        "state_transitions": {"wealth": _next_wealth},
    }
    spec.update(overrides)
    return Regime(**spec)


def _dead() -> Regime:
    return Regime(
        states={"wealth": _WEALTH},
        functions={"utility": _bequest_utility},
    )


def _build(
    *,
    regimes: dict[RegimeName, Regime],
    sharded: tuple[StateName, ...],
    **config: Unpack[ExecutionKwargs],
) -> Model:
    """Build the three-regime model on a fixed device set and grid vocabulary."""
    return Model(
        regimes=regimes,
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_RegimeId,
        execution_config=ExecutionConfig(sharded_states=sharded, **config),
        states={"kind": DiscreteGrid(category_class=_Kind)},
        initial_nodes={0: "working"},
        edges=_EDGES,
    )


def forward_model(*, devices: tuple[int, ...], sharded: tuple[StateName, ...]) -> Model:
    """`kind` read by the working regime and dropped by every later regime."""
    return _build(
        regimes={
            "working": _working(
                functions={"utility": _utility_by_kind},
                state_transitions={
                    "wealth": _next_wealth,
                    "kind": {"working": fixed_transition("kind")},
                },
            ),
            "retired": _retired(),
            "dead": _dead(),
        },
        sharded=sharded,
        devices=devices,
    )


def mirror_model(*, devices: tuple[int, ...], sharded: tuple[StateName, ...]) -> Model:
    """`kind` read only by the retirement regime, which the working regime enters."""
    return Model(
        regimes={
            "working": _working(),
            "retired": _retired(functions={"utility": _utility_by_kind}),
            "dead": _dead(),
        },
        states={"kind": DiscreteGrid(category_class=_Kind)},
        state_transitions={"kind": {"retired": StochasticTransition(func=_entry_kind)}},
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_RegimeId,
        execution_config=ExecutionConfig(devices=devices, sharded_states=sharded),
        initial_nodes={0: "working"},
        edges=_EDGES,
    )


def _utility_of_kind(kind: DiscreteState) -> FloatND:
    return 1.0 + 0.1 * kind


def _no_utility() -> FloatND:
    return jnp.asarray(0.5)


def _middle_kind() -> ScalarInt:
    return jnp.asarray(_Kind.middle)


def stateless_model(
    *, devices: tuple[int, ...], sharded: tuple[StateName, ...]
) -> Model:
    """Regimes without a state or action of their own around a `kind`-only regime.

    The working regime prunes `kind` and enters it into the retirement regime,
    whose only state is `kind` and which has no action; the dead regime prunes it.
    No regime has a grid of its own to stream.
    """
    return Model(
        regimes={
            "working": Regime(functions={"utility": _no_utility}),
            "retired": Regime(functions={"utility": _utility_of_kind}),
            "dead": Regime(functions={"utility": _no_utility}),
        },
        states={"kind": DiscreteGrid(category_class=_Kind)},
        state_transitions={"kind": {"retired": _middle_kind}},
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_RegimeId,
        execution_config=ExecutionConfig(devices=devices, sharded_states=sharded),
        initial_nodes={0: "working"},
        edges=_EDGES,
    )


def build_unread_sharded_state() -> Model:
    """Build a model naming a sharded state no regime's DAG reads."""
    return _build(
        regimes={"working": _working(), "retired": _retired(), "dead": _dead()},
        sharded=("kind",),
        devices=(0,),
    )


def _utility_with_assets(
    *, consumption: ContinuousAction, assets: ContinuousState
) -> FloatND:
    return jnp.log(consumption) + 0.01 * assets


def build_pruned_continuous_sharded_state() -> Model:
    """Build a model sharding a continuous state one regime prunes."""
    assets = LinSpacedGrid(start=1.0, stop=50.0, n_points=4)
    return Model(
        regimes={
            "working": _working(
                functions={"utility": _utility_with_assets},
                state_transitions={
                    "wealth": _next_wealth,
                    "assets": {"working": fixed_transition("assets")},
                },
            ),
            "retired": _retired(),
            "dead": _dead(),
        },
        states={"assets": assets},
        ages=AgeGrid(start=0, inclusive_stop=3, step="Y"),
        regime_id_class=_RegimeId,
        execution_config=ExecutionConfig(devices=(0,), sharded_states=("assets",)),
        initial_nodes={0: "working"},
        edges=_EDGES,
    )


def _solve_and_compare(
    *, model: Model, reference: Model, decimal: int
) -> PlacementReport:
    """Solve both models and report placement, shapes and agreement."""
    from _lcm.solution import backward_induction  # noqa: PLC0415

    captured: list[PlannedCore] = []
    original = backward_induction._attach_resolved_output_layout

    def capture(**kwargs: Unpack[AttachResolvedOutputLayoutKwargs]) -> PlannedCore:
        core = original(**kwargs)
        captured.append(core)
        return core

    with pytest.MonkeyPatch.context() as probe:
        probe.setattr(
            backward_induction, "_attach_resolved_output_layout", capture, raising=True
        )
        solution = model.solve(params=_PARAMS, log_level="off")
    reference_solution = reference.solve(params=_PARAMS, log_level="off")

    devices: dict[RegimeName, list[int]] = {}
    value_shapes: dict[RegimeName, list[int]] = {}
    reference_shapes: dict[RegimeName, list[int]] = {}
    mismatches: list[str] = []
    for period, values in solution.values.items():
        for regime_name, value in values.items():
            devices[regime_name] = sorted(
                device.id for device in value.sharding.device_set
            )
            value_shapes[regime_name] = list(value.shape)
            expected = np.asarray(reference_solution.values[period][regime_name])
            reference_shapes[regime_name] = list(expected.shape)
            try:
                np.testing.assert_array_almost_equal(
                    np.asarray(value), expected, decimal=decimal
                )
            except AssertionError as mismatch:
                mismatches.append(f"period {period}, {regime_name}: {mismatch}")
    transfers = {
        transfer.target.regime: str(transfer.kind)
        for core in captured
        for transfer in core.input_transfer_plan
    }
    return {
        "pruned_variables": {
            name: sorted(pruned) for name, pruned in model.pruned_variables.items()
        },
        "devices": devices,
        "value_shapes": value_shapes,
        "reference_shapes": reference_shapes,
        "solution_matches_reference": not mismatches,
        "solution_mismatches": mismatches,
        "transfers": transfers,
        "_solution": solution,
        "_reference_solution": reference_solution,
    }


def _simulations_agree(
    *,
    model: Model,
    solution: SolutionResult,
    reference: Model,
    reference_solution: SolutionResult,
    decimal: int,
) -> tuple[str, SimulationResult]:
    """Simulate both models from the same conditions and compare their frames.

    Returns:
        Tuple of the mismatch report — empty when the frames agree — and the
        simulation result of the model under test.

    """
    result = model.simulate(
        params=_PARAMS,
        initial_conditions=_INITIAL_CONDITIONS,
        solution=solution,
        log_level="off",
        seed=42,
    )
    expected = reference.simulate(
        params=_PARAMS,
        initial_conditions=_INITIAL_CONDITIONS,
        solution=reference_solution,
        log_level="off",
        seed=42,
    )
    tolerance = 10.0**-decimal
    try:
        pd.testing.assert_frame_equal(
            result.to_dataframe(use_categorical_codes=True),
            expected.to_dataframe(use_categorical_codes=True),
            rtol=tolerance,
            atol=tolerance,
        )
    except AssertionError as mismatch:
        return str(mismatch), result
    return "", result


def report_forward(*, decimal: int) -> PlacementReport:
    """Report the forward model's placement, values, transfers and persistence."""
    import tempfile  # noqa: PLC0415

    from lcm.result import SimulationResult  # noqa: PLC0415

    model = forward_model(devices=tuple(range(_N_DEVICES)), sharded=("kind",))
    reference = forward_model(devices=(0,), sharded=())
    report = _solve_and_compare(model=model, reference=reference, decimal=decimal)
    mismatch, result = _simulations_agree(
        model=model,
        solution=report.pop("_solution"),
        reference=reference,
        reference_solution=report.pop("_reference_solution"),
        decimal=decimal,
    )
    report["simulation_matches_reference"] = not mismatch
    report["simulation_mismatch"] = mismatch
    report["transfer_from_pruning_regime"] = report["transfers"]["retired"]
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "result"
        result.save(directory=target)
        reloaded = SimulationResult.load(directory=target)
        report["save_load_round_trips"] = reloaded.to_dataframe(
            use_categorical_codes=True
        ).equals(result.to_dataframe(use_categorical_codes=True))
    return report


def report_mirror(*, decimal: int) -> PlacementReport:
    """Report the mirror model's placement, values and transfers."""
    model = mirror_model(devices=tuple(range(_N_DEVICES)), sharded=("kind",))
    reference = mirror_model(devices=(0,), sharded=())
    report = _solve_and_compare(model=model, reference=reference, decimal=decimal)
    mismatch, _ = _simulations_agree(
        model=model,
        solution=report.pop("_solution"),
        reference=reference,
        reference_solution=report.pop("_reference_solution"),
        decimal=decimal,
    )
    report["simulation_matches_reference"] = not mismatch
    report["simulation_mismatch"] = mismatch
    report["transfer_from_retaining_regime"] = report["transfers"]["retired"]
    return report


def report_stateless(*, decimal: int) -> PlacementReport:
    """Report the stateless model's placement and values against one device."""
    report = _solve_and_compare(
        model=stateless_model(devices=tuple(range(_N_DEVICES)), sharded=("kind",)),
        reference=stateless_model(devices=(0,), sharded=()),
        decimal=decimal,
    )
    del report["_solution"], report["_reference_solution"]
    return report


def report_agent_sharded(*, decimal: int) -> PlacementReport:
    """Report the forward model simulated with agents spread over every device."""
    model = _build(
        regimes={
            "working": _working(
                functions={"utility": _utility_by_kind},
                state_transitions={
                    "wealth": _next_wealth,
                    "kind": {"working": fixed_transition("kind")},
                },
            ),
            "retired": _retired(),
            "dead": _dead(),
        },
        sharded=("kind",),
        devices=tuple(range(_N_DEVICES)),
        simulation_sharding="agents",
        axis_widths={"agent": _N_DEVICES},
    )
    reference = forward_model(devices=(0,), sharded=())
    mismatch, _ = _simulations_agree(
        model=model,
        solution=model.solve(params=_PARAMS, log_level="off"),
        reference=reference,
        reference_solution=reference.solve(params=_PARAMS, log_level="off"),
        decimal=decimal,
    )
    return {
        "simulation_matches_reference": not mismatch,
        "simulation_mismatch": mismatch,
    }


def _run_in_four_device_process(*, entry_point: str) -> PlacementReport:
    """Run one module-level report function on four CPU devices and return it.

    The child carries this run's float policy — `jax_enable_x64`, the matmul
    precision and the matching `DECIMAL_PRECISION` — because a topology pin
    needs a fresh process and a fresh process reads none of pytest's options.

    Args:
        entry_point: Name of a function in this module taking the tolerance in
            decimals and returning a JSON-serializable mapping.

    Returns:
        Dictionary of the report the child process produced.

    """
    code = (
        "import json, sys; import jax; "
        f"jax.config.update('jax_num_cpu_devices', {_N_DEVICES}); "
        "jax.config.update('jax_platform_name', 'cpu'); "
        f"jax.config.update('jax_enable_x64', {tests.conftest.X64_ENABLED!r}); "
        "jax.config.update('jax_default_matmul_precision', 'highest'); "
        "from tests.test_sharded_state_pruned_from_regimes import "
        f"{entry_point} as entry; "
        "sys.stdout.write('@@' + json.dumps("
        f"entry(decimal={tests.conftest.DECIMAL_PRECISION!r})) + '@@')"
    )
    completed = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=_REPO_ROOT,
    )
    assert completed.returncode == 0, completed.stderr
    _, _, rest = completed.stdout.partition("@@")
    payload, _, _ = rest.partition("@@")
    assert payload, completed.stdout
    return json.loads(payload)


@pytest.fixture(scope="module")
def forward() -> PlacementReport:
    """Return the forward model's report from one four-device child process."""
    return _run_in_four_device_process(entry_point="report_forward")


@pytest.fixture(scope="module")
def mirror() -> PlacementReport:
    """Return the mirror model's report from one four-device child process."""
    return _run_in_four_device_process(entry_point="report_mirror")


@pytest.fixture(scope="module")
def agent_sharded() -> PlacementReport:
    """Return the agent-sharded report from one four-device child process."""
    return _run_in_four_device_process(entry_point="report_agent_sharded")


def test_a_non_terminal_regime_may_prune_a_sharded_state(
    forward: PlacementReport,
) -> None:
    """The retirement regime drops the sharded state its DAG never reads."""
    assert forward["pruned_variables"]["retired"] == ["kind"]


def test_a_reading_regime_keeps_the_sharded_state(forward: PlacementReport) -> None:
    """The working regime, which reads the state, retains it."""
    assert forward["pruned_variables"]["working"] == []


def test_a_retaining_regime_takes_one_device_per_category(
    forward: PlacementReport,
) -> None:
    """The regime carrying the state runs on one device per grid point."""
    assert forward["devices"]["working"] == list(range(_KIND_EXTENT))


def test_a_pruning_non_terminal_regime_runs_on_one_device(
    forward: PlacementReport,
) -> None:
    """The regime without the axis is placed as a single-device regime."""
    assert len(forward["devices"]["retired"]) == 1


def test_a_pruning_regimes_value_has_the_unsharded_shape(
    forward: PlacementReport,
) -> None:
    """Dropping the state drops its axis from the value the regime publishes."""
    assert forward["value_shapes"]["retired"] == forward["reference_shapes"]["retired"]


def test_a_retaining_regimes_value_leads_with_the_category_axis(
    forward: PlacementReport,
) -> None:
    """The sharded axis is the leading axis of the retaining regime's value."""
    assert forward["value_shapes"]["working"][0] == _KIND_EXTENT


def test_the_sharded_solution_equals_the_single_device_solution(
    forward: PlacementReport,
) -> None:
    """Placement partitions the solve; it never changes the values published."""
    assert forward["solution_matches_reference"] is True


def test_the_sharded_simulation_equals_the_single_device_simulation(
    forward: PlacementReport,
) -> None:
    """The simulated frames agree with the unsharded reference model's."""
    assert forward["simulation_matches_reference"] is True


def test_reading_a_single_device_value_onto_a_mesh_is_a_copy_to_source_layout(
    forward: PlacementReport,
) -> None:
    """The pruning regime's value reaches the sharded reader as a device copy."""
    assert forward["transfer_from_pruning_regime"] == "copy_to_source_layout"


def test_a_saved_sharded_result_reloads_unchanged(forward: PlacementReport) -> None:
    """Persisting and reloading the result reproduces the same frame."""
    assert forward["save_load_round_trips"] is True


def test_the_mirror_model_prunes_the_state_from_the_entering_regime(
    mirror: PlacementReport,
) -> None:
    """A state only a later regime reads is dropped from the earlier one."""
    assert mirror["pruned_variables"]["working"] == ["kind"]


def test_the_mirror_models_reading_regime_takes_the_sharded_block(
    mirror: PlacementReport,
) -> None:
    """The later regime that reads the state carries the device axis."""
    assert mirror["devices"]["retired"] == list(range(_KIND_EXTENT))


def test_the_mirror_models_entering_regime_runs_on_one_device(
    mirror: PlacementReport,
) -> None:
    """The regime that only enters the state needs no axis of its own."""
    assert len(mirror["devices"]["working"]) == 1


def test_reading_a_sharded_value_onto_one_device_is_a_copy_to_source_layout(
    mirror: PlacementReport,
) -> None:
    """An unsharded regime reads a sharded target's full value by device copy."""
    assert mirror["transfer_from_retaining_regime"] == "copy_to_source_layout"


def test_the_mirror_solution_equals_the_single_device_solution(
    mirror: PlacementReport,
) -> None:
    """The mirror model's values agree with its unsharded reference."""
    assert mirror["solution_matches_reference"] is True


def test_the_mirror_simulation_equals_the_single_device_simulation(
    mirror: PlacementReport,
) -> None:
    """The mirror model's simulated frames agree with its unsharded reference."""
    assert mirror["simulation_matches_reference"] is True


def test_regimes_without_a_grid_of_their_own_read_across_placements() -> None:
    """A regime with neither a state nor an action of its own reads the sharded
    value of the `kind`-only regime it enters, which in turn reads the one-device
    value of the regime it continues into, and the solve agrees with one device.
    """
    report = _run_in_four_device_process(entry_point="report_stateless")
    assert (report["devices"]["retired"], report["solution_mismatches"]) == (
        list(range(_KIND_EXTENT)),
        [],
    )


def test_agent_sharded_simulation_equals_the_single_device_simulation(
    agent_sharded: PlacementReport,
) -> None:
    """Sharding forward agents over every device leaves the frames unchanged."""
    assert agent_sharded["simulation_matches_reference"] is True


def test_a_sharded_state_every_regime_prunes_is_refused() -> None:
    """A state no regime reads defines no device axis anywhere, so it is refused."""
    with pytest.raises(ExecutionPlanningError, match="no regime retains"):
        build_unread_sharded_state()


def test_a_pruned_continuous_sharded_state_is_refused() -> None:
    """Continuous sharding still requires the state in every regime."""
    with pytest.raises(ExecutionPlanningError, match="retained in every regime"):
        build_pruned_continuous_sharded_state()
