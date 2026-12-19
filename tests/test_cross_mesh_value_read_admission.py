"""Reading a value stored on another regime's device mesh, and paying for it.

Two regimes that retain different sharded states hold device axes with
different names, different extents and — where the device count allows — no
device in common.  Solving the earlier regime reads the later one's stored
value across exactly that boundary.

The required layout of such a read belongs to the value being read and to the
core reading it, never to the core that produced the value: the producing
core's partition spec names its own axes and its own rank, neither of which the
value shares once the two regimes retain different states.  A value that is not
resident on the reading core's mesh therefore arrives replicated on that mesh.
The replica is what the reading core can address, and it is also the largest
thing a read can cost, so planning sizes it before it is issued: the full value
on every device of the reading mesh, with the stored value still alive on its
own devices for the duration of the copy.

The witnesses here pin that pair of claims together:

- the layout — one placement matrix over retained subsets, declared axis order,
  which regime owns which device block, and extents that do not divide the
  device count, each against the single-device solution and simulation of the
  same model;
- the price — the destination bytes, the operator's own scratch and the devices
  the operator touches, read off the planned transfer, and the budget that
  admits or refuses a core at that exact quantity.

The placement witnesses run in child processes, because the placements under
test only exist where several devices do, and a topology is pinned before JAX
initializes a backend.
"""

import dataclasses
import json
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Unpack, overload

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from typing_extensions import TypedDict

import tests.conftest
from _lcm.execution.footprint import ResidentInventory
from _lcm.execution.output_layout import PlannedCore
from _lcm.execution.value_transfer import ResolvedValueTransfer
from _lcm.solution.backward_induction import _CoreTriple, _ProgramExecutionMetadata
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
from lcm.execution import ExecutionConfig
from lcm.solver_api import SolutionResult
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    DiscreteState,
    FloatND,
    RegimeName,
    ScalarInt,
    StateName,
)
from tests.conftest import AttachResolvedOutputLayoutKwargs, ResidentInventoryKwargs


class _ExecutionArguments(TypedDict, closed=True, total=False):
    simulation_sharding: Literal["legacy", "agents"]
    axis_widths: Mapping[str, int]
    device_memory_bytes: int


class _ReferenceVariant(TypedDict, total=False):
    working_reads: tuple[StateName, ...]
    retired_reads: tuple[StateName, ...]
    states_lead_with_b: bool
    retired_declared_first: bool


class _Variant(_ReferenceVariant, closed=True, total=False):
    sharded: tuple[StateName, ...]


class _TransferReport(TypedDict):
    target_regime: RegimeName
    source_regime: RegimeName
    kind: str
    per_device_bytes: int
    logical_bytes: int
    temporary_bytes: int
    devices: list[int]
    stored_devices: list[int]
    required_devices: list[int]
    required_spec: str
    stored_spec: str
    expected_shape: list[int]


class _PlacementReport(TypedDict, total=False):
    pruned_variables: dict[RegimeName, list[StateName]]
    devices: dict[RegimeName, list[int]]
    value_shapes: dict[RegimeName, list[int]]
    solution_matches_reference: bool
    solution_mismatches: list[str]
    transfer_kinds: list[str]
    transfers: list[_TransferReport]
    _solution: SolutionResult
    _reference_solution: SolutionResult
    simulation_mismatch: str
    simulation_matches_reference: bool


class _SimulationReport(TypedDict):
    simulation_mismatch: str
    simulation_matches_reference: bool


class _IndivisibleReport(TypedDict, total=False):
    product_refused: bool
    product_message: str
    smaller_mesh_devices: dict[RegimeName, list[int]]


class _AdmissionReport(TypedDict):
    kind: str
    reading_regime: RegimeName
    expected_shape: list[int]
    logical_bytes: int
    per_device_bytes: int
    temporary_bytes: int
    operation_class: str
    operator_devices: list[int]
    stored_devices: list[int]
    destination_devices: list[int]
    required_spec: str
    workspace_devices: list[int]
    admission_devices: list[int]
    transfer_scratch_bytes: dict[str, int]
    endpoint_bytes: dict[str, int]
    endpoint_bytes_without_scratch: dict[str, int]
    boundary_bytes: int
    admitted_below: bool
    admitted_at: bool
    admitted_above: bool
    refusal_at_boundary: str
    mutant_admitted_at_boundary: bool
    mutant_resident_bytes: int
    budgeted_refusal: str
    budgeted_resident_bytes: int
    ample_budget_matches_reference: bool
    ample_budget_mismatches: list[str]


type _MatrixReport = dict[str, _PlacementReport]
type _Report = (
    _PlacementReport
    | _MatrixReport
    | _SimulationReport
    | _IndivisibleReport
    | _AdmissionReport
)


_REPO_ROOT = Path(__file__).parent.parent

#: Devices the two-axis witness runs on: one `a` mesh and one `b` mesh, disjoint.
_N_DEVICES = 6

#: Extent of `a`, and so the mesh a regime retaining only `a` takes.
_A_EXTENT = 2

#: Extent of `b`, and so the mesh a regime retaining only `b` takes.
_B_EXTENT = 3

#: Points of the continuous state both regimes retain.
_N_WEALTH = 6

#: A budget every placement of this model fits in comfortably.
_AMPLE_BUDGET_BYTES = 2**28

_PARAMS = {"discount_factor": 0.95}

_INITIAL_CONDITIONS = {
    "age": jnp.zeros(4),
    "wealth": jnp.asarray([20.0, 40.0, 60.0, 80.0]),
    "a": jnp.asarray([0, 1, 1, 0], dtype=jnp.int32),
    "b": jnp.asarray([0, 1, 2, 1], dtype=jnp.int32),
    "regime_id": jnp.zeros(4, dtype=jnp.int32),
}


@categorical(ordered=False)
class _RegimeId:
    working: ScalarInt
    retired: ScalarInt


@categorical(ordered=True)
class _A:
    low: ScalarInt
    high: ScalarInt


@categorical(ordered=True)
class _B:
    low: ScalarInt
    middle: ScalarInt
    high: ScalarInt


_WEALTH = LinSpacedGrid(start=1.0, stop=100.0, n_points=_N_WEALTH)
_CONSUMPTION = LinSpacedGrid(start=1.0, stop=10.0, n_points=4)


def _next_wealth(*, wealth: ContinuousState, consumption: ContinuousAction) -> FloatND:
    return wealth - consumption


def _utility(*, consumption: ContinuousAction) -> FloatND:
    return jnp.log(consumption)


def _utility_of_a(*, consumption: ContinuousAction, a: DiscreteState) -> FloatND:
    return jnp.log(consumption) * (1.0 + 0.1 * a)


def _utility_of_b(*, consumption: ContinuousAction, b: DiscreteState) -> FloatND:
    return jnp.log(consumption) * (1.0 + 0.2 * b)


def _utility_of_a_and_b(
    *, consumption: ContinuousAction, a: DiscreteState, b: DiscreteState
) -> FloatND:
    return jnp.log(consumption) * (1.0 + 0.1 * a + 0.2 * b)


def _bequest(*, wealth: ContinuousState) -> FloatND:
    return jnp.log(wealth)


def _bequest_of_a(*, wealth: ContinuousState, a: DiscreteState) -> FloatND:
    return jnp.log(wealth) * (1.0 + 0.1 * a)


def _bequest_of_b(*, wealth: ContinuousState, b: DiscreteState) -> FloatND:
    return jnp.log(wealth) * (1.0 + 0.2 * b)


def _bequest_of_a_and_b(
    *, wealth: ContinuousState, a: DiscreteState, b: DiscreteState
) -> FloatND:
    return jnp.log(wealth) * (1.0 + 0.1 * a + 0.2 * b)


_WORKING_UTILITY = {
    ("a",): _utility_of_a,
    ("b",): _utility_of_b,
    ("a", "b"): _utility_of_a_and_b,
    (): _utility,
}

_RETIRED_UTILITY = {
    ("a",): _bequest_of_a,
    ("b",): _bequest_of_b,
    ("a", "b"): _bequest_of_a_and_b,
    (): _bequest,
}


def _enter_b(*, wealth: ContinuousState) -> FloatND:
    """Probabilities over `_B`, richer entrants arriving in higher categories."""
    high = jnp.clip(wealth / 100.0, 0.0, 1.0)
    return jnp.stack([1.0 - high, 0.5 * high, 0.5 * high], axis=-1)


def build_model(
    *,
    devices: tuple[int, ...],
    sharded: tuple[StateName, ...],
    working_reads: tuple[StateName, ...] = ("a",),
    retired_reads: tuple[StateName, ...] = ("b",),
    states_lead_with_b: bool = False,
    retired_declared_first: bool = False,
    **config: Unpack[_ExecutionArguments],
) -> Model:
    """Build the working/retired pair whose solve reads across regime meshes.

    `working` is active in the first period and leaves into the terminal
    `retired` regime, so solving `working` reads `retired`'s stored value.
    Which discrete states each regime's utility reads decides which states it
    retains, and therefore which device axis it holds.

    Args:
        devices: Device ids the model is planned for.
        sharded: Names of the model-level discrete states given a device axis.
        working_reads: Discrete states the working regime's utility reads.
        retired_reads: Discrete states the bequest function reads.
        states_lead_with_b: Whether `b` is declared before `a`.
        retired_declared_first: Whether `retired` is declared before `working`.
        **config: Further `ExecutionConfig` fields.

    Returns:
        The model.

    """
    working = Regime(
        states={"wealth": _WEALTH},
        actions={"consumption": _CONSUMPTION},
        functions={"utility": _WORKING_UTILITY[tuple(working_reads)]},
        state_transitions={"wealth": _next_wealth},
    )
    retired = Regime(
        states={"wealth": _WEALTH},
        functions={"utility": _RETIRED_UTILITY[tuple(retired_reads)]},
    )
    regimes = (
        {"retired": retired, "working": working}
        if retired_declared_first
        else {"working": working, "retired": retired}
    )
    grids = {
        "a": DiscreteGrid(category_class=_A),
        "b": DiscreteGrid(category_class=_B),
    }
    states = (
        {"b": grids["b"], "a": grids["a"]}
        if states_lead_with_b
        else {"a": grids["a"], "b": grids["b"]}
    )
    return Model(
        regimes=regimes,
        states=states,
        state_transitions={
            "a": {"retired": fixed_transition("a")},
            "b": {"retired": StochasticTransition(func=_enter_b)},
        },
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={0: "working"},
        edges={"working": {"retired": 0}},
        execution_config=ExecutionConfig(
            devices=devices, sharded_states=sharded, **config
        ),
    )


def _solve_capturing_transfers(
    *, model: Model
) -> tuple[SolutionResult, list[PlannedCore]]:
    """Solve one model and return its solution with every planned core."""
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
    return solution, captured


def _partition_spec(*, sharding: jax.sharding.Sharding) -> str:
    """Read the named-axis partition of one fixture transfer endpoint."""
    assert isinstance(sharding, jax.sharding.NamedSharding)
    return str(sharding.spec)


def _placement_report(
    *, model: Model, reference: Model, decimal: int
) -> _PlacementReport:
    """Report placement, shapes, transfer kinds and agreement with the reference."""
    solution, captured = _solve_capturing_transfers(model=model)
    reference_solution = reference.solve(params=_PARAMS, log_level="off")

    devices: dict[RegimeName, list[int]] = {}
    value_shapes: dict[RegimeName, list[int]] = {}
    mismatches: list[str] = []
    for period, values in solution.values.items():
        for regime_name, value in values.items():
            devices[regime_name] = sorted(
                device.id for device in value.sharding.device_set
            )
            value_shapes[regime_name] = list(value.shape)
            expected = np.asarray(reference_solution.values[period][regime_name])
            try:
                np.testing.assert_array_almost_equal(
                    np.asarray(value), expected, decimal=decimal
                )
            except AssertionError as mismatch:
                mismatches.append(f"period {period}, {regime_name}: {mismatch}")

    transfers: list[_TransferReport] = [
        {
            "target_regime": transfer.target.regime,
            "source_regime": transfer.source.source_regime,
            "kind": str(transfer.kind),
            "per_device_bytes": transfer.cost.per_device_bytes,
            "logical_bytes": transfer.cost.logical_bytes,
            "temporary_bytes": transfer.cost.temporary_bytes,
            "devices": list(transfer.cost.devices),
            "stored_devices": sorted(
                device.id for device in transfer.stored_sharding.device_set
            ),
            "required_devices": sorted(
                device.id for device in transfer.source_sharding.device_set
            ),
            "required_spec": _partition_spec(sharding=transfer.source_sharding),
            "stored_spec": _partition_spec(sharding=transfer.stored_sharding),
            "expected_shape": list(transfer.expected_shape),
        }
        for core in captured
        for transfer in core.input_transfer_plan
    ]
    return {
        "pruned_variables": {
            name: sorted(pruned) for name, pruned in model.pruned_variables.items()
        },
        "devices": devices,
        "value_shapes": value_shapes,
        "solution_matches_reference": not mismatches,
        "solution_mismatches": mismatches,
        "transfer_kinds": sorted({item["kind"] for item in transfers}),
        "transfers": transfers,
        "_solution": solution,
        "_reference_solution": reference_solution,
    }


def _simulation_mismatch(
    *,
    model: Model,
    solution: SolutionResult,
    reference: Model,
    reference_solution: SolutionResult,
    decimal: int,
) -> str:
    """Return the frame mismatch between a model and its reference, empty if none."""
    result = model.simulate(
        params=_PARAMS,
        initial_conditions=_initial_conditions_read_by(model),
        solution=solution,
        log_level="off",
        seed=42,
    )
    expected = reference.simulate(
        params=_PARAMS,
        initial_conditions=_initial_conditions_read_by(reference),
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
        return str(mismatch)
    return ""


def _reference_model(**variant: Unpack[_ReferenceVariant]) -> Model:
    """Return the single-device, unsharded model the placements are checked against."""
    return build_model(devices=(0,), sharded=(), **variant)


def report_two_axis(*, decimal: int) -> _PlacementReport:
    """Report the two-axis placement: `working` holds `a`, `retired` holds `b`."""
    model = build_model(devices=tuple(range(_N_DEVICES)), sharded=("a", "b"))
    reference = _reference_model()
    report = _placement_report(model=model, reference=reference, decimal=decimal)
    solution = report.pop("_solution")
    reference_solution = report.pop("_reference_solution")
    report["simulation_mismatch"] = _simulation_mismatch(
        model=model,
        solution=solution,
        reference=reference,
        reference_solution=reference_solution,
        decimal=decimal,
    )
    report["simulation_matches_reference"] = not report["simulation_mismatch"]
    return report


def report_matrix(*, decimal: int) -> _MatrixReport:
    """Report every placement variant of the same topology against its reference."""
    variants: dict[str, _Variant] = {
        "source_a_target_b": {},
        "both_read_b": {
            "working_reads": ("b",),
            "retired_reads": ("b",),
            "sharded": ("b",),
        },
        "source_reads_both": {"working_reads": ("a", "b"), "retired_reads": ("b",)},
        "target_reads_both": {"working_reads": ("a",), "retired_reads": ("a", "b")},
        "target_reads_both_b_first": {
            "working_reads": ("a",),
            "retired_reads": ("a", "b"),
            "states_lead_with_b": True,
        },
        "b_declared_first": {"states_lead_with_b": True},
        "retired_declared_first": {"retired_declared_first": True},
    }
    reports: _MatrixReport = {}
    for name, variant in variants.items():
        variant: _Variant = {"sharded": ("a", "b"), **variant}  # noqa: PLW2901
        reference_variant: _ReferenceVariant = {}
        if "working_reads" in variant:
            reference_variant["working_reads"] = variant["working_reads"]
        if "retired_reads" in variant:
            reference_variant["retired_reads"] = variant["retired_reads"]
        if "states_lead_with_b" in variant:
            reference_variant["states_lead_with_b"] = variant["states_lead_with_b"]
        if "retired_declared_first" in variant:
            reference_variant["retired_declared_first"] = variant[
                "retired_declared_first"
            ]
        model = build_model(devices=tuple(range(_N_DEVICES)), **variant)
        reference = _reference_model(**reference_variant)
        report = _placement_report(model=model, reference=reference, decimal=decimal)
        solution = report.pop("_solution")
        reference_solution = report.pop("_reference_solution")
        report["simulation_mismatch"] = _simulation_mismatch(
            model=model,
            solution=solution,
            reference=reference,
            reference_solution=reference_solution,
            decimal=decimal,
        )
        report["simulation_matches_reference"] = not report["simulation_mismatch"]
        reports[name] = report
    return reports


def report_indivisible_extents() -> _IndivisibleReport:
    """Report how placement answers extents the visible device count cannot host."""
    from lcm.exceptions import ExecutionPlanningError  # noqa: PLC0415

    report: _IndivisibleReport = {}
    try:
        model = build_model(
            devices=(0, 1, 2, 3),
            sharded=("a", "b"),
            working_reads=("a", "b"),
            retired_reads=("b",),
        )
        model.solve(params=_PARAMS, log_level="off")
    except ExecutionPlanningError as refusal:
        report["product_refused"] = True
        report["product_message"] = str(refusal)
    else:
        report["product_refused"] = False
        report["product_message"] = ""

    smaller = build_model(devices=(0, 1), sharded=("a", "b"))
    solution, _ = _solve_capturing_transfers(model=smaller)
    report["smaller_mesh_devices"] = {
        regime_name: sorted(device.id for device in value.sharding.device_set)
        for values in solution.values.values()
        for regime_name, value in values.items()
    }
    return report


def report_agent_sharded_simulation(*, decimal: int) -> _SimulationReport:
    """Report the two-axis model simulated with agents spread over the devices."""
    model = build_model(
        devices=tuple(range(_N_DEVICES)),
        sharded=("a", "b"),
        simulation_sharding="agents",
        axis_widths={"agent": 4},
    )
    reference = _reference_model()
    mismatch = _simulation_mismatch(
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


def report_solution_round_trip(*, decimal: int) -> _SimulationReport:
    """Report simulating the two-axis model from its persisted, reloaded solution."""
    import tempfile  # noqa: PLC0415

    from lcm.persistence import load_solution  # noqa: PLC0415

    model = build_model(devices=tuple(range(_N_DEVICES)), sharded=("a", "b"))
    reference = _reference_model()
    solution = model.solve(params=_PARAMS, log_level="off")
    reference_solution = reference.solve(params=_PARAMS, log_level="off")
    with tempfile.TemporaryDirectory() as directory:
        # The reloaded entries read their leaves lazily, so the archive has to
        # outlive the simulation that consumes them.
        reloaded = load_solution(path=solution.save(path=Path(directory) / "values.h5"))
        mismatch = _simulation_mismatch(
            model=model,
            solution=reloaded,
            reference=reference,
            reference_solution=reference_solution,
            decimal=decimal,
        )
    return {
        "simulation_matches_reference": not mismatch,
        "simulation_mismatch": mismatch,
    }


def _capture_reading_inventory(
    *, model: Model
) -> tuple[_CoreTriple, ResolvedValueTransfer, ResidentInventory]:
    """Solve one model and return the admission inventory of its cross-mesh read.

    The residency builder is observed, never replaced: the solve that produces
    the inventory is the budgeted one the model would run anyway, so the
    quantities reported are the ones admission actually compared.

    Args:
        model: The budgeted model to solve.

    Returns:
        Tuple of the reading core's triple, its planned transfer and the
        inventory admission consulted at that core's scheduled position.

    """
    from _lcm.solution import backward_induction  # noqa: PLC0415

    captured: list[
        tuple[
            frozendict[_CoreTriple, _ProgramExecutionMetadata],
            frozendict[_CoreTriple, ResidentInventory],
        ]
    ] = []
    original = backward_induction._resident_inventory_by_triple

    def observe(
        **kwargs: Unpack[ResidentInventoryKwargs],
    ) -> frozendict[_CoreTriple, ResidentInventory]:
        inventories = original(**kwargs)
        captured.append((kwargs["program_metadata"], inventories))
        return inventories

    with pytest.MonkeyPatch.context() as probe:
        probe.setattr(
            backward_induction, "_resident_inventory_by_triple", observe, raising=True
        )
        model.solve(params=_PARAMS, log_level="off")

    for metadata, inventories in captured:
        for triple, program in metadata.items():
            for transfer in program.input_transfer_plan:
                if str(transfer.kind) == "cross_mesh_copy":
                    return triple, transfer, inventories[triple]
    raise AssertionError("No planned core reads across the two regime meshes.")


def _endpoint_bytes(
    *, inventory: ResidentInventory, device: int, scratch_bytes: int
) -> int:
    """Charge one endpoint device, with the transfer scratch set to a given size.

    Nothing is excluded: no compiler pruning, no consumed destination copy. The
    number is the declared envelope that device carries while the copy is in
    flight, so passing zero yields the same envelope with the operator's own
    storage left out.
    """
    restricted = dataclasses.replace(
        inventory,
        device_ids=(device,) if device in inventory.device_ids else (),
        fixed_bytes=frozendict({device: inventory.fixed_bytes.get(device, 0)}),
        transfer_scratch_bytes=frozendict({device: scratch_bytes}),
    )
    return restricted.resident_bytes(consumes=(), consumed_copies=frozenset())


def _refusal_at(*, budget_bytes: int) -> str:
    """Return the two-axis model's refusal at one budget, empty if it solves."""
    from lcm.exceptions import ExecutionPlanningError  # noqa: PLC0415

    # Runtime checks off: their off-grid count producers are admitted against the
    # same budget, ahead of the core whose position is measured here.
    try:
        build_model(
            devices=tuple(range(_N_DEVICES)),
            sharded=("a", "b"),
            device_memory_bytes=budget_bytes,
        ).solve(params=_PARAMS, log_level="off", runtime_checks=False)
    except ExecutionPlanningError as refusal:
        return str(refusal)
    return ""


def _refusal_without_transfer_scratch(*, budget_bytes: int) -> str:
    """Return the same refusal with the operator's own storage left uncharged.

    The control an accounting claim needs: an inventory that omits the declared
    temporary bytes has to reach a different verdict at the same budget, or the
    budget never tested them.
    """
    from _lcm.solution import backward_induction  # noqa: PLC0415

    original = backward_induction._resident_inventory_by_triple

    def without_scratch(
        **kwargs: Unpack[ResidentInventoryKwargs],
    ) -> dict[_CoreTriple, ResidentInventory]:
        return {
            triple: dataclasses.replace(
                inventory, transfer_scratch_bytes=frozendict({})
            )
            for triple, inventory in original(**kwargs).items()
        }

    with pytest.MonkeyPatch.context() as probe:
        probe.setattr(
            backward_induction,
            "_resident_inventory_by_triple",
            without_scratch,
            raising=True,
        )
        return _refusal_at(budget_bytes=budget_bytes)


def _refused_before_compiling(*, message: str) -> bool:
    """Whether a refusal came from the position gate rather than from a width.

    A core whose scheduled position already fills the budget is left out of the
    compilation waves and refused by name; one that passes that gate is refused
    only after every candidate width has been compiled and priced.
    """
    return "resident at the node's position" in message


def report_admission() -> _AdmissionReport:
    """Report what the cross-mesh read reserves and the budget that refuses it."""
    model = build_model(
        devices=tuple(range(_N_DEVICES)),
        sharded=("a", "b"),
        device_memory_bytes=_AMPLE_BUDGET_BYTES,
    )
    triple, transfer, inventory = _capture_reading_inventory(model=model)
    cost = transfer.cost
    destination_devices = tuple(
        sorted(device.id for device in transfer.source_sharding.device_set)
    )
    endpoints = inventory.admission_device_ids
    scratch = inventory.transfer_scratch_bytes

    # The position gate compares this exact number against the budget, so the
    # budget one byte above it is the first at which the core is compiled at all.
    boundary = inventory.resident_bytes()
    refusals = {
        offset: _refusal_at(budget_bytes=boundary + offset) for offset in (-1, 0, 1)
    }
    mutant_refusal = _refusal_without_transfer_scratch(budget_bytes=boundary)

    # One byte below the reading core's position: the model's inputs fit, so the
    # transition preflight admits them and the cross-mesh read is what is refused.
    budgeted_refusal = refusals[-1]
    resident = re.search(r"keeps (\d+) bytes resident", budgeted_refusal)
    mutant_resident = re.search(r"keeps (\d+) bytes resident", mutant_refusal)

    reference = _reference_model()
    budgeted_solution = model.solve(params=_PARAMS, log_level="off")
    reference_solution = reference.solve(params=_PARAMS, log_level="off")
    ample_mismatches = [
        f"period {period}, {regime_name}"
        for period, values in budgeted_solution.values.items()
        for regime_name, value in values.items()
        if not np.allclose(
            np.asarray(value),
            np.asarray(reference_solution.values[period][regime_name]),
            rtol=1e-4,
            atol=1e-5,
        )
    ]

    return {
        "kind": str(transfer.kind),
        "reading_regime": triple[0],
        "expected_shape": list(transfer.expected_shape),
        "logical_bytes": cost.logical_bytes,
        "per_device_bytes": cost.per_device_bytes,
        "temporary_bytes": cost.temporary_bytes,
        "operation_class": str(cost.operation_class),
        "operator_devices": list(cost.devices),
        "stored_devices": sorted(
            device.id for device in transfer.stored_sharding.device_set
        ),
        "destination_devices": list(destination_devices),
        "required_spec": _partition_spec(sharding=transfer.source_sharding),
        "workspace_devices": list(inventory.device_ids),
        "admission_devices": list(endpoints),
        "transfer_scratch_bytes": {
            str(device): reserved for device, reserved in scratch.items()
        },
        "endpoint_bytes": {
            str(device): _endpoint_bytes(
                inventory=inventory, device=device, scratch_bytes=scratch[device]
            )
            for device in endpoints
        },
        "endpoint_bytes_without_scratch": {
            str(device): _endpoint_bytes(
                inventory=inventory, device=device, scratch_bytes=0
            )
            for device in endpoints
        },
        "boundary_bytes": boundary,
        "admitted_below": not _refused_before_compiling(message=refusals[-1]),
        "admitted_at": not _refused_before_compiling(message=refusals[0]),
        "admitted_above": not _refused_before_compiling(message=refusals[1]),
        "refusal_at_boundary": refusals[0],
        "mutant_admitted_at_boundary": not _refused_before_compiling(
            message=mutant_refusal
        ),
        "mutant_resident_bytes": (
            int(mutant_resident.group(1)) if mutant_resident else 0
        ),
        "budgeted_refusal": budgeted_refusal,
        "budgeted_resident_bytes": int(resident.group(1)) if resident else 0,
        "ample_budget_matches_reference": not ample_mismatches,
        "ample_budget_mismatches": ample_mismatches,
    }


@overload
def _run_in_child_process(
    *, entry_point: Literal["report_two_axis"], n_devices: int, arguments: str = ""
) -> _PlacementReport: ...


@overload
def _run_in_child_process(
    *, entry_point: Literal["report_matrix"], n_devices: int, arguments: str = ""
) -> _MatrixReport: ...


@overload
def _run_in_child_process(
    *,
    entry_point: Literal["report_indivisible_extents"],
    n_devices: int,
    arguments: str = "",
) -> _IndivisibleReport: ...


@overload
def _run_in_child_process(
    *,
    entry_point: Literal[
        "report_agent_sharded_simulation", "report_solution_round_trip"
    ],
    n_devices: int,
    arguments: str = "",
) -> _SimulationReport: ...


@overload
def _run_in_child_process(
    *, entry_point: Literal["report_admission"], n_devices: int, arguments: str = ""
) -> _AdmissionReport: ...


def _run_in_child_process(
    *, entry_point: str, n_devices: int, arguments: str = ""
) -> _Report:
    """Run one module-level report function on `n_devices` and return its report.

    The child carries this run's float policy — `jax_enable_x64`, the matmul
    precision and the matching `DECIMAL_PRECISION` — because a topology pin
    needs a fresh process and a fresh process reads none of pytest's options.

    Args:
        entry_point: Name of a function in this module returning a
            JSON-serializable mapping.
        n_devices: Number of CPU devices to pin the child to.
        arguments: Call arguments for the entry point, as source text.

    Returns:
        Dictionary of the report the child process produced.

    """
    code = (
        "import json, sys; import jax; "
        f"jax.config.update('jax_num_cpu_devices', {n_devices}); "
        "jax.config.update('jax_platform_name', 'cpu'); "
        f"jax.config.update('jax_enable_x64', {tests.conftest.X64_ENABLED!r}); "
        "jax.config.update('jax_default_matmul_precision', 'highest'); "
        "from tests.test_cross_mesh_value_read_admission import "
        f"{entry_point} as entry; "
        f"sys.stdout.write('@@' + json.dumps(entry({arguments})) + '@@')"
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


def _tolerance_argument() -> str:
    """Return the call argument handing a child process this run's tolerance."""
    return f"decimal={tests.conftest.DECIMAL_PRECISION!r}"


@pytest.fixture(scope="module")
def two_axis() -> _PlacementReport:
    """Return the two-axis report from one six-device child process."""
    return _run_in_child_process(
        entry_point="report_two_axis",
        n_devices=_N_DEVICES,
        arguments=_tolerance_argument(),
    )


@pytest.fixture(scope="module")
def matrix() -> _MatrixReport:
    """Return the placement-variant reports from one six-device child process."""
    return _run_in_child_process(
        entry_point="report_matrix",
        n_devices=_N_DEVICES,
        arguments=_tolerance_argument(),
    )


@pytest.fixture(scope="module")
def indivisible() -> _IndivisibleReport:
    """Return the indivisible-extent report from one four-device child process."""
    return _run_in_child_process(entry_point="report_indivisible_extents", n_devices=4)


@pytest.fixture(scope="module")
def agent_sharded() -> _SimulationReport:
    """Return the agent-sharded simulation report from six devices."""
    return _run_in_child_process(
        entry_point="report_agent_sharded_simulation",
        n_devices=_N_DEVICES,
        arguments=_tolerance_argument(),
    )


@pytest.fixture(scope="module")
def round_trip() -> _SimulationReport:
    """Return the persisted-solution simulation report from six devices."""
    return _run_in_child_process(
        entry_point="report_solution_round_trip",
        n_devices=_N_DEVICES,
        arguments=_tolerance_argument(),
    )


@pytest.fixture(scope="module")
def admission() -> _AdmissionReport:
    """Return the admission report from one six-device child process."""
    return _run_in_child_process(entry_point="report_admission", n_devices=_N_DEVICES)


def test_each_regime_retains_only_the_sharded_state_its_dag_reads(
    two_axis: _PlacementReport,
) -> None:
    """The reading regime keeps `a` and drops `b`; the stored regime the reverse."""
    assert (
        two_axis["pruned_variables"]["working"],
        two_axis["pruned_variables"]["retired"],
    ) == (["b"], ["a"])


def test_the_two_regimes_take_meshes_of_their_own_extents(
    two_axis: _PlacementReport,
) -> None:
    """Each regime spans one device per category of the state it retains."""
    assert (two_axis["devices"]["working"], two_axis["devices"]["retired"]) == (
        [0, 1],
        [2, 3, 4],
    )


def test_each_regimes_value_leads_with_its_own_category_axis(
    two_axis: _PlacementReport,
) -> None:
    """A regime's value carries the axis of the state it retains and its member axis."""
    assert (
        two_axis["value_shapes"]["working"],
        two_axis["value_shapes"]["retired"],
    ) == ([_A_EXTENT, _N_WEALTH, 1], [_B_EXTENT, _N_WEALTH, 1])


def test_a_value_stored_on_another_mesh_is_read_as_a_cross_mesh_copy(
    two_axis: _PlacementReport,
) -> None:
    """The read across the two device axes is served by one mesh copy."""
    assert two_axis["transfer_kinds"] == ["cross_mesh_copy"]


def test_a_cross_mesh_read_is_delivered_replicated_on_the_reading_mesh(
    two_axis: _PlacementReport,
) -> None:
    """The reading core addresses none of the stored value's axes, so it gets all."""
    assert [transfer["required_spec"] for transfer in two_axis["transfers"]] == ["P()"]


def test_the_two_axis_solution_equals_the_single_device_solution(
    two_axis: _PlacementReport,
) -> None:
    """Placement partitions the solve; it never changes the values published."""
    assert two_axis["solution_matches_reference"] is True


def test_the_two_axis_simulation_equals_the_single_device_simulation(
    two_axis: _PlacementReport,
) -> None:
    """The simulated frames agree with the unsharded reference model's."""
    assert two_axis["simulation_matches_reference"] is True


@pytest.mark.parametrize(
    "variant",
    [
        "source_a_target_b",
        "both_read_b",
        "source_reads_both",
        "target_reads_both",
        "target_reads_both_b_first",
        "b_declared_first",
        "retired_declared_first",
    ],
)
def test_every_placement_variant_publishes_the_reference_values(
    *, matrix: _MatrixReport, variant: str
) -> None:
    """Retained subset, declared order and block ownership never move a value."""
    assert matrix[variant]["solution_matches_reference"] is True


@pytest.mark.parametrize(
    "variant",
    [
        "source_a_target_b",
        "both_read_b",
        "source_reads_both",
        "target_reads_both",
        "target_reads_both_b_first",
        "b_declared_first",
        "retired_declared_first",
    ],
)
def test_every_placement_variant_simulates_the_reference_frames(
    *, matrix: _MatrixReport, variant: str
) -> None:
    """Placement never moves a simulated path either."""
    assert matrix[variant]["simulation_matches_reference"] is True


def test_reordering_regime_storage_preserves_device_blocks(
    matrix: _MatrixReport,
) -> None:
    """Sharded regimes take consecutive blocks by regime ID."""
    assert (
        matrix["retired_declared_first"]["devices"]["working"],
        matrix["retired_declared_first"]["devices"]["retired"],
    ) == ([0, 1], [2, 3, 4])


def test_two_regimes_retaining_one_state_still_hold_separate_device_blocks(
    matrix: _MatrixReport,
) -> None:
    """A shared state name does not make one mesh: each regime gets its own block."""
    assert (
        matrix["both_read_b"]["devices"]["working"],
        matrix["both_read_b"]["devices"]["retired"],
    ) == ([0, 1, 2], [3, 4, 5])


def test_a_read_between_separate_blocks_of_one_state_is_a_cross_mesh_copy(
    matrix: _MatrixReport,
) -> None:
    """Sharing an axis name buys nothing while the two meshes share no device."""
    assert matrix["both_read_b"]["transfer_kinds"] == ["cross_mesh_copy"]


def test_a_regime_retaining_both_states_spans_the_product_of_their_extents(
    matrix: _MatrixReport,
) -> None:
    """Several retained sharded states scatter one grid point per device."""
    assert matrix["source_reads_both"]["devices"]["working"] == list(range(_N_DEVICES))


def test_extents_whose_product_exceeds_the_devices_are_refused_while_planning(
    indivisible: _IndivisibleReport,
) -> None:
    """A regime needing more devices than exist has no mesh, so planning stops."""
    assert indivisible["product_refused"] is True


def test_the_product_refusal_names_the_points_and_the_devices(
    indivisible: _IndivisibleReport,
) -> None:
    """The refusal says what was asked for and what was available."""
    message = indivisible["product_message"]
    assert "Gridpoints product: 6" in message
    assert "Available devices: 4" in message


def test_an_extent_the_devices_do_not_divide_takes_the_largest_divisor_mesh(
    indivisible: _IndivisibleReport,
) -> None:
    """Three categories over two devices divide only one way: a single device."""
    assert indivisible["smaller_mesh_devices"]["retired"] == [0]


def test_the_two_axis_model_simulates_the_reference_over_sharded_agents(
    agent_sharded: _SimulationReport,
) -> None:
    """Spreading agents over the devices leaves the simulated frames unchanged."""
    assert agent_sharded["simulation_matches_reference"] is True


def test_a_persisted_cross_mesh_solution_simulates_the_reference_frames(
    round_trip: _SimulationReport,
) -> None:
    """Saving and reloading values across the two layouts reproduces the frames."""
    assert round_trip["simulation_matches_reference"] is True


def test_the_cross_mesh_read_costs_the_whole_value_on_every_reading_device(
    admission: _AdmissionReport,
) -> None:
    """A replica holds no shard, so its per-device claim is the whole value."""
    assert admission["per_device_bytes"] == admission["logical_bytes"]


def test_the_cross_mesh_read_reserves_its_own_scratch_at_the_replica_size(
    admission: _AdmissionReport,
) -> None:
    """The operator holds a second copy of what it delivers while it runs."""
    assert admission["temporary_bytes"] == admission["per_device_bytes"]


def test_the_planned_operator_names_both_meshes_devices(
    admission: _AdmissionReport,
) -> None:
    """Nothing the copy touches is left out of the devices it is charged to."""
    assert admission["operator_devices"] == sorted(
        admission["stored_devices"] + admission["destination_devices"]
    )


def test_the_stored_value_and_its_replica_occupy_different_devices(
    admission: _AdmissionReport,
) -> None:
    """The stored value stays where it is, so both copies are live at once."""
    assert not set(admission["stored_devices"]) & set(admission["destination_devices"])


def test_admission_covers_every_device_the_copy_touches(
    admission: _AdmissionReport,
) -> None:
    """A device that only sources the copy is compared against the budget too."""
    assert admission["admission_devices"] == admission["operator_devices"]


def test_a_device_that_only_sources_the_copy_is_no_workspace_device(
    admission: _AdmissionReport,
) -> None:
    """The reading core runs on its own mesh; the stored value sits on another."""
    assert not set(admission["stored_devices"]) & set(admission["workspace_devices"])


@pytest.mark.parametrize("endpoint", ["source", "destination"])
def test_every_endpoint_device_is_charged_the_operators_own_storage(
    *, admission: _AdmissionReport, endpoint: str
) -> None:
    """Each device the copy touches carries a second whole value while it runs."""
    key = "stored_devices" if endpoint == "source" else "destination_devices"
    charged = [
        admission["endpoint_bytes"][str(device)]
        - admission["endpoint_bytes_without_scratch"][str(device)]
        for device in admission[key]
    ]
    assert charged == [admission["temporary_bytes"]] * len(admission[key])


def test_a_source_device_is_charged_its_shard_and_the_operators_storage(
    admission: _AdmissionReport,
) -> None:
    """Sourcing a copy costs the stored shard plus the whole value in flight."""
    shard = admission["logical_bytes"] // len(admission["stored_devices"])
    source = admission["stored_devices"][0]
    assert admission["endpoint_bytes"][str(source)] >= (
        shard + admission["temporary_bytes"]
    )


def test_a_budget_below_the_planned_position_admits_no_core(
    admission: _AdmissionReport,
) -> None:
    """A device with less room than the plan already keeps hosts no workspace."""
    assert admission["admitted_below"] is False


def test_a_budget_equal_to_the_planned_position_admits_no_core(
    admission: _AdmissionReport,
) -> None:
    """A budget the position exhausts leaves nothing for a workspace."""
    assert admission["admitted_at"] is False


def test_a_budget_above_the_planned_position_admits_the_core(
    admission: _AdmissionReport,
) -> None:
    """One byte of room beyond the position is what admission asks for."""
    assert admission["admitted_above"] is True


def test_the_admitting_boundary_counts_the_operators_own_storage(
    admission: _AdmissionReport,
) -> None:
    """Leaving the declared temporary bytes out moves the boundary by their size."""
    assert (
        admission["boundary_bytes"] - admission["mutant_resident_bytes"]
        == (admission["temporary_bytes"])
    )


def test_an_inventory_without_the_operators_storage_admits_the_refused_core(
    admission: _AdmissionReport,
) -> None:
    """The budget that refuses the complete footprint passes the incomplete one."""
    assert admission["mutant_admitted_at_boundary"] is True


def test_the_refusal_names_the_transfer_charge_it_counted(
    admission: _AdmissionReport,
) -> None:
    """A cell refused over a copy says how much of its budget the copy took."""
    assert (
        f"transfer operators reserve up to {admission['temporary_bytes']} bytes"
        in admission["refusal_at_boundary"]
    )


def test_a_budget_too_small_for_the_cross_mesh_solve_is_refused_by_name(
    admission: _AdmissionReport,
) -> None:
    """A solve that cannot fit its reads names the regime that cannot host them."""
    assert "'working'" in admission["budgeted_refusal"]


def test_a_budgeted_cross_mesh_solve_publishes_the_reference_values(
    admission: _AdmissionReport,
) -> None:
    """Admitting the read changes what is reserved, never what is computed."""
    assert admission["ample_budget_matches_reference"] is True


def test_the_budgeted_refusal_counts_the_replica_it_would_have_to_hold(
    admission: _AdmissionReport,
) -> None:
    """The bytes a refused cell reports include the replica the read delivers."""
    assert admission["budgeted_resident_bytes"] >= admission["per_device_bytes"]


def _initial_conditions_read_by(model: Model) -> dict[str, jax.Array]:
    """Return the initial conditions restricted to the states `model` simulates."""
    read = {"age", "regime_id"}.union(
        *(regime.simulation.state_names for regime in model._regimes.values())
    )
    return {name: value for name, value in _INITIAL_CONDITIONS.items() if name in read}
