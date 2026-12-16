"""Independent bit-packing and allocation-boundary controls for preflight."""

import dataclasses
import gc
import weakref
from fractions import Fraction
from typing import TypedDict, Unpack

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import _lcm.simulation.initial_conditions as initial_module
from _lcm.dtypes import canonical_float_dtype
from _lcm.execution.execution_plan import ResolvedExecution
from _lcm.simulation.current_iid_entry import SuppliedEntryFrames
from _lcm.simulation.initial_conditions import (
    _InitialCohorts,
    _pack_initial_summary,
    _preflight_memory,
    _read_initial_cohorts,
    validate_simulation_inputs,
)
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.residency import (
    DeviceBufferFootprint,
    measure_buffer_footprint,
    resident_bytes_by_device,
)
from _lcm.transition_checks import _SerialValidationRequired
from _lcm.typing import FlatParams, InitialConditions, PytreeValue
from _lcm.utils.logging import get_logger
from lcm import AgeGrid, Model
from lcm.exceptions import ExecutionPlanningError, InvalidInitialConditionsError
from tests.params._process_params import process_params
from tests.simulation.initial_conditions._models import make_asymmetric_state_model


def _case(*, n_agents: int = 1) -> tuple[Model, FlatParams, InitialConditions]:
    """Build tiny real canonical inputs without a solve or replay payload."""
    model = make_asymmetric_state_model()
    params = process_params(
        params={"discount_factor": 0.95}, params_template=model._params_template
    )
    initial = frozendict(
        {
            "regime_id": jnp.zeros(n_agents, dtype=jnp.int32),
            "age": jnp.zeros(n_agents, dtype=canonical_float_dtype()),
            "wealth": jnp.ones(n_agents, dtype=canonical_float_dtype()),
            "health": jnp.zeros(n_agents, dtype=jnp.int32),
        }
    )
    return model, params, initial


def test_runtime_checks_disabled_release_preflight_unit_on_structural_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid initial structure still raises and releases its admitted buffers."""
    model, params, initial = _case()
    invalid = frozendict(
        {**initial, "regime_id": jnp.full_like(initial["regime_id"], 999)}
    )
    np.testing.assert_array_equal(invalid["regime_id"], [999])
    captured: list[SimulationMemory] = []
    original = initial_module._preflight_memory

    def capture(
        *,
        execution: ResolvedExecution | None,
        retained_footprint: DeviceBufferFootprint | None,
        initial_conditions: InitialConditions,
        flat_params: FlatParams,
        regimes: frozendict[initial_module.RegimeName, initial_module.Regime],
        regime_names_to_ids: initial_module.RegimeNamesToIds,
        ages: initial_module.TimeAxis,
        producers: initial_module.ProfiledSimulationOperations | None = None,
        supplied_frames: SuppliedEntryFrames | None = None,
    ) -> SimulationMemory | None:
        memory = original(
            execution=execution,
            retained_footprint=retained_footprint,
            initial_conditions=initial_conditions,
            flat_params=flat_params,
            regimes=regimes,
            regime_names_to_ids=regime_names_to_ids,
            ages=ages,
            producers=producers,
            supplied_frames=supplied_frames,
        )
        assert memory is not None
        captured.append(memory)
        return memory

    monkeypatch.setattr(initial_module, "_preflight_memory", capture)
    assert model.ages is not None
    with pytest.raises(InvalidInitialConditionsError, match="regime"):
        validate_simulation_inputs(
            initial_conditions=invalid,
            regimes=model._regimes,
            regime_names_to_ids=model.regime_names_to_ids,
            flat_params=params,
            ages=model.ages,
            logger=get_logger(log_level="off", runtime_checks=False),
            execution=dataclasses.replace(model._execution, device_memory_bytes=2**25),
            retained_footprint=measure_buffer_footprint(tree=(invalid, params)),
        )
    assert len(captured) == 1
    assert captured[0].unit_inputs == ()
    assert captured[0].derived == ()


@pytest.mark.parametrize("relevant_bad_code", [False, True])
def test_metadata_words_preserve_exact_ages_and_filter_codes_by_cohort(
    *,
    relevant_bad_code: bool,
) -> None:
    """Preserve age bits and ignore invalid codes outside the owning cohort."""
    dtype = np.dtype(canonical_float_dtype())
    ages = np.array(
        [0.0, -0.0, np.nextafter(dtype.type(1), dtype.type(2))], dtype=dtype
    )
    # Canonical mapping order is deliberately different from agent order.
    ids = np.array([7, 2, 7], dtype=np.int32)
    codes = np.array([1, 999, -1 if relevant_bad_code else 0], dtype=np.int32)
    actual = _pack_initial_summary(
        regime_ids=jnp.asarray(ids),
        age_values=jnp.asarray(ages),
        canonical_ids=(jnp.int32(2), jnp.int32(7)),
        discrete_values=(jnp.asarray(codes),),
        discrete_specs=(("status", (0, 1), (1,)),),
    )
    expected = np.concatenate(
        (
            np.array([2, 7, 7, 2, 7], dtype=np.int32),
            ages.view(np.int32),
            np.array([int(relevant_bad_code)], dtype=np.int32),
        )
    )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        np.asarray(actual)[5:-1].view(dtype).view(np.uint8), ages.view(np.uint8)
    )


def _read_fractional_age_cohorts(*, age: float) -> _InitialCohorts:
    """Read cohorts for one agent at `age` on a grid with a fractional age."""
    model, _, initial = _case()
    _returned, _memory = _read_initial_cohorts(
        initial_conditions=frozendict(
            {
                **initial,
                "age": jnp.array([age], dtype=canonical_float_dtype()),
            }
        ),
        regimes=model._regimes,
        regime_names_to_ids=model.regime_names_to_ids,
        ages=AgeGrid(exact_values=(0, Fraction(1, 3), 1)),
        memory=None,
    )
    return _returned


def test_read_initial_cohorts_resolves_fractional_grid_age_in_active_precision() -> (
    None
):
    """A fractional grid age resolves to its period in either float precision."""
    metadata = _read_fractional_age_cohorts(age=float(Fraction(1, 3)))
    assert metadata.periods == (1,)


def test_read_initial_cohorts_defers_off_grid_fractional_age_to_serial_validation() -> (
    None
):
    """An off-grid fractional age resolves to no period and is left to serial checks."""
    with pytest.raises(_SerialValidationRequired):
        _read_fractional_age_cohorts(age=0.3)


@pytest.mark.parametrize(
    "error_type", [ExecutionPlanningError, MemoryError, jax.errors.JaxRuntimeError]
)
def test_resource_failures_never_select_serial_diagnostics(
    *, monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    """Refusal and resource exhaustion propagate by identity without a retry."""
    model, params, initial = _case()
    expected = error_type("resource sentinel")

    def denied[Ignored](**_kwargs: Ignored) -> None:
        raise expected

    def forbidden[Ignored](**_kwargs: Ignored) -> None:
        pytest.fail("Resource failure selected serial validation.")

    monkeypatch.setattr(initial_module, "_pack_initial_summary", denied)
    monkeypatch.setattr(initial_module, "validate_initial_conditions", forbidden)
    assert model.ages is not None
    with pytest.raises(error_type) as caught:
        validate_simulation_inputs(
            initial_conditions=initial,
            regimes=model._regimes,
            regime_names_to_ids=model.regime_names_to_ids,
            flat_params=params,
            ages=model.ages,
            logger=get_logger(log_level="debug"),
        )
    assert caught.value is expected


def test_summary_allocation_is_refused_before_dispatch_and_inputs_survive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real admission refuses an unfunded summary and accepts generous headroom."""
    model, params, initial = _case(n_agents=1024)
    generous = dataclasses.replace(model._execution, device_memory_bytes=2**25)
    empty = DeviceBufferFootprint(spans=frozendict({}))
    assert model.ages is not None
    memory = _preflight_memory(
        execution=generous,
        retained_footprint=empty,
        initial_conditions=initial,
        flat_params=params,
        regimes=model._regimes,
        regime_names_to_ids=model.regime_names_to_ids,
        ages=model.ages,
    )
    assert memory is not None
    resident = max(
        resident_bytes_by_device(
            live=memory.inputs,
            arguments=empty,
            devices=memory.devices,
        ).values()
    )
    packed_bytes = (2 + 1024 + 1024 * initial["age"].dtype.itemsize // 4 + 1) * 4
    tight = dataclasses.replace(
        generous, device_memory_bytes=resident + packed_bytes // 2
    )
    dispatched = []
    original = jax.stages.Compiled.__call__

    def observe(
        self: jax.stages.Compiled, *args: PytreeValue, **kwargs: PytreeValue
    ) -> PytreeValue:
        dispatched.append(self)
        return original(self, *args, **kwargs)

    def forbidden[Ignored](**_kwargs: Ignored) -> None:
        pytest.fail("A valid budget witness selected unprofiled serial diagnostics.")

    monkeypatch.setattr(jax.stages.Compiled, "__call__", observe)
    monkeypatch.setattr(initial_module, "validate_initial_conditions", forbidden)

    def validate(execution: ResolvedExecution) -> None:
        assert model.ages is not None
        validate_simulation_inputs(
            initial_conditions=initial,
            regimes=model._regimes,
            regime_names_to_ids=model.regime_names_to_ids,
            flat_params=params,
            ages=model.ages,
            logger=get_logger(log_level="debug"),
            retained_footprint=empty,
            execution=execution,
        )

    with pytest.raises(ExecutionPlanningError):
        validate(tight)
    assert not dispatched
    validate(generous)
    assert dispatched
    for name, values in initial.items():
        assert not values.is_deleted()
        np.testing.assert_array_equal(
            values, np.full(1024, int(name == "wealth"), dtype=values.dtype)
        )


def _charged_bytes(*, memory: SimulationMemory) -> int:
    """Charge the memory's snapshot on its budgeted devices."""
    return sum(
        resident_bytes_by_device(
            live=memory.budget_snapshot(),
            arguments=DeviceBufferFootprint(spans=frozendict({})),
            devices=memory.devices,
        ).values()
    )


def test_a_serial_retry_drops_the_holds_of_the_failed_cohort_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What a failed, caught read held goes with its exception.

    The cohort read holds its summary and then asks for the serial route. The
    next admission, the seeded-role read, is charged against the memory as it
    stood before the failed read: the failed read's holds are neither charged
    nor kept alive. (A memory shared by reference kept them charged and alive
    until the preflight unit closed.)
    """
    model, params, initial = _case(n_agents=4)
    original_read = initial_module._read_initial_cohorts
    original_roles = initial_module._initial_own_member
    before: list[SimulationMemory | None] = []
    failed_charges: list[int] = []
    failed_holds: list[weakref.ReferenceType[jax.Array]] = []
    next_memories: list[SimulationMemory | None] = []

    def read_then_retry(
        **kwargs: Unpack[_CohortReadInputs],
    ) -> tuple[initial_module._InitialCohorts, SimulationMemory | None]:
        before.append(kwargs["memory"])
        _, held = original_read(**kwargs)
        assert held is not None
        failed_charges.append(_charged_bytes(memory=held))
        failed_holds.extend(
            weakref.ref(leaf)
            for leaf in jax.tree.leaves(held.held)
            if isinstance(leaf, jax.Array)
        )
        raise _SerialValidationRequired

    def read_roles(
        **kwargs: Unpack[_RoleReadInputs],
    ) -> tuple[jax.Array, SimulationMemory | None]:
        next_memories.append(kwargs["memory"])
        return original_roles(**kwargs)

    monkeypatch.setattr(initial_module, "_read_initial_cohorts", read_then_retry)
    monkeypatch.setattr(initial_module, "_initial_own_member", read_roles)
    assert model.ages is not None
    validate_simulation_inputs(
        initial_conditions=initial,
        regimes=model._regimes,
        regime_names_to_ids=model.regime_names_to_ids,
        flat_params=params,
        ages=model.ages,
        logger=get_logger(log_level="off", runtime_checks=False),
        execution=dataclasses.replace(model._execution, device_memory_bytes=2**25),
        retained_footprint=measure_buffer_footprint(tree=(initial, params)),
    )
    gc.collect()

    (previous,) = before
    (following,) = next_memories
    assert previous is not None
    assert following is previous
    assert _charged_bytes(memory=following) < failed_charges[0]
    assert failed_holds
    assert all(reference() is None for reference in failed_holds)


class _CohortReadInputs(TypedDict):
    initial_conditions: InitialConditions
    regimes: frozendict[initial_module.RegimeName, initial_module.Regime]
    regime_names_to_ids: initial_module.RegimeNamesToIds
    ages: initial_module.TimeAxis
    memory: SimulationMemory | None


class _RoleReadInputs(TypedDict):
    initial_conditions: InitialConditions
    regimes: frozendict[initial_module.RegimeName, initial_module.Regime]
    regime_names_to_ids: initial_module.RegimeNamesToIds
    memory: SimulationMemory | None
