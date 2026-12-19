"""Forward diagnostic operations must admit allocation with current carry live."""

import dataclasses
import inspect
import logging
from collections.abc import Callable
from typing import Unpack

import jax
import jax._src.core
import jax.core
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import ArrayLike

import _lcm.simulation.simulate as simulation
import _lcm.solution.validate_V as validation
from _lcm.engine import PeriodRegimeSimulationData
from _lcm.simulation import diagnostic_operations as diagnostics
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.residency import measure_buffer_footprint, resident_bytes_by_device
from _lcm.solution.validate_V import validate_V, value_function_nan_error
from _lcm.typing import RegimeIdsToNames
from _lcm.utils.logging import LogLevel, get_logger, log_regime_transition_counts
from lcm.exceptions import ExecutionPlanningError, InvalidValueFunctionError
from lcm.result import SimulationResult
from lcm.typing import BoolND, FloatND, Int1D
from tests.simulation._callback_types import (
    DiagnosticEnrichment,
    DiagnosticInputs,
    PeriodValidation,
)
from tests.simulation.test_budget_lifecycle import (
    _LifecycleRegimeId,
    _stateful_target_model,
)
from tests.simulation.test_population_allocation_budget import (
    _forbid_concrete,
    _memory,
    _UnadmittedAllocationError,
)


class _AdmissionObservedError(Exception):
    """Stop the public run exactly where the intended budget refusal was checked."""


@pytest.fixture(scope="module")
def public_simulation() -> Callable[..., SimulationResult]:
    model = _stateful_target_model()
    params = {"alive": {"koopmans_aggregator": {"discount_factor": 0.0}}}
    initial = {
        "wealth": jnp.asarray([1.0, 2.0, 3.0]),
        "age": jnp.zeros(3),
        "regime_id": jnp.full(3, _LifecycleRegimeId.alive, dtype=jnp.int32),
    }
    solution = model.solve(params=params, log_level="off")

    def run(*, log_level: LogLevel = "debug") -> SimulationResult:
        return model.simulate(
            params=params,
            initial_conditions=initial,
            solution=solution,
            seed=17,
            log_level=log_level,
        )

    return run


@pytest.mark.parametrize(
    "operation",
    [
        "_validate_period_values",
        "_validate_simulated_value",
        "profiled_transition_counts",
    ],
)
def test_public_diagnostic_refuses_before_concrete_allocation(
    *,
    monkeypatch: pytest.MonkeyPatch,
    public_simulation: Callable[..., SimulationResult],
    operation: str,
) -> None:
    """A real completed period reaches admission before any diagnostic dispatch."""
    original = getattr(simulation, operation)
    reached: list[str] = []
    if operation == "_validate_simulated_value":
        period_validation = simulation._validate_period_values

        def inject_nan(
            **arguments: Unpack[PeriodValidation],
        ) -> SimulationMemory | None:
            rows = arguments["period_results"]
            arguments["period_results"] = tuple(
                (
                    name,
                    dataclasses.replace(data, V_arr=jnp.full_like(data.V_arr, jnp.nan)),
                )
                for name, data in rows
            )
            return period_validation(**arguments)

        monkeypatch.setattr(simulation, "_validate_period_values", inject_nan)

    def inspect_admission(**arguments: Unpack[DiagnosticInputs]) -> None:
        reached.append(operation)
        memory = arguments["memory"]
        assert memory is not None
        # The operation admits against the memory it is handed.
        arguments["memory"] = dataclasses.replace(memory, budget_bytes=1)
        with monkeypatch.context() as guard:
            flags = simulation.non_finite_by_regime
            where = jnp.where

            def guard_flags(
                *, values: tuple[FloatND, ...], in_regime: tuple[BoolND, ...]
            ) -> BoolND:
                operands = {"values": values, "in_regime": in_regime}
                if not any(
                    isinstance(leaf, jax.core.Tracer)
                    for leaf in jax.tree.leaves(operands)
                ):
                    raise _UnadmittedAllocationError("Unprofiled period flag dispatch")
                return flags(values=values, in_regime=in_regime)

            # keyword-only-exempt: library-callback=jax.numpy.where
            def guard_where(
                condition: ArrayLike, x: ArrayLike, y: ArrayLike, /
            ) -> jax.Array:
                if not isinstance(condition, jax.core.Tracer):
                    raise _UnadmittedAllocationError("Unprofiled owned-value mask")
                return where(condition, x, y)

            guard.setattr(simulation, "non_finite_by_regime", guard_flags)
            guard.setattr(jnp, "where", guard_where)
            guard.setattr(jax, "device_put", _forbid_concrete)
            guard.setattr(
                jax._src.core.EvalTrace, "process_primitive", _forbid_concrete
            )
            with pytest.raises(_UnadmittedAllocationError):
                jnp.zeros(3)
            with pytest.raises(ExecutionPlanningError):
                original(**arguments)
        raise _AdmissionObservedError

    monkeypatch.setattr(simulation, operation, inspect_admission)
    with pytest.raises(_AdmissionObservedError):
        public_simulation()
    assert reached == [operation]


def test_period_diagnostics_charge_new_carry_after_last_unit_closes(
    *,
    monkeypatch: pytest.MonkeyPatch,
    public_simulation: Callable[..., SimulationResult],
) -> None:
    """Current state, membership, role and RNG arrays survive the unit handoff.

    The transition counts start from the period's final current membership, so
    the array they read is the `agent_regime_ids` resident at validation.
    """
    original = simulation._validate_period_values
    original_counts = simulation.log_regime_transition_counts
    inspected: list[bool] = []
    validated_memberships: list[Int1D] = []
    counted_memberships: list[Int1D] = []

    def observe(**arguments: Unpack[PeriodValidation]) -> SimulationMemory | None:
        frame = inspect.currentframe()
        assert frame is not None
        assert frame.f_back is not None
        caller = frame.f_back.f_locals
        roots = tuple(
            caller[name]
            for name in (
                "states",
                "agent_regime_ids",
                "new_agent_regime_ids",
                "own_member",
                "new_own_member",
                "key",
                "taste_key",
                "age",
            )
        )
        expected = measure_buffer_footprint(tree=roots)
        memory = arguments["memory"]
        assert memory is not None
        observed = memory.snapshot()
        missing = resident_bytes_by_device(
            live=expected, arguments=observed, devices=memory.devices
        )
        assert not any(missing.values()), missing
        inspected.append(True)
        validated_memberships.append(caller["agent_regime_ids"])
        return original(**arguments)

    def count(
        *,
        logger: logging.Logger,
        prev_regime_ids: Int1D,
        new_regime_ids: Int1D,
        regime_ids_to_names: RegimeIdsToNames,
        counts: tuple[tuple[int, ...], ...] | None = None,
    ) -> None:
        counted_memberships.append(prev_regime_ids)
        original_counts(
            logger=logger,
            prev_regime_ids=prev_regime_ids,
            new_regime_ids=new_regime_ids,
            regime_ids_to_names=regime_ids_to_names,
            counts=counts,
        )

    monkeypatch.setattr(simulation, "_validate_period_values", observe)
    monkeypatch.setattr(simulation, "log_regime_transition_counts", count)
    public_simulation()
    assert inspected
    assert len(counted_memberships) == len(validated_memberships)
    assert all(
        counted is validated
        for counted, validated in zip(
            counted_memberships, validated_memberships, strict=True
        )
    )


@pytest.mark.parametrize("collective", [False, True])
def test_profiled_value_flags_and_count_preserve_owned_rows(
    *, collective: bool
) -> None:
    value = jnp.asarray([[1.0, jnp.nan], [jnp.nan, jnp.inf], [jnp.inf, -0.0]])
    if not collective:
        value = value[:, 0]
    mask = jnp.asarray([True, False, True])
    memory = _memory(inputs=(value, mask), budget=1_000_000)
    flags, _ = memory.run(
        function=diagnostics.period_value_flags,
        arguments=frozendict({"values": (value,), "in_regime": (mask,)}),
        agent_arg_names=("values", "in_regime"),
    )
    count, _ = memory.run(
        function=diagnostics.owned_value_nan_count,
        arguments=frozendict({"value": value, "in_regime": mask}),
        agent_arg_names=("value", "in_regime"),
    )
    np.testing.assert_array_equal(flags, [[collective], [True]])
    assert int(count) == int(collective)
    assert count.dtype == jnp.sum(jnp.asarray([True])).dtype
    if collective:
        with pytest.raises(InvalidValueFunctionError) as original:
            simulation._validate_simulated_value(
                value=value,
                agent_ids_in_regime=mask,
                age=jnp.asarray(0, dtype=jnp.int32),
                regime_name="alive",
                logger=get_logger(log_level="debug"),
            )
        with pytest.raises(InvalidValueFunctionError) as profiled:
            simulation._validate_simulated_value(
                value=value,
                agent_ids_in_regime=mask,
                age=jnp.asarray(0, dtype=jnp.int32),
                regime_name="alive",
                logger=get_logger(log_level="debug"),
                memory=memory,
            )
        assert str(profiled.value) == str(original.value)
        assert "1 of 6 values are NaN" in str(profiled.value)


def test_profiled_transition_counts_keep_exact_sorted_messages(
    caplog: pytest.LogCaptureFixture,
) -> None:
    previous = jnp.asarray([5, -1, 2, 5, 2], dtype=jnp.int32)
    current = jnp.asarray([2, 2, 5, 5, 2], dtype=jnp.int32)
    names = frozendict({5: "five", 2: "two"})
    memory = _memory(inputs=(previous, current), budget=1_000_000)
    counts, _ = diagnostics.profiled_transition_counts(
        memory=memory,
        prev_regime_ids=previous,
        new_regime_ids=current,
        sorted_ids=(2, 5),
    )
    assert counts == ((1, 1), (1, 1))
    logger = get_logger(log_level="debug")
    with caplog.at_level(logging.DEBUG, logger="lcm"):
        log_regime_transition_counts(
            logger=logger,
            prev_regime_ids=previous,
            new_regime_ids=current,
            regime_ids_to_names=names,
        )
        log_regime_transition_counts(
            logger=logger,
            prev_regime_ids=previous,
            new_regime_ids=current,
            regime_ids_to_names=names,
            counts=counts,
        )
    messages = [record.getMessage() for record in caplog.records]
    assert (
        messages[-2]
        == messages[-1]
        == (
            "  transitions:\n  - two → two = 1\n  - two → five = 1\n"
            "  - five → two = 1\n  - five → five = 1"
        )
    )


@pytest.mark.parametrize("level", ["off", "warning", "progress", "debug"])
@pytest.mark.parametrize("runtime_checks", [False, True])
def test_period_diagnostic_levels_and_error_order_are_preserved(
    *, caplog: pytest.LogCaptureFixture, level: LogLevel, runtime_checks: bool
) -> None:
    mask = jnp.asarray([True, True, False])
    first = jnp.asarray([jnp.nan, 1.0, jnp.nan])
    second = jnp.asarray([jnp.inf, 2.0, jnp.nan])
    records = tuple(
        (
            name,
            PeriodRegimeSimulationData(
                V_arr=value,
                actions=frozendict({}),
                states=frozendict({}),
                in_regime=mask,
                own_member=jnp.full(3, -1, dtype=jnp.int32),
                nested_policy_fallback=jnp.zeros(3, dtype=bool),
            ),
        )
        for name, value in (("first", first), ("second", second))
    )
    memory = _memory(
        inputs=(first, second, mask), budget=1_000_000 if runtime_checks else 1
    )
    logger = get_logger(log_level=level, runtime_checks=runtime_checks)
    age = jnp.asarray(0, dtype=jnp.int32)
    if runtime_checks:
        with pytest.raises(InvalidValueFunctionError, match="1 of 3 values are NaN"):
            simulation._validate_period_values(
                logger=logger,
                age=age,
                age_label="0",
                period_results=records,
                memory=memory,
            )
    else:
        simulation._validate_period_values(
            logger=logger,
            age=age,
            age_label="0",
            period_results=records,
            memory=memory,
        )
    warnings = [
        record.getMessage()
        for record in caplog.records
        if "NaN/Inf in V_arr" in record.getMessage()
    ]
    assert warnings == (
        []
        if not runtime_checks or level == "off"
        else [
            "NaN/Inf in V_arr for regime 'first' at age 0",
            "NaN/Inf in V_arr for regime 'second' at age 0",
        ]
    )
    assert len(memory.operations.cache) == (2 if runtime_checks else 0)


def test_host_nan_report_keeps_exception_payload_and_enrichment_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = frozendict({})
    seen: list[InvalidValueFunctionError] = []

    def enrich(**arguments: Unpack[DiagnosticEnrichment]) -> None:
        error = arguments["exc"]
        assert error.partial_solution is payload
        seen.append(error)
        error.add_note("enrichment ran after exception construction")

    monkeypatch.setattr(validation, "_enrich_with_diagnostics", enrich)
    value = jnp.asarray([jnp.nan, 1.0])
    with pytest.raises(InvalidValueFunctionError) as caught:
        validate_V(
            V_arr=value,
            age=20.0,
            regime_name="alive",
            partial_solution=payload,
            entered_process_names=frozenset({"z", "a"}),
            compute_intermediates=frozendict,
            state_action_space=simulation.StateActionSpace(
                states=frozendict({}),
                discrete_actions=frozendict({}),
                continuous_actions=frozendict({}),
                state_and_discrete_action_names=(),
            ),
        )
    expected = value_function_nan_error(
        n_nan=1,
        total=2,
        age=20.0,
        regime_name="alive",
        partial_solution=payload,
        entered_process_names=frozenset({"z", "a"}),
    )
    assert type(caught.value) is type(expected) is InvalidValueFunctionError
    assert str(caught.value) == str(expected)
    assert "'a', 'z'" in str(expected)
    assert caught.value.partial_solution is expected.partial_solution is payload
    assert seen == [caught.value]
    assert caught.value.__notes__ == ["enrichment ran after exception construction"]


@pytest.mark.parametrize("level", ["off", "warning", "progress", "debug"])
@pytest.mark.parametrize("runtime_checks", [False, True])
def test_diagnostic_bindings_lower_actual_operations_without_allocating(
    *, monkeypatch: pytest.MonkeyPatch, level: LogLevel, runtime_checks: bool
) -> None:
    value = jnp.asarray([1.0, jnp.nan, 3.0])
    mask = jnp.asarray([True, False, True])
    ids = jnp.asarray([2, 5, 2], dtype=jnp.int32)
    memory = _memory(inputs=(value, mask, ids), budget=1_000_000)
    abstract = jax.tree.map(
        lambda array: jax.ShapeDtypeStruct(
            array.shape, array.dtype, sharding=array.sharding
        ),
        (value, mask, ids),
    )
    with monkeypatch.context() as guard:
        guard.setattr(jax, "device_put", _forbid_concrete)
        guard.setattr(jax._src.core.EvalTrace, "process_primitive", _forbid_concrete)
        with pytest.raises(_UnadmittedAllocationError):
            jnp.zeros(3)
        bindings = diagnostics.diagnostic_bindings(
            values=(abstract[0],),
            in_regime=(abstract[1],),
            prev_regime_ids=abstract[2],
            new_regime_ids=abstract[2],
            sorted_ids=(2, 5),
            log_level=level,
            runtime_checks=runtime_checks,
        )
        profiles = tuple(
            memory.operations.prepare_abstract(
                function=binding.function,
                arguments=binding.arguments,
                agent_arg_names=binding.agent_arg_names,
                static_arguments=binding.static_arguments,
                agent_outputs=binding.agent_outputs,
                devices=memory.agent_devices,
            )
            for binding in bindings
        )
    expected_functions = (
        (diagnostics.period_value_flags, diagnostics.owned_value_nan_count)
        if runtime_checks
        else ()
    ) + ((diagnostics.transition_counts,) if level == "debug" else ())
    assert tuple(binding.function for binding in bindings) == expected_functions
    expected_shapes = (((2, 1), ()) if runtime_checks else ()) + (
        ((2, 2),) if level == "debug" else ()
    )
    assert (
        tuple(profile.executable.out_info.shape for profile in profiles)
        == expected_shapes
    )
    assert all(profile.peak_bytes > 0 for profile in profiles)
    with pytest.raises(ExecutionPlanningError, match="abstract"):
        diagnostics.DiagnosticBinding(
            function=diagnostics.owned_value_nan_count,
            arguments=frozendict({"value": value, "in_regime": mask}),
            agent_arg_names=("value", "in_regime"),
        )


def test_budgeted_transition_counts_are_indexed_by_ascending_regime_id() -> None:
    """Row and column `i` of the counts belong to the `i`-th smallest regime id."""
    prev = jnp.asarray([0, 0, 1], dtype=jnp.int32)
    new = jnp.asarray([1, 1, 1], dtype=jnp.int32)
    logger = logging.getLogger("lcm.test_transition_counts")
    logger.setLevel(logging.DEBUG)
    counts, _memory_after = simulation._transition_counts(
        logger=logger,
        prev_regime_ids=prev,
        new_regime_ids=new,
        regime_ids_to_names=frozendict({1: "retired", 0: "working"}),
        memory=_memory(inputs=(prev, new), budget=1_000_000),
    )
    assert counts == ((0, 2), (0, 1))
