"""CPU assembly admits all retained chunks and every published record field."""

import dataclasses
from unittest.mock import Mock

import jax
import jax._src.core
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.engine import PeriodRegimeSimulationData
from _lcm.simulation import simulate
from _lcm.simulation.agent_groups import read_only
from _lcm.simulation.assembly import take_rows
from _lcm.simulation.initial_conditions import trim_pad_from_raw_results
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.simulate import _concatenate_chunk_results, _offload_period
from lcm.exceptions import ExecutionPlanningError
from tests.simulation.test_budget_lifecycle import _stateful_target_model
from tests.simulation.test_population_allocation_budget import (
    _forbid_concrete,
    _memory,
    _UnadmittedAllocationError,
)
from tests.test_models.deterministic.regression import get_model


def _record(*, start: int) -> PeriodRegimeSimulationData:
    return PeriodRegimeSimulationData(
        V_arr=jnp.asarray([[start, -0.0], [start + 1, jnp.nan]]),
        actions=frozendict({"action": jnp.asarray([start, start + 1.0])}),
        states=frozendict({"state": jnp.asarray([start, start + 1], dtype=jnp.int32)}),
        in_regime=jnp.asarray([True, False]),
        own_member=jnp.asarray([0, 1], dtype=jnp.int32),
        nested_policy_fallback=jnp.asarray([False, True]),
    )


def _leaves(record: PeriodRegimeSimulationData) -> tuple[jax.Array, ...]:
    return tuple(
        jax.tree.leaves(
            tuple(getattr(record, f.name) for f in dataclasses.fields(record))
        )
    )


@pytest.mark.parametrize("operation", ["concatenate", "trim"])
def test_final_assembly_refuses_before_allocation_and_preserves_every_field(
    *, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    first = _record(start=0)
    second = _record(start=2)
    originals = (_leaves(first), _leaves(second))
    chunks = [
        frozendict({"alive": frozendict({0: first})}),
        frozendict({"alive": frozendict({0: second})}),
    ]
    raw = frozendict({"alive": frozendict({0: first})})
    regimes = _stateful_target_model()._regimes
    low = _memory(inputs=originals, budget=1)
    with monkeypatch.context() as guard:
        guard.setattr(jax, "device_put", _forbid_concrete)
        guard.setattr(jax._src.core.EvalTrace, "process_primitive", _forbid_concrete)
        with pytest.raises(_UnadmittedAllocationError):
            jnp.zeros(3)
        if operation == "concatenate":
            with pytest.raises(ExecutionPlanningError):
                _concatenate_chunk_results(
                    chunk_results=tuple(chunks), regimes=regimes, memory=low
                )
        else:
            with pytest.raises(ExecutionPlanningError):
                trim_pad_from_raw_results(
                    raw_results=raw, original_n_agents=1, memory=low
                )
    generous = _memory(inputs=originals, budget=1_000_000)
    if operation == "concatenate":
        actual = _concatenate_chunk_results(
            chunk_results=tuple(chunks), regimes=regimes, memory=generous
        )[0]["alive"][0]
        expected = [
            np.concatenate([np.asarray(a), np.asarray(b)])
            for a, b in zip(*originals, strict=True)
        ]
    else:
        actual = trim_pad_from_raw_results(
            raw_results=raw, original_n_agents=1, memory=generous
        )[0]["alive"][0]
        expected = [np.asarray(a)[:1] for a in originals[0]]
    for observed, reference in zip(_leaves(actual), expected, strict=True):
        np.testing.assert_array_equal(observed, reference)
        assert observed.dtype == reference.dtype
        if np.issubdtype(reference.dtype, np.floating):
            np.testing.assert_array_equal(np.signbit(observed), np.signbit(reference))
    np.testing.assert_array_equal(first.V_arr, [[0.0, -0.0], [1.0, np.nan]])
    np.testing.assert_array_equal(second.V_arr, [[2.0, -0.0], [3.0, np.nan]])


def test_rows_offloaded_from_a_gpu_are_reordered_on_the_host() -> None:
    """A budget on a GPU does not stop the reordering of rows already on the host."""
    offloaded = jax.device_put(jnp.asarray([10.0, 11.0, 12.0]), jax.devices("cpu")[0])
    memory = dataclasses.replace(
        _memory(inputs=(offloaded,), budget=1_000_000),
        devices=(Mock(spec=jax.Device, platform="gpu"),),
    )

    reordered, _ = take_rows(
        array=offloaded,
        rows=read_only(np.asarray([2, 0, 1], dtype=np.int32)),
        memory=memory,
    )

    np.testing.assert_array_equal(reordered, [12.0, 10.0, 11.0])


def test_offloading_a_period_keeps_every_regime_copy_in_the_memory() -> None:
    """The host copy of each regime's record is owned by the returned memory."""
    first, second = _record(start=0), _record(start=2)
    memory = _memory(inputs=(_leaves(first), _leaves(second)), budget=1_000_000)
    offloaded, after = _offload_period(
        period=frozendict({"working_life": first, "dead": second}),
        regimes=get_model(n_periods=2)._regimes,
        host_device=jax.devices("cpu")[0],
        memory=memory,
    )
    assert after is not None
    for name, original in (("working_life", first), ("dead", second)):
        copy = offloaded[name]
        assert any(held is copy for held in after.held)
        for observed, reference in zip(_leaves(copy), _leaves(original), strict=True):
            np.testing.assert_array_equal(observed, reference)


def test_a_period_goes_to_the_host_in_regime_id_order(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`working_life` (id 0) is copied before `dead` (id 1), against name order."""
    regimes = get_model(n_periods=2)._regimes
    records = frozendict({"dead": _record(start=0), "working_life": _record(start=2)})
    copied: list[str] = []

    def record_offload(
        *,
        tree: PeriodRegimeSimulationData,
        host_device: jax.Device,  # noqa: ARG001 - the signature of offload_chunk
        memory: SimulationMemory | None,
    ) -> tuple[PeriodRegimeSimulationData, SimulationMemory | None]:
        copied.extend(name for name, record in records.items() if record is tree)
        return tree, memory

    monkeypatch.setattr(simulate, "offload_chunk", record_offload)
    _offload_period(
        period=records,
        regimes=regimes,
        host_device=jax.devices("cpu")[0],
        memory=None,
    )

    assert copied == ["working_life", "dead"]
