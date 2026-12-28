"""Publish finite-support expectations without contributions from null events."""

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

import lcm.model as model_module
from _lcm.solution.host_values import DerivedValueEntry, HostValueEntry
from lcm import ExecutionConfig, Model, load_solution
from lcm.exceptions import ExecutionPlanningError
from lcm.result import SimulationResult
from lcm.shocks import PhysicalValues
from lcm.solver_api import LoadState, SolutionResult, ValueStore
from lcm.typing import FloatND, RegimeName
from tests.simulation._node_axis_models import (
    _probe_model,
    _saving_life_cycle_model,
    _two_axis_model,
)


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_zero_mass_node_cannot_poison_a_mixed_solver_reader() -> None:
    """Adding an unrelated EGM reader cannot change the probe's expectation."""
    values = []
    for mixed in (False, True):
        model = _probe_model(
            mixed=mixed, nodes=(0.0, 1.0), weights=(1.0, 0.0), bad_node=1.0, payoff=4.0
        )
        result = model.solve(
            params={"discount_factor": 1.0} if mixed else {},
            log_level="off",
            runtime_checks=False,
            max_compilation_workers=1,
        )
        values.append(float(np.asarray(result.values[0]["probe"])[..., 0]))
    np.testing.assert_array_equal(values, [4.0, 4.0])


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize(
    ("nodes", "weights", "bad_node", "payoff"),
    [
        ((1.0, 0.0), (0.0, 1.0), 1.0, 4.0),  # declaration permutation
        ((0.0, 1.0), (0.0, 1.0), 0.0, -3.0),  # null low node, finite translation
        ((0.0, 0.5, 1.0), (0.5, 0.0, 0.5), 0.5, 8.0),  # null interior node
        ((0.0, 1.0), (0.75, 0.25), 1.0, 4.0),  # positive mass must retain -inf
        ((0.0, 1.0), (0.75, 0.25), 2.0, 4.0),  # all finite, positive fast path
    ],
)
def test_zero_mass_publication_class(
    *,
    nodes: tuple[float, ...],
    weights: tuple[float, ...],
    bad_node: float,
    payoff: float,
) -> None:
    model = _probe_model(
        mixed=True, nodes=nodes, weights=weights, bad_node=bad_node, payoff=payoff
    )
    result = model.solve(
        params={"discount_factor": 1.0},
        log_level="off",
        runtime_checks=False,
        max_compilation_workers=1,
    )
    actual = float(np.asarray(result.values[0]["probe"])[..., 0])
    # An independent finite-support oracle, with null events omitted by definition.
    positive_bad = any(
        w > 0 and z == bad_node for z, w in zip(nodes, weights, strict=True)
    )
    if positive_bad:
        assert np.isneginf(actual)
    else:
        np.testing.assert_array_equal(actual, payoff)


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize("reverse", [False, True])
def test_two_null_axes_keep_ordinary_state_and_simulation_publication(
    *, reverse: bool
) -> None:
    """A product of null-event rules reduces two axes and keeps the offset axis.

    Positive support is the single joint point (eps, eta)=(0,0), so the literal
    expectation is exactly 4+offset, independent of axis declaration order.
    Replaying the same positive-support point also traverses present_simulation.
    """
    model = _two_axis_model(reverse=reverse)
    params = {"discount_factor": 1.0}
    solution = model.solve(
        params=params,
        log_level="off",
        runtime_checks=False,
        max_compilation_workers=1,
    )
    expected = np.asarray([5.0, 6.0])
    np.testing.assert_array_equal(solution.values[0]["probe"][..., 0], expected)
    dtype = jnp.asarray(0.0).dtype
    frame = model.simulate(
        params=params,
        solution=solution,
        initial_conditions={
            "offset": np.asarray([1.0, 2.0], dtype=dtype),
            "wealth": np.ones(2, dtype=dtype),
            "age": np.zeros(2, dtype=np.int32),
            "regime_id": np.full(2, model.regime_names_to_ids["probe"], dtype=np.int32),
            "eps": PhysicalValues(values=np.zeros(2, dtype=dtype)),
            "eta": PhysicalValues(values=np.zeros(2, dtype=dtype)),
        },
        seed=17,
        log_level="off",
        runtime_checks=False,
    )
    np.testing.assert_array_equal(
        frame.step_to_regime_to_V_arr[0]["probe"][..., 0], expected
    )
    realized = frame.raw_results["probe"][0]
    np.testing.assert_array_equal(realized.V_arr[..., 0], expected)
    np.testing.assert_array_equal(realized.shocks["eps"], np.zeros(2))
    np.testing.assert_array_equal(realized.shocks["eta"], np.zeros(2))


def _recording[**P, Progress](
    *,
    function: Callable[P, tuple[SimulationResult, Progress]],
    built: list[tuple[SimulationResult, int, int]],
) -> Callable[P, tuple[SimulationResult, Progress]]:
    """Return `function` noting each result it builds and two of its fields."""

    def recorded(
        *args: P.args, **kwargs: P.kwargs
    ) -> tuple[SimulationResult, Progress]:
        result, progress = function(*args, **kwargs)
        built.append((result, id(result._raw_results), id(result._metadata)))
        return result, progress

    return recorded


def test_presenting_a_simulation_leaves_the_engines_result_as_it_was_built(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The published result is another object; the engine's one keeps its fields."""
    model = _two_axis_model(reverse=False)
    params = {"discount_factor": 1.0}
    built: list[tuple[SimulationResult, int, int]] = []
    monkeypatch.setattr(
        model_module,
        "simulate_with_progress",
        _recording(function=model_module.simulate_with_progress, built=built),
    )
    dtype = jnp.asarray(0.0).dtype
    published = model.simulate(
        params=params,
        initial_conditions={
            "offset": np.asarray([1.0, 2.0], dtype=dtype),
            "wealth": np.ones(2, dtype=dtype),
            "age": np.zeros(2, dtype=np.int32),
            "regime_id": np.full(2, model.regime_names_to_ids["probe"], dtype=np.int32),
            "eps": PhysicalValues(values=np.zeros(2, dtype=dtype)),
            "eta": PhysicalValues(values=np.zeros(2, dtype=dtype)),
        },
        seed=17,
        log_level="off",
        runtime_checks=False,
    )

    ((engine_result, raw_results, metadata),) = built
    assert published is not engine_result
    assert id(engine_result._raw_results) == raw_results
    assert id(engine_result._metadata) == metadata
    assert "eps" in published.raw_results["probe"][0].shocks


type _Storage = Literal["device", "host", "disk"]


def _stored_model(*, storage: _Storage, directory: Path, budgeted: bool) -> Model:
    return _saving_life_cycle_model(
        ExecutionConfig(
            value_storage=directory if storage == "disk" else storage,
            axis_widths={"agent": 2},
            device_memory_bytes=2**28 if budgeted else None,
        )
    )


def _simulated(*, model: Model, solution: SolutionResult | None) -> SimulationResult:
    n_agents = 4
    return model.simulate(
        params={"discount_factor": 0.9},
        solution=solution,
        initial_conditions={
            "wealth": np.linspace(0.5, 2.0, n_agents, dtype=jnp.asarray(0.0).dtype),
            "age": np.zeros(n_agents, dtype=np.int32),
            "regime_id": np.full(
                n_agents, model.regime_names_to_ids["child"], dtype=np.int32
            ),
        },
        seed=3,
        log_level="off",
    )


def _load_states(solution: SolutionResult) -> frozenset[LoadState]:
    values = solution.values
    assert isinstance(values, ValueStore)
    return frozenset(
        values.load_state(step=step, regime=regime)
        for step, regimes in values.items()
        for regime in regimes
    )


def _value_bytes(
    result: SolutionResult | SimulationResult,
) -> dict[tuple[int, RegimeName], tuple[tuple[int, ...], bytes]]:
    values = (
        result.values
        if isinstance(result, SolutionResult)
        else result.step_to_regime_to_V_arr
    )
    return {
        (step, regime): (value.shape, np.asarray(value).tobytes())
        for step, regimes in values.items()
        for regime, value in regimes.items()
    }


@pytest.mark.parametrize("budgeted", [False, True], ids=["unbudgeted", "budgeted"])
@pytest.mark.parametrize("storage", ["device", "host", "disk"])
def test_values_of_a_model_with_shocks_stay_where_the_solve_stored_them(
    *, storage: _Storage, budgeted: bool, tmp_path: Path
) -> None:
    """Neither publishing nor simulating places the stored values on the device.

    The values, one per age, and the panel are those of device storage, whether the
    model simulates its own solution, solves on the way or restores a saved one.
    """
    reference_model = _stored_model(
        storage="device", directory=tmp_path, budgeted=False
    )
    reference = _simulated(model=reference_model, solution=None)
    assert reference.solution is not None
    want = _value_bytes(reference.solution)
    assert len(want) == 5
    model = _stored_model(storage=storage, directory=tmp_path, budgeted=budgeted)

    solution = model.solve(params={"discount_factor": 0.9}, log_level="off")
    loaded = load_solution(path=solution.save(path=tmp_path / "saved.h5"))
    results = [
        _simulated(model=model, solution=given) for given in (None, solution, loaded)
    ]

    assert results[0].solution is not None
    stored = LoadState.LOADED if storage == "device" else LoadState.UNLOADED
    assert _load_states(solution) == {stored}
    assert _load_states(results[0].solution) == {stored}
    assert _load_states(loaded) == {LoadState.UNLOADED}
    for result in results:
        assert _value_bytes(result) == want
        pd.testing.assert_frame_equal(
            result.to_dataframe(), reference.to_dataframe(), check_exact=True
        )
    assert _value_bytes(solution) == want
    assert _value_bytes(loaded) == want


def _mean_of_nodes(*, value: FloatND) -> FloatND:
    return value.mean(axis=0)


def test_values_integrated_when_read_are_refused_together_above_the_budget() -> None:
    """Two values of eight numbers fit one at a time, not together."""
    device = jax.devices()[0]
    stored = HostValueEntry(
        value=jax.device_put(
            jnp.arange(24.0).reshape(3, 8),
            jax.sharding.make_single_device_sharding(device, memory_kind="pinned_host"),
        )
    )
    dtype = stored.value.dtype
    entry = partial(
        DerivedValueEntry,
        source=stored,
        derive=_mean_of_nodes,
        layout=jax.ShapeDtypeStruct(
            (8,), dtype, sharding=jax.sharding.make_single_device_sharding(device)
        ),
        budget_bytes=12 * dtype.itemsize,
    )
    store = ValueStore(frozendict({(0, "child"): entry(), (1, "child"): entry()}))

    np.testing.assert_array_equal(store[0]["child"], np.arange(8.0, 16.0))
    with pytest.raises(ExecutionPlanningError, match="Materializing 2 stored values"):
        store.materialize()
