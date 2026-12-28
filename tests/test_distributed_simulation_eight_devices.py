"""A public three-device solve feeds eight-device agent simulation.

Run this file alone with JAX_NUM_CPU_DEVICES=8 and
XLA_FLAGS=--xla_force_host_platform_device_count=8. It never changes topology at
import, so an ordinary one/four-device battery skips the isolated witness.
"""

import jax
import numpy as np
import pandas as pd
import pytest

from _lcm.execution.value_transfer import ResolvedValueTransfer, ValueTransferKind
from _lcm.simulation import value_reads
from _lcm.solution.artifacts import OwnedSolutionView
from lcm import (
    AgeGrid,
    DeterministicTransition,
    DiscreteGrid,
    LinSpacedGrid,
    Model,
    Regime,
    Transition,
    fixed_transition,
)
from lcm.execution import ExecutionConfig
from lcm.solvers import GridSearch
from tests.simulation.test_independent_outer_cohorts import (
    _Kind,
    _next_regime,
    _next_wealth,
    _RegimeId,
    _utility_retired,
    _utility_working,
)

_DEFAULT_SOLVER = GridSearch()

pytestmark = pytest.mark.skipif(
    jax.default_backend() != "cpu" or jax.device_count() != 8,
    reason="Requires an isolated eight-device CPU process",
)


def _model(*, devices: tuple[int, ...], solver: GridSearch = _DEFAULT_SOLVER) -> Model:
    """Keep economic grids and state order identical in both placements."""
    return Model(
        regimes={
            "working": Regime(
                states={"wealth": LinSpacedGrid(start=1, stop=40, n_points=4)},
                actions={"consumption": LinSpacedGrid(start=1, stop=3, n_points=3)},
                functions={"utility": _utility_working},
                state_transitions={"wealth": _next_wealth},
                solver=solver,
            ),
            "retired": Regime(
                states={"wealth": LinSpacedGrid(start=1, stop=40, n_points=4)},
                functions={"utility": _utility_retired},
            ),
        },
        states={"kind": DiscreteGrid(category_class=_Kind)},
        state_transitions={"kind": fixed_transition("kind")},
        ages=AgeGrid(start=0, inclusive_stop=2, step="Y"),
        regime_id_class=_RegimeId,
        execution_config=ExecutionConfig(
            devices=devices,
            sharded_states=("kind",),
            axis_widths={"agent": 16},
        ),
        initial_nodes={0: "working"},
        edges={
            "working": Transition(
                targets={"working": 0, "retired": (0, 1)},
                law=DeterministicTransition(func=_next_regime),
            )
        },
    )


def _assert_agent_partition(*, value: jax.Array) -> None:
    """Check actual local shard indices, not just the named device set."""
    assert value.shape[0] == 16
    shards = value.addressable_shards
    assert len(shards) == 8
    assert {shard.device.id for shard in shards} == set(range(8))
    rows = []
    for shard in shards:
        indices = np.arange(16)[shard.index[0]]
        assert len(indices) == 2
        assert shard.data.shape[0] == len(indices)
        rows.extend(indices.tolist())
    assert sorted(rows) == list(range(16))


def test_three_device_solve_simulates_on_eight_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eight agent shards consume addressed copies without deleting solve values."""
    model = _model(devices=tuple(range(8)))
    reference = _model(devices=(0,))
    params = {"discount_factor": 0.5}
    solution = model.solve(params=params, log_level="off")
    reference_solution = reference.solve(params=params, log_level="off")
    originals = {
        (period, regime): (value, np.asarray(value).copy())
        for period, values in solution.values.items()
        for regime, value in values.items()
    }
    engine_view = solution._engine_view
    assert isinstance(engine_view, OwnedSolutionView)
    engine_originals = {
        (period, regime): (value, np.asarray(value).copy())
        for period, values in engine_view.values.items()
        for regime, value in values.items()
    }
    for (period, regime), (value, snapshot) in originals.items():
        assert len(value.addressable_shards) == 3
        assert not value.is_fully_replicated
        assert {shard.data.shape[0] for shard in value.addressable_shards} == {1}
        np.testing.assert_allclose(
            snapshot,
            np.asarray(reference_solution.values[period][regime]),
            rtol=8 * np.finfo(snapshot.dtype).eps,
            atol=8 * np.finfo(snapshot.dtype).eps,
        )

    initial = {
        "wealth": np.arange(20, 36, dtype=float),
        "age": np.zeros(16),
        "kind": np.arange(16, dtype=np.int32) % 3,
        "regime_id": np.zeros(16, dtype=np.int32),
    }
    transfers: list[ResolvedValueTransfer] = []
    apply = value_reads.apply_value_transfer

    def observe(*, value: jax.Array, transfer: ResolvedValueTransfer) -> jax.Array:
        copied = apply(value=value, transfer=transfer)
        transfers.append(transfer)
        assert transfer.kind is ValueTransferKind.CROSS_MESH_COPY
        assert len(transfer.stored_sharding.device_set) == 3
        assert copied.sharding.device_set == set(jax.devices())
        assert copied.is_fully_replicated
        original, snapshot = originals[(transfer.target.period, transfer.target.regime)]
        # Public ValueStore leaves and the model-owned dispatch arrays need not
        # be the same wrapper. The addressed read must use its actual owner.
        engine_original, engine_snapshot = engine_originals[
            (transfer.target.period, transfer.target.regime)
        ]
        assert value is engine_original
        assert value.sharding == original.sharding
        np.testing.assert_array_equal(np.asarray(value), engine_snapshot)
        np.testing.assert_array_equal(engine_snapshot, snapshot)
        np.testing.assert_array_equal(np.asarray(copied), snapshot)
        return copied

    with monkeypatch.context() as probe:
        probe.setattr(value_reads, "apply_value_transfer", observe)
        result = model.simulate(
            params=params,
            initial_conditions=initial,
            solution=solution,
            log_level="off",
            seed=42,
        )
    expected = reference.simulate(
        params=params,
        initial_conditions=initial,
        solution=reference_solution,
        log_level="off",
        seed=42,
    )
    assert transfers
    copy_addresses = [
        (transfer.source.source_period, transfer.target) for transfer in transfers
    ]
    assert len(copy_addresses) == len(set(copy_addresses))
    for period in (0, 1):
        data = result.raw_results["working"][period]
        _assert_agent_partition(value=data.V_arr)
        _assert_agent_partition(value=data.actions["consumption"])
        np.testing.assert_array_equal(
            np.asarray(data.in_regime), np.ones(16, dtype=bool)
        )
    frame = result.to_dataframe(use_categorical_codes=True)
    expected_frame = expected.to_dataframe(use_categorical_codes=True)
    tolerance = 8 * np.finfo(next(iter(originals.values()))[1].dtype).eps
    pd.testing.assert_frame_equal(frame, expected_frame, rtol=tolerance, atol=tolerance)
    for original, snapshot in (*originals.values(), *engine_originals.values()):
        assert not original.is_deleted()
        np.testing.assert_array_equal(np.asarray(original), snapshot)


def test_refined_actions_do_not_depend_on_the_devices() -> None:
    """The search between grid points gives the same panel on one and eight devices."""
    initial = {
        "wealth": np.arange(20, 36, dtype=float) / 3,
        "age": np.zeros(16),
        "kind": np.arange(16, dtype=np.int32) % 3,
        "regime_id": np.zeros(16, dtype=np.int32),
    }
    frames = [
        _model(devices=devices, solver=solver)
        .simulate(
            params={"discount_factor": 0.5},
            initial_conditions=initial,
            log_level="off",
            seed=0,
        )
        .to_dataframe()
        for devices, solver in (
            (tuple(range(8)), GridSearch(action_refinement_steps=6)),
            ((0,), GridSearch(action_refinement_steps=6)),
            ((0,), _DEFAULT_SOLVER),
        )
    ]
    pd.testing.assert_frame_equal(frames[0], frames[1], rtol=1e-5)
    # The control: the search moves some action off its three grid points.
    refined, grid = (
        frame["consumption"].dropna().to_numpy(dtype=float) for frame in frames[1:]
    )
    assert np.any(refined != grid)
