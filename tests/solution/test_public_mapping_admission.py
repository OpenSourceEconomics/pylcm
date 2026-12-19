"""Result constructors require immutable mappings before reading any entries."""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pandas.testing import assert_frame_equal

from _lcm.typing import ArtifactPayload
from lcm._solver_api.descriptors import _capture_mapping_item_stream_once
from lcm._solver_api.stores import _traverse_public_mapping_items
from lcm.persistence import load_solution
from lcm.solver_api import (
    SIMULATION_POLICY,
    ArtifactRef,
    ArtifactStore,
    OmissionReason,
    ResultRetention,
    SolutionMetadata,
    SolutionResult,
    ValueArraySchema,
    ValueStore,
)
from lcm.typing import FloatND, RegimeName
from tests.solution.test_solution_result import _small_grid_search_inputs

_REGIME = "alive"
type _ValueEntries = (
    frozendict[tuple[int, str], FloatND] | frozendict[int, frozendict[str, FloatND]]
)
_OTHER_REGIME = "retired"


class _UnreadableMapping[K, V](Mapping[K, V]):
    """Raise if a constructor inspects the mapping before checking its type."""

    def __getitem__(self, key: K) -> V:
        raise AssertionError("entry read")

    def __iter__(self) -> Iterator[K]:
        raise AssertionError("keys read")

    def __len__(self) -> int:
        raise AssertionError("size read")


def _payload(value: float) -> FloatND:
    return jnp.asarray([value])


def _metadata(*, n_periods: int = 2) -> SolutionMetadata:
    return SolutionMetadata(
        retention=ResultRetention.VALUES,
        n_steps=n_periods,
        regime_names=(_REGIME, _OTHER_REGIME),
        solver_types=frozendict(
            {_REGIME: "example.Grid", _OTHER_REGIME: "example.Grid"}
        ),
        model_instance_id="model-1",
        params_fingerprint="0" * 64,
        value_schemas=frozendict(
            {
                (period, regime): ValueArraySchema(
                    shape=(1,), dtype=str(_payload(0.0).dtype), axis_names=("wealth",)
                )
                for period in range(n_periods)
                for regime in (_REGIME, _OTHER_REGIME)
            }
        ),
    )


def test_value_store_rejects_boolean_period_alias() -> None:
    """A Boolean period alias of an equal exact integer is refused."""
    with pytest.raises(TypeError, match="exact ints"):
        ValueStore(frozendict({(True, _REGIME): _payload(2.0)}))


@pytest.mark.parametrize("form", ["flat", "nested-period", "nested-regime"])
def test_value_store_refuses_mutable_mapping(*, form: str) -> None:
    """The outer and inner mappings must both be frozen."""
    payload = _payload(1.0)
    if form == "flat":
        entries = {(0, _REGIME): payload}
    elif form == "nested-period":
        entries = {0: frozendict({_REGIME: payload})}
    else:
        entries = frozendict({0: {_REGIME: payload}})

    with pytest.raises(TypeError, match="frozendict"):
        ValueStore(cast("_ValueEntries", entries))


def test_value_store_rejects_mixed_flat_and_nested_keys() -> None:
    """A mapping is either all `(period, regime)` tuples or all periods."""
    entries = frozendict(
        {(0, _REGIME): _payload(1.0), 1: frozendict({_REGIME: _payload(2.0)})}
    )
    with pytest.raises(TypeError, match="either"):
        ValueStore(cast("_ValueEntries", entries))


def test_value_store_rejects_a_nested_period_whose_value_is_not_a_mapping() -> None:
    with pytest.raises(TypeError, match="frozendict"):
        ValueStore(cast("_ValueEntries", frozendict({0: _payload(1.0)})))


@pytest.mark.parametrize("nested", [False, True])
def test_value_store_rejects_a_custom_mapping_before_reading(*, nested: bool) -> None:
    supplied = _UnreadableMapping[str, FloatND]()
    entries = frozendict({0: supplied}) if nested else supplied
    with pytest.raises(TypeError, match="frozendict"):
        ValueStore(cast("_ValueEntries", entries))


@pytest.mark.parametrize("form", ["flat", "nested"])
def test_value_store_preserves_every_addressed_payload_of_a_valid_mapping(
    *, form: str
) -> None:
    """Valid flat and nested public mappings keep each payload at its address."""
    expected = {
        (period, regime): _payload(float(10 * period + index))
        for period in range(2)
        for index, regime in enumerate((_REGIME, _OTHER_REGIME))
    }
    source: _ValueEntries
    if form == "flat":
        source = frozendict(expected)
    else:
        source = frozendict(
            {
                period: frozendict(
                    {
                        regime: expected[(period, regime)]
                        for regime in (_REGIME, _OTHER_REGIME)
                    }
                )
                for period in range(2)
            }
        )

    store = ValueStore(source)

    materialized = {
        (period, regime): value
        for period, regime_to_value in store.materialize().items()
        for regime, value in regime_to_value.items()
    }
    assert set(materialized) == set(expected)
    for coordinate, value in expected.items():
        np.testing.assert_array_equal(materialized[coordinate], value)


def test_public_value_mapping_survives_save_load_and_replay(
    tmp_path: Path,
) -> None:
    """A result rebuilt from a valid nested public mapping persists, restores, and
    replays exactly like the solve that produced it."""
    model, params, initial_conditions = _small_grid_search_inputs()
    solved = model.solve(params=params, log_level="off")
    materialized = cast("ValueStore", solved.values).materialize()
    rebuilt = SolutionResult(
        values=materialized,
        metadata=solved.metadata,
        retained_continuations=solved.retained_continuations,
        replay_artifacts=solved.replay_artifacts,
        auxiliary_artifacts=solved.auxiliary_artifacts,
        omissions=solved.omissions,
        diagnostics=solved.diagnostics,
    )
    object.__setattr__(rebuilt, "_artifact_authority", solved._artifact_authority)

    restored = load_solution(path=rebuilt.save(path=tmp_path / "rebuilt.lcm"))

    for period, regime_to_value in (
        cast("ValueStore", solved.values).materialize().items()
    ):
        for regime, value in regime_to_value.items():
            np.testing.assert_array_equal(
                restored.value(step=period, regime=regime), value
            )
    expected = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        solution=solved,
        log_level="off",
    ).to_dataframe()
    replayed = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        solution=restored,
        log_level="off",
    ).to_dataframe()
    assert_frame_equal(replayed, expected)


def _ref(*, period: int, regime: RegimeName = _REGIME) -> ArtifactRef:
    return ArtifactRef(step=period, regime=regime, key=SIMULATION_POLICY)


def test_artifact_store_rejects_a_custom_mapping_before_reading() -> None:
    supplied = _UnreadableMapping[ArtifactRef, ArtifactPayload]()
    with pytest.raises(TypeError, match="frozendict"):
        ArtifactStore(cast("frozendict[ArtifactRef, ArtifactPayload]", supplied))


def test_artifact_store_preserves_artifact_addresses() -> None:
    supplied = frozendict(
        {_ref(period=0): _payload(1.0), _ref(period=1): _payload(2.0)}
    )
    assert set(ArtifactStore(supplied)) == {_ref(period=0), _ref(period=1)}


def test_solution_result_rejects_custom_omissions_before_reading() -> None:
    supplied = _UnreadableMapping[ArtifactRef, OmissionReason]()
    with pytest.raises(TypeError, match="frozendict"):
        SolutionResult(
            values=ValueStore(frozendict({(0, _REGIME): _payload(1.0)})),
            metadata=_metadata(),
            omissions=cast("frozendict[ArtifactRef, OmissionReason]", supplied),
        )


def test_solution_result_rejects_a_nonexact_omission_reason_at_construction() -> None:
    values = ValueStore(frozendict({(0, _REGIME): _payload(1.0)}))

    with pytest.raises(TypeError, match="exact OmissionReason"):
        SolutionResult(
            values=values,
            metadata=_metadata(),
            omissions=cast(
                "frozendict[ArtifactRef, OmissionReason]",
                frozendict({_ref(period=0): OmissionReason.NOT_REQUESTED.value}),
            ),
        )


def test_traverse_public_mapping_items_returns_an_immutable_tuple_of_pairs() -> None:
    """The one item traversal a store constructor reads is owned as a tuple."""
    stream = frozendict({0: "zero", 1: "one"})

    pairs = _traverse_public_mapping_items(mapping=stream, label="Example entries")

    assert type(pairs) is tuple
    assert set(pairs) == {(0, "zero"), (1, "one")}


def _capture_example_domains() -> frozendict[str, str]:
    return _capture_mapping_item_stream_once(
        mapping=frozendict({"health": "bad", "work": "full"}),
        label="Example domains",
        snapshot_key=str,
        snapshot_value=str,
    )


def test_capture_mapping_item_stream_once_returns_a_read_only_mapping() -> None:
    """A captured descriptor mapping is a read-only view, not a mutable dict."""
    assert type(_capture_example_domains()) is frozendict


def test_captured_mapping_round_trips_through_jax_tree_utilities() -> None:
    """A captured read-only mapping flattens and rebuilds with the same items."""
    captured = _capture_example_domains()
    leaves, treedef = jax.tree_util.tree_flatten(captured)

    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)

    assert (type(rebuilt), dict(rebuilt)) == (
        frozendict,
        {"health": "bad", "work": "full"},
    )
