"""Chunk starts share code while retaining the exact full-population RNG stream."""

import hashlib
import json
import struct

import jax
import numpy as np
import pytest

from _lcm.simulation import random as simulation_random
from _lcm.simulation.random import generate_simulation_keys
from lcm.exceptions import ExecutionPlanningError
from tests.simulation.test_population_allocation_budget import _memory


@pytest.mark.parametrize("partitionable", [False, True])
@pytest.mark.parametrize("original", [7, 9])
@pytest.mark.parametrize("width", [1, 3, 9])
def test_budgeted_chunk_windows_share_one_profile_and_preserve_every_key(
    *, partitionable: bool, original: int, width: int
) -> None:
    key = jax.random.key(41)
    memory = _memory(inputs=key, budget=1_000_000)
    with jax.threefry_partitionable(partitionable):
        for start in range(0, 9, width):
            expected_carry = key
            expected = {}
            for name in ("health", "shock"):
                encoded = json.dumps(
                    ("pylcm.random.v1", "state", name, 0), separators=(",", ":")
                ).encode("utf-8")
                base = key
                for word in struct.unpack(">8I", hashlib.sha256(encoded).digest()):
                    base = jax.random.fold_in(base, np.uint32(word))
                raw = np.stack(
                    [
                        jax.random.key_data(
                            jax.random.fold_in(
                                jax.random.fold_in(jax.random.fold_in(base, 0), row), 0
                            )
                        )
                        for row in range(original)
                    ]
                )
                padded = np.concatenate(
                    [raw, np.repeat(raw[-1:], 9 - original, axis=0)]
                )
                expected[f"key_{name}"] = padded[start : start + width]
            actual_carry, actual, _ = generate_simulation_keys(
                key=key,
                names=("health", "shock"),
                n_initial_states=9,
                original_n_agents=original,
                agent_slice=slice(start, start + width),
                memory=memory,
            )
            np.testing.assert_array_equal(
                jax.random.key_data(actual_carry), jax.random.key_data(expected_carry)
            )
            assert set(actual) == set(expected)
            for name, value in actual.items():
                np.testing.assert_array_equal(
                    jax.random.key_data(value), expected[name]
                )
    assert len(memory.operations.cache) == 1
    np.testing.assert_array_equal(jax.random.key_data(key), [0, 41])


@pytest.mark.parametrize(
    "window", [slice(-1, 2), slice(0, 10), slice(2, 2), slice(0, 3, 2)]
)
def test_dynamic_rng_windows_refuse_clamping_or_striding(window: slice) -> None:
    key = jax.random.key(41)
    memory = _memory(inputs=key, budget=1_000_000)
    with pytest.raises(ExecutionPlanningError, match="window"):
        generate_simulation_keys(
            key=key,
            names=("health",),
            n_initial_states=9,
            original_n_agents=7,
            agent_slice=window,
            memory=memory,
        )
    assert not memory.operations.cache


@pytest.mark.parametrize("partitionable", [False, True])
def test_each_row_key_depends_on_its_own_row_alone(*, partitionable: bool) -> None:
    """A row's key is the one it gets when drawn alone, whatever rows surround it."""
    rows = np.asarray([[0, 5], [0, 9], [1, 2]], dtype=np.uint32)
    key = jax.random.key(17)
    together = simulation_random._generate_rowed_simulation_keys(
        key=key, rows=rows, names=("z",), partitionable=partitionable
    )["key_z"]
    for index in range(len(rows)):
        alone = simulation_random._generate_rowed_simulation_keys(
            key=key,
            rows=rows[index : index + 1],
            names=("z",),
            partitionable=partitionable,
        )["key_z"]
        np.testing.assert_array_equal(
            jax.random.key_data(together[index]), jax.random.key_data(alone[0])
        )
