"""Pure replay stages rank the complete bank by its published values."""

import functools
import importlib
from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lcm.typing import (
    BoolND,
    FloatND,
    FunctionName,
    ParameterName,
    RegimeName,
    ScalarFloat,
    ScalarInt,
)
from tests.simulation import test_nnbegm_candidate_ranking as specimens

_replay = importlib.import_module("_lcm.simulation.simulate")

# One wrapper forwards both replay stages, whose arguments and results differ.
type _StageValue = object  # noqa: PAN001 - heterogeneous stage arguments and results


def test_reconstruction_and_ranking_compile_with_dynamic_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both numerical stages trace without host reads and rank the complete bank."""
    observed: list[FunctionName] = []

    def compile_stage(
        *, name: FunctionName, metadata_names: tuple[ParameterName, ...]
    ) -> None:
        original = getattr(_replay, name)

        def compiled(**arguments: _StageValue) -> _StageValue:
            metadata = {key: arguments.pop(key) for key in metadata_names}
            executable = (
                jax.jit(functools.partial(original, **metadata))
                .lower(**arguments)
                .compile()
            )
            result = executable(**arguments)
            observed.append(name)
            return result

        monkeypatch.setattr(_replay, name, compiled)

    compile_stage(
        name="_prepare_nnbegm_candidate_bank",
        metadata_names=("regime", "period"),
    )
    compile_stage(
        name="_rank_nnbegm_candidate_bank",
        metadata_names=("regime", "period", "action_names"),
    )

    def q_and_f(
        *,
        inner: FloatND,
        outer: FloatND,
        state: FloatND,
        next_regime_to_V_arr: Mapping[RegimeName, FloatND],
        period: int,
        age: ScalarFloat | ScalarInt,
    ) -> tuple[FloatND, BoolND]:
        del outer, state, next_regime_to_V_arr, period, age
        return inner, jnp.ones_like(inner, dtype=bool)

    actions, values = specimens._synthetic_replay(
        inner=[1.0, 7.0, 7.0],
        outer=[10.0, 20.0, 30.0],
        marker=[100.0, 0.0, 200.0],
        q_and_f=q_and_f,
    )
    np.testing.assert_array_equal(actions["inner"], [7.0])
    np.testing.assert_array_equal(actions["outer"], [30.0])
    np.testing.assert_array_equal(values, [7.0])
    assert observed == [
        "_prepare_nnbegm_candidate_bank",
        "_rank_nnbegm_candidate_bank",
    ]
