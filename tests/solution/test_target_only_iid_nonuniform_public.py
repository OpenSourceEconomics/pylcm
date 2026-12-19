"""A target-only LogNormal entry is priced at its own mean, not at its node mean.

A transition descriptor is qualified by its target regime, so an entry that
reaches only one target is priced from that target's own distribution rather
than from the pooled distribution over every node the state can occupy. The
model below separates the two: the target-only entry's mean differs from the
node mean, so a pooled reading shows up as a wrong price rather than as a
tolerance miss.
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from lcm import (
    AgeGrid,
    ExecutionConfig,
    LogNormalIIDProcess,
    Model,
    Regime,
    categorical,
)
from lcm.typing import (
    ContinuousState,
    ScalarFloat,
    ScalarInt,
)


@categorical(ordered=False)
class RegimeId:
    source: ScalarInt
    target: ScalarInt


def _zero() -> ScalarFloat:
    return jnp.float32(0)


def _shock(shock: ContinuousState) -> ScalarFloat:
    return shock


def _oracle() -> float:
    raw_nodes, raw_weights = np.polynomial.hermite.hermgauss(3)
    values = np.exp(math.sqrt(2.0) * raw_nodes)
    return float(np.dot(values, raw_weights / math.sqrt(math.pi)))


@pytest.mark.parametrize("enable_jit", [False, True])
def test_target_only_lognormal_iid_uses_quadrature_weights(*, enable_jit: bool) -> None:
    process = LogNormalIIDProcess(
        n_points=3,
        gauss_hermite=True,
        mu=0.0,
        sigma=1.0,
    )
    model = Model(
        edges={"source": {"target": (20, 21)}},
        regimes={
            "target": Regime(
                states={"shock": process},
                functions={"utility": _shock},
            ),
            "source": Regime(
                functions={"utility": _zero},
            ),
        },
        ages=AgeGrid(start=20, inclusive_stop=22, step="Y"),
        regime_id_class=RegimeId,
        enable_jit=enable_jit,
        execution_config=ExecutionConfig(device_memory_bytes=None),
        initial_nodes={20: "source"},
    )
    solution = model.solve(params={"discount_factor": 1.0}, log_level="debug").values
    got = float(np.asarray(solution[0]["source"])[..., 0])
    np.testing.assert_allclose(got, _oracle(), rtol=2e-6)
