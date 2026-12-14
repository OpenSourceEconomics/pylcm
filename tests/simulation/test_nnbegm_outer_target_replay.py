"""Replayed outer actions must reproduce the target the solve chose.

N-NB-EGM searches the outer margin over post-decision targets and stores those
targets, not the action that reaches them. Simulation recovers the action by
inverting the declared affine map, and every downstream reader — the durable law
of motion, the credited cost, the liquid budget — then evaluates that map
forward again. The recovered action therefore has to be the representable one
whose forward image is the stored target, or the reassembled post-decision state
drifts off it.

The drift is a full ULP of the operands at a divestment corner, which is enough
to carry a state one step outside the grid that declares its domain, where the
value function is not defined.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from _lcm.solution.nnbegm import _nnbegm_outer_replay_function
from tests.test_models import n_nbegm_toy as toy
from tests.test_models.n_nbegm_toy import RegimeId

_PARAMS = {"discount_factor": 0.95}

# `1.37` is not representable in binary, so full divestment from it cancels two
# operands of its own magnitude — exact at float64, one operand-ULP off at
# float32. The other three agents hold stocks that cancel exactly at both.
_INITIAL = {
    "wealth": jnp.array([4.3, 11.7, 19.9, 8.1]),
    "illiquid": jnp.array([1.37, 6.6, 13.2, 17.5]),
    "age": jnp.full(4, 20.0),
    "regime_id": jnp.full(4, RegimeId.alive, dtype=jnp.int32),
}


def test_compiled_outer_target_dag_returns_immutable_targets() -> None:
    """Replay reads the same named outputs from the compiled outer law."""
    model = toy.build_model(variant="n_nbegm", n_periods=3)
    evaluate = _nnbegm_outer_replay_function(
        functions=model._regimes["alive"].solution.functions,
        outer_post_decision="new_illiquid",
        outer_no_adjustment_candidate=None,
    )
    targets = jax.jit(evaluate)(
        illiquid=jnp.asarray(2.0), illiquid_investment=jnp.asarray(1.0)
    )
    assert isinstance(targets, frozendict)
    np.testing.assert_array_equal(targets["new_illiquid"], 3.0)


@pytest.fixture(scope="module")
def simulated() -> pd.DataFrame:
    return (
        toy.build_model(variant="n_nbegm", n_periods=3)
        .simulate(
            params=_PARAMS,
            initial_conditions=dict(_INITIAL),
            log_level="off",
            seed=42,
        )
        .to_dataframe()
    )


def test_simulated_durable_stock_stays_inside_its_declared_grid(
    simulated: pd.DataFrame,
) -> None:
    """No simulated durable stock leaves the domain its own grid declares."""
    points = np.asarray(toy.ILLIQUID_GRID.to_jax())
    stock = simulated["illiquid"].to_numpy()
    observed = stock[np.isfinite(stock)]
    assert observed.min() >= points[0]
    assert observed.max() <= points[-1]


def test_simulated_value_is_finite_for_every_alive_agent_period(
    simulated: pd.DataFrame,
) -> None:
    """A feasible corner yields a value, not the infeasible sentinel."""
    alive = simulated.loc[simulated["regime_name"] == "alive", "value"].to_numpy()
    assert np.isfinite(alive).all()
