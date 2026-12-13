"""Both feasibility paths keep state arguments immutable across batches."""

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.simulation import initial_conditions as initial_module
from lcm import InitialNodes, LinSpacedGrid, Model, Regime, categorical
from lcm.typing import BoolND, ContinuousAction, ContinuousState, FloatND, ScalarInt


@categorical(ordered=False)
class _BatchRegimeId:
    alive: ScalarInt


def _utility_with_actions(*, consumption: ContinuousAction) -> FloatND:
    return consumption


def _utility_without_actions(*, wealth: ContinuousState) -> FloatND:
    return wealth


def _affordable(*, wealth: ContinuousState, consumption: ContinuousAction) -> BoolND:
    return consumption <= wealth


def _solvent(*, wealth: ContinuousState) -> BoolND:
    return wealth >= 1.0


@pytest.mark.coverage(backends=("cpu",), precisions="both")
@pytest.mark.parametrize("with_actions", [False, True])
@pytest.mark.parametrize("n_agents", [1, 2, 3, 5])
def test_public_feasibility_keeps_frozen_operands_across_batch_boundary(
    *, monkeypatch: pytest.MonkeyPatch, with_actions: bool, n_agents: int
) -> None:
    """Both callback families preserve the scalar oracle through short tails."""
    grid = LinSpacedGrid(start=0.0, stop=3.0, n_points=4)
    model = Model(
        regimes={
            "alive": Regime(
                states={"wealth": grid},
                actions={"consumption": LinSpacedGrid(start=1.0, stop=3.0, n_points=3)}
                if with_actions
                else {},
                functions={
                    "utility": _utility_with_actions
                    if with_actions
                    else _utility_without_actions
                },
                constraints={"feasible": _affordable if with_actions else _solvent},
            )
        },
        n_periods=1,
        regime_id_class=_BatchRegimeId,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={},
    )
    wealth = np.asarray([0.5, 2.0, 0.0, 3.0, 1.0])[:n_agents]
    initial = {
        "wealth": jnp.asarray(wealth),
        "period": jnp.zeros(n_agents, dtype=jnp.int32),
        "regime_id": jnp.full(
            n_agents, model.regime_names_to_ids["alive"], dtype=jnp.int32
        ),
    }
    expected = np.asarray(
        [any(action <= value for action in (1.0, 2.0, 3.0)) for value in wealth]
        if with_actions
        else [value >= 1.0 for value in wealth]
    )
    # Verify the same actual public model before forcing the batch boundary.
    unbatched = model.initial_conditions_feasibility(
        initial_conditions=initial, params={}
    )
    np.testing.assert_array_equal(unbatched, expected)
    action_count = 3 if with_actions else 1
    monkeypatch.setattr(
        initial_module,
        "_TARGET_BATCH_BYTES",
        2 * action_count * initial_module._BYTES_PER_ACTION_ELEMENT,
    )
    batched = model.initial_conditions_feasibility(
        initial_conditions=initial, params={}
    )
    np.testing.assert_array_equal(batched, expected)
    np.testing.assert_array_equal(batched, unbatched)
    np.testing.assert_array_equal(initial["wealth"], wealth)
