"""The names of regimes and states may contain `next_`, but not start with it."""

from dataclasses import make_dataclass

import jax.numpy as jnp
import numpy as np
import pytest

from lcm import (
    DiscreteGrid,
    InitialNodes,
    LinearAggregator,
    Model,
    Periods,
    Regime,
    StochasticTransition,
    categorical,
)
from lcm.exceptions import ModelInitializationError, RegimeInitializationError
from lcm.regime import UserFunction
from lcm.typing import DiscreteState, FloatND, RegimeName, ScalarInt, StateName


def _utility_of_health(health: DiscreteState) -> FloatND:
    return 1.0 * health


def _utility_of_my_next_job(my_next_job: DiscreteState) -> FloatND:
    return 1.0 * my_next_job


def _utility_of_next_job(next_job: DiscreteState) -> FloatND:
    return 1.0 * next_job


def _draw(state: DiscreteState) -> FloatND:
    return jnp.where(state == 1, jnp.array([0.2, 0.8]), jnp.array([0.6, 0.4]))


def _draw_health(health: DiscreteState) -> FloatND:
    return _draw(health)


def _draw_my_next_job(my_next_job: DiscreteState) -> FloatND:
    return _draw(my_next_job)


def _reach_one() -> int:
    return 1


_UTILITIES = {
    "health": _utility_of_health,
    "my_next_job": _utility_of_my_next_job,
    "next_job": _utility_of_next_job,
}
_DRAWS = {"health": _draw_health, "my_next_job": _draw_my_next_job}


def _start_values(*, target: RegimeName, state: StateName, random: bool) -> np.ndarray:
    """Solve two periods and return the values of the first."""
    grid = DiscreteGrid(values=jnp.arange(2))
    law: UserFunction | StochasticTransition = (
        StochasticTransition(func=_DRAWS[state]) if random else _reach_one
    )
    model = Model(
        n_periods=2,
        regimes={
            "first": Regime(
                states={state: grid},
                functions={"utility": _UTILITIES[state]},
                state_transitions={state: law},
                koopmans_aggregator=LinearAggregator(),
            ),
            target: Regime(
                states={state: grid}, functions={"utility": _UTILITIES[state]}
            ),
        },
        regime_id_class=categorical(ordered=False)(
            make_dataclass("RegimeId", [("first", ScalarInt), (target, ScalarInt)])
        ),
        initial_nodes=InitialNodes(by_period={0: "first"}),
        edges={"first": {target: Periods(values=(0,))}},
    )
    solution = model.solve(params={"discount_factor": 0.5}, log_level="off")
    return np.asarray(solution.values[0]["first"]).squeeze()


@pytest.mark.parametrize("state", ["health", "my_next_job"])
@pytest.mark.parametrize("target", ["last", "my_next_job_regime"])
@pytest.mark.parametrize(
    ("random", "expected"), [(True, [0.2, 1.4]), (False, [0.5, 1.5])]
)
def test_a_target_regime_and_a_state_may_contain_next_in_their_name(
    *, target: RegimeName, state: StateName, random: bool, expected: list[float]
) -> None:
    """The names do not affect the values, with a random or a deterministic law."""
    np.testing.assert_allclose(
        _start_values(target=target, state=state, random=random), expected, rtol=1e-6
    )


def test_a_regime_name_may_not_start_with_next() -> None:
    """The prefix marks a value of the next period."""
    with pytest.raises(
        ModelInitializationError,
        match=r"Regime names must not start with 'next_'.*\['next_generation'\]",
    ):
        _start_values(target="next_generation", state="health", random=False)


def test_a_state_name_may_not_start_with_next() -> None:
    """The prefix names the law of motion of a state."""
    with pytest.raises(
        RegimeInitializationError,
        match=r"State names must not start with 'next_'.*\['next_job'\]",
    ):
        _start_values(target="last", state="next_job", random=False)
