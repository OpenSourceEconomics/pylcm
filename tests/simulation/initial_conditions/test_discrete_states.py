"""Validation of discrete state codes in initial conditions."""

import re

import jax.numpy as jnp
import pytest

from _lcm.simulation.initial_conditions import (
    _validate_discrete_state_values,
    validate_initial_conditions,
)
from _lcm.typing import FlatParams
from lcm import DiscreteGrid, InitialNodes, Model, Regime, categorical
from lcm.exceptions import InvalidInitialConditionsError
from lcm.typing import DiscreteState, FloatND, ScalarInt

_ACTIVE = jnp.int32(0)
_TERMINAL = jnp.int32(1)


def test_validate_initial_conditions_invalid_discrete_value(
    *, model: Model, flat_params: FlatParams
) -> None:
    """Invalid discrete state code should raise InvalidInitialConditionsError."""
    assert model.ages is not None
    with pytest.raises(InvalidInitialConditionsError, match=r"Invalid values.*health"):
        validate_initial_conditions(
            initial_conditions=frozendict(
                {
                    "age": jnp.array([0.0]),
                    "wealth": jnp.array([10.0]),
                    "health": jnp.array([5]),
                    "regime_id": jnp.array([_ACTIVE]),
                }
            ),
            regimes=model._regimes,
            regime_names_to_ids=model.regime_names_to_ids,
            flat_params=flat_params,
            ages=model.ages,
        )


@categorical(ordered=False)
class _Level:
    low: ScalarInt
    high: ScalarInt


@categorical(ordered=False)
class _RegimeId:
    alive: ScalarInt


def _level_utility(*, a: DiscreteState, b: DiscreteState) -> FloatND:
    return jnp.asarray(a + b, dtype=float)


@pytest.mark.parametrize("names", [("a", "b"), ("b", "a")])
def test_every_discrete_state_with_invalid_codes_is_named(
    names: tuple[str, str],
) -> None:
    """One error names every discrete state that holds an invalid code."""
    model = Model(
        n_periods=1,
        regimes={
            "alive": Regime(
                states={name: DiscreteGrid(category_class=_Level) for name in names},
                functions={"utility": _level_utility},
            )
        },
        regime_id_class=_RegimeId,
        initial_nodes=InitialNodes(by_period={0: "alive"}),
        edges={},
    )
    with pytest.raises(InvalidInitialConditionsError) as info:
        _validate_discrete_state_values(
            initial_states=frozendict({name: jnp.array([5]) for name in names}),
            regimes=model._regimes,
            regime_id_arr=jnp.array([_ACTIVE]),
            regime_names_to_ids=model.regime_names_to_ids,
        )
    assert re.search(
        r"discrete state 'a'.*discrete state 'b'", str(info.value), flags=re.DOTALL
    )
