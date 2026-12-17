"""Tests for params accepted at the boundary by `_validate_param_types`.

After `Model._process_params` casts typed numeric arrays to canonical pylcm
dtypes, every supported user input form (numpy arrays, JAX arrays,
Python scalars) reaches the validator as a JAX array or Python scalar
and is accepted.
"""

from typing import cast

import jax.numpy as jnp
import numpy as np
from jax import Array

from _lcm.dtypes import canonical_float_dtype
from lcm import (
    AgeGrid,
    AgeRange,
    DeterministicTransition,
    DiscreteGrid,
    LinSpacedGrid,
    Model,
    Transition,
    categorical,
    fixed_transition,
)
from lcm.regime import Regime as UserRegime
from lcm.typing import ContinuousState, DiscreteState, FloatND, ScalarInt


@categorical(ordered=True)
class Health:
    bad: ScalarInt
    good: ScalarInt


@categorical(ordered=False)
class RegimeId:
    working: ScalarInt
    dead: ScalarInt


def _next_regime() -> ScalarInt:
    return RegimeId.dead


def _keep_wealth(wealth: ContinuousState) -> ContinuousState:
    return wealth


def _utility(
    *, wealth: ContinuousState, health: DiscreteState, bonus: float
) -> FloatND:
    return wealth + health + bonus


def _dead_utility() -> float:
    return 0.0


working = UserRegime(
    states={
        "health": DiscreteGrid(category_class=Health),
        "wealth": LinSpacedGrid(start=0, stop=100, n_points=5),
    },
    state_transitions={
        "health": fixed_transition("health"),
        "wealth": _keep_wealth,
    },
    functions={"utility": _utility},
)

dead = UserRegime(
    functions={"utility": _dead_utility},
)


def _make_model() -> Model:
    return Model(
        regimes={"working": working, "dead": dead},
        ages=AgeGrid(start=25, inclusive_stop=30, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={25: "working"},
        edges={
            "working": Transition(
                targets={
                    "working": AgeRange(exclusive_stop=29),
                    "dead": AgeRange(exclusive_stop=30),
                },
                law=DeterministicTransition(func=_next_regime),
            )
        },
    )


def test_numpy_array_param_normalised_to_canonical_jax_array() -> None:
    """A numpy array param is cast to a JAX array at `canonical_float_dtype()`."""
    model = _make_model()
    internal = model._process_params(
        params={"bonus": np.asarray(1.0, dtype=np.float64), "discount_factor": 0.95}
    )
    bonus = internal["working"]["utility__bonus"]
    assert isinstance(bonus, Array)
    assert bonus.dtype == canonical_float_dtype()


def test_jax_array_param_kept_at_canonical_dtype() -> None:
    """A typed JAX array param is kept (or cast) at `canonical_float_dtype()`."""
    model = _make_model()
    internal = model._process_params(
        params={"bonus": jnp.asarray(1.0), "discount_factor": 0.95}
    )
    bonus = cast("Array", internal["working"]["utility__bonus"])
    assert bonus.dtype == canonical_float_dtype()


def test_python_float_param_cast_to_canonical_dtype() -> None:
    """A Python `float` param is cast to `canonical_float_dtype()`."""
    model = _make_model()
    internal = model._process_params(params={"bonus": 1.0, "discount_factor": 0.95})
    bonus = cast("Array", internal["working"]["utility__bonus"])
    assert float(bonus) == 1.0
    assert bonus.dtype == canonical_float_dtype()
