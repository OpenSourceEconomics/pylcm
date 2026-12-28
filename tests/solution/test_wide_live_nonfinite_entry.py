"""A node too rare to weigh is still a node that can occur.

An entry law names a value for every node of the draws it reads, and a value
outside the target's support is a misspecified model rather than a number to be
averaged. Whether the engine says so must not depend on how small the node's
probability is: a joint node reached only when several independent draws are all
rare carries a probability far below the dtype's normal range, and the consumer
that reduces the lottery as ordinary numbers cannot name that weight at all.

An entry it cannot weigh is not an entry it may drop. The weight is understated,
which the contract allows, but the node stays live, so a `NaN` standing there
survives to the value function and the model fails loudly.
"""

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
import pytest

from lcm import (
    AgeGrid,
    CertaintyEquivalent,
    DiscreteGrid,
    ExecutionConfig,
    LinearExpectation,
    Model,
    QuasiArithmeticMean,
    Regime,
    StochasticTransition,
    UniformIIDProcess,
    categorical,
)
from lcm.exceptions import InvalidValueFunctionError
from lcm.typing import (
    ContinuousState,
    DiscreteState,
    FloatND,
    ScalarInt,
)

_PARAMS = {"source": {"koopmans_aggregator": {"discount_factor": 1.0}}}

# Income lives on `[0, 2]`, so the first is outside the target's support and the
# second is an ordinary value inside it.
_OFF_SUPPORT_ENTRY = 10.0
_IN_SUPPORT_ENTRY = 2.0

# What every node other than the all-rare one enters at.
_ORDINARY_ENTRY = 1.0


@categorical(ordered=False)
class RegimeId:
    source: ScalarInt
    target: ScalarInt


@categorical(ordered=False)
class Draw:
    common: ScalarInt
    rare: ScalarInt


def _active_dtype() -> np.dtype:
    """The precision the suite is running at."""
    return np.dtype(jnp.zeros(()).dtype)


def _rare_probability_exponent() -> int:
    """The base-two exponent of one axis's rare branch."""
    return -100 if _active_dtype() == np.float32 else -700


def _n_axes() -> int:
    """How many draws have to be rare at once.

    Enough that the joint node's probability falls below the likeliest node's by
    more than the format can express, so that lowering the two onto one base-two
    scale sends this one to zero.
    """
    return 3 if _active_dtype() == np.float32 else 4


def _zero_utility() -> FloatND:
    return jnp.asarray(0.0)


def _income_utility_of_three_draws(
    *,
    income: ContinuousState,
    draw_0: DiscreteState,
    draw_1: DiscreteState,
    draw_2: DiscreteState,
) -> FloatND:
    """Income, reading the draws it is indexed by so none of them is idle."""
    return income + 0.0 * (draw_0 + draw_1 + draw_2)


def _income_utility_of_four_draws(
    *,
    income: ContinuousState,
    draw_0: DiscreteState,
    draw_1: DiscreteState,
    draw_2: DiscreteState,
    draw_3: DiscreteState,
) -> FloatND:
    """Income, reading the draws it is indexed by so none of them is idle."""
    return income + 0.0 * (draw_0 + draw_1 + draw_2 + draw_3)


def _draw_probabilities() -> FloatND:
    """One axis's law: its rare branch, and everything else."""
    rare = jnp.asarray(2.0 ** _rare_probability_exponent(), dtype=_active_dtype())
    return jnp.stack([1.0 - rare, rare])


def _entry_at(*, every_draw_is_rare: FloatND, rare_entry: float) -> FloatND:
    return jnp.where(
        every_draw_is_rare,
        jnp.asarray(rare_entry, dtype=_active_dtype()),
        jnp.asarray(_ORDINARY_ENTRY, dtype=_active_dtype()),
    )


def _make_entry(rare_entry: float) -> Callable[..., FloatND]:
    """Build the entry law for however many draws this precision needs."""
    if _n_axes() == 3:

        def entry_income(
            *,
            next_draw_0: DiscreteState,
            next_draw_1: DiscreteState,
            next_draw_2: DiscreteState,
        ) -> FloatND:
            return _entry_at(
                every_draw_is_rare=(next_draw_0 == Draw.rare)
                & (next_draw_1 == Draw.rare)
                & (next_draw_2 == Draw.rare),
                rare_entry=rare_entry,
            )

        return entry_income

    def entry_income(
        *,
        next_draw_0: DiscreteState,
        next_draw_1: DiscreteState,
        next_draw_2: DiscreteState,
        next_draw_3: DiscreteState,
    ) -> FloatND:
        return _entry_at(
            every_draw_is_rare=(next_draw_0 == Draw.rare)
            & (next_draw_1 == Draw.rare)
            & (next_draw_2 == Draw.rare)
            & (next_draw_3 == Draw.rare),
            rare_entry=rare_entry,
        )

    return entry_income


def _identity_quasi_arithmetic_mean() -> QuasiArithmeticMean:
    """A general transform the engine has no log-domain form for.

    Its value is the plain mean, so what it changes is the route rather than the
    answer: the reduction has to hand the weights to a callable it did not write,
    and therefore has to name them as ordinary numbers.
    """
    return QuasiArithmeticMean(
        transform=lambda value: value, inverse=lambda value: value
    )


def _harmonic_quasi_arithmetic_mean() -> QuasiArithmeticMean:
    """A supported transform that carries an in-support value to infinity.

    Zero lies inside the target's income support, so a model entering there is
    well specified; what the mean averages at that node is nonetheless `1/0`.
    """
    return QuasiArithmeticMean(
        transform=lambda value: 1.0 / value, inverse=lambda value: 1.0 / value
    )


def _build_model(
    *,
    rare_entry: float,
    enable_jit: bool,
    certainty_equivalent: CertaintyEquivalent,
) -> Model:
    """A source entering the target's income process at several rare draws."""
    axis_names = tuple(f"draw_{index}" for index in range(_n_axes()))
    return Model(
        edges={"source": {"target": 20}},
        certainty_equivalent=certainty_equivalent,
        regimes={
            "target": Regime(
                states={
                    "income": UniformIIDProcess(start=-0.5, stop=2.5, n_points=3),
                    **{name: DiscreteGrid(category_class=Draw) for name in axis_names},
                },
                functions={
                    "utility": (
                        _income_utility_of_three_draws
                        if _n_axes() == 3
                        else _income_utility_of_four_draws
                    )
                },
            ),
            "source": Regime(
                state_transitions={
                    "income": {"target": _make_entry(rare_entry)},
                    **{
                        name: {"target": StochasticTransition(func=_draw_probabilities)}
                        for name in axis_names
                    },
                },
                functions={"utility": _zero_utility},
            ),
        },
        ages=AgeGrid(start=20, inclusive_stop=21, step="Y"),
        regime_id_class=RegimeId,
        enable_jit=enable_jit,
        execution_config=ExecutionConfig(device_memory_bytes=None),
        initial_nodes={20: "source"},
    )


def _source_value(*, model: Model, runtime_checks: bool = True) -> FloatND:
    return jnp.asarray(
        model.solve(
            params=_PARAMS, log_level="off", runtime_checks=runtime_checks
        ).values[0]["source"]
    )


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
def test_an_off_support_entry_at_a_rare_node_still_fails_loudly(
    *, enable_jit: bool
) -> None:
    """A node reachable only when every draw is rare can still occur.

    The entry names a value outside the target's support there, so the model is
    misspecified and the continuation is `NaN` rather than the average over the
    nodes whose weights the format happens to be able to name.
    """
    model = _build_model(
        rare_entry=_OFF_SUPPORT_ENTRY,
        enable_jit=enable_jit,
        certainty_equivalent=LinearExpectation(),
    )

    with pytest.raises(InvalidValueFunctionError, match="all values are NaN"):
        _source_value(model=model)
    assert bool(jnp.all(jnp.isnan(_source_value(model=model, runtime_checks=False))))


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
def test_an_off_support_entry_survives_a_general_transform(*, enable_jit: bool) -> None:
    """The same misspecification fails loudly under a user-supplied transform.

    A certainty equivalent the engine has no log-domain form for must hand the
    weights to that transform as ordinary numbers, so the all-rare node's weight
    cannot be stated at all. The node is still one that can occur, and the `NaN`
    standing there reaches the value function.
    """
    model = _build_model(
        rare_entry=_OFF_SUPPORT_ENTRY,
        enable_jit=enable_jit,
        certainty_equivalent=_identity_quasi_arithmetic_mean(),
    )

    with pytest.raises(InvalidValueFunctionError, match="all values are NaN"):
        _source_value(model=model)
    assert bool(jnp.all(jnp.isnan(_source_value(model=model, runtime_checks=False))))


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
def test_a_live_node_whose_transform_is_nonfinite_is_not_made_null(
    *, enable_jit: bool
) -> None:
    """A finite entry may still be non-finite after the mean's own transform.

    The all-rare node has strictly positive probability and enters income at
    zero, which lies on the target's support, so the model is well specified.
    Under the harmonic transform that node's transformed value is an infinity,
    and every strictly positive weight against it gives the same certainty
    equivalent of zero — not the common nodes' value of one.
    """
    model = _build_model(
        rare_entry=0.0,
        enable_jit=enable_jit,
        certainty_equivalent=_harmonic_quasi_arithmetic_mean(),
    )

    np.testing.assert_array_equal(np.asarray(_source_value(model=model)), 0.0)


@pytest.mark.parametrize("enable_jit", [False, True], ids=["eager", "jit"])
def test_an_in_support_entry_at_the_same_rare_node_is_priced_as_usual(
    *, enable_jit: bool
) -> None:
    """The same node carrying an ordinary value gives the ordinary mean.

    Its contribution is smaller than the mass it is divided by by more than the
    tolerance can see, so the continuation is the common nodes' entry. This is
    the control for the loud failure above: what makes that one `NaN` is the
    value outside support, not the rarity.
    """
    model = _build_model(
        rare_entry=_IN_SUPPORT_ENTRY,
        enable_jit=enable_jit,
        certainty_equivalent=LinearExpectation(),
    )

    value = float(jnp.max(_source_value(model=model)))

    np.testing.assert_allclose(value, _ORDINARY_ENTRY, rtol=1e-6)
