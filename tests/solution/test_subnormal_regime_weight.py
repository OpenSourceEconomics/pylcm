"""A weight too small for the dtype drops, unless dropping would change the answer.

A regime transition may place a strictly positive probability on a target that
the active precision cannot hold as a normal number. What the arithmetic then
does with it belongs to the backend: XLA:CPU flushes it, CUDA represents it.

Where the target's continuation is finite, dropping such a node is exact for
every purpose. The error is at most `tiny * |V|`, and reaching even the loosest
declared tolerance would take a value function above `1e32` in single precision
and above `1e295` in double. Refusing there would fail a model whose answer is
correct to its last bit.

Where the continuation is infinite, dropping is unbounded. `-inf` is the
ordinary value of a state at which no action is feasible, and a state reachable
with any strictly positive probability makes the expectation `-inf` however
small that probability is. The node keeps its infinity instead.

A weight of exactly zero is a different thing entirely — a target that cannot be
reached — and contributes nothing whatever value stands at it.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.utils.logging import LogLevel
from _lcm.zero_safe import Arithmetic, zero_safe_weighted_term
from lcm import (
    AgeGrid,
    ExecutionConfig,
    Model,
    NormalIIDProcess,
    PowerMean,
    Regime,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm.certainty_equivalent import CertaintyEquivalent, QuasiArithmeticMean
from lcm.exceptions import InvalidValueFunctionError
from lcm.typing import (
    ContinuousState,
    FloatND,
    ScalarFloat,
    ScalarInt,
)


@categorical(ordered=False)
class _RegimeId:
    source: ScalarInt
    common: ScalarInt
    rare: ScalarInt


def _active_dtype() -> np.dtype:
    """The precision the suite is running at."""
    return np.dtype(jnp.zeros(()).dtype)


def _largest_subnormal() -> ScalarFloat:
    """The largest probability the dtype cannot hold as a normal number."""
    dtype = _active_dtype()
    tiny = np.asarray(np.finfo(dtype).tiny, dtype=dtype)
    return jnp.asarray(np.nextafter(tiny, np.asarray(0.0, dtype=dtype)), dtype=dtype)


def _smallest_normal() -> ScalarFloat:
    """The smallest probability the dtype holds as a normal number."""
    return jnp.asarray(np.finfo(_active_dtype()).tiny, dtype=_active_dtype())


def _certain() -> ScalarFloat:
    return jnp.asarray(1.0, dtype=_active_dtype())


def _impossible() -> ScalarFloat:
    return jnp.asarray(0.0, dtype=_active_dtype())


def _no_utility() -> ScalarFloat:
    return jnp.asarray(0.0, dtype=_active_dtype())


def _common_payoff() -> ScalarFloat:
    return jnp.asarray(1.0, dtype=_active_dtype())


def _finite_rare_payoff(shock: ContinuousState) -> FloatND:
    """A payoff differing from the common target's, read at every shock node."""
    return jnp.asarray(5.0, dtype=_active_dtype()) + 0.0 * shock


def _infeasible_rare_payoff(shock: ContinuousState) -> FloatND:
    """The ordinary value of a state at which no action is feasible."""
    return jnp.asarray(-jnp.inf, dtype=_active_dtype()) + 0.0 * shock


def _model(
    *,
    rare_probability: Callable[[], ScalarFloat],
    rare_payoff: Callable[..., FloatND] = _finite_rare_payoff,
    certainty_equivalent: CertaintyEquivalent | None = None,
    rare_carries_a_process: bool = True,
    arithmetic: Arithmetic = "fast",
) -> Model:
    """A source choosing between a common target and a rare one.

    The rare target carries a target-only IID process, so the witness runs
    through the feature under audit; `rare_carries_a_process=False` removes it
    to cover the route with no stochastic node to multiply against.
    """
    rare_states = (
        {"shock": NormalIIDProcess(n_points=3, gauss_hermite=True, mu=0.0, sigma=1.0)}
        if rare_carries_a_process
        else {}
    )
    rare_utility = rare_payoff if rare_carries_a_process else _common_payoff
    source_law = {
        "common": StochasticTransition(func=_certain),
        "rare": StochasticTransition(func=rare_probability),
    }
    return Model(
        edges={
            "source": Transition(targets={"common": 20, "rare": 20}, law=source_law)
        },
        regimes={
            "source": Regime(
                functions={"utility": _no_utility},
                certainty_equivalent=certainty_equivalent,
            ),
            "common": Regime(functions={"utility": _common_payoff}),
            "rare": Regime(
                states=rare_states,
                functions={"utility": rare_utility},
            ),
        },
        ages=AgeGrid(start=20, inclusive_stop=21, step="Y"),
        regime_id_class=_RegimeId,
        initial_nodes={20: "source"},
        execution_config=ExecutionConfig(arithmetic=arithmetic),
    )


_PARAMS = {"source": {"koopmans_aggregator": {"discount_factor": 1.0}}}


def _source_value(
    *, model: Model, log_level: LogLevel = "off", runtime_checks: bool = True
) -> FloatND:
    return jnp.asarray(
        model.solve(
            params=_PARAMS, log_level=log_level, runtime_checks=runtime_checks
        ).values[0]["source"]
    )[..., 0]


def test_a_subnormal_weight_on_a_finite_value_drops() -> None:
    """The rare target's contribution is below the last bit, so the answer stands."""
    np.testing.assert_allclose(
        np.asarray(_source_value(model=_model(rare_probability=_largest_subnormal))),
        1.0,
    )


def test_a_subnormal_weight_drops_for_a_target_without_stochastic_nodes() -> None:
    """The rule does not depend on the target carrying a lottery to multiply."""
    model = _model(rare_probability=_largest_subnormal, rare_carries_a_process=False)
    np.testing.assert_allclose(np.asarray(_source_value(model=model)), 1.0)


def test_a_subnormal_weight_drops_under_a_nonlinear_aggregator() -> None:
    """Both continuation routes drop, not only the linear one."""
    model = _model(
        rare_probability=_largest_subnormal, certainty_equivalent=PowerMean()
    )
    params = {
        "source": {
            "koopmans_aggregator": {"discount_factor": 1.0},
            "certainty_equivalent": {"risk_aversion": 2.0},
        }
    }
    value = jnp.asarray(model.solve(params=params, log_level="off").values[0]["source"])

    np.testing.assert_allclose(np.asarray(value), 1.0)


def test_a_subnormal_weight_on_an_infinite_value_keeps_the_infinity() -> None:
    """A reachable state at which no action is feasible is worth `-inf`."""
    model = _model(
        rare_probability=_largest_subnormal, rare_payoff=_infeasible_rare_payoff
    )

    assert bool(jnp.all(jnp.isneginf(_source_value(model=model))))


def test_a_normal_weight_on_an_infinite_value_keeps_the_infinity() -> None:
    """The infinite branch is a rule about weights, not about small weights."""
    model = _model(
        rare_probability=_smallest_normal, rare_payoff=_infeasible_rare_payoff
    )

    assert bool(jnp.all(jnp.isneginf(_source_value(model=model))))


def test_a_zero_weight_on_an_infinite_value_contributes_nothing() -> None:
    """A target that cannot be reached is not made infinite by what stands at it."""
    model = _model(rare_probability=_impossible, rare_payoff=_infeasible_rare_payoff)

    np.testing.assert_allclose(np.asarray(_source_value(model=model)), 1.0)


def test_a_smallest_normal_weight_is_priced() -> None:
    """One representable step above the subnormal range, nothing is special."""
    assert bool(
        jnp.all(
            jnp.isfinite(_source_value(model=_model(rare_probability=_smallest_normal)))
        )
    )


def test_a_zero_weight_leaves_the_common_target_alone() -> None:
    """A target that cannot be reached contributes nothing, and poisons nothing."""
    np.testing.assert_allclose(
        np.asarray(_source_value(model=_model(rare_probability=_impossible))), 1.0
    )


@pytest.mark.parametrize("compile_it", [False, True], ids=["eager", "jit"])
def test_weighted_term_classifies_by_bits_not_by_comparison(
    *, compile_it: bool
) -> None:
    """Zero-ness is read from the bits, so the verdict does not depend on the backend.

    A subnormal weight compares equal to zero where the backend flushes it and
    does not where it represents it. Against an infinite value the two would
    otherwise disagree: one drops the node, the other keeps the infinity.
    """
    dtype = _active_dtype()
    subnormal = _largest_subnormal()
    func = (
        jax.jit(zero_safe_weighted_term, static_argnames="subnormal_is_accounted_for")
        if compile_it
        else zero_safe_weighted_term
    )
    negative_infinity = jnp.asarray(-jnp.inf, dtype=dtype)

    def term(*, weight: ScalarFloat, value: ScalarFloat) -> FloatND:
        return func(weight=weight, value=value, subnormal_is_accounted_for=False)

    assert bool(jnp.isneginf(term(weight=subnormal, value=negative_infinity)))
    assert (
        float(term(weight=jnp.asarray(0.0, dtype=dtype), value=negative_infinity))
        == 0.0
    )
    np.testing.assert_allclose(
        float(term(weight=subnormal, value=jnp.asarray(5.0, dtype=dtype))),
        0.0,
        atol=1e-30,
    )


def _negative_smallest_subnormal() -> ScalarFloat:
    """A negative probability the dtype cannot hold as a normal number."""
    dtype = _active_dtype()
    return jnp.asarray(-np.finfo(dtype).smallest_subnormal, dtype=dtype)


def test_a_negative_weight_below_the_normal_range_is_refused_at_unit_mass() -> None:
    """Negative mass too small for the total to notice is still not a distribution.

    Adding it to one leaves one, so the mass budget alone accepts the pair, and
    the arithmetic sign test cannot see it either — the backend reports such a
    weight as `-0`. Dropping the target instead would publish the value of a
    model that placed all its mass on the other one.
    """
    model = _model(rare_probability=_negative_smallest_subnormal)

    with pytest.raises(InvalidValueFunctionError, match="NaN"):
        _source_value(model=model)
    # Inspect the native distribution guard's invalid-value sentinel.
    assert bool(jnp.all(jnp.isnan(_source_value(model=model, runtime_checks=False))))


def _pays_the_smallest_normal(shock: ContinuousState) -> FloatND:
    """A payoff a harmonic transform sends to the top of the dtype's range."""
    return (
        jnp.asarray(_active_dtype().type(np.finfo(_active_dtype()).tiny)) + 0.0 * shock
    )


def _reciprocal(value: FloatND) -> FloatND:
    """The harmonic transform, its own inverse."""
    return 1.0 / value


def test_a_user_written_certainty_equivalent_prices_a_weight_the_dtype_cannot_use() -> (
    None
):
    """A rare target reaches a user's `aggregate` at the share the model gave it.

    `transform` is arbitrary user code and can be unbounded, so a weight below
    the normal range is not a negligible term there: against a near-zero value
    the harmonic transform makes its contribution order one. The engine hands
    `aggregate` a lottery it can multiply, rather than one the hardware
    flushes.
    """
    dtype = _active_dtype()
    tiny = np.longdouble(np.finfo(dtype).tiny)
    rare = np.longdouble(np.asarray(_largest_subnormal()))
    model = _model(
        rare_probability=_largest_subnormal,
        rare_payoff=_pays_the_smallest_normal,
        certainty_equivalent=QuasiArithmeticMean(
            transform=_reciprocal,
            inverse=_reciprocal,
        ),
        arithmetic="exact",
    )

    value = np.longdouble(np.asarray(_source_value(model=model)))
    exact = (np.longdouble(1.0) + rare) / (np.longdouble(1.0) + rare / tiny)

    np.testing.assert_allclose(float(value), float(exact), rtol=1e-5, atol=0)


def _pays_the_top_of_the_range(shock: ContinuousState) -> FloatND:
    """A payoff whose product with a subnormal probability is order one."""
    dtype = _active_dtype()
    return (
        jnp.asarray(dtype.type(1.0) / dtype.type(np.finfo(dtype).tiny), dtype=dtype)
        + 0.0 * shock
    )


def test_a_linear_expectation_prices_a_weight_the_dtype_cannot_use() -> None:
    """A rare target's share reaches the expectation whatever the format can hold.

    Under a linear expectation the rare node contributes `p * V`, so a value
    near the top of the dtype's range makes that order one for a probability
    below the normal range. The published value is therefore continuous across
    the boundary between the smallest normal probability and the largest
    subnormal one, which differ by a single representable step.
    """
    subnormal = np.longdouble(
        np.asarray(
            _source_value(
                model=_model(
                    rare_probability=_largest_subnormal,
                    rare_payoff=_pays_the_top_of_the_range,
                )
            )
        )
    )
    normal = np.longdouble(
        np.asarray(
            _source_value(
                model=_model(
                    rare_probability=_smallest_normal,
                    rare_payoff=_pays_the_top_of_the_range,
                )
            )
        )
    )

    assert float(subnormal) > 1.0
    np.testing.assert_allclose(float(subnormal), float(normal), rtol=1e-5, atol=0)
