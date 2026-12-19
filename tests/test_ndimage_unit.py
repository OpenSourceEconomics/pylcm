import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_array_equal

from _lcm.regime_building.ndimage import (
    _compute_indices_and_weights,
    _multiply_all,
    _round_half_away_from_zero,
    _sum_all,
    map_coordinates,
)


def test_map_coordinates_wrong_input_dimensions() -> None:
    values = jnp.arange(2, dtype=jnp.int32)  # ndim = 1
    coordinates = (
        jnp.array([0], dtype=jnp.int32),
        jnp.array([1], dtype=jnp.int32),
    )  # len = 2
    with pytest.raises(ValueError, match="coordinates must be a sequence of length"):
        map_coordinates(input=values, coordinates=coordinates)


def test_map_coordinates_extrapolation() -> None:
    x = jnp.arange(3.0)
    c = (jnp.array([-2.0, -1.0, 5.0, 10.0]),)

    got = map_coordinates(input=x, coordinates=c)
    expected = c[0]

    assert_array_equal(got, expected)


def test_nonempty_sum() -> None:
    a = jnp.arange(3, dtype=jnp.int32)

    expected = a + a + a
    got = _sum_all((a, a, a))

    assert_array_equal(got, expected)


def test_nonempty_prod() -> None:
    a = jnp.arange(3, dtype=jnp.int32)

    expected = a * a * a
    got = _multiply_all((a, a, a))

    assert_array_equal(got, expected)


def test_round_half_away_from_zero_integer() -> None:
    a = jnp.array([1, 2], dtype=jnp.int32)
    assert_array_equal(_round_half_away_from_zero(a), a)


def test_round_half_away_from_zero_float() -> None:
    a = jnp.array([0.5, 1.5], dtype=jnp.float32)

    expected = jnp.array([1, 2], dtype=jnp.int32)
    got = _round_half_away_from_zero(a)

    assert_array_equal(got, expected)


def test_linear_indices_and_weights_inside_domain() -> None:
    """Test that the indices and weights are correct for a points inside the domain."""
    coordinates = jnp.array([0, 0.5, 1])

    (idx_low, weight_low), (idx_high, weight_high) = _compute_indices_and_weights(
        coordinate=coordinates, input_size=2
    )

    assert_array_equal(idx_low, jnp.array([0, 0, 0], dtype=jnp.int32))
    assert_array_equal(weight_low, jnp.array([1, 0.5, 0], dtype=jnp.float32))
    assert_array_equal(idx_high, jnp.array([1, 1, 1], dtype=jnp.int32))
    assert_array_equal(weight_high, jnp.array([0, 0.5, 1], dtype=jnp.float32))


def test_linear_indices_and_weights_outside_domain() -> None:
    coordinates = jnp.array([-1.0, 2.0])

    (idx_low, weight_low), (idx_high, weight_high) = _compute_indices_and_weights(
        coordinate=coordinates, input_size=2
    )

    assert_array_equal(idx_low, jnp.array([0, 0], dtype=jnp.int32))
    assert_array_equal(weight_low, jnp.array([2, -1], dtype=jnp.float32))
    assert_array_equal(idx_high, jnp.array([1, 1], dtype=jnp.int32))
    assert_array_equal(weight_high, jnp.array([-1, 2], dtype=jnp.float32))


def test_linear_indices_and_weights_read_the_coordinate_once() -> None:
    """Index and weights derive from one materialized copy of the coordinate.

    Left free, the compiler may recompute the coordinate separately for the
    gather index and for the weight. When the two copies round differently, a
    coordinate within an ulp of a node pairs the index of one cell with the
    weight of the neighbouring cell, so the read jumps by the neighbour's value.
    """
    closed = jax.make_jaxpr(
        lambda c: _compute_indices_and_weights(coordinate=c, input_size=5)
    )(1.0)
    coordinate = closed.jaxpr.invars[0]

    readers = [
        eqn.primitive.name for eqn in closed.jaxpr.eqns if coordinate in eqn.invars
    ]

    assert readers == ["optimization_barrier"]
