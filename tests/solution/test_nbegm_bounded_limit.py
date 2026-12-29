"""One-sided continuation limits never read across their own cliff.

`_bounded_limit_below` estimates the continuation just below a cliff and
`_bounded_limit_above` just above it, each restricted to grid nodes between that
cliff and its neighbour so the stencil never spans a discontinuity. When two
cliffs fall inside one grid cell the enclosed interval holds no node at all;
the helpers then read the nearest node on their own side of the cliff rather
than the first node past it, which belongs to the branch they exist to exclude.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.egm.nbegm_step import (
    _bounded_limit_above,
    _bounded_limit_below,
    _jump_aware_interp,
    _kink_aware_interp,
)
from _lcm.solution.nbegm import _augment_liquid_with_jump_sides
from lcm.case_piece import EqualityOwner

GRID = jnp.arange(6.0)
VALUES = GRID**2


def test_limit_from_below_stays_below_the_cliff_when_no_node_lies_between() -> None:
    """With `(0.3, 0.7)` empty, the limit below `0.7` reads the node at `0.0`.

    The first node above `0.3` is `1.0`, on the far side of the cliff at `0.7`,
    so reading it would pair a save-to-`0.7` policy with the continuation of
    the branch above `0.7`.
    """
    below = float(
        _bounded_limit_below(
            grid=GRID,
            values=VALUES,
            limit=jnp.asarray(0.7),
            prev_limit=jnp.asarray(0.3),
            n=GRID.shape[0],
        )
    )
    np.testing.assert_allclose(below, 0.0, atol=1e-12)


def test_limit_from_above_stays_above_the_cliff_when_no_node_lies_between() -> None:
    """With `(0.3, 0.7)` empty, the limit above `0.3` reads the node at `1.0`."""
    above = float(
        _bounded_limit_above(
            grid=GRID,
            values=VALUES,
            limit=jnp.asarray(0.3),
            next_limit=jnp.asarray(0.7),
            n=GRID.shape[0],
        )
    )
    np.testing.assert_allclose(above, 1.0, atol=1e-12)


def test_limit_from_below_extrapolates_from_two_in_interval_nodes() -> None:
    """With `(0.5, 3.5)` holding three nodes, the limit is the linear extension.

    The two nodes nearest the cliff are `2.0` and `3.0` with values `4.0` and
    `9.0`, so the limit at `3.5` extends that secant to `11.5`.
    """
    below = float(
        _bounded_limit_below(
            grid=GRID,
            values=VALUES,
            limit=jnp.asarray(3.5),
            prev_limit=jnp.asarray(0.5),
            n=GRID.shape[0],
        )
    )
    np.testing.assert_allclose(below, 11.5, atol=1e-12)


def test_limit_from_above_extrapolates_from_two_in_interval_nodes() -> None:
    """With `(0.5, 3.5)` holding three nodes, the limit above `0.5` is `0.0`.

    The two nodes nearest the cliff are `1.0` and `2.0` with values `1.0` and
    `4.0`; extending that secant back to `0.5` gives `-0.5`.
    """
    above = float(
        _bounded_limit_above(
            grid=GRID,
            values=VALUES,
            limit=jnp.asarray(0.5),
            next_limit=jnp.asarray(3.5),
            n=GRID.shape[0],
        )
    )
    np.testing.assert_allclose(above, -0.5, atol=1e-12)


def test_the_limit_on_a_node_with_both_sides_is_the_value_of_the_own_side() -> None:
    """A row that holds a jump repeats the node: the lower side, then the upper."""
    grid = jnp.array([9.0, 10.0, 10.5, 10.5, 11.0, 12.0])
    values = jnp.array([0.0, 1.0, 2.0, 10.0, 11.0, 12.0])
    limit = jnp.asarray(10.5)
    below = _bounded_limit_below(
        grid=grid,
        values=values,
        limit=limit,
        prev_limit=None,
        n=6,
    )
    above = _bounded_limit_above(
        grid=grid,
        values=values,
        limit=limit,
        next_limit=None,
        n=6,
    )
    assert (float(below), float(above)) == (2.0, 10.0)


@pytest.mark.parametrize(
    ("equality_owner", "declared_below"),
    [("when", False), ("when", True), ("otherwise", False)],
)
@pytest.mark.parametrize("n_copies", [2, 3])
def test_a_stored_jump_point_has_the_value_of_the_upper_side(
    *, equality_owner: EqualityOwner, declared_below: bool, n_copies: int
) -> None:
    """The regime that reads the row does not decide which side holds at the jump.

    A regime that counts the threshold to the lower side stores the next number as its
    jump point, while the regime that reads the row declares the threshold itself.
    """
    jump = jnp.asarray(10.5)
    declared = jnp.nextafter(jump, -jnp.inf) if declared_below else jump
    grid = jnp.concatenate(
        [jnp.array([8.0, 9.0]), jnp.full(n_copies, jump), jnp.array([11.0, 12.0])]
    )
    values = jnp.array([5.0, 5.0, 5.0, *([2.0] * (n_copies + 1))])
    query = jnp.stack(
        [jnp.nextafter(jump, -jnp.inf), jump, jnp.nextafter(jump, jnp.inf)]
    )
    one = _kink_aware_interp(
        query=query,
        grid=grid,
        values=values,
        limit=declared,
        equality_owner=equality_owner,
    )
    many = _jump_aware_interp(
        query=query,
        grid=grid,
        values=values,
        breakpoints=jnp.stack([8.5, declared]),
        equality_owner=equality_owner,
    )
    np.testing.assert_array_equal(one, [5.0, 2.0, 2.0])
    np.testing.assert_array_equal(many, [5.0, 2.0, 2.0])


def test_the_points_beside_neighbouring_jumps_stay_on_their_side() -> None:
    """Two jumps at neighbouring numbers leave only the lower one between them."""
    lower = jnp.asarray(10.5)
    upper = jnp.nextafter(lower, jnp.inf)
    points, published, _ = _augment_liquid_with_jump_sides(
        liquid_grid=jnp.array([9.0, 10.5, 12.0]), jumps=jnp.stack([lower, upper])
    )
    before = jnp.nextafter(lower, -jnp.inf)
    after = jnp.nextafter(upper, jnp.inf)
    np.testing.assert_array_equal(
        points, jnp.stack([9.0, before, lower, lower, lower, after, 12.0])
    )
    np.testing.assert_array_equal(
        published, jnp.stack([9.0, lower, lower, lower, upper, upper, 12.0])
    )


@pytest.mark.coverage(backends=("cpu",), precisions="both")
def test_a_stored_jump_next_to_the_limit_is_not_a_slope() -> None:
    """The stencil does not cross a jump that only the row knows."""
    grid = jnp.asarray([1.0, 2.0, 2.0, 3.0])
    values = jnp.asarray([1.0, 2.0, 7.0, 8.0])
    below = _bounded_limit_below(
        grid=grid, values=values, limit=jnp.asarray(2.5), prev_limit=None, n=4
    )
    above = _bounded_limit_above(
        grid=grid, values=values, limit=jnp.asarray(1.5), next_limit=None, n=4
    )
    assert (float(below), float(above)) == (7.0, 2.0)
