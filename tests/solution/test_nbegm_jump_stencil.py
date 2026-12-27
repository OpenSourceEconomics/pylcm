"""The jump-aware continuation read must not bridge a neighboring jump.

`_jump_aware_interp` reconstructs a one-sided limit at each cliff by extrapolating
from the nearest same-side grid nodes. When two cliffs are close relative to the
grid spacing, the naive nearest-two-nodes stencil reaches across the neighboring
cliff and bridges its discontinuity, so the recovered one-sided value is wrong.
Each side's stencil must stay within the interval bounded by the adjacent cliffs.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.egm.nbegm_step import (
    EqualityOwner,
    _boundary_targeting_coh,
    _bounded_limit_above,
    _bounded_limit_below,
    _jump_aware_interp,
)
from tests.solution._crra_preferences import crra_preferences


def test_jump_aware_interp_does_not_bridge_a_neighboring_jump() -> None:
    """A query just above the first of two close cliffs takes its limit from the
    middle segment, not from nodes across the second cliff."""
    grid = jnp.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    # Two close cliffs at 2.5 and 3.5; node index 3 is the lone middle-segment node.
    # Below first cliff -> 10, middle -> 50, above second cliff -> 100.
    values = jnp.array([10.0, 10.0, 10.0, 50.0, 100.0, 100.0, 100.0])
    breakpoints = jnp.array([2.5, 3.5])

    # 2.6 sits in the middle segment (level 50). Its above-first-cliff limit must be
    # the middle segment's value, not a bridge toward the above-second-cliff 100.
    query = jnp.array([2.6])
    out = np.asarray(
        _jump_aware_interp(
            query=query,
            grid=grid,
            values=values,
            breakpoints=breakpoints,
            equality_owner="otherwise",
        )
    )
    np.testing.assert_allclose(out, [50.0], atol=1e-6)


def test_jump_aware_interp_below_side_does_not_bridge_previous_jump() -> None:
    """The below-side limit of the second cliff stays within the middle segment."""
    grid = jnp.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    values = jnp.array([10.0, 10.0, 10.0, 50.0, 100.0, 100.0, 100.0])
    breakpoints = jnp.array([2.5, 3.5])

    # 3.4 sits in the middle segment (level 50). Its below-second-cliff limit must be
    # the middle segment's value, not a bridge back toward the below-first-cliff 10.
    query = jnp.array([3.4])
    out = np.asarray(
        _jump_aware_interp(
            query=query,
            grid=grid,
            values=values,
            breakpoints=breakpoints,
            equality_owner="otherwise",
        )
    )
    np.testing.assert_allclose(out, [50.0], atol=1e-6)


@pytest.mark.parametrize(
    ("equality_owner", "query", "expected"),
    [("otherwise", 3.5, 12.5), ("when", 2.5, 6.5)],
)
def test_jump_aware_interp_uses_the_value_of_a_node_on_the_cliff(
    *, equality_owner: EqualityOwner, query: float, expected: float
) -> None:
    """The side that owns a cliff on a node reads the node's own value there.

    On that side the squares 4, 9 and 16 belong to the nodes 2, 3 and 4, and the read
    halfway between two of them is their mean.
    """
    grid = jnp.arange(7.0)
    in_owner = grid >= 3.0 if equality_owner == "otherwise" else grid <= 3.0
    values = jnp.where(in_owner, grid**2, 100.0)
    out = _jump_aware_interp(
        query=jnp.asarray([query]),
        grid=grid,
        values=values,
        breakpoints=jnp.asarray([3.0, 9.0]),
        equality_owner=equality_owner,
    )
    np.testing.assert_allclose(np.asarray(out), [expected], atol=1e-6)


def test_limit_below_a_cliff_uses_a_node_on_the_previous_cliff() -> None:
    """A node on the lower cliff belongs to the interval above that cliff."""
    grid = jnp.arange(7.0)
    values = jnp.where(grid >= 2.0, 10.0 * grid, 0.0)
    out = _bounded_limit_below(
        grid=grid,
        values=values,
        limit=jnp.asarray(3.5),
        prev_limit=jnp.asarray(2.0),
        n=7,
    )
    np.testing.assert_allclose(float(out), 35.0, atol=1e-5)


def test_bounded_limit_below_uses_only_nodes_above_the_previous_cliff() -> None:
    """The below-side limit reads the middle segment, not nodes across the prior
    cliff — the shared helper used by both the jump-aware read and the
    boundary-targeting branch."""
    grid = jnp.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    values = jnp.array([10.0, 10.0, 10.0, 50.0, 100.0, 100.0, 100.0])
    # Approaching the second cliff (3.5) from below, bounded above the first (2.5):
    # only node 3 (value 50) qualifies, so the limit is the middle level 50.
    out = float(
        _bounded_limit_below(
            grid=grid,
            values=values,
            limit=jnp.asarray(3.5),
            prev_limit=jnp.asarray(2.5),
            n=7,
        )
    )
    np.testing.assert_allclose(out, 50.0, atol=1e-6)


def test_bounded_limit_above_uses_only_nodes_below_the_next_cliff() -> None:
    """The above-side limit reads the middle segment, not nodes across the next
    cliff."""
    grid = jnp.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    values = jnp.array([10.0, 10.0, 10.0, 50.0, 100.0, 100.0, 100.0])
    # Approaching the first cliff (2.5) from above, bounded below the second (3.5):
    # only node 3 (value 50) qualifies, so the limit is the middle level 50.
    out = float(
        _bounded_limit_above(
            grid=grid,
            values=values,
            limit=jnp.asarray(2.5),
            next_limit=jnp.asarray(3.5),
            n=7,
        )
    )
    np.testing.assert_allclose(out, 50.0, atol=1e-6)


def test_boundary_targeting_coh_reads_continuation_without_bridging_lower_cliff() -> (
    None
):
    """The mixed step's boundary-targeting candidate reads the continuation just
    below a cliff from the segment between it and the cliff below, not bridged
    across the lower cliff.

    The candidate value is `u(coh - s_kink) + beta * V(asset_limit^-)`, so backing
    `V(asset_limit^-)` out of the returned value must give the middle-segment level
    (50), not a value extrapolated across the neighbouring jump (70).
    """
    grid = jnp.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    # Continuation jumps at 2.5 and 3.5: below 2.5 -> 10, middle -> 50, above -> 100.
    next_value = jnp.array([10.0, 10.0, 10.0, 50.0, 100.0, 100.0, 100.0])
    asset_limit = 3.5
    income, gross_return, crra, discount_factor = 1.0, 1.0, 2.0, 0.95
    coh_case_grid = grid + 10.0
    valid = jnp.ones(grid.shape[0], dtype=bool)
    savings_grid = jnp.linspace(0.0, 9.0, grid.shape[0])

    kink, _ = _boundary_targeting_coh(
        liquid_grid=grid,
        next_liquid_grid=grid,
        coh_case_grid=coh_case_grid,
        next_value=next_value,
        discount_factor=jnp.asarray(discount_factor),
        preferences=crra_preferences(crra=crra),
        savings_grid=savings_grid,
        next_liquid=gross_return * savings_grid + income,
        asset_limit=jnp.asarray(asset_limit),
        prev_limit=jnp.asarray(2.5),
        next_limit=grid[-1] + 1.0,
        equality_owner="otherwise",
        side="below",
        coh_slope=jnp.ones_like(grid),
        valid=valid,
    )

    limit_minus = float(np.nextafter(np.float32(asset_limit), np.float32(-np.inf)))
    s_kink = (limit_minus - income) / gross_return
    kink_consumption0 = float(coh_case_grid[0]) - s_kink
    utility0 = kink_consumption0 ** (1.0 - crra) / (1.0 - crra)
    value_limit_minus = (float(kink[1][0]) - utility0) / discount_factor
    np.testing.assert_allclose(value_limit_minus, 50.0, atol=1e-3)
