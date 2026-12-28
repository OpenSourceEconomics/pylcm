"""Breakpoint geometry helpers map thresholds to a liquid interval partition.

Preimages are clamped to the grid span, intervals are lower-closed/upper-open
(a value exactly on a breakpoint belongs to the interval above), and each
interval's representative point recovers the active affine budget segment.
"""

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.egm.nbegm_breakpoints import (
    affine_coefficients,
    align_cut_with_grid_sides,
    clamp_breakpoints_to_grid,
    interval_midpoints,
    interval_segment_coefficients,
    linear_asset_selection_preimage,
)
from lcm.typing import FloatND, ScalarFloat


def test_clamp_sends_a_degenerate_preimage_outside_the_grid_and_keeps_it_finite() -> (
    None
):
    """A non-finite breakpoint is clamped to a finite point just outside the grid.

    A boundary whose derived variable has (near-)zero slope in the liquid state has no
    finite asset preimage — the affine preimage sends it to ±inf (never crossed) or
    NaN (exactly on the boundary). Clamping keeps every breakpoint finite and just
    outside `[grid_min, grid_max]`, so it collapses to an empty edge interval whose
    midpoint stays finite, while a genuine in-grid breakpoint is left untouched.
    """
    liquid_grid = jnp.asarray([-159132.0, 170433.0, 500000.0])
    breakpoints = jnp.asarray([-jnp.inf, 250000.0, jnp.inf, jnp.nan])

    clamped = clamp_breakpoints_to_grid(
        breakpoints=breakpoints, liquid_grid=liquid_grid
    )

    assert bool(jnp.all(jnp.isfinite(clamped)))
    np.testing.assert_allclose(float(clamped[1]), 250000.0)
    assert float(clamped[0]) < -159132.0
    assert float(clamped[2]) > 500000.0
    assert float(clamped[3]) > 500000.0


def test_clamped_degenerate_breakpoint_yields_finite_interval_midpoints() -> None:
    """A degenerate boundary does not make the live interval's midpoint non-finite.

    The interval that holds the most-negative asset point must have a finite midpoint
    even when another boundary is degenerate, so the affine segment recovered there is
    finite rather than poisoned by a `±inf` interval edge.
    """
    liquid_grid = jnp.asarray([-159132.0, 170433.0, 500000.0])
    degenerate = clamp_breakpoints_to_grid(
        breakpoints=jnp.asarray([-jnp.inf, 300000.0]), liquid_grid=liquid_grid
    )

    midpoints = interval_midpoints(liquid_grid=liquid_grid, breakpoints=degenerate)

    assert bool(jnp.all(jnp.isfinite(midpoints)))


def test_affine_coefficients_recover_slope_and_intercept() -> None:
    """An affine boundary variable's slope and intercept are recovered exactly."""

    def gross_income(assets: ScalarFloat) -> ScalarFloat:
        return 0.04 * assets + 12_000.0

    slope, intercept = affine_coefficients(gross_income)
    np.testing.assert_allclose(slope, 0.04, atol=1e-9)
    np.testing.assert_allclose(intercept, 12_000.0, atol=1e-6)


def test_linear_asset_selection_preimage_inverts_an_increasing_boundary_variable() -> (
    None
):
    """A threshold in an increasing affine variable maps to its asset value.

    Ownership above the threshold keeps the unshifted preimage when the slope is
    positive.
    """

    def gross_income(assets: ScalarFloat) -> ScalarFloat:
        return 0.04 * assets + 12_000.0

    asset_value = linear_asset_selection_preimage(
        z_of_liquid=gross_income,
        threshold=jnp.asarray(20_000.0),
        equality_owner="above",
    )
    np.testing.assert_allclose(asset_value, 200_000.0, atol=1e-3)


def test_linear_asset_selection_preimage_inverts_a_decreasing_boundary_variable() -> (
    None
):
    """A threshold in a decreasing affine variable maps to its asset value.

    Ownership below the threshold keeps the unshifted preimage when the slope is
    negative.
    """

    def countable(assets: ScalarFloat) -> ScalarFloat:
        return -0.5 * assets + 3_000.0

    asset_value = linear_asset_selection_preimage(
        z_of_liquid=countable, threshold=jnp.asarray(1_000.0), equality_owner="below"
    )
    np.testing.assert_allclose(asset_value, 4_000.0, atol=1e-6)


def test_decreasing_coordinate_maps_above_equality_to_the_left_liquid_interval() -> (
    None
):
    """Equality ownership reverses when an affine coordinate decreases in liquid."""

    def debt(liquid: ScalarFloat) -> ScalarFloat:
        return 10.0 - liquid

    selection = linear_asset_selection_preimage(
        z_of_liquid=debt, threshold=jnp.asarray(5.0), equality_owner="above"
    )
    exact = jnp.asarray(5.0)
    next_liquid = jnp.nextafter(exact, jnp.inf)
    intervals = jnp.searchsorted(
        jnp.asarray([selection]), jnp.asarray([exact, next_liquid]), side="right"
    )
    np.testing.assert_array_equal(np.asarray(intervals), np.asarray([0, 1]))


def test_linear_asset_selection_preimage_traces_a_runtime_threshold_and_slope() -> None:
    """The preimage is a traced quantity in the runtime threshold and slope."""

    def make_gross_income(
        rate_of_return: ScalarFloat,
    ) -> Callable[[ScalarFloat], ScalarFloat]:
        def gross_income(assets: ScalarFloat) -> ScalarFloat:
            return rate_of_return * assets + 12_000.0

        return gross_income

    # keyword-only-exempt: library-callback=jax.numpy.vectorize
    def preimage(rate_of_return: ScalarFloat, threshold: ScalarFloat) -> ScalarFloat:
        return linear_asset_selection_preimage(
            z_of_liquid=make_gross_income(rate_of_return),
            threshold=threshold,
            equality_owner="above",
        )

    jitted = jnp.vectorize(preimage)
    # z = 0.05 a + 12000, threshold 17000 -> a = 5000 / 0.05 = 100000.
    np.testing.assert_allclose(
        jitted(jnp.asarray(0.05), jnp.asarray(17_000.0)), 100_000.0, atol=1e-3
    )


def test_interval_midpoints_pick_a_representative_point_per_interval() -> None:
    """Each interval gets an interior point between its bounding breakpoints."""
    grid = jnp.asarray([0.0, 30.0])
    breakpoints = jnp.asarray([8.0, 20.0])
    np.testing.assert_allclose(
        np.asarray(interval_midpoints(liquid_grid=grid, breakpoints=breakpoints)),
        np.asarray([4.0, 14.0, 25.0]),
        atol=1e-6,
    )


def test_interval_segment_coefficients_recover_the_active_affine_segment() -> None:
    """Per interval, a piecewise-affine schedule's active slope and intercept hold."""

    def tax(liquid: FloatND) -> FloatND:
        return (
            0.1 * jnp.minimum(liquid, 8.0)
            + 0.2 * jnp.clip(liquid - 8.0, 0.0, 12.0)
            + 0.3 * jnp.maximum(liquid - 20.0, 0.0)
        )

    midpoints = jnp.asarray([4.0, 14.0, 25.0])
    slopes, intercepts = interval_segment_coefficients(
        schedule=tax, interval_midpoints=midpoints
    )
    np.testing.assert_allclose(np.asarray(slopes), [0.1, 0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(np.asarray(intercepts), [0.0, -0.8, -2.8], atol=1e-5)


def test_the_last_interval_reads_the_slope_above_its_kink_at_the_highest_node() -> None:
    """The highest grid point belongs to the last interval, however narrow that is."""
    dtype = jnp.zeros(()).dtype
    top = 2.0 ** jnp.finfo(dtype).nmant + 32.0
    assert np.spacing(np.asarray(top, dtype=dtype)) == 1.0
    grid = jnp.asarray([top - 6.0, top], dtype=dtype)
    midpoints = interval_midpoints(
        liquid_grid=grid, breakpoints=jnp.asarray([top - 1.0], dtype=dtype)
    )
    assert float(midpoints[-1]) == top


def _doubled(liquid: FloatND) -> FloatND:
    return 2.0 * liquid


@pytest.mark.parametrize("threshold", [-jnp.inf, jnp.inf])
def test_a_threshold_out_of_reach_leaves_its_cut_out_of_reach(threshold: float) -> None:
    """An infinite threshold is not moved next to the grid."""
    cut = align_cut_with_grid_sides(
        cut=jnp.asarray(0.5 * threshold),
        z_of_liquid=_doubled,
        threshold=jnp.asarray(threshold),
        equality_owner="above",
        liquid_grid=jnp.linspace(1.0, 20.0, 5),
    )
    assert float(cut) == threshold
