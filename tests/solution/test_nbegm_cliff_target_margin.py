"""Save-to-cliff targets land just past the cliff, at every scale and precision.

A child value jump creates a one-sided optimum: save to just inside the cliff's
owning side. The displacement must clear the rounding of the affine savings law
that maps the target onto the child's liquid axis — and no more, or it overshoots
the next cliff.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import DTypeLike

from _lcm.solution.nbegm import cliff_target_margin
from lcm.typing import FloatND


def _highest(dtype: DTypeLike) -> FloatND:
    """The highest savings node."""
    return jnp.asarray(20.0, dtype=dtype)


@pytest.mark.usefixtures("x64_enabled")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("jump", [1.0, 1e5])
def test_the_margin_clears_the_cliff_on_both_sides(
    *, dtype: DTypeLike, jump: float
) -> None:
    """Both nudged targets map strictly past the jump on their own side."""
    slope = jnp.asarray(1.05, dtype=dtype)
    intercept = jnp.asarray(4.0, dtype=dtype)
    jumps = jnp.asarray([jump], dtype=dtype)
    s_star = (jumps - intercept) / slope
    step_down, step_up = cliff_target_margin(
        s_star=s_star,
        slope=slope,
        intercept=intercept,
        highest_savings=_highest(dtype),
        dtype=dtype,
    )
    below = slope * (s_star - step_down) + intercept
    above = slope * (s_star + step_up) + intercept
    assert float(below[0]) < jump < float(above[0])


@pytest.mark.usefixtures("x64_enabled")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_the_margin_never_reaches_a_neighbouring_cliff(dtype: DTypeLike) -> None:
    """The steps between two preimages stay within a quarter of their separation."""
    slope = jnp.asarray(1.0, dtype=dtype)
    intercept = jnp.asarray(0.0, dtype=dtype)
    s_star = jnp.asarray([1.0, 1.0 + 1e-3], dtype=dtype)
    step_down, step_up = cliff_target_margin(
        s_star=s_star,
        slope=slope,
        intercept=intercept,
        highest_savings=_highest(dtype),
        dtype=dtype,
    )
    assert float(step_up[0]) < 0.25 * 1e-3 + 1e-12
    assert float(step_down[1]) < 0.25 * 1e-3 + 1e-12


@pytest.mark.usefixtures("x64_enabled")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_the_margin_passes_cliffs_at_one_threshold_together(dtype: DTypeLike) -> None:
    """Jumps at one threshold are one cliff; a jump one float above is passed too."""
    first = jnp.asarray(10.0, dtype=dtype)
    s_star = jnp.stack([first, first, jnp.nextafter(first, jnp.asarray(11, dtype))])
    step_down, step_up = cliff_target_margin(
        s_star=s_star,
        slope=jnp.asarray(1.0, dtype=dtype),
        intercept=jnp.asarray(0.0, dtype=dtype),
        highest_savings=_highest(dtype),
        dtype=dtype,
    )
    assert float(jnp.max(s_star[:2] - step_down[:2])) < float(s_star[0])
    assert float(s_star[2] + step_up[2]) > float(s_star[2])


@pytest.mark.usefixtures("x64_enabled")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("half_width", [1, 2, 3, 8])
def test_the_margin_offers_both_sides_of_a_narrow_interval(
    *, dtype: DTypeLike, half_width: int
) -> None:
    """An interval a few floats wide keeps a target inside, and one on either side."""
    spacing = np.spacing(np.asarray(3.0, dtype=dtype))
    s_star = jnp.asarray(
        [3.0 - half_width * spacing, 3.0 + half_width * spacing], dtype=dtype
    )
    step_down, step_up = cliff_target_margin(
        s_star=s_star,
        slope=jnp.asarray(1.0, dtype=dtype),
        intercept=jnp.asarray(0.0, dtype=dtype),
        highest_savings=_highest(dtype),
        dtype=dtype,
    )
    below, above = s_star - step_down, s_star + step_up
    lower, upper = float(s_star[0]), float(s_star[1])
    assert float(below[0]) < lower <= float(above[0]) < upper < float(above[1])


def _relative_margin_in_eps(dtype: DTypeLike) -> float:
    """Displacement as a share of `s_star`, expressed in units of the dtype's eps."""
    slope = jnp.asarray(1.0, dtype=dtype)
    intercept = jnp.asarray(4.0, dtype=dtype)
    s_star = (jnp.asarray([100.0], dtype=dtype) - intercept) / slope
    _step_down, step_up = cliff_target_margin(
        s_star=s_star,
        slope=slope,
        intercept=intercept,
        highest_savings=_highest(dtype),
        dtype=dtype,
    )
    return float(step_up[0] / s_star[0]) / float(jnp.finfo(dtype).eps)


@pytest.mark.usefixtures("x64_enabled")
def test_the_margin_is_relatively_the_same_in_both_precisions() -> None:
    """The displacement is a fixed count of the law's roundings, not a fixed band.

    Scaling the margin by `|s_star|` and a fixed ULP count instead makes its
    relative size precision-dependent: the same nudge moves a float32 target
    orders of magnitude further, relative to the target, than a float64 one.
    """
    np.testing.assert_allclose(
        _relative_margin_in_eps(jnp.float32),
        _relative_margin_in_eps(jnp.float64),
        rtol=1e-6,
    )
