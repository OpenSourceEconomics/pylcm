"""DS-2024 App.2 housing keeps the next-housing choice inside the grid bounds.

The NEGM solve searches the next-housing choice on an outer grid floored at a
small positive stock and capped at the top housing level, but the forward
simulation re-optimises over the symmetric `housing_investment` action grid
`[-housing_max, housing_max]`. A delta that drives
`next_housing = housing + housing_investment` below the floor lands where the CES
service flow `H^{1-gamma_H}` is NaN, and a delta above the cap extrapolates off
the solved outer grid; the budget feasibility mask catches neither. The
`housing_stays_in_bounds` constraint masks both out-of-range deltas, mirroring
the solve's floored, capped outer grid, so the simulated policy never steps onto
an out-of-bounds house.
"""

from collections.abc import Callable

import jax.numpy as jnp
import pytest

from lcm import LinSpacedGrid
from lcm.typing import BoolND
from tests.conftest import EXACT_KERNEL_SKIP_REASON
from tests.test_models import ds_app2_housing as m

pytestmark = pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)


def _bounds_constraint() -> tuple[Callable[..., BoolND], float, float]:
    """Build the model and return its housing-bounds constraint plus the bounds."""
    model = m.build_model(n_grid=8, n_periods=3, n_consumption=60)
    working = model.user_regimes["working"]
    constraint = working.constraints["housing_stays_in_bounds"]
    housing_state = working.states["housing"]
    assert isinstance(housing_state, LinSpacedGrid)
    # The model declares this constraint as a plain function.
    return constraint, housing_state.start, housing_state.stop  # ty: ignore[invalid-explicit-return]


def test_next_housing_below_the_floor_is_infeasible() -> None:
    """A next house below `housing_min` is masked out.

    The symmetric investment grid can drive `next_housing` below the floor, into
    the NaN region of the CES service flow; the constraint rejects it.
    """
    constraint, housing_min, _ = _bounds_constraint()
    below_floor = jnp.asarray(housing_min - 1.0)
    assert bool(constraint(new_housing=below_floor)) is False


def test_next_housing_above_the_cap_is_infeasible() -> None:
    """A next house above `housing_max` is masked out.

    The symmetric investment grid can drive `next_housing` above the top outer
    node, off the solved grid; the constraint rejects it.
    """
    constraint, _, housing_max = _bounds_constraint()
    above_cap = jnp.asarray(housing_max + 1.0)
    assert bool(constraint(new_housing=above_cap)) is False


def test_next_housing_inside_the_grid_is_feasible() -> None:
    """A next house strictly inside `[housing_min, housing_max]` is feasible."""
    constraint, housing_min, housing_max = _bounds_constraint()
    interior = jnp.asarray(0.5 * (housing_min + housing_max))
    assert bool(constraint(new_housing=interior)) is True
