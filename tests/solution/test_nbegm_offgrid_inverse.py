"""NBEGM coh-space inversion must drop off-grid endogenous points.

The Euler inversion recovers a current cash-on-hand `coh_endog` for each
post-decision savings node. A high savings node can imply a `coh_endog` above the
largest cash-on-hand the liquid grid can fund (`coh_grid[-1]`). That endogenous
point is off-grid: the agent would need more current liquid than the grid holds.
It must be dropped, not clipped onto the top liquid node — clipping admits an
infeasible high-consumption candidate that inflates the value through the
upper-asset region. Because the EGM value is a max over feasible candidates, it
must never exceed the dense feasible Bellman optimum; a value above brute is the
fingerprint of an admitted off-grid candidate.
"""

import jax.numpy as jnp
import numpy as np

from _lcm.egm.nbegm_step import (
    _law_at_savings,
    _savings_reaching,
    nbegm_multi_interval_step,
    nbegm_unified_step,
)
from lcm.typing import FloatND
from tests.solution._crra_preferences import crra_preferences
from tests.solution._nbegm_step_helpers import crra_utility, dense_brute_value


def test_boundary_inverse_rejects_a_target_outside_the_law_image() -> None:
    """A clamped inverse is not credited with an unreachable landing point."""
    savings = jnp.asarray([0.0, 5.0, 10.0])
    landing = jnp.asarray([0.0, 5.0, 10.0])

    recovered = _savings_reaching(
        target=jnp.asarray(20.0),
        savings_grid=savings,
        next_liquid=landing,
        side="above",
    )

    assert bool(jnp.isnan(recovered))


def test_boundary_inverse_nudges_fp32_savings_onto_the_requested_side() -> None:
    """A rounded inverse lands strictly above a strict upper-side boundary."""
    dtype = jnp.float32
    savings = jnp.linspace(
        dtype(-1.2120126485824585), dtype(15.608104705810547), 13, dtype=dtype
    )
    landing = dtype(2.3379552364349365) * savings + dtype(-2.2215158939361572)
    boundary = dtype(8.0)
    target = jnp.nextafter(boundary, dtype(jnp.inf))

    recovered = _savings_reaching(
        target=target, savings_grid=savings, next_liquid=landing, side="above"
    )
    reached = _law_at_savings(
        savings=recovered, savings_grid=savings, next_liquid=landing
    )

    assert bool(reached >= target)
    assert bool(reached > boundary)


def test_multi_interval_step_drops_off_grid_inverse_at_the_upper_boundary() -> None:
    """A continuous-kink budget never values above the dense feasible optimum, even
    where many savings nodes imply an off-grid endogenous cash-on-hand."""
    crra = 2.0
    discount_factor = 0.95
    gross_return = 1.03
    income = 1.0
    base = 2.0
    rate = 0.3
    exemption = 2.4

    # A small liquid grid and a far-reaching savings grid: many savings nodes imply
    # `coh_endog` well above `coh_grid[-1]`, so the off-grid inverse, if clipped to
    # the top liquid node, admits a clearly infeasible candidate.
    liquid_grid = jnp.linspace(0.1, 6.0, 160)
    savings_grid = jnp.linspace(0.0, 200.0, 240)

    def coh_of_liquid(liquid: FloatND) -> FloatND:
        return liquid + base - rate * jnp.maximum(liquid - exemption, 0.0)

    def next_value_of_liquid(liquid: FloatND) -> FloatND:
        return crra_utility(consumption=liquid, crra=crra)

    def next_marginal_of_liquid(liquid: FloatND) -> FloatND:
        return liquid ** (-crra)

    coh_slopes = jnp.asarray([1.0, 1.0 - rate])
    coh_intercepts = jnp.asarray([base, base + rate * exemption])
    breakpoints = jnp.asarray([exemption])

    (value, _marginal, _policy), _ = nbegm_multi_interval_step(
        next_value=next_value_of_liquid(liquid_grid),
        next_marginal=next_marginal_of_liquid(liquid_grid),
        liquid_grid=liquid_grid,
        next_liquid_grid=liquid_grid,
        savings_grid=savings_grid,
        discount_factor=jnp.asarray(discount_factor),
        preferences=crra_preferences(crra=crra),
        next_liquid=(gross_return) * savings_grid + income,
        marginal_return=jnp.full_like(savings_grid, gross_return),
        coh_slopes=coh_slopes,
        coh_intercepts=coh_intercepts,
        breakpoints=breakpoints,
    )
    brute = dense_brute_value(
        liquid_grid=liquid_grid,
        coh_of_liquid=coh_of_liquid,
        next_value_of_liquid=next_value_of_liquid,
        crra=crra,
        discount_factor=jnp.asarray(discount_factor),
        gross_return=gross_return,
        income=income,
    )
    # The EGM value is a max over feasible candidates, so it can never exceed the
    # dense feasible Bellman optimum by more than interpolation tolerance. A clipped
    # off-grid (infeasible high-consumption) candidate is the only thing that can
    # push it above brute, and that shows up at the top liquid node.
    excess = np.asarray(value) - np.asarray(brute)
    assert np.max(excess) <= 5e-3, f"max(step - brute) = {np.max(excess)}"


def test_unified_step_drops_off_grid_inverse_at_the_upper_boundary() -> None:
    """The mixed jump-and-kink step's top case must also drop off-grid inverses.

    The top case has an unbounded upper edge, so a clipped off-grid endogenous
    point lands inside the case and would otherwise be admitted. The value must
    never exceed the dense feasible Bellman optimum across the subsidy cliff.
    """
    crra = 2.0
    discount_factor = 0.95
    gross_return = 1.03
    income = 1.0
    base = 2.0
    subsidy = 1.0
    cliff = 2.4

    liquid_grid = jnp.linspace(0.1, 6.0, 160)
    savings_grid = jnp.linspace(0.0, 200.0, 240)

    def coh_of_liquid(liquid: FloatND) -> FloatND:
        # A downward subsidy cliff at `cliff`: coh = liquid + base + subsidy below,
        # liquid + base above (a jump down of `subsidy`).
        return liquid + base + subsidy * (liquid < cliff)

    def next_value_of_liquid(liquid: FloatND) -> FloatND:
        return crra_utility(consumption=liquid, crra=crra)

    def next_marginal_of_liquid(liquid: FloatND) -> FloatND:
        return liquid ** (-crra)

    coh_slopes = jnp.asarray([1.0, 1.0])
    coh_intercepts = jnp.asarray([base + subsidy, base])
    breakpoints = jnp.asarray([cliff])

    (value, _marginal, _policy), _ = nbegm_unified_step(
        next_value=next_value_of_liquid(liquid_grid),
        next_marginal=next_marginal_of_liquid(liquid_grid),
        liquid_grid=liquid_grid,
        next_liquid_grid=liquid_grid,
        savings_grid=savings_grid,
        discount_factor=jnp.asarray(discount_factor),
        preferences=crra_preferences(crra=crra),
        next_liquid=(gross_return) * savings_grid + income,
        marginal_return=jnp.full_like(savings_grid, gross_return),
        coh_slopes=coh_slopes,
        coh_intercepts=coh_intercepts,
        breakpoints=breakpoints,
        jump_mask=(True,),
    )
    brute = dense_brute_value(
        liquid_grid=liquid_grid,
        coh_of_liquid=coh_of_liquid,
        next_value_of_liquid=next_value_of_liquid,
        crra=crra,
        discount_factor=jnp.asarray(discount_factor),
        gross_return=gross_return,
        income=income,
    )
    excess = np.asarray(value) - np.asarray(brute)
    assert np.max(excess) <= 5e-3, f"max(step - brute) = {np.max(excess)}"
