"""Multi-interval NBEGM step against a dense single-period brute oracle.

A piecewise-affine budget partitions the liquid axis into intervals on which
cash-on-hand is affine. The multi-interval step runs EGM per interval, masks each
candidate to its interval, and merges by the branch-aware upper envelope. A
continuous-kink budget (a tax bracket with no jump) produces a continuous,
kinked-but-monotone cash-on-hand; the step must reproduce the dense-consumption
Bellman max where both are exact.
"""

import itertools
from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.egm.nbegm_step import (
    nbegm_discrete_envelope_step,
    nbegm_multi_interval_step,
    nbegm_recurring_jump_step,
    nbegm_unified_step,
    nbegm_unified_step_savings,
)
from lcm import (
    AgeGrid,
    ConsumptionSavingsRegime,
    IrregSpacedGrid,
    LiquidMargin,
    Model,
    Regime,
    affine_breakpoint,
    categorical,
    fixed_transition,
    piecewise_affine,
    post_decision_lower_bound,
)
from lcm.solvers import NBEGM, GridSearch
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    FloatND,
    ScalarInt,
)
from tests.conftest import assert_agrees_to_ulp
from tests.solution._crra_preferences import crra_preferences
from tests.solution._nbegm_step_helpers import crra_utility, dense_brute_value


def test_multi_interval_step_matches_brute_through_a_continuous_tax_kink() -> None:
    """A continuous tax-bracket kink in the budget reproduces the dense oracle.

    Cash-on-hand is `liquid + base` below an exemption and taxed above it, so its
    slope drops from 1 to 1 - rate at the bracket edge — a continuous kink, no
    jump. The two-interval EGM merge must track the dense-consumption Bellman max
    across the asset interior.
    """
    crra = 2.0
    discount_factor = 0.95
    gross_return = 1.03
    income = 1.0
    base = 2.0
    rate = 0.3
    exemption = 12.0

    liquid_grid = jnp.linspace(0.1, 30.0, 160)
    savings_grid = jnp.linspace(0.0, 28.0, 200)

    def coh_of_liquid(liquid: ContinuousState) -> FloatND:
        return liquid + base - rate * jnp.maximum(liquid - exemption, 0.0)

    def next_value_of_liquid(liquid: ContinuousState) -> FloatND:
        return crra_utility(consumption=liquid, crra=crra)

    def next_marginal_of_liquid(liquid: ContinuousState) -> FloatND:
        return liquid ** (-crra)

    # Below the kink: coh = liquid + base (slope 1). Above: coh = (1-rate)*liquid +
    # base + rate*exemption.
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

    interior = (np.asarray(liquid_grid) > 1.0) & (np.asarray(liquid_grid) < 28.0)
    np.testing.assert_allclose(
        np.asarray(value)[interior], np.asarray(brute)[interior], atol=2e-2, rtol=5e-3
    )


def test_multi_interval_step_matches_brute_through_a_convex_kink() -> None:
    """A convex budget kink (slope rising with liquid) still tracks the oracle.

    A subsidy that phases in above a threshold makes cash-on-hand convex in liquid,
    so the value function can be non-concave there — the case the branch-aware
    upper envelope exists for. The step must still reproduce the dense Bellman max.
    """
    crra = 2.0
    discount_factor = 0.95
    gross_return = 1.03
    income = 1.0
    base = 2.0
    slope_low = 0.7
    slope_high = 1.3
    knot = 10.0

    liquid_grid = jnp.linspace(0.1, 30.0, 160)
    savings_grid = jnp.linspace(0.0, 28.0, 200)

    def coh_of_liquid(liquid: ContinuousState) -> FloatND:
        return (
            base
            + slope_low * jnp.minimum(liquid, knot)
            + slope_high * jnp.maximum(liquid - knot, 0.0)
        )

    def next_value_of_liquid(liquid: ContinuousState) -> FloatND:
        return crra_utility(consumption=liquid, crra=crra)

    def next_marginal_of_liquid(liquid: ContinuousState) -> FloatND:
        return liquid ** (-crra)

    coh_slopes = jnp.asarray([slope_low, slope_high])
    coh_intercepts = jnp.asarray([base, base + (slope_low - slope_high) * knot])
    breakpoints = jnp.asarray([knot])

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
    interior = (np.asarray(liquid_grid) > 1.0) & (np.asarray(liquid_grid) < 28.0)
    np.testing.assert_allclose(
        np.asarray(value)[interior], np.asarray(brute)[interior], atol=2e-2, rtol=5e-3
    )


def test_multi_interval_step_matches_brute_through_two_continuous_kinks() -> None:
    """Two bracket edges (three affine segments) still reproduce the dense oracle.

    A two-bracket tax bends cash-on-hand twice, partitioning the liquid axis into
    three affine intervals. The single coh-space EGM inversion tracks the dense
    Bellman max across all three, with no seam at either kink.
    """
    crra = 2.0
    discount_factor = 0.95
    gross_return = 1.03
    income = 1.0
    base = 2.0
    rate_low = 0.2
    rate_high = 0.45
    knot_low = 8.0
    knot_high = 18.0

    liquid_grid = jnp.linspace(0.1, 30.0, 160)
    savings_grid = jnp.linspace(0.0, 28.0, 200)

    def coh_of_liquid(liquid: ContinuousState) -> FloatND:
        return (
            liquid
            + base
            - rate_low * jnp.clip(liquid - knot_low, 0.0, knot_high - knot_low)
            - rate_high * jnp.maximum(liquid - knot_high, 0.0)
        )

    def next_value_of_liquid(liquid: ContinuousState) -> FloatND:
        return crra_utility(consumption=liquid, crra=crra)

    def next_marginal_of_liquid(liquid: ContinuousState) -> FloatND:
        return liquid ** (-crra)

    # The first bracket stops accruing at knot_high. Beyond that point only
    # rate_high applies to additional liquid wealth.
    coh_slopes = jnp.asarray([1.0, 1.0 - rate_low, 1.0 - rate_high])
    coh_intercepts = jnp.asarray(
        [
            base,
            base + rate_low * knot_low,
            base + rate_low * knot_low + (rate_high - rate_low) * knot_high,
        ]
    )
    breakpoints = jnp.asarray([knot_low, knot_high])

    # Check the two budget representations on both sides and at each bracket
    # edge before approximation error in the Bellman comparison can hide a mismatch.
    probes = jnp.concatenate((liquid_grid, breakpoints))
    interval = jnp.searchsorted(breakpoints, probes, side="right")
    assert_agrees_to_ulp(
        got=coh_slopes[interval] * probes + coh_intercepts[interval],
        expected=coh_of_liquid(probes),
        n_ulp=4,
    )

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
    interior = (np.asarray(liquid_grid) > 1.0) & (np.asarray(liquid_grid) < 28.0)
    np.testing.assert_allclose(
        np.asarray(value)[interior], np.asarray(brute)[interior], atol=2e-2, rtol=5e-3
    )


def test_multi_interval_step_matches_brute_through_a_hard_constraint_floor() -> None:
    """A cash-on-hand floor (a slope-0 segment) yields a flat value where it binds.

    Cash-on-hand is topped up to a floor below a threshold liquid level, so its
    slope is zero there and the value is constant across the floored region. The
    step's flat-corner handling reproduces the dense Bellman max both where the
    floor binds and on the unconstrained segment above it.
    """
    crra = 2.0
    discount_factor = 0.95
    gross_return = 1.03
    income = 1.0
    base = 2.0
    floor = 5.0
    knot = floor - base

    liquid_grid = jnp.linspace(0.1, 30.0, 160)
    savings_grid = jnp.linspace(0.0, 28.0, 200)

    def coh_of_liquid(liquid: ContinuousState) -> FloatND:
        return jnp.maximum(liquid + base, floor)

    def next_value_of_liquid(liquid: ContinuousState) -> FloatND:
        return crra_utility(consumption=liquid, crra=crra)

    def next_marginal_of_liquid(liquid: ContinuousState) -> FloatND:
        return liquid ** (-crra)

    coh_slopes = jnp.asarray([0.0, 1.0])
    coh_intercepts = jnp.asarray([floor, base])
    breakpoints = jnp.asarray([knot])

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
        flat_interval_mask=(True, False),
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
    interior = (np.asarray(liquid_grid) > 0.5) & (np.asarray(liquid_grid) < 28.0)
    np.testing.assert_allclose(
        np.asarray(value)[interior], np.asarray(brute)[interior], atol=2e-2, rtol=5e-3
    )


def test_jump_step_matches_brute_through_two_additive_cliffs() -> None:
    """Two downward subsidy cliffs (three levels) reproduce the dense oracle.

    Cash-on-hand jumps down as liquid crosses each asset cliff (the subsidy drops),
    so the budget is discontinuous and the value function jumps there. The masked
    three-case merge must track the dense Bellman max on each side of both cliffs.
    """
    crra = 2.0
    discount_factor = 0.95
    gross_return = 1.03
    income = 1.0
    subsidy_levels = jnp.asarray([3.0, 1.5, 0.5])
    jump_breakpoints = jnp.asarray([5.0, 12.0])

    liquid_grid = jnp.linspace(0.1, 30.0, 200)
    savings_grid = jnp.linspace(0.0, 28.0, 220)

    def coh_of_liquid(liquid: ContinuousState) -> FloatND:
        interval = jnp.searchsorted(jump_breakpoints, liquid, side="right")
        return liquid + subsidy_levels[interval]

    def next_value_of_liquid(liquid: ContinuousState) -> FloatND:
        return crra_utility(consumption=liquid, crra=crra)

    def next_marginal_of_liquid(liquid: ContinuousState) -> FloatND:
        return liquid ** (-crra)

    (value, _marginal, _policy), _ = nbegm_recurring_jump_step(
        next_value=next_value_of_liquid(liquid_grid),
        next_marginal=next_marginal_of_liquid(liquid_grid),
        liquid_grid=liquid_grid,
        next_liquid_grid=liquid_grid,
        savings_grid=savings_grid,
        discount_factor=jnp.asarray(discount_factor),
        preferences=crra_preferences(crra=crra),
        next_liquid=(gross_return) * savings_grid + income,
        marginal_return=jnp.full_like(savings_grid, gross_return),
        subsidy_levels=subsidy_levels,
        jump_breakpoints=jump_breakpoints,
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
    # Exclude a one-cell neighbourhood of each cliff, where the grid straddles the
    # discontinuity, as the recurring-jump agreement test does.
    liquid = np.asarray(liquid_grid)
    near_cliff = (np.abs(liquid - 5.0) < 0.3) | (np.abs(liquid - 12.0) < 0.3)
    interior = (liquid > 1.0) & (liquid < 27.0) & ~near_cliff
    np.testing.assert_allclose(
        np.asarray(value)[interior], np.asarray(brute)[interior], atol=3e-2, rtol=8e-3
    )


def test_unified_step_matches_brute_through_a_jump_then_a_kink() -> None:
    """A budget with one jump and one continuous kink reproduces the dense oracle.

    Cash-on-hand jumps down at a subsidy cliff and bends at a tax bracket above it,
    so the budget mixes a discontinuity and a continuous kink. The unified step
    solves each continuous case by coh inversion and masks across the jump, tracking
    the dense Bellman max on both sides of the cliff and through the kink.
    """
    crra = 2.0
    discount_factor = 0.95
    gross_return = 1.03
    income = 1.0
    sub_low = 0.5
    sub_high = 3.0
    cliff = 6.0
    rate = 0.3
    exemption = 14.0

    liquid_grid = jnp.linspace(0.1, 30.0, 200)
    savings_grid = jnp.linspace(0.0, 28.0, 220)

    def coh_of_liquid(liquid: ContinuousState) -> FloatND:
        subsidy = jnp.where(liquid < cliff, sub_high, sub_low)
        tax = rate * jnp.maximum(liquid - exemption, 0.0)
        return liquid + subsidy - tax

    def next_value_of_liquid(liquid: ContinuousState) -> FloatND:
        return crra_utility(consumption=liquid, crra=crra)

    def next_marginal_of_liquid(liquid: ContinuousState) -> FloatND:
        return liquid ** (-crra)

    # Intervals: [0,cliff): coh=liquid+sub_high; [cliff,exemption): liquid+sub_low;
    # [exemption,inf): (1-rate)*liquid + sub_low + rate*exemption.
    coh_slopes = jnp.asarray([1.0, 1.0, 1.0 - rate])
    coh_intercepts = jnp.asarray([sub_high, sub_low, sub_low + rate * exemption])
    breakpoints = jnp.asarray([cliff, exemption])
    jump_mask = (True, False)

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
        jump_mask=jump_mask,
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
    liquid = np.asarray(liquid_grid)
    near = (np.abs(liquid - cliff) < 0.3) | (np.abs(liquid - exemption) < 0.3)
    interior = (liquid > 1.0) & (liquid < 27.0) & ~near
    np.testing.assert_allclose(
        np.asarray(value)[interior], np.asarray(brute)[interior], atol=3e-2, rtol=8e-3
    )


def test_discrete_envelope_step_matches_brute_over_a_binary_choice() -> None:
    """A binary discrete choice over two budgets reproduces the dense oracle.

    Two discrete options (e.g. buy private insurance or not) each shift cash-on-hand
    differently; the value is the upper envelope over the two NBEGM solves. The
    discrete-envelope step must equal a dense brute that maximises over both the
    discrete choice and consumption.
    """
    crra = 2.0
    discount_factor = 0.95
    gross_return = 1.03
    income = 1.0
    base_yes = 4.0  # higher cash-on-hand level when buying
    base_no = 1.0

    liquid_grid = jnp.linspace(0.1, 30.0, 160)
    savings_grid = jnp.linspace(0.0, 28.0, 200)

    def coh_yes(liquid: ContinuousState) -> FloatND:
        return liquid + base_yes

    def coh_no(liquid: ContinuousState) -> FloatND:
        return liquid + base_no

    def next_value_of_liquid(liquid: ContinuousState) -> FloatND:
        return crra_utility(consumption=liquid, crra=crra)

    def next_marginal_of_liquid(liquid: ContinuousState) -> FloatND:
        return liquid ** (-crra)

    choices = (
        frozendict(
            {
                "coh_slopes": jnp.asarray([1.0]),
                "coh_intercepts": jnp.asarray([base_yes]),
                "breakpoints": jnp.zeros((0,)),
            }
        ),
        frozendict(
            {
                "coh_slopes": jnp.asarray([1.0]),
                "coh_intercepts": jnp.asarray([base_no]),
                "breakpoints": jnp.zeros((0,)),
            }
        ),
    )

    (value, _marginal, _policy, choice), _ = nbegm_discrete_envelope_step(
        next_value=next_value_of_liquid(liquid_grid),
        next_marginal=next_marginal_of_liquid(liquid_grid),
        liquid_grid=liquid_grid,
        next_liquid_grid=liquid_grid,
        savings_grid=savings_grid,
        discount_factor=jnp.asarray(discount_factor),
        preferences=crra_preferences(crra=crra),
        next_liquid=(gross_return) * savings_grid + income,
        marginal_return=jnp.full_like(savings_grid, gross_return),
        choices=choices,
    )

    # Dense brute over both the discrete choice and consumption.
    def brute_choice(coh_of_liquid: Callable[[FloatND], FloatND]) -> FloatND:
        return dense_brute_value(
            liquid_grid=liquid_grid,
            coh_of_liquid=coh_of_liquid,
            next_value_of_liquid=next_value_of_liquid,
            crra=crra,
            discount_factor=jnp.asarray(discount_factor),
            gross_return=gross_return,
            income=income,
        )

    brute = jnp.maximum(brute_choice(coh_yes), brute_choice(coh_no))
    interior = (np.asarray(liquid_grid) > 1.0) & (np.asarray(liquid_grid) < 28.0)
    np.testing.assert_allclose(
        np.asarray(value)[interior], np.asarray(brute)[interior], atol=2e-2, rtol=5e-3
    )
    # The higher-cash-on-hand option is always at least as good here.
    assert np.all(np.asarray(choice)[interior] == 0)


def test_discrete_envelope_step_smooths_with_an_ev1_taste_shock() -> None:
    """With a taste-shock scale the value is the scaled logsum over the choices.

    EV1 taste shocks smooth the discrete choice: the value is `scale * logsumexp`
    over the per-choice NBEGM values, matching a dense brute that takes the same
    logsum over each choice's Bellman max.
    """
    crra = 2.0
    discount_factor = 0.95
    gross_return = 1.03
    income = 1.0
    base_yes = 2.5
    base_no = 2.0
    scale = 0.5

    liquid_grid = jnp.linspace(0.1, 30.0, 160)
    savings_grid = jnp.linspace(0.0, 28.0, 200)

    def next_value_of_liquid(liquid: ContinuousState) -> FloatND:
        return crra_utility(consumption=liquid, crra=crra)

    def next_marginal_of_liquid(liquid: ContinuousState) -> FloatND:
        return liquid ** (-crra)

    choices = (
        frozendict(
            {
                "coh_slopes": jnp.asarray([1.0]),
                "coh_intercepts": jnp.asarray([base_yes]),
                "breakpoints": jnp.zeros((0,)),
            }
        ),
        frozendict(
            {
                "coh_slopes": jnp.asarray([1.0]),
                "coh_intercepts": jnp.asarray([base_no]),
                "breakpoints": jnp.zeros((0,)),
            }
        ),
    )

    (value, _marginal, _policy, _choice), _ = nbegm_discrete_envelope_step(
        next_value=next_value_of_liquid(liquid_grid),
        next_marginal=next_marginal_of_liquid(liquid_grid),
        liquid_grid=liquid_grid,
        next_liquid_grid=liquid_grid,
        savings_grid=savings_grid,
        discount_factor=jnp.asarray(discount_factor),
        preferences=crra_preferences(crra=crra),
        next_liquid=(gross_return) * savings_grid + income,
        marginal_return=jnp.full_like(savings_grid, gross_return),
        choices=choices,
        taste_shock_scale=scale,
    )

    def brute_choice(base: float) -> FloatND:
        return dense_brute_value(
            liquid_grid=liquid_grid,
            coh_of_liquid=lambda liquid: liquid + base,
            next_value_of_liquid=next_value_of_liquid,
            crra=crra,
            discount_factor=jnp.asarray(discount_factor),
            gross_return=gross_return,
            income=income,
        )

    stacked = jnp.stack([brute_choice(base_yes), brute_choice(base_no)])
    brute = scale * jax.scipy.special.logsumexp(stacked / scale, axis=0)
    interior = (np.asarray(liquid_grid) > 1.0) & (np.asarray(liquid_grid) < 28.0)
    np.testing.assert_allclose(
        np.asarray(value)[interior], np.asarray(brute)[interior], atol=2e-2, rtol=5e-3
    )


# Coincident breakpoints. Two or more breakpoints at the same liquid coordinate
# (under the kernel's own comparison, i.e. equal in the working format) form one
# group. The intervals between them have zero width: no liquid lies in them, so
# no case may read its cash-on-hand from them, and which slot of the group carries
# the jump must not matter. The tests below check that against a brute-force
# oracle that shares no code with the kernels, and against the same budget written
# with one breakpoint per group.

_TIE_LIQUID = (0.5, 1.0, 1.5, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0)
_TIE_SAVINGS = tuple(float(s) for s in np.linspace(0.0, 12.0, 25) ** 1.5 / 12.0**0.5)
_TIE_DISCOUNT = 0.9
# Each layout lists `(coordinate, n_jumps, n_kinks)` per group of coincident
# breakpoints; "adjacent floats" puts a jump and a kink one ulp apart instead.
_TIE_LAYOUTS: dict[str, tuple[tuple[float, int, int], ...]] = {
    "jump and kink between nodes": ((3.5, 1, 1), (7.0, 1, 0)),
    "jump and kink on a node": ((4.0, 1, 1),),
    "two kinks": ((3.5, 0, 2), (7.0, 1, 0)),
    "two jumps": ((3.5, 2, 0), (6.0, 0, 1)),
    "two jumps and a kink": ((3.5, 2, 1),),
    "a jump and two kinks": ((3.5, 1, 2), (7.0, 0, 1)),
    "at the lower grid end": ((0.5, 1, 1), (6.0, 1, 0)),
    "at the upper grid end": ((3.0, 1, 0), (10.0, 1, 1)),
    "beyond both grid ends": ((-9.5, 1, 1), (4.5, 1, 0), (19.5, 1, 1)),
    "adjacent floats": ((3.5, 1, 0), (np.nan, 0, 1)),
}


def _tie_cuts(
    *, layout: tuple[tuple[float, int, int], ...], dtype: np.dtype
) -> tuple[np.ndarray, tuple[str, ...], tuple[tuple[int, ...], ...]]:
    """Sorted cuts, their canonical kinds, and the slots of each group."""
    cuts: list[float] = []
    kinds: list[str] = []
    groups: list[tuple[int, ...]] = []
    for coordinate, n_jumps, n_kinks in layout:
        at = (
            np.nextafter(np.asarray(cuts[-1], dtype=dtype), np.asarray(np.inf, dtype))
            if np.isnan(coordinate)
            else np.asarray(coordinate, dtype=dtype)
        )
        groups.append(tuple(range(len(cuts), len(cuts) + n_jumps + n_kinks)))
        cuts.extend([float(at)] * (n_jumps + n_kinks))
        kinds.extend(["jump"] * n_jumps + ["kink"] * n_kinks)
    return np.asarray(cuts, dtype=dtype), tuple(kinds), tuple(groups)


def _tie_budget(
    *, cuts: np.ndarray, kinds: tuple[str, ...], seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-interval cash-on-hand slope and intercept: concave kinks, jumps both ways.

    Interval `i` is `[cuts[i-1], cuts[i])`. Within a group the intervals between
    the coincident cuts are empty; they carry the partially applied group, which
    describes no liquid.
    """
    rng = np.random.default_rng(seed)
    slope = rng.uniform(0.9, 1.1)
    intercept = rng.uniform(1.0, 1.5)
    slopes, intercepts = [slope], [intercept]
    for cut, kind in zip(cuts, kinds, strict=True):
        if kind == "kink":
            new_slope = slope * rng.uniform(0.6, 0.95)
            intercept += (slope - new_slope) * float(cut)
            slope = new_slope
        else:
            intercept += rng.uniform(-0.6, 1.2)
        slopes.append(slope)
        intercepts.append(intercept)
    return np.asarray(slopes), np.asarray(intercepts)


def _cash_on_hand(
    *,
    liquid: np.ndarray,
    cuts: np.ndarray,
    slopes: np.ndarray,
    intercepts: np.ndarray,
) -> np.ndarray:
    """The budget: the interval holding each liquid point, never an empty one."""
    interval = np.searchsorted(cuts, liquid, side="right")
    return slopes[interval] * liquid + intercepts[interval]


def _feasible_maximum(
    *, cash: float, savings: np.ndarray, continuation: np.ndarray, discount: float
) -> float:
    """Brute-force `max_c log(c) + discount * V(cash - c)` over feasible consumption.

    `V` is the continuation interpolated linearly between savings nodes, savings
    stay within the savings grid. A fine consumption grid gives the brute-force
    maximum; the exact optimum on each linear piece of `V` (log utility) refines it,
    so the result is the feasible maximum up to rounding, not a grid approximation.
    """
    low = max(cash - savings[-1], 0.0)
    high = cash - savings[0]
    consumption = np.linspace(low, high, 200_001)
    consumption = consumption[consumption > 0.0]
    brute = np.max(
        np.log(consumption)
        + discount * np.interp(cash - consumption, savings, continuation)
    )
    exact = -np.inf
    for k in range(savings.shape[0] - 1):
        gradient = (continuation[k + 1] - continuation[k]) / (
            savings[k + 1] - savings[k]
        )
        piece_low = max(cash - savings[k + 1], np.finfo(float).tiny)
        piece_high = cash - savings[k]
        if piece_high <= 0.0:
            continue
        stationary = 1.0 / (discount * gradient) if gradient > 0.0 else piece_high
        chosen = min(max(stationary, piece_low), piece_high)
        exact = max(
            exact,
            np.log(chosen)
            + discount * (continuation[k] + gradient * (cash - chosen - savings[k])),
        )
    assert brute <= exact + 1e-9
    return max(brute, exact)


def _jump_slot_assignments(
    *, kinds: tuple[str, ...], groups: tuple[tuple[int, ...], ...]
) -> tuple[tuple[int, ...], ...]:
    """Every way to place each group's jumps on the group's slots, sorted positions."""
    per_group = tuple(
        tuple(
            itertools.combinations(group, sum(kinds[slot] == "jump" for slot in group))
        )
        for group in groups
    )
    return tuple(
        tuple(sorted(slot for chosen in combination for slot in chosen))
        for combination in itertools.product(*per_group)
    )


def _merged(
    *,
    cuts: np.ndarray,
    kinds: tuple[str, ...],
    groups: tuple[tuple[int, ...], ...],
    slopes: np.ndarray,
    intercepts: np.ndarray,
) -> tuple[np.ndarray, tuple[str, ...], np.ndarray, np.ndarray]:
    """The same budget with one breakpoint per group (a jump if any member jumps)."""
    keep = [0] + [group[-1] + 1 for group in groups]
    return (
        cuts[[group[0] for group in groups]],
        tuple(
            "jump" if any(kinds[slot] == "jump" for slot in group) else "kink"
            for group in groups
        ),
        slopes[keep],
        intercepts[keep],
    )


def _solve_savings_rows(
    *,
    cuts: np.ndarray,
    slopes: np.ndarray,
    intercepts: np.ndarray,
    positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the savings-continuation step under jit, vmapped over input rows."""
    dtype = jnp.asarray(0.0).dtype
    rows = _savings_rows(
        jnp.asarray(cuts, dtype=dtype),
        jnp.asarray(slopes, dtype=dtype),
        jnp.asarray(intercepts, dtype=dtype),
        jnp.asarray(positions, dtype=jnp.int32),
    )
    value, marginal, policy = rows
    return np.asarray(value), np.asarray(marginal), np.asarray(policy)


# keyword-only-exempt: library-callback=jax.vmap
def _savings_row(
    cuts: FloatND, slopes: FloatND, intercepts: FloatND, positions: FloatND
) -> tuple[FloatND, FloatND, FloatND]:
    """One row of `_solve_savings_rows`: traced jump positions, as per cell."""
    savings = jnp.asarray(_TIE_SAVINGS, dtype=cuts.dtype)
    return nbegm_unified_step_savings(
        cont_value=1.5 * jnp.log1p(savings),
        cont_marginal=1.5 / (1.0 + savings),
        liquid_grid=jnp.asarray(_TIE_LIQUID, dtype=cuts.dtype),
        savings_grid=savings,
        discount_factor=jnp.asarray(_TIE_DISCOUNT, dtype=cuts.dtype),
        preferences=crra_preferences(crra=1.0),
        coh_slopes=slopes,
        coh_intercepts=intercepts,
        breakpoints=cuts,
        jump_positions=tuple(positions[j] for j in range(positions.shape[0])),
        arithmetic="ordinary",
    )


_savings_rows = jax.jit(jax.vmap(_savings_row, in_axes=(None, 0, 0, 0)))


def test_tied_jump_and_kink_extend_each_case_from_its_own_side() -> None:
    """A zero-width interval never supplies a case's cash-on-hand.

    Cash is x below 4 and 2x from 4 on; the cuts at 4 are any number of
    coincident breakpoints, any of them jumps. Log utility and continuation
    log(1+s), discounted by 1/2, give Euler cash 2 and 5: only the first lies below
    4, so at x=3 the best offer is the no-save corner, c = 3, V = log 3, marginal
    1/3. The empty intervals carry a cash slope of 9, which no case may read.
    """
    dtype = jnp.asarray(0.0).dtype
    savings = jnp.asarray([0.0, 1.0], dtype=dtype)

    @jax.jit
    def solve(*, slopes: FloatND, positions: FloatND) -> tuple[FloatND, ...]:
        return nbegm_unified_step_savings(
            cont_value=jnp.log1p(savings),
            cont_marginal=1.0 / (1.0 + savings),
            liquid_grid=jnp.asarray([1.0, 3.0, 5.0, 7.0], dtype=dtype),
            savings_grid=savings,
            discount_factor=jnp.asarray(0.5, dtype=dtype),
            preferences=crra_preferences(crra=1.0),
            coh_slopes=slopes,
            coh_intercepts=jnp.zeros_like(slopes),
            breakpoints=jnp.full((slopes.shape[0] - 1,), 4.0, dtype=dtype),
            jump_positions=tuple(positions[j] for j in range(positions.shape[0])),
            arithmetic="ordinary",
        )

    for n_cuts in (2, 3, 4):
        slopes = jnp.asarray([1.0] + [9.0] * (n_cuts - 1) + [2.0], dtype=dtype)
        for n_jumps in range(1, n_cuts + 1):
            reference = None
            for positions in itertools.combinations(range(n_cuts), n_jumps):
                value, marginal, policy = (
                    np.asarray(channel)
                    for channel in solve(
                        slopes=slopes,
                        positions=jnp.asarray(positions, dtype=jnp.int32),
                    )
                )
                np.testing.assert_array_equal(policy[1], 3.0)
                np.testing.assert_allclose(
                    [value[1], marginal[1]],
                    [np.log(3.0), 1.0 / 3.0],
                    rtol=8 * np.finfo(value.dtype).eps,
                    atol=0.0,
                )
                rows = (value.tobytes(), marginal.tobytes(), policy.tobytes())
                reference = rows if reference is None else reference
                assert rows == reference, (n_cuts, positions)


@pytest.mark.parametrize("layout_name", tuple(_TIE_LAYOUTS))
def test_coincident_breakpoints_publish_no_value_above_the_feasible_maximum(
    layout_name: str,
) -> None:
    """Generated budgets with coincident breakpoints, against a brute-force oracle.

    For each layout and five drawn budgets: every placement of the jumps on a
    group's slots, and garbage in the empty intervals, publish bitwise the same
    arrays; the published value is never above the feasible maximum and never
    below the no-save corner; and it equals the same budget written with one
    breakpoint per group.
    """
    dtype = np.dtype(jnp.asarray(0.0).dtype)
    cuts, kinds, groups = _tie_cuts(layout=_TIE_LAYOUTS[layout_name], dtype=dtype)
    assignments = _jump_slot_assignments(kinds=kinds, groups=groups)
    empty = np.diff(cuts) == 0.0
    liquid = np.asarray(_TIE_LIQUID, dtype=dtype).astype(float)
    savings = np.asarray(_TIE_SAVINGS)
    continuation = 1.5 * np.log1p(savings)
    tolerance = 64 * np.finfo(dtype).eps
    for seed in range(5):
        slopes, intercepts = _tie_budget(cuts=cuts, kinds=kinds, seed=seed)
        # Shift the whole budget up until every grid point affords consumption.
        lowest = np.min(
            _cash_on_hand(
                liquid=liquid,
                cuts=cuts.astype(float),
                slopes=slopes,
                intercepts=intercepts,
            )
        )
        intercepts = intercepts + max(0.0, 0.5 - lowest)
        slopes = slopes.astype(dtype).astype(float)
        intercepts = intercepts.astype(dtype).astype(float)
        garbage_slopes = np.where(np.r_[False, empty, False], 9.0, slopes)
        garbage_intercepts = np.where(np.r_[False, empty, False], -7.0, intercepts)
        n_rows = len(assignments)
        value, marginal, policy = _solve_savings_rows(
            cuts=cuts,
            slopes=np.concatenate([np.tile(slopes, (n_rows, 1)), [garbage_slopes]]),
            intercepts=np.concatenate(
                [np.tile(intercepts, (n_rows, 1)), [garbage_intercepts]]
            ),
            positions=np.asarray([*assignments, assignments[0]], dtype=np.int32),
        )
        for channel in (value, marginal, policy):
            for row in channel[1:]:
                assert row.tobytes() == channel[0].tobytes(), (layout_name, seed)

        cash = _cash_on_hand(
            liquid=liquid, cuts=cuts.astype(float), slopes=slopes, intercepts=intercepts
        )
        assert np.all(cash > savings[0])
        oracle = np.asarray(
            [
                _feasible_maximum(
                    cash=float(level),
                    savings=savings,
                    continuation=continuation,
                    discount=_TIE_DISCOUNT,
                )
                for level in cash
            ]
        )
        corner = np.log(cash - savings[0]) + _TIE_DISCOUNT * continuation[0]
        scale = tolerance * np.maximum(1.0, np.abs(oracle))
        assert np.all(np.isfinite(value[0])), (layout_name, seed)
        assert np.all(value[0] <= oracle + scale), (
            layout_name,
            seed,
            value[0] - oracle,
        )
        assert np.all(value[0] >= corner - scale), (
            layout_name,
            seed,
            value[0] - corner,
        )

        if not empty.any():
            continue
        merged_cuts, merged_kinds, merged_slopes, merged_intercepts = _merged(
            cuts=cuts, kinds=kinds, groups=groups, slopes=slopes, intercepts=intercepts
        )
        # As many rows as above: the compiled arithmetic rounds by batch size.
        n_solved = len(value)
        merged_positions = [j for j, kind in enumerate(merged_kinds) if kind == "jump"]
        merged = _solve_savings_rows(
            cuts=merged_cuts,
            slopes=np.tile(merged_slopes, (n_solved, 1)),
            intercepts=np.tile(merged_intercepts, (n_solved, 1)),
            positions=np.tile(
                np.asarray(merged_positions, dtype=np.int32), (n_solved, 1)
            ),
        )
        for tied, single in zip((value, marginal, policy), merged, strict=True):
            assert tied[0].tobytes() == single[0].tobytes(), (layout_name, seed)


_LIQUID_STEP_GRID = jnp.linspace(0.1, 30.0, 200)
_LIQUID_STEP_SAVINGS = jnp.linspace(0.0, 28.0, 220)


def _unified_liquid_step(
    *,
    coh_slopes: FloatND,
    coh_intercepts: FloatND,
    breakpoints: FloatND,
    jump_mask: tuple[bool, ...],
) -> tuple[FloatND, FloatND, FloatND]:
    """The unified step on a CRRA-2 problem with a liquid continuation."""
    return nbegm_unified_step(
        next_value=crra_utility(consumption=_LIQUID_STEP_GRID, crra=2.0),
        next_marginal=_LIQUID_STEP_GRID**-2.0,
        liquid_grid=_LIQUID_STEP_GRID,
        next_liquid_grid=_LIQUID_STEP_GRID,
        savings_grid=_LIQUID_STEP_SAVINGS,
        discount_factor=jnp.asarray(0.95),
        preferences=crra_preferences(crra=2.0),
        next_liquid=1.03 * _LIQUID_STEP_SAVINGS + 1.0,
        marginal_return=jnp.full_like(_LIQUID_STEP_SAVINGS, 1.03),
        coh_slopes=coh_slopes,
        coh_intercepts=coh_intercepts,
        breakpoints=breakpoints,
        jump_mask=jump_mask,
    )[0]


def _recurring_liquid_step(
    *, subsidy_levels: FloatND, jump_breakpoints: FloatND
) -> tuple[FloatND, FloatND, FloatND]:
    """The N-cliff step on the same problem."""
    return nbegm_recurring_jump_step(
        next_value=crra_utility(consumption=_LIQUID_STEP_GRID, crra=2.0),
        next_marginal=_LIQUID_STEP_GRID**-2.0,
        liquid_grid=_LIQUID_STEP_GRID,
        next_liquid_grid=_LIQUID_STEP_GRID,
        savings_grid=_LIQUID_STEP_SAVINGS,
        discount_factor=jnp.asarray(0.95),
        preferences=crra_preferences(crra=2.0),
        next_liquid=1.03 * _LIQUID_STEP_SAVINGS + 1.0,
        marginal_return=jnp.full_like(_LIQUID_STEP_SAVINGS, 1.03),
        subsidy_levels=subsidy_levels,
        jump_breakpoints=jump_breakpoints,
    )[0]


def _assert_same_rows(
    *,
    tied: tuple[FloatND, FloatND, FloatND],
    single: tuple[FloatND, FloatND, FloatND],
) -> None:
    for tied_channel, single_channel in zip(tied, single, strict=True):
        assert (
            np.asarray(tied_channel).tobytes() == np.asarray(single_channel).tobytes()
        )


def test_coincident_breakpoints_in_the_liquid_steps_equal_one_breakpoint() -> None:
    """The liquid-continuation steps solve a tie group as its single breakpoint.

    A subsidy cliff at 6 and a tax kink at 14 (the unified step's oracle test
    above), written with a second breakpoint at 6 in either slot: a kink, or a
    second jump through an empty middle level. The N-cliff step sees the cliff at
    6 twice. Each must publish what the single-breakpoint budget publishes; the
    neighbouring cliff that bounds a one-sided continuation read is the nearest one
    at a different coordinate.
    """
    tax = 0.5 + 0.3 * 14.0
    single = _unified_liquid_step(
        coh_slopes=jnp.asarray([1.0, 1.0, 0.7]),
        coh_intercepts=jnp.asarray([3.0, 0.5, tax]),
        breakpoints=jnp.asarray([6.0, 14.0]),
        jump_mask=(True, False),
    )
    for jump_mask in ((True, False, False), (False, True, False), (True, True, False)):
        tied = _unified_liquid_step(
            coh_slopes=jnp.asarray([1.0, 9.0, 1.0, 0.7]),
            coh_intercepts=jnp.asarray([3.0, -7.0, 0.5, tax]),
            breakpoints=jnp.asarray([6.0, 6.0, 14.0]),
            jump_mask=jump_mask,
        )
        _assert_same_rows(tied=tied, single=single)

    single = _recurring_liquid_step(
        subsidy_levels=jnp.asarray([3.0, 0.5]), jump_breakpoints=jnp.asarray([6.0])
    )
    for empty_level in (1.7, 9.0):
        tied = _recurring_liquid_step(
            subsidy_levels=jnp.asarray([3.0, empty_level, 0.5]),
            jump_breakpoints=jnp.asarray([6.0, 6.0]),
        )
        _assert_same_rows(tied=tied, single=single)


@categorical(ordered=False)
class RegimeId:
    parent: ScalarInt
    done: ScalarInt


@piecewise_affine(
    output="jump",
    variable="liquid",
    breakpoints=(affine_breakpoint(threshold="jump_at", kind="jump"),),
)
def _tie_jump(*, liquid: ContinuousState, jump_at: FloatND) -> FloatND:
    return jnp.where(liquid >= jump_at, 1.5, 0.0)


@piecewise_affine(
    output="kink",
    variable="liquid",
    breakpoints=(affine_breakpoint(threshold="kink_at", kind="continuous_kink"),),
)
def _tie_kink(*, liquid: ContinuousState, kink_at: FloatND) -> FloatND:
    return jnp.where(liquid >= kink_at, 0.5 * (liquid - kink_at), 0.0)


def _resources_jump_first(
    *, liquid: ContinuousState, jump: FloatND, kink: FloatND
) -> FloatND:
    return 1.0 + liquid + jump + kink


def _resources_kink_first(
    *, liquid: ContinuousState, kink: FloatND, jump: FloatND
) -> FloatND:
    return 1.0 + liquid + jump + kink


def _tie_utility(*, consumption: ContinuousAction, z: ContinuousState) -> FloatND:
    return jnp.log(consumption) + 0.0 * z


def _tie_savings(*, resources: FloatND, consumption: ContinuousAction) -> FloatND:
    return resources - consumption


def _tie_next_liquid(*, savings: FloatND) -> ContinuousState:
    return savings


def _tie_terminal(*, liquid: ContinuousState, z: ContinuousState) -> FloatND:
    return liquid + 0.0 * z


def _tie_value_at_two(
    *,
    variant: str,
    jump_read: Literal["bridged", "one_sided"],
    pool: str,
    signature: str,
) -> np.ndarray:
    """V(liquid=2) of a public NB-EGM model with a jump and a kink at liquid 3.

    `pool` orders the two schedules in the regime's functions, `signature` in
    the budget's arguments. Resources are 3 at liquid 2, the continuation is
    linear, so the feasible maximum of log(c) + 3 - c is 2 at c = 1.
    """
    if variant == "interior":
        liquid, saved = (0, 1, 2, 2.5, 4, 6), (0, 1.5, 2.75, 5, 7, 9)
    else:
        liquid, saved = (0, 1, 2, 4, 6), (0, 1.5, 3.5, 5, 7, 9)
    margin = LiquidMargin(
        state="liquid",
        action="consumption",
        resources="resources",
        post_decision_state="savings",
    )
    schedules = (("jump", _tie_jump), ("kink", _tie_kink))
    passive = IrregSpacedGrid(points=np.asarray([0.0, 1.0]))
    saved_grid = IrregSpacedGrid(points=np.asarray(saved, dtype=float))
    parent = ConsumptionSavingsRegime(
        liquid=margin,
        states={
            "liquid": IrregSpacedGrid(points=np.asarray(liquid, dtype=float)),
            "z": passive,
        },
        actions={
            "consumption": IrregSpacedGrid(
                points=np.asarray([0.125, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0])
            )
        },
        functions={
            **dict(schedules if pool == "JK" else schedules[::-1]),
            "resources": (
                _resources_jump_first if signature == "JK" else _resources_kink_first
            ),
            "utility": _tie_utility,
            "savings": _tie_savings,
        },
        constraints={"borrowing": post_decision_lower_bound(margin=margin, lower=0.0)},
        state_transitions={"liquid": _tie_next_liquid, "z": fixed_transition("z")},
        solver=NBEGM(
            savings_grid=saved_grid,
            jump_read=jump_read,
            envelope_arithmetic="ordinary",
        ),
    )
    done = Regime(
        states={"liquid": saved_grid, "z": passive},
        functions={"utility": _tie_terminal},
        solver=GridSearch(),
    )
    model = Model(
        regimes={"parent": parent, "done": done},
        ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
        edges={"parent": {"done": 0}},
        initial_nodes={0: "parent"},
        regime_id_class=RegimeId,
    )
    solution = model.solve(
        params={
            "parent": {
                "koopmans_aggregator": {"discount_factor": 1.0},
                "jump": {"jump_at": 3.0},
                "kink": {"kink_at": 3.0},
            },
            "done": {},
        },
        log_level="off",
    )
    value = np.asarray(solution.values[0]["parent"])
    (axis,) = [i for i, size in enumerate(value.shape) if size == len(liquid)]
    return np.take(value, liquid.index(2), axis=axis)


@pytest.mark.parametrize("jump_read", ["bridged", "one_sided"])
@pytest.mark.parametrize("variant", ["interior", "sparse"])
def test_coincident_jump_and_kink_value_does_not_depend_on_declaration_order(
    *, variant: str, jump_read: Literal["bridged", "one_sided"]
) -> None:
    """The published V at liquid 2 is the same in every order, never above 2.

    A jump and a kink at liquid 3, declared in both function orders and both
    budget-signature orders. With the bridged continuation read, V is the feasible
    maximum 2 at c = 1. On the sparse grid the next Euler point above liquid 2 lies
    beyond the cut; it continues the budget below the cut and brackets the optimum.
    Extending the left cash case from the empty interval between the two cuts would
    publish values above 2.
    """
    rows = {
        (pool, signature): _tie_value_at_two(
            variant=variant, jump_read=jump_read, pool=pool, signature=signature
        )
        for pool in ("JK", "KJ")
        for signature in ("JK", "KJ")
    }
    reference = rows["JK", "JK"]
    tolerance = 64 * np.finfo(reference.dtype).eps
    for order, row in rows.items():
        assert row.tobytes() == reference.tobytes(), order
        assert np.all(row <= 2.0 + tolerance), order
        if jump_read == "bridged":
            np.testing.assert_allclose(row, 2.0, rtol=0.0, atol=tolerance)
