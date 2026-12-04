"""The padded-row value read differentiates as the interpolant it declares.

`interp_on_padded_grid` / `interp_on_prepared_grid` publish an edge-clamped,
Fritsch-Carlson-limited piecewise interpolant with a right-side bracket
convention. `jax.grad` with respect to the query must return the analytic
derivative of exactly that interpolant — in particular at exact grid nodes,
where plain branch-program autodiff (clip boundaries, zero-weight guards)
returns a value that is neither one-sided slope. Asset-row mode consumes this
derivative in its Euler marginal, and deterministic grid alignments (binding
savings floors, identity or affine resource laws, shared grids) place queries
exactly on carry nodes, so the node case is reachable, not measure-zero.

The published derivative contract, everywhere:

- strictly below the first node: the first bracket's secant (the read
  extends it linearly there, so a below-support query is priced on the edge
  slope); strictly above the last valid node: `0` (the read clamps),
- inside a bracket: the limited-Hermite (or linear-secant) derivative,
- exactly on an interior node: the *right* piece's derivative (the bracket
  search is right-continuous),
- exactly on the *last* valid node: the node's own limited slope — the
  economics a parent Euler inversion consumes at a reachable top-node
  alignment (zero there would feed `u'(c) = 0` into the inversion). This is
  the one deliberate divergence from the right germ, whose clamp semantics
  (`0` at and above the node) apply to tie *selection* only,
- singleton row: `0` (constant clamp); empty row: NaN (the value carries the
  poison; the derivative is non-authoritative).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.egm.carry import EGMCarry
from _lcm.egm.continuation import _aggregate_child_choices
from _lcm.egm.interp import interp_on_padded_grid, prepare_padded_grid
from _lcm.solution.feasibility import BoundedResult
from lcm.typing import Float1D, FloatND
from tests.solution._outer_envelope_reference import (
    interp_right_germ_on_padded_grid,
    outer_envelope_at_query,
)


def test_exact_node_continuation_gradient_matches_carry_marginal() -> None:
    """Asset-row AD recovers the declared Hermite node slope exactly.

    A smooth, concave carry row (`V = log`, exact node slopes `1/x`): both
    adjacent Hermite pieces use the node slope `1/2` at `x = 2`, so the
    represented value function is differentiable there and the continuation
    derivative consumed by asset-row mode must be exactly `1/2`.
    """
    xp = jnp.array([1.0, 2.0, 3.0])
    value = jnp.log(xp)
    marginal = 1.0 / xp
    carry = EGMCarry(
        endog_grid=xp[None, :],
        value=value[None, :],
        marginal_utility=marginal[None, :],
        taste_shock_scale=jnp.asarray(0.0),
    )
    search_grid, valid_length = jax.vmap(prepare_padded_grid)(carry.endog_grid)

    def continuation(query: FloatND) -> FloatND:
        result = _aggregate_child_choices(
            carry=carry,
            prepared_search_grid=search_grid,
            prepared_valid_length=valid_length,
            has_taste_shocks=False,
            child_index=(),
            child_passive_values=(),
            child_passive_grids=(),
            row_queries=query[None],
            row_gradients=jnp.asarray([1.0]),
            n_outer_candidates=0,
        )
        assert not isinstance(result, BoundedResult)
        continuation_value, _ = result
        return continuation_value

    query = jnp.asarray(2.0)

    np.testing.assert_allclose(float(continuation(query)), float(jnp.log(2.0)))
    np.testing.assert_allclose(
        float(jax.grad(continuation)(query)), 0.5, rtol=1e-7, atol=1e-7
    )


def test_query_gradient_follows_the_two_object_contract_on_a_node_grid() -> None:
    """`jax.grad` equals the germ's first derivative except at the last node.

    On exact-`x²` data the read reproduces the polynomial, so the derivative
    is `2q` off nodes and the right piece's slope at interior nodes — equal
    to the germ everywhere except at the boundaries: below the first node
    the published derivative is the first bracket's secant (the read extends
    it) and at the exact last valid node it is the node's own limited slope,
    while the germ (the tie selector) is zero at both.
    """
    xp = jnp.array([1.0, 2.0, 3.0, jnp.nan])
    fp = jnp.array([1.0, 4.0, 9.0, jnp.nan])
    slopes = jnp.array([2.0, 4.0, 6.0, jnp.nan])
    queries = [0.5, 1.0, 1.5, 2.0, 2.75, 3.0, 4.0]

    def read(query: FloatND) -> FloatND:
        return interp_on_padded_grid(x_query=query, xp=xp, fp=fp, fp_slopes=slopes)

    got = [float(jax.grad(read)(jnp.asarray(q))) for q in queries]

    np.testing.assert_allclose(got, [3.0, 2.0, 3.0, 4.0, 5.5, 6.0, 0.0], atol=1e-12)
    _, germ_first, _, _ = interp_right_germ_on_padded_grid(
        x_query=jnp.asarray(queries), xp=xp, fp=fp, fp_slopes=slopes
    )
    np.testing.assert_allclose(
        np.asarray(germ_first), [0.0, 2.0, 3.0, 4.0, 5.5, 0.0, 0.0], atol=1e-12
    )


def test_query_gradient_at_a_duplicated_abscissa_uses_the_right_piece() -> None:
    """At a duplicated kink abscissa the query derivative is the right piece's.

    The value read at the duplicate publishes the right duplicate's value, so
    its derivative is the right bracket's limited slope — matching the germ,
    never a blend across the kink.
    """
    xp = jnp.array([0.0, 1.0, 1.0, 2.0])
    fp = jnp.array([0.0, 1.0, 1.0, 3.0])
    slopes = jnp.array([1.0, 1.0, 2.0, 2.0])

    def read(query: FloatND) -> FloatND:
        return interp_on_padded_grid(x_query=query, xp=xp, fp=fp, fp_slopes=slopes)

    derivative = float(jax.grad(read)(jnp.asarray(1.0)))

    np.testing.assert_allclose(derivative, 2.0, atol=1e-12)


def test_linear_read_query_gradient_is_the_bracket_secant() -> None:
    """Without slopes the query derivative is the located bracket's secant.

    Off nodes that is the surrounding secant; below the first node it is the
    first bracket's secant (the read extends it); exactly on an interior node
    it is the right bracket's secant; exactly on the last node it is the last
    bracket's secant; strictly above the valid range it is zero.
    """
    xp = jnp.array([1.0, 2.0, 4.0, jnp.nan])
    fp = jnp.array([0.0, 3.0, 5.0, jnp.nan])

    def read(query: FloatND) -> FloatND:
        return interp_on_padded_grid(x_query=query, xp=xp, fp=fp)

    got = [
        float(jax.grad(read)(jnp.asarray(q))) for q in (0.5, 1.5, 2.0, 3.0, 4.0, 5.0)
    ]

    np.testing.assert_allclose(got, [3.0, 3.0, 1.0, 1.0, 1.0, 0.0], atol=1e-12)


def test_below_support_read_extends_the_first_bracket_secant() -> None:
    """Below the first node the read and its `jax.grad` follow the secant.

    The first node's own slope (1) differs from the first bracket's secant
    (10), pinning that the extension is priced on the secant of the value
    read's linear continuation — the value at `q = 0` is `0 + (0 - 1)·10`,
    and the query gradient is the secant, not the node slope and not zero.
    """
    xp = jnp.array([1.0, 2.0, 3.0])
    fp = jnp.array([0.0, 10.0, 20.0])
    slopes = jnp.array([1.0, 10.0, 10.0])

    def read(query: FloatND) -> FloatND:
        return interp_on_padded_grid(x_query=query, xp=xp, fp=fp, fp_slopes=slopes)

    query = jnp.asarray(0.0)

    np.testing.assert_allclose(float(read(query)), -10.0, atol=1e-12)
    np.testing.assert_allclose(float(jax.grad(read)(query)), 10.0, atol=1e-12)


def test_empty_row_query_gradient_is_nan() -> None:
    """An all-NaN (poisoned) row's query derivative is NaN, not a finite zero.

    The read is NaN on a poisoned row; the derivative is non-authoritative and
    must carry the poison rather than offer a finite value that downstream
    consumers could mistake for economics.
    """
    poisoned = jnp.array([jnp.nan, jnp.nan, jnp.nan])

    def read(query: FloatND) -> FloatND:
        return interp_on_padded_grid(
            x_query=query, xp=poisoned, fp=poisoned, fp_slopes=poisoned
        )

    derivative = jax.grad(read)(jnp.asarray(1.0))

    assert bool(jnp.isnan(derivative))


@pytest.mark.parametrize("use_hermite", [False, True])
def test_empty_row_query_derivatives_stay_nan_to_second_order(
    *,
    use_hermite: bool,
) -> None:
    """A poisoned row's query derivative stays NaN under a further derivative.

    An empty (all-NaN) row's read is NaN; the poison must survive every AD
    order, so both the first and second query derivatives are NaN rather than
    the second collapsing to a finite zero (a query-constant literal would).
    Covers the linear and Hermite reads alike.
    """
    poisoned = jnp.array([jnp.nan, jnp.nan, jnp.nan])

    def read(query: FloatND) -> FloatND:
        return interp_on_padded_grid(
            x_query=query,
            xp=poisoned,
            fp=poisoned,
            fp_slopes=poisoned if use_hermite else None,
        )

    first = jax.grad(read)(jnp.asarray(1.0))
    second = jax.grad(jax.grad(read))(jnp.asarray(1.0))

    assert bool(jnp.isnan(first))
    assert bool(jnp.isnan(second))


def test_value_tangents_survive_the_query_derivative_contract() -> None:
    """Gradients with respect to the node values stay the interpolation weights.

    The analytic query-derivative rule must not disturb the other channels: at
    an interior query the derivative of the read with respect to each node
    value is that node's (Hermite) weight, summing to one on a linear row.
    """
    xp = jnp.array([1.0, 2.0, 4.0])
    slopes = jnp.array([1.0, 1.0, 1.0])

    def read(fp: Float1D) -> FloatND:
        return interp_on_padded_grid(
            x_query=jnp.asarray(1.5), xp=xp, fp=fp, fp_slopes=slopes
        )

    weights = jax.grad(read)(jnp.array([1.0, 2.0, 4.0]))

    assert bool(jnp.isfinite(weights).all())
    np.testing.assert_allclose(float(jnp.sum(weights[:2])), 1.0, rtol=1e-12)
    np.testing.assert_allclose(float(weights[2]), 0.0, atol=1e-12)


def test_terminal_tie_between_right_identical_candidates_is_owned_by_the_left_owner() -> (  # noqa: E501
    None
):
    """A tie exactly at a shared terminal abscissa belongs to the left owner.

    Two candidates ending at the same abscissa with equal terminal values are
    right-identical there (both clamp: right-finite, all right-germ
    derivatives zero), so ownership falls to the branch that carries the
    envelope on the left neighborhood — here the flatter candidate whose
    published marginal (1.0) lies inside the envelope's generalized gradient
    at the boundary. The steeper candidate's 2.0 does not, in either
    candidate order.
    """
    candidate_endog = jnp.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    candidate_value = jnp.array([[0.0, 1.0, 2.0], [-2.0, 0.0, 2.0]])
    candidate_marginal = jnp.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])

    value, marginal = outer_envelope_at_query(
        candidate_endog=candidate_endog,
        candidate_value=candidate_value,
        candidate_marginal=candidate_marginal,
        x_query=jnp.array([2.0]),
    )

    np.testing.assert_allclose(float(value[0]), 2.0, atol=1e-12)
    np.testing.assert_allclose(float(marginal[0]), 1.0, atol=1e-12)


def test_terminal_tie_between_locally_identical_candidates_falls_back_to_index() -> (
    None
):
    """Candidates identical in value on both sides of a terminal tie tie by index.

    Both candidates share the value row, and both raw marginal rows exceed
    three times every bracket secant, so the Fritsch-Carlson limiter caps both
    value reads to the *same* cubic — germs on both sides agree to third
    order, no local information separates the branches, and the deterministic
    fallback applies: the lowest index wins and its marginal row is published.
    """
    candidate_endog = jnp.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    candidate_value = jnp.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    candidate_marginal = jnp.array([[100.0, 100.0, 100.0], [50.0, 50.0, 50.0]])

    value, marginal = outer_envelope_at_query(
        candidate_endog=candidate_endog,
        candidate_value=candidate_value,
        candidate_marginal=candidate_marginal,
        x_query=jnp.array([2.0]),
    )

    np.testing.assert_allclose(float(value[0]), 2.0, atol=1e-12)
    np.testing.assert_allclose(float(marginal[0]), 100.0, atol=1e-12)


def test_singleton_query_gradient_stays_zero_under_the_analytic_rule() -> None:
    """A singleton row keeps its zero query derivative under the analytic rule."""
    xp = jnp.array([1.0, jnp.nan, jnp.nan])
    fp = jnp.array([5.0, jnp.nan, jnp.nan])
    slopes = jnp.array([2.0, jnp.nan, jnp.nan])

    def read(query: FloatND) -> FloatND:
        return interp_on_padded_grid(x_query=query, xp=xp, fp=fp, fp_slopes=slopes)

    derivative = float(jax.grad(read)(jnp.asarray(1.0)))

    np.testing.assert_allclose(derivative, 0.0, atol=1e-12)


def test_singleton_read_is_smooth_to_second_order_in_the_query() -> None:
    """A singleton row's constant clamp is constant under second-order AD too.

    The read is a constant in the query on a one-node row, so both the first
    and the second query derivatives are exactly zero — never NaN from the
    padded bracket the derivative rule does not use.
    """
    xp = jnp.array([1.0, jnp.nan, jnp.nan])
    fp = jnp.array([5.0, jnp.nan, jnp.nan])
    slopes = jnp.array([2.0, jnp.nan, jnp.nan])

    def read(query: FloatND) -> FloatND:
        return interp_on_padded_grid(x_query=query, xp=xp, fp=fp, fp_slopes=slopes)

    query = jnp.asarray(1.0)

    np.testing.assert_allclose(float(read(query)), 5.0, atol=1e-12)
    np.testing.assert_allclose(float(jax.grad(read)(query)), 0.0, atol=1e-12)
    np.testing.assert_allclose(float(jax.grad(jax.grad(read))(query)), 0.0, atol=1e-12)


def test_singleton_query_gradient_has_finite_mixed_derivatives() -> None:
    """Mixed derivatives of a singleton's query gradient stay finite zeros.

    The query gradient of a one-node row is identically zero, so its
    derivatives with respect to the node's value, slope, and abscissa are
    exactly zero as well — the padded bracket must not leak NaN into them.
    """

    # keyword-only-exempt: library-callback=jax.grad
    def query_gradient(fp0: FloatND, slope0: FloatND, x0: FloatND) -> FloatND:
        row_xp = jnp.array([1.0, jnp.nan, jnp.nan]).at[0].set(x0)
        row_fp = jnp.array([5.0, jnp.nan, jnp.nan]).at[0].set(fp0)
        row_slopes = jnp.array([2.0, jnp.nan, jnp.nan]).at[0].set(slope0)

        def read(query: FloatND) -> FloatND:
            return interp_on_padded_grid(
                x_query=query, xp=row_xp, fp=row_fp, fp_slopes=row_slopes
            )

        return jax.grad(read)(jnp.asarray(1.0))

    mixed = jax.grad(query_gradient, argnums=(0, 1, 2))(
        jnp.asarray(5.0), jnp.asarray(2.0), jnp.asarray(1.0)
    )

    np.testing.assert_allclose(
        [float(component) for component in mixed], [0.0, 0.0, 0.0], atol=1e-12
    )


def test_singleton_linear_read_is_smooth_to_second_order_in_the_query() -> None:
    """The linear singleton clamp is also second-order AD-safe."""
    xp = jnp.array([1.0, jnp.nan, jnp.nan])
    fp = jnp.array([5.0, jnp.nan, jnp.nan])

    def read(query: FloatND) -> FloatND:
        return interp_on_padded_grid(x_query=query, xp=xp, fp=fp)

    np.testing.assert_allclose(
        float(jax.grad(jax.grad(read))(jnp.asarray(1.0))), 0.0, atol=1e-12
    )


def test_singleton_linear_read_has_finite_mixed_derivatives() -> None:
    """A linear singleton's query gradient has zero (finite) mixed derivatives.

    The query gradient of a one-node linear row is identically zero, so its
    derivatives with respect to the node's value and abscissa are exactly zero
    too — the padded bracket must not leak NaN into the mixed query-abscissa
    second derivative that asset-row mode takes (the Hermite twin already
    guards this; the linear read must too).
    """

    # keyword-only-exempt: library-callback=jax.grad
    def query_gradient(fp0: FloatND, x0: FloatND) -> FloatND:
        row_xp = jnp.array([1.0, jnp.nan, jnp.nan]).at[0].set(x0)
        row_fp = jnp.array([5.0, jnp.nan, jnp.nan]).at[0].set(fp0)

        def read(query: FloatND) -> FloatND:
            return interp_on_padded_grid(x_query=query, xp=row_xp, fp=row_fp)

        return jax.grad(read)(jnp.asarray(1.0))

    mixed = jax.grad(query_gradient, argnums=(0, 1))(jnp.asarray(5.0), jnp.asarray(1.0))

    np.testing.assert_allclose(
        [float(component) for component in mixed], [0.0, 0.0], atol=1e-12
    )


@pytest.mark.parametrize(
    ("fp_slopes", "xp"),
    [
        (jnp.array([1.0, 2.0, 3.0]), jnp.array([0.0, 1.0, 2.0])),
        (None, jnp.array([0.0, 1.0, 2.0])),
        (jnp.array([2.0, jnp.nan, jnp.nan]), jnp.array([0.0, jnp.nan, jnp.nan])),
        (None, jnp.array([0.0, jnp.nan, jnp.nan])),
    ],
    ids=["hermite", "linear", "hermite-singleton", "linear-singleton"],
)
def test_nan_query_gradient_is_nan_on_every_row_shape(
    *, fp_slopes: Float1D | None, xp: Float1D
) -> None:
    """`jax.grad` at a NaN query is NaN — fail-loud, matching the value read.

    A NaN query marks an upstream failure; the value read re-pins it to NaN on
    every row shape. The analytic query tangent must carry the same poison —
    linear and Hermite reads, regular and singleton rows alike — instead of
    the located bracket's finite secant or the degenerate-row constant.
    """
    fp = jnp.where(jnp.isnan(xp), jnp.nan, jnp.array([0.0, 1.0, 4.0]))

    def read(query: FloatND) -> FloatND:
        return interp_on_padded_grid(x_query=query, xp=xp, fp=fp, fp_slopes=fp_slopes)

    assert bool(jnp.isnan(jax.grad(read)(jnp.asarray(jnp.nan))))
