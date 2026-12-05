"""Certified sign of an affine value difference.

The envelope's structural decisions — which branch wins, whether two links cross
inside a cell, whether a crossing sits exactly on a node — are settled by the
sign of the difference of two affine value lines. That sign must be exact with
respect to the represented float inputs: invariant to a common additive value
level, never masking a strict winner behind a magnitude-scaled tolerance, and
reporting `UNRESOLVED_STATUS` (fail loud) rather than guessing when the arithmetic
cannot certify it.
"""

from fractions import Fraction

import jax
import jax.numpy as jnp
import pytest

from _lcm.egm.upper_envelope._exact_affine.ffi import (
    UNRESOLVED_STATUS,
    certified_affine_compare,
)
from tests.conftest import EXACT_KERNEL_SKIP_REASON

pytestmark = pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)


def _exact_line_margin(
    *,
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    x: float,
) -> int:
    """Return the exact sign of `A(x) - B(x)` for the two extended affine lines.

    The inputs are read as the active precision represents them, which is the
    contract the certified predicate is held to.
    """

    def to_q(value: float) -> Fraction:
        return Fraction(_as_represented(value))

    def line(seg: tuple[float, float, float, float]) -> Fraction:
        x0, x1, v0, v1 = (to_q(value) for value in seg)
        return v0 + (to_q(x) - x0) * (v1 - v0) / (x1 - x0)

    margin = line(a) - line(b)
    return (margin > 0) - (margin < 0)


def _sign_at(
    *,
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    x: float,
) -> int:
    """Evaluate the production primitive on one scalar configuration."""
    a_x0, a_x1, a_v0, a_v1 = a
    b_x0, b_x1, b_v0, b_v1 = b
    return int(
        certified_affine_compare(
            a_x0=jnp.asarray(a_x0),
            a_x1=jnp.asarray(a_x1),
            a_v0=jnp.asarray(a_v0),
            a_v1=jnp.asarray(a_v1),
            b_x0=jnp.asarray(b_x0),
            b_x1=jnp.asarray(b_x1),
            b_v0=jnp.asarray(b_v0),
            b_v1=jnp.asarray(b_v1),
            x_query=jnp.asarray(x),
        )
    )


F3_A = (9.0, 10.0, 4.875, 5.0)
F3_B = (9.5, 10.5, 4.75, 5.25)


def test_exact_node_aligned_crossing_is_a_certified_tie() -> None:
    """Two links meeting exactly at a node have margin sign 0 there."""
    assert _sign_at(a=F3_A, b=F3_B, x=10.0) == 0


@pytest.mark.parametrize(("x_query", "expected"), [(9.9, 1), (10.1, -1)])
def test_margin_sign_matches_the_exact_rational_sign_around_the_crossing(
    *, x_query: float, expected: int
) -> None:
    """The certified sign matches the exact rational sign on both sides."""
    assert _exact_line_margin(a=F3_A, b=F3_B, x=x_query) == expected
    assert _sign_at(a=F3_A, b=F3_B, x=x_query) == expected


def _as_represented(x: float) -> float:
    """Return `x` as it is actually represented at the active precision."""
    return float(jnp.asarray(x))


def _few_ulp_gap_at_a_large_level() -> tuple[float, float]:
    """Return a large value level and a gap of a few ULPs representable there.

    The witness has to be built from the active precision: at `1e12` a float32
    has an ULP of 65536, so a `0.001` gap would not survive rounding and the two
    lines would collapse into one.
    """
    level = 1.0e12 if jnp.zeros(()).dtype == jnp.float64 else 1.0e5
    return level, 2.0 * float(jnp.spacing(jnp.asarray(level)))


def test_strict_dominance_survives_a_large_common_value_level() -> None:
    """A few-ULP gap at a large value level is a strict winner, not a tie."""
    level, gap = _few_ulp_gap_at_a_large_level()
    a = (0.0, 1.0, level, level + gap)
    b = (0.0, 1.0, level + 2.0 * gap, level + 3.0 * gap)
    # The gap must survive rounding, or the witness is vacuous.
    assert _as_represented(a[2]) != _as_represented(b[2])
    assert _exact_line_margin(a=a, b=b, x=0.5) == -1
    assert _sign_at(a=a, b=b, x=0.5) == -1


def test_margin_sign_is_invariant_to_a_common_additive_shift() -> None:
    """Adding a common constant to every value cannot change the sign."""
    shift, gap = _few_ulp_gap_at_a_large_level()
    a = (0.0, 1.0, 0.0, gap)
    b = (0.0, 1.0, 2.0 * gap, 3.0 * gap)
    shifted_a = (a[0], a[1], a[2] + shift, a[3] + shift)
    shifted_b = (b[0], b[1], b[2] + shift, b[3] + shift)
    assert _as_represented(shifted_a[2]) != _as_represented(shifted_b[2])
    assert _sign_at(a=a, b=b, x=0.5) == _sign_at(a=shifted_a, b=shifted_b, x=0.5) == -1


def test_links_that_round_to_the_same_representation_are_a_certified_tie() -> None:
    """When rounding collapses two lines into one, the tie is exact, not a guess."""
    level = 1.0e12 if jnp.zeros(()).dtype == jnp.float64 else 1.0e5
    below_one_ulp = 0.1 * float(jnp.spacing(jnp.asarray(level)))
    a = (0.0, 1.0, level, level)
    b = (0.0, 1.0, level + below_one_ulp, level + below_one_ulp)
    assert _as_represented(a[2]) == _as_represented(b[2])
    assert _sign_at(a=a, b=b, x=0.5) == 0


def test_identical_links_are_a_certified_tie() -> None:
    """A link compared with itself has an exactly zero margin."""
    assert _sign_at(a=F3_A, b=F3_A, x=9.5) == 0


def test_non_finite_input_is_unresolved_rather_than_a_silent_sign() -> None:
    """A dead (NaN) endpoint cannot certify a sign."""
    dead = (9.0, 10.0, float("nan"), 5.0)
    assert _sign_at(a=dead, b=F3_B, x=9.75) == UNRESOLVED_STATUS


def _flushed_distance_witness() -> tuple[
    tuple[float, float, float, float], tuple[float, float, float, float], float
]:
    """Return two strictly ordered links whose margin rests on a flushed distance.

    `A` runs from the bottom of the range to its top binade. Measured on its own
    scale, the query sits so close to its lower endpoint that the distance
    between them flushes, so the link is read as though the query were on the
    endpoint. Reading it against a top-binade value multiplies that discarded
    amount up to the size of the margin separating the two links, which leaves
    the arithmetic's own estimate of the margin pointing the wrong way.

    The exponents come from the active format, so the same geometry is posed at
    either precision rather than one precision's literals being reused at the
    other.
    """
    dtype = jnp.zeros(()).dtype
    top = int(jnp.finfo(dtype).maxexp) - 1
    a = (
        1.0,
        float(jnp.ldexp(jnp.asarray(1.0), top - 7)),
        1.0,
        float(jnp.ldexp(jnp.asarray(1.0), top)),
    )
    b = (0.0, 2.0, float(jnp.finfo(dtype).smallest_normal), 2.0)
    query = float(jnp.nextafter(jnp.asarray(1.0), jnp.asarray(jnp.inf)))
    return a, b, query


def test_a_distance_in_the_subnormal_band_yields_the_exact_sign() -> None:
    """A margin resting on a subnormal distance is decided, not refused.

    The distance between the two abscissae is below the smallest normal, so any
    backend that flushes destroys it before a floating subtraction can read it.
    The verdict does not go through one: the operands are decoded from their
    stored bits and compared in integers, so the same geometry has one answer on
    every backend, and it is the exact one.
    """
    a, b, query = _flushed_distance_witness()
    # The lines are strictly ordered, so a tie or an abstention would both be
    # wrong — this is a decidable contest, not a near one.
    assert _exact_line_margin(a=a, b=b, x=query) == 1
    assert _sign_at(a=a, b=b, x=query) == _exact_line_margin(a=a, b=b, x=query)


def _flushed_endpoint_product_witness() -> tuple[
    tuple[float, float, float, float], tuple[float, float, float, float], float
]:
    """Return two ordinary strictly ordered links whose whole margin is one product.

    `A` is the line `V = x` and `B` runs from the smallest normal at the origin to
    the same height as `A` at `x = 2`, so the two differ everywhere below that
    node by a fraction of the smallest normal and `A` is the lower of the pair.
    That difference reaches the determinant through a single product of one of
    `B`'s distances with its lower endpoint value, and any distance below one
    carries the product beneath the smallest normal.

    Neither link is extreme: both widths are 2, every abscissa and every value is
    an ordinary normal number, and the query sits inside both. Only the endpoint
    value is at the bottom of the range, so nothing here is unreadable on its own
    and the certificate is entitled to an answer.
    """
    dtype = jnp.zeros(()).dtype
    a = (1.0, 2.0, 1.0, 2.0)
    b = (0.0, 2.0, float(jnp.finfo(dtype).smallest_normal), 2.0)
    query = float(jnp.nextafter(jnp.asarray(1.0), jnp.asarray(jnp.inf)))
    return a, b, query


def test_a_margin_carried_by_a_flushed_product_is_not_certified_as_a_tie() -> None:
    """Strictly ordered links whose separating product underflows are refused."""
    a, b, query = _flushed_endpoint_product_witness()
    # `A` is strictly below `B` at the query, so a tie is not one of the honest
    # answers — the certificate either reproduces the sign or declines to.
    assert _exact_line_margin(a=a, b=b, x=query) == -1
    assert _sign_at(a=a, b=b, x=query) in (-1, UNRESOLVED_STATUS)


def _crossing_links_read_beside_their_crossing() -> tuple[
    tuple[float, float, float, float], tuple[float, float, float, float], float
]:
    """Return two links that cross inside their span, queried beside the crossing.

    Both lines pass through the origin, which is interior to their common span,
    and the query sits just above it. Each link's two endpoint contributions
    then cancel to nearly nothing, so the two products the determinant
    subtracts are ordinary numbers separated by less than the smallest normal.

    This is the ordinary shape of an upper envelope, not a constructed corner:
    two segments crossing, read near where they cross, is a kink.
    """
    dtype = jnp.zeros(()).dtype
    a = (-1.0, 1.0, -1.0, 1.0)
    b = (-1.0, 1.0, -1.5, 1.5)
    query = float(jnp.ldexp(jnp.asarray(1.0), int(jnp.finfo(dtype).minexp) + 3))
    return a, b, query


def test_links_whose_products_differ_below_resolution_are_not_certified_equal() -> None:
    """A determinant lost to underflow is refused rather than read as a tie.

    Where the two products the determinant subtracts are distinct but separated
    by less than the smallest normal, the difference is destroyed and arrives as
    an exact zero carrying an exact-zero bound — the certificate for an exact
    tie. Strictly ordered links must not be given it.
    """
    a, b, query = _crossing_links_read_beside_their_crossing()
    assert _exact_line_margin(a=a, b=b, x=query) == -1
    assert _sign_at(a=a, b=b, x=query) in (-1, UNRESOLVED_STATUS)


def test_certified_sign_matches_the_rational_oracle_on_randomized_links() -> None:
    """Whenever the primitive certifies a sign it equals the exact rational sign."""
    key = jax.random.key(20260727)
    keys = jax.random.split(key, 400)
    unresolved = 0
    for k in keys:
        raw = jax.random.uniform(k, (5,), minval=-5.0, maxval=5.0)
        a_x0 = float(raw[0])
        a_x1 = a_x0 + float(jnp.abs(raw[1])) + 0.25
        b_x0 = float(raw[2])
        b_x1 = b_x0 + float(jnp.abs(raw[3])) + 0.25
        a = (a_x0, a_x1, float(raw[4]), float(raw[4]) + 0.5)
        b = (b_x0, b_x1, float(raw[0]), float(raw[2]) - 0.25)
        x_query = float(raw[3])
        got = _sign_at(a=a, b=b, x=x_query)
        if got == UNRESOLVED_STATUS:
            unresolved += 1
            continue
        assert got == _exact_line_margin(a=a, b=b, x=x_query)
    assert unresolved == 0


def test_certified_sign_is_jit_and_vmap_compatible() -> None:
    """The primitive runs under jit and vmap with static shapes."""
    a_x0 = jnp.array([9.0, 0.0])
    a_x1 = jnp.array([10.0, 1.0])
    a_v0 = jnp.array([4.875, 0.0])
    a_v1 = jnp.array([5.0, 1.0])
    b_x0 = jnp.array([9.5, 0.0])
    b_x1 = jnp.array([10.5, 1.0])
    b_v0 = jnp.array([4.75, 1.0])
    b_v1 = jnp.array([5.25, 0.0])
    x_query = jnp.array([10.0, 0.25])

    batched = jax.jit(
        jax.vmap(
            lambda *args: certified_affine_compare(
                a_x0=args[0],
                a_x1=args[1],
                a_v0=args[2],
                a_v1=args[3],
                b_x0=args[4],
                b_x1=args[5],
                b_v0=args[6],
                b_v1=args[7],
                x_query=args[8],
            )
        )
    )
    got = batched(a_x0, a_x1, a_v0, a_v1, b_x0, b_x1, b_v0, b_v1, x_query)
    # Second cell: A(x)=x, B(x)=1-x, so A-B<0 at x=0.25.
    assert got.tolist() == [0, -1]
