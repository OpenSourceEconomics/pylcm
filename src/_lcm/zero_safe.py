"""Weighted arithmetic that treats an exactly-zero weight as a null event.

`-inf` is the ordinary value of a state at which every action is infeasible,
and an exactly-zero weight is equally ordinary — a `StochasticTransition` row with
a zero entry, a binned process with an empty tail bin, a regime that cannot be
reached from here. Where the two meet, floating-point arithmetic computes
`0.0 * -inf = nan` rather than `0.0`, and that NaN then destroys every
well-specified node beside it. Probability says the opposite: an event that
cannot occur contributes nothing to an expectation, whatever value it carries.

What this module guarantees, and what it deliberately does not:

- an exactly-zero weight annihilates any value, finite or not;
- a *positive* weight on `+-inf` keeps that infinity — it is the answer;
- a NaN weight stays poison, because it is not a probability;
- a negative weight stays visible rather than being absorbed into zero, so an
  invalid specification surfaces instead of being silently rescued;
- an event that can occur is discarded only where discarding it cannot change
  the answer, and is never enlarged. A weight too small for the dtype to use
  keeps its own magnitude against a finite value, where a backend that flushes
  it drops the node and the omission is the smallest available; it is raised to
  the smallest normal only against `+-inf`, where every strictly positive weight
  gives the same answer and dropping would not.

The residual is an approximation, declared rather than hidden: a node whose
probability the format cannot hold may contribute less than its true share, by
at most `tiny * |value|`. That is below every declared tolerance for any value
function a model can also add utility to, and it is the floor for arithmetic
that cannot multiply subnormals. The bound is two-sided: a weight arriving
already representable is never enlarged, but a product that vanished is
substituted by the smallest representable magnitude, which overstates a product
that underflowed below even that. What is guaranteed is the size of the
disagreement, not its direction.

That residual is **backend-visible**, and deliberately so. Leaving the weight
alone against a finite value means a backend that flushes subnormals drops the
node while one that represents them prices it, so the two disagree by `p *
|value|`. The bound is the same one above and is negligible for any ordinary
continuation, but it is not zero: at a value near the top of the dtype's range
the disagreement reaches order one. Buying agreement instead would mean
adopting the flushing backend's answer everywhere — discarding a contribution
the other hardware computed correctly — so the arithmetic is left to be as
right as each machine can make it. Tests must therefore assert the invariants
rather than any particular value, because which of the two answers appears is a
property of the executing backend:

- the weight is nonzero in its bits;
- it agrees with its node to within the smallest representable magnitude;
- it stays below the normal range;
- a published quantity compared against an exactly-computed reference carries
  one representable step at the active precision. An exact inequality on a
  reported value asserts the rounding direction, which is not contractual — a
  backend that prices the node returns the nearest representable value to the
  exact answer, and that lies above it half the time.

Total-mass conventions are not settled here. They differ by call site — a
target represented with no mass contributes `0`, while a whole continuation
lottery with no mass anywhere is malformed and aggregates to NaN — so each
caller states its own denominator.

Every argument is keyword-only, as everywhere else in the package. These read
as arithmetic and arithmetic invites positional operands, but the operands are
not interchangeable and one of them carries a claim about what the caller has
already established, so the call site says which is which.
"""

import functools
import operator
from typing import Literal

import jax.numpy as jnp

from _lcm.probability import (
    _significand_in_unit_range,
    _unbiased_exponent,
    balanced_product,
    is_below_smallest_normal,
    is_live,
    is_negative,
    is_represented_zero,
    scaled_by_power_of_two,
    scaled_down_by_power_of_two,
    scaled_exact_product,
    weighted_exact_product,
    without_derivative,
)
from lcm.typing import BoolND, FloatND, IntND

# How expectations and the probabilities in them are computed; the public option
# `ExecutionConfig.arithmetic` describes both.
type Arithmetic = Literal["fast", "exact"]


def factored_weighted_term(*, factors: FloatND, values: FloatND) -> FloatND:
    """Form each literal weighted term before rounding its probability product.

    Leading-axis factors retain their represented support. Including the finite
    value in the exponent arithmetic lets a large value rescue a contribution
    whose probability alone is below the format. No mass normalization occurs.
    Past the factor axis the factors broadcast against the values, and their
    product is formed once per entry they hold.

    Differentiating through the term raises `UnsupportedDifferentiationError`;
    an economic marginal is weighted as its own explicit value channel.
    """
    return _factored_no_derivative(factors, values)


# keyword-only-exempt: library-callback=jax.custom_jvp
def _factored_primal(factors: FloatND, values: FloatND) -> FloatND:
    support = jnp.all(~is_represented_zero(factors), axis=0)
    safe_values = jnp.where(support | jnp.isfinite(values), values, 0.0)
    product = weighted_exact_product(factors=factors, values=safe_values)
    negative = jnp.sum(is_negative(factors), axis=0) % 2 == 1
    nonfinite = jnp.where(negative, -values, values)
    nonfinite = jnp.where(jnp.any(jnp.isnan(factors), axis=0), jnp.nan, nonfinite)
    return jnp.where(support & ~jnp.isfinite(values), nonfinite, product)


_factored_no_derivative = without_derivative(_factored_primal)


def scaled_joint_weight(factors: FloatND) -> tuple[FloatND, IntND]:
    """Return a node's joint probability with its scale carried alongside it.

    The node's probability is `weights * 2**-shift`. A joint product that lands
    below the dtype's normal range cannot be carried as a plain float on this
    backend — it is representable, but only as a subnormal, and a subnormal
    that exists only as an intermediate reads back as zero once it is consumed
    inside a fused region. Keeping the scale separate leaves every returned
    number normal, so the event stays distinguishable from one that cannot
    occur no matter what the consumer does with it.

    One shift covers the whole array, so the weights keep their sizes relative
    to each other and a consumer that normalizes by their own total can ignore
    it entirely. A consumer that concatenates weights from several calls has to
    bring them onto a common scale first, which is what the shift is for.

    The shift is whatever the smallest product in the array needs, so nothing
    that can occur is left below the format and no substitute magnitude stands in
    for it. A node that can occur therefore keeps its exact probability, not an
    approximation of it.

    Args:
        factors: The factors stacked along the leading axis, one entry per
            stochastic axis of the node. Trailing axes broadcast.

    Returns:
        Tuple of the scaled product and the base-two scale it carries.

    """
    return scaled_exact_product(jnp.asarray(factors))


def joint_weight(
    *, factors: FloatND, arithmetic: Arithmetic
) -> tuple[FloatND, IntND | None]:
    """Return a node's joint probability in the form the arithmetic reduces.

    The second entry tells every reduction which form it holds:

    - an array of base-two scales (`"exact"`), see `scaled_joint_weight`;
    - `None` (`"fast"`): the weights are plain probabilities. A product of
      positive factors below the normal range is returned as the smallest normal
      number, so the node still counts as one that can occur. A finite value there
      is weighted with that number, which matters only near the dtype's limits.

    Args:
        factors: The factors stacked along the leading axis, one entry per
            stochastic axis of the node. Trailing axes broadcast.
        arithmetic: The model's arithmetic.

    Returns:
        Tuple of the weights and their scales, or `None` for plain weights.

    """
    factors = jnp.asarray(factors)
    if arithmetic == "exact":
        return scaled_joint_weight(factors)
    product = jnp.prod(factors, axis=0)
    can_occur = jnp.all(~is_represented_zero(factors), axis=0)
    tiny = jnp.finfo(factors.dtype).tiny
    return (
        jnp.where(
            can_occur & (jnp.abs(product) < tiny),
            jnp.copysign(tiny, product),
            product,
        ),
        None,
    )


def zero_safe_weighted_term(
    *, weight: FloatND, value: FloatND, subnormal_is_accounted_for: bool
) -> FloatND:
    """Return `weight * value`, exactly `0.0` wherever `weight` is zero.

    The mask sits on the *value*, an operand of the multiplication, rather than
    on the product. Both spellings neutralize a zero-weight infinity, but only
    this one leaves the multiplication as a bare operation feeding whatever
    reduction consumes it, which XLA can contract into a fused multiply-add. A
    `select` placed after the multiplication forces the product to round on its
    own before the sum rounds again, which moves an ordinary all-positive
    weighted average by several units in the last place — enough to reverse a
    discrete choice that was not close to tied.

    A weight the format cannot use — a nonzero subnormal — is treated according
    to the value it meets, because that is what decides whether its magnitude
    matters:

    - against a **finite** value the weight is left exactly as it is. A backend
      that flushes it then drops the node, and the omission is `p * |value|`,
      the smallest error available to anything that cannot do subnormal
      arithmetic. Enlarging the weight here would be strictly worse: the
      subnormal range spans a factor of `2**23` in single precision and `2**52`
      in double, so promoting the smallest of them to `tiny` would hand a
      negligible event the mass of the largest one and invent a contribution;
    - against `+-inf` it is raised to the smallest normal magnitude, keeping its
      sign. Every strictly positive weight yields the same infinity there, so no
      magnitude is lost by the substitution, while dropping the node would
      replace an infinite answer with a finite one.

    A represented zero is the genuine null event and annihilates any value,
    finite or not. A NaN weight stays poison.

    The value is replaced only where a zero weight meets a value that is not
    finite, which is the only case the multiplication itself gets wrong. Against
    a finite value `0 * value` is already `0`, and leaving the operand in place
    keeps the derivative with respect to the weight — `d(w * v)/dw = v` — which
    masking unconditionally would flatten to zero at exactly the coordinates
    where a weight vanishes.

    The exponent is moved from the value onto the weight so that a weight
    below the normal range multiplies exactly rather than being flushed as an
    operand. That runs at every term, and two callers can say in advance that
    no weight of theirs needs it, because a weight below the range there cannot
    change what they return:

    - the nodes of one target arrive on a common base-two scale, and one still
      below the range after it is one that scale's own cap has declared
      understated; moving its exponent would price a node the contract says is
      not priced;
    - an interpolation corner weight below the range means the coordinate lies
      within a subnormal of a node, so the corner beside it carries weight one
      and the whole read.

    Both pass `subnormal_is_accounted_for=True`. Every other caller passes
    `False` — a regime transition probability arrives at whatever size the
    model chose, and nothing upstream has accounted for a small one. There is
    no default: which of the two a call site is cannot be guessed from the
    operands, so it is stated.

    Args:
        weight: Probability, quadrature, or interpolation weight.
        value: The value being weighted, possibly `+-inf` at a zero-weight node.
        subnormal_is_accounted_for: Whether the caller has already established
            that a weight below the normal range cannot change its result.

    Returns:
        The elementwise product, broadcast as `weight * value` would be.

    """
    weight_arr = jnp.asarray(weight)
    value_arr = jnp.asarray(value)

    weight_is_null = is_represented_zero(weight_arr)
    weight_is_unusable = ~weight_is_null & is_below_smallest_normal(weight_arr)
    smallest_normal = jnp.asarray(
        jnp.finfo(weight_arr.dtype).tiny, dtype=weight_arr.dtype
    )
    effective_weight = jnp.where(
        weight_is_unusable & jnp.isinf(value_arr),
        jnp.copysign(smallest_normal, weight_arr),
        weight_arr,
    )
    safe_value = jnp.where(
        weight_is_null & ~jnp.isfinite(value_arr),
        jnp.zeros((), value_arr.dtype),
        value_arr,
    )
    if subnormal_is_accounted_for:
        return effective_weight * safe_value
    return balanced_product(weight=effective_weight, value=safe_value)


#: Longest permutable axis whose reduction order cannot matter: a single entry
#: has no order, and two entries are one commutative addition.
_MAX_ORDER_FREE_AXIS_LENGTH = 2


def sum_in_value_order(*, values: FloatND, axis: int = 0) -> FloatND:
    """Sum `values` after canonicalising the floating-point reduction order.

    Floating-point addition is not associative.  When the entries are keyed by
    economically inert identifiers (regime labels, member names), reducing in
    declaration order can therefore make a value — and even a strict argmax — depend
    on those identifiers.  Sorting the NUMERIC contributions before the sum makes the
    reduction order a function of the contribution multiset alone.

    This is not a correctly-rounded summation algorithm; it is the shared invariant
    used where identifier permutations must not select a different reduction tree.

    Associativity is what fails; commutativity does not. An axis of one entry has
    no order to canonicalise, and an axis of two is a single addition, which
    IEEE-754 evaluates to the same bits in either operand order — signed zeros,
    infinities and NaN included. So the sort provably changes nothing there and is
    skipped, which is the ordinary path: a model whose regimes reach one or two
    targets pays for the canonicalisation only where it can matter.

    Args:
        values: Contributions to sum.
        axis: Axis containing the permutable contributions.

    Returns:
        The value-ordered sum over `axis`.
    """
    arr = jnp.asarray(values)
    if arr.shape[axis] <= _MAX_ORDER_FREE_AXIS_LENGTH:
        return jnp.sum(arr, axis=axis)
    return jnp.sum(jnp.sort(arr, axis=axis), axis=axis)


def plain_lottery_mean(
    *, values: FloatND, weights: FloatND, axis: int | None = -1
) -> tuple[FloatND, FloatND]:
    """Return a lottery's mean over plain weights, and its mass.

    Three independent sums over the same axis, which the compiler can merge into
    one pass: the finite part, the mass, and the values that are not finite.

    - A node of weight zero contributes nothing, whatever its value.
    - A node of any positive weight keeps an infinite or NaN value, however small
      the weight; `+inf` beside `-inf` is NaN.
    - A weight that is negative, infinite or NaN makes the mean NaN.
    - A sum that overflows although every value that can occur is finite makes the
      mean NaN, never an infinity. An infinity could be mistaken for the value of
      an infeasible state; NaN reaches the model's NaN check.

    Args:
        values: Values of the lottery.
        weights: Their nonnegative weights, with the same shape.
        axis: The lottery's axis, or `None` for all of them.

    Returns:
        Tuple of the mean and the total weight.

    """
    finite = jnp.isfinite(values)
    zero = jnp.zeros((), dtype=values.dtype)
    not_finite = jnp.where(
        is_live(weights) & jnp.isfinite(weights),
        jnp.where(finite, zero, values),
        jnp.where(is_represented_zero(weights), zero, jnp.nan),
    )
    mass = jnp.sum(weights, axis=axis)
    mean = jnp.sum(weights * jnp.where(finite, values, zero), axis=axis) / mass
    limit = jnp.sum(not_finite, axis=axis)
    return (
        jnp.where(limit == 0, jnp.where(jnp.isfinite(mean), mean, jnp.nan), limit),
        mass,
    )


def center_lottery_shifts(*, coefficients: FloatND, shifts: IntND) -> IntND:
    """Remove a common weight gauge before coefficient exponent arithmetic.

    Only live finite coefficients select the gauge. Relative shift spans and
    subsequent exponent arithmetic must fit int32; private arbitrary endpoint
    spans are not an admitted scaled-measure representation.
    """
    coefficients = jnp.asarray(coefficients)
    shifts = jnp.broadcast_to(jnp.asarray(shifts), coefficients.shape)
    live = is_live(coefficients) & jnp.isfinite(coefficients)
    fallback = jnp.max(shifts, axis=-1, keepdims=True)
    reference = jnp.min(jnp.where(live, shifts, fallback), axis=-1, keepdims=True)
    return shifts - reference


def scaled_lottery_mean(
    *, values: FloatND, coefficients: FloatND, shifts: IntND
) -> tuple[FloatND, FloatND]:
    """Return a scaled lottery's mean over the last axis, and its scaled mass.

    Every finite operand is held as a significand in `[1, 2)` and an integer
    exponent. A node's weighted value is the product of two significands,
    which is always a normal number, and its exponent is the sum
    `coefficient - shift + value`. The numerator is placed so its largest
    term sits in `[1, 4)`, and the mass so its likeliest node sits in
    `[1, 2)`. Each term is lowered from there by its own distance to the
    largest one. When no live finite nonzero value contributes, the numerator
    uses the mass's anchor: a zero numerator then has zero relative exponent,
    while live infinities and NaNs retain their original products.

    A term that would leave the format on the way down is smaller than the
    largest term by the whole normal range. It matters only if the larger terms
    cancel, so the numerator is summed in two windows of the exponent range, each
    on its own scale. A term below the second window is lost; that takes a spread
    of about twice the range of normal numbers above one.

    No sum can overflow, since every term is
    below four. The two exponents meet once, in the final ratio. Their
    difference is at most the largest finite value exponent when such a value
    contributes, and zero otherwise, so the upward part is a normal power of
    two. If rounding makes reconstruction overflow,
    return the corresponding endpoint of the live support. A finite-support
    mean lies between those endpoints; genuine live infinities remain infinite.
    Finite estimates and NaNs pass through unchanged.

    A null event contributes nothing, even against an infinite value. A live
    node with a nonfinite value carries that value into the mean. A
    coefficient that is negative, infinite, or NaN poisons its whole row.
    Relative shift spans and the derived exponent sums must fit int32.

    Differentiating through the mean raises `UnsupportedDifferentiationError`.

    Args:
        values: Continuation values of the lottery along the last axis.
        coefficients: The weights' significands, over the same axis.
        shifts: Each weight's own base-two scale, broadcast against them.

    Returns:
        Tuple of the mean and the mass on its own normalized scale. The mass
        is zero only when the row has no live node.

    """
    return _scaled_lottery_mean_no_derivative(values, coefficients, shifts)


# keyword-only-exempt: library-callback=jax.custom_jvp
def _scaled_lottery_mean_primal(
    values: FloatND, coefficients: FloatND, shifts: IntND
) -> tuple[FloatND, FloatND]:
    coefficients = jnp.asarray(coefficients)
    values = jnp.asarray(values)
    shifts = center_lottery_shifts(coefficients=coefficients, shifts=shifts)

    live = is_live(coefficients) & jnp.isfinite(coefficients)
    invalid = is_negative(coefficients) | (
        ~jnp.isfinite(coefficients) & ~is_represented_zero(coefficients)
    )
    weight_exponent = jnp.where(live, _unbiased_exponent(coefficients) - shifts, 0)
    unit_coefficients = jnp.where(
        live, _significand_in_unit_range(coefficients), jnp.zeros_like(coefficients)
    )

    finite_value = jnp.isfinite(values) & ~is_represented_zero(values)
    unit_values = jnp.where(
        finite_value,
        jnp.copysign(_significand_in_unit_range(values), values),
        values,
    )
    contributes = live & finite_value
    term_exponent = weight_exponent + jnp.where(
        finite_value, _unbiased_exponent(values), 0
    )
    mass_exponent = _largest_selected(selected=live, exponents=weight_exponent)
    numerator_exponent = _largest_selected(
        selected=contributes, exponents=term_exponent, fallback=mass_exponent
    )
    products = zero_safe_weighted_term(
        weight=unit_coefficients, value=unit_values, subnormal_is_accounted_for=True
    )
    below_largest = jnp.where(contributes, term_exponent - numerator_exponent, 0)
    width = jnp.finfo(values.dtype).maxexp - 2
    weight_terms = scaled_down_by_power_of_two(
        values=unit_coefficients,
        shift=jnp.where(live, weight_exponent - mass_exponent, 0),
    )

    mass = jnp.sum(weight_terms, axis=-1)
    exponent = (numerator_exponent - mass_exponent)[..., 0]

    def window_mean(*, window: int) -> FloatND:
        """Return the share of the terms `window * width` binades below the largest."""
        relative = below_largest + window * width
        in_window = (relative <= 0) & (relative > -width)
        terms = scaled_down_by_power_of_two(
            values=jnp.where(in_window, products, 0.0),
            shift=jnp.where(in_window, relative, 0),
        )
        ratio = jnp.sum(terms, axis=-1) / mass
        shift = exponent - window * width
        upward = scaled_by_power_of_two(
            values=jnp.ones_like(ratio), shift=jnp.maximum(shift, 0)
        )
        return scaled_down_by_power_of_two(
            values=ratio * upward, shift=jnp.minimum(shift, 0)
        )

    largest_window, lower_window = window_mean(window=0), window_mean(window=1)
    # Adding zero would flush a subnormal mean on some backends.
    mean = jnp.where(lower_window == 0.0, largest_window, largest_window + lower_window)
    # A normalized nonnegative mean cannot exceed its live support.
    lower = jnp.min(jnp.where(live, values, jnp.inf), axis=-1)
    upper = jnp.max(jnp.where(live, values, -jnp.inf), axis=-1)
    mean = jnp.where(jnp.isinf(mean), jnp.where(jnp.signbit(mean), lower, upper), mean)
    nan = jnp.asarray(jnp.nan, dtype=coefficients.dtype)
    invalid_row = jnp.any(invalid, axis=-1)
    return jnp.where(invalid_row, nan, mean), jnp.where(invalid_row, nan, mass)


_scaled_lottery_mean_no_derivative = without_derivative(_scaled_lottery_mean_primal)


def _largest_selected(
    *, selected: BoolND, exponents: IntND, fallback: IntND | None = None
) -> IntND:
    """Return each row's largest selected exponent, using the fallback only if empty."""
    absent = jnp.iinfo(exponents.dtype).min
    largest = jnp.max(jnp.where(selected, exponents, absent), axis=-1, keepdims=True)
    has_selected = jnp.any(selected, axis=-1, keepdims=True)
    return jnp.where(has_selected, largest, 0 if fallback is None else fallback)


def compare_swap_values(
    *, left: FloatND, right: FloatND, ascending: bool
) -> tuple[FloatND, FloatND]:
    """Order two arrays while preserving both original operands.

    ``minimum``/``maximum`` supply the canonical numeric order, including
    ``-0 < +0`` and infinities, but each returns NaN when exactly one operand is
    NaN. Used as a compare-swap pair they would therefore duplicate the NaN and
    discard the finite operand. The two explicit NaN branches restore that
    operand before returning the pair. When both operands are NaN they are
    swapped, so even distinct payloads remain a permutation; NaNs form the
    terminal invalid-input equivalence class and still poison the final sum.
    """
    left_arr, right_arr = jnp.broadcast_arrays(jnp.asarray(left), jnp.asarray(right))
    left_is_nan = jnp.isnan(left_arr)
    right_is_nan = jnp.isnan(right_arr)

    lower = jnp.where(
        left_is_nan,
        right_arr,
        jnp.where(right_is_nan, left_arr, jnp.minimum(left_arr, right_arr)),
    )
    upper = jnp.where(
        left_is_nan,
        left_arr,
        jnp.where(right_is_nan, right_arr, jnp.maximum(left_arr, right_arr)),
    )
    return (lower, upper) if ascending else (upper, lower)


def value_order_network(
    n_items: int,
) -> tuple[tuple[int, int, bool], ...]:
    """Return a static O(K log² K) compare-swap network for arbitrary ``K``."""
    return _bitonic_sort(lo=0, n=n_items, ascending=True)


def _greatest_power_of_two_less_than(n: int) -> int:
    """Return the largest power of two strictly below `n` (one for `n <= 1`)."""
    out = 1
    while out < n:
        out *= 2
    return out // 2


def _bitonic_merge(
    *, lo: int, n: int, ascending: bool
) -> tuple[tuple[int, int, bool], ...]:
    """Return the compare-swaps merging the bitonic run `[lo, lo + n)`."""
    if n <= 1:
        return ()
    split = _greatest_power_of_two_less_than(n)
    return (
        *((i, i + split, ascending) for i in range(lo, lo + n - split)),
        *_bitonic_merge(lo=lo, n=split, ascending=ascending),
        *_bitonic_merge(lo=lo + split, n=n - split, ascending=ascending),
    )


def _bitonic_sort(
    *, lo: int, n: int, ascending: bool
) -> tuple[tuple[int, int, bool], ...]:
    """Return the compare-swaps sorting `[lo, lo + n)` in the given direction."""
    if n <= 1:
        return ()
    split = n // 2
    return (
        *_bitonic_sort(lo=lo, n=split, ascending=not ascending),
        *_bitonic_sort(lo=lo + split, n=n - split, ascending=ascending),
        *_bitonic_merge(lo=lo, n=n, ascending=ascending),
    )


def sum_terms_in_value_order(*, terms: tuple[FloatND, ...]) -> FloatND:
    """Sum arrays in ascending value order, compensating every rounding error.

    The order of the sum depends only on the multiset of values, never on the
    position a term arrived in, so neither regime ids nor regime names reach it.
    A regime mixture and the probability mass it is divided by are both summed
    this way, under `GridSearch` and under `FactoredGridSearch`.

    Ascending order puts the most negative terms first, so a plain fold can
    overflow on the way (four terms of `-max / 4`) or lose a residual that
    cancellation exposes (`-L + 0 + 1 + L` folds to `0`). From three terms on,
    the fold is therefore compensated: each addition's rounding error is
    recovered exactly by a two-sum and the errors are added back once at the
    end. Where a term is large enough for a partial sum to overflow, all terms
    are first scaled down by one fixed power of two and the result scaled back,
    which is exact. With all terms finite, the result is within `u |S| + K**2
    u**2 sum |x|` of the exact sum `S` of the `K` terms, `u` the unit roundoff:
    one rounding of the result, plus the rounding of the folded errors, which
    matters only when the terms cancel by more than `1 / (K**2 u)`. Short of
    that, the result is one of the two floats next to `S`, and it is `S` itself
    whenever `S` is representable: non-negative probabilities that sum to one
    sum to exactly one. It is not correctly rounded in every case: an exact
    sum within `K**2 u**2 sum |x|` of a rounding midpoint can round to the far
    side. Errors that fall below the normal range are lost on a backend that
    flushes subnormals.

    A sum with an infinite or NaN term is the plain fold in the same order, as
    before, and so is any sum of one or two terms: one addition has no
    intermediate to lose.

    Args:
        terms: One or more broadcast-compatible arrays.

    Returns:
        Their sum, in ascending value order per cell.

    """
    ordered = terms
    for left, right, ascending in value_order_network(len(terms)):
        lower, upper = compare_swap_values(
            left=ordered[left], right=ordered[right], ascending=ascending
        )
        ordered = tuple(
            lower if index == left else upper if index == right else term
            for index, term in enumerate(ordered)
        )
    plain = functools.reduce(operator.add, ordered)
    if len(ordered) <= _MAX_ORDER_FREE_AXIS_LENGTH:
        return plain
    return _compensated_fold(ordered=ordered, plain=plain)


def exactly_rounded_sum(*, terms: tuple[FloatND, ...]) -> FloatND:
    """Return the float nearest to the exact sum of arrays, cell by cell.

    The running sum is held as non-overlapping floats, smallest first, so no
    addition loses anything, and the parts are rounded once at the end. The result
    does not depend on the order of the terms. The work grows with the square of
    the number of terms.

    A sum with an infinite or NaN term is the plain sum. Where a partial sum could
    overflow, all terms are first scaled down by one power of two. Parts below the
    normal range are lost on a backend that flushes subnormals.

    Args:
        terms: One or more broadcast-compatible arrays.

    Returns:
        Their sum.

    """
    plain = functools.reduce(operator.add, terms)
    if len(terms) <= _MAX_ORDER_FREE_AXIS_LENGTH:
        return plain
    down = _headroom_scale(terms=terms)
    parts: tuple[FloatND, ...] = ()
    for term in terms:
        carried = term * down
        errors: tuple[FloatND, ...] = ()
        for part in parts:
            carried, error = _two_sum(left=carried, right=part)
            errors = (*errors, error)
        parts = (*errors, carried)
    exact = _round_parts(parts=parts) / down
    finite = functools.reduce(operator.and_, (jnp.isfinite(t) for t in terms))
    return jnp.where(finite, exact, plain)


def _round_parts(*, parts: tuple[FloatND, ...]) -> FloatND:
    """Return non-overlapping parts, smallest first, as one correctly rounded float.

    Adding from the largest part down, the first addition that rounds decides the
    result, except at a tie: there the sign of the next part breaks it.
    """
    total = parts[-1]
    rest = jnp.zeros_like(total)
    beyond = jnp.zeros_like(total)
    for part in reversed(parts[:-1]):
        beyond = jnp.where((rest != 0) & (beyond == 0), part, beyond)
        added, error = _two_sum(left=total, right=part)
        exact_so_far = rest == 0
        total = jnp.where(exact_so_far, added, total)
        rest = jnp.where(exact_so_far, error, rest)
    # `rest` is half a unit in the last place exactly if doubling it is exact.
    away = total + 2 * rest
    is_tie = (away - total) == 2 * rest
    pushes_away = ((rest > 0) & (beyond > 0)) | ((rest < 0) & (beyond < 0))
    return jnp.where(is_tie & pushes_away, away, total)


def _headroom_scale(*, terms: tuple[FloatND, ...]) -> FloatND:
    """Return one, or a power of two that keeps partial sums of `terms` finite."""
    dtype = jnp.result_type(*terms)
    # Partial sums are bounded by `K` times the largest term; a margin of four
    # also covers the intermediates of the two-sum.
    headroom = 2 + (len(terms) - 1).bit_length()
    largest = functools.reduce(jnp.maximum, (jnp.abs(t) for t in terms))
    return jnp.where(
        largest >= jnp.asarray(2.0 ** (jnp.finfo(dtype).maxexp - headroom), dtype),
        jnp.asarray(2.0**-headroom, dtype),
        jnp.asarray(1.0, dtype),
    )


def _compensated_fold(*, ordered: tuple[FloatND, ...], plain: FloatND) -> FloatND:
    """Fold `ordered` left to right, adding every rounding error back once."""
    down = _headroom_scale(terms=ordered)
    scaled = tuple(t * down for t in ordered)
    total = scaled[0]
    error = jnp.zeros_like(total)
    for term in scaled[1:]:
        total, rounding = _two_sum(left=total, right=term)
        error = error + rounding
    # `+ 0` would turn the sum of negative zeros positive.
    compensated = jnp.where(error == 0, total, total + error) / down
    finite = functools.reduce(operator.and_, (jnp.isfinite(t) for t in ordered))
    return jnp.where(finite, compensated, plain)


def _two_sum(*, left: FloatND, right: FloatND) -> tuple[FloatND, FloatND]:
    """Return `left + right` rounded and its exact rounding error (Knuth)."""
    total = left + right
    left_part = total - right
    right_part = total - left_part
    return total, (left - left_part) + (right - right_part)
