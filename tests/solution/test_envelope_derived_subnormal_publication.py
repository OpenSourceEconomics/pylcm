"""A normal-input affine read may not silently flush its represented result.

The exact affine value can be a positive subnormal even when every stored operand is
normal or zero.  The certified query must publish that represented value or abstain in
all channels; finite zero is neither outcome.
"""

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import DTypeLike

from _lcm.egm.upper_envelope.certified_sign import (
    backend_flushes_subnormals,
    is_subnormal,
)
from _lcm.egm.upper_envelope.query import ComparisonArithmetic, envelope_at_query
from tests.conftest import EXACT_KERNEL_SKIP_REASON, X64_ENABLED

pytestmark = pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)


def _working_case(
    power: int,
) -> tuple[
    type[np.floating],
    DTypeLike,
    np.floating,
    np.floating,
    np.floating,
    np.floating,
]:
    dtype = np.float64 if X64_ENABLED else np.float32
    jax_dtype = jnp.float64 if X64_ENABLED else jnp.float32
    max_exponent = 1023 if X64_ENABLED else 127
    x0 = dtype(0)
    x1 = dtype(np.ldexp(1.0, max_exponent))
    query = dtype(np.ldexp(1.0, -power))
    expected = dtype(np.ldexp(1.0, -max_exponent - power))
    assert expected > 0
    assert all(
        x == 0 or abs(x) >= np.finfo(dtype).tiny for x in (x0, x1, query, dtype(1))
    )
    return dtype, jax_dtype, x0, x1, query, expected


@pytest.mark.parametrize("segment_block_size", [0, 1])
@pytest.mark.parametrize("power_selector", ["largest", "smallest"])
def test_derived_subnormal_is_published_or_refused(
    *, segment_block_size: int, power_selector: Literal["largest", "smallest"]
) -> None:
    """Both ends of the positive-subnormal output band obey the same contract."""
    mantissa_bits = 52 if X64_ENABLED else 23
    power = 0 if power_selector == "largest" else mantissa_bits - 1
    dtype, jax_dtype, x0, x1, query, expected = _working_case(power)

    value, policy, marginal = envelope_at_query(
        endog_grid=jnp.asarray([x0, x1], dtype=jax_dtype),
        policy=jnp.asarray([dtype(0), dtype(1)], dtype=jax_dtype),
        value=jnp.asarray([dtype(0), dtype(1)], dtype=jax_dtype),
        marginal=jnp.asarray([dtype(0), dtype(1)], dtype=jax_dtype),
        segment_id=jnp.asarray([dtype(0), dtype(0)]),
        x_query=jnp.asarray([query], dtype=jax_dtype),
        segment_block_size=segment_block_size,
        arithmetic="certified",
    )
    observed = tuple(np.asarray(channel)[0] for channel in (value, policy, marginal))
    exact = all(item == expected for item in observed)
    fail_loud = all(np.isnan(item) for item in observed)
    assert exact or fail_loud, f"finite wrong derived-subnormal publication: {observed}"


@pytest.mark.parametrize("segment_block_size", [0, 1])
def test_a_small_row_mate_does_not_withhold_a_representable_read(
    segment_block_size: int,
) -> None:
    """A channel's own small magnitude is not a reason to abstain in the others.

    Reading near an endpoint makes the far term small in every channel at once,
    but each channel's result is the sum of its own two terms. Here all three
    sums are ordinary normals, so all three are owed.
    """
    dtype = np.float64 if X64_ENABLED else np.float32
    jax_dtype = jnp.float64 if X64_ENABLED else jnp.float32
    small = dtype(np.ldexp(1.0, -980 if X64_ENABLED else -110))
    query = dtype(np.ldexp(1.0, -60 if X64_ENABLED else -20))
    assert small >= np.finfo(dtype).tiny, "the row-mate must be a stored normal"
    assert 0.0 < float(small) * float(query) < float(np.finfo(dtype).tiny), (
        "witness is vacuous unless the row-mate's magnitude, weighted by the "
        "distance to the near endpoint, lands in the subnormal band"
    )

    value, policy, marginal = envelope_at_query(
        endog_grid=jnp.asarray([dtype(0), dtype(1)], dtype=jax_dtype),
        policy=jnp.asarray([dtype(0), dtype(1)], dtype=jax_dtype),
        value=jnp.asarray([dtype(0), dtype(1)], dtype=jax_dtype),
        marginal=jnp.asarray([small, small], dtype=jax_dtype),
        segment_id=jnp.asarray([dtype(0), dtype(0)]),
        x_query=jnp.asarray([query], dtype=jax_dtype),
        segment_block_size=segment_block_size,
        arithmetic="certified",
    )
    observed = tuple(np.asarray(channel)[0] for channel in (value, policy, marginal))
    assert observed == (query, query, small)


@pytest.mark.parametrize("segment_block_size", [0, 1])
def test_a_stored_subnormal_channel_is_published_or_refused(
    segment_block_size: int,
) -> None:
    """A channel that is constant at a subnormal is owed that constant.

    Every read of a constant channel is the constant itself, so the represented
    result is a stored input and no arithmetic can have lost anything on the way
    to it. The certified reader decodes the stored operands rather than computing
    with them in the working format, so whether the backend flushes subnormals
    does not reach this answer. A finite zero would claim the channel is zero,
    which it is not.
    """
    dtype = np.float64 if X64_ENABLED else np.float32
    jax_dtype = jnp.float64 if X64_ENABLED else jnp.float32
    small = dtype(np.ldexp(1.0, -1030 if X64_ENABLED else -130))
    stored = jnp.asarray([small, small], dtype=jax_dtype)
    assert bool(np.all(np.asarray(is_subnormal(stored)))), (
        "the witness needs a stored subnormal; asking `!= 0.0` cannot confirm "
        "that, because the comparison reads zero for every subnormal on a "
        "flushing backend"
    )

    value, policy, marginal = envelope_at_query(
        endog_grid=jnp.asarray([dtype(0), dtype(1)], dtype=jax_dtype),
        policy=jnp.asarray([dtype(0), dtype(1)], dtype=jax_dtype),
        value=jnp.asarray([dtype(0), dtype(1)], dtype=jax_dtype),
        marginal=stored,
        segment_id=jnp.asarray([dtype(0), dtype(0)]),
        x_query=jnp.asarray([dtype(0.5)], dtype=jax_dtype),
        segment_block_size=segment_block_size,
        arithmetic="certified",
    )
    observed = tuple(np.asarray(channel)[0] for channel in (value, policy, marginal))
    assert _same_bits(left=observed[2], right=small), (
        "a constant channel is owed its constant, "
        f"and it published {observed[2]!r} instead of {small!r}"
    )


@pytest.mark.parametrize("segment_block_size", [0, 1])
@pytest.mark.parametrize("arithmetic", ["ordinary", "certified"])
def test_a_gap_below_the_normal_range_is_decided_exactly_in_certified_mode_only(
    *, arithmetic: ComparisonArithmetic, segment_block_size: int
) -> None:
    """The ordinary read stays finite where two links differ by a subnormal value.

    The first link is zero on `[0, 1]`; the second rises from zero to one over almost
    the whole range, so at the query it is larger by less than the smallest normal
    number. The certified arithmetic gives the query to the second link. The ordinary
    one does so if the backend keeps subnormals; if the backend flushes them, both
    links read zero and the first one keeps the tie.
    """
    _, jax_dtype, _, far, query, gap = _working_case(10)
    value, policy, marginal = (
        np.asarray(channel)[0]
        for channel in envelope_at_query(
            endog_grid=jnp.asarray([0, 1, 0, far], dtype=jax_dtype),
            policy=jnp.asarray([20, 20, 10, 10], dtype=jax_dtype),
            value=jnp.asarray([0, 0, 0, 1], dtype=jax_dtype),
            marginal=jnp.asarray([2, 2, 1, 1], dtype=jax_dtype),
            segment_id=jnp.asarray([0, 0, 1, 1], dtype=jax_dtype),
            x_query=jnp.asarray([query], dtype=jax_dtype),
            segment_block_size=segment_block_size,
            arithmetic=arithmetic,
        )
    )
    if arithmetic == "ordinary" and backend_flushes_subnormals(jnp.dtype(jax_dtype)):
        assert (value, policy, marginal) == (0, 20, 2)
    else:
        assert _same_bits(left=value, right=gap)
        assert (policy, marginal) == (10, 1)


def _same_bits(*, left: np.floating, right: np.floating) -> bool:
    """Report whether two floats of one dtype hold the identical bit pattern.

    Equality cannot answer this in the subnormal band: on a flushing backend
    both operands read as zero and every subnormal compares equal to every
    other one, and to zero.
    """
    unsigned = jnp.uint64 if X64_ENABLED else jnp.uint32
    jax_dtype = jnp.float64 if X64_ENABLED else jnp.float32
    as_bits = [
        int(
            np.asarray(
                jax.lax.bitcast_convert_type(
                    jnp.asarray(item, dtype=jax_dtype), unsigned
                )
            )
        )
        for item in (left, right)
    ]
    return as_bits[0] == as_bits[1]
