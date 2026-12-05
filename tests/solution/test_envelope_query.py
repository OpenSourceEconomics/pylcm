"""The query-side envelope backend matches the host oracle exactly.

`envelope_at_query` evaluates the branch-aware upper envelope directly at query
abscissae. It must agree with the exact host oracle on value and policy across
the cases that distinguish the topology contract: a clean crossing, a folded
branch, and a non-bridging branch the inference backends get wrong.
"""

from collections.abc import Sequence
from fractions import Fraction

import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import DTypeLike

from _lcm.egm.framed_arithmetic import framed_difference
from _lcm.egm.upper_envelope.query import envelope_at_query
from lcm.typing import FloatND
from tests.conftest import EXACT_KERNEL_SKIP_REASON, X64_ENABLED
from tests.solution._envelope_oracle import exact_envelope

pytestmark = pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)

# float64 cases cannot run when the suite is invoked at `--precision=32`: JAX
# truncates the request to float32 and warns, the suite promotes that warning to
# an error, and every float64 parameter then fails for a reason that has nothing
# to do with what the test asserts.
#
# Marked rather than removed from the list. A shortened parameter list would make
# the fp32 leg collect fewer nodes and still report a clean pass, which is the
# silent-coverage-loss shape; a skip keeps the node collected and states why.
_NEEDS_X64 = pytest.mark.skipif(
    not X64_ENABLED,
    reason="float64 is unavailable at --precision=32",
)
_JNP_DTYPES = [jnp.float32, pytest.param(jnp.float64, marks=_NEEDS_X64)]
_NP_DTYPES = [np.float32, pytest.param(np.float64, marks=_NEEDS_X64)]


def _marginal(*, endog_grid: FloatND, value: FloatND, segment_id: FloatND) -> FloatND:
    """Per-node segment slope, the marginal a piecewise-linear branch carries."""
    grid = np.asarray(endog_grid)
    val = np.asarray(value)
    seg = np.asarray(segment_id)
    out = np.zeros_like(grid)
    for s in np.unique(seg):
        idx = np.where(seg == s)[0]
        order = idx[np.argsort(grid[idx])]
        if len(order) >= 2:
            slope = (val[order[1]] - val[order[0]]) / (grid[order[1]] - grid[order[0]])
            out[idx] = slope
    return jnp.asarray(out)


@pytest.mark.parametrize(
    ("endog_grid", "policy", "value", "segment_id", "x_query"),
    [
        # On-grid crossing of two branches at R=11.
        (
            [10.0, 11.0, 12.0, 10.0, 11.0, 12.0],
            [3.0, 3.0, 3.0, 0.5, 0.5, 0.5],
            [5 / 3, 2.0, 7 / 3, 0.0, 2.0, 4.0],
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            [10.0, 10.5, 11.0, 11.1, 11.5, 12.0],
        ),
        # A and B disjoint, C a separate branch between them (the non-bridging case).
        (
            [0.0, 1.0, 2.0, 3.0, 1.5, 1.75],
            [0.0, 0.0, 10.0, 10.0, 5.0, 5.0],
            [0.0, 1.0, 4.0, 5.0, 0.5, 0.5],
            [0.0, 0.0, 1.0, 1.0, 2.0, 2.0],
            [0.5, 1.5, 1.75, 2.5],
        ),
    ],
)
def test_query_envelope_matches_oracle(
    *,
    endog_grid: list[float] | FloatND,
    policy: list[float] | FloatND,
    value: list[float] | FloatND,
    segment_id: list[float] | FloatND,
    x_query: list[float] | FloatND,
) -> None:
    """Value and policy from the query backend equal the exact oracle."""
    endog_grid = jnp.asarray(endog_grid)
    policy = jnp.asarray(policy)
    value = jnp.asarray(value)
    segment_id = jnp.asarray(segment_id)
    x_query = jnp.asarray(x_query)

    got_value, got_policy, _got_marginal = envelope_at_query(
        endog_grid=endog_grid,
        policy=policy,
        value=value,
        marginal=_marginal(endog_grid=endog_grid, value=value, segment_id=segment_id),
        segment_id=segment_id,
        x_query=x_query,
    )
    oracle_value, oracle_policy, _winner = exact_envelope(
        endog_grid=np.asarray(endog_grid),
        value=np.asarray(value),
        policy=np.asarray(policy),
        segment_id=np.asarray(segment_id),
        x_query=np.asarray(x_query),
    )

    np.testing.assert_allclose(np.asarray(got_value), oracle_value, atol=1e-9)
    np.testing.assert_allclose(np.asarray(got_policy), oracle_policy, atol=1e-9)


@pytest.mark.parametrize("block_size", [1, 2, 3, 4])
def test_blocked_segment_scan_matches_the_dense_reduction(block_size: int) -> None:
    """`segment_block_size` is a memory knob: same value, policy, marginal.

    The blocked scan reproduces the dense `(n_query, n_segment)` reduction —
    same envelope value, same exact-tie right-continuous winner — for any block
    size (divisor or not) below the segment count, up to floating-point
    reassociation between the two XLA lowerings.
    """
    rng = np.random.default_rng(20260626)
    # Three interleaved branches over a shared resource range, so several
    # segments bracket each query and the envelope max is contested.
    grids, values, policies, segments = [], [], [], []
    for seg, (intercept, slope_v) in enumerate([(1.0, 0.4), (0.1, 0.8), (0.6, 0.2)]):
        r = np.sort(rng.uniform(0.5, 3.5, size=6))
        grids.append(r)
        values.append(intercept + slope_v * r)
        policies.append(0.25 * (seg + 1) * r)
        segments.append(np.full_like(r, float(seg)))
    endog_grid = jnp.asarray(np.concatenate(grids))
    value = jnp.asarray(np.concatenate(values))
    policy = jnp.asarray(np.concatenate(policies))
    segment_id = jnp.asarray(np.concatenate(segments))
    marginal = _marginal(endog_grid=endog_grid, value=value, segment_id=segment_id)
    x_query = jnp.asarray(np.linspace(0.7, 3.3, 41))

    dense = envelope_at_query(
        endog_grid=endog_grid,
        policy=policy,
        value=value,
        marginal=marginal,
        segment_id=segment_id,
        x_query=x_query,
    )
    blocked = envelope_at_query(
        endog_grid=endog_grid,
        policy=policy,
        value=value,
        marginal=marginal,
        segment_id=segment_id,
        x_query=x_query,
        segment_block_size=block_size,
    )
    for dense_arr, blocked_arr in zip(dense, blocked, strict=True):
        np.testing.assert_allclose(
            np.asarray(blocked_arr), np.asarray(dense_arr), rtol=1e-12, atol=1e-12
        )


def test_inclusive_bracket_reads_the_boundary_owning_value_at_a_shared_abscissa() -> (
    None
):
    """At a duplicated abscissa the inclusive bracket picks the higher segment.

    Value jumps ride on carry rows as duplicated abscissae: two segments end and
    start at the same grid point, and reads at that point must see the segment
    whose value owns the boundary (the higher one). The bracket test is inclusive
    (`lower <= query <= upper`), so both segments are eligible there and the
    envelope maximum resolves the read.
    """
    # Two monotone segments meeting at the abscissa x = 1.0: segment 0 carries
    # value 1.0 there, segment 1 carries value 5.0 (the boundary-owning side).
    env_value, _, _ = envelope_at_query(
        endog_grid=jnp.array([0.0, 1.0, 1.0, 2.0]),
        policy=jnp.array([0.0, 1.0, 5.0, 6.0]),
        value=jnp.array([0.0, 1.0, 5.0, 6.0]),
        marginal=jnp.array([1.0, 1.0, 1.0, 1.0]),
        segment_id=jnp.array([0.0, 0.0, 1.0, 1.0]),
        x_query=jnp.array([1.0]),
    )
    np.testing.assert_allclose(np.asarray(env_value), [5.0])


def test_exact_node_tie_selects_the_segment_that_continues_right() -> None:
    """At a node where one segment ends and another starts, the right-continuous
    winner is the one that continues to the right, even if the ending segment is
    steeper.

    Segment A spans [0, 1] with the larger value-slope (10) and policy 0; segment B
    spans [1, 2] with slope 1 and policy 1. Both bracket the shared node q=1 and
    attain the same value there, but only B is defined immediately to the right, so
    a `side="right"` read must publish B's policy and marginal, not A's.
    """
    value, policy, marginal = envelope_at_query(
        endog_grid=jnp.array([0.0, 1.0, 1.0, 2.0]),
        policy=jnp.array([0.0, 0.0, 1.0, 1.0]),
        value=jnp.array([0.0, 10.0, 10.0, 11.0]),
        marginal=jnp.array([10.0, 10.0, 1.0, 1.0]),
        segment_id=jnp.array([0.0, 0.0, 1.0, 1.0]),
        x_query=jnp.array(1.0),
    )
    assert np.isclose(float(value), 10.0)
    assert np.isclose(float(policy), 1.0)
    assert np.isclose(float(marginal), 1.0)


@pytest.mark.parametrize(
    ("dtype", "base", "gap"),
    [
        pytest.param(jnp.float64, 1.0e4, 1.0e-13, marks=_NEEDS_X64),
        (jnp.float32, 1.0e6, 0.01),
    ],
)
def test_exact_stored_tie_at_a_node_is_right_continuous(
    *, dtype: DTypeLike, base: float, gap: float
) -> None:
    """Right-continuity applies to an EXACT stored tie — at any magnitude.

    A stored node value carries no evaluation error, so only bitwise-equal
    stored floats are tied. Here ``gap`` is below half an ULP of ``base``, so
    ``base + gap`` rounds to exactly ``base``: the two branches
    carry bitwise-equal stored values at the shared node ``q=1`` and the
    right-continuous segment B (the one defined immediately to the right) wins.
    Strictly represented gaps are covered by
    ``test_strict_represented_gap_selects_the_higher_branch``.
    """
    ending = float(jnp.asarray(base + gap, dtype=dtype))
    continuing = float(jnp.asarray(base, dtype=dtype))
    assert ending == continuing, "precondition: the stored node values tie exactly"

    value, policy, marginal = envelope_at_query(
        endog_grid=jnp.array([0.0, 1.0, 1.0, 2.0], dtype=dtype),
        policy=jnp.array([0.0, 0.0, 1.0, 1.0], dtype=dtype),
        value=jnp.array([0.0, base + gap, base, base + 1.0], dtype=dtype),
        marginal=jnp.array([7.0, 7.0, 1.0, 1.0], dtype=dtype),
        segment_id=jnp.array([0.0, 0.0, 1.0, 1.0], dtype=dtype),
        x_query=jnp.array(1.0, dtype=dtype),
    )
    assert float(value) == continuing
    assert np.isclose(float(policy), 1.0), "right-continuous segment B must win"
    assert np.isclose(float(marginal), 1.0), "B's marginal must be published"


@pytest.mark.parametrize(
    ("dtype", "base", "gap"),
    [
        pytest.param(jnp.float64, 1.0e4, 3.0e-11, marks=_NEEDS_X64),
        (jnp.float32, 1.0e6, 1.0),
    ],
)
@pytest.mark.parametrize("block_size", [0, 1, 2, 3])
def test_strict_represented_gap_selects_the_higher_branch(
    *, dtype: DTypeLike, base: float, gap: float, block_size: int
) -> None:
    """A strict represented gap at a node is decisive — never a tie.

    The stored node values are candidate data and are compared exactly. Segment
    A ends at ``q=1`` with value
    ``base+gap`` (policy 0, marginal 7), strictly above segment B's ``base``
    (policy 1), so A wins outright and value, policy, AND marginal are all
    published from A — right-continuity never enters, and the returned triple
    is coherent (no A-value/B-policy mix).
    """
    ending = float(jnp.asarray(base + gap, dtype=dtype))
    continuing = float(jnp.asarray(base, dtype=dtype))
    assert ending > continuing, "precondition: the gap survives storage"

    value, policy, marginal = envelope_at_query(
        endog_grid=jnp.array([0.0, 1.0, 1.0, 2.0], dtype=dtype),
        policy=jnp.array([0.0, 0.0, 1.0, 1.0], dtype=dtype),
        value=jnp.array([0.0, base + gap, base, base + 1.0], dtype=dtype),
        marginal=jnp.array([7.0, 7.0, 1.0, 1.0], dtype=dtype),
        segment_id=jnp.array([0.0, 0.0, 1.0, 1.0], dtype=dtype),
        x_query=jnp.array(1.0, dtype=dtype),
        segment_block_size=block_size,
    )
    assert float(value) == ending, "the winner's own stored value is published"
    assert np.isclose(float(policy), 0.0), "the strictly higher segment A must win"
    assert np.isclose(float(marginal), 7.0), "A's marginal must be published"


@pytest.mark.parametrize("block_size", [0, 1, 2, 3])
def test_common_value_translation_does_not_change_a_strict_winner(
    block_size: int,
) -> None:
    """Adding a constant to every branch value cannot flip a strict winner.

    Segment A ends at the shared node ``q=1`` with a strict float32 gap of
    ``1e-5`` over the right-extending segment B. A must win both before and
    after adding 1.0 to every value.
    """
    dtype = jnp.float32
    gap = 1.0e-5

    def selected_policy(translation: float) -> float:
        _, policy, _ = envelope_at_query(
            endog_grid=jnp.asarray([0.0, 1.0, 1.0, 2.0], dtype=dtype),
            policy=jnp.asarray([0.0, 0.0, 1.0, 1.0], dtype=dtype),
            value=jnp.asarray(
                [translation, translation + gap, translation, translation + 1.0],
                dtype=dtype,
            ),
            marginal=jnp.asarray([gap, gap, 1.0, 1.0], dtype=dtype),
            segment_id=jnp.asarray([0.0, 0.0, 1.0, 1.0], dtype=dtype),
            x_query=jnp.asarray([1.0], dtype=dtype),
            segment_block_size=block_size,
        )
        return float(policy[0])

    assert selected_policy(0.0) == 0.0
    assert selected_policy(1.0) == 0.0


@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("block_size", [0, 2, 3])
def test_node_event_selection_matches_the_exact_oracle_across_scales(
    *, order: str, block_size: int
) -> None:
    """Node events resolve by exact comparison across dtypes and scales.

    Two branches share the node ``q=1``: the ending branch carries
    ``base + multiple*ULP(base)`` there (policy 0), the right-extending branch
    carries ``base`` (policy 1). For every dtype/scale/gap-multiple/branch-order/
    block-size combination the backend must agree with the exact host oracle at
    ``tol=0``: any strict represented gap (``multiple >= 1``) selects the higher
    ending branch; only the exact stored tie (``multiple == 0``) resolves
    right-continuously to the extending branch. This compact grid pins the
    class; the full battery runs 800 cases.
    """
    # The dtypes are looped over inside the body rather than parametrized, so the
    # float64 scales cannot be marked; they are dropped instead when the suite runs
    # at `--precision=32`, where requesting float64 truncates and warns. `checked`
    # below is what keeps that from shrinking the battery silently.
    configs = {np.float32: [1.0, 1.0e6]}
    if X64_ENABLED:
        configs[np.float64] = [1.0, 1.0e12]
    multiples = [0, 1, 16, 256]
    checked = 0
    for dtype, bases in configs.items():
        for base in bases:
            ulp = float(np.spacing(np.asarray(base, dtype=dtype)))
            for multiple in multiples:
                gap = multiple * ulp
                if order == "AB":
                    grid = [0.0, 1.0, 1.0, 2.0]
                    value = [base, base + gap, base, base + 1.0]
                    policy = [0.0, 0.0, 1.0, 1.0]
                    segment = [0.0, 0.0, 1.0, 1.0]
                else:
                    grid = [1.0, 2.0, 0.0, 1.0]
                    value = [base, base + 1.0, base, base + gap]
                    policy = [1.0, 1.0, 0.0, 0.0]
                    segment = [1.0, 1.0, 0.0, 0.0]
                host = {
                    "endog_grid": np.asarray(grid, dtype=dtype),
                    "value": np.asarray(value, dtype=dtype),
                    "policy": np.asarray(policy, dtype=dtype),
                    "segment_id": np.asarray(segment, dtype=dtype),
                }
                got_value, got_policy, _ = envelope_at_query(
                    endog_grid=jnp.asarray(host["endog_grid"]),
                    value=jnp.asarray(host["value"]),
                    policy=jnp.asarray(host["policy"]),
                    segment_id=jnp.asarray(host["segment_id"]),
                    marginal=jnp.zeros(4, dtype=dtype),
                    x_query=jnp.asarray([1.0], dtype=dtype),
                    segment_block_size=block_size,
                )
                oracle_value, oracle_policy, _ = exact_envelope(
                    **host, x_query=np.asarray([1.0], dtype=dtype), tol=0.0
                )
                context = f"{np.dtype(dtype)} base={base} multiple={multiple}"
                assert float(got_policy[0]) == float(oracle_policy[0]), context
                assert float(got_value[0]) == float(oracle_value[0]), context
                checked += 1

    expected = len(multiples) * sum(len(bases) for bases in configs.values())
    assert checked == expected, (
        f"the battery ran {checked} of {expected} cases; a grid that quietly "
        "shrinks reports the same green as one that covers everything"
    )


@pytest.mark.parametrize("dtype", _JNP_DTYPES)
@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("block_size", [0, 2])
def test_one_ulp_interior_gap_resolves_to_the_higher_branch(
    *, dtype: DTypeLike, order: str, block_size: int
) -> None:
    """The compensated interior evaluation certifies even a one-ULP gap.

    Branch H sits exactly one ULP above branch L at both stored endpoints of the
    shared span ``[0, 2]``, so the true piecewise-linear gap at any interior
    query is approximately one ULP and strictly positive. The double-double
    interior evaluation carries each candidate to O(eps^2) relative accuracy,
    so H must win in both branch orders and both execution paths.
    """
    lo0 = np.asarray(1.0, dtype=dtype)
    lo1 = np.asarray(3.0, dtype=dtype)
    hi0 = np.asarray(np.nextafter(lo0, np.inf), dtype=dtype)
    hi1 = np.asarray(np.nextafter(lo1, np.inf), dtype=dtype)
    if order == "AB":
        value = [hi0, hi1, lo0, lo1]
        policy = [2.0, 2.0, 1.0, 1.0]
        segment = [0.0, 0.0, 1.0, 1.0]
    else:
        value = [lo0, lo1, hi0, hi1]
        policy = [1.0, 1.0, 2.0, 2.0]
        segment = [1.0, 1.0, 0.0, 0.0]
    _, got_policy, _ = envelope_at_query(
        endog_grid=jnp.asarray([0.0, 2.0, 0.0, 2.0], dtype=dtype),
        policy=jnp.asarray(policy, dtype=dtype),
        value=jnp.asarray(value, dtype=dtype),
        marginal=jnp.asarray([1.0, 1.0, 1.0, 1.0], dtype=dtype),
        segment_id=jnp.asarray(segment, dtype=dtype),
        x_query=jnp.asarray([1.234567], dtype=dtype),
        segment_block_size=block_size,
    )
    assert float(got_policy[0]) == 2.0, "the one-ULP-higher branch must win"


@pytest.mark.parametrize("dtype", _JNP_DTYPES)
@pytest.mark.parametrize("block_size", [0, 1, 2, 3])
def test_near_equal_slope_tie_picks_the_larger_slope_branch(
    *, dtype: DTypeLike, block_size: int
) -> None:
    """A value tie between two branches with near-equal slopes must resolve to the
    larger-slope branch in BOTH the dense and blocked paths.

    The two genuinely distinct slopes share the same rounded scalar key
    ``arctan(slope)/pi + right_available`` in float32. Direct native-precision
    slope comparison must therefore decide the tie.

    Both segments span ``[1, 2]`` and cross to ~0 at ``q=1.5``; segment A (policy
    20) carries the SMALLER slope, segment B (policy 10) the LARGER. Right-continuity
    publishes B.
    """
    s_small = np.asarray(3.06852285802961e-07, dtype=dtype)
    s_large = np.asarray(3.0687496632708644e-07, dtype=dtype)
    half = np.asarray(0.5, dtype=dtype)
    _value, policy, marginal = envelope_at_query(
        endog_grid=jnp.array([1.0, 2.0, 1.0, 2.0], dtype=dtype),
        policy=jnp.array([20.0, 20.0, 10.0, 10.0], dtype=dtype),
        value=jnp.array(
            [-s_small * half, s_small * half, -s_large * half, s_large * half],
            dtype=dtype,
        ),
        marginal=jnp.array([200.0, 200.0, 100.0, 100.0], dtype=dtype),
        segment_id=jnp.array([0.0, 0.0, 1.0, 1.0], dtype=dtype),
        x_query=jnp.array([1.5], dtype=dtype),
        segment_block_size=block_size,
    )
    assert np.isclose(float(policy[0]), 10.0), "larger-slope branch B must win"
    assert np.isclose(float(marginal[0]), 100.0), "B's marginal must be published"

    # DC-3 counterpart: a genuine advantage on the SMALLER-slope branch A breaks
    # the exact tie — A then strictly dominates and wins in every path.
    adv = np.asarray(1e-4, dtype=dtype)
    _, policy_dc3, _ = envelope_at_query(
        endog_grid=jnp.array([1.0, 2.0, 1.0, 2.0], dtype=dtype),
        policy=jnp.array([20.0, 20.0, 10.0, 10.0], dtype=dtype),
        value=jnp.array(
            [
                -s_small * half + adv,
                s_small * half + adv,
                -s_large * half,
                s_large * half,
            ],
            dtype=dtype,
        ),
        marginal=jnp.array([200.0, 200.0, 100.0, 100.0], dtype=dtype),
        segment_id=jnp.array([0.0, 0.0, 1.0, 1.0], dtype=dtype),
        x_query=jnp.array([1.5], dtype=dtype),
        segment_block_size=block_size,
    )
    assert np.isclose(float(policy_dc3[0]), 20.0), (
        "a genuine off-node advantage must not be swallowed by the tie band"
    )


def test_query_outside_all_branches_is_nan() -> None:
    """A query beyond every branch's support yields NaN value/policy/marginal."""
    got_value, got_policy, got_marginal = envelope_at_query(
        endog_grid=jnp.array([1.0, 2.0]),
        policy=jnp.array([0.5, 1.0]),
        value=jnp.array([1.0, 2.0]),
        marginal=jnp.array([1.0, 1.0]),
        segment_id=jnp.array([0.0, 0.0]),
        x_query=jnp.array([0.0, 5.0]),
    )
    assert bool(np.isnan(np.asarray(got_value)).all())
    assert bool(np.isnan(np.asarray(got_policy)).all())
    assert bool(np.isnan(np.asarray(got_marginal)).all())


def test_lone_candidate_wins_at_its_own_abscissa() -> None:
    """A branch holding a single candidate is visible where a query lands on it.

    Segment 1 carries one point at `R=1` worth `5.0`; segment 0 spans `[0, 2]` and
    is worth only `1.0` there. With no consecutive same-segment neighbour the lone
    point brackets nothing but itself, and a read at its own abscissa must publish
    its value and policy rather than collapsing onto the lower two-point branch.
    """
    value, policy, _marginal = envelope_at_query(
        endog_grid=jnp.array([0.0, 2.0, 1.0]),
        policy=jnp.array([1.0, 1.0, 9.0]),
        value=jnp.array([0.0, 2.0, 5.0]),
        marginal=jnp.array([1.0, 1.0, 1.0]),
        segment_id=jnp.array([0.0, 0.0, 1.0]),
        x_query=jnp.array(1.0),
    )
    assert np.isclose(float(value), 5.0)
    assert np.isclose(float(policy), 9.0)


def test_lone_candidate_does_not_displace_a_right_extending_chain() -> None:
    """Where a multi-point branch continues right of the query, it still wins a tie.

    Segment 0 spans `[0, 2]` and segment 1 holds one point at `R=1` with exactly
    segment 0's value there. The self-bracket is zero-width, so the right-continuous
    tie-break keeps segment 0's policy.
    """
    value, policy, _marginal = envelope_at_query(
        endog_grid=jnp.array([0.0, 2.0, 1.0]),
        policy=jnp.array([1.0, 1.0, 9.0]),
        value=jnp.array([0.0, 2.0, 1.0]),
        marginal=jnp.array([1.0, 1.0, 1.0]),
        segment_id=jnp.array([0.0, 0.0, 1.0]),
        x_query=jnp.array(1.0),
    )
    assert np.isclose(float(value), 1.0)
    assert np.isclose(float(policy), 1.0)


@pytest.mark.parametrize("dtype", _JNP_DTYPES)
@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("block_size", [0, 1, 2, 3])
@pytest.mark.parametrize("denominator", [3, 5, 7, 9, 11, 13, 17, 31, 63, 127])
def test_exact_interior_tie_takes_the_right_continuous_branch(
    *, dtype: DTypeLike, order: str, block_size: int, denominator: int
) -> None:
    """A TRUE interior tie must be recognised as a tie, not as a strict win.

    Branch A runs `(0, 0) -> (d, 1)` and branch B runs `(-1, 1) -> (2d-1, 2-d)`.
    At the interior query `q = 1` both attain exactly `1/d` — the values are
    equal as rationals, not merely close — while A's right-hand slope `+1/d`
    exceeds B's `(1-d)/2d`. The documented rule therefore requires A's policy
    and marginal.

    `1/d` is not representable, so each branch's double-double pair carries a
    low word that depends on how ITS segment is parameterized: the two low
    words differ even though the exact values coincide. Ordering candidates
    lexicographically on `(hi, lo)` would therefore misclassify the tie. The
    expected policy and marginal require an exact comparison.
    """
    end = np.asarray(denominator, dtype=dtype).item()
    far = np.asarray(2 * denominator - 1, dtype=dtype).item()
    tail = np.asarray(2 - denominator, dtype=dtype).item()
    branch_a = ([0.0, end], [0.0, 1.0], 0.0, 10.0)
    branch_b = ([-1.0, far], [1.0, tail], 1.0, 20.0)
    first, second = (branch_a, branch_b) if order == "AB" else (branch_b, branch_a)
    labels = [0.0, 0.0, 1.0, 1.0]
    got_value, got_policy, got_marginal = envelope_at_query(
        endog_grid=jnp.asarray(first[0] + second[0], dtype=dtype),
        policy=jnp.asarray([first[2]] * 2 + [second[2]] * 2, dtype=dtype),
        value=jnp.asarray(first[1] + second[1], dtype=dtype),
        marginal=jnp.asarray([first[3]] * 2 + [second[3]] * 2, dtype=dtype),
        segment_id=jnp.asarray(labels, dtype=dtype),
        x_query=jnp.asarray([1.0], dtype=dtype),
        segment_block_size=block_size,
    )
    context = f"{np.dtype(dtype)} order={order} block={block_size} d={denominator}"
    assert float(got_policy[0]) == 0.0, context
    assert float(got_marginal[0]) == 10.0, context
    # The tie means the published level is the shared value either way; it is
    # the branch attribution that the exact comparison fixes.
    assert float(got_value[0]) == pytest.approx(1.0 / denominator, rel=1e-6), context


def _slope_collision_pairs(
    *,
    dtype: type[np.float32 | np.float64],
    seed: int,
    target: float = 1.0 / 3.0,
    draws: int = 40_000,
    want: int = 3,
) -> list[tuple[tuple[Fraction, float, float], ...]]:
    """Segment pairs whose exact slopes differ but whose `fl(rise/run)` keys agree.

    Each candidate segment runs from the shared node `(1, 0)` to `(x1, rise)`. The
    exact slope is the rational `rise / (x1 - 1)` read off the STORED floats; the
    native key is the working-dtype division the selector used to compute. Drawing
    the run over a wide exponent range makes distinct rationals collapse onto one
    key routinely — the returned pairs are `(lower_exact, higher_exact)`.
    """
    rng = np.random.default_rng(seed)
    span = 12 if dtype is np.float32 else 24
    runs = np.asarray(
        rng.uniform(0.5, 2.0, size=draws) * 2.0 ** rng.integers(-span, span + 1, draws),
        dtype=dtype,
    )
    x1 = np.asarray(dtype(1.0) + runs, dtype=dtype)
    run = np.asarray(x1 - dtype(1.0), dtype=dtype)
    rise = np.asarray(dtype(target) * run, dtype=dtype)
    keep = np.isfinite(x1) & np.isfinite(rise) & (run > 0)
    x1, run, rise = x1[keep], run[keep], rise[keep]

    seen, pairs = {}, []
    keys = np.asarray(rise / run, dtype=dtype)
    for node, height, key in zip(x1, rise, keys, strict=True):
        exact = Fraction(float(height)) / (Fraction(float(node)) - Fraction(1))
        previous = seen.setdefault(float(key), (exact, float(node), float(height)))
        if previous[0] == exact:
            continue
        pairs.append(
            tuple(
                sorted(
                    (previous, (exact, float(node), float(height))), key=lambda p: p[0]
                )
            )
        )
        if len(pairs) == want:
            break
    if len(pairs) < want:  # the generator, not the selector, has failed
        raise AssertionError(f"only {len(pairs)} slope collisions for {dtype}")
    return pairs


_SLOPE_COLLISIONS: dict[
    type[np.float32 | np.float64], list[tuple[tuple[Fraction, float, float], ...]]
] = {
    np.float32: _slope_collision_pairs(dtype=np.float32, seed=20260728),
    np.float64: _slope_collision_pairs(dtype=np.float64, seed=20260764),
}


@pytest.mark.parametrize("dtype", _NP_DTYPES)
@pytest.mark.parametrize("case", [0, 1, 2])
@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("block_size", [0, 2, 3])
def test_exact_value_tie_orders_by_exact_slope_not_the_rounded_key(
    *, dtype: type[np.float32 | np.float64], case: int, order: str, block_size: int
) -> None:
    """An exact VALUE tie must be broken by the exact slope, not a rounded key.

    Both branches leave the stored node `(1, 0)`,
    so the values are exactly tied and right-continuity decides — and the rule is
    "larger value-slope, then earliest candidate". The selector computed that
    slope as `fl((v1 - v0) / (x1 - x0))`, and two strictly ordered exact slopes
    can share one such float. `argmax` then fell through to candidate order, so a
    pure branch permutation flipped the published policy and marginal. The level
    is exactly zero either way; it is the attribution that is wrong, and the
    marginal it publishes feeds the parent Euler inversion.

    The lower-exact-slope branch carries policy 0, the higher policy 1. Only the
    higher may win, in every dtype, order and block layout.
    """
    (_, low_node, low_rise), (_, high_node, high_rise) = _SLOPE_COLLISIONS[dtype][case]
    one = dtype(1.0)
    # A probe that proves a negative must show it CAN fail: assert the keys really
    # do collide here, or the test would pass by never posing the question.
    low_key = dtype(dtype(low_rise) / dtype(dtype(low_node) - one))
    high_key = dtype(dtype(high_rise) / dtype(dtype(high_node) - one))
    assert low_key == high_key, "the two branches must share one rounded slope key"

    lower = ([1.0, low_node], [0.0, low_rise], 0.0, 10.0)
    higher = ([1.0, high_node], [0.0, high_rise], 1.0, 20.0)
    first, second = (lower, higher) if order == "AB" else (higher, lower)
    got_value, got_policy, got_marginal = envelope_at_query(
        endog_grid=jnp.asarray(first[0] + second[0], dtype=dtype),
        policy=jnp.asarray([first[2]] * 2 + [second[2]] * 2, dtype=dtype),
        value=jnp.asarray(first[1] + second[1], dtype=dtype),
        marginal=jnp.asarray([first[3]] * 2 + [second[3]] * 2, dtype=dtype),
        segment_id=jnp.asarray([0.0, 0.0, 1.0, 1.0], dtype=dtype),
        x_query=jnp.asarray([1.0], dtype=dtype),
        segment_block_size=block_size,
    )
    context = f"{np.dtype(dtype)} order={order} block={block_size} case={case}"
    assert float(got_value[0]) == 0.0, context
    assert float(got_policy[0]) == 1.0, context
    assert float(got_marginal[0]) == 20.0, context


@pytest.mark.parametrize("dtype", _JNP_DTYPES)
@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("block_size", [0, 2, 3])
def test_exactly_equal_slopes_fall_back_to_the_earliest_candidate(
    *, dtype: DTypeLike, order: str, block_size: int
) -> None:
    """Candidate order decides only when the exact slopes are genuinely equal.

    The counterpart to the collision test above: branches `(1, 0) -> (4, 1)` and
    `(1, 0) -> (7, 2)` have the SAME exact slope `1/3` and the same exact value
    at the shared node, so no comparison can separate them and the documented
    fallback — earliest candidate — applies. This pins the other side of the
    predicate: an exact selector must not manufacture an order here either, so
    whichever branch is listed first wins.
    """
    lead = ([1.0, 4.0], [0.0, 1.0], 0.0, 10.0)
    trail = ([1.0, 7.0], [0.0, 2.0], 1.0, 20.0)
    first, second = (lead, trail) if order == "AB" else (trail, lead)
    _value, got_policy, got_marginal = envelope_at_query(
        endog_grid=jnp.asarray(first[0] + second[0], dtype=dtype),
        policy=jnp.asarray([first[2]] * 2 + [second[2]] * 2, dtype=dtype),
        value=jnp.asarray(first[1] + second[1], dtype=dtype),
        marginal=jnp.asarray([first[3]] * 2 + [second[3]] * 2, dtype=dtype),
        segment_id=jnp.asarray([0.0, 0.0, 1.0, 1.0], dtype=dtype),
        x_query=jnp.asarray([1.0], dtype=dtype),
        segment_block_size=block_size,
    )
    context = f"{np.dtype(dtype)} order={order} block={block_size}"
    assert float(got_policy[0]) == first[2], context
    assert float(got_marginal[0]) == first[3], context


@pytest.mark.parametrize("dtype", _NP_DTYPES)
@pytest.mark.parametrize("case", [0, 1, 2])
@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("block_size", [0, 2, 3])
def test_interior_exact_tie_also_orders_by_exact_slope(
    *, dtype: type[np.float32 | np.float64], case: int, order: str, block_size: int
) -> None:
    """The colliding-key class at a STRICTLY INTERIOR query, not just at a node.

    The audit witness put the tie on a stored node, where the value comparison
    short-circuits to the stored floats. Interior queries reach the tie through
    the interpolated double-double path instead, so the two routes deserve
    separate evidence even though they share one slope comparator.

    Each segment is `(-run, -rise) -> (run, rise)`, which passes exactly through
    the origin: both endpoints are the stored floats of the collision pair
    negated, so nothing rounds. The query `q = 0` is interior to both segments
    and both values there are exactly zero — a true interior tie whose slopes are
    strictly ordered as rationals yet share one `fl(rise/run)` key. Only the
    larger exact slope may win.
    """
    (_, low_node, low_rise), (_, high_node, high_rise) = _SLOPE_COLLISIONS[dtype][case]
    one = dtype(1.0)
    low_run, high_run = dtype(low_node) - one, dtype(high_node) - one
    low_rise, high_rise = dtype(low_rise), dtype(high_rise)

    def native_key(*, rise: np.floating, run: np.floating) -> np.floating:
        """Exactly what the selector computes: `fl((v1 - v0) / (x1 - x0))`."""
        return dtype(dtype(rise - -rise) / dtype(run - -run))

    assert native_key(rise=low_rise, run=low_run) == native_key(
        rise=high_rise, run=high_run
    ), "the two branches must share one rounded slope key"

    lower = ([-low_run, low_run], [-low_rise, low_rise], 0.0, 10.0)
    higher = ([-high_run, high_run], [-high_rise, high_rise], 1.0, 20.0)
    first, second = (lower, higher) if order == "AB" else (higher, lower)
    got_value, got_policy, got_marginal = envelope_at_query(
        endog_grid=jnp.asarray(first[0] + second[0], dtype=dtype),
        policy=jnp.asarray([first[2]] * 2 + [second[2]] * 2, dtype=dtype),
        value=jnp.asarray(first[1] + second[1], dtype=dtype),
        marginal=jnp.asarray([first[3]] * 2 + [second[3]] * 2, dtype=dtype),
        segment_id=jnp.asarray([0.0, 0.0, 1.0, 1.0], dtype=dtype),
        x_query=jnp.asarray([0.0], dtype=dtype),
        segment_block_size=block_size,
    )
    context = f"{np.dtype(dtype)} order={order} block={block_size} case={case}"
    assert float(got_value[0]) == 0.0, context
    assert float(got_policy[0]) == 1.0, context
    assert float(got_marginal[0]) == 20.0, context


# Operand magnitude above which Dekker's TwoProd splitting itself overflows: the
# split multiplies by `2**s + 1`, so it needs `|a| < 2**(emax - s)`. These are the
# thresholds the selector must respect; a scale test that stays below them does
# not exercise splitting overflow.
_SPLIT_OVERFLOW_EXPONENT: dict[type[np.float32 | np.float64], int] = {
    np.float32: 127 - 12,
    np.float64: 1023 - 27,
}


def _rescaling_exponents(
    *, entries: Sequence[np.floating], dtype: type[np.float32 | np.float64]
) -> list[int]:
    """Power-of-two exponents keeping every entry finite normal, spanning the range.

    Derived from the case's own magnitudes rather than hardcoded, so the ladder
    stretches to the true representable limits for whatever collision pair the
    generator produced instead of to a constant someone picked once.
    """
    info = np.finfo(dtype)
    magnitudes = [abs(float(x)) for x in entries if float(x) != 0.0]
    top = int(np.frexp(max(magnitudes))[1])
    bottom = int(np.frexp(min(magnitudes))[1])
    highest = int(info.maxexp) - 1 - top
    lowest = int(info.minexp) + 1 - bottom
    span = highest - lowest
    return sorted({lowest, lowest + span // 4, 0, highest - span // 4, highest})


@pytest.mark.parametrize("dtype", _NP_DTYPES)
@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("block_size", [0, 3])
def test_selection_survives_a_power_of_two_rescaling_of_the_whole_model(
    *, dtype: type[np.float32 | np.float64], order: str, block_size: int
) -> None:
    """Choosing a unit must not choose a policy.

    Multiplying every grid and value coordinate by one positive power of two is
    a change of units: exact in binary floating point, and it leaves the value
    ordering and every slope ordering algebraically untouched, so the published
    policy and marginal must be identical.

    The ladder is derived per case from the representable range, so it reaches
    the real limits, and the test asserts IN-LINE that its top rung crosses the
    splitting threshold. Without that check a green result would only say the
    scales happened to be comfortable.
    """
    (_, low_node, low_rise), (_, high_node, high_rise) = _SLOPE_COLLISIONS[dtype][0]
    one = dtype(1.0)
    low_run, high_run = dtype(low_node) - one, dtype(high_node) - one
    low_rise, high_rise = dtype(low_rise), dtype(high_rise)
    base = [low_run, high_run, low_rise, high_rise]

    exponents = _rescaling_exponents(entries=base, dtype=dtype)
    reached = max(int(np.frexp(abs(float(x)))[1]) for x in base) + max(exponents)
    assert reached > _SPLIT_OVERFLOW_EXPONENT[dtype], (
        f"the ladder tops out at 2**{reached}, below the "
        f"2**{_SPLIT_OVERFLOW_EXPONENT[dtype]} splitting edge, so it could not "
        "have caught a splitting-overflow defect"
    )

    tiny = np.finfo(dtype).tiny
    for exponent in exponents:
        scale = dtype(np.ldexp(1.0, exponent))
        lr, hr = dtype(low_run * scale), dtype(high_run * scale)
        lv, hv = dtype(low_rise * scale), dtype(high_rise * scale)
        assert all(np.isfinite(v) and abs(v) >= tiny for v in (lr, hr, lv, hv)), (
            f"rescaled input left the finite-normal range at 2**{exponent}"
        )
        # Rescaling is exact, so the exact slope order is the SAME order.
        assert (Fraction(float(hv)) / Fraction(float(hr))) > (
            Fraction(float(lv)) / Fraction(float(lr))
        )

        lower = ([-lr, lr], [-lv, lv], 0.0, 10.0)
        higher = ([-hr, hr], [-hv, hv], 1.0, 20.0)
        first, second = (lower, higher) if order == "AB" else (higher, lower)
        got_value, got_policy, got_marginal = envelope_at_query(
            endog_grid=jnp.asarray(first[0] + second[0], dtype=dtype),
            policy=jnp.asarray([first[2]] * 2 + [second[2]] * 2, dtype=dtype),
            value=jnp.asarray(first[1] + second[1], dtype=dtype),
            marginal=jnp.asarray([first[3]] * 2 + [second[3]] * 2, dtype=dtype),
            segment_id=jnp.asarray([0.0, 0.0, 1.0, 1.0], dtype=dtype),
            x_query=jnp.asarray([0.0], dtype=dtype),
            segment_block_size=block_size,
        )
        context = f"{np.dtype(dtype)} order={order} block={block_size} 2**{exponent}"
        assert float(got_value[0]) == 0.0, context
        assert float(got_policy[0]) == 1.0, context
        assert float(got_marginal[0]) == 20.0, context


def _far_segment_exponents(dtype: type[np.float32 | np.float64]) -> list[int]:
    """Exponents for a remote segment that stay finite normal, spanning the range.

    Includes the top of the range deliberately: that is where a whole-array
    normalization does its damage, and a ladder that stops short of it cannot
    detect the defect at all.
    """
    info = np.finfo(dtype)
    return [int(info.minexp) + 4, -60, 0, 23, int(info.maxexp) - 2]


@pytest.mark.parametrize("dtype", _NP_DTYPES)
@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("block_size", [0, 3])
@pytest.mark.parametrize("far_first", [False, True])
def test_a_non_bracketing_segment_cannot_change_the_local_envelope(
    *,
    dtype: type[np.float32 | np.float64],
    order: str,
    block_size: int,
    far_first: bool,
) -> None:
    """A candidate that cannot bracket the query is mathematically irrelevant.

    Candidate-local framing prevents a remote segment's scale from coalescing
    adjacent local floats. Inserting the non-bracketing segment must change
    neither the selected branch nor any published channel.
    """
    info = np.finfo(dtype)
    one = dtype(1)
    adjacent = np.nextafter(one, dtype(np.inf), dtype=dtype)
    # The strict local ordering the selector must preserve, as exact rationals.
    assert Fraction(float(adjacent)) > Fraction(float(one))

    query = 0.5
    far_bounds = [10.0, 11.0]
    lower = ([0.0, 1.0], [one, one], 1.0, 10.0)
    higher = ([0.0, 1.0], [adjacent, adjacent], 0.0, 20.0)
    local = [lower, higher] if order == "AB" else [higher, lower]

    for exponent in _far_segment_exponents(dtype):
        far_value = dtype(-np.ldexp(1.0, exponent))
        # The far segment must itself be finite normal, or the witness is about
        # non-representable input rather than about the normalization.
        assert np.isfinite(far_value)
        assert abs(far_value) >= info.tiny
        far = (far_bounds, [far_value, far_value], 9.0, 9.0)
        # It cannot bracket the query, so it cannot affect the answer there.
        assert not far_bounds[0] <= query <= far_bounds[1]

        rows = [far, *local] if far_first else [*local, far]
        grid, value, policy, marginal, segment_id = [], [], [], [], []
        for sid, (g, v, p, m) in enumerate(rows):
            grid += g
            value += list(v)
            policy += [p] * 2
            marginal += [m] * 2
            segment_id += [float(sid)] * 2

        got_value, got_policy, got_marginal = envelope_at_query(
            endog_grid=jnp.asarray(grid, dtype=dtype),
            policy=jnp.asarray(policy, dtype=dtype),
            value=jnp.asarray(value, dtype=dtype),
            marginal=jnp.asarray(marginal, dtype=dtype),
            segment_id=jnp.asarray(segment_id, dtype=dtype),
            x_query=jnp.asarray([query], dtype=dtype),
            segment_block_size=block_size,
        )
        context = (
            f"{np.dtype(dtype)} order={order} block={block_size} "
            f"far_first={far_first} far=2**{exponent}"
        )
        assert float(got_value[0]) == float(adjacent), context
        assert float(got_policy[0]) == 0.0, context
        assert float(got_marginal[0]) == 20.0, context


def _slope_overflow_cases(
    dtype: type[np.float32 | np.float64],
) -> list[tuple[int, int]]:
    """(value_exponent, width_exponent) pairs whose rounded slope is not finite.

    Derived from the representable range rather than pinned: the screen key is
    `Δvalue / Δgrid`, so the condition is `value_exp - width_exp > maxexp`. Each
    pair is checked in-line below, so a case that stops overflowing fails loud
    instead of quietly testing nothing.
    """
    maxexp = int(np.finfo(dtype).maxexp)
    minexp = int(np.finfo(dtype).minexp)
    cases = []
    for width_exp in (minexp + 64, minexp + 40, minexp + 8, -6):
        # Overflow needs `value_exp - width_exp > maxexp`; +6 clears it with
        # margin, and the cap keeps the value itself finite normal.
        value_exp = min(maxexp - 2, maxexp + width_exp + 6)
        if value_exp - width_exp > maxexp:
            cases.append((value_exp, width_exp))
    # A generator that silently produced nothing would make the test vacuous.
    assert cases
    return cases


@pytest.mark.parametrize("dtype", _NP_DTYPES)
@pytest.mark.parametrize("block_size", [0, 3])
def test_an_overflowing_slope_screen_defers_to_the_exact_comparison(
    *, dtype: type[np.float32 | np.float64], block_size: int
) -> None:
    """An overflowing rounded slope must defer to exact ownership.

    A large value gap over a small grid width can overflow the working-format
    slope while every stored input remains finite. The live owner kernel must
    still decide from exact stored operands rather than candidate order.

    The value is tied either way, so policy and marginal directly witness that
    the answer does not depend on branch order.
    """
    for value_exp, width_exp in _slope_overflow_cases(dtype):
        width = dtype(np.ldexp(1.0, width_exp))
        big = dtype(np.ldexp(1.0, value_exp))
        taller = np.nextafter(big, dtype(np.inf))
        # Both candidates are finite normal as STORED ...
        assert np.isfinite(big)
        assert np.isfinite(taller)
        assert abs(width) >= np.finfo(dtype).tiny
        # ... while the screen key they produce is not. The overflow is the
        # point of the case, so it is not a warning worth emitting.
        with np.errstate(over="ignore"):
            assert not np.isfinite(big / width)
        # and the two slopes are strictly ordered as exact rationals.
        assert Fraction(float(taller)) / Fraction(float(width)) > Fraction(
            float(big)
        ) / Fraction(float(width))

        a = ([0.0, float(width)], [dtype(0.0), big], 1.0, 10.0)
        b = ([0.0, float(width)], [dtype(0.0), taller], 2.0, 20.0)

        seen = {}
        for order in ("AB", "BA"):
            rows = [a, b] if order == "AB" else [b, a]
            grid, value, policy, marginal, segment_id = [], [], [], [], []
            for sid, (g, v, p, m) in enumerate(rows):
                grid += g
                value += list(v)
                policy += [p] * 2
                marginal += [m] * 2
                segment_id += [float(sid)] * 2
            got = envelope_at_query(
                endog_grid=jnp.asarray(grid, dtype=dtype),
                policy=jnp.asarray(policy, dtype=dtype),
                value=jnp.asarray(value, dtype=dtype),
                marginal=jnp.asarray(marginal, dtype=dtype),
                segment_id=jnp.asarray(segment_id, dtype=dtype),
                x_query=jnp.asarray([0.0], dtype=dtype),
                segment_block_size=block_size,
            )
            seen[order] = tuple(float(x[0]) for x in got)

        context = (
            f"{np.dtype(dtype)} block={block_size} "
            f"value=2**{value_exp} width=2**{width_exp}"
        )
        assert seen["AB"] == seen["BA"], context
        # The strictly steeper candidate wins, in both orders.
        assert seen["AB"][1] == 2.0, context
        assert seen["AB"][2] == 20.0, context


def _smallest_scale_case(
    dtype: type[np.float32 | np.float64],
) -> tuple[np.floating, np.floating, np.floating]:
    """A bracketing segment whose own WIDTH sits at the bottom of the range.

    `x0 = tiny`, `q = 1.5*tiny`, `x1 = 2*tiny` -- three distinct finite NORMAL
    floats whose differences are SUBNORMAL. That is the point of the case: XLA
    flushes subnormals to zero, so `q - x0` computed on the raw operands comes
    back exactly `0.0` and the interpolant collapses onto its left value.
    """
    tiny = np.finfo(dtype).tiny
    x0, q, x1 = dtype(tiny), dtype(1.5 * tiny), dtype(2.0 * tiny)
    assert x0 < q < x1, "the query must be strictly interior"
    for name, value in (("x0", x0), ("q", q), ("x1", x1)):
        assert abs(value) >= tiny, f"{name} must be finite NORMAL"
    # The reachability condition, asserted so the case cannot quietly stop
    # exercising the mechanism it exists for.
    assert 0 < abs(float(q) - float(x0)) < float(tiny), "the difference is subnormal"
    return x0, q, x1


@pytest.mark.parametrize("dtype", _NP_DTYPES)
@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("block_size", [0, 2, 3])
def test_a_segment_at_the_smallest_scale_keeps_its_interpolation_fraction(
    *, dtype: type[np.float32 | np.float64], order: str, block_size: int
) -> None:
    """A subnormal `q - x0` must not be flushed away before it is used.

    At the bottom of the range, the difference between two distinct normals can
    be subnormal and flush to zero. Framing must preserve the interpolation
    fraction without mapping distinct operands to the same working value.
    """
    x0, q, x1 = _smallest_scale_case(dtype)
    # Values, policies and marginals chosen so the exact answer at the midpoint
    # is 1.0 on all three channels, and a far competitor is strictly lower.
    local = ([float(x0), float(x1)], [dtype(0.0), dtype(2.0)], (0.0, 2.0), (1.0, 1.0))
    far = ([1.0, 1.5], [dtype(-100.0), dtype(-100.0)], (9.0, 9.0), (9.0, 9.0))
    rows = [local, far] if order == "AB" else [far, local]

    grid, value, policy, marginal, segment_id = [], [], [], [], []
    for sid, (g, v, p, m) in enumerate(rows):
        grid += g
        value += list(v)
        policy += list(p)
        marginal += list(m)
        segment_id += [float(sid)] * 2

    got_value, got_policy, got_marginal = envelope_at_query(
        endog_grid=jnp.asarray(grid, dtype=dtype),
        policy=jnp.asarray(policy, dtype=dtype),
        value=jnp.asarray(value, dtype=dtype),
        marginal=jnp.asarray(marginal, dtype=dtype),
        segment_id=jnp.asarray(segment_id, dtype=dtype),
        x_query=jnp.asarray([float(q)], dtype=dtype),
        segment_block_size=block_size,
    )
    context = f"{np.dtype(dtype)} order={order} block={block_size}"
    assert float(got_value[0]) == 1.0, context
    assert float(got_policy[0]) == 1.0, context
    assert float(got_marginal[0]) == 1.0, context


def _smallest_value_scale_case(
    dtype: type[np.float32 | np.float64],
) -> tuple[np.floating, np.floating]:
    """Two branches whose VALUES sit at the bottom of the range, on a unit grid.

    The grid axis is deliberately ordinary -- `[0, 1]` -- so nothing here can be
    blamed on grid arithmetic. Branch A rises by exactly one ULP across the
    segment, from `tiny` to `nextafter(tiny)`; branch B is constant at `tiny`.
    Every stored number is a finite NORMAL float.

    The mechanism: one ULP at `tiny` is the SMALLEST SUBNORMAL, so an interior
    fraction of it is below everything representable, and `r*d` flushes to zero
    unless the value operands are lifted first. A publishes `tiny`, ties B, and
    the strictly lower branch can take the policy and the marginal.

    Returns `(left_value, right_value)` for A; B is constant at `left_value`.
    """
    tiny = np.finfo(dtype).tiny
    lower = dtype(tiny)
    upper = np.nextafter(lower, dtype(np.inf), dtype=dtype)
    assert lower < upper, "the two endpoint values must be distinct floats"
    for name, value in (("lower", lower), ("upper", upper)):
        assert abs(value) >= tiny, f"{name} must be finite NORMAL"
    # The reachability condition. Asserting it here is what stops the case from
    # quietly degrading into an ordinary interpolation if `tiny` ever changes
    # meaning: the whole point is that the gap is NOT normal.
    gap = float(upper) - float(lower)
    assert 0 < gap < float(tiny), "the one-ULP value gap must be subnormal"
    return lower, upper


def _rounded_between(
    *,
    exact: Fraction,
    lower: np.floating,
    upper: np.floating,
    dtype: type[np.float32 | np.float64],
) -> np.floating:
    """Round `exact` (a `Fraction` in `[lower, upper]`) to nearest, ties to even.

    `lower` and `upper` are consecutive floats, so they are the only candidates
    and the rule reduces to comparing the two exact distances.
    """
    below = exact - Fraction(float(lower))
    above = Fraction(float(upper)) - exact
    assert below >= 0, "the exact value must not sit below the lower neighbour"
    assert above >= 0, "the exact value must not sit above the upper neighbour"
    if below != above:
        return dtype(lower) if below < above else dtype(upper)
    # Halfway: ties-to-even on the significand. `lower` is `tiny`, whose
    # significand is zero, hence even.
    return dtype(lower)


@pytest.mark.parametrize("dtype", _NP_DTYPES)
@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("block_size", [0, 2, 3])
@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.625, 0.75])
def test_a_one_ulp_value_gap_at_the_smallest_scale_reaches_the_published_value(
    *,
    dtype: type[np.float32 | np.float64],
    order: str,
    block_size: int,
    fraction: float,
) -> None:
    """A one-ULP endpoint gap must survive affine interpolation.

    The grid lift exists because differencing can lose a difference; the value
    lift exists because the increment `r*d` can be smaller than anything the
    format represents at that scale. Bounded intermediates alone do not preserve
    that increment.

    `fraction` sweeps both rounding directions on purpose. Above one half the
    correctly rounded value is A's upper endpoint, so the defect showed up in
    the LEVEL as well as the policy; at or below one half the correctly rounded
    value is A's lower endpoint, which B also publishes, so the level agrees
    either way and only the exact ordering separates them -- that cell tests the
    structural-exactness rule rather than the lift.
    """
    lower, upper = _smallest_value_scale_case(dtype)
    q = dtype(fraction)
    exact_a = Fraction(float(lower)) + Fraction(fraction) * (
        Fraction(float(upper)) - Fraction(float(lower))
    )
    assert exact_a > Fraction(float(lower)), "A must be STRICTLY above B at the query"
    expected_value = _rounded_between(
        exact=exact_a, lower=lower, upper=upper, dtype=dtype
    )

    rising = ([0.0, 1.0], [lower, upper], (1.0, 1.0), (20.0, 20.0))
    flat = ([0.0, 1.0], [lower, lower], (0.0, 0.0), (10.0, 10.0))
    rows = [rising, flat] if order == "AB" else [flat, rising]

    grid, value, policy, marginal, segment_id = [], [], [], [], []
    for sid, (g, v, p, m) in enumerate(rows):
        grid += g
        value += list(v)
        policy += list(p)
        marginal += list(m)
        segment_id += [float(sid)] * 2

    got_value, got_policy, got_marginal = envelope_at_query(
        endog_grid=jnp.asarray(grid, dtype=dtype),
        policy=jnp.asarray(policy, dtype=dtype),
        value=jnp.asarray(value, dtype=dtype),
        marginal=jnp.asarray(marginal, dtype=dtype),
        segment_id=jnp.asarray(segment_id, dtype=dtype),
        x_query=jnp.asarray([float(q)], dtype=dtype),
        segment_block_size=block_size,
    )
    context = f"{np.dtype(dtype)} order={order} block={block_size} r={fraction}"
    assert dtype(got_value[0]) == expected_value, context
    # The strictly higher branch owns the query, so its policy and marginal are
    # what must be published -- the channel the defect actually corrupted.
    assert float(got_policy[0]) == 1.0, context
    assert float(got_marginal[0]) == 20.0, context


@pytest.mark.parametrize("dtype", _NP_DTYPES)
@pytest.mark.parametrize("block_size", [0, 2])
def test_a_power_of_two_value_rescaling_cannot_change_the_winner(
    *, dtype: type[np.float32 | np.float64], block_size: int
) -> None:
    """Scaling every value by an exact power of two is an ordering isomorphism.

    Multiplying all four stored values by `2**k` leaves the exact comparison
    between the branches unchanged, so the published policy and marginal must be
    unchanged and the published value must scale by exactly the same factor.
    That is a property of the model, not of the arithmetic, which is what makes
    it the right acceptance statement for this class: no scale is privileged.

    The test asserts both the unit-scale and smallest-normal-scale results.
    """
    tiny = np.finfo(dtype).tiny
    results = {}
    for name, base in (("unit", dtype(1.0)), ("tiny", dtype(tiny))):
        lower = base
        upper = np.nextafter(lower, dtype(np.inf), dtype=dtype)
        got = envelope_at_query(
            endog_grid=jnp.asarray([0.0, 1.0, 0.0, 1.0], dtype=dtype),
            policy=jnp.asarray([1.0, 1.0, 0.0, 0.0], dtype=dtype),
            value=jnp.asarray([lower, upper, lower, lower], dtype=dtype),
            marginal=jnp.asarray([20.0, 20.0, 10.0, 10.0], dtype=dtype),
            segment_id=jnp.asarray([0.0, 0.0, 1.0, 1.0], dtype=dtype),
            x_query=jnp.asarray([0.75], dtype=dtype),
            segment_block_size=block_size,
        )
        results[name] = tuple(float(channel[0]) for channel in got)

    unit_value, unit_policy, unit_marginal = results["unit"]
    tiny_value, tiny_policy, tiny_marginal = results["tiny"]
    context = f"{np.dtype(dtype)} block={block_size} {results}"
    assert unit_policy == tiny_policy == 1.0, context
    assert unit_marginal == tiny_marginal == 20.0, context
    # The value is compared as a RATIO so the assertion is about invariance
    # rather than about either leg's absolute level, which the case above pins.
    assert tiny_value / float(tiny) == unit_value, context


def _wide_segment_case(
    dtype: type[np.float32 | np.float64],
) -> tuple[np.floating, np.floating, np.floating, np.floating, Fraction]:
    """A bracketing segment whose own endpoints span most of the exponent range.

    `x0 = 1`, `q = nextafter(1)`, `x1 = 2**(maxexp-2)` with values `(0, x1)`, so
    the exact interpolant at `q` is `(q-x0)/(x1-x0) * x1`, which is `eps` to
    within a rounding -- far above the competitor placed two binades below it.
    Every stored input is finite normal.
    """
    maxexp = int(np.finfo(dtype).maxexp)
    nmant = int(np.finfo(dtype).nmant)
    x0 = dtype(1.0)
    q = np.nextafter(x0, dtype(np.inf))
    x1 = dtype(np.ldexp(1.0, maxexp - 2))
    competitor = dtype(np.ldexp(1.0, -(nmant + 2)))
    exact = (
        (Fraction(float(q)) - Fraction(float(x0)))
        / (Fraction(float(x1)) - Fraction(float(x0)))
    ) * Fraction(float(x1))
    return x0, q, x1, competitor, exact


@pytest.mark.parametrize("dtype", _NP_DTYPES)
@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("block_size", [0, 2, 3])
def test_a_wide_segments_own_range_cannot_erase_its_interpolation_fraction(
    *, dtype: type[np.float32 | np.float64], order: str, block_size: int
) -> None:
    """`q - x0` must survive a segment whose own endpoints span many binades.

    Scaling `q` and `x0` before subtracting can map two
    distinct represented grid points onto the same float, after which `q - x0` is
    zero and no downstream exactness can rebuild it. Here the candidate exponent
    is set by its own far endpoint, so a candidate that is entirely relevant
    destroys its own interpolation fraction and collapses to its left value,
    handing value, policy and marginal to a strictly lower competitor.

    The implementation frames each operand pair before differencing and carries
    the scale as an integer exponent applied once at publication.
    """
    x0, q, x1, competitor, exact = _wide_segment_case(dtype)
    info = np.finfo(dtype)
    for name, val in (("x0", x0), ("q", q), ("x1", x1), ("competitor", competitor)):
        assert np.isfinite(val), name
        assert abs(val) >= info.tiny, f"{name} must be finite NORMAL"
    assert exact > Fraction(float(competitor)), "the witness needs a strict ordering"
    # Assert the scale collision so the case cannot silently become vacuous.
    wide_exp = int(np.frexp(x1)[1])
    assert dtype(np.ldexp(np.float64(x0), -wide_exp)) == dtype(
        np.ldexp(np.float64(q), -wide_exp)
    )

    wide = ([float(x0), float(x1)], [dtype(0.0), x1], 1.0, 20.0)
    flat = ([float(x0), 2.0], [competitor, competitor], 0.0, 10.0)
    rows = [wide, flat] if order == "AB" else [flat, wide]

    grid, value, policy, marginal, segment_id = [], [], [], [], []
    for sid, (g, v, p, m) in enumerate(rows):
        grid += g
        value += list(v)
        policy += [p] * 2
        marginal += [m] * 2
        segment_id += [float(sid)] * 2

    got_value, got_policy, got_marginal = envelope_at_query(
        endog_grid=jnp.asarray(grid, dtype=dtype),
        policy=jnp.asarray(policy, dtype=dtype),
        value=jnp.asarray(value, dtype=dtype),
        marginal=jnp.asarray(marginal, dtype=dtype),
        segment_id=jnp.asarray(segment_id, dtype=dtype),
        x_query=jnp.asarray([float(q)], dtype=dtype),
        segment_block_size=block_size,
    )
    context = f"{np.dtype(dtype)} order={order} block={block_size}"
    assert float(got_policy[0]) == 1.0, context
    assert float(got_marginal[0]) == 20.0, context
    # The published level is the correctly rounded exact interpolant.
    assert float(got_value[0]) == float(dtype(float(exact))), context


# The exponent-preserving exact ordering kernel.
#
# These tests pin exponents carried as integers and a fixed-point accumulator
# wide enough that no term can fall out of it.


type _Row = tuple[list[np.floating], list[np.floating], float, float]


def _cancelling_pair_case(
    *,
    dtype: type[np.float32 | np.float64],
    value_exponent: int,
    grid_exponent: int,
    ulp_offset: int,
) -> tuple[_Row, _Row, np.floating, np.floating]:
    """Branch A cancelling to exactly zero against a finite-normal constant B.

    `A` runs from `+a/2` to `-a/2` across the segment, so its exact value at the
    midpoint is zero — its two numerator products cancel COMPLETELY, which is
    what makes the comparison hinge entirely on `B`'s terms. `B` is the constant
    `-a * tiny`, a strictly lower finite normal whose cross products must reach
    the exact summation without flushing to zero.
    """
    info = np.finfo(dtype)
    tiny = dtype(info.tiny)
    amplitude = dtype(np.ldexp(1.0, value_exponent))
    left_value = dtype(amplitude * dtype(0.5))
    right_value = dtype(-amplitude * dtype(0.5))
    gap = dtype(amplitude * dtype(tiny + dtype(ulp_offset) * dtype(np.spacing(tiny))))
    width = dtype(np.ldexp(1.0, grid_exponent))
    midpoint = dtype(width * dtype(0.5))
    for name, value in (
        ("amplitude", amplitude),
        ("left", left_value),
        ("right", right_value),
        ("gap", gap),
        ("width", width),
        ("midpoint", midpoint),
    ):
        assert np.isfinite(value), name
        assert abs(value) >= info.tiny, f"{name} must be finite NORMAL"
    a_row = ([dtype(0.0), width], [left_value, right_value], 1.0, 20.0)
    b_row = ([dtype(0.0), width], [-gap, -gap], 0.0, 10.0)
    return a_row, b_row, midpoint, gap


def _assemble(
    rows: list[_Row],
) -> tuple[list[np.floating], list[np.floating], list[float], list[float], list[float]]:
    grid, value, policy, marginal, segment_id = [], [], [], [], []
    for sid, (g, v, p, m) in enumerate(rows):
        grid += list(g)
        value += list(v)
        policy += [p] * 2
        marginal += [m] * 2
        segment_id += [float(sid)] * 2
    return grid, value, policy, marginal, segment_id


@pytest.mark.parametrize("dtype", _NP_DTYPES)
@pytest.mark.parametrize("block_size", [0, 2, 3])
@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("ulp_offset", [0, 1, 64])
def test_a_completely_cancelling_branch_still_outranks_a_lower_constant(
    *,
    dtype: type[np.float32 | np.float64],
    block_size: int,
    order: str,
    ulp_offset: int,
) -> None:
    """A strict gap must survive however far the decisive terms sit below the rest.

    Branch A's numerator cancels to exactly zero, so its own terms carry no
    information about the answer and the entire comparison rests on branch B's,
    which live `~2 * precision + emax` binades further down. The accumulator must
    retain those terms and report the strict exact ordering.

    Carrying each term's exponent as an integer and depositing it into a
    fixed-point accumulator removes the frame the terms were falling out of.
    """
    a_row, b_row, midpoint, gap = _cancelling_pair_case(
        dtype=dtype,
        value_exponent=0 if ulp_offset else int(np.finfo(dtype).maxexp) - 1,
        grid_exponent=-60,
        ulp_offset=ulp_offset,
    )
    rows = [a_row, b_row] if order == "AB" else [b_row, a_row]
    grid, value, policy, marginal, segment_id = _assemble(rows)

    got_value, got_policy, got_marginal = envelope_at_query(
        endog_grid=jnp.asarray(grid, dtype=dtype),
        policy=jnp.asarray(policy, dtype=dtype),
        value=jnp.asarray(value, dtype=dtype),
        marginal=jnp.asarray(marginal, dtype=dtype),
        segment_id=jnp.asarray(segment_id, dtype=dtype),
        x_query=jnp.asarray([float(midpoint)], dtype=dtype),
        segment_block_size=block_size,
    )
    context = f"{np.dtype(dtype)} order={order} block={block_size} ulp={ulp_offset}"
    # The witness has to be a strict gap, or it asserts nothing.
    assert Fraction(0) > -Fraction(float(gap)), context
    assert float(got_value[0]) == 0.0, context
    assert float(got_policy[0]) == 1.0, context
    assert float(got_marginal[0]) == 20.0, context


@pytest.mark.parametrize("dtype", _NP_DTYPES)
def test_a_framed_difference_is_exact_at_the_top_of_the_range(
    dtype: type[np.float32 | np.float64],
) -> None:
    """The live NB-EGM geometry helper preserves opposite top-binade inputs.

    A raw subtraction overflows even though the exact difference is representable
    as a framed head, tail, and integer exponent.
    """
    top = dtype(np.ldexp(1.0, int(np.finfo(dtype).maxexp) - 1))
    head, tail, exponent = framed_difference(
        a=jnp.asarray(top, dtype=dtype), b=jnp.asarray(-top, dtype=dtype)
    )
    assert np.isfinite(np.asarray(head)), f"framed head is {head}"
    assert np.isfinite(np.asarray(tail)), f"framed tail is {tail}"
    recovered = (
        Fraction(float(np.asarray(head))) + Fraction(float(np.asarray(tail)))
    ) * Fraction(2) ** int(np.asarray(exponent))
    assert recovered == 2 * Fraction(float(top)), f"framed pair recovers {recovered}"


@pytest.mark.parametrize("dtype", _NP_DTYPES)
@pytest.mark.parametrize("axis", ["grid-width", "endpoint-value"])
@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75])
@pytest.mark.parametrize("order", [0, 1])
def test_a_top_binade_segment_still_publishes_its_envelope(
    *, dtype: type[np.float32 | np.float64], axis: str, fraction: float, order: str
) -> None:
    """A finite exact envelope must never be published as three NaNs.

    Two overflow axes are covered: a segment whose abscissa SPAN is not
    representable, and one whose endpoint VALUE gap is not. The expected triple
    is derived here in exact rationals rather than written as a literal — on the
    value axis the sloped branch legitimately WINS at some query positions, and
    a hand-written expectation gets that wrong.

    The test deliberately keeps cases where the raw endpoint difference is not
    finite, because representable endpoints can still define a finite envelope.
    """
    top = dtype(np.ldexp(1.0, int(np.finfo(dtype).maxexp) - 1))
    if axis == "grid-width":
        x0, x1 = dtype(-top), dtype(top)
        v0, v1 = dtype(0.5), dtype(-0.5)
    else:
        x0, x1 = dtype(0.0), dtype(1.0)
        v0, v1 = dtype(top), dtype(-top)

    # In exact rationals: the obvious `x0 + f * (x1 - x0)` overflows on exactly
    # these inputs, so the harness would reproduce the defect it adjudicates.
    query = dtype(
        float(
            Fraction(float(x0))
            + Fraction(fraction) * (Fraction(float(x1)) - Fraction(float(x0)))
        )
    )
    sloped = ([x0, x1], [v0, v1], [1.0, 1.0], [20.0, 20.0])
    constant = ([x0, x1], [0.25, 0.25], [0.0, 0.0], [10.0, 10.0])
    branches = [sloped, constant] if order == 0 else [constant, sloped]

    grid, value, policy, marginal, segment = [], [], [], [], []
    for index, (xs, vs, ps, ms) in enumerate(branches):
        grid += xs
        value += vs
        policy += ps
        marginal += ms
        segment += [index, index]

    got = envelope_at_query(
        endog_grid=jnp.asarray(grid, dtype=dtype),
        policy=jnp.asarray(policy, dtype=dtype),
        value=jnp.asarray(value, dtype=dtype),
        marginal=jnp.asarray(marginal, dtype=dtype),
        segment_id=jnp.asarray(segment, dtype=dtype),
        x_query=jnp.asarray([query], dtype=dtype),
    )
    # The exact envelope, in rationals: per branch the affine value at the
    # query, then the maximum, breaking an exact tie toward the larger slope as
    # the right-continuous rule does.
    weight = Fraction(fraction)
    best = None
    for xs, vs, ps, ms in branches:
        start, end = (Fraction(float(a)) for a in (vs[0], vs[1]))
        exact_value = start + weight * (end - start)
        span = Fraction(float(xs[1])) - Fraction(float(xs[0]))
        slope = (end - start) / span
        entry = (
            (exact_value, slope),
            (
                exact_value,
                Fraction(float(ps[0])) + weight * Fraction(float(ps[1]) - float(ps[0])),
                Fraction(float(ms[0])) + weight * Fraction(float(ms[1]) - float(ms[0])),
            ),
        )
        if best is None or entry[0] > best[0]:
            best = entry
    assert best is not None, "both branches bracket the query by construction"
    expected = tuple(float(dtype(float(item))) for item in best[1])

    published = tuple(float(np.asarray(item)[0]) for item in got)
    assert all(np.isfinite(item) for item in published), (
        f"{axis} at fraction {fraction}, branch order {order}: {published}"
    )
    assert published == expected, (
        f"{axis} at fraction {fraction}, branch order {order}: "
        f"{published} != {expected}"
    )


@pytest.mark.parametrize("dtype", _NP_DTYPES)
@pytest.mark.parametrize("family", ["tiny-fraction", "opposite-sign"])
@pytest.mark.parametrize("block_size", [0, 2, 3])
def test_every_published_channel_survives_its_own_affine(
    *, dtype: type[np.float32 | np.float64], family: str, block_size: int
) -> None:
    """Policy and marginal must be as certified as the value they accompany.

    Directly evaluating `left + fraction * (right - left)` can lose finite
    results in either half of the expression:

    - `fraction` is materialized before it is multiplied, so it can flush to
      zero while `fraction * (right - left)` is a finite normal;
    - `right - left` overflows on opposite-signed top-binade endpoints.

    The value remains correct in both families, so policy and marginal are
    asserted independently.
    """
    info = np.finfo(dtype)
    if family == "tiny-fraction":
        wide = dtype(np.ldexp(1.0, int(info.maxexp) - 2))
        grid = [dtype(1.0), wide]
        outputs = [dtype(0.0), wide]
        query = np.nextafter(dtype(1.0), dtype(np.inf), dtype=dtype)
    else:
        top = dtype(np.ldexp(1.0, int(info.maxexp) - 1))
        grid = [dtype(0.0), dtype(1.0)]
        outputs = [top, -top]
        query = dtype(0.5)

    expected = float(
        dtype(
            float(
                Fraction(float(outputs[0]))
                + (Fraction(float(query)) - Fraction(float(grid[0])))
                * (Fraction(float(outputs[1])) - Fraction(float(outputs[0])))
                / (Fraction(float(grid[1])) - Fraction(float(grid[0])))
            )
        )
    )

    # The winning branch carries value 1 flat, so the envelope value is settled
    # and only the associated channels are under test. A losing branch keeps the
    # comparison honest.
    got = envelope_at_query(
        endog_grid=jnp.asarray(grid + grid, dtype=dtype),
        value=jnp.asarray([1.0, 1.0, 0.0, 0.0], dtype=dtype),
        policy=jnp.asarray([*outputs, 99.0, 99.0], dtype=dtype),
        marginal=jnp.asarray([*outputs, 77.0, 77.0], dtype=dtype),
        segment_id=jnp.asarray([0, 0, 1, 1], dtype=dtype),
        x_query=jnp.asarray([query], dtype=dtype),
        segment_block_size=block_size,
    )
    value, policy, marginal = (float(np.asarray(item)[0]) for item in got)

    assert value == 1.0, f"the value channel regressed: {value}"
    assert np.isfinite(policy), (
        f"{family}: published policy {policy} for a finite exact {expected}"
    )
    assert np.isfinite(marginal), (
        f"{family}: published marginal {marginal} for a finite exact {expected}"
    )
    assert (policy, marginal) == (expected, expected), (
        f"{family} at block {block_size}: ({policy}, {marginal}) != {expected}"
    )
