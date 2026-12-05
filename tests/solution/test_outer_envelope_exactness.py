"""The NEGM outer envelope equals the pointwise max of its candidate reads.

`thm:nnbegm` requires the published outer continuation to satisfy `V(q) = max_j
V_j(q)` at *every* query `q`, where each `V_j` is a candidate's conditional value
read through the parent's own interpolation convention (edge-clamped
Fritsch-Carlson-limited cubic Hermite, marginal row as node slopes). Taking the
maximum at the query — rather than at a shared node grid, republishing a single
interpolated row — is what makes this exact: a candidate that wins only on an
interval strictly between two nodes is read at its true value there instead of
being bridged upward, which interpolating an already-maximized row would do
(`thm:aggregate-bridge`).

The exactness gate reads a query set that is event-complete *for the affine
candidate rows it constructs* — every candidate knot, every pairwise crossing,
every support boundary, and one midpoint per inter-event gap — through both
`outer_envelope_at_query` and an independent host max-of-reads, and requires
exact agreement, so for those rows a sub-spacing island cannot hide between
mesh points. The host loops candidates in plain NumPy but reads each one
through the same interpolation primitive, so the gate certifies the
candidate-axis maximum and tie plumbing, not the Hermite primitive itself —
that has its own spec (with an independent scalar reference) in
`test_egm_interp.py`.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.egm.carry import EGMCarry
from _lcm.egm.interp import interp_on_padded_grid
from _lcm.egm.outer_envelope import build_stacked_outer_carry
from tests.solution._outer_envelope_reference import outer_envelope_at_query


def _host_envelope(
    *,
    candidate_endog: np.ndarray,
    candidate_value: np.ndarray,
    candidate_marginal: np.ndarray,
    x_query: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent host max-of-reads: value and winner's marginal per query.

    Each candidate is read one at a time through the same interpolation primitive
    the parent uses, masked to `-inf` below its own support and with its marginal
    zeroed strictly above its own last node (the value read is a constant clamp
    there), then the pointwise maximum and the winning candidate's marginal are
    taken in a plain loop — no shared vmap/argmax plumbing, so a bug in the
    reader under test cannot hide.
    """
    n_candidates = candidate_endog.shape[0]
    reads = np.full((n_candidates, x_query.shape[0]), -np.inf)
    marginal_reads = np.zeros((n_candidates, x_query.shape[0]))
    for j in range(n_candidates):
        endog = candidate_endog[j]
        lower = np.min(endog[np.isfinite(endog)])
        upper = np.max(endog[np.isfinite(endog)])
        value_read = np.asarray(
            interp_on_padded_grid(
                x_query=jnp.asarray(x_query),
                xp=jnp.asarray(endog),
                fp=jnp.asarray(candidate_value[j]),
                fp_slopes=jnp.asarray(candidate_marginal[j]),
            )
        )
        marginal_read = np.asarray(
            interp_on_padded_grid(
                x_query=jnp.asarray(x_query),
                xp=jnp.asarray(endog),
                fp=jnp.asarray(candidate_marginal[j]),
            )
        )
        marginal_reads[j] = np.where(x_query > upper, 0.0, marginal_read)
        reads[j] = np.where(x_query < lower, -np.inf, value_read)
    winner = np.argmax(reads, axis=0)
    return reads.max(axis=0), marginal_reads[winner, np.arange(x_query.shape[0])]


def test_query_side_envelope_matches_host_max_of_reads_at_event_abscissae() -> None:
    """`outer_envelope_at_query` equals the pointwise max of candidate reads.

    Keeper `K(x) = x` and adjuster `A(x) = 1.5 - x` cross at `x = 0.75`. The
    event-complete query set — the shared knots `{0, 1, 2}`, the crossing `0.75`,
    the support boundary `0`, and a midpoint in each inter-event gap — is read
    both by the function under test and by an independent host max-of-reads; the
    two must agree exactly. At the crossing the envelope value is `0.75`, the true
    `max(K, A)`, never the value an interpolated single merged row would report.
    """
    candidate_endog = np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    candidate_value = np.array([[0.0, 1.0, 2.0], [1.5, 0.5, -0.5]])
    candidate_marginal = np.array([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])
    events = np.array([0.0, 0.375, 0.75, 0.875, 1.0, 1.5, 2.0])

    value, marginal = outer_envelope_at_query(
        candidate_endog=jnp.asarray(candidate_endog),
        candidate_value=jnp.asarray(candidate_value),
        candidate_marginal=jnp.asarray(candidate_marginal),
        x_query=jnp.asarray(events),
    )
    host_value, host_marginal = _host_envelope(
        candidate_endog=candidate_endog,
        candidate_value=candidate_value,
        candidate_marginal=candidate_marginal,
        x_query=events,
    )

    np.testing.assert_allclose(np.asarray(value), host_value, atol=1e-9)
    np.testing.assert_allclose(np.asarray(marginal), host_marginal, atol=1e-9)
    np.testing.assert_allclose(
        float(value[events.tolist().index(0.75)]), 0.75, atol=1e-9
    )


def test_query_side_envelope_marginal_is_the_winner_slope_across_the_crossing() -> None:
    """The published marginal switches to the winner on each side of a crossing.

    With keeper `K(x) = x` (slope `+1`) winning above the crossing at `0.75` and
    adjuster `A(x) = 1.5 - x` (slope `-1`) winning below it, the winner-consistent
    marginal is `-1` just below `0.75` and `+1` just above — never an average.
    """
    candidate_endog = jnp.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    candidate_value = jnp.array([[0.0, 1.0, 2.0], [1.5, 0.5, -0.5]])
    candidate_marginal = jnp.array([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])

    _value, marginal = outer_envelope_at_query(
        candidate_endog=candidate_endog,
        candidate_value=candidate_value,
        candidate_marginal=candidate_marginal,
        x_query=jnp.array([0.7, 0.8]),
    )

    np.testing.assert_allclose(float(marginal[0]), -1.0, atol=1e-9)
    np.testing.assert_allclose(float(marginal[1]), 1.0, atol=1e-9)


def test_stacked_carry_lifts_candidates_into_common_coh_and_round_trips() -> None:
    """A stacked carry read at the query reproduces the exact `max_j V_j`.

    The keeper occupies coh space directly; the adjuster carries its value in its
    own resources space `R = coh - 0.5` (a credited cost of `0.5`), so its node
    grid `{0, 1, 2}` must be lifted to `{0.5, 1.5, 2.5}` before the max. Reading
    the stacked carry's single leading cell through `outer_envelope_at_query` must
    equal the max of the keeper read and the *lifted* adjuster read at every
    query — the lift is what puts both branches on the same coh axis.
    """
    keeper = EGMCarry(
        endog_grid=jnp.array([0.0, 1.0, 2.0])[None, :],
        value=jnp.array([0.0, 1.0, 2.0])[None, :],
        marginal_utility=jnp.array([1.0, 1.0, 1.0])[None, :],
        taste_shock_scale=jnp.asarray(0.0),
    )
    adjuster = EGMCarry(
        endog_grid=jnp.array([0.0, 1.0, 2.0])[None, :],
        value=jnp.array([1.0, 1.6, 2.0])[None, :],
        marginal_utility=jnp.array([0.8, 0.5, 0.3])[None, :],
        taste_shock_scale=jnp.asarray(0.0),
    )

    stacked = build_stacked_outer_carry(
        keeper_carry=keeper,
        adjuster_carries=(adjuster,),
        coh_shifts=jnp.asarray([[0.5]]),
        durable_axis=-1,
    )
    # Leading shape is (durable=1, n_candidates=2); the trailing axis is the grid.
    assert stacked.endog_grid.shape == (1, 2, 3)
    np.testing.assert_allclose(
        np.asarray(stacked.endog_grid[0, 1]), np.array([0.5, 1.5, 2.5]), atol=1e-9
    )

    events = jnp.array([0.5, 1.0, 1.25, 1.5, 2.0, 2.5])
    value, marginal = outer_envelope_at_query(
        candidate_endog=stacked.endog_grid[0],
        candidate_value=stacked.value[0],
        candidate_marginal=stacked.marginal_utility[0],
        x_query=events,
    )
    host_value, host_marginal = _host_envelope(
        candidate_endog=np.array([[0.0, 1.0, 2.0], [0.5, 1.5, 2.5]]),
        candidate_value=np.array([[0.0, 1.0, 2.0], [1.0, 1.6, 2.0]]),
        candidate_marginal=np.array([[1.0, 1.0, 1.0], [0.8, 0.5, 0.3]]),
        x_query=np.asarray(events),
    )

    np.testing.assert_allclose(np.asarray(value), host_value, atol=1e-9)
    np.testing.assert_allclose(np.asarray(marginal), host_marginal, atol=1e-9)


def test_query_below_every_candidate_support_is_masked_out() -> None:
    """A query below every candidate's first finite node yields `(-inf, 0)`.

    Both candidates' support starts at `x = 1.0`; a query at `0.5` is below both,
    so the envelope value is `-inf` (no candidate is feasible), never a clamped
    boundary value that would let an infeasible branch win spuriously — and the
    published marginal is exactly zero, matching the infeasible contract the
    parent's probability-weighted expectation relies on.
    """
    candidate_endog = jnp.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    candidate_value = jnp.array([[0.0, 1.0, 2.0], [0.5, 0.4, 0.3]])
    candidate_marginal = jnp.array([[1.0, 1.0, 1.0], [-0.1, -0.1, -0.1]])

    value, marginal = outer_envelope_at_query(
        candidate_endog=candidate_endog,
        candidate_value=candidate_value,
        candidate_marginal=candidate_marginal,
        x_query=jnp.array([0.5]),
    )

    assert float(value[0]) == float("-inf")
    assert float(marginal[0]) == 0.0


def test_poisoned_candidate_row_propagates_nan_through_the_envelope() -> None:
    """An all-NaN (poisoned) candidate row makes the envelope value NaN.

    A poisoned carry row marks an upstream overflow; the envelope must surface
    it fail-loud through the maximum instead of converting it into an ordinary
    infeasible `(-inf, 0)` candidate that a live candidate then silently wins
    over.
    """
    poisoned = jnp.full((3,), jnp.nan)
    live_endog = jnp.array([0.0, 1.0, 2.0])
    live_value = jnp.array([0.0, 1.0, 2.0])
    live_marginal = jnp.array([1.0, 1.0, 1.0])

    value, _ = outer_envelope_at_query(
        candidate_endog=jnp.stack([poisoned, live_endog]),
        candidate_value=jnp.stack([poisoned, live_value]),
        candidate_marginal=jnp.stack([poisoned, live_marginal]),
        x_query=jnp.array([1.0]),
    )

    assert bool(jnp.isnan(value[0]))


def test_singleton_candidate_clamps_to_its_node() -> None:
    """A one-node candidate reads its node's pair at the node and clamps above.

    A candidate whose valid prefix is a single coh node is a constant-clamp
    branch from that node on: exactly at the node it publishes the node's value
    and marginal record; strictly above, the value stays the clamped constant
    and the marginal is exactly zero (the branch is locally constant, so its
    slope — not the node's stale record — is what a parent Euler inversion must
    see); below the node it is infeasible `(-inf, 0)` as for any candidate.
    """
    candidate_endog = jnp.array([[1.0, jnp.nan, jnp.nan]])
    candidate_value = jnp.array([[5.0, jnp.nan, jnp.nan]])
    candidate_marginal = jnp.array([[2.0, jnp.nan, jnp.nan]])

    value, marginal = outer_envelope_at_query(
        candidate_endog=candidate_endog,
        candidate_value=candidate_value,
        candidate_marginal=candidate_marginal,
        x_query=jnp.array([0.5, 1.0, 2.0]),
    )

    np.testing.assert_array_equal(np.asarray(value), [-np.inf, 5.0, 5.0])
    np.testing.assert_array_equal(np.asarray(marginal), [0.0, 2.0, 0.0])


def test_exact_candidate_tie_publishes_the_right_continuous_marginal() -> None:
    """At an exact crossing the winner is the candidate that wins to the right.

    Keeper `K(q) = 1 - q` (marginal `-1`) and adjuster `A(q) = q` (marginal `+1`)
    tie at `q = 0.5`. Immediately to the right the adjuster wins, so the
    right-continuous envelope's marginal there is `+1`; publishing the keeper's
    `-1` (a first-index tie) would feed the wrong one-sided derivative into the
    parent's Euler inversion.
    """
    candidate_endog = jnp.array([[0.0, 1.0], [0.0, 1.0]])
    candidate_value = jnp.array([[1.0, 0.0], [0.0, 1.0]])
    candidate_marginal = jnp.array([[-1.0, -1.0], [1.0, 1.0]])

    value, marginal = outer_envelope_at_query(
        candidate_endog=candidate_endog,
        candidate_value=candidate_value,
        candidate_marginal=candidate_marginal,
        x_query=jnp.array([0.5]),
    )

    np.testing.assert_allclose(float(value[0]), 0.5, atol=1e-9)
    np.testing.assert_allclose(float(marginal[0]), 1.0, atol=1e-9)


def test_tie_owner_follows_the_limited_value_slope_not_the_raw_marginal() -> None:
    """At a tie the winner is decided by the value read's actual right slope.

    Candidate A carries a raw node marginal of `100` at the tie, but its value
    row rises only by `0.1` per bracket, so the Fritsch-Carlson limiter caps the
    value read's right slope at three times the secant (`0.3`). Candidate B's
    value rises by `1.0` per bracket (right slope `1.0 > 0.3`), so B is the
    branch that actually wins immediately right of the tie and B's marginal must
    be published — ranking by the raw marginal would hand the Euler inversion
    A's `100`.
    """
    candidate_endog = jnp.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    candidate_value = jnp.array([[0.9, 1.0, 1.1], [0.0, 1.0, 2.0]])
    candidate_marginal = jnp.array([[0.1, 100.0, 0.1], [1.0, 1.0, 1.0]])

    value, marginal = outer_envelope_at_query(
        candidate_endog=candidate_endog,
        candidate_value=candidate_value,
        candidate_marginal=candidate_marginal,
        x_query=jnp.array([1.0]),
    )

    np.testing.assert_allclose(float(value[0]), 1.0, atol=1e-9)
    np.testing.assert_allclose(float(marginal[0]), 1.0, atol=1e-9)


def test_tie_at_the_upper_clamp_keeps_the_clamped_candidate_available() -> None:
    """A candidate clamped constant above its last knot still competes at a tie.

    Candidate A ends exactly at the tie query and clamps to the constant `1.0`
    to the right (right slope zero); candidate B continues right but declines
    (right slope `-1`). The clamp ray beats the declining branch immediately
    right of the query, so A owns the tie and A's marginal is published —
    treating A's last knot as the end of its support would hand the tie to the
    losing branch B.
    """
    candidate_endog = jnp.array([[0.0, 1.0], [1.0, 2.0]])
    candidate_value = jnp.array([[0.0, 1.0], [1.0, 0.0]])
    candidate_marginal = jnp.array([[1.0, 1.0], [-1.0, -1.0]])

    value, marginal = outer_envelope_at_query(
        candidate_endog=candidate_endog,
        candidate_value=candidate_value,
        candidate_marginal=candidate_marginal,
        x_query=jnp.array([1.0]),
    )

    np.testing.assert_allclose(float(value[0]), 1.0, atol=1e-9)
    np.testing.assert_allclose(float(marginal[0]), 1.0, atol=1e-9)


def test_tie_rank_orders_extreme_slopes_exactly_at_float32() -> None:
    """Extreme right slopes at a tie are compared exactly, not through a squash.

    Two candidates tie in value at their shared first node with float32 right
    slopes `1e20` and `2e20` (each equal to its own secant, so the limiter is
    inactive). The comparison must order them exactly and pick the steeper
    candidate B; squashing slopes through `arctan` collapses both to `pi/2` in
    float32 and silently falls back to first-index ownership.
    """
    candidate_endog = jnp.array([[0.0, 1.0], [0.0, 1.0]], dtype=jnp.float32)
    candidate_value = jnp.array([[0.0, 1e20], [0.0, 2e20]], dtype=jnp.float32)
    candidate_marginal = jnp.array([[1e20, 1e20], [2e20, 2e20]], dtype=jnp.float32)

    value, marginal = outer_envelope_at_query(
        candidate_endog=candidate_endog,
        candidate_value=candidate_value,
        candidate_marginal=candidate_marginal,
        x_query=jnp.array([0.0], dtype=jnp.float32),
    )

    np.testing.assert_allclose(float(value[0]), 0.0, atol=1e-9)
    np.testing.assert_allclose(float(marginal[0]), float(np.float32(2e20)))


def test_tie_with_equal_right_slopes_is_owned_by_the_higher_curvature() -> None:
    """Equal first right derivatives at a tie resolve by the read's curvature.

    Both candidates tie at `q = 1` with limited right derivative exactly 3 (A's
    raw node slope 100 is limiter-capped, B's slope 3 passes), but B's Hermite
    piece curves less steeply downward, so B's read is strictly larger for
    every `q > 1`. The published marginal must be B's (3.0), not the
    lower-index candidate A's raw 100.
    """
    candidate_endog = jnp.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    candidate_value = jnp.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0]])
    candidate_marginal = jnp.array([[1.0, 100.0, 1.0], [2.0, 3.0, 2.0]])

    value, marginal = outer_envelope_at_query(
        candidate_endog=candidate_endog,
        candidate_value=candidate_value,
        candidate_marginal=candidate_marginal,
        x_query=jnp.array([1.0]),
    )

    np.testing.assert_allclose(float(value[0]), 0.0, atol=1e-9)
    np.testing.assert_allclose(float(marginal[0]), 3.0, atol=1e-9)


def test_tie_against_a_dying_right_bracket_is_owned_by_the_finite_branch() -> None:
    """A candidate whose read dies to `-inf` immediately right loses the tie.

    Both candidates read value 1 at `q = 1`, but A's right bracket ends in
    `-inf` (its read is `-inf` for every `q > 1`) while B stays finite. B owns
    the tie regardless of derivative order, so the published marginal is B's
    0.0, never the dying branch's 10.
    """
    candidate_endog = jnp.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    candidate_value = jnp.array([[0.0, 1.0, -jnp.inf], [0.0, 1.0, 1.0]])
    candidate_marginal = jnp.array([[1.0, 10.0, 10.0], [1.0, 0.0, 0.0]])

    value, marginal = outer_envelope_at_query(
        candidate_endog=candidate_endog,
        candidate_value=candidate_value,
        candidate_marginal=candidate_marginal,
        x_query=jnp.array([1.0]),
    )

    np.testing.assert_allclose(float(value[0]), 1.0, atol=1e-9)
    np.testing.assert_allclose(float(marginal[0]), 0.0, atol=1e-9)


def test_tie_at_a_support_edge_prefers_the_candidate_that_continues_right() -> None:
    """A candidate whose support ends at the tie point loses to one continuing.

    Candidate A spans `[0, 1]` with the steeper marginal but ends exactly at the
    query `q = 1`; candidate B spans `[1, 2]` and continues to the right. Both
    read value `1.0` at the query, but only B exists immediately to the right,
    so the right-continuous winner is B and the published marginal is B's.
    """
    candidate_endog = jnp.array([[0.0, 1.0], [1.0, 2.0]])
    candidate_value = jnp.array([[0.0, 1.0], [1.0, 1.5]])
    candidate_marginal = jnp.array([[5.0, 5.0], [0.5, 0.5]])

    value, marginal = outer_envelope_at_query(
        candidate_endog=candidate_endog,
        candidate_value=candidate_value,
        candidate_marginal=candidate_marginal,
        x_query=jnp.array([1.0]),
    )

    np.testing.assert_allclose(float(value[0]), 1.0, atol=1e-9)
    np.testing.assert_allclose(float(marginal[0]), 0.5, atol=1e-9)


@pytest.mark.parametrize("steep_loser_index", [0, 1])
def test_terminal_tie_is_owned_by_the_left_envelope_owner(
    steep_loser_index: int,
) -> None:
    """At a shared terminal abscissa the left-neighborhood owner's marginal wins.

    Both candidates end at `x = 2` with value 2 and identical clamp right germs
    (right-finite, all derivatives zero), so the right germ cannot discriminate.
    The envelope's left neighborhood is owned by the flatter candidate (values
    `[0, 1, 2]`, marginal 1); the steeper candidate (`[-2, 0, 2]`, marginal 2)
    touches the envelope only at the terminal point itself. The envelope's
    generalized gradient at `q = 2` is `[0, 1]`, so publishing the steep
    candidate's 2 would hand a parent Euler inversion a marginal outside that
    set — the published marginal must be the left owner's 1.0, in either
    candidate order.
    """
    flat = (jnp.array([0.0, 1.0, 2.0]), jnp.array([1.0, 1.0, 1.0]))
    steep = (jnp.array([-2.0, 0.0, 2.0]), jnp.array([2.0, 2.0, 2.0]))
    ordered = [steep, flat] if steep_loser_index == 0 else [flat, steep]
    candidate_endog = jnp.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    candidate_value = jnp.stack([pair[0] for pair in ordered])
    candidate_marginal = jnp.stack([pair[1] for pair in ordered])

    value, marginal = outer_envelope_at_query(
        candidate_endog=candidate_endog,
        candidate_value=candidate_value,
        candidate_marginal=candidate_marginal,
        x_query=jnp.array([2.0]),
    )

    np.testing.assert_allclose(float(value[0]), 2.0, atol=1e-9)
    np.testing.assert_allclose(float(marginal[0]), 1.0, atol=1e-9)


@pytest.mark.parametrize("left_owner_index", [0, 1])
def test_terminal_duplicate_left_owner_publishes_its_left_record_marginal(
    left_owner_index: int,
) -> None:
    """A left-germ winner ending in a duplicated abscissa publishes its left record.

    The left owner's terminal abscissa is duplicated (left and right marginal
    records 1 and 100); the other candidate touches the envelope only at the
    terminal point. Ownership is decided on the left neighborhood, so the
    published marginal must be the winner's *left* record (1.0) — the right
    duplicate's 100 lies outside the envelope's generalized gradient `[0, 1]`
    at the boundary — in either candidate order.
    """
    owner = (
        jnp.array([0.0, 1.0, 1.0]),
        jnp.array([0.0, 1.0, 1.0]),
        jnp.array([1.0, 1.0, 100.0]),
    )
    toucher = (
        jnp.array([0.0, 1.0, jnp.nan]),
        jnp.array([-1.0, 1.0, jnp.nan]),
        jnp.array([2.0, 2.0, jnp.nan]),
    )
    ordered = [owner, toucher] if left_owner_index == 0 else [toucher, owner]

    value, marginal = outer_envelope_at_query(
        candidate_endog=jnp.stack([c[0] for c in ordered]),
        candidate_value=jnp.stack([c[1] for c in ordered]),
        candidate_marginal=jnp.stack([c[2] for c in ordered]),
        x_query=jnp.array([1.0]),
    )

    np.testing.assert_allclose(float(value[0]), 1.0, atol=1e-9)
    np.testing.assert_allclose(float(marginal[0]), 1.0, atol=1e-9)


@pytest.mark.parametrize("early_index", [0, 1])
def test_earlier_ending_clamp_winner_publishes_zero_marginal(
    early_index: int,
) -> None:
    """A winner queried past its own support publishes marginal 0, not a stale record.

    One candidate's support ends at coh 1, where its value clamps at 2; the
    other extends to coh 2, where its value also reaches 2. At the query
    `q = 2` the clamped candidate owns the envelope's left neighborhood (its
    constant 2 exceeds the rising branch), and to the right both clamp — the
    envelope is locally constant, so its generalized gradient is `{0}`. The
    winner's terminal marginal record (2.0) belongs to a node strictly below
    the query and must not be published.
    """
    early = {
        "endog": jnp.array([0.0, 1.0, jnp.nan]),
        "value": jnp.array([0.0, 2.0, jnp.nan]),
        "marginal": jnp.array([2.0, 2.0, jnp.nan]),
    }
    full = {
        "endog": jnp.array([0.0, 1.0, 2.0]),
        "value": jnp.array([0.0, 1.0, 2.0]),
        "marginal": jnp.array([1.0, 1.0, 1.0]),
    }
    rows = (early, full) if early_index == 0 else (full, early)

    value, marginal = outer_envelope_at_query(
        candidate_endog=jnp.stack([row["endog"] for row in rows]),
        candidate_value=jnp.stack([row["value"] for row in rows]),
        candidate_marginal=jnp.stack([row["marginal"] for row in rows]),
        x_query=jnp.array([2.0]),
    )

    np.testing.assert_allclose(
        np.asarray([value[0], marginal[0]]), [2.0, 0.0], atol=1e-12
    )
