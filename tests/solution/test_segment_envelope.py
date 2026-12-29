"""Exactness of the segment-envelope construction.

The refined row must be the pointwise maximum of the candidate links: a branch
that owns only an interior subinterval has to survive, a crossing that falls
exactly on a node has to separate the two policies, and the published value and
policy must agree with the exact rational envelope everywhere — not only at the
candidate abscissae.
"""

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.egm.upper_envelope.segment_envelope import refine_segment_envelope
from tests.conftest import EXACT_KERNEL_SKIP_REASON
from tests.solution._rational_segment_oracle import Branch, exact_envelope

pytestmark = pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)

F = Fraction


def _refine(
    *,
    grid: list[float],
    policy: list[float],
    value: list[float],
    n_refined: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    out_grid, out_policy, out_value, n_kept = jax.jit(
        lambda g, p, v: refine_segment_envelope(
            arithmetic="certified", endog_grid=g, policy=p, value=v, n_refined=n_refined
        )
    )(jnp.asarray(grid), jnp.asarray(policy), jnp.asarray(value))
    keep = int(n_kept)
    return (
        np.asarray(out_grid)[:keep],
        np.asarray(out_policy)[:keep],
        np.asarray(out_value)[:keep],
        keep,
    )


def _read(*, grid: np.ndarray, ordinate: np.ndarray, x: float) -> float:
    """Read the refined row at `x`, taking the right branch at a duplicated node."""
    return float(np.interp(x, grid, ordinate))


def _tolerance() -> float:
    """Return a value tolerance for the active precision.

    Ownership is exact in both precisions; only the interpolated level carries
    representation error, which is eps-scale.
    """
    return 1e-12 if jnp.zeros(()).dtype == jnp.float64 else 1e-6


F1_GRID = [0.0, 1.0, 0.0, 1.0, 0.6, 1.2]
F1_POLICY = [10.0, 10.0, 3.0, 3.0, 1.0, 1.0]
F1_VALUE = [1.0, 1.1, 0.84, 0.84 + 1.0 / 3.0, 0.8, 1.4]


def test_a_middle_branch_owning_an_interior_interval_is_published() -> None:
    """Branch B owns R in [0.686, 0.96] and must survive the envelope."""
    grid, policy, value, _ = _refine(grid=F1_GRID, policy=F1_POLICY, value=F1_VALUE)
    # Exact envelope at R=0.8 is B: value 0.84 + 0.8/3, policy 3.
    assert _read(grid=grid, ordinate=value, x=0.8) == pytest.approx(
        0.84 + 0.8 / 3.0, abs=_tolerance()
    )
    assert _read(grid=grid, ordinate=policy, x=0.8) == pytest.approx(
        3.0, abs=_tolerance()
    )


def test_an_exact_node_aligned_crossing_separates_the_two_policies() -> None:
    """A and B meet exactly at R=10, and B owns the right-hand side."""
    grid, policy, value, _ = _refine(
        grid=[9.0, 10.0, 9.5, 10.5],
        policy=[8.0, 8.0, 2.0, 2.0],
        value=[4.875, 5.0, 4.75, 5.25],
    )
    assert _read(grid=grid, ordinate=policy, x=10.1) == pytest.approx(
        2.0, abs=_tolerance()
    )
    assert _read(grid=grid, ordinate=value, x=10.1) == pytest.approx(
        5.05, abs=_tolerance()
    )


def test_a_strictly_dominant_branch_is_not_masked_by_a_large_value_level() -> None:
    """A few-ULP gap at a large level still decides ownership."""
    level = 1.0e12 if jnp.zeros(()).dtype == jnp.float64 else 1.0e5
    gap = 2.0 * float(jnp.spacing(jnp.asarray(level)))
    grid, policy, _value, _ = _refine(
        grid=[0.0, 1.0, 0.0, 1.0],
        policy=[1000.0, 1000.0, 500.0, 500.0],
        value=[level, level + gap, level + 2.0 * gap, level + 3.0 * gap],
    )
    assert _read(grid=grid, ordinate=policy, x=0.5) == pytest.approx(
        500.0, abs=_tolerance()
    )


def test_a_single_concave_branch_passes_through_unchanged() -> None:
    """With nothing to refine the envelope reproduces the candidate chain."""
    grid, policy, value, n_kept = _refine(
        grid=[1.0, 2.0, 3.0], policy=[0.5, 1.0, 1.5], value=[0.0, 1.0, 1.5]
    )
    assert n_kept == 3
    np.testing.assert_allclose(grid, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(policy, [0.5, 1.0, 1.5])
    np.testing.assert_allclose(value, [0.0, 1.0, 1.5])


def test_the_refined_row_is_weakly_ascending_and_nan_padded() -> None:
    """The published row keeps the envelope's grid order and pads the tail."""
    out_grid, _, _, n_kept = jax.jit(
        lambda g, p, v: refine_segment_envelope(
            arithmetic="certified", endog_grid=g, policy=p, value=v, n_refined=64
        )
    )(jnp.asarray(F1_GRID), jnp.asarray(F1_POLICY), jnp.asarray(F1_VALUE))
    keep = int(n_kept)
    kept = np.asarray(out_grid)[:keep]
    assert np.all(np.diff(kept) >= 0)
    assert np.all(np.isnan(np.asarray(out_grid)[keep:]))


def test_dead_candidates_are_excluded_from_the_envelope() -> None:
    """NaN-padded candidates neither contribute nor bridge a branch."""
    grid, _policy, value, _ = _refine(
        grid=[1.0, 2.0, float("nan"), 3.0],
        policy=[0.5, 1.0, float("nan"), 1.5],
        value=[0.0, 1.0, float("nan"), 1.5],
    )
    assert np.all(np.isfinite(grid))
    assert _read(grid=grid, ordinate=value, x=1.5) == pytest.approx(
        0.5, abs=_tolerance()
    )


def _oracle_branches() -> tuple[Branch, ...]:
    """The branch-B ownership witness expressed for the exact rational oracle."""
    return (
        Branch("A", (F(0), F(1)), (F(1), F(11, 10)), (F(10), F(10))),
        Branch("B", (F(0), F(1)), (F(21, 25), F(88, 75)), (F(3), F(3))),
        Branch("C", (F(3, 5), F(6, 5)), (F(4, 5), F(7, 5)), (F(1), F(1))),
    )


@pytest.mark.parametrize(
    "query", [0.05, 0.2, 0.35, 0.5, 0.65, 0.7, 0.75, 0.8, 0.9, 0.95, 1.05, 1.15]
)
def test_published_value_matches_the_exact_rational_envelope(query: float) -> None:
    """The refined row agrees with the exact envelope away from the nodes too."""
    grid, _policy, value, _ = _refine(grid=F1_GRID, policy=F1_POLICY, value=F1_VALUE)
    expected, _owners = exact_envelope(branches=_oracle_branches(), q=Fraction(query))
    assert _read(grid=grid, ordinate=value, x=query) == pytest.approx(
        float(expected), abs=_tolerance()
    )


def test_a_crossing_rounding_onto_a_node_still_hands_over() -> None:
    """A branch that overtakes just short of a node takes ownership at that node.

    The overtaking point is a float, so it can round onto the node bounding the
    cell it falls in. The hand-over still happens there rather than being lost —
    the branch leading at the node owns the ground beyond it.
    """
    # The fold of a two-asset NEGM candidate chain: the two branches straddle a
    # node cell barely 1e-5 wide, and hand over within it.
    grid = [
        5.751143455505371,
        12.457457542419434,
        12.457447052001953,
        13.765974044799805,
    ]
    policy = [
        10.751143455505371,
        17.45745849609375,
        17.457447052001953,
        18.259645462036133,
    ]
    value = [
        -0.13400626182556152,
        -0.10228845477104187,
        -0.10228848457336426,
        -0.09870101511478424,
    ]
    out_grid, out_policy, _out_value, n_kept = refine_segment_envelope(
        arithmetic="certified",
        endog_grid=jnp.asarray(grid),
        policy=jnp.asarray(policy),
        value=jnp.asarray(value),
        n_refined=64,
    )
    keep = int(n_kept)
    assert keep <= 64, "the row must publish rather than report overflow"
    assert not np.any(np.isnan(np.asarray(out_grid)[:keep]))
    # The second branch leads at the far node, so it owns the reading there.
    published = np.asarray(out_policy)[:keep]
    assert published[keep - 1] == pytest.approx(18.259645462036133, abs=_tolerance())


def test_a_chain_folding_past_the_capacity_poisons_the_row() -> None:
    """A chain with more branches over one cell than the capacity fails loud.

    The fold count is a property of the data, not of the action space, so the
    capacity is validated rather than assumed: exceeding it reports overflow and
    publishes nothing instead of an envelope built from a subset of the branches.
    """
    n_refined = 64
    # Five upward runs separated by four folds; four of them cover (13, 14).
    grid = [10.0, 14.0, 11.0, 17.0, 12.0, 20.0, 13.0, 23.0, 15.0, 26.0]
    out_grid, _out_policy, _out_value, n_kept = refine_segment_envelope(
        arithmetic="certified",
        endog_grid=jnp.asarray(grid),
        policy=jnp.asarray([1.0] * len(grid)),
        value=jnp.asarray([float(i) for i in range(len(grid))]),
        n_refined=n_refined,
        max_runs=3,
    )
    assert int(n_kept) > n_refined
    assert np.all(np.isnan(np.asarray(out_grid)))


def _refine_at_capacity(
    *, grid: list[float], value: list[float], max_runs: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    out_grid, out_policy, out_value, n_kept = refine_segment_envelope(
        arithmetic="certified",
        endog_grid=jnp.asarray(grid),
        policy=jnp.asarray(grid),
        value=jnp.asarray(value),
        n_refined=64,
        max_runs=max_runs,
    )
    keep = int(n_kept)
    return (
        np.asarray(out_grid)[:keep],
        np.asarray(out_policy)[:keep],
        np.asarray(out_value)[:keep],
        keep,
    )


def test_many_local_folds_publish_within_a_per_cell_capacity() -> None:
    """The capacity bounds the runs over one cell, not the runs in the chain.

    A fine savings grid resolves every small fold that the continuation's kinks
    induce, so the chain holds many runs while each stretch of resources is
    covered by only a few. Six runs here, never more than two over one cell: a
    capacity of two publishes the envelope a capacity of six publishes.
    """
    grid = [0.0, 2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.0, 10.0, 9.0, 12.0]
    value = [0.0, 2.0, 1.5, 4.0, 3.5, 6.0, 5.5, 8.0, 7.5, 10.0, 9.5, 12.0]

    narrow = _refine_at_capacity(grid=grid, value=value, max_runs=2)
    wide = _refine_at_capacity(grid=grid, value=value, max_runs=6)

    assert 0 < wide[3] <= 64
    assert narrow[3] == wide[3]
    for got, expected in zip(narrow[:3], wide[:3], strict=True):
        np.testing.assert_array_equal(got, expected)


def test_a_backward_stretch_does_not_crowd_a_later_run_out_of_the_capacity() -> None:
    """Points on a resource-falling stretch never displace a later branch.

    Each point of a backward stretch is a run of its own that spans no interval
    and carries no line, so it takes no capacity: the branch after the stretch
    still owns `[2, 4]`, and the row reaches `4` at a capacity of two exactly as
    it does at the default capacity.
    """
    backward = np.linspace(1.95, 1.5, 10).tolist()
    grid = [0.0, 1.0, 2.0, *backward, 1.4, 3.0, 4.0]
    value = [0.0, 1.0, 2.0, *([1.0] * 10), 1.0, 3.0, 4.0]

    narrow = _refine_at_capacity(grid=grid, value=value, max_runs=2)
    wide = _refine_at_capacity(grid=grid, value=value, max_runs=24)

    assert wide[0][-1] == 4.0
    assert narrow[3] == wide[3]
    for got, expected in zip(narrow[:3], wide[:3], strict=True):
        np.testing.assert_array_equal(got, expected)


def test_a_chain_within_the_capacity_publishes_an_envelope() -> None:
    """The same chain refines normally once the capacity covers its branches."""
    grid = [10.0, 14.0, 11.0, 17.0, 12.0, 20.0, 13.0, 23.0, 15.0, 26.0]
    _out_grid, _out_policy, _out_value, n_kept = refine_segment_envelope(
        arithmetic="certified",
        endog_grid=jnp.asarray(grid),
        policy=jnp.asarray([1.0] * len(grid)),
        value=jnp.asarray([float(i) for i in range(len(grid))]),
        n_refined=64,
        max_runs=5,
    )
    assert 0 < int(n_kept) <= 64


def test_refinement_is_vmap_compatible() -> None:
    """A batch of candidate rows refines with static shapes."""
    grids = jnp.array([F1_GRID, F1_GRID])
    policies = jnp.array([F1_POLICY, F1_POLICY])
    values = jnp.array([F1_VALUE, F1_VALUE])
    batched = jax.jit(
        jax.vmap(
            lambda g, p, v: refine_segment_envelope(
                arithmetic="certified", endog_grid=g, policy=p, value=v, n_refined=64
            )
        )
    )
    _grid, _policy, _value, n_kept = batched(grids, policies, values)
    assert n_kept.tolist()[0] == n_kept.tolist()[1]


def test_runs_sharing_a_slot_may_touch_at_an_endpoint() -> None:
    """Two branches that only touch at one abscissa do not overlap.

    The third branch, `[3, 10]`, ends exactly where the first, `[10, 12]`,
    begins, and the second lies inside the third, so no cell is covered by more
    than two branches. A capacity of two publishes the envelope a capacity of
    four publishes.
    """
    grid = [10.0, 11.0, 12.0, 5.0, 7.0, 3.0, 10.0]
    value = [5.0, 5.5, 6.0, 1.0, 2.0, 0.0, 4.9]

    narrow = _refine_at_capacity(grid=grid, value=value, max_runs=2)
    wide = _refine_at_capacity(grid=grid, value=value, max_runs=4)

    assert 0 < wide[3] <= 64
    assert narrow[3] == wide[3]
    for got, expected in zip(narrow[:3], wide[:3], strict=True):
        np.testing.assert_array_equal(got, expected)
