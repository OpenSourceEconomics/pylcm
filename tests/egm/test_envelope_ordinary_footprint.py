"""The ordinary envelope reads its candidates without materialising them.

Both arithmetics answer the same question over the same candidate set, and the
ordinary one is the cheaper read per candidate. That saving is only real if the
reduction streams: a comparison that first builds one
`(n_query, n_candidate)` array per channel spends memory the certified path —
whose reduction happens inside its own kernel — never asks for, and the excess
grows with a candidate count the solver does not control.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.egm.nbegm_step import (
    _CandidateParts,
    _envelope_on_nodes,
    nbegm_unified_step_savings,
)
from _lcm.egm.upper_envelope.query import envelope_at_query
from tests.solution._crra_preferences import crra_preferences

_N_QUERY = 256


def _candidates(*, n_candidates: int) -> dict[str, jnp.ndarray]:
    """A single rising branch of `n_candidates` links, plus the query grid."""
    endog = jnp.asarray(np.linspace(0.5, 40.0, n_candidates), dtype=jnp.float32)
    value = jnp.sqrt(endog)
    return {
        "endog_grid": endog,
        "policy": 0.5 * endog,
        "value": value,
        "marginal": 0.5 / jnp.sqrt(endog),
        "segment_id": jnp.zeros_like(endog),
        "x_query": jnp.asarray(np.linspace(0.5, 40.0, _N_QUERY), dtype=jnp.float32),
    }


def _temp_bytes(*, n_candidates: int) -> int:
    """Scratch memory the compiled ordinary envelope reserves for one call."""
    args = _candidates(n_candidates=n_candidates)
    compiled = (
        jax.jit(envelope_at_query, static_argnames=("arithmetic",))
        .lower(arithmetic="ordinary", **args)
        .compile()
    )
    analysis = compiled.memory_analysis()
    assert analysis is not None, "the backend published no memory analysis"
    return analysis.temp_size_in_bytes


def test_the_ordinary_envelope_holds_its_scratch_memory_as_candidates_grow() -> None:
    """Eight times the candidates must not cost eight times the scratch memory.

    A streamed reduction reserves scratch for one block of candidates and the
    running winner, so its footprint is governed by the query count. A reduction
    that materialises every candidate against every query reserves the product,
    and doubling either axis doubles the reservation.
    """
    small = _temp_bytes(n_candidates=512)
    large = _temp_bytes(n_candidates=4096)

    assert large < 2 * small, f"{small=} {large=} ratio={large / small:.1f}"


def _jump_step_temp_bytes(*, n_points: int) -> int:
    """Scratch memory of one savings-space step with one jump."""

    def step(cont_value: jax.Array) -> tuple[jax.Array, ...]:
        solved = nbegm_unified_step_savings(
            cont_value=cont_value,
            cont_marginal=1.0 / (savings + 1.0),
            liquid_grid=jnp.linspace(1.0, 20.0, n_points),
            savings_grid=savings,
            discount_factor=jnp.asarray(0.95),
            preferences=crra_preferences(crra=2.0),
            coh_slopes=jnp.ones(2),
            coh_intercepts=jnp.asarray([3.0, 4.0]),
            breakpoints=jnp.asarray([9.03]),
            jump_positions=(jnp.int32(0),),
            arithmetic="ordinary",
        )
        return tuple(solved)

    savings = jnp.linspace(0.0, 20.0, 2 * n_points)
    analysis = jax.jit(step).lower(jnp.log(savings + 1.0)).compile().memory_analysis()
    assert analysis is not None, "the backend published no memory analysis"
    return analysis.temp_size_in_bytes


def test_a_step_with_a_jump_does_not_pair_every_node_with_every_candidate() -> None:
    """Four times the points in both grids need about four times the scratch memory.

    A step that compares every liquid node with a window of candidates needs a
    thousand numbers per node, which is far above the small grid's own size.
    """
    n_points = 1024
    n_candidates = 2 * (2 * n_points + 2 * n_points)
    per_candidate = _jump_step_temp_bytes(n_points=n_points) / n_candidates
    assert per_candidate < 1000, f"{per_candidate=} bytes"


def _jump_candidates() -> tuple[_CandidateParts, _CandidateParts]:
    """A folded path, a branch that returns to an earlier segment, and points.

    Values are random, so many different candidates win; one branch copies another
    one, so that some nodes have equal best candidates.
    """
    rng = np.random.default_rng(seed=3)
    grid = np.linspace(1.0, 9.0, 41)
    folded = np.concatenate(
        [np.linspace(0.2, 5.0, 30), np.linspace(3.1, 7.7, 20), np.linspace(6.0, 9.9, 9)]
    )
    folded[12] = np.nan
    segment = np.repeat([0.0, 1.0, 2.0], [30, 20, 9])
    segment[13:30] = 0.5
    segment[12] = np.nan
    copied = rng.uniform(size=41)
    copied[7] = -np.inf
    branch_segments = np.where((grid > 3.0) & (grid < 5.0), 3.0, 3.5)
    values = (rng.uniform(size=59), copied, copied, rng.uniform(size=41))
    endogs = (folded, grid, grid, np.where(grid < 4.0, np.nan, grid))
    segments = (
        segment,
        branch_segments,
        np.full(41, 5.0),
        np.where(grid < 4.0, np.nan, 6.0),
    )
    path = _CandidateParts(
        endog=tuple(map(jnp.asarray, endogs)),
        value=tuple(map(jnp.asarray, values)),
        policy=tuple(jnp.asarray(rng.uniform(size=e.size)) for e in endogs),
        marginal=tuple(jnp.asarray(rng.uniform(size=e.size)) for e in endogs),
        segment=tuple(map(jnp.asarray, segments)),
        saving=tuple(jnp.asarray(rng.uniform(size=e.size)) for e in endogs),
    )
    n_points = 3
    pair_grid = np.repeat(grid, 2 * n_points)
    pair_grid[8:10] = np.nan
    pairs = [
        jnp.asarray(np.repeat(rng.uniform(high=0.9, size=41 * n_points), 2))
        for _ in range(4)
    ]
    points = _CandidateParts(
        endog=(jnp.asarray(pair_grid),),
        value=(pairs[0],),
        policy=(pairs[1],),
        marginal=(pairs[2],),
        segment=(jnp.asarray(10.0 + np.repeat(np.arange(41 * n_points), 2)),),
        saving=(pairs[3],),
    )
    return path, points


@pytest.mark.parametrize("with_points", [False, True])
def test_the_search_per_run_finds_the_winner_of_the_whole_bank(
    *, with_points: bool
) -> None:
    """A jump step's envelope equals the read that compares every candidate."""
    path, points = _jump_candidates()
    bank = path + points if with_points else path
    query = jnp.linspace(1.0, 9.0, 41)
    got = _envelope_on_nodes(
        candidates=path,
        liquid_grid=query,
        arithmetic="ordinary",
        points=points if with_points else None,
    )
    expected = envelope_at_query(
        endog_grid=jnp.concatenate(bank.endog),
        policy=jnp.concatenate(bank.policy),
        value=jnp.concatenate(bank.value),
        marginal=jnp.concatenate(bank.marginal),
        segment_id=jnp.concatenate(bank.segment),
        x_query=query,
        arithmetic="ordinary",
        candidate_savings=jnp.concatenate(bank.saving),
    )
    for channel, reference in zip(got, expected, strict=True):
        assert np.isfinite(np.asarray(reference)).all()
        np.testing.assert_array_max_ulp(
            np.asarray(channel), np.asarray(reference), maxulp=4
        )
