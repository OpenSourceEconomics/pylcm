"""Chunked-interval batching preserves the per-interval NBEGM value function.

`nbegm_per_interval_continuation_step_savings` solves one EGM case per liquid
interval and merges the cases with the branch-aware upper envelope. It batches the
intervals in chunks — parallel (`vmap`) within a chunk, sequential (`lax.map`) across
chunks — padding the interval inputs up to a whole number of chunks. The merged
value/marginal/policy must not depend on the chunk size: whether all intervals solve
in one chunk, one per chunk, or anything between, the envelope is the same, because
the padding intervals contribute no live candidate and the segment ids stay unique.
"""

from typing import TypedDict

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest

from _lcm.egm import nbegm_step
from _lcm.egm.nbegm_step import (
    _CHUNK_SIZE,
    nbegm_per_interval_continuation_step_savings,
)
from _lcm.egm.preferences import Preferences
from lcm.typing import Float1D, FloatND, ScalarFloat
from tests.solution._crra_preferences import crra_preferences


class _StepInputs(TypedDict):
    cont_value: FloatND
    cont_marginal: FloatND
    liquid_grid: Float1D
    savings_grid: Float1D
    discount_factor: ScalarFloat
    preferences: Preferences
    coh_slopes: Float1D
    coh_intercepts: Float1D
    breakpoints: Float1D


_CRRA = 2.0
_DISCOUNT = 0.96
_N_SAVINGS = 90
_N_LIQUID = 80


def _utility_of_action(
    consumption: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    return consumption ** (1.0 - _CRRA) / (1.0 - _CRRA)


def _inverse_marginal_utility(marginal_continuation: FloatND) -> FloatND:
    return marginal_continuation ** (-1.0 / _CRRA)


def _build_inputs(n_intervals: int) -> _StepInputs:
    """Build a monotone-continuation per-interval problem with `n_intervals` cases."""
    liquid_grid = jnp.linspace(0.1, 30.0, _N_LIQUID)
    savings_grid = jnp.linspace(0.0, 28.0, _N_SAVINGS)
    breakpoints = jnp.linspace(2.0, 27.0, n_intervals - 1)
    coh_slopes = jnp.linspace(1.0, 1.3, n_intervals)
    coh_intercepts = jnp.linspace(0.5, 2.0, n_intervals)
    base_value = -1.0 / jnp.linspace(0.5, 5.0, _N_SAVINGS)
    base_marginal = jnp.linspace(2.0, 0.05, _N_SAVINGS)
    shift = jnp.linspace(0.0, 1.0, n_intervals)[:, None]
    cont_value = base_value[None, :] + shift
    cont_marginal = base_marginal[None, :] + 0.1 * shift
    return {
        "cont_value": cont_value,
        "cont_marginal": cont_marginal,
        "liquid_grid": liquid_grid,
        "savings_grid": savings_grid,
        "discount_factor": jnp.asarray(_DISCOUNT),
        "preferences": crra_preferences(crra=_CRRA),
        "coh_slopes": coh_slopes,
        "coh_intercepts": coh_intercepts,
        "breakpoints": breakpoints,
    }


def _solve_with_chunk_size(
    *, inputs: _StepInputs, chunk_size: int, monkeypatch: pytest.MonkeyPatch
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    monkeypatch.setattr(nbegm_step, "_CHUNK_SIZE", chunk_size)
    value, marginal, policy = nbegm_per_interval_continuation_step_savings(**inputs)
    return np.asarray(value), np.asarray(marginal), np.asarray(policy)


@pytest.mark.parametrize("n_intervals", [4, 5, 7, 8, 11, 12])
@pytest.mark.parametrize("chunk_size", [1, 3, 4, 5])
def test_value_is_invariant_to_chunk_size(
    *, n_intervals: int, chunk_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The merged value/marginal/policy does not depend on the chunk size.

    A chunk size of one is the fully sequential per-interval merge (no padding, no
    within-chunk parallelism); any larger chunk size pads the interval inputs up to a
    whole number of chunks and solves them in parallel. Both must yield the identical
    value function — the padding intervals stay NaN-dead and the segment ids unique —
    so the solve at `chunk_size` matches the fully sequential reference to floating-
    point tolerance for interval counts that both do and do not divide the chunk size.
    """
    inputs = _build_inputs(n_intervals)
    ref_value, ref_marginal, ref_policy = _solve_with_chunk_size(
        inputs=inputs, chunk_size=1, monkeypatch=monkeypatch
    )
    value, marginal, policy = _solve_with_chunk_size(
        inputs=inputs, chunk_size=chunk_size, monkeypatch=monkeypatch
    )
    np.testing.assert_allclose(value, ref_value, atol=1e-6, rtol=1e-6, equal_nan=True)
    np.testing.assert_allclose(
        marginal, ref_marginal, atol=1e-6, rtol=1e-6, equal_nan=True
    )
    np.testing.assert_allclose(policy, ref_policy, atol=1e-6, rtol=1e-6, equal_nan=True)


def test_solved_value_dominates_the_no_save_corner_where_the_budget_is_covered() -> (
    None
):
    """The merged value is at least the analytic no-save payoff at every liquid point.

    Consuming the point's own cash-on-hand and saving nothing is always feasible over
    the low-to-mid liquid range, so its payoff `u(coh) + beta * cont_value[0]` is a
    lower bound on the envelope. A solve that dropped a covered interval — or merged
    the wrong interval's continuation — falls below it, while a chunk-size-invariant
    NaN would still pass the invariance test. (High-liquid points can legitimately be
    NaN when no interval's coh reaches them; the invariance test guards those.)
    """
    inputs = _build_inputs(n_intervals=12)
    value, _, _ = nbegm_per_interval_continuation_step_savings(**inputs)
    liquid_grid = np.asarray(inputs["liquid_grid"])
    covered = (liquid_grid > 1.0) & (liquid_grid < 15.0)
    interval = np.searchsorted(np.asarray(inputs["breakpoints"]), liquid_grid, "right")
    coh = (
        np.asarray(inputs["coh_slopes"])[interval] * liquid_grid
        + np.asarray(inputs["coh_intercepts"])[interval]
    )
    no_save = (
        _utility_of_action(coh)
        + _DISCOUNT * np.asarray(inputs["cont_value"])[interval, 0]
    )
    np.testing.assert_array_less(no_save[covered] - 1e-6, np.asarray(value)[covered])


def test_chunk_size_is_a_small_positive_constant() -> None:
    """The chunk size is a small, tunable module-level constant of at least two."""
    assert isinstance(_CHUNK_SIZE, int)
    assert 2 <= _CHUNK_SIZE <= 16


@pytest.mark.parametrize("envelope_segment_width", [1, 7, 64])
def test_value_is_invariant_to_envelope_segment_blocking(
    envelope_segment_width: int,
) -> None:
    """The merged value/marginal/policy does not depend on envelope blocking.

    `envelope_segment_width` streams the query envelope over candidate-segment
    blocks instead of materialising the full `(n_query, n_segment)` bracket matrix;
    the reduction is associative, so the result is identical to the unblocked
    envelope for any block size.
    """
    inputs = _build_inputs(n_intervals=8)
    ref = nbegm_per_interval_continuation_step_savings(**inputs)
    blocked = nbegm_per_interval_continuation_step_savings(
        **inputs, envelope_segment_width=envelope_segment_width
    )
    for reference, candidate in zip(ref, blocked, strict=True):
        np.testing.assert_allclose(
            np.asarray(candidate),
            np.asarray(reference),
            atol=1e-6,
            rtol=1e-6,
            equal_nan=True,
        )
