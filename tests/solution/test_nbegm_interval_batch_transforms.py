"""Interval batching survives every transform and optional path the step offers.

The batch width partitions which intervals solve together. It is not part of the
problem, so it must not change the answer under any JAX transform, nor interact
with the optional cash-on-hand grid, save-to-cliff candidates, or envelope
blocking. Each case here fixes one of those and varies only the batch width,
including widths that leave a remainder and widths wider than the interval count.
"""

from typing import NotRequired, TypedDict, Unpack

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.egm import nbegm_step
from _lcm.egm.nbegm_step import nbegm_per_interval_continuation_step_savings
from _lcm.egm.preferences import Preferences
from lcm.typing import Float1D, FloatND, ScalarFloat
from tests.solution._crra_preferences import crra_preferences


class _Inputs(TypedDict):
    cont_value: FloatND
    cont_marginal: FloatND
    liquid_grid: Float1D
    savings_grid: Float1D
    discount_factor: ScalarFloat
    preferences: Preferences
    coh_slopes: Float1D
    coh_intercepts: Float1D
    breakpoints: Float1D


class _Options(TypedDict):
    coh_grid: NotRequired[Float1D | None]
    extra_savings: NotRequired[FloatND | None]
    extra_cont_value: NotRequired[FloatND | None]
    envelope_segment_width: NotRequired[int]


_CRRA = 2.0
_DISCOUNT = 0.96
_N_SAVINGS = 50
_N_LIQUID = 40


def _build_inputs(n_intervals: int) -> _Inputs:
    base_value = -1.0 / jnp.linspace(0.5, 5.0, _N_SAVINGS)
    base_marginal = jnp.linspace(2.0, 0.05, _N_SAVINGS)
    shift = jnp.linspace(0.0, 1.0, n_intervals)[:, None]
    return {
        "cont_value": base_value[None, :] + shift,
        "cont_marginal": base_marginal[None, :] + 0.1 * shift,
        "liquid_grid": jnp.linspace(0.1, 30.0, _N_LIQUID),
        "savings_grid": jnp.linspace(0.0, 28.0, _N_SAVINGS),
        "discount_factor": jnp.asarray(_DISCOUNT),
        "preferences": crra_preferences(crra=_CRRA),
        "coh_slopes": jnp.linspace(1.0, 1.3, n_intervals),
        "coh_intercepts": jnp.linspace(0.5, 2.0, n_intervals),
        "breakpoints": jnp.linspace(2.0, 27.0, n_intervals - 1),
    }


def _assert_same(*, got: tuple[FloatND, ...], expected: tuple[FloatND, ...]) -> None:
    for candidate, reference in zip(got, expected, strict=True):
        np.testing.assert_allclose(
            np.asarray(candidate),
            np.asarray(reference),
            atol=1e-6,
            rtol=1e-6,
            equal_nan=True,
        )


def _solve_at(
    *,
    inputs: _Inputs,
    chunk_size: int,
    monkeypatch: pytest.MonkeyPatch,
    **extra: Unpack[_Options],
) -> tuple[Float1D, Float1D, Float1D]:
    monkeypatch.setattr(nbegm_step, "_CHUNK_SIZE", chunk_size)
    return nbegm_per_interval_continuation_step_savings(**inputs, **extra)


# Interval counts that divide four, leave one over, leave three over, and fall
# below a batch width of six.
_COUNTS = [4, 5, 7, 3]


@pytest.mark.parametrize("n_intervals", _COUNTS)
@pytest.mark.parametrize("chunk_size", [1, 4, 6])
def test_eager_solve_is_invariant_to_the_batch_width(
    *, n_intervals: int, chunk_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Outside `jit`, the batch width does not change value, marginal, or policy."""
    inputs = _build_inputs(n_intervals)
    with jax.disable_jit():
        reference = _solve_at(inputs=inputs, chunk_size=1, monkeypatch=monkeypatch)
        got = _solve_at(inputs=inputs, chunk_size=chunk_size, monkeypatch=monkeypatch)
    _assert_same(got=got, expected=reference)


@pytest.mark.parametrize("n_intervals", _COUNTS)
@pytest.mark.parametrize("chunk_size", [1, 4, 6])
def test_jitted_solve_matches_the_eager_solve(
    *, n_intervals: int, chunk_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compiling the step changes nothing the batch width could interact with."""
    inputs = _build_inputs(n_intervals)
    with jax.disable_jit():
        reference = _solve_at(
            inputs=inputs, chunk_size=chunk_size, monkeypatch=monkeypatch
        )

    monkeypatch.setattr(nbegm_step, "_CHUNK_SIZE", chunk_size)
    arrays = {
        name: value
        for name, value in inputs.items()
        # The preference bundle carries Python callables, so it is supplied
        # inside the closure rather than traced as an argument.
        if name != "preferences"
    }

    def solve(**kwargs: FloatND) -> tuple[Float1D, Float1D, Float1D]:
        return nbegm_per_interval_continuation_step_savings(  # ty: ignore[no-matching-overload] - one value type for all keyword arrays cannot name each slot
            **kwargs,
            preferences=crra_preferences(crra=_CRRA),
        )

    _assert_same(got=jax.jit(solve)(**arrays), expected=reference)


@pytest.mark.parametrize("chunk_size", [1, 4, 6])
def test_vmapped_solve_matches_the_per_member_solve(
    *, chunk_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mapping the step over a batch of problems agrees with solving them singly.

    `vmap` adds an axis outside the interval axis the batching partitions, so the
    two must not interact: each member's answer is what that member gets alone.
    """
    inputs = _build_inputs(n_intervals=5)
    monkeypatch.setattr(nbegm_step, "_CHUNK_SIZE", chunk_size)
    offsets = jnp.asarray([0.0, 0.25])

    def solve(cont_value: FloatND) -> tuple[Float1D, Float1D, Float1D]:
        return nbegm_per_interval_continuation_step_savings(  # ty: ignore[no-matching-overload] - the merged mapping loses the TypedDict slot types
            **{**inputs, "cont_value": cont_value}
        )

    stacked = jnp.stack([inputs["cont_value"] + offset for offset in offsets])
    batched = jax.vmap(solve)(stacked)
    for member, offset in enumerate(offsets):
        expected = solve(inputs["cont_value"] + offset)
        _assert_same(got=tuple(part[member] for part in batched), expected=expected)


@pytest.mark.parametrize("n_intervals", _COUNTS)
@pytest.mark.parametrize("chunk_size", [1, 6])
def test_an_explicit_cash_on_hand_grid_is_invariant_to_the_batch_width(
    *, n_intervals: int, chunk_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Supplying `coh_grid` does not make the answer depend on the batch width."""
    inputs = _build_inputs(n_intervals)
    # True cash-on-hand at each liquid grid point, so one entry per liquid point.
    coh_grid = 1.15 * inputs["liquid_grid"] + 0.75
    reference = _solve_at(
        inputs=inputs, chunk_size=1, monkeypatch=monkeypatch, coh_grid=coh_grid
    )
    got = _solve_at(
        inputs=inputs, chunk_size=chunk_size, monkeypatch=monkeypatch, coh_grid=coh_grid
    )
    _assert_same(got=got, expected=reference)


@pytest.mark.parametrize("n_intervals", _COUNTS)
@pytest.mark.parametrize("chunk_size", [1, 6])
def test_save_to_cliff_candidates_are_invariant_to_the_batch_width(
    *, n_intervals: int, chunk_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The extra save-to-cliff candidates keep their own segment block.

    Their block base is derived from the padded interval count, so the batch
    width moves the base — but the candidates it labels, and the value they
    produce, must not move with it.
    """
    inputs = _build_inputs(n_intervals)
    extra_savings = jnp.linspace(0.5, 26.0, 12)
    extra_cont_value = jnp.broadcast_to(
        -1.0 / jnp.linspace(0.6, 4.0, 12), (n_intervals, 12)
    )
    extra: _Options = {
        "extra_savings": extra_savings,
        "extra_cont_value": extra_cont_value,
    }
    reference = _solve_at(inputs=inputs, chunk_size=1, monkeypatch=monkeypatch, **extra)
    got = _solve_at(
        inputs=inputs, chunk_size=chunk_size, monkeypatch=monkeypatch, **extra
    )
    _assert_same(got=got, expected=reference)


@pytest.mark.parametrize("chunk_size", [1, 4, 6])
@pytest.mark.parametrize("envelope_segment_width", [0, 7])
def test_envelope_blocking_and_batch_width_do_not_interact(
    *, chunk_size: int, envelope_segment_width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streaming the envelope over segment blocks is orthogonal to interval batching."""
    inputs = _build_inputs(n_intervals=7)
    reference = _solve_at(
        inputs=inputs,
        chunk_size=1,
        monkeypatch=monkeypatch,
        envelope_segment_width=0,
    )
    got = _solve_at(
        inputs=inputs,
        chunk_size=chunk_size,
        monkeypatch=monkeypatch,
        envelope_segment_width=envelope_segment_width,
    )
    _assert_same(got=got, expected=reference)
