"""`SegmentEnvelope` resolves the envelope in the working precision, without a library.

Lines are compared by their rounded values at the two edges of a cell. The tests
state who owns a cell at a tie, check every decision against rational arithmetic,
and solve models with `SegmentEnvelope` and `ExactEnvelope`.
"""

from fractions import Fraction
from typing import Never

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.egm.upper_envelope import get_bracket_finder, get_upper_envelope
from _lcm.egm.upper_envelope._exact_affine import ffi
from _lcm.egm.upper_envelope.cell_hull import hull_owners
from _lcm.egm.upper_envelope.segment_envelope import (
    OwnedEnvelope,
    refine_segment_envelope,
)
from lcm import LinSpacedGrid, Model
from lcm.solvers import DCEGM, NEGM, ExactEnvelope, SegmentEnvelope, SolutionResult
from tests.conftest import EXACT_KERNEL_SKIP_REASON, X64_ENABLED
from tests.test_models import (
    dcegm_paper_twin,
    negm_kinked_toy,
    negm_serviceflow_toy,
)

_DTYPE = np.float64 if X64_ENABLED else np.float32
_EPS = float(np.finfo(_DTYPE).eps)
_LARGEST = float(np.finfo(_DTYPE).max)

type _Line = tuple[float, float]


def _cell(
    *, lines: list[_Line], live: list[bool] | None = None
) -> tuple[list[float], list[int], bool]:
    """Resolve the cell [0, 1] of lines given by their values at its two edges.

    Returns the breakpoints and owners of the pieces with positive width, and
    whether the cell is unresolved.
    """
    n = len(lines)
    bounds, owners, unresolved = jax.jit(
        lambda value: hull_owners(
            arithmetic="ordinary",
            left=jnp.zeros((), _DTYPE),
            right=jnp.ones((), _DTYPE),
            live=jnp.asarray([True] * n if live is None else live),
            low=jnp.arange(n, dtype=jnp.int32) * 2,
            high=jnp.arange(n, dtype=jnp.int32) * 2 + 1,
            endog_grid=jnp.asarray([0.0, 1.0] * n, _DTYPE),
            value=value,
            max_runs=n,
        )
    )(jnp.asarray(lines, _DTYPE).reshape(-1))
    pieces = [i for i in range(n) if float(bounds[i + 1]) > float(bounds[i])]
    return (
        [float(bounds[i]) for i in pieces],
        [int(owners[i]) for i in pieces],
        bool(unresolved),
    )


@pytest.mark.parametrize(
    ("lines", "starts", "owners"),
    [
        pytest.param([(0.0, 0.0), (1.0, 1.0)], [0.0], [1], id="highest-at-left"),
        pytest.param([(1.0, 0.0), (1.0, 2.0)], [0.0], [1], id="tie-left-edge"),
        pytest.param([(1.0, 2.0), (0.0, 2.0)], [0.0], [0], id="tie-right-edge"),
        pytest.param([(1.0, 2.0), (1.0, 2.0)], [0.0], [0], id="same-line-run-order"),
        pytest.param([(1.0, 0.0), (0.0, 1.0)], [0.0, 0.5], [0, 1], id="handover"),
        pytest.param(
            [(4.0, 0.0), (3.0, 3.0), (0.0, 4.0)],
            [0.0, 0.25, 0.75],
            [0, 1, 2],
            id="middle-line-wins-only-inside",
        ),
        pytest.param(
            [(4.0, 0.0), (2.0, 2.0), (0.0, 4.0)],
            [0.0, 0.5],
            [0, 2],
            id="three-lines-through-one-point",
        ),
        pytest.param(
            [(0.0, 8.0), (4.0, 7.0), (6.0, 6.0), (7.0, 4.0)],
            [0.0, 1.0 / 3.0, 2.0 / 3.0, 0.8],
            [3, 2, 1, 0],
            id="three-handovers",
        ),
    ],
)
def test_owners_of_one_cell(
    *, lines: list[_Line], starts: list[float], owners: list[int]
) -> None:
    """The highest line at the left edge owns; ties go by the right edge, then order."""
    got_starts, got_owners, unresolved = _cell(lines=lines)
    assert not unresolved
    assert got_owners == owners
    np.testing.assert_allclose(got_starts, starts, rtol=4 * _EPS)


def test_a_line_that_is_not_live_never_owns() -> None:
    """A slot without a line in this cell is ignored, whatever its operands hold."""
    lines = [(9.0, 9.0), (np.nan, np.inf), (1.0, 2.0)]
    starts, owners, unresolved = _cell(lines=lines, live=[False, False, True])
    assert (starts, owners, unresolved) == ([0.0], [2], False)


@pytest.mark.parametrize(
    "line",
    [
        (np.nan, 1.0),
        (0.0, np.inf),
        (-np.inf, 1.0),
        (-0.75 * _LARGEST, 0.75 * _LARGEST),
    ],
    ids=["nan", "plus-inf", "minus-inf", "overflow"],
)
def test_a_line_without_a_finite_reading_gives_a_nan_row(line: _Line) -> None:
    """One unreadable line withholds the whole row and marks it as not publishable."""
    lines: list[_Line] = [(1.0, 0.0), line]
    if np.isnan(line[0]):
        # A NaN candidate is dead by convention, so only the cell can meet one.
        assert _cell(lines=lines)[2]
        return
    *row, n_kept = refine_segment_envelope(
        arithmetic="ordinary",
        endog_grid=jnp.asarray([0.0, 1.0, 0.0, 1.0], _DTYPE),
        policy=jnp.ones(4, _DTYPE),
        value=jnp.asarray(lines, _DTYPE).reshape(-1),
        n_refined=8,
        max_runs=2,
    )
    assert int(n_kept) > 8
    assert all(np.all(np.isnan(channel)) for channel in row)


_N_LINES = 6


def _random_cells(n_cells: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lines over the cell [1, 2]: random, tied, nearly tied and repeated ones."""
    rng = np.random.default_rng(seed=0)
    grid = np.empty((n_cells, 2 * _N_LINES), _DTYPE)
    grid[:, ::2] = 1 - rng.random((n_cells, _N_LINES)) / 2
    grid[:, 1::2] = 2 + rng.random((n_cells, _N_LINES)) / 2
    value = rng.normal(size=grid.shape).astype(_DTYPE)
    kind = np.arange(n_cells) % 4
    tied, near, repeated = kind == 1, kind == 2, kind == 3
    grid[tied] = np.tile([1, 2], _N_LINES)
    value[tied] = rng.integers(-2, 3, value[tied].shape)
    value[near] = 1 + rng.integers(-3, 4, value[near].shape) * _EPS
    value[repeated] = np.tile(value[repeated][:, :2], _N_LINES)
    live = rng.random((n_cells, _N_LINES)) < 0.8
    live[:, 0] |= ~live.any(axis=1)
    return grid, value, live


def _worst_loss(
    *,
    grid: np.ndarray,
    value: np.ndarray,
    live: np.ndarray,
    bounds: np.ndarray,
    owners: np.ndarray,
) -> float:
    """How far any owner lies below the true maximum, in rational arithmetic."""

    def read(*, cell: int, line: int, at: Fraction) -> Fraction:
        x0, x1 = (Fraction(float(x)) for x in grid[cell, 2 * line : 2 * line + 2])
        v0, v1 = (Fraction(float(v)) for v in value[cell, 2 * line : 2 * line + 2])
        return v0 + (at - x0) / (x1 - x0) * (v1 - v0)

    worst = Fraction(0)
    for cell in range(len(grid)):
        for piece in range(_N_LINES):
            start, stop = (Fraction(float(b)) for b in bounds[cell, piece : piece + 2])
            if stop <= start:
                continue
            for at in (start, (start + stop) / 2, stop):
                highest = max(
                    read(cell=cell, line=line, at=at)
                    for line in np.flatnonzero(live[cell]).tolist()
                )
                owned = read(cell=cell, line=int(owners[cell, piece]), at=at)
                worst = max(worst, highest - owned)
    return float(worst)


def test_every_owner_is_highest_up_to_rounding() -> None:
    """No owner lies below the true maximum by more than rounding, ties included.

    The same check rejects the owners of the cells read in reverse order, so it can
    tell a wrong owner from a rounded one.
    """
    grid, value, live = _random_cells(n_cells=800)
    resolve = jax.jit(
        jax.vmap(
            lambda live_lines, endog_grid, values: hull_owners(
                arithmetic="ordinary",
                left=jnp.ones((), _DTYPE),
                right=jnp.full((), 2.0, _DTYPE),
                live=live_lines,
                low=jnp.arange(_N_LINES, dtype=jnp.int32) * 2,
                high=jnp.arange(_N_LINES, dtype=jnp.int32) * 2 + 1,
                endog_grid=endog_grid,
                value=values,
                max_runs=_N_LINES,
            )
        )
    )
    bounds, owners, unresolved = map(np.asarray, resolve(live, grid, value))
    assert not unresolved.any()
    assert np.sum((np.diff(bounds, axis=1) > 0).sum(axis=1) >= 3) > 50
    assert np.all(np.take_along_axis(live, owners, axis=1))

    loss = _worst_loss(grid=grid, value=value, live=live, bounds=bounds, owners=owners)
    assert loss <= 8 * _EPS
    wrong = _worst_loss(
        grid=grid, value=value, live=live, bounds=bounds, owners=owners[:, ::-1]
    )
    assert wrong > 0.1


def _random_chains(*, n_rows: int, near_ties: bool) -> tuple[np.ndarray, ...]:
    """Folding candidate rows: four overlapping runs of eight candidates each."""
    rng = np.random.default_rng(seed=1)
    shape = (n_rows, 4, 8)
    steps = rng.uniform(0.1, 1.0, shape)
    grid = np.cumsum(steps, axis=-1) - rng.uniform(0.0, 1.0, (n_rows, 4, 1))
    slope = np.array([0.2, 0.5, 0.9, 1.4]).reshape(1, 4, 1)
    value = slope * (grid - 2.5) + 0.02 * rng.normal(size=shape)
    if near_ties:
        value = grid + rng.integers(-2, 3, shape) * _EPS
    policy = np.broadcast_to(1.0 / slope, shape)
    return tuple(a.reshape(n_rows, -1).astype(_DTYPE) for a in (grid, policy, value))


@pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)
@pytest.mark.parametrize("near_ties", [False, True])
def test_values_agree_with_exact_comparisons(*, near_ties: bool) -> None:
    """Rows of both envelopes read the same up to rounding at every resource level."""
    grid, policy, value = _random_chains(n_rows=60, near_ties=near_ties)

    def values_at(*, envelope: SegmentEnvelope | ExactEnvelope) -> np.ndarray:
        backend = get_upper_envelope(solver=_solver(envelope=envelope), n_refined=200)
        refine = jax.jit(
            jax.vmap(
                lambda g, p, v: backend(
                    endog_grid=g, policy=p, value=v, marginal_utility=p, savings=g
                )
            )
        )
        rows, _policy, row_values, n_kept = map(np.asarray, refine(grid, policy, value))
        assert np.all(n_kept <= 200)
        return np.array(
            [
                np.interp(np.linspace(1.0, 3.0, 301), x[:n], v[:n])
                for x, v, n in zip(rows, row_values, n_kept, strict=True)
            ]
        )

    np.testing.assert_allclose(
        values_at(envelope=SegmentEnvelope()),
        values_at(envelope=ExactEnvelope()),
        rtol=0.0,
        atol=64 * _EPS * float(np.max(np.abs(value))),
    )


def _solver(*, envelope: SegmentEnvelope | ExactEnvelope) -> DCEGM:
    """Return a minimal solver that selects `envelope`."""
    return DCEGM(
        savings_grid=LinSpacedGrid(start=0.0, stop=2.0, n_points=3), envelope=envelope
    )


def test_owned_row_and_bracket_keep_the_winning_links_saving() -> None:
    """Saving, owner and side of each node come from the line that owns it."""
    solver = _solver(envelope=SegmentEnvelope())
    row = jnp.asarray([0.0, 2.0, 0.0, 2.0], _DTYPE)
    policy = jnp.asarray([10.0, 12.0, 20.0, 22.0], _DTYPE)
    value = jnp.asarray([2.0, 0.0, 0.0, 2.0], _DTYPE)
    savings = jnp.asarray([101.0, 105.0, 201.0, 209.0], _DTYPE)

    owned = get_upper_envelope(solver=solver, n_refined=8, publish_provenance=True)(
        endog_grid=row,
        policy=policy,
        value=value,
        marginal_utility=policy,
        savings=savings,
    )
    assert isinstance(owned, OwnedEnvelope)
    assert int(owned.n_kept) == 4
    np.testing.assert_array_equal(owned.grid[:4], [0, 1, 1, 2])
    np.testing.assert_array_equal(owned.savings[:4], [101, 103, 205, 209])
    np.testing.assert_array_equal(owned.owner_id[:4], [0, 0, 1, 1])
    np.testing.assert_array_equal(owned.side_id[:4], [1, -1, 1, -1])
    np.testing.assert_array_equal(owned.link_valid[:3], [True, False, True])

    bracket = get_bracket_finder(solver=solver, n_refined=8, publish_provenance=True)(
        endog_grid=row,
        policy=policy,
        value=value,
        marginal_utility=policy,
        savings=savings,
        x_query=jnp.asarray(1.5, _DTYPE),
    )
    assert bool(bracket.read_supported)
    assert int(bracket.owner_id) == 1
    np.testing.assert_array_equal(bracket.savings, 207.0)


def _dcegm_model(*, envelope: SegmentEnvelope | ExactEnvelope) -> Model:
    """Build a retirement model whose work choice folds the candidate row."""
    return dcegm_paper_twin.build_dcegm_model(
        savings_grid=LinSpacedGrid(start=0.0, stop=50.0, n_points=100),
        envelope=envelope,
    )


def _assert_values_agree(*, got: SolutionResult, expected: SolutionResult) -> None:
    """Values differ by rounding relative to the largest value of their regime."""
    for period, regimes in expected.values.items():
        for name, values in regimes.items():
            largest = float(
                np.max(np.abs(values), where=np.isfinite(values), initial=1)
            )
            np.testing.assert_allclose(
                got.values[period][name], values, rtol=0.0, atol=64 * _EPS * largest
            )


@pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)
def test_a_dcegm_model_has_the_same_values_under_both_envelopes() -> None:
    """A discrete-choice model solves to the same values up to rounding."""
    segment, exact = (
        _dcegm_model(envelope=envelope).solve(
            params=dcegm_paper_twin.get_params(taste_shock_scale=0.01), log_level="off"
        )
        for envelope in (SegmentEnvelope(), ExactEnvelope())
    )
    _assert_values_agree(got=segment, expected=exact)


@pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)
def test_a_negm_model_has_the_same_values_under_both_envelopes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A two-asset model with an adjustment choice solves to the same values."""

    def solve(envelope: SegmentEnvelope | ExactEnvelope) -> SolutionResult:
        solver = NEGM(
            inner=DCEGM(
                savings_grid=negm_serviceflow_toy.SAVINGS_GRID, envelope=envelope
            ),
            outer_grid=negm_serviceflow_toy.OUTER_GRID,
        )
        monkeypatch.setattr(negm_serviceflow_toy, "NEGM_SOLVER", solver)
        return negm_serviceflow_toy.build_negm_model().solve(
            params={"discount_factor": 0.95, "alive": {}}, log_level="off"
        )

    _assert_values_agree(got=solve(SegmentEnvelope()), expected=solve(ExactEnvelope()))


def test_default_models_build_and_solve_without_the_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the default envelope neither `Model` nor `solve` asks for the library."""

    def refuse() -> Never:
        raise AssertionError("The default envelope asked for the compiled library.")

    monkeypatch.setattr(ffi, "kernel_available_for_current_backend", lambda: False)
    monkeypatch.setattr(ffi, "_ensure_registered", refuse)

    model = negm_kinked_toy.build_model()
    solution = model.solve(
        params={"discount_factor": 0.95, "alive": {}}, log_level="off"
    )
    assert np.all(np.isfinite(solution.values[0]["alive"]))
