"""NBEGM agreement on a subsidy cliff declared on derived income, with ride-along.

The NBEGM ride-along solver maps a *jump* on the derived `gross_income` to its
per-`kind` asset preimage and solves the jumped budget against the savings-space
continuation. Where the continuation is smooth (the terminal-adjacent working
period, whose next value is the bequest), the jumped-budget solve reproduces the
dense `GridSearch` value across the cliff in both `kind` slices — proving the
per-cell preimage, the savings-space case partition, and the ride-along batching
end-to-end.

The deeper working periods carry a *recurring* jumped continuation: next
period's value itself has the cliff. The transition-aware reader
(`bind_continuation`) reads it side-faithfully — the jump rides inside the carry
as a duplicated abscissa with exact one-sided limits, so a straddling bracket
interpolates between the nearest own-side node and the cliff's side limit and
never averages across the jump. The solve therefore reproduces the dense
`GridSearch` value there too.
"""

from collections.abc import Mapping

import numpy as np

from lcm.typing import FloatND, RegimeName
from tests.test_models import nbegm_jump_ride_along_toy as toy

_N_LIQUID = 160
_LIQUID = np.linspace(0.1, 30.0, _N_LIQUID)
# Cliff preimage per kind code: liquid = fpl_cliff - base_income[kind].
_CLIFF_BY_KIND = (15.0 - 1.0, 15.0 - 4.0)  # (lo, hi)
_EDGE = (_LIQUID > 1.5) & (_LIQUID < 27.0)


def _interior_for_kind(kind: int) -> np.ndarray:
    """Grid-edge interior minus the one cell straddling this slice's cliff."""
    away_from_cliff = np.abs(_LIQUID - _CLIFF_BY_KIND[kind]) > 0.75
    return _EDGE & away_from_cliff


def _solve(
    *, variant: str, n_consumption: int = 160, n_savings: int = 220
) -> Mapping[int, Mapping[RegimeName, FloatND]]:
    """Solve the jump-ride-along toy on the shared comparison grids."""
    model = toy.build_model(
        variant=variant,
        n_liquid=_N_LIQUID,
        liquid_max=30.0,
        n_savings=n_savings,
        savings_max=28.0,
        n_consumption=n_consumption,
    )
    return model.solve(params=toy.build_params(), log_level="debug").values


def _terminal_adjacent_period(
    solved: Mapping[int, Mapping[RegimeName, FloatND]],
) -> int:
    """The largest period in which `alive` is active (its continuation is bequest)."""
    return max(period for period in solved if "alive" in solved[period])


def test_nbegm_jump_matches_brute_across_the_cliff_smooth_continuation() -> None:
    """The jumped derived-income solve equals brute across each slice's cliff.

    At the terminal-adjacent working period the continuation is the smooth
    bequest, so the savings-space jump step is exact: NBEGM matches the dense
    `GridSearch` value across the asset interior of both `kind` slices, through
    each slice's own cliff preimage (away from the single straddling grid cell).
    """
    nbegm = _solve(variant="nbegm")
    brute = _solve(variant="brute", n_consumption=1800)
    period = _terminal_adjacent_period(nbegm)
    brute_v = np.asarray(brute[period]["alive"])
    nbegm_v = np.asarray(nbegm[period]["alive"])
    for kind in range(brute_v.shape[0]):
        interior = _interior_for_kind(kind)
        np.testing.assert_allclose(
            nbegm_v[kind, interior],
            brute_v[kind, interior],
            atol=2e-2,
            rtol=5e-3,
            err_msg=f"period={period} kind={kind}",
        )


def test_nbegm_jump_ride_along_matches_brute_with_a_recurring_jump() -> None:
    """The first period, whose continuation has the cliff, equals brute.

    The best choice below the cliff can lie between two Euler points on opposite
    sides of it, so the agreement needs the whole Euler path of each side.
    `test_nbegm_topology_continuation.py` has the same on a coarser savings grid.
    """
    brute = _solve(variant="brute", n_consumption=1800)
    nbegm = _solve(variant="nbegm", n_savings=880)
    period = min(period for period in brute if "alive" in brute[period])
    kinds = np.arange(len(_CLIFF_BY_KIND))
    interior = np.stack([_interior_for_kind(int(kind)) for kind in kinds])
    np.testing.assert_allclose(
        np.asarray(nbegm[period]["alive"])[interior],
        np.asarray(brute[period]["alive"])[interior],
        atol=2e-2,
        rtol=5e-3,
    )
