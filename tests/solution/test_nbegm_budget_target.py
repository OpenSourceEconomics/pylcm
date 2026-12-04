"""NBEGM solves against a regime-owned budget node with a domain name.

The continuous-budget EGM path composes the regime's budget from the model DAG.
A real model may name that node for its own domain (`cash_on_hand`, `coh`), not
`resources`. The regime's `LiquidMargin.resources` declaration selects the DAG
node consumed by the solver; the numerical `NBEGM` configuration carries no DAG
role names. Solving the renamed tax toy must reproduce the dense-grid
`GridSearch` value across the asset interior and through the bracket kink.
"""

from collections.abc import Mapping

import numpy as np

from lcm.typing import FloatND, RegimeName
from tests.test_models import nbegm_tax_toy as toy

_LIQUID = np.linspace(0.1, 30.0, 120)
_INTERIOR = (_LIQUID > 1.5) & (_LIQUID < 27.0)


def _solve(
    *, variant: str, n_consumption: int = 120
) -> Mapping[int, Mapping[RegimeName, FloatND]]:
    """Solve the tax toy whose budget node is named `cash_on_hand`."""
    model = toy.build_model(
        variant=variant,
        budget_name="cash_on_hand",
        n_liquid=120,
        liquid_max=30.0,
        n_savings=180,
        savings_max=28.0,
        n_consumption=n_consumption,
    )
    return model.solve(
        params=toy.build_params(budget_name="cash_on_hand"), log_level="debug"
    ).values


def test_nbegm_with_regime_owned_renamed_budget_matches_brute_every_age() -> None:
    """A margin-owned renamed budget solved by NBEGM equals brute at every age."""
    nbegm = _solve(variant="nbegm")
    brute = _solve(variant="brute", n_consumption=1500)
    for period in brute:
        if "alive" not in brute[period] or "alive" not in nbegm[period]:
            continue
        np.testing.assert_allclose(
            np.asarray(nbegm[period]["alive"])[_INTERIOR],
            np.asarray(brute[period]["alive"])[_INTERIOR],
            atol=2e-2,
            rtol=5e-3,
            err_msg=f"period={period}",
        )
