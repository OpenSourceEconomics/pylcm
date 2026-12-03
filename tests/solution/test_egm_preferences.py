"""The EGM solvers read preferences and the discount factor off the regime itself.

`EGM` assumes no preference family. Felicity, its marginal, and its inverse
marginal come from the regime's own `functions`, and
the discount factor from its Koopmans aggregator — so a regime that declares no
analytic `inverse_marginal_utility` is still solvable (the Euler equation is
inverted numerically), and a regime that declares an aggregator the Euler
inversion cannot represent is rejected rather than silently solved as linear.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from lcm import LinSpacedGrid, Model
from lcm.exceptions import ModelInitializationError
from lcm.koopmans_aggregation import CESAggregator, LinearAggregator
from lcm.solvers import EGM, Solver
from lcm.typing import FloatND
from tests.conftest import DECIMAL_PRECISION
from tests.test_models.deterministic.ds_pension import get_model, get_params

_N_PERIODS = 5

_SAVINGS_GRID = LinSpacedGrid(start=0.0, stop=20.0, n_points=40)


class _HalvedDiscounting(LinearAggregator):
    """`utility + 0.5 * discount_factor * CE`: not the aggregator it subclasses."""

    def __call__(
        self, *, utility: FloatND, CE: FloatND, discount_factor: FloatND
    ) -> FloatND:
        return utility + 0.5 * discount_factor * CE


class _RenamedLinearAggregator(LinearAggregator):
    """`utility + discount_factor * CE` under another class name."""


def _solvers() -> dict[str, Solver]:
    return {"retired": EGM(savings_grid=_SAVINGS_GRID)}


def test_numeric_inverse_reproduces_the_analytic_euler_inversion() -> None:
    """Dropping `inverse_marginal_utility` leaves every solved value unchanged.

    Without the analytic inverse the Euler equation `u'(c) = m` is solved for
    `c` by a bracketed Newton iteration on the regime's own `utility`, which
    reaches the same root the closed form gives.
    """
    analytic = (
        get_model(n_periods=_N_PERIODS, solvers=_solvers())
        .solve(params=get_params(), log_level="debug")
        .values
    )
    numeric = (
        get_model(
            n_periods=_N_PERIODS,
            solvers=_solvers(),
            analytic_inverse_marginal_utility=False,
        )
        .solve(params=get_params(), log_level="debug")
        .values
    )

    for period, regime_to_V in analytic.items():
        for regime, V_arr in regime_to_V.items():
            expected = np.asarray(V_arr)
            got = np.asarray(numeric[period][regime])
            assert_allclose(
                got,
                expected,
                rtol=10.0 ** (-DECIMAL_PRECISION),
                err_msg=f"period {period}, regime {regime!r}",
            )


def test_custom_koopmans_aggregator_is_rejected_by_the_egm_solvers() -> None:
    """An EGM regime whose aggregator is not the default `W` fails to build.

    The Euler inversion hard-codes `W = utility + discount_factor * CE`, so a
    CES aggregator changes the meaning of the solution rather than merely its
    parameters; the model reports that at build time.
    """
    with pytest.raises(ModelInitializationError, match="Koopmans aggregator"):
        get_model(
            n_periods=_N_PERIODS,
            solvers={"retired": _solvers()["retired"]},
            koopmans_aggregator=CESAggregator(),
        )


def test_linear_aggregator_subclass_with_its_own_call_is_rejected_by_egm() -> None:
    """A `LinearAggregator` subclass that redefines `__call__` fails to build.

    The Euler inversion solves `W = utility + discount_factor * CE`, which is
    not what such a subclass computes; the error names the regime, the solver
    and the subclass.
    """
    with pytest.raises(
        ModelInitializationError,
        match=r"Regime 'retired'.*_HalvedDiscounting.*EGM solver",
    ):
        get_model(
            n_periods=_N_PERIODS,
            solvers=_solvers(),
            koopmans_aggregator=_HalvedDiscounting(),
        )


def test_linear_aggregator_subclass_without_its_own_call_builds_under_egm() -> None:
    """A `LinearAggregator` subclass that inherits `__call__` is the default `W`."""
    model = get_model(
        n_periods=_N_PERIODS,
        solvers=_solvers(),
        koopmans_aggregator=_RenamedLinearAggregator(),
    )
    assert isinstance(model, Model)
