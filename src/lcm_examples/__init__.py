"""Canonical example models for PyLCM.

Importable models for documentation, testing, and experimentation.
"""

from collections.abc import Mapping

from lcm import Regime
from lcm.solvers import GridSearch, Solver
from lcm.typing import RegimeName


def with_lottery_contraction(
    *, regimes: Mapping[RegimeName, Regime], lottery_contraction: bool
) -> dict[RegimeName, Regime]:
    """Return `regimes`, contracting lotteries in plain `GridSearch` regimes if asked.

    A regime declaring another solver, a `GridSearch` subclass such as
    `FactoredGridSearch` included, keeps its solver.
    """
    return {
        name: regime.replace(solver=GridSearch(lottery_contraction=True))
        if lottery_contraction and type(regime.solver) is GridSearch
        else regime
        for name, regime in regimes.items()
    }


def with_solver(
    *, regimes: Mapping[RegimeName, Regime], solver: Solver | None
) -> dict[RegimeName, Regime]:
    """Return `regimes`, every one solved by `solver` if one is given."""
    if solver is None:
        return dict(regimes)
    return {name: regime.replace(solver=solver) for name, regime in regimes.items()}
