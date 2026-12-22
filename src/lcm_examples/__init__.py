"""Canonical example models for PyLCM.

Importable models for documentation, testing, and experimentation.
"""

from collections.abc import Mapping

from lcm import Regime
from lcm.solvers import Solver
from lcm.typing import RegimeName


def with_solver(
    *, regimes: Mapping[RegimeName, Regime], solver: Solver | None
) -> dict[RegimeName, Regime]:
    """Return `regimes`, every one solved by `solver` if one is given."""
    if solver is None:
        return dict(regimes)
    return {name: regime.replace(solver=solver) for name, regime in regimes.items()}
