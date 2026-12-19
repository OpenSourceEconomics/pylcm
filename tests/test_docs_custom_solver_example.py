"""The solver written out in the custom-solver reference builds and solves.

`docs/reference/custom_solvers.md` presents a minimal out-of-tree solver as the
shape every custom solver starts from. That page earns the claim only while the
example still imports from the public surface, still builds period kernels the
engine accepts, and still publishes the value it says it publishes, so the fence
is executed here instead of read.
"""

import ast
import re
from pathlib import Path
from typing import cast

import jax.numpy as jnp
import numpy as np
import pytest

from lcm import (
    AgeGrid,
    AgeRange,
    DeterministicTransition,
    LinSpacedGrid,
    Model,
    Regime,
    Transition,
    categorical,
)
from lcm.solvers import Solver
from lcm.typing import (
    ContinuousState,
    Float1D,
    ScalarFloat,
    ScalarInt,
)

_PAGE = Path(__file__).parents[1] / "docs" / "reference" / "custom_solvers.md"
_FENCE = re.compile(r"```python\n(.*?)```", re.DOTALL)

_N_PERIODS = 3
_WEALTH = LinSpacedGrid(start=1.0, stop=5.0, n_points=5)


@categorical(ordered=False)
class RegimeId:
    """The two regimes the documented solver is exercised over."""

    alive: ScalarInt
    dead: ScalarInt


def _documented_solver_source() -> str:
    """Return the single Python fence on the custom-solver page."""
    fences = _FENCE.findall(_PAGE.read_text(encoding="utf-8"))
    assert len(fences) == 1, (
        f"expected exactly one Python fence in {_PAGE.name}, found {len(fences)}; "
        "the extraction below would otherwise run whichever block came first"
    )
    return fences[0]


@pytest.fixture(scope="module")
def documented() -> DocumentationNamespace:
    """Execute the documented example and return the names it defines."""
    namespace: DocumentationNamespace = {}
    exec(compile(_documented_solver_source(), str(_PAGE), "exec"), namespace)  # noqa: S102
    return namespace


def _utility(*, wealth: ContinuousState) -> Float1D:
    return wealth


def _next_wealth(*, wealth: ContinuousState) -> Float1D:
    return wealth


def _next_regime(age: ScalarFloat) -> ScalarInt:
    """Leave for the terminal regime at the last living age."""
    return jnp.where(age >= _N_PERIODS - 2, RegimeId.dead, RegimeId.alive)


def _terminal_utility(*, wealth: ContinuousState) -> Float1D:
    return 0.0 * wealth


def test_the_documented_fence_imports_nothing_private() -> None:
    """The exact example contributors copy imports no engine-private module."""
    tree = ast.parse(_documented_solver_source(), filename=str(_PAGE))
    private_imports = [
        node
        for node in ast.walk(tree)
        if (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("_lcm"))
        or (
            isinstance(node, ast.Import)
            and any(alias.name.startswith("_lcm") for alias in node.names)
        )
    ]
    assert private_imports == []


def test_the_documented_page_defines_the_solver_it_describes(
    documented: DocumentationNamespace,
) -> None:
    """The example defines `WealthSolver` and the kernel it dispatches."""
    assert {"WealthSolver", "WealthKernel", "wealth_value"} <= set(documented)


def test_the_documented_solver_publishes_the_wealth_grid_as_its_value(
    documented: DocumentationNamespace,
) -> None:
    """Every alive period's value is the wealth grid, for the member `"self"`."""
    model = Model(
        regimes={
            "alive": Regime(
                states={"wealth": _WEALTH},
                state_transitions={"wealth": _next_wealth},
                functions={"utility": _utility},
                solver=cast("type[Solver]", documented["WealthSolver"])(),
            ),
            "dead": Regime(
                states={"wealth": _WEALTH},
                functions={"utility": _terminal_utility},
            ),
        },
        ages=AgeGrid(start=0, inclusive_stop=_N_PERIODS - 1, step="Y"),
        regime_id_class=RegimeId,
        initial_nodes={0: "alive"},
        edges={
            "alive": Transition(
                targets={
                    "alive": AgeRange(exclusive_stop=_N_PERIODS - 2),
                    "dead": AgeRange(exclusive_stop=_N_PERIODS - 1),
                },
                law=DeterministicTransition(func=_next_regime),
            )
        },
    )
    solution = model.solve(params={"discount_factor": 1.0}, log_level="debug")

    expected = np.asarray(_WEALTH.to_jax())[:, None]
    for period in range(_N_PERIODS - 1):
        np.testing.assert_array_equal(
            np.asarray(solution.values[period]["alive"]), expected
        )


type DocumentationNamespace = dict[str, object]  # noqa: PAN001 - exec creates modules, classes, functions and builtins in one namespace
