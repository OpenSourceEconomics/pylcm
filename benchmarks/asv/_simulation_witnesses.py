"""Forward-simulation witnesses shared by the dispatch tests and benchmarks.

Two CPU models cover the two shapes forward simulation has: a multi-regime
model whose states carry a discretised shock process, and a collective model
whose regime transition runs through gated edges. Each builder returns the
model, its params, and initial conditions for a handful of agents.

The module imports no test framework, so a benchmark runner whose environment
holds only the project's runtime dependencies can import it.
"""

import pathlib
import sys
from collections.abc import Callable, Mapping

from jax import numpy as jnp

from lcm import LinSpacedGrid, Model
from lcm.execution import ExecutionConfig
from lcm.typing import UserInitialConditions, UserParams

from ._gpu_mem import (
    factored_solver_kwargs,
    lottery_contraction_kwargs,
    with_factored_grid_search,
    with_lottery_contraction,
)

_REPOSITORY_ROOT = str(pathlib.Path(__file__).resolve().parents[2])
if _REPOSITORY_ROOT not in sys.path:
    # The benchmark runner launches its worker from the benchmark directory, so
    # the shared test models are otherwise not importable.
    sys.path.insert(0, _REPOSITORY_ROOT)

from tests.test_models.processes import (  # noqa: E402
    MultiRegimeId,
    get_multi_regime_model,
    get_multi_regime_params,
)

MULTI_INITIAL_CONDITIONS = {
    "health": jnp.array([0, 1, 0, 1, 0, 1, 0], dtype=jnp.int32),
    "income": jnp.array([0.0, 0.5, -0.3, 0.2, 0.1, -0.1, 0.4]),
    "wealth": jnp.array([1.0, 2.0, 3.0, 1.5, 2.5, 4.0, 1.2]),
    "age": jnp.zeros(7),
    "regime_id": jnp.full(7, MultiRegimeId.work, dtype=jnp.int32),
}


def multi_regime(
    *,
    execution_config: ExecutionConfig | None = None,
    lottery_contraction: bool = False,
    factored_grid_search: bool = False,
) -> tuple[Model, UserParams, UserInitialConditions]:
    """Build the two-non-terminal-regime shock model and its simulate inputs."""
    base = get_multi_regime_model(
        n_periods=6,
        distribution_type="normal",
        execution_config=execution_config or ExecutionConfig(),
    )
    # Five living decisions spend at most 0.75 of the minimum initial wealth 1.0.
    consumption = LinSpacedGrid(start=0.1, stop=0.15, n_points=4)
    regimes = {
        name: regime.replace(actions={"consumption": consumption})
        if name in {"work", "retire"}
        else regime
        for name, regime in base.user_regimes.items()
    }
    if lottery_contraction:
        regimes = with_lottery_contraction(regimes)
    if factored_grid_search:
        regimes = with_factored_grid_search(regimes)
    model = Model(
        regimes=regimes,
        edges=base.edges,
        regime_id_class=MultiRegimeId,
        ages=base.ages,
        fixed_params=dict(base.fixed_params),
        initial_nodes=base.initial_nodes,
        execution_config=execution_config or ExecutionConfig(),
    )
    return (
        model,
        get_multi_regime_params("normal"),
        MULTI_INITIAL_CONDITIONS,
    )


def dissolution(
    *,
    execution_config: ExecutionConfig | None = None,
    lottery_contraction: bool = False,
    factored_grid_search: bool = False,
) -> tuple[Model, UserParams, UserInitialConditions]:
    """Build the collective dissolution model and its simulate inputs."""
    from lcm_examples.collective_regimes import (
        get_dissolution_model,
        get_params,
    )

    model = get_dissolution_model(
        execution_config=execution_config or ExecutionConfig(),
        **(
            lottery_contraction_kwargs(get_dissolution_model)
            if lottery_contraction
            else {}
        ),
        **(
            factored_solver_kwargs(get_dissolution_model)
            if factored_grid_search
            else {}
        ),
    )
    initial_conditions = {
        "wage": jnp.array([1.0, 2.0, 3.0]),
        "age": jnp.zeros(3),
        "regime_id": jnp.full(3, model.regime_names_to_ids["married"], dtype=jnp.int32),
        "own_member": jnp.full(3, model.member_names_to_ids["f"], dtype=jnp.int32),
    }
    return model, get_params(), initial_conditions


WITNESSES: Mapping[
    str, Callable[..., tuple[Model, UserParams, UserInitialConditions]]
] = {
    "dissolution": dissolution,
    "multi_regime": multi_regime,
}
