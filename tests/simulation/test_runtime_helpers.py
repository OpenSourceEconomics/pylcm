"""Bind explicit execution owners for tests invoking the engine without a Model."""

import jax
import pandas as pd

from _lcm.engine import Regime
from _lcm.execution.execution_plan import ResolvedExecution
from _lcm.simulation.compile import bind_simulation_runtime
from _lcm.typing import RegimeName, RegimeNamesToIds


def bind_eager_simulation(
    *, regimes: frozendict[RegimeName, Regime]
) -> frozendict[RegimeName, Regime]:
    """Attach a default executor to raw canonical regimes in kernel-level tests."""
    return bind_simulation_runtime(
        regimes=regimes,
        execution=ResolvedExecution(
            device_ids=tuple(device.id for device in jax.devices()),
            sharded_states=frozenset(
                name
                for regime in regimes.values()
                for name in regime.solution.sharded_state_names
            ),
            axis_widths=frozendict({}),
            device_memory_bytes=None,
        ),
        enable_jit=False,
    )


def regime_name_dtype(
    *, regime_names_to_ids: RegimeNamesToIds
) -> frozendict[str, pd.CategoricalDtype]:
    """Return the output dtypes of a result that has no discrete variables."""
    return frozendict(
        {
            "regime_name": pd.CategoricalDtype(
                categories=sorted(
                    regime_names_to_ids, key=regime_names_to_ids.__getitem__
                ),
                ordered=False,
            )
        }
    )
