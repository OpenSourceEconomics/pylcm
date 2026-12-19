"""Admit addressed scalar-innovation keys for one forward agent chunk."""

import numpy as np

from _lcm.simulation.memory import SimulationMemory, run_simulation_operation
from _lcm.simulation.random_address import (
    RandomAddress,
    draw_window_keys,
    encode_agent_row,
)
from _lcm.typing import PRNGKeyND, read_only_host_array
from lcm.shocks import ShockName


def prepare_current_iid_keys(
    *,
    names: frozenset[ShockName],
    key: PRNGKeyND,
    period: int,
    agent_slice: slice,
    original_n_agents: int,
    memory: SimulationMemory | None,
) -> tuple[frozendict[str, PRNGKeyND], SimulationMemory | None]:
    """Retain row/period/name addresses without materializing physical draws."""
    keys = {}
    # The shock name addresses each draw. The tracker holds equal-sized key
    # arrays for admission and supplies no input to the draw.
    for name in names:  # noqa: MOR006 - one key bank per shock name
        keys[name], memory = run_simulation_operation(
            memory=memory,
            function=draw_window_keys,
            arguments=frozendict(
                {
                    "key": key,
                    "address_words": read_only_host_array(
                        value=RandomAddress(kind="shock", name=name).words(),
                        dtype=np.uint32,
                    ),
                    "agent_start": encode_agent_row(row=agent_slice.start),
                    "last_real_agent": encode_agent_row(row=original_n_agents - 1),
                    "period": np.uint32(period),
                }
            ),
            static_arguments=frozendict(
                {"agent_count": agent_slice.stop - agent_slice.start}
            ),
            agent_outputs=True,
        )
        if memory is not None:
            memory = memory.with_held(tree=frozendict(keys))
    return frozendict(keys), memory
