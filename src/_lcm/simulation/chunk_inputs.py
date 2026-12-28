"""Own exact shared inputs once, then place only each chunk's narrow operands."""

from dataclasses import dataclass

import jax

from _lcm.engine import Regime, StateActionSpace
from _lcm.params.edges import regime_kernel_params
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.simulation.agent_devices import simulation_agent_devices
from _lcm.simulation.memory import SimulationMemory
from _lcm.simulation.operand_placement import (
    place_simulation_arguments,
    placed_array,
    placed_flat_params,
)
from _lcm.state_action_space import with_simulated_actions
from _lcm.typing import FlatParams, RegimeName, StateName, StateOrActionName
from lcm.typing import (
    ActionName,
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    Float1D,
    Int1D,
    IntND,
)


@dataclass(frozen=True, kw_only=True)
class SimulationCallInputs:
    """Actual parameter/grid owners shared by profiles and every dispatched chunk."""

    devices: tuple[jax.Device, ...]
    flat_params: FlatParams
    base_state_action_spaces: frozendict[RegimeName, StateActionSpace]

    @property
    def array_roots(
        self,
    ) -> tuple[
        FlatParams,
        tuple[
            tuple[
                frozendict[StateName, ContinuousState | DiscreteState],
                frozendict[ActionName, DiscreteAction | ContinuousAction],
            ],
            ...,
        ],
    ]:
        """Expose transient concrete roots without rebuilding a parameterized grid."""
        return (
            self.flat_params,
            tuple(
                (space.states, space.actions)
                for space in self.base_state_action_spaces.values()  # noqa: MOR002 - residency counts buffers by identity
            ),
        )


def prepare_simulation_call_inputs(
    *,
    flat_params: FlatParams,
    regimes: frozendict[RegimeName, Regime],
    device_ids: tuple[int, ...],
    memory: SimulationMemory | None,
    process_grid_resolver: ProcessGridResolver | None = None,
) -> tuple[SimulationCallInputs, SimulationMemory | None]:
    """Complete spaces once and keep their real arrays for the entire call.

    Parameter placement is admitted. Parameter-dependent user/grid evaluation
    remains the existing eager entry boundary; its outputs are charged immediately,
    without claiming those computations were pre-admitted by a compiler profile.
    Also returns the memory holding them.
    """
    devices = simulation_agent_devices(regimes=regimes, device_ids=device_ids)
    shared = place_simulation_arguments(
        arguments=frozendict({"params": flat_params}),
        agent_arg_names=(),
        value_reads=(),
        devices=devices,
        budget_bytes=None if memory is None else memory.budget_bytes,
        live_footprint=None if memory is None else memory.snapshot(),
        budget_devices=() if memory is None else memory.devices,
    )
    flat_params = placed_flat_params(shared["params"])
    if memory is not None:
        memory = memory.with_held(tree=flat_params)
    spaces = {}
    for name, regime in regimes.items():
        space = regime.solution.state_action_space(
            regime_params=regime_kernel_params(
                flat_params=flat_params, regime_name=name
            ),
            process_grid_resolver=process_grid_resolver,
        )
        space = with_simulated_actions(
            space=space,
            solve_grids=regime.solution.grids,
            simulate_grids=regime.simulation.grids,
        )
        spaces[name] = space
        if memory is not None:
            memory = memory.with_held(tree=(space.states, space.actions))
            memory.check_resident()
    return SimulationCallInputs(
        devices=devices,
        flat_params=flat_params,
        base_state_action_spaces=frozendict(spaces),
    ), memory


@dataclass(frozen=True, kw_only=True)
class SimulationChunkInputs:
    """Keep one chunk's shared grids and initial agent operands."""

    devices: tuple[jax.Device, ...]
    """Actual ordered devices that evaluate agents."""
    flat_params: FlatParams
    """Parameters replicated on the agent devices."""
    initial_regime_ids: Int1D
    """Seeded regime ids in agent layout."""
    initial_own_member: Int1D
    """Seeded member roles in agent layout."""
    starting_periods: Int1D
    """Entry periods in agent layout."""
    base_state_action_spaces: frozendict[RegimeName, StateActionSpace]
    """Parameters-completed spaces shared across the chunk's periods."""


def prepare_simulation_chunk_inputs(
    *,
    initial_states: frozendict[StateOrActionName, Float1D | IntND],
    initial_regime_ids: Int1D,
    initial_own_member: Int1D,
    starting_periods: Int1D,
    flat_params: FlatParams,
    regimes: frozendict[RegimeName, Regime],
    device_ids: tuple[int, ...],
    memory: SimulationMemory | None,
    call_inputs: SimulationCallInputs | None = None,
    process_grid_resolver: ProcessGridResolver | None = None,
) -> tuple[SimulationChunkInputs, SimulationMemory | None]:
    """Place narrow initial operands while reusing the call's completed spaces.

    Also returns the memory owning them.
    """
    if memory is not None:
        memory = memory.with_unit_inputs(
            tree=(
                initial_states,
                initial_regime_ids,
                initial_own_member,
                starting_periods,
            )
        )
    if call_inputs is None:
        call_inputs, memory = prepare_simulation_call_inputs(
            flat_params=flat_params,
            regimes=regimes,
            device_ids=device_ids,
            memory=memory,
            process_grid_resolver=process_grid_resolver,
        )
    devices = call_inputs.devices
    flat_params = call_inputs.flat_params
    if memory is not None:
        memory = memory.with_held(tree=flat_params)
    agent_inputs = place_simulation_arguments(
        arguments=frozendict(
            {
                "regime_ids": initial_regime_ids,
                "roles": initial_own_member,
                "starting_periods": starting_periods,
            }
        ),
        agent_arg_names=("regime_ids", "roles", "starting_periods"),
        value_reads=(),
        devices=devices,
        budget_bytes=None if memory is None else memory.budget_bytes,
        live_footprint=None if memory is None else memory.snapshot(),
        budget_devices=() if memory is None else memory.devices,
    )
    initial_regime_ids = placed_array(agent_inputs["regime_ids"])
    initial_own_member = placed_array(agent_inputs["roles"])
    starting_periods = placed_array(agent_inputs["starting_periods"])
    base_state_action_spaces = call_inputs.base_state_action_spaces
    if memory is not None:
        memory = memory.with_chunk_inputs(
            tree=(
                flat_params,
                tuple(
                    (space.states, space.actions)
                    for space in base_state_action_spaces.values()  # noqa: MOR002 - residency counts buffers by identity
                ),
                initial_states,
                initial_regime_ids,
                initial_own_member,
                starting_periods,
            )
        )
        memory.check_resident()
    return SimulationChunkInputs(
        devices=devices,
        flat_params=flat_params,
        initial_regime_ids=initial_regime_ids,
        initial_own_member=initial_own_member,
        starting_periods=starting_periods,
        base_state_action_spaces=base_state_action_spaces,
    ), memory
