"""Materialize the state and action grids one regime evaluates on.

`create_state_action_space` fills a regime's declared axes with concrete
arrays, substituting a placeholder for any grid whose support only runtime
parameters fix, and fails closed when a declared state has no entry.
"""

import jax.numpy as jnp

from _lcm.engine import StateActionSpace, Variables
from _lcm.grids import Grid
from _lcm.typing import StateName, StateOrActionName
from lcm.grids import IrregSpacedGrid
from lcm.typing import FloatND, IntND


def with_simulated_actions(
    *,
    space: StateActionSpace,
    solve_grids: frozendict[StateOrActionName, Grid],
    simulate_grids: frozendict[StateOrActionName, Grid],
) -> StateActionSpace:
    """Return the space with the actions the simulation chooses from.

    Only an action with one grid per phase differs from the solve's space.
    """
    own = {
        name: simulate_grids[name].to_jax()
        for name in space.continuous_action_names
        if simulate_grids[name] is not solve_grids[name]
    }
    return space.replace(continuous_actions=space.continuous_actions | own)


def create_state_action_space(
    *,
    variables: Variables,
    grids: frozendict[StateOrActionName, Grid],
    states: frozendict[StateName, FloatND | IntND] | None = None,
) -> StateActionSpace:
    """Create a state-action-space.

    Creates the state-action-space for the solution and simulation of a regime. For the
    simulation, states must be provided.

    Args:
        variables: States and actions of the regime with kind/topology/process tags.
        grids: Immutable mapping of variable names to Grid spec objects.
        states: A dictionary of states. If None, the grids as specified in the regime
            are used.

    Returns:
        A state-action-space. Contains the grids of the discrete and continuous actions,
        the states, and the names of the state and action variables in the order they
        appear in the variables container.

    """
    if states is None:
        _states = {
            sn: _grid_to_jax_or_placeholder(grids[sn]) for sn in variables.state_names
        }
    else:
        _validate_all_states_present(
            provided_states=states,
            required_state_names=frozenset(variables.state_names),
        )
        _states = states
    discrete_actions = {
        name: grids[name].to_jax() for name in variables.discrete_action_names
    }
    continuous_actions = {
        name: _grid_to_jax_or_placeholder(grids[name])
        for name in variables.continuous_action_names
    }

    return StateActionSpace(
        states=frozendict(_states),
        discrete_actions=frozendict(discrete_actions),
        continuous_actions=frozendict(continuous_actions),
        continuous_action_names=variables.continuous_action_names,
        state_and_discrete_action_names=variables.state_and_discrete_action_names,
    )


def _grid_to_jax_or_placeholder(grid: Grid) -> FloatND | IntND:
    """Return the grid's points, or a NaN placeholder for runtime-supplied grids.

    `IrregSpacedGrid.to_jax()` raises when its points haven't been supplied — that
    is the right behaviour everywhere except here: the base state-action space
    needs a *shape-correct* array to wire through pytree structures and AOT
    tracing before runtime substitution by
    `regime.solution.state_action_space(regime_params=...)`. NaN (rather than
    zero) makes any accidental computation against the placeholder fail loudly.
    """
    if isinstance(grid, IrregSpacedGrid) and grid.pass_points_at_runtime:
        return jnp.full(grid.n_points, jnp.nan)
    return grid.to_jax()


def _validate_all_states_present(
    *,
    provided_states: frozendict[StateName, FloatND | IntND],
    required_state_names: frozenset[StateName],
) -> None:
    """Check that all states are present in the provided states."""
    provided_state_names = set(provided_states)

    if required_state_names != provided_state_names:
        missing = set(required_state_names) - provided_state_names
        too_many = provided_state_names - required_state_names
        raise ValueError(
            "You need to provide an initial array for each state variable in the "
            f"regime.\n\nMissing initial states: {sorted(missing)}\n",
            f"Provided variables that are not states: {sorted(too_many)}",
        )
