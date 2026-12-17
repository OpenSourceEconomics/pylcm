"""Simulation-phase state and regime transitions.

These functions apply pre-compiled transition functions to agent arrays during
forward simulation. They are distinct from `_lcm.regime_building`, which compiles
transition functions from user-defined regimes; this module executes them.

"""

import logging
from functools import partial
from typing import cast

import jax
import numpy as np
from dags.tree import qname_from_tree_path
from jax import numpy as jnp
from jax import vmap
from jaxtyping import Array, Int

from _lcm.engine import Regime, StateActionSpace
from _lcm.grids import ContinuousGrid
from _lcm.grids.continuous import _clip_grid_value
from _lcm.off_grid import count_off_grid, off_grid_message, report_off_grid
from _lcm.processes import _ContinuousStochasticProcess
from _lcm.processes.iid import _IIDProcess
from _lcm.processes.joint_normal_lowering import _JointNormalCoordinate
from _lcm.simulation.agent_groups import AgentRows
from _lcm.simulation.memory import (
    SimulationMemory,
    execute_unit_program,
    run_simulation_operation,
)
from _lcm.simulation.output_types import mapping_of, nested_mapping_of
from _lcm.simulation.program_arguments import transition_arguments
from _lcm.simulation.random import generate_simulation_keys
from _lcm.simulation.random_address import RandomAddress, draw_categorical_index
from _lcm.state_action_space import _validate_all_states_present
from _lcm.time import TimeAxis, describe_step, period_of_step, stage_of_step
from _lcm.transition_checks import validate_realized_regime_transition_probs
from _lcm.typing import (
    ActionName,
    FlatRegimeParams,
    PRNGKeyND,
    PytreeValue,
    RegimeName,
    RegimeNamesToIds,
    RegimeStates,
    StateName,
    StatesPerRegime,
)
from _lcm.utils.containers import by_position
from _lcm.utils.counts import sum_counts
from _lcm.utils.logging import validation_enabled
from lcm.exceptions import (
    InvalidRegimeTransitionProbabilitiesError,
    InvalidStateTransitionError,
    OffGridStateError,
)
from lcm.grids import DiscreteGrid
from lcm.typing import (
    Bool1D,
    Float1D,
    FloatND,
    Int1D,
    IntND,
    ScalarFloat,
    ScalarInt,
)


def clip_next_states(
    *,
    states: StatesPerRegime,
    regimes: frozendict[RegimeName, Regime],
    base_spaces: frozendict[RegimeName, StateActionSpace],
    targets: tuple[RegimeName, ...],
    next_period: int,
    source: RegimeName,
    new_regime_ids: Int1D,
    regime_ids: RegimeNamesToIds,
    logger: logging.Logger,
    agents: Bool1D,
    genuine: np.ndarray,
    memory: SimulationMemory | None,
    ages: TimeAxis,
    step: int,
) -> tuple[StatesPerRegime, SimulationMemory | None]:
    """Check raw realized states before applying explicit economic state clipping.

    `agents` selects the rows this source advances; `genuine` additionally marks
    the rows that stand for a distinct real agent, so alignment and grouping
    duplicates are advanced and clipped but never counted. Off-grid reports name
    the period and stage of the source's `step`.
    """
    points: dict[RegimeName, dict[StateName, Float1D]] = {}
    for target in targets:
        regime = regimes[target]
        axes = regime.solution.period_state_axes
        state_points = {
            **base_spaces[target].states,
            **({} if axes is None else axes.get(next_period, {})),
        }
        for name in states[target]:
            grid = regime.simulation.grids[name]
            # A process value beyond its nodes is a state only its own
            # `off_grid` rule acts on; its reads already follow that rule.
            if not isinstance(grid, ContinuousGrid) or (
                isinstance(grid, _ContinuousStochasticProcess)
                and grid.off_grid not in ("raise", "clip_state")
            ):
                continue
            check = validation_enabled(logger) or grid.off_grid == "raise"
            if check or grid.off_grid == "clip_state":
                nodes = (
                    cast("Float1D", state_points[name])
                    if name in state_points
                    else grid.to_jax()
                )
                if check:
                    counts, memory = run_simulation_operation(
                        memory=memory,
                        function=_count_realized_grid_state,
                        arguments=frozendict(
                            {
                                "values": states[target][name],
                                "points": nodes,
                                "agents": agents & genuine,
                                "new_regime_ids": new_regime_ids,
                                "target_id": regime_ids[target],
                            }
                        ),
                        agent_arg_names=("values", "agents", "new_regime_ids"),
                    )
                    if grid.off_grid == "raise" and int(counts[1]):
                        raise OffGridStateError(
                            off_grid_message(
                                count=int(counts[1]),
                                regime=source,
                                target=target,
                                period=period_of_step(ages=ages, step=step),
                                state=name,
                                phase="realized",
                                stage=stage_of_step(ages=ages, step=step),
                            )
                        )
                    report_off_grid(
                        count=int(counts[0]),
                        rule=grid.off_grid,
                        regime=source,
                        target=target,
                        period=period_of_step(ages=ages, step=step),
                        state=name,
                        phase="realized",
                        logger=logger,
                        stage=stage_of_step(ages=ages, step=step),
                    )
                if grid.off_grid == "clip_state":
                    points.setdefault(target, {})[name] = nodes
    if not points:
        return states, memory
    return run_simulation_operation(
        memory=memory,
        function=_clip_next_states,
        arguments=frozendict(
            {
                "states": states,
                "points": frozendict(
                    {target: frozendict(nodes) for target, nodes in points.items()}
                ),
                "agents": agents,
                "new_regime_ids": new_regime_ids,
                "regime_ids": regime_ids,
            }
        ),
        agent_arg_names=("states", "agents", "new_regime_ids"),
        agent_outputs=True,
    )


# A discrete state's codes at any signed integer width.
type _SignedCodes = Int[Array, "..."]


def drawn_code_checks(
    *,
    next_state_names: frozendict[RegimeName, tuple[StateName, ...]],
    regimes: frozendict[RegimeName, Regime],
    targets: tuple[RegimeName, ...],
) -> tuple[tuple[RegimeName, StateName, int], ...]:
    """Return each target's discrete next states, with their number of codes."""
    return tuple(
        (target, name, len(grid.codes))
        for target in targets
        if target in next_state_names
        for name in next_state_names[target]
        if isinstance(grid := regimes[target].simulation.grids.get(name), DiscreteGrid)
    )


def fail_if_drawn_codes_leave_their_grids(
    *,
    next_states: StatesPerRegime,
    regimes: frozendict[RegimeName, Regime],
    targets: tuple[RegimeName, ...],
    source: RegimeName,
    when: str,
    new_regime_ids: Int1D,
    regime_ids: RegimeNamesToIds,
    agents: Bool1D,
    memory: SimulationMemory | None,
) -> SimulationMemory | None:
    """Raise if an agent drawn to a target realizes a code off a discrete grid.

    The check runs on the raw codes and the regime draw, before a gate reads a
    target's value at those codes or reroutes the agent. A continuous source
    state between its grid nodes can produce a code the transition preflight,
    which sees the nodes only, never evaluates.

    Raises:
        InvalidStateTransitionError: A selected, genuine agent drawn to a
            target carries a code outside `0..n-1` of one of its discrete grids.

    """
    checks = drawn_code_checks(
        next_state_names=frozendict(
            {
                target: tuple(
                    name
                    for name in regimes[target].simulation.state_names
                    if name in states
                )
                for target, states in next_states.items()
            }
        ),
        regimes=regimes,
        targets=targets,
    )
    if not checks:
        return memory
    counts, memory = run_simulation_operation(
        memory=memory,
        function=_count_drawn_off_grid_codes,
        arguments=frozendict(
            {
                "codes": tuple(next_states[target][name] for target, name, _ in checks),
                "n_codes": tuple(jnp.int32(size) for _, _, size in checks),
                "target_ids": tuple(regime_ids[target] for target, _, _ in checks),
                "agents": agents,
                "new_regime_ids": new_regime_ids,
            }
        ),
        agent_arg_names=("codes", "agents", "new_regime_ids"),
    )
    for (target, name, _), count in zip(checks, jax.device_get(counts), strict=True):
        if int(count):
            msg = (
                f"In regime {source!r} ({when}), the simulated law of "
                f"{name!r} to regime {target!r} returns a code outside its grid "
                "for an agent drawn there. A continuous state between its grid "
                "nodes can produce such a code; keep the law on its grid."
            )
            raise InvalidStateTransitionError(msg)
    return memory


def _count_drawn_off_grid_codes(
    *,
    codes: tuple[_SignedCodes, ...],
    n_codes: tuple[ScalarInt, ...],
    target_ids: tuple[ScalarInt, ...],
    agents: Bool1D,
    new_regime_ids: Int1D,
) -> Int1D:
    """Count, per check, the agents drawn to its target with a code off its grid.

    A code is off its grid when it lies outside `0..n-1`.
    """
    return jnp.stack(
        [
            sum_counts(
                counts=agents
                & (new_regime_ids == target_id)
                & ((code < 0) | (code >= size))
            )
            for code, size, target_id in zip(codes, n_codes, target_ids, strict=True)
        ]
    )


def _count_realized_grid_state(
    *,
    values: FloatND,
    points: Float1D,
    agents: Bool1D,
    new_regime_ids: Int1D,
    target_id: ScalarInt,
) -> Int1D:
    """Only selected, genuine agents contribute to a raw realized-state count."""
    owned = agents & (new_regime_ids == target_id)
    return jnp.stack(
        [
            count_off_grid(values=values, points=points, feasible=owned),
            sum_counts(counts=owned & ~jnp.isfinite(values)),
        ]
    )


def _clip_next_states(
    *,
    states: StatesPerRegime,
    points: frozendict[RegimeName, frozendict[StateName, Float1D]],
    agents: Bool1D,
    new_regime_ids: Int1D,
    regime_ids: RegimeNamesToIds,
) -> StatesPerRegime:
    """Clip finite values only on the rows this source actually advances."""
    result = {target: dict(values) for target, values in states.items()}
    for target, state_points in points.items():
        for name, nodes in state_points.items():
            raw = states[target][name]
            result[target][name] = jnp.where(
                agents & (new_regime_ids == regime_ids[target]),
                _clip_grid_value(value=raw, points=nodes),
                raw,
            )
    return frozendict({target: frozendict(values) for target, values in result.items()})


def create_regime_state_action_space(
    *,
    regime: Regime,
    regime_states: RegimeStates,
    base: StateActionSpace,
) -> StateActionSpace:
    """Create the state-action space containing only the relevant agents in a regime.

    `base` is the params-completed space
    (`regime.solution.state_action_space(regime_params=...)`); params are
    fixed within one simulate call, so the caller builds it once per regime
    and this function only swaps in the current period's agent states.

    Args:
        regime: The internal regime instance.
        regime_states: State arrays for this regime, keyed by state name.
        base: The params-completed state-action space for the regime.

    Returns:
        The state-action space for the agents in the regime.

    """
    states_for_state_action_space = frozendict(
        {sn: regime_states[sn] for sn in regime.solution.state_names}
    )
    _validate_all_states_present(
        provided_states=states_for_state_action_space,
        required_state_names=frozenset(regime.solution.state_names),
    )

    return base.replace(states=states_for_state_action_space)


def transition_lottery_names(regime: Regime) -> tuple[str, ...]:
    """Bind replay and profiling keys by target ID, then lottery axis."""
    simulation = regime.simulation
    return tuple(
        qname_from_tree_path((target, name))
        for target in simulation.reachability.regime_names_by_id
        if target in simulation.transitions
        for name in simulation.transition_plans[target].lottery_order
        if name in simulation.transitions[target]
    )


def _strip_next_prefix[T](
    *, outputs: frozendict[RegimeName, frozendict[str, T]]
) -> frozendict[RegimeName, frozendict[StateName, T]]:
    """Match DAG outputs to the same carrier fields in profiling and simulation."""
    return frozendict(
        {
            target: frozendict(
                {name.removeprefix("next_"): value for name, value in states.items()}
            )
            for target, states in outputs.items()
        }
    )


def calculate_next_states(
    *,
    current_shocks: frozendict[str, FloatND | IntND] = frozendict({}),
    regime: Regime,
    regimes: frozendict[RegimeName, Regime],
    optimal_actions: frozendict[ActionName, FloatND | IntND],
    period: int,
    age: ScalarInt | ScalarFloat,
    regime_params: FlatRegimeParams,
    states_per_regime: StatesPerRegime,
    state_action_space: StateActionSpace,
    key: PRNGKeyND,
    agents_in_regime: Bool1D,
    n_agents: int,
    agent_slice: slice | AgentRows,
    original_n_agents: int | None = None,
    process_nodes: frozendict[str, PytreeValue] | None = None,
    memory: SimulationMemory | None = None,
    supplied_shocks: frozendict[str, FloatND | np.ndarray] = frozendict({}),
) -> tuple[StatesPerRegime, SimulationMemory | None]:
    """Calculate next period states for agents in a regime.

    Draw addresses use destination period `period + 1`, matching current-period
    IID and entry innovations at that date. The law still reads source-period
    states and actions for persistent and transition-local processes.

    Args:
        regime: The internal regime instance.
        agents_in_regime: Boolean array indicating if agent is in regime.
        optimal_actions: Optimal actions computed for these agents.
        period: Current period.
        age: Age corresponding to current period.
        regime_params: Flat regime parameters.
        states_per_regime: Carrier of current-period state arrays for
            every regime and state, indexed by regime name then state name.
        state_action_space: State-action space for agents in this regime.
        key: JAX random key.
        n_agents: Total number of agents the dispatch sees (the full
            population, possibly padded for sharding). Keys are generated for
            the full population so each agent's draw is independent of how
            agents are chunked.
        agent_slice: Global-index slice, or original rows, of the agents in
            this chunk.
        original_n_agents: Agent count before per-device padding; threaded to
            keep real agents' draws device-count-invariant.

    Returns:
        Updated carrier with next-period state values for agents in this regime,
        entries for other agents left untouched, and the next memory.

    """
    stochastic_next_function_names = transition_lottery_names(regime)

    key, stochastic_variables_keys, memory = generate_simulation_keys(
        key=key,
        names=stochastic_next_function_names,
        n_initial_states=n_agents,
        agent_slice=agent_slice,
        original_n_agents=original_n_agents,
        memory=memory,
        period=period + 1,
        addresses=transition_random_addresses(
            regime=regime, regimes=regimes, names=stochastic_next_function_names
        ),
    )

    # Carried states are true values that the decision's state-action space
    # deliberately excludes. Feed them to the realized transition so it reads
    # each carried state as a leaf — the actual carried value — rather than
    # the solve-phase imputation.
    simulate_only_states = frozendict(
        {
            name: states_per_regime[regime.name][name]
            for name in regime.simulation.carried_grids
        }
    )

    states_with_next_prefix = frozendict()
    if period in regime.simulation.programs.transition:
        transitioned, memory = execute_unit_program(
            programs=regime.simulation.programs,
            family="transition",
            period=period,
            n_agents=len(agents_in_regime),
            arguments=transition_arguments(
                current_shocks=current_shocks,
                states=state_action_space.states,
                carried=simulate_only_states,
                process_nodes=frozendict() if process_nodes is None else process_nodes,
                actions=optimal_actions,
                keys=frozendict({**stochastic_variables_keys, **supplied_shocks}),
                period=jnp.int32(period) if memory is None else np.int32(period),
                age=age,
                params=regime_params,
            ),
            memory=memory,
        )
        states_with_next_prefix = nested_mapping_of(value=transitioned, leaf=jax.Array)
    next_states_per_regime = _strip_next_prefix(outputs=states_with_next_prefix)

    return run_simulation_operation(
        memory=memory,
        function=_advance_states_for_agents,
        arguments=frozendict(
            {
                "states_per_regime": states_per_regime,
                "next_states_per_regime": next_states_per_regime,
                "agent_indices": agents_in_regime,
            }
        ),
        agent_arg_names=(
            "states_per_regime",
            "next_states_per_regime",
            "agent_indices",
        ),
    )


def calculate_next_regime_membership(
    *,
    current_shocks: frozendict[str, FloatND | IntND] = frozendict({}),
    regime: Regime,
    state_action_space: StateActionSpace,
    optimal_actions: frozendict[ActionName, FloatND | IntND],
    period: int,
    ages: TimeAxis,
    age: ScalarInt | ScalarFloat,
    regime_params: FlatRegimeParams,
    regime_names_to_ids: RegimeNamesToIds,
    states_per_regime: StatesPerRegime,
    new_agent_regime_ids: Int1D,
    active_regimes_next_period: tuple[RegimeName, ...],
    key: PRNGKeyND,
    agents_in_regime: Bool1D,
    n_agents: int,
    agent_slice: slice | AgentRows,
    original_n_agents: int | None = None,
    memory: SimulationMemory | None = None,
    runtime_checks: bool = True,
) -> tuple[Int1D, SimulationMemory | None]:
    """Calculate next period regime membership for agents in a regime.

    Computes the probability distribution over regimes for the next period based on
    current states and actions, then draws random regime assignments for each agent.

    Args:
        regime: The internal regime instance.
        state_action_space: State-action space for agents in this regime.
        optimal_actions: Optimal actions computed for these agents.
        period: Current step.
        ages: The model clock, which names the period of the step.
        age: Age corresponding to current period.
        regime_params: Flat regime parameters.
        regime_names_to_ids: Mapping from regime names to integer IDs.
        states_per_regime: Carrier of current-period state arrays for every
            regime and state; supplies the carried values the realized draw
            reads.
        new_agent_regime_ids: Array to update with next regime assignments.
        active_regimes_next_period: Tuple of active regime names in the next period.
        key: JAX random key.
        agents_in_regime: Boolean array indicating if agent is in regime.
        n_agents: Total number of agents the dispatch sees (the full
            population, possibly padded for sharding). Keys are generated for
            the full population so each agent's draw is independent of how
            agents are chunked.
        agent_slice: Global-index slice, or original rows, of the agents in
            this chunk.
        original_n_agents: Agent count before per-device padding; threaded to
            keep real agents' draws device-count-invariant.


    Returns:
        Updated array of regime IDs with next period assignments for agents in this
        regime. The returned array contains regime IDs for all agents, with updates
        only for those in the current regime. Paired with the next memory.

    """
    # The realized draw is built against the published pair-free pool, so it
    # reads each carried state as the agent's true carried value — feed
    # those values like `calculate_next_states` does.
    simulate_only_states = frozendict(
        {
            name: states_per_regime[regime.name][name]
            for name in regime.simulation.carried_grids
        }
    )
    routed, memory = execute_unit_program(
        programs=regime.simulation.programs,
        family="route",
        period=period,
        n_agents=len(agents_in_regime),
        arguments=transition_arguments(
            current_shocks=current_shocks,
            states=state_action_space.states,
            carried=simulate_only_states,
            actions=optimal_actions,
            keys=frozendict({}),
            period=jnp.int32(period) if memory is None else np.int32(period),
            age=age,
            params=regime_params,
        ),
        memory=memory,
    )
    regime_transition_probs = mapping_of(value=routed, leaf=jax.Array)
    # The realized rows are checked on the law's full output, before the
    # projection below could hide mass outside the targets and before the draw,
    # when numerical validation is enabled, independently of output verbosity.
    if runtime_checks:
        memory = validate_realized_regime_transition_probs(
            regime_order=tuple(
                by_position(
                    items=regime_names_to_ids,
                    position=lambda name: regime_names_to_ids[name],
                )
            ),
            regime_transition_probs=regime_transition_probs,
            rows=agents_in_regime,
            active_regimes_next_period=active_regimes_next_period,
            regime_name=regime.name,
            age=age,
            period=period,
            memory=memory,
        )
    # A per-target regime transition's probs dict covers only its declared
    # targets — anything else is structurally unreachable (zero probability).
    active_regime_probs = frozendict(
        {
            r: regime_transition_probs[r]
            for r in active_regimes_next_period
            if r in regime_transition_probs
        }
    )
    if not active_regime_probs:
        # Declaring a target that is never active in an adjacent period is
        # legal — the edge retains no period and owes no state handoff. Standing
        # in such a regime at a period it cannot leave is not: the draw has no
        # candidate to return. Refused here rather than at model build, because
        # the topology alone does not say whether any agent reaches it, and
        # unconditionally rather than under `log_level`, because an empty
        # candidate set makes the draw impossible rather than merely suspect.
        msg = (
            f"Regime '{regime.name}' has no regime to move into after "
            f"{describe_step(ages=ages, step=period)}: none of its declared "
            "transition targets "
            f"({', '.join(repr(name) for name in sorted(regime_transition_probs))}) "
            f"is solved there, and the regimes that are "
            f"({', '.join(repr(name) for name in sorted(active_regimes_next_period))}) "
            f"are not among them. Agents simulated in '{regime.name}' at "
            f"{describe_step(ages=ages, step=period)} (age {age}) have nowhere to "
            "go. Either extend a "
            f"target's schedule to cover that period, or keep '{regime.name}' "
            f"from being occupied there."
        )
        raise InvalidRegimeTransitionProbabilitiesError(msg)

    key, regime_transition_key, memory = generate_simulation_keys(
        key=key,
        names=("regime_transition",),
        n_initial_states=n_agents,
        agent_slice=agent_slice,
        original_n_agents=original_n_agents,
        memory=memory,
        period=period + 1,
        addresses=frozendict(
            {"regime_transition": RandomAddress(kind="regime", name="regime")}
        ),
    )

    next_regime_ids, memory = draw_key_from_dict(
        d=active_regime_probs,
        regime_names_to_ids=regime_names_to_ids,
        keys=regime_transition_key["key_regime_transition"],
        memory=memory,
    )

    return run_simulation_operation(
        memory=memory,
        function=_update_regime_ids,
        arguments=frozendict(
            {
                "agents_in_regime": agents_in_regime,
                "next_regime_ids": next_regime_ids,
                "new_agent_regime_ids": new_agent_regime_ids,
            }
        ),
        agent_arg_names=(
            "agents_in_regime",
            "next_regime_ids",
            "new_agent_regime_ids",
        ),
    )


def draw_key_from_dict(
    *,
    d: frozendict[RegimeName, Float1D],
    regime_names_to_ids: RegimeNamesToIds,
    keys: PRNGKeyND,
    memory: SimulationMemory | None = None,
) -> tuple[Int1D, SimulationMemory | None]:
    """Draw a random key from a dictionary of arrays.

    Args:
        d: Immutable mapping of arrays, all of the same length. The values in the arrays
            represent a probability distribution over the keys. That is, for the
            dictionary {'regime1': jnp.array([0.2, 0.5]),
            'regime2': jnp.array([0.8, 0.5])}, 0.2 + 0.8 = 1.0 and 0.5 + 0.5 = 1.0.
        regime_names_to_ids: Mapping of regime names to regime ids.
        keys: JAX random keys.

    Returns:
        A random key from the dictionary for each entry in the arrays, and the
        next memory.

    """
    # Sorted by regime id, not `d`'s insertion order: the draw for a fixed key
    # must not depend on which order an upstream caller happened to list
    # candidates in (e.g. a reachability graph's alphabetical convention).
    regime_names = by_position(items=d, position=lambda name: regime_names_to_ids[name])
    regime_id_scalars = tuple(
        regime_names_to_ids[regime_name] for regime_name in regime_names
    )
    prob_rows = tuple(d[name] for name in regime_names)
    return run_simulation_operation(
        memory=memory,
        function=_draw_random_regime_ids_from_scalars,
        arguments=frozendict(
            {
                "keys": keys,
                "prob_rows": prob_rows,
                "regime_id_scalars": regime_id_scalars,
            }
        ),
        agent_arg_names=(("keys", "prob_rows") if prob_rows[0].ndim > 0 else ("keys",)),
    )


@jax.jit
def _draw_random_regime_ids_from_scalars(
    *,
    keys: PRNGKeyND,
    prob_rows: tuple[FloatND, ...],
    regime_id_scalars: tuple[ScalarInt, ...],
) -> Int1D:
    """Stage the sorted original ID scalars inside the measured exact draw body."""
    return _draw_random_regime_ids(
        keys=keys,
        prob_rows=prob_rows,
        regime_ids=jnp.asarray(regime_id_scalars, dtype=jnp.int32),
    )


def _update_regime_ids(
    *,
    agents_in_regime: Bool1D,
    next_regime_ids: Int1D,
    new_agent_regime_ids: Int1D,
) -> Int1D:
    """Replace assignments only for agents currently in this source regime."""
    return jnp.where(agents_in_regime, next_regime_ids, new_agent_regime_ids)


@jax.jit
def _draw_random_regime_ids(
    *, keys: PRNGKeyND, prob_rows: tuple[FloatND, ...], regime_ids: Int1D
) -> Int1D:
    """Draw one regime id per agent from per-target probability rows.

    Jitted at module level so the per-agent vmap is traced once per
    (agent-count, target-count) shape instead of on every period-regime
    call — the draw sits in the simulation's inner loop, where re-tracing
    would dominate host time.
    """
    regime_transition_probs = jnp.array(prob_rows).T
    # A regime whose transition reads no per-agent state or action (e.g. it
    # depends only on `age`) yields one unbatched distribution shared by
    # every agent. Broadcast it across the agents' keys so the
    # per-agent draw below sees a probability vector per key.
    if regime_transition_probs.ndim == 1:
        regime_transition_probs = jnp.broadcast_to(
            regime_transition_probs,
            (keys.shape[0], regime_transition_probs.shape[0]),
        )

    return vmap(partial(_draw_random_regime_id, regime_ids=regime_ids), in_axes=(0, 0))(
        keys, regime_transition_probs
    )


# keyword-only-exempt: library-callback=jax.vmap
def _draw_random_regime_id(
    key: PRNGKeyND, p: Float1D, *, regime_ids: Int1D
) -> ScalarInt:
    """Draw one regime id from `regime_ids` with probabilities `p`."""
    return regime_ids[draw_categorical_index(key=key, probabilities=p)]


def transition_random_addresses(
    *, regime: Regime, regimes: frozendict[RegimeName, Regime], names: tuple[str, ...]
) -> frozendict[str, RandomAddress]:
    """Resolve DAG key bindings to path-independent named innovations."""
    addresses = {}
    for name in names:
        target, _, transition = name.partition("__")
        state = transition.removeprefix("next_")
        grid = regimes.get(target, regime).simulation.grids.get(state)
        plan = regime.simulation.transition_plans.get(target)
        lottery = None if plan is None else plan.lotteries.get(transition)
        if lottery is not None and lottery.original_layout is not None:
            # Splitting storage into fixed/rest codes does not rename the
            # authored lottery or change its original-slot sampling address.
            identity = lottery.original_layout.state_name
        elif isinstance(grid, _JointNormalCoordinate):
            coordinate = int(state.removeprefix(f"{grid.group}_normal_"))
            identity = grid.joint.states[coordinate]
        else:
            identity = state if transition.startswith("next_") else f"lottery:{state}"
        addresses[name] = RandomAddress(
            kind="shock" if isinstance(grid, _IIDProcess) else "state",
            name=identity,
        )
    return frozendict(addresses)


def _advance_states_for_agents(
    *,
    states_per_regime: StatesPerRegime,
    next_states_per_regime: StatesPerRegime,
    agent_indices: Bool1D,
) -> StatesPerRegime:
    """Merge next-period state values into the carrier for selected agents.

    The carrier and the per-regime update share the `StatesPerRegime` shape: an
    outer mapping by regime name, an inner mapping by state name. Where
    `agent_indices` is true, the corresponding slot is replaced with the
    matching entry from `next_states_per_regime`; otherwise the carrier value
    is left untouched. Regimes that don't appear in `next_states_per_regime`
    are passed through unchanged.

    Args:
        states_per_regime: Carrier of state arrays prior to this advance,
            indexed by regime name then state name.
        next_states_per_regime: Per-regime next-period state values to merge in,
            indexed by regime name then state name (no `next_` prefix — the
            caller in `calculate_next_states` strips it before invoking).
        agent_indices: Boolean mask selecting which agents' values are
            overwritten by the next-period entries.

    Returns:
        Updated carrier with next-period values written in for selected agents.

    """
    updated: dict[RegimeName, dict[StateName, Float1D | Int1D]] = {
        regime_name: dict(regime_states)
        for regime_name, regime_states in states_per_regime.items()
    }
    for target_regime_name, target_next_states in next_states_per_regime.items():
        for state_name, next_state_values in target_next_states.items():
            current_arr = states_per_regime[target_regime_name][state_name]
            target_dtype = current_arr.dtype
            # Preserve storage dtype only when the transition output is the
            # same numeric kind. Casting across kinds here — an int-stored
            # state fed a float transition output — would silently truncate a
            # value the model computed, so leave JAX's promotion in place and
            # let the widened array reach whoever decides what the state means.
            new_values = (
                next_state_values.astype(target_dtype)
                if next_state_values.dtype.kind == target_dtype.kind
                else next_state_values
            )
            updated[target_regime_name][state_name] = jnp.where(
                agent_indices,
                new_values,
                current_arr,
            )

    return frozendict(
        {
            regime_name: frozendict(regime_states)
            for regime_name, regime_states in updated.items()
        }
    )
