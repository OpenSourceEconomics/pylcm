"""Validate given realisations and bind them to call-local transition programs."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.dtypes import canonical_float_dtype
from _lcm.engine import Regime
from _lcm.grids import Grid
from _lcm.params.edges import regime_kernel_params
from _lcm.processes.base import _ContinuousStochasticProcess
from _lcm.processes.iid import _IIDProcess
from _lcm.regime_building.age_normalization import group_periods_by_key
from _lcm.regime_building.processing import _build_next_state_vmapped
from _lcm.simulation.agent_groups import AgentRows, read_only
from _lcm.simulation.initial_conditions import resolve_initial_periods
from _lcm.simulation.memory import SimulationMemory, run_simulation_operation
from _lcm.simulation.operand_placement import AgentArgumentNames
from _lcm.simulation.program_types import _PerAgentFunction
from _lcm.simulation.programs import _AgentTiled, _ArgumentsBoundAtDispatch
from _lcm.time import TimeAxis, describe_step, landing_step, stage_position, step_count
from _lcm.typing import (
    FlatParams,
    QualifiedName,
    ReadOnlyHostArray,
    ReferenceName,
    RegimeName,
    RegimeNamesToIds,
    frozen_host_array,
)
from _lcm.utils.containers import (
    in_message_order,
    invert_regime_ids,
    unique_in_order,
)
from _lcm.utils.counts import sum_counts
from _lcm.utils.error_messages import format_messages
from lcm.exceptions import (
    InvalidInitialConditionsError,
    InvalidSimulationInputError,
    InvalidStateTransitionError,
)
from lcm.grids import DiscreteGrid
from lcm.processes import LogNormalIIDProcess, UniformIIDProcess
from lcm.typing import Bool1D, Float1D, FloatND, Int1D, StateName, UserInitialConditions


def resolve_shock_paths(  # noqa: C901, PLR0912
    *,
    paths: frozendict[StateName, jax.Array | np.ndarray] | None,
    initial: UserInitialConditions,
    regimes: frozendict[RegimeName, Regime],
    post_decision_shocks: frozendict[RegimeName, frozendict[StateName, _IIDProcess]],
    params: FlatParams,
    ages: TimeAxis,
    regime_names_to_ids: RegimeNamesToIds,
    process_code_reads: frozendict[
        RegimeName, frozendict[StateName, _ContinuousStochasticProcess]
    ] = frozendict({}),
) -> tuple[frozendict[StateName, ReadOnlyHostArray], UserInitialConditions]:
    """Check given realisations where an agent may read them; seed entry values.

    A cell `(agent, period)` is checked against a regime's support only when the
    agent may occupy the reading regime then: its starting regime at its starting
    period, and afterwards every regime the simulation graph reaches from there.
    Regime membership after entry is drawn during simulation, so a value is checked
    against every regime the agent can reach in that period; a cell no regime
    can read, such as one before the agent enters, is not checked.

    Continuous processes accept values in their continuous distribution's support,
    including values outside the solve nodes, except in a regime that reads the
    process's node position `<name>_code`: there a value must be one of the
    regime's nodes. Discrete shocks accept exact codes.
    Transition-local and carried draws are dated at the destination step.

    An agent's entry value is replaced by its starting regime's step only when
    its starting regime draws the state.

    Returns:
        The paths in the simulation dtype and the seeded initial conditions.

    """
    if not paths:
        return frozendict({}), initial
    if "age" not in initial or "regime_id" not in initial:
        # Nothing can be read without them; the entry validator reports the gap.
        return frozendict({}), initial
    regime_ids = np.asarray(initial["regime_id"])
    occupancy, starts = _agent_occupancy(
        initial_ages=initial["age"],
        regime_ids=regime_ids,
        ages=ages,
        regimes=regimes,
        regime_names_to_ids=regime_names_to_ids,
    )
    declarations_by_name = frozendict(
        {
            name: _shock_declarations(
                name=name,
                regimes=regimes,
                post_decision_shocks=post_decision_shocks,
                ages=ages,
            )
            for name in paths
        }
    )
    # The name-level checks name every failing path; the per-step checks below
    # stop at the first failing cell of a path.
    errors = tuple(
        error
        for name in in_message_order(paths)
        if (
            error := _shock_path_name_error(
                name=name,
                values=np.asarray(paths[name]),
                declarations=declarations_by_name[name],
                n_agents=len(regime_ids),
            )
        )
    )
    if errors:
        raise InvalidSimulationInputError(format_messages(errors))
    result: dict[StateName, ReadOnlyHostArray] = {}
    seeded = dict(initial)
    for name, path in paths.items():
        declarations = declarations_by_name[name]
        values = np.asarray(path)
        discrete = all(isinstance(grid, DiscreteGrid) for _, grid, _, _ in declarations)
        dtype = np.dtype(np.int32 if discrete else canonical_float_dtype())
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            narrowed = values.astype(dtype)
        for regime_name, grid, reads, held in declarations:
            for reader_step, period in reads:
                readers = occupancy[regime_name][:, reader_step]
                if not readers.any():
                    continue
                if period >= values.shape[-1]:
                    raise InvalidSimulationInputError(
                        f"shock_paths '{name}' does not cover step {period} "
                        f"({describe_step(ages=ages, step=period)}) in regime "
                        f"'{regime_name}'."
                    )
                original, column = (
                    (values[period : period + 1], narrowed[period : period + 1])
                    if values.ndim == 1
                    else (values[readers, period], narrowed[readers, period])
                )
                if not np.all(
                    _admissible(
                        column=original,
                        grid=grid,
                        params=params,
                        regime_name=regime_name,
                        name=name,
                    )
                ):
                    raise InvalidSimulationInputError(
                        f"shock_paths '{name}' has an inadmissible value at "
                        f"{describe_step(ages=ages, step=period)} in regime "
                        f"'{regime_name}'."
                    )
                # Check after narrowing too: overflow/underflow cannot manufacture
                # an admissible path in the format simulation actually consumes.
                valid = np.isfinite(column)
                if discrete:
                    valid &= original == column
                elif isinstance(grid, LogNormalIIDProcess):
                    valid &= column > 0
                if not np.all(valid):
                    raise InvalidSimulationInputError(
                        f"shock_paths '{name}' is not admissible in the simulation "
                        f"dtype at {describe_step(ages=ages, step=period)} in regime "
                        f"'{regime_name}'."
                    )
                coded = process_code_reads.get(regime_name, {}).get(name)
                if held and coded is not None:
                    _fail_if_off_node(
                        values=column,
                        name=name,
                        process=coded,
                        error=InvalidSimulationInputError,
                        where=f"shock_paths '{name}' at "
                        f"{describe_step(ages=ages, step=period)} in regime "
                        f"'{regime_name}'",
                    )
        result[name] = read_only(narrowed)
        seeded |= _seed_entry_values(
            name=name,
            path=narrowed,
            initial=initial,
            draws_at_entry=np.logical_or.reduce(
                [
                    occupancy[regime_name][np.arange(len(starts)), starts]
                    & np.isin(starts, [step for step, _ in reads])
                    for regime_name, _, reads, held in declarations
                    if held
                ]
                + [np.zeros(len(starts), dtype=bool)]
            ),
            starts=starts,
        )
    return frozendict(result), seeded


def fail_if_an_initial_process_code_is_off_node(
    *,
    initial: UserInitialConditions,
    process_code_reads: frozendict[
        RegimeName, frozendict[StateName, _ContinuousStochasticProcess]
    ],
    regime_names_to_ids: RegimeNamesToIds,
) -> None:
    """Refuse an initial process value off the nodes its starting regime reads.

    A regime that reads `<name>_code` reads the position of the node the
    agent holds, which exists only where the value is one of the regime's
    nodes.

    Raises:
        InvalidInitialConditionsError: If an agent starts in such a regime with a
            value on none of its nodes.

    """
    if "regime_id" not in initial:
        return
    regime_ids = np.asarray(initial["regime_id"])
    for regime_name, processes in process_code_reads.items():
        starts_here = regime_ids == int(regime_names_to_ids[regime_name])
        for name, process in processes.items():
            if name in initial and starts_here.any():
                _fail_if_off_node(
                    values=np.asarray(initial[name])[starts_here].astype(
                        canonical_float_dtype()
                    ),
                    name=name,
                    process=process,
                    error=InvalidInitialConditionsError,
                    where=f"initial condition '{name}' in regime '{regime_name}'",
                )


def fail_if_a_held_process_code_is_off_node(
    *,
    states: frozendict[StateName, FloatND],
    processes: frozendict[StateName, _ContinuousStochasticProcess],
    state_order: tuple[StateName, ...],
    holders: Bool1D,
    where: str,
    memory: SimulationMemory | None,
) -> SimulationMemory | None:
    """Refuse a simulated process value off the nodes of the regime reading its code.

    Whatever produced the value (an entry law, a joint transition, a gate's
    fallback projection or a dissolution route), the regime reading
    `<name>_code` takes the position of the node the agent holds, which
    exists only at a node. The off-node holders are counted on the device, so
    only one count per process reaches the host; the columns are copied only to
    name the offending values.

    Args:
        states: The receiving regime's state columns.
        processes: The process states that regime reads the position of.
        state_order: State layout of the receiving regime.
        holders: Rows that hold these states in that regime.
        where: Where the values arise, named in the error.
        memory: The simulation's workspace budget, if any.

    Returns:
        The memory holding the counts.

    Raises:
        InvalidStateTransitionError: If a holder's value is none of the nodes.

    """
    read = tuple(name for name in state_order if name in processes and name in states)
    if not read:
        return memory
    counts, memory = run_simulation_operation(
        memory=memory,
        function=_count_off_node_holders,
        arguments=frozendict(
            {
                "values": tuple(states[name] for name in read),
                "nodes": tuple(_process_nodes(processes[name]) for name in read),
                "holders": holders,
            }
        ),
        agent_arg_names=("values", "holders"),
    )
    for name, count in zip(read, jax.device_get(counts), strict=True):
        if int(count):
            _fail_if_off_node(
                values=np.asarray(states[name])[np.asarray(holders, dtype=bool)],
                name=name,
                process=processes[name],
                error=InvalidStateTransitionError,
                where=f"process '{name}' {where}",
                remedy="Keep the law or projection producing it on the nodes.",
            )
    return memory


def _count_off_node_holders(
    *,
    values: tuple[FloatND, ...],
    nodes: tuple[Float1D, ...],
    holders: Bool1D,
) -> Int1D:
    """Count, per process, the holders whose value is none of its nodes, exactly."""
    return jnp.stack(
        [
            sum_counts(counts=holders & ~jnp.isin(column.astype(points.dtype), points))
            for column, points in zip(values, nodes, strict=True)
        ]
    )


def _process_nodes(process: _ContinuousStochasticProcess) -> Float1D:
    """Return the process's nodes in the simulation's float dtype."""
    return jnp.asarray(process.to_jax(), dtype=canonical_float_dtype())


def _fail_if_off_node(
    *,
    values: np.ndarray,
    name: StateName,
    process: _ContinuousStochasticProcess,
    error: type[
        InvalidSimulationInputError
        | InvalidInitialConditionsError
        | InvalidStateTransitionError
    ],
    where: str,
    remedy: str = "Supply one of its nodes.",
) -> None:
    """Raise `error` where a value is none of the process's nodes, exactly."""
    nodes = np.asarray(_process_nodes(process))
    off = ~np.isin(np.asarray(values, dtype=nodes.dtype), nodes)
    if off.any():
        raise error(
            f"The {where} holds {sorted({float(v) for v in values[off]})}, off the "
            f"process's nodes {nodes.tolist()}: the regime reads its node position "
            f"`{name}_code`, which exists only at a node. {remedy}"
        )


def _seed_entry_values(
    *,
    name: StateName,
    path: np.ndarray,
    initial: UserInitialConditions,
    draws_at_entry: np.ndarray,
    starts: np.ndarray,
) -> frozendict[StateName, np.ndarray]:
    """Take a drawing agent's entry value from its starting regime's step.

    Other agents keep their supplied entry value. When none is supplied and
    some agent's starting regime does not draw the state, nothing is seeded,
    so the entry validator reports the missing state.
    """
    if not draws_at_entry.any():
        return frozendict()
    columns = np.minimum(starts, path.shape[-1] - 1)
    entry = path[columns] if path.ndim == 1 else path[np.arange(len(starts)), columns]
    if name in initial:
        return frozendict(
            {name: np.where(draws_at_entry, entry, np.asarray(initial[name]))}
        )
    return frozendict({name: entry}) if draws_at_entry.all() else frozendict()


def _shock_path_name_error(
    *,
    name: StateName,
    values: np.ndarray,
    declarations: tuple[
        tuple[RegimeName, Grid, tuple[tuple[int, int], ...], bool], ...
    ],
    n_agents: int,
) -> str | None:
    """Return why one shock path is refused as a whole, before any step is read."""
    if not declarations:
        return f"shock_paths state '{name}' is not a simulation shock."
    if values.ndim not in (1, 2) or values.dtype.kind not in "fiu":
        return (
            f"shock_paths '{name}' requires a real array of shape (steps,) "
            "or (agents, steps)."
        )
    if values.ndim != 1 and values.shape[0] != n_agents:
        return (
            f"shock_paths '{name}' has {values.shape[0]} agents; expected {n_agents}."
        )
    discrete = tuple(isinstance(grid, DiscreteGrid) for _, grid, _, _ in declarations)
    if all(discrete) != any(discrete):
        return f"shock_paths '{name}' changes state type."
    return None


def _shock_declarations(
    *,
    name: StateName,
    regimes: frozendict[RegimeName, Regime],
    post_decision_shocks: frozendict[RegimeName, frozendict[StateName, _IIDProcess]],
    ages: TimeAxis,
) -> tuple[tuple[RegimeName, Grid, tuple[tuple[int, int], ...], bool], ...]:
    """List each support, its (reader step, path column) pairs, and whether held."""
    declarations: list[tuple[RegimeName, Grid, tuple[tuple[int, int], ...], bool]] = []
    for regime_name in sorted(regimes):
        regime = regimes[regime_name]
        simulation_periods = tuple(
            sorted(regime.simulation.feasibility_pools_by_period)
        )
        grid = regime.simulation.grids.get(name)
        if (
            grid is not None
            and simulation_periods
            and _draws_state(name=name, regime_name=regime_name, regimes=regimes)
        ):
            declarations.append(
                (
                    regime_name,
                    grid,
                    tuple((step, step) for step in simulation_periods),
                    True,
                )
            )
        local_grid = post_decision_shocks.get(regime_name, {}).get(name, grid)
        local_reads = unique_in_order(
            tuple(
                (step, landing_step(ages=ages, step=step, target=target))
                for step in simulation_periods
                if step < regime.simulation.reachability.n_steps - 1
                for target in regime.simulation.reachability.targets(
                    step=step, source=regime_name
                )
                if target in regime.simulation.transition_plans
                and name not in regimes[target].simulation.grids
                and f"next_{name}"
                in regime.simulation.transition_plans[target].lotteries
            )
        )
        if local_grid is not None and local_reads:
            declarations.append((regime_name, local_grid, tuple(local_reads), False))
    return tuple(declarations)


def _draws_state(
    *, name: StateName, regime_name: RegimeName, regimes: frozendict[RegimeName, Regime]
) -> bool:
    """Whether `regime_name` holds `name` as a stochastic process or a lottery.

    A discrete state is a lottery in a regime that draws it on leaving, or that
    some regime enters with a draw of it.
    """
    grid = regimes[regime_name].simulation.grids.get(name)
    if isinstance(grid, _ContinuousStochasticProcess):
        return True
    if not isinstance(grid, DiscreteGrid):
        return False
    next_name = f"next_{name}"
    return any(
        next_name in plan.lotteries
        for plan in regimes[regime_name].simulation.transition_plans.values()
    ) or any(
        next_name in source.simulation.transition_plans[regime_name].lotteries
        for source in regimes.values()
        if regime_name in source.simulation.transition_plans
    )


def _admissible(
    *,
    column: np.ndarray,
    grid: Grid,
    params: FlatParams,
    regime_name: RegimeName,
    name: StateName,
) -> np.ndarray:
    """Return which values of `column` lie in `grid`'s support."""
    valid = np.isfinite(column)
    if isinstance(grid, DiscreteGrid):
        valid &= np.isin(column, np.asarray(grid.to_jax()))
    elif isinstance(grid, LogNormalIIDProcess):
        valid &= column > 0
    elif isinstance(grid, UniformIIDProcess):
        start = (
            grid.start
            if grid.start is not None
            else params[regime_name][f"{name}__start"]
        )
        stop = (
            grid.stop if grid.stop is not None else params[regime_name][f"{name}__stop"]
        )
        valid &= (column >= start) & (column <= stop)
    return valid


def _agent_entry_steps(
    *,
    ages: TimeAxis,
    initial_ages: jax.Array | np.ndarray,
    regime_ids: np.ndarray,
    regime_names_to_ids: RegimeNamesToIds,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve entry at the starting regime's stage of the initial period."""
    starts, on_grid = resolve_initial_periods(ages=ages, initial_ages=initial_ages)
    starts = np.where(on_grid, starts, 0)
    for regime_name, regime_id in regime_names_to_ids.items():
        if offset := stage_position(ages=ages, regime=regime_name):
            starts[on_grid & (regime_ids == regime_id)] += offset
    return starts, on_grid


def _agent_occupancy(
    *,
    initial_ages: jax.Array | np.ndarray,
    regime_ids: np.ndarray,
    ages: TimeAxis,
    regimes: frozendict[RegimeName, Regime],
    regime_names_to_ids: RegimeNamesToIds,
) -> tuple[frozendict[RegimeName, np.ndarray], np.ndarray]:
    """Return each regime's possible agent-by-step occupancy and the entry steps.

    An agent occupies its starting regime in its starting period and may occupy
    every regime the simulation graph reaches from there. Agents with an
    off-grid age or an unknown regime id occupy nothing; the entry validator
    rejects them.
    """
    starts, on_grid = _agent_entry_steps(
        ages=ages,
        initial_ages=initial_ages,
        regime_ids=regime_ids,
        regime_names_to_ids=regime_names_to_ids,
    )
    names = invert_regime_ids(regime_names_to_ids)
    n_steps = step_count(ages)
    occupancy = {
        name: np.zeros((len(regime_ids), n_steps), dtype=bool) for name in regimes
    }
    for start, regime_id in {
        (int(start), int(regime_id))
        for start, regime_id in zip(starts[on_grid], regime_ids[on_grid], strict=True)
    }:
        rows = on_grid & (starts == start) & (regime_ids == regime_id)
        initial_regime = names.get(regime_id)
        if initial_regime is None or initial_regime not in regimes:
            continue
        pending = frozenset(((start, initial_regime),))
        for step in range(start, n_steps):
            current = frozenset(name for when, name in pending if when == step)
            for name in current:
                occupancy[name][rows, step] = True
            if step + 1 < n_steps:
                plans = tuple(
                    plan
                    for source in in_message_order(current)
                    if (
                        plan := regimes[source].simulation.composition_queries.get(step)
                    )
                    is not None
                )
                actors = current | frozenset(
                    target for plan in plans for target in plan.final_actors
                )
                pending = (
                    frozenset(pair for pair in pending if pair[0] > step)
                    | frozenset(pair for plan in plans for pair in plan.later_landings)
                    | frozenset(
                        (landing_step(ages=ages, step=step, target=target), target)
                        for source in actors
                        for simulation in (regimes[source].simulation,)
                        if step in simulation.feasibility_pools_by_period
                        for target in simulation.reachability.targets(
                            step=step, source=source
                        )
                    )
                )
    return frozendict(occupancy), starts


def kernel_param_names(
    *, regimes: frozendict[RegimeName, Regime], params: FlatParams
) -> frozendict[RegimeName, frozenset[QualifiedName]]:
    """Name the parameters each regime's transition kernels bind by name."""
    return frozendict(
        {
            name: frozenset(regime_kernel_params(flat_params=params, regime_name=name))
            | frozenset(regime.resolved_fixed_params)
            for name, regime in regimes.items()
        }
    )


def bind_shock_path_programs(
    *,
    regimes: frozendict[RegimeName, Regime],
    supplied: frozenset[StateName],
    targeted_supplied_states: frozenset[StateName],
    param_names: frozendict[RegimeName, frozenset[QualifiedName]],
) -> frozendict[RegimeName, Regime]:
    """Replace realised lotteries while retaining solve and decision programs.

    The bound programs depend only on which shocks are supplied and on the
    parameter names; values arrive at dispatch. A regime drawing none of the
    supplied shocks keeps its programs.
    """
    all_grids = frozendict(
        {name: regime.simulation.grids for name, regime in regimes.items()}
    )
    bound = {}
    for name, regime in regimes.items():
        if not any(
            f"next_{state}" in plan.lotteries
            for plan in regime.simulation.transition_plans.values()
            for state in supplied
        ):
            bound[name] = regime
            continue
        pools = regime.simulation.feasibility_pools_by_period
        groups = group_periods_by_key(
            active_periods=tuple(sorted(pools)),
            key=lambda period: id(pools[period][0]),
        )
        built_by_period: dict[int, _PerAgentFunction] = {}
        for periods in groups.values():
            built = _build_next_state_vmapped(
                active_periods=tuple(periods),
                phase_reachability=regime.simulation.reachability,
                source_regime_name=name,
                functions=pools[periods[0]][0],
                transitions=regime.simulation.transitions,
                transition_plans=regime.simulation.transition_plans,
                all_grids=all_grids,
                flat_param_names=param_names[name],
                enable_jit=False,
                supplied_states=supplied,
                targeted_supplied_states=targeted_supplied_states,
            )
            built_by_period.update(built.per_agent_by_period)
        transitions = {
            period: dataclasses.replace(
                program,
                function=functools.partial(
                    _AgentTiled(
                        func=built_by_period[period].function,
                        agent_arg_names=built_by_period[period].agent_arg_names,
                    ),
                    **regime.resolved_fixed_params,
                ),
                argument_builder=_ArgumentsBoundAtDispatch(
                    program_name=program.name,
                    agent_arg_names=built_by_period[period].agent_arg_names,
                    read_arg_names=built_by_period[period].arg_names,
                ),
            )
            for period, program in regime.simulation.programs.transition.items()
        }
        bound[name] = dataclasses.replace(
            regime,
            simulation=dataclasses.replace(
                regime.simulation,
                programs=dataclasses.replace(
                    regime.simulation.programs, transition=frozendict(transitions)
                ),
            ),
        )
    return frozendict(bound)


def shock_path_values(
    *,
    paths: frozendict[StateName, np.ndarray],
    argument_names: tuple[ReferenceName, ...],
    ages: TimeAxis,
    source_step: int,
    agent_slice: slice | AgentRows,
    n_agents: int,
) -> frozendict[ReferenceName, np.ndarray]:
    """Gather original rows, repeating the last real row for inert padding.

    A step beyond the history yields zeros: `resolve_shock_paths` requires every
    column an agent may read, so only a regime no agent occupies can be
    dispatched there, and its agent-masked work needs an operand, not a value.
    """
    result = {}
    for argument in argument_names:
        shock = parse_supplied_shock_argument(argument=argument)
        if shock is None:
            continue
        state, target = shock
        if state not in paths:
            continue
        path = paths[state]
        period = (
            source_step + 1
            if target is None
            else landing_step(ages=ages, step=source_step, target=target)
        )
        if period >= path.shape[-1]:
            result[argument] = np.zeros(n_agents, dtype=path.dtype)
            continue
        if path.ndim == 1:
            result[argument] = np.full(n_agents, path[period], dtype=path.dtype)
        else:
            rows = (
                agent_slice.rows
                if isinstance(agent_slice, AgentRows)
                else np.arange(agent_slice.start or 0, agent_slice.stop)
            )
            result[argument] = path[np.minimum(rows, path.shape[0] - 1), period]
    return frozendict(
        {argument: frozen_host_array(values) for argument, values in result.items()}
    )


def parse_supplied_shock_argument(
    *, argument: ReferenceName
) -> tuple[StateName, RegimeName | None] | None:
    """Decode a path operand, with its destination when the clock has stages."""
    if argument.startswith("supplied_shock__"):
        return argument.removeprefix("supplied_shock__"), None
    if argument.startswith("supplied_target_shock__"):
        target, state = argument.removeprefix("supplied_target_shock__").rsplit(
            "__next_", maxsplit=1
        )
        return state, target
    return None


def supplied_shock_argument_names(
    *, regime: Regime, period: int
) -> tuple[ReferenceName, ...]:
    """Read the exact bound transition's agent argument declaration."""
    program = regime.simulation.programs.transition.get(period)
    if program is None:
        return ()
    builder = program.argument_builder
    if not isinstance(builder, AgentArgumentNames):
        return ()
    return builder.agent_arg_names
