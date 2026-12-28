"""Admission of an `ExecutionConfig.invariant_block_widths` request.

Blocking a state solves every regime carrying it one code at a time on the
ordinary hard-max `GridSearch` route. A request is checked twice, both times
before anything is lowered:

- `fail_if_invariant_blocking_route_is_unsupported` reads only the
  declarations, before the regimes are built, and refuses what the route
  does not serve;
- `admit_invariant_blocking` runs the placement-independent invariant analysis
  on the built model and refuses a state whose declarations do not establish
  that its value never changes and that no value read crosses its codes.

When the forward phase preserves the state too, forward simulation groups its
agents by the state's code; otherwise it keeps the ungrouped route.
"""

import dataclasses

from _lcm.composition_actions import reached_regimes
from _lcm.engine import Regime
from _lcm.reachability import ModelReachability
from _lcm.regime_building.finalize import FinalizedUserRegime
from _lcm.regime_building.fixed_components import FixedComponentSplit
from _lcm.regime_building.invariant_components import (
    analyze_invariant_components,
    fail_if_invariant_blocking_is_unsafe,
)
from _lcm.regime_law import RegimeLaw, RegimeLaws
from _lcm.simulation.agent_groups import AgentGroupingRoute
from _lcm.solution.backward_induction import _value_axis_names
from _lcm.solution.grid_search import GridSearch
from _lcm.time import TimeAxis, stage_position
from _lcm.typing import RegimeName, StateName
from lcm.exceptions import ExecutionPlanningError
from lcm.execution import InvariantBlockSchedule
from lcm.grids import DiscreteGrid
from lcm.typing import UserAge

_REMEDY = (
    "Remove the state from ExecutionConfig.invariant_block_widths to solve it "
    "unblocked."
)


def bound_state_names(
    *,
    user_regime: FinalizedUserRegime,
    law: RegimeLaw,
    block_widths: frozendict[StateName, int],
    state_names: tuple[StateName, ...],
) -> tuple[StateName, ...]:
    """Return the blocked states one regime evaluates one code at a time.

    A non-terminal regime binds every blocked state it carries on a discrete
    grid. A terminal regime reads no continuation and stays unblocked.
    """
    if law.terminal:
        return ()
    return tuple(
        name
        for name in state_names
        if name in block_widths
        and isinstance(user_regime.states.get(name), DiscreteGrid)
    )


def fail_if_invariant_blocking_route_is_unsupported(
    *,
    user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    laws: RegimeLaws,
    block_widths: frozendict[StateName, int],
    sharded_states: frozenset[StateName],
    schedule: InvariantBlockSchedule = InvariantBlockSchedule.PERIOD_MAJOR,
) -> None:
    """Refuse a request the blocked GridSearch route does not serve.

    Every failed condition is named at once:

    - more than one blocked state;
    - a width other than one, since each block holds a single code;
    - a blocked state that is also sharded;
    - a state no regime declares;
    - a non-terminal regime carrying the state that is solved by another
      solver, or declares taste shocks, members or gated edges, or carries
      the state on a non-discrete grid;
    - under the block-major schedule, no blocked state at all, a non-terminal
      regime that does not carry the blocked state, or a regime that carries it
      on a non-discrete grid: each code is solved as one component. A terminal
      regime without the state is solved again with each code, to the same value.

    Edge-reference reads, and a composition action's reads under the block-major
    schedule, are refused once the regimes are built, where they are resolved.

    Raises:
        ExecutionPlanningError: The request is not served.

    """
    if schedule is InvariantBlockSchedule.BLOCK_MAJOR and not block_widths:
        msg = (
            "ExecutionConfig.invariant_block_schedule=BLOCK_MAJOR solves one code "
            "of a blocked state at a time, but invariant_block_widths names no "
            "state. Name the state in invariant_block_widths, or keep the default "
            "InvariantBlockSchedule.PERIOD_MAJOR."
        )
        raise ExecutionPlanningError(msg)
    if not block_widths:
        return
    failures = [
        *_request_failures(
            user_regimes=user_regimes,
            block_widths=block_widths,
            sharded_states=sharded_states,
        ),
        *(
            failure
            for regime_name, regime in sorted(user_regimes.items())
            # A terminal regime reads no continuation and is solved unblocked.
            if not laws[regime_name].terminal
            for failure in _regime_failures(
                regime_name=regime_name,
                regime=regime,
                law=laws[regime_name],
                carried=tuple(
                    sorted(name for name in block_widths if name in regime.states)
                ),
            )
        ),
        *(
            _block_major_failures(
                user_regimes=user_regimes, laws=laws, block_widths=block_widths
            )
            if schedule is InvariantBlockSchedule.BLOCK_MAJOR
            else ()
        ),
    ]
    if failures:
        msg = (
            "ExecutionConfig.invariant_block_widths cannot be served: "
            + "; ".join(failures)
            + f". {_REMEDY}"
        )
        raise ExecutionPlanningError(msg)


def _request_failures(
    *,
    user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    block_widths: frozendict[StateName, int],
    sharded_states: frozenset[StateName],
) -> tuple[str, ...]:
    """Name what the request itself asks that the route does not serve."""
    failures: list[str] = []
    if len(block_widths) > 1:
        failures.append(
            f"{len(block_widths)} states are blocked; only one state can be blocked"
        )
    for name, width in sorted(block_widths.items()):
        if width != 1 or type(width) is not int:
            failures.append(
                f"state {name!r} has block width {width!r}; only width 1 is supported"
            )
        if name in sharded_states:
            failures.append(
                f"state {name!r} is also sharded; a sharded state cannot be blocked"
            )
        if not any(name in regime.states for regime in user_regimes.values()):
            failures.append(f"no regime declares a state {name!r}")
    return tuple(failures)


def _block_major_failures(
    *,
    user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    laws: RegimeLaws,
    block_widths: frozendict[StateName, int],
) -> tuple[str, ...]:
    """Name every regime the block-major schedule cannot take components of."""
    return tuple(
        sorted(
            (
                f"regime {regime_name!r} does not carry {name!r}, which the "
                "block-major schedule requires of every non-terminal regime"
                if name not in regime.states
                else f"regime {regime_name!r} carries {name!r} on a non-discrete grid"
            )
            for name in block_widths
            for regime_name, regime in user_regimes.items()
            if not isinstance(regime.states.get(name), DiscreteGrid)
            # Left to refuse: a terminal regime that carries the state on another
            # grid, since the route checks the other carriers' grids itself, and a
            # non-terminal regime without the state.
            and (name in regime.states) == laws[regime_name].terminal
        )
    )


def _regime_failures(
    *,
    regime_name: RegimeName,
    regime: FinalizedUserRegime,
    law: RegimeLaw,
    carried: tuple[StateName, ...],
) -> tuple[str, ...]:
    """Name what one non-terminal regime carrying a blocked state declares."""
    if not carried:
        return ()
    checks = (
        (
            not isinstance(regime.solver, GridSearch),
            f"is solved by {type(regime.solver).__name__}, not GridSearch",
        ),
        (regime.taste_shocks is not None, "declares taste shocks"),
        (bool(law.gated_edges), "declares gated edges"),
        *(
            (
                not isinstance(regime.states[name], DiscreteGrid),
                f"carries {name!r} on a non-discrete grid",
            )
            for name in carried
        ),
    )
    return tuple(
        f"regime {regime_name!r} {reason}" for failed, reason in checks if failed
    )


def admit_invariant_blocking(
    *,
    user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    laws: RegimeLaws,
    regimes: frozendict[RegimeName, Regime],
    reachability: ModelReachability,
    initial_nodes: frozenset[tuple[UserAge, RegimeName]],
    ages: TimeAxis,
    fixed_component_splits: frozendict[StateName, FixedComponentSplit],
    block_widths: frozendict[StateName, int],
    schedule: InvariantBlockSchedule = InvariantBlockSchedule.PERIOD_MAJOR,
) -> frozendict[RegimeName, Regime]:
    """Refuse an unsafe solve-phase request and group simulation where certified.

    Nothing is analysed when no state is blocked. Forward simulation groups
    agents by the blocked state only when the simulate phase preserves it as
    well, and every regime draws through the ordinary grid decision: no regime
    declares taste shocks or gated edges, replays a solve payload, or reads a stored
    value that carries the state through its composition action. Any other model
    keeps the ungrouped forward route.

    Returns:
        The regimes, whose forward programs carry the grouping route when
        grouping applies.

    Raises:
        ExecutionPlanningError: The solve-phase request is unsafe.

    """
    if not block_widths:
        return frozendict(regimes)
    if schedule is InvariantBlockSchedule.BLOCK_MAJOR:
        _fail_if_a_regime_drops_the_component_state(
            regimes=regimes, block_widths=block_widths
        )
    components = analyze_invariant_components(
        user_regimes=user_regimes,
        regimes=regimes,
        laws=laws,
        reachability=reachability,
        initial_nodes=initial_nodes,
        ages=ages,
        fixed_component_splits=fixed_component_splits,
    )
    fail_if_invariant_blocking_is_unsafe(
        components=components, block_widths=block_widths, phase="solve"
    )
    (state_name,) = block_widths
    composition_reads = _composition_reads(
        state_name=state_name,
        user_regimes=user_regimes,
        regimes=regimes,
        reachability=reachability,
        ages=ages,
    )
    if composition_reads and schedule is InvariantBlockSchedule.BLOCK_MAJOR:
        msg = (
            "ExecutionConfig.invariant_block_schedule=BLOCK_MAJOR solves one code "
            f"of {state_name!r} at a time, but "
            + "; ".join(
                f"regime {source!r} reads the value of {target!r}"
                for source, target in composition_reads
            )
            + " through its composition action, whose projection can set any code. "
            "Keep the default InvariantBlockSchedule.PERIOD_MAJOR."
        )
        raise ExecutionPlanningError(msg)
    component = components[state_name]
    if (
        composition_reads
        or not component.simulate.eligible
        or any(
            regime.has_taste_shocks
            or regime.gated_edges
            or regime.simulation.replay_route.policy_applicable
            or regime.simulation.external_replay_route is not None
            for regime in regimes.values()
        )
    ):
        return frozendict(regimes)
    route = AgentGroupingRoute(
        state_name=state_name,
        codes=component.codes,
        value_axis_names=_value_axis_names(regimes=frozendict(regimes)),
    )
    return frozendict(
        {
            name: dataclasses.replace(
                regime,
                simulation=dataclasses.replace(
                    regime.simulation,
                    programs=dataclasses.replace(
                        regime.simulation.programs, grouping=route
                    ),
                ),
            )
            for name, regime in regimes.items()
        }
    )


def _composition_reads(
    *,
    state_name: StateName,
    user_regimes: frozendict[RegimeName, FinalizedUserRegime],
    regimes: frozendict[RegimeName, Regime],
    reachability: ModelReachability,
    ages: TimeAxis,
) -> tuple[tuple[RegimeName, RegimeName], ...]:
    """Return the stored values with the state that composition actions read.

    A destination in a later stage is read as its stored value. A destination in
    the same stage is solved on the spot and reads the stored values of its own
    next regimes. A projection sets the destination's states freely, so such a read
    can need any code of the state, whichever code the source is solved for.

    Returns:
        Pairs of the regime that declares the composition action and the regime
        whose stored value it reads, in name order.

    """
    return tuple(
        sorted(
            {
                (source, target)
                for source, user_regime in user_regimes.items()
                if user_regime.composition_action is not None
                for destination in reached_regimes(
                    regime=source, user_regimes=user_regimes
                )
                for target in (
                    (destination,)
                    if stage_position(ages=ages, regime=destination)
                    != stage_position(ages=ages, regime=source)
                    else (
                        *reachability.solution.union_targets(source=destination),
                        *reachability.simulation.union_targets(source=destination),
                    )
                )
                if state_name in regimes[target].solution.state_names
            }
        )
    )


def _fail_if_a_regime_drops_the_component_state(
    *,
    regimes: frozendict[RegimeName, Regime],
    block_widths: frozendict[StateName, int],
) -> None:
    """Refuse the block-major schedule when a non-terminal regime drops the state.

    A regime may declare the state and still never read it, in which case the
    built regime carries no axis for it. Its value is then shared by every
    code, and the component schedule would solve it once per code. A terminal
    regime may do so: its value reads no continuation, and
    `admit_invariant_blocking` refuses one whose composition action reads a stored
    value that carries the state.

    Raises:
        ExecutionPlanningError: A built non-terminal regime's value has no axis
            for the state.

    """
    (state_name,) = block_widths
    dropping = sorted(
        name
        for name, regime in regimes.items()
        if not regime.terminal and state_name not in regime.solution.state_names
    )
    if dropping:
        msg = (
            "ExecutionConfig.invariant_block_schedule=BLOCK_MAJOR requires every "
            f"non-terminal regime's value to carry {state_name!r}, but regimes "
            f"{dropping!r} solve without it. Keep the default "
            "InvariantBlockSchedule.PERIOD_MAJOR for this model."
        )
        raise ExecutionPlanningError(msg)
