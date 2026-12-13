"""Construction-time, solver-independent temporal regime reachability.

This module materializes effective period-indexed graphs from the canonical
coverage and graph-bound support prepared by `_lcm.model_graph.prepare_graph`.
`Model.edges` owns declared connectivity; numerical regime transitions and
`ByAge` supply the available laws. There is no runtime topology pass: the graph
never changes after construction, and runtime probabilities cannot alter it.

Every retained edge in `targets_by_period` is
`EdgeStatus.CONDITIONAL`: no declaration proves unconditional positive probability
independently of states, actions and free runtime parameters. Construction-fixed
exact-zero scalar probability proofs may remove effective edges. Every retained
edge requires a valid state handoff at model construction.

The solve and simulate phases build independent graphs (`ModelReachability.solution`
/ `.simulation`) from graph-declared phase support and canonical demand. They may
retain different edges at the same source period when `Model.edges` is phased.

Solver and simulation runtime code consume this graph (`PhaseReachability.targets`,
`.union_targets`, `.edge_status`, ...) but never infers reachability itself — it does
not call an activity predicate, inspect a declared transition's raw mapping keys, or
derive continuation targets from state-law-bundle keys.
"""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

from _lcm.time import TimeAxis, landing_step
from _lcm.typing import RegimeName
from lcm.transition import StochasticTransition
from lcm.typing import UserAge, UserFunction

type PhaseName = Literal["solution", "simulation"]


class EdgeStatus(IntEnum):
    """Static classification of a declared one-period regime edge.

    No current declaration proves unconditional positive probability
    independently of state, action, and free runtime parameters — a
    per-target mapping with one key is still not such a proof. Every
    retained edge is therefore `CONDITIONAL`; there is no `TRUE` status to
    infer from declaration shape alone.
    """

    FALSE = 0
    CONDITIONAL = 2


@dataclass(frozen=True, kw_only=True)
class PhaseReachability:
    """One phase's immutable regime graph, indexed by step.

    A step is one stage of one period (`Model.period_of_step`); without
    `stages` the step is the period.

    `CONDITIONAL` is retained in `targets_by_period`. It is provenance, not a
    deferred Boolean; there is deliberately no runtime `resolve` method.
    """

    n_steps: int
    regime_names_by_id: tuple[RegimeName, ...]
    active_regimes_by_period: tuple[frozenset[RegimeName], ...]
    candidate_targets_by_source: frozendict[RegimeName, tuple[RegimeName, ...]]
    targets_by_period: tuple[frozendict[RegimeName, tuple[RegimeName, ...]], ...]

    def targets(self, *, step: int, source: RegimeName) -> tuple[RegimeName, ...]:
        """Return retained targets of the edges leaving `source` at `step`."""
        if not 0 <= step < self.n_steps - 1:
            raise IndexError(step)
        return self.targets_by_period[step].get(source, ())

    def has_edge(self, *, step: int, source: RegimeName, target: RegimeName) -> bool:
        """Return whether the static graph contains this step's edge."""
        return (
            self.edge_status(step=step, source=source, target=target)
            != EdgeStatus.FALSE
        )

    def edge_status(
        self, *, step: int, source: RegimeName, target: RegimeName
    ) -> EdgeStatus:
        """Return the construction-time status of a candidate edge.

        A retained edge is `CONDITIONAL`; every other pair is `FALSE`.
        """
        if not 0 <= step < self.n_steps - 1:
            raise IndexError(step)
        if target in self.targets_by_period[step].get(source, ()):
            return EdgeStatus.CONDITIONAL
        return EdgeStatus.FALSE

    def steps_for_edge(
        self, *, source: RegimeName, target: RegimeName
    ) -> tuple[int, ...]:
        """Return all source steps at which the edge is retained."""
        return tuple(
            step
            for step in range(self.n_steps - 1)
            if self.has_edge(step=step, source=source, target=target)
        )

    def union_targets(self, *, source: RegimeName) -> tuple[RegimeName, ...]:
        """Return retained targets over all periods for build-time consumers."""
        retained = {
            target
            for step in range(self.n_steps - 1)
            for target in self.targets(step=step, source=source)
        }
        return tuple(
            t for t in self.candidate_targets_by_source.get(source, ()) if t in retained
        )


@dataclass(frozen=True, kw_only=True)
class ModelReachability:
    """The model's static solve and simulate graphs."""

    solution: PhaseReachability
    simulation: PhaseReachability
    nodes: frozenset[tuple[UserAge, RegimeName]] = frozenset()
    """Exact `(age, regime)` pairs of every solved problem: each pair the
    declared starts can visit, and each pair whose value a solved problem reads."""

    visited_nodes: frozenset[tuple[UserAge, RegimeName]] = frozenset()
    """Exact `(age, regime)` pairs an agent starting at a declared start can
    physically visit; a subset of `nodes`."""

    def for_phase(self, phase: PhaseName) -> PhaseReachability:
        """Select one phase without reconstructing anything."""
        return self.solution if phase == "solution" else self.simulation


def candidate_targets_from_transition[Cell](
    *,
    transition: UserFunction
    | StochasticTransition
    | frozendict[RegimeName, Cell]
    | None,
    all_regime_names: Collection[RegimeName],
) -> frozenset[RegimeName]:
    """Return the static candidate universe declared by one transition.

    * `None`: terminal, no targets.
    * per-target mapping: its keys are the declared candidate universe.
    * vector `StochasticTransition` with `targets`: its declared targets.
    * any other lowered callable or Markov transition: all regimes are
      candidates.

    This reads an engine law, whose period-specific support lives in the model
    graph; pylcm does not infer structural zeros by executing a transition at
    selected states or parameter values.
    """
    if transition is None:
        return frozenset()
    if isinstance(transition, Mapping):
        # A mapping is the per-target form, whose keys are regime names by
        # construction.
        return frozenset(transition)
    targets = getattr(transition, "targets", None)
    if isinstance(transition, StochasticTransition) and targets is not None:
        return frozenset(targets)
    return frozenset(all_regime_names)


def build_phase_reachability(
    *,
    n_steps: int,
    regime_names_by_id: tuple[RegimeName, ...],
    active_periods_by_regime: frozendict[RegimeName, tuple[int, ...]],
    support_by_period: frozendict[RegimeName, frozendict[int, tuple[RegimeName, ...]]],
    terminal_regimes: Collection[RegimeName] = (),
    ages: TimeAxis | None = None,
) -> PhaseReachability:
    """Build one static graph; every retained edge is `CONDITIONAL`.

    A source's retained targets at a period are exactly its declared support
    there. Every declared target must be covered at the period the edge lands
    in, its next occurrence on the clock `ages`; the graph never drops a
    declared target.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be positive")

    regimes = frozenset(active_periods_by_regime)
    if len(regime_names_by_id) != len(regimes) or set(regime_names_by_id) != regimes:
        raise ValueError("Regime IDs must cover each regime exactly once.")
    active = {
        regime: frozenset(steps) for regime, steps in active_periods_by_regime.items()
    }
    unknown_sources = frozenset(support_by_period) - regimes
    unknown_targets = {
        target
        for by_period in support_by_period.values()
        for targets in by_period.values()
        for target in targets
        if target not in regimes
    }
    if unknown_sources or unknown_targets:
        raise ValueError(
            "Declared support contains unknown regimes: "
            f"sources={sorted(unknown_sources)}, targets={sorted(unknown_targets)}"
        )
    uncovered = sorted(
        (source, step, target)
        for source, by_period in support_by_period.items()
        for step, targets in by_period.items()
        for target in targets
        if (
            step + 1
            if ages is None
            else landing_step(ages=ages, step=step, target=target)
        )
        not in active[target]
    )
    if uncovered:
        raise ValueError(
            "Declared targets must be covered at the period they land in; "
            f"(source, period, target) = {uncovered}"
        )

    terminal = frozenset(terminal_regimes)
    candidates = frozendict(
        {
            source: tuple(
                target
                for target in regime_names_by_id
                if any(target in group for group in by_period.values())
            )
            for source, by_period in support_by_period.items()
        }
    )
    active_by_period = tuple(
        frozenset(regime for regime, steps in active.items() if step in steps)
        for step in range(n_steps)
    )

    target_maps: list[frozendict[RegimeName, tuple[RegimeName, ...]]] = []
    for step in range(n_steps - 1):
        period_targets: dict[RegimeName, tuple[RegimeName, ...]] = {}
        for source in regime_names_by_id:
            declared = (
                ()
                if source in terminal or step not in active[source]
                else tuple(support_by_period.get(source, {}).get(step, ()))
            )
            retained = tuple(
                target for target in candidates.get(source, ()) if target in declared
            )
            if retained:
                period_targets[source] = retained
        target_maps.append(frozendict(period_targets))

    return PhaseReachability(
        regime_names_by_id=regime_names_by_id,
        n_steps=n_steps,
        active_regimes_by_period=active_by_period,
        candidate_targets_by_source=candidates,
        targets_by_period=tuple(target_maps),
    )


def build_model_reachability(
    *,
    n_steps: int,
    regime_names_by_id: tuple[RegimeName, ...],
    active_periods_by_regime: frozendict[RegimeName, tuple[int, ...]],
    support_by_phase: frozendict[
        str, frozendict[RegimeName, frozendict[int, tuple[RegimeName, ...]]]
    ],
    terminal_regimes: Collection[RegimeName] = (),
    visited_periods_by_regime: frozendict[RegimeName, tuple[int, ...]] | None = None,
    ages: TimeAxis | None = None,
) -> ModelReachability:
    """Build solve and simulate graphs from the declared per-period support.

    `active_periods_by_regime` must be the single canonical coverage mapping
    computed once at model preparation from the declarations. The simulate
    graph is active only where an agent can be: `visited_periods_by_regime`,
    which defaults to the coverage.
    """
    return ModelReachability(
        solution=build_phase_reachability(
            n_steps=n_steps,
            regime_names_by_id=regime_names_by_id,
            active_periods_by_regime=active_periods_by_regime,
            support_by_period=support_by_phase["solution"],
            terminal_regimes=terminal_regimes,
            ages=ages,
        ),
        simulation=build_phase_reachability(
            n_steps=n_steps,
            regime_names_by_id=regime_names_by_id,
            active_periods_by_regime=(
                active_periods_by_regime
                if visited_periods_by_regime is None
                else visited_periods_by_regime
            ),
            support_by_period=support_by_phase["simulation"],
            terminal_regimes=terminal_regimes,
            ages=ages,
        ),
    )
