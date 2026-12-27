"""Reject ambiguous time declarations before DAG compilation or specialization."""

import functools
import inspect
from collections.abc import Iterator, Mapping
from typing import cast

from _lcm.model_graph import GraphEdges
from _lcm.params.temporal import temporal_parameter_names
from _lcm.processes import _ContinuousStochasticProcess
from _lcm.regime_building.schedules import RegimeTransitionLaw
from _lcm.regime_law import RegimeLaws
from _lcm.shock_registry import iter_declared_callables
from _lcm.time import ModelTime, TimeAxis, coordinate_kind, format_age
from _lcm.utils.functools import is_user_function
from lcm.composition_actions import CompositionAction, Consent
from lcm.consumption_savings_regime import _EGMFamilyRegime
from lcm.decoupled import koopmans_aggregator_variants
from lcm.exceptions import ModelInitializationError
from lcm.koopmans_aggregation import LinearAggregator
from lcm.phased import Phased
from lcm.regime import (
    ActionEntry,
    ConstraintEntry,
    FunctionEntry,
    Regime,
    StateEntry,
    StateTransitionEntry,
)
from lcm.shocks import ShockGroup, ShockGroupName
from lcm.transition import (
    AgeSpecializedFunction,
    AgeSpecializedGrid,
    ByAge,
    PeriodSpecializedFunction,
    PeriodSpecializedGrid,
)
from lcm.typing import RegimeName, UserAge, UserFunction
lazy from lcm.transition import ByPeriod

# A declaration the walk visits: a regime slot value or a regime law, or a
# mapping of them.
type _Declaration = (
    FunctionEntry
    | ConstraintEntry
    | StateEntry
    | ActionEntry
    | StateTransitionEntry
    | RegimeTransitionLaw
    | frozendict[str, _Declaration]
)


def _declarations(value: _Declaration) -> Iterator[_Declaration]:
    if isinstance(value, Mapping):
        for key in sorted(value):
            yield from _declarations(value[key])
    elif isinstance(value, Phased):
        yield from _declarations(value.solve)
        yield from _declarations(value.simulate)
    elif isinstance(value, ByAge):
        yield value
        for item in value.laws:
            yield from _declarations(item)
    else:
        yield value


def validate_time_declarations(
    *, regimes: frozendict[str, Regime], laws: RegimeLaws, ages: TimeAxis
) -> None:
    """Keep period and age markers distinct, and temporal slots as parameters."""
    for name in sorted(regimes):
        regime = regimes[name]
        functions = {**regime.decomposed_functions, **regime.decomposed_constraints}
        wired = (
            set(functions)
            | set(regime.states)
            | set(regime.actions)
            | {f"next_{state}" for state in regime.state_transitions}
            | {"age", "period", "next_regime"}
        )
        # Broadcast states without a law can still be pruned; inspect declarations
        # without collecting a complete transition DAG at this early boundary.
        for entry in (
            *(functions[key] for key in sorted(functions)),
            *(regime.states[key] for key in sorted(regime.states)),
            *(regime.actions[key] for key in sorted(regime.actions)),
            *(
                regime.state_transitions[key]
                for key in sorted(regime.state_transitions)
            ),
            laws[name].transition,
        ):
            for declaration in _declarations(entry):
                if isinstance(
                    declaration, (AgeSpecializedFunction, AgeSpecializedGrid, ByAge)
                ):
                    is_period = isinstance(
                        declaration,
                        (PeriodSpecializedFunction, PeriodSpecializedGrid, ByPeriod),
                    )
                    if is_period != (coordinate_kind(ages) == "period"):
                        raise ModelInitializationError(
                            f"Regime {name!r}: {type(declaration).__name__} has the "
                            "wrong coordinate kind for a "
                            f"{coordinate_kind(ages)} model."
                        )
                if is_user_function(declaration):
                    conflicts = temporal_parameter_names(declaration) & wired
                    if conflicts:
                        raise ModelInitializationError(
                            f"Regime {name!r}: temporal parameter(s) "
                            f"{sorted(conflicts)} name a state or DAG node; "
                            "only parameter arguments may be declared."
                        )


def validate_stages(  # noqa: C901, PLR0912, PLR0915 - one pass over the regimes' edges and composition actions
    *,
    regimes: frozendict[RegimeName, Regime],
    laws: RegimeLaws,
    edges: GraphEdges,
    time: ModelTime,
    shocks: frozendict[ShockGroupName, ShockGroup],
    koopmans_aggregator: UserFunction,
) -> tuple[frozendict[RegimeName, frozenset[int]], frozenset[RegimeName]]:
    """Refuse declarations that break the order of the stages within a period.

    An edge lands at its target's next occurrence: in a later stage of the source's
    period without discounting, else in the next period with one discount. At each age,
    a source's edges all land in its period or all cross into the next one; one whose
    edges stay in its period at some age declares no Koopmans aggregator and uses no
    endogenous-grid solver. A gated edge and its fallbacks land in the next stage, and
    an edge skips no stage of a target with continuous stochastic processes. A
    composition action enters a regime of its own stage or of a later stage of its
    period, and observes only a shock that its regime draws or that a destination of
    its stage draws and reads.

    Each of the following holds age by age. A regime whose edges land in its
    period declares no utility if a regime it reaches within that period crosses
    into the next period under a Koopmans aggregator other than `LinearAggregator`,
    and a regime without utility crosses into the next period only under
    `LinearAggregator`.

    Returns:
        The regimes whose edges land in their own period at some age, each with
        the periods in which its edges cross into the next period instead, and the
        regimes without utility that may omit it. Such a regime is not terminal
        and, at every age at which it has an edge or an edge lands in it within
        the period, is linked within that period to a regime with utility:

        - every path from it within the period meets a regime with utility, or
        - every path into it within the period meets one, which is the only way
          at an age at which its edges cross into the next period. A path into
          it also follows a composition action that enters it from its own or an
          earlier stage, at every age.

    """
    if not time.stages:
        return frozendict({}), frozenset()
    stage_of = time.stage_of
    names = tuple(name for name, _ in time.stages)
    problems: set[str] = set()
    linked: dict[RegimeName, frozenset[int]] = {}
    # By age: each source's targets within the period, and the sources whose edges
    # cross into the next period.
    in_period: dict[UserAge, dict[RegimeName, set[RegimeName]]] = {}
    crossing_at: dict[UserAge, set[RegimeName]] = {}
    # The regimes whose composition actions enter each regime within their period.
    # Whether a composition action is open at an age is a runtime condition, so the
    # link counts at every age.
    entered_by: dict[RegimeName, set[RegimeName]] = {}
    nonlinear: dict[RegimeName, list[UserFunction]] = {}
    has_utility = {
        name: regime.functions.get("utility") is not None
        for name, regime in regimes.items()
    }
    all_shocks = {shock for group in shocks.values() for shock in group.shocks}
    for name, regime in regimes.items():
        stage = stage_of[name]
        targets = sorted(
            {
                target
                for phase_edges in (edges.solve, edges.simulate)
                for target in phase_edges.get(name, {})
            }
        )
        by_age: dict[UserAge, set[RegimeName]] = {}
        for phase_edges in (edges.solve, edges.simulate):
            for target, ages in phase_edges.get(name, {}).items():
                for age in ages:
                    by_age.setdefault(age, set()).add(target)
        within_ages = set()
        for age, at_age in sorted(by_age.items()):
            within = sorted(target for target in at_age if stage_of[target] > stage)
            if within:
                within_ages.add(age)
                in_period.setdefault(age, {})[name] = set(within)
            else:
                crossing_at.setdefault(age, set()).add(name)
            if within and len(within) < len(at_age):
                crossing = sorted(at_age - set(within))
                problems.add(
                    f"at {coordinate_kind(time)} {format_age(float(age))}, the edges "
                    f"of '{name}' in stage '{names[stage]}' land in its period, "
                    f"into {within}, and in the next period, into {crossing}; "
                    "a source's edges at one age either all stay in its period or "
                    "all cross into the next one"
                    + "".join(
                        _pass_through(
                            regime=target,
                            stages=_sat_out(
                                names=names, stage=stage, landing=stage_of[target]
                            ),
                        )
                        for target in crossing
                    )
                )
        skipped = {
            target: _sat_out(names=names, stage=stage, landing=stage_of[target])
            for target in targets
        }
        for target in laws[name].gated_edges:
            gated = (
                target,
                *(
                    route.regime
                    for legs in (laws[name].gated_edges[target].legs,)
                    for leg_name in sorted(legs)
                    for route in (
                        legs[leg_name].solve_fallback,
                        legs[leg_name].simulate_fallback,
                    )
                ),
            )
            problems.update(
                f"the gated edge '{name}' -> '{target}' lands in '{landing}' of "
                f"stage '{names[stage_of[landing]]}'; a gated edge and its "
                "fallbacks land in the next stage"
                + _pass_through(
                    regime=landing,
                    stages=_sat_out(
                        names=names, stage=stage, landing=stage_of[landing]
                    ),
                )
                for landing in gated
                if stage_of[landing] != (stage + 1) % time.n_stages
            )
        for target, sat_out in skipped.items():
            processes = sorted(
                state
                for state, grid in regimes[target].states.items()
                if isinstance(grid, _ContinuousStochasticProcess)
            )
            if sat_out and processes:
                problems.add(
                    f"'{target}' sits out stage '{sat_out[0]}' on the edge from "
                    f"'{name}', so its continuous stochastic processes "
                    f"{processes} are not drawn there"
                    + _pass_through(regime=target, stages=sat_out)
                )
        composition_action_ = regime.composition_action
        drawn_later: set[str] = set()
        destinations = (
            ()
            if composition_action_ is None
            else (
                *(
                    composition_action_.destinations[key].regime
                    for key in sorted(composition_action_.destinations)
                ),
                *(
                    (composition_action_.rule.counterparty.regime,)
                    if isinstance(composition_action_.rule, Consent)
                    else ()
                ),
            )
        )
        if composition_action_ is not None:
            for target in composition_action_.destinations.values():
                if stage_of[target.regime] >= stage:
                    entered_by.setdefault(target.regime, set()).add(name)
        for destination in destinations:
            if stage_of[destination] < stage:
                problems.add(
                    f"the composition action of '{name}' in stage '{names[stage]}' "
                    "reads "
                    f"'{destination}' of the earlier stage "
                    f"'{names[stage_of[destination]]}'"
                )
            drawn = sorted(
                set(cast("CompositionAction", composition_action_).observes)
                & _drawn(regime=regimes[destination], shocks=shocks)
            )
            if stage_of[destination] > stage and drawn:
                drawn_later.update(drawn)
                problems.add(
                    f"the composition action of '{name}' in stage '{names[stage]}' "
                    "observes "
                    f"{drawn} of '{destination}', drawn in its later stage "
                    f"'{names[stage_of[destination]]}'; draw the shock in stage "
                    f"'{names[stage]}' and carry it as a state"
                )
        if composition_action_ is not None:
            # The departure sees a draw of the source, or of a destination of its
            # stage that reads it; an edge out of that destination shows no later draw.
            unseen = sorted(
                (set(composition_action_.observes) & all_shocks)
                - drawn_later
                - _drawn(regime=regime, shocks=shocks)
                - {
                    shock
                    for destination in destinations
                    if stage_of[destination] == stage
                    for shock in _drawn(regime=regimes[destination], shocks=shocks)
                    & _reads(regime=regimes[destination])
                }
            )
            if unseen:
                problems.add(
                    f"the composition action of '{name}' in stage '{names[stage]}' "
                    f"observes {unseen}, which '{name}' does not draw and no "
                    f"destination in stage '{names[stage]}' draws and reads; draw "
                    f"the shock in stage '{names[stage]}' or an earlier stage and "
                    "carry it as a state; a pass-through does not help"
                )
        effective = (
            koopmans_aggregator
            if regime.koopmans_aggregator is None
            else regime.koopmans_aggregator
        )
        nonlinear[name] = [
            func
            for func in koopmans_aggregator_variants(
                declaration=effective, members=regime.members
            )
            if not isinstance(func, LinearAggregator)
        ]
        if set(by_age) - within_ages and not has_utility[name] and nonlinear[name]:
            problems.add(
                f"'{name}' in stage '{names[stage]}' has no utility and its edges "
                "cross into the next period under the Koopmans aggregator "
                f"`{_aggregator_name(nonlinear[name][0])}`, which would aggregate a "
                "utility of zero; only `LinearAggregator` discounts a regime "
                f"without utility; {_OWN_ADDITIVE}"
            )
        if not within_ages or laws[name].terminal:
            continue
        crossing = frozenset(by_age) - within_ages
        linked[name] = frozenset(
            step // time.n_stages
            for step, label in enumerate(time.exact_values)
            if label in crossing
        )
        if regime.koopmans_aggregator is not None:
            problems.add(
                f"'{name}' declares a Koopmans aggregator in stage "
                f"'{names[stage]}'; its edges land in its period, which they "
                "reach without discounting"
            )
        if isinstance(regime, _EGMFamilyRegime):
            problems.add(
                f"'{name}' uses an endogenous-grid solver in stage "
                f"'{names[stage]}'; only a regime whose edges cross into the next "
                "period may"
            )
    # A utility linked within its period is added to the later stage's value, which
    # only a linear aggregator of each regime crossing out of that period preserves.
    for age, within_period in sorted(in_period.items()):
        for name, targets in within_period.items():
            if not has_utility[name]:
                continue
            reached: set[RegimeName] = set()
            frontier = set(targets)
            while frontier:
                reached |= frontier
                frontier = {
                    target
                    for source in frontier
                    for target in within_period.get(source, ())
                } - reached
            problems.update(
                f"'{name}' in stage '{names[stage_of[name]]}' declares a utility "
                f"and its edges land in its period, where '{crossing}' crosses "
                "into the next period under the Koopmans aggregator "
                f"`{_aggregator_name(nonlinear[crossing][0])}`; under a "
                "non-additive aggregator a period has one utility flow: declare "
                "the period's utility in the regime whose edge crosses into the "
                "next period and carry the earlier choice there as a state; "
                f"{_OWN_ADDITIVE}"
                for crossing in sorted(reached & crossing_at.get(age, set()))
                if nonlinear[crossing]
            )
    if problems:
        raise ModelInitializationError(
            "The model's stages are inconsistent: " + "; ".join(sorted(problems)) + "."
        )

    @functools.cache
    def reaches_utility(*, name: RegimeName, age: UserAge) -> bool:
        """Return whether every path from `name` within the period meets a utility."""
        targets = in_period.get(age, {}).get(name, set())
        return bool(targets) and all(
            has_utility[target] or reaches_utility(name=target, age=age)
            for target in targets
        )

    @functools.cache
    def reached_from_utility(
        *, name: RegimeName, age: UserAge, seen: frozenset[RegimeName] = frozenset()
    ) -> bool | None:
        """Return whether every path into `name` within the period meets a utility.

        A path follows edges and composition actions; one that returns to a regime
        already on it is not followed. Return None if no path is followed.
        """
        sources = {
            source
            for source, targets in in_period.get(age, {}).items()
            if name in targets
        } | entered_by.get(name, set())
        sources.discard(name)
        if not sources:
            return False
        followed = {
            branch
            for source in sources - seen
            if (
                branch := has_utility[source]
                or reached_from_utility(name=source, age=age, seen=seen | {name})
            )
            is not None
        }
        return all(followed) if followed else None

    def may_omit_utility(name: RegimeName) -> bool:
        """Return whether `name` is linked to a utility at each age it is in."""
        ages = {age for age, sources in crossing_at.items() if name in sources} | {
            age
            for age, within_period in in_period.items()
            if name in within_period
            or any(name in targets for targets in within_period.values())
        }
        return bool(ages) and all(
            reaches_utility(name=name, age=age)
            or reached_from_utility(name=name, age=age) is True
            for age in ages
        )

    without_utility = frozenset(
        name
        for name in regimes
        if not has_utility[name] and not laws[name].terminal and may_omit_utility(name)
    )
    return frozendict(linked), without_utility


_OWN_ADDITIVE = (
    "to declare an additive aggregator of your own, derive it from "
    "`LinearAggregator`; a subclass with its own `__call__` is solved with "
    "`GridSearch`"
)


def _drawn(
    *, regime: Regime, shocks: frozendict[ShockGroupName, ShockGroup]
) -> frozenset[str]:
    """Return the shocks of the groups `regime` draws."""
    return frozenset(
        shock
        for group in regime.shocks
        if group in shocks
        for shock in shocks[group].shocks
    )


def _reads(*, regime: Regime) -> frozenset[str]:
    """Return what the regime's declarations read and its composition action observes.

    The regime's law is left out: the engine draws a shock for a departure only where
    the destination's problem reads it, and a read in the law alone does not.
    """
    return frozenset(
        name
        for _, func in iter_declared_callables(value=regime)
        for name in inspect.signature(func).parameters
    ) | frozenset(
        () if regime.composition_action is None else regime.composition_action.observes
    )


def _aggregator_name(func: UserFunction) -> str:
    """Return the class name of an aggregator object, or a function's name."""
    return getattr(func, "__name__", type(func).__name__)


def _sat_out(*, names: tuple[str, ...], stage: int, landing: int) -> tuple[str, ...]:
    """Return the stages an edge from `stage` skips before it lands in `landing`."""
    if landing <= stage:
        return (*names[stage + 1 :], *names[:landing])
    return names[stage + 1 : landing]


def _pass_through(*, regime: RegimeName, stages: tuple[str, ...]) -> str:
    """Advise declaring the pass-through of a regime that sits out `stages`."""
    if not stages:
        return ""
    where = (
        f"stage '{stages[0]}'"
        if len(stages) == 1
        else f"each of the stages {list(stages)}"
    )
    return (
        f"; declare the pass-through of '{regime}' in {where} explicitly (a "
        "regime with the same states, no action, no utility and no shock; if "
        "its edges cross into the next period, its Koopmans aggregator is "
        "`LinearAggregator`) and let the edge land in it"
    )
