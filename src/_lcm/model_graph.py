"""Resolve explicit model topology and bind it to the numerical transition laws."""

import inspect
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Literal, cast

import jax.numpy as jnp

from _lcm.composition_actions import (
    CompositionActionFunctionDemand,
    composition_action_for_phase,
    composition_action_functions,
)
from _lcm.gated_edge import GatedEdge, gated_edge_from_gate
from _lcm.identity_transition import _IdentityTransition
from _lcm.reachability import ModelReachability, PhaseReachability
from _lcm.regime_building.fixed_regime_support import prune_fixed_regime_support
from _lcm.regime_building.schedules import (
    CaseLaw,
    PhaseLaw,
    ProbabilityCell,
    RegimeSchedules,
    RegimeTransitionLaw,
    Side,
    _edge_support,
    _phase_side,
    _ProbabilityConstant,
    _RegimeCodeConstant,
    resolve_demand,
    resolve_regime_schedules,
)
from _lcm.regime_building.transition_support import (
    _SupportedDeterministicTransition,
    _SupportedStochasticTransition,
)
from _lcm.regime_building.value_adapter import ValueAdapter
from _lcm.regime_law import (
    RegimeLaw,
    RegimeLaws,
    bind_regime_law,
)
from _lcm.time import (
    TimeAxis,
    coordinate_kind,
    stage_position,
    stages_per_period,
    step_count,
)
from _lcm.user_regime_validation import (
    fail_if_a_joint_target_is_unreachable,
    validate_regimes,
)
from _lcm.utils.containers import in_message_order, unique_in_order
from _lcm.utils.error_messages import format_messages
from lcm.collective import Gate, MemberRoute, ProjectedRegimeValue
from lcm.composition_actions import CompositionAction, Consent
from lcm.exceptions import (
    InvalidRegimeTransitionProbabilitiesError,
    ModelInitializationError,
    RegimeInitializationError,
)
from lcm.phased import Phased
from lcm.regime import Regime
from lcm.transition import (
    AgeCaseLaw,
    AgeSelector,
    ByAge,
    ByPeriod,
    DeclaredModelEdges,
    DeterministicTransition,
    ModelEdges,
    PeriodRange,
    Periods,
    PeriodSelector,
    PhaseEdges,
    StochasticTransition,
    Transition,
    _fail_if_invalid_age_selector,
    _period_by_age,
    _select_periods,
    fixed_transition,
)
from lcm.typing import (
    AgeLabel,
    BoolND,
    RegimeName,
    StateName,
    UserAge,
    UserFunction,
    UserParams,
)

type ResolvedEdges = frozendict[RegimeName, frozendict[RegimeName, frozenset[UserAge]]]
# One phase's destinations per source as `Model(edges=...)` declares them, each
# `Transition` replaced by its targets, before `_resolve_edges` validates them: a
# direct caller passes plain `dict`s.
type _DeclaredPhaseDestinations = frozendict[RegimeName, _DeclaredDestinations | Phased]
type _DeclaredDestinations = frozendict[RegimeName, AgeSelector | PeriodSelector]
type Edge = tuple[UserAge, RegimeName, RegimeName]

_PHASE_SIDES: tuple[Side, ...] = ("solve", "simulate")


@dataclass(frozen=True, kw_only=True)
class GraphEdges:
    """Store immutable destination-to-source-age edges for each phase."""

    solve: ResolvedEdges
    """Declared perceived edges, resolved to exact source ages."""
    simulate: ResolvedEdges
    """Declared realized edges, resolved to exact source ages."""


@dataclass(frozen=True, kw_only=True)
class ModelGraph:
    """Inspect declared topology, effective support and demand without rebuilding."""

    edges: GraphEdges
    """All declared edges, including edges removed by fixed-zero proofs."""
    initial_nodes: frozenset[tuple[UserAge, RegimeName]]
    """Admissible exact age-regime starting pairs."""
    reachability: ModelReachability
    """Effective phase graphs and their demanded nodes."""
    pruned_edges: frozendict[str, frozendict[Edge, str]]
    """Per phase, fixed-zero edges and the reason they were removed."""
    laws: RegimeLaws
    """Each source regime's bound law, by regime name.

    The law the solver and simulator evaluate: graph-bound, pruned of
    fixed-zero cells and lowered to the demanded periods. A regime is terminal
    (`laws[name].terminal`) when it has no outgoing edges, and the gated edges
    of a source are those its `Transition.gates` declare
    (`laws[name].gated_edges`).
    """

    coordinate_kind: Literal["age", "period"] = "age"
    """Meaning of the first coordinate in nodes and edges."""

    @property
    def solution(self) -> PhaseReachability:
        """Return the effective perceived graph."""
        return self.reachability.solution

    @property
    def simulation(self) -> PhaseReachability:
        """Return the effective realized graph."""
        return self.reachability.simulation

    @property
    def nodes(self) -> frozenset[tuple[UserAge, RegimeName]]:
        """Return every valued age-regime pair."""
        return self.reachability.nodes

    @property
    def visited_nodes(self) -> frozenset[tuple[UserAge, RegimeName]]:
        """Return every physically reachable age-regime pair."""
        return self.reachability.visited_nodes


@dataclass(frozen=True, kw_only=True)
class DroppedCells:
    """Targets a source's law names at one age without a declared edge."""

    age: UserAge
    """The source age."""
    targets: tuple[RegimeName, ...]
    """The law's targets that have no edge out of the source at that age."""
    law_over_all_targets: bool
    """Whether only a law over all targets reaches them: its vector is kept
    whole, so only mass it puts on one of them is explained by the graph."""


# Keyed by `(source, period)`.
type CellsWithoutEdges = frozendict[tuple[RegimeName, int], DroppedCells]


@dataclass(frozen=True, kw_only=True)
class GraphPreparation:
    """Keep the graph proof and its numerical declarations together."""

    regimes: frozendict[RegimeName, Regime]
    """Regimes without the declarations toward fixed-zero pruned edges."""
    laws: RegimeLaws
    """Graph-bound laws after fixed-zero probability pruning."""
    schedules: RegimeSchedules
    """Graph support restricted to physical and valued demand."""
    declarations: frozendict[RegimeName, RegimeTransitionLaw]
    """Graph-bound kernels before fixed-zero pruning, for dormant inspection."""
    consumed_param_keys: frozenset[str]
    """Fixed leaves consumed by a removed zero cell."""
    removed_edge_reads: frozendict[RegimeName, frozendict[str, tuple[RegimeName, ...]]]
    """Per regime, each variable read across a removed zero edge and the edges'
    targets, for error messages only."""
    pruned_edges: frozendict[str, frozendict[Edge, str]]
    """Fixed-zero primary edges and their proof reason."""
    cells_without_edges: CellsWithoutEdges
    """Law cells binding dropped, and targets of a law over all targets, without
    an edge at the age."""


@contextmanager
def naming_cells_without_edges(
    cells_without_edges: CellsWithoutEdges,
) -> Generator[None]:
    """Name the missing edges when a law's mass falls short because of them.

    A law cell toward a target the graph gives no edge at that age is dropped when
    the law is bound, so its probability mass is lost. The unit-mass check then
    fails on the law, while the cause is the graph. A law over all targets keeps
    its whole vector, and the check refuses the mass it puts on a target without
    an edge there. When the failing source and period have such cells, the error
    names each `(age, source -> target)` cell; otherwise it is raised unchanged.
    """
    try:
        yield
    except InvalidRegimeTransitionProbabilitiesError as error:
        dropped = cells_without_edges.get(
            getattr(error, "unit_mass_violation", None)  # ty: ignore[invalid-argument-type]
        )
        outside = getattr(error, "outside_target", None)
        targets = (
            ()
            if dropped is None
            else tuple(
                target
                for target in dropped.targets
                if outside is None or target == outside
            )
        )
        if dropped is None or not targets:
            raise
        if dropped.law_over_all_targets and outside is None:
            raise
        source = error.unit_mass_violation[0]  # ty: ignore[missing-attribute]
        cells = ", ".join(
            f"(age {dropped.age}, '{source}' -> '{target}')" for target in targets
        )
        msg = (
            f"{error.mass_detail}\n"  # ty: ignore[missing-attribute]
            f"The regime law of '{source}' at age {dropped.age} has cells for "
            f"{cells}, but the graph declares no edge for them. Those cells are "
            "dropped, so their probability mass is missing. Declare these edges "
            "in `Model(edges=...)`, or give these targets no cell at that age."
        )
        raise InvalidRegimeTransitionProbabilitiesError(msg) from error


def _fail_if_a_law_sets_a_state_no_target_carries(
    *,
    regimes: frozendict[RegimeName, Regime],
    edges: GraphEdges,
) -> None:
    """Refuse a law for a state that neither its regime nor any target carries.

    A law for one of the regime's own states is required even where no target
    carries the state, so only laws for states outside the regime are checked.
    The targets are the declared edges of both phases, so a target that a
    parameter removes from the graph, such as a probability fixed at zero,
    still counts as a carrier. A `fixed_transition` for a state outside its
    regime is left to the regime validation, which refuses it by name.
    """
    errors: list[str] = []
    for regime_name, regime in sorted(regimes.items()):
        targets = sorted(
            set(edges.solve.get(regime_name, {}))
            | set(edges.simulate.get(regime_name, {}))
        )
        if not targets:
            continue
        errors.extend(
            f"regime '{regime_name}': state_transitions['{state_name}'] sets "
            f"state '{state_name}', which no target regime carries; declared "
            f"targets {targets} (solve and simulate) all lack it. Remove the "
            f"entry, or add '{state_name}' to the states of a target."
            for state_name in sorted(set(regime.state_transitions) - set(regime.states))
            if not isinstance(regime.state_transitions[state_name], _IdentityTransition)
            and not any(state_name in regimes[target].states for target in targets)
        )
    if errors:
        raise ModelInitializationError("\n".join(errors))


def prepare_graph(
    *,
    regimes: frozendict[RegimeName, Regime],
    laws: RegimeLaws,
    edges: GraphEdges,
    ages: TimeAxis,
    initial_nodes: frozenset[tuple[UserAge, RegimeName]],
    fixed_params: UserParams,
    regime_order: tuple[RegimeName, ...],
) -> GraphPreparation:
    """Bind laws, prove fixed zeros, and close physical and value demand.

    `regime_order` names the regimes in the order of their ids.
    """
    _fail_if_a_law_sets_a_state_no_target_carries(regimes=regimes, edges=edges)
    bound, cells_without_edges = bind_graph_support(
        laws=laws, edges=edges, ages=ages, regime_order=regime_order
    )
    declarations = frozendict({name: law.transition for name, law in bound.items()})
    source_ages = frozendict({"solution": edges.solve, "simulation": edges.simulate})
    fixed_support = prune_fixed_regime_support(
        user_regimes=regimes,
        laws=bound,
        fixed_params=fixed_params,
    )
    after = resolve_regime_schedules(
        laws=fixed_support.laws,
        ages=ages,
        regime_order=regime_order,
        source_ages_by_phase=source_ages,
    )
    policy_reads, composition_action_targets = _composition_policy_demand(
        regimes=fixed_support.user_regimes,
        schedules=after,
        ages=ages,
    )
    schedules = resolve_demand(
        policy_reads_by_phase=policy_reads,
        composition_targets_by_period=composition_action_targets,
        schedules=after,
        initial_nodes=initial_nodes,
        terminal_regimes=frozenset(name for name, law in laws.items() if law.terminal),
        ages=ages,
    )
    _validate_composition_action_availability(
        regimes=fixed_support.user_regimes,
        demanded=schedules,
        available=after,
        ages=ages,
    )
    return GraphPreparation(
        regimes=fixed_support.user_regimes,
        laws=fixed_support.laws,
        schedules=schedules,
        declarations=declarations,
        consumed_param_keys=fixed_support.consumed_param_keys,
        removed_edge_reads=fixed_support.removed_edge_reads,
        pruned_edges=fixed_zero_edge_reasons(
            bound=bound,
            edges=edges,
            after=after,
            ages=ages,
            regime_order=regime_order,
        ),
        cells_without_edges=cells_without_edges,
    )


def _composition_policy_demand(
    *,
    regimes: frozendict[RegimeName, Regime],
    schedules: RegimeSchedules,
    ages: TimeAxis,
) -> tuple[
    frozendict[
        str, frozendict[tuple[int, RegimeName, str], tuple[tuple[RegimeName, str], ...]]
    ],
    frozendict[tuple[int, RegimeName], tuple[RegimeName, ...]],
]:
    """Declare typed reads without pretending a policy query is a Full value."""
    reads: dict[
        str, dict[tuple[int, RegimeName, str], tuple[tuple[RegimeName, str], ...]]
    ] = {"solution": {}, "simulation": {}}
    actors: dict[tuple[int, RegimeName], tuple[RegimeName, ...]] = {}
    if all(regime.composition_action is None for regime in regimes.values()):
        return frozendict(), frozendict()
    for phase, side in (("solution", "solve"), ("simulation", "simulate")):
        for source, regime in regimes.items():
            declaration = composition_action_for_phase(
                declaration=regime.composition_action, phase=side
            )
            for period in schedules.coverage_by_regime[source]:
                for kind in ("Raw", "Participating", "Full"):
                    required, final = _composition_action_reads(
                        members=regime.members,
                        declaration=declaration,
                        source=source,
                        kind=kind,
                        period=period,
                        ages=ages,
                    )
                    reads[phase][period, source, kind] = required
                    if phase == "simulation" and kind == "Full":
                        actors[period, source] = final
    return (
        frozendict({phase: frozendict(by_node) for phase, by_node in reads.items()}),
        frozendict(actors),
    )


def _composition_action_reads(
    *,
    members: tuple[str, ...],
    declaration: CompositionAction | None,
    source: RegimeName,
    kind: str,
    period: int,
    ages: TimeAxis,
) -> tuple[tuple[tuple[RegimeName, str], ...], tuple[RegimeName, ...]]:
    """The typed reads one policy kind of the source makes, and where it can land."""
    if (
        declaration is None
        or kind == "Raw"
        or (kind == "Participating" and isinstance(declaration.rule, Consent))
        or _composition_action_is_statically_unavailable(
            predicate=declaration.available, period=period, ages=ages
        )
    ):
        return (), ()
    landings = unique_in_order(
        tuple(
            declaration.destinations[member].regime
            for member in members
            if member in declaration.destinations
        )
    )
    required = tuple((regime, "Participating") for regime in landings)
    if isinstance(declaration.rule, Consent):
        required += ((source, "Raw"), (declaration.rule.counterparty.regime, "Raw"))
    return unique_in_order(required), landings if kind == "Full" else ()


def demanded_composition_action_function_paths(
    *,
    regimes: frozendict[RegimeName, Regime],
    schedules: RegimeSchedules,
    ages: TimeAxis,
) -> CompositionActionFunctionDemand:
    """Keep callback namespaces only where an actual typed policy reads them."""
    result = {name: {} for name in regimes}
    for phase, side in (("solution", "solve"), ("simulation", "simulate")):
        full = (
            schedules.valued_nodes if phase == "solution" else schedules.visited_nodes
        )
        contexts = set(schedules.query_nodes_by_phase.get(phase, frozenset()))
        contexts.update((p, n, "Full") for p, n in full)
        if phase == "simulation":
            contexts.update(
                (p, n, "Participating") for p, n in schedules.composition_acting_nodes
            )
        for owner, regime in regimes.items():
            paths = set()
            for period, name, kind in contexts:
                if name != owner or kind == "Raw":
                    continue
                declaration = regime.composition_action
                if declaration is None or (
                    kind == "Participating" and isinstance(declaration.rule, Consent)
                ):
                    continue
                inactive = _composition_action_is_statically_unavailable(
                    predicate=declaration.available, period=period, ages=ages
                )
                paths.update(
                    path
                    for path in composition_action_functions(
                        declaration=declaration, phase=side
                    )
                    if not inactive or path[-1] == "available"
                )
            result[owner][side] = frozenset(paths)
    return frozendict({name: frozendict(phases) for name, phases in result.items()})


def _validate_composition_action_availability(
    *,
    regimes: frozendict[RegimeName, Regime],
    demanded: RegimeSchedules,
    available: RegimeSchedules,
    ages: TimeAxis,
) -> None:
    """Check query contexts against available problems before demand prunes them."""
    for source, regime in sorted(regimes.items()):
        for phase, periods in (
            ("solution", demanded.coverage_by_regime[source]),
            ("simulation", demanded.visited_periods_by_regime[source]),
        ):
            declaration = regime.composition_action
            if declaration is None:
                continue
            # One destination per member, checked by the regime validation.
            contexts = [
                ("destination", declaration.destinations[member].regime)
                for member in regime.members
            ]
            if isinstance(declaration.rule, Consent):
                contexts.append(("counterparty", declaration.rule.counterparty.regime))
            for kind, target in contexts:
                for period in periods:
                    if period not in available.coverage_by_regime[target] or (
                        target in available.support_by_phase[phase]
                        and not available.support_by_phase[phase][target].get(period)
                    ):
                        if _composition_action_is_statically_unavailable(
                            predicate=declaration.available,
                            period=period,
                            ages=ages,
                        ):
                            continue
                        raise RegimeInitializationError(
                            f"Composition action of {source}: {kind} {target!r} is "
                            "inactive "
                            f"at {ages.exact_values[period]} in {phase}."
                        )


def _composition_action_is_statically_unavailable(
    *,
    predicate: UserFunction | None,
    period: int,
    ages: TimeAxis,
) -> bool:
    """Prove false only over the complete singleton time-input domain.

    State-dependent or runtime-parameter predicates may be true somewhere;
    no sampled state or guessed parameter can certify their unavailability.
    """
    if predicate is None:
        return False
    names = set(inspect.signature(predicate).parameters)
    if names - {"period", "age"}:
        return False
    # A finalized predicate reads the step `period` through its clock; a declared
    # one reads the period of that step.
    read_through_clock = (
        isinstance(predicate, ValueAdapter) and predicate.clock is not None
    )
    inputs = {
        "period": jnp.asarray(
            period if read_through_clock else period // stages_per_period(ages),
            dtype=jnp.int32,
        ),
        "age": ages.values[period],
    }
    value = jnp.asarray(predicate(**{name: inputs[name] for name in names}))
    return value.ndim == 0 and value.dtype.kind == "b" and not bool(value)


def _validate_graph_coordinate_kind(
    *, edges: DeclaredModelEdges, ages: TimeAxis
) -> None:
    """Refuse ambiguous or mixed public selectors before graph lowering."""
    phases = (edges.solve, edges.simulate) if isinstance(edges, Phased) else (edges,)
    period_model = coordinate_kind(ages) == "period"
    wrong = frozenset(
        source
        for phase in phases
        # The graph grammar reports malformed containers.
        if isinstance(phase, Mapping)
        for source, declaration in phase.items()
        for selectors in (
            declaration.targets if isinstance(declaration, Transition) else declaration,
        )
        if isinstance(selectors, Mapping)
        and any(
            isinstance(selector, PeriodRange | Periods) != period_model
            for selector in selectors.values()
        )
    )
    if wrong:
        raise ModelInitializationError(
            f"Graph sources {in_message_order(wrong)!r} use the wrong time "
            "coordinate: period models require PeriodRange or Periods; age models "
            "require age selectors."
        )


def bind_edge_laws(
    *,
    edges: DeclaredModelEdges,
    regimes: frozendict[RegimeName, Regime],
    ages: TimeAxis,
) -> tuple[RegimeLaws, GraphEdges]:
    """Bind each regime's law from `Model(edges=...)` and resolve its support.

    Per phase, a source's law at each source age with outgoing edges is:

    - the only destination, where the age has exactly one outgoing edge and the
      source is a plain `{target: selector}` mapping or its `ByAge` law
      selects nothing there, as a probability-one cell where the other phase's
      law at that age is a per-target probability mapping;
    - the `Transition` law (its `ByAge` case, its `Phased` side), otherwise,
      also at an age with one outgoing edge, where it must put unit mass on
      that edge.

    A source age with several outgoing edges and no law is rejected. A regime
    with no outgoing edge in either phase is terminal. Each regime is validated
    against its bound law, and its joint kernels against the targets its edges
    reach.

    Returns:
        Each regime's bound law, and both phases' edges with their selectors
        snapshotted as exact source ages.
    """
    _validate_graph_coordinate_kind(edges=edges, ages=ages)
    # Not validated yet: `_resolve_edges` refuses a phase that is not a mapping of
    # sources, and a source that maps to anything but a `Transition` or a target.
    as_written: frozendict[Side, DeclaredModelEdges] = frozendict(
        {"solve": edges.solve, "simulate": edges.simulate}
        if isinstance(edges, Phased)
        else {"solve": edges, "simulate": edges}
    )
    lowered = _with_roles_as_gates(declared=as_written, regimes=regimes)
    structural: dict[
        Side, _DeclaredPhaseDestinations | Phased[PhaseEdges, PhaseEdges]
    ] = {
        side: (
            frozendict(
                {
                    source: (
                        _transition_targets(
                            source=source,
                            transition=decl,
                            ages=ages,
                            fallback_phases=(
                                (side,) if isinstance(edges, Phased) else _PHASE_SIDES
                            ),
                        )
                        if isinstance(decl, Transition)
                        else frozendict(decl)
                        if isinstance(decl, Mapping)
                        else decl
                    )
                    for source, decl in phase.items()
                }
            )
            if isinstance(phase, Mapping)
            else phase
        )
        for side, phase in lowered.items()
    }
    resolved: frozendict[Side, ResolvedEdges] = frozendict(
        {
            side: _resolve_edges(edges=structural[side], regimes=regimes, ages=ages)
            for side in _PHASE_SIDES
        }
    )
    declared = frozendict(
        {side: _resolved_phase(lowered[side]) for side in _PHASE_SIDES}
    )
    _fail_if_a_role_names_no_target(declared=as_written, resolved=resolved)
    bound: dict[RegimeName, RegimeTransitionLaw] = {}
    for name in regimes:
        laws_by_side: dict[Side, frozendict[int, PhaseLaw]] = {}
        for side in _PHASE_SIDES:
            declaration = declared[side].get(name)
            if isinstance(declaration, Transition):
                laws_by_side[side] = _transition_laws(
                    source=name,
                    transition=declaration,
                    resolved=resolved[side].get(name, frozendict()),
                    ages=ages,
                    side=side,
                )
            else:
                laws_by_side[side] = _single_destination_laws(
                    source=name,
                    resolved=resolved[side].get(name, frozendict()),
                    ages=ages,
                    side=side,
                )
        bound[name] = _combined_law(laws_by_side=frozendict(laws_by_side), ages=ages)
    laws = frozendict(
        {
            name: bind_regime_law(
                transition=bound[name],
                gated_edges=_declared_gated_edges(
                    source=name, declared=declared, resolved=resolved
                ),
            )
            for name in regimes
        }
    )
    validate_regimes(regimes=regimes, laws=laws)
    fail_if_a_joint_target_is_unreachable(
        user_regimes=regimes,
        targets_by_regime=frozendict(
            {
                name: frozenset(resolved["solve"].get(name, {}))
                | frozenset(resolved["simulate"].get(name, {}))
                for name in regimes
            }
        ),
    )
    return laws, GraphEdges(solve=resolved["solve"], simulate=resolved["simulate"])


def collect_declared_transitions(
    edges: ModelEdges,
) -> frozendict[RegimeName, tuple[Transition, ...]]:
    """Return each source's `Transition` declarations, one per phase of `edges`.

    The declarations are returned as written — every `ByAge` case, both sides
    of a `Phased` law, and the gates — before any age selects among them. A
    source declared as a plain `{target: selector}` mapping declares no law and
    has no entry. Called once `bind_edge_laws` has accepted `edges`, so every
    law is a declaration form.

    Args:
        edges: The `Model(edges=...)` declaration, or a `Phased` pair of them.

    Returns:
        Per source regime, its `Transition` declarations.

    """
    phases = (edges.solve, edges.simulate) if isinstance(edges, Phased) else (edges,)
    mappings = tuple(phase for phase in phases if isinstance(phase, Mapping))
    found = {
        source: tuple(
            declaration
            for phase in mappings
            if isinstance(declaration := phase.get(source), Transition)
        )
        for phase in mappings
        for source, entry in phase.items()
        if isinstance(entry, Transition)
    }
    return frozendict(found)


def role_gate_is_open() -> BoolND:
    """Open, at every landing, the gate a `Transition.roles` entry is lowered into.

    Reading no state, it roots none of the target's states, so the target keeps
    exactly the states a plain edge into it would leave it.
    """
    return jnp.ones((), dtype=bool)


def complete_role_fallbacks(
    *, laws: RegimeLaws, regimes: frozendict[RegimeName, Regime]
) -> frozendict[RegimeName, RegimeLaw]:
    """Project each role gate's fallback onto its target's states by the identity.

    A `Transition.roles` entry is lowered into an always-open gate whose
    fallback is the target itself, in the same role. Its projection is filled
    here, once pruning and the post-decision split have fixed the target's
    states. The fallback is priced but never selected in the solve. A row that
    lands where the target has no feasible action is routed back into the same
    target at the same state, decides again, and is refused with
    `NoFeasibleActionError`, as on a plain edge.

    Args:
        laws: Each regime's law, by regime name.
        regimes: The regimes with their final states, by regime name.

    Returns:
        The laws, each role gate's fallback projecting every target state onto
        itself.

    """
    completed: dict[RegimeName, RegimeLaw] = {}
    for name, law in laws.items():
        gated_edges = {
            target: (
                replace(
                    edge,
                    legs=frozendict(
                        {
                            route: _identity_fallback_route(
                                route=leg, states=regimes[target].state_order
                            )
                            for route, leg in edge.legs.items()
                        }
                    ),
                )
                if edge.gate is role_gate_is_open
                else edge
            )
            for target, edge in law.gated_edges.items()
        }
        completed[name] = (
            replace(law, gated_edges=frozendict(gated_edges))
            if any(edge.gate is role_gate_is_open for edge in gated_edges.values())
            else law
        )
    return frozendict(completed)


def _transition_targets(
    *,
    source: RegimeName,
    transition: Transition,
    ages: TimeAxis,
    fallback_phases: tuple[Side, ...],
) -> frozendict[RegimeName, AgeSelector | PeriodSelector]:
    """Return a `Transition`'s destinations and their source-time selectors.

    Supplied `targets` of a law over all targets are returned as declared.

    A law that names its targets supplies them: each case's keys at the
    non-final ages the case covers, and each gate's route fallbacks at the ages
    of the gated target. A `Transition` declared for one phase of a `Phased`
    edges declaration reaches only that phase's fallbacks; one shared by both
    phases reaches both. Supplied `targets` must then say the same at every
    non-final age; a law over all targets uses the supplied ones.
    """
    stage = stage_position(ages=ages, regime=source)
    derived = _derived_target_ages(
        transition=transition, ages=ages, fallback_phases=fallback_phases, stage=stage
    )
    if derived is None:
        # `Transition` requires `targets` for a law that names no target.
        # `Transition` freezes the `targets` it is given.
        if not isinstance(transition.targets, frozendict):
            msg = f"`Transition` left its targets unfrozen: {transition.targets!r}."
            raise TypeError(msg)
        return transition.targets
    if transition.targets is not None:
        period_by_age = _period_by_age(ages)
        # No transition leaves the last step, so a selector that also selects
        # it names the same destinations as one that stops before it.
        last = (
            {ages.exact_values[-1]} if stage == stages_per_period(ages) - 1 else set()
        )
        supplied = frozendict(
            {
                target: _selected_source_ages(
                    selector=selector,
                    edge=f"'{source}' → '{target}'",
                    ages=ages,
                    period_by_age=period_by_age,
                    stage=stage,
                )
                - last
                for target, selector in transition.targets.items()
            }
        )
        if supplied != derived:
            raise ModelInitializationError(
                f"`Transition.targets` of '{source}' disagree with the targets its "
                f"law names. supplied: {_spelled_targets(supplied)}; derived from "
                f"the law and its gates: {_spelled_targets(derived)}. Omit "
                "`targets` to use the derived ones, or change the law so that it "
                "names exactly the supplied destinations at their ages."
            )
    return frozendict(
        {target: tuple(sorted(selected)) for target, selected in derived.items()}
    )


def _derived_target_ages(
    *,
    transition: Transition,
    ages: TimeAxis,
    fallback_phases: tuple[Side, ...],
    stage: int,
) -> frozendict[RegimeName, frozenset[UserAge]] | None:
    """The source ages at which a law names each target; `None` if it names none.

    The source decides at the steps of its `stage`, all but the last.
    """
    law = cast("CaseLaw | ByAge", transition.law)
    sides = (law.solve, law.simulate) if isinstance(law, Phased) else (law,)
    non_final = range(stage, step_count(ages) - 1, stages_per_period(ages))
    selected: dict[RegimeName, set[UserAge]] = {}
    for side in sides:
        by_period = (
            side.resolve(ages=ages).law_by_period
            if isinstance(side, ByAge)
            else frozendict.fromkeys(non_final, side)
        )
        for step, case in by_period.items():
            if step not in non_final:
                continue
            names = _case_targets(cast("CaseLaw", case))
            if names is None:
                return None
            for name in names:
                selected.setdefault(name, set()).add(ages.exact_values[step])
    # Each gate target with each fallback it names; both phases may name one.
    links = frozenset(
        (
            target,
            (
                route.solve_fallback if phase == "solve" else route.simulate_fallback
            ).regime,
        )
        for target, gate in transition.gates.items()
        for route in gate.routes.values()
        for phase in fallback_phases
    )
    closed = _closed_under_fallbacks(
        ages=frozendict({name: frozenset(found) for name, found in selected.items()}),
        links=links,
    )
    return frozendict({name: found for name, found in closed.items() if found})


def _closed_under_fallbacks(
    *,
    ages: frozendict[RegimeName, frozenset[UserAge]],
    links: frozenset[tuple[RegimeName, RegimeName]],
) -> frozendict[RegimeName, frozenset[UserAge]]:
    """The least ages that hold `ages` and give each fallback its gate target's ages.

    A fallback is admitted wherever its gate target is, and a fallback may be gated
    itself, so the ages close over chains and cycles of fallbacks. Each pass builds
    new ages from the last and the passes stop at the first that adds none; ages
    only grow and are finite, so they stop. The order of the gates does not enter.

    Args:
        ages: The source ages at which the law names each target.
        links: Each gate target with one of its fallbacks.

    Returns:
        The closed ages of every target and fallback.

    """
    names = frozenset(ages).union(fallback for _, fallback in links)
    grown = frozendict(
        {
            name: ages.get(name, frozenset()).union(
                *(
                    ages.get(target, frozenset())
                    for target, fallback in links
                    if fallback == name
                )
            )
            for name in names
        }
    )
    if grown == ages:
        return ages
    return _closed_under_fallbacks(ages=grown, links=links)


def _case_targets(case: CaseLaw) -> tuple[RegimeName, ...] | None:
    """The targets one case of a law names, both phases; `None` if it names none."""
    names: list[RegimeName] = []
    for side in (case.solve, case.simulate) if isinstance(case, Phased) else (case,):
        if isinstance(side, str):
            names.append(side)
        elif isinstance(side, frozendict):
            names.extend(side)
        else:
            return None
    return tuple(names)


def _spelled_targets(targets: frozendict[RegimeName, frozenset[UserAge]]) -> str:
    """Spell destinations and their source ages for an error message."""
    return (
        "{"
        + ", ".join(
            f"{target!r}: {sorted(selected)}"
            for target, selected in sorted(targets.items())
        )
        + "}"
    )


def _declared_gated_edges(
    *,
    source: RegimeName,
    declared: frozendict[Side, PhaseEdges],
    resolved: frozendict[Side, ResolvedEdges],
) -> frozendict[RegimeName, GatedEdge]:
    """Return the gated edges a source declares, one per gated target.

    A gate holds for its target in both phases. A target reached in both
    phases is gated in both or in neither, and both gates are the same.
    """
    gates_by_side: dict[Side, frozendict[RegimeName, Gate]] = {}
    for side in _PHASE_SIDES:
        declaration = declared[side].get(source)
        gates = (
            frozendict(declaration.gates)
            if isinstance(declaration, Transition)
            else frozendict()
        )
        reached = resolved[side].get(source, frozendict())
        unreached = sorted(set(gates) - set(reached))
        if unreached:
            raise ModelInitializationError(
                f"'{source}' declares a gate on {unreached[0]!r}, which its "
                f"{side} edges never reach. A gate belongs to a destination of "
                "its own `Transition`."
            )
        gates_by_side[side] = gates
    solve, simulate = gates_by_side["solve"], gates_by_side["simulate"]
    for target in sorted(set(solve) | set(simulate)):
        reached_in_both = target in resolved["solve"].get(
            source, {}
        ) and target in resolved["simulate"].get(source, {})
        if reached_in_both and solve.get(target) != simulate.get(target):
            raise ModelInitializationError(
                f"The transition of '{source}' into {target!r} is gated differently "
                "in the two phases. A gate is what the members consent to, so a "
                "target reached in both phases carries one and the same `Gate` in "
                "both, or none. A difference the model needs goes in a route's "
                "`fallback`, which is `Phased` in its own right."
            )
    return frozendict(
        {
            target: gated_edge_from_gate(gate)
            for target, gate in {**simulate, **solve}.items()
        }
    )


def _resolved_phase(phase: DeclaredModelEdges) -> PhaseEdges:
    """Return one phase's edges once `_resolve_edges` has accepted it."""
    if not isinstance(phase, Mapping):
        msg = f"`_resolve_edges` accepted a phase that is not a mapping: {phase!r}."
        raise TypeError(msg)
    return phase


def _with_roles_as_gates(
    *,
    declared: frozendict[Side, DeclaredModelEdges],
    regimes: frozendict[RegimeName, Regime],
) -> frozendict[Side, DeclaredModelEdges]:
    """Lower every `Transition.roles` entry into the always-open gate it stands for.

    The gate opens onto the target in the declared role. Its fallback is the
    target itself in the same role, with a projection `complete_role_fallbacks`
    fills once the target's states are final. One gate object serves a source's
    role in both phases, so `Phased` edges gate a target shared by both phases
    identically.
    """
    gates: frozendict[tuple[RegimeName, RegimeName, str], Gate] = frozendict()
    lowered: dict[Side, DeclaredModelEdges] = {}
    for side, phase in declared.items():
        if not isinstance(phase, Mapping):
            lowered[side] = phase
            continue
        sources = {}
        for source, decl in phase.items():
            if isinstance(decl, Transition) and decl.roles:
                sources[source], gates = _role_lowered_transition(
                    source=source, transition=decl, regimes=regimes, gates=gates
                )
            else:
                sources[source] = decl
        lowered[side] = frozendict(sources)
    return frozendict(lowered)


def _role_lowered_transition(
    *,
    source: RegimeName,
    transition: Transition,
    regimes: frozendict[RegimeName, Regime],
    gates: frozendict[tuple[RegimeName, RegimeName, str], Gate],
) -> tuple[Transition, frozendict[tuple[RegimeName, RegimeName, str], Gate]]:
    """Return `transition` with its roles declared as gates, and the gates memo.

    A gate already in `gates` is reused, so one gate object serves a source's
    role in both phases; the returned memo adds the gates built here.
    """
    role_gates: dict[RegimeName, Gate] = {}
    built: dict[tuple[RegimeName, RegimeName, str], Gate] = {}
    for target, role in transition.roles.items():
        _fail_if_role_invalid(
            source=source,
            target=target,
            role=role,
            transition=transition,
            regimes=regimes,
        )
        key = (source, target, role)
        if key not in gates:
            built[key] = Gate(
                predicate=role_gate_is_open,
                routes={
                    role: MemberRoute(
                        target_member=role,
                        fallback=ProjectedRegimeValue(
                            regime=target, projection={}, member=role
                        ),
                    )
                },
            )
        role_gates[target] = gates[key] if key in gates else built[key]
    return (
        replace(transition, gates={**transition.gates, **role_gates}, roles={}),
        frozendict({**gates, **built}),
    )


def _fail_if_role_invalid(
    *,
    source: RegimeName,
    target: RegimeName,
    role: str,
    transition: Transition,
    regimes: frozendict[RegimeName, Regime],
) -> None:
    """Refuse a role its source, its target or the transition cannot carry.

    A target that is no regime of the model is left to
    `_fail_if_a_role_names_no_target`.
    """
    entry = (
        f"`Transition.roles` of '{source}' gives target '{target}' the role '{role}'"
    )
    if target in transition.gates:
        raise ModelInitializationError(
            f"{entry}, and the transition declares both a role and a `Gate` "
            f"for '{target}'. A role is the always-open gate; declare one of them."
        )
    # The member `"self"` is no role: a row of its regime carries none, and a
    # role cannot name it.
    source_members = regimes[source].members
    if "self" not in source_members:
        raise ModelInitializationError(
            f"{entry}, but '{source}' is collective (members={source_members}): "
            "each of its rows already carries a role. Route a collective source "
            "into another layout with a `Gate`."
        )
    if target not in regimes:
        return
    target_members = regimes[target].members
    if "self" in target_members:
        raise ModelInitializationError(
            f"{entry}, but '{target}' is not collective: a role names one of a "
            "collective target's members. Reach a target with one member by a "
            "plain edge."
        )
    if role not in target_members:
        raise ModelInitializationError(
            f"{entry}, but the members of '{target}' are {target_members}."
        )


def _fail_if_a_role_names_no_target(
    *,
    declared: frozendict[Side, DeclaredModelEdges],
    resolved: frozendict[Side, ResolvedEdges],
) -> None:
    """Refuse a `Transition.roles` key its phase's edges never reach."""
    errors = []
    for side in in_message_order(declared):
        phase = declared[side]
        if not isinstance(phase, Mapping):
            continue
        for source in in_message_order(frozenset(phase)):
            decl = phase[source]
            if not isinstance(decl, Transition):
                continue
            reached = resolved[side].get(source, {})
            errors.extend(
                f"`Transition.roles` of '{source}' gives '{target}' the "
                f"role '{decl.roles[target]}', but '{target}' is not a target of "
                f"this transition in the {side} edges. Its targets are "
                f"{sorted(reached)}."
                for target in in_message_order(frozenset(decl.roles))
                if target not in reached
            )
    if errors:
        raise ModelInitializationError(format_messages(tuple(errors)))


def _identity_fallback_route(
    *, route: MemberRoute, states: tuple[StateName, ...]
) -> MemberRoute:
    """Return `route` with its fallback projecting every state onto itself."""
    return replace(
        route,
        fallback=replace(
            route.solve_fallback,
            projection={state: fixed_transition(state) for state in states},
        ),
    )


def _targets_by_period(
    *, resolved: frozendict[RegimeName, frozenset[UserAge]], ages: TimeAxis
) -> frozendict[int, tuple[RegimeName, ...]]:
    """Return the destinations of each non-final source period that has any.

    The destinations are sorted: a period with one is read by position, and
    several are only listed in an error message.
    """
    targets = {
        period: tuple(
            sorted(target for target, selected in resolved.items() if age in selected)
        )
        for period, age in enumerate(ages.exact_values[:-1])
    }
    return frozendict({period: names for period, names in targets.items() if names})


def _single_destination_laws(
    *,
    source: RegimeName,
    resolved: frozendict[RegimeName, frozenset[UserAge]],
    ages: TimeAxis,
    side: Side,
) -> frozendict[int, PhaseLaw]:
    """Read a law-free source's law off its edges: the only destination per age."""
    laws: dict[int, PhaseLaw] = {}
    for period, targets in _targets_by_period(resolved=resolved, ages=ages).items():
        if len(targets) > 1:
            raise ModelInitializationError(
                f"'{source}' has {len(targets)} outgoing {side} edges at age "
                f"{ages.exact_values[period]} ({', '.join(targets)}) and no law to "
                f"choose among them. Declare `edges['{source}']` as "
                "`Transition(targets=..., law=...)`."
            )
        laws[period] = targets[0]
    return frozendict(laws)


def _transition_laws(
    *,
    source: RegimeName,
    transition: Transition,
    resolved: frozendict[RegimeName, frozenset[UserAge]],
    ages: TimeAxis,
    side: Side,
) -> frozendict[int, PhaseLaw]:
    """Select a `Transition`'s law at each source period with outgoing edges."""
    targets_by_period = _targets_by_period(resolved=resolved, ages=ages)
    law = cast("CaseLaw | ByAge", transition.law)
    if isinstance(law, Phased):
        law = cast("PhaseLaw", getattr(law, side))
    selected = (
        law.resolve(ages=ages).law_by_period
        if isinstance(law, ByAge)
        else frozendict.fromkeys(targets_by_period, law)
    )
    laws: dict[int, PhaseLaw] = {}
    for period, targets in targets_by_period.items():
        if period in selected:
            case = cast("CaseLaw", selected[period])
            laws[period] = (
                cast("PhaseLaw", getattr(case, side))
                if isinstance(case, Phased)
                else case
            )
        elif len(targets) == 1:
            laws[period] = targets[0]
        else:
            raise ModelInitializationError(
                f"The law of '{source}' selects nothing at age "
                f"{ages.exact_values[period]}, where its {side} edges lead to "
                f"{', '.join(targets)}. Give the `Transition` law a case there."
            )
    return frozendict(laws)


def _combined_law(
    *, laws_by_side: frozendict[Side, frozendict[int, PhaseLaw]], ages: TimeAxis
) -> RegimeTransitionLaw:
    """Combine per-phase, per-period laws into one regime law.

    `None` when neither phase has an outgoing edge (terminal). One law object
    shared by every period is returned as is; otherwise a `ByAge` with one case
    per source age, `Phased` where the two phases differ.
    """
    solve, simulate = laws_by_side["solve"], laws_by_side["simulate"]
    periods = sorted(set(solve) | set(simulate))
    if not periods:
        return None
    pairs: dict[tuple[int, int], Phased[PhaseLaw, PhaseLaw]] = {}
    combined: dict[int, CaseLaw] = {}
    for period in periods:
        solve_law = solve[period] if period in solve else simulate[period]
        simulate_law = simulate.get(period, solve_law)
        if solve_law is simulate_law or (
            isinstance(solve_law, str) and solve_law == simulate_law
        ):
            combined[period] = solve_law
            continue
        key = (id(solve_law), id(simulate_law))
        if key not in pairs:
            pairs[key] = Phased(
                solve=_lottery_if_paired(law=solve_law, other=simulate_law),
                simulate=_lottery_if_paired(law=simulate_law, other=solve_law),
            )
        combined[period] = pairs[key]
    first = combined[min(combined)]
    if all(
        law is first or (isinstance(first, str) and law == first)
        for law in combined.values()
    ):
        return first
    schedule_type = ByPeriod if coordinate_kind(ages) == "period" else ByAge
    return schedule_type(
        cases={ages.exact_values[period]: law for period, law in combined.items()}
    )


def _lottery_if_paired(*, law: PhaseLaw, other: PhaseLaw) -> PhaseLaw:
    """A lone edge as a probability-one cell when the other phase has a mapping.

    The graph is the law of a lone edge; across phases it takes the form of the
    other phase's per-target probability mapping so the two sides match.
    """
    if isinstance(law, str) and isinstance(other, frozendict):
        return frozendict(
            {law: StochasticTransition(func=_ProbabilityConstant(value=1.0))}
        )
    return law


def bind_graph_support(
    *,
    laws: RegimeLaws,
    edges: GraphEdges,
    ages: TimeAxis,
    regime_order: tuple[RegimeName, ...],
) -> tuple[RegimeLaws, CellsWithoutEdges]:
    """Bind graph-selected probability cells and selector support per source age.

    Numerical kernels supply no support. The private tags used by scheduling
    and lowering are derived exclusively from the resolved graph.

    Returns:
        The graph-bound laws, and per `(source, period)` the targets whose law
        cells binding dropped because no edge leads to them at that age.
    """
    # A law's targets are listed in the order of the regime ids, never in the
    # written order of the regimes. A regime the ids do not name is refused by
    # the model validation later; until then it keeps its place at the end.
    regime_names = (
        *(name for name in regime_order if name in laws),
        *sorted(name for name in laws if name not in regime_order),
    )
    result: dict[RegimeName, RegimeLaw] = {}
    dropped: dict[tuple[RegimeName, int], DroppedCells] = {}
    for source, source_law in laws.items():
        transition = source_law.transition
        if transition is None:
            result[source] = source_law
            continue
        kernels = (
            transition.resolve(ages=ages).law_by_period
            if isinstance(transition, ByAge)
            else frozendict.fromkeys(range(step_count(ages)), transition)
        )
        _fail_if_kernel_extends_graph(kernels=kernels, source=source, edges=edges)
        cases: dict[AgeSelector, CaseLaw] = {}
        cache: dict[tuple[int, tuple[str, ...], str], PhaseLaw] = {}
        for step, age in enumerate(ages.exact_values[:-1]):
            targets = {
                side: tuple(
                    target
                    for target in regime_names
                    if age in getattr(edges, side).get(source, {}).get(target, ())
                )
                for side in ("solve", "simulate")
            }
            if not any(targets.values()):
                continue
            if step not in kernels:
                raise ModelInitializationError(
                    f"Graph edges out of ({age}, '{source}') have no transition "
                    "kernel selected by `ByAge`."
                )
            kernel = kernels[step]
            sides: dict[Side, PhaseLaw] = {}
            for side in ("solve", "simulate"):
                law = cast(
                    "PhaseLaw",
                    getattr(kernel, side) if isinstance(kernel, Phased) else kernel,
                )
                fallbacks = _gate_fallbacks(
                    gated_edges=source_law.gated_edges,
                    targets=targets[side],
                    side=side,
                )
                _fail_if_a_fallback_has_no_edge(
                    fallbacks=fallbacks,
                    targets=targets[side],
                    source=source,
                    age=age,
                    side=side,
                )
                # Ordinary broadcast kernels must retain identity across phases.
                # Gated targets additionally resolve phase-specific fallbacks.
                phase_key = (
                    side if isinstance(law, frozendict) and fallbacks else "shared"
                )
                key = (id(law), targets[side], phase_key)
                if key not in cache:
                    cache[key] = _bind_law(
                        law=law,
                        targets=targets[side],
                        fallbacks=fallbacks,
                        source=source,
                        regime_names=regime_names,
                        age=age,
                        side=side,
                    )
                sides[side] = cache[key]
                if targets[side] and not isinstance(law, str):
                    # A per-target law names its cells; a law over all targets
                    # can reach every target of the source's edges.
                    named = (
                        law
                        if isinstance(law, frozendict)
                        else getattr(edges, side).get(source, {})
                    )
                    missing = tuple(
                        target
                        for target in regime_names
                        if target in named and target not in targets[side]
                    )
                    if missing:
                        previous = dropped.get((source, step))
                        dropped[(source, step)] = DroppedCells(
                            age=age,
                            targets=unique_in_order(
                                (*(previous.targets if previous else ()), *missing)
                            ),
                            law_over_all_targets=(
                                not isinstance(law, frozendict)
                                and (previous is None or previous.law_over_all_targets)
                            ),
                        )
            cases[age] = (
                sides["solve"]
                if sides["solve"] is sides["simulate"]
                else Phased(solve=sides["solve"], simulate=sides["simulate"])
            )
        # An undemanded source remains inspectable but supplies no local problem.
        schedule_type = ByPeriod if coordinate_kind(ages) == "period" else ByAge
        bound = (
            schedule_type(cases=cast("dict[AgeSelector, AgeCaseLaw]", cases))
            if cases
            else _SupportedStochasticTransition(
                func=_ProbabilityConstant(value=(0.0,) * len(regime_names)),
                targets=(),
            )
        )
        result[source] = bind_regime_law(
            transition=bound,
            gated_edges=source_law.gated_edges,
        )
    return frozendict(result), frozendict(dropped)


def fixed_zero_edge_reasons(
    *,
    bound: RegimeLaws,
    edges: GraphEdges,
    after: RegimeSchedules,
    ages: TimeAxis,
    regime_order: tuple[RegimeName, ...],
) -> frozendict[str, frozendict[Edge, str]]:
    """Record only support removed by the fixed-probability proof stage.

    `bound` holds the graph-bound laws before the proof and `after` the
    schedules resolved from the pruned laws. A bound law is a `ByAge` with one
    case per source age that has an edge, so each case's edge support is
    compared directly with what survives in `after`.

    The removed targets of one source and age are recorded in `regime_order`,
    the declared order of the regimes.
    """
    names = frozenset(bound)
    reasons: dict[str, frozendict[Edge, str]] = {}
    for side, phase in (("solve", "solution"), ("simulate", "simulation")):
        removed: dict[Edge, str] = {}
        for source, source_law in bound.items():
            transition = source_law.transition
            if not isinstance(transition, ByAge):
                continue
            kept = after.support_by_phase[phase].get(source, {})
            for period, case in transition.resolve(ages=ages).law_by_period.items():
                # `ByAge` freezes its cases, so each is a case law.
                law = cast("CaseLaw", case)
                supported = _edge_support(
                    law=_phase_side(law=law, side=side),
                    source=source,
                    period=period,
                    ages=ages,
                    regime_names=names,
                    source_ages=getattr(edges, side),
                )
                removed |= {
                    (ages.exact_values[period], source, target): (
                        "fixed_zero_probability"
                    )
                    # A regime the ids do not name is refused by the model
                    # validation later; until then it keeps a place at the end.
                    for target in (
                        *regime_order,
                        *sorted(supported.difference(regime_order)),
                    )
                    if target in supported and target not in kept.get(period, ())
                }
        reasons[side] = frozendict(removed)
    return frozendict(reasons)


def _resolve_edges(
    *,
    edges: _DeclaredPhaseDestinations | Phased[PhaseEdges, PhaseEdges],
    regimes: frozendict[RegimeName, Regime],
    ages: TimeAxis,
) -> ResolvedEdges:
    if not isinstance(edges, Mapping):
        raise ModelInitializationError(
            "`edges` must map source regimes to destination-to-source-age "
            f"selectors, or be a `Phased` of those mappings; got {edges!r}."
        )
    sources = in_message_order(frozenset(edges))
    errors = tuple(
        error
        for source in sources
        for error in _edge_declaration_errors(
            source=source, destinations=edges[source], regimes=regimes
        )
    )
    if errors:
        raise ModelInitializationError(format_messages(errors))
    period_by_age = _period_by_age(ages)
    resolved: dict[str, frozendict[str, frozenset[UserAge]]] = {}
    # The check above refused every source whose destinations are not a mapping.
    checked = frozendict(
        {
            source: destinations
            for source in sources
            if isinstance(destinations := edges[source], Mapping)
        }
    )
    for source, destinations in checked.items():
        selected: dict[str, frozenset[UserAge]] = {}
        for target in in_message_order(frozenset(destinations)):
            selector = destinations[target]
            selected[target] = _selected_source_ages(
                selector=selector,
                edge=f"'{source}' → '{target}'",
                ages=ages,
                period_by_age=period_by_age,
                stage=stage_position(ages=ages, regime=source),
            )
        resolved[source] = frozendict(selected)
    return frozendict(resolved)


def _edge_declaration_errors(
    *,
    source: RegimeName,
    destinations: _DeclaredDestinations | Phased,
    regimes: frozendict[RegimeName, Regime],
) -> tuple[str, ...]:
    """Return the errors of one source's declaration, before any selector resolves."""
    if not isinstance(source, str) or source not in regimes:
        return (f"Graph names unknown source regime {source!r}.",)
    if isinstance(destinations, Phased):
        return (
            (
                f"Graph source '{source}' maps to a `Phased` pair of transitions. "
                "Phase the law inside one `Transition`, whose targets both phases "
                f"share: `edges={{'{source}': Transition(targets={{...}}, "
                "law=Phased(solve=..., simulate=...))}`. Destinations that differ "
                "between the phases go in `Model(edges=Phased(solve={...}, "
                "simulate={...}))`."
            ),
        )
    if not isinstance(destinations, Mapping):
        return (
            f"Graph source '{source}' must map destinations to source-age selectors.",
        )
    return tuple(
        f"Graph names unknown target regime {target!r}."
        for target in in_message_order(frozenset(destinations))
        if not isinstance(target, str) or target not in regimes
    )


def _selected_source_ages(
    *,
    selector: AgeSelector | PeriodSelector,
    edge: str,
    ages: TimeAxis,
    period_by_age: frozendict[AgeLabel, int],
    stage: int,
) -> frozenset[UserAge]:
    """Resolve one edge's selector to the source ages at which it can fire.

    The source decides in its `stage` of each selected period; no transition leaves
    the last step.
    """
    try:
        _fail_if_invalid_age_selector(selector)
        steps = _select_periods(
            selector=selector, ages=ages, period_by_age=period_by_age
        )
    except RegimeInitializationError as error:
        raise ModelInitializationError(str(error)) from error
    if not steps:
        raise ModelInitializationError(
            f"Graph selector {selector!r} for {edge} selects no model age."
        )
    n_stages = stages_per_period(ages)
    if {step // n_stages * n_stages + stage for step in steps} == {
        step_count(ages) - 1
    }:
        raise ModelInitializationError(
            f"Graph selector {selector!r} for {edge} selects only the final age "
            f"{ages.exact_values[-1]}, where no transition happens."
        )
    return frozenset(ages.exact_values[step] for step in steps)


def _bind_law(
    *,
    law: PhaseLaw,
    targets: tuple[RegimeName, ...],
    fallbacks: frozenset[RegimeName],
    source: RegimeName,
    age: UserAge,
    side: Side,
    regime_names: tuple[RegimeName, ...],
) -> PhaseLaw:
    if not targets:
        return _absent_law(law=law, n_regimes=len(regime_names))
    if isinstance(law, frozendict):
        return _bind_cells(
            law=law,
            targets=targets,
            fallbacks=fallbacks,
            source=source,
            regime_names=regime_names,
        )
    if isinstance(law, StochasticTransition):
        return _SupportedStochasticTransition(func=law.func, targets=targets)
    if isinstance(law, DeterministicTransition) or callable(law):
        return _SupportedDeterministicTransition(
            func=law.func
            if isinstance(law, DeterministicTransition)
            else cast("UserFunction", law),
            targets=targets,
        )
    if isinstance(law, str):
        if law not in targets:
            raise ModelInitializationError(
                f"Transition kernel out of ({age}, '{source}') names '{law}' "
                f"outside its {side} graph edges."
            )
        return law
    raise ModelInitializationError(
        f"Invalid transition kernel {law!r} out of ({age}, '{source}')."
    )


def _fail_if_kernel_extends_graph(
    *,
    kernels: frozendict[int, AgeCaseLaw | CaseLaw],
    source: RegimeName,
    edges: GraphEdges,
) -> None:
    """Reject scalar probability destinations outside the declared phase graph."""
    for kernel in kernels.values():
        for side in ("solve", "simulate"):
            law = getattr(kernel, side) if isinstance(kernel, Phased) else kernel
            if isinstance(law, frozendict):
                allowed = set(getattr(edges, side).get(source, {}))
                if not allowed:
                    continue
                if not isinstance(kernel, Phased):
                    allowed |= set(edges.solve.get(source, {})) | set(
                        edges.simulate.get(source, {})
                    )
                extra = set(law) - allowed
                if extra:
                    raise ModelInitializationError(
                        f"Transition kernel of '{source}' in {side} names "
                        f"destinations {sorted(extra)} outside its declared graph."
                    )


def _absent_law(*, law: PhaseLaw, n_regimes: int) -> PhaseLaw:
    """Preserve kernel grammar for a phase with no source-age support."""
    if isinstance(law, frozendict | str):
        return law
    if isinstance(law, StochasticTransition):
        return _SupportedStochasticTransition(
            func=_ProbabilityConstant(value=(0.0,) * n_regimes), targets=()
        )
    return _SupportedDeterministicTransition(
        func=_RegimeCodeConstant(value=0), targets=()
    )


def _bind_cells(
    *,
    law: frozendict[RegimeName, ProbabilityCell],
    targets: tuple[RegimeName, ...],
    fallbacks: frozenset[RegimeName],
    source: RegimeName,
    regime_names: tuple[RegimeName, ...],
) -> frozendict[RegimeName, ProbabilityCell]:
    """Select scalar cells and represent omitted probabilities as exact zeros.

    A gate fallback without a cell of its own is reached by routing, not by the
    law, so it gets no zero cell.
    """
    unknown = set(law) - set(regime_names)
    if unknown:
        raise ModelInitializationError(
            f"Transition kernel of '{source}' names unknown regimes {sorted(unknown)}."
        )
    cells = {target: law[target] for target in targets if target in law}
    cells.update(
        {
            target: StochasticTransition(func=_ProbabilityConstant(value=0.0))
            for target in targets
            if target not in cells and target not in fallbacks
        }
    )
    return frozendict(cells)


def _gate_fallbacks(
    *,
    gated_edges: frozendict[RegimeName, GatedEdge],
    targets: tuple[RegimeName, ...],
    side: Side,
) -> frozenset[RegimeName]:
    """The gate-closed regimes of the gated targets among `targets`, for one side."""
    return frozenset(
        (
            (leg.solve_fallback if side == "solve" else leg.simulate_fallback).regime
            for target, edge in gated_edges.items()
            if target in targets
            for leg in edge.legs.values()
        )
    )


def _fail_if_a_fallback_has_no_edge(
    *,
    fallbacks: frozenset[RegimeName],
    targets: tuple[RegimeName, ...],
    source: RegimeName,
    age: UserAge,
    side: Side,
) -> None:
    """Reject a gated target whose fallback the graph gives no edge at that age."""
    undeclared = sorted(set(fallbacks) - set(targets))
    if undeclared:
        raise ModelInitializationError(
            f"Graph edges out of ({age}, '{source}') in {side} omit gated "
            f"fallback destinations {undeclared}."
        )
