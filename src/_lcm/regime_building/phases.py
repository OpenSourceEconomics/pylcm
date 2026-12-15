"""Normalize a user regime's slots into per-phase specifications.

Phase is a broadcast dimension of the user spec: a bare slot value applies to
both the solve and simulate phases, `Phased(solve=..., simulate=...)`
specifies each phase explicitly. `normalize_regime_phases` expands every slot
via that rule, applies the per-slot grammar, and aggregates violations into a
single `RegimeInitializationError`.

This is the single place that resolves phase-variant values into per-phase
slices; everything downstream consumes the slices.
"""

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

from _lcm.coarse_transition import _CoarseTransitionCell
from _lcm.composition_actions import composition_action_for_phase
from _lcm.constraints.processed import (
    ConstraintLike,
    ProcessedConstraintsMapping,
    normalize_constraints,
)
from _lcm.grids import Grid
from _lcm.processes.base import _ContinuousStochasticProcess
from _lcm.regime_law import RegimeLaw, RegimeLaws
from _lcm.typing import FunctionName, RegimeName, StateName
from _lcm.utils.error_messages import format_messages
from lcm.collective import CollectiveUtility
from lcm.composition_actions import Consent
from lcm.decoupled import Decoupled, KoopmansDeclaration
from lcm.exceptions import RegimeInitializationError
from lcm.phased import Phased
from lcm.transition import (
    AgeSpecializedGrid,
    JointTransition,
    StochasticTransition,
    _literal_joint_support_schema,
)
from lcm.typing import UserFunction
lazy from lcm.regime import Regime

type _PhaseStateTransition = (
    UserFunction
    | StochasticTransition
    | frozendict[RegimeName, UserFunction | StochasticTransition]
    | None
)
type _PhaseRegimeTransition = (
    UserFunction
    | StochasticTransition
    | frozendict[RegimeName, StochasticTransition | _CoarseTransitionCell]
    | None
)
type _PhaseJointTransitions = frozendict[RegimeName, frozendict[str, JointTransition]]


# keyword-only-exempt: primary-argument=user_regime
def normalize_regime_phases(user_regime: Regime, *, law: RegimeLaw) -> PhasedRegimeSpec:
    """Expand a user regime's slots into per-phase specifications.

    Every phase-variant slot is split via one rule — `Phased` assigns each
    variant to its phase, a bare value broadcasts to both — then the per-slot
    grammar is applied. All violations are aggregated into a single
    `RegimeInitializationError`.

    Args:
        user_regime: User-form `Regime` instance.
        law: The regime's law, whose per-phase variants become each slice's
            regime transition.

    Returns:
        The regime expanded into solution / simulation slices.

    Raises:
        RegimeInitializationError: If any slot value violates the phase
            grammar.

    """
    slots = _resolve_law_free_slots(user_regime=user_regime)
    pools = slots.pools
    solve_functions, simulate_functions = pools.solve, pools.simulate
    solve_grid_states, simulate_grid_states = (
        pools.solve_grid_states,
        pools.simulate_grid_states,
    )
    solve_state_transitions, simulate_state_transitions = (
        slots.solve_state_transitions,
        slots.simulate_state_transitions,
    )
    solve_joint_transitions, simulate_joint_transitions = (
        slots.solve_joint_transitions,
        slots.simulate_joint_transitions,
    )
    carried_only = slots.carried_only

    solve_transition, simulate_transition, transition_errors = _split_regime_transition(
        law=law
    )
    aggregator = user_regime.koopmans_aggregator
    aggregator_errors: list[str] = []
    if isinstance(aggregator, Phased) and any(
        isinstance(variant, Decoupled)
        for variant in (aggregator.solve, aggregator.simulate)
    ):
        solve_aggregator = simulate_aggregator = None
        aggregator_errors = [
            (
                "`koopmans_aggregator` is `Phased(...)` around a `Decoupled`. "
                "Put `Phased` on its objective instead: `Decoupled(objective="
                "Phased(solve=..., simulate=...), value=...)`."
            )
        ]
    elif isinstance(aggregator, Phased):
        solve_aggregator, simulate_aggregator = aggregator.solve, aggregator.simulate
        # A non-terminal regime needs an aggregator in both phases; `None` in a
        # `Phased` slot means "terminal", which a single phase cannot be.
        aggregator_errors = [
            f"`koopmans_aggregator` is `Phased(...)` with `{phase}=None`. Both "
            f"phases need an aggregator; pass a callable for each, or a bare "
            f"callable to use one in both."
            for phase, variant in (
                ("solve", solve_aggregator),
                ("simulate", simulate_aggregator),
            )
            if variant is None
        ]
    else:
        solve_aggregator = user_regime.get_koopmans_aggregator(phase="solve")
        simulate_aggregator = user_regime.get_koopmans_aggregator(phase="simulate")
    terminal = law.terminal
    terminal_errors = (
        [
            (
                f"Terminal regimes cannot declare carried states (no next period "
                f"to carry {sorted(carried_only)} into)."
            )
        ]
        if terminal and carried_only
        else []
    )

    errors = (
        *slots.errors,
        *transition_errors,
        *terminal_errors,
        *(() if terminal else aggregator_errors),
    )
    if errors:
        raise RegimeInitializationError(format_messages(errors))

    constraints = frozendict(
        {
            name: cast("ConstraintLike", declaration)
            for name, declaration in user_regime.decomposed_constraints.items()
            if declaration is not None
        }
    )

    return PhasedRegimeSpec(
        solution=_build_phase_spec(
            constraints=constraints,
            functions=solve_functions,
            grid_states=solve_grid_states,
            state_transitions=solve_state_transitions,
            joint_transitions=solve_joint_transitions,
            regime_transition=solve_transition,
            koopmans_aggregator=cast(  # noqa: IMM008 - the aggregator slot minus `Decoupled`, refused above; a member map is frozen
                "UserFunction | frozendict[str, UserFunction] | None", solve_aggregator
            ),
            objective_aggregator=user_regime.get_objective_aggregator(),
        ),
        simulation=_build_phase_spec(
            constraints=constraints,
            functions=simulate_functions,
            grid_states=simulate_grid_states,
            state_transitions=simulate_state_transitions,
            joint_transitions=simulate_joint_transitions,
            regime_transition=simulate_transition,
            koopmans_aggregator=cast(  # noqa: IMM008 - the aggregator slot minus `Decoupled`, refused above; a member map is frozen
                "UserFunction | frozendict[str, UserFunction] | None",
                simulate_aggregator,
            ),
            objective_aggregator=user_regime.get_objective_aggregator(phase="simulate"),
        ),
    )


def validate_law_free_phase_grammar(user_regime: Regime) -> None:
    """Validate the phase grammar of every slot that does not depend on the law.

    `normalize_regime_phases` applies the same checks and adds those that need
    the regime's law: the law's own variants, carried states in a terminal
    regime, and an aggregator for each phase of a non-terminal one.

    Raises:
        RegimeInitializationError: If any law-free slot violates the phase
            grammar.

    """
    errors = _resolve_law_free_slots(user_regime=user_regime).errors
    if errors:
        raise RegimeInitializationError(format_messages(list(errors)))


@dataclass(frozen=True, kw_only=True)
class _LawFreeSlots:
    """The per-phase slots resolved without the law, with their grammar errors."""

    pools: _PhaseFunctionPools
    """Each phase's function pool and grid states."""

    solve_state_transitions: frozendict[StateName, _PhaseStateTransition]
    """Solve-phase state transitions, without carried-only states."""

    simulate_state_transitions: frozendict[StateName, _PhaseStateTransition]
    """Simulate-phase state transitions."""

    solve_joint_transitions: _PhaseJointTransitions
    """Solve-phase joint transitions."""

    simulate_joint_transitions: _PhaseJointTransitions
    """Simulate-phase joint transitions."""

    carried_only: frozenset[StateName]
    """States on the simulate grid only."""

    errors: tuple[str, ...]
    """Function-pool, carried-law and joint-transition errors, in that order."""


def _resolve_law_free_slots(*, user_regime: Regime) -> _LawFreeSlots:
    """Split every slot that does not depend on the law into its phases."""
    pools = _phase_function_pools(user_regime=user_regime)
    solve_state_transitions, simulate_state_transitions = _split_state_transitions(
        user_regime=user_regime
    )
    solve_joint_transitions, simulate_joint_transitions, joint_transition_errors = (
        _split_joint_transitions(user_regime=user_regime)
    )
    carried_only = frozenset(pools.simulate_grid_states) - frozenset(
        pools.solve_grid_states
    )
    carried_errors = [
        message
        for name in sorted(carried_only)
        for message in _carried_law_errors(
            name=name, law=simulate_state_transitions.get(name)
        )
    ]
    return _LawFreeSlots(
        pools=pools,
        solve_state_transitions=frozendict(
            {
                name: law
                for name, law in solve_state_transitions.items()
                if name not in carried_only
            }
        ),
        simulate_state_transitions=frozendict(simulate_state_transitions),
        solve_joint_transitions=solve_joint_transitions,
        simulate_joint_transitions=simulate_joint_transitions,
        carried_only=carried_only,
        errors=(*pools.errors, *carried_errors, *joint_transition_errors),
    )


def normalize_all_regime_phases(
    *,
    user_regimes: frozendict[RegimeName, Regime],
    laws: RegimeLaws,
) -> frozendict[RegimeName, PhasedRegimeSpec]:
    """Normalize every regime's `Phased` slots into per-phase specs.

    Model-level convenience wrapper over `normalize_regime_phases`: it applies
    the single phase resolver to each regime and returns the immutable mapping.
    Exposing this as its own step lets model-level normalization (age
    specialization) sit between phase resolution and canonicalization.

    Args:
        user_regimes: Mapping of regime names to finalized user regimes.
        laws: Each regime's law, by regime name.

    Returns:
        Immutable mapping of regime names to per-phase specs.

    Raises:
        RegimeInitializationError: If any slot value violates the phase
            grammar (propagated from `normalize_regime_phases`).

    """
    return frozendict(
        {
            regime_name: normalize_regime_phases(user_regime, law=laws[regime_name])
            for regime_name, user_regime in user_regimes.items()
        }
    )


def _build_phase_spec(
    *,
    constraints: frozendict[str, ConstraintLike],
    functions: frozendict[FunctionName, UserFunction],
    grid_states: frozendict[StateName, Grid | AgeSpecializedGrid],
    state_transitions: frozendict[StateName, _PhaseStateTransition],
    joint_transitions: _PhaseJointTransitions,
    regime_transition: _PhaseRegimeTransition,
    koopmans_aggregator: UserFunction | frozendict[str, UserFunction] | None,
    objective_aggregator: UserFunction | None,
) -> RegimePhaseSpec:
    """Assemble one phase's slice from its resolved slot values."""
    return RegimePhaseSpec(
        functions=functions,
        # Constraints are phase-invariant by the slot grammar (phase-variant
        # containers are rejected by the resolver), so both slices normalize the
        # same declarations. A `None` entry is a model-level broadcast mask: it
        # has no local constraint to normalize and is removed during merge.
        constraints=normalize_constraints(constraints=constraints),
        grid_states=grid_states,
        state_transitions=frozendict(state_transitions),
        joint_transitions=joint_transitions,
        koopmans_aggregator=koopmans_aggregator,
        objective_aggregator=objective_aggregator,
        regime_transition=regime_transition,
        # A per-target dict is stochastic by construction (each cell is a
        # StochasticTransition-wrapped probability function).
        stochastic_regime_transition=isinstance(
            regime_transition, StochasticTransition | Mapping
        ),
    )


def _resolve_solve_functions(
    *,
    user_regime: Regime,
) -> frozendict[FunctionName, UserFunction]:
    """Return the single normalized solve-phase declaration pool.

    Every EGM-family validator that reasons about callable ancestry or solver
    metadata must see the same pool as the solve builder: phase-resolved user
    functions, regime-specific augmentations, and carried-state imputations.
    Keeping that projection at the phase-normalization seam prevents consumers
    from independently unwrapping only a subset of the public phase grammar.
    """
    pools = _phase_function_pools(user_regime=user_regime)
    if pools.errors:
        raise RegimeInitializationError(format_messages(pools.errors))
    return pools.solve


@dataclass(frozen=True, kw_only=True)
class _PhaseFunctionPools:
    """Each phase's function pool and grid states, with their grammar errors."""

    solve: frozendict[FunctionName, UserFunction]
    """Solve-phase functions, augmented and with carried-state imputations."""

    simulate: frozendict[FunctionName, UserFunction]
    """Simulate-phase functions, augmented."""

    solve_grid_states: frozendict[StateName, Grid | AgeSpecializedGrid]
    """States on the solve-phase grid."""

    simulate_grid_states: frozendict[StateName, Grid | AgeSpecializedGrid]
    """States on the simulate-phase grid."""

    errors: tuple[str, ...]
    """Function, state and carried-state collision errors, in that order."""


def _phase_function_pools(*, user_regime: Regime) -> _PhaseFunctionPools:
    """Resolve each phase's function pool, which does not depend on the law."""
    solve_functions, simulate_functions, function_errors = _split_functions(
        user_regime=user_regime
    )
    solve_functions = user_regime._augment_phase_functions(  # noqa: SLF001
        solve_functions
    )
    simulate_functions = user_regime._augment_phase_functions(  # noqa: SLF001
        simulate_functions
    )
    solve_grid_states, simulate_grid_states, carried_imputations, state_errors = (
        _split_states(user_regime=user_regime)
    )
    collision_errors = [
        f"State '{name}' is carried: its solve-phase imputation is "
        f"registered as a derived function under '{name}', colliding "
        f"with the regime function of the same name. Rename one of "
        f"the two."
        for name in carried_imputations
        # The engine-facing names, not the declared ones: a carried state
        # spelled like a member's utility collides with the entry that
        # utility is decomposed into, and the overlay below would win.
        if name in user_regime.decomposed_functions
    ]
    return _PhaseFunctionPools(
        solve=frozendict({**solve_functions, **carried_imputations}),
        simulate=frozendict(simulate_functions),
        solve_grid_states=frozendict(solve_grid_states),
        simulate_grid_states=frozendict(simulate_grid_states),
        errors=(*function_errors, *state_errors, *collision_errors),
    )


def phase_variation_paths(
    *,
    user_regime: Regime,
    law: RegimeLaw,
) -> tuple[str, ...]:
    """Names of public phase-capable slots whose variants differ by identity.

    Bare values broadcast one object to both phases. A ``Phased`` declaration
    is replay-invariant only when ``solve is simulate``; semantic equality is
    deliberately irrelevant. The scan follows the complete public grammar:
    functions, states, state transitions, joint transitions, the regime
    transition, and the singleton Koopmans aggregator.
    """
    varied: list[str] = []
    for slot_name, declarations in (
        ("functions", user_regime.decomposed_functions),
        ("states", user_regime.states),
        ("state_transitions", user_regime.state_transitions),
    ):
        for name in sorted(declarations):
            declaration = declarations[name]
            if (
                isinstance(declaration, Phased)
                and declaration.solve is not declaration.simulate
            ):
                varied.append(f"{slot_name}[{name!r}]")

    for target_name in sorted(user_regime.joint_transitions):
        kernels = user_regime.joint_transitions[target_name]
        for kernel_name in sorted(kernels):
            declaration = kernels[kernel_name]
            if (
                isinstance(declaration, Phased)
                and declaration.solve is not declaration.simulate
            ):
                varied.append(f"joint_transitions[{target_name!r}][{kernel_name!r}]")

    varied.extend(_composition_action_phase_variation_paths(user_regime=user_regime))

    transition = law.transition
    if isinstance(transition, Phased) and transition.solve is not transition.simulate:
        varied.append("transition")

    solve_aggregator = user_regime.get_koopmans_aggregator(phase="solve")
    simulate_aggregator = user_regime.get_koopmans_aggregator(phase="simulate")
    if (
        any(
            solve_aggregator[member] is not simulate_aggregator[member]
            for member in solve_aggregator
        )
        if isinstance(solve_aggregator, Mapping)
        and isinstance(simulate_aggregator, Mapping)
        else solve_aggregator is not simulate_aggregator
    ) or (
        user_regime.get_objective_aggregator(phase="solve")
        is not user_regime.get_objective_aggregator(phase="simulate")
    ):
        varied.append("koopmans_aggregator")

    return tuple(varied)


def _composition_action_phase_variation_paths(
    *, user_regime: Regime
) -> tuple[str, ...]:
    """Track phase-specific composition action and counterparty transfers for replay."""
    declaration = user_regime.composition_action
    if declaration is None:
        return ()
    projections = [
        (
            f"composition_action.destinations[{role!r}].projection",
            declaration.destinations[role].projection,
        )
        for role in sorted(declaration.destinations)
    ]
    if isinstance(declaration.rule, Consent):
        projections.append(
            (
                "composition_action.counterparty.projection",
                declaration.rule.counterparty.projection,
            )
        )
    return tuple(
        path
        for path, projection in projections
        if isinstance(projection, Phased)
        and projection.solve is not projection.simulate
    )


def project_onto_solve_phase(user_regime: Regime) -> Regime:
    """Return the regime a backward problem alone reads.

    A regime that is valued but never visited owes its backward problem only,
    so its declaration keeps the solve variant of every `Phased` slot:

    - a `Phased` function, member utility, state transition, joint
      transition or aggregator becomes its solve variant;
    - a carried state becomes its solve-phase imputation, a function under the
      state's name, and its carried law of motion is dropped.

    The projection's solve slice is the original's, so its value is unchanged;
    no simulate-side callable contributes a parameter, a factory call or a
    program.
    """
    carried = {
        name: spec.solve
        for name, spec in user_regime.states.items()
        if isinstance(spec, Phased) and callable(spec.solve)
    }
    return user_regime.rebuild(
        composition_action=composition_action_for_phase(
            declaration=user_regime.composition_action, phase="solve"
        ),
        functions={
            **{
                name: _solve_variant(value)
                for name, value in user_regime.functions.items()
            },
            **carried,
        },
        states={
            name: _solve_variant(spec)
            for name, spec in user_regime.states.items()
            if name not in carried
        },
        state_transitions={
            name: _solve_variant(law)
            for name, law in user_regime.state_transitions.items()
            if name not in carried
        },
        joint_transitions={
            target: {name: _solve_variant(kernel) for name, kernel in kernels.items()}
            for target, kernels in user_regime.joint_transitions.items()
        },
        koopmans_aggregator=_project_koopmans_onto_solve(
            declaration=user_regime.koopmans_aggregator
        ),
    )


def _project_koopmans_onto_solve(
    *, declaration: KoopmansDeclaration
) -> UserFunction | Decoupled | frozendict[str, UserFunction] | None:
    """Keep the solve variant of a Koopmans declaration, objective included."""
    if isinstance(declaration, Decoupled):
        return Decoupled(
            objective=_solve_variant(declaration.objective), value=declaration.value
        )
    if isinstance(declaration, Mapping):
        return frozendict(
            {
                member: cast("UserFunction", _solve_variant(value))
                for member, value in declaration.items()
            }
        )
    return cast("UserFunction | None", _solve_variant(declaration))


def _solve_variant[T](value: T | Phased) -> T:
    if isinstance(value, CollectiveUtility):
        return cast(
            "T",
            dataclasses.replace(
                value,
                utilities={
                    name: _solve_variant(utility)
                    for name, utility in value.utilities.items()
                },
            ),
        )
    return cast("T", value.solve) if isinstance(value, Phased) else value


@dataclass(frozen=True, kw_only=True)
class PhasedRegimeSpec:
    """A regime expanded into per-phase slices.

    Phase-invariant slots with no phase-resolved consumers (actions,
    derived categoricals) stay on the user regime; the spec carries only
    what the phase builders read.
    """

    solution: RegimePhaseSpec
    """The solve-phase slice (backward induction)."""

    simulation: RegimePhaseSpec
    """The simulate-phase slice (forward simulation)."""

    @property
    def carried_only_state_names(self) -> frozenset[StateName]:
        """States carried in simulation but derived (no grid axis) in solution."""
        return frozenset(self.simulation.grid_states) - frozenset(
            self.solution.grid_states
        )


@dataclass(frozen=True, kw_only=True)
class RegimePhaseSpec:
    """One phase's slice of a regime specification."""

    functions: frozendict[FunctionName, UserFunction]
    """Phase-resolved regime functions. The solution slice additionally holds
    each carried state's imputation as a derived function under the state's
    name; the simulation slice does not — there, the name is a genuine state."""

    constraints: ProcessedConstraintsMapping
    """Normalized constraints (phase-invariant by the slot grammar)."""

    grid_states: frozendict[StateName, Grid | AgeSpecializedGrid]
    """States that are genuine grid states in this phase."""

    state_transitions: frozendict[StateName, _PhaseStateTransition]
    """Phase-resolved laws of motion, restricted to this phase's grid states
    plus target-only entries."""

    joint_transitions: _PhaseJointTransitions
    """Phase-resolved joint kernels, explicitly scoped by target and node name."""

    koopmans_aggregator: UserFunction | frozendict[str, UserFunction] | None
    """Phase-resolved Bellman aggregator, each member's by member name when the
    declaration is keyed by member; `None` for terminal regimes. With a
    `Decoupled` declaration it is the value aggregator."""

    objective_aggregator: UserFunction | None
    """Phase-resolved aggregator the actions are chosen with, or `None` when the
    Koopmans aggregator also chooses."""

    regime_transition: _PhaseRegimeTransition
    """Phase-resolved regime transition; `None` for terminal regimes.
    `normalize_regime_phases` emits the user form (bare callable,
    `StochasticTransition`, or per-target dict); `canonicalize_phased_regimes` rewrites
    every non-terminal form into a per-target mapping — coarse forms become
    cells sharing one `_CoarseTransitionCell`."""

    stochastic_regime_transition: bool
    """Whether this phase's regime transition is stochastic — a
    `StochasticTransition` or a per-target dict (whose cells are
    `StochasticTransition`-wrapped probability functions)."""

    markov_draw_laws: frozendict[StateName, StochasticTransition] = frozendict({})
    """Markov laws declared once for every target, by state. A law toward a
    target that does not carry the state may read its draw `next_<state>`, which
    is then taken from this law inside the transition. Set by
    `canonicalize_phased_regimes`."""


def _split_functions(
    *, user_regime: Regime
) -> tuple[
    dict[FunctionName, UserFunction],
    dict[FunctionName, UserFunction],
    tuple[str, ...],
]:
    """Split `functions` into per-phase mappings, validating each variant.

    Returns the solve-phase mapping, the simulate-phase mapping, and the
    grammar violations found along the way.
    """
    solve_functions: dict[FunctionName, UserFunction] = {}
    simulate_functions: dict[FunctionName, UserFunction] = {}
    errors: list[str] = []
    for name, value in user_regime.decomposed_functions.items():
        if isinstance(value, Phased):
            variants = (
                ("solve", value.solve, solve_functions),
                ("simulate", value.simulate, simulate_functions),
            )
            for phase_label, variant, target in variants:
                if callable(variant):
                    target[name] = cast("UserFunction", variant)
                else:
                    errors.append(
                        f"functions['{name}'] {phase_label} variant must be a "
                        f"callable, got {variant!r}."
                    )
        elif callable(value):
            solve_functions[name] = value
            simulate_functions[name] = value
        elif value is not None:
            # `None` masks a model-level entry; bound at model build.
            errors.append(f"functions['{name}'] must be a callable, got {value!r}.")
    return solve_functions, simulate_functions, tuple(errors)


def _split_states(
    *, user_regime: Regime
) -> tuple[
    frozendict[StateName, Grid | AgeSpecializedGrid],
    frozendict[StateName, Grid | AgeSpecializedGrid],
    frozendict[StateName, UserFunction],
    tuple[str, ...],
]:
    """Split `states` into per-phase grids plus carried-state imputations.

    Returns the solve-phase grid states, the simulate-phase grid states, each
    carried state's solve-phase imputation (the carried law of motion is its
    regular `state_transitions` entry), and the grammar violations found
    along the way.
    """
    solve_grid_states: dict[StateName, Grid | AgeSpecializedGrid] = {}
    simulate_grid_states: dict[StateName, Grid | AgeSpecializedGrid] = {}
    carried_imputations: dict[StateName, UserFunction] = {}
    errors: list[str] = []
    for name, spec in user_regime.states.items():
        if (
            isinstance(spec, Phased)
            and isinstance(spec.solve, _ContinuousStochasticProcess)
            and isinstance(spec.simulate, _ContinuousStochasticProcess)
        ):
            distinct = not spec.solve.has_same_law_as(spec.simulate)
            if distinct and spec.simulate.simulated_draws == "nodes":
                errors.append(
                    f"states['{name}']: the solve and simulate laws differ, but "
                    "simulated_draws='nodes' draws from the solve nodes; use "
                    "continuous draws for a distinct simulation law."
                )
            else:
                solve_grid_states[name] = spec.solve
                simulate_grid_states[name] = spec.simulate
        elif isinstance(spec, Phased):
            imputation, carried_grid, state_errors = _normalize_phased_state(
                name=name, phased=spec
            )
            errors += state_errors
            if imputation is not None and carried_grid is not None:
                carried_imputations[name] = imputation
                simulate_grid_states[name] = carried_grid
        elif isinstance(spec, Grid | AgeSpecializedGrid):
            # A plain grid or an age-varying continuous-state grid: a genuine grid
            # state in both phases. The marker is resolved to a concrete grid per
            # period (representative age for the invariant machinery) during model
            # processing; here it just occupies the state's axis slot.
            solve_grid_states[name] = spec
            simulate_grid_states[name] = spec
        elif spec is not None:
            # `None` masks a model-level entry; bound at model build.
            errors.append(
                f"states['{name}'] must be an LCM grid or `Phased`, got {spec!r}."
            )
    return (
        frozendict(solve_grid_states),
        frozendict(simulate_grid_states),
        frozendict(carried_imputations),
        tuple(errors),
    )


def _normalize_phased_state(
    *, name: StateName, phased: Phased
) -> tuple[UserFunction | None, Grid | None, tuple[str, ...]]:
    """Apply the states matrix to one `Phased` state declaration.

    The only valid cell is `Phased(solve=callable, simulate=Grid)` — the
    carried state: derived (no grid axis) during backward induction, a genuine
    seeded-and-evolved state during simulation. Every other combination is
    rejected:

    - `(Grid, Grid)` ⇒ identical grids are a bare `Grid`; differing grid
      domains across phases have no defined semantics
    - `(Grid, callable)` ⇒ not yet supported
    - `(callable, callable)` ⇒ a both-phase derived function belongs in
      `functions`
    - a stochastic process paired with a non-process ⇒ both phase laws must
      be process declarations
    - an `AgeSpecializedGrid` on either side ⇒ the marker is resolved to each
      period's concrete grid only for a top-level `states` value, so a nested
      one would reach the kernels unresolved

    Returns the carried state's solve-phase imputation and simulate-phase
    grid (both `None` when the declaration is rejected), and the violations.
    """
    solve_side, simulate_side = phased.solve, phased.simulate
    if isinstance(solve_side, _ContinuousStochasticProcess) or isinstance(
        simulate_side, _ContinuousStochasticProcess
    ):
        return (
            None,
            None,
            (
                (
                    f"states['{name}']: stochastic-process grids have intrinsic "
                    f"transitions and must be paired with another process."
                ),
            ),
        )
    marker_sides = [
        phase_label
        for phase_label, side in (("solve", solve_side), ("simulate", simulate_side))
        if isinstance(side, AgeSpecializedGrid)
    ]
    if marker_sides:
        return (
            None,
            None,
            (
                (
                    f"states['{name}']: `AgeSpecializedGrid` is not supported "
                    f"inside `Phased` (here: {', '.join(marker_sides)}). Declare "
                    f"an age-specialized grid as a plain `states` entry — pylcm "
                    f"resolves the marker to each period's concrete grid there "
                    f"and nowhere else, so a nested one would reach the kernels "
                    f"unresolved."
                ),
            ),
        )
    solve_is_grid = isinstance(solve_side, Grid)
    simulate_is_grid = isinstance(simulate_side, Grid)
    if solve_is_grid and simulate_is_grid:
        message = (
            f"states['{name}']: `Phased(solve=Grid, simulate=Grid)` has no "
            f"semantics — identical grids are a bare Grid, and differing "
            f"solve/simulate grid domains are not supported."
        )
    elif solve_is_grid and callable(simulate_side):
        message = (
            f"states['{name}']: a state that is a grid in the solve phase but "
            f"derived in the simulate phase is not yet supported."
        )
    elif callable(solve_side) and simulate_is_grid:
        grid = cast("Grid", simulate_side)
        return cast("UserFunction", solve_side), grid, ()
    elif callable(solve_side) and callable(simulate_side):
        message = (
            f"states['{name}']: a function derived in both phases belongs in "
            f"`functions`, not `states`."
        )
    else:
        message = (
            f"states['{name}']: `Phased` state variants must be a callable "
            f"(solve) and an LCM grid (simulate), got solve={solve_side!r}, "
            f"simulate={simulate_side!r}."
        )
    return None, None, (message,)


def _split_state_transitions(
    *, user_regime: Regime
) -> tuple[
    frozendict[StateName, _PhaseStateTransition],
    frozendict[StateName, _PhaseStateTransition],
]:
    """Split `state_transitions` into per-phase mappings."""
    solve_state_transitions: dict[StateName, _PhaseStateTransition] = {}
    simulate_state_transitions: dict[StateName, _PhaseStateTransition] = {}
    for name, value in user_regime.state_transitions.items():
        solve, simulate = (
            (value.solve, value.simulate)
            if isinstance(value, Phased)
            else (value, value)
        )
        solve_state_transitions[name] = cast(
            "_PhaseStateTransition",
            frozendict(solve) if isinstance(solve, Mapping) else solve,
        )
        simulate_state_transitions[name] = cast(
            "_PhaseStateTransition",
            frozendict(simulate) if isinstance(simulate, Mapping) else simulate,
        )
    return frozendict(solve_state_transitions), frozendict(simulate_state_transitions)


def _split_joint_transitions(
    *, user_regime: Regime
) -> tuple[_PhaseJointTransitions, _PhaseJointTransitions, tuple[str, ...]]:
    """Resolve whole-kernel phase variants and validate their static schema."""
    solve: dict[RegimeName, frozendict[str, JointTransition]] = {}
    simulate: dict[RegimeName, frozendict[str, JointTransition]] = {}
    errors: list[str] = []

    for target_name, kernels in user_regime.joint_transitions.items():
        solve_kernels: dict[str, JointTransition] = {}
        simulate_kernels: dict[str, JointTransition] = {}
        for kernel_name, raw in kernels.items():
            prefix = f"joint_transitions['{target_name}']['{kernel_name}']"
            if isinstance(raw, Phased):
                if not isinstance(raw.solve, JointTransition) or not isinstance(
                    raw.simulate, JointTransition
                ):
                    errors.append(
                        f"{prefix}: both `Phased` variants must be "
                        "`JointTransition` declarations."
                    )
                    continue
                errors.extend(
                    _joint_transition_phase_compatibility_errors(
                        prefix=prefix, solve=raw.solve, simulate=raw.simulate
                    )
                )
                solve_kernels[kernel_name] = raw.solve
                simulate_kernels[kernel_name] = raw.simulate
            elif isinstance(raw, JointTransition):
                solve_kernels[kernel_name] = raw
                simulate_kernels[kernel_name] = raw
            else:
                errors.append(
                    f"{prefix} must be a `JointTransition`, or `Phased` wrapping "
                    "one for each phase."
                )
        solve[target_name] = frozendict(solve_kernels)
        simulate[target_name] = frozendict(simulate_kernels)

    return frozendict(solve), frozendict(simulate), tuple(errors)


def _joint_transition_phase_compatibility_errors(
    *, prefix: str, solve: JointTransition, simulate: JointTransition
) -> tuple[str, ...]:
    """Check the compile-time contract shared by two phase variants."""
    errors: list[str] = []
    if set(solve.outputs) != set(simulate.outputs):
        errors.append(
            f"{prefix}: solve and simulate variants must have identical "
            f"output-state key sets; got {sorted(solve.outputs)} and "
            f"{sorted(simulate.outputs)}."
        )
    if solve.support_size != simulate.support_size:
        errors.append(
            f"{prefix}: solve and simulate variants must have identical "
            f"`support_size`; got {solve.support_size} and {simulate.support_size}."
        )

    solve_schema = _literal_joint_support_schema(solve.support)
    simulate_schema = _literal_joint_support_schema(simulate.support)
    if solve_schema is not None and simulate_schema is not None:
        solve_tree, solve_leaves = solve_schema
        simulate_tree, simulate_leaves = simulate_schema
        if solve_tree != simulate_tree:
            errors.append(
                f"{prefix}: solve and simulate literal supports must have "
                "identical pytree structure."
            )
        elif tuple(shape for shape, _ in solve_leaves) != tuple(
            shape for shape, _ in simulate_leaves
        ):
            errors.append(
                f"{prefix}: solve and simulate literal support leaves must have "
                "identical event shapes."
            )
        elif tuple(dtype for _, dtype in solve_leaves) != tuple(
            dtype for _, dtype in simulate_leaves
        ):
            errors.append(
                f"{prefix}: solve and simulate literal support leaves must have "
                "identical dtype values."
            )
    return tuple(errors)


def _carried_law_errors(
    *, name: StateName, law: _PhaseStateTransition
) -> tuple[str, ...]:
    """Validate the law of motion of a carried state declared via `Phased`.

    A carried state is a genuine simulate-phase state, so it needs a
    `state_transitions` entry like any other state (the missing-entry check
    runs with the regular state-transition validation); the supported form is
    a plain deterministic callable, including `fixed_transition` identities.
    """
    if isinstance(law, StochasticTransition):
        return (
            (
                f"State '{name}' is carried only in the simulate phase; a "
                f"stochastic (`StochasticTransition`) law of motion for it is not "
                f"yet supported."
            ),
        )
    if isinstance(law, Mapping):
        return (
            (
                f"State '{name}' is carried only in the simulate phase; a "
                f"per-target dict law of motion for it is not yet supported."
            ),
        )
    return ()


def _split_regime_transition(
    *, law: RegimeLaw
) -> tuple[_PhaseRegimeTransition, _PhaseRegimeTransition, tuple[str, ...]]:
    """Split a regime's law into per-phase variants.

    Returns the solve-phase variant, the simulate-phase variant, and the
    grammar violations found along the way.
    """
    raw = law.decomposed_transition
    if not isinstance(raw, Phased):
        return (
            cast(
                "_PhaseRegimeTransition",
                frozendict(raw) if isinstance(raw, Mapping) else raw,
            ),
            cast(
                "_PhaseRegimeTransition",
                frozendict(raw) if isinstance(raw, Mapping) else raw,
            ),
            (),
        )
    errors: list[str] = []
    sides = (("solve", raw.solve), ("simulate", raw.simulate))
    for phase_label, side in sides:
        if side is None:
            errors.append(
                "Regime transition variants cannot be `None` — terminality is "
                "phase-invariant; a regime without outgoing edges is terminal."
            )
        elif not callable(side) and not isinstance(side, Mapping):
            errors.append(
                f"Regime transition {phase_label} variant must be a callable, "
                f"`StochasticTransition`, or a per-target dict, got {side!r}."
            )
    if not errors:
        solve_granular = isinstance(raw.solve, Mapping)
        simulate_granular = isinstance(raw.simulate, Mapping)
        if solve_granular != simulate_granular or (
            not solve_granular
            and isinstance(raw.solve, StochasticTransition)
            != isinstance(raw.simulate, StochasticTransition)
        ):
            errors.append(
                "Regime transition variants must have matching forms: both "
                "coarse with matching stochasticity, or both per-target dicts."
            )
    return (
        cast(
            "_PhaseRegimeTransition",
            frozendict(raw.solve) if isinstance(raw.solve, Mapping) else raw.solve,
        ),
        cast(
            "_PhaseRegimeTransition",
            frozendict(raw.simulate)
            if isinstance(raw.simulate, Mapping)
            else raw.simulate,
        ),
        tuple(errors),
    )
