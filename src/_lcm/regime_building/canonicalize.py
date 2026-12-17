"""The model-level canonicalization stage.

`canonicalize_phased_regimes` rewrites every regime's phase slices into the canonical
target-granular form: each `state_transitions` value becomes a
`frozendict[RegimeName, law]` over exactly the retained temporal targets that
carry the state in that phase:

- a bare law broadcasts over the retained carriers
- a user per-target dict passes through (it must cover every retained
  carrier and may not name anything else)
- a `fixed_transition` entry desugars into per-target identity laws with the
  source grid's dtype annotation

The regime transition itself is canonicalized into the same per-target form:

- a user per-target dict passes through
- a coarse callable / `StochasticTransition` maps every retained target to one shared
  `_CoarseTransitionCell`, so the engine evaluates the underlying once and
  indexes per target
- `None` (terminal) stays `None`

Candidate support follows one syntax rule:

- per-target dict ⇒ its key set
- coarse callable / `StochasticTransition` ⇒ all regimes
- `None` (terminal) ⇒ empty

The model path intersects those candidates with temporal activity in
`PhaseReachability` before canonicalization. Everything downstream reads that
graph and never re-infers reachability.
"""

import dataclasses
from collections.abc import Mapping
from typing import cast

from _lcm.coarse_transition import _CoarseTransitionCell
from _lcm.grids import Grid
from _lcm.identity_transition import _IdentityTransition
from _lcm.processes.base import _ContinuousStochasticProcess
from _lcm.reachability import PhaseReachability, candidate_targets_from_transition
from _lcm.regime_building.phases import (
    PhasedRegimeSpec,
    RegimePhaseSpec,
    _PhaseRegimeTransition,
)
from _lcm.typing import RegimeName, StateName
from _lcm.utils.error_messages import format_messages
from lcm.exceptions import ModelInitializationError
from lcm.grids import DiscreteGrid
from lcm.transition import AgeSpecializedGrid, JointTransition, StochasticTransition
from lcm.typing import ContinuousState, DiscreteState, UserFunction

type _CanonicalLaw = UserFunction | StochasticTransition
type _CanonicalStateTransitions = frozendict[
    StateName, frozendict[RegimeName, _CanonicalLaw]
]
type _CanonicalRegimeTransition = (
    frozendict[RegimeName, StochasticTransition | _CoarseTransitionCell] | None
)
type _CanonicalJointTransitions = frozendict[
    RegimeName, frozendict[str, JointTransition]
]


def canonicalize_phased_regimes(
    *,
    raw_specs: frozendict[RegimeName, PhasedRegimeSpec],
    all_regime_names: frozenset[RegimeName],
    solution_reachability: PhaseReachability | None = None,
    simulation_reachability: PhaseReachability | None = None,
) -> frozendict[RegimeName, PhasedRegimeSpec]:
    """Canonicalize the laws of already phase-normalized regime specs.

    Args:
        raw_specs: Phase-normalized specs (as produced by
            `normalize_all_regime_phases`, possibly with model-level age
            normalization already applied).
        all_regime_names: The full set of regime names in the model, the
            authority for unknown-target checks.
        solution_reachability: Construction-time solve graph. When provided, state
            laws are canonicalized only over targets retained in at least one
            solve period.
        simulation_reachability: Construction-time simulate graph. When provided,
            state laws are canonicalized only over targets retained in at least
            one simulate period.

    Returns:
        Immutable mapping of regime names to per-phase specs whose every
        `state_transitions` value and every non-terminal regime transition
        is a canonical per-target mapping.

    Raises:
        ModelInitializationError: If a per-target regime transition or state
            law names an unknown regime, or a state law does not cover every
            retained temporal target carrying the state.

    """
    errors: list[str] = []

    canonical_specs: dict[RegimeName, PhasedRegimeSpec] = {}
    for phase_name in ("solution", "simulation"):
        phase_reachability = (
            solution_reachability
            if phase_name == "solution"
            else simulation_reachability
        )
        states_per_regime = frozendict(
            {
                regime_name: frozenset(getattr(spec, phase_name).grid_states)
                for regime_name, spec in raw_specs.items()
            }
        )
        for regime_name, spec in raw_specs.items():
            phase_slice: RegimePhaseSpec = getattr(spec, phase_name)
            canonical_targets = (
                frozenset(phase_reachability.union_targets(source=regime_name))
                if phase_reachability is not None
                else all_regime_names
            )
            canonical_transitions, slice_errors = _canonicalize_phase_transitions(
                phase_slice=phase_slice,
                states_per_regime=states_per_regime,
                all_regime_names=all_regime_names,
                source_label=f"regime '{regime_name}' ({phase_name})",
                temporal_targets=canonical_targets,
                claimed_joint_cells=frozenset(
                    (target, output)
                    for target, kernels in phase_slice.joint_transitions.items()
                    for kernel in kernels.values()
                    for output in kernel.outputs
                ),
            )
            canonical_joint, joint_errors = _canonicalize_joint_transitions(
                phase_slice=phase_slice,
                states_per_regime=states_per_regime,
                all_regime_names=all_regime_names,
                source_label=f"regime '{regime_name}' ({phase_name})",
                temporal_targets=canonical_targets,
            )
            errors += slice_errors + joint_errors
            canonical_slice = dataclasses.replace(
                phase_slice,
                state_transitions=canonical_transitions,
                markov_draw_laws=frozendict(
                    {
                        state_name: law
                        for state_name, law in _split_laws(phase_slice)[0].items()
                        if isinstance(law, StochasticTransition)
                    }
                ),
                joint_transitions=canonical_joint,
                regime_transition=_canonicalize_regime_transition(
                    regime_transition=phase_slice.regime_transition,
                    target_names=canonical_targets,
                ),
            )
            base = canonical_specs.get(regime_name, spec)
            canonical_specs[regime_name] = dataclasses.replace(
                base, **{phase_name: canonical_slice}
            )

    if errors:
        raise ModelInitializationError(format_messages(tuple(sorted(set(errors)))))

    return frozendict(canonical_specs)


def _canonicalize_phase_transitions(
    *,
    phase_slice: RegimePhaseSpec,
    states_per_regime: frozendict[RegimeName, frozenset[StateName]],
    all_regime_names: frozenset[RegimeName] | None = None,
    source_label: str = "",
    temporal_targets: frozenset[RegimeName] | None = None,
    claimed_joint_cells: frozenset[tuple[RegimeName, StateName]] = frozenset(),
) -> tuple[_CanonicalStateTransitions, tuple[str, ...]]:
    """Expand one phase slice's laws into the canonical per-target form.

    Returns the canonical mapping and the violations found along the way.
    """
    if all_regime_names is None:
        all_regime_names = frozenset(states_per_regime)
    if phase_slice.regime_transition is None:
        return frozendict({}), ()

    bare_laws, per_target_laws = _split_laws(phase_slice)

    declared_targets, declared_errors = _declared_target_errors(
        regime_transition=phase_slice.regime_transition,
        all_regime_names=all_regime_names,
        source_label=source_label,
    )
    errors = set(declared_errors)
    required_targets = (
        declared_targets if temporal_targets is None else temporal_targets
    )

    canonical: dict[StateName, frozendict[RegimeName, _CanonicalLaw]] = {}
    for state_name, law in bare_laws.items():
        carriers = {
            target_regime_name
            for target_regime_name in required_targets
            if state_name in states_per_regime.get(target_regime_name, frozenset())
            and (target_regime_name, state_name) not in claimed_joint_cells
        }
        if carriers:
            canonical[state_name] = frozendict(dict.fromkeys(sorted(carriers), law))
    for state_name, named in per_target_laws.items():
        declared_carriers = {
            target_regime_name
            for target_regime_name in declared_targets
            if state_name in states_per_regime.get(target_regime_name, frozenset())
        }
        required = {
            target_regime_name
            for target_regime_name in required_targets
            if target_regime_name in declared_carriers
            and (target_regime_name, state_name) not in claimed_joint_cells
        }
        errors.update(
            _per_target_law_errors(
                state_name=state_name,
                named_targets=frozenset(named),
                required=frozenset(required),
                all_regime_names=all_regime_names,
                source_label=source_label,
            )
        )
        cells = {
            target_regime_name: law
            for target_regime_name, law in named.items()
            if target_regime_name in required
            and (target_regime_name, state_name) not in claimed_joint_cells
        }
        collisions = {
            target_regime_name
            for target_regime_name in named
            if (target_regime_name, state_name) in claimed_joint_cells
        }
        if collisions:
            errors.add(
                f"{source_label}: multiple producers claim target-state cell(s) "
                f"{[(target, state_name) for target in sorted(collisions)]}; an "
                "explicit per-target ordinary law and a joint-transition output "
                "cannot own the same state."
            )
        if cells:
            canonical[state_name] = frozendict(cells)

    return frozendict(canonical), tuple(sorted(errors))


def _canonicalize_joint_transitions(
    *,
    phase_slice: RegimePhaseSpec,
    states_per_regime: frozendict[RegimeName, frozenset[StateName]],
    all_regime_names: frozenset[RegimeName],
    source_label: str,
    temporal_targets: frozenset[RegimeName],
) -> tuple[_CanonicalJointTransitions, tuple[str, ...]]:
    """Validate explicit edge scope and unique output ownership of joint kernels."""
    if phase_slice.regime_transition is None:
        return frozendict({}), ()

    declared_targets, declared_errors = _declared_target_errors(
        regime_transition=phase_slice.regime_transition,
        all_regime_names=all_regime_names,
        source_label=source_label,
    )
    errors = set(declared_errors)
    canonical: dict[RegimeName, frozendict[str, JointTransition]] = {}
    for target, kernels in phase_slice.joint_transitions.items():
        if target not in all_regime_names:
            errors.add(
                f"{source_label}: joint_transitions names unknown target '{target}'."
            )
            continue
        if target not in declared_targets:
            errors.add(
                f"{source_label}: joint_transitions target '{target}' is not in the "
                "regime transition's candidate support."
            )
            continue
        if target not in temporal_targets:
            errors.add(
                f"{source_label}: joint_transitions target '{target}' is not "
                "reachable in this phase's temporal graph."
            )
            continue

        claimants: dict[StateName, set[str]] = {}
        for kernel_name, kernel in kernels.items():
            for output in kernel.outputs:
                if output not in states_per_regime[target]:
                    errors.add(
                        f"{source_label}: joint-transition output '{output}' of "
                        f"kernel '{kernel_name}' is not a target state of regime "
                        f"'{target}'."
                    )
                claimants.setdefault(output, set()).add(kernel_name)
        # Every claimant is named: which one came first is not a fact about the
        # declaration.
        errors.update(
            f"{source_label}: multiple producers claim target-state cell "
            f"('{target}', '{output}'): joint kernels "
            f"{' and '.join(f"'{name}'" for name in sorted(names))}."
            for output, names in claimants.items()
            if len(names) > 1
        )
        canonical[target] = frozendict(kernels)

    return frozendict(canonical), tuple(sorted(errors))


def _canonicalize_regime_transition(
    *,
    regime_transition: _PhaseRegimeTransition,
    target_names: frozenset[RegimeName],
) -> _CanonicalRegimeTransition:
    """Rewrite one phase's regime transition into the per-target form.

    - a user per-target dict passes through
    - a coarse callable / `StochasticTransition` maps every regime to one shared
      `_CoarseTransitionCell`, so the engine evaluates the underlying once
      and indexes per target instead of re-evaluating per cell
    - `None` (terminal) stays `None`
    """
    if regime_transition is None:
        return None
    if isinstance(regime_transition, Mapping):
        return frozendict(
            {
                cast("RegimeName", target): cast(
                    "StochasticTransition | _CoarseTransitionCell", cell
                )
                for target, cell in regime_transition.items()
                if target in target_names
            }
        )
    cell = _CoarseTransitionCell(underlying=regime_transition)
    return frozendict(dict.fromkeys(sorted(target_names), cell))


def _split_laws(
    phase_slice: RegimePhaseSpec,
) -> tuple[
    frozendict[StateName, _CanonicalLaw],
    frozendict[StateName, frozendict[RegimeName, _CanonicalLaw]],
]:
    """Split a slice's laws into bare and per-target groups, identities desugared.

    Stochastic-process states are skipped: their transitions are generated
    from the grid's intrinsic transition logic, not from `state_transitions`.
    """
    bare_laws: dict[StateName, _CanonicalLaw] = {}
    per_target_laws: dict[StateName, frozendict[RegimeName, _CanonicalLaw]] = {}
    for state_name, raw in phase_slice.state_transitions.items():
        if isinstance(
            phase_slice.grid_states.get(state_name), _ContinuousStochasticProcess
        ):
            continue
        if isinstance(raw, Mapping):
            per_target_laws[state_name] = frozendict(
                {
                    cast("RegimeName", target_regime_name): _desugar_identity(
                        law=cast("_CanonicalLaw", law),
                        state_name=state_name,
                        grid=phase_slice.grid_states.get(state_name),
                    )
                    for target_regime_name, law in raw.items()
                }
            )
        else:
            bare_laws[state_name] = _desugar_identity(
                law=cast("_CanonicalLaw", raw),
                state_name=state_name,
                grid=phase_slice.grid_states.get(state_name),
            )
    return frozendict(bare_laws), frozendict(per_target_laws)


def _per_target_law_errors(
    *,
    state_name: StateName,
    named_targets: frozenset[RegimeName],
    required: frozenset[RegimeName],
    all_regime_names: frozenset[RegimeName],
    source_label: str,
) -> tuple[str, ...]:
    """Check a per-target state law against graph coverage and known regimes."""
    error_messages: list[str] = []
    missing = required - named_targets
    if missing:
        error_messages.append(
            f"{source_label}: state_transitions['{state_name}'] does not "
            f"cover reachable target(s) {sorted(missing)} retained in the temporal "
            "graph. Provide a law for each, or remove the target from the "
            "regime transition's declared support.",
        )
    unknown = named_targets - all_regime_names
    if unknown:
        error_messages.append(
            f"{source_label}: state_transitions['{state_name}'] names "
            f"unknown regime(s) {sorted(unknown)}.",
        )
    return tuple(error_messages)


def _declared_target_errors(
    *,
    regime_transition: _PhaseRegimeTransition,
    all_regime_names: frozenset[RegimeName],
    source_label: str,
) -> tuple[frozenset[RegimeName], tuple[str, ...]]:
    """Read declared target support and report unknown mapping keys.

    - per-target dict ⇒ its key set (unknown regime names are errors)
    - vector `StochasticTransition` with `targets` ⇒ its declared targets
    - any other coarse callable or `StochasticTransition` ⇒ all regimes

    Return the declared targets and the violations found along the way.
    """
    declared = frozenset(
        candidate_targets_from_transition(
            transition=regime_transition,
            all_regime_names=all_regime_names,
        )
    )
    unknown = declared - all_regime_names
    errors = (
        (
            (
                f"{source_label}: the per-target regime transition names "
                f"unknown regime(s) {sorted(unknown)}."
            ),
        )
        if unknown
        else ()
    )
    return declared & all_regime_names, errors


def _desugar_identity(
    *,
    law: _CanonicalLaw,
    state_name: StateName,
    grid: Grid | AgeSpecializedGrid | None,
) -> _CanonicalLaw:
    """Rebuild a `fixed_transition` identity with the source grid's annotation."""
    if not isinstance(law, _IdentityTransition):
        return law
    annotation = DiscreteState if isinstance(grid, DiscreteGrid) else ContinuousState
    return _IdentityTransition(state_name=state_name, annotation=annotation)
