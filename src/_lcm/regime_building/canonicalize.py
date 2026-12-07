"""The model-level canonicalization stage.

`canonicalize_phased_regimes` rewrites every regime's phase slices into the canonical
target-granular form: each `state_transitions` value becomes a
`Mapping[RegimeName, law]` over exactly the retained temporal targets that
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
from types import MappingProxyType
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
type _CanonicalStateTransitions = MappingProxyType[
    StateName, MappingProxyType[RegimeName, _CanonicalLaw]
]
type _CanonicalRegimeTransition = (
    MappingProxyType[RegimeName, StochasticTransition | _CoarseTransitionCell] | None
)
type _CanonicalJointTransitions = MappingProxyType[
    RegimeName, MappingProxyType[str, JointTransition]
]


def canonicalize_phased_regimes(
    *,
    raw_specs: Mapping[RegimeName, PhasedRegimeSpec],
    all_regime_names: frozenset[RegimeName],
    solution_reachability: PhaseReachability | None = None,
    simulation_reachability: PhaseReachability | None = None,
) -> MappingProxyType[RegimeName, PhasedRegimeSpec]:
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
            law names an unknown regime, a state law does not cover every
            retained temporal target carrying the state, or a law sets a state
            that neither its regime nor any target regime carries.

    """
    errors = _uncarried_law_errors(
        raw_specs=raw_specs,
        all_regime_names=all_regime_names,
        reachabilities=(solution_reachability, simulation_reachability),
    )

    canonical_specs: dict[RegimeName, PhasedRegimeSpec] = {}
    for phase_name in ("solution", "simulation"):
        phase_reachability = (
            solution_reachability
            if phase_name == "solution"
            else simulation_reachability
        )
        states_per_regime = {
            regime_name: frozenset(getattr(spec, phase_name).grid_states)
            for regime_name, spec in raw_specs.items()
        }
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
                markov_draw_laws=MappingProxyType(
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
        raise ModelInitializationError(format_messages(sorted(set(errors))))

    return MappingProxyType(canonical_specs)


def _uncarried_law_errors(
    *,
    raw_specs: Mapping[RegimeName, PhasedRegimeSpec],
    all_regime_names: frozenset[RegimeName],
    reachabilities: tuple[PhaseReachability | None, PhaseReachability | None],
) -> list[str]:
    """Report laws for a state that neither the source nor any target carries.

    A law for one of the source's own states is required even where no target
    carries the state, so only laws for states outside the source are checked.
    Targets and states are read across both phases; a phase's targets are the
    ones its graph retains, or the declared support where no graph is given.
    """
    states_per_regime = {
        regime_name: frozenset(spec.solution.grid_states)
        | frozenset(spec.simulation.grid_states)
        for regime_name, spec in raw_specs.items()
    }
    errors: list[str] = []
    for regime_name, spec in raw_specs.items():
        targets = all_regime_names & frozenset(
            target
            for phase_slice, reachability in zip(
                (spec.solution, spec.simulation), reachabilities, strict=True
            )
            for target in (
                candidate_targets_from_transition(
                    transition=phase_slice.regime_transition,
                    all_regime_names=all_regime_names,
                )
                if reachability is None
                else reachability.union_targets(source=regime_name)
            )
        )
        if not targets:
            continue
        law_states = frozenset(spec.solution.state_transitions) | frozenset(
            spec.simulation.state_transitions
        )
        errors.extend(
            f"regime '{regime_name}': `next_{state_name}` sets state "
            f"'{state_name}', which no target regime carries; targets "
            f"{sorted(targets)} all lack it. Remove the law, or add "
            f"'{state_name}' to the states of a target."
            for state_name in sorted(law_states - states_per_regime[regime_name])
            if not any(state_name in states_per_regime[t] for t in targets)
        )
    return errors


def _canonicalize_phase_transitions(
    *,
    phase_slice: RegimePhaseSpec,
    states_per_regime: Mapping[RegimeName, frozenset[StateName]],
    all_regime_names: frozenset[RegimeName] | None = None,
    source_label: str = "",
    temporal_targets: frozenset[RegimeName] | None = None,
    claimed_joint_cells: frozenset[tuple[RegimeName, StateName]] = frozenset(),
) -> tuple[_CanonicalStateTransitions, list[str]]:
    """Expand one phase slice's laws into the canonical per-target form.

    Returns the canonical mapping and the violations found along the way.
    """
    if all_regime_names is None:
        all_regime_names = frozenset(states_per_regime)
    if phase_slice.regime_transition is None:
        return MappingProxyType({}), []

    bare_laws, per_target_laws = _split_laws(phase_slice)

    declared_targets, errors = _declared_target_errors(
        regime_transition=phase_slice.regime_transition,
        all_regime_names=all_regime_names,
        source_label=source_label,
    )
    required_targets = (
        declared_targets if temporal_targets is None else temporal_targets
    )

    canonical: dict[StateName, MappingProxyType[RegimeName, _CanonicalLaw]] = {}
    for state_name, law in bare_laws.items():
        carriers = {
            target_regime_name
            for target_regime_name in required_targets
            if state_name in states_per_regime.get(target_regime_name, frozenset())
            and (target_regime_name, state_name) not in claimed_joint_cells
        }
        if carriers:
            canonical[state_name] = MappingProxyType(
                dict.fromkeys(sorted(carriers), law)
            )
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
        errors += _per_target_law_errors(
            state_name=state_name,
            named_targets=frozenset(named),
            required=frozenset(required),
            all_regime_names=all_regime_names,
            source_label=source_label,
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
            errors.append(
                f"{source_label}: multiple producers claim target-state cell(s) "
                f"{[(target, state_name) for target in sorted(collisions)]}; an "
                "explicit per-target ordinary law and a joint-transition output "
                "cannot own the same state."
            )
        if cells:
            canonical[state_name] = MappingProxyType(cells)

    return MappingProxyType(canonical), errors


def _canonicalize_joint_transitions(
    *,
    phase_slice: RegimePhaseSpec,
    states_per_regime: Mapping[RegimeName, frozenset[StateName]],
    all_regime_names: frozenset[RegimeName],
    source_label: str,
    temporal_targets: frozenset[RegimeName],
) -> tuple[_CanonicalJointTransitions, list[str]]:
    """Validate explicit edge scope and unique output ownership of joint kernels."""
    if phase_slice.regime_transition is None:
        return MappingProxyType({}), []

    declared_targets, errors = _declared_target_errors(
        regime_transition=phase_slice.regime_transition,
        all_regime_names=all_regime_names,
        source_label=source_label,
    )
    canonical: dict[RegimeName, MappingProxyType[str, JointTransition]] = {}
    for target, kernels in phase_slice.joint_transitions.items():
        if target not in all_regime_names:
            errors.append(
                f"{source_label}: joint_transitions names unknown target '{target}'."
            )
            continue
        if target not in declared_targets:
            errors.append(
                f"{source_label}: joint_transitions target '{target}' is not in the "
                "regime transition's candidate support."
            )
            continue
        if target not in temporal_targets:
            errors.append(
                f"{source_label}: joint_transitions target '{target}' is not "
                "reachable in this phase's temporal graph."
            )
            continue

        owners: dict[StateName, str] = {}
        for kernel_name, kernel in kernels.items():
            for output in kernel.outputs:
                if output not in states_per_regime[target]:
                    errors.append(
                        f"{source_label}: joint-transition output '{output}' of "
                        f"kernel '{kernel_name}' is not a target state of regime "
                        f"'{target}'."
                    )
                previous = owners.get(output)
                if previous is not None:
                    errors.append(
                        f"{source_label}: multiple producers claim target-state "
                        f"cell ('{target}', '{output}'): joint kernels "
                        f"'{previous}' and '{kernel_name}'."
                    )
                else:
                    owners[output] = kernel_name
        canonical[target] = MappingProxyType(dict(kernels))

    return MappingProxyType(canonical), errors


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
        cells = cast(
            "Mapping[RegimeName, StochasticTransition | _CoarseTransitionCell]",
            regime_transition,
        )
        return MappingProxyType(
            {target: cell for target, cell in cells.items() if target in target_names}
        )
    cell = _CoarseTransitionCell(underlying=regime_transition)
    return MappingProxyType(dict.fromkeys(sorted(target_names), cell))


def _split_laws(
    phase_slice: RegimePhaseSpec,
) -> tuple[
    dict[StateName, _CanonicalLaw],
    dict[StateName, Mapping[RegimeName, _CanonicalLaw]],
]:
    """Split a slice's laws into bare and per-target groups, identities desugared.

    Stochastic-process states are skipped: their transitions are generated
    from the grid's intrinsic transition logic, not from `state_transitions`.
    """
    bare_laws: dict[StateName, _CanonicalLaw] = {}
    per_target_laws: dict[StateName, Mapping[RegimeName, _CanonicalLaw]] = {}
    for state_name, raw in phase_slice.state_transitions.items():
        if isinstance(
            phase_slice.grid_states.get(state_name), _ContinuousStochasticProcess
        ):
            continue
        if isinstance(raw, Mapping):
            named = cast("Mapping[RegimeName, _CanonicalLaw]", raw)
            per_target_laws[state_name] = {
                target_regime_name: _desugar_identity(
                    law=law,
                    state_name=state_name,
                    grid=phase_slice.grid_states.get(state_name),
                )
                for target_regime_name, law in named.items()
            }
        else:
            bare_laws[state_name] = _desugar_identity(
                law=cast("_CanonicalLaw", raw),
                state_name=state_name,
                grid=phase_slice.grid_states.get(state_name),
            )
    return bare_laws, per_target_laws


def _per_target_law_errors(
    *,
    state_name: StateName,
    named_targets: frozenset[RegimeName],
    required: frozenset[RegimeName],
    all_regime_names: frozenset[RegimeName],
    source_label: str,
) -> list[str]:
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
    return error_messages


def _declared_target_errors(
    *,
    regime_transition: _PhaseRegimeTransition,
    all_regime_names: frozenset[RegimeName],
    source_label: str,
) -> tuple[frozenset[RegimeName], list[str]]:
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
        [
            (
                f"{source_label}: the per-target regime transition names "
                f"unknown regime(s) {sorted(unknown)}."
            )
        ]
        if unknown
        else []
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
