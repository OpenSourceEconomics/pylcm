"""Collect state transition functions from user-facing `state_transitions`.

`collect_state_transitions` walks a regime's `state_transitions` and returns
every state's transition *function* — a bare callable, a `StochasticTransition`
(callable via `__call__`), a grid-annotated identity for `fixed_transition`
entries, or the variants of a per-target dict.

The companion validation-metadata collector for the `StochasticTransition` entries
lives in `_lcm.regime_building.stochastic_state_transitions`; keeping it
separate lets this module stay free of any dependency on the user-facing
`Regime`.
"""

from collections.abc import Mapping
from typing import Literal, TypeAliasType, cast

from dags.tree import QNAME_DELIMITER

from _lcm.identity_transition import _IdentityTransition
from _lcm.processes.base import _ContinuousStochasticProcess
from _lcm.processes.joint_normal_lowering import JointStateEntry
from _lcm.typing import RegimeName, StateName, TransitionFunctionName
from _lcm.utils.containers import in_message_order
from _lcm.utils.error_messages import format_messages
from lcm.exceptions import (
    RegimeInitializationError,
)
from lcm.grids import DiscreteGrid
from lcm.phased import Phased
from lcm.typing import ContinuousState, DiscreteState, UserFunction

type _StateLaw = UserFunction | Phased | frozendict[RegimeName, UserFunction | Phased]
# A regime's states and state laws as declared: the public `Regime` fields, or
# the same slots of any regime-like declaration the params template walks.
type RegimeStates = frozendict[StateName, JointStateEntry]
type RegimeStateTransitions = frozendict[StateName, _StateLaw | None]


def collect_state_transitions(
    *,
    states: RegimeStates,
    state_transitions: RegimeStateTransitions,
    joint_output_names: frozenset[StateName] = frozenset(),
    phase: Literal["solve", "simulate"] | None = None,
) -> frozendict[TransitionFunctionName, UserFunction | Phased]:
    """Collect state transition functions from `state_transitions`.

    For each state, produces entries keyed as `f"next_{name}"`:
    - continuous stochastic process -> skipped (process transitions are built
      directly in `_process_regime_core`)
    - `fixed_transition` entry -> rebuilt with the state's grid-matched
      annotation
    - Callable -> used directly
    - `StochasticTransition` -> used directly (callable via `__call__`)
    - Per-target dict -> ALL variants with qualified names
      (e.g., `next_health__working`, `next_health__retired`)

    Target-only states (in `state_transitions` but not in `states`) are also
    collected. These have no grid in the source regime; `fixed_transition` is
    rejected by validation there, so only callables, StochasticTransition, and
    per-target dicts remain.

    Raises:
        RegimeInitializationError: If states have no entry in `state_transitions`;
            one error names every such state, in name order.

    """
    missing = tuple(
        f"State '{name}' has no entry in state_transitions. "
        "Use `fixed_transition(state_name)` for fixed states."
        for name in in_message_order(states)
        if not _is_process_state(states[name])
        and name not in state_transitions
        and name not in joint_output_names
    )
    if missing:
        raise RegimeInitializationError(format_messages(missing))

    transitions: dict[TransitionFunctionName, UserFunction | Phased] = {}
    for name, grid in states.items():
        # Process transitions built directly in _process_regime_core
        if _is_process_state(grid):
            continue
        if name not in state_transitions:
            continue

        raw = _select_phase(law=state_transitions[name], phase=phase)
        if isinstance(raw, _IdentityTransition):
            ann = DiscreteState if isinstance(grid, DiscreteGrid) else ContinuousState
            transitions[f"next_{name}"] = _make_identity_fn(
                state_name=name, annotation=ann
            )
        elif raw is not None:
            transitions |= _raw_transitions(name=name, raw=raw)

    # Second pass: target-only states (in state_transitions but not in states).
    for name, raw in state_transitions.items():
        if name not in states and raw is not None:
            selected = _select_phase(law=raw, phase=phase)
            if selected is not None:
                transitions |= _raw_transitions(name=name, raw=selected)

    return frozendict(transitions)


def _is_process_state(grid: JointStateEntry) -> bool:
    """Whether a state's transition is built from its process, not declared."""
    return isinstance(grid, _ContinuousStochasticProcess) or (
        isinstance(grid, Phased)
        and isinstance(grid.solve, _ContinuousStochasticProcess)
    )


def _select_phase(
    *, law: _StateLaw | None, phase: Literal["solve", "simulate"] | None
) -> _StateLaw | None:
    """Select one phase for evaluation, or retain both for parameter discovery."""
    if isinstance(law, Phased) and phase is not None:
        selected = law.solve if phase == "solve" else law.simulate
        return frozendict(selected) if isinstance(selected, Mapping) else selected
    return law


def _make_identity_fn(
    *, state_name: StateName, annotation: TypeAliasType
) -> _IdentityTransition:
    """Create an identity transition for a fixed state."""
    return _IdentityTransition(state_name=state_name, annotation=annotation)


def _raw_transitions(
    *, name: StateName, raw: _StateLaw
) -> frozendict[TransitionFunctionName, UserFunction | Phased]:
    """Return the transition entries of a single raw law, keyed by function name.

    A `Phased` entry is registered as-is; consumers that need a single
    callable resolve it for their phase (`Regime.get_all_functions`), while
    the params-template collector unions both variants' parameters.

    An outer `Phased` with a per-target dict on at least one side is NORMALIZED
    into the inner form — one qualified key per target, each carrying a `Phased` of
    that target's two laws. `Phased` of dicts is not a value any consumer
    understands: registered as-is it would reach `Regime.get_all_functions` as a
    raw dict where a callable is required. The two forms mean the same thing, and
    the per-key one is what the engine already consumes.

    A **bare** law on one side (map-vs-bare) BROADCASTS over the per-target side's
    targets — the same meaning a bare state law has outside `Phased`. The
    union of the per-target sides defines the template targets. A missing side
    contributes no function or parameter for that target. Phase-specific
    evaluation collects only the selected side.

    Note this produces a `Phased` value *under a per-target key*, which is exactly
    what `_validate_per_target_dict` forbids a USER to write (`Phased` is
    outermost-only). No contradiction: that rule governs the user's spelling, this
    is the internal normal form the outer spelling is rewritten INTO.
    """
    if isinstance(raw, Phased) and (
        isinstance(raw.solve, Mapping) or isinstance(raw.simulate, Mapping)
    ):
        targets = dict.fromkeys(
            target
            for side in (raw.solve, raw.simulate)
            if isinstance(side, Mapping)
            for target in side
        )
        return frozendict(
            {
                f"next_{name}{QNAME_DELIMITER}{target_regime_name}": Phased(
                    solve=_phase_cell(side=raw.solve, target=target_regime_name),
                    simulate=_phase_cell(side=raw.simulate, target=target_regime_name),
                )
                for target_regime_name in targets
            }
        )
    if callable(raw) or isinstance(raw, Phased):
        return frozendict({f"next_{name}": cast("UserFunction", raw)})
    if isinstance(raw, Mapping):
        return frozendict(
            {
                f"next_{name}{QNAME_DELIMITER}{target_regime_name}": cast(
                    "UserFunction", law
                )
                for target_regime_name, law in raw.items()
            }
        )
    return frozendict()


def _phase_cell(*, side: _StateLaw | None, target: RegimeName) -> UserFunction | None:
    """Return one phase side's law for `target`: its cell, or the bare law broadcast."""
    if isinstance(side, Mapping):
        return cast("UserFunction | None", side.get(target))
    return cast("UserFunction", side)
