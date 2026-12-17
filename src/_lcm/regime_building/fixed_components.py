"""Lower fixed-component Markov states consistently across all model carriers.

Every original code is represented by its group and position within that group.
The original state name remains a DAG function, while initial observations retain
original codes or labels until the simulation input boundary.
"""

import dataclasses
import functools
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, make_dataclass
from typing import cast, no_type_check

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from dags import concatenate_functions

from _lcm.grids.categorical import categorical
from _lcm.identity_transition import _IdentityTransition
from _lcm.regime_building.broadcast import ModelSlotOrder, ModelSlots, merge_model_slots
from _lcm.regime_building.value_adapter import DeclaredDerivedCategoricals
from _lcm.regime_law import RegimeLaws
from _lcm.simulation.initial_conditions import MISSING_CAT_CODE
from _lcm.transition_plans import OriginalLotteryLayout, signature_with_state
from _lcm.typing import (
    DataclassInstance,
    EconFunctionArg,
    ReadOnlyHostArray,
    RegimeNamesToIds,
)
from _lcm.utils.containers import in_message_order, unique_in_order
from _lcm.utils.error_messages import format_messages
from lcm.collective import CollectiveUtility
from lcm.exceptions import RegimeInitializationError
from lcm.grids import DiscreteGrid
from lcm.phased import Phased
from lcm.regime import (
    ActionEntry,
    ConstraintEntry,
    FunctionEntry,
    Regime,
    StateEntry,
    StateTransitionEntry,
)
from lcm.transition import (
    AgeSpecializedFunction,
    JointTransition,
    StochasticTransition,
    fixed_transition,
)
from lcm.typing import (
    ActionName,
    DiscreteState,
    FloatND,
    FunctionName,
    IntND,
    RegimeName,
    ScalarInt,
    StateName,
    UserFunction,
    UserInitialConditions,
    UserParams,
    UserParamsNode,
)

# A declaration `_lower_next_output_reads` walks: a law or helper, a `Phased`
# pair, or a mapping of declarations by name.
type _DeclarationNode = (
    StateTransitionEntry
    | JointTransition
    | AgeSpecializedFunction
    | CollectiveUtility
    | frozendict[str, _DeclarationNode]
)


@dataclass(frozen=True)
class FixedComponentSplit:
    """A code bijection and the original observation domains of its carriers."""

    grids: frozendict[RegimeName, DiscreteGrid]
    """Original simulation grids by regime, before broadcast pruning."""

    rest_grid: DiscreteGrid
    """Grid of positions within each group."""

    fixed_grid: DiscreteGrid
    """Grid of groups."""

    rest_of_code: tuple[int, ...]
    """Position of each original code within its group."""

    fixed_of_code: tuple[int, ...]
    """Group of each original code."""


@dataclass(frozen=True)
class FixedComponentLaw:
    """Restricted storage law with explicit immutable original-slot provenance."""

    restricted: Callable[..., FloatND]
    original_layout: OriginalLotteryLayout

    @no_type_check
    def __call__(self, *args: EconFunctionArg, **kwargs: EconFunctionArg) -> FloatND:
        return self.restricted(*args, **kwargs)


def split_initial_conditions(
    *,
    initial_conditions: UserInitialConditions | pd.DataFrame,
    splits: frozendict[str, FixedComponentSplit],
    user_regimes: frozendict[str, Regime],
    regime_names_to_ids: RegimeNamesToIds,
) -> UserInitialConditions | pd.DataFrame:
    """Split active observations on the host before canonical numeric uploads."""
    present = sorted(name for name in splits if name in initial_conditions)
    if not present:
        return initial_conditions
    is_frame = isinstance(initial_conditions, pd.DataFrame)
    if isinstance(initial_conditions, pd.DataFrame):
        if "regime_name" not in initial_conditions:
            raise ValueError("DataFrame must contain a 'regime_name' column.")
        regime_column = initial_conditions["regime_name"].to_numpy()
        invalid = set(regime_column) - regime_names_to_ids.keys()
        if invalid:
            raise ValueError(
                f"Invalid regime names in 'regime_name' column: {sorted(invalid)}."
            )
        out = initial_conditions.copy()
    else:
        regime_column = np.asarray(initial_conditions["regime_id"])
        out = dict(initial_conditions)
    for name in present:
        split = splits[name]
        active = np.zeros(len(regime_column), dtype=bool)
        code = np.full(len(regime_column), MISSING_CAT_CODE, dtype=np.int32)
        for regime_name, grid in split.grids.items():
            if f"{name}_rest" not in user_regimes[regime_name].states:
                continue
            rows = regime_column == (
                regime_name if is_frame else int(regime_names_to_ids[regime_name])
            )
            active |= rows
            code[rows] = _read_initial_codes(
                initial_conditions=initial_conditions,
                rows=rows,
                name=name,
                grid=grid,
                regime_name=regime_name,
            )
        out.pop(name)
        # A wholly state-absent cohort needs no factor columns; state assembly
        # supplies missing-state sentinels for later entry into a carrier.
        if not active.any():
            continue
        for suffix, table, grid in (
            ("rest", split.rest_of_code, split.rest_grid),
            ("fixed", split.fixed_of_code, split.fixed_grid),
        ):
            factor = (
                np.full(len(code), None, dtype=object)
                if is_frame
                else np.full(len(code), MISSING_CAT_CODE, dtype=np.int32)
            )
            positions = np.asarray(table)[code[active]]
            factor[active] = (
                np.asarray(grid.categories)[positions] if is_frame else positions
            )
            out[f"{name}_{suffix}"] = factor
    return out if isinstance(out, pd.DataFrame) else frozendict(out)


def factor_fixed_components(
    *,
    model_order: ModelSlotOrder,
    regimes: frozendict[str, Regime],
    laws: RegimeLaws,
    fixed_params: UserParams,
    states: frozendict[StateName, StateEntry],
    state_transitions: frozendict[StateName, StateTransitionEntry],
    functions: frozendict[FunctionName, FunctionEntry],
    constraints: frozendict[FunctionName, ConstraintEntry],
    actions: frozendict[ActionName, ActionEntry],
    derived_categoricals: DeclaredDerivedCategoricals,
) -> tuple[
    frozendict[str, Regime],
    UserParams,
    frozendict[StateName, StateEntry],
    frozendict[StateName, StateTransitionEntry],
    frozendict[FunctionName, FunctionEntry],
    frozendict[StateName, FixedComponentSplit],
]:
    """Inventory declarations, then lower each grid and law in its original slot.

    Without a fixed component the model's own declarations pass through as given.
    """
    groups = _collect_groups(regimes=regimes, state_transitions=state_transitions)
    _fail_if_value_grid_is_factored(groups=groups, regimes=regimes, states=states)
    if not groups:
        return (
            regimes,
            fixed_params,
            frozendict(states),
            frozendict(state_transitions),
            frozendict(functions),
            frozendict({}),
        )
    # Resolve masks and the exactly-one-level rule without changing ownership.
    merged, _ = merge_model_slots(
        model_order=model_order,
        user_regimes=regimes,
        laws=laws,
        model_slots=ModelSlots(
            states=states,
            state_transitions=state_transitions,
            functions=functions,
            constraints=constraints,
            actions=actions,
        ),
    )
    occupied = (
        set(states)
        | set(state_transitions)
        | set(functions)
        | set(actions)
        | set(constraints)
        | set(derived_categoricals)
    )
    for regime in regimes.values():
        occupied.update(
            set(regime.states)
            | set(regime.functions)
            | set(regime.actions)
            | set(regime.constraints)
            | set(regime.derived_categoricals)
            | set(regime.state_transitions)
        )
    splits, parts = _create_splits(
        regimes=merged, groups=groups, occupied=frozenset(occupied)
    )
    next_outputs = frozendict(
        {
            f"next_{name}": _recombine(name=f"next_{name}", code_by_parts=parts[name])
            for name in splits
        }
    )
    model_states = dict(states)
    # Renaming must keep the original insertion slot. Canonical edge lowering
    # uses declaration order for lottery axes; pop-and-append permutes a mixed
    # annotated/unannotated Cartesian reduction even after its sizes are restored.
    model_laws = dict(
        _lower_state_laws(
            laws=state_transitions,
            splits=splits,
            parts=parts,
            next_outputs=next_outputs,
        )
    )
    for name, split in splits.items():
        if name in model_states:
            del model_states[name]
            model_states[f"{name}_rest"] = split.rest_grid
        model_states[f"{name}_fixed"] = split.fixed_grid
        model_laws[f"{name}_fixed"] = fixed_transition(f"{name}_fixed")
    new_regimes: dict[str, Regime] = {}
    for regime_name, regime in regimes.items():
        regime_states = dict(regime.states)
        state_laws = _lower_state_laws(
            laws=frozendict(regime.state_transitions),
            splits=splits,
            parts=parts,
            next_outputs=next_outputs,
        )
        regime_functions = {
            name: _lowered(node=func, next_outputs=next_outputs)
            for name, func in regime.functions.items()
        }
        for name, split in splits.items():
            if name in regime_states:
                grid = regime_states.pop(name)
                regime_states[f"{name}_rest"] = (
                    None if grid is None else split.rest_grid
                )
            if regime_name in split.grids:
                regime_functions[name] = _recombine(
                    name=name, code_by_parts=parts[name]
                )
        new_regimes[regime_name] = regime.rebuild(
            state_order=tuple(
                f"{name}_rest" if name in splits else name
                for name in regime.state_order
            ),
            states=regime_states,
            state_transitions=state_laws,
            functions=regime_functions,
            # Rewriting output dependencies preserves every kernel's kind.
            joint_transitions=_lowered(
                node=frozendict(
                    {
                        target: frozendict(kernels)
                        for target, kernels in regime.joint_transitions.items()
                    }
                ),
                next_outputs=next_outputs,
            ),
        )
    return (
        frozendict(new_regimes),
        rename_split_params(params=fixed_params, splits=splits),
        frozendict(model_states),
        frozendict(model_laws),
        # Lowering keeps each declaration's kind and replaces only its leaves.
        frozendict(
            {
                name: _lowered(node=func, next_outputs=next_outputs)
                for name, func in functions.items()
            }
        ),
        splits,
    )


def _lower_state_laws(
    *,
    laws: frozendict[StateName, StateTransitionEntry],
    splits: frozendict[str, FixedComponentSplit],
    parts: frozendict[str, ReadOnlyHostArray],
    next_outputs: frozendict[str, Callable[..., DiscreteState]],
) -> frozendict[StateName, StateTransitionEntry]:
    """Normalize the original graph before decomposing any annotated producer.

    Both the restricted law and its original-lottery descriptor must inherit
    the same normalized callable. Annotation determines storage, not whether
    a transition is allowed to consume an original next-state output.
    """
    lowered: dict[StateName, StateTransitionEntry] = {}
    for name, law in laws.items():
        # Lowering keeps each declaration container and replaces only its leaves.
        normalized = _lowered(node=law, next_outputs=next_outputs)
        lowered[f"{name}_rest" if name in splits else name] = (
            _lower_law(
                law=normalized,
                name=name,
                split=splits[name],
                code_by_parts=parts[name],
            )
            if name in splits
            else normalized
        )
    return frozendict(lowered)


def _lowered[Node: _DeclarationNode](
    *,
    node: Node,
    next_outputs: frozendict[str, Callable[..., DiscreteState]],
) -> Node:
    """Return `node` lowered by `_lower_next_output_reads`, which keeps its kind."""
    return cast("Node", _lower_next_output_reads(node=node, next_outputs=next_outputs))


def _lower_next_output_reads(  # noqa: PLR0911 — one return per declaration kind
    *,
    node: _DeclarationNode,
    next_outputs: frozendict[str, Callable[..., DiscreteState]],
) -> _DeclarationNode:
    """Substitute original next-state reads with their deterministic decode DAG.

    The lowered arguments name the same target's realized transition outputs.
    Parameter discovery and the target-local draw-dependency walk therefore see
    the very dependencies evaluated by solve and simulation. Helpers keep their
    names and parameter ownership; no alias becomes a persisted state or draw.
    """
    if isinstance(node, Phased):
        return Phased(
            solve=_lower_next_output_reads(node=node.solve, next_outputs=next_outputs),
            simulate=_lower_next_output_reads(
                node=node.simulate, next_outputs=next_outputs
            ),
        )
    if isinstance(node, Mapping):
        return frozendict(
            {
                name: _lower_next_output_reads(node=child, next_outputs=next_outputs)
                for name, child in node.items()
            }
        )
    if isinstance(node, StochasticTransition):
        return dataclasses.replace(
            node,
            func=_lower_next_output_reads(node=node.func, next_outputs=next_outputs),
        )
    if isinstance(node, JointTransition):
        # Only output laws may consume already-resolved physical next outputs.
        # Support and probability declarations keep their existing contracts;
        # do not legalize a stochastic conditional probability here.
        return dataclasses.replace(
            node,
            outputs={
                name: _lower_next_output_reads(node=func, next_outputs=next_outputs)
                for name, func in node.outputs.items()
            },
        )
    if isinstance(node, AgeSpecializedFunction):
        return dataclasses.replace(
            node,
            build=functools.partial(
                _build_with_next_outputs, build=node.build, next_outputs=next_outputs
            ),
        )
    if (
        not callable(node)
        or not next_outputs.keys() & inspect.signature(node).parameters.keys()
    ):
        return node
    return concatenate_functions(
        functions=dict(next_outputs) | {"__consumer": node},
        targets="__consumer",
        enforce_signature=False,
        set_annotations=True,
    )


# keyword-only-exempt: library-callback=AgeSpecializedFunction
def _build_with_next_outputs(
    age: float,
    *,
    build: Callable[[float], UserFunction],
    next_outputs: frozendict[str, Callable[..., DiscreteState]],
) -> UserFunction:
    """Decode next-state reads in an age-specialized helper's concrete DAG."""
    # Lowering a function yields a function.
    return cast(
        "UserFunction",
        _lower_next_output_reads(node=build(age), next_outputs=next_outputs),
    )


def rename_split_params(
    *, params: UserParams, splits: frozendict[str, FixedComponentSplit]
) -> UserParams:
    """Retain original transition parameter names at the public boundary."""
    if not splits:
        return params
    regime_names = {regime for split in splits.values() for regime in split.grids}
    renamed: dict[str, UserParamsNode] = dict(params)
    for regime_name in regime_names & params.keys():
        block = params[regime_name]
        if not isinstance(block, Mapping):
            continue
        # Every replaced key is already in the block, so it keeps its slot.
        renamed[regime_name] = _rename_law_params(params=block, splits=splits) | {
            target: _rename_law_params(params=target_params, splits=splits)
            for target in regime_names & block.keys()
            if isinstance(target_params := block[target], Mapping)
        }
    return cast("UserParams", frozendict(renamed))


def _rename_law_params(
    *,
    params: UserParams,
    splits: frozendict[str, FixedComponentSplit],
) -> frozendict[str, UserParamsNode]:
    """Rename function slots without inspecting their parameter payloads.

    Raises:
        ValueError: Naming every state whose law slot is declared under both its
            own and its renamed key, in name order.
    """
    if errors := tuple(
        f"Parameters declare both 'next_{name}' and 'next_{name}_rest'."
        for name in in_message_order(splits)
        if isinstance(params.get(f"next_{name}"), Mapping)
        and f"next_{name}_rest" in params
    ):
        raise ValueError(format_messages(errors))
    renamed = dict(params)
    for name in splits:
        key, replacement = f"next_{name}", f"next_{name}_rest"
        if key not in params or not isinstance(params[key], Mapping):
            continue
        renamed[replacement] = renamed.pop(key)
    return frozendict(renamed)


def _fail_if_value_grid_is_factored(
    *,
    groups: frozendict[StateName, tuple[int, ...]],
    regimes: frozendict[str, Regime],
    states: frozendict[StateName, StateEntry],
) -> None:
    """Raise if a state with a fixed component is declared as a value grid.

    Factoring replaces the declared grid with category grids for the group and the
    rest before user functions are wrapped to receive values, so the values would
    reach them as codes.

    Raises:
        RegimeInitializationError: Naming every such state and declaration, by
            state name.
    """
    declarations = (
        ("the model", states),
        *((f"regime {name!r}", regimes[name].states) for name in sorted(regimes)),
    )
    errors: list[str] = []
    for name in in_message_order(groups):
        for owner, owned in declarations:
            entry = owned.get(name)
            grids = (
                (entry.solve, entry.simulate) if isinstance(entry, Phased) else (entry,)
            )
            if any(
                isinstance(grid, DiscreteGrid) and grid.values is not None  # noqa: PD011
                for grid in grids
            ):
                errors.append(
                    f"State {name!r} in {owner} is declared as "
                    "`DiscreteGrid(values=...)` and its transition declares "
                    f"`fixed_component={groups[name]}`. Fixed-component factoring "
                    "replaces the grid with category grids before user functions "
                    "receive values, so declare the state with a category class "
                    "or drop the fixed component."
                )
    if errors:
        raise RegimeInitializationError(format_messages(tuple(errors)))


def _collect_groups(
    *,
    regimes: frozendict[str, Regime],
    state_transitions: frozendict[StateName, StateTransitionEntry],
) -> frozendict[StateName, tuple[int, ...]]:
    """Require one declared grouping across all law leaves.

    Raises:
        RegimeInitializationError: Naming every state whose declarations differ,
            in name order.
    """
    groups: dict[str, tuple[int, ...]] = {}
    differing: set[str] = set()
    for laws in (
        state_transitions,
        *(regimes[name].state_transitions for name in sorted(regimes)),
    ):
        for name, law in laws.items():
            for leaf in _law_leaves(law):
                if (
                    isinstance(leaf, StochasticTransition)
                    and leaf.fixed_component is not None
                ):
                    previous = groups.setdefault(name, leaf.fixed_component)
                    if previous != leaf.fixed_component:
                        differing.add(name)
    if differing:
        raise RegimeInitializationError(
            format_messages(
                tuple(
                    f"StochasticTransition.fixed_component for {name!r} differs "
                    "between declarations; one state needs one grouping."
                    for name in in_message_order(frozenset(differing))
                )
            )
        )
    return frozendict(groups)


def _create_splits(
    *,
    regimes: frozendict[str, Regime],
    groups: frozendict[str, tuple[int, ...]],
    occupied: frozenset[str],
) -> tuple[
    frozendict[StateName, FixedComponentSplit],
    frozendict[StateName, ReadOnlyHostArray],
]:
    """Resolve every original carrier before replacing any grid or law.

    Raises:
        RegimeInitializationError: Naming every state that cannot be factored, by
            state and regime name. Raised before any split is built.
    """
    if errors := _split_errors(regimes=regimes, groups=groups, occupied=occupied):
        raise RegimeInitializationError(format_messages(errors))
    splits: dict[str, FixedComponentSplit] = {}
    parts: dict[str, ReadOnlyHostArray] = {}
    for name, grouping in groups.items():
        grids: dict[str, DiscreteGrid] = {}
        for regime_name, regime in regimes.items():
            grid = regime.states.get(name)
            if not isinstance(grid, DiscreteGrid):
                continue
            _, table = _group_codes(
                name=name, fixed_component=grouping, n_codes=len(grid.codes)
            )
            table.flags.writeable = False
            grids[regime_name] = grid
            parts[name] = table
        table = parts[name]
        rest_of_code = np.empty(len(grouping), dtype=np.int32)
        for rest, codes in enumerate(table):
            rest_of_code[codes] = rest
        splits[name] = FixedComponentSplit(
            grids=frozendict(grids),
            rest_grid=DiscreteGrid(
                category_class=_labels(prefix=f"{name}_rest", n=table.shape[0])
            ),
            fixed_grid=DiscreteGrid(
                category_class=_labels(prefix=f"{name}_fixed", n=table.shape[1])
            ),
            rest_of_code=tuple(int(code) for code in rest_of_code),
            fixed_of_code=grouping,
        )
    return frozendict(splits), frozendict(parts)


def _split_errors(
    *,
    regimes: frozendict[str, Regime],
    groups: frozendict[str, tuple[int, ...]],
    occupied: frozenset[str],
) -> tuple[str, ...]:
    """Name each state whose fixed component `_create_splits` cannot factor."""
    errors: list[str] = []
    for name in in_message_order(groups):
        if taken := sorted({f"{name}_rest", f"{name}_fixed"} & occupied):
            errors.append(
                f"Factoring the fixed component of {name!r} needs the names "
                f"{taken}, which the model or a regime already uses."
            )
            continue
        carried = False
        for regime_name in in_message_order(regimes):
            regime = regimes[regime_name]
            if name not in regime.states:
                if name in regime.state_transitions:
                    errors.append(
                        f"Fixed component of {name!r} cannot preserve an ingress/reset "
                        f"from regime {regime_name!r} without that state."
                    )
                continue
            carried = True
            grid = regime.states[name]
            if not isinstance(grid, DiscreteGrid):
                errors.append(
                    f"StochasticTransition.fixed_component on {name!r} in regime "
                    f"{regime_name!r} needs a DiscreteGrid state."
                )
                continue
            try:
                _group_codes(
                    name=name, fixed_component=groups[name], n_codes=len(grid.codes)
                )
            except RegimeInitializationError as error:
                errors.append(str(error))
        if not carried:
            errors.append(f"Fixed component of {name!r} has no state carrier.")
    # Regimes holding one grid of a state repeat its grouping error.
    return unique_in_order(tuple(errors))


def _read_initial_codes(
    *,
    initial_conditions: UserInitialConditions | pd.DataFrame,
    rows: np.ndarray,
    name: str,
    grid: DiscreteGrid,
    regime_name: RegimeName,
) -> np.ndarray:
    """Read only meaningful observations using their original regime's domain."""
    if not rows.any():
        return np.empty(0, dtype=np.int32)
    if isinstance(initial_conditions, pd.DataFrame):
        values = initial_conditions.loc[rows, name]
        mapped = values.map(dict(zip(grid.categories, grid.codes, strict=True)))
        if mapped.isna().any():
            bad = sorted(set(values.loc[mapped.isna()].astype(str)))
            raise ValueError(
                f"Invalid labels for {name!r} in regime {regime_name!r}: {bad}."
            )
        return mapped.to_numpy(dtype=np.int32)
    values = np.asarray(initial_conditions[name])[rows]
    if not np.all(
        np.isfinite(values)
        & (values >= 0)
        & (values < len(grid.codes))
        & (values == np.floor(values))
    ):
        raise ValueError(
            f"Invalid categorical codes for {name!r} in regime {regime_name!r}."
        )
    return values.astype(np.int32)


def _law_leaves(
    law: StateTransitionEntry,
) -> tuple[UserFunction | StochasticTransition | None, ...]:
    """Flatten declaration containers without changing phase or target ownership."""
    if isinstance(law, Phased):
        return _law_leaves(law.solve) + _law_leaves(law.simulate)
    if isinstance(law, Mapping):
        return tuple(leaf for value in law.values() for leaf in _law_leaves(value))  # noqa: MOR002 - the leaves are only checked for one shared grouping
    return (law,)


def _lower_law(
    *,
    law: StateTransitionEntry,
    name: str,
    split: FixedComponentSplit,
    code_by_parts: np.ndarray,
) -> StateTransitionEntry:
    """Restrict every supported leaf, preserving its phase and target containers."""
    if isinstance(law, Phased):
        return Phased(
            solve=_lower_law(
                law=law.solve, name=name, split=split, code_by_parts=code_by_parts
            ),
            simulate=_lower_law(
                law=law.simulate, name=name, split=split, code_by_parts=code_by_parts
            ),
        )
    if isinstance(law, Mapping):
        # Each per-target leaf lowers to a leaf, so the mapping stays per-target.
        return cast(
            "StateTransitionEntry",
            frozendict(
                {
                    target: _lower_law(
                        law=leaf, name=name, split=split, code_by_parts=code_by_parts
                    )
                    for target, leaf in law.items()
                }
            ),
        )
    if law is None:
        return None
    if isinstance(law, _IdentityTransition):
        return fixed_transition(f"{name}_rest")
    if (
        not isinstance(law, StochasticTransition)
        or law.fixed_component != split.fixed_of_code
    ):
        raise RegimeInitializationError(
            f"Every law of {name!r} must declare the same fixed_component "
            "or use fixed_transition; an unannotated/reset law cannot "
            "establish group preservation."
        )
    provenance = FixedComponentLaw(
        restricted=_restricted_law(
            func=law.func,
            state_name=name,
            fixed_of_code=np.asarray(split.fixed_of_code),
            code_by_parts=code_by_parts,
        ),
        original_layout=OriginalLotteryLayout(
            state_name=name,
            rest_of_code=split.rest_of_code,
            fixed_of_code=split.fixed_of_code,
            probabilities=law.func,
        ),
    )
    return StochasticTransition(func=_publish_fixed_component_law(provenance))


def _publish_fixed_component_law(
    provenance: FixedComponentLaw,
) -> Callable[..., FloatND]:
    """Publish an inspectable bound-method forwarder with the restricted signature.

    The fingerprint guard rejects opaque callable-object dispatch. A Python bound
    method instead exposes the exact receiver attributes it reads, without any
    certificate exception. ``__wrapped__`` is the explicit lowering protocol read
    by the canonical plan builder, never recovered from closure cell contents.
    """
    bound = provenance.__call__

    @no_type_check
    def forwarded(*args: EconFunctionArg, **kwargs: EconFunctionArg) -> FloatND:
        return bound(*args, **kwargs)

    forwarded.__wrapped__ = bound  # ty: ignore[missing-attribute]
    signature = inspect.signature(provenance.restricted)
    forwarded.__signature__ = signature  # ty: ignore[missing-attribute]
    forwarded.__annotations__ = dict(
        getattr(provenance.restricted, "__annotations__", {})
    )
    forwarded.__name__ = getattr(provenance.restricted, "__name__", "restricted")
    return forwarded


def _group_codes(
    *, name: str, fixed_component: tuple[int, ...], n_codes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Map each code to its group, and (position, group) back to the code."""
    fixed_of_code = np.asarray(fixed_component, dtype=np.int32)
    if fixed_of_code.shape != (n_codes,):
        msg = (
            f"StochasticTransition.fixed_component for {name!r} has "
            f"{fixed_of_code.size} "
            f"entries; the state has {n_codes} codes."
        )
        raise RegimeInitializationError(msg)
    groups, sizes = np.unique(fixed_of_code, return_counts=True)
    if groups.tolist() != list(range(groups.size)) or len(set(sizes.tolist())) != 1:
        msg = (
            f"StochasticTransition.fixed_component for {name!r} must label "
            "groups 0..k-1 "
            f"of equal size; found groups {groups.tolist()} with sizes "
            f"{sizes.tolist()}."
        )
        raise RegimeInitializationError(msg)
    code_by_parts = np.empty((int(sizes[0]), groups.size), dtype=np.int32)
    for group in range(groups.size):
        members = np.flatnonzero(fixed_of_code == group)
        code_by_parts[:, group] = members
    return fixed_of_code, code_by_parts


def _restricted_law(
    *,
    func: Callable[..., FloatND],
    state_name: StateName,
    fixed_of_code: np.ndarray,
    code_by_parts: np.ndarray,
) -> Callable[..., FloatND]:
    """The user's law, read at the targets that share the current code's group."""
    fixed_table = jnp.asarray(fixed_of_code)
    parts_table = jnp.asarray(code_by_parts)

    # The original law may reach the state through named DAG helpers, or not
    # need it at all (one group). The restriction itself still needs the
    # current group. Declare that dependency on this adapter, not on func.
    signature, reads_state_directly = signature_with_state(
        func=func, state_name=state_name
    )
    names = tuple(signature.parameters)

    # Generated per model, so the claw must not wrap it: model fingerprinting reads
    # a plain closure, but refuses a beartype wrapper it did not capture at import.
    @no_type_check
    def restricted(*args: EconFunctionArg, **kwargs: EconFunctionArg) -> FloatND:
        arguments = dict(zip(names, args, strict=False)) | kwargs
        call_arguments = (
            arguments
            if reads_state_directly
            else {key: value for key, value in arguments.items() if key != state_name}
        )
        full = func(**call_arguments)
        return full[..., parts_table[:, fixed_table[arguments[state_name]]]]

    restricted.__signature__ = signature  # ty: ignore[missing-attribute]
    restricted.__annotations__ = dict(getattr(func, "__annotations__", {}))
    if not reads_state_directly:
        restricted.__annotations__[state_name] = DiscreteState
    restricted.__name__ = f"next_{state_name}_rest"
    return restricted


def _recombine(*, name: str, code_by_parts: np.ndarray) -> Callable[..., DiscreteState]:
    """A DAG function named after the state, returning the original code."""
    table = jnp.asarray(code_by_parts).reshape(-1)
    n_fixed = code_by_parts.shape[1]
    rest, fixed = f"{name}_rest", f"{name}_fixed"

    @no_type_check
    def recombine(**kwargs: DiscreteState) -> DiscreteState:
        index = kwargs[rest] * n_fixed + kwargs[fixed]
        return _gather_codes(table=table, index=index)

    recombine.__signature__ = inspect.Signature(  # ty: ignore[missing-attribute]
        [
            inspect.Parameter(
                rest, inspect.Parameter.KEYWORD_ONLY, annotation=DiscreteState
            ),
            inspect.Parameter(
                fixed, inspect.Parameter.KEYWORD_ONLY, annotation=DiscreteState
            ),
        ],
        return_annotation=DiscreteState,
    )
    recombine.__annotations__ = {
        rest: DiscreteState,
        fixed: DiscreteState,
        "return": DiscreteState,
    }
    recombine.__name__ = name
    return recombine


def _gather_codes(*, table: IntND, index: IntND) -> IntND:
    """Read code-table entries with the index's explicit device layout."""
    # A vector index preserves the explicit gather layout through mapped kernels.
    indices = jnp.expand_dims(index, axis=-1)
    gathered = table.at[indices].get(out_sharding=jax.typeof(indices).sharding)  # noqa: PD008
    return jnp.squeeze(gathered, axis=-1)


def _labels(*, prefix: str, n: int) -> type[DataclassInstance]:
    # `make_dataclass` is typed as returning a bare `type`.
    labels = cast(
        "type[DataclassInstance]",
        make_dataclass(
            prefix.title().replace("_", ""), [(f"c{i}", ScalarInt) for i in range(n)]
        ),
    )
    return categorical(ordered=False)(labels)
