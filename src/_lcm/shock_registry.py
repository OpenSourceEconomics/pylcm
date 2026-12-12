"""Bind named current innovations separately from legacy process state coordinates.

Registry records are declarations, not executable shock kernels. Legacy adapters retain
phase and regime ownership and their original physical-grid rule; they never replace
that rule by a superficially similar base-node rule.
"""

import inspect
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import cast

import jax.numpy as jnp

from _lcm.params.numeric_roles import (
    NumericRole,
    callable_param_roles,
    merge_roles,
)
from _lcm.processes.iid import _IIDProcess
from _lcm.regime_building.value_adapter import (
    StageClock,
    adapt_user_function,
    encoding_grid,
)
from _lcm.regime_law import RegimeLaw, RegimeLaws
from _lcm.utils.error_messages import path_segment_name_errors
from lcm.exceptions import (
    InvalidNameError,
    InvalidParamsError,
    ShockDeclarationError,
    UnsupportedOperationError,
)
from lcm.grids import DiscreteGrid
from lcm.phased import Phased
from lcm.processes import JointNormalIIDProcess
from lcm.regime import Regime, StateEntry
from lcm.shocks import (
    Discrete,
    LawCallable,
    LawInput,
    ShockGroup,
    ShockGroupName,
    ShockName,
    Uniform,
    _arguments,
    _ConditionedLookup,
    _fingerprint,
)
from lcm.state_conditioned import StateConditioned
from lcm.transition import ByAge
from lcm.typing import (
    FunctionName,
    ParameterName,
    Phase,
    ReferenceName,
    RegimeName,
    ScalarBool,
    StateName,
    UserFunction,
    UserParams,
)


@dataclass(frozen=True, kw_only=True)
class BaseInnovation:
    """Identify a base coordinate without a physical value or local node index."""

    group: ShockGroupName
    """Model group name."""
    shock: ShockName
    """Named innovation within the group."""
    measure: str
    """Standard normal or unit uniform base measure."""

    @property
    def identity(self) -> tuple[ShockName, int]:
        """Return the scalar address name and component, independent of grouping."""
        return self.shock, 0


@dataclass(frozen=True, kw_only=True)
class ShockBinding:
    """Retain one consumer's law dependencies before ordinary variable pruning."""

    group: ShockGroup
    """Law with categorical conditioning bound to this phase's domain."""
    state_inputs: frozenset[StateName]
    """Transitive current-state inputs of the law."""
    state_domains: frozendict[StateName, StateEntry]
    """Unpruned state domains, including carried-state phase declarations."""
    categorical_domains: frozendict[StateName, DiscreteGrid]
    """Demanded categorical law inputs, including derived solve imputations."""
    functions: frozendict[FunctionName, LawCallable]
    """Current-state DAG available to the law in this phase."""
    params_template: frozendict[ParameterName, str]
    """Group-local runtime slots; these are not ordinary regime parameters."""
    param_roles: frozendict[ParameterName, NumericRole]
    """Mapping of each group-local slot to the numeric role its value is cast to."""
    callable_parameters: frozenset[ParameterName]
    """Parameter leaves read by the law's transitive callable closure."""


@dataclass(frozen=True, kw_only=True)
class LegacyIIDAdapter:
    """Describe a legacy process without changing its type, timing or rule."""

    declaration: _IIDProcess | JointNormalIIDProcess
    """Original physical-grid declaration, including its draw mode."""
    physical_names: tuple[ShockName, ...]
    """Physical outputs; a joint declaration stays joint."""
    phase: Phase
    """Phase whose process this declaration describes."""
    regime: RegimeName
    """Owner; legacy laws may differ across regimes and phases."""
    name: StateName
    """Original state or joint-process declaration key."""

    @property
    def fingerprint(self) -> str:
        """Identify the full compatibility declaration independently of its nodes."""
        return _fingerprint((self.regime, self.phase, self.name, self.declaration))


@dataclass(frozen=True, kw_only=True)
class ShockRegistry:
    """Snapshot explicit groups and regime/phase-specific compatibility records."""

    groups: frozendict[ShockGroupName, ShockGroup]
    """Model declarations; shared references resolve to these exact objects."""
    innovations: frozendict[ShockName, BaseInnovation]
    """Named base identities; category codes and quadrature positions are absent."""
    bindings: frozendict[tuple[RegimeName, Phase, ShockGroupName], ShockBinding]
    """Law input and parameter namespaces for every explicit consumer."""
    legacy: frozendict[tuple[RegimeName, Phase, StateName], LegacyIIDAdapter]
    """Unmodified legacy declarations, with their original ownership."""

    @property
    def discrete_grids(self) -> frozendict[ShockName, DiscreteGrid]:
        """Mark physical categorical codes for the ordinary user-function adapter."""
        return frozendict(
            {
                name: DiscreteGrid(law.categories)
                for group in self.groups.values()
                for name, law in group.shocks.items()
                if isinstance(law, Discrete)
            }
        )

    @property
    def params_template(
        self,
    ) -> frozendict[ShockGroupName, frozendict[ParameterName, str]]:
        """Return the shared group-local runtime slots of active declarations."""
        groups: dict[ShockGroupName, dict[ParameterName, str]] = {}
        for (_, _, name), binding in self.bindings.items():
            if binding.params_template:
                groups.setdefault(name, {}).update(binding.params_template)
        return frozendict({name: frozendict(slots) for name, slots in groups.items()})

    @property
    def param_roles(
        self,
    ) -> frozendict[ShockGroupName, frozendict[ParameterName, NumericRole]]:
        """Return each group-local slot's numeric role across active declarations."""
        groups: dict[ShockGroupName, dict[ParameterName, NumericRole]] = {}
        for (_, _, name), binding in self.bindings.items():
            slots = groups.setdefault(name, {})
            for slot, role in binding.param_roles.items():
                slots[slot] = merge_roles(
                    name=f"{name}__{slot}",
                    left=slots.get(slot, NumericRole.AS_GIVEN),
                    right=role,
                )
        return frozendict({name: frozendict(slots) for name, slots in groups.items()})

    @property
    def state_inputs_by_regime(self) -> frozendict[RegimeName, frozenset[StateName]]:
        """Retain current-law state dependencies in both canonical phase walks."""
        inputs: dict[RegimeName, frozenset[StateName]] = {}
        for (regime, _, _), binding in self.bindings.items():
            inputs[regime] = inputs.get(regime, frozenset()) | binding.state_inputs
        return frozendict(inputs)

    @property
    def helper_inputs_by_regime(
        self,
    ) -> frozendict[RegimeName, frozenset[FunctionName]]:
        """Retain only helpers transitively read by a declared law."""
        helpers: dict[RegimeName, frozenset[FunctionName]] = {}
        for (regime, _, _), binding in self.bindings.items():
            helpers[regime] = helpers.get(regime, frozenset()) | frozenset(
                binding.functions
            )
        return frozendict(helpers)


def law_input_validity(
    *, binding: ShockBinding, inputs: frozendict[ReferenceName, LawInput]
) -> ScalarBool:
    """Validate canonical category codes before a callable can hide an invalid one."""
    valid = jnp.asarray(a=True)
    for name, grid in binding.categorical_domains.items():
        code = jnp.asarray(inputs[name])
        if code.ndim != 0 or code.dtype.kind not in "iu":
            return jnp.asarray(a=False)
        valid &= (code >= 0) & (code < len(grid.codes))
    return valid


def bind_fixed_shock_params(
    *, registry: ShockRegistry, fixed_params: UserParams
) -> tuple[UserParams, frozenset[ParameterName]]:
    """Bind model-level fixed callable leaves without discarding shared broadcasts."""
    dependencies: dict[ShockGroupName, frozenset[ParameterName]] = {}
    for (_, _, name), binding in registry.bindings.items():
        dependencies[name] = dependencies.get(name, frozenset()) | (
            binding.callable_parameters
        )
    bound = dict(fixed_params)
    consumed: set[ParameterName] = set()
    for name, leaves in dependencies.items():
        selected = (leaves & fixed_params.keys()) - registry.groups.keys()
        if not selected:
            continue
        group_fixed = fixed_params.get(name, {})
        if not isinstance(group_fixed, Mapping):
            raise InvalidParamsError(
                f"Shock group {name!r} parameters must be a mapping."
            )
        if duplicate := selected & group_fixed.keys():
            raise InvalidNameError(
                f"Ambiguous fixed shock parameters for {name!r}: "
                f"{sorted(duplicate)!r} supplied at model and group levels."
            )
        bound[name] = {
            **group_fixed,
            **{parameter: fixed_params[parameter] for parameter in selected},
        }
        consumed.update(selected)
    return bound, frozenset(consumed)


def create_shock_registry(  # noqa: C901 - bind declarations and phase-specific law domains
    *,
    shocks: frozendict[ShockGroupName, ShockGroup],
    regimes: frozendict[RegimeName, Regime],
    legacy_regimes: frozendict[RegimeName, Regime],
    model_states: frozendict[StateName, StateEntry],
    laws: RegimeLaws = frozendict({}),
    clock_grids: frozendict[str, StageClock] = frozendict({}),
) -> ShockRegistry:
    """Validate explicit identity and bind merged, unpruned consumer dependencies.

    A law or helper that reads `period` reads it through `clock_grids`.
    """
    groups = frozendict(shocks)
    names = (
        frozenset(
            name
            for regime in regimes.values()
            for name in (
                *regime.states,
                *regime.actions,
                *regime.functions,
                *regime.constraints,
                *regime.decomposed_functions,
                *regime.decomposed_constraints,
            )
        )
        | frozenset(regimes)
        | {"edges", "age", "period", "CE", "V", "D", "Q", "policy"}
    )
    for name in groups:
        if (
            not name.isidentifier()
            or path_segment_name_errors(kind="Shock group", names=(name,))
            or name in {*regimes, "edges"}
        ):
            raise ShockDeclarationError(
                f"Shock group name {name!r} conflicts with model vocabulary."
            )
    innovations: dict[ShockName, BaseInnovation] = {}
    for group_name, group in groups.items():
        for name, law in group.shocks.items():
            if (
                name in innovations
                or name in names
                or name.endswith("_code")
                or path_segment_name_errors(kind="Shock", names=(name,))
            ):
                raise ShockDeclarationError(
                    f"Shock name {name!r} has conflicting declarations."
                )
            innovations[name] = BaseInnovation(
                group=group_name,
                shock=name,
                measure="uniform" if isinstance(law, Discrete | Uniform) else "normal",
            )
    legacy = _create_legacy_adapters(regimes=legacy_regimes, model_states=model_states)
    legacy_names = frozenset(
        name for record in legacy.values() for name in record.physical_names
    )
    all_actions = frozenset(
        name for regime in regimes.values() for name in regime.actions
    )
    bindings: dict[tuple[RegimeName, Phase, ShockGroupName], ShockBinding] = {}
    for regime_name, regime in regimes.items():
        unknown = set(regime.shocks) - groups.keys()
        if unknown:
            raise ShockDeclarationError(
                f"Regime {regime_name!r} references unknown shock groups "
                f"{sorted(unknown)!r}."
            )
        _fail_if_a_group_is_observed_in_part(
            regime_name=regime_name, regime=regime, groups=groups
        )
        continuous_codes = frozenset(
            f"{name}_code"
            for group_name in regime.shocks
            for name, law in groups[group_name].shocks.items()
            if not isinstance(law, Discrete)
        )
        law = laws.get(regime_name)
        ordinary = (law.transition, law.gated_edges) if law is not None else None
        for func in _iter_declared_callables((regime, ordinary)):
            if reads := set(inspect.signature(func).parameters) & continuous_codes:
                raise ShockDeclarationError(
                    f"{sorted(reads)!r} cannot read a continuous physical shock's "
                    "code: a physical draw has no quadrature-node position."
                )
        for phase in ("solve", "simulate"):
            functions = _phase_functions(regime=regime, phase=phase)
            for group_name in regime.shocks:
                group = groups[group_name]
                state_inputs = group.validate_dependencies(
                    states=frozenset(regime.states),
                    actions=all_actions,
                    functions=functions,
                    shock_names=frozenset(innovations) | legacy_names,
                    downstream_nodes=frozenset(
                        name for item in regimes.values() for name in item.constraints
                    ),
                )
                state_grids = frozendict(
                    {
                        name: value
                        for name, raw in regime.states.items()
                        if isinstance(
                            value := raw.simulate if isinstance(raw, Phased) else raw,
                            DiscreteGrid,
                        )
                    }
                )
                helpers = _law_helpers(
                    group=group, functions=functions, states=frozenset(regime.states)
                )
                params_template, param_roles, callable_parameters = (
                    _create_group_template(
                        group=group,
                        states=frozenset(regime.states),
                        functions=functions,
                    )
                )
                bindings[regime_name, phase, group_name] = ShockBinding(
                    group=_adapt_law_values(
                        group=group.bind_conditioning(state_grids=state_grids),
                        grids=frozendict({**state_grids, **clock_grids}),
                    ),
                    state_inputs=state_inputs,
                    state_domains=frozendict(
                        {name: regime.states[name] for name in state_inputs}
                    ),
                    categorical_domains=frozendict(
                        {
                            name: grid
                            for name, grid in state_grids.items()
                            if name in state_inputs or name in helpers
                        }
                    ),
                    functions=frozendict(
                        {
                            name: cast(
                                "LawCallable",
                                adapt_user_function(
                                    func=function,
                                    value_grids=frozendict(
                                        {**state_grids, **clock_grids}
                                    ),
                                    encode=encoding_grid(
                                        value_grids=state_grids, name=name
                                    )
                                    if name in regime.states and phase == "solve"
                                    else None,
                                ),
                            )
                            for name, function in helpers.items()
                        }
                    ),
                    params_template=params_template,
                    param_roles=param_roles,
                    callable_parameters=callable_parameters,
                )
            _fail_if_shock_reads_are_unlowered(
                declaration=(regime, laws.get(regime_name)),
                shock_names=frozenset(innovations)
                - frozenset(
                    name
                    for group_name in regime.shocks
                    for name in groups[group_name].shocks
                ),
            )
    return ShockRegistry(
        groups=groups,
        innovations=frozendict(innovations),
        bindings=frozendict(bindings),
        legacy=legacy,
    )


def _adapt_law_values(
    *, group: ShockGroup, grids: frozendict[str, DiscreteGrid | StageClock]
) -> ShockGroup:
    """Decode only user callable reads; conditioned lookups deliberately read codes."""
    laws = {}
    for name, law in group.shocks.items():
        changes = {
            item.name: adapt_user_function(func=value, value_grids=grids, encode=None)
            for item in fields(law)
            if item.name != "categories"
            and callable(value := getattr(law, item.name))
            and not isinstance(value, _ConditionedLookup)
        }
        laws[name] = replace(law, **changes)
    adapted = replace(group, shocks=laws)
    object.__setattr__(adapted, "_correlation_support", group._correlation_support)  # noqa: SLF001 - preserve admitted support
    return adapted


def _law_helpers(  # noqa: C901 - select helper closure while normalizing state-code aliases
    *,
    group: ShockGroup,
    functions: frozendict[FunctionName, LawCallable],
    states: frozenset[StateName],
) -> frozendict[FunctionName, LawCallable]:
    """Select the transitive callable closure without executing unrelated nodes."""
    selected: dict[FunctionName, LawCallable] = {}

    def visit(name: ReferenceName) -> None:
        if name in functions:
            if name not in selected:
                selected[name] = functions[name]
                for argument in _arguments(functions[name]):
                    visit(argument)
        elif name.endswith("_code") and name[:-5] in states:
            visit(name[:-5])

    for law in group.shocks.values():
        for item in fields(law):
            value = getattr(law, item.name)
            if isinstance(value, StateConditioned | _ConditionedLookup):
                visit(value.on)
            elif item.name != "categories" and callable(value):
                for argument in _arguments(value):
                    visit(argument)
    return frozendict(selected)


def _create_group_template(  # noqa: C901 - enumerate law slots and callable leaves
    *,
    group: ShockGroup,
    states: frozenset[StateName],
    functions: frozendict[FunctionName, LawCallable],
) -> tuple[
    frozendict[ParameterName, str],
    frozendict[ParameterName, NumericRole],
    frozenset[ParameterName],
]:
    """Return a group's slots, their numeric roles and its callable leaves.

    A law coefficient and the correlation matrix are floats. A callable's
    argument takes the role its annotation declares, merged over every callable
    reading it.
    """
    template: dict[ParameterName, str] = {}
    roles: dict[ParameterName, NumericRole] = {}
    callable_parameters: set[ParameterName] = set()

    def visit(*, name: ReferenceName, role: NumericRole) -> None:
        if name in functions:
            visit_arguments(functions[name])
        elif name.endswith("_code") and name[:-5] in states:
            visit(name=name[:-5], role=NumericRole.AS_GIVEN)
        elif (
            name not in states
            and name not in {"period", "age"}
            and not (name.endswith("_code") and name[:-5] in states)
        ):
            template[name] = "float"
            roles[name] = merge_roles(
                name=name, left=roles.get(name, NumericRole.AS_GIVEN), right=role
            )
            callable_parameters.add(name)

    def visit_arguments(function: LawCallable) -> None:
        argument_roles = callable_param_roles(function)
        for argument in _arguments(function):
            visit(
                name=argument, role=argument_roles.get(argument, NumericRole.AS_GIVEN)
            )

    for shock_name, law in group.shocks.items():
        for item in fields(law):
            if item.name == "categories":
                continue
            value = getattr(law, item.name)
            if value is None:
                template[f"{shock_name}__{item.name}"] = "float"
                roles[f"{shock_name}__{item.name}"] = NumericRole.FLOAT
            elif isinstance(value, StateConditioned | _ConditionedLookup):
                visit(name=value.on, role=NumericRole.AS_GIVEN)
            elif callable(value):
                visit_arguments(value)
    if group.correlation is None:
        template["corr"] = "array"
        roles["corr"] = NumericRole.FLOAT
    return (
        frozendict(template),
        frozendict(roles),
        frozenset(callable_parameters),
    )


def _phase_functions(
    *, regime: Regime, phase: Phase
) -> frozendict[FunctionName, LawCallable]:
    return frozendict(
        {
            name: cast("LawCallable", selected)
            for name, value in {
                **regime.decomposed_functions,
                **(
                    {
                        name: value
                        for name, value in regime.states.items()
                        if isinstance(value, Phased)
                    }
                    if phase == "solve"
                    else {}
                ),
            }.items()
            if callable(selected := _phase_value(value=value, phase=phase))
        }
    )


def _phase_value[T](*, value: T | Phased, phase: Phase) -> T:
    return (
        cast("T", value.solve if phase == "solve" else value.simulate)
        if isinstance(value, Phased)
        else value
    )


def _create_legacy_adapters(
    *,
    regimes: frozendict[RegimeName, Regime],
    model_states: frozendict[StateName, StateEntry],
) -> frozendict[tuple[RegimeName, Phase, StateName], LegacyIIDAdapter]:
    records: dict[tuple[RegimeName, Phase, StateName], LegacyIIDAdapter] = {}
    for regime_name, regime in regimes.items():
        for name, raw in {**model_states, **regime.states}.items():
            for phase in ("solve", "simulate"):
                value = _phase_value(value=raw, phase=phase)
                if isinstance(value, _IIDProcess | JointNormalIIDProcess):
                    records[regime_name, phase, name] = LegacyIIDAdapter(
                        declaration=value,
                        physical_names=value.states
                        if isinstance(value, JointNormalIIDProcess)
                        else (name,),
                        phase=phase,
                        regime=regime_name,
                        name=name,
                    )
    return frozendict(records)


def _fail_if_a_group_is_observed_in_part(
    *,
    regime_name: RegimeName,
    regime: Regime,
    groups: frozendict[ShockGroupName, ShockGroup],
) -> None:
    """Refuse a decision on the composition that observes part of a shock group."""
    observed = frozenset(
        () if regime.composition_action is None else regime.composition_action.observes
    )
    for group_name, group in groups.items():
        seen = observed & group.shocks.keys()
        if seen and seen != group.shocks.keys():
            raise ShockDeclarationError(
                f"The composition action of {regime_name!r} observes {sorted(seen)!r} "
                "of shock "
                f"group {group_name!r} but not {sorted(group.shocks.keys() - seen)!r}:"
                " a group is observed whole or not at all."
            )


def _fail_if_shock_reads_are_unlowered(
    *,
    declaration: tuple[Regime, RegimeLaw | None],
    shock_names: frozenset[ShockName],
) -> None:
    """Prevent an undeclared shock argument becoming a free ordinary parameter."""
    if not shock_names:
        return
    for value in declaration:
        ordinary = (
            (value.transition, value.gated_edges)
            if isinstance(value, RegimeLaw)
            else value
        )
        for func in _iter_declared_callables(ordinary):
            reads = set(inspect.signature(func).parameters) & (
                shock_names | {f"{name}_code" for name in shock_names}
            )
            if reads:
                raise UnsupportedOperationError(
                    f"Current-IID inputs {sorted(reads)!r} require "
                    "integrated shock lowering."
                )


def _iter_declared_callables(  # noqa: C901 - one branch per declaration container
    value: object,  # noqa: PAN001 - walk heterogeneous user declaration fields without evaluating them
) -> Iterator[UserFunction]:
    if callable(value) and not isinstance(value, type):
        yield cast("UserFunction", value)
    if isinstance(value, Mapping):
        for item in value.values():
            yield from _iter_declared_callables(item)
    elif isinstance(value, Phased):
        yield from _iter_declared_callables((value.solve, value.simulate))
    elif isinstance(value, ByAge):
        yield from _iter_declared_callables(value.laws)
    elif isinstance(value, tuple | list):
        for item in value:
            yield from _iter_declared_callables(item)
    elif is_dataclass(value) and not isinstance(value, type):
        for item in fields(value):
            if item.init:
                yield from _iter_declared_callables(getattr(value, item.name))
