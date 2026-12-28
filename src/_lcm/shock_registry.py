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
from _lcm.regime_building.collective import member_name
from _lcm.regime_building.value_adapter import (
    StageClock,
    adapt_user_function,
    encoding_grid,
)
from _lcm.regime_law import RegimeLaw, RegimeLaws
from _lcm.user_regime_validation import _RESERVED_NAMES
from _lcm.utils.containers import in_message_order
from _lcm.utils.error_messages import format_messages, path_segment_name_errors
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
    _dependency_order,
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
    UserParamsNode,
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
    state_input_order: tuple[StateName, ...]
    """Transitive inputs in order of first use."""

    helper_order: tuple[FunctionName, ...]
    """Dependencies precede consumers, breaking ties by law and argument position."""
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

    @property
    def state_inputs(self) -> frozenset[StateName]:
        """The current states read by this law."""
        return frozenset(self.state_input_order)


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
                name: DiscreteGrid(category_class=law.categories)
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
) -> tuple[frozendict[str, UserParamsNode], frozenset[ParameterName]]:
    """Bind model-level fixed callable leaves without discarding shared broadcasts."""
    dependencies: dict[ShockGroupName, frozenset[ParameterName]] = {}
    for (_, _, name), binding in registry.bindings.items():
        dependencies[name] = dependencies.get(name, frozenset()) | (
            binding.callable_parameters
        )
    selected_by_group = frozendict(
        {
            name: selected
            for name, leaves in dependencies.items()
            if (selected := (leaves & fixed_params.keys()) - registry.groups.keys())
        }
    )
    group_fixed = frozendict(
        {
            name: value
            for name in selected_by_group
            if isinstance(value := fixed_params.get(name, {}), Mapping)
        }
    )
    # A group whose parameters are not a mapping is refused before an ambiguous one.
    not_mappings = tuple(
        f"Shock group {name!r} parameters must be a mapping."
        for name in in_message_order(selected_by_group)
        if name not in group_fixed
    )
    if not_mappings:
        raise InvalidParamsError(format_messages(not_mappings))
    ambiguous = tuple(
        f"Ambiguous fixed shock parameters for {name!r}: "
        f"{sorted(duplicate)!r} supplied at model and group levels."
        for name in in_message_order(selected_by_group)
        if (duplicate := selected_by_group[name] & group_fixed[name].keys())
    )
    if ambiguous:
        raise InvalidNameError(format_messages(ambiguous))
    bound: dict[str, UserParamsNode] = {}
    consumed: set[ParameterName] = set()
    for name, selected in selected_by_group.items():
        bound[name] = frozendict(
            {
                **group_fixed[name],
                # The order in which `fixed_params` declares the parameters.
                **{
                    parameter: value
                    for parameter, value in fixed_params.items()
                    if parameter in selected
                },
            }
        )
        consumed.update(selected)
    return frozendict({**fixed_params, **bound}), frozenset(consumed)


def create_shock_registry(
    *,
    shocks: frozendict[ShockGroupName, ShockGroup],
    regimes: frozendict[RegimeName, Regime],
    legacy_regimes: frozendict[RegimeName, Regime],
    model_states: frozendict[StateName, StateEntry],
    laws: RegimeLaws = frozendict({}),
    clock_grids: frozendict[str, StageClock] = frozendict({}),
    has_stages: bool = False,
) -> ShockRegistry:
    """Validate explicit identity and bind merged, unpruned consumer dependencies.

    A law or helper that reads `period` reads it through `clock_grids`. A shock has a
    column of its own name in the simulated panel, so it cannot have the name of a
    column of pylcm; `stage` is one only in a model with stages, and `value_<member>`
    only in a model with a regime that has this member.
    """
    groups = frozendict(shocks)
    reserved = (
        _RESERVED_NAMES
        | ({"stage"} if has_stages else set())
        | {
            member_name(base="value", member=member)
            for regime in regimes.values()
            for member in regime.members
        }
    )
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
        | {"edges", "CE", "V", "D", "Q", "policy"}
    )
    declared_shocks = tuple(
        name
        for group_name in in_message_order(groups)
        for name in groups[group_name].order
    )
    errors = (
        tuple(
            f"Shock group name {name!r} conflicts with model vocabulary."
            for name in in_message_order(groups)
            if not name.isidentifier()
            or path_segment_name_errors(kind="Shock group", names=(name,))
            or name in {*regimes, "edges"}
        )
        + tuple(
            f"Shock name {name!r} has conflicting declarations."
            for name in in_message_order(frozenset(declared_shocks))
            if declared_shocks.count(name) > 1
            or name in names
            or name.endswith("_code")
            or path_segment_name_errors(kind="Shock", names=(name,))
        )
        + tuple(
            f"Shock {name!r}: the name is reserved, because pylcm uses it for a column "
            "or an axis of its own results. Rename the shock."
            for name in sorted(reserved & set(declared_shocks))
        )
        + tuple(
            error
            for regime_name in in_message_order(regimes)
            for error in _regime_shock_errors(
                regime_name=regime_name,
                regime=regimes[regime_name],
                groups=groups,
                law=laws.get(regime_name),
            )
        )
    )
    if errors:
        raise ShockDeclarationError(format_messages(errors))
    innovations: dict[ShockName, BaseInnovation] = {}
    for group_name, group in groups.items():
        for name, law in group.shocks.items():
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
        for phase in ("solve", "simulate"):
            functions = _phase_functions(regime=regime, phase=phase)
            for group_name in regime.shocks:
                group = groups[group_name]
                state_inputs, helpers = _dependency_order(
                    group=group,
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
                    state_input_order=state_inputs,
                    helper_order=helpers,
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
                                    func=functions[name],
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
                            for name in helpers
                        }
                    ),
                    params_template=params_template,
                    param_roles=param_roles,
                    callable_parameters=callable_parameters,
                )
            _fail_if_shock_reads_are_unlowered(
                regime_name=regime_name,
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
    return group._with_laws(shocks=frozendict(laws))  # noqa: SLF001 - the engine's copy keeps the prepared support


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
            template[name] = "float"  # noqa: IMM008 - collects what the recursive walk of this call finds
            roles[name] = merge_roles(  # noqa: IMM008 - collects what the recursive walk of this call finds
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


def _regime_shock_errors(
    *,
    regime_name: RegimeName,
    regime: Regime,
    groups: frozendict[ShockGroupName, ShockGroup],
    law: RegimeLaw | None,
) -> tuple[str, ...]:
    """Collect why one regime's shock groups and shock reads are refused."""
    unknown = frozenset(regime.shocks) - groups.keys()
    continuous_codes = frozenset(
        f"{name}_code"
        for group_name in regime.shocks
        if group_name in groups
        for name, shock_law in groups[group_name].shocks.items()
        if not isinstance(shock_law, Discrete)
    )
    ordinary = (law.transition, law.gated_edges) if law is not None else None
    code_reads = frozenset(
        tuple(sorted(set(inspect.signature(func).parameters) & continuous_codes))
        for _, func in iter_declared_callables(value=(regime, ordinary))
    ) - {()}
    return (
        (
            (
                (
                    f"Regime {regime_name!r} references unknown shock groups "
                    f"{sorted(unknown)!r}."
                ),
            )
            if unknown
            else ()
        )
        + _group_observed_in_part_errors(
            regime_name=regime_name, regime=regime, groups=groups
        )
        + tuple(
            f"{list(reads)!r} cannot read a continuous physical shock's "
            "code: a physical draw has no quadrature-node position."
            for reads in in_message_order(code_reads)
        )
    )


def _group_observed_in_part_errors(
    *,
    regime_name: RegimeName,
    regime: Regime,
    groups: frozendict[ShockGroupName, ShockGroup],
) -> tuple[str, ...]:
    """Refuse a decision on the composition that observes part of a shock group."""
    observed = frozenset(
        () if regime.composition_action is None else regime.composition_action.observes
    )
    return tuple(
        f"The composition action of {regime_name!r} observes {sorted(seen)!r} "
        "of shock "
        f"group {group_name!r} but not "
        f"{sorted(groups[group_name].shocks.keys() - seen)!r}:"
        " a group is observed whole or not at all."
        for group_name in in_message_order(groups)
        if (seen := observed & groups[group_name].shocks.keys())
        and seen != groups[group_name].shocks.keys()
    )


def _fail_if_shock_reads_are_unlowered(
    *,
    regime_name: RegimeName,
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
        for _, func in iter_declared_callables(value=ordinary):
            reads = set(inspect.signature(func).parameters) & (
                shock_names | {f"{name}_code" for name in shock_names}
            )
            if reads:
                raise UnsupportedOperationError(
                    f"A function of regime {regime_name!r} reads {sorted(reads)!r}, "
                    "which belongs to a shock that the regime does not draw. Add the "
                    f"group of this shock to `shocks` of regime {regime_name!r}, or "
                    "do not read it there."
                )


def iter_declared_callables(  # noqa: C901 - one branch per declaration container
    *,
    value: object,  # noqa: PAN001 - walk heterogeneous user declaration fields without evaluating them
    place: str = "",
) -> Iterator[tuple[str, UserFunction]]:
    """Yield each callable inside a declaration with the place that holds it.

    A place is `place` followed by the mapping keys and field names that lead to the
    callable, such as `koopmans_aggregator.simulate`. A callable of a class that pylcm
    does not define is one function: what it stores is its own data.
    """
    if callable(value) and not isinstance(value, type):
        yield place, cast("UserFunction", value)
        if type(value).__module__.partition(".")[0] not in {"lcm", "_lcm"}:
            return
    if isinstance(value, Mapping):
        for key in in_message_order(frozenset(value)):
            yield from iter_declared_callables(
                value=value[key], place=f"{place}[{key!r}]"
            )
    elif isinstance(value, ByAge):
        yield from iter_declared_callables(value=value.laws, place=place)
    elif isinstance(value, tuple | list):
        for index, item in enumerate(value):
            yield from iter_declared_callables(value=item, place=f"{place}[{index}]")
    elif is_dataclass(value) and not isinstance(value, type):
        for item in fields(value):
            if item.init:
                yield from iter_declared_callables(
                    value=getattr(value, item.name), place=f"{place}.{item.name}"
                )
