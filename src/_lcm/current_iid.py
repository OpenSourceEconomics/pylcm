"""Integrate current joint innovations around the canonical scalar decision.

Node rows are temporary numerical support. Only the decision's real-state value
and mandatory integrity summaries cross the native program boundary.
"""

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
from fractions import Fraction
from functools import partial
from itertools import product
from typing import Literal, NamedTuple, Self, cast

import jax
import jax.numpy as jnp
from dags import with_signature

from _lcm.dtypes import canonical_float_dtype
from _lcm.probability import is_represented_zero
from _lcm.processes.base import standard_normal
from _lcm.shock_overrides import (
    CurrentIIDOverride,
    apply_overrides,
    physical_recovery_status,
)
from _lcm.shock_registry import ShockBinding, ShockRegistry, law_input_validity
from _lcm.solution.feasibility import BoundedResult, reduce_bound_input_status
from _lcm.typing import (
    ArgmaxQOverAFunction,
    PRNGKeyND,
    PytreeValue,
    QAndFArg,
    QAndFKwargs,
)
from _lcm.utils.containers import in_message_order, unique_in_order
from _lcm.utils.error_messages import format_messages
from _lcm.zero_safe import factored_weighted_term
from lcm.exceptions import InvalidParamsError, ShockDeclarationError
from lcm.shocks import (
    BaseInnovations,
    Discrete,
    LawInput,
    LogNormal,
    NodeSet,
    Normal,
    NormalMixture,
    PhysicalValues,
    ShockGroupName,
    ShockName,
    ShockOverride,
    Uniform,
    _ordered_laws,
    _resolve_parameter,
)
from lcm.typing import (
    BoolND,
    FloatND,
    IntND,
    ParameterName,
    ReferenceName,
    ScalarBool,
    UserParams,
    UserParamsLeaf,
    UserParamsNode,
)

CURRENT_IID_ARGUMENT = "_lcm_current_iid"
CURRENT_IID_NODES_ARGUMENT = "_lcm_current_iid_nodes"
CURRENT_IID_ROWS_ARGUMENT = "_lcm_current_iid_rows"
CURRENT_IID_KEYS_ARGUMENT = "_lcm_current_iid_keys"
CURRENT_IID_OVERRIDES_ARGUMENT = "_lcm_current_iid_overrides"
CORRELATION_SUPPORT_ARGUMENT = "_lcm_corr_zero_pivots"

type CurrentIIDMaxOutput = tuple[FloatND, BoolND, ScalarBool]
# What a cell reducer returns before the current law wraps it: each member's
# value with the dissolution flag, or the chosen action's index with the values.
type CellMaxOutput = tuple[FloatND, BoolND] | BoundedResult[tuple[FloatND, BoolND]]
# Refined continuous actions, where the regime declares them, follow the values.
type CellArgmaxOutput = (
    tuple[IntND, FloatND, *tuple[FloatND, ...]]
    | BoundedResult[tuple[IntND, FloatND, *tuple[FloatND, ...]]]
)
type CurrentIIDDrawOutput = tuple[
    IntND,
    FloatND,
    *tuple[FloatND, ...],
    frozendict[ShockName, FloatND | IntND],
    ScalarBool,
]
type NodeOperands = frozendict[
    ShockGroupName, frozendict[str, FloatND | frozendict[ShockName, IntND]]
]
type GroupOperands[V] = frozendict[ShockGroupName, frozendict[ReferenceName, V]]
type AdmittedGroupParams = GroupOperands[LawInput | BoolND]


def law_parameters(
    *, params: frozendict[ReferenceName, LawInput | BoolND]
) -> frozendict[ReferenceName, LawInput]:
    """Separate the engine's admitted support marker from scientific operands."""
    return frozendict(
        {
            name: value
            for name, value in params.items()
            if name != CORRELATION_SUPPORT_ARGUMENT
        }
    )


def source_law_params(
    *, binding: ShockBinding, supplied: frozendict[ReferenceName, LawInput | BoolND]
) -> frozendict[ReferenceName, LawInput | BoolND]:
    """Retain the producing phase's law slots from shared group parameters."""
    return frozendict(
        {
            name: value
            for name, value in supplied.items()
            if name in binding.params_template or name == CORRELATION_SUPPORT_ARGUMENT
        }
    )


class CurrentIIDDrawFrame(NamedTuple):
    """One produced realization and its explicit independent-base custody.

    The plan owns the producing bindings. Source parameters and resolved source
    inputs remain dynamic fields beside the physical values and both base maps.
    Supplied values carry no policy-observedness claim.
    """

    physical: frozendict[ShockName, FloatND | IntND]
    addressed_bases: frozendict[ShockName, FloatND]
    held_bases: frozendict[ShockName, FloatND]
    source_params: AdmittedGroupParams  # noqa: IMM002 - operands of one evaluation, dropped with the frame
    source_inputs: GroupOperands[LawInput]  # noqa: IMM002 - operands of one evaluation, dropped with the frame
    recovery_error: frozendict[ShockName, FloatND]
    valid: BoolND
    information_available: frozendict[ShockName, BoolND] = frozendict({})
    """Active producing observation context, separate from I/J and informativeness.

    Empty means an ordinary produced frame. False entries accompany shape-only
    inactive observer payloads and cannot reveal an independent innovation.
    """


@dataclass(frozen=True, kw_only=True)
class CurrentIIDDrawPlan:
    """Bind one fresh physical realization to one native agent decision."""

    group_order: tuple[ShockGroupName, ...]
    """Current groups in the order declared by the regime."""

    bindings: frozendict[ShockGroupName, ShockBinding]
    """Phase-specific law/helper bindings, preserving complete joint groups."""

    def __post_init__(self) -> None:
        if (
            len(self.group_order) != len(self.bindings)
            or set(self.group_order) != self.bindings.keys()
        ):
            raise ValueError("The draw order must name each bound group exactly once.")

    @property
    def physical_names(self) -> tuple[ShockName, ...]:
        """Return named physical outputs in the declared joint column order."""
        return tuple(
            name
            for group in self.group_order
            for name in self.bindings[group].group.order
        )

    @property
    def state_input_order(self) -> tuple[ReferenceName, ...]:
        """Order operands by group and first dependency, including carried states."""
        return unique_in_order(
            tuple(
                name
                for group in self.group_order
                for name in self.bindings[group].state_input_order
            )
        )

    @property
    def state_inputs(self) -> frozenset[ReferenceName]:
        """Return actual current-state operands, including carried-only states."""
        return frozenset(self.state_input_order)

    def realise(
        self,
        *,
        keys: frozendict[ShockName, PRNGKeyND],
        group_params: AdmittedGroupParams,
        arguments: frozendict[ReferenceName, PytreeValue],
        overrides: frozendict[ShockName, ShockOverride] = frozendict({}),
        override_active: frozendict[ShockName, BoolND] = frozendict({}),
        held_bases: frozendict[ShockName, FloatND] = frozendict({}),
    ) -> CurrentIIDDrawFrame:
        """Produce one scalar cell, retaining its producing context and named bases.

        Caller routing selects original-row keys and override cells before this
        producer. Invalid law/support status must be checked before any decision.
        """
        unknown = overrides.keys() - set(self.physical_names)
        if unknown:
            raise ShockDeclarationError(f"Unknown shock overrides {sorted(unknown)}.")
        physical: dict[ShockName, FloatND | IntND] = {}
        addressed_bases: dict[ShockName, FloatND] = {}
        resolved_bases: dict[ShockName, FloatND] = {}
        source_params = {}
        source_inputs = {}
        recovery_error = {}
        valid = jnp.asarray(a=True, dtype=jnp.bool_)
        for name in self.group_order:
            binding = self.bindings[name]
            supplied = group_params.get(name, frozendict({}))
            params = law_parameters(params=supplied)
            addressed = {
                shock: _draw_base_value(
                    key=keys[shock], uniform=isinstance(law, Uniform | Discrete)
                )
                for shock, law in _ordered_laws(group=binding.group)
            }
            baseline = {
                shock: held_bases.get(shock, value)
                for shock, value in addressed.items()
            }
            inputs = _law_inputs(
                binding=binding,
                arguments=frozendict(
                    {
                        name: arguments[name]
                        for name in (*binding.state_inputs, "period", "age")
                    }
                ),
                params=params,
            )
            support = cast("BoolND | None", supplied.get(CORRELATION_SUPPORT_ARGUMENT))
            active = {
                shock: enabled
                for shock, enabled in override_active.items()
                if shock in binding.group.shocks
            }
            fallback_physical = {}
            if active:
                ordinary, _ = binding.group._realise(  # noqa: SLF001
                    base_nodes=jnp.stack(
                        tuple(baseline[shock] for shock in binding.group.order)
                    )[None],
                    nodes=None,
                    params=params,
                    inputs=inputs,
                    scalar_cell_group=name,
                    admitted_correlation_support=support,
                )
                fallback_physical = {
                    shock: value[0] for shock, value in ordinary.values.items()
                }
            override = apply_overrides(
                group=binding.group,
                addressed=frozendict(baseline),
                overrides=frozendict(
                    {
                        key: value
                        for key, value in overrides.items()
                        if key in binding.group.shocks
                    }
                ),
                params=params,
                inputs=inputs,
                admitted_correlation_support=support,
                active=frozendict(active),
                fallback_physical=frozendict(fallback_physical),
            )
            addressed_bases.update(addressed)
            resolved_bases.update(override.bases)
            source_params[name] = source_law_params(binding=binding, supplied=supplied)
            source_inputs[name] = inputs
            base = jnp.stack(
                tuple(override.bases[shock] for shock in binding.group.order)
            )[None]
            realised, _ = binding.group._realise(  # noqa: SLF001 - shared internal law kernel
                base_nodes=base,
                nodes=None,
                params=params,
                scalar_cell_group=name,
                inputs=inputs,
                admitted_correlation_support=cast(
                    "BoolND | None", supplied.get(CORRELATION_SUPPORT_ARGUMENT)
                ),
            )
            physical.update({key: value[0] for key, value in realised.values.items()})
            for shock, supplied_value in override.physical.items():
                produced = physical[shock]
                if produced.dtype != supplied_value.dtype:
                    raise ShockDeclarationError(
                        "Physical values must use their producing law's dtype."
                    )
                enabled = jnp.asarray(active.get(shock, True))
                supplied_physical = jnp.where(enabled, supplied_value, produced)
                recovered_valid, error = physical_recovery_status(
                    produced=produced,
                    supplied=supplied_physical,
                    requires_witness=override.requires_witness,
                )
                valid &= recovered_valid
                recovery_error[shock] = error
                physical[shock] = supplied_physical
            valid &= (
                override.valid
                & realised.valid
                & law_input_validity(binding=binding, inputs=inputs)
            )
        return CurrentIIDDrawFrame(
            physical=frozendict(physical),
            addressed_bases=frozendict(addressed_bases),
            held_bases=frozendict(resolved_bases),
            source_params=frozendict(source_params),
            source_inputs=frozendict(source_inputs),
            recovery_error=frozendict(recovery_error),
            valid=valid,
        )

    def wrap(
        self, function: Callable[..., CellArgmaxOutput]
    ) -> ArgmaxQOverAFunction[CurrentIIDDrawOutput]:
        """Realize before the canonical action reducer, retaining replay inputs."""
        names = inspect.signature(function).parameters
        return cast(
            "ArgmaxQOverAFunction[CurrentIIDDrawOutput]",
            with_signature(
                _CurrentIIDDraw(function=function, plan=self),
                args=list(
                    unique_in_order(
                        (
                            *(
                                name
                                for name in names
                                if name not in self.physical_names
                            ),
                            *(
                                state
                                for group in self.group_order
                                for state in self.bindings[group].state_input_order
                            ),
                            "period",
                            "age",
                            CURRENT_IID_ARGUMENT,
                            CURRENT_IID_KEYS_ARGUMENT,
                            CURRENT_IID_OVERRIDES_ARGUMENT,
                        )
                    )
                ),
                enforce=False,
            ),
        )


@dataclass(frozen=True, kw_only=True)
class _CurrentIIDDraw:
    """Apply the physical law once and return it beside the selected decision."""

    function: Callable[..., CellArgmaxOutput]
    plan: CurrentIIDDrawPlan

    # The three engine operands are named after `CURRENT_IID_ARGUMENT`,
    # `CURRENT_IID_KEYS_ARGUMENT` and `CURRENT_IID_OVERRIDES_ARGUMENT`.
    def __call__(
        self,
        *,
        _lcm_current_iid: AdmittedGroupParams,
        _lcm_current_iid_keys: frozendict[ShockName, PRNGKeyND],
        _lcm_current_iid_overrides: frozendict[
            ShockName, CurrentIIDOverride
        ] = frozendict(),
        **arguments: PytreeValue,
    ) -> CurrentIIDDrawOutput | BoundedResult[CurrentIIDDrawOutput]:
        overrides = _lcm_current_iid_overrides
        frame = self.plan.realise(
            keys=_lcm_current_iid_keys,
            group_params=_lcm_current_iid,
            arguments=frozendict(arguments),
            overrides=frozendict(
                {
                    name: BaseInnovations(values=cast("FloatND", item.values))
                    if item.kind == "base"
                    else PhysicalValues(values=cast("FloatND | IntND", item.values))
                    for name, item in overrides.items()
                }
            ),
            override_active=frozendict(
                {name: cast("BoolND", item.active) for name, item in overrides.items()}
            ),
        )
        physical, valid = frame.physical, frame.valid
        available = {**arguments, **physical}
        evaluated = self.function(
            **{
                name: available[name]
                for name in inspect.signature(self.function).parameters
            }
        )
        if not isinstance(evaluated, BoundedResult):
            return _replay_output(decision=evaluated, physical=physical, valid=valid)
        return BoundedResult(
            output=_replay_output(
                decision=evaluated.output, physical=physical, valid=valid
            ),
            bound_status=evaluated.bound_status,
        )


def _node_codes(
    codes: FloatND | frozendict[ShockName, IntND],
) -> frozendict[ShockName, IntND]:
    """Return the `"codes"` entry of a group's node operands."""
    if not isinstance(codes, frozendict):
        msg = f"Current-IID node codes are not a frozendict: {codes!r}."
        raise TypeError(msg)
    return codes


def _replay_output(
    *,
    decision: tuple[IntND, FloatND, *tuple[FloatND, ...]],
    physical: frozendict[ShockName, FloatND | IntND],
    valid: ScalarBool,
) -> CurrentIIDDrawOutput:
    return *decision, physical, ~valid


def _draw_base_value(*, key: PRNGKeyND, uniform: bool) -> FloatND:
    """Preserve S1's scalar-dispatch marker under the outer agent vmap."""
    draw = (
        partial(jax.random.uniform, dtype=canonical_float_dtype())
        if uniform
        else standard_normal
    )
    if key.shape == (1,):
        return jax.custom_batching.sequential_vmap(draw)(key[0])
    return draw(key)


def resolve_group_params(
    *,
    registry: ShockRegistry,
    params: UserParams,
    fixed_params: UserParams = frozendict({}),
) -> frozendict[ShockGroupName, frozendict[ParameterName, UserParamsLeaf]]:
    """Resolve only explicitly named group slots, without regime broadcasting."""
    templates = registry.params_template
    unknown = (set(params) | set(fixed_params)) - templates.keys()
    if unknown:
        raise InvalidParamsError(
            f"Unknown shock group parameter roots: {sorted(unknown)!r}."
        )
    errors = tuple(
        error
        for name in in_message_order(templates)
        if (
            error := _group_params_error(
                name=name,
                slots=templates[name],
                supplied=params.get(name, {}),
                fixed=fixed_params.get(name, {}),
            )
        )
    )
    if errors:
        raise InvalidParamsError(format_messages(errors))
    return frozendict(
        {
            name: frozendict(
                cast(
                    "dict[ParameterName, UserParamsLeaf]",
                    {**fixed_params.get(name, {}), **params.get(name, {})},
                )
            )
            for name in templates
        }
    )


def _group_params_error(
    *,
    name: ShockGroupName,
    slots: frozendict[ParameterName, str],
    supplied: UserParamsNode,
    fixed: UserParamsNode,
) -> str | None:
    """Return the first refusal for one group's supplied and fixed slots, if any."""
    if not isinstance(supplied, Mapping) or not isinstance(fixed, Mapping):
        return f"Shock group {name!r} parameters must be a mapping."
    if supplied.keys() & fixed.keys():
        return (
            f"Shock group {name!r} cannot override fixed law slots "
            f"{sorted(supplied.keys() & fixed.keys())!r}."
        )
    merged = {**fixed, **supplied}
    missing = slots.keys() - merged.keys()
    unknown_slots = merged.keys() - slots.keys()
    if missing or unknown_slots:
        return (
            f"Shock group {name!r}: missing {sorted(missing)!r}; "
            f"unknown {sorted(unknown_slots)!r}."
        )
    if any(isinstance(value, Mapping) for value in merged.values()):
        return f"Shock group {name!r} expects direct parameter leaves."
    return None


@dataclass(frozen=True, kw_only=True)
class CurrentIIDPlan:
    """Own exact-age joint support and current-phase law bindings."""

    bindings: tuple[tuple[ShockGroupName, ShockBinding, NodeSet], ...]
    """Ordered independent groups, each preserving its joint rows."""
    indices: IntND
    """Cartesian row indices across groups, never across group columns."""

    @classmethod
    def create(
        cls,
        *,
        bindings: frozendict[ShockGroupName, ShockBinding],
        group_order: tuple[ShockGroupName, ...],
        age: Fraction | int,
        coordinate_kind: Literal["age", "period"],
    ) -> Self | None:
        """Resolve the declared rules at one exact computational age."""
        if not bindings:
            return None
        resolved = tuple(
            (
                name,
                bindings[name],
                bindings[name].group.resolve_nodes(
                    group_name=name,
                    age=age,
                    coordinate_kind=coordinate_kind,
                ),
            )
            for name in group_order
            if name in bindings
        )
        if len(resolved) != len(bindings) or len(set(group_order)) != len(group_order):
            raise ValueError(
                "The regime must name each bound shock group exactly once."
            )
        return cls(
            bindings=resolved,
            indices=(
                jnp.asarray(
                    tuple(
                        product(
                            *(range(nodes.weights.size) for _, _, nodes in resolved)
                        )
                    ),
                    dtype=jnp.int32,
                )
            ),
        )

    @property
    def node_operands(
        self,
    ) -> frozendict[
        ShockGroupName, frozendict[str, FloatND | frozendict[ShockName, IntND]]
    ]:
        """Expose every fixed bank as a native operand for ownership and admission."""
        return frozendict(
            {
                name: frozendict(
                    {
                        "base": nodes.base_nodes,
                        "weights": nodes.weights,
                        "codes": nodes.discrete_codes,
                    }
                )
                for name, _, nodes in self.bindings
            }
        )

    @property
    def physical_names(self) -> frozenset[ShockName]:
        """Return inputs bound by the physical law rather than by parameters."""
        return frozenset(
            name for _, binding, _ in self.bindings for name in binding.group.order
        )

    @property
    def state_inputs(self) -> frozenset[ReferenceName]:
        """Return law dependencies retained independently of the objective DAG."""
        return frozenset(
            name for _, binding, _ in self.bindings for name in binding.state_inputs
        )

    def wrap(
        self, function: Callable[..., CellMaxOutput]
    ) -> Callable[..., CurrentIIDMaxOutput | BoundedResult[CurrentIIDMaxOutput]]:
        """Bind the current law inside the native scalar-cell decision program."""
        names = tuple(inspect.signature(function).parameters)
        return with_signature(
            _CurrentIIDExpectation(function=function, plan=self),
            args=list(
                unique_in_order(
                    (
                        *(name for name in names if name not in self.physical_names),
                        *(
                            state
                            for _, binding, _ in self.bindings
                            for state in binding.state_input_order
                        ),
                        "period",
                        "age",
                        CURRENT_IID_ARGUMENT,
                        CURRENT_IID_NODES_ARGUMENT,
                        CURRENT_IID_ROWS_ARGUMENT,
                    )
                )
            ),
            enforce=False,
        )

    def realise_nodes(
        self,
        *,
        arguments: QAndFKwargs,
        group_params: AdmittedGroupParams,
        node_operands: NodeOperands,
        indices: IntND,
    ) -> tuple[frozendict[ShockName, FloatND | IntND], FloatND, ScalarBool]:
        """Expose the same physical joint rows, factors and mandatory law status.

        Query consumers retain node-level action identities. Ordinary integration
        consumes this same realization before reducing its selected values.
        """
        frame, factors = self.realise_information_nodes(
            arguments=arguments,
            group_params=group_params,
            node_operands=node_operands,
            indices=indices,
        )
        return frame.physical, factors, frame.valid

    def realise_information_nodes(
        self,
        *,
        arguments: QAndFKwargs,
        group_params: AdmittedGroupParams,
        node_operands: NodeOperands,
        indices: IntND,
        observation: CurrentIIDDrawFrame | None = None,
        observed: frozenset[ShockName] = frozenset(),
        source_bindings: frozendict[ShockGroupName, ShockBinding] = frozendict({}),
    ) -> tuple[CurrentIIDDrawFrame, FloatND]:
        """Project original hidden rows while fixing admitted physical information.

        Categorical observations fix a code, never the held uniform. Their exact
        enumeration axis is reduced through its first representative, without a
        division by event mass. Thus null solve categories keep their finite
        boundary values and the caller retains its own probability derivative.
        """
        physical: dict[ShockName, FloatND | IntND] = {}
        addressed = {}
        held = {}
        source_params = {}
        source_inputs = {}
        factors = []
        valid = jnp.asarray(a=True, dtype=jnp.bool_)
        for column, (name, binding, fixed_nodes) in enumerate(self.bindings):
            operands = node_operands[name]
            nodes = replace(
                fixed_nodes,
                base_nodes=cast("FloatND", operands["base"]),
                weights=cast("FloatND", operands["weights"]),
                discrete_codes=_node_codes(operands["codes"]),
            )
            supplied = group_params[name]
            params = law_parameters(params=supplied)
            inputs = _law_inputs(binding=binding, arguments=arguments, params=params)
            base = nodes.base_nodes
            observed_codes = {}
            representatives = {}
            selected = observed & binding.group.shocks.keys()
            if observation is not None and selected:
                source = source_bindings.get(name, binding)
                available = jnp.any(
                    jnp.stack(
                        tuple(
                            observation.information_available.get(
                                shock, jnp.asarray(a=True)
                            )
                            for shock in binding.group.order
                            if shock in selected
                        )
                    )
                )
                informative = jax.lax.cond(
                    available,
                    lambda source=source, name=name: law_informativeness(
                        binding=source,
                        params=law_parameters(params=observation.source_params[name]),
                        inputs=observation.source_inputs[name],
                    ),
                    lambda source=source: frozendict(
                        {shock: jnp.asarray(a=False) for shock in source.group.shocks}
                    ),
                )
                mask = jnp.stack(
                    tuple(
                        informative[shock]
                        & (shock in selected)
                        & observation.information_available.get(
                            shock, jnp.asarray(a=True)
                        )
                        for shock in binding.group.order
                    )
                )
                identity = binding.group._has_identity_correlation(params=params)  # noqa: SLF001 - shared exact current-binding proof
                valid &= identity | jnp.all(mask) | ~jnp.any(mask)
                valid &= observation.valid
                for axis, (shock, law) in enumerate(_ordered_laws(group=binding.group)):
                    if shock not in selected:
                        continue
                    active = observation.information_available.get(
                        shock, jnp.asarray(a=True)
                    )
                    if isinstance(law, Discrete):
                        observed_codes[shock] = jnp.where(
                            active,
                            observation.physical[shock],
                            nodes.discrete_codes[shock],
                        )
                        representatives[shock] = (
                            active,
                            nodes.discrete_codes[shock] == 0,
                        )
                    else:
                        base = base.at[:, axis].set(
                            jnp.where(
                                informative[shock] & active,
                                observation.held_bases[shock],
                                base[:, axis],
                            )
                        )
                nodes = replace(
                    nodes,
                    base_nodes=base,
                    discrete_codes=frozendict(
                        {**nodes.discrete_codes, **observed_codes}
                    ),
                )
            realised, group_factors = binding.group._realise(  # noqa: SLF001 - shared internal law kernel
                base_nodes=nodes.base_nodes,
                nodes=nodes,
                params=params,
                inputs=inputs,
                scalar_cell_group=name,
                admitted_correlation_support=cast(
                    "BoolND | None", supplied.get(CORRELATION_SUPPORT_ARGUMENT)
                ),
            )
            row = indices[:, column]
            physical.update({key: value[row] for key, value in realised.values.items()})
            categorical_axis = 1
            group_factors = list(group_factors)
            for shock, law in _ordered_laws(group=binding.group):
                if isinstance(law, Discrete):
                    if shock in representatives:
                        active, representative = representatives[shock]
                        group_factors[categorical_axis] = jnp.where(
                            active,
                            representative.astype(nodes.weights.dtype),
                            group_factors[categorical_axis],
                        )
                    categorical_axis += 1
            for axis, shock in enumerate(binding.group.order):
                addressed[shock] = cast("FloatND", node_operands[name]["base"])[
                    row, axis
                ]
                held[shock] = nodes.base_nodes[row, axis]
            source_params[name] = source_law_params(binding=binding, supplied=supplied)
            source_inputs[name] = inputs
            factors.extend(factor[row] for factor in group_factors)
            valid &= realised.valid & law_input_validity(binding=binding, inputs=inputs)
        return (
            CurrentIIDDrawFrame(
                physical=frozendict(physical),
                addressed_bases=frozendict(addressed),
                held_bases=frozendict(held),
                source_params=frozendict(source_params),
                source_inputs=frozendict(source_inputs),
                recovery_error=frozendict(
                    {name: jnp.zeros_like(value) for name, value in held.items()}
                ),
                valid=valid,
            ),
            jnp.stack(factors),
        )


@dataclass(frozen=True, kw_only=True)
class _CurrentIIDExpectation:
    """Select each node's action before reducing the current innovation."""

    function: Callable[..., CellMaxOutput]
    """Canonical scalar action reducer."""
    plan: CurrentIIDPlan
    """Immutable law and joint support."""

    def __call__(
        self, **kwargs: QAndFArg
    ) -> CurrentIIDMaxOutput | BoundedResult[CurrentIIDMaxOutput]:
        group_params = cast(
            "AdmittedGroupParams",
            kwargs[CURRENT_IID_ARGUMENT],
        )
        node_operands = cast(
            "NodeOperands",
            kwargs[CURRENT_IID_NODES_ARGUMENT],
        )
        arguments = frozendict(
            {
                name: value
                for name, value in kwargs.items()
                if name
                not in {
                    CURRENT_IID_ARGUMENT,
                    CURRENT_IID_NODES_ARGUMENT,
                    CURRENT_IID_ROWS_ARGUMENT,
                }
            }
        )
        indices = cast("IntND", kwargs[CURRENT_IID_ROWS_ARGUMENT])
        physical, factor_array, valid = self.plan.realise_nodes(
            arguments=arguments,
            group_params=group_params,
            node_operands=node_operands,
            indices=indices,
        )
        evaluated = jax.vmap(
            partial(_evaluate_node, function=self.function, arguments=arguments)
        )(physical)
        if not isinstance(evaluated, BoundedResult):
            return _integrate_nodes(
                evaluated=evaluated, factor_array=factor_array, valid=valid
            )
        # A post-decision floor reads the realized draw, so every node is an
        # actual lane of its integrity record, as on the node-state route.
        return BoundedResult(
            output=_integrate_nodes(
                evaluated=evaluated.output, factor_array=factor_array, valid=valid
            ),
            bound_status=reduce_bound_input_status(
                statuses=evaluated.bound_status,
                active=jnp.ones(factor_array.shape[1], dtype=jnp.bool_),
            ),
        )


def _integrate_nodes(
    *, evaluated: tuple[FloatND, BoolND], factor_array: FloatND, valid: ScalarBool
) -> CurrentIIDMaxOutput:
    """Integrate the per-node values over the node axis.

    In a regime with several members, the values carry a trailing member axis.
    Each node's factors broadcast against it, and the integral keeps it.
    """
    values, empty = evaluated
    support = jnp.all(~is_represented_zero(factor_array), axis=0)
    factors = factor_array.reshape(factor_array.shape + (1,) * (values.ndim - 1))
    terms = factored_weighted_term(factors=factors, values=values)
    return jnp.sum(terms, axis=0), jnp.any(support & empty), ~valid


# keyword-only-exempt: library-callback=jax.vmap
def _evaluate_node(
    physical: frozendict[ShockName, FloatND | IntND],
    *,
    function: Callable[..., CellMaxOutput],
    arguments: QAndFKwargs,
) -> CellMaxOutput:
    inputs = {**arguments, **physical}
    return function(
        **{name: inputs[name] for name in inspect.signature(function).parameters}
    )


def _law_inputs(
    *,
    binding: ShockBinding,
    arguments: QAndFKwargs,
    params: frozendict[ReferenceName, LawInput],
) -> frozendict[ReferenceName, LawInput]:
    """Evaluate the admitted current-state helper DAG in its group namespace."""
    inputs = {name: cast("LawInput", arguments[name]) for name in binding.state_inputs}
    inputs.update(
        {
            name: cast("LawInput", arguments[name])
            for name in ("age", "period")
            if name in arguments
        }
    )
    for name in binding.helper_order:
        function = binding.functions[name]
        arguments_needed = inspect.signature(function).parameters
        available = {**params, **inputs}
        if arguments_needed.keys() <= available.keys():
            inputs[name] = function(**{key: available[key] for key in arguments_needed})
    return frozendict(inputs)


def law_informativeness(
    *,
    binding: ShockBinding,
    params: frozendict[ReferenceName, LawInput],
    inputs: frozendict[ReferenceName, LawInput],
) -> frozendict[ShockName, BoolND]:
    """Distinguish mathematical physical signals from held random addresses.

    This is an exact structural decision in the active represented parameters,
    not an inverse of rounded physical bits. The producing forward law remains
    responsible for parameter/factor/numerical validity. A categorical observation
    names its category, never its held common-uniform coordinate.
    """
    informative = {}
    for name, law in binding.group.shocks.items():
        parameters = {
            item.name: _resolve_parameter(
                value=getattr(law, item.name),
                name=f"{name}__{item.name}",
                params=params,
                inputs=inputs,
            )
            for item in fields(law)
            if item.name != "categories"
        }
        if isinstance(law, Normal | LogNormal):
            informative[name] = parameters["sigma"] > 0
        elif isinstance(law, Uniform):
            informative[name] = parameters["stop"] > parameters["start"]
        elif isinstance(law, NormalMixture | Discrete):
            informative[name] = jnp.asarray(a=True)
        else:
            raise TypeError(f"Unrepresented physical information for {name!r}.")
    return frozendict(informative)
