"""Finalize user regimes at model build.

`finalize_regimes` turns each user `Regime` into the complete form the model
runs: model-level `derived_categoricals` are merged in, the model-level
Koopmans aggregator and certainty equivalent are injected into non-terminal
regimes that declare none, and completeness is validated (a
`utility` entry — a per-member `utility_<s>` and at least one discrete
action for a collective regime — state-transition coverage, no state/action
overlap, distributed-grid rules). The result is a plain
`lcm.regime.Regime`, still in user vocabulary — coarse laws, `Phased`
containers, and per-target dicts survive untouched, so the params template
reads the user's coarseness off it.
"""

import inspect
from dataclasses import dataclass, replace
from typing import Annotated, Literal, cast, no_type_check

import jax.numpy as jnp
from beartype.vale import IsInstance
from dags import get_annotations
from dags.annotations import ensure_annotations_are_strings

from _lcm.argument_annotations import RoleAlias, agreed_annotation, argument_annotation
from _lcm.certainty_equivalent import CertaintyEquivalent
from _lcm.egm.nbegm import PieceSet
from _lcm.grids import Grid
from _lcm.processes.joint_normal_lowering import (
    coordinate_names,
    joint_normal_declarations,
)
from _lcm.regime_building.collective import member_name
from _lcm.regime_building.value_adapter import (
    AdaptableEntry,
    AdapterGrid,
    AdapterMemo,
    DeclaredDerivedCategoricals,
    ValueAdapter,
    adapt_collective_utility,
    adapt_entry,
    adapt_user_function,
    bind_reading_regimes,
    collect_adapter_grids,
    encoding_grid,
)
from _lcm.regime_law import RegimeLaws
from _lcm.typing import EconFunctionArg, FunctionName, RegimeName
from _lcm.user_regime_validation import (
    _validate_completeness,
    inherits_shipped_form,
)
from _lcm.utils.containers import in_message_order, unique_in_order
from _lcm.utils.error_messages import format_messages
from lcm._role_annotations import regime_roles
from lcm._solver_api.shared_cache import SharedCache
from lcm.case_piece import CaseBoundary
from lcm.collective import CollectiveUtility
from lcm.composition_actions import CompositionAction, Consent, MutualConsent
from lcm.condition import Condition
from lcm.consumption_savings_regime import (
    NetOfAdjustmentCost,
    _composition_rule_message,
    _EGMFamilyRegime,
)
from lcm.decoupled import KoopmansDeclaration
from lcm.exceptions import ModelInitializationError, RegimeInitializationError
from lcm.grids import DiscreteGrid
from lcm.koopmans_aggregation import LinearAggregator
from lcm.phased import Phased
from lcm.regime import Regime as UserRegime
from lcm.regime import generated_floor_names
from lcm.transition import _AgeSpecialized
from lcm.typing import (
    FloatND,
    IntND,
    ReferenceName,
    UserFunction,
    ValueND,
)
lazy from _lcm.egm.nbegm import collect_nbegm_metadata

# A user `Regime` after model-build finalization. Runtime-equivalent to
# `lcm.regime.Regime`; internal signatures use this alias to mark values
# produced by `finalize_regimes` (model-level slots merged, completeness
# validated).
type FinalizedUserRegime = UserRegime


# One slot of a `Regime` (`functions`, `states`, ...), as the regime holds it: a
# public `Mapping` field that the regime freezes on construction.
def no_utility() -> FloatND:
    """Return zero, the utility flow of a regime declared without one."""
    return jnp.zeros(())


def link_stages(*, utility: FloatND, CE: FloatND) -> FloatND:
    """Add a later stage's certainty equivalent: no time passes within a period."""
    return utility + CE


def links_stages(koopmans_aggregator: KoopmansDeclaration | None) -> bool:
    """Whether pylcm set this aggregator because edges land in their own period.

    This module defines both such aggregators, and an adapter keeps their module.
    """
    return getattr(koopmans_aggregator, "__module__", None) == __name__


def _linking(
    *,
    regime_name: RegimeName,
    crossing: frozenset[int],
    koopmans_aggregator: UserFunction,
) -> UserFunction:
    """The aggregator of a regime whose edges land in its period at some age.

    In the `crossing` periods its edges reach the next period instead, which only
    the linear aggregator can discount alongside the undiscounted ages.
    """
    if not crossing:
        return link_stages
    if not inherits_shipped_form(
        obj=koopmans_aggregator, form=LinearAggregator, methods=("__call__",)
    ):
        raise ModelInitializationError(
            f"The edges of '{regime_name}' land in its period at some ages and in "
            "the next period at others; the model's Koopmans aggregator must then "
            "be `LinearAggregator`; a subclass with its own `__call__` does not "
            "count."
        )
    periods = jnp.asarray(sorted(crossing), dtype=jnp.int32)

    def link_or_discount(
        *, utility: FloatND, CE: FloatND, discount_factor: FloatND, period: IntND
    ) -> FloatND:
        """Discount the certainty equivalent only where the edges cross."""
        return utility + jnp.where(jnp.isin(period, periods), discount_factor, 1.0) * CE

    return link_or_discount


def finalize_regimes(
    *,
    user_regimes: frozendict[RegimeName, UserRegime],
    laws: RegimeLaws,
    derived_categoricals: DeclaredDerivedCategoricals,
    koopmans_aggregator: UserFunction,
    certainty_equivalent: CertaintyEquivalent,
    value_grids_by_regime: frozendict[RegimeName, frozendict[str, AdapterGrid]]
    | None = None,
    adapters: AdapterMemo | None = None,
    linked: frozendict[RegimeName, frozenset[int]] = frozendict({}),
    without_utility: frozenset[RegimeName] = frozenset(),
    has_stages: bool = False,
    has_ages: bool = True,
) -> frozendict[RegimeName, FinalizedUserRegime]:
    """Finalize every user regime for the model build.

    Merges model-level `derived_categoricals` into each regime (a regime
    entry with identical categories is tolerated; conflicting categories
    raise), injects the model-level Koopmans aggregator and certainty
    equivalent into non-terminal regimes that declare none, and validates
    completeness.

    Args:
        user_regimes: Mapping of regime names to user-provided `Regime`
            instances.
        laws: Each regime's law, which says whether it is terminal.
        derived_categoricals: Model-level categorical grids to broadcast.
        koopmans_aggregator: Model-level Bellman aggregator, given to every
            non-terminal regime that declares none of its own.
        certainty_equivalent: Model-level continuation aggregation, given to
            every non-terminal regime that declares none of its own.
        value_grids_by_regime: Per regime, the grid each argument of its
            functions is read through, with processes bound to that regime.
            Collected from `user_regimes` when `None`.
        adapters: The adapters already built for this model.
        linked: The regimes whose edges land in their own period at some age,
            which they reach without discounting, each with the periods in which
            its edges cross into the next period instead. Each gets
            `link_stages` as its Koopmans aggregator, or a linear aggregator
            that discounts only in those periods.
        without_utility: The regimes declared without utility that may omit
            it. Each gets `no_utility` as its utility.
        has_stages: Whether the model declares stages.
        has_ages: Whether the model's clock is given by ages, not by periods.

    Returns:
        Immutable mapping of regime names to finalized regimes.

    Raises:
        ModelInitializationError: If a regime has a `derived_categoricals`
            entry conflicting with a model-level one; one error names every
            conflict. Raised before any regime is built.
        RegimeInitializationError: If regimes are incomplete (e.g. missing
            `utility` or state-transition coverage); one error names every
            incomplete regime, each block prefixed with the regime name, in name
            order. Then a regime type's own structure check, in name order.

    """
    _fail_if_a_joint_coordinate_is_a_discrete_state(user_regimes=user_regimes)
    _fail_if_continuation_slot_is_mixed(
        user_regimes=frozendict(
            {
                name: regime
                for name, regime in user_regimes.items()
                if name not in linked
            }
        ),
        laws=laws,
        slot="koopmans_aggregator",
    )
    _fail_if_continuation_slot_is_mixed(
        user_regimes=user_regimes, laws=laws, slot="certainty_equivalent"
    )
    # The published frame is one table over every regime, so the names its
    # collective regimes claim are reserved for all of them. The member
    # `"self"` publishes the ordinary `value` column, which reserves nothing.
    reserved_value_columns = frozenset(
        member_name(base="value", member=member)
        for regime in user_regimes.values()
        for member in regime.members
    ) - {"value"}
    if value_grids_by_regime is None:
        value_grids_by_regime = bind_reading_regimes(
            value_grids=collect_adapter_grids(
                regimes=user_regimes, derived_categoricals=derived_categoricals
            ),
            regimes=user_regimes,
        )
    conflicts = tuple(
        message
        for regime_name in in_message_order(user_regimes)
        for message in _derived_categorical_conflicts(
            regime_name=regime_name,
            user_regime=user_regimes[regime_name],
            derived_categoricals=derived_categoricals,
        )
    )
    if conflicts:
        raise ModelInitializationError(format_messages(conflicts))
    adapters = SharedCache() if adapters is None else adapters
    result: dict[RegimeName, FinalizedUserRegime] = {}
    incomplete: dict[RegimeName, tuple[str, ...]] = {}
    # Building a regime only reads the declarations and fills `adapters`, a memo
    # of a pure function, so building past an incomplete regime changes nothing:
    # the completeness of every regime is checked, then one error names them all.
    for regime_name, user_regime in user_regimes.items():
        # Every slot of a regime reads that regime's own states.
        value_grids = value_grids_by_regime[regime_name]
        merged = _merge_derived_categoricals(
            user_regime=user_regime,
            derived_categoricals=derived_categoricals,
        )
        # A finalized regime reused in another model holds the proxies this
        # function built; it starts again from the functions the user wrote.
        authored = {
            name: _authored(func)
            for name, func in user_regime.decomposed_functions.items()
        }
        if regime_name in without_utility:
            authored["utility"] = no_utility
        functions = _compose_case_piece_outputs(
            functions=frozendict(authored),
            # Case pieces run where the regime is solved.
            roles=regime_roles(regime=user_regime, phase="solve"),
        )
        functions |= _compose_margin_resources(
            regime_name=regime_name,
            user_regime=user_regime,
            functions=functions,
        )
        # Terminal regimes have no continuation, so they need neither an
        # aggregator (Q = U directly) nor a certainty equivalent. Their slots
        # are carried through untouched so that a declared one still reaches
        # the completeness check below rather than being silently discarded.
        if laws[regime_name].terminal:
            regime_koopmans_aggregator = user_regime.koopmans_aggregator
            regime_certainty_equivalent = user_regime.certainty_equivalent
        else:
            regime_koopmans_aggregator = (
                user_regime.koopmans_aggregator
                if user_regime.koopmans_aggregator is not None
                else _linking(
                    regime_name=regime_name,
                    crossing=linked[regime_name],
                    koopmans_aggregator=koopmans_aggregator,
                )
                if regime_name in linked
                else koopmans_aggregator
            )
            regime_certainty_equivalent = (
                user_regime.certainty_equivalent
                if user_regime.certainty_equivalent is not None
                else certainty_equivalent
            )
        # The engine composed these from `decomposed_functions`, so writing
        # them straight into `functions` would put the decomposition where the
        # declaration was. The write-back goes by provenance instead.
        bounded = user_regime.rebuild(
            constraints=_adapt_slot(
                slot=frozendict(user_regime.constraints),
                value_grids=value_grids,
                encoded=frozenset(),
                adapters=adapters,
            )
        )
        floor_names = generated_floor_names(bounded.constraints)
        engine_functions = _adapt_slot(
            slot=frozendict(
                {name: f for name, f in functions.items() if name not in floor_names}
            ),
            value_grids=value_grids,
            encoded=frozenset(merged),
            adapters=adapters,
        )
        declaring = _with_adapted_household(
            user_regime=bounded,
            engine_functions=engine_functions,
            value_grids=value_grids,
            adapters=adapters,
        )
        # A lower bound owns the function that publishes it, and every rebuilt
        # regime publishes its own, so read it off the regime written back below.
        engine_functions |= {
            name: declaring.decomposed_functions[name] for name in floor_names
        }
        finalized = declaring.with_engine_functions(
            engine_functions=engine_functions,
            # A carried state's imputation returns the state's value.
            states=_adapt_slot(
                slot=frozendict(declaring.states),
                value_grids=value_grids,
                encoded=frozenset(declaring.states),
                adapters=adapters,
            ),
            state_transitions=_adapt_slot(
                slot=frozendict(user_regime.state_transitions),
                value_grids=value_grids,
                encoded=frozenset(user_regime.state_transitions),
                adapters=adapters,
            ),
            joint_transitions=_adapt_slot(
                slot=frozendict(
                    {
                        target: frozendict(kernels)
                        for target, kernels in declaring.joint_transitions.items()
                    }
                ),
                value_grids=value_grids,
                encoded=frozenset(),
                adapters=adapters,
            ),
            derived_categoricals=merged,
            koopmans_aggregator=cast(
                "KoopmansDeclaration",
                adapt_entry(
                    entry=regime_koopmans_aggregator,
                    value_grids=value_grids,
                    encode=None,
                    adapters=adapters,
                ),
            ),
            certainty_equivalent=regime_certainty_equivalent,
            composition_action=_adapt_composition_action(
                declaration=user_regime.composition_action,
                source_grids=value_grids,
                plain_outputs=frozenset(engine_functions).difference(merged),
                grids_by_regime=value_grids_by_regime,
                adapters=adapters,
            ),
        )
        error_messages = _validate_completeness(
            regime=finalized,
            law=laws[regime_name],
            reserved_value_columns=reserved_value_columns,
            has_stages=has_stages,
            has_ages=has_ages,
        )
        if error_messages:
            incomplete[regime_name] = error_messages
        result[regime_name] = finalized
    if incomplete:
        raise RegimeInitializationError(
            "\n\n".join(
                f"In regime '{regime_name}': {format_messages(incomplete[regime_name])}"
                for regime_name in in_message_order(frozenset(incomplete))
            )
        )
    for regime_name in in_message_order(frozenset(result)):
        result[regime_name]._validate_finalized_structure(regime_name=regime_name)  # noqa: SLF001
    return frozendict(result)


def _adapt_composition_action(
    *,
    declaration: CompositionAction | None,
    source_grids: frozendict[str, AdapterGrid],
    plain_outputs: frozenset[str],
    grids_by_regime: frozendict[RegimeName, frozendict[str, AdapterGrid]],
    adapters: AdapterMemo,
) -> CompositionAction | None:
    """Decode source reads and encode only projected destination-state outputs."""
    if declaration is None:
        return None

    def adapted(function: UserFunction | None) -> UserFunction | None:
        if function is None:
            return None
        return adapt_user_function(
            func=cast("UserFunction", _authored(function)),
            value_grids=source_grids,
            encode=None,
            adapters=adapters,
        )

    def projection(
        *,
        value: frozendict[str, UserFunction] | Phased,
        destination: RegimeName,
    ) -> frozendict[str, UserFunction] | Phased:
        if isinstance(value, Phased):
            solve = projection(value=value.solve, destination=destination)
            return Phased(
                solve=solve,
                simulate=solve
                if value.solve is value.simulate
                else projection(value=value.simulate, destination=destination),
            )
        return frozendict(
            {
                name: adapt_user_function(
                    func=cast("UserFunction", _authored(function)),
                    value_grids=source_grids,
                    encode=encoding_grid(
                        value_grids=grids_by_regime[destination], name=name
                    ),
                    adapters=adapters,
                )
                for name, function in value.items()
            }
        )

    rule = declaration.rule
    if isinstance(rule, Consent):
        counterparty = rule.counterparty
        rule = replace(
            rule,
            counterparty=replace(
                counterparty,
                projection=projection(
                    value=counterparty.projection
                    if isinstance(counterparty.projection, Phased)
                    else frozendict(counterparty.projection),
                    destination=counterparty.regime,
                ),
            ),
        )
    if isinstance(rule, MutualConsent):
        rule = replace(
            rule,
            transfer=replace(
                rule.transfer,
                # A plain helper returns its result directly. A namesake
                # variable in a different regime cannot encode that result.
                default=adapt_user_function(
                    func=cast("UserFunction", _authored(rule.transfer.default)),
                    value_grids=frozendict(
                        {
                            name: grid
                            for name, grid in source_grids.items()
                            if name not in plain_outputs
                        }
                    ),
                    encode=None,
                    adapters=adapters,
                ),
            ),
        )
    return replace(
        declaration,
        rule=rule,
        available=adapted(declaration.available),
        destinations={
            role: replace(
                target,
                projection=projection(
                    value=target.projection
                    if isinstance(target.projection, Phased)
                    else frozendict(target.projection),
                    destination=target.regime,
                ),
                utility_adjustment=adapted(target.utility_adjustment),
            )
            for role, target in declaration.destinations.items()
        },
    )


def _with_adapted_household(
    *,
    user_regime: UserRegime,
    engine_functions: frozendict[FunctionName, UserFunction | Phased | None],
    value_grids: frozendict[str, AdapterGrid],
    adapters: AdapterMemo,
) -> UserRegime:
    """Return the regime whose collective utility declares the engine's bodies.

    A member's adapted utility is then one object in the declaration and in
    the engine's functions, and the Pareto weights read values.
    """
    declaration = user_regime.functions.get("utility")
    if not isinstance(declaration, CollectiveUtility):
        return user_regime
    adapted = adapt_collective_utility(
        declaration=declaration,
        engine_functions=engine_functions,
        value_grids=value_grids,
        adapters=adapters,
    )
    if adapted is declaration:
        return user_regime
    return user_regime.replace(functions={**user_regime.functions, "utility": adapted})


def _authored(
    func: UserFunction | Phased | None,
) -> UserFunction | Phased | None:
    """Return the function the user wrote beneath this module's own proxies.

    Finalization wraps a value-reading function in a `ValueAdapter` and a case
    function in an `_AnnotatedCaseFunction`; both are rebuilt from the user's
    function, so a regime finalized again is not wrapped twice.
    """
    if isinstance(func, Phased):
        solve, simulate = _authored(func.solve), _authored(func.simulate)
        # Keep the declared object: other checks compare phases by identity.
        if solve is func.solve and simulate is func.simulate:
            return func
        return Phased(solve=solve, simulate=simulate)
    while isinstance(func, ValueAdapter | _AnnotatedCaseFunction):
        func = func.func if isinstance(func, ValueAdapter) else func.function
    return func


def _adapt_slot[Entry: AdaptableEntry](
    *,
    slot: Annotated[frozendict[str, Entry], IsInstance[frozendict]],
    value_grids: frozendict[str, AdapterGrid],
    encoded: frozenset[str],
    adapters: AdapterMemo,
) -> frozendict[str, Entry]:
    """Adapt one regime slot; entries named in `encoded` return their grid's code.

    `adapt_entry` returns an entry of the kind it receives, so the slot keeps
    its entry type.
    """
    return frozendict(
        {
            name: cast(
                "Entry",
                adapt_entry(
                    entry=entry,
                    value_grids=value_grids,
                    encode=encoding_grid(value_grids=value_grids, name=name)
                    if name in encoded
                    else None,
                    adapters=adapters,
                ),
            )
            for name, entry in slot.items()
        }
    )


def _fail_if_a_joint_coordinate_is_a_discrete_state(
    *, user_regimes: frozendict[RegimeName, UserRegime]
) -> None:
    """Reject a discrete state spelled like another regime's joint coordinate.

    Initial conditions are one table over every regime, so a coordinate
    `<group>_normal_<d>` and an ordinary state of the same spelling share one
    column. The joint rows write standard-normal coordinates into it, which a
    discrete state's integer codes cannot hold.
    """
    owners = {
        name: (regime_name, group)
        for regime_name, regime in user_regimes.items()
        for group, process in joint_normal_declarations(
            frozendict(
                {
                    name: grid
                    for name, grid in regime.states.items()
                    if isinstance(grid, Grid)
                }
            )
        ).items()
        for name in coordinate_names(group=group, process=process)
    }
    error_messages = sorted(
        f"State '{name}' of regime '{regime_name}' is discrete, but regime "
        f"'{owners[name][0]}' names a coordinate of its joint normal process "
        f"'{owners[name][1]}' the same way, and both would share one "
        "initial-conditions column. Rename the state."
        for regime_name, regime in user_regimes.items()
        for name, entry in regime.states.items()
        if name in owners
        and isinstance(
            entry.simulate if isinstance(entry, Phased) else entry, DiscreteGrid
        )
    )
    if error_messages:
        raise RegimeInitializationError(format_messages(tuple(error_messages)))


def _compose_case_piece_outputs(
    *,
    functions: frozendict[FunctionName, UserFunction | Phased | None],
    roles: frozendict[ReferenceName, RoleAlias],
) -> frozendict[FunctionName, UserFunction | Phased | None]:
    """Add the split output each complete pair of case pieces declares.

    Returns `functions` with those outputs, and with the pieces' producers
    carrying their inferred annotations.
    """
    registry = collect_nbegm_metadata(functions=functions)
    # Each step reads the functions as updated by the steps before it.
    updated = dict(functions)
    producer_names = unique_in_order(
        tuple(
            name
            for piece_set in registry.piece_sets
            for name in (
                piece_set.predicate_name,
                piece_set.when_func,
                piece_set.otherwise_func,
            )
        )
    )
    for name in producer_names:
        function = updated[name]
        if callable(function) and not isinstance(function, _AgeSpecialized):
            annotated = _with_inferred_case_annotations(
                function=cast("UserFunction", function),
                functions=frozendict(updated),
                roles=roles,
            )
            if isinstance(function, CaseBoundary):
                object.__setattr__(annotated, "__lcm_case_boundary__", function)
            updated[name] = annotated
    for piece_set in registry.piece_sets:
        updated[piece_set.output] = _build_case_output(
            piece_set=piece_set, functions=frozendict(updated)
        )
    return frozendict(updated)


def _build_case_output(
    *,
    piece_set: PieceSet,
    functions: frozendict[FunctionName, UserFunction | Phased | None],
) -> UserFunction:
    """Build the split output one complete pair of case pieces declares."""
    producer_names = (
        piece_set.predicate_name,
        piece_set.when_func,
        piece_set.otherwise_func,
    )
    return cast(
        "UserFunction",
        _ComposedCaseOutput(
            output=piece_set.output,
            predicate_name=piece_set.predicate_name,
            when_func=piece_set.when_func,
            otherwise_func=piece_set.otherwise_func,
            argument_annotations=tuple(
                (name, _return_annotation(functions[name])) for name in producer_names
            ),
            return_annotation=_case_output_annotation(
                functions=functions,
                output=piece_set.output,
                branch_names=(piece_set.when_func, piece_set.otherwise_func),
            ),
        ),
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class _ComposedCaseOutput:
    """The split output `where(predicate, when, otherwise)` of a case-piece pair."""

    output: FunctionName
    """Name of the output, also the callable's published name."""
    predicate_name: FunctionName
    """Name of the case boundary deciding the side."""
    when_func: FunctionName
    """Name of the piece owning the predicate's `True` side."""
    otherwise_func: FunctionName
    """Name of the piece owning the predicate's `False` side."""
    argument_annotations: tuple[tuple[ReferenceName, str], ...]
    """Each producer with its annotation, in signature order."""
    return_annotation: str
    """Annotation of the output."""

    def __post_init__(self) -> None:
        _publish_signature(
            target=self,
            args=self.argument_annotations,
            return_annotation=self.return_annotation,
            name=self.output,
        )

    # The kernel is traced with whatever leaves its caller supplies -- tracers,
    # Python scalars, arrays of either integer width -- so its annotations
    # document the contract and are not enforced at call time.
    @no_type_check
    def __call__(self, **kwargs: FloatND) -> FloatND:
        return jnp.where(
            kwargs[self.predicate_name],
            kwargs[self.when_func],
            kwargs[self.otherwise_func],
        )


def _with_inferred_case_annotations(
    *,
    function: UserFunction,
    functions: frozendict[FunctionName, UserFunction | Phased | None],
    roles: frozendict[ReferenceName, RoleAlias],
) -> UserFunction:
    """Fill only missing DAG annotations on an internal case-function proxy."""
    annotations = ensure_annotations_are_strings(get_annotations(function))
    argument_annotations: list[tuple[ReferenceName, str]] = []
    for name in inspect.signature(function).parameters:
        # A name no function annotates keeps the proxy's own annotation, or its
        # lack of one: this fills in only what another function states.
        inferred = (
            argument_annotation(name=name, roles=roles, functions=functions)
            or "no_annotation_found"
        )
        declared = annotations.get(name)
        argument_annotations.append(
            (
                name,
                inferred
                if isinstance(function, Condition) and inferred != "no_annotation_found"
                else declared
                if declared not in {None, "no_annotation_found"}
                else inferred,
            )
        )

    return cast(
        "UserFunction",
        _AnnotatedCaseFunction(
            function=function,
            argument_annotations=tuple(argument_annotations),
            return_annotation=annotations.get("return", "no_annotation_found"),
        ),
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class _AnnotatedCaseFunction:
    """A case function republished with its missing DAG annotations filled in.

    Stands in for `function` everywhere: it carries the function's own
    attributes (a `__lcm_piece__` marker among them), its `__wrapped__` chain
    for `inspect.unwrap`, and the completed annotations in its signature.
    """

    function: UserFunction
    """The case function evaluated on each call."""
    argument_annotations: tuple[tuple[ReferenceName, str], ...]
    """Each argument with its annotation, in signature order."""
    return_annotation: str
    """Annotation of the return value."""

    def __post_init__(self) -> None:
        for attribute, value in getattr(self.function, "__dict__", {}).items():
            if attribute not in _PROTECTED_WRAPPER_ATTRIBUTES:
                object.__setattr__(self, attribute, value)
        for attribute in _COPIED_WRAPPER_ATTRIBUTES:
            if hasattr(self.function, attribute):
                object.__setattr__(self, attribute, getattr(self.function, attribute))
        object.__setattr__(self, "__wrapped__", self.function)
        _publish_signature(
            target=self,
            args=self.argument_annotations,
            return_annotation=self.return_annotation,
            name=getattr(self.function, "__name__", "annotated_case_function"),
        )

    @no_type_check
    def __call__(self, **kwargs: EconFunctionArg) -> ValueND:
        return self.function(**kwargs)


# The wrapped function's attributes an annotated case function takes over, and
# the ones it never inherits: its own fields and the introspection attributes it
# publishes itself.
_COPIED_WRAPPER_ATTRIBUTES: tuple[str, ...] = ("__module__", "__qualname__", "__doc__")
_PROTECTED_WRAPPER_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "function",
        "argument_annotations",
        "return_annotation",
        "__signature__",
        "__wrapped__",
        "__annotations__",
        "__annotate__",
        "__name__",
        "__dict__",
    }
)


def _case_output_annotation(
    *,
    functions: frozendict[FunctionName, UserFunction | Phased | None],
    output: str,
    branch_names: tuple[str, str],
) -> str:
    """Return the declared output annotation from a consumer or piece branch."""
    consumer_annotation = agreed_annotation(name=output, functions=functions)
    if consumer_annotation is not None:
        return consumer_annotation
    for name in branch_names:
        annotation = _return_annotation(functions[name])
        if annotation != "no_annotation_found":
            return annotation
    return "no_annotation_found"


def _compose_margin_resources(
    *,
    regime_name: RegimeName,
    user_regime: UserRegime,
    functions: frozendict[FunctionName, UserFunction | Phased | None],
) -> frozendict[FunctionName, UserFunction]:
    """Compose a ``NetOfAdjustmentCost`` resources declaration.

    Returns the composed resources function keyed by its name, or an empty mapping.

    The regime owns the three names explicitly.  pylcm performs the subtraction
    at the single model-finalization seam, before validation and DAG processing,
    so the coefficient on the cost is exactly ``-1`` by construction rather than
    inferred from probes.  Bare resources declarations are untouched.

    Raises:
        ModelInitializationError: If the regime defines the resources function
            itself, or the cost-free base or the declared cost is missing.

    """
    if not isinstance(user_regime, _EGMFamilyRegime):
        return frozendict()
    resources = user_regime.liquid.resources
    if not isinstance(resources, NetOfAdjustmentCost):
        return frozendict()

    resources_name = resources.output
    base_name = resources.before_cost
    cost_name = resources.cost

    if resources_name in functions:
        raise ModelInitializationError(
            _composition_rule_message(
                resources=resources,
                prefix=(
                    f"Regime {regime_name!r} defines the composed resources "
                    f"function {resources_name!r}. "
                ),
            )
        )
    if base_name not in functions:
        raise ModelInitializationError(
            _composition_rule_message(
                resources=resources,
                prefix=(
                    f"Regime {regime_name!r} is missing the cost-free resources "
                    f"function {base_name!r}. "
                ),
            )
        )
    if cost_name not in functions:
        raise ModelInitializationError(
            _composition_rule_message(
                resources=resources,
                prefix=(
                    f"Regime {regime_name!r} is missing the adjustment-cost "
                    f"function {cost_name!r}. "
                ),
            )
        )

    base_annotation = _return_annotation(functions[base_name])
    cost_annotation = _return_annotation(functions[cost_name])

    return frozendict(
        {
            resources_name: cast(
                "UserFunction",
                _ComposedResources(
                    resources_name=resources_name,
                    base_name=base_name,
                    cost_name=cost_name,
                    base_annotation=base_annotation,
                    cost_annotation=cost_annotation,
                ),
            )
        }
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class _ComposedResources:
    """The resources `<before_cost> - <cost>` of a `NetOfAdjustmentCost` regime."""

    resources_name: FunctionName
    """Name of the resources output, also the callable's published name."""
    base_name: FunctionName
    """Name of the cost-free base."""
    cost_name: FunctionName
    """Name of the adjustment cost."""
    base_annotation: str
    """Annotation of the base, also the output's annotation."""
    cost_annotation: str
    """Annotation of the cost."""

    def __post_init__(self) -> None:
        _publish_signature(
            target=self,
            args=(
                (self.base_name, self.base_annotation),
                (self.cost_name, self.cost_annotation),
            ),
            return_annotation=self.base_annotation,
            name=self.resources_name,
        )

    @no_type_check
    def __call__(self, **kwargs: FloatND) -> FloatND:
        return kwargs[self.base_name] - kwargs[self.cost_name]


def _return_annotation(func: UserFunction | Phased | None) -> str:
    """Return a function's stringified return annotation, defaulting to `FloatND`.

    The composed resources function copies its producers' annotations so the
    DAG's annotation-consistency check stays satisfied.

    An `AgeSpecializedFunction` carries no annotation of its own — the annotation
    belongs to the concrete functions `build(age)` returns, which this stage has no
    age to ask for. The default stands in, and the DAG's own annotation check still
    compares it against the resolved function once the age is known, so a genuine
    mismatch is caught there rather than passed through.
    """
    if not callable(func) or isinstance(func, _AgeSpecialized):
        return "FloatND"
    annotations = ensure_annotations_are_strings(get_annotations(func))
    return annotations.get("return", "FloatND")


def _merge_derived_categoricals(
    *,
    user_regime: UserRegime,
    derived_categoricals: DeclaredDerivedCategoricals,
) -> frozendict[FunctionName, DiscreteGrid]:
    """Merge model-level derived categoricals into one regime's mapping.

    Follows the exactly-one-level rule of the other model-level regime
    slots: a name is defined at model level or regime level, never both;
    `_derived_categorical_conflicts` has refused a name defined at both.
    """
    return frozendict({**user_regime.derived_categoricals, **derived_categoricals})


def _derived_categorical_conflicts(
    *,
    regime_name: RegimeName,
    user_regime: UserRegime,
    derived_categoricals: DeclaredDerivedCategoricals,
) -> tuple[str, ...]:
    """Name each derived categorical defined at model level and in the regime."""
    return tuple(
        f"Ambiguous specification for derived_categoricals['{var}'] "
        f"in regime '{regime_name}': defined at model level and "
        f"regime level. Remove one."
        for var in in_message_order(derived_categoricals)
        if var in user_regime.derived_categoricals
    )


def _fail_if_continuation_slot_is_mixed(
    *,
    user_regimes: frozendict[RegimeName, UserRegime],
    laws: RegimeLaws,
    slot: Literal["koopmans_aggregator", "certainty_equivalent"],
) -> None:
    """Reject a model that declares a continuation slot at both levels.

    `koopmans_aggregator` and `certainty_equivalent` are declared once for
    the model, or once in every regime that has a continuation — never some
    of each. A partial declaration reads as if the silent regimes had opted
    out of something they never saw, when in fact they are still taking the
    model-level value.
    """
    with_continuation = {name for name in user_regimes if not laws[name].terminal}
    declaring = {
        name
        for name in with_continuation
        if getattr(user_regimes[name], slot) is not None
    }
    silent = with_continuation - declaring
    if declaring and silent:
        msg = (
            f"Ambiguous specification for `{slot}`: declared in regime(s) "
            f"{sorted(declaring)} but not in {sorted(silent)}, which take the "
            f"model-level value. Declare it once on the `Model`, or in every "
            f"regime that has a continuation."
        )
        raise ModelInitializationError(msg)


def _publish_signature(
    *,
    target: _ComposedCaseOutput | _AnnotatedCaseFunction | _ComposedResources,
    args: tuple[tuple[ReferenceName, str], ...],
    return_annotation: str,
    name: str,
) -> None:
    """Publish a DAG-facing signature, annotations, and name on a callable instance.

    The instance is a frozen dataclass, so the attributes go through
    `object.__setattr__`. `args` pairs each argument name with its annotation
    string, in signature order; the DAG reads both the signature and
    `__annotations__`.
    """
    signature = inspect.Signature(
        [
            inspect.Parameter(
                arg, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=annotation
            )
            for arg, annotation in args
        ],
        return_annotation=return_annotation,
    )
    object.__setattr__(target, "__signature__", signature)
    object.__setattr__(
        target, "__annotations__", {**dict(args), "return": return_annotation}
    )
    object.__setattr__(target, "__name__", name)
