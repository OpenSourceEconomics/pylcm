"""Derive one regime's params template from what its callables actually read.

`create_regime_params_template` inspects the finalized user regime — its
functions, constraints, state transitions, Koopmans aggregator, certainty
equivalent and Pareto objective — and returns the nested template of parameters
a caller must supply. It fails closed on a name that shadows a function and on a
transition-local node read from outside its transition.

`create_edge_params_template` reads the callables a source's `Model(edges=...)`
declaration holds — its regime-transition law, gates and route fallbacks — and
returns that source's branch of `params["edges"]`.
"""

import inspect
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Literal, cast

import dags.tree as dt
from dags.tree import qname_from_tree_path, tree_path_from_qname

from _lcm.composition_actions import (
    CompositionActionFunctionPath,
    composition_action_functions,
    transfer_names,
)
from _lcm.params.edges import (
    EDGES,
    FALLBACK,
    PREDICATE,
    ROUTES,
    user_path,
)
from _lcm.params.numeric_roles import (
    NumericRole,
    TemplateAnnotation,
    annotated_params,
    callable_param_roles,
    merge_roles,
    merge_template_params,
    role_of_leaf,
)
from _lcm.params.temporal import validate_temporal_variants
from _lcm.processes import _ContinuousStochasticProcess
from _lcm.regime_building.collective import (
    PARETO_OBJECTIVE_ENTRY,
    member_name,
    member_slots,
)
from _lcm.regime_building.gated_edges import EDGE_PERIOD_CONTEXT_ARGS
from _lcm.regime_building.transitions import collect_state_transitions
from _lcm.regime_law import DecomposedTransition, RegimeLaw
from _lcm.typing import (
    EdgeParamsTemplate,
    FunctionName,
    RegimeName,
    RegimeParamsTemplate,
    RegimeParamsTemplateNode,
    StateName,
    TransitionFunctionName,
)
from _lcm.utils.containers import in_message_order
from _lcm.utils.error_messages import format_messages, path_segment_name_errors
from _lcm.utils.functools import is_user_function
from lcm.certainty_equivalent import CertaintyEquivalent
from lcm.collective import Gate, ProjectedRegimeValue
from lcm.decoupled import (
    KoopmansDeclaration,
    koopmans_aggregator_variants,
    resolve_koopmans_aggregator,
)
from lcm.exceptions import InvalidNameError, ModelInitializationError
from lcm.grids import DiscreteGrid, IrregSpacedGrid
from lcm.phased import Phased
from lcm.regime import Regime as UserRegime
from lcm.regime import StateTransitionEntry
from lcm.shocks import Discrete, ShockGroup, ShockGroupName
from lcm.transition import (
    ByAge,
    DeterministicTransition,
    JointTransition,
    StochasticTransition,
    TargetLawCell,
    Transition,
    TransitionLaw,
)
from lcm.typing import ParameterName, Phase, ReferenceName, UserFunction
lazy from _lcm.regime_building.broadcast import engine_function_names

# A branch of a parameter template: annotation strings and further branches.
type _TemplateBranch = frozendict[str, RegimeParamsTemplateNode]
# A regime slot value whose callables the template and the read checks walk: a
# function, a law (a stochastic one, a per-target mapping, or a phase pair), or
# `None` for a masked entry.
type _CallableSlot = StateTransitionEntry | DecomposedTransition
# A node of a declared regime law: the law, one of its age cases or phases, or a
# per-target cell; `None` where a schedule selects no law.
type _LawNode = TransitionLaw | TargetLawCell | None


def create_regime_params_template(  # noqa: C901 - classify ordinary and law-only roots
    *,
    user_regime: UserRegime,
    law: RegimeLaw,
    other_regime_state_names: frozenset[StateName] = frozenset(),
    regime_name: RegimeName | None = None,
    variable_owners: frozendict[ReferenceName, tuple[RegimeName, ...]] = (
        frozendict({})
    ),
    declared_variables: frozenset[ReferenceName] = frozenset(),
    current_iid_helpers: frozenset[FunctionName] = frozenset(),
    composition_action_function_paths: frozendict[
        Phase, frozenset[CompositionActionFunctionPath]
    ]
    | None = None,
    composition_action_helper_roots: frozendict[Phase, tuple[UserFunction, ...]]
    | None = None,
) -> RegimeParamsTemplate:
    """Create parameter template from a regime specification.

    Discover parameters from function signatures via `dags.tree`. Parameters
    are function arguments that are not states, actions, regime functions,
    `next_<state>` outputs, or special variables (`period`, `age`, `CE`). An
    argument naming a state or action that only other regimes declare is
    refused rather than made a parameter.

    `next_<state>` is reserved vocabulary for a transition's output, so an
    argument of that shape is never a parameter — not even when this regime
    neither carries the state nor declares a law for it. Such an argument names
    a value belonging to a target regime, which is either produced by a declared
    entry or is a draw with no realized value; the transition invariants decide
    which and say so. Classifying it as a parameter instead would ask the user
    to supply a scalar in place of a random draw.

    Age specialization is already resolved by `normalize_age_specialization`
    before this runs: the regime passed here carries concrete first-active-age
    functions in place of any `AgeSpecializedFunction` marker, so the template is
    read directly off those concrete signatures (the call signature is
    age-invariant by contract, so the first-active resolution is every age's
    template) and this module is unaware of age markers.

    For `Phased` entries, the template contains the **union** of both
    variants' parameters so the user can provide a single flat params dict
    that satisfies both phases.

    Grids with runtime-supplied values (`IrregSpacedGrid` without points,
    `_ContinuousStochasticProcess` without full distribution params) add
    entries to the template under pseudo-function keys matching the state or
    action name.

    The regime-transition law and a gated edge's gate and route fallbacks are
    read here only for the checks on what they may read.
    Their parameters belong to the source's branch of `params["edges"]`, which
    `create_edge_params_template` builds from the declared law.

    Args:
        user_regime: User-form `Regime` instance.
        law: The regime's law, bound from `Model(edges=...)`.
        other_regime_state_names: State names declared by any other regime of the
            model. Their `next_<state>` forms are withheld from the parameter
            namespace so that a law reading one is adjudicated as a transition
            value rather than silently rebound to a parameter.
        regime_name: The regime's name, for error messages.
        variable_owners: The regimes declaring each state or action of the model
            (see `create_variable_owners`). An argument of the regime's own
            callables naming one that only other regimes declare is refused.
        declared_variables: Names the regime declares before demand prunes any
            (see `create_edge_vocabulary`). A function nothing demands keeps
            reading a pruned state or action as a variable, never as a parameter.

    Returns:
        The regime parameter template with type annotations as values.

    """
    variables = _wired_names(user_regime) | declared_variables

    # `next_<state>` names a value, never a parameter. Whether a consumer may
    # read it is a question of whether that value exists where the consumer runs.
    #
    # `next_<state>` names a value a transition produces, and only a transition —
    # or a function feeding one — is evaluated where that value exists. Three
    # families of name are transition outputs there:
    #
    # - `next_<state>` for a state this regime carries;
    # - `next_<state>` for a state it declares a law for — which covers a state
    #   handed over without being carried, a declared entry into a target's
    #   process being the case;
    # - `next_<state>` for a state some other regime declares, since the value
    #   belongs to a target and is produced by the entry or is a draw.
    #
    # Anywhere else the name has no value behind it, and admitting it as a
    # parameter would answer a next-period question with a constant the user
    # supplies. That is rejected rather than classified.
    template_functions = _collect_all_functions_for_template(
        user_regime=user_regime, law=law
    )
    excluded_composition_action_helpers = _undemanded_composition_action_helpers(
        user_regime=user_regime,
        template_functions=template_functions,
        composition_action_function_paths=composition_action_function_paths,
        current_iid_helpers=current_iid_helpers,
        ordinary_roots=composition_action_helper_roots,
    )
    shared_helpers = set(user_regime.output_only_functions) & current_iid_helpers
    for phase in ("solve", "simulate"):
        functions = user_regime.get_all_functions(phase=phase, law=law)
        pending = [
            func
            for name, func in functions.items()  # noqa: MOR002 - dependency traversal accumulates a set of names
            if name not in current_iid_helpers
        ]
        while pending:
            function = pending.pop()
            for name in inspect.signature(function).parameters:
                if name in current_iid_helpers and name not in shared_helpers:
                    shared_helpers.add(name)
                    if name in functions:
                        pending.append(functions[name])
    law_only_helpers = current_iid_helpers - shared_helpers
    _fail_if_a_next_name_is_read_outside_a_transition(
        user_regime=user_regime, template_functions=template_functions
    )
    _fail_if_a_joint_node_is_read_outside_its_transition(
        user_regime=user_regime, template_functions=template_functions
    )
    # A gate and its projections run on the gated target, whose reads the
    # target-side fence checks; the source's functions are not theirs to follow.
    # Only the `next_` prefix is checked here, as it is reserved everywhere.
    _fail_if_a_gated_edge_reads_a_next_name(law)

    # Every illegitimate read is already rejected, so the subtraction below only
    # has to be permissive enough for the legitimate ones: a name in transition
    # role in either phase keeps its `next_` arguments out of the template.
    transition_role = _function_names_in_transition_role(
        user_regime=user_regime, phase="solve"
    ) | _function_names_in_transition_role(user_regime=user_regime, phase="simulate")
    variables_in_transition_role = (
        variables
        | _joint_transition_node_names(user_regime)
        | {
            f"next_{name}"
            for name in (
                *user_regime.states,
                *user_regime.state_transitions,
                *other_regime_state_names,
            )
        }
    )
    # The law joins the checks above, but its parameters belong to the edge
    # namespace (`create_edge_params_template`).
    edge_entry_names = (
        set()
        if law.terminal
        else set(_regime_transition_entries(law.decomposed_transition))
    )

    discovered: dict[FunctionName, frozendict[str, str] | None] = {}
    for name, func in template_functions.items():
        if name in excluded_composition_action_helpers:
            continue
        if name in edge_entry_names:
            continue
        if name in law_only_helpers:
            discovered[name] = None
            continue
        # State and action names appearing in a function's signature are
        # exempt from param-template extraction: pylcm wires those values
        # through `states_actions_params` at call time, so they must not
        # surface as user-facing params in the template.
        non_params = (
            variables_in_transition_role
            if tree_path_from_qname(name)[0] in transition_role
            else variables
        )
        params = _discovered_params(
            name=name,
            func=func,
            non_params=non_params,
        )

        discovered[name] = _drop_engine_provided_args(
            name=name, params=params, user_regime=user_regime
        )
    filed_functions, filed_targets = _filed_params(frozendict(discovered))
    function_params = dict(filed_functions)
    per_target_params = dict(filed_targets)
    per_target_params |= _joint_transition_params(
        per_target_params=frozendict(per_target_params),
        user_regime=user_regime,
        variables=variables,
        other_regime_state_names=other_regime_state_names,
    )

    # A bound law field is addressed through its function's namespace only, so
    # it shadows no state or action of the same spelling.
    argument_params = {
        name: frozendict(
            {
                param: annotation
                for param, annotation in params.items()
                if param
                not in getattr(template_functions.get(name), "_lcm_law_arguments", {})
            }
        )
        for name, params in function_params.items()
    }
    _validate_no_shadowing(
        function_params=frozendict(
            {**argument_params, **{k: frozendict() for k in per_target_params}}
        ),
        user_regime=user_regime,
    )

    function_params |= _runtime_grid_params(
        taken=frozenset(function_params), user_regime=user_regime
    )

    if user_regime.taste_shocks is not None:
        if "taste_shocks" in function_params:
            raise InvalidNameError(
                "The regime declares `taste_shocks`, whose scale parameter lives "
                "under the pseudo-function name 'taste_shocks' in the params — "
                "this conflicts with a regime function of the same name."
            )
        function_params["taste_shocks"] = frozendict({"scale": _float_slot()})

    aggregator_params = _koopmans_aggregator_params(
        taken=frozenset(function_params), user_regime=user_regime
    ) | _pareto_objective_params(
        taken=frozenset(function_params), user_regime=user_regime
    )
    function_params |= aggregator_params
    function_params |= _certainty_equivalent_params(
        taken=frozenset(function_params), user_regime=user_regime
    )

    top_level_collisions = set(function_params) & set(per_target_params)
    if top_level_collisions:
        raise InvalidNameError(
            f"Name(s) {sorted(top_level_collisions)} are used both as a "
            f"target regime of a per-target transition and as a function, "
            f"state, or action in the regime. Rename one of the two."
        )

    per_target_params |= _composition_action_params_template(
        user_regime=user_regime,
        variables=variables,
        reserved=frozenset(function_params) | frozenset(per_target_params),
        demanded_paths=composition_action_function_paths,
    )
    # The other slots added after argument_params are not callable arguments.
    _fail_if_an_argument_names_another_regimes_variable(
        regime_name=regime_name,
        branches=frozendict(
            {**argument_params, **aggregator_params, **per_target_params}
        ),
        variable_owners=variable_owners,
    )
    return frozendict({**function_params, **per_target_params})


def _undemanded_composition_action_helpers(
    *,
    user_regime: UserRegime,
    template_functions: frozendict[FunctionName, UserFunction | Phased],
    composition_action_function_paths: frozendict[
        Phase, frozenset[CompositionActionFunctionPath]
    ]
    | None,
    current_iid_helpers: frozenset[FunctionName],
    ordinary_roots: frozendict[Phase, tuple[UserFunction, ...]] | None,
) -> frozenset[FunctionName]:
    """Drop slots exclusive to ignored callbacks, preserving independent readers."""
    if (
        user_regime.composition_action is None
        or composition_action_function_paths is None
        or ordinary_roots is None
    ):
        return frozenset()
    ignored = set()
    required = set()
    protected = (set(template_functions) - user_regime.decomposed_functions.keys()) | {
        "utility",
        *(member_name(base="utility", member=member) for member in user_regime.members),
        *user_regime.output_only_functions,
        *user_regime.derived_categoricals,
        *current_iid_helpers,
        *engine_function_names(user_regime),
    }
    for phase in ("solve", "simulate"):
        callables: dict[FunctionName, UserFunction] = {}
        for name, value in template_functions.items():
            function = getattr(value, phase) if isinstance(value, Phased) else value
            if callable(function):
                callables[name] = cast("UserFunction", function)
        pool = frozendict(callables)

        def reads(
            *,
            functions: tuple[UserFunction, ...],
            pool: frozendict[FunctionName, UserFunction] = pool,
        ) -> frozenset[FunctionName]:
            pending = list(functions)
            found = set()
            while pending:
                for name in inspect.signature(pending.pop()).parameters:
                    if name in pool and name not in found:
                        found.add(name)
                        pending.append(pool[name])
            return frozenset(found)

        callbacks = composition_action_functions(
            declaration=user_regime.composition_action, phase=phase
        )
        demanded = composition_action_function_paths.get(phase, frozenset())
        local_ignored = reads(
            functions=tuple(
                function
                for path, function in callbacks.items()  # noqa: MOR002 - dependency traversal accumulates a set of names
                if path not in demanded
            )
        )
        roots = [
            function
            for name, function in pool.items()  # noqa: MOR002 - dependency traversal accumulates a set of names
            if name not in local_ignored or name in protected
        ]
        roots.extend(
            function for path, function in callbacks.items() if path in demanded
        )
        roots.extend(ordinary_roots.get(phase, ()))
        ignored.update(local_ignored)
        required.update(reads(functions=tuple(roots)))
        required.update(protected)
    return frozenset(ignored - required)


def _composition_action_params_template(
    *,
    user_regime: UserRegime,
    variables: frozenset[ReferenceName],
    reserved: frozenset[str],
    demanded_paths: frozendict[Phase, frozenset[CompositionActionFunctionPath]] | None,
) -> frozendict[str, _TemplateBranch]:
    """Union both transfer phases under the composition action's exact public path."""
    if user_regime.composition_action is None:
        return frozendict()
    if "composition_action" in reserved:
        raise InvalidNameError(
            "Composition action parameters conflict with the regime name "
            "'composition_action'."
        )
    composition_action_params: _TemplateBranch = frozendict()
    for phase in ("solve", "simulate"):
        functions = composition_action_functions(
            declaration=user_regime.composition_action, phase=phase
        )
        for path, function in functions.items():
            if demanded_paths is not None and path not in demanded_paths.get(
                phase, frozenset()
            ):
                continue
            params = _discovered_params(
                name=qname_from_tree_path(path),
                func=function,
                non_params=variables | transfer_names(user_regime.composition_action),
            )
            composition_action_params = _with_params_at(
                branch=composition_action_params, path=path[1:], params=params
            )
    # Every top-level composition action slot (`available`, `targets`, `counterparty`)
    # is a branch.
    return (
        frozendict()
        if not composition_action_params
        else frozendict({"composition_action": composition_action_params})
    )


def _with_params_at(
    *, branch: _TemplateBranch, path: tuple[str, ...], params: frozendict[str, str]
) -> _TemplateBranch:
    """Return `branch` with `params` merged into the branch at `path`."""
    if not path:
        return merge_template_params(left=branch, right=params)
    return branch | {
        path[0]: _with_params_at(
            branch=_branch(branch.get(path[0])), path=path[1:], params=params
        )
    }


def _branch(node: RegimeParamsTemplateNode | None) -> _TemplateBranch:
    """Return the branch a template slot holds; an empty one for a new slot."""
    if node is None:
        return frozendict()
    if isinstance(node, str):
        msg = f"Parameter-template leaf {node!r} stands where a branch belongs."
        raise TypeError(msg)
    return node


@dataclass(frozen=True)
class EdgeVocabulary:
    """The names a regime gives the callables that read it, and their categories."""

    variables: frozenset[ReferenceName]
    """Names a law of this source reads that the engine binds: its states,
    actions and functions, `period`, `age`, `CE` and a collective regime's
    aggregator inputs."""

    states: frozenset[StateName]
    """Its states and the code `<name>_code` of each discrete or process one, which
    a gate or projection reads off the target grid, plus named physical inputs
    and their helpers when the declared current-shock namespace is supplied."""

    categoricals: frozendict[ReferenceName, DiscreteGrid]
    """Its discrete state and action grids, which label the levels of a Series
    indexed by them; a carried state by its simulate grid."""

    def __or__(self, other: EdgeVocabulary) -> EdgeVocabulary:
        return EdgeVocabulary(
            variables=self.variables | other.variables,
            states=self.states | other.states,
            categoricals=frozendict({**other.categoricals, **self.categoricals}),
        )


def create_edge_vocabulary(
    *,
    user_regimes: frozendict[RegimeName, UserRegime],
    shocks: frozendict[ShockGroupName, ShockGroup] = frozendict({}),
) -> frozendict[RegimeName, EdgeVocabulary]:
    """Return the edge vocabulary of each regime.

    Args:
        user_regimes: User-form regimes, keyed by name.
        shocks: Validated named current-shock groups of the model.

    Returns:
        Each regime's states, actions, functions and engine-wired names, and its
        discrete grids.

    """
    return frozendict(
        {
            name: EdgeVocabulary(
                variables=frozenset(_wired_names(regime)),
                states=frozenset(
                    {
                        *regime.states,
                        *_physical_edge_names(regime=regime, shocks=shocks),
                        *(
                            f"{state}_code"
                            for state in (
                                *_declared_categoricals(regime),
                                *_process_states(regime),
                            )
                            if state in regime.states
                        ),
                    }
                ),
                categoricals=_declared_categoricals(regime),
            )
            for name, regime in user_regimes.items()
        }
    )


def create_variable_owners(
    *,
    user_regimes: frozendict[RegimeName, UserRegime],
    regime_names: tuple[RegimeName, ...],
) -> frozendict[ReferenceName, tuple[RegimeName, ...]]:
    """Index states and actions by name and by their readable code aliases.

    Args:
        user_regimes: User-form regimes, keyed by name.
        regime_names: Regimes in model ID order.

    Returns:
        Immutable mapping of each state or action name to the names of the
        regimes declaring it, in model order.

    """
    names_by_owner = frozendict(
        {
            owner: frozenset(
                (
                    *regime.states,
                    *regime.actions,
                    *(
                        f"{name}_code"
                        for name in (
                            *_declared_categoricals(regime),
                            *_process_states(regime),
                        )
                    ),
                )
            )
            for owner in regime_names
            for regime in (user_regimes[owner],)
        }
    )
    names = frozenset(name for owner in regime_names for name in names_by_owner[owner])
    return frozendict(
        {
            name: tuple(
                owner for owner in regime_names if name in names_by_owner[owner]
            )
            for name in in_message_order(names)
        }
    )


def _physical_edge_names(
    *, regime: UserRegime, shocks: frozendict[ShockGroupName, ShockGroup]
) -> frozenset[ReferenceName]:
    """Reserve global physical names and expand only target-bound shock helpers."""
    reserved = frozenset(
        name for group in shocks.values() for name in group.shocks
    ) | frozenset(
        f"{name}_code"
        for group in shocks.values()
        for name, law in group.shocks.items()
        if isinstance(law, Discrete)
    )
    physical = frozenset(
        name
        for group in regime.shocks
        if group in shocks
        for name in shocks[group].shocks
    )
    if not physical:
        return reserved
    reached = set(physical) | {f"{name}_code" for name in physical}
    while True:
        helpers = {
            name
            for name, function in regime.decomposed_functions.items()
            if any(
                reached & inspect.signature(variant).parameters.keys()
                for variant in _callables_in(value=function)
            )
        }
        if helpers <= reached:
            return reserved | frozenset(helpers)
        reached.update(helpers)


def _declared_categoricals(
    regime: UserRegime,
) -> frozendict[ReferenceName, DiscreteGrid]:
    """Return a regime's discrete state and action grids, keyed by name."""
    states = {
        name: spec.simulate if isinstance(spec, Phased) else spec
        for name, spec in regime.states.items()
    }
    return frozendict(
        {
            name: grid
            for name, grid in {**states, **regime.actions}.items()
            if isinstance(grid, DiscreteGrid)
        }
    )


def _process_states(regime: UserRegime) -> frozenset[StateName]:
    """Return a regime's stochastic process states, whose node position is a code."""
    return frozenset(
        name
        for name, spec in regime.states.items()
        if isinstance(
            spec.simulate if isinstance(spec, Phased) else spec,
            _ContinuousStochasticProcess,
        )
    )


def create_edge_params_template(
    *,
    source: RegimeName,
    declared_transitions: tuple[Transition, ...],
    demanded_laws: tuple[_LawNode, ...],
    vocabulary_by_regime: frozendict[RegimeName, EdgeVocabulary],
    variable_owners: frozendict[ReferenceName, tuple[RegimeName, ...]] = (
        frozendict({})
    ),
) -> EdgeParamsTemplate:
    """Create a source regime's branch of the `edges` parameter template.

    Every parameter sits at its declaration path below `params["edges"][source]`:

    - a law over all targets ⇒ `[<param>]`;
    - a per-target cell ⇒ `[<target>][<param>]`, gated or not;
    - a target's gate predicate ⇒ `[<target>]["predicate"][<param>]`;
    - a route fallback's projection ⇒
      `[<target>]["routes"][<route>]["fallback"][<state>][<param>]`, with a
      `"solve"` / `"simulate"` level after `"fallback"` when it is `Phased`.

    The template is read off the declared laws, every `ByAge` case and both
    phases included, so its slots do not depend on the horizon or on which cells
    a fixed zero prunes. A law runs on the source regime's grid and reads its
    variables. A gate predicate and a projection run on the target regime's grid and
    read its states, `period` and `age`. An argument naming a state or action that
    only regimes other than the one of this grid declare is refused, since it has no
    value there. None of the engine-bound names is a parameter. The vocabulary holds
    what a regime declares even where no demanded law reads it, so a variable
    that only a case no age selects reads is never mistaken for a parameter.
    Only the law's cases decide whether it reads parameters both over all
    targets and per target; a gate is not one of its cases.

    Args:
        source: The source regime's name.
        declared_transitions: The `Transition`s declared for the source, one per
            phase of `Model(edges=...)`.
        demanded_laws: The source's declared laws at its demanded periods, one
            phase side each. Their callables decide each slot's numeric role.
        vocabulary_by_regime: The edge vocabulary of each regime of the model.
        variable_owners: The regimes declaring each state or action of the model
            (see `create_variable_owners`).

    Returns:
        The nested template, empty for a source whose edges declare no parameter.

    Raises:
        ModelInitializationError: If a law, gate or projection reads a state or
            action that the regime on whose grid it runs does not declare.
        InvalidNameError: If one path is both a parameter and a branch, e.g. a
            law over all targets reading an argument named like a target whose
            cell has parameters.
        ModelInitializationError: If the source's laws read parameters both over
            all targets and per target.

    """
    variables = vocabulary_by_regime[source].variables
    demanded_roles: dict[tuple[str, ...], set[NumericRole]] = {}
    for law in demanded_laws:
        for path, func, _ in iter_edge_callables(law=law, path=()):
            for param_name, annotation in _edge_callable_params(
                source=source, path=path, func=func, non_params=variables
            ).items():
                demanded_roles.setdefault((*path, param_name), set()).add(
                    role_of_leaf(annotation)
                )
    params_by_path: list[tuple[tuple[str, ...], frozendict[ParameterName, str]]] = []
    law_params_by_path: list[
        tuple[tuple[str, ...], frozendict[ParameterName, str]]
    ] = []
    for transition in declared_transitions:
        for path, func, gate in iter_transition_callables(transition=transition):
            non_params = (
                variables
                if gate is None
                else _gated_edge_wired_names(
                    target_state_names=(
                        vocabulary_by_regime[path[0]].states
                        if path[0] in vocabulary_by_regime
                        else frozenset()
                    ),
                )
            )
            params = _edge_callable_params(
                source=source, path=path, func=func, non_params=non_params
            )
            params_by_path.append((path, params))
            kind = "regime law" if gate is None else "gate or fallback projection"
            _fail_if_an_argument_names_another_regimes_variable(
                # A gate and its projections run on the target's grid.
                regime_name=source if gate is None else path[0],
                branches=params,
                variable_owners=variable_owners,
                reader=(
                    f"The {kind} of '{source}' (at "
                    f"{user_path(path=(EDGES, source, *path))})"
                ),
            )
            if gate is None:
                law_params_by_path.append((path, params))
            else:
                # A gate or a projection is demanded wherever its edge is.
                for param_name, annotation in params.items():
                    demanded_roles.setdefault((*path, param_name), set()).add(
                        role_of_leaf(annotation)
                    )
    # Only the law's own cases decide its form; a gate is no case of it.
    _fail_if_coarse_law_params_meet_per_target_cells(
        source=source, params_by_path=tuple(law_params_by_path)
    )
    return _edge_template(
        params_by_path=tuple(params_by_path),
        demanded_roles=frozendict(
            {slot: frozenset(roles) for slot, roles in demanded_roles.items()}
        ),
    )


def _edge_callable_params(
    *,
    source: RegimeName,
    path: tuple[str, ...],
    func: UserFunction,
    non_params: frozenset[str],
) -> frozendict[ParameterName, str]:
    """The parameters one edge callable reads, with their annotations."""
    return _discovered_params(
        name="edge",
        func=func,
        non_params=non_params,
        kind=f"Edge-callable (at {user_path(path=(EDGES, source, *path))}) argument",
    )


def _edge_template(
    *,
    params_by_path: tuple[tuple[tuple[str, ...], frozendict[ParameterName, str]], ...],
    demanded_roles: frozendict[tuple[str, ...], frozenset[NumericRole]],
) -> EdgeParamsTemplate:
    """File every declared slot under the role its demanded readers give it.

    Slots are filed over every case and phase, demanded or not. A slot only
    undemanded cases read, as a float by one and as an integer by another, keeps
    the value's kind. `schedules` refuses the two readings when a model demands
    both laws.
    """
    roles_by_slot: dict[tuple[str, ...], set[NumericRole]] = {}
    for path, params in params_by_path:
        for param_name, annotation in params.items():
            roles_by_slot.setdefault((*path, param_name), set()).add(
                role_of_leaf(annotation)
            )
    template: EdgeParamsTemplate = frozendict()
    for path, params in params_by_path:
        for param_name, annotation in params.items():
            slot = (*path, param_name)
            roles = demanded_roles.get(slot, roles_by_slot[slot]) - {
                NumericRole.AS_GIVEN
            }
            (role,) = roles if len(roles) == 1 else (NumericRole.AS_GIVEN,)
            template = _with_edge_slot(
                template=template,
                path=slot,
                annotation=TemplateAnnotation(text=str(annotation), role=role),
            )
    return template


def _fail_if_coarse_law_params_meet_per_target_cells(
    *,
    source: RegimeName,
    params_by_path: tuple[tuple[tuple[str, ...], frozendict[ParameterName, str]], ...],
) -> None:
    """Reject a source whose laws read parameters both over all targets and per target.

    A law over all targets files its parameters at `params["edges"][source][arg]`,
    which is also the level that broadcasts into every per-target slot below
    `params["edges"][source]`. A source mixing the two forms — a `ByAge` with a
    `DeterministicTransition` case and a per-target case, say — would make one
    path both a slot and a broadcast level.
    """
    coarse = sorted(
        {name for path, params in params_by_path if not path for name in params}
    )
    if coarse and any(path for path, _ in params_by_path):
        raise ModelInitializationError(
            f"The law of '{source}' mixes a law over all targets reading "
            f"parameters {coarse} with per-target cases. Its parameters would sit "
            f"both at params['edges']['{source}'][<arg>] and below each target. "
            "Write every case in one form: the law over all targets as a "
            "per-target mapping (`{target: StochasticTransition(...)}`, a "
            "deterministic choice as indicator probabilities), or every case as "
            "a law over all targets."
        )


def iter_transition_callables(
    *,
    transition: Transition,
    phase: Phase | None = None,
) -> Iterator[tuple[tuple[str, ...], UserFunction, Gate | None]]:
    """Yield every callable a `Transition` holds, at its declaration path.

    Args:
        transition: A source's declared `Transition`.
        phase: Restrict traversal to one phase, or include both when omitted.

    Yields:
        Triples of the path below the source's edge branch, the callable, and the
        gate when the callable runs on the gated target's grid (a predicate or a
        projection); `None` for the law's callables.

    """
    yield from iter_edge_callables(law=transition.law, path=(), phase=phase)
    for target_regime_name in sorted(transition.gates):
        yield from _route_decision_callables(
            decision=transition.gates[target_regime_name],
            path=(target_regime_name,),
            phase=phase,
        )


def iter_edge_callables(
    *,
    law: _LawNode,
    path: tuple[str, ...],
    phase: Phase | None = None,
) -> Iterator[tuple[tuple[str, ...], UserFunction, Gate | None]]:
    """Yield every callable a declared law holds, at its declaration path.

    Args:
        law: A declared law, or one of its cases, phases or cells.
        path: The declaration path of `law` below the source's edge branch.
        phase: Restrict traversal to one phase, or include both when omitted.

    Yields:
        Triples of the path, the callable, and `None`: a law's callables run on
        the source's grid.

    Raises:
        TypeError: If the law, a case, a phase or a cell is none of the law
            forms.

    """
    if law is None or isinstance(law, str):
        return
    if isinstance(law, ByAge):
        for case in law.laws:
            yield from iter_edge_callables(law=case, path=path, phase=phase)
    elif isinstance(law, Phased):
        variants = {"solve": law.solve, "simulate": law.simulate}
        for side in variants if phase is None else (phase,):
            yield from iter_edge_callables(law=variants[side], path=path, phase=phase)
    elif isinstance(law, DeterministicTransition | StochasticTransition):
        yield path, law.func, None
    elif isinstance(law, Mapping):
        for target_regime_name in sorted(law):
            yield from iter_edge_callables(
                law=law[target_regime_name],
                path=(*path, target_regime_name),
                phase=phase,
            )
    elif is_user_function(law):
        yield path, law, None
    else:
        msg = (
            f"A declared law holds a {type(law).__name__!r} at "
            f"{list(path)} below its source's edges, which is not a law form."
        )
        raise TypeError(msg)


def _route_decision_callables(
    *,
    decision: Gate,
    path: tuple[str, ...],
    phase: Phase | None = None,
) -> Iterator[tuple[tuple[str, ...], UserFunction, Gate | None]]:
    """Yield landed-domain callbacks at their own edge-parameter paths."""
    yield (*path, PREDICATE), decision.predicate, decision
    for route_name in sorted(decision.routes):
        route = decision.routes[route_name]
        for fallback_phase, ref in _fallbacks_by_phase(
            solve=route.solve_fallback,
            simulate=route.simulate_fallback,
            is_phased=route.fallback_is_phased,
        ):
            if phase is not None and fallback_phase not in (None, phase):
                continue
            prefix = (
                *path,
                ROUTES,
                route_name,
                FALLBACK,
                *(() if fallback_phase is None else (fallback_phase,)),
            )
            for state_name in sorted(ref.projection):
                yield (*prefix, state_name), ref.projection[state_name], decision


def _with_edge_slot(
    *,
    template: _TemplateBranch,
    path: tuple[str, ...],
    annotation: str,
    depth: int = 0,
) -> _TemplateBranch:
    """Return `template` with one parameter filed at its path.

    Raises:
        InvalidNameError: A leaf stands where the path needs a branch, or a branch
            where it ends.

    """
    segment = path[depth]
    node = template.get(segment)
    if depth < len(path) - 1:
        if isinstance(node, str):
            raise InvalidNameError(_edge_slot_clash(path=path[: depth + 1]))
        return template | {
            segment: _with_edge_slot(
                template=_branch(node),
                path=path,
                annotation=annotation,
                depth=depth + 1,
            )
        }
    if isinstance(node, frozendict):
        raise InvalidNameError(_edge_slot_clash(path=path))
    merged = merge_template_params(
        left=frozendict() if node is None else frozendict({segment: node}),
        right=frozendict({segment: annotation}),
    )
    return template | {segment: merged[segment]}


# The entries a gate's parameters nest under, below its target.
_CELL_ENTRIES = (PREDICATE, ROUTES)


def _edge_slot_clash(*, path: tuple[str, ...]) -> str:
    """Name an edge path that is both a parameter and a branch."""
    spelled = "".join(f"[{segment!r}]" for segment in path)
    return (
        f"The edge parameter path {spelled} below a source's `params['edges']` "
        "branch is both a parameter and a branch of further parameters: a "
        "law's argument has the name of a target or of a gate entry "
        f"({', '.join(repr(entry) for entry in _CELL_ENTRIES)}). Rename the argument."
    )


def _wired_names(user_regime: UserRegime) -> frozenset[ReferenceName]:
    """Return the names a regime's own callables read that the engine binds.

    Args:
        user_regime: User-form `Regime` instance.

    Returns:
        Set of the regime's states, actions and functions, `period`, `age`,
        `CE` and `utility`, and the code `<name>_code` of each discrete variable.

    """
    variables = {
        *set(user_regime.states),
        *set(user_regime.actions),
        *user_regime.decomposed_functions,
        "period",
        "age",
        "CE",
    }
    # `utility` never surfaces as a user-facing param. The member `"self"`
    # names its utility function `utility`. A regime with several members
    # carries per-member `utility_<s>` functions, but the Bellman aggregator H
    # still takes a `utility` argument — engine-wired (the stacked per-member
    # utilities), exactly like `E_next_V`.
    variables.add("utility")
    # `<name>_code` reads the code of the discrete variable `<name>`.
    variables.update(
        f"{name}_code"
        for name in (
            *_declared_categoricals(user_regime),
            *_process_states(user_regime),
            *user_regime.derived_categoricals,
        )
    )
    return frozenset(variables)


def _filed_params(
    entries: frozendict[FunctionName, frozendict[str, str] | None],
) -> tuple[
    frozendict[FunctionName, frozendict[str, str]],
    frozendict[RegimeName, _TemplateBranch],
]:
    """File each entry's parameters under the branch its key names.

    A dotted qname (`<func>__<target>`) marks a per-target entry, a state
    transition cell, whose parameters nest under the target regime
    (`template[target][func]`), so each target keeps its own. A bare name is a
    plain regime-level function whose parameters sit at the top level. Either way
    an entry met twice unions with what is already filed. An entry without
    parameters (`None`) is a law-only helper: it keeps its ordinary function-pool
    entry with an empty namespace, since the current-law closure binds its
    arguments.

    Returns:
        The top-level entries and the per-target-regime entries.

    """
    function_params: dict[FunctionName, frozendict[str, str]] = {}
    per_target_params: dict[RegimeName, _TemplateBranch] = {}
    for name, params in entries.items():
        if params is None:
            function_params[name] = frozendict()
            continue
        path = tree_path_from_qname(name)
        if len(path) > 1:
            func_name, target_regime_name = path[0], path[1]
            target_branch = per_target_params.get(target_regime_name, frozendict())
            per_target_params[target_regime_name] = target_branch | {
                func_name: merge_template_params(
                    left=_branch(target_branch.get(func_name)), right=params
                )
            }
        else:
            function_params[name] = merge_template_params(
                left=function_params.get(name, frozendict()), right=params
            )
    return frozendict(function_params), frozendict(per_target_params)


def _joint_transition_params(
    *,
    per_target_params: frozendict[RegimeName, _TemplateBranch],
    user_regime: UserRegime,
    variables: frozenset[str],
    other_regime_state_names: frozenset[StateName],
) -> frozendict[RegimeName, _TemplateBranch]:
    """Return each joint target's branch with its kernels' params filed in it.

    Support, probability and output params are filed under their owners, beside
    what `per_target_params` already holds for the target.
    """
    joint_transitions = getattr(user_regime, "joint_transitions", {})
    joint_node_names = _joint_transition_node_names(user_regime)
    next_state_names = frozenset(
        {
            f"next_{name}"
            for name in (
                *user_regime.states,
                *user_regime.state_transitions,
                *other_regime_state_names,
                *(
                    output
                    for kernels in joint_transitions.values()
                    for raw in kernels.values()
                    for kernel in _joint_variants(raw)
                    for output in kernel.outputs
                ),
            )
        }
    )
    output_non_params = variables | joint_node_names | next_state_names
    probability_non_params = variables | joint_node_names | next_state_names
    support_non_params = frozenset({"period", "age", *joint_node_names})

    branches: dict[RegimeName, _TemplateBranch] = {}
    for target_name, kernels in joint_transitions.items():
        target_branch = dict(per_target_params.get(target_name, frozendict()))
        for kernel_name, raw in kernels.items():
            variants = _joint_variants(raw)
            support_functions = tuple(
                kernel.support
                for kernel in variants
                if is_user_function(kernel.support)
            )
            probability_functions = tuple(kernel.probabilities for kernel in variants)
            target_branch[kernel_name] = _branch(target_branch.get(kernel_name)) | {
                "support": _union_callable_params(
                    functions=support_functions, non_params=support_non_params
                ),
                "probabilities": _union_callable_params(
                    functions=probability_functions, non_params=probability_non_params
                ),
            }

            for output_name in variants[0].output_order:
                params = _union_callable_params(
                    functions=tuple(kernel.outputs[output_name] for kernel in variants),
                    non_params=output_non_params,
                )
                transition_name = f"next_{output_name}"
                target_branch[transition_name] = merge_template_params(
                    left=_branch(target_branch.get(transition_name)), right=params
                )
        branches[target_name] = frozendict(target_branch)
    return frozendict(branches)


def _joint_variants(raw: JointTransition | Phased) -> tuple[JointTransition, ...]:
    """Return one or both phase variants of a joint declaration."""
    if isinstance(raw, Phased):
        return (raw.solve, raw.simulate)
    return (raw,)


def _joint_variant_for_phase(
    *, raw: JointTransition | Phased, phase: Literal["solve", "simulate"]
) -> JointTransition:
    """Return the concrete joint declaration used in one phase."""
    if isinstance(raw, Phased):
        return cast("JointTransition", raw.solve if phase == "solve" else raw.simulate)
    return raw


def _joint_transition_node_names(user_regime: UserRegime) -> frozenset[str]:
    """Return every public transition-local node name declared by a regime."""
    return frozenset(
        kernel_name
        for kernels in user_regime.joint_transitions.values()
        for kernel_name in kernels
    )


def _union_callable_params(
    *, functions: tuple[UserFunction, ...], non_params: frozenset[str]
) -> frozendict[str, str]:
    """Union signature-derived parameters over one role's phase variants."""
    tree: frozendict[str, str] = frozendict()
    for index, func in enumerate(functions):
        tree = merge_template_params(
            left=tree, right=_annotated_input_types(name=f"role_{index}", func=func)
        )
    params = frozendict(
        {
            arg_name: annotation
            for arg_name, annotation in sorted(tree.items())
            if arg_name not in non_params
        }
    )
    return _annotate_temporal_params(
        params=params, functions=functions, name="joint transition"
    )


def _float_slot(text: str = "float") -> TemplateAnnotation:
    """Return the leaf of a library-owned float coefficient."""
    return TemplateAnnotation(text=text, role=NumericRole.FLOAT)


def _annotated_input_types(
    *, name: str, func: UserFunction
) -> frozendict[str, TemplateAnnotation]:
    """Return a callable's arguments with their display text and numeric roles."""
    return annotated_params(
        params=dt.create_tree_with_input_types({name: func}, return_immutables=True),
        roles=callable_param_roles(func),
    )


def _discovered_params(
    *,
    name: FunctionName | TransitionFunctionName,
    func: UserFunction | Phased,
    non_params: frozenset[str],
    kind: str | None = None,
) -> frozendict[str, str]:
    """Return the parameters one collected template entry contributes.

    Args:
        name: Template key the entry is collected under.
        func: The entry's callable, or the `Phased` pair whose two variants'
            parameters are unioned so one flat params dict satisfies both phases.
        non_params: Names the engine wires at call time, which never surface as
            user-facing parameters.
        kind: How an invalid argument name's error introduces the arguments; the
            template key `name` when omitted.

    Returns:
        Dictionary of parameter name to type annotation, in name order.

    Raises:
        InvalidNameError: If a parameter's name is not a valid parameter-path
            segment.

    """
    if isinstance(func, Phased):
        tree = {
            arg_name: annotation
            for variant in _callables_in(value=func)
            for arg_name, annotation in dt.create_tree_with_input_types(
                {name: variant}
            ).items()
        }
    else:
        tree = dict(dt.create_tree_with_input_types({name: func}))
    roles: dict[str, NumericRole] = {}
    for variant in _callables_in(value=func):
        for arg_name, role in callable_param_roles(variant).items():
            roles[arg_name] = merge_roles(
                name=arg_name,
                left=roles.get(arg_name, NumericRole.AS_GIVEN),
                right=role,
            )
    # A generated function binds some public parameter fields to private
    # arguments; those fields are parameters whatever the engine wires.
    bound = {
        field: tree.pop(argument)
        for field, argument in getattr(func, "_lcm_law_arguments", {}).items()
    }
    # `dags` nests a `__`-joined argument into a subtree, so the argument names
    # are read back from the flattened tree.
    if errors := path_segment_name_errors(
        kind=f"{name!r} argument" if kind is None else kind,
        names=tuple(arg for arg in dt.flatten_to_qnames(tree) if arg not in non_params),
    ):
        raise InvalidNameError(errors[0])
    # The check above admits no delimiter in a parameter's name, so every
    # parameter is a top-level leaf of `tree` holding its annotation string.
    params: frozendict[str, str] = frozendict(
        {
            arg_name: TemplateAnnotation(
                text=cast("str", annotation),
                role=roles.get(arg_name, NumericRole.AS_GIVEN),
            )
            for arg_name, annotation in sorted(tree.items())
            if arg_name not in non_params
        }
        | {
            field: TemplateAnnotation(
                text=cast("str", annotation),
                role=roles.get(
                    getattr(func, "_lcm_law_arguments", {})[field], NumericRole.AS_GIVEN
                ),
            )
            for field, annotation in bound.items()
        }
    )
    return _annotate_temporal_params(
        params=params, functions=_callables_in(value=func), name=name
    )


def _annotate_temporal_params(
    *, params: frozendict[str, str], functions: tuple[UserFunction, ...], name: str
) -> frozendict[str, str]:
    """Expose managed time slots consistently across ordinary and joint roles."""
    temporal = validate_temporal_variants(functions=functions, name=name)
    if conflicts := temporal - params.keys():
        raise ModelInitializationError(
            f"{name}: temporal markers {sorted(conflicts)} must name parameter "
            "arguments, not engine-wired inputs."
        )
    return frozendict(
        {
            param: TemplateAnnotation(
                text=f"TimeVarying[{annotation}] or scalar",
                role=role_of_leaf(annotation),
            )
            if param in temporal
            else annotation
            for param, annotation in params.items()
        }
    )


def _fail_if_a_joint_node_is_read_outside_its_transition(
    *,
    user_regime: UserRegime,
    template_functions: frozendict[
        FunctionName | TransitionFunctionName, UserFunction | Phased
    ],
) -> None:
    """Reject transition-local nodes outside target-output evaluation.

    A joint node is engine-wired only while one target edge's output DAG is
    evaluated. It is not a parameter, a current-period payoff input, or an input
    to support/probability construction. Helpers inherit that permission only on
    a path feeding a transition output. Target-specific scope is checked again
    after canonicalization, when the target plans are available.
    """
    joint_node_names = _joint_transition_node_names(user_regime)
    if not joint_node_names:
        return

    for phase in ("solve", "simulate"):
        transition_role = _function_names_in_transition_role(
            user_regime=user_regime, phase=phase
        )
        consumers: dict[str, UserFunction | Phased] = {
            name: func
            for name, func in template_functions.items()
            if tree_path_from_qname(name)[0] not in transition_role
        }
        consumers |= _koopmans_consumers(user_regime=user_regime, phase=phase)
        for name, func in consumers.items():
            _fail_if_a_joint_node_is_read(
                consumer_name=name,
                reserved=_joint_nodes_reachable_from(
                    func=func,
                    functions=user_regime.decomposed_functions,
                    phase=phase,
                    joint_node_names=joint_node_names,
                ),
                allowed_context="a target transition output and the helpers feeding it",
            )

        for target, kernels in user_regime.joint_transitions.items():
            for kernel_name, raw in kernels.items():
                kernel = _joint_variant_for_phase(raw=raw, phase=phase)
                roles: dict[str, UserFunction] = {
                    "probabilities": kernel.probabilities,
                }
                if is_user_function(kernel.support):
                    roles["support"] = kernel.support
                for role, func in roles.items():
                    consumer_name = (
                        f"joint transition '{kernel_name}' {role} on target '{target}'"
                    )
                    _fail_if_a_joint_node_is_read(
                        consumer_name=consumer_name,
                        reserved=_joint_nodes_reachable_from(
                            func=func,
                            functions=user_regime.decomposed_functions,
                            phase=phase,
                            joint_node_names=joint_node_names,
                        ),
                        allowed_context=(
                            "neither support nor probability construction; express "
                            "correlation through one joint support"
                        ),
                    )
                    _fail_if_joint_role_reads_a_next_output(
                        consumer_name=consumer_name,
                        reserved=_next_names_reachable_from(
                            func=func,
                            functions=user_regime.decomposed_functions,
                            phase=phase,
                        ),
                    )
                    if role == "support":
                        _fail_if_joint_support_reads_runtime_names(
                            consumer_name=consumer_name,
                            func=func,
                            phase=phase,
                            user_regime=user_regime,
                        )


def _fail_if_joint_role_reads_a_next_output(
    *,
    consumer_name: str,
    reserved: frozendict[str, tuple[FunctionName, ...]],
) -> None:
    """Reject support or probabilities conditioned on a realized output."""
    if not reserved:
        return
    routes = [
        f"'{name}' through {' -> '.join(repr(step) for step in chain)}"
        if chain
        else f"'{name}'"
        for name, chain in sorted(reserved.items())
    ]
    raise InvalidNameError(
        f"{consumer_name} reads next-period output(s) {', '.join(routes)}. "
        "Joint support and probabilities are formed before any target output "
        "is realized, so they cannot condition on a `next_<state>` value."
    )


def _fail_if_joint_support_reads_runtime_names(
    *,
    consumer_name: str,
    func: UserFunction | Phased,
    phase: Literal["solve", "simulate"],
    user_regime: UserRegime,
) -> None:
    """Reject source states, actions, and helpers in a support provider."""
    forbidden = {
        *user_regime.states,
        *user_regime.actions,
        *user_regime.decomposed_functions,
        *user_regime.constraints,
        "CE",
    }
    inputs = {
        tree_path_from_qname(arg)[-1]
        for variant in _callables_in(value=func, phase=phase)
        for arg in dt.create_tree_with_input_types({"_": variant})
    }
    invalid = sorted(inputs & forbidden)
    if not invalid:
        return
    raise InvalidNameError(
        f"{consumer_name} reads source runtime name(s) {invalid}. A callable "
        "JointTransition support may read only `period`, `age`, and parameters; "
        "source states, actions, helpers, constraints, and realized transition "
        "values are unavailable because support is hoisted outside source-cell "
        "evaluation."
    )


def _joint_nodes_reachable_from(
    *,
    func: UserFunction | Phased,
    functions: frozendict[FunctionName, UserFunction | Phased | None],
    phase: Literal["solve", "simulate"],
    joint_node_names: frozenset[str],
) -> frozendict[str, tuple[FunctionName, ...]]:
    """Return joint-node names reachable from one consumer, with helper routes."""
    reached: dict[str, tuple[FunctionName, ...]] = {}
    walked: set[FunctionName] = set()
    frontier: list[tuple[UserFunction, tuple[FunctionName, ...]]] = [
        (variant, ()) for variant in _callables_in(value=func, phase=phase)
    ]
    while frontier:
        current, chain = frontier.pop()
        for arg in dt.create_tree_with_input_types({"_": current}):
            arg_name = tree_path_from_qname(arg)[-1]
            if arg_name in joint_node_names:
                reached.setdefault(arg_name, chain)
            elif arg_name in functions and arg_name not in walked:
                walked.add(arg_name)
                frontier.extend(
                    (variant, (*chain, arg_name))
                    for variant in _callables_in(value=functions[arg_name], phase=phase)
                )
    return frozendict(reached)


def _fail_if_a_joint_node_is_read(
    *,
    consumer_name: str,
    reserved: frozendict[str, tuple[FunctionName, ...]],
    allowed_context: str,
) -> None:
    """Reject a consumer that would reclassify a joint node as a parameter."""
    if not reserved:
        return
    routes = [
        f"'{name}' through {' -> '.join(repr(step) for step in chain)}"
        if chain
        else f"'{name}'"
        for name, chain in sorted(reserved.items())
    ]
    raise InvalidNameError(
        f"'{consumer_name}' reads transition-local joint node(s) "
        f"{', '.join(routes)}. A joint node is engine-wired only while evaluating "
        f"{allowed_context}; it is never a user parameter."
    )


def _fail_if_a_next_name_is_read_outside_a_transition(
    *,
    user_regime: UserRegime,
    template_functions: frozendict[
        FunctionName | TransitionFunctionName, UserFunction | Phased
    ],
) -> None:
    """Check that only a state transition, or a function feeding one, reads `next_`.

    Whether a consumer may name a next-period value is a question about *when*
    that consumer runs, so the check is indexed by consumer and by phase rather
    than by name:

    - a state transition, and every regime function it feeds, runs where
      next-period values exist and may read them;
    - utility, constraints, derived categoricals, the Koopmans aggregator and the
      certainty equivalent are this period's payoff and see none;
    - the regime transition selects the target *before* that target's state laws
      run, so it sees none either.

    The reach through helpers is what makes this a walk rather than a signature
    test. A helper feeding both a law and utility is legitimate on the law's path
    and not on utility's, and permission granted for the one would otherwise
    cover the other silently.

    Args:
        user_regime: User-form `Regime` instance.
        template_functions: Every callable the template collects for the regime,
            from `_collect_all_functions_for_template`.

    Raises:
        InvalidNameError: If a consumer that runs before next-period values exist
            reads one, directly or through a regime function.

    """
    for phase in ("solve", "simulate"):
        transition_role = _function_names_in_transition_role(
            user_regime=user_regime, phase=phase
        )
        consumers: dict[str, UserFunction | Phased] = {
            name: func
            for name, func in template_functions.items()
            if tree_path_from_qname(name)[0] not in transition_role
        }
        consumers |= _koopmans_consumers(user_regime=user_regime, phase=phase)
        for name, func in consumers.items():
            _fail_if_a_next_name_is_read(
                consumer_name=name,
                reserved=_next_names_reachable_from(
                    func=func, functions=user_regime.decomposed_functions, phase=phase
                ),
            )

    # A certainty equivalent declares parameter names rather than a signature to
    # walk, so its public names get the same test the walk applies to arguments.
    for entry, certainty_equivalent in _certainty_equivalent_entries(
        user_regime=user_regime
    ).items():
        _fail_if_a_next_name_is_read(
            consumer_name=entry,
            reserved=frozendict(
                {
                    param_name: ()
                    for param_name in certainty_equivalent.param_names
                    if param_name.startswith("next_")
                }
            ),
        )


def _next_names_reachable_from(
    *,
    func: UserFunction | Phased,
    functions: frozendict[FunctionName, UserFunction | Phased | None],
    phase: Literal["solve", "simulate"],
) -> frozendict[str, tuple[FunctionName, ...]]:
    """Return every `next_`-prefixed argument reachable from `func`, with its route.

    Args:
        func: Regime slot value to walk — a callable, a `Phased` entry, or a
            per-target dict.
        functions: The regime's functions, which the walk descends into.
        phase: Phase whose variant is taken from each `Phased` entry.

    Returns:
        Mapping of each reachable `next_<name>` to the chain of regime functions
        leading to it, empty for one named in `func`'s own signature.

    """
    reached: dict[str, tuple[FunctionName, ...]] = {}
    walked: set[FunctionName] = set()
    frontier: list[tuple[UserFunction, tuple[FunctionName, ...]]] = [
        (variant, ()) for variant in _callables_in(value=func, phase=phase)
    ]
    while frontier:
        current, chain = frontier.pop()
        for arg in dt.create_tree_with_input_types({"_": current}):
            arg_name = tree_path_from_qname(arg)[-1]
            if arg_name.startswith("next_"):
                reached.setdefault(arg_name, chain)
            elif arg_name in functions and arg_name not in walked:
                walked.add(arg_name)
                frontier.extend(
                    (variant, (*chain, arg_name))
                    for variant in _callables_in(value=functions[arg_name], phase=phase)
                )
    return frozendict(reached)


def _fail_if_a_next_name_is_read(
    *, consumer_name: FunctionName, reserved: frozendict[str, tuple[FunctionName, ...]]
) -> None:
    """Reject a consumer that names a next-period value where none exists.

    `next_<name>` names a value, never a parameter. Admitting it here would hand
    the user a parameter slot under a name that says it is a next-period value,
    and answer a next-period question with a constant supplied at solve time.

    The prefix stays reserved outside a transition even for a quantity that is in
    fact determined within the period, such as a post-decision stock. What
    `next_<name>` denotes depends on where the value is going: with one law per
    target it is target-specific, and with a stochastic law it is a distribution
    rather than a number. Admitting the name wherever the declaration happens to
    make it single-valued would make a utility function's legality depend on the
    regime's transition topology, so that adding a second target invalidates a
    payoff that never mentioned targets. A quantity a payoff or a constraint needs
    is an ordinary function of this period's states and actions; the law reads that
    function, and so does everything else.

    Args:
        consumer_name: Consumer being checked, named in the message.
            `koopmans_aggregator` and `certainty_equivalent` enter under their
            pseudo-function names.
        reserved: Mapping of each reserved name the consumer reads to the chain of
            regime functions leading to it, empty for a direct read.

    Raises:
        InvalidNameError: If `reserved` is non-empty.

    """
    if not reserved:
        return
    names = sorted(reserved)
    routes = [
        f"'{name}' (read by '{consumer_name}' through "
        f"{' -> '.join(repr(step) for step in reserved[name])})"
        if reserved[name]
        else f"'{name}'"
        for name in names
    ]
    example = names[0].removeprefix("next_")
    raise InvalidNameError(
        f"'{consumer_name}' reads {', '.join(routes)}, but the 'next_' prefix "
        f"names the output of a state transition and is never a parameter. Only a "
        f"transition law, and what feeds one, may read a next-period value; "
        f"elsewhere the name would be bound to a constant supplied at solve time, "
        f"answering a next-period question with a number that has nothing to do "
        f"with next period. If the quantity is determined within this period — a "
        f"post-decision stock, or next period's assets as this period's assets "
        f"minus consumption — give it its own name as an ordinary function of this "
        f"period's states and actions, and have both '{consumer_name}' and the law "
        f"read that function: define `new_{example}(...)`, then declare "
        f"`state_transitions={{'{example}': lambda new_{example}: new_{example}}}`. "
        f"If a parameter was meant, rename the argument."
    )


def _koopmans_consumers(
    *, user_regime: UserRegime, phase: Literal["solve", "simulate"]
) -> frozendict[str, UserFunction]:
    """Name the aggregators the Koopmans slot runs in `phase`, for read checks."""
    value, objective = resolve_koopmans_aggregator(
        declaration=user_regime.koopmans_aggregator, phase=phase
    )
    consumers: dict[str, UserFunction] = dict(
        member_slots(
            base="koopmans_aggregator", declaration=value, members=user_regime.members
        )
        if value is not None
        else ()
    )
    if objective is not None:
        consumers["koopmans_aggregator (objective)"] = objective
    return frozendict(consumers)


def _koopmans_aggregator_params(
    *,
    taken: frozenset[FunctionName],
    user_regime: UserRegime,
) -> frozendict[FunctionName, frozendict[str, str]]:
    """Return the Koopmans aggregator's params under its pseudo-function name.

    The aggregator's parameters beyond `utility` and `CE` surface in the
    template under the reserved key `koopmans_aggregator`, or member `m`'s
    under `koopmans_aggregator_<m>` when the slot is keyed by member; a regime
    function of that name collides and is rejected. Parameters that are states,
    actions, or regime functions are wired at call time and never surface.
    """
    declared = user_regime.koopmans_aggregator
    if declared is None:
        return frozendict()
    variables = {
        *set(user_regime.states),
        *set(user_regime.actions),
        *user_regime.decomposed_functions,
        "period",
        "age",
        "utility",
        "CE",
    }
    entries = frozendict(
        member_slots(
            base="koopmans_aggregator",
            declaration=cast("KoopmansDeclaration", declared),
            members=user_regime.members,
        )
    )
    _fail_if_a_pseudo_function_name_is_taken(
        slot="koopmans_aggregator", entries=frozenset(entries), taken=taken
    )
    added: dict[FunctionName, frozendict[str, str]] = {}
    for entry, declaration in entries.items():
        # Every aggregator the slot runs reads its params from one namespace,
        # so a name that two of them declare is one parameter.
        tree: frozendict[str, str] = frozendict()
        for aggregator in reversed(
            koopmans_aggregator_variants(
                declaration=declaration, members=user_regime.members
            )
        ):
            tree = merge_template_params(
                left=tree,
                right=_annotated_input_types(name=entry, func=aggregator),
            )
        added[entry] = frozendict(
            {k: v for k, v in sorted(tree.items()) if k not in variables}
        )
    return frozendict(added)


def _pareto_objective_params(
    *,
    taken: frozenset[FunctionName],
    user_regime: UserRegime,
) -> frozendict[FunctionName, frozendict[str, str]]:
    """Return the Pareto weights' free params under their pseudo-function name.

    Every member's weight reads one shared namespace, so a weight named
    in two of them is one parameter and appears once. A weight argument that
    names a state, or the engine context, is wired at call time and never
    surfaces.
    """
    objective = user_regime.pareto_objective
    if objective is None:
        return frozendict()
    if PARETO_OBJECTIVE_ENTRY in taken:
        raise InvalidNameError(
            "The regime declares `pareto_objective`, whose parameters live "
            f"under the pseudo-function name '{PARETO_OBJECTIVE_ENTRY}' in the "
            "params — this conflicts with a regime function of the same name."
        )
    wired = {*user_regime.states, "period", "age"}
    params: frozendict[str, TemplateAnnotation] = frozendict()
    for weight in objective.weights.values():
        if not is_user_function(weight):
            continue
        roles = callable_param_roles(weight)
        params = merge_template_params(
            left=params,
            right=frozendict(
                {
                    arg: TemplateAnnotation(
                        text="float", role=roles.get(arg, NumericRole.AS_GIVEN)
                    )
                    for arg in inspect.signature(weight).parameters
                    if arg not in wired
                }
            ),
        )
    if not params:
        return frozendict()
    return frozendict({PARETO_OBJECTIVE_ENTRY: frozendict(sorted(params.items()))})


def _certainty_equivalent_params(
    *,
    taken: frozenset[FunctionName],
    user_regime: UserRegime,
) -> frozendict[FunctionName, frozendict[str, str]]:
    """Return the certainty equivalent's params under its pseudo-function name.

    The transform parameters surface in the template under the reserved
    key `certainty_equivalent`, or member `m`'s under
    `certainty_equivalent_<m>` when the slot is keyed by member; a regime
    function of that name collides and is rejected.
    """
    entries = _certainty_equivalent_entries(user_regime=user_regime)
    _fail_if_a_pseudo_function_name_is_taken(
        slot="certainty_equivalent", entries=frozenset(entries), taken=taken
    )
    added: dict[FunctionName, frozendict[str, str]] = {}
    for entry, certainty_equivalent in entries.items():
        added[entry] = frozendict.fromkeys(
            sorted(certainty_equivalent.param_names), _float_slot()
        )
    return frozendict(added)


def _fail_if_a_pseudo_function_name_is_taken(
    *,
    slot: str,
    entries: frozenset[FunctionName],
    taken: frozenset[FunctionName],
) -> None:
    """Refuse the pseudo-function names of a slot that a regime function takes.

    Raises:
        InvalidNameError: Naming every such entry, in name order.
    """
    if errors := tuple(
        f"The regime declares `{slot}`, whose parameters "
        f"live under the pseudo-function name '{entry}' in the params — "
        "this conflicts with a regime function of the same name."
        for entry in in_message_order(entries & taken)
    ):
        raise InvalidNameError(format_messages(errors))


def _certainty_equivalent_entries(
    *, user_regime: UserRegime
) -> frozendict[str, CertaintyEquivalent]:
    """Key the declared certainty equivalents by the params entry they read."""
    declared = user_regime.certainty_equivalent
    if declared is None:
        return frozendict({})
    return frozendict(
        member_slots(
            base="certainty_equivalent",
            declaration=frozendict(declared)
            if isinstance(declared, Mapping)
            else declared,
            members=user_regime.members,
        )
    )


def _runtime_grid_params(
    *,
    taken: frozenset[FunctionName],
    user_regime: UserRegime,
) -> frozendict[FunctionName, frozendict[str, str]]:
    """Return the template entries of runtime-supplied state and action grids."""
    added: dict[FunctionName, frozendict[str, str]] = {}
    for state_name, declaration in user_regime.states.items():
        if isinstance(declaration, Phased) and isinstance(
            declaration.solve, _ContinuousStochasticProcess
        ):
            names = sorted(
                set(declaration.solve.params_to_pass_at_runtime)
                | set(declaration.simulate.params_to_pass_at_runtime)
            )
            if names:
                _fail_if_runtime_grid_shadows_function(
                    taken=taken | frozenset(added),
                    name=state_name,
                    kind="process state",
                )
                added[state_name] = frozendict.fromkeys(names, _float_slot())
            continue
        grid = declaration
        if isinstance(grid, IrregSpacedGrid) and grid.pass_points_at_runtime:
            _fail_if_runtime_grid_shadows_function(
                taken=taken | frozenset(added), name=state_name, kind="state"
            )
            added[state_name] = frozendict({"points": _float_slot("Float1D")})
        elif (
            isinstance(grid, _ContinuousStochasticProcess)
            and grid.params_to_pass_at_runtime
        ):
            _fail_if_runtime_grid_shadows_function(
                taken=taken | frozenset(added),
                name=state_name,
                kind="_ContinuousStochasticProcess state",
            )
            added[state_name] = frozendict.fromkeys(
                grid.params_to_pass_at_runtime, _float_slot()
            )

    for action_name, grid in user_regime.actions.items():
        if isinstance(grid, IrregSpacedGrid) and grid.pass_points_at_runtime:
            _fail_if_runtime_grid_shadows_function(
                taken=taken | frozenset(added), name=action_name, kind="action"
            )
            added[action_name] = frozendict({"points": _float_slot("Float1D")})
    return frozendict(added)


def _fail_if_runtime_grid_shadows_function(
    *,
    taken: frozenset[FunctionName],
    name: str,
    kind: str,
) -> None:
    """Raise if a runtime grid name collides with an existing function name.

    Runtime-supplied state and action grids contribute pseudo-function entries
    to the params template (keyed by the state or action name). Letting such a
    pseudo-function entry shadow a real regime function would silently break
    parameter resolution, so we reject it at template-construction time.

    Args:
        taken: Names of the template entries collected so far.
        name: State or action name being added.
        kind: `"state"` or `"action"`, surfaced in the error message.

    Raises:
        InvalidNameError: If `name` already exists in `taken`.

    """
    if name in taken:
        raise InvalidNameError(
            f"IrregSpacedGrid {kind} '{name}' (with runtime-supplied "
            f"points/params) conflicts with a function of the same name in the regime."
        )


def _callables_in(
    *, value: _CallableSlot, phase: Literal["solve", "simulate"] | None = None
) -> tuple[UserFunction, ...]:
    """Return the callables a regime slot value stands for.

    A law and a regime function accept the same shapes, so one traversal serves
    both and they cannot come to disagree about what is walkable:

    - a plain callable stands for itself;
    - a `Phased` entry is two implementations rather than one, so a caller
      naming a phase gets that variant and a caller naming none gets both;
    - a per-target dict holds one law per target, each walked in turn;
    - `None` masks a model-level entry and stands for no implementation at all,
      so there is no signature to read.

    Args:
        value: A `state_transitions` or `functions` entry.
        phase: Phase whose variant to take from a `Phased` entry. `None` takes
            both, which is what the parameter template wants — it unions the two
            phases' parameters. Anything deciding what a consumer may *read*
            names its phase, since a variant reaching a law in one phase says
            nothing about the other.

    Returns:
        List of the callables it stands for, empty when it stands for none.

    """
    if value is None:
        return ()
    if isinstance(value, Phased):
        if phase == "solve":
            return _callables_in(value=value.solve, phase=phase)
        if phase == "simulate":
            return _callables_in(value=value.simulate, phase=phase)
        return (*_callables_in(value=value.solve), *_callables_in(value=value.simulate))
    if isinstance(value, Mapping) and not isinstance(value, StochasticTransition):
        return tuple(
            callable_
            for member in value.values()  # noqa: MOR002 - all variants contribute to the same validation and dependency sets
            for callable_ in _callables_in(value=member, phase=phase)
        )
    return (cast("UserFunction", value),)


def _function_names_in_transition_role(
    *, user_regime: UserRegime, phase: Literal["solve", "simulate"]
) -> frozenset[str]:
    """Return the names of functions that compute, or feed, a state transition.

    A state transition is the only consumer evaluated where next-period values
    exist, so it and the regime functions feeding it are the only ones that may
    read a `next_<name>`. The regime transition is deliberately absent: it
    selects the target and runs *before* that target's state laws, so a regime
    probability naming a next-period state names something not yet computed.

    Args:
        user_regime: User-form `Regime` instance.
        phase: Phase whose variants are walked. A `Phased` helper feeding a law
            in one phase carries no permission into the other.

    Returns:
        Frozenset of the regime's state-transition function names together with
        every regime function they read, directly or through other regime
        functions.

    """
    # A law binds an argument to a DAG node, so the names to resolve against
    # are the engine's, not the author's.
    functions = user_regime.decomposed_functions
    feeders: set[str] = set()
    frontier = [
        variant
        for law in user_regime.state_transitions.values()  # noqa: MOR002 - dependency traversal accumulates a set of names
        for variant in _callables_in(value=law, phase=phase)
    ]
    frontier.extend(
        output
        for kernels in user_regime.joint_transitions.values()
        for raw in kernels.values()
        for output in _joint_variant_for_phase(raw=raw, phase=phase).outputs.values()
    )
    while frontier:
        func = frontier.pop()
        for arg in dt.create_tree_with_input_types({"_": func}):
            arg_name = tree_path_from_qname(arg)[-1]
            if arg_name in feeders or arg_name not in functions:
                continue
            feeders.add(arg_name)
            frontier.extend(_callables_in(value=functions[arg_name], phase=phase))

    joint_output_names = {
        f"next_{state_name}"
        for kernels in user_regime.joint_transitions.values()
        for raw in kernels.values()
        for state_name in _joint_variant_for_phase(raw=raw, phase=phase).outputs
    }
    return frozenset(
        {f"next_{name}" for name in user_regime.state_transitions}
        | joint_output_names
        | feeders
    )


def _collect_all_functions_for_template(
    *,
    user_regime: UserRegime,
    law: RegimeLaw,
) -> frozendict[FunctionName | TransitionFunctionName, UserFunction | Phased]:
    """Collect all regime functions evaluated on this regime's domain.

    The law runs on the source grid and is collected; a gated edge's callables
    run on its target's grid and are not.

    Unlike `user_regime.get_all_functions(phase=...)` which resolves `Phased`
    entries to a single variant, this returns them as-is so the caller can
    union both variants' parameters. Age markers are already resolved to concrete
    functions upstream, so no marker handling is needed here.
    """
    # The template reads the finalized regime, where `None` masks are
    # already resolved; the filters narrow the type.
    result: dict[FunctionName | TransitionFunctionName, UserFunction | Phased] = {
        name: func
        for name, func in user_regime.decomposed_functions.items()
        if func is not None
    }
    result |= {
        name: func
        for name, func in user_regime.decomposed_constraints.items()
        if func is not None
    }
    # A carried state contributes its `solve` variant as a derived function
    # under the state's name (solve-phase imputation), so its parameters
    # surface in the template. Its law of motion is its regular
    # `state_transitions` entry (keyed `next_<name>`), collected below.
    for name, spec in user_regime.states.items():
        if isinstance(spec, Phased) and callable(spec.solve):
            result[name] = cast("UserFunction", spec.solve)
    if not law.terminal:
        joint_output_names = frozenset(
            output_name
            for kernels in user_regime.joint_transitions.values()
            for raw in kernels.values()
            for joint in _joint_variants(raw)
            for output_name in joint.outputs
        )
        result |= collect_state_transitions(
            states=frozendict(user_regime.states),
            state_transitions=frozendict(
                {
                    state: frozendict(law) if isinstance(law, Mapping) else law
                    for state, law in user_regime.state_transitions.items()
                }
            ),
            joint_output_names=joint_output_names,
        )
        result |= _regime_transition_entries(law.decomposed_transition)
    return frozendict(result)


def _fail_if_a_gated_edge_reads_a_next_name(law: RegimeLaw) -> None:
    """Reject a gate or projection that names a `next_` value directly.

    A gated edge's callables run on the target's grid after the target is
    chosen, where no `next_` value of the source exists. Their other names are
    resolved on the target; a source function that shares a name is not theirs.

    Raises:
        InvalidNameError: If a gated-edge callable has a `next_` argument.

    """
    # Each entry is a plain callable; a `Phased` fallback is keyed once per phase.
    for name, func in _gated_edge_entries(law).items():
        _fail_if_a_next_name_is_read(
            consumer_name=name,
            reserved=_next_names_reachable_from(
                func=func, functions=frozendict(), phase="solve"
            ),
        )


def _gated_edge_entries(law: RegimeLaw) -> frozendict[FunctionName, UserFunction]:
    """Key every gated-edge callable of a regime for the `next_` read check.

    A gated edge is declared with three kinds of user callable, each an ordinary
    DAG function:

    - the `gate` predicate;
    - one projection per state of each route fallback's reference regime, per
      phase when the fallback is `Phased`.

    Every key ends in `__<target>` and is unique per callable; the keys serve
    only to tell the callables apart.

    Args:
        law: The source regime's law, whose gated edges are keyed.

    Returns:
        Dictionary of a per-callable key to the callable, empty for a regime
        declaring no gated edge.

    """
    entries: dict[FunctionName, UserFunction] = {}
    for target_regime_name, edge in law.gated_edges.items():
        entries[qname_from_tree_path((PREDICATE, target_regime_name))] = edge.gate
        for leg_name, leg in edge.legs.items():
            for phase, ref in _fallbacks_by_phase(
                solve=leg.solve_fallback,
                simulate=leg.simulate_fallback,
                is_phased=leg.fallback_is_phased,
            ):
                for state_name, projection in ref.projection.items():
                    key = f"{phase or 'both'}_{ROUTES}_{leg_name}_{state_name}"
                    entries[qname_from_tree_path((key, target_regime_name))] = (
                        projection
                    )
    return frozendict(entries)


def _fallbacks_by_phase(
    *,
    solve: ProjectedRegimeValue,
    simulate: ProjectedRegimeValue,
    is_phased: bool,
) -> tuple[tuple[Literal["solve", "simulate"] | None, ProjectedRegimeValue], ...]:
    """Return a route fallback's references, named by phase when `Phased`.

    A `Phased` fallback is two sets of callables with two parameter sets, one per
    phase; a fallback declaring one reference for both is one set, named by no
    phase.
    """
    if is_phased:
        return (("solve", solve), ("simulate", simulate))
    return ((None, solve),)


def _gated_edge_wired_names(
    *,
    target_state_names: frozenset[StateName],
) -> frozenset[ReferenceName]:
    """Return the names ONE edge's landed callables read that the engine binds.

    A gate predicate and a projection are evaluated on that edge's TARGET regime's
    grid, so the names no user supplies are those of that evaluation, not the
    source's:

    - the target regime's states and the code `<name>_code` of each discrete
      one, which the fold binds from that regime's grids;
    - `period` and `age` of the fold.

    The set is per edge because that is what makes the answer right. A name that
    is engine-bound on one edge — the target's own state, or any state of a
    regime this edge never reaches — is an
    ordinary parameter here, and widening the set to a model-wide union drops it
    from the template, leaving the callable reading a value nothing can supply.

    Args:
        target_state_names: State names declared by that edge's target regime,
            with the code `<name>_code` of each discrete one.

    Returns:
        Set of the names this edge's callables may read without them being
        parameters.

    """
    return frozenset(
        {
            *EDGE_PERIOD_CONTEXT_ARGS,
            *target_state_names,
        }
    )


def _drop_engine_provided_args(
    *,
    name: FunctionName,
    params: frozendict[str, str],
    user_regime: UserRegime,
) -> frozendict[str, str]:
    """Return a function's discovered params without its engine-supplied arguments.

    In a continuation-based (Euler-inversion) regime the inversion function
    `inverse_marginal_utility` receives `marginal_continuation` from the EGM
    kernel (in a regime whose solver reads no continuation, a function of that
    name is ordinary). This must not surface as a user-facing param, so it is
    left out. Gated on the declared continuation demand, not the concrete
    solver type, so every Euler-inversion solver is covered.
    """
    if (
        name == "inverse_marginal_utility"
        and user_regime.solver.required_continuation_keys
    ):
        return frozendict(
            {
                param: annotation
                for param, annotation in params.items()
                if param != "marginal_continuation"
            }
        )
    return params


def _regime_transition_entries(
    transition: DecomposedTransition,
) -> frozendict[TransitionFunctionName, UserFunction | Phased]:
    """Key the regime transition for the read checks.

    The entries let the checks walk what the law reads and keep it out of the
    regime's own template; its parameters live in the edge namespace, at
    `params["edges"][source]` for a coarse law and at
    `params["edges"][source][target]` for a per-target cell
    (`create_edge_params_template`).

    - coarse forms ⇒ one `next_regime` entry
    - a per-target dict ⇒ one `next_regime__<target>` entry per cell
    - `Phased` per-target dicts ⇒ per-cell `Phased` entries, so both phases'
      callables are walked per target; an absent phase contributes none

    """
    if isinstance(transition, Phased) and isinstance(transition.solve, Mapping):
        solve_cells = frozendict(transition.solve)
        simulate_cells = frozendict(transition.simulate)
        return frozendict(
            {
                f"next_regime__{target_regime_name}": Phased(
                    solve=solve_cells.get(target_regime_name),
                    simulate=simulate_cells.get(target_regime_name),
                )
                for target_regime_name in sorted(
                    frozenset(solve_cells) | frozenset(simulate_cells)
                )
            }
        )
    if isinstance(transition, Mapping):
        return frozendict(
            {
                f"next_regime__{target_regime_name}": cell
                for target_regime_name, cell in transition.items()
            }
        )
    return frozendict({"next_regime": cast("UserFunction | Phased", transition)})


def _fail_if_an_argument_names_another_regimes_variable(
    *,
    regime_name: RegimeName | None,
    branches: frozendict[str, RegimeParamsTemplateNode],
    variable_owners: frozendict[ReferenceName, tuple[RegimeName, ...]],
    reader: str | None = None,
    path: tuple[str, ...] = (),
) -> None:
    """Raise if a discovered parameter names another regime's state or action.

    A callable runs on the grid of one regime, where another regime's states and
    actions have no value; the argument would silently become a parameter.

    Args:
        regime_name: The regime on whose grid the callables run.
        branches: Discovered parameters, nested below the path of the callable
            that reads them.
        variable_owners: The regimes declaring each state or action of the model.
        reader: How the error introduces the callable; its qualified name in
            the regime when omitted.
        path: Path of `branches` below the regime's parameters.

    Raises:
        ModelInitializationError: Naming every such argument, depth first in
            name order.

    """
    if errors := _arguments_naming_another_regimes_variable(
        regime_name=regime_name,
        branches=branches,
        variable_owners=variable_owners,
        reader=reader,
        path=path,
    ):
        raise ModelInitializationError(format_messages(errors))


def _arguments_naming_another_regimes_variable(
    *,
    regime_name: RegimeName | None,
    branches: frozendict[str, RegimeParamsTemplateNode],
    variable_owners: frozendict[ReferenceName, tuple[RegimeName, ...]],
    reader: str | None,
    path: tuple[str, ...],
) -> tuple[str, ...]:
    """Name each argument below `path` that is another regime's variable."""
    errors: list[str] = []
    for key in in_message_order(branches):
        node = branches[key]
        if isinstance(node, frozendict):
            errors += _arguments_naming_another_regimes_variable(
                regime_name=regime_name,
                branches=node,
                variable_owners=variable_owners,
                reader=reader,
                path=(*path, key),
            )
            continue
        owners = [
            owner for owner in variable_owners.get(key, ()) if owner != regime_name
        ]
        if not owners:
            continue
        introduction = (
            f"Function '{qname_from_tree_path(path)}' of regime '{regime_name}'"
            if reader is None
            else reader
        )
        stem = key.removesuffix("_code")
        variable = stem if stem in variable_owners else key
        kind = f"the code of '{variable}'" if variable != key else "a state or action"
        errors.append(
            f"{introduction} reads '{key}', {kind} of regime(s) "
            f"{owners} only. It is evaluated on the states and actions of "
            f"'{regime_name}', where '{key}' has no value, so the argument would "
            f"silently become a parameter. Declare '{variable}' in '{regime_name}', or "
            "rename the argument if it is a parameter."
        )
    return tuple(errors)


def _validate_no_shadowing(
    *,
    function_params: frozendict[FunctionName, frozendict[str, str]],
    user_regime: UserRegime,
) -> None:
    """Raise if any discovered parameter shadows a state or action name.

    Raises:
        InvalidNameError: Naming every such function, in name order.
    """
    state_action_names = set(user_regime.states) | set(user_regime.actions)
    if errors := tuple(
        f"Function '{func_name}' has parameter(s) {sorted(shadows)} that "
        f"shadow state/action variable(s) with the same name. Please rename "
        f"the parameter(s) or the state(s)/action(s) to avoid ambiguity."
        for func_name in in_message_order(function_params)
        if (shadows := set(function_params[func_name]) & state_action_names)
    ):
        raise InvalidNameError(format_messages(errors))
