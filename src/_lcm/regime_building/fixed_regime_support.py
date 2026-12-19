"""Remove ordinary regime edges proved to have constant zero probability.

Only construction-time fixed leaves may feed the probability or its ordinary DAG
ancestors. States, actions, time, transition outputs and free parameters make an
edge conditional; no state probes or runtime values narrow the graph.

A removed edge takes every declaration toward its target with it, so the pruned
model, including its validation, is the one an author would write without that
edge:

- per-target state laws and joint kernels toward the target leave unchecked;
  target-cell ownership is validated on the effective graph alone, so every
  live edge keeps its checks;
- a source state whose only authored law was such a kernel gets the empty
  per-target law `{}`: the state is covered and no target cell is produced;
- the states and actions those removed declarations read are recorded only to
  explain an error: pruning removes as much as it can up front, so a variable
  read only across a removed edge is unused, exactly as without that edge.
"""

import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Literal, cast

import jax
import numpy as np
import pandas as pd
from beartype.roar import BeartypeException
from beartype.vale import IsInstance
from dags.tree import qname_from_tree_path
from jax import Array

from _lcm.materialization import DatedGenerationMaterializer
from _lcm.params.edges import EDGES
from _lcm.params.numeric_roles import NumericRole, callable_param_roles
from _lcm.params.processing import (
    cast_params_to_canonical_dtypes,
    find_param_candidates,
)
from _lcm.processes.base import _ContinuousStochasticProcess
from _lcm.regime_building.schedules import (
    CaseLaw,
    PhaseLaw,
    ProbabilityCell,
    RegimeTransitionLaw,
)
from _lcm.regime_law import RegimeLaw, RegimeLaws, bind_regime_law
from _lcm.typing import (
    EconFunctionArg,
    FlatParams,
    FlatRegimeParams,
    HostArray,
    ParamsLeaf,
    QualifiedName,
    RegimeName,
    StateName,
)
from _lcm.utils.functools import is_user_function
from _lcm.utils.namespace import flatten_regime_namespace
from lcm.exceptions import InvalidNameError, PyLCMError, RegimeInitializationError
from lcm.phased import Phased
from lcm.regime import Regime as UserRegime
from lcm.regime import StateTransitionEntry
from lcm.temporal import TimeVarying
from lcm.transition import (
    AgeCaseLaw,
    ByAge,
    JointTransition,
    StochasticTransition,
)
from lcm.typing import ReferenceName, UserFunction, UserParams, UserParamsLeaf

type Side = Literal["solve", "simulate"]
# A joint kernel as a regime declares it toward one target: one kernel for both
# phases, or a `Phased` pair of kernels.
type _JointDeclaration = JointTransition | Phased
# A regime's joint kernels by target and kernel name, as `Regime` holds them: a
# public `Mapping` that the regime freezes on construction.
type _JointDeclarations = Annotated[
    frozendict[RegimeName, frozendict[str, _JointDeclaration]],
    IsInstance[frozendict],
]


# A value flowing through a fixed DAG: a parameter leaf, or whatever a user function
# returns, including Python integers and host NumPy scalars and arrays. Each value
# reaches its consumer as the model's own program hands it on, and host values keep
# their own dtype until the exact-zero decision, so a positive value is never
# rounded to zero first.
type _FixedValue = EconFunctionArg | HostArray | np.generic | int


@dataclass(frozen=True, kw_only=True)
class _RemovedDeclarations:
    """Fixed keys and runtime reads of declarations omitted with their zero edges."""

    consumed: frozenset[str] = frozenset()
    """Supplied flat keys the omitted declarations resolve."""

    reads: frozendict[RegimeName, frozenset[ReferenceName]] = frozendict()
    """Per target, the runtime arguments the omitted declarations read."""

    def __or__(self, other: _RemovedDeclarations) -> _RemovedDeclarations:
        return _RemovedDeclarations(
            consumed=self.consumed | other.consumed,
            reads=self.reads
            | {
                target: self.reads.get(target, frozenset()) | names
                for target, names in other.reads.items()
            },
        )


@dataclass(frozen=True, kw_only=True)
class FixedRegimeSupport:
    """Keep the reduced declarations and exact consumed fixed-key provenance."""

    user_regimes: frozendict[RegimeName, UserRegime]
    """Regimes without the declarations toward removed edges."""

    laws: RegimeLaws
    """Laws with constant-zero ordinary transition cells removed."""

    consumed_param_keys: frozenset[str]
    """Supplied flat keys used to prove a removed cell constant and zero."""

    removed_edge_reads: frozendict[RegimeName, frozendict[str, tuple[RegimeName, ...]]]
    """Per regime, each state or action read by a declaration removed with its
    zero edge, and the targets of those edges; used only in error messages."""


def prune_fixed_regime_support(
    *,
    user_regimes: frozendict[RegimeName, UserRegime],
    laws: RegimeLaws,
    fixed_params: UserParams,
) -> FixedRegimeSupport:
    """Remove exactly zero cells whose entire dependency graph is fixed.

    Per-target state laws toward a target removed from their phase are omitted
    too, and so are joint kernels toward a target removed from both phases. Bare
    laws and source variables remain declared. Fixed keys consumed by removed
    cells retain their provenance for later unknown-key validation.
    """
    fixed_flat = flatten_regime_namespace(fixed_params)
    consumed: set[str] = set()
    result: dict[RegimeName, UserRegime] = {}
    pruned_laws: dict[RegimeName, RegimeLaw] = {}
    removed_edge_reads: dict[RegimeName, frozendict[str, tuple[RegimeName, ...]]] = {}
    for name, regime in user_regimes.items():
        transition, removed, law_keys = _prune_regime_transition(
            regime_name=name,
            regime=regime,
            law=laws[name],
            fixed_flat=fixed_flat,
        )
        consumed.update(law_keys)
        removed_in_both = removed["solve"] & removed["simulate"]
        joint_transitions, omitted = _trim_joint_transitions(
            removed=removed_in_both,
            regime_name=name,
            regime=regime,
            fixed_flat=fixed_flat,
        )
        state_transitions: dict[StateName, StateTransitionEntry] = {}
        for state, law in regime.state_transitions.items():
            state_transitions[state], omitted_by_law = _trim_state_law(
                law=law,
                removed=removed,
                regime_name=name,
                state=state,
                regime=regime,
                fixed_flat=fixed_flat,
            )
            omitted |= omitted_by_law
        consumed.update(omitted.consumed)
        reads = omitted.reads
        # The pruned model equals the edge-free model, in which the author
        # declares these states' laws as empty per-target mappings.
        state_transitions |= dict.fromkeys(
            _states_covered_only_by_removed_joints(
                regime=regime, joint_transitions=joint_transitions
            ),
            frozendict({}),
        )
        variables = set(regime.states) | set(regime.actions)
        removed_edge_reads[name] = frozendict(
            {
                variable: tuple(
                    sorted(target for target, read in reads.items() if variable in read)
                )
                for variable in sorted(
                    variables & {name for read in reads.values() for name in read}
                )
            }
        )
        result[name] = regime.replace(
            state_transitions=state_transitions,
            joint_transitions=joint_transitions,
        )
        pruned_laws[name] = bind_regime_law(
            transition=transition,
            gated_edges=laws[name].gated_edges,
        )
    return FixedRegimeSupport(
        user_regimes=frozendict(result),
        laws=frozendict(pruned_laws),
        consumed_param_keys=frozenset(consumed),
        removed_edge_reads=frozendict(removed_edge_reads),
    )


def _prune_regime_transition(
    *,
    regime_name: RegimeName,
    regime: UserRegime,
    law: RegimeLaw,
    fixed_flat: frozendict[QualifiedName, UserParamsLeaf],
) -> tuple[RegimeTransitionLaw, frozendict[Side, frozenset[str]], frozenset[str]]:
    """Remove zero cells, keeping a joint-lottery edge in both phases or neither.

    A joint kernel is declared once for both phases, so its edge can leave the
    effective graph only where it is removed in both. An edge removed in one
    phase only keeps its zero cell there, which prices it at exactly zero.

    Returns:
        The pruned law, each phase's targets removed at every age, and the fixed
        keys consumed by removed cells.
    """
    protected: frozenset[str] = frozenset()
    while True:
        transition, consumed = _prune_law(
            law=law.transition,
            regime_name=regime_name,
            regime=regime,
            fixed_flat=fixed_flat,
            protected=protected,
        )
        removed: frozendict[Side, frozenset[str]] = frozendict(
            {
                side: _targets(law=law.transition, side=side)
                - _targets(law=transition, side=side)
                for side in ("solve", "simulate")
            }
        )
        one_phase_joint = frozenset(regime.joint_transitions) & (
            removed["solve"] ^ removed["simulate"]
        )
        if not one_phase_joint - protected:
            return transition, removed, consumed
        protected |= one_phase_joint


def _joint_kernels(raw: _JointDeclaration) -> tuple[tuple[Side, JointTransition], ...]:
    """Pair each phase with the joint kernel a declaration uses there."""
    return tuple(
        (side, cast("JointTransition", getattr(raw, side)))
        if isinstance(raw, Phased)
        else (side, raw)
        for side in ("solve", "simulate")
    )


def _states_covered_only_by_removed_joints(
    *, regime: UserRegime, joint_transitions: _JointDeclarations
) -> tuple[StateName, ...]:
    """Source states whose only authored law is a removed joint kernel's output.

    Without the removed edge, an author would declare each of these states with
    the empty per-target law `{}`; pruning gives them exactly that.
    """
    return tuple(
        sorted(
            state
            for state in _joint_outputs(
                frozendict(
                    {
                        target: frozendict(kernels)
                        for target, kernels in regime.joint_transitions.items()
                    }
                )
            )
            - _joint_outputs(joint_transitions)
            if state in regime.states
            and state not in regime.state_transitions
            and not isinstance(regime.states[state], _ContinuousStochasticProcess)
        )
    )


def _joint_outputs(joints: _JointDeclarations) -> frozenset[str]:
    """Every state any kernel of `joints` produces, in either phase."""
    return frozenset(
        output
        for kernels in joints.values()
        for raw in kernels.values()
        for _, kernel in _joint_kernels(raw)
        for output in kernel.outputs
    )


def _trim_joint_transitions(
    *,
    removed: frozenset[str],
    regime_name: RegimeName,
    regime: UserRegime,
    fixed_flat: frozendict[QualifiedName, UserParamsLeaf],
) -> tuple[_JointDeclarations, _RemovedDeclarations]:
    """Omit joint kernels toward targets removed in both phases at every age.

    Returns:
        The retained joint declarations, and the fixed keys and runtime reads of
        the omitted kernels.
    """
    node_names = frozenset(
        kernel_name
        for kernels in regime.joint_transitions.values()
        for kernel_name in kernels
    )
    omitted = _RemovedDeclarations()
    # Sorted, so that the first refusal among the omitted kernels is the same in
    # every process and for every written order.
    for target in sorted(removed & regime.joint_transitions.keys()):
        for kernel_name, raw in sorted(regime.joint_transitions[target].items()):
            for side, kernel in _joint_kernels(raw):
                roles = [
                    ((target, kernel_name, "probabilities"), kernel.probabilities),
                    *(
                        ((target, f"next_{output}"), func)
                        for output, func in sorted(kernel.outputs.items())
                    ),
                ]
                if is_user_function(kernel.support):
                    roles.append(((target, kernel_name, "support"), kernel.support))
                for path, func in roles:
                    keys, reads = _get_declared_fixed_keys(
                        func=func,
                        path=(regime_name, *path),
                        side=side,
                        regime=regime,
                        fixed_flat=fixed_flat,
                        ancestors=(),
                        non_params=node_names,
                    )
                    omitted |= _RemovedDeclarations(
                        consumed=keys, reads=frozendict({target: reads})
                    )
    return frozendict(
        {
            target: frozendict(kernels)
            for target, kernels in regime.joint_transitions.items()
            if target not in removed
        }
    ), omitted


def _prune_law(
    *,
    law: RegimeTransitionLaw,
    regime_name: RegimeName,
    regime: UserRegime,
    fixed_flat: frozendict[QualifiedName, UserParamsLeaf],
    protected: frozenset[str],
) -> tuple[RegimeTransitionLaw, frozenset[str]]:
    if isinstance(law, ByAge):
        consumed: set[str] = set()

        def prune(case: AgeCaseLaw) -> AgeCaseLaw:
            pruned, keys = _prune_case(
                # `ByAge` freezes its cases, so each is a case law.
                law=cast("CaseLaw", case),
                regime_name=regime_name,
                regime=regime,
                fixed_flat=fixed_flat,
                protected=protected,
            )
            consumed.update(keys)
            return pruned

        mapped = law.with_mapped_laws(func=prune)
        return mapped, frozenset(consumed)
    if law is None:
        return None, frozenset()
    return _prune_case(
        law=law,
        regime_name=regime_name,
        regime=regime,
        fixed_flat=fixed_flat,
        protected=protected,
    )


def _prune_case(
    *,
    law: CaseLaw,
    regime_name: RegimeName,
    regime: UserRegime,
    fixed_flat: frozendict[QualifiedName, UserParamsLeaf],
    protected: frozenset[str],
) -> tuple[CaseLaw, frozenset[str]]:
    if isinstance(law, Phased):
        solve_law, solve_keys = _prune_phase(
            law=law.solve,
            side="solve",
            regime_name=regime_name,
            regime=regime,
            fixed_flat=fixed_flat,
            protected=protected,
        )
        simulate_law, simulate_keys = _prune_phase(
            law=law.simulate,
            side="simulate",
            regime_name=regime_name,
            regime=regime,
            fixed_flat=fixed_flat,
            protected=protected,
        )
        return Phased(solve=solve_law, simulate=simulate_law), (
            solve_keys | simulate_keys
        )
    if not isinstance(law, frozendict):
        return law, frozenset()
    # A shared law can read phase-specific helpers, so its structural zeros
    # must be proved independently in each phase.
    solve, solve_keys = _prune_cells(
        law=law,
        side="solve",
        regime_name=regime_name,
        regime=regime,
        fixed_flat=fixed_flat,
        protected=protected,
    )
    simulate, simulate_keys = _prune_cells(
        law=law,
        side="simulate",
        regime_name=regime_name,
        regime=regime,
        fixed_flat=fixed_flat,
        protected=protected,
    )
    return (
        solve if set(solve) == set(simulate) else Phased(solve=solve, simulate=simulate)
    ), solve_keys | simulate_keys


def _prune_phase(
    *,
    law: PhaseLaw,
    side: Side,
    regime_name: RegimeName,
    regime: UserRegime,
    fixed_flat: frozendict[QualifiedName, UserParamsLeaf],
    protected: frozenset[str],
) -> tuple[PhaseLaw, frozenset[str]]:
    if not isinstance(law, frozendict):
        return law, frozenset()
    return _prune_cells(
        law=law,
        side=side,
        regime_name=regime_name,
        regime=regime,
        fixed_flat=fixed_flat,
        protected=protected,
    )


def _prune_cells(
    *,
    law: frozendict[RegimeName, ProbabilityCell],
    side: Side,
    regime_name: RegimeName,
    regime: UserRegime,
    fixed_flat: frozendict[QualifiedName, UserParamsLeaf],
    protected: frozenset[str],
) -> tuple[frozendict[RegimeName, ProbabilityCell], frozenset[str]]:
    """Remove the cells proved exactly zero, and return the keys that proved them."""
    retained: dict[RegimeName, ProbabilityCell] = {}
    removed_keys: set[str] = set()
    for target, cell in law.items():
        evaluated = (
            _evaluate_fixed_function(
                func=cell.func,
                path=(EDGES, regime_name, target),
                side=side,
                regime=regime,
                fixed_flat=fixed_flat,
                ancestors=(),
                materializer=None,
            )[0]
            if isinstance(cell, StochasticTransition) and target not in protected
            else None
        )
        if evaluated is None:
            retained[target] = cell
            continue
        value, keys = evaluated
        scalar = np.asarray(value)
        if (
            scalar.shape != ()
            or scalar.dtype.kind not in "fiu"
            or not np.isfinite(scalar)
        ):
            retained[target] = cell
            continue
        # Exact zero is a structural predicate, never a tolerance comparison.
        if np.array_equal(scalar, np.zeros_like(scalar)):
            removed_keys.update(keys)
        else:
            retained[target] = cell
    if not retained:
        # Keep an invalid zero-mass row available to the ordinary probability
        # validator; it must not become an empty law or a terminal regime.
        return law, frozenset()
    return frozendict(retained), frozenset(removed_keys)


def _evaluate_fixed_function[M: DatedGenerationMaterializer | None](
    *,
    func: UserFunction,
    path: tuple[str, ...],
    side: Side,
    regime: UserRegime,
    fixed_flat: frozendict[QualifiedName, UserParamsLeaf],
    ancestors: tuple[str, ...],
    materializer: M,
) -> tuple[tuple[_FixedValue, frozenset[str]] | None, M]:
    """Evaluate a complete fixed DAG, or retain an unresolved conditional edge.

    The result comes with the owner, which holds what the evaluation placed;
    what a refused evaluation placed is dropped with its error.
    """
    arguments: dict[ReferenceName, _FixedValue] = {}
    keys: set[str] = set()
    roles = callable_param_roles(func)
    for arg_name, parameter in inspect.signature(func).parameters.items():
        if parameter.kind not in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return None, materializer
        if _is_runtime_argument(arg_name=arg_name, regime=regime):
            return None, materializer
        evaluated, materializer = _resolve_fixed_argument(
            arg_name=arg_name,
            role=roles.get(arg_name, NumericRole.AS_GIVEN),
            path=path,
            side=side,
            regime=regime,
            fixed_flat=fixed_flat,
            ancestors=ancestors,
            materializer=materializer,
        )
        if evaluated is None:
            return None, materializer
        arguments[arg_name], argument_keys = evaluated
        keys.update(argument_keys)
    try:
        if materializer is None:
            value = func(**arguments)
        else:
            value, materializer = materializer.with_validation(
                function=func, arguments=frozendict(arguments)
            )
    except BeartypeException, PyLCMError:
        raise
    except jax.errors.JAXTypeError, jax.errors.JAXIndexError:
        # JAX refuses to evaluate the function on its fixed arguments outside a
        # traced program: nothing is proved, so no structural zero is.
        return None, materializer
    except Exception as error:
        msg = (
            f"Evaluating {getattr(func, '__name__', func)!r} at its fixed "
            f"parameters (path {qname_from_tree_path(path)!r}) failed when the "
            "model was built, while checking for a structurally zero transition "
            f"probability ({type(error).__name__}: {error})."
        )
        raise RegimeInitializationError(msg) from error
    if not isinstance(value, Array | np.ndarray | np.generic | float | int):
        # Only a numeric value can prove a structural zero.
        return None, materializer
    # A Python integer or Boolean stays one: the consumer sees what the model's own
    # program gives it, and `_prune_cells` converts only the final probability.
    return (value, frozenset(keys)), materializer


def _resolve_fixed_argument[M: DatedGenerationMaterializer | None](
    *,
    arg_name: ReferenceName,
    role: NumericRole,
    path: tuple[str, ...],
    side: Side,
    regime: UserRegime,
    fixed_flat: frozendict[QualifiedName, UserParamsLeaf],
    ancestors: tuple[str, ...],
    materializer: M,
) -> tuple[tuple[_FixedValue, frozenset[str]] | None, M]:
    """Resolve one argument through its helper DAG or a fixed parameter leaf.

    The value comes with the owner that holds what resolving it placed.

    `path` is the params path of the callable reading the argument: a regime
    function's `(regime, function)`, or a law cell's slot below
    `("edges", regime, target)`. `role` is the argument's numeric role in that
    callable.
    """
    regime_name = path[1] if path[0] == EDGES else path[0]
    helper = regime.functions.get(arg_name)
    if isinstance(helper, Phased):
        helper = helper.solve if side == "solve" else helper.simulate
    if helper is not None:
        if not is_user_function(helper) or arg_name in ancestors:
            return None, materializer
        return _evaluate_fixed_function(
            func=helper,
            path=(regime_name, arg_name),
            side=side,
            regime=regime,
            fixed_flat=fixed_flat,
            ancestors=(*ancestors, arg_name),
            materializer=materializer,
        )
    qname = qname_from_tree_path((*path, arg_name))
    candidates = find_param_candidates(qname=qname, params_flat=fixed_flat)
    if len(candidates) > 1:
        raise InvalidNameError(
            f"Ambiguous parameter specification for {qname!r}. Found values "
            f"at: {candidates}"
        )
    if not candidates:
        return None, materializer
    key = candidates[0]
    # A Series declares coordinate-indexed values; fixed parameters may
    # therefore still vary by age or model state.
    if isinstance(fixed_flat[key], pd.Series | TimeVarying):
        return None, materializer
    leaf, materializer = _canonicalize_fixed_leaf(
        regime_name=regime_name,
        qname=qname,
        value=fixed_flat[key],
        role=role,
        materializer=materializer,
    )
    return (leaf, frozenset((key,))), materializer


def _is_runtime_argument(*, arg_name: ReferenceName, regime: UserRegime) -> bool:
    """Identify leaves whose value depends on a model problem or realization."""
    return (
        arg_name in regime.states
        or arg_name in regime.actions
        or arg_name in regime.derived_categoricals
        or arg_name in {"age", "period", "CE", "utility"}
        or arg_name.startswith("next_")
    )


def _canonicalize_fixed_leaf[M: DatedGenerationMaterializer | None](
    *,
    regime_name: RegimeName,
    qname: QualifiedName,
    value: UserParamsLeaf,
    role: NumericRole,
    materializer: M,
) -> tuple[ParamsLeaf, M]:
    """Apply the parameter dtype boundary before executing a fixed callable.

    The leaf comes with the owner that holds its upload.
    """
    canonical, materializer = cast_params_to_canonical_dtypes(
        flat_params=cast(
            "FlatParams",
            frozendict({regime_name: frozendict({qname: value})}),
        ),
        array_writer=materializer,
        roles=frozendict({qname_from_tree_path((regime_name, qname)): role}),
    )
    # The cast input holds one regime level only, so no edge level comes back.
    return cast("FlatRegimeParams", canonical[regime_name])[qname], materializer


def _targets(*, law: RegimeTransitionLaw, side: Side) -> frozenset[str]:
    """Collect one phase's target names across every age case."""
    if isinstance(law, ByAge):
        return frozenset(
            target
            for case in law.laws
            # `ByAge` freezes its cases, so each is a case law.
            for target in _targets(law=cast("CaseLaw", case), side=side)
        )
    if isinstance(law, Phased):
        return _targets(law=law.solve if side == "solve" else law.simulate, side=side)
    if isinstance(law, frozendict):
        return frozenset(law)
    if isinstance(law, str):
        return frozenset((law,))
    return frozenset(getattr(law, "targets", ()) or ())


def _trim_state_law(
    *,
    law: StateTransitionEntry,
    removed: frozendict[Side, frozenset[str]],
    regime_name: RegimeName,
    state: StateName,
    regime: UserRegime,
    fixed_flat: frozendict[QualifiedName, UserParamsLeaf],
) -> tuple[StateTransitionEntry, _RemovedDeclarations]:
    """Omit explicit laws toward targets removed from the relevant phase.

    Returns:
        The trimmed law, and the fixed keys and runtime reads of the omitted cells.
    """
    variants = (
        (("solve", law.solve), ("simulate", law.simulate))
        if isinstance(law, Phased)
        else (("solve", law), ("simulate", law))
    )
    omitted = _RemovedDeclarations()
    for side, variant in variants:
        omitted |= _record_removed_state_keys(
            law=variant,
            removed=removed[side],
            regime_name=regime_name,
            state=state,
            side=side,
            regime=regime,
            fixed_flat=fixed_flat,
        )
    if isinstance(law, Phased):
        return Phased(
            solve=_trim_state_side(law=law.solve, removed=removed["solve"]),
            simulate=_trim_state_side(law=law.simulate, removed=removed["simulate"]),
        ), omitted
    solve = _trim_state_side(law=law, removed=removed["solve"])
    simulate = _trim_state_side(law=law, removed=removed["simulate"])
    return (
        solve
        if removed["solve"] == removed["simulate"]
        else Phased(solve=solve, simulate=simulate)
    ), omitted


def _trim_state_side(
    *, law: StateTransitionEntry, removed: frozenset[str]
) -> StateTransitionEntry:
    """Keep a bare law, or the explicit target cells still needed in this phase."""
    if isinstance(law, Mapping):
        return frozendict(
            {target: cell for target, cell in law.items() if target not in removed}
        )
    return law


def _record_removed_state_keys(
    *,
    law: StateTransitionEntry,
    removed: frozenset[str],
    regime_name: RegimeName,
    state: StateName,
    side: Side,
    regime: UserRegime,
    fixed_flat: frozendict[QualifiedName, UserParamsLeaf],
) -> _RemovedDeclarations:
    """Return fixed keys and reads of handoff cells omitted with their zero edges."""
    omitted = _RemovedDeclarations()
    if not isinstance(law, Mapping):
        return omitted
    for target in removed & law.keys():
        cell = law[target]
        if is_user_function(cell):
            keys, reads = _get_declared_fixed_keys(
                func=cell,
                path=(regime_name, target, f"next_{state}"),
                side=side,
                regime=regime,
                fixed_flat=fixed_flat,
                ancestors=(),
            )
            omitted |= _RemovedDeclarations(
                consumed=keys, reads=frozendict({target: reads})
            )
    return omitted


def _get_declared_fixed_keys(
    *,
    func: UserFunction,
    path: tuple[str, ...],
    side: Side,
    regime: UserRegime,
    fixed_flat: frozendict[QualifiedName, UserParamsLeaf],
    ancestors: tuple[str, ...],
    non_params: frozenset[str] = frozenset(),
) -> tuple[frozenset[str], frozenset[ReferenceName]]:
    """Resolve supplied fixed leaves without evaluating an omitted handoff law.

    Returns:
        The supplied fixed keys, and the runtime arguments the law or its helpers
        read.
    """
    result: set[str] = set()
    reads: set[ReferenceName] = set()
    roles = callable_param_roles(func)
    for arg_name in inspect.signature(func).parameters:
        if arg_name in non_params:
            continue
        if _is_runtime_argument(arg_name=arg_name, regime=regime):
            reads.add(arg_name)
            continue
        helper = regime.functions.get(arg_name)
        if isinstance(helper, Phased):
            helper = helper.solve if side == "solve" else helper.simulate
        if is_user_function(helper) and arg_name not in ancestors:
            helper_keys, helper_reads = _get_declared_fixed_keys(
                func=helper,
                path=(path[0], arg_name),
                side=side,
                regime=regime,
                fixed_flat=fixed_flat,
                ancestors=(*ancestors, arg_name),
                non_params=non_params,
            )
            result.update(helper_keys)
            reads.update(helper_reads)
        elif helper is None:
            qname = qname_from_tree_path((*path, arg_name))
            candidates = find_param_candidates(qname=qname, params_flat=fixed_flat)
            if len(candidates) > 1:
                raise InvalidNameError(
                    f"Ambiguous parameter specification for {qname!r}. "
                    f"Found values at: {candidates}"
                )
            for candidate in candidates:
                if not isinstance(fixed_flat[candidate], pd.Series):
                    _canonicalize_fixed_leaf(
                        regime_name=path[0],
                        qname=qname,
                        value=fixed_flat[candidate],
                        role=roles.get(arg_name, NumericRole.AS_GIVEN),
                        materializer=None,
                    )
            result.update(candidates)
    return frozenset(result), frozenset(reads)
