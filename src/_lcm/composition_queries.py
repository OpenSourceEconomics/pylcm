"""Bind a regime's composition action to the canonical scalar policy-query decision."""

import hashlib
import inspect
import math
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from itertools import product
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from dags import concatenate_functions, with_signature
from dags.signature import rename_arguments
from dags.tree import qname_from_tree_path

from _lcm.composition_actions import (
    compares_at_optimum,
    composition_action_for_phase,
    composition_action_functions,
    resolved_projection,
)
from _lcm.current_iid import CurrentIIDPlan
from _lcm.engine import Regime
from _lcm.off_grid import clip_projection, projected_grid_rules
from _lcm.outside_values import (
    UnalignedOutsideRead,
    align_outside_read,
    own_value_read,
)
from _lcm.policy_queries import (
    _PHYSICAL_CONTEXTS,
    OutsideValueRead,
    PolicyAnswer,
    QueryKind,
    QueryNode,
    QueryRead,
    _PolicyQueryKernel,
    _QueryChunks,
    build_policy_query_kernel,
    gated_query_targets,
)
from _lcm.query_information import default_chunk_size
from _lcm.regime_building.age_normalization import resolve_periodized_nodes
from _lcm.regime_building.collective import landing_member_index
from _lcm.renegotiation import (
    ClippedDefault,
    FixedNode,
    FixedTransfer,
    RenegotiationQueries,
    TransferQueries,
)
from _lcm.shock_registry import ShockBinding
from _lcm.solution.contract import SolverBuildContext
from _lcm.solution.grid_search import GridSearch
from _lcm.time import landing_step, period_of_step
from _lcm.typing import (
    EconFunctionsMapping,
    PytreeValue,
    QualifiedName,
    QueryKey,
)
from _lcm.utils.containers import by_position, in_message_order, unique_in_order
from _lcm.utils.functools import (
    ComposedProjection,
    NamedOperand,
)
from _lcm.utils.functools import (
    call_with_declared_arguments as _call,
)
from lcm._solver_api.shared_cache import SharedCache
from lcm.composition_actions import (
    CompositionAction,
    Consent,
    MemberName,
    MutualConsent,
    PCOnActions,
    PCOnWeight,
    Transfer,
)
from lcm.exceptions import RegimeInitializationError, UnsupportedOperationError
from lcm.shocks import Discrete, ShockGroupName, ShockName, _fingerprint
from lcm.typing import (
    BoolND,
    FloatND,
    IntND,
    Phase,
    ReferenceName,
    RegimeName,
    StateName,
    UserFunction,
)
lazy from _lcm.model_graph import _composition_action_is_statically_unavailable
lazy from _lcm.query_information import (
    _composition_action_available,
    _frame_shocks,
    stay_read_shocks,
)
lazy from _lcm.regime_building.processing import _rename_params_to_qnames
lazy from _lcm.shock_projection import _law_record, validate_observed_laws

# Whether the solve's composition action graphs mark the outside reads proved aligned.
# Read once per lowering when the model is built; simulation and participation graphs
# never mark them.
_READ_STORED_OUTSIDE_VALUES: bool = True

# Prefix of the operands that hold a regime's own problem at each node of the Pareto
# weight.
_WEIGHT_READ = "_lcm_renegotiate_"

# Whether the solve's enumerated composition action choices evaluate the nodes where the
# composition action is available and one node for all the others
# (`_bind_available_nodes`), instead of every node. Read once per lowering when the
# model is built; simulation and participation graphs always enumerate every node.
_COLLAPSE_UNAVAILABLE_NODES: bool = True


def _predicate(
    *,
    function: Callable[..., PytreeValue],
    operands: frozendict[ReferenceName, PytreeValue],
) -> BoolND:
    """Return a scalar Boolean, without reducing undeclared axes."""
    value = jnp.asarray(_call(function=function, operands=operands))
    if value.shape != ():
        raise ValueError("Composition action availability must be a scalar Boolean.")
    return value


@dataclass(frozen=True, kw_only=True)
class _CompositionReducer:
    """One scalar rule shared by solve and actual agent replay.

    Target values are already evaluated at one common action: of the target's Raw
    problem, or of the formed couple's Participating policy under consent. This
    reducer never maximizes the destination again to manufacture consent.
    """

    kind: QueryKind
    """The source policy problem being answered."""
    members: tuple[MemberName, ...]
    """Canonical source tuple order, or self for a singleton."""
    declaration: CompositionAction | None
    """The regime's composition action in the current phase, or None."""
    targets: frozendict[MemberName, tuple[str, int]]
    """Member to producer operand and destination member index."""
    adjustments: frozendict[MemberName, Callable[..., PytreeValue]]
    """Source-context utility adjustments, evaluated once in each payoff."""
    available: Callable[..., PytreeValue] | None
    """Source-context predicate; None means available."""
    consent_read: tuple[str, str, str, int, int, int] | None
    """Own Raw, counterparty Raw, couple producer and counterparty tuple index.

    Then the member index of the own and of the counterparty Raw value.
    """
    n_actions: int
    """Flattened canonical stay product; the composition action takes the next ID."""
    renegotiation: RenegotiationQueries | None = None
    """Raw policies across a declared discrete state, before applying participation."""
    transfer: TransferQueries | None = None
    """Outside reads at each candidate transfer under mutual consent divorce."""

    def __post_init__(self) -> None:
        """Keep declaration containers immutable and IDs inside their native width."""
        if not 0 < self.n_actions < jnp.iinfo(jnp.int32).max:
            raise RegimeInitializationError(
                "Composition action alternatives must fit stable int32 IDs."
            )

    def operand_order(self) -> tuple[str, ...]:
        """Visit members, consent reads and candidate grids in declaration order.

        Several operands can share a producer, so its ordinal alone cannot
        distinguish their names.
        """
        targets = (
            (self.targets,)
            if self.transfer is None
            else (self.targets, *self.transfer.targets)
        )
        return unique_in_order(
            (
                *(
                    row[member][0]
                    for row in targets
                    for member in self.members
                    if member in row
                ),
                *(() if self.consent_read is None else self.consent_read[:2]),
                *(() if self.renegotiation is None else self.renegotiation.operands),
            )
        )

    def composition_actions(
        self,
    ) -> frozendict[
        int,
        tuple[
            frozendict[MemberName, tuple[str, int]],
            frozendict[MemberName, Callable[..., PytreeValue]],
        ],
    ]:
        """Each composition action ID with its members' reads and adjustments.

        The composition action at the default takes the ID after the stay actions; a
        separation at candidate transfer `k` takes the `k`-th ID after that.
        """
        return frozendict(
            {
                self.n_actions: (self.targets, self.adjustments),
                **(
                    {}
                    if self.transfer is None
                    else {
                        self.n_actions + 1 + index: pair
                        for index, pair in enumerate(
                            zip(
                                self.transfer.targets,
                                self.transfer.adjustments,
                                strict=True,
                            )
                        )
                    }
                ),
            }
        )

    def _payoffs(
        self,
        *,
        operands: frozendict[ReferenceName, PytreeValue],
        targets: frozendict[MemberName, tuple[str, int]] | None = None,
        adjustments: frozendict[MemberName, Callable[..., PytreeValue]] | None = None,
    ) -> tuple[frozendict[str, FloatND], BoolND, frozendict[str, BoolND]]:
        """Each member's outside payoff, by default at the composition action's reads.

        Also returns whether each member's payoff is resolved: true where the
        composition action is not available or the member has no read, else the read's
        status and a payoff that is not NaN.
        """
        targets = self.targets if targets is None else targets
        adjustments = self.adjustments if adjustments is None else adjustments
        declaration = cast("CompositionAction", self.declaration)
        active = (
            jnp.asarray(a=True)
            if self.available is None
            else _predicate(function=self.available, operands=operands)
        )
        resolved = {}
        payoffs = {}
        for member in declaration.destinations:
            if member not in targets:
                payoffs[member] = jnp.asarray(-jnp.inf)
                resolved[member] = jnp.asarray(a=True)
                continue
            key, index = targets[member]
            answer = cast("PolicyAnswer", operands[key])
            value = answer[0][index]
            if member in adjustments:
                adjustment = jnp.where(
                    active,
                    cast(
                        "FloatND",
                        _call(function=adjustments[member], operands=operands),
                    ),
                    0.0,
                )
                if adjustment.shape != ():
                    raise ValueError(
                        "Composition action utility adjustment must be scalar."
                    )
                value = value + adjustment
            payoffs[member] = value
            resolved[member] = ~active | (answer[3] & ~jnp.isnan(value))
        return frozendict(payoffs), active, frozendict(resolved)

    def keep(self, **operands: PytreeValue) -> BoolND:
        """Apply built-in dissolution thresholds before the common stay argmax.

        A member is willing to stay when its stay value is above its composition action
        payoff, or equal to it when the rule's `tie` is `"stay"`, and always where its
        destination has no feasible action (`_undefined`).
        """
        rule = None if self.declaration is None else self.declaration.rule
        if not isinstance(rule, PCOnActions):
            return jnp.asarray(a=True)
        q = cast("FloatND", operands["q"])
        frozen = frozendict(operands)
        payoffs, active, _ = self._payoffs(operands=frozen)
        threshold = jnp.stack(tuple(payoffs[member] for member in self.members))
        comparisons = q >= threshold if rule.tie == "stay" else q > threshold
        return ~active | jnp.all(comparisons | self._undefined(operands=frozen))

    def _undefined(
        self,
        *,
        operands: frozendict[ReferenceName, PytreeValue],
    ) -> BoolND:
        """Mark each member whose destination has no feasible action.

        Such a member's value of the outside option is `-inf`. It accepts every
        feasible stay action, whatever the rule's `tie`.
        """
        return jnp.stack(
            tuple(
                member in self.targets
                and ~cast("PolicyAnswer", operands[self.targets[member][0]])[2]
                for member in self.members
            )
        )

    def __call__(self, **operands: PytreeValue) -> PolicyAnswer:
        """Route weak dissolution or strict consent, preserving common tuple/ID."""
        stay = cast("PolicyAnswer", operands["answer"])
        frozen = frozendict(operands)
        payoffs, active, resolved = self._payoffs(operands=frozen)
        valid = jnp.all(jnp.stack((*resolved.values(), stay[3])))  # noqa: MOR003 - reduced by `jnp.all`, order-free
        if self.renegotiation is not None:
            return self._renegotiated(
                operands=frozen, payoffs=payoffs, active=active, valid=valid
            )
        if compares_at_optimum(cast("CompositionAction", self.declaration).rule):
            return self._at_optimum(
                operands=frozen, payoffs=payoffs, active=active, valid=valid
            )
        eligible, integrity = self._eligible(
            operands=frozen, payoffs=payoffs, active=active
        )
        move = eligible & (self.kind is QueryKind.FULL)
        if not isinstance(cast("CompositionAction", self.declaration).rule, Consent):
            move &= ~stay[2]
        value = jnp.stack(tuple(payoffs[member] for member in self.members))
        return (
            jnp.where(move, value, stay[0]),
            jnp.where(move, self.n_actions, stay[1]).astype(jnp.int32),
            stay[2] | move,
            valid & integrity,
            stay[4],
        )

    def _renegotiated(
        self,
        *,
        operands: frozendict[ReferenceName, PytreeValue],
        payoffs: frozendict[str, FloatND],
        active: BoolND,
        valid: BoolND,
    ) -> PolicyAnswer:
        adjustment = cast("RenegotiationQueries", self.renegotiation)
        outside = jnp.stack(tuple(payoffs[member] for member in self.members))
        index, kept = adjustment.select(
            arguments=operands,
            outside=outside,
            undefined=self._undefined(operands=operands),
            active=active,
        )
        raw = tuple(
            cast("PolicyAnswer", operands[name]) for name in adjustment.operands
        )
        value = jnp.stack(tuple(answer[0] for answer in raw))[index]
        action = jnp.stack(tuple(answer[1] for answer in raw))[index]
        eligible, integrity = self._eligible(
            operands=operands, payoffs=payoffs, active=active
        )
        move = eligible & ~kept & (self.kind is QueryKind.FULL)
        return (
            jnp.where(move, outside, jnp.where(kept, value, -jnp.inf)),
            jnp.where(move, self.n_actions, jnp.where(kept, action, -1)).astype(
                jnp.int32
            ),
            kept | move,
            valid & integrity & jnp.all(jnp.stack(tuple(answer[3] for answer in raw))),
            cast("PolicyAnswer", operands["answer"])[4],
        )

    def _at_optimum(
        self,
        *,
        operands: frozendict[ReferenceName, PytreeValue],
        payoffs: frozendict[str, FloatND],
        active: BoolND,
        valid: BoolND,
    ) -> PolicyAnswer:
        """Compare each member's value at the optimum with its outside option.

        The stay answer is the optimum of the Pareto-weighted objective, since `keep`
        masks no action. A member is willing to stay when that value is above the
        value of its outside option, or equal to it when the rule's `tie` is `"stay"`.
        No feasible action leaves every member unwilling. Under a transfer, the values
        of the outside options are those at the default transfer. A pair in which
        exactly one member refuses separates at the candidate the transfer selects,
        under that candidate's composition action ID. The value of the outside option
        at a candidate must be resolved only where the selection reads it.
        """
        stay = cast("PolicyAnswer", operands["answer"])
        rule = cast(
            "PCOnActions | PCOnWeight | MutualConsent",
            cast("CompositionAction", self.declaration).rule,
        )
        inside = stay[0]
        outside = jnp.stack(tuple(payoffs[member] for member in self.members))
        willing = (
            (inside >= outside if rule.tie == "stay" else inside > outside)
            | self._undefined(operands=operands)
        ) & stay[2]
        stays = (
            jnp.any(willing) if isinstance(rule, MutualConsent) else jnp.all(willing)
        )
        identifier = jnp.asarray(self.n_actions)
        settles = jnp.asarray(a=False)
        eligible, integrity = self._eligible(
            operands=operands, payoffs=payoffs, active=active
        )
        if self.transfer is not None:
            candidates = tuple(
                self._payoffs(operands=operands, targets=targets, adjustments=paid)
                for targets, paid in zip(
                    self.transfer.targets, self.transfer.adjustments, strict=True
                )
            )
            # Row 0 is the default and row `1 + k` candidate `k`, so a row's composition
            # action ID is `n_actions` plus its index.
            settled = jnp.stack(
                (
                    outside,
                    *(
                        jnp.stack(tuple(payoff[member] for member in self.members))
                        for payoff, _, _ in candidates
                    ),
                )
            )
            nearest, settles, decided = self.transfer.select(
                inside=inside,
                willing=willing,
                outside=settled,
                resolved=jnp.stack(
                    tuple(
                        jnp.stack(tuple(checked[member] for member in self.members))
                        for _, _, checked in candidates
                    )
                ),
                supported=jnp.stack(
                    (
                        eligible,
                        *(
                            jnp.all(
                                jnp.stack(
                                    tuple(
                                        cast("PolicyAnswer", operands[key])[2]
                                        for member in self.members
                                        if member in targets
                                        for key, _ in (targets[member],)
                                    )
                                )
                            )
                            for targets in self.transfer.targets
                        ),
                    )
                ),
                default=cast(
                    "FloatND",
                    _call(function=self.transfer.default, operands=operands),
                ),
            )
            settles &= active
            valid &= decided
            outside = jnp.where(settles, settled[nearest], outside)
            identifier = jnp.where(settles, self.n_actions + nearest, identifier)
        kept = jnp.where(active, stays & ~settles, stay[2])
        move = (settles | (eligible & ~kept)) & (self.kind is QueryKind.FULL)
        value = jnp.where(move, outside, jnp.where(kept, inside, -jnp.inf))
        return (
            value,
            jnp.where(move, identifier, jnp.where(kept, stay[1], -1)).astype(jnp.int32),
            kept | move,
            valid & integrity,
            stay[4],
        )

    def updated_state(self, **operands: PytreeValue) -> FloatND | IntND:
        """Carry the selected stay coordinate alongside its action and value."""
        adjustment = cast("RenegotiationQueries", self.renegotiation)
        frozen = frozendict(operands)
        payoffs, active, _ = self._payoffs(operands=frozen)
        index, kept = adjustment.select(
            arguments=frozen,
            outside=jnp.stack(tuple(payoffs[member] for member in self.members)),
            undefined=self._undefined(operands=frozen),
            active=active,
        )
        return jnp.where(kept, index, cast("IntND", operands[adjustment.state]))

    def _eligible(
        self,
        *,
        operands: frozendict[ReferenceName, PytreeValue],
        payoffs: frozendict[str, FloatND],
        active: BoolND,
    ) -> tuple[BoolND, BoolND]:
        """Share composition action support and strict common-policy consent."""
        if isinstance(cast("CompositionAction", self.declaration).rule, Consent):
            if self.consent_read is None:
                return jnp.asarray(a=False), jnp.asarray(a=True)
            own_key, other_key, couple_key, other_index, own_raw, other_raw = (
                self.consent_read
            )
            own = cast("PolicyAnswer", operands[own_key])
            other = cast("PolicyAnswer", operands[other_key])
            couple = cast("PolicyAnswer", operands[couple_key])
            other_value = couple[0][other_index]
            own_value = own[0][own_raw]
            other_single = other[0][other_raw]
            return (
                active
                & couple[2]
                & (payoffs["self"] > own_value)
                & (other_value > other_single),
                ~active | (own[3] & other[3] & couple[3]),
            )
        support = jnp.all(
            jnp.stack(
                tuple(
                    cast("PolicyAnswer", operands[operand])[2]
                    for member in self.members
                    if member in self.targets
                    for operand, _ in (self.targets[member],)
                )
                or (jnp.asarray(a=False),)
            )
        )
        return active & support, jnp.asarray(a=True)


def bind_composition_reducer(
    *,
    reducer: _CompositionReducer,
    operand_names: tuple[str, ...],
) -> tuple[Callable[..., BoolND], Callable[..., PolicyAnswer]]:
    """Expose explicit native signatures instead of free parameter inference."""
    return (
        with_signature(
            reducer.keep,
            args=["q", *operand_names],
            enforce=False,
        ),
        with_signature(
            reducer, args=["q", "feasible", "answer", *operand_names], enforce=False
        ),
    )


def _compose(
    *,
    projection: frozendict[StateName, Callable[..., PytreeValue]],
    function: Callable[..., PytreeValue],
    source: ReferenceName,
    physical_names: frozenset[str] = frozenset(),
) -> Callable[..., PytreeValue]:
    parameters = inspect.signature(function).parameters
    projection = frozendict(
        {name: projection[name] for name in parameters if name in projection}
    )
    physical_reads = physical_names & inspect.signature(function).parameters.keys()
    names = unique_in_order(
        (
            *(
                name
                for parameter in parameters
                if parameter in projection
                for name in inspect.signature(projection[parameter]).parameters
            ),
            *((_PHYSICAL_CONTEXTS,) if physical_reads else ()),
            *(
                name
                for name in inspect.signature(function).parameters  # noqa: MOR002 - explicit signature order
                if name not in projection and name not in physical_names
            ),
        )
    )
    return with_signature(
        ComposedProjection(
            projection=projection,
            function=function,
            source=source,
            context_argument=_PHYSICAL_CONTEXTS,
        ),
        args=list(names),
        enforce=False,
    )


@dataclass(frozen=True, kw_only=True)
class _Available:
    """Conjoin ancestor availability before materializing the benchmark."""

    predicates: tuple[Callable[..., PytreeValue], ...]

    def __call__(self, **operands: PytreeValue) -> BoolND:
        active = jnp.asarray(a=True)
        frozen = frozendict(operands)
        for predicate in self.predicates:
            active &= _predicate(function=predicate, operands=frozen)
        return active


def _guard(
    predicates: tuple[Callable[..., PytreeValue], ...],
) -> Callable[..., BoolND] | None:
    if not predicates:
        return None
    names = unique_in_order(
        tuple(
            name
            for helper in predicates
            for name in inspect.signature(helper).parameters
        )
    )
    return with_signature(
        _Available(predicates=predicates), args=list(names), enforce=False
    )


# A bound callable and what identifies it (see `_projection_identity`).
type _DeclaredCallable = tuple[Callable[..., PytreeValue], Hashable]


@dataclass(frozen=True, kw_only=True)
class _BoundGraph:
    """A bound part of a query graph: its nodes, bound callables and outside reads.

    Each binding method returns the part it binds, and its caller joins the parts in
    the order it binds them. A read reserves its ordinal before it binds its own reads,
    which take the following ordinals; `n_keys` counts the ordinals a part reserves.
    """

    nodes: frozendict[QueryKey, QueryNode] = frozendict()
    """The nodes in the order they are finished: each after the reads it consumes."""
    declared: frozendict[int, _DeclaredCallable] = frozendict()
    """Each callable the binding created, by its id, with what identifies it: the
    owner, the model's own function and the parameters it reads (see
    `_projection_identity`). A model function bound unchanged is not declared: it
    reads nothing of its owner and identifies itself, so one function bound for two
    owners has one identity, and each id here belongs to exactly one binding."""
    outside_reads: frozendict[str, tuple[RegimeName, str]] = frozendict()
    """Reads of a destination's problem: the deciding source and the member priced.

    The destinations of every composition action that needs no consent, at any
    depth, and the counterparty of a formation by consent. A consent destination and
    the reads of the source's own problem are not outside reads.
    """
    n_keys: int = 0
    """The number of ordinals reserved, including those of landing reads."""

    def joined(self, other: _BoundGraph) -> _BoundGraph:
        """This part followed by `other`, which must reserve the following ordinals."""
        if (
            (self.nodes.keys() & other.nodes.keys())
            or (self.declared.keys() & other.declared.keys())
            or (self.outside_reads.keys() & other.outside_reads.keys())
        ):
            raise ValueError("Two parts of a query graph bind the same entry.")
        return _BoundGraph(
            nodes=self.nodes | other.nodes,
            declared=self.declared | other.declared,
            outside_reads=self.outside_reads | other.outside_reads,
            n_keys=self.n_keys + other.n_keys,
        )


@dataclass(frozen=True, kw_only=True)
class _QueryGraphBuilder:
    """Expand one call-local public policy graph into canonical typed nodes."""

    contexts: frozendict[RegimeName, SolverBuildContext]
    """All actual phase/period action problems."""
    canonical_regimes: frozendict[RegimeName, Regime]
    """Parameter namespaces and fixed operands with their real owners."""
    period: int
    """Exact current computational period."""
    phase: Phase
    """Actual law/projection phase."""
    aliases: frozendict[tuple[RegimeName, QualifiedName], ReferenceName]
    """Collision-safe native names for source-owned parameter paths."""
    operand_paths: frozendict[ReferenceName, tuple[RegimeName, QualifiedName]]
    """Inverse address map consumed by canonical argument builders."""

    def bound(
        self,
        *,
        owner: RegimeName,
        path: tuple[str, ...],
        function: Callable[..., PytreeValue],
    ) -> tuple[Callable[..., PytreeValue], _BoundGraph]:
        """Reuse the phase helper DAG and its exact public parameter namespace.

        Returns the bound callable and the part of the graph that declares it, empty
        when the model's function is bound unchanged (see `_BoundGraph.declared`).
        """
        context = self.contexts[owner]
        functions = cast(
            "EconFunctionsMapping",
            resolve_periodized_nodes(mapping=context.functions, period=self.period),
        )
        # A projection returns one state value. Preserve the identity of a
        # leaf function so that it does not capture an unrelated helper DAG.
        renamed = _rename_params_to_qnames(
            func=cast("UserFunction", function),
            regime_params_template=self.canonical_regimes[owner].regime_params_template,
            param_key=qname_from_tree_path(path),
        )
        # State-only projections need no generated DAG or its captured callbacks.
        combined = renamed
        if not inspect.isfunction(renamed) or (
            inspect.signature(renamed).parameters.keys()
            & (functions.keys() | {"_lcm_composition_result"})
        ):
            combined = concatenate_functions(
                functions={**functions, "_lcm_composition_result": renamed},
                targets="_lcm_composition_result",
                enforce_signature=False,
                set_annotations=True,
            )
        mapper = {
            name: self.aliases[owner, name]
            for name in inspect.signature(combined).parameters
            if (owner, name) in self.aliases
        }
        result = rename_arguments(combined, mapper=mapper) if mapper else combined
        if result is function:
            return result, _BoundGraph()
        return result, _BoundGraph(
            declared=frozendict(
                {id(result): (result, (owner, function, frozenset(mapper)))}
            )
        )

    def _ordered_helpers(
        self,
        *,
        owner: RegimeName,
        declaration: CompositionAction | None,
        functions: frozendict[tuple[str, ...], Callable[..., PytreeValue]],
    ) -> tuple[Callable[..., PytreeValue], ...]:
        """Bind the reducer signature by member and destination state axes."""
        if declaration is None:
            return ()
        prefix = ("composition_action",)
        paths = [(*prefix, "available")]
        for member in self.contexts[owner].members:
            destination = declaration.destinations[member]
            base = (*prefix, "destinations", member)
            paths.append((*base, "utility_adjustment"))
            paths.extend(
                (*base, "projection", state)
                for state in self.contexts[
                    destination.regime
                ].state_action_space.state_names
            )
        if isinstance(declaration.rule, Consent):
            target = declaration.rule.counterparty.regime
            paths.extend(
                (*prefix, "counterparty", "projection", state)
                for state in self.contexts[target].state_action_space.state_names
            )
        paths.append((*prefix, "transfer", "default"))
        if functions.keys() - set(paths):
            raise ValueError("A composition helper has no declared operand position.")
        return tuple(functions[path] for path in paths if path in functions)

    def make(
        self,
        *,
        kind: QueryKind,
        owner: RegimeName,
        projection: frozendict[StateName, Callable[..., PytreeValue]],
        guards: tuple[Callable[..., PytreeValue], ...],
        ancestry: tuple[tuple[QueryKind, str], ...],
        role: str = "",
        ancestors: tuple[str, ...] = (),
        price_information: frozenset[str] = frozenset(),
        source_projection: frozendict[StateName, Callable[..., PytreeValue]]
        | None = None,
        composition_action_source: RegimeName | None = None,
        ordinal: int,
    ) -> tuple[str, _BoundGraph]:
        """Bind a demanded typed read and reject genuine recursive policy cycles.

        The read takes `ordinal`, and the reads it consumes take the following ones.
        Returns its key and the part of the graph it binds: the nodes of the reads it
        consumes, then its own.

        With `composition_action_source`, the read is the landing of that regime's
        composition action, and each projected state follows its destination grid's
        `off_grid` rule in this period (`ProjectedGridRule`).
        """
        if kind not in {QueryKind.RAW, QueryKind.PARTICIPATING, QueryKind.FULL}:
            raise ValueError(
                "The policy graph builder requires Raw, Participating or Full."
            )
        if (kind, owner) in ancestry:
            raise ValueError(f"Policy query cycle: {(*ancestry, (kind, owner))!r}")
        context = self.contexts[owner]
        # A regime of a later stage of the period is read at its occurrence.
        occurrence = landing_step(ages=context.ages, step=self.period - 1, target=owner)
        if occurrence == self.period and self.period not in context.Q_and_F_functions:
            raise ValueError(
                f"Destination {owner!r} has no active policy at period "
                f"{period_of_step(ages=context.ages, step=self.period)}."
            )
        key = f"query_{ordinal}"
        axes = self.canonical_regimes[owner].solution.period_state_axes
        grid_rules = (
            ()
            if composition_action_source is None
            else projected_grid_rules(
                source=composition_action_source,
                target=owner,
                states=tuple(
                    name
                    for name in context.state_action_space.state_names
                    if name in projection
                ),
                grids=context.grids,
                nodes=frozendict(
                    {
                        **context.state_action_space.states,
                        **({} if axes is None else axes.get(occurrence, {})),
                    }
                ),
            )
        )
        projection = clip_projection(projection=projection, rules=grid_rules)
        read_projection = projection
        source = read_projection if source_projection is None else source_projection
        if occurrence != self.period:
            # Only the landing feasibility check uses the destination's draw.
            # The source's policy query must have no information about that draw.
            plan = context.current_iid_plans.get(occurrence)
            context = replace(
                context,
                current_iid_plans=frozendict(
                    {} if plan is None else {occurrence: plan}
                ),
            )
            node = QueryNode(
                ordinal=ordinal,
                read=QueryRead(
                    kind=kind,
                    target=owner,
                    phase=self.phase,
                    period=self.period,
                    role=role,
                    projection=read_projection,
                    state_inputs=frozenset(context.state_action_space.state_names),
                    physical_inputs=frozenset(),
                    operand_paths=frozendict(
                        {
                            name: path
                            for name, path in self.operand_paths.items()
                            if any(
                                name in inspect.signature(function).parameters
                                for function in (*projection.values(), *guards)
                            )
                        }
                    ),
                    policy_information=frozenset(),
                    price_information=price_information,
                ),
                context=context,
                available=_guard(guards),
                ancestors=ancestors,
                source_projection=source,
                grid_rules=grid_rules,
                landing=occurrence,
            )
            return key, _BoundGraph(nodes=frozendict({key: node}), n_keys=1)
        declaration = composition_action_for_phase(
            declaration=context.user_regimes_at(period=self.period)[
                owner
            ].composition_action,
            phase=self.phase,
        )
        if kind is QueryKind.RAW or (
            kind is QueryKind.PARTICIPATING
            and declaration is not None
            and isinstance(declaration.rule, Consent)
        ):
            declaration = None
        inactive = (
            declaration is not None
            and _composition_action_is_statically_unavailable(
                predicate=declaration.available, period=self.period, ages=context.ages
            )
        )
        # Only the solved occupant draws; simulation realises its shocks.
        rule = (
            declaration.nodes
            if declaration is not None
            and not inactive
            and kind is QueryKind.FULL
            and not ancestors
            and self.phase == "solve"
            else None
        )
        bindings = frozendict(
            {
                path: self.bound(owner=owner, path=path, function=function)
                for path, function in composition_action_functions(
                    declaration=declaration, phase=self.phase
                ).items()
                if not inactive or path[-1] == "available"
            }
        )
        functions = frozendict(
            {path: function for path, (function, _) in bindings.items()}
        )
        own = _BoundGraph(n_keys=1)
        for _, part in bindings.values():
            own = own.joined(part)
        physical_names = {
            shock
            for candidate in self.contexts.values()
            for plan in candidate.current_iid_plans.values()
            if plan is not None
            for shock in plan.physical_names
        }
        physical_inputs = frozenset(
            physical_names
            & {
                name
                for function in (
                    context.Q_and_F_functions[self.period],
                    *functions.values(),
                )
                for name in inspect.signature(function).parameters
            }
        )
        policy_information = physical_inputs | frozenset(
            () if declaration is None or inactive else declaration.observes
        )
        current_plan = context.current_iid_plans.get(self.period)
        if current_plan is not None:
            demanded = tuple(
                item
                for item in current_plan.bindings
                if policy_information & item[1].group.shocks.keys()
            )
            plan = (
                None
                if not demanded
                else CurrentIIDPlan(
                    bindings=demanded,
                    indices=jnp.asarray(
                        tuple(
                            product(
                                *(range(nodes.weights.size) for _, _, nodes in demanded)
                            )
                        ),
                        dtype=jnp.int32,
                    ),
                )
            )
            context = replace(
                context, current_iid_plans=frozendict({self.period: plan})
            )
        inputs, reducer, consumed = self._expand_composition_action(
            kind=kind,
            owner=owner,
            projection=projection,
            guards=guards,
            ancestry=(*ancestry, (kind, owner)),
            declaration=declaration,
            functions=functions,
            source_key=key,
            ancestors=(*ancestors, key),
            policy_information=policy_information,
            ordinal=ordinal + 1,
        )
        helpers = (
            *(
                projection[state]
                for state in context.state_action_space.state_names
                if state in projection
            ),
            *guards,
            *self._ordered_helpers(
                owner=owner, declaration=declaration, functions=functions
            ),
        )
        needed_aliases = unique_in_order(
            tuple(
                name
                for function in helpers
                for name in inspect.signature(function).parameters
                if name in self.operand_paths
            )
        )
        operand_paths = {
            name: path
            for name, path in self.operand_paths.items()
            if name in needed_aliases
        }
        input_order = reducer.operand_order()
        if frozenset(input_order) != inputs.keys():
            raise RegimeInitializationError(
                "Composition reads disagree with the declared operands."
            )
        names = unique_in_order(
            (
                *input_order,
                *needed_aliases,
                *context.state_action_space.state_names,
                *context.state_action_space.action_names,
                *(
                    name
                    for function in (context.Q_and_F_functions[self.period], *helpers)
                    for name in inspect.signature(function).parameters
                    if name in physical_inputs
                ),
                _PHYSICAL_CONTEXTS,
                "period",
                "age",
            )
        )
        keep, decide = bind_composition_reducer(reducer=reducer, operand_names=names)
        actions = frozendict() if declaration is None else reducer.composition_actions()
        node = QueryNode(
            ordinal=ordinal,
            read=QueryRead(
                kind=kind,
                target=owner,
                phase=self.phase,
                period=self.period,
                role=role,
                projection=read_projection,
                state_inputs=frozenset(context.state_action_space.state_names),
                physical_inputs=physical_inputs,
                operand_paths=frozendict(operand_paths),
                policy_information=policy_information,
                price_information=price_information,
            ),
            context=context,
            inputs=frozendict(inputs),
            input_order=input_order,
            own_raw=(
                None
                if reducer.consent_read is None
                else inputs[reducer.consent_read[0]]
            ),
            participation=None if declaration is None else keep,
            decision=None if declaration is None else decide,
            state_updates=frozendict(
                {}
                if reducer.renegotiation is None
                else {
                    reducer.renegotiation.state: with_signature(
                        reducer.updated_state, args=list(names), enforce=False
                    )
                }
            ),
            gated_channels=frozendict(
                {
                    target: tuple(
                        index
                        for index, _ in enumerate(self.contexts[target].members)
                        if any(
                            landing_member_index(
                                members=self.contexts[target].members,
                                role=route.target_member,
                            )
                            == index
                            for route in context.laws[owner]
                            .gated_edges[target]
                            .legs.values()
                        )
                    )
                    for target in gated_query_targets(
                        context=context, period=self.period
                    )
                }
            ),
            available=_guard(guards),
            ancestors=ancestors,
            source_projection=source,
            composition_action_targets=frozendict(
                {
                    identifier: frozendict(
                        {
                            member: inputs[operand]
                            for member, (operand, _) in targets.items()
                        }
                    )
                    for identifier, (targets, _) in actions.items()
                }
            ),
            composition_action_adjustments=frozendict(
                {
                    identifier: frozendict(adjustments)
                    for identifier, (_, adjustments) in actions.items()
                }
            ),
            sample=None if rule is None else (rule, ()),
            composition_action_availability=reducer.available,
            grid_rules=grid_rules,
        )
        return key, own.joined(consumed).joined(
            _BoundGraph(nodes=frozendict({key: node}))
        )

    def _expand_composition_action(
        self,
        *,
        kind: QueryKind,
        owner: RegimeName,
        projection: frozendict[StateName, Callable[..., PytreeValue]],
        guards: tuple[Callable[..., PytreeValue], ...],
        ancestry: tuple[tuple[QueryKind, str], ...],
        declaration: CompositionAction | None,
        functions: frozendict[tuple[str, ...], Callable[..., PytreeValue]],
        source_key: str,
        ancestors: tuple[str, ...],
        policy_information: frozenset[str],
        ordinal: int,
    ) -> tuple[frozendict[str, str], _CompositionReducer, _BoundGraph]:
        """Expand only declared benchmarks and consent Raw reads.

        The reads take ordinals from `ordinal` on; returns the part of the graph they
        bind as the last item.
        """
        context = self.contexts[owner]
        current_plan = context.current_iid_plans.get(self.period)
        physical_names = (
            frozenset() if current_plan is None else current_plan.physical_names
        )
        inputs: frozendict[str, str] = frozendict()
        targets: frozendict[MemberName, tuple[str, int]] = frozendict()
        adjustments: frozendict[MemberName, Callable[..., PytreeValue]] = frozendict()
        consent_read = None
        predicate = None
        renegotiation = None
        transfer_queries = None
        consumed = _BoundGraph()
        if declaration is not None:
            predicate = functions.get(("composition_action", "available"))
            child_guards = guards + (
                ()
                if predicate is None
                else (
                    _compose(
                        projection=projection,
                        function=predicate,
                        source=source_key,
                        physical_names=physical_names,
                    ),
                )
            )
            if not _composition_action_is_statically_unavailable(
                predicate=declaration.available,
                period=self.period,
                ages=context.ages,
            ):
                transfer = (
                    declaration.rule.transfer
                    if isinstance(declaration.rule, MutualConsent)
                    else None
                )
                default = (
                    None
                    if transfer is None
                    else self._transfer_default(
                        transfer=transfer, declaration=declaration, functions=functions
                    )
                )
                inputs, targets, adjustments, consent_read, consumed = (
                    self._composition_action_reads(
                        owner=owner,
                        declaration=declaration,
                        projection=projection
                        if transfer is None or default is None
                        else projection
                        | {
                            transfer.name: _compose(
                                projection=projection,
                                function=default,
                                source=source_key,
                                physical_names=physical_names,
                            ),
                        },
                        guards=child_guards,
                        ancestry=ancestry,
                        functions=functions,
                        source_key=source_key,
                        ancestors=ancestors,
                        policy_information=policy_information,
                        physical_names=physical_names,
                        ordinal=ordinal,
                    )
                )
                if transfer is not None and default is not None:
                    settled, adjustments, transfer_queries, transferred = (
                        self._transfer_reads(
                            transfer=transfer,
                            favoured=context.members.index(transfer.increasing_favours),
                            default=default,
                            targets=targets,
                            adjustments=adjustments,
                            owner=owner,
                            declaration=declaration,
                            projection=projection,
                            guards=child_guards,
                            ancestry=ancestry,
                            functions=functions,
                            source_key=source_key,
                            ancestors=ancestors,
                            policy_information=policy_information,
                            physical_names=physical_names,
                            ordinal=ordinal + consumed.n_keys,
                        )
                    )
                    inputs |= settled
                    consumed = consumed.joined(transferred)
                if (
                    isinstance(declaration.rule, PCOnWeight)
                    and declaration.rule.state is not None
                ):
                    state = declaration.rule.state
                    nodes = context.state_action_space.states[state]
                    names = tuple(
                        f"{_WEIGHT_READ}{index}" for index in range(nodes.size)
                    )
                    for index, operand in enumerate(names):
                        read, part = self.make(
                            kind=QueryKind.RAW,
                            owner=owner,
                            projection=projection | {state: FixedNode(value=index)},
                            guards=guards,
                            ancestry=ancestry,
                            ancestors=ancestors,
                            price_information=policy_information,
                            ordinal=ordinal + consumed.n_keys,
                        )
                        inputs |= {operand: read}
                        consumed = consumed.joined(part)
                    renegotiation = RenegotiationQueries(
                        state=state,
                        n_nodes=nodes.size,
                        favoured=context.members.index(
                            cast("MemberName", declaration.rule.increasing_favours)
                        ),
                        operands=names,
                        tie=declaration.rule.tie,
                    )
        members = context.members
        reducer = _CompositionReducer(
            kind=kind,
            members=members,
            declaration=declaration,
            targets=targets,
            adjustments=adjustments,
            available=predicate,
            consent_read=consent_read,
            renegotiation=renegotiation,
            transfer=transfer_queries,
            n_actions=math.prod(
                value.size for value in context.state_action_space.actions.values()
            ),
        )
        return inputs, reducer, consumed

    def _composition_action_reads(
        self,
        *,
        owner: RegimeName,
        declaration: CompositionAction,
        projection: frozendict[StateName, Callable[..., PytreeValue]],
        guards: tuple[Callable[..., PytreeValue], ...],
        ancestry: tuple[tuple[QueryKind, str], ...],
        functions: frozendict[tuple[str, ...], Callable[..., PytreeValue]],
        source_key: str,
        ancestors: tuple[str, ...],
        policy_information: frozenset[str],
        physical_names: frozenset[str],
        ordinal: int,
    ) -> tuple[
        frozendict[str, str],
        frozendict[MemberName, tuple[str, int]],
        frozendict[MemberName, Callable[..., PytreeValue]],
        tuple[str, str, str, int, int, int] | None,
        _BoundGraph,
    ]:
        """Expand an available decision's benchmarks and, for consent, its Raw reads.

        The reads take ordinals from `ordinal` on; returns the part of the graph they
        bind as the last item.
        """
        context = self.contexts[owner]
        prefix = ("composition_action",)
        inputs = {}
        targets = {}
        adjustments = {}
        consent_read = None
        consumed = _BoundGraph()
        for member in context.members:
            if member not in declaration.destinations:
                continue
            target = declaration.destinations[member]
            if not isinstance(target.projection, Mapping):
                raise TypeError(
                    "Composition action query requires phase-resolved projections."
                )
            target_projection = frozendict(
                {
                    state: _compose(
                        projection=projection,
                        function=functions[
                            *prefix, "destinations", member, "projection", state
                        ],
                        source=source_key,
                        physical_names=physical_names,
                    )
                    for state in target.projection
                }
            )
            operand = f"composition_action_{member}"
            # An agent changes its composition at most once per step, so a target of
            # the same step is read as its problem, without its own composition
            # action. The limit holds within the step of departure only: a target of
            # a later stage is read at its occurrence, including its own. A formed
            # couple keeps its rule for staying. The values of its outside options
            # are again problems.
            producer, part = self.make(
                kind=QueryKind.PARTICIPATING
                if isinstance(declaration.rule, Consent)
                else QueryKind.RAW,
                owner=target.regime,
                projection=target_projection,
                guards=guards,
                ancestry=ancestry,
                role=target.role or "",
                ancestors=ancestors,
                price_information=policy_information | frozenset(declaration.observes),
                source_projection=frozendict(
                    {
                        state: functions[
                            *prefix, "destinations", member, "projection", state
                        ]
                        for state in target.projection
                    }
                ),
                composition_action_source=owner,
                ordinal=ordinal + consumed.n_keys,
            )
            consumed = consumed.joined(part)
            inputs[operand] = producer
            if (
                not isinstance(declaration.rule, Consent)
                and part.nodes[producer].landing is None
            ):
                consumed = consumed.joined(
                    _BoundGraph(
                        outside_reads=frozendict(
                            {producer: (owner, f"member {member!r}")}
                        )
                    )
                )
            targets[member] = (
                operand,
                landing_member_index(
                    members=self.contexts[target.regime].members, role=target.role
                ),
            )
            adjustment = functions.get(
                (*prefix, "destinations", member, "utility_adjustment")
            )
            if adjustment is not None:
                adjustments[member] = adjustment
        if isinstance(declaration.rule, Consent):
            _validate_consent_context(
                contexts=self.contexts, source=owner, declaration=declaration
            )
            target = declaration.destinations["self"]
            counterparty = declaration.rule.counterparty
            if not isinstance(counterparty.projection, Mapping):
                raise TypeError(
                    "Counterparty query requires a phase-resolved projection."
                )
            inputs["own_raw"], part = self.make(
                kind=QueryKind.RAW,
                owner=owner,
                projection=projection,
                guards=guards,
                ancestry=ancestry,
                ancestors=ancestors,
                price_information=policy_information,
                source_projection=frozendict(
                    {
                        state: with_signature(
                            NamedOperand(name=state),
                            args=[state],
                            enforce=False,
                        )
                        for state in context.state_action_space.state_names
                    }
                ),
                ordinal=ordinal + consumed.n_keys,
            )
            consumed = consumed.joined(part)
            inputs["counterparty_raw"], part = self.make(
                kind=QueryKind.RAW,
                owner=counterparty.regime,
                projection=frozendict(
                    {
                        state: _compose(
                            projection=projection,
                            function=functions[
                                *prefix, "counterparty", "projection", state
                            ],
                            source=source_key,
                            physical_names=physical_names,
                        )
                        for state in counterparty.projection
                    }
                ),
                guards=guards,
                ancestry=ancestry,
                ancestors=ancestors,
                price_information=policy_information | frozenset(declaration.observes),
                source_projection=frozendict(
                    {
                        state: functions[*prefix, "counterparty", "projection", state]
                        for state in counterparty.projection
                    }
                ),
                composition_action_source=owner,
                ordinal=ordinal + consumed.n_keys,
            )
            consumed = consumed.joined(part).joined(
                _BoundGraph(
                    outside_reads=frozendict(
                        {inputs["counterparty_raw"]: (owner, "the counterparty")}
                    )
                )
            )
            couple_operand = targets["self"][0]
            participating = consumed.nodes[inputs[couple_operand]]
            hidden = participating.read.policy_information - (
                policy_information | frozenset(declaration.observes)
            )
            if hidden:
                raise RegimeInitializationError(
                    f"The formation by consent of {owner} cannot form a target policy "
                    f"requiring unobserved decision information {sorted(hidden)!r}."
                )
            consent_read = (
                "own_raw",
                "counterparty_raw",
                couple_operand,
                landing_member_index(
                    members=self.contexts[target.regime].members,
                    role=counterparty.role,
                ),
                landing_member_index(members=context.members, role=None),
                landing_member_index(
                    members=self.contexts[counterparty.regime].members, role=None
                ),
            )
        return (
            frozendict(inputs),
            frozendict(targets),
            frozendict(adjustments),
            consent_read,
            consumed,
        )

    def _transfer_default(
        self,
        *,
        transfer: Transfer,
        declaration: CompositionAction,
        functions: frozendict[tuple[str, ...], Callable[..., PytreeValue]],
    ) -> Callable[..., PytreeValue]:
        """Bind the source-context default, clipped to the candidates' range."""
        shocks = {
            shock
            for context in self.contexts.values()
            for plan in context.current_iid_plans.values()
            if plan is not None
            for shock in plan.physical_names
        } | set(declaration.observes)
        if transfer.name in shocks:
            raise RegimeInitializationError(
                f"Transfer {transfer.name!r} has the name of a shock."
            )
        points = _transfer_points(transfer)
        function = functions["composition_action", "transfer", "default"]
        return with_signature(
            ClippedDefault(function=function, low=points[0], high=points[-1]),
            args=list(inspect.signature(function).parameters),
            enforce=False,
        )

    def _transfer_reads(
        self,
        *,
        transfer: Transfer,
        favoured: int,
        default: Callable[..., PytreeValue],
        targets: frozendict[MemberName, tuple[str, int]],
        adjustments: frozendict[MemberName, Callable[..., PytreeValue]],
        owner: RegimeName,
        declaration: CompositionAction,
        projection: frozendict[StateName, Callable[..., PytreeValue]],
        guards: tuple[Callable[..., PytreeValue], ...],
        ancestry: tuple[tuple[QueryKind, str], ...],
        functions: frozendict[tuple[str, ...], Callable[..., PytreeValue]],
        source_key: str,
        ancestors: tuple[str, ...],
        policy_information: frozenset[str],
        physical_names: frozenset[str],
        ordinal: int,
    ) -> tuple[
        frozendict[str, str],
        frozendict[MemberName, Callable[..., PytreeValue]],
        TransferQueries,
        _BoundGraph,
    ]:
        """Read each member's value of the outside option at every candidate transfer.

        A member whose projection does not read the transfer keeps its read at
        the default; only its adjustment changes with the candidate. Returns the
        candidate reads, the adjustments at the default, the candidates' rule and the
        part of the graph the reads bind, which take ordinals from `ordinal` on.
        """
        rule = cast("MutualConsent", declaration.rule)
        moving = {
            member: target
            for member, target in declaration.destinations.items()
            if any(
                _reads(
                    function=functions[
                        "composition_action",
                        "destinations",
                        member,
                        "projection",
                        state,
                    ],
                    name=transfer.name,
                )
                for state in resolved_projection(target)
            )
        }
        inputs = {}
        node_targets = []
        node_adjustments = []
        consumed = _BoundGraph()
        points = _transfer_points(transfer)
        for index, point in enumerate(points):
            fixed = with_signature(FixedTransfer(value=point), args=[], enforce=False)
            node = dict(targets)
            if moving:
                reads, moved, _, _, part = self._composition_action_reads(
                    owner=owner,
                    declaration=replace(declaration, destinations=moving),
                    projection=projection | {transfer.name: fixed},
                    guards=guards,
                    ancestry=ancestry,
                    functions=functions,
                    source_key=source_key,
                    ancestors=ancestors,
                    policy_information=policy_information,
                    physical_names=physical_names,
                    ordinal=ordinal + consumed.n_keys,
                )
                consumed = consumed.joined(part)
                for member in self.contexts[owner].members:
                    if member not in moved:
                        continue
                    operand, slot = moved[member]
                    key = f"_lcm_transfer_{index}_{member}"
                    inputs[key] = reads[operand]
                    node[member] = (key, slot)
            node_targets.append(frozendict(node))
            node_adjustments.append(
                frozendict(
                    {
                        member: _bind_transfer(
                            function=adjustment,
                            name=transfer.name,
                            helper=fixed,
                            source=source_key,
                        )
                        for member, adjustment in adjustments.items()
                    }
                )
            )
        return (
            frozendict(inputs),
            frozendict(
                {
                    member: _bind_transfer(
                        function=adjustment,
                        name=transfer.name,
                        helper=default,
                        source=source_key,
                    )
                    for member, adjustment in adjustments.items()
                }
            ),
            TransferQueries(
                points=points,
                favoured=favoured,
                default=default,
                targets=tuple(node_targets),
                adjustments=tuple(node_adjustments),
                tie=rule.tie,
                stayer_tie=rule.tie if rule.stayer_tie is None else rule.stayer_tie,
            ),
            consumed,
        )


def _transfer_points(transfer: Transfer) -> tuple[float, ...]:
    """The candidate transfers in the working float format, as host scalars."""
    return tuple(float(point) for point in np.asarray(transfer.candidates.to_jax()))


def _reads(*, function: Callable[..., PytreeValue], name: ReferenceName) -> bool:
    return name in inspect.signature(function).parameters


def _bind_transfer(
    *,
    function: Callable[..., PytreeValue],
    name: ReferenceName,
    helper: Callable[..., PytreeValue],
    source: ReferenceName,
) -> Callable[..., PytreeValue]:
    """Evaluate a source-context callback at the transfer `helper` gives."""
    if not _reads(function=function, name=name):
        return function
    return _compose(
        projection=frozendict({name: helper}), function=function, source=source
    )


def bind_composition_query_graph(
    *,
    contexts: frozendict[RegimeName, SolverBuildContext],
    canonical_regimes: frozendict[RegimeName, Regime],
    root: RegimeName,
    period: int,
    phase: Phase = "solve",
    kind: QueryKind = QueryKind.FULL,
    stored_outside_reads: bool = False,
    value_periods_by_regime: frozendict[RegimeName, tuple[int, ...]] | None = None,
    collapse_unavailable_nodes: bool = False,
) -> tuple[frozendict[QueryKey, QueryNode], QueryKey]:
    """Bind demanded public reads after every actual canonical context exists.

    With `stored_outside_reads`, each outside read proved aligned and each read of the
    root's own problem at a node of its Pareto weight carries its `OutsideValueRead`,
    and an outside read of a problem solved without grid search is
    refused. `value_periods_by_regime` names the periods each regime is solved in;
    without it, a regime is solved in each of its active periods. With
    `collapse_unavailable_nodes`, the root enumerates only the nodes where its
    composition action is available, and one more (`_bind_available_nodes`).
    """
    aliases = {
        (
            owner,
            name,
        ): f"_lcm_composition_operand_{owner.encode().hex()}_{name.encode().hex()}"
        for owner, context in contexts.items()
        for name in context.flat_param_names
    }
    builder = _QueryGraphBuilder(
        contexts=contexts,
        canonical_regimes=canonical_regimes,
        period=period,
        phase=phase,
        aliases=frozendict(aliases),
        operand_paths=frozendict({alias: path for path, alias in aliases.items()}),
    )
    projection = frozendict(
        {
            name: with_signature(NamedOperand(name=name), args=[name], enforce=False)
            for name in contexts[root].state_action_space.state_names
        }
    )
    root_key, graph = builder.make(
        kind=kind, owner=root, projection=projection, guards=(), ancestry=(), ordinal=0
    )
    declared = graph.declared
    nodes = _bind_observation_sources(
        nodes=graph.nodes, period=period, declared=declared
    )
    _validate_query_projection_bindings(nodes=nodes, period=period, declared=declared)
    nodes |= {root_key: _bind_sample(nodes=nodes, root=root_key)}
    if collapse_unavailable_nodes:
        nodes |= {root_key: _bind_available_nodes(nodes=nodes, root=root_key)}
    if stored_outside_reads:
        nodes = _bind_outside_reads(
            nodes=nodes,
            outside_reads=graph.outside_reads,
            canonical_regimes=canonical_regimes,
            value_periods_by_regime=frozendict(
                {
                    name: regime.active_periods
                    for name, regime in canonical_regimes.items()
                }
            )
            if value_periods_by_regime is None
            else value_periods_by_regime,
        )
        nodes = _bind_weight_reads(nodes=nodes, root=root_key)
    return nodes, root_key


def _bind_weight_reads(
    *, nodes: frozendict[QueryKey, QueryNode], root: str
) -> frozendict[QueryKey, QueryNode]:
    """Mark the root's reads of its own problem at the nodes of its Pareto weight.

    The solution at a node does not depend on the weight the root starts from, so all
    these reads take one table of the root's problem.
    """
    node = nodes[root]
    for state in node.state_updates:
        for operand in node.input_order:
            if operand.startswith(_WEIGHT_READ):
                key = node.inputs[operand]
                stored = own_value_read(node=nodes[key], reader=root, fixed_state=state)
                nodes |= {key: replace(nodes[key], outside_value=stored)}
    return nodes


def _bind_outside_reads(
    *,
    nodes: frozendict[QueryKey, QueryNode],
    outside_reads: frozendict[str, tuple[RegimeName, str]],
    canonical_regimes: frozendict[RegimeName, Regime],
    value_periods_by_regime: frozendict[RegimeName, tuple[int, ...]],
) -> frozendict[QueryKey, QueryNode]:
    """Mark the outside reads proved aligned; refuse reads of non-grid-search problems.

    A problem solved on an endogenous grid publishes no stored array and cannot be
    evaluated at a point, so no outside read of it is admitted.
    """
    for key, (source, member) in outside_reads.items():
        alignment = align_outside_read(
            key=key,
            definitions=nodes,
            canonical_regimes=canonical_regimes,
            value_periods_by_regime=value_periods_by_regime,
        )
        node = nodes[key]
        _fail_if_endogenous_grid_read(
            node=node, alignment=alignment, source=source, member=member
        )
        if isinstance(alignment, OutsideValueRead):
            nodes |= {key: replace(node, outside_value=alignment)}
    return nodes


def _fail_if_endogenous_grid_read(
    *,
    node: QueryNode,
    alignment: OutsideValueRead | UnalignedOutsideRead,
    source: RegimeName,
    member: str,
) -> None:
    """Refuse an outside read of a problem solved without grid search."""
    target = node.read.target
    solver = node.context.user_regimes_at(period=node.read.period)[target].solver
    if isinstance(solver, GridSearch):
        return
    # A solver bound to its regime subclasses the public configuration it names.
    name = next(
        cls.__name__ for cls in type(solver).__mro__ if not cls.__name__.startswith("_")
    )
    read = (
        f"The value of the outside option of {member} in the composition action of "
        f"{source!r} reads {target!r}"
    )
    if isinstance(alignment, UnalignedOutsideRead):
        raise UnsupportedOperationError(
            f"{read}, whose {name} solver cannot be evaluated at a point, at a "
            f"projected state that is not provably a grid point ({alignment.reason}). "
            f"Put the projected states on the grid of {target!r}."
        )
    raise UnsupportedOperationError(
        "Stored values of the outside option of an endogenous-grid problem are not "
        "produced yet. "
        f"{read}, solved with the {name} solver, at points of its grid."
    )


def acting_kinds(
    *,
    contexts: frozendict[RegimeName, SolverBuildContext],
    readers: tuple[tuple[RegimeName, frozendict[QueryKey, QueryNode], str, int], ...],
) -> frozendict[tuple[RegimeName, int], QueryKind]:
    """Return the problem each member who leaves acts in: its decision's price.

    Each reader is a source with a composition action, its simulated query graph, the
    graph's root and its period. A destination can be entered in one period both by
    decisions priced at its Participating policy and by decisions priced at its Raw
    problem. Such a destination is refused, unless the two coincide because a
    Participating read drops the destination's composition action.
    """
    moves: dict[tuple[RegimeName, int], dict[QueryKind, set[RegimeName]]] = {}
    for source, definitions, root, period in readers:
        for targets in definitions[root].composition_action_targets.values():
            for query in targets.values():
                # A member entering a later stage is an agent there, not an actor here.
                if definitions[query].landing is not None:
                    continue
                read = definitions[query].read
                moves.setdefault((read.target, period), {}).setdefault(
                    read.kind, set()
                ).add(source)
    for (owner, period), kinds in moves.items():
        if len(kinds) > 1 and _participating_read_keeps_composition_action(
            context=contexts[owner], owner=owner, period=period
        ):
            readings = "; ".join(
                f"{'by consent' if kind is QueryKind.PARTICIPATING else 'otherwise'} "
                f"from {', '.join(map(repr, sorted(sources)))}"
                for kind, sources in sorted(kinds.items())
            )
            economic = period_of_step(ages=contexts[owner].ages, step=period)
            raise RegimeInitializationError(
                f"Regime {owner!r}, which has a composition action of its own, can "
                f"be entered in period {economic} in two ways: by consent, where its "
                "own composition action limits what its members can choose, and by "
                f"another composition action, where it does not ({readings}). Allow "
                "only one of the two in a period."
            )
    return frozendict(
        {
            key: QueryKind.PARTICIPATING
            if QueryKind.PARTICIPATING in kinds
            else QueryKind.RAW
            for key, kinds in moves.items()
        }
    )


def _participating_read_keeps_composition_action(
    *, context: SolverBuildContext, owner: RegimeName, period: int
) -> bool:
    """Whether a simulated Participating read of a regime differs from its Raw one.

    A Participating read applies the regime's composition action, unless that
    composition action needs consent or is unavailable at every state of the period; a
    Raw read never applies it.
    """
    declaration = composition_action_for_phase(
        declaration=context.user_regimes_at(period=period)[owner].composition_action,
        phase="simulate",
    )
    return (
        declaration is not None
        and not isinstance(declaration.rule, Consent)
        and not _composition_action_is_statically_unavailable(
            predicate=declaration.available, period=period, ages=context.ages
        )
    )


def _bind_sample(*, nodes: frozendict[QueryKey, QueryNode], root: str) -> QueryNode:
    """Keep the root's stay-read groups as a product; every other axis is drawn.

    A stay problem whose shock reads are not attributable keeps every own group. A root
    with nothing left to draw integrates over its full product. When the root's
    composition action is available only on some nodes of one drawn group, that group is
    drawn among those nodes (`QueryNode.draw_condition`).
    """
    node = nodes[root]
    if node.sample is None:
        return node
    plan = node.context.current_iid_plans.get(node.read.period)
    bindings = () if plan is None else plan.bindings
    definitions = nodes
    shocks = stay_read_shocks(name=root, definitions=definitions)
    kept = tuple(
        position
        for position, (_, binding, _) in enumerate(bindings)
        if shocks is None or shocks & binding.group.shocks.keys()
    )
    if len(kept) == len(bindings) and not node.observation_sources:
        return replace(node, sample=None)
    context = node.context
    if plan is not None:
        indices = jnp.asarray(
            tuple(
                product(
                    *(
                        range(support.weights.size if position in kept else 1)
                        for position, (_, _, support) in enumerate(bindings)
                    )
                )
            ),
            dtype=jnp.int32,
        )
        context = replace(
            context,
            current_iid_plans=frozendict(
                {node.read.period: replace(plan, indices=indices)}
            ),
        )
    return replace(
        node,
        context=context,
        sample=(node.sample[0], kept),
        draw_condition=_draw_condition(
            predicate=node.composition_action_availability,
            frame_shocks=_frame_shocks(key=root, definitions=definitions),
            groups=tuple(
                frozenset(binding.group.shocks) if position not in kept else None
                for position, (_, binding, _) in enumerate(bindings)
            ),
        ),
    )


def _draw_condition(
    *,
    predicate: Callable[..., PytreeValue] | None,
    frame_shocks: frozenset[ShockName],
    groups: tuple[frozenset[ShockName] | None, ...],
) -> int | None:
    """The drawn plan position whose shocks alone decide if the decision is available.

    `groups` holds each drawn position's shocks and `None` for a kept one. None when the
    composition action is always available, when its predicate reads no shock, or when
    the shocks it reads are not all in one drawn group.
    """
    reads = (
        frozenset()
        if predicate is None
        else frozenset(inspect.signature(predicate).parameters) & frame_shocks
    )
    owners = [
        position
        for position, shocks in enumerate(groups)
        if shocks is not None and reads <= shocks
    ]
    return owners[0] if reads and len(owners) == 1 else None


def _bind_available_nodes(
    *, nodes: frozendict[QueryKey, QueryNode], root: str
) -> QueryNode:
    """Enumerate the root's decision at the nodes where its decision is available.

    It applies when the root enumerates its rows, updates no state (no Pareto weight
    moves), and its composition action's predicate reads only discrete shocks of one
    group that its stay problem ignores (`_draw_condition`). The group's nodes then
    carry fixed codes, so where the composition action is available is known now.
    Where it is not, the row's value is the stay value whatever the node, so the plan
    keeps the available nodes and the first unavailable one, which stands for all of
    them (`QueryNode.available_nodes`). A predicate true at every node changes nothing.
    """
    node = nodes[root]
    predicate = node.composition_action_availability
    plan = node.context.current_iid_plans.get(node.read.period)
    definitions = nodes
    shocks = stay_read_shocks(name=root, definitions=definitions)
    if (
        predicate is None
        or plan is None
        or shocks is None
        or node.sample is not None
        or node.state_updates
    ):
        return node
    column = _draw_condition(
        predicate=predicate,
        frame_shocks=_frame_shocks(key=root, definitions=definitions),
        groups=tuple(
            None
            if shocks & binding.group.shocks.keys()
            else frozenset(binding.group.shocks)
            for _, binding, _ in plan.bindings
        ),
    )
    if column is None:
        return node
    _, binding, support = plan.bindings[column]
    names = tuple(inspect.signature(predicate).parameters)
    if not all(isinstance(binding.group.shocks.get(name), Discrete) for name in names):
        return node
    available = np.asarray(
        _composition_action_available(
            predicate=predicate,
            arguments=frozendict(),
            physical=frozendict({name: support.discrete_codes[name] for name in names}),
        ),
        dtype=bool,
    )
    if available.all():
        return node
    kept = (*np.flatnonzero(available).tolist(), int(np.flatnonzero(~available)[0]))
    indices = jnp.asarray(
        tuple(
            product(
                *(
                    kept if position == column else range(group.weights.size)
                    for position, (_, _, group) in enumerate(plan.bindings)
                )
            )
        ),
        dtype=jnp.int32,
    )
    return replace(
        node,
        context=replace(
            node.context,
            current_iid_plans=frozendict(
                {node.read.period: replace(plan, indices=indices)}
            ),
        ),
        available_nodes=(column, tuple(available.tolist())),
    )


def _bind_observation_sources(
    *,
    nodes: frozendict[QueryKey, QueryNode],
    period: int,
    declared: frozendict[int, tuple[Callable[..., PytreeValue], Hashable]],
) -> frozendict[QueryKey, QueryNode]:
    """Locate declared target-only observations at their producing query context."""
    bound = dict(nodes)
    for key, node in nodes.items():  # noqa: MOR002 - producers are appended per node in `node.input_order`; the walk fills `bound` by key
        plan = node.context.current_iid_plans.get(period)
        supplied = frozenset() if plan is None else plan.physical_names
        missing = node.read.policy_information - supplied
        requested = missing
        sources = {}
        aliases = {}
        counts = {}
        positions: dict[ShockGroupName, tuple[int, int]] = {}
        operands = {}
        for operand in node.input_order:
            producer = node.inputs[operand]
            operands.setdefault(producer, operand)
            target = bound[producer]
            target_plan = target.context.current_iid_plans.get(period)
            if target_plan is None:
                continue
            for group, binding, support in target_plan.bindings:
                if requested & binding.group.shocks.keys():
                    # Each group occupies one axis even when several landings
                    # produce it. Rank by ID and the full shock declaration.
                    position = (
                        node.context.regime_names_by_id.index(target.read.target),
                        target.context.user_regimes_at(period=period)[
                            target.read.target
                        ].shocks.index(group),
                    )
                    positions[group] = min(position, positions.get(group, position))
                    if group in sources:
                        reason = (
                            "the group has a different number of nodes at the two "
                            "landings"
                            if counts[group] != support.weights.size
                            else _observation_context_difference(
                                source=bound[sources[group]],
                                target=target,
                                group=group,
                                shocks=frozenset(
                                    requested & binding.group.shocks.keys()
                                ),
                                period=period,
                                declared=declared,
                            )
                        )
                        if reason is not None:
                            raise RegimeInitializationError(
                                _unequal_observed_law_message(
                                    regime=node.read.target,
                                    declaration=composition_action_for_phase(
                                        declaration=node.context.user_regimes_at(
                                            period=node.read.period
                                        )[node.read.target].composition_action,
                                        phase=node.read.phase,
                                    ),
                                    group=group,
                                    landings=(
                                        (
                                            operands[sources[group]],
                                            bound[sources[group]],
                                        ),
                                        (operand, target),
                                    ),
                                    reason=reason,
                                )
                            )
                    sources.setdefault(group, producer)
                    aliases.setdefault(group, [])
                    if producer not in aliases[group]:
                        aliases[group].append(producer)
                    counts.setdefault(group, support.weights.size)
                    missing -= binding.group.shocks.keys()
        if missing:
            raise ValueError(
                f"Policy query {key!r} has no producing context for observed "
                f"physical inputs {sorted(missing)!r}."
            )
        bound[key] = replace(
            node,
            observation_sources=frozendict(sources),
            observation_aliases=frozendict(
                {group: tuple(producers) for group, producers in aliases.items()}
            ),
            observation_axes=tuple(
                (group, counts[group])
                for group in by_position(
                    items=frozenset(positions), position=positions.__getitem__
                )
            ),
        )
    return frozendict(bound)


def _unequal_observed_law_message(
    *,
    regime: RegimeName,
    declaration: CompositionAction | None,
    group: ShockGroupName,
    landings: tuple[tuple[str, QueryNode], tuple[str, QueryNode]],
    reason: str,
) -> str:
    """Name the two landings whose observed draw would need two laws.

    A landing read at a transfer candidate has the operand
    `_lcm_transfer_<index>_<member>` (see `_transfer_reads`); it is named by its
    member and the candidate. Under `Consent`, the landing of the counterparty has
    the operand `counterparty_raw` and is named as the counterparty. The declaration
    is resolved for the phase of the reads, so each projection is a mapping.
    """
    transfer = (
        declaration.rule.transfer
        if declaration is not None and isinstance(declaration.rule, MutualConsent)
        else None
    )
    candidate_transfer = None
    counterparty = False
    described = []
    for operand, landing in landings:
        member = operand.removeprefix("composition_action_")
        at = ""
        if transfer is not None and operand.startswith("_lcm_transfer_"):
            index, _, member = operand.removeprefix("_lcm_transfer_").partition("_")
            candidate_transfer = transfer.name
            at = (
                f" at transfer candidate {transfer.name} = "
                f"{_transfer_points(transfer)[int(index)]}"
            )
        if (
            declaration is not None
            and isinstance(declaration.rule, Consent)
            and operand == "counterparty_raw"
        ):
            who = "the counterparty"
            counterparty = True
            declared = declaration.rule.counterparty.projection
        else:
            who = f"member {member!r}"
            destination = (
                None if declaration is None else declaration.destinations.get(member)
            )
            declared = None if destination is None else destination.projection
        projection = declared if isinstance(declared, Mapping) else {}
        if (
            transfer is not None
            and not at
            and any(_reads(function=f, name=transfer.name) for f in projection.values())
        ):
            default = getattr(
                transfer.default, "__name__", type(transfer.default).__name__
            )
            at = f" at the default transfer {transfer.name!r} from {default!r}"
        names = {
            state: getattr(function, "__name__", type(function).__name__)
            for state, function in projection.items()
        }
        described.append(
            f"{who} into {landing.read.target!r} with projection {names!r}{at}"
        )
    advice = (
        "Give these landings the same law at both transfers, let transfer "
        f"{candidate_transfer!r} leave the states the law reads unchanged, or"
        if candidate_transfer is not None
        else "Give the member and the counterparty the same law at landing, or"
        if counterparty
        else "Give these members the same law at landing, or"
    )
    return (
        f"Regime {regime!r} observes group {group!r} at its composition action, and "
        f"the landings of {described[0]} and of {described[1]} both draw it. "
        "One draw serves both landings, so its law must be the same at both landing "
        f"states, but {reason}. {advice} draw {group!r} in {regime!r} and carry it "
        "to the destinations as a state."
    )


def _observation_context_difference(  # noqa: PLR0911 - one refusal per failed proof obligation
    *,
    source: QueryNode,
    target: QueryNode,
    group: ShockGroupName,
    shocks: frozenset[ShockName],
    period: int,
    declared: frozendict[int, tuple[Callable[..., PytreeValue], Hashable]],
) -> str | None:
    """Why equal producing operands are not proved, or None when they are.

    The proof is static: the same law functions, helpers and parameter paths, the
    same grid of every state the law reads, and the same landing projection of that
    state. Both projections read the same source point, so the same function gives
    the same landing value. Different functions are refused even where they return
    the same values. A projection is compared by the model's own functions it is
    built from (`_projection_identity`), not by the DAG pylcm binds them into.

    Both reads belong to one builder, which reads every node in its one phase and
    period, so the phases and periods of the two reads never differ.
    """
    if source is target:
        return None
    source_plan = source.context.current_iid_plans.get(period)
    target_plan = target.context.current_iid_plans.get(period)
    if source_plan is None or target_plan is None:
        return "one landing has no law plan in this period"
    bindings = [
        {name: binding for name, binding, _ in plan.bindings}
        for plan in (source_plan, target_plan)
    ]
    if any(group not in bound for bound in bindings):
        return "one landing does not draw the group"
    for shock in sorted(shocks):
        records = [
            _law_record(
                shock=shock,
                group=group,
                binding=bound[group],
                parameter_paths=frozendict(),
            )
            for bound in bindings
        ]
        if records[0] != records[1]:
            return (
                f"the law of {shock!r} reads different functions or parameters at "
                "the two landings"
            )
        for state in sorted(records[0][1]):
            if state not in source.read.projection or (
                state not in target.read.projection
            ):
                return (
                    f"the law of {shock!r} reads state {state!r}, which a "
                    "destination's projection does not set"
                )
            if _fingerprint(
                (bindings[0][group].state_domains.get(state),)
            ) != _fingerprint((bindings[1][group].state_domains.get(state),)):
                return (
                    f"the law of {shock!r} reads state {state!r}, whose grid "
                    "differs at the two landings"
                )
            if _fingerprint(
                (
                    _projection_identity(
                        function=source.read.projection[state], declared=declared
                    ),
                )
            ) != _fingerprint(
                (
                    _projection_identity(
                        function=target.read.projection[state], declared=declared
                    ),
                )
            ):
                return (
                    f"the law of {shock!r} reads state {state!r}, which the two "
                    "projections set by different functions, so the landing "
                    "values are not proved equal"
                )
    return None


def _projection_identity(
    *,
    function: Callable[..., PytreeValue],
    declared: frozendict[int, tuple[Callable[..., PytreeValue], Hashable]],
) -> Hashable:
    """Identify a projection by the model's own functions it is built from.

    A callable `_QueryGraphBuilder.bound` creates is identified by its owner, the
    model's own function and the parameters it reads; a model function it binds
    unchanged identifies itself, whichever owner binds it. A pylcm adapter such as a
    `ComposedProjection`, which `with_signature` wraps (its public `__wrapped__`),
    is identified by its type and fields, each callable among them in turn. Any
    other callable identifies itself. The fingerprint stops at a dependency's
    closure, so the DAG that binds a model function cannot stand for it.
    """
    entry = declared.get(id(function))
    if entry is not None and entry[0] is function:
        return entry[1]
    adapter = getattr(function, "__wrapped__", None)
    if (
        not is_dataclass(adapter)
        or isinstance(adapter, type)
        or not type(adapter).__module__.startswith("_lcm.")
    ):
        return function

    def identify(
        value: frozendict[str, Callable[..., PytreeValue]]
        | Callable[..., PytreeValue]
        | Hashable,
    ) -> Hashable:
        if isinstance(value, Mapping):
            return frozendict({name: identify(item) for name, item in value.items()})
        if callable(value):
            return _projection_identity(
                function=cast("Callable[..., PytreeValue]", value), declared=declared
            )
        return value

    return (
        f"{type(adapter).__module__}.{type(adapter).__qualname__}",
        tuple(
            (item.name, identify(getattr(adapter, item.name)))
            for item in fields(adapter)
        ),
    )


def _validate_copied_observations(
    *,
    nodes: frozendict[QueryKey, QueryNode],
    node: QueryNode,
    period: int,
    declared: frozendict[int, tuple[Callable[..., PytreeValue], Hashable]],
) -> None:
    """Prove one law for every observed shock whose draw a query takes from its caller.

    The caller draws the shock itself or observes it at a destination of its own. The
    law there and at the query's destination must be the same functions, reading only
    parameters and states that every landing keeps at the root's value.
    """
    caller = nodes[node.ancestors[-1]]
    root = nodes[node.ancestors[0]]
    seen = (
        node.read.policy_information
        & node.read.price_information
        & caller.read.policy_information
    )
    caller_plan = caller.context.current_iid_plans.get(period)
    drawn = {
        name: binding
        for name, binding, _ in (() if caller_plan is None else caller_plan.bindings)
    }
    for group in in_message_order(node.observation_sources):
        producer = nodes[node.observation_sources[group]]
        landings = [(producer, _group_binding(node=producer, group=group))]
        shocks = seen & frozenset(landings[0][1].group.shocks)
        if not shocks:
            continue
        own = drawn.get(group)
        if own is None:
            origin = nodes[caller.observation_sources[group]]
            own = _group_binding(node=origin, group=group)
            if (
                _observation_context_difference(
                    source=origin,
                    target=producer,
                    group=group,
                    shocks=shocks,
                    period=period,
                    declared=declared,
                )
                is None
            ):
                continue
            landings.append((origin, own))
        for landing, binding in landings:
            validate_observed_laws(
                source=root.read.target,
                target=landing.read.target,
                physical_inputs=shocks,
                source_physical_inputs=shocks,
                projection=landing.read.projection,
                source_bindings=frozendict({group: own}),
                target_bindings=frozendict({group: binding}),
                source_domains=frozendict(
                    root.context.user_regimes_at(period=period)[root.read.target].states
                ),
                target_domains=frozendict(
                    landing.context.user_regimes_at(period=period)[
                        landing.read.target
                    ].states
                ),
            )


def _group_binding(*, node: QueryNode, group: ShockGroupName) -> ShockBinding:
    """Return the law of a group that a query's regime draws."""
    plan = node.context.current_iid_plans[node.read.period]
    if plan is None:
        raise RegimeInitializationError(
            "An observed shock requires its producing law plan."
        )
    return next(binding for name, binding, _ in plan.bindings if name == group)


def _validate_query_projection_bindings(
    *,
    nodes: frozendict[QueryKey, QueryNode],
    period: int,
    declared: frozendict[int, tuple[Callable[..., PytreeValue], Hashable]],
) -> None:
    """Prove one law for every shock a caller sees and its query reads."""
    for node in nodes.values():
        if not node.ancestors:
            continue
        parent = nodes[node.ancestors[-1]]
        source = parent.context.current_iid_plans.get(period)
        target = node.context.current_iid_plans.get(period)
        validate_observed_laws(
            source=parent.read.target,
            target=node.read.target,
            physical_inputs=node.read.policy_information,
            source_physical_inputs=parent.read.policy_information,
            projection=node.source_projection,
            source_bindings=frozendict()
            if source is None
            else frozendict({name: binding for name, binding, _ in source.bindings}),
            target_bindings=frozendict()
            if target is None
            else frozendict({name: binding for name, binding, _ in target.bindings}),
            source_domains=frozendict(
                parent.context.user_regimes_at(period=period)[parent.read.target].states
            ),
            target_domains=frozendict(
                node.context.user_regimes_at(period=period)[node.read.target].states
            ),
        )
        _validate_copied_observations(
            nodes=nodes, node=node, period=period, declared=declared
        )
        for group in in_message_order(parent.observation_sources):
            origin = nodes[parent.observation_sources[group]]
            origin_plan = origin.context.current_iid_plans[period]
            if origin_plan is None:
                raise RegimeInitializationError(
                    "An observed category requires its producing law plan."
                )
            binding = next(
                binding for name, binding, _ in origin_plan.bindings if name == group
            )
            shared = frozenset(
                shock
                for shock, law in binding.group.shocks.items()
                if isinstance(law, Discrete)
                and shock in parent.read.policy_information & node.read.physical_inputs
            )
            if not shared or origin is node:
                continue
            if (
                _observation_context_difference(
                    source=origin,
                    target=node,
                    group=group,
                    shocks=shared,
                    period=period,
                    declared=declared,
                )
                is not None
            ):
                raise RegimeInitializationError(
                    f"Shared discrete observation {sorted(shared)!r} for "
                    f"{node.read.kind.value}[{node.read.target}] has unproved "
                    "producing law-input identity."
                )
            validate_observed_laws(
                source=origin.read.target,
                target=node.read.target,
                physical_inputs=shared,
                source_physical_inputs=shared,
                projection=frozendict(
                    {
                        state: with_signature(
                            NamedOperand(name=state),
                            args=[state],
                            enforce=False,
                        )
                        for state in origin.read.projection
                    }
                ),
                source_bindings=frozendict({group: binding}),
                target_bindings=frozendict()
                if target is None
                else frozendict({name: item for name, item, _ in target.bindings}),
                source_domains=frozendict(
                    origin.context.user_regimes_at(period=period)[
                        origin.read.target
                    ].states
                ),
                target_domains=frozendict(
                    node.context.user_regimes_at(period=period)[node.read.target].states
                ),
            )


def lower_composition_queries(
    *,
    contexts: frozendict[RegimeName, SolverBuildContext],
    canonical_regimes: frozendict[RegimeName, Regime],
    root: RegimeName,
    period: int,
    value_periods_by_regime: frozendict[RegimeName, tuple[int, ...]] | None = None,
) -> _PolicyQueryKernel:
    """Lower a bound Full graph into the existing native publication schedule.

    Each destination a stored outside read takes is bound once more, as the root
    of its own Raw graph, which the kernel tabulates.
    """
    nodes, root_key = bind_composition_query_graph(
        contexts=contexts,
        canonical_regimes=canonical_regimes,
        root=root,
        period=period,
        stored_outside_reads=_READ_STORED_OUTSIDE_VALUES,
        value_periods_by_regime=value_periods_by_regime,
        collapse_unavailable_nodes=_COLLAPSE_UNAVAILABLE_NODES,
    )
    tables = {}
    for node in nodes.values():
        read = node.outside_value
        if read is not None and read.label not in tables:
            tables[read.label] = bind_composition_query_graph(
                contexts=contexts,
                canonical_regimes=canonical_regimes,
                root=node.read.target,
                period=period,
                kind=QueryKind.RAW,
            )
    root_context = contexts[root]
    kernel = build_policy_query_kernel(
        root_context=root_context,
        period=period,
        definitions=nodes,
        root=root_key,
        chunk_size=root_context.axis_widths.get(
            "query_cell", default_chunk_size(definitions=nodes)
        ),
        outside_tables=frozendict(tables),
    )
    return kernel.with_fixed_params(
        fixed_flat_params=frozendict(
            {
                owner: regime.solution.resolved_fixed_params
                for owner, regime in canonical_regimes.items()
            }
        )
    )


def install_composition_policy_queries(
    *,
    canonical_regimes: frozendict[RegimeName, Regime],
    contexts: frozendict[RegimeName, SolverBuildContext],
    value_periods_by_regime: frozendict[RegimeName, tuple[int, ...]] | None = None,
) -> frozendict[RegimeName, Regime]:
    """Install Full roots for the periods of regimes that declare a composition action.

    Periods of one regime whose query graphs trace the same programs run the
    functions of the first such period and publish its period in their
    signature, so one lowering serves all of them.
    """
    updated = dict(canonical_regimes)
    for owner, context in contexts.items():  # noqa: MOR002 - `groups` is per owner and filled in sorted period order; owners are written by key
        solution = canonical_regimes[owner].solution
        kernels = dict(solution.period_kernels)
        # ponytail: linear scan over a regime's distinct structures; index them by
        # a hashable digest if a regime ever carries more than a handful.
        groups: list[
            tuple[
                _Structure,
                int,
                SharedCache[tuple[str, int, int, int], Callable[..., PytreeValue]],
            ]
        ] = []
        traced_at: dict[int, int] = {}
        attached = False
        for period in sorted(solution.period_kernels):
            period_kernel = solution.period_kernels[period]
            if (
                value_periods_by_regime is not None
                and period not in value_periods_by_regime.get(owner, ())
            ):
                continue
            if (
                context.user_regimes_at(period=period)[owner].composition_action
                is not None
            ):
                attach = getattr(period_kernel, "with_composition_contexts", None)
                if attach is not None:
                    # the solver solves the composition action in its own kernel,
                    # from every regime's context
                    kernels[period] = attach(contexts=contexts, period=period)
                    attached = True
                    continue
                kernel = lower_composition_queries(
                    contexts=contexts,
                    canonical_regimes=canonical_regimes,
                    root=owner,
                    period=period,
                    value_periods_by_regime=value_periods_by_regime,
                )
                structure = (
                    solution.period_signatures[period],
                    _traced_structure(kernel=kernel),
                )
                first, functions = next(
                    (
                        (first, functions)
                        for known, first, functions in groups
                        if _is_same_structure(left=known, right=structure)
                    ),
                    (period, SharedCache()),
                )
                if first == period:
                    groups.append((structure, period, functions))
                kernels[period] = kernel.sharing(functions=functions)
                traced_at[period] = first
        if attached and not traced_at:
            # a kernel that solves its composition action may split its period group
            # by what the composition reads; its key names the split group
            updated[owner] = replace(
                canonical_regimes[owner],
                solution=replace(
                    solution,
                    period_kernels=frozendict(kernels),
                    solver_period_group_keys=frozendict(
                        {
                            period: getattr(
                                kernels.get(period), "period_group_key", key
                            )
                            for period, key in solution.solver_period_group_keys.items()
                        }
                    ),
                ),
            )
        if traced_at:
            solver_keys = solution.solver_period_group_keys
            updated[owner] = replace(
                canonical_regimes[owner],
                solution=replace(
                    solution,
                    period_kernels=frozendict(kernels),
                    # Grid search, the one solver a query admits, keys each period
                    # with a law plan apart. A query kernel takes the plan's nodes
                    # as operands and its structure holds the rest of the plan, so
                    # the group shares one key.
                    solver_period_group_keys=frozendict(
                        {
                            period: solver_keys[traced_at.get(period, period)]
                            for period in solver_keys
                        }
                    ),
                    period_signatures=frozendict(
                        {
                            period: (
                                signature,
                                # Frozen identity: the tag names compiled
                                # programs and keeps its spelling.
                                "typed-exit-query",
                                traced_at.get(period, period),
                            )
                            if isinstance(kernels[period], _PolicyQueryKernel)
                            else signature
                            for period, signature in (
                                solution.period_signatures.items()
                            )
                        }
                    ),
                ),
            )
    return frozendict(updated)


type _Structure = tuple[object, ...]  # noqa: PAN001 - a query node's fields share only object


def _traced_structure(*, kernel: _PolicyQueryKernel) -> _Structure:
    """Describe what the kernel's programs trace, apart from their operands.

    Two periods with the same structure trace the same programs. The period,
    its age, its draws, parameters and stored values enter as operands and stay
    out of the structure.
    """
    chunks = cast("_QueryChunks", kernel.programs["_chunks"].function)
    return (
        kernel.root,
        kernel.chunk_size,
        chunks.chunks,
        dict(chunks.raw_sources),
        tuple(
            (step.name, _node_structure(node=kernel.definitions[step.name]))
            for step in chunks.schedule
        ),
    )


def _is_same_structure(*, left: _Structure, right: _Structure) -> bool:
    """Compare two structures; one that cannot be compared matches nothing."""
    try:
        return bool(left == right)
    except TypeError, ValueError:
        return False


def _node_structure(*, node: QueryNode) -> _Structure:
    """One node's fields, with each per-period object replaced by its sources.

    - The read drops its period and keeps the names its projection writes.
    - The context becomes `_context_structure`.
    - A closure bound per period keeps only its presence: it is built from the
      declaration, the closed composition action and the child queries, which the
      context and the remaining fields hold.
    - A utility adjustment keeps its composition action and member: it is bound per
      period from the declaration and the regime's functions, which the context holds.
    - The availability predicate of the composition action keeps only its presence, for
      the same reason as a utility adjustment.
    """
    parts: _Structure = ()
    for item in fields(node):
        value = getattr(node, item.name)
        if item.name == "read":
            value = tuple(
                frozenset(getattr(value, part.name))
                if part.name == "projection"
                else getattr(value, part.name)
                for part in fields(value)
                if part.name != "period"
            )
        elif item.name == "context":
            value = _context_structure(node=node)
        elif item.name in {
            "participation",
            "decision",
            "available",
            "composition_action_availability",
        }:
            value = value is not None
        elif item.name == "source_projection":
            value = frozenset(value)
        elif item.name == "landing" and value is not None:
            value -= node.read.period
        elif item.name == "composition_action_adjustments":
            value = frozendict(
                {
                    identifier: frozenset(members)
                    for identifier, members in value.items()
                }
            )
        parts = (*parts, value)
    return parts


def _context_structure(*, node: QueryNode) -> _Structure:
    """The node's context, with each period-keyed field read at the node's period.

    A field shared by every period stands by its identity. The law plan stands by
    its bindings and the content of its node arrays, because every period holds
    a plan of its own.
    """
    context, period = node.context, node.read.period
    shared = tuple(
        id(getattr(context, item.name))
        for item in fields(context)
        if item.name != "current_iid_plans"
    )
    if node.landing is not None:
        # A landing read traces its target's grid at the occurrence.
        grids = context.period_to_regime_v_interp or {}
        return (
            shared,
            id(grids.get(node.landing, {}).get(node.read.target)),
            id(context.Q_and_F_functions.get(node.landing)),
            _plan_structure(context.current_iid_plans.get(node.landing)),
        )
    declaration = context.user_regimes_at(period=period)[node.read.target]
    plan = context.current_iid_plans.get(period)
    return (
        shared,
        id(context.Q_and_F_functions[period]),
        id(declaration),
        declaration.composition_action is not None
        and _composition_action_is_statically_unavailable(
            predicate=declaration.composition_action.available,
            period=period,
            ages=context.ages,
        ),
        _plan_structure(plan),
    )


def _plan_structure(plan: CurrentIIDPlan | None) -> _Structure | None:
    """Compare each occurrence's law and node rule independently of array identity."""
    if plan is None:
        return None
    return (
        tuple(
            (name, id(binding), _content_digest(tree=nodes))
            for name, binding, nodes in plan.bindings
        ),
        _content_digest(tree=plan.indices),
    )


def _content_digest(*, tree: PytreeValue) -> str:
    """Digest the shape, dtype and bytes of every array leaf."""
    digest = hashlib.sha256()
    for leaf in jax.tree.leaves(tree):
        array = np.asarray(leaf)
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _validate_consent_context(
    *,
    contexts: frozendict[RegimeName, SolverBuildContext],
    source: RegimeName,
    declaration: CompositionAction,
) -> None:
    """Do not omit a member or invent an ambiguous counterparty Raw channel."""
    counterparty = cast("Consent", declaration.rule).counterparty
    for regime in (source, counterparty.regime):
        if contexts[regime].members != ("self",):
            raise RegimeInitializationError(
                f"The composition action of regime {source!r} uses `Consent`, which "
                "joins two agents from regimes with one member each, but regime "
                f"{regime!r} has the members {contexts[regime].members!r}."
            )
    target = declaration.destinations["self"]
    if set(contexts[target.regime].members) != {
        target.role,
        counterparty.role,
    }:
        raise RegimeInitializationError(
            f"The composition action of regime {source!r} uses `Consent`, which "
            f"joins two agents, but its destination {target.regime!r} has the "
            f"members {contexts[target.regime].members!r}. The roles of the two "
            f"agents, {target.role!r} and {counterparty.role!r}, must be all its "
            "members."
        )
