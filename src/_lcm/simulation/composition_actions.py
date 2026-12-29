"""Bound current-period query metadata for immutable original-agent replay."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from inspect import signature
from typing import NamedTuple, Self, cast

import jax
import jax.numpy as jnp
from dags import with_signature

from _lcm.current_iid import (
    CORRELATION_SUPPORT_ARGUMENT,
    AdmittedGroupParams,
    CurrentIIDDrawFrame,
    CurrentIIDDrawPlan,
    GroupOperands,
    _draw_base_value,
    _law_inputs,
    law_parameters,
    source_law_params,
)
from _lcm.execution.core_program import (
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
)
from _lcm.execution.workspace_planning import BOOTSTRAP_TILE_WIDTH_CAP
from _lcm.shock_overrides import CurrentIIDOverride, supplied_group_values
from _lcm.shock_registry import ShockBinding, law_input_validity
from _lcm.simulation.program_types import agent_axis
from _lcm.typing import (
    FlatParams,
    ProjectionOperands,
    PytreeValue,
    QueryArguments,
    QueryKey,
)
from _lcm.utils.containers import by_position, unique_in_order
from _lcm.utils.dispatchers import vary_carry_like_body
from lcm.shocks import (
    BaseInnovations,
    Discrete,
    LawInput,
    PhysicalValues,
    ShockGroupName,
    ShockName,
    Uniform,
)
from lcm.typing import BoolND, FloatND, IntND, ReferenceName, RegimeName, StateName
lazy from _lcm.composition_queries import acting_kinds, bind_composition_query_graph
lazy from _lcm.current_iid import CurrentIIDPlan
lazy from _lcm.engine import Regime
lazy from _lcm.policy_queries import QueryKind, ScalarPolicyQueries
lazy from _lcm.simulation.programs import _AgentTiled, _ArgumentsBoundAtDispatch
lazy from _lcm.solution.contract import SolverBuildContext
lazy from _lcm.time import coordinate_kind
lazy from lcm.exceptions import UnsupportedOperationError

type CompositionFramePayload = tuple[
    frozendict[str, FloatND | IntND],
    frozendict[str, FloatND],
    frozendict[str, FloatND],
    AdmittedGroupParams,
    GroupOperands[LawInput],
    frozendict[str, FloatND],
    BoolND,
    frozendict[str, BoolND],
]
type OriginalCompositionOutput = tuple[
    tuple[FloatND, IntND, BoolND, BoolND, IntND],
    CompositionFramePayload,
    frozendict[str, frozendict[str, FloatND | IntND]],
    frozendict[str, FloatND],
]
type ParticipatingCompositionOutput = tuple[
    tuple[FloatND, IntND, BoolND, BoolND, IntND],
    CompositionFramePayload,
    frozendict[str, FloatND | IntND],
]


@dataclass(frozen=True, kw_only=True)
class CompositionSimulationPlan:
    """Original Full choice and revealed destination acting policies."""

    full: ScalarPolicyQueries | None
    """Original-source choice, priced with its prescribed caller information."""
    participating: frozendict[RegimeName, ScalarPolicyQueries]
    """Final-regime policies after revelation; no second Full decision.

    Each acts in the problem its movers were priced at: Raw after an ordinary
    composition action, Participating after consent.
    """
    original_physical_names: tuple[str, ...] = ()
    """Columns produced by the original full query, including observations."""
    physical_names: tuple[str, ...] = ()
    """Own physical columns consumed by this actor's acting policy."""
    fixed_flat_params: FlatParams = frozendict({})
    """All bound query-context operands, retaining their canonical namespace."""

    @property
    def final_actors(self) -> tuple[RegimeName, ...]:
        """Direct destinations that act at the current step."""
        if self.full is None:
            return ()
        definitions = self.full.definitions
        root = definitions[self.full.root]
        return unique_in_order(
            tuple(
                definitions[query].read.target
                for _, _, query in root.composition_routes
                if definitions[query].landing is None
            )
        )

    @property
    def later_landings(self) -> tuple[tuple[int, RegimeName], ...]:
        """Direct destinations deciding at their own later occurrence."""
        if self.full is None:
            return ()
        definitions = self.full.definitions
        return tuple(
            (step, definitions[query].read.target)
            for _, _, query in definitions[self.full.root].composition_routes
            if (step := definitions[query].landing) is not None
        )

    def with_fixed_params(self, *, fixed_flat_params: FlatParams) -> Self:
        """Bind target operands without assuming they are ordinary edge targets."""
        return replace(
            self,
            fixed_flat_params=frozendict(
                {
                    owner: frozendict(values)
                    for owner, values in fixed_flat_params.items()
                }
            ),
        )


def install_composition_simulation_queries(
    *,
    canonical_regimes: frozendict[RegimeName, Regime],
    contexts: frozendict[RegimeName, SolverBuildContext],
    original_periods_by_regime: frozendict[RegimeName, tuple[int, ...]],
) -> frozendict[RegimeName, Regime]:
    """Bind phase-correct agent queries after every canonical context exists.

    This builds genuine forward programs beside the ordinary actor programs. A
    query-only counterparty remains a transient reader, not a simulated occupant.
    """
    contexts = frozendict(
        {
            owner: replace(
                context,
                current_iid_plans=frozendict(
                    {
                        period: CurrentIIDPlan.create(
                            group_order=context.current_iid_draw_plan.group_order,
                            bindings=context.current_iid_draw_plan.bindings,
                            age=context.ages.exact_values[period],
                            coordinate_kind=coordinate_kind(context.ages),
                        )
                        for period in context.Q_and_F_functions
                    }
                )
                if context.current_iid_draw_plan is not None
                else frozendict({}),
            )
            for owner, context in contexts.items()
        }
    )
    original_actors = {
        (owner, period)
        for owner, context in contexts.items()
        for period in context.Q_and_F_functions
        if period in canonical_regimes[owner].simulation.programs.decision
        and period in original_periods_by_regime.get(owner, ())
    }
    roots = {
        (owner, period)
        for owner, period in original_actors
        if contexts[owner].user_regimes_at(period=period)[owner].composition_action
        is not None
    }

    def by_period_and_id(pair: tuple[RegimeName, int]) -> tuple[int, int]:
        owner, period = pair
        return period, canonical_regimes[owner].regime_id

    full_queries = {}
    actors = set(roots)
    for owner, period in by_position(items=frozenset(roots), position=by_period_and_id):
        definitions, root = bind_composition_query_graph(
            contexts=contexts,
            canonical_regimes=canonical_regimes,
            root=owner,
            period=period,
            phase="simulate",
        )
        full_queries[owner, period] = ScalarPolicyQueries(
            definitions=definitions, root=root, period=period
        )
        # A member who leaves for a later stage acts there, not here.
        actors.update(
            (definitions[query].read.target, period)
            for targets in definitions[root].composition_action_targets.values()
            for query in targets.values()
            if definitions[query].landing is None
        )
    for owner, period in by_position(
        items=frozenset((actors & original_actors) - full_queries.keys()),
        position=by_period_and_id,
    ):
        definitions, root = bind_composition_query_graph(
            contexts=contexts,
            canonical_regimes=canonical_regimes,
            root=owner,
            period=period,
            phase="simulate",
        )
        full_queries[owner, period] = ScalarPolicyQueries(
            definitions=definitions, root=root, period=period
        )
    kinds = acting_kinds(
        contexts=contexts,
        readers=tuple(
            (owner, queries.definitions, queries.root, queries.period)
            for owner, p in by_position(
                items=frozenset(full_queries), position=by_period_and_id
            )
            for queries in (full_queries[owner, p],)
        ),
    )
    participating = {}
    for owner, period in by_position(
        items=frozenset(actors), position=by_period_and_id
    ):
        definitions, root = bind_composition_query_graph(
            contexts=contexts,
            canonical_regimes=canonical_regimes,
            root=owner,
            period=period,
            phase="simulate",
            kind=kinds.get((owner, period), QueryKind.PARTICIPATING),
        )
        participating[owner, period] = ScalarPolicyQueries(
            definitions=definitions, root=root, period=period
        )
    updated = dict(canonical_regimes)
    for owner, period in by_position(
        items=frozenset(actors), position=by_period_and_id
    ):
        queries = full_queries.get((owner, period))
        actor_queries = participating[owner, period]
        draw = contexts[owner].current_iid_draw_plan or CurrentIIDDrawPlan(
            group_order=(), bindings=frozendict()
        )
        uniform_bases = frozendict(
            {
                name: isinstance(law, Uniform | Discrete)
                for reader in (queries or actor_queries,)
                for node in reader.definitions.values()
                for binding in (
                    ()
                    if node.context.current_iid_draw_plan is None
                    else node.context.current_iid_draw_plan.bindings.values()
                )
                if node.read.policy_information & binding.group.shocks.keys()
                for name, law in binding.group.shocks.items()
            }
        )
        regime = updated[owner]
        programs = regime.simulation.programs
        plan = CompositionSimulationPlan(
            full=queries,
            participating=frozendict(
                {
                    actor: query
                    for (actor, p), query in participating.items()
                    if p == period
                }
            ),
            original_physical_names=frame_physical_names(
                queries=queries, draw=_query_draw(queries=queries, draw=draw)
            )
            if queries is not None
            else (),
            physical_names=_query_draw(queries=actor_queries, draw=draw).physical_names,
        )
        updated[owner] = replace(
            regime,
            simulation=replace(
                regime.simulation,
                composition_queries=frozendict(
                    {**regime.simulation.composition_queries, period: plan}
                ),
                programs=replace(
                    programs,
                    exit_full=frozendict(
                        {
                            **programs.exit_full,
                            **(
                                {
                                    period: composition_policy_program(
                                        queries=queries,
                                        draw=draw,
                                        uniform_bases=uniform_bases,
                                        original=True,
                                    )
                                }
                                if queries is not None
                                else {}
                            ),
                        }
                    ),
                    exit_participating=frozendict(
                        {
                            **programs.exit_participating,
                            period: composition_policy_program(
                                queries=participating[owner, period],
                                draw=draw,
                                uniform_bases=uniform_bases,
                                original=False,
                            ),
                        }
                    ),
                ),
            ),
        )
    return frozendict(updated)


def _query_draw(
    *, queries: ScalarPolicyQueries, draw: CurrentIIDDrawPlan
) -> CurrentIIDDrawPlan:
    """Keep joint groups only when this actual policy demands their physical law."""
    information = queries.definitions[queries.root].read.policy_information
    order = tuple(
        name
        for name in draw.group_order
        if information & draw.bindings[name].group.shocks.keys()
    )
    return CurrentIIDDrawPlan(
        group_order=order,
        bindings=frozendict({name: draw.bindings[name] for name in order}),
    )


def query_producing_bindings(
    *, queries: ScalarPolicyQueries
) -> frozendict[ShockGroupName, ShockBinding]:
    """Name actual frame producers, excluding hidden pricing quadrature."""
    root = queries.definitions[queries.root]
    draw = root.context.current_iid_draw_plan or CurrentIIDDrawPlan(
        group_order=(), bindings=frozendict()
    )
    producing = dict(_query_draw(queries=queries, draw=draw).bindings)
    for group in root.observation_groups:
        producer = root.observation_sources[group]
        producing_draw = queries.definitions[producer].context.current_iid_draw_plan
        if producing_draw is None:
            raise ValueError("An observation producer must own its declared shock law.")
        producing[group] = producing_draw.bindings[group]
    return frozendict(producing)


def _realise_frame(
    *,
    draw: CurrentIIDDrawPlan,
    keys: frozendict[ShockName, jax.Array],
    group_params: AdmittedGroupParams,
    arguments: frozendict[ReferenceName, PytreeValue],
    overrides: frozendict[ShockName, CurrentIIDOverride],
    held_bases: frozendict[ShockName, FloatND] = frozendict({}),
    produced: frozendict[ShockName, BoolND] = frozendict({}),
) -> CurrentIIDDrawFrame:
    """Apply gathered tags only until an original producing context owns the base."""
    selected = {
        name: item for name, item in overrides.items() if name in draw.physical_names
    }
    return draw.realise(
        keys=keys,
        group_params=group_params,
        arguments=arguments,
        held_bases=held_bases,
        overrides=frozendict(
            {
                name: BaseInnovations(values=cast("FloatND", item.values))
                if item.kind == "base"
                else PhysicalValues(values=cast("FloatND | IntND", item.values))
                for name, item in selected.items()
            }
        ),
        override_active=frozendict(
            {
                name: cast("BoolND", item.active)
                & ~jnp.asarray(produced.get(name, False))
                for name, item in selected.items()
            }
        ),
    )


class PreparedCompositionDecision(NamedTuple):
    """The final actor's decision, already selected before any transition."""

    indices: IntND
    value: FloatND
    physical: frozendict[str, FloatND | IntND]
    reported_shocks: frozendict[str, FloatND | IntND]


@dataclass(frozen=True, kw_only=True)
class OriginalCompositionDecision:
    """Evaluate one original occupant without changing its entry context.

    Named keys include target-only innovations, but their physical transforms
    remain owned by the actual mapped query. Custody alone conveys no information.
    """

    queries: ScalarPolicyQueries
    draw: CurrentIIDDrawPlan
    uniform_bases: frozendict[str, bool]

    def __call__(
        self,
        *,
        states: frozendict[str, FloatND | IntND],
        keys: frozendict[str, jax.Array],
        group_params: AdmittedGroupParams,
        query_arguments: frozendict[QueryKey, QueryArguments],
        _holders: BoolND,
        overrides: frozendict[ShockName, CurrentIIDOverride] = frozendict({}),
    ) -> OriginalCompositionOutput:
        """Publish the source frame and the destination coordinates replay validates."""
        fixed = query_arguments[self.queries.root]
        source = frozendict({**states, "period": fixed["period"], "age": fixed["age"]})
        frame = _realise_frame(
            draw=self.draw,
            keys=keys,
            group_params=group_params,
            arguments=source,
            overrides=overrides,
        )
        # Every extra innovation uses the very same scalar producer as realise.
        # No target law is evaluated against an original source's state pool.
        extra = {
            name: _draw_base_value(key=keys[name], uniform=uniform)
            for name, uniform in self.uniform_bases.items()
            if name not in frame.addressed_bases
        }
        frame = frame._replace(
            addressed_bases=frozendict({**extra, **frame.addressed_bases}),
            held_bases=frozendict({**extra, **frame.held_bases}),
        )
        root = self.queries.definitions[self.queries.root]
        frame = _observe_query_frame(
            queries=self.queries,
            states=states,
            query_arguments=query_arguments,
            frame=frame,
            keys=keys,
            group_params=group_params,
            overrides=overrides,
        )
        answer, updates = self.queries.evaluate(
            states=states, arguments=query_arguments, frame=frame
        )
        projections = (
            {self.queries.root: frozendict(updates)} if root.state_updates else {}
        )
        adjustments = {}
        # A read several composition action IDs share, such as a member's read at the
        # default of a transfer its projection ignores, lands every row taking any of
        # them and pays the adjustment of the ID taken.
        chosen: dict[str, BoolND] = {}
        for identifier, _, query in root.composition_routes:
            chosen[query] = chosen.get(query, jnp.asarray(a=False)) | (
                answer[1] == identifier
            )
        for identifier, member, query in root.composition_routes:
            node = self.queries.definitions[query]
            selected = answer[1] == identifier
            helper = root.composition_action_adjustments.get(identifier, {}).get(member)
            operands = {
                **fixed,
                **cast("ProjectionOperands", fixed["_lcm_query_projection"]),
                **states,
                **frame.physical,
            }
            # A bare Python zero produces a weak array whose compiled out_info
            # drops that flag, forcing another route specialization at dispatch.
            adjustments[query] = (
                adjustments.get(query, jnp.asarray(0.0, dtype=float))
                if helper is None
                else jnp.where(
                    selected,
                    cast(
                        "FloatND",
                        helper(
                            **{
                                name: operands[name]
                                for name in signature(helper).parameters
                            }
                        ),
                    ),
                    adjustments.get(query, 0.0),
                )
            )
            if query in projections:
                continue
            # A composition action evaluates only its selected destination
            # projection.
            project_here = chosen[query]

            # An agent that does not land here takes the neutral payload. Batched
            # over agents the condition becomes a select, so the projection is
            # evaluated for every agent of a block and discarded where unused.
            def project(*, query: str = query) -> frozendict[str, FloatND | IntND]:
                return frozendict(
                    self.queries.project(
                        query=query,
                        states=states,
                        arguments=query_arguments,
                        frame=frame,
                    )
                )

            neutral = vary_carry_like_body(
                body=lambda _carry, project=project: project(),
                carry=frozendict(
                    {
                        name: jnp.zeros((), dtype=grid.dtype)
                        for name, grid in node.context.state_action_space.states.items()
                    }
                ),
            )
            projections[query] = jax.lax.cond(
                project_here,
                project,
                lambda neutral=neutral: neutral,
            )
        return (
            answer,
            _frame_output(frame=frame),
            frozendict(projections),
            frozendict(adjustments),
        )


@dataclass(frozen=True, kw_only=True)
class RevealedCompositionDecision:
    """Act in the final regime using held original-row innovations."""

    queries: ScalarPolicyQueries
    draw: CurrentIIDDrawPlan
    uniform_bases: frozendict[str, bool]

    def __call__(
        self,
        *,
        states: frozendict[str, FloatND | IntND],
        keys: frozendict[str, jax.Array],
        held_bases: frozendict[str, FloatND],
        group_params: AdmittedGroupParams,
        query_arguments: frozendict[QueryKey, QueryArguments],
        _holders: BoolND,
        taste_keys: frozendict[str, jax.Array],
        overrides: frozendict[ShockName, CurrentIIDOverride],
        produced: frozendict[ShockName, BoolND],
    ) -> ParticipatingCompositionOutput:
        """Reveal target physical values, then run Participating exactly once."""
        query_arguments = frozendict(
            {
                name: frozendict(
                    {
                        **row,
                        **(
                            {"taste_shock_key": taste_keys[name]}
                            if name in taste_keys
                            else {}
                        ),
                    }
                )
                for name, row in query_arguments.items()
            }
        )
        fixed = query_arguments[self.queries.root]
        frame = _realise_frame(
            draw=self.draw,
            keys=keys,
            group_params=group_params,
            arguments=frozendict(
                {**states, "period": fixed["period"], "age": fixed["age"]}
            ),
            overrides=overrides,
            held_bases=held_bases,
            produced=produced,
        )
        frame = frame._replace(
            addressed_bases=frozendict(
                {
                    name: _draw_base_value(key=keys[name], uniform=uniform)
                    for name, uniform in self.uniform_bases.items()
                }
            ),
            held_bases=frozendict(
                {
                    name: frame.held_bases[name]
                    if name in frame.held_bases
                    else held_bases[name]
                    for name in self.uniform_bases
                }
            ),
        )
        frame = _observe_query_frame(
            queries=self.queries,
            states=states,
            query_arguments=query_arguments,
            frame=frame,
            keys=keys,
            group_params=group_params,
            overrides=overrides,
            produced=produced,
        )
        answer, updates = self.queries.evaluate(
            states=states, arguments=query_arguments, frame=frame
        )
        return answer, _frame_output(frame=frame), frozendict(updates)


def _observe_query_frame(
    *,
    queries: ScalarPolicyQueries,
    states: frozendict[str, FloatND | IntND],
    query_arguments: frozendict[QueryKey, QueryArguments],
    frame: CurrentIIDDrawFrame,
    keys: frozendict[str, jax.Array],
    group_params: AdmittedGroupParams,
    overrides: frozendict[ShockName, CurrentIIDOverride],
    produced: frozendict[ShockName, BoolND] = frozendict({}),
    supplied_only: bool = False,
) -> CurrentIIDDrawFrame:
    """Transform only explicit observations in their exact producing context."""
    root = queries.definitions[queries.root]
    for group in root.observation_groups:
        producer = root.observation_sources[group]
        if producer == queries.root:
            continue
        active = queries.observation_available(
            query=queries.root,
            group=group,
            states=states,
            arguments=query_arguments,
            frame=frame,
        )
        produce = partial(
            _produce_observed_group,
            queries=queries,
            states=states,
            query_arguments=query_arguments,
            frame=frame,
            keys=keys,
            group_params=group_params,
            group=group,
            producer=producer,
            overrides=overrides,
            produced=produced,
            supplied_only=supplied_only,
        )
        # Abstract tracing fixes the exact output tree without executing an
        # inactive projection or physical law. The false payload is never an
        # observation: the independent availability leaves below say so.
        prototype = jax.eval_shape(produce)
        neutral = CurrentIIDDrawFrame(
            *jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), prototype)
        )._replace(valid=jnp.asarray(a=True))
        neutral_payload = _frame_output(frame=neutral)
        observed_frame = CurrentIIDDrawFrame(
            *jax.lax.cond(active, produce, lambda neutral=neutral_payload: neutral)
        )
        observed = {
            name: value
            for name, value in observed_frame.physical.items()
            if name in root.read.policy_information
        }
        frame = frame._replace(
            physical=frozendict({**frame.physical, **observed}),
            source_params=frozendict(
                {**frame.source_params, **observed_frame.source_params}
            ),
            source_inputs=frozendict(
                {**frame.source_inputs, **observed_frame.source_inputs}
            ),
            information_available=frozendict(
                {
                    **frame.information_available,
                    **frozendict.fromkeys(observed, active),
                }
            ),
            valid=frame.valid & observed_frame.valid,
            held_bases=frozendict(
                {
                    **frame.held_bases,
                    **{
                        name: jnp.where(active, base, frame.held_bases[name])
                        for name, base in observed_frame.held_bases.items()
                    },
                }
            ),
        )
    return frame


def _produce_observed_group(
    *,
    queries: ScalarPolicyQueries,
    states: frozendict[str, FloatND | IntND],
    query_arguments: frozendict[QueryKey, QueryArguments],
    frame: CurrentIIDDrawFrame,
    keys: frozendict[str, jax.Array],
    group_params: AdmittedGroupParams,
    group: str,
    producer: str,
    overrides: frozendict[ShockName, CurrentIIDOverride],
    produced: frozendict[ShockName, BoolND],
    supplied_only: bool = False,
) -> CompositionFramePayload:
    """Return the producer's numerical leaves across JAX's metadata boundary."""
    node = queries.definitions[producer]
    producing_states = queries.observation_inputs(
        query=queries.root,
        group=group,
        states=states,
        arguments=query_arguments,
        frame=frame,
    )
    fixed = query_arguments[producer]
    draw = node.context.current_iid_draw_plan
    if draw is None:
        raise ValueError("An observation producer must own its declared shock law.")
    binding = draw.bindings[group]
    if supplied_only:
        supplied = group_params.get(group, frozendict())
        params = law_parameters(params=supplied)
        inputs = _law_inputs(
            binding=binding,
            arguments=frozendict(
                {
                    **producing_states,
                    # Canonical query metadata binds these scalar clock arrays.
                    "period": cast("IntND", fixed["period"]),
                    "age": cast("FloatND", fixed["age"]),
                }
            ),
            params=params,
        )
        names = binding.group.shocks.keys() & overrides.keys()
        if (
            any(overrides[name].kind == "base" for name in names)
            and names != binding.group.shocks.keys()
        ):
            identity = binding.group._has_identity_correlation(params=params)  # noqa: SLF001 - seedless completeness proof only
            if not isinstance(identity, bool) or not identity:
                raise UnsupportedOperationError(
                    f"Seedless mapped group {group!r} requires a complete base frame."
                )
        physical, valid = supplied_group_values(
            group=binding.group,
            supplied=frozendict(
                {
                    name: BaseInnovations(values=cast("FloatND", item.values))
                    if item.kind == "base"
                    else PhysicalValues(values=cast("FloatND | IntND", item.values))
                    for name, item in overrides.items()
                    if name in binding.group.shocks
                }
            ),
            params=params,
            inputs=inputs,
            admitted_correlation_support=cast(
                "BoolND | None", supplied.get(CORRELATION_SUPPORT_ARGUMENT)
            ),
        )
        return _frame_output(
            frame=CurrentIIDDrawFrame(
                physical=physical,
                addressed_bases=frozendict({}),
                held_bases=frozendict({}),
                source_params=frozendict(
                    {group: source_law_params(binding=binding, supplied=supplied)}
                ),
                source_inputs=frozendict({group: inputs}),
                recovery_error=frozendict({}),
                valid=valid & law_input_validity(binding=binding, inputs=inputs),
            )
        )
    return _frame_output(
        frame=_realise_frame(
            draw=CurrentIIDDrawPlan(
                group_order=(group,), bindings=frozendict({group: binding})
            ),
            keys=keys,
            group_params=group_params,
            arguments=frozendict(
                {
                    **producing_states,
                    "period": fixed["period"],
                    "age": fixed["age"],
                }
            ),
            overrides=overrides,
            held_bases=frame.held_bases,
            produced=frozendict(
                {
                    name: jnp.asarray(produced.get(name, False))
                    | (
                        frame.information_available.get(name, jnp.asarray(a=True))
                        if name in frame.physical
                        else jnp.asarray(a=False)
                    )
                    for name in binding.group.shocks
                }
            ),
        )
    )


def _frame_output(*, frame: CurrentIIDDrawFrame) -> CompositionFramePayload:
    """Keep one declared leaf roster for ordinary, base and physical inputs."""
    return (
        frame.physical,
        frame.addressed_bases,
        frame.held_bases,
        frame.source_params,
        frame.source_inputs,
        frozendict(
            {
                name: frame.recovery_error.get(name, jnp.asarray(0.0))
                for name in frame.physical
            }
        ),
        frame.valid,
        frame.information_available,
    )


@dataclass(frozen=True, kw_only=True)
class _BatchedCompositionDecision:
    """Give JAX's positional batching boundary one explicit argument tree."""

    body: Callable[..., OriginalCompositionOutput | ParticipatingCompositionOutput]

    def __call__(
        self, **arguments: PytreeValue
    ) -> OriginalCompositionOutput | ParticipatingCompositionOutput:
        """Evaluate one agent; batched, evaluate agents in vectorized blocks."""
        decision = jax.custom_batching.custom_vmap(
            partial(_evaluate_composition_decision, body=self.body)
        )
        decision.def_vmap(
            partial(_evaluate_composition_decision_blocks, body=self.body)
        )
        return decision(frozendict(arguments))


# keyword-only-exempt: library-callback=jax.custom_batching.custom_vmap
def _evaluate_composition_decision(
    arguments: frozendict[str, PytreeValue],
    *,
    body: Callable[..., OriginalCompositionOutput | ParticipatingCompositionOutput],
) -> OriginalCompositionOutput | ParticipatingCompositionOutput:
    """Evaluate one canonical agent body."""
    return body(**arguments)


# keyword-only-exempt: library-callback=jax.custom_batching.custom_vmap.def_vmap
def _evaluate_composition_decision_blocks(
    axis_size: int,
    in_batched: list[PytreeValue],  # noqa: IMM001 - jax custom_vmap passes the batched flags as a list
    arguments: frozendict[str, PytreeValue],
    *,
    body: Callable[..., OriginalCompositionOutput | ParticipatingCompositionOutput],
) -> tuple[OriginalCompositionOutput | ParticipatingCompositionOutput, PytreeValue]:
    """Vectorize the body over blocks of agents and loop over the blocks.

    Vectorized, the body's per-agent scalar conditions become selects: every
    branch runs for each agent of a block and only the taken branch's result
    reaches that agent. Draws read each agent's own key, and a key
    implementation that needs scalar dispatch keeps its own per-agent loop.

    A block holds at most `BOOTSTRAP_TILE_WIDTH_CAP` agents, so the workspace of
    the selects stays bounded whatever tile width the planner admits; the compiled
    program's memory profile still decides that admission. Blocks are balanced and
    the last one is padded with copies of the last agent, which are dropped, so
    the body is traced once. Every reshape names its sizes, so a per-agent array
    without elements keeps its shape through the blocks.
    """
    leaves, treedef = jax.tree.flatten(arguments)
    flags = jax.tree.leaves(in_batched[0])
    n_blocks = -(-axis_size // BOOTSTRAP_TILE_WIDTH_CAP)
    width = -(-axis_size // n_blocks)
    n_padding = n_blocks * width - axis_size

    def evaluate_agent(
        rows: tuple[PytreeValue, ...],
    ) -> OriginalCompositionOutput | ParticipatingCompositionOutput:
        supplied = iter(rows)
        merged = [
            next(supplied) if batched else leaf
            for leaf, batched in zip(leaves, flags, strict=True)
        ]
        return body(**jax.tree.unflatten(treedef, merged))

    rows = tuple(leaf for leaf, batched in zip(leaves, flags, strict=True) if batched)
    if n_blocks == 1:
        out = jax.vmap(evaluate_agent)(rows)
    else:
        blocks = tuple(
            jnp.concatenate([leaf, jnp.repeat(leaf[-1:], n_padding, axis=0)]).reshape(
                n_blocks, width, *leaf.shape[1:]
            )
            for leaf in rows
        )
        out = jax.tree.map(
            lambda leaf: leaf.reshape(n_blocks * width, *leaf.shape[2:])[:axis_size],
            jax.lax.map(jax.vmap(evaluate_agent), blocks),
        )
    return out, jax.tree.map(lambda _: True, out)


def frame_physical_names(
    *, queries: ScalarPolicyQueries, draw: CurrentIIDDrawPlan
) -> tuple[str, ...]:
    """Append observed columns in observation group and shock order."""
    root = queries.definitions[queries.root]
    bindings = query_producing_bindings(queries=queries)
    return unique_in_order(
        (
            *draw.physical_names,
            *(
                name
                for group in root.observation_groups
                for name in bindings[group].group.order
                if name in root.read.policy_information
            ),
        )
    )


def composition_policy_program(
    *,
    queries: ScalarPolicyQueries,
    draw: CurrentIIDDrawPlan,
    uniform_bases: frozendict[str, bool],
    original: bool,
) -> CoreProgram:
    """Declare the native agent program and every retained draw-frame leaf."""
    name = "simulate_exit_full" if original else "simulate_exit_participating"
    draw = _query_draw(queries=queries, draw=draw)
    body = (
        OriginalCompositionDecision(
            queries=queries, draw=draw, uniform_bases=uniform_bases
        )
        if original
        else RevealedCompositionDecision(
            queries=queries, draw=draw, uniform_bases=uniform_bases
        )
    )
    agent_inputs = ("states", "keys", "_holders", "overrides") + (
        () if original else ("taste_keys", "held_bases", "produced")
    )
    root = queries.definitions[queries.root]
    producing_bindings = query_producing_bindings(queries=queries)
    physical_names = frame_physical_names(queries=queries, draw=draw)
    frame_roles = (
        frozendict.fromkeys(physical_names, "physical_shock"),
        frozendict.fromkeys(uniform_bases, "addressed_base"),
        frozendict.fromkeys(uniform_bases, "held_base"),
        frozendict(
            {
                name: frozendict.fromkeys(
                    (
                        *sorted(binding.params_template),
                        *(
                            (CORRELATION_SUPPORT_ARGUMENT,)
                            if binding.group.correlation is None
                            else ()
                        ),
                    ),
                    "source_law_parameter",
                )
                for name, binding in producing_bindings.items()
            }
        ),
        frozendict(
            {
                name: frozendict.fromkeys(
                    (
                        *binding.state_input_order,
                        "period",
                        "age",
                        *binding.helper_order,
                    ),
                    "source_law_input",
                )
                for name, binding in producing_bindings.items()
            }
        ),
        frozendict.fromkeys(physical_names, "physical_recovery_error"),
        "law_validity",
        frozendict(
            {
                name: "producing_context_available"
                for group, producer in root.observation_sources.items()
                if producer != queries.root
                for name in producing_bindings[group].group.order
                if name in root.read.policy_information
            }
        ),
    )
    answer_roles = (
        "decision_value",
        "action_index",
        "support",
        "integrity",
        "landing_count",
    )
    targets = {
        query
        for members in root.composition_action_targets.values()
        for query in members.values()
    }
    roles = (
        (
            answer_roles,
            frame_roles,
            frozendict(
                {
                    **(
                        {
                            queries.root: frozendict.fromkeys(
                                root.state_updates, "projected_current_state"
                            )
                        }
                        if root.state_updates
                        else {}
                    ),
                    **{
                        query: frozendict.fromkeys(
                            queries.definitions[query].read.projection,
                            "projected_current_state",
                        )
                        for query in targets
                    },
                }
            ),
            frozendict.fromkeys(targets, "source_utility_adjustment"),
        )
        if original
        else (
            answer_roles,
            frame_roles,
            frozendict.fromkeys(root.state_updates, "projected_current_state"),
        )
    )
    return CoreProgram(
        name=name,
        function=_AgentTiled(
            func=with_signature(
                _BatchedCompositionDecision(body=body),
                args=list(signature(body).parameters),
                enforce=False,
            ),
            agent_arg_names=agent_inputs,
        ),
        argument_builder=_ArgumentsBoundAtDispatch(
            program_name=name, agent_arg_names=agent_inputs
        ),
        requirements=CoreExecutionRequirements(
            tiled_axes=(agent_axis(state_names=()),),
            value_reads=queries.value_reads(core_key=name),
        ),
        output_roles=roles,
        disposition=CoreExecutionDisposition.PLANNED,
    )


class CompositionRoute(NamedTuple):
    """One selected member's exact original-source to final-actor route."""

    source: RegimeName
    target: RegimeName
    identifier: int
    source_role: int | None
    target_role: int
    projection: str
    """Key of the exact producer query, retaining mapped-law provenance."""


type CompositionRouteFields = tuple[RegimeName, RegimeName, int, int | None, int, str]


def route_original_agents(
    *,
    original_regime_ids: IntND,
    original_roles: IntND,
    original_states: frozendict[RegimeName, frozendict[str, FloatND | IntND]],
    decisions: frozendict[RegimeName, IntND],
    projections: frozendict[str, frozendict[str, FloatND | IntND]],
    adjustments: frozendict[str, FloatND],
    routes: tuple[CompositionRouteFields, ...],
    regime_ids: frozendict[RegimeName, IntND | int],
    state_updates: tuple[tuple[RegimeName, str], ...] = (),
) -> tuple[
    IntND,
    IntND,
    frozendict[RegimeName, frozendict[str, FloatND | IntND]],
    BoolND,
    FloatND,
]:
    """Apply every route against immutable original membership and state.

    In particular, a row entering a regime whose original occupants leave cannot take
    that regime's composition action. Its destination coordinates came from the original
    source's bound projection, before any row's state or membership was changed.

    Each route reads the original membership. The result carries one immutable
    mapping of state arrays per regime.
    """
    final_ids = original_regime_ids
    final_roles = original_roles
    states = {name: dict(values) for name, values in original_states.items()}
    moved = jnp.zeros_like(original_regime_ids, dtype=jnp.bool_)
    paid = jnp.zeros_like(original_regime_ids, dtype=jnp.asarray(0.0).dtype)
    for source, target, identifier, source_role, target_role, projection in routes:
        selected = (original_regime_ids == regime_ids[source]) & (
            decisions[source] == identifier
        )
        if source_role is not None:
            selected &= original_roles == source_role
        final_ids = jnp.where(selected, regime_ids[target], final_ids)
        final_roles = jnp.where(selected, target_role, final_roles)
        moved |= selected
        paid = jnp.where(selected, adjustments[projection], paid)
        for name, value in projections[projection].items():
            states[target][name] = jnp.where(selected, value, states[target][name])
    for source, projection in state_updates:
        retained = (original_regime_ids == regime_ids[source]) & ~moved
        for name, value in projections[projection].items():
            states[source][name] = jnp.where(retained, value, states[source][name])
    return (
        final_ids,
        final_roles,
        frozendict({name: frozendict(values) for name, values in states.items()}),
        moved,
        paid,
    )


def apply_retained_state_updates(
    *,
    states: frozendict[StateName, FloatND | IntND],
    updates: frozendict[StateName, FloatND | IntND],
    holders: BoolND,
) -> frozendict[StateName, FloatND | IntND]:
    """Apply a final actor's selected coordinates only to its moving rows."""
    return frozendict(
        {
            name: jnp.where(holders, updates[name], value) if name in updates else value
            for name, value in states.items()
        }
    )
