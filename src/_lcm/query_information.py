"""Finite physical information support for canonical typed policy producers.

Each producer prices its own selected policy over its hidden rows. Ancestor
information axes remain transient native outputs until their actual caller
selects a policy; only the occupant root integrates into a durable value bank.
"""

import functools
import hashlib
import inspect
import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import NoReturn, cast

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

from _lcm.current_iid import (
    CURRENT_IID_ARGUMENT,
    CURRENT_IID_NODES_ARGUMENT,
    CURRENT_IID_ROWS_ARGUMENT,
    AdmittedGroupParams,
    CurrentIIDDrawFrame,
    CurrentIIDPlan,
    NodeOperands,
)
from _lcm.policy_queries import (
    _DRAWS,
    _ROW_BATCH,
    _STEP_LANES,
    OutsideTable,
    PolicyAnswer,
    QueryKind,
    QueryNode,
    StayTable,
)
from _lcm.probability import (
    exact_product,
    is_represented_zero,
    scaled_exact_product,
)
from _lcm.shock_registry import ShockBinding
from _lcm.simulation.random_address import inverse_cdf_index
from _lcm.typing import (
    ProjectionOperands,
    PytreeValue,
    QAndFKwargs,
    QueryArguments,
    QueryKey,
    ReadOnlyHostArray,
)
from _lcm.utils.containers import in_message_order
from _lcm.utils.counts import sum_counts
from _lcm.utils.dispatchers import vary_carry_like_body
from _lcm.utils.functools import call_with_declared_arguments
from _lcm.zero_safe import factored_weighted_term
from lcm.exceptions import RegimeInitializationError
from lcm.shocks import (
    Discrete,
    MonteCarlo,
    NodeSet,
    QuasiMonteCarlo,
    ShockGroupName,
    ShockName,
    _ordered_laws,
)
from lcm.typing import BoolND, FloatND, IntND
lazy from _lcm.composition_queries import _Available
lazy from _lcm.current_iid import law_informativeness, law_parameters
lazy from _lcm.outside_values import read_outside_value
lazy from _lcm.policy_queries import (
    _PHYSICAL_CONTEXTS,
    _PROJECTION,
    _mapped_query_states,
    _observation_available,
    _observation_inputs,
    _query_availability,
    _query_cell,
    _query_landing_checks,
    map_lanes,
    query_arguments,
    stay_table,
)
lazy from _lcm.utils.functools import ComposedProjection

type SourceStates = frozendict[str, FloatND | IntND]
type Frames = frozendict[str, CurrentIIDDrawFrame]
type Dependencies = frozendict[QueryKey, PolicyAnswer]
# The node of each shock group a frame enumerates, per row of the frame.
type Codes = frozendict[ShockGroupName, IntND]
# Each ancestor's codes at the row its descendants are evaluated for, by query key.
type FrameCodes = frozendict[QueryKey, Codes]


def support_size(*, node: QueryNode, period: int) -> int:
    """Return the declared finite row count without materializing physical draws."""
    plan = node.context.current_iid_plans.get(period)
    size = 1 if plan is None else plan.indices.shape[0]
    if node.sample is not None:
        return size * draw_rows(node=node)
    return size * math.prod(node.observation_counts)


def draw_rows(*, node: QueryNode) -> int:
    """Rows a drawn query gives each kept row: its samples, and one more that
    carries the mass where no composition action is available when its draws
    avoid that mass.
    """
    rule, _ = _sample(node=node)
    return rule.n + (node.draw_condition is not None)


def default_chunk_size(*, definitions: frozendict[QueryKey, QueryNode]) -> int:
    """Return the source cells per chunk that fill one step with the widest query.

    A step holds chunk-times-row-batch lanes. A graph whose widest query has few
    rows fills that step only with more cells, so its chunk grows until the
    widest query's rows times the chunk reach the lane target. A chunk is never
    narrower than the row batch floor. A stored outside read gathers its value
    instead of evaluating its rows, so its rows do not count.
    """
    rows = max(
        support_size(node=node, period=node.read.period)
        for node in definitions.values()
        if node.outside_value is None
    )
    # ponytail: the padded last position of a wider chunk can pass int32 where a
    # 64-cell chunk's would not; cap the chunk by the source count if that bites.
    return max(_ROW_BATCH, _STEP_LANES // rows)


@functools.cache
def _uniforms(
    *, rule: MonteCarlo | QuasiMonteCarlo, period: int, owner: str, dimension: int
) -> ReadOnlyHostArray:
    """One point of the unit cube per sample, fixed by the rule, period and owner."""
    encoded = json.dumps(
        # Frozen identity: the tag seeds the draws and keeps its spelling.
        ("pylcm-exit-query-rule", 1, rule.seed, period, owner),
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode()
    generator = np.random.Generator(
        np.random.PCG64(int.from_bytes(hashlib.sha256(encoded).digest(), "big"))
    )
    uniforms = (
        generator.random((rule.n, dimension))
        if isinstance(rule, MonteCarlo)
        else qmc.Sobol(d=dimension, scramble=True, bits=52, rng=generator).random_base2(
            m=rule.n.bit_length() - 1
        )
    )
    # A uniform that rounds to one in single precision selects no cell.
    points = np.minimum(uniforms, np.nextafter(np.float32(1), np.float32(0)))
    # Every caller of the cache shares this array.
    points.flags.writeable = False
    return points


def sample_uniforms(*, node: QueryNode) -> np.ndarray:
    """A drawn query's points: one column per drawn group, then per observation.

    The row that carries the mass without an available composition action gets
    the cube's centre; its value is the stay value, which reads no drawn axis.
    """
    rule, kept = _sample(node=node)
    plan = node.context.current_iid_plans.get(node.read.period)
    groups = 0 if plan is None else len(plan.bindings)
    uniforms = _uniforms(
        rule=rule,
        period=node.read.period,
        owner=node.read.target,
        dimension=sum(column not in kept for column in range(groups))
        + len(node.observation_sources),
    )
    if node.draw_condition is None:
        return uniforms
    return np.concatenate([uniforms, np.full((1, uniforms.shape[1]), 0.5)])


def _draw(*, weights: FloatND, uniform: FloatND) -> tuple[IntND, FloatND]:
    """Draw one node of a group per uniform, in proportion to its mass.

    Args:
        weights: The group's factors, one row per factor, over its nodes.
        uniform: Points of the unit interval, one per draw.

    Returns:
        The drawn node and the factor that scales its own mass to the group's
        total, zero for a group without mass.
    """
    # ponytail: one comparison per node and draw; search the cumulative masses
    # if a group's node count ever dominates.
    # The masses share one power of two, which keeps them normal whatever their
    # size and changes neither their ratios nor which of them are zero.
    mass, _ = scaled_exact_product(weights)
    total = jnp.sum(mass)
    row = inverse_cdf_index(
        probabilities=mass / jnp.where(total > 0, total, 1.0),
        uniform=jnp.asarray(uniform, mass.dtype),
    )
    drawn = mass[row]
    return row, jnp.where(drawn > 0, total / jnp.where(drawn > 0, drawn, 1.0), 0.0)


def _draw_available(
    *, weights: FloatND, available: BoolND, uniform: FloatND
) -> tuple[IntND, FloatND]:
    """Draw among a group's available nodes, then add one node for the rest.

    Args:
        weights: The group's factors, one row per factor, over its nodes.
        available: Whether the composition action is available at each node.
        uniform: Points of the unit interval, one per draw.

    Returns:
        The drawn nodes followed by the unavailable node of largest mass, and
        the factors that scale each one's own mass to the available total and,
        for the last, to the unavailable total; zero where that total is zero.
    """
    row, scale = _draw(
        weights=jnp.concatenate([weights, available[None].astype(weights.dtype)]),
        uniform=uniform,
    )
    rest, _ = scaled_exact_product(
        jnp.concatenate([weights, (~available)[None].astype(weights.dtype)])
    )
    node = jnp.argmax(rest).astype(row.dtype)
    mass = rest[node]
    rest_scale = jnp.where(
        mass > 0, jnp.sum(rest) / jnp.where(mass > 0, mass, 1.0), 0.0
    )
    return jnp.append(row, node), jnp.append(scale, rest_scale)


def _composition_action_available(
    *,
    predicate: Callable[..., PytreeValue],
    arguments: QAndFKwargs,
    physical: frozendict[ShockName, FloatND | IntND],
) -> BoolND:
    """Whether the composition action is available at each node of one group's
    realisation."""

    def at_node(shocks: frozendict[ShockName, FloatND | IntND]) -> BoolND:
        return jnp.asarray(
            call_with_declared_arguments(
                function=predicate, operands=frozendict({**arguments, **shocks})
            )
        ).astype(bool)

    return jax.vmap(at_node)(physical)


def _has_local_information(*, node: QueryNode, period: int) -> bool:
    return (
        bool(node.observation_sources)
        or node.context.current_iid_plans.get(period) is not None
    )


def has_information(
    *, node: QueryNode, definitions: frozendict[QueryKey, QueryNode], period: int
) -> bool:
    """Whether this producer or its producing context has current node support."""
    if period != node.read.period:
        raise ValueError("Information demand needs the query's actual period.")
    return any(
        _has_local_information(node=candidate, period=candidate.read.period)
        for candidate in (node, *(definitions[name] for name in node.ancestors))
    )


def _row(*, frame: CurrentIIDDrawFrame, row: jax.Array) -> CurrentIIDDrawFrame:
    """Select physical/address leaves without indexing scalar law metadata."""
    return frame._replace(
        physical=frozendict(
            {name: value[row] for name, value in frame.physical.items()}
        ),
        addressed_bases=frozendict(
            {name: value[row] for name, value in frame.addressed_bases.items()}
        ),
        held_bases=frozendict(
            {name: value[row] for name, value in frame.held_bases.items()}
        ),
        recovery_error=frozendict(
            {name: value[row] for name, value in frame.recovery_error.items()}
        ),
        source_params=jax.tree.map(lambda value: value[row], frame.source_params),
        source_inputs=jax.tree.map(lambda value: value[row], frame.source_inputs),
        valid=frame.valid[row],
        information_available=frozendict(
            {name: value[row] for name, value in frame.information_available.items()}
        ),
    )


def _physical_row(
    *, frame: CurrentIIDDrawFrame, row: IntND
) -> frozendict[ShockName, FloatND | IntND]:
    """The physical shocks of one row of `frame`."""
    return frozendict({name: value[row] for name, value in frame.physical.items()})


def _map_product(
    *,
    point: Callable[[frozendict[ShockName, FloatND | IntND], IntND], PolicyAnswer],
    physical: frozendict[ShockName, FloatND | IntND],
    groups: tuple[tuple[int, tuple[ShockName, ...]], ...],
    size: int,
) -> PolicyAnswer:
    """Evaluate `point` at every row of a product of groups, one lane map per group.

    The rows are the product of the groups in declared order, the last varying
    fastest. A group's shock is read off its own axis of that product, so it varies
    only in its group's map. The answers come back flattened in row order.
    """
    counts = tuple(count for count, _ in groups)
    strides = tuple(math.prod(counts[axis + 1 :]) for axis in range(len(counts)))
    owner = {
        shock: axis for axis, (_, members) in enumerate(groups) for shock in members
    }

    def at_codes(codes: tuple[IntND, ...]) -> PolicyAnswer:
        shocks = {
            name: value.reshape((*counts, *value.shape[1:]))[
                tuple(
                    codes[axis] if axis == owner[name] else 0
                    for axis in range(len(counts))
                )
            ]
            for name, value in physical.items()
        }
        row = sum(
            (code * stride for code, stride in zip(codes, strides, strict=True)),
            start=jnp.asarray(0, jnp.int32),
        )
        return point(frozendict(shocks), row)

    def level(codes: tuple[IntND, ...]) -> PolicyAnswer:
        if len(codes) == len(counts):
            return at_codes(codes)
        return map_lanes(
            function=lambda code: level((*codes, code)),
            operands=jnp.arange(counts[len(codes)], dtype=jnp.int32),
        )

    return jax.tree.map(
        lambda leaf: leaf.reshape((size, *leaf.shape[len(counts) :])), level(())
    )


def _hold(
    *,
    lane: CurrentIIDDrawFrame,
    first: CurrentIIDDrawFrame,
    shocks: frozenset[ShockName],
    groups: frozenset[ShockGroupName],
) -> CurrentIIDDrawFrame:
    """Take from another row what a descendant reads of the named shocks.

    A descendant reads a shock's value directly, or copies it as an observation:
    then it reads the held base, whether the observation is active, and the
    producing law's parameters and inputs.
    """
    return lane._replace(
        physical=frozendict(
            {**lane.physical, **{name: first.physical[name] for name in shocks}}
        ),
        held_bases=frozendict(
            {
                **lane.held_bases,
                **{name: first.held_bases[name] for name in shocks},
            }
        ),
        information_available=frozendict(
            {
                **lane.information_available,
                **{
                    name: first.information_available[name]
                    for name in shocks & lane.information_available.keys()
                },
            }
        ),
        source_params=frozendict(
            {
                **lane.source_params,
                **{name: first.source_params[name] for name in groups},
            }
        ),
        source_inputs=frozendict(
            {
                **lane.source_inputs,
                **{name: first.source_inputs[name] for name in groups},
            }
        ),
    )


def _empty_frame() -> CurrentIIDDrawFrame:
    return CurrentIIDDrawFrame(
        frozendict({}),
        frozendict({}),
        frozendict({}),
        frozendict({}),
        frozendict({}),
        frozendict({}),
        jnp.asarray(a=True),
    )


def _batch_metadata(*, frame: CurrentIIDDrawFrame, size: int) -> CurrentIIDDrawFrame:
    def broadcast(value: FloatND | IntND | BoolND) -> FloatND | IntND | BoolND:
        value = jnp.asarray(value)
        return jnp.broadcast_to(value, (size, *value.shape))

    return frame._replace(
        source_params=jax.tree.map(broadcast, frame.source_params),
        source_inputs=jax.tree.map(broadcast, frame.source_inputs),
        valid=jnp.broadcast_to(frame.valid, (size,)),
        information_available=jax.tree.map(broadcast, frame.information_available),
    )


def _bindings(
    *, node: QueryNode, definitions: frozendict[QueryKey, QueryNode], period: int
) -> frozendict[ShockGroupName, ShockBinding]:
    plan = node.context.current_iid_plans.get(period)
    bindings = (
        {} if plan is None else {name: binding for name, binding, _ in plan.bindings}
    )
    for group, producer in node.observation_sources.items():
        target = definitions[producer]
        target_plan = target.context.current_iid_plans[target.read.period]
        if target_plan is None:
            raise ValueError("An observed group requires its producing law plan.")
        bindings[group] = next(
            binding for name, binding, _ in target_plan.bindings if name == group
        )
    return frozendict(bindings)


def _parent_sources(
    *, parent: QueryNode, definitions: frozendict[QueryKey, QueryNode]
) -> frozendict[ShockName, tuple[ShockGroupName, ShockBinding, bool]]:
    """Each shock of a parent row frame, its producing law, and whether observed."""
    return frozendict(
        {
            shock: (group, binding, group in parent.observation_sources)
            for group, binding in _bindings(
                node=parent, definitions=definitions, period=parent.read.period
            ).items()
            for shock in binding.group.shocks
            if group not in parent.observation_sources
            or shock in parent.read.policy_information
        }
    )


def _refuse_pinning(*, name: str, group: ShockGroupName, reason: str) -> NoReturn:
    raise RegimeInitializationError(
        f"Policy query {name!r} observes shock group {group!r} from its caller, "
        f"but its rows are not provably copies of one point: {reason}"
    )


def _pinned_columns(
    *, name: str, definitions: frozendict[QueryKey, QueryNode]
) -> tuple[int, ...]:
    """Plan columns whose every shock the caller's row frame fixes.

    A partly observed group keeps its row loop: its rows genuinely differ. A fully
    observed group repeats one physical point in every row:
    - an available informative observation pins each row's base to the held base;
    - an unavailable observation leaves the rows free, but this node is then one
      of the observation's producing aliases and is itself unavailable;
    - an uninformative caller law leaves the rows free, and is uninformative
      here too. An observed group's law here is the one its aliases proved equal
      to the producer's; a caller's own group's law is the caller's, which the
      build proved to be the same at the caller's state and at the landing state.
    """
    node = definitions[name]
    plan = node.context.current_iid_plans.get(node.read.period)
    if plan is None or not node.ancestors:
        return ()
    parent = definitions[node.ancestors[-1]]
    sources = _parent_sources(parent=parent, definitions=definitions)
    observed = node.read.price_information & sources.keys()
    columns = []
    for column, (group, binding, _) in enumerate(plan.bindings):
        shocks = binding.group.shocks
        if not shocks.keys() <= observed:
            continue
        for shock in shocks:
            source_group, _, observation = sources[shock]
            if observation and name not in parent.observation_aliases[source_group]:
                _refuse_pinning(
                    name=name,
                    group=group,
                    reason="the query is not a producing alias of the "
                    "observation, so it can run when the observation is "
                    "unavailable. Supporting it needs a representative "
                    "chosen per cell at run time.",
                )
        columns.append(column)
    return tuple(columns)


def pinned_support(
    *, name: str, definitions: frozendict[QueryKey, QueryNode]
) -> tuple[IntND, IntND] | None:
    """Representative support rows and the gather spreading them over every row.

    Rows differing only in fully observed groups are copies, so one row with
    those group indices at zero stands for all of them. Observation axes stay.
    """
    pinned = _pinned_rows(name=name, definitions=definitions)
    if pinned is None:
        return None
    return jnp.asarray(pinned[0], jnp.int32), jnp.asarray(pinned[1], jnp.int32)


def _sample(*, node: QueryNode) -> tuple[MonteCarlo | QuasiMonteCarlo, tuple[int, ...]]:
    """A drawn query's rule and the groups it keeps as a product."""
    if node.sample is None:
        raise ValueError("The query draws no sample.")
    return node.sample


def _available_nodes(*, node: QueryNode) -> tuple[int, tuple[bool, ...]]:
    """The collapsed group's column and where its composition action is available."""
    if node.available_nodes is None:
        raise ValueError("The query enumerates every node.")
    return node.available_nodes


def _pinned(
    *, name: str, definitions: frozendict[QueryKey, QueryNode]
) -> tuple[np.ndarray, np.ndarray]:
    """`_pinned_rows` of a query whose support is pinned."""
    rows = _pinned_rows(name=name, definitions=definitions)
    if rows is None:
        raise ValueError("The query's support is not pinned.")
    return rows


def _pinned_rows(
    *, name: str, definitions: frozendict[QueryKey, QueryNode]
) -> tuple[np.ndarray, np.ndarray] | None:
    """`pinned_support` as host arrays, for indexing at build and trace time."""
    node = definitions[name]
    plan = node.context.current_iid_plans.get(node.read.period)
    columns = _pinned_columns(name=name, definitions=definitions)
    if plan is None or not columns:
        return None
    sizes = tuple(nodes.weights.size for _, _, nodes in plan.bindings)
    codes = np.indices(sizes).reshape(len(sizes), -1)
    codes[list(columns)] = 0
    representatives, gather = np.unique(
        np.ravel_multi_index(tuple(codes), sizes), return_inverse=True
    )
    extra = math.prod(node.observation_counts)
    offsets = np.arange(extra)
    return (
        (representatives[:, None] * extra + offsets).ravel(),
        (gather.ravel()[:, None] * extra + offsets).ravel(),
    )


# A shock group's rows of a query's factor stack and, when the group is pinned,
# one support row per node of the group.
type _FactorColumn = tuple[np.ndarray, np.ndarray | None]


def representative_columns(
    *, name: str, definitions: frozendict[QueryKey, QueryNode]
) -> tuple[_FactorColumn, ...] | None:
    """The factor layout that lets `name` weight its representatives alone.

    A group contributes its node weights and one factor per categorical shock, in
    plan order. A pinned group's support rows hold every other group at its first
    node, so they list the group's nodes once each. None keeps every row: the
    query has no pinned group, or it crosses its rows with observation axes.
    """
    node = definitions[name]
    plan = node.context.current_iid_plans.get(node.read.period)
    pinned = _pinned_columns(name=name, definitions=definitions)
    # ponytail: a query with observation axes weights every row; give those
    # axes their own factor layout if such a query's rows ever dominate.
    if plan is None or not pinned or node.observation_sources:
        return None
    return _factor_layout(plan=plan, pinned=pinned)


def _factor_layout(
    *, plan: CurrentIIDPlan, pinned: tuple[int, ...]
) -> tuple[_FactorColumn, ...]:
    """Each plan group's rows of the factor stack, and support rows of `pinned` ones.

    A group contributes its node weights and one factor per categorical shock, in
    plan order. The support rows of a group in `pinned` hold every other group at
    its first node, so they list the group's nodes once each.
    """
    sizes = tuple(nodes.weights.size for _, _, nodes in plan.bindings)
    columns = []
    first = 0
    for column, (_, binding, _) in enumerate(plan.bindings):
        count = 1 + sum(
            isinstance(law, Discrete) for law in binding.group.shocks.values()
        )
        stride = math.prod(sizes[column + 1 :])
        columns.append(
            (
                np.arange(first, first + count),
                np.arange(sizes[column]) * stride if column in pinned else None,
            )
        )
        first += count
    return tuple(columns)


def representative_factors(
    *,
    factors: FloatND,
    columns: tuple[_FactorColumn, ...],
    representatives: IntND,
) -> tuple[FloatND, IntND]:
    """Factors of each representative row and the number of present rows it stands for.

    The rows a representative stands for cross every node of the pinned groups
    and share its answer, so their weighted terms sum to the answer times the
    product, over the pinned groups, of the group's mass: the sum over its nodes
    of the exact product of the node's factors. Each mass enters as one factor,
    with no normalization. A row is present when none of its factors is a
    represented zero.

    Args:
        factors: One row per factor of the query's shock groups, over all rows.
        columns: The layout from `representative_columns`.
        representatives: The representative rows.

    Returns:
        The factors over the representatives, a pinned group reduced to its mass,
        and each representative's count of present rows.

    """
    if factors.shape[0] != sum(rows.size for rows, _ in columns):
        msg = (
            f"The factor stack has {factors.shape[0]} rows; the shock groups "
            f"declare {sum(rows.size for rows, _ in columns)}."
        )
        raise RegimeInitializationError(msg)
    terms = []
    copies = jnp.ones(representatives.shape, jnp.int32)
    for rows, nodes in columns:
        if nodes is None:
            kept = factors[rows][:, representatives]
            terms.extend(kept)
            copies *= jnp.all(~is_represented_zero(kept), axis=0)
        else:
            group = factors[rows][:, nodes]
            terms.append(
                jnp.broadcast_to(jnp.sum(exact_product(group)), representatives.shape)
            )
            copies *= sum_counts(counts=jnp.all(~is_represented_zero(group), axis=0))
    return jnp.stack(terms), copies


# A shock of one query's information frame, named by the query's key.
type _FrameCell = tuple[str, ShockName]


def _plan(*, node: QueryNode) -> CurrentIIDPlan | None:
    return node.context.current_iid_plans.get(node.read.period)


def _frame_shocks(
    *, key: str, definitions: frozendict[QueryKey, QueryNode]
) -> frozenset[ShockName]:
    """Shocks a query's information frame carries to its descendants."""
    node = definitions[key]
    if not _has_local_information(node=node, period=node.read.period):
        return frozenset()
    return frozenset(_parent_sources(parent=node, definitions=definitions))


def _callable_reads(
    *,
    function: Callable[..., PytreeValue],
    definitions: frozendict[QueryKey, QueryNode],
) -> frozenset[_FrameCell] | None:
    """Frame shocks a bound projection or guard reads; None when not attributable.

    A composed helper reads its source query's frame through its own signature
    and through the parent projection helpers it applies first. Any other
    callable that takes the physical frames could read anything.
    """
    target = inspect.unwrap(function)
    if isinstance(target, _Available):
        helpers: Iterable[Callable[..., PytreeValue]] = target.predicates
        cells: frozenset[_FrameCell] = frozenset()
    elif isinstance(target, ComposedProjection):
        frame = _frame_shocks(key=target.source, definitions=definitions)
        helpers = target.projection.values()
        cells = frozenset(
            (target.source, name)
            for name in inspect.signature(target.function).parameters
            if name in frame
        )
    elif _PHYSICAL_CONTEXTS in inspect.signature(function).parameters:
        return None
    else:
        return frozenset()
    for helper in helpers:
        inner = _callable_reads(function=helper, definitions=definitions)
        if inner is None:
            return None
        cells |= inner
    return cells


def _guard_reads(
    *, key: str, definitions: frozendict[QueryKey, QueryNode]
) -> frozenset[_FrameCell] | None:
    available = definitions[key].available
    if available is None:
        return frozenset()
    return _callable_reads(function=available, definitions=definitions)


def _projection_reads(
    *,
    key: str,
    definitions: frozendict[QueryKey, QueryNode],
    states: frozenset[str] | None = None,
) -> frozenset[_FrameCell] | None:
    cells: frozenset[_FrameCell] = frozenset()
    for state, helper in definitions[key].read.projection.items():
        if states is not None and state not in states:
            continue
        inner = _callable_reads(function=helper, definitions=definitions)
        if inner is None:
            return None
        cells |= inner
    return cells


def _copied_cells(
    *, key: str, definitions: frozendict[QueryKey, QueryNode]
) -> frozenset[_FrameCell]:
    """Parent frame cells whose values a query's own or observed rows copy."""
    node = definitions[key]
    if not node.ancestors:
        return frozenset()
    parent = node.ancestors[-1]
    return frozenset(
        (parent, shock)
        for shock in _frame_shocks(key=key, definitions=definitions)
        & node.read.price_information
        & _frame_shocks(key=parent, definitions=definitions)
    )


def _observation_reads(
    *,
    key: str,
    definitions: frozendict[QueryKey, QueryNode],
    groups: frozenset[ShockGroupName] | None = None,
) -> frozenset[_FrameCell] | None:
    """Frame cells that realise a query's observed shock groups; None if unknown.

    The projection and guard of each producer of an observed group map the
    states its law reads and decide whether the observation exists.
    """
    cells: frozenset[_FrameCell] = frozenset()
    for group, producers in definitions[key].observation_aliases.items():
        if groups is not None and group not in groups:
            continue
        for producer in producers:
            for part in (
                _projection_reads(key=producer, definitions=definitions),
                _guard_reads(key=producer, definitions=definitions),
            ):
                if part is None:
                    return None
                cells |= part
    return cells


def _reads(
    *,
    key: str,
    definitions: frozendict[QueryKey, QueryNode],
    states: frozenset[str] | None,
    copies: bool = True,
) -> frozenset[_FrameCell] | None:
    parts = (
        _projection_reads(key=key, definitions=definitions, states=states),
        _guard_reads(key=key, definitions=definitions),
        _observation_reads(key=key, definitions=definitions),
    )
    known = tuple(part for part in parts if part is not None)
    if len(known) != len(parts):
        return None
    return frozenset().union(
        *known,
        _copied_cells(key=key, definitions=definitions) if copies else (),
    )


def _own_reads(
    *, key: str, definitions: frozendict[QueryKey, QueryNode]
) -> frozenset[_FrameCell] | None:
    """Frame cells one query's own evaluation reads, its descendants aside.

    - its projection and guard, through their composed helpers;
    - the parent frame's values of the shocks its own rows copy;
    - the projections and guards of the producers of its target-only
      observations, which realise those rows in its cell.

    Its Q, its decision and its laws read only its own mapped states, which
    the projection covers, and its own frame.
    """
    return _reads(key=key, definitions=definitions, states=None)


def _frame_determinants(
    *, key: str, definitions: frozendict[QueryKey, QueryNode]
) -> frozenset[_FrameCell] | None:
    """Frame cells that fix every value of a query's own frame below its caller.

    A frame row's physical values follow from its node and the law parameters
    of the states its laws read; a false guard maps those states to a stand-in.
    A copied shock's value is its parent's, which `read_columns` follows shock
    by shock. A frame's validity flag may also follow other copied values, but
    the frame's own query reports that flag at every row it evaluates.
    """
    plan = _plan(node=definitions[key])
    law_states = frozenset(
        state
        for _, binding, _ in (() if plan is None else plan.bindings)
        for state in binding.state_inputs
    )
    return _reads(key=key, definitions=definitions, states=law_states, copies=False)


def read_columns(
    *, name: str, ancestor: str, definitions: frozendict[QueryKey, QueryNode]
) -> frozenset[ShockName]:
    """Shocks of an ancestor's frame that a query or any of its descendants reads.

    The read closes over:
    - each query's own reads (`_own_reads`), for the query and its descendants;
    - the guards of every query between the ancestor and them, which their
      cells evaluate;
    - for a frame cell of a query below the ancestor, what fixes that frame
      (`_frame_determinants`).

    An unattributable read anywhere makes every ancestor shock read.
    """
    every = _frame_shocks(key=ancestor, definitions=definitions)
    subtree = (
        name,
        *in_message_order(
            frozenset(
                key for key, node in definitions.items() if name in node.ancestors
            )
        ),
    )
    pending: list[_FrameCell] = []
    for key in subtree:
        chain = definitions[key].ancestors
        if ancestor not in chain:
            return every
        between = chain[chain.index(ancestor) + 1 :]
        for part in (
            _own_reads(key=key, definitions=definitions),
            *(_guard_reads(key=step, definitions=definitions) for step in between),
        ):
            if part is None:
                return every
            pending.extend(part)
    seen = _closed_reads(
        pending=tuple(pending), ancestor=ancestor, definitions=definitions
    )
    if seen is None:
        return every
    return frozenset(shock for owner, shock in seen if owner == ancestor) & every


def _closed_reads(
    *,
    pending: tuple[_FrameCell, ...],
    ancestor: str,
    definitions: frozendict[QueryKey, QueryNode],
) -> frozenset[_FrameCell] | None:
    """Frame cells that fix the given ones, followed up to an ancestor's frame.

    - A cell of a frame below the ancestor follows the parent cell it copies
      and what fixes its frame (`_frame_determinants`).
    - A shock the ancestor observes follows what realises that observation in
      the ancestor's frame (`_observation_reads`).

    None when one of these is not attributable.
    """
    stack = list(pending)
    seen: set[_FrameCell] = set()
    expanded: set[str] = set()
    top = definitions[ancestor]
    observed = {
        shock: group
        for shock, (group, _, is_observed) in (
            _parent_sources(parent=top, definitions=definitions).items()
            if top.observation_sources
            else ()
        )
        if is_observed
    }
    while stack:
        cell = stack.pop()
        if cell in seen:
            continue
        seen.add(cell)
        owner = cell[0]
        if owner == ancestor and cell[1] in observed:
            realising = _observation_reads(
                key=ancestor,
                definitions=definitions,
                groups=frozenset({observed[cell[1]]}),
            )
            if realising is None:
                return None
            stack.extend(realising)
        if owner == ancestor or ancestor not in definitions[owner].ancestors:
            continue
        stack.extend(
            copied
            for copied in _copied_cells(key=owner, definitions=definitions)
            if copied[1] == cell[1]
        )
        if owner in expanded:
            continue
        expanded.add(owner)
        determinants = _frame_determinants(key=owner, definitions=definitions)
        if determinants is None:
            return None
        stack.extend(determinants)
    return frozenset(seen)


def continuation_columns(
    *, name: str, ancestor: str, definitions: frozendict[QueryKey, QueryNode]
) -> frozenset[ShockName] | None:
    """Shocks of an ancestor's frame that fix a query's continuation and its guards.

    The continuation reaches the ancestor's frame through:
    - the query's projection, which maps its states;
    - the query's own frame shocks its continuation names, whose values the
      frame may copy from the ancestor;
    - the guards of the query and of every query between the two, which decide
      whether it runs at all.

    A shock the ancestor observes brings the shocks that realise the observation
    with it. A read of the destination's value later in the period reads no shock
    of its own frame: the stored value integrates the destination's draws. None
    when a read is not attributable.
    """
    node = definitions[name]
    reads = (
        frozenset()
        if node.landing is not None
        else getattr(
            node.context.Q_and_F_functions[node.read.period],
            "continuation_reads",
            None,
        )
    )
    chain = node.ancestors
    parts = (
        _projection_reads(key=name, definitions=definitions),
        *(
            _guard_reads(key=step, definitions=definitions)
            for step in (*chain[chain.index(ancestor) + 1 :], name)
        ),
    )
    known = tuple(part for part in parts if part is not None)
    if reads is None or len(known) != len(parts):
        return None
    seen = _closed_reads(
        pending=(
            *(
                (name, shock)
                for shock in in_message_order(
                    _frame_shocks(key=name, definitions=definitions) & reads
                )
            ),
            *(cell for part in known for cell in part),
        ),
        ancestor=ancestor,
        definitions=definitions,
    )
    if seen is None:
        return None
    return frozenset(shock for owner, shock in seen if owner == ancestor)


def continuation_members(
    *,
    name: str,
    ancestor: str,
    rows: np.ndarray,
    definitions: frozendict[QueryKey, QueryNode],
) -> tuple[tuple[ShockName, ...], np.ndarray] | None:
    """Equal groups of an ancestor's rows that share a query's continuation.

    Returns the ancestor shocks that fix the continuation (`continuation_columns`)
    and, per group, the positions in `rows` that agree on all of them. None when
    the rows do not group: the shocks are not attributable, every row differs,
    or the groups differ in size.
    """
    columns = continuation_columns(
        name=name, ancestor=ancestor, definitions=definitions
    )
    if columns is None:
        return None
    shocks = tuple(sorted(columns))
    codes = _support_codes(key=ancestor, definitions=definitions, shocks=shocks)[rows]
    groups, sizes = (
        (np.zeros(rows.size, dtype=np.int64), np.asarray([rows.size]))
        if not shocks
        else np.unique(codes, axis=0, return_inverse=True, return_counts=True)[1:]
    )
    # ponytail: equal groups only, as a product support gives; ragged groups
    # would need padded lanes.
    if sizes.size == rows.size or np.any(sizes != sizes[0]):
        return None
    return shocks, np.argsort(groups.ravel(), kind="stable").reshape((sizes.size, -1))


def _shock_codes(
    *, binding: ShockBinding, nodes: NodeSet, shock: ShockName
) -> np.ndarray:
    """Per group row, an integer naming the shock's node.

    A continuous shock's value may mix every continuous base of its group, so it
    is named by all of them.
    """
    if isinstance(binding.group.shocks[shock], Discrete):
        return np.asarray(nodes.discrete_codes[shock])
    continuous = [
        axis
        for axis, (_, law) in enumerate(_ordered_laws(group=binding.group))
        if not isinstance(law, Discrete)
    ]
    base = np.asarray(nodes.base_nodes)[:, continuous]
    return np.unique(base, axis=0, return_inverse=True)[1].ravel()


def _support_codes(
    *,
    key: str,
    definitions: frozendict[QueryKey, QueryNode],
    shocks: tuple[ShockName, ...],
) -> np.ndarray:
    """Per support row of a query, the node code of each named frame shock."""
    node = definitions[key]
    plan = _plan(node=node)
    if node.sample is not None:
        return _drawn_codes(key=key, definitions=definitions, shocks=shocks)
    extents = (1 if plan is None else plan.indices.shape[0], *node.observation_counts)
    bindings = _bindings(node=node, definitions=definitions, period=node.read.period)
    own = () if plan is None else plan.bindings
    indices = np.zeros((1, 0), dtype=np.int32) if plan is None else plan.indices
    columns = []
    for shock in shocks:
        column = None
        for position, (_, binding, nodes) in enumerate(own):
            if shock in binding.group.shocks:
                codes = _shock_codes(binding=binding, nodes=nodes, shock=shock)
                column = (0, codes[np.asarray(indices)[:, position]])
                break
        for axis, group in enumerate(node.observation_groups, start=1):
            producer = node.observation_sources[group]
            if column is None and shock in bindings[group].group.shocks:
                nodes = next(
                    support
                    for name, _, support in cast(
                        "CurrentIIDPlan", _plan(node=definitions[producer])
                    ).bindings
                    if name == group
                )
                column = (
                    axis,
                    _shock_codes(binding=bindings[group], nodes=nodes, shock=shock),
                )
        if column is None:
            raise ValueError(f"Shock {shock!r} is not in query {key!r}'s frame.")
        axis, codes = column
        shape = [1] * len(extents)
        shape[axis] = codes.size
        columns.append(np.broadcast_to(codes.reshape(shape), extents).ravel())
    if not columns:
        return np.zeros((math.prod(extents), 0), dtype=np.int64)
    return np.stack(columns, axis=1)


def _drawn_codes(
    *,
    key: str,
    definitions: frozendict[QueryKey, QueryNode],
    shocks: tuple[ShockName, ...],
) -> np.ndarray:
    """Per row of a drawn query, a code of each named frame shock.

    A kept group's shock has its node code. A drawn group's shock is named by
    its sample and an observed shock by its row.
    """
    node = definitions[key]
    _, kept = _sample(node=node)
    plan = _plan(node=node)
    own = () if plan is None else plan.bindings
    size = 1 if plan is None else plan.indices.shape[0]
    draws = draw_rows(node=node)
    bindings = _bindings(node=node, definitions=definitions, period=node.read.period)
    columns = []
    for shock in shocks:
        position = next(
            (
                position
                for position, (_, binding, _) in enumerate(own)
                if shock in binding.group.shocks
            ),
            None,
        )
        if position in kept:
            _, binding, nodes = own[position]
            codes = _shock_codes(binding=binding, nodes=nodes, shock=shock)
            rows = np.asarray(cast("CurrentIIDPlan", plan).indices)[:, position]
            columns.append(np.repeat(codes[rows], draws))
        elif position is not None:
            # ponytail: two samples that draw one node stay apart; merge them
            # if draws ever coincide often enough to matter.
            columns.append(np.tile(np.arange(draws), size))
        elif any(
            shock in bindings[group].group.shocks for group in node.observation_sources
        ):
            # ponytail: name an observation by its sample where its law reads
            # no kept group; its rows then repeat across the kept rows.
            columns.append(np.arange(size * draws))
        else:
            raise ValueError(f"Shock {shock!r} is not in query {key!r}'s frame.")
    if not columns:
        return np.zeros((size * draws, 0), dtype=np.int64)
    return np.stack(columns, axis=1)


def _row_classes(
    *,
    key: str,
    shocks: frozenset[ShockName],
    definitions: frozendict[QueryKey, QueryNode],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Classes of a query's row positions that agree on the named frame shocks.

    The row positions are those its descendants see: its pinned
    representatives, else every support row. Returns each class's first row
    position and the class of every row position, or None when every row
    position is its own class.
    """
    node = definitions[key]
    if shocks >= _frame_shocks(key=key, definitions=definitions):
        return None
    # The cell reads its representatives through `pinned_support`; follow it.
    pinned = (
        None
        if pinned_support(name=key, definitions=definitions) is None
        else _pinned_rows(name=key, definitions=definitions)
    )
    rows = (
        np.arange(support_size(node=node, period=node.read.period))
        if pinned is None
        else pinned[0]
    )
    codes = _support_codes(
        key=key, definitions=definitions, shocks=tuple(sorted(shocks))
    )[rows]
    if codes.shape[1] == 0:
        return np.zeros(1, dtype=np.int32), np.zeros(rows.size, dtype=np.int32)
    _, first, classes = np.unique(codes, axis=0, return_index=True, return_inverse=True)
    if first.size == rows.size:
        return None
    return first.astype(np.int32), classes.ravel().astype(np.int32)


def ancestor_classes(
    *, name: str, ancestor: str, definitions: frozendict[QueryKey, QueryNode]
) -> tuple[np.ndarray, np.ndarray] | None:
    """Classes of an ancestor's rows that a query cannot tell apart.

    Two rows share a class when every shock the query reads (`read_columns`)
    takes the same node. See `_row_classes` for the result.
    """
    node = definitions[ancestor]
    if not _has_local_information(node=node, period=node.read.period):
        return None
    return _row_classes(
        key=ancestor,
        shocks=read_columns(name=name, ancestor=ancestor, definitions=definitions),
        definitions=definitions,
    )


def stay_read_shocks(
    *, name: str, definitions: frozendict[QueryKey, QueryNode]
) -> frozenset[ShockName] | None:
    """Own frame shocks a query's action problem reads; None if not attributable.

    The action problem reads shocks by name: through its Q/F function and through
    projection helpers that take the query's own physical inputs.
    """
    node = definitions[name]
    frame = _frame_shocks(key=name, definitions=definitions)
    function = node.context.Q_and_F_functions[node.read.period]
    parameters = set(inspect.signature(function).parameters)
    if _PHYSICAL_CONTEXTS in parameters:
        return None
    for helper in node.read.projection.values():
        parameters |= set(inspect.signature(helper).parameters)
    return frozenset(parameters) & frame


def own_stay_classes(
    *, name: str, definitions: frozendict[QueryKey, QueryNode]
) -> tuple[np.ndarray, np.ndarray] | None:
    """Classes of a query's own rows its action problem cannot tell apart.

    Only an unguarded policy query qualifies: its stay table is then the same
    at every row of a class, and its decision on the composition still runs at
    every row. A guarded query's guard may read any of its rows. See
    `_row_classes` for the result.
    """
    node = definitions[name]
    if (
        node.available is not None
        or node.read.kind
        not in {QueryKind.RAW, QueryKind.PARTICIPATING, QueryKind.FULL}
        or not _has_local_information(node=node, period=node.read.period)
    ):
        return None
    shocks = stay_read_shocks(name=name, definitions=definitions)
    if shocks is None:
        return None
    return _row_classes(key=name, shocks=shocks, definitions=definitions)


@dataclass(frozen=True, kw_only=True)
class InformationQueryCell:
    """One scalar source cell of an existing native policy-query producer."""

    name: str
    node: QueryNode
    definitions: frozendict[QueryKey, QueryNode]
    period: int
    fixed: QueryArguments
    projection_operands: ProjectionOperands
    information_arguments: frozendict[QueryKey, QueryArguments]
    realised_queries: frozenset[QueryKey] = frozenset()
    """The acting root and its own fixed-weight policies, each with one draw."""
    root_frame: CurrentIIDDrawFrame | None = None
    row_batch: int = _ROW_BATCH
    """Support rows evaluated together per step."""
    kept: tuple[int, ...] = ()
    """Plan columns whose groups the answer keeps as axes instead of integrating.

    The answer then holds one value and one support flag per node of each kept
    group, in plan order: the value integrates the other groups at that node, with
    the kept groups reduced to their mass, and is NaN at a node that fails its
    integrity check. Only a query without ancestors, draws or observation axes keeps
    groups.
    """
    outside: OutsideTable | None = None
    """The table a stored outside read gathers its value from, instead of
    evaluating its destination's problem; None for every other query."""
    own_observed: frozenset[ShockName] = frozenset()
    """The reader's information for a table of its own problem at each weight."""

    def __post_init__(self) -> None:
        """Refuse kept groups on a query whose rows are not its plan's product.

        A plan whose unavailable nodes collapse into one is not, and its standing
        rows are weighted by each unavailable node only on the integrating route.
        """
        if self.kept and (
            self.node.ancestors
            or self.node.sample is not None
            or self.node.observation_sources
            or _plan(node=self.node) is None
            or self.node.available_nodes is not None
        ):
            raise ValueError(
                f"Query {self.name!r} keeps plan groups as axes, which needs a plan "
                "and no ancestors, draws, observation axes or collapsed unavailable "
                "nodes."
            )

    def _size(self, *, name: str, node: QueryNode) -> int:
        return (
            1
            if name in self.realised_queries
            else support_size(node=node, period=node.read.period)
        )

    def _pinned(self, *, name: str) -> tuple[IntND, IntND] | None:
        """The representatives of `name`'s rows and the gather spreading them."""
        if name in self.realised_queries:
            return None
        return pinned_support(name=name, definitions=self.definitions)

    def _axis(self, *, name: str, node: QueryNode) -> int:
        """Rows `name` gives its descendants' answers: one per representative."""
        pinned = self._pinned(name=name)
        return self._size(name=name, node=node) if pinned is None else pinned[0].size

    def _classes(
        self, *, name: str, ancestor: str
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Classes of `ancestor`'s row positions that query `name` reads alike."""
        if ancestor in self.realised_queries:
            return None
        return ancestor_classes(
            name=name, ancestor=ancestor, definitions=self.definitions
        )

    def _class_axis(self, *, ancestor: str) -> int:
        """Entries this query's answer keeps for one ancestor: one per class."""
        classes = self._classes(name=self.name, ancestor=ancestor)
        if classes is None:
            return self._axis(name=ancestor, node=self.definitions[ancestor])
        return classes[0].size

    def _dependency_index(
        self, *, producer: str, indices: tuple[IntND, ...], at: IntND | None
    ) -> tuple[IntND, ...]:
        """Map this query's positions to a producer's entries.

        Each position names a class of this query (or a row position when it has
        none); the producer's classes are no finer, so the class's first row
        position finds the producer's entry. `at` is this query's own row
        position, absent when it has no rows of its own.
        """
        axes = tuple(
            name
            for name in self.node.ancestors
            if _has_local_information(
                node=self.definitions[name],
                period=self.definitions[name].read.period,
            )
        )
        mapped = []
        for ancestor, index in zip(axes, indices, strict=True):
            mine = self._classes(name=self.name, ancestor=ancestor)
            theirs = self._classes(name=producer, ancestor=ancestor)
            position = index if mine is None else jnp.asarray(mine[0])[index]
            mapped.append(
                position if theirs is None else jnp.asarray(theirs[1])[position]
            )
        if at is not None:
            theirs = self._classes(name=producer, ancestor=self.name)
            mapped.append(at if theirs is None else jnp.asarray(theirs[1])[at])
        return tuple(mapped)

    def _map_own(
        self,
        *,
        point: Callable[[frozendict[ShockName, FloatND | IntND], IntND], PolicyAnswer],
        frame: CurrentIIDDrawFrame,
    ) -> PolicyAnswer:
        """Evaluate each distinct own row once: one answer per representative.

        `point` takes the row's physical shocks and its position. When the own rows
        are the whole product of independent shock groups, each group runs in its
        own lane map, so a term reading only some groups is computed over those
        groups' nodes alone.
        """
        pinned = self._pinned(name=self.name)
        size = self._axis(name=self.name, node=self.node)
        positions = jnp.arange(size, dtype=jnp.int32)
        if pinned is None:
            product = self._product_groups(frame=frame, size=size)
            if product is not None:
                return _map_product(
                    point=point, physical=frame.physical, groups=product, size=size
                )
            return map_lanes(
                function=lambda row: point(_physical_row(frame=frame, row=row), row),
                operands=positions,
                batch_size=self.row_batch,
            )
        representatives = pinned[0]
        return map_lanes(
            function=lambda position: point(
                _physical_row(frame=frame, row=representatives[position]), position
            ),
            operands=positions,
            batch_size=self.row_batch,
        )

    def _product_groups(
        self, *, frame: CurrentIIDDrawFrame, size: int
    ) -> tuple[tuple[int, tuple[ShockName, ...]], ...] | None:
        """Each independent group's count of enumerated nodes and its shocks, if the
        own rows are their whole product in declared order and fit one step; else
        `None`.

        Drawn rows, observation axes and realised queries are not such a product.
        A group whose unavailable nodes collapse into one (`QueryNode.available_nodes`)
        counts its available nodes and that one.
        """
        plan = self.node.context.current_iid_plans.get(self.node.read.period)
        if (
            plan is None
            or len(plan.bindings) < 2  # noqa: PLR2004 - one group is already one map
            or self.node.sample is not None
            or self.node.observation_sources
            or self.name in self.realised_queries
        ):
            return None
        indices = np.asarray(plan.indices)
        groups = tuple(
            (int(np.unique(indices[:, column]).size), binding.group.order)
            for column, (_, binding, _) in enumerate(plan.bindings)
        )
        shocks = {shock for _, members in groups for shock in members}
        if (
            math.prod(count for count, _ in groups) != size
            or size > self.row_batch
            or not frame.physical.keys() <= shocks
        ):
            return None
        return groups

    def _map_ancestor(
        self,
        *,
        point: Callable[
            [IntND, IntND, Callable[[CurrentIIDDrawFrame], CurrentIIDDrawFrame]],
            PolicyAnswer,
        ],
        frame: CurrentIIDDrawFrame,
        name: str,
        node: QueryNode,
    ) -> PolicyAnswer:
        """Evaluate this query once per entry it keeps along one ancestor.

        An entry is a representative row of the ancestor, or the first row of a
        class this query reads alike. `point` takes the entry's row, its
        position and a function that replaces part of the row's frame.

        Entries that agree on every shock fixing the continuation
        (`continuation_members`) run as one group of lanes that takes those
        shocks from its first entry (`_hold`). Nothing that follows from them
        alone then varies across the group, so the group computes it once.
        """
        pinned = self._pinned(name=name)
        classes = self._classes(name=self.name, ancestor=name)
        rows = (
            np.arange(self._size(name=name, node=node))
            if pinned is None
            else _pinned(name=name, definitions=self.definitions)[0]
        )
        rows = rows if classes is None else rows[classes[0]]
        # A stored read computes nothing per entry that a group could share.
        split = (
            None
            if name in self.realised_queries or self.outside is not None
            else continuation_members(
                name=self.name, ancestor=name, rows=rows, definitions=self.definitions
            )
        )
        at_rows = jnp.asarray(rows, dtype=jnp.int32)
        if split is None:
            return map_lanes(
                function=lambda position: point(
                    at_rows[position], position, lambda lane: lane
                ),
                operands=jnp.arange(rows.size, dtype=jnp.int32),
                batch_size=self.row_batch,
            )
        shocks, members = split
        sources = _parent_sources(parent=node, definitions=self.definitions)
        groups = frozenset(sources[shock][0] for shock in shocks)

        def group(positions: IntND) -> PolicyAnswer:
            first = _row(frame=frame, row=at_rows[positions[0]])
            return map_lanes(
                function=lambda position: point(
                    at_rows[position],
                    position,
                    lambda lane: _hold(
                        lane=lane, first=first, shocks=frozenset(shocks), groups=groups
                    ),
                ),
                operands=positions,
                batch_size=self.row_batch,
            )

        grouped = map_lanes(
            function=group,
            operands=jnp.asarray(members, dtype=jnp.int32),
            batch_size=max(1, self.row_batch // members.shape[1]),
        )
        entry = jnp.asarray(np.argsort(members.ravel()), dtype=jnp.int32)
        return jax.tree.map(
            lambda leaf: leaf.reshape((rows.size, *leaf.shape[2:]))[entry], grouped
        )

    def __call__(
        self, *, live: BoolND, source: SourceStates, dependencies: Dependencies
    ) -> PolicyAnswer:
        """Retain caller axes, reduce only this producer's hidden node support."""
        return self._ancestors(
            position=0,
            frames=frozendict({}),
            codes=frozendict({}),
            indices=(),
            live=live,
            source=source,
            dependencies=dependencies,
        )

    def _available(
        self,
        *,
        node: QueryNode,
        fixed: QueryArguments,
        source: SourceStates,
        frames: Frames,
    ) -> BoolND:
        if node.available is None:
            return jnp.asarray(a=True)
        available = frozendict(
            {
                **(
                    self.projection_operands
                    if node is self.node
                    else cast("ProjectionOperands", fixed[_PROJECTION])
                ),
                **source,
                "period": fixed["period"],
                "age": fixed["age"],
                _PHYSICAL_CONTEXTS: frozendict(
                    {name: frame.physical for name, frame in frames.items()}
                ),
            }
        )
        return _query_availability(node=node, available=available)

    def _law_arguments(
        self,
        *,
        node: QueryNode,
        fixed: QueryArguments,
        source: SourceStates,
        frames: Frames,
        guard: BoolND,
    ) -> QAndFKwargs:
        """The operands a query's shock laws read: its arguments and mapped states."""
        available = frozendict(
            {
                **(
                    self.projection_operands
                    if node is self.node
                    else cast("ProjectionOperands", fixed[_PROJECTION])
                ),
                **source,
                "period": fixed["period"],
                "age": fixed["age"],
                _PHYSICAL_CONTEXTS: frozendict(
                    {name: frame.physical for name, frame in frames.items()}
                ),
            }
        )
        mapped = _mapped_query_states(node=node, available=available, guard=guard)
        return frozendict({**fixed, **mapped})

    def _collapse_unavailable(
        self,
        *,
        factors: FloatND,
        source: SourceStates,
        frames: Frames,
        guard: BoolND,
    ) -> tuple[FloatND, np.ndarray]:
        """Factor each row of this query's one unavailable node as every such node.

        The collapsed group's law runs once over all its nodes at the cell. Each
        row of the node standing for the unavailable ones (`_standing_rows`) keeps
        the other groups' factors and takes, once per unavailable node, that
        node's factors of the group: the factors the full enumeration gives the
        row of that node. No mass is summed before it meets the value, so a mass
        below the normal range keeps its share and its rows their count.

        Returns:
            The factors of the standing rows, one trailing entry per unavailable
            node, and the standing rows.

        """
        node = self.node
        plan = cast("CurrentIIDPlan", _plan(node=node))
        column, available = _available_nodes(node=node)
        group, _, nodes = plan.bindings[column]
        site = CurrentIIDPlan(
            bindings=(plan.bindings[column],),
            indices=jnp.arange(nodes.weights.size, dtype=jnp.int32)[:, None],
        )
        _, weights = site.realise_information_nodes(
            arguments=self._law_arguments(
                node=node, fixed=self.fixed, source=source, frames=frames, guard=guard
            ),
            group_params=frozendict(
                {
                    group: cast(
                        "AdmittedGroupParams", self.fixed[CURRENT_IID_ARGUMENT]
                    )[group]
                }
            ),
            node_operands=frozendict(
                {
                    group: cast("NodeOperands", self.fixed[CURRENT_IID_NODES_ARGUMENT])[
                        group
                    ]
                }
            ),
            indices=site.indices,
        )
        rest = weights[:, ~np.asarray(available)]
        rows = _factor_layout(plan=plan, pinned=())[column][0]
        standing = np.repeat(
            _standing_rows(node=node), math.prod(node.observation_counts)
        )
        columns = np.flatnonzero(standing)
        at_standing = factors[:, columns, None]
        stack = jnp.broadcast_to(at_standing, (*at_standing.shape[:2], rest.shape[1]))
        return stack.at[rows].set(rest[:, None, :].astype(factors.dtype)), columns

    def _realise(
        self,
        *,
        key: QueryKey,
        fixed: QueryArguments,
        source: SourceStates,
        frames: Frames,
        guard: BoolND,
    ) -> tuple[CurrentIIDDrawFrame, FloatND, Codes]:
        """Realise a query's frame, its factors and the node each row realises.

        A row names, for each own group, the node of the group's plan its row index
        or draw selects, and for each observed group the producer's node it meets.
        A group the frame copies from its caller is named by the frame's own row
        index, which need not be the node of the caller's values it holds. A
        realised query holds physical shocks and names no nodes.
        """
        node = self.definitions[key]
        if key in self.realised_queries:
            if self.root_frame is None:
                raise ValueError(
                    "A realised policy query needs its original physical frame."
                )
            observed = node.read.policy_information
            missing = observed - self.root_frame.physical.keys()
            if missing:
                raise ValueError(
                    f"Unrevealed required policy information: {sorted(missing)!r}."
                )
            frame = self.root_frame._replace(
                physical=frozendict(
                    {
                        name: value[None]
                        for name, value in self.root_frame.physical.items()
                        if name in observed
                    }
                ),
                addressed_bases=frozendict(
                    {
                        name: value[None]
                        for name, value in self.root_frame.addressed_bases.items()
                        if name in observed
                    }
                ),
                held_bases=frozendict(
                    {
                        name: value[None]
                        for name, value in self.root_frame.held_bases.items()
                        if name in observed
                    }
                ),
                recovery_error=frozendict(
                    {
                        name: value[None]
                        for name, value in self.root_frame.recovery_error.items()
                        if name in observed
                    }
                ),
            )
            return (
                _batch_metadata(frame=frame, size=1),
                jnp.ones((1, 1)),
                frozendict({}),
            )
        arguments = self._law_arguments(
            node=node, fixed=fixed, source=source, frames=frames, guard=guard
        )
        plan = node.context.current_iid_plans.get(node.read.period)
        parent = node.ancestors[-1] if node.ancestors else None
        previous = None if parent is None else frames[parent]
        draws = None
        if node.sample is not None:
            frame, factors, codes, draws = self._drawn(
                node=node,
                plan=plan,
                fixed=fixed,
                arguments=arguments,
            )
        elif plan is None:
            frame, factors, codes = _empty_frame(), jnp.ones((1, 1)), frozendict()
        else:
            indices = cast("IntND", fixed[CURRENT_IID_ROWS_ARGUMENT])
            codes = _plan_codes(plan=plan, indices=indices)
            frame, factors = plan.realise_information_nodes(
                arguments=arguments,
                group_params=cast("AdmittedGroupParams", fixed[CURRENT_IID_ARGUMENT]),
                node_operands=cast("NodeOperands", fixed[CURRENT_IID_NODES_ARGUMENT]),
                indices=indices,
                observation=previous,
                observed=frozenset(
                    node.read.price_information
                    & (frozenset() if previous is None else previous.physical.keys())
                ),
                source_bindings=frozendict()
                if parent is None
                else _bindings(
                    node=self.definitions[parent],
                    definitions=self.definitions,
                    period=self.definitions[parent].read.period,
                ),
            )
        if not node.observation_sources:
            return (
                frame
                if plan is None
                else _batch_metadata(frame=frame, size=factors.shape[1]),
                factors,
                codes,
            )
        return self._observations(
            key=key,
            node=node,
            primary=_batch_metadata(frame=frame, size=factors.shape[1]),
            factors=factors,
            codes=codes,
            source=source,
            frames=frames,
            draws=draws,
        )

    def _drawn(
        self,
        *,
        node: QueryNode,
        plan: CurrentIIDPlan | None,
        fixed: QueryArguments,
        arguments: QAndFKwargs,
    ) -> tuple[CurrentIIDDrawFrame, FloatND, Codes, tuple[FloatND, ...]]:
        """Cross a drawn query's kept rows with one draw of every other own group.

        Row `kept * n + sample` holds kept row `kept` and sample `sample`; every
        kept row sees the same draws. Each drawn group adds the factor that
        scales its node's mass to the group total, and one more factor holds
        the sample weight. Also returns the node of each own group every row
        realises, and one uniform per observation axis and row.

        Under a draw condition (`QueryNode.draw_condition`) that group is drawn
        among the nodes where the composition action is available, and a last
        sample per kept row stands for the rest of its mass at full sample weight.
        """
        rule, kept = _sample(node=node)
        bindings = () if plan is None else plan.bindings
        drawn = tuple(column for column in range(len(bindings)) if column not in kept)
        uniforms = cast("FloatND", fixed[_DRAWS])
        size = 1 if plan is None else plan.indices.shape[0]
        draws = draw_rows(node=node)
        scales = [
            jnp.ones(draws, uniforms.dtype)
            .at[: rule.n]
            .set(jnp.full(rule.n, 1 / rule.n, uniforms.dtype))
        ]
        if plan is None:
            frame, factors, codes = _empty_frame(), jnp.stack(scales), frozendict()
        else:
            params = cast("AdmittedGroupParams", fixed[CURRENT_IID_ARGUMENT])
            operands = cast("NodeOperands", fixed[CURRENT_IID_NODES_ARGUMENT])
            indices = jnp.repeat(plan.indices, draws, axis=0)
            for position, column in enumerate(drawn):
                group, _, nodes = bindings[column]
                site = CurrentIIDPlan(
                    bindings=(bindings[column],),
                    indices=jnp.arange(nodes.weights.size, dtype=jnp.int32)[:, None],
                )
                # ponytail: the group's law runs here and again below at the
                # drawn rows; share one realisation if it ever shows in a trace.
                site_frame, weights = site.realise_information_nodes(
                    arguments=arguments,
                    group_params=frozendict({group: params[group]}),
                    node_operands=frozendict({group: operands[group]}),
                    indices=site.indices,
                )
                row, scale = (
                    _draw(weights=weights, uniform=uniforms[:, position])
                    if column != node.draw_condition
                    else _draw_available(
                        weights=weights,
                        available=_composition_action_available(
                            predicate=cast(
                                "Callable[..., PytreeValue]",
                                node.composition_action_availability,
                            ),
                            arguments=arguments,
                            physical=site_frame.physical,
                        ),
                        uniform=uniforms[: rule.n, position],
                    )
                )
                indices = indices.at[:, column].set(jnp.tile(row, size))
                scales.append(scale)
            frame, factors = plan.realise_information_nodes(
                arguments=arguments,
                group_params=params,
                node_operands=operands,
                indices=indices,
            )
            factors = jnp.concatenate(
                [factors, jnp.tile(jnp.stack(scales).astype(factors.dtype), (1, size))]
            )
            codes = _plan_codes(plan=plan, indices=indices)
        return (
            frame,
            factors,
            codes,
            tuple(
                jnp.tile(uniforms[:, len(drawn) + axis], size)
                for axis in range(len(node.observation_sources))
            ),
        )

    def _observations(
        self,
        *,
        key: QueryKey,
        node: QueryNode,
        primary: CurrentIIDDrawFrame,
        factors: FloatND,
        codes: Codes,
        source: SourceStates,
        frames: Frames,
        draws: tuple[FloatND, ...] | None = None,
    ) -> tuple[CurrentIIDDrawFrame, FloatND, Codes]:
        """Cross the primary rows with every observation row, or with `draws`.

        `draws` holds one uniform per primary row for each observation axis;
        each row then meets the one observation row its uniforms select. Each
        row names its primary row's nodes and the observed node it meets.
        """
        extents = (factors.shape[1], *node.observation_counts)

        def point(flat: IntND) -> tuple[CurrentIIDDrawFrame, FloatND, Codes]:
            rows = (
                jnp.unravel_index(flat, extents)
                if draws is None
                else (flat, *(draw[flat] for draw in draws))
            )
            frame = _row(frame=primary, row=rows[0])
            terms = [factors[:, rows[0]]]
            named = {group: code[rows[0]] for group, code in codes.items()}
            for axis, group in enumerate(node.observation_groups, start=1):
                producer = node.observation_sources[group]
                target = self.definitions[producer]
                fixed = self.information_arguments[producer]
                chosen, weights, named[group] = self._observer_row(
                    observer=node,
                    target=target,
                    group=group,
                    fixed=fixed,
                    row=rows[axis],
                    observed=node.read.policy_information,
                    source=source,
                    frames=frozendict({**frames, key: frame}),
                )
                observed = node.read.policy_information & chosen.physical.keys()
                frame = CurrentIIDDrawFrame(
                    physical=frozendict(
                        {
                            **frame.physical,
                            **{name: chosen.physical[name] for name in observed},
                        }
                    ),
                    addressed_bases=frozendict(
                        {
                            **frame.addressed_bases,
                            **{name: chosen.addressed_bases[name] for name in observed},
                        }
                    ),
                    held_bases=frozendict(
                        {
                            **frame.held_bases,
                            **{name: chosen.held_bases[name] for name in observed},
                        }
                    ),
                    source_params=frame.source_params | chosen.source_params,
                    source_inputs=frame.source_inputs | chosen.source_inputs,
                    recovery_error=frozendict(
                        {
                            **frame.recovery_error,
                            **{name: chosen.recovery_error[name] for name in observed},
                        }
                    ),
                    valid=frame.valid & chosen.valid,
                    information_available=frozendict(
                        {
                            **frame.information_available,
                            **{
                                name: chosen.information_available[name]
                                for name in observed
                            },
                        }
                    ),
                )
                terms.append(weights)
            return frame, jnp.concatenate(terms), frozendict(named)

        frame, weights, named = map_lanes(
            function=point,
            operands=jnp.arange(
                math.prod(extents) if draws is None else extents[0], dtype=jnp.int32
            ),
            batch_size=self.row_batch,
        )
        return frame, weights.T, named

    def _observer_row(
        self,
        *,
        observer: QueryNode,
        target: QueryNode,
        group: ShockGroupName,
        fixed: QueryArguments,
        row: IntND | FloatND,
        observed: frozenset[str],
        source: SourceStates,
        frames: Frames,
    ) -> tuple[CurrentIIDDrawFrame, FloatND, IntND]:
        """The observed group's node at `row`: its frame, weights and node index.

        An unavailable observation yields the neutral representative, which
        names node zero. Its transfer and law run only on a discarded batch
        lane, reading the producer's stand-in state rather than an unusable
        projection.

        Where the observer's caller sees the group too, every row holds the
        caller's draw: a shock group has one draw per agent and period.

        A floating `row` is a uniform: the group's node is drawn with it, and
        the weights gain the factor that scales the node's mass to the group
        total.
        """
        plan = target.context.current_iid_plans[target.read.period]
        if plan is None:
            raise ValueError("An observation needs an actual producing law.")
        binding, nodes = next(
            (binding, nodes) for name, binding, nodes in plan.bindings if name == group
        )
        available = frozendict(
            {
                **source,
                _PHYSICAL_CONTEXTS: frozendict(
                    {name: frame.physical for name, frame in frames.items()}
                ),
            }
        )

        caller = observer.ancestors[-1] if observer.ancestors else None
        seen = None if caller is None else frames[caller]
        drawn = jnp.issubdtype(row.dtype, jnp.floating)
        active = _observation_available(
            node=observer,
            group=group,
            definitions=self.definitions,
            arguments=self.information_arguments,
            available=available,
        )

        def produce() -> tuple[CurrentIIDDrawFrame, FloatND, IntND]:
            mapped = _observation_inputs(
                node=observer,
                group=group,
                definitions=self.definitions,
                arguments=self.information_arguments,
                period=target.read.period,
                available=available,
                guard=active,
            )
            site = CurrentIIDPlan(
                bindings=((group, binding, nodes),),
                indices=jnp.arange(nodes.weights.size, dtype=jnp.int32)[:, None],
            )
            produced, weights = site.realise_information_nodes(
                arguments=frozendict({**fixed, **mapped}),
                group_params=frozendict(
                    {
                        group: cast("AdmittedGroupParams", fixed[CURRENT_IID_ARGUMENT])[
                            group
                        ]
                    }
                ),
                node_operands=frozendict(
                    {
                        group: cast("NodeOperands", fixed[CURRENT_IID_NODES_ARGUMENT])[
                            group
                        ]
                    }
                ),
                indices=site.indices,
                observation=seen,
                observed=frozenset(
                    observed
                    & observer.read.price_information
                    & (frozenset() if seen is None else seen.physical.keys())
                ),
                source_bindings=frozendict()
                if caller is None
                else _bindings(
                    node=self.definitions[caller],
                    definitions=self.definitions,
                    period=self.definitions[caller].read.period,
                ),
            )
            params = law_parameters(params=produced.source_params[group])
            informative = law_informativeness(
                binding=binding,
                params=params,
                inputs=produced.source_inputs[group],
            )
            mask = jnp.stack(
                tuple(
                    informative[name] & (name in observed)
                    for name in binding.group.shocks
                )
            )
            identity = binding.group._has_identity_correlation(  # noqa: SLF001 - shared exact represented-matrix proof
                params=params
            )
            if drawn:
                at, scale = _draw(weights=weights, uniform=row)
                chosen_weights = jnp.concatenate([weights[:, at], scale[None]])
            else:
                at, chosen_weights = row, weights[:, row]
            chosen = _row(
                frame=_batch_metadata(frame=produced, size=nodes.weights.size),
                row=at,
            )
            return (
                chosen._replace(
                    valid=chosen.valid & (identity | jnp.all(mask) | ~jnp.any(mask)),
                    information_available=frozendict(
                        {name: jnp.asarray(a=True) for name in chosen.physical}
                    ),
                ),
                chosen_weights,
                jnp.asarray(at, jnp.int32),
            )

        def prototype_fields() -> tuple[tuple[PytreeValue, ...], FloatND]:
            frame, weights, _ = produce()
            return tuple(frame), weights

        prototype = jax.eval_shape(prototype_fields)
        neutral_fields, neutral_weights = jax.tree.map(
            lambda leaf: jnp.zeros(leaf.shape, leaf.dtype),
            prototype,
        )
        neutral_frame = CurrentIIDDrawFrame(*neutral_fields)._replace(
            valid=jnp.asarray(a=True)
        )
        # Inactive support is a single numerical no-information representative;
        # it does not consult an unsafe target law to obtain a probability mass.
        # Every drawn row is its own sample of that representative.
        neutral_weights = (
            jnp.ones_like(neutral_weights)
            if drawn
            else jnp.ones_like(neutral_weights)
            .at[0]
            .set((row == 0).astype(neutral_weights.dtype))
        )
        neutral = vary_carry_like_body(
            body=lambda _carry: produce(),
            carry=(neutral_frame, neutral_weights, jnp.zeros((), jnp.int32)),
        )
        return jax.lax.cond(active, produce, lambda: neutral)

    def _ancestors(
        self,
        *,
        position: int,
        frames: Frames,
        codes: FrameCodes,
        indices: tuple[IntND, ...],
        live: BoolND,
        source: SourceStates,
        dependencies: Dependencies,
    ) -> PolicyAnswer:
        if position == len(self.node.ancestors):
            return self._own(
                frames=frames,
                codes=codes,
                indices=indices,
                live=live,
                source=source,
                dependencies=dependencies,
            )
        name = self.node.ancestors[position]
        node = self.definitions[name]
        fixed = self.information_arguments[name]

        guard = live & self._available(
            node=node, fixed=fixed, source=source, frames=frames
        )

        def admitted() -> PolicyAnswer:
            frame, factors, named = self._realise(
                key=name, fixed=fixed, source=source, frames=frames, guard=guard
            )
            if not _has_local_information(node=node, period=node.read.period):
                return self._ancestors(
                    position=position + 1,
                    frames=frozendict({**frames, name: frame}),
                    codes=frozendict({**codes, name: named}),
                    indices=indices,
                    live=live,
                    source=source,
                    dependencies=dependencies,
                )

            # keyword-only-exempt: library-callback=_map_ancestor
            def point(
                row: IntND,
                at: IntND,
                hold: Callable[[CurrentIIDDrawFrame], CurrentIIDDrawFrame],
            ) -> PolicyAnswer:
                return self._ancestors(
                    position=position + 1,
                    frames=frozendict(
                        {**frames, name: hold(_row(frame=frame, row=row))}
                    ),
                    codes=frozendict(
                        {
                            **codes,
                            name: frozendict(
                                {group: code[row] for group, code in named.items()}
                            ),
                        }
                    ),
                    indices=(*indices, at),
                    live=live,
                    source=source,
                    dependencies=dependencies,
                )

            answers = self._map_ancestor(point=point, frame=frame, name=name, node=node)
            present = jnp.all(~is_represented_zero(factors), axis=0)
            pinned = self._pinned(name=name)
            # A representative's landings count once per present row it stands
            # for, and a class's once per row position in it.
            copies = (
                present.astype(jnp.int32)
                if pinned is None
                else jax.ops.segment_sum(
                    present.astype(jnp.int32),
                    pinned[1],
                    num_segments=pinned[0].size,
                )
            )
            classes = self._classes(name=self.name, ancestor=name)
            if classes is not None:
                copies = jax.ops.segment_sum(
                    copies,
                    jnp.asarray(classes[1]),
                    num_segments=classes[0].size,
                )
            return (
                *answers[:4],
                _scaled_counts(counts=answers[4], copies=copies),
            )

        absent = vary_carry_like_body(
            body=lambda _carry: admitted(), carry=self._absent(position=position)
        )
        return jax.lax.cond(guard, admitted, lambda: absent)

    def _absent(self, *, position: int) -> PolicyAnswer:
        dimensions = tuple(
            self._class_axis(ancestor=name)
            for name in self.node.ancestors[position:]
            if _has_local_information(
                node=self.definitions[name], period=self.definitions[name].read.period
            )
        )
        members = self.node.value_shape
        kept = self._kept_shape()
        return (
            jnp.full((*dimensions, *kept, *members), -jnp.inf),
            jnp.full(
                (*dimensions, self._size(name=self.name, node=self.node)),
                -1,
                jnp.int32,
            ),
            jnp.zeros((*dimensions, *kept), jnp.bool_),
            jnp.ones(dimensions, jnp.bool_),
            jnp.zeros(
                (*dimensions, len(_query_landing_checks(node=self.node))), jnp.int32
            ),
        )

    def _stay(
        self,
        *,
        frame: CurrentIIDDrawFrame,
        frames: Frames,
        live: BoolND,
        source: SourceStates,
    ) -> tuple[StayTable, IntND] | None:
        """This query's stay table once per class of its own rows, and the class
        of each row position; None when every row position is its own class.

        The table holds no participation, which reads the row's composition action
        payoffs; the cell adds it at each row.
        """
        if self.name in self.realised_queries:
            return None
        classes = own_stay_classes(name=self.name, definitions=self.definitions)
        if classes is None:
            return None
        first = classes[0]
        rows = jnp.asarray(
            first
            if pinned_support(name=self.name, definitions=self.definitions) is None
            else _pinned(name=self.name, definitions=self.definitions)[0][first],
            dtype=jnp.int32,
        )

        def evaluate(position: IntND) -> StayTable:
            physical = _row(frame=frame, row=rows[position]).physical
            arguments, _ = query_arguments(
                guard=live,
                source=source,
                node=self.node,
                fixed=frozendict(
                    {
                        **self.fixed,
                        **physical,
                        _PHYSICAL_CONTEXTS: frozendict(
                            {
                                **{
                                    name: frame.physical
                                    for name, frame in frames.items()
                                },
                                self.name: physical,
                            }
                        ),
                    }
                ),
                projection_operands=self.projection_operands,
            )
            return stay_table(
                node=self.node,
                period=self.node.read.period,
                arguments=arguments,
                dependencies=frozendict(),
                participate=False,
            )

        table = map_lanes(
            function=evaluate,
            operands=jnp.arange(first.size, dtype=jnp.int32),
            batch_size=self.row_batch,
        )
        return table, jnp.asarray(classes[1])

    def _own(
        self,
        *,
        frames: Frames,
        codes: FrameCodes,
        indices: tuple[IntND, ...],
        live: BoolND,
        source: SourceStates,
        dependencies: Dependencies,
    ) -> PolicyAnswer:
        """Price this query's own rows below the ancestor rows `frames` selects.

        `codes` names, for each ancestor, the node of every group its selected
        row realises. A stored outside read gathers its value from its table at
        those nodes and realises no rows of its own.
        """
        if self.outside is not None:
            answer = read_outside_value(
                node=self.node,
                table=self.outside,
                live=live,
                available=frozendict(
                    {
                        **self.projection_operands,
                        **source,
                        "period": self.fixed["period"],
                        "age": self.fixed["age"],
                        _PHYSICAL_CONTEXTS: frozendict(
                            {name: frame.physical for name, frame in frames.items()}
                        ),
                    }
                ),
                codes=codes,
            )
            return (
                answer[0],
                jnp.full((self._size(name=self.name, node=self.node),), -1, jnp.int32),
                answer[2],
                answer[3],
                answer[4],
            )
        guard = live & self._available(
            node=self.node, fixed=self.fixed, source=source, frames=frames
        )

        def admitted() -> PolicyAnswer:
            frame, factors, _ = self._realise(
                key=self.name,
                fixed=self.fixed,
                source=source,
                frames=frames,
                guard=guard,
            )
            unavailable = None
            if self.node.available_nodes is not None:
                unavailable = self._collapse_unavailable(
                    factors=factors, source=source, frames=frames, guard=guard
                )

            stay = self._stay(frame=frame, frames=frames, live=live, source=source)

            # keyword-only-exempt: library-callback=_map_own
            def point(
                shocks: frozendict[ShockName, FloatND | IntND], at: IntND
            ) -> PolicyAnswer:
                local = _has_local_information(
                    node=self.node, period=self.node.read.period
                )
                physical = shocks if local else frozendict()
                projected = frozendict(
                    {
                        name: (
                            answer[0][index],
                            # A realised weight read has exactly one own row.
                            # Carry its choice along with its member values.
                            answer[1][index][0]
                            if self.node.inputs[name] in self.realised_queries
                            else jnp.asarray(-1, jnp.int32),
                            answer[2][index],
                            answer[3],
                            answer[4],
                        )
                        for name, answer in dependencies.items()
                        for index in (
                            self._dependency_index(
                                producer=self.node.inputs[name],
                                indices=indices,
                                at=at if local else None,
                            ),
                        )
                    }
                )
                return _query_cell(
                    live,
                    source,
                    projected,
                    node=self.node,
                    period=self.node.read.period,
                    fixed=frozendict(
                        {
                            **self.fixed,
                            **physical,
                            _PHYSICAL_CONTEXTS: frozendict(
                                {
                                    **{
                                        name: frame.physical
                                        for name, frame in frames.items()
                                    },
                                    self.name: physical,
                                }
                            ),
                        }
                    ),
                    projection_operands=self.projection_operands,
                    stay=None
                    if stay is None
                    else jax.tree.map(lambda leaf: leaf[stay[1][at]], stay[0]),
                )

            answers = self._map_own(point=point, frame=frame)
            if self.kept:
                return self._kept_answer(answers=answers, factors=factors, frame=frame)
            pinned = self._pinned(name=self.name)
            columns = (
                None
                if pinned is None
                else representative_columns(
                    name=self.name, definitions=self.definitions
                )
            )
            if pinned is not None and columns is None:
                answers = jax.tree.map(lambda leaf: leaf[pinned[1]], answers)
            values, actions, support, valid, landings = answers
            if pinned is None or columns is None:
                copies = jnp.all(~is_represented_zero(factors), axis=0).astype(
                    jnp.int32
                )
            else:
                factors, copies = representative_factors(
                    factors=factors, columns=columns, representatives=pinned[0]
                )
                actions = actions[pinned[1]]
            per_row = factors.reshape((*factors.shape, *((1,) * (values.ndim - 1))))
            terms = factored_weighted_term(factors=per_row, values=values)
            if unavailable is not None:
                terms, copies = _with_unavailable_nodes(
                    terms=terms, copies=copies, values=values, unavailable=unavailable
                )
            return (
                jnp.sum(terms, axis=0),
                actions,
                jnp.all((copies == 0) | support),
                jnp.all(frame.valid) & jnp.all(valid),
                sum_counts(
                    counts=_scaled_counts(counts=landings, copies=copies), axis=0
                ),
            )

        absent = vary_carry_like_body(
            body=lambda _carry: admitted(),
            carry=self._absent(position=len(self.node.ancestors)),
        )
        return jax.lax.cond(guard, admitted, lambda: absent)

    def _kept_shape(self) -> tuple[int, ...]:
        """The node count of each kept group, in plan order."""
        if not self.kept:
            return ()
        bindings = cast("CurrentIIDPlan", _plan(node=self.node)).bindings
        return tuple(int(bindings[column][2].weights.size) for column in self.kept)

    def _kept_answer(
        self, *, answers: PolicyAnswer, factors: FloatND, frame: CurrentIIDDrawFrame
    ) -> PolicyAnswer:
        """Integrate each node of the kept groups over the rows realising it.

        The rows of one kept node cross every node of the other groups, in row
        order. Their weighted terms take the other groups' factors at each row and
        each kept group's mass once, as a pinned group's representatives do. Every
        row's landings count once.

        Integrity is per kept node: a node any of whose rows fails its check, and
        every node when the frame's law fails, is NaN. The integrity flag stays true,
        as a scalar like the absent branch's.
        """
        plan = cast("CurrentIIDPlan", _plan(node=self.node))
        values, actions, support, valid, landings = answers
        rows = _kept_rows(plan=plan, kept=self.kept)
        columns = _factor_layout(plan=plan, pinned=self.kept)
        conditional = factors
        if self.own_observed:
            # The reader fixes observed categories. As in
            # CurrentIIDPlan.realise_information_nodes, only the first copy
            # carries mass. Keep every quadrature and unobserved factor.
            for (_, binding, _), (axes, _) in zip(plan.bindings, columns, strict=True):
                names = tuple(
                    name
                    for name, law in _ordered_laws(group=binding.group)
                    if isinstance(law, Discrete)
                )
                for axis, name in zip(axes[1:], names, strict=True):
                    if name in self.own_observed:
                        first = (frame.physical[name] == 0).astype(factors.dtype)
                        conditional = conditional.at[int(axis)].set(first)
        weights, copies = representative_factors(
            factors=conditional,
            columns=columns,
            representatives=jnp.asarray(rows.ravel(), jnp.int32),
        )
        at = jnp.asarray(rows, jnp.int32)
        terms = factored_weighted_term(
            factors=weights.reshape(
                (weights.shape[0], *rows.shape, *((1,) * (values.ndim - 1)))
            ),
            values=values[at],
        )
        shape = self._kept_shape()
        integrity = jnp.all((frame.valid & valid)[at], axis=1).reshape(
            (*shape, *((1,) * (values.ndim - 1)))
        )
        present = jnp.all(~is_represented_zero(factors), axis=0).astype(jnp.int32)
        return (
            jnp.where(
                integrity,
                jnp.sum(terms, axis=1).reshape((*shape, *values.shape[1:])),
                jnp.nan,
            ),
            actions,
            jnp.all((copies.reshape(rows.shape) == 0) | support[at], axis=1).reshape(
                shape
            ),
            jnp.asarray(a=True),
            sum_counts(counts=_scaled_counts(counts=landings, copies=present), axis=0),
        )


def _kept_rows(*, plan: CurrentIIDPlan, kept: tuple[int, ...]) -> np.ndarray:
    """The plan rows realising each node of the kept groups, one line per node.

    Lines follow the kept groups' nodes in plan order, the last varying fastest;
    each line lists its rows in row order. The rows are the plan's full product, so
    every node is realised by equally many rows.
    """
    indices = np.asarray(plan.indices)
    sizes = tuple(int(plan.bindings[column][2].weights.size) for column in kept)
    codes = np.ravel_multi_index(tuple(indices[:, list(kept)].T), sizes)
    return np.argsort(codes, kind="stable").reshape(math.prod(sizes), -1)


def _with_unavailable_nodes(
    *,
    terms: FloatND,
    copies: IntND,
    values: FloatND,
    unavailable: tuple[FloatND, np.ndarray],
) -> tuple[FloatND, IntND]:
    """Each standing row's weighted term and copies, summed over the unavailable
    nodes it stands for (`InformationQueryCell._collapse_unavailable`).

    Each node's term is the full enumeration's term of its row, so the row's
    value meets each node's factors as they are, and the row counts once per
    node present. The weighting sees one row per standing row and node.
    """
    stack, rows = unavailable
    nodes = stack.shape[2]
    per_node = stack.reshape((stack.shape[0], -1, *((1,) * (values.ndim - 1))))
    weighted = factored_weighted_term(
        factors=per_node, values=jnp.repeat(values[rows], nodes, axis=0)
    )
    present = jnp.all(~is_represented_zero(stack), axis=0)
    return (
        terms.at[rows].set(
            jnp.sum(weighted.reshape((rows.size, nodes, *values.shape[1:])), axis=1)
        ),
        copies.at[rows].set(sum_counts(counts=present, axis=1)),
    )


def _standing_rows(*, node: QueryNode) -> np.ndarray:
    """Whether each plan row of a query realises the node standing for the nodes
    where its composition action is unavailable (`QueryNode.available_nodes`)."""
    column, available = _available_nodes(node=node)
    plan = cast("CurrentIIDPlan", _plan(node=node))
    return ~np.asarray(available)[np.asarray(plan.indices)[:, column]]


def _plan_codes(*, plan: CurrentIIDPlan, indices: IntND) -> Codes:
    """Each plan group's node at every row of `indices`, one column per group."""
    return frozendict(
        {
            group: indices[:, column]
            for column, (group, _, _) in enumerate(plan.bindings)
        }
    )


def _scaled_counts(*, counts: IntND, copies: IntND) -> IntND:
    """Each leading-axis entry's counts times its copies, saturating at the int32 cap.

    Zero copies drop an entry, as a zero-mass row's landings are dropped.
    """
    cap = jnp.iinfo(jnp.int32).max
    copies = copies.reshape((-1, *((1,) * (counts.ndim - 1))))
    return jnp.where(counts > cap // jnp.maximum(copies, 1), cap, counts * copies)
