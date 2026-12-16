"""Collective-regime readout: every member's value at the shared argmax.

A collective regime carries one action-value array `Q^κ` per member. It
chooses the action that maximizes the Pareto-weighted *scalarization*
`O = Σ_κ λ_κ Q^κ` over the feasible set. It then reads off *each member's
own* `Q^κ` at that common argmax — NOT the scalarized value `O`. The members
maximize the weighted objective, but each member's value is its own utility
stream under that joint choice.

This module is a pure, engine-topology-free building block: it takes already-computed
per-member `Q` arrays and the feasibility mask and returns the per-member
`V` plus the all-infeasible flag `D` (the dissolution / empty-feasible-set marker,
kept distinct from a numeric `-inf` that can arise on-path). The terminal and
non-terminal solve kernels call it after building their `Q^κ`.

Under EV1 taste shocks a collective regime has one deciding member, the member
with the positive Pareto weight. `decider_smoothed_readout` publishes that
member's smoothed expected maximum. It publishes every other member's mean
action value under the deciding member's choice probabilities. `decider_choice`
is the part the simulated draw shares with it.
"""

import inspect
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from dags import concatenate_functions, rename_arguments, with_signature

from _lcm.logsum import logsum_and_softmax
from _lcm.regime_building.argmax import (
    NO_ID,
    _flatten_last_n_axes,
    _move_axes_to_back,
    max_lexicographic_and_smallest_id,
)
from _lcm.typing import (
    FunctionName,
    ParamsLeaf,
    QualifiedName,
    RegimeName,
    RegimeNamesToIds,
    StateName,
)
from _lcm.utils.containers import by_position, unique_in_order, values_in_order
from _lcm.utils.functools import get_union_of_args, is_user_function
from _lcm.zero_safe import sum_in_value_order, zero_safe_weighted_term
from lcm.collective import ParetoNormalization, ParetoObjective
from lcm.typing import (
    BoolND,
    FloatND,
    IntND,
    ReferenceName,
    ScalarFloat,
    UserFunction,
)


def collective_argmax_and_readout(
    *,
    members: tuple[str, ...],
    member_Q: frozendict[str, FloatND],
    feasibility: BoolND,
    weights: frozendict[str, FloatND] | frozendict[str, float],
    action_axes: tuple[int, ...],
) -> tuple[IntND, frozendict[str, FloatND], BoolND]:
    r"""Like `collective_readout`, but also returns the shared argmax index.

    The solve-side readout (`collective_readout`) only needs the
    per-member VALUES at the shared argmax; the simulate-side value
    router additionally needs the argmax INDEX itself, so the engine can look
    up which action was actually taken (the flat index feeds
    `_lookup_values_from_indices`).

    Returns:
        Tuple `(argmax_flat, V, D)` — the flat argmax index (C order over
        the action axes, the layout the simulate lookup reads), the
        per-member value mapping, and the dissolution flag.
    """
    if not member_Q:
        msg = "collective_argmax_and_readout requires at least one member."
        raise ValueError(msg)
    if len(members) != len(member_Q) or set(members) != set(member_Q):
        raise ValueError("Each member must occur exactly once in the tie order.")
    if set(member_Q) != set(weights):
        msg = (
            "member_Q and weights must have identical keys; got "
            f"{sorted(member_Q)} vs {sorted(weights)}."
        )
        raise ValueError(msg)

    objective = _weighted_sum(members=members, member_Q=member_Q, weights=weights)
    feasible = _actions_last(
        a=jnp.broadcast_to(feasibility, objective.shape), action_axes=action_axes
    )
    if not action_axes:
        # Each cell's one candidate is its choice: the member values are read
        # without a reduction, so they keep their exact bits and their derivative.
        undefined = feasible[..., 0] & jnp.isnan(objective)
        dissolution = ~feasible[..., 0]
        values = frozendict(
            {
                name: jnp.where(undefined, jnp.nan, jnp.where(dissolution, -jnp.inf, q))
                for name, q in member_Q.items()
            }
        )
        return jnp.zeros(objective.shape, dtype=jnp.int32), values, dissolution
    objective = _actions_last(a=objective, action_axes=action_axes)
    (_, *best), argmax_flat, undefined = max_lexicographic_and_smallest_id(
        values=(
            objective,
            *(
                _actions_last(a=member_Q[name], action_axes=action_axes)
                for name in members
            ),
        ),
        ids=jnp.broadcast_to(
            jnp.arange(objective.shape[-1], dtype=jnp.int32), objective.shape
        ),
        where=feasible,
    )
    # A NaN objective at a feasible action leaves the members without a value:
    # every member publishes NaN so the solve's checks see it, and the index is
    # action zero. Without a feasible action the index is `NO_ID`.
    dissolution = argmax_flat == NO_ID
    values = frozendict(
        {
            name: jnp.where(undefined, jnp.nan, jnp.where(dissolution, -jnp.inf, value))
            for name, value in zip(members, best, strict=True)
        }
    )
    return jnp.where(undefined | dissolution, 0, argmax_flat), values, dissolution


def collective_readout(
    *,
    members: tuple[str, ...],
    member_Q: frozendict[str, FloatND],
    feasibility: BoolND,
    weights: frozendict[str, FloatND] | frozendict[str, float],
    action_axes: tuple[int, ...],
) -> tuple[frozendict[str, FloatND], BoolND]:
    r"""Argmax of the Pareto-weighted scalarization, then per-member readout.

    The members maximize the Pareto-weighted sum of their action values over
    the feasible actions. Each member's value is its own action value read at
    that single choice:

    ```{math}
        a^*(x) = \arg\max_{a\,:\,F(x,a)} \sum_\kappa \lambda_\kappa\, Q^\kappa(x, a),
        \qquad V^\kappa(x) = Q^\kappa(x, a^*(x)).
    ```

    All members share the same argmax `a*` (the members' joint choice). Ties in
    the objective go to the members in member order (`CollectiveUtility.tie_order`,
    the explicit `members` sequence): among its maximizers, the actions the first member
    values most, then the second, and so on, then the
    first action in grid order. The steps before the last read no position of an
    action, and the actions left for the last step give every member the same
    value. So the order in which the actions are declared cannot change a value.
    It can change which of those actions is simulated. A NaN member
    value ranks below every number, and `-0` equals `+0`. A NaN objective at a
    feasible action makes every `V^κ` NaN. A cell with no feasible action yields
    `D = True` (the dissolution / empty-`F` marker) and the `-inf` sentinel in
    every `V^κ`, which the caller routes through the dissolution fallback and
    never reads as a value.

    Args:
        members: The tie-breaking order of the members.
        member_Q: Mapping member name -> its action-value array, each of
            shape `(*state_axes, *action_axes)` (identical shape across members).
        feasibility: Boolean mask of the same shape as each `Q^κ`; `True` where
            the (state, action) is feasible.
        weights: Mapping member name -> Pareto weight `λ_κ` (scalar or an array
            broadcastable to the state axes). Should sum to 1 across members,
            though this is not enforced (a caller may pass unnormalized weights).
        action_axes: The axes of `Q^κ` / `feasibility` to maximize over (the
            action dimensions). The remaining axes are the state axes retained in the
            output.

    Returns:
        Tuple `(V, D)` where `V` maps each member name to its value array of
        shape `(*state_axes,)` (the action axes reduced away), and `D` is the
        boolean all-infeasible flag of shape `(*state_axes,)`.
    """
    _argmax_flat, values, dissolution = collective_argmax_and_readout(
        members=members,
        member_Q=member_Q,
        feasibility=feasibility,
        weights=weights,
        action_axes=action_axes,
    )
    return values, dissolution


def member_tie_keys(*, readout: FloatND, weights: FloatND) -> tuple[FloatND, ...]:
    """Return the keys by which a tie in the objective goes to the members.

    Ties go to the members' values in member order. Where exactly one member
    has a positive Pareto weight, that member decides. The other members come
    first and the deciding member last. The keys are every member's value with
    the deciding member's replaced by zero, followed by the deciding member's
    value. That last key is zero where no single member decides.
    `values_from_tie_keys` reads the values back.

    Args:
        readout: Each member's value, the members on the trailing axis.
        weights: The Pareto weights in member order, shape `(n_members,)`.

    Returns:
        One key per member, then the deciding member's key, each without the
        member axis.
    """
    decides = _sole_decider(weights)
    decider_value = jnp.where(
        jnp.any(decides), jnp.take(readout, jnp.argmax(decides), axis=-1), 0
    )
    return (*jnp.unstack(jnp.where(decides, 0, readout), axis=-1), decider_value)


def values_from_tie_keys(*, keys: tuple[FloatND, ...], weights: FloatND) -> FloatND:
    """Return each member's value from its `member_tie_keys`, members trailing."""
    return jnp.where(
        _sole_decider(weights), keys[-1][..., None], jnp.stack(keys[:-1], axis=-1)
    )


def _sole_decider(weights: FloatND) -> BoolND:
    """Mark the member with the only positive Pareto weight; none if several."""
    positive = weights > 0
    return positive & (jnp.sum(positive) == 1)


def decider_choice(
    *,
    Q: FloatND,
    feasibility: BoolND,
    weights: FloatND,
    n_discrete_action_axes: int,
    readout: FloatND | None = None,
) -> tuple[IntND, FloatND, IntND, FloatND]:
    """Locate the deciding member and its best continuous action per discrete action.

    The deciding member is the member whose Pareto weight is positive. The
    caller guarantees there is exactly one. The deciding member's own action
    values `Q` are maximized over the feasible continuous actions, conditional
    on each discrete action. Every member's `readout` is read at that
    conditional argmax. Ties in the deciding member's value go to the other
    members' readouts in member order, then to the deciding member's, then
    to the first continuous action (`member_tie_keys`). The member axis is the
    trailing axis of `Q` and is handled for any length.

    Args:
        Q: Per-member action values of shape
            `(*discrete_actions, *continuous_actions, n_members)`.
        feasibility: Boolean mask of shape `(*discrete_actions,
            *continuous_actions)`.
        weights: The Pareto weights in member order, shape `(n_members,)`.
        n_discrete_action_axes: Number of leading discrete-action axes.
        readout: Per-member stored values of the shape of `Q`, where they differ
            from the action values that choose; `None` reads `Q` itself.

    Returns:
        Tuple `(decider, Qc, continuous_argmax, at_choice)`: the deciding
        member's index; its conditional maxima over the continuous actions, one
        per discrete-action cell in C order, `-inf` where none is feasible and
        NaN where a feasible value of the deciding member is NaN; the flat
        continuous index attaining each, zero in those two cases; and each
        member's readout there, of shape `(n_discrete_cells, n_members)`,
        `-inf` and NaN in the same two cases.
    """
    decider = jnp.argmax(weights > 0).astype(jnp.int32)
    n_discrete_cells = math.prod(feasibility.shape[:n_discrete_action_axes])
    n_continuous_cells = math.prod(feasibility.shape[n_discrete_action_axes:])
    flat_Q = Q.reshape(n_discrete_cells, n_continuous_cells, Q.shape[-1])
    flat_readout = flat_Q if readout is None else readout.reshape(flat_Q.shape)
    feasible = feasibility.reshape(n_discrete_cells, n_continuous_cells)
    decider_Q = jnp.take(flat_Q, decider, axis=-1)
    (Qc, *keys), continuous_argmax, undefined = max_lexicographic_and_smallest_id(
        values=(decider_Q, *member_tie_keys(readout=flat_readout, weights=weights)),
        ids=jnp.broadcast_to(
            jnp.arange(n_continuous_cells, dtype=jnp.int32), feasible.shape
        ),
        where=feasible,
    )
    at_choice = values_from_tie_keys(keys=tuple(keys), weights=weights)
    # A NaN value of the deciding member at a feasible action leaves the
    # discrete cell without a value: every member publishes NaN there, at
    # continuous action zero. A cell with no feasible action is worth `-inf`
    # to every member.
    infeasible = continuous_argmax == NO_ID
    Qc = jnp.where(undefined, jnp.nan, jnp.where(infeasible, -jnp.inf, Qc))
    at_choice = jnp.where(
        undefined[:, None],
        jnp.nan,
        jnp.where(infeasible[:, None], -jnp.inf, at_choice),
    )
    return (
        decider,
        Qc,
        jnp.where(undefined | infeasible, 0, continuous_argmax),
        at_choice,
    )


def decider_smoothed_readout(
    *,
    Q: FloatND,
    feasibility: BoolND,
    weights: FloatND,
    n_discrete_action_axes: int,
    scale: ScalarFloat,
) -> tuple[FloatND, BoolND]:
    r"""Read off every member's value when one member decides under EV1 shocks.

    With deciding member $d$, conditional maxima
    $Q^d_c(j) = \max_c Q^d(j, c)$ over the feasible continuous actions $c$ of
    each discrete action $j$, and $c^*(j)$ attaining it:

    ```{math}
        V^d = \sigma \log \sum_j e^{Q^d_c(j) / \sigma}, \qquad
        P(j) = \frac{e^{Q^d_c(j) / \sigma}}{\sum_k e^{Q^d_c(k) / \sigma}}, \qquad
        V^\kappa = \sum_j P(j)\, Q^\kappa(j, c^*(j)) \quad (\kappa \neq d).
    ```

    The deciding member's value is its expected maximum. Every other member's
    value is the mean of its own action value under the deciding member's
    choice. A discrete action with probability zero contributes exactly zero,
    whatever the member's value there. Where every feasible action of the
    deciding member is worth `-inf`, the cell has no choice probabilities. It
    is then worth `-inf` to every member. A cell with no feasible action
    publishes `-inf` for every member, beside the dissolution flag `D = True`.

    Args:
        Q: Per-member action values of shape
            `(*discrete_actions, *continuous_actions, n_members)`.
        feasibility: Boolean mask of shape `(*discrete_actions,
            *continuous_actions)`.
        weights: The Pareto weights in member order, shape `(n_members,)`,
            exactly one of them positive.
        n_discrete_action_axes: Number of leading discrete-action axes.
        scale: The taste-shock scale $\sigma$, strictly positive.

    Returns:
        Tuple `(V, D)`: the member values of shape `(n_members,)` and the
        all-infeasible flag.
    """
    decider, Qc, _continuous_argmax, at_choice = decider_choice(
        Q=Q,
        feasibility=feasibility,
        weights=weights,
        n_discrete_action_axes=n_discrete_action_axes,
    )
    values = decider_expected_values(
        decider=decider, Qc=Qc, at_choice=at_choice, scale=scale
    )
    return values, ~jnp.any(feasibility)


def decider_expected_values(
    *, decider: IntND, Qc: FloatND, at_choice: FloatND, scale: ScalarFloat
) -> FloatND:
    """Every member's value under the deciding member's logit over alternatives.

    The deciding member's value is the log-sum of its values `Qc`. Every other
    member's value is the mean of its value `at_choice` under the deciding
    member's choice probabilities. An alternative of probability zero
    contributes exactly zero. Where every alternative is worth `-inf` to the
    deciding member, there are no choice probabilities, and every member's
    value is `-inf`.

    Args:
        decider: The deciding member's index.
        Qc: The deciding member's value of each alternative, shape
            `(n_alternatives,)`.
        at_choice: Every member's value of each alternative, shape
            `(n_alternatives, n_members)`.
        scale: The taste-shock scale, strictly positive.

    Returns:
        The member values, shape `(n_members,)`.
    """
    smoothed, probabilities = logsum_and_softmax(values=Qc, scale=scale, axes=(0,))
    means = jnp.sum(
        zero_safe_weighted_term(
            weight=probabilities[:, None],
            value=at_choice,
            subnormal_is_accounted_for=False,
        ),
        axis=0,
    )
    values = jnp.where(jnp.arange(at_choice.shape[-1]) == decider, smoothed, means)
    return jnp.where(jnp.isneginf(smoothed), -jnp.inf, values)


def _weighted_sum(
    *,
    members: tuple[str, ...],
    member_Q: frozendict[str, FloatND],
    weights: frozendict[str, FloatND] | frozendict[str, float],
) -> FloatND:
    """Scalarize the per-member Q into the Pareto-weighted objective Σ_κ λ_κ Q^κ.

    Zero-safe: a member excluded from the scalarization via a
    zero Pareto weight may still hold an admissible on-path `-inf` `Q^κ` (e.g.
    a feasible zero-consumption action for that partner); `weight * Q` would
    then be `0.0 * -inf = nan`, poisoning the objective — and, via the
    argmax, the WRONG member's `Q` would decide the members' choice.
    Each term goes through `zero_safe_weighted_term` so a zero-weight
    member contributes exactly `0.0` regardless of its own `Q^κ`.
    """
    names = members

    # A Pareto weight may arrive as a plain Python float -- see this function's
    # own signature -- while the shared term takes arrays, so it is converted
    # here at the boundary rather than by a permissive union on the term.
    #
    # `subnormal_is_accounted_for=False`: the weight arrives at whatever size
    # the model chose and nothing upstream has put it on a scale, so the term
    # moves the exponent itself rather than let a below-normal weight flush and
    # price a member out of the Pareto-weighted objective entirely.
    #
    # The objective only selects the members' action; a value's derivative
    # flows through the member values read at that action. Its operands are
    # therefore held constant under differentiation, which the weighted term,
    # computed on bit patterns, could not differentiate otherwise.
    def _term(name: str) -> FloatND:
        return zero_safe_weighted_term(
            weight=jax.lax.stop_gradient(jnp.asarray(weights[name])),
            value=jax.lax.stop_gradient(member_Q[name]),
            subnormal_is_accounted_for=False,
        )

    # `members` is an ordered representation of identities, not an economic
    # ordering of summands: a declaration-order fold of three or more terms can
    # cross a strict action boundary under cancellation, so the sum is taken in
    # value order, the same invariant used for the regime mixture.
    return sum_in_value_order(
        values=jnp.stack([_term(name) for name in names], axis=0), axis=0
    )


def _actions_last(
    *, a: FloatND | BoolND, action_axes: tuple[int, ...]
) -> FloatND | BoolND:
    """Move `action_axes` to the back and flatten them into one trailing axis.

    The flat index is C order over the action axes, the layout the simulate
    lookup reads. With no action axis, each cell is its own single candidate on a
    trailing axis of length one.
    """
    if not action_axes:
        return a[..., jnp.newaxis]
    return _flatten_last_n_axes(
        a=_move_axes_to_back(a=a, axes=action_axes), n=len(action_axes)
    )


# Template key the Pareto weights' free parameters live under.
PARETO_OBJECTIVE_ENTRY = "pareto_objective"

# The role an agent in a singleton regime carries: it occupies none. Negative
# so it can never collide with a declared role's code, and so an out-of-range
# read is a visible mistake rather than someone else's role.
NO_ROLE = -1


def role_code(*, name: str | None, role_ids: frozendict[str, int]) -> int:
    """Return the row code of a member name.

    `NO_ROLE` for no member and for the member `"self"`: a row in a regime whose
    only member is `"self"` occupies no member role.
    """
    return NO_ROLE if name in (None, "self") else role_ids[name]


def landing_member_index(*, members: tuple[str, ...], role: str | None) -> int:
    """Return the index of the member a route lands on.

    A route naming no role lands on the member `"self"`, the only member of a
    regime declared with a plain utility function.
    """
    return members.index("self" if role is None else role)


def member_name(*, base: str, member: str) -> str:
    """Return a member's copy of the name `base`.

    `<base>_<member>`; the member `"self"` keeps `base` itself, the name a regime
    declared with a plain utility function uses.
    """
    return base if member == "self" else f"{base}_{member}"


def member_slots[T](
    *,
    base: str,
    declaration: T | frozendict[str, T],
    members: tuple[str, ...],
) -> tuple[tuple[str, T], ...]:
    """Return each member's params entry and declaration of a slot, in member order.

    A declaration keyed by member gives member `m` its own entry
    `member_name(base=base, member=m)`; a bare one serves every member under the
    shared entry `base`.
    """
    if isinstance(declaration, Mapping):
        return tuple(
            (member_name(base=base, member=member), declaration[member])
            for member in members
        )
    return tuple((base, declaration) for _ in members)


def build_role_vocabulary(
    *,
    members_by_regime: frozendict[RegimeName, tuple[str, ...]],
    regime_names_to_ids: RegimeNamesToIds,
) -> frozendict[str, int]:
    """Assign one code to every role any regime of the model declares.

    One vocabulary for the whole model rather than one per regime: a row moves
    between regimes, and comparing the role it carried in one against the roles
    another declares only means something if the codes agree. Regimes whose
    role names are disjoint therefore coexist, each simply using its own part
    of the vocabulary. The member `"self"` is no role, so a model whose
    regimes all have the one member `"self"` has an empty vocabulary.

    Codes are numbered in the order of the regime ids, and within a regime in the
    order of its `members` tuple; the written order of the regimes plays no part.

    Args:
        members_by_regime: Mapping of regime names to their member tuples.
        regime_names_to_ids: Mapping of regime names to their ids.

    Returns:
        Immutable mapping of role name to code.
    """
    roles: list[str] = []
    for regime_name in by_position(
        items=regime_names_to_ids, position=regime_names_to_ids.__getitem__
    ):
        roles.extend(
            name
            for name in members_by_regime[regime_name]
            if name != "self" and name not in roles
        )
    return frozendict({name: code for code, name in enumerate(roles)})


@dataclass(frozen=True, kw_only=True)
class ParetoWeights:
    """A collective regime's Pareto weights, as the kernel evaluates them.

    Built once per regime and called at every cell, so the weights are as much
    a function of the state as any other node. The members still solve one
    argmax against one Pareto weighting, because a Pareto weight may not read
    the action it helps choose.
    """

    compute: Callable[..., frozendict[str, FloatND]]
    """Return the weights the objective uses at one cell, keyed by member.

    Normalized under the `"pointwise"` convention; the declared values under
    `"none"`.
    """

    declared: Callable[..., frozendict[str, FloatND]]
    """Return the DECLARED weights at one cell, before any normalization.

    What the admissibility check reads: normalizing turns a total of zero into
    NaN and a total of one into the answer regardless of what was declared, so
    the check that a declaration is a Pareto weighting has to see it as written.
    """

    arg_names: tuple[ReferenceName, ...]
    """States, `period` / `age`, and qualified params `compute` reads."""

    param_names: tuple[QualifiedName, ...]
    """The subset of `arg_names` supplied from the regime's flat params."""

    normalization: ParetoNormalization
    """`"pointwise"` divides by the total at each cell; `"none"` does not."""


def build_pareto_weights(
    *,
    objective: ParetoObjective | None,
    members: tuple[str, ...],
    state_names: frozenset[StateName],
    carried_imputations: frozendict[StateName, UserFunction] = frozendict({}),
    solve_functions: frozendict[FunctionName, UserFunction] = frozendict({}),
) -> ParetoWeights:
    """Build the weight evaluator a collective regime's kernels call per cell.

    An undeclared objective is equal weights, which is the same evaluator with
    constant entries — one path through the kernel, so the symmetric couple and
    the estimated one cannot diverge.

    A weight callable's arguments are the regime's own states, the engine
    context `period` / `age`, and free parameters. The parameters are qualified
    into the regime's `pareto_objective` template entry, so every member's
    weight reads one shared namespace: `weight_f(pareto_weight)` and
    `weight_m(pareto_weight)` name the same number.

    Args:
        objective: The regime's declaration, or `None` for equal weights.
        members: Ordered member names.
        state_names: The regime's own state names.
        carried_imputations: Mapping of each carried state's name to its
            solve-phase imputation. A weight reading such a state is composed
            with the imputation here, so the evaluator the kernels call asks
            only for grid states and parameters.
        solve_functions: Complete solve-phase regime-function pool. It is used
            only while resolving a carried state's imputation, so an ordinary
            helper reached by that imputation remains a DAG dependency rather
            than being reclassified as a parameter of the carried state. Direct
            arguments of a Pareto-weight callable keep their public semantics:
            unless they are states or engine context, they are parameters even
            when their names collide with an ordinary regime function.

    Returns:
        The evaluator, its argument names, and the normalization convention.
    """
    declared = (
        frozendict(dict.fromkeys(members, 1.0 / len(members)))
        if objective is None
        else objective.weights
    )
    context = frozenset({"period", "age"})
    bindings: list[tuple[str, UserFunction, tuple[str, ...]]] = []
    param_names: set[QualifiedName] = set()
    for name in members:
        weight = declared[name]
        if not is_user_function(weight):
            bindings.append((name, _constant_weight(float(weight)), ()))
            continue
        imputation_params: frozenset[str] = frozenset()
        if carried_imputations and _reads_a_carried_state(
            weight=weight, carried_imputations=carried_imputations
        ):
            weight, imputation_params = _compose_carried_imputations(
                weight=weight,
                carried_imputations=carried_imputations,
                solve_functions=solve_functions,
                state_names=state_names,
                context=context,
            )
        own_args = tuple(inspect.signature(weight).parameters)
        renamed = {
            arg: arg
            if arg in state_names or arg in context or arg in imputation_params
            else f"{PARETO_OBJECTIVE_ENTRY}__{arg}"
            for arg in own_args
        }
        param_names.update(imputation_params)
        param_names.update(
            qualified for arg, qualified in renamed.items() if qualified != arg
        )
        bindings.append(
            (
                name,
                rename_arguments(func=weight, mapper=renamed),
                values_in_order(mapping=frozendict(renamed), names=own_args),
            )
        )

    per_member = tuple(bindings)
    arg_names = unique_in_order(tuple(arg for _, _, args in per_member for arg in args))
    normalization = "pointwise" if objective is None else objective.normalization

    @with_signature(args=list(arg_names), return_annotation="frozendict[str, FloatND]")
    def declared_weights(**kwargs: ParamsLeaf) -> frozendict[str, FloatND]:
        return frozendict(
            {
                name: jnp.asarray(func(**{arg: kwargs[arg] for arg in args}))
                for name, func, args in per_member
            }
        )

    @with_signature(args=list(arg_names), return_annotation="frozendict[str, FloatND]")
    def compute(**kwargs: ParamsLeaf) -> frozendict[str, FloatND]:
        raw = declared_weights(**kwargs)
        if normalization == "pointwise" and len(raw) > 1:
            names = members
            stacked = jnp.stack(
                jnp.broadcast_arrays(*values_in_order(mapping=raw, names=names)),
                axis=0,
            )
            # Bring the weights down to (0, 1] before summing. Nothing in the
            # admissibility contract bounds how large a finite weight may be,
            # and a raw total that leaves the working format sends every share
            # to zero — which ties the members and lets them take an action
            # no declared weighting ranks first.
            #
            # The rescale is a power of two applied with `ldexp`, not a divide
            # by the largest weight. Division would be evaluated as a multiply
            # by the reciprocal, and the reciprocal of a weight near the format
            # maximum is subnormal, which XLA:CPU flushes to zero — turning
            # every share into `0/0`. Scaling by an exponent never forms that
            # reciprocal and is exact, so an ordinary declaration keeps the
            # ratio it already had.
            _, exponent = jnp.frexp(jnp.max(stacked, axis=0))
            scaled = jnp.ldexp(stacked, -exponent)
            # Member names are economically inert, so the total is summed
            # in value order: relabelling the members must not select a
            # different reduction tree and hence a different normalizer. The
            # scale is itself order-invariant, so it does not reintroduce one.
            total = sum_in_value_order(values=scaled)
            return frozendict(
                {name: share / total for name, share in zip(names, scaled, strict=True)}
            )
        return raw

    return ParetoWeights(
        compute=compute,
        declared=declared_weights,
        arg_names=arg_names,
        param_names=tuple(name for name in arg_names if name in param_names),
        normalization=normalization,
    )


def _constant_weight(value: float) -> Callable[..., FloatND]:
    """Wrap a declared constant as the zero-argument weight function it is."""

    @with_signature(args=[], return_annotation="FloatND")
    def weight() -> FloatND:
        return jnp.asarray(value)

    return weight


def _reads_a_carried_state(
    *,
    weight: UserFunction,
    carried_imputations: frozendict[StateName, UserFunction],
) -> bool:
    """Whether this weight names a carried state among its arguments."""
    return any(arg in carried_imputations for arg in get_union_of_args(weight))


def _compose_carried_imputations(
    *,
    weight: UserFunction,
    carried_imputations: frozendict[StateName, UserFunction],
    solve_functions: frozendict[FunctionName, UserFunction],
    state_names: frozenset[StateName],
    context: frozenset[str],
) -> tuple[Callable[..., FloatND], frozenset[str]]:
    """Resolve a weight's carried-state reads through the solve-function DAG.

    A carried state has no solve grid axis: during backward induction its value
    is the imputation declared alongside it. The imputation is a first-class
    solve-phase regime function, so its ancestry may include ordinary helpers or
    other carried imputations. Those names must stay DAG edges. Treating an
    ordinary helper read as a free argument would qualify it as
    ``<carried-state>__<helper>`` and later fail with a missing parameter even
    though the model declared a producer for it.

    Resolution is deliberately two-stage. First, each carried imputation is
    composed against the complete solve-function pool. Second, the Pareto weight
    is composed only against those already-resolved carried imputations. This
    preserves the public weight contract: a direct weight argument whose name
    happens to collide with an ordinary regime function remains a
    ``pareto_objective`` parameter; only an argument naming a carried state is
    substituted by a regime-function value.

    Every solve function's free parameters are qualified under that function's
    own name, matching the regime parameter template. Unreachable helpers and
    their parameters are pruned by ``concatenate_functions``.

    Returns:
        Tuple of the composed weight and the qualified solve-function parameter
        names it actually reads.
    """
    function_pool = {**solve_functions, **carried_imputations}
    function_names = frozenset(function_pool)
    qualified_params: set[str] = set()
    qualified_pool: dict[str, UserFunction] = {}

    for name, func in function_pool.items():
        mapper: dict[str, str] = {}
        for arg in inspect.signature(func).parameters:
            if arg in function_names or arg in state_names or arg in context:
                mapper[arg] = arg
            else:
                qualified = f"{name}__{arg}"
                mapper[arg] = qualified
                qualified_params.add(qualified)
        qualified_pool[name] = rename_arguments(func=func, mapper=mapper)

    directly_read = frozenset(get_union_of_args(weight)) & frozenset(
        carried_imputations
    )
    resolved_imputations = {
        name: concatenate_functions(
            functions=dict(qualified_pool),
            targets=name,
        )
        for name in directly_read
    }

    target = "__pareto_weight__"
    functions: dict[str, UserFunction] = {
        **resolved_imputations,
        target: weight,
    }
    composed = concatenate_functions(functions=functions, targets=target)
    reached = frozenset(get_union_of_args(composed))
    return composed, frozenset(qualified_params) & reached
